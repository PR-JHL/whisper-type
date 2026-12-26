"""个人词表 + 拼音同音纠错（S3）：纯文本、离线、亚毫秒级。

思路：把识别结果和词表都转成「无声调音节序列」，用音节级比对找同音/近音错字，
满足阈值才替换。三档严格度：

- 精确同音（音节完全一致）：`王芳 -> 王方`、`孙悦 -> 孙月`，最安全，默认就开；
- 近音（声母/韵母在易混集合内，如 n/l、zh/z、an/ang、in/ing）：`李娜 -> 你那`、
  `吴磊 -> 吴卫`，需要 `min_score` 放宽，噪声环境建议先不开；
- 别名（词表里显式写 `aliases`）：已知的历史错法，命中即替换，最精确。

不做通用纠错、不改模型：词表为空时 `correct()` 是恒等函数，产品默认零成本。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from pypinyin import lazy_pinyin

_HAN_RUN = re.compile(r"[\u4e00-\u9fff]+")

INITIALS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "r", "z", "c", "s", "y", "w",
)

# 易混声母（平翘舌、鼻边音、前后鼻音之外的常见混淆）
NEAR_INITIALS = (
    frozenset({"n", "l"}),
    frozenset({"z", "zh"}),
    frozenset({"c", "ch"}),
    frozenset({"s", "sh"}),
    frozenset({"f", "h"}),
    frozenset({"r", "l"}),
    frozenset({"j", "z"}),
    frozenset({"q", "c"}),
    frozenset({"x", "s"}),
    frozenset({"g", "k"}),
)
# 易混韵母（前后鼻音、合口/开口）
NEAR_FINALS = (
    frozenset({"an", "ang"}),
    frozenset({"en", "eng"}),
    frozenset({"in", "ing"}),
    frozenset({"ian", "iang"}),
    frozenset({"uan", "uang"}),
    frozenset({"un", "ong"}),
    frozenset({"uo", "o"}),
    frozenset({"ie", "e"}),
    frozenset({"ei", "i"}),
    frozenset({"ai", "a"}),
)

MAX_TERM_LEN = 6
MIN_TERM_LEN = 2


def split_syllable(py: str) -> tuple[str, str]:
    for ini in INITIALS:
        if py.startswith(ini) and len(py) > len(ini):
            return ini, py[len(ini):]
    return "", py


def syllable_similarity(a: str, b: str) -> float:
    """1.0 同音；0.5 近音（声母或韵母只在易混集合里差一点）；0.0 不相关。"""
    if a == b:
        return 1.0
    ia, fa = split_syllable(a)
    ib, fb = split_syllable(b)
    if ia == ib and frozenset({fa, fb}) in NEAR_FINALS:
        return 0.5
    if fa == fb and frozenset({ia, ib}) in NEAR_INITIALS:
        return 0.5
    return 0.0


def text_pinyin(text: str) -> list[str]:
    """整段转无声调音节，**逐字对齐**（非汉字拆成单字符），便于按位置替换。"""
    out: list[str] = []
    pos = 0
    for m in _HAN_RUN.finditer(text):
        if m.start() > pos:
            out.extend(list(text[pos:m.start()].lower()))
        out.extend(s.lower() for s in lazy_pinyin(m.group(0)))
        pos = m.end()
    if pos < len(text):
        out.extend(list(text[pos:].lower()))
    return out


@dataclass
class Term:
    word: str
    weight: float = 1.0
    aliases: list[str] = field(default_factory=list)

    @property
    def pinyin(self) -> tuple[str, ...]:
        return tuple(text_pinyin(self.word))


@dataclass
class Edit:
    start: int
    end: int
    src: str
    dst: str
    score: float

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "from": self.src,
                "to": self.dst, "score": round(self.score, 3)}


class Lexicon:
    """词表与纠错器。`correct()` 只做替换，不增删字符。"""

    def __init__(self, terms: list[Term]) -> None:
        self.terms = [t for t in terms if MIN_TERM_LEN <= len(t.word) <= MAX_TERM_LEN]
        self.lengths = sorted({len(t.word) for t in self.terms}, reverse=True)
        # 精确同音表：音节元组 -> 词（同音多词时保留权重最高的）
        self._exact: dict[tuple, str] = {}
        # 近音索引：(词长, 首音节) -> 词列表，首音节带易混扩展
        self._fuzzy: dict[tuple[int, str], list[Term]] = {}
        self._weights: dict[str, float] = {t.word: t.weight for t in self.terms}
        for t in self.terms:
            py = t.pinyin
            if len(py) != len(t.word):
                continue  # 多音字/非汉字词表项不参与同音纠错
            prev = self._exact.get(py)
            if prev is None or t.weight > self._weights.get(prev, 0.0):
                self._exact[py] = t.word
            for key in self._first_syllable_keys(py[0]):
                self._fuzzy.setdefault((len(py), key), []).append(t)
        self._alias: dict[str, str] = {}
        for t in self.terms:
            for a in t.aliases:
                self._alias[a] = t.word

    @staticmethod
    def _first_syllable_keys(py: str) -> list[str]:
        keys = [py]
        ini, fin = split_syllable(py)
        for pair in NEAR_INITIALS:
            if ini in pair:
                other = next(x for x in pair if x != ini)
                keys.append(other + fin)
        for pair in NEAR_FINALS:
            if fin in pair:
                other = next(x for x in pair if x != fin)
                keys.append(ini + other)
        return keys

    # ---- 装载

    @classmethod
    def load(cls, path: Path | str | None) -> "Lexicon":
        if not path:
            return cls([])
        p = Path(path)
        if not p.exists():
            return cls([])
        raw = p.read_text(encoding="utf-8")
        if p.suffix in (".json", ".jsonl"):
            data = json.loads(raw)
            if isinstance(data, dict):
                data = data.get("terms") or data.get("words") or []
            terms = []
            for item in data:
                if isinstance(item, str):
                    terms.append(Term(item))
                elif isinstance(item, dict) and item.get("word"):
                    terms.append(Term(
                        word=str(item["word"]),
                        weight=float(item.get("weight", 1.0)),
                        aliases=[str(a) for a in item.get("aliases", [])],
                    ))
            return cls(terms)
        words = [ln.strip().split("\t")[0] for ln in raw.splitlines()
                 if ln.strip() and not ln.startswith("#")]
        return cls([Term(w) for w in words])

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(
            {"terms": [{"word": t.word, "weight": t.weight, "aliases": t.aliases}
                       for t in self.terms]}, ensure_ascii=False, indent=1), encoding="utf-8")

    def __len__(self) -> int:
        return len(self.terms)

    # ---- 纠错

    def correct(self, text: str, min_score: float = 0.85,
                allow_fuzzy: bool = True) -> tuple[str, list[Edit]]:
        if not text or not self.terms:
            return text, []
        edited, edits = self._replace_aliases(text)
        py = text_pinyin(edited)
        taken = bytearray(len(edited))
        out = list(edited)
        for L in self.lengths:
            if L > len(out):
                continue
            for i in range(0, len(out) - L + 1):
                if any(taken[i:i + L]):
                    continue
                window_py = tuple(py[i:i + L]) if len(py) == len(edited) else None
                if window_py is None or len(window_py) != L:
                    continue
                src = "".join(out[i:i + L])
                dst, score = self._match(window_py, src, min_score, allow_fuzzy)
                if dst is None:
                    continue
                for k in range(i, i + L):
                    out[k] = dst[k - i]
                    taken[k] = 1
                edits.append(Edit(i, i + L, src, dst, score))
        return "".join(out), edits

    def _match(self, window_py: tuple, src: str, min_score: float,
               allow_fuzzy: bool) -> tuple[str | None, float]:
        exact = self._exact.get(window_py)
        if exact is not None:
            return (None, 1.0) if exact == src else (exact, 1.0)
        if not allow_fuzzy:
            return None, 0.0
        best: tuple[str | None, float] = (None, 0.0)
        for term in self._fuzzy.get((len(window_py), window_py[0]), ()):
            tpy = term.pinyin
            if len(tpy) != len(window_py):
                continue
            sims = [syllable_similarity(a, b) for a, b in zip(window_py, tpy)]
            score = sum(sims) / len(sims)
            if score < min_score or (min_score < 1.0 and min(sims) == 0.0):
                continue
            if term.word == src or score <= best[1]:
                continue
            best = (term.word, score)
        return best

    def _replace_aliases(self, text: str) -> tuple[str, list[Edit]]:
        if not self._alias:
            return text, []
        edits: list[Edit] = []
        # 长别名优先，避免短别名把长别名切碎
        for alias in sorted(self._alias, key=len, reverse=True):
            start = 0
            while True:
                i = text.find(alias, start)
                if i < 0:
                    break
                word = self._alias[alias]
                if len(word) != len(alias):
                    start = i + 1
                    continue
                edits.append(Edit(i, i + len(alias), alias, word, 1.0))
                text = text[:i] + word + text[i + len(alias):]
                start = i + len(word)
        return text, edits


_DEFAULT: dict[str, tuple[float, Lexicon]] = {}


def default_path() -> Path:
    from .config import APP_DIR

    return APP_DIR / "lexicon.json"


def load_cached(path: Path | str | None) -> Lexicon:
    """按路径+mtime 缓存，避免每句话都读文件。"""
    if not path:
        return Lexicon([])
    p = Path(path)
    key = str(p)
    if not p.exists():
        return Lexicon([])
    mtime = p.stat().st_mtime
    hit = _DEFAULT.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    lex = Lexicon.load(p)
    _DEFAULT[key] = (mtime, lex)
    return lex


def correct_with_timing(text: str, lex: Lexicon, min_score: float = 0.85,
                        allow_fuzzy: bool = True) -> tuple[str, list[Edit], float]:
    t0 = time.thread_time()
    out, edits = (lex.correct(text, min_score=min_score, allow_fuzzy=allow_fuzzy)
                  if lex else (text, []))
    return out, edits, (time.thread_time() - t0) * 1000.0
