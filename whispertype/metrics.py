"""评测：字错率 CER（中文按字，英文按词更合理，这里统一按字符）。

口径冻结：
- phase0-v1：参考与识别结果都只做字符级归一化，不做数字/ITN 映射（历史口径，保留可比性）；
- phase0-v2（S3 起）：在 v1 基础上统一**写法差**——NFKC（全角/半角、％）、
  中文数字 → 阿拉伯数字、`百分之X` → `X%`、`摄氏度` → `℃`。两侧规则完全一致，
  所以产品开 ITN（输出 `3点`/`50%`）与参考写 `三点`/`百分之五十` 不再算错。
任何改动都要同步升 NORMALIZE_VERSION 并在报告里写明。
"""

from __future__ import annotations

import re
import unicodedata

from .textproc import strip_punct

NORMALIZE_VERSION = "phase0-v2"
NORMALIZE_VERSIONS = ("phase0-v1", "phase0-v2")

_CN_NUM = "零〇一二三四五六七八九十百千万亿两"
_CN_RUN = re.compile(f"[{_CN_NUM}]+(?:点[{_CN_NUM}０-９0-9]+)?")
_PCT_CN = re.compile(f"百分之([{_CN_NUM}]+(?:点[{_CN_NUM}]+)?)")
_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
_CN_BIG = {"万": 10_000, "亿": 100_000_000}


def _cn_int(s: str) -> int | None:
    """中文整数 -> int；不认识（例如全是单位）返回 None。"""
    if not s:
        return None
    if not any(c in _CN_UNIT or c in _CN_BIG for c in s):
        n = 0
        for c in s:
            if c not in _CN_DIGIT:
                return None
            n = n * 10 + _CN_DIGIT[c]
        return n
    total, section, num = 0, 0, 0
    for c in s:
        if c in _CN_DIGIT:
            num = _CN_DIGIT[c]
        elif c in _CN_UNIT:
            section += (num or 1) * _CN_UNIT[c]
            num = 0
        elif c in _CN_BIG:
            section += num
            total += (section or 1) * _CN_BIG[c]
            section, num = 0, 0
        else:
            return None
    return total + section + num


def _cn_to_arabic(m: re.Match) -> str:
    raw = m.group(0)
    if "点" in raw:
        left, _, right = raw.partition("点")
        a = _cn_int(left) if left else 0
        digits = "".join(str(_CN_DIGIT[c]) if c in _CN_DIGIT else c for c in right)
        return f"{a}.{digits}" if a is not None and digits else raw
    v = _cn_int(raw)
    return str(v) if v is not None else raw


def _pct_cn(m: re.Match) -> str:
    """「百分之X」->「X%」；X 认不出来就原样保留。"""
    raw = m.group(1)
    if "点" in raw:
        left, _, right = raw.partition("点")
        a = _cn_int(left) if left else 0
        digits = "".join(str(_CN_DIGIT[c]) if c in _CN_DIGIT else c for c in right)
        if a is None or not digits:
            return m.group(0)
        return f"{a}.{digits}%"
    v = _cn_int(raw)
    return f"{v}%" if v is not None else m.group(0)


def normalize(s: str, version: str = "phase0-v1") -> str:
    if version == "phase0-v2":
        s = unicodedata.normalize("NFKC", s or "")
        # 小数点先藏成「点」，否则会被 strip_punct 干掉（12.5 -> 125）
        s = re.sub(r"(?<=\d)[.．](?=\d)", "点", s)
    s = strip_punct(s or "")
    s = s.lower()
    s = re.sub(r"\s+", "", s)
    if version == "phase0-v2":
        # 先处理「百分之X」（否则里面的「百」会被当成数字一百），再统一数字
        s = re.sub(_PCT_CN, _pct_cn, s)
        s = _CN_RUN.sub(_cn_to_arabic, s)          # 三点 -> 3点，十二 -> 12
        s = re.sub(r"(?<=[0-9])点(?=[0-9])", ".", s)  # 12点5 -> 12.5
        s = re.sub(r"百分之([0-9]+(?:\.[0-9]+)?)", r"\1%", s)  # 百分之50 -> 50%
        s = s.replace("摄氏度", "℃")
        s = s.replace("百分之", "%")
        s = s.replace("°c", "℃")                   # NFKC 把 ℃ 拆成 °C
    return s


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str, version: str = "phase0-v1") -> float:
    r = normalize(ref, version)
    h = normalize(hyp, version)
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


# 回溯方向
_MATCH, _SUB, _DEL, _INS = 0, 1, 2, 3


def align(ref: str, hyp: str, version: str = "phase0-v1") -> dict:
    """Levenshtein 对齐，拆出 正确/替换/删除/插入 四类计数。

    删除 = 参考里有、识别丢了；插入 = 识别多出来的字。
    """
    r, h = normalize(ref, version), normalize(hyp, version)
    n, m = len(r), len(h)
    prev = list(range(m + 1))
    ops: list[bytearray] = []
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        row = bytearray(m + 1)
        for j in range(1, m + 1):
            sub = prev[j - 1] + (r[i - 1] != h[j - 1])
            dele = prev[j] + 1
            ins = cur[j - 1] + 1
            best = min(sub, dele, ins)
            cur[j] = best
            if best == sub:
                row[j] = _MATCH if r[i - 1] == h[j - 1] else _SUB
            elif best == dele:
                row[j] = _DEL
            else:
                row[j] = _INS
        ops.append(row)
        prev = cur

    correct = subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i == 0:
            ins += 1
            j -= 1
        elif j == 0:
            dels += 1
            i -= 1
        else:
            op = ops[i - 1][j]
            if op == _MATCH:
                correct += 1
                i -= 1
                j -= 1
            elif op == _SUB:
                subs += 1
                i -= 1
                j -= 1
            elif op == _DEL:
                dels += 1
                i -= 1
            else:
                ins += 1
                j -= 1
    return {
        "ref_chars": n,
        "hyp_chars": m,
        "correct": correct,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "edits": subs + dels + ins,
        "cer": (subs + dels + ins) / n if n else (0.0 if not m else 1.0),
    }


def report(ref: str, hyp: str, version: str = "phase0-v1") -> dict:
    r = align(ref, hyp, version)
    ref_chars = r["ref_chars"]
    return {
        "ref_chars": ref_chars,
        "hyp_chars": r["hyp_chars"],
        "correct": r["correct"],
        "substitutions": r["substitutions"],
        "deletions": r["deletions"],
        "insertions": r["insertions"],
        "edits": r["edits"],
        "cer": r["cer"],
        "accuracy": max(0.0, 1.0 - r["edits"] / max(1, ref_chars)),
    }
