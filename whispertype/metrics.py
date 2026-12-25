"""评测：字错率 CER（中文按字，英文按词更合理，这里统一按字符）。

口径冻结（Phase 0）：参考与识别结果都只做字符级归一化，不做数字/ITN 映射，
两侧规则完全一致；任何改动都要同步升 NORMALIZE_VERSION 并在报告里写明。
"""

from __future__ import annotations

import re

from .textproc import strip_punct

NORMALIZE_VERSION = "phase0-v1"


def normalize(s: str) -> str:
    s = strip_punct(s or "")
    s = s.lower()
    s = re.sub(r"\s+", "", s)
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


def cer(ref: str, hyp: str) -> float:
    r = normalize(ref)
    h = normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return edit_distance(r, h) / len(r)


# 回溯方向
_MATCH, _SUB, _DEL, _INS = 0, 1, 2, 3


def align(ref: str, hyp: str) -> dict:
    """Levenshtein 对齐，拆出 正确/替换/删除/插入 四类计数。

    删除 = 参考里有、识别丢了；插入 = 识别多出来的字。
    """
    r, h = normalize(ref), normalize(hyp)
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


def report(ref: str, hyp: str) -> dict:
    r = align(ref, hyp)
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
