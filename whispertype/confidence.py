"""S5 置信度代理：SenseVoice 不给逐字后验，这里用可计算量拼一个分数。

为什么需要：`sensevoice.py` 的 `avg_logprob` 恒为 0，sherpa-onnx 返回的
`ys_log_probs` 也是空数组（实测 int8/fp32 两档都为空），拿不到 token 级后验。
所以在**不改模型**的前提下，用下面这些「能算出来」的量做代理：

1. 语速代理（长度比）：识别字数 / 语音活动秒数。漏识会明显偏小、
   纯噪/幻觉会冒出一两个字 → 两端都罚。
2. 重复率：2-gram 重复占比 + 单字长串重复（`谁三三七二三五五的三五` 这种）。
3. 静默字比例（字符级后验的替代）：把每个字的起始时间戳对回帧能量，
   落在「噪声底 + margin 以下」的帧上的字越多，越像幻觉。
4. 字间空档：相邻字时间差 P95 / 音频时长。正常口述稳定，丢句时会出现大空档。
5. 语音活动占比：整段几乎没有活动帧 → 直接判「没在说话」。
6. 弱信号：`emotion`（气声/噪声常被 SenseVoice 判成 EMO_UNKNOWN/HAPPY）、
   估计 SNR（`vad.estimate_snr_db`）。

所有阈值/权重都是**固定常量**（不做拟合、不训练），只在留出集上定一个总阈值，
见 `baseline/s5_report.md`。`second_pass()` 是给热词二遍（S3 的 Paraformer-zh 方案）
用的触发口：低置信才触发，要求触发率 <5%。
"""

from __future__ import annotations

import re

import numpy as np

from . import vad
from .metrics import normalize
from .textproc import strip_punct

# 中文口述的语速参考（字 / 语音活动秒）。normal 档实测 p10≈2.4、p90≈6.6，
# 取 4.5 做归一化基准；只在「偏离多少」上做惩罚，不追求精确。
EXPECTED_CHAR_RATE = 4.5
_MIN_SPEECH_SEC = 0.2

# 各特征权重（固定，不拟合）。权重来自「候选方案对比」，见 baseline/s5_report.md §2：
# 文本/时序类（rep/gap/short/digit）在中等 SNR 上更稳，speech/snr 在极低 SNR 上更稳，
# 两组都要有；silent/silent_ratio 跨噪声类型不稳定（babble 会被当成有语音活动），
# 只保留成特征字段、不参与打分。
WEIGHTS = {
    "speech": 1.5,   # 有没有语音活动
    "rep": 2.0,      # 重复率（2-gram）
    "gap": 1.5,      # 字间空档
    "short": 2.0,    # 极短音频却出字
    "digit": 1.0,    # 数字堆叠
    "emo": 0.5,      # emotion 非 NEUTRAL
    "snr": 0.5,      # 估计 SNR
}

_CN_NUM = set("零〇一二三四五六七八九十百千万亿两")
_DIGITS = set("0123456789０１２３４５６７８９")


def _ramp(v: float, lo: float, hi: float) -> float:
    """lo 以下 0，hi 以上 1，中间线性。"""
    if hi <= lo:
        return 1.0 if v >= hi else 0.0
    return float(min(1.0, max(0.0, (v - lo) / (hi - lo))))


def _band(v: float, good_lo: float, good_hi: float, bad_lo: float, bad_hi: float) -> float:
    """正常区间 [good_lo, good_hi] 得 1；往两侧到 bad_lo/bad_hi 线性降到 0。"""
    if good_lo <= v <= good_hi:
        return 1.0
    if v < good_lo:
        return _ramp(v, bad_lo, good_lo)
    return 1.0 - _ramp(v, good_hi, bad_hi)


def _ngram_repeat(text: str, n: int = 2) -> float:
    """重复 n-gram 占比：1 - 唯一 n-gram 数 / 总数（0 = 完全不重复）。"""
    if len(text) < n + 1:
        return 0.0
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def _max_char_run(text: str) -> int:
    """同一个字最长连续出现次数。"""
    best = run = 1
    for i in range(1, len(text)):
        run = run + 1 if text[i] == text[i - 1] else 1
        best = max(best, run)
    return best if text else 0


def _digit_ratio(text: str) -> float:
    """数字/中文数字占比（胡说时常见 `二三三五`）。"""
    if not text:
        return 0.0
    hit = sum(1 for c in text if c in _DIGITS or c in _CN_NUM)
    return hit / len(text)


def frame_levels(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> tuple[np.ndarray, float]:
    """帧电平（dB）与噪声底（20 分位）。"""
    db = vad.to_db(vad.frame_rms(x, sr, frame_ms))
    if db.size == 0:
        return np.array([]), -90.0
    return db, float(np.percentile(db, 20))


def _silent_char_ratio(timestamps, db: np.ndarray, sr: int, thr: float,
                       frame_ms: float = 20.0, pad: float = 0.15) -> float | None:
    """有多少字的起始时刻落在「静默帧」上。没时间戳时返回 None（不参与打分）。"""
    if not timestamps or db.size == 0:
        return None
    n = max(1, int(sr * frame_ms / 1000))
    hit = total = 0
    for t in timestamps:
        i0 = int(max(0.0, t - pad) * sr) // n
        i1 = int((t + pad) * sr) // n + 1
        seg = db[i0:min(len(db), i1)]
        if seg.size == 0:
            continue
        total += 1
        if float(np.max(seg)) < thr:
            hit += 1
    return (hit / total) if total else None


def analyze(
    x: np.ndarray,
    sr: int,
    text: str,
    timestamps=None,
    emotion: str | None = None,
    margin_db: float = 10.0,
) -> dict:
    """算一整套特征与置信度（0~1，越大越可信）。不依赖参考文本。"""
    chars = strip_punct(normalize(text, "phase0-v2") if text else "")
    n_chars = len(chars)
    db, floor = frame_levels(x, sr)
    thr = max(floor + margin_db, -55.0)
    speech_frames = int(np.sum(db > thr)) if db.size else 0
    frame_sec = 0.02
    speech_sec = speech_frames * frame_sec
    dur = len(x) / max(1, sr)
    speech_ratio = speech_frames / db.size if db.size else 0.0

    char_rate = n_chars / max(speech_sec, _MIN_SPEECH_SEC)

    # 字间空档
    gap_p95 = gap_max = 0.0
    if timestamps and len(timestamps) >= 3:
        ts = np.asarray(timestamps, dtype=np.float64)
        d = np.diff(ts)
        d = d[d >= 0]
        if d.size:
            gap_p95 = float(np.percentile(d, 95))
            gap_max = float(np.max(d))
    gap_rel = gap_p95 / max(dur, 0.3)

    rep2 = _ngram_repeat(chars, 2)
    max_run = _max_char_run(chars)
    digit_ratio = _digit_ratio(chars)
    silent_ratio = _silent_char_ratio(timestamps, db, sr, thr)
    snr = vad.estimate_snr_db(x, sr)

    feats = {
        "dur": round(dur, 3),
        "speech_sec": round(speech_sec, 3),
        "speech_ratio": round(speech_ratio, 4),
        "n_chars": n_chars,
        "char_rate": round(char_rate, 3),
        "gap_p95": round(gap_p95, 3),
        "gap_rel": round(gap_rel, 4),
        "repeat2": round(rep2, 4),
        "max_run": max_run,
        "digit_ratio": round(digit_ratio, 4),
        "silent_ratio": None if silent_ratio is None else round(silent_ratio, 4),
        "snr_db": round(snr, 2),
        "emotion": emotion or None,
    }

    if not chars:
        return {"score": 0.0, "features": feats, "parts": {},
                "reasons": ["empty"], "chars": ""}

    s_speech = _ramp(speech_ratio, 0.02, 0.10)
    s_rep = 1.0 - _ramp(rep2, 0.18, 0.45)
    if max_run >= 3:
        s_rep = min(s_rep, 1.0 - _ramp(max_run, 3, 6))
    s_silent = 0.5 if silent_ratio is None else 1.0 - _ramp(silent_ratio, 0.25, 0.7)
    s_gap = 1.0 - _ramp(gap_rel, 0.25, 0.60)
    # 极短音频却出字：1.0s 以内出 1~2 个字最常见于噪声幻觉
    s_short = 1.0
    if speech_sec < 1.0 and n_chars <= 3:
        s_short = _ramp(speech_sec, 0.15, 1.0)
    emo = (emotion or "").strip("<>|")
    s_emo = 1.0 if emo in ("", "NEUTRAL") else (0.75 if emo == "EMO_UNKNOWN" else 0.6)
    s_snr = _ramp(snr, 2.0, 12.0)
    # 数字堆叠（`二三三五`）单独轻罚
    s_digit = 1.0 - 0.5 * _ramp(digit_ratio, 0.45, 0.8)

    parts = {
        "speech": round(s_speech, 4),
        "rep": round(s_rep, 4),
        "silent": round(s_silent, 4),
        "gap": round(s_gap, 4),
        "short": round(s_short, 4),
        "emo": round(s_emo, 4),
        "snr": round(s_snr, 4),
        "digit": round(s_digit, 4),
    }
    total_w = sum(WEIGHTS.values())
    score = sum(WEIGHTS[k] * parts[k] for k in WEIGHTS) / total_w

    # 只保留报告里要看的诊断项；rate/silent 不进分（见 WEIGHTS 注释）
    reasons = [k for k in ("speech", "rep", "gap", "short") if parts[k] < 0.6]
    if parts["emo"] < 1.0:
        reasons.append("emotion")
    return {"score": round(float(score), 4), "features": feats, "parts": parts,
            "reasons": reasons, "chars": chars}


def blend(conf: dict, agree: float) -> dict:
    """把「第二遍一致度」揉进置信度（S5 高精度档，见 cfg.conf_self / --conf-self）。

    agree = 1 - CER(第一遍, 第二遍)，取值 [0, 1]。第二遍可以是：
      - 自一致：同一模型把音频加速 1.06× 再解一次（`self_pass`，推荐，无需第二个模型）；
      - 双引擎：whisper tiny（`--conf-dual`，需额外模型/内存，实测不如自一致）。
    """
    out = dict(conf)
    out["agree"] = round(float(agree), 4)
    out["score"] = round(0.5 * float(conf["score"]) + 0.5 * float(
        min(1.0, max(0.0, agree))), 4)
    return out


def self_pass(x: np.ndarray, sr: int, factor: float = 1.06) -> np.ndarray:
    """自一致用的扰动：整体加速 factor 倍（重采样，不改音色比例）。

    为什么用速度扰动：CTC 解码对时长敏感，错字/替换在扰动后最先翻车，
    实测「敏感句」里第二遍与第一遍的一致度只有 0.5 左右，正确句能到 0.93。
    """
    if len(x) == 0 or factor <= 1.0:
        return x
    from scipy.signal import resample

    n = max(1, int(len(x) / factor))
    return np.asarray(resample(x, n), dtype=np.float32)


def agreement(a: str, b: str) -> float:
    """两遍识别的一致度 = 1 - CER（v2 口径，写法差不算错）。"""
    from .metrics import NORMALIZE_VERSION, report

    return 1.0 - report(a or "", b or "", NORMALIZE_VERSION)["cer"]


def should_reject(conf: dict, cfg) -> bool:  # noqa: ANN001
    """低到不该上屏（走候选/重说）。off 模式恒 False。"""
    if not getattr(cfg, "conf_enable", False):
        return False
    return float(conf.get("score", 1.0)) < float(getattr(cfg, "conf_threshold", 0.55))


def second_pass(conf: dict, cfg) -> dict | None:  # noqa: ANN001
    """热词二遍触发口（S3 的 Paraformer-zh hotwords 二遍用）。

    返回 None 表示不触发；否则给出触发原因，供上层决定要不要跑二遍重打分。
    触发阈值比「拒识」更低：只拦最可疑的 5% 以内，避免每句都付二遍的解码成本。
    """
    if not getattr(cfg, "conf_enable", False):
        return None
    score = float(conf.get("score", 1.0))
    thr = float(getattr(cfg, "conf_trigger", 0.42))
    if score >= thr:
        return None
    return {"confidence": score, "threshold": thr, "reasons": conf.get("reasons") or []}


def _dedup(text: str) -> str:
    """把连续重复的片段压掉（`谁三三七二三五五的三五` 这类胡说里常见）。"""
    s = re.sub(r"(.)\1{2,}", r"\1", text or "")
    for n in (2, 3, 4):
        s = re.sub(rf"((?:.{{{n}}})?)\1{{1,}}", lambda m: m.group(1) or m.group(0), s)
    return s


def candidates(text: str, cfg=None, limit: int = 3) -> list[str]:  # noqa: ANN001
    """低置信时给用户的 2~3 个候选：原样 / 同音纠错 / 去重。

    不猜内容——气声在低 SNR 下的整词替换光靠文本侧修不回来（S3 结论），
    宁可让用户一键重说，也不把「猜的句子」写进文档。
    """
    out: list[str] = []
    if text:
        out.append(text)
    fixed = ""
    if cfg is not None and text:
        try:
            from .textproc import apply_text_fix

            fixed = apply_text_fix(text, cfg)
        except Exception:
            fixed = ""
    if fixed and fixed not in out:
        out.append(fixed)
    dedup = _dedup(text) if text else ""
    if dedup and dedup not in out:
        out.append(dedup)
    return out[:limit]
