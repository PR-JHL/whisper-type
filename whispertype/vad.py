"""极简能量 VAD：够用、零依赖，专门处理"近距离气声"这种信噪比还行的场景。"""

from __future__ import annotations

import numpy as np


def frame_rms(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> np.ndarray:
    n = max(1, int(sr * frame_ms / 1000))
    if len(x) < n:
        return np.array([float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))])
    usable = len(x) // n * n
    frames = x[:usable].astype(np.float64).reshape(-1, n)
    return np.sqrt(np.mean(frames**2, axis=1) + 1e-12)


def to_db(v: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(v, 1e-9))


def noise_floor_db(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> float:
    rms = frame_rms(x, sr, frame_ms)
    if rms.size == 0:
        return -90.0
    return float(np.percentile(to_db(rms), 20))


def peak_db(x: np.ndarray) -> float:
    return float(to_db(float(np.max(np.abs(x))) if len(x) else 0.0))


def rms_db(x: np.ndarray) -> float:
    if len(x) == 0:
        return -90.0
    return float(to_db(float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))))


def trim(
    x: np.ndarray,
    sr: int,
    margin_db: float = 10.0,
    pad: float = 0.12,
    absolute_floor_db: float = -55.0,
) -> np.ndarray:
    """去掉首尾静音，保留 pad 秒的余量。"""
    if len(x) == 0:
        return x
    rms = frame_rms(x, sr)
    db = to_db(rms)
    floor = float(np.percentile(db, 20))
    thr = max(floor + margin_db, absolute_floor_db)
    idx = np.flatnonzero(db > thr)
    if idx.size == 0:
        return x[:0]
    frame_n = max(1, int(sr * 0.02))
    start = max(0, idx[0] * frame_n - int(pad * sr))
    end = min(len(x), (idx[-1] + 1) * frame_n + int(pad * sr))
    return x[start:end]


def has_speech(
    x: np.ndarray, sr: int, margin_db: float = 10.0, absolute_floor_db: float = -55.0
) -> bool:
    if len(x) == 0:
        return False
    floor = noise_floor_db(x, sr)
    peak = float(np.max(to_db(frame_rms(x, sr))))
    return peak > max(floor + margin_db, absolute_floor_db)


def speech_ratio(x: np.ndarray, sr: int, margin_db: float = 10.0) -> float:
    """说话帧占比，用来判断"是不是真的在说"。"""
    if len(x) == 0:
        return 0.0
    db = to_db(frame_rms(x, sr))
    floor = float(np.percentile(db, 20))
    return float(np.mean(db > floor + margin_db))


def estimate_snr_db(x: np.ndarray, sr: int) -> float:
    """粗估信噪比：95 分位帧电平 − 20 分位（噪声底）帧电平，单位 dB。

    只用来判断「是不是噪声环境」（比如决定 LLM 后处理要不要收紧），
    不是严格的 SNR 估计；空音频返回 0。
    """
    if len(x) == 0:
        return 0.0
    db = to_db(frame_rms(x, sr))
    return float(np.percentile(db, 95) - np.percentile(db, 20))


def trim_adaptive(
    x: np.ndarray,
    sr: int,
    pad: float = 0.12,
    absolute_floor_db: float = -55.0,
    min_margin_db: float = 3.0,
    max_margin_db: float = 10.0,
    min_keep_ratio: float = 0.6,
) -> np.ndarray:
    """按估计 SNR 自适应门限裁剪首尾。

    固定 10 dB 门限在中等 SNR 下只留得住语音峰值，会把半句话裁掉；
    这里门限取「噪声底 + 0.5×估计 SNR」，并夹在 3~10 dB 之间。
    如果裁完只剩不到 min_keep_ratio，整段原样返回（宁可多留，不半裁）。
    """
    if len(x) == 0:
        return x
    db = to_db(frame_rms(x, sr))
    floor = float(np.percentile(db, 20))
    speech = float(np.percentile(db, 95))
    margin = float(np.clip(0.5 * max(0.0, speech - floor), min_margin_db, max_margin_db))
    idx = np.flatnonzero(db > max(floor + margin, absolute_floor_db))
    if idx.size == 0:
        return x[:0]
    frame_n = max(1, int(sr * 0.02))
    start = max(0, idx[0] * frame_n - int(pad * sr))
    end = min(len(x), (idx[-1] + 1) * frame_n + int(pad * sr))
    if end - start < min_keep_ratio * len(x):
        return x
    return x[start:end]


# ---------------------------------------------------------------- Silero（可选）

_SILERO_CFG = None


def silero_model_path():  # noqa: ANN201
    from .config import MODELS_DIR

    return MODELS_DIR / "vad" / "silero_vad.onnx"


def ensure_silero_model():
    """下载 Silero VAD ONNX（约 0.6 MB），只在使用 silero 模式时触发。"""
    p = silero_model_path()
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
    print(f"[vad] 下载 Silero VAD 到 {p}", flush=True)
    import urllib.request

    urllib.request.urlretrieve(url, p)
    return p


def _silero_config(sr: int, threshold: float, min_silence: float, min_speech: float):
    global _SILERO_CFG
    import sherpa_onnx

    key = (sr, threshold, min_silence, min_speech)
    if _SILERO_CFG is not None and _SILERO_CFG[0] == key:
        return _SILERO_CFG[1]
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = str(ensure_silero_model())
    c.silero_vad.threshold = threshold
    c.silero_vad.min_silence_duration = min_silence
    c.silero_vad.min_speech_duration = min_speech
    c.silero_vad.window_size = 512
    c.sample_rate = sr
    c.num_threads = 1
    _SILERO_CFG = (key, c)
    return c


def trim_silero(
    x: np.ndarray,
    sr: int = 16000,
    pad: float = 0.12,
    threshold: float = 0.5,
    min_silence: float = 0.25,
    min_speech: float = 0.1,
    min_keep_ratio: float = 0.6,
) -> np.ndarray:
    """Silero VAD（sherpa-onnx 内置）裁剪首尾，返回语音段；判不到语音返回空。"""
    if len(x) == 0 or sr != 16000:
        return x[:0] if len(x) == 0 else x
    import sherpa_onnx

    cfg = _silero_config(sr, threshold, min_silence, min_speech)
    det = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=max(10, len(x) / sr + 5))
    win = 512
    for i in range(0, len(x) - win + 1, win):
        det.accept_waveform(x[i:i + win])
    det.flush()
    starts, ends = [], []
    while not det.empty():
        seg = det.front
        starts.append(int(seg.start))
        ends.append(int(seg.start) + len(seg.samples))
        det.pop()
    if not starts:
        return x[:0]
    start = max(0, min(starts) - int(pad * sr))
    end = min(len(x), max(ends) + int(pad * sr))
    if end - start < min_keep_ratio * len(x):
        return x
    return x[start:end]
