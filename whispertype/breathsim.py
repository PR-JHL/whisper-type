"""气声（压低声）模拟器：正常语音 → 气声，纯信号处理，不训练任何网络。

为什么要有它：`tools/synth_whisper.py` 里的 `whisperize` 只做了「倒谱包络 + 全带随机相位」，
合成气声的 CER 只有 12–16%，而历史真机 50 句气声是 48–50%——说明现版合成样本偏简单。
这个模块把气声的物理成因拆成可标定的几个环节，方便对着真机录音调参：

1. **激励替换**：声带不再振动 → 去掉基频与谐波结构（随机相位噪声激励），
   只保留很小比例的谐波残余（`hnr_db`，真实气声约 −5 dB，不是 −∞）。
2. **共振峰与时长**：用倒谱平滑（`lifter_ms`）取频谱包络，逐帧乘回到噪声激励上，
   时间轴、停顿、语速一律不动。
3. **谱倾斜平坦化**：气声少了声门脉冲的 −6~−12 dB/oct 倾斜，谱更平（`tilt_flat`）。
4. **高频补偿**：气流摩擦噪声让 3 kHz 以上相对能量更高（`hf_gain_db`）。
5. **气声噪声底**：真实录音永远有房间/麦克风本底（`bed_dbfs`），合成样本默认太干净。
6. **呼吸调制与电平**：气流有 3–8 Hz 的起伏（`am_depth`），整体电平比正常说话低 20 dB 左右（`target_rms_dbfs`）。
7. 可选 **录音链**：一个合成房间脉冲响应做卷积（`reverb_t60`/`reverb_wet`），用来区分
   「气声本身难」和「录音条件难」。

全部参数都有默认值，且 `seed` 固定时结果确定。改这些参数会改变 ASR 难度，但**不保证**复现
真人气声的难度上限——真机校准锚点见 `tools/calibrate_breath.py` 与 `baseline/s6_report.md`。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

DEFAULT_SR = 16000


@dataclass(frozen=True)
class BreathParams:
    """气声模拟参数（默认值=本轮校准结果，改之前先看报告）。"""

    sr: int = DEFAULT_SR
    n_fft: int = 512
    hop: int = 128
    lifter_ms: float = 2.0          # 包络平滑：越大越糊，2 ms≈保留前 3 个共振峰
    tilt_flat: float = 0.25         # 0=保留原谱倾斜，1=完全平坦（本轮校准 0.25）
    hf_gain_db: float = 2.0         # 高频补偿量（从 hf_start_hz 到 6 kHz 线性加）
    hf_start_hz: float = 2500.0
    hnr_db: float = -8.0            # 谐波残余比例（实测中位 HNR ≈ −4.5 dB，锚点 −5 dB）
    am_depth: float = 0.22          # 呼吸气流调制深度（0=不调制）
    am_hz: tuple[float, float] = (2.5, 7.0)
    valley_fill_db: float = 10.0    # 共振峰间「谷底」抬高量（气流噪声填谷，越大越糊）
    env_jitter_db: float = 3.0      # 逐帧包络抖动（湍流导致的增益起伏）
    env_smear_ms: float = 195.0     # 包络时间平滑（气声发音动作不到位，过渡更糊）
    bed_dbfs: float | None = None    # 房间噪声底（dBFS RMS）；None=不加
    bed_kind: str = "pink"          # pink / white
    target_rms_dbfs: float = -43.0  # 输出电平（正常朗读约 −20 dBFS，气声低 20 dB 左右）
    fade_ms: float = 20.0
    reverb_t60: float = 0.0         # 0=不加混响；0.3≈小房间
    reverb_wet: float = 0.0
    seed: int = 0


# ---------------------------------------------------------------- 基础工具


def _win(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft).astype(np.float64)


def _frames(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    pad = n_fft
    xp = np.pad(np.asarray(x, dtype=np.float64), (pad, pad + n_fft))
    n = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return xp[idx], pad


def envelope_db(x: np.ndarray, p: BreathParams) -> tuple[np.ndarray, np.ndarray]:
    """返回 (log 包络 dB, 频率轴)。倒谱低通 = 只留共振峰，去掉激励细节。"""
    win = _win(p.n_fft)
    frames, _ = _frames(x, p.n_fft, p.hop)
    mag = np.abs(np.fft.rfft(frames * win, axis=1)) + 1e-9
    cep = np.fft.irfft(np.log(mag), axis=1)
    q = max(4, int(p.lifter_ms * p.sr / 1000))
    mask = np.ones(cep.shape[1])
    mask[q:len(mask) - q + 1] = 0.0
    env_log = np.fft.rfft(cep * mask, axis=1).real
    env_db = env_log * 8.6859  # ln → dB
    freqs = np.fft.rfftfreq(p.n_fft, 1.0 / p.sr)
    return env_db, freqs


def spectral_tilt_db_per_oct(env_db: np.ndarray, freqs: np.ndarray,
                             fmin: float = 200.0, fmax: float = 6000.0) -> float:
    """包络的谱倾斜（dB/oct），取各帧中位数。正常语音约 −8~−12，气声约 −3~−6。"""
    band = (freqs >= fmin) & (freqs <= fmax) & (freqs > 0)
    if band.sum() < 8:
        return float("nan")
    lf = np.log2(freqs[band] / fmin)
    y = env_db[:, band]
    # 逐帧最小二乘，向量化
    lf0 = lf - lf.mean()
    slopes = (y - y.mean(axis=1, keepdims=True)) @ lf0 / float((lf0 ** 2).sum())
    return float(np.median(slopes))


def _flatten_tilt(env_db: np.ndarray, freqs: np.ndarray, flat: float,
                  fmin: float = 200.0) -> np.ndarray:
    """按比例削减谱倾斜：flat=0 原样，flat=1 完全平坦。"""
    if flat <= 0:
        return env_db
    band = freqs >= fmin
    lf = np.log2(np.maximum(freqs, fmin) / fmin)
    lf0 = lf - lf[band].mean()
    y = env_db[:, band]
    slopes = (y - y.mean(axis=1, keepdims=True)) @ lf0[band] / float((lf0[band] ** 2).sum())
    return env_db - flat * slopes[:, None] * lf0[None, :]


def _valley_fill(env_db: np.ndarray, freqs: np.ndarray, fill_db: float,
                 span_hz: float = 600.0) -> np.ndarray:
    """抬高共振峰之间的「谷底」：气流的宽带噪声会填平谱谷，真实气声的共振峰对比度更小。

    做法：按频率取包络的局部中位数当谷底参考，把功率加上 `fill_db` 对应的比例。
    峰值（共振峰）几乎不动，谷底被抬起来——这是 ASR 变难的主要原因之一。
    """
    if fill_db <= 0:
        return env_db
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    k = max(3, int(span_hz / max(df, 1e-9)) | 1)
    pad = k // 2
    padded = np.pad(env_db, ((0, 0), (pad, pad)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=1)
    ref_db = np.median(win, axis=2)
    p = 10.0 ** (env_db / 10.0)
    p_ref = 10.0 ** (ref_db / 10.0)
    return 10.0 * np.log10(p + (10.0 ** (fill_db / 10.0)) * p_ref + 1e-12)


def _env_smear(env_db: np.ndarray, smear_ms: float, hop: int, sr: int) -> np.ndarray:
    """包络在时间上平滑：气声缺少声门脉冲对齐，辅音过渡更糊（对 ASR 影响很大）。"""
    if smear_ms <= 0:
        return env_db
    k = max(1, int(smear_ms * sr / 1000 / max(hop, 1)) | 1)
    if k <= 1:
        return env_db
    pad = k // 2
    padded = np.pad(env_db, ((pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)
    return win.mean(axis=2)


def _env_jitter(env_db: np.ndarray, jitter_db: float, rng: np.random.Generator) -> np.ndarray:
    """逐帧增益抖动（湍流不稳定），AR(1) 平滑，保持帧内谱形不变。"""
    if jitter_db <= 0:
        return env_db
    n = env_db.shape[0]
    w = rng.standard_normal(n)
    smooth = np.empty(n)
    acc = 0.0
    for i, v in enumerate(w):
        acc = 0.7 * acc + 0.3 * v
        smooth[i] = acc
    smooth /= (np.std(smooth) + 1e-12)
    return env_db + (jitter_db * smooth)[:, None]


def _hf_lift(env_db: np.ndarray, freqs: np.ndarray, gain_db: float, start_hz: float) -> np.ndarray:
    if gain_db == 0:
        return env_db
    top = max(start_hz * 2.4, 6000.0)
    ramp = np.clip(np.log2(np.maximum(freqs, start_hz) / start_hz)
                   / np.log2(top / start_hz), 0.0, 1.0)
    return env_db + gain_db * ramp[None, :]


def f0_track(x: np.ndarray, sr: int, n_fft: int, hop: int,
             fmin: float = 70.0, fmax: float = 400.0) -> np.ndarray:
    """自相关基频轨迹（Hz），判为无声帧给 0。气声的残余谐波用它对齐。"""
    frames, _ = _frames(x, n_fft, hop)
    lo, hi = int(sr / fmax), int(sr / fmin)
    out = []
    for f in frames:
        f = f - f.mean()
        if np.mean(f ** 2) < 1e-10:
            out.append(0.0)
            continue
        ac = np.correlate(f, f, "full")[len(f) - 1:]
        ac = ac / (ac[0] + 1e-12)
        seg = ac[lo:min(hi, len(ac))]
        if seg.size == 0:
            out.append(0.0)
            continue
        k = int(np.argmax(seg)) + lo
        out.append(float(sr / k) if seg.max() > 0.3 else 0.0)
    f0 = np.asarray(out)
    # 中值平滑掉倍频跳变，避免合成时出现咔哒
    if len(f0) >= 5:
        med = np.array([np.median(f0[max(0, i - 2):i + 3]) for i in range(len(f0))])
        f0 = np.where(f0 > 0, med, 0.0)
    return f0


def _pulse_train(f0: np.ndarray, n: int, hop: int, sr: int) -> np.ndarray:
    """按帧基频铺一条脉冲串（谐波激励的载体）。"""
    p = np.zeros(n)
    for i, v in enumerate(f0):
        if v <= 0:
            continue
        period = sr / v
        if period < 2:
            continue
        idx = (i * hop + np.arange(0.0, hop, period) + period * 0.5).astype(int)
        idx = idx[(idx >= 0) & (idx < n)]
        p[idx] = 1.0
    return p


def _pink(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """1/f 噪声（房间底噪近似）。"""
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.maximum(np.fft.rfftfreq(n, 1.0 / sr), 20.0)
    spec /= np.sqrt(f)
    out = np.fft.irfft(spec, n=n)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12)


def _slow_modulation(n: int, sr: int, band: tuple[float, float],
                     rng: np.random.Generator) -> np.ndarray:
    """3–8 Hz 的随机慢包络（呼吸气流起伏），零均值、单位标准差。"""
    w = rng.standard_normal(n)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    m = (f >= band[0]) & (f <= band[1])
    spec[~m] = 0.0
    out = np.fft.irfft(spec, n=n)
    out = out / (np.std(out) + 1e-12)
    return out


def synth_rir(t60: float, sr: int, rng: np.random.Generator, pre_ms: float = 8.0) -> np.ndarray:
    """合成房间脉冲响应：指数衰减噪声（不含早反射细节，够用且可标定）。"""
    n = max(1, int(t60 * sr))
    t = np.arange(n) / sr
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / max(t60, 1e-3))
    pre = np.zeros(int(pre_ms * sr / 1000))
    h = np.concatenate([pre, h])
    return h / (np.sqrt(np.sum(h ** 2)) + 1e-12)


def _rms_dbfs(x: np.ndarray) -> float:
    if len(x) == 0:
        return -120.0
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12))


# ---------------------------------------------------------------- 主变换


def whisperize(x: np.ndarray, sr: int | None = None,
               params: BreathParams | None = None) -> np.ndarray:
    """正常语音 → 气声（相位/滤波实现，无训练）。

    输入输出都是 float32 单声道；`params.sr` 与 `sr` 不一致时按 sr 处理（以 sr 为准）。
    """
    p = params or BreathParams()
    sr = int(sr or p.sr)
    if sr != p.sr:
        p = replace(p, sr=sr)
    rng = np.random.default_rng(p.seed)
    x = np.asarray(x, dtype=np.float64)
    if len(x) < p.n_fft * 2:
        return x.astype(np.float32)

    env_db, freqs = envelope_db(x, p)
    env_db = _env_smear(env_db, p.env_smear_ms, p.hop, sr)
    env_db = _flatten_tilt(env_db, freqs, p.tilt_flat)
    env_db = _valley_fill(env_db, freqs, p.valley_fill_db)
    env_db = _env_jitter(env_db, p.env_jitter_db, rng)
    env_db = _hf_lift(env_db, freqs, p.hf_gain_db, p.hf_start_hz)
    env = 10.0 ** (env_db / 20.0)

    win = _win(p.n_fft)
    frames, pad = _frames(x, p.n_fft, p.hop)
    n_frames = frames.shape[0]
    out_len = frames.shape[0] * p.hop + p.n_fft

    # 1) 噪声激励：每帧全带随机相位
    phase = rng.uniform(-np.pi, np.pi, env.shape)
    noise = np.fft.irfft(env * np.exp(1j * phase), n=p.n_fft, axis=1)

    # 2) 谐波残余：脉冲串 → 同一个包络滤波
    f0 = f0_track(x, sr, p.n_fft, p.hop)
    if p.hnr_db > -30 and np.any(f0 > 0):
        pulses = _pulse_train(f0, out_len, p.hop, sr)
        pf, _ = _frames(pulses, p.n_fft, p.hop)
        pf = pf[:env.shape[0]]
        if pf.shape[0] < env.shape[0]:  # 帧数对齐（尾部补零）
            pf = np.pad(pf, ((0, env.shape[0] - pf.shape[0]), (0, 0)))
        harm = np.fft.irfft(env * np.fft.rfft(pf * win, n=p.n_fft, axis=1),
                            n=p.n_fft, axis=1)
        ratio = 10.0 ** (p.hnr_db / 10.0)
        w_h = float(np.sqrt(ratio / (1.0 + ratio)))
        w_n = float(np.sqrt(1.0 / (1.0 + ratio)))
        # 脉冲串本身能量远大于噪声帧，先按帧 RMS 对齐再混合
        scale = (np.sqrt(np.mean(noise ** 2, axis=1)) + 1e-12) / \
                (np.sqrt(np.mean(harm ** 2, axis=1)) + 1e-12)
        exc = w_n * noise + w_h * harm * scale[:, None]
    else:
        exc = noise

    # 3) OLA 重建
    out = np.zeros(out_len)
    wsum = np.zeros(out_len)
    for i in range(n_frames):
        s = i * p.hop
        out[s:s + p.n_fft] += exc[i] * win
        wsum[s:s + p.n_fft] += win ** 2
    y = out / np.maximum(wsum, 1e-8)
    y = y[pad:pad + len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))

    # 4) 呼吸气流调制
    if p.am_depth > 0:
        mod = _slow_modulation(len(y), sr, p.am_hz, rng)
        y = y * np.clip(1.0 + p.am_depth * mod, 0.15, None)

    # 5) 可选混响（录音链，不是气声本身）
    if p.reverb_t60 > 0 and p.reverb_wet > 0:
        h = synth_rir(p.reverb_t60, sr, rng)
        wet = np.convolve(y, h)[:len(y)]
        y = (1 - p.reverb_wet) * y + p.reverb_wet * wet * (
            np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(wet ** 2)) + 1e-12))

    # 6) 电平对齐
    cur = _rms_dbfs(y)
    y = y * 10 ** ((p.target_rms_dbfs - cur) / 20.0)

    # 7) 房间/麦克风噪声底
    if p.bed_dbfs is not None:
        if p.bed_kind == "white":
            bed = rng.standard_normal(len(y))
            bed /= np.sqrt(np.mean(bed ** 2)) + 1e-12
        else:
            bed = _pink(len(y), sr, rng)
        y = y + bed * 10 ** (p.bed_dbfs / 20.0)

    # 8) 首尾淡入淡出，避免咔哒
    n_f = int(p.fade_ms * sr / 1000)
    if n_f > 0 and len(y) > 2 * n_f:
        ramp = np.linspace(0.0, 1.0, n_f)
        y[:n_f] *= ramp
        y[-n_f:] *= ramp[::-1]
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.999:
        y = y * (0.999 / peak)
    return y.astype(np.float32)


# ---------------------------------------------------------------- 声学体检


def acoustic_stats(x: np.ndarray, sr: int = DEFAULT_SR) -> dict:
    """气声声学统计：HNR、有声帧、谱倾斜、谱质心、能量调制、电平、VAD 裁剪。

    和 `tools/synth_whisper.py:acoustic` 保持同口径（32 ms 帧 / 自相关峰值），
    另外补了谱倾斜、谱质心、能量调制与产品 VAD 的裁剪比例。
    """
    from . import vad

    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return {"hnr_db": None, "voiced_ratio": 0.0, "tilt_db_oct": None,
                "centroid_hz": None, "energy_mod_db": None, "rms_dbfs": -120.0,
                "duration": 0.0, "vad_keep": 0.0, "vad_trim": 0.0}
    win, hop = int(sr * 0.032), int(sr * 0.010)
    hnr, energy, cents, tilts = [], [], [], []
    n_fft = 512
    winf = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    for i in range(0, max(1, len(x) - win), hop):
        f = x[i:i + win]
        if len(f) < win:
            break
        e = float(np.mean(f ** 2))
        energy.append(e)
        if e < 1e-10:
            continue
        fx = f - f.mean()
        ac = np.correlate(fx, fx, "full")[len(fx) - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(sr / 400), min(int(sr / 70), len(ac))
        peak = float(np.max(ac[lo:hi])) if hi > lo else 0.0
        hnr.append(10 * np.log10(max(peak, 1e-6) / max(1e-6, 1 - peak)))
        seg = np.zeros(n_fft)
        m = min(n_fft, len(f))
        seg[:m] = f[:m] * winf[:m]
        mag = np.abs(np.fft.rfft(seg))
        tot = mag.sum() + 1e-12
        cents.append(float((freqs * mag).sum() / tot))
        # 帧内谱倾斜：对 log 幅度在 200–6000 Hz 上做线性回归
        band = (freqs >= 200) & (freqs <= 6000)
        lf = np.log2(freqs[band] / 200.0)
        ly = np.log10(mag[band] + 1e-9)
        if lf.size > 8:
            lf0 = lf - lf.mean()
            tilts.append(float((ly - ly.mean()) @ lf0 / (lf0 ** 2).sum() * 20.0))
    h = np.asarray(hnr)
    e = np.asarray(energy)
    active = e > (np.max(e) * 0.01) if len(e) else np.zeros(0, dtype=bool)
    voiced = active[:len(h)] & (h > 8)
    db = vad.to_db(np.sqrt(np.maximum(e, 1e-12)))
    act_db = db[active] if active.any() else db
    trimmed = vad.trim_adaptive(x, sr)
    keep = len(trimmed) / max(1, len(x))
    return {
        "hnr_db": round(float(np.median(h)), 1) if len(h) else None,
        "voiced_ratio": round(float(voiced.mean()), 3) if len(voiced) else 0.0,
        "tilt_db_oct": round(float(np.median(tilts)), 1) if tilts else None,
        "centroid_hz": round(float(np.median(cents)), 0) if cents else None,
        "energy_mod_db": round(float(np.std(act_db)), 1) if len(act_db) else None,
        "rms_dbfs": round(_rms_dbfs(x), 1),
        "duration": round(len(x) / sr, 2),
        "vad_keep": round(float(keep), 3),
        "vad_trim": round(float(1.0 - keep), 3),
    }
