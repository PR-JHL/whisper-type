"""气声模拟器单测：时长/电平/确定性/气声特征/参数单调性/与旧版体检口径一致性。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from whispertype import breathsim  # noqa: E402

SR = 16000


def tone(seconds: float = 2.0, f0: float = 140.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    """带谐波和共振峰包络的“类语音”测试信号（不需要真录音）。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    # 基频随时间轻微起伏 + 振幅按音节起伏
    f = f0 * (1.0 + 0.05 * np.sin(2 * np.pi * 0.7 * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    x = np.zeros_like(t)
    for k, gain in enumerate((1.0, 0.6, 0.4, 0.25, 0.15), start=1):
        x += gain * np.sin(k * phase)
    # 三个共振峰（简单带通加权）
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    env = np.zeros_like(freqs)
    for fc, bw, a in ((700, 130, 1.0), (1200, 160, 0.7), (2600, 250, 0.4)):
        env += a * np.exp(-0.5 * ((freqs - fc) / bw) ** 2)
    x = np.fft.irfft(spec * (env + 0.05), n=len(x))
    amp = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 2.5 * t))
    x = x * amp
    x += 1e-4 * rng.standard_normal(len(x))
    return (0.2 * x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)


def envelope_contrast(x: np.ndarray, p: breathsim.BreathParams) -> float:
    """逐帧包络的峰谷对比（dB 标准差）——越小说明共振峰被填平得越厉害。"""
    env_db, _ = breathsim.envelope_db(x, p)
    return float(np.median(np.std(env_db, axis=1)))


@pytest.fixture(scope="module")
def speech() -> np.ndarray:
    return tone(2.0)


def test_length_and_sr_kept(speech):
    out = breathsim.whisperize(speech, SR)
    assert out.shape == speech.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_deterministic_with_seed(speech):
    a = breathsim.whisperize(speech, SR, breathsim.BreathParams(seed=7))
    b = breathsim.whisperize(speech, SR, breathsim.BreathParams(seed=7))
    c = breathsim.whisperize(speech, SR, breathsim.BreathParams(seed=8))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_whisper_characteristics(speech):
    out = breathsim.whisperize(speech, SR)
    st = breathsim.acoustic_stats(out, SR)
    assert st["voiced_ratio"] == 0.0        # 没有稳定基频
    assert st["hnr_db"] is not None and st["hnr_db"] < 0.0
    assert st["energy_mod_db"] is not None and st["energy_mod_db"] > 1.0


def test_level_follows_target(speech):
    for target in (-43.0, -33.0):
        out = breathsim.whisperize(speech, SR, breathsim.BreathParams(target_rms_dbfs=target))
        rms = 20 * np.log10(np.sqrt(np.mean(out.astype(np.float64) ** 2)) + 1e-12)
        assert abs(rms - target) < 2.0


def test_formants_kept_spectral_similarity(speech):
    """不开抖动/填谷/平滑时，输出包络应与输入包络高度相关（共振峰被保留）。"""
    p = breathsim.BreathParams(env_smear_ms=0.0, valley_fill_db=0.0, env_jitter_db=0.0)
    out = breathsim.whisperize(speech, SR, p)
    ein, freqs = breathsim.envelope_db(speech, p)
    eout, _ = breathsim.envelope_db(out, p)
    band = freqs <= 3500
    cors = [np.corrcoef(a[band], b[band])[0, 1] for a, b in zip(ein, eout)]
    assert float(np.median(cors)) > 0.8


def test_valley_fill_reduces_contrast(speech):
    p0 = breathsim.BreathParams(valley_fill_db=0.0, env_smear_ms=0.0, env_jitter_db=0.0)
    p1 = breathsim.BreathParams(valley_fill_db=16.0, env_smear_ms=0.0, env_jitter_db=0.0)
    c0 = envelope_contrast(breathsim.whisperize(speech, SR, p0), p0)
    c1 = envelope_contrast(breathsim.whisperize(speech, SR, p1), p1)
    assert c1 < c0


def test_smear_widens_transitions(speech):
    """包络时间平滑后，相邻帧包络差变小（过渡更糊）。"""
    p0 = breathsim.BreathParams(env_smear_ms=0.0, valley_fill_db=0.0, env_jitter_db=0.0)
    p1 = breathsim.BreathParams(env_smear_ms=120.0, valley_fill_db=0.0, env_jitter_db=0.0)
    for p in (p0, p1):
        env, _ = breathsim.envelope_db(breathsim.whisperize(speech, SR, p), p)
        diff = float(np.median(np.abs(np.diff(env, axis=0))))
        if p is p0:
            base = diff
        else:
            assert diff < base


def test_noise_bed_raises_floor(speech):
    quiet = breathsim.whisperize(speech, SR, breathsim.BreathParams(bed_dbfs=-70.0))
    loud = breathsim.whisperize(speech, SR, breathsim.BreathParams(bed_dbfs=-40.0))
    from whispertype import vad

    assert vad.noise_floor_db(loud, SR) > vad.noise_floor_db(quiet, SR) + 5


def test_tilt_flattening_lowers_slope(speech):
    p0 = breathsim.BreathParams(tilt_flat=0.0, env_smear_ms=0.0, valley_fill_db=0.0,
                                env_jitter_db=0.0, hf_gain_db=0.0)
    p1 = breathsim.BreathParams(tilt_flat=1.0, env_smear_ms=0.0, valley_fill_db=0.0,
                                env_jitter_db=0.0, hf_gain_db=0.0)
    def slope(p):
        env, freqs = breathsim.envelope_db(breathsim.whisperize(speech, SR, p), p)
        return breathsim.spectral_tilt_db_per_oct(env, freqs)
    assert slope(p1) > slope(p0) + 2.0


def test_acoustic_stats_matches_legacy(speech):
    """与 tools/synth_whisper.py:acoustic 同口径（同音频 HNR 应几乎一致）。"""
    from synth_whisper import acoustic

    out = breathsim.whisperize(speech, SR)
    a = breathsim.acoustic_stats(out, SR)
    b = acoustic(out, SR)
    assert a["voiced_ratio"] == b["voiced_ratio"]
    assert abs(a["hnr_db"] - b["hnr_db"]) < 0.2
    assert abs(a["rms_dbfs"] - b["rms_dbfs"]) < 0.6


def test_short_and_empty_input_safe():
    short = np.zeros(200, dtype=np.float32)
    assert breathsim.whisperize(short, SR).shape == short.shape
    assert breathsim.whisperize(np.zeros(0, dtype=np.float32), SR).size == 0
    st = breathsim.acoustic_stats(np.zeros(0, dtype=np.float32), SR)
    assert st["vad_trim"] == 0.0


def test_reverb_off_is_identity_path(speech):
    base = breathsim.whisperize(speech, SR, breathsim.BreathParams(seed=3))
    wet0 = breathsim.whisperize(speech, SR, breathsim.BreathParams(seed=3, reverb_t60=0.3,
                                                                   reverb_wet=0.0))
    assert np.array_equal(base, wet0)


def test_runtime_budget(speech):
    import time

    t0 = time.perf_counter()
    breathsim.whisperize(speech, SR)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"2 秒音频合成耗时 {elapsed:.2f}s，超出预算"
