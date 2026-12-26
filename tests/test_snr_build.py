"""低 SNR 数据集构建的关键口径：混音后的实际 SNR 要和标注一致。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from build_snr_bench import active_rms, make_noise, mix_at_snr  # noqa: E402

SR = 16000


def _speech() -> np.ndarray:
    t = np.arange(int(1.5 * SR)) / SR
    tone = 0.05 * np.sin(2 * np.pi * 300 * t)  # 幅度小，避免混音触发防削波缩放
    x = np.zeros(int(2.0 * SR), dtype=np.float32)
    x[int(0.25 * SR):int(0.25 * SR) + len(tone)] = tone
    return x


def test_active_rms_ignores_silence():
    x = _speech()
    full = float(np.sqrt(np.mean(x ** 2)))
    assert active_rms(x, SR) > full * 1.1  # 只看有声帧，应该明显高于整段 RMS


def test_mix_at_snr_matches_label():
    speech = _speech()
    noise = make_noise("white", len(speech), SR, 0)
    for snr_db in (-5, 0, 5, 10, 20):
        y = mix_at_snr(speech, SR, noise, snr_db)
        noise_part = y - speech
        measured = 20 * np.log10(active_rms(speech, SR) / (np.sqrt(np.mean(noise_part ** 2)) + 1e-12))
        assert abs(measured - snr_db) < 0.5, f"{snr_db}dB 实际 {measured:.2f}dB"


def test_mix_is_deterministic():
    speech = _speech()
    a = mix_at_snr(speech, SR, make_noise("pink", len(speech), SR, 3), 0)
    b = mix_at_snr(speech, SR, make_noise("pink", len(speech), SR, 3), 0)
    assert np.array_equal(a, b)
