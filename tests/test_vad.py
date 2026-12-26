from pathlib import Path

import numpy as np
import pytest

from whispertype import audio, vad


def _tone(freq=440, seconds=1.0, sr=16000, amp=0.2):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_silence_has_no_speech():
    x = np.zeros(16000, dtype=np.float32)
    assert not vad.has_speech(x, 16000)


def test_tone_burst_detected():
    x = np.concatenate([np.zeros(8000, np.float32), _tone(seconds=0.5), np.zeros(8000, np.float32)])
    assert vad.has_speech(x, 16000)
    assert 0.2 < vad.speech_ratio(x, 16000) < 0.8


def test_trim_removes_leading_trailing_silence():
    x = np.concatenate([np.zeros(16000, np.float32), _tone(seconds=0.5), np.zeros(16000, np.float32)])
    y = vad.trim(x, 16000, margin_db=10, pad=0.05)
    assert len(y) < len(x)
    assert len(y) > 0.5 * 16000 * 0.9


def test_levels():
    x = _tone(seconds=1.0, amp=0.5)
    assert -10 < vad.rms_db(x) < 0
    assert vad.peak_db(x) > -8
    assert vad.noise_floor_db(np.zeros(1000, np.float32), 16000) < -80


def test_trim_adaptive_refuses_half_trim():
    # 1s 语音 + 4s 静音：固定门限会裁到 20%，自适应宁可保留整段
    x = np.concatenate([_tone(seconds=1.0), np.zeros(4 * 16000, np.float32)])
    assert len(vad.trim_adaptive(x, 16000, pad=0.05)) == len(x)


def test_trim_adaptive_trims_clear_silence():
    x = np.concatenate([
        np.zeros(9600, np.float32), _tone(seconds=2.0), np.zeros(9600, np.float32),
    ])
    y = vad.trim_adaptive(x, 16000, pad=0.05)
    assert 2.0 * 16000 <= len(y) < len(x)


def test_prepare_vad_modes():
    from whispertype.config import Config

    cfg = Config()
    x = np.concatenate([np.zeros(16000, np.float32), _tone(seconds=2.0),
                        np.zeros(16000, np.float32)])
    none = audio.prepare(x, 16000, cfg, vad_mode="none")
    assert len(none) == len(x)
    energy = audio.prepare(x, 16000, cfg, vad_mode="energy")
    assert len(energy) < len(x) * 0.8
    with pytest.raises(ValueError):
        audio.prepare(x, 16000, cfg, vad_mode="bogus")


@pytest.mark.skipif(not vad.silero_model_path().exists(), reason="没下载 silero_vad.onnx")
def test_trim_silero_on_speech():
    rec = audio.load_wav(Path(__file__).parent / "data" / "tts_zh.wav")
    x = audio.resample_to(rec.samples, rec.samplerate, 16000)
    y = vad.trim_silero(x, 16000, pad=0.05)
    assert 0 < len(y) <= len(x)
