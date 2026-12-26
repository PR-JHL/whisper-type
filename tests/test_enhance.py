import numpy as np
import pytest

from whispertype import audio, enhance
from whispertype.config import Config


def _tone(freq=440, seconds=1.0, sr=16000, amp=0.2):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_make_denoiser_off():
    assert enhance.make_denoiser("off") is None
    assert enhance.make_denoiser("") is None


def test_make_denoiser_wet_parse():
    d = enhance.make_denoiser("gtcrn:0.3")
    assert d is not None and d.backend == "gtcrn" and d.wet == pytest.approx(0.3)
    d2 = enhance.make_denoiser("dpdfnet")
    assert d2 is not None and d2.wet == pytest.approx(enhance.DEFAULT_WET)
    with pytest.raises(ValueError):
        enhance.make_denoiser("rnnoise")


def test_wet_zero_is_identity():
    x = _tone()
    d = enhance.Denoiser("gtcrn", wet=0.0)
    assert np.array_equal(d(x, 16000), x)  # wet=0 不装载、不改动


def test_mix_dry_wet_and_short_output():
    dry = np.ones(1000, dtype=np.float32)
    wet_sig = np.zeros(900, dtype=np.float32)  # 模拟模型少给尾帧
    out = enhance.mix_dry_wet(dry, wet_sig, 0.5)
    assert len(out) == len(dry)
    assert out[0] == pytest.approx(0.5)   # 干湿各半
    assert out[-1] == pytest.approx(1.0)  # 尾巴保留干声


def test_call_uses_infer_and_records_stats(monkeypatch):
    x = _tone(seconds=0.5)
    d = enhance.Denoiser("gtcrn", wet=1.0)
    monkeypatch.setattr(d, "_infer", lambda sig, sr: np.zeros_like(sig))
    d._impl = object()  # 绕过装载
    y = d(x, 16000)
    assert np.allclose(y, 0.0)
    assert d.stats.calls == 1
    assert d.stats.audio_seconds == pytest.approx(len(x) / 16000)
    assert d.stats.cpu_seconds >= 0.0
    assert 0.0 <= d.stats.cpu_rtf < 0.5


def test_prepare_applies_explicit_denoiser(monkeypatch):
    """前端接在 prepare 里：不传时不介入，传入后必须改变输出但长度一致。"""
    cfg = Config.load().merged(vad_mode="none", denoise="off")
    x = _tone(seconds=1.0)
    base = audio.prepare(x, 16000, cfg, vad_mode="none")

    d = enhance.Denoiser("gtcrn", wet=1.0)
    monkeypatch.setattr(d, "_infer", lambda sig, sr: np.zeros_like(sig))
    d._impl = object()
    out = audio.prepare(x, 16000, cfg, vad_mode="none", denoiser=d)
    assert len(out) == len(base)
    assert np.max(np.abs(out)) < np.max(np.abs(base))


def test_get_denoiser_off_by_default():
    cfg = Config.load().merged(denoise="off")
    assert enhance.get_denoiser(cfg) is None


def test_get_denoiser_missing_model_falls_back(monkeypatch):
    """模型缺失 + 下载失败时回退干声（返回 None），不抛错阻塞识别。"""
    import whispertype.config as cf

    monkeypatch.setattr(cf, "MODELS_DIR", cf.APP_DIR / "__nonexistent_models__")

    def boom(_url, _path):
        raise OSError("offline")

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlretrieve", boom)
    cfg = Config.load().merged(denoise="gtcrn", denoise_wet=0.5)
    assert enhance.get_denoiser(cfg) is None
