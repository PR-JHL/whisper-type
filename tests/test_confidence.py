"""S5 置信度代理与低置信交互的单测（纯逻辑，不需要模型/音频设备）。"""

import numpy as np
import pytest

from whispertype import confidence
from whispertype.config import Config


def _speech_like(seconds=3.0, sr=16000, seed=0):
    """合成一段「说三个字、停一下」的音频：噪声 + 方波包络（带真实静音段）。"""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    gate = (np.sin(2 * np.pi * 1.2 * t) > 0).astype(np.float32)
    env = 0.02 + 0.98 * gate
    x = (rng.normal(0, 0.08, n) * env).astype(np.float32)
    return x


def _silence(seconds=3.0, sr=16000, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 0.002, int(seconds * sr))).astype(np.float32)


def _ts(n, step=0.22, start=0.15):
    return [start + i * step for i in range(n)]


def _cfg(**kw):
    return Config.load().merged(**kw)


def test_empty_text_scores_zero():
    conf = confidence.analyze(_speech_like(), 16000, "")
    assert conf["score"] == 0.0
    assert conf["reasons"] == ["empty"]


def test_normal_sentence_scores_high():
    x = _speech_like(3.0)
    text = "今天天气不错我们下午去公园走走吧"
    conf = confidence.analyze(x, 16000, text, timestamps=_ts(len(text)), emotion="<|NEUTRAL|>")
    assert conf["score"] >= 0.8, conf
    assert "silent" in conf["parts"]


def test_pure_noise_single_char_is_low_confidence():
    x = _silence(3.0)
    conf = confidence.analyze(x, 16000, "我", timestamps=[0.4])
    assert conf["score"] < 0.8
    assert confidence.should_reject(conf, _cfg(conf_enable=True, conf_threshold=0.8))


def test_repetition_and_digits_penalised():
    x = _speech_like(4.0)
    bad = confidence.analyze(x, 16000, "好的好的好的好的二三三五五的三五",
                             timestamps=_ts(17), emotion="<|HAPPY|>")
    good = confidence.analyze(x, 16000, "今天天气不错我们下午去公园走走吧",
                              timestamps=_ts(16), emotion="<|NEUTRAL|>")
    assert bad["score"] < good["score"]
    assert bad["parts"]["rep"] < good["parts"]["rep"]
    digits = confidence.analyze(x, 16000, "二三三五五三五二三", timestamps=_ts(9))
    assert digits["parts"]["digit"] < 1.0


def test_very_short_audio_with_text_is_penalised():
    x = _speech_like(0.5)
    conf = confidence.analyze(x, 16000, "好的", timestamps=[0.05, 0.3])
    assert conf["parts"]["short"] < 1.0


def test_missing_timestamps_do_not_crash():
    conf = confidence.analyze(_speech_like(2.0), 16000, "帮我看看这个报错")
    assert conf["features"]["silent_ratio"] is None
    assert 0.0 <= conf["score"] <= 1.0


def test_disabled_confidence_never_rejects_or_triggers():
    conf = confidence.analyze(_silence(3.0), 16000, "我")
    cfg = _cfg(conf_enable=False)
    assert confidence.should_reject(conf, cfg) is False
    assert confidence.second_pass(conf, cfg) is None


def test_thresholds_are_monotone():
    cfg = _cfg(conf_enable=True, conf_threshold=0.8, conf_trigger=0.4)
    low = {"score": 0.3, "reasons": ["speech"]}
    high = {"score": 0.95, "reasons": []}
    assert confidence.should_reject(low, cfg) and not confidence.should_reject(high, cfg)
    assert confidence.second_pass(low, cfg) and confidence.second_pass(high, cfg) is None
    # 触发阈值得比拒识阈值更严：能触发二遍的句子一定也过不了拒识
    assert cfg.conf_trigger < cfg.conf_threshold


def test_candidates_include_original_and_dedup():
    cfg = _cfg(text_fix="off")
    cands = confidence.candidates("谢谢谢谢谢谢", cfg)
    assert cands[0] == "谢谢谢谢谢谢"
    assert len(cands) == 2 and cands[1] == "谢"
    # 没有重复、也没有词库时只给原文
    assert confidence.candidates("今天天气不错", cfg) == ["今天天气不错"]


def test_blend_moves_score_with_agreement():
    base = {"score": 0.7, "parts": {}, "features": {}, "reasons": []}
    up = confidence.blend(base, 1.0)
    down = confidence.blend(base, 0.0)
    assert up["score"] > base["score"] > down["score"]
    assert up["agree"] == 1.0


def test_analyze_is_cheap():
    """代理计算要远低于识别耗时（单句 <20 ms），否则不配上产品路径。"""
    import time

    x = _speech_like(5.0)
    text = "帮我把这段代码改成异步的顺便加一个超时"
    confidence.analyze(x, 16000, text, timestamps=_ts(len(text)))  # 预热
    t0 = time.thread_time()
    for _ in range(5):
        confidence.analyze(x, 16000, text, timestamps=_ts(len(text)))
    assert (time.thread_time() - t0) / 5 * 1000 < 20
