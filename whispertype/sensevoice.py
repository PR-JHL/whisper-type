"""SenseVoiceSmall（sherpa-onnx）识别引擎。

为什么加它：真实气声上 faster-whisper small 的 CER 是 70.8%，SenseVoiceSmall 是 50.1%，
而 SenseVoice 在 CPU 上还更快（ONNX int8）。所以默认引擎换成 SenseVoice，whisper 保留可选。

模型：csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17（约 230MB）
第一次用会下载到 ~/.whispertype/models/sensevoice/。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .asr import ASRResult
from .audio import TARGET_SR, resample_to
from .config import MODELS_DIR, Config

SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
# 同一个仓库给两档权重：int8（默认，230MB）/ fp32（938MB，只用于量化损失对照）
MODEL_FILES = {"int8": "model.int8.onnx", "float32": "model.onnx"}


def model_dir() -> Path:
    return MODELS_DIR / "sensevoice"


def model_file(cfg: Config | None = None) -> Path:
    """按 cfg.compute_type 选权重文件；未知取值回落 int8（产品默认不变）。"""
    ctype = str(getattr(cfg, "compute_type", "int8") or "int8").lower()
    return model_dir() / MODEL_FILES.get(ctype, MODEL_FILES["int8"])


def ensure_model(cfg: Config | None = None) -> Path:
    """模型不在本地就下载（支持 hf-mirror）。"""
    d = model_dir()
    model, tokens = model_file(cfg), d / "tokens.txt"
    if model.exists() and tokens.exists():
        return d
    from huggingface_hub import snapshot_download

    endpoint = (cfg.hf_endpoint if cfg else "") or "https://hf-mirror.com"
    os.environ.setdefault("HF_ENDPOINT", endpoint)
    size = "约 230MB" if model.name == MODEL_FILES["int8"] else "约 938MB"
    print(f"[sensevoice] 下载模型 {model.name} 到 {d}（{size}，首次需要一点时间）", flush=True)
    snapshot_download(repo_id=SENSEVOICE_REPO, local_dir=str(d),
                      allow_patterns=[model.name, "tokens.txt"])
    return d


class SenseVoiceASR:
    """和 whispertype.asr.ASR 同样的 transcribe() 接口，方便上层无感切换。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._rec = None

    @property
    def loaded(self) -> bool:
        return self._rec is not None

    def load(self) -> None:
        if self._rec is not None:
            return
        import sherpa_onnx

        d = ensure_model(self.cfg)
        model = model_file(self.cfg)
        print(f"[sensevoice] 加载模型（CPU {model.name}，{d}）", flush=True)
        self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model),
            tokens=str(d / "tokens.txt"),
            num_threads=self.cfg.cpu_threads or 4,
            use_itn=bool(getattr(self.cfg, "itn", True)),
            language=self.cfg.language or "zh",
        )
        print("[sensevoice] 就绪", flush=True)

    def transcribe(self, audio: np.ndarray, sr: int = TARGET_SR) -> ASRResult:
        if self._rec is None:
            self.load()
        x = np.asarray(audio, dtype=np.float32)
        if sr != TARGET_SR:  # pragma: no cover - 调用方应已重采样
            x = resample_to(x, sr, TARGET_SR)
        duration = len(x) / TARGET_SR
        t0 = time.perf_counter()
        stream = self._rec.create_stream()
        stream.accept_waveform(TARGET_SR, x)
        self._rec.decode_stream(stream)
        out = stream.result
        text = str(out.text or "").strip()
        elapsed = time.perf_counter() - t0
        # 上层只用到「一整句」的结果；这里给一个等价的分段，保持接口一致
        segments = [{"start": 0.0, "end": duration, "text": text,
                     "avg_logprob": 0.0, "no_speech_prob": 0.0}] if text else []
        # 逐字时间戳 + 语言/事件/情感标签：SenseVoice 不给后验（ys_log_probs 为空），
        # 置信度只能靠这些可计算量代理，见 confidence.py。
        return ASRResult(
            text=text,
            language=self.cfg.language or "zh",
            duration=duration,
            elapsed=elapsed,
            segments=segments,
            tokens=list(getattr(out, "tokens", []) or []),
            timestamps=[float(t) for t in (getattr(out, "timestamps", []) or [])],
            emotion=getattr(out, "emotion", None),
            event=getattr(out, "event", None),
            detected_language=getattr(out, "lang", None),
        )

    def transcribe_file(self, path: str | Path) -> ASRResult:
        from .audio import load_wav

        rec = load_wav(path)
        return self.transcribe(rec.samples, rec.samplerate)