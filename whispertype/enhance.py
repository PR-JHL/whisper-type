"""前端降噪（S2-2）：sherpa-onnx 内置 GTCRN / DPDFNet，本地 ONNX、CPU、单线程。

只做「降噪 + 干声混合（wet/dry）」，不改识别模型、不做训练：

    y = (1 - wet) * x + wet * denoise(x)

wet=0 等价于关闭；wet=1（全湿）会连气声摩擦音一起吃掉，实测 CER 明显变差，
所以默认上限建议 0.5。默认整体关闭（config.denoise="off"），模型首次使用才下载
（GTCRN 约 0.5 MB，DPDFNet 约 8.8 MB，均来自 k2-fsa/sherpa-onnx release）。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

BACKENDS = ("off", "gtcrn", "dpdfnet")
DEFAULT_WET = 0.5

MODEL_FILES = {
    "gtcrn": "gtcrn_simple.onnx",
    "dpdfnet": "dpdfnet_baseline.onnx",
}
MODEL_URLS = {
    "gtcrn": "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
             "speech-enhancement-models/gtcrn_simple.onnx",
    "dpdfnet": "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
               "speech-enhancement-models/dpdfnet_baseline.onnx",
}
MODEL_LICENSES = {
    "gtcrn": "Apache-2.0（k2-fsa/sherpa-onnx 发布，GTCRN 上游同许可）",
    "dpdfnet": "MIT/Apache-2.0 双许可（DeepFilterNet 上游）",
}


@dataclass
class Stats:
    """一次/累计降噪开销。

    cpu_seconds 用 time.thread_time()：只算调用线程的 CPU。用 process_time 会被
    onnxruntime 识别会话的线程池自旋污染（实测同一段音频从 0.2 s 虚高到 0.8 s）。
    """

    calls: int = 0
    audio_seconds: float = 0.0
    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0

    @property
    def cpu_rtf(self) -> float:
        """占单核的比例：降噪 CPU 秒 / 音频秒。"""
        return self.cpu_seconds / self.audio_seconds if self.audio_seconds else 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["cpu_rtf"] = round(self.cpu_rtf, 4)
        return d


def model_dir():  # noqa: ANN201
    from .config import MODELS_DIR

    return MODELS_DIR / "denoise"


def model_path(backend: str):  # noqa: ANN201
    return model_dir() / MODEL_FILES[backend]


def is_available(backend: str) -> bool:
    return backend == "off" or model_path(backend).exists()


def ensure_model(backend: str):
    """下载降噪模型（首次使用才触发）；离线环境失败时抛错，由调用方回退干声。"""
    if backend not in MODEL_FILES:
        raise ValueError(f"未知降噪后端 {backend!r}（可选 {', '.join(BACKENDS)}）")
    p = model_path(backend)
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[enhance] 下载 {backend} 降噪模型到 {p}", flush=True)
    import urllib.request

    urllib.request.urlretrieve(MODEL_URLS[backend], p)
    return p


def mix_dry_wet(dry: np.ndarray, wet_signal: np.ndarray, wet: float) -> np.ndarray:
    """按比例混合；模型输出可能比输入短（丢尾帧），尾巴保留干声。"""
    n = min(len(dry), len(wet_signal))
    out = np.array(dry, dtype=np.float32, copy=True)
    if n:
        out[:n] = (1.0 - wet) * dry[:n] + wet * wet_signal[:n]
    return out


class Denoiser:
    """一次装载、反复调用；只处理 16k 单声道 float32。"""

    def __init__(self, backend: str = "gtcrn", wet: float = DEFAULT_WET,
                 num_threads: int = 1) -> None:
        if backend not in MODEL_FILES:
            raise ValueError(f"未知降噪后端 {backend!r}（可选 {'/'.join(MODEL_FILES)}）")
        self.backend = backend
        self.wet = float(min(max(wet, 0.0), 1.0))
        self.num_threads = num_threads
        self.stats = Stats()
        self.load_seconds = 0.0
        self._impl = None

    # ---- 装载

    def load(self) -> "Denoiser":
        if self._impl is not None:
            return self
        import sherpa_onnx as so

        path = ensure_model(self.backend)
        model = so.OfflineSpeechDenoiserModelConfig()
        if self.backend == "gtcrn":
            model.gtcrn = so.OfflineSpeechDenoiserGtcrnModelConfig(model=str(path))
        else:
            model.dpdfnet = so.OfflineSpeechDenoiserDpdfNetModelConfig(model=str(path))
        model.num_threads = self.num_threads
        t0 = time.perf_counter()
        self._impl = so.OfflineSpeechDenoiser(so.OfflineSpeechDenoiserConfig(model=model))
        self.load_seconds = time.perf_counter() - t0
        return self

    @property
    def loaded(self) -> bool:
        return self._impl is not None

    # ---- 推理

    def _infer(self, x: np.ndarray, sr: int) -> np.ndarray:
        out = self._impl(x, sr)
        return np.asarray(out.samples, dtype=np.float32)

    def __call__(self, x: np.ndarray, sr: int = 16000) -> np.ndarray:
        """输入 16k float32，返回同长度干湿混合结果；开销记在 self.stats。"""
        x = np.asarray(x, dtype=np.float32)
        if len(x) == 0 or self.wet <= 0.0:
            return x
        if self._impl is None:
            self.load()
        audio_seconds = len(x) / float(sr)
        p0, w0 = time.thread_time(), time.perf_counter()
        y = self._infer(x, sr)
        self.stats.calls += 1
        self.stats.audio_seconds += audio_seconds
        self.stats.cpu_seconds += time.thread_time() - p0
        self.stats.wall_seconds += time.perf_counter() - w0
        return mix_dry_wet(x, y, self.wet)

    # ---- 展示

    def describe(self) -> str:
        return f"{self.backend}@wet{self.wet:.2f}"


_CACHE: dict[tuple, Denoiser] = {}
_WARNED: set[str] = set()


def make_denoiser(spec: str, num_threads: int = 1) -> Denoiser | None:
    """spec 形如 `off` / `gtcrn` / `gtcrn:0.5` / `dpdfnet:0.3`。off 返回 None。"""
    spec = (spec or "off").strip().lower()
    if spec in ("off", "", "none"):
        return None
    backend, _, wet = spec.partition(":")
    if backend not in MODEL_FILES:
        raise ValueError(f"未知前端 {spec!r}（可选 off/{'/'.join(MODEL_FILES)}）")
    w = float(wet) if wet else DEFAULT_WET
    key = (backend, w, num_threads)
    if key not in _CACHE:
        _CACHE[key] = Denoiser(backend, wet=w, num_threads=num_threads)
    return _CACHE[key]


def get_denoiser(cfg) -> Denoiser | None:  # noqa: ANN001
    """按配置取降噪器；模型缺失/装载失败时打印一次警告并回退干声。"""
    spec = getattr(cfg, "denoise", "off") or "off"
    wet = getattr(cfg, "denoise_wet", DEFAULT_WET)
    if spec in ("off", "", "none") or wet <= 0.0:
        return None
    den = make_denoiser(f"{spec}:{wet}" if ":" not in str(spec) else str(spec))
    if den is None:
        return None
    try:
        den.load()
    except Exception as e:  # 离线没模型 / ONNX 装载失败 -> 回退干声，不阻塞识别
        tag = f"{spec}:{wet}"
        if tag not in _WARNED:
            _WARNED.add(tag)
            print(f"[enhance] {spec} 降噪不可用（{e}），本次按干声处理", flush=True)
        return None
    return den
