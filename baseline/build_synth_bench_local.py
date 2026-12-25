"""基线数据构建：本地 TTS -> 正常朗读 / 气声化 / 加噪（不改仓库代码）。

复用 tools/synth_whisper.py 的 whisperize()/acoustic()，只把 TTS 换成离线的
sherpa-onnx VITS 中文模型，便于在 Linux/容器里无 key 复现。

    python baseline/build_synth_bench_local.py \
        --tts-dir /home/trae/models/tts/vits-zh-hf-fanchen-C \
        --out /home/trae/whisper-baseline

产出 bench-local-normal/、bench-local-whisper/、bench-local-whisper-snr{+10,+0,-5}/
和 synth_meta_local.json；评测用：
    python tools/benchmark.py --dir /home/trae/whisper-baseline/bench-local-whisper \
        --json-out baseline/results/bench-local-whisper.json \
        --md-out baseline/results/bench-local-whisper.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from synth_whisper import acoustic, save_wav, whisperize  # noqa: E402

MANIFEST = ROOT / "data" / "bench_zh.tsv"
SNRS = [10, 0, -5]


def load_manifest() -> list[tuple[str, str, str]]:
    rows = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sid, cat, text = line.split("\t", 2)
            rows.append((sid, cat, text))
    return rows


def make_tts(d: Path) -> sherpa_onnx.OfflineTts:
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(d / "vits-zh-hf-fanchen-C.onnx"),
                lexicon=str(d / "lexicon.txt"),
                tokens=str(d / "tokens.txt"),
                dict_dir=str(d / "dict"),
                # 关掉随机性，保证同一命令重复生成的音频逐字节一致
                noise_scale=0.0,
                noise_scale_w=0.0,
                length_scale=1.0,
            ),
            num_threads=4,
        ),
        rule_fsts=",".join(str(d / f) for f in ("phone.fst", "date.fst", "number.fst")),
        max_num_sentences=1,
    )
    return sherpa_onnx.OfflineTts(cfg)


def pink_noise(n: int, sr: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    x = np.fft.irfft(spec / np.sqrt(np.maximum(f, 20.0)), n=n)
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


def mix_snr(x: np.ndarray, sr: int, snr_db: float, seed: int) -> np.ndarray:
    noise = pink_noise(len(x), sr, seed)
    speech_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    y = x + noise * (speech_rms / (10 ** (snr_db / 20.0)))
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts-dir", default="/home/trae/models/tts/vits-zh-hf-fanchen-C")
    ap.add_argument("--out", default="/home/trae/whisper-baseline")
    args = ap.parse_args()
    tts_dir, out_root = Path(args.tts_dir), Path(args.out)

    rows = load_manifest()
    tts = make_tts(tts_dir)
    dirs = {
        "normal": out_root / "bench-local-normal",
        "whisper": out_root / "bench-local-whisper",
        **{f"snr{s:+d}": out_root / f"bench-local-whisper-snr{s:+d}" for s in SNRS},
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    meta, sr = [], None
    t0 = time.time()
    for sid, cat, text in rows:
        a = tts.generate(text, sid=0, speed=1.0)
        x = np.asarray(a.samples, dtype=np.float32)
        sr = int(a.sample_rate)
        normal = x / max(1e-9, np.max(np.abs(x))) * 0.7
        gas = whisperize(normal, sr, lifter_ms=2.2, seed=int(sid)) * 0.6
        save_wav(dirs["normal"] / f"{sid}.wav", normal, sr)
        save_wav(dirs["whisper"] / f"{sid}.wav", gas, sr)
        for s in SNRS:
            save_wav(dirs[f"snr{s:+d}"] / f"{sid}.wav", mix_snr(gas, sr, s, abs(int(sid) * 7 + s)), sr)
        meta.append({"id": sid, "category": cat, "ref": text, "sr": sr,
                     "normal": acoustic(normal, sr), "whisper": acoustic(gas, sr)})
        print(f"{sid} {cat} dur {len(x)/sr:.2f}s  gas HNR {meta[-1]['whisper']['hnr_db']}dB "
              f"voiced {meta[-1]['whisper']['voiced_ratio']:.0%}", flush=True)

    hp = [m["whisper"]["hnr_db"] for m in meta if m["whisper"]["hnr_db"] is not None]
    hv = [m["whisper"]["voiced_ratio"] for m in meta]
    meta_path = out_root / "synth_meta_local.json"
    meta_path.write_text(json.dumps({
        "tts_model": "vits-zh-hf-fanchen-C", "sr": sr, "snr_db": SNRS,
        "hnr_median_gas": float(np.median(hp)), "voiced_median_gas": float(np.median(hv)),
        "items": meta}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(rows)} 句 · {time.time()-t0:.0f}s · SR {sr} · "
          f"气声 HNR 中位 {np.median(hp):.1f}dB · 有声帧中位 {np.median(hv):.0%}")
    print("meta:", meta_path)


if __name__ == "__main__":
    main()
