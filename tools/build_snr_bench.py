"""低 SNR 评测集构建（Phase 0 S0）。

链路：正常朗读 / 合成气声（多 source）× 调参噪声 + 留出噪声 × SNR −5/0/5/10/20 dB
× 多个噪声种子 → 16 kHz PCM16 WAV + manifest.jsonl。

设计要点：
- 标注 SNR 以「语音活动帧 RMS」为基准（20 ms 帧、高出噪声底 10 dB 的帧），
  不是整段 RMS，否则句首句尾静音会把实际 SNR 拉高。
- 调参噪声（tuning）与留出噪声（holdout）分开，调参只能看 tuning，验收只看 holdout，
  避免「在测试噪声上调参数」。
- 同一 (句子, 噪声, SNR, 种子) 的噪声实现由稳定 hash 决定，重复构建逐字节一致。

    python tools/build_snr_bench.py \
        --out /home/trae/whisper-phase0/ds \
        --source normal=/home/trae/whisper-baseline/bench-local-normal \
        --source whisper=/home/trae/whisper-baseline/bench-local-whisper \
        --limit 12

产出：
    ds/wav/<source>/<noise>/snr{+5,-5}/seed0/<id>.wav
    ds/manifest.jsonl
    ds/build.json
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import signal as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from whispertype import audio, vad  # noqa: E402

MANIFEST_TSV = ROOT / "data" / "bench_zh.tsv"

# 调参噪声：允许用来调 VAD / 前端参数
NOISE_TUNING = ("pink", "white")
# 留出噪声：只在验收时看，调参阶段不许看
NOISE_HOLDOUT = ("brown", "babble")

SNRS = (-5, 0, 5, 10, 20)
SEEDS = (0, 1, 2)
SR = 16000


def load_manifest_tsv(path: Path = MANIFEST_TSV) -> list[tuple[str, str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sid, cat, text = line.split("\t", 2)
            rows.append((sid, cat, text))
    return rows


def _rng(*parts) -> np.random.Generator:
    """由内容决定的随机源：同一组参数永远得到同一段噪声。"""
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def _bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    sos = sps.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sps.sosfilt(sos, x)


def _white(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n)


def _pink(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / sr)
    return np.fft.irfft(spec / np.sqrt(np.maximum(f, 20.0)), n=n)


def _brown(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    x = np.cumsum(rng.standard_normal(n))
    return x - np.linspace(x[0], x[-1], n)  # 去趋势，免得只剩直流


def _babble(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """类人声嘈杂：三个频带各自加音节包络与随机停顿（不是真人 babble）。"""
    t = np.arange(n) / sr
    out = np.zeros(n)
    for lo, hi, rate in ((250, 800, 4.5), (800, 2000, 3.5), (2000, 4000, 5.5)):
        band = _bandpass(rng.standard_normal(n), sr, lo, hi)
        env = 0.5 + 0.5 * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi))
        gate = (np.sin(2 * np.pi * rate / 3 * t + rng.uniform(0, 2 * np.pi)) > -0.2).astype(float)
        out += band * env * gate
    return out


_NOISE_FN = {"white": _white, "pink": _pink, "brown": _brown, "babble": _babble}


def make_noise(name: str, n: int, sr: int, seed: int) -> np.ndarray:
    x = _NOISE_FN[name](n, sr, _rng(name, seed, n))
    return x / (float(np.sqrt(np.mean(x ** 2))) + 1e-12)


def active_rms(x: np.ndarray, sr: int) -> float:
    """语音活动帧的 RMS：只统计高出噪声底 10 dB 的帧。"""
    rms = vad.frame_rms(x, sr)
    if rms.size == 0:
        return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2) + 1e-12))
    db = vad.to_db(rms)
    thr = float(np.percentile(db, 20)) + 10.0
    act = rms[db > thr]
    if act.size == 0:
        return float(np.sqrt(np.mean(rms ** 2)))
    return float(np.sqrt(np.mean(act ** 2)))


def mix_at_snr(speech: np.ndarray, sr: int, noise: np.ndarray, snr_db: float) -> np.ndarray:
    target = active_rms(speech, sr) / (10 ** (snr_db / 20.0))
    y = speech + noise[: len(speech)] * target
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.99:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def parse_sources(specs: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for s in specs:
        if "=" not in s:
            raise SystemExit(f"--source 需要 name=dir 形式，收到 {s!r}")
        name, d = s.split("=", 1)
        p = Path(d).expanduser()
        if not p.is_dir():
            raise SystemExit(f"source {name} 目录不存在：{p}")
        out[name] = p
    if not out:
        raise SystemExit("至少给一个 --source name=目录")
    return out


def load_noise_bank(specs: dict[str, Path]) -> dict[str, list[Path]]:
    """真实录音噪声（空录/环境声）按目录收集，作为留出噪声。"""
    bank: dict[str, list[Path]] = {}
    for name, d in specs.items():
        files = sorted(p for p in Path(d).expanduser().glob("*.wav"))
        if not files:
            raise SystemExit(f"噪声目录 {d} 下没有 WAV")
        bank[name] = files
    return bank


def real_noise(files: list[Path], n: int, sr: int, sid: str, seed: int) -> tuple[np.ndarray, str]:
    """从真实噪声库里按 (句子, 种子) 稳定挑一段，循环补齐到语音长度。"""
    f = files[zlib.crc32(f"{sid}|{seed}".encode()) % len(files)]
    rec = audio.load_wav(f)
    x = audio.resample_to(rec.samples, rec.samplerate, sr)
    if len(x) == 0:
        x = np.zeros(n, dtype=np.float32)
    x = np.tile(x, int(np.ceil(n / len(x))))[:n]
    return x / (float(np.sqrt(np.mean(x ** 2))) + 1e-12), f.name


def build(
    out_dir: Path,
    sources: dict[str, Path],
    snrs: tuple[int, ...] = SNRS,
    seeds: tuple[int, ...] = SEEDS,
    limit: int = 0,
    overwrite: bool = False,
    noise_dirs: dict[str, Path] | None = None,
    include_silence: bool = False,
    include_clean: bool = False,
) -> Path:
    """构建数据集，返回 manifest.jsonl 路径。"""
    rows = load_manifest_tsv()
    if limit:
        rows = rows[:limit]
    bank = load_noise_bank(noise_dirs or {})
    # (key, split, 显示名, 真实噪声文件列表)；真实录音噪声按留出噪声处理
    noises = [(n, "tuning", n, None) for n in NOISE_TUNING]
    noises += [(n, "holdout", n, None) for n in NOISE_HOLDOUT]
    noises += [(n, "holdout", n, files) for n, files in bank.items()]
    out_dir = Path(out_dir)
    manifest_path = out_dir / "manifest.jsonl"

    records: list[dict] = []
    missing: list[str] = []
    speech_levels: list[float] = []
    for source, src_dir in sources.items():
        for sid, cat, ref in rows:
            wav = src_dir / f"{sid}.wav"
            if not wav.exists():
                missing.append(f"{source}/{sid}.wav")
                continue
            rec = audio.load_wav(wav)
            speech = audio.resample_to(rec.samples, rec.samplerate, SR)
            speech_levels.append(active_rms(speech, SR))
            if include_clean:
                rel = Path("wav") / source / "clean" / f"{sid}.wav"
                dst = out_dir / rel
                if overwrite or not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    audio.save_wav(dst, speech, SR)
                records.append({
                    "id": sid, "category": cat, "ref": ref, "wav": str(rel),
                    "source": source, "noise": None, "noise_file": None,
                    "noise_split": "clean", "snr_db": None, "seed": None, "sr": SR,
                })
            for noise_name, split, display, files in noises:
                for snr_db in snrs:
                    for seed in seeds:
                        noise_file = None
                        if files:
                            noise, noise_file = real_noise(files, len(speech), SR, sid, seed)
                            key = f"{display}_{Path(noise_file).stem}"
                        else:
                            noise = make_noise(display, len(speech), SR, seed)
                            key = display
                        rel = (
                            Path("wav") / source / key
                            / f"snr{snr_db:+d}" / f"seed{seed}" / f"{sid}.wav"
                        )
                        dst = out_dir / rel
                        if overwrite or not dst.exists():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            audio.save_wav(dst, mix_at_snr(speech, SR, noise, snr_db), SR)
                        records.append({
                            "id": sid,
                            "category": cat,
                            "ref": ref,
                            "wav": str(rel),
                            "source": source,
                            "noise": display,
                            "noise_file": noise_file,
                            "noise_split": split,
                            "snr_db": snr_db,
                            "seed": seed,
                            "sr": SR,
                        })
        print(f"[build] {source}: {len(rows)} 句 × {len(noises)} 噪声 × {len(snrs)} SNR × "
              f"{len(seeds)} 种子", flush=True)

    silence_count = 0
    if include_silence:
        # 纯噪片段：噪声电平对齐所选句子的活动语音 RMS（等价 0 dB），用来测「误出字」
        ref_rms = float(np.median(speech_levels)) if speech_levels else 0.05
        n = int(3.0 * SR)
        for noise_name, split, display, files in noises:
            for seed in seeds:
                noise_file = None
                if files:
                    noise, noise_file = real_noise(files, n, SR, "silence", seed)
                    key = f"{display}_{Path(noise_file).stem}"
                else:
                    noise = make_noise(display, n, SR, seed)
                    key = display
                y = noise / (float(np.sqrt(np.mean(noise ** 2))) + 1e-12) * ref_rms
                rel = Path("wav") / "silence" / key / f"seed{seed}.wav"
                dst = out_dir / rel
                if overwrite or not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    audio.save_wav(dst, y.astype(np.float32), SR)
                records.append({
                    "id": f"silence_{key}_s{seed}", "category": "silence", "ref": "",
                    "wav": str(rel), "source": "silence", "noise": display,
                    "noise_file": noise_file, "noise_split": split, "snr_db": None,
                    "seed": seed, "sr": SR, "silence": True,
                })
                silence_count += 1
        rel = Path("wav") / "silence" / "digital" / "silence.wav"
        dst = out_dir / rel
        if overwrite or not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            audio.save_wav(dst, np.zeros(int(1.5 * SR), dtype=np.float32), SR)
        records.append({
            "id": "silence_digital", "category": "silence", "ref": "",
            "wav": str(rel), "source": "silence", "noise": "digital",
            "noise_file": None, "noise_split": "none", "snr_db": None,
            "seed": None, "sr": SR, "silence": True,
        })
        silence_count += 1
        print(f"[build] 纯噪/静音片段 {silence_count} 条（电平对齐活动语音 RMS）", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "schema": "phase0-snr-v1",
        "sr": SR,
        "snr_db": list(snrs),
        "seeds": list(seeds),
        "noise": {"tuning": list(NOISE_TUNING), "holdout": list(NOISE_HOLDOUT),
                  "real": {k: [p.name for p in v] for k, v in bank.items()}},
        "snr_basis": "语音活动帧 RMS（20ms 帧，噪声底 +10dB 以上）",
        "sources": {k: str(v) for k, v in sources.items()},
        "items": len(records),
        "silence_items": silence_count,
        "missing": missing,
    }
    (out_dir / "build.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] {len(records)} 条 -> {manifest_path}")
    if missing:
        print(f"[build] 缺 {len(missing)} 个源文件（例：{missing[:3]}）")
    return manifest_path


def main() -> None:
    ap = argparse.ArgumentParser(description="构建低 SNR 评测集（调参/留出噪声分离）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--source", action="append", default=[], metavar="name=dir",
                    help="源 WAV 目录，可多次给：normal=... whisper=...")
    ap.add_argument("--noise-dir", action="append", default=[], metavar="name=dir",
                    help="真实录音噪声目录（空录/环境声），作为留出噪声；可多次给")
    ap.add_argument("--snr", default=",".join(str(s) for s in SNRS), help="逗号分隔的 SNR dB")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS), help="逗号分隔的噪声种子")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 句")
    ap.add_argument("--include-silence", action="store_true",
                    help="额外生成纯噪/数字静音片段（测 VAD 误出字）")
    ap.add_argument("--include-clean", action="store_true",
                    help="额外保留不加噪的原始语音（T1 / clean 档）")
    ap.add_argument("--overwrite", action="store_true", help="重写已有 WAV")
    args = ap.parse_args()

    build(
        out_dir=Path(args.out),
        sources=parse_sources(args.source),
        snrs=tuple(int(x) for x in args.snr.split(",") if x.strip()),
        seeds=tuple(int(x) for x in args.seeds.split(",") if x.strip()),
        limit=args.limit,
        overwrite=args.overwrite,
        noise_dirs=parse_sources(args.noise_dir) if args.noise_dir else None,
        include_silence=args.include_silence,
        include_clean=args.include_clean,
    )


if __name__ == "__main__":
    main()
