"""S2-2 补充：前端降噪的客观去噪量（SI-SDR），不跑 ASR。

用法：
    python tools/exp_frontend_sisdr.py --manifest <ds_s2>/manifest.jsonl \
        --frontends gtcrn,dpdfnet --limit 50

对每条「clean 参考 + 加噪样本」配对算 SI-SDR：
    dry       ：加噪样本自己（基线）
    gtcrn/dpdfnet：降噪后（全湿，只看上限）
用来区分两件事：降噪到底有没有去噪（SI-SDR 升），以及去噪后 CER 是否真的变好
（后者看 eval_protocol 的 A/B）。本仓库 S2-2 结论是「后者没有」。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from whispertype import audio, enhance  # noqa: E402


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    if n == 0:
        return float("nan")
    ref, est = ref[:n].astype(np.float64), est[:n].astype(np.float64)
    alpha = float(np.dot(est, ref) / max(1e-12, np.dot(ref, ref)))
    target = alpha * ref
    noise = est - target
    return float(10.0 * np.log10(max(1e-12, np.sum(target**2)) / max(1e-12, np.sum(noise**2))))


def clean_path(item: dict) -> Path | None:
    """同源 clean 参考：wav/<source>/clean/<id>.wav。"""
    wav = Path(item["wav_path"])
    for parent in wav.parents:
        cand = parent / "clean" / f"{item['id']}.wav"
        if cand.exists():
            return cand
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="前端降噪 SI-SDR 客观去噪量")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frontends", default="gtcrn,dpdfnet")
    ap.add_argument("--limit", type=int, default=0, help="每种噪声×SNR 最多取 N 条")
    args = ap.parse_args()

    base = Path(args.manifest).parent
    items = [json.loads(x) for x in Path(args.manifest).read_text(encoding="utf-8").splitlines()
             if x.strip()]
    dens = {}
    for name in args.frontends.split(","):
        dens[name] = enhance.Denoiser(name.strip(), wet=1.0).load()

    buckets: dict[tuple, list[list[float]]] = {}
    counts: dict[tuple, int] = {}
    for it in items:
        if it.get("silence") or it.get("snr_db") is None:
            continue
        wav = Path(it["wav"])
        wav = wav if wav.is_absolute() else base / wav
        it["wav_path"] = str(wav)
        cp = clean_path(it)
        if cp is None:
            continue
        key = (it.get("source") or "wav", it.get("noise") or "-", int(it["snr_db"]))
        if args.limit and counts.get(key, 0) >= args.limit:
            continue
        counts[key] = counts.get(key, 0) + 1
        ref_rec = audio.load_wav(cp)
        ref = audio.resample_to(ref_rec.samples, ref_rec.samplerate, audio.TARGET_SR)
        rec = audio.load_wav(wav)
        x = audio.resample_to(rec.samples, rec.samplerate, audio.TARGET_SR)
        row = [si_sdr(ref, x)]
        for name, den in dens.items():
            row.append(si_sdr(ref, den(x, audio.TARGET_SR)))
        buckets.setdefault(key, []).append(row)

    names = ["dry"] + [n.strip() for n in args.frontends.split(",")]
    print("源\t噪声\tSNR\t" + "\t".join(names))
    totals: dict[tuple, list[list[float]]] = {}
    for key in sorted(buckets, key=lambda k: (k[0], k[1], -k[2])):
        rows = np.array(buckets[key], dtype=np.float64)
        means = np.nanmean(rows, axis=0)
        print(f"{key[0]}\t{key[1]}\t{key[2]:+d}\t" + "\t".join(f"{v:+.1f}" for v in means))
        totals.setdefault(key[:2], []).extend(buckets[key])
    print("\n按源×噪声汇总（SI-SDR dB，越大越好）")
    for key, rows in sorted(totals.items()):
        arr = np.array(rows, dtype=np.float64)
        print(f"{key[0]:>7} {key[1]:>7}\t" + "\t".join(f"{v:+.1f}" for v in np.nanmean(arr, axis=0)))


if __name__ == "__main__":
    main()
