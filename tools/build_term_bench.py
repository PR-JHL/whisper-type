"""S3 词表评测集构建：100 词（人名/地名/术语）-> 离线 TTS -> 正常朗读 + 合成气声。

为什么要单独建集：`data/bench_zh.tsv` 只有 10 句人名地名，词量不够衡量「个人词表/术语」，
也无法算词表召回。这里用本地 VITS（sherpa-onnx，离线、无需 key）合成 100 句，
每句恰好含 1 个目标词（见 `data/term_bench_zh.tsv`），再复用 `synth_whisper.whisperize`
做气声化，产出与 `bench-local-*` 同规格的 16k WAV。

用法：
    python tools/build_term_bench.py \
        --tts-dir /home/trae/models/tts/vits-zh-hf-fanchen-C \
        --out /home/trae/whisper-s3/term-bench

产出：
    <out>/normal/001.wav … 100.wav     正常朗读
    <out>/whisper/001.wav … 100.wav    合成气声
    <out>/manifest.jsonl               {id, category, word, ref, wav, source}
评测：
    python tools/eval_protocol.py --manifest <out>/manifest.jsonl \
        --vad-modes adaptive --text-fixes off,lexicon \
        --lexicon data/lexicon_term_bench.json --vocab data/term_bench_vocab.txt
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

from synth_whisper import save_wav, whisperize  # noqa: E402

MANIFEST = ROOT / "data" / "term_bench_zh.tsv"


def make_tts(d: Path) -> sherpa_onnx.OfflineTts:
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(d / "vits-zh-hf-fanchen-C.onnx"),
                lexicon=str(d / "lexicon.txt"),
                tokens=str(d / "tokens.txt"),
                dict_dir=str(d / "dict"),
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


def load_terms() -> list[tuple[str, str, str, str]]:
    rows = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sid, cat, word, text = line.split("\t", 3)
            rows.append((sid, cat, word, text))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts-dir", default="/home/trae/models/tts/vits-zh-hf-fanchen-C")
    ap.add_argument("--out", default="/home/trae/whisper-s3/term-bench")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    normal_dir, gas_dir = out / "normal", out / "whisper"
    normal_dir.mkdir(parents=True, exist_ok=True)
    gas_dir.mkdir(parents=True, exist_ok=True)

    tts = make_tts(Path(args.tts_dir))
    rows = load_terms()
    if args.limit:
        rows = rows[: args.limit]
    items, sr, t0 = [], None, time.time()
    for sid, cat, word, text in rows:
        a = tts.generate(text, sid=0, speed=1.0)
        x = np.asarray(a.samples, dtype=np.float32)
        sr = int(a.sample_rate)
        normal = x / max(1e-9, np.max(np.abs(x))) * 0.7
        gas = whisperize(normal, sr, lifter_ms=2.2, seed=int(sid)) * 0.6
        save_wav(normal_dir / f"{sid}.wav", normal, sr)
        save_wav(gas_dir / f"{sid}.wav", gas, sr)
        for src, d in (("normal", normal_dir), ("whisper", gas_dir)):
            items.append({"id": sid, "category": cat, "word": word, "ref": text,
                          "wav": str(d / f"{sid}.wav"), "source": src,
                          "noise": None, "noise_split": "term", "snr_db": None,
                          "seed": None, "sr": sr, "silence": False})
        print(f"{sid} {cat} {word} {len(x)/sr:.2f}s", flush=True)

    mp = out / "manifest.jsonl"
    mp.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n",
                  encoding="utf-8")
    print(f"\n{len(rows)} 词 × 2 源 = {len(items)} 条 · SR {sr} · {time.time()-t0:.0f}s")
    print("manifest:", mp)


if __name__ == "__main__":
    main()
