"""把 data/bench_zh.tsv 生成 tools/recorder/js/sentences.js，保证录音页与评测集对齐。

    python tools/recorder/gen_sentences.py

句子编号（001–050）、类别、文本原样照搬；改评测集后重跑一次即可。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TSV = ROOT / "data" / "bench_zh.tsv"
OUT = Path(__file__).resolve().parent / "js" / "sentences.js"


def main() -> None:
    rows = []
    for line in TSV.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sid, cat, text = line.split("\t", 2)
        rows.append({"id": sid.strip(), "category": cat.strip(), "text": text.strip()})
    body = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in rows)
    OUT.write_text(
        "// 由 tools/recorder/gen_sentences.py 从 data/bench_zh.tsv 生成，请勿手改。\n"
        f"// {len(rows)} 句；编号/类别/文本与评测集一致。\n"
        "export const BUILTIN_SENTENCES = [\n" + body + "\n];\n",
        encoding="utf-8",
    )
    print(f"{len(rows)} 句 -> {OUT}")


if __name__ == "__main__":
    main()
