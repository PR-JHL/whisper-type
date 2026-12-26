"""Phase 0 S0 评测协议：一条命令产出冻结口径的报告。

口径（协议 phase0-v1，改动必须升版本号）：
- 归一化：两侧都走 whispertype.metrics.normalize（去中英标点/空白、ASCII 小写），
  不做数字/ITN 映射；ITN 固定关闭（--itn 才会打开，且写进报告）。
- 静音样本：参考为空的样本单列并剔除出 CER 汇总；空识别（hyp 为空）仍计入 CER
  （按删除算），同时单列统计。
- VAD：固定 whispertype.audio.prepare -> vad.trim(margin=10dB, pad=0.12s, floor=-55dBFS)，
  记录每句裁剪比例和「VAD 判无语音」次数。
- 指标：CER（按字汇总）+ 替换/删除/插入、P50/P95 延迟、RTF、峰值 RSS、版本与模型指纹。
- 确定性：同一 WAV 重复 N 次（默认 3），CER 极差门限 0.3 pt。

一条命令（缺失数据集时自动构建）：
    python tools/eval_protocol.py --build \
        --dataset-out /home/trae/whisper-phase0/ds \
        --source normal=/home/trae/whisper-baseline/bench-local-normal \
        --source whisper=/home/trae/whisper-baseline/bench-local-whisper \
        --build-limit 12 --repeat 3 \
        --json-out baseline/results_phase0/snr_multinoise.json \
        --md-out baseline/results_phase0/snr_multinoise.md

评测已有 WAV 目录（ref 取自 data/bench_zh.tsv）：
    python tools/eval_protocol.py --wav-dir normal=.../bench-local-normal \
        --wav-dir whisper=.../bench-local-whisper --repeat 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from whispertype import audio, vad  # noqa: E402
from whispertype.asr import make_asr  # noqa: E402
from whispertype.config import Config  # noqa: E402
from whispertype.metrics import NORMALIZE_VERSION, normalize, report  # noqa: E402
from whispertype.textproc import clean  # noqa: E402

PROTOCOL = "phase0-v1"
CER_RANGE_GATE_PT = 0.3
DEFAULT_OUT = ROOT / "baseline" / "results_phase0"


# ---------------------------------------------------------------- 工具


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


def peak_rss_mb() -> float | None:
    """进程峰值 RSS（MB）。resource 是 Unix-only，Windows 上返回 None 并标注待补。"""
    try:
        import resource
    except Exception:
        return None
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return val / (1024 * 1024)
    return val / 1024


def git_info() -> dict:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, timeout=5
            ).stdout.strip()
        except Exception:
            return ""

    commit = run("git", "rev-parse", "HEAD")
    dirty = run("git", "status", "--porcelain")
    return {
        "commit": commit[:12] if commit else None,
        "dirty_files": len([x for x in dirty.splitlines() if x.strip()]),
    }


def pkg_versions() -> dict:
    from importlib.metadata import version

    out = {}
    for dist in ("numpy", "scipy", "sherpa-onnx", "faster-whisper", "ctranslate2",
                 "huggingface_hub"):
        try:
            out[dist] = version(dist)
        except Exception:
            out[dist] = None
    return out


def model_fingerprint(cfg: Config) -> dict:
    """模型权重指纹：路径 + 大小 + sha256，保证「同一模型」可核对。"""
    engine = getattr(cfg, "engine", "sensevoice")
    path: Path | None = None
    if engine == "whisper":
        from whispertype.asr import _local_snapshot

        local = _local_snapshot(cfg.model)
        if local:
            path = Path(local) / "model.bin"
    else:
        from whispertype.sensevoice import model_dir

        path = model_dir() / "model.int8.onnx"
    if path is None or not path.exists():
        return {"path": str(path) if path else None, "sha256": None, "size_mb": None}
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            size += len(chunk)
    return {"path": str(path), "size_mb": round(size / 1e6, 1), "sha256": h.hexdigest()}


# ---------------------------------------------------------------- 数据加载


def load_refs_tsv() -> dict[str, str]:
    refs = {}
    for line in (ROOT / "data" / "bench_zh.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sid, _cat, text = line.split("\t", 2)
            refs[sid] = text
    return refs


def items_from_manifest(path: Path, limit: int) -> list[dict]:
    base = path.parent
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        wav = Path(r["wav"])
        r["wav_path"] = str(wav if wav.is_absolute() else base / wav)
        r.setdefault("source", Path(path.parent).name)
        r.setdefault("snr_db", None)
        r.setdefault("noise", None)
        r.setdefault("noise_split", None)
        r.setdefault("seed", None)
        items.append(r)
    if not limit:
        return items
    # limit 按「句子」算而不是按行：同一句的不同 SNR/种子要么全测要么全不测
    keep: list[str] = []
    for r in items:
        if r["id"] not in keep:
            keep.append(r["id"])
            if len(keep) >= limit:
                break
    keep_set = set(keep)
    return [r for r in items if r["id"] in keep_set]


def items_from_dirs(specs: list[str], limit: int) -> list[dict]:
    """label=dir 形式：ref 从 data/bench_zh.tsv 取，label 里的 snr+N 当作 SNR 档。"""
    import re

    refs = load_refs_tsv()
    items = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--wav-dir 需要 label=dir 形式，收到 {spec!r}")
        label, d = spec.split("=", 1)
        d = Path(d).expanduser()
        if not d.is_dir():
            raise SystemExit(f"--wav-dir 目录不存在：{d}")
        m = re.search(r"snr([+-]?\d+)", label)
        snr_db = int(m.group(1)) if m else None
        source = re.sub(r"[-_]?snr[+-]?\d+", "", label) or label
        for sid, ref in refs.items():
            wav = d / f"{sid}.wav"
            if wav.exists():
                items.append({
                    "id": sid, "ref": ref, "wav_path": str(wav),
                    "source": source, "noise": None, "noise_split": "legacy",
                    "snr_db": snr_db, "seed": None, "category": None,
                })
    if limit:
        keep: list[str] = []
        for r in items:
            if r["id"] not in keep:
                keep.append(r["id"])
                if len(keep) >= limit:
                    break
        keep_set = set(keep)
        items = [r for r in items if r["id"] in keep_set]
    return items


def group_label(item: dict) -> str:
    parts = [str(item.get("source") or "wav")]
    if item.get("noise"):
        parts.append(f"{item['noise']}({item.get('noise_split') or '?'})")
    snr = item.get("snr_db")
    parts.append(f"{snr:+d}dB" if snr is not None else "clean")
    return " / ".join(parts)


def group_order(item: dict) -> tuple:
    split = item.get("noise_split") or ""
    rank = {"tuning": 0, "holdout": 1}.get(split, 2)
    snr = item.get("snr_db")
    return (str(item.get("source") or ""), rank, str(item.get("noise") or ""),
            -999 if snr is None else snr)


# ---------------------------------------------------------------- 评测


def frozen_config(args) -> Config:
    """所有影响结果的开关都显式写死，避免被本机 config.json 带偏。"""
    cfg = Config.load().merged(
        engine=args.engine,
        model=args.model,
        itn=bool(args.itn),
        vad_margin_db=args.vad_margin,
        language="zh",
        compute_device=args.compute_device,
        compute_type=args.compute_type,
    )
    return cfg


def evaluate(items: list[dict], cfg: Config, repeat: int) -> tuple[list[dict], dict]:
    asr = make_asr(cfg)
    t0 = time.perf_counter()
    asr.load()
    load_seconds = time.perf_counter() - t0

    results = []
    for n, item in enumerate(items, 1):
        path = Path(item["wav_path"])
        if not path.exists():
            print(f"[eval] 缺文件 {path}", flush=True)
            continue
        rec = audio.load_wav(path)
        raw_seconds = len(rec.samples) / max(1, rec.samplerate)
        raw16 = audio.resample_to(rec.samples, rec.samplerate, audio.TARGET_SR)
        x = audio.prepare(rec.samples, rec.samplerate, cfg)
        prep_seconds = len(x) / audio.TARGET_SR
        # 用裁剪前的原始音频判「VAD 能不能找到语音」，裁剪后判会失真
        speech = vad.has_speech(raw16, audio.TARGET_SR, margin_db=cfg.vad_margin_db)

        cers, latencies, texts = [], [], []
        for _ in range(max(1, repeat)):
            res = asr.transcribe(x)
            text = clean(res.text)
            texts.append(text)
            cers.append(report(item["ref"], text)["cer"])
            latencies.append(res.elapsed * 1000.0)

        hyp = texts[0]
        rep = report(item["ref"], hyp)
        ref_norm = normalize(item["ref"])
        hyp_norm = normalize(hyp)
        excluded = not ref_norm or bool(item.get("silence"))
        row = {
            "id": item["id"],
            "category": item.get("category"),
            "ref": item["ref"],
            "hyp": hyp,
            "source": item.get("source"),
            "noise": item.get("noise"),
            "noise_split": item.get("noise_split"),
            "snr_db": item.get("snr_db"),
            "seed": item.get("seed"),
            "wav": str(path),
            "raw_seconds": round(raw_seconds, 3),
            "prepared_seconds": round(prep_seconds, 3),
            "trim_ratio": round(1.0 - prep_seconds / raw_seconds, 4) if raw_seconds else 0.0,
            "vad_speech": bool(speech),
            "ref_chars": rep["ref_chars"],
            "hyp_chars": rep["hyp_chars"],
            "edits": rep["edits"],
            "substitutions": rep["substitutions"],
            "deletions": rep["deletions"],
            "insertions": rep["insertions"],
            "cer": rep["cer"],
            "cer_repeats": cers,
            "cer_range_pt": round((max(cers) - min(cers)) * 100.0, 4),
            "latency_ms": [round(v, 2) for v in latencies],
            "excluded": excluded,
            "excluded_reason": "静音参考" if excluded else None,
            "empty_hyp": not hyp_norm,
        }
        results.append(row)
        if n % 20 == 0 or n == len(items):
            print(f"[eval] {n}/{len(items)} 最近 {row['id']} CER {row['cer']:.1%}", flush=True)

    return results, {"load_seconds": round(load_seconds, 2)}


def summarize(rows: list[dict]) -> dict:
    used = [r for r in rows if not r["excluded"]]
    ref_chars = sum(r["ref_chars"] for r in used)
    edits = sum(r["edits"] for r in used)
    subs = sum(r["substitutions"] for r in used)
    dels = sum(r["deletions"] for r in used)
    ins = sum(r["insertions"] for r in used)
    lats = [v for r in used for v in r["latency_ms"]]
    dur = sum(r["prepared_seconds"] for r in used)
    return {
        "items": len(used),
        "excluded": len(rows) - len(used),
        "ref_chars": ref_chars,
        "edits": edits,
        "cer": edits / ref_chars if ref_chars else 0.0,
        "mean_cer": float(np.mean([r["cer"] for r in used])) if used else 0.0,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "sub_rate": subs / ref_chars if ref_chars else 0.0,
        "del_rate": dels / ref_chars if ref_chars else 0.0,
        "ins_rate": ins / ref_chars if ref_chars else 0.0,
        "latency_p50_ms": pct(lats, 50),
        "latency_p95_ms": pct(lats, 95),
        "rtf_p50": pct([v / 1000.0 / max(1e-6, r["prepared_seconds"])
                        for r in used for v in r["latency_ms"]], 50),
        "trim_ratio": float(np.mean([r["trim_ratio"] for r in used])) if used else 0.0,
        "vad_silent": sum(1 for r in used if not r["vad_speech"]),
        "empty_hyp": sum(1 for r in used if r["empty_hyp"]),
        "audio_seconds": round(dur, 2),
    }


def build_groups(rows: list[dict]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        buckets.setdefault(group_order(r), []).append(r)
    groups = []
    for key in sorted(buckets):
        rs = buckets[key]
        s = summarize(rs)
        s.update({
            "label": group_label(rs[0]),
            "source": rs[0].get("source"),
            "noise": rs[0].get("noise"),
            "noise_split": rs[0].get("noise_split"),
            "snr_db": rs[0].get("snr_db"),
        })
        groups.append(s)
    return groups


# ---------------------------------------------------------------- 报告


def render_md(payload: dict, max_detail: int) -> str:
    env, model, summary = payload["env"], payload["model"], payload["summary"]
    groups = payload["groups"]
    det = payload["determinism"]
    L = [
        "# Phase 0 评测报告（协议 " + payload["protocol"]["name"] + "）",
        "",
        f"生成时间 {env['timestamp']} · 引擎 `{env['config']['engine']}`"
        + (f"（whisper `{env['config']['model']}`）" if env["config"]["engine"] == "whisper"
           else "（SenseVoiceSmall int8, sherpa-onnx）"),
        "",
        "## 1. 冻结口径",
        "",
        f"- 文本归一化：`{payload['protocol']['normalization']}`（{NORMALIZE_VERSION}）",
        f"- ITN：`{'开' if env['config']['itn'] else '关'}`；数字/单位不做中英映射",
        "- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER",
        f"- VAD：{payload['protocol']['vad']}",
        f"- SNR 定义：{payload['protocol']['snr_definition']}",
        f"- 确定性门限：同一 WAV 重复 {det['repeat']} 次，CER 极差 < {det['gate_pt']} pt",
        "",
        "## 2. 环境与模型指纹",
        "",
        f"- Python {env['python']} · {env['platform']}",
        f"- 仓库 commit `{env['git']['commit']}`（未提交文件 {env['git']['dirty_files']} 个，"
        "工作区改动未提交）",
        "- 依赖：" + "、".join(f"{k}={v}" for k, v in env["packages"].items() if v),
        f"- 模型：`{model['path']}`",
        f"- 模型 sha256：`{model['sha256']}`（{model['size_mb']} MB）",
        f"- 配置：{json.dumps(env['config'], ensure_ascii=False)}",
        f"- 峰值 RSS：{(str(env['peak_rss_mb']) + ' MB') if env['peak_rss_mb'] is not None else '不可用（Windows 待真机补）'}",
        f"- 模型加载耗时：{env['load_seconds']} s",
        "",
        "## 3. 汇总",
        "",
        f"- 有效句数 {summary['items']}（剔除静音 {summary['excluded']}），"
        f"参考字数 {summary['ref_chars']}",
        f"- **总体 CER {summary['cer']:.2%}**（句均 {summary['mean_cer']:.2%}）",
        f"- 替换 {summary['sub_rate']:.2%} · 删除 {summary['del_rate']:.2%} · "
        f"插入 {summary['ins_rate']:.2%}",
        f"- 延迟 P50 {summary['latency_p50_ms']:.0f} ms · P95 {summary['latency_p95_ms']:.0f} ms "
        f"· RTF P50 {summary['rtf_p50']:.3f}",
        f"- VAD 平均裁剪 {summary['trim_ratio']:.1%}，判无语音 {summary['vad_silent']} 句，"
        f"空识别 {summary['empty_hyp']} 句",
        "",
        "## 4. 分档结果",
        "",
        "| 组 | 句数 | CER | SUB | DEL | INS | P50 ms | P95 ms | 裁剪 | 空识别 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g in groups:
        L.append(
            f"| {g['label']} | {g['items']} | {g['cer']:.2%} | {g['sub_rate']:.2%} | "
            f"{g['del_rate']:.2%} | {g['ins_rate']:.2%} | {g['latency_p50_ms']:.0f} | "
            f"{g['latency_p95_ms']:.0f} | {g['trim_ratio']:.0%} | {g['empty_hyp']} |"
        )

    L += [
        "",
        "## 5. 确定性复测",
        "",
        f"- 最大 CER 极差 {det['max_cer_range_pt']:.3f} pt（门限 {det['gate_pt']} pt）："
        f"**{'通过' if det['passed'] else '未通过'}**",
        f"- 超限样本：{len(det['violations'])}",
    ]
    for v in det["violations"][:10]:
        L.append(f"  - {v['id']}: 极差 {v['cer_range_pt']:.3f} pt")

    silence = payload["silence"]
    L += ["", "## 6. 静音/空识别单列", ""]
    if silence:
        L += ["| 句子 | 类型 | 参考 | 识别 |", "|---|---|---|---|"]
        for s in silence[:max_detail]:
            L.append(f"| {s['id']} | {s['excluded_reason'] or '空识别'} | {s['ref']} | "
                     f"{s['hyp'] or '（空）'} |")
        if len(silence) > max_detail:
            L.append(f"\n（共 {len(silence)} 条，这里只列前 {max_detail} 条，全量见 JSON）")
    else:
        L.append("（本批次没有静音参考或空识别样本）")

    worst = sorted([r for r in payload["items"] if not r["excluded"]],
                   key=lambda r: r["cer"], reverse=True)[:max_detail]
    L += ["", f"## 7. 最差 {len(worst)} 句明细", "",
          "| 句子 | 组 | 参考 | 识别 | CER |", "|---|---|---|---|---|"]
    for r in worst:
        L.append(f"| {r['id']} | {group_label(r)} | {r['ref']} | {r['hyp'] or '（空）'} | "
                 f"{r['cer']:.1%} |")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- 主流程


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0 评测协议（冻结口径 + 一条命令出报告）")
    ap.add_argument("--manifest", help="数据集 manifest.jsonl")
    ap.add_argument("--wav-dir", action="append", default=[], metavar="label=dir",
                    help="已有 WAV 目录，可多次给；ref 从 data/bench_zh.tsv 取")
    ap.add_argument("--build", action="store_true", help="先构建低 SNR 数据集再评测")
    ap.add_argument("--dataset-out", help="--build 的输出目录")
    ap.add_argument("--source", action="append", default=[], metavar="name=dir",
                    help="--build 的源 WAV 目录，可多次给")
    ap.add_argument("--noise-dir", action="append", default=[], metavar="name=dir",
                    help="--build 的真实录音噪声目录（作为留出噪声）")
    ap.add_argument("--build-limit", type=int, default=0, help="--build 只用前 N 句")
    ap.add_argument("--snr", default="-5,0,5,10,20")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--engine", default="sensevoice", choices=["sensevoice", "whisper"])
    ap.add_argument("--model", default="small")
    ap.add_argument("--itn", action="store_true", help="打开 ITN（默认关闭，冻结点）")
    ap.add_argument("--vad-margin", type=float, default=10.0, help="VAD 门限 dB（冻结 10）")
    ap.add_argument("--compute-device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--repeat", type=int, default=3, help="同一 WAV 重复次数")
    ap.add_argument("--limit", type=int, default=0, help="只评测前 N 条")
    ap.add_argument("--max-detail", type=int, default=15)
    ap.add_argument("--json-out")
    ap.add_argument("--md-out")
    ap.add_argument("--from-json", help="只按已有 JSON 重渲染 MD（不重新识别）")
    args = ap.parse_args()

    if args.from_json:
        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        md_out = Path(args.md_out or Path(args.from_json).with_suffix(".md"))
        md_out.write_text(render_md(payload, args.max_detail), encoding="utf-8")
        print(f"报告：{md_out}")
        return

    if args.build:
        if not args.dataset_out:
            raise SystemExit("--build 需要 --dataset-out")
        from build_snr_bench import build, parse_sources

        manifest = build(
            out_dir=Path(args.dataset_out),
            sources=parse_sources(args.source),
            snrs=tuple(int(x) for x in args.snr.split(",") if x.strip()),
            seeds=tuple(int(x) for x in args.seeds.split(",") if x.strip()),
            limit=args.build_limit,
            noise_dirs=parse_sources(args.noise_dir) if args.noise_dir else None,
        )
        if args.manifest and Path(args.manifest) != manifest:
            print(f"[eval] 注意：--build 产出 {manifest}，忽略 --manifest {args.manifest}")
        args.manifest = str(manifest)

    if args.manifest:
        items = items_from_manifest(Path(args.manifest), args.limit)
    elif args.wav_dir:
        items = items_from_dirs(args.wav_dir, args.limit)
    else:
        raise SystemExit("需要 --manifest 或 --wav-dir（或 --build）")
    if not items:
        raise SystemExit("没有可评测的样本")

    cfg = frozen_config(args)
    print(f"[eval] {len(items)} 条 · engine={cfg.engine} itn={cfg.itn} "
          f"vad_margin={cfg.vad_margin_db} repeat={args.repeat}", flush=True)
    rows, timing = evaluate(items, cfg, args.repeat)

    summary = summarize(rows)
    groups = build_groups(rows)
    max_range = max((r["cer_range_pt"] for r in rows), default=0.0)
    violations = [r for r in rows if r["cer_range_pt"] >= CER_RANGE_GATE_PT]
    silence = [r for r in rows if r["excluded"] or r["empty_hyp"]]

    rss = peak_rss_mb()
    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "git": git_info(),
        "packages": pkg_versions(),
        "config": {
            "engine": cfg.engine,
            "model": cfg.model if cfg.engine == "whisper" else None,
            "itn": bool(cfg.itn),
            "vad_margin_db": cfg.vad_margin_db,
            "target_dbfs": cfg.target_dbfs,
            "compute_device": cfg.compute_device,
            "compute_type": cfg.compute_type,
            "language": cfg.language,
        },
        "peak_rss_mb": None if rss is None else round(rss, 1),
        "load_seconds": timing["load_seconds"],
    }
    payload = {
        "protocol": {
            "name": PROTOCOL,
            "normalization": "strip_punct -> lower -> 去空白（metrics.normalize）",
            "itn_frozen": False,
            "vad": "prepare(): 16k 重采样+60Hz 高通+trim(margin=10dB, pad=0.12s, "
                   "floor=-55dBFS)，裁完不足 0.1s 保留原段",
            "silence_policy": "参考为空的样本剔除并单列；空识别计入 CER（按删除）",
            "snr_definition": "语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）",
            "determinism_gate_pt": CER_RANGE_GATE_PT,
        },
        "env": env,
        "model": model_fingerprint(cfg),
        "summary": summary,
        "groups": groups,
        "determinism": {
            "repeat": args.repeat,
            "gate_pt": CER_RANGE_GATE_PT,
            "max_cer_range_pt": round(max_range, 4),
            "passed": max_range < CER_RANGE_GATE_PT,
            "violations": [{"id": r["id"], "cer_range_pt": r["cer_range_pt"]}
                           for r in violations],
        },
        "silence": [
            {"id": r["id"], "ref": r["ref"], "hyp": r["hyp"],
             "excluded_reason": r["excluded_reason"] or ("空识别" if r["empty_hyp"] else None)}
            for r in silence
        ],
        "items": rows,
    }

    stem = Path(args.manifest).parent.name if args.manifest else "wavdirs"
    json_out = Path(args.json_out or DEFAULT_OUT / f"{stem}_{cfg.engine}.json")
    md_out = Path(args.md_out or DEFAULT_OUT / f"{stem}_{cfg.engine}.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    md_out.write_text(render_md(payload, args.max_detail), encoding="utf-8")

    print("\n组\t\t\t句数\tCER\tSUB\tDEL\tINS\tP95ms\t裁剪")
    for g in groups:
        print(f"{g['label']:<34}{g['items']:>3}\t{g['cer']:6.1%}\t{g['sub_rate']:6.1%}\t"
              f"{g['del_rate']:6.1%}\t{g['ins_rate']:6.1%}\t{g['latency_p95_ms']:6.0f}\t"
              f"{g['trim_ratio']:5.0%}")
    print(f"\n总体 CER {summary['cer']:.2%} · 确定性极差 {max_range:.3f} pt "
          f"({'通过' if max_range < CER_RANGE_GATE_PT else '未通过'})")
    print(f"报告：{md_out}\n数据：{json_out}")


if __name__ == "__main__":
    main()
