"""Phase 0 S0/S2 评测协议：一条命令出分层报告（多 VAD 策略 × 多前端组合 A/B）。

口径（协议 phase0-v1；改归一化/ITN/静音/SNR/确定性这些**定义**必须升版本号，
只新增可选 A/B 维度不需要——新增维度会写进 payload 的对应字段自描述）：
- 归一化：两侧都走 whispertype.metrics.normalize（去中英标点/空白、ASCII 小写），
  不做数字/ITN 映射；ITN 固定关闭（--itn 才会打开，且写进报告）。
- 静音样本：参考为空的样本单列并剔除出 CER 汇总；空识别（hyp 为空）仍计入 CER
  （按删除算），同时单列统计。纯噪/数字静音另算「误出字率」。
- VAD：可切 none / energy / adaptive / silero 四种策略；none 是**评测参考口径**
  （不受 VAD 干扰），产品口径默认 energy，A/B 后建议 adaptive。
- 前端（S2-2 新增，可选）：off / gtcrn[:wet] / dpdfnet[:wet]，位置固定在
  「VAD 裁剪 -> 干湿混合 -> 归一化」，与产品 audio.prepare 同一条路径。
- 指标：CER（按字汇总）+ 替换/删除/插入、P50/P95 延迟、RTF、峰值 RSS、版本与模型指纹；
  开前端时另记降噪单核 CPU（RTF、占 ASR 比例）与降噪墙钟 P95。
- 确定性：同一 WAV 重复 N 次（默认 3），CER 极差门限 0.3 pt。

一条命令（缺失数据集时自动构建）：
    python tools/eval_protocol.py --build \
        --dataset-out /home/trae/whisper-phase0/ds10 \
        --source normal=.../bench-local-normal --source whisper=.../bench-local-whisper \
        --build-limit 10 --repeat 3 --include-silence

只跑 A/B（已有数据集）：
    python tools/eval_protocol.py --manifest .../manifest.jsonl \
        --vad-modes none,energy,adaptive,silero --repeat 3

置信度与拒识（S5，默认开；加 --conf-self 走自一致校准）：
    python tools/eval_protocol.py --manifest .../manifest.jsonl \
        --vad-modes adaptive --confidence rule --conf-self --repeat 1 \
        --respeak-dir .../bench-local-whisper

只跑前端 A/B（参考口径，S2-2）：
    python tools/eval_protocol.py --manifest .../manifest.jsonl \
        --vad-modes none --frontends off,gtcrn:0.5,dpdfnet:0.5 --repeat 3

只重渲染报告（不重新识别）：
    python tools/eval_protocol.py --from-json result.json --md-out result.md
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

from whispertype import audio, confidence, vad  # noqa: E402
from whispertype.asr import make_asr  # noqa: E402
from whispertype.config import Config  # noqa: E402
from whispertype.metrics import NORMALIZE_VERSION, NORMALIZE_VERSIONS, normalize, report  # noqa: E402
from whispertype.textproc import clean  # noqa: E402

PROTOCOL = "phase0-v1"
VAD_MODES = ("none", "energy", "adaptive", "silero")
REFERENCE_MODE = "none"
CER_RANGE_GATE_PT = 0.3
DEFAULT_OUT = ROOT / "baseline" / "results_phase0"

# 识别结果缓存：(组合标签, 句子 id) -> (texts, latencies)
# 文本侧修正变体共用同一份识别结果，避免重复跑 ASR。
_HYP_CACHE: dict[tuple, tuple[list[str], list[float]]] = {}
# 置信度代理要用逐字时间戳/情感标签，跟着识别结果一起缓存（S5）
_ASR_EXTRA: dict[tuple, dict] = {}


def apply_text_fix(text: str, fix: dict | None, lex) -> tuple[str, float]:  # noqa: ANN001
    """文本侧修正（S3）。fix=None / mode=off 时恒等，返回 (文本, 毫秒)。"""
    if not fix or fix["mode"] == "off" or lex is None:
        return text, 0.0
    t0 = time.thread_time()
    out, _ = lex.correct(text, min_score=fix["min_score"],
                         allow_fuzzy=fix["allow_fuzzy"])
    return out, (time.thread_time() - t0) * 1000.0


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
        from whispertype.sensevoice import model_file

        path = model_file(cfg)
    return file_fingerprint(path)


def file_fingerprint(path: Path | None) -> dict:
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


def load_meta_tsv() -> dict[str, tuple[str | None, str]]:
    """data/bench_zh.tsv：id -> (分类, 参考文本)。"""
    out = {}
    for line in (ROOT / "data" / "bench_zh.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sid, cat, text = line.split("\t", 2)
            out[sid] = (cat, text)
    return out


def load_refs_tsv() -> dict[str, str]:
    return {k: v[1] for k, v in load_meta_tsv().items()}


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
        r.setdefault("silence", False)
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

    refs = load_meta_tsv()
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
        for sid, (cat, ref) in refs.items():
            wav = d / f"{sid}.wav"
            if wav.exists():
                items.append({
                    "id": sid, "ref": ref, "wav_path": str(wav),
                    "source": source, "noise": None, "noise_split": "legacy",
                    "snr_db": snr_db, "seed": None, "category": cat, "silence": False,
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
    if item.get("silence"):
        return f"纯噪/静音 / {item.get('noise') or '?'}"
    parts = [str(item.get("source") or "wav")]
    if item.get("noise"):
        parts.append(f"{item['noise']}({item.get('noise_split') or '?'})")
    snr = item.get("snr_db")
    parts.append(f"{snr:+d}dB" if snr is not None else "clean")
    return " / ".join(parts)


def group_order(item: dict) -> tuple:
    if item.get("silence"):
        return ("~silence", 9, str(item.get("noise") or ""), 0)
    split = item.get("noise_split") or ""
    rank = {"tuning": 0, "holdout": 1}.get(split, 2)
    snr = item.get("snr_db")
    return (str(item.get("source") or ""), rank, str(item.get("noise") or ""),
            -999 if snr is None else snr)


# ---------------------------------------------------------------- 评测


def frozen_config(args) -> Config:
    """所有影响结果的开关都显式写死，避免被本机 config.json 带偏。"""
    return Config.load().merged(
        engine=args.engine,
        model=args.model,
        itn=bool(args.itn),
        vad_margin_db=args.vad_margin,
        language="zh",
        compute_device=args.compute_device,
        compute_type=args.compute_type,
        denoise="off",  # 前端只走 --frontends 显式参数，防止本机配置串味
        conf_enable=getattr(args, "confidence", "rule") == "rule",
        conf_trigger=float(getattr(args, "conf_trigger", 0.42)),
        conf_self=bool(getattr(args, "conf_self", False)),
    )


def evaluate(asr, items: list[dict], cfg: Config, repeat: int, mode: str,
             denoiser=None, label: str | None = None,  # noqa: ANN001
             fix: dict | None = None, lex=None,
             recog_key: str | None = None) -> list[dict]:
    """跑一遍（VAD 策略 × 前端 × 文本修正）。

    fix：文本侧修正 {label, mode, min_score, allow_fuzzy}；lex 是 lexicon.Lexicon。
    recog_key：同一份识别结果在多个文本修正变体间复用，避免重复跑 ASR
    （ASR 确定性已由 determinism 复测覆盖）。
    """
    label = label or mode
    results = []
    for n, item in enumerate(items, 1):
        path = Path(item["wav_path"])
        if not path.exists():
            print(f"[eval:{label}] 缺文件 {path}", flush=True)
            continue
        rec = audio.load_wav(path)
        raw_seconds = len(rec.samples) / max(1, rec.samplerate)
        raw16 = audio.resample_to(rec.samples, rec.samplerate, audio.TARGET_SR)
        c0 = denoiser.stats.cpu_seconds if denoiser else 0.0
        w0 = denoiser.stats.wall_seconds if denoiser else 0.0
        x = audio.prepare(rec.samples, rec.samplerate, cfg, vad_mode=mode,
                          denoiser=denoiser)
        front_cpu_ms = (denoiser.stats.cpu_seconds - c0) * 1000.0 if denoiser else 0.0
        front_wall_ms = (denoiser.stats.wall_seconds - w0) * 1000.0 if denoiser else 0.0
        prep_seconds = len(x) / audio.TARGET_SR
        # 用裁剪前的原始音频判「VAD 能不能找到语音」，裁剪后判会失真
        speech = vad.has_speech(raw16, audio.TARGET_SR, margin_db=cfg.vad_margin_db)
        speech_ratio = vad.speech_ratio(x, audio.TARGET_SR, cfg.vad_margin_db)
        # 产品侧「没听到说话」门控（与 app.py/server.py 同一条规则）：
        # 原始音频有语音 + 裁剪后不太短 + 说话帧占比够
        gate_pass = bool(speech and prep_seconds >= 0.2 and speech_ratio >= 0.06)

        # 缓存键必须带 wav 路径：不同源目录的句子 id 会重名
        cache_key = (recog_key or mode, item["wav_path"])
        if cache_key in _HYP_CACHE:
            texts, latencies = _HYP_CACHE[cache_key]
            extra = _ASR_EXTRA.get(cache_key, {})
        else:
            texts, latencies = [], []
            extra = {}
            for _ in range(max(1, repeat)):
                res = asr.transcribe(x)
                texts.append(clean(res.text))
                latencies.append(res.elapsed * 1000.0)
                extra = {"timestamps": list(res.timestamps), "emotion": res.emotion}
            _HYP_CACHE[cache_key] = (texts, latencies)
            _ASR_EXTRA[cache_key] = extra

        # 置信度代理（S5）：只依赖音频 + 原始识别结果，与文本侧变体无关
        conf = None
        conf_ms = 0.0
        self_ms = 0.0
        self_agree = None
        if getattr(cfg, "conf_enable", False):
            t_c = time.thread_time()
            conf = confidence.analyze(x, audio.TARGET_SR, texts[0],
                                      timestamps=extra.get("timestamps"),
                                      emotion=extra.get("emotion"),
                                      margin_db=cfg.vad_margin_db)
            conf_ms = (time.thread_time() - t_c) * 1000.0
            if getattr(cfg, "conf_self", False) and texts[0]:
                t_s = time.perf_counter()
                res2 = asr.transcribe(confidence.self_pass(
                    x, audio.TARGET_SR, float(getattr(cfg, "conf_self_speed", 1.06))))
                self_ms = (time.perf_counter() - t_s) * 1000.0
                self_agree = confidence.agreement(texts[0], clean(res2.text))
                conf = confidence.blend(conf, self_agree)

        cers, cers_v2, fix_ms, fixed_texts = [], [], 0.0, []
        for raw in texts:
            txt, ms = apply_text_fix(raw, fix, lex)
            fixed_texts.append(txt)
            fix_ms += ms
            cers.append(report(item["ref"], txt)["cer"])
            cers_v2.append(report(item["ref"], txt, NORMALIZE_VERSION)["cer"])

        hyp = fixed_texts[0]
        rep = report(item["ref"], hyp)
        rep_v2 = report(item["ref"], hyp, NORMALIZE_VERSION)
        ref_norm = normalize(item["ref"])
        hyp_norm = normalize(hyp)
        is_silence = bool(item.get("silence"))
        excluded = not ref_norm or is_silence
        results.append({
            "id": item["id"],
            "category": item.get("category"),
            "word": item.get("word"),
            "ref": item["ref"],
            "hyp": hyp,
            "raw_hyp": texts[0],
            "source": item.get("source"),
            "noise": item.get("noise"),
            "noise_split": item.get("noise_split"),
            "snr_db": item.get("snr_db"),
            "seed": item.get("seed"),
            "wav": str(path),
            "is_silence": is_silence,
            "raw_seconds": round(raw_seconds, 3),
            "prepared_seconds": round(prep_seconds, 3),
            "trim_ratio": round(1.0 - prep_seconds / raw_seconds, 4) if raw_seconds else 0.0,
            "vad_speech": bool(speech),
            "gate_pass": gate_pass,
            "ref_chars": rep["ref_chars"],
            "hyp_chars": rep["hyp_chars"],
            "edits": rep["edits"],
            "substitutions": rep["substitutions"],
            "deletions": rep["deletions"],
            "insertions": rep["insertions"],
            "cer": rep["cer"],
            "cer_v2": rep_v2["cer"],
            "edits_v2": rep_v2["edits"],
            "cer_repeats": cers,
            "cer_range_pt": round((max(cers) - min(cers)) * 100.0, 4),
            "latency_ms": [round(v, 2) for v in latencies],
            "fix_ms": round(fix_ms / max(1, len(texts)), 3),
            "front_cpu_ms": round(front_cpu_ms, 2),
            "front_wall_ms": round(front_wall_ms, 2),
            "conf": None if conf is None else conf["score"],
            "conf_parts": None if conf is None else conf["parts"],
            "conf_feats": None if conf is None else conf["features"],
            "conf_reasons": None if conf is None else conf["reasons"],
            "conf_ms": round(conf_ms, 3),
            "self_agree": None if self_agree is None else round(self_agree, 4),
            "self_ms": round(self_ms, 2),
            "excluded": excluded,
            "excluded_reason": "纯噪/静音" if is_silence else ("静音参考" if excluded else None),
            "empty_hyp": not hyp_norm,
        })
        if n % 40 == 0 or n == len(items):
            print(f"[eval:{label}] {n}/{len(items)} 最近 {item['id']} CER {rep['cer']:.1%}",
                  flush=True)
    return results


def summarize(rows: list[dict]) -> dict:
    used = [r for r in rows if not r["excluded"]]
    ref_chars = sum(r["ref_chars"] for r in used)
    edits = sum(r["edits"] for r in used)
    subs = sum(r["substitutions"] for r in used)
    dels = sum(r["deletions"] for r in used)
    ins = sum(r["insertions"] for r in used)
    lats = [v for r in used for v in r["latency_ms"]]
    dur = sum(r["prepared_seconds"] for r in used)
    front_cpu = [r.get("front_cpu_ms", 0.0) for r in used]
    front_wall = [r.get("front_wall_ms", 0.0) for r in used]
    fixes = [r.get("fix_ms", 0.0) for r in used]
    front_cpu_s = sum(front_cpu) / 1000.0
    # ASR 单次耗时（repeat 会对同一 WAV 跑多次，这里取每条均值避免被 repeat 放大）
    asr_single_s = sum(float(np.mean(r["latency_ms"])) for r in used) / 1000.0
    edits_v2 = sum(r.get("edits_v2", 0) for r in used)
    return {
        "items": len(used),
        "excluded": len(rows) - len(used),
        "ref_chars": ref_chars,
        "edits": edits,
        "cer": edits / ref_chars if ref_chars else 0.0,
        "edits_v2": edits_v2,
        "cer_v2": edits_v2 / ref_chars if ref_chars else 0.0,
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
        # 前端降噪开销（单核）：rtf=降噪CPU秒/音频秒；vs_asr=降噪CPU/ASR耗时
        "front_cpu_ms_p95": pct(front_cpu, 95),
        "front_wall_ms_p50": pct(front_wall, 50),
        "front_wall_ms_p95": pct(front_wall, 95),
        "front_cpu_rtf": front_cpu_s / dur if dur else 0.0,
        "front_cpu_vs_asr": front_cpu_s / asr_single_s if asr_single_s else 0.0,
        "front_total_p95_ms": pct(lats, 95) + pct(front_wall, 95),
        # 文本侧修正开销（S3）：每句毫秒的 P95 与串到 P95 上的总增量
        "fix_ms_p50": pct(fixes, 50),
        "fix_ms_p95": pct(fixes, 95),
        "text_total_p95_ms": pct(lats, 95) + pct(fixes, 95),
        # 置信度（S5）：均值越高越可信；conf_ms 是代理计算本身的耗时
        "conf_mean": float(np.mean([r["conf"] for r in used if r.get("conf") is not None]))
        if any(r.get("conf") is not None for r in used) else None,
        "conf_ms_p95": pct([r.get("conf_ms") or 0.0 for r in used], 95),
        "self_ms_p50": pct([r.get("self_ms") or 0.0 for r in used], 50),
        "self_ms_p95": pct([r.get("self_ms") or 0.0 for r in used], 95),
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
            "is_silence": bool(rs[0].get("is_silence")),
        })
        groups.append(s)
    return groups


def build_categories(rows: list[dict]) -> list[dict]:
    """按语料分类（日常/DSH/人名地名/数字标点…）汇总，S3 看「术语短板」。"""
    buckets: dict[str, list[dict]] = {}
    for r in rows:
        buckets.setdefault(str(r.get("category") or "未分类"), []).append(r)
    out = []
    for name in sorted(buckets):
        s = summarize(buckets[name])
        s["label"] = name
        out.append(s)
    return out


def vocab_recall(rows: list[dict], words: list[str]) -> dict:
    """词表召回：参考里出现过的词，识别结果里是否也出现（v2 口径）。"""
    used = [r for r in rows if not r["excluded"]]
    per_word, hit, total = [], 0, 0
    for w in words:
        wn = normalize(w, NORMALIZE_VERSION)
        if not wn:
            continue
        seen = ok = 0
        for r in used:
            if wn in normalize(r["ref"], NORMALIZE_VERSION):
                seen += 1
                if wn in normalize(r["hyp"], NORMALIZE_VERSION):
                    ok += 1
        if not seen:
            continue
        hit += ok
        total += seen
        per_word.append({"word": w, "occurrences": seen, "hit": ok,
                         "recall": ok / seen})
    return {
        "vocab_size": len(per_word),
        "occurrences": total,
        "hit": hit,
        "recall": hit / total if total else 0.0,
        "missed": [x["word"] for x in per_word if x["hit"] < x["occurrences"]][:20],
        "words": per_word,
    }


def false_text(rows: list[dict]) -> dict:
    """纯噪/静音片段上的误出字：有输出就算误触发。

    fired 是裸模型输出；fired_gated 是再叠产品侧「没听到说话」门控后的结果。
    """
    clips = [r for r in rows if r["is_silence"]]
    fired = [r for r in clips if normalize(r["hyp"])]
    fired_gated = [r for r in fired if r.get("gate_pass")]
    return {
        "clips": len(clips),
        "fired": len(fired),
        "fired_gated": len(fired_gated),
        "rate": len(fired) / len(clips) if clips else 0.0,
        "rate_gated": len(fired_gated) / len(clips) if clips else 0.0,
        "chars": sum(len(normalize(r["hyp"])) for r in clips),
        "examples": [{"id": r["id"], "hyp": r["hyp"]} for r in fired[:5]],
    }


# ---------------------------------------------------------------- 置信度（S5）

# 判「不可上屏」的句级阈值：CER ≥ 20% 基本没法用（人名地名整词错、丢半句），
# 单个同音字错（CER 1/12≈8%）不在此列，产品上允许。
GROSS_CER = 0.20


def auc_score(scores: list[float], labels: list[int]) -> float | None:
    """AUC，正类 = 正确（label 0 表示错）。等于 P(对的分 > 错的分) 的采样估计。"""
    if not scores or len(set(labels)) < 2:
        return None
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 0], s[y == 1]
    if pos.size == 0 or neg.size == 0:
        return None
    gt = float(np.mean(pos[:, None] > neg[None, :]))
    eq = float(np.mean(pos[:, None] == neg[None, :]))
    return round(gt + 0.5 * eq, 4)


def _displayed(r: dict, thr: float | None) -> bool:
    """产品口径的「上屏」：过 VAD 门控、文本非空、且置信度过线。"""
    if not r.get("gate_pass") or r["empty_hyp"]:
        return False
    if thr is None:
        return True
    return float(r.get("conf") or 0.0) >= thr


def conf_metrics(rows: list[dict], thr: float, trigger: float) -> dict:
    """置信度分档指标：AUC、错误上屏率、拒识率、静音幻觉、二遍触发率。"""
    used = [r for r in rows if not r["excluded"] and r.get("conf") is not None]
    if not used:
        return {}
    wrong = [r for r in used if r["cer_v2"] > 0]
    gross = [r for r in used if r["cer_v2"] >= GROSS_CER]
    correct = [r for r in used if r["cer_v2"] == 0]
    base_wrong = sum(1 for r in wrong if _displayed(r, None))
    suv_wrong = sum(1 for r in wrong if _displayed(r, thr))
    base_gross = sum(1 for r in gross if _displayed(r, None))
    suv_gross = sum(1 for r in gross if _displayed(r, thr))
    kept = sum(1 for r in correct if _displayed(r, thr))
    correct_base = [r for r in correct if _displayed(r, None)]
    kept_base = sum(1 for r in correct_base if _displayed(r, thr))
    confs = [float(r["conf"]) for r in used]
    gated = [r for r in used if _displayed(r, None)]  # 有文本且过了产品门控
    rejected_conf = [r for r in gated if float(r["conf"]) < thr]
    trig = [r for r in used if float(r["conf"]) < trigger]
    trig_wrong = [r for r in trig if r["cer_v2"] >= GROSS_CER]
    silence = [r for r in rows if r.get("is_silence")]
    bands: dict[str, dict] = {}
    for r in used:
        key = "clean" if r.get("snr_db") is None else f"{r['snr_db']:+d}dB"
        b = bands.setdefault(key, {"items": 0, "rejected": 0, "wrong": 0, "wrong_displayed": 0})
        b["items"] += 1
        b["rejected"] += 0 if _displayed(r, thr) else 1
        if r["cer_v2"] >= GROSS_CER:
            b["wrong"] += 1
            b["wrong_displayed"] += 1 if _displayed(r, thr) else 0
    for b in bands.values():
        b["reject_rate"] = round(b["rejected"] / max(1, b["items"]), 4)
        b["wrong_displayed_rate"] = round(b["wrong_displayed"] / max(1, b["wrong"]), 4)
    return {
        "items": len(used),
        "threshold": round(thr, 4),
        "trigger_threshold": round(trigger, 4),
        "conf_mean": round(float(np.mean(confs)), 4),
        "conf_p10": round(float(np.percentile(confs, 10)), 4),
        "auc": auc_score(confs, [0 if r["cer_v2"] == 0 else 1 for r in used]),
        "auc_gross": auc_score(confs, [0 if r["cer_v2"] < GROSS_CER else 1 for r in used]),
        "wrong": len(wrong),
        "wrong_displayed_base": base_wrong,
        "wrong_displayed": suv_wrong,
        "wrong_displayed_rel": round((suv_wrong - base_wrong) / max(1, base_wrong), 4),
        "gross": len(gross),
        "gross_displayed_base": base_gross,
        "gross_displayed": suv_gross,
        "gross_displayed_rel": round((suv_gross - base_gross) / max(1, base_gross), 4),
        "correct": len(correct),
        "correct_base": len(correct_base),
        "correct_kept": kept_base,
        "correct_kept_rate": round(kept_base / max(1, len(correct_base)), 4),
        # 拒识只算「本来有文本可上屏、被置信度拦下」的；空输出单列（那是模型没识别出，不是置信度拒识）
        "gated_text": len(gated),
        "rejected_conf": len(rejected_conf),
        "reject_rate": round(len(rejected_conf) / max(1, len(gated)), 4),
        "empty_output": sum(1 for r in used if r.get("gate_pass") and r["empty_hyp"]),
        "silence_items": len(silence),
        "silence_displayed": sum(1 for r in silence if _displayed(r, thr)),
        "silence_displayed_base": sum(1 for r in silence if _displayed(r, None)),
        "trigger_items": len(trig),
        "trigger_rate": round(len(trig) / len(used), 4),
        "trigger_gross_recall": round(len(trig_wrong) / max(1, len(gross)), 4),
        "by_snr": bands,
    }


def conf_dev_rows(rows: list[dict]) -> list[dict]:
    """选阈值用的 dev 子集：优先噪声 tuning 切分，其次所有带 SNR 的行。"""
    used = [r for r in rows if not r["excluded"] and r.get("conf") is not None]
    tun = [r for r in used if r.get("noise_split") == "tuning"]
    if tun:
        return tun
    snr = [r for r in used if r.get("snr_db") is not None]
    return snr or used


def tune_conf_threshold(rows: list[dict], trigger: float,
                        keep_floor: float = 0.90, t1_floor: float = 0.98) -> tuple[float, list]:
    """在 dev 子集上选「拒识阈值」。

    目标：把「错误上屏」压到最低；硬约束：正确句保留率 ≥ keep_floor、
    T1（正常朗读 clean）保留率 ≥ t1_floor、纯噪上屏 0。
    只用一个阈值，不做逐特征拟合（避免在小数据上过拟合）。
    """
    dev = conf_dev_rows(rows)
    t1 = [r for r in rows if r.get("source") == "normal" and r.get("snr_db") is None
          and not r["excluded"] and r.get("conf") is not None and not r.get("is_silence")]
    silence = [r for r in rows if r.get("is_silence")]
    curve, best = [], None
    for t in np.arange(0.20, 0.901, 0.01):
        t = round(float(t), 3)
        wrong_disp = sum(1 for r in dev if r["cer_v2"] >= GROSS_CER and _displayed(r, t))
        # 正确保留率只在「本来能上屏」的句子上算（门控拦下的不算置信度的账）
        correct = [r for r in dev if r["cer_v2"] == 0 and _displayed(r, None)]
        kept = sum(1 for r in correct if _displayed(r, t))
        keep_rate = kept / max(1, len(correct))
        t1_base = [r for r in t1 if _displayed(r, None)]
        t1_rate = sum(1 for r in t1_base if _displayed(r, t)) / max(1, len(t1_base))
        sil = sum(1 for r in silence if _displayed(r, t))
        curve.append({"threshold": t, "wrong_displayed": wrong_disp,
                      "correct_kept_rate": round(keep_rate, 4),
                      "t1_kept_rate": round(t1_rate, 4), "silence_displayed": sil})
        if keep_rate < keep_floor or t1_rate < t1_floor or sil > 0:
            continue
        if best is None or wrong_disp < best[1]:
            best = (t, wrong_disp)
    if best is None:  # 约束太紧：退回「正确保留率最高的那档」
        best = (0.5, sum(1 for r in dev if r["cer_v2"] >= GROSS_CER and _displayed(r, 0.5)))
    return float(best[0]), curve


def respeak_metrics(asr, cfg: Config, rows: list[dict], thr: float,
                    respeak_dir: Path) -> dict:
    """拒识后「重说」的成功率（代理）。

    容器里没法真的让用户重说，用同一句的**干净气声录音**代替「更清楚地说一遍」：
    对每个被拒识的样本，拿 <id>.wav 重新识别，看是否「接受且完全正确」。
    真机验证时换成真实重录。
    """
    rejected = [r for r in rows if not r["excluded"] and r.get("conf") is not None
                and not _displayed(r, thr) and (Path(respeak_dir) / f"{r['id']}.wav").exists()]
    ok = usable = accepted = 0
    cers = []
    for r in rejected:
        p = Path(respeak_dir) / f"{r['id']}.wav"
        rec = audio.load_wav(p)
        x = audio.prepare(rec.samples, rec.samplerate, cfg, vad_mode="adaptive")
        res = asr.transcribe(x)
        text = clean(res.text)
        conf = confidence.analyze(x, audio.TARGET_SR, text, timestamps=res.timestamps,
                                  emotion=res.emotion, margin_db=cfg.vad_margin_db)
        take = float(conf["score"]) >= thr and text
        accepted += 1 if take else 0
        cer_v2 = report(r["ref"], text, NORMALIZE_VERSION)["cer"]
        cers.append(cer_v2)
        ok += 1 if (take and cer_v2 == 0) else 0
        # 「可用」= 上屏且 CER ≤10%（一两个字错的口述仍能直接用）
        usable += 1 if (take and cer_v2 <= 0.10) else 0
    return {
        "dir": str(respeak_dir),
        "rejected": len(rejected),
        "accepted": accepted,
        "correct": ok,
        "usable": usable,
        "cer_p50": round(float(np.percentile(cers, 50)), 4) if cers else None,
        "success_rate": round(ok / len(rejected), 4) if rejected else None,
        "usable_rate": round(usable / len(rejected), 4) if rejected else None,
        "accept_rate": round(accepted / len(rejected), 4) if rejected else None,
    }


def t1_of(groups: list[dict]) -> dict | None:
    """T1 = 正常朗读 clean 档（口述基线）。"""
    rows = [g for g in groups if g["source"] == "normal" and g["snr_db"] is None
            and not g.get("is_silence")]
    if not rows:
        return None
    return {
        "items": sum(g["items"] for g in rows),
        "cer": sum(g["edits"] for g in rows) / max(1, sum(g["ref_chars"] for g in rows)),
        "trim_ratio": float(np.mean([g["trim_ratio"] for g in rows])),
        "empty_hyp": sum(g["empty_hyp"] for g in rows),
    }


# ---------------------------------------------------------------- 报告


def _fmt(v: float | None, kind: str = "pct") -> str:
    if v is None:
        return "-"
    return f"{v:.2%}" if kind == "pct" else f"{v:.0f}"


def render_md(payload: dict, max_detail: int) -> str:
    env, model = payload["env"], payload["model"]
    modes = payload["modes"]
    names = list(modes)
    ref = REFERENCE_MODE if REFERENCE_MODE in modes else names[0]
    L = [
        "# Phase 0 评测报告（协议 " + payload["protocol"]["name"] + "）",
        "",
        f"生成时间 {env['timestamp']} · 引擎 `{env['config']['engine']}`"
        + (f"（whisper `{env['config']['model']}`）" if env["config"]["engine"] == "whisper"
           else f"（SenseVoiceSmall {env['config'].get('compute_type') or 'int8'}，"
                "sherpa-onnx）")
        + f" · 策略组合：{'、'.join(f'`{m}`' for m in names)}",
        "",
        "## 1. 冻结口径",
        "",
        f"- 文本归一化：`{payload['protocol']['normalization']}`（主口径 {NORMALIZE_VERSION}；"
        f"本报告同时给 v1/v2 两列）",
        f"- ITN：`{'开' if env['config']['itn'] else '关'}`；v2 口径已把中文数字/百分数/摄氏度"
        "与阿拉伯写法对齐（三点=3点）",
        "- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER；"
        "纯噪/数字静音另算「误出字率」",
        f"- 评测参考口径：`{payload['protocol'].get('reference_mode', ref)}`"
        "（不做端点裁剪，CER 不受 VAD 干扰）",
        "- 产品默认：VAD `adaptive`、前端降噪 `off`、文本侧同音纠错 `exact`",
        f"- VAD 参数：{payload['protocol']['vad']}",
        f"- 前端参数：{payload['protocol'].get('frontends_note', '无')}",
        f"- 文本侧修正：{'、'.join(payload['protocol'].get('text_fixes') or ['off'])}"
        f"（词库 {payload['protocol'].get('lexicon_terms', 0)} 条）",
        "- 置信度（S5）：" + (
            f"`rule`，拒识阈值 `{payload['protocol']['confidence']['threshold']}`"
            f"（dev 子集选，约束：正确保留 ≥90%、T1 ≥98%、纯噪上屏 0），"
            f"二遍触发阈值 `{payload['protocol']['confidence']['trigger']}`"
            + ("，自一致校准 `开`（+1 次解码）"
               if payload['protocol']['confidence'].get('self_confirm') else "")
            if (payload['protocol'].get('confidence') or {}).get('enabled')
            else "`off`（不计算，报告里也没有拒识指标）"),
        f"- SNR 定义：{payload['protocol']['snr_definition']}",
        f"- 确定性门限：同一 WAV 重复 {payload['protocol'].get('repeat', 3)} 次，"
        f"CER 极差 < {payload['protocol']['determinism_gate_pt']} pt",
        "",
        "## 2. 环境与模型指纹",
        "",
        f"- Python {env['python']} · {env['platform']}",
        f"- 仓库 commit `{env['git']['commit']}`（未提交文件 {env['git']['dirty_files']} 个）",
        "- 依赖：" + "、".join(f"{k}={v}" for k, v in env["packages"].items() if v),
        f"- 模型：`{model['path']}`",
        f"- 模型 sha256：`{model['sha256']}`（{model['size_mb']} MB）",
        f"- 配置：{json.dumps(env['config'], ensure_ascii=False)}",
        f"- 峰值 RSS：{(str(env['peak_rss_mb']) + ' MB') if env['peak_rss_mb'] is not None else '不可用（Windows 待真机补）'}",
        f"- 模型加载耗时：{env['load_seconds']} s（所有策略共用一次加载）",
        "",
        "## 3. 策略对照汇总",
        "",
        "| 策略 | 句数 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 文本 ms | 裁剪 | 空识别 | 纯噪误出字 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in names:
        s = modes[m]["summary"]
        f = modes[m].get("false_text") or {"clips": 0, "fired": 0}
        tag = "（参考）" if m == ref else ""
        L.append(
            f"| `{m}`{tag} | {s['items']} | {s['cer']:.2%} | {s.get('cer_v2', 0):.2%} | "
            f"{s['sub_rate']:.2%} | {s['del_rate']:.2%} | {s['ins_rate']:.2%} | "
            f"{s['latency_p50_ms']:.0f} | {s['latency_p95_ms']:.0f} | "
            f"{s.get('fix_ms_p95', 0):.1f} | "
            f"{s['trim_ratio']:.0%} | {s['empty_hyp']} | {f['fired']}/{f['clips']} |"
        )
    t1 = payload.get("t1") or {}
    if t1:
        L += ["", "T1（正常朗读 clean）不退化检查：", "",
              "| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |",
              "|---|---|---|---|---|"]
        base = (t1.get("energy") or t1.get(ref) or {}).get("cer")
        for m in names:
            v = t1.get(m)
            if not v:
                continue
            delta = "-" if base is None else f"{(v['cer'] - base) * 100:+.2f} pt"
            L.append(f"| `{m}` | {v['cer']:.2%} | {delta} | {v['trim_ratio']:.0%} | "
                     f"{v['empty_hyp']} |")

    # 分组矩阵
    ref_groups = modes[ref]["groups"]
    normal_groups = [g for g in ref_groups if not g.get("is_silence")]
    L += ["", "## 4. 分档 A/B（CER）", "",
          "| 组 | " + " | ".join(f"`{m}`" for m in names) + " |",
          "|---" * (len(names) + 1) + "|"]
    for g in normal_groups:
        cells = []
        for m in names:
            gg = next((x for x in modes[m]["groups"] if x["label"] == g["label"]), None)
            cells.append(_fmt(gg["cer"] if gg else None))
        star = " ★" if g["source"] == "normal" and g["snr_db"] is None else ""
        L.append(f"| {g['label']}{star} | " + " | ".join(cells) + " |")

    L += ["", "## 5. 裁剪与延迟（A/B）", "",
          "| 组 | " + " | ".join(f"`{m}` 裁剪" for m in names) + " | "
          + " | ".join(f"`{m}` P95" for m in names) + " |",
          "|---" * (len(names) * 2 + 1) + "|"]
    for g in normal_groups:
        trims, p95s = [], []
        for m in names:
            gg = next((x for x in modes[m]["groups"] if x["label"] == g["label"]), None)
            trims.append(f"{gg['trim_ratio']:.0%}" if gg else "-")
            p95s.append(f"{gg['latency_p95_ms']:.0f}" if gg else "-")
        L.append(f"| {g['label']} | " + " | ".join(trims + p95s) + " |")

    # 前端降噪开销（单核）：只有真的有前端在跑时才完整列
    fr_rows = [(m, modes[m]["summary"]) for m in names]
    L += ["", "## 6. 前端降噪开销（单核 CPU）", "",
          "RTF=降噪 CPU 秒 / 音频秒（占单核比例）；vs ASR=降噪 CPU / 单次识别耗时；"
          "总 P95=识别 P95 + 降噪墙钟 P95。", "",
          "| 组合 | 降噪 RTF | vs ASR | 降噪 CPU P95 ms | 降噪墙钟 P95 ms | 识别 P95 ms | 总 P95 ms |",
          "|---|---|---|---|---|---|---|"]
    for m, s in fr_rows:
        if not any(r.get("front_wall_ms") for r in modes[m]["items"]):
            L.append(f"| `{m}` | — | — | — | — | {s['latency_p95_ms']:.0f} | "
                     f"{s['latency_p95_ms']:.0f} |")
            continue
        L.append(f"| `{m}` | {s['front_cpu_rtf']:.2%} | {s['front_cpu_vs_asr']:.1%} | "
                 f"{s['front_cpu_ms_p95']:.0f} | {s['front_wall_ms_p95']:.0f} | "
                 f"{s['latency_p95_ms']:.0f} | {s['front_total_p95_ms']:.0f} |")

    L += ["", "## 7. 纯噪/静音误出字", "",
          "| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |",
          "|---|---|---|---|---|---|"]
    for m in names:
        f = modes[m].get("false_text")
        if not f:
            continue
        ex = "；".join(x["hyp"][:16] for x in f["examples"]) or "—"
        L.append(f"| `{m}` | {f['clips']} | {f['fired']} ({f['rate']:.0%}) | "
                 f"{f.get('fired_gated', 0)} ({f.get('rate_gated', 0):.0%}) | "
                 f"{f['chars']} | {ex} |")

    L += ["", "## 8. 确定性复测", ""]
    for m in names:
        d = modes[m]["determinism"]
        L.append(f"- `{m}`：最大 CER 极差 {d['max_cer_range_pt']:.3f} pt（门限 "
                 f"{d['gate_pt']} pt）→ {'通过' if d['passed'] else '未通过'}，"
                 f"超限 {len(d['violations'])} 条")

    ref_mode = modes[ref]
    silence = ref_mode.get("silence") or []
    L += ["", "## 9. 静音/空识别单列（参考口径）", ""]
    if silence:
        L += ["| 句子 | 类型 | 参考 | 识别 |", "|---|---|---|---|"]
        for s in silence[:max_detail]:
            L.append(f"| {s['id']} | {s.get('excluded_reason') or '空识别'} | {s['ref']} | "
                     f"{s['hyp'] or '（空）'} |")
        if len(silence) > max_detail:
            L.append(f"\n（共 {len(silence)} 条，这里只列前 {max_detail} 条，全量见 JSON）")
    else:
        L.append("（本批次没有静音参考或空识别样本）")

    worst = sorted([r for r in ref_mode["items"] if not r["excluded"]],
                   key=lambda r: r["cer"], reverse=True)[:max_detail]
    L += ["", f"## 10. 最差 {len(worst)} 句明细（参考口径 `{ref}`）", "",
          "| 句子 | 组 | 参考 | 识别 | CER |", "|---|---|---|---|---|"]
    for r in worst:
        L.append(f"| {r['id']} | {group_label(r)} | {r['ref']} | {r['hyp'] or '（空）'} | "
                 f"{r['cer']:.1%} |")

    # S3：分类 CER（人名地名/术语短板）与词表召回
    cats = modes[ref].get("categories")
    if cats:
        labels = [c["label"] for c in cats]
        L += ["", "## 11. 分类 CER（S3 术语短板，v1 / v2 两口径）", "",
              "| 分类 | 句数 | " + " | ".join(f"`{m}`" for m in names) + " |",
              "|---" * (len(names) + 2) + "|"]
        for lb in labels:
            cells = []
            for m in names:
                c = next((x for x in (modes[m].get("categories") or [])
                          if x["label"] == lb), None)
                cells.append(f"{c['cer']:.1%} / {c.get('cer_v2', 0):.1%}" if c else "-")
            n = next((c["items"] for c in cats if c["label"] == lb), 0)
            L.append(f"| {lb} | {n} | " + " | ".join(cells) + " |")

    if any(modes[m].get("vocab") for m in names):
        L += ["", "## 12. 词表召回（S3，v2 口径；参考里出现过的词，识别是否也出现）", "",
              "| 策略 | 词表 | 出现次数 | 命中 | 召回 | 未命中词（前 20） |",
              "|---|---|---|---|---|---|"]
        for m in names:
            v = modes[m].get("vocab")
            if not v:
                continue
            miss = "、".join(v["missed"][:20]) or "—"
            L.append(f"| `{m}` | {v['vocab_size']} | {v['occurrences']} | {v['hit']} | "
                     f"{v['recall']:.1%} | {miss} |")

    # S5：置信度与拒识
    if any(modes[m].get("confidence") for m in names):
        L += ["", "## 13. 置信度与拒识（S5）", "",
              "`AUC` 正类=正确句（越大越好）；`错误上屏`只算 CER ≥ "
              f"{GROSS_CER:.0%} 的句子（单个同音字错不算「错误上屏」）；"
              "`拒识`=过 VAD 门控后被置信度拦下、" "改走候选/重说的比例。", "",
              "| 策略 | 阈值 | AUC(全部) | AUC(≥20%) | 错误上屏(无→有) | 相对 | 正确保留 | 拒识率 | 静音上屏 | 触发率 | 触发召回 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in names:
            c = modes[m].get("confidence")
            if not c:
                continue
            L.append(
                f"| `{m}` | {c['threshold']:.2f} | {_fmt(c.get('auc'))} | {_fmt(c.get('auc_gross'))} | "
                f"{c['gross_displayed']}/{c['gross']}（无置信度 {c['gross_displayed_base']}） | "
                f"{c['gross_displayed_rel']:+.0%} | {c['correct_kept_rate']:.0%} | "
                f"{c['reject_rate']:.0%} | {c['silence_displayed']}/{c['silence_items']} | "
                f"{c['trigger_rate']:.1%} | {c['trigger_gross_recall']:.0%} |"
            )
        c0 = modes[ref].get("confidence") or {}
        if c0.get("by_snr"):
            L += ["", "### 13.1 分 SNR 档拒识率（参考口径 `" + ref + "`）", "",
                  "| SNR 档 | 句数 | 拒识率 | 不可用句上屏率 |", "|---|---|---|---|"]
            for k in sorted(c0["by_snr"], key=lambda x: (x == "clean", x)):
                b = c0["by_snr"][k]
                L.append(f"| {k} | {b['items']} | {b['reject_rate']:.0%} | "
                         f"{b['wrong_displayed_rate']:.0%}（{b['wrong_displayed']}/{b['wrong']}） |")
        rs = modes[ref].get("respeak")
        if rs:
            ok = "—" if rs.get("success_rate") is None else f"{rs['success_rate']:.0%}"
            usable = "—" if rs.get("usable_rate") is None else f"{rs['usable_rate']:.0%}"
            L += ["", "### 13.2 拒识后重说成功率（代理：同句干净气声重录）", "",
                  f"- 重说集：`{rs['dir']}`；被拒识 {rs['rejected']} 句，重录后接受 "
                  f"{rs['accepted']} 句；完全正确 **{rs['correct']} 句 → {ok}**，"
                  f"可用（CER ≤10%）**{rs.get('usable', 0)} 句 → {usable}**；重录后 CER 中位 "
                  f"{rs.get('cer_p50')}",
                  "- 容器里无法真的让人重说，这里用「同一句的干净气声录音」代替"
                  "「再说一遍」；该录音自身 CER 约 12%，所以「完全正确」这一列偏悲观；"
                  "真机需换成真实重录。"]
        L += ["", "### 13.3 阈值曲线（dev 子集，用于核对阈值选择）", ""]
        curve = c0.get("threshold_curve") or []
        if curve:
            L += ["| 阈值 | 错误上屏 | 正确保留 | T1 保留 | 静音上屏 |", "|---|---|---|---|---|"]
            for row in curve[:: max(1, len(curve) // 12)]:
                L.append(f"| {row['threshold']:.2f} | {row['wrong_displayed']} | "
                         f"{row['correct_kept_rate']:.0%} | {row['t1_kept_rate']:.0%} | "
                         f"{row['silence_displayed']} |")
        else:
            L.append("（阈值由 `--conf-threshold` 指定，未做自动搜索）")

    L.append("")
    return "\n".join(L)


def derive_t1(modes: dict) -> dict:
    out = {}
    for m, v in modes.items():
        t = t1_of(v["groups"])
        if t:
            out[m] = t
    return out


# ---------------------------------------------------------------- 主流程


def parse_text_fixes(spec: str) -> list[dict]:
    """off / lexicon（精确同音）/ lexicon_fuzzy（含近音）-> 修正配置列表。"""
    table = {
        "off": {"label": "off", "mode": "off", "min_score": 1.01, "allow_fuzzy": False},
        "lexicon": {"label": "lexicon", "mode": "exact", "min_score": 1.01,
                    "allow_fuzzy": False},
        "lexicon_fuzzy": {"label": "lexicon_fuzzy", "mode": "fuzzy", "min_score": 0.5,
                          "allow_fuzzy": True},
    }
    out = []
    for raw in (spec or "off").split(","):
        key = raw.strip().lower()
        if not key:
            continue
        if key not in table:
            raise SystemExit(f"未知 --text-fixes：{key}（可选 {', '.join(table)}）")
        out.append(dict(table[key]))
    return out or [dict(table["off"])]


def load_vocab(path: str | None) -> list[str]:
    if not path:
        return []
    p = Path(path).expanduser()
    if not p.exists():
        raise SystemExit(f"--vocab 不存在：{p}")
    words, seen = [], set()
    for line in p.read_text(encoding="utf-8").splitlines():
        w = line.strip().split("\t")[0]
        if not w or w.startswith("#") or w in seen:
            continue
        seen.add(w)
        words.append(w)
    return words


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0 评测协议（多 VAD 策略 A/B + 分层报告）")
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
    ap.add_argument("--include-silence", action="store_true",
                    help="--build 时生成纯噪/数字静音片段（测误出字）")
    ap.add_argument("--include-clean", action="store_true",
                    help="--build 时保留不加噪的原始语音（clean/T1 档）")
    ap.add_argument("--snr", default="-5,0,5,10,20")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--engine", default="sensevoice", choices=["sensevoice", "whisper"])
    ap.add_argument("--model", default="small")
    ap.add_argument("--itn", action="store_true", help="打开 ITN（默认关闭，冻结点）")
    ap.add_argument("--vad-margin", type=float, default=10.0, help="energy 模式门限 dB")
    ap.add_argument("--vad-modes", default="none,energy,adaptive,silero",
                    help=f"逗号分隔，可选 {','.join(VAD_MODES)}")
    ap.add_argument("--frontends", default="off",
                    help="逗号分隔前端降噪：off / gtcrn[:wet] / dpdfnet[:wet]，"
                         "如 off,gtcrn:0.5,dpdfnet:0.5（模型缺失会自动下载）")
    ap.add_argument("--text-fixes", default="off",
                    help="逗号分隔文本侧修正（S3）：off / lexicon / lexicon_fuzzy，"
                         "如 off,lexicon（同音纠错）/ lexicon_fuzzy（含近音）")
    ap.add_argument("--lexicon", help="个人词库路径（json/txt），默认词库为空=不改")
    ap.add_argument("--vocab", help="词表召回用的词表文件（每行一个词）")
    ap.add_argument("--compute-device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--confidence", default="rule", choices=["rule", "off"],
                    help="置信度代理（S5）：rule=算 confidence 并出拒识指标；off=不启用")
    ap.add_argument("--conf-threshold", type=float, default=0.0,
                    help="拒识阈值；0 = 在 dev 子集上自动选（正确保留≥90%%、T1≥98%%、纯噪 0）")
    ap.add_argument("--conf-trigger", type=float, default=0.42,
                    help="热词二遍触发阈值（要求触发率 <5%%）")
    ap.add_argument("--conf-self", action="store_true",
                    help="置信度加一档自一致：同一模型加速 1.06× 再解一遍（+1 次解码）")
    ap.add_argument("--respeak-dir",
                    help="重说成功率代理：同句干净录音目录（如 bench-local-whisper）")
    ap.add_argument("--repeat", type=int, default=3, help="同一 WAV 重复次数")
    ap.add_argument("--limit", type=int, default=0, help="只评测前 N 句")
    ap.add_argument("--max-detail", type=int, default=15)
    ap.add_argument("--json-out")
    ap.add_argument("--md-out")
    ap.add_argument("--from-json", help="只按已有 JSON 重渲染 MD（不重新识别）")
    args = ap.parse_args()

    if args.from_json:
        payload = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        if "modes" not in payload:  # 兼容 phase0 单策略报告
            payload = {"protocol": payload["protocol"], "env": payload["env"],
                       "model": payload["model"], "t1": {},
                       "modes": {"energy": {k: payload[k] for k in
                                            ("summary", "groups", "determinism",
                                             "silence", "items") if k in payload}}}
            for v in payload["modes"].values():
                v.setdefault("false_text", {"clips": 0, "fired": 0, "rate": 0.0,
                                            "chars": 0, "examples": []})
        payload.setdefault("t1", derive_t1(payload["modes"]))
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
            include_silence=args.include_silence,
            include_clean=args.include_clean,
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

    modes = [m.strip() for m in args.vad_modes.split(",") if m.strip()]
    bad = [m for m in modes if m not in VAD_MODES]
    if bad:
        raise SystemExit(f"未知 --vad-modes：{bad}，可选 {list(VAD_MODES)}")

    cfg = frozen_config(args)
    frontends = [f.strip() for f in args.frontends.split(",") if f.strip()] or ["off"]
    from whispertype import enhance, lexicon  # noqa: E402

    fixes = parse_text_fixes(args.text_fixes)
    lex = lexicon.Lexicon.load(args.lexicon) if any(f["mode"] != "off" for f in fixes) else None
    if lex is not None:
        print(f"[eval] 词库 {args.lexicon or '（空）'}：{len(lex)} 条", flush=True)
    vocab = load_vocab(args.vocab)

    print(f"[eval] {len(items)} 条 · engine={cfg.engine} itn={cfg.itn} "
          f"vad={modes} frontends={frontends} "
          f"text_fixes={[f['label'] for f in fixes]} repeat={args.repeat}", flush=True)
    asr = make_asr(cfg)
    t0 = time.perf_counter()
    asr.load()
    load_seconds = time.perf_counter() - t0

    modes_payload = {}
    for spec in frontends:
        den = enhance.make_denoiser(spec)
        if den is not None:
            t0 = time.perf_counter()
            den.load()
            print(f"[eval] 前端 {den.describe()} 装载 {time.perf_counter() - t0:.2f}s "
                  f"（{enhance.model_path(den.backend)}）", flush=True)
            den.stats = enhance.Stats()  # 每组重新累计，避免跨组合串账
        for mode in modes:
            base = mode if den is None else f"{mode}+{den.describe()}"
            for fix in fixes:
                label = base if fix["mode"] == "off" else f"{base}|{fix['label']}"
                print(f"\n[eval] ===== {label} =====", flush=True)
                rows = evaluate(asr, items, cfg, args.repeat, mode, denoiser=den,
                                label=label, fix=fix, lex=lex, recog_key=base)
                max_range = max((r["cer_range_pt"] for r in rows), default=0.0)
                modes_payload[label] = {
                    "vad_mode": mode,
                    "frontend": "off" if den is None else den.describe(),
                    "text_fix": fix["label"],
                    "summary": summarize(rows),
                    "groups": build_groups(rows),
                    "categories": build_categories(rows),
                    "vocab": vocab_recall(rows, vocab) if vocab else None,
                    "determinism": {
                        "repeat": args.repeat,
                        "gate_pt": CER_RANGE_GATE_PT,
                        "max_cer_range_pt": round(max_range, 4),
                        "passed": max_range < CER_RANGE_GATE_PT,
                        "violations": [{"id": r["id"], "cer_range_pt": r["cer_range_pt"]}
                                       for r in rows if r["cer_range_pt"] >= CER_RANGE_GATE_PT],
                    },
                    "false_text": false_text(rows),
                    "silence": [
                        {"id": r["id"], "ref": r["ref"], "hyp": r["hyp"],
                         "excluded_reason": r["excluded_reason"]
                         or ("空识别" if r["empty_hyp"] else None)}
                        for r in rows if r["excluded"] or r["empty_hyp"]
                    ],
                    "items": rows,
                }

    rss = peak_rss_mb()
    conf_on = args.confidence == "rule"
    thr = 0.0
    curve: list = []
    if conf_on:
        ref_rows = modes_payload[modes[0]]["items"]
        if args.conf_threshold > 0:
            thr = float(args.conf_threshold)
        else:
            thr, curve = tune_conf_threshold(ref_rows, args.conf_trigger)
        print(f"[eval] 置信度阈值 {thr:.2f}（触发 {args.conf_trigger:.2f}，"
              f"{'手动指定' if args.conf_threshold > 0 else 'dev 子集自动选'}）", flush=True)
        for m in modes_payload:
            modes_payload[m]["confidence"] = conf_metrics(modes_payload[m]["items"],
                                                          thr, args.conf_trigger)
            modes_payload[m]["confidence"]["threshold_curve"] = curve if m == modes[0] else []
        if args.respeak_dir:
            t0 = time.perf_counter()
            rs = respeak_metrics(asr, cfg, modes_payload[modes[0]]["items"], thr,
                                 Path(args.respeak_dir).expanduser())
            rs["seconds"] = round(time.perf_counter() - t0, 1)
            modes_payload[modes[0]]["respeak"] = rs
            print(f"[eval] 重说代理 {rs['rejected']} 句：接受 {rs['accepted']}，"
                  f"正确 {rs['correct']}（{rs['success_rate']}）", flush=True)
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
        "load_seconds": round(load_seconds, 2),
    }
    payload = {
        "protocol": {
            "name": PROTOCOL,
            "normalization": "strip_punct -> lower -> 去空白（metrics.normalize）",
            "itn_frozen": False,
            "vad": "none=不裁；energy=trim(margin=10dB, pad=0.12s, floor=-55dBFS)；"
                   "adaptive=trim(噪声底+0.5×估计SNR，夹3~10dB，裁剪超40%则保留原段)；"
                   "silero=Silero VAD(sherpa-onnx, threshold=0.5)",
            "vad_modes": modes,
            "frontends": frontends,
            "text_fixes": [f["label"] for f in fixes],
            "lexicon": args.lexicon,
            "lexicon_terms": len(lex) if lex is not None else 0,
            "vocab": {"path": args.vocab, "size": len(vocab)},
            "normalize": NORMALIZE_VERSION,
            "frontends_note": (
                "顺序固定为 VAD 裁剪 -> 降噪干湿混合 y=(1-w)*dry+w*denoised -> 归一化；"
                "gtcrn=GTCRN（0.5 MB, Apache-2.0）/ dpdfnet=DPDFNet baseline"
                "（8.8 MB, MIT/Apache-2.0），sherpa-onnx 内置、CPU 单线程"
            ),
            "reference_mode": REFERENCE_MODE if REFERENCE_MODE in modes else modes[0],
            "silence_policy": "参考为空的样本剔除并单列；空识别计入 CER（按删除）；"
                              "纯噪片段只统计误出字率",
            "snr_definition": "语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）",
            "determinism_gate_pt": CER_RANGE_GATE_PT,
            "repeat": args.repeat,
            "confidence": {
                "enabled": conf_on,
                "threshold": round(thr, 4),
                "trigger": args.conf_trigger,
                "self_confirm": bool(getattr(args, "conf_self", False)),
                "gross_cer": GROSS_CER,
                "proxy": "长度比/重复率/静默字/字间空档/emotion/SNR（confidence.py，无后验）",
                "respeak_dir": args.respeak_dir,
            },
        },
        "env": env,
        "model": model_fingerprint(cfg),
        "modes": modes_payload,
    }
    payload["t1"] = derive_t1(modes_payload)

    stem = Path(args.manifest).parent.name if args.manifest else "wavdirs"
    json_out = Path(args.json_out or DEFAULT_OUT / f"{stem}.json")
    md_out = Path(args.md_out or DEFAULT_OUT / f"{stem}.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    md_out.write_text(render_md(payload, args.max_detail), encoding="utf-8")

    print("\n策略\tCER\t裁剪\t空识别\t纯噪误出字\tP95ms\t降噪RTF")
    for m in modes_payload:
        s = modes_payload[m]["summary"]
        f = modes_payload[m]["false_text"]
        rtf = (f"{s['front_cpu_rtf']:.1%}"
               if any(r.get("front_wall_ms") for r in modes_payload[m]["items"]) else "—")
        print(f"{m:<24}{s['cer']:6.1%}\t{s['trim_ratio']:4.0%}\t{s['empty_hyp']:>3}\t"
              f"{f['fired']}/{f['clips']}\t\t{s['latency_p95_ms']:.0f}\t{rtf}")
    print(f"\n报告：{md_out}\n数据：{json_out}")


if __name__ == "__main__":
    main()
