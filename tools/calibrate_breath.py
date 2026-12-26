"""气声模拟器校准：对着「文献声学锚点 + 历史真机 CER 48–50%」调 `whispertype.breathsim`。

用法：
    # 1) 扫参数：只跑干净条件，打印声学统计 + CER（用来选锚点附近的配置）
    python tools/calibrate_breath.py --grid

    # 2) 生成三组对照数据（正常 / 现版 whisperize / 新版模拟）× 4 个 SNR 档
    python tools/calibrate_breath.py --emit /home/trae/whisper-s6

生成后跑统一口径评测：
    python tools/eval_protocol.py \
        --wav-dir normal=.../normal/clean --wav-dir old=.../old/clean --wav-dir new=.../new/clean ...

注意：容器里**没有真实气声录音**，锚点来自
  - 文献常见区间：气声 HNR < 0 dB、有声帧≈0、谱倾斜比正常朗读平 3–6 dB/oct、谱质心更高、SPL 低 10–20 dB；
  - 历史真机 50 句气声 CER ≈ 48–50%（本项目 docs/真机气声采集规范.md）。
所以本脚本给出的只能是「待真机校准」的初值，报告里必须标注。
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from whispertype import audio, breathsim  # noqa: E402
from whispertype.config import Config  # noqa: E402
from whispertype.metrics import report  # noqa: E402
from whispertype.textproc import clean  # noqa: E402

NORMAL_DIR = Path("/home/trae/whisper-baseline/bench-local-normal")
OUT_DEFAULT = Path("/tmp/whisper-s6")
SNRS = (10, 0, -5)

# 文献/历史锚点（气声）：SPL 低 10–20 dB → 折算 rms ≈ −43 dBFS（与历史 synth_meta 一致）
ANCHOR = {
    "hnr_db": -5.0,        # 真机中位 −5 dB 左右
    "tilt_db_oct": -4.5,   # 正常朗读 −8.5，气声应更平 3–6 dB/oct
    "centroid_hz": 1600.0,  # 正常 993；气声更高但不应离谱
    "energy_mod_db": 5.0,
    "voiced_ratio": 0.0,
    "rms_dbfs": -43.0,
}
ANCHOR_CER = 0.49  # 历史真机 50 句气声 48–50%

GRID = [
    # (标签, 参数覆盖)；空字典 = 模块默认（= 本轮校准值）
    ("A 校准默认(s195)", {}),
    ("B s190(温柔档)", {"env_smear_ms": 190.0}),
    ("C s200(困难档)", {"env_smear_ms": 200.0}),
    ("D 默认+底噪-50", {"bed_dbfs": -50.0}),
    ("E 默认+混响0.3", {"reverb_t60": 0.3, "reverb_wet": 0.25}),
    ("F 无平滑(s0)", {"env_smear_ms": 0.0}),
    ("G 无填谷/抖动", {"valley_fill_db": 0.0, "env_jitter_db": 0.0}),
    ("H 纯随机相位(旧式)", {"tilt_flat": 0.0, "hf_gain_db": 0.0, "hnr_db": -40.0,
                        "valley_fill_db": 0.0, "env_jitter_db": 0.0, "env_smear_ms": 0.0,
                        "target_rms_dbfs": -43.0}),
]


# ---------------------------------------------------------------- 工具


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    return (x.reshape(-1, ch).mean(axis=1) if ch > 1 else x), sr


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.999:
        x = x * (0.999 / peak)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def pink(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1.0 / sr), 20.0)
    out = np.fft.irfft(spec / np.sqrt(f), n=n)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12)


def mix_snr(x: np.ndarray, sr: int, snr_db: int | None, rng: np.random.Generator) -> np.ndarray:
    """按「语音 RMS / 噪声 RMS = snr」加粉噪；None=不加。"""
    if snr_db is None:
        return x
    n = pink(len(x), sr, rng)
    speech_rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    noise_rms = speech_rms / (10 ** (snr_db / 20.0))
    return (x + n * noise_rms).astype(np.float32)


def old_whisperize(x: np.ndarray, sr: int, sid: str) -> np.ndarray:
    """复现 tools/synth_whisper.py 的现版气声化（同一函数 + 0.6 增益）。"""
    from synth_whisper import whisperize as old_fn

    y = old_fn(x, sr, lifter_ms=2.2, seed=int(sid) if sid.isdigit() else 0)
    return (y * 0.6).astype(np.float32)


def score_stats(stats: dict) -> float:
    """声学统计与锚点的相对偏离（越小越好）。"""
    total = 0.0
    for k, scale in (("tilt_db_oct", 2.0), ("centroid_hz", 400.0), ("energy_mod_db", 2.0),
                     ("hnr_db", 1.5), ("rms_dbfs", 4.0)):
        v = stats.get(k)
        if v is None:
            total += 1.0
            continue
        total += abs(float(v) - ANCHOR[k]) / scale
    return total / 5.0


def asr_cer(asr, items: list[tuple[str, Path]]) -> tuple[float, list[dict]]:
    """跑一遍识别，返回（CER，逐句明细）。"""
    from whispertype.metrics import align  # noqa: F401  统一走 report()

    tot_err = tot_len = 0
    detail = []
    for sid, path in items:
        rec = audio.load_wav(path)
        res = asr.transcribe(rec.samples, rec.samplerate)
        hyp = clean(res.text)
        rep = report(REFS[sid], hyp, "phase0-v2")
        tot_err += rep["edits"]
        tot_len += rep["ref_chars"]
        detail.append({"id": sid, "hyp": hyp, "ref": REFS[sid], "cer": rep["cer"],
                       "S": rep["substitutions"], "D": rep["deletions"], "I": rep["insertions"]})
    return (tot_err / max(1, tot_len)), detail


REFS: dict[str, str] = {}


def load_refs() -> list[tuple[str, str]]:
    rows = []
    for line in (ROOT / "data" / "bench_zh.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip():
            sid, _cat, text = line.split("\t", 2)
            REFS[sid] = text
            rows.append((sid, text))
    return rows


# ---------------------------------------------------------------- 主流程


def build_group(name: str, rows, params: dict | None, out_root: Path,
                tiers: tuple[int | None, ...]) -> dict:
    """生成一组音频（含 SNR 档），返回干净档的声学统计中位数。"""
    from whispertype.sensevoice import SenseVoiceASR  # noqa: F401  仅确保可用

    stats_list = []
    for sid, _text in rows:
        src = NORMAL_DIR / f"{sid}.wav"
        if not src.exists():
            continue
        x, sr = read_wav(src)
        if name == "normal":
            y = x
        elif name == "old":
            y = old_whisperize(x, sr, sid)
        else:
            y = breathsim.whisperize(x, sr, breathsim.BreathParams(seed=int(sid) % 9973,
                                                                   **params or {}))
        stats_list.append(breathsim.acoustic_stats(y, sr))
        for tier in tiers:
            label = "clean" if tier is None else f"snr{tier:+d}"
            rng = np.random.default_rng(abs(hash((name, sid, tier))) % (2**32))
            write_wav(out_root / name / label / f"{sid}.wav", mix_snr(y, sr, tier, rng), sr)
    keys = ("hnr_db", "tilt_db_oct", "centroid_hz", "energy_mod_db", "rms_dbfs",
            "voiced_ratio", "vad_trim")
    med = {k: float(np.median([s[k] for s in stats_list if s.get(k) is not None]))
           for k in keys}
    med["n"] = len(stats_list)
    return med


def main() -> int:
    ap = argparse.ArgumentParser(description="气声模拟器校准 / 三组对照数据生成")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--grid", action="store_true", help="扫参数（干净条件跑 CER）")
    ap.add_argument("--emit", default="", help="生成三组 × SNR 档数据到该目录")
    ap.add_argument("--params", default="", help="JSON 覆盖参数，如 '{\"tilt_flat\":0.35}'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-out", default=str(ROOT / "baseline" / "results_s6" / "calib.json"))
    args = ap.parse_args()

    rows = load_refs()
    if args.limit:
        rows = rows[:args.limit]
    cfg = Config.load().merged(itn=False, language="zh", compute_type="int8", engine="sensevoice")
    from whispertype.asr import make_asr

    asr = make_asr(cfg)
    asr.load()
    out_root = Path(args.out)
    payload: dict = {"anchor": ANCHOR, "anchor_cer": ANCHOR_CER, "grid": [], "groups": {}}

    if args.grid:
        print(f"{'配置':<26} {'CER':>6} {'HNR':>6} {'tilt':>6} {'质心':>6} {'调制':>5} {'RMS':>7} {'有声':>5} 偏离")
        # 参照：正常朗读
        base = {}
        for sid, _ in rows[:min(len(rows), 50)]:
            x, sr = read_wav(NORMAL_DIR / f"{sid}.wav")
            base.setdefault("stats", []).append(breathsim.acoustic_stats(x, sr))
        ref_stats = {k: float(np.median([s[k] for s in base["stats"]]))
                     for k in ("hnr_db", "tilt_db_oct", "centroid_hz", "energy_mod_db", "rms_dbfs")}
        tmp = out_root / "_grid"
        for label, over in GRID:
            params = dict(over)
            stats = []
            items = []
            for sid, _ in rows:
                x, sr = read_wav(NORMAL_DIR / f"{sid}.wav")
                y = breathsim.whisperize(x, sr, breathsim.BreathParams(seed=int(sid) % 9973,
                                                                       **params))
                p = tmp / label.split()[0] / f"{sid}.wav"
                write_wav(p, y, sr)
                items.append((sid, p))
                stats.append(breathsim.acoustic_stats(y, sr))
            med = {k: float(np.median([s[k] for s in stats if s.get(k) is not None]))
                   for k in ("hnr_db", "tilt_db_oct", "centroid_hz", "energy_mod_db",
                             "rms_dbfs", "voiced_ratio", "vad_trim")}
            cer, _detail = asr_cer(asr, items)
            dev = score_stats(med)
            cost = abs(cer - ANCHOR_CER) / 0.05 + dev
            print(f"{label:<26} {cer:6.1%} {med['hnr_db']:6.1f} {med['tilt_db_oct']:6.1f} "
                  f"{med['centroid_hz']:6.0f} {med['energy_mod_db']:5.1f} {med['rms_dbfs']:7.1f} "
                  f"{med['voiced_ratio']:5.0%} {dev:4.2f} (loss {cost:.2f})")
            payload["grid"].append({"label": label, "params": params, "cer": cer,
                                    "stats": med, "deviation": dev, "loss": cost})
        payload["normal_stats"] = ref_stats

    if args.emit:
        emit = Path(args.emit)
        params = json.loads(args.params) if args.params else {}
        tiers = (None, *SNRS)
        for name in ("normal", "old", "new"):
            med = build_group(name, rows, params if name == "new" else None, emit, tiers)
            payload["groups"][name] = {"params": params if name == "new" else None,
                                       "stats": med, "deviation": score_stats(med)}
            print(f"{name:<7} n={med['n']:3} HNR {med['hnr_db']:5.1f} tilt {med['tilt_db_oct']:5.1f} "
                  f"质心 {med['centroid_hz']:5.0f} 调制 {med['energy_mod_db']:4.1f} "
                  f"RMS {med['rms_dbfs']:6.1f} 有声 {med['voiced_ratio']:.0%} "
                  f"VAD裁剪 {med['vad_trim']:.1%} 偏离 {payload['groups'][name]['deviation']:.2f}")
        # 每组干净档的 CER（方便直接看难度）
        for name in ("normal", "old", "new"):
            items = [(sid, emit / name / "clean" / f"{sid}.wav") for sid, _ in rows]
            cer, detail = asr_cer(asr, items)
            payload["groups"][name]["cer_clean"] = cer
            payload["groups"][name]["detail"] = detail
            print(f"{name:<7} clean CER {cer:.1%}")

    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"\n报告数据：{args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
