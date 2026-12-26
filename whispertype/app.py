"""运行时：录音 -> 识别 -> 注入，外加一个小 HUD。"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

from . import audio, confidence, llm, vad
from .audio import Recorder
from .config import Config
from .inject import type_text
from .textproc import apply_text_fix, clean, is_hallucination, prompt_echo


@dataclass
class State:
    kind: str  # loading | idle | recording | busy | done | lowconf | error
    text: str = ""
    detail: str = ""
    confidence: float = 0.0
    candidates: list[str] = field(default_factory=list)
    # 低置信触发：给热词二遍（S3 的 Paraformer-zh hotwords）留的口
    needs_second_pass: bool = False


class Controller:
    def __init__(self, cfg: Config, asr, on_state) -> None:
        self.cfg = cfg
        self.asr = asr
        self.on_state = on_state
        self.rec = Recorder(cfg.device, cfg.samplerate)
        self._lock = threading.Lock()
        self._recording = False
        self._busy = False
        self.ready = False
        self._last_text = ""
        self._candidates: list[str] = []
        self._last_conf: dict = {}
        self._dual = None

    # ---------------------------------------------------------------- 模型
    def load_model_async(self) -> None:
        self.on_state(State("loading", detail=f"模型 {self.cfg.model}，首次会下载"))
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self) -> None:
        try:
            self.asr.load()
            self.ready = True
            self.on_state(State("idle", detail=self.hint()))
        except Exception as e:  # 模型/依赖问题
            self.on_state(State("error", detail=f"模型加载失败：{e}"))

    def hint(self) -> str:
        key = self.cfg.hotkey.upper()
        if self.cfg.mode == "toggle":
            return f"按 {key} 开始 / 再按结束"
        return f"按住 {key} 说话，松开识别"

    # ---------------------------------------------------------------- 录音
    def press(self) -> None:
        if not self.ready:
            self.on_state(State("loading", detail="模型还在加载…"))
            return
        with self._lock:
            if self._recording or self._busy:
                return
            try:
                self.rec.start()
            except Exception as e:
                self.on_state(State("error", detail=f"打不开麦克风：{e}"))
                return
            self._recording = True
        self.on_state(State("recording", detail="录音中…松开结束"))

    def release(self) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            rec = self.rec.stop()
            self._busy = True
        if rec.seconds < self.cfg.min_utterance:
            self._busy = False
            self.on_state(State("idle", detail=f"太短（{rec.seconds:.2f}s），忽略"))
            return
        self.on_state(State("busy", detail="识别中…"))
        threading.Thread(target=self._work, args=(rec,), daemon=True).start()

    def _work(self, rec) -> None:
        try:
            x = audio.prepare(rec.samples, rec.samplerate, self.cfg)
            ratio = vad.speech_ratio(x, audio.TARGET_SR, self.cfg.vad_margin_db)
            if len(x) < int(0.2 * audio.TARGET_SR) or ratio < 0.06 or not vad.has_speech(
                x, audio.TARGET_SR, self.cfg.vad_margin_db
            ):
                self.on_state(State("idle", detail="没听到说话"))
                return
            res = self.asr.transcribe(x)
            text = clean(res.text)
            if is_hallucination(text, res.duration) or prompt_echo(text, self.cfg.initial_prompt):
                text = ""
            elif text:
                text = apply_text_fix(text, self.cfg)
            if text and self.cfg.llm_enabled and llm.available(self.cfg):
                # 低信噪比下收紧护栏：只接受同音替换，避免把漏字补成幻觉
                text = llm.correct(text, self.cfg, strict=vad.estimate_snr_db(x, audio.TARGET_SR) <= 10.0)
            if not text:
                self.on_state(State("idle", detail="没识别出内容"))
                return

            # S5：置信度代理 -> 低置信不上屏，改给候选 + 一键重说
            conf = confidence.analyze(x, audio.TARGET_SR, text,
                                      timestamps=res.timestamps, emotion=res.emotion,
                                      margin_db=self.cfg.vad_margin_db)
            self._last_conf = conf
            if getattr(self.cfg, "conf_self", False):
                conf = self._self_confirm(x, text, conf)
            if getattr(self.cfg, "conf_dual", False) and self.cfg.conf_enable:
                conf = self._maybe_dual(x, conf)
            trigger = confidence.second_pass(conf, self.cfg)
            score = float(conf["score"])
            detail = (
                f"音频 {res.duration:.1f}s · 识别 {res.elapsed:.2f}s "
                f"(RTF {res.rtf:.2f}) · 置信度 {score:.2f}"
            )
            if confidence.should_reject(conf, self.cfg):
                cands = (confidence.candidates(text, self.cfg)
                         if getattr(self.cfg, "conf_candidates", True) else [text])
                self._candidates = cands
                self.on_state(State("lowconf", text=cands[0],
                                    detail=detail + " · 低置信，按 1/2/3 选，Esc 重说",
                                    confidence=score, candidates=cands,
                                    needs_second_pass=bool(trigger)))
                return
            self._candidates = []
            if text and self.cfg.inject:
                type_text(text, self.cfg.paste_threshold)
            self._last_text = text
            self.on_state(State("done", text=text, detail=detail, confidence=score,
                                needs_second_pass=bool(trigger)))
        except Exception as e:
            self.on_state(State("error", detail=f"识别失败：{e}"))
        finally:
            with self._lock:
                self._busy = False

    def _self_confirm(self, x, text: str, conf: dict) -> dict:  # noqa: ANN001
        """自一致：加速 1.06× 再解一遍，用两遍一致度校准置信度（S5 推荐档）。"""
        if not text:
            return conf
        try:
            speed = float(getattr(self.cfg, "conf_self_speed", 1.06) or 1.06)
            res2 = self.asr.transcribe(confidence.self_pass(x, audio.TARGET_SR, speed))
        except Exception:
            return conf
        return confidence.blend(conf, confidence.agreement(text, clean(res2.text)))

    def _maybe_dual(self, x, conf: dict) -> dict:  # noqa: ANN001
        """可选：第二遍换 whisper tiny，用跨引擎一致度校准（比自一致慢，默认关）。"""
        band = float(getattr(self.cfg, "conf_dual_band", 0.75))
        if float(conf["score"]) >= band:
            return conf
        try:
            if self._dual is None:
                from .asr import make_asr

                self._dual = make_asr(self.cfg.merged(engine="whisper", model="tiny"))
                self._dual.load()
            res2 = self._dual.transcribe(x)
        except Exception:
            return conf
        return confidence.blend(conf, confidence.agreement(conf.get("chars") or "",
                                                           clean(res2.text)))

    # ---------------------------------------------------------------- 低置信交互
    def choose(self, index: int) -> None:
        """低置信时用户从候选里挑一个上屏（1/2/3）。"""
        cands = getattr(self, "_candidates", [])
        if not cands or not (0 <= index < len(cands)):
            return
        text = cands[index]
        if self.cfg.inject and text:
            type_text(text, self.cfg.paste_threshold)
        self._last_text = text
        self._candidates = []
        self.on_state(State("done", text=text, detail="已选候选上屏",
                            confidence=float((getattr(self, "_last_conf", {}) or {}).get("score", 0))))

    def respeak(self) -> None:
        """低置信时丢弃结果，提示重说（不做任何自动纠正）。"""
        self._candidates = []
        self.on_state(State("idle", detail="已丢弃，请重说"))

    @property
    def last_text(self) -> str:
        return self._last_text


# ---------------------------------------------------------------------- HUD
BG = "#0f1319"
PANEL = "#171d26"
TEXT = "#e9eef7"
MUTED = "#8b98aa"
GREEN = "#3ddc97"
ACCENT_DIM = "#16382c"
AMBER = "#ffb454"
RED = "#ff6b6b"
BLUE = "#5aa9ff"


class HUD:
    def __init__(self, cfg: Config) -> None:
        import tkinter as tk

        self.tk = tk
        self.cfg = cfg
        self.q: queue.Queue[State] = queue.Queue()
        self.controller: Controller | None = None
        self.root = tk.Tk()
        self.root.title("气声输入 · whisper type")
        self.root.configure(bg=BG)
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        w, h = 460, 208
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}+{max(0, sw - w - 40)}+{max(0, sh - h - 80)}")

        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=16, pady=(14, 4))
        self.dot = tk.Label(header, text="●", bg=BG, fg=MUTED, font=("Segoe UI", 16))
        self.dot.pack(side="left")
        self.title = tk.Label(
            header, text="待机", bg=BG, fg=TEXT, font=("Microsoft YaHei UI", 13, "bold")
        )
        self.title.pack(side="left", padx=(6, 0))
        self.detail = tk.Label(
            header, text="", bg=BG, fg=MUTED, font=("Microsoft YaHei UI", 9)
        )
        self.detail.pack(side="right")

        self.text = tk.Label(
            self.root,
            text="",
            bg=PANEL,
            fg=TEXT,
            font=("Microsoft YaHei UI", 12),
            wraplength=420,
            justify="left",
            anchor="nw",
            padx=12,
            pady=10,
        )
        self.text.pack(fill="both", expand=True, padx=16, pady=8)

        # 低置信候选区（S5）：默认隐藏，只在需要确认时出现
        self.cands = tk.Label(
            self.root,
            text="",
            bg=PANEL,
            fg=AMBER,
            font=("Microsoft YaHei UI", 10),
            wraplength=420,
            justify="left",
            anchor="nw",
            padx=12,
            pady=6,
        )

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=16, pady=(0, 12))
        self.hint = tk.Label(
            footer,
            text=f"{cfg.hotkey.upper()} · {cfg.mode} · 模型 {cfg.model}",
            bg=BG,
            fg=MUTED,
            font=("Microsoft YaHei UI", 9),
        )
        self.hint.pack(side="left")
        tk.Button(
            footer,
            text="退出",
            command=self.root.destroy,
            bg=PANEL,
            fg=TEXT,
            relief="flat",
            padx=10,
        ).pack(side="right")
        self.talk = tk.Button(
            footer,
            text="按住说话",
            bg=ACCENT_DIM,
            fg=GREEN,
            relief="flat",
            padx=10,
        )
        self.talk.pack(side="right", padx=(0, 8))
        self.talk.bind("<ButtonPress-1>", self._talk_down)
        self.talk.bind("<ButtonRelease-1>", self._talk_up)

        # 数字键选候选，Esc 丢弃重说（S5 低置信交互）
        self.root.bind("<Key-1>", lambda _e: self._choose(0))
        self.root.bind("<Key-2>", lambda _e: self._choose(1))
        self.root.bind("<Key-3>", lambda _e: self._choose(2))
        self.root.bind("<Escape>", lambda _e: self._respeak())

        self.root.after(60, self._poll)

    def attach(self, controller: "Controller") -> None:
        self.controller = controller

    def _talk_down(self, _event) -> None:
        if self.controller is not None:
            self.controller.press()

    def _talk_up(self, _event) -> None:
        if self.controller is not None:
            self.controller.release()

    def _choose(self, index: int) -> None:
        if self.controller is not None:
            self.controller.choose(index)

    def _respeak(self) -> None:
        if self.controller is not None:
            self.controller.respeak()

    def set_state(self, st: State) -> None:
        self.q.put(st)

    def _poll(self) -> None:
        try:
            while True:
                st = self.q.get_nowait()
                self._apply(st)
        except queue.Empty:
            pass
        self.root.after(60, self._poll)

    def _apply(self, st: State) -> None:
        color = {
            "loading": AMBER,
            "idle": MUTED,
            "recording": RED,
            "busy": BLUE,
            "done": GREEN,
            "lowconf": AMBER,
            "error": RED,
        }.get(st.kind, MUTED)
        label = {
            "loading": "加载中",
            "idle": "待机",
            "recording": "录音",
            "busy": "识别中",
            "done": "已输入",
            "lowconf": "请确认",
            "error": "出错",
        }.get(st.kind, st.kind)
        self.dot.configure(fg=color)
        self.title.configure(text=label)
        self.detail.configure(text=st.detail or "", fg=color if st.kind in ("error",) else MUTED)
        if st.candidates:
            self.cands.configure(
                text="\n".join(f"{i + 1}. {c}" for i, c in enumerate(st.candidates))
                + "\n（1/2/3 选一个上屏，Esc 丢弃重说）"
            )
            self.cands.pack(fill="x", padx=16, pady=(0, 8))
        else:
            self.cands.pack_forget()
        if st.text:
            self.text.configure(text=st.text)
        elif st.kind in ("recording", "loading"):
            self.text.configure(text="")
        if st.kind == "recording":
            self.text.configure(text="…", fg=MUTED)
        elif st.kind in ("done", "lowconf"):
            self.text.configure(fg=TEXT if st.kind == "done" else AMBER)

    def run(self) -> None:
        self.root.mainloop()


# ---------------------------------------------------------------------- 运行
def _log_state(st: State) -> None:
    try:
        from .config import APP_DIR

        APP_DIR.mkdir(parents=True, exist_ok=True)
        with open(APP_DIR / "run.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{st.kind}] {st.text} {st.detail}\n")
    except Exception:
        pass


def _trim_log() -> None:
    try:
        from .config import APP_DIR

        p = APP_DIR / "run.log"
        if p.exists() and p.stat().st_size > 2_000_000:
            p.write_text("", encoding="utf-8")
    except Exception:
        pass


def run(cfg: Config, asr, hud: bool | None = None) -> None:
    use_hud = cfg.hud if hud is None else hud
    _trim_log()
    if use_hud:
        ui = HUD(cfg)

        def on_state(st: State) -> None:
            _log_state(st)
            ui.set_state(st)

        controller = Controller(cfg, asr, on_state)
        ui.attach(controller)
        hk = _make_hotkey(cfg, controller)
        hk.start()
        controller.load_model_async()
        try:
            ui.run()
        finally:
            hk.stop()
            try:
                controller.rec.stop()
            except Exception:
                pass
        return

    def on_state(st: State) -> None:
        _log_state(st)
        line = f"[{st.kind}] {st.text or ''} {st.detail or ''}".rstrip()
        print(line, flush=True)
        if st.candidates:
            for i, c in enumerate(st.candidates, 1):
                print(f"    {i}. {c}", flush=True)
            print("    （控制台模式不自动上屏：确认后自己复制，或开 HUD 用 1/2/3 选）",
                  flush=True)

    controller = Controller(cfg, asr, on_state)
    hk = _make_hotkey(cfg, controller)
    hk.start()
    controller.load_model_async()
    print(f"监听 {cfg.hotkey.upper()}（{cfg.mode}）。Ctrl+C 退出。", flush=True)
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        hk.stop()
        try:
            controller.rec.stop()
        except Exception:
            pass


def _make_hotkey(cfg: Config, controller: Controller):
    from .hotkey import Hotkey

    try:
        return Hotkey(cfg.hotkey, controller.press, controller.release, cfg.mode)
    except Exception as e:
        raise SystemExit(f"热键不可用：{e}")