#!/usr/bin/env python3
"""whisper-type 气声采集的上传服务（只用 Python 标准库，无第三方依赖）。

页面（tools/recorder）里填上本服务的地址和口令后，每录完一句就会自动 POST 一段 16 kHz
单声道 WAV；不填服务器地址时页面完全离线，不会碰这个服务。

接口
----
POST /api/ping
    Authorization: Bearer <口令>
    → 200 {"ok": true}，用来在页面里「保存并测试」。

POST /api/upload?mode=whisper&id=001&ref=<urlenc>&category=<urlenc>&meta=<urlenc json>[&overwrite=1]
    Authorization: Bearer <口令>
    Content-Type: audio/wav
    body: WAV 字节（必须是 16 kHz / 单声道 / 16 bit）
    → 200 {"ok": true, "status": "stored", "file": "whisper/001.wav", ...}
    → 409 {"ok": false, "error": "duplicate"}      同 mode+id 已存在且没带 overwrite=1
    → 401 口令错 / 413 太大 / 415 不是 wav / 422 wav 参数不对 / 400 参数非法

GET /api/health
    → 200 {"ok": true}，只给监控/部署自检用，不读也不写任何录音数据。

落盘
----
<data-dir>/<mode>/<id>.wav       mode ∈ {whisper, normal}
<data-dir>/_superseded/…         显式 overwrite=1 时被替换掉的旧文件
<data-dir>/manifest.csv          每收到一段追加一行（含 sha256、时长、电平）

用法
----
    RECORDER_TOKEN=xxxx python3 upload_server.py --data-dir ./bench-real
    # 本地联调（顺便托管静态页面，和 Nginx 同源部署等价）：
    python3 upload_server.py --data-dir ./bench-real --static-dir ../ --port 8787
"""
from __future__ import annotations

import argparse
import array
import csv
import hashlib
import hmac
import io
import json
import math
import os
import re
import socket
import sys
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

SERVICE = "whisper-recorder"
VERSION = "1.0.0"
ALLOWED_MODES = ("whisper", "normal")
WAV_TYPES = {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}
ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,32}$")
MANIFEST_HEADER = [
    "received_at", "mode", "id", "category", "ref", "file",
    "bytes", "sha256", "duration_s", "rms_dbfs", "status", "remote",
]


class Config:
    data_dir: Path = Path("bench-real")
    static_dir: Path | None = None
    token: str = ""
    max_bytes: int = 8 * 1024 * 1024
    max_duration: float = 60.0
    allow_origins: tuple[str, ...] = ()
    behind_proxy: bool = False
    log_file: Path | None = None
    lock = threading.Lock()
    started_at = time.time()


CFG = Config()


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, file=sys.stderr, flush=True)
    if CFG.log_file:
        try:
            with open(CFG.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


class WavError(Exception):
    pass


class WavInfo:
    __slots__ = ("channels", "rate", "width", "frames", "duration", "rms_dbfs")

    def __init__(self, channels: int, rate: int, width: int, frames: int, rms_dbfs: float):
        self.channels = channels
        self.rate = rate
        self.width = width
        self.frames = frames
        self.duration = frames / rate if rate else 0.0
        self.rms_dbfs = rms_dbfs


def inspect_wav(data: bytes) -> WavInfo:
    """校验并解析 WAV；不是合法 PCM WAV 就抛 WavError。"""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise WavError("不是 WAV（RIFF/WAVE 头缺失）")
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels = w.getnchannels()
            rate = w.getframerate()
            width = w.getsampwidth()
            frames = w.getnframes()
            if w.getcomptype() != "NONE":
                raise WavError("只收未压缩 PCM WAV")
            raw = w.readframes(frames)
    except WavError:
        raise
    except (wave.Error, EOFError) as exc:
        raise WavError(f"WAV 解析失败：{exc}") from exc
    if width != 2:
        raise WavError("只收 16 bit PCM")
    if not frames:
        raise WavError("空音频")
    pcm = array.array("h")
    pcm.frombytes(raw[: (len(raw) // 2) * 2])
    if sys.byteorder == "big":
        pcm.byteswap()
    total = 0
    for v in pcm:
        total += v * v
    rms = math.sqrt(total / len(pcm)) / 32768.0 if len(pcm) else 0.0
    return WavInfo(channels, rate, width, frames, round(20 * math.log10(max(rms, 1e-6)), 1))


def append_manifest(row: list) -> None:
    with CFG.lock:
        CFG.data_dir.mkdir(parents=True, exist_ok=True)
        path = CFG.data_dir / "manifest.csv"
        fresh = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if fresh:
                writer.writerow(MANIFEST_HEADER)
            writer.writerow(row)


def store_file(mode: str, sid: str, data: bytes, overwrite: bool) -> tuple[str, Path]:
    """原子落盘：默认绝不覆盖；overwrite=True 时旧文件挪到 _superseded/。"""
    dest_dir = CFG.data_dir / mode
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / f"{sid}.wav"
    replaced = False
    with CFG.lock:
        if final.exists():
            if not overwrite:
                return "duplicate", final
            sup = CFG.data_dir / "_superseded" / mode
            sup.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            final.replace(sup / f"{sid}-{stamp}.wav")
            replaced = True
        tmp = dest_dir / f".{sid}.{uuid.uuid4().hex}.tmp"
        tmp.write_bytes(data)
        try:
            os.link(tmp, final)  # 原子且不覆盖
        except FileExistsError:
            return "duplicate", final
        except OSError:
            # 某些文件系统不支持硬链接，退回独占创建
            try:
                with open(final, "xb") as f:
                    f.write(data)
            except FileExistsError:
                return "duplicate", final
        finally:
            tmp.unlink(missing_ok=True)
    return ("replaced" if replaced else "stored"), final


class Handler(SimpleHTTPRequestHandler):
    server_version = f"{SERVICE}/{VERSION}"
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(CFG.static_dir) if CFG.static_dir else None, **kwargs)

    # ---------- 基础响应 ----------

    def _cors(self) -> None:
        origin = self.headers.get("Origin", "")
        if CFG.allow_origins and origin in CFG.allow_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Auth-Token")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _err(self, status: int, code: str, message: str, **extra) -> None:
        payload = {"ok": False, "error": code, "message": message}
        payload.update(extra)
        self._json(status, payload)

    def log_message(self, fmt: str, *args) -> None:  # 默认访问日志换成统一格式
        log(f"{self.remote()} {fmt % args}")

    def remote(self) -> str:
        if CFG.behind_proxy:
            fwd = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
            if fwd:
                return fwd
        return self.client_address[0]

    # ---------- 鉴权 ----------

    def _drain(self, limit: int = 0) -> None:
        """提前拒绝时把请求体读掉：否则客户端还在写、服务端已关连接，响应会被 RST 吞掉。"""
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = 0
        cap = limit or (CFG.max_bytes * 4)
        remaining = min(size, cap)
        while remaining > 0:
            chunk = self.rfile.read(min(65536, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
        if size > cap:
            self.close_connection = True

    def _authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        token = ""
        if header.lower().startswith("bearer "):
            token = header[7:].strip()
        elif self.headers.get("X-Auth-Token"):
            token = (self.headers.get("X-Auth-Token") or "").strip()
        if not token:
            return False
        return hmac.compare_digest(token, CFG.token)

    def _deny(self) -> None:
        time.sleep(0.3)  # 稍微拖慢暴力猜口令
        self._drain()
        self._err(HTTPStatus.UNAUTHORIZED, "unauthorized", "口令不对或没带口令")

    # ---------- 路由 ----------

    def do_OPTIONS(self) -> None:  # noqa: N802
        if not CFG.allow_origins:
            self._err(HTTPStatus.METHOD_NOT_ALLOWED, "method_not_allowed", "只支持 POST")
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if not self._authorized():
            self._deny()
            return
        if path == "/api/ping":
            self._json(HTTPStatus.OK, {"ok": True, "service": SERVICE, "version": VERSION})
            return
        if path == "/api/upload":
            self._handle_upload()
            return
        self._err(HTTPStatus.NOT_FOUND, "not_found", f"没有这个接口：{path}")

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/api/health":
            self._json(HTTPStatus.OK, {
                "ok": True,
                "service": SERVICE,
                "version": VERSION,
                "uptime_s": round(time.time() - CFG.started_at, 1),
            })
            return
        if path.startswith("/api/"):
            self._err(HTTPStatus.METHOD_NOT_ALLOWED, "method_not_allowed",
                      "上传只接受 POST（/api/upload）", allow="POST")
            return
        if not CFG.static_dir:
            self._err(HTTPStatus.NOT_FOUND, "not_found", "本服务没配置静态目录，页面请由 Nginx 托管")
            return
        super().do_GET()

    def _method_not_allowed(self) -> None:
        self._drain()
        self._err(HTTPStatus.METHOD_NOT_ALLOWED, "method_not_allowed", "只接受 POST 上传", allow="POST")

    do_PUT = _method_not_allowed  # noqa: N815
    do_DELETE = _method_not_allowed  # noqa: N815
    do_PATCH = _method_not_allowed  # noqa: N815

    # ---------- 上传 ----------

    def _handle_upload(self) -> None:
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)

        def one(key: str, limit: int = 0) -> str:
            val = (query.get(key) or [""])[0]
            return val[:limit] if limit else val

        mode = one("mode", 16).strip()
        sid = one("id", 32).strip()
        ref = one("ref", 500)
        category = one("category", 60)
        overwrite = one("overwrite", 8).strip() in ("1", "true", "yes")

        if mode not in ALLOWED_MODES:
            self._drain()
            self._err(HTTPStatus.BAD_REQUEST, "bad_mode", "mode 只能是 whisper / normal")
            return
        if not ID_RE.match(sid):
            self._drain()
            self._err(HTTPStatus.BAD_REQUEST, "bad_id", "id 只能是字母数字下划线短横，长度 1–32")
            return

        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype not in WAV_TYPES:
            self._drain()
            self._err(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "bad_type",
                      f"只接受 audio/wav，收到 {ctype or '空'}")
            return

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._err(HTTPStatus.LENGTH_REQUIRED, "length_required", "必须带 Content-Length")
            return
        try:
            size = int(raw_len)
        except ValueError:
            self._drain()
            self._err(HTTPStatus.BAD_REQUEST, "bad_length", "Content-Length 不合法")
            return
        if size <= 0:
            self._err(HTTPStatus.BAD_REQUEST, "empty_body", "空请求体")
            return
        if size > CFG.max_bytes:
            self._drain()
            self._err(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too_large",
                      f"超过上限 {CFG.max_bytes} 字节")
            return

        data = self.rfile.read(size)
        if len(data) != size:
            self._err(HTTPStatus.BAD_REQUEST, "short_body", "请求体不完整")
            return

        try:
            info = inspect_wav(data)
        except WavError as exc:
            self._err(HTTPStatus.UNPROCESSABLE_ENTITY, "bad_wav", str(exc))
            return

        if (info.channels, info.rate, info.width) != (1, 16000, 2):
            self._err(HTTPStatus.UNPROCESSABLE_ENTITY, "bad_wav",
                      f"需要 16 kHz 单声道 16 bit，收到 {info.rate} Hz / {info.channels} ch / {info.width * 8} bit")
            return
        if info.duration > CFG.max_duration:
            self._err(HTTPStatus.UNPROCESSABLE_ENTITY, "too_long",
                      f"单段时长 {info.duration:.1f}s 超过 {CFG.max_duration:.0f}s")
            return

        try:
            status, path = store_file(mode, sid, data, overwrite)
        except OSError as exc:
            log(f"落盘失败 {mode}/{sid}: {exc}")
            self._err(HTTPStatus.INTERNAL_SERVER_ERROR, "io_error", "服务器写文件失败")
            return

        rel = f"{mode}/{sid}.wav"
        if status == "duplicate":
            append_manifest([
                datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                mode, sid, category, ref, rel, len(data),
                hashlib.sha256(data).hexdigest(), f"{info.duration:.2f}", f"{info.rms_dbfs:.1f}",
                "duplicate", self.remote(),
            ])
            self._err(HTTPStatus.CONFLICT, "duplicate",
                      f"服务器已有 {rel}，没有覆盖（需要覆盖请带 overwrite=1）",
                      file=rel)
            return

        if status == "replaced":
            append_manifest([
                datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                mode, sid, category, ref, rel, len(data),
                hashlib.sha256(data).hexdigest(), f"{info.duration:.2f}", f"{info.rms_dbfs:.1f}",
                "replaced", self.remote(),
            ])
        else:
            append_manifest([
                datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                mode, sid, category, ref, rel, len(data),
                hashlib.sha256(data).hexdigest(), f"{info.duration:.2f}", f"{info.rms_dbfs:.1f}",
                "stored", self.remote(),
            ])

        log(f"已存 {rel} {len(data)}B {info.duration:.2f}s {info.rms_dbfs:.1f}dBFS [{status}] {self.remote()}")
        self._json(HTTPStatus.OK, {
            "ok": True,
            "status": status,
            "file": rel,
            "bytes": len(data),
            "duration_s": round(info.duration, 2),
            "rms_dbfs": info.rms_dbfs,
            "sha256": hashlib.sha256(data).hexdigest(),
        })


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="whisper-type 录音上传服务（标准库实现）")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址，Nginx 反代时用 127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--data-dir", default="./bench-real", help="落盘目录（内含 whisper/ normal/ manifest.csv）")
    ap.add_argument("--static-dir", default=None, help="顺便托管静态页面（本地联调 / 单进程演示用）")
    ap.add_argument("--token", default=os.environ.get("RECORDER_TOKEN", ""), help="口令（也可用 RECORDER_TOKEN 环境变量）")
    ap.add_argument("--token-file", default=None, help="从文件读口令（systemd 用）")
    ap.add_argument("--max-bytes", type=int, default=8 * 1024 * 1024, help="单段 WAV 上限，默认 8 MiB")
    ap.add_argument("--max-duration", type=float, default=60.0, help="单段时长上限（秒）")
    ap.add_argument("--allow-origin", action="append", default=[], help="跨域部署时允许的页面源，可重复")
    ap.add_argument("--behind-proxy", action="store_true", help="信任 X-Forwarded-For（Nginx 反代时开）")
    ap.add_argument("--log-file", default=None, help="额外把日志写到文件")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    token = args.token.strip()
    if args.token_file:
        try:
            token = Path(args.token_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            print(f"读不到口令文件：{exc}", file=sys.stderr)
            return 2
    if not token:
        print("必须配置口令：--token / --token-file / RECORDER_TOKEN。\n"
              "上传接口不接受无口令启动。", file=sys.stderr)
        return 2
    if len(token) < 12:
        print("口令太短（至少 12 位），换一个长一点的。", file=sys.stderr)
        return 2

    CFG.token = token
    CFG.data_dir = Path(args.data_dir).expanduser().resolve()
    CFG.static_dir = Path(args.static_dir).expanduser().resolve() if args.static_dir else None
    CFG.max_bytes = args.max_bytes
    CFG.max_duration = args.max_duration
    CFG.allow_origins = tuple(args.allow_origin)
    CFG.behind_proxy = args.behind_proxy
    CFG.log_file = Path(args.log_file).expanduser() if args.log_file else None
    CFG.data_dir.mkdir(parents=True, exist_ok=True)

    httpd = Server((args.host, args.port), Handler)
    local_ip = args.host
    try:
        if args.host in ("0.0.0.0", "::"):
            local_ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        pass
    print(
        f"{SERVICE} {VERSION} 已启动\n"
        f"  监听    http://{local_ip}:{args.port}\n"
        f"  数据    {CFG.data_dir}\n"
        f"  页面    {CFG.static_dir or '（未托管，由 Nginx 负责）'}\n"
        f"  上限    {CFG.max_bytes / 1024 / 1024:.1f} MiB / 段，{CFG.max_duration:.0f}s / 段\n"
        f"  口令    已配置（{len(token)} 位）\n",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("收到 Ctrl+C，退出")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
