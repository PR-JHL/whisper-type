"""上传服务（tools/recorder/server/upload_server.py）的接口测试，只用标准库。

    python3 -m unittest discover -s tests -p "test_recorder_upload.py" -v

覆盖：口令鉴权、只接受 POST、Content-Type / WAV 参数校验、大小上限、重复 id 不覆盖、
显式 overwrite 走 _superseded/、manifest 追加。
"""
from __future__ import annotations

import importlib.util
import io
import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave
from pathlib import Path

SERVER_PATH = Path(__file__).resolve().parents[1] / "tools" / "recorder" / "server" / "upload_server.py"
spec = importlib.util.spec_from_file_location("upload_server_under_test", SERVER_PATH)
server_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_mod)

TOKEN = "test-token-0123456789"
MAX_BYTES = 200_000


def make_wav(seconds: float = 0.5, rate: int = 16000, channels: int = 1, width: int = 2, amp: int = 3000) -> bytes:
    frames = int(rate * seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        data = bytearray()
        for i in range(frames):
            sample = amp if (i // 40) % 2 == 0 else -amp
            if width == 2:
                data += sample.to_bytes(2, "little", signed=True) * channels
            else:
                data += bytes([128]) * channels
        w.writeframes(bytes(data))
    return buf.getvalue()


class UploadServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="rec-upload-"))
        cls.data = cls.tmp / "bench-real"
        cls.data.mkdir()
        server_mod.CFG.data_dir = cls.data
        server_mod.CFG.static_dir = None
        server_mod.CFG.token = TOKEN
        server_mod.CFG.max_bytes = MAX_BYTES
        server_mod.CFG.max_duration = 30
        server_mod.CFG.allow_origins = ()
        server_mod.CFG.behind_proxy = False
        server_mod.CFG.log_file = None
        server_mod.log = lambda *a, **k: None  # 测试时别刷屏
        cls.httpd = server_mod.Server(("127.0.0.1", 0), server_mod.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.wav = make_wav()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---------- helpers ----------

    def call(self, path: str, body: bytes | None = None, token: str | None = TOKEN,
             ctype: str = "audio/wav", method: str | None = None):
        url = f"http://127.0.0.1:{self.port}{path}"
        headers = {}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if ctype:
            headers["Content-Type"] = ctype
        req = urllib.request.Request(url, data=body, headers=headers, method=method or ("POST" if body is not None else "GET"))
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {"raw": raw}
            return e.code, payload

    def upload(self, sid: str = "001", mode: str = "whisper", **kw):
        q = f"/api/upload?mode={mode}&id={sid}&ref=%E6%B5%8B%E8%AF%95&category=%E6%97%A5%E5%B8%B8"
        if kw.pop("overwrite", False):
            q += "&overwrite=1"
        body = kw.pop("body", self.wav)
        return self.call(q, body=body, **kw)

    def manifest_rows(self) -> list[list[str]]:
        path = self.data / "manifest.csv"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        import csv

        return list(csv.reader(lines))

    # ---------- 基础 ----------

    def test_health_is_get_without_token(self):
        status, payload = self.call("/api/health", token=None)
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["service"], "whisper-recorder")

    def test_ping_requires_token(self):
        self.assertEqual(self.call("/api/ping", body=b"", token=None)[0], 401)
        self.assertEqual(self.call("/api/ping", body=b"", token="wrong-token-000")[0], 401)
        status, payload = self.call("/api/ping", body=b"")
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])

    def test_upload_requires_token(self):
        status, payload = self.upload("002", token=None)
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"], "unauthorized")
        self.assertFalse((self.data / "whisper" / "002.wav").exists())

    # ---------- 落盘 ----------

    def test_upload_stores_wav_and_appends_manifest(self):
        status, payload = self.upload("010")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["status"], "stored")
        self.assertEqual(payload["file"], "whisper/010.wav")
        stored = self.data / "whisper" / "010.wav"
        self.assertTrue(stored.exists())
        self.assertEqual(stored.read_bytes(), self.wav)
        self.assertEqual(payload["duration_s"], 0.5)
        rows = self.manifest_rows()
        self.assertEqual(rows[0][:6], ["received_at", "mode", "id", "category", "ref", "file"])
        match = [r for r in rows if len(r) > 6 and r[1] == "whisper" and r[2] == "010"]
        self.assertEqual(len(match), 1)
        self.assertEqual(match[0][6], str(len(self.wav)))
        self.assertEqual(match[0][10], "stored")
        self.assertEqual(match[0][3], "日常")

    def test_duplicate_is_not_silently_overwritten(self):
        first = self.upload("020")
        self.assertEqual(first[0], 200)
        before = (self.data / "whisper" / "020.wav").read_bytes()

        other = make_wav(seconds=0.3, amp=1000)
        status, payload = self.upload("020", body=other)
        self.assertEqual(status, 409, payload)
        self.assertEqual(payload["error"], "duplicate")
        self.assertEqual((self.data / "whisper" / "020.wav").read_bytes(), before)
        dup_rows = [r for r in self.manifest_rows() if len(r) > 10 and r[2] == "020" and r[10] == "duplicate"]
        self.assertEqual(len(dup_rows), 1)

    def test_explicit_overwrite_keeps_old_copy(self):
        self.assertEqual(self.upload("030")[0], 200)
        other = make_wav(seconds=0.25, amp=800)
        status, payload = self.upload("030", body=other, overwrite=True)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["status"], "replaced")
        self.assertEqual((self.data / "whisper" / "030.wav").read_bytes(), other)
        old = list((self.data / "_superseded" / "whisper").glob("030-*.wav"))
        self.assertEqual(len(old), 1)
        self.assertEqual(old[0].read_bytes(), self.wav)

    def test_normal_mode_goes_to_normal_dir(self):
        status, payload = self.upload("040", mode="normal")
        self.assertEqual(status, 200, payload)
        self.assertTrue((self.data / "normal" / "040.wav").exists())

    # ---------- 校验 ----------

    def test_rejects_bad_mode_and_id(self):
        self.assertEqual(self.upload("041", mode="low")[0], 400)
        self.assertEqual(self.upload("../../etc/passwd")[0], 400)
        status, payload = self.call("/api/upload?mode=whisper&id=099", body=self.wav)
        self.assertEqual(status, 200, payload)
        self.assertTrue((self.data / "whisper" / "099.wav").exists())

    def test_rejects_non_wav_content_type(self):
        status, payload = self.upload("050", ctype="application/octet-stream")
        self.assertEqual(status, 415)
        self.assertEqual(payload["error"], "bad_type")

    def test_rejects_fake_wav_bytes(self):
        status, payload = self.upload("051", body=b"not a wav at all" * 10)
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"], "bad_wav")
        self.assertFalse((self.data / "whisper" / "051.wav").exists())

    def test_rejects_wrong_sample_rate(self):
        status, payload = self.upload("052", body=make_wav(rate=48000))
        self.assertEqual(status, 422)
        self.assertIn("16 kHz", payload["message"])

    def test_rejects_stereo(self):
        status, payload = self.upload("053", body=make_wav(channels=2))
        self.assertEqual(status, 422)

    def test_rejects_too_large(self):
        big = make_wav(seconds=MAX_BYTES / (16000 * 2) + 0.5)
        self.assertGreater(len(big), MAX_BYTES)
        status, payload = self.upload("054", body=big)
        self.assertEqual(status, 413)
        self.assertEqual(payload["error"], "too_large")

    def test_only_post_on_api(self):
        self.assertEqual(self.call("/api/upload?mode=whisper&id=001", body=None)[0], 405)
        self.assertEqual(self.call("/api/upload", body=self.wav, method="PUT")[0], 405)
        self.assertEqual(self.call("/api/nope", body=b"{}")[0], 404)


if __name__ == "__main__":
    unittest.main()
