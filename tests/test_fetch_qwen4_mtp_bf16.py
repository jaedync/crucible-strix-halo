"""Tests for tools/fetch_qwen4_mtp_bf16.py (local extract and HTTP Range fetch)."""
import hashlib
import http.server
import json
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/fetch_qwen4_mtp_bf16.py"
TENSOR_NAME = "mtp.fc_hidden.weight"
ROWS, COLS = 2048, 2048
TENSOR_BYTES = ROWS * COLS * 2


def make_safetensors(tensors):
    """Build a valid safetensors blob from {name: (dtype, shape, raw_bytes)}."""
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(body)


def read_safetensors_tensor(path, name):
    raw = Path(path).read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + hdr_len].decode("utf-8"))
    info = header[name]
    s, e = info["data_offsets"]
    return info["dtype"], info["shape"], raw[8 + hdr_len + s:8 + hdr_len + e]


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    root = None

    def log_message(self, format, *args):
        return

    def do_GET(self):
        rel = self.path.lstrip("/").split("?", 1)[0]
        target = self.root / rel
        if not target.is_file():
            self.send_error(404)
            return
        data = target.read_bytes()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            s_str, e_str = rng[6:].split("-", 1)
            start = int(s_str)
            end = int(e_str) if e_str else len(data) - 1
            chunk = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class FetchQwen4MtpBf16Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.payload = bytes(i & 0xFF for i in range(TENSOR_BYTES))
        self.src = self.t / "fp8-src"
        self.src.mkdir()
        shard_name = "model-00033-of-00033.safetensors"
        blob = make_safetensors({
            "other.weight": ("BF16", [4, 4], b"\x00" * 32),
            TENSOR_NAME: ("BF16", [ROWS, COLS], self.payload),
        })
        (self.src / shard_name).write_bytes(blob)
        (self.src / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {TENSOR_NAME: shard_name, "other.weight": shard_name}})
        )
        self.dst = self.t / "exl3-dst"
        self.dst.mkdir()
        self.payload_sha = hashlib.sha256(self.payload).hexdigest()

    def test_default_base_url_uses_pinned_40_hex_revision(self):
        import importlib.util
        import re
        spec = importlib.util.spec_from_file_location("fetch_qwen4_mtp_bf16", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertNotIn("/resolve/main", mod.DEFAULT_BASE_URL)
        m = re.search(r"/resolve/([0-9a-f]{40})$", mod.DEFAULT_BASE_URL)
        self.assertIsNotNone(m, f"DEFAULT_BASE_URL must end in a 40-hex commit SHA: {mod.DEFAULT_BASE_URL}")
        rust_src = (ROOT / "rust/crucible-server/src/cli/mtp_fetch.rs").read_text()
        self.assertRegex(
            rust_src,
            r'pub const DEFAULT_BASE_URL:\s*&str\s*=\s*"' + re.escape(mod.DEFAULT_BASE_URL) + r'";',
        )
        self.assertRegex(
            rust_src,
            r'pub const EXPECTED_TENSOR_SHA256:\s*&str\s*=\s*"' + re.escape(mod.EXPECTED_TENSOR_SHA256) + r'";',
        )

    def test_extracts_from_local_checkpoint(self):
        r = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--expected-sha256", self.payload_sha],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.dst / "mtp_fc_hidden_bf16.safetensors"
        self.assertTrue(out.is_file())
        dtype, shape, raw = read_safetensors_tensor(out, TENSOR_NAME)
        self.assertEqual(dtype, "BF16")
        self.assertEqual(shape, [ROWS, COLS])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.payload_sha)

    def test_fetches_exact_range_over_http(self):
        handler = type("H", (_RangeHandler,), {"root": self.src})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        # addCleanup runs LIFO: register server_close first so shutdown runs first.
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        r = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--base-url", base_url, "--allow-insecure-local",
             "--expected-sha256", self.payload_sha],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.dst / "mtp_fc_hidden_bf16.safetensors"
        self.assertTrue(out.is_file())
        dtype, shape, raw = read_safetensors_tensor(out, TENSOR_NAME)
        self.assertEqual(dtype, "BF16")
        self.assertEqual(shape, [ROWS, COLS])
        self.assertEqual(raw, self.payload)

    def test_refuses_sha256_mismatch_and_writes_no_file(self):
        # Default pinned EXPECTED_TENSOR_SHA256 must reject synthetic payload on both local and HTTP paths.
        r = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SHA-256 mismatch", r.stderr)
        self.assertFalse((self.dst / "mtp_fc_hidden_bf16.safetensors").exists())

        handler = type("H", (_RangeHandler,), {"root": self.src})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        r2 = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--base-url", base_url, "--allow-insecure-local"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("SHA-256 mismatch", r2.stderr)
        self.assertFalse((self.dst / "mtp_fc_hidden_bf16.safetensors").exists())

    def test_sha256_flag_validation_and_opt_out(self):
        # Conflicting --expected-sha256 and --no-verify-sha256 must be rejected by argparse.
        r_conflict = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--expected-sha256", self.payload_sha, "--no-verify-sha256"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_conflict.returncode, 2)
        self.assertIn("not allowed with argument", r_conflict.stderr)

        # Malformed --expected-sha256 must fail fast without writing any file.
        r_bad = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--expected-sha256", "not-a-sha"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_bad.returncode, 1)
        self.assertIn("64 hex characters", r_bad.stderr)
        self.assertFalse((self.dst / "mtp_fc_hidden_bf16.safetensors").exists())

        # Uppercase + surrounding whitespace is accepted.
        r_upper = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--expected-sha256", f"  {self.payload_sha.upper()}\n"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_upper.returncode, 0, r_upper.stdout + r_upper.stderr)
        self.assertTrue((self.dst / "mtp_fc_hidden_bf16.safetensors").is_file())

        # Explicit --no-verify-sha256 opt-out succeeds with --force.
        r_skip = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--no-verify-sha256", "--force"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_skip.returncode, 0, r_skip.stdout + r_skip.stderr)

    def test_refuses_wrong_dtype_or_shape(self):
        bad_src = self.t / "bad-src"
        bad_src.mkdir()
        shard = "model.safetensors"
        (bad_src / shard).write_bytes(make_safetensors({TENSOR_NAME: ("F32", [4, 4], b"\x00" * 64)}))
        (bad_src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {TENSOR_NAME: shard}}))
        r = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(bad_src)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse((self.dst / "mtp_fc_hidden_bf16.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
