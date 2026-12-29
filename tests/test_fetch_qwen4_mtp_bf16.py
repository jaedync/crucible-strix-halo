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
        # Pinned 1207 constants and cryptographic norm fingerprints must match Rust mtp_fetch.rs.
        self.assertNotIn("/resolve/main", mod.MTP_1207_BASE_URL)
        m1207 = re.search(r"/resolve/([0-9a-f]{40})$", mod.MTP_1207_BASE_URL)
        self.assertIsNotNone(m1207, f"MTP_1207_BASE_URL must end in 40-hex commit SHA: {mod.MTP_1207_BASE_URL}")
        self.assertNotEqual(mod.MTP_1207_BASE_URL, mod.DEFAULT_BASE_URL)
        self.assertNotEqual(mod.MTP_1207_TENSOR_SHA256, mod.EXPECTED_TENSOR_SHA256)
        self.assertNotEqual(mod.MTP_1207_NORM_SHA256, mod.PRE_1207_NORM_SHA256)
        for const_name in ("MTP_1207_BASE_URL", "MTP_1207_TENSOR_SHA256", "PRE_1207_NORM_SHA256", "MTP_1207_NORM_SHA256"):
            val = getattr(mod, const_name)
            self.assertRegex(
                rust_src,
                r'pub const ' + const_name + r':\s*&str\s*=\s*"' + re.escape(val) + r'";',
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

    def test_revision_detection_and_1207_selection(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("fetch_qwen4_mtp_bf16", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Synthetic 2048-element BF16 norm vectors for pre-1207, 1207, and unknown packs
        # (exponent 0x3F = ~1.0 so F16/F32 round-trip cleanly).
        norm_pre = b"".join(bytes([i & 0x7F, 0x3F]) for i in range(2048))
        norm_1207 = b"".join(bytes([(i * 3 + 1) & 0x7F, 0x3F]) for i in range(2048))
        norm_unk = b"".join(bytes([(i * 5 + 2) & 0x7F, 0x3F]) for i in range(2048))
        norm_map = {
            hashlib.sha256(norm_pre).hexdigest(): "pre-1207",
            hashlib.sha256(norm_1207).hexdigest(): "1207",
        }

        # Case 1: Indexed pre-1207 pack.
        d_pre = self.t / "ckpt-pre"
        d_pre.mkdir()
        (d_pre / "shard-1.safetensors").write_bytes(
            make_safetensors({mod.MTP_NORM_TENSOR_NAME: ("BF16", [2048], norm_pre)})
        )
        (d_pre / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {mod.MTP_NORM_TENSOR_NAME: "shard-1.safetensors"}})
        )
        self.assertEqual(mod.probe_mtp_revision(d_pre, norm_map), "pre-1207")

        # Case 2: 1207 pack with stale index.json pointing to shard without mtp.*, overridden by mtp4.safetensors.
        d_1207 = self.t / "ckpt-1207-stale"
        d_1207.mkdir()
        (d_1207 / "model-00003.safetensors").write_bytes(make_safetensors({"other.weight": ("BF16", [4], b"\x00" * 8)}))
        (d_1207 / "mtp4.safetensors").write_bytes(
            make_safetensors({mod.MTP_NORM_TENSOR_NAME: ("BF16", [2048], norm_1207)})
        )
        (d_1207 / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {mod.MTP_NORM_TENSOR_NAME: "model-00003.safetensors"}})
        )
        self.assertEqual(mod.probe_mtp_revision(d_1207, norm_map), "1207")

        # Case 3: F16-encoded norm tensor normalizes to BF16 and still matches 1207.
        d_f16 = self.t / "ckpt-1207-f16"
        d_f16.mkdir()
        f16_bytes = b"".join(
            struct.pack("<e", struct.unpack("<f", b"\x00\x00" + norm_1207[i:i + 2])[0])
            for i in range(0, len(norm_1207), 2)
        )
        (d_f16 / "mtp4.safetensors").write_bytes(
            make_safetensors({mod.MTP_NORM_TENSOR_NAME: ("F16", [2048], f16_bytes)})
        )
        self.assertEqual(mod.probe_mtp_revision(d_f16, norm_map), "1207")

        # Case 4: Unrecognized MTP norm tensor returns "unknown" and CLI refuses auto-guessing.
        d_unk = self.t / "ckpt-unk"
        d_unk.mkdir()
        (d_unk / "shard-1.safetensors").write_bytes(
            make_safetensors({mod.MTP_NORM_TENSOR_NAME: ("BF16", [2048], norm_unk)})
        )
        (d_unk / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {mod.MTP_NORM_TENSOR_NAME: "shard-1.safetensors"}})
        )
        self.assertEqual(mod.probe_mtp_revision(d_unk, norm_map), "unknown")

        r_unk = subprocess.run(
            [sys.executable, str(TOOL), str(d_unk), "--from-local", str(self.src)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_unk.returncode, 0)
        self.assertIn("unrecognized", r_unk.stderr.lower())
        self.assertFalse((d_unk / "mtp_fc_hidden_bf16.safetensors").exists())

        # Explicit --revision 1207 enforces MTP_1207_TENSOR_SHA256 (not pre-1207).
        r_rev = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src), "--revision", "1207"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r_rev.returncode, 0)
        self.assertIn(mod.MTP_1207_TENSOR_SHA256, r_rev.stderr)
        self.assertFalse((self.dst / "mtp_fc_hidden_bf16.safetensors").exists())

    def test_non_object_json_safetensors_header_fails_cleanly(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("fetch_qwen4_mtp_bf16", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        for raw_json in (b"[]", b"123", b"null", b'"hello"'):
            bad_blob = struct.pack("<Q", len(raw_json)) + raw_json
            # M2a: _read_norm_tensor_bf16 and probe_mtp_revision return None instead of crashing.
            d = self.t / f"non-obj-{len(raw_json)}"
            d.mkdir(exist_ok=True)
            (d / "mtp4.safetensors").write_bytes(bad_blob)
            self.assertIsNone(mod._read_norm_tensor_bf16(d / "mtp4.safetensors"))
            self.assertIsNone(mod.probe_mtp_revision(d))

            # M2b: CLI --from-local fails with exit code 1 and clean FetchError (no AttributeError/TypeError traceback).
            src = self.t / f"non-obj-src-{len(raw_json)}"
            src.mkdir(exist_ok=True)
            (src / "model.safetensors").write_bytes(bad_blob)
            (src / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {TENSOR_NAME: "model.safetensors"}})
            )
            r = subprocess.run(
                [sys.executable, str(TOOL), str(self.dst), "--from-local", str(src)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertIn("expected JSON object", r.stderr)

    def test_existing_mismatched_sidecar_fails_nonzero_without_force(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("fetch_qwen4_mtp_bf16", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Write a synthetic existing sidecar (matches neither pre-1207 nor 1207).
        out = self.dst / "mtp_fc_hidden_bf16.safetensors"
        mod.write_patch_safetensors(out, self.payload)

        # M3a: Explicit --revision 1207 with mismatched existing file and no --force must fail non-zero.
        r = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src), "--revision", "1207"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("--force", r.stderr)

        # M3b: Existing file matching --expected-sha256 without --force exits 0 (Already exists).
        r_ok = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--expected-sha256", self.payload_sha],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        self.assertIn("Already exists", r_ok.stdout)

        # M3c: Existing file disagreeing with --expected-sha256 without --force exits 1.
        other_sha = "0" * 64
        r_bad = subprocess.run(
            [sys.executable, str(TOOL), str(self.dst), "--from-local", str(self.src),
             "--expected-sha256", other_sha],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
        self.assertIn("--force", r_bad.stderr)

        # M3d: Auto-detected 1207 target checkpoint with mismatched existing sidecar fails non-zero.
        d_1207 = self.t / "ckpt-1207-mismatch"
        d_1207.mkdir()
        mod.write_patch_safetensors(d_1207 / "mtp_fc_hidden_bf16.safetensors", self.payload)
        orig_probe = mod.probe_mtp_revision
        orig_fc_map = mod.FC_SHA_TO_REVISION
        try:
            mod.probe_mtp_revision = lambda _p, _m=None: "1207"
            mod.FC_SHA_TO_REVISION = {self.payload_sha: "pre-1207"}
            rc = mod.main([str(d_1207), "--from-local", str(self.src)])
            self.assertEqual(rc, 1)
        finally:
            mod.probe_mtp_revision = orig_probe
            mod.FC_SHA_TO_REVISION = orig_fc_map

    def test_f16_and_f32_to_bf16_rne_edge_vectors(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("fetch_qwen4_mtp_bf16", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def f16_to_bf16(u16):
            val = struct.unpack("<e", struct.pack("<H", u16))[0]
            return struct.unpack("<H", mod._f32_to_bf16_rne(val))[0]

        def f32_bits_to_bf16(u32):
            val = struct.unpack("<f", struct.pack("<I", u32))[0]
            return struct.unpack("<H", mod._f32_to_bf16_rne(val))[0]

        # +/- zero.
        self.assertEqual(f16_to_bf16(0x0000), 0x0000)
        self.assertEqual(f16_to_bf16(0x8000), 0x8000)
        # Smallest +/- F16 subnormal (2^-24) and largest F16 subnormal (1023 * 2^-24 -> rounds up to 0x3880).
        self.assertEqual(f16_to_bf16(0x0001), 0x3380)
        self.assertEqual(f16_to_bf16(0x8001), 0xB380)
        self.assertEqual(f16_to_bf16(0x03FF), 0x3880)
        # RNE ties (even down, odd up, > halfway up).
        self.assertEqual(f32_bits_to_bf16(0x3F808000), 0x3F80)
        self.assertEqual(f32_bits_to_bf16(0x3F818000), 0x3F82)
        self.assertEqual(f32_bits_to_bf16(0x3F808001), 0x3F81)
        self.assertEqual(f32_bits_to_bf16(0xBF818000), 0xBF82)
        # +/- Inf and NaN (quieted with bit 0x0040).
        self.assertEqual(f16_to_bf16(0x7C00), 0x7F80)
        self.assertEqual(f16_to_bf16(0xFC00), 0xFF80)
        self.assertEqual(f16_to_bf16(0x7E00) & 0x7FC0, 0x7FC0)
        self.assertEqual(f32_bits_to_bf16(0x7F800001) & 0x7FC0, 0x7FC0)

    def test_safetensors_index_and_header_byte_caps(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("fetch_qwen4_mtp_bf16", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod.MAX_INDEX_BYTES, 64 * 1024 * 1024)
        self.assertEqual(mod.MAX_HEADER_BYTES, 100 * 1024 * 1024)

        # 1. > 8 MiB (9 MiB) index succeeds over both local extract and HTTP Range fetch.
        nine_src = self.t / "nine-mib-src"
        nine_src.mkdir()
        shard_name = "model-00001-of-00001.safetensors"
        (nine_src / shard_name).write_bytes(
            make_safetensors({TENSOR_NAME: ("BF16", [ROWS, COLS], self.payload)})
        )
        prefix = json.dumps({"weight_map": {TENSOR_NAME: shard_name}}).encode("utf-8")
        nine_idx = prefix + b" " * ((9 * 1024 * 1024) - len(prefix))
        (nine_src / "model.safetensors.index.json").write_bytes(nine_idx)
        self.assertEqual(mod.extract_from_local(nine_src), self.payload)

        handler = type("H", (_RangeHandler,), {"root": nine_src})
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        self.assertEqual(mod.fetch_from_http(base_url, allow_insecure_local=True), self.payload)

        # 2. > 64 MiB index fails closed on local extract.
        over_src = self.t / "over-idx-src"
        over_src.mkdir()
        over_idx = over_src / "model.safetensors.index.json"
        with open(over_idx, "wb") as f:
            f.write(prefix)
            f.truncate((64 * 1024 * 1024) + 1)
        with self.assertRaises(mod.FetchError):
            mod.extract_from_local(over_src)

        # 3. 65 MiB safetensors header succeeds; > 100 MiB header fails closed.
        hdr_ok_src = self.t / "hdr-65mib-src"
        hdr_ok_src.mkdir()
        hdr_prefix = (
            f'{{"{TENSOR_NAME}":{{"dtype":"BF16","shape":[{ROWS},{COLS}],"data_offsets":[0,{TENSOR_BYTES}]}}'
        ).encode("utf-8")
        hdr_len = 65 * 1024 * 1024
        hdr_bytes = hdr_prefix + b" " * (hdr_len - len(hdr_prefix) - 1) + b"}"
        with open(hdr_ok_src / shard_name, "wb") as f:
            f.write(struct.pack("<Q", hdr_len))
            f.write(hdr_bytes)
            f.write(self.payload)
        (hdr_ok_src / "model.safetensors.index.json").write_bytes(prefix)
        self.assertEqual(mod.extract_from_local(hdr_ok_src), self.payload)

        hdr_over_src = self.t / "hdr-over-src"
        hdr_over_src.mkdir()
        over_hdr_len = (100 * 1024 * 1024) + 1
        with open(hdr_over_src / shard_name, "wb") as f:
            f.write(struct.pack("<Q", over_hdr_len))
            f.write(b"{}")
        (hdr_over_src / "model.safetensors.index.json").write_bytes(prefix)
        with self.assertRaises(mod.FetchError):
            mod.extract_from_local(hdr_over_src)


if __name__ == "__main__":
    unittest.main()
