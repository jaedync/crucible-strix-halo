"""CPU unit tests for tools/qwen4_batch_gate.py (M3: Qwen4 batch exactness gate)."""
from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_batch_gate as gate  # noqa: E402


def _write_exe(path: Path, body: str) -> Path:
    if body.startswith("#!/usr/bin/env python3\n"):
        body = f"#!{sys.executable}\n" + body.split("\n", 1)[1]
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IRUSR)
    return path


def _make_fake_engine(path: Path, *, flip_batch_layer: int | None = None, bad_batch_id: bool = False) -> Path:
    script = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
import numpy as np

args = sys.argv[1:]
assert args[0] == "gen", args
if "--jobs" in args:
    jobs_file = Path(args[args.index("--jobs") + 1])
    for line in jobs_file.read_text().splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        jargs = job["args"]
        ids_file = Path(jargs[jargs.index("--ids-file") + 1])
        n_tok = int(jargs[jargs.index("--n") + 1])
        dump_dir = Path(jargs[jargs.index("--dump") + 1])
        dump_dir.mkdir(parents=True, exist_ok=True)
        prompt = [int(x) for x in ids_file.read_text().replace("\\n", ",").split(",") if x.strip()]
        seed = prompt[0] % 97
        for layer in range(4):
            arr = np.full((3, 16), float(seed + layer), dtype=np.float32)
            arr.tofile(dump_dir / f"h_{{layer:02d}}.f32")
        out_ids = [str(seed * 100 + i) for i in range(n_tok)]
        Path(job["stdout"]).write_text("ids: " + " ".join(out_ids) + "\\n")
        Path(job["stderr"]).write_text("")
    sys.exit(0)

if "--batch-list" in args:
    lst = Path(args[args.index("--batch-list") + 1])
    n_tok = int(args[args.index("--n") + 1])
    dump_dir = Path(args[args.index("--dump") + 1])
    lines = [l.strip() for l in lst.read_text().splitlines() if l.strip()]
    for k, line in enumerate(lines):
        prompt = [int(x) for x in line.split(",") if x.strip()]
        seed = prompt[0] % 97
        sdir = dump_dir / f"stream_{{k}}"
        sdir.mkdir(parents=True, exist_ok=True)
        for layer in range(4):
            arr = np.full((3, 16), float(seed + layer), dtype=np.float32)
            if {flip_batch_layer!r} is not None and k == 0 and layer == {flip_batch_layer!r} and len(lines) == 4:
                arr[1, 0] = np.float32(arr[1, 0] + 1.0)
            arr.tofile(sdir / f"h_{{layer:02d}}.f32")
        out_ids = [str(seed * 100 + i) for i in range(n_tok)]
        if {bad_batch_id!r} and k == 0 and len(lines) == 2:
            out_ids[0] = "999999"
        print(f"stream {{k}} ids: " + " ".join(out_ids))
    sys.exit(0)

sys.exit(2)
"""
    return _write_exe(path, script)


def _make_fake_server(path: Path, *, diverge_spec: bool = False, diverge_conc: bool = False) -> Path:
    script = f"""#!{sys.executable}
import hashlib, http.server, json, socketserver, sys, threading

port = int(sys.argv[sys.argv.index("--port") + 1])
active = 0
max_seen = 0
lock = threading.Lock()

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({{"data": [{{"id": "qwen4-fake"}}]}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()
    def do_POST(self):
        global active, max_seen
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length))
        with lock:
            active += 1
            if active > max_seen:
                max_seen = active
            cur = active
        prompt = req["messages"][0]["content"]
        base = int(hashlib.sha256(prompt.encode()).hexdigest()[:6], 16) % 10000
        ids = [base + i for i in range(4)]
        if {diverge_spec!r} and req.get("spec") is None and prompt.startswith("Write about the water"):
            ids[1] += 1
        if {diverge_conc!r} and cur >= 2:
            ids[0] += 1
        body = json.dumps({{"choices": [{{"token_ids": ids, "finish_reason": "length"}}]}}).encode()
        with lock:
            active -= 1
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True

ThreadedServer(("127.0.0.1", port), Handler).serve_forever()
"""
    return _write_exe(path, script)


class Qwen4BatchGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="q4gate-test-")
        self.addCleanup(self.tmp.cleanup)
        self.t = Path(self.tmp.name)
        self.ids_dir = self.t / "ids"
        self.ids_dir.mkdir()
        for idx, name in enumerate(gate.DEFAULT_PROMPT_NAMES):
            (self.ids_dir / f"{name}.ids").write_text(f"{10 + idx},20,30,40\n", encoding="utf-8")
        (self.ids_dir / "mixed.ids").write_text("17,20,30,40\n", encoding="utf-8")

    def test_verify_rows_output_passes_and_fails_closed(self):
        sixteen_ok = "".join(f"ok check {i}\n" for i in range(16)) + "qwen4_batch_rows_test: PASS (0 failed)\n"
        ok, info = gate.verify_rows_output(0, sixteen_ok, "")
        self.assertTrue(ok, info)
        self.assertEqual(info["ok_count"], 16)
        self.assertEqual(info["expect_checks"], 16)

        # Custom --expect-checks works when lowered explicitly, and rejects fewer lines.
        ok_two, info_two = gate.verify_rows_output(
            0,
            "ok case A\nok case B\nqwen4_batch_rows_test: PASS (0 failed)\n",
            "",
            expect_checks=2,
        )
        self.assertTrue(ok_two, info_two)
        self.assertEqual(info_two["ok_count"], 2)

        fifteen_ok = "".join(f"ok check {i}\n" for i in range(15)) + "qwen4_batch_rows_test: PASS (0 failed)\n"
        bad_cases = [
            (1, sixteen_ok, "", 16),
            (0, sixteen_ok.replace("ok check 0\n", "FAIL bad row\n"), "", 16),
            (0, "".join(f"ok check {i}\n" for i in range(16)) + "A-DONE\n", "", 16),
            (0, "qwen4_batch_rows_test: PASS (0 failed)\n", "", 16),
            (0, "ok one check\nqwen4_batch_rows_test: PASS (0 failed)\n", "", 16),
            (0, fifteen_ok, "", 16),
            (0, sixteen_ok, "MEMSTOP", 16),
            (0, sixteen_ok, "", 0),
        ]
        for rc, out, err, expect in bad_cases:
            with self.subTest(rc=rc, expect=expect, err=err, lines=len(out.splitlines())):
                ok2, _ = gate.verify_rows_output(rc, out, err, expect_checks=expect)
                self.assertFalse(ok2)

    def test_rows_subcommand_enforces_expect_checks_default_16(self):
        rows_short = _write_exe(
            self.t / "rows_short",
            f"#!{sys.executable}\nprint('ok single')\nprint('qwen4_batch_rows_test: PASS (0 failed)')\n",
        )
        rows_full = _write_exe(
            self.t / "rows_full",
            f"#!{sys.executable}\n"
            "for i in range(16): print(f'ok check {i}')\n"
            "print('qwen4_batch_rows_test: PASS (0 failed)')\n",
        )
        rc_short = gate.main(["rows", "--binary", str(rows_short), "--output", str(self.t / "r_short")])
        self.assertNotEqual(rc_short, 0)
        rc_override = gate.main([
            "rows", "--binary", str(rows_short), "--output", str(self.t / "r_short_1"), "--expect-checks", "1",
        ])
        self.assertEqual(rc_override, 0)
        rc_full = gate.main(["rows", "--binary", str(rows_full), "--output", str(self.t / "r_full")])
        self.assertEqual(rc_full, 0)

    def test_run_full_gate_requires_fp8_and_exl3_packs(self):
        fake_engine = self.t / "engine_bin"
        fake_engine.write_bytes(b"fake-engine")
        fake_rows = self.t / "rows_bin"
        fake_rows.write_bytes(b"fake-rows")

        orig_rows = gate.run_rows_gate
        orig_cli = gate.run_cli_probe
        orig_srv = gate.run_serve_probe
        self.addCleanup(setattr, gate, "run_rows_gate", orig_rows)
        self.addCleanup(setattr, gate, "run_cli_probe", orig_cli)
        self.addCleanup(setattr, gate, "run_serve_probe", orig_srv)
        gate.run_rows_gate = lambda *a, **kw: {"ok": True, "ok_count": kw.get("expect_checks", 16), "reasons": []}
        gate.run_cli_probe = lambda *a, **kw: {"ok": True, "reasons": []}
        gate.run_serve_probe = lambda *a, **kw: {"ok": True, "reasons": []}

        # Missing FP8 or missing EXL3 must fail closed even when all step runners return ok.
        bad_pack_sets = [
            ("only_exl3", ["exl3_only=/nonexistent"]),
            ("only_fp8", ["fp8=/nonexistent"]),
            ("two_exl3", ["exl3_408=/nonexistent/a", "exl3_505=/nonexistent/b"]),
            ("two_fp8", ["fp8_a=/nonexistent/a", "fp8_b=/nonexistent/b"]),
            ("duplicate_name", ["fp8=/nonexistent/a", "fp8=/nonexistent/b"]),
            ("unclassified", ["pack_a=/nonexistent/a", "pack_b=/nonexistent/b"]),
        ]
        for label, packs in bad_pack_sets:
            with self.subTest(case=label):
                out_dir = self.t / f"run_bad_{label}"
                argv = ["run", "--engine", str(fake_engine), "--rows-binary", str(fake_rows), "--output", str(out_dir)]
                for p in packs:
                    argv += ["--pack", p]
                rc = gate.main(argv)
                self.assertNotEqual(rc, 0)
                report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["verdict"], "Q4BATCH FAIL")

        # Named FP8 + EXL3 packs pass.
        out_ok = self.t / "run_ok_named"
        rc_ok = gate.main([
            "run", "--engine", str(fake_engine), "--rows-binary", str(fake_rows), "--output", str(out_ok),
            "--pack", "fp8=/nonexistent/fp8", "--pack", "exl3_408=/nonexistent/408",
        ])
        self.assertEqual(rc_ok, 0)
        self.assertEqual(json.loads((out_ok / "report.json").read_text(encoding="utf-8"))["verdict"], "Q4BATCH PASS")

        # Neutral pack names classified via checkpoint config.json / quantization_config.json also pass.
        fp8_dir = self.t / "ckpt_a"
        exl3_dir = self.t / "ckpt_b"
        fp8_dir.mkdir()
        exl3_dir.mkdir()
        (fp8_dir / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}), encoding="utf-8")
        # Upstream FP8 config.json alongside EXL3 quantization_config.json must classify as EXL3.
        (exl3_dir / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}), encoding="utf-8")
        (exl3_dir / "quantization_config.json").write_text(json.dumps({"quant_method": "exl3"}), encoding="utf-8")
        seen_expect: list[int] = []
        gate.run_rows_gate = lambda *a, **kw: (seen_expect.append(kw["expect_checks"]) or {"ok": True, "reasons": []})
        out_cfg = self.t / "run_ok_cfg"
        rc_cfg = gate.main([
            "run", "--engine", str(fake_engine), "--rows-binary", str(fake_rows), "--output", str(out_cfg),
            "--pack", f"pack_a={fp8_dir}", "--pack", f"pack_b={exl3_dir}",
            "--expect-checks", "16",
        ])
        self.assertEqual(rc_cfg, 0)
        self.assertEqual(seen_expect, [16])
        self.assertEqual(json.loads((out_cfg / "report.json").read_text(encoding="utf-8"))["verdict"], "Q4BATCH PASS")

    def test_evaluate_serve_results_rejects_unanchored_spec_prefix(self):
        sample = {"out": [{"ids": [1, 2, 3]}]}
        results = {"0_c1_r0": sample, "d_c1_r0": sample, "5_c4_r0": sample}
        ok, _, reasons = gate.evaluate_serve_results(results, ["0_c1_r0", "d_c1_r0", "5_c4_r0"], 1)
        self.assertFalse(ok)
        self.assertTrue(any("5_c4_r0" in r and "5_c1_r0" in r for r in reasons), reasons)

    def test_cli_probe_passes_exact_and_catches_dump_or_id_diff(self):
        ckpt = self.t / "ckpt"
        ckpt.mkdir()
        eng_ok = _make_fake_engine(self.t / "eng_ok")
        res = gate.run_cli_probe(
            eng_ok, ckpt, self.t / "cli_ok",
            ids_dir=self.ids_dir, tokens=4, full=True, num_layers=4, width=16,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["streams_checked"], 39)
        self.assertEqual(res["streams_exact"], 39)

        eng_flip = _make_fake_engine(self.t / "eng_flip", flip_batch_layer=2)
        res_flip = gate.run_cli_probe(
            eng_flip, ckpt, self.t / "cli_flip",
            ids_dir=self.ids_dir, tokens=4, full=False, num_layers=4, width=16,
        )
        self.assertFalse(res_flip["ok"])
        self.assertTrue(any("h_02" in m for m in res_flip["mismatches"]), res_flip)

        eng_id = _make_fake_engine(self.t / "eng_id", bad_batch_id=True)
        res_id = gate.run_cli_probe(
            eng_id, ckpt, self.t / "cli_id",
            ids_dir=self.ids_dir, tokens=4, full=False, num_layers=4, width=16,
        )
        self.assertFalse(res_id["ok"])
        self.assertTrue(any("ids mismatch" in m for m in res_id["mismatches"]), res_id)

    def test_serve_probe_passes_and_catches_spec_mismatch(self):
        ckpt = self.t / "ckpt"
        ckpt.mkdir()
        eng = _make_fake_engine(self.t / "eng_stub")
        srv_ok = _make_fake_server(self.t / "srv_ok.py")
        port = gate._pick_free_port()
        res = gate.run_serve_probe(
            eng, ckpt, self.t / "srv_ok",
            plan=("0:1", "0:4", "d:1", "d:4"),
            prompt_count=4, max_tokens=4, port=port,
            ready_timeout_s=15, request_timeout_s=15,
            server_cmd=[sys.executable, str(srv_ok), "--port", str(port)],
        )
        self.assertTrue(res["ok"], res)
        self.assertIn("SERVE d_c1_r0 vs 0_c1_r0: ids equal 4/4", res["summary"])

        srv_bad = _make_fake_server(self.t / "srv_bad.py", diverge_spec=True)
        port2 = gate._pick_free_port()
        res_bad = gate.run_serve_probe(
            eng, ckpt, self.t / "srv_bad",
            plan=("0:1", "d:1"),
            prompt_count=4, max_tokens=4, port=port2,
            ready_timeout_s=15, request_timeout_s=15,
            server_cmd=[sys.executable, str(srv_bad), "--port", str(port2)],
        )
        self.assertFalse(res_bad["ok"])
        self.assertTrue(any("d_c1_r0 vs 0_c1_r0" in r for r in res_bad["reasons"]), res_bad)


if __name__ == "__main__":
    unittest.main()
