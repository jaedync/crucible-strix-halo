"""Exercise the CLI and wire checks against disposable, fault-controlled servers."""
import argparse
import base64
import contextlib
import io
import json
import os
import signal
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    @property
    def rid(self):
        return self.headers.get("X-Client-Request-Id", "")

    def reply(self, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        s = self.server
        if self.path.startswith("/v1/crucible/trace?"):
            import time
            op = "verify_step" if s.spec else "step"
            entries = [dict(t_start=time.monotonic(), op=op, request_ids=list(range(s.width)))] * 2
            if s.fault == "serial" and s.spec and s.width > 1:
                entries = [dict(entries[0], op="step")] + [dict(entries[0], op="spec_step", request_ids=[i])
                                                           for i in range(s.width) for _ in range(2)]
            return self.reply(dict(data=entries))
        flags = dict(crucible_exact=os.environ["CRUCIBLE_EXACT"] == "1", thinking_loop_guard=s.args.thinking_loop_guard == "on")
        flags["crucible_nemo_trunk_enabled"] = "--trunk" in sys.argv
        flags["dflash_enabled"] = "--dflash" in sys.argv and s.fault != "no-draft"
        arch = {
            "qwen4-35b-a3b": "qwen4_moe", "qwen3.8-flash-next": "qwen4_exp",
            "nemochonk-nano-95b-a7b-preview": "nemochonk", "glm-5.3-flash": "glm5_next",
            "deepseek-v4.1-flash": "deepseek_v41", "inkling2-mini": "inkling2_loop",
            "muse-glimmer-1.5-30b": "muse_glimmer", "Hy4.1-flash": "hy4flash",
        }[s.args.model_id]
        if s.fault == "wrong-pack":
            arch = "unexpected"
        routes = {
            "/v1/identity": dict(version="test", commit="mock", weights=dict(manifest_sha256="same"),
                                 model=dict(id=s.args.model_id, arch=arch, constraint_ready=s.fault != "no-grammar"),
                                 effective_runtime_flags=flags),
            "/health": dict(status="ok", sessions=s.args.streams, context=s.args.ctx,
                            active=len(s.active), queued=0),
            "/v1/models": {"data": [dict(id=s.args.model_id, capabilities=dict(vision=s.vision))]},
            "/v1/crucible/version": dict(version="test", commit="mock"),
            "/v1/crucible/kv-pool": dict(supported=True, spill=dict(enabled=True, pages_reloaded_total=s.reloads, daily_budget_bytes=0)),
            "/v1/requests": {"data": list(s.active.values())},
        }
        self.reply(routes[self.path])

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        s = self.server
        if s.fault == "no-reference" and len(req.get("prompt", [])) == 256 and not self.rid.startswith("wave"):
            return self.reply(dict(error="reference unavailable"), 500)
        if self.path.endswith("/cancel"):
            rid = int(self.path.split("/")[-2])
            if s.fault != "leak":
                del s.active[rid]
            s.release.set()
            return self.reply(dict(id=rid, status="cancelled"))
        if self.path == "/tokenize":
            if "messages" in req:
                parts = req["messages"][0]["content"]
                return self.reply(dict(tokens=([1, 2] if len(parts) > 1 else [1, 3]) + [4] * 126))
            return self.reply(dict(tokens=list(range(10, 10 + len(req["content"])))))
        if self.path == "/v1/completions":
            return self.complete(req)
        if self.path == "/v1/chat/completions" and (req.get("return_token_ids") or "stream" not in req):
            return self.chat(req)
        self.protocol(req)

    def event(self, obj):
        raw = obj if isinstance(obj, str) else json.dumps(obj)
        self.wfile.write(f"data: {raw}\n\n".encode())

    def begin(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

    def protocol(self, req):
        path = self.path.split("/")[-1]
        usage = dict(input_tokens=6, output_tokens=2)
        if self.server.fault == "usage" and path == "responses":
            usage["output_tokens"] = 0
        item = dict(type="message", content=[dict(type="output_text", text="ok")])
        message = dict(role="assistant", content="ok")
        if self.server.fault == "no-grammar" and req.get("response_format"):
            return self.reply({"error": {"code": "constraint_unsupported"}}, 400)
        if req.get("response_format") or "Return this JSON" in str(req):
            message["content"] = "bad" if self.server.fault == "json" else '{"ok":true}'
        if req.get("tools"):
            name = req["tools"][0]["function"]["name"]
            args = "bad" if self.server.fault == "tool" else '{"value":7}'
            message["tool_calls"] = [dict(function=dict(name=name, arguments=args))]
        if path == "responses":
            out = dict(usage=usage, output=[item], status="completed")
            events = [dict(type="response.completed", response=out)]
        elif path == "messages":
            out = dict(content=[dict(type="text", text="ok")], usage=usage)
            events = [dict(type="message_start", message=dict(usage=dict(input_tokens=6))),
                      dict(type="content_block_delta", delta=dict(type="text_delta", text="ok")),
                      dict(type="message_delta", usage=dict(output_tokens=2)), dict(type="message_stop")]
        else:
            usage = dict(prompt_tokens=6, completion_tokens=2)
            out = dict(usage=usage, choices=[dict(message=message)])
            finish = None if self.server.fault == "unfinished" else "stop"
            events = [dict(choices=[dict(delta=message, finish_reason=finish)]), dict(usage=usage), "[DONE]"]
        print("crucible_turn " + json.dumps(dict(client_request_id=self.rid,
                                               tool_tokens=None if self.server.fault == "null-tool" else int(self.server.fault == "accounting"))), flush=True)
        if not req["stream"]:
            return self.reply(out)
        self.begin()
        for event in events:
            self.event(event)

    def chat(self, req):
        s = self.server
        parts = req["messages"][0]["content"]
        images = [base64.b64decode(p["image_url"]["url"].split(",")[1])
                  for p in parts if p["type"] == "image_url"] if isinstance(parts, list) else []
        if any(b"IEND" not in data for data in images):
            return self.reply({"error": {"message": "bad image"}}, 500 if s.fault == "png" else 400)
        if len(images) > s.args.vision_max_images:
            return self.reply({"error": {"message": "too many"}}, 500 if s.fault == "count" else 400)
        token = 5
        if images and s.fault != "collision":
            import zlib
            token = zlib.crc32(images[0]) % 100000
        followup = len(req["messages"]) > 1 and req.get("cache_control") == "auto"
        cached = 64 if followup and s.fault != "followup" else 0
        if s.fault == "chat-hit" and req.get("cache_control") == "bypass":
            cached = 64
        self.stream(req, 128, cached, token)

    def complete(self, req):
        s, name, ids = self.server, self.rid, req["prompt"]
        if name.startswith(("cancel-", "disconnect", "fair-long")):
            return self.held(req)
        key = tuple(ids)
        tenant = "a"
        if s.bridge:
            s.opens += 1
            tenant = "b" if s.opens == 3 else "a"
            with (s.bridge / "tenants").open("a") as log:
                print(tenant, file=log)
        if s.fault == "tenant":
            tenant = "a"
        cached = 0
        if req["cache_control"] == "bypass" and s.fault == "publish":
            s.prefixes.add((tenant, key))
        if req["cache_control"] == "auto":
            cached = max((len(p) for t, p in s.prefixes if t == tenant and key[:len(p)] == p), default=0)
            if cached and s.restored:
                s.reloads += 1
            s.prefixes.add((tenant, key[:-1]))
            s.prefixes.add((tenant, key))
        if s.fault == "miss" or (s.fault == "restart" and s.restored):
            cached = 0
        if s.fault == "late-miss" and len(ids) >= 640:
            cached = 0
        if s.fault == "reuse" and s.args.streams > 1:
            cached = min(cached, 64)
        wrong = (s.fault == "diverge" and cached) or name.startswith(f"wave-{s.fault}-")
        self.stream(req, len(ids), min(len(ids)-1, cached), 20 + int(bool(wrong)))
        if name.startswith("fair-short"):
            # Wait for the ID consumer to close before releasing the long request.
            self.connection.settimeout(5)
            with contextlib.suppress(ConnectionResetError):
                self.connection.recv(1)
            s.release.set()

    def held(self, req):
        s = self.server
        s.release.clear()
        decoding = self.rid.startswith(("cancel-decode", "disconnect"))
        s.active[7] = dict(client_request_id=self.rid, id=7, state="decoding" if decoding else "prefilling",
                           completion_tokens=4 if decoding else 0, prefill_done=2, prompt_tokens=len(req["prompt"]))
        if self.rid.startswith("disconnect"):
            self.connection.settimeout(3)
            with contextlib.suppress(ConnectionResetError):
                self.connection.recv(1)
            del s.active[7]
            return
        s.release.wait(3)
        if s.fault != "leak":
            s.active.pop(7, None)
        if self.rid.startswith("fair-long"):
            self.stream(req, len(req["prompt"]), 0, 20)
            return
        if not decoding:
            self.reply({"error": {"code": "request_cancelled"}}, 499)
            return
        self.begin()
        if s.fault == "stop-cancel":
            self.event({"choices": [{"text": "cancel", "finish_reason": "stop"}]})
        else:
            self.event({"error": {"code": "request_cancelled"}})
        if s.fault != "cancel-truncated":
            self.event("[DONE]")

    def stream(self, req, n, cached, token):
        s, count, spec = self.server, req["max_tokens"], req.get("spec", 0)
        rate = 100
        if s.fault == "reasoning":
            req["enable_thinking"] = False
        if s.fault == "guard" and s.args.thinking_loop_guard == "on" and os.environ["CRUCIBLE_EXACT"] == "0":
            rate = 90
        if s.fault == "solo" and s.args.streams > 1:
            rate = 75
        if s.fault == "cap" and s.args.streams > 1:
            spec = min(spec, 1)
        timing = dict(prompt_per_second=700 if n == 2047 and s.fault == "cliff" else 1000,
                      prompt_n=n-cached, cache_n=cached, predicted_per_second=rate,
                      predicted_ms=count * 1000 / rate, predicted_n=count)
        if spec:
            timing.update(draft_n=spec * 2, draft_n_accepted=2, draft_rounds=2)
        usage = dict(prompt_tokens=n, completion_tokens=count, prompt_tokens_details=dict(cached_tokens=cached),
                     completion_tokens_details=dict(reasoning_tokens=count if req.get("enable_thinking") else 0))
        self.begin()
        wave = self.rid.startswith("wave-")
        width = int(self.rid.split("-")[1]) if wave else 1
        for i in range(count):
            self.event(dict(test_width=width, choices=[dict(token_id=token, delta=dict(content=str(token)),
                                          finish_reason="length" if i+1 == count else None)]))
            if not i and wave:
                s.width, s.spec = width, spec
                s.gates.setdefault(width, threading.Barrier(width)).wait(5)
        self.event(dict(usage=usage, timings=timing, choices=[]))
        self.event("[DONE]")


def serve():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for option in ("port", "streams", "ctx", "vision-max-images"):
        parser.add_argument("--" + option, type=int, default=8)
    for option in ("model-id", "thinking-loop-guard", "engine", "state-dir"):
        parser.add_argument("--" + option)
    a, _ = parser.parse_known_args()
    if a.model_id.startswith("nemo") and (("--trunk" in sys.argv) == (os.environ["CRUCIBLE_EXACT"] == "1")):
        raise ValueError("Wrong trunk mode")
    folder = Path(a.state_dir) if a.state_dir else None
    with ThreadingHTTPServer(("127.0.0.1", a.port), Handler) as s:
        s.args, s.fault = a, os.environ.get("QUAL_FAULT")
        if s.fault == "override" and any(k in os.environ for k in ("CRUCIBLE_MOE_TOP_K", "CRUCIBLE_MTP_SIDECAR")):
            raise ValueError("Unexpected model override")
        s.vision = "--no-vision" not in sys.argv and s.fault != "novision"
        s.gates, s.active, s.release, s.reloads, s.opens = {}, {}, threading.Event(), 0, 0
        s.bridge = Path(a.engine).parent if a.engine and not a.engine.endswith(".so") else None
        s.restored = folder and (folder / "page").exists()
        saved = json.loads((folder / "page").read_text()) if s.restored else []
        s.prefixes = {(t, tuple(p)) for t, p in saved}
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=s.shutdown).start())
        s.serve_forever(poll_interval=0.01)
        if folder:
            (folder / "page").write_text(json.dumps(list(s.prefixes)))


class FamilyQualification(unittest.TestCase):
    def setUp(self):
        from tools import family_qualification
        self.suite = family_qualification
        self.synchronize_readers()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        binary = self.root / "crucible"
        binary.write_text(f"#!{sys.executable}\n" + Path(__file__).read_text())
        binary.chmod(0o700)
        for name in self.suite.MODELS:
            (self.root / f"libcrucible_{name}.so").touch()

    def synchronize_readers(self):
        # A loopback mock can finish in one scheduling quantum. Release all readers after ID zero.
        from tools.qualification import wire
        original, gates = wire.packets, {}

        def synchronize(*args):
            stream = original(*args)
            first = next(stream)
            yield first
            width = json.loads(first[5:])["test_width"]
            if width > 1:
                gates.setdefault(width, threading.Barrier(width)).wait(5)
            yield from stream

        self.enterContext(patch.object(wire, "packets", synchronize))

    def exercise(self, battery="all", fault="none", *extra, mode="quick"):
        out = Path(tempfile.mkdtemp(dir=self.root)) / "out"
        args = ["--family", "qwen4", "--checkpoint", str(self.root), "--bin-dir", str(self.root),
                "--out-dir", str(out), "--batteries", battery, "--mode", mode, "--runs", "1",
                "--settle-timeout", "0.4", "--decode-tokens", "16", *map(str, extra)]
        with patch.dict(os.environ, QUAL_FAULT=fault), contextlib.redirect_stdout(io.StringIO()):
            code = self.suite.main(args)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(code, int(report["verdict"] == "FAIL"), report)
        self.assertIn(report["verdict"], (out / "report.md").read_text())
        return report["families"]["qwen4"]

    def quick_run(self, batteries, family="qwen4"):
        args = self.suite.options(["--mode", "quick", "--family", family, "--batteries", batteries])
        row = self.suite.template(args, family, {})
        return self.suite.Run(args, family, {"checkpoint": self.root}, self.root, row, lambda: None)

    def test_peer_failure_aborts_the_barrier(self):
        ready = threading.Event()
        run = Mock()

        def lane(*args, rid, barrier):
            if rid.endswith("-1"):
                ready.wait(2)
                raise ConnectionRefusedError("lane 1")
            ready.set()
            barrier.wait(timeout=1)

        run.client.complete.side_effect = lane
        with self.assertRaisesRegex(ConnectionRefusedError, "lane 1"):
            self.suite.perf.wave(run, 2, 0, 0)

    def test_interrupted_probes_do_not_wait_for_worker_shutdown(self):
        from concurrent.futures import ThreadPoolExecutor
        from tools.qualification import checks, perf
        original = ThreadPoolExecutor.shutdown
        for probe in ("wave", "fairness"):
            run, release, shutdowns = Mock(), threading.Event(), []

            def finish(pool, wait=True, **kwargs):
                shutdowns.append((wait, kwargs.get("cancel_futures")))
                release.set()
                original(pool, wait=wait, **kwargs)

            def lane(*args, rid="", **kwargs):
                if rid.endswith("-0"):
                    raise KeyboardInterrupt
                if rid:
                    release.wait(5)

            run.client.prompt.return_value = [10] * 128
            run.client.complete.side_effect = lane
            with self.subTest(probe=probe), patch.object(ThreadPoolExecutor, "shutdown", finish), \
                    patch.object(checks, "progress", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    if probe == "wave":
                        perf.wave(run, 2, 0, 0)
                    else:
                        checks.fairness(run)
                self.assertEqual(shutdowns, [(False, True)])

    def test_interrupt_does_not_strand_a_future_lock(self):
        from concurrent.futures import Future, ThreadPoolExecutor
        # CPython acquires the conditions in id order. Interrupt the second acquisition.
        jobs = sorted((Future(), Future()), key=id)
        jobs[0].set_exception(KeyboardInterrupt())
        jobs[1].set_exception(ValueError("later failure"))
        with patch.object(ThreadPoolExecutor, "submit", side_effect=jobs), \
                patch.object(jobs[1]._condition, "acquire", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.suite.perf.wave(Mock(), 2, 0, 0)
        self.assertFalse(jobs[0]._condition._is_owned())

    def test_no_drafter_exact_wave_runs_once_per_width(self):
        from tools.qualification import perf
        run = Mock(family="muse_glimmer", row={"samples": {}})
        run.spec = 0
        run.selected.return_value = ["concurrency_exact"]
        run.test.return_value = contextlib.nullcontext()
        with patch.object(perf, "wave", return_value=[]) as wave, patch.object(perf, "packed", return_value={}):
            perf.exact_matrix(run)
        self.assertEqual([c.args[1:3] for c in wave.call_args_list], [(1, 0), (4, 0), (8, 0)])

    def test_all_vision_excludes_text_only_rows_from_the_gate(self):
        manifest = self.root / "models.json"
        manifest.write_text(json.dumps(dict.fromkeys(self.suite.MODELS, str(self.root))))
        for strict in (False, True):
            out = self.root / str(strict)
            args = ["--mode", "quick", "--family", "all", "--batteries", "vision_fuzz", "--manifest", str(manifest),
                    "--bin-dir", str(self.root), "--out-dir", str(out)]
            code = self.suite.main(args + (["--require-vision"] if strict else []))
            rows = json.loads((out / "report.json").read_text())["families"]
            self.assertEqual(sum(r["verdict"] == "PASS" for r in rows.values()), 6, rows)
            self.assertEqual(code, int(strict))
            for name in ("muse_glimmer", "inkling2"):
                self.assertEqual(rows[name]["verdict"], "FAIL" if strict else "N/A")
                self.assertEqual(rows[name]["batteries"]["vision_fuzz"]["checks"], [])

    def test_unavailable_baseline_parent_fails_before_start(self):
        link = self.root / "link"
        link.symlink_to(self.root / "absent")
        for path in (link, self.root / "missing/../base", self.root / "missing/a.json"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "baseline"):
                self.suite.options(["--mode", "perf", "--record-baseline", str(path)])
        self.suite.options(["--mode", "quick", "--record-baseline", str(self.root / "new/base.json"),
                            "--out-dir", str(self.root / "new")])

    def test_plugin_stop_preserves_an_interrupt(self):
        from tools.qualification import tenant
        plugin = Mock()
        plugin.stop.return_value = 1
        with self.assertRaises(KeyboardInterrupt) as raised:
            try:
                raise KeyboardInterrupt
            finally:
                tenant.stop(plugin, None, tenant.Status())
        self.assertIn("stop", raised.exception.__notes__[0])
        with self.assertRaisesRegex(RuntimeError, "stop"):
            tenant.stop(plugin, None, tenant.Status())

    def test_abort_unblocks_a_connected_worker(self):
        from tools.qualification.wire import RequestBarrier
        import socket
        left, right = socket.socketpair()
        with left, right:
            gate = RequestBarrier(1)
            with gate.track(left):
                gate.abort()
                right.settimeout(1)
                self.assertEqual(right.recv(1), b"")

    def test_plan(self):
        with patch("subprocess.Popen", side_effect=AssertionError("offline only")):
            with contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(self.suite.main(["--family", "all", "--mode", "plan"]), 0)
        plan = json.loads(stream.getvalue())
        self.assertEqual(len(plan["families"]), 8)
        self.assertEqual(len(plan["families"]["hy4flash"]["batteries"]), 8)

    def test_healthy(self):
        build = self.root / "build"
        (build / "bin").mkdir(parents=True)
        for name in self.suite.MODELS:
            (build / f"libcrucible_{name}.so").touch()
        with patch("tools.kernel_regs.main", return_value=0) as spills:
            row = self.exercise("all", "none", "--build-dir", build)
        self.assertEqual(row["verdict"], "PASS", row["batteries"])
        self.assertEqual([r["verdict"] for r in row["batteries"].values()], ["PASS"] * 8)
        self.assertEqual(len(spills.call_args.args[0]), 10)
        self.assertIn("synthetic", [s["phase"] for s in row["servers"]])
        self.assertIn("cold.2047.prefill_tok_s", row["metrics"])
        phases = {r["phase"]: r for r in row["servers"]}
        for flag in ("streams", "vision", "context", "exact"):
            self.assertEqual(phases["seed"][flag], phases["solo"][flag])
        self.assertIn("decode.c8.spec.itl_p99_ms", row["metrics"])
        self.assertIn("vision.8.ttft_p50_ms", row["metrics"])

    def test_mutants(self):
        mutants = {
            "cache_restart": {"miss": "warm", "diverge": "token", "restart": "restart", "tenant": "tenant B"},
            "concurrency_exact": {"4": "C=4", "8": "C=8", "cap": "depth", "solo": "throughput", "reuse": "reuse"},
            "length_cliffs": {"cliff": "2047"},
            "vision_fuzz": {"collision": "collision", "png": "500", "count": "500", "followup": "follow"},
            "warm_cancel_soak": {"leak": "leak"},
            "guards_protocol": {"guard": "overhead", "usage": "usage", "json": "JSON", "tool": "tool", "accounting": "tool", "null-tool": "tool"},
        }
        for battery, cases in mutants.items():
            for fault, symptom in cases.items():
                with self.subTest(battery=battery, fault=fault):
                    row = self.exercise(battery, fault)
                    result = row["batteries"][battery]
                    self.assertEqual(result["verdict"], "FAIL", row)
                    self.assertIn(symptom, " ".join(result["errors"]))

    def test_synthetic_programs(self):
        from tools.qualification.synthetic import command
        for family, name in [("deepseekv41", "test_deepseekv41_e2e_synthetic"),
                             ("hy4flash", "test_hy4flash_e2e_gpu"), ("muse_glimmer", "test_muse_glimmer_gpu_parity"),
                             ("inkling2", "inkling2_plugin_abi_test"), ("glm5next", "test_glm5next_e2e_synthetic"),
                             ("nemochonk", "nemochonk_plugin_test")]:
            plugin = self.root / f"libcrucible_{family}.so"
            (self.root / name).touch()
            argv = command(self.root, family, plugin, self.root)
            self.assertEqual(argv[:2], [self.root / name, plugin])
            if family == "hy4flash":
                self.assertTrue(argv[2].is_file())
                self.assertEqual(argv[3], self.root)
            if family == "inkling2":
                self.assertEqual(argv[2], "--gpu")

    def test_cancel_terminator_and_error_code(self):
        for fault in ("cancel-truncated", "stop-cancel"):
            with self.subTest(fault=fault):
                row = self.exercise("warm_cancel_soak", fault)
                self.assertEqual(row["verdict"], "FAIL")
                self.assertIn("cancel-decode", str(row["batteries"]["warm_cancel_soak"]["errors"]))

    def test_cancel_keepalive_deadline(self):
        from tools.qualification.checks import cancelled
        reply = io.BytesIO(b": keepalive\n" * 40)
        reply.status = 200
        with patch("time.monotonic", side_effect=[i * 0.5 for i in range(40)]):
            with self.assertRaises(TimeoutError):
                cancelled(reply, 1)

    def test_ignore_unmanaged_overrides(self):
        with patch.dict(os.environ, CRUCIBLE_MOE_TOP_K="2", CRUCIBLE_MTP_SIDECAR="other"):
            row = self.exercise("length_cliffs", "override")
        self.assertEqual(row["verdict"], "PASS", row["batteries"])

    def test_preemption_during_startup_is_terminal_even_if_stop_fails(self):
        run = self.quick_run("guards_protocol")
        with patch("subprocess.Popen") as spawn, patch.object(run, "ready", side_effect=KeyboardInterrupt):
            spawn.return_value.poll.return_value = None
            spawn.return_value.wait.return_value = -signal.SIGTERM
            with self.assertRaises(KeyboardInterrupt):
                self.suite.exercise(run)
        self.assertEqual(spawn.call_count, 1)
        self.assertEqual(run.row["active_check"], "native server")

    def test_stream_keepalives_do_not_extend_the_deadline(self):
        from tools.qualification.wire import bounded
        with patch("tools.qualification.wire.time.monotonic", side_effect=[0.1, 1.1]):
            lines = bounded(iter([b": keepalive", b": keepalive"]), 1)
            self.assertEqual(next(lines), b": keepalive")
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                next(lines)

    def test_interrupted_phase_stays_in_the_report(self):
        run = self.quick_run("vision_fuzz")
        saves = []
        run.save = lambda: saves.append(run.row.get("active_check"))
        with self.assertRaises(KeyboardInterrupt):
            with run.test("native server", "vision_fuzz"), run.test("large image", "vision_fuzz"):
                raise KeyboardInterrupt
        self.assertEqual(saves[-1], "large image")

    def test_serialized_short_reply(self):
        from tools.qualification.checks import check_fairness
        late = dict(events=[2.1], ttft_ms=1000, cached_tokens=64)
        with self.assertRaisesRegex(ValueError, "serialized"):
            check_fairness(late, dict(events=[2.0]), 3000)
        check_fairness(late, dict(events=[2.2]), 3000)

    def test_no_effective_battery(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.suite.main(["--mode", "quick", "--family", "inkling2", "--checkpoint", str(self.root),
                                    "--bin-dir", str(self.root), "--batteries", "synthetic_plugins,vision_fuzz",
                                    "--out-dir", str(self.root / "none")])
        self.assertNotEqual(code, 0)

    def test_bypass_does_not_publish(self):
        row = self.exercise("cache_restart", "publish")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("published", str(row["batteries"]))

    def test_finish_required(self):
        row = self.exercise("guards_protocol", "unfinished")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("finish", str(row["batteries"]))

    def test_sidecar_identity(self):
        from tools.qualification.runtime import sidecars
        for name in ("drafter", "trunk"):
            path = self.root / (name + ".safetensors")
            path.write_bytes(b"first")
            first = sidecars({name: self.root})
            path.write_bytes(b"other")
            self.assertNotEqual(first, sidecars({name: self.root}))
        row = self.exercise("length_cliffs", "no-draft", "--drafter", self.root)
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("drafter", str(row["batteries"]))

    def test_muse_serial_verification_label(self):
        (self.root / "model.safetensors").write_bytes(b"assistant")
        args = self.suite.options(["--mode", "full", "--family", "muse_glimmer", "--batteries", "detailed_perf",
                                   "--runs", "1", "--decode-tokens", "16",
                                   "--bin-dir", str(self.root), "--checkpoint", str(self.root), "--drafter", str(self.root)])
        entry = self.suite.packs(args)["muse_glimmer"]
        row = self.suite.template(args, "muse_glimmer", entry)
        run = self.suite.Run(args, "muse_glimmer", entry, self.root, row, lambda: None)
        self.suite.exercise(run)
        self.assertEqual(row["batteries"]["detailed_perf"]["verdict"], "PASS", row["batteries"])
        self.assertEqual(row["metrics"]["decode.c8.spec.packed_width"], 1)
        self.assertEqual(row["metrics"]["decode.c8.spec.scheduler_width"], 8)
        self.assertNotIn("full_width_proposals_min", str(row["samples"]["decode.c8.spec"]["proofs"]))

    def test_early_cliff_survives_a_later_interrupt(self):
        from tools.qualification import perf
        run = self.quick_run("length_cliffs")
        run.client = Mock()

        def sample(session, n, warm):
            if n == 2049:
                raise KeyboardInterrupt
            session.metrics[f"cold.{n}.prefill_tok_s"] = 77.89 if n == 2047 else 93.41

        with patch.object(perf, "prefill", sample), self.assertRaises(KeyboardInterrupt):
            perf.cliffs(run)
        self.assertEqual(run.results["length_cliffs"]["verdict"], "FAIL")

    def test_late_misses_and_chat_cache_contamination(self):
        for battery, fault, error in [("warm_cancel_soak", "late-miss", "warm"), ("vision_fuzz", "chat-hit", "bypass")]:
            with self.subTest(fault=fault):
                row = self.exercise(battery, fault)
                self.assertEqual(row["verdict"], "FAIL")
                self.assertIn(error, str(row["batteries"][battery]["errors"]))

    def test_serial_proposals_do_not_prove_packed_verification(self):
        row = self.exercise("concurrency_exact", "serial")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("full-width", str(row["batteries"]))
        self.assertIn("decode.c8.spec.decode_tok_s", row["metrics"])
        self.assertTrue(row["samples"]["decode.c8.spec"]["ids_match"])
        self.assertNotIn("decode.c8.spec.packed_width", row["metrics"])

    def test_synthetic_only_requires_a_build(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = self.suite.main(["--mode", "full", "--family", "all", "--batteries", "synthetic_plugins",
                                    "--out-dir", str(self.root / "empty")])
        self.assertEqual(code, 2)

    def test_json_without_a_grammar(self):
        row = self.exercise("guards_protocol", "no-grammar")
        self.assertEqual(row["verdict"], "PASS", row["batteries"])
        self.assertIn("constraint_unsupported", str(row["batteries"]))

    def test_slow_exact_prefill_profiles(self):
        for name in ("muse_glimmer", "hy4flash"):
            with self.subTest(family=name):
                root = self.root / name
                root.mkdir()
                args = self.suite.options(["--mode", "quick", "--family", name, "--checkpoint", str(self.root),
                                           "--bin-dir", str(self.root), "--batteries", "concurrency_exact,length_cliffs"])
                entry = self.suite.packs(args)[name]
                if name == "muse_glimmer":
                    (root / "assistant.safetensors").write_bytes(b"draft")
                    entry["drafter"] = root
                row = self.suite.template(args, name, entry)
                run = self.suite.Run(args, name, entry, root, row, lambda: None)
                self.suite.exercise(run)
                phases = {r["phase"]: r for r in row["servers"]}
                self.assertFalse(phases["native"]["exact"])
                self.assertTrue(phases["exact"]["exact"])
                self.assertEqual(row["metrics"]["decode.c8.spec.packed_width"], 8)
                proof = row["samples"][f"exact.c8.spec{run.spec}"]["proof"]
                if name == "muse_glimmer":
                    self.assertEqual(proof, {"serial_slots": 8})

    def test_deepseek_keeps_exact_matrix_separate_from_shipping_prefill(self):
        args = self.suite.options(["--mode", "quick", "--family", "deepseekv41", "--checkpoint", str(self.root),
                                   "--bin-dir", str(self.root), "--batteries", "concurrency_exact,length_cliffs"])
        entry = self.suite.packs(args)["deepseekv41"]
        row = self.suite.template(args, "deepseekv41", entry)
        run = self.suite.Run(args, "deepseekv41", entry, self.root, row, lambda: None)
        self.suite.exercise(run)
        phases = {r["phase"]: r for r in row["servers"]}
        self.assertFalse(phases["native"]["exact"])
        self.assertTrue(phases["exact"]["exact"])
        self.assertTrue(row["samples"]["exact.c8.spec7"]["ids_match"])

    def test_trunk_does_not_disable_exact_comparisons(self):
        args = self.suite.options(["--mode", "quick", "--family", "nemochonk", "--checkpoint", str(self.root),
                                   "--trunk", str(self.root), "--batteries", "concurrency_exact,detailed_perf",
                                   "--bin-dir", str(self.root), "--runs", "1", "--decode-tokens", "16"])
        (self.root / "trunk.safetensors").write_bytes(b"trunk")
        entry = self.suite.packs(args)["nemochonk"]
        row = self.suite.template(args, "nemochonk", entry)
        run = self.suite.Run(args, "nemochonk", entry, self.root, row, lambda: None)
        with patch.dict(os.environ, QUAL_FAULT="4"):
            self.suite.exercise(run)
        self.assertIn("C=4", str(row["batteries"]["concurrency_exact"]["errors"]))
        self.assertFalse(row["samples"]["exact.c4.spec5"]["ids_match"])
        phases = {r["phase"]: r for r in row["servers"]}
        self.assertTrue(phases["exact"]["exact"])
        self.assertFalse(phases["native"]["exact"])

    def test_server_identity(self):
        wrong = self.exercise("length_cliffs", "wrong-pack")
        self.assertEqual(wrong["verdict"], "FAIL")
        self.assertIn("architecture", str(wrong["batteries"]))

    def test_fallback_keeps_text_evidence(self):
        row = self.exercise("vision_fuzz,length_cliffs", "novision")
        self.assertEqual(row["batteries"]["vision_fuzz"]["verdict"], "FAIL")
        self.assertEqual(row["batteries"]["length_cliffs"]["verdict"], "PASS")

    def test_guard_requires_thinking(self):
        row = self.exercise("guards_protocol", "reasoning")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("thinking", str(row["batteries"]))

    def test_text_only_has_no_phantom_vision_check(self):
        run = self.quick_run("vision_fuzz,length_cliffs", "inkling2")
        with patch.object(run, "server", return_value=contextlib.nullcontext()), patch.object(self.suite, "native"):
            self.suite.exercise(run)
        self.assertEqual(run.results["vision_fuzz"]["checks"], [])

    def test_manifest_and_full_mode(self):
        manifest = self.root / "models.json"
        manifest.write_text(json.dumps({k: {"checkpoint": str(self.root)} for k in self.suite.MODELS}))
        args = self.suite.options(["--mode", "perf", "--manifest", str(manifest), "--bin-dir", str(self.root),
                                   "--batteries", "all"])
        self.assertEqual(len(self.suite.packs(args)), 8)
        self.assertEqual(len(args.batteries), 8)
        row = self.exercise("cache_restart,warm_cancel_soak", mode="full")
        self.assertEqual(row["verdict"], "PASS", row["batteries"])
        self.assertEqual(row["metrics"]["soak.turns"], 64)
        self.assertEqual(row["config"]["deep_tokens"], 65536)

    def test_baseline(self):
        path = self.root / "base.json"
        row = self.exercise("detailed_perf", "none", "--record-baseline", path, mode="perf")
        self.assertEqual(row["verdict"], "PASS", row["batteries"])
        baseline = json.loads(path.read_text())
        key = "cold.2048.prefill_tok_s"
        baseline["families"]["qwen4"]["metrics"][key] /= 0.95
        path.write_text(json.dumps(baseline))
        row = self.exercise("detailed_perf", "none", "--baseline", path, mode="perf")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn(key, " ".join(row["batteries"]["detailed_perf"]["errors"]))

    def test_progress_for_a_single_prefill_dispatch(self):
        from tools.qualification.checks import progress
        client = Mock(timeout=1)
        event = dict(client_request_id="long", state="prefilling", prefill_done=0,
                     completion_tokens=0, prompt_tokens=12288)
        client.json.side_effect = [{"data": [dict(event, age_ms=age)]} for age in (2, 150)]
        row = progress(client, "long", "prefilling", 1)
        self.assertEqual(row["age_ms"], 150)

    def test_failed_reference_has_a_report(self):
        row = self.exercise("concurrency_exact", "no-reference")
        self.assertEqual(row["verdict"], "FAIL")
        self.assertIn("reference unavailable", str(row["batteries"]))

    def test_baseline_contract(self):
        from types import SimpleNamespace
        from tools.qualification.report import compare
        from tools.qualification.runtime import Run
        for metric, values in [("cold.2048.prefill_tok_s", [97, 96.99]), ("decode.c1.plain.itl_p95_ms", [103, 103.01])]:
            args = self.suite.options(["--mode", "perf", "--family", "qwen4", "--batteries", "detailed_perf"])
            row = self.suite.template(args, "qwen4", {})
            row["servers"] = [dict(phase="native", manifest="one")]
            row["metrics"][metric] = 100
            row["batteries"]["detailed_perf"]["verdict"] = "PASS"
            row["verdict"] = "PASS"
            ref = json.loads(json.dumps(dict(schema=1, verdict="PASS", families=dict(qwen4=row))))
            run = SimpleNamespace(family="qwen4", row=row, metrics=row["metrics"], args=args)
            run.results = row["batteries"]
            run.fail = lambda *a: Run.fail(run, *a)
            for value in values:
                run.metrics[metric] = value
                compare(run, ref)
                self.assertEqual(run.results["detailed_perf"]["verdict"], "PASS" if value == values[0] else "FAIL")
            for bad in (dict(verdict="PENDING"), dict(verdict="FAIL"), dict(model="other")):
                broken = dict(ref, families=dict(qwen4={**ref["families"]["qwen4"], **bad}))
                with self.assertRaisesRegex(ValueError, "baseline"):
                    compare(run, broken)
            row["servers"][0]["manifest"] = "two"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                compare(run, ref)

    def test_nano_uses_direct_tenant_commands(self):
        from tools.qualification.tenant import nano
        for leak in (False, True):
            opened = []

            def command(op, request_id, **opts):
                if op == "open":
                    r = opts["request"]
                    opened.append((len(r["ids"]), r["tenant"]))
                    return [dict(event="opened")]
                self.assertEqual(op, "prefill")
                cached = 512 if request_id == 2 or (leak and request_id == 3) else 0
                return [dict(event="token", id=1), dict(event="done", cached_tokens=cached)]

            if leak:
                with self.assertRaisesRegex(ValueError, "tenant B"):
                    nano(command)
            else:
                self.assertEqual(nano(command), {"cache.tenant_a": 512, "cache.tenant_b": 0})
            self.assertEqual(opened, [(512, "a"*64), (528, "a"*64), (528, "b"*64)])

    def test_sanitized(self):
        raw = "/home/" + "operator/demo 10." + "20.30.40 Bearer " + "examplevalue"
        result = self.suite.sanitize_text(raw)
        for secret in ("operator", "20.30.40", "examplevalue"):
            self.assertNotIn(secret, result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve()
    else:
        unittest.main()
