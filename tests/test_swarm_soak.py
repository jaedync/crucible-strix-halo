"""CPU unit and fake-server integration tests for tools/swarm_soak.py."""
from datetime import datetime, timezone
import http.server
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import swarm_soak as soak


class _FakeSwarmHandler(http.server.BaseHTTPRequestHandler):
    """Deterministic OpenAI-compatible HTTP server simulating Crucible slots, SSE, vision, tools, and faults."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        state = self.server.state
        if self.path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [{"id": "fake-qwen4"}]})
            return
        if self.path == "/health":
            with state["lock"]:
                busy = state["busy"]
            self._send_json(200, {"status": "ok", "busy_sessions": busy, "sessions": 5})
            return
        self._send_json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        state = self.server.state
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            raw = self.rfile.read(length)
        except OSError:
            return
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": {"message": "invalid json", "type": "invalid_request_error"}})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": {"message": "body must be object"}})
            return
        max_tokens = body.get("max_tokens", 16)
        if not isinstance(max_tokens, int) or max_tokens < 1:
            self._send_json(400, {"error": {"message": "max_tokens must be positive"}})
            return
        # Simulate SchemaLimitError for oversized tool schemas (> 200 properties in test).
        for tool in body.get("tools") or ():
            props = ((tool.get("function") or {}).get("parameters") or {}).get("properties") or {}
            if len(props) > 200:
                self._send_json(400, {"error": {"message": "SchemaLimitError: too many schema nodes"}})
                return
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema")
            if not isinstance(schema, dict) or schema.get("pattern") == "[invalid":
                self._send_json(400, {"error": {"message": "invalid json_schema"}})
                return

        messages = body.get("messages") or []
        prompt_text = json.dumps(messages, sort_keys=True)
        prompt_tokens = max(16, len(prompt_text) // 4)
        cache_bypass = body.get("cache_control") == "bypass"
        cached_tokens = 0
        with state["lock"]:
            state["busy"] += 1
            state["requests"] += 1
            if not cache_bypass and len(messages) > 2:
                prev_len = state["prefix_cache"].get(messages[0].get("content", "")[:64], 0)
                if prev_len > 0:
                    cached_tokens = min(prev_len, prompt_tokens - 4)
            if not cache_bypass and messages:
                key = str(messages[0].get("content", ""))[:64]
                state["prefix_cache"][key] = max(state["prefix_cache"].get(key, 0), prompt_tokens)
            drift_after = state.get("canary_drift_after")
            is_canary = any("CANARY_PROBE" in str(m.get("content", "")) for m in messages)
            if is_canary:
                state["canary_calls"] += 1
            canary_call_num = state["canary_calls"]

        try:
            is_stream = bool(body.get("stream", False))
            content = "CANARY_OK_42"
            if is_canary and drift_after is not None and canary_call_num > drift_after:
                content = "CANARY_DRIFT_99"
            elif rf.get("type") == "json_schema":
                content = json.dumps({"ok": True, "id": 1})
            elif any(isinstance(m.get("content"), list) for m in messages):
                content = "Observed synthetic screenshot."
            else:
                content = "Checked the module and updated the handler."

            if not is_stream:
                self._send_json(200, {
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 8,
                              "prompt_tokens_details": {"cached_tokens": cached_tokens}},
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "thinking step "}}]},
                {"choices": [{"delta": {"content": content[:12]}}]},
                {"choices": [{"delta": {"content": content[12:]}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 8,
                                          "prompt_tokens_details": {"cached_tokens": cached_tokens}}},
            ]
            for chunk in chunks:
                line = ("data: " + json.dumps(chunk) + "\n\n").encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
                time.sleep(0.002)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            with state["lock"]:
                state["disconnects"] += 1
        finally:
            with state["lock"]:
                state["busy"] -= 1


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class SwarmSoakUnitTest(unittest.TestCase):
    def test_make_png_produces_valid_png_data_url(self):
        url = soak.make_png_data_url(width=64, height=48, seed=7)
        self.assertTrue(url.startswith("data:image/png;base64,"))
        import base64
        raw = base64.b64decode(url.split(",", 1)[1])
        self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
        self.assertIn(b"IHDR", raw)
        self.assertIn(b"IEND", raw)

    def test_day_window_guard_blocks_09_to_17_cst_and_allows_night(self):
        # 2026-12-07 12:00 CST = 18:00 UTC -> inside blocked 09:00-17:00 CST window.
        midday_cst = datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)
        self.assertTrue(soak.in_blocked_day_window(midday_cst))
        # 2026-12-07 20:30 CST = 2026-12-08 02:30 UTC -> outside blocked window.
        night_cst = datetime(2026, 12, 8, 2, 30, tzinfo=timezone.utc)
        self.assertFalse(soak.in_blocked_day_window(night_cst))
        # Boundary checks: 08:54 CST allowed, 08:55 CST blocked (5-min buffer), 09:00 blocked, 17:00 allowed.
        self.assertFalse(soak.in_blocked_day_window(datetime(2026, 12, 7, 14, 54, tzinfo=timezone.utc)))
        self.assertTrue(soak.in_blocked_day_window(datetime(2026, 12, 7, 14, 55, tzinfo=timezone.utc)))
        self.assertTrue(soak.in_blocked_day_window(datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)))
        self.assertFalse(soak.in_blocked_day_window(datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc)))

    def test_day_window_guard_fails_closed_without_zoneinfo(self):
        # S-C2: if ZoneInfo is unavailable, never fall back to fixed UTC-6 (which fails open in CDT).
        import swarm_soak_lib as lib
        orig = lib.ZoneInfo
        try:
            lib.ZoneInfo = None
            cdt_9am = datetime(2026, 7, 1, 14, 0, tzinfo=timezone.utc)
            self.assertTrue(soak.in_blocked_day_window(cdt_9am))
        finally:
            lib.ZoneInfo = orig

    def test_url_port_8790_and_schemeless_urls_are_refused_everywhere(self):
        # S-C1 & S-M3: port 8790 must be refused on --url and direct SwarmConfig; scheme-less URLs refused.
        for bad_url in (
            "http://127.0.0.1:8790",
            "http://localhost:8790",
            "http://[::1]:8790",
            "https://127.0.0.1:8790/v1",
            "127.0.0.1:8790",
            "127.0.0.1:8794",
        ):
            with self.assertRaises(SystemExit):
                soak.parse_args(["out.json", "--url", bad_url, "--allow-day-window"])
            with self.assertRaises(ValueError):
                soak.run_swarm(soak.SwarmConfig(output=Path("/tmp/never.json"), url=bad_url, allow_day_window=True))
        # IPv6 Host header bracketing (S-M3).
        self.assertEqual(soak.host_header("::1", 8794), "[::1]:8794")
        self.assertEqual(soak.host_header("127.0.0.1", 8794), "127.0.0.1:8794")

    def test_rss_slope_linear_regression(self):
        # Steady +1.0 MiB/hour from hour 2 to hour 24 -> PASS (<= 2.0).
        samples = [{"elapsed_s": h * 3600.0, "rss_mib": 1000.0 + 1.0 * h} for h in range(0, 25)]
        slope = soak.rss_slope_mib_per_hour(samples, start_elapsed_s=7200.0)
        self.assertAlmostEqual(slope, 1.0, places=4)
        # Leak +5.0 MiB/hour -> detected as > 2.0.
        leaky = [{"elapsed_s": h * 3600.0, "rss_mib": 1000.0 + 5.0 * h} for h in range(0, 25)]
        self.assertAlmostEqual(soak.rss_slope_mib_per_hour(leaky, start_elapsed_s=7200.0), 5.0, places=4)

    def test_evaluate_soak_thresholds(self):
        base = dict(
            fatal_errors=0,
            unexpected_restarts=0,
            stuck_slots=0,
            lease_mismatches=0,
            http_500_count=0,
            healthy_errors=0,
            chaos_failures=0,
            zero_cache_failures=0,
            rss_slope_mib_per_hour=0.4,
            min_mem_available_mib=32768.0,
            canary_drifts=0,
            shutdown_failures=0,
            worker_exceptions=0,
            healthy_turns=10,
            telemetry_samples=5,
            canary_probes=2,
        )
        ok = soak.evaluate_soak(base, mem_floor_mib=16384.0, max_rss_slope=2.0)
        self.assertEqual(ok["verdict"], "PASS")
        self.assertEqual(ok["failures"], [])

        # S-H1: empty dict, zero healthy turns, zero canary probes, or None min_mem with floor > 0 must FAIL closed.
        self.assertEqual(soak.evaluate_soak({})["verdict"], "FAIL")
        self.assertEqual(soak.evaluate_soak(dict(base, healthy_turns=0))["verdict"], "FAIL")
        self.assertEqual(soak.evaluate_soak(dict(base, canary_probes=0))["verdict"], "FAIL")
        self.assertEqual(soak.evaluate_soak(dict(base, telemetry_samples=0))["verdict"], "FAIL")
        self.assertEqual(soak.evaluate_soak(dict(base, min_mem_available_mib=None), mem_floor_mib=16384.0)["verdict"], "FAIL")

        # S-M1: rss_slope_mib_per_hour returns None when fewer than 2 samples exist past start_elapsed_s.
        self.assertIsNone(soak.rss_slope_mib_per_hour([{"elapsed_s": 10.0, "rss_mib": 100.0}], start_elapsed_s=7200.0))

        # Each threshold breach flips verdict to FAIL with named rule.
        for key, bad_val in (("fatal_errors", 1), ("stuck_slots", 1), ("lease_mismatches", 1),
                             ("http_500_count", 1), ("healthy_errors", 1), ("chaos_failures", 1),
                             ("zero_cache_failures", 1), ("worker_exceptions", 1),
                             ("rss_slope_mib_per_hour", 2.5), ("min_mem_available_mib", 8192.0),
                             ("canary_drifts", 1), ("shutdown_failures", 1)):
            broken = dict(base, **{key: bad_val})
            res = soak.evaluate_soak(broken, mem_floor_mib=16384.0, max_rss_slope=2.0)
            self.assertEqual(res["verdict"], "FAIL", f"expected FAIL for {key}={bad_val}")
            self.assertTrue(any(f["metric"] == key for f in res["failures"]))

    def test_chaos_schedule_is_deterministic_for_same_seed(self):
        a = soak.chaos_schedule(seed=42, count=12, allow_restart=True)
        b = soak.chaos_schedule(seed=42, count=12, allow_restart=True)
        c = soak.chaos_schedule(seed=99, count=12, allow_restart=True)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        # All 6 live fault classes appear in a 12-item schedule.
        self.assertTrue({"prefill_disconnect", "decode_disconnect", "slow_reader",
                         "malformed_requests", "grammar_contention", "cache_eviction"}.issubset(set(a)))


class SwarmSoakFakeServerTest(unittest.TestCase):
    def setUp(self):
        self.server = _ThreadingHTTPServer(("127.0.0.1", 0), _FakeSwarmHandler)
        self.server.state = dict(
            lock=threading.Lock(), busy=0, requests=0, disconnects=0,
            prefix_cache={}, canary_calls=0, canary_drift_after=None,
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_end_to_end_swarm_soak_against_fake_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "soak_report.json"
            telemetry = Path(tmp) / "soak_metrics.jsonl"
            cfg = soak.SwarmConfig(
                url=f"http://127.0.0.1:{self.port}",
                output=out,
                telemetry_path=telemetry,
                duration_s=2.0,
                long_workers=2,
                short_workers=2,
                vision_workers=1,
                chaos_interval_s=0.25,
                telemetry_interval_s=0.3,
                canary_interval_s=0.8,
                slow_pause_s=0.05,
                scale=0.01,
                seed=7,
                mem_floor_mib=0.0,
                allow_day_window=True,
                oversized_schema_nodes=250,
            )
            report = soak.run_swarm(cfg)
            self.assertEqual(report["verdict"], "PASS", report)
            self.assertGreater(report["summary"]["healthy_turns"], 0)
            self.assertEqual(report["summary"]["healthy_errors"], 0)
            self.assertEqual(report["summary"]["http_500_count"], 0)
            self.assertGreater(report["summary"]["chaos_events"], 0)
            self.assertGreaterEqual(report["summary"]["canary_probes"], 1)
            self.assertEqual(report["summary"]["canary_drifts"], 0)
            # Telemetry JSONL written and parseable.
            lines = [json.loads(line) for line in telemetry.read_text().splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 1)
            for key in ("ts_utc", "elapsed_s", "mem_available_mib", "http_status_counts", "stuck_slots"):
                self.assertIn(key, lines[0])
            # Report JSON written to disk.
            saved = json.loads(out.read_text())
            self.assertEqual(saved["verdict"], "PASS")
            # Server ended with zero leaked busy sessions.
            self.assertEqual(self.server.state["busy"], 0)

    def test_canary_drift_fails_the_soak(self):
        self.server.state["canary_drift_after"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "drift_report.json"
            telemetry = Path(tmp) / "drift_metrics.jsonl"
            cfg = soak.SwarmConfig(
                url=f"http://127.0.0.1:{self.port}",
                output=out,
                telemetry_path=telemetry,
                duration_s=1.2,
                long_workers=1,
                short_workers=1,
                vision_workers=0,
                chaos_interval_s=10.0,
                telemetry_interval_s=0.4,
                canary_interval_s=0.3,
                scale=0.01,
                seed=7,
                mem_floor_mib=0.0,
                allow_day_window=True,
            )
            report = soak.run_swarm(cfg)
            self.assertEqual(report["verdict"], "FAIL")
            self.assertGreaterEqual(report["summary"]["canary_drifts"], 1)
            self.assertTrue(any(f["metric"] == "canary_drifts" for f in report["failures"]))

    def test_all_six_live_fault_classes_succeed_individually(self):
        import random
        with tempfile.TemporaryDirectory() as tmp:
            cfg = soak.SwarmConfig(
                url=f"http://127.0.0.1:{self.port}",
                output=Path(tmp) / "r.json",
                slow_pause_s=0.02,
                scale=0.01,
                oversized_schema_nodes=250,
                allow_day_window=True,
            )
            stats = soak._SwarmStats()
            rng = random.Random(123)
            for fault in soak.FAULT_CLASSES:
                rec = soak.inject_fault(fault, cfg, "fake-qwen4", rng, stats, None)
                self.assertTrue(rec["ok"], f"{fault} failed: {rec}")
            self.assertEqual(stats.chaos_events, len(soak.FAULT_CLASSES))
            self.assertEqual(stats.chaos_failures, 0)
            self.assertEqual(stats.http_counts["500"], 0)
            self.assertEqual(stats.http_counts["400"], 4)

    def test_cli_parse_args_rejects_daily_port_8790_and_missing_target(self):
        with self.assertRaises(SystemExit):
            soak.parse_args(["out.json", "--url", "http://127.0.0.1:8794", "--port", "8790"])
        with self.assertRaises(SystemExit):
            soak.parse_args(["out.json"])
        cfg = soak.parse_args(["out.json", "--url", "http://127.0.0.1:8794", "--duration-seconds", "10",
                               "--allow-day-window"])
        self.assertEqual(cfg.duration_s, 10.0)
        self.assertTrue(cfg.allow_day_window)

    def test_stuck_slot_tracker_flags_stalled_worker(self):
        stats = soak._SwarmStats()
        stats.mark_inflight("long-0", 100.0)
        self.assertEqual(stats.check_stuck(150.0, 120.0), 0)
        self.assertEqual(stats.check_stuck(225.0, 120.0), 1)
        self.assertEqual(stats.stuck_slots, 1)
        stats.clear_inflight("long-0")
        self.assertEqual(stats.check_stuck(500.0, 120.0), 0)

    def test_server_manager_planned_restart_and_clean_sigterm(self):
        # Exercise _ServerManager.stop() + planned_restart() against a real subprocess HTTP server.
        import subprocess
        script = (
            "import http.server, json, signal, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "  def log_message(self, *a): pass\n"
            "  def do_GET(self):\n"
            "    b = json.dumps({'data':[{'id':'m'}]}).encode()\n"
            "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
            "srv = http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H)\n"
            "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
            "srv.serve_forever()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Pick a free local port.
            import socket
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cfg = soak.SwarmConfig(output=Path(tmp) / "out.json", port=port, allow_day_window=True)
            mgr = soak._ServerManager(cfg, Path(tmp) / "srv.log")
            orig_start = mgr.start

            def fake_start(stop_ev=None):
                mgr.log_handle = open(mgr.log_path, "a", encoding="utf-8")
                mgr.process = subprocess.Popen([sys.executable, "-c", script, str(port)],
                                               stdout=mgr.log_handle, stderr=subprocess.STDOUT)
                for _ in range(50):
                    try:
                        st, _ = soak.fetch_json(f"http://127.0.0.1:{port}", "/v1/models", timeout=1.0)
                        if st == 200:
                            return "m"
                    except OSError:
                        time.sleep(0.05)
                raise RuntimeError("fake subprocess did not start")

            mgr.start = fake_start
            try:
                self.assertEqual(mgr.start(), "m")
                pid1 = mgr.pid
                self.assertIsNotNone(pid1)
                self.assertTrue(mgr.planned_restart())
                pid2 = mgr.pid
                self.assertIsNotNone(pid2)
                self.assertNotEqual(pid1, pid2)
                self.assertTrue(mgr.stop(grace_s=5.0))
                self.assertEqual(mgr.shutdown_failures, 0)
            finally:
                mgr.stop(grace_s=5.0)

    def test_mid_run_day_window_guard_stops_cleanly(self):
        # S-C2: entering the blocked window mid-run must stop workers cleanly before duration expires.
        calls = {"n": 0}

        def fake_blocked(_now=None):
            calls["n"] += 1
            return calls["n"] >= 2

        with tempfile.TemporaryDirectory() as tmp:
            orig = soak.in_blocked_day_window
            soak.in_blocked_day_window = fake_blocked
            try:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{self.port}",
                    output=Path(tmp) / "stop_report.json",
                    telemetry_path=Path(tmp) / "stop.jsonl",
                    duration_s=10.0,
                    long_workers=1,
                    short_workers=0,
                    vision_workers=0,
                    chaos_interval_s=10.0,
                    telemetry_interval_s=0.1,
                    canary_interval_s=10.0,
                    scale=0.01,
                    mem_floor_mib=0.0,
                    allow_day_window=False,
                )
                report = soak.run_swarm(cfg)
            finally:
                soak.in_blocked_day_window = orig
            self.assertGreaterEqual(calls["n"], 2)
            self.assertTrue(report["stopped_by_day_window"])
            self.assertLess(report["summary"]["elapsed_s"], 5.0)

    def test_truncated_sse_corrupt_json_and_health_500_fail_closed(self):
        # S-H1: truncated SSE stream, corrupt SSE JSON, empty canary, and /health 500 must NEVER pass.
        class BrokenHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    b = json.dumps({"data": [{"id": "broken"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                else:
                    b = b'{"error":"boom"}'
                    self.send_response(500)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)

            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode())
                if not body.get("stream"):
                    b = json.dumps({"choices": [{"message": {"content": ""}}], "usage": {}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                # Corrupt JSON chunk / premature EOF with no [DONE].
                self.wfile.write(b"data: {corrupt_json\n\n")
                self.wfile.flush()

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), BrokenHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "broken.json",
                    telemetry_path=Path(tmp) / "broken.jsonl",
                    duration_s=0.6,
                    long_workers=1,
                    short_workers=0,
                    vision_workers=0,
                    chaos_interval_s=10.0,
                    telemetry_interval_s=0.2,
                    canary_interval_s=10.0,
                    scale=0.01,
                    mem_floor_mib=0.0,
                    allow_day_window=True,
                )
                report = soak.run_swarm(cfg)
                self.assertEqual(report["verdict"], "FAIL")
                self.assertGreater(report["summary"]["healthy_errors"], 0)
                self.assertGreater(report["summary"]["canary_drifts"], 0)
                self.assertGreater(report["summary"]["http_500_count"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_sigterm_to_driver_stops_managed_server_without_orphans(self):
        # S-H2: SIGTERM sent to swarm_soak driver must cleanly stop its managed server process group.
        import os
        import signal
        import socket
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "managed.pid"
            fake_tree = Path(tmp) / "tree"
            (fake_tree / "build").mkdir(parents=True)
            fake_bin = fake_tree / "build" / "crucible"
            fake_bin.write_text(
                f"#!{sys.executable}\n"
                "import http.server, json, os, signal, sys\n"
                "from pathlib import Path\n"
                f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "  def log_message(self, *a): pass\n"
                "  def do_GET(self):\n"
                "    b = json.dumps({'status':'ok','busy_sessions':0,'data':[{'id':'m'}]}).encode()\n"
                "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "  def do_POST(self):\n"
                "    self.rfile.read(int(self.headers.get('Content-Length','0')))\n"
                "    b = json.dumps({'choices':[{'message':{'content':'OK'}}],'usage':{'prompt_tokens':10,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':0}}}).encode()\n"
                "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), H)\n"
                "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
                "srv.serve_forever()\n"
            )
            fake_bin.chmod(0o755)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            driver = subprocess.Popen(
                [sys.executable, str(Path(soak.__file__)), str(Path(tmp) / "out.json"),
                 "--tree", str(fake_tree), "--engine", "/bin/true", "--checkpoint", str(tmp),
                 "--port", str(port), "--server-args", "", "--duration-seconds", "30",
                 "--long-workers", "0", "--short-workers", "0", "--vision-workers", "0",
                 "--telemetry-interval-s", "0.2", "--allow-day-window"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while not pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(pid_file.is_file(), "managed server did not write pid file")
                managed_pid = int(pid_file.read_text().strip())
                time.sleep(0.3)
                driver.send_signal(signal.SIGTERM)
                driver.wait(timeout=10.0)
                # Managed server must be dead (not orphaned).
                deadline = time.monotonic() + 5.0
                while Path(f"/proc/{managed_pid}").exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertFalse(Path(f"/proc/{managed_pid}").exists(),
                                 f"managed server pid={managed_pid} was orphaned on SIGTERM")
            finally:
                if driver.poll() is None:
                    driver.kill()
                    driver.wait(timeout=5)
                if pid_file.is_file():
                    mpid = int(pid_file.read_text().strip())
                    try:
                        os.kill(mpid, signal.SIGKILL)
                    except OSError:
                        pass

    def test_mid_eviction_burst_does_not_cause_false_zero_cache_failures(self):
        # S2-H2: cache_eviction clears the server cache on the first eviction prompt while later
        # eviction prompts are still running; concurrent worker turns must not trip zero_cache_failures.
        class EvictingHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                msgs = body.get("messages") or []
                if any("evict_" in str(m.get("content", "")) for m in msgs):
                    with self.server.state["lock"]:
                        self.server.state["prefix_cache"].clear()
                    time.sleep(0.08)
                    self._send_json(200, {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "evicted"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 4,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    })
                    return
                # Re-feed raw bytes via helper on parent logic using buffered rfile.
                import io
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), EvictingHandler)
        srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                         prefix_cache={}, canary_calls=0, canary_drift_after=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "evict.json",
                    telemetry_path=Path(tmp) / "evict.jsonl",
                    duration_s=1.2,
                    long_workers=1,
                    short_workers=1,
                    vision_workers=0,
                    chaos_interval_s=0.15,
                    telemetry_interval_s=0.3,
                    canary_interval_s=10.0,
                    slow_pause_s=0.02,
                    scale=0.01,
                    seed=7,
                    mem_floor_mib=0.0,
                    allow_day_window=True,
                    oversized_schema_nodes=250,
                )
                # Force every chaos tick to run cache_eviction so worker turns definitely straddle the burst.
                orig_sched = soak.chaos_schedule
                soak.chaos_schedule = lambda seed, count, allow_restart=False: ["cache_eviction"] * count
                try:
                    report = soak.run_swarm(cfg)
                finally:
                    soak.chaos_schedule = orig_sched
                self.assertGreater(report["summary"]["chaos_events"], 0)
                self.assertEqual(report["summary"]["zero_cache_failures"], 0, report)
                self.assertEqual(report["verdict"], "PASS", report)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_planned_restart_mid_stream_eof_does_not_fail_healthy_soak(self):
        # S2-H1: an active SSE worker interrupted cleanly by planned_restart SIGTERM must not count as healthy_errors.
        import socket
        with tempfile.TemporaryDirectory() as tmp:
            fake_tree = Path(tmp) / "tree"
            (fake_tree / "build").mkdir(parents=True)
            fake_bin = fake_tree / "build" / "crucible"
            fake_bin.write_text(
                f"#!{sys.executable}\n"
                "import http.server, json, signal, socketserver, sys, time\n"
                "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                "class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):\n"
                "  daemon_threads = True\n"
                "  allow_reuse_address = True\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "  protocol_version = 'HTTP/1.1'\n"
                "  def log_message(self, *a): pass\n"
                "  def do_GET(self):\n"
                "    b = json.dumps({'status':'ok','busy_sessions':0,'data':[{'id':'m'}]}).encode()\n"
                "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "  def do_POST(self):\n"
                "    body = json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))).decode())\n"
                "    if not body.get('stream'):\n"
                "      b = json.dumps({'choices':[{'message':{'content':'CANARY_OK'}}],'usage':{'prompt_tokens':16,'completion_tokens':4,'prompt_tokens_details':{'cached_tokens':0}}}).encode()\n"
                "      self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "      return\n"
                "    self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.send_header('Connection','close'); self.end_headers()\n"
                "    self.close_connection = True\n"
                "    try:\n"
                "      for i in range(6):\n"
                "        c = {'choices':[{'delta':{'content':f'tok{i} '}}]}\n"
                "        self.wfile.write(('data: ' + json.dumps(c) + '\\n\\n').encode()); self.wfile.flush()\n"
                "        time.sleep(0.03)\n"
                "      end = {'choices':[{'delta':{},'finish_reason':'stop'}],'usage':{'prompt_tokens':32,'completion_tokens':6,'prompt_tokens_details':{'cached_tokens':16}}}\n"
                "      self.wfile.write(('data: ' + json.dumps(end) + '\\n\\ndata: [DONE]\\n\\n').encode()); self.wfile.flush()\n"
                "    except OSError:\n"
                "      pass\n"
                "srv = ThreadingHTTPServer(('127.0.0.1', port), H)\n"
                "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
                "srv.serve_forever()\n"
            )
            fake_bin.chmod(0o755)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cfg = soak.SwarmConfig(
                output=Path(tmp) / "restart_report.json",
                telemetry_path=Path(tmp) / "restart.jsonl",
                tree=fake_tree,
                engine=Path("/bin/true"),
                checkpoint=Path(tmp),
                port=port,
                server_args="",
                duration_s=1.8,
                long_workers=1,
                short_workers=0,
                vision_workers=0,
                chaos_interval_s=0.15,
                telemetry_interval_s=0.3,
                canary_interval_s=10.0,
                slow_pause_s=0.02,
                restart_at_s=(0.35,),
                scale=0.01,
                mem_floor_mib=0.0,
                allow_day_window=True,
            )
            orig_sched = soak.chaos_schedule
            soak.chaos_schedule = lambda seed, count, allow_restart=False: ["slow_reader"] * count
            try:
                report = soak.run_swarm(cfg)
            finally:
                soak.chaos_schedule = orig_sched
            self.assertTrue(any(c["fault"] == "planned_restart" and c["ok"] for c in report["chaos_log"]), report)
            self.assertEqual(report["summary"]["healthy_errors"], 0, report)
            self.assertEqual(report["summary"]["worker_exceptions"], 0, report)
            self.assertEqual(report["verdict"], "PASS", report)

    def test_sigterm_during_planned_restart_does_not_spawn_second_server(self):
        # S2-M1: if stop_ev is set while planned_restart is stopping server 1, it must not spawn server 2.
        starts = []
        stop_ev = threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = soak.SwarmConfig(output=Path(tmp) / "out.json", port=8794, allow_day_window=True)
            mgr = soak._ServerManager(cfg, Path(tmp) / "srv.log")

            def fake_stop(grace_s=15.0):
                # Simulate SIGTERM arriving while server 1 is stopping.
                stop_ev.set()
                return True

            def fake_start(stop_ev=None):
                starts.append(1)
                return "m"

            mgr.stop = fake_stop
            mgr.start = fake_start
            stats = soak._SwarmStats()
            ok = mgr.planned_restart(stats=stats, stop_ev=stop_ev)
            self.assertTrue(ok)
            self.assertEqual(len(starts), 0, "planned_restart must not start a new server after stop_ev is set")

    def test_slow_worker_finishing_after_eviction_does_not_fail_next_turn_cache(self):
        # S3-M1: if a slow turn straddles a fast eviction burst and finishes after end_eviction(),
        # prev_prompt_tokens must reset so the next turn does not record a false zero_cache_failure.
        class SlowDecodeEvictHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                msgs = body.get("messages") or []
                if any("evict_" in str(m.get("content", "")) for m in msgs):
                    with self.server.state["lock"]:
                        self.server.state["prefix_cache"].clear()
                    self._send_json(200, {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "evicted"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 4,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    })
                    return
                # Slow worker decode: compute prefill/cache before sleeping so eviction clears it mid-turn.
                import io
                if body.get("stream"):
                    self.rfile = io.BytesIO(raw)
                    # Let eviction finish while this turn is decoding, without re-populating cache after sleep.
                    sys_text = str(msgs[0].get("content", "")) if msgs else ""
                    key = sys_text[:80]
                    prompt_tokens = max(16, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
                    with self.server.state["lock"]:
                        prev = self.server.state["prefix_cache"].get(key, 0)
                        cached = prev if prev > 0 else 0
                        self.server.state["prefix_cache"][key] = prompt_tokens
                    time.sleep(0.25)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    chunk = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 2,
                                       "prompt_tokens_details": {"cached_tokens": cached}}}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), SlowDecodeEvictHandler)
        srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                         prefix_cache={}, canary_calls=0, canary_drift_after=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "evict_slow.json",
                    telemetry_path=Path(tmp) / "evict_slow.jsonl",
                    duration_s=1.0,
                    long_workers=1,
                    short_workers=0,
                    vision_workers=0,
                    chaos_interval_s=0.08,
                    telemetry_interval_s=0.3,
                    canary_interval_s=10.0,
                    slow_pause_s=0.02,
                    scale=0.01,
                    seed=11,
                    mem_floor_mib=0.0,
                    allow_day_window=True,
                )
                orig_sched = soak.chaos_schedule
                soak.chaos_schedule = lambda seed, count, allow_restart=False: ["cache_eviction"] + ["slow_reader"] * max(0, count - 1)
                try:
                    report = soak.run_swarm(cfg)
                finally:
                    soak.chaos_schedule = orig_sched
                self.assertGreater(report["summary"]["chaos_events"], 0)
                self.assertEqual(report["summary"]["zero_cache_failures"], 0, report)
                self.assertEqual(report["verdict"], "PASS", report)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_worker_turn_body_respects_thinking_answer_room_and_smoke_budget(self):
        """Regression for v0.42.13 live 15-min soak finding (zero_cache_failures from close_thinking room=0)."""
        import random
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from server import think_budget as tb

        self.assertEqual(soak._configured_answer_room(soak.SWARM_SERVER_ARGS), 1024)
        self.assertEqual(soak._configured_answer_room("--thinking-answer-room=128"), 128)
        self.assertEqual(soak._configured_answer_room("--thinking-answer-room 0"), 0)
        self.assertEqual(soak._configured_answer_room("--streams 3"), 1024)

        sys_msg = {"role": "system", "content": "sys"}
        tools = soak.tool_specs(4, strict=True)

        # Smoke mode (scale=0.05) with default --thinking-answer-room 1024:
        # max_tokens >= 64 (above forced close sentence) and no explicit max_thinking_tokens so skips_thinking=True.
        cfg_smoke = soak.SwarmConfig(output=Path("/tmp/smoke.json"), scale=0.05)
        for kind in ("long", "short", "vision"):
            _, body = soak._worker_turn_body(kind, 0, cfg_smoke, "m", random.Random(1), sys_msg, [sys_msg], tools)
            self.assertGreaterEqual(body["max_tokens"], 64)
            self.assertNotIn("max_thinking_tokens", body)
            self.assertTrue(tb.skips_thinking(body["max_tokens"], budget=None, room_setting=1024, minimum=256))

        # Production 24h mode (scale=1.0) with default --thinking-answer-room 1024:
        # long worker exercises real 64-token thinking without answer_room clamping to 1 token.
        cfg_prod = soak.SwarmConfig(output=Path("/tmp/prod.json"), scale=1.0)
        _, body_long = soak._worker_turn_body("long", 0, cfg_prod, "m", random.Random(1), sys_msg, [sys_msg], tools)
        self.assertEqual(body_long["max_thinking_tokens"], 64)
        self.assertGreaterEqual(body_long["max_tokens"], 1280)
        cap = tb.think_cap(body_long["max_tokens"], budget=body_long["max_thinking_tokens"], room_setting=1024)
        self.assertEqual(cap, tb.ThinkCap(64, "max_thinking_tokens"))

        # Custom smaller answer room (--thinking-answer-room 128): scales down cleanly while preserving budget=64.
        cfg_custom = soak.SwarmConfig(output=Path("/tmp/c.json"), scale=1.0, server_args="--thinking-answer-room 128")
        _, body_c = soak._worker_turn_body("long", 0, cfg_custom, "m", random.Random(1), sys_msg, [sys_msg], tools)
        self.assertEqual(body_c["max_tokens"], 384)
        self.assertEqual(tb.think_cap(body_c["max_tokens"], budget=body_c["max_thinking_tokens"], room_setting=128),
                         tb.ThinkCap(64, "max_thinking_tokens"))

    def test_sse_collects_streamed_tool_calls_and_replays_valid_history(self):
        """Regression for v0.42.13 eb1953055 live soak finding (dropped delta tool_calls broke prefix cache)."""
        import io
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from server import tool_requests as tr
        import swarm_soak_lib as lib

        sse_lines = [
            {"choices": [{"delta": {"content": "Checking status."}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "tool_0", "arguments": '{"a":'}}
            ]}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": ' 1}'}}
            ]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 300, "completion_tokens": 25,
                                      "prompt_tokens_details": {"cached_tokens": 250}}},
        ]
        raw_stream = "".join(f"data: {json.dumps(c)}\n\n" for c in sse_lines) + "data: [DONE]\n\n"
        result = dict(
            status=200, content="", reasoning="", tool_calls=[], finish_reason=None,
            prompt_tokens=None, cached_tokens=None, completion_tokens=None,
            ttft_s=None, itls_ms=[], error=None, seconds=0.0,
        )
        lib._read_sse(io.BytesIO(raw_stream.encode("utf-8")), time.monotonic(), result, None)
        self.assertIsNone(result["error"])
        self.assertEqual(result["finish_reason"], "tool_calls")
        self.assertEqual(result["content"], "Checking status.")
        self.assertEqual(result["tool_calls"], [
            {"id": "call_1", "type": "function", "function": {"name": "tool_0", "arguments": '{"a": 1}'}}
        ])

        turn_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Turn 0"}]
        updated, cacheable = soak._append_assistant_reply(turn_msgs, result)
        self.assertTrue(cacheable)
        self.assertEqual(updated[-2]["role"], "assistant")
        self.assertEqual(updated[-2]["tool_calls"], result["tool_calls"])
        self.assertEqual(updated[-1], {"role": "tool", "tool_call_id": "call_1", "name": "tool_0",
                                       "content": '{"status":"ok"}'})
        # Verify the resulting history + follow-up user turn passes Crucible's strict tool_requests validator.
        next_msgs = updated + [{"role": "user", "content": "Turn 1"}]
        validated = tr.chat_messages(next_msgs)
        self.assertEqual(len(validated), 5)

        # Truncated/malformed tool_call JSON must not produce invalid history and marks cacheable=False.
        bad_res = dict(result, tool_calls=[
            {"id": "call_2", "type": "function", "function": {"name": "tool_0", "arguments": '{"a":'}}
        ])
        fallback_msgs, cacheable_bad = soak._append_assistant_reply(turn_msgs, bad_res)
        self.assertFalse(cacheable_bad)
        self.assertNotIn("tool_calls", fallback_msgs[-1])

        # Empty-content non-tool reply marks cacheable=False so synthetic "ok" never trips zero_cache_failures.
        empty_res = dict(result, content="", tool_calls=[], finish_reason="length")
        empty_msgs, cacheable_empty = soak._append_assistant_reply(turn_msgs, empty_res)
        self.assertFalse(cacheable_empty)
        self.assertEqual(empty_msgs[-1]["content"], "ok")


if __name__ == "__main__":
    unittest.main()
