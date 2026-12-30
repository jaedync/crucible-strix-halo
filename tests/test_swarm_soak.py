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
from unittest import mock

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
    def replay_summary(self, **workers):
        cfg = soak.SwarmConfig(output=Path("soak.json"), scale=0.01)
        stats = soak._SwarmStats()
        for kind, usage in workers.items():
            stop = threading.Event()
            replies = list(reversed(usage))

            def respond(*args, **kwargs):
                reply = replies.pop()
                if not replies:
                    stop.set()
                if reply in ("error", "eviction"):
                    if reply == "eviction":
                        stats.begin_eviction()
                        stats.end_eviction()
                    return dict(status=400, error=reply)
                prompt, cached = reply
                return dict(status=200, error=None, content="ok", ttft_s=None, itls_ms=[],
                            prompt_tokens=prompt, cached_tokens=cached)

            with mock.patch.object(soak, "post_chat_stream", side_effect=respond):
                soak._worker_loop(f"{kind}-0", kind, cfg, "model", stop, stats, None)
        return soak._build_report(cfg, time.monotonic(), stats, [], None, "model", cfg.url, None)["summary"]

    def test_replay_counts_only_the_unreused_part_of_each_previous_prompt(self):
        summary = self.replay_summary(long=[(105350, 0), (109006, 105344), (112724, 109153)],
                                      short=[(48420, 0), (52103, 0)])
        self.assertEqual((summary["replay_hits"], summary["replay_misses"]), (1, 2))
        self.assertEqual((summary["cache_hits"], summary["zero_cache_failures"]), (2, 1))
        self.assertEqual(summary["replay_previous_prompt_tokens"], 105350 + 109006 + 48420)
        self.assertEqual(summary["replay_shortfall_tokens"], 6 + 48420)
        self.assertEqual(summary["replay_by_kind"]["long"], dict(
            hits=1, misses=1, previous_prompt_tokens=105350 + 109006, shortfall_tokens=6))
        self.assertEqual(summary["replay_by_kind"]["short"], dict(
            hits=0, misses=1, previous_prompt_tokens=48420, shortfall_tokens=48420))

    def test_replay_distinguishes_full_reuse_from_no_checks(self):
        summary = self.replay_summary(short=[(100, 0), (110, 100)], vision=[(30, 0), (40, 0)])
        self.assertEqual(summary["replay_shortfall_tokens"], 0)
        self.assertEqual(summary["replay_previous_prompt_tokens"], 100)
        empty = self.replay_summary(short=[(100, 0), (110, None)])
        self.assertIsNone(empty["replay_previous_prompt_tokens"])
        self.assertIsNone(empty["replay_shortfall_tokens"])
        self.assertEqual(empty["replay_by_kind"], {})

    def test_replay_does_not_span_missing_usage_or_an_eviction_during_an_error(self):
        for gap in ((None, None), "eviction"):
            with self.subTest(gap=gap):
                summary = self.replay_summary(short=[(100, 0), gap, (120, 0)])
                self.assertEqual(summary["healthy_errors"], int(gap == "eviction"))
                self.assertEqual(summary["replay_misses"], 0)
                self.assertIsNone(summary["replay_shortfall_tokens"])

    def test_replay_uses_the_last_accepted_prompt_even_if_its_cache_count_is_missing(self):
        for gap, expected in (("error", 100), ((110, -1), 100), ((110, None), 110)):
            with self.subTest(gap=gap):
                summary = self.replay_summary(short=[(100, 0), gap, (120, 90)])
                self.assertEqual(summary["replay_previous_prompt_tokens"], expected)
                self.assertEqual(summary["replay_shortfall_tokens"], expected - 90)

    def test_replay_rejects_invalid_counts_without_scoring_them(self):
        for usage in ((True, 0), (110, False), (110, -1), (110, 111)):
            with self.subTest(usage=usage):
                summary = self.replay_summary(short=[(100, 0), usage])
                self.assertEqual(summary["healthy_errors"], 1)
                self.assertIsNone(summary["replay_hit_rate"])
                self.assertIsNone(summary["replay_shortfall_tokens"])

    def test_canary_requires_visible_text_or_a_valid_tool_action(self):
        cfg = soak.SwarmConfig(output=Path("canary.json"))
        call = dict(id="c1", type="function", function=dict(name="read", arguments="{}"))
        for content, calls, valid in [("", [], False), (" \n", [], False), ("", [{}], False),
                                      ("OK", [], True), ("", [call], True)]:
            with self.subTest(content=content, calls=calls):
                stats = soak._SwarmStats()
                reply = dict(status=200, error=None, content=content, reasoning="plan", tool_calls=calls)
                with mock.patch.object(soak, "post_chat_stream", return_value=reply):
                    for _ in range(2):
                        soak.run_canary(cfg, "glm-5.3-flash", stats)
                self.assertEqual(stats.canary_probes, 2)
                self.assertEqual(stats.canary_drifts, 0 if valid else 2)
                self.assertEqual(stats.canary_baseline is not None, valid)

    def test_canary_compares_actions_not_server_generated_ids(self):
        cfg = soak.SwarmConfig(output=Path("canary.json"))
        stats = soak._SwarmStats()
        for index, name in enumerate(["read", "read", "list"]):
            call = dict(id=f"c{index}", type="function", function=dict(name=name, arguments="{}"))
            reply = dict(status=200, error=None, content="", reasoning="", tool_calls=[call])
            with mock.patch.object(soak, "post_chat_stream", return_value=reply):
                soak.run_canary(cfg, "glm-5.3-flash", stats)
        self.assertEqual(stats.canary_drifts, 1)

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
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                msgs = body.get("messages") or [] if isinstance(body, dict) else []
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
                    eviction_cooldown_s=0.0,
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
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                msgs = body.get("messages") or [] if isinstance(body, dict) else []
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

        self.assertEqual(soak._configured_answer_room(soak.SWARM_SERVER_ARGS), 1024)
        self.assertEqual(soak._configured_answer_room("--thinking-answer-room=128"), 128)
        self.assertEqual(soak._configured_answer_room("--thinking-answer-room 0"), 0)
        self.assertEqual(soak._configured_answer_room("--streams 3"), 1024)
        self.assertEqual(soak._configured_answer_room("--thinking-answer-room auto"), 1024)

        sys_msg = {"role": "system", "content": "sys"}
        tools = soak.tool_specs(4, strict=True)

        # Smoke mode (scale=0.05) with default --thinking-answer-room 1024:
        # max_tokens >= 64 (above forced close sentence) and no explicit max_thinking_tokens so skips_thinking applies
        # (max_tokens < room_setting + minimum_think_room).
        cfg_smoke = soak.SwarmConfig(output=Path("/tmp/smoke.json"), scale=0.05)
        for kind in ("long", "short", "vision"):
            _, body = soak._worker_turn_body(kind, 0, cfg_smoke, "m", random.Random(1), sys_msg, [sys_msg], tools)
            self.assertGreaterEqual(body["max_tokens"], 64)
            self.assertNotIn("max_thinking_tokens", body)
            self.assertLess(body["max_tokens"], 1024 + 256)

        # Production 24h mode (scale=1.0) with default --thinking-answer-room 1024:
        # long worker exercises real 64-token thinking without answer_room clamping to 1 token
        # (max_tokens - room_setting >= max_thinking_tokens).
        cfg_prod = soak.SwarmConfig(output=Path("/tmp/prod.json"), scale=1.0)
        _, body_long = soak._worker_turn_body("long", 0, cfg_prod, "m", random.Random(1), sys_msg, [sys_msg], tools)
        self.assertEqual(body_long["max_thinking_tokens"], 64)
        self.assertGreaterEqual(body_long["max_tokens"], 1280)
        self.assertGreaterEqual(body_long["max_tokens"] - 1024, body_long["max_thinking_tokens"])

        # Custom smaller answer room (--thinking-answer-room 128): scales down cleanly while preserving budget=64.
        cfg_custom = soak.SwarmConfig(output=Path("/tmp/c.json"), scale=1.0, server_args="--thinking-answer-room 128")
        _, body_c = soak._worker_turn_body("long", 0, cfg_custom, "m", random.Random(1), sys_msg, [sys_msg], tools)
        self.assertEqual(body_c["max_tokens"], 384)
        self.assertEqual(body_c["max_thinking_tokens"], 64)
        self.assertGreaterEqual(body_c["max_tokens"] - 128, body_c["max_thinking_tokens"])

    def test_sse_collects_streamed_tool_calls_and_replays_valid_history(self):
        """Regression for v0.42.13 eb1953055 live soak finding (dropped delta tool_calls broke prefix cache)."""
        import io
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
        # Verify the replayed history forms a valid OpenAI chat-completions message sequence.
        next_msgs = updated + [{"role": "user", "content": "Turn 1"}]
        self.assertEqual([m["role"] for m in next_msgs], ["system", "user", "assistant", "tool", "user"])
        parsed_args = json.loads(next_msgs[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(parsed_args, {"a": 1})
        self.assertEqual(next_msgs[3]["tool_call_id"], next_msgs[2]["tool_calls"][0]["id"])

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

    def test_append_assistant_reply_preserves_reasoning_content_and_hits_strict_cache(self):
        """Regression for v0.43.0 Seg 1 (dropped reasoning_content broke Qwen4 preserve_thinking replay)."""
        turn_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Turn 0"}]

        # Plain reply with reasoning_content preserves reasoning_content verbatim.
        plain_res = dict(content="Answer.", reasoning="Step 1: check logs.", tool_calls=[], finish_reason="stop")
        updated, cacheable = soak._append_assistant_reply(turn_msgs, plain_res)
        self.assertTrue(cacheable)
        self.assertEqual(updated[-1], {
            "role": "assistant",
            "content": "Answer.",
            "reasoning_content": "Step 1: check logs.",
        })

        # Tool-call reply with reasoning_content preserves both reasoning_content and tool_calls.
        tc_res = dict(
            content="Calling tool.",
            reasoning="Need tool_0.",
            tool_calls=[{"id": "call_r1", "type": "function", "function": {"name": "tool_0", "arguments": '{"a": 1}'}}],
            finish_reason="tool_calls",
        )
        updated_tc, cacheable_tc = soak._append_assistant_reply(turn_msgs, tc_res)
        self.assertTrue(cacheable_tc)
        self.assertEqual(updated_tc[-2]["reasoning_content"], "Need tool_0.")
        self.assertEqual(updated_tc[-2]["tool_calls"], tc_res["tool_calls"])

        # Empty-content reply with reasoning (unclosed think) keeps reasoning_content and marks cacheable=False.
        empty_r = dict(content="", reasoning="Still thinking...", tool_calls=[], finish_reason="length")
        updated_er, cacheable_er = soak._append_assistant_reply(turn_msgs, empty_r)
        self.assertFalse(cacheable_er)
        self.assertEqual(updated_er[-1]["reasoning_content"], "Still thinking...")

        # Reply without reasoning does not add an empty reasoning_content field.
        no_r = dict(content="Direct answer.", reasoning="", tool_calls=[], finish_reason="stop")
        updated_nr, cacheable_nr = soak._append_assistant_reply(turn_msgs, no_r)
        self.assertTrue(cacheable_nr)
        self.assertNotIn("reasoning_content", updated_nr[-1])

        # End-to-end check against a fake server that enforces Qwen4 preserve_thinking replay matching.
        class StrictThinkingCacheHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                is_canary = any("CANARY_PROBE" in str(m.get("content", "")) for m in msgs)
                if not body.get("stream", False):
                    self._send_json(200, {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "CANARY_OK_42"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 32, "completion_tokens": 4,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    })
                    return
                prompt_tokens = max(32, len(json.dumps(msgs, sort_keys=True)) // 4)
                cached_tokens = 0
                if not is_canary and len(msgs) > 2:
                    assts = [m for m in msgs if m.get("role") == "assistant"]
                    if assts and all(m.get("reasoning_content") == "thinking step " for m in assts):
                        cached_tokens = prompt_tokens - 8
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "thinking step "}}]},
                    {"choices": [{"delta": {"content": "Verified reply."}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 6,
                                              "prompt_tokens_details": {"cached_tokens": cached_tokens}}},
                ]
                for chunk in chunks:
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), StrictThinkingCacheHandler)
        srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                         prefix_cache={}, canary_calls=0, canary_drift_after=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "think_replay.json",
                    telemetry_path=Path(tmp) / "think_replay.jsonl",
                    duration_s=0.8,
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
                self.assertGreater(report["summary"]["cache_hits"], 0, report)
                self.assertEqual(report["summary"]["zero_cache_failures"], 0, report)
                self.assertEqual(report["verdict"], "PASS", report)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_short_worker_system_prompt_exceeds_prefill_frontier_grid(self):
        """Regression for v0.43.0 Seg 1 short-worker reply_differs (prompts < 4096 had no shared frontier fallback)."""
        self.assertEqual(soak._worker_sys_tokens("long", 1.0), 9000)
        self.assertGreaterEqual(soak._worker_sys_tokens("short", 1.0), 4200)
        self.assertLess(soak._worker_sys_tokens("short", 1.0), 6000)
        self.assertEqual(soak._worker_sys_tokens("vision", 1.0), 1000)
        for kind in ("long", "short", "vision"):
            self.assertGreaterEqual(soak._worker_sys_tokens(kind, 0.01), 32)

    def test_raw_post_and_abort_separates_first_chunk_and_inter_chunk_timeouts(self):
        """Regression for v0.43.0 Seg 1 (hardcoded 5s timeout caused 14/16 decode_disconnect failures under queued TTFT)."""
        import socket as sock_mod

        class DelayedSSEHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                return

            def do_GET(self):
                b = json.dumps({"status": "ok", "busy_sessions": 0}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                mode = body.get("mode", "slow_ttft")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    if mode == "slow_ttft":
                        # Send keepalive before first data chunk; wait > chunk_timeout_s but < first_chunk_timeout_s.
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        time.sleep(0.30)
                        for i in range(4):
                            self.wfile.write(f'data: {{"i":{i}}}\n\n'.encode())
                            self.wfile.flush()
                            time.sleep(0.02)
                    elif mode == "stall_after_first":
                        self.wfile.write(b'data: {"i":0}\n\n')
                        self.wfile.flush()
                        time.sleep(0.50)
                    elif mode == "infinite_keepalive":
                        for _ in range(10):
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            time.sleep(0.05)
                except OSError:
                    pass

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), DelayedSSEHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # Slow TTFT (0.30s > chunk_timeout_s=0.12s) must succeed using first_chunk_timeout_s=1.5s.
            soak._raw_post_and_abort(
                "127.0.0.1", port, {"mode": "slow_ttft"}, delay_s=0.0, read_chunks=3,
                first_chunk_timeout_s=1.5, chunk_timeout_s=0.12,
            )
            # Stall AFTER first data chunk must fail promptly at chunk_timeout_s=0.12s.
            t0 = time.monotonic()
            with self.assertRaises((TimeoutError, sock_mod.timeout)):
                soak._raw_post_and_abort(
                    "127.0.0.1", port, {"mode": "stall_after_first"}, delay_s=0.0, read_chunks=3,
                    first_chunk_timeout_s=1.5, chunk_timeout_s=0.12,
                )
            self.assertLess(time.monotonic() - t0, 0.45)
            # Keepalive comments without any data chunk must still honor first_chunk_timeout_s wall-clock deadline.
            t1 = time.monotonic()
            with self.assertRaises((TimeoutError, sock_mod.timeout)):
                soak._raw_post_and_abort(
                    "127.0.0.1", port, {"mode": "infinite_keepalive"}, delay_s=0.0, read_chunks=2,
                    first_chunk_timeout_s=0.22, chunk_timeout_s=0.12,
                )
            self.assertLess(time.monotonic() - t1, 0.48)
            # inject_fault("decode_disconnect") must succeed against a delayed-TTFT server and pass >= 60s first timeout.
            import random
            stats = soak._SwarmStats()
            cfg = soak.SwarmConfig(output=Path("/tmp/dd.json"), url=f"http://127.0.0.1:{port}",
                                   request_timeout_s=120.0, allow_day_window=True)
            seen_timeouts = []
            orig_raw = soak._raw_post_and_abort

            def spy_raw(*args, **kwargs):
                seen_timeouts.append((kwargs.get("first_chunk_timeout_s"), kwargs.get("chunk_timeout_s")))
                return orig_raw(*args, **kwargs)

            soak._raw_post_and_abort = spy_raw
            try:
                rec = soak.inject_fault("decode_disconnect", cfg, "m", random.Random(3), stats, None)
            finally:
                soak._raw_post_and_abort = orig_raw
            self.assertTrue(rec["ok"], rec)
            self.assertEqual(seen_timeouts, [(120.0, 15.0)])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_conversation_cache_mib_default_cli_and_deduplication(self):
        """Regression for v0.43.0 Seg 1 & R1-M1 (safe MemTotal default, 1..=131072 bounds, --url rejection)."""
        # Safe host-RAM-aware default: 24576 on 128 GiB hosts, 4096 on <=96 GiB hosts or unknown MemTotal.
        self.assertEqual(soak.default_conversation_cache_mib(128 * 1024), 24576)
        self.assertEqual(soak.default_conversation_cache_mib(96 * 1024), 4096)
        # Mock memtotal_mib when total_mib is omitted so tests never depend on the host's /proc/meminfo.
        for mocked_mem, expected in ((None, 4096), (96 * 1024, 4096), (128 * 1024, 24576)):
            with mock.patch.object(soak, "memtotal_mib", return_value=mocked_mem):
                self.assertEqual(soak.default_conversation_cache_mib(None), expected)
                auto_args = soak._apply_conversation_cache_mib(soak.SWARM_SERVER_ARGS, None)
                self.assertEqual(auto_args[auto_args.index("--conversation-cache-mib") + 1], str(expected))

        cfg = soak.parse_args([
            "out.json", "--tree", "/tmp/tree", "--engine", "/tmp/eng", "--checkpoint", "/tmp/ckpt",
            "--conversation-cache-mib", "32768", "--allow-day-window",
        ])
        self.assertEqual(cfg.conversation_cache_mib, 32768)

        # Bounds: 0, negative, and > 131072 are rejected; --conversation-cache-mib with --url is rejected.
        for bad in ("0", "-1024", "131073", "999999"):
            with self.assertRaises(SystemExit):
                soak.parse_args([
                    "out.json", "--tree", "/tmp/tree", "--engine", "/tmp/eng", "--checkpoint", "/tmp/ckpt",
                    "--conversation-cache-mib", bad, "--allow-day-window",
                ])
        with self.assertRaises(SystemExit):
            soak.parse_args([
                "out.json", "--url", "http://127.0.0.1:8794",
                "--conversation-cache-mib", "16384", "--allow-day-window",
            ])

        # Override replaces space-separated or equals-separated flags without duplicating them, and stays before '--'.
        args_replaced = soak._apply_conversation_cache_mib(soak.SWARM_SERVER_ARGS, 16384, total_mib=128 * 1024)
        self.assertEqual(args_replaced.count("--conversation-cache-mib"), 1)
        self.assertEqual(args_replaced[args_replaced.index("--conversation-cache-mib") + 1], "16384")

        args_eq = soak._apply_conversation_cache_mib("--streams 3 --conversation-cache-mib=8192 --vision", 20480)
        self.assertFalse(any(tok.startswith("--conversation-cache-mib=") for tok in args_eq))
        self.assertEqual(args_eq.count("--conversation-cache-mib"), 1)
        self.assertEqual(args_eq[args_eq.index("--conversation-cache-mib") + 1], "20480")

        args_dashdash = soak._apply_conversation_cache_mib("--streams 3 -- --extra", 16384)
        self.assertLess(args_dashdash.index("--conversation-cache-mib"), args_dashdash.index("--"))

        args_auto_128 = soak._apply_conversation_cache_mib(soak.SWARM_SERVER_ARGS, None, total_mib=128 * 1024)
        self.assertEqual(args_auto_128[args_auto_128.index("--conversation-cache-mib") + 1], "24576")

        args_auto_96 = soak._apply_conversation_cache_mib(soak.SWARM_SERVER_ARGS, None, total_mib=96 * 1024)
        self.assertEqual(args_auto_96[args_auto_96.index("--conversation-cache-mib") + 1], "4096")

        args_untouched = soak._apply_conversation_cache_mib("--streams 3 --conversation-cache-mib 10240", None)
        self.assertEqual(args_untouched, ["--streams", "3", "--conversation-cache-mib", "10240"])

        # Direct API calls reject bool, non-positive, and > 131072.
        for bad_val in (0, -128, 131073, True, False):
            with self.assertRaises(ValueError):
                soak._apply_conversation_cache_mib(soak.SWARM_SERVER_ARGS, bad_val)

    def test_r1_h1_shutdown_interrupts_queued_decode_disconnect_and_slow_reader_cleanly(self):
        """Regression for R1-H1: queued decode_disconnect / slow_reader must abort on stop_ev before join timeout."""
        class SlowQueuedFaultHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                msgs = body.get("messages") or []
                text = " ".join(str(m.get("content", "")) for m in msgs)
                if "step-by-step trace" in text or "List ten short module names" in text:
                    with self.server.state["lock"]:
                        self.server.state["busy"] += 1
                    try:
                        # Simulate queued TTFT longer than join timeout, watching client disconnect.
                        self.connection.settimeout(0.2)
                        end = time.monotonic() + 20.0
                        while time.monotonic() < end:
                            try:
                                peek = self.connection.recv(1)
                                if peek == b"":
                                    break
                            except TimeoutError:
                                continue
                            except OSError:
                                break
                    finally:
                        with self.server.state["lock"]:
                            self.server.state["busy"] -= 1
                    return
                import io
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        for fault in ("decode_disconnect", "slow_reader"):
            srv = _ThreadingHTTPServer(("127.0.0.1", 0), SlowQueuedFaultHandler)
            srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                             prefix_cache={}, canary_calls=0, canary_drift_after=None)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = soak.SwarmConfig(
                        url=f"http://127.0.0.1:{port}",
                        output=Path(tmp) / f"{fault}.json",
                        telemetry_path=Path(tmp) / f"{fault}.jsonl",
                        duration_s=0.45,
                        long_workers=0,
                        short_workers=1,
                        vision_workers=0,
                        chaos_interval_s=0.08,
                        telemetry_interval_s=0.2,
                        canary_interval_s=10.0,
                        request_timeout_s=300.0,
                        slow_pause_s=5.0,
                        scale=0.01,
                        mem_floor_mib=0.0,
                        allow_day_window=True,
                    )
                    orig_sched = soak.chaos_schedule
                    soak.chaos_schedule = lambda seed, count, allow_restart=False, f=fault: [f] * count
                    t0 = time.monotonic()
                    try:
                        report = soak.run_swarm(cfg)
                    finally:
                        soak.chaos_schedule = orig_sched
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 5.0, f"{fault} shutdown hung for {elapsed:.2f}s")
                    self.assertEqual(report["summary"]["lease_mismatches"], 0, report)
                    self.assertEqual(report["summary"]["chaos_failures"], 0, report)
                    self.assertEqual(report["verdict"], "PASS", report)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=5)

    def test_r1_h2_post_first_chunk_keepalive_trickle_enforces_deadline_and_validates_timeouts(self):
        """Regression for R1-H2: post-first-chunk keepalive trickle must time out at chunk_timeout_s."""
        import socket as sock_mod

        class KeepaliveTrickleHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                try:
                    self.wfile.write(b'data: {"i":0}\n\n')
                    self.wfile.flush()
                    for _ in range(30):
                        time.sleep(0.04)
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except OSError:
                    pass

        for bad_kw in (
            dict(first_chunk_timeout_s=0.0, chunk_timeout_s=1.0),
            dict(first_chunk_timeout_s=-1.0, chunk_timeout_s=1.0),
            dict(first_chunk_timeout_s=1.0, chunk_timeout_s=0.0),
            dict(first_chunk_timeout_s=1.0, chunk_timeout_s=-0.5),
            dict(first_chunk_timeout_s=float("nan"), chunk_timeout_s=1.0),
        ):
            with self.assertRaises(ValueError):
                soak._raw_post_and_abort("127.0.0.1", 1, {}, delay_s=0.0, read_chunks=2, **bad_kw)

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), KeepaliveTrickleHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            t0 = time.monotonic()
            with self.assertRaises((TimeoutError, sock_mod.timeout)):
                soak._raw_post_and_abort(
                    "127.0.0.1", port, {}, delay_s=0.0, read_chunks=3,
                    first_chunk_timeout_s=0.5, chunk_timeout_s=0.14,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.45, f"keepalive trickle bypassed chunk_timeout_s ({elapsed:.2f}s)")
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_r1_h3_broken_session_replay_with_static_shared_frontier_fails_soak(self):
        """Regression for R1-H3: static 4096 Shared frontier without multi-turn session_replay must FAIL."""
        class StaticFrontierOnlyHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                is_canary = any("CANARY_PROBE" in str(m.get("content", "")) for m in msgs)
                if not body.get("stream", False):
                    self._send_json(200, {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "CANARY_OK_42"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 32, "completion_tokens": 4,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    })
                    return
                prompt_tokens = max(48, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
                # Simulate 100% broken session_replay: always returns only a static Shared frontier (< prev_pt).
                cached_tokens = 16 if (not is_canary and len(msgs) > 2) else 0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                chunks = [
                    {"choices": [{"delta": {"content": "Reply with no replay."}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 6,
                                              "prompt_tokens_details": {"cached_tokens": cached_tokens}}},
                ]
                for chunk in chunks:
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), StaticFrontierOnlyHandler)
        srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                         prefix_cache={}, canary_calls=0, canary_drift_after=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "broken_replay.json",
                    telemetry_path=Path(tmp) / "broken_replay.jsonl",
                    duration_s=0.7,
                    long_workers=1,
                    short_workers=1,
                    vision_workers=0,
                    chaos_interval_s=10.0,
                    telemetry_interval_s=0.2,
                    canary_interval_s=10.0,
                    scale=0.01,
                    mem_floor_mib=0.0,
                    allow_day_window=True,
                )
                report = soak.run_swarm(cfg)
                self.assertGreater(report["summary"]["cache_hits"], 0, report)
                self.assertEqual(report["summary"]["replay_hits"], 0, report)
                self.assertGreater(report["summary"]["replay_misses"], 0, report)
                self.assertEqual(report["verdict"], "FAIL", report)
                self.assertTrue(
                    any("replay_hit_rate" in f["metric"] for f in report["failures"]),
                    report["failures"],
                )
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_r1_l1_whitespace_only_content_and_eviction_burst_scaling(self):
        """Regression for R1-L1 & R2-H1/R2-L1: whitespace-only content and bounded eviction burst plan."""
        turn_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Turn 0"}]
        for ws in ("   ", "\n\t\n"):
            msgs, cacheable = soak._append_assistant_reply(
                turn_msgs, dict(content=ws, reasoning="", tool_calls=[], finish_reason="stop")
            )
            self.assertFalse(cacheable)
            self.assertEqual(msgs[-1]["content"], "ok")

        cfg_smoke = soak.SwarmConfig(output=Path("/tmp/s.json"), scale=0.01)
        self.assertEqual(soak._eviction_burst_plan(cfg_smoke), (4, 240))
        cfg_10g = soak.SwarmConfig(output=Path("/tmp/a.json"), tree=Path("/tmp/t"), scale=1.0,
                                   conversation_cache_mib=10240)
        self.assertEqual(soak._eviction_burst_plan(cfg_10g), (16, 24000))
        cfg_24g = soak.SwarmConfig(output=Path("/tmp/b.json"), tree=Path("/tmp/t"), scale=1.0,
                                   conversation_cache_mib=24576)
        count_24g, tokens_24g = soak._eviction_burst_plan(cfg_24g)
        self.assertLessEqual(count_24g, 16)
        self.assertEqual((count_24g, tokens_24g), (16, 48000))
        # In --url mode, burst plan must NOT depend on local host MemTotal.
        cfg_url = soak.SwarmConfig(output=Path("/tmp/u.json"), url="http://127.0.0.1:8794", scale=1.0)
        self.assertEqual(soak._eviction_burst_plan(cfg_url, total_mib=32 * 1024), (16, 24000))
        self.assertEqual(soak._eviction_burst_plan(cfg_url, total_mib=128 * 1024), (16, 24000))

    def test_r2_h1_shutdown_interrupts_queued_cache_eviction_and_caps_burst(self):
        """Regression for R2-H1: queued cache_eviction must abort on stop_ev inside join timeout and honor burst cap."""
        class SlowEvictionHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                msgs = body.get("messages") or [] if isinstance(body, dict) else []
                if any("evict_" in str(m.get("content", "")) for m in msgs):
                    with self.server.state["lock"]:
                        self.server.state["busy"] += 1
                    try:
                        delay = self.server.state.get("evict_delay_s", 20.0)
                        self.connection.settimeout(0.2)
                        end = time.monotonic() + delay
                        while time.monotonic() < end:
                            try:
                                peek = self.connection.recv(1)
                                if peek == b"":
                                    return
                            except TimeoutError:
                                continue
                            except OSError:
                                return
                        self._send_json(200, {
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "evicted"},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 64, "completion_tokens": 4,
                                      "prompt_tokens_details": {"cached_tokens": 0}},
                        })
                    finally:
                        with self.server.state["lock"]:
                            self.server.state["busy"] -= 1
                    return
                import io
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        # Part 1: 20s queued eviction request must abort cleanly when run_swarm stops at 0.45s.
        srv = _ThreadingHTTPServer(("127.0.0.1", 0), SlowEvictionHandler)
        srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                         prefix_cache={}, canary_calls=0, canary_drift_after=None, evict_delay_s=20.0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "evict_stop.json",
                    telemetry_path=Path(tmp) / "evict_stop.jsonl",
                    duration_s=0.45,
                    long_workers=0,
                    short_workers=1,
                    vision_workers=0,
                    chaos_interval_s=0.08,
                    telemetry_interval_s=0.2,
                    canary_interval_s=10.0,
                    request_timeout_s=300.0,
                    scale=0.01,
                    mem_floor_mib=0.0,
                    allow_day_window=True,
                )
                orig_sched = soak.chaos_schedule
                soak.chaos_schedule = lambda seed, count, allow_restart=False: ["cache_eviction"] * count
                t0 = time.monotonic()
                try:
                    report = soak.run_swarm(cfg)
                finally:
                    soak.chaos_schedule = orig_sched
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 5.0, f"cache_eviction shutdown hung for {elapsed:.2f}s")
                self.assertEqual(report["summary"]["lease_mismatches"], 0, report)
                self.assertEqual(report["summary"]["chaos_failures"], 0, report)
                self.assertEqual(report["verdict"], "PASS", report)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

        # Part 2: eviction_burst_max_s caps burst duration before exhausting all prompts.
        srv2 = _ThreadingHTTPServer(("127.0.0.1", 0), SlowEvictionHandler)
        srv2.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                          prefix_cache={}, canary_calls=0, canary_drift_after=None, evict_delay_s=0.08)
        port2 = srv2.server_address[1]
        t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        t2.start()
        try:
            import random
            cfg_cap = soak.SwarmConfig(
                output=Path("/tmp/cap.json"), url=f"http://127.0.0.1:{port2}",
                scale=0.01, eviction_burst_max_s=0.12, allow_day_window=True,
            )
            stats = soak._SwarmStats()
            ok, detail = soak._fault_cache_eviction(cfg_cap, "m", random.Random(1), stats)
            self.assertTrue(ok, detail)
            self.assertIn("capped", detail)
        finally:
            srv2.shutdown()
            srv2.server_close()
            t2.join(timeout=5)

    def test_r2_l1_evaluate_soak_rejects_bool_and_missing_replay_counters(self):
        """Regression for R2-L1: reject bool replay counters and fail closed when cache_hits > 0 lacks replay counts."""
        base = dict(
            fatal_errors=0, unexpected_restarts=0, stuck_slots=0, lease_mismatches=0,
            http_500_count=0, healthy_errors=0, chaos_failures=0, zero_cache_failures=0,
            rss_slope_mib_per_hour=0.2, min_mem_available_mib=32768.0, canary_drifts=0,
            shutdown_failures=0, worker_exceptions=0, healthy_turns=20,
            telemetry_samples=5, canary_probes=2, cache_hits=10,
        )
        # Missing / None replay counters when cache_hits > 0 must FAIL closed.
        res_missing = soak.evaluate_soak(dict(base))
        self.assertEqual(res_missing["verdict"], "FAIL")
        self.assertTrue(any(f["metric"] == "replay_hit_rate" for f in res_missing["failures"]))

        res_none = soak.evaluate_soak(dict(base, replay_hits=None, replay_misses=None))
        self.assertEqual(res_none["verdict"], "FAIL")

        # Bool replay counters must be rejected.
        res_bool = soak.evaluate_soak(dict(base, replay_hits=True, replay_misses=False))
        self.assertEqual(res_bool["verdict"], "FAIL")

        res_kind_bool = soak.evaluate_soak(dict(
            base, replay_hits=10, replay_misses=0, replay_by_kind={"long": {"hits": True, "misses": 0}},
        ))
        self.assertEqual(res_kind_bool["verdict"], "FAIL")

        # Valid integer replay counters meeting threshold must PASS.
        res_ok = soak.evaluate_soak(dict(
            base, replay_hits=10, replay_misses=0, replay_by_kind={"long": {"hits": 10, "misses": 0}},
        ))
        self.assertEqual(res_ok["verdict"], "PASS", res_ok)

    def test_r3_h1_eviction_cooldown_and_burst_cap_limit_blinded_share(self):
        """Regression for R3-H1: eviction cooldown + <=420s burst cap keep blinded share <=15%."""
        default_cfg = soak.SwarmConfig(output=Path("/tmp/d.json"))
        self.assertLessEqual(default_cfg.eviction_burst_max_s, 420.0)
        self.assertGreaterEqual(default_cfg.eviction_cooldown_s, 3600.0)

        import random
        for bad_cap in (0.0, -5.0, float("nan"), float("inf"), True):
            cfg_bad = soak.SwarmConfig(
                output=Path("/tmp/bad.json"), url="http://127.0.0.1:8794", eviction_burst_max_s=bad_cap,
            )
            with self.assertRaises(ValueError):
                soak._fault_cache_eviction(cfg_bad, "m", random.Random(1), soak._SwarmStats())

        # Scaled simulation: duration=2.4s (sim 2h), chaos_interval=0.06s (sim 180s),
        # eviction_cooldown_s=1.2s (sim 3600s), eviction_burst_max_s=0.10s (sim 300s).
        class TimedEvictionHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                msgs = body.get("messages") or [] if isinstance(body, dict) else []
                if any("evict_" in str(m.get("content", "")) for m in msgs):
                    time.sleep(0.035)
                    self._send_json(200, {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "evicted"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 4,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    })
                    return
                import io
                self.rfile = io.BytesIO(raw)
                super().do_POST()

        srv = _ThreadingHTTPServer(("127.0.0.1", 0), TimedEvictionHandler)
        srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                         prefix_cache={}, canary_calls=0, canary_drift_after=None)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = soak.SwarmConfig(
                    url=f"http://127.0.0.1:{port}",
                    output=Path(tmp) / "r3_h1.json",
                    telemetry_path=Path(tmp) / "r3_h1.jsonl",
                    duration_s=2.4,
                    long_workers=0,
                    short_workers=1,
                    vision_workers=0,
                    chaos_interval_s=0.06,
                    telemetry_interval_s=0.2,
                    canary_interval_s=10.0,
                    slow_pause_s=0.01,
                    eviction_burst_max_s=0.10,
                    eviction_cooldown_s=1.2,
                    scale=0.01,
                    mem_floor_mib=0.0,
                    allow_day_window=True,
                    oversized_schema_nodes=250,
                )
                blinded_s = [0.0]
                orig_ev = soak._fault_cache_eviction

                def timed_ev(*args, **kwargs):
                    t_start = time.monotonic()
                    try:
                        return orig_ev(*args, **kwargs)
                    finally:
                        blinded_s[0] += time.monotonic() - t_start

                orig_sched = soak.chaos_schedule
                soak.chaos_schedule = lambda seed, count, allow_restart=False: ["cache_eviction"] * count
                soak._fault_cache_eviction = timed_ev
                t0 = time.monotonic()
                try:
                    report = soak.run_swarm(cfg)
                finally:
                    soak.chaos_schedule = orig_sched
                    soak._fault_cache_eviction = orig_ev
                total_s = time.monotonic() - t0
                ev_events = [c for c in report["chaos_log"] if c["fault"] == "cache_eviction"]
                non_ev_events = [c for c in report["chaos_log"] if c["fault"] != "cache_eviction"]
                self.assertGreaterEqual(len(ev_events), 1, report["chaos_log"])
                self.assertLessEqual(len(ev_events), 3, report["chaos_log"])
                self.assertGreater(len(non_ev_events), 0, "cooldown must substitute non-eviction faults")
                self.assertLessEqual(blinded_s[0] / total_s, 0.15,
                                     f"blinded share {blinded_s[0]/total_s:.3f} exceeded 0.15")
                self.assertEqual(report["verdict"], "PASS", report)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_r3_l1_evaluate_soak_fails_closed_on_zero_replay_and_malformed_by_kind(self):
        """Regression for R3-L1: cache_hits>0 with 0 replay checks and non-dict replay_by_kind must FAIL closed."""
        base = dict(
            fatal_errors=0, unexpected_restarts=0, stuck_slots=0, lease_mismatches=0,
            http_500_count=0, healthy_errors=0, chaos_failures=0, zero_cache_failures=0,
            rss_slope_mib_per_hour=0.2, min_mem_available_mib=32768.0, canary_drifts=0,
            shutdown_failures=0, worker_exceptions=0, healthy_turns=20,
            telemetry_samples=5, canary_probes=2, cache_hits=10,
        )
        res_zero = soak.evaluate_soak(dict(base, replay_hits=0, replay_misses=0))
        self.assertEqual(res_zero["verdict"], "FAIL", res_zero)
        self.assertTrue(any(f["metric"] == "replay_hit_rate" for f in res_zero["failures"]))

        res_none_val = soak.evaluate_soak(dict(
            base, replay_hits=10, replay_misses=0, replay_by_kind={"long": None},
        ))
        self.assertEqual(res_none_val["verdict"], "FAIL", res_none_val)
        self.assertTrue(any(f["metric"] == "replay_hit_rate_long" for f in res_none_val["failures"]))

        res_bad_map = soak.evaluate_soak(dict(
            base, replay_hits=10, replay_misses=0, replay_by_kind="not-a-dict",
        ))
        self.assertEqual(res_bad_map["verdict"], "FAIL", res_bad_map)
        self.assertTrue(any(f["metric"] == "replay_hit_rate" for f in res_bad_map["failures"]))

    def test_tree_rss_breakdown_and_rss_anon_slope_per_segment_ignores_mmap_and_restart(self):
        """Regression for v0.43.1 Seg 2: gate on RssAnon per post-warmup segment, never bridging planned_restart."""
        import os
        import swarm_soak_lib as lib

        self.assertEqual(
            lib.tree_rss_breakdown_mib(None),
            {"rss_mib": None, "rss_anon_mib": None, "rss_file_mib": None,
             "rss_shmem_mib": None, "rss_heap_mib": None},
        )
        # R1-L1: bool and non-positive PIDs must be rejected (never read PID 1).
        for bad_pid in (True, False, 0, -1, "1"):
            self.assertEqual(
                lib.tree_rss_breakdown_mib(bad_pid),
                {"rss_mib": None, "rss_anon_mib": None, "rss_file_mib": None,
                 "rss_shmem_mib": None, "rss_heap_mib": None},
            )
        cur = lib.tree_rss_breakdown_mib(os.getpid())
        self.assertIsNotNone(cur["rss_mib"])
        self.assertIsNotNone(cur["rss_anon_mib"])
        self.assertIsNotNone(cur["rss_file_mib"])
        self.assertIsNotNone(cur["rss_shmem_mib"])
        self.assertIsNotNone(cur["rss_heap_mib"])
        self.assertGreater(cur["rss_mib"], 0.0)
        self.assertGreater(cur["rss_anon_mib"], 0.0)

        # Simulate Seg 2: 8h soak with planned_restart at 4.0h; VmRSS/RssFile climbs +250 MiB/h from
        # CRUCIBLE_PLE_HOST=1 mmap page-ins while RssAnon stays flat (~450 MiB) in both segments.
        samples = []
        for m in range(0, 240, 5):  # seg 0: 0h..3.92h
            h = m / 60.0
            file_mib = 1000.0 + 2400.0 * h
            anon_mib = 450.0 + 0.1 * h
            samples.append(dict(
                elapsed_s=m * 60.0, restart_epoch=0, server_pid=1001,
                rss_mib=round(anon_mib + file_mib, 2), rss_anon_mib=round(anon_mib, 2),
                rss_file_mib=round(file_mib, 2),
            ))
        for m in range(245, 485, 5):  # seg 1: 4.08h..8.00h (restart drop + warm page-cache ramp)
            h = (m - 245) / 60.0
            file_mib = 9500.0 + 400.0 * h
            anon_mib = 440.0 + 0.2 * h
            samples.append(dict(
                elapsed_s=m * 60.0, restart_epoch=1, server_pid=1002,
                rss_mib=round(anon_mib + file_mib, 2), rss_anon_mib=round(anon_mib, 2),
                rss_file_mib=round(file_mib, 2),
            ))
        anon_slope = soak.rss_slope_mib_per_hour(samples, start_elapsed_s=7200.0)
        total_slope = soak.rss_slope_mib_per_hour(samples, start_elapsed_s=7200.0, metric_key="rss_mib")
        self.assertIsNotNone(anon_slope)
        self.assertLessEqual(anon_slope, 0.5)
        self.assertGreater(total_slope, 100.0)

        # A real +5.0 MiB/h RssAnon leak in seg 1 must NOT be masked by a -500 MiB drop across planned_restart!
        leaking = []
        for m in range(0, 240, 5):
            leaking.append(dict(elapsed_s=m * 60.0, restart_epoch=0, server_pid=2001,
                                rss_anon_mib=950.0, rss_mib=950.0))
        for m in range(245, 485, 5):
            h = (m - 245) / 60.0
            leaking.append(dict(elapsed_s=m * 60.0, restart_epoch=1, server_pid=2002,
                                rss_anon_mib=round(450.0 + 5.0 * h, 2), rss_mib=round(450.0 + 5.0 * h, 2)))
        leak_slope = soak.rss_slope_mib_per_hour(leaking, start_elapsed_s=7200.0)
        self.assertIsNotNone(leak_slope)
        self.assertAlmostEqual(leak_slope, 5.0, places=2)

        # evaluate_soak gates on rss_anon_slope_mib_per_hour when present (ignores high VmRSS mmap slope).
        base = dict(
            fatal_errors=0, unexpected_restarts=0, stuck_slots=0, lease_mismatches=0,
            http_500_count=0, healthy_errors=0, chaos_failures=0, zero_cache_failures=0,
            rss_slope_mib_per_hour=0.2, rss_anon_slope_mib_per_hour=0.2,
            rss_total_slope_mib_per_hour=230.0,
            min_mem_available_mib=32768.0, canary_drifts=0,
            shutdown_failures=0, worker_exceptions=0, healthy_turns=20,
            telemetry_samples=5, canary_probes=2, cache_hits=10, replay_hits=10, replay_misses=0,
        )
        self.assertEqual(soak.evaluate_soak(base)["verdict"], "PASS")
        bad_anon = soak.evaluate_soak(dict(base, rss_anon_slope_mib_per_hour=5.0))
        self.assertEqual(bad_anon["verdict"], "FAIL")
        bad_bool = soak.evaluate_soak(dict(base, rss_anon_slope_mib_per_hour=True))
        self.assertEqual(bad_bool["verdict"], "FAIL")

    def test_append_assistant_reply_marks_outer_whitespace_and_utf8_cut_non_cacheable(self):
        """Regression for v0.43.1 Seg 2 (3 short-worker misses from Qwen4 lstrip/rstrip or UTF-8 cut on finish=length)."""
        turn_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Turn 0"}]
        # Leading whitespace (Qwen4 lstrip), trailing whitespace (Qwen4 rstrip), and UTF-8 replacement char.
        for bad_content in (" Answer.", "\nAnswer.", "Answer. ", "Answer.\n", "Partial\ufffd"):
            msgs, cacheable = soak._append_assistant_reply(
                turn_msgs, dict(content=bad_content, reasoning="", tool_calls=[], finish_reason="length"),
            )
            self.assertFalse(cacheable, f"expected cacheable=False for {bad_content!r}")
            self.assertEqual(msgs[-1]["content"], bad_content)

        # Tool-call reply with outer whitespace in content is also non-cacheable, while empty/trimmed content is cacheable.
        tc = [{"id": "call_ws1", "type": "function", "function": {"name": "tool_0", "arguments": '{"a": 1}'}}]
        msgs_tc_ws, cacheable_tc_ws = soak._append_assistant_reply(
            turn_msgs, dict(content=" Checking.", reasoning="Plan.", tool_calls=tc, finish_reason="tool_calls"),
        )
        self.assertFalse(cacheable_tc_ws)
        self.assertEqual(msgs_tc_ws[-2]["tool_calls"], tc)
        self.assertEqual(msgs_tc_ws[-2]["reasoning_content"], "Plan.")

        msgs_tc_ok, cacheable_tc_ok = soak._append_assistant_reply(
            turn_msgs, dict(content="", reasoning="Plan.", tool_calls=tc, finish_reason="tool_calls"),
        )
        self.assertTrue(cacheable_tc_ok)

        # Clean content with reasoning remains cacheable; truncated UTF-8 in reasoning is non-cacheable.
        msgs_ok, cacheable_ok = soak._append_assistant_reply(
            turn_msgs, dict(content="Answer.", reasoning="Step 1.", tool_calls=[], finish_reason="stop"),
        )
        self.assertTrue(cacheable_ok)
        self.assertEqual(msgs_ok[-1]["reasoning_content"], "Step 1.")
        _, cacheable_r_utf8 = soak._append_assistant_reply(
            turn_msgs, dict(content="Answer.", reasoning="Step\ufffd", tool_calls=[], finish_reason="stop"),
        )
        self.assertFalse(cacheable_r_utf8)

    def test_seg2_r1_h1_global_and_long_only_whitespace_regression_fails_soak(self):
        """Regression for Seg 2 R1-H1: unbounded outer-whitespace skips must never mask broken cache."""
        class LeadingNewlineCacheBrokenHandler(_FakeSwarmHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                is_canary = any("CANARY_PROBE" in str(m.get("content", "")) for m in msgs)
                if not body.get("stream", False):
                    self._send_json(200, {
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "CANARY_OK_42"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 32, "completion_tokens": 4,
                                  "prompt_tokens_details": {"cached_tokens": 0}},
                    })
                    return
                mode = self.server.state["ws_mode"]
                is_long = bool(body.get("tools"))
                prompt_tokens = max(48, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
                if mode == "global" or (mode == "long_only" and is_long):
                    content = "\nBroken leading newline answer."
                    cached_tokens = 0
                else:
                    content = "Clean short answer."
                    cached_tokens = prompt_tokens - 8 if (not is_canary and len(msgs) > 2) else 0
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                chunks = [
                    {"choices": [{"delta": {"content": content}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 6,
                                              "prompt_tokens_details": {"cached_tokens": cached_tokens}}},
                ]
                for chunk in chunks:
                    self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        for mode in ("global", "long_only"):
            srv = _ThreadingHTTPServer(("127.0.0.1", 0), LeadingNewlineCacheBrokenHandler)
            srv.state = dict(lock=threading.Lock(), busy=0, requests=0, disconnects=0,
                             prefix_cache={}, canary_calls=0, canary_drift_after=None, ws_mode=mode)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = soak.SwarmConfig(
                        url=f"http://127.0.0.1:{port}",
                        output=Path(tmp) / f"r1_h1_{mode}.json",
                        telemetry_path=Path(tmp) / f"r1_h1_{mode}.jsonl",
                        duration_s=0.7,
                        long_workers=1,
                        short_workers=1,
                        vision_workers=0,
                        chaos_interval_s=10.0,
                        telemetry_interval_s=0.2,
                        canary_interval_s=10.0,
                        scale=0.01,
                        mem_floor_mib=0.0,
                        allow_day_window=True,
                    )
                    report = soak.run_swarm(cfg)
                    self.assertGreaterEqual(report["summary"]["non_cacheable_replies"], 20, report)
                    self.assertEqual(report["verdict"], "FAIL", f"{mode} whitespace regression passed: {report}")
                    self.assertTrue(
                        any("non_cacheable" in f["metric"] or "replay" in f["metric"] for f in report["failures"]),
                        report["failures"],
                    )
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=5)

    def test_seg2_r1_h2_h3_m1_corrupt_rss_timestamps_fallback_and_managed_fail_closed(self):
        """Regressions for Seg 2 R1-H2, R1-H3, and R1-M1."""
        # R1-H2: one pre-warmup or NaN/bool rss_anon_mib must NOT disable fallback to a +50 MiB/h rss_mib leak.
        partial_anon = [
            dict(elapsed_s=60.0, rss_anon_mib=450.0, rss_mib=1000.0),
            dict(elapsed_s=7200.0, rss_anon_mib=None, rss_mib=1000.0),
            dict(elapsed_s=10800.0, rss_anon_mib=None, rss_mib=1050.0),
            dict(elapsed_s=14400.0, rss_anon_mib=None, rss_mib=1100.0),
        ]
        self.assertAlmostEqual(soak.rss_slope_mib_per_hour(partial_anon, start_elapsed_s=7200.0), 50.0, places=2)

        nan_anon = [
            dict(elapsed_s=7200.0, rss_anon_mib=float("nan"), rss_mib=1000.0),
            dict(elapsed_s=10800.0, rss_anon_mib=True, rss_mib=1050.0),
            dict(elapsed_s=14400.0, rss_anon_mib=None, rss_mib=1100.0),
        ]
        self.assertAlmostEqual(soak.rss_slope_mib_per_hour(nan_anon, start_elapsed_s=7200.0), 50.0, places=2)

        # R1-H3: NaN/inf/None/bool elapsed_s must be skipped cleanly and never hide a +50 MiB/h seg1 leak.
        corrupt_ts = [
            dict(elapsed_s=0.0, restart_epoch=0, server_pid=10, rss_anon_mib=400.0),
            dict(elapsed_s=7200.0, restart_epoch=0, server_pid=10, rss_anon_mib=400.0),
            dict(elapsed_s=10800.0, restart_epoch=0, server_pid=10, rss_anon_mib=400.0),
            # Seg 1 starts with NaN, None, bool, inf elapsed_s before valid leaking points.
            dict(elapsed_s=float("nan"), restart_epoch=1, server_pid=20, rss_anon_mib=400.0),
            dict(elapsed_s=None, restart_epoch=1, server_pid=20, rss_anon_mib=400.0),
            dict(elapsed_s=True, restart_epoch=1, server_pid=20, rss_anon_mib=400.0),
            dict(elapsed_s=float("inf"), restart_epoch=1, server_pid=20, rss_anon_mib=400.0),
            dict(elapsed_s=14400.0, restart_epoch=1, server_pid=20, rss_anon_mib=400.0),
            dict(elapsed_s=21600.0, restart_epoch=1, server_pid=20, rss_anon_mib=500.0),
            dict(elapsed_s=25200.0, restart_epoch=1, server_pid=20, rss_anon_mib=550.0),
            dict(elapsed_s=28800.0, restart_epoch=1, server_pid=20, rss_anon_mib=600.0),
        ]
        self.assertAlmostEqual(soak.rss_slope_mib_per_hour(corrupt_ts, start_elapsed_s=7200.0), 50.0, places=2)

        # R1-M1: managed long soak with slope=None (rss_slope_required=True) must FAIL closed.
        base = dict(
            fatal_errors=0, unexpected_restarts=0, stuck_slots=0, lease_mismatches=0,
            http_500_count=0, healthy_errors=0, chaos_failures=0, zero_cache_failures=0,
            rss_slope_mib_per_hour=None, rss_anon_slope_mib_per_hour=None,
            rss_heap_slope_mib_per_hour=None, rss_slope_required=True,
            min_mem_available_mib=32768.0, canary_drifts=0,
            shutdown_failures=0, worker_exceptions=0, healthy_turns=20,
            telemetry_samples=5, canary_probes=2, cache_hits=10, replay_hits=10, replay_misses=0,
        )
        res_missing_slope = soak.evaluate_soak(base)
        self.assertEqual(res_missing_slope["verdict"], "FAIL", res_missing_slope)
        self.assertTrue(any("rss" in f["metric"] for f in res_missing_slope["failures"]))

        # R1-M1: RssShmem leak (captured in rss_heap_mib = RssAnon + RssShmem) is caught even if RssAnon is flat.
        shmem_leak = [
            dict(elapsed_s=0.0, rss_anon_mib=400.0, rss_shmem_mib=0.0, rss_heap_mib=400.0, rss_mib=400.0),
            dict(elapsed_s=7200.0, rss_anon_mib=400.0, rss_shmem_mib=0.0, rss_heap_mib=400.0, rss_mib=400.0),
            dict(elapsed_s=10800.0, rss_anon_mib=400.0, rss_shmem_mib=10.0, rss_heap_mib=410.0, rss_mib=410.0),
            dict(elapsed_s=14400.0, rss_anon_mib=400.0, rss_shmem_mib=20.0, rss_heap_mib=420.0, rss_mib=420.0),
        ]
        self.assertAlmostEqual(soak.rss_slope_mib_per_hour(shmem_leak, start_elapsed_s=7200.0), 10.0, places=2)

    def _write_fake_slow_managed_server(self, fake_tree: Path, pid_file: Path, helper_pid_file: Path,
                                        slow_marker: Path, *, ignore_sigterm: bool = False):
        (fake_tree / "build").mkdir(parents=True, exist_ok=True)
        fake_bin = fake_tree / "build" / "crucible"
        sig_setup = (
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            if ignore_sigterm else
            "def _on_term(*_a):\n"
            "  try:\n"
            "    helper.terminate()\n"
            "  except OSError:\n"
            "    pass\n"
            "  os._exit(0)\n"
            "signal.signal(signal.SIGTERM, _on_term)\n"
        )
        helper_code = (
            "import signal, time; "
            + ("signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore_sigterm else "")
            + "time.sleep(60)"
        )
        fake_bin.write_text(
            f"#!{sys.executable}\n"
            "import http.server, json, os, signal, subprocess, sys, threading, time\n"
            "from pathlib import Path\n"
            f"helper = subprocess.Popen([sys.executable, '-c', {helper_code!r}])\n"
            f"Path({str(helper_pid_file)!r}).write_text(str(helper.pid))\n"
            f"Path({str(pid_file)!r}).write_text(f'{{os.getpid()}} {{os.getpgid(0)}} {{os.getsid(0)}}')\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "post_count = 0\n"
            "post_lock = threading.Lock()\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "  def log_message(self, *a): pass\n"
            "  def do_GET(self):\n"
            "    b = json.dumps({'status':'ok','busy_sessions':0,'data':[{'id':'m'}]}).encode()\n"
            "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
            "  def do_POST(self):\n"
            "    global post_count\n"
            "    raw = self.rfile.read(int(self.headers.get('Content-Length','0')))\n"
            "    req = json.loads(raw.decode('utf-8'))\n"
            "    with post_lock:\n"
            "      post_count += 1\n"
            "      idx = post_count\n"
            "    if req.get('stream'):\n"
            f"      Path({str(slow_marker)!r}).write_text(str(idx))\n"
            "      time.sleep(20.0)\n"
            "    b = json.dumps({'choices':[{'message':{'content':'OK'}}],'usage':{'prompt_tokens':10,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':0}}}).encode()\n"
            "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
            "class S(http.server.ThreadingHTTPServer):\n"
            "  allow_reuse_address = True\n"
            "srv = S(('127.0.0.1', port), H)\n"
            + sig_setup +
            "srv.serve_forever()\n"
        )
        fake_bin.chmod(0o755)
        return fake_bin

    @staticmethod
    def _wait_pid_gone(pid: int, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                stat = Path(f"/proc/{pid}/stat").read_text()
                state = stat.rsplit(")", 1)[1].split()[0]
                if state in ("Z", "X"):
                    return True
            except OSError:
                return True
            time.sleep(0.03)
        return False

    def test_preemption_sigterm_sigterm_ignore_and_sigkill_pdeathsig_no_orphans(self):
        # Seg 3 preemption regression: SIGTERM (graceful + SIGTERM-ignoring server) and instant SIGKILL
        # (via Linux PR_SET_PDEATHSIG) must terminate the managed server and helper in < 3.0s with 0 orphans,
        # even while active workers are blocked in slow 20s requests.
        import os
        import signal
        import socket
        import subprocess

        scenarios = [
            ("sigterm_graceful", False, signal.SIGTERM),
            ("sigterm_ignores_escalates_sigkill", True, signal.SIGTERM),
        ]
        if sys.platform.startswith("linux"):
            scenarios.append(("sigkill_pdeathsig", False, signal.SIGKILL))
            # R1-H3: PR_SET_PDEATHSIG(SIGKILL) must kill even a SIGTERM-ignoring server on driver SIGKILL.
            scenarios.append(("sigkill_pdeathsig_ignores_sigterm", True, signal.SIGKILL))

        for label, ignore_term, sig in scenarios:
            with self.subTest(scenario=label), tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                pid_file = tmp_p / "managed.pid"
                helper_pid_file = tmp_p / "helper.pid"
                slow_marker = tmp_p / "slow.started"
                fake_tree = tmp_p / "tree"
                self._write_fake_slow_managed_server(
                    fake_tree, pid_file, helper_pid_file, slow_marker, ignore_sigterm=ignore_term,
                )
                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    port = s.getsockname()[1]
                driver = subprocess.Popen(
                    [sys.executable, str(Path(soak.__file__)), str(tmp_p / "out.json"),
                     "--tree", str(fake_tree), "--engine", "/bin/true", "--checkpoint", str(tmp_p),
                     "--port", str(port), "--server-args", "", "--duration-seconds", "60",
                     "--long-workers", "1", "--short-workers", "1", "--vision-workers", "0",
                     "--scale", "0.01", "--telemetry-interval-s", "0.5", "--allow-day-window"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                managed_pid = helper_pid = None
                try:
                    deadline = time.monotonic() + 10.0
                    while not slow_marker.is_file() and time.monotonic() < deadline:
                        self.assertIsNone(driver.poll(), f"{label}: driver exited early")
                        time.sleep(0.05)
                    self.assertTrue(slow_marker.is_file(), f"{label}: slow worker request did not start")
                    managed_pid, managed_pgid, managed_sid = map(int, pid_file.read_text().split())
                    helper_pid = int(helper_pid_file.read_text().strip())
                    driver_sid = os.getsid(driver.pid)
                    # Managed server must have its own PGID (for killpg) while staying in driver's session (for gpu-run).
                    self.assertEqual(managed_pgid, managed_pid, f"{label}: server should lead its own process group")
                    self.assertEqual(managed_sid, driver_sid, f"{label}: server must stay in caller session")

                    t0 = time.monotonic()
                    driver.send_signal(sig)
                    rc = driver.wait(timeout=3.0)
                    srv_dead = self._wait_pid_gone(managed_pid, max(0.05, 3.0 - (time.monotonic() - t0)))
                    hlp_dead = (
                        self._wait_pid_gone(helper_pid, max(0.05, 3.0 - (time.monotonic() - t0)))
                        if sig == signal.SIGTERM else True
                    )
                    elapsed = time.monotonic() - t0
                    self.assertTrue(srv_dead, f"{label}: managed server pid={managed_pid} orphaned after {elapsed:.2f}s")
                    if sig == signal.SIGTERM:
                        self.assertTrue(hlp_dead, f"{label}: helper pid={helper_pid} orphaned after {elapsed:.2f}s")
                        self.assertEqual(rc, 128 + int(signal.SIGTERM), f"{label}: expected rc=143, got {rc}")
                    self.assertLess(elapsed, 3.0, f"{label}: preemption cleanup took {elapsed:.2f}s >= 3.0s")
                finally:
                    if driver.poll() is None:
                        driver.kill()
                        driver.wait(timeout=5)
                    for pipe in (driver.stdout, driver.stderr):
                        if pipe is not None:
                            pipe.close()
                    for p in (managed_pid, helper_pid):
                        if p is not None:
                            try:
                                os.kill(p, signal.SIGKILL)
                            except OSError:
                                pass

    def test_planned_restart_from_chaos_thread_survives_normal_exit_and_honors_pdeathsig(self):
        # Linux PR_SET_PDEATHSIG fires when the spawning thread exits: spawning Server #2 on chaos_thread
        # must NOT kill Server #2 when chaos_thread joins at normal end-of-soak, and SIGKILL after
        # planned_restart must still kill Server #2 via PR_SET_PDEATHSIG.
        import os
        import signal
        import socket
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pids_log = tmp_p / "pids.log"
            fake_tree = tmp_p / "tree"
            (fake_tree / "build").mkdir(parents=True)
            fake_bin = fake_tree / "build" / "crucible"
            fake_bin.write_text(
                f"#!{sys.executable}\n"
                "import http.server, json, os, signal, sys\n"
                "from pathlib import Path\n"
                f"with open({str(pids_log)!r}, 'a') as f: f.write(f'{{os.getpid()}}\\n')\n"
                "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "  def log_message(self, *a): pass\n"
                "  def do_GET(self):\n"
                "    b = json.dumps({'status':'ok','busy_sessions':0,'data':[{'id':'m'}]}).encode()\n"
                "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "  def do_POST(self):\n"
                "    raw = self.rfile.read(int(self.headers.get('Content-Length','0')))\n"
                "    try:\n"
                "      req = json.loads(raw.decode('utf-8'))\n"
                "    except ValueError:\n"
                "      b = b'{\"error\":\"bad json\"}'\n"
                "      self.send_response(400); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "      return\n"
                "    if (not isinstance(req, dict) or not isinstance(req.get('messages'), list) or not req['messages'] or\n"
                "        (isinstance(req.get('max_tokens'), int) and req['max_tokens'] <= 0) or\n"
                "        b'\"[invalid\"' in raw or len(raw) > 20000):\n"
                "      b = b'{\"error\":\"bad req\"}'\n"
                "      self.send_response(400); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "      return\n"
                "    pt = max(20, len(raw) // 4)\n"
                "    if req.get('stream'):\n"
                "      self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()\n"
                "      c = {'choices':[{'index':0,'delta':{'content':'OK'},'finish_reason':'stop'}],'usage':{'prompt_tokens':pt,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':pt}}}\n"
                "      self.wfile.write(('data: ' + json.dumps(c) + '\\n\\ndata: [DONE]\\n\\n').encode()); self.wfile.flush()\n"
                "      return\n"
                "    b = json.dumps({'choices':[{'message':{'content':'OK'}}],'usage':{'prompt_tokens':pt,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':0}}}).encode()\n"
                "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "class S(http.server.ThreadingHTTPServer):\n"
                "  allow_reuse_address = True\n"
                "srv = S(('127.0.0.1', port), H)\n"
                "signal.signal(signal.SIGTERM, lambda *a: os._exit(0))\n"
                "srv.serve_forever()\n"
            )
            fake_bin.chmod(0o755)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            # Part 1: Normal completion after planned_restart must PASS (Server #2 stays alive until manager.stop).
            out_path = tmp_p / "out1.json"
            cfg = soak.SwarmConfig(
                output=out_path, tree=fake_tree, engine=Path("/bin/true"), checkpoint=tmp_p,
                port=port, server_args="", duration_s=1.8, long_workers=1, short_workers=0,
                vision_workers=0, chaos_interval_s=0.2, telemetry_interval_s=0.3,
                canary_interval_s=60.0, restart_at_s=(0.4,), mem_floor_mib=0.0,
                scale=0.01, allow_day_window=True,
            )
            rep = soak.run_swarm(cfg)
            self.assertEqual(rep["summary"]["fatal_errors"], 0, rep)
            self.assertEqual(rep["summary"]["shutdown_failures"], 0, rep)
            self.assertEqual(rep["verdict"], "PASS", rep)
            seen_pids = [int(x) for x in pids_log.read_text().splitlines() if x.strip()]
            self.assertGreaterEqual(len(seen_pids), 2, "planned_restart must have spawned Server #2")

            # Part 2: SIGKILL after planned_restart on Linux must still kill Server #2 via PR_SET_PDEATHSIG.
            if sys.platform.startswith("linux"):
                pids_log.write_text("")
                driver = subprocess.Popen(
                    [sys.executable, str(Path(soak.__file__)), str(tmp_p / "out2.json"),
                     "--tree", str(fake_tree), "--engine", "/bin/true", "--checkpoint", str(tmp_p),
                     "--port", str(port), "--server-args", "", "--duration-seconds", "30",
                     "--long-workers", "1", "--short-workers", "0", "--vision-workers", "0",
                     "--chaos-interval-s", "0.2", "--restart-at-hours", "0.0001",
                     "--scale", "0.01", "--telemetry-interval-s", "0.3", "--allow-day-window"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                srv2_pid = None
                try:
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline:
                        lines = [x for x in pids_log.read_text().splitlines() if x.strip()]
                        if len(lines) >= 2:
                            srv2_pid = int(lines[-1])
                            break
                        time.sleep(0.05)
                    self.assertIsNotNone(srv2_pid, "planned_restart did not spawn Server #2 in subprocess")
                    t0 = time.monotonic()
                    driver.kill()
                    driver.wait(timeout=3.0)
                    self.assertTrue(self._wait_pid_gone(srv2_pid, 3.0),
                                    f"Server #2 pid={srv2_pid} survived driver SIGKILL after planned_restart")
                    self.assertLess(time.monotonic() - t0, 3.0)
                finally:
                    if driver.poll() is None:
                        driver.kill()
                        driver.wait(timeout=5)
                    for pipe in (driver.stdout, driver.stderr):
                        if pipe is not None:
                            pipe.close()
                    if srv2_pid is not None:
                        try:
                            os.kill(srv2_pid, signal.SIGKILL)
                        except OSError:
                            pass

    def test_preemption_r1_c1_sigterm_while_holding_stop_ev_lock_never_deadlocks(self):
        # R1-C1: real SIGTERM arriving while main thread holds stop_ev._cond._lock inside stop_ev.wait()
        # must never self-deadlock; self-pipe signal relay must wake main thread and stop managed server.
        import os
        import signal
        import subprocess

        probe_code = (
            "import os, signal, sys, threading, time\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import swarm_soak as soak\n"
            "for trial in range(10):\n"
            "  stop_ev = threading.Event()\n"
            "  preempt_ev = threading.Event()\n"
            "  got = []\n"
            "  relay = soak._SignalRelay(stop_ev, preempt_ev, on_signal=lambda s: got.append(s))\n"
            "  relay.start()\n"
            "  try:\n"
            "    def bombard():\n"
            "      for _ in range(40):\n"
            "        if stop_ev.is_set(): break\n"
            "        os.kill(os.getpid(), signal.SIGTERM)\n"
            "        time.sleep(0.0005)\n"
            "    t = threading.Thread(target=bombard, daemon=True)\n"
            "    t.start()\n"
            "    deadline = time.monotonic() + 2.0\n"
            "    while not stop_ev.is_set() and time.monotonic() < deadline:\n"
            "      stop_ev.wait(0.00001)\n"
            "    t.join(timeout=1.0)\n"
            "    assert stop_ev.is_set() and preempt_ev.is_set(), f'trial {trial} missed signal'\n"
            "    assert relay.signal_num == int(signal.SIGTERM), f'trial {trial} bad signum {relay.signal_num}'\n"
            "  finally:\n"
            "    relay.close()\n"
            "print('OK_10_OF_10')\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", probe_code, str(Path(soak.__file__).resolve().parent)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10.0,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout!r} stderr={res.stderr!r}")
        self.assertIn("OK_10_OF_10", res.stdout)

    def test_preemption_r1_h1_surviving_pgid_helper_killed_when_leader_exits_on_sigterm(self):
        # R1-H1: when server exits quickly via os._exit(0) on SIGTERM while a helper in the same PGID
        # ignores SIGTERM, cleanup must NOT skip os.killpg(SIGKILL) and must record shutdown_failures >= 1.
        import os
        import signal
        import socket
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            pid_file = tmp_p / "managed.pid"
            helper_pid_file = tmp_p / "helper.pid"
            fake_tree = tmp_p / "tree"
            (fake_tree / "build").mkdir(parents=True)
            fake_bin = fake_tree / "build" / "crucible"
            fake_bin.write_text(
                f"#!{sys.executable}\n"
                "import http.server, json, os, signal, subprocess, sys\n"
                "from pathlib import Path\n"
                "helper = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                f"Path({str(helper_pid_file)!r}).write_text(str(helper.pid))\n"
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
                "class S(http.server.ThreadingHTTPServer):\n"
                "  allow_reuse_address = True\n"
                "srv = S(('127.0.0.1', port), H)\n"
                "signal.signal(signal.SIGTERM, lambda *a: os._exit(0))\n"
                "srv.serve_forever()\n"
            )
            fake_bin.chmod(0o755)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            out_path = tmp_p / "out.json"
            driver = subprocess.Popen(
                [sys.executable, str(Path(soak.__file__)), str(out_path),
                 "--tree", str(fake_tree), "--engine", "/bin/true", "--checkpoint", str(tmp_p),
                 "--port", str(port), "--server-args", "", "--duration-seconds", "30",
                 "--long-workers", "0", "--short-workers", "0", "--vision-workers", "0",
                 "--mem-floor-mib", "0", "--telemetry-interval-s", "0.2", "--allow-day-window"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            managed_pid = helper_pid = None
            try:
                deadline = time.monotonic() + 10.0
                while (not pid_file.is_file() or not helper_pid_file.is_file()) and time.monotonic() < deadline:
                    time.sleep(0.05)
                managed_pid = int(pid_file.read_text().strip())
                helper_pid = int(helper_pid_file.read_text().strip())
                time.sleep(0.3)
                t0 = time.monotonic()
                driver.send_signal(signal.SIGTERM)
                rc = driver.wait(timeout=4.0)
                elapsed = time.monotonic() - t0
                self.assertEqual(rc, 143, f"expected rc=143 on SIGTERM, got {rc}")
                self.assertTrue(self._wait_pid_gone(managed_pid, 1.0), "server still alive")
                self.assertTrue(self._wait_pid_gone(helper_pid, 1.0),
                                f"helper pid={helper_pid} in server PGID orphaned after leader exited on SIGTERM")
                self.assertLess(elapsed, 3.2, f"preemption cleanup took {elapsed:.2f}s")
                rep = json.loads(out_path.read_text())
                self.assertEqual(rep["verdict"], "PREEMPTED", rep)
                self.assertTrue(rep["stopped_by_signal"], rep)
                self.assertEqual(rep["signal_num"], int(signal.SIGTERM), rep)
                self.assertGreaterEqual(rep["summary"]["shutdown_failures"], 1, rep)
            finally:
                if driver.poll() is None:
                    driver.kill()
                    driver.wait(timeout=5)
                for p in (managed_pid, helper_pid):
                    if p is not None:
                        try:
                            os.kill(p, signal.SIGKILL)
                        except OSError:
                            pass

    def test_preemption_r1_h2_and_r1_m1_exit_codes_verdict_and_mid_sse_no_false_errors(self):
        # R1-H2: SIGTERM/SIGINT on a healthy soak must never emit verdict=PASS or rc=0; must emit
        # verdict=PREEMPTED and rc=128+signum (143/130).
        # R1-M1: mid-SSE preemption must not record false healthy_errors or canary_drifts.
        import os
        import signal
        import socket
        import subprocess

        for sig, expected_rc in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
            with self.subTest(sig=sig.name), tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                chunk_marker = tmp_p / "chunk.sent"
                fake_tree = tmp_p / "tree"
                (fake_tree / "build").mkdir(parents=True)
                fake_bin = fake_tree / "build" / "crucible"
                fake_bin.write_text(
                    f"#!{sys.executable}\n"
                    "import http.server, json, os, signal, sys, time\n"
                    "from pathlib import Path\n"
                    "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                    "turns = 0\n"
                    "class H(http.server.BaseHTTPRequestHandler):\n"
                    "  def log_message(self, *a): pass\n"
                    "  def do_GET(self):\n"
                    "    b = json.dumps({'status':'ok','busy_sessions':0,'data':[{'id':'m'}]}).encode()\n"
                    "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                    "  def do_POST(self):\n"
                    "    global turns\n"
                    "    raw = self.rfile.read(int(self.headers.get('Content-Length','0')))\n"
                    "    req = json.loads(raw.decode('utf-8'))\n"
                    "    if req.get('stream'):\n"
                    "      turns += 1\n"
                    "      self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()\n"
                    "      c = {'choices':[{'index':0,'delta':{'content':'OK'},'finish_reason':None}]}\n"
                    "      self.wfile.write(('data: ' + json.dumps(c) + '\\n\\n').encode()); self.wfile.flush()\n"
                    "      if turns >= 2:\n"
                    f"        Path({str(chunk_marker)!r}).write_text('1')\n"
                    "        time.sleep(20.0)\n"
                    "      done_c = {'choices':[{'index':0,'delta':{'content':'!'},'finish_reason':'stop'}],'usage':{'prompt_tokens':20,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':20}}}\n"
                    "      self.wfile.write(('data: ' + json.dumps(done_c) + '\\n\\ndata: [DONE]\\n\\n').encode()); self.wfile.flush()\n"
                    "      return\n"
                    "    b = json.dumps({'choices':[{'message':{'content':'OK'}}],'usage':{'prompt_tokens':10,'completion_tokens':2,'prompt_tokens_details':{'cached_tokens':0}}}).encode()\n"
                    "    self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                    "class S(http.server.ThreadingHTTPServer):\n"
                    "  allow_reuse_address = True\n"
                    "srv = S(('127.0.0.1', port), H)\n"
                    "signal.signal(signal.SIGTERM, lambda *a: os._exit(0))\n"
                    "srv.serve_forever()\n"
                )
                fake_bin.chmod(0o755)
                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    port = s.getsockname()[1]
                out_path = tmp_p / "out.json"
                driver = subprocess.Popen(
                    [sys.executable, str(Path(soak.__file__)), str(out_path),
                     "--tree", str(fake_tree), "--engine", "/bin/true", "--checkpoint", str(tmp_p),
                     "--port", str(port), "--server-args", "", "--duration-seconds", "60",
                     "--long-workers", "1", "--short-workers", "0", "--vision-workers", "0",
                     "--scale", "0.01", "--mem-floor-mib", "0", "--telemetry-interval-s", "0.2",
                     "--allow-day-window"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                try:
                    deadline = time.monotonic() + 10.0
                    while not chunk_marker.is_file() and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertTrue(chunk_marker.is_file(), "mid-SSE chunk did not start")
                    time.sleep(0.1)
                    driver.send_signal(sig)
                    rc = driver.wait(timeout=3.0)
                    self.assertEqual(rc, expected_rc, f"{sig.name}: expected rc={expected_rc}, got {rc}")
                    rep = json.loads(out_path.read_text())
                    self.assertEqual(rep["verdict"], "PREEMPTED", rep)
                    self.assertTrue(rep["stopped_by_signal"], rep)
                    self.assertEqual(rep["signal_num"], int(sig), rep)
                    self.assertEqual(rep["summary"]["healthy_errors"], 0, rep)
                    self.assertEqual(rep["summary"]["canary_drifts"], 0, rep)
                finally:
                    if driver.poll() is None:
                        driver.kill()
                        driver.wait(timeout=5)

        # R1-M1 direct unit check: run_canary during preemption must not record canary_drifts.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = soak.SwarmConfig(output=Path(tmp) / "out.json", url="http://127.0.0.1:1", allow_day_window=True)
            preempt_ev = threading.Event()
            preempt_ev.set()
            mgr = soak._ServerManager(cfg, Path(tmp) / "srv.log", preempt_ev=preempt_ev)
            stats = soak._SwarmStats()
            self.assertIsNone(soak.run_canary(cfg, "m", stats, manager=mgr))
            self.assertEqual(stats.canary_drifts, 0)
            self.assertEqual(stats.canary_probes, 0)


if __name__ == "__main__":
    unittest.main()
