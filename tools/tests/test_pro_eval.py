"""Compare the synthesis with the actual candidates of the same request."""
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pro_eval as pro


class ProEvalTest(unittest.TestCase):
    def test_oracle_excludes_critique_and_synthesis(self):
        rows = [pro.result("a", "closed", False, True, [False] * 4, 1.0, 2.0),
                pro.result("b", "code", True, False, [False, True, False, False], 2.0, 3.0)]
        report = pro.summary(rows)
        self.assertEqual(report["oracle_pass"], 1)
        self.assertEqual(report["rescued"], 1)
        self.assertEqual(report["lost"], 1)
        self.assertEqual(report["wall_ratio"], 5 / 3)
        with self.assertRaises(ValueError):
            pro.summary(rows + rows)

    def test_capture_and_score_the_same_sampled_branches(self):
        task = {"id": "mcq", "kind": "mcq", "prompt": "Synthetic", "gold": "B"}
        config = {"model": "base", "width": 4, "hard60": pro.HARD60, "seed": 42}
        packet = {"id": "mcq", "config": config}
        trial = {"content": "A", "finish_reason": "stop", "min_win_conf": 3.0}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "receipts.jsonl"
            for arm in ("solo", "pro"):
                text = "A" if arm == "solo" else "B"
                usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3,
                             "crucible_metrics": {"pro_branches": [trial] * 4}}
                raw = [{"usage": usage, "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}]
                with patch.object(pro.client, "exchange", return_value=(raw, None, 1.0)) as call:
                    packet[arm] = pro.collect("unused", task, config, arm, 5)
                    self.assertEqual(call.call_args.args[1]["crucible_metrics"], arm == "pro")
            path.write_text(json.dumps(packet) + "\n")
            report = pro.score(path, [task])["overall"]
            self.assertEqual(report["rescued"], 1)
            self.assertEqual(report["oracle_pass"], 0)
            self.assertEqual(report["pro_pass"], 1)
            packet["pro"]["branches"].pop()
            path.write_text(json.dumps(packet))
            with self.assertRaises(ValueError):
                pro.score(path, [task])

    def test_paired_live_collection_and_offline_replay(self):
        tasks = [{"id": str(i), "kind": "mcq", "prompt": "Synthetic", "gold": "B"} for i in range(2)]
        issued = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *_):
                return None

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                issued.append(req["model"])
                usage = {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}
                if req["crucible_metrics"]:
                    candidate = {"finish_reason": "stop", "min_win_conf": 4.0, "content": "A"}
                    usage["crucible_metrics"] = {"pro_branches": [candidate] * 12}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b": keepalive\n\n")
                content = "B" if req["crucible_metrics"] else "A"
                choice = {"index": 0, "delta": {"content": content}, "finish_reason": "stop"}
                for packet in ({"choices": [choice]}, {"choices": [], "usage": usage}):
                    self.wfile.write(b"data: " + json.dumps(packet).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        with tempfile.TemporaryDirectory() as folder, HTTPServer(("localhost", 0), Endpoint) as server:
            path = Path(folder) / "receipts.jsonl"
            endpoint = f"http://localhost:{server.server_port}/v1/chat/completions"
            args = Namespace(seed=12, width=8, model="base", endpoint=endpoint, timeout=10, receipts=path)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                with patch.dict(os.environ, {"PRIME_API_KEY": ""}):
                    pro.live(args, tasks)
                with self.assertRaises(FileExistsError):
                    pro.live(args, tasks)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(issued, ["base-prime", "base-prime-pro-n8", "base-prime-pro-n8", "base-prime"])
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertNotIn(endpoint, path.read_text())
            self.assertNotIn("Synthetic", path.read_text())
            report = pro.score(path, tasks)
            self.assertEqual(report["overall"]["sample_counts"], {12: 2})
            self.assertEqual(report["domains"]["mcq"]["over_oracle_pp"], 100)

    def test_locked_rounds_and_fork_receipts(self):
        tasks = [{"kind": kind, "id": str(i)} for i in range(20) for kind in pro.DOMAINS]
        self.assertEqual(pro.locked_prefix(tasks, 2), tasks[:6])
        for size in (0, 21, True):
            with self.assertRaises(ValueError):
                pro.locked_prefix(tasks, size)
        with self.assertRaises(ValueError):
            pro.locked_prefix(tasks[1:], 2)
        branch = {"content": "B", "finish_reason": "stop", "min_win_conf": 4.5, "forked": True,
                  "think_moe_top_k": 14, "prompt_tokens": 200, "completion_tokens": 120}
        self.assertEqual(pro.candidate(branch), branch)
        for key, bad in (("forked", 1), ("think_moe_top_k", 11), ("prompt_tokens", 0), ("prompt_tokens", -1),
                         ("completion_tokens", None), ("completion_tokens", False), ("completion_tokens", -1)):
            with self.assertRaises(ValueError):
                pro.candidate({**branch, key: bad})

    def test_immediate_eos_stays_in_the_wave_as_an_empty_answer(self):
        branch = {"content": "", "finish_reason": "stop", "min_win_conf": 0.0, "forked": False,
                  "think_moe_top_k": 12, "prompt_tokens": 3, "completion_tokens": 0}
        self.assertEqual(pro.candidate(branch), branch)
        task = {"kind": "mcq", "id": "synthetic", "gold": "B"}
        reply = {"content": "A", "finish_reason": "stop", "tokens": 8, "wall_s": 1.0}
        packet = {"config": {"width": 4}, "solo": reply, "pro": {**reply, "branches": [branch] * 4}}
        row = pro.grade_row(task, packet)
        self.assertEqual(row["n"], 4)
        self.assertFalse(row["oracle"])
        for arm in ("solo", "pro"):
            with self.assertRaises(ValueError):
                pro.grade_row(task, {**packet, arm: {**packet[arm], "tokens": -1}})

    def test_partial_metadata_cannot_hide_a_negative_count(self):
        with self.assertRaises(ValueError):
            pro.candidate({"content": "A", "finish_reason": "stop", "min_win_conf": 1.0, "completion_tokens": -1})

    def test_paired_budget_is_locked_for_both_arms(self):
        task = {"id": "test", "kind": "closed", "prompt": "Synthetic"}
        config = {"model": "base", "width": 4, "hard60": pro.HARD60, "seed": 42, "max_tokens": 512}
        trial = {"content": "B", "finish_reason": "stop", "min_win_conf": 3.0}
        usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3,
                 "crucible_metrics": {"pro_branches": [trial] * 4}}
        raw = [{"usage": usage, "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}]}]
        for arm in ("pro", "solo"):
            with patch.object(pro.client, "exchange", return_value=(raw, None, 1.0)) as call:
                pro.collect("unused", task, config, arm, 5)
                self.assertEqual(call.call_args.args[1]["max_tokens"], 512)

    def test_invalid_measurements_cannot_enter_the_oracle(self):
        for invalid in (None, True, -1, 0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                pro.result("a", "closed", True, False, [True] * 4, 1.0, invalid)
        for invalid in ({"content": "A", "finish_reason": "tool_calls"}, {}, {"content": None, "finish_reason": "stop"}):
            with self.assertRaises(ValueError):
                pro.answer(invalid)
        for width, count in ((4, 12), (8, 8), (16, 9)):
            with self.assertRaises(ValueError):
                pro.count_ok(width, [False] * count)

    def test_cli_checks_the_digest_and_interleaves_without_an_engine(self):
        tasks = [{"id": str(i), "kind": pro.DOMAINS[i // 20]} for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ids.json"
            raw = json.dumps([task["id"] for task in tasks])
            path.write_text(raw)
            digest = hashlib.sha256(raw.encode()).hexdigest()
            with patch.object(pro, "HARD60", digest), patch.object(pro.panel, "load", return_value=(None, tasks)):
                with patch("sys.stdout", new_callable=io.StringIO) as out:
                    pro.main(["--ids", str(path), "check"])
                    self.assertEqual(json.loads(out.getvalue()), {k: 20 for k in pro.DOMAINS})
                ordered = pro.frozen(Path(tmp), path)
                self.assertEqual([t["kind"] for t in ordered], list(pro.DOMAINS) * 20)
                path.write_text("[]")
                with self.assertRaises(ValueError):
                    pro.frozen(Path(tmp), path)

    def test_invalid_live_options_fail_before_creating_a_file(self):
        common = {"endpoint": "https://example.invalid/v1/chat/completions", "model": "base", "seed": 1, "timeout": 5}
        for field, bad in [("endpoint", "local"), ("model", "model-pro"), ("timeout", -1), ("seed", 2**64)]:
            with self.assertRaises(ValueError):
                pro.live(Namespace(**{**common, field: bad}), [])

    def test_missing_or_nonfinite_confidence_cannot_enter_a_receipt(self):
        trial = {"content": "B", "finish_reason": "stop"}
        for value in (None, True, -1, "3.0", float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                pro.candidate({**trial, "min_win_conf": value})
        self.assertEqual(pro.candidate({**trial, "min_win_conf": 0})["min_win_conf"], 0)

    def test_incomplete_wave_is_not_a_loss(self):
        with self.assertRaises(ValueError):
            pro.result("a", "code", True, False, [True], 1.0, 2.0)
