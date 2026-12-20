#!/usr/bin/env python3
"""Exercise the benchmark as a CLI, including each server start and shutdown."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/v1/models"
        self.reply({"data": [{"id": self.server.model}]})

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["cache_control"] == "bypass" and body["return_token_ids"]
        assert body["model"] == self.server.model and body["seed"] == 42
        assert "lookup" not in body and body["temperature"] in (0, 1)
        lookup = self.server.lookup
        fault = os.getenv("FIXTURE_FAULT") if lookup else None
        ids = [1001, 1002, 1003, 1004, 1005, 2]
        if fault == "eos":
            ids[1] = 2
        if fault == "length":
            ids[-1] = 1006
        if fault == "ids" and body["temperature"] == 1:
            ids[2] += 1
        tools = body.get("tools")
        message = {"content": "same text"}
        if tools:
            jobs = [f"archive_monthly_summary_{n:02d}" for n in range(1, 13)]
            if fault == "tool":
                jobs.reverse()
            message["tool_calls"] = [{"function": {"name": tools[0]["function"]["name"],
                                                   "arguments": json.dumps({"jobs": jobs})}}]
        hit = int(bool(lookup and tools))
        accepted = 3 if fault == "bonus" else 2
        if fault != "missing":
            print(f"spec_stats id=1 lookup={lookup} spec={body['spec']} generated=6 proposed=3 accepted={accepted} steps=2 "
                  f"lookup_probes={2 if lookup else 0} lookup_steps={hit} lookup_proposed={2*hit} "
                  f"lookup_accepted={hit} rows=1,1,1,0,0,0,0,0", file=sys.stderr, flush=True)
        self.reply({"choices": [{"token_ids": ids, "message": message,
                                "finish_reason": "length" if fault == "length" else "tool_calls" if tools else "stop"}],
                    "usage": {"completion_tokens": 6, "prompt_tokens": 20},
                    "timings": {"predicted_n": 6, "cache_n": int(fault == "cache"), "draft_n": 3,
                                "draft_n_accepted": accepted, "draft_rounds": 2, "predicted_ms": 102 if fault == "slow" else 100}})

    def reply(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


def serve():
    def arg(name):
        return sys.argv[sys.argv.index(name) + 1]

    assert arg("--streams") == "1" and os.environ["CRUCIBLE_SPEC_STATS"] == "1"
    with HTTPServer((arg("--host"), int(arg("--port"))), Handler) as server:
        server.lookup = int(arg("--lookup"))
        server.model = arg("--model-name")
        server.serve_forever()


class Benchmark(unittest.TestCase):
    def run_cli(self, fault="", *extra):
        root = Path(__file__).resolve().parents[1]
        return subprocess.run([sys.executable, "tools/bench_nano_lookup_p1.py", ".", "--server", __file__,
                               "--repeats", "1", *extra], cwd=root, env=dict(os.environ, FIXTURE_FAULT=fault),
                              capture_output=True, text=True, timeout=30)

    def test_balanced_and_measured(self):
        run = self.run_cli()
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["cases"]), 12)
        for case in result["cases"]:
            self.assertEqual([row["lookup"] for row in case["runs"]], [0, 7, 7, 0])
            self.assertTrue(case["identical"])
            self.assertEqual(case["delta_pct"], 0)
            b = case["runs"][1]
            self.assertAlmostEqual(b["tokens_per_pass"], 5/3)  # Exclude the prefill draw. Include R=1.
            self.assertAlmostEqual(b["ms_per_pass"], 100/3)
            self.assertAlmostEqual(b["acceptance"], 2/3)
            self.assertEqual(b["lookup_hit_rate"], 0.5 if case["name"] == "tool" else 0)

    def test_gate_failures(self):
        for fault in ("ids", "slow"):
            with self.subTest(fault=fault):
                run = self.run_cli(fault)
                self.assertEqual(run.returncode, 1, run.stderr)
                self.assertFalse(json.loads(run.stdout)["passed"])

    def test_matched_eos(self):
        run = self.run_cli("bonus")
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_reject_tiny_budget_before_launch(self):
        run = self.run_cli("", "--tokens", "2")
        self.assertEqual(run.returncode, 2)
        self.assertNotIn("Arm 1/4", run.stderr)

    def test_incomplete_measurement(self):
        for fault in ("missing", "cache", "eos", "length", "tool"):
            with self.subTest(fault=fault):
                run = self.run_cli(fault)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertIn("invalid measurement", run.stderr)


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve()
    else:
        unittest.main()
