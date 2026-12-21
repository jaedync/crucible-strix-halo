#!/usr/bin/env python3
"""Compare Nano lookup 0/7 on one GPU, one server at a time. JSON goes to stdout.

Run with the server and Nano plugin built from this revision:
  python3 tools/bench_nano_lookup_p1.py "$CHECKPOINT" > nano.json

A hit means the index supplied a draft, not that the target accepted it.
The pass histogram includes root-only passes, unlike timings.draft_rounds.
Exit 1 means a parity or throughput gate failed. Exit 2 means invalid data.
"""

import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time

HOST = "127.0.0.1"
ORDER = (0, 7, 7, 0)
EOS = 2
JOBS = [f"archive_monthly_summary_{n:02d}" for n in range(1, 13)]
P1 = ("Implement a deterministic Python DAG executor. Each named task has a set of prerequisites, "
      "a duration and an optional failure. Schedule at most k workers. Return the start and finish "
      "times, blocked descendants and a concrete cycle if present. Break ties lexically. "
      "Give the complexity and tests for a diamond, a cycle and simultaneous completions.")
SOURCE = '''def summarize(records):
    totals = {}
    for record in records:
        if not record.get("active", True):
            continue
        group = record["department"]
        if group not in totals:
            totals[group] = {"count": 0, "amount": 0, "names": []}
        totals[group]["count"] += 1
        totals[group]["amount"] += record["amount"]
        totals[group]["names"].append(record["name"])
    for summary in totals.values():
        summary["names"].sort()
    return dict(sorted(totals.items()))
'''
TOOL = {"type": "function", "function": {
    "name": "schedule_batch", "description": "Schedule a list of jobs in order.",
    "parameters": {"type": "object", "required": ["jobs"], "properties": {
        "jobs": {"type": "array", "items": {"type": "string"}}}}}}


def cases(dag):
    prompts = {
        "prose": "Write a 600-word story about a glassblower who hears the sea in a ruined observatory. Avoid refrains.",
        "math": "Derive the expected area of a triangle whose vertices are independent uniform points on a circle of radius 3. Explain each step.",
        "edit": "Rename totals to groups. Return the complete source with no other changes.\n" + SOURCE,
        "refactor": "Extract the sort into a helper. Return the entire revised file. Preserve other lines.\n" + SOURCE,
        "tool": "Call schedule_batch once with these exact jobs in order: " + json.dumps(JOBS),
    }
    for name, prompt in prompts.items():
        for temp in (0, 1):
            yield (name, temp, 3 if temp else 5), prompt
    for spec in (3, 5):
        yield ("p1", 0, spec), dag


def request(key, prompt, model, tokens):
    name, temp, spec = key
    body = dict(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=tokens,
                spec=spec, temperature=temp, seed=42, top_p=1, top_k=0, min_p=0.005 if temp else 0,
                presence_penalty=0, frequency_penalty=0, repetition_penalty=1, cache_control="bypass",
                reasoning_effort="high" if name == "p1" else "low", return_token_ids=True, stream=False)
    if name == "tool":
        body.update(tools=[TOOL], tool_choice="required", parallel_tool_calls=False)
    return body


def http(port, body=None):
    with closing(HTTPConnection(HOST, port, timeout=5 if body is None else 300)) as conn:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP status {response.status}")
        return json.loads(response.read())


def wait_ready(process, port, model):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError(f"server exited during startup ({process.returncode})")
        try:
            models = http(port)["data"]
        except (ConnectionRefusedError, TimeoutError):
            time.sleep(0.2)
            continue
        if not any(item["id"] == model for item in models):
            raise ValueError("unexpected server on the benchmark port")
        return
    raise TimeoutError("server startup exceeded 600 seconds")


@contextmanager
def server(args, lookup):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    model = f"nano-bench-{port}"
    command = [str(args.server.resolve()), "serve", str(args.checkpoint.resolve()), "--host", HOST,
               "--port", str(port), "--model-name", model, "--no-vision", "--streams", "1", "--ctx", "8192",
               "--lookup", str(lookup)]
    env = dict(os.environ, CRUCIBLE_SPEC_STATS="1", CRUCIBLE_EXACT="0")
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, env=env)
        try:
            wait_ready(process, port, model)
            http(port, request(("warm", 0, 5), "Describe a merge sort in Python.", model, 64))
            yield port, model, log.fileno()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def counters(data, lookup, spec):
    lines = [line for line in data.splitlines() if line.startswith(b"spec_stats ")]
    if len(lines) != 1:
        raise ValueError("expected one spec_stats line; check the Nano plugin revision")
    fields = dict(pair.split("=", 1) for pair in lines[0].decode().split()[1:])
    rows = [int(x) for x in fields.pop("rows").split(",")]
    c = {k: int(v) for k, v in fields.items()}
    passes = sum(rows)
    if (len(rows) != 8 or min(rows) < 0 or not passes or min(c.values()) < 0
            or c["lookup"] != lookup or c["spec"] != spec or c["steps"] != passes - rows[0]
            or c["proposed"] != sum(i * n for i, n in enumerate(rows))
            or not c["lookup_steps"] <= c["lookup_probes"] <= passes
            or bool(c["lookup_probes"]) != bool(lookup)
            or not c["lookup_steps"] <= c["lookup_proposed"] <= min(c["proposed"], 7 * c["lookup_steps"])
            or c["lookup_accepted"] > min(c["lookup_proposed"], c["accepted"])
            or c["accepted"] > c["proposed"]):
        raise ValueError("inconsistent Nano verification counters")
    return c, rows


def validate_output(body, choice, passes, accepted):
    ids = choice["token_ids"]
    reason = choice["finish_reason"]
    terminal = ids[-1] == EOS
    if (EOS in ids[:-1] or terminal != (reason in ("stop", "tool_calls"))
            or (not terminal and (reason != "length" or len(ids) != body["max_tokens"]))):
        raise ValueError("unexpected EOS or early truncation")
    # Accept counts a matched stop ID even though its child never emits a bonus token.
    if not 0 <= passes + accepted - (len(ids) - 1) <= int(terminal):
        raise ValueError("pass and acceptance counts do not explain the output length")
    if "tools" in body:
        call, = choice["message"]["tool_calls"]
        fn = call["function"]
        if (reason != "tool_calls" or fn["name"] != TOOL["function"]["name"]
                or json.loads(fn["arguments"]) != {"jobs": JOBS}):
            raise ValueError("expected one schedule_batch call with the specified jobs in order")


def measure(endpoint, body, lookup):
    port, _, fd = endpoint
    offset = os.fstat(fd).st_size
    reply = http(port, body)
    # pread preserves the child's file offset. No other client uses this server.
    c, rows = counters(os.pread(fd, os.fstat(fd).st_size - offset, offset), lookup, body["spec"])
    t, usage = reply["timings"], reply["usage"]
    choice, = reply["choices"]
    ids = choice["token_ids"]
    ms, n, passes = t["predicted_ms"], len(ids), sum(rows)
    if (not isinstance(ids, list) or not 1 < n <= body["max_tokens"]
            or any(type(i) is not int or not 0 <= i < 262144 for i in ids)
            or not n == usage["completion_tokens"] == t["predicted_n"] == c["generated"]
            or not math.isfinite(ms) or ms <= 0 or t["cache_n"] != 0
            or reply.get("seed", body["seed"]) != body["seed"]):
        raise ValueError("invalid token counts, cache, finish or timing")
    if c["steps"] and (t["draft_n"], t["draft_n_accepted"], t["draft_rounds"]) != (
            c["proposed"], c["accepted"], c["steps"]):
        raise ValueError("HTTP and native draft counters disagree")
    validate_output(body, choice, passes, c["accepted"])
    details = usage.get("completion_tokens_details", {})
    return dict(**c, rows=rows, passes=passes, prompt_tokens=usage["prompt_tokens"],
                reasoning_tokens=details.get("reasoning_tokens"), finish=choice["finish_reason"],
                token_sha256=sha256(json.dumps(ids).encode()).hexdigest(), predicted_ms=ms,
                tok_s=1000 * (n - 1) / ms, tokens_per_pass=(n - 1) / passes, ms_per_pass=ms / passes,
                acceptance=c["accepted"] / c["proposed"] if c["proposed"] else None,
                lookup_hit_rate=c["lookup_steps"] / c["lookup_probes"] if c["lookup_probes"] else None)


def summarize(key, runs):
    name, temp, spec = key
    signatures = {(r["token_sha256"], r["finish"], r["prompt_tokens"]) for r in runs}
    # Pair the two adjacent comparisons in opposite directions, at matching repeat indices.
    a, b, c, d = ([r["tok_s"] for r in runs if r["arm"] == i] for i in range(4))
    ratios = [y / x for x, y in zip(a + d, b + c, strict=True)]
    ratio = median(ratios)
    identical = len(signatures) == 1
    passed = identical and (name not in ("prose", "math") or ratio >= 0.995)
    return dict(name=name, temperature=temp, spec=spec, identical=identical, passed=passed,
                median_tok_s={"0": median(a + d), "7": median(b + c)},
                miss_only=not any(r["lookup_steps"] for r in runs),
                delta_pct=100 * (ratio - 1), paired_ratios=ratios, runs=runs)


def benchmark(args):
    dag = args.p1.read_text(encoding="utf-8") if args.p1 else P1
    if not dag.strip():
        raise ValueError("empty P1 prompt")
    plan = dict(cases(dag))
    results = {key: [] for key in plan}
    for arm, lookup in enumerate(ORDER):
        print(f"Arm {arm + 1}/4: --lookup {lookup}", file=sys.stderr, flush=True)
        with server(args, lookup) as endpoint:
            for repeat in range(args.repeats):
                for key, prompt in plan.items():
                    body = request(key, prompt, endpoint[1], args.tokens)
                    row = measure(endpoint, body, lookup)
                    results[key].append(dict(row, arm=arm, repeat=repeat))
    reports = [summarize(key, runs) for key, runs in results.items()]
    return dict(passed=all(case["passed"] for case in reports), seed=42, max_tokens=args.tokens,
                p1_sha256=sha256(dag.encode()).hexdigest(), cases=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--server", type=Path, default=Path("./crucible"))
    parser.add_argument("--repeats", type=int, default=3, help="samples per case per server start")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--p1", type=Path, help="replace the P1-style prompt with this UTF-8 text file")
    args = parser.parse_args()
    if args.repeats < 1 or not 3 <= args.tokens <= 4096 or not args.checkpoint.is_dir():
        parser.error("use a local checkpoint, positive repeats and 3..4096 output tokens")
    try:
        report = benchmark(args)
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        print(f"invalid measurement: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
