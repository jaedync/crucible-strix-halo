#!/usr/bin/env python3
"""Gate paged KV performance on existing local Crucible servers (one port per family).

Example: python3 tools/release_perf_canary.py --models qwen4 --port qwen4=9000
         --hardware 'gfx1151 120W' --record-baseline release.json
Repeat with --baseline release.json. Use the same hardware, power policy, pack,
server flags and context. Use the default model IDs, four or more slots, and
prefix caching. Reserve space for the output beyond the largest prompt.

Each length gets one excluded warmup and matched cold and warm runs. An
untimed auto request primes the prefix before both decode waves. Prefill
uses server submit to first token. TTFT includes HTTP. Decode counts token IDs
in the common steady window (at least two seconds), not SSE packets. Increase
--decode-tokens for short windows. A short generation fails the measurement.
"""
import argparse
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from http.client import HTTPException
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools import bench_prompts, kernel_regs
from tools.repro import bench_http, bench_parity

MODELS = {
    "nemochonk": "nemochonk-nano-95b-a7b-preview",
    "qwen4": "qwen4-35b-a3b",
    "flashnext": "qwen3.8-flash-next",
    "glm5next": "glm-5.3-flash",
    "deepseekv41": "deepseek-v4.1-flash",
}
LENGTHS = (30720, 122880, 262144)
PAGE_TOKENS = 64
METRICS = ("prefill_tok_s", "ttft_s", "decode_c1_tok_s", "decode_c4_tok_s")


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def regressions(reference, current, limit):
    failed = []
    for key in METRICS:
        old, new = reference.get(key), current.get(key)
        if not positive(old) or not positive(new):
            failed.append(key)
            continue
        # Avoid rounding a change at the exact boundary into a failure.
        before = Decimal(str(old))
        loss = (before - Decimal(str(new))) * (-1 if key == "ttft_s" else 1)
        if loss * 100 > before * Decimal(str(limit)):
            failed.append(key)
    return failed


def check_spills(paths):
    if paths and kernel_regs.main(["check-spills", "--", *map(str, paths)]):
        raise ValueError("kernel_regs spill check failed. Inspect the build files above.")


def corpus(encode, length):
    # Mix real public headers with the benchmark's deterministic C++ modules.
    # Tokenize in blocks so that a calibration request fits a small context.
    files = ("dual_dot.h", "huffman_bf16_codec.h", "lds_stream_ring.h", "wht128_dpp.h")
    headers = [(ROOT / "engine/gfx1151" / name).read_text() for name in files]
    ids = []
    block = 16
    sections = bench_prompts.iter_sections("code", length // 64 + block)
    for i in range(0, len(sections), block):
        header = headers[i // block % len(headers)]
        ids.extend(encode(header + "\n" + "".join(sections[i:i + block])))
        if len(ids) >= length:
            return ids
    raise ValueError("Tokenizer returned too few source tokens")


def prompt(encode, body, length, run):
    salt = encode(f"// canary {run:06d} context {length}\n" + bench_prompts.HEADERS["code"])
    task = encode(bench_prompts.TASKS["code"])
    n = length - len(salt) - len(task)
    if not 0 < n <= len(body):
        raise ValueError("Insufficient prompt budget or source tokens")
    return salt + body[:n] + task


def complete(client, ids, cap, phase, lane=0, gate=None):
    seed = 42 + lane
    body = dict(model=client.model, prompt=ids, temperature=0, seed=seed, max_tokens=cap,
                cache_control="refresh" if phase == "cold" else "auto", stream=True, return_token_ids=True,
                stream_options={"include_usage": True})
    payload = json.dumps(body, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json", "X-Client-Request-Id": f"{phase}-{lane}"}
    timings = {}

    def packets(response):
        for line in response:
            if line.startswith(b"data:"):
                raw = line[5:].strip()
                if raw and raw != b"[DONE]":
                    packet = json.loads(raw)
                    if isinstance(packet, dict) and isinstance(packet.get("timings"), dict):
                        timings.update(packet["timings"])
            yield line

    with client.connection() as conn:
        if gate:
            gate.wait(timeout=60)
        start = time.monotonic()
        conn.request("POST", "/v1/completions", payload, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"/v1/completions: HTTP {response.status}")
        row = bench_http.receive(packets(response), start, False, seed)
    if row["prompt_tokens"] != len(ids) or row["completion_tokens"] != cap or row["finish"] != "length":
        raise ValueError("Prompt or output length mismatch. Check context and early stops.")
    if phase == "cold":
        if (type(row["cached_tokens"]) is not int or row["cached_tokens"] != 0
                or type(timings.get("prompt_n")) is not int or timings.get("prompt_n") != len(ids)
                or type(timings.get("cache_n")) is not int or timings.get("cache_n") != 0):
            raise ValueError("Expected a full cold prefill. Check cache counts and server timings.")
    elif phase != "prime" and (type(row["cached_tokens"]) is not int
                               or row["cached_tokens"] < len(ids) - PAGE_TOKENS):
        raise ValueError("Warm cache miss or partial hit. Check the prefix cache budget.")
    if phase == "cold" and not positive(timings.get("prompt_per_second")):
        raise ValueError("Missing or invalid timings.prompt_per_second")
    return dict(row, prefill_tok_s=timings.get("prompt_per_second"))


def decode(client, ids, count, cap):
    gate = threading.Barrier(count)
    with ThreadPoolExecutor(count) as workers:
        jobs = [workers.submit(complete, client, ids, cap, f"c{count}", lane, gate) for lane in range(count)]
        rows = [job.result() for job in jobs]
    stats = bench_parity.score(rows)
    return dict(tok_s=stats["steady_tok_s"], seconds=stats["steady_s"],
                cached_tokens=[r["cached_tokens"] for r in rows])


def pool_stats(client):
    data = client.json("/v1/crucible/kv-pool")
    if (data.get("schema_version") != 1 or data.get("supported") is not True
            or data.get("model") != client.model or data.get("pages", {}).get("page_tokens") != PAGE_TOKENS
            or not data.get("stats")):
        raise ValueError(f"Expected a paged server for {client.model} with KV pool statistics")
    return {k: data[k] for k in ("pages", "stats", "spill", "segments") if k in data}


def sample(client, ids, run, cap):
    cold = complete(client, ids, 1, "cold")
    # Qwen saves recurrent checkpoints only under auto, and lookup excludes
    # the final prompt token. End the prime at the preceding page boundary.
    complete(client, ids[:-PAGE_TOKENS], 1, "prime")
    # Alternate the two decode arms to balance cache and thermal order.
    order = (4, 1) if run % 2 else (1, 4)
    waves = {f"c{c}": decode(client, ids, c, cap) for c in order}
    metrics = dict(prefill_tok_s=cold["prefill_tok_s"], ttft_s=cold["first_token_s"],
                   decode_c1_tok_s=waves["c1"]["tok_s"], decode_c4_tok_s=waves["c4"]["tok_s"])
    if not all(map(positive, metrics.values())):
        raise ValueError("Missing or invalid server timings or client rates")
    return dict(metrics=metrics, prompt_hash=bench_http.digest(ids), pool=pool_stats(client), **waves)


def measure(client, args):
    health = client.json("/health")
    if health.get("status") != "ok" or health.get("sessions", 0) < 4:
        raise ValueError("Start a ready server with at least four slots")
    if health.get("context", 0) < max(args.lengths) + args.decode_tokens:
        raise ValueError("Increase server context to include the prompt and output")
    pool_stats(client)
    build = client.json("/v1/crucible/version")

    def encode(text):
        ids = client.json("/tokenize", {"content": text, "model": client.model})["tokens"]
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("Invalid /tokenize response")
        return ids

    body = corpus(encode, max(args.lengths))
    results = {}
    for length in args.lengths:
        rows = []
        for run in range(args.runs + 1):
            print(f"{client.model} {length} {'warmup' if not run else f'run {run}'}", file=sys.stderr, flush=True)
            row = sample(client, prompt(encode, body, length, run), run, args.decode_tokens)
            if run:
                rows.append(row)
        metrics = {k: median(r["metrics"][k] for r in rows) for k in METRICS}
        results[str(length)] = dict(metrics=metrics, runs=rows, model=client.model, server=build)
    return results


def table(report, baseline, limit):
    failed = False
    print("family       tokens metric              baseline    current   change   gate")
    for family, lengths in report["results"].items():
        for length, row in lengths.items():
            old = row if baseline is None else baseline["results"].get(family, {}).get(length, {})
            ref, now = old.get("metrics", {}), row["metrics"]
            bad = regressions(ref, now, limit)
            if old and (old.get("model") != row["model"] or
                        [r["prompt_hash"] for r in old["runs"]] != [r["prompt_hash"] for r in row["runs"]]):
                raise ValueError(f"{family} {length}: model, prompts or run count differ")
            for k in METRICS:
                gate = "FAIL" if k in bad else "PASS" if baseline else "MEASURE"
                prior = change = "-"
                if baseline and positive(ref.get(k)):
                    prior = f"{ref[k]:.4f}"
                    change = f"{now[k] / ref[k] - 1:+.3%}"
                print(f"{family:12} {length:>6} {k:17} {prior:>10} {now[k]:10.4f} {change:>9} {gate}")
            failed |= bool(bad)
    return int(failed)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["all"], help="all or " + ", ".join(MODELS))
    parser.add_argument("--port", action="append", required=True, help="FAMILY=PORT, once per local server")
    parser.add_argument("--hardware", required=True, help="GPU, memory and power profile of the servers")
    parser.add_argument("--lengths", nargs="+", type=int, choices=LENGTHS, default=LENGTHS[:2])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--plugins", nargs="+", type=Path, help="Check all supplied plugin files for spills")
    parser.add_argument("--max-regression-pct", type=float, default=3.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--record-baseline", type=Path)
    parser.add_argument("--output", type=Path, help="Save measurements and pool stats, including failed comparisons")
    args = parser.parse_args(argv)
    names = ",".join(args.models).split(",")
    args.models = list(MODELS) if names == ["all"] else names
    if (set(args.models) - MODELS.keys() or len(set(args.models)) != len(args.models)
            or len(set(args.lengths)) != len(args.lengths)):
        parser.error("Use known families and unique models and lengths")
    if args.runs < 1 or args.decode_tokens < 2 or not 0 <= args.max_regression_pct < 100 or not args.hardware.strip():
        parser.error("Supply hardware, runs >= 1, decode tokens >= 2 and a threshold in [0,100)")
    args.ports = {}
    for item in args.port:
        name, _, port = item.partition("=")
        if name in args.ports or not port.isdecimal() or not 1 <= int(port) <= 65535:
            parser.error("Use one FAMILY=PORT per model")
        args.ports[name] = int(port)
    if set(args.ports) != set(args.models) or len(set(args.ports.values())) != len(args.models):
        parser.error("Supply a distinct --port FAMILY=PORT for each selected family")
    if args.output and args.record_baseline:
        parser.error("--record-baseline already includes the measurements")
    return args


def validate_baseline(baseline, report, args):
    if (not isinstance(baseline, dict)
            or type(baseline.get("status")) is not int or baseline.get("status") != 0
            or type(baseline.get("schema")) is not int or baseline.get("schema") != report["schema"]
            or baseline.get("hardware") != report["hardware"]
            or type(baseline.get("decode_tokens")) is not int
            or baseline.get("decode_tokens") != report["decode_tokens"]
            or not isinstance(baseline.get("results"), dict)):
        raise ValueError("Incompatible baseline schema, hardware or decode length")
    for family in args.models:
        fam_rows = baseline["results"].get(family)
        if fam_rows is None:
            continue
        if not isinstance(fam_rows, dict):
            raise ValueError(f"Invalid baseline results for {family}")
        for length in args.lengths:
            row = fam_rows.get(str(length))
            if row is None:
                continue
            if (not isinstance(row, dict) or row.get("model") != MODELS[family]
                    or not isinstance(row.get("runs"), list) or len(row["runs"]) != args.runs):
                raise ValueError(f"{family} {length}: incompatible baseline model or run count")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse(argv)
    try:
        baseline = json.loads(args.baseline.read_text()) if args.baseline else None
        report = dict(schema=1, hardware=args.hardware, decode_tokens=args.decode_tokens, argv=argv,
                      date=datetime.now(timezone.utc).isoformat(), version=(ROOT / "VERSION").read_text().strip(),
                      commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        if args.baseline:
            validate_baseline(baseline, report, args)
        destination = args.record_baseline or args.output
        if destination and destination.exists():
            raise ValueError("Choose a new output path")
        check_spills(args.plugins)
        report["results"] = {name: measure(bench_http.Client(args.ports[name], MODELS[name]), args)
                             for name in args.models}
        status = table(report, baseline, args.max_regression_pct)
        if destination and (not status or args.output):
            report["status"] = status
            data = json.dumps(report, indent=2, allow_nan=False)
            with destination.open("x") as out:
                out.write(data + "\n")
        return status
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, OverflowError,
            threading.BrokenBarrierError, subprocess.CalledProcessError) as exc:
        print(f"Canary failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
