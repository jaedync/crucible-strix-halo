#!/usr/bin/env python3
"""Gate prefix cache performance on existing local Crucible servers (one port per family).

Example: python3 tools/release_perf_canary.py --models qwen4 --port qwen4=9000
         --hardware 'gfx1151 120W' --record-baseline release.json
Repeat with --baseline release.json. Use the same hardware, power policy, pack,
server flags and context. Use the default model IDs, four or more slots, and
prefix caching. Reserve space for the output beyond the largest prompt.
Add --concurrency 8 for an eight-stream wave and --lengths 4096 for short context.
Use --parity-only to compare every greedy ID with the C=1, spec=0 reference.
Use an isolated server with prompt lookup off. Concurrent decode intervals must
overlap. The server must report draft activity for speculative requests.

Each length gets one excluded warmup and matched cold and warm runs. An
untimed auto request primes the prefix before the decode waves. Prefill
uses server submit to first token. TTFT includes HTTP. Decode counts token IDs
in the common steady window (at least two seconds), not SSE packets. Increase
--decode-tokens for short windows. A short generation fails the measurement.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    "inkling2": "inkling2-mini",
    "muse_glimmer": "muse-glimmer-1.5-30b",
    "hy4flash": "Hy4.1-flash",
}
LENGTHS = (30720, 122880, 262144, 4096)
PAGE_TOKENS = 64
METRICS = ("prefill_tok_s", "ttft_s", "decode_c1_tok_s", "decode_c4_tok_s")

_SANITIZE_PATTERNS = (
    (re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+(?=/|(?![A-Za-z0-9._-]))"), "<HOME>"),
    (re.compile(r"(?<![A-Za-z0-9_])/root(?=/|(?![A-Za-z0-9._-]))"), "<HOME>"),
    (re.compile(
        r"(?<![\d.])(?:"
        r"10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r"|172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r"|192\.168\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
        r")(?![\d.])"
    ), "<PRIVATE_IP>"),
    (re.compile(r"(?<![0-9a-fA-F:])f[cd][0-9a-fA-F]{2}:[0-9a-fA-F:]*[0-9a-fA-F](?![0-9a-fA-F:/])"), "<PRIVATE_IP>"),
    (re.compile(r"(?i)\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.local\b"), "<LOCAL_HOST>"),
    (re.compile(r"(?i)\b[a-z0-9][a-z0-9.-]*\.ts\.net\b"), "<TAILNET_HOST>"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<EMAIL>"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1<REDACTED>"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{12,}|hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})\b"), "<REDACTED>"),
    (re.compile(r"(?i)\b((?:api[_-]?key|token|secret|password)\s*[=:]\s*)[^\s\"'&;]+"), r"\1<REDACTED>"),
)


def sanitize_text(text):
    if not text:
        return ""
    out = str(text)
    root_str = str(ROOT)
    if root_str in out:
        out = out.replace(root_str + "/", "").replace(root_str, ".")
    for pattern, repl in _SANITIZE_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def sanitize_argv(argv):
    return [sanitize_text(arg) for arg in argv]


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def metric_keys(reference, current):
    c8 = "decode_c8_tok_s"
    return METRICS + ((c8,) if c8 in reference or c8 in current else ())


def regressions(reference, current, limit):
    failed = []
    for key in metric_keys(reference, current):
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


def packets(response, timings, generated, reference, label, cancel):
    for line in response:
        if cancel is not None and cancel.is_set():
            raise ValueError("Peer stream failed")
        if line.startswith(b"data:"):
            raw = line[5:].strip()
            if raw and raw != b"[DONE]":
                packet = json.loads(raw)
                if isinstance(packet.get("timings"), dict):
                    timings.update(packet["timings"])
                if generated is not None:
                    compare_ids(packet, generated, reference, label)
        yield line


def compare_ids(packet, generated, reference, label):
    for choice in packet.get("choices", []):
        if "token_id" not in choice:
            continue
        i, token = len(generated), choice["token_id"]
        if reference is not None and (i >= len(reference) or token != reference[i]):
            want = reference[i] if i < len(reference) else "end"
            raise ValueError(f"{label} token {i}: expected {want}, got {token}")
        generated.append(token)


def complete(client, ids, cap, phase, lane=0, gate=None, *, spec=None, reference=None, cancel=None):
    seed = 42 if spec is not None else 42 + lane
    body = dict(model=client.model, prompt=ids, temperature=0, seed=seed, max_tokens=cap,
                cache_control="refresh" if phase == "cold" else "auto", stream=True, return_token_ids=True,
                stream_options={"include_usage": True})
    generated = [] if spec is not None else None
    if spec is not None:
        body.update(spec=spec, cache_control="bypass")
    payload = json.dumps(body, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json", "X-Client-Request-Id": f"{phase}-{lane}"}
    timings = {}

    with client.connection() as conn:
        if gate:
            gate.wait(timeout=60)
        start = time.monotonic()
        conn.request("POST", "/v1/completions", payload, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"/v1/completions: HTTP {response.status}")
        label = f"{client.model} {phase} lane {lane} spec={spec}"
        stream = packets(response, timings, generated, reference, label, cancel)
        row = bench_http.receive(stream, start, False, seed)
    if row["prompt_tokens"] != len(ids) or row["completion_tokens"] != cap or row["finish"] != "length":
        raise ValueError("Prompt or output length mismatch. Check context and early stops.")
    if spec is not None:
        if spec and not all(type(timings.get(k)) is int and timings[k] > 0 for k in ("draft_n", "draft_rounds")):
            raise ValueError(f"{phase} lane {lane}: missing draft activity")
        if not spec and (timings.get("draft_n", 0) or timings.get("draft_rounds", 0)):
            raise ValueError("Unexpected draft activity with spec=0")
        return dict(row, ids=generated, draft_n=timings.get("draft_n", 0),
                    draft_rounds=timings.get("draft_rounds", 0))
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


def wave(client, ids, count, cap, **options):
    released = threading.Event()
    gate = threading.Barrier(count, action=released.set)
    cancel = threading.Event()
    with ThreadPoolExecutor(count) as workers:
        jobs = [workers.submit(complete, client, ids, cap, f"c{count}", lane, gate, cancel=cancel, **options)
                for lane in range(count)]
        # Do not wait for a long generation on lane zero before checking its peers.
        try:
            for job in as_completed(jobs):
                job.result()
        finally:
            cancel.set()
            if not released.is_set():
                gate.abort()
        return [job.result() for job in jobs]


def decode(client, ids, count, cap):
    rows = wave(client, ids, count, cap)
    stats = bench_parity.score(rows)
    return dict(tok_s=stats["steady_tok_s"], seconds=stats["steady_s"],
                cached_tokens=[r["cached_tokens"] for r in rows])


def pool_stats(client):
    data = client.json("/v1/crucible/kv-pool")
    # Whole-turn snapshots expose the unsupported envelope. Still require a warm hit in complete().
    if (client.model in (MODELS["inkling2"], MODELS["muse_glimmer"]) and data.get("supported") is False
            and data.get("schema_version") == 1 and data.get("object") == "crucible.kv_pool"):
        return data
    if (data.get("schema_version") != 1 or data.get("supported") is not True
            or data.get("model") != client.model or data.get("pages", {}).get("page_tokens") != PAGE_TOKENS
            or not data.get("stats")):
        raise ValueError(f"Expected a paged server for {client.model} with KV pool statistics")
    return {k: data[k] for k in ("pages", "stats", "spill", "segments") if k in data}


def sample(client, ids, run, cap, counts=(1, 4)):
    cold = complete(client, ids, 1, "cold")
    # Qwen saves recurrent checkpoints only under auto, and lookup excludes
    # the final prompt token. End the prime at the preceding page boundary.
    complete(client, ids[:-PAGE_TOKENS], 1, "prime")
    # Reverse the decode order to balance cache and thermal effects.
    order = reversed(counts) if run % 2 else counts
    waves = {f"c{c}": decode(client, ids, c, cap) for c in order}
    metrics = dict(prefill_tok_s=cold["prefill_tok_s"], ttft_s=cold["first_token_s"],
                   **{f"decode_{key}_tok_s": row["tok_s"] for key, row in waves.items()})
    if not all(map(positive, metrics.values())):
        raise ValueError("Missing or invalid server timings or client rates")
    return dict(metrics=metrics, prompt_hash=bench_http.digest(ids), pool=pool_stats(client), **waves)


def prepare(client, args, length):
    health = client.json("/health")
    if health.get("status") != "ok" or not bench_http.takes_streams(client, health, args.concurrency):
        raise ValueError(f"Start a ready server with at least {args.concurrency} slots")
    if health.get("context", 0) < length + args.decode_tokens:
        raise ValueError("Increase server context to include the prompt and output")

    def encode(text):
        ids = client.json("/tokenize", {"content": text, "model": client.model})["tokens"]
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("Invalid /tokenize response")
        return ids

    if args.require_dflash:
        flags = client.json("/v1/identity")["effective_runtime_flags"]
        if flags.get("dflash_enabled") is not True:
            raise ValueError("Start the server with --dflash DIR for draft parity")
    build = client.json("/v1/crucible/version")
    if args.expect_commit:
        reported = build.get("commit")
        if not isinstance(reported, str) or len(reported) < 7 or not args.expect_commit.startswith(reported):
            raise ValueError(f"Server commit {reported} does not match {args.expect_commit}")
    return encode, corpus(encode, length), build


def decode_evidence(client, rows, spec):
    # Both ends of the loopback connection use CLOCK_MONOTONIC. Client overlap
    # alone cannot distinguish one packed pass from interleaved solo commands.
    count = len(rows)
    since = min(row["start"] for row in rows)
    trace = client.json(f"/v1/crucible/trace?since={since:.9f}")["data"]
    commands = [e for e in trace if e["t_start"] >= since and e["op"] in ("step", "verify_step", "spec_step")]
    groups = [e["request_ids"] for e in commands]
    if (len(trace) >= 10000 or not groups or any(not ids or len(set(ids)) != len(ids) for ids in groups)
            or len(set().union(*groups)) != count or max(map(len, groups)) != count):
        raise ValueError(f"C={count} spec={spec}: incomplete or unexpected scheduler width")
    full = [e["op"] for e in commands if len(e["request_ids"]) == count]
    # Pure AR passes can still increment draft_rounds. With --lookup 0, bound
    # narrow-step proposals by the requested draft depth (TreeRows(min(spec, 5)) - 1 on Nano C=1).
    is_nano = getattr(client, "model", None) == MODELS["nemochonk"]
    nano_max = min(7, min(spec, 5) + 2) if 3 <= spec <= 5 else spec
    max_proposals = (nano_max if is_nano else spec) if spec else 0
    narrow = sum(len(ids) for ids in groups if len(ids) < count)
    proposals = sum(row["draft_n"] for row in rows)
    rounds = sum(row["draft_rounds"] for row in rows)
    verified = full.count("verify_step") + (full.count("spec_step") if count == 1 else 0)
    minimum = max(0, proposals - max_proposals * narrow) if spec else 0
    if spec and (not verified or not minimum or rounds > sum(map(len, groups)) or proposals > max_proposals * rounds):
        raise ValueError(f"C={count} spec={spec}: cannot confirm full-width draft activity")
    if spec and count > 1 and getattr(client, "model", None) == MODELS["muse_glimmer"]:
        if client.json("/v1/identity")["effective_runtime_flags"]["crucible_exact"]:
            return dict(ar_rows=None, full_width_commands=len(full), verification="serial")
    return dict(ar_rows=None if spec else count, full_width_commands=len(full),
                full_width_proposals_min=minimum)


def greedy_parity(client, args):
    encode, body, build = prepare(client, args, 4096)
    ids = prompt(encode, body, 4096, 0)
    arms = []
    reference = None
    for spec in (0, args.parity_spec):
        for count in args.counts:
            if spec and args.parity_spec_max_concurrency is not None and count > args.parity_spec_max_concurrency:
                continue
            rows = wave(client, ids, count, args.decode_tokens, spec=spec, reference=reference)
            if reference is None:
                reference = rows[0]["ids"]
            if max(r["events"][0] for r in rows) >= min(r["events"][-1] for r in rows):
                raise ValueError(f"C={count} spec={spec}: no common decode interval")
            arms.append(dict(concurrency=count, spec=spec, hashes=[r["token_digest"] for r in rows],
                             draft_n=[r["draft_n"] for r in rows], **decode_evidence(client, rows, spec)))
    return dict(model=client.model, server=build, prompt_hash=bench_http.digest(ids),
                token_digest=bench_http.digest(reference), seed=42, temperature=0, arms=arms)


def measure(client, args):
    pool_stats(client)
    encode, body, build = prepare(client, args, max(args.lengths))
    results = {}
    for length in args.lengths:
        rows = []
        for run in range(args.runs + 1):
            print(f"{client.model} {length} {'warmup' if not run else f'run {run}'}", file=sys.stderr, flush=True)
            row = sample(client, prompt(encode, body, length, run), run, args.decode_tokens, args.counts)
            if run:
                rows.append(row)
        metrics = {k: median(r["metrics"][k] for r in rows) for k in rows[0]["metrics"]}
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
            for k in metric_keys(ref, now):
                if k not in now:
                    print(f"{family} {length} {k} missing measurement FAIL")
                    continue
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
    parser.add_argument("--concurrency", type=int, choices=(4, 8), default=4, help="maximum decode concurrency")
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--require-dflash", action="store_true", help="Require a loaded DFlash drafter.")
    parser.add_argument("--expect-commit", help="require this full Git commit or HEAD on the server")
    parser.add_argument("--parity-spec", type=int, choices=range(1, 8), default=3)
    parser.add_argument("--parity-spec-max-concurrency", type=int, choices=(1, 4, 8), default=None,
                        help="skip speculative parity arms above this concurrency (e.g. 4 for shipping Nano)")
    parser.add_argument("--decode-tokens", type=int, default=256)
    parser.add_argument("--plugins", nargs="+", type=Path, help="Check all supplied plugin files for spills")
    parser.add_argument("--max-regression-pct", type=float, default=3.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path)
    mode.add_argument("--record-baseline", type=Path)
    parser.add_argument("--output", type=Path, help="Save measurements and pool stats, including failed comparisons")
    args = parser.parse_args(argv)
    args.counts = (1, 4, 8) if args.concurrency == 8 else (1, 4)
    if args.parity_only and (args.baseline or args.record_baseline):
        parser.error("Run parity separately from baseline measurements")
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
        report = dict(schema=1, hardware=args.hardware, decode_tokens=args.decode_tokens,
                      argv=sanitize_argv(argv),
                      date=datetime.now(timezone.utc).isoformat(), version=(ROOT / "VERSION").read_text().strip(),
                      commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
        if args.expect_commit == "HEAD":
            args.expect_commit = report["commit"]
        if args.expect_commit is not None and (len(args.expect_commit) != 40 or
                                               any(c not in "0123456789abcdef" for c in args.expect_commit)):
            raise ValueError("Use HEAD or a full Git commit")
        if args.baseline:
            validate_baseline(baseline, report, args)
        destination = args.record_baseline or args.output
        if destination and destination.exists():
            raise ValueError("Choose a new output path")
        check_spills(args.plugins)
        run = greedy_parity if args.parity_only else measure
        report["parity" if args.parity_only else "results"] = {
            name: run(bench_http.Client(args.ports[name], MODELS[name]), args) for name in args.models}
        status = 0 if args.parity_only else table(report, baseline, args.max_regression_pct)
        if args.parity_only:
            for name, row in report["parity"].items():
                print(f"{name} greedy parity PASS: {row['token_digest']}")
        if destination and (not status or args.output):
            report["status"] = status
            data = json.dumps(report, indent=2, allow_nan=False)
            with destination.open("x") as out:
                out.write(data + "\n")
        return status
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, OverflowError,
            threading.BrokenBarrierError, subprocess.CalledProcessError) as exc:
        print(f"Canary failed: {sanitize_text(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
