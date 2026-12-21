#!/usr/bin/env python3
"""Screen expert counts on dev, then confirm one fixed choice on heldout. See docs/PRIME_EVAL.md."""

import argparse
import fcntl
import http.client
import json
import math
import os
import random
import sys
import time
import urllib.parse
from concurrent import futures
from pathlib import Path

import prime_data as data
import prime_grade as grade

DRAWS = 10_000
SEED = 1729
WIDTHS = [10, 12, 14, 16, 20, 24]
MAX_RESPONSE = 64 << 20


def usage_counts(usage):
    prompt, generated, total = (usage.get(k + "_tokens") for k in ("prompt", "completion", "total"))
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if (
        any(type(n) is not int or n < 0 for n in (prompt, generated, total))
        or not generated
        or prompt + generated != total
        or (reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= generated))
    ):
        raise ValueError("Invalid or missing token usage")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": generated,
        "total_tokens": total,
        "thinking_tokens": reasoning,
        "output_tokens": None if reasoning is None else generated - reasoning,
    }


def parse(raw, seed=None):
    text, calls = [], {}
    usage = reason = None
    for event in raw:
        if usage is not None or (seed is not None and event.get("seed", seed) != seed):
            raise ValueError("Extra packet or unexpected sampling seed")
        if event.get("error"):
            error = event["error"]
            message = error.get("message", "") if isinstance(error, dict) else ""
            if message.endswith(
                (
                    " returned an incomplete or invalid tool call.",
                    " returned an unrequested tool call.",
                )
            ) or message.startswith("Malformed model tool call:"):
                # Crucible can reject a model-generated call before sending usage.
                # Retain the failure, never supply a fictitious token denominator.
                return {
                    "finish_reason": "invalid_tool_call",
                    "content": "",
                    "tool_calls": [],
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "thinking_tokens": None,
                    "output_tokens": None,
                }
            raise ValueError("API reported an error in the completion")
        if event.get("usage"):
            usage = usage_counts(event["usage"])
        for choice in event["choices"]:
            if reason is not None or choice.get("index", 0) != 0:
                raise ValueError("Expected one completion")
            reason = choice.get("finish_reason") or reason
            delta = choice.get("delta", choice.get("message", {}))
            text.append(delta.get("content") or "")
            for i, part in enumerate(delta.get("tool_calls") or []):
                idx = part.get("index", i)
                call = calls.setdefault(idx, {"type": "function", "function": {"name": "", "arguments": ""}})
                if part.get("type") is not None:
                    call["type"] = part["type"]
                for field in ("name", "arguments"):
                    call["function"][field] += part.get("function", {}).get(field) or ""
    if not usage or reason not in ("stop", "length", "tool_calls", "content_filter"):
        raise ValueError("Missing final usage or finish_reason")
    return dict(**usage, content="".join(text), tool_calls=list(calls.values()), finish_reason=reason)


def receive(response, start):
    if response.status == 502:
        packet = json.loads(response.read(MAX_RESPONSE))
        if not packet.get("error"):
            raise ValueError("Completion failed: HTTP 502")
        return [packet], None
    if response.status != 200:
        raise ValueError(f"Completion failed: HTTP {response.status}")
    if response.getheader("Content-Type", "").startswith("application/json"):
        payload = response.read(MAX_RESPONSE + 1)
        if len(payload) > MAX_RESPONSE:
            raise ValueError("Oversized response")
        return [json.loads(payload)], None
    raw, size, first = [], 0, None
    for line in response:
        size += len(line)
        if size > MAX_RESPONSE:
            raise ValueError("Oversized stream")
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            return raw, first
        event = json.loads(payload)
        raw.append(event)
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if first is None and (
                "token_id" in choice
                or any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls"))
            ):
                first = time.monotonic() - start
    raise ValueError("Incomplete SSE stream")


def request(endpoint, config, task, arm, timeout):
    body = dict(
        config["sampling"],
        **config["arms"][arm],
        model=config["model"],
        stream=True,
        stream_options={"include_usage": True},
        messages=[{"role": "user", "content": task["prompt"]}],
    )
    if "tools" in task:
        body["tools"] = task["tools"]
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("PRIME_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    url = urllib.parse.urlsplit(endpoint)
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    client = connection(url.hostname, url.port, timeout=timeout)
    start = time.monotonic()
    try:
        client.request("POST", url.path, data.encode(body), headers)
        with client.getresponse() as response:
            raw, first = receive(response, start)
    finally:
        client.close()
    wall = time.monotonic() - start
    return dict(
        config=config, id=task["id"], arm=arm, raw=raw, ttft_s=first, wall_s=wall, **parse(raw, body["seed"])
    )


def profile(args, manifest):
    url = urllib.parse.urlsplit(args.endpoint)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a full HTTP(S) chat completions URL without credentials or query")
    if "-prime" in args.model or "-canon" in args.model:
        raise ValueError("Use the base model ID. Prime overrides the experiment.")
    sampling = {
        k: v
        for k, v in vars(args).items()
        if k
        in (
            "temperature",
            "seed",
            "top_p",
            "top_k",
            "max_tokens",
            "output_sampling",
            "tool_sampling",
            "spec",
            "reasoning_effort",
            "return_token_ids",
        )
        and v is not None
    }
    if not (
        0 <= args.temperature <= 2
        and 0 < args.top_p <= 1
        and args.top_k >= 0
        and args.max_tokens > 0
        and args.timeout > 0
        and 0 <= args.seed < 2**64
    ):
        raise ValueError("Invalid sampling or timeout")
    sampling["enable_thinking"] = True
    native = args.native_k
    if native is None and any(s in args.model.lower() for s in ("nemochonk", "mistral-5-nano")):
        native = 10
    base = {
        "version": 1,
        "native_k": native,
        "manifest": manifest,
        "endpoint_sha256": data.digest(args.endpoint),
        "model": args.model,
        "sampling": sampling,
        "concurrency": args.concurrency,
    }
    if args.split == "heldout":
        if not args.confirm or args.k or args.alpha_norm is not None:
            raise ValueError("Use --confirm DEV.json without routing flags for heldout")
        report = json.loads(args.confirm.read_bytes())
        decision = args.cache / f"screen-{data.digest(report)}.json"
        if not decision.exists() or json.loads(decision.read_bytes()) != report["config"]:
            raise ValueError("Use an unmodified dev report from score with this cache")
        dev = report["config"]
        if dev["split"] != "dev" or any(dev[k] != v for k, v in base.items()):
            raise ValueError("Confirmation must use the original dev settings")
        winner = choose(report["arms"], native)
        if not winner or winner != report["winner"] or set(report["arms"]) != set(dev["arms"]):
            raise ValueError("No valid dev winner")
        return dict(
            base,
            split="heldout",
            arms={"stock": {}, winner: dev["arms"][winner]},
            dev_sha256=data.digest(report),
        )
    if args.confirm:
        raise ValueError("--confirm requires --split heldout")
    widths = args.k or WIDTHS
    if len(set(widths)) != len(widths):
        raise ValueError("Duplicate widths")
    arms = {"stock": {}}
    for k in widths:
        arms[f"k{k}"] = {"think_moe_top_k": k, "think_moe_alpha_norm": bool(args.alpha_norm)}
    return dict(base, split="dev", arms=arms)


def schedule(panel, arms):
    # Rotate the first arm per task, including stock. Restarting skips only durable pairs.
    order = sorted(arms)
    for i, task in enumerate(panel):
        n = i % len(order)
        for arm in order[n:] + order[:n]:
            yield task, arm


def read_rows(stream, repair=False):
    while line := stream.readline():
        if not line.endswith(b"\n"):
            if not repair:
                raise ValueError("Torn receipt. Resume run before scoring.")
            # Preserve the uncommitted suffix separately before retrying this pair.
            with open(f"{stream.name}.{time.time_ns()}.partial", "xb") as tail:
                tail.write(line)
            stream.truncate(stream.tell() - len(line))
            break
        record = json.loads(line)
        if record.pop("sha256") != data.digest(record):
            raise ValueError("Receipt checksum mismatch")
        del record["raw"]
        yield record


def collect(stream, config, panel, repair=False):
    expected = {(t["id"], a) for t, a in schedule(panel, config["arms"])}
    rows = {}
    for record in read_rows(stream, repair):
        key = (record["id"], record["arm"])
        if record["config"] != config or key not in expected:
            raise ValueError("Mismatched run configuration or panel")
        if key in rows:
            raise ValueError("Duplicate receipt")
        rows[key] = record
    if not repair and rows.keys() != expected:
        raise ValueError("Incomplete paired panel. Resume run before scoring.")
    return rows


def run(args):
    manifest, panel = data.load(args.cache, args.split)
    config = profile(args, manifest)
    args.receipts.parent.mkdir(parents=True, exist_ok=True)
    with args.receipts.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        seen = collect(stream, config, panel, repair=True)
        if args.split == "heldout":
            lock = args.cache / ("confirmation-" + data.digest(args.model) + ".json")
            binding = {"config": config, "receipt_path_hash": data.digest(str(args.receipts.resolve()))}
            if not lock.exists():
                with lock.open("xb") as f:
                    f.write(data.encode(binding))
            if json.loads(lock.read_bytes()) != binding:
                raise ValueError("Confirmation already locked for this model")
        jobs = ((task, arm) for task, arm in schedule(panel, config["arms"]) if (task["id"], arm) not in seen)
        with futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            pending = set()
            while True:
                while len(pending) < args.concurrency and (job := next(jobs, None)):
                    pending.add(pool.submit(request, args.endpoint, config, *job, args.timeout))
                if not pending:
                    break
                done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    stream.write(data.encode(dict(row, sha256=data.digest(row))) + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())


def mcnemar(wins, losses):
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def bootstrap(pairs):
    """Resample whole tasks in pairs. Include tokens from failures in each denominator."""
    rng = random.Random(SEED)
    draws = {k: [] for k in ("pass_delta", "solves_per_mtok_delta", "token_savings")}
    complete = all(x is not None and y is not None for _, x, _, y in pairs)
    if not complete:
        pairs = [(a, 0, b, 0) for a, _, b, _ in pairs]
    for _ in range(DRAWS):
        a, ta, b, tb = map(sum, zip(*rng.choices(pairs, k=len(pairs))))
        draws["pass_delta"].append((b - a) / len(pairs))
        if not complete:
            continue
        draws["solves_per_mtok_delta"].append(1e6 * b / tb - 1e6 * a / ta)
        draws["token_savings"].append(1 - tb / ta)
    return {
        k: [s[math.ceil(q * DRAWS) - 1] for q in (0.025, 0.975)] for k, v in draws.items() if (s := sorted(v))
    }


def summarize(panel, rows, arm):
    pairs = []
    elapsed = total = missing = 0
    suites = {}
    for task in panel:
        a = rows[task["id"], "stock"]
        b = rows[task["id"], arm]
        pairs.append((a["passed"], a["completion_tokens"], b["passed"], b["completion_tokens"]))
        elapsed += b["wall_s"]
        total += b["total_tokens"] or 0
        missing += b["completion_tokens"] is None
        counts = suites.setdefault(task["kind"], {"n": 0, "passed": 0})
        counts["n"] += 1
        counts["passed"] += b["passed"]
    paired = all(x is not None and y is not None for _, x, _, y in pairs)
    a, ta, b, tb = map(sum, zip(*[(a, x or 0, b, y or 0) for a, x, b, y in pairs]))
    n = len(panel)
    wins = sum(y and not x for x, _, y, _ in pairs)
    losses = sum(x and not y for x, _, y, _ in pairs)
    return {
        "n": n,
        "passed": b,
        "pass_rate": b / n,
        "pass_delta": (b - a) / n,
        "solves_per_mtok": None if missing else 1e6 * b / tb,
        "solves_per_mtok_delta": 1e6 * b / tb - 1e6 * a / ta if paired else None,
        "solves_per_total_mtok": None if missing else 1e6 * b / total,
        "missing_usage": missing,
        "generated_tokens": None if missing else tb,
        "token_savings": 1 - tb / ta if paired else None,
        "solves_per_hour": 3600 * b / elapsed,
        "rescued": wins,
        "lost": losses,
        "stock_failed": n - a,
        "rescued_fraction": wins / (n - a) if n > a else None,
        "mcnemar_p": mcnemar(wins, losses),
        "ci95": bootstrap(pairs) if arm != "stock" else {},
        "suites": suites,
    }


def choose(arms, native_k=None):
    if arms["stock"]["solves_per_mtok"] is None:
        return None
    eligible = [
        k
        for k, v in arms.items()
        if k != f"k{native_k}"
        and v["solves_per_mtok"] is not None
        and v["pass_rate"] >= arms["stock"]["pass_rate"]
        and v["solves_per_mtok"] > arms["stock"]["solves_per_mtok"]
    ]
    return max(
        eligible, key=lambda k: (arms[k]["solves_per_mtok"], arms[k]["pass_rate"], -int(k[1:])), default=None
    )


def markdown(report):
    stage = report["config"]["split"]
    lines = [
        f"# Prime: {stage}",
        "",
        "Dev selects a candidate. Only heldout measures confirmation.",
        "",
        "|Arm|Pass|solves/Mtok|Pass Δ [95%]|solves/Mtok Δ [95%]|Saved [95%]|Rescued|Lost|McNemar p|solves/hour|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in report["arms"].items():

        def interval(field, fmt, v=v):
            if field not in v["ci95"]:
                return "-"
            lo, hi = v["ci95"][field]
            return f"{v[field]:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"

        rate = (
            f"{v['solves_per_mtok']:.2f}" if not v["missing_usage"] else f"N/A ({v['missing_usage']} missing)"
        )
        lines.append(
            f"|{k}|{v['passed']}/{v['n']}|{rate}|{interval('pass_delta', '+.1%')}|"
            f"{interval('solves_per_mtok_delta', '+.2f')}|{interval('token_savings', '+.1%')}|"
            f"{v['rescued']}/{v['stock_failed']}|{v['lost']}|{v['mcnemar_p']:.5g}|{v['solves_per_hour']:.2f}|"
        )
    kinds = sorted(report["arms"]["stock"]["suites"])
    lines.extend(["", "|Arm|" + "|".join(kinds) + "|", "|---|" + "---:|" * len(kinds)])
    for arm, stats in report["arms"].items():
        counts = [stats["suites"][kind] for kind in kinds]
        lines.append(f"|{arm}|" + "|".join(f"{c['passed']}/{c['n']}" for c in counts) + "|")
    if stage == "dev":
        lines.extend(["", f"Selected: {report['winner'] or 'none'}."])
    lines.extend(
        [
            "",
            "Mtok counts generated tokens, including reasoning and failures. Hours sum request latencies.",
            "Intervals use 10,000 paired task resamples. Dev comparisons are exploratory.",
            "",
        ]
    )
    return "\n".join(lines)


def score(args):
    output_json, output_md = (Path(str(args.out) + suffix) for suffix in (".json", ".md"))
    for output in (output_json, output_md):
        if output.is_symlink() or (output.exists() and output.samefile(args.receipts)):
            raise ValueError("Choose a different summary prefix. Keep receipts separate.")
    with args.receipts.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        config = json.loads(stream.readline())["config"]
        stream.seek(0)
        if config["split"] not in ("dev", "heldout"):
            raise ValueError("Invalid split")
        manifest, panel = data.load(args.cache, config["split"])
        if manifest != config["manifest"]:
            raise ValueError("Manifest changed")
        rows = collect(stream, config, panel)
    results = {}
    for task, arm in schedule(panel, config["arms"]):
        row = rows[task["id"], arm]
        row["passed"] = grade.verify(task, row)
        results.setdefault(task["id"], {})[arm] = row["passed"]
    arms = {arm: summarize(panel, rows, arm) for arm in config["arms"]}
    report = {
        "config": config,
        "arms": arms,
        "results": results,
        "draws": DRAWS,
        "bootstrap_seed": SEED,
        "winner": choose(arms, config["native_k"]) if config["split"] == "dev" else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if config["split"] == "dev" and report["winner"]:
        data.save(args.cache / f"screen-{data.digest(report)}.json", config)
    data.save(output_json, report)
    table = markdown(report)
    output_md.write_text(table, encoding="utf-8")
    print(table)


def phase(value):
    obj = json.loads(value, object_pairs_hook=grade.unique)
    if not isinstance(obj, dict) or not all(
        type(v) in (int, float) and math.isfinite(v) for v in obj.values()
    ):
        raise ValueError("Expected JSON sampling object with numeric values")
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    runner = commands.add_parser("run")
    scorer = commands.add_parser("score")
    for sub in (prep, runner, scorer):
        sub.add_argument("--cache", type=Path, default=data.CACHE)
    for sub in (runner, scorer):
        sub.add_argument("--receipts", type=Path, required=True)
    scorer.add_argument("--out", type=Path, required=True, help="Markdown and JSON output prefix")
    runner.add_argument("--endpoint", required=True, help="Full chat completions URL")
    runner.add_argument("--model", required=True)
    runner.add_argument("--split", choices=("dev", "heldout"), default="dev")
    runner.add_argument("--confirm", type=Path, help="Dev score JSON for heldout")
    runner.add_argument("--k", "--think-moe-top-k", nargs="+", type=int, choices=range(1, 33))
    runner.add_argument(
        "--alpha-norm", "--think-moe-alpha-norm", action=argparse.BooleanOptionalAction, default=None
    )
    runner.add_argument("--spec", type=int)
    runner.add_argument(
        "--return-token-ids", action="store_true", default=None, help="Time even empty Crucible token deltas"
    )
    runner.add_argument(
        "--native-k", type=int, choices=range(1, 33), help="Native control width, excluded from selection"
    )
    runner.add_argument(
        "--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max"), default="high"
    )
    runner.add_argument("--output-sampling", type=phase)
    runner.add_argument("--tool-sampling", type=phase)
    runner.add_argument("--temperature", type=float, default=1.0)
    runner.add_argument("--top-p", type=float, default=1.0)
    runner.add_argument("--top-k", type=int, default=0)
    runner.add_argument("--seed", type=int, default=SEED)
    runner.add_argument("--max-tokens", type=int, default=16384)
    runner.add_argument("--concurrency", type=int, choices=range(1, 9), default=1)
    runner.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(data.prepare(args.cache)["splits"], indent=2))
    elif args.command == "run":
        run(args)
    else:
        score(args)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as exc:
        sys.exit(f"prime_eval: {exc}")
