#!/usr/bin/env python3
"""Screen expert counts on dev, then confirm one fixed choice on heldout. See docs/PRIME_EVAL.md."""

import argparse
import fcntl
import http.client
import json
import math
import os
import random
import statistics
import sys
import time
import urllib.parse
from concurrent import futures
from fractions import Fraction
from pathlib import Path

import prime_agent
import prime_data as data
import prime_data_v2 as data_v2
import prime_grade as grade

DRAWS = 10_000
SEED = 1729
WIDTHS = [10, 12, 14, 16, 20, 24]
MAX_RESPONSE = 64 << 20
MAX_CONCURRENCY = 16
OUTCOMES = ("passed", "capped", "no_answer", "wrong")
# 1.96 + 0.84: a two-sided 5 percent test with 80 percent power.
DETECTABLE = 2.80
FLOOR_TASKS = 5


def source(panel):
    return {"v1": data, "v2": data_v2}[panel]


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


def exchange(endpoint, body, timeout):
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
    return raw, first, time.monotonic() - start


def request(endpoint, config, task, arm, timeout, seed=None):
    base = dict(
        config["sampling"],
        **config["arms"][arm],
        model=config["model"],
        stream=True,
        stream_options={"include_usage": True},
    )
    if seed is not None:
        base["seed"] = seed

    def send(messages, tools):
        body = dict(base, messages=messages)
        if tools:
            body["tools"] = tools
        raw, first, wall = exchange(endpoint, body, timeout)
        return raw, first, wall, parse(raw, body["seed"])

    row = dict(config=config, id=task["id"], arm=arm)
    if seed is not None:
        row["seed"] = seed
    if task["kind"] == "agent":
        return dict(row, **prime_agent.episode(task, send))
    raw, first, wall, reply = send([{"role": "user", "content": task["prompt"]}], task.get("tools"))
    return dict(row, raw=raw, ttft_s=first, wall_s=wall, **reply)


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
    seeds = getattr(args, "seeds", None) or [args.seed]
    if len(set(seeds)) != len(seeds) or not all(0 <= s < 2**64 for s in seeds):
        raise ValueError("Use distinct seeds from 0 to 2**64 - 1")
    # One seed keeps the v1 configuration, so that earlier receipts resume and confirm unchanged.
    sampling["seed"] = seeds[0]
    extra = {}
    if len(seeds) > 1:
        del sampling["seed"]
        extra["seeds"] = seeds
    if (panel := getattr(args, "panel", "v1")) != "v1":
        extra["panel"] = panel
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
        **extra,
    }
    if args.split == "heldout":
        if not args.confirm or args.k or args.alpha_norm is not None:
            raise ValueError("Use --confirm DEV.json without routing flags for heldout")
        report = json.loads(args.confirm.read_bytes())
        decision = args.cache / f"screen-{data.digest(report)}.json"
        if not decision.exists() or json.loads(decision.read_bytes()) != report["config"]:
            raise ValueError("Use an unmodified dev report from score with this cache")
        dev = report["config"]
        settings = {k: v for k, v in dev.items() if k not in ("split", "arms")}
        if dev["split"] != "dev" or settings != base:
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


def schedule(panel, arms, start=0):
    # Rotate the first arm per task, including stock. Restarting skips only durable pairs.
    order = sorted(arms)
    for i, task in enumerate(panel, start):
        n = i % len(order)
        for arm in order[n:] + order[:n]:
            yield task, arm


def seeds_of(config):
    """Return the seeds of a multi-seed run. A single-seed run has no seed in its keys."""
    return config.get("seeds", [None])


def trials(config, panel):
    # Finish one seed before the next. Each seed starts the rotation at another arm.
    for i, seed in enumerate(seeds_of(config)):
        for task, arm in schedule(panel, config["arms"], i):
            yield task, arm, seed


def pair_key(task_id, arm, seed=None):
    return (task_id, arm) if seed is None else (task_id, arm, seed)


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
    expected = {pair_key(t["id"], a, s) for t, a, s in trials(config, panel)}
    rows = {}
    for record in read_rows(stream, repair):
        key = pair_key(record["id"], record["arm"], record.get("seed"))
        if record["config"] != config or key not in expected:
            raise ValueError("Mismatched run configuration or panel")
        if key in rows:
            raise ValueError("Duplicate receipt")
        rows[key] = record
    if not repair and rows.keys() != expected:
        raise ValueError("Incomplete paired panel. Resume run before scoring.")
    return rows


def run(args):
    manifest, panel = source(args.panel).load(args.cache, args.split)
    config = profile(args, manifest)
    args.receipts.parent.mkdir(parents=True, exist_ok=True)
    with args.receipts.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        seen = collect(stream, config, panel, repair=True)
        if args.split == "heldout":
            name = args.model if args.panel == "v1" else [args.model, args.panel]
            lock = args.cache / ("confirmation-" + data.digest(name) + ".json")
            binding = {"config": config, "receipt_path_hash": data.digest(str(args.receipts.resolve()))}
            if not lock.exists():
                with lock.open("xb") as f:
                    f.write(data.encode(binding))
            if json.loads(lock.read_bytes()) != binding:
                raise ValueError("Confirmation already locked for this model")
        jobs = (t for t in trials(config, panel) if pair_key(t[0]["id"], *t[1:]) not in seen)
        with futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            pending = set()
            while True:
                while len(pending) < args.concurrency and (job := next(jobs, None)):
                    task, arm, seed = job
                    pending.add(pool.submit(request, args.endpoint, config, task, arm, args.timeout, seed))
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


def wilcoxon(differences):
    """Exact two-sided signed-rank test on one difference per task, with midranks for ties.

    The seeds of one task are not independent. A test on task totals accounts for that.
    """
    values = [d for d in differences if d]
    sizes = sorted(map(abs, values))
    if not sizes:
        return 1.0
    # Twice the midrank is always an integer.
    twice = {s: 2 * sizes.index(s) + sizes.count(s) + 1 for s in set(sizes)}
    ranks = [twice[abs(d)] for d in values]
    unit = math.gcd(*ranks)
    ranks = [r // unit for r in ranks]
    up = sum(r for r, d in zip(ranks, values, strict=True) if d > 0)
    low = min(up, sum(ranks) - up)
    # Count the sign patterns for each rank sum. Pack the counts in one integer, a few bytes for each.
    width = len(ranks) // 8 + 1
    keep = (1 << 8 * width * (low + 1)) - 1
    counts = 1
    for rank in ranks:
        counts = (counts + (counts << 8 * width * rank)) & keep
    packed = counts.to_bytes(width * (low + 1), "little")
    tail = sum(int.from_bytes(packed[i : i + width], "little") for i in range(0, len(packed), width))
    return float(min(Fraction(1), Fraction(2 * tail, 2 ** len(ranks))))


def detectable(differences):
    """Return the smallest pass-rate change that a repeat of this design detects with 80 percent power."""
    if len(differences) < 2:
        return None
    return DETECTABLE * statistics.stdev(differences) / math.sqrt(len(differences))


def bootstrap(pairs, repeats=1):
    """Resample whole tasks in pairs. Include tokens from failures in each denominator.

    Each pair holds the totals of one task over all its seeds, so a draw keeps the seeds together.
    """
    rng = random.Random(SEED)
    draws = {k: [] for k in ("pass_delta", "solves_per_mtok_delta", "token_savings")}
    complete = all(x is not None and y is not None for _, x, _, y in pairs)
    if not complete:
        pairs = [(a, 0, b, 0) for a, _, b, _ in pairs]
    for _ in range(DRAWS):
        a, ta, b, tb = map(sum, zip(*rng.choices(pairs, k=len(pairs))))
        draws["pass_delta"].append((b - a) / (len(pairs) * repeats))
        if not complete:
            continue
        draws["solves_per_mtok_delta"].append(1e6 * b / tb - 1e6 * a / ta)
        draws["token_savings"].append(1 - tb / ta)
    return {
        k: [s[math.ceil(q * DRAWS) - 1] for q in (0.025, 0.975)] for k, v in draws.items() if (s := sorted(v))
    }


def add(values):
    values = list(values)
    return None if any(v is None for v in values) else sum(values)


def rates(rows, stock):
    """Separate the runs that reached a limit from the runs that gave a wrong answer."""
    if any("outcome" not in r for r in [*rows, *stock]):
        return {}
    n = len(rows)
    counts = {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES}
    capped = sum(r["outcome"] == "capped" for r in stock)
    return {
        "outcomes": counts,
        "capped_rate": counts["capped"] / n,
        "capped_delta": (counts["capped"] - capped) / n,
        "no_answer_rate": counts["no_answer"] / n,
        "wrong_rate": counts["wrong"] / n,
        "pass_rate_uncapped": counts["passed"] / (n - counts["capped"]) if n > counts["capped"] else None,
    }


def suite(rows, arm):
    """Summarize the (stock, candidate) rows of one task kind."""
    result = {"n": len(rows), "passed": sum(b["passed"] for _, b in rows)}
    if arm != "stock" and all("outcome" in b for _, b in rows):
        result.update(
            rescued=sum(b["passed"] and not a["passed"] for a, b in rows),
            lost=sum(a["passed"] and not b["passed"] for a, b in rows),
            capped=sum(b["outcome"] == "capped" for _, b in rows),
            stock_capped=sum(a["outcome"] == "capped" for a, _ in rows),
        )
    return result


def summarize(panel, rows, arm, seeds=(None,)):
    groups = [
        [(rows[pair_key(t["id"], "stock", s)], rows[pair_key(t["id"], arm, s)]) for s in seeds] for t in panel
    ]
    flat = [pair for group in groups for pair in group]
    elapsed = sum(b["wall_s"] for _, b in flat)
    total = sum(b["total_tokens"] or 0 for _, b in flat)
    missing = sum(b["completion_tokens"] is None for _, b in flat)
    # One entry for each task. The seeds of a task stay together in every resample.
    pairs = [
        tuple(
            add(row[side][field] for row in group)
            for side in (0, 1)
            for field in ("passed", "completion_tokens")
        )
        for group in groups
    ]
    suites = {}
    for task, group in zip(panel, groups, strict=True):
        suites.setdefault(task["kind"], []).extend(group)
    suites = {kind: suite(pairs_of_kind, arm) for kind, pairs_of_kind in suites.items()}
    paired = all(x is not None and y is not None for _, x, _, y in pairs)
    a, ta, b, tb = map(sum, zip(*[(a, x or 0, b, y or 0) for a, x, b, y in pairs]))
    n = len(flat)
    wins = sum(y["passed"] and not x["passed"] for x, y in flat)
    losses = sum(x["passed"] and not y["passed"] for x, y in flat)
    changes = [y - x for x, _, y, _ in pairs]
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
        "wilcoxon_p": wilcoxon(changes),
        "detectable_delta": detectable([c / len(seeds) for c in changes]) if arm != "stock" else None,
        "ci95": bootstrap(pairs, len(seeds)) if arm != "stock" else {},
        "suites": suites,
        **rates([b for _, b in flat], [a for a, _ in flat]),
    }


def extremes(panel, rows, config):
    """Name the task groups that no run passes or that every run passes. A floor can be a grader fault."""
    passed = {}
    for task, arm, seed in trials(config, panel):
        passed.setdefault(task.get("group", task["kind"]), {}).setdefault(task["id"], []).append(
            rows[pair_key(task["id"], arm, seed)]["passed"]
        )
    large = {k: sum(tasks.values(), []) for k, tasks in passed.items() if len(tasks) >= FLOOR_TASKS}
    return {
        "floor": sorted(k for k, v in large.items() if not any(v)),
        "ceiling": sorted(k for k, v in large.items() if all(v)),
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
    lines.extend(outcome_table(report))
    if stage == "dev":
        lines.extend(["", f"Selected: {report['winner'] or 'none'}."])
    lines.extend(
        [
            "",
            "Mtok counts generated tokens, including reasoning and failures. Hours sum request latencies.",
            "Intervals use 10,000 paired task resamples. Dev comparisons are exploratory.",
        ]
    )
    if len(seeds := seeds_of(report["config"])) > 1:
        lines.append(
            f"Each task ran with {len(seeds)} seeds. Intervals and Wilcoxon p use task totals. "
            "McNemar p treats all pairs as independent, so prefer Wilcoxon p."
        )
    return "\n".join([*lines, ""])


def outcome_table(report):
    if any("outcomes" not in v for v in report["arms"].values()):
        return []
    lines = [
        "",
        "|Arm|Wrong answer|Reached a limit|No final answer|Limit Δ|Wilcoxon p|Detectable Δ|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, v in report["arms"].items():
        change = "-|-|-" if arm == "stock" else f"{v['capped_delta']:+.1%}|{v['wilcoxon_p']:.5g}|"
        if arm != "stock":
            change += "-" if v["detectable_delta"] is None else f"{v['detectable_delta']:.1%}"
        lines.append(
            f"|{arm}|{v['wrong_rate']:.1%}|{v['capped_rate']:.1%}|{v['no_answer_rate']:.1%}|{change}|"
        )
    for name, text in (("floor", "No run passes"), ("ceiling", "Every run passes")):
        if groups := report["extremes"][name]:
            lines.extend(["", f"{text}: {', '.join(groups)}. Check the tasks before you use these groups."])
    return lines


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
        manifest, panel = source(config.get("panel", "v1")).load(args.cache, config["split"])
        if manifest != config["manifest"]:
            raise ValueError("Manifest changed")
        rows = collect(stream, config, panel)
    seeds = seeds_of(config)
    order = list(trials(config, panel))
    with futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        found = pool.map(lambda t: grade.outcome(t[0], rows[pair_key(t[0]["id"], *t[1:])]), order)
        for (task, arm, seed), outcome in zip(order, found, strict=True):
            rows[pair_key(task["id"], arm, seed)].update(outcome=outcome, passed=outcome == "passed")
    results = {}
    for task in panel:
        for arm in config["arms"]:
            passed = [rows[pair_key(task["id"], arm, s)]["passed"] for s in seeds]
            results.setdefault(task["id"], {})[arm] = passed if len(seeds) > 1 else passed[0]
    arms = {arm: summarize(panel, rows, arm, seeds) for arm in config["arms"]}
    report = {
        "config": config,
        "arms": arms,
        "results": results,
        "extremes": extremes(panel, rows, config),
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
    for sub in (prep, runner):
        sub.add_argument("--panel", choices=("v1", "v2"), default="v1", help="v2 is the hard panel")
    scorer.add_argument(
        "--jobs", type=int, choices=range(1, MAX_CONCURRENCY + 1), default=1, help="Tasks to grade at once"
    )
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
    sampler = runner.add_mutually_exclusive_group()
    sampler.add_argument("--seed", type=int, default=SEED)
    sampler.add_argument("--seeds", nargs="+", type=int, help="Run every task and arm with each seed")
    runner.add_argument("--max-tokens", type=int, default=16384)
    runner.add_argument("--concurrency", type=int, choices=range(1, MAX_CONCURRENCY + 1), default=1)
    runner.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(source(args.panel).prepare(args.cache)["splits"], indent=2))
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
