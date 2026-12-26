#!/usr/bin/env python3
"""Collect paired hard60 responses or grade saved finals offline. See docs/PRO_SYNTHESIS.md."""

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import prime_data as data
import prime_data_v2 as panel
import prime_eval as client
import prime_grade as grade

HARD60 = "e7fc5cfe7ced98b0b7a4d74c4d78538018a0e485c424f4bd6daad1347ce97f15"
WIDTHS = (4, 8, 16)
DOMAINS = ("closed", "mcq", "code")


def frozen(cache, ids):
    names = json.loads(ids.read_bytes())
    if hashlib.sha256(json.dumps(names).encode()).hexdigest() != HARD60:
        raise ValueError("Use the frozen hard60 ID list in its original order.")
    _, tasks = panel.load(cache, "dev")
    by_name = {task["id"]: task for task in tasks}
    ordered = [by_name[name] for name in names]
    buckets = [[task for task in ordered if task["kind"] == kind] for kind in DOMAINS]
    if sum(map(len, buckets)) != 60:
        raise ValueError("Expected 60 math, science or code tasks.")
    return [bucket[i] for i in range(max(map(len, buckets))) for bucket in buckets if i < len(bucket)]


def locked_prefix(tasks, per_domain):
    """A subset always starts at the first frozen round, independent of either model's answers."""
    if type(per_domain) is not int or not 1 <= per_domain <= 20:
        raise ValueError("Use 1 to 20 frozen rounds.")
    selected = tasks[:len(DOMAINS) * per_domain]
    if tuple(t["kind"] for t in selected) != DOMAINS * per_domain:
        raise ValueError("Incomplete or reordered frozen rounds.")
    return selected


def answer(reply):
    if (not isinstance(reply, dict) or reply.get("finish_reason") not in ("stop", "length")
            or not isinstance(reply.get("content"), str) or reply.get("tool_calls")):
        raise ValueError("Expected one text completion with a stop or length reason.")
    return {k: reply[k] for k in ("content", "finish_reason")}


def count_ok(width, branches):
    # Four scouts, then up to twelve additional slots. Refuse a partial or clamped receipt on a fixed-width run.
    expected = {4: {4}, 8: {4, 12}, 16: {4, 16}}
    if (type(width) is not int or width not in expected or not isinstance(branches, list)
            or len(branches) not in expected[width]):
        raise ValueError("Incomplete pro wave. Check the stream limit and the requested width.")


def candidate(trial):
    reply = answer(trial)
    confidence = trial.get("min_win_conf")
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or confidence < 0:
        raise ValueError("Expected finite nonnegative branch confidence.")
    metadata = ("forked", "think_moe_top_k", "prompt_tokens", "completion_tokens")
    if any(k in trial for k in metadata):
        # A branch can stop at EOS before it contributes any completion tokens.
        if (type(trial.get("forked")) is not bool or type(trial.get("think_moe_top_k")) is not int
                or trial["think_moe_top_k"] not in (10, 12, 14, 16)
                or type(trial.get("prompt_tokens")) is not int or trial["prompt_tokens"] <= 0
                or type(trial.get("completion_tokens")) is not int or trial["completion_tokens"] < 0):
            raise ValueError("Invalid branch route, fork or token count.")
        reply.update({k: trial[k] for k in metadata})
    return dict(reply, min_win_conf=confidence)


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def collect(endpoint, task, config, arm, timeout):
    pro = arm == "pro"
    suffix = f"-pro-n{config['width']}" if pro else ""
    seed = config["seed"]
    body = {
        "model": config["model"] + "-prime" + suffix,
        "messages": [{"role": "user", "content": task["prompt"]}],
        "enable_thinking": True,
        "max_tokens": config.get("max_tokens", 16384),
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": seed,
        "crucible_metrics": pro,
    }
    raw, _, wall = client.exchange(endpoint, body, timeout)
    parsed = client.parse(raw, seed)
    receipt = dict(answer(parsed), wall_s=wall, tokens=parsed["completion_tokens"])
    if pro:
        metrics = raw[-1]["usage"].get("crucible_metrics") or {}
        branches = metrics.get("pro_branches") if isinstance(metrics, dict) else None
        if not isinstance(branches, list):
            raise ValueError("Use an evaluation server that returns the sampled branches.")
        count_ok(config["width"], branches)
        receipt["branches"] = [candidate(b) for b in branches]
    return receipt


def live(args, tasks):
    url = urlsplit(args.endpoint)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment or url.path != "/v1/chat/completions"):
        raise ValueError("Use the full chat completions URL without credentials or a query.")
    if not args.model or any(s in args.model.split("-") for s in ("prime", "canon", "pro", "loop")):
        raise ValueError("Use the base model ID.")
    if not 0 <= args.seed < 2**64 or not positive(args.timeout):
        raise ValueError("Use an unsigned 64-bit seed and a positive timeout.")
    budget = getattr(args, "max_tokens", 16384)
    if type(budget) is not int or not 64 <= budget <= 16384:
        raise ValueError("Use a per-pass limit of 64 to 16384 tokens.")
    config = dict(model=args.model, width=args.width, seed=args.seed, hard60=HARD60,
                  tasks=len(tasks), max_tokens=budget)
    # Never overwrite a run. Store final answers, not prompts, hidden reasoning or the endpoint.
    fd = os.open(args.receipts, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        for i, task in enumerate(tasks):
            row = dict(id=task["id"], config=config)
            for arm in (("solo", "pro") if i % 2 == 0 else ("pro", "solo")):
                row[arm] = collect(args.endpoint, task, config, arm, args.timeout)
            stream.write(data.encode(row) + b"\n")
            stream.flush()
            print(f"{i + 1}/{len(tasks)} pairs", file=sys.stderr)


def result(name, kind, solo, synthesis, branches, solo_s, pro_s):
    if not 4 <= len(branches) <= 16 or not all(type(v) is bool for v in [solo, synthesis, *branches]):
        raise ValueError("Each task needs two scored arms and a complete candidate wave.")
    if not positive(solo_s) or not positive(pro_s):
        raise ValueError("Use positive wall times for both arms.")
    return dict(id=name, kind=kind, solo=solo, pro=synthesis, oracle=any(branches),
                n=len(branches), solo_s=solo_s, pro_s=pro_s)


def grade_row(task, packet):
    solo, pro = packet["solo"], packet["pro"]
    branches = pro["branches"]
    count_ok(packet["config"]["width"], branches)
    if any(type(r.get("tokens")) is not int or r["tokens"] <= 0 for r in (solo, pro)):
        raise ValueError("Missing completion token counts.")
    scores = [grade.verify(task, candidate(b)) for b in branches]
    row = result(task["id"], task["kind"], grade.verify(task, answer(solo)), grade.verify(task, answer(pro)),
                 scores, solo["wall_s"], pro["wall_s"])
    return dict(row, solo_tokens=solo["tokens"], pro_tokens=pro["tokens"],
                capped=pro["finish_reason"] == "length", empty=not pro["content"].strip())


def summary(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Use one pair per task.")
    wins = sum(r["pro"] and not r["solo"] for r in rows)
    losses = sum(r["solo"] and not r["pro"] for r in rows)
    rescued = sum(r["pro"] and not r["oracle"] for r in rows)
    lost = sum(r["oracle"] and not r["pro"] for r in rows)
    pairs = [(r["solo"], None, r["pro"], None) for r in rows]
    return {
        "tasks": len(rows),
        "sample_counts": dict(Counter(r["n"] for r in rows)),
        "solo_pass": sum(r["solo"] for r in rows),
        "pro_pass": sum(r["pro"] for r in rows),
        "oracle_pass": sum(r["oracle"] for r in rows),
        "solo_rescued": wins,
        "solo_lost": losses,
        "rescued": rescued,
        "lost": lost,
        "over_oracle_pp": 100 * (rescued - lost) / len(rows),
        "over_solo_pp": 100 * (wins - losses) / len(rows),
        "solo_mcnemar_p": client.mcnemar(wins, losses),
        "oracle_mcnemar_p": client.mcnemar(rescued, lost),
        "solo_delta_ci95_pp": [100 * x for x in client.bootstrap(pairs)["pass_delta"]],
        "mean_solo_s": math.fsum(r["solo_s"] for r in rows) / len(rows),
        "mean_pro_s": math.fsum(r["pro_s"] for r in rows) / len(rows),
        "wall_ratio": sum(r["pro_s"] for r in rows) / sum(r["solo_s"] for r in rows),
    }


def score(path, tasks):
    packets = [json.loads(line, object_pairs_hook=grade.unique) for line in path.read_bytes().splitlines()]
    if [p["id"] for p in packets] != [t["id"] for t in tasks]:
        raise ValueError("Use exactly one receipt per frozen task in collection order.")
    config = packets[0]["config"]
    if (config["hard60"] != HARD60 or config.get("tasks", len(tasks)) != len(tasks)
            or any(p["config"] != config for p in packets)):
        raise ValueError("Do not mix panels or configurations.")
    if any(t["kind"] == "code" for t in tasks) and not grade.sandbox_available():
        raise ValueError("Use the prime grader with its Linux sandbox for code tasks.")
    rows = [grade_row(t, p) for t, p in zip(tasks, packets, strict=True)]
    domains = {k: summary([r for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})}
    totals = {field: sum(row[field] for row in rows) for field in ("solo_tokens", "pro_tokens", "capped", "empty")}
    return dict(config=config, overall=summary(rows), domains=domains, totals=totals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--per-domain", type=int, default=20, help="First N complete frozen rounds (default: 20)")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("live")
    run.add_argument("--endpoint", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--width", choices=WIDTHS, type=int, default=16)
    run.add_argument("--seed", type=int, default=client.SEED)
    run.add_argument("--max-tokens", type=int, default=16384)
    run.add_argument("--timeout", type=float, default=3600)
    run.add_argument("receipts", type=Path)
    commands.add_parser("score").add_argument("receipts", type=Path)
    commands.add_parser("check")
    args = parser.parse_args(argv)
    try:
        tasks = locked_prefix(frozen(args.cache, args.ids), args.per_domain)
        if args.command == "live":
            live(args, tasks)
        elif args.command == "score":
            print(json.dumps(score(args.receipts, tasks), indent=2))
        else:
            print(json.dumps(dict(Counter(task["kind"] for task in tasks))))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
