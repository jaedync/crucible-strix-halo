"""Grade edited SQLite files, not assistant claims. Only --live uses the local chat server."""

import argparse
import json
import math
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import agent_soak
from tools.repro import bench_http as http
from tools.repro import bench_power, coding_tasks

SYSTEM = ("Use read, write and test to solve the ticket. Write complete files. "
          "Run test on the public example. Fix any failures and then finish.")
BOOTSTRAP_SEED = 20261211


def tool(name, description, fields):
    parameters = {"type": "object", "required": list(fields), "additionalProperties": False,
                  "properties": {field: {"type": "string"} for field in fields}}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [tool("read", "Read a ticket file.", ["path"]),
         tool("write", "Replace a ticket file with one SQLite SELECT statement.", ["path", "content"]),
         tool("test", "Run the public example on the saved files.", [])]


def apply_calls(task, root, messages, reply, turn):
    """Do not put invalid call JSON back in the next request."""
    valid, times, results = [], [], []
    retry = False
    normalized = agent_soak.stable_call_ids(reply, str(turn))
    for call, arrival in zip(normalized["tool_calls"], reply["call_times"], strict=True):
        f = call["function"]
        try:
            args = json.loads(f["arguments"])
            ok, result = task.call(root, f["name"], args)
        except (ValueError, RecursionError):
            ok = False
        if not ok:
            retry = True
            continue
        valid.append(call)
        times.append(arrival)
        results.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        retry |= f["name"] == "test" and result.startswith("Fail")
    if valid:
        messages.append({"role": "assistant", "content": reply["content"], "tool_calls": valid})
        messages.extend(results)
    if len(valid) != len(reply["tool_calls"]):
        messages.append({"role": "user", "content": "Invalid call. Use only the listed tools and ticket paths."})
    return times, retry


def _turn(client, messages, arm, turn):
    request = http.body(client.model, messages, arm["seed"], arm["max_tokens"], arm["spec"], arm["policy"])
    # Refresh writes a new prefix but does not read an earlier task's state.
    request.update(tools=TOOLS, cache_control="refresh" if turn == 0 else "auto")
    rid = f"{arm['task']}.{arm['seed']}.{arm['mode']}.{turn}"
    reply = client.chat(request, rid)
    if turn == 0 and reply["cached_tokens"]:
        raise ValueError("Expected a cold first turn")
    keys = ("prompt_tokens", "cached_tokens", "completion_tokens", "first_token_s", "max_gap_s", "finish")
    metrics = {k: reply[k] for k in keys}
    metrics.update(request_id=rid, wall_s=reply["end"]-reply["start"])
    return reply, metrics


def attempt(client, task, arm, out):
    start = time.monotonic()
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task.prompt()}]
    turns, calls, retries = [], [], 0
    with tempfile.TemporaryDirectory(dir=out) as directory:
        root = Path(directory)
        task.setup(root)
        for turn in range(arm["turn_limit"]):
            reply, metrics = _turn(client, messages, arm, turn)
            turns.append(metrics)
            if not reply["tool_calls"]:
                break
            times, retry = apply_calls(task, root, messages, reply, turn)
            calls.extend(times)
            if retry and turn+1 < arm["turn_limit"]:
                retries += 1
        # A last-turn edit can solve the ticket even without a final assistant message.
        passed = task.grade(root, public=True) and task.grade(root)
    elapsed = time.monotonic()-start
    cached = sum(t["cached_tokens"] for t in turns)
    prompt = sum(t["prompt_tokens"] for t in turns)
    gaps = [t["max_gap_s"] for t in turns if t["max_gap_s"] is not None]
    return {"passed": passed, "elapsed_s": elapsed, "turns": len(turns), "turn_metrics": turns,
            "first_valid_tool_call_s": min(calls)-start if calls else None, "valid_calls": len(calls),
            "longest_inter_token_gap_s": max(gaps, default=None), "prompt_reuse_rate": cached/prompt,
            "prompt_tokens": prompt, "cached_tokens": cached, "retries": retries}


def _clusters(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key, mode = (row["task"], row["seed"]), row["mode"]
        elapsed = row["elapsed_s"]
        if mode not in http.MODES or mode in pairs[key] or type(row["passed"]) is not bool:
            raise ValueError("Invalid or duplicate task outcome")
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid task duration")
        pairs[key][mode] = row["passed"], elapsed
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Missing task pair")
    groups = defaultdict(list)
    greedy_only = sampled_only = 0
    for (task, _seed), pair in sorted(pairs.items()):
        a, b = pair["greedy"], pair["sampled"]
        greedy_only += a[0] and not b[0]
        sampled_only += b[0] and not a[0]
        groups[task].append((*a, *b))
    totals = [tuple(map(sum, zip(*items, strict=True))) for items in groups.values()]
    return totals, {"tasks": len(groups), "pairs": len(pairs), "greedy_only": greedy_only, "sampled_only": sampled_only}


def _bounds(values):
    values = sorted(values)
    return [values[math.ceil(q*len(values))-1] for q in (0.025, 0.975)]


def paired_bootstrap(rows, draws=5000):
    """Sample whole tasks, including all seeds, both arms and the time of failed attempts."""
    if draws < 1:
        raise ValueError("Use a positive draw count")
    # Raw statistical fixtures have no sensors. A saved series must retain
    # every arm from one card, one regime and one type of sensor.
    if any("power" in row for row in rows):
        first = rows[0].get("power") or {}
        for row in rows:
            reading = row.get("power")
            bench_power.check_power(reading, first.get("power_regime"))
            if any(reading[k] != first[k] for k in ("card", "test_sysfs")):
                raise bench_power.PowerError("Cannot pool different power sources")
    groups, result = _clusters(rows)
    rng = random.Random(BOOTSTRAP_SEED)
    samples = []
    for _ in range(draws):
        block = rng.choices(groups, k=len(groups))
        a, ta, b, tb = map(sum, zip(*block, strict=True))
        samples.append((3600*a/ta, 3600*b/tb))
    a, ta, b, tb = map(sum, zip(*groups, strict=True))
    for i, (mode, count, elapsed) in enumerate((("greedy", a, ta), ("sampled", b, tb))):
        result[mode] = {"passed": count, "elapsed_s": elapsed, "tasks_per_hour": 3600*count/elapsed,
                        "ci95": _bounds([s[i] for s in samples])}
    # Do not drop resamples with a zero denominator. The rate difference always exists.
    result.update(draws=draws, bootstrap_seed=BOOTSTRAP_SEED, difference=3600*(b/tb-a/ta),
                  difference_ci95=_bounds([y-x for x, y in samples]), ratio=(b/tb)/(a/ta) if a else None,
                  ratio_ci95=_bounds([y/x for x, y in samples]) if all(x for x, _ in samples) else None)
    return result


def schedule(args, tasks):
    for i, task in enumerate(tasks):
        for j, seed in enumerate(args.seeds):
            modes = http.MODES if (i+j) % 2 == 0 else http.MODES[::-1]
            for mode in modes:
                yield {"task": task.key, "seed": seed, "mode": mode, "turn_limit": args.turns,
                       "policy": http.sampling(args.family, args.thinking, mode),
                       "spec": 3 if args.family == "glm5" else 7, "max_tokens": args.max_tokens}


def run(args, tasks, plan):
    client, meter, _ = http.prepare(args, plan)
    by_key = {task.key: task for task in tasks}
    results = []
    with (args.out / "rows.jsonl").open("x") as log:
        for arm in plan["arms"]:
            def work(arm=arm):
                return attempt(client, by_key[arm["task"]], arm, args.out)

            row = http.timed_arm(client, meter, log, arm, work)
            bench_power.check_power(row["power"], meter.target)
            results.append(row)
    summary = paired_bootstrap(results, args.draws)
    summary.update(power_regime=meter.target, test_sysfs=meter.test, family=args.family, thinking=args.thinking)
    output = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(output + "\n")
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    http.add_arguments(parser)
    parser.add_argument("--thinking", action="store_true", help="Qwen4 thinking policy")
    parser.add_argument("--tasks", type=int, default=40, help="first N tasks, 1 to 40")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args(argv)
    tasks = coding_tasks.tasks()
    if not 1 <= args.tasks <= len(tasks) or min(args.turns, args.draws, args.max_tokens) <= 0:
        parser.error("Check task, turn, draw and output counts")
    if args.thinking and (args.family != "qwen4" or args.max_tokens < 1280):
        parser.error("Thinking needs Qwen4 and at least 1280 output tokens")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= seed < 2**64 for seed in args.seeds):
        parser.error("Use distinct unsigned 64-bit seeds")
    tasks = tasks[:args.tasks]
    plan = {"family": args.family, "requested_regime": args.power_regime, "draws": args.draws,
            "arms": list(schedule(args, tasks))}
    if args.live:
        run(args, tasks, plan)
    else:
        print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
