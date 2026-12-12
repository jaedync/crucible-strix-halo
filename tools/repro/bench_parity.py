"""Plan matched greedy and sampled waves. Only --live contacts a local server."""

import argparse
import json
import math
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from statistics import median

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import bench_prompts
from tools.h2h_decode import MIN_WINDOW_S
from tools.repro import bench_http as http
from tools.repro import bench_power

CLIENTS = (1, 4, 8, 12, 16)


def cases(args):
    depth = 3 if args.family == "glm5" else 7
    thinking = args.thinking or ("both" if args.family == "qwen4" else "off")
    for think in ([False, True] if thinking == "both" else [thinking == "on"]):
        cap = args.max_tokens or (2048 if think else 384)
        for clients in args.clients:
            for mode in http.MODES:
                policy = http.sampling(args.family, think, mode)
                for rep in range(args.reps):
                    # Reverse the pair each time. Never compare across different samplers.
                    for spec in ((0, depth) if rep % 2 == 0 else (depth, 0)):
                        yield {"family": args.family, "mode": mode, "thinking": think, "policy": policy,
                               "clients": clients, "rep": rep, "spec": spec, "max_tokens": cap,
                               "natural_stop": args.natural_stop, "target_prompt": args.prompt_tokens}


def score(rows):
    """The aggregate clocks have different numerators. Never add individual rates."""
    if not rows:
        raise ValueError("Empty wave")
    for row in rows:
        times = row["events"]
        if (len(times) < 2 or not 0 <= row["start"] <= times[0] < times[-1] <= row["end"]
                or any(not a <= b for a, b in pairwise(times))):
            raise ValueError("Missing IDs or invalid timestamps")
    lo = max(row["events"][0] for row in rows)
    hi = min(row["events"][-1] for row in rows)
    if hi <= lo or hi-lo < MIN_WINDOW_S:
        raise ValueError("Common decode interval too short for a steady result")
    count = sum(lo < t <= hi for row in rows for t in row["events"])
    total = sum(len(row["events"]) for row in rows)
    dec = max(row["events"][-1] for row in rows) - min(row["events"][0] for row in rows)
    wall = max(row["end"] for row in rows) - min(row["start"] for row in rows)
    ttft = sorted(row["events"][0]-row["start"] for row in rows)
    return {"steady_s": hi-lo, "steady_tok_s": count/(hi-lo), "wall_tok_s": total/wall,
            "decode_tok_s": (total-len(rows))/dec, "completion_tokens": total,
            "ttft_p50_s": median(ttft), "ttft_p95_s": ttft[math.ceil(.95*len(rows))-1]}


def requests(client, arm, context):
    # Use the running model's own chat template. A text budget is not a token count.
    text = bench_prompts.build_prompt_text("code", arm["target_prompt"])
    prompts = set()
    for lane in range(arm["clients"]):
        messages = [{"role": "user", "content": f"Ticket {lane:02d}.\n{text}"}]
        seed = 42 + arm["rep"] * 100 + lane
        request = http.body(client.model, messages, seed, arm["max_tokens"], arm["spec"], arm["policy"])
        request["cache_control"] = "bypass"
        ids = client.json("/tokenize", request)["tokens"]
        if not ids or len(ids)+arm["max_tokens"] > context or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Invalid prompt or insufficient context")
        prompt_hash = http.digest(ids)
        if prompt_hash in prompts:
            raise ValueError("Duplicate prompt in wave")
        prompts.add(prompt_hash)
        rid = f"{http.digest(arm)[:16]}.{lane}"
        yield request, rid, prompt_hash, len(ids)


def wave(client, jobs, natural_stop):
    gate = threading.Barrier(len(jobs))

    def send(job):
        request, rid, prompt_hash, p = job
        row = client.chat(request, rid, gate)
        if row["cached_tokens"] != 0 or row["prompt_tokens"] != p:
            raise ValueError(f"{rid}: cold cache or prompt count mismatch")
        if row["finish"] not in ("length", "stop"):
            raise ValueError(f"{rid}: unexpected finish")
        if not natural_stop and row["completion_tokens"] != request["max_tokens"]:
            raise ValueError(f"{rid}: early stop in fixed-length wave")
        keys = ("start", "end", "events", "token_digest", "finish", "cached_tokens", "prompt_tokens", "completion_tokens")
        return {"rid": rid, "prompt_hash": prompt_hash, "request_hash": http.digest(request),
                "seed": request["seed"], **{k: row[k] for k in keys}}

    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(send, jobs))
    return {"requests": rows, "stats": score(rows)}


def check_pair(a, b):
    if min(a["spec"], b["spec"]) != 0 or a["spec"] == b["spec"]:
        raise ValueError("Expected a serial and a speculative arm")
    keys = ("prompt_hash", "seed", "token_digest", "finish", "completion_tokens")
    for x, y in zip(a["requests"], b["requests"], strict=True):
        if any(x[k] != y[k] for k in keys):
            raise ValueError(f"Serial and speculative tokens or inputs differ: {x['rid']} and {y['rid']}")


def _aggregate(rows):
    medians = {k: median(r["stats"][k] for r in rows) for k in rows[0]["stats"]}
    requests = [q for r in rows for q in r["requests"]]
    times = sorted(q["events"][0]-q["start"] for q in requests)
    counts = [q["prompt_tokens"] for q in requests]
    return dict(medians, ttft_p50_s=median(times), ttft_p95_s=times[math.ceil(.95*len(times))-1],
                input_min=min(counts), input_max=max(counts), pairs=len(rows))


def summarize(records, expected):
    if not records:
        raise ValueError("No timed arms")
    groups, pairs, prompts = defaultdict(list), defaultdict(list), {}
    sources = set()
    for row in records:
        bench_power.check_power(row["power"], expected)
        sources.add((row["family"], row["power"]["test_sysfs"], row["power"]["card"], row["natural_stop"]))
        if len(sources) != 1 or len(row["requests"]) != row["clients"]:
            raise ValueError("Mixed sources or incomplete wave")
        shape = (row["thinking"], row["clients"], row["target_prompt"], row["max_tokens"])
        policy = http.sampling(row["family"], row["thinking"], row["mode"])
        if row["policy"] != policy:
            raise ValueError("Unexpected sampler")
        for i, q in enumerate(row["requests"]):
            key = (*shape, row["rep"], i)
            signature = q["prompt_hash"], q["seed"]
            if prompts.setdefault(key, signature) != signature:
                raise ValueError("Different prompts or seeds across policies")
        pairs[*shape, row["mode"], row["rep"]].append(row)
        groups[*shape, row["mode"], row["spec"]].append(row)
    for pair in pairs.values():
        if len(pair) != 2:
            raise ValueError("Unpaired or duplicate arm")
        check_pair(*pair)
    return [dict(_aggregate(rows), thinking=think, clients=c, max_tokens=n, mode=mode, spec=spec)
            for (think, c, _target, n, mode, spec), rows in groups.items()]


def render(args, meter, summary):
    prefix = "Test sensors: " if meter.test else ""
    lengths = "natural stop" if args.natural_stop else "fixed length"
    lines = [f"# {prefix}{args.family}, {meter.target}, {lengths}", "",
             "Rates use tokens/s. The TTFT columns use seconds. Each serial and speculative pair matched by token ID.", "",
             "| Policy | Thinking | Clients | Draft depth | Input | Cap | Median total output | Steady | Decode | Wall | TTFT p50 / p95 | Pairs |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['mode']} | {r['thinking']} | {r['clients']} | {r['spec']} | "
                     f"{r['input_min']}..{r['input_max']} | {r['max_tokens']} | {r['completion_tokens']:g} | "
                     f"{r['steady_tok_s']:.2f} | {r['decode_tok_s']:.2f} | {r['wall_tok_s']:.2f} | "
                     f"{r['ttft_p50_s']:.4f} / {r['ttft_p95_s']:.4f} | {r['pairs']} |")
    return "\n".join(lines) + "\n"


def run(args, plan):
    client, meter, context = http.prepare(args, plan, max(args.clients))
    records = []
    with (args.out / "rows.jsonl").open("x") as log:
        for arm in plan["arms"]:
            jobs = list(requests(client, arm, context))
            row = http.timed_arm(client, meter, log, arm, lambda jobs=jobs: wave(client, jobs, args.natural_stop))
            records.append(row)
            if len(records) % 2 == 0:
                check_pair(*records[-2:])
    summary = summarize(records, meter.target)
    table = render(args, meter, summary)
    (args.out / "tables.md").write_text(table)
    print(table)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    http.add_arguments(parser)
    parser.add_argument("--clients", type=int, nargs="+", choices=CLIENTS, default=CLIENTS)
    parser.add_argument("--reps", type=int, default=6, help="number of pairs per cell")
    parser.add_argument("--thinking", choices=("on", "off", "both"))
    parser.add_argument("--prompt-tokens", type=int, default=512, help="approximate input length before chat formatting")
    parser.add_argument("--max-tokens", type=int, help="default 384, or 2048 for thinking")
    parser.add_argument("--natural-stop", action="store_true", help="allow early EOS in a separate table")
    args = parser.parse_args(argv)
    if len(set(args.clients)) != len(args.clients) or args.reps < 1 or args.prompt_tokens < 256:
        parser.error("Use unique client counts, positive repetitions and at least 256 input tokens")
    if args.family != "qwen4" and args.thinking not in (None, "off"):
        parser.error("Thinking rows use Qwen4")
    if args.max_tokens is not None:
        minimum = 1280 if args.family == "qwen4" and args.thinking != "off" else 2
        if args.max_tokens < minimum:
            parser.error(f"Use at least {minimum} output tokens for this mode")
    plan = {"requested_regime": args.power_regime, "arms": list(cases(args))}
    if args.live:
        run(args, plan)
    else:
        print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
