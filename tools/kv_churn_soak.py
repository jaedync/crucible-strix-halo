#!/usr/bin/env python3
"""Exercise an isolated crucible serve instance with shared chat histories and tool bursts.

    python3 tools/kv_churn_soak.py --url http://127.0.0.1:8794 --require-ssd

Use a context larger than the longest prefix plus all appended turns. For SSD
coverage start the server with --state-dir and a pool smaller than the working
set. Warm turns must reuse at least 75% of the shared system text. The SSD gate
checks counter changes across this run, not the origin of an individual hit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import http.client
from itertools import pairwise
import json
import math
from pathlib import Path
import random
import sys
import time
from urllib.parse import urlsplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.repro import bench_http
from tools.swarm_soak_lib import percentile, synthetic_lines, tool_specs, validate_target_port


class Client:
    def __init__(self, args):
        self.url = urlsplit(args.url)
        self.timeout = args.timeout
        self.model = args.model
        if not self.model:
            models = self.request("/v1/models")["data"]
            if len(models) != 1:
                raise ValueError("Specify --model for this server")
            self.model = models[0]["id"]
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("Invalid model ID")

    def request(self, path, body=None, *, stream=False):
        connection = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        payload = json.dumps(body).encode() if body else None
        with closing(connection(self.url.hostname, self.url.port, timeout=self.timeout)) as conn:
            start = time.monotonic()
            conn.request("POST" if body else "GET", path, payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"{path}: HTTP {response.status}")
            if stream:
                return bench_http.receive(response, start, thinking=False)
            return json.load(response)

    def count(self, text):
        ids = self.request("/tokenize", dict(model=self.model, content=text))["tokens"]
        if not isinstance(ids, list) or not ids:
            raise ValueError("Invalid /tokenize response")
        return len(ids)

    def text(self, tokens, seed):
        # Calibrate on the served tokenizer. Keep each calibration below the context limit.
        sample = synthetic_lines(random.Random(seed), min(tokens * 4, 4096))
        chars = math.ceil(len(sample) * tokens / self.count(sample))
        if chars > 16 * tokens:
            raise ValueError("Unexpected token density for synthetic source text")
        return synthetic_lines(random.Random(seed), chars)


def counter(obj, name):
    value = obj.get(name)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid KV counter: {name}")
    return value


@dataclass(frozen=True)
class Pool:
    active: int
    spilling: int
    pending: int
    enabled: bool
    spilled: int
    reloaded: int


def pool(client):
    data = client.request("/v1/crucible/kv-pool")
    if data.get("supported") is not True or data.get("schema_version") != 1:
        raise ValueError("Expected a paged KV server with schema version 1")
    pages, spill = data["pages"], data["spill"]
    active = counter(pages, "active_unique_pages")
    spilling = counter(pages, "spilling_pages")
    total = counter(pages, "total_pages")
    # Shared pages are a subset of active pages, not a separate allocation.
    if (not total or counter(pages, "active_shared_pages") > active or
            active + spilling + counter(pages, "cold_cached_pages") + counter(pages, "free_pages") != total):
        raise ValueError("Inconsistent KV page accounting")
    if type(spill.get("enabled")) is not bool:
        raise ValueError("Missing spill status")
    return Pool(active, spilling, counter(spill, "pending_bytes"), spill["enabled"],
                counter(spill, "pages_spilled_total"), counter(spill, "pages_reloaded_total"))


def drain(client, timeout):
    deadline = time.monotonic() + timeout
    while True:
        state = pool(client)
        if not (state.active or state.spilling or state.pending):
            return state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError(f"KV drain failed: active_pages={state.active}, spilling={state.spilling}, "
                             f"pending_bytes={state.pending}")
        time.sleep(min(0.2, remaining))


def tool_turn(agent, turn, text):
    # Replay synthetic tool results. Never execute model output.
    call_id = f"call_{agent}_{turn}"
    path = f"src/agent_{agent}/part_{turn}.py"
    name = tool_specs(1)[0]["function"]["name"]
    call = dict(id=call_id, type="function", function=dict(name=name, arguments=json.dumps(dict(path=path))))
    return [dict(role="user", content=f"Review {path}. Summarize the relevant changes in detail."),
            dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id=call_id, name=name, content=f"{path}\n{text}")]


def complete(client, args, agent, turn, history, tool_text, required):
    messages = history + tool_turn(agent, turn, tool_text)
    body = dict(model=client.model, messages=messages, tools=tool_specs(1), temperature=0,
                max_tokens=args.decode_tokens, stream=True, return_token_ids=True,
                stream_options=dict(include_usage=True), tool_choice="none")
    reply = client.request("/v1/chat/completions", body, stream=True)
    label = f"agent {agent} round {turn}"
    if required and reply["cached_tokens"] == 0:
        raise ValueError(f"{label}: unexpected cold prefill ({reply['prompt_tokens']} prompt tokens)")
    if reply["cached_tokens"] < required:
        raise ValueError(f"{label}: partial hit ({reply['cached_tokens']} cached tokens, expected at least {required})")
    gaps = [(b - a) * 1000 for a, b in pairwise(reply["events"])]
    if not gaps:
        raise ValueError(f"{label}: need at least two decode tokens to measure ITL")
    p95 = percentile(gaps, 95)
    if p95 > args.max_itl_ms:
        raise ValueError(f"{label}: p95 ITL {p95} ms exceeds {args.max_itl_ms} ms")
    assistant = dict(role="assistant", content=reply["content"])
    if reply["reasoning"]:
        assistant["reasoning_content"] = reply["reasoning"]
    return messages + [assistant], gaps, reply["cached_tokens"]


def churn(client, args):
    prefixes = [client.text(n, args.seed + i) for i, n in enumerate((args.min_prefix, args.max_prefix))]
    # A page or a prefill chunk can straddle the system boundary. Allow a quarter
    # of the shared text for alignment, but reject a hit on just the template header.
    required = {prefix: math.ceil(client.count(prefix) * 0.75) for prefix in prefixes}
    tool_chars = len(client.text(args.tool_tokens, args.seed + 2))
    long_count = args.agents - 2
    initial = [[dict(role="system", content=prefixes[i % 2])] if i < long_count else []
               for i in range(args.agents)]
    histories = initial.copy()
    gaps, hits = [], []
    resumes = 0
    last = [-1] * args.agents
    with ThreadPoolExecutor(max_workers=args.agents) as workers:
        for turn in range(args.rounds):
            jobs = {}
            for agent in range(args.agents):
                # Each pause spans a complete wave of competing requests. Resume even the
                # last paused agent. Two independent short lanes inject fresh tool traffic.
                if 0 < turn < args.rounds - 1 and agent == (turn - 1) % long_count:
                    continue
                short = agent >= long_count
                # Fork a long session at the shared system prompt to check cross-agent reuse.
                fork = turn == 1 and agent == long_count - 1
                if fork:
                    history = initial[agent - 1]
                else:
                    history = initial[agent] if short else histories[agent]
                tool = synthetic_lines(random.Random(args.seed + 3 + turn * args.agents + agent), tool_chars)
                minimum = required[history[0]["content"]] if turn and not short else 0
                jobs[agent] = workers.submit(complete, client, args, agent, turn, history, tool, minimum)
            for agent, job in jobs.items():
                histories[agent], intervals, cached = job.result()
                gaps.extend(intervals)
                hits.append(cached)
                resumes += int(last[agent] >= 0 and turn > last[agent] + 1)
                last[agent] = turn
            pool(client)  # Check page conservation while other sessions still have cached state.
    return dict(requests=len(hits), resumes=resumes, cached_tokens=sum(hits), itl_p95_ms=percentile(gaps, 95))


def run(args):
    client = Client(args)
    before = drain(client, args.drain_timeout)
    if args.require_ssd and not before.enabled:
        raise ValueError("Start the server with --state-dir for SSD checks")
    report = churn(client, args)
    after = drain(client, args.drain_timeout)
    spilled, reloaded = after.spilled - before.spilled, after.reloaded - before.reloaded
    if after.enabled != before.enabled or min(spilled, reloaded) < 0:
        raise ValueError("KV telemetry reset during the soak")
    if args.require_ssd and not (spilled and reloaded):
        raise ValueError(f"Expected new SSD spills and reloads: spilled={spilled}, reloaded={reloaded}")
    return dict(report, pages_spilled=spilled, pages_reloaded=reloaded, active_pages=after.active)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8794")
    p.add_argument("--model", help="Default: the single model from /v1/models")
    p.add_argument("--agents", type=int, choices=(6, 7, 8), default=8)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--seed", type=int, default=165)
    p.add_argument("--min-prefix", type=int, default=16384)
    p.add_argument("--max-prefix", type=int, default=81920)
    p.add_argument("--tool-tokens", type=int, default=2048)
    p.add_argument("--decode-tokens", type=int, default=64)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--drain-timeout", type=float, default=30)
    p.add_argument("--max-itl-ms", type=float, default=1000, help="Maximum p95 ITL per request")
    p.add_argument("--require-ssd", action="store_true", help="Require new spills and reloads on the server")
    args = p.parse_args(argv)
    try:
        url = urlsplit(args.url)
        if url.username is not None or url.path not in ("", "/") or url.query or url.fragment:
            p.error("Use a server origin without credentials, path, query or fragment")
        validate_target_port(url=args.url)
    except ValueError:
        p.error("Use an isolated HTTP or HTTPS server. Port 8790 is reserved.")
    if (args.rounds < 3 or args.decode_tokens < 2 or not 0 < args.min_prefix <= args.max_prefix
            or args.tool_tokens < 1 or not all(math.isfinite(n) and n > 0 for n in (args.timeout, args.max_itl_ms))
            or not math.isfinite(args.drain_timeout) or args.drain_timeout < 0):
        p.error("Use at least 3 rounds, 2 decode tokens, ordered positive lengths and valid time limits")
    try:
        print(json.dumps(run(args), sort_keys=True))
    except (OSError, ValueError, http.client.HTTPException, KeyError, TypeError, IndexError, AttributeError) as exc:
        print(f"KV churn failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
