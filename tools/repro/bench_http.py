"""Common loopback client for the paired speed and task tests."""

import hashlib
import json
import platform
import time
from contextlib import closing
from http.client import HTTPConnection
from itertools import pairwise
from pathlib import Path

from tools import agent_soak
from tools.repro import bench_power

FAMILIES = ("qwen4", "glm5", "flash-next")
MODES = ("greedy", "sampled")
# Temperature, top-p, top-k and presence penalty. Explicit neutral values override server defaults.
VENDOR = {
    ("qwen4", True): (1.0, 0.95, 20, 0),
    ("qwen4", False): (0.7, 0.8, 20, 1.5),
    ("glm5", False): (1.0, 0.95, 0, 0),
    ("flash-next", False): (0.7, 0.8, 20, 1.5),
}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sampling(family, thinking, mode):
    if mode not in MODES or (family, thinking) not in VENDOR:
        raise ValueError("Unknown sampling policy")
    t, p, k, penalty = VENDOR[family, thinking] if mode == "sampled" else (0, 1, 0, 0)
    return {"temperature": t, "top_p": p, "top_k": k, "presence_penalty": penalty, "min_p": 0,
            "frequency_penalty": 0, "repetition_penalty": 1, "enable_thinking": thinking}


def body(model, messages, seed, cap, spec, policy):
    return {"model": model, "messages": messages, "spec": spec, "max_tokens": cap, "seed": seed,
            "return_token_ids": True, "stream": True, "stream_options": {"include_usage": True}, **policy}


def _observe(choice, now, ids, events, tools):
    if choice.get("index", 0) != 0:
        raise ValueError("Unexpected second choice")
    if "token_id" in choice:
        token = choice["token_id"]
        if type(token) is not int or token < 0:
            raise ValueError("Invalid token ID")
        ids.append(token)
        events.append(now)
    for call in choice.get("delta", {}).get("tool_calls", []):
        # A name is not an action. Use the arrival of the last argument fragment.
        tools[call.get("index", 0)] = now


def receive(lines, start, thinking, seed=None):
    """Time every ID, including empty deltas and the stop ID, before assembling tool calls."""
    ids, events, chunks, tools = [], [], [], {}
    usage = finish = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        now = time.monotonic()
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        packet = json.loads(data)
        if "error" in packet or usage is not None:
            raise ValueError("Error or extra packet in stream")
        if seed is not None and packet.get("seed", seed) != seed:
            raise ValueError("Server changed the seed")
        for choice in packet.get("choices", []):
            if finish is not None:
                raise ValueError("Extra choice after finish")
            _observe(choice, now, ids, events, tools)
            finish = choice.get("finish_reason")
        usage = packet.get("usage")
        chunks.append(b"data: " + data)
    else:
        raise ValueError("Truncated stream")
    if not ids or not usage or finish not in ("stop", "length", "tool_calls"):
        raise ValueError("Missing token IDs, usage or finish")
    details = usage.get("completion_tokens_details") or {}
    if thinking and (details.get("reasoning_skipped_by") or not details.get("reasoning_tokens")):
        raise ValueError("Server skipped thinking")
    reply = agent_soak.parse_stream(chunks, start)
    p, n, cached = (reply[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens"))
    if (any(type(v) is not int for v in (p, n, cached)) or p < 1 or not 0 <= cached <= p or n != len(ids)):
        raise ValueError("Missing cache count or inconsistent token counts")
    reply.update(start=start, end=now, events=events, token_digest=digest(ids), first_token_s=events[0]-start,
                 max_gap_s=max((b-a for a, b in pairwise(events)), default=None),
                 call_times=[tools[k] for k in sorted(tools)])
    return reply


class Client:
    def __init__(self, port, model):
        self.port, self.model = port, model

    def connection(self):
        return closing(HTTPConnection("127.0.0.1", self.port, timeout=900))

    def json(self, path, request=None):
        with self.connection() as conn:
            payload = None if request is None else json.dumps(request).encode()
            conn.request("GET" if request is None else "POST", path, payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"{path}: HTTP {response.status}")
            return json.loads(response.read())

    def chat(self, request, rid, gate=None):
        payload = json.dumps(request, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json", "X-Client-Request-Id": rid}
        with self.connection() as conn:
            if gate is not None:
                gate.wait(timeout=60)
            start = time.monotonic()
            conn.request("POST", "/v1/chat/completions", payload, headers)
            reply = conn.getresponse()
            if reply.status != 200:
                raise ValueError(f"{rid}: HTTP {reply.status}")
            row = receive(reply, start, request["enable_thinking"], request["seed"])
        if row["completion_tokens"] > request["max_tokens"]:
            raise ValueError("Server exceeded the output cap")
        return row

    def warm(self):
        messages = [{"role": "user", "content": "Write a long example of a sorting algorithm."}]
        request = body(self.model, messages, 0, 128, 0, sampling("qwen4", False, "greedy"))
        self.chat(dict(request, cache_control="bypass"), "warm")


def takes_streams(client, health, count):
    """A paged KV pool has no fixed session count, so its /health leaves the field out and /v1/identity names the pool."""
    sessions = health.get("sessions")
    if sessions is None:
        return client.json("/v1/identity").get("model", {}).get("kv_pool") is True
    return sessions >= count


def add_arguments(parser):
    parser.add_argument("--family", choices=FAMILIES, default="qwen4")
    parser.add_argument("--model", default="crucible", help="served model ID")
    parser.add_argument("--live", action="store_true", help="contact an existing loopback server")
    parser.add_argument("--port", type=int)
    parser.add_argument("--build", help="server build revision")
    parser.add_argument("--pack", help="checkpoint and draft revisions")
    parser.add_argument("--out", type=Path)
    bench_power.add_arguments(parser)


def prepare(args, plan, clients=1):
    if not (args.out and args.build and args.pack and args.port and 1 <= args.port <= 65535):
        raise ValueError("Live runs need --out, --build, --pack and --port")
    meter = bench_power.Meter.from_args(args)
    client = Client(args.port, args.model)
    health = client.json("/health")
    if health.get("status") != "ok" or health.get("context", 0) < 1 or not takes_streams(client, health, clients):
        raise ValueError("Server not ready or too few slots for this matrix")
    if args.model not in [item["id"] for item in client.json("/v1/models")["data"]]:
        raise ValueError("Wrong model ID")
    manifest = dict(plan, build=args.build, pack=args.pack, model=args.model, health=health,
                    platform_profile=meter.profile, power_regime=meter.target, test_sysfs=meter.test,
                    python=platform.python_version(), start_utc=time.strftime("%FT%TZ", time.gmtime()))
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return client, meter, health["context"]


def timed_arm(client, meter, log, arm, work):
    try:
        meter.preheat(client.warm)
        result, power = meter.measure(work)
    except bench_power.PowerError as err:
        print(json.dumps(dict(arm, rejected=True, power=err.record)), file=log, flush=True)
        raise
    row = dict(arm, power=power, **result)
    print(json.dumps(row), file=log, flush=True)
    return row
