"""OpenAI transports for the benchmark. The mock performs no network I/O."""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
from urllib.parse import urlsplit


def options(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="server origin, without /v1")
    group.add_argument("--dry-run", action="store_true", help="use synthetic replies")
    parser.add_argument("--model", default="crucible")


def connect(args):
    return Mock() if args.dry_run else HTTP(args.url, args.model)


def cached(usage):
    details = usage.get("prompt_tokens_details")
    count = details.get("cached_tokens") if isinstance(details, dict) else None
    return usage.get("cached_tokens") if count is None else count


SHAPES = {"single": (1, 140000, 0, 7), "copy-off": (1, 8192, 0, 7),
          "c4": (4, 40960, 2048, 7), "c8": (8, 8192, 2048, 7), "kld": (1, 4096, 150, 0)}
QUALITY_FLAGS = ("crucible_moe_top_k", "crucible_moe_alpha_norm", "crucible_kv_cache_dtype",
                 "crucible_nemo_trunk_enabled", "lora_enabled", "crucible_ablate_enabled")


def check_server(identity, *, exact, stage=None, trunk=None):
    flags = identity["effective_runtime_flags"]
    if flags["crucible_exact"] is not exact:
        raise ValueError("Check CRUCIBLE_EXACT on the server before collecting this pass")
    shape = tuple(flags.get(k) for k in ("streams", "ctx", "conversation_cache_mib", "lookup"))
    if stage and (shape != SHAPES[stage] or flags.get("vision_enabled") is not False):
        raise ValueError(f"Use the documented text-only server shape for {stage}")
    if stage not in (None, "kld") and flags.get("default_thinking") is not (stage != "copy-off"):
        raise ValueError(f"Check --default-thinking for {stage}")
    if flags.get("crucible_nemo_trunk_enabled"):
        if not trunk or not re.fullmatch("[0-9a-f]{64}", trunk):
            raise ValueError("Supply --trunk-sha256 for the active trunk")
    elif trunk:
        raise ValueError("Server identity reports an inactive trunk")
    manifest = (identity.get("weights") or {}).get("manifest_sha256")
    if not manifest:
        raise ValueError("Server identity requires a checkpoint manifest")
    # Exclude stage-specific scheduling flags, but bind speed and quality to the same weights.
    fields = [identity["version"], identity["commit"], identity["model"]["id"], manifest, trunk,
              *[flags.get(k) for k in QUALITY_FLAGS]]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


class HTTP:
    synthetic = False

    def __init__(self, url, model):
        parsed = urlsplit(url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
            raise ValueError("Use an HTTP(S) origin without a path or credentials")
        self.connection = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        self.host, self.port, self.model = parsed.hostname, parsed.port, model

    def identity(self, *, exact, stage, trunk=None):
        connection = self.connection(self.host, self.port, timeout=30)
        try:
            connection.request("GET", "/v1/identity")
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError("Use a Crucible server with /v1/identity")
            identity = json.load(response)
            return check_server(identity, exact=exact, stage=stage, trunk=trunk)
        finally:
            connection.close()

    def post(self, endpoint, body):
        connection = self.connection(self.host, self.port, timeout=900)
        try:
            encoded = json.dumps({**body, "model": self.model}).encode()
            start = time.monotonic()
            connection.request("POST", "/v1/" + endpoint, encoded, {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"HTTP {response.status} at {endpoint}")
            if body.get("stream"):
                return stream(response, start, ttft_only=body["max_tokens"] <= 32)
            return json.load(response)
        finally:
            connection.close()


def stream(response, start, *, ttft_only=False):
    first = last = usage = finish = None
    content, reasoning = [], []
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError("Server returned a stream error")
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta", {})
            text = delta.get("content") or ""
            think = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if text or think:
                last = time.monotonic()
                if first is None:
                    first = last
                content.append(text)
                reasoning.append(think)
    else:
        raise ValueError("Incomplete event stream")
    if not usage or first is None or (first == last and not ttft_only):
        raise ValueError("Expected usage and timed output events")
    n = usage["completion_tokens"]
    if type(n) is not int or n < 1 or type(usage["prompt_tokens"]) is not int or usage["prompt_tokens"] <= 0:
        raise ValueError("Expected positive token counts")
    count = usage.get("completion_tokens_details", {}).get("reasoning_tokens")
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("Expected a non-negative reasoning token count")
    reply = "".join(content)
    if not count and (any(reasoning) or "[THINK]" in reply):
        count = None  # A missing count must not turn observed reasoning into a no-think win.
    elif count is None:
        count = 0
    return {"prompt_tokens": usage["prompt_tokens"], "tokens": n, "cached": cached(usage),
            "think_tokens": count, "content": reply, "ttft_s": first - start,
            "decode_s": last - first, "finish_reason": finish,
            "tok_s": None if ttft_only else (n - 1) / (last - first)}


class Mock:
    synthetic = True

    def identity(self, *, exact, stage, trunk=None):
        return "mock"

    def post(self, endpoint, body):
        if endpoint == "chat/completions":
            n = body["max_tokens"]
            return {"prompt_tokens": 128, "tokens": n, "cached": 0, "think_tokens": 0, "finish_reason": "length",
                    "content": body["messages"][-1]["content"], "ttft_s": 0.1,
                    "decode_s": (n - 1) / 100, "tok_s": 100}
        size = len(body["prompt"])
        usage = {"prompt_tokens": size, "completion_tokens": body["max_tokens"],
                 "prompt_tokens_details": {"cached_tokens": size - 1 if size % 4 == 2 else 0}}
        if not body.get("logprobs"):
            return {"usage": usage}
        entries = [{"token_id": i, "logprob": -1.0 - i} for i in range(body.get("top_logprobs", 20))]
        step = {"token_id": 0, "top_logprobs": entries}
        return {"usage": usage, "choices": [{"logprobs": {"content": [step]}}]}
