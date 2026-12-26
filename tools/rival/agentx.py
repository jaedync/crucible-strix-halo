#!/usr/bin/env python3
"""Replay flat Weka traces directly or use the AgentX harness for its full scheduler."""
from __future__ import annotations

import argparse
import hashlib
import random
import shlex
import subprocess
import time
from pathlib import Path

if __package__:
    from . import client, receipts
else:
    import client
    import receipts

PUBLIC_DATASET = "semianalysis_cc_traces_weka_062126"
MAX_LENGTH = 1048576


def length(value):
    if type(value) is not int or not 1 <= value <= MAX_LENGTH:
        raise ValueError("Expected a token count between 1 and 1048576")
    return value


def prompt(row, block_size):
    # Preserve shared blocks without reading user content. Stay inside the Tekken text vocabulary.
    size = length(row["in"])
    tokens = []
    hashes = row["hash_ids"]
    if not isinstance(hashes, list) or not hashes:
        raise ValueError("Expected a nonempty hash_ids array")
    for block in hashes:
        if type(block) not in (int, str):
            raise ValueError("Expected a string or integer block ID")
        seed = hashlib.sha256(str(block).encode()).digest()
        rng = random.Random(seed)
        tokens.extend(rng.randrange(1000, 32000) for _ in range(min(block_size, size - len(tokens))))
        if len(tokens) == size:
            break
    # Weka can omit the final partial block from the recorded block list.
    if size - len(tokens) >= block_size:
        raise ValueError("Missing a full input block")
    if len(tokens) < size:
        rng = random.Random(str(hashes) + ":tail")
        tokens.extend(rng.randrange(1000, 32000) for _ in range(size - len(tokens)))
    return tokens


def replay(api, trace):
    block_size = length(trace["block_size"])
    rows = trace["requests"]
    if not rows or any(row["type"] not in ("n", "s") for row in rows):
        raise ValueError("Use --runner finite for a nested Weka trace")
    first_offset = receipts.number(rows[0]["t"], "timestamp")
    started = time.monotonic()
    total, previous, busy = 0, 0, 0.0
    for row in rows:
        offset = receipts.number(row["t"], "timestamp")
        if offset < previous:
            raise ValueError("Direct replay requires ordered timestamps")
        previous = offset
        count = length(row["out"])
        tokens = prompt(row, block_size)
        if not api.synthetic:
            time.sleep(max(0, started + (offset - first_offset) - time.monotonic()))
        sent = time.monotonic()
        response = api.post("completions", {"prompt": tokens, "temperature": 0, "max_tokens": count,
                                            "ignore_eos": True, "stream": False})
        busy += time.monotonic() - sent
        usage = response["usage"]
        if usage["completion_tokens"] != count or usage["prompt_tokens"] != len(tokens):
            raise ValueError("Server did not honor trace token counts")
        total += count
    return {"synthetic": api.synthetic, "requests": len(rows), "completion_tokens": total,
            "seconds": time.monotonic() - started, "busy_seconds": busy, "ignore_eos": True}


def external(args):
    if args.out:
        raise ValueError("Use --out only for direct replay")
    if not args.dry_run:
        client.HTTP(args.url, args.model)  # Apply the same origin rules before handing off to AIPerf.
    if args.concurrency <= 0:
        raise ValueError("Choose a positive concurrency")
    cmd = ["aiperf", "profile", "--url", args.url or "http://localhost:8000", "--model", args.model,
           "--endpoint-type", "chat", "--streaming", "--extra-inputs", "ignore_eos:true",
           "--concurrency", str(args.concurrency)]
    if args.tokenizer:
        cmd.extend(["--tokenizer", args.tokenizer])
    if args.trace:
        cmd.extend(["--input-file", str(args.trace.resolve())])
    else:
        cmd.extend(["--public-dataset", PUBLIC_DATASET])
    if args.runner == "finite":
        cmd.extend(["--agentic-replay-lifecycle", "finite"])
    else:
        if args.trace:
            raise ValueError("Use --runner finite for local traces")
        cmd.extend(["--scenario", "agentx"])
    if args.dry_run:
        print(shlex.join(cmd))
    else:
        subprocess.run(cmd, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    client.options(parser)
    parser.add_argument("--runner", choices=("direct", "finite", "agentx"), default="direct")
    parser.add_argument("--tokenizer")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.runner != "direct":
            return external(args)
        if args.concurrency != 1:
            parser.error("Use --runner finite for concurrent replay")
        if not args.trace or not args.out:
            parser.error("Direct replay requires --trace and --out")
        receipts.write(args.out, replay(client.connect(args), receipts.read(args.trace)))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
