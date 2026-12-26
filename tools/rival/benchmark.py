#!/usr/bin/env python3
"""Collect the locked speed matrix from an already running Crucible server."""
from __future__ import annotations

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import client, corpus, receipts
else:
    import client
    import corpus
    import receipts

MODES = {"greedy": corpus.GREEDY, "sampled": corpus.VENDOR_SAMPLED}
STAGES = ("single", "copy-off", "c4", "c8")


def chat(api, prompt, limit, seed, sampling="greedy", **extra):
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    row = api.post("chat/completions", {"messages": messages, "max_tokens": limit, "seed": seed,
                   "stream": True, "stream_options": {"include_usage": True}, **MODES[sampling], **extra})
    # The long reasoning arm stops naturally. Every short decode used the full budget in v2.
    minimum = {256: 256, 512: 512, 4096: 3000}.get(limit, 1)
    if not minimum <= row["tokens"] <= limit:
        raise ValueError(f"Invalid reply length: {row['tokens']} for limit {limit}")
    return row


def counts(row):
    return {key: row[key] for key in ("tokens", "prompt_tokens", "finish_reason")}


def rates(key, values):
    return {key: round(statistics.median(values), 2), "trials": values}


def cold(api, source, size):
    trials, times, outputs = [], [], []
    for i in range(2 if size == "128k" else 3):
        nonce = f"Nonce: rv26-cruc_v0582-{size}-{i+1}-{int(time.time()) % 100000:05d}\n"
        r = chat(api, nonce + source[:corpus.SIZES[size]], 8, 700 + i, cache_control="bypass")
        if r["cached"] != 0:
            raise ValueError("Expected zero cached tokens on a cold prompt")
        ttft = max(0.0001, round(r["ttft_s"], 4))
        outputs.append(counts(r))
        times.append(ttft)
        trials.append(round(r["prompt_tokens"] / ttft, 2))
    return {**rates("tok_s", trials), "ttft_s": round(statistics.median(times), 4),
            "cached_tokens_max": 0, "outputs": outputs}


def c1(api, limit, mode, seed, repeats):
    trials, outputs = [], []
    for trial in range(repeats):
        streams = [chat(api, prompt, limit, seed + trial * 10 + i, mode)
                   for i, (_, prompt) in enumerate(corpus.PROMPTS_8[:3])]
        outputs.extend(map(counts, streams))
        decoded = sum(r["tokens"] - 1 for r in streams)
        duration = sum(max(0.000001, round(r["decode_s"], 4)) for r in streams)
        trials.append(round(decoded / duration, 2))
    return {**rates("tok_s", trials), "outputs": outputs}


def copy(api, source, *, thinking):
    extra = {} if thinking else {"enable_thinking": False}
    prompt = corpus.copy_prompt(source)
    rows = [chat(api, prompt, 256, 900 + trial, **extra) for trial in range(3)]
    if not thinking and any(row["think_tokens"] is None for row in rows):
        raise ValueError("Expected reasoning token counts for the no-think copy arm")
    result = rates("tok_s", [round(row["tok_s"], 2) for row in rows])
    first = source.splitlines()[0]
    result.update(runs=3, outputs=list(map(counts, rows)), verbatim_hits=sum(first in row["content"] for row in rows))
    if not thinking:
        thinking_counts = [row["think_tokens"] for row in rows]
        result.update(think_tokens_median=statistics.median(thinking_counts), think_tokens_max=max(thinking_counts))
    return result


def single(api, source, cells):
    measured = dict(cells.get("cold_prefill", {}))
    for size in corpus.SIZES:
        if size not in measured:
            measured[size] = cold(api, source, size)
            yield "cold_prefill", dict(measured)
    for limit, mode, seed, repeats in ((512, "greedy", 120, 3), (512, "sampled", 150, 3),
                                       (4096, "greedy", 500, 1), (4096, "sampled", 510, 2)):
        key = f"c1_{limit}_{mode}"
        if key not in cells:
            yield key, c1(api, limit, mode, seed, repeats)
    if "copy_t0" not in cells:
        yield "copy_t0", copy(api, source, thinking=True)


def concurrent(api, count, arm, mode, seed):
    trials, outputs = [], []
    for trial in range(3):
        prompts = [corpus.PROMPTS_8[1][1]] * count
        if arm == "diverse":
            prompts = [f"[S{i}:T{trial}] " + corpus.PROMPTS_8[i][1] for i in range(count)]
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = [pool.submit(chat, api, prompt, 256, seed + trial * 20 + i, mode)
                       for i, prompt in enumerate(prompts)]
            streams = [future.result() for future in futures]
        wall = time.monotonic() - start
        outputs.extend(map(counts, streams))
        trials.append(round(sum(r["tokens"] for r in streams) / wall, 2))
    return {**rates("e2e_tok_s", trials), "outputs": outputs}


def warm(api, source):
    prime = (f"Agentic 32K session cruc_v0582-{int(time.time()) % 100000:05d}:\n"
             + source[:corpus.SIZES["32k"]] + "\nAcknowledge the repository snapshot in one short sentence.")
    messages = [{"role": "user", "content": prime}]
    reply = chat(api, messages, 32, 800)["content"].strip() or "Repository snapshot acknowledged."
    tail = source[-30000:]
    turns = []
    for idx, question in enumerate(corpus.MULTITURN_QUESTIONS):
        offset = idx * 5000
        followup = f"Follow-up diff {idx + 1}:\n{tail[offset:offset+1950]}\n\n{question}"
        messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": followup}])
        r = chat(api, messages, 256, 810 + idx)
        reply = r["content"].strip() or "Reviewed."
        turns.append({**counts(r), "turn": idx + 1, "warm_ttft_ms": round(r["ttft_s"] * 1000, 1),
                      "decode_tok_s": round(r["tok_s"], 2), "cached_tokens": r["cached"]})
    return {"turns": turns}


def stage(api, source, name, cells):
    chat(api, "Hello.", 8, 1)
    if name == "single":
        yield from single(api, source, cells)
        return
    if name == "copy-off":
        if "copy_t0_nothink" not in cells:
            yield "copy_t0_nothink", copy(api, source, thinking=False)
        return
    count = int(name[1])
    seeds = (220, 260, 300, 340) if count == 4 else (420, 480, 540, 600)
    arms = [(arm, mode) for arm in ("diverse", "identical") for mode in MODES]
    for (arm, mode), seed in zip(arms, seeds):
        key = f"{name}_{arm}_{mode}"
        if key not in cells:
            yield key, concurrent(api, count, arm, mode, seed)
    if count == 4 and "warm_multiturn_32k" not in cells:
        yield "warm_multiturn_32k", warm(api, source)


def run(args):
    api = client.connect(args)
    if not api.synthetic and args.stage == "all":
        raise ValueError("Select one --stage for the active server shape")
    if api.synthetic and not args.corpus:
        source = "public mock source\n" * 30000
    else:
        source = corpus.load(args.corpus)
    args.directory.mkdir(parents=True, exist_ok=True)
    output = args.directory / "benchmark_results.json"
    build_id = api.identity(exact=False, stage=args.stage, trunk=args.trunk_sha256)
    results = receipts.read(output) if output.exists() else {
        "engine": "crucible", "build_id": build_id, "synthetic": api.synthetic, "cells": {}, "stages": [], "complete": False,
        "corpus_sha256": None if api.synthetic else corpus.SHA256}
    stages = STAGES if args.stage == "all" else (args.stage,)
    if (api.synthetic != results["synthetic"] or results["build_id"] != build_id
            or set(stages).intersection(results["stages"])):
        raise ValueError("Use a new directory for a different run")
    for name in stages:
        if name == "single" and not api.synthetic and "idle_gtt_mib" not in results:
            if not args.gtt:
                raise ValueError("Supply the GPU mem_info_gtt_used file with --gtt")
            results["idle_gtt_mib"] = round(int(args.gtt.read_text()) / 2**20, 1)
        for key, value in stage(api, source, name, results["cells"]):
            results["cells"][key] = value
            receipts.write(output, results)
        results["stages"].append(name)
        results["complete"] = set(results["stages"]) == set(STAGES)
        receipts.write(output, results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--trunk-sha256", help="digest of the active trunk weights")
    parser.add_argument("--corpus", type=Path, help="text exported by corpus.py")
    parser.add_argument("--gtt", type=Path, help="idle GTT byte counter")
    client.options(parser)
    try:
        run(parser.parse_args(argv))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
