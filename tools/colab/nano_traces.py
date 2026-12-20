# SPDX-License-Identifier: Apache-2.0
"""Single-GPU Mistral vLLM capture. A complete shard is the unit of resume."""

import hashlib
import json
import os
import random
import time
import uuid

import torch
from safetensors.torch import save_file

PARAMS_SHA = "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"
CONTEXT = 640


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# (file length, hashed prefix length, SHA-256), as in the Rust admission check.
SNAPSHOT = {
    "params.json": (3908, 3908, PARAMS_SHA),
    "tekken.json": (33528416, 33528416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"),
    "consolidated.safetensors.index.json": (
        5169469,
        5169469,
        "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
    ),
    "consolidated-00001-of-00004.safetensors": (
        19998636842,
        2132128,
        "b8ab3726f7cf96174393661cd101e88de06bc5b60fb8235f82de78496065872d",
    ),
    "consolidated-00002-of-00004.safetensors": (
        19978548978,
        2489568,
        "0028ffb25aaebb42c32db52ba9cd9ade35122b88989f9836f97bc56eea32b60b",
    ),
    "consolidated-00003-of-00004.safetensors": (
        19998712196,
        1880680,
        "af038c1add54b10f1936f9efd14d33848d3d8438540e2319279686d83d58f452",
    ),
    "consolidated-00004-of-00004.safetensors": (
        3314684526,
        228456,
        "b18c9257bd75ed2510d270100f07ea7c3156e299fbc862ec76cbdd5e814ac019",
    ),
}


def check_base(base):
    for name, (length, prefix, sha) in SNAPSHOT.items():
        path = base / name
        with path.open("rb") as f:
            if path.stat().st_size != length or hashlib.sha256(f.read(prefix)).hexdigest() != sha:
                raise ValueError(f"Use the original Nano Preview checkpoint (9cd610c3): {name}")


def atomic(path, write):
    temp = path.with_name(path.name + ".part")
    write(temp)
    temp.replace(path)


def messages(index):
    """Original tasks only. No scraped instructions, benchmarks or evaluation sets."""
    rng = random.Random(index)
    a, b, c = rng.sample(range(13, 998), 3)
    lang = rng.choice(["Python", "Go", "Rust", "C++", "TypeScript", "Java", "Julia"])
    name = rng.choice(["pump", "oven", "dryer", "mixer", "lamp", "fan", "motor"])
    jobs = [
        f"Write a {lang} queue for {a} readings per {name}. Reject gaps over {b} ms. Test wrap-around at sequence {c}.",
        f"A {name} runs for {a} seconds at {b} watts every {a + c} seconds. Derive the daily energy bounds for an unknown start phase.",
        f"Find and fix a race in this {lang} design: {a} writers read a counter, add {b} and store it. Give an interleaving and a test for a limit of {c}.",
        f"Use JSON tool calls to plan an inspection. Available: read(id), compare(id,limit), report(id,notes). Check {name} {a} against limits {b} and {c}. Explain retries.",
        f"For {name} readings with mean {a} and standard deviation {b}, bound the probability of an error over {c} without a distribution assumption. Show units.",
        f"Implement streaming quantiles in {lang} with {a} bins, chunks of {b} readings and a range of 0 to {c}. Explain the approximation.",
        f"Review this Python moving average: def mean(xs): return sum(xs[-{a}:]) / {a}. Handle batches of {b} and missing samples after index {c}.",
        f"Use read_batch(first,count) and reconcile(id) to investigate {a} skipped {name} records, starting at ID {b}. Each request allows {c} records. Show the JSON for each step.",
        f"Write a SQL query for measurements(id,ts,value). Find gaps over {a} minutes on instrument {b} and the longest run of readings above {c}.",
        f"Derive a {lang} unit test for a controller with a {b} ms cycle, a {c} ms delay and a limit of {a} outstanding commands.",
        f"Estimate the slope and residuals for the points (0,{a}), (2,{b}), (5,{c}). Explain whether extrapolation to 12 is reasonable.",
    ]
    constraints = [
        "Give a counterexample before the solution.",
        "Return a short design review.",
        "List the assumptions, then give a numerical check.",
        "Include two edge cases.",
        "Answer as a JSON object with keys result and checks.",
        "Identify one failure mode and its detection method.",
    ]
    extra = rng.choice(constraints)
    chat = [{"role": "user", "content": jobs[index % len(jobs)] + " " + extra}]
    if index % 4 == 1:
        chat.extend(
            [
                {"role": "assistant", "content": "What accuracy do you need?"},
                {
                    "role": "user",
                    "content": f"Use three significant digits. Explain each assumption for {name} number {index}.",
                },
            ]
        )
    return chat


def install_capture(worker):
    # Only the runner knows the request order after chunking and compaction.
    runner = worker.model_runner
    sample = runner.sample_tokens
    runner.nano_rows = []

    def capture(*args, **kwargs):
        state = runner.execute_model_state
        if state is not None:
            batch = state.input_batch
            if batch.num_draft_tokens:
                raise RuntimeError("Disable speculative decoding for trace capture.")
            n = batch.num_tokens
            runner.nano_rows.append(
                (
                    list(batch.req_ids),
                    batch.query_start_loc_np.copy(),
                    batch.input_ids[:n].clone(),
                    state.hidden_states[:n].bfloat16().clone(),
                )
            )
        return sample(*args, **kwargs)

    runner.sample_tokens = capture


def drain_capture(worker):
    # Copy once per batch, not once per decoded token. Check exact IDs below.
    rows = worker.model_runner.nano_rows
    pieces = {}
    for keys, starts, ids, h in rows:
        for key, lo, hi in zip(keys, starts, starts[1:]):
            pieces.setdefault(key, []).append((ids[lo:hi], h[lo:hi]))
    result = {}
    for parts in pieces.values():
        ids, h = zip(*parts)
        prefix = tuple(torch.cat(ids).tolist())
        if prefix in result:
            raise ValueError("Duplicate captured prefix. Reduce the batch size.")
        result[prefix] = torch.cat(h).cpu()
    rows.clear()
    return result


def pack(output, states, temp, k):
    answer = output.outputs[0]
    prompt = list(output.prompt_token_ids)
    ids = prompt + list(answer.token_ids)
    # The final sampled token has not run through the target model.
    h = states.pop(tuple(ids[:-1]), None)
    if h is None or len(prompt) < 2 or len(ids) <= len(prompt) or h.shape != (len(ids) - 1, 3072):
        raise ValueError("Target IDs and captured hidden rows do not match.")
    if not h.isfinite().all() or len(ids) > CONTEXT:
        raise ValueError("Invalid teacher states or context length")
    row = {
        "ids": torch.tensor(ids, dtype=torch.int32),
        "hidden": h,
        "prompt": torch.tensor(len(prompt)),
        "temperature": torch.tensor(temp, dtype=torch.float32),
    }
    if k:
        # Check the sampled token before dropping the optional (K+1)st entry.
        if not answer.logprobs or len(answer.logprobs) != len(answer.token_ids):
            raise ValueError("Missing teacher score rows")
        if any(t not in scores or len(scores) < k for t, scores in zip(answer.token_ids, answer.logprobs)):
            raise ValueError("Misaligned teacher scores")
        pairs = [
            sorted(((t, p.logprob) for t, p in entries.items()), key=lambda x: -x[1])[:k]
            for entries in answer.logprobs
        ]
        row["top_ids"] = torch.tensor([[t for t, _ in p] for p in pairs], dtype=torch.int32)
        row["logp"] = torch.tensor([[v for _, v in p] for p in pairs], dtype=torch.float32)
        if not row["logp"].isfinite().all():
            raise ValueError("Nonfinite teacher scores")
    return row


def temperatures(args, indices):
    return [(0.7 if i % 10 == 8 else 0.0) if args.mix and i % 10 >= 8 else 1.0 for i in indices]


def teacher(args):
    from nemochonk_mtp_distill import check_gpu

    if check_gpu(capture=True) == "packed":
        from nano_teacher import portable_teacher

        return portable_teacher(args)
    # Keep the RPC local. The hook returns CPU tensors, not serializable JSON.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(args.base),
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        language_model_only=True,
        max_model_len=CONTEXT,
        max_num_seqs=args.batch,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.92,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        max_logprobs=32,
        logprobs_mode="raw_logprobs",
        generation_config="vllm",
    )
    llm.collective_rpc(install_capture)

    def generate(args, start):
        indices = range(start, start + args.batch)
        temps = temperatures(args, indices)
        params = [
            SamplingParams(
                temperature=t,
                top_p=args.top_p,
                min_p=args.min_p,
                max_tokens=args.max_new,
                seed=i,
                logprobs=args.top_k or None,
            )
            for i, t in zip(indices, temps)
        ]
        outputs = llm.chat([messages(i) for i in indices], sampling_params=params, use_tqdm=False)
        (states,) = llm.collective_rpc(drain_capture)
        samples = [pack(out, states, t, args.top_k) for out, t in zip(outputs, temps, strict=True)]
        if states:
            raise ValueError("Unexpected extra target rows.")
        return samples

    return generate


def shard(run, index):
    return run / f"trace-{index:06d}.safetensors"


def read_manifest(run):
    p = json.loads((run / "traces.json").read_text())
    if (
        len(p["parts"]) != p["shards"]
        or sum(n for n, _ in p["parts"]) != p["samples"]
        or sum(t for _, t in p["parts"]) != p["tokens"]
        or any(not 0 < n <= t for n, t in p["parts"])
    ):
        raise ValueError("Invalid trace manifest")
    # One directory read avoids a remote stat per Drive file on long runs.
    present = set(run.iterdir())
    for i in range(p["shards"]):
        if shard(run, i) not in present:
            raise ValueError(f"Missing trace shard {i}. Restore it before resuming.")
    return p


def stop_requested():
    marker = os.environ.get("NANO_STOP_FILE")
    return marker is not None and os.path.isfile(marker)


def generate_traces(args):
    if not 0 < args.top_p <= 1 or not 0 <= args.min_p <= 1 or args.batch > 32 or args.max_new > 512:
        raise ValueError("Use top_p in (0,1], min_p in [0,1], batch <=32 and max_new <=512.")
    recipe = {k: getattr(args, k) for k in ("top_p", "min_p", "mix", "top_k", "max_new")}
    recipe.update(version=1, params=PARAMS_SHA)
    manifest = args.run / "traces.json"
    progress = {
        "recipe": recipe,
        "tokens": 0,
        "samples": 0,
        "shards": 0,
        "parts": [],
        "run_id": uuid.uuid4().hex,
    }
    if manifest.exists():
        progress = read_manifest(args.run)
        if progress["recipe"] != recipe:
            raise ValueError("Different trace recipe. Use a new run folder.")
    elif (args.run / "train.pt").exists() or shard(args.run, 0).exists():
        raise ValueError("Missing trace manifest. Restore it or use a new run folder.")
    else:
        # If the first shard lands before a disconnect, retry it from cursor zero.
        atomic(manifest, lambda tmp: tmp.write_text(json.dumps(progress)))
    if progress["tokens"] >= args.tokens:
        return progress
    generate = teacher(args)
    start = time.monotonic()
    before = progress["tokens"]
    while progress["tokens"] < args.tokens:
        if stop_requested():
            raise InterruptedError("Capture stopped at a shard boundary.")
        batch = generate(args, progress["samples"])
        tensors = {f"{i}.{k}": v for i, row in enumerate(batch) for k, v in row.items()}
        path = shard(args.run, progress["shards"])
        size = len(batch)
        atomic(
            path, lambda tmp, data=tensors, count=size: save_file(data, tmp, metadata={"count": str(count)})
        )
        progress["samples"] += len(batch)
        added = sum(len(row["ids"]) - int(row["prompt"]) for row in batch)
        progress["tokens"] += added
        progress["parts"].append((len(batch), added))
        progress["shards"] += 1
        if torch.cuda.is_available():
            progress["peak_reserved_bytes"] = max(
                progress.get("peak_reserved_bytes", 0), torch.cuda.max_memory_reserved()
            )
            if hasattr(generate, "max_sampled_device_bytes"):
                progress["max_sampled_device_bytes"] = max(
                    progress.get("max_sampled_device_bytes") or 0, generate.max_sampled_device_bytes
                )
        atomic(manifest, lambda tmp: tmp.write_text(json.dumps(progress)))
        print(
            path.name,
            progress["tokens"],
            "completion tokens",
            round((progress["tokens"] - before) / max(time.monotonic() - start, 1e-6), 1),
            "tok/s",
            flush=True,
        )
    return progress
