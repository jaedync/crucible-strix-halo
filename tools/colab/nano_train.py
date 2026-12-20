# SPDX-License-Identifier: Apache-2.0
"""Offline training. Only the overlay projections and RMS gains have gradients."""

import math
import time

import torch
from nano_overlay import Draft
from nano_traces import CONTEXT, atomic, read_manifest, shard, stop_requested
from safetensors import safe_open
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def read_sample(file, i, config, k):
    names = ["ids", "hidden", "prompt", "temperature"] + (["top_ids", "logp"] if k else [])
    row = {key: file.get_tensor(f"{i}.{key}") for key in names}
    n = len(row["ids"])
    p = int(row["prompt"])
    if not 2 <= p < n <= CONTEXT or row["hidden"].shape != (n - 1, config.dim):
        raise ValueError("Bad trace length or hidden shape")
    if row["hidden"].dtype != torch.bfloat16 or not row["hidden"].isfinite().all():
        raise ValueError("Bad hidden states")
    if not 0 <= float(row["temperature"]) <= 1:
        raise ValueError("Bad temperature")
    if k and (
        row["logp"].shape != (n - p, k)
        or row["top_ids"].shape != (n - p, k)
        or not row["logp"].isfinite().all()
    ):
        raise ValueError("Bad top-K trace")
    for name in ["ids"] + (["top_ids"] if k else []):
        t = row[name]
        if t.dtype != torch.int32 or t.min() < 0 or t.max() >= config.vocab_size:
            raise ValueError("Bad token ID")
    return row


def objective(head, h, targets, temp, top_ids, logp):
    # Use raw teacher log probabilities, conditional on the retained support.
    logits = F.linear(h, head).float() / (temp or 1.0)
    ce = F.cross_entropy(logits, targets, reduction="sum")
    if logp is None or not temp:
        return ce
    teacher = (logp / temp).softmax(-1)
    kd = -(teacher * logits.log_softmax(-1).gather(1, top_ids)).sum()
    return 0.5 * (ce + kd)


def loss(draft, row, depth):
    prompt = int(row["prompt"])
    temp = float(row["temperature"])
    row = {k: v.to(draft.head.device) for k, v in row.items()}
    ids = row["ids"].long()
    # Anchor p-2 + token p-1 predicts the first completion token at p.
    n = len(ids) - prompt
    states = draft.rollout(ids[1:-1], row["hidden"][:-1], min(depth, n))
    total = 0
    count = 0
    for i, feedback in enumerate(states):
        for j in range(i, n, 64):
            end = min(j + 64, n)
            sl = slice(j, end)
            top = row["top_ids"][sl].long() if "top_ids" in row else None
            logp = row["logp"][sl] if "logp" in row else None
            begin = prompt - 2 + j - i
            h = feedback[begin : begin + end - j]
            # Recompute logits in backward. Retaining three full [N,262144]
            # distributions would make the peak scale with sequence length.
            total = total + checkpoint(
                objective, draft.head, h, ids[prompt + j : prompt + end], temp, top, logp, use_reentrant=False
            )
            count += end - j
    return total / count


def restore(path, draft, optimizer, recipe):
    if not path.exists():
        return {"step": 0, "shard": 0, "row": 0, "loss": None}
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["recipe"] != recipe:
        raise ValueError("Different training recipe. Use a new run folder.")
    with torch.no_grad():
        for k, v in draft.master.items():
            v.copy_(state["master"][k])
    optimizer.load_state_dict(state["optimizer"])
    return state["cursor"]


def train(args, config):
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Use a positive finite learning rate.")
    if args.device == "cuda":
        from nemochonk_mtp_distill import check_gpu

        check_gpu(capture=False)
    manifest = read_manifest(args.run)
    recipe = {"trace": manifest["recipe"], "lr": args.lr, "depth": args.depth, "run_id": manifest["run_id"]}
    draft = Draft(args.base, config, args.device)
    optimizer = torch.optim.AdamW(draft.master.values(), lr=args.lr, weight_decay=0.0)
    if args.pilot_check:
        with safe_open(shard(args.run, 0), framework="pt") as file:
            probe = read_sample(file, 0, config, recipe["trace"]["top_k"])
        with torch.no_grad():
            before = loss(draft, probe, args.depth).item()

    def result():
        if not args.pilot_check:
            return cursor
        with torch.no_grad():
            after = loss(draft, probe, args.depth).item()
        return dict(cursor, loss_before=before, loss_after=after)

    path = args.run / "train.pt"
    cursor = restore(path, draft, optimizer, recipe)
    index, row = cursor["shard"], cursor["row"]
    sizes = [count for count, _ in manifest["parts"]]
    if (
        not 0 <= index <= len(sizes)
        or not 0 <= row < (sizes + [1])[index]
        or cursor["step"] != sum(sizes[:index]) + row
    ):
        raise ValueError("Training cursor does not match the traces")
    start = time.monotonic()
    tokens = 0

    def save():
        state = {
            "master": draft.master,
            "optimizer": optimizer.state_dict(),
            "recipe": recipe,
            "cursor": cursor,
        }
        atomic(path, lambda tmp: torch.save(state, tmp))
        print(cursor, round(tokens / max(time.monotonic() - start, 1e-6), 1), "completion tok/s", flush=True)

    while cursor["shard"] < manifest["shards"] and (not args.steps or cursor["step"] < args.steps):
        with safe_open(shard(args.run, cursor["shard"]), framework="pt") as file:
            count = int(file.metadata()["count"])
            if count != sizes[cursor["shard"]] or not 0 <= cursor["row"] < count:
                raise ValueError("Invalid shard cursor")
            for i in range(cursor["row"], count):
                row = read_sample(file, i, config, recipe["trace"]["top_k"])
                optimizer.zero_grad(set_to_none=True)
                value = loss(draft, row, args.depth)
                value.backward()
                torch.nn.utils.clip_grad_norm_(draft.master.values(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                tokens += len(row["ids"]) - int(row["prompt"])
                cursor = {
                    "step": cursor["step"] + 1,
                    "shard": cursor["shard"] + int(i + 1 == count),
                    "row": (i + 1) % count,
                    "loss": value.item(),
                }
                done = cursor["step"] == args.steps or cursor["shard"] == manifest["shards"]
                if stop_requested():
                    save()
                    raise InterruptedError("Training checkpoint saved.")
                if done or cursor["step"] % args.save_every == 0:
                    save()
                if done:
                    return result()
    return result()
