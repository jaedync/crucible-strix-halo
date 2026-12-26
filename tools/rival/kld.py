#!/usr/bin/env python3
"""Collect paired Crucible logprobs and verify every cold prefill and true decode position."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path

if __package__:
    from . import client, receipts
else:
    import client
    import receipts

PAIRS = "kld_prefill_decode_1024.jsonl"
EXACT = "kld_exact_{}_prefill_decode_1024.jsonl"
DIVERGENT = "kld_exact_divergent_decode.jsonl"
IDS_PIN = "49e54a02e204682682b6dac70ab00c89542f38f8dc241df0e858d79593d9dd08"
TEKKEN_PIN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
EPS = 1e-12


def positions():
    # Prefixes in each domain nest exactly. Four vectors replace 1,024 copies.
    tokens = receipts.locked("kld_ids.json", IDS_PIN)
    for index in range(256):
        for group, domain in enumerate(receipts.DOMAINS):
            yield group * 256 + index, [1] + tokens[domain][:64 + 4 * index]


def token_map(path):
    if not path or hashlib.sha256(path.read_bytes()).hexdigest() != TEKKEN_PIN:
        raise ValueError("Supply the pinned Tekken v15 file with --tekken")
    vocab = receipts.read(path)
    offset = vocab["config"]["default_num_special_tokens"]
    result = {item["rank"]: item["token_str"] for item in vocab["special_tokens"]}
    for item in vocab["vocab"]:
        result[offset + item["rank"]] = base64.b64decode(item["token_bytes"]).decode(errors="replace")
    return result


def check_dist(dist):
    if not 10 <= len(dist) <= 20 or any(type(v) not in (float, int) or not math.isfinite(v) or v > 0
                                        for v in dist.values()):
        raise ValueError("Expected 10 to 20 finite log probabilities")
    if sum(map(math.exp, dist.values())) > 1.0001:
        raise ValueError("Top probability mass exceeds one")


def distribution(entries, vocab):
    dist = {}
    for entry in entries:
        word = vocab[entry["token_id"]]
        value = entry["logprob"]
        # Distinct byte tokens can decode to the same string in the v2 metric.
        if word not in dist or dist[word] < value:
            dist[word] = value
    check_dist(dist)
    return dist


def request(api, ids, vocab, expected_cached):
    reply = api.post("completions", {"prompt": ids, "temperature": 0, "max_tokens": 1,
                                     "spec": 0, "logprobs": True, "top_logprobs": 20})
    usage = reply["usage"]
    if usage["prompt_tokens"] != len(ids) or client.cached(usage) != expected_cached:
        raise ValueError("Cache mismatch. Use one stream, a fresh cache and the documented cache size")
    step, = reply["choices"][0]["logprobs"]["content"]
    return step["token_id"], distribution(step["top_logprobs"], vocab)


def saved_rows(partial):
    if not partial.exists():
        return []
    # A newline commits one pair. Preserve an interrupted write separately before resuming.
    data = partial.read_bytes()
    if data and not data.endswith(b"\n"):
        completed = data.rfind(b"\n") + 1
        with tempfile.NamedTemporaryFile(dir=partial.parent, prefix="interrupted-", delete=False) as backup:
            backup.write(data[completed:])
        with partial.open("r+b") as output:
            output.truncate(completed)
    return list(records(partial))


def collect(api, directory, tekken, *, exact, trunk=None):
    target = directory / (EXACT.format("bos") if exact else PAIRS)
    if target.exists():
        raise ValueError("Use a new directory for a new collection")
    build_id = api.identity(exact=exact, stage="kld", trunk=trunk)
    vocab = {i: str(i) for i in range(20)} if api.synthetic else token_map(tekken)
    directory.mkdir(parents=True, exist_ok=True)
    prior = load_pairs(directory / PAIRS, "bos", paired=True) if exact else None
    partial = target.with_suffix(".jsonl.partial")
    done = saved_rows(partial)
    if len(done) > 1024:
        raise ValueError("Too many saved KLD rows")
    with partial.open("a", encoding="utf-8") as output:
        for index, (pid, prefix) in enumerate(positions()):
            key = {"pos_id": pid, "build_id": build_id, "dataset_sha256": receipts.DATASET,
                   "exact": exact, "synthetic": api.synthetic}
            if exact:
                key["conditioned_on"] = prior[pid]["y0_token_id"]
            if index < len(done):
                if not key.items() <= done[index].items():
                    raise ValueError("Saved KLD rows do not match this collection")
                continue
            y0, prefill = request(api, prefix, vocab, 0)
            # Condition the exact pass on the candidate token even if the argmax differs.
            _, decode = request(api, prefix + [key.get("conditioned_on", y0)], vocab, len(prefix))
            row = {**key, "domain": receipts.DOMAINS[pid // 256], "alignment_ok": True,
                   "prompt_tokens": len(prefix), "cached_tokens": 0, "decode_prompt_tokens": len(prefix) + 1,
                   "decode_cached_tokens": len(prefix), "y0_token_id": y0,
                   "prefill_top_logprobs": prefill, "prefill_top1": max(prefill, key=prefill.get),
                   "decode_top_logprobs": decode, "decode_top1": max(decode, key=decode.get)}
            output.write(json.dumps(row, allow_nan=False) + "\n")
            output.flush()
    partial.replace(target)


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line, object_pairs_hook=receipts.unique)


def load_pairs(path, mode, *, paired, reference=False):
    result = {}
    for row in records(path):
        pid = row["pos_id"]
        if type(pid) is not int or not 0 <= pid < 1024 or pid in result:
            raise ValueError("Invalid or duplicate position ID")
        length = 64 + (pid % 256) * 4 + int(mode == "bos")
        if (row["domain"] != receipts.DOMAINS[pid // 256] or row["alignment_ok"] is not True
                or row["prompt_tokens"] != length or type(row["y0_token_id"]) is not int):
            raise ValueError(f"Position {pid} does not match the dataset")
        if not reference and row["cached_tokens"] != 0:
            raise ValueError(f"Position {pid} is not cold")
        if paired and (row["decode_cached_tokens"] != length or row["decode_prompt_tokens"] != length + 1):
            raise ValueError(f"Position {pid} is not a one-token decode")
        if row.get("exact", reference) is not reference or row.get("dataset_sha256", receipts.DATASET) != receipts.DATASET:
            raise ValueError("Wrong KLD role or dataset")
        result[pid] = row
    if len({row.get("build_id") for row in result.values()}) != 1:
        raise ValueError("Mixed builds in one KLD file")
    if len(result) != 1024:
        raise ValueError("Expected all 1,024 positions")
    return result


def kl(reference, candidate):
    # Preserve the v2 20-token plus tail estimator, including the missing-token floor.
    p = {k: math.exp(v) for k, v in reference.items()}
    q = {k: math.exp(v) for k, v in candidate.items()}
    p_tail = max(0.0, 1 - sum(p.values()))
    q_tail = max(EPS, 1 - sum(q.values()))
    floor = min(min(q.values()), q_tail)
    value = 0.0
    for key, mass in p.items():
        if mass:
            value += mass * math.log(mass / max(EPS, q.get(key, floor)))
    if p_tail > EPS:
        value += p_tail * math.log(p_tail / q_tail)
    return max(0.0, value)


def measure(reference, candidate, phase):
    key = phase + "_top_logprobs"
    ref, cand = reference.get(key), candidate.get(key)
    if not ref or not cand:
        raise ValueError(f"Missing {phase} probabilities")
    check_dist(ref)
    check_dist(cand)
    return kl(ref, cand), math.exp(max(ref.values())), max(ref, key=ref.get) == max(cand, key=cand.get)


def summarize(points):
    values = sorted(p[0] for p in points)
    count = len(values)
    n = round(count * 0.05)
    fork = sorted(points, key=lambda p: p[1])[:n]
    return {"positions": count, "kl_positions": count, "kl_mean": round(statistics.mean(values), 6),
            "kl_p95": round(values[round(0.95 * (count - 1))], 6),
            "kl_p99": round(values[round(0.99 * (count - 1))], 6),
            "fork_bot05_n": n, "fork_bot05_kl_mean": round(statistics.mean(p[0] for p in fork), 6),
            "top1_agreement_pct": round(100 * sum(p[2] for p in points) / count, 2)}


def score(candidate, reference, mode="bos", *, paired=True):
    candidates = load_pairs(candidate, mode, paired=paired)
    base = load_pairs(reference / EXACT.format(mode), mode, paired=False, reference=True)
    variants = {}
    if (reference / DIVERGENT).exists():
        for row in records(reference / DIVERGENT):
            key = row["bos_mode"], row["pos_id"], row["y0_token_id"]
            if key in variants:
                raise ValueError("Duplicate divergent reference")
            variants[key] = row
    points = {phase: [] for phase in receipts.PHASES}
    divergent = 0
    for pid in range(1024):
        cand, ref = candidates[pid], base[pid]
        points["prefill"].append(measure(ref, cand, "prefill"))
        token = cand["y0_token_id"]
        divergent += token != ref["y0_token_id"]
        if token != ref.get("conditioned_on", ref["y0_token_id"]):
            ref = variants.get((mode, pid, token))
            if not ref:
                raise ValueError(f"Missing divergent reference at position {pid}")
        points["decode"].append(measure(ref, cand, "decode"))
    synthetic = any(row.get("synthetic") for rows in (base, candidates) for row in rows.values())
    result = {"dataset_sha256": receipts.DATASET, "synthetic": synthetic,
              "build_id": candidates[0].get("build_id"), "reference_id": base[0].get("build_id")}
    for phase, table in receipts.PHASES.items():
        domains = {d: summarize(points[phase][i*256:(i+1)*256]) for i, d in enumerate(receipts.DOMAINS)}
        stats = {"bos_mode": mode, "overall": summarize(points[phase]), "by_domain": domains}
        if phase == "decode":
            stats.update(agreed_y0_positions=1024-divergent, divergent_y0_scored=divergent, divergent_y0_missing=0)
        result[table] = {"crucible": stats}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for task in ("candidate", "exact", "verify"):
        sub = tasks.add_parser(task)
        sub.add_argument("directory", type=Path)
        if task != "verify":
            client.options(sub)
            sub.add_argument("--tekken", type=Path)
            sub.add_argument("--trunk-sha256", help="digest of the active trunk weights")
        else:
            sub.add_argument("--reference", type=Path)
    args = parser.parse_args()
    directory = args.directory
    try:
        if args.task == "verify":
            result = score(directory / PAIRS, args.reference or directory)
            output = directory / "post_analysis_summary.json"
            if output.exists():
                raise ValueError("Keep the existing summary. Verify a copy in a new directory")
            receipts.write(output, result)
        else:
            collect(client.connect(args), directory, args.tekken, exact=args.task == "exact", trunk=args.trunk_sha256)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
