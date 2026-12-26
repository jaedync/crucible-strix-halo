"""Read only benchmark fields. Raw receipts can include machine details or model output."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path

DOMAINS = ("prose", "code", "math", "tool")
PHASES = {"prefill": "prefill_kld_1024", "decode": "decode_kld_all_1024"}
QUALITY = ("kl_mean", "kl_p95", "kl_p99", "fork_bot05_kl_mean", "top1_agreement_pct")
DATASET = "9c00b97389f76fdac8ec2d706ecf1d038380ab1f1e867da84fcd2e9a61ef8c26"


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def read(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    return data


def write(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    pending = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as temp:
            pending = Path(temp.name)
            temp.write(payload)
        pending.replace(path)
    except BaseException:
        if pending is not None:
            pending.unlink(missing_ok=True)
        raise


def locked(filename, digest):
    path = Path(__file__).with_name(filename)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Check the pinned file: {filename}")
    return read(path)


def number(value, key, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError(f"Invalid value for {key}")
    return value


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a non-negative integer count")
    return value


def slope(metrics):
    start = number(metrics["cold_16k"], "16K rate", positive=True)
    end = number(metrics["cold_128k"], "128K rate", positive=True)
    return 100 * (1 - end / start)


def quality(summary, label=None):
    if summary.get("synthetic") or summary.get("dataset_sha256", DATASET) != DATASET:
        raise ValueError("Supply measured KLD for the pinned dataset")
    if not label:
        names = [k for k in summary.get(PHASES["prefill"], {}) if k.startswith("crucible")]
        if len(names) != 1:
            raise ValueError("Choose one candidate with --label")
        label = names[0]
    out = {}
    for phase, key in PHASES.items():
        row = summary.get(key, {}).get(label)
        if not row or row.get("bos_mode") != "bos":
            raise ValueError(f"Expected a BOS-matched {phase} result")
        aggregate = row["overall"]
        require_count(aggregate, 1024)
        if count(aggregate.get("fork_bot05_n")) != 51:
            raise ValueError("Expected 51 low-confidence positions")
        if phase == "decode":
            counts = [count(row.get(k)) for k in ("divergent_y0_scored", "agreed_y0_positions")]
            if count(row.get("divergent_y0_missing")) != 0 or sum(counts) != 1024:
                raise ValueError("Score all 1,024 decode positions, including divergent tokens")
        for metric in QUALITY:
            out[f"{phase}_{metric}"] = number(aggregate.get(metric), metric)
        for domain in DOMAINS:
            sub = row["by_domain"][domain]
            require_count(sub, 256)
            out[f"{phase}_{domain}"] = number(sub.get("kl_mean"), domain)
        mean = sum(out[f"{phase}_{d}"] for d in DOMAINS) / len(DOMAINS)
        if abs(mean - aggregate["kl_mean"]) > 1.000001e-6:
            raise ValueError("Domain means disagree with the overall KLD")
    return out


def require_count(row, expected):
    if count(row.get("positions")) != expected or count(row.get("kl_positions")) != expected:
        raise ValueError(f"Expected {expected} complete KLD positions")


def speed(data):
    if data.get("synthetic") or data.get("complete") is not True or data.get("engine", "crucible") != "crucible":
        raise ValueError("Supply a complete, measured Crucible run")
    cells = data["cells"]
    kld = cells.get("kld_prefill_decode_1024", {})
    audit = kld.get("log_audit", {})
    if (kld.get("dataset_sha256", DATASET) != DATASET or not isinstance(audit, dict)
            or audit.get("pass_1024_cold_and_1024_m1", True) is not True):
        raise ValueError("Check the KLD dataset and cache audit")
    server = data.get("servers", {}).get("s1_unified_novis_l7", {})
    out = {"idle_gtt": data.get("idle_gtt_mib", server.get("gtt_loaded_mib"))}
    for size, result in cells.get("cold_prefill", {}).items():
        if count(result.get("cached_tokens_max")) != 0:
            raise ValueError("Cold prefill used cached tokens")
        out["cold_" + size] = result["tok_s"]
        if size == "4k":
            out["cold_4k_ttft"] = result.get("ttft_s")
    if {"cold_16k", "cold_128k"} <= out.keys():
        out["cold_loss_pct"] = slope(out)
    for turn in cells.get("warm_multiturn_32k", {}).get("turns", []):
        if "cached_tokens" in turn:
            number(turn["cached_tokens"], "warm cached tokens", positive=True)
        i = turn["turn"]
        if i not in (1, 2) or f"warm_ttft_t{i}" in out:
            raise ValueError("Expected distinct warm turns 1 and 2")
        out[f"warm_ttft_t{i}"] = turn["warm_ttft_ms"]
        out[f"warm_decode_t{i}"] = turn["decode_tok_s"]
    for key, result in cells.items():
        if key.startswith(("c4_", "c8_")):
            out[key] = result["e2e_tok_s"]
    for length in (512, 4096):
        for sampling in ("greedy", "sampled"):
            name = f"c1_{length}_{sampling}"
            arm = cells.get(f"c1_{length}_l7_{sampling}", cells.get(name, {}))
            out[name] = arm.get("tok_s")
    for name, key in (("copy_default", "copy_t0"), ("copy_nothink", "copy_t0_nothink")):
        arm = cells.get(key + "_l7", cells.get(key))
        if arm:
            if count(arm.get("runs")) != 3:
                raise ValueError("Expected three copy trials")
            out[name] = arm["tok_s"]
            out[name + "_hits"] = arm["verbatim_hits"]
            if name == "copy_nothink":
                counts = [arm["think_tokens_median"], arm.get("think_tokens_max", 0)]
                counts.extend(trial["think_tokens"] for trial in arm.get("raw_runs", []))
                out[name + "_think"] = max(map(count, counts))
    return out


def load(directory: Path, label=None):
    paths = [path for folder in (directory, directory / "crucible")
             for pattern in ("*_results.json", "benchmark.json", "speed.json")
             for path in folder.glob(pattern) if path.is_file()]
    if len(paths) != 1:
        raise ValueError("Supply one *_results.json in the candidate directory or its crucible subdirectory")
    summary = directory / "post_analysis_summary.json"
    if not summary.exists():
        summary = paths[0].with_name(summary.name)
    run, report = read(paths[0]), read(summary)
    if run.get("build_id") != report.get("build_id"):
        raise ValueError("Speed and KLD must use the same candidate build")
    return {**speed(run), **quality(report, label)}
