#!/usr/bin/env python3
"""Grade a Crucible benchmark and both 1,024-position KLD passes against locked rivals."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

if __package__:
    from . import receipts, render
else:
    import receipts
    import render

PIN = "ecd15139b9962454f87e2be037a60ae01cfea7eec9eac676ed3d264d38baceaf"
STATUS = ("PASS", "WARN", "FAIL")
CELLS = (
    ("Cold 4K", {"cold_4k": 3150, "cold_4k_ttft": 1.30}),
    ("Cold 16K to 128K", {"cold_16k": 3450, "cold_32k": 3400, "cold_128k": 3200, "cold_loss_pct": 7}),
    ("Warm TTFT", {"warm_ttft_t1": 300, "warm_ttft_t2": 300}),
    ("Warm decode", {"warm_decode_t1": 145, "warm_decode_t2": 95}),
    ("C4 diverse", {"c4_diverse_greedy": 180, "c4_diverse_sampled": 178}),
    # The v2 run omitted this sampled arm. Use the C4 sampled floor until a rival measures it.
    ("C4 identical", {"c4_identical_greedy": 255, "c4_identical_sampled": 178}),
    ("C8 diverse", {"c8_diverse_greedy": 225, "c8_diverse_sampled": 220}),
    ("C8 identical", {"c8_identical_greedy": 330, "c8_identical_sampled": 250}),
    ("Verbatim copy", {"copy_nothink": 250, "copy_default": 165, "copy_nothink_think": 0,
                       "copy_nothink_hits": 3, "copy_default_hits": 3}),
    ("Idle GTT", {"idle_gtt": 55000}),
    ("Quality", {f"{phase}_{metric}": cap if metric == "kl_mean" else None
                 for phase, cap in (("prefill", 0.003), ("decode", 0.0042))
                 for metric in receipts.QUALITY + receipts.DOMAINS}),
    ("C1 decode", {f"c1_{limit}_{mode}": floor for limit in (512, 4096)
                   for mode, floor in (("greedy", 110), ("sampled", 102))}),
)


def units(key):
    if key.startswith(("prefill_", "decode_")):
        return ("%", False) if key.endswith("agreement_pct") else ("nats", True)
    if key.startswith("warm_ttft"):
        return "ms", True
    if key.endswith("_hits"):
        return "hits", False
    return {"idle_gtt": ("MiB", True), "cold_4k_ttft": ("s", True),
            "cold_loss_pct": ("%", True), "copy_nothink_think": ("tokens", True)}.get(key, ("tok/s", False))


def validate(key, value, unit):
    if key == "cold_loss_pct":
        if type(value) not in (int, float) or not math.isfinite(value) or value >= 100:
            raise ValueError("Invalid prefill loss")
        return
    receipts.number(value, key, positive=unit in ("MiB", "ms", "s", "tok/s"))
    if unit == "%" and value > 100 or unit == "hits" and value > 3:
        raise ValueError(f"Out of range: {key}")
    if unit in ("hits", "tokens") and type(value) is not int:
        raise ValueError(f"Expected a count: {key}")


def compare(key, value, target, rivals):
    unit, lower = units(key)
    if value is not None:
        validate(key, value, unit)
    leader = (min if lower else max)(rivals, key=rivals.get, default=None)
    best = rivals.get(leader)

    def margin(limit):
        if value is not None and limit is not None:
            return limit - value if lower else value - limit
        return None

    delta = margin(best)
    goal = margin(target)
    if value is None:
        status = "WARN" if best is None else "FAIL"
    elif delta is not None and delta < 0:
        status = "FAIL"
    elif goal is not None and (goal < 0 or (key == "cold_loss_pct" and goal == 0)):
        status = "WARN"
    else:
        status = "PASS"
    return {"value": value, "unit": unit, "lower": lower, "rivals": rivals, "leader": leader,
            "best": best, "target": target, "vs_best": delta, "vs_target": goal,
            "vs_best_pct": 100 * delta / abs(best) if best and delta is not None else None,
            "vs_target_pct": 100 * goal / target if target and goal is not None else None,
            "status": status}


def grade(values):
    snapshot = receipts.locked("rivals.json", PIN)
    engines = {name: row["metrics"] for name, row in snapshot["engines"].items()}
    for metrics in engines.values():
        metrics["cold_loss_pct"] = receipts.slope(metrics)
    rows, groups = {}, []
    for index, (title, targets) in enumerate(CELLS, 1):
        for key, target in targets.items():
            rivals = {name: m[key] for name, m in engines.items() if key in m}
            rows[key] = compare(key, values.get(key), target, rivals)
        worst = max((rows[k]["status"] for k in targets), key=STATUS.index)
        groups.append({"id": index, "name": title, "status": worst, "metrics": list(targets)})
    return {"schema_version": 1, "date": snapshot["date"], "snapshot_sha256": PIN,
            "status": max((c["status"] for c in groups), key=STATUS.index), "cells": groups, "metrics": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--label", help="candidate key in both KLD tables")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="also return 1 for WARN")
    args = parser.parse_args()
    try:
        result = grade(receipts.load(args.candidate, args.label))
        args.out.mkdir(parents=True, exist_ok=True)
        receipts.write(args.out / "scoreboard.json", result)
        render.write(args.out, result)
    except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError) as error:
        parser.error(f"Check the receipt files: {error}")
    print(result["status"])
    return int(result["status"] == "FAIL" or (args.strict and result["status"] == "WARN"))


if __name__ == "__main__":
    raise SystemExit(main())
