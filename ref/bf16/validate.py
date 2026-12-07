"""Validate the finished BF16 reference (design section 7, items 1 and 3; items 2 and 4 use tools/packs/q1_score.py).

  python -m bf16.validate --out DIR --texts texts.json [--tokenizer tokenizer.json]
Prints one line per check and exits 1 when a check fails. Reads logprobs.f32.npy in blocks (low memory).
"""
import argparse
import json
import os
import sys

import numpy as np

from . import bands, tokens


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--texts-sha256", default=tokens.TEXTS_SHA256)
    ap.add_argument("--rows", type=int, default=7168)
    ap.add_argument("--no-bands", action="store_true", help="skip the accuracy band (tests on tiny models)")
    ap.add_argument("--band", help="LO,HI: the accuracy band of a text set that has no band in bands.json (one run; refused when one is recorded)")
    ap.add_argument("--block", type=int, default=64)
    a = ap.parse_args(argv)
    override = None
    if a.band:
        try:
            override = tuple(float(x) for x in a.band.split(","))
            assert len(override) == 2 and 0 < override[0] < override[1] < 1
        except (ValueError, AssertionError):
            ap.error("--band: LO,HI with 0 < LO < HI < 1")
        if bands.band_of(a.texts_sha256) is not None:
            ap.error(f"--band: a band is recorded for texts sha256 {a.texts_sha256[:8]}; change it in ref/bf16/bands.json, with its source")
    bad = []

    def say(ok, text):
        print(("PASS " if ok else "FAIL ") + text, flush=True)
        if not ok:
            bad.append(text)

    acc = numeric_checks(a, say)
    if a.no_bands:
        say(True, f"next-token accuracy of the argmax {acc:.4f} (no band: --no-bands)")
    else:
        say(*bands.check(a.texts_sha256, acc, override=override))
    print("OK" if not bad else f"{len(bad)} CHECK(S) FAILED")
    return 1 if bad else 0


def numeric_checks(a, say):
    """Items 1 and 3 of the design: fp64 checks and the rows. Returns the accuracy of the argmax (the band is judged by main)."""
    # 1. fp64 checks
    rows = [json.loads(line) for line in open(os.path.join(a.out, "fp64_checks.jsonl"))]
    last = {}
    for r in rows:  # a repeated step appends again: the last row per (check, layer, chunk) counts
        last[(r["check"], r["layer"] if "layer" in r else -1, r.get("chunk", -1))] = r
    worst, routing, head = 0.0, [], None
    for (kind, layer, chunk), r in last.items():
        if kind == "attention":
            for k, v in r.items():
                if isinstance(v, float) and k not in ("layer", "chunk"):
                    worst = max(worst, v)
        elif kind == "moe":
            worst = max(worst, r["rel_l2"])
            routing.append((layer, r["routing_same"], r["tokens"]))
        elif kind == "head":
            head = r
    say(worst < 1e-5, f"fp64 relative L2, worst over {len(last)} rows: {worst:.2e} (bar 1e-5)")
    say(bool(routing) and all(s >= 63 for _, s, _ in routing), f"MoE routing same, min {min(s for _, s, _ in routing)} of 64 over {len(routing)} layers")
    say(head is not None and head["max_abs_logprob"] < 1e-4 and head["argmax_same"] >= 31,
        f"head check: {head}")

    # 3. rows
    data = tokens.load_texts(a.texts, a.texts_sha256)
    pos = tokens.positions(data)
    ref = np.load(os.path.join(a.out, "reference.npz"))
    say(len(pos) == a.rows == len(ref["p"]), f"rows {len(ref['p'])}")
    ids_ok = all(data["chunks"][c]["ids"][p] == r for c, p, r in zip(ref["chunk"], ref["p"], ref["real_id"]))
    say(ids_ok, "real_id equals ids[p] for every row")
    say(bool((ref["top_ids"][:, 0] == ref["argmax_id"]).all()), "top_ids[:, 0] == argmax_id")
    lp = np.load(os.path.join(a.out, "logprobs.f32.npy"), mmap_mode="r")
    say(lp.shape[0] == len(pos), f"logprobs shape {lp.shape} dtype {lp.dtype}")
    worst_lse, fin = 0.0, True
    for s in range(0, lp.shape[0], a.block):
        b = np.asarray(lp[s:s + a.block], dtype=np.float64)
        fin &= bool(np.isfinite(b).all())
        m = b.max(1)
        lse = m + np.log(np.exp(b - m[:, None]).sum(1))
        worst_lse = max(worst_lse, float(np.abs(lse).max()))
        real = b[np.arange(len(b)), ref["real_id"][s:s + a.block]]
        if not np.allclose(real, ref["real_logprob"][s:s + a.block], atol=1e-5):
            say(False, f"real_logprob differs near row {s}")
    say(fin and worst_lse < 1e-5, f"finite; worst |logsumexp| {worst_lse:.2e} (bar 1e-5)")
    acc = float((ref["argmax_id"] == ref["real_id"]).mean())
    return acc


if __name__ == "__main__":
    sys.exit(main())
