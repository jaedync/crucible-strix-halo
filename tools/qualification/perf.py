"""Matched prefill trials and barrier-synchronized greedy decode waves."""
import math
from itertools import pairwise
from queue import SimpleQueue
from statistics import median

from tools.qualification.checks import parity, prime
from tools.qualification.meter import Meter
from tools.qualification.runtime import CLIFF, EXACT, GUARD, PERF
from tools.qualification.wire import WIRE_ERRORS, request_pool, require
from tools.release_perf_canary import decode_evidence

BOUNDARIES = (2047, 2048, 2049, 4095, 4096, 4097)


def lengths(mode):
    return BOUNDARIES + ((16384,) if mode in ("full", "perf") else ())


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p/100)-1]


def record(run, label, rows, sensors, **extra):
    ttft = [r["ttft_ms"] for r in rows]
    stats = {f"ttft_p{p}_ms": percentile(ttft, p) for p in (50, 95)}
    gaps = [(b-a)*1000 for r in rows for a, b in pairwise(r["events"])]
    if gaps:
        stats.update({f"itl_p{p}_ms": percentile(gaps, p) for p in (50, 95, 99)})
    for key in set().union(*sensors):
        values = [s[key] for s in sensors if key in s]
        stats[key] = max(values) if key.startswith("peak_") else median(values)
        if key in ("peak_gtt_mib", "peak_rss_mib"):
            run.metrics[key] = max(run.metrics.get(key, 0), stats[key])
    run.metrics.update({f"{label}.{k}": v for k, v in {**stats, **extra}.items()})
    run.row["samples"][label] = dict(ttft_ms=ttft, sensors=sensors,
                                      cached_tokens=[r["cached_tokens"] for r in rows],
                                      token_hashes=[r["token_digest"] for r in rows],
                                      timings=[r["timing"] for r in rows])


def prefill(run, length, warm):
    rows, sensors = [], []
    for trial in range(run.args.runs):
        ids = run.client.prompt(length, 100 + length + trial * 10)
        if warm:
            prime(run.client, ids)
        with Meter(run.pid) as meter:
            row = run.client.complete(ids, cache="auto" if warm else "bypass")
        rows.append(row)
        sensors.append(meter.summary())
    label = ("warm" if warm else "cold") + f".{length}"
    record(run, label, rows, sensors, prefill_tok_s=median(r["timing"]["prompt_per_second"] for r in rows),
           cached_tokens=median(r["cached_tokens"] for r in rows))
    if warm:
        require(all(r["cached_tokens"] > 0 for r in rows), f"Warm miss at {length}")


def cliffs(run):
    keys = run.selected(CLIFF, PERF)
    with run.test("prefill warmup", *keys):
        run.client.complete(run.client.prompt(2048, 99))
    for n in lengths(run.args.mode):
        with run.test(f"cold {n}", *keys):
            prefill(run, n, False)
        # Keep the verdict even if a later long sample exceeds the lease.
        if n-1 in BOUNDARIES:
            with run.test(f"cliff {n-1}/{n}", CLIFF if CLIFF in keys else PERF):
                x, y = (run.metrics[f"cold.{k}.prefill_tok_s"] for k in (n-1, n))
                require(x >= .85*y, f"{x:.2f} vs {y:.2f} tok/s")
        if PERF in keys:
            with run.test(f"warm {n}", PERF):
                prefill(run, n, True)


def drafts(row, spec):
    timing = row["timing"]
    counts = [timing.get(k, 0) for k in ("draft_n", "draft_n_accepted", "draft_rounds")]
    require(all(type(n) is int and n >= 0 for n in counts), "Invalid draft counters")
    proposed, accepted, rounds = counts
    if spec:
        require(proposed and rounds and "draft_n_accepted" in timing and accepted <= min(proposed, len(row["ids"])),
                "Missing or invalid draft activity")
    else:
        require(not any(counts), "Unexpected draft activity with spec=0")
    return proposed, accepted, rounds


def wave(run, width, spec, trial):
    ids = run.client.prompt(256, 65)
    cap = run.args.decode_tokens
    with request_pool(width) as (pool, barrier):
        # SIGTERM can interrupt as_completed while it holds multiple future locks.
        completed, futures = SimpleQueue(), []
        for lane in range(width):
            rid = f"wave-{width}-{spec}-{trial}-{lane}"
            job = pool.submit(run.client.complete, ids, cap, spec, rid=rid, barrier=barrier)
            job.add_done_callback(completed.put)
            futures.append(job)
        # Check failures in completion order, but return evidence in lane order.
        for _ in futures:
            completed.get().result()
        return [job.result() for job in futures]


def aggregate(rows):
    first, last = max(r["events"][0] for r in rows), min(r["events"][-1] for r in rows)
    require(first < last, "No overlapping decode interval")
    tokens = sum(first < t <= last for r in rows for t in r["events"])
    return tokens / (last-first), last-first


def packed(client, batch, spec):
    rows = [dict(start=r["start"], draft_n=r["timing"].get("draft_n", 0),
                 draft_rounds=r["timing"].get("draft_rounds", 0)) for r in batch]
    try:
        return decode_evidence(client, rows, spec)
    except WIRE_ERRORS as exc:
        # Preserve the ID oracle and rates even when trace evidence is incomplete.
        return {"error": str(exc)}


def inkling_plain(run, width, spec, *, exact):
    # Only non-exact DFlash can verify an unphased Inkling wave at these widths.
    return run.family == "inkling2" and width >= 4 and spec > 0 and (exact or not run.pack.get("drafter"))


def decode(run, width, spec, reference):
    rows, sensors, rates, seconds, proofs = [], [], [], [], []
    fallback = inkling_plain(run, width, spec, exact=not run.separate_exact)
    serial = run.family == "muse_glimmer" and not run.separate_exact and width > 1 and spec > 0
    for i in range(run.args.runs):
        with Meter(run.pid) as meter:
            batch = wave(run, width, spec, i)
        sensors.append(meter.summary())
        rows.extend(batch)
        rate, overlap = aggregate(batch)
        rates.append(rate)
        seconds.append(overlap)
        proof = packed(run.client, batch, 0 if fallback or serial else spec)
        proofs.append({"serial_slots": width} if serial and "error" not in proof else proof)
    suffix = "spec_request_ar" if fallback else "spec" if spec else "plain"
    label = f"decode.c{width}.{suffix}"
    record(run, label, rows, sensors, decode_tok_s=median(rates), overlap_s=min(seconds),
           lane_tok_s=median(r["decode_tok_s"] for r in rows))
    run.row["samples"][label]["ids_match"] = all(r["ids"] == reference["ids"] for r in rows)
    if serial:
        for key in run.selected(EXACT, PERF):
            run.note(key, f"Muse verifies exact drafts serially at C={width}.")
    run.row["samples"][label]["proofs"] = proofs
    if fallback:
        for key in run.selected(EXACT, PERF):
            run.note(key, f"Inkling uses plain decode for this wave at C={width}. The rate includes tail drafts.")
    elif spec:
        proposals, accepted, rounds = map(sum, zip(*(drafts(r, spec) for r in rows)))
        run.metrics[label + ".acceptance"] = accepted / proposals
        run.metrics[label + ".depth"] = proposals / rounds
    else:
        for row in rows:
            drafts(row, 0)
    for row in rows:
        parity(row, reference)
    for proof in proofs:
        require("error" not in proof, proof.get("error"))
    run.metrics[label + ".scheduler_width"] = width
    run.metrics[label + ".packed_width"] = 1 if serial else width
    return rows


def solo(run):
    c = run.client
    ids = c.prompt(256, 65)
    c.complete(ids, 4)
    for spec in dict.fromkeys((0, run.spec)):
        with run.test(f"one slot spec={spec}", EXACT):
            trials = [c.complete(ids, run.args.decode_tokens, spec) for _ in range(run.args.runs)]
            for row in trials:
                drafts(row, spec)
                parity(row, run.solo.get(0, trials[0]))
            run.solo[spec] = trials[0]
            run.metrics[f"solo.spec{spec}.lane_tok_s"] = median(r["decode_tok_s"] for r in trials)
    with run.test("one slot reuse", EXACT):
        run.metrics["solo.cached_tokens"] = reuse(c)


def reuse(c):
    ids = c.prompt(8208, 67)
    prime(c, ids)
    cached = c.complete(ids, cache="auto")["cached_tokens"]
    require(cached >= 8192, f"Prefix reuse stopped at {cached}/8192")
    return cached


def solo_compare(run, rows, spec):
    base = f"solo.spec{spec}.lane_tok_s"
    old = run.metrics[base]
    rate = median(r["decode_tok_s"] for r in rows)
    require(rate >= .9*old, f"Single-request throughput fell from {old:.2f} to {rate:.2f} tok/s")
    if spec:
        proposed, _, rounds = drafts(run.solo[spec], spec)
        current = run.metrics["decode.c1.spec.depth"]
        require(current >= .9*proposed/rounds, f"Draft depth fell from {proposed/rounds:.2f} to {current:.2f}")


def exact_matrix(run):
    # Keep the reference and every exact wave on the same server, independent of the shipping path.
    keys = run.selected(EXACT, GUARD)
    reference = run.client.complete(run.client.prompt(256, 65), run.args.decode_tokens)
    for width in ((1, 4, 8) if EXACT in keys else (1,)):
        for spec in dict.fromkeys((0, run.spec)):
            with run.test(f"exact C={width} spec={spec}", *(keys if width == 1 else [EXACT])):
                batch = wave(run, width, spec, 0)
                serial = run.family == "muse_glimmer" and width > 1 and spec > 0
                fallback = inkling_plain(run, width, spec, exact=True)
                proof = packed(run.client, batch, 0 if serial or fallback else spec)
                if serial and "error" not in proof:
                    proof = {"serial_slots": width}
                run.row["samples"][f"exact.c{width}.spec{spec}"] = dict(
                    proof=proof, token_hashes=[r["token_digest"] for r in batch],
                    ids_match=all(r["ids"] == reference["ids"] for r in batch))
                for row in batch:
                    parity(row, reference)
                    if not fallback:
                        drafts(row, spec)
                require("error" not in proof, proof.get("error"))


def matrix(run):
    keys = run.selected(EXACT, GUARD, PERF)
    base = None
    with run.test("C=1 spec=0 reference", *keys):
        base = run.client.complete(run.client.prompt(256, 65), run.args.decode_tokens)
        if 0 in run.solo:
            parity(base, run.solo[0])
    if base is None:
        return
    if not run.spec:
        for key in keys:
            run.note(key, "Supply a drafter to test speculative decode.")
    if EXACT in keys:
        with run.test("multi-slot reuse", EXACT):
            run.metrics["multi.cached_tokens"] = reuse(run.client)
            require(run.metrics["multi.cached_tokens"] >= run.metrics["solo.cached_tokens"], "Prefix reuse fell")
    for width in ((1, 4, 8) if EXACT in keys or PERF in keys else (1,)):
        targets = keys if width == 1 else run.selected(EXACT, PERF)
        for spec in dict.fromkeys((0, run.spec)):
            with run.test(f"C={width} spec={spec}", *targets):
                rows = decode(run, width, spec, base)
                if width == 1 and EXACT in keys:
                    with run.test(f"multi-slot C=1 spec={spec}", EXACT):
                        solo_compare(run, rows, spec)
