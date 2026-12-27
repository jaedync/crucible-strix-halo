"""Use cold greedy IDs as the oracle. Observe server progress before interrupting a request."""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from tools.qualification.runtime import CACHE, SOAK, environment
from tools.qualification.wire import COMPLETE, bounded, require, wait_for


def parity(row, reference):
    got, want = row["ids"], reference["ids"]
    if got != want:
        at = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        raise ValueError(f"Greedy token {at} differs: {got[at:at+1]} vs {want[at:at+1]}")


def prime(client, ids):
    # Recurrent backends restore a previous boundary strictly before the last prompt ID.
    return client.complete(ids[:(len(ids)-1)//64 * 64], cache="auto")


def tenant(run):
    if run.family == "nemochonk":
        # The server refuses subprocess engines for this family. Keep HIP in a disposable child.
        plugin = run.args.plugin_dir / "libcrucible_nemochonk.so"
        cmd = [sys.executable, "-I", Path(__file__).with_name("tenant.py"), "nano", run.pack["checkpoint"], plugin]
        env = environment(run.folder, CRUCIBLE_EXACT="1")
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=run.args.startup_timeout)
        require(result.returncode == 0, f"Nano tenant probe exited {result.returncode}: {result.stderr[-800:]}")
        run.metrics.update(json.loads(result.stdout))
        return
    with run.server("tenant") as c:
        ids = c.prompt(528, 9)
        prime(c, ids)
        a = c.complete(ids, 4, cache="auto")
        b = c.complete(ids, 4, cache="auto")
        require((run.folder / "tenants").read_text().split() == list("aab"), "Missing tenant assignments")
        require(a["cached_tokens"] > 0, "Tenant A did not hit its prefix")
        require(b["cached_tokens"] == 0, "tenant B read tenant A's prefix")
        parity(b, a)
        run.metrics.update({"cache.tenant_a": a["cached_tokens"], "cache.tenant_b": b["cached_tokens"]})


def cache(run):
    c = run.client
    with run.test("bypass write isolation", CACHE):
        prefix = c.prompt(512, 17)
        c.complete(prefix)
        extended = c.complete([*prefix, 54], cache="auto")
        require(not extended["cached_tokens"], "Bypass published a fresh snapshot")
    ids = c.prompt(2064, 10)
    cold = c.complete(ids, 8)
    with run.test("warm repeat", CACHE):
        seed = prime(c, ids)
        require(not seed["cached_tokens"], "Bypass published a prefix")
        warm = c.complete(ids, 8, cache="auto")
        run.metrics["cache.warm_tokens"] = warm["cached_tokens"]
        require(warm["cached_tokens"] > 0, "Expected a warm hit")
        parity(warm, cold)
    with run.test("one-token edit", CACHE):
        edit = [ids[0]+1, *ids[1:]]
        changed = c.complete(edit, 8, cache="auto")
        require(not changed["cached_tokens"], "Hit after an edit to token zero")
        parity(changed, c.complete(edit, 8))
    with run.test("refresh", CACHE):
        parity(c.complete(ids, 8, cache="refresh"), cold)
    with run.test("eviction pressure", CACHE):
        for i in range(24 if run.args.mode == "full" else 6):
            c.complete(c.prompt(2048 if run.args.mode == "full" else 512, i+30), cache="auto")
        after = c.complete(ids, 8, cache="auto")
        run.metrics["cache.after_pressure_tokens"] = after["cached_tokens"]
        parity(after, cold)
    if not run.disk:
        run.note(CACHE, "This family supports memory snapshots only.")


def seed_disk(run):
    # A full cache can evict the test prefix at shutdown. Isolate persistence from eviction pressure.
    with run.server("seed", disk=True) as c:
        fixture = c.prompt(1040, 12)
        cold = c.complete(fixture, 8)
        prime(c, fixture)
        warm = c.complete(fixture, 8, cache="auto")
        require(warm["cached_tokens"] > 0, "Missing warm hit before restart")
        parity(warm, cold)
        run.restart_fixture = (fixture, cold)
    run.metrics["disk.seed_bytes"] = run.disk_bytes()


def restart(run):
    c = run.client
    require(run.disk_bytes() > 0, "Empty state folder after restart")
    path = "/v1/crucible/kv-pool"
    pool = c.json(path)
    require(pool["supported"] and pool["spill"]["enabled"], "Inactive disk tier")
    if run.args.mode == "full":
        require(pool["spill"]["daily_budget_bytes"] == 0, "Expected a read-only disk tier")
    before = pool["spill"]["pages_reloaded_total"]
    ids, expected = run.restart_fixture
    restored = c.complete(ids, 8, cache="auto")
    run.metrics["cache.restart_tokens"] = restored["cached_tokens"]
    require(restored["cached_tokens"] > 0, "No cache hit after restart")
    parity(restored, expected)
    delta = wait_for(lambda: c.json(path)["spill"]["pages_reloaded_total"] - before,
                     run.args.settle_timeout, "No page reload after restart")
    require(delta > 0, "Invalid reload count")
    run.metrics["cache.pages_reloaded"] = delta


def progress(c, rid, stage, limit):
    first_age = None

    def active():
        nonlocal first_age
        for row in c.json("/v1/requests")["data"]:
            if row.get("client_request_id") != rid or row["state"] != stage:
                continue
            if stage == "prefilling" and not row["completion_tokens"]:
                if 0 < row["prefill_done"] < row["prompt_tokens"]:
                    return row
                # A single engine dispatch reports zero rows until the first token. Require a sustained state.
                if first_age is None:
                    first_age = row["age_ms"]
                elif row["age_ms"] - first_age >= 100:
                    return row
            if stage == "decoding" and 2 < row["completion_tokens"] < limit:
                return row
        return None
    return wait_for(active, min(c.timeout, 12), f"Did not observe {rid} in {stage}")


def fairness(run):
    c = run.client
    short = c.prompt(528, 72)
    prime(c, short)
    with ThreadPoolExecutor(1) as worker:
        cold = worker.submit(c.complete, c.prompt(12288, 73), rid="fair-long")
        progress(c, "fair-long", "prefilling", 1)
        follow = c.complete(short, cache="auto", rid="fair-short")
        long = cold.result()
    run.metrics["fair.ttft_ms"] = follow["ttft_ms"]
    run.metrics["fair.lead_ms"] = (long["events"][0] - follow["events"][0]) * 1000
    check_fairness(follow, long, run.args.fair_ms)


def check_fairness(follow, long, limit):
    require(follow["cached_tokens"] > 0, "Fairness probe missed its cached prefix")
    require(follow["ttft_ms"] <= limit, f"Short TTFT {follow['ttft_ms']:.2f} ms exceeds the bound")
    require(follow["events"][0] < long["events"][0], "The server serialized the short reply behind cold prefill")


def drain(c):
    health = c.json("/health")
    return not c.json("/v1/requests")["data"] and health["active"] == health["queued"] == 0


def cancelled(response, deadline):
    if response.status == 499:
        body = json.loads(b"".join(bounded(response, deadline)))
        require(body["error"]["code"] == "request_cancelled", "Wrong HTTP cancellation code")
        return
    require(response.status == 200, f"Unexpected cancellation HTTP {response.status}")
    error = False
    for raw in bounded(response, deadline):
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            require(error, "Missing cancellation error")
            return
        require(not error, "Unexpected event after cancellation")
        packet = json.loads(data)
        require(not any(c.get("finish_reason") for c in packet.get("choices", [])), "Request finished before cancel")
        if "error" in packet:
            require(packet["error"]["code"] == "request_cancelled", "Wrong stream cancellation code")
            error = True
    raise ValueError("Truncated cancellation stream")


def interrupt(run, label):
    c = run.client
    prefill = label == "cancel-prefill"
    ids = c.prompt(12288 if prefill else 64, 80)
    cap = 1024
    with c.send(COMPLETE, c.request(ids, cap), rid=label) as (conn, _):
        row = progress(c, label, "prefilling" if prefill else "decoding", cap)
        run.metrics[label + ".progress"] = row["prefill_done"] if prefill else row["completion_tokens"]
        if "age_ms" in row:
            run.metrics[label + ".age_ms"] = row["age_ms"]
        start = time.monotonic()
        deadline = start + run.args.settle_timeout
        if label != "disconnect":
            number = row["id"]
            ack = c.json(f"/v1/requests/{number}/cancel", {})
            require(ack == dict(id=number, status="cancelled"), "Missing cancel acknowledgement")
            conn.sock.settimeout(min(c.timeout, max(0.001, deadline - time.monotonic())))
            with closing(conn.getresponse()) as response:
                cancelled(response, deadline)
    error = "Active request or slot leak after cancellation deadline"
    wait_for(lambda: drain(c), deadline - time.monotonic(), error)
    run.metrics[label + ".drain_ms"] = (time.monotonic() - start) * 1000
    require(time.monotonic() <= deadline, error)
    c.complete(c.prompt(64, 81), 2)


def soak(run):
    c = run.client
    turns = 64 if run.args.mode == "full" else 32
    with run.test("warm turns", SOAK):
        hits = 0
        for i in range(turns):
            row = c.complete(c.prompt(256 + 64 * (i // 2), 85 + i % 2), 1 + i % 3, cache="auto")
            hits += int(row["cached_tokens"] > 0)
        run.metrics.update({"soak.warm_hits": hits, "soak.turns": turns})
        require(hits >= turns - 2, f"Only {hits} warm hits after two seed turns")
    with run.test(f"deep prefill {run.deep}", SOAK):
        row = c.complete(c.prompt(run.deep, 90), 4)
        run.metrics["soak.deep_prefill_tok_s"] = row["timing"]["prompt_per_second"]
    for label in ("cancel-prefill", "cancel-decode", "disconnect"):
        with run.test(label, SOAK):
            interrupt(run, label)
    with run.test("recovery", SOAK):
        c.complete(c.prompt(128, 91), 4)
        wait_for(lambda: drain(c), run.args.settle_timeout, "Recovery slot leak")
