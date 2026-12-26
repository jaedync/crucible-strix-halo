#!/usr/bin/env python3
"""Opt-in Qwen4 GPU test: compare mixed-route forks with isolated batch-v1 requests."""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

ROUTES = (10, 12, 14, 16)
TOKENS = 66  # Cross a page even when the prompt ends on a page boundary.


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


class Batch:
    def __init__(self, proc):
        self.proc = proc
        ready = self.read()
        check(ready.get("event") == "ready" and ready["model"]["arch"] == "qwen4_moe", ready)
        check(ready.get("fork") is True and ready.get("fork_route_jitter") is True, ready)
        check(ready.get("confidence") == 1 and ready.get("append") is True, ready)
        self.next_id = 0

    def read(self):
        line = self.proc.stdout.readline()
        check(line, "worker exited before the end of a command")
        event = json.loads(line)
        check(event.get("event") != "error", event)
        return event

    def command(self, op, **data):
        print(json.dumps(dict(op=op, **data)), file=self.proc.stdin, flush=True)
        events = []
        while True:
            row = self.read()
            if row["event"] == "batch_end":
                check(row["op"] == op, row)
                return events
            events.append(row)

    def pool(self):
        return self.command("kv_pool_status")[0]["data"]

    def open(self, ids, route, tenant, start, **fork):
        self.next_id += 1
        request = dict(ids=ids, spec=0, seed=1729 + route, max_tokens=TOKENS, stop_ids=[],
                       temperature=0.7, top_k=32, top_p=0.95, in_thinking=1, think_end_id=248319,
                       think_moe_top_k=route, think_moe_alpha_norm=1, think_moe_start=start,
                       tenant=f"{tenant:064x}", crucible_confidence=1)
        opened, = self.command("open", request_id=self.next_id, request=request, **fork)
        check(opened["event"] == "opened", opened)
        return self.next_id, opened

    def first(self, job):
        while True:
            events = self.command("prefill", request_id=job)
            if events:
                check(len(events) == 1 and events[0]["event"] == "token", events)
                return [events[0]]

    def decode(self, runs):
        done = {}
        for step in range(1, TOKENS):
            # Changing slot order tests the row mapping in both head paths.
            order = list(runs)[::1 if step % 2 else -1]
            for event in self.command("step" if step % 2 else "verify_step", request_ids=order):
                job = event["request_id"]
                if event["event"] == "token":
                    runs[job].append(event)
                else:
                    check(event["event"] == "done", event)
                    done[job] = event
        check(done.keys() == runs.keys(), "incomplete decode")
        check(self.pool()["pages"]["active_unique_pages"] == 0, "a slot retained its pages")
        for job, events in runs.items():
            check(len(events) == TOKENS, job)
            check(all(0 < e["tok_conf"] < math.inf for e in events), "missing GPU score")
        return done


def exercise(batch, length):
    ids = [1000 + (i * 97 + length) % 4000 for i in range(length)]
    donor, _ = batch.open(ids, ROUTES[0], length, length, fork_children=3)
    runs = {donor: batch.first(donor)}
    for tenant, start in ((length, length - 1), (length + 1, length)):
        other, opened = batch.open(ids, ROUTES[-1], tenant, start, fork_from=donor)
        check(not opened.get("forked") and opened["cached_tokens"] == 0, opened)
        batch.command("close", request_id=other)
    before = batch.pool()["stats"]["cow_copies"]
    for route in ROUTES[1:]:
        child, opened = batch.open(ids, route, length, length, fork_from=donor)
        check(opened.get("forked") and opened["cached_tokens"] == length, opened)
        runs[child] = batch.first(child)
    status = batch.pool()
    pages = status["pages"]
    full, tail = divmod(length, pages["page_tokens"])
    copies = status["stats"]["cow_copies"] - before
    check(pages["active_shared_pages"] == full, pages)
    check(pages["active_unique_pages"] == full + (4 if tail else 0), pages)
    check(copies == (3 if tail else 0), copies)
    done = batch.decode(runs)
    for route, (job, branch) in zip(ROUTES, runs.items(), strict=True):
        if job != donor:
            check(done[job]["prefill_tokens"] == 0, done[job])
        single, opened = batch.open(ids, route, 10000 + length + route, length)
        check(opened["cached_tokens"] == 0, opened)
        cold = batch.first(single)
        batch.decode({single: cold})
        for pos, (a, b) in enumerate(zip(branch, cold, strict=True)):
            check(a["id"] == b["id"], (route, pos, "token mismatch"))
            check(math.isclose(a["tok_conf"], b["tok_conf"], abs_tol=1e-5), (route, pos, "score mismatch"))
    print(json.dumps(dict(prompt=length, routes=ROUTES, forks=3, shared_pages=full,
                          tail_copies=copies, child_prefill=0, matched_tokens=TOKENS * len(runs))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    env = dict(os.environ, CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF="5", CRUCIBLE_EXACT="0")
    command = [args.engine.resolve(), "serve", args.checkpoint, "--streams", "4", "--ctx", "4096", "--prefill", "4096"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        try:
            batch = Batch(proc)
            for length in (128, 191):
                exercise(batch, length)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
        check(proc.returncode == 0, proc.returncode)


if __name__ == "__main__":
    main()
