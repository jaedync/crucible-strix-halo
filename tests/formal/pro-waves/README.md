# Pro waves

Parent: [Formal verification models](../README.md).

A `-pro` request must return one answer or the correct error. Each wave must release its jobs before the next wave starts.
A wrong decision can expose a partial answer, exceed the token budget, or leave a slot busy after cancellation.

[The Quint model](proWaves.qnt) and [the check record](fv.json) cover commit `e4dc421`.
A test of clustering or slot allocation alone cannot check how one wave affects the next.
TLC explores all permitted transitions in this finite model. Quint also produces inputs for [the Rust replay](../../../rust/crucible-server/tests/pro_waves_model.rs).

## What one request does

Paths in this section start at `rust/crucible-server/src`.

1. The handler resolves a ready recipe and starts four scouts (`handler.rs:946-952`, `handler/pro.rs:314-346`).
2. Each sampling row reserves its budget plus the longest cue (`pro/mod.rs:62-70,102-154`).
   After two tokens, a row with an open thought gets a private cue and a continuation.
   The handler releases the hold for a direct row and keeps its original job (`handler/pro.rs:116-159`).
3. On Path B, the handler stops the direct row at the fitted budget (`handler/pro.rs:264-271`). The extra positions belong to the cue.
   This choice applies to one row. Path A can use direct and continued rows in the same synthesis.
4. The handler joins the workers and keeps the original row order. Only complete, nonempty rows enter clusters (`pro/synthesize.rs:75-104`).
5. Three high votes, 60% of the total weight, and a high representative can end the search after the scouts.
   All four confidence values must be positive and finite. A capped row still contributes to the total (`pro/escalate.rs:47-63`).
6. Otherwise, a width above four adds a `Deep` wave. For code with evidence, one `Probe` precedes `Synthesis` (`pro/escalate.rs:76-99`).
   A complete probe can supply a labelled observation. The probe never supplies the final answer.
7. A later wave can have too little space for evidence (`NO_ROOM`). Synthesis can return a capped or empty answer.
   In either case, the best complete group supplies the answer if one exists (`pro/escalate.rs:64-73`).
   Without a group, the handler returns the original error or synthesis result.

The slot planner is a separate public API (`pro/recycle.rs:34-102`). The request handler does not call it at this commit.
A second entry in the model covers observation, pruning, replacement, late callbacks, and release.

## Properties

Each name in the last column has the prefix `mutant-` in `fv.json`.

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `waveBound` | The search uses at most four waves and 34 jobs. Deep uses at most 12 rows. | `deep-width` |
| `fits` | Each batch has at least 64 output positions per row and enough space for its cue. Phase limits apply. | `skip-reserve`, `accept-63`, `probe-limit` |
| `directBound` | The direct worker reads at most the fitted budget. | `direct-overrun` |
| `holdsReleased` | Each opening either releases the hold or transfers its slot. | `skip-lift` |
| `noLeak` | Each live row has one current job. At return all jobs and planner leases have ended. | `keep-jobs` |
| `certified` | Only the certified input class returns a scout before reconciliation. | `two-votes`, `no-certification`, `weak-weight` |
| `evidence` | Support excludes incomplete samples. Weight resolves a tie in support. | `count-cut` |
| `probeGate` | Only code with groups gets a probe. Only a valid case enters the prompt. | `skip-probe` |
| `selected` | A complete synthesis wins. After a failed fit or incomplete synthesis, the handler reuses a complete representative when available. | `reuse-cut`, `ignore-room` |
| `failClosed` | A cancel returns 499. A full queue or worker failure returns 503, even with prior evidence. | `fallback-error` |
| `leaseIdentity` | A valid fork requires a new generation and a live donor. Old callbacks cannot change the replacement. | `same-generation`, `stale-finish` |

[The temporal check](temporal.py) requires eventual return under weak fairness of the work action.
The model assumes that pending operations return or fail. The negative control leaves a worker in a blocked join after an error.
TLC reports a trace that stays in that state indefinitely.

## Bounds and platform assumptions

- One nonstreaming text request uses a ready Qwen profile, 16 slots, width 4, 8, or 16, and a high threshold of 4.
  The client selects 63, 64, or 16,384 tokens. The context has 20,000 positions.
  Follow-up prompts leave full room or exactly 63 or 64 positions after the cue. The service can reduce an internal budget.
- Scout allows 8,192 tokens, Deep 16,384, Probe 1,024, and Synthesis 2,048.
  The replay supplies cues of 15 through 18 tokens. Each sampling job reserves 18 extra positions.
  `Batch::opening_requests` uses saturating addition. The model clips the distance to `i64::MAX` at 20,000.
  This preserves the sum throughout the domain. The phase ceilings keep the overflow branch unreachable.
- The model checks worker groups at submission, after the opening, and at the join.
  Zero, one, or all rows answer directly. For a worker failure, the test sends an error to each waiting sibling.
  An API cancel instead wakes each worker with an idle poll.
  The check covers the release of all jobs at the boundary. It excludes cancellation order inside the join.
  The temporal mutant simulates a stall. It does not test progress of Rust threads.
- Fixed samples vary confidence, support, completion and answer text. They include a tie, the exact 60% boundary, and missing confidence.
  Deep rows share one new answer or supply no complete answer.
  A probe returns a labelled case, an unknown case, or a capped response.
- The planner has four slots, two potential donors, and one replacement. It receives observations at 512 and 1,024 tokens.
  The replay also tries a 511-token observation, a false checkpoint, stale callbacks, donor loss, and fork failure.
- The model covers the controller, not generation quality, actual GPU memory, grammar compilation, forced thought closure, or network timing.
  The [scheduler suite](../sched-fork-pd/README.md) checks the batch worker separately.

## Replay and results

The Rust replay at `e4dc421` uses the same model and traces as the original checks.

| Check | Result |
| --- | --- |
| Safety | All 11 invariants hold in 24,717 distinct states. The search reached depth 12. |
| Model mutants | All 17 mutants violate their target properties. |
| Termination | All fair paths reach return. TLC checked 24,717 distinct states. |
| Blocked join | TLC found a counterexample with a worker that never returns. |
| Rust replay | All 281 traces passed. |
| Rust mutants | The control passed. All 25 mutants failed at a specific trace step. |
| Platform | All 8 tests with the batch scheduler passed. |

The [trace archive](traces.itf.jsonl.gz) contains 256 random walks and 25 named witnesses. Each has at most 14 steps, with seed `0x5eed`.
The archive covers 246 HTTP requests and 35 planner runs, with 4,026 states in total.
Each phase has both a cancellation trace and a worker error trace.
The replay uses the real `Handler::dispatch_raising`, worker threads, response parser, request registry, and `Planner`.
The test supplies a tokenizer, client, and engine. Channels control the prompt and engine reads.
The test uses `mbt::actionTaken` and `mbt::nondetPicks` as inputs.
It checks the next prompt, candidate support, seeds, budgets, holds, job flags, and token totals at the applicable steps.
At return it checks the status, selected session, content, finish reason, registry, and client permit.

A successful append transfers the session and cancels its opening job (`sched/append.rs:120-150`).
A stop consumes one ID. Short length finishes carry `pool_limit` (`sched/batch/events.rs:163-175`).
In `witnessDirect` each scout can read 82 IDs but stops at 64. The four scouts use 256 IDs.
The event validator rejects the extra-read mutant's 65th token before billing (`service.rs:275-281`).

In `witnessNoGroup`, a later wave has 63 positions and no complete candidate.
The Rust test checks status 400 and error code `pro_evidence_too_long` in that case.

[The mutation runner](code_mutants.py) changes a private copy of the Rust tree. It builds once and activates one change per process.
It requires a passing control and a trace and step mismatch for each mutant. Build errors and timeouts fail the run.
The runner checks the Rust versions of all 17 model mutants and eight additional faults:

- Use the first cue instead of the longest, change the scout budget, or skip Deep.
- Accept an empty answer, treat a length finish as a stop, or omit the probe note.
- Drop usage or select the latest checkpoint instead of the entropy peak.

## Reproduce

Set `FV` to the path of `fv.mjs`. Run these commands from the repository root.

```sh
record=tests/formal/pro-waves/fv.json
node "$FV" setup
node "$FV" drift "$record"
node "$FV" check "$record" --workers 1
python3 tests/formal/pro-waves/temporal.py
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test pro_waves_model
python3 tests/formal/pro-waves/code_mutants.py
```

To regenerate the archive, run `node "$FV" traces "$record"` before the Rust test.
For the platform checks, run `cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --lib pro::tests::scheduler::`.

The recorded checks used Quint 0.33.1, one TLC worker, and a 2 GiB heap limit.
The temporal script selects a free loopback port for each verification.
The stock `fv.mjs` uses a shared port for safety checks. Run it in isolation or use a separate Quint launcher.
The launcher for these checks set `maxHeap` to `-Xmx2G`. It added `--server-endpoint=localhost:<free-port>` to each `quint verify` call.
