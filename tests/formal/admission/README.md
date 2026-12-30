# Admission during an open

Parent: [tests/formal/README.md](../README.md).

A new prompt must not spend tokens that a pending open or a concurrent build still reserves.
Otherwise the server can accept more work than its configured budget.
A cancellation or refusal must also return the slot and release the job without a later prefill.

## Source review

This record follows `syncCommit` in `fv.json`. At `0cbe605`, the launcher sets the paged SVM default. The turn log includes the cache breakpoint time. Both changes preserve reservation and release order. It contains the decoder repair of #506 (`8fbe702`).
That repair moved the release code in `batch/events.rs`. The four original files changed since `c2ff412e`.
#504 (`01bc6fa`) added a refusal in `backend/submit.rs` and changed no admission rule.
All paths below start at `rust/crucible-server/src/sched/`.

| File | Effect on this model |
| --- | --- |
| `backend.rs` | The shared state moved to `backend/shared.rs`. The lock now covers pending tokens, builders and their reservations. A terminal event removes the job from `owned`. `forget_job` clears any remaining ownership, decrements `outstanding` and removes pixel files (lines 402-426). |
| `batch_backend.rs` | Lines 893-915 reserve tokens before payload construction. Lines 901-905 allow an accepted continuation past the limit. Its tokens still count against new work. |
| `batch.rs` | Admission moved to `batch/admit.rs`. The worker keeps the charge across the open and returns the slot on a compile wait. A release now clears ownership immediately. The new per-pass cap does not change one open. |
| `backend/submit.rs` | `validate_job_bounds` refuses Muse-Glimmer images when the engine did not confirm `--vision` (lines 404-413). The build fails and returns its reservation, as `finishBuild(false)` does in the model. |
| `link.rs` | The owned send, token parser and shutdown changes preserve the gap between a send and a reply. See lines 54-58 and 530-543. |

The model now covers the split files, `admission.rs`, `job.rs` and the queue order in `fork.rs`.
The reservation can span several opens. Publication transfers it to the pending count. A failed build returns it.
The replay uses real reservations and probes the remaining capacity with costs one through three.
The scripted link runs the competing submission between the send and the reply.

## Bounds and results

Quint 0.33.1 and TLC checked 385 distinct states to depth 11. All nine checks gave the expected result.
The Rust test replayed 128 seeded traces and four witnesses. It caught six code changes in a temporary copy of the source.

| Invariant | What it checks | Changes that violate it |
| --- | --- | --- |
| `withinBudget` | Ordinary pending and reserved tokens fit. Only an accepted continuation can exceed the limit. | `original-budget`, `overbook`, `ignore-builder` |
| `exactCharge` | Each published prompt counts once until the worker opens or refuses it. | `missing-debit` |
| `continuationFits` | The token limit alone cannot reject a continuation. | `refuse-continuation` |
| `allSlots` | The free slots and the current lease sum to two. | `lost-slot` |
| `reclaimed` | The worker releases the last reference after refusal or close. | `original-release`, `keep-on-close` |

The two original defects are historical controls, not errors in the sync commit:

1. Debit before the reply, admit a two-token peer, then requeue the original two tokens. Four tokens exceed the limit of three.
2. Refuse the open and retain the job until another prefill. A weak reference still upgrades after release.

The check covers one two-token prompt, one optional one-token builder, and at most one accepted peer of one or two tokens.
It allows one submission per open, two compile waits, slots of three and five rows, and one close without a successor.
The builder starts between opens. Its publication or drop occurs outside the send gap. The third handler completes its submission inside that gap.
The replay ends before the peers run. It assumes enough queue entries and a live engine.
It excludes shutdown, overflow, paused jobs, siblings, remote prefill and long-run fairness.
The [fork and pause model](../sched-fork-pd/README.md) covers the wider worker.

## Reproduce

Run these commands at the repository root.
The mutant test uses a temporary copy.
Set `CARGO_TARGET_DIR` to an absolute external directory for build reuse.

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --lib replay_admission_traces
python3 -I tests/formal/tool-loop-retry/code_mutants.py --admission
```

Run `quint verify --backend=tlc` (Quint 0.33.1) on `admission.qnt` using the check variants in `fv.json`.
Run `quint run --mbt` with the `traces` settings in `fv.json` to regenerate `traces.itf.jsonl.gz`.
See [tests/formal/README.md](../README.md#how-to-run-checks).
Check covered-file drift with `git diff --name-only` against `syncCommit` in `fv.json`.
