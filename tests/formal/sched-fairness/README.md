# Scheduler: the turn of a decode round and of a prefill chunk

Parent: [tests/formal/README.md](../README.md).

This folder holds a checked model of one decision of `crucible-server`: the next engine command is a decode round or a prefill
chunk. The model is `schedFairness.qnt` (Quint). TLC checks it, and a Rust test replays runs of the model on the real
`Batch::schedule`.

**State:** the model follows `syncCommit` in `fv.json`. It covers the prefill starvation fix (#394), the smaller chunks of
`CRUCIBLE_PREFILL_ADAPT` (#384) and the fix of finding A2 (#484, `5a01147`).

## Paged requests on one execution lane

[The turn model](pagedRotation.qnt) checks two initial requests, one possible later arrival and one possible cancellation at the front.
Each prompt has one token. Each reply has 40 tokens. Each command produces one token. An open or close always succeeds.
The model excludes long prompts, speculation, held requests, pressure pauses and blocked clients.

- Each runnable request waits at most 16 passes while its two peers take turns of eight tokens.
- Each pass adds one committed token. Each unfinished request has exactly one place in the queue or on the device.
- The three mutants omit a yield, lose a token, or keep a stale lease.

Run `fv.mjs check` and `fv.mjs traces` with [rotation.fv.json](rotation.fv.json).
The Rust test `replay_paged_rotation` compares 100 traces with the worker after each pass.
For the host integration test, build the CMake target `paged_rotation_engine`.
Set `CRUCIBLE_PAGED_TEST_ENGINE` to its absolute path.
Run `cargo test -p crucible-server --lib real_pool_rotation_and_spill -- --ignored` from `rust/`.

## Promise

While a prompt waits and other requests decode, both move on:

- after one decode round, the prompt gets a chunk, when the next choice comes within `decode_max` (0.25 s) of the end of that round,
- a decoder that has output room at a choice waits for `decode_max` and one engine command at most.

A broken promise leaves a new request without a first token while other replies stream.
It can also stall a streaming reply during a long prompt.

## Properties

| Property | Meaning |
|---|---|
| `promptGetsItsTurn` | No two decode rounds follow each other while a prompt waits. |
| `decoderGetsItsTurn` | A decoder that has output room at a choice waits for `decode_max` and one command at most. |
| `rowsAreExact` | The server counts the prompt rows that the engine ran, also for a chunk that is smaller than the grid. |
| `chunkMoves` | Each chunk runs one row or more. |

With `promptGetsItsTurn` and `chunkMoves`, a prompt of n rows ends after 2n commands at most. So these safety properties also exclude
starvation. The model needs no temporal property.

## Findings

| Finding | Severity | State | Check | Direct test |
|---|---|---|---|---|
| A1: a slow round is due again at its end | high | fixed in #394 | `defect-round-start` | `slow_decode_round_yields_to_pending_prefill` |
| A2: decoders with slow clients take the turn of the prompt | low | fixed in #484 (`5a01147`) | `defect-turns` | `decoders_that_take_turns_yield_to_pending_prefill` |

### A1: a slow round is due again at its end

The wait of a decoder started at the start of its round. A round that took longer than 0.25 s was then due again at once, and a waiting
prompt got no chunk. `finish_decode_round` now takes the time at the end of the round.

### A2: decoders with slow clients take the turn of the prompt

`step_clock` returns the oldest clock of the decoders that have output room.

1. Two replies stream to clients that read slowly, so their output queues are full most of the time. A prompt waits.
2. Decoder A has room. Its round takes 0.37 s. Decoder B has no room and keeps its old clock.
3. The client of B reads. B has room, and its clock is older than 0.25 s. The next command is a round for B.
4. The client of A reads, and now the clock of A is old. The next command is a round for A.

As long as the clients take turns, the prompt gets no chunk. Two slow clients need rounds of 0.25 s or more for this. With more slow
clients in turn, shorter rounds are enough: each decoder then misses more rounds, and its clock gets older.
`Batch::prompt_waited` now records that a round ran while a prompt waited. The end of that round then counts for all decoders, and the
prompt gets one chunk. After that chunk the oldest clock counts again.

## Results

All 7 checks gave the expected result (TLC, Quint 0.33.1, 2026-12-26).

| Check | Result | Distinct states |
|---|---|---|
| `fairness` | 4 of 4 properties hold | 957 |
| `fairness-long-commands` | 4 of 4 properties hold | 1,401 |
| `defect-round-start` | `promptGetsItsTurn` fails after 4 steps | 732 |
| `defect-turns` | `promptGetsItsTurn` fails after 4 steps | 733 |
| `mutant-late-decode` | `decoderGetsItsTurn` fails | 464 |
| `mutant-chunk-counts-the-grid` | `rowsAreExact` fails | 43 |
| `mutant-chunk-without-floor` | `chunkMoves` fails | 22 |

## Bounds

The ages stop at a limit, so the state space is finite and TLC visits runs of any length. The bounds are:

- two decoders and one prompt of 1 to 9 units. A new prompt can come after each end,
- commands of 1/8 s to 1/2 s in steps of 1/8 s, and up to 1 s in `fairness-long-commands`,
- three levels of output room for each decoder: none, one round, or all passes of a chunk. The clients choose a new level before
  each command.

The model leaves these out:

- the order of two or more prompts (`next_prefill`) and their aging,
- the longer decode bound of a burst of new short requests (`burst_drain_max`, 1.5 s),
- the hold of a capped thought (`CAP_HOLD_SECONDS`) and the short burst of a last decoder (`nano_tail`). Both have their own time limit
  and their own tests,
- time between a round and the next choice. An open with a long state restore, an append, a close or a pool release can take 0.25 s or
  more. The next command is then one more decode round. A new request gets its first token only from a prefill chunk, so the prompts still
  get turns. Only clients that leave before their first chunk could make such opens again and again,
- a client that reads while a command runs. In the model a client reads just before a command. A decoder whose client reads during a round
  waits for that round and for one more chunk.

## Conformance test

`rust/crucible-server/src/sched/batch_tests/fairness_model.rs` replays `traces.itf.jsonl.gz` (62 traces of up to 40 steps) on the real
`Batch::schedule` with `CRUCIBLE_PREFILL_ADAPT` on. The test fills and drains the real output queues and gives each command the time of the
trace. After each step it compares the command, its decoders, each decoder clock, the clock of the last round and `prompt_waited` with the
model. It compares the server prompt rows with the rows that the fake engine ran.
At these prompt positions, every chunk has the 512-row floor.
In half of the commands the engine reports no cursor, so the row count of the server is also tested alone.

`code_mutants.py` checks six changes to prefill scheduling and three changes to lease rotation. Each test runs on a separate copy of the code.

## Commands

Run the conformance replay and code mutants from the repository root:

```sh
(cd rust && cargo test --offline -p crucible-server --lib the_scheduler_follows_the_fairness_model)
python3 tests/formal/sched-fairness/code_mutants.py
```

Run `quint verify --backend=tlc` (Quint 0.33.1) on `schedFairness.qnt` using the variants in `fv.json`.
Run `quint run --mbt` using the `traces` block in `fv.json` to rebuild `traces.itf.jsonl.gz`.
See [tests/formal/README.md](../README.md#how-to-run-checks).
Check covered-file drift with `git diff --name-only` against `syncCommit` in `fv.json`.
