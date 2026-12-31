# HTTP reply ownership

This folder holds a checked model of one HTTP request in `crucible-server`, from its admission to its last byte. The model is
`httpReplyOwnership.qnt` (Quint). TLC checks each order of events inside the bounds of a check. A Rust test replays runs of the
model on the real `Handler`.
Parent: [tests/formal/README.md](../README.md).

**State:** The server fixes all three findings below. TLC checked all 17 properties over 6,536,102 states in `code`.
The model now includes cancellation before headers, choice thread creation and frame writes.
Since issue 694 it also has the early head: a stream with a grammar of the client gets its 200 after the engine opened its job.
The replay exercises both sides of the header check: a JSON 499 before the write and a stream error after HTTP 200.

## Promise

A client that sends a request gets one status line, one reply and one end. This stays true when:

- the request waits in the queue, or its grammar compiles,
- the engine refuses the grammar,
- the client leaves in the queue or in the stream,
- an operator cancels the request with `POST /v1/requests/{id}/cancel`,
- the server closes its engine, or
- the choices of one reply share the connection (`n > 1`).

An invalid grammar of the client gives status 400, not 200. A grammar that the server added (an implicit grammar) gives no error.
Each exit gives back what the request had: its entry in the list, its jobs with their slots, and its place in
`--max-requests-per-client`.

A broken promise shows itself as one of these faults:

- JSON inside an open stream, or a second status line,
- a 200 for a bad grammar,
- a client that waits without end,
- a slot that nobody uses, or
- a 429 for a client with no open request.

## Why this target and this tool

One handler thread writes the reply. The scheduler, the cancel API, the client and the engine shutdown act between any two of its
steps. A panic can end the thread at each step. The code keeps the state in several places: `headers_sent`, `response_started`, the
list entry, its cancel flag, the jobs and the client counter. A unit test gives one order. TLC gives all orders in the bounds.

## The model

A request goes through these segments. The names are the values of `pc`.

| Segment | Code (`rust/crucible-server/src`) | What the handler does |
| --- | --- | --- |
| `new` | `service.rs:454-469`, `handler.rs:902-903,949` | Takes a place, or gives 429. Puts the request in the list. |
| `track` | `handler.rs:1000-1011` | Submits the job. A cancel, a full queue or a closed engine refuses it. |
| `submitted`, `joined` | `handler.rs:1012-1025` | Gives the job to the entry. Sends the 200 of a stream, if the client asked for no grammar. |
| `wait` | `handler/waiting.rs`, `handler.rs:1027-1175` | Reads events, looks at the client, sends keepalives and tokens. Sends the 200 of a stream with a grammar of the client after the engine opened its job. |
| `relay`, `fanin` | `handler/choices.rs:167-243` | Writes the frames of all choices. After an error, waits for each choice thread. |
| `concluded` | `handler.rs:1183`, `1230` | Takes the entry out of the list. After this, a cancel gives 404. |
| `deliver` | `response.rs:955-1148` | Sends the last bytes. |
| `fail`, `reply` | `handler.rs:424-457`, `824-844` | Decides the error, then sends JSON or an error event. |
| `closing`, `untrack`, `last` | `handler.rs:333-379`, `845-853` | Cancels the jobs, gives the place back, handles an unexpected failure (500). |

## Properties

| Property | Meaning | Changes that break it |
| --- | --- | --- |
| `oneHead` | The connection gets at most one status line. | `head-twice`, `last-resort-json`, `choice-writes-head`, `defect-second-status-after-reset` |
| `oneEnd` | The reply has at most one end: `[DONE]` or one JSON body. | `choice-writes-done` |
| `headFirst` | No body byte goes out before the status line. | `early-keepalive` |
| `endLast` | No byte goes out after the end. | `frame-after-done` |
| `answered` | A client that stays gets one status line and one end, unless its thread had a panic. | `no-done`, `json-in-stream` |
| `noFalse200` | An invalid grammar of the client never gives a 200. | `head-before-grammar`, `head-before-rows`, `design-mark-on-pending` |
| `only400ForGrammar` | Only an invalid grammar of the client gives a 400. | `implicit-refusal` |
| `implicitGoesOn` | No refusal of an open ends a job with an implicit grammar before its first token. | `implicit-busy` |
| `cancelHolds` | A cancel with status 200 and a complete reply exclude each other. | `no-settle`, `entry-stays`, `flag-after-lock` |
| `cancelAnswer` | A cancelled request ends with the 499 error, as JSON or in its open stream. A panic or an unexpected failure (500) is an exception. | `cancel-forgotten` |
| `cancelReachesAll` | After the cancel call, each job of the entry is stopped, also a job that came late. | `late-job-runs-on` |
| `noStrand` | No handler waits for a job that the scheduler forgot. | `silent-shutdown` |
| `siblingsStop` | The first error of one choice stops the jobs of all choices. | `siblings-run-on` |
| `unlisted` | A request that ended is not in `GET /v1/requests`. | `entry-outlives-panic` |
| `noOrphanJob` | A request that ended has no job that runs on. | `jobs-run-on`, finding 1 |
| `placeReturned` | A request that ended holds no place of its client. | `place-kept`, finding 1 |
| `fair429` | A 429 comes only when a request of the client is still open. | finding 2 |

`noStrand` is a safety property. It says that a waiting handler has a live job, an event, or a cancel. The model has no fairness rule
and no temporal property.

## Findings (fixed)

Each finding below broke a promise in the pre-fix code at `fd379af`. `fv.json` keeps each pre-fix behavior as a `defect-*` check that expects the violation when reverted.

All three regression tests run in the default suite:

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test http_reply_ownership_model
```

### Finding 1: a panic keeps the place of the client (fixed)

Severity: low (historical). Regression checks: `defect-place-lost-on-panic`, `defect-job-outlives-panic`.

1. The server runs with `--max-requests-per-client 1`. A request takes a `ClientPermit`.
2. In pre-fix code, a panic skipped the manual `release_client` call and kept the client slot until restart.
3. A panic after `settle()` also found no entry in `ActiveRequests`, so no code cancelled the job.

Fix: `Service::admit_client` returns an RAII `ClientPermit` stored in `Tracked`. `Tracked::drop` releases the permit and cancels unsettled or unstopped jobs on unwind. Both `placeReturned` and `noOrphanJob` hold in `code`.

### Finding 2: a client gets a 429 after a complete reply (fixed)

Severity: low (historical). Regression check: `defect-429-after-complete-reply`.

1. In pre-fix code, a stream sent `[DONE]` before `release_client` ran.
2. A client sending its next request immediately after `[DONE]` hit a 429 under `--max-requests-per-client 1`.

Fix: `Tracked::settle()` releases the `ClientPermit` before final reply bytes go out, and utility POST routes release it before `send_json`. `fair429` holds in `code`, and 500 back-to-back loopback requests return 200 with zero 429s.

### Finding 3: a second status line after a reset (fixed)

Severity: low (historical). Regression check: `defect-second-status-after-reset`.

1. A stream with no grammar has its job, and an API cancel arrives.
2. The client resets the connection between `send_response(200)` and `end_headers()`, leaving `headers_sent` false while `wire.response_started` is true.
3. In pre-fix code, `end_cancelled` wrote a second 499 status line.

Fix: `end_cancelled` and `send_api_error` skip JSON output when `wire.response_started` is true. `oneHead` holds in `code-head-fails`, and `a_reset_in_the_head_of_a_cancelled_stream` records `[200]`.

## The early 200 (#694, #379)

A stream with a grammar of the client holds its 200 back, because the engine can still refuse the grammar with a 400. The head goes out with
the first token, or in the first idle poll after `KEEPALIVE_SECONDS` when the engine opened a job of the request (`opened` in
`handler/waiting.rs`). A prompt of many hours thus has a status line and keepalives.

The scheduler shows an admitted job as a running prompt before the engine answers its open. So `opened` needs prompt rows or a token. A job
that ended with rows also counts, and a refused open ends with 0 rows. `GATE = "rows"` sets the mark together with the open. The code sees it
a little later, at the first rows.

- `code`, `code-one`, `code-head-fails` and `code-choices` have the early head. All properties hold.
- `code-speaks-early` shows that the client gets bytes before its first event.
- `before-694-silent` (`GATE = "event"`) is the code before issue 694: no byte before the first event.
- `mutant-head-before-rows` sets the mark for an open that the engine can still refuse. TLC then finds a 200 for an invalid grammar.

The model also has the design of issue 379 (`GATE = "accepted"`). It opens the stream earlier: the scheduler also marks a grammar as accepted
when the engine refuses the open only because the KV pool is full.

- `design-early-200` and `design-early-200-choices` have one request. All properties hold.
- `design-speaks-early` shows that the client then gets bytes before its first event.
- `mutant-design-mark-on-pending` sets the mark when the compile starts. TLC then finds a 200 for an invalid grammar.

This design depends on two more rules:

- The engine checks the grammar before the pool.
- `waits_for_grammar` also waits on `constraint_busy` after the engine accepted the grammar. Today a new request gets a 503 there
  (`sched/batch/command.rs:375-386`).

## Bounds and results

Quint 0.33.1 and TLC. All 37 checks of `fv.json` ran on 2026-12-30 and gave the expected result.

| Check | Scope | Distinct states | Depth |
| --- | --- | --- | --- |
| `code` | two requests, fixed code, all 17 properties | 6,536,102 | 34 |
| `code-one` | one request, fixed code, all 17 properties | 155,276 | 22 |
| `code-head-fails` | one request with broken headers (`HEAD_FAILS = true`), all 17 properties | 161,456 | 22 |
| `code-choices` | one request with two choices, fixed code | 5,322,036 | 36 |
| `before-694-silent` | one request, the code before issue 694, the fact `silentUntilEvent` | 146,876 | 22 |
| `design-early-200` | one request, the early-200 design | 159,002 | 22 |
| `design-early-200-choices` | two choices, the early-200 design | 5,641,946 | 36 |

- Two requests of one client address, one engine slot, and one or two places. Request 1 has all choices and disturbances. Request 2 is a
  plain whole reply that competes for the place and the slot.
- Request 1 has up to two tokens, and request 2 has one.
- `code-choices` and `design-early-200-choices` have one request with two choices. Their channel holds two frames. The code has 64.
  These checks have no slot limit, no panic, no unexpected failure and no failed reply.
- `fair429` has content only with two requests and one place, and `siblingsStop` only with two choices.
- Each invariant has at least one check that breaks it. TLC breaks an invariant with each of the 23 changed models.

## Conformance

`rust/crucible-server/tests/http_reply_ownership_model.rs` runs 321 traces of the check `code`: 300 random traces and 21 witnesses, with up
to 80 steps each. Each request runs the real `Handler::dispatch` on its own thread. The thread stops at its calls into the tokenizer, the
backend, the job, the log and the connection. The trace says when the thread goes on. After each step the test compares:

- the status lines, the status, the body, the ends and the error text that the connection got,
- the entries of `active_requests.list()`,
- the cancel state of each job, when no API cancel is between its two steps, and
- the counter of `client_requests()`.

The job shows its phase and its rows from the model (`Job::progress`). An open that the engine can still refuse shows a prompt with 0 rows.

Before each event of a request with no head, the test also does one idle poll and checks that the handler writes nothing. It does this
while the client is there, the entry is in the list, and the engine opened no job of a stream. The test fails if the traces do not have each of the 20 handler,
client, API and shutdown actions in its list. The action `poll` is the 21st: a cancel or a lost client ends a silent wait. The simulator
does not select it. The test `a_silent_wait_ends_after_a_cancel_or_a_lost_client` runs it on the real `Handler` in six cases, and TLC has
all its orders.

`code_mutants.py` changes the handler in a private copy of the tree. The replay catches all 20 changes:

| Change | What the replay sees |
| --- | --- |
| `head-before-grammar` | a 200 before the first event of a request with a grammar |
| `head-before-rows` | a 200 while the engine can still refuse the open |
| `silent-prefill` | no 200 and no comment while the prompt runs |
| `head-twice`, `last-resort-json` | a second status line |
| `json-in-stream`, `silent-stream-error` | an open stream that ends with no error event |
| `early-keepalive` | a comment before the status line |
| `no-done` | a stream without its end |
| `no-settle`, `entry-stays`, `entry-outlives-panic` | an entry that stays in the list |
| `settle-ignores-cancel`, `cancel-forgotten` | a cancelled request without its 499 |
| `deaf-to-cancel`, `deaf-to-leave` | a handler that waits on after a cancel, or after the client left |
| `late-job-runs-on`, `jobs-run-on` | a job that nobody stops |
| `place-kept`, `one-place-more` | a wrong counter of the client, or no 429 |

The 21 witnesses make sure that the traces contain the rare cases:

- a bad grammar, and a dropped implicit grammar,
- a stream with a grammar of the client that opens before its first token and then ends with an error,
- a cancel or a lost client while the job still runs,
- a cancel before the job joins, and a cancel after the last event,
- a timeout, and a shutdown in the queue or in the stream,
- a broken last write, a panic with cleanup, and back-to-back replies with one client permit.

## What the suite covers by model only

- **Choices.** The replay has `n = 1`. TLC covers the relay of `n = 2`, and `handler/tests/choices.rs` tests the real threads.
- **The scheduler.** The replay uses a fake that copies the rules of the model. The [sched-fork-pd](../sched-fork-pd/README.md) and
  [admission](../admission/README.md) suites replay the real one.
- **The order inside a cancel.** The replay calls `cancel` as one step. TLC checks the gap between the flag and the stop of the jobs.
- **The deadline.** The replay gives the timeout as an error at the read.
- **A cancel between an error and its disposition.** The replay does the read of the error and the disposition as one step.
- **A panic with two choices.** The model and the replay have a panic only with `n = 1`.
- **The text of a reply.** The replay compares error texts and the end of a reply. It does not compare tokens or headers.

These parts are outside the model:

- the headers and keepalives of a stream while a remote prefill holds its submission (`handler/tests/prefill_wait.rs` tests them),
- pro mode and thought continuations,
- the tool-call retry (see [tool-loop-retry](../tool-loop-retry/README.md)),
- the frames of the API adapters,
- HTTP parsing and keep-alive connections, and
- the limit of the connection slots.

The model depends on three platform rules:

- A panic unwinds the thread. The Cargo profiles set no other panic strategy.
- `client_gone` and a failed write are the only signs of a client that left. Either can come late, and the model lets both do so.
- A client that sees the last bytes can act at once. The loopback test `the_place_of_a_client_on_the_real_listener` exercises this directly.

## Run it

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test http_reply_ownership_model
python3 -I tests/formal/http-reply-ownership/code_mutants.py
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) on `httpReplyOwnership.qnt` with the variants and invariants in `fv.json`. Run one Quint
  command at a time, because Quint uses one local port. See [tests/formal/README.md](../README.md#how-to-run-checks).
- After each change of the model, run `quint run --mbt` with the `traces` settings in `fv.json`. This makes `traces.itf.jsonl.gz` again.
- After a change of the server, run `git diff --name-only` against `syncCommit` in `fv.json`. Compare each changed file in `covers` with the
  model. Then update `syncCommit`.
