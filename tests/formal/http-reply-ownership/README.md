# HTTP reply ownership

This folder holds a checked model of one HTTP request in `crucible-server`, from its admission to its last byte. The model is
`httpReplyOwnership.qnt` (Quint). TLC checks each order of events inside the bounds of a check. A Rust test replays runs of the
model on the real `Handler`.
Parent: [tests/formal/README.md](../README.md).

**State:** the model follows `syncCommit` in `fv.json` (`fd379af`, 2026-12-28). It found three defects of low severity. All three are open.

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
| `new` | `service.rs:350-364`, `handler.rs:929-930` | Takes a place, or gives 429. Puts the request in the list. |
| `track` | `handler.rs:981-992` | Submits the job. A cancel, a full queue or a closed engine refuses it. |
| `submitted`, `joined` | `handler.rs:993-1005` | Gives the job to the entry. Sends the 200 of a stream, if the client asked for no grammar. |
| `wait` | `handler.rs:615-660`, `1007-1155` | Reads events, looks at the client, sends keepalives and tokens. |
| `relay`, `fanin` | `handler/choices.rs:167-243` | Writes the frames of all choices. After an error, waits for each choice thread. |
| `concluded` | `handler.rs:1163`, `1210` | Takes the entry out of the list. After this, a cancel gives 404. |
| `deliver` | `response.rs:954-1147` | Sends the last bytes. |
| `fail`, `reply` | `handler.rs:415-446`, `814-834` | Decides the error, then sends JSON or an error event. |
| `closing`, `untrack`, `last` | `handler.rs:331-377`, `835-845` | Cancels the jobs, gives the place back, handles an unexpected failure (500). |

## Properties

| Property | Meaning | Changes that break it |
| --- | --- | --- |
| `oneHead` | The connection gets at most one status line. | `head-twice`, `json-in-stream`, `last-resort-json`, `choice-writes-head`, finding 3 |
| `oneEnd` | The reply has at most one end: `[DONE]` or one JSON body. | `choice-writes-done` |
| `headFirst` | No body byte goes out before the status line. | `early-keepalive` |
| `endLast` | No byte goes out after the end. | `frame-after-done` |
| `answered` | A client that stays gets one status line and one end, unless its thread had a panic. | `no-done` |
| `noFalse200` | An invalid grammar of the client never gives a 200. | `head-before-grammar`, `design-mark-on-pending` |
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

## Findings

Each finding is a promise that the code at `syncCommit` breaks. The option `--max-requests-per-client`, which is off by default, is
necessary for finding 2 and for the first part of finding 1. `fv.json` keeps each one as a check that expects the violation. A fix
changes a file in `covers`, and the replay fails until the model has the fix.

Two ignored tests show the findings on the real code. Findings 1 and 2 use the real listener:

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test http_reply_ownership_model -- --ignored --nocapture
```

### Finding 1: a panic keeps the place of the client

Severity: low. It needs a panic in a handler thread, and the suite knows no request that causes one.
Checks: `finding-place-lost-on-panic`, `finding-job-outlives-panic`.

1. The server runs with `--max-requests-per-client 1`. A request takes the place (`handler.rs:929`).
2. The handler thread has a panic while it waits for an event. The thread unwinds.
3. The connection slot goes back (`SlotPermit`, `listener.rs:277-304`), and the list entry goes too (`active_requests.rs:191-196`).
4. The code that returns the place is after the unwound call (`handler.rs:839-841`), so it does not run.
5. The next request of this client gets a 429, and each one after it, until the server starts again.

In the ignored test, all 1,000 requests after the panic get a 429, and `client_requests()` still counts one open request.

The second check shows the same gap for a job. A stop string ends the reply before the engine does. The entry leaves the list at
`handler.rs:1210`. A panic after that point finds no entry, so nothing cancels the job. It keeps its slot
until its own end, or until its full event queue reaches the output timeout (30 s by default).

Proposed fix: one drop guard in `do_post` that cancels `wire.jobs` and calls `release_client`. The check `assume-fixes` has this guard,
and both properties then hold.

### Finding 2: a client gets a 429 after a complete reply

Severity: low. The window is short, and a client that obeys `Retry-After` recovers.
Check: `finding-429-after-complete-reply`.

1. The server runs with `--max-requests-per-client 1`. A stream sends `[DONE]` (`response.rs:1144`).
2. The client reads the end and sends its next request on a new connection.
3. The first handler thread still cancels its jobs and drops its entry (`handler.rs:835-838`).
4. The new request reads the counter before `release_client` runs (`handler.rs:839-841`). It gets a 429.

The ignored test (debug build, loopback) sends 5,000 requests. Each one waits for the end of the last reply. In three runs, 297, 372 and 471
of them got a 429.

Proposed fix: give the place back before the last write. The entry already leaves the list before that write. The check `assume-fixes`
returns the place at that point, and `fair429` then holds.

### Finding 3: a second status line after a reset

Severity: low. The client is gone, so only the access log shows it.
Check: `finding-second-status-after-reset`.

1. A stream with no grammar has its job. An operator cancels the request with the API.
2. The client resets the connection. The handler sends the 200 (`response.rs:428`), and the end of the headers fails (`response.rs:435`).
3. `headers_sent` stays false, although `wire.response_started` is true.
4. The handler reads the cancel. It takes the branch for a reply with no status line (`handler/requests.rs:153-157`).
5. The connection gets a second status line, 499. The access log then has two statuses for one request.

The ignored test prints `[200, 499]` for one request on the real `Handler`.

Proposed fix: in `end_cancelled`, send no JSON when `wire.response_started` is true. `last_resort` already has this rule (`handler.rs:371`).

## The early 200 (#379)

At `syncCommit`, a stream with a grammar of the client sends no byte before its first event (`handler.rs:998`). This prevents a 200 for a
bad grammar. It also means no status line and no keepalive while the request waits. `today-silent` checks this fact.

The model also has a design that opens the stream earlier. The scheduler marks a grammar as accepted when the engine refuses the open
only because the KV pool is full, or when the open succeeds. The next idle poll of the handler then sends the 200.

- `design-early-200` and `design-early-200-choices` have one request and assume the fixes of findings 1 and 2. All properties hold.
- `design-speaks-early` shows that the client then gets bytes before its first event.
- `mutant-design-mark-on-pending` sets the mark when the compile starts. TLC then finds a 200 for an invalid grammar.

The design depends on two rules:

- The engine checks the grammar before the pool.
- With `GATE = "accepted"`, `waits_for_grammar` also waits on `constraint_busy` after the engine accepted the grammar. At `syncCommit`,
  a new request gets a 503 there (`sched/batch/command.rs:375-386`).

## Bounds and results

Quint 0.33.1 and TLC, 2026-12-28. All 35 checks gave the expected result.

| Check | Scope | Distinct states | Depth |
| --- | --- | --- | --- |
| `code` | two requests, the code | 3,617,432 | 34 |
| `code-one` | one request, the code | 129,908 | 22 |
| `code-choices` | one request with two choices, the code | 4,118,272 | 36 |
| `code-without-panic` | two requests, no panic, also `noOrphanJob` and `placeReturned` | 2,952,888 | 34 |
| `assume-fixes` | two requests, the fixes of findings 1 and 2, all properties | 4,401,060 | 34 |
| `today-silent` | one request, the fact `silentUntilEvent` | 129,908 | 22 |
| `design-early-200` | one request, the early-200 design | 140,262 | 22 |
| `design-early-200-choices` | two choices, the early-200 design | 5,055,770 | 36 |

- Two requests of one client address, one engine slot, and one or two places. Request 1 has all choices and disturbances. Request 2 is a
  plain whole reply that competes for the place and the slot.
- Request 1 has up to two tokens, and request 2 has one.
- `code-choices` and `design-early-200-choices` have one request with two choices. Their channel holds two frames. The code has 64.
  These checks have no slot limit, no panic, no unexpected failure and no failed reply.
- `fair429` has content only with two requests and one place, and `siblingsStop` only with two choices.
- Each invariant has at least one check that breaks it. TLC breaks an invariant with each of the 22 changed models.

## Conformance

`rust/crucible-server/tests/http_reply_ownership_model.rs` runs 320 traces of the check `code`: 300 random traces and 20 witnesses, with up
to 80 steps each. Each request runs the real `Handler::dispatch` on its own thread. The thread stops at its calls into the tokenizer, the
backend, the job, the log and the connection. The trace says when the thread goes on. After each step the test compares:

- the status lines, the status, the body, the ends and the error text that the connection got,
- the entries of `active_requests.list()`,
- the cancel state of each job, when no API cancel is between its two steps, and
- the counter of `client_requests()`.

Before each event of a request with no head, the test also does one idle poll and checks that the handler writes nothing. It does this
while the client is there and the entry is in the list. The test fails if the traces do not have each of the 18 handler,
client, API and shutdown actions in its list. The action `poll` is the 19th: a cancel or a lost client ends a silent wait. The simulator
does not select it. The test `a_silent_wait_ends_after_a_cancel_or_a_lost_client` runs it on the real `Handler` in six cases, and TLC has
all its orders.

`code_mutants.py` changes the handler in a private copy of the tree. The replay catches all 18 changes:

| Change | What the replay sees |
| --- | --- |
| `head-before-grammar` | a 200 before the first event of a request with a grammar |
| `head-twice`, `json-in-stream`, `last-resort-json` | a second status line |
| `early-keepalive` | a comment before the status line |
| `no-done` | a stream without its end |
| `no-settle`, `entry-stays`, `entry-outlives-panic` | an entry that stays in the list |
| `settle-ignores-cancel`, `cancel-forgotten` | a cancelled request without its 499 |
| `deaf-to-cancel`, `deaf-to-leave` | a handler that waits on after a cancel, or after the client left |
| `silent-stream-error` | an open stream that ends with no error event |
| `late-job-runs-on`, `jobs-run-on` | a job that nobody stops |
| `place-kept`, `one-place-more` | a wrong counter of the client, or no 429 |

The 20 witnesses make sure that the traces contain the rare cases:

- a bad grammar, and a dropped implicit grammar,
- a cancel or a lost client while the job still runs,
- a cancel before the job joins, and a cancel after the last event,
- a timeout, and a shutdown in the queue or in the stream,
- a broken last write, and a panic, and
- findings 1 and 2.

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

- pro mode and thought continuations,
- the tool-call retry (see [tool-loop-retry](../tool-loop-retry/README.md)),
- the frames of the API adapters,
- HTTP parsing and keep-alive connections, and
- the limit of the connection slots.

The model depends on three platform rules:

- A panic unwinds the thread. The Cargo profiles set no other panic strategy.
- `client_gone` and a failed write are the only signs of a client that left. Either can come late, and the model lets both do so.
- A client that sees the last bytes can act at once. The ignored test shows this on loopback.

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
