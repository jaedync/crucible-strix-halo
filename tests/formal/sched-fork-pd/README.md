# Batch scheduler: forks, appends, pauses and PD retry

This folder holds a checked model of the batch scheduler of `crucible-server`. The model is `schedForkPd.qnt` (Quint). TLC
checks each order of events inside the bounds of a check. A Rust test replays runs of the model on the real scheduler.

**State:** the model follows `syncCommit` in `fv.json` (2026-12-28). It covers the API cancel with its reserved IDs (#480), the output
timeout and the close after a command (#415), prefill chunks that end before the prompt (#384), the implicit grammar (#482) and its dead
end (#506). The first version followed v0.57.0 (`8cb5bf2`) and found six defects. Three more came later: finding 7 from an audit, finding 8
from a review and finding 9 from `../tool-loop-retry`. All nine are fixed. The choice between a decode round and a prefill chunk (#394) has its own record in `../sched-fairness`.

## Promise

A client that sends a request gets each token once and exactly one end. This stays true when the request:

- forks from another choice of the same prompt (`n > 1`),
- takes the slot of a held thought (`enqueue_append`),
- is paused by a full KV pool and resumes later,
- waits for its grammar, or loses a grammar that the server added (an implicit grammar), also in the middle of its reply,
- goes to the remote prefill helper and comes back (PD retry), or
- has a client that reads too slowly (output timeout).

An operator who cancels a request with `POST /v1/requests/{id}/cancel` and gets status 200 stops each of its jobs. The ID that
`GET /v1/requests` shows is the ID in the log lines of its first job, also after a pause, a second open or an append. The other choices
have their own IDs, as `docs/SERVER.md` says. Each one keeps the ID of its first open.

A broken promise shows itself as a reply that stops in the middle, a request that never ends, a slot that nobody can use, or
rows of one tenant in the answer of another. A broken cancel shows itself as a reply that goes on after status 200, or as the cancel of
another request.

## Why this target and this tool

One worker thread owns the scheduler state. HTTP handlers, client disconnects, the clock, the PD helper and the engine can
act between each two worker phases. A unit test gives one order. TLC gives all orders in the bounds, and it gives the
shortest event order for each broken property.

## Properties

| Property | Meaning |
|---|---|
| `slotOwnership` | Each slot is free, has one lease, or is kept for one continuation. The engine and the server agree on each lease. |
| `noLostJob` | A request that a client can wait for is in exactly one queue or lease. A request that ended is in none. A lease that the output timeout ended stays until the close phase of the same pass. |
| `oneEnd` | A client that stayed gets exactly one end. No client gets two. |
| `noLostToken` | A lease or a paused record goes on after the last sent token, and a reply that no stop token ends has `max_tokens` tokens. |
| `reservationExact` | The pending tokens of `Admission` are the prompts that wait for a slot. |
| `isolation` | Rows of one tenant or mode never serve another one. |
| `forkAtPromptEnd` | A fork names only a lease that is at the end of the same prompt. |
| `appendQueue` | Each held job has one continuation at most, and the queue is bounded. |
| `steppedMark` | The `stepped` mark says if the lease ran a decode row. |
| `stopsAtCap` | A job stops at its think cap until the answer comes, the thought closes, or the timeout passes. |
| `openFits` | The engine has a slot (and a loop bank) for each open, in the class that the server took. |
| `ticketKept` | A remote payload stays with its job until an open takes it. |
| `backoffKept` | No open while the grammar backoff runs. |
| `pausedFirst` | A new request does not take a slot that a paused job can use. |
| `noThrash` | A paused job resumes only when a lease ended after its pause, or when no lease runs. |
| `resumesInTime` | A paused job that can resume does resume in the same pass, also after a lease ended while the pool stops new requests. A job whose resume the engine refused in this pass can wait for the next pass. |
| `noStuckJob` | When the engine takes each open and each timer ran out, the next pass makes progress. |
| `compileBudget` | `COMPILE_TIMEOUT` comes only after a grammar wait of 120 s. |
| `siblingsWait` | Siblings wait for a leader that pauses before its first token. |
| `replyGoesOn` | A full compile queue or a full admission limit does not end a reply that already gave output. |
| `idIsUnique` | At each open, the engine ID is new: no lease has it and no other request reserved it. |
| `shownIdStays` | The log lines, the list and the order of the paused jobs use one ID for each job: the reserved ID, or else the ID of its first open. A second open, a pause or an append does not change it. |
| `oneWinner` | A cancel with status 200 and a complete reply exclude each other. |
| `cancelReachesAll` | After the 200, each job that the handler added to the request is stopped: the choices, the answer, and a job that came during the cancel. |
| `implicitGoesOn` | No refusal of an open, no slow compile and no dead end of an implicit grammar ends a turn. |
| `grammarStaysOff` | A job that lost its implicit grammar has no lease with a grammar any more. So it has one dead end at most. |
| `implicitKeepsPlace` | A later request does not take the slot of a job that waits for its implicit grammar. |
| `implicitWaitIsShort` | A job loses its implicit grammar at the first refusal that comes more than `IMPLICIT_WAIT_SECONDS` (1 s) after the first one. |
| `continuationGoesOn` | A continuation does not wait behind the pool block of other jobs while a slot for it is free. |

All checks on the code have the first 28 properties. One property has a smaller scope:

- `continuationGoesOn` is in `kept`, `kept-slot`, `kept-slot-timeout`, `classes`, `classes-no-hold` and `groups`. In the
  configurations `pool` and `append` a pause can take the held slot of the first job. Its answer then queues as an ordinary
  request and waits for the full pool. That is the rule of `publish_paused`, and it breaks this property.

`noStuckJob` is a safety property: it asks for progress in the next pass from each reachable state. The model has no
fairness rule and no temporal property.

## Findings

Each finding is a promise that an earlier version of the code broke. Findings 1 to 6 and 9 have a `FIX_` constant in the model. The value 0
is the code before the fix, and the default is the code of now. A `defect-*` check sets the old value and expects the violation. The check
of finding 8 puts the old expression back. A check with the fix has the same jobs and at least the same budgets, and it passes. The
tests of findings 1 to 6 are in `sched/batch_tests/state_order_tests.rs`. The tests of findings 7 to 9 are in
`sched/request_id_tests.rs` and `sched/batch_tests/implicit_constraint_tests.rs`.

| Finding | Severity | State | Checks that pass now | Direct test |
|---|---|---|---|---|
| 1: an old grammar wait ends a resumed request | medium | fixed in `#383` | `compile-clock` | `a_resume_waits_for_its_grammar_after_a_long_decode`, `a_pool_wait_ends_the_compile_wait` |
| 2: a full compile queue ends a reply with output | high | fixed in `#383` for a resume and an answer, and in `#399` (`ff653c2`) for a sibling | `full-queue`, `full-queue-answer`, `full-queue-choices` | `a_started_reply_waits_for_a_full_compile_queue`, `a_sibling_of_a_started_choice_waits_for_a_full_compile_queue` |
| 3: a continuation loses its kept slot | medium | fixed in `#383` and `#393` | `kept-slot`, `kept-slot-timeout` | `a_compiling_continuation_keeps_its_slot` and the three tests after it |
| 4: siblings do not wait for a paused leader | low | fixed in `#383` | `paused-leader` | `siblings_wait_for_a_leader_that_pauses_in_its_prompt` |
| 5: a job resumes in the pass after its pause | low | fixed in `#393` | `early-resume`, `early-resume-cap`, `early-resume-append` | `an_end_in_the_pass_of_a_pause_does_not_resume_the_paused_job` |
| 6: the admission limit ends a reply after its thought | medium | fixed in `#400` (`685494e`) | `append`, `append-timeout`, `append-cancel`, `early-resume-append` | `a_refused_append_continuation_passes_the_admission_limit`, `an_unheld_continuation_passes_the_admission_limit`, `a_continuation_releases_its_over_limit_reservation_on_every_exit` |
| 7: an engine error line shows the ID of the engine | low | fixed in `#484` (`5a01147`) | outside the model | `a_refused_append_shows_the_id_of_the_request`, `a_failed_step_shows_the_ids_of_its_requests` |
| 8: a second open changes the ID of a job with no reserved ID | low | fixed in `#484` (`5a01147`) | each check with a second open, for example `pool` and `implicit-answer` | `a_job_without_a_reservation_keeps_its_first_id_when_it_opens_again`, `the_line_of_a_dropped_grammar_has_the_id_of_the_request` |
| 9: a dead end of an implicit grammar ends the turn | high | fixed in `#506` (`8fbe702`) | `dead-end` and the six `dead-end-*` checks after it | `an_implicit_dead_end_reopens_once` |

### Finding 1: an old grammar wait ends a resumed request at once

`compile_waits` kept the time of the first refusal until the job ended. A successful open did not remove it.

1. A request with a grammar opens at 0 s. The engine answers `constraint_pending`.
2. The second open succeeds. The request decodes.
3. A full KV pool pauses it after 120 s.
4. The engine dropped the compiled grammar from its cache, so the resume gets one `constraint_pending`.
5. The server compared 121 s with the limit of 120 s. The client got `COMPILE_TIMEOUT` after a wait of 0 s.

Now `finalize_command` removes the entry when an open succeeds. The `kv_pool_busy` branch removes it too, because the
engine checks the grammar before the pool.

### Finding 2: a full compile queue ends a reply that already gave output

`constraint_busy` was final and gave status 503.

1. A request with a grammar decodes and gives tokens.
2. A full KV pool pauses it.
3. Eight other grammars fill the compile queue, and the grammar of the request is not in the cache.
4. The resume gets `constraint_busy`. The client got an error in the middle of the reply.

The same happened to a continuation after its thought. `waits_for_grammar` now treats `constraint_busy` as a wait for a
paused job and for a continuation. A new request still gets the 503.

The update of this model to `980af4f` found a third case. The siblings of an `n > 1` reply open after the first token of the
leader. A sibling that got `constraint_busy` ended with the 503, and one failed choice ends the complete reply
(`handler/choices.rs`). The check `half-fix-full-queue-choices` has the event order. A sibling now waits too.

### Finding 3: a continuation loses its kept slot while its grammar compiles

`compile_pending` gave the slot to `free_contexts`, also when `admit_successor` took it from `kept`.

1. A thought ends. Its slot is kept for the answer, which has a grammar.
2. The answer opens on the kept slot. The engine answers `constraint_pending`. The slot was now an ordinary free slot.
3. Another request gets `kv_pool_busy`, so `kv_pool_blocked` is set.
4. The grammar is ready and a slot is free. `admit_waiting` returned before it looked at the continuation, and the answer
   waited until another lease ended.

Now `keep_while_compiling` puts the slot back in `kept`, and `admit_successor` respects the backoff. The limit of the compile
ends this wait, not `KEEP_SECONDS`. Without the backoff the worker opens again and again (check `half-fix-kept-slot`).

### Finding 4: siblings do not wait for a paused leader

`Batch::leader` looked in `active` and in `waiting`, and not in `paused`.

1. A request with `n = 2` opens. Its sibling waits for the end of the prompt.
2. A full KV pool pauses the leader before its first token.
3. `leader` returned `Passed`. The sibling went to the ordinary queue and computed the same prompt once more.

Now a paused leader with no output counts as `Coming`, and `open_resumed` sends `fork_children`. Without `fork_children` the
engine keeps no fork output and each fork becomes a cold open (check `half-fix-paused-leader`).

### Finding 5: a job can resume in the pass after its pause

`publish` handles all events of a pass before it releases the leases that ended. The pause stored `completion_epoch` first,
and then the release added 1.

1. Requests A, B and C decode on three slots.
2. In one pass A ends, B needs a page, and the pool pauses C.
3. The server stored epoch 0 for C and released A. The epoch was now 1.
4. In the next pass C resumed while B still ran, although no lease ended after the pause.

Now `publish_paused` counts the ends of the same pass, and `publish` keeps the pool closed after such a pass.

### Finding 6: the admission limit ends a reply after its thought

An append that the engine refuses becomes an ordinary request. It then needed room under the limit of pending tokens
(`serve_held`). `batch_continue` had the same limit when the slot was no longer held.

1. A thought is held at its cap, and its answer is in the append queue.
2. Other requests wait for a slot and fill the limit of pending tokens.
3. The engine refuses the append, for example with `constraint_pending`.
4. The client got the thought and then status 503.

Now the answer of an accepted request passes the pending-token and waiting-queue limits. `serve_held` puts the fallback
continuation into `waiting` and adds its tokens to `pending`. `batch_continue` uses `Reservation::for_continuation` when
the slot is no longer held. Ordinary new requests still stop at `Admission::limit` while the continuation waits. The
continuation releases its exact pending tokens when it opens, cancels, or ends with an error. The check `defect-answer-limit`
keeps the old behavior (`FIX_ANSWER_LIMIT = 0`).

### Finding 7: an engine error line shows the ID of the engine

The model shows that a request can have two IDs: a request that the pool refused opens again with a new engine ID. `docs/SERVER.md`
promises that the log lines of a request have the ID of the list. Two lines broke this:

- `append.rs` `append_command`: the line for a refused append had the engine ID,
- `command.rs` `ingest_error_event`: the line for a failed decode command or a prefill of several requests had the engine IDs.

An operator who searched the log for the ID of the list did not find the error. Both lines now use `Batch::logged_id`. The log lines are
outside the model. The silence line of a command that runs too long keeps the ID of the engine (`ActiveSlotDiag`), with the
ID of the client next to it.

### Finding 8: a second open changes the ID of a job with no reserved ID

The other choices of a reply and the continuations reserve no ID. `open_with` gave such a job the engine ID of each new open.

1. A further choice opens with the engine ID 2. Its error line shows 2.
2. The pool refuses the open, or the choice loses its implicit grammar.
3. The choice opens again with the engine ID 3. Its `crucible_turn` line shows 3.

A review of #484 found this. The model had the same rule as the code, and `shownIdStays` looked only at reserved IDs. Now the code and the
model keep the ID of the first open, and the property looks at each job. The check `defect-unreserved-id-changes` has the old rule. Paused
jobs resume in the order of their shown IDs, so a choice that opened two times keeps its earlier place.

### Finding 9: a dead end of an implicit grammar ends the turn

The first versions of this model had this error as a stated limit. The record `../tool-loop-retry` showed that a valid request can reach it.

1. The server adds a grammar to a request. The request decodes and gives tokens.
2. The grammar has no legal token for the next draw. The engine ends the lease with `constraint_dead_end`.
3. `publish` sent the error with status 503 and released the job, although the client did not ask for a grammar.

Now `publish` takes the grammar away and pauses the job with its tokens. The end of the lease freed a slot and pages. So `lease_ended` adds 1
to the epoch after the pause, and the job can resume in the next admission phase, also while other leases run. A job at its think cap and a job
behind an earlier paused job still wait, as after each pause. The new open has the tokens
and no grammar. These rules carry the result, and a mutant takes each one away:

- the pause does not count the end of its own lease (`mutant-dead-end-waits-for-a-peer`), and that end opens the pool again
  (`mutant-dead-end-keeps-epoch`),
- the job stays in the scheduler (`mutant-dead-end-releases-the-job`) with each token that it gave (`mutant-dead-end-loses-tokens`),
- `drop_implicit_constraint` reads the mark of the job itself. A sibling can still hold the grammar that its leader lost, and its own dead end
  must not end the reply (`mutant-dead-end-reads-the-leader`),
- the resume sends no grammar (`mutant-dead-end-keeps-the-grammar`).

A dead end of a grammar that the client asked for still ends the turn with one error (check `dead-end-explicit`).

### Audit of the implicit grammar (#482)

The server adds a grammar for tool calls that the client did not ask for (`structured/implicit.rs`). These rules of the scheduler are in the
model, and a mutant takes each one away:

- a refusal of the grammar takes it away, and the job opens again at once (`mutant-implicit-refusal-ends-turn`),
- after 1 s, or when an earlier grammar was slow, the job opens without it (`mutant-implicit-waits-on`) and gets no timeout error
  (`mutant-dropped-grammar-times-out`),
- a free slot waits for each job whose implicit grammar compiles. Later requests can take only the other slots
  (`mutant-implicit-loses-place`),
- a paused job keeps its place while its implicit grammar compiles, before new requests (`mutant-paused-implicit-loses-place`) and before
  the paused jobs after it (`mutant-paused-implicit-lets-others-pass`).

A continuation and a sibling go without the grammar that their first job lost. The checks `implicit*` found no defect.

### Audit of the API cancel (#480)

The checks `api-cancel*` have each order of the cancel, the handler and the worker: a cancel before the submit, in the queue, in the prefill,
in a pause, during the append of an answer, during the PD retry, and at the same time as the end of the reply. The code keeps all
properties. Two rules carry the result, and a mutant takes away the second half of each one:

- `Entry::add` stores the job and then reads the flag under the lock of the job list. The cancel sets the flag first and then reads the list. So a
  job that comes late sees the flag (`mutant-late-job-runs-on`).
- `ActiveRequests::cancel` removes the entry and sets the flag under one lock. `Registration::settle` removes the entry and then reads the
  flag. So one of the two wins (`mutant-settle-ignores-cancel`).

### Precondition: loop banks and a pool that pauses

`admit_paused` does not count loop banks. The check `precondition-loop-banks` shows an open that the engine refuses for
good. As of v0.57.0 this needs an engine with loop banks and pauses together, and each engine has one of them at most. Add a
bank check to `admit_paused` before an engine gets both.

## Results

All 116 checks gave the expected result (TLC, Quint 0.33.1, 2026-12-28): 56 checks of the code, 15 checks that must break,
44 mutants and 1 survivor. The checks visited 8,140,277 distinct states.
The number of states is the same in each run. A check that passes uses all CPU threads, so its depth can change by some steps.

| Check on the code | Distinct states | Depth | What it covers |
|---|---|---|---|
| `pool` | 31,814 | 70 | A group (n = 2) with a think cap, its answer and another tenant on two slots: a busy pool and one pause. |
| `pool-timeout` | 51,669 | 71 | The same jobs with one pause. The answer can come later than the output timeout. |
| `pool-cancel` | 8,959 | 63 | The same jobs. A client can leave at any phase. |
| `append` | 3,588 | 56 | Two continuations of one held job, with an admission limit that the fallback passes, and one pause. |
| `append-timeout` | 15,709 | 64 | The same jobs with one pause. The answer can come later than the output timeout. |
| `append-cancel` | 5,090 | 48 | The same jobs. A client can leave at any phase, and the thought can close early. |
| `kept` | 32,961 | 64 | Four jobs on three slots: a slot is kept for an answer while others decode. |
| `classes` | 22,453 | 84 | An engine without a pool: two slot classes, one loop bank, and an answer that does not fit the small slot. |
| `classes-no-hold` | 60,840 | 88 | The same jobs on an engine without holds: each answer takes a kept slot. |
| `groups` | 11,543 | 67 | A group forks while another slot is kept for an answer, with a larger free slot. |
| `pd` | 267,277 | 57 | A wrong warm estimate: close, remote helper, disk read, second open. |
| `pdslot` | 86,671 | 51 | The same retry when both requests want the only slot. |
| `prefix` | 334,238 | 67 | Four requests with one prompt, two tenants and two modes, with the prefix wait. |
| `resume` | 26,262 | 53 | Two long decodes with grammars and two pauses. |
| `resume-cancel` | 105,776 | 54 | The same jobs. A client can leave at any phase. |
| `three` | 81,493 | 60 | Three decodes with two pauses and one early stop. |
| `three-busy` | 172,630 | 64 | Three decodes with one refused resume, so a job waits for pages after a pause and an end in one pass. |
| `compile-clock` | 11,396 | 51 | F1: two grammar waits of one reply, with a long decode between them. |
| `full-queue` | 4,956 | 50 | F2: a paused reply meets a full compile queue. |
| `full-queue-answer` | 2,291 | 62 | F2: an answer meets a full compile queue two times. |
| `full-queue-choices` | 13,644 | 59 | F2: the second choice of a reply that has output meets a full compile queue two times, with one pause. |
| `kept-slot` | 315,218 | 70 | F3: an answer has a kept slot while its grammar compiles and the pool is blocked. |
| `kept-slot-timeout` | 315,218 | 70 | F3: the same jobs with a grammar limit of 0 s in place of 120 s, so the wait of the answer ends with an error. |
| `paused-leader` | 8,076 | 64 | F4: a leader with one sibling pauses in its prompt. |
| `early-resume` | 14,083 | 58 | F5: a lease ends in the pass that pauses another one. |
| `early-resume-cap` | 51,669 | 71 | F5: the same pass, and the paused job waits at its think cap until the output timeout. |
| `early-resume-append` | 9,332 | 61 | F5: two continuations and the output timeout. |
| `reserved-ids` | 10,176 | 51 | Requests reserve their IDs early, so a younger one can open first. The pool refuses one open and pauses one lease. |
| `reserved-ids-group` | 155,262 | 72 | The same for a group (n = 2), its answer and another tenant. |
| `api-cancel` | 696,697 | 70 | An API cancel of a group (n = 2) with its answer, at each step of the worker and of the handler. |
| `api-cancel-pool` | 369,286 | 58 | The same cancel for two choices of one reply and another request, when the pool pauses a lease. |
| `api-cancel-resume` | 137,946 | 55 | The same cancel for two decodes, when the pool refuses an open and pauses a lease. |
| `api-cancel-answer` | 388,500 | 64 | An API cancel of a held thought with two continuations. |
| `api-cancel-reserved` | 131,050 | 50 | An API cancel between the reserved ID and the submit, with one pause. |
| `api-cancel-leave` | 132,250 | 49 | An API cancel and a client that leaves, with one pause. |
| `api-cancel-pd` | 55,364 | 38 | An API cancel during the PD retry: close, remote helper, disk read, second open. |
| `slow-client` | 38,467 | 65 | A client keeps a full output queue until the output timeout: a lease, a held thought or a paused job. |
| `slow-client-answer` | 27,749 | 57 | The same with two continuations and a client that leaves. |
| `chunks` | 287,832 | 77 | Prefill chunks that end before the prompt: a pause, a client that leaves and a fork come between two chunks. |
| `chunks-resume` | 8,846 | 61 | The same for a resumed prompt that the pool pauses again. |
| `implicit` | 450,046 | 68 | Two requests with an implicit grammar and one without a grammar on two slots: slow compiles, the refusal of a full queue and one pause. The limit of a grammar wait is 1 s in place of 120 s. |
| `implicit-busy` | 437,398 | 70 | The same requests with a full pool and two pauses. |
| `implicit-cancel` | 467,073 | 63 | The same requests, and a client leaves. |
| `implicit-slow-mark` | 43,059 | 57 | The same requests with three slow compiles and no pause: after one slow grammar, the next job opens without its grammar at its first refusal. |
| `implicit-answer` | 19,575 | 65 | A group with a think cap and its answer. The server added their grammar, and the first job can lose it. |
| `implicit-answer-refused` | 23,228 | 64 | The same requests. The engine refuses the grammar at any open. |
| `implicit-pair` | 260,567 | 70 | Three requests with implicit grammars on three slots and two pauses: one paused job waits for its grammar, and the other one must not pass it. |
| `implicit-pair-full-queue` | 184,608 | 63 | The same requests. The resume after an end and a pause in one pass meets a full compile queue. The job loses its grammar and resumes in the next pass. |
| `dead-end` | 85,367 | 74 | F9: two requests with an implicit grammar and one without a grammar. Each grammar can reach a dead end at any token, with one pause and one refusal of a compiling grammar. |
| `dead-end-busy` | 275,476 | 80 | F9: the resume after a dead end meets a full pool, with one pause. |
| `dead-end-cancel` | 469,180 | 75 | F9: a client leaves before, during or after the dead end of its request. |
| `dead-end-slow-client` | 158,370 | 66 | F9: the output timeout ends a request that paused at its dead end. |
| `dead-end-pair` | 521,467 | 74 | F9: two dead ends and a pause of the pool can come in one pass. |
| `dead-end-answer` | 7,217 | 69 | F9: a group with a think cap and its answer. A dead end can come before the first token of the leader, in a sibling or in the answer. |
| `dead-end-answer-timeout` | 9,215 | 68 | F9: the same requests. The answer can come later than the output timeout. |
| `dead-end-explicit` | 6,016 | 44 | A dead end of a grammar that the client asked for ends the turn one time, with one pause and a client that leaves. |

| Check that must break | Broken property | Event order (steps) | What it shows |
|---|---|---|---|
| `defect-compile-clock` | `compileBudget` | 32 | F1. compile_waits keeps the time of the first refusal after an open succeeded. |
| `defect-full-queue` | `replyGoesOn` | 35 | F2. constraint_busy at a resume ends a reply that already gave tokens. |
| `defect-full-queue-answer` | `replyGoesOn` | 25 | F2. constraint_busy at the open of an answer ends the reply after its thought. |
| `defect-kept-slot` | `continuationGoesOn` | 34 | F3. An answer whose grammar compiles loses its kept slot and then waits behind kv_pool_blocked. |
| `defect-paused-leader` | `siblingsWait` | 16 | F4. A leader that paused before its first token counts as Passed. |
| `defect-early-resume` | `noThrash` | 26 | F5. publish reads the epoch for a pause before it releases the leases that ended in the same pass. |
| `defect-early-resume-cap` | `noThrash` | 38 | F5 with two slots: the paused job waits at its think cap, and its resume comes after the output timeout, while a new request runs. |
| `half-fix-full-queue` | `replyGoesOn` | 25 | A fix of F2 for the resume only leaves the answer. |
| `half-fix-full-queue-choices` | `replyGoesOn` | 13 | A fix of F2 for the resume and the answer leaves the sibling. This is the code of commit 980af4f. |
| `half-fix-kept-slot` | `backoffKept` | 25 | A fix of F3 without the backoff in admit_successor opens again and again without a pause. |
| `half-fix-paused-leader` | `forkAtPromptEnd` | 30 | A fix of F4 without fork_children in the resume forks from a lease that kept no fork output. |
| `defect-answer-limit` | `replyGoesOn` | 20 | F6. The fallback of a refused append or an unheld continuation needs room under the admission limit. |
| `precondition-loop-banks` | `openFits` | 29 | admit_paused has no loop bank check. An engine with loop banks must not pause leases. No engine of v0.57.0 has both. |
| `defect-unreserved-id-changes` | `shownIdStays` | 37 | A further choice that a full pool refuses opens again. Before commit 5a01147 it got the engine ID of the second open. |
| `defect-dead-end` | `implicitGoesOn` | 9 | F9. A dead end of an implicit grammar ends the turn with status 503. This is the code before commit 8fbe702. |

| Mutant | Broken property | The code mistake that it copies |
|---|---|---|
| `mutant-pause-keeps-slot` | `slotOwnership` | events.rs:521 publish_paused does not push the slot to free_contexts |
| `mutant-busy-drops-job` | `noLostJob` | command.rs:429 a kv_pool_busy refusal does not requeue the job |
| `mutant-timeout-loses-kept-slot` | `slotOwnership` | admit.rs compile_pending does not give back the slot when the grammar wait ends with an error |
| `mutant-kept-slot-twice` | `slotOwnership` | admit.rs keep_while_compiling does not take the slot out of free_contexts |
| `mutant-silent-timeout` | `oneEnd` | admit.rs:503 the grammar timeout forgets the job and sends no error |
| `mutant-resume-one-token-short` | `noLostToken` | admit.rs:377 admit_paused computes one token too few for the rest of the reply |
| `mutant-fallback-no-pending` | `reservationExact` | append.rs serve_held fallback does not add reserved_tokens to pending |
| `mutant-resume-forgets-tokens` | `noLostToken` | admit.rs:446 open_resumed does not set already_emitted |
| `mutant-double-refund` | `reservationExact` | admit.rs:539-547 open_waiting returns the reservation of a job that went back to the queue |
| `mutant-prefix-ignores-tenant` | `isolation` | prefix_admission.rs:58-66 common_rows does not compare the tenant and the mode |
| `mutant-fork-before-prompt-end` | `forkAtPromptEnd` | fork.rs:99-101 leader does not wait for a leader that is still in prefill |
| `mutant-duplicate-append` | `appendQueue` | append.rs:41-46 enqueue_append does not refuse a second continuation of one held job |
| `mutant-append-clears-stepped` | `steppedMark` | append.rs:133 the entry of a continuation does not take the stepped mark of its lease |
| `mutant-resume-passes-cap` | `stopsAtCap` | admit.rs:303-309 waits_at_cap is not checked, so a resume decodes past the think cap |
| `mutant-slot-ignores-kept` | `openFits` | admit.rs:39-45 slot_for_need does not wait for a smaller kept slot |
| `mutant-looped-turn-ignores-banks` | `openFits` | admit.rs:64-71 try_select_slot does not count the loop banks |
| `mutant-refusal-drops-ticket` | `ticketKept` | admit.rs:663-668 open does not keep the PdRetry::Staging payload when the grammar still compiles |
| `mutant-resume-ignores-backoff` | `backoffKept` | admit.rs:352 admit_paused does not read compile_waits |
| `mutant-ignores-paused-blocks` | `pausedFirst` | admit.rs:70 try_select_slot does not ask paused_blocks_slot |
| `mutant-no-epoch-gate` | `noThrash` | admit.rs:362 admit_paused does not compare completion_epoch with paused_epoch |
| `mutant-release-keeps-epoch` | `resumesInTime` | events.rs:697 release does not add 1 to completion_epoch |
| `mutant-hold-has-no-timeout` | `noStuckJob` | append.rs:93-95 serve_held does not lift a hold after output_timeout |
| `mutant-block-without-lease` | `noStuckJob` | admit.rs:243-245 the pool block also stops admission when no lease runs |
| `mutant-late-job-runs-on` | `cancelReachesAll` | active_requests.rs Entry::add does not read the flag after it stores the job |
| `mutant-settle-ignores-cancel` | `oneWinner` | active_requests.rs Registration::settle does not read the flag after it removes the entry |
| `mutant-open-skips-the-counter` | `idIsUnique` | admit.rs next_engine_id counts without Shared::claim_request_id |
| `mutant-second-open-changes-id` | `shownIdStays` | admit.rs open_with writes the engine ID in the turn |
| `mutant-pause-stores-engine-id` | `shownIdStays` | events.rs publish_paused stores the engine ID in place of shown_id |
| `mutant-answer-shows-engine-id` | `shownIdStays` | append.rs append writes the engine ID in the turn of the answer |
| `mutant-slow-paused-keeps-place` | `noLostJob` | dispatch.rs expire_output_timeouts keeps the expired job in paused |
| `mutant-slow-client-gets-no-end` | `oneEnd` | dispatch.rs check_output_room_parts cancels the job and sends no error |
| `mutant-fork-in-the-middle-of-a-prompt` | `forkAtPromptEnd` | fork.rs leader takes a leader that ran one prefill chunk |
| `mutant-implicit-loses-place` | `implicitKeepsPlace` | admit.rs evaluate_waiting_candidate skips each job in its backoff |
| `mutant-paused-implicit-loses-place` | `implicitKeepsPlace` | admit.rs paused_blocks_slot ignores each job in its backoff |
| `mutant-implicit-refusal-ends-turn` | `implicitGoesOn` | command.rs handle_command_rejection does not call drop_implicit_constraint |
| `mutant-implicit-waits-on` | `implicitWaitIsShort` | admit.rs compile_pending does not compare with IMPLICIT_WAIT_SECONDS |
| `mutant-dropped-grammar-times-out` | `implicitGoesOn` | admit.rs:502 compile_pending does not look at constraint_dropped |
| `mutant-paused-implicit-lets-others-pass` | `implicitKeepsPlace` | admit.rs admit_paused ignores each job in its backoff |
| `mutant-dead-end-waits-for-a-peer` | `resumesInTime` | events.rs:671 publish gives 1 to publish_paused, so the end of the lease itself does not count |
| `mutant-dead-end-keeps-epoch` | `resumesInTime` | events.rs:672 publish does not call lease_ended after a dead end |
| `mutant-dead-end-releases-the-job` | `oneEnd` | events.rs:668 publish releases each lease that ended, also the one that goes on |
| `mutant-dead-end-reads-the-leader` | `implicitGoesOn` | events.rs:659 publish asks has_implicit_constraint, which is false after a dead end of the leader |
| `mutant-dead-end-keeps-the-grammar` | `grammarStaysOff` | admit.rs:421 admit_paused sends the grammar again |
| `mutant-dead-end-loses-tokens` | `noLostToken` | events.rs:535 publish_paused keeps no generated tokens after a dead end |

The mutants and the `defect-*` checks together break each of the 29 properties.

## Bounds

Each check covers one row of jobs and the budgets in `fv.json`.

| Configuration | Jobs | Slots |
|---|---|---|
| `pool` | a leader with a think cap, one sibling (n = 2), its answer with a grammar, another tenant | 8, 8 |
| `choices` | a leader and one sibling (n = 2) with a grammar, one other request | 8, 8 |
| `append` | a leader, two continuations of it, one other request, a small admission limit | 8, 8 |
| `kept` | a leader, its answer, two other requests | 8, 8, 8 |
| `groups` | a leader and its answer in a kept slot, another request with one sibling (n = 2), a larger free slot | 8, 8, 16 |
| `classes` | a leader, its answer that needs the large slot, a long request, a short request, one loop bank, no pool | 8, 16 |
| `pd`, `pdslot` | a request with a wrong warm estimate, one other request | 8, 8 or 8 |
| `prefix` | four requests with the same prompt, two tenants, two modes | 8, 8 |
| `resume` | two long decodes with grammars | 8, 8 |
| `implicit` | a long and a short request with implicit grammars, one request without a grammar | 8, 8 |
| `implicitpair` | three decodes with implicit grammars | 8, 8, 8 |
| `softanswer` | a leader with a think cap, one sibling (n = 2) and its answer, all with implicit grammars | 8, 8 |
| `three` | three decodes | 8, 8, 8 |
| `banks` | three requests, two slot classes, one loop bank and a pool | 8, 16 |

In each check there are at most two pauses, one `kv_pool_busy` refusal, one client that leaves, one early stop, one disk
read and one clock step. There are at most two `constraint_pending` refusals (three in `implicit-slow-mark`) and two `constraint_busy` refusals. Prompts and answers
have 2 to 12 tokens. There are at most two IDs that a request reserves early, one API cancel, one output timeout and two prefill chunks
that end before the prompt. There are at most three dead ends, and two of them can come in one pass. A check has only some of these budgets, so that it stays small. `fv.json` names them.

These bounds leave out:

- an API cancel during the prefix wait. The `prefix` check with that cancel has too many states. The other `api-cancel*` checks cancel queued
  jobs that wait for a slot,
- two clients that leave, two API cancels, three or more choices, and a pass that pauses more than one lease,
- two continuations that each have a kept slot of another class. `#393` changed that exchange, and its Rust tests cover it,
- more than one PD request at the same time, and the lease protocol of the PD helper itself,
- speculation, images, loop passes inside a request, and the contents of the KV pages,
- the length of the output queue. In the model any lease or paused job can meet the output timeout,
- an engine ID that comes again after 2^64 requests,
- a reply that the server ends early, for example at a stop string (`end_early`). The handler then settles while the engine job still runs,
  and cancels the job after that. In the model the handler settles after the last job ended,
- an implicit grammar together with a grammar that the client asked for, or with a PD retry, in one configuration,
- a `kv_pool_busy:` error during decode. It ends the job with status 503. `../tool-loop-retry` has this case,
- when a real grammar reaches a dead end. In the model each lease with a grammar can reach one at each token,
- implicit grammars with two slot classes or loop banks. There a job that waits for its grammar can hold back a later request that needs a
  smaller slot,
- a sibling with a continuation. `constraint_dropped` in `job.rs` looks at each earlier job, and the model looks one step back,
- a fork that opens while an earlier job waits for its implicit grammar. `implicitKeepsPlace` looks at new requests and at paused jobs. For
  forks, `fork.rs:119-124` leaves a slot for each earlier job,
- the texts of the refusals that take an implicit grammar away. The model has `constraint_busy` for all of them, because
  `constraint::refused` sends each one to the same code. `a_refused_implicit_grammar_opens_without_it` tries seven texts,
- tool-call retries and the second request of a bounded thought (`resume_bounded`),
- the decode passes inside a prefill chunk, and one command that prefills several prompts (`prefill_batch`). In the model a prefill command
  moves one prompt,
- a client that meets the output timeout inside `schedule`. In the model the timeout comes at the start of a pass or after the admissions,
- the slot preference of `hot_slot_waiter_ready`. The replay runs the real slot records, but the model has none,
- a prefix wait that ends in the middle of a prompt. In the model it ends at the end of the prompt,
- the size of the chunks that `CRUCIBLE_PREFILL_ADAPT` sends, and the time of each command (`../sched-fairness` has both),
- a tenant change between a request and its fork or its answer. All choices and answers of a request have its tenant, so
  `isolation` has a real test only in the prefix wait. The engine makes its own check (see "Engine rules"),
- engine failures and restarts, final refusals of a request that is too large for the pool, and the stall bounds,
- the choice of the next command by time (`scheduler.rs`). The model tries each legal choice, except that a continuation
  goes first,
- a second refusal in one admission phase of a pass,
- the wait order of a PD retry together with a grammar. `pd.rs` sends no request with a grammar to the helper as of
  v0.57.0. The model allows this order, so the `pd` checks cover more than the code can do.

Handler steps (submit, append, the end of a thought) run only just before a phase that reads what they write. At another
time they give the same result. A second continuation of one held job is tried only while the first one waits in
`serve_held`.

## Engine rules

The model assumes these rules of the C++ engine. `engine_rules_probe.cpp` checks them, except the last one, on the real `BatchSession` and the
real KV pool, with a fake model and no GPU. All 6 groups hold on `5a01147`. The code of `BatchSession` is in
`engine/serve/batch_session*.h`.

| Rule | Source |
|---|---|
| Order of refusals: all slots in use, then the grammar, then the slot class. A refusal leaves no lease. | `batch_session.h` |
| An open takes the smallest free class that holds the prompt and `max_tokens - 1`. | `batch_session.h` |
| A fork works only from a donor with `fork_children`, at its first token, with no decode row, same tenant. Another open is an ordinary one. | `batch_session.h` |
| A lease stops at `pause_at`. A refused append keeps the hold. An append keeps the lease and its generation. | `batch_session.h` |
| A full pool pauses the newest lease and never the only one. The pause has no token. | `qwen4_kv_pool.h` |
| `kv_pool_busy` leaves the other leases as they are. | `batch_session.h` |
| A dead end gives one error in place of the token and ends only its lease. The leases that end come before a pause. | `batch_session_publish.h` |

`tests/constraint_guard_test.cpp` and `tests/constraint_session_test.cpp` check `constraint_pending` and
`constraint_busy` on the real compile queue. `DeadEnd` in `constraint_session_test.cpp` checks the dead end on the real `BatchSession`
without a KV pool. The order of a dead end and a pause in one step comes from the code (`batch_session_publish.h:14-32`).

## Survivor

`survivor-fork-fresh`: `fork_siblings` runs between the prefill and the first step of the leader. So the `count`,
`already_emitted` and `stepped` checks of `leader` in `fork.rs` are a second defence, and no reachable state needs them.
`siblings_fork_only_a_leader_at_the_end_of_its_prompt` in `state_order_tests.rs` covers them directly.

## Conformance test

`rust/crucible-server/src/sched/batch_pd_tests/fork_pd_model.rs` replays `traces.itf.jsonl.gz` on the real
`batch_submit`, `batch_submit_choices`, `batch_continue`, `enqueue_append`, `serve_held`, `cancelled`, `fork_siblings`,
`admit` and `schedule`. A fake engine gives the answers that the trace chose, with its own slot choice. After each step the
test compares the queues, the leases, the paused and kept records, the reservation, the compile and prefix waits, the PD
retry, the disk state, the implicit grammar of each lease, the dropped grammars, the mark of a slow compiler, the shown IDs, the list of active requests, the prompt rows, and the tokens and ends of each client. The replay
sets the start time of a full output queue itself, so the tests in `batch_tests.rs` cover the start of that clock.

The file has 415 traces in 13 configurations, with up to 100 steps: random runs, and runs to a rare state (a fork, an append,
a lift, a pause before the first token, a second continuation, an answer that passes the admission limit, a kept slot, an
answer that waits for its grammar in its kept slot, a full compile queue at a resume, an answer and a sibling, a pause and
an end in one pass, an API cancel of a group, of a queued job, before the submit and after the last end, an output timeout of a paused job, a pause and a fork
between two prefill chunks, a paused job and a resume that wait for an implicit grammar, an answer after a dropped grammar, a dead end of a
leader before its first token, of a sibling, of an answer and of a client grammar, two dead ends in the pass of a pause, and others). 47 traces have a dead end. The model and the real worker agree after each step of all 415 traces.

`code_mutants.py` makes 49 changes of the scheduler in a copy of the tree, one at a time. 16 of them take away a part of the
fixes of findings 1 to 8, 11 take away a rule of the implicit grammar, and 5 take away a rule of the dead end (finding 9). The replay
finds 43 changes. Direct tests find the other six:

- `f1-busy-pool-keeps-compile-wait`: no trace has a grammar wait that a full pool ends.
- `fork-ignores-stepped`: this is the survivor of the model.
- `f6-unheld-answer-hits-limit`: the over-limit witness can trigger on `serve_held` instead of `batch_continue`.
- `slow-mark-has-no-effect`: no trace refuses a second grammar while the mark of a slow compiler is set. The check
  `implicit-slow-mark` has these event orders.
- `append-error-shows-engine-id` and `step-error-shows-engine-ids`: the log lines are outside the model.

## Commands

`fv.mjs` is the script of the `formal-verification` skill. It installs Quint and Java on the first run.

```sh
node <skill>/scripts/fv.mjs check tests/formal/sched-fork-pd                            # all checks
node <skill>/scripts/fv.mjs check tests/formal/sched-fork-pd --only defect-kept-slot --trace
node <skill>/scripts/fv.mjs drift tests/formal/sched-fork-pd                            # did the covered code change after syncCommit?
FV_MJS=<skill>/scripts/fv.mjs node tests/formal/sched-fork-pd/make_traces.mjs           # write the traces again
(cd rust && cargo test --offline -p crucible-server --lib the_worker_follows_the_fork_pd_model)
python3 tests/formal/sched-fork-pd/code_mutants.py

# The engine rules.
make build/third_party/libcrucible_constraint.a
g++ -std=c++20 -O1 -UNDEBUG -DMODULAR_BUILD=1 -I engine tests/formal/sched-fork-pd/engine_rules_probe.cpp \
  engine/runtime/addon_pipeline.cc engine/cli/version_tu.cc build/third_party/libcrucible_constraint.a -lpthread \
  -o build/engine_rules_probe && build/engine_rules_probe
```

- The line numbers in the comments of the model and in the "mirrors" lines are the ones of `syncCommit`.
- A pass check that finds a violation then runs each property alone, to name the broken one. This takes some minutes: do not
  read a long run as a large state space.
- When you change the scheduler, run `drift`, compare the change with the model, set `syncCommit`, run all checks and make the
  traces again.
