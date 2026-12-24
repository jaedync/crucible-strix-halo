# Batch scheduler: forks, appends, pauses and PD retry

This folder holds a checked model of the batch scheduler of `crucible-server`. The model is `schedForkPd.qnt` (Quint). TLC
checks each order of events inside the bounds of a check. A Rust test replays runs of the model on the real scheduler.

**State:** the model follows commit `ff653c2` plus the Finding 6 continuation-limit change in `admission.rs`,
`append.rs`, and `batch_backend.rs` that came with this record. The first version followed v0.57.0 (`8cb5bf2`) and found
six defects. All six findings are fixed.

## Promise

A client that sends a request gets each token once and exactly one end. This stays true when the request:

- forks from another choice of the same prompt (`n > 1`),
- takes the slot of a held thought (`enqueue_append`),
- is paused by a full KV pool and resumes later,
- waits for its grammar, or
- goes to the remote prefill helper and comes back (PD retry).

A broken promise shows itself as a reply that stops in the middle, a request that never ends, a slot that nobody can use, or
rows of one tenant in the answer of another.

## Why this target and this tool

One worker thread owns the scheduler state. HTTP handlers, client disconnects, the clock, the PD helper and the engine can
act between each two worker phases. A unit test gives one order. TLC gives all orders in the bounds, and it gives the
shortest event order for each broken property.

## Properties

| Property | Meaning |
|---|---|
| `slotOwnership` | Each slot is free, has one lease, or is kept for one continuation. The engine and the server agree on each lease. |
| `noLostJob` | A request that a client can wait for is in exactly one queue or lease. A request that ended is in none. |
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
| `resumesInTime` | A paused job that can resume does resume in the same pass. |
| `noStuckJob` | When the engine takes each open and each timer ran out, the next pass makes progress. |
| `compileBudget` | `COMPILE_TIMEOUT` comes only after a grammar wait of 120 s. |
| `siblingsWait` | Siblings wait for a leader that pauses before its first token. |
| `replyGoesOn` | A full compile queue or a full admission limit does not end a reply that already gave output. |
| `continuationGoesOn` | A continuation does not wait behind the pool block of other jobs while a slot for it is free. |

All checks on the code have the first 20 properties. One property has a smaller scope:

- `continuationGoesOn` is in `kept`, `kept-slot`, `kept-slot-timeout`, `classes`, `classes-no-hold` and `groups`. In the
  configurations `pool` and `append` a pause can take the held slot of the first job. Its answer then queues as an ordinary
  request and waits for the full pool. That is the rule of `publish_paused`, and it breaks this property.

`noStuckJob` is a safety property: it asks for progress in the next pass from each reachable state. The model has no
fairness rule and no temporal property.

## Findings

Each finding is a property that the code of v0.57.0 broke. The model has a `FIX_` constant for each one. The value 0 is the
code of v0.57.0, and the default is the code of now. A `defect-*` check sets the old value and expects the violation. The check
with the fix has the same jobs and budgets and passes. The tests are in `sched/batch_tests/state_order_tests.rs`.

| Finding | Severity | State | Checks that pass now | Direct test |
|---|---|---|---|---|
| 1: an old grammar wait ends a resumed request | medium | fixed in `#383` | `compile-clock` | `a_resume_waits_for_its_grammar_after_a_long_decode`, `a_pool_wait_ends_the_compile_wait` |
| 2: a full compile queue ends a reply with output | high | fixed in `#383` for a resume and an answer, and with this record for a sibling | `full-queue`, `full-queue-answer`, `full-queue-choices` | `a_started_reply_waits_for_a_full_compile_queue`, `a_sibling_of_a_started_choice_waits_for_a_full_compile_queue` |
| 3: a continuation loses its kept slot | medium | fixed in `#383` and `#393` | `kept-slot`, `kept-slot-timeout` | `a_compiling_continuation_keeps_its_slot` and the three tests after it |
| 4: siblings do not wait for a paused leader | low | fixed in `#383` | `paused-leader` | `siblings_wait_for_a_leader_that_pauses_in_its_prompt` |
| 5: a job resumes in the pass after its pause | low | fixed in `#393` | `early-resume`, `early-resume-cap`, `early-resume-append` | `an_end_in_the_pass_of_a_pause_does_not_resume_the_paused_job` |
| 6: the admission limit ends a reply after its thought | medium | fixed with this record | `append`, `append-timeout`, `append-cancel`, `early-resume-append` | `a_refused_append_continuation_passes_the_admission_limit`, `an_unheld_continuation_passes_the_admission_limit`, `a_continuation_releases_its_over_limit_reservation_on_every_exit` |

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

### Precondition: loop banks and a pool that pauses

`admit_paused` does not count loop banks. The check `precondition-loop-banks` shows an open that the engine refuses for
good. As of v0.57.0 this needs an engine with loop banks and pauses together, and each engine has one of them at most. Add a
bank check to `admit_paused` before an engine gets both.

## Results

All 64 checks gave the expected result (TLC, Quint 0.33.1, 2026-12-24): 27 checks of the code, 13 checks that must break,
23 mutants and 1 survivor. The checks visited 1,275,530 distinct states.

| Check on the code | Distinct states | Depth | What it covers |
|---|---|---|---|
| `pool` | 16,629 | 60 | A group (n = 2) with a think cap, its answer and another tenant on two slots: a busy pool and one pause. |
| `pool-timeout` | 32,918 | 63 | The same jobs with one pause. The answer can come later than the output timeout. |
| `pool-cancel` | 5,614 | 56 | The same jobs. A client can leave at any phase. |
| `append` | 2,872 | 49 | Two continuations of one held job, with an admission limit that the fallback passes, and one pause. |
| `append-timeout` | 12,678 | 56 | The same jobs with one pause. The answer can come later than the output timeout. |
| `append-cancel` | 4,098 | 43 | The same jobs. A client can leave at any phase, and the thought can close early. |
| `kept` | 25,396 | 57 | Four jobs on three slots: a slot is kept for an answer while others decode. |
| `classes` | 14,306 | 74 | An engine without a pool: two slot classes, one loop bank, and an answer that does not fit the small slot. |
| `classes-no-hold` | 36,512 | 77 | The same jobs on an engine without holds: each answer takes a kept slot. |
| `groups` | 8,464 | 59 | A group forks while another slot is kept for an answer, with a larger free slot. |
| `pd` | 174,672 | 50 | A wrong warm estimate: close, remote helper, disk read, second open. |
| `pdslot` | 47,021 | 45 | The same retry when both requests want the only slot. |
| `prefix` | 153,043 | 59 | Four requests with one prompt, two tenants and two modes, with the prefix wait. |
| `resume` | 18,151 | 46 | Two long decodes with grammars and two pauses. |
| `resume-cancel` | 70,959 | 47 | The same jobs. A client can leave at any phase. |
| `three` | 64,357 | 53 | Three decodes with two pauses and one early stop. |
| `three-busy` | 89,166 | 56 | Three decodes with one refused resume, so a job waits for pages after a pause and an end in one pass. |
| `compile-clock` | 9,771 | 44 | F1: two grammar waits of one reply, with a long decode between them. |
| `full-queue` | 4,181 | 44 | F2: a paused reply meets a full compile queue. |
| `full-queue-answer` | 1,483 | 55 | F2: an answer meets a full compile queue two times. |
| `full-queue-choices` | 8,478 | 52 | F2: the second choice of a reply that has output meets a full compile queue two times, with one pause. |
| `kept-slot` | 136,076 | 62 | F3: an answer has a kept slot while its grammar compiles and the pool is blocked. |
| `kept-slot-timeout` | 136,076 | 62 | F3: the same jobs with a grammar limit of 0 s in place of 120 s, so the wait of the answer ends with an error. |
| `paused-leader` | 5,241 | 57 | F4: a leader with one sibling pauses in its prompt. |
| `early-resume` | 11,984 | 51 | F5: a lease ends in the pass that pauses another one. |
| `early-resume-cap` | 32,918 | 63 | F5: the same pass, and the paused job waits at its think cap until the output timeout. |
| `early-resume-append` | 7,932 | 54 | F5: two continuations and the output timeout. |

| Check that must break | Broken property | Event order (steps) | What it shows |
|---|---|---|---|
| `defect-compile-clock` | `compileBudget` | 29 | F1. compile_waits keeps the time of the first refusal after an open succeeded. |
| `defect-full-queue` | `replyGoesOn` | 31 | F2. constraint_busy at a resume ends a reply that already gave tokens. |
| `defect-full-queue-answer` | `replyGoesOn` | 24 | F2. constraint_busy at the open of an answer ends the reply after its thought. |
| `defect-kept-slot` | `continuationGoesOn` | 31 | F3. An answer whose grammar compiles loses its kept slot and then waits behind kv_pool_blocked. |
| `defect-paused-leader` | `siblingsWait` | 16 | F4. A leader that paused before its first token counts as Passed. |
| `defect-early-resume` | `noThrash` | 24 | F5. publish reads the epoch for a pause before it releases the leases that ended in the same pass. |
| `defect-early-resume-cap` | `noThrash` | 34 | F5 with two slots: the paused job waits at its think cap, and its resume comes after the output timeout, while a new request runs. |
| `half-fix-full-queue` | `replyGoesOn` | 24 | A fix of F2 for the resume only leaves the answer. |
| `half-fix-full-queue-choices` | `replyGoesOn` | 13 | A fix of F2 for the resume and the answer leaves the sibling. This is the code of commit 980af4f. |
| `half-fix-kept-slot` | `backoffKept` | 23 | A fix of F3 without the backoff in admit_successor opens again and again without a pause. |
| `half-fix-paused-leader` | `forkAtPromptEnd` | 27 | A fix of F4 without fork_children in the resume forks from a lease that kept no fork output. |
| `defect-answer-limit` | `replyGoesOn` | 18 | F6. The fallback of a refused append or an unheld continuation needs room under the admission limit. |
| `precondition-loop-banks` | `openFits` | 27 | admit_paused has no loop bank check. An engine with loop banks must not pause leases. No engine of v0.57.0 has both. |

| Mutant | Broken property | The code mistake that it copies |
|---|---|---|
| `mutant-pause-keeps-slot` | `slotOwnership` | events.rs:505 publish_paused does not push the slot to free_contexts |
| `mutant-busy-drops-job` | `noLostJob` | command.rs:410 a kv_pool_busy refusal does not requeue the job |
| `mutant-timeout-loses-kept-slot` | `slotOwnership` | admit.rs compile_pending does not give back the slot when the grammar wait ends with an error |
| `mutant-kept-slot-twice` | `slotOwnership` | admit.rs keep_while_compiling does not take the slot out of free_contexts |
| `mutant-silent-timeout` | `oneEnd` | admit.rs:440 the grammar timeout forgets the job and sends no error |
| `mutant-resume-one-token-short` | `noLostToken` | admit.rs:342 admit_paused computes one token too few for the rest of the reply |
| `mutant-fallback-no-pending` | `reservationExact` | append.rs serve_held fallback does not add reserved_tokens to pending |
| `mutant-resume-forgets-tokens` | `noLostToken` | admit.rs:401 open_resumed does not set already_emitted |
| `mutant-double-refund` | `reservationExact` | admit.rs:472-480 open_waiting returns the reservation of a job that went back to the queue |
| `mutant-prefix-ignores-tenant` | `isolation` | prefix_admission.rs:55-63 common_rows does not compare the tenant and the mode |
| `mutant-fork-before-prompt-end` | `forkAtPromptEnd` | fork.rs:99-101 leader does not wait for a leader that is still in prefill |
| `mutant-duplicate-append` | `appendQueue` | append.rs:41-46 enqueue_append does not refuse a second continuation of one held job |
| `mutant-append-clears-stepped` | `steppedMark` | append.rs:146 the entry of a continuation does not take the stepped mark of its lease |
| `mutant-resume-passes-cap` | `stopsAtCap` | admit.rs:274-280 waits_at_cap is not checked, so a resume decodes past the think cap |
| `mutant-slot-ignores-kept` | `openFits` | admit.rs:34-40 slot_for_need does not wait for a smaller kept slot |
| `mutant-looped-turn-ignores-banks` | `openFits` | admit.rs:59-66 try_select_slot does not count the loop banks |
| `mutant-refusal-drops-ticket` | `ticketKept` | admit.rs:595-600 open does not keep the PdRetry::Staging payload when the grammar still compiles |
| `mutant-resume-ignores-backoff` | `backoffKept` | admit.rs:319 admit_paused does not read compile_waits |
| `mutant-ignores-paused-blocks` | `pausedFirst` | admit.rs:65 try_select_slot does not ask paused_blocks_slot |
| `mutant-no-epoch-gate` | `noThrash` | admit.rs:327 admit_paused does not compare completion_epoch with paused_epoch |
| `mutant-release-keeps-epoch` | `resumesInTime` | events.rs:642 release does not add 1 to completion_epoch |
| `mutant-hold-has-no-timeout` | `noStuckJob` | append.rs:104-110 serve_held does not lift a hold after output_timeout |
| `mutant-block-without-lease` | `noStuckJob` | admit.rs:215-217 the pool block also stops admission when no lease runs |

The mutants and the `defect-*` checks together break each of the 21 properties.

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
| `three` | three decodes | 8, 8, 8 |
| `banks` | three requests, two slot classes, one loop bank and a pool | 8, 16 |

In each check there are at most two pauses, one `kv_pool_busy` refusal, one client that leaves, one early stop, one disk
read and one clock step. There are at most two `constraint_pending` and two `constraint_busy` refusals. Prompts and answers
have 2 to 12 tokens. A check has only some of these budgets, so that it stays small. `fv.json` names them.

These bounds leave out:

- two clients that leave, three or more choices, and a pass that pauses more than one lease,
- two continuations that each have a kept slot of another class. `#393` changed that exchange, and its Rust tests cover it,
- more than one PD request at the same time, and the lease protocol of the PD helper itself,
- speculation, images, loop passes inside a request, and the contents of the KV pages,
- a client that reads too slowly: the full output queue and its timeout (`batch/dispatch.rs`),
- the slot preference of `hot_slot_waiter_ready`. The replay runs the real slot records, but the model has none,
- a prefill in more than one chunk, so a prefix wait ends at the end of the prompt,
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

The model assumes these rules of the C++ engine. `engine_rules_probe.cpp` checks them on the real `BatchSession` and the
real KV pool, with a fake model and no GPU. All 6 groups hold on `980af4f`. The code of `BatchSession` is in
`engine/serve/batch_session*.h`.

| Rule | Source |
|---|---|
| Order of refusals: all slots in use, then the grammar, then the slot class. A refusal leaves no lease. | `batch_session.h` |
| An open takes the smallest free class that holds the prompt and `max_tokens - 1`. | `batch_session.h` |
| A fork works only from a donor with `fork_children`, at its first token, with no decode row, same tenant. Another open is an ordinary one. | `batch_session.h` |
| A lease stops at `pause_at`. A refused append keeps the hold. An append keeps the lease and its generation. | `batch_session.h` |
| A full pool pauses the newest lease and never the only one. The pause has no token. | `qwen4_kv_pool.h` |
| `kv_pool_busy` leaves the other leases as they are. | `batch_session.h` |

`tests/constraint_guard_test.cpp` and `tests/constraint_session_test.cpp` check `constraint_pending` and
`constraint_busy` on the real compile queue.

## Survivor

`survivor-fork-fresh`: `fork_siblings` runs between the prefill and the first step of the leader. So the `count`,
`already_emitted` and `stepped` checks of `leader` in `fork.rs` are a second defence, and no reachable state needs them.
`siblings_fork_only_a_leader_at_the_end_of_its_prompt` in `state_order_tests.rs` covers them directly.

## Conformance test

`rust/crucible-server/src/sched/batch_pd_tests/fork_pd_model.rs` replays `traces.itf.jsonl.gz` on the real
`batch_submit`, `batch_submit_choices`, `batch_continue`, `enqueue_append`, `serve_held`, `cancelled`, `fork_siblings`,
`admit` and `schedule`. A fake engine gives the answers that the trace chose, with its own slot choice. After each step the
test compares the queues, the leases, the paused and kept records, the reservation, the compile and prefix waits, the PD
retry, the disk state, and the tokens and ends of each client.

The file has 227 traces in 10 configurations, with up to 100 steps: random runs, and runs to a rare state (a fork, an append,
a lift, a pause before the first token, a second continuation, an answer that passes the admission limit, a kept slot, an
answer that waits for its grammar in its kept slot, a full compile queue at a resume, an answer and a sibling, a pause and
an end in one pass, and others). The model and the real worker agree after each step of all 227 traces.

`code_mutants.py` makes 20 changes of the scheduler in a copy of the tree, one at a time. 13 of them take away a part of the
fixes of findings 1 to 6. The replay finds 17 changes. Direct tests find the other three:

- `f1-busy-pool-keeps-compile-wait`: no trace has a grammar wait that a full pool ends.
- `fork-ignores-stepped`: this is the survivor of the model.
- `f6-unheld-answer-hits-limit`: the over-limit witness can trigger on `serve_held` instead of `batch_continue`.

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

- The line numbers in the comments of the model and in the "mirrors" lines are the ones of v0.57.0 (`8cb5bf2`). Use the
  function names to find the code of now.
- A pass check that finds a violation then runs each property alone, to name the broken one. This takes some minutes: do not
  read a long run as a large state space.
- When you change the scheduler, run `drift`, compare the change with the model, set `syncCommit`, run all checks and make the
  traces again.
