# HTTP connection admission and disconnect

This folder holds two checked models of the HTTP listener of `crucible-server`. `httpListenerConn.qnt` follows connections from
`accept` to the release of their slot. `acceptLoop.qnt` is the accept loop at the limit of open files. A Rust test replays runs
of the first model on the real listener, the real `Handler` and loopback sockets.
Parent: [tests/formal/README.md](../README.md).

## Promise

The server has `MAX_CONNECTIONS` slots. With `--api-key-file`, a full server makes room: a new connection waits in a line and
shuts down one connection that has no key yet.

- A connection that passed the key check is never shut down to make room, and a complete request is never shut down by its read
  deadline.
- A slot that becomes free goes to the oldest waiter, not to a later connection.
- When a client closes its side, its job stops, also when unread bytes wait in front of the close.
- A connection that the server shut down gets no route, and its slot is free at once.
- When the process has no free file, the accept loop waits without a spin, writes a log line, and goes on later.

A broken promise cuts a client with a good key, gives a 503 to a waiter that made its own room, keeps a batch slot busy for a
client that left, or uses one processor for no work.

## Why this target and this tool

The accept thread, one thread for each connection, the deadline thread and the client all act between any two steps of each
other. The state is in five places: `Slots`, the waiter permits, `Unkeyed`, `Deadlines` and the socket. A unit test gives one
order. TLC gives all orders in the bounds.

## The model

A connection goes through these segments. The names are the values of `pc`. Each action in the two models names its lines in the code.

| Segment | Code (`rust/crucible-server/src`) | What happens |
| --- | --- | --- |
| `new` | `listener.rs`, `dispatch_accepted_with` | Takes a free slot that no waiter has a claim to, or joins the line, or gives a 503. |
| `evict` | `listener.rs`, `Slots::unless_owned` and `Unkeyed::for_room` | The waiter shuts down one connection without a key, unless a free slot is its own. Without the lock of the slots, `room` is a second step. |
| `line` | `listener.rs`, `Slots::wait` | Takes a slot when more slots are free than waiters are ahead, or gives up at its time limit. |
| `leave` | `listener.rs`, `WaiterPermit::drop` | Gives back the place of the waiter. |
| `begin` | `listener.rs`, `connection_with_permit` | Adds the entry in `Unkeyed` (and shuts down old ones of the same address) and the deadline. |
| `head` | `listener.rs`, `handle_with`; `conn.rs`, `read_head` | Reads the head and starts the deadline of the body. |
| `auth` | `handler.rs`, `authorize`; `listener.rs`, `Unkeyed::keyed` | Checks the key and removes the entry. |
| `body` | `handler.rs`, `read_body` and `refuse_cut`; `listener.rs`, `Deadlines::done` | Reads the body and removes the deadline. Ends without a route when the server shut down the connection. |
| `submit` | `handler/waiting.rs`, `gone_in_submit`; `sched/batch_backend.rs`, `check_submission` | Looks at the client, then starts the job. The queue looks again when it takes the job. |
| `wait` | `handler/waiting.rs`, `idle` and `check_client`; `conn.rs`, `client_gone` | Polls the client while the job runs. An event looks at the client again only when `POLL_SECONDS` passed. |
| `end`, `release` | `listener.rs`, `SlotPermit::drop` | Removes the entries, then gives back the slot. |

The deadline thread (`expire`), the time (`age`, `giveUp`) and the client (`send`, `more`, `hangUp`) act between any two of these steps.

These steps of the code are one action, because no other thread can see a difference:

- `dispatch_accepted_with` takes three locks (the slots, the places, the line). Only the accept thread takes a slot without a
  ticket or joins the line, so a release between them is the same as a release after them.
- A waiter looks for its slot and chooses a victim under the lock of the slots. A release, which needs this lock, is before or after
  both. The entry also gets old before or after both: `for_room` reads the clock one time.
- `connection_with_permit` adds the entry and then the deadline. Nothing reads both.
- `SlotPermit::drop` removes the deadline and then the entry. An eviction between them is the same as one before them.
- The handler looks at the socket, reads the body, removes the deadline and looks again. A deadline between these steps is the same
  as one before the first look: the second look sees it, and after it there is no deadline.
- The client sends nothing before `head`, because nothing reads a byte before that.

## Properties

| Property | Meaning | Changes that break it |
| --- | --- | --- |
| `slotsBalance` | Each slot is free or has one connection. | `slot-kept`, `slot-kept-without-thread` |
| `lineBalance` | Each place is free or has one waiter, and the line is in the order of arrival. | `place-kept`, `place-kept-without-thread`, `later-waiter-first` |
| `ownedSlotStays` | A free slot that belongs to a waiter stays its own until it takes it. | `defect-later-connection-first`, `any-waiter-takes` |
| `noVainRefusal` | A waiter gives up only without a slot of its own. | `time-before-slot` |
| `noVainEviction` | A waiter with a slot of its own shuts down no connection. | `evict-with-slot`, `split-check` |
| `noLostWake` | No waiter sleeps while a free slot is its own. | `wake-one`, `leave-without-wake` |
| `validNeverCut` | No shutdown comes after the key check or the complete request that it did not wait for. | `defect-claim-before-cut` |
| `cutRunsNoJob` | No job runs for a connection that the server shut down. | `defect-claim-before-cut-job` |
| `cutRunsNoRoute` | No route starts for a connection that the server shut down. | `defect-cut-runs-route` |
| `pollSeesClose` | The submit and each poll see a client that left, also behind unread bytes. | `defect-hidden-close`, `submit-unchecked` |
| `checkedHasNoEntry` | A connection with its key is no victim, and a complete request has no deadline. | `key-keeps-entry`, `read-keeps-deadline` |
| `closedIsClean` | A connection that ended has no entry, and its job does not run. | `end-keeps-entry`, `end-keeps-deadline`, `job-runs-on` |
| `noSpin`, `failureHasLine`, `oneLineEach` | In `acceptLoop.qnt`: a sleep between two failed calls, a log line for a failure, and one line in each interval. | `no-sleep`, `no-line`, `line-each-time` |
| `lostClientStops` (liveness) | After the client left, its job stops. | `defect-hidden-close` |
| `evictorGetsSlot` (liveness) | A waiter that shut down a connection gets a slot. | `defect-later-connection-first` |
| `backlogEmpties` (liveness) | After files are free again, the loop takes each connection. | `mutant-loop-ends` |

`slot-kept`, `any-waiter-takes` and the others without `defect-` are `mutant-*` checks in `fv.json` and `acceptLoop.fv.json`.

## Findings (fixed)

Each finding broke a promise in the code at `ff2554c` or before it. A `defect-*` or `mutant-*` check has the old behavior and expects the
violation. A regression test failed on the old code and passes now.

### Finding 1: a shutdown hits a connection that is in time

Checks: `defect-claim-before-cut`, `defect-claim-before-cut-job`. Tests:
`an_expired_deadline_removes_the_entry_and_cuts_the_socket_in_one_step`, `a_connection_without_an_entry_is_cut_or_has_its_key`,
`a_deadline_cuts_the_socket_under_the_lock_of_its_entry`, and the replay for the two evictions.

1. The deadline thread, or a waiter that made room, removed the entry of a connection under the lock. It shut down the socket later,
   without the lock.
2. Between these steps, the handler read the last bytes or checked the key. `done` and `keyed` found no entry and said nothing.
3. The request started its job. Then the shutdown came, and a client with a good key and a complete request lost its reply.

Fix: `Deadlines::expire`, `Unkeyed::add` and `Unkeyed::for_room` shut down the socket under the lock of the entry. After `done` or
`keyed`, the connection is safe, or it is already cut. The batch scheduler (`check_submission`) refuses a job for a connection that is
already cut.

### Finding 2: a later connection takes the slot of a waiter

Check: `defect-later-connection-first`. Test: `a_free_slot_goes_to_the_waiter_before_a_later_connection`.

1. The server is full. A waiter shuts down a connection without a key, and waits for its slot.
2. The victim releases the slot. The accept thread takes it for the next connection before the waiter wakes.
3. The waiter gets a 503 after its time limit, although it made the room. A flood of connections can do this again and again.

Fix: `Slots` has a line. The accept thread puts a waiter in the line, and a free slot belongs to the oldest waiter.

### Finding 3: a waiter shuts down a connection although it has a slot

Checks: `mutant-evict-with-slot`, `mutant-split-check`. Tests: `a_waiter_with_a_slot_shuts_down_no_connection`,
`no_slot_becomes_free_between_the_check_and_the_choice_of_a_victim`.

1. The accept thread finds no free slot and starts a waiter.
2. A slot becomes free before the waiter looks for a victim.
3. The waiter shuts down a connection that waits for nothing, and then takes the free slot.

Fix: the waiter looks for a victim only without a slot of its own, and holds the lock of the slots from the look to the choice
(`Slots::unless_owned`). With two separate locks, a slot can become free after the look. A connection can then pass the grace time, and
the waiter shuts it down although it has a slot. The order of the locks is the slots, then the entries. The waiter gives back both before
it waits.

### Finding 4: the accept loop spins without a free file

Checks: `mutant-no-sleep`, `mutant-no-line` and `mutant-line-each-time` in `acceptLoop.fv.json`. Test:
`the_accept_loop_waits_for_a_file_without_a_spin`.

1. The process reaches its limit of open files. `accept` fails with `EMFILE`, and the connection stays in the backlog.
2. `poll` returns at once for the same connection. The loop used one processor and wrote nothing.

Fix: after `EMFILE`, `ENFILE`, `ENOBUFS` or `ENOMEM`, the loop sleeps for 50 ms. It writes one log line in 10 seconds.

### Finding 5: unread bytes hide a client that left

Check: `defect-hidden-close`. Tests: `a_fin_is_visible_behind_pipelined_bytes`, and the replay.

`client_gone` looked for the end of the stream only in an empty receive buffer. A client that sent one more byte and then closed its side
kept its job alive. `ff2554c` fixed this: `client_gone` asks `poll` for `POLLRDHUP`.

### Finding 6: two close flags

Test: `the_wire_holds_the_only_close_flag`. `TcpConn` and `Wire` each had a `close_connection` field, and nothing read the one of
`TcpConn`. `Wire` now has the only one, so the two cannot disagree.

### Finding 7: a connection that the server shut down runs a route

Check: `defect-cut-runs-route`. Tests: `a_connection_that_the_server_cut_runs_no_route`, `a_half_closed_client_keeps_its_reply`, and the
replay.

1. A connection without a key sends its whole request. A waiter shuts it down to make room, or its read deadline passes.
2. The handler reads the bytes that came before the shutdown, and the key is good.
3. The queue refuses a job for this connection. A route without a job, such as a release of the KV pool, runs. Its client gets no
   reply, and the waiter gets the slot only after the route.

Fix: the handler looks for `POLLHUP` after the key check and after the read of the body (`refuse_cut`). `GET /health` needs no key, so it
has a look of its own. A client that closes only its own side gives no `POLLHUP`, so it keeps its reply.

## Bounds and results

Quint 0.33.1 and TLC. All 31 checks of the two records ran on 2027-01-01 and gave the expected result.

| Check | Scope | Distinct states | Depth |
| --- | --- | --- | --- |
| `code` | 3 connections, 1 slot, 2 places in the line | 10,096 | 23 |
| `code-two-slots` | 3 connections, 2 slots, 1 place | 866,482 | 27 |
| `code-four` | 4 connections, 1 slot, 2 places | 45,881 | 29 |
| `code-wide` | 4 connections, 2 slots, 2 places | 6,817,309 | 33 |
| `code-sleep` | `code`, and the sleep and wake-up of a waiter are steps | 17,481 | 23 |
| `code` of `acceptLoop` | 3 connections, 3 times without a file | 271 | 19 |

`temporal.py` checks the three liveness properties, and breaks each one with an old or a changed model:

| Check | Property | Result | Distinct states |
| --- | --- | --- | --- |
| `client-leaves` | `lostClientStops` | holds | 5,178 |
| `defect-hidden-close` | `lostClientStops` | counterexample | 2,224 |
| `waiter-evicts` | `evictorGetsSlot` | holds | 2,220 |
| `defect-later-connection-first` | `evictorGetsSlot` | counterexample | 1,958 |
| `files-come-back` | `backlogEmpties` | holds | 271 |
| `mutant-loop-ends` | `backlogEmpties` | counterexample | 184 |

Some numbers change between runs, because TLC stops at the first counterexample and its workers run at the same time. The results stay
the same.

The fairness rule covers the threads of the server. The client, the clock and the end of a job have none.

`evictorGetsSlot` has one place in the line and no time limit. With more places, an earlier waiter takes the slot of the victim, and the
evictor waits for the next one. It can then reach its limit of 2 seconds and get a 503. The line gives the order of arrival, not a slot
for each eviction. `witnessEvictorRefused` shows this case.

## Conformance

`replay.rs` is the test `listener::model_replay::the_listener_follows_the_connection_model`. It runs 313 traces of `code-wide`: 300 random
traces and 13 witnesses, with up to 90 steps each, and 6,154 steps in all that are not idle. Each connection is a loopback socket with its
own thread, and runs the real `dispatch_accepted_with`, `connection_waiting`, `connection_with_permit` and `Handler`. The thread stops at
the `step` calls in `listener.rs` (empty functions outside the tests) and at its calls into the key gate, the backend and the job. The
trace says when the thread goes on. At the stop before a choice of a victim, the lock of the slots must be held. At the stop before the
shutdown of a victim, the lock of the entries must be held. The clock of a connection thread stands still, and only the trace moves it.
After each step the test compares:

- the free slots, the line and the free places,
- the answer of `Slots::acquire`, when each free slot belongs to a waiter,
- the entries of `Unkeyed` and `Deadlines`,
- the state of each socket: open or shut down,
- the stop of each thread, and the phase of its job, and
- the status line that the client got.

At the end of a trace, each thread must end without a panic. Only a handler that the trace stops with a panic ends with this one.

The test fails if an action of the model is not in the traces. The 13 witnesses add the rare cases: an evictor that gets a slot and one
that does not, a line that moves, a later connection that stays behind a waiter with a slot, the address limit, a cut before the job
starts, a cut handler that still has its deadline, a close with and without unread bytes, a client that leaves before its job starts, a reply
to the last connection, a short body, and a request without a key. The unread bytes are in the buffer of the handler or in the socket.

The replay has its own backend, with a copy of the rule of `check_submission`. It covers the question of the handler to the client
(`gone_in_submit`) and the stop of the job (`do_post`, and `Registration::drop` or `Tracked::drop` for a handler with a panic).
The two looks of the real queue have the tests `cancelled_submission_never_enters_the_local_queue` and
`cancelled_submission_reports_a_disconnect_to_the_handler`.

`code_mutants.py` makes 44 changes in a private copy of the server. Each change fails the replay or another test:

| Change | What fails |
| --- | --- |
| `later-connection-first`, `any-waiter-takes`, `time-before-slot` | the replay: a slot goes to the wrong connection, or a waiter with a slot gives up |
| `later-waiter-first`, `ticket-kept`, `place-kept`, `slot-kept` | the replay: the line, the free places or the free slots |
| `key-keeps-entry`, `end-keeps-entry`, `young-victim`, `evict-with-slot` | the replay: the entries without a key |
| `split-check`, `victim-cut-later`, `address-limit-cuts-later` | the replay: a lock that the thread gave back too early |
| `read-keeps-deadline`, `end-keeps-deadline`, `expired-entry-stays`, `head-keeps-first-deadline` | the replay: the deadlines |
| `deadline-without-cut`, `victim-without-cut`, `address-limit-without-cut` | the replay: a socket that stays open |
| `hidden-close`, `hidden-close-in-socket`, `deaf-wait`, `deaf-submit`, `deaf-finish` | the replay: a handler or a job that goes on after the client left |
| `cut-after-key-check`, `deaf-cut` | the replay: a handler that goes on after the server shut down its connection |
| `cut-after-read`, `cut-before-health` | `a_connection_that_the_server_cut_runs_no_route` |
| `job-runs-on`, `panic-keeps-job` | the replay: a job that runs after its handler ended |
| `late-panic` | the replay: a thread that ends with a panic |
| `submit-unchecked`, `queue-unchecked` | the two tests of the real queue |
| `wake-one`, `leave-without-wake` | `each_release_serves_the_first_waiter`, `a_waiter_that_leaves_hands_its_slot_to_the_next` |
| `deadline-cuts-later` | `a_deadline_cuts_the_socket_under_the_lock_of_its_entry` |
| `accept-error-ignored`, `accept-knows-one-error`, `accept-without-line`, `accept-line-each-time`, `accept-silent-later` | `a_failed_accept_waits_and_writes_one_line_in_each_interval` |
| `accept-without-sleep` | `the_accept_loop_waits_for_a_file_without_a_spin` |

## What the suite leaves out

- **One request for each connection.** The model ends a connection after its reply. The `uma_cli_02` tests cover the deadline of a second
  request.
- **A server without a key file.** It has no line and no eviction: a full server gives a 503. The `uma_cli_01` tests cover this.
- **Routes without a job.** The model and the replay have the chat route. `handler/tests/cut_connection.rs` sends ten requests for routes
  without a job over a socket that the server cut.
- **The serial backend.** The model has the batch scheduler. With `--serial`, the submit step looks at the client too, which
  `sched/serial_tests.rs` tests. A job that the engine started runs to its end. Its handler stops at the next poll.
- **The accept loop.** `acceptLoop.qnt` has no replay. `rust/crucible-server/tests/accept_fd_limit.rs` runs the real loop at a real limit
  of open files (`EMFILE`). A unit test gives all four errors and a different one to the code that selects the wait and the log line, with
  a clock that the test moves.
- **The time.** An entry becomes old and a deadline passes at any step. The model has no seconds.
- **Two locks of one thread.** The replay runs one thread at a time. The unit tests run the lock of `Deadlines` and the wake-ups of
  `Slots` with threads that run at the same time.
- **TLS and proxies.** The server has plain TCP only.

## Platform rules

The model depends on these rules. The sources are Linux 6.12 and the Rust standard library.

| Rule | Source | Test |
| --- | --- | --- |
| A `shutdown` of both directions shows as `POLLHUP`. | `net/ipv4/tcp.c`, `tcp_poll` | the replay, and `an_expired_deadline_removes_the_entry_and_cuts_the_socket_in_one_step` |
| After this `shutdown`, the thread can read the bytes that came before it. | `net/ipv4/tcp.c`, `tcp_recvmsg_locked`: the receive queue comes before `RCV_SHUTDOWN` | the replay, with the traces of `witnessCutThenChecked` |
| `poll` shows `POLLRDHUP` after the peer closed its side, also in front of unread bytes. | `net/ipv4/tcp.c`, `tcp_poll` | `a_fin_is_visible_behind_pipelined_bytes`, and the replay |
| An `accept` that gets no file leaves the connection in the backlog. | `net/socket.c`, `__sys_accept4_file` and `do_accept`: the file number and the file come before `ops->accept` | `the_accept_loop_waits_for_a_file_without_a_spin`, for `EMFILE`. `ENFILE`, `ENOBUFS` and `ENOMEM` from the kernel are unchecked. |
| `notify_all` wakes each thread that waits. A thread can also wake without a call. | `std::sync::Condvar`, `notify_all` and `wait` | `each_release_serves_the_first_waiter`, for `notify_all`. A wake-up without a call is unchecked: the loop in `Slots::wait` looks again. |

## Run it

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --lib -- listener::
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test accept_fd_limit
python3 -I tests/formal/http-listener-conn/code_mutants.py
python3 -I tests/formal/http-listener-conn/temporal.py
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) on `httpListenerConn.qnt` with the variants and invariants in `fv.json`, and on
  `acceptLoop.qnt` with `acceptLoop.fv.json`. See [tests/formal/README.md](../README.md#how-to-run-checks).
- When a model changes, make `traces.itf.jsonl.gz` again: `quint run --mbt` with the check, the seed and the witnesses in `traces` of `fv.json`.
- Each record names the commit that its model follows (`syncCommit`) and the files that it describes (`covers`). When one of these files
  changes, compare it with the model, and then set the new commit.
