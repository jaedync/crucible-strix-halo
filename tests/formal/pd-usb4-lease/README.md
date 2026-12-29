# Formal record: the PD ticket and the USB4 lane lease

Parent: [tests/formal/README.md](../README.md).

A Quint model of the prefill-decode (PD) ticket and of the lease of the USB4 lanes. TLC checks each order of events inside the
bounds. A replay runs the same event orders against the real C++ code.

- Base: commit `e4dc421` (synced from `f437a2a` after `#544`, `#575`, and `#584`). TLC checked the model on 2026-12-26 with Quint 0.33.1 on Linux 7.3.5. Conformance replay passed on 2026-12-28.
- Result: all 31 model checks give the result that the record expects.
- The model found three defects (F1 to F3) in commit `8cb5bf2`. Commit `5154027` closes F1, and closes F2 on the receiver. F3 is open.

| File | Content |
|---|---|
| `pdLease.qnt`, `fv.json` | The model, and the record of its checks, mutants and trace settings |
| `replay.py`, `conformance.cpp`, `wire_gate.h` | The replay of the traces against the real headers, with ASan and UBSan |
| `code_mutants.py` | Changes one guard at a time in a copy of the headers. The replay must find each change |
| `repro.cpp` | The events of F1 and F3 on the real code, with public calls only |
| `platform_probe.py` | The seven Linux rules that the model uses, checked on the live kernel |

### What changed between `980af4f` and `e9986de`

The covered files changed, and the model did not. Each change was compared with the model:

- `pd_wire.h`: `Transfer` now calls `NegotiateGeometry` (frames 5 and 6) and `MoveRange` (the lane threads). The order of the frames,
  the lease, the digest check and the commit is the same.
- `pd_native.h`: `numerics_exact` and `gdn_state_bf16` are part of the metadata that both hosts compare. A difference stops the
  transfer before the lease, as each other metadata difference does.
- `batch_session_open.h` and `batch_session_prefill.h`: the restore points, the forks and `BindScores` changed. The fence check,
  `ClaimPrompt` and the send are the same.
- `pd.rs` and `pd/mtp_bounds.rs`: the router and the producer check the MTP window of a prompt. The producer answers `REFUSED` before it opens
  the prompt, so no lane moves. That is the branch of a request that the producer cannot take.
- `POST /v1/requests/{id}/cancel` (#480) reaches a remote prefill through the `gone` check of the submitter. For this protocol it is a client
  that leaves (`leave`, then `dropLease`). The model has that step at each point of the exchange.

### What changed between `5a01147` and `f437a2a`

PR `#566` hardened the wire timeouts, listener gates, and control link. Every modeled rule stays unchanged:

- `pd_wire.h`: bounded connect, handshake, payload, and turn timeouts. `Accept` and `Authenticate` close non-peer connections. Lease, frame, digest, and commit rules stay unchanged.
- `pd.rs` and `pd/control_link.rs`: moved `connect_bound` and control authentication into `pd/control_link.rs`, and restricted rails to private or loopback IPv4. Added `TRANSFER_FAILED` status for cooldown while keeping the route open.

## The promise

A ticket moves one prompt snapshot from the prefill host to the decode host over four USB4 lanes.

- The decode host commits each reservation at most one time and gives it to at most one request.
- A cancelled reservation leaves no snapshot behind.
- The credit in the books is equal to the memory that is in use.
- Each side fences its lanes only when bytes can be left in them. The two sides agree on the fence when no transfer runs.

If the promise breaks, a request can get the state of another prompt, or memory can leak until the 10 minute expiry. Remote prefill
can also stop until an operator restarts both engines.

## The code in the model

| File | Part |
|---|---|
| `engine/serve/pd_usb4.h` | `LaneLease`, `HostStreams::Lease` and `Move` |
| `engine/serve/pd_wire.h` | `Transfer` (frames 8, 5, 6, 9 and 7), `Commit`, `AwaitCommit`, `BindStreams`, `Listener::Receive`, `Send` |
| `engine/serve/pd_native.h` | `Receiver`: `ReserveTicket`, `Cancel`, `Claim`, `Sweep`, `Prepare`, `Loop`; `Publish` and `InstallExport` |
| `engine/serve/batch_session_open.h` | The fence check of `Open`, and `ClaimPrompt` |
| `engine/serve/batch_session_prefill.h` | The send with its catch at the end of a prefill |
| `rust/crucible-server/src/sched/pd.rs`, `pd/control_link.rs`, `pd/mtp_bounds.rs` | The route fence, the permit, `Lease` (wait, claim, drop), the control handshake, the exchange and the status |

A lease is `Partial`, `Drained` or `Committed`. Only `Partial` fences the lanes when the lease ends. The receiver sets `Drained` after
the digest check and before the commit callback. A refused commit sends an authenticated refusal in frame 7, and the producer then
also ends as `Drained`.

## Properties

1. `lanePoisonOnlyWhenDirty`: a side fences its lanes only when it cannot know that they are empty. The receiver knows it
   after the digest check. The producer knows it only from frame 7.
2. `atMostOnceCommitAndClaim`: a reservation commits at most one time, and a ticket is claimed at most one time.
3. `creditConservation`: the credit is one unit for each open reservation and one for each live snapshot.
4. `noCancelledStaged`: a cancelled reservation is never in the ready map.
5. `fenceAgreementAtQuiescence`: when no transfer runs, the two fence flags are equal. The code breaks it under a fault (F3).
6. `dirtyLanesAreFenced`: bytes that stay in a lane have a fence on at least one side. For the code as it is, this stops at a restart
   of one host, because the restart clears the flag. With `FIX_SETTLE` it also holds after the restart.
7. `stagedBytesAreVerified`: a committed snapshot has only the bytes that the producer sent in that transfer.
8. `noPayloadOnFencedLanes`: no payload moves on lanes that a side fenced.
9. `creditWithinBudget`: the credit stays within the budget.
10. `noOrphanTicket`: when nothing runs, no reservation and no staged snapshot stays without an owner.
11. `cancelNeverFencesRoute`: with no fault, remote prefill stays on.

## Findings

| | Defect in `8cb5bf2` | State at `f437a2a` | Check that finds it | Test in `tests/pd_lease_test.cpp` |
|---|---|---|---|---|
| F1 (high) | A client that left during a transfer turned remote prefill off for all later requests | Closed | `d2-cancel-after-drain`, `d2-route-fence` | `TestCancelKeepsRemotePrefill`, `TestRefusedCommitKeepsLanes` |
| F2 (medium) | A lost frame 7 fenced the empty lanes of both hosts | Closed on the receiver. The producer still fences (F3) | `lost-ack` | `TestLostAckKeepsDecoder`, `TestLostFinalFrame` |
| F3 (low) | One side can fence alone | Open | `as-is`, `one-sided-fence` | `repro.cpp` shows it |

The checks of F1 and F2 set `FIX_DRAINED` and `FIX_REFUSAL` to `false`, so the model is the code of `8cb5bf2`. TLC then finds the
defect again.

### F1: a client that leaves stopped remote prefill

No fault was necessary:

1. The decode host reserves credit for the ticket. The producer opens the link, and `Prepare` moves the credit to the new snapshot.
2. The client leaves. The Rust lease sends a `Cancel`, and `Cancel` erases the reservation. The transfer does not see this.
3. All bytes move, and every digest passes. The lanes are empty.
4. The commit callback finds no reservation and throws "PD credit cancelled".
5. In `8cb5bf2` the end of the lease fenced the receiver. The link closed with no frame 7, so the producer also fenced.
6. The next reservation got "USB4 group fenced". The Rust side then turned remote prefill off until both engines restarted.

The fix: the lease is `Drained` at step 4 (`pd_wire.h:646`), and frame 7 carries a refusal (`pd_wire.h:652-661`). Both sides stay open,
and the client that left costs only its own request.

### F2: a lost frame 7 fenced lanes that are empty

One network fault, and no cancel: the commit callback stages the snapshot, and the control link is lost before frame 7 leaves.
In `8cb5bf2` both sides fenced. Now the receiver is `Drained` and keeps its lanes and its snapshot. The producer cannot know that
the lanes are empty, so it still fences.

### F3: one side can fence alone

The steps of the check `one-sided-fence`:

1. The producer waits for frame 6 and holds no lease. Its deadline passes, and it closes the link with no fence (`pd_wire.h:684-688`).
2. The receiver sends frame 6. The sends pass, because the reset of the closed link is still on its way (platform rule P1).
3. The receiver takes its lanes and writes its proofs (`pd_wire.h:788-789`). It sees the end of the link and fences.
4. The producer stays open for work. The receiver is fenced.

The opposite order also exists: frame 7 passes on the receiver and is lost, so only the producer fences (trace `wLostAckOneFence`).

The harm is small. `ReserveTicket` and `Open` check the fence of their own side, so no payload moves on fenced lanes (property 8 holds).
Each case costs a refused request, and the operator sees two hosts with a different state ([docs/PREFILL_DECODE.md](../../../docs/PREFILL_DECODE.md#recovery-after-a-lane-failure)).

A fix needs a signed question before new work, after a transfer with no final frame and after a start. The model calls it `FIX_SETTLE`,
and the check `fix-settle` shows that all properties then hold. A host that just started must answer that it has no record. The answer
"nothing is open" leaves old bytes in open lanes (`mutant-settle-trusts-new-host`).

### The conditions of the fix

Each condition has a mutant that shows the reason:

- Set `Drained` after the digest check and before the commit callback. After the callback, F1 stays open
  (`mutant-drained-after-callback`). After the last read, a damaged leaf has no fence (`refusal-before-digest-check`).
- With delta reuse, set the lease back to `Partial` before frame 10, because a second move follows (`pd_wire.h:820-822`). This part is
  outside the model. `TestDeltaMoveFences` covers it.
- Send the refusal. With only the three states, the producer fences alone (`mutant-no-refusal-frame`).
- Give the refusal its own status on the producer. The text "USB4 group fenced" would still turn the route off
  (`mutant-refusal-means-fenced`).
- The producer must read the refusal as "the lanes are empty" (`mutant-refusal-still-fences-producer`).
- A producer of an older version reads the refusal as "PD commit rejected" and fences. Hosts with different versions stay safe.

## Bounds, and what they leave out

| Item | Bound in the model | In the code |
|---|---|---|
| Tickets | 2 | many |
| Lanes | 2 (lane 1 stands for lanes 1 to 3) | 4 |
| Budget | 2 snapshots, and 1 in `budget-one`. Only `budget-one` drops the delta base to make room, and it has no fault | 2 (`pd_native.h:22-32`) |
| Transfers on the wire | 2 | no limit |
| Faults (lane error, deadline, damaged leaf, lost link) | 1 | no limit |
| Expiry sweeps, replays, reused ticket names | 1 of each. With a fault, the replay has its own check | no limit |
| Restarts of one host alone | 1, only in `one-host-restarts` and `fix-settle` | no limit |

The model leaves these out:

- Delta reuse (frame 10 and the second move) and the MTP leaves. The replay uses prompts of 64 rows, which have no reusable block.
- `SkipStage` and its one second of grace.
- Snapshots of different sizes, and the logits apart from their snapshot. Each ticket costs one unit. In the code, a logits buffer or a
  prefix cache can hold a part longer. Then a reservation waits longer, and the credit stays within the budget.
- The parts of the cleanup after a throw. The model does the fence, the close, the erase and the release in one step. A reservation that
  comes between them in the code sees more credit in use, and it waits.
- An `Open` that fails after its claim. `CanAdmitRequest` checks for room before the claim (`batch_session_open.h:86-91`).
- A base that is claimed near the end of its 10 minutes. In the model a claimed base always expires before the other entries.
- A `Claim` of an expired entry. The code keeps the name in `seen_` until the next sweep, so a new reservation with this name waits for
  up to 1 second (`pd_native.h:552-556`).
- The two short sections in `Prepare` that take the credit and read the base (`pd_native.h:320-328` and `361-364`) are one step.
  If the base leaves between them, the code does a full transfer, and that is the transfer in the model.
- A refusal that fails in the send. A refusal that is lost on the link is in the model. The result is the same:
  the receiver stays open and the producer fences alone (F3).
- Progress. The model shows that bad states are out of reach. It does not show that each transfer ends.
- The USB4 stream driver, which is out of this repository. Socket pairs stand in for the lanes.
- The time between the erase of the reservation and the release of the loop-local snapshot. It is a few instructions on one thread, and
  the credit stays counted in that time.

Expiry during a transfer is possible in the engine API. The Rust budgets add to 402 s, and a reservation lives 600 s, so the server does
not reach it today.

## Platform rules

`platform_probe.py` checks each rule on the running kernel. As of Linux 7.3.5, all seven hold.

| Rule | Used by |
|---|---|
| P1: a send on a link that the peer closed can pass, and only a later send fails | `rLease`, `rAck` |
| P2: the close of the peer gives `POLLRDHUP` and the end of the stream | `pSeesEnd`, `rSeesEnd` |
| P3: a connect passes before the accept, and the first bytes wait | `pSend`, `rAccept` |
| P4: frames from before the close stay readable | `pLease`, `pDone`, `rHash` |
| P5: a lane keeps the order, and old unread bytes come first | `rProofR`, `rData` |
| P6: a nonblocking lane gives `EAGAIN` when it is empty or full | `pSeesEnd`, `rSeesEnd` |
| P7: on a lost link a send passes and no error comes, so only a deadline ends the wait | `cutLink` |

The credit books use `std::weak_ptr`: an entry ends with the last owner of the snapshot. The replay compares the real credit after each step.

## Results

| Check | Result | States | Depth |
|---|---|---|---|
| `as-is` | `fenceAgreementAtQuiescence` fails | 3,676 | 13 |
| `no-fault` | 11 of 11 properties hold | 865,708 | 67 |
| `one-fault` | 10 of 10 properties hold | 2,646,904 | 67 |
| `faults-and-replay` | 10 of 10 properties hold | 200,131 | 60 |
| `one-host-restarts` | 10 of 10 properties hold | 336,708 | 59 |
| `budget-one` | 11 of 11 properties hold | 373,856 | 67 |
| `one-sided-fence` | `fenceAgreementAtQuiescence` fails | 955 | 13 |
| `cancel-only` | 11 of 11 properties hold | 6,358 | 57 |
| `d2-cancel-after-drain` | `lanePoisonOnlyWhenDirty` fails | 3,254 | 27 |
| `d2-route-fence` | `cancelNeverFencesRoute` fails | 3,613 | 29 |
| `lost-ack` | `lanePoisonOnlyWhenDirty` fails | 2,021 | 24 |
| `fix-settle` | 11 of 11 properties hold | 387,084 | 61 |

The pass checks with a fault leave out property 5 (F3). `no-fault`, `cancel-only`, `budget-one` and `fix-settle` check all 11.

| Mutant | The code mistake that it copies | Result |
|---|---|---|
| `mutant-drained-after-callback` | The fix sets the state to Drained after done() returns, so a refused commit still fences the lanes. | `lanePoisonOnlyWhenDirty` fails |
| `mutant-commit-keeps-reservation` | The commit callback puts the snapshot in staged_ and does not call ErasePromise (pd_native.h:409). A replay then commits the same reservation again. | `atMostOnceCommitAndClaim` fails |
| `mutant-claim-keeps-entry` | Claim copies the snapshot and does not erase the staged_ entry (pd_native.h:541-565), so a second open gets the same ticket. | `atMostOnceCommitAndClaim` fails |
| `mutant-charge-counted-twice` | The second section of Prepare allocates the snapshot and does not set the charge of the reservation to 0 (pd_native.h:320-328), so one ticket uses the credit twice. | `creditConservation` fails |
| `mutant-credit-not-tracked` | Prepare moves the charge to the new snapshot and does not add it to credits_, so a live snapshot has no credit. | `creditConservation` fails |
| `mutant-commit-without-check` | The commit callback puts the snapshot in staged_ without the check of the reservation (pd_native.h:409-412). This is also the wrong way to close F1. | `noCancelledStaged` fails |
| `mutant-commit-checks-name-only` | The commit callback looks only for the ticket name and not for the generation. A name that is reserved again takes the bytes of the cancelled reservation. | `noCancelledStaged` fails |
| `mutant-no-refusal-frame` | Only half of the fix: the lease gets the state Drained, and a refused commit sends nothing. The producer cannot tell a refusal from a loss and fences alone. | `fenceAgreementAtQuiescence` fails |
| `mutant-refusal-means-fenced` | The producer reads the refusal and reports the text "USB4 group fenced", so the Rust side still stops remote prefill (pd.rs:1369, 1114-1117). | `cancelNeverFencesRoute` fails |
| `mutant-receiver-never-fences` | The destructor of Lease releases the group and does not set poisoned (pd_usb4.h:91), so old lane proofs meet the next transfer with no fence. | `dirtyLanesAreFenced` fails |
| `mutant-no-digest-check` | Transfer commits without the digest check of the blocks (pd_wire.h:848-852). | `stagedBytesAreVerified` fails |
| `mutant-bind-ignores-fence` | BindStreams does not check poisoned (pd_wire.h:373), so a reservation from before the fence moves its payload on dirty lanes. | `noPayloadOnFencedLanes` fails |
| `mutant-reserve-counts-promises-only` | ReserveTicket adds only the open reservations and not the snapshots that are still alive (pd_native.h:251-258, 502). | `creditWithinBudget` fails |
| `mutant-lease-drop-is-silent` | Drop of the Rust Lease does not push a Cancel (pd.rs:525-535), so the reservation or the snapshot stays until its expiry. | `noOrphanTicket` fails |
| `mutant-refusal-still-fences-producer` | The producer reads the refusal and throws (pd_wire.h:669-672) with its lease still in the state Partial, so it fences lanes that the refusal calls empty. | `lanePoisonOnlyWhenDirty` fails |
| `mutant-settle-keeps-own-flag` | The added question tells the producer the result, and the receiver does not take the fence of the producer. | `fenceAgreementAtQuiescence` fails |
| `mutant-settle-trusts-new-host` | A host that just started answers the question with "nothing is open", and the other side opens its lanes with old bytes in them. | `dirtyLanesAreFenced` fails |
| `survivor-no-lane-proof` | BindStreams reads each lane proof and does not compare it (pd_wire.h:394-402). | 10 of 10 properties hold |
| `survivor-open-ignores-fence` | Open on the producer does not check the fence (batch_session_open.h:10-11). | 10 of 10 properties hold |

Each property has at least one mutant that breaks it. The two survivors:

- `survivor-no-lane-proof`: with no comparison of the lane proofs, the digest check still refuses wrong bytes. The proof stops a wrong
  pairing before the payload moves. That saving is outside the properties.
- `survivor-open-ignores-fence`: with no fence check in `Open`, `BindStreams` still refuses the transfer. The check in `Open` saves
  a full prefill that cannot be sent.

## The replay

`replay.py` turns each trace into plain steps. `conformance.cpp` drives the real `pd::Receiver`, `pd::Publish`, `wire::Send`,
`HostStreams` and `BatchSession` through them, over loopback TCP and socket pairs. `wire_gate.h` stops each engine thread before one step
of the model. It wraps the system calls, the clock and one allocation. After each step, the replay compares the reservations, the credit, the staged snapshots, and the delta base with the model.
It also compares both fences, both leases, and the remaining bytes in each lane.
A claim also compares all snapshot bytes.

The trace file has 138 traces: 120 random ones and 18 witnesses for rare states. Some of the witnesses:

- the claim (`wClaim`)
- a cancel before the lease (`wCancelBeforeLease`) and before the bytes move (`wCancelBeforeDrain`)
- a refused commit (`wRefusedCommit`), and a claim in the next transfer (`wRefusedThenClaim`)
- a lost refusal (`wLostRefusal`), and a reservation after a lost frame 7 (`wLostAckThenReserve`)
- the expiry during a transfer (`wSweepPromise`)
- a new reservation with an old name (`wPrepareGuard`, `wGenerationGuard`)

With `g++ -std=c++20 -O2 -fsanitize=address,undefined`, all 6,758 steps agree with the model, and the sanitizers report no error. The run
uses the CPU only.

Outside the replay: the Rust actions (the model gives their commands to the engine), a restart of one host, and delta reuse.

`code_mutants.py` makes 20 changes in a copy of the engine headers, one at a time. The replay finds each one:

| Changed code | File | First difference |
|---|---|---|
| `lease-never-fences` | `pd_usb4.h` | random-0 step 9 (rFault): the fence of the receiver is 0, the model has 1 |
| `lease-always-fences` | `pd_usb4.h` | random-1 step 29 (rAck): the fence of the receiver is 1, the model has 0 |
| `drained-still-fences` | `pd_usb4.h` | random-9 step 25 (rCommit): the fence of the receiver is 1, the model has 0 |
| `drained-after-callback` | `pd_wire.h` | random-9 step 25 (rCommit): the fence of the receiver is 1, the model has 0 |
| `no-refusal-frame` | `pd_wire.h` | random-11 step 54 (pDone): the producer reports "USB4 group fenced", the model gives 2 |
| `refusal-still-fences-producer` | `pd_wire.h` | random-11 step 54 (pDone): the producer reports "USB4 group fenced", the model gives 2 |
| `refusal-before-digest-check` | `pd_wire.h` | random-16 step 23 (rHash): the fence of the receiver is 0, the model has 1 |
| `bind-ignores-fence` | `pd_wire.h` | random-50 step 22 (rLease): a host does not reach its next step: receiver at 5, producer at 13 |
| `no-digest-check` | `pd_wire.h` | random-16 step 23 (rHash): a host does not reach its next step: receiver at 11, producer at 14 |
| `ack-before-commit` | `pd_wire.h` | random-1 step 28 (rCommit): the reservation is 2, the model has 0; the staged entry is 0, the model has 1; the seen entry is 0, the model has 1 |
| `commit-ignores-cancel` | `pd_native.h` | random-9 step 25 (rCommit): the used credit is 9447680, the model has 0; the staged entry is 1, the model has 0; the seen entry is 1, the model has 0; the delta base is an address, the model has 0 |
| `commit-ignores-generation` | `pd_native.h` | wGenerationGuard step 34 (rCommit): the reservation is 0, the model has 3; the staged entry is 1, the model has 0; the seen entry is 1, the model has 0; the delta base is an address, the model has 0 |
| `commit-keeps-reservation` | `pd_native.h` | random-1 step 28 (rCommit): the reservation is 2, the model has 0 |
| `error-erases-new-reservation` | `pd_native.h` | wGenerationGuard step 34 (rCommit): the used credit is 0, the model has 9447680; the reservation is 0, the model has 3 |
| `prepare-ignores-generation` | `pd_native.h` | wPrepareGuard step 43 (rCredit): a host does not reach its next step: receiver at 4, producer at 0 |
| `prepare-keeps-charge` | `pd_native.h` | random-0 step 7 (rCredit): the used credit is 18895360, the model has 9447680; the charge is 9447680, the model has 0 |
| `cancel-keeps-snapshot` | `pd_native.h` | random-24 step 58 (control): the used credit is 9447680, the model has 0; the staged entry is 1, the model has 0; the delta base is an address, the model has 0 |
| `claim-keeps-entry` | `pd_native.h` | random-1 step 31 (open): the staged entry is 1, the model has 0 |
| `reserve-ignores-fence` | `pd_native.h` | random-17 step 16 (control): ReserveTicket gave 1, the model gives 4 |
| `open-ignores-fence` | `batch_session_open.h` | random-13 step 23 (exchange): Open on the producer gave: a slot |

## How to run it

Run the conformance replay, reproducer, code mutants, and platform probe at the repository root:

```sh
python3 tests/formal/pd-usb4-lease/replay.py                    # conformance replay with ASan and UBSan
python3 tests/formal/pd-usb4-lease/replay.py --repro            # the events of F1 and F3 on the real code
python3 tests/formal/pd-usb4-lease/code_mutants.py              # product changes that the replay must find
python3 -I tests/formal/pd-usb4-lease/platform_probe.py
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) on `pdLease.qnt` using the variants in `fv.json`. See [tests/formal/README.md](../README.md#how-to-run-checks).
- `replay.py --repro` needs `unshare` and `tc`. It adds a 2 ms network delay in a private network namespace.
- When a covered file in `fv.json` changes, compare it with `pdLease.qnt`. Update `syncCommit` after review.
- After a model change, regenerate `traces/pdLease.itf.jsonl.gz` with `quint run --mbt`.
