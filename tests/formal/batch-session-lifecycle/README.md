# Batch session requests, resume origins, and disk-stage decisions

Parent: [Formal verification models](../README.md).

`BatchSession` runs every request of a batch worker: open, prefill, decode, hold, append, and close.
A request can start from six origins: no state, the tail of its slot, a point of its slot, a copy from another slot, a prefill-decode (PD) ticket, or the host and disk cache.
A wrong origin gives wrong tokens without an error, and a failed device update stops every request of the worker.

The suite holds two specifications at commit `3900fe5795c32fc29e9ec540120ecf32b6b136e8`:

- [batchSessionLifecycle.qnt](batchSessionLifecycle.qnt) models two slots, the `Request` fields, the three slot points, the host tail, and the host frontiers. It covers `SharedFrontierCopy`, `TwinCopy`, and `HeaderCopy`. Its check record is [fv.json](fv.json). A second record, [walks.fv.json](walks.fv.json), makes the replay traces.
- [stageDecision.qnt](stageDecision.qnt) models the polls of one waiting turn in `BatchDiskTier::StageWith`. The writer, the reader, and the disk trim run between two polls. Its check record is [stage.fv.json](stage.fv.json).

Each modeled rule cites its header lines at that commit.

## Properties and mutants

Each property holds in every reachable state and fails under at least one mutant.

| Session property | Required behavior | Breaking check |
| --- | --- | --- |
| `rowsMatch` | The engine rows of a request are its own prompt up to the cursor, whatever origin it resumed from. | `mutant-tail-of-another-prompt`, `mutant-point-of-another-prompt` |
| `pointsArePrefixes` | Each slot point is a prefix of the rows on its slot, and one length has one point. | `mutant-keep-longer-points` |
| `coldIsClean` | A state that is marked cold has the bits of a cold prefill, so a twin copy may take it. | `mutant-tail-run-is-cold`, `mutant-twin-takes-any-point` |
| `tailOfFreeSlot` | A resident tail belongs to a free slot and is exactly the state of that slot. | `mutant-open-keeps-tail` |
| `oneOrigin` | A request has at most one origin (slot tail, own point, frontier copy), and only the flags of that origin. | `mutant-refused-copy-keeps-flag` |
| `outputsCoverPrompt` | Saved outputs stand for a whole prompt, and a request without them has a prompt row to run. | `mutant-tail-covers-prompt` |
| `firstTokenIsOwn` | A first token from saved outputs is the first token of that prompt and tenant, also when the same command copied them from a twin. | `mutant-outputs-of-another-tenant`, `mutant-twin-of-another-tenant` |
| `promptEndOnce` | The prompt end runs once, after the first token and before the next device work or the end of the request. | `mutant-prompt-end-twice`, `mutant-one-token-without-prompt-end` |
| `holdAtPause` | A request holds exactly when it reaches its pause count. | `mutant-no-hold` |
| `frontierKept` | An open gives each frontier point that it drops to the host cache, also when a longer host tail wins over the tail of the slot, and when another slot holds the same point. | `mutant-drop-frontier`, `mutant-host-tail-drops-frontier`, `mutant-handover-skips-peer-copy` |
| `peerUntouched` | A command changes only the slots of its own requests. | `mutant-copy-moves-point` |
| `refusalChangesNothing` | A refused command changes nothing but the queued prompt ends, which each command settles first. A disk-stage query changes nothing. | `mutant-refused-append-releases` |
| `leaseIsFree` | An open takes a free slot. | `mutant-busy-slot` |
| `launchHasRows` | A prefill command starts an engine launch with at least one row, takes saved outputs, or refuses. | `before-sent-prompt-guard` |
| `settledBeforeWork` | Step, append, release and close see the queued prompt end settled. | `mutant-step-before-settle` |
| `oneCopyAttempt` | A request takes rows from another slot only in its first prefill command. | `mutant-copy-again` |
| `appendKeepsRows` | An append goes on from the live rows and owns none of the earlier points. | `mutant-append-keeps-owner` |
| `floorCoversSlots` | The disk floor is at least what an open would resume from a slot, also for a PD ticket whose state is missing. | `mutant-floor-without-tails`, `mutant-floor-without-points`, `mutant-lost-ticket-stays-off-disk` |
| `stageOnlyForLocal` | The disk is asked exactly for the prompts that start from local states. A PD ticket that has its state reads nothing. | `mutant-ticket-reads-disk` |
| `poisonIsFinal` | A device failure marks the session, and every command refuses and keeps the mark until the host starts the worker again. | `mutant-poison-not-set`, `mutant-poison-ignored`, `mutant-poison-clears` |

| Disk-stage property | Required behavior | Breaking check |
| --- | --- | --- |
| `offTouchesNothing` | A server without a state directory and a YaRN tenant read nothing. | `mutant-rope-tenant-reads` |
| `readBeatsFloor` | A read starts only for a state that is longer than the floor. | `mutant-read-below-floor` |
| `oneReadPerTurn` | A turn holds at most one staged read. | `mutant-second-read` |
| `longerWriteFirst` | A longer state that waits for the writer holds the read of a shorter one. | `mutant-short-read-first` |
| `waitEnds` | A reply that tells the turn to wait names a read, a recent write or memory that is about to be free. | `mutant-stuck-writer` |
| `admitOnlyForARead` | The host cache makes room once, and only for a read that is due. | `mutant-admit-first` |
| `noStateIsTrue` | The word nostate means that no slot, no host entry and no file fits. | `mutant-silent-floor` |
| `takeIsReady` | The open takes a finished read only when it beats the host cache. | `mutant-take-below-host` |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `fv.json` `at-sync` | 83,116 | 13 | All session properties hold for two opens, device failures, refusals, and disk-stage queries |
| `fv.json` `four-opens` | 462,804 | 18 | All session properties hold for four opens in every order of the accepted commands |
| `fv.json` `before-sent-prompt-guard` | 5,553 | 5 | Violates `launchHasRows` (the resolved finding below) |
| `stage.fv.json` `at-sync` | 1,444 | 6 | All disk-stage properties hold |

The 29 session mutants and the 8 disk-stage mutants break their property.
In `at-sync`, disk-stage queries start after the first open, and device failures and refused commands after the second.
`four-opens` leaves these three out, so its bound is the order of the accepted commands.
`walks.fv.json` is the source of the replay traces, with four opens and all commands. It samples that space, and the two checks above exhaust theirs.

## Resolved finding: a second prefill of a sent prompt

A PD sender prefills a prompt, sends its state, and publishes no token.
The check for a waiting request read only the last token, so a sent prompt still looked like a waiting one.

1. Open two requests on a PD sender.
2. Prefill the first one. Its state goes to the receiver.
3. Send a second prefill command for the same request.

- **Harm:** The launch had no row. The engine failed inside `DeviceUpdate`, which poisons the session, so the second request ended too.
- **Fix:** `BatchSession::Prefill` refuses a request that has no row left and no saved outputs, before any device work. An open that prefills at once ends at the send.
- **Guards:** `before-sent-prompt-guard`, the code mutant `sent-prompt-again`, and `PdSentPromptTest` in [batch_session_test.cpp](../../batch_session_test.cpp).

## Bounds and assumptions

- **Prompts:** Seven prompts of 54 rows and two of 78 rows share 36, 46, 55, or 56 rows with another prompt, or all of them. They reach each point kind: `Start`, `Grid`, `End`, `Frontier`, and `Pre`. The launch size is 32 rows and the core size is 16 rows.
- **Six server modes:** twin prompts, a shared header, several turns, tenants with cache bypass, a PD receiver, and a PD sender. Each trace has one mode.
- **Host tail:** The host cache of the model holds one tail. An open takes it in place of the slot's own tail when it is longer, as `HostTailFirst` decides. The model has no pending recurrent rows, so two tails of one length are the same state.
- **Disk floor:** The floor counts the points of busy slots too. A disk state between the best free slot and a busy slot is then not read. The request stays correct and prefills more rows.
- **Fakes:** The engine keeps the token of each row. The cache hooks keep one host tail and one frontier for each tenant, and they take every frontier. In the engine a slot keeps a frontier only at a multiple of 128 rows, and the host cache can refuse one when memory is short. The disk below `BatchDiskTier` gives the replies of `StateDisk` and has no threads.
- **Prompt ends:** A repeated end changes no slot point, so only the model counts the runs of each request, up to the command in which the request leaves.
- **Other suites:** [slot-checkpoints](../slot-checkpoints/README.md) covers the device buffers and the choice of a victim. [conv-cache-disk-stage](../conv-cache-disk-stage/README.md) covers the host cache, the read room, and the real disk. [spec-decoder-mtp](../spec-decoder-mtp/README.md) covers drafts. [qsa-kv-slab](../qsa-kv-slab/README.md) and [sched-fork-pd](../sched-fork-pd/README.md) cover the paged pool and forks.
- **Excluded scope:** Images, grammars, penalties, joined launches, numeric results, and liveness.
- **Threads:** One thread calls `BatchSession`, so the replay runs under ASan and UBSan and needs no thread sanitizer.

## Conformance replay and code mutants

[replay.py](replay.py) builds two drivers against the unmodified headers with ASan and UBSan:

- [replay_driver.cpp](replay_driver.cpp) replays [traces.itf.jsonl.gz](traces.itf.jsonl.gz): 434 traces (400 random walks and 34 named witnesses) with 14,902 commands. After each command it compares the events in their order (request, generation, token value, origin, hold and end), the sends of a PD sender, every modeled `Request` field, the queue of prompt ends, the resident tails, all points with their buffers, the calls of the stage hook, the frontiers given to the host, and the host state.
- [stage_driver.cpp](stage_driver.cpp) replays [stage.itf.jsonl.gz](stage.itf.jsonl.gz): 203 traces (200 random walks and 3 named witnesses) with 4,839 commands. After each command it compares the reply, the number of admit calls, and the disk.

All traces pass at commit `3900fe5` on Linux x86_64.
[code_mutants.py](code_mutants.py) changes private copies of the headers.
All 62 changes (50 in `BatchSession` and 12 in `BatchDiskTier`) fail the replay with a `MISMATCH` line and exit code 42.
Each model mutant names the code change that it mirrors. Eight more changes put a wrong event into a reply: an unknown request, a hold before its token, a missing hold, two wrong generations, a wrong order of two requests, a wrong number of cached rows, and a missing slot context.

## Reproduce

Set `FV` to the path of `fv.mjs`.
Run these commands from the repository root on Linux x86_64.

```sh
suite=tests/formal/batch-session-lifecycle
node "$FV" setup
node "$FV" check "$suite/fv.json"
node "$FV" check "$suite/stage.fv.json"
node "$FV" drift "$suite/fv.json"
python3 "$suite/replay.py"
python3 "$suite/code_mutants.py" --jobs 2
```

To regenerate the trace archives, run `node "$FV" traces "$suite/walks.fv.json"` and `node "$FV" traces "$suite/stage.fv.json"`.
Run `replay.py --part stage` or `code_mutants.py <name>` for one part.
