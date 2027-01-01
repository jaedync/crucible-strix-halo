# Batch session requests, resume origins, and disk-stage decisions

Parent: [Formal verification models](../README.md).

`BatchSession` runs every request of a batch worker: open, prefill, decode, hold, append, and close.
A request can start from six origins: no state, the tail of its slot, a point of its slot, a copy from another slot, a prefill-decode (PD) ticket, or the host and disk cache.
A wrong origin gives wrong tokens without an error, and a failed device update stops every request of the worker.

The suite holds two specifications at commit `3900fe5795c32fc29e9ec540120ecf32b6b136e8`:

- [batchSessionLifecycle.qnt](batchSessionLifecycle.qnt) models two slots, the `Request` fields, the three slot points, the host tail, and the host frontiers. It covers `SharedFrontierCopy`, `TwinCopy`, and `HeaderCopy`. Its check record is [fv.json](fv.json).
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
| `firstTokenIsOwn` | A first token from saved outputs is the first token of that prompt and tenant. | `mutant-outputs-of-another-tenant` |
| `promptEndOnce` | The prompt end runs once, after the first token and before the next device work. | `mutant-prompt-end-twice` |
| `holdAtPause` | A request holds exactly when it reaches its pause count. | `mutant-no-hold` |
| `frontierKept` | An open gives each frontier point that it drops to the host cache. | `mutant-drop-frontier` |
| `peerUntouched` | A command changes only the slots of its own requests. | `mutant-copy-moves-point` |
| `refusalChangesNothing` | A refused command and a disk-stage query leave the session as it is. | `mutant-refused-append-releases` |
| `leaseIsFree` | An open takes a free slot. | `mutant-busy-slot` |
| `launchHasRows` | A prefill command starts an engine launch with at least one row, or it refuses. | `before-sent-prompt-guard` |
| `settledBeforeWork` | Step, append, release and close see the queued prompt end settled. | `mutant-step-before-settle` |
| `oneCopyAttempt` | A request looks for a donor once, in its first prefill command. | `mutant-copy-again` |
| `appendKeepsRows` | An append goes on from the live rows and owns none of the earlier points. | `mutant-append-keeps-owner` |
| `floorCoversSlots` | The disk floor is at least what an open would resume from a slot. | `mutant-floor-without-tails`, `mutant-floor-without-points` |
| `poisonIsFinal` | After a device failure every command refuses until the host starts the worker again. | `mutant-poison-clears` |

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
| `fv.json` `at-sync` | 82,423 | 13 | All session properties hold for two opens, device failures, refusals, and disk-stage queries |
| `fv.json` `three-opens` | 115,666 | 15 | All session properties hold for three opens |
| `fv.json` `before-sent-prompt-guard` | 4,846 | 5 | Violates `launchHasRows` (the resolved finding below) |
| `stage.fv.json` `at-sync` | 1,444 | 6 | All disk-stage properties hold |

The other 21 session mutants and all 8 disk-stage mutants break their property.
The `walks` check allows four opens and gives the replay traces. TLC does not exhaust it.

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
- **Disk floor:** The floor counts the points of busy slots too. A disk state between the best free slot and a busy slot is then not read. The request stays correct and prefills more rows.
- **Fakes:** The engine keeps the token of each row. The cache hooks keep one host tail and one frontier for each tenant, and they take every frontier. In the engine a slot keeps a frontier only at a multiple of 128 rows, and the host cache can refuse one when memory is short. The disk below `BatchDiskTier` gives the replies of `StateDisk` and has no threads.
- **Prompt ends:** The replay compares the queue of prompt ends. A repeated end changes no slot point, so only the model counts the runs.
- **Other suites:** [slot-checkpoints](../slot-checkpoints/README.md) covers the device buffers and the choice of a victim. [conv-cache-disk-stage](../conv-cache-disk-stage/README.md) covers the host cache, the read room, and the real disk. [spec-decoder-mtp](../spec-decoder-mtp/README.md) covers drafts. [qsa-kv-slab](../qsa-kv-slab/README.md) and [sched-fork-pd](../sched-fork-pd/README.md) cover the paged pool and forks.
- **Excluded scope:** Images, grammars, penalties, joined launches, numeric results, and liveness.
- **Threads:** One thread calls `BatchSession`, so the replay runs under ASan and UBSan and needs no thread sanitizer.

## Conformance replay and code mutants

[replay.py](replay.py) builds two drivers against the unmodified headers with ASan and UBSan:

- [replay_driver.cpp](replay_driver.cpp) replays [traces.itf.jsonl.gz](traces.itf.jsonl.gz): 429 traces (400 random walks and 29 named witnesses) with 14,901 commands. After each command it compares the events with their token values, the sends of a PD sender, every modeled `Request` field, the resident tails, all points with their buffers, and the host state.
- [stage_driver.cpp](stage_driver.cpp) replays [stage.itf.jsonl.gz](stage.itf.jsonl.gz): 203 traces (200 random walks and 3 named witnesses) with 4,839 commands. After each command it compares the reply, the number of admit calls, and the disk.

All traces pass at commit `3900fe5` on Linux x86_64.
[code_mutants.py](code_mutants.py) changes private copies of the headers.
All 44 changes (32 in `BatchSession` and 12 in `BatchDiskTier`) fail the replay with a `MISMATCH` line and exit code 42.
Each model mutant names the code change that it mirrors.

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

To regenerate the trace archives, run `node "$FV" traces "$suite/fv.json"` and `node "$FV" traces "$suite/stage.fv.json"`.
Run `replay.py --part stage` or `code_mutants.py <name>` for one part.
