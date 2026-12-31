# Formal record: grouped ledger charges, kept folder counts and the parallel KV reload

Parent: [tests/formal/README.md](../README.md).

Four Quint models of host code with threads or shared files. TLC checks each order of events inside the bounds.
A replay runs the same event orders against the real C++ headers.

| Model | Code | Content |
| --- | --- | --- |
| `charges.qnt` | `charge_group.h`, `state_disk.h` | Writer threads that share one update of the daily write ledger, failed updates, midnight and a stop |
| `sibling_counts.qnt` | `state_siblings.h` | The scan that keeps the count of an unused identity folder, and the trim that uses it |
| `kv_reload.qnt` | `kv_read_ahead.h`, `PageReload` in `kv_spill_io.h` | Threads that read KV pages ahead of the caller, while the spill thread writes and evicts |
| `cold_pages.qnt` | `kv_page_pool_segments.h`, `kv_page_pool.h` | The cold and expired page counts of each segment, and the scan that stops early because of them |

Each model has a record (`<model>.fv.json`) with its checks and its trace settings, and a replay program (`<model>_replay.cpp`).

## The promises

- [docs/CONVERSATION_CACHE.md](../../../docs/CONVERSATION_CACHE.md): both `write-ledger` files keep the count across restarts. Above the
  daily limit, the engine refuses each state write. `--state-disk-gib` limits all files in the state folder.
- `kv_spill_io.h`, `PageReload`: the disk index changes only when the caller takes a page. The index, its LRU order and the
  counters are then those of one `TryReloadPage` for each page.
- `kv_page_pool_segments.h`, `ColdPageScan`: the scan leaves a segment after its last cold page, and still gives each cold page.

## The properties

| Model | Property | Meaning |
| --- | --- | --- |
| charges | `everyByteCounts`, `noByteTwice` | Each byte of today is in the file or waits in memory, once. The bytes of another engine stay |
| | `dayCountCoversWrites`, `dayCountNotAhead` | The count for the daily limit covers the writes of the day, and not more |
| | `okMeansFiled` | `Run` returns a good result only after an update that holds the bytes of the caller |
| | `oneUpdate`, `noLostWakeup` | One update runs at a time. A thread sleeps only while its condition is false |
| | `stopKeepsCount` | After a stop with a ledger that works, the file has each byte |
| | `everyChargeReturns` (temporal) | Each call of `Run` ends |
| sibling_counts | `keptCountIsExact` | A kept count is right for as long as the directory has the time that is with it |
| | `undisturbedCountIsExact`, `capAfterTrim` | An undisturbed trim ends with the right count, and in the cap |
| | `removalNeedsWalk`, `heldFilesStay` | A removal needs a full walk. Files of a live engine stay |
| kv_reload | `answersAreRight` | The caller gets the bytes of its page. It gets a miss only when `TryReloadPage` misses |
| | `booksAreSerial` | The LRU order and the counter are those of a serial reload |
| | `callerSlotStays`, `oneReaderPerSlot`, `windowHolds`, `noReadBehindCaller` | A thread never writes into the buffer that the caller uses, and never leaves the window |
| | `noLostWakeup`, `reloadEnds` (temporal) | The caller always gets its answer, and the destructor always ends |
| cold_pages | `segmentCountsAreExact`, `totalIsExact` | The counts are the pages |
| | `scanGivesEachPage` | The short scan gives the same pages as a read of the whole pool |
| | `onlyColdExpires`, `ageStartsAtZero` | Only a cold page has an age or a mark. A new cold period starts at age 0 |

## The five defects and their fixes

The code of commit `6fc8a9e` had five defects. The checks of a defect set the flag of its fix to `false`, and TLC finds the defect
again. `code_mutants.py` also puts each old line back (the names that start with `before-`), and the replay finds it.
The tests are in `tests/state_blocks_test.cpp` (F1, F2, F4) and `tests/state_siblings_test.cpp` (F3, F5).

| | Defect in `6fc8a9e` | Fix | Check | Test |
| --- | --- | --- | --- | --- |
| F1 (medium) | A failed update of `write-ledger` lost the bytes of its caller. The next start did not count them, and the count of the day could fall below the writes | The bytes wait in memory (`day_owed_`). The next update or the stop adds them, as the paged ledger does | `faithful`, `faithful-day-count` | `LedgerKeepsFailedBytes`, `LedgerWithSlowSyncs` |
| F2 (medium) | A stop during a write lost the bytes of that write, with no I/O error: `LedgerUpdate` returned before its first try | A store that stops still tries the ledger once. After the threads ended, it adds the bytes that wait, and waits for the lock as a running store does | `faithful-stop` | `StopFinishesState`, `StopWaitsForLedger` |
| F3 (low) | The settle test of a kept count read the clock after the walk. When a walk took more than 2 s, a count could stay although the folder changed in the same clock step | The scan reads the clock before the `fstat` of the directory | `faithful`, `faithful-count`, `faithful-cap` | `SlowWalkKeepsNoCount` |
| F4 (low) | An update read the day before it had the ledger lock. When midnight and the charge of another engine came first, it wrote the old day over the new one | The update reads the day again when it holds the lock | `faithful-midnight` | `LedgerKeepsNewDay` |
| F5 (low) | When the `fstatat` of a file failed for a moment, the scan kept the count without that file until the folder changed | Such a count does not stay, and the next scan walks again | `faithful-unread` | `UnreadFileKeepsNoCount` |

The trace replay found F4: the first model read the day in one step with the file, and the code did not. A review of the fixes found
F5 and the wait at the stop. The sibling model got F5, and each has a test.

A later review found F6 (medium) in the fix of F1. An update took the waiting bytes before midnight, and a charge failed and got its
count after midnight. When the update ended, it also dropped the bytes of that charge. An update now leaves the waiting bytes of a later
day alone. The check `faithful-late-failure`, the code mutant `late-failure-lost` and `tests/state_ledger_midnight_test.cpp` cover it.

F3 needs two directory changes with one time stamp. Linux 6.13 and later give fine time stamps on the common file systems after a
`stat`, so F3 needs an older kernel or a file system with coarse time stamps.

The reload and the cold page scan have no defect inside the bounds. In `RelocateColdPage`, the move of `pages_expired` has no effect
today: a shrink evicts each expired page of the last segment before it moves the other pages.

## Bounds, and what they leave out

| Model | Bounds of the check `code` | Distinct states |
| --- | --- | --- |
| charges | 3 threads, 4 charges, 2 failed updates, 1 charge of another engine, 1 midnight, 1 stop | 5,120,687 |
| sibling_counts | 1 other folder with 0 to 2 files, a cap of 2 files, 5 clock ticks | 400,846 |
| kv_reload | 4 pages, 3 slots, 2 threads, 2 writes of the spill thread, 1 damaged file, a cap of 4 files | 3,336,257 |
| cold_pages | 2 conversations, 3 segments of 2 pages, 1 spill, 2 clock ticks. `three-conversations` has 3 on 2 segments | 31,840 (`code`), 199,072 (`three-conversations`) |

- **Ledger file:** one step reads, adds and renames, because `flock` covers them. The [state-spill](../state-spill/README.md) suite has the single
  steps of such an update. A process kill is outside: bytes that wait in memory are then lost.
- **Other engines and a failed update:** another engine cannot see bytes that wait in the memory of this engine. After a failed update,
  the engines together can go above the daily limit by these bytes until the next update. The paged ledger has the same bound.
- **Midnight and a failed update:** bytes that wait can move to the new day when midnight comes during their update. The count is then too
  high, never too low.
- **Folder removal:** one step. `siblings.qnt` of the state-spill suite has its locks and its single steps.
- **Clock:** the clock never goes back. A file system time stamp is not newer than the clock.
- **Reload:** a read of a file is one step, because SHA-256 covers the bytes. A thread that cannot start is outside
  (`tests/kv_read_ahead_test.cpp` has it).
- **Cold pages:** each conversation has one page, so the prefix tree has no depth. The [hy41-paged-kv](../hy41-paged-kv/README.md) suite has
  the tree and the eviction of usable pages. The pool has one thread.

## The replay

| Traces | Count | Steps |
| --- | --- | --- |
| `charges.itf.jsonl.gz` | 132 (12 witnesses) | 2,710 |
| `sibling_counts.itf.jsonl.gz` | 187 (7 witnesses) | 11,015 |
| `kv_reload.itf.jsonl.gz` | 131 (11 witnesses) | 2,029 |
| `cold_pages.itf.jsonl.gz` | 126 (6 witnesses) | 7,337 |

The code agrees with the models at each step, under ASan with UBSan and under TSan. A witness is a trace that reaches a rare state.

- **charges, kv_reload:** the threads of the code are real. `step_threads.h` replaces the mutex and the condition variable of the header
  under test. Each thread stops at each lock and each wait, and the replay lets one go at a time.
- **TSan:** the replay passes the turn with relaxed atomics and a raw futex, which TSan does not count as synchronization. TSan
  therefore sees only the locks of the code, and reports each access that they do not cover.
- **sibling_counts:** `Trim` runs on real folders. The hooks of `clock_gettime`, `fstat`, `flock`, `openat` and `readdir` run the steps of the
  other engine at that place. The time stamps come from the model.
- **cold_pages:** the replay calls the private operations of the pool, and `CheckInvariants` reads the whole pool after each step.

After each step the replay compares the ledger file, the counts, the place of each thread, the slots, both LRU lists, the free
lists and the page states.

## The mutants

- **Models:** 36 checks change one guard as a real code mistake can. TLC finds each one.
- **Code:** `code_mutants.py` makes 62 changes in a copy of the headers, one at a time. The replay finds each one.

## How to run it

```bash
python3 tests/formal/storage-reload/replay.py --sanitizer asan
python3 tests/formal/storage-reload/replay.py --sanitizer tsan
python3 tests/formal/storage-reload/code_mutants.py
python3 tests/formal/storage-reload/temporal.py
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) with the settings of each record. See
  [tests/formal/README.md](../README.md#how-to-run-checks). `temporal.py` runs the two temporal properties with smaller bounds.
- Run one `quint verify` command at a time on a machine, because Quint binds a local port.
- When a file under `covers` in a record changes, compare it with the model. Update `syncCommit` after the review.
- After a model change, make the traces again with `quint run --mbt` and the `traces` settings of the record.
