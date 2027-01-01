# Formal record: the TSV2 tap segment writer and the DCT3 spool

Parent: [tests/formal/README.md](../README.md).

Three Quint models of `engine/runtime/tap_segment_writer.h`. TLC checks each order of events inside the bounds. A replay runs the same
event orders against the real C++ header, and `tools/spec_train/segment.py` then reads the stores.

| Model | Content |
| --- | --- |
| `writers.qnt` | Two writers on one store: groups, rollover, the index, both budgets, `Recover`, failed calls and killed processes. One step is one call under `flock` |
| `durability.qnt` | One writer with each system call as a step: failed syncs, kills, page cache eviction and power loss |
| `spool.qnt` | Two programs that write one DCT3 spool, a reader, and `Recover` of a store in the same folder |

Each model has a record (`<model>.fv.json`) with its checks and its trace settings, and a replay program (`<model>_replay.cpp`).

## The promises

- Comments of the header: only indexed records are committed. `Recover()` removes the uncommitted bytes. An append that does not fit in
  `max_store_bytes` throws before it writes.
- `tools/spec_train/segment.py`: "Publish by fsync + rename after syncing data. Only indexed bytes are committed." `Store.snapshot()`
  accepts only segments that end at their last committed byte.
- C++ and Python writers can take turns on one store, with `flock` on the store folder.

## The properties

| Model | Property | Meaning |
| --- | --- | --- |
| writers | `committedIsReadable` | Each index row has all the bytes of its own record, in a file that has a name |
| | `commitsStay` | A commit never leaves the index, and no other record takes its row |
| | `indexShape` | The index follows the rules that both codecs check when they open a store |
| | `fullSegmentsAreSealed` | A segment before the last one ends at its last committed byte |
| | `capHolds` | The committed records and the index stay in `max_store_bytes` |
| | `recoverLeavesOnlyCommits` | At each time, one `Recover` leaves only the committed bytes and the index |
| | `freshAppendIsNeverRefused`, `aloneIsNeverRefused` | An append without a buffered record, or a writer that is alone, never gets an error about another writer |
| | `indexComesFirst` | No order gives a segment without an index, which both codecs refuse |
| durability | `indexedIsReadable` | Each index row has its record, also after an eviction and after a power loss |
| | `fullSegmentsAreSealed` | A segment before the last one has no tail, also after a power loss |
| | `reportedStays` | A record that a call reported as committed stays committed |
| | `storeOpens`, `recoverLeavesOnlyCommits` | The store always opens again, and `Recover` cleans it |
| spool | `spoolIsComplete`, `returnedSpoolStays` | The name gives one complete spool, and it stays after `WriteDct3Spool` returned |
| | `readerSeesOneSpool`, `noWriteIsLost` | A reader gets the bytes of one spool. No other program can make a write fail |

## Defects found and fixed

The code of commit `2c66375` had these defects. The checks of a defect set the flag of its fix to `false`, and TLC finds the defect
again. `code_mutants.py` also puts the old code back (the names that start with `before-`), and the replay finds it. The tests are in
`tests/tap_segment_writer_fault_test.cpp`, and in `tests/test_spec_train_dedup_segment.py` for the Python codec (the names that start with `test_`).

| | Defect in `2c66375` | Fix | Check | Test |
| --- | --- | --- | --- | --- |
| F1 (high) | `Flush` and `Close` did not compare the index. A group published an old index over the commits of another writer | A flush compares the index first | `before-flush-index` | `FlushKeepsForeignCommit`, `ConcurrentWriters` |
| F2 (high) | Two groups can wait at the same offset while the index stays the same. A flush published rows for the bytes of the other writer | A flush compares the end of the segment and each buffered header. An append cuts the old tail before it writes | `before-buffer-check`, `before-cut-first` | `FlushRefusesOverwrittenRecords`, `AppendDoesNotWriteIntoForeignRecord`, `KilledWriteLeavesNoOldTail` |
| F3 (high) | `Recover` of another writer removed the segment of a group. The flush published rows for a file that was not there | The writer compares its open file with the file of that name in the store, and opens the segment again for a new record | `before-buffer-check`, `before-reopen` | `FlushRefusesRemovedSegment`, `AppendOpensRemovedSegmentAgain`, `BackupLinkIsNotAnotherWriter` |
| F4 (medium) | A rollover sealed the full segment before the group waited. A killed writer could then leave a tail in it for ever, and `Store.snapshot()` refused the store | The first flush of a segment seals the one before it | `before-reseal` | `RolloverSealsAgainAtFlush` |
| F5 (low) | A failed write left a part of its record behind the group | The writer cuts the file at the start of the failed record | `before-failed-write` | `FailedWriteKeepsBufferedRecords` |
| F6 (medium) | After a failed `fdatasync`, a second `Flush` got no error and committed lost data. After a failed publish, a second try could commit a record two times | After a failed flush, each call throws until `Recover()`, which shows the committed records | `before-stuck` | `FailedDataSyncNeedsRecover`, `FailedPublishDoesNotCommitLater`, `RecoverShowsGroupOfFailedSync` |
| F7 (low) | Each killed index publish left one more `.pending-*` file | The index has one staging name, and `Recover` removes it | `before-staging` | `KilledPublishLeavesNoStaging` |
| F8 (low) | The name of a new store folder was not durable. An index that a killed process had renamed was reported before it was durable | The constructor of both codecs syncs each folder of the path and the store folder. `Recover` syncs the store folder | `before-parent-sync`, `before-names-sync`, `before-names-sync-refused` | `OpenSyncsFolders`, `test_store_open_makes_folder_names_durable` |
| F9 (medium) | `Store.append` in `tools/spec_train/segment.py` had the write order of F2. A kill could put a new header in front of old bytes, and a C++ group then took them for its own record | The append cuts the old tail before it writes | `before-cut-first` | `test_interrupted_append_leaves_no_old_bytes_behind_new_header` |
| F10 (medium) | The sync of a seal failed one time. The next seal found nothing to cut, and did not sync. After a power loss, a full segment could have its old tail again, and `Store.snapshot()` refused the store | Both codecs sync the segment at each seal | `before-seal-sync` | `SealMakesEarlierCutDurable`, `test_rollover_makes_an_earlier_cut_durable` |

- **F2:** TLC refused the first fix, which compared only the headers. A kill after the header of the same record left a good header in front of
  other bytes. `before-cut-first` is that order.
- **F3:** the first fix read the link count of the open file. A code review found that a hard link of a backup keeps the count above 0.
- **F10:** a code review found it. The first `durability.qnt` had only full segments, so no segment before the last one could have a tail. The
  model now has writers with two values of `max_segment_bytes`.

Rules for a caller:

- When a flush throws "Changed TSV2 index" or "Buffered TSV2 records changed", another writer used the place of the group. Call `Recover()`, and
  append the records again.
- A flush can also throw after its index got its name. Read `CommittedEntries()` after `Recover()` before you append a record again.

## Bounds, and what they leave out

| Model | Bounds of the check `code` | Distinct states |
| --- | --- | --- |
| writers | 2 writers, groups of 1 and 2, 4 appends, segments of 5 chunks, records of 2 and 3 chunks, 4 rows, 1 stop inside a call | 420,474 |
| durability | 4 writes in 3 slots, 1 or 2 records in a segment, 2 kills, 1 failed call, 1 power loss | 99,222 |
| spool | 2 writers, 3 spools, 2 kills or failed calls, 1 power loss, 1 reader | 9,937 |

Six more checks change the bounds: `two-cuts`, `long-records` (237,515 states), `long-groups`, `two-caps` (583,603 states), `one-writer` (6 appends and 2 stops) and
`wide` (5 writes, 2 failed calls and 2 power losses, 864,313 states).

- **Sizes:** a chunk has 128 bytes, and `max_segment_bytes` is 640 bytes. The 4 GiB limit is the same code with another number.
- **Headers:** a flush compares the 64 header bytes, which hold the CRC32C of the record. Two records with the same header are the same record
  in the model.
- **Python writer:** `Store.append` is a writer with a group of one record. It takes its staging name at random, so a killed publish leaves one
  `.pending-*` file. `Recover` keeps such a file, because it can be the staging file of a spool that another program still writes.
- **Hard links:** both codecs refuse to open a segment for a write when it has a second hard link. A backup must copy the segments.
- **Power loss:** a record that no `fdatasync` covered is there, torn or not there. Each subset of the newer names can stay. When a new file
  takes the name of a removed one, the model forgets the old file. The old file has no committed record.
- **Failed `fdatasync`:** the written bytes are lost for the next `fdatasync`, and a cut of the file still waits for it. The file system keeps the
  size in its journal. Linux reports the error to each descriptor that was open, so a second writer with the same record gets it too.
- **Outside:** a program that writes to the store without `flock`, a disk that changes synced bytes, and a network file system.

`platform_probe.py` checks nine rules of the kernel that the models use (`flock`, SIGKILL, unlinked files, rename, partial writes on a full
disk), and names the documents for four rules that need a power loss or a broken disk.

## The replay

| Traces | Count | Steps |
| --- | --- | --- |
| `writers.itf.jsonl.gz` | 156 (6 witnesses) | 6,976 |
| `durability.itf.jsonl.gz` | 157 (7 witnesses) | 12,206 |
| `spool.itf.jsonl.gz` | 123 (3 witnesses) | 4,875 |

Each step of the code gives the state of the model. This holds for a build with ASan and UBSan, and for a build with TSan. A witness is a
trace that reaches a rare state.

- **writers:** each writer is a real `TapSegmentWriter` on its own thread, and both use one real folder. The hooks of `hooks.h` stop a call at the
  system call that the model names. They also check that the folder has its lock at each open, write and rename in the store.
- **TSan:** the replay passes the turn with relaxed atomics and a raw futex, which TSan does not count as synchronization. TSan therefore
  reports each piece of memory that two writers share.
- **durability, spool:** a call runs on its own thread and stops before each system call of the model (`gate.h`). The replay keeps the bytes and
  names that a sync covered, and makes the folder again from them after a power loss.
- **Python:** the bytes of each expected record come from `tools/spec_train`. At the end, `segment.Store` opens the 313 stores of the first two models,
  reads each of the 689 records with its checksum, and `snapshot()` accepts each store.

After each step the replay compares the segment bytes, the index, the staging file, the group, the open file and the result of the call.

## The mutants

- **Models:** 23 checks change one guard as a real code mistake can. TLC finds each one. One more change survives
  (`survivor-append-index-check`): when `Append` does not compare the index, the end check and the flush still protect each commit. The check
  gives the caller the right error before the write, and the replay finds its removal.
- **Code:** `code_mutants.py` makes 70 different changes in a copy of the header, one at a time. The replay finds each one.

## How to run it

```bash
python3 tests/formal/tap-segment-writer/replay.py --sanitizer asan
python3 tests/formal/tap-segment-writer/replay.py --sanitizer tsan
python3 tests/formal/tap-segment-writer/code_mutants.py
python3 -I tests/formal/tap-segment-writer/platform_probe.py
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) with the settings of each record. See
  [tests/formal/README.md](../README.md#how-to-run-checks).
- Run one `quint verify` command at a time on a machine, because Quint binds a local port.
- The replay needs `numpy`. Set `TAP_WRITER_TEST_DIR` to a folder in memory to make it faster.
- When a file under `covers` in a record changes, compare it with the model. Update `syncCommit` after the review.
- After a model change, make the traces again with `quint run --mbt` and the `traces` settings of the record.
