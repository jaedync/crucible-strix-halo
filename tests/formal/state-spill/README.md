# Formal record: the disk cap of the state folder and the paged KV spill

Three Quint models of the code that keeps the state files on the SSD. TLC checks each order of events inside the bounds.
A replay runs the same event orders against the real C++ code.

- Base: commit `c3cc77a`. Checked on 2026-12-24 with Quint 0.33.1 and TLC, on Linux 7.3.5 and ext4.
- Result: all 59 model checks give the result that the record expects.
- The models found seven defects (F1 to F7) in commit `c257703`. This code has the fixes, and each property holds.

| File | Content |
| --- | --- |
| `siblings.qnt`, `fv.json` | Engine processes that hold, scan, trim and remove identity folders (`state_siblings.h`) |
| `store.qnt`, `store.fv.json` | The controller thread, the worker thread, a kill and a restart of one store (`kv_spill_io.h`, `kv_spill_policy.h`) |
| `ledger.qnt`, `ledger.fv.json` | The daily write ledger of all paged engines on one state folder (`kv_write_ledger.h`) |
| `platform_probe.py` | The 12 Linux rules that the models use, each with its source, checked on the live kernel |
| `replay.py`, `conformance*`, `syscall_gate.h` | The replay of the traces against the real headers, with ASan and UBSan |
| `code_mutants.py` | Changes one guard at a time in a copy of the headers. The replay must find each change |

## The promise

From `docs/CONVERSATION_CACHE.md`: `--state-disk-gib` limits all files in the state folder. The folders of other identities
leave first. The engine never removes a folder that a running engine uses. The write ledger keeps its count across restarts,
and the guard counts one state folder.

## The properties

| Property | Meaning |
| --- | --- |
| `oneHolder` | At most one engine holds an identity |
| `holdIsNamed` | The lock and the folder of a hold are the ones that the names give. There is no second lock inode |
| `removerExcludesHolder` | No engine holds a folder while a process removes its files under the lock |
| `heldFilesStay` | A file leaves a held folder only through its holder |
| `countedFilesExist` | Each file that an engine counts is on the disk |
| `capInBooks`, `capAfterTrim` | The cap holds in the books, and on the disk after an undisturbed trim |
| `countIsExact`, `countNeverHigh` | The count of the other folder is exact after an undisturbed scan. A trim never counts files that are gone |
| `othersLeaveFirst` | Own files leave only when no file of an unused folder is left |
| `removalLeavesNothing` | An undisturbed removal leaves no `.lock` and no folder |
| `committedPagesStay` | A recorded page stays readable until the cap evicts it or the disk damages it |
| `entriesHaveFiles`, `filesAreCounted`, `capHolds` | The map and the files agree, and the map is in the cap |
| `oneCompletion`, `successMeansRecorded` | Each page goes back to the pool once. "Succeeded" comes after the record |
| `reloadIsVerified` | A reload never returns other bytes than the page |
| `pruneKeepsLivePages`, `keptCheckpointIsChecked` | The prune drops only a checkpoint whose page is gone, and looks again at each one that it keeps |
| `noOrphanStaging`, `stopFinishesJobs` | No staging file stays after an error or a start. A stop writes the whole queue |
| `ledgerCountsAllWrites`, `totalNeverAhead`, `noOrphanLedgerStaging` | The ledger and the bytes that wait in memory hold each write of the day once. A start leaves no orphan |

`capInBooks` and `capAfterTrim` have one exception. On a full disk the files of another folder can fail to leave. When these
files alone are over the cap, a start keeps no own file. A refused write removes no own file. The next write scans again.

The spill code has no cancel operation. A page stays `Spilling` until the controller drains the completion of its write. Thus
`oneCompletion` is the property for "release before the write is complete".

## The seven defects and their fixes

The checks of a defect set the flag of its fix to `false`, so the model is the code of `c257703`. TLC then finds the defect again.
The tests are in `tests/state_siblings_test.cpp` (F1, F2, F7) and `tests/kv_spill_store_test.cpp` (F3 to F6).

| | Defect in `c257703` | Fix | Check that finds it | Test |
| --- | --- | --- | --- | --- |
| F1 (medium) | On a full disk, a removal of a folder with no `.lock` unlinked one page of a live engine | A hold also takes `flock` on the folder fd. A removal with no `.lock` takes the same lock first | `faithful` in `fv.json` | `FullDiskRemovalKeepsHeldFolder`, `BusyFolderStillCounts` |
| F2 (low) | The scan of a third engine made a removal treat an unused folder as held, so its bytes left the count | When `LOCK_SH` works, only scans hold the lock: the removal waits up to 250 tries, and then counts the files | `two-scanners`, `two-scanners-own-files` | `RemovalWaitsForScans`, `EndlessScanStillCounts` |
| F3 (high) | A failed reload removed the page that the worker had just written | The rename and the record have one critical section. Each entry has a generation, and a failed reload removes only its own generation | `faithful`, `faithful-phantom`, `faithful-healthy-disk` in `store.fv.json` | `FailedReloadKeepsNewFile`, `ReloadDuringRenameLeavesNoPhantom`, `RandomReloadsKeepTheBooks` |
| F4 (medium) | Two engines on one state folder lost writes from the ledger | `flock` on `write-ledger.lock` covers the read, the add and the rename. The guard takes the number from the file | `faithful` in `ledger.fv.json` | `LedgerAddsAllEngines`, `LedgerAddsConcurrentEngines`, `RunningEnginesShareTheDailyLimit` |
| F5 (low) | A kill left `write-ledger.tmp.N`, and the next charge failed | The holder of the lock removes each staging file | `faithful-orphan`, `one-engine` | `LedgerStagingNeverStays` |
| F6 (medium) | A read error (for example EMFILE) removed a good page | A reload removes the file only for ENOENT, for a link, or for wrong content | `read-error` | `ReadErrorKeepsGoodFile`, `WrongFileLeaves` |
| F7 (low) | On a full disk, a removal counted files that another engine had removed | The removal counts the files again when it has no lock | `two-removers-full-disk` | `FullDiskCountsOnlyFilesThatStay` |

Each wait has an end. A removal and a ledger charge try a lock 250 times, 1 ms apart. A start tries for 5 s. After the wait, the
removal counts the files that stay, and the bytes of the charge wait in memory for the next charge or the stop.

The fixes need all engines on the state folder to have them. An engine of v0.57.0 or earlier takes no lock on its folder and
none on the ledger.

## Bounds, and what they leave out

| Model | Bounds |
| --- | --- |
| siblings | 2 engines and 2 or 3 identities (3 engines in `traces-base` and `mutant-remove-skips-lock-name`), cap of 2 files, 0 to 4 files in an old folder, 6 folder inodes, 8 lock inodes |
| store | 2 keys and a cap of 1 file (3 and 2 in the wide check), 3 jobs, 1 damaged file, kills without limit |
| ledger | 2 engines, 3 writes, 1 kill, one day |

The models leave out these parts:

- **Folder choice:** each engine sees one other folder. "Oldest first", more than one removal in one trim, the wait of one hour
  after an error, and the log lines are outside the model.
- **`state_disk.h`:** the model covers its calls of `Hold`, `Scan` and `Trim`. `PruneOtherIdentities` is outside.
- **Time:** a wait can end at any step in the models. The number of tries is outside.
- **Errors:** a failed `renameat`, a failed `unlinkat`, and I/O errors and midnight in the ledger. The unit tests have the last two.
- **One step for two calls:** `commit` joins the rename and the eviction. A kill between them leaves one file more than the cap.
  `old-files-over-cap` starts from such a folder.
- **Power loss:** the code makes no `fsync` before the rename. The model treats the result as a damaged file, and SHA-256 finds it.
- **Data types:** `.gdp` files use the same functions as `.kvp` files, and the models have one type.

## The replay

| Traces | Count | Steps |
| --- | --- | --- |
| `siblings.itf.jsonl.gz` | 133 (13 witnesses) | 7,581 |
| `store.itf.jsonl.gz` | 130 (10 witnesses) | 7,568 |
| `ledger.itf.jsonl.gz` | 123 (3 witnesses) | 3,671 |

The code agrees with the models at each step. A witness is a trace that reaches a rare state, for example ENOSPC in a removal,
two engines at one lock, a hold on an old lock inode, or a reload during a rename.

Each engine process or thread stops before each step of the model, and the replay lets one go at a time. A kill is a real
SIGKILL. ENOSPC and EMFILE come from the hook, after the rules of `platform_probe.py`. After each step the replay compares:

- **siblings:** the folders, the files, the `.lock` names, the owner of each `flock` (`/proc/<pid>/fdinfo`), the place of each engine, and
  its counts.
- **store:** the files, the staging files, the queue, the completions, both LRU lists, all counters and the checkpoint list.
- **ledger:** the number in the file, the staging files, the place of each engine and its count.

These parts have no comparison: the memory of a store after `stop` (only the disk counts then), and the order in which a start
reads the folder. The tries of a busy lock are one step. A separate test kills the worker at each of its 4 gates.
`TouchCheckpointLru` has one thread and no I/O, so 40,000 random operations against a plain list check it.

## The mutants

- **Models:** 33 checks change one guard as a real code mistake can. TLC finds each one. Each property has at least one mutant.
  `inodesLeft` is not a property of the code: it shows that the bounds have sufficient inode numbers.
- **Code:** `code_mutants.py` makes 32 changes in a copy of the headers. The replay finds each one.

## How to run it

`fv.mjs` is the script of the `formal-verification` skill. It installs Quint and Java on the first run.

```bash
cd tests/formal/state-spill
python3 platform_probe.py
for record in fv.json store.fv.json ledger.fv.json; do node <skill>/scripts/fv.mjs check $record; done
python3 replay.py
python3 code_mutants.py
```

- The line numbers in the comments of the models and in the "mirrors" lines (SS, IO, `file.h:123`) are the ones of `c257703`. Use
  the function names to find the code of now.
- Run one `fv.mjs` at a time on a machine: Quint uses one local port.
- When a file under "covers" in a record changes, compare the change with the model, then set `syncCommit`.
- After a change of a model, make the traces again with `fv.mjs traces <record>`.
