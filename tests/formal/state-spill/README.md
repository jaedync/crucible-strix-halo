# Formal record: the disk cap of the state folder and the paged KV spill

Parent: [tests/formal/README.md](../README.md).

Three Quint models of the code that keeps the state files on the SSD. TLC checks each order of events inside the bounds.
A replay runs the same event orders against the real C++ code.

- The store and sibling records cover `0cbe605`. The ledger record has its own `syncCommit`.
- On 2026-12-30, all 51 store and sibling checks gave the expected results.
- On 2026-12-31, all 16 ledger checks gave the expected results. The replay detected all 38 code mutations.
- The checks ran with Quint 0.33.1 and TLC on Linux 7.3.5 and ext4.
- The models found seven defects (F1 to F7) in commit `c257703`. A stress test found F8, and the ledger model now has it.
  This code has the fixes, and each property holds.

| File | Content |
| --- | --- |
| `siblings.qnt`, `fv.json` | Engine processes that hold, scan, trim and remove identity folders (`state_siblings.h`) |
| `store.qnt`, `store.fv.json` | The controller thread, the worker thread, a kill and a restart of one store (`kv_spill_io.h`, `kv_spill_policy.h`) |
| `ledger.qnt`, `ledger.fv.json` | The daily write ledger of all paged engines on one state folder (`kv_write_ledger.h`) |
| `platform_probe.py` | The 12 Linux rules that the models use, each with its source, checked on the live kernel |
| `replay.py`, `conformance*`, `syscall_gate.h` | The replay of the traces against the real headers, with ASan and UBSan, or with TSan |
| `code_mutants.py` | Changes one guard at a time in a copy of the headers. The replay must find each change |

## The promise

From [docs/CONVERSATION_CACHE.md](../../../docs/CONVERSATION_CACHE.md): `--state-disk-gib` limits all files in the state folder. The folders of other identities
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
| `oneCompletion`, `successMeansRecorded` | Each accepted page job has one place in the queue, worker, completions or drained set. Success requires a disk record |
| `reloadIsVerified` | A reload never returns other bytes than the page |
| `pruneKeepsLivePages`, `keptCheckpointIsChecked` | The prune drops only a checkpoint whose page is gone, and looks again at each one that it keeps |
| `noOrphanStaging`, `stopFinishesJobs` | No staging file stays after an error or a start. A stop writes the whole queue |
| `ledgerCountsAllWrites`, `totalNeverAhead`, `noOrphanLedgerStaging` | The ledger, the parked names and the bytes that wait in memory hold each write of the day once. A start leaves no orphan |
| `stopLeavesNothingParked` | When all engines stopped and none was killed, the ledger file alone has each write |

`capInBooks` and `capAfterTrim` have one exception. On a full disk the files of another folder can fail to leave. When these
files alone are over the cap, a start keeps no own file. A refused write removes no own file. The next write scans again.

`oneCompletion` starts when the store accepts a page job. The page stays `Spilling` until the controller drains the completion.
If extraction fails before enqueue, `KvSpillWriter` returns the page or ticket directly. The store receives no job for that page.

## The defects and their fixes

The checks of a defect set the flag of its fix to `false`. TLC then finds the defect again. For F1 to F7 that model is the code of `c257703`.
For F8, `faithful-stop` keeps the fixes of F4 and F5, so its model is the code of `3ebdc4d`.
The tests are in `tests/state_siblings_test.cpp` (F1, F2, F7) and `tests/kv_spill_store_test.cpp` (F3 to F6, F8).
F8 was in the code until this record had `KvWriteLedger::Stop`. The earlier model removed these bytes from its count at a stop, so it did not show the defect.

| | Defect | Fix | Check that finds it | Test |
| --- | --- | --- | --- | --- |
| F1 (medium) | On a full disk, a removal of a folder with no `.lock` unlinked one page of a live engine | A hold also takes `flock` on the folder fd. A removal with no `.lock` takes the same lock first | `faithful` in `fv.json` | `FullDiskRemovalKeepsHeldFolder`, `BusyFolderStillCounts` |
| F2 (low) | The scan of a third engine made a removal treat an unused folder as held, so its bytes left the count | When `LOCK_SH` works, only scans hold the lock: the removal waits up to 250 tries, and then counts the files | `two-scanners`, `two-scanners-own-files` | `RemovalWaitsForScans`, `EndlessScanStillCounts` |
| F3 (high) | A failed reload removed the page that the worker had just written | The rename and the record have one critical section. Each entry has a generation, and a failed reload removes only its own generation | `faithful`, `faithful-phantom`, `faithful-healthy-disk` in `store.fv.json` | `FailedReloadKeepsNewFile`, `ReloadDuringRenameLeavesNoPhantom`, `RandomReloadsKeepTheBooks` |
| F4 (medium) | Two engines on one state folder lost writes from the ledger | `flock` on `write-ledger.lock` covers the read, the add and the rename. The guard takes the number from the file | `faithful` in `ledger.fv.json` | `LedgerAddsAllEngines`, `LedgerAddsConcurrentEngines`, `RunningEnginesShareTheDailyLimit` |
| F5 (low) | A kill left `write-ledger.tmp.N`, and the next charge failed | The holder of the lock removes each staging file | `faithful-orphan`, `one-engine` | `LedgerStagingNeverStays` |
| F6 (medium) | A read error (for example EMFILE) removed a good page | A reload removes the file only for ENOENT, for a link, or for wrong content | `read-error` | `ReadErrorKeepsGoodFile`, `WrongFileLeaves` |
| F7 (low) | On a full disk, a removal counted files that another engine had removed | The removal counts the files again when it has no lock | `two-removers-full-disk` | `FullDiskCountsOnlyFilesThatStay` |
| F8 (medium) | A stop charged the bytes that waited one time. When other engines kept the ledger lock busy for all 250 tries, the ledger lost these bytes | The stop makes an empty file with the day and the bytes in its name. This needs no lock. The next holder of the lock adds the bytes and removes the name | `faithful-stop` in `ledger.fv.json` | `LedgerStopParksUnderABusyLock`, `LedgerStopTakesItsParkedBytes`, `LedgerAddsConcurrentEngines` |

Each wait has an end. A removal and a ledger charge try a lock 250 times, 1 ms apart. A start tries for 5 s.
After the wait, the removal counts the files that stay.
The bytes of the charge wait in memory for the next charge or for stop.

A stop parks its bytes only after its tries. Then these rules leave no parked name of the same day or an earlier day when the last engine stops:

1. Each engine looks for parked names at its stop, after its last hold of the lock.
2. An engine that parked tries the lock one more time. If it gets the lock, it takes the bytes itself.
3. If it does not get the lock, the holder still has to stop, so rule 1 applies to the holder.

A kill of the holder can leave a parked name, and a stop leaves a parked name of a later day. The next start or charge of that day takes it.
A parked name is a staging name with a leading zero. An engine without this fix removes it as a staging file, and the count of that stop is lost.

The fixes need all engines on the state folder to have them. An engine of v0.57.0 or earlier takes no lock on its folder and
none on the ledger.

## Bounds, and what they leave out

| Model | Bounds |
| --- | --- |
| siblings | 2 or 3 engines, 2 or 3 identity folders, a cap of 1 or 2 files, 0 to 4 old files per folder, 6 folder inodes and 8 lock inodes |
| store | 2 keys and a cap of 1 file (3 and 2 in the wide check), 3 jobs, 1 damaged file, unlimited kills. The traces allow 6 jobs and no kills |
| ledger | 2 engines (3 in `three-engines`), 3 writes, 1 kill, one day. The traces allow 8 writes and 3 kills |

`same-identity-current` checks `oneHolder` with two engines that use the same identity. All fixes apply, and the disk can fill.
TLC checked 14,254 distinct states to depth 38. `same-identity` retains the earlier lock rules for `mutant-two-holders`.

The models leave out these parts:

- **Folder choice:** each engine sees one other folder. "Oldest first", more than one removal in one trim, the wait of one hour
  after an error, and the log lines are outside the model.
- **Slot states:** `StateDisk` uses the same `Hold` and `Trim` operations as the page store. The model excludes `PruneOtherIdentities`
  and local slot eviction, including `MakeRoom` during `Rebuild`. The drift check tracks the split index and I/O headers.
- **Time:** a wait can end at any step in the models. The number of tries is outside.
- **Errors:** a failed `renameat`, a failed `unlinkat`, and I/O errors and midnight in the ledger. The unit tests have the last two, also for a stop and for parked names.
- **One step for two calls:** `commit` joins the rename and the eviction. A kill between them leaves one file more than the cap.
  `old-files-over-cap` starts from such a folder.
- **Power loss:** the code makes no `fsync` before the rename. The model treats the result as a damaged file, and SHA-256 finds it.
- **File types:** The store model uses `.kvp` pages. The same code writes and verifies `.gdp` files.
  The model excludes the MTP and decoder validity filters for checkpoints.
- **Admission:** The model excludes device extraction, pressure readings and the deadline in `WaitForAdmissionSpills`.

## The replay

| Traces | Count | Steps |
| --- | --- | --- |
| `siblings.itf.jsonl.gz` | 133 (13 witnesses) | 7,581 |
| `store.itf.jsonl.gz` | 130 (10 witnesses) | 7,568 |
| `ledger.itf.jsonl.gz` | 207 (7 witnesses) | 8,178 |

The code agrees with the models at each step.
The store replay uses a 4,096-byte payload plus a header and digest. This puts the file end inside the second sector.
The 130 store traces matched with registered reads and with a zero lock limit.
The model treats the verified read as one action. Both paths use the same open file and check the digest before publication.
The buffer lock protects scratch bytes, not disk membership. The generation check still protects a newer file.
The sibling model counts nonnegative file lengths. Startup and write admission still trim other folders before local eviction.
A witness is a trace that reaches a rare state.
Examples include ENOSPC in a removal, two engines at one lock, a hold on an old lock inode, and a reload during a rename.

Each engine process or thread stops before each step of the model, and the replay lets one go at a time. A kill is a real
SIGKILL. ENOSPC and EMFILE come from the hook, after the rules of `platform_probe.py`. After each step the replay compares:

- **siblings:** the folders, the files, the `.lock` names, the owner of each `flock` (`/proc/<pid>/fdinfo`), the place of each engine, and
  its counts.
- **store:** the files, staging files, queue, completions, both LRU lists, disk counts and checkpoint list.
  The replay compares `DrainCompleted` with the model. It does not run the subsequent pool release.
- **ledger:** the number in the file, the staging files, the bytes in the parked names, the place of each engine and its count.
  A stop has a gate before each look for parked names, each try of the lock and each parked name.

The replay does not compare store memory after `stop` because only the disk counts matter then.
It also skips the order in which a start reads the folder.
The tries of a busy lock are one step. A separate test kills the worker at each of its 4 gates.
`TouchCheckpointLru` has one thread and no I/O, so 40,000 random operations against a plain list check it.

## The mutants

- **Models:** 38 checks change one guard as a real code mistake can. TLC finds each one. Each property has at least one mutant.
  `inodesLeft` is not a property of the code: it shows that the bounds have sufficient inode numbers.
- **Code:** `code_mutants.py` makes 38 changes in a copy of the headers. The replay finds each one.

## How to run it

Run the platform probe, conformance replay, and code mutants from `tests/formal/state-spill`:

```bash
cd tests/formal/state-spill
python3 platform_probe.py
python3 replay.py
python3 replay.py --sanitize thread
python3 code_mutants.py
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) on `siblings.qnt` (`fv.json`), `store.qnt` (`store.fv.json`), and `ledger.qnt` (`ledger.fv.json`). See [tests/formal/README.md](../README.md#how-to-run-checks).
- Run one `quint verify` command at a time on a machine because Quint binds a local port.
- The model comments and `mirrors` fields of `store.qnt` and `siblings.qnt` cite `e4dc421`, and those of `ledger.qnt` cite `8e00f23`. In #491, a prune gained a callback for each dropped checkpoint (`kv_spill_policy.h:54`). In #492, `kv_spill_io.h` gained memory-pressure rules outside these models. `#586`, `#590`, and `#597` hardened root validation, in-flight upgrade tracking, and noexcept LRU operations without changing the modeled protocol. The separate record step in `store.qnt` and the old ledger paths in `ledger.qnt` cite `c257703`.
- When a file under `covers` in a record changes, compare it with the model. Update `syncCommit` after review.
- After a model change, regenerate the trace archives with `quint run --mbt` using the `traces` settings in each JSON record.
