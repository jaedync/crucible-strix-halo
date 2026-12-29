# Crash recovery for bundle and snapshot swaps

Parent: [Formal verification models](../README.md).

Matching tags must mean that the binary and its plugins belong to the same release.
A live cache ref must name a complete snapshot.
A process can stop between two successful renames. A later check can then report success for a mixed installation or an incomplete download.

[The model](stageSwap.qnt) separates the proposed protocol (`fixed`) from the Rust behavior at `ad6ea3a8aa3a46292ed59c295455892b8e69f36c` (`AT_SYNC`).
[The check record](fv.json) lists the source files and the exact changes for each check.
Quint 0.33.1 describes each step. TLC explores every reachable state within the bounds and reports a short counterexample on failure.

## Results

TLC gave the expected result for all 23 checks with one worker.

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `fixed` | 10,428 | 69 | All 11 invariants hold |
| `sync-clean-reinstall` | 5,898 | 48 | The existing same-version guard keeps the healthy bundle |

The ten other `sync-` checks reproduce the cases below. Each mutant violates the specified invariant.
Both counts include the independent cache states. The reinstall check tests only `noDowngradeToStalePrev`.
The results cover process crashes in the model. Rust conformance and power loss require separate tests.

| Invariant | Required behavior | Mutant in `fv.json` |
| --- | --- | --- |
| `noSilentVersionSkew` | Matching tags imply a complete plugin set for the installed binary at every step. | `mutant-old-reverse-rollback` |
| `rollbackPreservesRepairability` | A partial restore with old binary and wrong plugins keeps the tag mismatch visible. | `mutant-restore-after-error` |
| `createdPluginsCleanedOnRollback` | A successful rollback to the old version removes the new plugin. | `mutant-ephemeral-created-list` |
| `createdPluginTracked` | The new plugin has a durable journal entry while the old binary remains. | `mutant-drop-journal-on-error` |
| `noDowngradeToStalePrev` | A reinstall preserves the healthy version, even on verification failure. | `mutant-unconditional-prev-adopt` |
| `noStalePlugin` | The updater never installs the unrelated backup of the unchanged plugin. | `mutant-foreign-prev` |
| `rollbackRestoresOrigin` | A successful rollback restores the original bundle, even after a change of target. | `mutant-overwrite-prev` |
| `snapshotRefNeverDangles` | Each live ref names a complete, verified snapshot. | `mutant-publish-ref-before-fsync-swap` |
| `pendingConverges` | A writable online retry can resolve a pending ref. After resolution, the returned path and live ref agree. | `mutant-skip-live-ref` |
| `checkedReader` | A reader returns a complete snapshot or a miss. | `mutant-unchecked-reader` |
| `exclusiveRecovery` | The writer and the reader cannot hold the recovery lock together. | `mutant-unlocked-writer` |

The four `mutant_` switches in Quint use underscores. Check names use hyphens, as the record format requires.
The early publication mutant moves the ref rename ahead of directory activation and its parent sync. It tests visibility, not loss of unsynced data.

## Counterexamples in the source model

Paths below start at `rust/crucible-server/src/cli/`. The rollback and creation checks start with an ordinary upgrade. The fallback check starts with a live ref to the same commit.
These start states separate the failures. The `fixed` check covers every start state.
TLC stops at the first bad state. A crash at that boundary preserves the visible names.

### Bundle update

1. **`sync-forward`.** Replace the first plugin before `release.json` (`self_update.rs:1093-1101`). Both tags still say `N-1`. The plugin already contains `N`. The check at lines 736-742 sees no mismatch.
2. **`sync-rollback`.** Fail verification after the binary swap. Remove the addition, then restore the binary and record before the existing plugins (lines 680-698, 1243-1250). Both old tags match while the plugins still contain new bytes.
3. **`sync-created`.** Add a plugin without a backup. Crash before the binary swap. Retry the same tag. The digest matches, so the updater skips the file (lines 1052-1067). Fail the second verification. Rollback leaves the plugin on disk because the process lost its list.
4. **`sync-shared-prev`.** Start with identical plugin bytes in two releases and a backup from `N-2`. The upgrade permits adoption (lines 960-961, 1054-1058). A later error restores the unrelated plugin.
5. **`sync-queued-updater`.** Start a second updater before the first finishes. The second process keeps its old version through confirmation (lines 880-883, 917-945). After it acquires the lock, it adopts the first update's backups. A failed verification restores the old binary.

**Proposal.** Read the installed version again under the lock. Save the adoption decision once.
Validate each backup against the original bundle. Rebuild the rollback list before the first swap.
Preserve those backups across a retry to another tag.
Write `release.json` first, then the plugins, then `crucible`. Write a durable `.created` entry before the first rename of a new plugin. The `journal` bit represents that entry.

Restore the binary first. Stop if that restore fails.
Remove new plugins, then restore the other plugins. Restore the record only if all plugin operations succeed.
Retain the journal after a failed rollback. Retire it after success or when the new binary establishes a complete installation on restart.

### Snapshot cache

Two pulls can both miss the cache before either takes `.pull.lock` (`hf_hub.rs:1344-1347,1382-1393,1418-1429`).
The second can therefore start its locked work after the first publishes a ref.

1. **`sync-pending`.** Keep the live ref at `C1`. Write `C2` to `.pending`, activate `C2` and crash. An online hit returns `C1`. The existing ref prevents promotion (`stage_swap.rs:187-201`, `hf_hub.rs:1351-1356`).
2. **`sync-fallback`.** Start with a live ref to `C2`. If exchange is unavailable, move that directory to `.old` (`stage_swap.rs:343-344`). The ref points to a missing directory until the next rename.
3. **`sync-promotion`.** Read and check pending `C1` without a live ref. A writer replaces the pending file with `C2` and crashes before activation. The reader locks and promotes the new file without checking its target (`hf_hub.rs:815`, `stage_swap.rs:199-208`).
4. **`sync-short-copy`.** Interrupt a copy after a nonempty prefix of an Engram shard. Recovery accepts the shard and can publish the snapshot (`stage_swap.rs:239-245,407-415,506-509`, `hf_hub.rs:599-601`).
5. **`sync-missing-file`.** Link all required assets, then crash before the last optional file. For example, the inventory check can pass without `tokenizer_config.json` (`hf_hub.rs:711-762,1314-1327`). Recovery can publish this directory.

**Proposal.** Reuse a complete, referenced destination if atomic exchange is unavailable.
Check all file names and copy lengths before recovery. Under the lock, read and validate the current pending target.
Promote a complete target over the live ref. Otherwise remove only the pending file. Return the selected snapshot.

## Bounds and assumptions

Each run selects one tree. The updater and cache use independent locks.

- The model covers one installation with a release record, two existing plugins and one addition. It excludes layouts without a release record. It permits repeated crashes and retries from `N-1` to `N` or `N+1`. The delayed updater starts before a peer finishes but takes the lock afterward. The proposal assumes access to a trusted copy of the original manifest. The model groups private extraction into one step. It uses file identities instead of hashes. One case shares identical plugin bytes between releases.
- The cache models one revision, immutable `C1`, replaceable `C2`, one reader and one writer. Six initial cases cover a cold cache, old or same ref, unreferenced or incomplete directory and prior pending ref. The model represents one stage, one backup, linked assets, one regular shard and a final entry.
- Readers can interleave with writers. A read-only hit can return without mutation. A miss can recover a valid directory under the lock. An uninterrupted writable online attempt resolves a pending ref in at most seven reader steps without competition. This bound follows from the code paths in the model. The longest path takes the lock, restores a candidate, prunes two names and resolves the ref. It assumes successful filesystem operations. Continuous contention or repeated crashes can prevent completion.
- A crash stops one process. Completed renames remain visible. The model assumes local Linux [rename](https://man7.org/linux/man-pages/man2/rename.2.html), [link](https://man7.org/linux/man-pages/man2/link.2.html), [fsync](https://man7.org/linux/man-pages/man2/fsync.2.html) and [flock](https://man7.org/linux/man-pages/man2/flock.2.html) semantics. It excludes machine resets, storage corruption, external writers, malicious paths and network failures.

## Reproduce

Set `FV` to the path of the formal verification runner, `fv.mjs`. Run these commands at the repository root with Node.js 22 or later.

```sh
record=tests/formal/stage-swap/fv.json
node "$FV" setup
node "$FV" check "$record" --workers 1
node "$FV" check "$record" --only sync-created --trace
node "$FV" traces "$record"
node "$FV" drift "$record"
```

[The ITF archive](traces.itf.jsonl.gz) contains 128 random traces and 17 witnesses for `fixed`.
The seed is `0x5eed`. The limit of 48 steps applies only to trace generation.
The witnesses include adoption after a target change, a failed restore, both copy paths and recovery under lock.

A separate Linux check replayed file operations for all 6,783 recorded states on isolated temporary filesystems.
It exercised hard links, cross-device copy fallback, exchange, rename and advisory locks. The check simulated the link limit (`EMLINK`).
It detected four changes to the replay logic: early ref publication, lost creation records, stale backup adoption and early record restoration.
Separate probes reproduced the ten file states above. These checks used Linux calls directly, not the Rust CLI.
