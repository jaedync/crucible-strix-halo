# Crash recovery for bundle and snapshot swaps

Parent: [Formal verification models](../README.md).

Matching tags must mean that the binary and its plugins belong to the same release.
A live cache ref must name a complete snapshot.
A process can stop between two successful renames. A later check can then report success for a mixed installation or an incomplete download.

[The model](stageSwap.qnt) separates the target protocol (`fixed`, synced to `e4dc421` after `#606`) from the pre-`#606` Rust behavior at `ad6ea3a8aa3a46292ed59c295455892b8e69f36c` (`AT_SYNC`).
PR `#606` implemented all five bundle-update protocol rules and three snapshot-cache rules (`sync-pending`, `sync-fallback`, and `sync-promotion`).
Two snapshot-recovery checks (`sync-short-copy` and `sync-missing-file`) remain modeled gaps for non-empty shard copy length and optional snapshot files.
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

## Historical counterexamples (`AT_SYNC` at `ad6ea3a`) and status at `e4dc421`

Paths below start at `rust/crucible-server/src/cli/`. The rollback and creation checks start with an ordinary upgrade. The fallback check starts with a live ref to the same commit.
These start states separate the failures. The `fixed` check covers every start state.
TLC stops at the first bad state. A crash at that boundary preserves the visible names.

### Bundle update (implemented in `#606`)

1. **`sync-forward` (fixed in `#606`).** Pre-`#606` code replaced plugins before `release.json`, leaving both old tags matching. `self_update.rs:1201-1237` now publishes a new `release.json` before plugin swaps on upgrade and after plugin swaps on repair.
2. **`sync-rollback` (fixed in `#606`).** Pre-`#606` code restored the binary and record before existing plugins. `self_update.rs:642-696` now restores the binary first, stops if that restore fails, removes created plugins, restores backed-up plugins, and restores `release.json` only if every plugin operation succeeds.
3. **`sync-created` (fixed in `#606`).** Pre-`#606` code tracked new plugins only in memory. `self_update.rs:980-1064,1219-1230` now writes a durable `.crucible-update-created.json` journal before the first rename of a new plugin and removes omitted additions on retarget.
4. **`sync-shared-prev` (fixed in `#606`).** Pre-`#606` code adopted an unrelated `.prev` when two releases shared identical plugin bytes. `self_update.rs:1102-1140` now verifies each recovered backup against the original bundle manifest SHA-256 before the first swap.
5. **`sync-queued-updater` (fixed in `#606`).** Pre-`#606` code kept the pre-lock version through confirmation. `self_update.rs:936-951` now reads the live binary version again under the exclusive update lock and exits cleanly when a peer finished the update.

### Snapshot cache (`#606` status and remaining recovery checks)

Two pulls can both miss the cache before either takes `.pull.lock` (`hf_hub.rs:1337-1374,1389-1436`).
The second can therefore start its locked work after the first publishes a ref.

1. **`sync-pending` (fixed in `#606`).** Pre-`#606` code skipped pending ref promotion when a live ref existed. `stage_swap.rs:222-248` and `hf_hub.rs:1345-1361` now resolve pending refs under `.pull.lock` even when a live ref is present.
2. **`sync-fallback` (fixed in `#606`).** Pre-`#606` code moved a live directory to `.old` before renaming the stage when atomic exchange was unavailable. `stage_swap.rs:413-475` now reuses a complete destination directory and syncs its parent when `renameat2(RENAME_EXCHANGE)` is unavailable.
3. **`sync-promotion` (fixed in `#606`).** Pre-`#606` code promoted a pending file without re-validating its target under the lock. `stage_swap.rs:222-248` now reads and validates the current pending target under `.pull.lock` before promotion and removes only the pending file when invalid.
4. **`sync-short-copy` (open).** Interrupting a cross-device copy after a nonempty prefix of an Engram shard leaves a nonempty file. `stage_swap.rs:278-284,528-540,628-661` and `hf_hub.rs:599-601` check only that the shard is nonempty during recovery.
5. **`sync-missing-file` (open).** Crashing before linking the last optional file leaves required assets complete without optional metadata such as `tokenizer_config.json` (`hf_hub.rs:711-764,1314-1327`, `stage_swap.rs:528-540`).

**Remaining recovery target.** Check copied shard lengths and optional snapshot files before recovery accepts a staged directory.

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
