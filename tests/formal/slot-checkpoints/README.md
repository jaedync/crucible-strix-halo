# In-slot checkpoints, cross-slot copy, and prefill cut planning

Parent: [Formal verification models](../README.md).

In-slot checkpoints must capture, retain, restore, and copy sequence state without corrupting bytes, leaking device buffers, or crossing tenant boundaries.
A broken checkpoint rule returns wrong tokens silently, leaks GPU memory, or leaves a slot with mixed state from two positions.
This target spans four runtime headers: `engine/runtime/slot_checkpoints.h`, `engine/runtime/slot_checkpoint_io.h`, `engine/runtime/prefill_checkpoints.h`, and `engine/runtime/paged_slot_state.inc`.
It also depends on the fixed-slab layout, QSA cache geometry, session hooks, and fatal-error policy listed in [the check record](fv.json).

[The Quint specification](slotCheckpoints.qnt) models both the code at commit `e4dc4213d5967fa1208f1eeb7396055bf7961f08` (`AT_SYNC = true`) and a staged-publish variant (`fixed`, `AT_SYNC = false`).
Quint 0.33.1 expresses each synchronous call with line citations to commit `e4dc421`.
TLC checks every reachable state inside the model bounds and prints a shortest counterexample for each violation.

## Properties and mutants

All 27 TLC checks in [fv.json](fv.json) give the expected result with one TLC worker at commit `e4dc4213d5967fa1208f1eeb7396055bf7961f08`.
Every invariant fails under at least one model mutant or finding check, with zero surviving mutants.

| Property | Required behavior | Breaking check or mutant |
| --- | --- | --- |
| `heldPrefix` | Every held point lies within the slot length, matches its image length, keeps frontier placement in bank 2, and has unique length per slot. | `mutant-drop-keep` |
| `noDuplicate` | A duplicate save at an existing checkpoint length skips the write and leaves slot state unchanged. | `mutant-duplicate` |
| `eviction` | Non-frontier saves pick banks 0 or 1, preserve a pinned boundary point, reuse a same-owner grid bank, and evict the shortest general point. | `mutant-lose-base`, `mutant-longest-evicted`, `mutant-grid-reuse` |
| `frontierOwnership` | A new frontier never replaces a same-owner point in bank 2, and `Confirm` clears the speculative flag. | `mutant-frontier-steal`, `mutant-no-confirm` |
| `longestResume` | `Best` returns the longest eligible checkpoint for the tenant and prefix, and allows a whole-prompt match only for an `End` point with outputs. | `mutant-tenant`, `mutant-whole` |
| `cleanup` | Live HIP allocations match active buffers, drop to zero on destruction, and free the buffer when `hipMemset` fails. | `mutant-leak-memset` |
| `unpublished` | An interrupted overwrite clears `saved_bytes` before writing so the earlier image stays invalid for `Restore`. | `mutant-stale-image` |
| `preflight` | Rejected or host-OOM `Restore` and `CopyPointTo` calls leave both slots unchanged. | `mutant-short-span`, `mutant-trailing`, `mutant-capacity` |
| `sourceIntact` | `CopyPointTo` and `CopyPagedSlotState` never alter donor slot bytes or metadata. | `mutant-source-write` |
| `restored` | A successful `Restore` or `CopyPointTo` publishes exact fixed, raw, pool, KV, history, and lazy flags, and runs `Keep`. | `mutant-keep-live-ring` |
| `forkPublished` | A successful `CopyPagedSlotState` copies the fixed slab, compact raw ring, history, and origin to the sibling slot. | `mutant-fork-ring` |
| `sealOnce` | `SavePagedCut` consumes the launch seal on every attempt, including refusals, and copies host bytes only on an exact owner and position match. | `mutant-seal-reuse` |
| `safeCuts` | Planned prefill cuts stay on the 64-row grid, follow bounds and bypass flags, leave strictly more than `min_tail_rows`, and stay outside image spans. | `mutant-strict-tail`, `mutant-bypass` |
| `completeCuts` | Planned prefill cuts match the exact expected cut set for every input profile, including periodic cuts clamped by straddling images. | `mutant-periodic-image` |
| `restoreRollback` | A device failure during `Restore` leaves target slot state identical to its pre-call image. | `sync-restore` (Finding 1) |
| `copyRollback` | A device failure during `CopyPointTo` leaves target slot state identical to its pre-call image. | `sync-copy` (Finding 2) |
| `forkRollback` | A device failure during `CopyPagedSlotState` leaves target slot state identical to its pre-call image. | `sync-fork` (Finding 3) |
| `forkOomRollback` | A host `std::bad_alloc` during `CopyPagedSlotState` leaves target slot state identical to its pre-call image. | `sync-fork-oom` (Finding 4) |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `at-sync` | 2,465 | 9 | All 14 header contract invariants hold |
| `sync-restore` | 104 | 4 | Violates `restoreRollback` (Finding 1) |
| `sync-copy` | 116 | 4 | Violates `copyRollback` (Finding 2) |
| `sync-fork` | 278 | 4 | Violates `forkRollback` (Finding 3) |
| `sync-fork-oom` | 275 | 4 | Violates `forkOomRollback` (Finding 4) |
| `fixed` | 2,409 | 9 | All 18 safety invariants hold under private staging |

All 21 model mutants in [fv.json](fv.json) violate their target invariants with zero survivors.
Those mutants are `mutant-drop-keep`, `mutant-duplicate`, `mutant-lose-base`, `mutant-longest-evicted`, `mutant-grid-reuse`, `mutant-frontier-steal`, `mutant-no-confirm`, `mutant-tenant`, `mutant-whole`, `mutant-leak-memset`, `mutant-stale-image`, `mutant-short-span`, `mutant-trailing`, `mutant-capacity`, `mutant-source-write`, `mutant-keep-live-ring`, `mutant-fork-ring`, `mutant-seal-reuse`, `mutant-strict-tail`, `mutant-bypass`, and `mutant-periodic-image`.

## Proven rollback findings at `e4dc421`

TLC proves four rollback violations at commit `e4dc4213d5967fa1208f1eeb7396055bf7961f08`.
The C++ conformance harness reproduces all four failures live on the unmodified headers.
For findings 1 through 3, `DeviceCall` in `engine/ffi/crucible_c_api.cc:243-267` poisons both the engine and session after any HIP error.
Finding 4 occurs on host `std::bad_alloc` without a HIP failure, so device failure counters stay at zero.

### 1. `sync-restore`: `SlotCheckpointIO::Restore` writes device spans before a transfer fails

1. Initialize two slots at 64 rows in `io` mode.
2. Save bank 0 of slot 0 (`slot_checkpoint_io.h:86-100`).
3. Advance slot 0 to 128 rows and save an `End` checkpoint in bank 1.
4. Call `SlotCheckpointIO::Restore` on slot 0 bank 0 (`slot_checkpoint_io.h:103-111`).
5. `ApplyRestoredSpans` (`slot_checkpoint_io.h:261-275`) copies the fixed slab from bank 0, then the compact raw-ring `hipMemcpyAsync` fails and throws `FatalError`.

- **Harm:** Slot 0 keeps 128-row history, raw ring, and pool bytes, while its fixed slab holds 64-row bytes. A caller that does not discard the poisoned session observes torn state.
- **Live repro:** Conformance replay reproduces this torn state live on unmodified `SlotCheckpointIO::Restore` across 6 traces in [traces.itf.jsonl.gz](traces.itf.jsonl.gz), including `witnessRestoreFailure`.
- **Proposed fix:** Keep C ABI session poisoning on HIP errors, or stage restores into private spans and swap pointers only after every copy succeeds (`fixed`).

### 2. `sync-copy`: `SlotCheckpointIO::CopyPointTo` writes K rows before a later copy fails

1. Initialize two slots at 64 rows in `io` mode.
2. Save bank 0 of slot 0.
3. Advance slot 0 to 128 rows and save an `End` checkpoint in bank 1.
4. Call `SlotCheckpointIO::CopyPointTo` from donor slot 0 to target slot 1 (`slot_checkpoint_io.h:214-257`).
5. All preflight checks and host `hist` allocation pass. The K row copy succeeds (`slot_checkpoint_io.h:254-255`), then the V row `hipMemcpyAsync` fails and throws `FatalError`.

- **Harm:** Target slot 1 holds donor slot 0 K rows alongside its own V rows, fixed slab, raw ring, pool tiles, and history. Donor slot 0 stays intact.
- **Live repro:** Conformance replay reproduces torn target spans live on unmodified `SlotCheckpointIO::CopyPointTo` across 16 traces in [traces.itf.jsonl.gz](traces.itf.jsonl.gz), including `witnessCopyFailure`.
- **Proposed fix:** Keep C ABI session poisoning on HIP errors, or write into private target spans and publish them after `hipStreamSynchronize(0)` succeeds (`fixed`).

### 3. `sync-fork`: `Engine::CopyPagedSlotState` writes the fixed slab before the raw-ring copy fails

1. Initialize two slots at 64 rows in `paged` mode.
2. Run `PagedCutCopies(64)` on slot 0 and advance slot 0 to 128 rows.
3. Clear the launch seal with `SavePagedCut`.
4. Call `Engine::CopyPagedSlotState(1, 0)` (`paged_slot_state.inc:4-30`).
5. The fixed-slab `hipMemcpyAsync` succeeds (`paged_slot_state.inc:20-21`), then the compact raw-ring `hipMemcpyAsync` fails (`paged_slot_state.inc:22-23`) and throws `FatalError`.

- **Harm:** Sibling slot 1 holds slot 0's fixed slab while keeping slot 1's compact raw ring, history, retained counters, and GDN flags.
- **Live repro:** Conformance replay reproduces this torn sibling state live on unmodified `Engine::CopyPagedSlotState` across 13 traces in [traces.itf.jsonl.gz](traces.itf.jsonl.gz), including `witnessForkFailure`.
- **Proposed fix:** Keep C ABI session poisoning on HIP errors, or copy into private buffers before binding them to the sibling slot (`fixed`).

### 4. `sync-fork-oom`: `Engine::CopyPagedSlotState` allocates `dst.hist` after device writes

1. Initialize two slots at 64 rows in `paged` mode with `dst.hist.capacity()` below 128 tokens.
2. Run `PagedCutCopies(64)` on slot 0 and advance slot 0 to 128 rows.
3. Clear the launch seal with `SavePagedCut`.
4. Call `Engine::CopyPagedSlotState(1, 0)` (`paged_slot_state.inc:4-30`).
5. Both `hipMemcpyAsync` calls overwrite slot 1's fixed slab and compact raw ring (`paged_slot_state.inc:20-23`). Lines 24 to 26 update GDN flags. Then `dst.hist = src.hist` (`paged_slot_state.inc:27`) allocates host memory and throws `std::bad_alloc`.

- **Harm:** Host OOM tears slot 1 between 128-row device buffers and 64-row `hist` and `retained` metadata. Unlike a HIP failure, `RecordedDeviceFailures()` remains zero, so `DeviceCall` does not mark the engine device-poisoned.
- **Live repro:** Conformance replay injects `std::bad_alloc` on `dst.hist` growth and reproduces the torn slot live on unmodified `Engine::CopyPagedSlotState` across 9 traces in [traces.itf.jsonl.gz](traces.itf.jsonl.gz), including `witnessForkOom`.
- **Proposed fix:** Copy `std::vector<int> hist(src.hist);` before the first `hipMemcpyAsync` at `paged_slot_state.inc:20`, and assign `dst.hist = std::move(hist);` at line 27, matching `slot_checkpoint_io.h:109` and `slot_checkpoint_io.h:252`.

## Bounds and assumptions

- **Finite bounds:** The model bounds `SLOTS` to 2, `BANKS` to 3, `MAX_PAGES` to 4, and `PAGE` to 64 rows. It checks five scenario families (`policy`, `io`, `paged`, `plans`, `alloc`) with 9 finite prefill-plan profiles over a 200-token prompt.
- **Excluded scope:** Larger slot counts, multi-layer GDN folding, host snapshot disk spill (`SaveFrom`, `SaveDerived`, `CopyTo`), asynchronous GPU kernel interleaving, and temporal liveness properties.
- **Platform rules:** [replay_driver.cpp](replay_driver.cpp) runs the unmodified production headers directly on Linux x86_64 with `FatalScope(FatalMode::kThrow)` and `CRUCIBLE_DEBUG_NONFINITE=2`. It stubs only HIP allocation, memset, synchronous null-stream copies, and host `operator new` OOM injection.

## Conformance replay and code mutants

[traces.itf.jsonl.gz](traces.itf.jsonl.gz) stores 220 traces of `at-sync` (192 random walks and 28 named witnesses, 3,535 states, 3,315 steps, up to 16 steps, seed `0x51a7`).
[replay.py](replay.py) builds [replay_driver.cpp](replay_driver.cpp) against the unmodified headers in `engine/runtime/` with ASan and UBSan enabled.
At every step, the driver verifies reply status, bank index, planned cuts, live HIP allocations, and slot metadata.
It also checks buffer bytes, K/V/raw/pool spans, output reference lifetimes, and paged-cut seal ownership.

At commit `e4dc4213d5967fa1208f1eeb7396055bf7961f08` on Linux x86_64:

- **ASan + UBSan replay:** 220 of 220 traces (3,535 states, 3,315 steps) pass with 0 live HIP allocations and 0 sanitizer findings.
- **Real-header code mutants ([code_mutants.py](code_mutants.py)):** 31 of 31 mutants applied to private temporary header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

| Mutant | Header | Change tested |
| --- | --- | --- |
| `drop-keep` | `slot_checkpoints.h` | Leave checkpoints above the retained prefix in `Keep` |
| `duplicate` | `slot_checkpoints.h` | Return an existing bank index instead of skipping a duplicate key |
| `lose-base` | `slot_checkpoints.h` | Zero out the stable boundary passed to `KeptPoint` |
| `longest-evicted` | `slot_checkpoints.h` | Evict the longer general checkpoint instead of the shorter one |
| `grid-reuse` | `slot_checkpoints.h` | Match a different owner instead of reusing a same-owner `Grid` bank |
| `frontier-steal` | `slot_checkpoints.h` | Invert the `FrontierVictim` owner check on bank 2 |
| `no-confirm` | `slot_checkpoints.h` | Leave `frontier.speculative` set in `Confirm` |
| `tenant` | `slot_checkpoints.h` | Skip the tenant equality check in `Best` |
| `whole` | `slot_checkpoints.h` | Accept equal-length keys without `ResumesWhole` in `Best` |
| `wrong-prefix` | `slot_checkpoints.h` | Skip prefix token equality in `Best` |
| `leak-memset` | `slot_checkpoint_io.h` | Omit `hipFree(device)` when `hipMemset` fails in `Buffer` |
| `stale-image` | `slot_checkpoint_io.h` | Skip `buffer.saved_bytes = 0` before `Save` writes |
| `short-span` | `slot_checkpoint_io.h` | Return early instead of throwing on an undersized image |
| `trailing` | `slot_checkpoint_io.h` | Ignore leftover bytes after span checks in `CheckedSpans` |
| `capacity` | `slot_checkpoint_io.h` | Disable the `target_rows` capacity check in `CopyPointTo` |
| `source-write` | `slot_checkpoint_io.h` | Reverse donor and target K pointers in `CopyPointTo` |
| `keep-live-ring` | `slot_checkpoint_io.h` | Shorten the raw-ring copy by 1 byte in `ApplyRestoredSpans` |
| `history` | `slot_checkpoint_io.h` | Skip token-prefix equality check in `Restore` |
| `kv-layout` | `slot_checkpoint_io.h` | Skip `kv_layout` check in `CheckedSpans` |
| `restore-flags` | `slot_checkpoint_io.h` | Leave `state.gdn_lazy` false in `ApplyRestoredSpans` |
| `fence` | `slot_checkpoint_io.h` | Remove `hipStreamSynchronize(0)` in `CopyPointTo` |
| `fork-ring` | `paged_slot_state.inc` | Shorten the compact raw-ring copy by 1 byte in `CopyPagedSlotState` |
| `seal-reuse` | `paged_slot_state.inc` | Skip clearing `paged_cut_owner_` and `paged_cut_pos_` in `SavePagedCut` |
| `strict-tail` | `prefill_checkpoints.h` | Allow exactly `min_tail_rows` trailing rows instead of strictly more |
| `bypass` | `prefill_checkpoints.h` | Ignore `cache_control == "bypass"` in `CollectPrefillCheckpoints` |
| `exact` | `prefill_checkpoints.h` | Ignore `exact_mode` in `CollectPrefillCheckpoints` |
| `periodic-image` | `prefill_checkpoints.h` | Stop periodic scanning before a straddling image span ends |
| `image` | `prefill_checkpoints.h` | Disable image-span clamping in `AlignSafeCheckpointPos` |
| `inclusive-start` | `prefill_checkpoints.h` | Use inclusive `range_start` instead of `range_start + 1` |
| `dedup` | `prefill_checkpoints.h` | Skip deduplication of planned cuts |
| `sort` | `prefill_checkpoints.h` | Skip sorting of planned cuts |

## Reproduce

Set `FV` to the path of `fv.mjs`.
Run these commands from the repository root on Linux x86_64.

```sh
record=tests/formal/slot-checkpoints/fv.json
node "$FV" setup
node "$FV" check "$record" --workers 1
node "$FV" drift "$record"
python3 tests/formal/slot-checkpoints/replay.py --sanitizer asan
python3 tests/formal/slot-checkpoints/code_mutants.py --jobs 4
```

To regenerate the trace archive, run `node "$FV" traces "$record"`.
