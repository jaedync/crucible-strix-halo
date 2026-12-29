# Host conversation cache and disk-tier staging

Parent: [Formal verification models](../README.md).

The host conversation cache and disk staging tier must store, share, evict, spill, and read sequence snapshots without breaking memory limits or crossing tenant boundaries.
An accounting or eviction defect frees shared chunks early, breaches the host free-memory floor, drops live resume points, or leaks staged buffers.
This model covers two server headers: `engine/serve/batch_conversation_cache.h` and `engine/serve/batch_state_disk.h`.
It also covers the runtime prefix cache, shared chunk accounting, RoPE tenant rules, and disk wiring listed in [the check record](fv.json).

[The Quint specification](convCacheDiskStage.qnt) models commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5` with all three fix toggles set to `false` (`at-sync`).
A second configuration sets all three toggles to `true` (`fixed`) to verify the proposed fixes.
Quint 0.33.1 cites exact header lines at commit `8dd7a77` for each modeled rule.
TLC explores every reachable state inside the finite bounds and produces a shortest trace for each failing invariant.

## Properties and mutants

All 34 TLC checks in [fv.json](fv.json) produce their expected outcome with one TLC worker at commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5`.
Every safety invariant fails under at least one model mutant or finding check.
Zero model mutants survive.

| Property | Required behavior | Breaking check or mutant |
| --- | --- | --- |
| `byteConservation` | `SnapshotMemoryLedger` net bytes equal cached plus queued spill bytes, and physical RAM stays conserved across saves, evictions, and staged reads. | `mutant-ledger-writer-leak`, `mutant-oom-lease-leak` |
| `budgetCeiling` | Cached bytes stay within the host budget, and live plus staged bytes stay within `budget + spill_slack` on accepted saves. | `mutant-budget-ignore`, `mutant-slack-ignore` |
| `hostReserveOnSave` | Accepted saves preserve `max(host_reserve, host_floor)`, and `DirectRoom` subtracts `direct_margin` above that reserve. | `mutant-host-floor-drop`, `mutant-direct-margin-drop` |
| `sharedChunkSafety` | Live cache, queue, and PD-lease chunks keep positive reference counts, eviction never frees `SharedSave::kept` owners, and `Freed` matches `OwnBytes`. | `mutant-kept-chunks-freed`, `mutant-shared-early-free` |
| `retentionProtected` | Held prefixes, PD-leased keys, existing `Shared` keys, and non-superseded entries during resident saves stay protected from eviction or downgrade. | `mutant-evict-held`, `mutant-evict-pd-leased`, `mutant-downgrade-shared`, `mutant-resident-evicts-live` |
| `evictionOrderSound` | Only `kStale` and higher tiers spill, speculative saves preserve waiting and probation entries, and OOM unmarks superseded fallbacks. | `mutant-spill-superseded`, `mutant-spec-takes-waiting`, `mutant-oom-no-unmark` |
| `speculativeFrontiers` | `BatchCacheFrontiers` keeps grid alignment, preserves `Shared` class when `common == own`, and stops speculative saves from superseding prior entries. | `mutant-frontier-loses-shared`, `mutant-spec-supersedes` |
| `tenantIsolation` | Lookups, touches, and slot holds never cross tenants, and YaRN RoPE tenants never enter disk, the writer queue, or staged reads. | `mutant-cross-tenant-find`, `mutant-yarn-to-disk` |
| `consumerCompatAgreement` | `BatchCacheConsumerCompatible`, `BatchCacheRejectWord`, and `DiskStateFits` agree on every prompt profile, and tails require `replay` plus one remaining token. | `mutant-reject-word-mismatch`, `mutant-disk-tail-no-replay` |
| `mtpStateSound` | `BatchCacheMtpState` accepts only empty or full-prefix carry states with zero pending tokens, and `Find` enforces `require_mtp_carry`. | `mutant-mtp-partial-accept` |
| `stageRoomSound` | `StageRoom` obeys `kStageCap` and `kStageKeepFree`, and `ReadRoom` chooses `Start`, `Wait`, or `Refuse` from available, unallocated, and pending bytes. | `mutant-stage-cap-drop`, `mutant-readroom-no-wait` |
| `noStagedOrQueueLeak` | Staged, unallocated, and queued bytes stay non-negative within `kStageCap`, and failed or consumed reads release their staged bytes. | `mutant-fail-leaks-staged` |
| `stageWaitCauseSound` | `StageWaitCause` maps every `(StageState, reason)` pair to `none`, `room`, `reader`, or `writer` without misclassification. | `mutant-wait-cause-freeing` |
| `readQueueFifoFairness` | Only queue head (`position == 0`) takes a live resume point, never its own prefix, and `BatchReadQueue::Took` issues strictly increasing tags. | `mutant-queue-nonhead-takes` |
| `directSpillPreflight` | `BatchDiskTier::SpillDirect` calls `save()` if and only if refusal class, RoPE policy, minimum length, disk absence, queue, daily cap, and room all pass. | `mutant-direct-on-policy` |
| `oversizedReadMonotonic` | Oversized single reads may bypass the host budget only when `staged <= room`, never for two normal reads or while the writer holds room. | `mutant-oversized-bypasses-normal` |
| `memAvailableFloor` | Physical `MemAvailable` stays at or above `kStageKeepFree` across concurrent host saves and unallocated disk reads. | `sync-unalloc-save` (Finding 1) |
| `makeRoomUnallocEvict` | `MakeRoom` accounts for `UnallocatedReadBytes` so `ReadRoom` does not spuriously refuse while evictable RAM entries exist. | `sync-unalloc-read` (Finding 2) |
| `readAheadNoDrop` | `MakeRoom` invokes `read_ahead_evicted_` even without a spill hook and reinserts the live resume point when the callback returns `false`. | `sync-readahead-nospill` (Finding 3) |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `at-sync` | 517 | 7 | All 16 header contract invariants hold |
| `sync-unalloc-save` | 347 | 5 | Violates `memAvailableFloor` (Finding 1) |
| `sync-unalloc-read` | 185 | 4 | Violates `makeRoomUnallocEvict` (Finding 2) |
| `sync-readahead-nospill` | 45 | 2 | Violates `readAheadNoDrop` (Finding 3) |
| `fixed` | 509 | 7 | All 19 safety invariants hold |

All 29 model mutants in [fv.json](fv.json) break their target invariants with zero survivors.
The budget, reserve, and retention mutants are `mutant-ledger-writer-leak`, `mutant-oom-lease-leak`, `mutant-budget-ignore`, `mutant-slack-ignore`, `mutant-host-floor-drop`, `mutant-direct-margin-drop`, `mutant-kept-chunks-freed`, `mutant-shared-early-free`, `mutant-evict-held`, `mutant-evict-pd-leased`, `mutant-downgrade-shared`, `mutant-resident-evicts-live`, `mutant-spill-superseded`, `mutant-spec-takes-waiting`, `mutant-oom-no-unmark`, `mutant-frontier-loses-shared`, and `mutant-spec-supersedes`.
The compatibility, staging, and handoff mutants are `mutant-cross-tenant-find`, `mutant-yarn-to-disk`, `mutant-reject-word-mismatch`, `mutant-disk-tail-no-replay`, `mutant-mtp-partial-accept`, `mutant-stage-cap-drop`, `mutant-readroom-no-wait`, `mutant-fail-leaks-staged`, `mutant-wait-cause-freeing`, `mutant-queue-nonhead-takes`, `mutant-direct-on-policy`, and `mutant-oversized-bypasses-normal`.

## Proven findings at `8dd7a77`

TLC proves three defects at commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5`.
The C++ conformance harness reproduces all three defects live against the unmodified headers in `engine/serve/`.

### 1. `sync-unalloc-save`: host saves ignore `UnallocatedReadBytes` and breach `kStageKeepFree`

1. Start in `stage` mode with `avail = 14 GiB`, `budget = 6 GiB`, `host_floor = 10 GiB` (`kStageKeepFree`), and key 3 on disk.
2. Save key 1 (2 GiB) into the host cache. `MemAvailable` drops to 12 GiB.
3. Stage a disk read for key 3 (2 GiB). `ReadRoom` returns `Start` and reserves 2 GiB as `unallocated` while `MemAvailable` stays 12 GiB before the reader allocates (`engine/runtime/state_disk_io.h:554`).
4. Before the reader allocates, save key 4 (2 GiB) via `Capture` (`engine/serve/batch_prefix_save.h:23,132,181,241`). Because the caller passes raw `HostAvailable()` (12 GiB), `Capture` admits key 4 without eviction and lowers `MemAvailable` to 10 GiB.
5. The reader thread allocates 2 GiB for key 3. Real `MemAvailable` drops to 8 GiB, which is below `kStageKeepFree` (10 GiB).

- **Harm:** Concurrent host saves and unallocated disk reads double-spend the same host headroom and push the host below its 10 GiB free-memory floor.
- **Live repro:** Conformance replay reproduces the 8 GiB floor breach live on unmodified `BatchConversationCache::Capture` and `ReadRoom` in `witnessFinding1MemFloor` inside [traces.itf.jsonl.gz](traces.itf.jsonl.gz).
- **Proposed fix:** Subtract `StateDisk::UnallocatedReadBytes()` from `available` before host save admission (`FIX_UNALLOC_SAVE = true` in `fixed`).

### 2. `sync-unalloc-read`: `Stage` passes raw `HostAvailable` to `MakeRoom` and spuriously refuses a second read

1. Start in `stage` mode with `avail = 14 GiB`, `budget = 6 GiB`, `host_floor = 10 GiB`, and keys 3 and 4 on disk.
2. Save unproven, evictable key 1 (2 GiB) into the host cache. `MemAvailable` drops to 12 GiB.
3. Stage disk read key 3 (2 GiB). `ReadRoom` returns `Start`, leaving `staged = 2 GiB`, `unallocated = 2 GiB`, and `MemAvailable = 12 GiB`.
4. Stage disk read key 4 (2 GiB) before key 3 allocates. `engine/serve/batch_prefix_disk.h:87` calls `cache_.MakeRoom(2 GiB, HostAvailable() + QueuedBytes(), ...)` with `available = 12 GiB`.
5. `MakeRoom` sees zero budget excess (`2 + 2 + 2 <= 6`) and zero host shortfall (`12 >= 10 + 2`). It evicts zero entries and returns `true`.
6. `engine/serve/batch_prefix_disk.h:93` then calls `ReadRoom` with `unallocated = 2 GiB`. `StageRoom` returns `2 GiB < 4 GiB` with zero pending bytes, so `ReadRoom` returns `Refuse` (`"room"`).

- **Harm:** Disk staging refuses a read even though an evictable 2 GiB cache entry sits in RAM and could free the needed headroom.
- **Live repro:** Conformance replay reproduces the spurious refusal live on unmodified `BatchConversationCache::MakeRoom` and `ReadRoom` in `witnessFinding2SpuriousRefuse` inside [traces.itf.jsonl.gz](traces.itf.jsonl.gz).
- **Proposed fix:** Subtract `disk.UnallocatedReadBytes()` from `available` before calling `cache_.MakeRoom` (`FIX_UNALLOC_READ = true` in `fixed`).

### 3. `sync-readahead-nospill`: `MakeRoom` without a spill hook drops live `kReadAhead` victims

1. Construct `BatchConversationCache` with budget 4 GiB, `live = 2`, and no spill hook (`SetSpill` unset).
2. Save two proven live heads, key 1 (2 GiB) and key 3 (2 GiB).
3. Call `MakeRoom(2 GiB, avail, only_key_3, reject_evicted)` where `reject_evicted` returns `false` (key 3 is not on disk).
4. `ReserveHost` evicts key 3 as `kReadAhead`. `OnEvicted` (`engine/serve/batch_conversation_cache.h:927`) returns early because `!spill_`, skipping `victims_->push_back(...)` and `read_ahead_evicted_` (`engine/serve/batch_conversation_cache.h:1229-1234`).
5. `reject_evicted` runs zero times, key 3 disappears permanently without reinsertion, and `MakeRoom` returns `true` instead of `false` (`"spill"`).

- **Harm:** Any caller of `MakeRoom` without an attached spill hook loses a live resume point silently and bypasses the reinsertion guard.
- **Live repro:** Conformance replay reproduces the silent drop live on unmodified `BatchConversationCache::MakeRoom` in `witnessFinding3ReadAheadDrop` inside [traces.itf.jsonl.gz](traces.itf.jsonl.gz).
- **Proposed fix:** Record `kReadAhead` victims in `OnEvicted` whenever `read_ahead_evicted_` is set, even if `!spill_`, and guard `spill_(...)` inside `HandVictims` (`FIX_READAHEAD_NOSPILL = true` in `fixed`).

## Bounds and assumptions

- **Finite bounds:** The model uses 9 canonical keys across 3 tenants (two Plain tenants and one YaRN2 tenant) with 1 GiB scaled memory units. It sets `kStageKeepFree = 10`, `kStageCap = 16`, `kSpillSlack = 2`, and `ROWS = 8`. It partitions behaviors into five bounded families (`budget`, `retention`, `compat`, `stage`, `handoff`) with up to 5 operations per run.
- **Excluded scope:** Multi-GB real tensor payloads, disk corruption CRC faults, OS page-cache reclamation delays, concurrent lock-free writer races across processes, and temporal liveness properties.
- **Replay harness scope:** [replay_driver.cpp](replay_driver.cpp) links directly against the unmodified C++ headers in `engine/serve/` and `engine/runtime/` on Linux x86_64. For `handoff` direct-spill and stage flows, it runs real `StateDisk` background threads on a private temporary folder. For `budget`, `retention`, `compat`, and `stage`, it uses deterministic RAM tracking.

## Conformance replay and code mutants

[traces.itf.jsonl.gz](traces.itf.jsonl.gz) stores 242 traces of `at-sync` (210 random walks and 32 named witnesses, 2,958 states, 2,716 steps, up to 12 steps, seed `0xcafe`).
[replay.py](replay.py) compiles [replay_driver.cpp](replay_driver.cpp) against the unmodified production headers with AddressSanitizer and UndefinedBehaviorSanitizer enabled.
At every step, the driver verifies return status, integer outputs, cached keys, entry flags, shared chunk lifetimes, and `SnapshotMemoryLedger` totals.
It also verifies `MemAvailable`, writer queue bytes, staged and unallocated bytes, `BatchReadQueue` tags, compatibility verdicts, and frontier lists.

At commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5` on Linux x86_64:

- **ASan + UBSan replay:** All 242 traces (2,958 states, 2,716 steps) pass with 0 leaked allocations and 0 sanitizer errors.
- **Real-header code mutants ([code_mutants.py](code_mutants.py)):** 36 of 36 mutants applied to temporary header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

| Mutant | Header | Change tested |
| --- | --- | --- |
| `frontiers-lose-shared` | `batch_conversation_cache.h` | Downgrade `common == own` frontier from `Shared` to `Session` |
| `frontiers-drop-header` | `batch_conversation_cache.h` | Omit speculative header frontier in `BatchCacheFrontiers` |
| `mtp-accept-partial` | `batch_conversation_cache.h` | Skip `mpos == length - 1` check in `BatchCacheMtpState` |
| `mtp-ignore-pending` | `batch_conversation_cache.h` | Skip `pending_tokens.empty()` check in `BatchCacheMtpState` |
| `compat-skip-warmup` | `batch_conversation_cache.h` | Skip `resume.length <= warmup_start` in `BatchCacheConsumerCompatible` |
| `reject-skip-above-limit` | `batch_conversation_cache.h` | Skip `"above_limit"` in `BatchCacheRejectWord` |
| `reject-skip-off-grid` | `batch_conversation_cache.h` | Skip `"off_grid"` in `BatchCacheRejectWord` |
| `host-floor-drop` | `batch_conversation_cache.h` | Return `host_reserve_` without `host_floor_` in `HostReserve` |
| `spill-budget-room-ignore` | `batch_conversation_cache.h` | Bypass `budget + spill_slack` cap in `SpillBudgetRoom` |
| `direct-room-drop-margin` | `batch_conversation_cache.h` | Omit `direct_margin_` in `DirectRoom` |
| `find-skip-carry-req` | `batch_conversation_cache.h` | Ignore `require_mtp_carry` in `Find` |
| `ledger-lease-no-free` | `batch_conversation_cache.h` | Omit `SnapshotMemoryAction::Free` in `~MemoryLease` |
| `has-shared-key-drop` | `batch_conversation_cache.h` | Skip `HasSharedKey` guard on `Session` overwrite |
| `spec-frontier-supersedes` | `batch_conversation_cache.h` | Let speculative saves supersede older `Session` entries |
| `oom-skip-unmark` | `batch_conversation_cache.h` | Skip `Unmark` in the `std::bad_alloc` catch handler |
| `makeroom-skip-staged-bound` | `batch_conversation_cache.h` | Require `staged == 0` instead of `staged <= room` in `MakeRoom` |
| `pd-leased-insert-drop` | `batch_conversation_cache.h` | Skip `leased` refusal on exact-key `Insert` |
| `admit-drop-held` | `batch_conversation_cache.h` | Drop `Held(item)` protection in `Admit` |
| `admit-drop-resident-guard` | `batch_conversation_cache.h` | Let resident saves evict non-superseded entries in `Admit` |
| `freed-ignore-kept` | `batch_conversation_cache.h` | Ignore `kept` owners when computing `Freed` |
| `spill-superseded-victims` | `batch_conversation_cache.h` | Pass `kSuperseded` and `kCopy` victims to the spill hook |
| `admit-spec-takes-waiting` | `batch_conversation_cache.h` | Let speculative saves evict `kWaiting` and `kProbation` entries |
| `disk-fits-tail-no-replay` | `batch_state_disk.h` | Omit `query.replay` check for generated tails in `DiskStateFits` |
| `disk-fits-tail-exact-prompt` | `batch_state_disk.h` | Allow exact-length tail match without one trailing token |
| `wait-cause-writing` | `batch_state_disk.h` | Map `Reading` plus `"writing"` to `"reader"` instead of `"writer"` |
| `wait-cause-freeing` | `batch_state_disk.h` | Map `Reading` plus `"freeing"` to `"reader"` instead of `"room"` |
| `wait-cause-busy` | `batch_state_disk.h` | Map `None` plus `"busy"` to `"room"` instead of `"writer"` |
| `stageroom-drop-cap` | `batch_state_disk.h` | Drop `kStageCap` bound in `StageRoom` |
| `stageroom-drop-unalloc` | `batch_state_disk.h` | Ignore `unallocated` bytes in `StageRoom` |
| `readroom-no-wait` | `batch_state_disk.h` | Return `Refuse` instead of `Wait` when pending spill bytes help |
| `queue-nonhead-takes` | `batch_state_disk.h` | Drop `position == 0` check in `BatchReadQueue::MayTake` |
| `disk-keeps-rope-drop` | `batch_state_disk.h` | Allow YaRN tenants through `DiskKeepsRope` |
| `direct-refusal-policy` | `batch_state_disk.h` | Admit `"policy"` refusals in `BatchDiskTier::DirectRefusal` |
| `direct-skip-short-check` | `batch_state_disk.h` | Skip `MinTokens()` check in `BatchDiskTier::SpillDirect` |
| `prefix-find-skip-tenant` | `conversation_cache.h` | Omit `it->policy != policy` check in `PrefixCache::FindEntry` |
| `reserve-host-drop-budget` | `conversation_cache.h` | Zero out budget excess in `PrefixCache::ReserveHost` |

## Reproduce

Set `FV` to the path of `fv.mjs`.
Run these commands from the repository root on Linux x86_64.

```sh
record=tests/formal/conv-cache-disk-stage/fv.json
node "$FV" setup
JVM_ARGS="-Xmx2G" node "$FV" check "$record" --workers 1
node "$FV" drift "$record"
python3 -I tests/formal/conv-cache-disk-stage/replay.py --sanitizer asan
python3 -I tests/formal/conv-cache-disk-stage/code_mutants.py --jobs 4
```

To regenerate the trace archive, run `node "$FV" traces "$record"`.
