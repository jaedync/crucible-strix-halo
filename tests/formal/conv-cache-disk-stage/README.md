# Host conversation cache and disk-tier staging

Parent: [Formal verification models](../README.md).

The host conversation cache and disk staging tier must store, share, evict, spill, and read sequence snapshots without breaking memory limits or crossing tenant boundaries.
An accounting or eviction defect frees shared chunks early, breaches the host free-memory floor, drops live resume points, or leaks staged buffers.
This model covers two server headers: `engine/serve/batch_conversation_cache.h` and `engine/serve/batch_state_disk.h`.
It also covers the runtime prefix cache, shared chunk accounting, RoPE tenant rules, and disk wiring listed in [the check record](fv.json).

[The Quint specification](convCacheDiskStage.qnt) models commit `1b73316106ffbbd78a0feb08565e4d0b84495ac0` (`at-sync`).
All three previously proven findings (`FIX_UNALLOC_SAVE`, `FIX_UNALLOC_READ`, and `FIX_READAHEAD_NOSPILL`) are live at sync.
Single-subtraction `BatchDiskTier::Spill` and tenant-scoped `Hold` and `BatchReadQueue` are also live at sync.
Quint 0.33.1 cites exact header lines at commit `1b73316` for each modeled rule.
TLC explores every reachable state inside the finite bounds and produces a shortest trace for each failing invariant.

## Properties and mutants

All 36 TLC checks in [fv.json](fv.json) produce their expected outcome with one TLC worker at commit `1b73316106ffbbd78a0feb08565e4d0b84495ac0`.
All 19 safety invariants hold at `at-sync`.
Every safety invariant fails under at least one model mutant.
Zero model mutants survive.

| Property | Required behavior | Breaking mutant |
| --- | --- | --- |
| `byteConservation` | `SnapshotMemoryLedger` net bytes equal cached plus queued spill bytes, and physical RAM stays conserved across saves, evictions, and staged reads. | `mutant-ledger-writer-leak`, `mutant-oom-lease-leak` |
| `budgetCeiling` | Cached bytes stay within the host budget, and live plus staged bytes stay within `budget + spill_slack` on accepted saves. | `mutant-budget-ignore`, `mutant-slack-ignore` |
| `hostReserveOnSave` | Accepted saves preserve `max(host_reserve, host_floor)`, and `DirectRoom` subtracts `direct_margin` above that reserve. | `mutant-host-floor-drop`, `mutant-direct-margin-drop` |
| `sharedChunkSafety` | Live cache, queue, and PD-lease chunks keep positive reference counts, eviction never frees `SharedSave::kept` owners, and `Freed` matches `OwnBytes`. | `mutant-kept-chunks-freed`, `mutant-shared-early-free` |
| `retentionProtected` | Held prefixes, PD-leased keys, existing `Shared` keys, and non-superseded entries during resident saves stay protected from eviction or downgrade. | `mutant-evict-held`, `mutant-evict-pd-leased`, `mutant-downgrade-shared`, `mutant-resident-evicts-live` |
| `evictionOrderSound` | Only `kStale` and higher tiers spill, speculative saves preserve waiting and probation entries, and OOM unmarks superseded fallbacks. | `mutant-spill-superseded`, `mutant-spec-takes-waiting`, `mutant-oom-no-unmark` |
| `speculativeFrontiers` | `BatchCacheFrontiers` keeps grid alignment, preserves `Shared` class when `common == own`, and stops speculative saves from superseding prior entries. | `mutant-frontier-loses-shared`, `mutant-spec-supersedes` |
| `tenantIsolation` | Lookups, touches, open holds, and read-ahead queue checks never cross tenants, and YaRN RoPE tenants never enter disk, the writer queue, or staged reads. | `mutant-cross-tenant-find`, `mutant-yarn-to-disk`, `mutant-hold-cross-tenant`, `mutant-readqueue-cross-tenant` |
| `consumerCompatAgreement` | `BatchCacheConsumerCompatible`, `BatchCacheRejectWord`, and `DiskStateFits` agree on every prompt profile, and tails require `replay` plus one remaining token. | `mutant-reject-word-mismatch`, `mutant-disk-tail-no-replay` |
| `mtpStateSound` | `BatchCacheMtpState` accepts only empty or full-prefix carry states with zero pending tokens, and `Find` enforces `require_mtp_carry`. | `mutant-mtp-partial-accept` |
| `stageRoomSound` | `StageRoom` obeys `kStageCap` and `kStageKeepFree`, and `ReadRoom` chooses `Start`, `Wait`, or `Refuse` from available, unallocated, and pending bytes. | `mutant-stage-cap-drop`, `mutant-readroom-no-wait` |
| `noStagedOrQueueLeak` | Staged, unallocated, and queued bytes stay non-negative within `kStageCap`, and failed or consumed reads release their staged bytes. | `mutant-fail-leaks-staged` |
| `stageWaitCauseSound` | `StageWaitCause` maps every `(StageState, reason)` pair to `none`, `room`, `reader`, or `writer` without misclassification. | `mutant-wait-cause-freeing` |
| `readQueueFifoFairness` | Only queue head (`position == 0`) takes a live resume point, never its own same-tenant prefix, and `BatchReadQueue::Took` issues strictly increasing tags. | `mutant-queue-nonhead-takes` |
| `directSpillPreflight` | `BatchDiskTier::SpillDirect` calls `save()` if and only if refusal class, RoPE policy, minimum length, disk absence, queue, daily cap, and room all pass. | `mutant-direct-on-policy` |
| `oversizedReadMonotonic` | Oversized single reads may bypass the host budget only when `staged <= room`, never for two normal reads or while the writer holds room. | `mutant-oversized-bypasses-normal` |
| `memAvailableFloor` | Physical `MemAvailable` stays at or above `kStageKeepFree` across concurrent host saves and unallocated disk reads. | `mutant-unalloc-save` |
| `makeRoomUnallocEvict` | `MakeRoom` accounts for `UnallocatedReadBytes` once so `ReadRoom` does not spuriously refuse and `BatchDiskTier::Spill` does not double-subtract unallocated reads. | `mutant-unalloc-read`, `mutant-double-unalloc-spill` |
| `readAheadNoDrop` | `MakeRoom` invokes `read_ahead_evicted_` even without a spill hook and reinserts the live resume point when the callback returns `false`. | `mutant-readahead-nospill` |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `at-sync` | 524 | 7 | All 19 safety invariants hold |
| `mutant-unalloc-save` | 352 | 5 | Violates `memAvailableFloor` |
| `mutant-unalloc-read` | 186 | 4 | Violates `makeRoomUnallocEvict` |
| `mutant-double-unalloc-spill` | 186 | 4 | Violates `makeRoomUnallocEvict` |
| `mutant-readahead-nospill` | 45 | 2 | Violates `readAheadNoDrop` |
| `mutant-hold-cross-tenant` | 312 | 5 | Violates `tenantIsolation` |
| `mutant-readqueue-cross-tenant` | 366 | 5 | Violates `tenantIsolation` |

All 35 model mutants in [fv.json](fv.json) break their target invariants with zero survivors.
The budget, reserve, and retention mutants are `mutant-ledger-writer-leak`, `mutant-oom-lease-leak`, `mutant-budget-ignore`, `mutant-slack-ignore`, `mutant-host-floor-drop`, `mutant-direct-margin-drop`, `mutant-kept-chunks-freed`, `mutant-shared-early-free`, `mutant-evict-held`, `mutant-evict-pd-leased`, `mutant-downgrade-shared`, `mutant-resident-evicts-live`, `mutant-spill-superseded`, `mutant-spec-takes-waiting`, `mutant-oom-no-unmark`, `mutant-frontier-loses-shared`, and `mutant-spec-supersedes`.
The compatibility, staging, and tenant mutants are `mutant-cross-tenant-find`, `mutant-yarn-to-disk`, `mutant-hold-cross-tenant`, `mutant-readqueue-cross-tenant`, `mutant-reject-word-mismatch`, `mutant-disk-tail-no-replay`, `mutant-mtp-partial-accept`, `mutant-stage-cap-drop`, `mutant-readroom-no-wait`, `mutant-fail-leaks-staged`, `mutant-wait-cause-freeing`, `mutant-queue-nonhead-takes`, `mutant-direct-on-policy`, and `mutant-oversized-bypasses-normal`.
The regression mutants for the promoted fixes are `mutant-unalloc-save`, `mutant-unalloc-read`, `mutant-double-unalloc-spill`, and `mutant-readahead-nospill`.

## Resolved findings promoted at `1b73316`

Commit `1b73316106ffbbd78a0feb08565e4d0b84495ac0` resolves all three findings from commit `8dd7a77` and enforces single-subtraction unallocated-read accounting.
It also closes cross-tenant interference in `Hold`, `BatchReadQueue`, and `BatchStageQueue::in_slot`.
Each fix stays guarded by a TLC regression mutant or a real-header code mutant.

1. **`SaveHostAvailable` (`mutant-unalloc-save`, `save-host-avail-drop-unalloc`):** `Release`, `Handover`, `Capture`, and `Tail` in `engine/serve/batch_prefix_save.h` subtract `StateDisk::UnallocatedReadBytes()` before save admission. Concurrent saves preserve `kStageKeepFree` when a reader thread allocates later.
2. **`StageMakeRoomAvailable` and single-subtraction `BatchDiskTier::Spill` (`mutant-unalloc-read`, `mutant-double-unalloc-spill`, `stage-makeroom-drop-unalloc`):** `Stage` in `engine/serve/batch_prefix_disk.h` subtracts `UnallocatedReadBytes()` once before calling `cache_.MakeRoom`. `BatchDiskTier::Spill` uses that caller-adjusted room without subtracting `UnallocatedReadBytes()` again. Evicted probation and read-ahead entries spill cleanly, and `ReadRoom` waits instead of refusing.
3. **Read-ahead without spill hook (`mutant-readahead-nospill`, `readahead-nospill-drop`):** `BatchConversationCache::OnEvicted` records `kReadAhead` victims whenever `read_ahead_evicted_` is set, even without `spill_`. `HandVictims` guards `spill_` and reinserts any live point whose callback returns `false`.
4. **Tenant-scoped `Hold` and `BatchReadQueue`:** `Hold` and `BatchReadQueue` match `(StateTenant, tokens)`. Distinct tenants share token prefixes without cross-tenant `"protected"` refusals, open-hold collisions, or tag leaks. Mutants `mutant-hold-cross-tenant`, `mutant-readqueue-cross-tenant`, `hold-drop-tenant`, `readqueue-maytake-drop-tenant`, and `readqueue-tag-drop-tenant` guard this rule.

## Bounds and assumptions

- **Finite bounds:** The model uses 9 canonical keys across 3 tenants (two Plain tenants and one YaRN2 tenant) with 1 GiB scaled memory units. It sets `kStageKeepFree = 10`, `kStageCap = 16`, `kSpillSlack = 2`, and `ROWS = 8`. It partitions behaviors into five bounded families (`budget`, `retention`, `compat`, `stage`, `handoff`) with up to 5 operations per run.
- **Excluded scope:** Multi-GB real tensor payloads, disk corruption CRC faults, OS page-cache reclamation delays, concurrent lock-free writer races across processes, and temporal liveness properties.
- **Replay harness scope:** [replay_driver.cpp](replay_driver.cpp) links directly against the unmodified C++ headers in `engine/serve/` and `engine/runtime/` on Linux x86_64. For `handoff` direct-spill and stage flows, it runs real `StateDisk` background threads on a private temporary folder. For `budget`, `retention`, `compat`, and `stage`, it uses deterministic RAM tracking.

## Conformance replay and code mutants

[traces.itf.jsonl.gz](traces.itf.jsonl.gz) stores 245 traces of `at-sync` (210 random walks and 35 named witnesses, 2,972 states, 2,727 steps, up to 12 steps, seed `0xcafe`).
[replay.py](replay.py) compiles [replay_driver.cpp](replay_driver.cpp) against the unmodified production headers with AddressSanitizer and UndefinedBehaviorSanitizer enabled.
At every step, the driver verifies return status, integer outputs, cached keys, entry flags, shared chunk lifetimes, and `SnapshotMemoryLedger` totals.
It also verifies `MemAvailable`, writer queue bytes, staged and unallocated bytes, tenant-scoped `BatchReadQueue` tags, compatibility verdicts, and frontier lists.

At commit `1b73316106ffbbd78a0feb08565e4d0b84495ac0` on Linux x86_64:

- **ASan + UBSan replay:** All 245 traces (2,972 states, 2,727 steps) pass with 0 leaked allocations and 0 sanitizer errors.
- **Real-header code mutants ([code_mutants.py](code_mutants.py)):** 42 of 42 mutants applied to temporary header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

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
| `hold-drop-tenant` | `batch_conversation_cache.h` | Omit `item.policy.tenant == held_tenant_` in `Held` |
| `admit-drop-resident-guard` | `batch_conversation_cache.h` | Let resident saves evict non-superseded entries in `Admit` |
| `freed-ignore-kept` | `batch_conversation_cache.h` | Ignore `kept` owners when computing `Freed` |
| `spill-superseded-victims` | `batch_conversation_cache.h` | Pass `kSuperseded` and `kCopy` victims to the spill hook |
| `readahead-nospill-drop` | `batch_conversation_cache.h` | Drop `record_read_ahead` in `OnEvicted` when `spill_` is unset |
| `admit-spec-takes-waiting` | `batch_conversation_cache.h` | Let speculative saves evict `kWaiting` and `kProbation` entries |
| `disk-fits-tail-no-replay` | `batch_state_disk.h` | Omit `query.replay` check for generated tails in `DiskStateFits` |
| `disk-fits-tail-exact-prompt` | `batch_state_disk.h` | Allow exact-length tail match without one trailing token |
| `wait-cause-writing` | `batch_state_disk.h` | Map `Reading` plus `"writing"` to `"reader"` instead of `"writer"` |
| `wait-cause-freeing` | `batch_state_disk.h` | Map `Reading` plus `"freeing"` to `"reader"` instead of `"room"` |
| `wait-cause-busy` | `batch_state_disk.h` | Map `None` plus `"busy"` to `"room"` instead of `"writer"` |
| `stageroom-drop-cap` | `batch_state_disk.h` | Drop `kStageCap` bound in `StageRoom` |
| `stageroom-drop-unalloc` | `batch_state_disk.h` | Ignore `unallocated` bytes in `StageRoom` |
| `readroom-no-wait` | `batch_state_disk.h` | Return `Refuse` instead of `Wait` when pending spill bytes help |
| `save-host-avail-drop-unalloc` | `batch_state_disk.h` | Ignore `unallocated` bytes in `SaveHostAvailable` |
| `stage-makeroom-drop-unalloc` | `batch_state_disk.h` | Ignore `unallocated` bytes in `StageMakeRoomAvailable` |
| `queue-nonhead-takes` | `batch_state_disk.h` | Drop `position == 0` check in `BatchReadQueue::MayTake` |
| `readqueue-maytake-drop-tenant` | `batch_state_disk.h` | Drop `point_tenant == reader_tenant` check in `BatchReadQueue::MayTake` |
| `readqueue-tag-drop-tenant` | `batch_state_disk.h` | Drop `t.tenant == tenant` check in `BatchReadQueue::TagOf` |
| `disk-keeps-rope-drop` | `batch_state_disk.h` | Allow YaRN tenants through `DiskKeepsRope` |
| `direct-refusal-policy` | `batch_state_disk.h` | Admit `"policy"` refusals in `BatchDiskTier::DirectRefusal` |
| `direct-skip-short-check` | `batch_state_disk.h` | Skip `MinTokens()` check in `BatchDiskTier::SpillDirect` |
| `prefix-find-skip-tenant` | `conversation_cache.h` | Drop the policy check in `PrefixCache::SameGroup`, so a find can cross tenants |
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
