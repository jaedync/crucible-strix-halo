# Formal record: Hy4.1-flash unified paged KV pool

This folder holds a Quint model and a C++ conformance suite for the Hy4.1-flash unified paged KV pool.
The model is `hy41PagedKv.qnt`.
It covers the 12-source storage binding, page tables, reference counts, prefix sharing, turn checkpoints, multimodal image boundaries, tenant isolation, SSD spill and reload, dynamic segment resize, and LIFO preemption.
TLC checks every reachable order of events inside the bounds of each configuration.
A C++ harness replays the model traces on the real C++ headers under ASan and UBSan.

**State:** The model matches commit `cdc765a` (#477), including fixes H1, H1b, M1, H2, and H3/H3b.
Checked on 2026-12-26 with Quint 0.33.1 and TLC (CPU-only).

| File | Content |
| --- | --- |
| `hy41PagedKv.qnt`, `fv.json` | The Quint model, its checks, its defects, its model mutants, and its covered source files |
| `traces.itf.jsonl.gz` | Conformance traces generated from `traces-base` (random runs and witnesses) |
| `replay.py`, `conformance.cpp` | Compiles and replays all traces against the real C++ headers under ASan and UBSan |
| `code_mutants.py` | Applies single-guard mutations to a copy of `engine/` and verifies every mutant fails |
| `engine_rules_probe.cpp` | Checks the layout, page-ID encoding, image-digest, and tenant-hash rules against the real headers |

## Target choice and promise

**Promise:** Each Hy4.1-flash request reads only KV rows and turn checkpoints that belong to its own prompt, image spans, exact-mode identity, policy, and tenant.
This promise holds across prefix sharing, forks, decode growth, LIFO pauses, segment resize, SSD spill, disk corruption, and storage faults.
Every physical page and host checkpoint returns to its budget after its last use.

**Harm:** A broken promise leaks another tenant's KV rows with zero error, points a device page table at a freed segment, drops a live checkpoint or page from the pool, or pauses healthy peers for a sequence that can never fit.

**Why this target beats the next two candidates:**

1. `engine/ffi/hy4flash_paged_kv.h` + `engine/runtime/paged_kv_coordinator.h` (chosen): Crosses five coupled state machines (slot bindings, refcounted prefix tree, grid and off-grid checkpoint budgets, async SSD spill/reload, and LIFO preemption). Shipped in v0.59.0 with zero TLC verification.
2. `engine/layers/engram_prefetch.h`: Single-producer lock-free worker barrier with a small generation counter protocol, already exercised under ThreadSanitizer in `tests/hy4flash/test_hy4flash_engram_prefetch.cc` (passes).
3. `engine/layers/engram_row_cache.h`: 77-line striped mutex hash table with fixed 4-way round-robin replacement and no cross-subsystem state.

**Why Quint + TLC:** The risks are event-order bugs across admission, spill completion, FIFO wakeups, eviction, shrink relocation, and upload faults.
TLC explores every reachable interleaving within bounds and produces shortest counterexamples.
`quint run --mbt` exports ITF traces that replay step by step against the real C++ headers.

## Properties

| Property | Meaning |
| --- | --- |
| `tenantIsolation` | No slot or restored checkpoint reads pages or state from a different effective tenant, policy, exact mode, bypass nonce, or image digest |
| `pageConservation` | `Free + Active + ColdCached + Spilling == allocSegs * PAGES_PER_SEG <= MAX_PAGES`, and storage/table segment sets agree |
| `refcountExact` | Each physical page `active_ref` equals the exact number of active references to that page |
| `noUseAfterFree` | No active slot pool table or device page table points to a non-Active page or an unallocated segment |
| `bindingMatchesPageTable` | Host shadow cache `b.gpu_ids` always matches device `b.device.page_ids`, and bound slots match `EncodeHy4FlashGpuPageId` plus overflow sentinels |
| `privatePartialTail` | Partial tail pages are never indexed in the prefix tree, and decode never writes a shared tail |
| `noUnwrittenCanonicalPage` | Every canonicalized tree page holds 64 written rows of its own tenant and prompt, and `canonBlocks <= writtenTokens / 64` |
| `checkpointSoundness` | Grid and off-grid checkpoints stay inside host budgets, sit only at image-safe offsets, and match their written content |
| `spillAndRetiringSound` | Every `Spilling` page has a pending write, no page allocates from `retiringSeg`, and `retiringSeg` can always finalize |
| `treeAndEvictionSound` | Prefix tree links and `probation`/`protected` cold-leaf lists agree; only cold leaves evict |
| `lifoPauseOrderValid` | Preemption selects the newest active slot, never pauses peers for a sequence that exceeds `MaxTotalPages`, and never gives `SingleSessionCeiling` while a fittable pause exists |

All 11 properties are safety invariants. The model checks safety only, without temporal fairness rules.

## Findings and fixes in #477

All findings below reproduced as failing ASan+UBSan C++ unit tests before fixing, and each `defect-*` check fails TLC when its `FIX_*` switch is set to `false`.

### H1 and H1b: Stale prefix match and shared pages on unmatched admit (`engine/runtime/paged_kv_coordinator.h`, `engine/ffi/hy4flash_paged_kv.h`)

1. Tenant 1 caches full block `B0` and an off-grid tail checkpoint `E` at token 66 (or 2-block prefix `B0 -> B1` where slot 0 pins `B0` active and `B1` is cold protected with a checkpoint at 128 or 130 tokens).
2. Tenant 2 fills remaining pages and starts async SSD spills; a queued Tenant 2 request sits in `FifoAdmissionController`.
3. Tenant 1 calls `OpenSequence`. `Find` matches the prefix, and `AdmitAndBind` enters `WaitForAdmissionSpills`.
4. `DrainSpillCompletions` completes spill 1 and calls `TryAdmitFront`, which admits the queued Tenant 2 request and evicts `B0` (or `B1` while `B0` stays active on slot 0).
5. Without H1, `AdmitAndBind` reuses the stale `plan` and restores `E` over Tenant 2 KV bytes (or throws `std::logic_error` for a missing grid checkpoint). Without H1b, resetting `matched = 0` after `pool_.OpenSequence` pinned `B0` (or after `restore_checkpoint()` returned `false`) leaves shared canonical `B0` bound with `written_tokens = 0`, so prefill from token 0 writes directly into slot 0's live shared page.

**Fix:** Recompute `plan` in a `while` loop around `WaitForAdmissionSpills` under one shared `steady_clock` deadline (M1). Before `open()` (both initially and after recomputing `plan`), if `plan.matched_nodes.size() < matched / kKvPageTokens`, set `matched = 0` and call `pool_.TruncatePrefixPlan(plan, 0, prompt_ids.size())`. If `restore_checkpoint()` returns `false` while `admit.matched_prefix_pages > 0`, release `seq_id` with `keep_in_cache = true`, detach the slot, set `matched = 0`, and reopen cleanly with private pages (or return `kv_pool_busy`).
**Checks:** `defect-h1-admit-stale-match`, `defect-h1b-partial-prefix-shared`, `admit-wait`, `admit-partial`, `TestAdmitWaitEvictsMatchedPrefix`, `TestAdmitPartialPrefixEvictionAndRestoreFalse`, `TestRestoreFalseTightPoolRefusesCleanly`, `TestPartialPrefixEvictionOpensPrivate`, `TestAdmissionWaitTotalDeadline`, and `code_mutants.py`.

### H2: Useless LIFO peer pause past `MaxTotalPages` (`engine/runtime/paged_kv_coordinator.h`)

1. Sequence 1 (older) holds pages at or near `pool_.MaxTotalPages()`, while Sequence 2 (newer) is also active.
2. Sequence 1 calls `EnsureCapacityForStep` or `CommitDecodeTokens` with a token delta whose `final_pages > pool_.MaxTotalPages()`.
3. Neither method checks `MaxTotalPages()` before calling `AtCeiling`.
4. `AtCeiling` pauses Sequence 2 (and every other newer peer), then returns `SingleSessionCeiling` anyway.

**Fix:** Check `KvPagePool::PagesForTokens(cur_tokens + delta) > pool_.MaxTotalPages()` before `AtCeiling` in both `EnsureCapacityForStep` and `CommitDecodeTokens`, returning `SingleSessionCeiling` immediately while keeping OOM self-pause when the pool can still expand.
**Checks:** `defect-h2-lifo-useless-pause`, `lifo-cap`, `TestNoUselessPausePastMaxPool`, `TestMaxPoolCeilingSkipsPeerPause`, `code_mutants.py` (`coord-ensure-drop-max-pool-cap`, `coord-commit-drop-max-pool-cap`).

### H3 and H3b: Non-atomic host shadow cache in `BindSlotPages` and `SetSegment` (`engine/ffi/hy4flash_paged_kv.h`)

1. `Hy4FlashPagedStorage::BindSlotPages` updates `b.gpu_ids[i]` and `b.used` in place before validating all `Gpu(pages[i])` IDs and before `Upload` completes.
2. When `Gpu(pages[i])` throws or `Upload` throws (for example during `ShrinkTailSegmentNow` -> `RebindSequences`), `b.gpu_ids` holds the new IDs while device `b.device.page_ids` still holds the old IDs.
3. A retry of `BindSlotPages` sees `b.gpu_ids[i] == id`, skips `Upload`, and leaves the device page table pointing at the overflow sentinel or a retiring segment about to be freed.
4. Similarly, `SetSegment` mutates `host_.kv`/`host_.index` before `Upload(tables_, ...)`, so a failed upload during `FreeSegment` makes `HasSegment(id)` false while the segment remains allocated.

**Fix:** Stage encoded page IDs in `BindSlotPages`, call `Upload` first, and commit `b.gpu_ids` and `b.used` only after `Upload` returns. In `SetSegment`, restore previous `host_` pointers on exception before rethrowing.
**Checks:** `defect-h3-bind-diff-poison`, `defect-h3b-set-segment-poison`, `faults`, `TestBindAtomicityAndTableSafety`, `code_mutants.py` (`hy4-bind-mutate-before-upload`, `hy4-set-segment-no-rollback`).

## Bounds and scope

- Exact code constants: `PAGE_TOKENS = 64`, `SEG_SHIFT = 1024`, `OVERFLOW_SEG = 256`, multimodal image span `[60, 65)` straddling the 64-token block boundary.
- The model uses 2 slots and normalized checkpoint budgets.
- The base configurations use 1 to 2 segments with 1 to 4 pages per segment (4 pages maximum). Prompts contain 64 to 192 tokens.
- `admit-partial` uses 1 segment with 6 pages and prompts of 130 or 256 tokens.
- What the model leaves out:
  - GPU HIP stream ordering and async kernel execution (`Hy4FlashGpuPagedStorage::Synchronize` is modeled as a synchronous barrier; HIP kernels are outside CPU scope).
  - Real NVMe filesystem syscalls, sibling directory locks, and write-wear ledgers (covered by `tests/formal/state-spill/`).
  - Wall-clock pressure backoff timers and `ExpireColdPages` idle timers (expand, shrink, and OOM transitions fire nondeterministically).
  - `RuntimeSession` speculative draft proposal and verification arithmetic (covered by host unit tests in `tests/hy4flash/test_hy4flash_paged_kv.cc`).

## Results

All 27 TLC checks in `fv.json` gave the expected results for #477 (Quint 0.33.1, TLC with 4 workers).
Every safety invariant is broken by at least one model mutant or defect check.

| Check | Expected | Result | Distinct states | Depth | Time (s) |
| --- | --- | --- | ---: | ---: | ---: |
| `core` | pass | pass | 57448 | 21 | 25.2 |
| `admit-wait` | pass | pass | 25172 | 21 | 22.3 |
| `admit-partial` | pass | pass | 431429 | 25 | 69.1 |
| `lifo-cap` | pass | pass | 20092 | 18 | 24.0 |
| `faults` | pass | pass | 92078 | 20 | 35.5 |
| `spill-reload` | pass | pass | 35346 | 22 | 23.3 |
| `ckpt-cap` | pass | pass | 26706 | 19 | 23.7 |
| `defect-h1-admit-stale-match` | violates `tenantIsolation` | violates `tenantIsolation` | 2270 | 12 | 20.8 |
| `defect-h1b-partial-prefix-shared` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 975 | 12 | 22.1 |
| `defect-h2-lifo-useless-pause` | violates `lifoPauseOrderValid` | violates `lifoPauseOrderValid` | 322 | 8 | 23.1 |
| `defect-h3-bind-diff-poison` | violates `bindingMatchesPageTable` | violates `bindingMatchesPageTable` | 328 | 8 | 26.6 |
| `defect-h3b-set-segment-poison` | violates `pageConservation` | violates `pageConservation` | 33 | 6 | 26.1 |
| `mutant-drop-tenant-check` | violates `tenantIsolation` | violates `tenantIsolation` | 228 | 8 | 25.8 |
| `mutant-drop-policy-in-tenant` | violates `tenantIsolation` | violates `tenantIsolation` | 248 | 9 | 23.2 |
| `mutant-drop-alloc-seg-sync` | violates `pageConservation` | violates `pageConservation` | 4 | 3 | 21.0 |
| `mutant-fork-drop-ref-inc` | violates `refcountExact` | violates `refcountExact` | 126 | 7 | 20.9 |
| `mutant-shrink-skip-rebind` | violates `noUseAfterFree` | violates `noUseAfterFree` | 355 | 8 | 26.1 |
| `mutant-decode-skip-rebind` | violates `bindingMatchesPageTable` | violates `bindingMatchesPageTable` | 36 | 6 | 25.4 |
| `mutant-decode-skip-make-tail-private` | violates `privatePartialTail` | violates `privatePartialTail` | 94 | 7 | 26.1 |
| `mutant-canon-unwritten-blocks` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 112 | 8 | 19.3 |
| `mutant-drop-image-safe-guard` | violates `checkpointSoundness` | violates `checkpointSoundness` | 203 | 8 | 22.1 |
| `mutant-drop-ckpt-budget-evict` | violates `checkpointSoundness` | violates `checkpointSoundness` | 8848 | 13 | 21.5 |
| `mutant-spill-read-fail-leaks-page` | violates `spillAndRetiringSound` | violates `spillAndRetiringSound` | 153 | 7 | 21.3 |
| `mutant-drop-child-detach` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 427 | 8 | 21.1 |
| `mutant-lifo-pick-oldest` | violates `lifoPauseOrderValid` | violates `lifoPauseOrderValid` | 31 | 6 | 27.7 |
| `mutant-corrupt-kvp-accepted` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 1422 | 11 | 27.4 |
| `traces-base` | violates `witnessRestoredGrid` | violates `witnessRestoredGrid` | 24307 | 7 | 34.5 |

- **Conformance replay (`replay.py`, ASan+UBSan):** 165 ITF traces (150 random runs and 15 witness traces, 5527 steps total) plus 8 direct guard suites all matched the real C++ headers, including per-step canonical block checks (`SequenceBlockKey`).
- **Code mutants (`code_mutants.py`):** 21 of 21 single-guard C++ mutations across `hy4flash_paged_kv.h`, `paged_kv_coordinator.h`, `kv_segment_controller.h`, `kv_page_pool.h`, and `kv_spill_policy.h` failed as expected (100% caught, zero survivors).
- **Platform rules (`engine_rules_probe.cpp`, ASan+UBSan):** All layout, GPU page-ID encoding, image-digest, and tenant-hash checks passed against the real C++ headers.
- **Model drift (`fv.mjs drift`):** In sync with commit `cdc765a`.

## How to run

`fv.mjs` is the script of the `formal-verification` skill.

```bash
node <skill>/scripts/fv.mjs check tests/formal/hy41-paged-kv/fv.json
python3 tests/formal/hy41-paged-kv/replay.py
python3 tests/formal/hy41-paged-kv/code_mutants.py
g++ -std=c++20 -O2 -UNDEBUG -fsanitize=address,undefined -pthread tests/formal/hy41-paged-kv/engine_rules_probe.cpp -o /tmp/hy41_probe && /tmp/hy41_probe
```

Run only one `fv.mjs` command at a time on a machine because Quint's Apalache compiler binds local port `8822`.
