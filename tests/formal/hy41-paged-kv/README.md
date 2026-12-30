# Formal record: Hy4.1-flash unified paged KV pool

Parent: [tests/formal/README.md](../README.md).

This folder holds a Quint model and a C++ conformance suite for the Hy4.1-flash unified paged KV pool.
The model is `hy41PagedKv.qnt`.
It covers 12-source storage binding, page tables, reference counts, prefix sharing, turn checkpoints, and multimodal image boundaries.
It also models tenant isolation, SSD spill and reload, dynamic segment resize, cold-page eviction order, and LIFO preemption.
In addition, it models `HostCheckpointStore`, which Hy4.1, DeepSeek-V4.1, GLM-5.3, and NemoChonk share for checkpoints.
That part checks the shared byte budget, eviction order, and links between checkpoints.
TLC checks every reachable order of events inside the bounds of each configuration.
A C++ harness replays the model traces on the real C++ headers under ASan and UBSan.

**State:** The model follows `syncCommit` in `fv.json`. The earlier review covered `e4dc421` (including `#297`, `#375`, `#477`, `#491`, `#523`, `#590`, and `#597`). `#590` and `#597` added in-flight upgrade ticket tracking and exception-safe `CompleteSpills` while preserving all modeled invariants.
Checked on 2026-12-27 and 2026-12-28 with Quint 0.33.1 and TLC (CPU-only).
Only a part of the TLC checks ran on this model. The table in Results names the model of each run.
#492 limits how often memory pressure shrinks the pool. The model lets a shrink occur at any time, so its rules stay the same.

| File | Content |
| --- | --- |
| `hy41PagedKv.qnt`, `fv.json` | The Quint model, its checks, its defects, its model mutants, and its covered source files |
| `traces.itf.jsonl.gz` | Conformance traces generated from `traces-base` (random runs and witnesses) |
| `check_traces.py` | Makes the traces again and checks every safety invariant on each of their states |
| `replay.py`, `conformance.cpp` | Compiles and replays all traces against the real C++ headers under ASan and UBSan |
| `store_guards.h` | Direct checks of the checkpoint store for cases that the traces seldom reach |
| `code_mutants.py` | Applies single-guard mutations to a copy of `engine/` and verifies every mutant fails |
| `engine_rules_probe.cpp` | Checks the layout, page-ID encoding, image-digest, and tenant-hash rules against the real headers |

## Target choice and promise

**Promise:** Each Hy4.1-flash request reads only KV rows and turn checkpoints that belong to its own prompt, image spans, exact-mode identity, policy, and tenant.
This promise holds across prefix sharing, forks, decode growth, LIFO pauses, segment resize, SSD spill, disk corruption, and storage faults.
Every physical page and host checkpoint returns to its budget after its last use.
When the checkpoint store is full, the checkpoint that costs least to lose leaves first.
An idle contraction of the pool takes no cached page that a request can resume from. A contraction under memory pressure takes only the pages that have no room, and the least recently used conversation first.

**Harm:** A broken promise leaks another tenant's KV rows with zero error or points a device page table at a freed segment.
It can also drop a live checkpoint or page, or pause healthy peers for a sequence that can never fit.

**Why this target beats the next two candidates:**

1. `engine/ffi/hy4flash_paged_kv.h` + `engine/runtime/paged_kv_coordinator.h` (chosen): Crosses five coupled state machines (slot bindings, refcounted prefix tree, checkpoint budgets, async SSD spill/reload, and LIFO preemption). Shipped in v0.59.0 with zero TLC verification.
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
| `checkpointSoundness` | Grid and off-grid checkpoints stay inside the shared budget, sit only at image-safe offsets, and match their written content. The page of a payload has the key of its text |
| `budgetIsShared` | A checkpoint leaves only when the new one does not fit in the whole budget. A small budget still holds four grid payloads or two tails |
| `cheapestCheckpointLeaves` | The checkpoint that leaves is one that no request can reach, or the one that costs least. Of equal ones, the oldest use leaves |
| `keptCheckpointsStay` | A pinned payload and a protected tail stay while the store makes room |
| `resumeCountsAsUse` | A resume makes its checkpoint the last used one |
| `storedLinksLive` | Each stored link names a checkpoint that is in the store, in an earlier place of the same text |
| `ranksFollowTexts` | The link that the store finds in the page tree is the nearest earlier checkpoint of the same text. While the page of a tail is on the disk, a save gives the tail no new link. When the checkpoint that it links to leaves, the tail takes over the link of that checkpoint |
| `spillAndRetiringSound` | Every `Spilling` page has a pending write, no page allocates from `retiringSeg`, and `retiringSeg` can always finalize |
| `treeAndEvictionSound` | Prefix tree links and `probation`/`protected` cold-leaf lists agree; only cold leaves evict. Each list is in the order of last use. After a release, a reload or a resume, the pages of that text have the newest use. A cold page is at least as new as the pages after it, and it is expired only when they are |
| `idleKeepsUsablePages` | An idle contraction evicts only pages that are over the age limit, or that no stored checkpoint can reach |
| `pressureEvictsDeficit` | A contraction for pressure or on request, without a disk write, evicts exactly the usable pages that have no room elsewhere. No kept page has an older use, proven or not |
| `strandedStaysUnreachable` | No request can resume from a checkpoint at or after a page that the scan marked as stranded, in RAM or on the disk |
| `lifoPauseOrderValid` | Preemption selects the newest active slot, never pauses peers for a sequence that exceeds `MaxTotalPages`, and never gives `SingleSessionCeiling` while a fittable pause exists |

All 20 properties are safety invariants. The model checks safety only, without temporal fairness rules.

## The checkpoint store

`host_checkpoint_store.h` ranks grid payloads and tails together.
The cost of a checkpoint is the number of tokens that only it saves, for each byte, divided by its age.
The age is the number of saves since its last use, plus two.
A checkpoint far before the end of its text costs less: at 2048 tokens before the end it costs half.

- The model has the steps of the code: `Collect`, `LinkToNearest`, `LinkWithoutPages`, `MeasureEnds`, `Rank`, `EvictFor`, `PassLinkOn` and `EndSave`. It compares costs as whole numbers.
- `cheapestCheckpointLeaves` and `ranksFollowTexts` do not use these steps. They read the full text of each checkpoint and find the nearest earlier one by tokens. A wrong tree walk therefore breaks them. A tail whose page sits on disk needs one more rule. When its linked checkpoint leaves, the tail inherits that checkpoint's link. The two properties find this link in the texts too (`knownBefore`). They read the stored link only to know that the checkpoint that leaves is the one that the tail links to.
- The action `storeOptional` makes the call of DeepSeek-V4.1 with pinned payloads and a protected tail (`deepseekv41_paged_kv.h:550-564`).
- `ckpt-cap` and `ckpt-disk-tail` give a grid payload a floor of two payloads in place of four. With the floor of the code, two pinned payloads always leave room, so the store would refuse no optional payload in the model. `store_guards.h` checks the refusal with the floor of the code.
- The checks use two bytes for a grid payload and three for a tail, because TLC has 32-bit numbers. The traces use the byte counts of the code.

### Pages after an image

A page key of the code has the hash of all blocks before the page, with their images (`kv_page_pool_types.h:206-219`).
Two texts can have equal tokens in their third page, and only one of them has an image in the first.
The key of the model has `prefixImg` for this, so the pages, payloads and disk files of these texts stay apart.
`ckpt-image` checks two such texts with a payload from `storeOptional`. `reach-images-one-block` shows that it reaches both texts at the same time, one in the tree and one on the disk. `mutant-key-without-ancestors` and `mutant-payload-image-of-block` show what each part prevents.
The committed traces do not reach both texts at the same time, so guard 3e of `conformance.cpp` checks them on the code. It opens one text without an image and two texts with different images.
The replay stops when one key of the model names two pages of the code. It also stops when a step names a page or a file that the code does not have.

### Issue #375 and the review of #491

Before #491, a full store evicted from whichever checkpoint kind held more than half of the budget.
Within that kind, the oldest use left first.
`defect-375-split-lru` puts that order back into the model: a checkpoint leaves although another one costs less.
`mutant-half-budget` gives each save only half of the budget, so a checkpoint leaves while the store has room.
The review of #491 found that a tail lost its link while its page sat on disk.
As a result, the store counted all its tokens as saved.
`defect-no-disk-link` and `defect-no-disk-link-eviction` show the wrong link and the wrong victim.
`defect-no-link-pass` shows a link to a checkpoint that left.

## Eviction of cold pages

Issues #297 and #375 changed which cold pages leave the pool, and when.

- **Use stamps.** Each released sequence gives one stamp to all its pages. Each list of cold leaves is in the order of this stamp, so a full pool takes one conversation from its last page back. A reload and a resume give the newest stamp to the whole prefix.
- **Two lists.** An allocation takes the leaves that no second prompt used before the proven ones. A contraction takes the older use of both lists, and the unproven leaf when the uses are equal.
- **Stranded pages.** A request resumes only from a stored checkpoint. Without a disk, a scan marks the cold pages that have no stored checkpoint at or after them. They expire at once and go first in the eviction order. A stranded page that expired by age goes there too. The scan does not run while a tail does not know its page.
- **Idle contraction.** It moves the usable cold pages of the last segment into free pages of the other segments. It starts only when each kept page has room, and it evicts only expired pages.
- **Pressure contraction.** It moves the cold pages too. When the other segments have too few free pages, it evicts expired pages first, and then the oldest use of the whole pool.
- With a disk write, a contraction still sends each cold page of the last segment to the disk. No timer and no pressure step asks for this.

The model has the steps of the code: `insertByUse`, `restartUse`, `restartColdAge`, `expireStranded`, `canIdleShrinkTail`, `makeRoomForTail` and `relocateColdPage`.
The new properties do not use these steps. `resumesThrough` reads the texts of the checkpoints and not the tree. `noteShrinkRules` counts the pages before and after a contraction.
The model compares the ranks of the stamps, because the code compares only their order. The replay compares the same ranks, both lists, the expired pages and the tiers after each step. It also reads the first and the last row of each page in the tree.

`defect-297-evicts-last-segment` puts the old contraction back, and `defect-375-leaf-order` puts the old order of the leaves back.
`mutant-contraction-unproven-first` and `mutant-stranded-skips-aged` put back two rules that a review of the change found wrong:

1. A contraction took unproven leaves first. The last turn of a conversation is unproven while earlier turns are proven. That rule evicted a newer conversation's last turn before an older conversation.
2. The scan for stranded pages skipped pages expired by age. A stranded page then got an older use than the expired page after it. Pool `CheckInvariants` then failed in the replay (`kv_page_pool_invariants.h:197`).

## Findings and fixes in #477

All findings below reproduced as failing ASan+UBSan C++ unit tests before fixing.
Each `defect-*` check fails TLC when its `FIX_*` switch is set to `false`.

### H1 and H1b: Stale prefix match and shared pages on unmatched admit (`engine/runtime/paged_kv_coordinator.h`, `engine/ffi/hy4flash_paged_kv.h`)

1. Tenant 1 caches full block `B0` and off-grid tail checkpoint `E` at token 66. In the 2-block variant, slot 0 pins `B0` active. Block `B1` stays cold protected with a checkpoint at 128 or 130 tokens.
2. Tenant 2 fills remaining pages and starts async SSD spills; a queued Tenant 2 request sits in `FifoAdmissionController`.
3. Tenant 1 calls `OpenSequence`. `Find` matches the prefix, and `AdmitAndBind` enters `WaitForAdmissionSpills`.
4. `DrainSpillCompletions` completes spill 1 and calls `TryAdmitFront`. That admits the queued Tenant 2 request and evicts `B0` (or `B1` while `B0` stays active on slot 0).
5. Without H1, `AdmitAndBind` reuses the stale `plan` and restores `E` over Tenant 2 KV bytes. For a missing grid checkpoint, it throws `std::logic_error`. Without H1b, resetting `matched = 0` after `pool_.OpenSequence` pins `B0` or `restore_checkpoint()` returns `false` keeps `B0` bound. Prefill from token 0 then writes directly into slot 0's live shared page with `written_tokens = 0`.

**Fix:** Recompute `plan` in a `while` loop around `WaitForAdmissionSpills` under one shared `steady_clock` deadline (M1). Before `open()` (both initially and after recomputing `plan`), if `plan.matched_nodes.size() < matched / kKvPageTokens`, set `matched = 0` and call `pool_.TruncatePrefixPlan(plan, 0, prompt_ids.size())`. If `restore_checkpoint()` returns `false` while `admit.matched_prefix_pages > 0`, release `seq_id` with `keep_in_cache = true` and detach the slot. Then set `matched = 0` and reopen cleanly with private pages (or return `kv_pool_busy`).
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
2. When `Gpu(pages[i])` or `Upload` throws (such as during `ShrinkTailSegmentNow` -> `RebindSequences`), `b.gpu_ids` holds the new IDs. Device `b.device.page_ids` still holds the old IDs.
3. A retry of `BindSlotPages` sees `b.gpu_ids[i] == id` and skips `Upload`. The device page table then points at the overflow sentinel or a retiring segment about to be freed.
4. Similarly, `SetSegment` mutates `host_.kv`/`host_.index` before `Upload(tables_, ...)`, so a failed upload during `FreeSegment` makes `HasSegment(id)` false while the segment remains allocated.

**Fix:** Stage encoded page IDs in `BindSlotPages`, call `Upload` first, and commit `b.gpu_ids` and `b.used` only after `Upload` returns. In `SetSegment`, restore previous `host_` pointers on exception before rethrowing.
**Checks:** `defect-h3-bind-diff-poison`, `defect-h3b-set-segment-poison`, `faults`, `TestBindAtomicityAndTableSafety`, `code_mutants.py` (`hy4-bind-mutate-before-upload`, `hy4-set-segment-no-rollback`).

## Bounds and scope

- Exact code constants: `PAGE_TOKENS = 64`, `SEG_SHIFT = 1024`, `OVERFLOW_SEG = 256`, multimodal image span `[60, 65)` straddling the 64-token block boundary.
- The model uses 2 slots. `ckpt-cap`, `ckpt-cost`, `ckpt-disk`, `ckpt-disk-tail` and `ckpt-image` have small checkpoint budgets; the other checks have a budget that holds each checkpoint.
- `ckpt-cost` and `ckpt-disk` use two prompts of 130 tokens that share their first block. `ckpt-cost` has checkpoints at 64, 66, 128 and 130 tokens, and `ckpt-disk` at 64, 128 and 130. `ckpt-disk-tail` uses one prompt, the disk, and all four places.
- `ckpt-image` uses two prompts of 194 tokens, one with an image and one without. It has checkpoints at 128, 192 and 194 tokens, one optional payload, and the disk. The model has one image, and `engine_rules_probe.cpp` and guard 3e compare different images on the code.
- The base configurations use 1 to 2 segments with 1 to 6 pages per segment (6 pages maximum). Prompts contain 64 to 192 tokens.
- `admit-partial` uses 1 segment with 6 pages and prompts of 130 or 256 tokens.
- `idle-shrink` uses one slot, no disk, and 2 segments with 2 pages each. It runs up to 3 requests of 66 or 128 tokens across two texts that share their first block. `idle-shrink-two` uses the same setup with 2 requests. `idle-shrink-tenants` uses 2 requests from two tenants with one text, forming two trees. `mutant-expired-pages-last` requires this layout. Under `idle-shrink-two`, that mutant breaks no property across all 62,015 states. Under pressure, expired pages also hold the oldest uses. With one tree, no usable page in the last segment meets a pool with only expired pages before it.
- The traces use up to 3 segments with 2 pages each, up to 8 requests, and a disk or none. They test three budgets: 512 MiB, zero (floors only), and three grid payloads plus two two-row tails. A small-budget trace uses one tenant without images so checkpoints share texts and compete.
- What the model leaves out:
  - GPU HIP stream ordering and async kernel execution (`Hy4FlashGpuPagedStorage::Synchronize` is modeled as a synchronous barrier; HIP kernels are outside CPU scope).
  - Real NVMe filesystem syscalls, sibling directory locks, and write-wear ledgers (covered by [tests/formal/state-spill/README.md](../state-spill/README.md)).
  - `RechargeOffGrid` (DeepSeek-V4.1, covered by `tests/paged_kv_coordinator_test.cpp`) and the reuse of checkpoint buffers (NemoChonk, covered by `tests/nemochonk/test_session.cc`).
  - The rounding of the checkpoint cost. The model compares whole numbers and the code compares doubles. In the bounds of the model both give the same order. For two equal costs with different divisors, the doubles can differ in the last bit, and then the newer checkpoint can leave.
  - The order in which a shrink evicts the branches of an expired fork, or of a cold fork that goes to the disk. The code starts with the last added child (`kv_page_pool_segments.h:235-246`), and the model takes the deepest pages first. The order changes only which free page comes next.
  - The stack depth. `EvictColdSubtree` is a loop because a chain can have thousands of pages. The chains of the model have at most three.
  - A mutant for two equal uses in the two lists of cold leaves. The model has the rule of the code (`kv_page_pool.h:1086-1090`), but no check depends on it.
  - A scan while a tail does not know its page (`host_checkpoint_store.h:156`). The model has the rule, but no configuration, no trace and no guard reaches it, and no mutant tests it.
  - Wall-clock timers: the pressure backoff, the time between two pressure shrinks (#492), the idle delay, and the one second between two scans. Expand, shrink, scan and OOM transitions fire nondeterministically.
  - The seconds of the age limit. Each step of `ExpireColdPages` expires cold pages up to one use stamp. A page with an older stamp has stayed cold longer.
  - A copy that fails while a contraction moves pages. The Hy4.1 session then refuses all later work (`hy4flash_backend.h:529`).
  - `RuntimeSession` speculative draft proposal and verification arithmetic (covered by host unit tests in `tests/hy4flash/test_hy4flash_paged_kv.cc`).

## Results

`fv.json` has 78 checks: 14 `pass` checks, 11 `defect-*` checks, 51 `mutant-*` checks, `reach-images-one-block`, and `traces-base`.
Each check that ran gave the expected result (Quint 0.33.1 and TLC). Not all of them ran on the model in this folder. The last column names the model of the run:

- `7810208` (3 checks): the model in this folder.
- `1b4fcaa` (27 checks): the model in this folder. That is the commit of #523 on its branch, before the squash. The covered files are the same in both.
- `now` (4 checks): the model in this folder, but without its last rule: no scan while a tail does not know its page. That rule passed only the type check.
- `first` (3 checks): the model with #297 and #375, before the two rules that the review changed.
- `b7698da` (40 checks): the model before #297 and #375. These checks did not run again.
- No model (1 check): the check ran for 1,164 s without a result.

Every safety invariant was broken by at least one model mutant or defect check that ran.

| Check | Expected | Result | Distinct states | Depth | Time (s) | Model |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `core` | pass | pass | 67320 | 21 | 235.0 | `b7698da` |
| `admit-wait` | pass | pass | 25474 | 21 | 94.4 | `b7698da` |
| `admit-partial` | pass | pass | 626106 | 25 | 417.9 | `b7698da` |
| `lifo-cap` | pass | pass | 22088 | 18 | 218.5 | `b7698da` |
| `faults` | pass | pass | 93215 | 20 | 570.5 | first |
| `spill-reload` | pass | pass | 36679 | 22 | 299.1 | first |
| `ckpt-cap` | pass | pass | 295190 | 21 | 410.4 | `b7698da` |
| `ckpt-cost` | pass | pass | 279657 | 36 | 630.7 | `b7698da` |
| `ckpt-disk` | pass | pass | 496804 | 28 | 432.7 | `b7698da` |
| `ckpt-disk-tail` | pass | pass | 137149 | 33 | 251.5 | `b7698da` |
| `ckpt-image` | pass | pass | 693863 | 23 | 677.2 | `b7698da` |
| `idle-shrink` | pass | did not run | - | - | - | - |
| `idle-shrink-two` | pass | pass | 62015 | 19 | 203.3 | `7810208` |
| `idle-shrink-tenants` | pass | pass | 103411 | 22 | 350.4 | `7810208` |
| `defect-h1-admit-stale-match` | violates `tenantIsolation` | violates `tenantIsolation` | 785 | 7 | 146.6 | `1b4fcaa` |
| `defect-h1b-partial-prefix-shared` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 673 | 7 | 143.8 | `1b4fcaa` |
| `defect-h2-lifo-useless-pause` | violates `lifoPauseOrderValid` | violates `lifoPauseOrderValid` | 170 | 5 | 126.3 | `1b4fcaa` |
| `defect-h3-bind-diff-poison` | violates `bindingMatchesPageTable` | violates `bindingMatchesPageTable` | 146 | 5 | 129.1 | `1b4fcaa` |
| `defect-h3b-set-segment-poison` | violates `pageConservation` | violates `pageConservation` | 17 | 3 | 135.6 | `1b4fcaa` |
| `defect-375-split-lru` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 1778 | 10 | 140.0 | `1b4fcaa` |
| `defect-no-link-pass` | violates `storedLinksLive` | violates `storedLinksLive` | 548 | 8 | 114.2 | `1b4fcaa` |
| `defect-no-disk-link` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 451 | 8 | 114.2 | `1b4fcaa` |
| `defect-no-disk-link-eviction` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 6484 | 11 | 147.0 | `1b4fcaa` |
| `defect-297-evicts-last-segment` | violates `pressureEvictsDeficit` | violates `pressureEvictsDeficit` | 1832 | 8 | 122.7 | `1b4fcaa` |
| `defect-375-leaf-order` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 7099 | 9 | 160.9 | `1b4fcaa` |
| `mutant-drop-tenant-check` | violates `tenantIsolation` | violates `tenantIsolation` | 95 | 5 | 118.5 | `1b4fcaa` |
| `mutant-drop-policy-in-tenant` | violates `tenantIsolation` | violates `tenantIsolation` | 95 | 5 | 130.0 | `1b4fcaa` |
| `mutant-drop-alloc-seg-sync` | violates `pageConservation` | violates `pageConservation` | 3 | 2 | 126.6 | `1b4fcaa` |
| `mutant-fork-drop-ref-inc` | violates `refcountExact` | violates `refcountExact` | 36 | 4 | 116.4 | `1b4fcaa` |
| `mutant-shrink-skip-rebind` | violates `noUseAfterFree` | violates `noUseAfterFree` | 144 | 5 | 108.8 | `1b4fcaa` |
| `mutant-decode-skip-rebind` | violates `bindingMatchesPageTable` | violates `bindingMatchesPageTable` | 30 | 4 | 108.7 | `1b4fcaa` |
| `mutant-decode-skip-make-tail-private` | violates `privatePartialTail` | violates `privatePartialTail` | 129 | 5 | 125.7 | `1b4fcaa` |
| `mutant-canon-unwritten-blocks` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 14 | 3 | 118.3 | `1b4fcaa` |
| `mutant-drop-image-safe-guard` | violates `checkpointSoundness` | violates `checkpointSoundness` | 45 | 4 | 125.5 | `1b4fcaa` |
| `mutant-drop-ckpt-budget-evict` | violates `checkpointSoundness` | violates `checkpointSoundness` | 11790 | 9 | 95.6 | `b7698da` |
| `mutant-tail-skips-evict` | violates `checkpointSoundness` | violates `checkpointSoundness` | 8118 | 9 | 92.8 | `b7698da` |
| `mutant-optional-over-budget` | violates `budgetIsShared` | violates `budgetIsShared` | 1885 | 7 | 97.1 | `b7698da` |
| `reach-images-one-block` | violates `witnessImagesOneBlock` | violates `witnessImagesOneBlock` | 1568 | 9 | 166.9 | `b7698da` |
| `mutant-key-without-ancestors` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 1358 | 8 | 251.9 | `b7698da` |
| `mutant-tail-ignores-images` | violates `tenantIsolation` | violates `tenantIsolation` | 5264 | 13 | 88.0 | `b7698da` |
| `mutant-payload-image-of-block` | violates `checkpointSoundness` | violates `checkpointSoundness` | 32 | 4 | 143.1 | `b7698da` |
| `mutant-half-budget` | violates `budgetIsShared` | violates `budgetIsShared` | 76 | 6 | 85.5 | `b7698da` |
| `mutant-grid-floor` | violates `budgetIsShared` | violates `budgetIsShared` | 1962 | 10 | 85.8 | `b7698da` |
| `mutant-tail-floor` | violates `budgetIsShared` | violates `budgetIsShared` | 4787 | 8 | 93.7 | `b7698da` |
| `mutant-pinned-ignored` | violates `keptCheckpointsStay` | violates `keptCheckpointsStay` | 1884 | 7 | 90.2 | `b7698da` |
| `mutant-protected-ignored` | violates `keptCheckpointsStay` | violates `keptCheckpointsStay` | 1885 | 7 | 107.6 | `b7698da` |
| `mutant-reload-drops-tail` | violates `keptCheckpointsStay` | violates `keptCheckpointsStay` | 14752 | 14 | 120.9 | `b7698da` |
| `mutant-tie-newest` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 6331 | 12 | 115.2 | `b7698da` |
| `mutant-cost-ignores-age` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 2012 | 10 | 100.3 | `b7698da` |
| `mutant-cost-ignores-bytes` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 1671 | 10 | 93.0 | `b7698da` |
| `mutant-cost-ignores-end` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 7681 | 12 | 157.0 | `b7698da` |
| `mutant-cost-ignores-link` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 373 | 8 | 140.0 | `b7698da` |
| `mutant-rank-without-incoming` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 7681 | 12 | 151.8 | `b7698da` |
| `mutant-link-own-page-only` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 78 | 6 | 153.9 | `b7698da` |
| `mutant-link-farthest` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 371 | 8 | 125.5 | `b7698da` |
| `mutant-fork-is-no-end` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 1620 | 10 | 168.0 | `b7698da` |
| `mutant-touch-grid-dropped` | violates `resumeCountsAsUse` | violates `resumeCountsAsUse` | 740 | 7 | 188.9 | `b7698da` |
| `mutant-touch-tail-dropped` | violates `resumeCountsAsUse` | violates `resumeCountsAsUse` | 460 | 8 | 164.9 | `b7698da` |
| `mutant-save-keeps-old-links` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 30548 | 13 | 240.8 | `b7698da` |
| `mutant-disk-link-drops-chain` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 2609 | 10 | 166.4 | `b7698da` |
| `mutant-spill-read-fail-leaks-page` | violates `spillAndRetiringSound` | violates `spillAndRetiringSound` | 156 | 5 | 159.5 | `b7698da` |
| `mutant-drop-child-detach` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 130 | 5 | 157.5 | `b7698da` |
| `mutant-idle-ignores-room` | violates `idleKeepsUsablePages` | violates `idleKeepsUsablePages` | 17101 | 10 | 200.4 | `1b4fcaa` |
| `mutant-expired-pages-last` | violates `idleKeepsUsablePages` | violates `idleKeepsUsablePages` | 7133 | 9 | 133.1 | `7810208` |
| `mutant-contraction-unproven-first` | violates `pressureEvictsDeficit` | violates `pressureEvictsDeficit` | 42973 | 11 | 668.6 | now |
| `mutant-cold-move-keeps-node` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 1832 | 8 | 189.8 | now |
| `mutant-cold-move-drops-rows` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 3154 | 8 | 155.7 | `1b4fcaa` |
| `mutant-stranded-forgets-tails` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 244 | 6 | 215.0 | first |
| `mutant-stranded-marks-own-page` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 359 | 6 | 170.8 | now |
| `mutant-stranded-skips-aged` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 7561 | 9 | 259.5 | now |
| `mutant-stranded-scan-with-disk` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 254 | 7 | 141.1 | `1b4fcaa` |
| `mutant-attach-keeps-expiry` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 232 | 6 | 133.2 | `1b4fcaa` |
| `mutant-release-keeps-stamp` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 1009 | 7 | 153.0 | `1b4fcaa` |
| `mutant-reload-keeps-use` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 3653 | 10 | 158.6 | `1b4fcaa` |
| `mutant-attach-keeps-use` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 3492 | 8 | 164.1 | `1b4fcaa` |
| `mutant-lifo-pick-oldest` | violates `lifoPauseOrderValid` | violates `lifoPauseOrderValid` | 66 | 5 | 132.3 | `b7698da` |
| `mutant-corrupt-kvp-accepted` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 2130 | 9 | 163.9 | `b7698da` |
| `traces-base` | violates `witnessCapturedTail` | violates `witnessCapturedTail` | 51874 | 4 | 456.0 | `b7698da` |

- **Conformance replay (`replay.py`, ASan+UBSan):** All 231 ITF traces (200 random, 31 witness, 10802 steps) and 14 guard suites matched the real C++ headers. This run used the headers of `1b4fcaa`. After each step, the harness compares canonical blocks (`SequenceBlockKey`), cold pages (use, tier, and expiry), and both cold-leaf lists. It also compares stored checkpoints, their byte sizes, last uses, links, costs, and file-replacing payloads. Guard 9 checks the choice between the two lists because traces seldom reach it.
- **Trace invariants:** All 20 invariants hold in all 11033 states of the 231 traces. The simulator checked them while it made the committed file, and each witness trace broke only its own witness. `check_traces.py` did not run on this file.
- **Code mutants (`code_mutants.py`):** The file has 84 single-guard C++ mutations across `hy4flash_paged_kv.h`, `paged_kv_coordinator.h`, `host_checkpoint_store.h`, `kv_page_pool.h`, `kv_page_pool_types.h`, `kv_page_pool_segments.h`, `kv_segment_controller.h`, and `kv_spill_policy.h`. On 2026-12-27, 19 of them ran on this harness: 18 failed as expected, and `pool-reload-keeps-use` survived. `tests/kv_eviction_property_test.cpp` catches that change. The other 65 did not run then. On 2026-12-28 `pool-shrink-expired-last` ran at `7810208` and failed as expected in trace 224. It has the pressure half of the rule that `mutant-expired-pages-last` checks for an idle contraction.
- **Platform rules (`engine_rules_probe.cpp`, ASan+UBSan):** All layout, GPU page-ID encoding, image-digest, and tenant-hash checks passed against the real C++ headers.
- **Model drift:** At `0cbe605`, both reload paths still verify the payload before copying it. The sanitizer replay matched 231 traces and 14 direct checks.

## How to run

Run the trace invariant check, conformance replay, code mutants, and layout probe from the repository root:

```bash
python3 tests/formal/hy41-paged-kv/check_traces.py --quint "$(command -v quint)"
python3 tests/formal/hy41-paged-kv/replay.py
python3 tests/formal/hy41-paged-kv/code_mutants.py
g++ -std=c++20 -O2 -UNDEBUG -fsanitize=address,undefined -pthread tests/formal/hy41-paged-kv/engine_rules_probe.cpp -o /tmp/hy41_probe && /tmp/hy41_probe
```

Run `quint verify --backend=tlc` (Quint 0.33.1) on `hy41PagedKv.qnt` using `fv.json`.
Run `quint run --mbt` on `hy41PagedKv.qnt` to regenerate `traces.itf.jsonl.gz`.
See [tests/formal/README.md](../README.md#how-to-run-checks).
Run one `quint verify` command at a time on a machine because Quint's Apalache compiler binds local port `8822`.
