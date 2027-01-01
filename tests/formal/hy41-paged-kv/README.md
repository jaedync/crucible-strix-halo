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
The results table identifies the configurations with shared-start hints.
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
| `sharedReserveSound` | Each marked ID occurs once and is live. The newest starts that fit get priority. A longer hit promotes only the start of its own tenant. |
| `cheapestCheckpointLeaves` | The store evicts the cheapest eligible checkpoint outside the reserve first. On a tie, it evicts the oldest use. |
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

All 21 properties are safety invariants. The model checks safety only, without temporal fairness rules.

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

### Shared starts

A client can return to its shared start after compaction, even with only one continuation.
The store counts a marked checkpoint as a text end.
It keeps the last hint (`shared_use`) separate from ordinary resumes (`use.order`).
A hint shorter than one page does not qualify. Otherwise, a short settings header could displace a long start.

For each eviction, the store reserves at most one quarter of the effective byte budget.
It checks live marked entries in order, newest hint first.
If an entry does not fit, the store checks the next one.
For example, a tail larger than one grid payload cannot use the reserve in a budget of four grid payloads.
When a tail save has less than four grid payloads of effective budget, even a grid start can exceed the reserve.
Pins and protected tails stay. If only reserved entries can leave, the cheapest of those leaves.

The `ckpt-shared` check uses one segment with six pages, two tenants, one text of 130 tokens and up to two opens.
It has one active slot and one optional store. It excludes images, decode, shrink and disk writes.
It checks captures at 64, 128 and 130 tokens and a hint at 64 tokens.
A grid payload costs two units and a tail costs three. The budget is eight units.
The model checks the reserve against the full texts, separately from the page tree.

Five mutations remove the text end, omit the reserve, treat a mark as a pin, skip a hint on resume, or match another tenant.
The replay checks the hint order after each step, including a resume past the hinted page.
The trace at `witnessSharedReserve` includes an eviction with both reserved and ordinary entries.
The replay also sends a 66-token hint directly to the manager to check the tail path of the shared store.
Hy4.1 aligns its own prefill hints to full pages. The family tests check alignment and the other three capture paths.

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

An allocation compares the leaves by their price: the tokens that a request computes again for each byte that leaves.
`recoveryPrice` has the rule of #714 for a partial checkpoint on an earlier page of the same text. That checkpoint keeps its page and the pages before it. When its tokens start the next page, they also make the replay shorter.
`witnessPriceReadsTail` reaches an eviction where this rule changes the victim. Guard 10 of the replay checks the two parts, and also a different suffix and a different tenant.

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

On 2026-12-31, all 84 checks in `fv.json` gave the expected result with Quint 0.33.1 and TLC.
The 15 safety checks covered 4,209,748 distinct states across their configurations.
The other checks include 11 `defect-*` checks, 56 `mutant-*` checks and two witnesses.
A mutant or a defect check broke each of the 21 safety invariants.

| Check | Expected | Result | Distinct states | Depth | Time (s) | Hints |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `core` | pass | pass | 68022 | 21 | 75.9 | no |
| `admit-wait` | pass | pass | 25597 | 21 | 117.6 | no |
| `admit-partial` | pass | pass | 629123 | 25 | 475.2 | no |
| `lifo-cap` | pass | pass | 22812 | 18 | 85.2 | no |
| `faults` | pass | pass | 93215 | 20 | 217.3 | no |
| `spill-reload` | pass | pass | 36679 | 22 | 94.1 | no |
| `ckpt-cap` | pass | pass | 345824 | 21 | 241.7 | no |
| `ckpt-cost` | pass | pass | 297043 | 36 | 342.9 | no |
| `ckpt-shared` | pass | pass | 11409 | 19 | 107.9 | yes |
| `mutant-shared-not-end` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 46 | 6 | 93.0 | yes |
| `mutant-shared-no-reserve` | violates `sharedReserveSound` | violates `sharedReserveSound` | 946 | 9 | 80.5 | yes |
| `mutant-shared-stays-pinned` | violates `budgetIsShared` | violates `budgetIsShared` | 900 | 10 | 115.2 | yes |
| `mutant-shared-skip-resume` | violates `sharedReserveSound` | violates `sharedReserveSound` | 92 | 7 | 130.8 | yes |
| `mutant-shared-tenant` | violates `tenantIsolation` | violates `tenantIsolation` | 131 | 7 | 101.2 | yes |
| `ckpt-disk` | pass | pass | 499486 | 27 | 282.4 | no |
| `ckpt-disk-tail` | pass | pass | 137534 | 33 | 193.8 | no |
| `ckpt-image` | pass | pass | 696493 | 23 | 917.7 | no |
| `idle-shrink` | pass | pass | 1181085 | 24 | 2300.7 | no |
| `idle-shrink-two` | pass | pass | 62015 | 19 | 172.0 | no |
| `idle-shrink-tenants` | pass | pass | 103411 | 22 | 222.5 | no |
| `defect-h1-admit-stale-match` | violates `tenantIsolation` | violates `tenantIsolation` | 903 | 9 | 70.7 | no |
| `defect-h1b-partial-prefix-shared` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 820 | 9 | 126.2 | no |
| `defect-h2-lifo-useless-pause` | violates `lifoPauseOrderValid` | violates `lifoPauseOrderValid` | 343 | 6 | 122.7 | no |
| `defect-h3-bind-diff-poison` | violates `bindingMatchesPageTable` | violates `bindingMatchesPageTable` | 131 | 5 | 99.9 | no |
| `defect-h3b-set-segment-poison` | violates `pageConservation` | violates `pageConservation` | 25 | 4 | 107.6 | no |
| `defect-375-split-lru` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 1127 | 10 | 74.5 | no |
| `defect-no-link-pass` | violates `storedLinksLive` | violates `storedLinksLive` | 416 | 8 | 74.2 | no |
| `defect-no-disk-link` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 299 | 8 | 85.6 | no |
| `defect-no-disk-link-eviction` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 3909 | 11 | 96.0 | no |
| `defect-297-evicts-last-segment` | violates `pressureEvictsDeficit` | violates `pressureEvictsDeficit` | 1051 | 8 | 78.5 | no |
| `defect-375-leaf-order` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 12352 | 11 | 96.6 | no |
| `mutant-drop-tenant-check` | violates `tenantIsolation` | violates `tenantIsolation` | 137 | 6 | 93.7 | no |
| `mutant-drop-policy-in-tenant` | violates `tenantIsolation` | violates `tenantIsolation` | 117 | 5 | 93.1 | no |
| `mutant-drop-alloc-seg-sync` | violates `pageConservation` | violates `pageConservation` | 4 | 3 | 96.5 | no |
| `mutant-fork-drop-ref-inc` | violates `refcountExact` | violates `refcountExact` | 73 | 5 | 100.4 | no |
| `mutant-shrink-skip-rebind` | violates `noUseAfterFree` | violates `noUseAfterFree` | 129 | 5 | 93.6 | no |
| `mutant-decode-skip-rebind` | violates `bindingMatchesPageTable` | violates `bindingMatchesPageTable` | 24 | 4 | 74.1 | no |
| `mutant-decode-skip-make-tail-private` | violates `privatePartialTail` | violates `privatePartialTail` | 95 | 6 | 87.2 | no |
| `mutant-canon-unwritten-blocks` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 36 | 5 | 97.8 | no |
| `mutant-drop-image-safe-guard` | violates `checkpointSoundness` | violates `checkpointSoundness` | 147 | 6 | 109.7 | no |
| `mutant-drop-ckpt-budget-evict` | violates `checkpointSoundness` | violates `checkpointSoundness` | 17410 | 9 | 128.5 | no |
| `mutant-tail-skips-evict` | violates `checkpointSoundness` | violates `checkpointSoundness` | 8624 | 9 | 100.7 | no |
| `mutant-optional-over-budget` | violates `budgetIsShared` | violates `budgetIsShared` | 2525 | 7 | 116.6 | no |
| `reach-images-one-block` | violates `witnessImagesOneBlock` | violates `witnessImagesOneBlock` | 2377 | 10 | 99.8 | no |
| `mutant-key-without-ancestors` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 1288 | 8 | 94.1 | no |
| `mutant-tail-ignores-images` | violates `tenantIsolation` | violates `tenantIsolation` | 3597 | 10 | 108.9 | no |
| `mutant-payload-image-of-block` | violates `checkpointSoundness` | violates `checkpointSoundness` | 109 | 6 | 101.3 | no |
| `mutant-half-budget` | violates `budgetIsShared` | violates `budgetIsShared` | 57 | 6 | 122.7 | no |
| `mutant-grid-floor` | violates `budgetIsShared` | violates `budgetIsShared` | 1819 | 10 | 103.4 | no |
| `mutant-tail-floor` | violates `budgetIsShared` | violates `budgetIsShared` | 7178 | 8 | 136.5 | no |
| `mutant-pinned-ignored` | violates `keptCheckpointsStay` | violates `keptCheckpointsStay` | 2342 | 7 | 88.0 | no |
| `mutant-protected-ignored` | violates `keptCheckpointsStay` | violates `keptCheckpointsStay` | 2246 | 7 | 79.8 | no |
| `mutant-reload-drops-tail` | violates `keptCheckpointsStay` | violates `keptCheckpointsStay` | 14808 | 14 | 96.5 | no |
| `mutant-tie-newest` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 4855 | 12 | 89.5 | no |
| `mutant-cost-ignores-age` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 1792 | 10 | 118.9 | no |
| `mutant-cost-ignores-bytes` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 1196 | 10 | 129.3 | no |
| `mutant-cost-ignores-end` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 7470 | 12 | 110.5 | no |
| `mutant-cost-ignores-link` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 335 | 8 | 94.9 | no |
| `mutant-rank-without-incoming` | violates `cheapestCheckpointLeaves` | violates `cheapestCheckpointLeaves` | 7137 | 12 | 103.1 | no |
| `mutant-link-own-page-only` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 49 | 6 | 94.1 | no |
| `mutant-link-farthest` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 317 | 8 | 98.3 | no |
| `mutant-fork-is-no-end` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 1350 | 10 | 118.7 | no |
| `mutant-touch-grid-dropped` | violates `resumeCountsAsUse` | violates `resumeCountsAsUse` | 880 | 8 | 117.5 | no |
| `mutant-touch-tail-dropped` | violates `resumeCountsAsUse` | violates `resumeCountsAsUse` | 445 | 8 | 143.1 | no |
| `mutant-save-keeps-old-links` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 27767 | 13 | 190.1 | no |
| `mutant-disk-link-drops-chain` | violates `ranksFollowTexts` | violates `ranksFollowTexts` | 1869 | 10 | 137.8 | no |
| `mutant-spill-read-fail-leaks-page` | violates `spillAndRetiringSound` | violates `spillAndRetiringSound` | 199 | 6 | 87.4 | no |
| `mutant-drop-child-detach` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 344 | 7 | 94.8 | no |
| `mutant-idle-ignores-room` | violates `idleKeepsUsablePages` | violates `idleKeepsUsablePages` | 17355 | 11 | 117.0 | no |
| `mutant-expired-pages-last` | violates `idleKeepsUsablePages` | violates `idleKeepsUsablePages` | 11306 | 11 | 112.8 | no |
| `mutant-contraction-unproven-first` | violates `pressureEvictsDeficit` | violates `pressureEvictsDeficit` | 10289 | 10 | 163.3 | no |
| `mutant-cold-move-keeps-node` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 1179 | 8 | 141.1 | no |
| `mutant-cold-move-drops-rows` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 6545 | 10 | 95.9 | no |
| `mutant-stranded-forgets-tails` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 156 | 6 | 80.7 | no |
| `mutant-stranded-marks-own-page` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 655 | 7 | 73.9 | no |
| `mutant-stranded-skips-aged` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 16800 | 11 | 126.9 | no |
| `mutant-stranded-scan-with-disk` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 235 | 7 | 67.3 | no |
| `mutant-attach-keeps-expiry` | violates `strandedStaysUnreachable` | violates `strandedStaysUnreachable` | 212 | 6 | 81.5 | no |
| `mutant-release-keeps-stamp` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 1735 | 8 | 138.8 | no |
| `mutant-reload-keeps-use` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 3431 | 10 | 98.6 | no |
| `mutant-attach-keeps-use` | violates `treeAndEvictionSound` | violates `treeAndEvictionSound` | 3345 | 8 | 100.3 | no |
| `mutant-lifo-pick-oldest` | violates `lifoPauseOrderValid` | violates `lifoPauseOrderValid` | 46 | 5 | 95.4 | no |
| `mutant-corrupt-kvp-accepted` | violates `noUnwrittenCanonicalPage` | violates `noUnwrittenCanonicalPage` | 1104 | 9 | 102.3 | no |
| `traces-base` | violates `witnessCapturedTail` | violates `witnessCapturedTail` | 104428 | 4 | 217.9 | yes |

- **Conformance replay (`replay.py`, ASan+UBSan and TSan):** All 233 ITF traces (200 random, 33 witnesses, 10,960 steps) and 15 guard suites matched the headers of `4e58da3`. The replay compares canonical blocks, cold pages and both eviction lists after each step. It also compares checkpoint sizes, links, costs, upgrade flags, the order of uses and the order of shared hints.
- **Trace invariants (`check_traces.py`):** All 21 invariants held in all 11,193 states of the 233 traces. Each witness broke only its own witness condition. The simulator reproduced every trace.
- **Code mutants (`code_mutants.py`):** The harness runs 101 single-guard mutations on copies of the engine. Ten check the shared-start policy and hint updates. The unmodified controls must pass. The harness repeats a run on `kv_pool_busy` because a busy host can exceed the admission wait time.
- **Platform rules (`engine_rules_probe.cpp`, ASan+UBSan and TSan):** All layout, GPU page-ID encoding, image-digest and tenant checks passed. A `Hy4FlashTailCheckpoint` consumes 264 bytes before the payload and the tail data.
- **Model drift:** The C++ replay matched the 233 traces at `4e58da3`. The optional payload in the fixture includes the history of its canonical page. The replay checks the history after every restore.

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
