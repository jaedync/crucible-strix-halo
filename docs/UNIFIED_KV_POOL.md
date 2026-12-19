# Unified Dynamic Paged KV Pool Architecture

This document defines the unified dynamic paged KV pool for Crucible.
The Phase 2A core lives in [kv_page_pool.h](../engine/runtime/kv_page_pool.h) and [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h).
The adversarial unit test and property fuzzer suite lives in [kv_page_pool_test.cpp](../tests/kv_page_pool_test.cpp).

## Problem and design principle

Static per-slot KV arenas divide unified memory into fixed buffers at startup.
A short prompt wastes unused capacity in its slot.
A long conversation hits the fixed slot ceiling even while other slots hold free memory.

A unified paged KV pool replaces fixed per-slot arenas with one pool of 64-token pages.
Each active sequence allocates only the pages that its current tokens require.
Idle cached prefixes remain in the same unified pool as cold pages until eviction removes them.

## Mistral 5 Nano exact byte math

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) has 8 target DSA layers, 1 MTP draft attention layer, and 32 GDP recurrent layers.
The geometry matches [NEMOCHONK_DESIGN.md](NEMOCHONK_DESIGN.md), [forward.h](../engine/model/nemochonk/forward.h), and [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h).

| Component | Exact formula | Bytes per token | Bytes per 64-token page |
|---|---|---:|---:|
| Target DSA KV (`DsaKvRow`, 8 layers) | `8 * (256 + 256 + 16)` | 4,224 | 270,336 |
| Target DSA index (`DsaIndexPage`, 8 layers) | `8 * (128 + 4)` | 1,056 | 67,584 |
| MTP draft KV (`DsaDraftRow`, 1 layer) | `2 * 256 * 2` | 1,024 | 65,536 |
| MTP draft index (`DsaIndexPage`, 1 layer) | `128 + 4` | 132 | 8,448 |
| Pure KV and index payload total | `8 * 660 + 1,156` | 6,436 | 411,904 |
| Reusable DSA score reservation | `4 B / token` | 4 | 256 |
| Total unified pool budget unit | `64 * 6,440` | 6,440 | 412,160 |

Consider a 128 GB unified memory host with default packed weights (`52.69 GB` text and MTP weights, `1.25 GiB` workspace, and host reserve):

- A `65 GiB` (`69,793,218,560` bytes) unified KV pool holds `169,335` pages at `412,160` bytes per page. This provides `10,837,440` token-positions.
- After reserving O(1) GDP recurrent state banks and turn checkpoints, `165,000` pages use `63.34 GiB` (`63.3359 GiB`). Those pages provide `10,560,000` token-positions across all active sequences and cached prefixes.

### O(1) GDP recurrent state banks and checkpoints

Each active sequence owns one live GDP recurrent state bank of fixed O(1) size:

- Live GDP bank (`kBank`): `32` layers x `989,184` bytes = `31,653,888` bytes (`31.65 MB`, `30.1875 MiB`).
- Final FP32 hidden anchor (`kWidth * 4`): `3,072 * 4` = `12,288` bytes.
- Total GDP checkpoint payload: `31,666,176` bytes (`31.67 MB`).

GDP checkpoints attach to full 64-token prefix-tree nodes at turn or branch boundaries (`AttachGdpCheckpoint`).
When a returning conversation hits a cached prefix node, it restores the O(1) GDP bank.
It also shares all ancestor KV pages with zero copies.
When eviction removes a prefix node, the pool records its detached GDP checkpoint in a drainable queue (`DrainEvictedGdpCheckpoints`) and updates byte accounting in O(1).

## Physical page lifecycle and conservation invariant

Every physical page `page_id` in `[0, total_pages)` belongs to one of four disjoint states:

1. `Free`: on the free list (`active_ref == 0`, not in prefix tree, not spilling).
2. `Active`: pinned by one or more active sequences (`active_ref >= 1`). Counted once in `active_unique_pages`.
3. `ColdCached`: cached in the prefix tree with `active_ref == 0` and not spilling.
4. `Spilling`: detached from the prefix tree and held in RAM until an async SSD write finishes.

The exact conservation invariant holds after every operation:

```text
free_pages + active_unique_pages + cold_cached_pages + spilling_pages == total_pages
```

### Zero-copy prefix page tree and tenant isolation

Full 64-token pages are immutable once completed and reside in a block-hash radix trie.
Each node key is the exact triple:

```text
PageKey = (tenant_id, prefix_block_hash, image_digest)
```

- `tenant_id` is the 32-byte `StateTenant` from [tenant.h](../engine/runtime/tenant.h). Stock requests use `kLocalTenant`. Abliterated requests use `AblatedTenant(tenant)` from [ablate_request.h](../engine/runtime/ablate_request.h). Stock and abliterated prefixes never collide.
- `image_digest` hashes `(offset, end, height, width, sha256_rgb)` for each valid image span overlapping that 64-token block. Text-only blocks use an all-zero digest. Distinct same-size images or shifted offsets never collide.
- `prefix_block_hash` chains SHA-256 over `"crucible-kv-page-v1"`, `tenant_id`, parent `prefix_block_hash`, block tokens, and `image_digest`. Lookup also verifies exact token equality.

### Copy-on-Write on partial-page fork and deduplication

An active sequence mutates a physical page in place only when `active_ref == 1` and the page is unindexed.
When a live sequence forks (`ForkSequence`), parent and child share all full and partial pages with zero copies.
The pool increments `active_ref` on each shared page.
On the first write to a shared partial tail page (`AppendTokens`), `KvPagePool` allocates a private page and copies the partial tokens.
It then decrements `active_ref` on the original page, appends the new tokens, and reports `CowCopyDesc` (`src_page_id`, `dst_page_id`, `partial_len`) in `GrowResult`.
When a private tail page reaches 64 tokens, `KvPagePool` checks `hash_index_`.
If an identical full page already exists, the sequence shares the canonical page and frees the duplicate page immediately.

### Cold-leaf eviction order

Only cold leaves (`active_ref == 0` and zero tree children) sit in the eviction lists.
Each active sequence pins all ancestor pages along its prefix chain.
Therefore, an ancestor of an active page always has `active_ref >= 1` and is never evicted.
Eviction pops from two O(1) doubly linked lists:

1. `probation_leaves_` (LRU order): newly inserted pages from single-use prompts leave first.
2. `protected_leaves_` (LRU order): pages promoted on a prefix hit or fork leave second.

When a cold leaf detaches from the prefix tree, its parent enters the matching eviction list immediately if `active_ref == 0` and zero children remain.

## Rate-limited, wear-capped, and thermally gated async SSD spill

`SpillBudget` in [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h) evaluates each background cold-leaf spill in O(1) through four guards in order:

1. **NVMe thermal gate**: when enabled, requires a finite temperature strictly below `73.0 C`. Higher or non-finite values return `SpillDecision::DropThermal`.
2. **Daily write wear cap**: enforces `daily_write_cap_bytes` (`--state-disk-write-gib-per-day`, default `300 GiB`) across completed and reserved in-flight writes. Excess writes return `SpillDecision::DropWriteCap`. Calendar `day_id` advances only forward so backward clock jumps cannot reset daily counters.
3. **Bounded async queue depth**: enforces both `max_pending_pages` and `max_pending_bytes`. Full queues return `SpillDecision::DropQueueFull`.
4. **Instantaneous MB/s token bucket**: refills at `max_rate_bytes_per_sec` up to `burst_bytes`. When tokens are below `page_bytes`, returns `SpillDecision::DropRateLimited`.

Each accepted spill issues a tracked `SpillTicket` bound to a unique `budget_id` and `ticket_id`.
Duplicate, fabricated, or cross-budget tickets are rejected safely by `Complete`.

Async SSD spills run only through explicit background eviction (`EvictOneColdLeaf(clock, true)`).
When all four guards allow the write, the page moves from `ColdCached` to `Spilling` and records `{page_id, PageKey}` in `DrainEnqueuedSpills()`.
When any guard saturates, the evicted page drops directly from `ColdCached` to `Free` in O(1) without blocking active requests.
Urgent active allocation (`AllocateUrgentPages`) evicts only the exact free-page deficit directly from `ColdCached` to `Free` (`allow_spill = false`).
It never drains unrelated cold cached pages into `Spilling`.
When an async SSD write finishes or fails, `CompleteSpill` completes the `SpillTicket` and returns the page from `Spilling` to `Free` in O(1).

## Strict FIFO admission and deadlock-free LIFO preemption

`FifoAdmissionController` manages request admission on top of `KvPagePool`:

1. **Strict FIFO queue with anti-starvation head reservation**: every arriving request enters the back of the FIFO queue. `TryAdmitFront` inspects only the front request. Requests behind a waiting head never jump ahead. `ForkSequence` also refuses new forks while any request waits in the FIFO queue. Prompts larger than `total_pages` return `AdmitStatus::RejectedExceedsPool` immediately.
2. **Prefix-aware capacity check**: `PlanPrefix` computes `cold_matched_pages` and `new_pages_needed` before opening a sequence. Admission requires `free_pages + (cold_cached_pages - cold_matched_pages) >= new_pages_needed`. Matched prefix pages pin before eviction runs so a request never evicts its own prefix.
3. **Deadlock-free LIFO preemption**: when active sequences reach 100 percent of pool capacity with zero evictable cold pages, `AppendTokens` preempts the newest active sequence (LIFO).
   - If the growing sequence is itself the newest active sequence and another active sequence exists, it preempts itself (`GrowStatus::Preempted`).
   - Otherwise, it preempts newer active sequences in LIFO order until enough pages become available.
   - Preempted sequences release their active pages and re-enter the FIFO queue in their original `arrival_order`.
   - Full prefix pages remain in `ColdCached` where room allows.
   - A `completion_epoch` guard prevents a preempted sequence from re-admitting until at least one active sequence finishes or cancels, or zero active sequences remain.
   - Because the oldest active sequence is never preempted, every sequence that fits in `total_pages` finishes without deadlock or livelock.

## Phase 2B GPU integration for Mistral 5 Nano

Phase 2B wires `KvPagePool`, `SpillBudget`, `FifoAdmissionController`, and `KvPageSpillStore` end-to-end into Mistral 5 Nano (`engine/model/nemochonk/`, `engine/ffi/nemochonk_backend.h`, `engine/ffi/nemochonk_serve.cc`, and `rust/crucible-server/src/cli/nemochonk.rs`).
The attention math, radix selection, and exact verification rules stay unchanged.

### Device `PageTableView` and physical slab layout

[kv_page_pool.h](../engine/runtime/kv_page_pool.h) defines a trivially copyable `__host__ __device__` `PageTableView`.
[gpu_forward.h](../engine/model/nemochonk/gpu_forward.h) allocates one unified `UnifiedKvSlab` per session in unified memory, indexed by `physical_page_id`:

- Target DSA KV slab (8 layers): `DsaKvRow target_kv[8][slab_pages][64]` (`270,336` bytes per physical page across 8 layers).
- Target DSA index slab (8 layers): `DsaIndexPage target_idx[8][slab_pages]` (`67,584` bytes per physical page across 8 layers).
- MTP draft KV slab (1 layer): `DsaDraftRow draft_kv[slab_pages][64]` (`65,536` bytes per physical page).
- MTP draft index slab (1 layer): `DsaIndexPage draft_idx[slab_pages]` (`8,448` bytes per physical page).
- Private speculative overflow pages: `max_slots` extra pages (`[pool_pages, pool_pages + max_slots)`) hold provisional lookahead tokens across 64-token page boundaries so speculative drafts never mutate shared or immutable prefix pages.

Each `DsaIndexPage` in [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h) uses a 64-token page layout (`uint8_t k[64][128]; float scale[64];`).

### Shifted draft page alignment for immutable prefix sharing

Draft row `j` depends on target hidden state `j` and token `j + 1`.
To keep every completed 64-token page 100 percent immutable across target and draft layers, Phase 2B stores draft row `j` at logical slot `j + 1` (`page_ids[(j + 1) >> 6]`, slot `(j + 1) & 63`).
Target rows `64b..64b+63` and draft rows `64b-1..64b+62` depend on the exact same token prefix `[0..64b+63]`.
Two branches that diverge at token `64` share page `0` with zero copies and write their distinct draft row `63` into their own private page `1`, slot `0`.

### Paged GPU kernel access sites

All Mistral 5 Nano DSA and MTP kernels in [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h), [batch_attention.h](../engine/model/nemochonk/batch_attention.h), [decode_rows.h](../engine/model/nemochonk/decode_rows.h), and [gpu_forward.h](../engine/model/nemochonk/gpu_forward.h) translate logical positions through `page_ids`:

1. `PackRow`, `pack_kv`, `PackDraft`, and `pack_index`: write target rows at `(page_ids[pos >> 6], pos & 63)` and draft rows at `(page_ids[(pos + 1) >> 6], (pos + 1) & 63)`.
2. `index_scores`, `PackIndexPanels`, and `PanelIndexScores`: load `phys = __builtin_amdgcn_readfirstlane(page_ids[blockIdx.x])` once per page block into scalar registers and bind the buffer resource to `pages + phys`.
3. `mqa` and `DecodeKV`: for each wave-uniform selected row `id`, compute the 64-bit row pointer `cache + size_t(phys_page) * 64 + slot` in scalar registers and bind a single-row buffer descriptor (`sizeof(Row)`). This avoids 32-bit byte-offset overflow across pools larger than 4 GiB and keeps register spills at zero.
4. `CopyKvPageRowsKernel` and `SerializeKvPageKernel`: perform single-launch GPU copies for Copy-on-Write, speculative overflow promotion, and 411,904-byte page serialization for SSD spill and reload.

### Turn-boundary GDP checkpoints, async SSD spill, and dynamic UMA sizing

- `NemoSession` attaches O(1) GDP recurrent state checkpoints (`31,666,176` bytes) directly to full 64-token prefix-tree nodes (`AttachGdpCheckpoint`). Off-grid prefix boundaries share all full 64-token ancestor pages with zero copies and store only the O(1) GDP bank plus at most 63 partial tail rows.
- When `--state-dir` is active, [kv_spill_io.h](../engine/runtime/kv_spill_io.h) opens the directory with `OpenPrivateDirectory` (`0700`, `O_NOFOLLOW | O_CLOEXEC`) and writes evicted cold leaves asynchronously via atomic temp-file renames with SHA-256 verification. `NvmeThermalReader` polls `/sys/class/hwmon` NVMe Sensor 2 temperature and fails closed (`DropThermal`) at `>= 73.0 C`. Saturated spills drop in O(1) to `Free`.
- `NemoSession` wires `FifoAdmissionController` so requests exceeding active page capacity queue in strict FIFO order (`kv_pool_busy:` head-of-line requeue in [batch.rs](../rust/crucible-server/src/sched/batch.rs)) and wake as active sequences release pages.
- [nemochonk.rs](../rust/crucible-server/src/cli/nemochonk.rs) sizes the unified UMA pool from free host memory after weights, optional vision tower, workspace, host reserve, and O(1) per-slot GDP banks. A 128 GB unified memory host unlocks `60+ GiB` (`10M+` token-positions) shared dynamically across 1 to 16 concurrent streams at 1M context.

## Verification

Phase 2A and Phase 2B pass CPU unit tests (normal and AddressSanitizer plus UndefinedBehaviorSanitizer builds) and live GPU silicon gates:

- [kv_page_pool_test.cpp](../tests/kv_page_pool_test.cpp): exact Mistral 5 Nano byte math, page conservation, zero use-after-evict, CoW fork and same-call deduplication, `ReloadColdPage`, tenant and multimodal image isolation, probation-first eviction, urgent allocation exactness, `SpillBudget` wear/rate/queue/thermal guards, strict FIFO anti-starvation, deadlock-freedom under 16 growing sequences, and a 60,000-step randomized fuzzer.
- [test_session.cc](../tests/nemochonk/test_session.cc) and [test_serve.cc](../tests/nemochonk/test_serve.cc): 1 to 16 concurrent streams at 1M context, unified paged prefix sharing, abliteration tenant isolation, async SSD spill and SHA-256 reload, thermal drop at `>= 73.0 C`, and FIFO admission under constrained pools.
- Live GPU silicon gates (as of Phase 2B on gfx1151, 128 GB UMA host):
  - Register spill audit (`llvm-readelf --notes` on extracted gfx1151 fatbin of `libcrucible_nemochonk.so`): `446` kernels checked, `0` SGPR spills, `0` VGPR spills, `0` private stack bytes.
  - Bitwise parity vs contiguous baseline (`2065ce0`): identical 48-token full-logit SHA-256 (`12,582,912` logits, `0.0000` nats KLD) at `T=0` and `T=0.7`; `nemochonk_dsa_gpu` (`capacity=1048576`), `nemochonk_ops_gpu`, `nemochonk_tree_gpu` (`pos=62, 2046, 2110`), `nemochonk_rollback_gpu` (`CRUCIBLE_EXACT=0` and `1`, single and `--batch` `slots=4,8`), and `nemochonk_cache_gpu` (`n=83, 125, 26718`) all pass with bitwise match.
  - `nemochonk_unified_kv_gpu` passes all 5 suites: `C=1..16` concurrency soak (`16/16` streams bitwise-exact vs `C=1`), async SSD spill with SHA-256 reload parity, thermal O(1) drop at `>= 73.0 C`, strict FIFO admission under an 8-page pool, dynamic UMA sizing unlocking `162,549` pages (`62.40 GiB`, `10,403,136` token-positions), and live runtime abliteration mixed-batch parity with `AblatedTenant` prefix-cache isolation.
  - Single-stream A/B/B/A decode speed vs contiguous baseline (`2065ce0`, 255 generated tokens, 6 timed runs each): `T=0 spec=5` measures `89.77` vs `89.88` tok/s (`-0.12%` delta); `T=1 spec=3` measures `82.06` vs `82.78` tok/s (`-0.87%` delta).
