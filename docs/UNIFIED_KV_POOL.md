# Unified Dynamic Paged KV Pool Architecture

This document defines the unified dynamic paged KV pool for Crucible.
The Phase 2A core lives in [kv_page_pool.h](../engine/runtime/kv_page_pool.h) and [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h).
The adversarial unit test and property fuzzer suite lives in [kv_page_pool_test.cpp](../tests/kv_page_pool_test.cpp).

## Problem and design principle

Static per-slot KV arenas divide unified memory into fixed buffers at startup.
A short prompt wastes unused capacity in its slot.
A long conversation hits the fixed slot ceiling even while other slots hold free memory.

A unified paged KV pool replaces fixed per-slot arenas with one pool of fixed-size 64-token pages.
Every active sequence allocates only the pages that its current tokens need.
Idle cached prefixes remain in the same unified pool as cold pages until demand evicts them.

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

On a 128 GB unified memory host running default packed weights (`52.69 GB` text and MTP weights, `1.28 GiB` workspace, and host reserve):

- A `65 GiB` (`69,793,218,560` bytes) unified KV pool holds `169,335` pages at `412,160` bytes per page, which equals `10,837,440` token-positions.
- After reserving O(1) GDP recurrent state banks and turn checkpoints from the same headroom, `165,000` pages (`63.33 GiB`) provide `10,560,000` token-positions across all concurrent sequences and cached prefixes.

### O(1) GDP recurrent state banks and checkpoints

Each active sequence owns one live GDP recurrent state bank of fixed O(1) size:

- Live GDP bank (`kBank`): `32` layers x `989,184` bytes = `31,653,888` bytes (`31.65 MB`, `30.1875 MiB`).
- Final FP32 hidden anchor (`kWidth * 4`): `3,072 * 4` = `12,288` bytes.
- Total GDP checkpoint payload: `31,666,176` bytes (`31.67 MB`).

GDP checkpoints attach to full 64-token prefix-tree nodes at turn or branch boundaries (`AttachGdpCheckpoint`).
When a returning conversation hits a cached prefix node, it restores the O(1) GDP bank and shares all ancestor KV pages with zero copies.
When cold-leaf eviction removes a prefix node, the pool releases its attached GDP checkpoint and updates checkpoint byte accounting in O(1).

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

- `tenant_id` is the 32-byte `StateTenant` from [tenant.h](../engine/runtime/tenant.h). Stock requests use `kLocalTenant` and abliterated requests use `AblatedTenant(tenant)` from [ablate_request.h](../engine/runtime/ablate_request.h). Stock and abliterated prefixes never collide.
- `image_digest` is the SHA-256 digest over `(offset, end, height, width, sha256_rgb)` for every image span overlapping that 64-token block, or all zeros for text-only blocks. Distinct same-size images or shifted offsets never collide.
- `prefix_block_hash` chains SHA-256 over the domain tag `"crucible-kv-page-v1"`, `tenant_id`, parent `prefix_block_hash`, block tokens, and `image_digest`. Lookup also verifies exact token equality.

### Copy-on-Write on partial-page fork and deduplication

An active sequence may mutate a physical page in place only when `active_ref == 1` and the page is not indexed in the prefix tree.
When a live sequence forks (`ForkSequence`), parent and child share all full and partial pages with zero copies (`active_ref` increments on each shared page).
On the first write to a shared partial tail page (`AppendTokens`), `KvPagePool` allocates a private page, copies the existing partial tokens, decrements `active_ref` on the original page, and appends the new tokens.
When a private tail page reaches 64 tokens, `KvPagePool` checks `hash_index_`.
If an identical full page already exists, the sequence shares the canonical page and frees the duplicate page immediately.

### Cold-leaf eviction order

Only cold leaves (`active_ref == 0` and zero tree children) sit in the eviction lists.
Because every active sequence pins all ancestor pages along its prefix chain, an ancestor of an active page always has `active_ref >= 1` and is never evicted.
Eviction pops from two O(1) doubly linked lists:

1. `probation_leaves_` (LRU order): newly inserted pages from single-use prompts leave first.
2. `protected_leaves_` (LRU order): pages promoted on a prefix hit or fork leave second.

When a cold leaf detaches from the prefix tree, its parent enters the matching eviction list immediately if the parent has `active_ref == 0` and zero remaining children.

## Rate-limited, wear-capped, and thermally gated async SSD spill

`SpillBudget` in [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h) evaluates each cold-leaf eviction in O(1) through four guards in order:

1. **NVMe thermal gate**: when enabled, requires a finite drive temperature strictly below `73.0 C`. Higher or non-finite readings return `SpillDecision::DropThermal`.
2. **Daily write wear cap**: enforces `daily_write_cap_bytes` (`--state-disk-write-gib-per-day`, default `300 GiB`) across completed and reserved in-flight writes for the local calendar day. Excess writes return `SpillDecision::DropWriteCap`. Day rollovers reset daily counters without underflowing in-flight tickets from the prior day.
3. **Bounded async queue depth**: enforces both `max_pending_pages` and `max_pending_bytes`. Full queues return `SpillDecision::DropQueueFull`.
4. **Instantaneous MB/s token bucket**: refills at `max_rate_bytes_per_sec` up to `burst_bytes`. When tokens are below `page_bytes`, returns `SpillDecision::DropRateLimited`.

When all four guards allow the write, `TryEnqueue` returns `SpillDecision::Enqueue` and moves the page from `ColdCached` to `Spilling`.
When any guard saturates, the evicted page drops directly from `ColdCached` to `Free` in O(1) without blocking active requests.
During urgent active allocation (`AllocateUrgentPages`), if `cold_cached_pages` does not exceed the immediate free-page deficit, evicted cold leaves bypass async spill and transition directly to `Free` so active requests never wait on disk I/O.
When an async SSD write finishes or fails, `CompleteSpill` releases the `SpillTicket` and moves the page from `Spilling` to `Free` in O(1).

## Strict FIFO admission and deadlock-free LIFO preemption

`FifoAdmissionController` manages request admission on top of `KvPagePool`:

1. **Strict FIFO queue with anti-starvation head reservation**: every arriving request enters the back of the FIFO queue. `TryAdmitFront` inspects only the front request. Requests behind a large waiting head never jump ahead to steal free pages. Requests whose prompt alone exceeds `total_pages` return `AdmitStatus::RejectedExceedsPool` immediately so they cannot block the head.
2. **Prefix-aware capacity check**: before opening a sequence, `PlanPrefix` computes `cold_matched_pages` and `new_pages_needed`. Admission requires `free_pages + (cold_cached_pages - cold_matched_pages) >= new_pages_needed`, and matched prefix pages pin before eviction runs so a request never evicts its own prefix.
3. **Deadlock-free LIFO preemption**: if active sequences collectively grow to 100 percent of pool capacity with zero evictable cold pages, `AppendTokens` preempts the newest active sequence (highest `admit_order`, LIFO).
   - If the growing sequence is itself the newest active sequence and another active sequence exists, it preempts itself (`GrowStatus::Preempted`).
   - Otherwise, it preempts newer active sequences in LIFO order until enough pages free up.
   - Preempted sequences release their active pages (keeping full prefix pages in `ColdCached` where room allows) and re-enter the FIFO queue in their original `arrival_order`.
   - A `completion_epoch` guard prevents a preempted sequence from thrash-re-admitting until at least one active sequence finishes or cancels (or zero active sequences remain).
   - Because the oldest active sequence is never preempted, every sequence whose total context fits in `total_pages` completes in finite steps without deadlock or livelock.

## Phase 2B GPU kernel interface for NemoChonk

Phase 2B wires `KvPagePool` directly into NemoChonk's two attention paths (`DSA` target layers and `MTP` draft layer) without changing attention arithmetic or exactness rules.

### Device `PageTableView`

[kv_page_pool.h](../engine/runtime/kv_page_pool.h) defines a trivially copyable `__host__ __device__` descriptor:

```cpp
struct PageTableView {
  const int32_t* page_ids;  // Device pointer to int32_t page_ids[max_pages]
  int32_t num_pages;
  int32_t token_count;

  __host__ __device__ constexpr int32_t LogicalPage(int32_t pos) const noexcept { return pos >> 6; }
  __host__ __device__ constexpr int32_t SlotInPage(int32_t pos) const noexcept { return pos & 63; }
  __host__ __device__ constexpr int32_t PhysicalPage(int32_t pos) const noexcept {
    if (pos < 0 || pos >= token_count || !page_ids) return -1;
    const int32_t logical = pos >> 6;
    return (logical >= 0 && logical < num_pages) ? page_ids[logical] : -1;
  }
};
```

### Physical slab layout in unified memory

Allocate one contiguous page slab per layer group, indexed by `physical_page_id`:

- Target DSA KV slab (8 layers): `DsaKvRow kv_pages[8][total_pages][64]` (`270,336` bytes per physical page across 8 layers).
- Target DSA index slab (8 layers): `DsaIndexPage idx_pages[8][total_pages]` (`67,584` bytes per physical page across 8 layers).
- MTP draft KV slab (1 layer): `DsaDraftRow mtp_kv_pages[total_pages][64]` (`65,536` bytes per physical page).
- MTP draft index slab (1 layer): `DsaIndexPage mtp_idx_pages[total_pages]` (`8,448` bytes per physical page).

Each `DsaIndexPage` in [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h) already uses a 64-token page layout (`uint8_t k[64][128]; float scale[64];`).

### Required Phase 2B kernel updates

Only four device access sites in [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h) and [batch_attention.h](../engine/model/nemochonk/batch_attention.h) change from linear `pos` indexing to paged indexing:

1. `PackRow` / `pack_kv` (target `DsaKvRow` and draft `DsaDraftRow`): replace `row.kv[pos]` with `kv_slab[page_ids[pos >> 6] * 64 + (pos & 63)]`.
2. `PackRow` / `pack_index` (`DsaIndexPage`): replace `pages[pos / 64]` with `idx_slab[page_ids[pos >> 6]]` and keep `slot = pos & 63`.
3. `index_scores`: each block `blockIdx.x` scores one logical 64-token page. Load `const int32_t phys = view.page_ids[blockIdx.x];` once per block and construct the buffer resource on `idx_slab + phys`. Zero inner-loop overhead.
4. `mqa` (both `DsaKvRow` and `DsaDraftRow`): for each selected position `id` in the top-2,048 set, compute `const int32_t phys = view.page_ids[id >> 6];` and `const int32_t slot = id & 63;`, then load `kv_slab[phys * 64 + slot]`.

## Verification

Phase 2A runs completely on CPU with normal and AddressSanitizer plus UndefinedBehaviorSanitizer builds (`tests/kv_page_pool_test.cpp`):

- Exact Mistral 5 Nano byte math, `PageTableView` mapping, and GDP checkpoint attachment and eviction.
- Exact page conservation invariant after every operation.
- Zero use-after-evict, Copy-on-Write on partial-page fork, and full-block deduplication.
- Tenant isolation (stock, abliterated, distinct tenants) and multimodal image digest isolation across page boundaries.
- Probation-first then LRU protected cold-leaf eviction order.
- SSD spill saturation under `0 MB/s`, `50 MB/s` burst, daily wear cap with day rollover, queue full, and NVMe temperature `>= 73.0 C`.
- Strict FIFO admission order and head-of-line anti-starvation.
- Deadlock-freedom under 16 concurrent growing sequences exceeding 100 percent of pool capacity (`128` peak pages on a `48`-page pool).
- Randomized state-machine fuzzer (`60,000` steps across 6 seeds) checking every invariant after every step and draining every remaining sequence to completion.
