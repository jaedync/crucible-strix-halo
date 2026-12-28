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

Consider a 128 GB unified memory host with default packed weights (`52.71 GB` text and MTP weights, `1.25 GiB` workspace, and host reserve):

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
Eviction pops from the front of two doubly linked lists:

1. `probation_leaves_` (LRU order): newly inserted pages from single-use prompts leave first.
2. `protected_leaves_` (LRU order): pages promoted on a prefix hit or fork leave second.

When a cold leaf detaches from the prefix tree, its parent enters the matching eviction list immediately if `active_ref == 0` and zero children remain.
Each page records the release that made it cold, and both lists keep that order. The parent of an evicted leaf is as old as the leaf, so it leaves next in its list.
An allocation empties the probation list first, so one long prompt does not flush the prefixes that came back.
A contraction compares the fronts of both lists and takes the older page. It therefore gives up the least recently used conversation from its end and keeps the other conversations whole.

A prompt can resume only at a stored checkpoint. When a checkpoint leaves the host store, the pages that only this checkpoint made usable give no hit.
Without `--state-dir`, maintenance finds these pages at most once a second and marks them as expired. They leave before every usable page.
With `--state-dir`, the disk can hold a checkpoint for them, so they keep their place in the order.

## Disk layout and restart

In paged mode, NemoChonk, Qwen4, Flash-Next, GLM-5.3 and DeepSeek-V4.1 write to
`kv_pages_v1/<identity>/` under `--state-dir`. Each `.kvp` file holds 64 tokens (411,904 payload bytes for NemoChonk).
A `.gdp` file holds a checkpoint: GDP for NemoChonk, KDA for GLM-5.3, GDN for Qwen4 and Flash-Next,
or the DeepSeek-V4.1 state. The legacy host cache uses a small state file and 4,096-token block files instead.
See [Conversation cache](CONVERSATION_CACHE.md) for non-paged families and the legacy `--exact` path.

`--state-disk-gib` covers this folder, the `kv_pages_v1/` folders of other identities and the legacy state folders.
The store removes the unused folders of other identities before its own pages, at start and before a page write.
[state_siblings.h](../engine/runtime/state_siblings.h) holds the rule for both disk stores.
See [The disk limit covers the whole state folder](CONVERSATION_CACHE.md#the-disk-limit-covers-the-whole-state-folder).

NemoChonk and GLM-5.3 save state at the last full page before a partial prompt boundary.
The exact partial state stays in RAM. Before a disk read, these controllers check the in-memory file index.
They load only contiguous pages through the last usable checkpoint. A matching partial state in RAM also permits a reload.
If pages exist without a checkpoint, the server logs `restore_miss reason=no_checkpoint` and reads zero pages.

On prefix reuse, the pool writes proven cold pages without eviction. It can also write pages on eviction.
At a clean stop, the server finishes queued writes and tries to save more cold pages in small batches.
The temperature, daily write budget, queue size and write rate limit all three paths.
The pool retries a blocked checkpoint on a later maintenance pass, even when the page is already on disk.
When queued checkpoints fill the allowance, background eviction leaves the next checkpoint page in RAM for a later pass.
At shutdown, the pool checks protected pages again. Qwen4 and Flash-Next also check probation pages.
The pool adds up to 1,024 pages in batches of 16. It stops adding batches after two seconds or when the guards prevent progress.
Each accepted batch flushes to disk before shutdown completes.

## Rate-limited, wear-capped, and thermally gated async SSD spill

`SpillBudget` in [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h) evaluates each background cold-leaf spill in O(1) through four guards in order:

1. **NVMe thermal gate**: `--state-disk-max-temp-c N` requires a finite temperature below N °C. The default is 0 (off). Higher or non-finite values return `SpillDecision::DropThermal`.
2. **Daily write wear cap**: enforces `daily_write_cap_bytes` (`--state-disk-write-gib-per-day`, default `300 GiB`) across completed and reserved in-flight writes. Excess writes return `SpillDecision::DropWriteCap`. `0` makes the tier read only: every spill and write-through is refused, as in the legacy `StateDisk` tier. Calendar `day_id` advances only forward so backward clock jumps cannot reset daily counters.
3. **Queue limits**: eviction and write-through share `max_pending_pages` and `max_pending_bytes`. Checkpoints have a separate 256 MiB allowance (512 MiB for Qwen4 and Flash-Next). Both queues use the same temperature, wear and rate limits.
4. **Instantaneous MB/s token bucket**: refills at `max_rate_bytes_per_sec` up to `burst_bytes`. When tokens are below `page_bytes`, returns `SpillDecision::DropRateLimited`.

`--state-disk-write-gib-per-day unlimited` removes only the daily limit. The server continues to record completed writes.
`GET /v1/crucible/kv-pool` reports `spill.daily_budget_bytes` as `null` for unlimited writes, `0` for read-only access or the limit in bytes.

With a positive temperature limit, the pool resolves the storage behind `--state-dir` at startup.
With the gate off, `nvme_throttle_c` is `0` and `nvme_temp_c` is `null`.

- For local NVMe storage, the pool uses the highest Sensor 2 temperature across the backing controllers (or the highest available temperature sensor on a backing controller without Sensor 2). A missing or unreadable required sensor stops spills.
- For confirmed non-NVMe storage, including NFS and tmpfs, the pool skips polling. The status reports a nominal `40.0 C`.
- For an unknown destination, the pool keeps the host-wide scan. This includes containers that hide the block topology and ZFS pools that `zpool list` cannot enumerate.

In `GET /v1/crucible/kv-pool`, `spill.pages_dropped_total` counts rejected reservations, including checkpoint writes and retries.
It equals the sum of `dropped_thermal`, `dropped_write_cap`, `dropped_queue_full` and `dropped_rate_limited`.
Each pool logs cumulative counts to stderr on a rejection, at most once every 30 seconds.

Each accepted spill issues a tracked `SpillTicket` bound to a unique `budget_id` and `ticket_id`.
Duplicate, fabricated, or cross-budget tickets are rejected safely by `Complete`.

For background eviction, the pool calls `EvictOneColdLeaf(clock, true)`.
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
- When `--state-dir` is active, [kv_spill_io.h](../engine/runtime/kv_spill_io.h) opens the directory with `OpenPrivateDirectory` (`0700`, `O_NOFOLLOW | O_CLOEXEC`) and writes evicted cold leaves asynchronously via atomic temp-file renames with SHA-256 verification. When enabled, `NvmeThermalReader` polls `/sys/class/hwmon` NVMe Sensor 2 temperature and fails closed (`DropThermal`) at the configured limit. Saturated spills drop in O(1) to `Free`.
- `NemoSession` wires `FifoAdmissionController` so requests exceeding active page capacity queue in strict FIFO order (`kv_pool_busy:` head-of-line requeue in [batch.rs](../rust/crucible-server/src/sched/batch.rs)) and wake as active sequences release pages.
- [nemochonk.rs](../rust/crucible-server/src/cli/nemochonk.rs) sizes the unified UMA pool from free host memory after weights, optional vision tower, workspace, host reserve, and O(1) per-slot GDP banks. A 128 GB unified memory host unlocks `60+ GiB` (`10M+` token-positions) shared dynamically across 1 to 16 concurrent streams at 1M context.

## Phase 2C dynamic GPU segments, LIFO pause and resume, and telemetry API

Phase 2C replaces the monolithic startup KV slab with chunked dynamic GPU segments, adds live mid-generation LIFO pause and resume, sets a multi-stream default by host UMA class, and adds the live `GET /v1/crucible/kv-pool` telemetry endpoint.

### Chunked dynamic GPU segments

`UnifiedKvSlab` in [gpu_forward.h](../engine/model/nemochonk/gpu_forward.h) and `KvPagePool` in [kv_page_pool.h](../engine/runtime/kv_page_pool.h) manage memory in fixed power-of-2 segments:

- **Segment geometry**: each segment holds `1,024` 64-token pages (`421,789,696` bytes, `402.25 MiB` pure payload). `kKvMaxSegments = 256` covers up to `262,144` pages (`16,777,216` token-positions, `100.56 GiB`).
- **Bitshift kernel addressing**: GPU kernels index segment tables with `uint32_t(pid) >> 10` and `uint32_t(pid) & 1023`. This avoids integer division instructions and keeps register spills at zero.
- **Dedicated overflow slot**: segment table slot `256` holds private per-slot speculative overflow pages (`<= 6.59 MiB`). Overflow pages stay fixed and never relocate during contraction.
- **Lean startup and on-demand expansion**: by default, sessions start with `min_segments = 2` (`2,048` pages, `0.79 GiB`). When allocatable free and evictable pages fall below demand and host headroom (`MemAvailable - CmaFree` from `/proc/meminfo`) stays above `--memory-reserve-gib`, the engine allocates a new segment with `hipMalloc`, updates device pointer tables, and registers its pages in `KvPagePool`.
- **Segment floor**: `--kv-min-segments N` sets the minimum number of resident segments at startup and during contraction.
  The default, `0`, selects the model default, usually two segments. The limit is 256.
  The engine limits the floor to available memory or refuses a layout that does not fit.
- **Idle contraction**: `--kv-idle-shrink-seconds` sets the delay in seconds (default `45`, `0` disables it).
  Active and usable cold pages together must occupy at most half the capacity of the remaining segments throughout the delay.
  The pool moves the active and the usable cold pages of the last segment to earlier segments, then releases the segment.
  Free pages and expired pages must give them enough room. Idle contraction never evicts a page that a prompt can use.
- **Age limit for cold pages**: `--kv-cold-max-idle-seconds N` lets idle contraction evict cold pages that no request
  used for `N` seconds. The default, `0`, keeps cold pages until memory pressure or an allocation needs the space.
  A cache hit or a reload from disk restarts the age of the pages that it uses. The limit needs idle contraction, so the server refuses it
  together with `--kv-idle-shrink-seconds 0`.
  - The age counts from the first maintenance step that sees the page cold, so a page never expires early.
    An idle server does this step about every 10 seconds. A `GET /v1/crucible/kv-pool` request also does it
    when no request is open.
  - Expired pages do not count toward the half-capacity rule and do not keep the last segment.
    When the idle delay is also over and no request is active, the pool releases all unused segments in one step,
    down to the segment floor. With active requests, it releases one segment per idle delay.
  - Expired pages stay usable until contraction or an allocation takes them. Contraction evicts them without a disk
    write and counts them in `stats.idle_shrink_evicted_pages`.
- **Memory pressure**: when available memory falls below the reserve, the pool contracts immediately until available memory recovers.
  When available memory is at or above the reserve, PSI contraction releases at most one segment every 10 seconds (matching the `avg10` window), and fires only when `full avg10` reaches `10` or when `some avg10` reaches `10` within four segments of the reserve (checking both `MemAvailable` and GPU free memory when available, or when either is unavailable/stale).
  The pool relocates the active and cold pages of the last segment before it releases the segment.
  It evicts only as many cold pages as have no room in the earlier segments, without a disk write: expired pages first,
  then pages of the least recently used conversation in any segment.
  The counters in `stats` count all cold pages that contraction evicts, also those in other segments.
  The pool logs eviction counts and the reason to stderr at most once every 30 seconds.

- **On-demand release**: `POST /v1/crucible/kv-pool/release` contracts the pool at once, also at normal pressure.
  See [On-demand release](#on-demand-release-post-v1cruciblekv-poolrelease).

### Live mid-generation LIFO pause and resume

When multiple active sequences reach the hard pool ceiling and no segment expansion or cold eviction is possible, `NemoSession` pauses the newest active sequence (LIFO) instead of failing it:

- The engine emits a `paused` event on `batch-v1`, optionally spills completed pages to `--state-dir`, and releases the paused sequence's GPU pages so the oldest sequence completes.
- [batch.rs](../rust/crucible-server/src/sched/batch.rs) keeps the client HTTP/SSE connection open with `: keepalive` heartbeats while the request waits in `PausedLifo`.
- Once an older sequence completes and frees pages, the scheduler re-opens the paused request with `prompt + generated_tokens` and `remaining_max_tokens`, reusing cached prefix pages and continuing the stream with zero lost or duplicated tokens.
- If a single active sequence hits the hard pool ceiling with zero reclaimable pages, the engine ends it cleanly with `finish_reason: "length"` (`pool_limit: true`).
- On Qwen 4 and Flash Next, a sequence that needs more pages than the pool has at its full size ends the same way, also while other sequences run. No other sequence pauses for it.
- Client disconnects during `PausedLifo` or `QueuedFifo` release all bookkeeping immediately.

### Multi-stream auto-default

When `--streams` is omitted on Mistral 5 Nano, [nemochonk.rs](../rust/crucible-server/src/cli/nemochonk.rs) selects a default stream count by host UMA class: `8` streams on 128 GB hosts, `4` streams on 96 GB hosts, and `2` streams on smaller hosts, stepping down automatically to `1` if available memory admits fewer streams. An explicit `--streams N` flag overrides the default.

### Live KV pool telemetry endpoint (`GET /v1/crucible/kv-pool`)

`GET /v1/crucible/kv-pool` in [handler.rs](../rust/crucible-server/src/handler.rs) returns a read-only JSON snapshot (`schema_version: 1`) polled by Kiln without stalling GPU compute. The route enforces `local_host()` and `authorize()` and appears in `LOGGED_PATHS`.

On non-pooled backends, the route returns:

```json
{"object": "crucible.kv_pool", "schema_version": 1, "supported": false}
```

On Mistral 5 Nano, the route returns sanitized numeric metrics and opaque request IDs (zero prompt text, zero file paths, zero tenant hashes, and zero auth tokens):

```json
{
  "object": "crucible.kv_pool",
  "schema_version": 1,
  "supported": true,
  "model": "nemochonk-nano-95b-a7b-preview",
  "timestamp_s": 1797646574.173,
  "pages": {
    "page_tokens": 64,
    "page_bytes": 412160,
    "total_pages": 2048,
    "active_unique_pages": 0,
    "active_shared_pages": 0,
    "cold_cached_pages": 7,
    "probation_pages": 4,
    "protected_pages": 3,
    "spilling_pages": 0,
    "free_pages": 2041,
    "evictable_pages": 7
  },
  "tokens": {
    "active_tokens": 0,
    "cached_tokens": 448,
    "free_tokens": 130624,
    "total_tokens": 131072,
    "dedup_saved_tokens": 0
  },
  "segments": {
    "segment_bytes": 421789696,
    "pages_per_segment": 1024,
    "allocated_segments": 2,
    "min_segments": 2,
    "max_segments": 119,
    "allocated_bytes": 843579392,
    "max_bytes": 50192973824,
    "host_available_bytes": 69645959168,
    "reserve_bytes": 17179869184,
    "pressure_state": "normal",
    "psi_some_avg10": 0.29,
    "items": [
      {
        "id": 0,
        "state": "active",
        "pages_total": 1024,
        "pages_active": 9,
        "pages_shared": 3,
        "pages_cold": 0,
        "pages_spilling": 0,
        "pages_free": 1015
      }
    ]
  },
  "sessions": {
    "active_streams": 3,
    "max_streams": 8,
    "paused_count": 0,
    "fifo_queue_depth": 0,
    "items": [
      {
        "id": "req-2",
        "state": "decode",
        "prompt_tokens": 255,
        "generated_tokens": 11,
        "private_pages": 2,
        "shared_prefix_pages": 3,
        "spilled_pages": 0,
        "age_s": 0.48,
        "queue_wait_s": 0.0,
        "paused_count": 0
      }
    ]
  },
  "spill": {
    "enabled": true,
    "state": "idle",
    "nvme_temp_c": null,
    "nvme_throttle_c": 0.0,
    "spilled_pages_on_disk": 0,
    "spilled_bytes_on_disk": 0,
    "written_today_bytes": 0,
    "daily_budget_bytes": 322122547200,
    "write_rate_mb_s": 0.0,
    "pending_bytes": 0,
    "pages_spilled_total": 0,
    "pages_reloaded_total": 0,
    "pages_dropped_total": 0,
    "dropped_thermal": 0,
    "dropped_write_cap": 0,
    "dropped_queue_full": 0,
    "dropped_rate_limited": 0
  },
  "stats": {
    "prefix_page_hits": 9,
    "prefix_page_misses": 7,
    "hit_rate": 0.5625,
    "deduplicated_pages": 0,
    "cow_copies": 0,
    "cold_evictions": 0,
    "idle_shrink_evicted_pages": 0,
    "pressure_shrink_evicted_pages": 0,
    "preemptions": 0,
    "segment_expands": 0,
    "segment_shrinks": 0
  }
}
```

In each `segments.items[]` entry, `pages_active` is the total count of active pages in that segment and `pages_shared` is the count of active pages with `active_ref > 1` (`unique = pages_active - pages_shared`).

### On-demand release (`POST /v1/crucible/kv-pool/release`)

Cold cached prefixes stay in memory while host pressure is normal. On a host with more than one model, the start check
of another model cannot see that this memory is reclaimable. An orchestrator can send this request before it starts
the other model:

```sh
curl -sS http://127.0.0.1:8000/v1/crucible/kv-pool/release \
  -H 'Content-Type: application/json' -d '{"target_segments": 2}'
```

- `target_segments` is optional, `0` to `256`. The default, `0`, selects the segment floor (`--kv-min-segments`).
  A lower value than the floor has the same effect as the floor.
- The pool retires segments from the end, as a memory pressure contraction does. It moves the active and cold pages
  in them and evicts, without a disk write, only the cold pages that have no room in the remaining segments.
  It stops when active pages need the remaining segments.
- With `--state-dir`, the release also stops at a segment that still has disk writes in progress. The status is 200,
  but `allocated_segments` is higher than `target_segments`. Send the request again after a short wait.
- The `stats` counters for idle and pressure contraction do not count these evictions. `evicted_pages` in the reply
  and `cold_evictions` in `stats` count them.
- The request uses the same `Host` and API key checks as `GET /v1/crucible/kv-pool`. It needs a JSON body, `{}` or more.
- The release runs after the engine command that is in progress. After 30 seconds the server returns status 503
  and cancels the release, unless the engine already runs it. The server also returns status 503 when eight other
  releases wait, or when the engine stops.
- The pool can grow again when a request needs more pages.

```json
{"object": "crucible.kv_pool.release", "schema_version": 1, "supported": true, "target_segments": 2,
 "allocated_segments": 2, "min_segments": 2, "released_segments": 19, "released_bytes": 6574571520,
 "evicted_pages": 4642, "model": "qwen4-35b-a3b"}
```

Backends without a unified pool return `"supported": false` and release nothing.

## Phase 3A dynamic unified KV pool for Qwen4 and Flash-Next

Phase 3A brings the same unified 64-token paged KV pool, dynamic power-of-2 GPU segments, O(1) recurrent checkpoints, thermal-safe async SSD spill, live LIFO pause and resume, and `GET /v1/crucible/kv-pool` (`schema_version: 1`) telemetry to both Qwen4 (`qwen4_moe`, `qwen4_dense`) and Flash-Next (`qwen4_exp`) through shared engine code ([qwen4_kv_pool.h](../engine/runtime/qwen4_kv_pool.h), [qsa_kv_slab.h](../engine/runtime/qsa_kv_slab.h), [batch_session.h](../engine/serve/batch_session.h), and [batched_serve.h](../engine/serve/batched_serve.h)).

### Startup memory check

The UMA check estimates the memory for one full request, not the resident memory at startup.
In a paged batch, all streams share one pool for the trunk KV and indexer data.
Both `--fit auto` and `--fit off` use this check.

- The check counts `max(ceil(ctx / 16384), minimum)` segments once per pool.
  The minimum is two segments unless you set `--kv-min-segments` to a positive value.
- Each stream needs its own recurrent state, raw indexer rings, page map and overflow page.
  The check also counts the PLE ring and MTP cache where applicable.
  With `--mtp-window 0`, each MTP cache holds the full context.
- The estimate includes weights, scratch space, the conversation cache and the host reserve.
  The refusal message lists these costs separately from the shared KV pool.

For example, three Qwen4 MoE EXL3 streams at `--ctx 524288` share a budget of 32 segments (10.31 GiB) for trunk KV.
The engine normally starts with two segments (660 MiB) and allocates more as needed.
The budget covers one full context, not three simultaneous full contexts.

The CLI uses conservative estimates for simultaneous requests when it selects a default stream count.
It checks the selected layout separately.
With `--serial`, a positive `--short-streams` or `CRUCIBLE_LOOP_ADAPTER`, the engine uses static KV instead.
The check counts each full slot and each short slot at its own capacity, including verification rows for short slots.

### Qwen4 and Flash-Next exact byte math (FP16 default)

The default FP16 layout has two KV heads of width 256 (2,048 bytes per position per QSA layer).
For Dense models, the estimate uses the KV dimensions, layer count and indexer settings from the checkpoint.
Each 64-token page holds `64` K rows, `64` V rows, and `16` closed 4-token `ik_pool` indexer blocks (`64 % 4 == 0`, so indexer blocks never cross page boundaries).
Each dynamic GPU segment holds `256` pages (`16,384` token-positions; `kQsaSegShift = 8`, zero integer division in HIP kernels), up to `kQsaMaxSegments = 256` (`4,194,304` token-positions).
Dedicated segment table slot `256` (`kQsaOverflowSegId`) holds private per-slot speculative overflow pages.

| Family | Trunk QSA layers | Index dim | Pool dtype | Bytes per 64-token page | Bytes per 256-page segment | O(1) recurrent checkpoint |
|---|---:|---:|---|---:|---:|---:|
| `qwen4_moe` (EXL3 default) | 10 | 128 | BF16 | 1,351,680 | 346,030,080 (330.0 MiB) | 86,876,928 (82.85 MiB) |
| `qwen4_moe` (FP8 / exact) | 10 | 128 | FP32 | 1,392,640 | 356,515,840 (340.0 MiB) | 86,876,928 (82.85 MiB) |
| `qwen4_exp` (Flash-Next EXL3) | 12 | 128 | BF16 | 1,622,016 | 415,236,096 (396.0 MiB) | 152,043,520 (145.0 MiB) |
| `qwen4_exp` (FP8 / exact) | 12 | 128 | FP32 | 1,671,168 | 427,819,008 (408.0 MiB) | 152,043,520 (145.0 MiB) |
| `qwen4_dense` (BF16 pool) | 10 | 256 | BF16 | 1,392,640 | 356,515,840 (340.0 MiB) | per-slot fixed slab |
| `qwen4_dense` (FP32 pool) | 10 | 256 | FP32 | 1,474,560 | 377,487,360 (360.0 MiB) | per-slot fixed slab |

- **Lean startup and dynamic sizing**: the default floor is `min(2, max_segments)` (`660.0 MiB` for `qwen4_moe`, `792.0 MiB` for `qwen4_exp`).
  The pool expands on demand within the available memory above `--host-reserve-mib`.
  Idle contraction preserves usable cold prefixes. Pressure can evict them.
  Before `hipFree`, the engine moves the pages of the segment with `QsaCopyKvPageRowsKernel` and calls `hipStreamSynchronize(0)`.
- **O(1) GDN and PLE recurrent checkpoints**: each slot keeps its fixed-size GDN (`gstate`, `ghist`, `gpend`) and `ple_ring` slab plus its bounded MTP QSA cache (`--mtp-window`). Canonical FP32 recurrent checkpoints attach to 64-token prefix-tree nodes (`SaveRecurrentCheckpointAt`) so concurrent streams and returning turns share all ancestor QSA KV pages with zero copies. In non-exact `auto` cache mode, single-request prefill tail cuts (`> 8` trailing rows) save a checkpoint on a 64-token page boundary. Mid-decode saves every `512` tokens (`8` pages) to prevent synchronous `83` to `145 MiB` GPU-to-host stalls on every 64-token page. Unlike NemoChonk, GLM-5.3, and DeepSeek-V4.1 (which save off-grid turn-end checkpoints), Qwen4 and Flash-Next checkpoint only on 64-token boundaries. Turn end saves any newly completed 64-token tail page before slot release; turns ending mid-page leave up to `511` decode tokens for the next turn's prefill.
- **Tenant, addon, and multimodal isolation**: prefix keys include `StateTenant` (covering abliteration, runtime addons, and RoPE mode) and multimodal image span digests, and match boundaries never split inside an image span.
- **Interleaved prefill LIFO safety**: if an interleaved decode pass pauses the prefilling slot itself via LIFO preemption, `PrefillBetween::abort` stops the remaining trunk layers immediately before touching freed pages.
- **Thermal-safe async SSD spill (`--state-dir`)**: `QsaUnifiedKvController` reuses `KvPageSpillStore` and `SpillBudget` with SHA-256 identity scoping, persistent write-ledger, optional fail-closed NVMe Sensor 2 guard, and batched graceful shutdown flushing.

## Phase 3C unified dynamic paged KV pool for GLM-5.3-Flash

Phase 3C wires `KvPagePool`, `SpillBudget`, `FifoAdmissionController`, and `KvPageSpillStore` into GLM-5.3-Flash (`engine/model/glm5next/kv_pool_layout.h`, `engine/model/glm5next/gpu_state.h`, `engine/model/glm5next/gpu_mla_dsa_kernels.h`, `engine/model/glm5next/gpu_model.h`, `engine/ffi/glm5next_paged_kv.h`, `engine/ffi/glm5next_ffi.hip`, `engine/ffi/glm5next_backend.h`, and `rust/crucible-server/src/cli/{glm5next_fit,memory_fit,uma_fit}.rs`).

### GLM-5.3-Flash exact byte math

GLM-5.3-Flash (`glm5_next`) has 11 target MLA+DSA layers, 1 shared-index MTP draft layer (`index_share_for_mtp_iteration = true`), and 34 KDA linear-attention layers.
The geometry matches [kv_pool_layout.h](../engine/model/glm5next/kv_pool_layout.h) and [glm5next_fit.rs](../rust/crucible-server/src/cli/glm5next_fit.rs).

| Component | Exact formula | Bytes per token | Bytes per 64-token page |
|---|---|---:|---:|
| Target MLA FP8 latent KV (`11` layers) | `11 * (512 + 4)` | 5,676 | 363,264 |
| Target DSA BF16 `kpool=4` index (`11` layers) | `11 * (128 * 2 / 4)` | 704 | 45,056 |
| MTP draft FP8 latent KV (`1` layer, shared index) | `1 * (512 + 4)` | 516 | 33,024 |
| Pure KV and index payload total | `11 * 580 + 516` | 6,896 | 441,344 |

Each dynamic GPU segment holds `512` pages (`32,768` tokens, `225,968,128` bytes, `215.50 MiB`).
Kernels address segment slots with power-of-2 bitshifts (`uint32_t(pid) >> 10`, `uint32_t(pid) & 1023`, and `kpool=4` block shifts) with zero integer division instructions.
Segment table slot `256` holds private per-slot speculative overflow pages.
Sessions start with `min_segments = 2` (`1,024` pages, `431.00 MiB`) and expand up to `max_segments = 256` as host headroom above `--host-reserve-mib` permits.

### O(1) KDA recurrent state and multi-stream defaults

Each active GLM-5.3-Flash slot holds O(1) fixed device state outside the paged KV pool:

- `34` KDA layers (short-conv buffer plus BF16 recurrent state): `81,330,176` bytes.
- `11` MLA rolling DSA tails (`2 * 4 * 128 * 4` bytes per layer): `45,056` bytes.
- Final FP32 hidden state (`4,096 * 4` bytes): `16,384` bytes.
- Total fixed per-slot state and KDA turn checkpoint payload: `81,391,616` bytes (`77.62 MiB`).

Shifted draft page alignment (`pos_shift = 1` on MTP layers) stores MTP row `mpos` at logical slot `mpos + 1` so completed 64-token prefix pages stay immutable across target and draft branches.
O(1) fixed per-slot state unlocks `8` default concurrent streams on 128 GB UMA hosts (`4` on 96 GB hosts, `2` on smaller hosts) with automatic step-down when available memory admits fewer streams.
`Glm5NextHostServe` exposes `kv_pool_status` (`ready.kv_pool: true`) so `GET /v1/crucible/kv-pool` serves `schema_version: 1` telemetry with `model: "glm-5.3-flash"` and `psi_some_avg10: null` when PSI data is absent.

## Phase 3D unified dynamic paged KV pool for DeepSeek-V4.1

Phase 3D brings the shared dynamic paged KV pool to DeepSeek-V4.1-Flash (`deepseek_v41`) as the default GPU serving layout, matching Mistral 5 Nano, Qwen4, Flash-Next, and GLM-5.3-Flash with zero new `CRUCIBLE_*` switches.

Files:

- [kv_pool_layout.h](../engine/model/deepseekv41/kv_pool_layout.h): geometry, GPU page IDs `(segment << 13) | local`, and the segment tables.
- [kv_paging.h](../engine/model/deepseekv41/kv_paging.h): leaf row addressing (`Dsv41KvPaging`, `Dsv41RowPtr`) shared by host code and kernels.
- [deepseekv41_paged_kv.h](../engine/ffi/deepseekv41_paged_kv.h): `Dsv41PagedKvManager` (admission, prefix pages, turn checkpoints, SSD spill, LIFO pause, idle shrink, telemetry JSON).
- [deepseekv41_gpu_paged_storage.h](../engine/ffi/deepseekv41_gpu_paged_storage.h): `Dsv41GpuPagedStorage`, the manager storage on `Dsv41UnifiedKvSlab` and paged `Dsv41DeviceState` slots.
- [memory_fit.rs](../rust/crucible-server/src/cli/memory_fit.rs) and [uma_fit.rs](../rust/crucible-server/src/cli/uma_fit.rs): byte-exact pooled UMA sizing and multi-stream default ladder.

### DeepSeek-V4.1-Flash exact byte math

Only the compressed attention rows and the indexer rows go into pool pages.
The sliding-window rings, the DSpark windows, the compressor partial groups and the Engram n-gram tail stay in a fixed per-slot state.
That fixed state is also the O(1) turn checkpoint.
Each compression ratio is a power of two that divides 64, so a compressed group never crosses a page.

| Component (native FP4/FP8 tier) | Rows per 64-token page | Bytes per page |
|---|---:|---:|
| KV sources with ratio 2 (`3` sources, `288 B` compressed + `68 B` index rows) | 32 each | 34,176 |
| KV source with ratio 1 (`1` source) | 64 | 22,784 |
| Page payload total | | 56,960 |

- Segment: `4,096` pages (`262,144` tokens) in one `hipMalloc` of `233,308,160` bytes (`222.50 MiB`).
- Startup pool floor: `2` segments (`8,192` pages, `524,288` tokens, `445.00 MiB`), expanding on demand up to `max_segments = 256` within host UMA and GPU GTT headroom above `--host-reserve-mib`.
- Fixed slot state: `2,930,688` bytes. Verify rollback buffer: `305,152` bytes (`3,235,840` bytes combined per slot with DSpark).
- Turn checkpoint: `2,930,700` bytes (fixed state plus a 3-token Engram tail). Encoder-only checkpoint: `1,376,268` bytes.
- Segment table slot `256` holds one private overflow page per slot.

### Device paging

- `Dsv41KvBank` and the store kernels resolve each row through an optional slot page table. A null table keeps the flat layout for internal C++ bit-exact parity tests (`SessionConfig::kv_pool_enabled = false`).
- The page table has `capacity + 1` entries. Unused entries point at the slot overflow page, so a decode write past the bound pages is safe. The manager then moves those rows into a new page (`CopyOverflowToPage`).
- The page table and the segment table stay at fixed device addresses and change in place, so captured graphs stay valid.
- Page copies, extract, restore and partial tail transfers use `hipMemcpyAsync`. There are no new copy kernels.
- The decode path reads `CheapClock()` (one steady clock read and one lock-free atomic thermal read; zero sysfs or procfs reads, issue #168). Maintenance and release spill paths call `NowClock()` to refresh wall calendar day and temperature.
- The pool counts active and cold pages against the idle cap, `(segments - 1) * pages_per_segment / 2` (same rule as #176).

### Serve session wiring and telemetry

- **Default-on dynamic pool**: DeepSeek-V4.1 GPU sessions enable the unified dynamic paged KV pool by default (`pages_per_segment = 4096`, `min_segments = 2` clamped to `max_segments`, `max_segments` auto-fit from host UMA and DRM GTT headroom). Optional serve flags `--kv-pages-per-segment N`, `--kv-pool-pages N`, `--kv-min-segments N`, and `--kv-max-segments N` override the defaults with zero new `CRUCIBLE_*` switches.
- **Telemetry**: the ready event carries `"kv_pool":true`, and `kv_pool_status` serves `GET /v1/crucible/kv-pool` (`schema_version: 1`, `model: "deepseek-v4.1-flash"`, `psi_some_avg10: null` when PSI is absent).
- **Async SSD spill**: `--state-dir` enables wear-capped, optionally temperature-limited async SSD spill and reload scoped by checkpoint, layer count, DSpark layout, and SHA-256 content digest of the Engram token map.
- **LIFO preemption and ceilings**: before every `Step`, `VerifyStep`, and `SpecStep`, `PrepareDecodeSlots` reserves capacity via `EnsureCapacityForStep`, speculative verification clamps drafts via `ClampSpeculativeDraftsToCapacity`, and surviving commits run in ascending admit order with live LIFO preemption (`"event":"paused"`, `"reason":"kv_pool_lifo"`). A sole active sequence hitting the hard ceiling ends cleanly with `finish_reason: "length"` and `pool_limit: true` (never combined with `finish_reason: "stop"`).
- **Prefix sharing and routed thinking**: completed prompt pages canonicalize into the shared radix tree; decode blocks under routed thinking (`think_moe_top_k > 0`) stay private so dynamically switched expert widths never enter shared prefixes. A DSpark request reuses a checkpoint without a valid MTP window when its suffix is at least one sliding window (`Dsv41SnapshotEligible`).
- **Rust UMA sizing**: [memory_fit.rs](../rust/crucible-server/src/cli/memory_fit.rs) mirrors `kv_pool_layout.h` byte-for-byte (`56,960 B` page, `233,308,160 B` default segment, `3,235,840 B` fixed slot + rollback), and [uma_fit.rs](../rust/crucible-server/src/cli/uma_fit.rs) unlocks up to `8` concurrent streams on 128 GB UMA hosts (`4` on 96 GB, `2` on smaller hosts) with automatic step-down.

### Phase 3D verification

- [test_deepseekv41_unified_kv.cc](../tests/deepseekv41/test_deepseekv41_unified_kv.cc): host suites, normal and ASan+UBSan clean, covering Flash byte math, dynamic expand/shrink/relocation, #176 idle threshold, routed-thinking non-canonicalization, fresh thermal + stale-sampler fail-closed spill guards, LIFO pause event emission, matched in-RAM checkpoint pinning across SSD reload, orphan off-grid checkpoint pruning, CLI flag validation and UMA/GTT/expert-arena headroom, Engram token map SHA-256 content hashing, overflow-segment bounds, and protected-tier flag propagation on tail shrink.
- [test_deepseekv41_paged_kernels_gpu.hip](../tests/deepseekv41/test_deepseekv41_paged_kernels_gpu.hip): Flash HD=512 attention (scalar, WMMA 16/32, prefill, staged expansion, split, batched) and indexer (tiled, byte, IU4). Paged and flat outputs are bit-identical (`4,044,096` values per mode) for both tiers at 32 and 64 rows per page.
- [test_deepseekv41_unified_kv_gpu.hip](../tests/deepseekv41/test_deepseekv41_unified_kv_gpu.hip): synthetic model on dirty, scattered pages across segments, full buffer-by-buffer checkpoint restore checks, `TestServeSessionPagedVsFlat` (`295,936` bit-identical logits in default and `CRUCIBLE_EXACT=1` modes), and `TestServeSessionLifoPreemptionAndPoolLimit` (live GPU 2-stream LIFO preemption under `Step` and `VerifyStep` plus single-session `pool_limit` ceiling).
- [test_deepseekv41_e2e_synthetic.hip](../tests/deepseekv41/test_deepseekv41_e2e_synthetic.hip): plugin ABI serve checks confirming default-on `kv_pool:true` and `kv_pool_status` parity against small-segment `--state-dir` runs.
- Register spill audit (`tools/kernel_regs.py check-spills` on `libcrucible_deepseekv41.so`): `234` kernels, `0` with scratch or spills.

## Verification

Phase 2A, Phase 2B, and Phase 2C pass CPU unit tests (normal and AddressSanitizer plus UndefinedBehaviorSanitizer builds), the full Rust test and Clippy suite, the switch ratchet (`SWITCH_CEILING = 68`), and live GPU silicon gates:

- [kv_page_pool_test.cpp](../tests/kv_page_pool_test.cpp) (14 suites, ASan+UBSan clean): exact Mistral 5 Nano byte math, page conservation, zero use-after-evict, CoW fork and same-call deduplication, `ReloadColdPage`, tenant and multimodal image isolation, probation-first eviction, urgent allocation exactness, `SpillBudget` wear/rate/queue/thermal guards, strict FIFO anti-starvation, deadlock-freedom under 16 growing sequences, a 60,000-step randomized fuzzer, and a 20,000-step dynamic segment expand/shrink/relocation fuzzer (`expands=1680`, `shrinks=1677`, `relocs=36`).
- [test_session.cc](../tests/nemochonk/test_session.cc) and [test_serve.cc](../tests/nemochonk/test_serve.cc) (10/10 NemoChonk CPU CTests pass): 1 to 16 concurrent streams at 1M context, unified paged prefix sharing, abliteration tenant isolation, async SSD spill and SHA-256 reload, thermal drop at `>= 73.0 C`, FIFO admission, dynamic segment expand/shrink/relocation, LIFO multi-session pause, single-session `pool_limit` length ceiling, and `kv_pool_status` JSON telemetry.
- Rust `cargo test` (`929` unit tests plus integration and doc tests pass) and `cargo clippy --all-targets -- -D warnings` (clean): LIFO pause/resume token continuity and cancel-while-paused cleanup, single-session `pool_limit` completion, UMA multi-stream defaults across 64 GB / 96 GB / 128 GB hosts, `BackendRef::kv_pool_snapshot` forwarding, and `GET /v1/crucible/kv-pool` auth, local-host, non-pooled fallback, and pooled schema checks.
- Live GPU silicon gates (as of Phase 2C on gfx1151, 128 GB UMA host):
  - Register spill audit (`llvm-readelf --notes` on extracted gfx1151 fatbin of `libcrucible_nemochonk.so`): `446` kernels checked, `0` SGPR spills, `0` VGPR spills, `0` private stack bytes.
  - Bitwise parity: `nemochonk_dsa_gpu` (`capacity=1048576`), `nemochonk_ops_gpu` (`max_abs=0`), `nemochonk_tree_gpu` (`pos=62, 2046, 2110`), `nemochonk_cache_gpu` (`n=83, 125, 26718`), and `nemochonk_rollback_gpu` (`T=0` `sha256=967110ae4edc089279dc4a5749054a871c6f897065ff2841aa0d2225b90ba12c` and `T=0.7` `sha256=0a607bc7e8284e6fb24b000171d197e48a2fcf237b3719c6c5360af6452c0d13`, `12,582,912` logits, `0.0000` nats KLD, single and `--batch` `slots=4,8`) all pass with bitwise match.
  - `nemochonk_unified_kv_gpu` passes all 6 suites: `C=1..16` concurrency soak (`16/16` streams bitwise-exact vs `C=1`), async SSD spill with SHA-256 reload parity, thermal O(1) drop at `>= 73.0 C`, strict FIFO admission under an 8-page pool, live runtime abliteration mixed-batch parity with `AblatedTenant` isolation, dynamic GPU segment expand/shrink (`1 -> 4 -> 1` segments, `16/16` tokens bitwise-exact after active-page relocation + `hipFree`), live GPU LIFO pause and resume (`8/8` tokens bitwise-exact), and single-session hard ceiling (`finish_reason: "length"`, `pool_limit: true`).
  - Live `crucible serve` HTTP verification: omitted `--streams` starts with `8` streams and `2` initial segments (`0.79 GiB`); non-local `Host` returns HTTP `403`; concurrent 3-stream shared-prefix SSE probe reports live `active_streams=3`, `pages_active=9`, `pages_shared=3`, `dedup_saved_tokens=384`, `prefix_page_hits=9`, `hit_rate=0.5625`, and NVMe Sensor 2 peak `48.9 C`.
  - A/B/B/A decode throughput vs Phase 2B (`2116724`, 8-stream server, 256 generated tokens, 6 timed runs per arm, exact `T=0` output parity): `T=0` measures `66.94` vs `66.94` tok/s (`-0.01%` delta); `T=1` measures `71.04` vs `71.04` tok/s (`+0.01%` delta); NVMe Sensor 2 peak `55.9 C`. Single-stream paged `nemochonk_unified_kv_gpu` measures `90.05` tok/s (`T=0 spec=5`) and `89.48` tok/s (`T=1 spec=3`).
Phase 3A (Qwen4 and Flash-Next) passes CPU unit tests (normal and AddressSanitizer plus UndefinedBehaviorSanitizer builds), the full Rust test and Clippy suite, the switch ratchet (`SWITCH_CEILING = 68`), hygiene and secret scans, and live GPU silicon gates on gfx1151 (128 GB UMA host):

- [qwen4_unified_kv_test.cpp](../tests/qwen4_unified_kv_test.cpp) (7/7 suites, ASan+UBSan clean): exact FP16-default byte math across `qwen4_moe`, `qwen4_exp`, and `qwen4_dense`, dynamic segment expand/shrink/relocation and OOM rollback, content-addressed 64-token prefix sharing with O(1) recurrent checkpoint restore and abliteration/bypass isolation, thermal-safe async SSD spill and SHA-256 reload with `73.0 C` fail-closed drop, LIFO pause and single-session `pool_limit` with speculative overflow promotion, `schema_version: 1` `KvPoolStatusJson` sanitization, and end-to-end `BatchSession` plus `BatchCommandLoop` integration including interleaved prefill LIFO abort.
- [kv_page_pool_test.cpp](../tests/kv_page_pool_test.cpp) (14/14 suites, ASan+UBSan clean) and [batch_session_test.cpp](../tests/batch_session_test.cpp) (ASan+UBSan clean) pass.
- Rust `cargo test` (`931` unit tests plus all integration and doc tests, including Qwen4 FP16-default paged geometry checks in [uma_fit.rs](../rust/crucible-server/src/cli/uma_fit.rs)) and `cargo clippy --all-targets -- -D warnings` pass.
- Live GPU silicon gates on `Qwen4-35B-A3B-EXL3-5.05bpw` (as of Phase 3A on gfx1151, 128 GB UMA host):
  - Register spill audit (`llvm-readelf --notes` on extracted gfx1151 fatbin of `libcrucible_qwen4.so`): `541` kernels total; `0` SGPR spills, `0` VGPR spills, and `0` private stack bytes across all QSA, paged KV, prefill, decode, relocation, and serialization kernels.
  - Bit-exact KLD parity vs `v0.48.1` (`main`) across `T=0` greedy, shared-prefix cold/hit, and sampled (`T=0.8`, `seed=42`) prompts: `100%` exact text and reasoning match, `max_kld = 0.000000 nats`, `page_bytes = 1,351,680` (`FP16` default).
  - Live dynamic GPU segment expansion (`2 -> 3`), `QsaCopyKvPageRowsKernel` relocation of `8` active pages out of segment `2`, `45 s` idle hysteresis tail contraction (`3 -> 2`) with `hipStreamSynchronize(0)` and `hipFree`, and `25/25` decoded tokens bitwise-exact (`0.000000 nats`).
  - Live single-session hard ceiling (`1` segment = `256` pages = `16,384` tokens): completes cleanly with `finish_reason: "length"` and `pool_limit: true`.
  - Live HTTP `C=8` concurrent soak and `GET /v1/crucible/kv-pool`: `prefix_page_hits = 104`, `hit_rate = 0.8254`, live mid-flight `active_streams = 8`, `active_shared_pages = 13`, `dedup_saved_tokens = 5,824`, `spill.state = "idle"`, `nvme_throttle_c = 73.0`, zero path/prompt/tenant leaks.
  - Live cross-restart async SSD spill and SHA-256 reload (`--state-dir`): `27` state files persisted on graceful shutdown; fresh server reloaded `13` pages (`prefix_page_hits = 13`, `hit_rate = 0.9286`) with bitwise-exact output.
  - Live HTTP SSE mid-generation LIFO pause and resume under a 1-segment (`16,384`-token) pool: `preemptions = 1`, resumed stream `100%` bitwise-identical to solo unpaused baseline.
  - A/B/B/A decode throughput vs `v0.48.1` baseline (`128` generated tokens per stream): `C=1` `95.44` vs `97.07` tok/s (`-1.67%` delta); `C=4` `257.59` vs `262.25` tok/s (`-1.78%` delta), within the `< 2%` gate.
  - Flash-Next (`qwen4_exp`, `Qwen3.8-Flash-Next-exl3-3.05bpw_h5_ng5`, `libcrucible_flashnext.so`, 12 QSA layers): `316` kernels total with `0` spills across all QSA, paged KV, prefill, decode, relocation, and serialization kernels; `0.000000 nats` KLD and `100%` exact output parity (`T=0` and sampled `T=0.8`, `seed=42`) vs `v0.48.1`; live `GET /v1/crucible/kv-pool` reports `page_bytes = 1,622,016` (`FP16` default), `segment_bytes = 415,236,096`, `pages_per_segment = 256`.
  - NVMe Sensor 2 peak across all live GPU silicon gates: `34.9 C` on Qwen4 and `44.9 C` on Flash-Next (below `73.0 C` limit).

Phase 3C GLM-5.3-Flash CPU, sanitizer, Rust, and live GPU silicon gates (as of `feat/unified-kv-glm5next` on gfx1151, 128 GB UMA host):

- [test_glm5next_unified_kv.cc](../tests/glm5next/test_glm5next_unified_kv.cc) (7 suites, normal plus ASan+UBSan clean) and all 11 GLM-5.3-Flash plus `kv_page_pool_test` CPU CTests (including `glm5next_plugin_abi_test`) pass: exact Flash byte math (`441,344 B/page`, `225,968,128 B/segment`, `81,391,616 B` KDA checkpoint), dynamic expand with non-fatal OOM rollback and shrink relocation, prefix sharing with tenant isolation, async SSD spill/reload and `73.0 C` thermal drop, LIFO pause/resume and single-session `pool_limit: true`, `written_tokens` canonicalization guard, exact 64-token-multiple prompt cap (`prompt.size() - 1`), cumulative batch capacity reservation, and speculative verification capacity clamping.
- Rust `cargo test --lib` (`982` tests: `52` `crucible-chat` plus `930` `crucible-server`) and `cargo clippy --all-targets -- -D warnings` pass.
- Register spill audit (`tools/kernel_regs.py check-spills` on `libcrucible_glm5next.so`): `261` kernels checked, `0` kernels with scratch or spills.
- Full-vocab KLD parity (flat contiguous baseline vs multi-segment paged layout across 16 steps): `2,478,080` logits checked, `max_abs = 0.00000000`, `max_kld = 0.00000000` nats.
- `crucible_plugin_v1` token parity vs `v0.49.0` (`6ba3a52`): `32/32` tokens bitwise exact across `T=0 spec=0`, `T=0 spec=3`, and `T=0.7 seed=42 spec=3` (both within a page and crossing `pos=64`).
- Live 6-suite GPU silicon verification on `GLM-5.3-Flash-EXL3-91GB`: dynamic GPU segment expand (`1 -> 4 -> 2` segments, `expands=3`, `shrinks=2`) with active-page relocation and `hipFree` (`16/16` tokens and logits bitwise exact), `C=8` concurrent `spec=3` soak (`8/8` streams `16/16` tokens bitwise exact, `active_shared_pages=2`, `dedup_saved_tokens=384`), async SSD spill and SHA-256 reload (tokens and logits bitwise exact, including idle-shrink `.kvp` plus `.gdp` reload), live LIFO pause and resume (`8/8` tokens bitwise exact), single-session ceiling (`finish_reason: "length"`, `pool_limit: true`), and sampled `C=4` (`T=0.7 seed=42 spec=3`, `4/4` streams bitwise exact).
- Live `crucible serve` HTTP verification: omitted `--streams` starts with `8` streams and `2` initial segments (`431.00 MiB`, `max_segments=59`); concurrent `C=4` shared-prefix soak polls `GET /v1/crucible/kv-pool` (`schema_version: 1`, `model: "glm-5.3-flash"`, `peak_active=4`, `peak_shared_pages=1`, `peak_dedup_tokens=192`, `prefix_hits=6`, `hit_rate=0.3000`).
- A/B/B/A decode throughput vs `v0.49.0` (`--streams 4`, 256 generated tokens, 3 runs per arm across A1/B1/B2/A2, exact 256-token `T=0` output parity): `T=0` measures `29.06` vs `29.10` tok/s (`-0.14%` delta); `T=0.7` measures `28.51` vs `28.45` tok/s (`+0.20%` delta); NVMe Sensor 2 peak `60.9 C` (`< 73.0 C`).
