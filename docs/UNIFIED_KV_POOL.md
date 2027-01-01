# Unified Dynamic Paged KV Pool Architecture

This document specifies Crucible's unified dynamic paged KV pool.
The shared core lives in [kv_page_pool.h](../engine/runtime/kv_page_pool.h), [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h), [kv_page_pool_admission.h](../engine/runtime/kv_page_pool_admission.h), and [kv_segment_controller.h](../engine/runtime/kv_segment_controller.h).
The eight paged families include Mistral 5 Nano (`nemochonk`), Qwen4 (`qwen4`), Flash-Next (`flashnext`), and GLM-5.3-Flash (`glm5next`).
They also include DeepSeek-V4.1-Flash (`deepseekv41`), Hy4.1-flash (`hy4flash`), Inkling 2 (`inkling2`), and Muse-Glimmer (`muse_glimmer`).

## Problem and design principle

Static per-slot KV arenas divide unified memory into fixed buffers at startup.
A short prompt leaves unused capacity in its slot, while a long conversation hits its slot limit even when other slots are free.

The unified paged KV pool replaces fixed per-slot arenas with one shared pool of 64-token pages allocated in power-of-2 GPU segments.
Each active sequence allocates only the pages that its current tokens need.
Idle cached prefixes remain in the same pool as cold pages until eviction or contraction removes them.

## Physical page lifecycle and conservation invariant

Every physical page `page_id` in `[0, total_pages)` belongs to one of four disjoint states:

1. `Free`: on the free list (`active_ref == 0`, not in prefix tree, not spilling).
2. `Active`: pinned by one or more active sequences (`active_ref >= 1`), counted once in `active_unique_pages`.
3. `ColdCached`: cached in the prefix tree with `active_ref == 0` and not spilling.
4. `Spilling`: detached from the prefix tree and held in RAM until an async SSD write finishes.

The conservation invariant holds after every operation:

```text
free_pages + active_unique_pages + cold_cached_pages + spilling_pages == total_pages
```

### Zero-copy prefix page tree and tenant isolation

Completed 64-token pages are immutable and live in a block-hash radix trie keyed by:

```text
PageKey = (tenant_id, prefix_block_hash, image_digest)
```

- `tenant_id` is the 32-byte `StateTenant` from [tenant.h](../engine/runtime/tenant.h). Stock requests use `kLocalTenant`. Abliterated requests derive `AblatedTenant(tenant)` from [ablate_request.h](../engine/runtime/ablate_request.h), so stock and abliterated prefixes stay isolated.
- `image_digest` hashes `(offset, end, height, width, sha256_rgb)` for each valid image span overlapping that 64-token block. Text-only blocks use an all-zero digest.
- `prefix_block_hash` chains SHA-256 over `"crucible-kv-page-v1"`, `tenant_id`, parent `prefix_block_hash`, block tokens, and `image_digest`. Lookup also verifies exact token equality.

### Copy-on-Write on partial-page fork and deduplication

An active sequence mutates a physical page in place only when `active_ref == 1` and the page is unindexed.
`ForkSequence` shares all full and partial pages with zero copies by incrementing `active_ref`.
On the first write to a shared partial tail page (`AppendTokens`), `KvPagePool` allocates a private page and copies the partial tokens.
It then decrements `active_ref` on the original page, appends the new tokens, and reports `CowCopyDesc` (`src_page_id`, `dst_page_id`, `partial_len`) in `GrowResult`.
When a private tail page reaches 64 tokens, `KvPagePool` checks `hash_index_`. If an identical full page exists, the sequence shares the canonical page and frees the duplicate page immediately.

### Cold-leaf eviction order

Only cold leaves (no active references or children) can leave. Active sequences pin their ancestors.
Two lists order leaves by the release that made them cold.

1. `probation_leaves_` holds single-use pages.
2. `protected_leaves_` holds pages promoted by a prefix hit or fork.

Removing a leaf makes its cold parent eligible at its original age.
Contraction takes the oldest leaf across both lists, trimming one conversation from the end.

Allocation takes probation pages first. It considers the oldest leaf and up to 32 more in that tier.
It avoids shared checkpoints and `hot_large` sequences (at least 100,000 proven tokens) when possible.
Among the remaining leaves, it takes the first without a restore point.
Otherwise it minimizes estimated replay work per byte, oldest first on ties.
The estimate looks back up to 1,024 pages (65,536 tokens) for a resident grid checkpoint or matching partial tail.
It counts dependent tails and excludes shared pages from the byte cost.

A prompt can resume only at a stored checkpoint.
When a checkpoint leaves the host store, pages that only this checkpoint made usable give no hit.
Without `--state-dir`, maintenance finds these pages at most once a second and marks them expired.
Expired pages leave before every usable page.
With `--state-dir`, the disk can hold a checkpoint for them, so they keep their place in the order.

## Disk layout and restart

In paged mode, all eight paged families write to `kv_pages_v1/<identity>/` under `--state-dir`.
Each `.kvp` file holds 64 tokens (for example, `411,904` payload bytes on NemoChonk, `2,097,152` on Inkling 2 Mini, or `851,968` on Muse-Glimmer-1.5-30B).
Each `.gdp` file holds a turn checkpoint: GDP for NemoChonk, KDA for GLM-5.3, or GDN and PLE for Qwen4 and Flash-Next.
DeepSeek-V4.1 stores sliding-window and Engram state, and Hy4.1-flash stores SWA rings, indexer tails, and Engram history.
Inkling 2 stores sliding-window rings and FP32 short-convolution history, and Muse-Glimmer stores sliding-window rings.
See [Conversation cache](CONVERSATION_CACHE.md) for host-cache requirements and static-slot fallback paths (`CRUCIBLE_EXACT=1` keeps paged families on the unified paged KV pool).

`--state-disk-gib` covers this folder, the `kv_pages_v1/` folders of other identities, and legacy state folders.
The store removes unused folders of other identities before its own pages, at startup and before each write ([state_siblings.h](../engine/runtime/state_siblings.h)).
See [The disk limit covers the whole state folder](CONVERSATION_CACHE.md#the-disk-limit-covers-the-whole-state-folder).

NemoChonk, GLM-5.3, DeepSeek-V4.1, Hy4.1-flash, Inkling 2, and Muse-Glimmer save checkpoints at full 64-token page boundaries and keep exact partial states in RAM.
Before a disk read, controllers check the in-memory file index.
They load only contiguous pages through the last usable checkpoint, or through a matching partial state in RAM.
If pages exist without a checkpoint, the server logs `restore_miss reason=no_checkpoint` and reads zero pages.

On prefix reuse, the pool writes proven cold pages without eviction. It can also write pages on eviction.
At a clean stop, the server finishes queued writes and tries to save more cold pages in small batches.
The temperature, daily write budget, queue size, and write rate limit all three paths.
The pool retries a blocked checkpoint on a later maintenance pass, even when the page is already on disk.
When queued checkpoints fill the allowance, background eviction leaves the next checkpoint page in RAM for a later pass.
At shutdown, the pool checks protected pages again (Qwen4 and Flash-Next also check probation pages), queuing up to 1,024 pages in batches of 16.
It stops adding batches after two seconds or when guards stop progress, and flushes every accepted batch before exit.

## Rate-limited, wear-capped, and thermally gated async SSD spill

`SpillBudget` in [kv_spill_budget.h](../engine/runtime/kv_spill_budget.h) evaluates each background cold-leaf spill in O(1) through four guards in order:

1. **NVMe thermal gate**: `--state-disk-max-temp-c N` (default `0`, off) requires a finite temperature below `N` C. Higher or non-finite readings return `SpillDecision::DropThermal`.
2. **Daily write wear cap**: enforces `daily_write_cap_bytes` (`--state-disk-write-gib-per-day`, default `300 GiB`) across completed and in-flight writes (`SpillDecision::DropWriteCap`). `0` makes the tier read-only. Calendar `day_id` advances only forward so backward clock jumps never reset counters.
3. **Queue limits**: eviction and write-through share `max_pending_pages` and `max_pending_bytes`. Checkpoints use a separate 256 MiB allowance (512 MiB for Qwen4 and Flash-Next).
4. **Instantaneous MB/s token bucket**: refills at `max_rate_bytes_per_sec` up to `burst_bytes`, returning `SpillDecision::DropRateLimited` when tokens fall below `page_bytes`.

`--state-disk-write-gib-per-day unlimited` removes only the daily limit while still recording completed writes.
`GET /v1/crucible/kv-pool` reports `spill.daily_budget_bytes` as `null` (unlimited), `0` (read-only), or the byte limit.

With a positive temperature limit, the pool resolves the backing storage of `--state-dir` at startup. With the gate off, `nvme_throttle_c` is `0` and `nvme_temp_c` is `null`.

- For local NVMe storage, the pool reads the highest Sensor 2 temperature across backing controllers (or the highest available sensor if Sensor 2 is absent). A missing or unreadable required sensor stops spills.
- For confirmed non-NVMe storage (including NFS and tmpfs), the pool skips polling and reports a nominal `40.0 C`.
- For an unknown destination (such as containers hiding block topology or unenumerable ZFS pools), the pool scans host NVMe sensors.

In `GET /v1/crucible/kv-pool`, `spill.pages_dropped_total` sums `dropped_thermal`, `dropped_write_cap`, `dropped_queue_full`, and `dropped_rate_limited`, including checkpoint writes and retries.
Each pool logs cumulative counts to stderr on a rejection at most once every 30 seconds.

An accepted write can still fail on the disk. `spill.write_failures_total` counts the failed page and checkpoint writes, and `spill.last_write_error` gives the reason of the newest one.
The reason stays after later writes succeed, and is `null` before the first failure:

| Reason | Cause |
|---|---|
| `full` | The disk or the disk quota has no space. |
| `io errno=N` | The system refused to open, write, close, or rename the file. `13` means no permission, and `5` means an I/O error. |
| `budget` | The file does not fit in `--state-disk-gib`, next to the files that the store cannot remove. |
| `memory` | The server had no memory for the write. |
| `fault` | Another error in the server. |

The server logs `kv-pool: spill write failed reason=...` once for each run of failed writes. The next good write ends the run.
`spill.pages_reloaded_total` counts the pages that the pool read back from the disk, and `spill.checkpoints_reloaded_total` counts the checkpoints.

Accepted spills issue a `SpillTicket` bound to `(budget_id, ticket_id)`; `Complete` rejects duplicate or cross-budget tickets.
Background eviction calls `EvictOneColdLeaf(clock, true)`. When guards allow the write, the page moves from `ColdCached` to `Spilling`; otherwise it drops directly to `Free` in O(1).
Urgent allocation (`AllocateUrgentPages`) evicts only the exact deficit directly to `Free` (`allow_spill = false`).
`CompleteSpill` returns finished or failed spills from `Spilling` to `Free` in O(1).

## Strict FIFO admission and deadlock-free LIFO preemption

`FifoAdmissionController` in [kv_page_pool_admission.h](../engine/runtime/kv_page_pool_admission.h) manages admission on top of `KvPagePool`:

1. **Strict FIFO queue with head reservation**: every request enters the back of the queue. `TryAdmitFront` inspects only the front request, and `ForkSequence` refuses new forks while any request waits. Prompts larger than `MaxTotalPages()` return `AdmitStatus::RejectedExceedsPool` immediately. Prompts larger than current `total_pages` but within `MaxTotalPages()` queue or trigger segment expansion.
2. **Prefix-aware capacity check**: `PlanPrefix` computes `cold_matched_pages` and `new_pages_needed` before opening a sequence. Admission requires `free_pages + (cold_cached_pages - cold_matched_pages) >= new_pages_needed` and pins matched pages first.
3. **Deadlock-free LIFO preemption**: when active sequences fill 100 percent of capacity with zero evictable cold pages, `AppendTokens` preempts newer active sequences in LIFO order.
   If the growing sequence is newest and another sequence is active, it preempts itself.
   Preempted sequences release active pages, keep full prefix pages in `ColdCached` where room allows, and re-enter the FIFO queue in original `arrival_order`.
   A `completion_epoch` guard prevents re-admission until an active sequence finishes or cancels, or zero active sequences remain.
   Because the oldest active sequence is never preempted, every sequence that fits in `MaxTotalPages()` completes without deadlock.

## Dynamic GPU segments, LIFO pause and resume, and telemetry API

### Chunked dynamic GPU segments

All eight paged families manage KV memory in GPU segments (up to `256` segments).
Six families use power-of-2 segments, encoded `int32_t` page IDs, and a shared 257-slot segment table.
Those families are Mistral 5 Nano, Qwen4, Flash-Next, GLM-5.3, DeepSeek-V4.1, and Hy4.1-flash; slot `256` holds their overflow pages.
Inkling 2 and Muse-Glimmer use per-request `uint8_t**` pointer tables instead of encoded IDs.
See [Direct pointer tables vs encoded page IDs](#direct-pointer-tables-vs-encoded-page-ids).

- **On-demand expansion**: the engine expands when allocatable free and evictable pages fall below demand and host headroom (`MemAvailable - CmaFree`) stays above the reserve.
  It allocates a new segment with `hipMalloc`, updates device tables in place, and registers its pages.
- **Segment floor**: `--kv-min-segments N` (range `0` to `256`) sets the minimum resident segments at startup and during contraction.
  `0` selects the model default: `1` segment on Mistral 5 Nano and `2` segments on the other seven paged families.
- **Idle contraction**: `--kv-idle-shrink-seconds` sets the delay (default `45`, `0` disables it).
  Throughout the delay, active unique pages plus usable cold pages (`active_unique_pages + cold_cached_pages - expired_cold_pages_`) must occupy at most half the remaining segments.
  The pool moves active and usable cold pages of the last segment to earlier segments, then releases the segment.
  Free pages and expired pages must give them enough room. Idle contraction never evicts a page that a prompt can use.
- **Cold page age limit**: `--kv-cold-max-idle-seconds N` (default `0`, off) lets idle contraction evict cold pages unused for `N` seconds without a disk write (`stats.idle_shrink_evicted_pages`).
  Hits or disk reloads reset age.
  Age counts from the first maintenance step (about every 10 seconds when idle, or on `GET /v1/crucible/kv-pool` with no open request).
  Expired pages do not count toward the half-capacity rule.
  When idle with no active requests, contraction releases all unused segments down to the floor in one step.
  The server rejects a positive value together with `--kv-idle-shrink-seconds 0`.
- **Memory pressure**: when available memory falls below the reserve, the pool contracts immediately until memory recovers.
  Above the reserve, PSI contraction releases at most one segment every 10 seconds when `full avg10 >= 10`.
  It also fires when `some avg10 >= 10` within four segments of the reserve, checking both host `MemAvailable` and GPU free memory when available.
  The pool relocates active and cold pages of the last segment before releasing it.
  It evicts only the cold pages that have no room in earlier segments, without a disk write: expired pages first, then pages of the least recently used conversation in any segment.
  The `stats` counters count all cold pages that contraction evicts, including pages in other segments (`stats.pressure_shrink_evicted_pages`).
  The pool logs eviction counts and the reason to stderr at most once every 30 seconds.
- **On-demand release**: `POST /v1/crucible/kv-pool/release` contracts the pool immediately under normal pressure (see [On-demand release](#on-demand-release-post-v1cruciblekv-poolrelease)).

### Live mid-generation LIFO pause and resume

When concurrent sequences hit the pool ceiling with no expansion or cold eviction available, the engine pauses the newest active sequence (LIFO):

- The engine emits a `paused` event, optionally spills completed pages to `--state-dir`, and releases the paused sequence's GPU pages.
- [batch.rs](../rust/crucible-server/src/sched/batch.rs) keeps the HTTP/SSE stream open with `: keepalive` heartbeats while the request waits in `PausedLifo`.
- When an older sequence frees pages, the scheduler re-opens the paused request with `prompt + generated_tokens` and `remaining_max_tokens`.
  It reuses cached prefix pages and continues the stream with zero lost or duplicated tokens.
- A single active sequence that hits the hard ceiling ends cleanly with `finish_reason: "length"` and `pool_limit: true`. On Qwen4 and Flash-Next, a sequence exceeding maximum pool capacity ends the same way without pausing other sequences.
- Client disconnects during `PausedLifo` or `QueuedFifo` release bookkeeping immediately.

### Turn-based scheduling

The [scheduler](../rust/crucible-server/src/sched/batch/rotation.rs) separates admitted requests from physical execution lanes.
When other requests wait, each decoder yields after a pass reaches its token target.
The target starts at eight tokens. For long prompts, it increases to one token per 1,024 prompt rows, up to 256 tokens.
If a resume needs more prefill, the target can grow to one token per 64 uncached rows, up to 2,048 tokens.
The increase stops at half the original output budget. The first turn stays short, even for a cache bypass.
A blocked output queue can cause an earlier yield. Held requests keep their lane for the continuation.
The scheduler closes the engine lease, not the HTTP response. It reopens the prompt and committed tokens with the remaining output budget.
Replaying the output of a request does not count as a separate cache hit for eviction.
KV pressure pauses keep priority. Voluntary yields go behind current waiters and ahead of later arrivals.

On paged runs, the optional positive `--streams` hint selects execution width. Values above the supported width have the same effect as an omitted hint.
Batch admission retains queue and pending-token limits. Full queues return HTTP 503.

### Live KV pool telemetry endpoint (`GET /v1/crucible/kv-pool`)

`GET /v1/crucible/kv-pool` in [handler.rs](../rust/crucible-server/src/handler.rs) returns a read-only JSON snapshot (`schema_version: 1`) without stalling GPU compute.
The route enforces `local_host()` and `authorize()`, and sits in `QUIET_PATHS` (not `LOGGED_PATHS`) so routine polling writes no access log lines.

On non-pooled backends, the route returns:

```json
{"object": "crucible.kv_pool", "schema_version": 1, "supported": false}
```

On pooled backends, the route returns sanitized numeric metrics and opaque request IDs (zero prompt text, file paths, tenant hashes, or auth tokens):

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
    "total_pages": 1024,
    "active_unique_pages": 0,
    "active_shared_pages": 0,
    "cold_cached_pages": 7,
    "probation_pages": 4,
    "protected_pages": 3,
    "spilling_pages": 0,
    "free_pages": 1017,
    "evictable_pages": 7
  },
  "tokens": {
    "active_tokens": 0,
    "cached_tokens": 448,
    "free_tokens": 65088,
    "total_tokens": 65536,
    "dedup_saved_tokens": 0
  },
  "segments": {
    "segment_bytes": 421789696,
    "pages_per_segment": 1024,
    "allocated_segments": 1,
    "min_segments": 1,
    "max_segments": 119,
    "allocated_bytes": 421789696,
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
    "checkpoints_reloaded_total": 0,
    "write_failures_total": 0,
    "last_write_error": null,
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

In each `segments.items[]` entry, `pages_active` counts all active pages in that segment.
`pages_shared` counts active pages with `active_ref > 1`, so `unique = pages_active - pages_shared`.
In `sessions`, `max_streams` reports execution width. `paused_count` includes both pressure pauses and requests between turns.

### On-demand release (`POST /v1/crucible/kv-pool/release`)

An orchestrator can release reclaimable cold segments before starting another model on the same host:

```sh
curl -sS http://127.0.0.1:8790/v1/crucible/kv-pool/release \
  -H 'Content-Type: application/json' -d '{"target_segments": 2}'
```

- `target_segments` is optional (`0` to `256`). `0` selects the segment floor (`--kv-min-segments`); lower values clamp to the floor.
- The pool retires segments from the end as pressure contraction does.
  It moves active and cold pages from retiring segments and evicts only cold pages that do not fit in remaining segments, without a disk write.
  Release stops when active pages need the remaining segments or when disk writes are still in flight.
  When writes are in flight, the reply returns status 200 with `allocated_segments > target_segments`; retry after a short wait.
- `evicted_pages` and `stats.cold_evictions` count these evictions; idle and pressure counters do not.
- The route uses the same `Host` and API key checks as `GET /v1/crucible/kv-pool` and requires a JSON object body (`{}` or more).
- If an engine command is busy for over 30 seconds, eight releases already wait, or the engine stops, the server returns HTTP 503. Backends without a unified pool return `"supported": false`.

```json
{"object": "crucible.kv_pool.release", "schema_version": 1, "supported": true, "target_segments": 2,
 "allocated_segments": 2, "min_segments": 2, "released_segments": 19, "released_bytes": 6574571520,
 "evicted_pages": 4642, "model": "qwen4-35b-a3b"}
```

## Mistral 5 Nano

Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) has 8 target DSA layers, 1 MTP draft attention layer, and 32 GDP recurrent layers ([NEMOCHONK_DESIGN.md](NEMOCHONK_DESIGN.md), [gpu_forward.h](../engine/model/nemochonk/gpu_forward.h), [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h), [nemochonk.rs](../rust/crucible-server/src/cli/nemochonk.rs)).

| Component | Exact formula | Bytes per token | Bytes per 64-token page |
|---|---|---:|---:|
| Target DSA KV (`DsaKvRow`, 8 layers) | `8 * (256 + 256 + 16)` | 4,224 | 270,336 |
| Target DSA index (`DsaIndexPage`, 8 layers) | `8 * (128 + 4)` | 1,056 | 67,584 |
| MTP draft KV (`DsaDraftRow`, 1 layer) | `2 * 256 * 2` | 1,024 | 65,536 |
| MTP draft index (`DsaIndexPage`, 1 layer) | `128 + 4` | 132 | 8,448 |
| Pure KV and index payload total | `8 * 660 + 1,156` | 6,436 | 411,904 |
| Reusable DSA score reservation | `4 B / token` | 4 | 256 |
| Total unified pool budget unit | `64 * 6,440` | 6,440 | 412,160 |

On a 128 GB host, default non-exact admission reserves `52.71 GB` (`49.09 GiB`) packed text and MTP weights plus `2,688 MiB` native-prefill overlay.
It also reserves `2,048 MiB` workspace, optional vision (`3.63 GiB`), and the host reserve:

- A `60 GiB` (`64,424,509,440` bytes) unified KV pool holds `156,309` pages at `412,160` bytes per page (`10,003,776` token-positions).
- Each dynamic segment holds `1,024` pages (`421,789,696` bytes, `402.25 MiB` payload), addressed with `uint32_t(pid) >> 10` and `uint32_t(pid) & 1023`.
- Default startup uses `min_segments = 1` (`1,024` pages, `402.25 MiB` / `0.39 GiB`), expanding on demand up to `256` segments (`100.56 GiB`).
- Each active slot holds one fixed O(1) GDP bank (`32 * 989,184 = 31,653,888` bytes) plus an FP32 hidden anchor (`12,288` bytes).
  The combined turn checkpoint payload is `31,666,176` bytes (`30.20 MiB`).
- Omitting `--streams` targets a step width of `8` on 128 GB hosts, `4` on 96 GB hosts, and `2` on smaller hosts, stepping down to `1` if needed.

### Kernel layout and shifted draft alignment

`UnifiedKvSlab` allocates segment slabs indexed by `physical_page_id`, with segment slot `256` holding private speculative overflow pages (`<= 6.59 MiB`).
Draft row `j` stores at logical slot `j + 1` (`page_ids[(j + 1) >> 6]`, slot `(j + 1) & 63`).
This shift keeps completed 64-token pages immutable across target and draft layers.
Two branches diverging at token `64` share page `0` with zero copies and write distinct draft row `63` into private page `1`, slot `0`.

Paged GPU kernel access in [kernels/dsa.h](../engine/model/nemochonk/kernels/dsa.h), [kernels/dsa_decode_fast.h](../engine/model/nemochonk/kernels/dsa_decode_fast.h), [batch_attention.h](../engine/model/nemochonk/batch_attention.h), [decode_rows.h](../engine/model/nemochonk/decode_rows.h), and [gpu_forward.h](../engine/model/nemochonk/gpu_forward.h):

1. `PackRow`, `pack_kv`, `PackDraft`, and `pack_index` write target rows at `(page_ids[pos >> 6], pos & 63)` and draft rows at `(page_ids[(pos + 1) >> 6], (pos + 1) & 63)`.
2. `index_scores` loads `phys = __builtin_amdgcn_readfirstlane(page_ids[blockIdx.x])` once per page block. `PackIndexPanels` resolves each key tile through `tile_page(...)`. `PanelIndexScores` reads packed `IndexPanel` tiles and never reads `page_ids`.
3. `mqa`, `FastMqaDecodeKernel`, and `GatherAttentionFp8` resolve each selected row through `selected_row(...)` and segment pointer tables (`kv_segs`) with 64-bit addressing and zero register spills.
4. `CopyKvPageRowsKernel` and `SerializeKvPageKernel` handle single-launch Copy-on-Write, overflow promotion, and 411,904-byte SSD serialization.

## Qwen4 and Flash-Next

Qwen4 (`qwen4_moe`, `qwen4_dense`) and Flash-Next (`qwen4_exp`) share [qwen4_kv_pool.h](../engine/runtime/qwen4_kv_pool.h), [qsa_kv_slab.h](../engine/runtime/qsa_kv_slab.h), [batch_session.h](../engine/serve/batch_session.h), and [batched_serve.h](../engine/serve/batched_serve.h).

### Startup memory check

In paged batch mode (`--fit auto` and `--fit off`), all execution lanes share one trunk KV and indexer pool.
The startup check estimates memory for one full context:

- Counts `max(ceil(ctx / 16384), minimum)` segments once per pool (`minimum = 2` unless `--kv-min-segments` is positive).
- Charges per-stream recurrent state, raw indexer rings, page map, overflow page, PLE ring, and MTP cache (`--mtp-window 0` holds the full context per stream).
- Includes weights, scratch, conversation cache, and host reserve. With `--serial`, positive `--short-streams`, or `CRUCIBLE_LOOP_ADAPTER`, the server uses static KV instead and checks each slot individually.

### Exact byte math (FP16 default)

Each 64-token page holds `64` K rows, `64` V rows, and `16` closed 4-token `ik_pool` indexer blocks.
Each segment holds `256` pages (`16,384` tokens; `kQsaSegShift = 8`), up to `256` segments (`4,194,304` tokens), with slot `256` for private speculative overflow pages.

| Family | Trunk QSA layers | Index dim | Pool dtype | Bytes per 64-token page | Bytes per 256-page segment | O(1) recurrent checkpoint |
|---|---:|---:|---|---:|---:|---:|
| `qwen4_moe` (EXL3 default) | 10 | 128 | BF16 | 1,351,680 | 346,030,080 (330.0 MiB) | 87,100,928 (83.07 MiB) |
| `qwen4_moe` (FP8 / exact) | 10 | 128 | FP32 | 1,392,640 | 356,515,840 (340.0 MiB) | 87,100,928 (83.07 MiB) |
| `qwen4_exp` (Flash-Next EXL3) | 12 | 128 | BF16 | 1,622,016 | 415,236,096 (396.0 MiB) | 151,770,112 (144.74 MiB) |
| `qwen4_exp` (FP8 / exact) | 12 | 128 | FP32 | 1,671,168 | 427,819,008 (408.0 MiB) | 151,770,112 (144.74 MiB) |
| `qwen4_dense` (BF16 pool) | 10 | 256 | BF16 | 1,392,640 | 356,515,840 (340.0 MiB) | per-slot fixed slab |
| `qwen4_dense` (FP32 pool) | 10 | 256 | FP32 | 1,474,560 | 377,487,360 (360.0 MiB) | per-slot fixed slab |

- **Startup floor and relocation**: starts at `min(2, max_segments)` (`660.0 MiB` on `qwen4_moe`, `792.0 MiB` on `qwen4_exp`).
  Idle contraction preserves usable cold prefixes.
  Before `hipFree`, the engine moves the pages of the retiring segment with `QsaCopyKvPageRowsKernel` and calls `hipStreamSynchronize(0)`.
- **Recurrent checkpoints**: canonical FP32 GDN (`gstate`, `ghist`, `gpend`) and `ple_ring` checkpoints attach only on 64-token page boundaries (`SaveRecurrentCheckpointAt`).
  When the prompt runs alone and its last launch can take a cut there, the launch does not end at the boundary: it copies the fixed state at the cut, and the checkpoint comes from that copy (`CRUCIBLE_PAGED_CUT`, default on).
  That copy takes one more fixed slab.
  At the start the engine logs its size and subtracts it from the free memory before it counts segments.
  Mid-decode saves every `512` tokens (`8` pages) to avoid frequent `83` to `145 MiB` GPU-to-host stalls.
  Turns ending mid-page leave up to `511` decode tokens for the next turn's prefill.
  The checkpoint at the end of a request's shared start (`shared_prefix_tokens`) counts as an end of its text.
  A quarter of the store is a reserve for the most recently used of these checkpoints, so a client that compacts a long chat finds its start.
  The reserve gives way before the store passes its cap.
- **Interleaved prefill safety**: if an interleaved decode pass pauses the prefilling slot via LIFO preemption, `PrefillBetween::abort` stops remaining layers before touching freed pages.

## GLM-5.3-Flash

GLM-5.3-Flash (`glm5_next`) has 11 target MLA+DSA layers, 1 shared-index MTP draft layer, and 34 KDA linear-attention layers ([kv_pool_layout.h](../engine/model/glm5next/kv_pool_layout.h), [glm5next_paged_kv.h](../engine/ffi/glm5next_paged_kv.h), [glm5next_fit.rs](../rust/crucible-server/src/cli/glm5next_fit.rs)).

| Component | Exact formula | Bytes per token | Bytes per 64-token page |
|---|---|---:|---:|
| Target MLA FP8 latent KV (`11` layers) | `11 * (512 + 4)` | 5,676 | 363,264 |
| Target DSA BF16 `kpool=4` index (`11` layers) | `11 * (128 * 2 / 4)` | 704 | 45,056 |
| MTP draft FP8 latent KV (`1` layer, shared index) | `1 * (512 + 4)` | 516 | 33,024 |
| Pure KV and index payload total | `11 * 580 + 516` | 6,896 | 441,344 |

- **Segments**: `512` pages (`32,768` tokens, `225,968,128` bytes, `215.50 MiB`) per segment, addressed with `uint32_t(pid) >> 10` and `uint32_t(pid) & 1023`. Startup floor is `min_segments = 2` (`431.00 MiB`), up to `256` segments.
- **Fixed per-slot state and KDA checkpoint**: `81,391,616` bytes (`77.62 MiB`) total per slot.
  This covers `34` KDA layers (`81,330,176` B), `11` MLA rolling DSA tails (`45,056` B), and final FP32 hidden state (`16,384` B).
- **Draft alignment and execution width**: shifted draft alignment (`pos_shift = 1`) keeps completed 64-token pages immutable across target and draft branches. The target step width is `8` on 128 GB UMA hosts (`4` on 96 GB, `2` on smaller hosts), with `GET /v1/crucible/kv-pool` reporting `model: "glm-5.3-flash"`.

## DeepSeek-V4.1-Flash

DeepSeek-V4.1-Flash (`deepseek_v41`) pages only compressed attention and indexer rows.
Sliding-window rings, DSpark windows, compressor partial groups, and the 3-token Engram tail stay in fixed per-slot state ([kv_pool_layout.h](../engine/model/deepseekv41/kv_pool_layout.h), [kv_paging.h](../engine/model/deepseekv41/kv_paging.h), [deepseekv41_paged_kv.h](../engine/ffi/deepseekv41_paged_kv.h), [deepseekv41_gpu_paged_storage.h](../engine/ffi/deepseekv41_gpu_paged_storage.h)).

| Component (native FP4/FP8 tier) | Rows per 64-token page | Bytes per page |
|---|---:|---:|
| KV sources with ratio 2 (`3` sources, `288 B` compressed + `68 B` index) | 32 each | 34,176 |
| KV source with ratio 1 (`1` source) | 64 | 22,784 |
| Page payload total | | 56,960 |

- **Segments and fixed state**: `4,096` pages (`262,144` tokens, `233,308,160` bytes, `222.50 MiB`) per segment; startup floor is `2` segments (`445.00 MiB`), up to `256` segments. Fixed slot state is `2,930,688` bytes plus `305,152` bytes verify rollback (`3,235,840` bytes combined with DSpark). Full turn checkpoint payload is `2,930,700` bytes (`2,930,704` bytes including the 4-byte `kCkptTrailerBytes` trailer; encoder-only payload: `1,376,268` bytes).
- **Transfers and clocks**: `CopyTokens` uses `hipMemcpyAsync`; `ExtractPage`, `RestorePage`, and `TransferTail` use `hipMemcpyWithStream` ([gpu_state.h](../engine/model/deepseekv41/gpu_state.h)). Decode uses `CheapClock()` (one steady-clock read and one atomic thermal read). Maintenance and spill paths call `NowClock()` to refresh the wall calendar day (`cached_day_id_`); temperature reads come from the background sampler's atomic reading (`CachedCelsius()`).
- **Flags and spill scoping**: `crucible serve` exposes `--kv-min-segments`, `--kv-idle-shrink-seconds`, and `--kv-cold-max-idle-seconds`.
  `crucible serve` restricts `--kv-pages-per-segment` to Hy4.1-flash; `--kv-pool-pages` and `--kv-max-segments` are internal plugin serve flags only.
  `Dsv41SpillIdentity` scopes the `--state-dir` folder by checkpoint path, layer count, DSpark flag, and `tokenizer.json` SHA-256 (plus `window-trailer=1`).
  The Engram token map digest enters the per-page policy tenant (`Dsv41PolicyTenant`).
- **Prefix sharing and execution width**: completed prompt pages canonicalize into the shared tree; decode blocks under routed thinking (`think_moe_top_k > 0`) stay private. The target step width is `8` on 128 GB UMA hosts (`4` on 96 GB, `2` on smaller hosts), with `GET /v1/crucible/kv-pool` reporting `model: "deepseek-v4.1-flash"`.

## Hy4.1-flash

Hy4.1-flash (`hy4flash`) pages its 12 sparse MLA and indexer layers.
It keeps 30 sliding-window attention (SWA) rings, 12 indexer group tails, and Engram history in fixed per-slot state ([kv_pool_layout.h](../engine/model/hy4flash/kv_pool_layout.h), [hy4flash_paged_kv.h](../engine/ffi/hy4flash_paged_kv.h), [hy4flash_gpu_paged_storage.h](../engine/ffi/hy4flash_gpu_paged_storage.h)).

| KV tier (`--kv-tier`) | Bytes per 64-token page | Bytes per 256-page segment | Base turn checkpoint |
|---|---:|---:|---:|
| `bf16` (default and exact) | 983,040 | 251,658,240 (240.0 MiB) | 17,713,160 (16.89 MiB) |
| `fp8` or `q8` (compact index) | 529,152 | 135,462,912 (129.19 MiB) | 17,713,160 (16.89 MiB) |

- **Segments and CLI controls**: default segment size is `256` pages (`16,384` tokens), startup floor `min_segments = 2`, up to `256` segments. `crucible serve` exposes Hy4.1-flash controls `--kv-tier bf16|fp8|q8`, `--kv-pages-per-segment N` (power of 2 from `1` to `1024`), and `--kv-pool-tokens N`.
- **Pool capacity**: startup counts the larger of one context and the segment floor once. The pool can grow up to 256 segments subject to a fresh memory check. An explicit `--kv-pool-tokens` sets a separate budget rounded up to whole segments.
- **Spill identity**: `--state-dir` scopes `kv_pages_v1/<identity>/` by checkpoint, Engram map digest, KV tier, compact-index flag, draft flag, and exact mode.

## Inkling 2 and Muse-Glimmer

Both families page only full-attention target KV rows (`64` tokens per page, BF16 on GPU and FP32 in host CPU tests).
Sliding-window rings, FP32 short-convolution histories on Inkling 2, private overflow pages, pointer tables, and optional draft states stay private to each lane.

### Page, segment, and private state sizes (BF16 GPU)

| Model | Full visits or layers | KV planes x row bytes | Bytes per token | Bytes per 64-token page | Default segment | Startup floor (`2` segments) | Max (`256` segments) | Full-window checkpoint |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | `8` visits (`48` logical apps) | `16 * 2,048` | `32,768` (`32 KiB`) | `2,097,152` (`2.00 MiB`) | `128` pages (`8,192` tok, `256.00 MiB`) | `536,870,912` (`512.00 MiB`) | `68,719,476,736` (`64.00 GiB`, `2,097,152` tok) | `171,606,016` (`163.66 MiB`) |
| Muse-Glimmer-1.5-30B | `13` layers (`52` layers) | `26 * 512` | `13,312` (`13 KiB`) | `851,968` (`832 KiB`) | `256` pages (`16,384` tok, `208.00 MiB`) | `436,207,616` (`416.00 MiB`) | `55,834,574,848` (`52.00 GiB`, `4,194,304` tok) | `81,788,928` (`78.00 MiB`) |

- **Startup memory sizing**: in batched mode, [bf16.rs](../rust/crucible-server/src/cli/memory_fit/bf16.rs) prices the shared target pool once (`max(ceil(ctx / segment_tokens), min_segments)` segments, up to `256`).
- **Per-lane table and overflow**: each active lane owns one private overflow page (`2,097,152` bytes on Inkling 2 Mini; `851,968` bytes on Muse-Glimmer-1.5-30B).
  Its device pointer table takes `(ceil(ctx / 64) + 1) * 8` bytes.

### Direct pointer tables vs encoded page IDs

- **Contiguous physical pages**: each physical page inside a segment stores `[full visit][K then V][64 rows][kv_dim elements]` in one contiguous block.
- **HIP graph stability**: captured forward graphs store the fixed address of `page_table`, never physical page addresses.
  Captured graphs stay valid across relocation without re-capture.

Grid checkpoints (`n % 64 == 0`) attach to tree nodes and can spill to disk.
Off-grid partial tails (`n % 64 != 0`) stay in host RAM with live full-attention tail rows.
Disk checkpoints store target state only; after a disk restore, the draft warms from remaining input.

## Verification

CPU, sanitizer (ASan+UBSan), formal, and gfx1151 GPU test suites cover every paged family:

| Scope | Test suites |
|---|---|
| Core pool, spill, thermal, coordinator | [kv_page_pool_test.cpp](../tests/kv_page_pool_test.cpp), [kv_spill_store_test.cpp](../tests/kv_spill_store_test.cpp), [kv_spill_thermal_test.cpp](../tests/kv_spill_thermal_test.cpp), [paged_kv_coordinator_test.cpp](../tests/paged_kv_coordinator_test.cpp) |
| Mistral 5 Nano | [test_session.cc](../tests/nemochonk/test_session.cc), [test_serve.cc](../tests/nemochonk/test_serve.cc), [test_unified_kv.cc](../tests/nemochonk/test_unified_kv.cc) |
| Qwen4 and Flash-Next | [qwen4_unified_kv_test.cpp](../tests/qwen4_unified_kv_test.cpp), [qwen4_kv_lifecycle_test.cpp](../tests/qwen4_kv_lifecycle_test.cpp), [fixed_state_slab_test.cpp](../tests/fixed_state_slab_test.cpp) |
| GLM-5.3-Flash | [test_glm5next_unified_kv.cc](../tests/glm5next/test_glm5next_unified_kv.cc), [test_glm5next_plugin_abi.cc](../tests/glm5next/test_glm5next_plugin_abi.cc) |
| DeepSeek-V4.1-Flash | [test_deepseekv41_unified_kv.cc](../tests/deepseekv41/test_deepseekv41_unified_kv.cc), [test_deepseekv41_paged_kernels_gpu.hip](../tests/deepseekv41/test_deepseekv41_paged_kernels_gpu.hip), [test_deepseekv41_unified_kv_gpu.hip](../tests/deepseekv41/test_deepseekv41_unified_kv_gpu.hip), [test_deepseekv41_e2e_synthetic.hip](../tests/deepseekv41/test_deepseekv41_e2e_synthetic.hip) |
| Hy4.1-flash | [test_hy4flash_paged_kv.cc](../tests/hy4flash/test_hy4flash_paged_kv.cc), [test_hy4flash_unified_kv_gpu.hip](../tests/hy4flash/test_hy4flash_unified_kv_gpu.hip) |
| Inkling 2 and Muse-Glimmer | [full_attention_paged_test.cpp](../tests/full_attention_paged_test.cpp), [full_attention_page_cases.h](../tests/full_attention_page_cases.h), [test_inkling2_plugin_abi.cc](../tests/inkling2/test_inkling2_plugin_abi.cc), [test_inkling2_gpu_parity.hip](../tests/inkling2/test_inkling2_gpu_parity.hip), [test_muse_glimmer_cpu.cc](../tests/muse_glimmer/test_muse_glimmer_cpu.cc), [test_muse_glimmer_plugin_abi.cc](../tests/muse_glimmer/test_muse_glimmer_plugin_abi.cc), [test_muse_glimmer_gpu_parity.hip](../tests/muse_glimmer/test_muse_glimmer_gpu_parity.hip) |
| Formal models | [admission](../tests/formal/admission/README.md), [psi-contraction](../tests/formal/psi-contraction/README.md), [state-spill](../tests/formal/state-spill/README.md), [qsa-kv-slab](../tests/formal/qsa-kv-slab/README.md), [hy41-paged-kv](../tests/formal/hy41-paged-kv/README.md) |
| Server HTTP and UMA fit | Rust `cargo test --manifest-path rust/Cargo.toml` ([handler/tests.rs](../rust/crucible-server/src/handler/tests.rs), [uma_fit.rs](../rust/crucible-server/src/cli/uma_fit.rs), [inkling2_plugin.rs](../rust/crucible-server/tests/inkling2_plugin.rs), [muse_glimmer_plugin.rs](../rust/crucible-server/tests/muse_glimmer_plugin.rs)) |

## See also

- [Documentation index](README.md)
- [Conversation cache](CONVERSATION_CACHE.md)
- [Session replay](SESSION_REPLAY.md)
- [Server reference](SERVER.md)
