// Persistent per-slot GPU state, workspace, lossless speculative verify rollback buffers,
// and overlapped NVMe Engram pread prefetch worker for deepseek_v41 (gfx1151).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../exl3/head_screen_policy.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "config.h"
#include "cpu_ref.h"
#include "engram_prefetch.h"
#include "engram_reader.h"
#include "gpu_weights.h"
#include "kv_paging.h"
#include "kv_pool_layout.h"

namespace crucible::deepseekv41 {

// The batch parser rejects grammar and top_logprobs before creating a slot.
// An unrestricted distribution or a penalty can promote any token.
constexpr HeadScreenHint Dsv41ScreenHint(bool exact, double temperature, int top_k, double top_p, bool penalties) {
  if (exact || penalties) return HeadScreenHint::kExact;
  if (temperature == 0) return HeadScreenHint::kGreedy;
  // B=64 missed a token with positive probability at top_k=20, top_p=1.
  // Keep wider distributions on the native head, even when top_k is set.
  if (temperature <= 1.0 && top_k > 0 && top_k <= 20 && top_p > 0 && top_p <= 0.95) return HeadScreenHint::kTopK;
  return HeadScreenHint::kExact;
}

// Markov bias can promote a masked token. Above three proposals the extra
// verification round cost more than the shorter projection saved.
constexpr int Dsv41DraftBlocks(int eligible_blocks, int proposals) {
  return eligible_blocks && proposals <= 3 ? kHeadScreenTopBSampled : 0;
}

// RAII pinned host staging buffer with HIP_OK_CLEANUP teardown (falls back to pageable vector if hipHostMalloc fails).
struct Dsv41PinnedHostBuf {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
  bool pinned = false;
  std::vector<uint8_t> fallback;

  Dsv41PinnedHostBuf() = default;
  explicit Dsv41PinnedHostBuf(size_t n) { Resize(n); }
  ~Dsv41PinnedHostBuf() { Release(); }

  Dsv41PinnedHostBuf(const Dsv41PinnedHostBuf&) = delete;
  Dsv41PinnedHostBuf& operator=(const Dsv41PinnedHostBuf&) = delete;
  Dsv41PinnedHostBuf(Dsv41PinnedHostBuf&& o) noexcept
      : ptr(o.ptr), bytes(o.bytes), pinned(o.pinned), fallback(std::move(o.fallback)) {
    o.ptr = nullptr;
    o.bytes = 0;
    o.pinned = false;
    if (!pinned && !fallback.empty()) ptr = fallback.data();
  }
  Dsv41PinnedHostBuf& operator=(Dsv41PinnedHostBuf&& o) noexcept {
    if (this != &o) {
      Release();
      ptr = o.ptr;
      bytes = o.bytes;
      pinned = o.pinned;
      fallback = std::move(o.fallback);
      o.ptr = nullptr;
      o.bytes = 0;
      o.pinned = false;
      if (!pinned && !fallback.empty()) ptr = fallback.data();
    }
    return *this;
  }

  void Release() noexcept {
    if (pinned && ptr) {
      HIP_OK_CLEANUP(hipHostFree(ptr));
    }
    ptr = nullptr;
    bytes = 0;
    pinned = false;
    fallback.clear();
  }

  void Resize(size_t n) {
    if (n <= bytes && ptr != nullptr) return;
    Release();
    if (n == 0) return;
    void* p = nullptr;
    const hipError_t err = hipHostMalloc(&p, n, hipHostMallocDefault);
    if (err == hipSuccess && p != nullptr) {
      ptr = static_cast<uint8_t*>(p);
      bytes = n;
      pinned = true;
    } else {
      fallback.resize(n);
      ptr = fallback.data();
      bytes = n;
      pinned = false;
    }
  }
};

using EngramPrefetchWorker = EngramPrefetchPool<Dsv41PinnedHostBuf>;

inline uint64_t Dsv41NextAllocationId() noexcept {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

// Persistent per-slot GPU KV, compressor, indexer, and optional DSpark MTP state in 1 contiguous UMA arena.
struct Dsv41DeviceState {
  uint64_t allocation_id = 0;
  int pos = 0;
  int pending_decoder_begin = 0;
  int mtp_pos = 0;
  bool decoder_window_valid = true;
  int max_seq_len = 0;
  int n_layers = 0;
  int n_kv_sources = 0;
  int n_mtp_layers = 0;
  int sliding_window = 0;
  int head_dim = 0;
  int index_head_dim = 0;

  Dsv41DeviceArena arena;
  // One row holds packed values followed by its scale bytes. The unquantized
  // reference test uses BF16, including the already BF16-rounded window.
  bool native = true;
  KvTierBytes row_bytes;
  std::vector<uint8_t*> window_kv;
  std::vector<uint8_t*> compress_kv;
  std::vector<uint8_t*> index_k;
  std::vector<int> kv_src_ratios;
  std::vector<int> kv_src_caps;
  // [n_kv_sources][ratio * head_dim] FP32 (nullptr when ratio <= 1)
  std::vector<float*> comp_kv_state;
  std::vector<float*> comp_score_state;
  std::vector<uint8_t*> mtp_window_kv;
  // Host Engram n-gram rolling token cache (0 VRAM).
  EngramHashState engram_hash;

  // Unified paged KV pool mode: compressed and indexer rows live in shared pool pages addressed through
  // d_page_ids (GPU page IDs, capacity + 1 entries, unused entries point at this slot's overflow page).
  // compress_kv and index_k stay null in this mode.
  bool paged = false;
  Dsv41DeviceArena page_table_arena;
  int32_t* d_page_ids = nullptr;
  std::vector<int32_t> host_page_ids;
  int page_table_entries = 0;
  const Dsv41KvSegTables* d_seg_tables = nullptr;
  std::vector<int> kv_src_rows_shift;

  Dsv41KvPaging CompPaging(int s) const noexcept {
    if (!paged) return {};
    const auto* base = reinterpret_cast<const uint8_t*>(d_seg_tables) + offsetof(Dsv41KvSegTables, comp) +
                       size_t(s) * kDsv41KvTableSlots * sizeof(uint8_t*);
    return {d_page_ids, reinterpret_cast<uint8_t* const*>(base), kv_src_rows_shift[size_t(s)]};
  }
  Dsv41KvPaging IndexPaging(int s) const noexcept {
    if (!paged) return {};
    const auto* base = reinterpret_cast<const uint8_t*>(d_seg_tables) + offsetof(Dsv41KvSegTables, index) +
                       size_t(s) * kDsv41KvTableSlots * sizeof(uint8_t*);
    return {d_page_ids, reinterpret_cast<uint8_t* const*>(base), kv_src_rows_shift[size_t(s)]};
  }

  Dsv41DeviceState() = default;
  ~Dsv41DeviceState() { Release(); }
  Dsv41DeviceState(const Dsv41DeviceState&) = delete;
  Dsv41DeviceState& operator=(const Dsv41DeviceState&) = delete;
  Dsv41DeviceState(Dsv41DeviceState&&) noexcept = default;
  Dsv41DeviceState& operator=(Dsv41DeviceState&&) noexcept = default;

  void Release() noexcept {
    arena.Release();
    page_table_arena.Release();
    d_page_ids = nullptr;
    host_page_ids.clear();
    page_table_entries = 0;
    paged = false;
    d_seg_tables = nullptr;
    kv_src_rows_shift.clear();
    window_kv.clear();
    compress_kv.clear();
    index_k.clear();
    kv_src_ratios.clear();
    kv_src_caps.clear();
    comp_kv_state.clear();
    comp_score_state.clear();
    mtp_window_kv.clear();
    pos = 0;
    pending_decoder_begin = 0;
    mtp_pos = 0;
    decoder_window_valid = true;
  }

  static uint64_t DeviceBytes(const DeepseekV41Config& cfg, int max_len, bool include_mtp, bool packed = true) {
    const auto plan = PlanDeepseekV41SlotBytes(cfg, max_len, include_mtp,
        packed ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16);
    return plan.total_bytes - plan.engram_history_bytes;
  }

  // Fixed O(1) device bytes of a paged slot: window rings, DSpark windows and compressor groups.
  static uint64_t PagedDeviceBytes(const DeepseekV41Config& cfg, int max_len, bool include_mtp, bool packed = true) {
    const auto plan = PlanDeepseekV41SlotBytes(cfg, max_len, include_mtp,
        packed ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16);
    return plan.window_kv_bytes + plan.mtp_window_kv_bytes + plan.compressor_state_bytes;
  }

  static int PageTableEntries(int max_len) noexcept {
    return (std::max(1, max_len) + int(kDsv41KvPageTokens) - 1) / int(kDsv41KvPageTokens) + 1;
  }

  // Paged slot: rows live in the pool segments described by seg_tables (device pointer). Every page table
  // entry starts at overflow_gpu_pid so writes past the bound pages land in this slot's overflow page.
  void InitPaged(const DeepseekV41Config& cfg, int max_len, bool include_mtp, const Dsv41KvSegTables* seg_tables,
                 int32_t overflow_gpu_pid, const std::vector<int>& engram_token_map = {}, bool packed = true) {
    if (seg_tables == nullptr) throw std::invalid_argument("deepseek_v41 paged state: null segment tables");
    InitImpl(cfg, max_len, include_mtp, engram_token_map, packed, true);
    try {
      d_seg_tables = seg_tables;
      const auto geom = ComputeDsv41PagedKvGeometry(cfg, include_mtp,
          packed ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16);
      kv_src_rows_shift.assign(geom.rows_shift.begin(), geom.rows_shift.begin() + geom.num_sources);
      page_table_entries = PageTableEntries(max_len);
      page_table_arena = Dsv41DeviceArena(size_t(page_table_entries) * sizeof(int32_t));
      d_page_ids = reinterpret_cast<int32_t*>(page_table_arena.AllocBytes(size_t(page_table_entries) * sizeof(int32_t)));
      host_page_ids.assign(size_t(page_table_entries), overflow_gpu_pid);
      HIP_OK(hipMemcpy(d_page_ids, host_page_ids.data(), host_page_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    } catch (...) {
      Release();
      throw;
    }
  }

  // Uploads GPU page IDs for the bound pages and resets the rest of the table to the overflow page.
  void BindPageTable(std::span<const int32_t> gpu_pids, int32_t overflow_gpu_pid, hipStream_t stream) {
    if (!paged || d_page_ids == nullptr) throw std::logic_error("deepseek_v41 state: BindPageTable on a flat slot");
    if (gpu_pids.size() + 1 > size_t(page_table_entries)) {
      throw std::out_of_range("deepseek_v41 state: page table exceeds slot capacity");
    }
    // A remap can replace any prefix entry. The synchronous copy permits reuse on the next bind.
    auto tail = std::copy(gpu_pids.begin(), gpu_pids.end(), host_page_ids.begin());
    std::fill(tail, host_page_ids.end(), overflow_gpu_pid);
    HIP_OK(hipMemcpyWithStream(d_page_ids, host_page_ids.data(), host_page_ids.size() * sizeof(int32_t),
                               hipMemcpyHostToDevice, stream));
  }

  void Init(const DeepseekV41Config& cfg, int max_len, bool include_mtp,
            const std::vector<int>& engram_token_map = {}, bool packed = true) {
    InitImpl(cfg, max_len, include_mtp, engram_token_map, packed, false);
  }

 private:
  void InitImpl(const DeepseekV41Config& cfg, int max_len, bool include_mtp, const std::vector<int>& engram_token_map,
                bool packed, bool paged_mode) {
    Release();
    paged = paged_mode;
    allocation_id = Dsv41NextAllocationId();
    const DeepseekV41Geometry& g = cfg.geom;
    max_seq_len = max_len;
    n_layers = g.num_hidden_layers;
    n_kv_sources = static_cast<int>(cfg.kv_source_layer_ids.size());
    n_mtp_layers = (include_mtp && g.num_nextn_predict_layers > 0) ? g.num_nextn_predict_layers : 0;
    sliding_window = g.sliding_window;
    head_dim = g.head_dim;
    index_head_dim = g.index_head_dim;

    native = packed;
    row_bytes = BytesForKvTier(native ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16, head_dim, index_head_dim);
    const size_t win_layer_bytes = sliding_window * row_bytes.window_pos_bytes;
    kv_src_ratios.resize(static_cast<size_t>(n_kv_sources), 1);
    kv_src_caps.resize(static_cast<size_t>(n_kv_sources), 0);
    for (int s = 0; s < n_kv_sources; ++s) {
      const int r = std::max(1, cfg.CompressRatio(cfg.kv_source_layer_ids[static_cast<size_t>(s)]));
      const int cap = std::max(1, max_len / r);
      kv_src_ratios[static_cast<size_t>(s)] = r;
      kv_src_caps[static_cast<size_t>(s)] = cap;
    }
    const size_t total_bytes = static_cast<size_t>(paged ? PagedDeviceBytes(cfg, max_len, include_mtp, native)
                                                         : DeviceBytes(cfg, max_len, include_mtp, native));

    try {
      arena = Dsv41DeviceArena(total_bytes);
      window_kv.resize(static_cast<size_t>(n_layers), nullptr);
      for (int layer_idx = 0; layer_idx < n_layers; ++layer_idx) {
        window_kv[static_cast<size_t>(layer_idx)] = arena.AllocBytes(win_layer_bytes);
      }
      mtp_window_kv.resize(static_cast<size_t>(n_mtp_layers), nullptr);
      for (int m = 0; m < n_mtp_layers; ++m) {
        mtp_window_kv[static_cast<size_t>(m)] = arena.AllocBytes(win_layer_bytes);
      }
      compress_kv.resize(static_cast<size_t>(n_kv_sources), nullptr);
      index_k.resize(static_cast<size_t>(n_kv_sources), nullptr);
      comp_kv_state.resize(static_cast<size_t>(n_kv_sources), nullptr);
      comp_score_state.resize(static_cast<size_t>(n_kv_sources), nullptr);
      for (int s = 0; s < n_kv_sources; ++s) {
        const int r = kv_src_ratios[static_cast<size_t>(s)];
        const int cap = kv_src_caps[static_cast<size_t>(s)];
        if (!paged) {
          compress_kv[static_cast<size_t>(s)] = arena.AllocBytes(cap * row_bytes.compress_pos_bytes);
          index_k[static_cast<size_t>(s)] = arena.AllocBytes(cap * row_bytes.indexer_pos_bytes);
        }
        if (r > 1) {
          const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(head_dim) * sizeof(float);
          comp_kv_state[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(st_b));
          comp_score_state[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(st_b));
        }
      }
      engram_hash.Init(cfg, engram_token_map);
      if (!cfg.engram_layer_ids.empty()) engram_hash.ReserveHistory(static_cast<size_t>(max_len));
      Reset(nullptr);
    } catch (...) {
      Release();
      throw;
    }
  }

 public:
  void Reset(hipStream_t stream) {
    pos = 0;
    pending_decoder_begin = 0;
    mtp_pos = 0;
    decoder_window_valid = true;
    if (arena.base && arena.capacity > 0) {
      HIP_OK(hipMemsetAsync(arena.base, 0, arena.capacity, stream));
    }
    // Initialize ratio > 1 compressor score states to -INFINITY.
    for (int s = 0; s < n_kv_sources; ++s) {
      if (comp_score_state[static_cast<size_t>(s)] != nullptr) {
        const size_t elems = static_cast<size_t>(kv_src_ratios[static_cast<size_t>(s)]) * static_cast<size_t>(head_dim);
        std::vector<float> neg_inf(elems, -std::numeric_limits<float>::infinity());
        HIP_OK(hipMemcpyWithStream(comp_score_state[static_cast<size_t>(s)], neg_inf.data(), elems * sizeof(float),
                                   hipMemcpyHostToDevice, stream));
      }
    }
    engram_hash.Reset();
    HIP_OK(hipStreamSynchronize(stream));
  }
};

// Chunked dynamic GPU segments for the unified paged KV pool. One hipMalloc per segment holds, for every KV
// source, its compressed rows and then its indexer rows (pages back to back, 256-byte aligned arrays).
// Segment slot 256 holds one private overflow page per slot. The device pointer table stays at a fixed
// address and is updated in place, so captured graphs and bound slots never need new pointers.
struct Dsv41UnifiedKvSlab {
  Dsv41PagedKvGeometry geom;
  uint32_t pages_per_segment = 0;
  int max_slots = 0;
  Dsv41KvSegTables host{};
  Dsv41KvSegTables* device = nullptr;
  std::array<uint8_t*, kDsv41KvTableSlots> seg_mem{};

  Dsv41UnifiedKvSlab() = default;
  Dsv41UnifiedKvSlab(const Dsv41UnifiedKvSlab&) = delete;
  Dsv41UnifiedKvSlab& operator=(const Dsv41UnifiedKvSlab&) = delete;
  ~Dsv41UnifiedKvSlab() { Release(); }

  void Init(const Dsv41PagedKvGeometry& g, uint32_t pps, int slots) {
    Release();
    if (!IsValidDsv41PagesPerSegment(pps)) throw std::invalid_argument("deepseek_v41 slab: invalid pages_per_segment");
    if (slots <= 0 || slots > int(kDsv41KvMaxPagesPerSeg)) throw std::invalid_argument("deepseek_v41 slab: bad slots");
    geom = g;
    pages_per_segment = pps;
    max_slots = slots;
    std::memset(&host, 0, sizeof(host));
    HIP_OK(hipMalloc(&device, sizeof(Dsv41KvSegTables)));
    try {
      Upload();
      if (!AllocateSlot(kDsv41KvOverflowSeg, uint32_t(slots))) {
        throw std::runtime_error("deepseek_v41 slab: overflow page allocation failed");
      }
    } catch (...) {
      Release();
      throw;
    }
  }

  void Release() noexcept {
    for (uint32_t s = 0; s < kDsv41KvTableSlots; ++s) {
      if (seg_mem[s]) HIP_OK_CLEANUP(hipFree(seg_mem[s]));
      seg_mem[s] = nullptr;
    }
    if (device) HIP_OK_CLEANUP(hipFree(device));
    device = nullptr;
    std::memset(&host, 0, sizeof(host));
  }

  bool HasSegment(uint32_t seg) const noexcept { return seg < kDsv41KvTableSlots && seg_mem[seg] != nullptr; }

  // Non-fatal: returns false on device OOM and leaves the tables unchanged.
  bool TryAllocateSegment(uint32_t seg) {
    if (seg >= kDsv41KvMaxSegments || seg_mem[seg]) return false;
    return AllocateSlot(seg, pages_per_segment);
  }

  void FreeSegment(uint32_t seg) {
    if (seg >= kDsv41KvMaxSegments || !seg_mem[seg]) return;
    for (int s = 0; s < kDsv41KvMaxSources; ++s) {
      host.comp[s][seg] = nullptr;
      host.index[s][seg] = nullptr;
    }
    Upload();
    HIP_OK(hipFree(seg_mem[seg]));
    seg_mem[seg] = nullptr;
  }

  // Host-side addresses of the compressed or indexer rows of one GPU page for source s.
  uint8_t* CompPage(int s, int32_t gpu_pid) const noexcept {
    return host.comp[s][uint32_t(gpu_pid) >> kDsv41KvSegShift] +
           size_t(uint32_t(gpu_pid) & kDsv41KvSegMask) * geom.CompPageBytes(s);
  }
  uint8_t* IndexPage(int s, int32_t gpu_pid) const noexcept {
    return host.index[s][uint32_t(gpu_pid) >> kDsv41KvSegShift] +
           size_t(uint32_t(gpu_pid) & kDsv41KvSegMask) * geom.IndexPageBytes(s);
  }

  // Copies the complete rows of tokens [src_tok, src_tok + tokens) between pages (all sources, both kinds).
  void CopyTokens(int32_t dst_pid, int dst_tok, int32_t src_pid, int src_tok, int tokens, hipStream_t stream) {
    for (int s = 0; s < geom.num_sources; ++s) {
      const int r = geom.ratio[size_t(s)];
      const size_t rows = size_t(tokens / r);
      if (rows == 0) continue;
      const size_t c = geom.comp_row_bytes, x = geom.index_row_bytes;
      HIP_OK(hipMemcpyAsync(CompPage(s, dst_pid) + size_t(dst_tok / r) * c, CompPage(s, src_pid) + size_t(src_tok / r) * c,
                            rows * c, hipMemcpyDeviceToDevice, stream));
      HIP_OK(hipMemcpyAsync(IndexPage(s, dst_pid) + size_t(dst_tok / r) * x, IndexPage(s, src_pid) + size_t(src_tok / r) * x,
                            rows * x, hipMemcpyDeviceToDevice, stream));
    }
  }

  // Serializes one page into the flat layout (per source: compressed rows, then indexer rows).
  void ExtractPage(int32_t gpu_pid, uint8_t* dst, hipStream_t stream) {
    for (int s = 0; s < geom.num_sources; ++s) {
      HIP_OK(hipMemcpyWithStream(dst + geom.flat_comp_off[size_t(s)], CompPage(s, gpu_pid), geom.CompPageBytes(s),
                                 hipMemcpyDeviceToHost, stream));
      HIP_OK(hipMemcpyWithStream(dst + geom.flat_index_off[size_t(s)], IndexPage(s, gpu_pid), geom.IndexPageBytes(s),
                                 hipMemcpyDeviceToHost, stream));
    }
  }
  void RestorePage(int32_t gpu_pid, const uint8_t* src, hipStream_t stream) {
    for (int s = 0; s < geom.num_sources; ++s) {
      HIP_OK(hipMemcpyWithStream(CompPage(s, gpu_pid), src + geom.flat_comp_off[size_t(s)], geom.CompPageBytes(s),
                                 hipMemcpyHostToDevice, stream));
      HIP_OK(hipMemcpyWithStream(IndexPage(s, gpu_pid), src + geom.flat_index_off[size_t(s)], geom.IndexPageBytes(s),
                                 hipMemcpyHostToDevice, stream));
    }
  }

  // Packs (restore = false) or unpacks the complete rows of the first rem tokens of a page.
  void TransferTail(int32_t gpu_pid, int rem, uint8_t* buf, bool restore, hipStream_t stream) {
    size_t off = 0;
    for (int s = 0; s < geom.num_sources; ++s) {
      const size_t rows = size_t(geom.TailRows(s, rem));
      for (int kind = 0; kind < 2; ++kind) {
        uint8_t* dev = kind == 0 ? CompPage(s, gpu_pid) : IndexPage(s, gpu_pid);
        const size_t n = rows * (kind == 0 ? geom.comp_row_bytes : geom.index_row_bytes);
        if (n == 0) continue;
        if (restore) HIP_OK(hipMemcpyWithStream(dev, buf + off, n, hipMemcpyHostToDevice, stream));
        else HIP_OK(hipMemcpyWithStream(buf + off, dev, n, hipMemcpyDeviceToHost, stream));
        off += n;
      }
    }
  }

 private:
  bool AllocateSlot(uint32_t seg, uint32_t pages) {
    const size_t bytes = geom.SegmentAllocBytes(pages);
    void* mem = nullptr;
    if (hipMalloc(&mem, bytes) != hipSuccess || mem == nullptr) {
      (void)hipGetLastError();
      return false;
    }
    if (hipMemset(mem, 0, bytes) != hipSuccess) {
      (void)hipGetLastError();
      HIP_OK_CLEANUP(hipFree(mem));
      return false;
    }
    auto* p = static_cast<uint8_t*>(mem);
    size_t off = 0;
    for (int s = 0; s < geom.num_sources; ++s) {
      host.comp[s][seg] = p + off;
      off += size_t(AlignUp256(uint64_t(pages) * geom.CompPageBytes(s)));
      host.index[s][seg] = p + off;
      off += size_t(AlignUp256(uint64_t(pages) * geom.IndexPageBytes(s)));
    }
    seg_mem[seg] = p;
    Upload();
    return true;
  }

  void Upload() { HIP_OK(hipMemcpy(device, &host, sizeof(host), hipMemcpyHostToDevice)); }
};

// GPU StateView adapter for Dsv41PrefixSnapshot (D2H/H2D via hipMemcpyWithStream + explicit stream sync).
struct Dsv41GpuStateView {
  Dsv41DeviceState& st;
  hipStream_t stream = nullptr;

  Dsv41GpuStateView(Dsv41DeviceState& s, hipStream_t str) noexcept : st(s), stream(str) {}

  int Pos() const noexcept { return st.pos; }
  int MtpPos() const noexcept { return st.mtp_pos; }
  int MaxSeqLen() const noexcept { return st.max_seq_len; }
  int NumLayers() const noexcept { return st.n_layers; }
  int NumKvSources() const noexcept { return st.n_kv_sources; }
  int NumMtpLayers() const noexcept { return st.n_mtp_layers; }
  int SlidingWindow() const noexcept { return st.sliding_window; }
  int HeadDim() const noexcept { return st.head_dim; }
  int KvSrcRatio(int s) const noexcept { return st.kv_src_ratios[static_cast<size_t>(s)]; }
  bool Native() const noexcept { return st.native; }

  size_t WindowRowBytes() const noexcept { return static_cast<size_t>(st.row_bytes.window_pos_bytes); }
  size_t CompressRowBytes() const noexcept { return static_cast<size_t>(st.row_bytes.compress_pos_bytes); }
  size_t IndexerRowBytes() const noexcept { return static_cast<size_t>(st.row_bytes.indexer_pos_bytes); }

  void* WindowKvPtr(int l) const noexcept { return st.window_kv[static_cast<size_t>(l)]; }
  void* MtpWindowKvPtr(int m) const noexcept { return st.mtp_window_kv[static_cast<size_t>(m)]; }
  // A paged slot keeps its rows in shared pool pages; the pool turn checkpoint replaces the flat snapshot.
  void* CompressKvPtr(int s) const {
    if (st.paged) throw std::logic_error("deepseek_v41 prefix snapshot: paged slot has no flat compressed rows");
    return st.compress_kv[static_cast<size_t>(s)];
  }
  void* IndexKPtr(int s) const {
    if (st.paged) throw std::logic_error("deepseek_v41 prefix snapshot: paged slot has no flat indexer rows");
    return st.index_k[static_cast<size_t>(s)];
  }
  void* CompKvStatePtr(int s) const noexcept { return st.comp_kv_state[static_cast<size_t>(s)]; }
  void* CompScoreStatePtr(int s) const noexcept { return st.comp_score_state[static_cast<size_t>(s)]; }

  const EngramHashState::History& EngramCache() const noexcept { return st.engram_hash.Cache(); }
  void RestoreEngramCache(const EngramHashState::History& h) const { st.engram_hash.RestoreCache(h); }

  void CopyToHost(void* dst, const void* src, size_t n) const {
    if (n > 0) HIP_OK(hipMemcpyWithStream(dst, src, n, hipMemcpyDeviceToHost, stream));
  }
  void CopyFromHost(void* dst, const void* src, size_t n) const {
    if (n > 0) HIP_OK(hipMemcpyWithStream(dst, src, n, hipMemcpyHostToDevice, stream));
  }
  void ZeroState(void* dst, size_t n) const {
    if (n > 0) HIP_OK(hipMemsetAsync(dst, 0, n, stream));
  }
  void Sync() const { HIP_OK(hipStreamSynchronize(stream)); }

  void SetRestoredMeta(int new_pos, int new_mtp_pos, bool dec_valid) const noexcept {
    st.pos = new_pos;
    st.pending_decoder_begin = 0;
    st.mtp_pos = new_mtp_pos;
    st.decoder_window_valid = dec_valid;
  }
};

// Device rollback buffer for zero-replay lossless speculative verify (up to max_verify_steps tokens).
struct Dsv41VerifyRollback {
  uint64_t allocation_id = 0;
  int max_steps = 0;
  int saved_pos = 0;
  int steps = 0;
  mutable int max_restorable_steps = 0;
  int n_layers = 0;
  int n_kv_sources = 0;
  int sliding_window = 0;
  int head_dim = 0;

  Dsv41DeviceArena arena;
  size_t window_row_bytes = 0;
  std::vector<uint8_t*> init_window_kv;
  std::vector<uint8_t*> step_win_write;
  std::vector<float*> init_comp_kv;     // [n_kv_sources][r * HD]
  std::vector<float*> init_comp_sc;     // [n_kv_sources][r * HD]
  std::vector<float*> step_comp_kv;     // [n_kv_sources][max_steps * r * HD]
  std::vector<float*> step_comp_sc;     // [n_kv_sources][max_steps * r * HD]
  std::vector<int> kv_src_ratios;
  size_t saved_engram_size = 0;

  Dsv41VerifyRollback() = default;
  ~Dsv41VerifyRollback() { Release(); }
  Dsv41VerifyRollback(const Dsv41VerifyRollback&) = delete;
  Dsv41VerifyRollback& operator=(const Dsv41VerifyRollback&) = delete;
  Dsv41VerifyRollback(Dsv41VerifyRollback&&) noexcept = default;
  Dsv41VerifyRollback& operator=(Dsv41VerifyRollback&&) noexcept = default;

  void Release() noexcept {
    arena.Release();
    init_window_kv.clear();
    step_win_write.clear();
    init_comp_kv.clear();
    init_comp_sc.clear();
    step_comp_kv.clear();
    step_comp_sc.clear();
    kv_src_ratios.clear();
    saved_engram_size = 0;
    max_steps = 0;
    saved_pos = 0;
    steps = 0;
    max_restorable_steps = 0;
  }

  void Init(const DeepseekV41Config& cfg, int max_verify_steps, bool packed = true) {
    Release();
    allocation_id = Dsv41NextAllocationId();
    const DeepseekV41Geometry& g = cfg.geom;
    max_steps = std::max(1, max_verify_steps);
    n_layers = g.num_hidden_layers;
    n_kv_sources = static_cast<int>(cfg.kv_source_layer_ids.size());
    sliding_window = g.sliding_window;
    head_dim = g.head_dim;

    const auto tier = packed ? KvPrecisionTier::kNativeFp4Fp8 : KvPrecisionTier::kBf16;
    window_row_bytes = BytesForKvTier(tier, head_dim, g.index_head_dim).window_pos_bytes;
    const size_t win_b = std::min(max_steps, sliding_window) * window_row_bytes;
    const size_t step_win_b = max_steps > sliding_window ? max_steps * window_row_bytes : 0;
    kv_src_ratios.reserve(n_kv_sources);
    for (int src : cfg.kv_source_layer_ids) kv_src_ratios.push_back(cfg.CompressRatio(src));

    try {
      arena = Dsv41DeviceArena(PlanDeepseekV41RollbackBytes(cfg, max_steps, tier));
      init_window_kv.resize(static_cast<size_t>(n_layers), nullptr);
      step_win_write.resize(static_cast<size_t>(n_layers), nullptr);
      // Keep the saved rows contiguous even when a short delta uses a
      // rollback allocation large enough for a multi-wrap pass.
      for (auto& ptr : init_window_kv) ptr = arena.AllocBytes(win_b);
      if (step_win_b) {
        for (auto& ptr : step_win_write) ptr = arena.AllocBytes(step_win_b);
      }
      init_comp_kv.resize(static_cast<size_t>(n_kv_sources), nullptr);
      init_comp_sc.resize(static_cast<size_t>(n_kv_sources), nullptr);
      step_comp_kv.resize(static_cast<size_t>(n_kv_sources), nullptr);
      step_comp_sc.resize(static_cast<size_t>(n_kv_sources), nullptr);
      for (int s = 0; s < n_kv_sources; ++s) {
        const int r = kv_src_ratios[static_cast<size_t>(s)];
        if (r > 1) {
          const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(head_dim) * sizeof(float);
          init_comp_kv[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(st_b));
          init_comp_sc[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(st_b));
          step_comp_kv[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(max_steps) * st_b));
          step_comp_sc[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(max_steps) * st_b));
        }
      }
    } catch (...) {
      Release();
      throw;
    }
  }
};

// Reusable GPU forward/prefill/DSpark workspace in 1 contiguous UMA arena.
struct Dsv41DeviceWorkspace {
  uint64_t allocation_id = 0;
  int max_rows = 0;
  int max_seq_len = 0;
  int max_comp_len = 0;
  int max_topk_total = 0;
  int idx_score_rows = 0;
  int attn_strip_rows = 0;
  int dspark_tap_max_rows = 0;

  Dsv41DeviceArena arena;

  // On-the-fly RoPE base/YaRN inverse frequencies on device (RD/2 doubles each = 256 B vs 512 MiB cos/sin tables!).
  double* rope_slide_freqs = nullptr;
  double* rope_comp_freqs = nullptr;

  // Per-pass inputs & positions.
  int* d_token_ids = nullptr;
  int* d_positions = nullptr;
  int* d_comp_positions = nullptr;
  int* d_comp_lens = nullptr;
  uint8_t* d_image_mask = nullptr;
  uint8_t* d_engram_mask = nullptr;

  // HC streams & sublayer buffers.
  float* h_a = nullptr;       // [max_rows, hc_mult, H]
  float* h_b = nullptr;       // [max_rows, hc_mult, H]
  float* pre_mix = nullptr;   // [max_rows, hc_mult]
  float* attn_pre = nullptr;  // [max_rows, hc_mult]
  float* attn_post = nullptr; // [max_rows, hc_mult]
  float* attn_comb = nullptr; // [max_rows, hc_mult * hc_mult]
  float* ffn_pre = nullptr;   // [max_rows, hc_mult]
  float* ffn_post = nullptr;  // [max_rows, hc_mult]
  float* ffn_comb = nullptr;  // [max_rows, hc_mult * hc_mult]
  float* hc_part = nullptr;   // [4, max_rows, mix_hc_dim] multi-CU K-split dot partials
  float* hc_inv_rms = nullptr; // [max_rows]
  float* sub_in = nullptr;    // [max_rows, H]
  float* sub_out = nullptr;   // [max_rows, H]

  // Attention, compressor, indexer buffers.
  float* qr = nullptr;           // [max_rows, q_lora_rank]
  float* q = nullptr;            // [max_rows, n_heads * head_dim]
  float* cur_win_kv = nullptr;   // [max_rows, head_dim]
  float* kv_bank = nullptr;      // [(W + max_rows), head_dim]
  float* attn_o = nullptr;       // [max_rows, n_heads * head_dim]
  float* o_mid = nullptr;        // [max_rows, o_groups * o_lora_rank]
  float* comp_kv_tmp = nullptr;  // [max_rows, head_dim]
  float* comp_sc_tmp = nullptr;  // [max_rows, head_dim]
  float* comp_latents = nullptr; // [max_rows, head_dim]
  float* idx_k_tmp = nullptr;    // [max_rows, index_head_dim]
  float* idx_q = nullptr;        // [max_rows, index_n_heads * index_head_dim]
  float* idx_head_w = nullptr;   // [max_rows, index_n_heads]
  float* idx_scores = nullptr;   // [max_rows, max_comp_len]
  float* cand_bscores = nullptr; // [max_rows, max_cand_blocks]
  uint8_t* cand_mask = nullptr;  // [max_rows, max_comp_len]
  int* attn_idxs = nullptr;           // [max_rows, max_topk_total]
  int* shared_topk_raw = nullptr;     // [max_rows, index_topk] persistent across layers
  int* shared_cand_blocks = nullptr;  // [max_rows, candidate_topk_blocks] persistent across layers
  int* shared_cand_counts = nullptr;  // [max_rows] persistent across layers

  // Engram device staging.
  float* engram_emb = nullptr;  // [max_rows, EngramConcatDim]
  float* engram_kv = nullptr;   // [max_rows, (hc_mult + 1) * H]

  // MoE buffers (including pre-allocated grouped WMMA prefill scratch, zero per-layer hipMalloc).
  float* moe_logits = nullptr;   // [max_rows, max_experts]
  int* moe_topk_ids = nullptr;   // [max_rows, max_topk]
  float* moe_topk_w = nullptr;   // [max_rows, max_topk]
  float* moe_gate = nullptr;     // [max_rows * max_topk, moe_inter]
  float* moe_up = nullptr;       // [max_rows * max_topk, moe_inter]
  float* moe_act = nullptr;      // [max_rows * max_topk, moe_inter]
  float* moe_exp_out = nullptr;  // [max_rows * max_topk, H]
  int* moe_wmma_order = nullptr;             // [max_rows * max_topk]
  Dsv41MoeWmmaBucket* moe_wmma_buckets = nullptr;  // [max_rows * max_topk]
  float* shared_gate = nullptr;  // [max_rows, shared_inter]
  float* shared_up = nullptr;    // [max_rows, shared_inter]
  float* shared_act = nullptr;   // [max_rows, shared_inter]
  float* shared_out = nullptr;   // [max_rows, H]
  size_t moe_slot_cap = 0;       // grouped BF16 routed MoE slot capacity (>= max(T * K_max, blk_min * K_route_max))
  size_t moe_exact_slot_cap = 0; // FP32 exact/verify/dense routed MoE slot capacity (capped at <= 256 rows)

  // Phase-scoped EXL3 transform/partial scratch.
  __half* exl3_xh_engram = nullptr; // PHASE_ENGRAM [T * eng_cat]
  __half* exl3_xh_attn = nullptr;   // PHASE_ATTN [T * max_attn_in]
  __half* exl3_xh_a = nullptr;      // PHASE_MOE primary [max(T * max(H, SI), moe_slots * max(H, I))]
  __half* exl3_xh_b = nullptr;      // PHASE_MOE secondary [moe_slots * H]
  __half* exl3_xh_post = nullptr;   // PHASE_POST [max(T_lm * H, dspark_tap_rows * n_taps * H, ...)]
  float* exl3_part_a = nullptr;     // PERSIST EXL3 partial scratch (32 MiB on Flash at T >= 256)
  float* exl3_part_attn = nullptr;  // PHASE_ATTN partial/ByteIndex/StagePrefillKeys scratch (280 MiB at T >= 2048)
  float* exl3_part_b = nullptr;     // PHASE_MOE secondary partial scratch [exact_slots * I]
  size_t exl3_part_a_cap = 0;       // float element capacity of exl3_part_a (PERSIST)
  size_t exl3_part_attn_cap = 0;    // float element capacity of exl3_part_attn (PHASE_ATTN)
  size_t exl3_part_b_cap = 0;       // float element capacity of exl3_part_b (PHASE_MOE)

  // Disjoint phase-union slice inside `arena` (0 extra bytes).
  // `post_tail_base/bytes` sits AFTER PHASE_POST so batched lm_head/Markov scratch never overlaps collapsed/normed.
  uint8_t* phase_union_base = nullptr;
  size_t phase_union_bytes = 0;
  uint8_t* post_tail_base = nullptr;
  size_t post_tail_bytes = 0;

  // Output logits & DSpark buffers (collapsed/normed/dspark_main_x/cur_win_kv_post live in PHASE_POST).
  float* collapsed = nullptr;        // PHASE_POST [max_rows, H]
  float* normed = nullptr;           // PHASE_POST [max_rows, H]
  float* logits = nullptr;           // PERSIST [lm_head_max_rows, vocab_size]
  float* dspark_taps = nullptr;      // PERSIST [dspark_tap_max_rows, n_taps * H]
  float* dspark_main_x = nullptr;    // PHASE_POST [max_rows, H]
  float* cur_win_kv_post = nullptr;  // PHASE_POST [dspark_tap_max_rows, head_dim]
  int lm_head_max_rows = 0;
  float* dspark_markov_bias = nullptr;  // [vocab_size]
  float* dspark_conf_in = nullptr;      // [dspark_block_size, H + markov_rank]
  float* dspark_conf_out = nullptr;     // [dspark_block_size]
  int* dspark_draft_ids = nullptr;      // [dspark_block_size + 1]

  Dsv41DeviceWorkspace() = default;
  ~Dsv41DeviceWorkspace() { Release(); }
  Dsv41DeviceWorkspace(const Dsv41DeviceWorkspace&) = delete;
  Dsv41DeviceWorkspace& operator=(const Dsv41DeviceWorkspace&) = delete;
  Dsv41DeviceWorkspace(Dsv41DeviceWorkspace&&) noexcept = default;
  Dsv41DeviceWorkspace& operator=(Dsv41DeviceWorkspace&&) noexcept = default;

  void Release() noexcept {
    arena.Release();
    max_rows = 0;
    max_seq_len = 0;
    max_comp_len = 0;
    max_topk_total = 0;
    idx_score_rows = 0;
    attn_strip_rows = 0;
    dspark_tap_max_rows = 0;
    lm_head_max_rows = 0;
    rope_slide_freqs = rope_comp_freqs = nullptr;
    d_token_ids = d_positions = d_comp_positions = d_comp_lens = nullptr;
    d_image_mask = d_engram_mask = nullptr;
    h_a = h_b = pre_mix = attn_pre = attn_post = attn_comb = ffn_pre = ffn_post = ffn_comb = nullptr;
    hc_part = hc_inv_rms = nullptr;
    sub_in = sub_out = qr = q = cur_win_kv = kv_bank = attn_o = o_mid = nullptr;
    comp_kv_tmp = comp_sc_tmp = comp_latents = idx_k_tmp = idx_q = idx_head_w = idx_scores = cand_bscores = nullptr;
    cand_mask = nullptr;
    attn_idxs = nullptr;
    shared_topk_raw = shared_cand_blocks = shared_cand_counts = nullptr;
    engram_emb = engram_kv = nullptr;
    moe_logits = moe_topk_w = moe_gate = moe_up = moe_act = moe_exp_out = nullptr;
    moe_topk_ids = moe_wmma_order = nullptr;
    moe_wmma_buckets = nullptr;
    shared_gate = shared_up = shared_act = shared_out = nullptr;
    moe_slot_cap = 0;
    moe_exact_slot_cap = 0;
    exl3_xh_engram = exl3_xh_attn = exl3_xh_a = exl3_xh_b = exl3_xh_post = nullptr;
    exl3_part_a = exl3_part_attn = exl3_part_b = nullptr;
    exl3_part_a_cap = 0;
    exl3_part_attn_cap = 0;
    exl3_part_b_cap = 0;
    phase_union_base = nullptr;
    phase_union_bytes = 0;
    post_tail_base = nullptr;
    post_tail_bytes = 0;
    collapsed = normed = logits = dspark_taps = dspark_main_x = cur_win_kv_post = dspark_markov_bias = nullptr;
    dspark_conf_in = dspark_conf_out = nullptr;
    dspark_draft_ids = nullptr;
  }

  static uint64_t DeviceBytes(const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
                              size_t idx_score_budget_bytes = (size_t(32) << 20)) {
    static_assert(sizeof(__half) == sizeof(uint16_t));
    return PlanDeepseekV41WorkspaceBytes(cfg, max_batch_rows, max_ctx_len, idx_score_budget_bytes);
  }

  void Init(const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
            size_t idx_score_budget_bytes = (size_t(32) << 20)) {
    Release();
    allocation_id = Dsv41NextAllocationId();
    const DeepseekV41Geometry& g = cfg.geom;
    const DeepseekV41WorkspaceLayout L =
        PlanDeepseekV41WorkspaceLayout(cfg, max_batch_rows, max_ctx_len, idx_score_budget_bytes);
    max_rows = L.max_rows;
    max_seq_len = L.max_seq_len;
    max_comp_len = L.max_comp_len;
    max_topk_total = L.max_topk_total;
    idx_score_rows = L.idx_score_rows;
    attn_strip_rows = L.attn_strip_rows;
    dspark_tap_max_rows = L.dspark_tap_max_rows;
    lm_head_max_rows = L.lm_head_max_rows;
    moe_slot_cap = L.moe_slot_cap;
    moe_exact_slot_cap = L.moe_exact_slot_cap;
    exl3_part_a_cap = L.exl3_part_persist_cap;
    exl3_part_attn_cap = L.exl3_part_attn_cap;
    exl3_part_b_cap = L.exl3_part_b_cap;

    const size_t RD_half = static_cast<size_t>(g.qk_rope_head_dim / 2);

    try {
      arena = Dsv41DeviceArena(static_cast<size_t>(L.total_bytes));
      arena.offset = static_cast<size_t>(L.total_bytes);
      auto ptr_at = [&]<class Elem>(Dsv41BufferSpan sp) -> Elem* {
        return reinterpret_cast<Elem*>(arena.base + static_cast<size_t>(sp.offset));
      };

      // PERSIST region.
      rope_slide_freqs = ptr_at.template operator()<double>(L.rope_slide_freqs);
      rope_comp_freqs = ptr_at.template operator()<double>(L.rope_comp_freqs);
      d_token_ids = ptr_at.template operator()<int>(L.d_token_ids);
      d_positions = ptr_at.template operator()<int>(L.d_positions);
      d_comp_positions = ptr_at.template operator()<int>(L.d_comp_positions);
      d_comp_lens = ptr_at.template operator()<int>(L.d_comp_lens);
      d_image_mask = ptr_at.template operator()<uint8_t>(L.d_image_mask);
      d_engram_mask = ptr_at.template operator()<uint8_t>(L.d_engram_mask);
      h_a = ptr_at.template operator()<float>(L.h_a);
      h_b = ptr_at.template operator()<float>(L.h_b);
      pre_mix = ptr_at.template operator()<float>(L.pre_mix);
      attn_pre = ptr_at.template operator()<float>(L.attn_pre);
      attn_post = ptr_at.template operator()<float>(L.attn_post);
      attn_comb = ptr_at.template operator()<float>(L.attn_comb);
      ffn_pre = ptr_at.template operator()<float>(L.ffn_pre);
      ffn_post = ptr_at.template operator()<float>(L.ffn_post);
      ffn_comb = ptr_at.template operator()<float>(L.ffn_comb);
      hc_part = ptr_at.template operator()<float>(L.hc_part);
      hc_inv_rms = ptr_at.template operator()<float>(L.hc_inv_rms);
      sub_in = ptr_at.template operator()<float>(L.sub_in);
      sub_out = ptr_at.template operator()<float>(L.sub_out);
      attn_idxs = ptr_at.template operator()<int>(L.attn_idxs);
      shared_topk_raw = ptr_at.template operator()<int>(L.shared_topk_raw);
      shared_cand_blocks = ptr_at.template operator()<int>(L.shared_cand_blocks);
      shared_cand_counts = ptr_at.template operator()<int>(L.shared_cand_counts);
      exl3_part_a = ptr_at.template operator()<float>(L.exl3_part_persist);
      logits = ptr_at.template operator()<float>(L.logits);
      dspark_taps = ptr_at.template operator()<float>(L.dspark_taps);
      dspark_markov_bias = ptr_at.template operator()<float>(L.dspark_markov_bias);
      dspark_conf_in = ptr_at.template operator()<float>(L.dspark_conf_in);
      dspark_conf_out = ptr_at.template operator()<float>(L.dspark_conf_out);
      dspark_draft_ids = ptr_at.template operator()<int>(L.dspark_draft_ids);

      // PHASE_ENGRAM.
      engram_emb = ptr_at.template operator()<float>(L.engram_emb);
      engram_kv = ptr_at.template operator()<float>(L.engram_kv);
      exl3_xh_engram = ptr_at.template operator()<__half>(L.exl3_xh_engram);

      // PHASE_ATTN.
      qr = ptr_at.template operator()<float>(L.qr);
      q = ptr_at.template operator()<float>(L.q);
      cur_win_kv = ptr_at.template operator()<float>(L.cur_win_kv);
      kv_bank = ptr_at.template operator()<float>(L.kv_bank);
      attn_o = ptr_at.template operator()<float>(L.attn_o);
      o_mid = ptr_at.template operator()<float>(L.o_mid);
      comp_kv_tmp = ptr_at.template operator()<float>(L.comp_kv_tmp);
      comp_sc_tmp = ptr_at.template operator()<float>(L.comp_sc_tmp);
      comp_latents = ptr_at.template operator()<float>(L.comp_latents);
      idx_k_tmp = ptr_at.template operator()<float>(L.idx_k_tmp);
      idx_q = ptr_at.template operator()<float>(L.idx_q);
      idx_head_w = ptr_at.template operator()<float>(L.idx_head_w);
      idx_scores = ptr_at.template operator()<float>(L.idx_scores);
      cand_bscores = ptr_at.template operator()<float>(L.cand_bscores);
      cand_mask = ptr_at.template operator()<uint8_t>(L.cand_mask);
      exl3_xh_attn = ptr_at.template operator()<__half>(L.exl3_xh_attn);
      exl3_part_attn = ptr_at.template operator()<float>(L.exl3_part_attn);

      // PHASE_MOE.
      moe_logits = ptr_at.template operator()<float>(L.moe_logits);
      moe_topk_ids = ptr_at.template operator()<int>(L.moe_topk_ids);
      moe_topk_w = ptr_at.template operator()<float>(L.moe_topk_w);
      moe_gate = ptr_at.template operator()<float>(L.moe_gate);
      moe_up = ptr_at.template operator()<float>(L.moe_up);
      moe_act = ptr_at.template operator()<float>(L.moe_act);
      moe_exp_out = ptr_at.template operator()<float>(L.moe_exp_out);
      moe_wmma_order = ptr_at.template operator()<int>(L.moe_wmma_order);
      moe_wmma_buckets = ptr_at.template operator()<Dsv41MoeWmmaBucket>(L.moe_wmma_buckets);
      shared_gate = ptr_at.template operator()<float>(L.shared_gate);
      shared_up = ptr_at.template operator()<float>(L.shared_up);
      shared_act = ptr_at.template operator()<float>(L.shared_act);
      shared_out = ptr_at.template operator()<float>(L.shared_out);
      exl3_xh_a = ptr_at.template operator()<__half>(L.exl3_xh_moe_a);
      exl3_xh_b = ptr_at.template operator()<__half>(L.exl3_xh_moe_b);
      exl3_part_b = ptr_at.template operator()<float>(L.exl3_part_b);

      // PHASE_POST + post_tail.
      collapsed = ptr_at.template operator()<float>(L.collapsed);
      normed = ptr_at.template operator()<float>(L.normed);
      dspark_main_x = ptr_at.template operator()<float>(L.dspark_main_x);
      exl3_xh_post = ptr_at.template operator()<__half>(L.exl3_xh_post);
      cur_win_kv_post = ptr_at.template operator()<float>(L.cur_win_kv_post);

      phase_union_base = arena.base + static_cast<size_t>(L.phase_union_offset);
      phase_union_bytes = static_cast<size_t>(L.phase_union_bytes);
      post_tail_base = arena.base + static_cast<size_t>(L.post_tail_offset);
      post_tail_bytes = static_cast<size_t>(L.post_tail_bytes);

      // Upload compact sliding & YaRN compressed RoPE frequencies (256 B each, zero 512 MiB host spike!).
      const std::vector<double> fs =
          ComputeRopeFreqs(g.qk_rope_head_dim, 0, g.rope_theta, g.rope_factor, g.beta_fast, g.beta_slow);
      const std::vector<double> fc =
          ComputeRopeFreqs(g.qk_rope_head_dim, g.original_max_position_embeddings, g.compress_rope_theta, g.rope_factor,
                           g.beta_fast, g.beta_slow);
      HIP_OK(hipMemcpy(rope_slide_freqs, fs.data(), RD_half * sizeof(double), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(rope_comp_freqs, fc.data(), RD_half * sizeof(double), hipMemcpyHostToDevice));
    } catch (...) {
      Release();
      throw;
    }
  }
};

// Descriptor for one slot in a cross-slot GPU batched forward pass (AR decode or DSpark verify).
struct Dsv41GpuBatchSlot {
  Dsv41DeviceState* state = nullptr;
  std::vector<int> input_ids;
  bool capture_dspark_taps = false;
  Dsv41VerifyRollback* rb = nullptr;
  Dsv41MoeRoute moe_route = {};
};

// Descriptor for one slot in a cross-slot GPU batched DSpark MTP KV update from ws_.dspark_taps.
struct Dsv41GpuDsparkUpdateSlot {
  Dsv41DeviceState* state = nullptr;
  int tap_row_offset = 0;
  int n_rows = 0;
};

}  // namespace crucible::deepseekv41
