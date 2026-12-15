// Persistent per-slot GPU state, workspace, lossless speculative verify rollback buffers,
// and overlapped NVMe Engram pread prefetch worker for deepseek_v41 (gfx1151).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "config.h"
#include "cpu_ref.h"
#include "engram_reader.h"
#include "gpu_weights.h"

namespace crucible::deepseekv41 {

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

// Parallel host helper pool (QD=8 NVMe pread) overlapping Engram fetches for L1 (during L0) and L14 (during L2..L13).
class EngramPrefetchWorker {
 public:
  static constexpr int kPoolThreads = 8;

  EngramPrefetchWorker() = default;
  ~EngramPrefetchWorker() { Stop(); }

  EngramPrefetchWorker(const EngramPrefetchWorker&) = delete;
  EngramPrefetchWorker& operator=(const EngramPrefetchWorker&) = delete;

  void Start(const EngramSsdTable* table, int n_engram_layers, int n_hash_cols, int head_dim) {
    Stop();
    table_ = table;
    n_engram_layers_ = n_engram_layers;
    n_hash_cols_ = n_hash_cols;
    head_dim_ = head_dim;
    if (!table_ || !table_->IsOpen() || n_engram_layers_ <= 0 || n_hash_cols_ <= 0) return;

    slots_.clear();
    slots_.resize(static_cast<size_t>(n_engram_layers_));
    stop_ = false;
    gen_ = 0;
    const int n_threads = std::min(kPoolThreads, std::max(1, n_hash_cols_));
    idle_threads_ = 0;
    workers_.reserve(static_cast<size_t>(n_threads));
    try {
      for (int w = 0; w < n_threads; ++w) {
        {
          std::lock_guard<std::mutex> lk(mu_);
          ++idle_threads_;
        }
        workers_.emplace_back([this]() { ThreadMain(); });
      }
    } catch (...) {
      Stop();
      throw;
    }
  }

  void Stop() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_work_.notify_all();
    cv_done_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
    workers_.clear();
    slots_.clear();
    table_ = nullptr;
  }

  bool Active() const noexcept { return !workers_.empty(); }

  // Enqueues all configured Engram layers for the current pass [seqlen, n_engram_layers, n_hash_cols].
  // Must be called when no previous pass is still in flight.
  void EnqueuePass(const std::vector<int64_t>& engram_hashes, int seqlen) {
    if (!Active() || seqlen <= 0) return;
    const size_t need_hashes = static_cast<size_t>(seqlen) * static_cast<size_t>(n_engram_layers_) *
                               static_cast<size_t>(n_hash_cols_);
    if (engram_hashes.size() < need_hashes) {
      throw std::invalid_argument("deepseek_v41 engram prefetch: engram_hashes shorter than expected");
    }
    const size_t concat_dim = static_cast<size_t>(n_hash_cols_) * static_cast<size_t>(head_dim_);
    const size_t per_layer_floats = static_cast<size_t>(seqlen) * concat_dim;
    const int total_items = seqlen * n_hash_cols_;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return stop_ || idle_threads_ == workers_.size(); });
      if (stop_) return;
      // Pre-resize all staging buffers before mutating readiness so an OOM cannot deadlock DrainAll().
      for (int slot = 0; slot < n_engram_layers_; ++slot) {
        slots_[static_cast<size_t>(slot)].buf.Resize(per_layer_floats * sizeof(float));
      }
      hashes_ = engram_hashes;
      seqlen_ = seqlen;
      for (int slot = 0; slot < n_engram_layers_; ++slot) {
        SlotState& st = slots_[static_cast<size_t>(slot)];
        st.ready = false;
        st.err = nullptr;
        st.total_items = total_items;
        st.next_item.store(0, std::memory_order_relaxed);
        st.remaining.store(total_items, std::memory_order_relaxed);
      }
      idle_threads_ = 0;
      ++gen_;
    }
    cv_work_.notify_all();
  }

  // Blocks until NVMe pread for `engram_slot` finishes and returns pointer to [seqlen, n_hash_cols * head_dim] floats.
  const float* WaitSlot(int engram_slot) {
    std::unique_lock<std::mutex> lk(mu_);
    if (engram_slot < 0 || static_cast<size_t>(engram_slot) >= slots_.size()) {
      throw std::out_of_range("deepseek_v41 engram prefetch: invalid engram_slot");
    }
    cv_done_.wait(lk, [&]() { return slots_[static_cast<size_t>(engram_slot)].ready || stop_; });
    SlotState& st = slots_[static_cast<size_t>(engram_slot)];
    if (st.err) std::rethrow_exception(st.err);
    if (!st.ready) {
      throw std::runtime_error("deepseek_v41 engram prefetch: worker stopped before slot completed");
    }
    return reinterpret_cast<const float*>(st.buf.ptr);
  }

  // Drains any remaining enqueued slots (called on early exit/exception before reusing worker).
  void DrainAll() noexcept {
    if (!Active()) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return stop_ || idle_threads_ == workers_.size(); });
  }

 private:
  struct SlotState {
    bool ready = true;
    int total_items = 0;
    std::atomic<int> next_item{0};
    std::atomic<int> remaining{0};
    std::exception_ptr err;
    Dsv41PinnedHostBuf buf;

    SlotState() = default;
    SlotState(SlotState&& o) noexcept
        : ready(o.ready),
          total_items(o.total_items),
          next_item(o.next_item.load(std::memory_order_relaxed)),
          remaining(o.remaining.load(std::memory_order_relaxed)),
          err(std::move(o.err)),
          buf(std::move(o.buf)) {}
  };

  void ThreadMain() {
    const size_t concat_dim = static_cast<size_t>(n_hash_cols_) * static_cast<size_t>(head_dim_);
    uint64_t my_gen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
        if (stop_) return;
        my_gen = gen_;
      }

      // Process slots in ascending order (slot 0 = L1 first, then slot 1 = L14) at QD=8 across all threads.
      for (int slot = 0; slot < n_engram_layers_; ++slot) {
        SlotState& st = slots_[static_cast<size_t>(slot)];
        float* dst_base = reinterpret_cast<float*>(st.buf.ptr);
        const int total = st.total_items;
        while (true) {
          const int item = st.next_item.fetch_add(1, std::memory_order_relaxed);
          if (item >= total) break;
          const int t = item / n_hash_cols_;
          const int c = item - t * n_hash_cols_;
          const size_t h_off = (static_cast<size_t>(t) * static_cast<size_t>(n_engram_layers_) +
                                static_cast<size_t>(slot)) *
                                   static_cast<size_t>(n_hash_cols_) +
                               static_cast<size_t>(c);
          float* dst = dst_base + static_cast<size_t>(t) * concat_dim + static_cast<size_t>(c) * static_cast<size_t>(head_dim_);
          std::exception_ptr err;
          try {
            table_->LookupSingleRow(slot, hashes_[h_off], dst);
          } catch (...) {
            err = std::current_exception();
          }
          if (err) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!st.err) st.err = err;
          }
          if (st.remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            {
              std::lock_guard<std::mutex> lk(mu_);
              st.ready = true;
            }
            cv_done_.notify_all();
          }
        }
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++idle_threads_;
        if (idle_threads_ == workers_.size()) cv_done_.notify_all();
      }
    }
  }

  const EngramSsdTable* table_ = nullptr;
  int n_engram_layers_ = 0;
  int n_hash_cols_ = 0;
  int head_dim_ = 0;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  bool stop_ = false;
  uint64_t gen_ = 0;
  size_t idle_threads_ = 0;
  std::vector<int64_t> hashes_;
  int seqlen_ = 0;
  std::vector<SlotState> slots_;
};

// Persistent per-slot GPU KV, compressor, indexer, and optional DSpark MTP state in 1 contiguous UMA arena.
struct Dsv41DeviceState {
  int pos = 0;
  int mtp_pos = 0;
  int max_seq_len = 0;
  int n_layers = 0;
  int n_kv_sources = 0;
  int n_mtp_layers = 0;
  int sliding_window = 0;
  int head_dim = 0;
  int index_head_dim = 0;

  Dsv41DeviceArena arena;
  // [n_layers][sliding_window * head_dim] FP32
  std::vector<float*> window_kv;
  // [n_kv_sources][(max_seq_len / ratio) * head_dim] BF16 (compact 2B storage, 0-ULP identical to BF16-rounded values)
  std::vector<uint16_t*> compress_kv;
  // [n_kv_sources][(max_seq_len / ratio) * index_head_dim] BF16
  std::vector<uint16_t*> index_k;
  std::vector<int> kv_src_ratios;
  std::vector<int> kv_src_caps;
  // [n_kv_sources][ratio * head_dim] FP32 (nullptr when ratio <= 1)
  std::vector<float*> comp_kv_state;
  std::vector<float*> comp_score_state;
  // Optional DSpark MTP sliding-window rings: [n_mtp_layers][sliding_window * head_dim] FP32
  std::vector<float*> mtp_window_kv;
  // Host Engram n-gram rolling token cache (0 VRAM).
  EngramHashState engram_hash;

  Dsv41DeviceState() = default;
  ~Dsv41DeviceState() { Release(); }
  Dsv41DeviceState(const Dsv41DeviceState&) = delete;
  Dsv41DeviceState& operator=(const Dsv41DeviceState&) = delete;
  Dsv41DeviceState(Dsv41DeviceState&&) noexcept = default;
  Dsv41DeviceState& operator=(Dsv41DeviceState&&) noexcept = default;

  void Release() noexcept {
    arena.Release();
    window_kv.clear();
    compress_kv.clear();
    index_k.clear();
    kv_src_ratios.clear();
    kv_src_caps.clear();
    comp_kv_state.clear();
    comp_score_state.clear();
    mtp_window_kv.clear();
    pos = 0;
    mtp_pos = 0;
  }

  static uint64_t DeviceBytes(const DeepseekV41Config& cfg, int max_len, bool include_mtp) {
    const DeepseekV41Geometry& g = cfg.geom;
    const int n_mtp = (include_mtp && g.num_nextn_predict_layers > 0) ? g.num_nextn_predict_layers : 0;
    const uint64_t win_layer_bytes =
        CheckedMul(CheckedMul(static_cast<uint64_t>(g.sliding_window), static_cast<uint64_t>(g.head_dim), "win_hd"),
                   sizeof(float), "win_f32");
    uint64_t total = CheckedMul(static_cast<uint64_t>(g.num_hidden_layers + n_mtp), AlignUp256(win_layer_bytes),
                                "win_total");
    for (int src : cfg.kv_source_layer_ids) {
      const int r = std::max(1, cfg.CompressRatio(src));
      const uint64_t cap = static_cast<uint64_t>(std::max(1, max_len / r));
      const uint64_t ckv_b = CheckedMul(CheckedMul(cap, static_cast<uint64_t>(g.head_dim), "ckv_hd"),
                                        sizeof(uint16_t), "ckv_bf16");
      const uint64_t ik_b = CheckedMul(CheckedMul(cap, static_cast<uint64_t>(g.index_head_dim), "ik_hd"),
                                       sizeof(uint16_t), "ik_bf16");
      total = CheckedAdd(total, AlignUp256(ckv_b), "ckv_total");
      total = CheckedAdd(total, AlignUp256(ik_b), "ik_total");
      if (r > 1) {
        const uint64_t st_b = CheckedMul(CheckedMul(static_cast<uint64_t>(r), static_cast<uint64_t>(g.head_dim), "st_hd"),
                                         sizeof(float), "st_f32");
        total = CheckedAdd(total, CheckedMul(2u, AlignUp256(st_b), "st_pair"), "st_total");
      }
    }
    return total;
  }

  void Init(const DeepseekV41Config& cfg, int max_len, bool include_mtp, const std::vector<int>& engram_token_map = {}) {
    Release();
    const DeepseekV41Geometry& g = cfg.geom;
    max_seq_len = max_len;
    n_layers = g.num_hidden_layers;
    n_kv_sources = static_cast<int>(cfg.kv_source_layer_ids.size());
    n_mtp_layers = (include_mtp && g.num_nextn_predict_layers > 0) ? g.num_nextn_predict_layers : 0;
    sliding_window = g.sliding_window;
    head_dim = g.head_dim;
    index_head_dim = g.index_head_dim;

    const size_t win_layer_bytes = static_cast<size_t>(sliding_window) * static_cast<size_t>(head_dim) * sizeof(float);
    kv_src_ratios.resize(static_cast<size_t>(n_kv_sources), 1);
    kv_src_caps.resize(static_cast<size_t>(n_kv_sources), 0);
    for (int s = 0; s < n_kv_sources; ++s) {
      const int r = std::max(1, cfg.CompressRatio(cfg.kv_source_layer_ids[static_cast<size_t>(s)]));
      const int cap = std::max(1, max_len / r);
      kv_src_ratios[static_cast<size_t>(s)] = r;
      kv_src_caps[static_cast<size_t>(s)] = cap;
    }
    const size_t total_bytes = static_cast<size_t>(DeviceBytes(cfg, max_len, include_mtp));

    try {
      arena = Dsv41DeviceArena(total_bytes);
      window_kv.resize(static_cast<size_t>(n_layers), nullptr);
      for (int layer_idx = 0; layer_idx < n_layers; ++layer_idx) {
        window_kv[static_cast<size_t>(layer_idx)] = reinterpret_cast<float*>(arena.AllocBytes(win_layer_bytes));
      }
      mtp_window_kv.resize(static_cast<size_t>(n_mtp_layers), nullptr);
      for (int m = 0; m < n_mtp_layers; ++m) {
        mtp_window_kv[static_cast<size_t>(m)] = reinterpret_cast<float*>(arena.AllocBytes(win_layer_bytes));
      }
      compress_kv.resize(static_cast<size_t>(n_kv_sources), nullptr);
      index_k.resize(static_cast<size_t>(n_kv_sources), nullptr);
      comp_kv_state.resize(static_cast<size_t>(n_kv_sources), nullptr);
      comp_score_state.resize(static_cast<size_t>(n_kv_sources), nullptr);
      for (int s = 0; s < n_kv_sources; ++s) {
        const int r = kv_src_ratios[static_cast<size_t>(s)];
        const int cap = kv_src_caps[static_cast<size_t>(s)];
        compress_kv[static_cast<size_t>(s)] = reinterpret_cast<uint16_t*>(
            arena.AllocBytes(static_cast<size_t>(cap) * static_cast<size_t>(head_dim) * sizeof(uint16_t)));
        index_k[static_cast<size_t>(s)] = reinterpret_cast<uint16_t*>(
            arena.AllocBytes(static_cast<size_t>(cap) * static_cast<size_t>(index_head_dim) * sizeof(uint16_t)));
        if (r > 1) {
          const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(head_dim) * sizeof(float);
          comp_kv_state[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(st_b));
          comp_score_state[static_cast<size_t>(s)] = reinterpret_cast<float*>(arena.AllocBytes(st_b));
        }
      }
      engram_hash.Init(cfg, engram_token_map);
      Reset(nullptr);
    } catch (...) {
      Release();
      throw;
    }
  }

  void Reset(hipStream_t stream) {
    pos = 0;
    mtp_pos = 0;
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

// Device rollback buffer for zero-replay lossless speculative verify (up to max_verify_steps tokens).
struct Dsv41VerifyRollback {
  int max_steps = 0;
  int saved_pos = 0;
  int steps = 0;
  mutable int max_restorable_steps = 0;
  int n_layers = 0;
  int n_kv_sources = 0;
  int sliding_window = 0;
  int head_dim = 0;

  Dsv41DeviceArena arena;
  std::vector<float*> init_window_kv;   // [n_layers][W * HD]
  std::vector<float*> step_win_write;   // [n_layers][max_steps * HD]
  std::vector<float*> init_comp_kv;     // [n_kv_sources][r * HD]
  std::vector<float*> init_comp_sc;     // [n_kv_sources][r * HD]
  std::vector<float*> step_comp_kv;     // [n_kv_sources][max_steps * r * HD]
  std::vector<float*> step_comp_sc;     // [n_kv_sources][max_steps * r * HD]
  std::vector<int> kv_src_ratios;
  std::vector<int64_t> saved_engram_cache;
  std::vector<int64_t> post_engram_cache;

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
    saved_engram_cache.clear();
    post_engram_cache.clear();
    max_steps = 0;
    saved_pos = 0;
    steps = 0;
    max_restorable_steps = 0;
  }

  void Init(const DeepseekV41Config& cfg, int max_verify_steps) {
    Release();
    const DeepseekV41Geometry& g = cfg.geom;
    max_steps = std::max(1, max_verify_steps);
    n_layers = g.num_hidden_layers;
    n_kv_sources = static_cast<int>(cfg.kv_source_layer_ids.size());
    sliding_window = g.sliding_window;
    head_dim = g.head_dim;

    auto al = [](size_t n) { return static_cast<size_t>(AlignUp256(n)); };
    const size_t win_b = static_cast<size_t>(sliding_window) * static_cast<size_t>(head_dim) * sizeof(float);
    const size_t step_win_b = static_cast<size_t>(max_steps) * static_cast<size_t>(head_dim) * sizeof(float);
    size_t total = static_cast<size_t>(n_layers) * (al(win_b) + al(step_win_b));

    kv_src_ratios.resize(static_cast<size_t>(n_kv_sources), 1);
    for (int s = 0; s < n_kv_sources; ++s) {
      const int r = std::max(1, cfg.CompressRatio(cfg.kv_source_layer_ids[static_cast<size_t>(s)]));
      kv_src_ratios[static_cast<size_t>(s)] = r;
      if (r > 1) {
        const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(head_dim) * sizeof(float);
        total += 2u * al(st_b) + 2u * al(static_cast<size_t>(max_steps) * st_b);
      }
    }

    try {
      arena = Dsv41DeviceArena(total);
      init_window_kv.resize(static_cast<size_t>(n_layers), nullptr);
      step_win_write.resize(static_cast<size_t>(n_layers), nullptr);
      for (int layer_idx = 0; layer_idx < n_layers; ++layer_idx) {
        init_window_kv[static_cast<size_t>(layer_idx)] = reinterpret_cast<float*>(arena.AllocBytes(win_b));
        step_win_write[static_cast<size_t>(layer_idx)] = reinterpret_cast<float*>(arena.AllocBytes(step_win_b));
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

// Grouped MoE WMMA bucket descriptor shared by workspace, kernels, and orchestrator.
struct Dsv41MoeWmmaBucket {
  int expert_id = -1;
  int start = 0;
  int count = 0;
};

// On-GPU small-row (rows <= 8) expert-deduplicated bucket descriptor (aliased into dead WMMA pack scratch).
struct alignas(16) Dsv41MoeSmallBucket {
  int expert_id;
  int count;      // 1..8
  int slots[8];
};

// Reusable GPU forward/prefill/DSpark workspace in 1 contiguous UMA arena.
struct Dsv41DeviceWorkspace {
  int max_rows = 0;
  int max_seq_len = 0;
  int max_comp_len = 0;
  int max_topk_total = 0;
  int idx_score_rows = 0;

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
  __half* moe_wmma_xh_pack = nullptr;        // [max_rows * max_topk * max(H, I)]
  float* moe_wmma_part_pack = nullptr;       // [max_rows * max_topk * max(H, I)]
  float* shared_gate = nullptr;  // [max_rows, shared_inter]
  float* shared_up = nullptr;    // [max_rows, shared_inter]
  float* shared_act = nullptr;   // [max_rows, shared_inter]
  float* shared_out = nullptr;   // [max_rows, H]

  // EXL3 shared transform/partial scratch.
  __half* exl3_xh_a = nullptr;   // [max_exl3_rows * max_exl3_in]
  __half* exl3_xh_b = nullptr;   // [max_exl3_rows * max_exl3_in]
  float* exl3_part_a = nullptr;  // [max_exl3_rows * max_exl3_out]
  float* exl3_part_b = nullptr;  // [max_exl3_rows * max_exl3_out]
  size_t exl3_part_a_cap = 0;    // float element capacity of exl3_part_a
  size_t exl3_part_b_cap = 0;    // float element capacity of exl3_part_b

  // Output logits & DSpark buffers.
  float* collapsed = nullptr;      // [max_rows, H]
  float* normed = nullptr;         // [max_rows, H]
  float* logits = nullptr;         // [max_rows, vocab_size]
  float* dspark_taps = nullptr;    // [max_rows, n_taps * H]
  float* dspark_main_x = nullptr;  // [max_rows, H]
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
    moe_wmma_xh_pack = nullptr;
    moe_wmma_part_pack = nullptr;
    shared_gate = shared_up = shared_act = shared_out = nullptr;
    exl3_xh_a = exl3_xh_b = nullptr;
    exl3_part_a = exl3_part_b = nullptr;
    exl3_part_a_cap = 0;
    exl3_part_b_cap = 0;
    collapsed = normed = logits = dspark_taps = dspark_main_x = dspark_markov_bias = nullptr;
    dspark_conf_in = dspark_conf_out = nullptr;
    dspark_draft_ids = nullptr;
  }

  static uint64_t DeviceBytes(const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
                              size_t idx_score_budget_bytes = (size_t(32) << 20)) {
    const DeepseekV41Geometry& g = cfg.geom;
    const size_t blk_min_sz = static_cast<size_t>(std::max(0, g.dspark_block_size)) + 1u;
    const int blk_min = static_cast<int>(blk_min_sz);
    const int m_rows = std::max(max_batch_rows, blk_min);
    const int m_seq = std::max(max_ctx_len, m_rows + 1);
    const int m_comp = std::max(1, m_seq);
    const size_t idx_topk = static_cast<size_t>(std::max(0, g.index_topk));
    const size_t m_topk = static_cast<size_t>(g.sliding_window) + std::max(idx_topk, blk_min_sz);
    const size_t max_score_rows =
        std::max<size_t>(1u, idx_score_budget_bytes / (static_cast<size_t>(m_comp) * sizeof(float)));
    const int score_rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(m_rows), max_score_rows));
    const int lm_rows = std::min(m_rows, std::max(blk_min, 16));

    const size_t T = static_cast<size_t>(m_rows);
    const size_t T_lm = static_cast<size_t>(lm_rows);
    const size_t T_idx = static_cast<size_t>(score_rows);
    const size_t H = static_cast<size_t>(g.hidden_size);
    const size_t HC = static_cast<size_t>(g.hc_mult);
    const size_t NH = static_cast<size_t>(g.num_attention_heads);
    const size_t HD = static_cast<size_t>(g.head_dim);
    const size_t RD_half = static_cast<size_t>(g.qk_rope_head_dim / 2);
    const size_t QL = static_cast<size_t>(g.q_lora_rank);
    const size_t OT = static_cast<size_t>(g.OTotalRank());
    const size_t IHD = static_cast<size_t>(std::max(1, g.index_head_dim));
    const size_t INH = static_cast<size_t>(std::max(1, g.index_n_heads));
    const size_t E_max = static_cast<size_t>(std::max(g.n_routed_experts, g.dspark_n_routed_experts));
    const size_t K_max = static_cast<size_t>(std::max(g.num_experts_per_tok, g.dspark_num_experts_per_tok));
    const size_t I = static_cast<size_t>(g.moe_intermediate_size);
    const size_t SI = I * static_cast<size_t>(std::max(1, g.n_shared_experts));
    const size_t V = static_cast<size_t>(g.vocab_size);
    const size_t n_taps = static_cast<size_t>(std::max<size_t>(1u, cfg.dspark_target_layer_ids.size()));
    const size_t eng_cat = static_cast<size_t>(std::max(1, g.EngramConcatDim()));
    const size_t blk_sz = blk_min_sz;
    const size_t m_rank = static_cast<size_t>(std::max(0, g.dspark_markov_rank));
    const size_t cbs = static_cast<size_t>(std::max(1, g.candidate_block_size));
    const size_t max_cblocks = (static_cast<size_t>(m_comp) + cbs - 1u) / cbs;
    const size_t sub_in_elems = std::max(T * H, m_rank);
    const size_t max_exl3_in =
        std::max({H, QL, OT, I, SI, eng_cat, n_taps * H, m_rank, static_cast<size_t>(g.OGroupInDim())});
    const size_t non_vocab_out = std::max({H, QL, NH * HD, OT, I, SI, (HC + 1u) * H, INH * IHD, E_max});
    const size_t moe_slots = T * K_max;
    const size_t exl3_xh_a_elems = std::max(T * max_exl3_in, moe_slots * std::max(H, I));
    const size_t exl3_xh_b_elems = moe_slots * H;
    const size_t exl3_part_a_elems = std::max({T * non_vocab_out, moe_slots * std::max(H, I), T_lm * V});
    const size_t exl3_part_b_elems = moe_slots * I;
    const size_t kv_bank_rows = static_cast<size_t>(g.sliding_window) + T;

    auto al = [](size_t n) -> uint64_t { return AlignUp256(n); };
    uint64_t persist = 0;
    auto add_p = [&](size_t bytes) { persist = CheckedAdd(persist, al(bytes), "ws_persist"); };
    add_p(RD_half * sizeof(double));
    add_p(RD_half * sizeof(double));
    add_p(T * sizeof(int));
    add_p(T * sizeof(int));
    add_p(T * sizeof(int));
    add_p(T * sizeof(int));
    add_p(T * sizeof(uint8_t));
    add_p(T * sizeof(uint8_t));
    add_p(T * HC * H * sizeof(float));
    add_p(T * HC * H * sizeof(float));
    add_p(T * HC * sizeof(float));
    add_p(T * HC * sizeof(float));
    add_p(T * HC * sizeof(float));
    add_p(T * HC * HC * sizeof(float));
    add_p(T * HC * sizeof(float));
    add_p(T * HC * sizeof(float));
    add_p(T * HC * HC * sizeof(float));
    add_p(4u * T * static_cast<size_t>(g.MixHcDim()) * sizeof(float));
    add_p(T * sizeof(float));
    add_p(sub_in_elems * sizeof(float));
    add_p(T * H * sizeof(float));
    add_p(T * m_topk * sizeof(int));  // attn_idxs (persists across DSpark layers)
    add_p(T * std::max<size_t>(1u, idx_topk) * sizeof(int));
    add_p(T * static_cast<size_t>(std::max(1, g.candidate_topk_blocks)) * sizeof(int));
    add_p(T * sizeof(int));
    add_p(exl3_xh_a_elems * sizeof(__half));
    add_p(exl3_part_a_elems * sizeof(float));
    add_p(T * H * sizeof(float));
    add_p(T * H * sizeof(float));
    add_p(T_lm * V * sizeof(float));
    add_p(T * n_taps * H * sizeof(float));
    add_p(T * H * sizeof(float));
    add_p(V * sizeof(float));
    add_p(blk_sz * (H + m_rank) * sizeof(float));
    add_p(blk_sz * sizeof(float));
    add_p((blk_sz + 1u) * sizeof(int));

    // Disjoint sublayer phases aliased into one shared region (Engram vs Attention/Indexer vs MoE).
    uint64_t phase_engram = 0;
    phase_engram += al(T * eng_cat * sizeof(float));
    phase_engram += al(T * (HC + 1u) * H * sizeof(float));

    uint64_t phase_attn = 0;
    phase_attn += al(T * QL * sizeof(float));
    phase_attn += al(T * NH * HD * sizeof(float));
    phase_attn += al(T * HD * sizeof(float));
    phase_attn += al(kv_bank_rows * HD * sizeof(float));
    phase_attn += al(T * NH * HD * sizeof(float));
    phase_attn += al(T * OT * sizeof(float));
    phase_attn += al(T * HD * sizeof(float));
    phase_attn += al(T * HD * sizeof(float));
    phase_attn += al(T * HD * sizeof(float));
    phase_attn += al(T * IHD * sizeof(float));
    phase_attn += al(T * INH * IHD * sizeof(float));
    phase_attn += al(T * INH * sizeof(float));
    phase_attn += al(T_idx * static_cast<size_t>(m_comp) * sizeof(float));
    phase_attn += al(T_idx * max_cblocks * sizeof(float));
    phase_attn += al(T_idx * static_cast<size_t>(m_comp) * sizeof(uint8_t));

    uint64_t phase_moe = 0;
    phase_moe += al(T * E_max * sizeof(float));
    phase_moe += al(moe_slots * sizeof(int));
    phase_moe += al(moe_slots * sizeof(float));
    phase_moe += al(moe_slots * I * sizeof(float));
    phase_moe += al(moe_slots * I * sizeof(float));
    phase_moe += al(moe_slots * I * sizeof(float));
    phase_moe += al(moe_slots * H * sizeof(float));
    phase_moe += al(moe_slots * sizeof(int));
    phase_moe += al(moe_slots * sizeof(Dsv41MoeWmmaBucket));
    phase_moe += al(moe_slots * std::max(H, I) * sizeof(__half));
    phase_moe += al(moe_slots * std::max(H, I) * sizeof(float));
    phase_moe += al(T * SI * sizeof(float));
    phase_moe += al(T * SI * sizeof(float));
    phase_moe += al(T * SI * sizeof(float));
    phase_moe += al(T * H * sizeof(float));
    phase_moe += al(exl3_xh_b_elems * sizeof(__half));
    phase_moe += al(exl3_part_b_elems * sizeof(float));

    const uint64_t phase_union = std::max({phase_engram, phase_attn, phase_moe});
    return CheckedAdd(persist, phase_union, "ws_total");
  }

  void Init(const DeepseekV41Config& cfg, int max_batch_rows, int max_ctx_len,
            size_t idx_score_budget_bytes = (size_t(32) << 20)) {
    Release();
    const DeepseekV41Geometry& g = cfg.geom;
    // Full DSpark verify evaluates [last_token, d0..d_{B-1}] = B + 1 rows.
    const size_t blk_min_sz = static_cast<size_t>(std::max(0, g.dspark_block_size)) + 1u;
    const int blk_min = static_cast<int>(blk_min_sz);
    max_rows = std::max(max_batch_rows, blk_min);
    max_seq_len = std::max(max_ctx_len, max_rows + 1);
    max_comp_len = std::max(1, max_seq_len);
    const size_t idx_topk = static_cast<size_t>(std::max(0, g.index_topk));
    const size_t m_topk = static_cast<size_t>(g.sliding_window) + std::max(idx_topk, blk_min_sz);
    max_topk_total = static_cast<int>(m_topk);
    // Cap indexer score scratch at ~32 MiB so 1M context stays well inside 128 GiB UMA.
    const size_t max_score_rows =
        std::max<size_t>(1u, idx_score_budget_bytes / (static_cast<size_t>(max_comp_len) * sizeof(float)));
    idx_score_rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_rows), max_score_rows));
    // Chunk lm_head output at <= max(B + 1, 16) rows so vocab-wide buffers never scale with full prefill T.
    lm_head_max_rows = std::min(max_rows, std::max(blk_min, 16));

    const size_t T = static_cast<size_t>(max_rows);
    const size_t T_lm = static_cast<size_t>(lm_head_max_rows);
    const size_t T_idx = static_cast<size_t>(idx_score_rows);
    const size_t H = static_cast<size_t>(g.hidden_size);
    const size_t HC = static_cast<size_t>(g.hc_mult);
    const size_t NH = static_cast<size_t>(g.num_attention_heads);
    const size_t HD = static_cast<size_t>(g.head_dim);
    const size_t RD_half = static_cast<size_t>(g.qk_rope_head_dim / 2);
    const size_t QL = static_cast<size_t>(g.q_lora_rank);
    const size_t OT = static_cast<size_t>(g.OTotalRank());
    const size_t IHD = static_cast<size_t>(std::max(1, g.index_head_dim));
    const size_t INH = static_cast<size_t>(std::max(1, g.index_n_heads));
    const size_t E_max = static_cast<size_t>(std::max(g.n_routed_experts, g.dspark_n_routed_experts));
    const size_t K_max = static_cast<size_t>(std::max(g.num_experts_per_tok, g.dspark_num_experts_per_tok));
    const size_t I = static_cast<size_t>(g.moe_intermediate_size);
    const size_t SI = I * static_cast<size_t>(std::max(1, g.n_shared_experts));
    const size_t V = static_cast<size_t>(g.vocab_size);
    const size_t n_taps = static_cast<size_t>(std::max<size_t>(1u, cfg.dspark_target_layer_ids.size()));
    const size_t eng_cat = static_cast<size_t>(std::max(1, g.EngramConcatDim()));
    const size_t blk_sz = blk_min_sz;
    const size_t m_rank = static_cast<size_t>(std::max(0, g.dspark_markov_rank));
    const size_t cbs = static_cast<size_t>(std::max(1, g.candidate_block_size));
    const size_t max_cblocks = (static_cast<size_t>(max_comp_len) + cbs - 1u) / cbs;
    const size_t sub_in_elems = std::max(T * H, m_rank);

    const size_t max_exl3_in =
        std::max({H, QL, OT, I, SI, eng_cat, n_taps * H, m_rank, static_cast<size_t>(g.OGroupInDim())});
    const size_t non_vocab_out = std::max({H, QL, NH * HD, OT, I, SI, (HC + 1u) * H, INH * IHD, E_max});
    const size_t moe_slots = T * K_max;
    const size_t exl3_xh_a_elems = std::max(T * max_exl3_in, moe_slots * std::max(H, I));
    const size_t exl3_xh_b_elems = moe_slots * H;
    const size_t exl3_part_a_elems = std::max({T * non_vocab_out, moe_slots * std::max(H, I), T_lm * V});
    const size_t exl3_part_b_elems = moe_slots * I;
    const size_t kv_bank_rows = static_cast<size_t>(g.sliding_window) + T;

    const size_t total = static_cast<size_t>(DeviceBytes(cfg, max_batch_rows, max_ctx_len, idx_score_budget_bytes));

    try {
      arena = Dsv41DeviceArena(total);
      auto alloc_t = [&]<class Elem>(size_t count) -> Elem* {
        return reinterpret_cast<Elem*>(arena.AllocBytes(count * sizeof(Elem)));
      };

      // Persistent cross-layer buffers.
      rope_slide_freqs = alloc_t.template operator()<double>(RD_half);
      rope_comp_freqs = alloc_t.template operator()<double>(RD_half);

      d_token_ids = alloc_t.template operator()<int>(T);
      d_positions = alloc_t.template operator()<int>(T);
      d_comp_positions = alloc_t.template operator()<int>(T);
      d_comp_lens = alloc_t.template operator()<int>(T);
      d_image_mask = alloc_t.template operator()<uint8_t>(T);
      d_engram_mask = alloc_t.template operator()<uint8_t>(T);

      h_a = alloc_t.template operator()<float>(T * HC * H);
      h_b = alloc_t.template operator()<float>(T * HC * H);
      pre_mix = alloc_t.template operator()<float>(T * HC);
      attn_pre = alloc_t.template operator()<float>(T * HC);
      attn_post = alloc_t.template operator()<float>(T * HC);
      attn_comb = alloc_t.template operator()<float>(T * HC * HC);
      ffn_pre = alloc_t.template operator()<float>(T * HC);
      ffn_post = alloc_t.template operator()<float>(T * HC);
      ffn_comb = alloc_t.template operator()<float>(T * HC * HC);
      hc_part = alloc_t.template operator()<float>(4u * T * static_cast<size_t>(g.MixHcDim()));
      hc_inv_rms = alloc_t.template operator()<float>(T);
      sub_in = alloc_t.template operator()<float>(sub_in_elems);
      sub_out = alloc_t.template operator()<float>(T * H);
      attn_idxs = alloc_t.template operator()<int>(T * m_topk);
      shared_topk_raw = alloc_t.template operator()<int>(T * std::max<size_t>(1u, idx_topk));
      shared_cand_blocks =
          alloc_t.template operator()<int>(T * static_cast<size_t>(std::max(1, g.candidate_topk_blocks)));
      shared_cand_counts = alloc_t.template operator()<int>(T);

      exl3_xh_a = alloc_t.template operator()<__half>(exl3_xh_a_elems);
      exl3_part_a = alloc_t.template operator()<float>(exl3_part_a_elems);
      exl3_part_a_cap = exl3_part_a_elems;

      collapsed = alloc_t.template operator()<float>(T * H);
      normed = alloc_t.template operator()<float>(T * H);
      logits = alloc_t.template operator()<float>(T_lm * V);
      dspark_taps = alloc_t.template operator()<float>(T * n_taps * H);
      dspark_main_x = alloc_t.template operator()<float>(T * H);
      dspark_markov_bias = alloc_t.template operator()<float>(V);
      dspark_conf_in = alloc_t.template operator()<float>(blk_sz * (H + m_rank));
      dspark_conf_out = alloc_t.template operator()<float>(blk_sz);
      dspark_draft_ids = alloc_t.template operator()<int>(blk_sz + 1u);

      // Disjoint sublayer phase union: all 3 phases carve from the same arena offset!
      const size_t phase_start = arena.offset;
      size_t phase_high = phase_start;

      // Phase A: Engram injection.
      arena.offset = phase_start;
      engram_emb = alloc_t.template operator()<float>(T * eng_cat);
      engram_kv = alloc_t.template operator()<float>(T * (HC + 1u) * H);
      phase_high = std::max(phase_high, arena.offset);

      // Phase B: Attention + Compressor + Indexer.
      arena.offset = phase_start;
      qr = alloc_t.template operator()<float>(T * QL);
      q = alloc_t.template operator()<float>(T * NH * HD);
      cur_win_kv = alloc_t.template operator()<float>(T * HD);
      kv_bank = alloc_t.template operator()<float>(kv_bank_rows * HD);
      attn_o = alloc_t.template operator()<float>(T * NH * HD);
      o_mid = alloc_t.template operator()<float>(T * OT);
      comp_kv_tmp = alloc_t.template operator()<float>(T * HD);
      comp_sc_tmp = alloc_t.template operator()<float>(T * HD);
      comp_latents = alloc_t.template operator()<float>(T * HD);
      idx_k_tmp = alloc_t.template operator()<float>(T * IHD);
      idx_q = alloc_t.template operator()<float>(T * INH * IHD);
      idx_head_w = alloc_t.template operator()<float>(T * INH);
      idx_scores = alloc_t.template operator()<float>(T_idx * static_cast<size_t>(max_comp_len));
      cand_bscores = alloc_t.template operator()<float>(T_idx * max_cblocks);
      cand_mask = alloc_t.template operator()<uint8_t>(T_idx * static_cast<size_t>(max_comp_len));
      phase_high = std::max(phase_high, arena.offset);

      // Phase C: MoE (routed + grouped WMMA + shared + secondary EXL3 buffers).
      arena.offset = phase_start;
      moe_logits = alloc_t.template operator()<float>(T * E_max);
      moe_topk_ids = alloc_t.template operator()<int>(moe_slots);
      moe_topk_w = alloc_t.template operator()<float>(moe_slots);
      moe_gate = alloc_t.template operator()<float>(moe_slots * I);
      moe_up = alloc_t.template operator()<float>(moe_slots * I);
      moe_act = alloc_t.template operator()<float>(moe_slots * I);
      moe_exp_out = alloc_t.template operator()<float>(moe_slots * H);
      moe_wmma_order = alloc_t.template operator()<int>(moe_slots);
      moe_wmma_buckets = alloc_t.template operator()<Dsv41MoeWmmaBucket>(moe_slots);
      moe_wmma_xh_pack = alloc_t.template operator()<__half>(moe_slots * std::max(H, I));
      moe_wmma_part_pack = alloc_t.template operator()<float>(moe_slots * std::max(H, I));
      shared_gate = alloc_t.template operator()<float>(T * SI);
      shared_up = alloc_t.template operator()<float>(T * SI);
      shared_act = alloc_t.template operator()<float>(T * SI);
      shared_out = alloc_t.template operator()<float>(T * H);
      exl3_xh_b = alloc_t.template operator()<__half>(exl3_xh_b_elems);
      exl3_part_b = alloc_t.template operator()<float>(exl3_part_b_elems);
      exl3_part_b_cap = exl3_part_b_elems;
      phase_high = std::max(phase_high, arena.offset);
      arena.offset = phase_high;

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

}  // namespace crucible::deepseekv41
