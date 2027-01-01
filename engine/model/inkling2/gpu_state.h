// HIP device state (KV cache + 48x4 FP32 short-conv rings) and activation workspace for inkling2_loop.
// All device pools use RAII DeviceArena members and checked byte-size arithmetic.
#pragma once

#include "../../exl3/exl3.h"
#include "../../exl3/head_screen.h"
#include "head_policy.h"
#include "../../gfx1151/common.h"
#include "../../runtime/pass_wait.h"
#include "arena_plan.h"
#include "geometry.h"
#include "gpu_arena.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

static_assert(kInkling2Mini.unpadded_vocab == kHeadScreenInkling2Tokens);
static_assert(kInkling2Mini.hidden == kHeadScreenDimInkling2);

struct Inkling2HeadScreen {
  HeadScreenWeights weights;
  HeadScreenWorkspace scratch;

  explicit Inkling2HeadScreen(const Inkling2LinearRef& head)
      : weights(head.tiles, head.suh, head.svh, head.in_dim, head.out_dim, head.k, 0) {
    scratch.Init(head.in_dim, head.out_dim);
  }
};

struct DeviceKvSlot {
  bool is_sliding = false;
  int capacity = 0;
  float* k = nullptr;  // [capacity, kv_dim]
  float* v = nullptr;  // [capacity, kv_dim]
};

// K and V rows of one target attention visit. The typed accessors refuse an element type that differs from the
// allocation, so no reader can take FP32 rows for BF16 rows.
struct TargetKvSlot {
  bool is_sliding = false;
  int capacity = 0;
  KvFormat format = KvFormat::kF32;
  KvPages pages;  // Paged full visits use the table instead of k and v.
  uint8_t* k = nullptr;  // [capacity, kv_dim]
  uint8_t* v = nullptr;  // [capacity, kv_dim]

  template <class Kv>
  Kv* K() const { return Typed<Kv>(k); }
  template <class Kv>
  Kv* V() const { return Typed<Kv>(v); }

 private:
  template <class Kv>
  Kv* Typed(uint8_t* p) const {
    if (format != kKvFormatOf<Kv>) throw std::logic_error("inkling2: KV element type differs from the state format");
    return reinterpret_cast<Kv*>(p);
  }
};

struct DeviceConvSlot {
  int hist_len = 0;       // sconv_kernel - 1
  float* k = nullptr;     // [hist_len, kv_dim]
  float* v = nullptr;     // [hist_len, kv_dim]
  float* attn = nullptr;  // [hist_len, D]
  float* mlp = nullptr;   // [hist_len, D]
};

struct Inkling2DeviceState {
  Inkling2Geometry geom;
  Inkling2Route route;
  int max_ctx = 0;
  int pos = 0;
  KvFormat kv_format;

  DeviceArena kv_arena;
  DeviceArena page_table_arena;
  uint8_t** page_table = nullptr;
  DeviceArena conv_arena;
  size_t kv_pool_bytes = 0;
  size_t conv_pool_bytes = 0;

  std::vector<TargetKvSlot> kv;
  std::vector<DeviceConvSlot> conv;

  Inkling2DeviceState(const Inkling2Geometry& g, int max_context, KvFormat format = KvFormat::kF32,
                      bool paged = false)
      : geom(g), max_ctx(max_context), pos(0), kv_format(format) {
    const Inkling2StateBytesPlan plan = PlanInkling2StateBytes(g, max_context, format, paged);
    page_table_arena = DeviceArena(plan.page_table_bytes);
    page_table = reinterpret_cast<uint8_t**>(page_table_arena.base);
    kv_pool_bytes = plan.kv_pool_bytes;
    conv_pool_bytes = plan.conv_pool_bytes;

    auto sched = g.BuildSchedule();
    // Rollback copies the sliding matrices as one pitched array. The slot
    // indices still follow the original logical visit order.
    std::stable_partition(sched.begin(), sched.end(), [](const AppStep& s) { return !s.is_full; });
    const int apps = g.LogicalApps();
    const size_t apps_u = static_cast<size_t>(apps);
    const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
    const size_t d = size_t(g.hidden);
    const int hist = g.sconv_kernel > 1 ? (g.sconv_kernel - 1) : 0;

    kv.resize(apps_u);
    conv.resize(apps_u);

    std::vector<size_t> kv_k_off(apps_u), kv_v_off(apps_u);
    std::vector<size_t> ck_off(apps_u), cv_off(apps_u), ca_off(apps_u), cm_off(apps_u);
    size_t kv_elems = 0;
    size_t conv_elems = 0;
    int full_visit = 0;
    for (const AppStep& s : sched) {
      const size_t slot = size_t(s.cache_slot);
      const int cap = s.is_full ? max_context : std::min(max_context, g.sliding_window);
      kv[slot].is_sliding = !s.is_full;
      kv[slot].capacity = cap;
      kv[slot].format = format;
      if (paged && s.is_full) {
        kv[slot].pages = {page_table, full_visit++};
      } else {
        const size_t slot_kv = CheckedMulBytes(size_t(cap), kv_dim);
        kv_k_off[slot] = kv_elems;
        kv_elems = CheckedAddBytes(kv_elems, slot_kv);
        kv_v_off[slot] = kv_elems;
        kv_elems = CheckedAddBytes(kv_elems, slot_kv);
      }

      const size_t hist_kv = CheckedMulBytes(size_t(hist), kv_dim);
      const size_t hist_d = CheckedMulBytes(size_t(hist), d);
      conv[slot].hist_len = hist;
      ck_off[slot] = conv_elems;
      conv_elems = CheckedAddBytes(conv_elems, hist_kv);
      cv_off[slot] = conv_elems;
      conv_elems = CheckedAddBytes(conv_elems, hist_kv);
      ca_off[slot] = conv_elems;
      conv_elems = CheckedAddBytes(conv_elems, hist_d);
      cm_off[slot] = conv_elems;
      conv_elems = CheckedAddBytes(conv_elems, hist_d);
    }

    kv_arena = DeviceArena(kv_pool_bytes);
    conv_arena = DeviceArena(conv_pool_bytes);
    uint8_t* kv_base = kv_arena.base;
    const size_t kv_bytes = KvElemBytes(format);
    float* conv_base = reinterpret_cast<float*>(conv_arena.base);

    for (int s = 0; s < apps; ++s) {
      if (!kv[size_t(s)].pages.table) {
        kv[size_t(s)].k = kv_base + kv_k_off[size_t(s)] * kv_bytes;
        kv[size_t(s)].v = kv_base + kv_v_off[size_t(s)] * kv_bytes;
      }
      conv[size_t(s)].k = conv_base ? (conv_base + ck_off[size_t(s)]) : nullptr;
      conv[size_t(s)].v = conv_base ? (conv_base + cv_off[size_t(s)]) : nullptr;
      conv[size_t(s)].attn = conv_base ? (conv_base + ca_off[size_t(s)]) : nullptr;
      conv[size_t(s)].mlp = conv_base ? (conv_base + cm_off[size_t(s)]) : nullptr;
    }
    Reset();
  }

  Inkling2DeviceState(const Inkling2DeviceState&) = delete;
  Inkling2DeviceState& operator=(const Inkling2DeviceState&) = delete;

  void Reset(hipStream_t stream = nullptr) {
    pos = 0;
    if (kv_pool_bytes > 0 && kv_arena.base) HIP_OK(hipMemsetAsync(kv_arena.base, 0, kv_pool_bytes, stream));
    if (conv_pool_bytes > 0 && conv_arena.base) HIP_OK(hipMemsetAsync(conv_arena.base, 0, conv_pool_bytes, stream));
  }
};

// Sliding KV and short convolutions overwrite live history. During verify
// give each matrix a private row range instead. Full KV is append-only.
struct Inkling2VerifyStaging {
  Inkling2Geometry geom;
  int max_rows;
  KvFormat kv_format;
  DeviceArena conv, swa;
  const Inkling2DeviceState* source = nullptr;
  int pos = 0, rows = 0;

  Inkling2VerifyStaging(const Inkling2Geometry& g, int limit, KvFormat format = KvFormat::kF32)
      : geom(g), max_rows(limit), kv_format(format) {
    if (!g.IsValid() || limit < 2) throw std::invalid_argument("inkling2: invalid verification dimensions");
    const auto kv = CheckedDimProd(g.kv_heads, g.head_dim);
    const auto pair_bytes = CheckedMul3(2, limit, sizeof(float));
    if (g.sconv_kernel > 1) {
      conv = DeviceArena(CheckedMul3(g.LogicalApps(), CheckedAddBytes(kv, g.hidden), pair_bytes));
    }
    swa = DeviceArena(CheckedMul3(g.TotalSlidingApps(), kv, CheckedMul3(2, limit, KvElemBytes(format))));
  }

  // The state allocator packs matrices without gaps. Replace the history
  // length with max_rows while preserving its physical (not logical) order.
  float* ConvRows(const Inkling2DeviceState& st, const float* matrix) const {
    return StagedRows(conv, st.conv_arena, matrix, geom.sconv_kernel - 1);
  }
  template <class Kv>
  Kv* KvRows(const Inkling2DeviceState& st, const Kv* matrix) const {
    if (kv_format != kKvFormatOf<Kv> || st.kv_format != kv_format) {
      throw std::logic_error("inkling2: verification staging and state use different KV formats");
    }
    return StagedRows(swa, st.kv_arena, matrix, std::min(st.max_ctx, geom.sliding_window));
  }

 private:
  template <class T>
  T* StagedRows(const DeviceArena& staged, const DeviceArena& live, const T* matrix, int capacity) const {
    const size_t first_channel = size_t(matrix - reinterpret_cast<const T*>(live.base)) / capacity;
    return reinterpret_cast<T*>(staged.base) + first_channel * max_rows;
  }
};

// BF16 rows hold only values that activation rounding produced. Reject a launch that would store or read others.
inline void RequireKvFormat(const Inkling2DeviceState& st, bool bf16_act_rounding,
                            const Inkling2VerifyStaging* verify = nullptr) {
  if (st.kv_format == KvFormat::kBf16 && !bf16_act_rounding) {
    throw std::invalid_argument("inkling2: BF16 KV storage needs BF16 activation rounding");
  }
  if (verify && verify->kv_format != st.kv_format) {
    throw std::invalid_argument("inkling2: verification staging and state use different KV formats");
  }
}

struct InklingAttnPrepParams {
  const float* h_in;
  const float* blocks;
  const float* prev_blocks;
  const float* prev_h;
  const float* attn_query;
  const float* msg_queries;
  DeviceMessageGate ctrl[3];
  const float* norm[3];
  float* block_write_dst;
  float* msg_mlp_out;
  float* scratch;
  bool mlp;
  float* out[3];
  int n_blocks;
  int n_prev_blocks;
  int n_tokens;
  int hidden;
  int rank;
  int phys;
  float eps;
  uint8_t is_full;
  uint8_t is_boundary;
  uint8_t has_msg;
  uint8_t bf16_act;
};

struct Inkling2DeviceWorkspace {
  Inkling2Geometry geom;
  int max_tokens = 0;
  int max_logit_rows = 0;
  size_t expert_slots = 0;
  size_t max_vocab_pad = 0;
  size_t max_io = 0;
  int exl3_r = 0;
  DeviceArena pool_arena;
  size_t pool_bytes = 0;

  int* tokens = nullptr;        // [R]
  float* h_cur = nullptr;       // [R, D]
  float* h_next = nullptr;      // [R, D]
  unsigned* router_arrived = nullptr;
  float* prev_h = nullptr;      // [R, D]
  float* blocks = nullptr;      // [MaxBlockStates, R, D]
  float* prev_blocks = nullptr; // [PrevPassBlocks, R, D]
  float* prep_scratch = nullptr;
  float* msg_mlp = nullptr;     // [R, D]

  float* q_in = nullptr;        // [R, D]
  float* k_in = nullptr;        // [R, D]
  float* v_in = nullptr;        // [R, D]
  float* q_lin = nullptr;       // [R, q_dim]
  float* k_lin = nullptr;       // [R, kv_dim]
  float* v_lin = nullptr;       // [R, kv_dim]
  float* k_chunk = nullptr;     // [R, kv_dim] SWA multi-token staged K
  float* v_chunk = nullptr;     // [R, kv_dim] SWA multi-token staged V
  float* rel_lin = nullptr;     // [R, r_dim]
  float* gate_lin = nullptr;    // [R, q_dim]
  float* bias_table = nullptr;  // [R, q_heads, max(rel_extent, sliding_window)]
  float* sinks = nullptr;       // [R, q_heads]
  float* attn_gated = nullptr;  // [R, q_dim]
  float* o_lin = nullptr;       // [R, D]
  float* residual = nullptr;    // [R, D]

  float* mlp_in = nullptr;      // [R, D]
  int* top_k_idx = nullptr;     // [R, top_k]
  float* top_k_w = nullptr;     // [R, top_k]
  ExpertGroup* groups = nullptr;
  int* sorted_slots = nullptr;
  int* packed_rows = nullptr;
  float* expert_gu = nullptr;   // [R, top_k, 2 * moe_inter]
  float* expert_act = nullptr;  // [R, top_k, moe_inter]
  float* expert_out = nullptr;  // [R, top_k, D]
  float* logits = nullptr;      // [max_logit_rows, max_vocab_pad]

  // One table per session, shared by its request graphs. Only target projections use it.
  std::unique_ptr<Inkling2HeadScreen> screen;

  // EXL3 mul1 scratch buffers for reusing engine/exl3/exl3.h directly.
  __half* exl3_xh = nullptr;
  float* exl3_partial = nullptr;

  // Auxiliary zero-initialized arena for exact GPU argmax and keyed-noise sampling scratch.
  static constexpr int kSampleChunks = 32;
  static constexpr int kSampleMaxRows = 64;
  DeviceArena aux_arena;
  int* sample_chunk_ids = nullptr;
  float* sample_chunk_vals = nullptr;
  double* sample_chunk_rates = nullptr;
  int* sample_out_ids = nullptr;
  uint64_t* sample_seeds = nullptr;
  uint64_t* sample_positions = nullptr;
  float* sample_temps = nullptr;
  crucible::runtime::PassWait<crucible::runtime::StreamEvent> pass_wait;

  Inkling2DeviceWorkspace(const Inkling2Geometry& g, int max_r, int max_logit_r = 0)
      : geom(g), max_tokens(max_r) {
    const auto plan = PlanInkling2WorkspaceBytes(g, max_r, max_logit_r);
    max_vocab_pad = plan.max_vocab_pad;
    max_io = plan.max_io;
    exl3_r = int(plan.exl3_r);
    max_logit_rows = int(plan.max_logit_rows);
    pool_bytes = plan.pool_bytes;
    pool_arena = DeviceArena(pool_bytes);

    const size_t r = size_t(max_r);
    const size_t d = size_t(g.hidden);
    const size_t q_dim = CheckedDimProd(g.q_heads, g.head_dim);
    const size_t kv_dim = CheckedDimProd(g.kv_heads, g.head_dim);
    const size_t r_dim = CheckedDimProd(g.q_heads, g.d_rel);
    const size_t two_inter = CheckedMulBytes(2, size_t(g.moe_inter));
    const size_t max_rel_ext = size_t(std::max(g.rel_extent, g.sliding_window));
    const size_t max_blocks = size_t(std::max(1, g.MaxBlockStates()));
    const size_t pre_b = size_t(std::max(1, g.PreLoopBlocks()));
    const size_t prev_b = size_t(std::max(1, g.PrevPassBlocks()));

    auto alloc = [&](size_t bytes) { return pool_arena.AllocBytes(bytes); };

    tokens = reinterpret_cast<int*>(alloc(CheckedMulBytes(r, sizeof(int))));
    h_cur = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    h_next = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    // Keep the pool layout shared with the Rust fit model. The former loop snapshot
    // is now scratch in the graph-keyed pool, not a separately allocated counter.
    router_arrived = reinterpret_cast<unsigned*>(alloc(CheckedMul3(r, d, sizeof(float))));
    HIP_OK(hipMemset(router_arrived, 0, sizeof(unsigned)));
    prev_h = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    blocks = reinterpret_cast<float*>(alloc(CheckedMul4(max_blocks, r, d, sizeof(float))));
    alloc(CheckedMul4(pre_b, r, d, sizeof(float)));  // Reserved prefix space in the same layout.
    prev_blocks = reinterpret_cast<float*>(alloc(CheckedMul4(prev_b, r, d, sizeof(float))));
    msg_mlp = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));

    prep_scratch = reinterpret_cast<float*>(alloc(CheckedMulBytes(PrepScratchElements(g, r), sizeof(float))));
    q_in = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    k_in = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    v_in = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    q_lin = reinterpret_cast<float*>(alloc(CheckedMul3(r, q_dim, sizeof(float))));
    k_lin = reinterpret_cast<float*>(alloc(CheckedMul3(r, kv_dim, sizeof(float))));
    v_lin = reinterpret_cast<float*>(alloc(CheckedMul3(r, kv_dim, sizeof(float))));
    k_chunk = reinterpret_cast<float*>(alloc(CheckedMul3(r, kv_dim, sizeof(float))));
    v_chunk = reinterpret_cast<float*>(alloc(CheckedMul3(r, kv_dim, sizeof(float))));
    rel_lin = reinterpret_cast<float*>(alloc(CheckedMul3(r, r_dim, sizeof(float))));
    gate_lin = reinterpret_cast<float*>(alloc(CheckedMul3(r, q_dim, sizeof(float))));
    bias_table = reinterpret_cast<float*>(alloc(CheckedMul4(r, size_t(g.q_heads), max_rel_ext, sizeof(float))));
    sinks = reinterpret_cast<float*>(alloc(CheckedMul3(r, size_t(g.q_heads), sizeof(float))));
    attn_gated = reinterpret_cast<float*>(alloc(CheckedMul3(r, q_dim, sizeof(float))));
    o_lin = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    residual = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));

    mlp_in = reinterpret_cast<float*>(alloc(CheckedMul3(r, d, sizeof(float))));
    expert_slots = plan.expert_slots;
    top_k_idx = reinterpret_cast<int*>(alloc(CheckedMulBytes(expert_slots, sizeof(int))));
    top_k_w = reinterpret_cast<float*>(alloc(CheckedMulBytes(expert_slots, sizeof(float))));
    const size_t capacity = std::min(expert_slots, size_t(kMaxGroupedSlots));
    groups = reinterpret_cast<ExpertGroup*>(alloc(ExpertPlanBytes(expert_slots)));
    sorted_slots = reinterpret_cast<int*>(groups + capacity);
    packed_rows = sorted_slots + capacity;
    expert_gu = reinterpret_cast<float*>(alloc(CheckedMul3(expert_slots, two_inter, sizeof(float))));
    expert_act = reinterpret_cast<float*>(alloc(CheckedMul3(expert_slots, size_t(g.moe_inter), sizeof(float))));
    expert_out = reinterpret_cast<float*>(alloc(CheckedMul3(expert_slots, d, sizeof(float))));
    logits = reinterpret_cast<float*>(alloc(CheckedMul3(size_t(max_logit_rows), max_vocab_pad, sizeof(float))));

    exl3_xh = reinterpret_cast<__half*>(alloc(CheckedMul3(size_t(exl3_r), max_io, sizeof(__half))));
    exl3_partial = reinterpret_cast<float*>(alloc(CheckedMul3(size_t(exl3_r), max_io, sizeof(float))));

    const size_t aux_bytes =
        Align256(size_t(kSampleMaxRows * kSampleChunks) * sizeof(int)) +
        Align256(size_t(kSampleMaxRows * kSampleChunks) * sizeof(float)) +
        Align256(size_t(kSampleMaxRows * kSampleChunks) * sizeof(double)) +
        Align256(size_t(kSampleMaxRows) * sizeof(int)) +
        Align256(size_t(kSampleMaxRows) * sizeof(uint64_t)) +
        Align256(size_t(kSampleMaxRows) * sizeof(uint64_t)) +
        Align256(size_t(kSampleMaxRows) * sizeof(float));
    aux_arena = DeviceArena(aux_bytes);
    HIP_OK(hipMemset(aux_arena.base, 0, aux_arena.capacity));
    auto aux_alloc = [&](size_t bytes) { return aux_arena.AllocBytes(bytes); };
    sample_chunk_ids = reinterpret_cast<int*>(aux_alloc(size_t(kSampleMaxRows * kSampleChunks) * sizeof(int)));
    sample_chunk_vals = reinterpret_cast<float*>(aux_alloc(size_t(kSampleMaxRows * kSampleChunks) * sizeof(float)));
    sample_chunk_rates = reinterpret_cast<double*>(aux_alloc(size_t(kSampleMaxRows * kSampleChunks) * sizeof(double)));
    sample_out_ids = reinterpret_cast<int*>(aux_alloc(size_t(kSampleMaxRows) * sizeof(int)));
    sample_seeds = reinterpret_cast<uint64_t*>(aux_alloc(size_t(kSampleMaxRows) * sizeof(uint64_t)));
    sample_positions = reinterpret_cast<uint64_t*>(aux_alloc(size_t(kSampleMaxRows) * sizeof(uint64_t)));
    sample_temps = reinterpret_cast<float*>(aux_alloc(size_t(kSampleMaxRows) * sizeof(float)));
  }

  void ValidateRoute(Inkling2Route route, size_t tokens) const {
    if (CheckedMulBytes(tokens, geom.WithRoute(route).top_k) > expert_slots) {
      throw std::out_of_range("inkling2: routed batch exceeds expert workspace");
    }
  }

  Inkling2DeviceWorkspace(const Inkling2DeviceWorkspace&) = delete;
  Inkling2DeviceWorkspace& operator=(const Inkling2DeviceWorkspace&) = delete;
};

}  // namespace crucible::inkling2
