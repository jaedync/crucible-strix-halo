// HIP graph capture and replay of the inkling2_loop target forward for the
// AR (1 token) and verification (2..8 tokens) shapes.
//
// Contract:
//  - The graph reads the sequence position from a device word that the host
//    writes with a by-value memset before each launch, so one graph serves
//    every position. Token IDs go to ws.tokens before the launch.
//  - Logits leave the device outside the graph, into a fresh host vector.
//    No graph node refers to host memory.
//  - The cache key holds every device base address that the graph bakes in
//    (state, workspace, verification staging, taps, position and lookahead words). A graph
//    replays only when the live objects own those exact allocations.
//  - The weights object is bound at construction and must outlive this object.
//  - The cache is bounded (LRU). Prefill (more than 8 tokens), the on_app
//    callback and the null stream are not captured.
#pragma once

#include "forward_graph_cache.h"
#include "../../exl3/row_policy.h"
#include "../../gfx1151/graph.h"
#include "../../gfx1151/hip_checks.h"
#include "gpu_forward.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

inline constexpr unsigned kInklingLookaheadSlab = 8u << 10;

struct InklingLookaheadState {
  unsigned progress, sink;
};

// Stripe each matrix by wave. No helper block depends on another block or on
// concurrent execution of the graph. A stalled cursor ends the prefetch early.
template <unsigned Slab = kInklingLookaheadSlab>
__global__ void __launch_bounds__(256) InklingLookaheadKernel(
    const InklingLookaheadSpan* __restrict__ spans, unsigned count, unsigned window, InklingLookaheadState* state) {
  static_assert(Slab % 4096 == 0 && Slab >= 4096 && Slab <= (256u << 10));
  const unsigned lane = threadIdx.x & 31;
  const unsigned wave = blockIdx.x * 8 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const unsigned waves = gridDim.x * 8;
  constexpr unsigned kMaxPolls = 4096;
  unsigned current = 0, limit = window;
  uint32_t acc = 0;
  for (unsigned m = 0; m < count; ++m) {
    const auto span = spans[m];
    // Rotate the first wave so larger slabs do not leave the same waves idle on each short matrix.
    const unsigned start = (span.first / Slab) % waves;
    const unsigned rank = wave < start ? wave + waves - start : wave - start;
    for (unsigned off = rank * Slab; off < span.bytes; off += waves * Slab) {
      const unsigned left = span.bytes - off;
      const unsigned bytes = left < Slab ? left : Slab;
      unsigned polls = 0;
      for (; polls < kMaxPolls; ++polls) {
        unsigned p = 0;
        if (lane == 0) p = __hip_atomic_load(&state->progress, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        p = __builtin_amdgcn_readfirstlane(p);
        if (p >= count) {
          current = count;
          break;
        }
        if (p != current) {
          current = p;
          limit = spans[p].first + window;
        }
        if (current > m || span.first + off + bytes <= limit) break;
        __builtin_amdgcn_s_sleep(8);
      }
      if (polls == kMaxPolls) current = count;
      if (current > m) {
        m = current - 1;  // Skip consumed matrices, or stop at the end of the table.
        break;
      }
      const auto* data = reinterpret_cast<const uint4*>(span.tiles + off / sizeof(uint32_t));
#pragma unroll 8
      for (unsigned i = lane; i < bytes / sizeof(uint4); i += 32) {
        const uint4 v = data[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
      }
    }
  }
  // Keep every read observable without writing model data.
  for (int mask = 16; mask; mask >>= 1) acc ^= __shfl_xor(acc, mask);
  if (lane == 0) atomicXor(&state->sink, acc);
}

class InklingLookahead {
 public:
  InklingLookahead() = default;
  InklingLookahead(const InklingLookahead&) = delete;
  InklingLookahead& operator=(const InklingLookahead&) = delete;
  ~InklingLookahead() {
    if (stream_) {
      HIP_OK_CLEANUP(hipStreamSynchronize(stream_));
      HIP_OK_CLEANUP(hipStreamDestroy(stream_));
    }
    if (ready_) HIP_OK_CLEANUP(hipEventDestroy(ready_));
    if (done_) HIP_OK_CLEANUP(hipEventDestroy(done_));
  }

  void Init(const Inkling2DeviceWeights& dw) {
    blocks_ = RowPolicyInt("CRUCIBLE_LOOKAHEAD", 4, 0, 8);
    if (!blocks_) return;
    const auto& weights = dw.arena1_attn_head;
    const auto spans = PlanInkling2Lookahead(dw.geom, dw.layers, weights.base, weights.offset);
    if (spans.empty()) return;
    window_ = unsigned(RowPolicyInt("CRUCIBLE_LOOKAHEAD_MIB", 8, 1, 32)) << 20;
    count_ = unsigned(spans.size());
    arena_ = DeviceArena(Align256(spans.size() * sizeof(spans[0])) + Align256(sizeof(*state_)));
    spans_ = arena_.UploadVector(spans);
    state_ = reinterpret_cast<InklingLookaheadState*>(arena_.AllocBytes(sizeof(*state_)));
    HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    HIP_OK(hipEventCreateWithFlags(&ready_, hipEventDisableTiming));
    HIP_OK(hipEventCreateWithFlags(&done_, hipEventDisableTiming));
  }
  unsigned* Progress() const { return state_ ? &state_->progress : nullptr; }

  // Launch only after capture succeeds. The caller's stream orders the reset and
  // joins the helper before the next replay can reset the same progress word.
  void Launch(hipGraphExec_t graph, hipStream_t stream) {
    HIP_OK(hipMemsetAsync(state_, 0, sizeof(*state_), stream));
    HIP_OK(hipEventRecord(ready_, stream));
    HIP_OK(hipStreamWaitEvent(stream_, ready_, 0));
    HipStreamSyncGuard guard(stream_);
    InklingLookaheadKernel<<<blocks_, 256, 0, stream_>>>(spans_, count_, window_, state_);
    HIP_OK(hipGetLastError());
    HIP_OK(hipEventRecord(done_, stream_));
    HIP_OK(hipGraphLaunch(graph, stream));
    HIP_OK(hipStreamWaitEvent(stream, done_, 0));
    guard.Dismiss();
  }

 private:
  DeviceArena arena_;
  const InklingLookaheadSpan* spans_ = nullptr;
  InklingLookaheadState* state_ = nullptr;
  unsigned blocks_ = 0, count_ = 0, window_ = 0;
  hipStream_t stream_ = nullptr;
  hipEvent_t ready_ = nullptr, done_ = nullptr;
};

class Inkling2ForwardGraphs {
 public:
  struct EndState {
    float* h_cur = nullptr;
    float* h_next = nullptr;
  };
  using Cache = BoundedGraphCache<hipGraphExec_t, EndState>;

  explicit Inkling2ForwardGraphs(const Inkling2DeviceWeights& dw, size_t max_graphs = kDefaultMaxForwardGraphs)
      : dw_(&dw), pos_arena_(256), cache_(max_graphs, [](hipGraphExec_t e) {
          HIP_OK_CLEANUP(hipGraphExecDestroy(e));
        }) {
    pos_dev_ = reinterpret_cast<int*>(pos_arena_.AllocBytes(kMaxGraphForwardTokens * sizeof(int)));
  }
  Inkling2ForwardGraphs(const Inkling2ForwardGraphs&) = delete;
  Inkling2ForwardGraphs& operator=(const Inkling2ForwardGraphs&) = delete;

  // Same arguments and results as ForwardTokensGpu without on_app. The stream
  // must not be the null stream.
  std::vector<float> Forward(const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
                             Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16_act_rounding,
                             hipStream_t stream, ForwardLogitsMode logits_mode = ForwardLogitsMode::kAllRows,
                             Inkling2MtpDeviceWorkspace* tap_ws = nullptr,
                             Inkling2VerifyStaging* verify = nullptr, DFlashTapBuffer capture = {},
                             crucible::FamilyAblationPass abl = {}) {
    if (&dw != dw_) throw std::invalid_argument("inkling2: forward graphs are bound to other weights");
    if (!stream) throw std::invalid_argument("inkling2: forward graphs need a non-null stream");
    const int n_tokens = int(tokens.size());
    if (n_tokens > kMaxGraphForwardTokens) {
      ++eager_;
      return ForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, nullptr, stream, logits_mode, 0, tap_ws, verify,
                              capture, abl);
    }
    ValidateForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, logits_mode, tap_ws, verify, capture);
    if (n_tokens == 0) return {};
    ws.pass_wait.Begin(false);
    const int pos0 = st.pos;
    Replay(tokens, st, ws, bf16_act_rounding, stream, logits_mode, tap_ws, verify, capture, abl);
    return FinishForwardTokensGpu(dw, n_tokens, pos0, st, ws, stream, logits_mode, verify);
  }

  // Same as Forward(), leaving softcapped logits in ws.logits without a D2H copy.
  // Advances st.pos (or arms verify) synchronously only after the caller drains `stream`.
  void ForwardOnDevice(const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
                       Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16_act_rounding,
                       hipStream_t stream, ForwardLogitsMode logits_mode = ForwardLogitsMode::kAllRows,
                       Inkling2MtpDeviceWorkspace* tap_ws = nullptr,
                       Inkling2VerifyStaging* verify = nullptr, DFlashTapBuffer capture = {},
                       crucible::FamilyAblationPass abl = {}) {
    if (&dw != dw_) throw std::invalid_argument("inkling2: forward graphs are bound to other weights");
    if (!stream) throw std::invalid_argument("inkling2: forward graphs need a non-null stream");
    const int n_tokens = int(tokens.size());
    if (n_tokens == 0) return;
    if (n_tokens > kMaxGraphForwardTokens) {
      throw std::invalid_argument("inkling2: ForwardOnDevice requires n_tokens <= kMaxGraphForwardTokens");
    }
    ValidateForwardTokensGpu(dw, tokens, st, ws, bf16_act_rounding, logits_mode, tap_ws, verify, capture);
    ws.pass_wait.Begin(false);
    const int pos0 = st.pos;
    Replay(tokens, st, ws, bf16_act_rounding, stream, logits_mode, tap_ws, verify, capture, abl);
    if (verify) {
      verify->source = &st;
      verify->pos = pos0;
      verify->rows = n_tokens;
    } else {
      st.pos = pos0 + n_tokens;
    }
  }

  std::vector<float> ForwardSlots(const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
                                  const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
                                  bool bf16, hipStream_t stream, ForwardLogitsMode mode, DFlashTapBuffer capture = {},
                                  crucible::FamilyAblationPass abl = {});

  void ForwardSlotsOnDevice(const Inkling2DeviceWeights& dw, const std::vector<int>& tokens,
                            const std::vector<Inkling2DeviceState*>& slots, Inkling2DeviceWorkspace& ws,
                            bool bf16, hipStream_t stream, ForwardLogitsMode mode, DFlashTapBuffer capture = {},
                            crucible::FamilyAblationPass abl = {});

  // Drops every graph. Call it before freeing or replacing a bound object.
  void Clear() {
    cache_.Clear();
    lookahead_.reset();
  }
  const Cache::Stats& Stats() const { return cache_.stats(); }
  size_t Size() const { return cache_.size(); }
  size_t EagerFallbacks() const { return eager_; }

 private:
  void Replay(const std::vector<int>& tokens, Inkling2DeviceState& st, Inkling2DeviceWorkspace& ws, bool bf16,
              hipStream_t stream, ForwardLogitsMode mode, Inkling2MtpDeviceWorkspace* taps,
              Inkling2VerifyStaging* verify, DFlashTapBuffer capture, crucible::FamilyAblationPass abl) {
    const int n = int(tokens.size());
    auto key = MakeKey(n, mode, bf16, st, ws, taps, verify, capture, abl);
    unsigned* progress = nullptr;
    if (n == 1 && !taps && !verify && !capture.geom &&
        mode != ForwardLogitsMode::kSkipLogits && mode != ForwardLogitsMode::kLastRowOnly) {
      if (!lookahead_) {
        auto helper = std::make_unique<InklingLookahead>();
        helper->Init(*dw_);
        lookahead_ = std::move(helper);
      }
      progress = lookahead_->Progress();
      key.lookahead_progress = reinterpret_cast<uintptr_t>(progress);
    }
    auto* entry = cache_.Find(key);
    if (!entry) entry = &Capture(key, ws, stream, [&] {
      EnqueueForwardBody(*dw_, n, st.pos, pos_dev_, st, ws, bf16, nullptr, stream, mode, 0, taps, verify, capture,
                         abl, SerialRows{}, progress);
    });
    HipStreamSyncGuard guard(stream);
    std::copy_n(tokens.data(), tokens.size(), host_tokens_.data());
    HIP_OK(hipMemcpyAsync(ws.tokens, host_tokens_.data(), tokens.size() * sizeof(int), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(pos_dev_), st.pos, 1, stream));
    if (progress) lookahead_->Launch(entry->handle, stream);
    else HIP_OK(hipGraphLaunch(entry->handle, stream));
    guard.Dismiss();
    ws.h_cur = entry->extra.h_cur;
    ws.h_next = entry->extra.h_next;
  }

  ForwardGraphKey MakeKey(int n_tokens, ForwardLogitsMode mode, bool bf16, const Inkling2DeviceState& st,
                          const Inkling2DeviceWorkspace& ws, const Inkling2MtpDeviceWorkspace* tap_ws,
                          const Inkling2VerifyStaging* verify, DFlashTapBuffer capture,
                          crucible::FamilyAblationPass abl = {}) const {
    auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
    ForwardGraphKey k;
    k.n_tokens = n_tokens;
    k.logits_mode = int(mode);
    k.bf16_act = bf16;
    k.kv_elem_bytes = int(KvElemBytes(st.kv_format));
    k.route = st.route;
    k.numerics_exact = crucible::NumericsExact();
    k.kv_splits = k.numerics_exact ? 0 : SplitCount(ws, n_tokens, st.pos, verify != nullptr);
    k.weights = addr(dw_);
    k.kv_base = addr(st.kv_arena.base);
    k.page_table = addr(st.page_table);
    k.conv_base = addr(st.conv_arena.base);
    k.max_ctx = st.max_ctx;
    k.ws_base = addr(ws.pool_arena.base);
    if (ScreenBlocks(mode)) k.screen = addr(ws.screen.get());
    k.ws_max_tokens = ws.max_tokens;
    k.ws_max_logit_rows = ws.max_logit_rows;
    k.h_cur = addr(ws.h_cur);
    k.h_next = addr(ws.h_next);
    k.taps = tap_ws ? addr(tap_ws->taps) : 0;
    k.verify_conv = verify ? addr(verify->conv.base) : 0;
    k.verify_swa = verify ? addr(verify->swa.base) : 0;
    k.verify_rows = verify ? verify->max_rows : 0;
    k.draft_rows = addr(capture.rows);
    if (capture.geom) {
      static_assert(kDFlashMaxTaps == 8);
      k.draft_num_taps = capture.geom->num_taps;
      k.draft_tap_ids = capture.geom->target_layer_ids;
    }
    k.pos_dev = addr(pos_dev_);
    k.ablate = abl.Active() ? addr(abl.abl) : 0;
    k.ablate_stock_mask = abl.Active() ? abl.stock_mask : 0;
    return k;
  }

  template <class Enqueue>
  Cache::CachedGraph& Capture(const ForwardGraphKey& key, Inkling2DeviceWorkspace& ws, hipStream_t stream,
                              Enqueue enqueue) {
    float* const start_cur = ws.h_cur;
    float* const start_next = ws.h_next;
    HipGraphCapture capture(stream);
    try {
      enqueue();
    } catch (...) {
      ws.h_cur = start_cur;
      ws.h_next = start_next;
      throw;
    }
    const EndState end{ws.h_cur, ws.h_next};
    // The capture only recorded work. Restore the start parity for the launch.
    ws.h_cur = start_cur;
    ws.h_next = start_next;
    hipGraphExec_t exec = nullptr;
    HIP_OK(crucible::InstantiateGraph(&exec, capture.Finish()));
    return cache_.Insert(key, exec, end);
  }

  const Inkling2DeviceWeights* dw_;
  DeviceArena pos_arena_;
  int* pos_dev_ = nullptr;
  std::array<int, kMaxGraphForwardTokens> host_tokens_{};
  std::array<int, kMaxGraphForwardTokens> host_positions_{};
  std::unique_ptr<InklingLookahead> lookahead_;  // Outlives every graph that publishes progress.
  Cache cache_;
  size_t eager_ = 0;
};

}  // namespace crucible::inkling2
