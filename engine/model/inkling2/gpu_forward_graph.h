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
//    (state, workspace, verification staging, taps, position word). A graph
//    replays only when the live objects own those exact allocations.
//  - The weights object is bound at construction and must outlive this object.
//  - The cache is bounded (LRU). Prefill (more than 8 tokens), the on_app
//    callback and the null stream are not captured.
#pragma once

#include "forward_graph_cache.h"
#include "../../gfx1151/graph.h"
#include "gpu_forward.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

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
    const ForwardGraphKey key = MakeKey(n_tokens, logits_mode, bf16_act_rounding, st, ws, tap_ws, verify, capture, abl);

    Cache::CachedGraph* entry = cache_.Find(key);
    if (!entry) entry = &Capture(key, ws, stream, [&] {
      EnqueueForwardBody(dw, n_tokens, pos0, pos_dev_, st, ws, bf16_act_rounding, nullptr, stream, logits_mode, 0,
                         tap_ws, verify, capture, abl);
    });
    std::copy_n(tokens.data(), size_t(n_tokens), host_tokens_.data());
    HIP_OK(hipMemcpyAsync(ws.tokens, host_tokens_.data(), size_t(n_tokens) * sizeof(int), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(pos_dev_), pos0, 1, stream));
    HIP_OK(hipGraphLaunch(entry->handle, stream));
    ws.h_cur = entry->extra.h_cur;
    ws.h_next = entry->extra.h_next;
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
    const ForwardGraphKey key = MakeKey(n_tokens, logits_mode, bf16_act_rounding, st, ws, tap_ws, verify, capture, abl);
    Cache::CachedGraph* entry = cache_.Find(key);
    if (!entry) entry = &Capture(key, ws, stream, [&] {
      EnqueueForwardBody(dw, n_tokens, pos0, pos_dev_, st, ws, bf16_act_rounding, nullptr, stream, logits_mode, 0,
                         tap_ws, verify, capture, abl);
    });
    std::copy_n(tokens.data(), size_t(n_tokens), host_tokens_.data());
    HIP_OK(hipMemcpyAsync(ws.tokens, host_tokens_.data(), size_t(n_tokens) * sizeof(int), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(pos_dev_), pos0, 1, stream));
    HIP_OK(hipGraphLaunch(entry->handle, stream));
    ws.h_cur = entry->extra.h_cur;
    ws.h_next = entry->extra.h_next;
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
  void Clear() { cache_.Clear(); }
  const Cache::Stats& Stats() const { return cache_.stats(); }
  size_t Size() const { return cache_.size(); }
  size_t EagerFallbacks() const { return eager_; }

 private:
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
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    hipGraph_t graph = nullptr;
    try {
      enqueue();
    } catch (...) {
      (void)hipStreamEndCapture(stream, &graph);
      if (graph) (void)hipGraphDestroy(graph);
      ws.h_cur = start_cur;
      ws.h_next = start_next;
      throw;
    }
    const EndState end{ws.h_cur, ws.h_next};
    // The capture only recorded work. Restore the start parity for the launch.
    ws.h_cur = start_cur;
    ws.h_next = start_next;
    HIP_OK(hipStreamEndCapture(stream, &graph));
    hipGraphExec_t exec = nullptr;
    const hipError_t inst = crucible::InstantiateGraph(&exec, graph);
    HIP_OK_CLEANUP(hipGraphDestroy(graph));
    HIP_OK(inst);
    return cache_.Insert(key, exec, end);
  }

  const Inkling2DeviceWeights* dw_;
  DeviceArena pos_arena_;
  int* pos_dev_ = nullptr;
  std::array<int, kMaxGraphForwardTokens> host_tokens_{};
  std::array<int, kMaxGraphForwardTokens> host_positions_{};
  Cache cache_;
  size_t eager_ = 0;
};

}  // namespace crucible::inkling2
