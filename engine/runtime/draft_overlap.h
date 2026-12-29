// Included after Group and the allocation helpers in engine.hip.
// A separate head workspace lets known MTP catch-up rows run during verification.
#pragma once

#include <utility>

#ifndef __HIPCC__
#include "../exl3/decode_support.h"
#endif

template <int R, class GroupLike, class Launch>
inline void DispatchAsyncHeadGemv(const GroupLike& g, Launch&& launch) {
  const bool front = g.d_front != nullptr;
  if (g.wide) {
    if (front) launch.template operator()<crucible::kMaxWideDecodeK, true>();
    else launch.template operator()<crucible::kMaxWideDecodeK, false>();
    return;
  }
  if (g.has_k6) {
    if (front) launch.template operator()<6, true>();
    else launch.template operator()<6, false>();
    return;
  }
  if (front) launch.template operator()<5, true>();
  else launch.template operator()<5, false>();
}

template <class GroupLike, class Launch>
inline void DispatchAsyncHeadGemvModular(int R, const GroupLike& g, Launch&& launch) {
  launch(R, g.wide, g.has_k6, g.d_front != nullptr);
}

#ifdef __HIPCC__

class AsyncHead {
 public:
  explicit AsyncHead(crucible::DeepConfReadout* confidence = nullptr) : confidence_(confidence) {
    try {
      x_ = Scratch<float>(kMaxRows * kHidden);
      stacks_ = Scratch<float>(kMaxRows * kWide);
      logits_ = Scratch<float>((size_t)kMaxRows * kVocab);
      partial_ = Scratch<float>((size_t)kMaxRows * kVocab);
      xh_ = Scratch<__half>(kMaxRows * kHidden);
      ids_ = Zeros<int>(kMaxRows);
      HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
      HIP_OK(hipEventCreateWithFlags(&ready_, hipEventDisableTiming));
    } catch (...) {
      Release();
      throw;
    }
  }

  AsyncHead(const AsyncHead&) = delete;
  AsyncHead& operator=(const AsyncHead&) = delete;
  ~AsyncHead() { Release(); }

  void Release() noexcept {
    if (hipStream_t s = std::exchange(stream_, nullptr)) {
      HIP_OK_CLEANUP(hipStreamSynchronize(s));
      HIP_OK_CLEANUP(hipStreamDestroy(s));
    }
    if (hipEvent_t ev = std::exchange(ready_, nullptr)) HIP_OK_CLEANUP(hipEventDestroy(ev));
    for (auto& [r, group] : groups_) {
      if (LinJob* p = std::exchange(group.d_jobs, nullptr)) HIP_OK_CLEANUP(hipFree(p));
      group.d_front = nullptr;
    }
    groups_.clear();
    if (float* p = std::exchange(x_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (float* p = std::exchange(stacks_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (float* p = std::exchange(logits_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (float* p = std::exchange(partial_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (__half* p = std::exchange(xh_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (int* p = std::exchange(ids_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (float* p = std::exchange(lora_mid_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    lora_mid_rank_ = 0;
  }

  void Begin(const Group& source, const float* x, const float* stacks, int R,
             const crucible::PeftLoraDev* lora = nullptr,
             const crucible::HeadScreenWeights* screen = nullptr,
             crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact) {
    screen_ws_.active = false;
    last_R_ = R;
    if (!groups_.count(R)) {
      Group g = source;
      if (g.jobs.size() != 1 || g.jobs[0].S != 1) std::abort();
      g.jobs[0].src = x_;
      g.jobs[0].xh = xh_;
      g.jobs[0].partial = partial_;
      g.jobs[0].dst = logits_;
      g.d_jobs = Upload(g.jobs);
      // A front-loaded head (d_front == d_jobs) has only front-order tiles.
      g.d_front = source.d_front == source.d_jobs ? g.d_jobs : nullptr;
      try {
        groups_.emplace(R, std::move(g));
      } catch (...) {
        if (LinJob* p = std::exchange(g.d_jobs, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        throw;
      }
    }
    HIP_OK(hipMemcpyAsync(x_, x, sizeof(float) * R * kHidden, hipMemcpyDeviceToDevice, 0));
    HIP_OK(hipMemcpyAsync(stacks_, stacks, sizeof(float) * R * kWide, hipMemcpyDeviceToDevice, 0));
    HIP_OK(hipEventRecord(ready_, 0));
    HIP_OK(hipStreamWaitEvent(stream_, ready_, 0));
    const bool use_screen = screen && (!lora || !lora->Valid()) && hint != crucible::HeadScreenHint::kExact &&
                            R >= 1 && R <= crucible::kHeadScreenMaxRows;
    if (use_screen) {
      if (!screen_ws_.maxima) screen_ws_.Init(screen->I(), screen->O());
      const int top_b = crucible::HeadScreenTopBForHint(hint);
      screen->Score(x_, xh_, R, top_b, ids_, screen_ws_, stream_, Scores(R), logits_);
      return;
    }
    RunExact(groups_.at(R), R, lora, true);
  }

#ifdef QWEN4_MODEL_TARGET
  void BeginBf16(const uint16_t* head_bf16, const crucible::huff_bf16::Bf16HuffmanDeviceView& head_huff,
                 const float* x, const float* stacks, int R,
                 const crucible::PeftLoraDev* lora = nullptr) {
    screen_ws_.active = false;
    last_R_ = R;
    HIP_OK(hipMemcpyAsync(x_, x, sizeof(float) * R * kHidden, hipMemcpyDeviceToDevice, 0));
    HIP_OK(hipMemcpyAsync(stacks_, stacks, sizeof(float) * R * kWide, hipMemcpyDeviceToDevice, 0));
    HIP_OK(hipEventRecord(ready_, 0));
    HIP_OK(hipStreamWaitEvent(stream_, ready_, 0));
    qwen4::LaunchBf16LinearView(head_bf16, head_huff, kVocab, kHidden, x_, kHidden, logits_, kVocab, nullptr, R,
                                false, false, stream_);
    if (lora && lora->Valid()) {
      EnsureLoraMid(lora->rank);
      crucible::LaunchPeftLoraAddF32(*lora, x_, kHidden, logits_, kVocab, lora_mid_, R,
                                     crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, stream_, true);
    }
    LaunchHeadArgmax(logits_, R, ids_, partial_, Scores(R), stream_);
  }
#endif

  const float* Stacks() const { return stacks_; }
  const float* Logits() const { return logits_; }
  bool IsScreened() const { return screen_ws_.active; }
  const crucible::HeadScreenWorkspace& ScreenWs() const { return screen_ws_; }

  void EnsureFullLogits(const crucible::PeftLoraDev* lora = nullptr) {
    if (!screen_ws_.active) return;
    RunExact(groups_.at(last_R_), last_R_, lora, false);
    HIP_OK(hipStreamSynchronize(stream_));
    screen_ws_.active = false;
  }

  std::vector<int> Finish(float* stacks, int R) {
    HIP_OK(hipStreamSynchronize(stream_));
    HIP_OK(hipMemcpyAsync(stacks, stacks_, sizeof(float) * R * kWide, hipMemcpyDeviceToDevice, 0));
    std::vector<int> ids(R);
    HIP_OK(hipMemcpy(ids.data(), ids_, sizeof(int) * R, hipMemcpyDeviceToHost));
#if CRUCIBLE_DEBUG_NONFINITE & 1
    RequireNoNonfiniteSites();
#endif
    // These are the target rows of a verification pass, not drafts.
    if (screen_ws_.active && confidence_) confidence_->Resolve(ids, logits_, partial_, stream_, [&] {
      RunExact(groups_.at(R), R, nullptr, false);
    });
    sampling::RequireFiniteHeadIds(ids);
    return ids;
  }

 private:
  void RunExact(const Group& g, int R, const crucible::PeftLoraDev* lora, bool run_argmax) {
    LinInKernel<<<(g.nin + 7) / 8, 256, 0, stream_>>>(g.d_jobs, g.d_in, g.nin);
    const bool ring_rows = R > 1 && g.d_front != nullptr && g.jobs[0].dst != nullptr && g.aligned_chunk
#ifndef QWEN4_MODEL_TARGET
                           && !g.wide
#endif
        ;
    if (ring_rows) {
      constexpr int kAsyncRingBlocks = 80;  // matches Engine::kRingBlocks
      const int grid = std::min(kAsyncRingBlocks, g.nitems);
      const bool fo = (g.fuse & 2) != 0;
#ifdef MODULAR_BUILD
#ifdef QWEN4_MODEL_TARGET
      LaunchLinRingRowsModular(R, g.wide, true, grid, g.d_front, g.d_items, g.nitems, fo, stream_);
#else
      LaunchLinRingRowsModular(R, true, grid, g.d_front, g.d_items, g.nitems, fo, stream_);
#endif
#else
      RingRows(g, R, grid, fo);
#endif
      if (!fo) LinOutKernel<<<(g.nout + 7) / 8, 256, 0, stream_>>>(g.d_jobs, g.d_out, g.nout);
    } else {
      switch (R) {
        case 1: Gemv<1>(g); break;
        case 2: Gemv<2>(g); break;
        case 3: Gemv<3>(g); break;
        case 4: Gemv<4>(g); break;
        case 5: Gemv<5>(g); break;
        case 6: Gemv<6>(g); break;
        case 7: Gemv<7>(g); break;
        default: Gemv<8>(g); break;
      }
      LinOutKernel<<<(g.nout + 7) / 8, 256, 0, stream_>>>(g.d_jobs, g.d_out, g.nout);
    }
    if (lora && lora->Valid()) {
      EnsureLoraMid(lora->rank);
      crucible::LaunchPeftLoraAddF32(*lora, x_, kHidden, logits_, kVocab, lora_mid_, R,
                                     crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, stream_, true);
    }
    if (run_argmax) LaunchHeadArgmax(logits_, R, ids_, partial_, Scores(R), stream_);
  }

  template <int R> void Gemv(const Group& g) {
#ifdef MODULAR_BUILD
    DispatchAsyncHeadGemvModular(R, g, [&](int r, bool wide, bool has_k6, bool front) {
      LaunchLinGemvModular(r, wide, has_k6, front, g.d_jobs, g.d_items, g.nitems, g.lds, stream_);
    });
#else
    DispatchAsyncHeadGemv<R>(g, [&]<int K, bool Front>() {
      LinGemvKernel<R, K, Front><<<g.nitems, 256, g.lds, stream_>>>(g.d_jobs, g.d_items, g.nitems);
    });
#endif
  }

#ifndef MODULAR_BUILD
  void RingRows(const Group& g, int R, int grid, bool fo) {
    auto launch = [&]<int RM>() {
#ifdef QWEN4_MODEL_TARGET
      if (g.wide) LinRingRowsWideKernel<RM><<<grid, 320, 0, stream_>>>(g.d_front, g.d_items, g.nitems, fo);
      else
#endif
      LinRingRowsKernel<RM><<<grid, 320, 0, stream_>>>(g.d_front, g.d_items, g.nitems, fo);
    };
    switch (R) {
      case 2: launch.template operator()<2>(); break;
      case 3: launch.template operator()<3>(); break;
      case 4: launch.template operator()<4>(); break;
      case 5: launch.template operator()<5>(); break;
      case 6: launch.template operator()<6>(); break;
      case 7: launch.template operator()<7>(); break;
      default: launch.template operator()<8>(); break;
    }
  }
#endif

  void EnsureLoraMid(int rank) {
    if (rank <= lora_mid_rank_) return;
    if (float* old = std::exchange(lora_mid_, nullptr)) {
      lora_mid_rank_ = 0;
      HIP_OK_CLEANUP(hipFree(old));
    }
    lora_mid_ = Scratch<float>(static_cast<size_t>(kMaxRows) * static_cast<size_t>(rank));
    lora_mid_rank_ = rank;
  }

  crucible::DeepConfRow* Scores(int rows) { return confidence_ ? confidence_->Begin(rows) : nullptr; }
  crucible::DeepConfReadout* confidence_;
  std::map<int, Group> groups_;
  float *x_ = nullptr, *stacks_ = nullptr, *logits_ = nullptr, *partial_ = nullptr;
  float* lora_mid_ = nullptr;
  int lora_mid_rank_ = 0;
  __half* xh_ = nullptr;
  int* ids_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipEvent_t ready_ = nullptr;
  crucible::HeadScreenWorkspace screen_ws_;
  int last_R_ = 0;
};

#endif  // __HIPCC__
