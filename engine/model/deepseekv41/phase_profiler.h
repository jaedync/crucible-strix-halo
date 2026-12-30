#pragma once
#include <chrono>
#include "../../gfx1151/common.h"
#include "../../switches.h"

namespace crucible::deepseekv41::gpu_detail {
// Optional env-gated (CRUCIBLE_PROFILE=1) per-phase HIP event profiler (zero overhead when off).
struct Dsv41PhaseProfiler {
  bool enabled = false;
  hipEvent_t ev_a = nullptr;
  hipEvent_t ev_b = nullptr;

  double engram_wait_ms = 0.0;
  double engram_gpu_ms = 0.0;
  double hc_ms = 0.0;
  double attn_qkv_ms = 0.0;
  double comp_ms = 0.0;
  double idx_gpu_ms = 0.0;
  double idx_host_ms = 0.0;
  double attn_core_ms = 0.0;
  double attn_out_ms = 0.0;
  double moe_gate_ms = 0.0;
  double moe_routed_ms = 0.0;
  double moe_shared_ms = 0.0;
  double head_ms = 0.0;
  double rollback_ms = 0.0;

  void Init() {
    const char* env = crucible::SwitchText("CRUCIBLE_PROFILE");
    enabled = (env != nullptr && env[0] == '1' && env[1] == '\0');
    if (enabled) {
      HIP_OK(hipEventCreate(&ev_a));
      HIP_OK(hipEventCreate(&ev_b));
    }
  }
  void Release() noexcept {
    if (ev_a) {
      HIP_OK_CLEANUP(hipEventDestroy(ev_a));
      ev_a = nullptr;
    }
    if (ev_b) {
      HIP_OK_CLEANUP(hipEventDestroy(ev_b));
      ev_b = nullptr;
    }
    enabled = false;
  }
  ~Dsv41PhaseProfiler() { Release(); }

  void ResetPass() noexcept {
    engram_wait_ms = engram_gpu_ms = hc_ms = attn_qkv_ms = comp_ms = 0.0;
    idx_gpu_ms = idx_host_ms = attn_core_ms = attn_out_ms = 0.0;
    moe_gate_ms = moe_routed_ms = moe_shared_ms = head_ms = rollback_ms = 0.0;
  }

  void StartGpu(hipStream_t stream) const {
    if (enabled) HIP_OK(hipEventRecord(ev_a, stream));
  }
  void StopGpu(hipStream_t stream, double& bucket) const {
    if (!enabled) return;
    HIP_OK(hipEventRecord(ev_b, stream));
    HIP_OK(hipEventSynchronize(ev_b));
    float ms = 0.0f;
    HIP_OK(hipEventElapsedTime(&ms, ev_a, ev_b));
    bucket += static_cast<double>(ms);
  }
  static double NowMs() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
  }
};
}  // namespace crucible::deepseekv41::gpu_detail
