// Standalone gfx1151 HIP plugin backend for libcrucible_deepseekv41.so (crucible_plugin_v1 family "deepseekv41").
// Links independently of engine/engine.hip alongside deepseekv41_kernels_tu.hip (zero edits to other families).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <memory>
#include <utility>

#include "../gfx1151/runtime_memory_policy.h"
#include "../layers/numerics.h"
#include "deepseekv41_backend.h"

namespace crucible::deepseekv41 {

// External Wave32 gfx1151 kernel entry points compiled in engine/model/deepseekv41/deepseekv41_kernels_tu.hip.
void LaunchDsv41RmsNorm(const float* x, const float* w, int rows, int dim, float eps, float* out, hipStream_t stream);
void LaunchDsv41HcMixesSinkhorn(const float* streams, const float* hc_fn, const float* hc_scale, const float* hc_base,
                                int rows, int hc, int dim, int sinkhorn_iters, float hc_eps, float norm_eps,
                                float* out_pre, float* out_post, float* out_comb, hipStream_t stream);
void LaunchDsv41HcPreMix(const float* streams, const float* pre_mix, int rows, int hc, int dim, float* out,
                         hipStream_t stream);
void LaunchDsv41HcPostRes(const float* sublayer, const float* residual, const float* post, const float* comb, int rows,
                          int hc, int dim, float* out_streams, hipStream_t stream);
void LaunchDsv41RopeAdjacent(float* x, const float* cos_tbl, const float* sin_tbl, const int* positions, int rows,
                             int n_heads, int head_dim, int rope_dim, bool inverse, hipStream_t stream);
void LaunchDsv41CompressorPool(const float* kv_in, const float* score_in, const float* norm_w, int n_groups, int ratio,
                               int head_dim, float eps, float* out, hipStream_t stream);
void LaunchDsv41SparseAttn(const float* q, const float* kv_bank, const float* attn_sink, const int* topk_idxs, int rows,
                           int n_heads, int head_dim, int n_topk, float scale, float* out, hipStream_t stream);
void LaunchDsv41IndexerScore(const float* q_idx, const float* head_w, const float* k_cache, const int* comp_lens,
                             const uint8_t* cand_mask, int rows, int end_comp, int n_heads, int head_dim,
                             float* out_scores, hipStream_t stream);
void LaunchDsv41CandidateBlockMax(const float* scores, const int* comp_lens, int rows, int end_comp, int block_size,
                                  float* out_bscores, hipStream_t stream);
void LaunchDsv41EngramGate(float* streams, const float* key, const float* value, const float* q_weight,
                           const float* k_weight, const uint8_t* token_mask, int rows, int hc, int dim, float eps,
                           hipStream_t stream);
void LaunchDsv41MoeGate(const float* logits, const float* bias, const float* bias_vl, const uint8_t* image_mask,
                        int rows, int n_experts, int topk, float gate_temp, float route_scale, bool norm_topk_prob,
                        int* out_indices, float* out_weights, hipStream_t stream);
void LaunchDsv41SwigluClamped(const float* gate, const float* up, const float* route_w, int rows, int inter_dim,
                              float limit, float* out, hipStream_t stream);
void LaunchDsv41Exl3Linear(const uint32_t* tiles, const __half* in_scale, const __half* out_scale, const float* src,
                           __half* xh_scratch, float* partial_scratch, int rows, int in_dim, int out_dim, int k,
                           float* dst, hipStream_t stream);

#ifndef __HIP_DEVICE_COMPILE__
// Host linker-retained launcher table keeps all 34 gfx1151 kernel instantiations present in
// libcrucible_deepseekv41.so even under --gc-sections so tools/kernel_regs.py check-spills audits every operator.
[[maybe_unused]] __attribute__((used)) static const void* const kDeepseekV41KernelLaunchers[] = {
    reinterpret_cast<const void*>(&LaunchDsv41RmsNorm),
    reinterpret_cast<const void*>(&LaunchDsv41HcMixesSinkhorn),
    reinterpret_cast<const void*>(&LaunchDsv41HcPreMix),
    reinterpret_cast<const void*>(&LaunchDsv41HcPostRes),
    reinterpret_cast<const void*>(&LaunchDsv41RopeAdjacent),
    reinterpret_cast<const void*>(&LaunchDsv41CompressorPool),
    reinterpret_cast<const void*>(&LaunchDsv41SparseAttn),
    reinterpret_cast<const void*>(&LaunchDsv41IndexerScore),
    reinterpret_cast<const void*>(&LaunchDsv41CandidateBlockMax),
    reinterpret_cast<const void*>(&LaunchDsv41EngramGate),
    reinterpret_cast<const void*>(&LaunchDsv41MoeGate),
    reinterpret_cast<const void*>(&LaunchDsv41SwigluClamped),
    reinterpret_cast<const void*>(&LaunchDsv41Exl3Linear),
};
#endif

}  // namespace crucible::deepseekv41

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  crucible::SetRuntimeMemoryDefaults();
  return std::make_unique<deepseekv41::DeepseekV41HostEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  crucible::SetRuntimeMemoryDefaults();
  return std::make_unique<deepseekv41::DeepseekV41HostServe>(config, std::move(sink));
}

}  // namespace crucible::ffi
