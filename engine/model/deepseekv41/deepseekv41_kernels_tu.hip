// Standalone gfx1151 translation unit for DeepSeek-V4.1-Flash (deepseek_v41) Wave32 HIP kernels.
// Follows Crucible's MODULAR_BUILD + MODULAR_SKIP_SHARED_GLOBALS contract: zero -fgpu-rdc, zero engine.hip include.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "gpu_kernels.h"

#include <stdexcept>
#include <string>

namespace crucible::deepseekv41 {

namespace {
inline void CheckHipLaunch(const char* op) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("deepseek_v41 hip launch failed (") + op + "): " + hipGetErrorString(err));
  }
}
}  // namespace

void LaunchDsv41RmsNorm(const float* x, const float* w, int rows, int dim, float eps, float* out, hipStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     x, w, rows, dim, eps, out);
  CheckHipLaunch("RmsNorm");
}

void LaunchDsv41HcMixesSinkhorn(const float* streams, const float* hc_fn, const float* hc_scale, const float* hc_base,
                                int rows, int hc, int dim, int sinkhorn_iters, float hc_eps, float norm_eps,
                                float* out_pre, float* out_post, float* out_comb, hipStream_t stream) {
  if (rows <= 0) return;
  if (hc <= 0 || hc > 4 || dim <= 0 || sinkhorn_iters <= 0) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid HC dimensions for HcMixesSinkhorn");
  }
  hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     streams, hc_fn, hc_scale, hc_base, rows, hc, dim, sinkhorn_iters, hc_eps, norm_eps, out_pre,
                     out_post, out_comb);
  CheckHipLaunch("HcMixesSinkhorn");
}

void LaunchDsv41HcPreMix(const float* streams, const float* pre_mix, int rows, int hc, int dim, float* out,
                         hipStream_t stream) {
  if (rows <= 0) return;
  if (hc <= 0 || dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid HcPreMix dims");
  hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     streams, pre_mix, rows, hc, dim, out);
  CheckHipLaunch("HcPreMix");
}

void LaunchDsv41HcPostRes(const float* sublayer, const float* residual, const float* post, const float* comb, int rows,
                          int hc, int dim, float* out_streams, hipStream_t stream) {
  if (rows <= 0 || hc <= 0) return;
  if (dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid HcPostRes dim");
  hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(rows * hc)), dim3(256), 0, stream,
                     sublayer, residual, post, comb, rows, hc, dim, out_streams);
  CheckHipLaunch("HcPostRes");
}

void LaunchDsv41RopeAdjacent(float* x, const float* cos_tbl, const float* sin_tbl, const int* positions, int rows,
                             int n_heads, int head_dim, int rope_dim, bool inverse, hipStream_t stream) {
  if (rows <= 0 || n_heads <= 0) return;
  if (head_dim <= 0 || rope_dim <= 0 || rope_dim > head_dim || (rope_dim % 2) != 0) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid RopeAdjacent dims");
  }
  hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(rows * n_heads)), dim3(128), 0, stream,
                     x, cos_tbl, sin_tbl, positions, rows, n_heads, head_dim, rope_dim, inverse ? 1 : 0);
  CheckHipLaunch("RopeAdjacent");
}

void LaunchDsv41CompressorPool(const float* kv_in, const float* score_in, const float* norm_w, int n_groups, int ratio,
                               int head_dim, float eps, float* out, hipStream_t stream) {
  if (n_groups <= 0) return;
  if (ratio <= 0 || head_dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid CompressorPool dims");
  hipLaunchKernelGGL(Dsv41CompressorPoolKernel, dim3(static_cast<unsigned>(n_groups)), dim3(256), 0, stream,
                     kv_in, score_in, norm_w, n_groups, ratio, head_dim, eps, out);
  CheckHipLaunch("CompressorPool");
}

void LaunchDsv41SparseAttn(const float* q, const float* kv_bank, const float* attn_sink, const int* topk_idxs, int rows,
                           int n_heads, int head_dim, int n_topk, float scale, float* out, hipStream_t stream) {
  if (rows <= 0 || n_heads <= 0) return;
  if (head_dim <= 0 || head_dim > 512 || n_topk < 0) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid SparseAttn dims (head_dim must be in 1..512)");
  }
  hipLaunchKernelGGL(Dsv41SparseAttnKernel, dim3(static_cast<unsigned>(rows * n_heads)), dim3(256), 0, stream,
                     q, kv_bank, attn_sink, topk_idxs, rows, n_heads, head_dim, n_topk, scale, out);
  CheckHipLaunch("SparseAttn");
}

void LaunchDsv41IndexerScore(const float* q_idx, const float* head_w, const float* k_cache, const int* comp_lens,
                             const uint8_t* cand_mask, int rows, int end_comp, int n_heads, int head_dim,
                             float* out_scores, hipStream_t stream) {
  if (rows <= 0 || end_comp <= 0) return;
  if (n_heads <= 0 || head_dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid IndexerScore dims");
  hipLaunchKernelGGL(Dsv41IndexerScoreKernel, dim3(static_cast<unsigned>(end_comp), static_cast<unsigned>(rows)),
                     dim3(256), 0, stream, q_idx, head_w, k_cache, comp_lens, cand_mask, rows, end_comp, n_heads,
                     head_dim, out_scores);
  CheckHipLaunch("IndexerScore");
}

void LaunchDsv41CandidateBlockMax(const float* scores, const int* comp_lens, int rows, int end_comp, int block_size,
                                  float* out_bscores, hipStream_t stream) {
  if (rows <= 0 || end_comp <= 0 || block_size <= 0) return;
  const int num_blocks = (end_comp + block_size - 1) / block_size;
  const unsigned gx = static_cast<unsigned>((num_blocks + 255) / 256);
  hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(gx, static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     scores, comp_lens, rows, end_comp, block_size, out_bscores);
  CheckHipLaunch("CandidateBlockMax");
}

void LaunchDsv41EngramGate(float* streams, const float* key, const float* value, const float* q_weight,
                           const float* k_weight, const uint8_t* token_mask, int rows, int hc, int dim, float eps,
                           hipStream_t stream) {
  if (rows <= 0 || hc <= 0) return;
  if (dim <= 0) throw std::invalid_argument("deepseek_v41 gpu: invalid EngramGate dim");
  hipLaunchKernelGGL(Dsv41EngramGateKernel, dim3(static_cast<unsigned>(rows * hc)), dim3(256), 0, stream,
                     streams, key, value, q_weight, k_weight, token_mask, rows, hc, dim, eps);
  CheckHipLaunch("EngramGate");
}

void LaunchDsv41MoeGate(const float* logits, const float* bias, const float* bias_vl, const uint8_t* image_mask,
                        int rows, int n_experts, int topk, float gate_temp, float route_scale, bool norm_topk_prob,
                        int* out_indices, float* out_weights, hipStream_t stream) {
  if (rows <= 0) return;
  if (n_experts <= 0 || n_experts > 512 || topk <= 0 || topk > n_experts || !(gate_temp > 0.0f)) {
    throw std::invalid_argument("deepseek_v41 gpu: invalid MoeGate parameters");
  }
  hipLaunchKernelGGL(Dsv41MoeGateKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     logits, bias, bias_vl, image_mask, rows, n_experts, topk, gate_temp, route_scale,
                     norm_topk_prob ? 1 : 0, out_indices, out_weights);
  CheckHipLaunch("MoeGate");
}

void LaunchDsv41SwigluClamped(const float* gate, const float* up, const float* route_w, int rows, int inter_dim,
                              float limit, float* out, hipStream_t stream) {
  if (rows <= 0 || inter_dim <= 0) return;
  const unsigned gx = static_cast<unsigned>((inter_dim + 255) / 256);
  hipLaunchKernelGGL(Dsv41SwigluClampedKernel, dim3(gx, static_cast<unsigned>(rows)), dim3(256), 0, stream,
                     gate, up, route_w, rows, inter_dim, limit, out);
  CheckHipLaunch("SwigluClamped");
}

void LaunchDsv41Exl3Linear(const uint32_t* tiles, const __half* in_scale, const __half* out_scale, const float* src,
                           __half* xh_scratch, float* partial_scratch, int rows, int in_dim, int out_dim, int k,
                           float* dst, hipStream_t stream) {
  if (rows <= 0) return;
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::invalid_argument("deepseek_v41 gpu: EXL3 in_dim and out_dim must be positive multiples of 128");
  }
  const int in_blks = rows * (in_dim >> 7);
  hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3(static_cast<unsigned>((in_blks + 7) / 8)), dim3(256), 0, stream,
                     src, in_scale, rows, in_dim, xh_scratch);
  CheckHipLaunch("Exl3InTransform");

  if (rows == 1) {
    const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128));
    switch (k) {
      case 15: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<15>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 2: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<2>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 25: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<25>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 3: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<3>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 35: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<35>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 4: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<4>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 5: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<5>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 6: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<6>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 7: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<7>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      case 8: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<8>, grid, dim3(256), 0, stream, tiles, xh_scratch, in_dim, out_dim, partial_scratch); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported EXL3 K");
    }
    CheckHipLaunch("Exl3Gemv");
  } else {
    const dim3 grid(static_cast<unsigned>((out_dim + 63) / 64), static_cast<unsigned>((rows + 31) / 32));
    switch (k) {
      case 15: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<15>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 2: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<2>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 25: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<25>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 3: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<3>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 35: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<35>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 4: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<4>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 5: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<5>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 6: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<6>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 7: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<7>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      case 8: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<8>, grid, dim3(128), 0, stream, tiles, xh_scratch, in_dim, out_dim, rows, partial_scratch); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported EXL3 K");
    }
    CheckHipLaunch("Exl3PrefillGemm");
  }

  const int out_blks = rows * (out_dim >> 7);
  hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3(static_cast<unsigned>((out_blks + 7) / 8)), dim3(256), 0, stream,
                     partial_scratch, out_scale, rows, out_dim, 1, dst);
  CheckHipLaunch("Exl3OutTransform");
}

}  // namespace crucible::deepseekv41
