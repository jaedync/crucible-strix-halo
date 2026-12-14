// Full 40-layer GPU forward, chunked prefill, overlapped NVMe Engram prefetch, channel-staggered K=1.5/2.0 MoE,
// grouped WMMA prefill, DSpark 3-layer speculative drafter, and zero-replay rollback orchestrator for deepseek_v41.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../gfx1151/common.h"
#include "cpu_ref.h"
#include "dspark.h"
#include "gpu_kernels.h"
#include "gpu_state.h"
#include "gpu_weights.h"

namespace crucible::deepseekv41 {

namespace gpu_detail {

inline void CheckLaunch(const char* op) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("deepseek_v41 gpu launch failed (") + op + "): " + hipGetErrorString(err));
  }
}

// Dispatches dense FP32 or EXL3 mul1 K in {15, 2, 25, 3, 35, 4..8} linear projection on GPU.
// When exact_mode == true and rows <= 8, uses row-invariant Dsv41Exl3GemvKernel so verify (rows = k+1) and
// AR (rows == 1) match to 0-ULP! For prefill (rows > 1, !exact_mode), uses FP16 WMMA Dsv41Exl3PrefillGemmKernel.
inline void RunDeviceLinear(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream) {
  if (rows <= 0) return;
  if (!lin.IsExl3()) {
    const dim3 grid(static_cast<unsigned>((lin.out_dim + 7) / 8), static_cast<unsigned>(rows));
    hipLaunchKernelGGL(Dsv41DenseLinearKernel, grid, dim3(256), 0, stream, src, lin.weight_f32, rows, lin.in_dim,
                       lin.out_dim, round_bf16 ? 1 : 0, dst);
    CheckLaunch("DenseLinear");
    return;
  }

  const int in_blks = rows * (lin.in_dim >> 7);
  hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3(static_cast<unsigned>((in_blks + 7) / 8)), dim3(256), 0, stream,
                     src, lin.in_scale, rows, lin.in_dim, xh_scratch);
  CheckLaunch("Exl3InTransform");

  // Under exact_mode, always use row-invariant Dsv41Exl3GemvKernel so prefill, chunked prefill, verify, and
  // single-token AR decode share identical accumulation order (0-ULP contract).
  const bool use_gemv = (rows == 1) || exact_mode;
  if (use_gemv) {
    const dim3 grid(static_cast<unsigned>((lin.out_dim + 127) / 128), static_cast<unsigned>(rows));
    switch (lin.exl3_k) {
      case 15: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<15>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 2: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<2>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 25: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<25>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 3: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<3>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 35: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<35>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 4: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<4>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 5: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<5>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 6: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<6>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 7: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<7>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      case 8: hipLaunchKernelGGL(Dsv41Exl3GemvKernel<8>, grid, dim3(256), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, part_scratch); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported EXL3 K");
    }
    CheckLaunch("Exl3Gemv");
  } else {
    const dim3 grid(static_cast<unsigned>((lin.out_dim + 63) / 64), static_cast<unsigned>((rows + 31) / 32));
    switch (lin.exl3_k) {
      case 15: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<15>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 2: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<2>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 25: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<25>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 3: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<3>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 35: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<35>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 4: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<4>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 5: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<5>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 6: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<6>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 7: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<7>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      case 8: hipLaunchKernelGGL(Dsv41Exl3PrefillGemmKernel<8>, grid, dim3(128), 0, stream, lin.tiles, xh_scratch, lin.in_dim, lin.out_dim, rows, part_scratch); break;
      default: throw std::invalid_argument("deepseek_v41 gpu: unsupported EXL3 K");
    }
    CheckLaunch("Exl3PrefillGemm");
  }

  const int out_blks = rows * (lin.out_dim >> 7);
  hipLaunchKernelGGL(Dsv41Exl3OutTransformKernel, dim3(static_cast<unsigned>((out_blks + 7) / 8)), dim3(256), 0, stream,
                     part_scratch, lin.out_scale, rows, lin.out_dim, 1, round_bf16 ? 1 : 0, dst);
  CheckLaunch("Exl3OutTransform");
}

inline void LaunchMoeExactForK(int k, const Dsv41DeviceExpert* d_experts, const int* d_ids, int total_slots,
                               const __half* xh_a, const __half* xh_b, int in_dim, int out_dim, int is_down,
                               float* part_a, float* part_b, hipStream_t stream) {
  if (total_slots <= 0 || out_dim <= 0) return;
  const size_t total_y = static_cast<size_t>(total_slots) * (is_down ? 1u : 2u);
  const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128), ClampGridDimY(total_y));
  switch (k) {
    case 15: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<15>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 2: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<2>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 25: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<25>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 3: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<3>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 35: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<35>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 4: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<4>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 5: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<5>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 6: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<6>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 7: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<7>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    case 8: hipLaunchKernelGGL(Dsv41MoeExactGemvKernel<8>, grid, dim3(256), 0, stream, d_experts, d_ids, total_slots, xh_a, xh_b, in_dim, out_dim, is_down, part_a, part_b); break;
    default: throw std::invalid_argument("deepseek_v41 gpu: unsupported MoE EXL3 K");
  }
  CheckLaunch("MoeExactGemv");
}

inline void LaunchMoeGroupedWmmaForK(int k, const Dsv41DeviceExpert* d_experts, const Dsv41MoeWmmaBucket* d_buckets,
                                     int n_buckets, int max_bucket_rows, const __half* xh_packed, int in_dim,
                                     int out_dim, int mat_kind, float* part_packed, hipStream_t stream) {
  if (n_buckets <= 0 || max_bucket_rows <= 0) return;
  const dim3 grid(static_cast<unsigned>((out_dim + 63) / 64), static_cast<unsigned>((max_bucket_rows + 31) / 32),
                  static_cast<unsigned>(n_buckets));
  switch (k) {
    case 15: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<15>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 2: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<2>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 25: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<25>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 3: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<3>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 35: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<35>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 4: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<4>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 5: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<5>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 6: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<6>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 7: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<7>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    case 8: hipLaunchKernelGGL(Dsv41MoeGroupedWmmaKernel<8>, grid, dim3(128), 0, stream, d_experts, d_buckets, n_buckets, xh_packed, in_dim, out_dim, mat_kind, part_packed); break;
    default: throw std::invalid_argument("deepseek_v41 gpu: unsupported MoE WMMA K");
  }
  CheckLaunch("MoeGroupedWmma");
}

inline int ScoringModeFromConfig(const std::string& sf) {
  if (sf == "sigmoid") return 1;
  if (sf == "softmax") return 2;
  return 0;
}

// Executes routed + shared MoE sublayer on GPU.
// Uses channel-staggered K=1.5/K=2.0 fused GEMV on default decode, exact ascending GEMV in exact mode,
// grouped WMMA GEMM on default multi-token prefill, batched dense GEMV for all-dense, and per-slot fallback for mixed.
inline void RunDeviceMoeSublayer(const Dsv41DeviceLinear& gate_proj, const float* gate_bias, const float* gate_bias_vl,
                                 const Dsv41DeviceExpert* d_experts, const std::vector<Dsv41DeviceExpert>& host_experts,
                                 bool all_exl3, bool all_dense, bool all_k15, bool all_k2,
                                 const Dsv41DeviceExpert& shared_expert, int n_experts, int topk, bool has_shared,
                                 const DeepseekV41Geometry& g, int scoring_mode, const float* sub_in,
                                 const uint8_t* d_image_mask, int rows, bool exact_mode, Dsv41DeviceWorkspace& ws,
                                 float* sub_out, hipStream_t stream) {
  const int H = g.hidden_size;
  const int I = g.moe_intermediate_size;
  if (rows <= 0 || topk <= 0) return;
  const int total_slots = rows * topk;
  const unsigned slot_grid_y = ClampGridDimY(static_cast<size_t>(total_slots));
  const unsigned row_grid_y = ClampGridDimY(static_cast<size_t>(rows));

  // 1. Router gate projection + scoring_func + noaux_tc top-k selection.
  RunDeviceLinear(gate_proj, sub_in, rows, /*round_bf16=*/false, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                  ws.moe_logits, stream);
  hipLaunchKernelGGL(Dsv41MoeGateKernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream, ws.moe_logits,
                     gate_bias, gate_bias_vl, d_image_mask, rows, n_experts, topk, g.gate_temp, g.routed_scaling_factor,
                     g.norm_topk_prob ? 1 : 0, scoring_mode, ws.moe_topk_ids, ws.moe_topk_w);
  CheckLaunch("MoeGate");

  const bool use_staggered = all_exl3 && (!exact_mode) && (rows == 1) && (all_k15 || all_k2);
  const bool use_grouped_wmma = all_exl3 && (!exact_mode) && (rows > 1) && (all_k15 || all_k2);
  const bool is_mixed = !all_exl3 && !all_dense;
  std::vector<int> h_mixed_ids;
  if (is_mixed) {
    h_mixed_ids.resize(static_cast<size_t>(total_slots), -1);
    HIP_OK(hipMemcpyAsync(h_mixed_ids.data(), ws.moe_topk_ids, static_cast<size_t>(total_slots) * sizeof(int),
                          hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
  }
  int wmma_n_buckets = 0;
  int wmma_max_cnt = 0;
  if (use_grouped_wmma) {
    // Group slots by expert_id ONCE per MoE layer into pre-allocated workspace scratch (shared by w1, w3, w2).
    std::vector<int> h_ids(static_cast<size_t>(total_slots));
    HIP_OK(hipMemcpyAsync(h_ids.data(), ws.moe_topk_ids, static_cast<size_t>(total_slots) * sizeof(int),
                          hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    std::vector<int> order(static_cast<size_t>(total_slots));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return (h_ids[static_cast<size_t>(a)] != h_ids[static_cast<size_t>(b)])
                 ? (h_ids[static_cast<size_t>(a)] < h_ids[static_cast<size_t>(b)])
                 : (a < b);
    });
    std::vector<Dsv41MoeWmmaBucket> buckets;
    buckets.reserve(static_cast<size_t>(total_slots));
    for (int i = 0; i < total_slots;) {
      const int e = h_ids[static_cast<size_t>(order[static_cast<size_t>(i)])];
      int j = i + 1;
      while (j < total_slots && h_ids[static_cast<size_t>(order[static_cast<size_t>(j)])] == e) ++j;
      if (e >= 0) {
        buckets.push_back({e, i, j - i});
        wmma_max_cnt = std::max(wmma_max_cnt, j - i);
      }
      i = j;
    }
    wmma_n_buckets = static_cast<int>(buckets.size());
    HIP_OK(hipMemcpyWithStream(ws.moe_wmma_order, order.data(), static_cast<size_t>(total_slots) * sizeof(int),
                               hipMemcpyHostToDevice, stream));
    if (!buckets.empty()) {
      HIP_OK(hipMemcpyWithStream(ws.moe_wmma_buckets, buckets.data(), buckets.size() * sizeof(Dsv41MoeWmmaBucket),
                                 hipMemcpyHostToDevice, stream));
    }
  }

  // 2. Routed experts w1, w3 -> SwiGLU -> w2.
  if (all_exl3) {
    // Transform input rows into xh_a (w1.in_scale) and xh_b (w3.in_scale).
    const size_t in_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(H >> 7);
    hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3(static_cast<unsigned>((in_blks + 7u) / 8u)), dim3(256), 0,
                       stream, d_experts, ws.moe_topk_ids, sub_in, total_slots, topk, H, /*is_down=*/0, ws.exl3_xh_a,
                       ws.exl3_xh_b);
    CheckLaunch("MoeExl3InUp");

    if (use_staggered) {
      const int n_groups = I >> 7;
      const unsigned tasks = static_cast<unsigned>(total_slots * 2 * n_groups);
      const unsigned grid_x = std::min<unsigned>(tasks, 256u);
      if (all_k15) {
        hipLaunchKernelGGL(Dsv41MoeStaggeredGemvKernel<15>, dim3(grid_x), dim3(256), 0, stream, d_experts,
                           ws.moe_topk_ids, total_slots, ws.exl3_xh_a, ws.exl3_xh_b, H, I, /*is_down=*/0,
                           ws.exl3_part_a, ws.exl3_part_b);
      } else {
        hipLaunchKernelGGL(Dsv41MoeStaggeredGemvKernel<2>, dim3(grid_x), dim3(256), 0, stream, d_experts,
                           ws.moe_topk_ids, total_slots, ws.exl3_xh_a, ws.exl3_xh_b, H, I, /*is_down=*/0,
                           ws.exl3_part_a, ws.exl3_part_b);
      }
      CheckLaunch("MoeStaggeredUp");
    } else if (use_grouped_wmma) {
      const int k_code = all_k15 ? 15 : 2;
      const dim3 g_h(static_cast<unsigned>((H + 255) / 256), slot_grid_y);
      const dim3 g_i(static_cast<unsigned>((I + 255) / 256), slot_grid_y);
      // w1 grouped WMMA
      hipLaunchKernelGGL(Dsv41GatherHalfRowsKernel, g_h, dim3(256), 0, stream, ws.exl3_xh_a, ws.moe_wmma_order,
                         total_slots, H, ws.moe_wmma_xh_pack);
      CheckLaunch("GatherHalfW1");
      LaunchMoeGroupedWmmaForK(k_code, d_experts, ws.moe_wmma_buckets, wmma_n_buckets, wmma_max_cnt,
                               ws.moe_wmma_xh_pack, H, I, 0, ws.moe_wmma_part_pack, stream);
      hipLaunchKernelGGL(Dsv41ScatterF32RowsKernel, g_i, dim3(256), 0, stream, ws.moe_wmma_part_pack, ws.moe_wmma_order,
                         total_slots, I, ws.exl3_part_a);
      CheckLaunch("ScatterPartW1");
      // w3 grouped WMMA
      hipLaunchKernelGGL(Dsv41GatherHalfRowsKernel, g_h, dim3(256), 0, stream, ws.exl3_xh_b, ws.moe_wmma_order,
                         total_slots, H, ws.moe_wmma_xh_pack);
      CheckLaunch("GatherHalfW3");
      LaunchMoeGroupedWmmaForK(k_code, d_experts, ws.moe_wmma_buckets, wmma_n_buckets, wmma_max_cnt,
                               ws.moe_wmma_xh_pack, H, I, 1, ws.moe_wmma_part_pack, stream);
      hipLaunchKernelGGL(Dsv41ScatterF32RowsKernel, g_i, dim3(256), 0, stream, ws.moe_wmma_part_pack, ws.moe_wmma_order,
                         total_slots, I, ws.exl3_part_b);
      CheckLaunch("ScatterPartW3");
    } else {
      // Exact ascending GEMV across all present K-widths (covers exact mode & heterogeneous K experts).
      std::vector<int> k_present;
      for (const auto& ex : host_experts) {
        if (ex.w1.IsExl3() && std::find(k_present.begin(), k_present.end(), ex.w1.exl3_k) == k_present.end())
          k_present.push_back(ex.w1.exl3_k);
        if (ex.w3.IsExl3() && std::find(k_present.begin(), k_present.end(), ex.w3.exl3_k) == k_present.end())
          k_present.push_back(ex.w3.exl3_k);
      }
      for (int kc : k_present) {
        LaunchMoeExactForK(kc, d_experts, ws.moe_topk_ids, total_slots, ws.exl3_xh_a, ws.exl3_xh_b, H, I, 0,
                           ws.exl3_part_a, ws.exl3_part_b, stream);
      }
    }

    const size_t out_up_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(I >> 7);
    hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(static_cast<unsigned>((out_up_blks + 7u) / 8u)), dim3(256),
                       0, stream, d_experts, ws.moe_topk_ids, ws.exl3_part_a, ws.exl3_part_b, total_slots, I, 0,
                       /*round_bf16=*/1, ws.moe_gate, ws.moe_up);
    CheckLaunch("MoeExl3OutUp");
  } else if (all_dense) {
    const dim3 g_up(static_cast<unsigned>((I + 7) / 8), slot_grid_y);
    hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, g_up, dim3(256), 0, stream, d_experts, ws.moe_topk_ids, sub_in,
                       total_slots, topk, H, I, 0, 1, ws.moe_gate);
    hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, g_up, dim3(256), 0, stream, d_experts, ws.moe_topk_ids, sub_in,
                       total_slots, topk, H, I, 1, 1, ws.moe_up);
    CheckLaunch("MoeDenseUp");
  } else {
    for (int s = 0; s < total_slots; ++s) {
      const int e = h_mixed_ids[static_cast<size_t>(s)];
      float* dst_g = ws.moe_gate + static_cast<size_t>(s) * static_cast<size_t>(I);
      float* dst_u = ws.moe_up + static_cast<size_t>(s) * static_cast<size_t>(I);
      if (e < 0 || e >= n_experts) {
        HIP_OK(hipMemsetAsync(dst_g, 0, static_cast<size_t>(I) * sizeof(float), stream));
        HIP_OK(hipMemsetAsync(dst_u, 0, static_cast<size_t>(I) * sizeof(float), stream));
        continue;
      }
      const float* xr = sub_in + static_cast<size_t>(s / topk) * static_cast<size_t>(H);
      RunDeviceLinear(host_experts[static_cast<size_t>(e)].w1, xr, 1, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                      dst_g, stream);
      RunDeviceLinear(host_experts[static_cast<size_t>(e)].w3, xr, 1, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                      dst_u, stream);
    }
  }

  // Clamped SwiGLU with route weights + BF16 rounding.
  hipLaunchKernelGGL(Dsv41SwigluClampedKernel,
                     dim3(static_cast<unsigned>((I + 255) / 256), slot_grid_y), dim3(256), 0,
                     stream, ws.moe_gate, ws.moe_up, ws.moe_topk_w, total_slots, I, g.swiglu_limit, 1, ws.moe_act);
  CheckLaunch("MoeSwiglu");

  // Routed experts down projection w2.
  if (all_exl3) {
    const size_t in_dn_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(I >> 7);
    hipLaunchKernelGGL(Dsv41MoeExl3InTransformKernel, dim3(static_cast<unsigned>((in_dn_blks + 7u) / 8u)), dim3(256), 0,
                       stream, d_experts, ws.moe_topk_ids, ws.moe_act, total_slots, topk, I, /*is_down=*/1,
                       ws.exl3_xh_a, nullptr);
    CheckLaunch("MoeExl3InDown");

    if (use_staggered) {
      const int n_groups = H >> 7;
      const unsigned tasks = static_cast<unsigned>(total_slots * n_groups);
      const unsigned grid_x = std::min<unsigned>(tasks, 256u);
      if (all_k15) {
        hipLaunchKernelGGL(Dsv41MoeStaggeredGemvKernel<15>, dim3(grid_x), dim3(256), 0, stream, d_experts,
                           ws.moe_topk_ids, total_slots, ws.exl3_xh_a, nullptr, I, H, /*is_down=*/1, ws.exl3_part_a,
                           nullptr);
      } else {
        hipLaunchKernelGGL(Dsv41MoeStaggeredGemvKernel<2>, dim3(grid_x), dim3(256), 0, stream, d_experts,
                           ws.moe_topk_ids, total_slots, ws.exl3_xh_a, nullptr, I, H, /*is_down=*/1, ws.exl3_part_a,
                           nullptr);
      }
      CheckLaunch("MoeStaggeredDown");
    } else if (use_grouped_wmma) {
      const int k_code = all_k15 ? 15 : 2;
      hipLaunchKernelGGL(Dsv41GatherHalfRowsKernel,
                         dim3(static_cast<unsigned>((I + 255) / 256), slot_grid_y), dim3(256), 0,
                         stream, ws.exl3_xh_a, ws.moe_wmma_order, total_slots, I, ws.moe_wmma_xh_pack);
      CheckLaunch("GatherHalfW2");
      LaunchMoeGroupedWmmaForK(k_code, d_experts, ws.moe_wmma_buckets, wmma_n_buckets, wmma_max_cnt,
                               ws.moe_wmma_xh_pack, I, H, 2, ws.moe_wmma_part_pack, stream);
      hipLaunchKernelGGL(Dsv41ScatterF32RowsKernel,
                         dim3(static_cast<unsigned>((H + 255) / 256), slot_grid_y), dim3(256), 0,
                         stream, ws.moe_wmma_part_pack, ws.moe_wmma_order, total_slots, H, ws.exl3_part_a);
      CheckLaunch("ScatterPartW2");
    } else {
      std::vector<int> k_present;
      for (const auto& ex : host_experts) {
        if (ex.w2.IsExl3() && std::find(k_present.begin(), k_present.end(), ex.w2.exl3_k) == k_present.end())
          k_present.push_back(ex.w2.exl3_k);
      }
      for (int kc : k_present) {
        LaunchMoeExactForK(kc, d_experts, ws.moe_topk_ids, total_slots, ws.exl3_xh_a, nullptr, I, H, 1, ws.exl3_part_a,
                           nullptr, stream);
      }
    }

    const size_t out_dn_blks = static_cast<size_t>(total_slots) * static_cast<size_t>(H >> 7);
    hipLaunchKernelGGL(Dsv41MoeExl3OutTransformKernel, dim3(static_cast<unsigned>((out_dn_blks + 7u) / 8u)), dim3(256),
                       0, stream, d_experts, ws.moe_topk_ids, ws.exl3_part_a, nullptr, total_slots, H, 1,
                       /*round_bf16=*/1, ws.moe_exp_out, nullptr);
    CheckLaunch("MoeExl3OutDown");
  } else if (all_dense) {
    const dim3 g_dn(static_cast<unsigned>((H + 7) / 8), slot_grid_y);
    hipLaunchKernelGGL(Dsv41MoeDenseLinearKernel, g_dn, dim3(256), 0, stream, d_experts, ws.moe_topk_ids, ws.moe_act,
                       total_slots, topk, I, H, 2, 1, ws.moe_exp_out);
    CheckLaunch("MoeDenseDown");
  } else {
    for (int s = 0; s < total_slots; ++s) {
      const int e = h_mixed_ids[static_cast<size_t>(s)];
      float* dst_o = ws.moe_exp_out + static_cast<size_t>(s) * static_cast<size_t>(H);
      if (e < 0 || e >= n_experts) {
        HIP_OK(hipMemsetAsync(dst_o, 0, static_cast<size_t>(H) * sizeof(float), stream));
        continue;
      }
      const float* ar = ws.moe_act + static_cast<size_t>(s) * static_cast<size_t>(I);
      RunDeviceLinear(host_experts[static_cast<size_t>(e)].w2, ar, 1, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                      dst_o, stream);
    }
  }

  // 3. Shared expert (when configured) + sum routed + shared.
  if (has_shared) {
    const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
    RunDeviceLinear(shared_expert.w1, sub_in, rows, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a, ws.shared_gate,
                    stream);
    RunDeviceLinear(shared_expert.w3, sub_in, rows, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a, ws.shared_up,
                    stream);
    hipLaunchKernelGGL(Dsv41SwigluClampedKernel,
                       dim3(static_cast<unsigned>((shared_inter + 255) / 256), row_grid_y), dim3(256),
                       0, stream, ws.shared_gate, ws.shared_up, nullptr, rows, shared_inter, g.swiglu_limit, 1,
                       ws.shared_act);
    CheckLaunch("SharedSwiglu");
    RunDeviceLinear(shared_expert.w2, ws.shared_act, rows, true, exact_mode, ws.exl3_xh_a, ws.exl3_part_a,
                    ws.shared_out, stream);
  }
  hipLaunchKernelGGL(Dsv41MoeReduceAddKernel,
                     dim3(static_cast<unsigned>((H + 255) / 256), row_grid_y), dim3(256), 0, stream,
                     ws.moe_exp_out, has_shared ? ws.shared_out : nullptr, rows, topk, H, 1, sub_out);
  CheckLaunch("MoeReduceAdd");
}

}  // namespace gpu_detail

// Full 40-layer (or tiny synthetic) GPU forward, chunked prefill, overlapped NVMe Engram prefetch,
// DSpark 3-layer speculative drafter, and zero-replay rollback orchestrator.
class DeepseekV41GpuModel {
 public:
  DeepseekV41GpuModel(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                      bool simulate_act_quant = true, size_t idx_score_budget_bytes = (size_t(32) << 20))
      : w_(weights), simulate_act_quant_(simulate_act_quant) {
    if (!w_) throw std::invalid_argument("deepseek_v41 gpu_model: null weights");
    const DeepseekV41Geometry& g = w_->cfg.geom;
    if (g.head_dim <= 0 || g.head_dim > 512 || g.hc_mult <= 0 || g.hc_mult > 4 || g.n_routed_experts <= 0 ||
        g.n_routed_experts > 512 || g.dspark_n_routed_experts > 512 || g.index_head_dim > 512) {
      throw std::invalid_argument(
          "deepseek_v41 gpu_model: geometry exceeds GPU kernel shared-memory caps (head_dim<=512, hc<=4, experts<=512)");
    }
    ws_.Init(w_->cfg, max_batch_rows, max_seq_len, idx_score_budget_bytes);
    if (!w_->cfg.engram_layer_ids.empty() && w_->engram_table.IsOpen()) {
      engram_worker_.Start(&w_->engram_table, static_cast<int>(w_->cfg.engram_layer_ids.size()),
                           w_->cfg.geom.EngramHashCols(), w_->cfg.geom.engram_head_dim);
    }
  }
  ~DeepseekV41GpuModel() { engram_worker_.Stop(); }

  DeepseekV41GpuModel(const DeepseekV41GpuModel&) = delete;
  DeepseekV41GpuModel& operator=(const DeepseekV41GpuModel&) = delete;

  const DeepseekV41Config& Config() const noexcept { return w_->cfg; }
  const Dsv41DeviceWeights& Weights() const noexcept { return *w_; }
  Dsv41DeviceWorkspace& Workspace() noexcept { return ws_; }

  Dsv41DeviceState CreateState(int ctx_len, bool include_mtp) const {
    Dsv41DeviceState st;
    st.Init(w_->cfg, ctx_len, include_mtp && w_->dspark.loaded, w_->engram_token_map);
    return st;
  }

  // Forward pass for prefill (seqlen >= 1), chunked prefill, decode (seqlen == 1), or speculative verify.
  // Returns host FP32 logits: [vocab_size] if !full_logits, else [seqlen * vocab_size].
  // If `rb != nullptr`, snapshots pre-verify sliding-window and compressor states and records per-step writes
  // so `RestoreVerifyStep(st, *rb, keep_steps, stream)` restores exact state with 0-ULP parity and zero replay!
  // If `capture_dspark_taps == true` and DSpark weights are loaded, keeps [seqlen, n_taps * H] in ws_.dspark_taps.
  std::vector<float> Forward(const std::vector<int>& input_ids, Dsv41DeviceState& st, bool full_logits, bool exact_mode,
                             hipStream_t stream, const std::vector<uint8_t>* image_mask = nullptr,
                             bool capture_dspark_taps = false, Dsv41VerifyRollback* rb = nullptr) {
    const DeepseekV41Config& cfg = w_->cfg;
    const DeepseekV41Geometry& g = cfg.geom;
    const int seqlen = static_cast<int>(input_ids.size());
    if (seqlen <= 0) throw std::invalid_argument("deepseek_v41 gpu_model: empty input_ids");
    if (seqlen > ws_.max_rows) throw std::invalid_argument("deepseek_v41 gpu_model: seqlen exceeds workspace max_rows");
    if (image_mask != nullptr && image_mask->size() < input_ids.size()) {
      throw std::invalid_argument("deepseek_v41 gpu_model: image_mask shorter than input_ids");
    }
    const int start_pos = st.pos;
    const int end_pos = start_pos + seqlen;
    if (end_pos > st.max_seq_len || end_pos > ws_.max_seq_len) {
      throw std::out_of_range("deepseek_v41 gpu_model: sequence exceeds max_seq_len");
    }
    if (rb != nullptr && seqlen > rb->max_steps) {
      throw std::invalid_argument("deepseek_v41 gpu_model: seqlen exceeds rollback buffer capacity");
    }

    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int IHD = g.index_head_dim;
    const int INH = g.index_n_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 0. Capture pre-verify rollback snapshots before mutating any state.
    if (rb != nullptr) {
      rb->saved_pos = start_pos;
      rb->steps = seqlen;
      rb->max_restorable_steps = seqlen;
      rb->saved_engram_cache = st.engram_hash.Cache();
      const size_t win_b = static_cast<size_t>(W) * static_cast<size_t>(HD) * sizeof(float);
      for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
        HIP_OK(hipMemcpyAsync(rb->init_window_kv[static_cast<size_t>(layer_idx)],
                              st.window_kv[static_cast<size_t>(layer_idx)], win_b, hipMemcpyDeviceToDevice, stream));
      }
      for (int s = 0; s < st.n_kv_sources; ++s) {
        const int r = st.kv_src_ratios[static_cast<size_t>(s)];
        if (r > 1) {
          const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(HD) * sizeof(float);
          HIP_OK(hipMemcpyAsync(rb->init_comp_kv[static_cast<size_t>(s)], st.comp_kv_state[static_cast<size_t>(s)],
                                st_b, hipMemcpyDeviceToDevice, stream));
          HIP_OK(hipMemcpyAsync(rb->init_comp_sc[static_cast<size_t>(s)], st.comp_score_state[static_cast<size_t>(s)],
                                st_b, hipMemcpyDeviceToDevice, stream));
        }
      }
    }

    // 1. Compute Engram hashes on host and kick off overlapped background NVMe pread BEFORE L0 launches!
    std::vector<uint8_t> engram_mask;
    const std::vector<uint8_t>* engram_mask_ptr = nullptr;
    if (image_mask != nullptr) {
      engram_mask.resize(static_cast<size_t>(seqlen));
      for (int t = 0; t < seqlen; ++t) engram_mask[static_cast<size_t>(t)] = (*image_mask)[static_cast<size_t>(t)] ? 0 : 1;
      engram_mask_ptr = &engram_mask;
      HIP_OK(hipMemcpyWithStream(ws_.d_image_mask, image_mask->data(), static_cast<size_t>(seqlen),
                                 hipMemcpyHostToDevice, stream));
      HIP_OK(hipMemcpyWithStream(ws_.d_engram_mask, engram_mask.data(), static_cast<size_t>(seqlen),
                                 hipMemcpyHostToDevice, stream));
    }
    const uint8_t* d_img_ptr = (image_mask != nullptr) ? ws_.d_image_mask : nullptr;
    const uint8_t* d_eng_ptr = (image_mask != nullptr) ? ws_.d_engram_mask : nullptr;

    std::vector<int64_t> engram_hashes;
    const bool has_engram_tbl = !cfg.engram_layer_ids.empty() && engram_worker_.Active();
    if (!cfg.engram_layer_ids.empty()) {
      engram_hashes = st.engram_hash.ComputeHashes(input_ids, start_pos, engram_mask_ptr);
      if (rb != nullptr) rb->post_engram_cache = st.engram_hash.Cache();
      if (has_engram_tbl) engram_worker_.EnqueuePass(engram_hashes, seqlen);
    }

    struct PrefetchDrainGuard {
      EngramPrefetchWorker* w;
      ~PrefetchDrainGuard() {
        if (w) w->DrainAll();
      }
    } drain_guard{has_engram_tbl ? &engram_worker_ : nullptr};

    // 2. Upload token IDs & positions and run Embed + 4-stream HC expand.
    std::vector<int> h_positions(static_cast<size_t>(seqlen));
    for (int t = 0; t < seqlen; ++t) {
      if (input_ids[static_cast<size_t>(t)] < 0 || input_ids[static_cast<size_t>(t)] >= g.vocab_size) {
        throw std::out_of_range("deepseek_v41 gpu_model: token id out of vocab range");
      }
      h_positions[static_cast<size_t>(t)] = start_pos + t;
    }
    HIP_OK(hipMemcpyWithStream(ws_.d_token_ids, input_ids.data(), static_cast<size_t>(seqlen) * sizeof(int),
                               hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyWithStream(ws_.d_positions, h_positions.data(), static_cast<size_t>(seqlen) * sizeof(int),
                               hipMemcpyHostToDevice, stream));

    float* h_cur = ws_.h_a;
    float* h_nxt = ws_.h_b;
    float* pm_cur = ws_.pre_mix;
    float* pm_nxt = ws_.ffn_pre;
    hipLaunchKernelGGL(Dsv41EmbedExpandKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                       w_->embed_bf16, ws_.d_token_ids, seqlen, HC, H, h_cur, pm_cur);
    gpu_detail::CheckLaunch("EmbedExpand");

    // Shared cross-layer attention/indexer state across layers (compact selected block IDs, not dense 1M byte masks!).
    int shared_kv_src_slot = -1;
    std::vector<std::vector<int>> shared_topk_idxs(static_cast<size_t>(seqlen));
    std::vector<std::vector<int>> shared_cand_blocks(static_cast<size_t>(seqlen));
    const int n_dspark_taps = static_cast<int>(cfg.dspark_target_layer_ids.size());

    // 3. Execute all num_hidden_layers (40 on V4.1-Flash, 6 on Tiny).
    for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
      const Dsv41DeviceLayerWeights& dl = w_->layers[static_cast<size_t>(layer_idx)];

      // 3a. Overlapped NVMe Engram injection (wait for background pread of L1/L14 right before injection!).
      if (dl.has_engram && has_engram_tbl) {
        const float* host_emb = engram_worker_.WaitSlot(dl.engram.slot_idx);
        const size_t emb_bytes = static_cast<size_t>(seqlen) * static_cast<size_t>(g.EngramConcatDim()) * sizeof(float);
        HIP_OK(hipMemcpyWithStream(ws_.engram_emb, host_emb, emb_bytes, hipMemcpyHostToDevice, stream));
        gpu_detail::RunDeviceLinear(dl.engram.wkv, ws_.engram_emb, seqlen, /*round_bf16=*/true, exact_mode,
                                    ws_.exl3_xh_a, ws_.exl3_part_a, ws_.engram_kv, stream);
        hipLaunchKernelGGL(Dsv41EngramGatePackedKernel, dim3(static_cast<unsigned>(seqlen * HC)), dim3(256), 0, stream,
                           h_cur, ws_.engram_kv, dl.engram.q_weight, dl.engram.k_weight, d_eng_ptr, seqlen, HC, H,
                           g.rms_norm_eps, /*round_bf16=*/1);
        gpu_detail::CheckLaunch("EngramGatePacked");
      }

      // 3a-bis. Capture stream-mean taps for DSpark before target layers (e.g. L37, L38, L39).
      if (capture_dspark_taps && n_dspark_taps > 0) {
        for (int ti = 0; ti < n_dspark_taps; ++ti) {
          if (cfg.dspark_target_layer_ids[static_cast<size_t>(ti)] == layer_idx) {
            hipLaunchKernelGGL(Dsv41CaptureStreamMeanKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                               h_cur, seqlen, HC, H, n_dspark_taps, ti, ws_.dspark_taps);
            gpu_detail::CheckLaunch("CaptureStreamMean");
          }
        }
      }

      // 3b. Attention sub-block: HC mixes/Sinkhorn -> HC pre -> RMSNorm -> Shared-KV Attention -> HC post.
      hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, h_cur,
                         dl.hc_attn_fn, dl.hc_attn_scale, dl.hc_attn_base, seqlen, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                         g.rms_norm_eps, ws_.attn_pre, ws_.attn_post, ws_.attn_comb);
      gpu_detail::CheckLaunch("HcMixesAttn");
      hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, h_cur, pm_cur,
                         seqlen, HC, H, 1, ws_.sub_in);
      gpu_detail::CheckLaunch("HcPreAttn");
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, ws_.sub_in,
                         dl.attn_norm, seqlen, H, g.rms_norm_eps, 1, ws_.sub_in);
      gpu_detail::CheckLaunch("RmsNormAttn");

      RunAttentionLayerGpu(dl, start_pos, seqlen, exact_mode, st, shared_kv_src_slot, shared_topk_idxs,
                           shared_cand_blocks, rb, stream);

      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(seqlen * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, seqlen, HC, H, 1, h_nxt);
      gpu_detail::CheckLaunch("HcPostAttn");
      std::swap(h_cur, h_nxt);

      // 3c. MoE FFN sub-block: HC mixes/Sinkhorn -> HC pre -> RMSNorm -> MoE -> HC post.
      hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, h_cur,
                         dl.hc_ffn_fn, dl.hc_ffn_scale, dl.hc_ffn_base, seqlen, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                         g.rms_norm_eps, pm_nxt, ws_.ffn_post, ws_.ffn_comb);
      gpu_detail::CheckLaunch("HcMixesFfn");
      hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, h_cur,
                         ws_.attn_pre, seqlen, HC, H, 1, ws_.sub_in);
      gpu_detail::CheckLaunch("HcPreFfn");
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, ws_.sub_in,
                         dl.ffn_norm, seqlen, H, g.rms_norm_eps, 1, ws_.sub_in);
      gpu_detail::CheckLaunch("RmsNormFfn");

      gpu_detail::RunDeviceMoeSublayer(dl.gate_proj, dl.gate_bias, dl.gate_bias_vl, dl.d_experts, dl.experts,
                                       dl.all_experts_exl3, dl.all_experts_dense, dl.all_experts_k15, dl.all_experts_k2,
                                       dl.shared_expert, g.n_routed_experts, g.num_experts_per_tok,
                                       g.n_shared_experts > 0, g, gpu_detail::ScoringModeFromConfig(cfg.scoring_func),
                                       ws_.sub_in, d_img_ptr, seqlen, exact_mode, ws_, ws_.sub_out, stream);

      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(seqlen * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.ffn_post, ws_.ffn_comb, seqlen, HC, H, 1, h_nxt);
      gpu_detail::CheckLaunch("HcPostFfn");
      std::swap(h_cur, h_nxt);
      std::swap(pm_cur, pm_nxt);
    }

    st.pos = end_pos;

    // 4. Final collapse with last layer's ffn_pre -> RMSNorm -> shared LM head (FP32 logits, chunked by lm_head_max_rows).
    const int out_rows = full_logits ? seqlen : 1;
    const int t0 = full_logits ? 0 : (seqlen - 1);
    const float* h_out = h_cur + static_cast<size_t>(t0) * static_cast<size_t>(HC * H);
    const float* pm_out = pm_cur + static_cast<size_t>(t0) * static_cast<size_t>(HC);
    hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(out_rows)), dim3(256), 0, stream, h_out, pm_out,
                       out_rows, HC, H, 1, ws_.collapsed);
    gpu_detail::CheckLaunch("HcPreFinal");
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(out_rows)), dim3(256), 0, stream, ws_.collapsed,
                       w_->norm_weight, out_rows, H, g.rms_norm_eps, 1, ws_.normed);
    gpu_detail::CheckLaunch("RmsNormFinal");

    std::vector<float> host_logits(static_cast<size_t>(out_rows) * static_cast<size_t>(g.vocab_size), 0.0f);
    const int lm_chunk = std::max(1, ws_.lm_head_max_rows);
    for (int r0 = 0; r0 < out_rows; r0 += lm_chunk) {
      const int rc = std::min(lm_chunk, out_rows - r0);
      gpu_detail::RunDeviceLinear(w_->head, ws_.normed + static_cast<size_t>(r0) * static_cast<size_t>(H), rc,
                                  /*round_bf16=*/false, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a, ws_.logits, stream);
      const size_t n_elems = static_cast<size_t>(rc) * static_cast<size_t>(g.vocab_size);
      HIP_OK(hipMemcpyWithStream(host_logits.data() + static_cast<size_t>(r0) * static_cast<size_t>(g.vocab_size),
                                 ws_.logits, n_elems * sizeof(float), hipMemcpyDeviceToHost, stream));
    }
    return host_logits;
  }

  // Zero-replay lossless rollback to exact post-(keep_steps) trunk state (`0 <= keep_steps <= rb.max_restorable_steps`).
  void RestoreVerifyStep(Dsv41DeviceState& st, const Dsv41VerifyRollback& rb, int keep_steps, hipStream_t stream) const {
    if (rb.steps <= 0) {
      throw std::invalid_argument("deepseek_v41 gpu_model: RestoreVerifyStep called with unpopulated rollback");
    }
    if (keep_steps < 0 || keep_steps > rb.max_restorable_steps) {
      throw std::out_of_range("deepseek_v41 gpu_model: RestoreVerifyStep keep_steps out of range");
    }
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int W = g.sliding_window;
    const int HD = g.head_dim;
    const int IHD = g.index_head_dim;
    st.pos = rb.saved_pos + keep_steps;

    const size_t win_b = static_cast<size_t>(W) * static_cast<size_t>(HD) * sizeof(float);
    for (int layer_idx = 0; layer_idx < g.num_hidden_layers; ++layer_idx) {
      float* ring = st.window_kv[static_cast<size_t>(layer_idx)];
      HIP_OK(hipMemcpyAsync(ring, rb.init_window_kv[static_cast<size_t>(layer_idx)], win_b, hipMemcpyDeviceToDevice,
                            stream));
      if (keep_steps > 0) {
        const unsigned n_wr = static_cast<unsigned>(std::min(keep_steps, W));
        hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(n_wr), dim3(256), 0, stream,
                           rb.step_win_write[static_cast<size_t>(layer_idx)], rb.saved_pos, keep_steps, W, HD, ring);
        gpu_detail::CheckLaunch("RestoreWindowWrite");
      }
    }

    for (int s = 0; s < st.n_kv_sources; ++s) {
      const int r = st.kv_src_ratios[static_cast<size_t>(s)];
      if (r > 1) {
        const size_t st_b = static_cast<size_t>(r) * static_cast<size_t>(HD) * sizeof(float);
        const float* src_kv = (keep_steps == 0)
                                  ? rb.init_comp_kv[static_cast<size_t>(s)]
                                  : (rb.step_comp_kv[static_cast<size_t>(s)] +
                                     static_cast<size_t>(keep_steps - 1) * static_cast<size_t>(r * HD));
        const float* src_sc = (keep_steps == 0)
                                  ? rb.init_comp_sc[static_cast<size_t>(s)]
                                  : (rb.step_comp_sc[static_cast<size_t>(s)] +
                                     static_cast<size_t>(keep_steps - 1) * static_cast<size_t>(r * HD));
        HIP_OK(hipMemcpyAsync(st.comp_kv_state[static_cast<size_t>(s)], src_kv, st_b, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(st.comp_score_state[static_cast<size_t>(s)], src_sc, st_b, hipMemcpyDeviceToDevice,
                              stream));
      }
      const int keep_comp = st.pos / std::max(1, r);
      const int end_comp = (rb.saved_pos + rb.steps) / std::max(1, r);
      if (end_comp > keep_comp) {
        const size_t n_clear = static_cast<size_t>(end_comp - keep_comp);
        HIP_OK(hipMemsetAsync(
            st.compress_kv[static_cast<size_t>(s)] + static_cast<size_t>(keep_comp) * static_cast<size_t>(HD), 0,
            n_clear * static_cast<size_t>(HD) * sizeof(uint16_t), stream));
        HIP_OK(hipMemsetAsync(
            st.index_k[static_cast<size_t>(s)] + static_cast<size_t>(keep_comp) * static_cast<size_t>(IHD), 0,
            n_clear * static_cast<size_t>(IHD) * sizeof(uint16_t), stream));
      }
    }

    if (keep_steps == 0) {
      st.engram_hash.RestoreCache(rb.saved_engram_cache);
    } else {
      st.engram_hash.RestoreCache(rb.post_engram_cache);
      st.engram_hash.Truncate(static_cast<size_t>(st.pos));
    }
    rb.max_restorable_steps = keep_steps;
    HIP_OK(hipStreamSynchronize(stream));
  }

  // Updates DSpark MTP sliding-window rings from the first `n_rows` captured taps in ws_.dspark_taps.
  void UpdateDsparkKvFromTaps(Dsv41DeviceState& st, int n_rows, bool exact_mode, hipStream_t stream) {
    if (!w_->dspark.loaded || n_rows <= 0) return;
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int H = g.hidden_size;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int W = g.sliding_window;
    if (n_rows > ws_.max_rows) {
      throw std::invalid_argument("deepseek_v41 gpu_model: DSpark UpdateKv n_rows exceeds workspace max_rows");
    }
    if (st.mtp_pos + n_rows > st.max_seq_len || st.mtp_pos + n_rows > ws_.max_seq_len) {
      throw std::out_of_range("deepseek_v41 gpu_model: DSpark UpdateKv exceeds max_seq_len");
    }

    std::vector<int> h_pos(static_cast<size_t>(n_rows));
    for (int t = 0; t < n_rows; ++t) h_pos[static_cast<size_t>(t)] = st.mtp_pos + t;
    HIP_OK(hipMemcpyWithStream(ws_.d_positions, h_pos.data(), static_cast<size_t>(n_rows) * sizeof(int),
                               hipMemcpyHostToDevice, stream));

    gpu_detail::RunDeviceLinear(w_->dspark.main_proj, ws_.dspark_taps, n_rows, true, exact_mode, ws_.exl3_xh_a,
                                ws_.exl3_part_a, ws_.dspark_main_x, stream);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(n_rows)), dim3(256), 0, stream, ws_.dspark_main_x,
                       w_->dspark.main_norm, n_rows, H, g.rms_norm_eps, 1, ws_.dspark_main_x);
    gpu_detail::CheckLaunch("DsparkMainNorm");

    for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
      const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];
      gpu_detail::RunDeviceLinear(ml.wkv, ws_.dspark_main_x, n_rows, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a,
                                  ws_.cur_win_kv, stream);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(n_rows)), dim3(256), 0, stream, ws_.cur_win_kv,
                         ml.kv_norm, n_rows, HD, g.rms_norm_eps, 1, ws_.cur_win_kv);
      gpu_detail::CheckLaunch("DsparkKvNorm");
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(n_rows)), dim3(128), 0, stream,
                         ws_.cur_win_kv, ws_.rope_slide_freqs, ws_.d_positions, n_rows, 1, HD, RD, 0, 1);
      gpu_detail::CheckLaunch("DsparkKvRope");
      if (simulate_act_quant_) {
        const int n_blks = n_rows * (HD / 32);
        hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                           stream, ws_.cur_win_kv, n_blks);
        gpu_detail::CheckLaunch("DsparkKvFp8");
      }
      const unsigned n_wr = static_cast<unsigned>(std::min(n_rows, W));
      hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(n_wr), dim3(256), 0, stream,
                         ws_.cur_win_kv, st.mtp_pos, n_rows, W, HD, st.mtp_window_kv[m]);
      gpu_detail::CheckLaunch("DsparkRingWrite");
    }
    HIP_OK(hipStreamSynchronize(stream));
    st.mtp_pos += n_rows;
  }

  // Runs DSpark 3-layer block-parallel non-causal draft forward + sequential Markov bigram head + confidence head.
  DsparkProposal ProposeDsparkBlock(int seed_token, const Dsv41DeviceState& st, int max_drafts, float conf_threshold,
                                    bool exact_mode, hipStream_t stream) {
    DsparkProposal prop;
    if (!w_->dspark.loaded) return prop;
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int B_blk = std::max(1, g.dspark_block_size);
    const int k_cap = (max_drafts > 0) ? std::min(max_drafts, B_blk) : B_blk;
    const int p0 = st.mtp_pos;
    if (seed_token < 0 || seed_token >= g.vocab_size) {
      throw std::out_of_range("deepseek_v41 gpu_model: DSpark seed_token out of vocab range");
    }
    if (B_blk > 1 && (g.dspark_noise_token_id < 0 || g.dspark_noise_token_id >= g.vocab_size)) {
      throw std::out_of_range("deepseek_v41 gpu_model: dspark_noise_token_id out of vocab range");
    }
    if (p0 + B_blk > st.max_seq_len || p0 + B_blk > ws_.max_seq_len || B_blk > ws_.max_rows) return prop;

    const int H = g.hidden_size;
    const int HC = g.hc_mult;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int grp_in = g.OGroupInDim();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<int> blk_ids(static_cast<size_t>(B_blk), g.dspark_noise_token_id);
    blk_ids[0] = seed_token;
    std::vector<int> blk_pos(static_cast<size_t>(B_blk));
    for (int t = 0; t < B_blk; ++t) blk_pos[static_cast<size_t>(t)] = p0 + t;

    HIP_OK(hipMemcpyWithStream(ws_.d_token_ids, blk_ids.data(), static_cast<size_t>(B_blk) * sizeof(int),
                               hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyWithStream(ws_.d_positions, blk_pos.data(), static_cast<size_t>(B_blk) * sizeof(int),
                               hipMemcpyHostToDevice, stream));

    float* h_cur = ws_.h_a;
    float* h_nxt = ws_.h_b;
    float* pm_cur = ws_.pre_mix;
    float* pm_nxt = ws_.ffn_pre;
    hipLaunchKernelGGL(Dsv41EmbedExpandKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, w_->embed_bf16,
                       ws_.d_token_ids, B_blk, HC, H, h_cur, pm_cur);
    gpu_detail::CheckLaunch("DsparkEmbedExpand");

    const int hist = std::min(W, p0);
    const int bank_len = hist + B_blk;
    std::vector<int> h_all_idxs(static_cast<size_t>(B_blk) * static_cast<size_t>(bank_len));
    for (int t = 0; t < B_blk; ++t) {
      for (int i = 0; i < bank_len; ++i) h_all_idxs[static_cast<size_t>(t) * static_cast<size_t>(bank_len) + i] = i;
    }
    HIP_OK(hipMemcpyWithStream(ws_.attn_idxs, h_all_idxs.data(), h_all_idxs.size() * sizeof(int), hipMemcpyHostToDevice,
                               stream));

    for (size_t m = 0; m < w_->dspark.layers.size(); ++m) {
      const Dsv41DeviceDsparkLayer& ml = w_->dspark.layers[m];

      // Attention sub-block (non-causal over [last hist main-kv ++ whole block]).
      hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, h_cur,
                         ml.hc_attn_fn, ml.hc_attn_scale, ml.hc_attn_base, B_blk, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                         g.rms_norm_eps, ws_.attn_pre, ws_.attn_post, ws_.attn_comb);
      hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, h_cur, pm_cur,
                         B_blk, HC, H, 1, ws_.sub_in);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, ws_.sub_in,
                         ml.attn_norm, B_blk, H, g.rms_norm_eps, 1, ws_.sub_in);
      gpu_detail::CheckLaunch("DsparkAttnPrep");

      gpu_detail::RunDeviceLinear(ml.wq_a, ws_.sub_in, B_blk, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a, ws_.qr,
                                  stream);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, ws_.qr,
                         ml.q_norm, B_blk, QL, g.rms_norm_eps, 1, ws_.qr);
      gpu_detail::RunDeviceLinear(ml.wq_b, ws_.qr, B_blk, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a, ws_.q,
                                  stream);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(128), 0, stream, ws_.q,
                         ws_.rope_slide_freqs, ws_.d_positions, B_blk, NH, HD, RD, 0, 1);

      if (hist > 0) {
        hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(static_cast<unsigned>(hist)), dim3(256), 0, stream,
                           st.mtp_window_kv[m], p0, hist, W, HD, ws_.kv_bank);
      }
      float* kv_blk = ws_.kv_bank + static_cast<size_t>(hist * HD);
      gpu_detail::RunDeviceLinear(ml.wkv, ws_.sub_in, B_blk, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a, kv_blk,
                                  stream);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, kv_blk,
                         ml.kv_norm, B_blk, HD, g.rms_norm_eps, 1, kv_blk);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(B_blk)), dim3(128), 0, stream, kv_blk,
                         ws_.rope_slide_freqs, ws_.d_positions, B_blk, 1, HD, RD, 0, 1);
      if (simulate_act_quant_) {
        const int n_blks = B_blk * (HD / 32);
        hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                           stream, kv_blk, n_blks);
      }

      hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(256), 0, stream,
                         ws_.q, ws_.kv_bank, bank_len, nullptr, ml.attn_sink, ws_.attn_idxs, B_blk, NH, HD, bank_len,
                         attn_scale, 1, ws_.attn_o);
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(B_blk * NH)), dim3(128), 0, stream,
                         ws_.attn_o, ws_.rope_slide_freqs, ws_.d_positions, B_blk, NH, HD, RD, 1, 1);
      if (simulate_act_quant_) {
        const int n_blks = B_blk * (NH * HD / 32);
        hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                           stream, ws_.attn_o, n_blks);
      }
      for (int t = 0; t < B_blk; ++t) {
        const float* o_row = ws_.attn_o + static_cast<size_t>(t * NH * HD);
        float* mid_row = ws_.o_mid + static_cast<size_t>(t * g.OTotalRank());
        for (int grp = 0; grp < g.o_groups; ++grp) {
          gpu_detail::RunDeviceLinear(ml.wo_a_groups[static_cast<size_t>(grp)],
                                      o_row + static_cast<size_t>(grp * grp_in), 1, true, exact_mode, ws_.exl3_xh_a,
                                      ws_.exl3_part_a, mid_row + static_cast<size_t>(grp * g.o_lora_rank), stream);
        }
      }
      gpu_detail::RunDeviceLinear(ml.wo_b, ws_.o_mid, B_blk, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a,
                                  ws_.sub_out, stream);

      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(B_blk * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.attn_post, ws_.attn_comb, B_blk, HC, H, 1, h_nxt);
      std::swap(h_cur, h_nxt);

      // FFN sub-block.
      hipLaunchKernelGGL(Dsv41HcMixesSinkhornKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, h_cur,
                         ml.hc_ffn_fn, ml.hc_ffn_scale, ml.hc_ffn_base, B_blk, HC, H, g.hc_sinkhorn_iters, g.hc_eps,
                         g.rms_norm_eps, pm_nxt, ws_.ffn_post, ws_.ffn_comb);
      hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, h_cur,
                         ws_.attn_pre, B_blk, HC, H, 1, ws_.sub_in);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, ws_.sub_in,
                         ml.ffn_norm, B_blk, H, g.rms_norm_eps, 1, ws_.sub_in);
      gpu_detail::RunDeviceMoeSublayer(ml.gate_proj, ml.gate_bias, nullptr, ml.d_experts, ml.experts,
                                       ml.all_experts_exl3, ml.all_experts_dense, ml.all_experts_k15, ml.all_experts_k2,
                                       ml.shared_expert, w_->dspark.n_routed_experts, w_->dspark.topk,
                                       g.n_shared_experts > 0, g, gpu_detail::ScoringModeFromConfig(w_->cfg.scoring_func),
                                       ws_.sub_in, nullptr, B_blk, exact_mode, ws_, ws_.sub_out, stream);
      hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(static_cast<unsigned>(B_blk * HC)), dim3(256), 0, stream,
                         ws_.sub_out, h_cur, ws_.ffn_post, ws_.ffn_comb, B_blk, HC, H, 1, h_nxt);
      gpu_detail::CheckLaunch("DsparkHcPostFfn");
      std::swap(h_cur, h_nxt);
      std::swap(pm_cur, pm_nxt);
    }

    // Final collapse (ws_.collapsed holds pre_norm for confidence_head!) -> final_norm -> shared trunk head.
    hipLaunchKernelGGL(Dsv41HcPreMixKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, h_cur, pm_cur,
                       B_blk, HC, H, 1, ws_.collapsed);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(B_blk)), dim3(256), 0, stream, ws_.collapsed,
                       w_->dspark.final_norm, B_blk, H, g.rms_norm_eps, 1, ws_.normed);
    gpu_detail::CheckLaunch("DsparkFinalNorm");
    gpu_detail::RunDeviceLinear(w_->head, ws_.normed, B_blk, /*round_bf16=*/false, exact_mode, ws_.exl3_xh_a,
                                ws_.exl3_part_a, ws_.logits, stream);

    // Zero-sync on-device sequential Markov bigram bias + argmax + confidence head!
    HIP_OK(hipMemcpyWithStream(ws_.dspark_draft_ids, &seed_token, sizeof(int), hipMemcpyHostToDevice, stream));
    const int m_rank = g.dspark_markov_rank;
    for (int t = 0; t < B_blk; ++t) {
      float* row_logits = ws_.logits + static_cast<size_t>(t) * static_cast<size_t>(g.vocab_size);
      const float* bias_ptr = nullptr;
      if (m_rank > 0 && w_->dspark.markov_w1_f32 != nullptr) {
        hipLaunchKernelGGL(Dsv41GatherRowF32Kernel, dim3(1), dim3(256), 0, stream, w_->dspark.markov_w1_f32,
                           ws_.dspark_draft_ids + t, m_rank, ws_.sub_in);
        gpu_detail::CheckLaunch("DsparkMarkovGather");
        gpu_detail::RunDeviceLinear(w_->dspark.markov_w2, ws_.sub_in, 1, false, exact_mode, ws_.exl3_xh_a,
                                    ws_.exl3_part_a, ws_.dspark_markov_bias, stream);
        bias_ptr = ws_.dspark_markov_bias;
      }
      hipLaunchKernelGGL(Dsv41AddBiasArgmaxKernel, dim3(1), dim3(256), 0, stream, row_logits, bias_ptr, g.vocab_size,
                         ws_.dspark_draft_ids + t + 1);
      gpu_detail::CheckLaunch("DsparkArgmax");
      if (w_->dspark.has_confidence) {
        hipLaunchKernelGGL(Dsv41ConcatMarkovConfKernel, dim3(1), dim3(256), 0, stream,
                           ws_.collapsed + static_cast<size_t>(t) * static_cast<size_t>(H), w_->dspark.markov_w1_f32,
                           ws_.dspark_draft_ids + t, H, m_rank,
                           ws_.dspark_conf_in + static_cast<size_t>(t) * static_cast<size_t>(H + m_rank));
        gpu_detail::CheckLaunch("DsparkConfConcat");
      }
    }
    if (w_->dspark.has_confidence) {
      gpu_detail::RunDeviceLinear(w_->dspark.confidence_proj, ws_.dspark_conf_in, B_blk, false, exact_mode,
                                  ws_.exl3_xh_a, ws_.exl3_part_a, ws_.dspark_conf_out, stream);
      hipLaunchKernelGGL(Dsv41SigmoidInplaceKernel, dim3(static_cast<unsigned>((B_blk + 63) / 64)), dim3(64), 0, stream,
                         ws_.dspark_conf_out, B_blk);
      gpu_detail::CheckLaunch("DsparkConfSigmoid");
    }

    std::vector<int> h_ids(static_cast<size_t>(B_blk + 1), 0);
    std::vector<float> h_conf(static_cast<size_t>(B_blk), 1.0f);
    HIP_OK(hipMemcpyWithStream(h_ids.data(), ws_.dspark_draft_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost,
                               stream));
    if (w_->dspark.has_confidence) {
      HIP_OK(hipMemcpyWithStream(h_conf.data(), ws_.dspark_conf_out, h_conf.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
    }

    prop.draft_tokens.assign(h_ids.begin() + 1, h_ids.begin() + 1 + k_cap);
    prop.confidences.assign(h_conf.begin(), h_conf.begin() + k_cap);
    int keep_len = 0;
    for (int t = 0; t < k_cap; ++t) {
      if (prop.confidences[static_cast<size_t>(t)] >= conf_threshold) ++keep_len;
      else break;
    }
    prop.confidence_keep_len = exact_mode ? k_cap : keep_len;
    return prop;
  }

 private:
  void RunAttentionLayerGpu(const Dsv41DeviceLayerWeights& dl, int start_pos, int seqlen, bool exact_mode,
                            Dsv41DeviceState& st, int& shared_kv_src_slot,
                            std::vector<std::vector<int>>& shared_topk_idxs,
                            std::vector<std::vector<int>>& shared_cand_blocks, Dsv41VerifyRollback* rb,
                            hipStream_t stream) {
    const DeepseekV41Config& cfg = w_->cfg;
    const DeepseekV41Geometry& g = cfg.geom;
    const int H = g.hidden_size;
    const int NH = g.num_attention_heads;
    const int HD = g.head_dim;
    const int RD = g.qk_rope_head_dim;
    const int QL = g.q_lora_rank;
    const int W = g.sliding_window;
    const int ratio = dl.compress_ratio;
    const int end_pos = start_pos + seqlen;
    const double* rope_freqs = (ratio > 0) ? ws_.rope_comp_freqs : ws_.rope_slide_freqs;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 1. Q projection + RoPE and window KV projection + RoPE + FP8 act quant.
    gpu_detail::RunDeviceLinear(dl.wq_a, ws_.sub_in, seqlen, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a, ws_.qr,
                                stream);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, ws_.qr,
                       dl.q_norm, seqlen, QL, g.rms_norm_eps, 1, ws_.qr);
    gpu_detail::RunDeviceLinear(dl.wq_b, ws_.qr, seqlen, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a, ws_.q,
                                stream);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(seqlen * NH)), dim3(128), 0, stream, ws_.q,
                       rope_freqs, ws_.d_positions, seqlen, NH, HD, RD, 0, 1);

    gpu_detail::RunDeviceLinear(dl.wkv, ws_.sub_in, seqlen, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a,
                                ws_.cur_win_kv, stream);
    hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream, ws_.cur_win_kv,
                       dl.kv_norm, seqlen, HD, g.rms_norm_eps, 1, ws_.cur_win_kv);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(seqlen)), dim3(128), 0, stream,
                       ws_.cur_win_kv, rope_freqs, ws_.d_positions, seqlen, 1, HD, RD, 0, 1);
    if (simulate_act_quant_) {
      const int n_blks = seqlen * (HD / 32);
      hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                         stream, ws_.cur_win_kv, n_blks);
    }
    if (rb != nullptr) {
      HIP_OK(hipMemcpyAsync(rb->step_win_write[static_cast<size_t>(dl.layer_id)], ws_.cur_win_kv,
                            static_cast<size_t>(seqlen) * static_cast<size_t>(HD) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
    }

    // Build causal window bank pointer & update ring buffer (preserving prefix slots on chunked prefill).
    const float* win_bank_ptr = nullptr;
    int win_bank_len = 0;
    std::vector<std::vector<int>> win_idxs(static_cast<size_t>(seqlen));
    float* ring = st.window_kv[static_cast<size_t>(dl.layer_id)];

    if (start_pos == 0) {
      const unsigned n_wr = static_cast<unsigned>(std::min(seqlen, W));
      hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(n_wr), dim3(256), 0, stream,
                         ws_.cur_win_kv, 0, seqlen, W, HD, ring);
      win_bank_ptr = ws_.cur_win_kv;
      win_bank_len = seqlen;
      const int win_k = std::min(seqlen, W);
      for (int t = 0; t < seqlen; ++t) {
        win_idxs[static_cast<size_t>(t)].resize(static_cast<size_t>(win_k), -1);
        const int base = std::max(0, t - W + 1);
        for (int j = 0; j < win_k; ++j) {
          const int p = base + j;
          win_idxs[static_cast<size_t>(t)][static_cast<size_t>(j)] = (p <= t) ? p : -1;
        }
      }
    } else if (seqlen == 1) {
      hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(1), dim3(256), 0, stream, ws_.cur_win_kv, start_pos, 1, W, HD,
                         ring);
      win_bank_ptr = ring;
      win_bank_len = W;
      win_idxs[0].resize(static_cast<size_t>(W), -1);
      const int oldest = (start_pos % W) + 1;
      int out_i = 0;
      for (int p = oldest; p < W; ++p) win_idxs[0][static_cast<size_t>(out_i++)] = (p <= start_pos) ? p : -1;
      for (int p = 0; p < oldest; ++p) win_idxs[0][static_cast<size_t>(out_i++)] = (p <= start_pos) ? p : -1;
    } else {
      const int prev_len = std::min(start_pos, W);
      win_bank_len = prev_len + seqlen;
      if (prev_len > 0) {
        hipLaunchKernelGGL(Dsv41WindowRingCopyKernel, dim3(static_cast<unsigned>(prev_len)), dim3(256), 0, stream, ring,
                           start_pos, prev_len, W, HD, ws_.kv_bank);
      }
      HIP_OK(hipMemcpyAsync(ws_.kv_bank + static_cast<size_t>(prev_len) * static_cast<size_t>(HD), ws_.cur_win_kv,
                            static_cast<size_t>(seqlen) * static_cast<size_t>(HD) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream));
      const unsigned n_wr = static_cast<unsigned>(std::min(seqlen, W));
      hipLaunchKernelGGL(Dsv41WindowRingWriteKernel, dim3(n_wr), dim3(256), 0, stream,
                         ws_.cur_win_kv, start_pos, seqlen, W, HD, ring);
      win_bank_ptr = ws_.kv_bank;
      const int win_k = std::min(end_pos, W);
      for (int t = 0; t < seqlen; ++t) {
        win_idxs[static_cast<size_t>(t)].resize(static_cast<size_t>(win_k), -1);
        const int cur_bank_pos = prev_len + t;
        const int base = std::max(0, cur_bank_pos - W + 1);
        for (int j = 0; j < win_k; ++j) {
          const int bp = base + j;
          win_idxs[static_cast<size_t>(t)][static_cast<size_t>(j)] = (bp <= cur_bank_pos) ? bp : -1;
        }
      }
    }

    // 2. Compressed KV + Two-Level Sparse Indexer (when ratio > 0).
    int compress_len = 0;
    if (ratio > 0) {
      compress_len = end_pos / ratio;
      int first_new_group = start_pos / ratio;
      int n_new_groups = 0;

      if (dl.is_kv_source) {
        shared_kv_src_slot = cfg.KvSourceSlotIndex(dl.layer_id);
        if (ratio == 1) {
          n_new_groups = seqlen;
          first_new_group = start_pos;
          gpu_detail::RunDeviceLinear(dl.compressor.wkv, ws_.sub_in, seqlen, true, exact_mode, ws_.exl3_xh_a,
                                      ws_.exl3_part_a, ws_.comp_latents, stream);
          hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(seqlen)), dim3(256), 0, stream,
                             ws_.comp_latents, dl.compressor.norm_weight, seqlen, HD, g.rms_norm_eps, 1,
                             ws_.comp_latents);
        } else {
          gpu_detail::RunDeviceLinear(dl.compressor.wkv, ws_.sub_in, seqlen, false, exact_mode, ws_.exl3_xh_a,
                                      ws_.exl3_part_a, ws_.comp_kv_tmp, stream);
          gpu_detail::RunDeviceLinear(dl.compressor.wgate, ws_.sub_in, seqlen, false, exact_mode, ws_.exl3_xh_a,
                                      ws_.exl3_part_a, ws_.comp_sc_tmp, stream);
          float* kv_st = st.comp_kv_state[static_cast<size_t>(shared_kv_src_slot)];
          float* sc_st = st.comp_score_state[static_cast<size_t>(shared_kv_src_slot)];
          const size_t row_b = static_cast<size_t>(HD) * sizeof(float);
          const size_t st_b = static_cast<size_t>(ratio) * static_cast<size_t>(HD) * sizeof(float);
          for (int t = 0; t < seqlen; ++t) {
            const int pos = start_pos + t;
            const int slot = pos % ratio;
            HIP_OK(hipMemcpyAsync(kv_st + static_cast<size_t>(slot) * static_cast<size_t>(HD),
                                  ws_.comp_kv_tmp + static_cast<size_t>(t) * static_cast<size_t>(HD), row_b,
                                  hipMemcpyDeviceToDevice, stream));
            HIP_OK(hipMemcpyAsync(sc_st + static_cast<size_t>(slot) * static_cast<size_t>(HD),
                                  ws_.comp_sc_tmp + static_cast<size_t>(t) * static_cast<size_t>(HD), row_b,
                                  hipMemcpyDeviceToDevice, stream));
            if (rb != nullptr) {
              HIP_OK(hipMemcpyAsync(
                  rb->step_comp_kv[static_cast<size_t>(shared_kv_src_slot)] +
                      static_cast<size_t>(t) * static_cast<size_t>(ratio) * static_cast<size_t>(HD),
                  kv_st, st_b, hipMemcpyDeviceToDevice, stream));
              HIP_OK(hipMemcpyAsync(
                  rb->step_comp_sc[static_cast<size_t>(shared_kv_src_slot)] +
                      static_cast<size_t>(t) * static_cast<size_t>(ratio) * static_cast<size_t>(HD),
                  sc_st, st_b, hipMemcpyDeviceToDevice, stream));
            }
            if (((pos + 1) % ratio) == 0) {
              if (n_new_groups == 0) first_new_group = pos / ratio;
              hipLaunchKernelGGL(Dsv41CompressorPoolKernel, dim3(1), dim3(256), 0, stream, kv_st, sc_st,
                                 dl.compressor.norm_weight, 1, ratio, HD, g.rms_norm_eps, 1,
                                 ws_.comp_latents + static_cast<size_t>(n_new_groups) * static_cast<size_t>(HD));
              ++n_new_groups;
            }
          }
        }
      }

      // Indexer runs BEFORE compressed KV RoPE + FP4 quant (needs pre-RoPE latent!).
      if (dl.is_index_source) {
        if (compress_len == 0) {
          for (int t = 0; t < seqlen; ++t) shared_topk_idxs[static_cast<size_t>(t)].clear();
        } else {
          RunIndexerGpu(dl, first_new_group, n_new_groups, start_pos, seqlen, win_bank_len, shared_kv_src_slot,
                        exact_mode, st, shared_topk_idxs, shared_cand_blocks, stream);
        }
      }

      // Now rotate newly completed latents, FP4 g16 E4M3 quantize, and store in compress_kv cache.
      if (dl.is_kv_source && n_new_groups > 0) {
        std::vector<int> cpos(static_cast<size_t>(n_new_groups));
        for (int g_i = 0; g_i < n_new_groups; ++g_i) cpos[static_cast<size_t>(g_i)] = (first_new_group + g_i) * ratio;
        HIP_OK(hipMemcpyWithStream(ws_.d_comp_positions, cpos.data(), static_cast<size_t>(n_new_groups) * sizeof(int),
                                   hipMemcpyHostToDevice, stream));
        hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(n_new_groups)), dim3(128), 0, stream,
                           ws_.comp_latents, ws_.rope_comp_freqs, ws_.d_comp_positions, n_new_groups, 1, HD, RD, 0, 1);
        if (simulate_act_quant_) {
          const int total_el = n_new_groups * HD;
          const int n_waves = (total_el + 31) / 32;
          hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>((n_waves + 7) / 8)), dim3(256), 0,
                             stream, ws_.comp_latents, total_el, 16, /*scale_e4m3=*/1);
        }
        const size_t ckv_elems = static_cast<size_t>(n_new_groups) * static_cast<size_t>(HD);
        const unsigned ckv_grid = static_cast<unsigned>(std::min<size_t>((ckv_elems + 255u) / 256u, 65535u));
        hipLaunchKernelGGL(
            Dsv41F32ToBf16CopyKernel, dim3(ckv_grid), dim3(256), 0, stream, ws_.comp_latents,
            st.compress_kv[static_cast<size_t>(shared_kv_src_slot)] +
                static_cast<size_t>(first_new_group) * static_cast<size_t>(HD),
            ckv_elems);
        gpu_detail::CheckLaunch("StoreCompressKvBf16");
      }
    }

    // 3. Split-bank sparse attention + inverse RoPE + FP8 act quant + grouped wo_a + wo_b.
    const int win_k = static_cast<int>(win_idxs[0].size());
    const int comp_k = (ratio > 0 && compress_len > 0) ? static_cast<int>(shared_topk_idxs[0].size()) : 0;
    const int n_topk_total = win_k + comp_k;
    std::vector<int> flat_idxs(static_cast<size_t>(seqlen) * static_cast<size_t>(n_topk_total), -1);
    for (int t = 0; t < seqlen; ++t) {
      int* dst = flat_idxs.data() + static_cast<size_t>(t) * static_cast<size_t>(n_topk_total);
      std::memcpy(dst, win_idxs[static_cast<size_t>(t)].data(), static_cast<size_t>(win_k) * sizeof(int));
      if (comp_k > 0) {
        std::memcpy(dst + win_k, shared_topk_idxs[static_cast<size_t>(t)].data(),
                    static_cast<size_t>(comp_k) * sizeof(int));
      }
    }
    HIP_OK(hipMemcpyWithStream(ws_.attn_idxs, flat_idxs.data(), flat_idxs.size() * sizeof(int), hipMemcpyHostToDevice,
                               stream));

    const uint16_t* comp_bank =
        (ratio > 0 && compress_len > 0) ? st.compress_kv[static_cast<size_t>(shared_kv_src_slot)] : nullptr;
    hipLaunchKernelGGL(Dsv41SparseAttnSplitKernel, dim3(static_cast<unsigned>(seqlen * NH)), dim3(256), 0, stream,
                       ws_.q, win_bank_ptr, win_bank_len, comp_bank, dl.attn_sink, ws_.attn_idxs, seqlen, NH, HD,
                       n_topk_total, attn_scale, 1, ws_.attn_o);
    gpu_detail::CheckLaunch("SparseAttnSplit");

    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(seqlen * NH)), dim3(128), 0, stream,
                       ws_.attn_o, rope_freqs, ws_.d_positions, seqlen, NH, HD, RD, 1, 1);
    gpu_detail::CheckLaunch("AttnInvRope");
    if (simulate_act_quant_) {
      const int n_blks = seqlen * (NH * HD / 32);
      hipLaunchKernelGGL(Dsv41ActQuantFp8Ue8m0Kernel, dim3(static_cast<unsigned>((n_blks + 7) / 8)), dim3(256), 0,
                         stream, ws_.attn_o, n_blks);
      gpu_detail::CheckLaunch("AttnOutFp8");
    }

    const int grp_in = g.OGroupInDim();
    for (int t = 0; t < seqlen; ++t) {
      const float* o_row = ws_.attn_o + static_cast<size_t>(t) * static_cast<size_t>(NH) * static_cast<size_t>(HD);
      float* mid_row = ws_.o_mid + static_cast<size_t>(t) * static_cast<size_t>(g.OTotalRank());
      for (int grp = 0; grp < g.o_groups; ++grp) {
        gpu_detail::RunDeviceLinear(
            dl.wo_a_groups[static_cast<size_t>(grp)], o_row + static_cast<size_t>(grp) * static_cast<size_t>(grp_in),
            1, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a,
            mid_row + static_cast<size_t>(grp) * static_cast<size_t>(g.o_lora_rank), stream);
      }
    }
    gpu_detail::RunDeviceLinear(dl.wo_b, ws_.o_mid, seqlen, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a,
                                ws_.sub_out, stream);
  }

  void RunIndexerGpu(const Dsv41DeviceLayerWeights& dl, int first_new_group, int n_new_groups, int start_pos,
                     int seqlen, int offset, int kv_src_slot, bool exact_mode, Dsv41DeviceState& st,
                     std::vector<std::vector<int>>& shared_topk_idxs,
                     std::vector<std::vector<int>>& shared_cand_blocks, hipStream_t stream) {
    const DeepseekV41Geometry& g = w_->cfg.geom;
    const int ratio = dl.compress_ratio;
    const int IHD = g.index_head_dim;
    const int INH = g.index_n_heads;
    const int RD = g.qk_rope_head_dim;
    const int end_pos = start_pos + seqlen;
    const int end_comp = end_pos / ratio;
    const bool is_cand_src = (dl.layer_id == g.candidate_source_layer_id);
    const bool uses_cand = (g.candidate_source_layer_id >= 0 && g.candidate_source_layer_id < dl.layer_id);

    // 1. Append new index keys if this layer owns k_cache.
    if (dl.indexer.owns_k && n_new_groups > 0) {
      gpu_detail::RunDeviceLinear(dl.indexer.wk, ws_.comp_latents, n_new_groups, true, exact_mode, ws_.exl3_xh_a,
                                  ws_.exl3_part_a, ws_.idx_k_tmp, stream);
      hipLaunchKernelGGL(Dsv41RmsNormKernel, dim3(static_cast<unsigned>(n_new_groups)), dim3(256), 0, stream,
                         ws_.idx_k_tmp, dl.indexer.k_norm, n_new_groups, IHD, g.rms_norm_eps, 1, ws_.idx_k_tmp);
      std::vector<int> cpos(static_cast<size_t>(n_new_groups));
      for (int g_i = 0; g_i < n_new_groups; ++g_i) cpos[static_cast<size_t>(g_i)] = (first_new_group + g_i) * ratio;
      HIP_OK(hipMemcpyWithStream(ws_.d_comp_positions, cpos.data(), static_cast<size_t>(n_new_groups) * sizeof(int),
                                 hipMemcpyHostToDevice, stream));
      hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(n_new_groups)), dim3(128), 0, stream,
                         ws_.idx_k_tmp, ws_.rope_comp_freqs, ws_.d_comp_positions, n_new_groups, 1, IHD, RD, 0, 1);
      if (simulate_act_quant_) {
        const int total_el = n_new_groups * IHD;
        const int n_waves = (total_el + 31) / 32;
        hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>((n_waves + 7) / 8)), dim3(256), 0, stream,
                           ws_.idx_k_tmp, total_el, 32, /*scale_e4m3=*/0);
      }
      const size_t ik_elems = static_cast<size_t>(n_new_groups) * static_cast<size_t>(IHD);
      const unsigned ik_grid = static_cast<unsigned>(std::min<size_t>((ik_elems + 255u) / 256u, 65535u));
      hipLaunchKernelGGL(
          Dsv41F32ToBf16CopyKernel, dim3(ik_grid), dim3(256), 0, stream, ws_.idx_k_tmp,
          st.index_k[static_cast<size_t>(kv_src_slot)] + static_cast<size_t>(first_new_group) * static_cast<size_t>(IHD),
          ik_elems);
      gpu_detail::CheckLaunch("StoreIndexKBf16");
    }

    // 2. Project indexer queries & head weights, apply RoPE + FP4 g32 UE8M0 quant.
    gpu_detail::RunDeviceLinear(dl.indexer.wq_b, ws_.qr, seqlen, true, exact_mode, ws_.exl3_xh_a, ws_.exl3_part_a,
                                ws_.idx_q, stream);
    hipLaunchKernelGGL(Dsv41RopeAdjacentKernel, dim3(static_cast<unsigned>(seqlen * INH)), dim3(128), 0, stream,
                       ws_.idx_q, ws_.rope_comp_freqs, ws_.d_positions, seqlen, INH, IHD, RD, 0, 1);
    gpu_detail::CheckLaunch("IndexerQRope");
    if (simulate_act_quant_) {
      const int total_el = seqlen * INH * IHD;
      const int n_waves = (total_el + 31) / 32;
      hipLaunchKernelGGL(Dsv41Fp4ActQuantKernel, dim3(static_cast<unsigned>((n_waves + 7) / 8)), dim3(256), 0, stream,
                         ws_.idx_q, total_el, 32, /*scale_e4m3=*/0);
      gpu_detail::CheckLaunch("IndexerQFp4");
    }
    gpu_detail::RunDeviceLinear(dl.indexer.weights_proj, ws_.sub_in, seqlen, true, exact_mode, ws_.exl3_xh_a,
                                ws_.exl3_part_a, ws_.idx_head_w, stream);

    std::vector<int> h_comp_lens(static_cast<size_t>(seqlen));
    for (int t = 0; t < seqlen; ++t) h_comp_lens[static_cast<size_t>(t)] = (start_pos + t + 1) / ratio;
    HIP_OK(hipMemcpyWithStream(ws_.d_comp_lens, h_comp_lens.data(), static_cast<size_t>(seqlen) * sizeof(int),
                               hipMemcpyHostToDevice, stream));

    const float w_scale = (1.0f / std::sqrt(static_cast<float>(IHD))) * (1.0f / std::sqrt(static_cast<float>(INH)));
    const int topk = std::min(g.index_topk, end_comp);
    const int num_blocks = is_cand_src
                               ? static_cast<int>((static_cast<size_t>(end_comp) +
                                                   static_cast<size_t>(g.candidate_block_size) - 1u) /
                                                  static_cast<size_t>(g.candidate_block_size))
                               : 0;

    // Score & select in bounded chunks of ws_.idx_score_rows with compact block-ID expansion (zero 2-4 GiB host mask!).
    for (int r0 = 0; r0 < seqlen; r0 += ws_.idx_score_rows) {
      const int rc = std::min(ws_.idx_score_rows, seqlen - r0);
      const uint8_t* d_cand_ptr = nullptr;
      if (uses_cand) {
        std::vector<uint8_t> flat_cand(static_cast<size_t>(rc) * static_cast<size_t>(end_comp), 0u);
        for (int i = 0; i < rc; ++i) {
          uint8_t* row_m = flat_cand.data() + static_cast<size_t>(i) * static_cast<size_t>(end_comp);
          for (int blk : shared_cand_blocks[static_cast<size_t>(r0 + i)]) {
            const size_t p0 = static_cast<size_t>(blk) * static_cast<size_t>(g.candidate_block_size);
            const size_t p1 = std::min(static_cast<size_t>(end_comp), p0 + static_cast<size_t>(g.candidate_block_size));
            if (p1 > p0) {
              std::memset(row_m + p0, 1u, p1 - p0);
            }
          }
        }
        HIP_OK(hipMemcpyWithStream(ws_.cand_mask, flat_cand.data(), flat_cand.size(), hipMemcpyHostToDevice, stream));
        d_cand_ptr = ws_.cand_mask;
      }

      hipLaunchKernelGGL(
          Dsv41IndexerScoreKernel, dim3(static_cast<unsigned>(end_comp), static_cast<unsigned>(rc)), dim3(256), 0,
          stream, ws_.idx_q + static_cast<size_t>(r0) * static_cast<size_t>(INH) * static_cast<size_t>(IHD),
          ws_.idx_head_w + static_cast<size_t>(r0) * static_cast<size_t>(INH),
          st.index_k[static_cast<size_t>(kv_src_slot)], ws_.d_comp_lens + r0, d_cand_ptr, rc, end_comp, INH, IHD,
          w_scale, ws_.idx_scores);
      gpu_detail::CheckLaunch("IndexerScore");

      if (is_cand_src) {
        const unsigned gx = static_cast<unsigned>((num_blocks + 255) / 256);
        hipLaunchKernelGGL(Dsv41CandidateBlockMaxKernel, dim3(gx, static_cast<unsigned>(rc)), dim3(256), 0, stream,
                           ws_.idx_scores, ws_.d_comp_lens + r0, rc, end_comp, g.candidate_block_size,
                           ws_.cand_bscores);
        gpu_detail::CheckLaunch("CandidateBlockMax");
      }

      std::vector<float> h_scores(static_cast<size_t>(rc) * static_cast<size_t>(end_comp));
      std::vector<float> h_bscores(is_cand_src ? (static_cast<size_t>(rc) * static_cast<size_t>(num_blocks)) : 0u);
      HIP_OK(hipMemcpyWithStream(h_scores.data(), ws_.idx_scores, h_scores.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
      if (is_cand_src && !h_bscores.empty()) {
        HIP_OK(hipMemcpyWithStream(h_bscores.data(), ws_.cand_bscores, h_bscores.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream));
      }

      for (int i = 0; i < rc; ++i) {
        const int t = r0 + i;
        const int clen = h_comp_lens[static_cast<size_t>(t)];
        const float* sc = h_scores.data() + static_cast<size_t>(i) * static_cast<size_t>(end_comp);

        if (is_cand_src) {
          const float* bs = h_bscores.data() + static_cast<size_t>(i) * static_cast<size_t>(num_blocks);
          std::vector<int> b_ord(static_cast<size_t>(num_blocks));
          std::iota(b_ord.begin(), b_ord.end(), 0);
          const int kb = std::min(g.candidate_topk_blocks, num_blocks);
          std::partial_sort(b_ord.begin(), b_ord.begin() + kb, b_ord.end(), [&](int a, int b) {
            const bool na = std::isnan(bs[a]);
            const bool nb = std::isnan(bs[b]);
            if (na != nb) return !na;
            if (na) return a < b;
            return (bs[a] != bs[b]) ? (bs[a] > bs[b]) : (a < b);
          });
          std::vector<int> keep_blks;
          keep_blks.reserve(static_cast<size_t>(kb));
          for (int j = 0; j < kb; ++j) {
            const int blk = b_ord[static_cast<size_t>(j)];
            if (bs[blk] > -std::numeric_limits<float>::infinity()) keep_blks.push_back(blk);
          }
          shared_cand_blocks[static_cast<size_t>(t)] = std::move(keep_blks);
        }

        std::vector<int> order(static_cast<size_t>(end_comp));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + topk, order.end(), [&](int a, int b) {
          const bool na = std::isnan(sc[a]);
          const bool nb = std::isnan(sc[b]);
          if (na != nb) return !na;
          if (na) return a < b;
          return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (a < b);
        });
        std::vector<int> sel(order.begin(), order.begin() + topk);
        std::sort(sel.begin(), sel.end());
        for (int& idx : sel) {
          const bool valid = (idx >= 0 && idx < clen && sc[idx] > -std::numeric_limits<float>::infinity());
          idx = valid ? (idx + offset) : -1;
        }
        shared_topk_idxs[static_cast<size_t>(t)] = std::move(sel);
      }
    }
  }

  const Dsv41DeviceWeights* w_ = nullptr;
  bool simulate_act_quant_ = true;
  Dsv41DeviceWorkspace ws_;
  EngramPrefetchWorker engram_worker_;
};

}  // namespace crucible::deepseekv41
