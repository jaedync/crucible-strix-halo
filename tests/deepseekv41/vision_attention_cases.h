// Test attention separately so a projection or BF16 rounding cannot hide a bad tile.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "../../engine/model/deepseekv41/vision_gpu.h"
#include "../../engine/model/deepseekv41/vision_ref.h"

namespace crucible::deepseekv41::test_util {

struct VisionErrors {
  double max_abs = 0, max_rel = 0, min_cos = 1, max_kl = 0;

  void AddRow(const float* ref, const float* out, int width) {
    double aa = 0, ab = 0, bb = 0, za = 0, zb = 0, kl = 0;
    for (int i = 0; i < width; ++i) {
      const double a = ref[i], b = out[i];
      if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite vision output");
      max_abs = std::max(max_abs, std::abs(a - b));
      // Values near a cancellation zero are governed by the absolute error limit.
      max_rel = std::max(max_rel, std::abs(a - b) / std::max(0.01, std::abs(a)));
      aa += a * a;
      ab += a * b;
      bb += b * b;
      za += std::exp(a);
      zb += std::exp(b);
      kl += std::exp(a) * (a - b);
    }
    if (!(aa > 0 && bb > 0)) throw std::runtime_error("empty vision output");
    min_cos = std::min(min_cos, ab / std::sqrt(aa * bb));
    max_kl = std::max(max_kl, kl / za + std::log(zb / za));
  }

  void Check(int n, int dim, bool exact, int checked) const {
    std::printf("[GPU-ATTN n=%d dim=%d exact=%d rows=%d] abs=%.3g rel=%.3g cos=%.9f kl=%.3g\n",
                n, dim, exact, checked, max_abs, max_rel, min_cos, max_kl);
    if (!(max_abs < (exact ? 1e-5 : 2e-3) && max_rel < (exact ? 1e-3 : 0.1) &&
          min_cos > (exact ? 0.99999999 : 0.99999) && max_kl < (exact ? 1e-10 : 1e-6))) {
      throw std::runtime_error("vision attention exceeds CPU reference tolerance");
    }
  }
};

inline void CheckAttentionGrid(int height, int width, int dim, hipStream_t stream) {
  constexpr int heads = 2;
  const int n = height * width, hidden = dim * heads;
  DeepseekV41Config cfg;
  cfg.has_vision = true;
  cfg.vision = kDeepseekV41Vision;
  cfg.vision.num_attention_heads = heads;
  cfg.vision.hidden_size = hidden;
  cfg.geom.hidden_size = hidden;
  Dsv41VisionGpuWorkspace ws;
  ws.Init(cfg);
  const size_t count = static_cast<size_t>(n) * hidden;
  std::vector<float> q(count), k(count), v(count), out(count), ref(hidden);
  std::mt19937 rng(71u + n);
  for (auto* plane : {&q, &k, &v}) {
    for (float& f : *plane) f = (static_cast<int>(rng() % 385) - 192) / 128.f;
  }
  // The final key must replace the running maximum even in a partial panel.
  std::fill_n(q.begin(), dim, 16.f);
  std::fill_n(k.begin() + (n - 1) * hidden, dim, 16.f);
  // Exceed the FP16 range on only one head. The second head still takes the normal path.
  if (n == 3) q[0] = k[(n - 1) * hidden] = 65536.f;
  const bool bf16_inputs = n != 7;
  if (!bf16_inputs) {
    // Rounding this query to 1 would move the first probability by 3.9e-5.
    std::fill_n(q.begin() + 2 * hidden, dim, 0.f);
    q[2 * hidden] = 1.0001831f;
    for (int i = 0; i < n; ++i) {
      k[i * hidden] = i == 0 ? 8.f : 0.f;
      v[i * hidden] = i == 0 ? 1.f : 0.f;
    }
  }
  if (n == ws.max_patches) {
    // At full capacity, panel padding would exceed the arena. Long nearly uniform rows expose running-sum drift.
    std::fill_n(q.begin(), dim, 0.f);
    q[0] = 1.f;
    for (int i = 0; i < n; ++i) {
      k[i * hidden] = i == 0 ? 0.f : -1.f;
      v[i * hidden] = i < 4585 ? 1.f : 0.f;
    }
  }
  if (n == 2) {
    // Subtract the peak before conversion to log2 units. These raw dots differ by one at 16384.
    std::fill_n(k.begin(), dim, 16.f);
    k[hidden] = 15.9375f;
    std::fill_n(v.begin(), dim, 1.f);
    std::fill_n(v.begin() + hidden, dim, -1.125f);
  }
  for (bool exact : {false, true}) {
    HIP_OK(hipMemsetAsync(ws.arena.base, 0xff, ws.arena.capacity, stream));
    HIP_OK(hipMemcpyAsync(ws.q, q.data(), count * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.k, k.data(), count * sizeof(float), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(ws.v, v.data(), count * sizeof(float), hipMemcpyHostToDevice, stream));
    const float* result = RunDsv41VisionAttentionTu(ws, n, bf16_inputs, /*round_bf16=*/false, exact, stream);
    HIP_OK(hipMemcpyWithStream(out.data(), result, count * sizeof(float), hipMemcpyDeviceToHost, stream));
    if (n == 3 && !exact) {
      int flags[heads];
      HIP_OK(hipMemcpyWithStream(flags, ws.qkv_chunk, sizeof(flags), hipMemcpyDeviceToHost, stream));
      if (flags[0] != 1 || flags[1] != 0) throw std::runtime_error("incorrect per-head range selection");
    }
    VisionErrors errors;
    std::vector<double> scores(n);
    int checked = 0;
    for (int r = 0; r < n; ++r) {
      // Keep all keys for each reference query. Sample both sides of wave, tile and chunk boundaries at full size.
      if (n > 1024 && r > 65 && r < n - 65 && r % 256 > 1 && r % 256 != 255) continue;
      Dsv41VisionAttentionRowHost(q.data() + r * hidden, k.data(), v.data(), n, heads, dim, false,
                                  scores.data(), ref.data());
      errors.AddRow(ref.data(), out.data() + r * hidden, hidden);
      ++checked;
    }
    errors.Check(n, dim, exact, checked);
  }
}

// A BF16 SwiGLU output can exceed the finite FP16 range before the down projection.
inline void CheckVisionDownProjection(hipStream_t stream) {
  constexpr int rows = 65, width = 2816, cols = 1024;
  DeepseekV41Config cfg;
  cfg.has_vision = true;
  cfg.vision = kDeepseekV41Vision;
  cfg.vision.max_image_tokens = 16;
  cfg.geom.hidden_size = cols;
  Dsv41VisionGpuWorkspace ws;
  ws.Init(cfg);
  Dsv41DeviceArena weights(static_cast<size_t>(cols) * width * sizeof(__half));
  std::vector<__half> filter(cols * width, __float2half(1.f / 4096.f));
  std::vector<float> input(rows * width, 65536.f), result(rows * cols);
  std::fill_n(input.begin(), width, 0x1p-30f);
  HIP_OK(hipMemcpyWithStream(weights.base, filter.data(), weights.capacity, hipMemcpyHostToDevice, stream));
  HIP_OK(hipMemcpyWithStream(ws.mlp_mid_chunk, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice, stream));
  Dsv41DeviceLinear lin;
  lin.in_dim = width;
  lin.out_dim = cols;
  lin.exl3_k = -1;
  lin.weight_f16 = reinterpret_cast<const __half*>(weights.base);
  RunDsv41VisionLinearTu(lin, ws.mlp_mid_chunk, rows, false, true, ws, ws.buf_h, stream);
  HIP_OK(hipMemcpyWithStream(result.data(), ws.buf_h, result.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
  for (int i = 0; i < rows * cols; ++i) {
    const float expected = input[(i / cols) * width] * (width / 4096.f);
    if (result[i] != expected) throw std::runtime_error("vision down projection narrowed its FP32 input");
  }
}

inline void CheckVisionAttention(hipStream_t stream) {
  CheckVisionDownProjection(stream);
  for (int n : {1, 2, 3, 7, 15, 16, 17, 63, 64, 65}) CheckAttentionGrid(1, n, 64, stream);
  for (int dim : {4, 32, 60, 80, 128}) CheckAttentionGrid(5, 13, dim, stream);
  CheckAttentionGrid(17, 19, 64, stream);
  CheckAttentionGrid(32, 32, 64, stream);
  CheckAttentionGrid(93, 93, 64, stream);
  CheckAttentionGrid(3, 3063, 64, stream);
}

}  // namespace crucible::deepseekv41::test_util
