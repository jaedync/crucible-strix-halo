// gfx1151 test for the zero-materialization flash attention (gpu_attention_flash.h).
//   1. QRelClip with rel_out writes the clipped rel vector; rel @ rel_proj equals the bias table it replaces.
//   2. Flash BF16 and FP16 attention match the FP32 scalar kernel (bias table from the same rel) for full and
//      SWA layers, ring wraps, staged chunks, partial query tiles and tiles past the rel window.
//   3. Host checks of the tile range, the distance slot and int64 KV row offsets.
#include "../../engine/gfx1151/graph.h"
#include "../../engine/model/inkling2/gpu_attention_flash.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "../../engine/model/inkling2/gpu_message_gate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace crucible::inkling2;

static void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

static void TestHostIndexMath() {
  Require(FlashKeyRange(100, 115, 1024, false).k_min == 0, "swa range clamps at 0");
  Require(FlashKeyRange(2000, 2015, 1024, false).k_min == 977, "swa range start");
  Require(FlashKeyRange(2000, 2015, 1024, true).k_min == 0, "full range start");
  Require(FlashKeyRange(2000, 2015, 1024, true).k_max == 2015, "range end");
  // dist = pos_min + r - (k0 + kk) = (pos_min - k0 - 31) + slot.
  for (int r = 0; r < kFlashBq; ++r) {
    for (int kk = 0; kk < kFlashBn; ++kk) {
      const int s = FlashBiasSlot(r, kk);
      Require(s >= 0 && s < kFlashBq + kFlashBn - 1, "slot in range");
      Require((5000 + r) - (4000 + kk) == (5000 - 4000 - 31) + s, "slot distance");
    }
  }
  bool chunk = true;
  const int64_t big = FlashKvRow((1 << 30) + 5, 1 << 30, 1024, true, false, &chunk);
  Require(!chunk && big * 1024 == (int64_t(1) << 40) + 5 * 1024, "int64 row offset");
  Require(FlashKvRow(70, 64, 32, false, true, &chunk) == 6 && chunk, "staged row");
  Require(FlashKvRow(40, 64, 32, false, true, &chunk) == 8 && !chunk, "ring row");
  std::puts("PASS: flash host index math (range, distance slot, int64 KV rows)");
}

static float RelL2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    num += double(a[i] - b[i]) * double(a[i] - b[i]);
    den += double(b[i]) * double(b[i]);
  }
  return float(std::sqrt(num / std::max(den, 1e-30)));
}

static void TestFlashAttention() {
  constexpr int hd = 128, heads = 6, kv_heads = 2, dr = 16, window = 1024, rows = 128, max_pos = 2051;
  constexpr int q_dim = heads * hd, kv_dim = kv_heads * hd;
  std::mt19937 rng(4211);
  DeviceArena arena(64 << 20);
  auto host = [&](size_t n, float s) {
    std::vector<float> v(n);
    for (float& x : v) x = s * float(int(rng() % 2049) - 1024) / 1024;
    return v;
  };
  const auto h_q = host(size_t(rows) * q_dim, 2.0f);
  const auto h_rel = host(size_t(rows) * heads * dr, 0.5f);
  const auto h_proj = host(size_t(dr) * window, 1.0f);
  auto rounded = [&](const std::vector<float>& in) {
    auto out = in;
    for (float& v : out) v = detail::Bf16BitsToF32(crucible::EmbedF32ToBf16Rne(v));
    return arena.UploadVector(out);
  };
  auto* rq = rounded(h_q);
  auto* rk = rounded(host(size_t(max_pos + rows) * kv_dim, 1.f));
  auto* rv = rounded(host(size_t(max_pos + rows) * kv_dim, 1.f));
  auto* q = arena.UploadVector(h_q);
  auto* gate = arena.UploadVector(host(size_t(rows) * q_dim, 1.5f));
  auto* sinks = arena.UploadVector(host(size_t(rows) * heads, 1.0f));
  auto* rel = arena.UploadVector(h_rel);
  auto* proj = arena.UploadVector(h_proj);
  auto* k = arena.UploadVector(host(size_t(max_pos + rows) * kv_dim, 1.0f));
  auto* v = arena.UploadVector(host(size_t(max_pos + rows) * kv_dim, 1.0f));
  auto* next_k = arena.UploadVector(host(size_t(rows) * kv_dim, 1.0f));
  auto* next_v = arena.UploadVector(host(size_t(rows) * kv_dim, 1.0f));
  auto* bias = arena.UploadVector(std::vector<float>(size_t(rows) * heads * window, 0.0f));
  auto* out = arena.UploadVector(std::vector<float>(size_t(rows) * q_dim, 0.0f));

  // Bias table that InklingQRelClipKernel would write for the same rel vectors.
  std::vector<float> h_bias(size_t(rows) * heads * window);
  for (int t = 0; t < rows; ++t)
    for (int h = 0; h < heads; ++h)
      for (int d = 0; d < window; ++d) {
        float acc = 0;
        for (int r = 0; r < dr; ++r) acc += h_rel[(size_t(t) * heads + h) * dr + r] * h_proj[size_t(r) * window + d];
        h_bias[(size_t(t) * heads + h) * window + d] = acc;
      }
  HIP_OK(hipMemcpy(bias, h_bias.data(), h_bias.size() * sizeof(float), hipMemcpyHostToDevice));

  // Variants: {precision, bf16}. Limits are rel L2 and max abs error against the FP32 scalar kernel.
  struct Variant {
    int prec;
    bool bf16;
    float lim_l2, lim_abs;
    const char* name;
  };
  const Variant variants[] = {{kFlashFull, true, 2e-4f, 2e-3f, "bf16 full"},
                              {kFlashScores, true, 6e-3f, 3e-2f, "bf16 scores"},
                              {kFlashPlain, true, 1.5e-2f, 6e-2f, "bf16 plain"},
                              {kFlashPlain, false, 3e-3f, 1.5e-2f, "fp16 plain"},
                              {kFlashScoresF16Pv, true, 1.5e-3f, 8e-3f, "bf16 scores, fp16 pv"}};
  constexpr int kVariants = 5;
  int cases = 0;
  float worst[kVariants] = {};
  for (bool full : {true, false}) {
    for (int pos : {0, 7, 31, 1019, 1024, 1041, max_pos}) {
      for (int n : {16, 37, rows}) {
        const bool stage = !full;
        const int cap = full ? max_pos + rows : window;
        auto fetch = [&]() {
          std::vector<float> res(size_t(n) * q_dim);
          HIP_OK(hipGetLastError());
          HIP_OK(hipMemcpy(res.data(), out, res.size() * sizeof(float), hipMemcpyDeviceToHost));
          return res;
        };
        HIP_OK(hipMemset(out, 0xff, size_t(n) * q_dim * sizeof(float)));
        InklingAttnGatedKernel<false><<<dim3(heads, n), 256>>>(
            q, k, v, stage ? next_k : nullptr, stage ? next_v : nullptr, bias, sinks, gate,
            n, pos, nullptr, heads, kv_heads, hd, window, window, cap, full, false, out);
        const auto ref = fetch();
        LaunchInklingAttnFlashT<kFlashFull>(rq, rk, rv, stage ? rk : nullptr, stage ? rv : nullptr, rel, proj,
            sinks, gate, n, pos, heads, kv_heads, window, window, cap, full, true, out, nullptr);
        const auto full_round = fetch();
        LaunchInklingAttnFlashT<kFlashRounded>(rq, rk, rv, stage ? rk : nullptr, stage ? rv : nullptr, rel, proj,
            sinks, gate, n, pos, heads, kv_heads, window, window, cap, full, true, out, nullptr);
        Require(fetch() == full_round, "omitting zero BF16 components changed the result");
        for (int vi = 0; vi < kVariants; ++vi) {
          const Variant& var = variants[vi];
          HIP_OK(hipMemset(out, 0xff, size_t(n) * q_dim * sizeof(float)));
          auto launch = [&]<int Pr, bool B>() {
            LaunchInklingAttnFlashT<Pr, B>(q, k, v, stage ? next_k : nullptr, stage ? next_v : nullptr, rel, proj,
                                      sinks, gate, n, pos, heads, kv_heads, window, window, cap, full, false,
                                      out, nullptr);
          };
          if (vi == 0) launch.template operator()<kFlashFull, true>();
          else if (vi == 1) launch.template operator()<kFlashScores, true>();
          else if (vi == 2) launch.template operator()<kFlashPlain, true>();
          else if (vi == 3) launch.template operator()<kFlashPlain, false>();
          else launch.template operator()<kFlashScoresF16Pv, true>();
          const auto got = fetch();
          Require(std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }), "finite");
          float max_abs = 0;
          for (size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
          const float rl2 = RelL2(got, ref);
          worst[vi] = std::max(worst[vi], rl2);
          if (rl2 > var.lim_l2 || max_abs > var.lim_abs) {
            std::fprintf(stderr, "flash %s full=%d pos=%d n=%d rel_l2=%g max_abs=%g\n", var.name, int(full), pos, n,
                         double(rl2), double(max_abs));
            throw std::runtime_error("flash attention differs from FP32 scalar reference");
          }
          ++cases;
        }
      }
    }
  }
  std::printf("PASS: %d flash attention cases\n", cases);
  for (int vi = 0; vi < kVariants; ++vi) std::printf("  worst rel L2 %s: %.3g\n", variants[vi].name, double(worst[vi]));
}

static void TestRelOut() {
  constexpr int heads = 3, hd = 128, dr = 16, ext = 64, hidden = 256, n = 5, pos0 = 9000;
  std::mt19937 rng(77);
  DeviceArena arena(8 << 20);
  auto up = [&](size_t count) {
    std::vector<float> v(count);
    for (float& x : v) x = float(int(rng() % 2001) - 1000) / 700;
    return arena.UploadVector(v);
  };
  std::vector<float> h_proj(size_t(dr) * ext);
  for (float& x : h_proj) x = float(int(rng() % 2001) - 1000) / 900;
  auto* q_a = up(size_t(n) * heads * hd);
  auto* q_b = arena.UploadVector(std::vector<float>(size_t(n) * heads * hd));
  HIP_OK(hipMemcpy(q_b, q_a, size_t(n) * heads * hd * sizeof(float), hipMemcpyDeviceToDevice));
  auto* slot_q = up(size_t(n) * heads * hd);
  HIP_OK(hipMemcpy(slot_q, q_a, size_t(n) * heads * hd * sizeof(float), hipMemcpyDeviceToDevice));
  auto* rel_lin = up(size_t(n) * heads * dr);
  auto* q_in = up(size_t(n) * hidden);
  auto* q_clip = up(size_t(heads) * hd);
  auto* rel_clip = up(size_t(heads) * dr);
  auto* proj = arena.UploadVector(h_proj);
  auto* sink_proj = up(size_t(heads) * hidden);
  auto* bias = arena.UploadVector(std::vector<float>(size_t(n) * heads * ext));
  auto* rel_out = arena.UploadVector(std::vector<float>(size_t(n) * heads * dr));
  auto* sinks_a = arena.UploadVector(std::vector<float>(size_t(n) * heads));
  auto* sinks_b = arena.UploadVector(std::vector<float>(size_t(n) * heads));
  // pos0 > n_floor, so tau > 1 scales both q and rel.
  for (int mode = 0; mode < 2; ++mode) {
    InklingQRelClipKernel<<<dim3(heads, n), 256>>>(
        mode ? q_b : q_a, rel_lin, q_in, q_clip, rel_clip, proj, sink_proj, n, pos0, nullptr, heads, hd, dr, ext, hidden,
        true, 2.0f, 1.5f, 8192.0f, 0.1f, false, bias, mode ? sinks_b : sinks_a, mode ? rel_out : nullptr);
    HIP_OK(hipGetLastError());
  }
  std::vector<float> h_bias(size_t(n) * heads * ext), h_rel(size_t(n) * heads * dr);
  std::vector<float> qa(size_t(n) * heads * hd), qb(qa.size()), sa(size_t(n) * heads), sb(sa.size());
  HIP_OK(hipMemcpy(h_bias.data(), bias, h_bias.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(h_rel.data(), rel_out, h_rel.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(qa.data(), q_a, qa.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(qb.data(), q_b, qb.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(sa.data(), sinks_a, sa.size() * 4, hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(sb.data(), sinks_b, sb.size() * 4, hipMemcpyDeviceToHost));
  Require(qa == qb && sa == sb, "rel_out mode keeps q and sinks");
  SlotBatchMeta8 meta{};
  meta.pos[0] = pos0;
  HIP_OK(hipMemset(bias, 0xff, h_bias.size() * sizeof(float)));
  HIP_OK(hipMemset(sinks_b, 0xff, sb.size() * sizeof(float)));
  // A zero KV grid isolates the query groups of the joined slot kernel.
  const QueryClip query{slot_q, rel_lin, q_in, q_clip, rel_clip, proj, sink_proj, heads, dr, ext,
                        1.5f, 8192.0f, 0.1f, bias, sinks_b, bias};
  InklingKvConvClipVerifySlotsKernel<float><<<dim3(heads, n), 256>>>(
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, {}, {}, {}, {}, {}, {},
      meta, 1, n, 0, hd, hidden, 1, true, 2.0f, 1e-6f, false, query);
  HIP_OK(hipGetLastError());
  std::vector<float> compact(h_bias.size());
  HIP_OK(hipMemcpy(compact.data(), bias, compact.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(qb.data(), slot_q, qb.size() * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(sb.data(), sinks_b, sb.size() * sizeof(float), hipMemcpyDeviceToHost));
  Require(qa == qb && sa == sb, "slot clip keeps q and sinks");
  Require(std::equal(h_rel.begin(), h_rel.end(), compact.begin()), "slot clip scales compact rel vectors");
  Require(std::all_of(compact.begin() + h_rel.size(), compact.end(), [](float x) { return std::isnan(x); }),
          "slot clip must not write the expanded bias table");
  float worst = 0;
  for (int i = 0; i < n * heads; ++i)
    for (int d = 0; d < ext; ++d) {
      float acc = 0;
      for (int r = 0; r < dr; ++r) acc += h_rel[size_t(i) * dr + r] * h_proj[size_t(r) * ext + d];
      worst = std::max(worst, std::fabs(acc - h_bias[size_t(i) * ext + d]));
    }
  Require(worst <= 1e-5f, "rel_out @ rel_proj equals the bias table");
  std::printf("PASS: QRelClip rel_out reproduces the tau-scaled bias table (max abs %.3g)\n", double(worst));
}

static void TestSplitKv() {
  constexpr int hd = 128, heads = 3, kv_heads = 1, dr = 16, window = 1024, rows = 8, max_pos = 131072;
  constexpr int q_dim = heads * hd, kv_dim = kv_heads * hd;
  std::mt19937 rng(4211);
  DeviceArena arena(192 << 20);
  auto host = [&](size_t n, float s) {
    std::vector<float> v(n);
    for (float& x : v) x = s * float(int(rng() % 2049) - 1024) / 1024;
    return v;
  };
  const auto h_q = host(size_t(rows) * q_dim, 2.0f);
  const auto h_rel = host(size_t(rows) * heads * dr, 0.5f);
  const auto h_proj = host(size_t(dr) * window, 1.0f);
  auto* q = arena.UploadVector(h_q);
  auto* gate = arena.UploadVector(host(size_t(rows) * q_dim, 1.5f));
  auto* sinks = arena.UploadVector(host(size_t(rows) * heads, 1.0f));
  auto* rel = arena.UploadVector(h_rel);
  auto* proj = arena.UploadVector(h_proj);
  auto* k = arena.UploadVector(host(size_t(max_pos + rows) * kv_dim, 1.0f));
  auto* v = arena.UploadVector(host(size_t(max_pos + rows) * kv_dim, 1.0f));
  auto* bias = arena.UploadVector(std::vector<float>(size_t(rows) * heads * window, 0.0f));
  auto* out = arena.UploadVector(std::vector<float>(size_t(rows) * q_dim, 0.0f));

  // Bias table that InklingQRelClipKernel would write for the same rel vectors.
  std::vector<float> h_bias(size_t(rows) * heads * window);
  for (int t = 0; t < rows; ++t)
    for (int h = 0; h < heads; ++h)
      for (int d = 0; d < window; ++d) {
        float acc = 0;
        for (int r = 0; r < dr; ++r) acc += h_rel[(size_t(t) * heads + h) * dr + r] * h_proj[size_t(r) * window + d];
        h_bias[(size_t(t) * heads + h) * window + d] = acc;
      }
  HIP_OK(hipMemcpy(bias, h_bias.data(), h_bias.size() * sizeof(float), hipMemcpyHostToDevice));

  auto* parts = arena.UploadVector(std::vector<float>(size_t(rows) * heads * 64 * kSplitPartStride));
  auto* device_pos = arena.UploadVector(std::vector<int>(1));
  float worst = 0;
  int cases = 0;
  int order_errors = 0;
  for (int pos : {4095, 4127, 8192, 16383, 32765, max_pos}) {
    HIP_OK(hipMemcpy(device_pos, &pos, sizeof(int), hipMemcpyHostToDevice));
    for (int n : {1, 3, rows}) {
      std::vector<float> ref(size_t(n) * q_dim), got(ref.size());
      InklingAttnGatedKernel<true><<<dim3(heads, n), 256>>>(q, k, v, nullptr, nullptr, bias, sinks, gate, n,
          pos, nullptr, heads, kv_heads, hd, window, window, max_pos + rows, true, false, out);
      HIP_OK(hipGetLastError());
      HIP_OK(hipMemcpy(ref.data(), out, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (int splits : {2, 7, 64}) {
        HIP_OK(hipMemset(out, 0xff, got.size() * sizeof(float)));
        // Pass a stale host position to catch a graph that ignores its device input.
        LaunchSplitFlash(q, k, v, rel, proj, sinks, gate, n, 9, device_pos, heads, kv_heads, window,
                         max_pos + rows, splits, false, parts, out, nullptr);
        HIP_OK(hipMemcpy(got.data(), out, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        Require(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }), "finite split output");
        const float l2 = RelL2(got, ref);
        worst = std::max(worst, l2);
        Require(l2 < 2e-4f, "split-KV attention differs from FP32 reference");
        // A draft that crosses a key tile must not change the reduction for its anchor.
        if (n == rows && splits == 64) {
          std::vector<float> serial(got.size());
          for (int row = 0; row < n; ++row) {
            LaunchSplitFlash(q + row * q_dim, k, v, rel + row * heads * dr, proj, sinks + row * heads,
                             gate + row * q_dim, 1, pos + row, nullptr, heads, kv_heads, window,
                             max_pos + rows, splits, false, parts, out + row * q_dim, nullptr);
          }
          HIP_OK(hipMemcpy(serial.data(), out, serial.size() * sizeof(float), hipMemcpyDeviceToHost));
          for (size_t i = 0; i < got.size(); ++i) order_errors += got[i] != serial[i];
          std::printf("split order pos=%d cumulative differences=%d\n", pos, order_errors);
        }
        ++cases;
      }
    }
  }
  Require(order_errors == 0, "speculative split attention must match sequential rows");
  std::printf("PASS: %d split-KV cases through 128K, worst relative L2 %.6g\n", cases, double(worst));
}


// A lane can contract its local square into the first add. The reference always broadcasts lane zero.
__global__ void ReferenceRelativeClip(const float* rel, const float* scales, int width, float cap, float* output) {
  __shared__ float sums[8];
  const int i = threadIdx.x;
  const int row = blockIdx.y * gridDim.x + blockIdx.x;
  const float rv = i < width ? rel[row * width + i] * scales[blockIdx.x * width + i] : 0.0f;
  const float sq = crucible::BlockSum<256>(i < width ? rv * rv : 0.0f, sums);
  if (i < width) output[row * width + i] = rv * fminf(1.0f, cap / (sqrtf(sq) + 1e-6f));
}

static void TestSinkProjBitExact() {
  constexpr int q_heads = 24, hidden = 2304, hd = 128, d_rel = 16, rel_ext = 16;
  std::mt19937 rng(20261230u);
  std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
  auto mk = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  constexpr int kMaxN = 131;
  const auto h_qin = mk(size_t(kMaxN) * hidden);
  const auto h_sw = mk(size_t(q_heads) * hidden);
  const auto h_q = mk(size_t(kMaxN) * q_heads * hd);
  auto h_rel = mk(size_t(kMaxN) * q_heads * d_rel);
  const auto h_qs = mk(size_t(q_heads) * hd);
  auto h_rs = mk(size_t(q_heads) * d_rel);
  // The first two lanes get different sums when they contract their own squares.
  std::fill_n(h_rel.begin(), d_rel, 0.0f);
  std::fill_n(h_rs.begin(), d_rel, 1.0f);
  h_rel[0] = 0.133f;
  h_rel[1] = 0.251f;
  const auto h_rp = mk(size_t(d_rel) * rel_ext);

  float *d_qin = nullptr, *d_sw = nullptr, *d_q1 = nullptr, *d_q2 = nullptr, *dev_rel = nullptr;
  float *d_qs = nullptr, *d_rs = nullptr, *d_rp = nullptr, *d_ro1 = nullptr, *d_ro2 = nullptr;
  float *d_s1 = nullptr, *d_s2 = nullptr;
  HIP_OK(hipMalloc(&d_qin, h_qin.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_sw, h_sw.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_q1, h_q.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_q2, h_q.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dev_rel, h_rel.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_qs, h_qs.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_rs, h_rs.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_rp, h_rp.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_ro1, h_rel.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_ro2, h_rel.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_s1, size_t(kMaxN) * q_heads * sizeof(float)));
  HIP_OK(hipMalloc(&d_s2, size_t(kMaxN) * q_heads * sizeof(float)));
  HIP_OK(hipMemcpy(d_qin, h_qin.data(), h_qin.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_sw, h_sw.data(), h_sw.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dev_rel, h_rel.data(), h_rel.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_qs, h_qs.data(), h_qs.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_rp, h_rp.data(), h_rp.size() * sizeof(float), hipMemcpyHostToDevice));

  for (int n : {1, 32, 65, 131}) {
    HIP_OK(hipMemcpy(d_q1, h_q.data(), size_t(n) * q_heads * hd * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_q2, h_q.data(), size_t(n) * q_heads * hd * sizeof(float), hipMemcpyHostToDevice));
    InklingQRelClipKernel<SerialRows, true><<<dim3(q_heads, n), 256>>>(
        d_q1, dev_rel, d_qin, d_qs, d_rs, d_rp, d_sw, n, 128, nullptr, q_heads, hd, d_rel, rel_ext,
        hidden, false, 1.0f, 0.01f, 128.0f, 0.1f, true, d_ro1, d_s1, d_ro1);
    InklingQRelClipKernel<SerialRows, false><<<dim3(q_heads, n), kMaxHeadDim>>>(
        d_q2, dev_rel, d_qin, d_qs, d_rs, d_rp, d_sw, n, 128, nullptr, q_heads, hd, d_rel, rel_ext,
        hidden, false, 1.0f, 0.01f, 128.0f, 0.1f, true, d_ro2, d_s2, d_ro2);
    LaunchInklingSinkProj(d_qin, d_sw, n, q_heads, hidden, d_s2, nullptr);
    HIP_OK(hipDeviceSynchronize());
    std::vector<uint32_t> s1(size_t(n) * q_heads), s2(size_t(n) * q_heads);
    HIP_OK(hipMemcpy(s1.data(), d_s1, s1.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(s2.data(), d_s2, s2.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    Require(s1 == s2, "InklingSinkProj 0-ULP mismatch");
    auto same = [&](const float* x, const float* y, int width) {
      std::vector<uint32_t> ref(size_t(n) * q_heads * width), actual(ref.size());
      HIP_OK(hipMemcpy(ref.data(), x, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(actual.data(), y, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
      return ref == actual;
    };
    Require(same(d_q1, d_q2, hd) && same(d_ro1, d_ro2, d_rel), "compact Q/Rel clip 0-ULP mismatch");
    ReferenceRelativeClip<<<dim3(q_heads, n), 256>>>(dev_rel, d_rs, d_rel, 0.01f, d_ro1);
    HIP_OK(hipGetLastError());
    Require(same(d_ro1, d_ro2, d_rel), "relative norm differs from the 256-lane reference");
  }
  for (float* p : {d_qin, d_sw, d_q1, d_q2, dev_rel, d_qs, d_rs, d_rp, d_ro1, d_ro2, d_s1, d_s2}) HIP_OK(hipFree(p));
  std::printf("PASS: InklingSinkProj 0-ULP bit-exact parity (q=24, hidden=2304, n=1..131)\n");
}

static void TestMsgGateDownMultiRankBitExact() {
  constexpr int d = 2304, max_rank = 64, branches = 3, kMaxN = 128;
  const size_t max_row_s = GateRowStride(d, max_rank);
  std::mt19937 rng(0x51928u);
  std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
  std::vector<float> h_out(size_t(kMaxN) * d);
  std::vector<uint16_t> h_w(size_t(max_rank) * 2 * d);
  for (float& v : h_out) v = dist(rng);
  for (uint16_t& w : h_w) {
    float f = dist(rng);
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    w = uint16_t(bits >> 16);
  }
  float *d_out = nullptr, *d_s1 = nullptr, *d_s2 = nullptr;
  uint16_t* d_w = nullptr;
  HIP_OK(hipMalloc(&d_out, h_out.size() * sizeof(float)));
  HIP_OK(hipMalloc(&d_s1, size_t(branches) * kMaxN * max_row_s * sizeof(float)));
  HIP_OK(hipMalloc(&d_s2, size_t(branches) * kMaxN * max_row_s * sizeof(float)));
  HIP_OK(hipMalloc(&d_w, h_w.size() * sizeof(uint16_t)));
  HIP_OK(hipMemcpy(d_out, h_out.data(), h_out.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

  for (int rank : {61, 63, 64}) {
    const size_t row_s = GateRowStride(d, rank);
    std::vector<float> h_sc(size_t(branches) * kMaxN * row_s, 0.0f);
    for (int b = 0; b < branches; ++b) {
      for (int t = 0; t < kMaxN; ++t) {
        float* rp = h_sc.data() + (size_t(b) * kMaxN + t) * row_s;
        for (int i = 0; i < d; ++i) rp[i] = dist(rng);
        rp[d] = 0.73f + 0.01f * float(t % 7);
        rp[d + 1] = 0.61f + 0.02f * float(b);
      }
    }
    for (int n : {16, 65, 128}) {
      const size_t elems = size_t(branches) * n * row_s;
      HIP_OK(hipMemcpy(d_s1, h_sc.data(), elems * sizeof(float), hipMemcpyHostToDevice));
      HIP_OK(hipMemcpy(d_s2, h_sc.data(), elems * sizeof(float), hipMemcpyHostToDevice));
      InklingAttnPrepParams p1{}, p2{};
      p1.n_tokens = p2.n_tokens = n;
      p1.hidden = p2.hidden = d;
      p1.rank = p2.rank = rank;
      p1.scratch = d_s1;
      p2.scratch = d_s2;
      for (int b = 0; b < branches; ++b) {
        p1.out[b] = p2.out[b] = d_out;
        p1.ctrl[b].down = p2.ctrl[b].down = DevicePrepMatrix{d_w, PrepType::kBf16};
      }
      const int tiles = (n + 7) / 8;
      InklingMsgGateDownFastBf16Kernel<8, false><<<dim3(rank, branches, tiles), 128>>>(p1);
      InklingMsgGateDownMultiRankBf16Kernel<8, 4, false><<<dim3((rank + 3) / 4, branches, tiles), 128>>>(p2);
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint32_t> z1(elems), z2(elems);
      HIP_OK(hipMemcpy(z1.data(), d_s1, elems * sizeof(uint32_t), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(z2.data(), d_s2, elems * sizeof(uint32_t), hipMemcpyDeviceToHost));
      Require(z1 == z2, "InklingMsgGateDownMultiRank 0-ULP mismatch");
    }
  }
  HIP_OK(hipFree(d_out));
  HIP_OK(hipFree(d_s1));
  HIP_OK(hipFree(d_s2));
  HIP_OK(hipFree(d_w));
  std::printf("PASS: InklingMsgGateDownMultiRank 0-ULP bit-exact parity (d=2304, rank=61,63,64, n=16..128)\n");
}

// Serial reference of the four-wave rank split: one thread per column, partial sum r % 4, then the same tree.
__global__ void __launch_bounds__(256) MsgGateApplyReferenceKernel(InklingAttnPrepParams p) {
  const int b = blockIdx.y, t = blockIdx.x, d = p.hidden;
  const auto* f = static_cast<const uint16_t*>(p.ctrl[b].forget.data);
  const auto* g = static_cast<const uint16_t*>(p.ctrl[b].gain.data);
  const float* row = GateRow(p, b, t);
  for (int c = threadIdx.x; c < d; c += 256) {
    float fs[4] = {}, gs[4] = {};
    for (int r = 0; r < p.rank; ++r) {
      fs[r & 3] += UnpackBf16Half(f[size_t(r) * d + c], 0) * row[d + 2 + r];
      gs[r & 3] += UnpackBf16Half(g[size_t(r) * d + c], 0) * row[d + 2 + r];
    }
    float* h = p.out[b] + size_t(t) * d + c;
    *h = (1.0f - tanhf((fs[0] + fs[1]) + (fs[2] + fs[3]))) * *h + tanhf((gs[0] + gs[1]) + (gs[2] + gs[3])) * row[c];
  }
}

static void TestMsgGateApplyBitExact() {
  constexpr int d = 2304, max_rank = 64, branches = 3, max_n = 20;
  std::mt19937 rng(0x7a11u);
  std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
  DeviceArena arena(32 << 20);
  auto floats = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  auto bf16 = [&](size_t n) {
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) x = uint16_t(std::bit_cast<uint32_t>(dist(rng)) >> 16);
    return arena.UploadVector(v);
  };
  const auto host = floats(size_t(branches) * max_n * d);
  float* ref = arena.UploadVector(host);
  float* got = arena.UploadVector(host);
  float* scratch = arena.UploadVector(floats(size_t(branches) * max_n * GateRowStride(d, max_rank)));
  const uint16_t* forget = bf16(size_t(max_rank) * d);
  const uint16_t* gain = bf16(size_t(max_rank) * d);
  for (int rank : {2, 61, 63, 64}) for (int n : {1, 5, 8, max_n}) {
    HIP_OK(hipMemcpy(ref, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(got, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
    InklingAttnPrepParams p{};
    p.n_tokens = n;
    p.hidden = d;
    p.rank = rank;
    p.scratch = scratch;
    for (int b = 0; b < branches; ++b) {
      p.out[b] = ref + size_t(b) * max_n * d;
      p.ctrl[b].forget = DevicePrepMatrix{forget, PrepType::kBf16};
      p.ctrl[b].gain = DevicePrepMatrix{gain, PrepType::kBf16};
    }
    MsgGateApplyReferenceKernel<<<dim3(n, branches), 256>>>(p);
    for (int b = 0; b < branches; ++b) p.out[b] = got + size_t(b) * max_n * d;
    if (n == 1) InklingMsgGateApplyFastBf16Kernel<1, true><<<dim3(d / 64, branches, 1), 128>>>(p);
    else if (n <= 8) InklingMsgGateApplyFastBf16Kernel<8, true><<<dim3(d / 64, branches, 1), 128>>>(p);
    else InklingMsgGateApplyFastBf16Kernel<8, false><<<dim3(d / 64, branches, (n + 7) / 8), 128>>>(p);
    HIP_OK(hipGetLastError());
    std::vector<uint32_t> a(host.size()), c(host.size());
    HIP_OK(hipMemcpy(a.data(), ref, a.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(c.data(), got, c.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    Require(a == c, "InklingMsgGateApplyFast 0-ULP mismatch");
  }
  std::printf("PASS: InklingMsgGateApplyFast 0-ULP bit-exact parity (d=2304, rank=2,61,63,64, n=1..20)\n");
}

static void TestFusedGateDispatch() {
  InklingAttnPrepParams p{};
  p.hidden = kInkling2Mini.hidden;
  p.rank = kInkling2Mini.loop_gate_rank;
  p.phys = 6;
  p.n_blocks = p.n_prev_blocks = p.has_msg = 1;
  for (auto& c : p.ctrl) c.down.type = c.gain.type = c.forget.type = PrepType::kBf16;
  for (int n = 1; n <= 8; ++n) {
    p.n_tokens = n;
    const bool expected = (n == 1 || n == 4) && !crucible::NumericsExact();
    Require(UseFusedMiniGate(p) == expected, "Mini gate dispatch");
  }
  p.n_tokens = 4;
  p.n_prev_blocks = 0;
  Require(!UseFusedMiniGate(p), "different source count must use the original gate");
  p.n_prev_blocks = 1;
  --p.rank;
  Require(!UseFusedMiniGate(p), "different rank must use the original gate");
  ++p.rank;
  p.ctrl[2].forget.type = PrepType::kF16;
  Require(!UseFusedMiniGate(p), "mixed weight type must use the original gate");
  p.mlp = true;
  p.n_prev_blocks = p.phys = 0;
  Require(UseFusedMiniGate(p) == !crucible::NumericsExact(), "MLP uses only the first controller");
  p.n_tokens = 9;
  Require(!UseFusedMiniGate(p), "prefill gate fallback");
  p.n_tokens = 1;
  p.n_blocks = 4;
  Require(!UseFusedMiniGate(p), "fifth source gate fallback");
  p.n_blocks = 3;
  p.has_msg = 0;
  Require(!UseFusedMiniGate(p), "prep without a message must skip fusion");
}

// Compare before normalization. A change to the mix can survive many BF16
// rounds before it changes a decoded token. Seed 10 exercises a three-source mix.
static void TestMiniMix(InklingAttnPrepParams ref, InklingAttnPrepParams got) {
  constexpr int d = kInkling2Mini.hidden;
  std::vector<float> samples(17 * d);
  DeviceArena arena(samples.size() * sizeof(float));
  auto* data = reinterpret_cast<float*>(arena.AllocBytes(samples.size() * sizeof(float)));
  std::vector<uint32_t> expected(4 * d), actual(4 * d);
  for (int n : {1, 4}) {
    for (int seed = 1; seed <= 32; ++seed) {
      std::mt19937 rng(seed);
      std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      const float query_scale = seed % 8 ? float(seed % 8) : 0.01f;
      for (int j = 0; j < (4 * n + 1) * d; ++j) {
        const float scale = j < 3 * n * d ? 0.5f : j < 4 * n * d ? 1.0f : query_scale;
        samples[j] = dist(rng) * scale;
      }
      HIP_OK(hipMemcpy(data, samples.data(), samples.size() * sizeof(float), hipMemcpyHostToDevice));
      for (auto* p : {&ref, &got}) {
        p->n_tokens = n;
        p->n_blocks = seed % 3 + 1;
        p->mlp = 1;
        p->blocks = data;
        p->h_in = data + 3 * n * d;
        p->attn_query = data + 4 * n * d;
      }
      InklingAttnPrepKernel<<<n, 256, d * sizeof(float)>>>(ref);
      if (n == 1) InklingMiniGatePrepKernel<true><<<16, 512>>>(got);
      else InklingMiniGatePrepKernel<false><<<dim3(1, n), 512>>>(got);
      HIP_OK(hipGetLastError());
      HIP_OK(hipMemcpy(expected.data(), ref.out[0], n * d * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(actual.data(), got.out[0], n * d * sizeof(float), hipMemcpyDeviceToHost));
      if (actual != expected) {
        std::fprintf(stderr, "gate mix: seed=%d n=%d blocks=%d\n", seed, n, ref.n_blocks);
        throw std::runtime_error("gate mix differs from the split kernel");
      }
    }
  }
}

static void TestFusedGateBitExact() {
  constexpr int d = kInkling2Mini.hidden, rank = kInkling2Mini.loop_gate_rank;
  constexpr size_t row = GateRowStride(d, rank), max_size = 8 * d;
  DeviceArena arena(12 << 20);
  std::mt19937 rng(0x15831u);
  std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
  auto floats = [&](size_t n) {
    std::vector<float> data(n);
    for (auto& v : data) v = dist(rng);
    return arena.UploadVector(data);
  };
  auto weights = [&](size_t n) {
    std::vector<uint16_t> data(n);
    for (auto& v : data) v = crucible::EmbedF32ToBf16Rne(dist(rng) * 0.05f);
    return DevicePrepMatrix{arena.UploadVector(data), PrepType::kBf16};
  };
  InklingAttnPrepParams ref{};
  ref.hidden = d;
  ref.rank = rank;
  ref.has_msg = 1;
  ref.eps = kInkling2Mini.rms_norm_eps;
  ref.h_in = floats(max_size);
  ref.blocks = floats(3 * max_size);
  ref.prev_h = floats(max_size);
  ref.prev_blocks = floats(max_size);
  ref.attn_query = floats(3 * d);
  ref.msg_queries = floats(4 * d);
  for (int b = 0; b < 3; ++b) {
    ref.ctrl[b] = {weights(2 * d * rank), weights(d * rank), weights(d * rank)};
    ref.norm[b] = floats(d);
  }
  auto got = ref;
  for (auto* p : {&ref, &got}) {
    p->scratch = floats(3 * 8 * row);
    p->block_write_dst = floats(max_size);
    p->msg_mlp_out = floats(max_size);
    for (auto& out : p->out) out = floats(max_size);
  }
  TestMiniMix(ref, got);
  auto compare = [&](const float* a, const float* b, size_t count, const char* msg) {
    std::vector<uint32_t> expected(count), result(count);
    HIP_OK(hipMemcpy(expected.data(), a, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(result.data(), b, count * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
      if (expected[i] == result[i]) continue;
      std::fprintf(stderr, "%s[%zu], n=%d blocks=%d mlp=%d bf16=%d: expected %08x, got %08x\n",
                   msg, i, ref.n_tokens, ref.n_blocks, ref.mlp, ref.bf16_act, expected[i], result[i]);
      throw std::runtime_error(msg);
    }
  };
  for (int n : {1, 4, 8}) for (int blocks : {1, 2, 3}) for (bool bf16 : {false, true}) {
    for (bool mlp : {false, true}) {
      for (auto* p : {&ref, &got}) {
        p->n_tokens = n;
        p->mlp = mlp;
        p->n_blocks = blocks;
        p->n_prev_blocks = mlp ? 0 : 1;
        p->phys = mlp ? 0 : 6;
        p->is_full = !mlp && blocks == 3;
        p->is_boundary = !mlp && blocks == 1;
        p->bf16_act = bf16;
      }
      const int gates = mlp ? 1 : 3;
      InklingAttnPrepKernel<<<dim3(n, mlp ? 1 : 4), 256, (mlp ? 1 : 2) * d * sizeof(float)>>>(ref);
      HIP_OK(hipGetLastError());
      if (n == 1) LaunchMessageGate<1>(ref, gates, nullptr);
      else if (n == 4) LaunchMessageGate<4>(ref, gates, nullptr);
      else LaunchMessageGate<8>(ref, gates, nullptr);
      InklingGateNormKernel<<<dim3(n, gates), 256>>>(ref);
      HIP_OK(hipGetLastError());
      if (blocks == 2 && bf16) {
        // Poison the completion word between replays. A stale count would skip normalization.
        hipStream_t stream = nullptr;
        HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hipGraphExec_t exec = nullptr;
        {
          crucible::HipGraphCapture capture(stream);
          LaunchInklingAttnPrep(got, stream);
          HIP_OK(crucible::InstantiateGraph(&exec, capture.Finish()));
        }
        for (int pass = 0; pass < 3; ++pass) {
          HIP_OK(hipMemsetAsync(got.scratch, 0xff, 3 * n * row * sizeof(float), stream));
          HIP_OK(hipGraphLaunch(exec, stream));
          HIP_OK(hipStreamSynchronize(stream));
          for (int b = 0; b < gates; ++b) compare(ref.out[b], got.out[b], n * d, "gate replay");
        }
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipStreamDestroy(stream));
      } else {
        LaunchInklingAttnPrep(got, nullptr);
      }
      if (ref.is_boundary) compare(ref.block_write_dst, got.block_write_dst, n * d, "gate boundary");
      compare(ref.msg_mlp_out, got.msg_mlp_out, n * d, "MLP message");
      for (int b = 0; b < gates; ++b) {
        for (int t = 0; t < n; ++t) {
          const size_t offset = (b * n + t) * row;
          compare(ref.scratch + offset, got.scratch + offset, d + 2 + rank, "gate message, inverses or down");
        }
        compare(ref.out[b], got.out[b], n * d, "gate output");
      }
    }
  }
  std::puts("PASS: Mini gate and split reference match bit for bit");
}

int main() {
  TestFusedGateDispatch();
  TestFusedGateBitExact();
  TestSinkProjBitExact();
  TestMsgGateDownMultiRankBitExact();
  TestMsgGateApplyBitExact();
  TestSplitKv();
  TestHostIndexMath();
  TestRelOut();
  TestFlashAttention();
  std::puts("ALL INKLING2 FLASH ATTENTION TESTS PASSED");
  return 0;
}
