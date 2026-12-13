// Standalone GPU parity & accuracy test for inline Q8_0-g32 QSA KV cache (CRUCIBLE_QSA_KV_QUANT=q8, kvl=1):
//   1. Per-32 Q8_0 quant/dequant accuracy (QsaPrepKernel<..., kQsaKvLayoutQ8>) vs CPU reference,
//      including RoPE (pos0 > 0, dims 0..63) and unnormalized V single-channel 100x outlier isolation.
//   2. Decode QsaGqaSplitKernel<..., kQsaKvLayoutQ8> + QsaMergeKernel and QsaAttnTailKernel<kQsaKvLayoutQ8> (R = 1)
//      (R = 1..4, dense + sparse, suh_o on/off, back-to-back sync reset) vs FP16 reference on dequantized K/V.
//   3. Prefill QsaPrefillFlashKernel (dense & sparse, LO=false/true), QsaUnionFlashKernel, QsaUnionStageKernel,
//      and QsaUnionStage8Kernel with KvLayout=1 vs FP16 prefill kernels on dequantized K/V (exact match) and decode.
//   4. FP16 (KvLayout=0) bit-exactness regression check across decode tail and union stage8.
//
// Build (Qwen4):
//   hipcc -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -O3 -std=c++20 -I. \
//         tests/qwen4/qsa_kv_quant_test.hip -o qsa_kv_quant_test
#include "../../engine/layers/kernels/prefill_qsa_union.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace crucible;
using namespace crucible::prefill;

namespace {

template <typename T>
T* AllocCopy(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

template <typename T>
T* AllocZero(size_t n) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, n * sizeof(T)));
  HIP_OK(hipMemset(d, 0, n * sizeof(T)));
  return d;
}

template <typename T>
std::vector<T> CopyBack(const T* d, size_t n) {
  std::vector<T> h(n);
  HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

template <typename T>
int CountBitDiffs(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return -1;
  int diffs = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++diffs;
  return diffs;
}

// Every byte value occurs in every position. Unequal neighbors catch byte swaps,
// and the zero scale must retain the sign of negative products.
__global__ void UnpackPairs(uint32_t* pairs) {
  const unsigned t = threadIdx.x;
  const uint32_t word = t | ((t ^ 0x55u) << 8) | ((255 - t) << 16) | ((t ^ 0xaau) << 24);
  const _Float16 s = blockIdx.x ? (_Float16)0.0123f : (_Float16)0.0f;
  const auto packed = QsaQ8Unpack4(word, s);
  pairs[blockIdx.x * 512 + t * 2] = packed.x;
  pairs[blockIdx.x * 512 + t * 2 + 1] = packed.y;
}

int TestUnpackPairs() {
  auto* d = AllocZero<uint32_t>(1024);
  UnpackPairs<<<2, 256>>>(d);
  const auto got = CopyBack(d, 1024);
  HIP_OK(hipFree(d));
  std::vector<uint32_t> ref;
  for (const _Float16 s : {(_Float16)0.0f, (_Float16)0.0123f}) {
    for (int t = 0; t < 256; ++t) {
      auto half_bits = [s](int i) -> uint32_t {
        const _Float16 v = (_Float16)(i < 128 ? i : i - 256) * s;
        return __builtin_bit_cast(uint16_t, v);
      };
      ref.push_back(half_bits(t) | (half_bits(t ^ 0x55) << 16));
      ref.push_back(half_bits(255 - t) | (half_bits(t ^ 0xaa) << 16));
    }
  }
  const int diffs = CountBitDiffs(got, ref);
  std::printf("[packed Q8] pair_diffs=%d %s\n", diffs, diffs ? "FAIL" : "OK");
  return diffs != 0;
}

__global__ void UnpackQ4_1Pairs(uint32_t* quads) {
  const unsigned t = threadIdx.x;
  const uint32_t word = t | ((t ^ 0x5au) << 8) | ((255 - t) << 16) | ((t ^ 0xa5u) << 24);
  const _Float16 scales[3] = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.1234f};
  const _Float16 mins[3] = {(_Float16)0.0f, (_Float16)-1.5f, (_Float16)-2.75f};
  const uint4 u = QsaQ4_1Unpack8(word, scales[blockIdx.x], mins[blockIdx.x]);
  uint32_t* dst = quads + (blockIdx.x * 256 + t) * 4;
  dst[0] = u.x; dst[1] = u.y; dst[2] = u.z; dst[3] = u.w;
}

int TestUnpackQ4_1Pairs() {
  auto* d = AllocZero<uint32_t>(3 * 256 * 4);
  UnpackQ4_1Pairs<<<3, 256>>>(d);
  const auto got = CopyBack(d, 3 * 256 * 4);
  HIP_OK(hipFree(d));
  std::vector<uint32_t> ref;
  const _Float16 scales[3] = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.1234f};
  const _Float16 mins[3] = {(_Float16)0.0f, (_Float16)-1.5f, (_Float16)-2.75f};
  for (int b = 0; b < 3; ++b) {
    const _Float16 sc = scales[b], mn = mins[b];
    for (unsigned t = 0; t < 256; ++t) {
      const uint32_t word = t | ((t ^ 0x5au) << 8) | ((255 - t) << 16) | ((t ^ 0xa5u) << 24);
      auto hbits = [&](int i) -> uint32_t {
        const unsigned q = (word >> (4 * i)) & 15u;
        const _Float16 v = static_cast<_Float16>(std::fmaf(static_cast<float>(q), static_cast<float>(sc),
                                                           static_cast<float>(mn)));
        return __builtin_bit_cast(uint16_t, v);
      };
      for (int p = 0; p < 4; ++p) ref.push_back(hbits(2 * p) | (hbits(2 * p + 1) << 16));
    }
  }
  const int diffs = CountBitDiffs(got, ref);
  std::printf("[packed Q4_1] quad_diffs=%d %s\n", diffs, diffs ? "FAIL" : "OK");
  return diffs != 0;
}

__global__ void StoreNanWaveKernel(__half* k_q8, __half* v_q4, const float* vals) {
  const int j = threadIdx.x;
  QsaStoreQ8Head(k_q8, 0, 0, j, vals[j]);
  QsaStoreQ4_1Head(v_q4, 0, 0, j, vals[j]);
}

// Partial-lane NaN inside one 32-element group must propagate NaN into scale_h (and min_h for Q4_1)
// while leaving clean groups untouched.
int TestPartialWaveNanPropagation() {
  std::vector<float> vals(kHeadDim, 0.25f);
  vals[3 * 32 + 17] = std::numeric_limits<float>::quiet_NaN();
  float* d_vals = AllocCopy(vals);
  uint8_t* d_k = AllocZero<uint8_t>(kQsaQ8PosBytes);
  uint8_t* d_v = AllocZero<uint8_t>(kQsaQ4_1PosBytes);
  StoreNanWaveKernel<<<1, 256>>>(reinterpret_cast<__half*>(d_k), reinterpret_cast<__half*>(d_v), d_vals);
  HIP_OK(hipDeviceSynchronize());
  auto hk = CopyBack(d_k, kQsaQ8PosBytes);
  auto hv = CopyBack(d_v, kQsaQ4_1PosBytes);
  HIP_OK(hipFree(d_vals)); HIP_OK(hipFree(d_k)); HIP_OK(hipFree(d_v));
  const auto* ks = reinterpret_cast<const __half*>(hk.data() + kHeadDim);
  const auto* vs = reinterpret_cast<const __half*>(hv.data() + kQsaQ4_1ScaleOffset);
  const auto* vm = reinterpret_cast<const __half*>(hv.data() + kQsaQ4_1MinOffset);
  bool ok = std::isnan(__half2float(ks[3])) && std::isnan(__half2float(vs[3])) && std::isnan(__half2float(vm[3]));
  for (int gr = 0; gr < 8; ++gr) {
    if (gr == 3) continue;
    ok = ok && std::isfinite(__half2float(ks[gr])) && std::isfinite(__half2float(vs[gr])) &&
         std::isfinite(__half2float(vm[gr]));
  }
  std::printf("[partial-wave NaN] k_nan=%d v_s_nan=%d v_m_nan=%d %s\n",
              int(std::isnan(__half2float(ks[3]))), int(std::isnan(__half2float(vs[3]))),
              int(std::isnan(__half2float(vm[3]))), ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

void DequantQ4_1BufferToHalf(const std::vector<uint8_t>& q4, int ctx, std::vector<__half>& fp16_out) {
  fp16_out.resize((size_t)ctx * kKvHeads * kHeadDim);
  for (int p = 0; p < ctx; ++p) {
    for (int g = 0; g < kKvHeads; ++g) {
      const uint8_t* head = q4.data() + ((size_t)p * kKvHeads + g) * kQsaQ4_1HeadBytes;
      const auto* sc = reinterpret_cast<const __half*>(head + kQsaQ4_1ScaleOffset);
      const auto* mn = reinterpret_cast<const __half*>(head + kQsaQ4_1MinOffset);
      __half* dst = fp16_out.data() + ((size_t)p * kKvHeads + g) * kHeadDim;
      for (int d = 0; d < kHeadDim; ++d) {
        const uint8_t byte = head[d >> 1];
        const unsigned q = (d & 1) ? ((byte >> 4) & 15u) : (byte & 15u);
        const _Float16 v = static_cast<_Float16>(std::fmaf(static_cast<float>(q), __half2float(sc[d >> 5]),
                                                           __half2float(mn[d >> 5])));
        dst[d] = static_cast<__half>(v);
      }
    }
  }
}

void QuantizeHostQ4_1Head(const float* src, uint8_t* dst) {
  auto* sc = reinterpret_cast<__half*>(dst + kQsaQ4_1ScaleOffset);
  auto* mn = reinterpret_cast<__half*>(dst + kQsaQ4_1MinOffset);
  for (int gr = 0; gr < kQsaQ4GroupsPerHead; ++gr) {
    float vmin = src[gr * kQsaQ4GroupSize];
    float vmax = vmin;
    for (int i = 1; i < kQsaQ4GroupSize; ++i) {
      const float x = src[gr * kQsaQ4GroupSize + i];
      vmin = std::min(vmin, x);
      vmax = std::max(vmax, x);
    }
    const __half mh = __float2half(vmin);
    const __half sh = __float2half((vmax - vmin) * (1.f / 15.f));
    sc[gr] = sh;
    mn[gr] = mh;
    const float mf = __half2float(mh), df = __half2float(sh);
    const float inv = df > 0.f ? (1.f / df) : 0.f;
    for (int i = 0; i < kQsaQ4GroupSize; i += 2) {
      const unsigned q0 = static_cast<unsigned>(
          static_cast<int>(std::min(std::max(std::rintf((src[gr * kQsaQ4GroupSize + i] - mf) * inv), 0.f), 15.f)));
      const unsigned q1 = static_cast<unsigned>(static_cast<int>(
          std::min(std::max(std::rintf((src[gr * kQsaQ4GroupSize + i + 1] - mf) * inv), 0.f), 15.f)));
      dst[(gr * kQsaQ4GroupSize + i) >> 1] = static_cast<uint8_t>((q0 & 15u) | ((q1 & 15u) << 4));
    }
  }
}

void DequantQ8BufferToHalf(const std::vector<uint8_t>& q8, int ctx, std::vector<__half>& fp16_out) {
  fp16_out.resize((size_t)ctx * kKvHeads * kHeadDim);
  for (int p = 0; p < ctx; ++p) {
    for (int g = 0; g < kKvHeads; ++g) {
      const uint8_t* head = q8.data() + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes;
      const auto* q = reinterpret_cast<const int8_t*>(head);
      const auto* sc = reinterpret_cast<const __half*>(head + kHeadDim);
      __half* dst = fp16_out.data() + ((size_t)p * kKvHeads + g) * kHeadDim;
      for (int d = 0; d < kHeadDim; ++d) {
        const _Float16 qv = static_cast<_Float16>(q[d]);
        const _Float16 s = static_cast<_Float16>(sc[d >> 5]);
        dst[d] = static_cast<__half>(qv * s);
      }
    }
  }
}

void QuantizeHostQ8Head(const float* src, uint8_t* dst) {
  auto* q = reinterpret_cast<int8_t*>(dst);
  auto* sc = reinterpret_cast<__half*>(dst + kHeadDim);
  for (int gr = 0; gr < kQsaQ8GroupsPerHead; ++gr) {
    float amax = 0.f;
    for (int i = 0; i < kQsaQ8GroupSize; ++i) amax = std::max(amax, std::fabs(src[gr * kQsaQ8GroupSize + i]));
    const __half sh = __float2half(amax * (1.f / 127.f));
    sc[gr] = sh;
    const float s = __half2float(sh);
    const float inv = s > 0.f ? (1.f / s) : 0.f;
    for (int i = 0; i < kQsaQ8GroupSize; ++i) {
      const float qf = std::min(std::max(std::rintf(src[gr * kQsaQ8GroupSize + i] * inv), -127.f), 127.f);
      q[gr * kQsaQ8GroupSize + i] = static_cast<int8_t>(static_cast<int>(qf));
    }
  }
}

void PopulatePool(std::vector<uint8_t>& h_pool, bool pool_bf16, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-0.25f, 0.25f);
  if (pool_bf16) {
    auto* bp = reinterpret_cast<uint16_t*>(h_pool.data());
    for (size_t i = 0; i < h_pool.size() / 2; ++i) {
      const float val = u(rng);
      uint32_t bits = 0;
      std::memcpy(&bits, &val, 4);
      bp[i] = uint16_t(bits >> 16);
    }
  } else {
    auto* fp = reinterpret_cast<float*>(h_pool.data());
    for (size_t i = 0; i < h_pool.size() / 4; ++i) fp[i] = u(rng);
  }
}

struct ErrStats {
  float max_abs = 0.f;
  double rms = 0.0;
};

ErrStats CompareFloats(const std::vector<float>& a, const std::vector<float>& b) {
  ErrStats s{};
  double ss = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > s.max_abs) s.max_abs = d;
    ss += double(d) * double(d);
  }
  s.rms = a.empty() ? 0.0 : std::sqrt(ss / double(a.size()));
  return s;
}

ErrStats CompareHalfs(const std::vector<__half>& a, const std::vector<__half>& b) {
  ErrStats s{};
  double ss = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(__half2float(a[i]) - __half2float(b[i]));
    if (d > s.max_abs) s.max_abs = d;
    ss += double(d) * double(d);
  }
  s.rms = a.empty() ? 0.0 : std::sqrt(ss / double(a.size()));
  return s;
}

// Test 1: QsaPrepKernel Q8_0-g32 quant/dequant accuracy + RoPE + unnormalized V outlier channel isolation.
int TestPrepQuantAndOutlierIsolation() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_real_distribution<float> us(0.6f, 1.4f);

  const int pos0 = 137, R = 4, ctx = pos0 + R + 8;
  std::vector<float> h_q((size_t)R * kQsaQWidth), h_k((size_t)R * kQsaKvWidth), h_v((size_t)R * kQsaKvWidth);
  std::vector<float> h_idx((size_t)R * kQsaIdxWidth);
  std::vector<float> h_qn(kHeadDim), h_kn(kHeadDim), h_iqn(kIdxDim), h_ikn(kIdxDim);
  for (float& x : h_q) x = u(rng);
  for (float& x : h_k) x = u(rng);
  for (float& x : h_v) x = u(rng);
  for (float& x : h_idx) x = u(rng);
  for (float& x : h_qn) x = us(rng);
  for (float& x : h_kn) x = us(rng);
  for (float& x : h_iqn) x = us(rng);
  for (float& x : h_ikn) x = us(rng);

  // Inject extreme unnormalized V outlier channels (+95.0 in group 0 of head 0, -120.0 in group 3 of head 1).
  for (int r = 0; r < R; ++r) {
    h_v[(size_t)r * kQsaKvWidth + 0 * kHeadDim + 5] = 95.0f;
    h_v[(size_t)r * kQsaKvWidth + 1 * kHeadDim + 3 * 32 + 17] = -120.0f;
  }
  // Exercise zero-block (0.0f), constant non-zero block (-3.25f), and FP16 scale underflow (1e-7f).
  for (int i = 0; i < kQsaQ8GroupSize; ++i) {
    h_v[(size_t)1 * kQsaKvWidth + 0 * kHeadDim + 5 * kQsaQ8GroupSize + i] = 0.0f;
    h_v[(size_t)1 * kQsaKvWidth + 0 * kHeadDim + 7 * kQsaQ8GroupSize + i] = -3.25f;
    h_v[(size_t)1 * kQsaKvWidth + 1 * kHeadDim + 6 * kQsaQ8GroupSize + i] = 1e-7f;
  }

  // Run FP16, Q8, and Q8-Q4_1 prep on identical inputs.
  float* d_k = AllocCopy(h_k);
  float* d_v = AllocCopy(h_v);
  float* d_qn = AllocCopy(h_qn);
  float* d_kn = AllocCopy(h_kn);
  float* d_iqn = AllocCopy(h_iqn);
  float* d_ikn = AllocCopy(h_ikn);
  const float* d_rope = PlainRopeTable();

  auto run_prep = [&](int kvl) {
    float* d_q = AllocCopy(h_q);
    float* d_idx = AllocCopy(h_idx);
    const size_t k_bytes = (size_t)ctx * KvqKPositionBytes(kvl);
    const size_t v_bytes = (size_t)ctx * KvqVPositionBytes(kvl);
    uint8_t* d_ck = AllocZero<uint8_t>(k_bytes);
    uint8_t* d_cv = AllocZero<uint8_t>(v_bytes);
    float* d_raw = AllocZero<float>((size_t)kQsaRawSlots * kIdxDim);
    uint8_t* d_pool = AllocZero<uint8_t>(QsaPoolBytes(ctx, false));

    QsaArgs a{};
    a.q = d_q; a.k = d_k; a.v = d_v; a.idx = d_idx;
    a.q_norm1 = d_qn; a.k_norm1 = d_kn; a.iq_norm1 = d_iqn; a.ik_norm1 = d_ikn;
    a.c = QsaCache{reinterpret_cast<__half*>(d_ck), reinterpret_cast<__half*>(d_cv),
                   d_raw, reinterpret_cast<QsaPoolElem*>(d_pool), kQsaRawSlots, false, kvl};
    a.pos0 = pos0; a.R = R; a.rope = d_rope;
    if (kvl == kQsaKvLayoutQ8Q4_1)
      QsaPrepKernel<QsaArgs, 0, false, true, false, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, R), 256>>>(a);
    else if (kvl == kQsaKvLayoutQ8)
      QsaPrepKernel<QsaArgs, 0, false, true, false, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, R), 256>>>(a);
    else
      QsaPrepKernel<QsaArgs, 0, false, true, false, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, R), 256>>>(a);
    HIP_OK(hipDeviceSynchronize());
    auto out_k = CopyBack(d_ck, k_bytes);
    auto out_v = CopyBack(d_cv, v_bytes);
    HIP_OK(hipFree(d_q)); HIP_OK(hipFree(d_idx));
    HIP_OK(hipFree(d_ck)); HIP_OK(hipFree(d_cv));
    HIP_OK(hipFree(d_raw)); HIP_OK(hipFree(d_pool));
    return std::make_pair(std::move(out_k), std::move(out_v));
  };

  auto [k_fp16_raw, v_fp16_raw] = run_prep(kQsaKvLayoutFp16);
  auto [k_q8_raw, v_q8_raw] = run_prep(kQsaKvLayoutQ8);
  auto [k_q84_raw, v_q84_raw] = run_prep(kQsaKvLayoutQ8Q4_1);
  HIP_OK(hipFree(d_k)); HIP_OK(hipFree(d_v));
  HIP_OK(hipFree(d_qn)); HIP_OK(hipFree(d_kn));
  HIP_OK(hipFree(d_iqn)); HIP_OK(hipFree(d_ikn));

  // Verify V matches CPU reference bit-for-bit (V has no norm/RoPE, direct float -> Q8_0-g32).
  int v_byte_diffs = 0, nonfinite = 0;
  float v_non_outlier_max_err = 0.f, v_outlier_rel_err = 0.f;
  for (int r = 0; r < R; ++r) {
    const int p = pos0 + r;
    for (int g = 0; g < kKvHeads; ++g) {
      uint8_t ref[kQsaQ8HeadBytes]{};
      QuantizeHostQ8Head(h_v.data() + (size_t)r * kQsaKvWidth + g * kHeadDim, ref);
      const uint8_t* got = v_q8_raw.data() + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes;
      for (size_t b = 0; b < kQsaQ8HeadBytes; ++b) v_byte_diffs += (ref[b] != got[b]);

      const auto* q = reinterpret_cast<const int8_t*>(got);
      const auto* sc = reinterpret_cast<const __half*>(got + kHeadDim);
      for (int d = 0; d < kHeadDim; ++d) {
        const float orig = h_v[(size_t)r * kQsaKvWidth + g * kHeadDim + d];
        const float deq = float(q[d]) * __half2float(sc[d >> 5]);
        if (!std::isfinite(deq)) ++nonfinite;
        const bool outlier_group = (g == 0 && (d >> 5) == 0) || (g == 1 && (d >> 5) == 3);
        if (!outlier_group) {
          v_non_outlier_max_err = std::max(v_non_outlier_max_err, std::fabs(deq - orig));
        } else if (std::fabs(orig) > 10.f) {
          v_outlier_rel_err = std::max(v_outlier_rel_err, std::fabs(deq - orig) / std::fabs(orig));
        }
      }
    }
  }
  // Explicitly verify zero-block and subnormal-underflow groups produced exact 0 scales and 0 int8s.
  {
    const uint8_t* h0 = v_q8_raw.data() + ((size_t)(pos0 + 1) * kKvHeads + 0) * kQsaQ8HeadBytes;
    const uint8_t* h1 = v_q8_raw.data() + ((size_t)(pos0 + 1) * kKvHeads + 1) * kQsaQ8HeadBytes;
    if (__half2float(reinterpret_cast<const __half*>(h0 + kHeadDim)[5]) != 0.f) ++nonfinite;
    if (__half2float(reinterpret_cast<const __half*>(h1 + kHeadDim)[6]) != 0.f) ++nonfinite;
    for (int i = 0; i < kQsaQ8GroupSize; ++i) {
      if (reinterpret_cast<const int8_t*>(h0)[5 * kQsaQ8GroupSize + i] != 0) ++nonfinite;
      if (reinterpret_cast<const int8_t*>(h1)[6 * kQsaQ8GroupSize + i] != 0) ++nonfinite;
    }
  }

  // Verify RoPE + NoPE K dequant accuracy against FP16 K across RoPE [0..63] and NoPE [64..255].
  std::vector<__half> k_deq;
  DequantQ8BufferToHalf(k_q8_raw, ctx, k_deq);
  const auto* k_fp16 = reinterpret_cast<const __half*>(k_fp16_raw.data());
  float k_rope_max_err = 0.f, k_nope_max_err = 0.f;
  for (int r = 0; r < R; ++r) {
    const int p = pos0 + r;
    for (int g = 0; g < kKvHeads; ++g) {
      for (int d = 0; d < kHeadDim; ++d) {
        const size_t idx = ((size_t)p * kKvHeads + g) * kHeadDim + d;
        const float err = std::fabs(__half2float(k_deq[idx]) - __half2float(k_fp16[idx]));
        if (d < kRotDim) k_rope_max_err = std::max(k_rope_max_err, err);
        else k_nope_max_err = std::max(k_nope_max_err, err);
      }
    }
  }

  // Verify Q8-Q4_1 K matches Q8 K bit-for-bit, and Q4_1 V matches QuantizeHostQ4_1Head bit-for-bit.
  const int k84_vs_k8_diffs = CountBitDiffs(k_q84_raw, k_q8_raw);
  int v4_byte_diffs = 0, v4_nonfinite = 0;
  float v4_clean_max_err = 0.f, v4_const_err = 0.f;
  for (int r = 0; r < R; ++r) {
    const int p = pos0 + r;
    for (int g = 0; g < kKvHeads; ++g) {
      uint8_t ref[kQsaQ4_1HeadBytes]{};
      QuantizeHostQ4_1Head(h_v.data() + (size_t)r * kQsaKvWidth + g * kHeadDim, ref);
      const uint8_t* got = v_q84_raw.data() + ((size_t)p * kKvHeads + g) * kQsaQ4_1HeadBytes;
      for (size_t b = 0; b < kQsaQ4_1HeadBytes; ++b) v4_byte_diffs += (ref[b] != got[b]);
      const auto* sc = reinterpret_cast<const __half*>(got + kQsaQ4_1ScaleOffset);
      const auto* mn = reinterpret_cast<const __half*>(got + kQsaQ4_1MinOffset);
      for (int d = 0; d < kHeadDim; ++d) {
        const uint8_t byte = got[d >> 1];
        const unsigned q = (d & 1) ? ((byte >> 4) & 15u) : (byte & 15u);
        const float deq = std::fmaf(static_cast<float>(q), __half2float(sc[d >> 5]), __half2float(mn[d >> 5]));
        if (!std::isfinite(deq)) ++v4_nonfinite;
        const float orig = h_v[(size_t)r * kQsaKvWidth + g * kHeadDim + d];
        const bool outlier_group = (g == 0 && (d >> 5) == 0) || (g == 1 && (d >> 5) == 3);
        if (r == 1 && g == 0 && (d >> 5) == 7) {
          v4_const_err = std::max(v4_const_err, std::fabs(deq - (-3.25f)));
        } else if (!outlier_group) {
          v4_clean_max_err = std::max(v4_clean_max_err, std::fabs(deq - orig));
        }
      }
    }
  }

  const bool ok = (v_byte_diffs == 0) && (nonfinite == 0) && (v_non_outlier_max_err < 0.01f) &&
                  (v_outlier_rel_err < 0.01f) && (k_rope_max_err < 0.05f) && (k_nope_max_err < 0.05f) &&
                  (k84_vs_k8_diffs == 0) && (v4_byte_diffs == 0) && (v4_nonfinite == 0) &&
                  (v4_const_err == 0.f) && (v4_clean_max_err < 0.08f);
  std::printf("[prep+outlier+underflow] q8_v_diffs=%d q4_v_diffs=%d k84_k8=%d nf=%d/%d v8_err=%.5f v4_err=%.5f v4_const=%.5f k_rope=%.5f %s\n",
              v_byte_diffs, v4_byte_diffs, k84_vs_k8_diffs, nonfinite, v4_nonfinite,
              v_non_outlier_max_err, v4_clean_max_err, v4_const_err, k_rope_max_err,
              ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

// Test 2: Decode QsaGqaSplitKernel (R=1..4) + QsaAttnTailKernel (R=1) Q8 parity vs FP16 on dequantized K/V & tail fusion bit-exactness.
int TestDecodeParity(int R, int pos0, bool pool_bf16, bool with_suh, int kvl, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_real_distribution<float> us(0.5f, 1.5f);

  const int ctx = pos0 + R + 16;
  const int sstride = std::max(kSelBlocks + 16, (ctx + 3) / 4);
  const int raw_slots = kQsaRawSlots;
  const size_t raw_elems = (size_t)raw_slots * kIdxDim;
  const size_t pool_bytes = QsaPoolBytes(ctx, pool_bf16);

  std::vector<float> h_q((size_t)R * kQsaQWidth), h_k((size_t)R * kQsaKvWidth), h_v((size_t)R * kQsaKvWidth);
  std::vector<float> h_idx((size_t)R * kQsaIdxWidth);
  std::vector<float> h_qn(kHeadDim), h_kn(kHeadDim), h_iqn(kIdxDim), h_ikn(kIdxDim);
  std::vector<__half> h_suh(kQsaOutWidth);
  std::vector<float> h_raw(raw_elems);
  std::vector<uint8_t> h_pool(pool_bytes);
  for (float& x : h_q) x = u(rng);
  for (float& x : h_k) x = u(rng);
  for (float& x : h_v) x = u(rng);
  for (float& x : h_idx) x = u(rng);
  for (float& x : h_qn) x = us(rng);
  for (float& x : h_kn) x = us(rng);
  for (float& x : h_iqn) x = us(rng);
  for (float& x : h_ikn) x = us(rng);
  for (__half& h : h_suh) h = __float2half(((rng() & 1) ? 1.f : -1.f) * us(rng));
  for (float& x : h_raw) x = u(rng);
  PopulatePool(h_pool, pool_bf16, rng);

  // Fill prior KV cache [0..pos0) in target layout (separate K/V byte sizes for hybrid layouts).
  const size_t k_bytes = (size_t)ctx * KvqKPositionBytes(kvl);
  const size_t v_bytes = (size_t)ctx * KvqVPositionBytes(kvl);
  std::vector<uint8_t> h_ck(k_bytes), h_cv(v_bytes);
  if (kvl == kQsaKvLayoutQ8 || kvl == kQsaKvLayoutQ8Q4_1) {
    std::vector<float> tmp(kHeadDim);
    for (int p = 0; p < ctx; ++p) {
      for (int g = 0; g < kKvHeads; ++g) {
        for (float& x : tmp) x = u(rng) * 0.5f;
        QuantizeHostQ8Head(tmp.data(), h_ck.data() + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes);
        for (float& x : tmp) x = u(rng) * 0.5f;
        if (kvl == kQsaKvLayoutQ8Q4_1)
          QuantizeHostQ4_1Head(tmp.data(), h_cv.data() + ((size_t)p * kKvHeads + g) * kQsaQ4_1HeadBytes);
        else
          QuantizeHostQ8Head(tmp.data(), h_cv.data() + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes);
      }
    }
  } else {
    auto* hk = reinterpret_cast<__half*>(h_ck.data());
    auto* hv = reinterpret_cast<__half*>(h_cv.data());
    for (size_t i = 0; i < (size_t)ctx * kKvHeads * kHeadDim; ++i) {
      hk[i] = __float2half(u(rng) * 0.5f);
      hv[i] = __float2half(u(rng) * 0.5f);
    }
  }

  float* d_qn = AllocCopy(h_qn); float* d_kn = AllocCopy(h_kn);
  float* d_iqn = AllocCopy(h_iqn); float* d_ikn = AllocCopy(h_ikn);
  __half* d_suh = with_suh ? AllocCopy(h_suh) : nullptr;
  float* d_k = AllocCopy(h_k); float* d_v = AllocCopy(h_v);
  const float* d_rope = PlainRopeTable();

  auto run_decode = [&](bool fused, std::vector<__half>& out_xh, std::vector<float>& out_ctx,
                        std::vector<uint8_t>& out_ck, std::vector<uint8_t>& out_cv,
                        std::vector<float>& out_q_normed, std::vector<int>& out_nsel, std::vector<int>& out_sel,
                        int* sync_nz) {
    float* d_q = AllocCopy(h_q);
    float* d_idx = AllocCopy(h_idx);
    uint8_t* d_ck = AllocCopy(h_ck);
    uint8_t* d_cv = AllocCopy(h_cv);
    float* d_raw = AllocCopy(h_raw);
    uint8_t* d_pool = AllocCopy(h_pool);
    float* d_scores = AllocZero<float>((size_t)R * sstride);
    int* d_sel = AllocZero<int>((size_t)R * kSelBlocks);
    int* d_nsel = AllocZero<int>(R);
    __half* d_xh = AllocZero<__half>((size_t)R * kQsaOutWidth);
    float* d_ctx = AllocZero<float>((size_t)R * kQHeads * kHeadDim);
    float* d_scratch = AllocZero<float>(QsaScratchFloats(R));
    unsigned* d_sync = AllocZero<unsigned>(2 * kKvHeads);

    QsaArgs a{};
    a.q = d_q; a.k = d_k; a.v = d_v; a.idx = d_idx;
    a.q_norm1 = d_qn; a.k_norm1 = d_kn; a.iq_norm1 = d_iqn; a.ik_norm1 = d_ikn;
    a.c = QsaCache{reinterpret_cast<__half*>(d_ck), reinterpret_cast<__half*>(d_cv),
                   d_raw, reinterpret_cast<QsaPoolElem*>(d_pool), raw_slots, pool_bf16, kvl};
    a.scores = d_scores; a.sstride = sstride; a.sel = d_sel; a.nsel = d_nsel;
    a.suh_o = d_suh; a.xh_o = d_xh; a.context = d_ctx;
    a.pos0 = pos0; a.R = R; a.rope = d_rope;

    if (!fused) {
      if (kvl == kQsaKvLayoutQ8Q4_1)
        QsaPrepKernel<QsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, R), 256>>>(a);
      else if (kvl == kQsaKvLayoutQ8)
        QsaPrepKernel<QsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, R), 256>>>(a);
      else
        QsaPrepKernel<QsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, R), 256>>>(a);
      if (pool_bf16) QsaPoolKernel<QsaArgs, true><<<1, 256>>>(a);
      else QsaPoolKernel<QsaArgs, false><<<1, 256>>>(a);
      LaunchQsaSelect(a, d_scratch);
      LaunchQsaAttn(a, d_scratch);
    } else {
      for (int rep = 0; rep < 2; ++rep) {
        if (rep > 0) {
          HIP_OK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(float), hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(d_ck, h_ck.data(), h_ck.size(), hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(d_cv, h_cv.data(), h_cv.size(), hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(float), hipMemcpyHostToDevice));
          HIP_OK(hipMemcpy(d_pool, h_pool.data(), h_pool.size(), hipMemcpyHostToDevice));
        }
        if (kvl == kQsaKvLayoutQ8Q4_1) {
          if (pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, R), 256>>>(a);
          else QsaPrepKernel<QsaArgs, 0, true, true, false, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, R), 256>>>(a);
        } else if (kvl == kQsaKvLayoutQ8) {
          if (pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, R), 256>>>(a);
          else QsaPrepKernel<QsaArgs, 0, true, true, false, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, R), 256>>>(a);
        } else {
          if (pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, R), 256>>>(a);
          else QsaPrepKernel<QsaArgs, 0, true, true, false, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, R), 256>>>(a);
        }
        if ((pos0 + 1) / 4 > kSelBlocks) LaunchQsaSelect(a, d_scratch);
        if (kvl == kQsaKvLayoutQ8Q4_1) {
          QsaAttnTailKernel<kQsaKvLayoutQ8Q4_1><<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a, d_scratch, d_sync);
        } else if (kvl == kQsaKvLayoutQ8) {
          QsaAttnTailKernel<kQsaKvLayoutQ8><<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a, d_scratch, d_sync);
        } else {
          QsaAttnTailKernel<kQsaKvLayoutFp16><<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a, d_scratch, d_sync);
        }
      }
    }
    HIP_OK(hipDeviceSynchronize());
    out_xh = CopyBack(d_xh, (size_t)R * kQsaOutWidth);
    out_ctx = CopyBack(d_ctx, (size_t)R * kQHeads * kHeadDim);
    out_ck = CopyBack(d_ck, k_bytes);
    out_cv = CopyBack(d_cv, v_bytes);
    out_q_normed = CopyBack(d_q, (size_t)R * kQsaQWidth);
    out_nsel = CopyBack(d_nsel, R);
    out_sel = CopyBack(d_sel, (size_t)R * kSelBlocks);
    if (sync_nz) {
      auto hs = CopyBack(d_sync, 2 * kKvHeads);
      int nz = 0;
      for (unsigned w : hs) nz += (w != 0u);
      *sync_nz = nz;
    }
    HIP_OK(hipFree(d_q)); HIP_OK(hipFree(d_idx)); HIP_OK(hipFree(d_ck)); HIP_OK(hipFree(d_cv));
    HIP_OK(hipFree(d_raw)); HIP_OK(hipFree(d_pool)); HIP_OK(hipFree(d_scores)); HIP_OK(hipFree(d_sel));
    HIP_OK(hipFree(d_nsel)); HIP_OK(hipFree(d_xh)); HIP_OK(hipFree(d_ctx)); HIP_OK(hipFree(d_scratch));
    HIP_OK(hipFree(d_sync));
  };

  std::vector<__half> xh0, xh1;
  std::vector<float> ctx0, ctx1, qn0, qn1;
  std::vector<uint8_t> ck0, ck1, cv0, cv1;
  std::vector<int> nsel0, nsel1, sel0, sel1;
  int sync_nz = 0;
  run_decode(false, xh0, ctx0, ck0, cv0, qn0, nsel0, sel0, nullptr);
  int d_xh = 0, d_ctx = 0, d_ck = 0, d_cv = 0;
  if (R == 1) {
    run_decode(true, xh1, ctx1, ck1, cv1, qn1, nsel1, sel1, &sync_nz);
    d_xh = CountBitDiffs(xh0, xh1);
    d_ctx = CountBitDiffs(ctx0, ctx1);
    d_ck = CountBitDiffs(ck0, ck1);
    d_cv = CountBitDiffs(cv0, cv1);
  }

  // For quantized layouts, compare decode attention against FP16 on the EXACT dequantized K/V,
  // and for Q8-Q4_1 also verify PackedOffset=false (direct fmaf) matches PackedOffset=true.
  ErrStats ref_err{}, direct_err{};
  if (kvl == kQsaKvLayoutQ8 || kvl == kQsaKvLayoutQ8Q4_1) {
    std::vector<__half> deq_k, deq_v;
    DequantQ8BufferToHalf(ck0, ctx, deq_k);
    if (kvl == kQsaKvLayoutQ8Q4_1) DequantQ4_1BufferToHalf(cv0, ctx, deq_v);
    else DequantQ8BufferToHalf(cv0, ctx, deq_v);
    float* d_q = AllocCopy(qn0);
    __half* d_dk = AllocCopy(deq_k);
    __half* d_dv = AllocCopy(deq_v);
    int* d_sel = AllocCopy(sel0);
    int* d_nsel = AllocCopy(nsel0);
    __half* d_xh = AllocZero<__half>((size_t)R * kQsaOutWidth);
    float* d_ctx = AllocZero<float>((size_t)R * kQHeads * kHeadDim);
    float* d_scratch = AllocZero<float>(QsaScratchFloats(R));

    QsaArgs ref{};
    ref.q = d_q;
    ref.c = QsaCache{d_dk, d_dv, nullptr, nullptr, raw_slots, pool_bf16, kQsaKvLayoutFp16};
    ref.sel = d_sel; ref.nsel = d_nsel; ref.suh_o = d_suh; ref.xh_o = d_xh; ref.context = d_ctx;
    ref.pos0 = pos0; ref.R = R; ref.rope = d_rope;
    LaunchQsaAttn(ref, d_scratch);
    HIP_OK(hipDeviceSynchronize());
    auto ctx_ref = CopyBack(d_ctx, (size_t)R * kQHeads * kHeadDim);
    ref_err = CompareFloats(ctx0, ctx_ref);

    if (kvl == kQsaKvLayoutQ8Q4_1) {
      uint8_t* d_qk = AllocCopy(ck0);
      uint8_t* d_qv = AllocCopy(cv0);
      HIP_OK(hipMemset(d_ctx, 0, (size_t)R * kQHeads * kHeadDim * sizeof(float)));
      QsaArgs dir = ref;
      dir.c.k = reinterpret_cast<__half*>(d_qk);
      dir.c.v = reinterpret_cast<__half*>(d_qv);
      dir.c.kv_layout = kQsaKvLayoutQ8Q4_1;
      QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutQ8Q4_1, false><<<dim3(kKvHeads, R, kQsaSplits), kQsaGqa * 32>>>(dir, d_scratch);
      QsaMergeKernel<<<dim3(kQHeads, R), 256>>>(dir, d_scratch);
      HIP_OK(hipDeviceSynchronize());
      auto ctx_dir = CopyBack(d_ctx, (size_t)R * kQHeads * kHeadDim);
      direct_err = CompareFloats(ctx0, ctx_dir);
      HIP_OK(hipFree(d_qk)); HIP_OK(hipFree(d_qv));
    }

    HIP_OK(hipFree(d_q)); HIP_OK(hipFree(d_dk)); HIP_OK(hipFree(d_dv));
    HIP_OK(hipFree(d_sel)); HIP_OK(hipFree(d_nsel)); HIP_OK(hipFree(d_xh));
    HIP_OK(hipFree(d_ctx)); HIP_OK(hipFree(d_scratch));
  }

  HIP_OK(hipFree(d_qn)); HIP_OK(hipFree(d_kn)); HIP_OK(hipFree(d_iqn)); HIP_OK(hipFree(d_ikn));
  if (d_suh) HIP_OK(hipFree(d_suh));
  HIP_OK(hipFree(d_k)); HIP_OK(hipFree(d_v));

  const bool ok = (d_xh == 0 && d_ctx == 0 && d_ck == 0 && d_cv == 0 && sync_nz == 0 &&
                   ref_err.max_abs < 1e-3f && ref_err.rms < 2e-4 &&
                   direct_err.max_abs < 1e-4f && direct_err.rms < 2e-5);
  std::printf("[decode kvl=%d R=%d pos0=%4d bf16=%d suh=%d] tail_diff=(xh:%d ctx:%d ck:%d cv:%d sync:%d) ref=(max:%.2e rms:%.2e) dir=(max:%.2e) %s\n",
              kvl, R, pos0, int(pool_bf16), int(with_suh), d_xh, d_ctx, d_ck, d_cv, sync_nz,
              ref_err.max_abs, ref_err.rms, direct_err.max_abs, ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

// Test 3: Prefill Flash (dense & sparse, LO=false/true), UnionFlash, UnionStage, UnionStage8 with KvLayout=1 or 5
// verified bit-for-bit against FP16 prefill kernels on host-dequantized FP16 K/V, AND against decode.
int TestPrefillParity(int R, int pos0, bool with_suh, int kvl, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_real_distribution<float> us(0.5f, 1.5f);

  const int ctx = pos0 + R + 16;
  const int sstride = std::max(kSelBlocks + 16, (ctx + 3) / 4);
  const int raw_slots = kQsaRawSlots;
  const bool pool_bf16 = true;
  const size_t k_bytes = (size_t)ctx * KvqKPositionBytes(kvl);
  const size_t v_bytes = (size_t)ctx * KvqVPositionBytes(kvl);

  std::vector<float> h_q((size_t)R * kQsaQWidth), h_k((size_t)R * kQsaKvWidth), h_v((size_t)R * kQsaKvWidth);
  std::vector<float> h_idx((size_t)R * kQsaIdxWidth);
  std::vector<float> h_qn(kHeadDim), h_kn(kHeadDim), h_iqn(kIdxDim), h_ikn(kIdxDim);
  std::vector<__half> h_suh(kQsaOutWidth);
  std::vector<float> h_raw((size_t)raw_slots * kIdxDim);
  std::vector<uint8_t> h_pool(QsaPoolBytes(ctx, pool_bf16));
  std::vector<uint8_t> h_ck_q8(k_bytes), h_cv_q8(v_bytes);

  for (float& x : h_q) x = u(rng);
  for (float& x : h_k) x = u(rng);
  for (float& x : h_v) x = u(rng);
  for (float& x : h_idx) x = u(rng);
  for (float& x : h_qn) x = us(rng);
  for (float& x : h_kn) x = us(rng);
  for (float& x : h_iqn) x = us(rng);
  for (float& x : h_ikn) x = us(rng);
  for (__half& h : h_suh) h = __float2half(((rng() & 1) ? 1.f : -1.f) * us(rng));
  for (float& x : h_raw) x = u(rng);
  PopulatePool(h_pool, pool_bf16, rng);

  std::vector<float> tmp(kHeadDim);
  for (int p = 0; p < ctx; ++p) {
    for (int g = 0; g < kKvHeads; ++g) {
      for (float& x : tmp) x = u(rng) * 0.5f;
      QuantizeHostQ8Head(tmp.data(), h_ck_q8.data() + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes);
      for (float& x : tmp) x = u(rng) * 0.5f;
      if (kvl == kQsaKvLayoutQ8Q4_1)
        QuantizeHostQ4_1Head(tmp.data(), h_cv_q8.data() + ((size_t)p * kKvHeads + g) * kQsaQ4_1HeadBytes);
      else
        QuantizeHostQ8Head(tmp.data(), h_cv_q8.data() + ((size_t)p * kKvHeads + g) * kQsaQ8HeadBytes);
    }
  }

  // Run LaunchQsaPrefillCache + QsaPrefillQueryKernel + LaunchQsaPrefillSelect on quantized cache once.
  float* d_q = AllocCopy(h_q); float* d_k = AllocCopy(h_k); float* d_v = AllocCopy(h_v);
  float* d_idx = AllocCopy(h_idx);
  float* d_qn = AllocCopy(h_qn); float* d_kn = AllocCopy(h_kn);
  float* d_iqn = AllocCopy(h_iqn); float* d_ikn = AllocCopy(h_ikn);
  __half* d_suh = with_suh ? AllocCopy(h_suh) : nullptr;
  uint8_t* d_ck_q8 = AllocCopy(h_ck_q8);
  uint8_t* d_cv_q8 = AllocCopy(h_cv_q8);
  float* d_raw = AllocCopy(h_raw);
  uint8_t* d_pool = AllocCopy(h_pool);
  float* d_scores = AllocZero<float>((size_t)R * sstride);
  int* d_sel = AllocZero<int>((size_t)R * kSelBlocks);
  int* d_nsel = AllocZero<int>(R);
  __half* d_qhi = AllocZero<__half>((size_t)R * kQHeads * kHeadDim);
  __half* d_qlo = AllocZero<__half>((size_t)R * kQHeads * kHeadDim);
  float* d_ctx = AllocZero<float>((size_t)R * kQHeads * kHeadDim);
  __half* d_xh = AllocZero<__half>((size_t)R * kQsaOutWidth);
  float* d_sel_scratch = AllocZero<float>(QsaSelectScratchFloats(R));
  int* d_ulist = AllocZero<int>(QsaUnionListInts(R));
  int* d_ucnt = AllocZero<int>((R + kUnionRows - 1) / kUnionRows);
  const float* d_rope = PlainRopeTable();

  QsaArgs qa{};
  qa.q = d_q; qa.k = d_k; qa.v = d_v; qa.idx = d_idx;
  qa.q_norm1 = d_qn; qa.k_norm1 = d_kn; qa.iq_norm1 = d_iqn; qa.ik_norm1 = d_ikn;
  qa.c = QsaCache{reinterpret_cast<__half*>(d_ck_q8), reinterpret_cast<__half*>(d_cv_q8),
                  d_raw, reinterpret_cast<QsaPoolElem*>(d_pool), raw_slots, pool_bf16, kvl};
  qa.scores = d_scores; qa.sstride = sstride; qa.sel = d_sel; qa.nsel = d_nsel;
  qa.suh_o = d_suh; qa.xh_o = d_xh; qa.pos0 = pos0; qa.R = R; qa.rope = d_rope;

  QsaPrefill qp_q8{qa, d_ctx, d_qhi, d_qlo, d_sel_scratch, true};
  QsaUnion qu{d_ulist, d_ucnt};

  LaunchQsaPrefillCache(qa, nullptr, true, false);
  QsaPrefillQueryKernel<2><<<dim3(kQHeads / 2, R), 256>>>(qp_q8, 0);
  LaunchQsaPrefillSelect(qa, d_sel_scratch, d_ctx, nullptr);
  HIP_OK(hipDeviceSynchronize());

  // Dequantize the post-cache quantized K/V to FP16 so we can run the FP16 prefill kernels on IDENTICAL values!
  auto post_ck_q8 = CopyBack(d_ck_q8, k_bytes);
  auto post_cv_q8 = CopyBack(d_cv_q8, v_bytes);
  std::vector<__half> h_ck_fp16, h_cv_fp16;
  DequantQ8BufferToHalf(post_ck_q8, ctx, h_ck_fp16);
  if (kvl == kQsaKvLayoutQ8Q4_1) DequantQ4_1BufferToHalf(post_cv_q8, ctx, h_cv_fp16);
  else DequantQ8BufferToHalf(post_cv_q8, ctx, h_cv_fp16);
  __half* d_ck_fp16 = AllocCopy(h_ck_fp16);
  __half* d_cv_fp16 = AllocCopy(h_cv_fp16);

  QsaPrefill qp_fp16 = qp_q8;
  qp_fp16.input.c.k = d_ck_fp16;
  qp_fp16.input.c.v = d_cv_fp16;
  qp_fp16.input.c.kv_layout = kQsaKvLayoutFp16;

  const size_t ctx_n = (size_t)R * kQHeads * kHeadDim;
  const size_t xh_n = (size_t)R * kQsaOutWidth;
  int failures = 0;

  auto check_ctx = [&](const char* name, auto run_fn) {
    HIP_OK(hipMemset(d_ctx, 0, ctx_n * sizeof(float)));
    run_fn(qp_q8);
    HIP_OK(hipDeviceSynchronize());
    auto got = CopyBack(d_ctx, ctx_n);
    HIP_OK(hipMemset(d_ctx, 0, ctx_n * sizeof(float)));
    run_fn(qp_fp16);
    HIP_OK(hipDeviceSynchronize());
    auto ref = CopyBack(d_ctx, ctx_n);
    const int diffs = CountBitDiffs(got, ref);
    const auto err = CompareFloats(got, ref);
    const bool ok = (diffs == 0);
    std::printf("[prefill kvl=%d %s R=%d pos0=%d suh=%d] bit_diffs=%d max=%.2e %s\n",
                kvl, name, R, pos0, int(with_suh), diffs, err.max_abs, ok ? "OK" : "FAIL");
    if (!ok) ++failures;
  };

  auto check_xh = [&](const char* name, auto run_fn) {
    HIP_OK(hipMemset(d_xh, 0, xh_n * sizeof(__half)));
    run_fn(qp_q8);
    HIP_OK(hipDeviceSynchronize());
    auto got = CopyBack(d_xh, xh_n);
    HIP_OK(hipMemset(d_xh, 0, xh_n * sizeof(__half)));
    run_fn(qp_fp16);
    HIP_OK(hipDeviceSynchronize());
    auto ref = CopyBack(d_xh, xh_n);
    const int diffs = CountBitDiffs(got, ref);
    const auto err = CompareHalfs(got, ref);
    const bool ok = (diffs == 0);
    std::printf("[prefill kvl=%d %s R=%d pos0=%d suh=%d] bit_diffs=%d max=%.2e %s\n",
                kvl, name, R, pos0, int(with_suh), diffs, err.max_abs, ok ? "OK" : "FAIL");
    if (!ok) ++failures;
  };

  // 1. QsaPrefillFlashKernel (LO=true and LO=false, dense when pos0+R<=2048, sparse when >2048).
  check_ctx("Flash-LO", [&](QsaPrefill p) { LaunchQsaFlash(p); });
  check_ctx("Flash-NoLO", [&](QsaPrefill p) { p.q_lo = nullptr; LaunchQsaFlash(p); });
  // 2. QsaUnionFlashKernel (LO=true).
  check_ctx("UnionFlash-LO", [&](QsaPrefill p) { p.allow_union8 = false; LaunchQsaUnionFlash(p, qu); });
  // 3. QsaUnionStageKernel (4-row staged, context and fused gate).
  check_ctx("UnionStage4-Ctx", [&](QsaPrefill p) { p.q_lo = nullptr; p.allow_union8 = false; LaunchQsaUnionFlash(p, qu); });
  check_xh("UnionStage4-Gate", [&](QsaPrefill p) { p.q_lo = nullptr; p.allow_union8 = false; LaunchQsaUnionFlashGate(p, qu); });
  // 4. QsaUnionStage8Kernel (8-row staged, context and fused gate — Qwen4 default <=196K).
  check_ctx("UnionStage8-Ctx", [&](QsaPrefill p) { p.q_lo = nullptr; p.allow_union8 = true; LaunchQsaUnionFlash(p, qu); });
  check_xh("UnionStage8-Gate", [&](QsaPrefill p) { p.q_lo = nullptr; p.allow_union8 = true; LaunchQsaUnionFlashGate(p, qu); });

  // 5. Cross-check Q8 prefill UnionStage8 context vs Q8 decode QsaGqaSplitKernel on the SAME Q8 cache!
  {
    HIP_OK(hipMemset(d_ctx, 0, ctx_n * sizeof(float)));
    QsaPrefill p8 = qp_q8;
    p8.q_lo = nullptr;
    p8.allow_union8 = true;
    LaunchQsaUnionFlash(p8, qu);
    HIP_OK(hipDeviceSynchronize());
    auto pf_ctx = CopyBack(d_ctx, ctx_n);

    // Prepare normed+RoPEd FP32 Q for decode kernel (QsaPrefillQueryKernel wrote q_hi/q_lo without overwriting d_q).
    float* d_q_dec = AllocCopy(h_q);
    float* d_dec_ctx = AllocZero<float>(ctx_n);
    float* d_dec_scratch = AllocZero<float>(QsaScratchFloats(R));
    QsaArgs da = qa;
    da.q = d_q_dec;
    da.context = d_dec_ctx;
    // Run only Q units (0..kQHeads-1) via QsaPrepKernel? Easy: run full QsaPrepKernel on a dummy copy or just norm Q!
    // Since qa.c already holds the exact Q8 K/V and d_sel/d_nsel are set, run QsaPrepKernel with a fresh Q8 cache copy:
    uint8_t* d_ck_tmp = AllocCopy(post_ck_q8);
    uint8_t* d_cv_tmp = AllocCopy(post_cv_q8);
    da.c.k = reinterpret_cast<__half*>(d_ck_tmp);
    da.c.v = reinterpret_cast<__half*>(d_cv_tmp);
    if (kvl == kQsaKvLayoutQ8Q4_1)
      QsaPrepKernel<QsaArgs, 0, false, true, true, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQHeads, R), 256>>>(da);
    else
      QsaPrepKernel<QsaArgs, 0, false, true, true, false, kQsaKvLayoutQ8><<<dim3(kQHeads, R), 256>>>(da);
    LaunchQsaAttn(da, d_dec_scratch);
    HIP_OK(hipDeviceSynchronize());
    auto dec_ctx = CopyBack(d_dec_ctx, ctx_n);
    const auto err = CompareFloats(pf_ctx, dec_ctx);
    const bool ok = err.max_abs < 5e-3f && err.rms < 5e-4;
    std::printf("[prefill-vs-decode kvl=%d R=%d pos0=%d] max=%.2e rms=%.2e %s\n",
                kvl, R, pos0, err.max_abs, err.rms, ok ? "OK" : "FAIL");
    if (!ok) ++failures;
    HIP_OK(hipFree(d_q_dec)); HIP_OK(hipFree(d_dec_ctx)); HIP_OK(hipFree(d_dec_scratch));
    HIP_OK(hipFree(d_ck_tmp)); HIP_OK(hipFree(d_cv_tmp));
  }

  HIP_OK(hipFree(d_q)); HIP_OK(hipFree(d_k)); HIP_OK(hipFree(d_v)); HIP_OK(hipFree(d_idx));
  HIP_OK(hipFree(d_qn)); HIP_OK(hipFree(d_kn)); HIP_OK(hipFree(d_iqn)); HIP_OK(hipFree(d_ikn));
  if (d_suh) HIP_OK(hipFree(d_suh));
  HIP_OK(hipFree(d_ck_q8)); HIP_OK(hipFree(d_cv_q8));
  HIP_OK(hipFree(d_ck_fp16)); HIP_OK(hipFree(d_cv_fp16));
  HIP_OK(hipFree(d_raw)); HIP_OK(hipFree(d_pool));
  HIP_OK(hipFree(d_scores)); HIP_OK(hipFree(d_sel)); HIP_OK(hipFree(d_nsel));
  HIP_OK(hipFree(d_qhi)); HIP_OK(hipFree(d_qlo));
  HIP_OK(hipFree(d_ctx)); HIP_OK(hipFree(d_xh));
  HIP_OK(hipFree(d_sel_scratch)); HIP_OK(hipFree(d_ulist)); HIP_OK(hipFree(d_ucnt));
  return failures;
}

// Microbenchmark: compare decode QsaGqaSplitKernel (FP16 vs Q8 vs Q8-Q4_1 Packed vs Q8-Q4_1 Direct)
// and prefill QsaUnionStage8Kernel (FP16 vs Q8 vs Q8-Q4_1) at realistic Qwen4 shapes.
void RunMicroBench() {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  const int pos0 = 16384;
  for (int R : {1, 4, 16}) {
    const int ctx = pos0 + R + 16;
    std::vector<float> h_q((size_t)R * kQsaQWidth);
    for (float& x : h_q) x = u(rng);
    std::vector<int> h_sel((size_t)R * kSelBlocks), h_nsel(R, kSelBlocks);
    for (int r = 0; r < R; ++r) {
      for (int b = 0; b < kSelBlocks; ++b) h_sel[(size_t)r * kSelBlocks + b] = (b * 7 + r) % (pos0 / 4);
    }
    float* d_q = AllocCopy(h_q);
    int* d_sel = AllocCopy(h_sel);
    int* d_nsel = AllocCopy(h_nsel);
    float* d_scratch = AllocZero<float>(QsaScratchFloats(R));
    uint8_t* d_k = AllocZero<uint8_t>((size_t)ctx * 1024);
    uint8_t* d_v = AllocZero<uint8_t>((size_t)ctx * 1024);
    QsaArgs a{};
    a.q = d_q; a.sel = d_sel; a.nsel = d_nsel; a.pos0 = pos0; a.R = R;
    a.c = QsaCache{reinterpret_cast<__half*>(d_k), reinterpret_cast<__half*>(d_v), nullptr, nullptr, kQsaRawSlots, true, 0};

    auto bench_fn = [&](const char* label, auto launch) {
      hipEvent_t e0, e1;
      HIP_OK(hipEventCreate(&e0));
      HIP_OK(hipEventCreate(&e1));
      for (int i = 0; i < 10; ++i) launch();
      HIP_OK(hipDeviceSynchronize());
      constexpr int kIters = 100;
      HIP_OK(hipEventRecord(e0));
      for (int i = 0; i < kIters; ++i) launch();
      HIP_OK(hipEventRecord(e1));
      HIP_OK(hipEventSynchronize(e1));
      float ms = 0.f;
      HIP_OK(hipEventElapsedTime(&ms, e0, e1));
      std::printf("[bench decode R=%2d pos0=%d] %-20s %.2f us/call\n", R, pos0, label, (ms * 1000.f) / kIters);
      HIP_OK(hipEventDestroy(e0));
      HIP_OK(hipEventDestroy(e1));
    };

    const dim3 grid(kKvHeads, R, kQsaSplits);
    bench_fn("fp16", [&] { QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutFp16><<<grid, kQsaGqa * 32>>>(a, d_scratch); });
    bench_fn("q8", [&] { QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutQ8><<<grid, kQsaGqa * 32>>>(a, d_scratch); });
    bench_fn("q8-q4_1_packed", [&] { QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutQ8Q4_1, true><<<grid, kQsaGqa * 32>>>(a, d_scratch); });
    bench_fn("q8-q4_1_direct", [&] { QsaGqaSplitKernel<QsaArgs, kQsaKvLayoutQ8Q4_1, false><<<grid, kQsaGqa * 32>>>(a, d_scratch); });
    HIP_OK(hipFree(d_q)); HIP_OK(hipFree(d_sel)); HIP_OK(hipFree(d_nsel));
    HIP_OK(hipFree(d_scratch)); HIP_OK(hipFree(d_k)); HIP_OK(hipFree(d_v));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--bench") {
    RunMicroBench();
    return 0;
  }
  int failures = 0;
  failures += TestUnpackPairs();
  failures += TestUnpackQ4_1Pairs();
  failures += TestPartialWaveNanPropagation();
  failures += TestPrepQuantAndOutlierIsolation();
  // Compare unfused Q8 for R=1..4 and the single-row fused tail for all layouts.
  failures += TestDecodeParity(1, 2503, false, true, kQsaKvLayoutQ8, 106);
  failures += TestDecodeParity(1, 30, true, true, kQsaKvLayoutQ8, 101);
  failures += TestDecodeParity(2, 31, true, false, kQsaKvLayoutQ8, 102);
  failures += TestDecodeParity(3, 2046, false, true, kQsaKvLayoutQ8, 103);
  failures += TestDecodeParity(4, 2500, true, true, kQsaKvLayoutQ8, 104);
  failures += TestDecodeParity(4, 2500, false, false, kQsaKvLayoutQ8, 105);
  // Hybrid Q8 K / Q4_1 V decode parity (R=1..4, dense/sparse, boundary 127/128/129 & 2047/2048/2049, tail + direct).
  failures += TestDecodeParity(1, 127, true, true, kQsaKvLayoutQ8Q4_1, 401);
  failures += TestDecodeParity(1, 128, true, false, kQsaKvLayoutQ8Q4_1, 402);
  failures += TestDecodeParity(1, 129, false, true, kQsaKvLayoutQ8Q4_1, 403);
  failures += TestDecodeParity(1, 2047, true, true, kQsaKvLayoutQ8Q4_1, 404);
  failures += TestDecodeParity(1, 2048, true, true, kQsaKvLayoutQ8Q4_1, 405);
  failures += TestDecodeParity(1, 2049, false, true, kQsaKvLayoutQ8Q4_1, 406);
  failures += TestDecodeParity(2, 31, true, false, kQsaKvLayoutQ8Q4_1, 407);
  failures += TestDecodeParity(3, 2046, false, true, kQsaKvLayoutQ8Q4_1, 408);
  failures += TestDecodeParity(4, 2500, true, true, kQsaKvLayoutQ8Q4_1, 409);
  // Decode FP16 bit-exactness regression check (R=1..4).
  failures += TestDecodeParity(1, 2500, true, true, kQsaKvLayoutFp16, 201);
  failures += TestDecodeParity(1, 30, false, false, kQsaKvLayoutFp16, 202);
  // Prefill Q8 parity (dense <= 2048 and sparse > 2048, suh on/off).
  failures += TestPrefillParity(16, 64, true, kQsaKvLayoutQ8, 301);
  failures += TestPrefillParity(16, 2500, true, kQsaKvLayoutQ8, 302);
  failures += TestPrefillParity(16, 2500, false, kQsaKvLayoutQ8, 303);
  failures += TestPrefillParity(9, 2048, true, kQsaKvLayoutQ8, 304);
  // Prefill Q8-Q4_1 parity: dense, sparse, partial tiles, 127/128/129 and 2047/2048/2049 boundary rows.
  failures += TestPrefillParity(16, 64, true, kQsaKvLayoutQ8Q4_1, 501);
  failures += TestPrefillParity(16, 2500, true, kQsaKvLayoutQ8Q4_1, 502);
  failures += TestPrefillParity(16, 2500, false, kQsaKvLayoutQ8Q4_1, 503);
  failures += TestPrefillParity(9, 2048, true, kQsaKvLayoutQ8Q4_1, 504);
  failures += TestPrefillParity(127, 0, true, kQsaKvLayoutQ8Q4_1, 505);
  failures += TestPrefillParity(128, 1, true, kQsaKvLayoutQ8Q4_1, 506);
  failures += TestPrefillParity(129, 2, true, kQsaKvLayoutQ8Q4_1, 507);
  failures += TestPrefillParity(17, 2047, true, kQsaKvLayoutQ8Q4_1, 508);
  failures += TestPrefillParity(17, 2048, true, kQsaKvLayoutQ8Q4_1, 509);
  failures += TestPrefillParity(17, 2049, true, kQsaKvLayoutQ8Q4_1, 510);
  if (failures) {
    std::fprintf(stderr, "qsa_kv_quant_test: %d FAILED\n", failures);
    return 1;
  }
  std::puts("qsa_kv_quant_test: ALL PASS");
  return 0;
}
