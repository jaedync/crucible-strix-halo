// Synthetic GPU/CPU parity tests for Qwen4-27B dense (qwen4 / qwen4_text) gfx1151 kernels:
// 1. QSA idx_heads=16, idx_dim=128 and idx_dim=256 (FP32 default + CRUCIBLE_QSA_POOL_BF16=1):
//    prep, pool, decode R=1..8 row invariance, prefill R=20, NaN propagation vs QsaIndexScoreRowF32.
// 2. GDN output gate (kSigmoid vs kSilu) on GdnKernel (FP32 + BF16 state) and prefill gate kernels
//    (GdnLanesGateKernel / GdnLanesSiluGateKernel, GdnPrefillGateKernel / GdnPrefillSiluGateKernel)
//    vs ApplyGdnOutputGate.
// 3. Dense SwiGLU decode (R=1..8) and bulk prefill parity vs DenseSwiGluRowF32 for:
//    - BF16 (non-2048 dims + R=70 WMMA prefill)
//    - FP8 E4M3FN 128x128 block-scaled (non-2048 dims + R=70 WMMA prefill)
//    - EXL3 decoupled per-tensor K2..K8 (K=(3,5,8), K=(2,7,4), K=(6,6,6), decode R=1..8 + HalfGemmOut prefill R=130).
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif

#include "../engine/layers/qwen4_dense_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace crucible;
using namespace crucible::qwen4;

namespace {

#define CK(call)                                                                                 \
  do {                                                                                           \
    const hipError_t e_ = (call);                                                                \
    if (e_ != hipSuccess) {                                                                      \
      std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__);\
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

int g_fails = 0;

void Expect(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_fails;
}

uint32_t HostHash(uint32_t seed, uint32_t i) {
  uint32_t x = seed * 0x9E3779B9u ^ (i * 0x85EBCA6Bu + 0x6B43A9B5u);
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}

float HostUniform(uint32_t seed, uint32_t i, float scale = 1.f) {
  return (float)(HostHash(seed, i) >> 8) * (2.f / 16777216.f) * scale - scale;
}

uint16_t HostF32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float HostBf16ToF32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) {
    CK(hipMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    CK(hipMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)));
  }
  ~DevBuf() { (void)hipFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void Upload(const std::vector<T>& v) {
    CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Download() const {
    std::vector<T> v(n);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

// ---- 1. QSA idx_heads=16, idx_dim=128/256 (FP32 + BF16 pool) -----------------------------------

template <int IdxHeads, int IdxDim>
void TestQsaDenseVariant(const char* label) {
  constexpr int kWidth = (IdxHeads + 1) * IdxDim;
  constexpr int kPrefix = 76;  // 19 complete blocks, including three in the overflow page
  constexpr int kMaxR = 20;
  constexpr int kCtx = kPrefix + kMaxR;
  constexpr int kMaxBlocks = kCtx / 4;

  std::vector<float> h_iq_norm(IdxDim), h_ik_norm(IdxDim);
  for (int i = 0; i < IdxDim; ++i) {
    h_iq_norm[i] = 1.f + HostUniform(101, i, 0.1f);
    h_ik_norm[i] = 1.f + HostUniform(102, i, 0.1f);
  }
  std::vector<float> h_idx_prefix((size_t)kPrefix * kWidth);
  for (size_t i = 0; i < h_idx_prefix.size(); ++i) h_idx_prefix[i] = HostUniform(103, (uint32_t)i, 0.5f);

  DevBuf<float> d_idx((size_t)kPrefix * kWidth);
  DevBuf<float> d_iq_norm(IdxDim), d_ik_norm(IdxDim);
  DevBuf<float> d_ik_raw((size_t)kCtx * IdxDim);
  DevBuf<QsaPoolElem> d_ik_pool(QsaPoolElemsDim<IdxDim>(kCtx));
  DevBuf<float> d_scores((size_t)kMaxR * kMaxBlocks);
  d_idx.Upload(h_idx_prefix);
  d_iq_norm.Upload(h_iq_norm);
  d_ik_norm.Upload(h_ik_norm);

  QsaArgs a{};
  a.idx = d_idx.p;
  a.iq_norm1 = d_iq_norm.p;
  a.ik_norm1 = d_ik_norm.p;
  a.c.ik_raw = d_ik_raw.p;
  a.c.ik_pool = d_ik_pool.p;
  a.c.raw_slots = 0;
  a.scores = d_scores.p;
  a.sstride = kMaxBlocks;
  a.pos0 = 0;
  a.R = kPrefix;
  a.rope = PlainRopeTable();

  LaunchQsaDenseIdxPrep(a, IdxHeads, IdxDim);
  LaunchQsaDensePool(a, IdxHeads, IdxDim);
  CK(hipDeviceSynchronize());

  // Extract pooled keys into row-major [nb][IdxDim] FP32 (matching exact FP32 or BF16 pool storage).
  const auto h_pool = d_ik_pool.Download();
  auto pool_rows_for = [&](int nb) {
    std::vector<float> rows((size_t)nb * IdxDim);
    for (int b = 0; b < nb; ++b) {
      for (int d = 0; d < IdxDim; ++d) {
        const size_t off = QsaPoolOffsetDim<IdxDim>(b, d);
#if CRUCIBLE_QSA_POOL_BF16
        rows[(size_t)b * IdxDim + d] = HostBf16ToF32(h_pool[off].bits);
#else
        rows[(size_t)b * IdxDim + d] = h_pool[off];
#endif
      }
    }
    return rows;
  };

  // Prepare kMaxR query rows and verify exact bit-for-bit parity against CPU QsaIndexScoreRowF32
  // for R=1..8 (row invariance) and R=20 (prefill multi-tile).
  std::vector<float> h_q((size_t)kMaxR * kWidth);
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = HostUniform(207, (uint32_t)i, 0.5f);
  DevBuf<float> d_q((size_t)kMaxR * kWidth);
  d_q.Upload(h_q);

  const int nb_prefix = kPrefix / 4;
  const auto k_rows = pool_rows_for(nb_prefix);

  // Reference CPU scores for all kMaxR rows at pos0 = kPrefix.
  std::vector<std::vector<float>> ref_scores(kMaxR, std::vector<float>(nb_prefix, 0.f));
  for (int r = 0; r < kMaxR; ++r) {
    QsaIndexScoreRowF32(h_q.data() + (size_t)r * kWidth, k_rows.data(), nb_prefix, IdxHeads, IdxDim,
                        ref_scores[r].data());
  }

  // Test R=1..8 and R=20 against CPU reference (exact bitwise match on FP32 and BF16-decoded pool).
  bool all_exact = true;
  float worst_diff = 0.f;
  for (int R : {1, 2, 3, 4, 5, 6, 7, 8, kMaxR}) {
    CK(hipMemset(d_scores.p, 0, d_scores.n * sizeof(float)));
    QsaArgs sa = a;
    sa.idx = d_q.p;
    sa.pos0 = kPrefix;
    sa.R = R;
    // Only pool blocks < nb_prefix are filled, so keep pos0 + R - 1 inside prefix block count or check b < nb_prefix.
    LaunchQsaDenseScore(sa, IdxHeads, IdxDim, nullptr, /*force_score=*/true);
    const auto gpu = d_scores.Download();
    for (int r = 0; r < R; ++r) {
      for (int b = 0; b < nb_prefix; ++b) {
        const float got = gpu[(size_t)r * kMaxBlocks + b];
        const float exp = ref_scores[r][b];
        const float diff = std::fabs(got - exp);
        worst_diff = std::max(worst_diff, diff);
        if (std::memcmp(&got, &exp, sizeof(float)) != 0) all_exact = false;
      }
    }
  }
  Expect(all_exact && worst_diff == 0.f,
         std::string(label) + ": R=1..8 and R=20 bit-exact vs QsaIndexScoreRowF32 (max_diff=" +
             std::to_string(worst_diff) + ")");

  // Compare a full page and a partial page in separate segments, including the private overflow slot.
  DevBuf<int32_t> pages(2);
  pages.Upload({(7 << kQsaSegShift) | 1, int(kQsaOverflowSegId << kQsaSegShift)});
  DevBuf<QsaPoolElem> scattered(3 * 16 * IdxDim);
  QsaPagedLayerSegs segs{};
  segs.pool[7] = reinterpret_cast<uint8_t*>(scattered.p);
  segs.pool[kQsaOverflowSegId] = reinterpret_cast<uint8_t*>(scattered.p + 2 * 16 * IdxDim);
  DevBuf<QsaPagedLayerSegs> table(1);
  table.Upload({segs});
  QsaArgs paged = a;
  paged.c.ik_pool = nullptr;
  paged.c.page_ids = pages.p;
  paged.c.paged_segs = table.p;
  LaunchQsaDensePool(paged, IdxHeads, IdxDim);
  paged.pos0 = kPrefix;
  paged.R = kMaxR;
  paged.idx = d_q.p;
  const auto flat_scores = d_scores.Download();
  CK(hipMemset(d_scores.p, 0, d_scores.n * sizeof(float)));
  LaunchQsaDenseScore(paged, IdxHeads, IdxDim, nullptr, /*force_score=*/true);
  const auto paged_scores = d_scores.Download();
  Expect(std::memcmp(paged_scores.data(), flat_scores.data(), d_scores.n * sizeof(float)) == 0,
         std::string(label) + ": scattered pool scores match flat scores");

  // NaN propagation parity check (inject NaN in head IdxHeads-1 of row 1).
  auto h_q_nan = h_q;
  h_q_nan[(size_t)1 * kWidth + (size_t)(IdxHeads - 1) * IdxDim + 7] = std::numeric_limits<float>::quiet_NaN();
  d_q.Upload(h_q_nan);
  QsaArgs na = a;
  na.idx = d_q.p;
  na.pos0 = kPrefix;
  na.R = 2;
  LaunchQsaDenseScore(na, IdxHeads, IdxDim, nullptr, /*force_score=*/true);
  const auto gpu_nan = d_scores.Download();
  bool nan_ok = true;
  for (int b = 0; b < nb_prefix; ++b) {
    if (std::isnan(gpu_nan[b])) nan_ok = false;
    if (!std::isnan(gpu_nan[(size_t)1 * kMaxBlocks + b])) nan_ok = false;
  }
  Expect(nan_ok, std::string(label) + ": NaN propagates in row 1 without polluting row 0");

  // Regression (R1 M1): (4, 128) with pos0=0, R=2 (nb=0) must return cleanly without launching grid=0.
  QsaArgs small = a;
  small.pos0 = 0;
  small.R = 2;
  LaunchQsaDenseScore(small, 4, 128, nullptr, /*force_score=*/false);
  CK(hipDeviceSynchronize());

  // Regression (R1 M6 / R2 M2): bounded raw ring (raw_slots=kQsaRawSlots, R=18 > 8) + LaunchQsaDenseRetainRaw
  // followed by incremental decode pooling at pos0=18..23 so block 4 (pos 16..19) reads retained raw keys (16, 17).
  constexpr int kChunkR = 18, kTailR = 6;
  std::vector<float> h_seq((size_t)(kChunkR + kTailR) * kWidth);
  for (size_t i = 0; i < h_seq.size(); ++i) h_seq[i] = HostUniform(288, (uint32_t)i, 0.5f);
  DevBuf<float> d_seq_u(h_seq.size()), d_seq_b(h_seq.size());
  DevBuf<float> d_raw_u((size_t)(kChunkR + kTailR) * IdxDim), d_raw_b((size_t)kQsaRawSlots * IdxDim);
  DevBuf<QsaPoolElem> d_pool_u(QsaPoolElemsDim<IdxDim>(kChunkR + kTailR));
  DevBuf<QsaPoolElem> d_pool_b(QsaPoolElemsDim<IdxDim>(kChunkR + kTailR));
  d_seq_u.Upload(h_seq);
  d_seq_b.Upload(h_seq);

  QsaArgs au = a;
  au.idx = d_seq_u.p; au.c.ik_raw = d_raw_u.p; au.c.ik_pool = d_pool_u.p; au.c.raw_slots = 0;
  au.pos0 = 0; au.R = kChunkR + kTailR;
  LaunchQsaDenseIdxPrep(au, IdxHeads, IdxDim);
  LaunchQsaDensePool(au, IdxHeads, IdxDim);

  QsaArgs ab = a;
  ab.idx = d_seq_b.p; ab.c.ik_raw = d_raw_b.p; ab.c.ik_pool = d_pool_b.p; ab.c.raw_slots = kQsaRawSlots;
  ab.pos0 = 0; ab.R = kChunkR;
  LaunchQsaDenseIdxPrep(ab, IdxHeads, IdxDim);
  LaunchQsaDensePool(ab, IdxHeads, IdxDim);
  LaunchQsaDenseRetainRaw(ab, IdxHeads, IdxDim);
  // Decode 6 more tokens starting at pos0=18 (reads retained raw keys 16..17 to close block 4, then closes block 5).
  ab.idx = d_seq_b.p + (size_t)kChunkR * kWidth;
  ab.pos0 = kChunkR; ab.R = kTailR;
  LaunchQsaDenseIdxPrep(ab, IdxHeads, IdxDim);
  LaunchQsaDensePool(ab, IdxHeads, IdxDim);
  const auto pu = d_pool_u.Download(), pb = d_pool_b.Download();
  Expect(std::memcmp(pu.data(), pb.data(), pu.size() * sizeof(QsaPoolElem)) == 0,
         std::string(label) + ": bounded raw_slots ring + LaunchQsaDenseRetainRaw bit-exact vs unbounded");
}

// ---- 2. GDN output gate (kSigmoid vs kSilu) on decode + prefill kernels ------------------------

void TestGdnOutputGateParity() {
  constexpr int R = 4;
  constexpr int kValW = kGdnValueWidth;

  // Test prefill gate kernels (GdnLanesGateKernel / GdnLanesSiluGateKernel, GdnPrefillGateKernel / GdnPrefillSiluGateKernel)
  // directly against CPU ApplyGdnOutputGate with suh_out == nullptr (direct BF16/FP8 half output).
  const int chunks = 1;
  std::vector<float> h_y((size_t)kGdnHeads * chunks * 64 * 128, 0.f);
  std::vector<float> h_z((size_t)R * kValW, 0.f);
  std::vector<float> h_gamma(128, 0.f);
  for (int i = 0; i < 128; ++i) h_gamma[i] = 1.f + HostUniform(301, i, 0.2f);
  for (int h = 0; h < kGdnHeads; ++h) {
    for (int r = 0; r < R; ++r) {
      for (int j = 0; j < 128; ++j) {
        const uint32_t idx = (uint32_t)((h * R + r) * 128 + j);
        h_y[((size_t)h * chunks * 64 + r) * 128 + j] = HostUniform(302, idx, 1.5f);
        h_z[(size_t)r * kValW + h * 128 + j] = HostUniform(303, idx, 3.0f);
      }
    }
  }

  DevBuf<float> d_y(h_y.size()), d_z(h_z.size()), d_gamma(128);
  DevBuf<__half> d_xh_sig((size_t)R * kValW), d_xh_silu((size_t)R * kValW);
  DevBuf<__half> d_xh_pf_sig((size_t)R * kValW), d_xh_pf_silu((size_t)R * kValW);
  d_y.Upload(h_y);
  d_z.Upload(h_z);
  d_gamma.Upload(h_gamma);

  prefill::GdnPrefill pf{};
  pf.input.z = d_z.p;
  pf.input.gamma = d_gamma.p;
  pf.input.suh_out = nullptr;
  pf.input.R = R;
  pf.y = d_y.p;
  pf.chunks = chunks;

  pf.input.xh_out = d_xh_sig.p;
  LaunchGdnDensePrefillGate(pf, OutputGateType::kSigmoid, true);
  pf.input.xh_out = d_xh_silu.p;
  LaunchGdnDensePrefillGate(pf, OutputGateType::kSilu, true);

  pf.input.xh_out = d_xh_pf_sig.p;
  LaunchGdnDensePrefillChunkedGate(pf, OutputGateType::kSigmoid);
  pf.input.xh_out = d_xh_pf_silu.p;
  LaunchGdnDensePrefillChunkedGate(pf, OutputGateType::kSilu);
  CK(hipGetLastError());

  const auto g_sig = d_xh_sig.Download();
  const auto g_silu = d_xh_silu.Download();
  const auto g_pf_sig = d_xh_pf_sig.Download();
  const auto g_pf_silu = d_xh_pf_silu.Download();

  float max_err_sig = 0.f, max_err_silu = 0.f, max_sig_vs_silu = 0.f;
  bool lanes_eq_pf = true;
  for (int h = 0; h < kGdnHeads; ++h) {
    for (int r = 0; r < R; ++r) {
      float ss = 0.f;
      for (int j = 0; j < 128; ++j) {
        const float yv = h_y[((size_t)h * chunks * 64 + r) * 128 + j];
        ss += yv * yv;
      }
      const float inv = 1.f / std::sqrt(ss / 128.f + kEps);
      for (int j = 0; j < 128; ++j) {
        const size_t out_i = (size_t)r * kValW + h * 128 + j;
        const float yn = h_y[((size_t)h * chunks * 64 + r) * 128 + j] * inv * h_gamma[j];
        const float zv = h_z[out_i];
        const float exp_sig = __half2float(__float2half(ApplyGdnOutputGate(yn, zv, OutputGateType::kSigmoid)));
        const float exp_silu = __half2float(__float2half(ApplyGdnOutputGate(yn, zv, OutputGateType::kSilu)));
        const float got_sig = __half2float(g_sig[out_i]);
        const float got_silu = __half2float(g_silu[out_i]);
        max_err_sig = std::max(max_err_sig, std::fabs(got_sig - exp_sig));
        max_err_silu = std::max(max_err_silu, std::fabs(got_silu - exp_silu));
        max_sig_vs_silu = std::max(max_sig_vs_silu, std::fabs(got_sig - got_silu));
        if (std::fabs(__half2float(g_pf_sig[out_i]) - got_sig) > 1e-2f ||
            std::fabs(__half2float(g_pf_silu[out_i]) - got_silu) > 1e-2f) {
          lanes_eq_pf = false;
        }
      }
    }
  }
  Expect(max_err_sig <= 2e-3f && max_err_silu <= 2e-3f && max_sig_vs_silu > 1.0f && lanes_eq_pf,
         "GDN prefill gate (sigmoid vs silu) parity vs ApplyGdnOutputGate (err_sig=" +
             std::to_string(max_err_sig) + ", err_silu=" + std::to_string(max_err_silu) +
             ", delta=" + std::to_string(max_sig_vs_silu) + ")");

  // Test decode GdnKernel with GdnArgs (sigmoid) vs GdnSiluArgs (silu) on both FP32 and BF16 state.
  DevBuf<float> d_qkv((size_t)R * kGdnQkvWidth), d_x((size_t)R * kHidden), d_conv((size_t)kGdnQkvWidth * 4);
  DevBuf<float> d_A(kGdnHeads), d_dt(kGdnHeads), d_hist((size_t)16 * kGdnQkvWidth);
  DevBuf<float> d_state_sig((size_t)kGdnHeads * 128 * 128), d_state_silu((size_t)kGdnHeads * 128 * 128);
  DevBuf<uint16_t> d_state_bf16((size_t)kGdnHeads * 128 * 128);
  DevBuf<__half> d_ab((size_t)2 * kGdnHeads * kHidden);
  DevBuf<__half> d_dec_sig((size_t)R * kValW), d_dec_silu((size_t)R * kValW), d_dec_bf16((size_t)R * kValW);

  std::vector<float> h_qkv((size_t)R * kGdnQkvWidth), h_x((size_t)R * kHidden), h_conv((size_t)kGdnQkvWidth * 4);
  std::vector<float> h_A(kGdnHeads, -1.0f), h_dt(kGdnHeads, 0.1f);
  std::vector<__half> h_ab((size_t)2 * kGdnHeads * kHidden);
  for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = HostUniform(401, (uint32_t)i, 0.5f);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = HostUniform(402, (uint32_t)i, 0.25f);
  for (size_t i = 0; i < h_conv.size(); ++i) h_conv[i] = HostUniform(403, (uint32_t)i, 0.5f);
  for (size_t i = 0; i < h_ab.size(); ++i) h_ab[i] = __float2half(HostUniform(404, (uint32_t)i, 0.05f));
  d_qkv.Upload(h_qkv);
  d_x.Upload(h_x);
  d_conv.Upload(h_conv);
  d_A.Upload(h_A);
  d_dt.Upload(h_dt);
  d_ab.Upload(h_ab);

  GdnArgs ga{};
  ga.qkv = d_qkv.p;
  ga.z = d_z.p;
  ga.x = d_x.p;
  ga.ab = d_ab.p;
  ga.conv = d_conv.p;
  ga.A_log = d_A.p;
  ga.dt_bias = d_dt.p;
  ga.gamma = d_gamma.p;
  ga.hist = d_hist.p;
  ga.suh_out = nullptr;
  ga.pos0 = 0;
  ga.R = R;
  ga.replay = 0;
  ga.commit = R;

  ga.state = d_state_sig.p;
  ga.xh_out = d_dec_sig.p;
  LaunchGdnDenseDecode<float>(ga, OutputGateType::kSigmoid);
  CK(hipMemset(d_hist.p, 0, d_hist.n * sizeof(float)));
  ga.state = d_state_silu.p;
  ga.xh_out = d_dec_silu.p;
  LaunchGdnDenseDecode<float>(ga, OutputGateType::kSilu);
  CK(hipMemset(d_hist.p, 0, d_hist.n * sizeof(float)));
  ga.state = reinterpret_cast<float*>(d_state_bf16.p);
  ga.xh_out = d_dec_bf16.p;
  LaunchGdnDenseDecode<uint16_t>(ga, OutputGateType::kSilu);

  const auto dec_sig = d_dec_sig.Download();
  const auto dec_silu = d_dec_silu.Download();
  const auto dec_bf16 = d_dec_bf16.Download();
  const auto st_sig = d_state_sig.Download();
  const auto st_silu = d_state_silu.Download();

  // Because GDN state recurrence does not depend on the output gate, states must be bit-identical,
  // and dec_silu[i] / dec_sig[i] must equal z[i] (since Silu(z) / Sigmoid(z) == z!).
  const bool states_equal = std::memcmp(st_sig.data(), st_silu.data(), st_sig.size() * sizeof(float)) == 0;
  float max_ratio_err = 0.f, max_bf16_diff = 0.f;
  int checked = 0;
  for (size_t i = 0; i < dec_sig.size(); ++i) {
    const float vs = __half2float(dec_sig[i]);
    const float vl = __half2float(dec_silu[i]);
    const float vb = __half2float(dec_bf16[i]);
    max_bf16_diff = std::max(max_bf16_diff, std::fabs(vl - vb));
    if (std::fabs(vs) > 0.05f) {
      const float expected_vl = vs * h_z[i];
      max_ratio_err = std::max(max_ratio_err, std::fabs(vl - expected_vl) / std::max(1.f, std::fabs(expected_vl)));
      ++checked;
    }
  }
  Expect(states_equal && checked > 100 && max_ratio_err < 1e-2f && max_bf16_diff < 5e-2f,
         "GDN decode GdnKernel (GdnArgs vs GdnSiluArgs, FP32+BF16 state): bit-equal state and Silu/Sigmoid=z "
         "(checked=" + std::to_string(checked) + ", rel_err=" + std::to_string(max_ratio_err) + ")");

  // Regression (R1 M6): fused prefill GdnScanGateKernel<0> (sigmoid) vs LaunchGdnDenseScanSiluGate (PROBE bit 8).
  constexpr int kScanR = 32;
  DevBuf<float> s_qkv((size_t)kScanR * kGdnQkvWidth), s_z((size_t)kScanR * kValW);
  DevBuf<float> s_q((size_t)(kGdnHeads / kGdnVPerK) * 64 * 128), s_k((size_t)(kGdnHeads / kGdnVPerK) * 64 * 128);
  DevBuf<float> s_g((size_t)kGdnHeads * 64), s_beta((size_t)kGdnHeads * 64);
  DevBuf<float> s_y_sig((size_t)kGdnHeads * 64 * 128), s_y_silu((size_t)kGdnHeads * 64 * 128);
  DevBuf<float> s_st_sig((size_t)kGdnHeads * 128 * 128), s_st_silu((size_t)kGdnHeads * 128 * 128);
  DevBuf<unsigned long long> s_prog((size_t)kGdnHeads * 4);
  DevBuf<__half> s_xh_sig((size_t)kScanR * kValW), s_xh_silu((size_t)kScanR * kValW);
  std::vector<float> h_sqkv(s_qkv.n), h_sz(s_z.n), h_sq(s_q.n), h_sk(s_k.n), h_sg(s_g.n), h_sb(s_beta.n);
  for (size_t i = 0; i < h_sqkv.size(); ++i) h_sqkv[i] = HostUniform(411, (uint32_t)i, 0.5f);
  for (size_t i = 0; i < h_sz.size(); ++i) h_sz[i] = HostUniform(412, (uint32_t)i, 3.0f);
  for (size_t i = 0; i < h_sq.size(); ++i) h_sq[i] = HostUniform(413, (uint32_t)i, 0.1f);
  for (size_t i = 0; i < h_sk.size(); ++i) h_sk[i] = HostUniform(414, (uint32_t)i, 0.1f);
  for (size_t i = 0; i < h_sg.size(); ++i) h_sg[i] = -0.05f - 0.05f * std::fabs(HostUniform(415, (uint32_t)i, 1.f));
  for (size_t i = 0; i < h_sb.size(); ++i) h_sb[i] = 0.25f + 0.2f * std::fabs(HostUniform(416, (uint32_t)i, 1.f));
  s_qkv.Upload(h_sqkv); s_z.Upload(h_sz); s_q.Upload(h_sq); s_k.Upload(h_sk); s_g.Upload(h_sg); s_beta.Upload(h_sb);

  prefill::GdnPrefill sp{};
  sp.input.qkv = s_qkv.p; sp.input.z = s_z.p; sp.input.conv = d_conv.p; sp.input.gamma = d_gamma.p;
  sp.input.hist = d_hist.p; sp.input.suh_out = nullptr; sp.input.pos0 = 0; sp.input.R = kScanR;
  sp.q = s_q.p; sp.k = s_k.p; sp.g = s_g.p; sp.beta = s_beta.p; sp.chunks = 1; sp.anchor = 0;
  CK(hipMemset(d_hist.p, 0, d_hist.n * sizeof(float)));

  sp.input.state = s_st_sig.p; sp.input.xh_out = s_xh_sig.p; sp.y = s_y_sig.p;
  prefill::GdnScanGateKernel<0, false, true><<<kGdnHeads * 4, 128>>>(sp, sp.k, s_prog.p, 1u);
  CK(hipGetLastError());

  sp.input.state = s_st_silu.p; sp.input.xh_out = s_xh_silu.p; sp.y = s_y_silu.p;
  LaunchGdnDenseScanSiluGate(sp, s_prog.p, 2u);

  const auto sx_sig = s_xh_sig.Download(), sx_silu = s_xh_silu.Download();
  const auto sst_sig = s_st_sig.Download(), sst_silu = s_st_silu.Download();
  const bool scan_st_eq = std::memcmp(sst_sig.data(), sst_silu.data(), sst_sig.size() * sizeof(float)) == 0;
  float scan_ratio_err = 0.f;
  int scan_checked = 0;
  for (size_t i = 0; i < sx_sig.size(); ++i) {
    const float vs = __half2float(sx_sig[i]), vl = __half2float(sx_silu[i]);
    if (std::fabs(vs) > 0.05f) {
      const float exp_vl = vs * h_sz[i];
      scan_ratio_err = std::max(scan_ratio_err, std::fabs(vl - exp_vl) / std::max(1.f, std::fabs(exp_vl)));
      ++scan_checked;
    }
  }
  Expect(scan_st_eq && scan_checked > 500 && scan_ratio_err < 1e-2f,
         "GDN fused scan-gate (GdnScanGateKernel<0> vs LaunchGdnDenseScanSiluGate): bit-equal state and Silu/Sigmoid=z "
         "(checked=" + std::to_string(scan_checked) + ", rel_err=" + std::to_string(scan_ratio_err) + ")");
}

// ---- 3. Dense SwiGLU BF16 (decode R=1..8 + bulk prefill) ---------------------------------------

void TestDenseSwigluBf16(int in_dim, int inter) {
  constexpr int kPrefillR = 70;
  std::vector<uint16_t> h_wg((size_t)inter * in_dim), h_wu((size_t)inter * in_dim), h_wd((size_t)in_dim * inter);
  std::vector<float> f_wg(h_wg.size()), f_wu(h_wu.size()), f_wd(h_wd.size());
  for (size_t i = 0; i < h_wg.size(); ++i) {
    h_wg[i] = HostF32ToBf16(HostUniform(501, (uint32_t)i, 0.1f));
    h_wu[i] = HostF32ToBf16(HostUniform(502, (uint32_t)i, 0.1f));
    f_wg[i] = HostBf16ToF32(h_wg[i]);
    f_wu[i] = HostBf16ToF32(h_wu[i]);
  }
  for (size_t i = 0; i < h_wd.size(); ++i) {
    h_wd[i] = HostF32ToBf16(HostUniform(503, (uint32_t)i, 0.1f));
    f_wd[i] = HostBf16ToF32(h_wd[i]);
  }
  std::vector<float> h_x((size_t)kPrefillR * in_dim);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = HostBf16ToF32(HostF32ToBf16(HostUniform(504, (uint32_t)i, 0.5f)));

  std::vector<float> ref((size_t)kPrefillR * in_dim, 0.f);
  for (int r = 0; r < kPrefillR; ++r) {
    DenseSwiGluRowF32(h_x.data() + (size_t)r * in_dim, f_wg.data(), f_wu.data(), f_wd.data(),
                      in_dim, inter, ref.data() + (size_t)r * in_dim);
  }

  DevBuf<uint16_t> d_wg(h_wg.size()), d_wu(h_wu.size()), d_wd(h_wd.size());
  DevBuf<float> d_x(h_x.size()), d_mid((size_t)kPrefillR * inter), d_up((size_t)kPrefillR * inter);
  DevBuf<float> d_out((size_t)kPrefillR * in_dim);
  d_wg.Upload(h_wg);
  d_wu.Upload(h_wu);
  d_wd.Upload(h_wd);
  d_x.Upload(h_x);

  // Check R=1..8 decode parity and bitwise row invariance.
  std::vector<float> r1_rows((size_t)8 * in_dim);
  float max_dec_err = 0.f;
  for (int r = 0; r < 8; ++r) {
    LaunchDenseSwigluBf16Decode(d_wg.p, d_wu.p, d_wd.p, in_dim, inter,
                                d_x.p + (size_t)r * in_dim, in_dim, d_mid.p, inter, d_out.p, in_dim, 1);
    const auto g = d_out.Download();
    std::memcpy(r1_rows.data() + (size_t)r * in_dim, g.data(), sizeof(float) * in_dim);
    for (int i = 0; i < in_dim; ++i) max_dec_err = std::max(max_dec_err, std::fabs(g[i] - ref[(size_t)r * in_dim + i]));
  }
  bool dec_row_inv = true;
  for (int R = 1; R <= 8; ++R) {
    LaunchDenseSwigluBf16Decode(d_wg.p, d_wu.p, d_wd.p, in_dim, inter, d_x.p, in_dim, d_mid.p, inter, d_out.p, in_dim, R);
    const auto g = d_out.Download();
    if (std::memcmp(g.data(), r1_rows.data(), sizeof(float) * R * in_dim) != 0) dec_row_inv = false;
  }

  // Check bulk prefill R=70 parity.
  LaunchDenseSwigluBf16Prefill(d_wg.p, d_wu.p, d_wd.p, in_dim, inter, d_x.p, in_dim,
                               d_mid.p, d_up.p, d_out.p, in_dim, kPrefillR);
  const auto pf = d_out.Download();
  float max_pf_err = 0.f;
  for (size_t i = 0; i < ref.size(); ++i) max_pf_err = std::max(max_pf_err, std::fabs(pf[i] - ref[i]));

  Expect(dec_row_inv && max_dec_err < 1e-4f && max_pf_err < 2e-2f,
         "BF16 dense SwiGLU (" + std::to_string(in_dim) + "x" + std::to_string(inter) +
             "): R=1..8 bit-invariant, dec_err=" + std::to_string(max_dec_err) +
             ", prefill_err=" + std::to_string(max_pf_err));
}

// ---- 4. Dense SwiGLU FP8 E4M3FN 128x128 (decode R=1..8 + bulk prefill) -------------------------

void TestDenseSwigluFp8(int in_dim, int inter) {
  constexpr int kPrefillR = 70;
  const int kb_in = Fp8Grid(in_dim), kb_inter = Fp8Grid(inter);
  std::vector<uint8_t> h_wg((size_t)inter * in_dim), h_wu((size_t)inter * in_dim), h_wd((size_t)in_dim * inter);
  std::vector<float> h_sg((size_t)kb_inter * kb_in), h_su((size_t)kb_inter * kb_in), h_sd((size_t)kb_in * kb_inter);
  auto rand_e4m3 = [](uint32_t seed, uint32_t i) -> uint8_t {
    uint8_t b = (uint8_t)(HostHash(seed, i) & 0xffu);
    if ((b & 0x7fu) == 0x7fu) b ^= 1u;
    return b;
  };
  for (size_t i = 0; i < h_sg.size(); ++i) {
    h_sg[i] = 0.001f + 0.001f * std::fabs(HostUniform(601, (uint32_t)i, 1.f));
    h_su[i] = 0.001f + 0.001f * std::fabs(HostUniform(602, (uint32_t)i, 1.f));
  }
  for (size_t i = 0; i < h_sd.size(); ++i) {
    h_sd[i] = 0.001f + 0.001f * std::fabs(HostUniform(603, (uint32_t)i, 1.f));
  }
  std::vector<float> f_wg(h_wg.size()), f_wu(h_wu.size()), f_wd(h_wd.size());
  for (int o = 0; o < inter; ++o) {
    for (int k = 0; k < in_dim; ++k) {
      const size_t idx = (size_t)o * in_dim + k;
      h_wg[idx] = rand_e4m3(604, (uint32_t)idx);
      h_wu[idx] = rand_e4m3(605, (uint32_t)idx);
      const size_t si = (size_t)(o / kFp8Block) * kb_in + (k / kFp8Block);
      f_wg[idx] = E4m3FnFiniteToF32(h_wg[idx]) * h_sg[si];
      f_wu[idx] = E4m3FnFiniteToF32(h_wu[idx]) * h_su[si];
    }
  }
  for (int o = 0; o < in_dim; ++o) {
    for (int k = 0; k < inter; ++k) {
      const size_t idx = (size_t)o * inter + k;
      h_wd[idx] = rand_e4m3(606, (uint32_t)idx);
      const size_t si = (size_t)(o / kFp8Block) * kb_inter + (k / kFp8Block);
      f_wd[idx] = E4m3FnFiniteToF32(h_wd[idx]) * h_sd[si];
    }
  }
  std::vector<float> h_x((size_t)kPrefillR * in_dim);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = HostBf16ToF32(HostF32ToBf16(HostUniform(607, (uint32_t)i, 0.25f)));

  std::vector<float> ref((size_t)kPrefillR * in_dim, 0.f);
  for (int r = 0; r < kPrefillR; ++r) {
    DenseSwiGluRowF32(h_x.data() + (size_t)r * in_dim, f_wg.data(), f_wu.data(), f_wd.data(),
                      in_dim, inter, ref.data() + (size_t)r * in_dim);
  }

  DevBuf<uint8_t> d_wg(h_wg.size()), d_wu(h_wu.size()), d_wd(h_wd.size());
  DevBuf<float> d_sg(h_sg.size()), d_su(h_su.size()), d_sd(h_sd.size());
  DevBuf<float> d_x(h_x.size()), d_mid((size_t)kPrefillR * inter), d_out((size_t)kPrefillR * in_dim);
  d_wg.Upload(h_wg); d_wu.Upload(h_wu); d_wd.Upload(h_wd);
  d_sg.Upload(h_sg); d_su.Upload(h_su); d_sd.Upload(h_sd);
  d_x.Upload(h_x);

  std::vector<float> r1_rows((size_t)8 * in_dim);
  float max_dec_err = 0.f;
  for (int r = 0; r < 8; ++r) {
    LaunchDenseSwigluFp8Decode(d_wg.p, d_sg.p, d_wu.p, d_su.p, d_wd.p, d_sd.p, in_dim, inter,
                               d_x.p + (size_t)r * in_dim, in_dim, d_mid.p, inter, d_out.p, in_dim, 1);
    const auto g = d_out.Download();
    std::memcpy(r1_rows.data() + (size_t)r * in_dim, g.data(), sizeof(float) * in_dim);
    for (int i = 0; i < in_dim; ++i) max_dec_err = std::max(max_dec_err, std::fabs(g[i] - ref[(size_t)r * in_dim + i]));
  }
  bool dec_row_inv = true;
  for (int R = 1; R <= 8; ++R) {
    LaunchDenseSwigluFp8Decode(d_wg.p, d_sg.p, d_wu.p, d_su.p, d_wd.p, d_sd.p, in_dim, inter,
                               d_x.p, in_dim, d_mid.p, inter, d_out.p, in_dim, R);
    const auto g = d_out.Download();
    if (std::memcmp(g.data(), r1_rows.data(), sizeof(float) * R * in_dim) != 0) dec_row_inv = false;
  }

  LaunchDenseSwigluFp8Prefill(d_wg.p, d_sg.p, d_wu.p, d_su.p, d_wd.p, d_sd.p, in_dim, inter,
                              d_x.p, in_dim, d_mid.p, inter, d_out.p, in_dim, kPrefillR);
  const auto pf = d_out.Download();
  // Exact BF16-WMMA reference: matches hardware BF16 rounding on x, E4M3FN->BF16 weights, and mid.
  std::vector<float> ref_bf16((size_t)kPrefillR * in_dim, 0.f);
  for (int r = 0; r < kPrefillR; ++r) {
    std::vector<float> mid_r(inter, 0.f);
    for (int o = 0; o < inter; ++o) {
      float gv = 0.f, uv = 0.f;
      for (int kb = 0; kb < kb_in; ++kb) {
        float bg = 0.f, bu = 0.f;
        for (int kk = 0; kk < kFp8Block; ++kk) {
          const int k = kb * kFp8Block + kk;
          const float xv = HostBf16ToF32(HostF32ToBf16(h_x[(size_t)r * in_dim + k]));
          const float wg_b = HostBf16ToF32(HostF32ToBf16(E4m3FnFiniteToF32(h_wg[(size_t)o * in_dim + k])));
          const float wu_b = HostBf16ToF32(HostF32ToBf16(E4m3FnFiniteToF32(h_wu[(size_t)o * in_dim + k])));
          bg = std::fmaf(wg_b, xv, bg);
          bu = std::fmaf(wu_b, xv, bu);
        }
        const size_t si = (size_t)(o / kFp8Block) * kb_in + kb;
        gv = std::fmaf(bg, h_sg[si], gv);
        uv = std::fmaf(bu, h_su[si], uv);
      }
      mid_r[o] = HostBf16ToF32(HostF32ToBf16(SiluF32(gv) * uv));
    }
    for (int o = 0; o < in_dim; ++o) {
      float av = 0.f;
      for (int kb = 0; kb < kb_inter; ++kb) {
        float bd = 0.f;
        for (int kk = 0; kk < kFp8Block; ++kk) {
          const int k = kb * kFp8Block + kk;
          const float wd_b = HostBf16ToF32(HostF32ToBf16(E4m3FnFiniteToF32(h_wd[(size_t)o * inter + k])));
          bd = std::fmaf(wd_b, mid_r[k], bd);
        }
        const size_t si = (size_t)(o / kFp8Block) * kb_inter + kb;
        av = std::fmaf(bd, h_sd[si], av);
      }
      ref_bf16[(size_t)r * in_dim + o] = av;
    }
  }
  float max_pf_err = 0.f, max_pf_rel = 0.f, max_wmma_err = 0.f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float err = std::fabs(pf[i] - ref[i]);
    max_pf_err = std::max(max_pf_err, err);
    max_pf_rel = std::max(max_pf_rel, err / std::max(1.f, std::fabs(ref[i])));
    max_wmma_err = std::max(max_wmma_err, std::fabs(pf[i] - ref_bf16[i]));
  }

  Expect(dec_row_inv && max_dec_err < 1e-4f && max_wmma_err < 3e-3f && max_pf_rel < 1e-2f,
         "FP8 dense SwiGLU (" + std::to_string(in_dim) + "x" + std::to_string(inter) +
             "): R=1..8 bit-invariant, dec_err=" + std::to_string(max_dec_err) +
             ", wmma_err=" + std::to_string(max_wmma_err) + ", prefill_rel=" + std::to_string(max_pf_rel));
}

// ---- 5. Dense SwiGLU EXL3 decoupled per-tensor K2..K8 (decode R=1..8 + bulk prefill) -----------

void HostWht128(float v[128]) {
  for (int step = 1; step < 128; step <<= 1) {
    for (int i = 0; i < 128; i += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const float a = v[i + j], b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
    }
  }
}

void TestDenseSwigluExl3Triple(int in_dim, int inter, int kg, int ku, int kd) {
  constexpr int kPrefillR = 130;  // crosses 128-row HalfGemmOutKernel tile boundary
  auto make_tiles = [](int I, int O, int K, uint32_t seed) {
    const size_t n = (size_t)(I / 16) * (O / 16) * TileDwords(K);
    std::vector<uint32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = HostHash(seed, (uint32_t)i);
    return t;
  };
  auto make_scales = [](int n, uint32_t seed, float mag) {
    std::vector<__half> s(n);
    for (int i = 0; i < n; ++i) s[i] = __float2half((HostHash(seed, i) & 1u ? 1.f : -1.f) * mag);
    return s;
  };

  const auto tg = make_tiles(in_dim, inter, kg, 701);
  const auto tu = make_tiles(in_dim, inter, ku, 702);
  const auto td = make_tiles(inter, in_dim, kd, 703);
  const auto suh_g = make_scales(in_dim, 704, 0.25f), svh_g = make_scales(inter, 705, 0.25f);
  const auto suh_u = make_scales(in_dim, 706, 0.25f), svh_u = make_scales(inter, 707, 0.25f);
  const auto suh_d = make_scales(inter, 708, 0.25f), svh_d = make_scales(in_dim, 709, 0.25f);
  std::vector<float> h_x((size_t)kPrefillR * in_dim);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = HostUniform(710, (uint32_t)i, 0.5f);

  DevBuf<uint32_t> d_tg(tg.size()), d_tu(tu.size()), d_td(td.size());
  DevBuf<__half> d_suh_g(in_dim), d_svh_g(inter), d_suh_u(in_dim), d_svh_u(inter), d_suh_d(inter), d_svh_d(in_dim);
  DevBuf<float> d_x(h_x.size()), d_out_dec((size_t)8 * in_dim), d_out_pf((size_t)kPrefillR * in_dim);
  d_tg.Upload(tg); d_tu.Upload(tu); d_td.Upload(td);
  d_suh_g.Upload(suh_g); d_svh_g.Upload(svh_g);
  d_suh_u.Upload(suh_u); d_svh_u.Upload(svh_u);
  d_suh_d.Upload(suh_d); d_svh_d.Upload(svh_d);
  d_x.Upload(h_x);

  const DenseExl3Matrix mg{d_tg.p, d_suh_g.p, d_svh_g.p, kg, 0};
  const DenseExl3Matrix mu{d_tu.p, d_suh_u.p, d_svh_u.p, ku, 0};
  const DenseExl3Matrix md{d_td.p, d_suh_d.p, d_svh_d.p, kd, 0};

  // Decode workspace (sized for R=8 and max split S=8).
  const int s_gu = DenseExl3Split(in_dim, 8), s_dn = DenseExl3Split(inter, 8);
  DevBuf<LinJob> d_jobs(3);
  DevBuf<GemvItem> d_gu_items((size_t)2 * s_gu * (inter / 128)), d_dn_items((size_t)s_dn * (in_dim / 128));
  DevBuf<XfItem> d_in_items((size_t)2 * 8 * (in_dim / 128)), d_gu_out((size_t)2 * 8 * (inter / 128));
  DevBuf<XfItem> d_dn_out((size_t)8 * (in_dim / 128));
  DevBuf<__half> d_xh_g((size_t)8 * in_dim), d_xh_u((size_t)8 * in_dim), d_xh_d((size_t)8 * inter);
  DevBuf<float> d_pgu((size_t)2 * s_gu * 8 * inter), d_pdn((size_t)s_dn * 8 * in_dim);
  DevBuf<float> d_go((size_t)8 * inter), d_uo((size_t)8 * inter);
  DenseExl3DecodeWorkspace dws{d_jobs.p, d_gu_items.p, d_dn_items.p, d_in_items.p, d_gu_out.p, d_dn_out.p,
                               d_xh_g.p, d_xh_u.p, d_xh_d.p, d_pgu.p, d_pdn.p, d_go.p, d_uo.p};

  // Prefill workspace for kPrefillR=130.
  const std::vector<HalfGemmJob> gu_probe = {{nullptr, nullptr, in_dim, inter, kPrefillR, kPrefillR},
                                             {nullptr, nullptr, in_dim, inter, kPrefillR, kPrefillR}};
  const std::vector<HalfGemmJob> dn_probe = {{nullptr, nullptr, inter, in_dim, kPrefillR, kPrefillR}};
  const size_t n_gu_pf = HalfItems(gu_probe, HalfGroupFor(inter)).size();
  const size_t n_dn_pf = HalfItems(dn_probe, HalfGroupFor(in_dim)).size();
  DevBuf<LinJob> pf_jobs(3);
  DevBuf<HalfGemmJob> pf_hjobs(3);
  DevBuf<Exl3GemmItem> pf_gu_items(n_gu_pf), pf_dn_items(n_dn_pf);
  DevBuf<__half> pf_xh_g((size_t)kPrefillR * in_dim), pf_xh_u((size_t)kPrefillR * in_dim);
  DevBuf<__half> pf_xh_d((size_t)kPrefillR * inter);
  DevBuf<__half> pf_wc_g((size_t)in_dim * inter), pf_wc_u((size_t)in_dim * inter), pf_wc_d((size_t)inter * in_dim);
  DevBuf<float> pf_go((size_t)kPrefillR * inter), pf_uo((size_t)kPrefillR * inter);
  DenseExl3PrefillWorkspace pws{pf_jobs.p, pf_hjobs.p, pf_gu_items.p, pf_dn_items.p,
                                pf_xh_g.p, pf_xh_u.p, pf_xh_d.p, pf_wc_g.p, pf_wc_u.p, pf_wc_d.p,
                                pf_go.p, pf_uo.p};

  // Decode R=1..8 row invariance.
  std::vector<float> r1_rows((size_t)8 * in_dim);
  for (int r = 0; r < 8; ++r) {
    LaunchDenseSwigluExl3Decode(mg, mu, md, in_dim, inter, 1, d_x.p + (size_t)r * in_dim, in_dim,
                                d_out_dec.p, in_dim, dws);
    const auto g = d_out_dec.Download();
    std::memcpy(r1_rows.data() + (size_t)r * in_dim, g.data(), sizeof(float) * in_dim);
  }
  bool dec_row_inv = true;
  for (int R = 1; R <= 8; ++R) {
    LaunchDenseSwigluExl3Decode(mg, mu, md, in_dim, inter, R, d_x.p, in_dim, d_out_dec.p, in_dim, dws);
    const auto g = d_out_dec.Download();
    if (std::memcmp(g.data(), r1_rows.data(), sizeof(float) * R * in_dim) != 0) dec_row_inv = false;
  }

  // Bulk prefill R=130 via HalfGemmOutKernel<1>, then compare rows 0..7 against decode R=1..8
  // AND compare row 129 against CPU DenseSwiGluRowF32 using the exact decoded FP16 matrices w_copy_*!
  LaunchDenseSwigluExl3Prefill(mg, mu, md, in_dim, inter, kPrefillR, d_x.p, in_dim, d_out_pf.p, in_dim, pws);
  const auto pf = d_out_pf.Download();
  float max_dec_vs_pf = 0.f;
  for (size_t i = 0; i < r1_rows.size(); ++i) max_dec_vs_pf = std::max(max_dec_vs_pf, std::fabs(pf[i] - r1_rows[i]));

  // Independent CPU reference via DenseSwiGluRowF32 on the EXL3-reconstructed effective dense matrices
  // W_eff = diag(svh) * H_O * W_hat^T * H_I * diag(suh), checked on rows 0 and 129.
  auto reconstruct_mat = [](const std::vector<__half>& wc, const std::vector<__half>& suh,
                            const std::vector<__half>& svh, int I, int O) {
    // First unpack W_hat[O][I] from HalfCopyIndex(a, o, O) = ((a * O + o) * 16 + k_in_16).
    std::vector<float> tmp((size_t)O * I, 0.f);
    for (int o = 0; o < O; ++o) {
      for (int a = 0; a < I / 16; ++a) {
        const size_t base = HalfCopyIndex(a, o, O);
        for (int e = 0; e < 16; ++e) tmp[(size_t)o * I + a * 16 + e] = __half2float(wc[base + e]);
      }
      // Apply H_I * diag(suh) along input blocks of 128 on each row o of W_hat^T.
      for (int blk = 0; blk < I; blk += 128) {
        float v[128];
        for (int e = 0; e < 128; ++e) v[e] = tmp[(size_t)o * I + blk + e];
        HostWht128(v);
        for (int e = 0; e < 128; ++e) tmp[(size_t)o * I + blk + e] = v[e] * kHadNorm * __half2float(suh[blk + e]);
      }
    }
    // Apply diag(svh) * H_O along output blocks of 128 on each column k.
    for (int k = 0; k < I; ++k) {
      for (int blk = 0; blk < O; blk += 128) {
        float v[128];
        for (int e = 0; e < 128; ++e) v[e] = tmp[(size_t)(blk + e) * I + k];
        HostWht128(v);
        for (int e = 0; e < 128; ++e) tmp[(size_t)(blk + e) * I + k] = v[e] * kHadNorm * __half2float(svh[blk + e]);
      }
    }
    return tmp;
  };
  const auto wg_eff = reconstruct_mat(pf_wc_g.Download(), suh_g, svh_g, in_dim, inter);
  const auto wu_eff = reconstruct_mat(pf_wc_u.Download(), suh_u, svh_u, in_dim, inter);
  const auto wd_eff = reconstruct_mat(pf_wc_d.Download(), suh_d, svh_d, inter, in_dim);

  float max_cpu_err = 0.f;
  for (int row : {0, 7, 128, 129}) {
    std::vector<float> x_h(in_dim), ref_row(in_dim, 0.f);
    for (int i = 0; i < in_dim; ++i) x_h[i] = __half2float(__float2half(h_x[(size_t)row * in_dim + i]));
    DenseSwiGluRowF32(x_h.data(), wg_eff.data(), wu_eff.data(), wd_eff.data(), in_dim, inter, ref_row.data());
    for (int i = 0; i < in_dim; ++i)
      max_cpu_err = std::max(max_cpu_err, std::fabs(pf[(size_t)row * in_dim + i] - ref_row[i]));
  }

  Expect(dec_row_inv && max_dec_vs_pf < 1e-3f && max_cpu_err < 2e-2f,
         "EXL3 dense SwiGLU K=(" + std::to_string(kg) + "," + std::to_string(ku) + "," + std::to_string(kd) +
             ") (" + std::to_string(in_dim) + "x" + std::to_string(inter) + "): R=1..8 bit-invariant, "
             "dec_vs_pf=" + std::to_string(max_dec_vs_pf) + ", vs_cpu=" + std::to_string(max_cpu_err));
}

}  // namespace

int main() {
  std::printf("qwen4_dense_kernels_test: CRUCIBLE_QSA_POOL_BF16=%d\n", CRUCIBLE_QSA_POOL_BF16);
  TestQsaDenseVariant<16, 128>("QSA idx_heads=16 idx_dim=128");
  TestQsaDenseVariant<16, 256>("QSA idx_heads=16 idx_dim=256");
  TestGdnOutputGateParity();
  TestDenseSwigluBf16(256, 384);
  TestDenseSwigluBf16(512, 1024);
  TestDenseSwigluFp8(256, 384);
  TestDenseSwigluFp8(512, 1024);
  TestDenseSwigluExl3Triple(256, 384, 3, 5, 8);
  TestDenseSwigluExl3Triple(256, 384, 2, 7, 4);
  TestDenseSwigluExl3Triple(256, 256, 6, 6, 6);
  // Regression (R1 M3): inter=4096 exercises split-K S_dn=2 across R=1..8 with bit-exact row invariance.
  TestDenseSwigluExl3Triple(256, 4096, 4, 5, 3);
  if (g_fails != 0) {
    std::printf("qwen4_dense_kernels_test: FAIL (%d failures)\n", g_fails);
    return 1;
  }
  std::printf("qwen4_dense_kernels_test: PASS\n");
  return 0;
}
