// GPU bit-exactness test for KV-only MTP catch-up (MtpAttentionKvOnly / MtpAttentionLastRow).
// Verifies across short (<2048) and long (>2048 sparse selection) contexts, 4-token pool boundaries,
// R in {2, 3, 4, 7, 8}, and both BF16 and FP32 indexer pools that:
//   1. Scored KV-only catch-up (LaunchQsaPrefillCache on rows 0..R-2 + R=1 QsaPrepKernel<Tail=true> +
//      LaunchQsaSelect + QsaAttnTailKernel on row R-1) matches full R-row QsaPrep + QsaPool +
//      LaunchQsaSelect + LaunchQsaAttn BIT-FOR-BIT on K/V/ik_pool/ik_raw caches and output row R-1.
//   2. Unscored KV-only catch-up (LaunchQsaPrefillCache on all R rows) matches full R-row QsaPrep +
//      QsaPool BIT-FOR-BIT on K/V/ik_pool/ik_raw caches.
// Build (Qwen4): hipcc -O3 -std=c++20 -DQWEN4_MODEL_TARGET=1 --offload-arch=gfx1151 -o build/tests/qsa_mtp_kv_only_test tests/qsa_mtp_kv_only_test.hip
#include "../engine/layers/kernels/prefill_qsa.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace crucible;
using namespace crucible::prefill;

namespace {

int g_failures = 0;

void Check(bool ok, const std::string& msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    ++g_failures;
  }
}

template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) {
    HIP_OK(hipMalloc(&p, n * sizeof(T)));
    HIP_OK(hipMemset(p, 0, n * sizeof(T)));
  }
  ~DevBuf() { HIP_OK_CLEANUP(hipFree(p)); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void Zero() { HIP_OK(hipMemset(p, 0, n * sizeof(T))); }
  void Put(const std::vector<T>& v) {
    HIP_OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Get() const {
    std::vector<T> v(n);
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

std::vector<float> RandFloats(size_t n, uint32_t seed, float scale = 1.f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.f, scale);
  std::vector<float> out(n);
  for (float& x : out) x = dist(rng);
  return out;
}

std::vector<__half> RandHalfs(size_t n, uint32_t seed, float scale = 0.5f) {
  const auto f = RandFloats(n, seed, scale);
  std::vector<__half> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = __float2half(f[i]);
  return out;
}

void RunCase(int pos0, int R, bool pool_bf16, uint32_t seed) {
  const int ctx = ((pos0 + R + 128) / 128 + 1) * 128;
  const int sstride = ctx / 4;
  const int raw_slots = kQsaRawSlots;
  const size_t kv_elems = static_cast<size_t>(ctx) * kQsaKvWidth;
  const size_t pool_elems = QsaPoolElems(ctx);
  const size_t raw_elems = static_cast<size_t>(raw_slots) * kIdxDim;

  DevBuf<float> rope((1 + kYarnTables) * kRopeTableFloats);
  FillRopeTables(rope.p);

  const auto q_norm_h = RandFloats(kHeadDim, seed + 1, 0.2f);
  const auto k_norm_h = RandFloats(kHeadDim, seed + 2, 0.2f);
  const auto iq_norm_h = RandFloats(kIdxDim, seed + 3, 0.2f);
  const auto ik_norm_h = RandFloats(kIdxDim, seed + 4, 0.2f);
  const auto suh_o_h = RandHalfs(kQsaOutWidth, seed + 5, 0.5f);

  DevBuf<float> q_norm(kHeadDim), k_norm(kHeadDim), iq_norm(kIdxDim), ik_norm(kIdxDim);
  DevBuf<__half> suh_o(kQsaOutWidth);
  q_norm.Put(q_norm_h);
  k_norm.Put(k_norm_h);
  iq_norm.Put(iq_norm_h);
  ik_norm.Put(ik_norm_h);
  suh_o.Put(suh_o_h);

  // Pre-populate KV/pool/raw cache identically for both paths up to pos0.
  const auto init_k = RandHalfs(kv_elems, seed + 10, 0.5f);
  const auto init_v = RandHalfs(kv_elems, seed + 11, 0.5f);
  const auto init_raw = RandFloats(raw_elems, seed + 12, 0.5f);
  const auto init_pool_f32 = RandFloats(pool_elems, seed + 13, 0.5f);
  std::vector<uint16_t> init_pool_bf16(pool_elems);
  for (size_t i = 0; i < pool_elems; ++i) init_pool_bf16[i] = FloatToBf16Rne(init_pool_f32[i]);

  // Input projections for R rows.
  const auto q_in = RandFloats(static_cast<size_t>(R) * kQsaQWidth, seed + 20, 0.5f);
  const auto k_in = RandFloats(static_cast<size_t>(R) * kQsaKvWidth, seed + 21, 0.5f);
  const auto v_in = RandFloats(static_cast<size_t>(R) * kQsaKvWidth, seed + 22, 0.5f);
  const auto idx_in = RandFloats(static_cast<size_t>(R) * kQsaIdxWidth, seed + 23, 0.5f);

  DevBuf<float> q_dev(q_in.size()), k_dev(k_in.size()), v_dev(v_in.size()), idx_dev(idx_in.size());
  DevBuf<float> scores(static_cast<size_t>(R) * sstride);
  DevBuf<int> sel(static_cast<size_t>(R) * kSelBlocks), nsel(R);
  DevBuf<float> scratch(QsaScratchFloats(R));
  DevBuf<unsigned> sync(2 * kKvHeads);
  DevBuf<float> ctx_ref(static_cast<size_t>(R) * kQsaOutWidth), ctx_kv(kQsaOutWidth);
  DevBuf<__half> xh_ref(static_cast<size_t>(R) * kQsaOutWidth);
  DevBuf<__half> xh_kv(kQsaOutWidth);

  auto make_args = [&](QsaCache c, __half* xh_o, int rows, int p0) {
    QsaArgs a{};
    a.rope = rope.p;
    a.q = q_dev.p;
    a.k = k_dev.p;
    a.v = v_dev.p;
    a.idx = idx_dev.p;
    a.q_norm1 = q_norm.p;
    a.k_norm1 = k_norm.p;
    a.iq_norm1 = iq_norm.p;
    a.ik_norm1 = ik_norm.p;
    a.c = c;
    a.scores = scores.p;
    a.sstride = sstride;
    a.sel = sel.p;
    a.nsel = nsel.p;
    a.suh_o = suh_o.p;
    a.xh_o = xh_o;
    a.pos0 = p0;
    a.R = rows;
    return a;
  };

  // --- Reference: full R-row QSA attention ---
  DevBuf<__half> ref_k(kv_elems), ref_v(kv_elems);
  DevBuf<float> ref_raw(raw_elems), ref_pool_f32(pool_elems);
  DevBuf<uint16_t> ref_pool_bf16(pool_elems);
  ref_k.Put(init_k);
  ref_v.Put(init_v);
  ref_raw.Put(init_raw);
  ref_pool_f32.Put(init_pool_f32);
  ref_pool_bf16.Put(init_pool_bf16);
  q_dev.Put(q_in);
  k_dev.Put(k_in);
  v_dev.Put(v_in);
  idx_dev.Put(idx_in);
  scores.Zero();
  sel.Zero();
  nsel.Zero();
  xh_ref.Zero();

  QsaCache ref_c{.k = ref_k.p,
                 .v = ref_v.p,
                 .ik_raw = ref_raw.p,
                 .ik_pool = pool_bf16 ? reinterpret_cast<QsaPoolElem*>(ref_pool_bf16.p)
                                      : reinterpret_cast<QsaPoolElem*>(ref_pool_f32.p),
                 .raw_slots = raw_slots,
                 .pool_bf16 = pool_bf16};
  QsaArgs a_ref = make_args(ref_c, xh_ref.p, R, pos0);
  a_ref.context = ctx_ref.p;
  QsaPrepKernel<<<dim3(kQsaPrepUnits, R), 256>>>(a_ref);
  if (pool_bf16) QsaPoolKernel<QsaArgs, true><<<1, 256>>>(a_ref);
  else QsaPoolKernel<QsaArgs, false><<<1, 256>>>(a_ref);
  LaunchQsaRetainRaw(a_ref);
  LaunchQsaSelect(a_ref, scratch.p);
  LaunchQsaAttn(a_ref, scratch.p);
  HIP_OK(hipDeviceSynchronize());

  // --- Candidate 1: KV-only catch-up (0..R-2) + R=1 tail on row R-1 ---
  DevBuf<__half> kv_k(kv_elems), kv_v(kv_elems);
  DevBuf<float> kv_raw(raw_elems), kv_pool_f32(pool_elems);
  DevBuf<uint16_t> kv_pool_bf16(pool_elems);
  kv_k.Put(init_k);
  kv_v.Put(init_v);
  kv_raw.Put(init_raw);
  kv_pool_f32.Put(init_pool_f32);
  kv_pool_bf16.Put(init_pool_bf16);
  // Only row R-1's query is populated in q_dev[0]; rows 0..R-2 are never projected or read!
  std::vector<float> q_last_only(q_in.size(), NAN);
  std::copy(q_in.begin() + static_cast<ptrdiff_t>(R - 1) * kQsaQWidth, q_in.end(), q_last_only.begin());
  q_dev.Put(q_last_only);
  k_dev.Put(k_in);
  v_dev.Put(v_in);
  idx_dev.Put(idx_in);
  scores.Zero();
  sel.Zero();
  nsel.Zero();
  sync.Zero();
  xh_kv.Zero();

  QsaCache kv_c{.k = kv_k.p,
                .v = kv_v.p,
                .ik_raw = kv_raw.p,
                .ik_pool = pool_bf16 ? reinterpret_cast<QsaPoolElem*>(kv_pool_bf16.p)
                                     : reinterpret_cast<QsaPoolElem*>(kv_pool_f32.p),
                .raw_slots = raw_slots,
                .pool_bf16 = pool_bf16};
  const QsaArgs a_kv = make_args(kv_c, xh_kv.p, R - 1, pos0);
  LaunchQsaPrefillCache(a_kv, nullptr, true);

  QsaArgs a_last = make_args(kv_c, xh_kv.p, 1, pos0 + R - 1);
  a_last.context = ctx_kv.p;
  a_last.k = k_dev.p + static_cast<size_t>(R - 1) * kQsaKvWidth;
  a_last.v = v_dev.p + static_cast<size_t>(R - 1) * kQsaKvWidth;
  a_last.idx = idx_dev.p + static_cast<size_t>(R - 1) * kQsaIdxWidth;
  if (pool_bf16) QsaPrepKernel<QsaArgs, 0, true, true, true><<<dim3(kQsaPrepUnits, 1), 256>>>(a_last);
  else QsaPrepKernel<QsaArgs, 0, true, true, false><<<dim3(kQsaPrepUnits, 1), 256>>>(a_last);
  LaunchQsaRetainRaw(a_last);
  if ((pos0 + R) / 4 > kSelBlocks) LaunchQsaSelect(a_last, scratch.p);
  QsaAttnTailKernel<<<dim3(kKvHeads, 1, kQsaSplits), kQsaGqa * 32>>>(a_last, scratch.p, sync.p);
  HIP_OK(hipDeviceSynchronize());

  const std::string tag =
      "pos0=" + std::to_string(pos0) + " R=" + std::to_string(R) + " bf16=" + std::to_string(pool_bf16);

  const auto ref_k_h = ref_k.Get(), kv_k_h = kv_k.Get();
  const auto ref_v_h = ref_v.Get(), kv_v_h = kv_v.Get();
  const auto ref_raw_h = ref_raw.Get(), kv_raw_h = kv_raw.Get();
  Check(std::memcmp(ref_k_h.data(), kv_k_h.data(), ref_k_h.size() * sizeof(__half)) == 0, tag + " K cache mismatch");
  Check(std::memcmp(ref_v_h.data(), kv_v_h.data(), ref_v_h.size() * sizeof(__half)) == 0, tag + " V cache mismatch");
  Check(std::memcmp(ref_raw_h.data(), kv_raw_h.data(), ref_raw_h.size() * sizeof(float)) == 0,
        tag + " ik_raw mismatch");
  if (pool_bf16) {
    const auto rp = ref_pool_bf16.Get(), kp = kv_pool_bf16.Get();
    Check(std::memcmp(rp.data(), kp.data(), rp.size() * sizeof(uint16_t)) == 0, tag + " ik_pool bf16 mismatch");
  } else {
    const auto rp = ref_pool_f32.Get(), kp = kv_pool_f32.Get();
    Check(std::memcmp(rp.data(), kp.data(), rp.size() * sizeof(float)) == 0, tag + " ik_pool f32 mismatch");
  }

  const auto ref_ctx = ctx_ref.Get(), kv_ctx = ctx_kv.Get();
  Check(std::memcmp(ref_ctx.data() + static_cast<size_t>(R - 1) * kQsaOutWidth, kv_ctx.data(),
                    kQsaOutWidth * sizeof(float)) == 0, tag + " raw attention context");
  for (auto count : sync.Get()) Check(count == 0, tag + " tail counter reset");
  const auto ref_out = xh_ref.Get(), kv_out = xh_kv.Get();
  const __half* ref_last = ref_out.data() + static_cast<size_t>(R - 1) * kQsaOutWidth;
  Check(std::memcmp(ref_last, kv_out.data(), kQsaOutWidth * sizeof(__half)) == 0,
        tag + " output row R-1 not bit-exact");

  // --- Candidate 2: Unscored KV-only for all R rows (MtpAttentionKvOnly) ---
  kv_k.Put(init_k);
  kv_v.Put(init_v);
  kv_raw.Put(init_raw);
  kv_pool_f32.Put(init_pool_f32);
  kv_pool_bf16.Put(init_pool_bf16);
  std::vector<float> q_nan(q_in.size(), NAN);
  q_dev.Put(q_nan);  // q is completely unread in KV-only mode
  k_dev.Put(k_in);
  v_dev.Put(v_in);
  idx_dev.Put(idx_in);
  const QsaArgs a_all_kv = make_args(kv_c, xh_kv.p, R, pos0);
  LaunchQsaPrefillCache(a_all_kv, nullptr, true);
  HIP_OK(hipDeviceSynchronize());

  const auto kv2_k = kv_k.Get(), kv2_v = kv_v.Get();
  const auto kv2_raw = kv_raw.Get();
  Check(std::memcmp(ref_k_h.data(), kv2_k.data(), ref_k_h.size() * sizeof(__half)) == 0,
        tag + " unscored K cache mismatch");
  Check(std::memcmp(ref_v_h.data(), kv2_v.data(), ref_v_h.size() * sizeof(__half)) == 0,
        tag + " unscored V cache mismatch");
  Check(std::memcmp(ref_raw_h.data(), kv2_raw.data(), ref_raw_h.size() * sizeof(float)) == 0,
        tag + " unscored ik_raw mismatch");
  if (pool_bf16) {
    const auto rp = ref_pool_bf16.Get(), kp = kv_pool_bf16.Get();
    Check(std::memcmp(rp.data(), kp.data(), rp.size() * sizeof(uint16_t)) == 0,
          tag + " unscored ik_pool bf16 mismatch");
  } else {
    const auto rp = ref_pool_f32.Get(), kp = kv_pool_f32.Get();
    Check(std::memcmp(rp.data(), kp.data(), rp.size() * sizeof(float)) == 0,
          tag + " unscored ik_pool f32 mismatch");
  }
}

}  // namespace

int main() {
  uint32_t seed = 100;
  for (bool pool_bf16 : {true, false}) {
    for (int pos0 : {0, 1, 3, 17, 1023, 2050, 4095}) {
      for (int R : {2, 3, 4, 7, 8}) {
        RunCase(pos0, R, pool_bf16, seed);
        seed += 37;
      }
    }
  }
  if (g_failures > 0) {
    std::fprintf(stderr, "qsa_mtp_kv_only_test FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::puts("qsa_mtp_kv_only_test PASS (70 cases bit-exact)");
  return 0;
}
