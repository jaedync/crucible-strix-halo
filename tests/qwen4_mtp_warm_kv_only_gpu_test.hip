// GPU unit test: verify KV-only LaunchQsaPrefillCache (kv_only=true, skipping Q and IQ prep units)
// produces bit-exact K, V, ik_raw, and ik_pool caches vs full LaunchQsaPrefillCache (kv_only=false)
// across compact and full raw storage, FP32 and BF16 ik_pool, and unaligned chunk boundaries.
#define QWEN4_MODEL_TARGET 1
#include "../engine/layers/kernels/prefill_qsa.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace crucible;

namespace {
template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) {
    HIP_OK(hipMalloc(&p, count * sizeof(T)));
    HIP_OK(hipMemset(p, 0, count * sizeof(T)));
  }
  ~DevBuf() { if (p) HIP_OK_CLEANUP(hipFree(p)); }
  void CopyFrom(const std::vector<T>& src) {
    assert(src.size() == n);
    HIP_OK(hipMemcpy(p, src.data(), n * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> ToHost() const {
    std::vector<T> dst(n);
    HIP_OK(hipMemcpy(dst.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return dst;
  }
};

void CheckCase(int ctx, int pos0, int R, int raw_slots, bool pool_bf16) {
  std::vector<float> h_q(size_t(R) * kQsaQWidth), h_k(size_t(R) * kQsaKvWidth),
      h_v(size_t(R) * kQsaKvWidth), h_idx(size_t(R) * kQsaIdxWidth);
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::sin(float(i * 13 + 1)) * 0.5f;
  for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = std::cos(float(i * 7 + 3)) * 0.7f;
  for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = std::sin(float(i * 11 + 5)) * 0.6f;
  for (size_t i = 0; i < h_idx.size(); ++i) h_idx[i] = std::cos(float(i * 17 + 2)) * 0.8f;

  std::vector<float> h_qn(256, 1.05f), h_kn(256, 0.95f), h_iqn(128, 1.1f), h_ikn(128, 0.9f);
  for (int i = 0; i < 256; ++i) { h_qn[i] += 0.001f * i; h_kn[i] += 0.0015f * i; }
  for (int i = 0; i < 128; ++i) { h_iqn[i] += 0.002f * i; h_ikn[i] += 0.0025f * i; }

  DevBuf<float> d_q_full(h_q.size()), d_k(h_k.size()), d_v(h_v.size()),
      d_idx_full(h_idx.size()), d_idx_kv(h_idx.size()),
      d_qn(256), d_kn(256), d_iqn(128), d_ikn(128);
  d_q_full.CopyFrom(h_q);
  d_k.CopyFrom(h_k);
  d_v.CopyFrom(h_v);
  d_idx_full.CopyFrom(h_idx);
  d_idx_kv.CopyFrom(h_idx);
  d_qn.CopyFrom(h_qn);
  d_kn.CopyFrom(h_kn);
  d_iqn.CopyFrom(h_iqn);
  d_ikn.CopyFrom(h_ikn);

  const size_t raw_floats = size_t(raw_slots ? raw_slots : ctx) * kIdxDim;
  const size_t pool_bytes = QsaPoolBytes(ctx, pool_bf16);
  std::vector<float> seed_raw(raw_floats);
  for (size_t i = 0; i < raw_floats; ++i) seed_raw[i] = std::sin(float(i * 5 + 9)) * 0.3f;

  DevBuf<__half> k_ref(size_t(ctx) * kQsaKvWidth), v_ref(size_t(ctx) * kQsaKvWidth);
  DevBuf<__half> k_kv(size_t(ctx) * kQsaKvWidth), v_kv(size_t(ctx) * kQsaKvWidth);
  DevBuf<float> raw_ref(raw_floats), raw_kv(raw_floats);
  DevBuf<uint8_t> pool_ref(pool_bytes), pool_kv(pool_bytes);
  raw_ref.CopyFrom(seed_raw);
  raw_kv.CopyFrom(seed_raw);

  const float* rope = PlainRopeTable();
  const int sstride = (ctx + 3) / 4;

  QsaArgs ref{};
  ref.q = d_q_full.p; ref.k = d_k.p; ref.v = d_v.p; ref.idx = d_idx_full.p;
  ref.q_norm1 = d_qn.p; ref.k_norm1 = d_kn.p; ref.iq_norm1 = d_iqn.p; ref.ik_norm1 = d_ikn.p;
  ref.c = QsaCache{k_ref.p, v_ref.p, raw_ref.p, reinterpret_cast<QsaPoolElem*>(pool_ref.p), raw_slots, pool_bf16};
  ref.sstride = sstride; ref.pos0 = pos0; ref.R = R; ref.rope = rope;

  QsaArgs kv = ref;
  kv.q = nullptr;  // Prove KV-only never touches a.q!
  kv.idx = d_idx_kv.p;
  kv.c = QsaCache{k_kv.p, v_kv.p, raw_kv.p, reinterpret_cast<QsaPoolElem*>(pool_kv.p), raw_slots, pool_bf16};

  prefill::LaunchQsaPrefillCache(ref, nullptr, false, false);
  prefill::LaunchQsaPrefillCache(kv, nullptr, true, true);
  HIP_OK(hipDeviceSynchronize());

  const auto hk_ref = k_ref.ToHost(), hk_kv = k_kv.ToHost();
  const auto hv_ref = v_ref.ToHost(), hv_kv = v_kv.ToHost();
  const auto hr_ref = raw_ref.ToHost(), hr_kv = raw_kv.ToHost();
  const auto hp_ref = pool_ref.ToHost(), hp_kv = pool_kv.ToHost();

  assert(std::memcmp(hk_ref.data(), hk_kv.data(), hk_ref.size() * sizeof(__half)) == 0);
  assert(std::memcmp(hv_ref.data(), hv_kv.data(), hv_ref.size() * sizeof(__half)) == 0);
  assert(std::memcmp(hr_ref.data(), hr_kv.data(), hr_ref.size() * sizeof(float)) == 0);
  assert(std::memcmp(hp_ref.data(), hp_kv.data(), hp_ref.size()) == 0);
  // Also prove KV-only never modifies IQ rows (dims 0..511 of idx).
  const auto hidx_kv = d_idx_kv.ToHost();
  assert(std::memcmp(hidx_kv.data(), h_idx.data(), h_idx.size() * sizeof(float)) == 0);
}
}  // namespace

int main() {
  for (bool bf16 : {false, true}) {
    for (int raw_slots : {0, kQsaRawSlots}) {
      CheckCase(512, 0, 1, raw_slots, bf16);
      CheckCase(512, 3, 5, raw_slots, bf16);
      CheckCase(512, 13, 64, raw_slots, bf16);
      CheckCase(4096, 1021, 983, raw_slots, bf16);
      CheckCase(4096, 0, 2048, raw_slots, bf16);
    }
  }
  std::puts("qwen4_mtp_warm_kv_only_gpu_test: PASS");
  return 0;
}
