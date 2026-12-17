// GPU parity cases for the fused Hyper-Connection pass (engine/model/deepseekv41/hc_fused.h).
// Each case runs the existing default-mode 4-kernel sequence (Dsv41HcPostResKernel, Dsv41HcTileKernel,
// Dsv41HcSinkhornFinalizeKernel, Dsv41HcPreMixRmsNormKernel, with the launch shapes of gpu_model.h) and
// RunHcPostResMixPreNormFused on the same device inputs, then compares h_nxt, sub_in, pre, post, comb, part and
// inv with memcmp. The two output sets start from different fill bytes, so an unwritten element also fails.
// Include after gpu_model.h (or gpu_kernels.h + prefill_wmma.h) in test_deepseekv41_prefill_v0452_gpu.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "../../engine/model/deepseekv41/gpu_kernels.h"
#include "../../engine/model/deepseekv41/hc_fused.h"
#include "../../engine/model/deepseekv41/prefill_wmma.h"

namespace v0452_hc_fused {

namespace hf = crucible::deepseekv41::hc_fused;

// Owns one device float array. A failed hipMalloc leaves p null; the case reports it and stops.
class DevFloats {
 public:
  explicit DevFloats(size_t n) : n_(n) {
    if (hipMalloc(reinterpret_cast<void**>(&p_), n * sizeof(float)) != hipSuccess) p_ = nullptr;
  }
  ~DevFloats() {
    if (p_ && hipFree(p_) != hipSuccess) std::fprintf(stderr, "v0452_hc_fused: hipFree failed\n");
  }
  DevFloats(const DevFloats&) = delete;
  DevFloats& operator=(const DevFloats&) = delete;
  float* get() const { return p_; }
  size_t size() const { return n_; }

 private:
  float* p_ = nullptr;
  size_t n_ = 0;
};

inline bool HipOk(hipError_t err, const char* what, int& failures) {
  if (err == hipSuccess) return true;
  std::fprintf(stderr, "FAIL hc_fused: %s: %s\n", what, hipGetErrorString(err));
  ++failures;
  return false;
}

inline bool Upload(const DevFloats& d, const std::vector<float>& h, hipStream_t s, int& failures) {
  return HipOk(hipMemcpyAsync(d.get(), h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice, s), "upload",
               failures);
}

inline bool Download(const DevFloats& d, std::vector<float>& h, hipStream_t s, int& failures) {
  h.resize(d.size());
  return HipOk(hipMemcpyAsync(h.data(), d.get(), d.size() * sizeof(float), hipMemcpyDeviceToHost, s), "download",
               failures);
}

struct HcFusedGeometry {
  static constexpr int kHc = 4, kDim = 5120, kIters = 20;
  static constexpr float kHcEps = 1e-6f, kNormEps = 1e-6f;
};

// Inputs of one case. The residual is BF16-rounded as Dsv41HcPostResKernel leaves it between sublayers.
struct HcFusedInputs {
  std::vector<float> sub, h_cur, post, comb, fn, scale, base, pre_mix, norm_w;
};

inline HcFusedInputs MakeHcFusedInputs(int rows, uint32_t seed, bool edge) {
  using G = HcFusedGeometry;
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  const size_t R = static_cast<size_t>(rows), D = G::kDim;
  auto act = [&](float scale) {
    if (edge) {
      switch (rng() % 8u) {
        case 0: return 0.0f;
        case 1: return -0.0f;
        case 2: return 1e-40f;    // subnormal
        case 3: return -7.5e14f;  // large, finite after 20480 squares
        default: break;
      }
    }
    return scale * nd(rng);
  };
  HcFusedInputs in;
  in.sub.resize(R * D);
  for (auto& v : in.sub) v = act(2.0f);
  in.h_cur.resize(R * G::kHc * D);
  for (auto& v : in.h_cur) v = hf::RoundBf16(act(1.0f));
  in.post.resize(R * 4);
  for (auto& v : in.post) v = 2.0f * u01(rng);
  in.comb.resize(R * 16);
  for (auto& v : in.comb) v = u01(rng);
  in.fn.resize(static_cast<size_t>(hf::kMix) * G::kHc * D);
  for (auto& v : in.fn) v = 0.02f * nd(rng);
  in.scale = {0.5f + u01(rng), 0.5f + u01(rng), 0.5f + u01(rng)};
  in.base.resize(hf::kMix);
  for (auto& v : in.base) v = 0.1f * nd(rng);
  in.pre_mix.resize(R * 4);
  for (auto& v : in.pre_mix) v = u01(rng) + 1e-6f;
  in.norm_w.resize(D);
  for (auto& v : in.norm_w) v = 1.0f + 0.1f * nd(rng);
  return in;
}

// One output set: h_nxt, sub_in, pre, post, comb, part, inv.
struct HcFusedOutputs {
  DevFloats h, sub_in, pre, post, comb, part, inv;
  explicit HcFusedOutputs(size_t rows)
      : h(rows * HcFusedGeometry::kHc * HcFusedGeometry::kDim),
        sub_in(rows * HcFusedGeometry::kDim),
        pre(rows * 4),
        post(rows * 4),
        comb(rows * 16),
        part(rows * hf::kMix),
        inv(rows) {}
  bool Valid() const { return h.get() && sub_in.get() && pre.get() && post.get() && comb.get() && part.get() && inv.get(); }
  bool Fill(int byte, hipStream_t s, int& failures) const {
    for (const DevFloats* d : {&h, &sub_in, &pre, &post, &comb, &part, &inv}) {
      if (!HipOk(hipMemsetAsync(d->get(), byte, d->size() * sizeof(float), s), "memset", failures)) return false;
    }
    return true;
  }
};

struct HcFusedDeviceInputs {
  DevFloats sub, h_cur, post, comb, fn, scale, base, pre_mix, norm_w;
  explicit HcFusedDeviceInputs(const HcFusedInputs& in)
      : sub(in.sub.size()), h_cur(in.h_cur.size()), post(in.post.size()), comb(in.comb.size()), fn(in.fn.size()),
        scale(in.scale.size()), base(in.base.size()), pre_mix(in.pre_mix.size()), norm_w(in.norm_w.size()) {}
  bool Valid() const {
    return sub.get() && h_cur.get() && post.get() && comb.get() && fn.get() && scale.get() && base.get() &&
           pre_mix.get() && norm_w.get();
  }
  bool UploadAll(const HcFusedInputs& in, hipStream_t s, int& failures) const {
    return Upload(sub, in.sub, s, failures) && Upload(h_cur, in.h_cur, s, failures) &&
           Upload(post, in.post, s, failures) && Upload(comb, in.comb, s, failures) && Upload(fn, in.fn, s, failures) &&
           Upload(scale, in.scale, s, failures) && Upload(base, in.base, s, failures) &&
           Upload(pre_mix, in.pre_mix, s, failures) && Upload(norm_w, in.norm_w, s, failures);
  }
};

// The existing default-mode sequence with the launch shapes of gpu_model.h (Dsv41HcPostResKernel and
// RunHcMixesAndPreNormGpu on its Dsv41HcTileKernel branch).
inline bool RunExistingHcSequence(const HcFusedDeviceInputs& d, int rows, const HcFusedOutputs& o, hipStream_t s,
                                  int& failures) {
  using namespace crucible::deepseekv41;
  using G = HcFusedGeometry;
  const unsigned urows = static_cast<unsigned>(rows);
  hipLaunchKernelGGL(Dsv41HcPostResKernel, dim3(urows * G::kHc), dim3(256), 0, s, d.sub.get(), d.h_cur.get(),
                     d.post.get(), d.comb.get(), rows, G::kHc, G::kDim, 1, o.h.get());
  hipLaunchKernelGGL(Dsv41HcTileKernel, dim3(4, (urows + 3) / 4), dim3(256), 0, s, o.h.get(), d.fn.get(), rows,
                     G::kDim, G::kNormEps, o.part.get(), o.inv.get());
  hipLaunchKernelGGL(Dsv41HcSinkhornFinalizeKernel, dim3(urows), dim3(32), 0, s, o.part.get(), o.inv.get(),
                     d.scale.get(), d.base.get(), rows, G::kHc, 1, G::kIters, G::kHcEps, o.pre.get(), o.post.get(),
                     o.comb.get());
  hipLaunchKernelGGL(Dsv41HcPreMixRmsNormKernel, dim3(urows), dim3(256), 0, s, o.h.get(), d.pre_mix.get(),
                     d.norm_w.get(), rows, G::kHc, G::kDim, G::kNormEps, 1, o.sub_in.get());
  return HipOk(hipGetLastError(), "existing hc sequence launch", failures);
}

inline bool RunFusedHc(const HcFusedDeviceInputs& d, int rows, const HcFusedOutputs& o, hipStream_t s,
                       int& failures) {
  using G = HcFusedGeometry;
  try {
    crucible::deepseekv41::RunHcPostResMixPreNormFused(
        d.sub.get(), d.h_cur.get(), d.post.get(), d.comb.get(), d.fn.get(), d.scale.get(), d.base.get(),
        d.pre_mix.get(), d.norm_w.get(), rows, G::kHc, G::kDim, G::kIters, G::kHcEps, G::kNormEps,
        /*exact_mode=*/false, o.h.get(), o.part.get(), o.inv.get(), o.pre.get(), o.post.get(), o.comb.get(),
        o.sub_in.get(), s);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL hc_fused: fused launcher threw: %s\n", e.what());
    ++failures;
    return false;
  }
  return true;
}

inline bool SameDeviceBits(const DevFloats& a, const DevFloats& b, const char* name, int rows, hipStream_t s,
                           int& failures) {
  std::vector<float> ha, hb;
  if (!Download(a, ha, s, failures) || !Download(b, hb, s, failures)) return false;
  if (!HipOk(hipStreamSynchronize(s), "sync", failures)) return false;
  if (std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(float)) == 0) return true;
  size_t i = 0;
  while (i < ha.size() && std::memcmp(&ha[i], &hb[i], sizeof(float)) == 0) ++i;
  std::fprintf(stderr, "FAIL hc_fused rows=%d: %s differs at %zu (%.9g vs %.9g)\n", rows, name, i,
               static_cast<double>(ha[i]), static_cast<double>(hb[i]));
  ++failures;
  return false;
}

inline void RunHcFusedCase(int rows, uint32_t seed, bool edge, hipStream_t s, int& failures) {
  const HcFusedInputs in = MakeHcFusedInputs(rows, seed, edge);
  const HcFusedDeviceInputs d(in);
  const size_t r = static_cast<size_t>(rows);
  const HcFusedOutputs ref(r), fused(r);
  if (!d.Valid() || !ref.Valid() || !fused.Valid()) {
    std::fprintf(stderr, "FAIL hc_fused rows=%d: hipMalloc failed\n", rows);
    ++failures;
    return;
  }
  if (!d.UploadAll(in, s, failures) || !ref.Fill(0x7F, s, failures) || !fused.Fill(0x3C, s, failures)) return;
  if (!RunExistingHcSequence(d, rows, ref, s, failures) || !RunFusedHc(d, rows, fused, s, failures)) return;
  const int before = failures;
  SameDeviceBits(ref.h, fused.h, "h_nxt", rows, s, failures);
  SameDeviceBits(ref.sub_in, fused.sub_in, "sub_in", rows, s, failures);
  SameDeviceBits(ref.pre, fused.pre, "pre", rows, s, failures);
  SameDeviceBits(ref.post, fused.post, "post", rows, s, failures);
  SameDeviceBits(ref.comb, fused.comb, "comb", rows, s, failures);
  SameDeviceBits(ref.part, fused.part, "part", rows, s, failures);
  SameDeviceBits(ref.inv, fused.inv, "inv", rows, s, failures);
  std::printf("%s hc_fused rows=%d seed=%u %s (h_nxt, sub_in, pre, post, comb, part, inv memcmp)\n",
              failures == before ? "PASS" : "FAIL", rows, seed, edge ? "edge" : "normal");
}

// CRUCIBLE_EXACT=1 and short chunks keep the existing kernels: the launcher rejects them before any launch.
inline void RunHcFusedGuardCases(int& failures) {
  using crucible::deepseekv41::Dsv41HcFusedEligible;
  const bool ok = Dsv41HcFusedEligible(false, 64, 4, 5120) && !Dsv41HcFusedEligible(true, 4096, 4, 5120) &&
                  !Dsv41HcFusedEligible(false, 63, 4, 5120) && !Dsv41HcFusedEligible(false, 64, 2, 5120) &&
                  !Dsv41HcFusedEligible(false, 64, 4, 4096);
  bool threw = false;
  try {
    crucible::deepseekv41::RunHcPostResMixPreNormFused(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, nullptr, 64, 4, 5120, 20, 1e-6f, 1e-6f,
                                                       /*exact_mode=*/true, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, nullptr, nullptr, nullptr);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!ok || !threw) {
    std::fprintf(stderr, "FAIL hc_fused guard: eligible=%d threw=%d\n", ok ? 1 : 0, threw ? 1 : 0);
    ++failures;
  } else {
    std::printf("PASS hc_fused guard (exact mode, rows < 64, hc != 4, dim != 5120 keep the existing kernels)\n");
  }
}

}  // namespace v0452_hc_fused

inline void RunV0452HcFusedCases(hipStream_t stream, int& failures) {
  v0452_hc_fused::RunHcFusedGuardCases(failures);
  const struct {
    int rows;
    uint32_t seed;
    bool edge;
  } cases[] = {{64, 11u, false}, {67, 12u, true}, {129, 13u, false}, {300, 14u, true}};
  for (const auto& c : cases) v0452_hc_fused::RunHcFusedCase(c.rows, c.seed, c.edge, stream, failures);
}
