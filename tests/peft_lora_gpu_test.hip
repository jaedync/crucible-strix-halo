// GPU parity, row-invariance, and RAII teardown test for internal transformer PEFT LoRA kernels
// (engine/layers/peft_lora_device.h, exported from engine/layers/layers_kernels_tu.hip).
// Covers R in {1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256, 512}, Qwen4 and Flash-Next dimensions,
// rank in {1, 8, 13, 32, 64}, BF16/FP32 A and B_T, float/__half/PackedIndex inputs, all 5 epilogues
// (plain FP32, plain/weighted __half, weighted shared-expert FP32, HC residual FP32 and FP16),
// R=1..32 bit-exact row invariance, disk+Hadamard E2E, OOM rollback, and HIP_OK_CLEANUP teardown.
#ifdef MODULAR_BUILD
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif
#include "../engine/exl3/prefill_half.h"
#include "../engine/layers/peft_lora_device.h"
#include "../engine/layers/prefill_moe.h"

#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

using namespace crucible;

namespace {

namespace fs = std::filesystem;

uint16_t F32ToBf16(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

uint16_t F32ToF16Rn(float v) {
  if (!std::isnan(v) && std::fabs(v) > 65504.f) v = std::copysign(65504.f, v);
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  if (exp >= -14) {
    const uint32_t rem = mant & 0x1FFFu;
    const bool up = (rem > 0x1000u) || (rem == 0x1000u && ((mant >> 13) & 1u));
    uint32_t hm = (mant >> 13) + (up ? 1u : 0u);
    int he = exp + 15;
    if (hm == 0x400u) {
      hm = 0;
      ++he;
    }
    if (he >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | static_cast<uint32_t>(he << 10) | hm);
  }
  const int shift = -1 - exp;
  if (shift > 24) return static_cast<uint16_t>(sign);
  const uint32_t full = 0x800000u | mant;
  const uint32_t rem_mask = (1u << shift) - 1u;
  const uint32_t half = 1u << (shift - 1);
  const uint32_t rem = full & rem_mask;
  uint32_t hm = full >> shift;
  if (rem > half || (rem == half && (hm & 1u))) ++hm;
  return static_cast<uint16_t>(sign | hm);
}

float F16BitsToF32(uint16_t bits) { return Exl3F16BitsToF32(bits); }

__half U16ToHalf(uint16_t bits) {
  __half h{};
  std::memcpy(&h, &bits, sizeof(h));
  return h;
}

float F16UlpAt(float v) {
  const float av = std::fabs(v);
  if (av < 6.103515625e-5f) return 5.960464477539063e-8f;  // 2^-24 subnormal step
  int exp = 0;
  std::frexp(av, &exp);
  return std::ldexp(1.f, exp - 11);
}

std::vector<float> RandValues(size_t n, float scale, uint32_t seed) {
  std::vector<float> v(n);
  uint32_t x = seed * 2654435761u + 1u;
  for (float& f : v) {
    x = x * 1664525u + 1013904223u;
    f = scale * (static_cast<float>(x >> 8) / static_cast<float>(1u << 24) - 0.5f);
  }
  return v;
}

template <class T>
T* ToDevice(const std::vector<T>& h) {
  T* d = nullptr;
  HIP_OK(hipMalloc(&d, h.size() * sizeof(T)));
  HIP_OK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return d;
}

PeftLoraModule MakeSyntheticModule(int in_dim, int out_dim, int rank, double alpha, bool use_rslora,
                                   bool a_is_bf16, bool b_is_bf16, uint32_t seed) {
  PeftLoraModule mod;
  mod.layer = 0;
  mod.target = PeftLoraTarget::kGdnOut;
  mod.rank = rank;
  mod.in_dim = in_dim;
  mod.out_dim = out_dim;
  mod.scale = static_cast<float>(use_rslora ? (alpha / std::sqrt(double(rank))) : (alpha / double(rank)));
  mod.registered = true;
  mod.active = true;
  mod.a_is_bf16 = a_is_bf16;
  mod.b_is_bf16 = b_is_bf16;
  mod.dtype_a = a_is_bf16 ? "BF16" : "F32";
  mod.dtype_b = b_is_bf16 ? "BF16" : "F32";

  const std::vector<float> a_raw = RandValues(static_cast<size_t>(rank) * in_dim, 0.08f, seed * 17u + rank);
  mod.a_f32.resize(a_raw.size());
  if (a_is_bf16) {
    mod.a_bf16.resize(a_raw.size());
    for (size_t i = 0; i < a_raw.size(); ++i) {
      mod.a_bf16[i] = F32ToBf16(a_raw[i]);
      mod.a_f32[i] = peft_lora_detail::Bf16ToF32(mod.a_bf16[i]);
    }
  } else {
    mod.a_f32 = a_raw;
  }

  const std::vector<float> b_raw = RandValues(static_cast<size_t>(rank) * out_dim, 0.08f, seed * 91u + out_dim);
  if (b_is_bf16) {
    mod.b_bf16_t.resize(b_raw.size());
    for (size_t i = 0; i < b_raw.size(); ++i) mod.b_bf16_t[i] = F32ToBf16(b_raw[i]);
  } else {
    mod.b_f32_t = b_raw;
  }
  return mod;
}

struct CaseSpec {
  const char* label;
  int in_dim;
  int out_dim;
  int rank;
  double alpha;
  bool use_rslora;
  bool half_x;
  bool packed_x;
  bool a_bf16;
  bool b_bf16;
  PeftLoraEpilogue epilogue;
  bool with_gate;
  int w_stride;
  int w_offset;
  int x_pad;
  int out_pad;
  int packed_row_off;
  bool force_exact;
  std::vector<int> row_counts;
  uint32_t seed;
};

bool IsHcEpilogue(PeftLoraEpilogue epi) {
  return epi == PeftLoraEpilogue::kHcResidualF32 || epi == PeftLoraEpilogue::kHcResidualF16;
}

bool IsF16Epilogue(PeftLoraEpilogue epi) {
  return epi == PeftLoraEpilogue::kAddF16 || epi == PeftLoraEpilogue::kHcResidualF16;
}

void ComputeExpectedF32(const CaseSpec& c, const PeftLoraModule& mod, const std::vector<float>& x_f32,
                        int x_ld, const std::vector<float>& base_f32, const std::vector<float>& post,
                        const std::vector<float>& w_gate, int out_ld, int R, std::vector<float>& expected) {
  std::vector<float> delta(static_cast<size_t>(R) * mod.out_dim, 0.f);
  PeftLoraAddRef(mod, x_f32.data(), x_ld, delta.data(), mod.out_dim, R);
  expected.assign(base_f32.begin(), base_f32.begin() + static_cast<size_t>(R) * out_ld);
  for (int t = 0; t < R; ++t) {
    const float w = c.with_gate ? w_gate[static_cast<size_t>(t) * c.w_stride + c.w_offset] : 1.f;
    const float* dr = delta.data() + static_cast<size_t>(t) * mod.out_dim;
    float* out_row = expected.data() + static_cast<size_t>(t) * out_ld;
    if (c.epilogue == PeftLoraEpilogue::kAddF32) {
      for (int o = 0; o < mod.out_dim; ++o) out_row[o] += dr[o];
    } else if (c.epilogue == PeftLoraEpilogue::kWeightedAddF32) {
      for (int o = 0; o < mod.out_dim; ++o) out_row[o] += w * dr[o];
    } else if (c.epilogue == PeftLoraEpilogue::kHcResidualF32) {
      for (int s = 0; s < kStreams; ++s) {
        const float p = post[static_cast<size_t>(t) * kStreams + s];
        for (int o = 0; o < mod.out_dim; ++o) {
          out_row[static_cast<size_t>(s) * mod.out_dim + o] =
              std::fmaf(p, w * dr[o], out_row[static_cast<size_t>(s) * mod.out_dim + o]);
        }
      }
    }
  }
}

void ComputeExpectedF16(const CaseSpec& c, const PeftLoraModule& mod, const std::vector<float>& x_f32,
                        int x_ld, const std::vector<uint16_t>& base_f16, const std::vector<float>& post,
                        const std::vector<float>& w_gate, int out_ld, int R,
                        std::vector<uint16_t>& expected_bits, std::vector<float>& expected_f32) {
  std::vector<float> delta(static_cast<size_t>(R) * mod.out_dim, 0.f);
  PeftLoraAddRef(mod, x_f32.data(), x_ld, delta.data(), mod.out_dim, R);
  const size_t total = static_cast<size_t>(R) * out_ld;
  expected_bits.assign(base_f16.begin(), base_f16.begin() + total);
  expected_f32.resize(total, 0.f);
  for (size_t i = 0; i < total; ++i) expected_f32[i] = F16BitsToF32(base_f16[i]);

  for (int t = 0; t < R; ++t) {
    const float w = c.with_gate ? w_gate[static_cast<size_t>(t) * c.w_stride + c.w_offset] : 1.f;
    const float* dr = delta.data() + static_cast<size_t>(t) * mod.out_dim;
    uint16_t* row_b = expected_bits.data() + static_cast<size_t>(t) * out_ld;
    float* row_f = expected_f32.data() + static_cast<size_t>(t) * out_ld;
    if (c.epilogue == PeftLoraEpilogue::kAddF16) {
      for (int o = 0; o < mod.out_dim; ++o) {
        const float sum = std::fmaf(1.f, w * dr[o], F16BitsToF32(row_b[o]));
        row_f[o] = sum;
        row_b[o] = F32ToF16Rn(sum);
      }
    } else if (c.epilogue == PeftLoraEpilogue::kHcResidualF16) {
      for (int s = 0; s < kStreams; ++s) {
        const float p = post[static_cast<size_t>(t) * kStreams + s];
        for (int o = 0; o < mod.out_dim; ++o) {
          const size_t idx = static_cast<size_t>(s) * mod.out_dim + o;
          const float sum = std::fmaf(p, w * dr[o], F16BitsToF32(row_b[idx]));
          row_f[idx] = sum;
          row_b[idx] = F32ToF16Rn(sum);
        }
      }
    }
  }
}

void VerifyCaseOutputs(const CaseSpec& c, int R, int out_ld, int active_cols, const void* gpu_raw,
                       const std::vector<float>& base_f32, const std::vector<uint16_t>& base_f16,
                       const std::vector<float>& exp_f32, const std::vector<uint16_t>& exp_f16_bits,
                       double& worst_abs, double& worst_ulp, double& worst_f16_excess) {
  if (!IsF16Epilogue(c.epilogue)) {
    const float* got = static_cast<const float*>(gpu_raw);
    for (int t = 0; t < R; ++t) {
      for (int o = active_cols; o < out_ld; ++o) {
        const size_t idx = static_cast<size_t>(t) * out_ld + o;
        if (got[idx] != base_f32[idx]) {
          std::fprintf(stderr, "FAIL: %s modified FP32 padding col=%d t=%d R=%d\n", c.label, o, t, R);
          std::exit(1);
        }
      }
      for (int o = 0; o < active_cols; ++o) {
        const size_t idx = static_cast<size_t>(t) * out_ld + o;
        const double err = std::fabs(double(got[idx]) - double(exp_f32[idx]));
        worst_abs = std::max(worst_abs, err);
      }
    }
    return;
  }

  const uint16_t* got = static_cast<const uint16_t*>(gpu_raw);
  for (int t = 0; t < R; ++t) {
    for (int o = active_cols; o < out_ld; ++o) {
      const size_t idx = static_cast<size_t>(t) * out_ld + o;
      if (got[idx] != base_f16[idx]) {
        std::fprintf(stderr, "FAIL: %s modified FP16 padding col=%d t=%d R=%d\n", c.label, o, t, R);
        std::exit(1);
      }
    }
    for (int o = 0; o < active_cols; ++o) {
      const size_t idx = static_cast<size_t>(t) * out_ld + o;
      const float g = F16BitsToF32(got[idx]);
      const float e = F16BitsToF32(exp_f16_bits[idx]);
      const double err = std::fabs(double(g) - double(e));
      const float ulp = F16UlpAt(exp_f32[idx]);
      worst_abs = std::max(worst_abs, err);
      if (std::fabs(exp_f32[idx]) >= 1e-2f) worst_ulp = std::max(worst_ulp, err / double(ulp));
      const double bound = double(ulp) + 1e-5;
      if (err > bound) worst_f16_excess = std::max(worst_f16_excess, err - bound);
    }
  }
}

void RunCase(const CaseSpec& c) {
  const PeftLoraModule mod =
      MakeSyntheticModule(c.in_dim, c.out_dim, c.rank, c.alpha, c.use_rslora, c.a_bf16, c.b_bf16, c.seed);
  PeftLoraModuleStorage storage;
  storage.Upload(mod, nullptr, PeftLoraHipAllocOps::Default(), !c.force_exact);
  assert(storage.Valid() && storage.HasGpuAllocations());

  int max_R = 1;
  for (int R : c.row_counts) max_R = std::max(max_R, R);
  const int x_ld = c.in_dim + c.x_pad;
  const int active_cols = IsHcEpilogue(c.epilogue) ? (kStreams * c.out_dim) : c.out_dim;
  const int out_ld = active_cols + c.out_pad;

  std::vector<float> x_f32 = RandValues(static_cast<size_t>(max_R) * x_ld, 1.0f, c.seed * 31u + c.in_dim);
  std::vector<__half> x_f16;
  const int packed_rows = c.packed_x ? (c.packed_row_off + max_R + 7) : 0;
  if (c.half_x) {
    if (c.packed_x) {
      x_f16.assign(static_cast<size_t>(c.in_dim) * packed_rows, U16ToHalf(0u));
      for (int t = 0; t < max_R; ++t) {
        for (int d = 0; d < c.in_dim; ++d) {
          const uint16_t hbits = F32ToF16Rn(x_f32[static_cast<size_t>(t) * x_ld + d]);
          x_f32[static_cast<size_t>(t) * x_ld + d] = F16BitsToF32(hbits);
          x_f16[PeftLoraPackedIndex(c.packed_row_off + t, d, packed_rows)] = U16ToHalf(hbits);
        }
      }
    } else {
      x_f16.resize(x_f32.size());
      for (size_t i = 0; i < x_f32.size(); ++i) {
        const uint16_t hbits = F32ToF16Rn(x_f32[i]);
        x_f32[i] = F16BitsToF32(hbits);
        x_f16[i] = U16ToHalf(hbits);
      }
    }
  }

  const std::vector<float> base_f32 = RandValues(static_cast<size_t>(max_R) * out_ld, 2.0f, c.seed * 53u + out_ld);
  std::vector<uint16_t> base_f16;
  if (IsF16Epilogue(c.epilogue)) {
    base_f16.resize(base_f32.size());
    for (size_t i = 0; i < base_f32.size(); ++i) base_f16[i] = F32ToF16Rn(base_f32[i]);
  }
  const std::vector<float> post =
      IsHcEpilogue(c.epilogue) ? RandValues(static_cast<size_t>(max_R) * kStreams, 2.0f, c.seed * 71u)
                               : std::vector<float>{};
  const std::vector<float> w_gate =
      c.with_gate ? RandValues(static_cast<size_t>(max_R) * c.w_stride, 1.5f, c.seed * 89u)
                  : std::vector<float>{};

  float* dx_f32 = c.half_x ? nullptr : ToDevice(x_f32);
  __half* dx_f16 = c.half_x ? ToDevice(x_f16) : nullptr;
  float* dpost = post.empty() ? nullptr : ToDevice(post);
  float* dw_gate = w_gate.empty() ? nullptr : ToDevice(w_gate);
  float* dmid = nullptr;
  void* dout = nullptr;
  const size_t elem_bytes = IsF16Epilogue(c.epilogue) ? sizeof(uint16_t) : sizeof(float);
  HIP_OK(hipMalloc(&dmid, static_cast<size_t>(max_R) * c.rank * sizeof(float)));
  HIP_OK(hipMalloc(&dout, static_cast<size_t>(max_R) * out_ld * elem_bytes));

  std::vector<uint8_t> decode_row0_bits;
  std::vector<uint8_t> tiled_row0_bits;
  double worst_abs = 0.0;
  double worst_ulp = 0.0;
  double worst_f16_excess = 0.0;

  for (int R : c.row_counts) {
    const size_t out_elems = static_cast<size_t>(R) * out_ld;
    const size_t out_bytes = out_elems * elem_bytes;
    if (IsF16Epilogue(c.epilogue)) {
      HIP_OK(hipMemcpy(dout, base_f16.data(), out_bytes, hipMemcpyHostToDevice));
    } else {
      HIP_OK(hipMemcpy(dout, base_f32.data(), out_bytes, hipMemcpyHostToDevice));
    }

    if (c.half_x) {
      LaunchPeftLoraAddF16(storage.Dev(), dx_f16, x_ld, dout, out_ld, dmid, R, c.epilogue, dpost, dw_gate,
                           c.w_stride, c.w_offset, 0, c.force_exact, packed_rows, c.packed_row_off);
    } else {
      LaunchPeftLoraAddF32(storage.Dev(), dx_f32, x_ld, dout, out_ld, dmid, R, c.epilogue, dpost, dw_gate,
                           c.w_stride, c.w_offset, 0, c.force_exact);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());

    std::vector<uint8_t> gpu_bytes(out_bytes);
    HIP_OK(hipMemcpy(gpu_bytes.data(), dout, out_bytes, hipMemcpyDeviceToHost));

    // Bit-exact row-0 invariance across decode/verify R <= 32 (or all R if force_exact) and across tiled R > 32.
    const size_t row0_bytes = static_cast<size_t>(active_cols) * elem_bytes;
    const bool is_tiled = (!c.force_exact && R > kPeftLoraDecodeMaxRows);
    std::vector<uint8_t>& ref_bits = is_tiled ? tiled_row0_bits : decode_row0_bits;
    if (ref_bits.empty()) {
      ref_bits.assign(gpu_bytes.begin(), gpu_bytes.begin() + row0_bytes);
    } else if (std::memcmp(ref_bits.data(), gpu_bytes.data(), row0_bytes) != 0) {
      std::fprintf(stderr, "FAIL: %s row 0 differs at R=%d (tiled=%d)\n", c.label, R, int(is_tiled));
      std::exit(1);
    }

    std::vector<float> exp_f32;
    std::vector<uint16_t> exp_f16_bits;
    if (IsF16Epilogue(c.epilogue)) {
      ComputeExpectedF16(c, mod, x_f32, x_ld, base_f16, post, w_gate, out_ld, R, exp_f16_bits, exp_f32);
    } else {
      ComputeExpectedF32(c, mod, x_f32, x_ld, base_f32, post, w_gate, out_ld, R, exp_f32);
    }
    VerifyCaseOutputs(c, R, out_ld, active_cols, gpu_bytes.data(), base_f32, base_f16, exp_f32, exp_f16_bits,
                      worst_abs, worst_ulp, worst_f16_excess);
  }

  const bool pass = IsF16Epilogue(c.epilogue) ? (worst_f16_excess == 0.0 && worst_ulp <= 1.0) : (worst_abs <= 1e-5);
  std::printf("%s %-34s in=%-4d out=%-5d r=%-2d epi=%d hx=%d pk=%d a16=%d b16=%d max_abs=%.3e ulp=%.2f\n",
              pass ? "PASS" : "FAIL", c.label, c.in_dim, c.out_dim, c.rank, static_cast<int>(c.epilogue),
              int(c.half_x), int(c.packed_x), int(c.a_bf16), int(c.b_bf16), worst_abs, worst_ulp);
  if (!pass) std::exit(1);

  if (dx_f32) HIP_OK(hipFree(dx_f32));
  if (dx_f16) HIP_OK(hipFree(dx_f16));
  if (dpost) HIP_OK(hipFree(dpost));
  if (dw_gate) HIP_OK(hipFree(dw_gate));
  HIP_OK(hipFree(dmid));
  HIP_OK(hipFree(dout));
  storage.Free();
  assert(!storage.HasGpuAllocations() && !storage.Valid());
}

// Verifies EVERY row t in 0..R-1 is bit-for-bit identical between single-row R=1 launches and batched R=2..32.
void RunFullRowInvarianceTest() {
  constexpr int kIn = 2048;
  constexpr int kOut = 512;
  constexpr int kRank = 32;
  constexpr int kMaxR = 32;
  const std::vector<int> kTestRs = {2, 3, 4, 7, 8, 16, 32};

  const PeftLoraModule mod = MakeSyntheticModule(kIn, kOut, kRank, 64.0, false, true, true, 777u);
  PeftLoraModuleStorage storage;
  storage.Upload(mod);

  const std::vector<float> x = RandValues(static_cast<size_t>(kMaxR) * kIn, 1.0f, 1001u);
  const std::vector<float> base = RandValues(static_cast<size_t>(kMaxR) * kStreams * kOut, 1.5f, 1002u);
  const std::vector<float> post = RandValues(static_cast<size_t>(kMaxR) * kStreams, 1.5f, 1003u);
  const std::vector<float> gate = RandValues(static_cast<size_t>(kMaxR) * 9, 1.0f, 1004u);

  float* dx = ToDevice(x);
  float* dpost = ToDevice(post);
  float* dgate = ToDevice(gate);
  float* dmid = nullptr;
  float* dout = nullptr;
  HIP_OK(hipMalloc(&dmid, static_cast<size_t>(kMaxR) * kRank * sizeof(float)));
  HIP_OK(hipMalloc(&dout, base.size() * sizeof(float)));

  const int hc_ld = kStreams * kOut;
  std::vector<float> single_row_ref(base.size());
  for (int t = 0; t < kMaxR; ++t) {
    HIP_OK(hipMemcpy(dout, base.data() + static_cast<size_t>(t) * hc_ld, hc_ld * sizeof(float),
                     hipMemcpyHostToDevice));
    LaunchPeftLoraAddF32(storage.Dev(), dx + static_cast<size_t>(t) * kIn, kIn, dout, hc_ld, dmid, 1,
                         PeftLoraEpilogue::kHcResidualF32, dpost + static_cast<size_t>(t) * kStreams,
                         dgate + static_cast<size_t>(t) * 9, 9, 8, 0, false);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(single_row_ref.data() + static_cast<size_t>(t) * hc_ld, dout, hc_ld * sizeof(float),
                     hipMemcpyDeviceToHost));
  }

  for (int R : kTestRs) {
    const size_t n = static_cast<size_t>(R) * hc_ld;
    HIP_OK(hipMemcpy(dout, base.data(), n * sizeof(float), hipMemcpyHostToDevice));
    LaunchPeftLoraAddF32(storage.Dev(), dx, kIn, dout, hc_ld, dmid, R, PeftLoraEpilogue::kHcResidualF32, dpost,
                         dgate, 9, 8, 0, false);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> got(n);
    HIP_OK(hipMemcpy(got.data(), dout, n * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(single_row_ref.data(), got.data(), n * sizeof(float)) != 0) {
      std::fprintf(stderr, "FAIL: full row-invariance mismatch at R=%d vs R=1\n", R);
      std::exit(1);
    }
  }

  HIP_OK(hipFree(dx));
  HIP_OK(hipFree(dpost));
  HIP_OK(hipFree(dgate));
  HIP_OK(hipFree(dmid));
  HIP_OK(hipFree(dout));
  std::printf("PASS %-34s R=1 vs R={2,3,4,7,8,16,32} all rows bit-exact\n", "full_row_invariance_r1_to_32");
}

// Verifies FP16 clamping at +/-65504.f in both decode (vec4 shuffle) and prefill (tiled vec4) + scalar fallback.
void RunFp16ClampTest() {
  constexpr int kIn = 64;
  constexpr int kRank = 4;
  for (int out_dim : {128, 129}) {
    for (int R : {4, 64}) {
      PeftLoraModule mod;
      mod.layer = 0;
      mod.target = PeftLoraTarget::kGdnOut;
      mod.rank = kRank;
      mod.in_dim = kIn;
      mod.out_dim = out_dim;
      mod.scale = 1.f;
      mod.registered = true;
      mod.active = true;
      mod.a_is_bf16 = false;
      mod.b_is_bf16 = false;
      mod.a_f32.assign(static_cast<size_t>(kRank) * kIn, 1.f);
      mod.b_f32_t.assign(static_cast<size_t>(kRank) * out_dim, 100.f);
      for (int o = 0; o < out_dim; ++o) {
        if (o & 1) {
          for (int k = 0; k < kRank; ++k) mod.b_f32_t[static_cast<size_t>(k) * out_dim + o] = -100.f;
        }
      }

      PeftLoraModuleStorage storage;
      storage.Upload(mod);
      std::vector<float> x(static_cast<size_t>(R) * kIn, 10.f);
      std::vector<uint16_t> out_h(static_cast<size_t>(R) * out_dim);
      for (int t = 0; t < R; ++t) {
        for (int o = 0; o < out_dim; ++o) {
          out_h[static_cast<size_t>(t) * out_dim + o] = F32ToF16Rn((o & 1) ? -60000.f : 60000.f);
        }
      }
      float* dx = ToDevice(x);
      uint16_t* dout = ToDevice(out_h);
      float* dmid = nullptr;
      HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * kRank * sizeof(float)));

      LaunchPeftLoraAddF32(storage.Dev(), dx, kIn, dout, out_dim, dmid, R, PeftLoraEpilogue::kAddF16, nullptr,
                           nullptr, 1, 0, 0, false);
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());

      std::vector<uint16_t> got(out_h.size());
      HIP_OK(hipMemcpy(got.data(), dout, got.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      const uint16_t pos_max = F32ToF16Rn(65504.f);
      const uint16_t neg_max = F32ToF16Rn(-65504.f);
      for (int t = 0; t < R; ++t) {
        for (int o = 0; o < out_dim; ++o) {
          const uint16_t want = (o & 1) ? neg_max : pos_max;
          if (got[static_cast<size_t>(t) * out_dim + o] != want) {
            std::fprintf(stderr, "FAIL: fp16 clamp mismatch out_dim=%d R=%d t=%d o=%d got=0x%04x want=0x%04x\n",
                         out_dim, R, t, o, got[static_cast<size_t>(t) * out_dim + o], want);
            std::exit(1);
          }
        }
      }
      HIP_OK(hipFree(dx));
      HIP_OK(hipFree(dout));
      HIP_OK(hipFree(dmid));
    }
  }
  std::printf("PASS %-34s clamped +/-65504 exact (aligned + scalar fallback)\n", "fp16_clamp_exact");
}

struct RawStTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> raw;
};

RawStTensor MakeBf16Raw(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& vals) {
  RawStTensor t{name, "BF16", std::move(shape), std::vector<uint8_t>(vals.size() * 2)};
  for (size_t i = 0; i < vals.size(); ++i) {
    const uint16_t u = F32ToBf16(vals[i]);
    std::memcpy(t.raw.data() + i * 2, &u, 2);
  }
  return t;
}

void WriteSafetensorsFile(const fs::path& path, const std::vector<RawStTensor>& tensors) {
  std::string hdr = "{";
  std::vector<uint8_t> payload;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    if (i > 0) hdr += ",";
    const size_t b0 = payload.size();
    payload.insert(payload.end(), t.raw.begin(), t.raw.end());
    hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + std::to_string(t.shape[0]) + "," +
           std::to_string(t.shape[1]) + "],\"data_offsets\":[" + std::to_string(b0) + "," +
           std::to_string(payload.size()) + "]}";
  }
  hdr += "}";
  std::ofstream f(path, std::ios::binary);
  const uint64_t hlen = hdr.size();
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

// End-to-end: disk PEFT adapter -> LoadPeftLora -> sparse-skip -> RotatePeftLoraAForExl3F16Scale ->
// PeftLoraGpuStorage::Load -> GPU kernel -> exact parity vs PeftLoraAddRef.
void RunDiskHadamardEndToEndTest() {
  PeftLoraGeometry geom;
  geom.num_layers = 4;
  geom.qsa_period = 4;
  geom.hidden = 256;
  geom.gdn_qkv_width = 512;
  geom.gdn_value_width = 256;
  geom.gdn_heads = 16;
  geom.qsa_q_width = 512;
  geom.qsa_kv_width = 128;
  geom.qsa_out_width = 256;
  geom.experts = 64;
  geom.moe_inter = 128;
  geom.vocab = 512;
  constexpr int kRank = 16;

  const fs::path tmp = fs::temp_directory_path() / ("crucible_peft_lora_gpu_e2e_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  const std::string cfg =
      R"({"peft_type":"LORA","target_modules":["out_proj","o_proj","gate_proj","down_proj","lm_head"],"r":16,"lora_alpha":32,"bias":"none","fan_in_fan_out":false})";
  {
    std::ofstream f(tmp / "adapter_config.json", std::ios::binary);
    f.write(cfg.data(), static_cast<std::streamsize>(cfg.size()));
  }

  std::vector<RawStTensor> tensors;
  // Layer 0 (GDN): active out_proj, zero-masked shared_expert.gate_proj, active shared_expert.down_proj.
  tensors.push_back(MakeBf16Raw("model.layers.0.linear_attn.out_proj.lora_A.weight", {kRank, 256},
                                RandValues(kRank * 256, 0.1f, 11u)));
  tensors.push_back(MakeBf16Raw("model.layers.0.linear_attn.out_proj.lora_B.weight", {256, kRank},
                                RandValues(256 * kRank, 0.1f, 12u)));
  tensors.push_back(MakeBf16Raw("model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", {kRank, 256},
                                RandValues(kRank * 256, 0.1f, 13u)));
  tensors.push_back(MakeBf16Raw("model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight", {128, kRank},
                                std::vector<float>(128 * kRank, 0.f)));
  tensors.push_back(MakeBf16Raw("model.layers.0.mlp.shared_expert.down_proj.lora_A.weight", {kRank, 128},
                                RandValues(kRank * 128, 0.1f, 14u)));
  tensors.push_back(MakeBf16Raw("model.layers.0.mlp.shared_expert.down_proj.lora_B.weight", {256, kRank},
                                RandValues(256 * kRank, 0.1f, 15u)));
  // Layer 3 (QSA): active o_proj, plus lm_head.
  tensors.push_back(MakeBf16Raw("model.layers.3.self_attn.o_proj.lora_A.weight", {kRank, 256},
                                RandValues(kRank * 256, 0.1f, 16u)));
  tensors.push_back(MakeBf16Raw("model.layers.3.self_attn.o_proj.lora_B.weight", {256, kRank},
                                RandValues(256 * kRank, 0.1f, 17u)));
  tensors.push_back(MakeBf16Raw("lm_head.lora_A.weight", {kRank, 256}, RandValues(kRank * 256, 0.1f, 18u)));
  tensors.push_back(MakeBf16Raw("lm_head.lora_B.weight", {512, kRank}, RandValues(512 * kRank, 0.1f, 19u)));
  WriteSafetensorsFile(tmp / "adapter_model.safetensors", tensors);

  const PeftLoraHost host = LoadPeftLora(tmp.string(), geom);
  fs::remove_all(tmp);
  assert(host.Valid() && host.registered_modules == 5 && host.active_modules == 4 && host.skipped_zero_modules == 1);

  // Pre-rotate layer 0 shared_expert.down_proj A for EXL3 xh inputs.
  std::vector<uint16_t> suh_f16(128);
  const std::vector<float> suh_raw = RandValues(128, 1.5f, 20u);
  for (int i = 0; i < 128; ++i) suh_f16[i] = F32ToF16Rn(suh_raw[i] + 1.0f);
  const PeftLoraModule* sh_dn = host.Find(0, PeftLoraTarget::kShDown);
  assert(sh_dn != nullptr);
  const std::vector<float> rotated_sh_a = RotatePeftLoraAForExl3F16Scale(*sh_dn, suh_f16.data());
  std::vector<std::vector<float>> rot_trunk(host.trunk.size());
  rot_trunk[static_cast<size_t>(PeftLoraTarget::kShDown)] = rotated_sh_a;

  PeftLoraGpuStorage gpu;
  gpu.Load(host, 64, &rot_trunk);
  assert(gpu.HasGpuAllocations() && gpu.ActiveModules() == 4 && gpu.SkippedZeroModules() == 1);
  assert(gpu.Find(0, PeftLoraTarget::kShGate) == nullptr);  // zero-masked sparse-skip
  assert(gpu.Find(0, PeftLoraTarget::kGdnOut) != nullptr);
  assert(gpu.Find(0, PeftLoraTarget::kShDown) != nullptr && gpu.Find(0, PeftLoraTarget::kShDown)->a_hilo != nullptr);
  assert(gpu.HasGdnLayer(0) && gpu.HasSharedDown(0) && !gpu.HasSharedGateUp(0) && gpu.HasQsaLayer(3) && gpu.HasLmHead());

  constexpr int R = 11;
  const std::vector<float> x_raw = RandValues(R * 128, 1.0f, 21u);
  std::vector<__half> x_h(R * 128);
  std::vector<float> x_f32(R * 128);
  for (size_t i = 0; i < x_raw.size(); ++i) {
    const uint16_t hb = F32ToF16Rn(x_raw[i]);
    x_h[i] = U16ToHalf(hb);
    x_f32[i] = F16BitsToF32(hb);
  }
  const std::vector<float> base = RandValues(R * 256, 2.0f, 22u);
  std::vector<float> cpu_ref = base;
  PeftLoraAddRef(*sh_dn, x_f32.data(), 128, cpu_ref.data(), 256, R, rotated_sh_a.data());

  __half* dx = ToDevice(x_h);
  float* dout = ToDevice(base);
  LaunchPeftLoraAddF16(*gpu.Find(0, PeftLoraTarget::kShDown), dx, 128, dout, 256, gpu.Mid(), R,
                       PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0, false);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());

  std::vector<float> got(base.size());
  HIP_OK(hipMemcpy(got.data(), dout, got.size() * sizeof(float), hipMemcpyDeviceToHost));
  double max_err = 0.0;
  for (size_t i = 0; i < got.size(); ++i) max_err = std::max(max_err, std::fabs(double(got[i]) - double(cpu_ref[i])));
  HIP_OK(hipFree(dx));
  HIP_OK(hipFree(dout));
  gpu.Free();
  assert(!gpu.HasGpuAllocations() && gpu.ActiveModules() == 0);
  if (max_err > 1e-5) {
    std::fprintf(stderr, "FAIL: disk_hadamard_e2e max_err=%.3e\n", max_err);
    std::exit(1);
  }
  std::printf("PASS %-34s max_abs=%.3e (sparse-skip + EXL3 rotation)\n", "disk_hadamard_e2e", max_err);
}

// Mock allocator state for deterministic OOM rollback and HIP_OK_CLEANUP teardown tests.
struct MockAllocState {
  std::unordered_set<void*> live;
  int alloc_calls = 0;
  int copy_calls = 0;
  int free_calls = 0;
  int double_frees = 0;
  int fail_alloc_at = -1;
  int fail_copy_at = -1;
  bool fail_free = false;
  uintptr_t next_addr = 0x10000;
};

MockAllocState* g_mock = nullptr;

PeftLoraHipAllocOps MakeMockOps() {
  return {
      [](void** ptr, size_t bytes) -> hipError_t {
        const int idx = g_mock->alloc_calls++;
        if (g_mock->fail_alloc_at == idx) return hipErrorMemoryAllocation;
        void* p = reinterpret_cast<void*>(g_mock->next_addr);
        g_mock->next_addr += (bytes + 255u) & ~size_t(255u);
        if (g_mock->next_addr == reinterpret_cast<uintptr_t>(p)) g_mock->next_addr += 256u;
        g_mock->live.insert(p);
        *ptr = p;
        return hipSuccess;
      },
      [](void* dst, const void*, size_t) -> hipError_t {
        const int idx = g_mock->copy_calls++;
        if (!g_mock->live.count(dst)) return hipErrorInvalidValue;
        if (g_mock->fail_copy_at == idx) return hipErrorInvalidValue;
        return hipSuccess;
      },
      [](void* ptr) -> hipError_t {
        ++g_mock->free_calls;
        if (g_mock->live.erase(ptr) != 1) {
          ++g_mock->double_frees;
          return hipErrorInvalidValue;
        }
        return g_mock->fail_free ? hipErrorInvalidValue : hipSuccess;
      },
  };
}

void RunDevValidationAndFailClosedTests() {
  // 1. PeftLoraDev::Valid() fail-closed matrix.
  float dummy_f = 0.f;
  uint16_t dummy_u = 0u;
  PeftLoraDev ok_dev{&dummy_f, nullptr, nullptr, &dummy_u, nullptr, 64, 64, 8, 1.f};
  assert(ok_dev.Valid() && ok_dev.HasAnyPointer() && !ok_dev.a_bf16_wmma_safe);
  {
    PeftLoraDev d = ok_dev;
    d.a_f32 = nullptr;
    assert(!d.Valid());
    d.a_hilo = &dummy_u;
    assert(d.Valid());
    d.in_dim = 66;
    assert(!d.Valid());  // a_hilo requires in_dim % 16 == 0
    d.in_dim = 64;
    d.a_f32 = &dummy_f;
    assert(!d.Valid());  // mutually exclusive A (a_f32 + a_hilo)
    d.a_hilo = nullptr;
    d.a_bf16 = &dummy_u;
    assert(!d.Valid());  // mutually exclusive A (a_f32 + a_bf16)
  }
  {
    PeftLoraDev d = ok_dev;
    d.b_bf16_t = nullptr;
    assert(!d.Valid());
    d.b_bf16_t = &dummy_u;
    d.b_f32_t = &dummy_f;
    assert(!d.Valid());  // mutually exclusive B
  }
  {
    PeftLoraDev d = ok_dev;
    d.rank = 0;
    assert(!d.Valid());
    d.rank = kPeftLoraMaxRank + 1;
    assert(!d.Valid());
    d.rank = 8;
    d.scale = 0.f;
    assert(!d.Valid());
    d.scale = std::numeric_limits<float>::quiet_NaN();
    assert(!d.Valid());
  }

  // 2. Fail-closed launch validation under FatalMode::kThrow.
  auto expect_throw = [](auto&& fn) {
    bool threw = false;
    FatalScope scope(FatalMode::kThrow);
    try {
      fn();
    } catch (const FatalError& e) {
      threw = (e.Kind() == FatalKind::kDevice);
    }
    assert(threw);
  };
  float buf = 0.f;
  __half hbuf = U16ToHalf(0u);
  expect_throw([&] { LaunchPeftLoraProjAF32(ok_dev, &buf, 32, &buf, 4); });                    // x_ld < in_dim
  expect_throw([&] { LaunchPeftLoraProjAF16(ok_dev, &hbuf, 64, &buf, 8, 0, false, 8, 1); });  // off+R > packed_rows
  expect_throw([&] {
    PeftLoraDev unaligned = ok_dev;
    unaligned.in_dim = 66;
    LaunchPeftLoraProjAF16(unaligned, &hbuf, 66, &buf, 4, 0, false, 8, 0);                    // packed in_dim % 16 != 0
  });
  expect_throw([&] { LaunchPeftLoraProjBAdd(ok_dev, &buf, &buf, 256, 4, PeftLoraEpilogue::kHcResidualF32, nullptr); });
  expect_throw(
      [&] { LaunchPeftLoraProjBAdd(ok_dev, &buf, &buf, 64, 4, PeftLoraEpilogue::kWeightedAddF32, nullptr, nullptr); });
  expect_throw(
      [&] { LaunchPeftLoraProjBAdd(ok_dev, &buf, &buf, 64, 4, PeftLoraEpilogue::kAddF32, nullptr, &buf, 1, 0); });
  expect_throw([&] { LaunchPeftLoraProjBAdd(ok_dev, &buf, &buf, 64, 4, PeftLoraEpilogue::kHcResidualF32, &buf); });
  std::printf("PASS %-34s dev validation and fail-closed launchers\n", "dev_validation_fail_closed");
}

void RunRaiiOomAndCleanupTests() {
  // 1. Module upload rollback on OOM / H2D copy error at every allocation and copy index.
  const PeftLoraModule mod = MakeSyntheticModule(128, 256, 8, 16.0, false, true, true, 55u);
  for (int fail_at = 0; fail_at < 2; ++fail_at) {
    MockAllocState st;
    st.fail_alloc_at = fail_at;
    g_mock = &st;
    PeftLoraModuleStorage ms;
    bool threw = false;
    {
      FatalScope scope(FatalMode::kThrow);
      try {
        ms.Upload(mod, nullptr, MakeMockOps());
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
    }
    assert(threw && st.live.empty() && st.double_frees == 0 && !ms.HasGpuAllocations() && !ms.Valid());
  }
  for (int fail_at = 0; fail_at < 2; ++fail_at) {
    MockAllocState st;
    st.fail_copy_at = fail_at;
    g_mock = &st;
    PeftLoraModuleStorage ms;
    bool threw = false;
    {
      FatalScope scope(FatalMode::kThrow);
      try {
        ms.Upload(mod, nullptr, MakeMockOps());
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
    }
    assert(threw && st.live.empty() && st.double_frees == 0 && !ms.HasGpuAllocations() && !ms.Valid());
  }

  // 2. Full PeftLoraGpuStorage single contiguous 64-byte-aligned arena: OOM rollback, copy rollback, alignment,
  //    non-overlapping slices, and Cyber-like byte accounting.
  PeftLoraHost host;
  host.cfg.r = 8;
  host.cfg.scale = 2.f;
  host.geom = {2, 2, 128, 256, 128, 8, 256, 64, 128, 32, 64, 256};
  host.sha256 = std::string(64, 'a');
  host.trunk.resize(static_cast<size_t>(host.geom.num_layers) * kPeftLoraTrunkTargetCount);
  host.layer_active_mask.assign(2, 0u);
  host.trunk[static_cast<size_t>(PeftLoraTarget::kGdnOut)] =
      MakeSyntheticModule(128, 128, 8, 16.0, false, true, true, 1u);
  host.trunk[kPeftLoraTrunkTargetCount + static_cast<size_t>(PeftLoraTarget::kShDown)] =
      MakeSyntheticModule(64, 128, 8, 16.0, false, false, false, 2u);
  host.lm_head = MakeSyntheticModule(128, 256, 8, 16.0, false, true, false, 3u);
  host.registered_modules = 4;
  host.active_modules = 3;
  host.skipped_zero_modules = 1;
  host.has_trunk_targets = true;

  // OOM on the single arena allocation.
  {
    MockAllocState st;
    st.fail_alloc_at = 0;
    g_mock = &st;
    PeftLoraGpuStorage gpu;
    bool threw = false;
    {
      FatalScope scope(FatalMode::kThrow);
      try {
        gpu.Load(host, 32, nullptr, nullptr, MakeMockOps());
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
    }
    assert(threw && st.alloc_calls == 1 && st.live.empty() && st.double_frees == 0 &&
           !gpu.HasGpuAllocations() && gpu.ArenaBytes() == 0 && gpu.Mid() == nullptr);
  }
  // H2D copy failure must roll back and free the single arena with zero leaks and zero double-frees.
  {
    MockAllocState st;
    st.fail_copy_at = 0;
    g_mock = &st;
    PeftLoraGpuStorage gpu;
    bool threw = false;
    {
      FatalScope scope(FatalMode::kThrow);
      try {
        gpu.Load(host, 32, nullptr, nullptr, MakeMockOps());
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
    }
    assert(threw && st.alloc_calls == 1 && st.copy_calls == 1 && st.free_calls == 1 &&
           st.live.empty() && st.double_frees == 0 && !gpu.HasGpuAllocations() &&
           gpu.ArenaBytes() == 0 && gpu.Mid() == nullptr);
  }

  // 3. Single contiguous arena layout (64-byte alignment + non-overlapping slices) and HIP_OK_CLEANUP teardown.
  {
    MockAllocState st;
    g_mock = &st;
    PeftLoraGpuStorage gpu;
    gpu.Load(host, 32, nullptr, nullptr, MakeMockOps());
    assert(gpu.HasGpuAllocations() && st.alloc_calls == 1 && st.copy_calls == 1 && st.live.size() == 1);
    const uintptr_t arena_base = reinterpret_cast<uintptr_t>(*st.live.begin());
    const uintptr_t arena_end = arena_base + gpu.ArenaBytes();
    std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    auto check_slice = [&](const void* ptr, size_t bytes) {
      const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
      assert((p & (kPeftLoraArenaAlign - 1)) == 0u);
      assert(p >= arena_base && p + bytes <= arena_end);
      spans.emplace_back(p, p + bytes);
    };
    const PeftLoraDev* d0 = gpu.Find(0, PeftLoraTarget::kGdnOut);
    const PeftLoraDev* d1 = gpu.Find(1, PeftLoraTarget::kShDown);
    const PeftLoraDev* dlm = gpu.Find(-1, PeftLoraTarget::kLmHead);
    assert(d0 && d1 && dlm && gpu.Mid());
    check_slice(d0->a_bf16, size_t(8) * 128 * sizeof(uint16_t));
    check_slice(d0->b_bf16_t, size_t(8) * 128 * sizeof(uint16_t));
    check_slice(d1->a_hilo, size_t(8) * 64 * sizeof(float));
    check_slice(d1->b_f32_t, size_t(8) * 128 * sizeof(float));
    check_slice(dlm->a_bf16, size_t(8) * 128 * sizeof(uint16_t));
    check_slice(dlm->b_f32_t, size_t(8) * 256 * sizeof(float));
    check_slice(gpu.Mid(), size_t(32) * 8 * sizeof(float));
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) {
      assert(spans[i - 1].second <= spans[i].first);
    }

    st.fail_free = true;
    const unsigned long before = RecordedDeviceFailures();
    {
      FatalScope scope(FatalMode::kRecord);
      gpu.Free();
      gpu.Free();  // idempotent second Free() must issue 0 frees and 0 double-frees
    }
    const unsigned long after = RecordedDeviceFailures();
    assert(after - before == 1 && st.live.empty() && st.free_calls == 1 && st.double_frees == 0);
    assert(!gpu.HasGpuAllocations() && gpu.ArenaBytes() == 0 && gpu.Mid() == nullptr && gpu.ActiveModules() == 0);
  }

  // 4. All-zero adapter allocates 0 GPU buffers while keeping valid identity metadata.
  {
    PeftLoraHost zero_host = host;
    for (auto& m : zero_host.trunk) m = {};
    zero_host.lm_head = {};
    zero_host.active_modules = 0;
    zero_host.skipped_zero_modules = 4;
    zero_host.has_trunk_targets = false;
    MockAllocState st;
    g_mock = &st;
    PeftLoraGpuStorage gpu;
    gpu.Load(zero_host, 0, nullptr, nullptr, MakeMockOps());
    assert(!gpu.HasGpuAllocations() && st.alloc_calls == 0 && gpu.RegisteredModules() == 4 &&
           gpu.ActiveModules() == 0 && gpu.Sha256() == zero_host.sha256);
  }

  // 5. Fail-closed on mismatched rotated_trunk_a length (must reject before allocating).
  {
    MockAllocState st;
    g_mock = &st;
    PeftLoraGpuStorage gpu;
    std::vector<std::vector<float>> short_rot(1);
    bool threw = false;
    {
      FatalScope scope(FatalMode::kThrow);
      try {
        gpu.Load(host, 32, &short_rot, nullptr, MakeMockOps());
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
    }
    assert(threw && st.alloc_calls == 0 && st.live.empty() && !gpu.HasGpuAllocations());
  }

  // 6. Real Cyber F32 Qwen4-35B-A3B layout (30 GDN out_proj + 10 QSA o_proj + 24 sh_down, rank=32, decode mid=32):
  //    exact single-arena footprint must remain < 38.0 MiB so ROCm 2 MiB BO rounding stays at 38.00 MiB (< 40 MiB).
  {
    PeftLoraHost cyber;
    cyber.cfg.r = 32;
    cyber.cfg.scale = 2.f;
    cyber.geom = {40, 10, 2048, 2048, 4096, 32, 4096, 512, 2048, 512, 512, 248320};
    cyber.sha256 = std::string(64, 'c');
    cyber.trunk.resize(static_cast<size_t>(40) * kPeftLoraTrunkTargetCount);
    cyber.layer_active_mask.assign(40, 0u);
    for (int li = 0; li < 40; ++li) {
      const bool is_qsa = ((li + 1) % 4 == 0);
      const PeftLoraTarget t = is_qsa ? PeftLoraTarget::kQsaO : PeftLoraTarget::kGdnOut;
      auto& m = cyber.trunk[static_cast<size_t>(li) * kPeftLoraTrunkTargetCount + static_cast<size_t>(t)];
      m.layer = li;
      m.target = t;
      m.rank = 32;
      m.in_dim = 4096;
      m.out_dim = 2048;
      m.scale = 2.f;
      m.registered = true;
      m.active = true;
      m.a_is_bf16 = false;
      m.b_is_bf16 = false;
      m.a_f32.assign(static_cast<size_t>(32) * 4096, 0.01f);
      m.b_f32_t.assign(static_cast<size_t>(32) * 2048, 0.01f);
      if (li < 24) {
        auto& sd = cyber.trunk[static_cast<size_t>(li) * kPeftLoraTrunkTargetCount +
                               static_cast<size_t>(PeftLoraTarget::kShDown)];
        sd.layer = li;
        sd.target = PeftLoraTarget::kShDown;
        sd.rank = 32;
        sd.in_dim = 512;
        sd.out_dim = 2048;
        sd.scale = 2.f;
        sd.registered = true;
        sd.active = true;
        sd.a_is_bf16 = false;
        sd.b_is_bf16 = false;
        sd.a_f32.assign(static_cast<size_t>(32) * 512, 0.01f);
        sd.b_f32_t.assign(static_cast<size_t>(32) * 2048, 0.01f);
      }
    }
    cyber.registered_modules = 190;
    cyber.active_modules = 64;
    cyber.skipped_zero_modules = 126;
    cyber.has_trunk_targets = true;

    MockAllocState st;
    g_mock = &st;
    PeftLoraGpuStorage gpu;
    gpu.Load(cyber, 32, nullptr, nullptr, MakeMockOps());
    assert(st.alloc_calls == 1 && st.copy_calls == 1 && gpu.ArenaBytes() == 39325696u &&
           gpu.ArenaBytes() < 38u * 1024u * 1024u);
    gpu.Free();
    assert(st.free_calls == 1 && st.live.empty());
  }

  g_mock = nullptr;
  std::printf("PASS %-34s single-arena 64B align, OOM/copy rollback, HIP_OK_CLEANUP\n",
              "raii_oom_cleanup_teardown");
}

// Verifies fused HalfGemmOutLoraKernel against stock HalfGemmOutKernel + CPU reference for F32/BF16 B_T,
// kEpiStore / kEpiResidual / kEpiResidualFp16, non-multiple-of-128 tail rows, and rank=32 and rank=48.
void RunFusedHalfGemmOutLoraTest() {
  constexpr int I = 256;
  constexpr int O = kHidden;
  constexpr int R = 135;
  constexpr int kHStride = kWide + 64;

  const std::vector<float> x_raw = RandValues(static_cast<size_t>(R) * I, 0.5f, 301u);
  std::vector<__half> x_pk(static_cast<size_t>(R) * I);
  std::vector<float> x_f32(static_cast<size_t>(R) * I);
  for (int t = 0; t < R; ++t) {
    for (int d = 0; d < I; ++d) {
      const uint16_t hb = F32ToF16Rn(x_raw[static_cast<size_t>(t) * I + d]);
      x_f32[static_cast<size_t>(t) * I + d] = F16BitsToF32(hb);
      x_pk[PeftLoraPackedIndex(t, d, R)] = U16ToHalf(hb);
    }
  }
  const std::vector<float> w_raw = RandValues(static_cast<size_t>(I) * O, 0.2f, 302u);
  std::vector<__half> w_copy(static_cast<size_t>(I) * O);
  for (size_t i = 0; i < w_raw.size(); ++i) w_copy[i] = U16ToHalf(F32ToF16Rn(w_raw[i]));
  const std::vector<float> svh_raw = RandValues(O, 1.0f, 303u);
  std::vector<__half> svh(O);
  for (int i = 0; i < O; ++i) svh[i] = U16ToHalf(F32ToF16Rn(svh_raw[i] + 0.5f));
  const std::vector<float> post = RandValues(static_cast<size_t>(R) * kStreams, 1.2f, 304u);
  const std::vector<float> h_init_f32 = RandValues(static_cast<size_t>(R) * kHStride, 1.5f, 305u);
  std::vector<uint16_t> h_init_f16(h_init_f32.size());
  for (size_t i = 0; i < h_init_f32.size(); ++i) h_init_f16[i] = F32ToF16Rn(h_init_f32[i]);

  __half* dx_pk = ToDevice(x_pk);
  __half* dw_copy = ToDevice(w_copy);
  __half* dsvh = ToDevice(svh);
  float* dpost = ToDevice(post);
  float* dy_base = nullptr;
  HIP_OK(hipMalloc(&dy_base, static_cast<size_t>(R) * O * sizeof(float)));

  const HalfGemmJob hjob{dx_pk, dw_copy, I, O, R, R};
  const std::vector<Exl3GemmItem> hitems = HalfItems({hjob}, HalfGroupFor(O));
  HalfGemmJob* dhjobs = ToDevice(std::vector<HalfGemmJob>{hjob});
  Exl3GemmItem* dhitems = ToDevice(hitems);

  LinJob ljob{};
  ljob.svh = dsvh;
  ljob.dst = dy_base;
  ljob.aux = dpost;
  ljob.I = I;
  ljob.O = O;
  ljob.R = R;
  ljob.ldd = O;
  ljob.epi = kEpiStore;
  LinJob* dljob = ToDevice(std::vector<LinJob>{ljob});

  HalfGemmOutKernel<kHalfKC><<<static_cast<int>(hitems.size()), 128>>>(dljob, dhjobs, dhitems,
                                                                       static_cast<int>(hitems.size()));
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> y_base(static_cast<size_t>(R) * O);
  HIP_OK(hipMemcpy(y_base.data(), dy_base, y_base.size() * sizeof(float), hipMemcpyDeviceToHost));

  float* dH_f32 = nullptr;
  uint16_t* dH_f16 = nullptr;
  HIP_OK(hipMalloc(&dH_f32, h_init_f32.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dH_f16, h_init_f16.size() * sizeof(uint16_t)));

  double worst_f32 = 0.0;
  double worst_f16_ulp = 0.0;
  for (int rank : {13, 32, 48}) {
    for (bool b_bf16 : {false, true}) {
      const PeftLoraModule mod = MakeSyntheticModule(I, O, rank, 64.0, false, false, b_bf16, 310u + rank + int(b_bf16));
      PeftLoraModuleStorage storage;
      storage.Upload(mod);
      float* dmid = nullptr;
      HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * rank * sizeof(float)));
      LaunchPeftLoraProjAF16(storage.Dev(), dx_pk, I, dmid, R, 0, false, R, 0);

      std::vector<float> y_total = y_base;
      PeftLoraAddRef(mod, x_f32.data(), I, y_total.data(), O, R);

      const void* b_ptr = b_bf16 ? static_cast<const void*>(storage.Dev().b_bf16_t)
                                 : static_cast<const void*>(storage.Dev().b_f32_t);

      // 1. kEpiResidualFp16
      HIP_OK(hipMemcpy(dH_f16, h_init_f16.data(), h_init_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
      ljob.dst = reinterpret_cast<float*>(dH_f16);
      ljob.ldd = kHStride;
      ljob.epi = kEpiResidualFp16;
      HIP_OK(hipMemcpy(dljob, &ljob, sizeof(LinJob), hipMemcpyHostToDevice));
      if (b_bf16) {
        HalfGemmOutLoraKernel<kHalfKC, true><<<static_cast<int>(hitems.size()), 128>>>(
            dljob, dhjobs, dhitems, static_cast<int>(hitems.size()), dmid, b_ptr, rank);
      } else {
        HalfGemmOutLoraKernel<kHalfKC, false><<<static_cast<int>(hitems.size()), 128>>>(
            dljob, dhjobs, dhitems, static_cast<int>(hitems.size()), dmid, b_ptr, rank);
      }
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      std::vector<uint16_t> got_f16(h_init_f16.size());
      HIP_OK(hipMemcpy(got_f16.data(), dH_f16, got_f16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
      for (int t = 0; t < R; ++t) {
        for (int s = 0; s < kStreams; ++s) {
          const float g = post[static_cast<size_t>(t) * kStreams + s];
          for (int o = 0; o < O; ++o) {
            const size_t idx = static_cast<size_t>(t) * kHStride + static_cast<size_t>(s) * O + o;
            const float exp_f = std::fmaf(g, y_total[static_cast<size_t>(t) * O + o], F16BitsToF32(h_init_f16[idx]));
            const float got_f = F16BitsToF32(got_f16[idx]);
            const float exp_h = F16BitsToF32(F32ToF16Rn(exp_f));
            const float ulp = F16UlpAt(exp_f);
            const double err = std::fabs(double(got_f) - double(exp_h));
            if (std::fabs(exp_f) >= 1e-2f) worst_f16_ulp = std::max(worst_f16_ulp, err / double(ulp));
            if (err > double(ulp) + 1e-5) {
              std::fprintf(stderr, "FAIL: HalfGemmOutLora F16 rank=%d bf16=%d t=%d s=%d o=%d err=%.3e ulp=%.3e\n",
                           rank, int(b_bf16), t, s, o, err, ulp);
              std::exit(1);
            }
          }
        }
      }

      // 2. kEpiResidual (FP32)
      HIP_OK(hipMemcpy(dH_f32, h_init_f32.data(), h_init_f32.size() * sizeof(float), hipMemcpyHostToDevice));
      ljob.dst = dH_f32;
      ljob.ldd = kHStride;
      ljob.epi = kEpiResidual;
      HIP_OK(hipMemcpy(dljob, &ljob, sizeof(LinJob), hipMemcpyHostToDevice));
      if (b_bf16) {
        HalfGemmOutLoraKernel<kHalfKC, true><<<static_cast<int>(hitems.size()), 128>>>(
            dljob, dhjobs, dhitems, static_cast<int>(hitems.size()), dmid, b_ptr, rank);
      } else {
        HalfGemmOutLoraKernel<kHalfKC, false><<<static_cast<int>(hitems.size()), 128>>>(
            dljob, dhjobs, dhitems, static_cast<int>(hitems.size()), dmid, b_ptr, rank);
      }
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> got_f32(h_init_f32.size());
      HIP_OK(hipMemcpy(got_f32.data(), dH_f32, got_f32.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (int t = 0; t < R; ++t) {
        for (int s = 0; s < kStreams; ++s) {
          const float g = post[static_cast<size_t>(t) * kStreams + s];
          for (int o = 0; o < O; ++o) {
            const size_t idx = static_cast<size_t>(t) * kHStride + static_cast<size_t>(s) * O + o;
            const float exp_f = h_init_f32[idx] + g * y_total[static_cast<size_t>(t) * O + o];
            worst_f32 = std::max(worst_f32, std::fabs(double(got_f32[idx]) - double(exp_f)));
          }
        }
      }
      HIP_OK(hipFree(dmid));
    }
  }
  if (worst_f32 > 1e-5 || worst_f16_ulp > 1.0) {
    std::fprintf(stderr, "FAIL: fused_half_gemm_out_lora worst_f32=%.3e worst_f16_ulp=%.2f\n", worst_f32,
                 worst_f16_ulp);
    std::exit(1);
  }
  HIP_OK(hipFree(dx_pk));
  HIP_OK(hipFree(dw_copy));
  HIP_OK(hipFree(dsvh));
  HIP_OK(hipFree(dpost));
  HIP_OK(hipFree(dy_base));
  HIP_OK(hipFree(dhjobs));
  HIP_OK(hipFree(dhitems));
  HIP_OK(hipFree(dljob));
  HIP_OK(hipFree(dH_f32));
  HIP_OK(hipFree(dH_f16));
  std::printf("PASS %-34s max_f32=%.3e f16_ulp=%.2f (R=%d, r={13,32,48}, F32/BF16)\n", "fused_half_gemm_out_lora",
              worst_f32, worst_f16_ulp, R);
}

// Regression tests for R1 H1 (WMMA FP16 overflow on kAMode==0 f=32784.f and kAMode==1 f=65536.f) and
// R1 H2 (exact FP32 preservation on 0.1f and 1e-12f without a_hilo truncation).
void RunWmmaOverflowAndExactPrecisionTests() {
  constexpr int R = 64;
  constexpr int I = 64;
  constexpr int O = 64;
  constexpr int kRank = 4;

  // H1a: kAMode == 0 (FP32 A with |f| = 32784.f > 32000.f, so PackAF32ToHiLo falls back to a_f32).
  // Must stay on PeftLoraProjATiledKernel and avoid FP16 residual overflow (0 * inf = NaN).
  {
    PeftLoraModule mod = MakeSyntheticModule(I, O, kRank, double(kRank), false, false, false, 901u);
    mod.a_f32.assign(static_cast<size_t>(kRank) * I, 0.f);
    for (int k = 0; k < kRank; ++k) mod.a_f32[static_cast<size_t>(k) * I + 1] = 0.25f;
    mod.a_f32[0 * I + 0] = 32784.f;
    mod.a_f32[1 * I + 0] = -32784.f;

    PeftLoraModuleStorage storage;
    storage.Upload(mod);
    assert(storage.Dev().a_f32 != nullptr && storage.Dev().a_hilo == nullptr);

    for (bool packed : {false, true}) {
      std::vector<__half> x_h(static_cast<size_t>(R) * I, U16ToHalf(0u));
      for (int t = 0; t < R; ++t) {
        const uint16_t x0 = F32ToF16Rn((t & 1) ? 1.f : 0.f);
        const uint16_t x1 = F32ToF16Rn(1.f);
        if (packed) {
          x_h[PeftLoraPackedIndex(t, 0, R)] = U16ToHalf(x0);
          x_h[PeftLoraPackedIndex(t, 1, R)] = U16ToHalf(x1);
        } else {
          x_h[static_cast<size_t>(t) * I + 0] = U16ToHalf(x0);
          x_h[static_cast<size_t>(t) * I + 1] = U16ToHalf(x1);
        }
      }
      __half* dx = ToDevice(x_h);
      float* dmid = nullptr;
      HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * kRank * sizeof(float)));
      LaunchPeftLoraProjAF16(storage.Dev(), dx, I, dmid, R, 0, false, packed ? R : 0, 0);
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> mid(static_cast<size_t>(R) * kRank);
      HIP_OK(hipMemcpy(mid.data(), dmid, mid.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (int t = 0; t < R; ++t) {
        const float exp0 = (t & 1) ? 32784.25f : 0.25f;
        const float exp1 = (t & 1) ? -32783.75f : 0.25f;
        const float got0 = mid[static_cast<size_t>(t) * kRank + 0];
        const float got1 = mid[static_cast<size_t>(t) * kRank + 1];
        if (!std::isfinite(got0) || !std::isfinite(got1) || std::fabs(got0 - exp0) > 1e-3f ||
            std::fabs(got1 - exp1) > 1e-3f) {
          std::fprintf(stderr, "FAIL: H1a kAMode==0 overflow packed=%d t=%d got=(%.6g, %.6g) exp=(%.6g, %.6g)\n",
                       int(packed), t, got0, got1, exp0, exp1);
          std::exit(1);
        }
      }
      HIP_OK(hipFree(dx));
      HIP_OK(hipFree(dmid));
    }
  }

  // H1b: kAMode == 1 (BF16 A with |f| = 65536.f > 65280.f -> must fall back from WMMA; |f| = 65280.f -> safe WMMA).
  for (float peak : {65536.f, 65280.f}) {
    PeftLoraModule mod = MakeSyntheticModule(I, O, kRank, double(kRank), false, true, false, 902u);
    mod.a_bf16.assign(static_cast<size_t>(kRank) * I, F32ToBf16(0.f));
    mod.a_bf16[0 * I + 0] = F32ToBf16(peak);
    mod.a_bf16[0 * I + 1] = F32ToBf16(-peak);
    mod.a_bf16[0 * I + 2] = F32ToBf16(0.25f);
    mod.a_bf16[1 * I + 2] = F32ToBf16(1e-6f);
    for (size_t i = 0; i < mod.a_bf16.size(); ++i) mod.a_f32[i] = peft_lora_detail::Bf16ToF32(mod.a_bf16[i]);

    PeftLoraModuleStorage storage;
    storage.Upload(mod);
    assert(storage.Dev().a_bf16 != nullptr && storage.Dev().a_bf16_wmma_safe == (peak <= 65280.f));

    // Also confirm PeftLoraGpuStorage::Load sets the identical load-time a_bf16_wmma_safe flag.
    {
      PeftLoraHost host;
      host.cfg.r = kRank;
      host.cfg.scale = 1.f;
      host.geom = {1, 1, I, O, I, 4, O, 64, I, 16, 32, O};
      host.sha256 = std::string(64, 'b');
      host.trunk.resize(kPeftLoraTrunkTargetCount);
      host.layer_active_mask.assign(1, 1u << static_cast<int>(PeftLoraTarget::kGdnOut));
      host.trunk[static_cast<size_t>(PeftLoraTarget::kGdnOut)] = mod;
      host.registered_modules = 1;
      host.active_modules = 1;
      host.has_trunk_targets = true;
      PeftLoraGpuStorage gpu;
      gpu.Load(host, R);
      const PeftLoraDev* gd = gpu.Find(0, PeftLoraTarget::kGdnOut);
      assert(gd != nullptr && gd->a_bf16 != nullptr && gd->a_bf16_wmma_safe == (peak <= 65280.f));
    }

    for (bool packed : {false, true}) {
      std::vector<__half> x_h(static_cast<size_t>(R) * I, U16ToHalf(0u));
      for (int t = 0; t < R; ++t) {
        const uint16_t x01 = F32ToF16Rn((t & 1) ? 0.f : 1.f);
        const uint16_t x2 = F32ToF16Rn(1.f);
        if (packed) {
          x_h[PeftLoraPackedIndex(t, 0, R)] = U16ToHalf(x01);
          x_h[PeftLoraPackedIndex(t, 1, R)] = U16ToHalf(x01);
          x_h[PeftLoraPackedIndex(t, 2, R)] = U16ToHalf(x2);
        } else {
          x_h[static_cast<size_t>(t) * I + 0] = U16ToHalf(x01);
          x_h[static_cast<size_t>(t) * I + 1] = U16ToHalf(x01);
          x_h[static_cast<size_t>(t) * I + 2] = U16ToHalf(x2);
        }
      }
      __half* dx = ToDevice(x_h);
      float* dmid = nullptr;
      HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * kRank * sizeof(float)));
      LaunchPeftLoraProjAF16(storage.Dev(), dx, I, dmid, R, 0, false, packed ? R : 0, 0);
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> mid(static_cast<size_t>(R) * kRank);
      HIP_OK(hipMemcpy(mid.data(), dmid, mid.size() * sizeof(float), hipMemcpyDeviceToHost));
      const float exp1 = peft_lora_detail::Bf16ToF32(F32ToBf16(1e-6f));
      // When peak <= 65280.f, WMMA executes (+65280 - 65280 + 0.25) in FP32 RTZ with 1 ULP at 65280 = 2^-8 = 3.91e-3.
      const float tol0 = (peak <= 65280.f) ? 4e-3f : 1e-3f;
      for (int t = 0; t < R; ++t) {
        const float got0 = mid[static_cast<size_t>(t) * kRank + 0];
        const float got1 = mid[static_cast<size_t>(t) * kRank + 1];
        if (!std::isfinite(got0) || !std::isfinite(got1) || std::fabs(got0 - 0.25f) > tol0 ||
            std::fabs(got1 - exp1) > 1e-8f) {
          std::fprintf(stderr, "FAIL: H1b kAMode==1 peak=%.1f packed=%d t=%d got=(%.6g, %.6g) exp=(0.25, %.6g)\n",
                       peak, int(packed), t, got0, got1, exp1);
          std::exit(1);
        }
      }
      HIP_OK(hipFree(dx));
      HIP_OK(hipFree(dmid));
    }
  }

  // H2: Exact mode must preserve 0.1f to 0 ULP and must not flush 1e-12f (< 2^-37) to 0.
  {
    PeftLoraModule mod = MakeSyntheticModule(I, O, kRank, double(kRank), false, false, false, 903u);
    mod.a_f32.assign(static_cast<size_t>(kRank) * I, 0.f);
    mod.a_f32[0 * I + 0] = 0.1f;
    mod.a_f32[1 * I + 0] = 1e-12f;
    mod.a_f32[2 * I + 1] = -0.1f;
    mod.a_f32[3 * I + 1] = -1e-12f;

    PeftLoraModuleStorage storage;
    storage.Upload(mod, nullptr, PeftLoraHipAllocOps::Default(), false);
    assert(storage.Dev().a_f32 != nullptr && storage.Dev().a_hilo == nullptr);

    // Also confirm default allow_hilo_pack=true still packs a_hilo, while allow_hilo_pack=false keeps exact a_f32
    // in PeftLoraGpuStorage::Load.
    {
      PeftLoraHost host;
      host.cfg.r = kRank;
      host.cfg.scale = 1.f;
      host.geom = {1, 1, I, O, I, 4, O, 64, I, 16, 32, O};
      host.sha256 = std::string(64, 'e');
      host.trunk.resize(kPeftLoraTrunkTargetCount);
      host.layer_active_mask.assign(1, 1u << static_cast<int>(PeftLoraTarget::kGdnOut));
      host.trunk[static_cast<size_t>(PeftLoraTarget::kGdnOut)] = mod;
      host.registered_modules = 1;
      host.active_modules = 1;
      host.has_trunk_targets = true;
      PeftLoraGpuStorage gpu_default;
      gpu_default.Load(host, R);
      const PeftLoraDev* gd_def = gpu_default.Find(0, PeftLoraTarget::kGdnOut);
      assert(gd_def != nullptr && gd_def->a_hilo != nullptr && gd_def->a_f32 == nullptr);
      PeftLoraGpuStorage gpu_exact;
      gpu_exact.Load(host, R, nullptr, nullptr, PeftLoraHipAllocOps::Default(), false);
      const PeftLoraDev* gd_ex = gpu_exact.Find(0, PeftLoraTarget::kGdnOut);
      assert(gd_ex != nullptr && gd_ex->a_f32 != nullptr && gd_ex->a_hilo == nullptr);
    }
    std::vector<float> x_f32(static_cast<size_t>(R) * I, 0.f);
    std::vector<__half> x_f16(static_cast<size_t>(R) * I, U16ToHalf(0u));
    for (int t = 0; t < R; ++t) {
      x_f32[static_cast<size_t>(t) * I + 0] = 1.f;
      x_f32[static_cast<size_t>(t) * I + 1] = 1.f;
      x_f16[static_cast<size_t>(t) * I + 0] = U16ToHalf(F32ToF16Rn(1.f));
      x_f16[static_cast<size_t>(t) * I + 1] = U16ToHalf(F32ToF16Rn(1.f));
    }
    float* dx_f32 = ToDevice(x_f32);
    __half* dx_f16 = ToDevice(x_f16);
    float* dmid = nullptr;
    HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * kRank * sizeof(float)));

    const float exp[4] = {0.1f, 1e-12f, -0.1f, -1e-12f};
    auto check_exact_bits = [&](const char* tag, int rows) {
      std::vector<float> mid(static_cast<size_t>(rows) * kRank);
      HIP_OK(hipMemcpy(mid.data(), dmid, mid.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (int t = 0; t < rows; ++t) {
        for (int k = 0; k < 4; ++k) {
          uint32_t gb = 0, eb = 0;
          std::memcpy(&gb, &mid[static_cast<size_t>(t) * kRank + k], 4);
          std::memcpy(&eb, &exp[k], 4);
          if (gb != eb) {
            std::fprintf(stderr, "FAIL: H2 exact precision %s R=%d t=%d k=%d got=%.9g (0x%08x) exp=%.9g (0x%08x)\n",
                         tag, rows, t, k, mid[static_cast<size_t>(t) * kRank + k], gb, exp[k], eb);
            std::exit(1);
          }
        }
      }
    };
    LaunchPeftLoraProjAF32(storage.Dev(), dx_f32, I, dmid, 1, 0, true);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    check_exact_bits("f32_r1", 1);

    LaunchPeftLoraProjAF32(storage.Dev(), dx_f32, I, dmid, R, 0, true);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    check_exact_bits("f32_r64", R);

    LaunchPeftLoraProjAF16(storage.Dev(), dx_f16, I, dmid, R, 0, true, 0, 0);
    HIP_OK(hipGetLastError());
    HIP_OK(hipDeviceSynchronize());
    check_exact_bits("f16_r64", R);

    HIP_OK(hipFree(dx_f32));
    HIP_OK(hipFree(dx_f16));
    HIP_OK(hipFree(dmid));
  }

  std::printf("PASS %-34s H1 kAMode={0,1} overflow fallback + H2 exact 0.1f/1e-12f\n",
              "wmma_overflow_and_exact_precision");
}

// Verifies fused PrefillMoeCombineLoraKernel and PrefillMoeCombineDynLoraKernel against stock combine + CPU ref.
void RunFusedMoeCombineLoraTest() {
  constexpr int R = 135;
  constexpr int kHStride = kWide + 64;
  constexpr int kTestExperts = 4;  // reuse first 4 routed expert IDs + kExperts shared slot

  const std::vector<float> svh_raw = RandValues(kHidden, 0.8f, 401u);
  std::vector<__half> svh(kHidden);
  for (int i = 0; i < kHidden; ++i) svh[i] = U16ToHalf(F32ToF16Rn(svh_raw[i] + 0.5f));
  __half* dsvh = ToDevice(svh);

  const std::vector<float> post = RandValues(static_cast<size_t>(R) * kStreams, 1.2f, 402u);
  const std::vector<float> h_init_f32 = RandValues(static_cast<size_t>(R) * kHStride, 1.5f, 403u);
  std::vector<uint16_t> h_init_f16(h_init_f32.size());
  for (size_t i = 0; i < h_init_f32.size(); ++i) h_init_f16[i] = F32ToF16Rn(h_init_f32[i]);

  float* dpost = ToDevice(post);
  float* dH_f32 = nullptr;
  uint16_t* dH_f16 = nullptr;
  float* dy_base = nullptr;
  HIP_OK(hipMalloc(&dH_f32, h_init_f32.size() * sizeof(float)));
  HIP_OK(hipMalloc(&dH_f16, h_init_f16.size() * sizeof(uint16_t)));
  HIP_OK(hipMalloc(&dy_base, static_cast<size_t>(R) * kHidden * sizeof(float)));

  double worst_f32 = 0.0;
  double worst_f16_ulp = 0.0;

  for (int top_k : {kTopK, 4}) {
    const int slots = top_k + 1;
    std::vector<int> selected(static_cast<size_t>(R) * top_k);
    std::vector<int> counts(kExperts, 0);
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < top_k; ++k) {
        const int e = (r * 3 + k) % kTestExperts;
        selected[static_cast<size_t>(r) * top_k + k] = e;
        counts[e]++;
      }
    }
    std::vector<int> offsets(kExperts + 1, 0);
    for (int e = 0; e < kExperts; ++e) offsets[e + 1] = offsets[e] + counts[e];
    std::vector<int> cursor = offsets;
    std::vector<int> inverse(static_cast<size_t>(R) * top_k);
    for (int r = 0; r < R; ++r) {
      for (int k = 0; k < top_k; ++k) {
        const int e = selected[static_cast<size_t>(r) * top_k + k];
        inverse[static_cast<size_t>(r) * top_k + k] = cursor[e]++;
      }
    }
    const size_t total_pd_rows = static_cast<size_t>(offsets[kExperts]) + R;
    const std::vector<float> pd_raw = RandValues(total_pd_rows * kHidden, 0.3f, 410u + top_k);
    std::vector<__half> pd_h(pd_raw.size());
    for (size_t i = 0; i < pd_raw.size(); ++i) pd_h[i] = U16ToHalf(F32ToF16Rn(pd_raw[i]));
    const std::vector<float> wts = RandValues(static_cast<size_t>(R) * slots, 0.6f, 420u + top_k);

    int* dsel = ToDevice(selected);
    int* doff = ToDevice(offsets);
    int* dinv = ToDevice(inverse);
    __half* dpd_h = ToDevice(pd_h);
    float* dpd_f32 = ToDevice(pd_raw);
    float* dwts = ToDevice(wts);

    for (bool half_pd : {true, false}) {
      std::vector<LinJob> down_jobs(kExperts + 1);
      for (int e = 0; e < kExperts; ++e) {
        down_jobs[e].svh = dsvh;
        down_jobs[e].partial = half_pd ? reinterpret_cast<float*>(dpd_h + static_cast<size_t>(offsets[e]) * kHidden)
                                       : (dpd_f32 + static_cast<size_t>(offsets[e]) * kHidden);
        down_jobs[e].O = kHidden;
        down_jobs[e].R = counts[e];
        down_jobs[e].S = 1;
      }
      down_jobs[kExperts].svh = dsvh;
      down_jobs[kExperts].partial =
          half_pd ? reinterpret_cast<float*>(dpd_h + static_cast<size_t>(offsets[kExperts]) * kHidden)
                  : (dpd_f32 + static_cast<size_t>(offsets[kExperts]) * kHidden);
      down_jobs[kExperts].O = kHidden;
      down_jobs[kExperts].R = R;
      down_jobs[kExperts].S = 1;
      LinJob* ddown = ToDevice(down_jobs);

      PrefillMoe pm{};
      pm.dispatch.rows = R;
      pm.dispatch.top_k = top_k;
      pm.dispatch.selected = dsel;
      pm.dispatch.offsets = doff;
      pm.inverse = dinv;
      pm.down = ddown;
      pm.top_k = top_k;

#ifdef MODULAR_BUILD
      LaunchPrefillMoeCombineModular(half_pd, true, R, pm, dwts, nullptr, dy_base, kHidden, false);
#else
      const int blocks = (R * (kHidden / 128) + 7) / 8;
      if (top_k == kTopK) {
        if (half_pd) PrefillMoeCombineKernel<true, true><<<blocks, 256>>>(pm, dwts, nullptr, dy_base, kHidden);
        else PrefillMoeCombineKernel<false, true><<<blocks, 256>>>(pm, dwts, nullptr, dy_base, kHidden);
      } else {
        if (half_pd) PrefillMoeCombineDynKernel<true, true><<<blocks, 256>>>(pm, dwts, nullptr, dy_base, kHidden);
        else PrefillMoeCombineDynKernel<false, true><<<blocks, 256>>>(pm, dwts, nullptr, dy_base, kHidden);
      }
#endif
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> y_base(static_cast<size_t>(R) * kHidden);
      HIP_OK(hipMemcpy(y_base.data(), dy_base, y_base.size() * sizeof(float), hipMemcpyDeviceToHost));

      for (int rank : {13, 32, 48}) {
        for (bool b_bf16 : {false, true}) {
          const PeftLoraModule mod = MakeSyntheticModule(kMoeInter, kHidden, rank, 64.0, false, false, b_bf16,
                                                         430u + top_k + rank + int(b_bf16) + (half_pd ? 0u : 100u));
          PeftLoraModuleStorage storage;
          storage.Upload(mod);
          const std::vector<float> x_raw = RandValues(static_cast<size_t>(R) * kMoeInter, 0.5f, 440u + rank);
          std::vector<__half> x_pk(static_cast<size_t>(R) * kMoeInter);
          std::vector<float> x_f32(static_cast<size_t>(R) * kMoeInter);
          for (int r = 0; r < R; ++r) {
            for (int d = 0; d < kMoeInter; ++d) {
              const uint16_t hb = F32ToF16Rn(x_raw[static_cast<size_t>(r) * kMoeInter + d]);
              x_f32[static_cast<size_t>(r) * kMoeInter + d] = F16BitsToF32(hb);
              x_pk[PeftLoraPackedIndex(r, d, R)] = U16ToHalf(hb);
            }
          }
          __half* dx_pk = ToDevice(x_pk);
          float* dmid = nullptr;
          HIP_OK(hipMalloc(&dmid, static_cast<size_t>(R) * rank * sizeof(float)));
          LaunchPeftLoraProjAF16(storage.Dev(), dx_pk, kMoeInter, dmid, R, 0, false, R, 0);

          std::vector<float> delta(static_cast<size_t>(R) * kHidden, 0.f);
          PeftLoraAddRef(mod, x_f32.data(), kMoeInter, delta.data(), kHidden, R);

          const void* b_ptr = b_bf16 ? static_cast<const void*>(storage.Dev().b_bf16_t)
                                     : static_cast<const void*>(storage.Dev().b_f32_t);

          // 1. H_FP16 = true
          HIP_OK(hipMemcpy(dH_f16, h_init_f16.data(), h_init_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
#ifdef MODULAR_BUILD
          LaunchPrefillMoeCombineLoraModular(half_pd, false, R, pm, dwts, dpost, reinterpret_cast<float*>(dH_f16),
                                             kHStride, true, dmid, b_ptr, rank, b_bf16);
#else
          DispatchPrefillMoeCombineLora(half_pd, false, R, pm, dwts, dpost, reinterpret_cast<float*>(dH_f16), kHStride,
                                        true, dmid, b_ptr, rank, b_bf16);
#endif
          HIP_OK(hipGetLastError());
          HIP_OK(hipDeviceSynchronize());
          std::vector<uint16_t> got_f16(h_init_f16.size());
          HIP_OK(hipMemcpy(got_f16.data(), dH_f16, got_f16.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
          for (int r = 0; r < R; ++r) {
            const float ws = wts[static_cast<size_t>(r) * slots + top_k];
            for (int s = 0; s < kStreams; ++s) {
              const float g = post[static_cast<size_t>(r) * kStreams + s];
              for (int o = 0; o < kHidden; ++o) {
                const size_t idx = static_cast<size_t>(r) * kHStride + static_cast<size_t>(s) * kHidden + o;
                const float yt = std::fmaf(ws, delta[static_cast<size_t>(r) * kHidden + o],
                                           y_base[static_cast<size_t>(r) * kHidden + o]);
                const float exp_f = std::fmaf(g, yt, F16BitsToF32(h_init_f16[idx]));
                const float got_f = F16BitsToF32(got_f16[idx]);
                const float exp_h = F16BitsToF32(F32ToF16Rn(exp_f));
                const float ulp = F16UlpAt(exp_f);
                const double err = std::fabs(double(got_f) - double(exp_h));
                if (std::fabs(exp_f) >= 1e-2f) worst_f16_ulp = std::max(worst_f16_ulp, err / double(ulp));
                if (err > double(ulp) + 1e-5) {
                  std::fprintf(stderr,
                               "FAIL: MoeCombineLora F16 tk=%d half_pd=%d rank=%d bf16=%d r=%d s=%d o=%d err=%.3e\n",
                               top_k, int(half_pd), rank, int(b_bf16), r, s, o, err);
                  std::exit(1);
                }
              }
            }
          }

          // 2. H_FP16 = false (FP32)
          HIP_OK(hipMemcpy(dH_f32, h_init_f32.data(), h_init_f32.size() * sizeof(float), hipMemcpyHostToDevice));
#ifdef MODULAR_BUILD
          LaunchPrefillMoeCombineLoraModular(half_pd, false, R, pm, dwts, dpost, dH_f32, kHStride, false, dmid, b_ptr,
                                             rank, b_bf16);
#else
          DispatchPrefillMoeCombineLora(half_pd, false, R, pm, dwts, dpost, dH_f32, kHStride, false, dmid, b_ptr, rank,
                                        b_bf16);
#endif
          HIP_OK(hipGetLastError());
          HIP_OK(hipDeviceSynchronize());
          std::vector<float> got_f32(h_init_f32.size());
          HIP_OK(hipMemcpy(got_f32.data(), dH_f32, got_f32.size() * sizeof(float), hipMemcpyDeviceToHost));
          for (int r = 0; r < R; ++r) {
            const float ws = wts[static_cast<size_t>(r) * slots + top_k];
            for (int s = 0; s < kStreams; ++s) {
              const float g = post[static_cast<size_t>(r) * kStreams + s];
              for (int o = 0; o < kHidden; ++o) {
                const size_t idx = static_cast<size_t>(r) * kHStride + static_cast<size_t>(s) * kHidden + o;
                const float yt = std::fmaf(ws, delta[static_cast<size_t>(r) * kHidden + o],
                                           y_base[static_cast<size_t>(r) * kHidden + o]);
                const float exp_f = h_init_f32[idx] + g * yt;
                worst_f32 = std::max(worst_f32, std::fabs(double(got_f32[idx]) - double(exp_f)));
              }
            }
          }
          HIP_OK(hipFree(dx_pk));
          HIP_OK(hipFree(dmid));
        }
      }
      HIP_OK(hipFree(ddown));
    }
    HIP_OK(hipFree(dsel));
    HIP_OK(hipFree(doff));
    HIP_OK(hipFree(dinv));
    HIP_OK(hipFree(dpd_h));
    HIP_OK(hipFree(dpd_f32));
    HIP_OK(hipFree(dwts));
  }
  if (worst_f32 > 1e-5 || worst_f16_ulp > 1.0) {
    std::fprintf(stderr, "FAIL: fused_moe_combine_lora worst_f32=%.3e worst_f16_ulp=%.2f\n", worst_f32, worst_f16_ulp);
    std::exit(1);
  }
  HIP_OK(hipFree(dsvh));
  HIP_OK(hipFree(dpost));
  HIP_OK(hipFree(dH_f32));
  HIP_OK(hipFree(dH_f16));
  HIP_OK(hipFree(dy_base));
  std::printf("PASS %-34s max_f32=%.3e f16_ulp=%.2f (R=%d, native+dyn, half_pd={0,1}, r={13,32,48})\n",
              "fused_moe_combine_lora", worst_f32, worst_f16_ulp, R);
}

}  // namespace

int main() {
  const std::vector<int> kFullLadder = {1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256, 512};
  const std::vector<int> kMixLadder = {1, 3, 4, 8, 32, 64, 256, 512};

  // 1. Qwen4 geometry: shared_expert.down_proj (512 -> 2048), o_proj/out_proj (4096 -> 2048),
  //    qkv/q_proj (2048 -> 8192), k_proj/sh_gate (2048 -> 512), all epilogues & dtypes.
  RunCase({"qwen4_sh_down_f32_w_bf16", 512, 2048, 32, 64.0, false, false, false, true, true,
           PeftLoraEpilogue::kWeightedAddF32, true, 9, 8, 0, 0, 0, false, kFullLadder, 1u});
  RunCase({"qwen4_sh_down_pk_hc_f32", 512, 2048, 32, 64.0, false, true, true, false, true,
           PeftLoraEpilogue::kHcResidualF32, true, 9, 8, 0, 64, 17, false, kFullLadder, 2u});
  RunCase({"qwen4_sh_down_pk_hc_f16", 512, 2048, 32, 64.0, false, true, true, false, true,
           PeftLoraEpilogue::kHcResidualF16, true, 9, 8, 0, 64, 17, false, kFullLadder, 3u});
  RunCase({"qwen4_oproj_h_hc_f32_r32", 4096, 2048, 32, 64.0, false, true, false, false, true,
           PeftLoraEpilogue::kHcResidualF32, false, 1, 0, 0, 0, 0, false, kFullLadder, 4u});
  RunCase({"qwen4_oproj_pk_hc_f16_r32", 4096, 2048, 32, 64.0, false, true, true, true, true,
           PeftLoraEpilogue::kHcResidualF16, false, 1, 0, 0, 128, 0, false, kMixLadder, 5u});
  RunCase({"qwen4_qkv_f32_plain_r64", 2048, 8192, 64, 64.0, true, false, false, true, true,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 0, 0, 0, false, kMixLadder, 6u});
  RunCase({"qwen4_qkv_f16_out_r8", 2048, 8192, 8, 16.0, false, false, false, false, false,
           PeftLoraEpilogue::kAddF16, false, 1, 0, 0, 0, 0, false, kMixLadder, 7u});
  RunCase({"qwen4_sh_gate_f32_r1", 2048, 512, 1, 2.0, false, false, false, true, false,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 0, 0, 0, false, kFullLadder, 8u});
  RunCase({"qwen4_exact_r512_override", 512, 2048, 32, 64.0, false, true, true, false, true,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 0, 0, 5, true, {1, 4, 32, 64, 512}, 9u});

  // 2. Flash-Next geometry: shared_expert.down_proj (640 -> 2560), out_proj (6144 -> 2560),
  //    in_proj_qkv (2560 -> 10240).
  RunCase({"fn_sh_down_w_f32_r32", 640, 2560, 32, 64.0, false, false, false, true, true,
           PeftLoraEpilogue::kWeightedAddF32, true, 11, 10, 0, 0, 0, false, kMixLadder, 10u});
  RunCase({"fn_out_proj_h_hc_f32_r8", 6144, 2560, 8, 16.0, true, true, false, false, true,
           PeftLoraEpilogue::kHcResidualF32, false, 1, 0, 0, 0, 0, false, kMixLadder, 11u});
  RunCase({"fn_out_proj_pk_hc_f16_r32", 6144, 2560, 32, 64.0, false, true, true, false, true,
           PeftLoraEpilogue::kHcResidualF16, false, 1, 0, 0, 0, 0, false, {1, 4, 32, 64, 256}, 12u});
  RunCase({"fn_qkv_f32_r64_fp32ab", 2560, 10240, 64, 128.0, false, false, false, false, false,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 0, 0, 0, false, {1, 7, 32, 64, 512}, 13u});

  // 3. Unaligned dimensions, non-multiple-of-4 FP16 fallback, padded strides, contiguous gate.
  RunCase({"unaligned_plain_f32_r13", 300, 301, 13, 19.5, false, false, false, true, true,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 17, 13, 0, false, kMixLadder, 14u});
  RunCase({"unaligned_plain_f16_r13", 300, 301, 13, 19.5, false, true, false, true, false,
           PeftLoraEpilogue::kAddF16, true, 1, 0, 11, 7, 0, false, kMixLadder, 15u});
  RunCase({"unaligned_hc_f16_scalar_r13", 300, 301, 13, 19.5, true, false, false, false, true,
           PeftLoraEpilogue::kHcResidualF16, true, 1, 0, 7, 5, 0, false, {1, 3, 8, 32, 64, 128}, 16u});

  RunCase({"wmma_kblocks1_packed_hilo", 16, 64, 16, 32.0, false, true, true, false, false,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 0, 0, 0, false, {1, 32, 64, 128}, 17u});
  RunCase({"wmma_kblocks1_unpacked_hilo", 16, 64, 16, 32.0, false, true, false, false, false,
           PeftLoraEpilogue::kAddF32, false, 1, 0, 0, 0, 0, false, {1, 32, 64, 128}, 18u});

  RunFullRowInvarianceTest();
  RunFp16ClampTest();
  RunDiskHadamardEndToEndTest();
  RunDevValidationAndFailClosedTests();
  RunRaiiOomAndCleanupTests();
  RunFusedHalfGemmOutLoraTest();
  RunWmmaOverflowAndExactPrecisionTests();
  RunFusedMoeCombineLoraTest();

  std::printf("peft_lora_gpu_test: OK\n");
  return 0;
}
