// Pure host proof for the fused DeepSeek-V4.1 Hyper-Connection pass (hc_fused.h).
// The existing default-mode sequence is Dsv41HcPostResKernel, then Dsv41HcTileKernel,
// Dsv41HcSinkhornFinalizeKernel and Dsv41HcPreMixRmsNormKernel. The fused path is
// Dsv41HcPostResMixTileKernel plus the same finalize kernel. This test emulates both
// orders thread by thread (FMA chains, lane mapping, wave butterflies, block sums) and
// requires identical bits. The fused emulation calls the hc_fused_math.h helpers that
// the device kernel calls. Device rsqrtf and __expf have no host twin, so one host stand-in
// serves both sides: the claim under test is the order, not the intrinsic.
#include "../../engine/model/deepseekv41/hc_fused_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace hf = crucible::deepseekv41::hc_fused;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

namespace {

constexpr int kLanes = 32;
constexpr int kWaves = hf::kHcThreads / kLanes;

uint32_t Bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

float FromBits(uint32_t u) {
  float x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

// Independent copy of Dsv41RoundBf16 (gpu_kernels.h) for the existing-sequence side.
float RoundBf16Ref(float x) {
  const uint32_t bits = Bits(x);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return FromBits((bits | 0x00400000u) & 0xFFFF0000u);
  const uint32_t bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return FromBits((bits + bias) & 0xFFFF0000u);
}

float RsqrtHost(float x) { return 1.0f / std::sqrt(x); }
float ExpHost(float x) { return std::exp(x); }

// Dsv41WaveSum: v += shfl_xor(v, off) for off = 16, 8, 4, 2, 1. Lane 0 holds the result.
float WaveSum32(const float* in) {
  std::array<float, kLanes> v{};
  std::copy(in, in + kLanes, v.begin());
  for (int off = 16; off > 0; off >>= 1) {
    const auto old = v;
    for (int l = 0; l < kLanes; ++l) v[l] = old[l] + old[l ^ off];
  }
  return v[0];
}

// Dsv41HcTileKernel combine: wave sums, then sum = 0; sum += partial[w] for w = 0..7.
float TileCombine(const float* lanes256) {
  float sum = 0.0f;
  for (int w = 0; w < kWaves; ++w) sum += WaveSum32(lanes256 + w * kLanes);
  return sum;
}

// Dsv41BlockSum256: wave sums, then wave 0 sums lanes 0..7 (lanes 8..31 hold 0) with WaveSum.
float BlockSum256(const float* lanes256) {
  std::array<float, kLanes> second{};
  for (int w = 0; w < kWaves; ++w) second[w] = WaveSum32(lanes256 + w * kLanes);
  return WaveSum32(second.data());
}

struct Inputs {
  int rows = 0, dim = 0;
  std::vector<float> sub, res, post, comb, fn, scale, base, pre_mix, norm_w;
};

struct Outputs {
  std::vector<float> h_nxt, sub_in, part, inv, pre, post, comb;
};

hf::F4 Load4(const std::vector<float>& v, size_t float_off) {
  return {v[float_off], v[float_off + 1], v[float_off + 2], v[float_off + 3]};
}

// ---- Existing sequence (mirrors gpu_kernels.h and prefill_wmma.h line by line) ----

void ExistingPostRes(const Inputs& in, std::vector<float>& h) {
  const size_t D = static_cast<size_t>(in.dim);
  for (int row = 0; row < in.rows; ++row) {
    const float* cm = &in.comb[static_cast<size_t>(row) * 16];
    for (int k = 0; k < hf::kHc; ++k) {
      const float pk = in.post[static_cast<size_t>(row) * 4 + k];
      const float c0 = cm[0 * 4 + k], c1 = cm[1 * 4 + k], c2 = cm[2 * 4 + k], c3 = cm[3 * 4 + k];
      for (size_t d = 0; d < D; ++d) {
        const float sv = in.sub[row * D + d];
        const size_t rb = row * 4 * D + d;
        const float v0 = in.res[rb], v1 = in.res[rb + D], v2 = in.res[rb + 2 * D], v3 = in.res[rb + 3 * D];
        const float o = std::fmaf(c3, v3, std::fmaf(c2, v2, std::fmaf(c1, v1, std::fmaf(c0, v0, pk * sv))));
        h[(row * 4 + k) * D + d] = RoundBf16Ref(o);
      }
    }
  }
}

void ExistingHcTile(const std::vector<float>& h, const Inputs& in, float eps, Outputs& out) {
  const int n = in.dim;  // float4 values per row (four streams)
  std::vector<float> lanes(hf::kHcThreads);
  for (int row = 0; row < in.rows; ++row) {
    for (int c = 0; c <= hf::kMix; ++c) {
      for (int tid = 0; tid < hf::kHcThreads; ++tid) {
        float acc = 0.0f;
        for (int i = tid; i < n; i += hf::kHcThreads) {
          const hf::F4 v = Load4(h, (static_cast<size_t>(row) * n + i) * 4);
          if (c == hf::kMix) {
            acc = std::fmaf(v.x, v.x, std::fmaf(v.y, v.y, std::fmaf(v.z, v.z, std::fmaf(v.w, v.w, acc))));
          } else {
            const hf::F4 w = Load4(in.fn, (static_cast<size_t>(c) * n + i) * 4);
            acc = std::fmaf(v.x, w.x, std::fmaf(v.y, w.y, std::fmaf(v.z, w.z, std::fmaf(v.w, w.w, acc))));
          }
        }
        lanes[tid] = acc;
      }
      const float sum = TileCombine(lanes.data());
      if (c < hf::kMix) out.part[static_cast<size_t>(row) * hf::kMix + c] = sum;
      else out.inv[row] = RsqrtHost(sum / static_cast<float>(4 * in.dim) + eps);
    }
  }
}

// Shared by both sides: the fused launcher runs the unchanged Dsv41HcSinkhornFinalizeKernel (hc == 4, S == 1).
void Finalize(const Inputs& in, int iters, float hc_eps, Outputs& out) {
  for (int row = 0; row < in.rows; ++row) {
    std::array<float, 32> raw{};
    for (int l = 0; l < hf::kMix; ++l) {
      float sum = 0.0f;
      sum += out.part[static_cast<size_t>(row) * hf::kMix + l];
      raw[l] = sum * out.inv[row];
    }
    for (int l = 0; l < 4; ++l) {
      out.pre[row * 4 + l] = 1.0f / (1.0f + ExpHost(-(raw[l] * in.scale[0] + in.base[l]))) + hc_eps;
      out.post[row * 4 + l] = 2.0f / (1.0f + ExpHost(-(raw[4 + l] * in.scale[1] + in.base[4 + l])));
    }
    std::array<float, 16> v{}, t{};
    auto xor_sum = [&](int off) {
      t = v;
      for (int l = 0; l < 16; ++l) t[l] = v[l] + v[l ^ off];
    };
    for (int l = 0; l < 16; ++l) v[l] = raw[8 + l] * in.scale[2] + in.base[8 + l];
    std::array<float, 16> e{};
    for (int l = 0; l < 16; ++l) {
      float rmax = std::fmax(v[l], v[l ^ 1]);
      rmax = std::fmax(rmax, std::fmax(v[l ^ 2], v[l ^ 3]));
      e[l] = ExpHost(v[l] - rmax);
    }
    v = e;
    xor_sum(1);
    auto s1 = t;
    v = s1;
    xor_sum(2);
    for (int l = 0; l < 16; ++l) v[l] = e[l] / t[l] + hc_eps;
    auto col_norm = [&] {
      const auto keep = v;
      xor_sum(4);
      v = t;
      xor_sum(8);
      for (int l = 0; l < 16; ++l) v[l] = keep[l] * (1.0f / (t[l] + hc_eps));
    };
    col_norm();
    for (int it = 0; it < iters - 1; ++it) {
      const auto keep = v;
      xor_sum(1);
      v = t;
      xor_sum(2);
      for (int l = 0; l < 16; ++l) v[l] = keep[l] * (1.0f / (t[l] + hc_eps));
      col_norm();
    }
    for (int l = 0; l < 16; ++l) out.comb[row * 16 + l] = v[l];
  }
}

void ExistingPreMixRms(const std::vector<float>& h, const Inputs& in, float eps, Outputs& out) {
  const int D = in.dim;
  std::vector<float> dst(D), lanes(hf::kHcThreads);
  for (int row = 0; row < in.rows; ++row) {
    const float* pm = &in.pre_mix[static_cast<size_t>(row) * 4];
    const float* sr = &h[static_cast<size_t>(row) * 4 * D];
    for (int tid = 0; tid < hf::kHcThreads; ++tid) {
      float sq = 0.0f;
      for (int d = tid; d < D; d += hf::kHcThreads) {
        float acc = pm[0] * sr[d];
        acc = std::fmaf(pm[1], sr[D + d], acc);
        acc = std::fmaf(pm[2], sr[2 * D + d], acc);
        acc = std::fmaf(pm[3], sr[3 * D + d], acc);
        const float v = RoundBf16Ref(acc);
        dst[d] = v;
        sq = std::fmaf(v, v, sq);
      }
      lanes[tid] = sq;
    }
    const float rstd = RsqrtHost(BlockSum256(lanes.data()) / static_cast<float>(D) + eps);
    for (int d = 0; d < D; ++d) {
      out.sub_in[static_cast<size_t>(row) * D + d] = RoundBf16Ref(dst[d] * rstd * in.norm_w[d]);
    }
  }
}

Outputs MakeOutputs(const Inputs& in) {
  Outputs o;
  const size_t rows = static_cast<size_t>(in.rows), D = static_cast<size_t>(in.dim);
  o.h_nxt.assign(rows * 4 * D, 0.0f);
  o.sub_in.assign(rows * D, 0.0f);
  o.part.assign(rows * hf::kMix, 0.0f);
  o.inv.assign(rows, 0.0f);
  o.pre.assign(rows * 4, 0.0f);
  o.post.assign(rows * 4, 0.0f);
  o.comb.assign(rows * 16, 0.0f);
  return o;
}

struct Params {
  float norm_eps = 1e-6f, hc_eps = 1e-6f;
  int iters = 20;
};

Outputs RunExisting(const Inputs& in, const Params& p) {
  Outputs o = MakeOutputs(in);
  ExistingPostRes(in, o.h_nxt);
  ExistingHcTile(o.h_nxt, in, p.norm_eps, o);
  Finalize(in, p.iters, p.hc_eps, o);
  ExistingPreMixRms(o.h_nxt, in, p.norm_eps, o);
  return o;
}

// ---- Fused order (mirrors Dsv41HcPostResMixTileKernel thread by thread) ----

struct FusedBlock {
  int M = 0, first = 0, x = 0;
  std::vector<uint32_t> hp;   // [tid][r][k][m][2] packed BF16 pairs held in registers
  std::vector<float> s_mix;   // LDS premix row
  size_t Slot(int tid, int r, int k, int m) const {
    return ((((static_cast<size_t>(tid) * hf::kRows + r) * hf::kHc + k) * M + m) * 2);
  }
  hf::F4 Get(int tid, int r, int k, int m) const {
    const size_t s = Slot(tid, r, k, m);
    return {hf::UnpackLo(hp[s]), hf::UnpackHi(hp[s]), hf::UnpackLo(hp[s + 1]), hf::UnpackHi(hp[s + 1])};
  }
};

void FusedPhasePostRes(const Inputs& in, FusedBlock& b) {
  const size_t D = static_cast<size_t>(in.dim);
  for (int tid = 0; tid < hf::kHcThreads; ++tid) {
    for (int r = 0; r < hf::kRows; ++r) {
      const size_t row = static_cast<size_t>(std::min(b.first + r, in.rows - 1));
      const float* cm = &in.comb[row * 16];
      for (int m = 0; m < b.M; ++m) {
        const size_t q = static_cast<size_t>(tid + hf::kHcThreads * m);
        const hf::F4 sv = Load4(in.sub, row * D + 4 * q);
        hf::F4 v[4];
        for (int j = 0; j < 4; ++j) v[j] = Load4(in.res, row * 4 * D + j * D + 4 * q);
        for (int k = 0; k < hf::kHc; ++k) {
          const float pk = in.post[row * 4 + k];
          const float c0 = cm[k], c1 = cm[4 + k], c2 = cm[8 + k], c3 = cm[12 + k];
          const float ox = hf::PostResElem(pk, c0, c1, c2, c3, sv.x, v[0].x, v[1].x, v[2].x, v[3].x);
          const float oy = hf::PostResElem(pk, c0, c1, c2, c3, sv.y, v[0].y, v[1].y, v[2].y, v[3].y);
          const float oz = hf::PostResElem(pk, c0, c1, c2, c3, sv.z, v[0].z, v[1].z, v[2].z, v[3].z);
          const float ow = hf::PostResElem(pk, c0, c1, c2, c3, sv.w, v[0].w, v[1].w, v[2].w, v[3].w);
          const size_t s = b.Slot(tid, r, k, m);
          b.hp[s] = hf::PackBf16Pair(ox, oy);
          b.hp[s + 1] = hf::PackBf16Pair(oz, ow);
        }
      }
    }
  }
}

void FusedPhaseOwnRow(const Inputs& in, FusedBlock& b, Outputs& out) {
  const size_t D = static_cast<size_t>(in.dim);
  const int r = b.x;
  const size_t row = static_cast<size_t>(std::min(b.first + r, in.rows - 1));
  const bool live = b.first + r < in.rows;
  const float* pm = &in.pre_mix[row * 4];
  for (int tid = 0; tid < hf::kHcThreads; ++tid) {
    for (int m = 0; m < b.M; ++m) {
      const size_t q = static_cast<size_t>(tid + hf::kHcThreads * m);
      hf::F4 o[4];
      for (int k = 0; k < hf::kHc; ++k) {
        o[k] = b.Get(tid, r, k, m);
        if (live) std::memcpy(&out.h_nxt[row * 4 * D + k * D + 4 * q], &o[k], sizeof(hf::F4));
      }
      b.s_mix[4 * q + 0] = hf::PreMixElem(pm[0], pm[1], pm[2], pm[3], o[0].x, o[1].x, o[2].x, o[3].x);
      b.s_mix[4 * q + 1] = hf::PreMixElem(pm[0], pm[1], pm[2], pm[3], o[0].y, o[1].y, o[2].y, o[3].y);
      b.s_mix[4 * q + 2] = hf::PreMixElem(pm[0], pm[1], pm[2], pm[3], o[0].z, o[1].z, o[2].z, o[3].z);
      b.s_mix[4 * q + 3] = hf::PreMixElem(pm[0], pm[1], pm[2], pm[3], o[0].w, o[1].w, o[2].w, o[3].w);
    }
  }
}

// chunk_major_mutant visits the slots in (m, k) order: a negative control that must break parity.
void FusedPhaseDot(const Inputs& in, const FusedBlock& b, float eps, bool chunk_major_mutant, Outputs& out) {
  constexpr int R = hf::kRows, C = hf::kCols;
  const int n = in.dim;
  const int col = b.x * C;
  std::vector<float> lanes(static_cast<size_t>(R) * (C + 1) * hf::kHcThreads);
  auto lane = [&](int r, int c, int tid) -> float& { return lanes[(static_cast<size_t>(r) * (C + 1) + c) * 256 + tid]; };
  for (int tid = 0; tid < hf::kHcThreads; ++tid) {
    float acc[R][C] = {}, sq[R] = {};
    for (int j = 0; j < 4 * b.M; ++j) {
      const int k = chunk_major_mutant ? j % 4 : hf::SlotStream(j, b.M);
      const int m = chunk_major_mutant ? j / 4 : hf::SlotChunk(j, b.M);
      const int i = chunk_major_mutant ? k * (n / 4) + hf::kHcThreads * m + tid : hf::Float4Index(tid, j, b.M);
      hf::F4 a[R];
      for (int r = 0; r < R; ++r) {
        a[r] = b.Get(tid, r, k, m);
        sq[r] = hf::Dot4(a[r], a[r], sq[r]);
      }
      for (int c = 0; c < C; ++c) {
        const hf::F4 w = Load4(in.fn, (static_cast<size_t>(col + c) * n + i) * 4);
        for (int r = 0; r < R; ++r) acc[r][c] = hf::Dot4(a[r], w, acc[r][c]);
      }
    }
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) lane(r, c, tid) = acc[r][c];
      lane(r, C, tid) = sq[r];
    }
  }
  for (int r = 0; r < R; ++r) {
    const int row = b.first + r;
    if (row >= in.rows) continue;
    for (int c = 0; c <= C; ++c) {
      const float sum = TileCombine(&lane(r, c, 0));
      if (c < C) out.part[static_cast<size_t>(row) * hf::kMix + col + c] = sum;
      else if (!col) out.inv[row] = RsqrtHost(sum / static_cast<float>(4 * in.dim) + eps);
    }
  }
}

void FusedPhaseRmsNorm(const Inputs& in, const FusedBlock& b, float eps, Outputs& out) {
  const int D = in.dim;
  std::vector<float> lanes(hf::kHcThreads);
  for (int tid = 0; tid < hf::kHcThreads; ++tid) {
    float sq = 0.0f;
    for (int u = 0; u < 4 * b.M; ++u) {
      const float v = b.s_mix[tid + hf::kHcThreads * u];
      sq = std::fmaf(v, v, sq);
    }
    lanes[tid] = sq;
  }
  const float rstd = RsqrtHost(BlockSum256(lanes.data()) / static_cast<float>(D) + eps);
  const int row = b.first + b.x;
  if (row >= in.rows) return;
  for (int d = 0; d < D; ++d) {
    out.sub_in[static_cast<size_t>(row) * D + d] = hf::RoundBf16(b.s_mix[d] * rstd * in.norm_w[d]);
  }
}

Outputs RunFused(const Inputs& in, const Params& p, bool chunk_major_mutant = false) {
  Outputs o = MakeOutputs(in);
  FusedBlock b;
  b.M = in.dim / hf::kDimQuantum;
  b.hp.assign(static_cast<size_t>(hf::kHcThreads) * hf::kRows * hf::kHc * b.M * 2, 0u);
  b.s_mix.assign(static_cast<size_t>(in.dim), 0.0f);
  for (int g = 0; g < (in.rows + hf::kRows - 1) / hf::kRows; ++g) {
    for (int x = 0; x < hf::kColBlocks; ++x) {
      b.first = g * hf::kRows;
      b.x = x;
      FusedPhasePostRes(in, b);
      FusedPhaseOwnRow(in, b, o);
      FusedPhaseDot(in, b, p.norm_eps, chunk_major_mutant, o);
      FusedPhaseRmsNorm(in, b, p.norm_eps, o);
    }
  }
  Finalize(in, p.iters, p.hc_eps, o);
  return o;
}

// ---- Inputs ----

enum class Mode { kNormal, kEdge };

float EdgeValue(std::mt19937& rng, float scale) {
  std::uniform_int_distribution<int> pick(0, 9);
  std::normal_distribution<float> nd(0.0f, scale);
  switch (pick(rng)) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return (rng() & 1u) ? 1e-40f : -3e-39f;            // subnormal
    case 3: return (rng() & 1u) ? 1e15f : -7.5e14f;            // large, NaN-free after 20480 squares
    case 4: return 1.0f + std::ldexp(1.0f, -8);                // BF16 round-half tie
    case 5: return (rng() & 1u) ? 1e-30f : -2e-31f;            // tiny normal
    default: return nd(rng);
  }
}

Inputs MakeInputs(int rows, int dim, uint32_t seed, Mode mode) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  Inputs in;
  in.rows = rows;
  in.dim = dim;
  const size_t R = static_cast<size_t>(rows), D = static_cast<size_t>(dim);
  auto act = [&](float scale) { return mode == Mode::kEdge ? EdgeValue(rng, scale) : scale * nd(rng); };
  in.sub.resize(R * D);
  for (auto& v : in.sub) v = act(2.0f);
  in.res.resize(R * 4 * D);
  for (auto& v : in.res) v = act(1.0f);
  in.post.resize(R * 4);
  for (auto& v : in.post) v = 2.0f * u01(rng);
  in.comb.resize(R * 16);
  for (auto& v : in.comb) v = u01(rng);
  in.fn.resize(static_cast<size_t>(hf::kMix) * 4 * D);
  for (auto& v : in.fn) v = 0.02f * nd(rng);
  in.scale = {0.5f + u01(rng), 0.5f + u01(rng), 0.5f + u01(rng)};
  in.base.resize(hf::kMix);
  for (auto& v : in.base) v = 0.1f * nd(rng);
  in.pre_mix.resize(R * 4);
  for (auto& v : in.pre_mix) v = u01(rng) + 1e-6f;
  in.norm_w.resize(D);
  for (auto& v : in.norm_w) v = 1.0f + 0.1f * nd(rng);
  if (mode == Mode::kEdge && rows > 2) {
    std::fill(in.sub.begin(), in.sub.begin() + static_cast<long>(D), 0.0f);  // row 0: all-zero sublayer
    std::fill(in.res.begin(), in.res.begin() + static_cast<long>(4 * D), 0.0f);
  }
  return in;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

size_t FirstDiff(const std::vector<float>& a, const std::vector<float>& b) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (Bits(a[i]) != Bits(b[i])) return i;
  }
  return a.size();
}

bool CompareAll(const Outputs& e, const Outputs& f, const char* label) {
  const struct {
    const char* name;
    const std::vector<float>* a;
    const std::vector<float>* b;
  } fields[] = {{"h_nxt", &e.h_nxt, &f.h_nxt}, {"sub_in", &e.sub_in, &f.sub_in}, {"part", &e.part, &f.part},
                {"inv", &e.inv, &f.inv},       {"pre", &e.pre, &f.pre},          {"post", &e.post, &f.post},
                {"comb", &e.comb, &f.comb}};
  bool ok = true;
  for (const auto& fld : fields) {
    if (SameBits(*fld.a, *fld.b)) continue;
    const size_t i = FirstDiff(*fld.a, *fld.b);
    std::fprintf(stderr, "  %s: %s differs at %zu (%.9g vs %.9g)\n", label, fld.name, i,
                 i < fld.a->size() ? (*fld.a)[i] : 0.0, i < fld.b->size() ? (*fld.b)[i] : 0.0);
    ok = false;
  }
  return ok;
}

// ---- Tests ----

void TestRoundAndPack() {
  std::mt19937 rng(0x5eed01u);
  std::vector<uint32_t> edge = {0u,          0x80000000u, 0x00000001u, 0x807FFFFFu, 0x7F7FFFFFu, 0x7F800000u,
                                0xFF800000u, 0x7FC00001u, 0x7F800001u, 0x3F808000u, 0x3F818000u, 0x477FFFFFu};
  for (int i = 0; i < 200000; ++i) edge.push_back(rng());
  int round_bad = 0, pack_bad = 0;
  for (size_t i = 0; i + 1 < edge.size(); ++i) {
    const float a = FromBits(edge[i]), b = FromBits(edge[i + 1]);
    if (Bits(hf::RoundBf16(a)) != Bits(RoundBf16Ref(a))) ++round_bad;
    const float ra = RoundBf16Ref(a), rb = RoundBf16Ref(b);
    const uint32_t p = hf::PackBf16Pair(ra, rb);
    if (Bits(hf::UnpackLo(p)) != Bits(ra) || Bits(hf::UnpackHi(p)) != Bits(rb)) ++pack_bad;
  }
  CHECK(round_bad == 0);
  CHECK(pack_bad == 0);
}

void TestSlotMapping() {
  for (int M : {1, 2, 5}) {
    const int Q = hf::kHcThreads * M;
    for (int tid = 0; tid < hf::kHcThreads; tid += 17) {
      for (int j = 0; j < 4 * M; ++j) {
        // The fused slot order must equal Dsv41HcTileKernel's i = tid + 256 * j walk.
        CHECK(hf::Float4Index(tid, j, M) == tid + hf::kHcThreads * j);
        CHECK(hf::Float4Index(tid, j, M) == hf::SlotStream(j, M) * Q + hf::kHcThreads * hf::SlotChunk(j, M) + tid);
      }
    }
  }
}

void TestElementHelpers() {
  std::mt19937 rng(0x5eed02u);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  int bad = 0;
  for (int i = 0; i < 100000; ++i) {
    float a[10];
    for (float& v : a) v = nd(rng);
    const float post = RoundBf16Ref(
        std::fmaf(a[4], a[9], std::fmaf(a[3], a[8], std::fmaf(a[2], a[7], std::fmaf(a[1], a[6], a[0] * a[5])))));
    if (Bits(hf::PostResElem(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9])) != Bits(post)) ++bad;
    const float mix =
        RoundBf16Ref(std::fmaf(a[3], a[7], std::fmaf(a[2], a[6], std::fmaf(a[1], a[5], a[0] * a[4]))));
    if (Bits(hf::PreMixElem(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])) != Bits(mix)) ++bad;
    const float dot = std::fmaf(a[0], a[4], std::fmaf(a[1], a[5], std::fmaf(a[2], a[6], std::fmaf(a[3], a[7], a[8]))));
    if (Bits(hf::Dot4({a[0], a[1], a[2], a[3]}, {a[4], a[5], a[6], a[7]}, a[8])) != Bits(dot)) ++bad;
  }
  CHECK(bad == 0);
}

void RunParityCase(int rows, int dim, uint32_t seed, Mode mode, bool check_mutant = false) {
  const Inputs in = MakeInputs(rows, dim, seed, mode);
  const Params p;
  const Outputs e = RunExisting(in, p);
  const Outputs f = RunFused(in, p);
  char label[96];
  std::snprintf(label, sizeof(label), "rows=%d dim=%d seed=%u mode=%s", rows, dim, seed,
                mode == Mode::kEdge ? "edge" : "normal");
  const bool ok = CompareAll(e, f, label);
  CHECK(ok);
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", label);
  if (check_mutant) {
    const Outputs m = RunFused(in, p, /*chunk_major_mutant=*/true);
    // Sensitivity: a wrong slot order must change the projection sums.
    CHECK(!SameBits(e.part, m.part));
  }
}

}  // namespace

int main() {
  TestRoundAndPack();
  TestSlotMapping();
  TestElementHelpers();
  // Realistic DeepSeek-V4.1 Flash geometry (hc = 4, dim = 5120) at the GPU-case row counts.
  RunParityCase(64, 5120, 1u, Mode::kNormal, /*check_mutant=*/true);
  RunParityCase(67, 5120, 2u, Mode::kEdge);
  RunParityCase(129, 5120, 3u, Mode::kNormal);
  RunParityCase(300, 5120, 4u, Mode::kEdge);
  // Fixed-seed property cases: random row counts in 64..300 (many not multiples of 4), both modes, smaller dims.
  std::mt19937 rng(0xC0FFEEu);
  std::uniform_int_distribution<int> rows_dist(64, 300);
  for (int c = 0; c < 8; ++c) {
    const int dim = (c & 1) ? 2048 : 1024;
    RunParityCase(rows_dist(rng), dim, 100u + static_cast<uint32_t>(c), (c & 2) ? Mode::kEdge : Mode::kNormal);
  }
  RunParityCase(65, 1024, 200u, Mode::kEdge);
  RunParityCase(66, 2048, 201u, Mode::kNormal);
  RunParityCase(255, 1024, 202u, Mode::kEdge);
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("all hc_fused host checks passed\n");
  return 0;
}
