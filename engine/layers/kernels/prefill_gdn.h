// Chunk-64 WY/UT Gated DeltaNet. Decode and speculative replay are untouched.
#pragma once
#include <algorithm>
#include <vector>
#include "../ops.h"
#include "../numerics.h"
#include "../../gfx1151/prefill_wmma.h"

namespace crucible::prefill {
constexpr int kGdnChunk = 64;

struct GdnPrefill {
  GdnArgs input;             // replay=0, commit=R only; pend unused
  const float* ab_logits;    // [R][96], a then b, produced by batched dense GEMM
  float *q, *k, *v, *w, *ut, *u, *y, *wk;  // [48][chunks][64][128]
  float *g, *beta;           // [48][chunks][64], cumulative log decay after prefix
  float *lower, *qk;         // [48][chunks][64][64]
  int chunks;
  // the lazy scans (GdnScanSgprKernel, GdnScanLanesVKernel) reset their
  // scale only at positions that are multiples of `anchor`, and a launch that ends off that grid stores S and the
  // scale (via carry[48] and GdnPrefillHistoryKernel) instead of scale * S. 0: the launch start resets and the end
  // stores scale * S (the state's scale floats are not read). anchor > 0 needs carry.
  float* carry = nullptr;
  int anchor = 0;
  // the row stride of q and k per key head in the vscan scans (GdnScanLanesVKernel,
  // GdnScanSgprKernel, GdnScanGateKernel), for a piece of a GdnPrepEpi part: the host offsets q and k to the piece's
  // first row and passes the part's rows. 0: chunks * 64. The other arrays keep chunks * 64 rows.
  int qk_rows = 0;
  // When true, q and k store packed __half elements inside the existing q/k buffers
  // (part stride kGdnPrepPartFloats halfs, row stride 128 halfs).
  bool qk_fp16 = false;
};

// The q/k prep of GdnLanesPrepQkKernel as the epilogue of the GDN input GEMM
// (PrefillGemmOutKernel EPI). A GEMM block owns 128 columns (one q or k
// head) and rows [m0, m1) of the launch; after it stored the raw rows, each of
// its 4 waves preps rows m0+3+w, m0+7+w, ... from those raw rows (L2). The
// first 3 rows of a block need raw rows of another block: the halo launch of
// GdnLanesPrepQkKernel (step = the row tile) does them. Lane t keeps columns
// 4t..4t+3, so the BlockSum tree of the prep kernel (pairs of columns, then
// lanes, then the 4 wave sums in order) is one wave's shuffle tree here, and
// every value is the same bit for bit. q and k are launch-wide, in parts of
// 2,048 rows: [part][16][rows of the part][128].
constexpr size_t kGdnPrepPartFloats = (size_t)16 * 2048 * 128;
struct GdnPrepEpi {
  const float* qkv;  // the q/k/v job's dst; other jobs of the group are skipped
  float *q, *k;
  const float* conv;
  int R;             // launch rows
  bool qk_fp16 = false;
  bool skip_qk_store = false;
  int cut = 0;
  __device__ __forceinline__ bool StreamQk(const float* dst, int c0) const {
    return dst == qkv && c0 < 4096;
  }
  __device__ __forceinline__ void StoreQkNormRow(int row, int c0, int lane, const float x[4]) const {
    const int kh = (c0 & 2047) >> 7;
    const bool is_k = c0 >= 2048;
    float t;
    {
      // No FMA here: in the prep kernel a lane exchange separates each square from its first add.
      // (__fmul_rn and __fadd_rn do not stop the contraction in HIP.)
#pragma clang fp contract(off)
      // WaveSum over the 32 columns of a prep wave: column pairs, then lanes 1, 2, 4 apart.
      float v = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]);
#pragma unroll
      for (int m = 1; m < 8; m <<= 1) v += __shfl_xor(v, m);
      // BlockSum: the wave sums in order (the zeros of the other half do not change the value).
      t = __shfl(v, 0);
      t += __shfl(v, 8); t += __shfl(v, 16); t += __shfl(v, 24);
    }
    const int part = row >> 11, r = row & 2047, rows = min(2048, (R - (part << 11) + 63) & ~63);
    const float inv = rsqrtf(t + kEps);
    float op[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = is_k ? x[i] * inv : x[i] * inv * kHadNorm;
    const size_t idx = (size_t)part * kGdnPrepPartFloats + ((size_t)kh * rows + r) * 128 + lane * 4;
    if (qk_fp16) {
      const __half2 h01 = __floats2half2_rn(op[0], op[1]);
      const __half2 h23 = __floats2half2_rn(op[2], op[3]);
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h01);
      u.y = *reinterpret_cast<const uint32_t*>(&h23);
      *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(is_k ? k : q) + idx) = u;
      return;
    }
    const float4 o = make_float4(op[0], op[1], op[2], op[3]);
    *reinterpret_cast<float4*>((is_k ? k : q) + idx) = o;
  }
  __device__ void Run(const float* dst, int ldd, int m0, int m1, int c0) const {
    if (dst != qkv || c0 >= 4096) return;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, waves = blockDim.x >> 5;
    const int c = c0 + lane * 4;
    float cw[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int tap = 0; tap < 4; ++tap) cw[i][tap] = conv[(c + i) * 4 + tap];
    for (int row = m0 + 3 + wave; row < m1; row += waves) {
      float4 raw[4];
#pragma unroll
      for (int tap = 0; tap < 4; ++tap)
        raw[tap] = *reinterpret_cast<const float4*>(dst + (size_t)(row - 3 + tap) * ldd + c);
      float x[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[i] = 0.f;  // contracted to an FMA chain, as in the prep kernel
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) x[i] += cw[i][tap] * reinterpret_cast<const float*>(&raw[tap])[i];
        x[i] = Silu(x[i]);
      }
      StoreQkNormRow(row, c0, lane, x);
    }
  }
};

// CRUCIBLE_PF_GDN_EAGER selects the eager-decay scan for A/B tests (other arithmetic).
inline bool GdnEager() { static const bool eager = NumericsOn("CRUCIBLE_PF_GDN_EAGER"); return eager; }

#ifdef MODULAR_BUILD
}  // namespace crucible::prefill
namespace crucible {
struct Exl3GemmJob;
struct Exl3GemmItem;
struct HalfGemmJob;
}  // namespace crucible
namespace crucible::prefill {
void LaunchPrefillGemmOutWithEpi(int rm, const ::crucible::LinJob* lin, const ::crucible::Exl3GemmJob* jobs,
                                 const ::crucible::Exl3GemmItem* items, int count, bool k6, bool front,
                                 const GdnPrepEpi& epi);
void LaunchPrefillGemmOutWideWithEpi(int kw, int rm, bool front, int rows, const ::crucible::LinJob* lin,
                                     const ::crucible::Exl3GemmJob* jobs, const ::crucible::Exl3GemmItem* items,
                                     int count, const GdnPrepEpi& epi);
void LaunchHalfGemmOutWithEpi(const ::crucible::LinJob* lin, const ::crucible::HalfGemmJob* jobs,
                              const ::crucible::Exl3GemmItem* items, int count, const GdnPrepEpi& epi);
#endif

#if defined(MODULAR_BUILD) && !defined(MODULAR_GDN_TU)
void LaunchGdnMaterialize(const std::vector<float*>& states, hipStream_t stream = nullptr);
bool GdnScanGateFits();
bool GdnWyWmmaFits();
void LaunchGdnPrepQkHalo(GdnPrefill a, hipStream_t stream, int halo);
void LaunchGdnScanGate(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream = nullptr, int halo = 0);
void LaunchGdnWyWmma(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream = nullptr, int halo = 0);
void LaunchGdnLanes(GdnPrefill a, hipStream_t stream = nullptr, bool sgpr = true, int halo = 0);
void LaunchGdnMicro(GdnPrefill a, float* chunk_y, bool save_raw = false, hipStream_t stream = nullptr);
void LaunchGdnLanesGateMod(GdnPrefill a, bool silu_gate, bool head_runs, hipStream_t stream = nullptr);
void LaunchGdnPrefillGateMod(GdnPrefill a, bool silu_gate, hipStream_t stream = nullptr);
void LaunchGdnScanSiluGateMod(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream = nullptr);
#else
// The lazy scale of head h at the launch start. 0 (a zeroed state) means 1.
__device__ __forceinline__ float GdnLoadScale(const GdnPrefill& a, int h) {
  if (a.anchor == 0) return 1.f;
  const float c = a.input.state[(size_t)kGdnStateFloats + h];
  return c == 0.f ? 1.f : c;
}
// The first launch row whose position is a multiple of the anchor (with anchor 0: row 0 only).
__device__ __forceinline__ int GdnFirstAnchor(const GdnPrefill& a) {
  return a.anchor == 0 ? 0 : (a.anchor - a.input.pos0 % a.anchor) % a.anchor;
}
__device__ __forceinline__ bool GdnEndsOnAnchor(const GdnPrefill& a) {
  return a.anchor == 0 || (a.input.pos0 + a.input.R) % a.anchor == 0;
}

// S_true = c * S for every head whose stored scale c is not 1, then c = 1: the multiply that the scan does at a
// launch end on the anchor grid, so the bits are those of a cold prefill's state. Decode, speculative replay and the
// eager and micro prefill paths read S_true only. One block per (head, layer).
constexpr int kGdnMaterializeLayers = 64;
struct GdnStates { float* layer[kGdnMaterializeLayers]; };
__global__ void __launch_bounds__(1024) GdnMaterializeKernel(GdnStates s) {
  float* const state = s.layer[blockIdx.y];
  float* const slot = state + kGdnStateFloats + blockIdx.x;
  const float c = *slot;
  if (c == 0.f || c == 1.f) return;  // uniform
  float* const x = state + (size_t)blockIdx.x * kGdnDim * kGdnDim;
  for (int i = threadIdx.x; i < kGdnDim * kGdnDim; i += blockDim.x) x[i] *= c;
  __syncthreads();  // every thread read c
  if (threadIdx.x == 0) *slot = 1.f;
}
#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnMaterialize(const std::vector<float*>& states, hipStream_t stream = nullptr) {
  for (size_t i = 0; i < states.size(); i += kGdnMaterializeLayers) {
    GdnStates s{};
    const size_t n = std::min(states.size() - i, (size_t)kGdnMaterializeLayers);
    for (size_t j = 0; j < n; ++j) s.layer[j] = states[i + j];
    GdnMaterializeKernel<<<dim3(kGdnHeads, (unsigned)n), 1024, 0, stream>>>(s);
  }
}

__device__ __forceinline__ size_t GdnBase(GdnPrefill a, int h, int c) {
  return ((size_t)h * a.chunks + c) * kGdnChunk;
}

__global__ void __launch_bounds__(256) GdnPrefillPrepKernel(GdnPrefill a) {
  __shared__ float red[8];
  const int h = blockIdx.x, r = blockIdx.y, j = threadIdx.x & 127, half = threadIdx.x >> 7;
  const size_t t = GdnBase(a, h, r / 64) + r % 64;
  if (r >= a.input.R) {
    if (half) a.k[t * 128 + j] = 0.f;
    else { a.q[t * 128 + j] = a.v[t * 128 + j] = 0.f; }
    if (threadIdx.x == 0) a.g[t] = a.beta[t] = 0.f;
    return;
  }
  const int kh = h / kGdnVPerK, cq = kh * 128 + j, ck = 2048 + kh * 128 + j, cv = 4096 + h * 128 + j;
  auto conv = [&](int ch) {
    float x = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const int rr = r - 3 + tap, p = a.input.pos0 + rr;
      const float raw = rr >= 0 ? a.input.qkv[(size_t)rr * kGdnQkvWidth + ch]
          : p >= 0 ? a.input.hist[(size_t)(p & 15) * kGdnQkvWidth + ch] : 0.f;
      x += a.input.conv[ch * 4 + tap] * raw;
    }
    return Silu(x);
  };
  const float qk = conv(half ? ck : cq);
  const float sq = BlockSum<256>(half ? 0.f : qk * qk, red);
  const float sk = BlockSum<256>(half ? qk * qk : 0.f, red);
  if (half) a.k[t * 128 + j] = qk * rsqrtf(sk + kEps);
  else {
    a.q[t * 128 + j] = qk * rsqrtf(sq + kEps) * kHadNorm;
    a.v[t * 128 + j] = conv(cv);
  }
  if (threadIdx.x == 0) {
    const float x = a.ab_logits[(size_t)r * (2 * kGdnHeads) + h] + a.input.dt_bias[h];
    const float softplus = x > 20.f ? x : log1pf(expf(x));
    a.g[t] = -__expf(a.input.A_log[h]) * softplus;
    a.beta[t] = Sigmoid(a.ab_logits[(size_t)r * (2 * kGdnHeads) + kGdnHeads + h]);
  }
}

__global__ void GdnPrefillPrefixKernel(GdnPrefill a) {
  __shared__ float decay[64];
  const int h = blockIdx.x, c = blockIdx.y;
  const size_t base = GdnBase(a, h, c);
  if (threadIdx.x == 0) {
    float sum = 0.f;
    for (int t = 0; t < 64; ++t) {
      if (c * 64 + t < a.input.R) sum += a.g[base + t];
      a.g[base + t] = sum;
    }
  }
  __syncthreads();
  if (threadIdx.x<64) decay[threadIdx.x]=expf(a.g[base+threadIdx.x]);
  __syncthreads();
  for (int i = threadIdx.x; i < 64 * 128; i += blockDim.x) {
    const int row = i / 128;
    const float beta = a.beta[base + row];
    a.wk[base * 128 + i] = beta * decay[row] * a.k[base * 128 + i];
    a.v[base * 128 + i] *= beta;
  }
}

// The log-decay difference is nonpositive only for the causal lower triangle.
// Never form exp(-g), which overflows on strongly forgetful heads.
__global__ void __launch_bounds__(128) GdnPrefillGramKernel(GdnPrefill a) {
  const int m0 = blockIdx.x * 16, n0 = (threadIdx.x >> 5) * 16;
  const int c = blockIdx.y, h = blockIdx.z, lane = threadIdx.x & 31;
  const size_t b = GdnBase(a, h, c);
  const float* keys = a.k + b * 128;
  const float* queries = a.q + b * 128;
  const F8 kk = Product(128, [&](int m, int k) { return keys[(m0 + m) * 128 + k]; },
      [&](int k, int n) { return keys[(n0 + n) * 128 + k]; });
  const F8 qk = Product(128, [&](int m, int k) { return queries[(m0 + m) * 128 + k]; },
      [&](int k, int n) { return keys[(n0 + n) * 128 + k]; });
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int t = m0 + FragmentRow(z), s = n0 + (lane & 15);
    const float decay = s <= t ? expf(a.g[b + t] - a.g[b + s]) : 0.f;
    const size_t dst = b * 64 + t * 64 + s;
    a.lower[dst] = s < t ? a.beta[b + t] * kk[z] * decay : 0.f;
    a.qk[dst] = s <= t ? qk[z] * decay : 0.f;
  }
}

// Build T=(I+L)^-1 with only 64 triangular right hand sides, rather than
// serially solving all 256 key/value features. The large WY/UT application
// is then a parallel WMMA product.
__global__ void __launch_bounds__(64) GdnPrefillInverseKernel(GdnPrefill a) {
  __shared__ float lower[64 * 64], inverse[64 * 64];
  const int h = blockIdx.x, c = blockIdx.y, j = threadIdx.x;
  const size_t b = GdnBase(a, h, c);
  for (int i = j; i < 64 * 64; i += 64) lower[i] = a.lower[b * 64 + i];
  __syncthreads();
  for (int r = 0; r < 64; ++r) {
    float value = r == j ? 1.f : 0.f;
    if (j < r) for (int s = j; s < r; ++s) value -= lower[r * 64 + s] * inverse[s * 64 + j];
    // Each thread reads only its own inverse column. No row barrier is needed.
    inverse[r * 64 + j] = value;
  }
  for (int i = j; i < 64 * 64; i += 64) a.lower[b * 64 + i] = inverse[i];
}

__global__ void __launch_bounds__(128) GdnPrefillWyKernel(GdnPrefill a) {
  const int hc = blockIdx.z / 2, kind = blockIdx.z & 1;
  const int h = hc / a.chunks, c = hc % a.chunks;
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
  const int lane = threadIdx.x & 31;
  const size_t b = GdnBase(a, h, c);
  const float* src = kind == 0 ? a.wk : a.v;
  const F8 out = Product(64,
    [&](int m, int k) { return a.lower[b * 64 + (m0 + m) * 64 + k]; },
    [&](int k, int n) { return src[(b + k) * 128 + n0 + n]; });
  float* dst = kind == 0 ? a.w : a.ut;
#pragma unroll
  for (int z = 0; z < 8; ++z)
    dst[(b + m0 + FragmentRow(z)) * 128 + n0 + (lane & 15)] = out[z];
}

__global__ void __launch_bounds__(128) GdnPrefillEndKeysKernel(GdnPrefill a) {
  __shared__ float end_decay[64];
  const int h = blockIdx.x, c = blockIdx.y, j = threadIdx.x;
  const size_t b = GdnBase(a, h, c);
  const int end = min(64, a.input.R - c * 64) - 1;
  if (j<64) {
    end_decay[j]=j<=end ? expf(a.g[b+end]-a.g[b+j]) : 0.f;
    // Gram and WY no longer need beta. Reuse it for the carry decay.
    a.beta[b+j]=expf(a.g[b+j]);
  }
  __syncthreads();
  for (int t = 0; t < 64; ++t)
    a.v[(b + t) * 128 + j] = a.k[(b + t) * 128 + j] * end_decay[t];
}

__global__ void __launch_bounds__(128) GdnPrefillCarryKernel(GdnPrefill a, int c) {
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
  const int h = blockIdx.z, lane = threadIdx.x & 31;
  const size_t b = GdnBase(a, h, c);
  const float* state = a.input.state + (size_t)h * 128 * 128;
  auto ls = [&](int k, int n) { return state[k * 128 + n0 + n]; };
  const F8 ws = Product(128, [&](int m, int k) { return a.w[(b + m0 + m) * 128 + k]; }, ls);
  const F8 qs = Product(128, [&](int m, int k) { return a.q[(b + m0 + m) * 128 + k]; }, ls);
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int m = m0 + FragmentRow(z), n = n0 + (lane & 15);
    const size_t idx = (b + m) * 128 + n;
    a.u[idx] = a.ut[idx] - ws[z];
    a.y[idx] = a.beta[b + m] * qs[z];
  }
}

__global__ void __launch_bounds__(128) GdnPrefillOutputKernel(GdnPrefill a, int c) {
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
  const int h = blockIdx.z, lane = threadIdx.x & 31;
  const size_t b = GdnBase(a, h, c);
  const F8 local = Product(64,
      [&](int m, int k) { return a.qk[b * 64 + (m0 + m) * 64 + k]; },
      [&](int k, int n) { return a.u[(b + k) * 128 + n0 + n]; });
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const size_t idx = (b + m0 + FragmentRow(z)) * 128 + n0 + (lane & 15);
    a.y[idx] += local[z];
  }
}

__global__ void __launch_bounds__(128) GdnPrefillStateKernel(GdnPrefill a, int c) {
  const int m0 = blockIdx.y * 16, n0 = blockIdx.x * 64 + (threadIdx.x >> 5) * 16;
  const int h = blockIdx.z, lane = threadIdx.x & 31;
  const size_t b = GdnBase(a, h, c);
  const int end = min(64, a.input.R - c * 64) - 1;
  const float final_decay = a.beta[b + end];
  const F8 update = Product(64,
      [&](int m, int k) { return a.v[(b + k) * 128 + m0 + m]; },
      [&](int k, int n) { return a.u[(b + k) * 128 + n0 + n]; });
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const size_t idx = (size_t)h * 128 * 128 + (m0 + FragmentRow(z)) * 128 + n0 + (lane & 15);
    a.input.state[idx] = final_decay * a.input.state[idx] + update[z];
  }
}

// Helper macro keeps the exact body inside each __global__ (no wrapper call) so GdnPrefillGateKernel
// keeps identical ISA; EARLY_RET=false avoids divergent __syncthreads() in GdnPrefillSiluGateKernel.
#define GDN_PREFILL_GATE_BODY(GATE_FN, EARLY_RET)                                               \
  __shared__ float red[8], output[128];                                                         \
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, j = t & 127;                       \
  const size_t b = GdnBase(a, h, r / 64) + r % 64;                                              \
  const float y = a.y[b * 128 + j];                                                             \
  const float yy = BlockSum<256>(t < 128 ? y * y : 0.f, red);                                   \
  if (t < 128) {                                                                                \
    const float o = y * rsqrtf(yy / 128.f + kEps) * a.input.gamma[j]                            \
        * GATE_FN(a.input.z[(size_t)r * kGdnValueWidth + h * 128 + j]);                         \
    if constexpr (kQwen4Target) {                                                               \
      if (!a.input.suh_out) {                                                                   \
        a.input.xh_out[(size_t)r * kGdnValueWidth + h * 128 + j] = __float2half(o);             \
        if constexpr (EARLY_RET) return;                                                        \
      }                                                                                         \
    }                                                                                           \
    if (EARLY_RET || !kQwen4Target || a.input.suh_out)                                          \
      output[j] = RoundH(RoundH(o) * __half2float(a.input.suh_out[h * 128 + j]));               \
  }                                                                                             \
  __syncthreads();                                                                              \
  if constexpr (kQwen4Target) {                                                                 \
    if (!a.input.suh_out) return;                                                               \
  }                                                                                             \
  if (t < 32) {                                                                                 \
    float v[4];                                                                                 \
    _Pragma("unroll")                                                                           \
    for (int i = 0; i < 4; ++i) v[i] = output[t * 4 + i];                                       \
    Wht128(v);                                                                                  \
    _Pragma("unroll")                                                                           \
    for (int i = 0; i < 4; ++i)                                                                 \
      a.input.xh_out[(size_t)r * kGdnValueWidth + h * 128 + t * 4 + i] = __float2half(v[i] * kHadNorm); \
  }

#ifdef QWEN4_MODEL_TARGET
inline constexpr bool kQwen4Target = true;
#else
inline constexpr bool kQwen4Target = false;
#endif

__global__ void __launch_bounds__(256) GdnPrefillGateKernel(GdnPrefill a) {
  GDN_PREFILL_GATE_BODY(Sigmoid, true)
}

template <int = 0>
__global__ void __launch_bounds__(256) GdnPrefillSiluGateKernel(GdnPrefill a) {
  GDN_PREFILL_GATE_BODY(Silu, false)
}
#undef GDN_PREFILL_GATE_BODY

__global__ void GdnPrefillHistoryKernel(GdnPrefill a) {
  // the scan's end scale goes to the state after every scan block has read the old one.
  if (a.anchor && blockIdx.x == 0 && threadIdx.x < kGdnHeads)
    a.input.state[(size_t)kGdnStateFloats + threadIdx.x] = a.carry[threadIdx.x];
  const int ch = blockIdx.x * 256 + threadIdx.x;
  if (ch >= kGdnQkvWidth) return;
  for (int r = max(0, a.input.R - 16); r < a.input.R; ++r)
    a.input.hist[(size_t)((a.input.pos0 + r) & 15) * kGdnQkvWidth + ch] = a.input.qkv[(size_t)r * kGdnQkvWidth + ch];
}

// Full-row workspaces let the exact recurrence keep state in registers.
__global__ void __launch_bounds__(128) GdnPersistentColumnKernel(GdnPrefill a) {
  __shared__ float keys[2][128],queries[2][128];
  const int h=blockIdx.x,j=threadIdx.x;
  float lo[64],hi[64];
  float* dst=a.input.state+(size_t)h*128*128+j;
#pragma unroll
  for (int i=0;i<64;++i) { lo[i]=dst[i*128];hi[i]=dst[(64+i)*128]; }
  for (int r=0;r<a.input.R;++r) {
    const size_t b=(size_t)h*a.chunks*64+r;
    const int slot=r&1;
    keys[slot][j]=a.k[b*128+j];queries[slot][j]=a.q[b*128+j];
    __syncthreads();
    const float decay=expf(a.g[b]);
    // The 128 state values stay live for the whole scan. Bound the number of outstanding
    // LDS reads and reload keys for the update instead of retaining another 128 values.
    float m0=0,m1=0;
#pragma unroll
    for (int i=0;i<64;++i) {
      if (i % 8 == 0) asm volatile("" ::: "memory");
      lo[i]*=decay;hi[i]*=decay;
      m0+=lo[i]*keys[slot][i];m1+=hi[i]*keys[slot][64+i];
    }
    const float delta=a.beta[b]*(a.v[b*128+j]-(m0+m1));
    float y0=0,y1=0;
#pragma unroll
    for (int i=0;i<64;++i) {
      if (i % 8 == 0) asm volatile("" ::: "memory");
      lo[i]+=keys[slot][i]*delta;hi[i]+=keys[slot][64+i]*delta;
      y0+=lo[i]*queries[slot][i];y1+=hi[i]*queries[slot][64+i];
    }
    a.y[b*128+j]=y0+y1;
  }
#pragma unroll
  for (int i=0;i<64;++i) { dst[i*128]=lo[i];dst[(64+i)*128]=hi[i]; }
}

inline void ValidateGdnPrefill(GdnPrefill a) {
  if (a.input.R < 1 || a.input.R > 2048 || a.input.pos0 < 0 || a.input.replay != 0
      || a.input.commit != a.input.R || a.chunks != (a.input.R + 63) / 64 || a.anchor < 0
      || (a.anchor > 0 && !a.carry)
      || (a.qk_rows && (a.qk_rows < a.chunks * 64 || a.qk_rows > 2048 || a.qk_rows % 64))) {
    std::fprintf(stderr, "GDN prefill requires 1..2048 committed rows, no replay, and a carry with an anchor\n");
    std::abort();
  }
}
// Only the vscan scans read the q/k stride (qk_rows).
inline void RequireGdnDenseQk(const GdnPrefill& a) {
  if (a.qk_rows) {
    std::fprintf(stderr, "GDN prefill: a q/k stride needs the vscan path\n");
    std::abort();
  }
}

// Lanes path layout: q and k are stored once per key head, [16][rows][128];
// v, y, g and beta per value head as before. Grid x: 16 q/k blocks, then 24
// blocks of 256 value channels; the first value block also writes g and beta.
// V=false (the vscan layout, bench only): grid x is 16+1, v is not written (the
// scan computes it), and block 16 writes only g and beta.
template <bool V = true>
__global__ void __launch_bounds__(256) GdnLanesPrepKernel(GdnPrefill a) {
  __shared__ float red[8];
  const int r = blockIdx.y, t = threadIdx.x;
  const size_t rows = (size_t)a.chunks * 64;
  auto conv = [&](int ch) {
    float x = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const int rr = r - 3 + tap, p = a.input.pos0 + rr;
      const float raw = rr >= 0 ? a.input.qkv[(size_t)rr * kGdnQkvWidth + ch]
          : p >= 0 ? a.input.hist[(size_t)(p & 15) * kGdnQkvWidth + ch] : 0.f;
      x += a.input.conv[ch * 4 + tap] * raw;
    }
    return Silu(x);
  };
  if (blockIdx.x < 16) {
    const int kh = blockIdx.x, j = t & 127, half = t >> 7;
    const size_t at = ((size_t)kh * rows + r) * 128 + j;
    if (r >= a.input.R) { (half ? a.k : a.q)[at] = 0.f; return; }
    const float x = conv(half ? 2048 + kh * 128 + j : kh * 128 + j);
    const float sq = BlockSum<256>(half ? 0.f : x * x, red);
    const float sk = BlockSum<256>(half ? x * x : 0.f, red);
    if (half) a.k[at] = x * rsqrtf(sk + kEps);
    else a.q[at] = x * rsqrtf(sq + kEps) * kHadNorm;
    return;
  }
  if constexpr (V) {
    const int c = (blockIdx.x - 16) * 256 + t, h = c / 128, j = c % 128;
    const size_t b = (size_t)h * rows + r;
    a.v[b * 128 + j] = r < a.input.R ? conv(4096 + c) : 0.f;
  }
  if (blockIdx.x == 16 && t < kGdnHeads) {
    const size_t bt = (size_t)t * rows + r;
    if (r >= a.input.R) { a.g[bt] = a.beta[bt] = 0.f; return; }
    const float x = a.ab_logits[(size_t)r * (2 * kGdnHeads) + t] + a.input.dt_bias[t];
    const float softplus = x > 20.f ? x : log1pf(expf(x));
    a.g[bt] = -__expf(a.input.A_log[t]) * softplus;
    a.beta[bt] = Sigmoid(a.ab_logits[(size_t)r * (2 * kGdnHeads) + kGdnHeads + t]);
  }
}

// vscan prep: GdnLanesPrepKernel<false> with 4 rows per block.
// The 7 raw taps of the 4 rows load once; each row keeps the conv expression
// and the two BlockSum calls of GdnLanesPrepKernel, so the values are equal.
// Grid x: 16 q/k blocks, then one block for g and beta of the 4 rows.
constexpr int kGdnPrepRows = 4;
// step and xoff: block (x, y) takes rows step*y .. step*y+3 as block kind x+xoff. The halo
// launch (step = the input GEMM's row tile, xoff 0) fills the q/k rows that GdnPrepEpi leaves
// out; the g/beta launch has xoff 16.
template <bool QkFp16 = false>
__global__ void __launch_bounds__(256) GdnLanesPrepQkKernel(GdnPrefill a, int step = kGdnPrepRows, int xoff = 0) {
  __shared__ float red[8];
  const int r0 = blockIdx.y * step, t = threadIdx.x, bx = blockIdx.x + xoff;
  const size_t rows = (size_t)a.chunks * 64;
  if (bx == 16) {
    if (t >= kGdnHeads * kGdnPrepRows) return;
    const int r = r0 + t / kGdnHeads, hh = t % kGdnHeads;
    const size_t bt = (size_t)hh * rows + r;
    if (r >= a.input.R) { a.g[bt] = a.beta[bt] = 0.f; return; }
    const float x = a.ab_logits[(size_t)r * (2 * kGdnHeads) + hh] + a.input.dt_bias[hh];
    const float softplus = x > 20.f ? x : log1pf(expf(x));
    a.g[bt] = -__expf(a.input.A_log[hh]) * softplus;
    a.beta[bt] = Sigmoid(a.ab_logits[(size_t)r * (2 * kGdnHeads) + kGdnHeads + hh]);
    return;
  }
  const int kh = bx, j = t & 127, half = t >> 7;
  const int ch = half ? 2048 + kh * 128 + j : kh * 128 + j;
  float cw[4], raw[kGdnPrepRows + 3];
#pragma unroll
  for (int tap = 0; tap < 4; ++tap) cw[tap] = a.input.conv[ch * 4 + tap];
#pragma unroll
  for (int i = 0; i < kGdnPrepRows + 3; ++i) {
    const int rr = r0 - 3 + i, p = a.input.pos0 + rr;
    raw[i] = rr >= a.input.R ? 0.f : rr >= 0 ? a.input.qkv[(size_t)rr * kGdnQkvWidth + ch]
        : p >= 0 ? a.input.hist[(size_t)(p & 15) * kGdnQkvWidth + ch] : 0.f;
  }
#pragma unroll
  for (int u = 0; u < kGdnPrepRows; ++u) {
    const int r = r0 + u;
    const size_t at = ((size_t)kh * rows + r) * 128 + j;
    if (r >= a.input.R) {
      if constexpr (QkFp16) reinterpret_cast<__half*>(half ? a.k : a.q)[at] = __float2half_rn(0.f);
      else (half ? a.k : a.q)[at] = 0.f;
      continue;  // uniform in the block
    }
    float x = 0.f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) x += cw[tap] * raw[u + tap];
    x = Silu(x);
    const float sq = BlockSum<256>(half ? 0.f : x * x, red);
    const float sk = BlockSum<256>(half ? x * x : 0.f, red);
    const float val = half ? x * rsqrtf(sk + kEps) : x * rsqrtf(sq + kEps) * kHadNorm;
    if constexpr (QkFp16) reinterpret_cast<__half*>(half ? a.k : a.q)[at] = __float2half_rn(val);
    else (half ? a.k : a.q)[at] = val;
  }
}

// Four lanes share one value column: each keeps 32 of its 128 key rows, so
// 48 heads x 128 columns give 768 waves (about 10 per SIMD) instead of 192,
// and every row's dependent chain is 32 FMAs plus two lane exchanges. k and q
// come straight from global memory; the 8 columns of a wave read the same
// addresses. The sums run in a different order from the decode kernel.
// LAZY keeps S_true = c * S with a per-head scalar c, so the decay costs one
// scalar multiply per row instead of 32 per lane (3 FMAs per state element,
// not 4). c is renormalized into S when it falls below 2^-20.
template <bool LAZY = false>
__global__ void __launch_bounds__(128) GdnScanLanesKernel(GdnPrefill a) {
  const int h=blockIdx.x>>2, lane=threadIdx.x&31, sub=lane&3;
  const int j=(blockIdx.x&3)*32+(threadIdx.x>>5)*8+(lane>>2);
  float S[32];
  float* dst=a.input.state+(size_t)h*128*128+(size_t)sub*32*128+j;
#pragma unroll
  for (int i=0;i<32;++i) S[i]=dst[i*128];
  const size_t rows=(size_t)a.chunks*64, base=(size_t)h*rows, kbase=(size_t)(h/kGdnVPerK)*rows;
  float scale=1.f;
#pragma unroll 1
  for (int r=0;r<a.input.R;++r) {
    const size_t b=base+r;
    const float4* kp=reinterpret_cast<const float4*>(a.k+(kbase+r)*128+sub*32);
    const float4* qp=reinterpret_cast<const float4*>(a.q+(kbase+r)*128+sub*32);
    float k[32],q[32];
#pragma unroll
    for (int i=0;i<8;++i) {
      const float4 kv=kp[i],qv=qp[i];
      k[4*i]=kv.x;k[4*i+1]=kv.y;k[4*i+2]=kv.z;k[4*i+3]=kv.w;
      q[4*i]=qv.x;q[4*i+1]=qv.y;q[4*i+2]=qv.z;q[4*i+3]=qv.w;
    }
    const float decay=expf(a.g[b]),beta=a.beta[b],v=a.v[b*128+j];
    if constexpr (LAZY) {
      scale*=decay;
      if (scale<0x1p-20f) {  // uniform: every lane of the block has head h
#pragma unroll
        for (int i=0;i<32;++i) S[i]*=scale;
        scale=1.f;
      }
      float m0=0,m1=0;
#pragma unroll
      for (int i=0;i<32;i+=2) { m0+=S[i]*k[i];m1+=S[i+1]*k[i+1]; }
      float mem=m0+m1;
      mem+=__shfl_xor(mem,1);mem+=__shfl_xor(mem,2);
      const float delta=beta*(v-mem*scale), d=delta/scale;
      float y0=0,y1=0;
#pragma unroll
      for (int i=0;i<32;i+=2) {
        S[i]+=k[i]*d;S[i+1]+=k[i+1]*d;
        y0+=S[i]*q[i];y1+=S[i+1]*q[i+1];
      }
      float y=y0+y1;
      y+=__shfl_xor(y,1);y+=__shfl_xor(y,2);
      if (sub==0) a.y[b*128+j]=y*scale;
      continue;
    }
    float m0=0,m1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) {
      S[i]*=decay;S[i+1]*=decay;
      m0+=S[i]*k[i];m1+=S[i+1]*k[i+1];
    }
    float mem=m0+m1;
    mem+=__shfl_xor(mem,1);mem+=__shfl_xor(mem,2);
    const float delta=beta*(v-mem);
    float y0=0,y1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) {
      S[i]+=k[i]*delta;S[i+1]+=k[i+1]*delta;
      y0+=S[i]*q[i];y1+=S[i+1]*q[i+1];
    }
    float y=y0+y1;
    y+=__shfl_xor(y,1);y+=__shfl_xor(y,2);
    if (sub==0) a.y[b*128+j]=y;
  }
  if constexpr (LAZY) {
#pragma unroll
    for (int i=0;i<32;++i) S[i]*=scale;
  }
#pragma unroll
  for (int i=0;i<32;++i) dst[i*128]=S[i];
}

// The vscan scan: GdnScanLanesKernel<true> that also computes v from the
// raw qkv rows (the prep kernel then does not write v: 48 KB less DRAM traffic
// per row). The four lanes of a column (a DPP quad) share each 4-row block:
// lane sub computes v, the decay and beta of row r0+sub once, and row r0+u
// takes them from lane u of its quad. The conv is the prep kernel's expression
// (same taps, same order, same Silu) and the row body is that of the LAZY scan,
// so every value is the same bit for bit.
template <int U> __device__ __forceinline__ float GdnQuadBroadcast(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), U | U << 2 | U << 4 | U << 6, 0xf, 0xf, false));
}

__global__ void __launch_bounds__(128) GdnScanLanesVKernel(GdnPrefill a) {
  const int h=blockIdx.x>>2, lane=threadIdx.x&31, sub=lane&3;
  const int j=(blockIdx.x&3)*32+(threadIdx.x>>5)*8+(lane>>2), ch=4096+h*128+j;
  float cw[4];
#pragma unroll
  for (int tap=0;tap<4;++tap) cw[tap]=a.input.conv[ch*4+tap];
  float S[32];
  float* dst=a.input.state+(size_t)h*128*128+(size_t)sub*32*128+j;
#pragma unroll
  for (int i=0;i<32;++i) S[i]=dst[i*128];
  const size_t rows=(size_t)a.chunks*64, base=(size_t)h*rows, kbase=(size_t)(h/kGdnVPerK)*(a.qk_rows ? a.qk_rows : rows);
  float scale=GdnLoadScale(a,h);
  int anchor_row=GdnFirstAnchor(a);
  auto step=[&](int r,float v,float decay,float beta) {
    const size_t b=base+r;
    const float4* kp=reinterpret_cast<const float4*>(a.k+(kbase+r)*128+sub*32);
    const float4* qp=reinterpret_cast<const float4*>(a.q+(kbase+r)*128+sub*32);
    float k[32],q[32];
#pragma unroll
    for (int i=0;i<8;++i) {
      const float4 kv=kp[i],qv=qp[i];
      k[4*i]=kv.x;k[4*i+1]=kv.y;k[4*i+2]=kv.z;k[4*i+3]=kv.w;
      q[4*i]=qv.x;q[4*i+1]=qv.y;q[4*i+2]=qv.z;q[4*i+3]=qv.w;
    }
    if (r==anchor_row) {  // the reset of a part start on the cold grid (uniform)
      if (scale!=1.f) {
#pragma unroll
        for (int i=0;i<32;++i) S[i]*=scale;
        scale=1.f;
      }
      anchor_row+=a.anchor;
    }
    scale*=decay;
    if (scale<0x1p-20f) {  // uniform: every lane of the block has head h
#pragma unroll
      for (int i=0;i<32;++i) S[i]*=scale;
      scale=1.f;
    }
    float m0=0,m1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) { m0+=S[i]*k[i];m1+=S[i+1]*k[i+1]; }
    float mem=m0+m1;
    mem+=__shfl_xor(mem,1);mem+=__shfl_xor(mem,2);
    const float delta=beta*(v-mem*scale), d=delta/scale;
    float y0=0,y1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) {
      S[i]+=k[i]*d;S[i+1]+=k[i+1]*d;
      y0+=S[i]*q[i];y1+=S[i+1]*q[i+1];
    }
    float y=y0+y1;
    y+=__shfl_xor(y,1);y+=__shfl_xor(y,2);
    if (sub==0) a.y[b*128+j]=y*scale;
  };
  // The raw taps, g and beta of the next block load while this block runs.
  float raw[4]={0.f,0.f,0.f,0.f},gl=0.f,bl=0.f;
  auto load=[&](int r0) {
    const int rs=r0+sub;
    if (rs>=a.input.R) return;
#pragma unroll
    for (int tap=0;tap<4;++tap) {
      const int rr=rs-3+tap,p=a.input.pos0+rr;
      raw[tap]=rr>=0 ? a.input.qkv[(size_t)rr*kGdnQkvWidth+ch]
          : p>=0 ? a.input.hist[(size_t)(p&15)*kGdnQkvWidth+ch] : 0.f;
    }
    gl=a.g[base+rs]; bl=a.beta[base+rs];
  };
  load(0);
#pragma unroll 1
  for (int r0=0;r0<a.input.R;r0+=4) {
    float vq=0.f,dq=1.f,bq=0.f;
    if (r0+sub<a.input.R) {
      float x=0.f;
#pragma unroll
      for (int i=0;i<4;++i) {
#ifndef CRUCIBLE_GDN_VSCAN_MUTANT
        const int tap=i;
#else  // bench mutant: the taps in reverse order, so the bitwise check must fail
        const int tap=3-i;
#endif
        x+=cw[tap]*raw[tap];
      }
      vq=Silu(x); dq=expf(gl); bq=bl;
    }
    load(r0+4);
    step(r0,GdnQuadBroadcast<0>(vq),GdnQuadBroadcast<0>(dq),GdnQuadBroadcast<0>(bq));
    if (r0+1<a.input.R) step(r0+1,GdnQuadBroadcast<1>(vq),GdnQuadBroadcast<1>(dq),GdnQuadBroadcast<1>(bq));
    if (r0+2<a.input.R) step(r0+2,GdnQuadBroadcast<2>(vq),GdnQuadBroadcast<2>(dq),GdnQuadBroadcast<2>(bq));
    if (r0+3<a.input.R) step(r0+3,GdnQuadBroadcast<3>(vq),GdnQuadBroadcast<3>(dq),GdnQuadBroadcast<3>(bq));
  }
  const bool anchored=GdnEndsOnAnchor(a);
  if (anchored) {
#pragma unroll
    for (int i=0;i<32;++i) S[i]*=scale;
  }
#pragma unroll
  for (int i=0;i<32;++i) dst[i*128]=S[i];
  if (a.anchor && (blockIdx.x&3)==0 && threadIdx.x==0) a.carry[h]=anchored ? 1.f : scale;
}

// GdnScanLanesVKernel with k in SGPRs. In the lanes kernels the 8
// columns of a wave load the same k and q (16 float4 loads per lane and row),
// and the load latency of each row is on the row's dependent chain. Here wave
// w of a block keeps key rows 32w..32w+31 and lane t keeps column t, so k and q
// of a row are wave-uniform. k of row r+1 loads into the other of two SGPR
// sets and q of row r+1 into the other of two VGPR sets while row r runs. The
// 4 partial sums of a column meet in LDS with the pairing of the quad shuffles,
// (P0+P1)+(P2+P3), so every value is the same bit for bit. Wave w computes the
// conv of row r0+w of each 4-row block. One LDS barrier per row; wave 0 stores
// y of row r-1 after the barrier of row r.
__global__ void __launch_bounds__(128) GdnScanSgprKernel(GdnPrefill a, const float* __restrict__ kv) {
  __shared__ float4 memx[2][32], yx[2][32];
  __shared__ float vx[2][4][32];
  const int h=blockIdx.x>>2, lane=threadIdx.x&31, sub=__builtin_amdgcn_readfirstlane(threadIdx.x>>5);
  const int j=(blockIdx.x&3)*32+lane, ch=4096+h*128+j, R=a.input.R;
  float cw[4];
#pragma unroll
  for (int tap=0;tap<4;++tap) cw[tap]=a.input.conv[ch*4+tap];
  float S[32];
  float* dst=a.input.state+(size_t)h*128*128+(size_t)sub*32*128+j;
#pragma unroll
  for (int i=0;i<32;++i) S[i]=dst[i*128];
  const size_t rows=(size_t)a.chunks*64, base=(size_t)h*rows, kbase=(size_t)(h/kGdnVPerK)*(a.qk_rows ? a.qk_rows : rows);
  float scale=GdnLoadScale(a,h), pscale=1.f, raw[4], kb[2][32], qb[2][32];
  int anchor_row=GdnFirstAnchor(a);
  auto load=[&](int r0) {
    const int rs=r0+sub;
#pragma unroll
    for (int tap=0;tap<4;++tap) {
      const int rr=rs-3+tap,p=a.input.pos0+rr;
      raw[tap]=rs>=R ? 0.f : rr>=0 ? a.input.qkv[(size_t)rr*kGdnQkvWidth+ch]
          : p>=0 ? a.input.hist[(size_t)(p&15)*kGdnQkvWidth+ch] : 0.f;
    }
  };
  auto conv=[&](int r0,int slot) {
    if (r0+sub>=R) return;
    float x=0.f;
#pragma unroll
    for (int i=0;i<4;++i) {
#ifndef CRUCIBLE_GDN_VSCAN_MUTANT
      const int tap=i;
#else
      const int tap=3-i;
#endif
      x+=cw[tap]*raw[tap];
    }
    vx[slot][sub][lane]=Silu(x);
  };
  auto kl=[&](float (&kd)[32],int r) {
    const float* kp=kv+(kbase+r)*128+sub*32;
#pragma unroll
    for (int i=0;i<32;++i) kd[i]=kp[i];
  };
  auto ql=[&](float (&qd)[32],int r) {
    const float4* qp=reinterpret_cast<const float4*>(a.q+(kbase+r)*128+sub*32);
#pragma unroll
    for (int i=0;i<8;++i) { const float4 t=qp[i]; qd[4*i]=t.x; qd[4*i+1]=t.y; qd[4*i+2]=t.z; qd[4*i+3]=t.w; }
  };
  // The LDS barrier waits only for LDS (lgkmcnt), not for the k, q, g and beta
  // loads in flight or the y stores (__syncthreads waits for all of them).
  auto barrier=[] { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); };
  load(0); conv(0,0); load(4); kl(kb[0],0);
  float gn=R>(lane&3) ? a.g[base+(lane&3)] : 0.f, bn=R>(lane&3) ? a.beta[base+(lane&3)] : 0.f;
  __syncthreads();
  auto step=[&](auto U,int r0,int slot,float dq,float bq) {
    constexpr int u=decltype(U)::value, P=u&1;
    const int r=r0+u;
    // Lane 4m+u holds row r0+u: the quad broadcast keeps decay and scale in VGPRs
    // (VALU arithmetic, as in GdnScanLanesVKernel; no SALU float).
    const float decay=GdnQuadBroadcast<u>(dq), beta=GdnQuadBroadcast<u>(bq);
    float (&k)[32]=kb[P]; float (&q)[32]=qb[P];
    if (r==anchor_row) {  // the reset of a part start on the cold grid (uniform)
      if (scale!=1.f) {
#pragma unroll
        for (int i=0;i<32;++i) S[i]*=scale;
        scale=1.f;
      }
      anchor_row+=a.anchor;
    }
    scale*=decay;
    if (scale<0x1p-20f) {
#pragma unroll
      for (int i=0;i<32;++i) S[i]*=scale;
      scale=1.f;
    }
    float m0=0,m1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) { m0+=S[i]*k[i];m1+=S[i+1]*k[i+1]; }
    reinterpret_cast<float*>(&memx[r&1][lane])[sub]=m0+m1;
    barrier();
    if (sub==0 && r>0) {
      const float4 t=yx[(r-1)&1][lane];
      a.y[(base+r-1)*128+j]=((t.x+t.y)+(t.z+t.w))*pscale;
    }
    if (u==0) { conv(r0+4,slot^1); load(r0+8); }
    const float4 m4=memx[r&1][lane];
    const float mem=(m4.x+m4.y)+(m4.z+m4.w), v=vx[slot][u][lane];
    const float delta=beta*(v-mem*scale), d=delta/scale;
    // Issue the loads of row r+1 after the LDS reads are waited for (the SGPR
    // loads share lgkmcnt with LDS): the zero z depends on d. The loads are
    // unconditional (the last row loads row R-1 again), so no branch merges the
    // wait counters and the update below waits only for the loads of row r.
    int z;
    asm volatile("s_mov_b32 %0, 0" : "=s"(z) : "v"(d));
    // q of the next block's first row loads at the top of that block: a vector
    // load in flight at the loop latch makes the compiler wait for it there.
    kl(kb[P^1],min(r+1,R-1)+z);
    if constexpr (u<3) ql(qb[P^1],min(r+1,R-1)+z);
    float y0=0,y1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) {
      S[i]+=k[i]*d;S[i+1]+=k[i+1]*d;
      y0+=S[i]*q[i];y1+=S[i+1]*q[i+1];
    }
    reinterpret_cast<float*>(&yx[r&1][lane])[sub]=y0+y1;
    pscale=scale;
  };
#pragma unroll 1
  for (int r0=0;r0<R;r0+=4) {
    const int slot=(r0>>2)&1, rl=r0+(lane&3), rn=rl+4;
    const float dq=rl<R ? expf(gn) : 1.f, bq=rl<R ? bn : 0.f;
    gn=rn<R ? a.g[base+rn] : 0.f; bn=rn<R ? a.beta[base+rn] : 0.f;
    ql(qb[0],r0);
    step(std::integral_constant<int,0>{},r0,slot,dq,bq);
    if (r0+1<R) step(std::integral_constant<int,1>{},r0,slot,dq,bq);
    if (r0+2<R) step(std::integral_constant<int,2>{},r0,slot,dq,bq);
    if (r0+3<R) step(std::integral_constant<int,3>{},r0,slot,dq,bq);
  }
  __syncthreads();
  if (sub==0 && R>0) {
    const float4 t=yx[(R-1)&1][lane];
    a.y[(base+R-1)*128+j]=((t.x+t.y)+(t.z+t.w))*pscale;
  }
  const bool anchored=GdnEndsOnAnchor(a);
  if (anchored) {
#pragma unroll
    for (int i=0;i<32;++i) S[i]*=scale;
  }
#pragma unroll
  for (int i=0;i<32;++i) dst[i*128]=S[i];
  if (a.anchor && (blockIdx.x&3)==0 && threadIdx.x==0) a.carry[h]=anchored ? 1.f : scale;
}

// One wave per (row, head): lane t holds y[4t..4t+3], the layout Wht128 needs.
// HEAD_RUNS (the vscan path): a block takes 8 consecutive rows of one
// head instead of 8 heads of one row, so its y reads are one 4 KB run and its
// packed xh writes are 256-byte runs. Same arithmetic per element.
#define GDN_LANES_GATE_BODY(GATE_FN)                                                                  \
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;                         \
  int r, h;                                                                                           \
  if constexpr (HEAD_RUNS) {                                                                          \
    h = blockIdx.x % kGdnHeads; r = blockIdx.x / kGdnHeads * 8 + (threadIdx.x >> 5);                  \
    if (r >= a.input.R) return;                                                                       \
  } else {                                                                                            \
    if (w >= a.input.R * kGdnHeads) return;                                                           \
    r = w / kGdnHeads; h = w % kGdnHeads;                                                             \
  }                                                                                                   \
  const int j = lane * 4;                                                                             \
  const size_t b = (size_t)h * a.chunks * 64 + r;                                                     \
  const float4 yv = *reinterpret_cast<const float4*>(a.y + b * 128 + j);                              \
  const float y[4] = {yv.x, yv.y, yv.z, yv.w};                                                        \
  const float inv = rsqrtf(WaveSum(y[0]*y[0] + y[1]*y[1] + y[2]*y[2] + y[3]*y[3]) / 128.f + kEps);    \
  float v[4];                                                                                         \
  if constexpr (HEAD_RUNS) {                                                                          \
    const float4 zv = *reinterpret_cast<const float4*>(a.input.z + (size_t)r * kGdnValueWidth + h * 128 + j); \
    const float z[4] = {zv.x, zv.y, zv.z, zv.w};                                                      \
    if constexpr (kQwen4Target) {                                                                     \
      if (!a.input.suh_out) {                                                                         \
        union { __half h[4]; uint2 u; } out;                                                          \
        _Pragma("unroll")                                                                             \
        for (int i = 0; i < 4; ++i) out.h[i] = __float2half(y[i] * inv * a.input.gamma[j + i] * GATE_FN(z[i])); \
        *reinterpret_cast<uint2*>(a.input.xh_out + OutProjIndex(r, h * 128 + j, a.input.pack_rows, a.input.pack_off)) = out.u; \
        return;                                                                                       \
      }                                                                                               \
    }                                                                                                 \
    _Pragma("unroll")                                                                                 \
    for (int i = 0; i < 4; ++i) {                                                                     \
      const float o = y[i] * inv * a.input.gamma[j + i] * GATE_FN(z[i]);                              \
      v[i] = RoundH(RoundH(o) * __half2float(a.input.suh_out[h * 128 + j + i]));                      \
    }                                                                                                 \
    Wht128(v);                                                                                        \
    union { __half h[4]; uint2 u; } out;                                                              \
    _Pragma("unroll")                                                                                 \
    for (int i = 0; i < 4; ++i) out.h[i] = __float2half(v[i] * kHadNorm);                             \
    *reinterpret_cast<uint2*>(a.input.xh_out + OutProjIndex(r, h * 128 + j, a.input.pack_rows, a.input.pack_off)) = out.u; \
    return;                                                                                           \
  }                                                                                                   \
  if constexpr (kQwen4Target) {                                                                       \
    if (!a.input.suh_out) {                                                                           \
      _Pragma("unroll")                                                                               \
      for (int i = 0; i < 4; ++i) {                                                                   \
        const float o = y[i] * inv * a.input.gamma[j + i] * GATE_FN(a.input.z[(size_t)r * kGdnValueWidth + h * 128 + j + i]); \
        a.input.xh_out[OutProjIndex(r, h * 128 + j + i, a.input.pack_rows, a.input.pack_off)] = __float2half(o); \
      }                                                                                               \
      return;                                                                                         \
    }                                                                                                 \
  }                                                                                                   \
  _Pragma("unroll")                                                                                   \
  for (int i = 0; i < 4; ++i) {                                                                       \
    const float o = y[i] * inv * a.input.gamma[j + i] * GATE_FN(a.input.z[(size_t)r * kGdnValueWidth + h * 128 + j + i]); \
    v[i] = RoundH(RoundH(o) * __half2float(a.input.suh_out[h * 128 + j + i]));                        \
  }                                                                                                   \
  Wht128(v);                                                                                          \
  _Pragma("unroll")                                                                                   \
  for (int i = 0; i < 4; ++i)                                                                         \
    a.input.xh_out[OutProjIndex(r, h * 128 + j + i, a.input.pack_rows, a.input.pack_off)] =           \
        __float2half(v[i] * kHadNorm);

template <bool HEAD_RUNS = false>
__global__ void __launch_bounds__(256) GdnLanesGateKernel(GdnPrefill a) {
  GDN_LANES_GATE_BODY(Sigmoid)
}

template <bool HEAD_RUNS = false>
__global__ void __launch_bounds__(256) GdnLanesSiluGateKernel(GdnPrefill a) {
  GDN_LANES_GATE_BODY(Silu)
}
#undef GDN_LANES_GATE_BODY

// The gate of one (row r, head h) by one full wave, as in GdnLanesGateKernel<true>: lane t keeps
// y[4t..4t+3], the same expression per element, the same WaveSum and Wht128.
// oz is a zero the compiler cannot see, so that it does not keep the gamma and suh values and the
// addresses in VGPRs across the scan loop of GdnScanGateKernel (fewer VGPRs, 10 waves per SIMD).
// gam: gamma; hs: the head's 128 suh_out values as fp32 (both in LDS in the fused kernel).
// GdnLaneZero: on ROCm 10.1 (clang 23 and later) a zero the compiler cannot see, else 0. With it the
// lane terms of the gate (the 5 Wht128 signs, the xh_out column address) and of the final state
// store are made where they are used: 10.1 hoisted them out of the scan loop and spilled 92 to 96
// bytes per lane to scratch. 7.2.4 keeps the old instructions (the opaque lane changes its VOPD
// pairs in the scan steps: 117 to 89 dual FMAs).
#if defined(__clang_major__) && __clang_major__ >= 23
constexpr bool kGdnLaneOpaque = true;
#else
constexpr bool kGdnLaneOpaque = false;
#endif
// ROCm 10.2 (clang 24) drops s_load_b512 for kv and serializes the y0/y1 FMA chains in
// GdnScanGateKernel; restoring both via address_space(4) and VOPD pairing cuts R=2048
// fused_kernel time by 12.4% to 16.1% on 10.2. Guard both to clang >= 24 so clang 22
// keeps the exact pre-retune ISA.
#if defined(__clang_major__) && __clang_major__ >= 24
#define GDN_SCAN_GATE_CLANG24_RETUNE 1
#else
#define GDN_SCAN_GATE_CLANG24_RETUNE 0
#endif
__device__ __forceinline__ int GdnLaneZero() {
  if constexpr (!kGdnLaneOpaque) return 0;
  int z;
  asm volatile("s_mov_b32 %0, 0" : "=s"(z));
  return z;
}
__device__ __forceinline__ float GdnScaleAt(const float* hs, int idx) { return hs[idx]; }
__device__ __forceinline__ float GdnScaleAt(const __half* hs, int idx) { return __half2float(hs[idx]); }
template <bool SiluGate = false, class HsT = float>
__device__ __forceinline__ void GdnGateRow(const GdnPrefill& a, int r, int h, float4 yv, float4 zv,
                                           const float* gam, const HsT* hs) {
  const int lane = (threadIdx.x & 31) + GdnLaneZero(), j = lane * 4;
  const float y[4] = {yv.x, yv.y, yv.z, yv.w};
  // WaveSum and Wht128 with DPP moves: the same sums in the same order (bitwise equal values).
  float ss = y[0]*y[0] + y[1]*y[1] + y[2]*y[2] + y[3]*y[3];
  ss += XorLane<1>(ss); ss += XorLane<2>(ss); ss += XorLane<4>(ss); ss += XorLane<8>(ss); ss += XorLane<16>(ss);
  const float inv = rsqrtf(ss / 128.f + kEps);
  const float z[4] = {zv.x, zv.y, zv.z, zv.w};
  if (!a.input.suh_out) {
    union { __half h[4]; uint2 u; } out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (SiluGate) out.h[i] = __float2half(y[i] * inv * gam[j + i] * Silu(z[i]));
      else out.h[i] = __float2half(y[i] * inv * gam[j + i] * Sigmoid(z[i]));
    }
    *reinterpret_cast<uint2*>(a.input.xh_out + OutProjIndex(r, h * 128 + j, a.input.pack_rows, a.input.pack_off)) = out.u;
    return;
  }
  // LinInLane<false, true>'s arithmetic, written per element: through LinInLane the fused kernel is
  // 85 us per 2,048-row part slower (bench/gdn_pipe run11; the same values).
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float o;
    if constexpr (SiluGate) o = y[i] * inv * gam[j + i] * Silu(z[i]);
    else o = y[i] * inv * gam[j + i] * Sigmoid(z[i]);
    v[i] = RoundH(RoundH(o) * GdnScaleAt(hs, j + i));
  }
  if constexpr (kGdnLaneOpaque) Wht128DppLane(v, lane);
  else Wht128Dpp(v);  // the 7.2.4 instructions of before (Wht128DppLane gives 7.2.4 other VGPRs)
  union { __half h[4]; uint2 u; } out;
#pragma unroll
  for (int i = 0; i < 4; ++i) out.h[i] = __float2half(v[i] * kHadNorm);
  *reinterpret_cast<uint2*>(a.input.xh_out + OutProjIndex(r, h * 128 + j, a.input.pack_rows, a.input.pack_off)) = out.u;
}

// GdnScanSgprKernel with the gate inside: no gate pass over y and z in DRAM.
// A head's 128 columns are in 4 blocks, so the gate of a row needs y from all 4. Each block
// publishes its stored y rows every kGdnGateGroup rows (prog[h][block], tagged with the launch's gen);
// in group G, wave w of block b gates row 16(G-3)+4b+w of its head, 3 groups behind, so it does not
// wait unless a block of its head is 2 groups behind. The scan arithmetic is that of
// GdnScanSgprKernel and the gate arithmetic that of GdnLanesGateKernel<true>, so y, xh and the state
// are the same bit for bit. All 192 blocks must be resident at once (LaunchGdnScanGate checks it).
constexpr int kGdnGateGroup = 16, kGdnGateLag = 3;
// One q buffer, loaded at the start of each row: 32 VGPRs fewer than the two buffers of
// GdnScanSgprKernel, so the gate fits in 144 VGPRs (10 waves per SIMD) with no scratch spill. The
// spills cost more than the exposed q latency (bench/gdn_pipe).
// QDB (bench only): the two q buffers of GdnScanSgprKernel (spills).
// PROBE (bench timing only, wrong values): 1 no wait, 2 no y load, 4 no gate in the loop.
// GRID4: every anchor row of the launch is a multiple of 4 (GdnFirstAnchor and the anchor; a cold prefill), so the
// lazy-scale reset runs once at the top of a 4-row block instead of a check in every step (the per-step reset code
// costs about 5% of the kernel). The reset is at the same point of the row's arithmetic either way.
// PROBE bit 8 selects SiLU output gate (Qwen4-27B dense); default PROBE=0 keeps identical Sigmoid ISA.
constexpr int kGdnScanProbeSilu = 8;
template <int PROBE = 0, bool QDB = false, bool GRID4 = true>
__global__ void __launch_bounds__(128, 10) GdnScanGateKernel(GdnPrefill a, const float* __restrict__ kv,
                                                          unsigned long long* prog, unsigned gen) {
  constexpr bool kSiluGate = (PROBE & kGdnScanProbeSilu) != 0;
  __shared__ float4 memx[2][32], yx[2][32];
  __shared__ float vx[2][4][32], gam[128], hs[128];
  const int h=blockIdx.x>>2, hb=blockIdx.x&3, lane=threadIdx.x&31, sub=__builtin_amdgcn_readfirstlane(threadIdx.x>>5);
  const int j=hb*32+lane, ch=4096+h*128+j, R=a.input.R;
  float cw[4];
#pragma unroll
  for (int tap=0;tap<4;++tap) cw[tap]=a.input.conv[ch*4+tap];
  float S[32];
  float* dst=a.input.state+(size_t)h*128*128+(size_t)sub*32*128+j;
#pragma unroll
  for (int i=0;i<32;++i) S[i]=dst[i*128];
  const size_t rows=(size_t)a.chunks*64, base=(size_t)h*rows, kbase=(size_t)(h/kGdnVPerK)*(a.qk_rows ? a.qk_rows : rows);
  float scale=GdnLoadScale(a,h), pscale=1.f, raw[4], kb[2][32], qb[QDB ? 2 : 1][32];
  int anchor_row=GdnFirstAnchor(a);
  const unsigned long long tag=(unsigned long long)gen<<32;
  // Wave 0 stores y; the release store waits for those stores before the count is visible.
  auto publish=[&](int done) {
    if (lane==0) __hip_atomic_store(prog+blockIdx.x,tag|(unsigned)done,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_AGENT);
  };
  auto wait=[&](int need) {
    for (;;) {
      // All 4 loads go out before the first compare: one L2 round trip.
      unsigned long long v[4];
#pragma unroll
      for (int b=0;b<4;++b) v[b]=__hip_atomic_load(prog+h*4+b,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
      bool ready=true;
#pragma unroll
      for (int b=0;b<4;++b) ready&=v[b]>=(tag|(unsigned)need) & (v[b]>>32)==gen;
      if (__builtin_amdgcn_readfirstlane(ready)) break;
      __builtin_amdgcn_s_sleep(1);
    }
    // The y rows of other blocks were never read by this kernel before, so no stale line of them
    // is in this CU's caches; only the compiler must not move the loads above the wait.
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
  };
  auto oz=[] { int z; asm volatile("s_mov_b32 %0, 0" : "=s"(z)); return z; };
  auto yrow=[&](int rr) { return *reinterpret_cast<const float4*>(a.y+(base+rr)*128+lane*4); };
  auto zrow=[&](int rr) {
    return *reinterpret_cast<const float4*>(a.input.z+(size_t)rr*kGdnValueWidth+h*128+lane*4);
  };
  gam[threadIdx.x]=a.input.gamma[threadIdx.x];
#ifdef QWEN4_MODEL_TARGET
  if (a.input.suh_out)
#endif
  {
    // Every wave writes the same 128 values (no branch in the prologue: the branch made the kernel slower).
    __half t[4];
    LinScaleLane(a.input.suh_out+h*128,lane*4,t);
#pragma unroll
    for (int i=0;i<4;++i) hs[lane*4+i]=__half2float(t[i]);  // exact conversion
  }
  float4 zn,yn;
  const int stagger=4*((blockIdx.x^(blockIdx.x>>2))&3);
  auto load=[&](int r0) {
    const int rs=r0+sub;
#pragma unroll
    for (int tap=0;tap<4;++tap) {
      const int rr=rs-3+tap,p=a.input.pos0+rr;
      raw[tap]=rs>=R ? 0.f : rr>=0 ? a.input.qkv[(size_t)rr*kGdnQkvWidth+ch]
          : p>=0 ? a.input.hist[(size_t)(p&15)*kGdnQkvWidth+ch] : 0.f;
    }
  };
  auto conv=[&](int r0,int slot) {
    if (r0+sub>=R) return;
    float x=0.f;
#pragma unroll
    for (int i=0;i<4;++i) x+=cw[i]*raw[i];
    vx[slot][sub][lane]=Silu(x);
  };
  auto kl=[&](float (&kd)[32],int r) {
    const float* kp=kv+(kbase+r)*128+sub*32;
#if GDN_SCAN_GATE_CLANG24_RETUNE
    // A full scalar key spills gate addresses. Keep one 64-byte scalar load and use four
    // vector loads for the other half. The 144 VGPR ceiling keeps all 192 scan blocks resident.
    using Cf = const __attribute__((address_space(4))) float;
    const Cf* ks=reinterpret_cast<const Cf*>(reinterpret_cast<uintptr_t>(kp));
#pragma unroll
    for (int i=0;i<16;++i) kd[i]=ks[i];
    const float4* vec=reinterpret_cast<const float4*>(kp);
#pragma unroll
    for (int i=4;i<8;++i) {
      const float4 v=vec[i];
      kd[4*i]=v.x; kd[4*i+1]=v.y; kd[4*i+2]=v.z; kd[4*i+3]=v.w;
    }
#else
#pragma unroll
    for (int i=0;i<32;++i) kd[i]=kp[i];
#endif
  };
  auto ql=[&](float (&qd)[32],int r) {
    const float4* qp=reinterpret_cast<const float4*>(a.q+(kbase+r)*128+sub*32);
#pragma unroll
    for (int i=0;i<8;++i) { const float4 t=qp[i]; qd[4*i]=t.x; qd[4*i+1]=t.y; qd[4*i+2]=t.z; qd[4*i+3]=t.w; }
  };
  auto barrier=[] { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); };
  load(0); conv(0,0); load(4); kl(kb[0],0);
  float gn=R>(lane&3) ? a.g[base+(lane&3)] : 0.f, bn=R>(lane&3) ? a.beta[base+(lane&3)] : 0.f;
  __syncthreads();
  auto reset=[&] {  // the reset of a part start on the cold grid (uniform)
    if (scale!=1.f) {
#pragma unroll
      for (int i=0;i<32;++i) S[i]*=scale;
      scale=1.f;
    }
    anchor_row+=a.anchor;
  };
  auto step=[&](auto U,int r0,int slot,float dq,float bq) {
    constexpr int u=decltype(U)::value, P=u&1;
    const int r=r0+u;
    const float decay=GdnQuadBroadcast<u>(dq), beta=GdnQuadBroadcast<u>(bq);
    if constexpr (!QDB) ql(qb[0],r);
    float (&k)[32]=kb[P]; float (&q)[32]=qb[QDB ? P : 0];
    if (!GRID4 && r==anchor_row) reset();
    scale*=decay;
    if (scale<0x1p-20f) {
#pragma unroll
      for (int i=0;i<32;++i) S[i]*=scale;
      scale=1.f;
    }
    float m0=0,m1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) { m0+=S[i]*k[i];m1+=S[i+1]*k[i+1]; }
    reinterpret_cast<float*>(&memx[r&1][lane])[sub]=m0+m1;
    barrier();
    if (sub==0 && r>0) {
      // The store of row r-2 is one row old, so the release wait is short.
      if (u==0 && (r0&(kGdnGateGroup-1))==0) publish(r-1);
      const float4 t=yx[(r-1)&1][lane];
      a.y[(base+r-1)*128+j]=((t.x+t.y)+(t.z+t.w))*pscale;
    }
    if (u==0) { conv(r0+4,slot^1); load(r0+8); }
    const float4 m4=memx[r&1][lane];
    const float mem=(m4.x+m4.y)+(m4.z+m4.w), v=vx[slot][u][lane];
    const float delta=beta*(v-mem*scale), d=delta/scale;
#if GDN_SCAN_GATE_CLANG24_RETUNE
    if constexpr (u<3 && QDB) ql(qb[P^1],min(r+1,R-1)+oz());
#else
    int z;
    asm volatile("s_mov_b32 %0, 0" : "=s"(z) : "v"(d));
    kl(kb[P^1],min(r+1,R-1)+z);
    if constexpr (u<3 && QDB) ql(qb[P^1],min(r+1,R-1)+z);
#endif
    float y0=0,y1=0;
#pragma unroll
    for (int i=0;i<32;i+=2) {
      S[i]+=k[i]*d;S[i+1]+=k[i+1]*d;
      y0+=S[i]*q[i];y1+=S[i+1]*q[i+1];
#if GDN_SCAN_GATE_CLANG24_RETUNE
      // Keep y0 and y1 interleaved so clang 24 pairs them into v_dual_fmac_f32 instead of serializing each chain.
      asm volatile("" : "+v"(y0), "+v"(y1));
      // After eight pairs the scalar half of k is dead. Fetch the next key now so its
      // latency overlaps the remaining updates without two live scalar halves.
      if (i+2==16) {
        int z;
        asm volatile("s_mov_b32 %0, 0" : "=s"(z) : "v"(y0), "v"(y1));
        kl(kb[P^1],min(r+1,R-1)+z);
      }
#endif
    }
    reinterpret_cast<float*>(&yx[r&1][lane])[sub]=y0+y1;
    pscale=scale;
  };
#pragma unroll 1
  for (int r0=0;r0<R;r0+=4) {
    const int slot=(r0>>2)&1, rl=r0+(lane&3), rn=rl+4;
    const float dq=rl<R ? expf(gn) : 1.f, bq=rl<R ? bn : 0.f;
    gn=rn<R ? a.g[base+rn] : 0.f; bn=rn<R ? a.beta[base+rn] : 0.f;
    // Here both q buffers are free (fewest live VGPRs in the loop). z of the gate row loads one
    // 4-row block before the gate (DRAM latency).
    // Blocks gate at different 4-row blocks of a group (stagger), so the waves of a SIMD do not all
    // wait for gate latency at the same time.
    if (GRID4 && r0==anchor_row) reset();
    if (const int rs=r0-stagger+4; rs>=kGdnGateLag*kGdnGateGroup) {
      const int rr=(rs/kGdnGateGroup-kGdnGateLag)*kGdnGateGroup+hb*4+sub;
      // z, the wait and y one 4-row block before the gate (memory latency off the row chain).
      if ((rs&(kGdnGateGroup-1))==0 && !(PROBE&4)) {
        zn=zrow(rr+oz());
        if constexpr (!(PROBE&1)) wait(rr-hb*4-sub+kGdnGateGroup);
        yn=PROBE&2 ? zn : yrow(rr+oz());
      }
      if ((rs&(kGdnGateGroup-1))==4 && !(PROBE&4)) GdnGateRow<kSiluGate>(a,rr,h,yn,zn,gam+oz(),hs+oz());
    }
    if constexpr (QDB) ql(qb[0],r0);
    step(std::integral_constant<int,0>{},r0,slot,dq,bq);
    if (r0+1<R) step(std::integral_constant<int,1>{},r0,slot,dq,bq);
    if (r0+2<R) step(std::integral_constant<int,2>{},r0,slot,dq,bq);
    if (r0+3<R) step(std::integral_constant<int,3>{},r0,slot,dq,bq);
  }
  __syncthreads();
  if (sub==0 && R>0) {
    const float4 t=yx[(R-1)&1][lane];
    a.y[(base+R-1)*128+j]=((t.x+t.y)+(t.z+t.w))*pscale;
    publish(R);
  }
  const bool anchored=GdnEndsOnAnchor(a);
  if (anchored) {
#pragma unroll
    for (int i=0;i<32;++i) S[i]*=scale;
  }
  if constexpr (kGdnLaneOpaque)  // the state address again: 10.1 kept the lane term in a VGPR across the loop
    dst=a.input.state+(size_t)h*128*128+(size_t)sub*32*128+(hb*32+((threadIdx.x+GdnLaneZero())&31));
#pragma unroll
  for (int i=0;i<32;++i) dst[i*128]=S[i];
  if (a.anchor && (blockIdx.x&3)==0 && threadIdx.x==0) a.carry[h]=anchored ? 1.f : scale;
  // The groups the loop did not gate: it gated groups 0 .. (R-1-stagger)/16-3.
  const int done=max(0,(R-1-stagger)/kGdnGateGroup-(kGdnGateLag-1));
  wait(R);
  for (int rr=done*kGdnGateGroup+hb*4+sub;rr<R;rr+=kGdnGateGroup) GdnGateRow<kSiluGate>(a,rr,h,yrow(rr),zrow(rr),gam,hs);
}

// vscan: the v conv in the scan, the only lazy path since train 20. Same values bit for bit as
// the older lanes path, which bench/kernels/prefill_gdn_lanes.h keeps as the bench reference.
// sgpr=false keeps GdnScanLanesVKernel as the bench reference (bench/gdn_vscan.hip).

// halo > 0: GdnPrepEpi wrote the q/k rows of this part except the first 3 rows of each
// halo-row tile of the input GEMM; only those rows and g/beta are prepped here.
// The q/k (halo rows only when halo > 0), g and beta prep of the vscan path.
inline void LaunchGdnPrepQk(GdnPrefill a,hipStream_t stream,int halo) {
  // GdnPrepEpi parts are 2,048 rows: each part must start at a GEMM tile, so that rows 0..2 of
  // each part are halo rows (prepped here from the history).
  if (halo>0 && 2048%halo) {
    std::fprintf(stderr,"GDN prep epilogue: row tile %d does not divide the 2,048-row part\n",halo);
    std::abort();
  }
  if (halo>0) {
#ifndef GDN_PREP_EPI_BENCH_MUTANT
    // qk_rows: a piece of a part, whose halo rows the host prepped for the whole part (LaunchGdnPrepQkHalo).
    if (!a.qk_rows) {
      if (a.qk_fp16) GdnLanesPrepQkKernel<true><<<dim3(16,(a.input.R+halo-1)/halo),256,0,stream>>>(a,halo,0);
      else GdnLanesPrepQkKernel<false><<<dim3(16,(a.input.R+halo-1)/halo),256,0,stream>>>(a,halo,0);
    }
#endif  // the bench mutant drops the halo rows: the check must fail
    GdnLanesPrepQkKernel<false><<<dim3(1,a.chunks*64/kGdnPrepRows),256,0,stream>>>(a,kGdnPrepRows,16);
  } else {
    RequireGdnDenseQk(a);
    if (a.qk_fp16) GdnLanesPrepQkKernel<true><<<dim3(16+1,a.chunks*64/kGdnPrepRows),256,0,stream>>>(a);
    else GdnLanesPrepQkKernel<false><<<dim3(16+1,a.chunks*64/kGdnPrepRows),256,0,stream>>>(a);
  }
}

// the halo q/k rows of a whole GdnPrepEpi part (`a` holds the part), before its scan runs as
// pieces with qk_rows. The rows are those that LaunchGdnPrepQk preps for the part, from the history at its start.
#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnPrepQkHalo(GdnPrefill a,hipStream_t stream,int halo) {
  ValidateGdnPrefill(a);
  if (halo<=0 || 2048%halo || a.qk_rows) {
    std::fprintf(stderr,"GDN prep epilogue: the halo of a part needs a row tile that divides 2,048\n");
    std::abort();
  }
  if (a.qk_fp16) {
    GdnLanesPrepQkKernel<true><<<dim3(16,(a.input.R+halo-1)/halo),256,0,stream>>>(a,halo,0);
    return;
  }
  GdnLanesPrepQkKernel<false><<<dim3(16,(a.input.R+halo-1)/halo),256,0,stream>>>(a,halo,0);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnLanes(GdnPrefill a,hipStream_t stream=nullptr,bool sgpr=true,int halo=0) {
  ValidateGdnPrefill(a);
  const bool eager=GdnEager();
  if (halo>0 && eager) {
    std::fprintf(stderr,"GDN prep epilogue needs the vscan path, not the eager scan\n"); std::abort();
  }
  if (!eager) {
    LaunchGdnPrepQk(a,stream,halo);
    if (sgpr) GdnScanSgprKernel<<<kGdnHeads*4,128,0,stream>>>(a,a.k);
    else GdnScanLanesVKernel<<<kGdnHeads*4,128,0,stream>>>(a);
    GdnLanesGateKernel<true><<<(a.input.R+7)/8*kGdnHeads,256,0,stream>>>(a);
    GdnPrefillHistoryKernel<<<kGdnQkvWidth/256,256,0,stream>>>(a);
    return;
  }
  RequireGdnDenseQk(a);
  a.anchor=0;  // the eager scan stores S_true (the engine materializes the lazy scale first)
  GdnLanesPrepKernel<<<dim3(kGdnKeyHeads+kGdnValueWidth/256,a.chunks*64),256,0,stream>>>(a);
  GdnScanLanesKernel<false><<<kGdnHeads*4,128,0,stream>>>(a);
  GdnLanesGateKernel<<<(a.input.R*kGdnHeads+7)/8,256,0,stream>>>(a);
  GdnPrefillHistoryKernel<<<kGdnQkvWidth/256,256,0,stream>>>(a);
}

// The fused scan and gate on the vscan path. prog: 4*kGdnHeads counters, zero at allocation;
// gen: a new nonzero value for each launch that shares prog.
// hipOccupancyMaxActiveBlocksPerMultiprocessor under-counts on gfx1151 (it says 9 blocks per WGP at 144
// VGPRs). The hardware rule (the compiler's occupancy remark): 1,536 VGPRs per SIMD lane in steps of 16,
// 4 SIMDs per WGP, and 128 KB LDS per WGP.
#ifndef MODULAR_BUILD
inline
#endif
bool GdnScanGateFits() {
  static const bool fits=[] {
    hipFuncAttributes f{};
    int device=0,wgps=0;
    hipFuncAttributes g{};
    if (hipFuncGetAttributes(&f,reinterpret_cast<const void*>(GdnScanGateKernel<>))!=hipSuccess) return false;
    if (hipFuncGetAttributes(&g,reinterpret_cast<const void*>(GdnScanGateKernel<0,false,false>))!=hipSuccess) return false;
    f.numRegs=std::max(f.numRegs,g.numRegs); f.sharedSizeBytes=std::max(f.sharedSizeBytes,g.sharedSizeBytes);
    if (hipGetDevice(&device)!=hipSuccess) return false;
    if (hipDeviceGetAttribute(&wgps,hipDeviceAttributeMultiprocessorCount,device)!=hipSuccess) return false;
    const int vgpr=(f.numRegs+15)/16*16, waves=std::min(16,1536/std::max(16,vgpr));
    const int blocks=std::min(4*waves/4,(int)((128<<10)/std::max<size_t>(1,f.sharedSizeBytes)));
    if (blocks*wgps<kGdnHeads*4)
      std::fprintf(stderr,"GDN scan gate: %d VGPRs, %d blocks per WGP x %d WGPs\n",f.numRegs,blocks,wgps);
    return blocks*wgps>=kGdnHeads*4;
  }();
  return fits;
}
#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnScanGate(GdnPrefill a,unsigned long long* prog,unsigned gen,hipStream_t stream=nullptr,int halo=0) {
  ValidateGdnPrefill(a);
  if (GdnEager() || !GdnScanGateFits()) {
    std::fprintf(stderr,"GDN scan gate needs the vscan path and resident blocks\n"); std::abort();
  }
  LaunchGdnPrepQk(a,stream,halo);
  const int first=a.anchor ? (a.anchor-a.input.pos0%a.anchor)%a.anchor : 0;  // GdnFirstAnchor
  if (a.anchor%4==0 && first%4==0) GdnScanGateKernel<><<<kGdnHeads*4,128,0,stream>>>(a,a.k,prog,gen);
  else GdnScanGateKernel<0,false,false><<<kGdnHeads*4,128,0,stream>>>(a,a.k,prog,gen);
  GdnPrefillHistoryKernel<<<kGdnQkvWidth/256,256,0,stream>>>(a);
}

// Fused Chunk-32 Wave32 FP16 WMMA WY/UT GDN prefill kernel (D=128, 2 blocks/head x 128 threads, 28,160 B LDS, SCRATCH=0).
// Keeps packed FP16 recurrent state S[128][64] resident in registers across the entire R-row part, runs K@S, K@K^T, Q@K^T,
// L10@U0, Q@S, A@U, and K_end^T@U on native gfx1151 16x16x16 WMMA tensor cores, uses a 1 MiB L2-resident 4-slot FP16 ring
// inside a.y for zero-DRAM-roundtrip lagged RMSNorm+gate+WHT128 directly into packed xh_out, and overlaps Q@K^T with FwdSub.
namespace detail_wy {
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int Swiz128(int row, int col) { return col ^ ((row & 7) << 3); }

__device__ __forceinline__ H16 SH2ToWmmaB(const uint32_t s[4], int half_w) {
  H16 b;
  uint32_t* bu = reinterpret_cast<uint32_t*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t my = s[i];
    const uint32_t pt = __shfl_xor(my, 16);
    const uint32_t ev = half_w ? pt : my;
    const uint32_t od = half_w ? my : pt;
    bu[2 * i]     = __builtin_amdgcn_perm(od, ev, 0x05040100u);
    bu[2 * i + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
  }
  return b;
}

__device__ __forceinline__ F8 SH2ToF8(const uint32_t s[4], float scale) {
  F8 f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(&s[i]);
    const float2 v = __half22float2(h2);
    f[2 * i]     = v.x * scale;
    f[2 * i + 1] = v.y * scale;
  }
  return f;
}

__device__ __forceinline__ void F8ToSH2(const F8& f, uint32_t s[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __half2 h2 = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
    s[i] = *reinterpret_cast<const uint32_t*>(&h2);
  }
}

__device__ __forceinline__ H16 LdKSwiz128(const __half* s_mat, int row, int k0) {
  H16 v;
  uint4* dst = reinterpret_cast<uint4*>(&v);
  dst[0] = *reinterpret_cast<const uint4*>(s_mat + row * 128 + Swiz128(row, k0));
  dst[1] = *reinterpret_cast<const uint4*>(s_mat + row * 128 + Swiz128(row, k0 + 8));
  return v;
}

__device__ __forceinline__ H16 LdStrided16(const __half* base, int row, int stride, int col0) {
  H16 v;
  uint4* dst = reinterpret_cast<uint4*>(&v);
  dst[0] = *reinterpret_cast<const uint4*>(base + row * stride + col0);
  dst[1] = *reinterpret_cast<const uint4*>(base + row * stride + col0 + 8);
  return v;
}
}  // namespace detail_wy

template <bool SiluGate = false, bool QkFp16 = false>
__global__ void __launch_bounds__(128, 4) GdnPrefillWyWmmaKernel(
    GdnPrefill a, unsigned long long* prog, unsigned gen) {
#if defined(__HIP_DEVICE_COMPILE__)
  using detail_wy::F8;
  using detail_wy::H16;
  using detail_wy::LdKSwiz128;
  using detail_wy::LdStrided16;
  using detail_wy::SH2ToF8;
  using detail_wy::SH2ToWmmaB;
  using detail_wy::F8ToSH2;
  using detail_wy::Swiz128;

  constexpr int BT = 32;
  constexpr int U_STR = 40;
  constexpr int LA_STR = 40;

#ifdef QWEN4_MODEL_TARGET
  // Qwen4 (32 heads, 64 blocks) achieves full 4 blk/WGP = 80 >= 64 occupancy with s_gam/s_hs/s_A in LDS
  // (28,160 B LDS, 0 SGPR spills on ROCm 10.2).
  __shared__ alignas(16) __half s_K[BT * 128];
  __shared__ alignas(16) __half s_Q[BT * 128];
  __shared__ alignas(16) __half s_UT[64 * U_STR];
  __shared__ alignas(16) __half s_L[BT * LA_STR];
  __shared__ alignas(16) __half s_A[BT * LA_STR];
  __shared__ float s_g[BT], s_eg[BT], s_beta[BT], s_end_sc[BT];
  __shared__ float s_gam[128], s_hs[128];
#else
  // Compact LDS (25,856 B <= 26,214 B) fits 5 resident blocks/WGP = 100 >= 96 blocks on Flash-Next (48 heads):
  // A(0,0) occupies s_L's unused upper-right quadrant (rows 0..15, cols 16..31), A(1,0..1) live in 16-row s_A1,
  // and gamma / suh_out read directly from L0/L1 constant cache inside gate_chunk.
  __shared__ alignas(16) __half s_K[BT * 128];
  __shared__ alignas(16) __half s_Q[BT * 128];
  __shared__ alignas(16) __half s_UT[64 * U_STR];
  __shared__ alignas(16) __half s_L[BT * LA_STR];
  __shared__ alignas(16) __half s_A1[16 * LA_STR];
  __shared__ float s_g[BT], s_eg[BT], s_beta[BT], s_end_sc[BT];
#endif

  const int R = a.input.R;
  if (R <= 0) return;

  const int h = blockIdx.x >> 1;
  const int vh = blockIdx.x & 1;
  const int v_blk = vh * 64;
  const int tid = threadIdx.x;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int col = lane & 15;
  const int half_w = lane >> 4;

  const size_t rows = (size_t)a.chunks * 64;
  const size_t base = (size_t)h * rows;
  const size_t kbase = (size_t)(h / kGdnVPerK) * (a.qk_rows ? a.qk_rows : rows);
  const float* q_head = a.q + kbase * 128;
  const float* k_head = a.k + kbase * 128;
  const __half* q_head_h = reinterpret_cast<const __half*>(a.q) + kbase * 128;
  const __half* k_head_h = reinterpret_cast<const __half*>(a.k) + kbase * 128;
  const float* g_head = a.g + base;
  const float* b_head = a.beta + base;
  const int v_ch_base = 2 * kGdnKeyHeads * 128 + h * 128 + v_blk;

  // 4-slot ring buffer inside a.y for head h (rows >= 64 -> >= 32 KiB per head == 4 * 32 * 128 halfs).
  __half* y_ring = reinterpret_cast<__half*>(a.y + base * 128);
#ifdef QWEN4_MODEL_TARGET
  s_gam[tid] = a.input.gamma[tid];
  if (a.input.suh_out) {
    __half t[4];
    LinScaleLane(a.input.suh_out + h * 128, lane * 4, t);
    if (w == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) s_hs[lane * 4 + i] = __half2float(t[i]);
    }
  }
#else
  const __half* hs_head = a.input.suh_out ? (a.input.suh_out + h * 128) : nullptr;
#endif

  float* state_h = a.input.state + (size_t)h * 128 * 128;
  const float init_scale = GdnLoadScale(a, h);
  // WY stores materialized state. Only the subsequent history kernel reads carry, so finish
  // its constant store here instead of keeping a 64-bit pointer live across every chunk.
  if (a.anchor && vh == 0 && tid == 0) a.carry[h] = 1.f;
  uint32_t S_h2[8][4];
  const int v_col = v_blk + w * 16 + col;
#pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f0 = state_h[(kt * 16 + half_w + 4 * i) * 128 + v_col] * init_scale;
      const float f1 = state_h[(kt * 16 + half_w + 4 * i + 2) * 128 + v_col] * init_scale;
      const __half2 h2 = __floats2half2_rn(f0, f1);
      S_h2[kt][i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
  }

  const unsigned long long tag = (unsigned long long)gen << 32;
  auto publish = [&](int done_chunks) {
    // Drain every wave's global_store_b16 to y_ring before tid == 0 publishes prog.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0) {
      __hip_atomic_store(prog + h * 2 + vh, tag | (unsigned)done_chunks, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  };
  auto wait_partner = [&](int need_chunks) {
    if (tid == 0) {
      const int partner = h * 2 + (vh ^ 1);
      for (;;) {
        const unsigned long long v = __hip_atomic_load(prog + partner, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if ((v >> 32) == gen && (unsigned)v >= (unsigned)need_chunks) break;
        __builtin_amdgcn_s_sleep(1);
      }
      __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }
    __syncthreads();
    // Invalidate GL0/GL1 on all waves before reading the partner's reused 4-slot y_ring lines.
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  };

  auto gate_chunk = [&](int gc) {
    const int gr0 = gc * BT;
    const __half* y_slot = y_ring + (size_t)(gc & 3) * (BT * 128);
    const int r_start = vh * (BT / 2) + w * 4;
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      const int rr = gr0 + r_start + i;
      if (rr < R) {
        const uint2 yu = *reinterpret_cast<const uint2*>(y_slot + (size_t)(r_start + i) * 128 + lane * 4);
        const __half* yh = reinterpret_cast<const __half*>(&yu);
        const float4 yv = make_float4(__half2float(yh[0]), __half2float(yh[1]), __half2float(yh[2]), __half2float(yh[3]));
        const float4 zv = *reinterpret_cast<const float4*>(a.input.z + (size_t)rr * kGdnValueWidth + h * 128 + lane * 4);
#ifdef QWEN4_MODEL_TARGET
        GdnGateRow<SiluGate>(a, rr, h, yv, zv, s_gam, s_hs);
#else
        GdnGateRow<SiluGate>(a, rr, h, yv, zv, a.input.gamma, hs_head);
#endif
      }
    }
  };

  __syncthreads();
  const int nchunks = (R + BT - 1) / BT;

  for (int c = 0; c < nchunks; ++c) {
    const int r0 = c * BT;
    const int clen = min(BT, R - r0);

    if (tid < BT) {
      const float gv = (tid < clen) ? g_head[r0 + tid] : 0.f;
      const float bv = (tid < clen) ? b_head[r0 + tid] : 0.f;
      float gsum = gv;
      for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up(gsum, off);
        if (lane >= off) gsum += up;
      }
      s_g[tid] = gsum;
      s_eg[tid] = expf(gsum);
      s_beta[tid] = bv;
    }

    // Coalesced float4 depthwise conv1d + SiLU on v into s_UT[v][t]
    {
      const int rg = tid >> 4;
      const int c4 = (tid & 15) * 4;
      const int ch0 = v_ch_base + c4;
      const int r_base = rg * 4;
      auto ld_qkv4 = [&](int rr) -> float4 {
        if (rr >= 0) return (rr < R) ? *reinterpret_cast<const float4*>(a.input.qkv + (size_t)rr * kGdnQkvWidth + ch0) : make_float4(0, 0, 0, 0);
        const int p = a.input.pos0 + rr;
        return (p >= 0) ? *reinterpret_cast<const float4*>(a.input.hist + (size_t)(p & 15) * kGdnQkvWidth + ch0) : make_float4(0, 0, 0, 0);
      };
      const float4 x0 = ld_qkv4(r0 + r_base - 3);
      const float4 x1 = ld_qkv4(r0 + r_base - 2);
      const float4 x2 = ld_qkv4(r0 + r_base - 1);
      const float4 x3 = ld_qkv4(r0 + r_base + 0);
      const float4 x4 = ld_qkv4(r0 + r_base + 1);
      const float4 x5 = ld_qkv4(r0 + r_base + 2);
      const float4 x6 = ld_qkv4(r0 + r_base + 3);
      const float4 cw0 = *reinterpret_cast<const float4*>(a.input.conv + (ch0 + 0) * 4);
      const float4 cw1 = *reinterpret_cast<const float4*>(a.input.conv + (ch0 + 1) * 4);
      const float4 cw2 = *reinterpret_cast<const float4*>(a.input.conv + (ch0 + 2) * 4);
      const float4 cw3 = *reinterpret_cast<const float4*>(a.input.conv + (ch0 + 3) * 4);
      auto store_col = [&](int m, float4 cw, float a0, float a1, float a2, float a3, float a4, float a5, float a6) {
        const float v0 = (r_base + 0 < clen) ? Silu(cw.x * a0 + cw.y * a1 + cw.z * a2 + cw.w * a3) : 0.f;
        const float v1 = (r_base + 1 < clen) ? Silu(cw.x * a1 + cw.y * a2 + cw.z * a3 + cw.w * a4) : 0.f;
        const float v2 = (r_base + 2 < clen) ? Silu(cw.x * a2 + cw.y * a3 + cw.z * a4 + cw.w * a5) : 0.f;
        const float v3 = (r_base + 3 < clen) ? Silu(cw.x * a3 + cw.y * a4 + cw.z * a5 + cw.w * a6) : 0.f;
        const __half2 h01 = __floats2half2_rn(v0, v1), h23 = __floats2half2_rn(v2, v3);
        uint2 u2;
        u2.x = *reinterpret_cast<const uint32_t*>(&h01);
        u2.y = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(s_UT + (c4 + m) * U_STR + r_base) = u2;
      };
      store_col(0, cw0, x0.x, x1.x, x2.x, x3.x, x4.x, x5.x, x6.x);
      store_col(1, cw1, x0.y, x1.y, x2.y, x3.y, x4.y, x5.y, x6.y);
      store_col(2, cw2, x0.z, x1.z, x2.z, x3.z, x4.z, x5.z, x6.z);
      store_col(3, cw3, x0.w, x1.w, x2.w, x3.w, x4.w, x5.w, x6.w);
    }

    const int l_row0 = tid >> 4;
    const int l_k0 = (tid & 15) * 8;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int r = l_row0 + p * 8;
      const bool valid = r < clen;
      if constexpr (QkFp16) {
        const uint4 kv = valid ? *reinterpret_cast<const uint4*>(k_head_h + (size_t)(r0 + r) * 128 + l_k0)
                               : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_K + r * 128 + Swiz128(r, l_k0)) = kv;
      } else {
        const float4 k0 = valid ? *reinterpret_cast<const float4*>(k_head + (size_t)(r0 + r) * 128 + l_k0) : make_float4(0, 0, 0, 0);
        const float4 k1 = valid ? *reinterpret_cast<const float4*>(k_head + (size_t)(r0 + r) * 128 + l_k0 + 4) : make_float4(0, 0, 0, 0);
        const __half2 kh[4] = {__floats2half2_rn(k0.x, k0.y), __floats2half2_rn(k0.z, k0.w),
                               __floats2half2_rn(k1.x, k1.y), __floats2half2_rn(k1.z, k1.w)};
        *reinterpret_cast<uint4*>(s_K + r * 128 + Swiz128(r, l_k0)) = *reinterpret_cast<const uint4*>(kh);
      }
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int r = l_row0 + p * 8;
      const bool valid = r < clen;
      if constexpr (QkFp16) {
        const uint4 qv = valid ? *reinterpret_cast<const uint4*>(q_head_h + (size_t)(r0 + r) * 128 + l_k0)
                               : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_Q + r * 128 + Swiz128(r, l_k0)) = qv;
      } else {
        const float4 q0 = valid ? *reinterpret_cast<const float4*>(q_head + (size_t)(r0 + r) * 128 + l_k0) : make_float4(0, 0, 0, 0);
        const float4 q1 = valid ? *reinterpret_cast<const float4*>(q_head + (size_t)(r0 + r) * 128 + l_k0 + 4) : make_float4(0, 0, 0, 0);
        const __half2 qh[4] = {__floats2half2_rn(q0.x, q0.y), __floats2half2_rn(q0.z, q0.w),
                               __floats2half2_rn(q1.x, q1.y), __floats2half2_rn(q1.z, q1.w)};
        *reinterpret_cast<uint4*>(s_Q + r * 128 + Swiz128(r, l_k0)) = *reinterpret_cast<const uint4*>(qh);
      }
    }
    __syncthreads();
    if (tid < BT) {
      const float g_end = s_g[clen - 1];
      s_end_sc[tid] = (tid < clen) ? expf(g_end - s_g[tid]) : 0.f;
    }

    // U0 = beta * (v - exp(g) * (K @ S)) in-place in s_UT
    {
      F8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
      F8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
      for (int kt = 0; kt < 8; ++kt) {
        const H16 sb = SH2ToWmmaB(S_h2[kt], half_w);
        const H16 ka0 = LdKSwiz128(s_K, col, kt * 16);
        const H16 ka1 = LdKSwiz128(s_K, 16 + col, kt * 16);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka0, sb, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka1, sb, acc1);
      }
      const int v_loc = w * 16 + col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r0i = half_w + 2 * i;
        const float v0 = __half2float(s_UT[v_loc * U_STR + r0i]);
        s_UT[v_loc * U_STR + r0i] = __float2half(s_beta[r0i] * (v0 - s_eg[r0i] * acc0[i]));

        const int r1i = 16 + r0i;
        const float v1 = __half2float(s_UT[v_loc * U_STR + r1i]);
        s_UT[v_loc * U_STR + r1i] = __float2half(s_beta[r1i] * (v1 - s_eg[r1i] * acc1[i]));
      }
    }

    // K@K^T (waves 0..2) + A(0,0) (wave 3)
    auto run_tile = [&](bool is_A, int tr, int tc) {
      F8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
      const __half* matA = is_A ? s_Q : s_K;
#pragma unroll 1
      for (int kt = 0; kt < 8; ++kt) {
        const H16 a_op = LdKSwiz128(matA, tr * 16 + col, kt * 16);
        const H16 b_op = LdKSwiz128(s_K, tc * 16 + col, kt * 16);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_op, b_op, acc);
      }
#ifdef QWEN4_MODEL_TARGET
      __half* dst = is_A ? s_A : s_L;
      const int c_abs = tc * 16 + col;
      const float gc = s_g[c_abs];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_abs = tr * 16 + half_w + 2 * i;
        float val = 0.f;
        if (is_A) {
          if (r_abs >= c_abs && r_abs < clen) val = acc[i] * expf(s_g[r_abs] - gc);
        } else {
          if (r_abs > c_abs && r_abs < clen) val = acc[i] * expf(s_g[r_abs] - gc) * s_beta[r_abs];
        }
        dst[r_abs * LA_STR + c_abs] = __float2half(val);
      }
#else
      __half* dst = (is_A && tr == 1) ? s_A1 : s_L;
      const int dst_r0 = (is_A && tr == 1) ? 0 : (tr * 16);
      const int dst_c0 = (is_A && tr == 0) ? 16 : (tc * 16);
      const int c_abs = tc * 16 + col;
      const float gc = s_g[c_abs];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r_loc = half_w + 2 * i;
        const int r_abs = tr * 16 + r_loc;
        float val = 0.f;
        if (is_A) {
          if (r_abs >= c_abs && r_abs < clen) val = acc[i] * expf(s_g[r_abs] - gc);
        } else {
          if (r_abs > c_abs && r_abs < clen) val = acc[i] * expf(s_g[r_abs] - gc) * s_beta[r_abs];
        }
        dst[(dst_r0 + r_loc) * LA_STR + dst_c0 + col] = __float2half(val);
      }
#endif
    };
    if (w == 0) run_tile(false, 0, 0);
    else if (w == 1) run_tile(false, 1, 0);
    else if (w == 2) run_tile(false, 1, 1);
    else run_tile(true, 0, 0);
    __syncthreads();

    // Blocked 16x16 forward-substitution overlapped with A(1,0) and A(1,1)
    {
      auto fwd16_w01 = [&](int t_off) {
        const int v_loc = w * 32 + lane;
        __half* u_row = s_UT + v_loc * U_STR + t_off;
        float u[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) u[t] = __half2float(u_row[t]);
#pragma unroll
        for (int t = 1; t < 16; ++t) {
          float sum = u[t];
          const __half* lt = s_L + (t_off + t) * LA_STR + t_off;
#pragma unroll
          for (int k = 0; k < t; ++k) sum -= __half2float(lt[k]) * u[k];
          u[t] = sum;
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) u_row[t] = __float2half(u[t]);
      };
      if (w < 2) fwd16_w01(0);
      else if (w == 2) run_tile(true, 1, 0);
      else run_tile(true, 1, 1);
      __syncthreads();

      {
        const H16 la = LdStrided16(s_L, 16 + col, LA_STR, 0);
        const H16 ub = LdStrided16(s_UT, w * 16 + col, U_STR, 0);
        F8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(la, ub, acc);
        const int v_loc = w * 16 + col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r1 = 16 + half_w + 2 * i;
          s_UT[v_loc * U_STR + r1] = __float2half(__half2float(s_UT[v_loc * U_STR + r1]) - acc[i]);
        }
      }
      __syncthreads();

      if (w < 2) fwd16_w01(16);
    }
    __syncthreads();

    // Y = exp(g) * (Q @ S) + A @ U -> 4-slot L2-resident y_ring
    {
      F8 y0 = {0, 0, 0, 0, 0, 0, 0, 0};
      F8 y1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 2
      for (int kt = 0; kt < 8; ++kt) {
        const H16 sb = SH2ToWmmaB(S_h2[kt], half_w);
        const H16 qa0 = LdKSwiz128(s_Q, col, kt * 16);
        const H16 qa1 = LdKSwiz128(s_Q, 16 + col, kt * 16);
        y0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa0, sb, y0);
        y1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa1, sb, y1);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        y0[i] *= s_eg[half_w + 2 * i];
        y1[i] *= s_eg[16 + half_w + 2 * i];
      }
      const H16 u0b = LdStrided16(s_UT, w * 16 + col, U_STR, 0);
      const H16 u1b = LdStrided16(s_UT, w * 16 + col, U_STR, 16);
#ifdef QWEN4_MODEL_TARGET
      const H16 a00 = LdStrided16(s_A, col, LA_STR, 0);
      const H16 a10 = LdStrided16(s_A, 16 + col, LA_STR, 0);
      const H16 a11 = LdStrided16(s_A, 16 + col, LA_STR, 16);
#else
      const H16 a00 = LdStrided16(s_L, col, LA_STR, 16);
      const H16 a10 = LdStrided16(s_A1, col, LA_STR, 0);
      const H16 a11 = LdStrided16(s_A1, col, LA_STR, 16);
#endif
      y0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a00, u0b, y0);
      y1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a10, u0b, y1);
      y1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a11, u1b, y1);

      __half* y_dst = y_ring + (size_t)(c & 3) * (BT * 128) + v_blk + w * 16 + col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r0i = half_w + 2 * i;
        if (r0i < clen) y_dst[r0i * 128] = __float2half(y0[i]);
        const int r1i = 16 + r0i;
        if (r1i < clen) y_dst[r1i * 128] = __float2half(y1[i]);
      }
    }
    publish(c + 1);

    // Transpose scaled K_end into s_Q and update register-resident S_h2 in-place
    {
      const int k_idx = tid;
      const int sw = (k_idx & 3) << 3;
#pragma unroll 1
      for (int blk = 0; blk < 32; blk += 8) {
        __half2 h2[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int t0i = blk + 2 * j, t1i = t0i + 1;
          const float f0 = __half2float(s_K[t0i * 128 + Swiz128(t0i, k_idx)]) * s_end_sc[t0i];
          const float f1 = __half2float(s_K[t1i * 128 + Swiz128(t1i, k_idx)]) * s_end_sc[t1i];
          h2[j] = __floats2half2_rn(f0, f1);
        }
        *reinterpret_cast<uint4*>(s_Q + k_idx * 32 + (blk ^ sw)) = *reinterpret_cast<const uint4*>(h2);
      }
    }
    __syncthreads();
    {
      const float end_decay = s_eg[clen - 1];
      const H16 u0b = LdStrided16(s_UT, w * 16 + col, U_STR, 0);
      const H16 u1b = LdStrided16(s_UT, w * 16 + col, U_STR, 16);
#pragma unroll 1
      for (int kt = 0; kt < 8; ++kt) {
        F8 acc = SH2ToF8(S_h2[kt], end_decay);
        const int k_row = kt * 16 + col;
        const int sw = (k_row & 3) << 3;
        H16 ka0, ka1;
        uint4* d0 = reinterpret_cast<uint4*>(&ka0);
        uint4* d1 = reinterpret_cast<uint4*>(&ka1);
        d0[0] = *reinterpret_cast<const uint4*>(s_Q + k_row * 32 + (0 ^ sw));
        d0[1] = *reinterpret_cast<const uint4*>(s_Q + k_row * 32 + (8 ^ sw));
        d1[0] = *reinterpret_cast<const uint4*>(s_Q + k_row * 32 + (16 ^ sw));
        d1[1] = *reinterpret_cast<const uint4*>(s_Q + k_row * 32 + (24 ^ sw));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka0, u0b, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka1, u1b, acc);
        F8ToSH2(acc, S_h2[kt]);
      }
    }

    // Lagged gate of chunk c-1 from L2-resident y_ring
    if (c > 0) {
      wait_partner(c);
      gate_chunk(c - 1);
    }
    __syncthreads();
  }

  if (nchunks > 0) {
    wait_partner(nchunks);
    gate_chunk(nchunks - 1);
  }

#pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const __half2 h2 = *reinterpret_cast<const __half2*>(&S_h2[kt][i]);
      const float2 v = __half22float2(h2);
      state_h[(kt * 16 + half_w + 4 * i) * 128 + v_col] = v.x;
      state_h[(kt * 16 + half_w + 4 * i + 2) * 128 + v_col] = v.y;
    }
  }
#endif
}

#ifndef MODULAR_BUILD
inline
#endif
bool GdnWyWmmaFits() {
  static const bool fits = [] {
    hipFuncAttributes f{};
    int device = 0, wgps = 0;
    if (hipFuncGetAttributes(&f, reinterpret_cast<const void*>(GdnPrefillWyWmmaKernel<false, false>)) != hipSuccess) return false;
    hipFuncAttributes fh{};
    if (hipFuncGetAttributes(&fh, reinterpret_cast<const void*>(GdnPrefillWyWmmaKernel<false, true>)) != hipSuccess) return false;
    f.numRegs = std::max(f.numRegs, fh.numRegs);
    f.sharedSizeBytes = std::max(f.sharedSizeBytes, fh.sharedSizeBytes);
    if (hipGetDevice(&device) != hipSuccess) return false;
    if (hipDeviceGetAttribute(&wgps, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess) return false;
    const int vgpr = (f.numRegs + 15) / 16 * 16;
    const int waves = std::min(16, 1536 / std::max(16, vgpr));
    const int blocks = std::min(4 * waves / 4, (int)((128 << 10) / std::max<size_t>(1, f.sharedSizeBytes)));
    return blocks * wgps >= kGdnHeads * 2;
  }();
  return fits;
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnWyWmma(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream = nullptr, int halo = 0) {
  ValidateGdnPrefill(a);
  if (GdnEager() || !GdnWyWmmaFits()) {
    std::fprintf(stderr, "GDN WY WMMA needs the vscan path and resident blocks\n");
    std::abort();
  }
  if (a.input.R <= 0) return;
  LaunchGdnPrepQk(a, stream, halo);
  if (a.qk_fp16) GdnPrefillWyWmmaKernel<false, true><<<kGdnHeads * 2, 128, 0, stream>>>(a, prog, gen);
  else GdnPrefillWyWmmaKernel<false, false><<<kGdnHeads * 2, 128, 0, stream>>>(a, prog, gen);
  GdnPrefillHistoryKernel<<<kGdnQkvWidth / 256, 256, 0, stream>>>(a);
}

// q/k/v/y/ut require kGdnHeads*ceil(R/64)*64*128 floats each, not one chunk.
inline void LaunchGdnPersistent(GdnPrefill a,hipStream_t stream=nullptr) {
  ValidateGdnPrefill(a);
  RequireGdnDenseQk(a);
  a.anchor=0;  // S_true in and out
  GdnPrefillPrepKernel<<<dim3(kGdnHeads,a.chunks*64),256,0,stream>>>(a);
  GdnPersistentColumnKernel<<<kGdnHeads,128,0,stream>>>(a);
  GdnPrefillGateKernel<<<dim3(kGdnHeads,a.input.R),256,0,stream>>>(a);
  GdnPrefillHistoryKernel<<<kGdnQkvWidth/256,256,0,stream>>>(a);
}

inline void LaunchGdnPrefill(GdnPrefill a, hipStream_t stream = nullptr) {
  ValidateGdnPrefill(a);
  RequireGdnDenseQk(a);
  a.anchor = 0;  // S_true in and out
  GdnPrefillPrepKernel<<<dim3(kGdnHeads, a.chunks * 64), 256, 0, stream>>>(a);
  GdnPrefillPrefixKernel<<<dim3(kGdnHeads, a.chunks), 128, 0, stream>>>(a);
  GdnPrefillGramKernel<<<dim3(4, a.chunks, kGdnHeads), 128, 0, stream>>>(a);
  GdnPrefillInverseKernel<<<dim3(kGdnHeads, a.chunks), 64, 0, stream>>>(a);
  GdnPrefillWyKernel<<<dim3(2, 4, kGdnHeads * a.chunks * 2), 128, 0, stream>>>(a);
  GdnPrefillEndKeysKernel<<<dim3(kGdnHeads, a.chunks), 128, 0, stream>>>(a);
  for (int c = 0; c < a.chunks; ++c) {
    GdnPrefillCarryKernel<<<dim3(2, 4, kGdnHeads), 128, 0, stream>>>(a, c);
    GdnPrefillOutputKernel<<<dim3(2, 4, kGdnHeads), 128, 0, stream>>>(a, c);
    GdnPrefillStateKernel<<<dim3(2, 8, kGdnHeads), 128, 0, stream>>>(a, c);
  }
  GdnPrefillGateKernel<<<dim3(kGdnHeads, a.input.R), 256, 0, stream>>>(a);
  GdnPrefillHistoryKernel<<<kGdnQkvWidth / 256, 256, 0, stream>>>(a);
}
__global__ void GdnCopyRawKernel(GdnPrefill full, const float* chunk, int start, int rows) {
  const int h = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
  if (i >= rows * 128) return;
  const size_t dst = ((size_t)h * full.chunks * 64 + start) * 128 + i;
  full.y[dst] = chunk[(size_t)h * 64 * 128 + i];
}

// Process each 64-row working set before the next one. This avoids streaming
// every prompt's Q/K/W/UT arrays through DRAM before the state scan starts.
#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnMicro(GdnPrefill a, float* chunk_y, bool save_raw = false,
                    hipStream_t stream = nullptr) {
  ValidateGdnPrefill(a);
  RequireGdnDenseQk(a);
  if (!chunk_y || (save_raw && (!a.y || a.y == chunk_y))) {
    std::fprintf(stderr, "GDN microchunks require a separate raw-output workspace\n");
    std::abort();
  }
  for (int start = 0; start < a.input.R; start += 64) {
    GdnPrefill small = a;
    const int rows = a.input.R - start < 64 ? a.input.R - start : 64;
    small.input.qkv += (size_t)start * kGdnQkvWidth;
    small.input.z += (size_t)start * kGdnValueWidth;
    if (small.input.x) small.input.x += (size_t)start * kHidden;
    small.input.xh_out += (size_t)start * kGdnValueWidth;
    small.input.pos0 += start;
    small.input.R = small.input.commit = rows;
    small.ab_logits += (size_t)start * (2 * kGdnHeads);
    small.chunks = 1;
    small.y = chunk_y;
    LaunchGdnPrefill(small, stream);
    if (save_raw) GdnCopyRawKernel<<<dim3((rows * 128 + 255) / 256, kGdnHeads), 256, 0, stream>>>(a, chunk_y, start, rows);
  }
}
#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnLanesGateMod(GdnPrefill a, bool silu_gate, bool head_runs, hipStream_t stream = nullptr) {
  if (a.input.R <= 0) return;
  if (head_runs) {
    const int blocks = (int)(((int64_t)a.input.R + 7) / 8 * kGdnHeads);
    if (silu_gate) GdnLanesSiluGateKernel<true><<<blocks, 256, 0, stream>>>(a);
    else GdnLanesGateKernel<true><<<blocks, 256, 0, stream>>>(a);
  } else {
    const int blocks = (int)(((int64_t)a.input.R * kGdnHeads + 7) / 8);
    if (silu_gate) GdnLanesSiluGateKernel<false><<<blocks, 256, 0, stream>>>(a);
    else GdnLanesGateKernel<false><<<blocks, 256, 0, stream>>>(a);
  }
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnPrefillGateMod(GdnPrefill a, bool silu_gate, hipStream_t stream = nullptr) {
  if (a.input.R <= 0) return;
  if (silu_gate) GdnPrefillSiluGateKernel<><<<dim3(kGdnHeads, a.input.R), 256, 0, stream>>>(a);
  else GdnPrefillGateKernel<<<dim3(kGdnHeads, a.input.R), 256, 0, stream>>>(a);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchGdnScanSiluGateMod(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream = nullptr) {
  if (a.input.R <= 0) return;
  const int first = a.anchor ? (a.anchor - a.input.pos0 % a.anchor) % a.anchor : 0;
  if (a.anchor % 4 == 0 && first % 4 == 0)
    GdnScanGateKernel<kGdnScanProbeSilu, false, true><<<kGdnHeads * 4, 128, 0, stream>>>(a, a.k, prog, gen);
  else
    GdnScanGateKernel<kGdnScanProbeSilu, false, false><<<kGdnHeads * 4, 128, 0, stream>>>(a, a.k, prog, gen);
}
#endif  // MODULAR_BUILD && !MODULAR_GDN_TU
}  // namespace crucible::prefill
