#pragma once

#include "gpu_kda_kernels.h"

namespace crucible::glm5next {
#if defined(__HIP_DEVICE_COMPILE__)
namespace kda_tiles {
// Three 32-row diagonal operands precede three 16-row off-diagonal operands in the same LDS tile.
constexpr int kPanel = 16 * 64;
constexpr int kDiagQ = 2 * kPanel;
constexpr int kDiagRight = 4 * kPanel;
constexpr int kLowerK = 6 * kPanel;
constexpr int kLowerQ = 7 * kPanel;
constexpr int kLowerRight = 8 * kPanel;
using KdaU8 = uint16_t __attribute__((ext_vector_type(8)));
using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));

// Keep the result in the upper word so v_perm can pack two results. The low bits are not part of the result.
__device__ __forceinline__ uint32_t RneHi(float x) {
  const uint32_t bits = __float_as_uint(x);
  uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
  uint32_t quiet = bits | 0x00400000u;
  // Materialize both alternatives before the select. Avoid a change to EXEC for every conversion.
  asm volatile("" : "+v"(rounded), "+v"(quiet));
  return (bits & 0x7fffffffu) > 0x7f800000u ? quiet : rounded;
}
__device__ __forceinline__ uint16_t Rne(float x) { return static_cast<uint16_t>(RneHi(x) >> 16); }
__device__ __forceinline__ uint32_t Pack(float a, float b) {
  return __builtin_amdgcn_perm(RneHi(b), RneHi(a), 0x07060302u);
}
__device__ __forceinline__ int LaneId() {
  int t = static_cast<int>(threadIdx.x);
  asm volatile("" : "+v"(t));
  return t;
}
__device__ __forceinline__ float Lg(uint16_t x) { return static_cast<float>(x) * (-1.0f / 128.0f); }
__device__ __forceinline__ KdaU8 Read8(const uint16_t* p) { return *reinterpret_cast<const KdaU8*>(p); }
__device__ __forceinline__ void Write8(uint16_t* p, KdaU8 x) { *reinterpret_cast<KdaU8*>(p) = x; }
__device__ __forceinline__ F8 Mma(B16 a, B16 b, F8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
// Row stride is 64 or 128 BF16 values. Spread adjacent rows over the eight groups of four LDS banks.
__device__ __forceinline__ int Swiz(int r, int k) { return k ^ ((r & 7) << 3); }
__device__ __forceinline__ B16 Load(const uint16_t* row, int col) {
  B16 b;
  auto* p = reinterpret_cast<KdaU8*>(&b);
  p[0] = Read8(row + col);
  p[1] = Read8(row + (col ^ 8));
  return b;
}
__device__ __forceinline__ B16 Read64(const uint16_t* base, int row, int k) {
  return Load(base + row * 64, Swiz(row, k));
}
__device__ __forceinline__ B16 Read128(const uint16_t* base, int row, int k) {
  return Load(base + row * 128, Swiz(row, k));
}
__device__ __forceinline__ int EndIndex(int d, int t) {
  // At store time, consecutive lanes have d values that differ by eight. At read time they differ by one.
  const int r = d ^ (d >> 3);
  return r * 32 + (t ^ (((r >> 1) & 3) << 3));
}

// WMMA accumulators give each half-wave eight alternate rows. Build a duplicated fragment without LDS.
__device__ __forceinline__ B16 Expand(const uint32_t* p, int half) {
  B16 x;
  auto* w = reinterpret_cast<uint32_t*>(&x);
  const unsigned lo = half ? 0x01000504u : 0x05040100u;
  const unsigned hi = half ? 0x03020706u : 0x07060302u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int mine = static_cast<int>(p[i]);
    // Do not retain the four expanded pairs between the two state products in the split schedule.
    asm volatile("" : "+v"(mine));
    const int peer = __builtin_amdgcn_permlanex16(mine, mine, 0x76543210u, 0xfedcba98u, false, false);
    w[2 * i] = __builtin_amdgcn_perm(peer, mine, lo);
    w[2 * i + 1] = __builtin_amdgcn_perm(peer, mine, hi);
  }
  return x;
}

// Every lane solves one complete V column, with the same serial FP32 dependency as the original fwd16.
// Duplicate that work in the two half-waves to remove the transposed U array and the three block barriers.
__device__ __forceinline__ B16 Solve(const uint16_t* L, B16 w) {
  float u[16];
#pragma unroll
  for (int t = 0; t < 16; ++t) u[t] = KdaBf16ToF32(static_cast<uint16_t>(w[t]));
#pragma unroll
  for (int t = 1; t < 16; ++t) {
    float sum = u[t];
#pragma unroll
    for (int k = 0; k < t; ++k) sum = fmaf(-KdaBf16ToF32(L[t * 16 + k]), u[k], sum);
    u[t] = sum;
    // Limit prefetch of triangular L to four rows. Later rows need the preceding FP32 result.
    if ((t & 3) == 3) asm volatile("" : : "v"(sum) : "memory");
  }
  B16 out;
#pragma unroll
  for (int i = 0; i < 8; ++i) reinterpret_cast<uint32_t*>(&out)[i] = Pack(u[2 * i], u[2 * i + 1]);
  return out;
}

// Fill the diagonal operands and the two halves of the off-diagonal product in one pass over 64 channels.
__device__ __forceinline__ void Stage(uint16_t* tile, const uint16_t* lg, int c, int d, KdaU8 q, KdaU8 k) {
  const int r = c & 15;
  const bool first = c < 16;
  const KdaU8 here = Read8(lg + c * 128 + d);
  const KdaU8 anc = Read8(lg + 15 * 128 + d);
  const KdaU8 left = Read8(lg + (c & 16) * 128 + d);
  const KdaU8 right = Read8(lg + ((c & 16) + 15) * 128 + d);
  KdaU8 lk, lq, rk, ok, oq;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float g = Lg(here[j]);
    const float anchor = Lg(anc[j]);
    const float mid = 0.5f * (Lg(left[j]) + Lg(right[j]));
    const float pos = exp2f(g - mid);
    const float other = exp2f(first ? (anchor - g) : (g - anchor));
    const float qv = KdaBf16ToF32(q[j]), kv = KdaBf16ToF32(k[j]);
    lk[j] = Rne(kv * pos);
    lq[j] = Rne(qv * pos);
    rk[j] = Rne(kv * (1.0f / pos));
    ok[j] = Rne(kv * other);
    oq[j] = Rne(qv * other);
  }
  const int pos = r * 64 + Swiz(r, d & 63);
  const int diag = pos + (c & 16) * 64;
  Write8(tile + diag, lk);
  Write8(tile + kDiagQ + diag, lq);
  Write8(tile + kDiagRight + diag, rk);
  Write8(tile + (first ? kLowerRight : kLowerK) + pos, ok);
  if (!first) Write8(tile + kLowerQ + pos, oq);
}
}  // namespace kda_tiles
#endif

// One (NT=256) or two (NT=128) groups per head. Each wave owns all 128 state rows for 16 V columns.
// Keep retains Q and K through staging and expands each state fragment once. Otherwise, separate the K and
// Q products as in the original kernel. A final short chunk uses the original kernel on the resulting BF16 state.
template <int NT, bool Keep>
__global__ void __launch_bounds__(NT) Glm5NextKdaWyTilesKernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ log_decay, const float* __restrict__ beta, int T, int nh, float scale,
    uint16_t* __restrict__ state, __half* __restrict__ out) {
#if defined(__HIP_DEVICE_COMPILE__)
  using namespace kda_tiles;
  static_assert(NT == 128 || NT == 256);
  constexpr int P = 256 / NT;
  const int h = static_cast<int>(blockIdx.x) / P;
  const int vbase = (static_cast<int>(blockIdx.x) % P) * (NT / 2);
  const size_t stride = static_cast<size_t>(nh) * 128;
  uint16_t* const S = state + static_cast<size_t>(h) * 128 * 128;
  alignas(16) __shared__ uint16_t lg[4096];     // Q9.7 decay, then transposed K_end
  alignas(16) __shared__ uint16_t tile[9 * kPanel];   // 9 x 16 x 64 operands, then K_dec and Q_dec
  alignas(16) __shared__ uint16_t L[768];
  alignas(16) __shared__ uint16_t A[768];
  __shared__ float end[128];
  __shared__ float b[32];
  uint32_t packed[8][4];
  {
    const int t = LaneId();
    const int vc = vbase + (t >> 5) * 16 + (t & 15);
    const int half = (t >> 4) & 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int row = i * 16 + 4 * j + half;
        packed[i][j] = uint32_t(S[row * 128 + vc]) | (uint32_t(S[(row + 2) * 128 + vc]) << 16);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }
#pragma unroll 1
  for (int base = 0; base < T; base += 32) {
    const size_t head = static_cast<size_t>(base) * nh + h;
    const size_t off = head * 128;
    {
      const int d = LaneId();
      if (d < 128) {
        // The original ISA contracts the log2 conversion and addition. Complete the loads before this FMA chain.
        float acc = 0.0f;
#pragma unroll 1
        for (int j = 0; j < 32; j += 8) {
          float x[8];
#pragma unroll
          for (int z = 0; z < 8; ++z) x[z] = log_decay[off + (j + z) * stride + d];
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int z = 0; z < 8; ++z) {
            acc = fmaf(x[z], 1.4426950408889634f, acc);
            const float neg = fminf(511.99f, fmaxf(0.0f, -acc));
            lg[(j + z) * 128 + d] = static_cast<uint16_t>(neg * 128.0f + 0.5f);
          }
        }
        end[d] = exp2f(acc);
      }
      if (d < 32) b[d] = beta[head + static_cast<size_t>(d) * nh];
    }
    __syncthreads();

    KdaU8 cached_q[2 * P], cached_k[2 * P];
    {
      F8 diag = {}, lower = {};
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int t = LaneId();
        const int d = pass * 64 + (t & 7) * 8;
#pragma unroll
        for (int i = 0; i < P; ++i) {
          const int c = (t >> 3) + i * 16;
          const size_t pos = off + c * stride + d;
          const KdaU8 qv = Read8(q + pos), kv = Read8(k + pos);
          if constexpr (Keep) {
            cached_q[pass * P + i] = qv;
            cached_k[pass * P + i] = kv;
          }
          Stage(tile, lg, c, d, qv, kv);
          __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
        const int wave = t >> 5;
        const int col = t & 15;
        if (P == 2 || wave < 4) {
          const int row = (wave & 1) * 16 + col;
          const auto* lhs = tile + ((wave & 2) ? kDiagQ : 0);
#pragma unroll
          for (int kk = 0; kk < 64; kk += 16) {
            diag = Mma(Read64(lhs, row, kk), Read64(tile + kDiagRight, row, kk), diag);
          }
        }
        if (P == 2 || wave >= 4) {
          const auto* lhs = tile + ((wave & 2) ? kLowerQ : kLowerK);
#pragma unroll
          for (int kk = 0; kk < 32; kk += 16) {
            const int part = (wave & 1) * 32 + kk;
            lower = Mma(Read64(lhs, col, part), Read64(tile + kLowerRight, col, part), lower);
          }
        }
        __syncthreads();
      }
      const int t = LaneId();
      const int wave = t >> 5;
      const int col = t & 15;
      const int half = (t >> 4) & 1;
      const bool is_a = wave & 2;
      auto* dst = is_a ? A : L;
      // Reuse the operand tile once all waves have read the second pass.
      auto* red = reinterpret_cast<float*>(tile) + (is_a ? 256 : 0);
      if ((P == 2 || wave >= 4) && (wave & 1)) {
#pragma unroll
        for (int z = 0; z < 8; ++z) red[(half + 2 * z) * 16 + col] = lower[z];
      }
      if (P == 2 || wave < 4) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int row = half + 2 * z;
          const int r = (wave & 1) * 16 + row;
          const float val = is_a ? (col <= row ? diag[z] : 0.0f) : (col < row ? b[r] * diag[z] : 0.0f);
          dst[(wave & 1) * 512 + row * 16 + col] = Rne(val);
        }
      }
      __syncthreads();
      if ((P == 2 || wave >= 4) && !(wave & 1)) {
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int row = half + 2 * z;
          const float sum = lower[z] + red[row * 16 + col];
          dst[256 + row * 16 + col] = Rne(is_a ? sum : b[16 + row] * sum);
        }
      }
    }
    __syncthreads();

    // Reuse each exponential for both operands. Keep K_end in registers until every thread is done with lg.
    {
      const int t = LaneId();
      KdaU8 tail[2 * P];
#pragma unroll
      for (int i = 0; i < 2 * P; ++i) {
        const int d = (i / P) * 64 + (t & 7) * 8;
        const int c = (t >> 3) + (i % P) * 16;
        const size_t pos = off + c * stride + d;
        const KdaU8 kv = Keep ? cached_k[i] : Read8(k + pos);
        const KdaU8 qv = Keep ? cached_q[i] : Read8(q + pos);
        const KdaU8 here = Read8(lg + c * 128 + d);
        const KdaU8 last = Read8(lg + 31 * 128 + d);
        KdaU8 kd, qd, ke;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float g = Lg(here[j]);
          const float dec = exp2f(g);
          const float val = KdaBf16ToF32(kv[j]);
          kd[j] = Rne(val * dec);
          qd[j] = Rne(KdaBf16ToF32(qv[j]) * dec);
          ke[j] = Rne(val * exp2f(Lg(last[j]) - g));
        }
        const int at = c * 128 + Swiz(c, d);
        Write8(tile + at, kd);
        Write8(tile + 4096 + at, qd);
        tail[i] = ke;
        __builtin_amdgcn_sched_barrier(0);
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 2 * P; ++i) {
        const int d = (i / P) * 64 + (t & 7) * 8;
        const int c = (t >> 3) + (i % P) * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) lg[EndIndex(d + j, c)] = tail[i][j];
      }
    }
    __syncthreads();

    F8 y0 = {}, y1 = {};
    B16 u0, u1;
    {
      const int t = LaneId();
      const int half = (t >> 4) & 1;
      const int col = t & 15;
      const int vc = vbase + (t >> 5) * 16 + col;
      // Share a single base across the V loads. Recompute it later with a new, opaque lane for the stores.
      const uint16_t* vcol = v + off + half * stride + vc;
      uint16_t v0[8], v1[8];
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        v0[z] = vcol[(2 * z) * stride];
        v1[z] = vcol[(16 + 2 * z) * stride];
      }
      F8 w0 = {}, w1 = {};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const B16 s = Expand(packed[i], half);
        w0 = Mma(Read128(tile, col, i * 16), s, w0);
        w1 = Mma(Read128(tile, 16 + col, i * 16), s, w1);
        if constexpr (Keep) {
          y0 = Mma(Read128(tile + 4096, col, i * 16), s, y0);
          y1 = Mma(Read128(tile + 4096, 16 + col, i * 16), s, y1);
          // Do not sink the Q product past the K loop. That would keep 192 source VGPRs across it.
          asm volatile("" : : "v"(w0), "v"(w1), "v"(y0), "v"(y1) : "memory");
        } else {
          asm volatile("" : : "v"(w0), "v"(w1) : "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      uint32_t w[4];
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int row = half + 2 * z;
        w0[z] = b[row] * (KdaBf16ToF32(v0[z]) - w0[z]);
        w1[z] = b[16 + row] * (KdaBf16ToF32(v1[z]) - w1[z]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) w[i] = Pack(w0[2 * i], w0[2 * i + 1]);
      u0 = Solve(L, Expand(w, half));
      const F8 correction = Mma(Load(L + 256 + col * 16, 0), u0, F8{});
#pragma unroll
      for (int z = 0; z < 8; ++z) w1[z] = KdaBf16ToF32(Rne(w1[z])) - correction[z];
#pragma unroll
      for (int i = 0; i < 4; ++i) w[i] = Pack(w1[2 * i], w1[2 * i + 1]);
      u1 = Solve(L + 512, Expand(w, half));
    }
    {
      const int t = LaneId();
      const int half = (t >> 4) & 1;
      const int col = t & 15;
      if constexpr (!Keep) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const B16 s = Expand(packed[i], half);
          y0 = Mma(Read128(tile + 4096, col, i * 16), s, y0);
          y1 = Mma(Read128(tile + 4096, 16 + col, i * 16), s, y1);
          asm volatile("" : : "v"(y0), "v"(y1) : "memory");
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      y0 = Mma(Load(A + col * 16, 0), u0, y0);
      y1 = Mma(Load(A + 256 + col * 16, 0), u0, y1);
      y1 = Mma(Load(A + 512 + col * 16, 0), u1, y1);
      const int vc = vbase + (t >> 5) * 16 + col;
      __half* ycol = out + off + half * stride + vc;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        ycol[(2 * z) * stride] = __float2half_rn(crucible::ClampFp16Range(scale * y0[z]));
        ycol[(2 * z + 16) * stride] = __float2half_rn(crucible::ClampFp16Range(scale * y1[z]));
        if (z & 1) __builtin_amdgcn_sched_barrier(0);
      }
    }
    const int update_lane = LaneId();
    const int half = (update_lane >> 4) & 1;
    const int col = update_lane & 15;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      F8 acc;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t p = packed[i][j];
        const int row = i * 16 + 4 * j + half;
        acc[2 * j] = KdaBf16ToF32(static_cast<uint16_t>(p)) * end[row];
        acc[2 * j + 1] = KdaBf16ToF32(static_cast<uint16_t>(p >> 16)) * end[row + 2];
      }
      const int pos = EndIndex(i * 16 + col, 0);
      acc = Mma(Load(lg, pos), u0, acc);
      acc = Mma(Load(lg, pos ^ 16), u1, acc);
#pragma unroll
      for (int j = 0; j < 4; ++j) packed[i][j] = Pack(acc[2 * j], acc[2 * j + 1]);
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }
  {
    const int t = LaneId();
    const int vc = vbase + (t >> 5) * 16 + (t & 15);
    const int half = (t >> 4) & 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int row = i * 16 + 4 * j + half;
        S[row * 128 + vc] = static_cast<uint16_t>(packed[i][j]);
        S[(row + 2) * 128 + vc] = static_cast<uint16_t>(packed[i][j] >> 16);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
  }
#endif
}

template <int NT, bool Keep>
inline void LaunchKdaWyTiles(const uint16_t* q, const uint16_t* k, const uint16_t* v, const float* decay,
                             const float* beta, int T, int nh, float scale, uint16_t* state, __half* out,
                             hipStream_t stream) {
  const int full = T / 32 * 32;
  if (full) {
    hipLaunchKernelGGL((Glm5NextKdaWyTilesKernel<NT, Keep>), dim3(nh * (256 / NT)), dim3(NT), 0, stream,
                       q, k, v, decay, beta, full, nh, scale, state, out);
    HIP_OK(hipGetLastError());
  }
  if (full < T) {
    const size_t head = static_cast<size_t>(full) * nh;
    const size_t off = head * 128;
    hipLaunchKernelGGL(Glm5NextKdaPrefillWyWmmaBf16LowPKernel, dim3(2 * nh), dim3(128), 0, stream,
                       q + off, k + off, v + off, decay + off, beta + head, T - full, nh, scale, state, out + off);
    HIP_OK(hipGetLastError());
  }
}
}  // namespace crucible::glm5next
