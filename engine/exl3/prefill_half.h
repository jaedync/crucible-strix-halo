// Half path of the fused dense prefill GEMM (prefill-gemm).
//
// PrefillGemmOutKernel decodes every EXL3 tile again for each 128-row item (64 times per 8,192-row
// launch), and the decode shares the SIMD with the WMMAs. Here GemmDecodeCopyKernel decodes each
// tile once per launch into its fp16 WMMA B operand (the bytes that GemmBFragment<true> builds from
// DecodeLane), and HalfGemmOutKernel, an fp16 GEMM with A and B staged in LDS, reads that copy.
// Every output keeps its WMMA chain (k blocks in ascending order, one WMMA per 16 k values, an
// fp32 accumulator from +0) and the fused epilogue of PrefillGemmOutKernel, so the results are
// bitwise equal (bench/gemm_out_next.hip checks every byte against the EXL3 kernel).
#pragma once
#include "exl3.h"
#include "front_order.h"
#include "prefill_items.h"
#include "kernels/exl3_gemm.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace crucible {

// The copy of one matrix: [k block a][output column o][16 k values] halves (the packed layout of
// the transposed weight), 512 bytes per tile.
__host__ __device__ inline size_t HalfCopyIndex(int a, int o, int O) { return ((size_t)a * O + o) * 16; }

// One wave per tile; tile t = a * NB + b, so consecutive waves write adjacent 512-byte runs.
// FRONT: the tiles are in the front order of split S (front_order.h).
template <int K, bool FRONT>
__global__ void __launch_bounds__(256) GemmDecodeCopyKernel(const uint32_t* __restrict__ tiles,
    __half* __restrict__ copy, int A, int NB, int S) {
  __shared__ uint32_t ws[8 * kGemmWaveWords];
  constexpr int T = TileDwords(K);
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const size_t t = (size_t)blockIdx.x * 8 + wave;
  if (t >= (size_t)A * NB) return;  // GemmBFragment syncs the wave only
  const int a = (int)(t / NB), b = (int)(t % NB);
  const size_t src = FRONT ? FrontTile(b, a, A, NB, S) : (size_t)b * A + a;
  const LaneWindow<K> win(lane);
  const uint32_t* p = tiles + src * T;
  const uint32_t w0 = p[win.d0], w1 = p[(win.d0 + 1) % T], w2 = K >= 5 ? p[(win.d0 + 2) % T] : 0;
  __half2 h[4];
  DecodeLane<K, kMulTrue16>(w0, w1, w2, win.shift, h);
  const GemmH16 bf = GemmBFragment<true>(h, ws + wave * kGemmWaveWords, lane);
  if (lane < 16) *reinterpret_cast<GemmH16*>(copy + HalfCopyIndex(a, b * 16 + lane, NB * 16)) = bf;
}

#if defined(MODULAR_BUILD) && !defined(MODULAR_PREFILL_LINEAR_TU)
void LaunchHalfCopy(int K, int S, const uint32_t* tiles, __half* copy, int I, int O);
#elif !defined(MODULAR_SKIP_SHARED_GLOBALS) || defined(MODULAR_PREFILL_LINEAR_TU)
// One matrix of a group: K3..6 (K3..8 on Qwen4), front split S (0: engine order).
#ifndef MODULAR_BUILD
inline
#endif
void LaunchHalfCopy(int K, int S, const uint32_t* tiles, __half* copy, int I, int O) {
  const int A = I / 16, NB = O / 16;
  const unsigned blocks = (unsigned)(((size_t)A * NB + 7) / 8);
  auto go = [&](auto kc) {
    constexpr int KK = decltype(kc)::value;
    if (S > 0) GemmDecodeCopyKernel<KK, true><<<blocks, 256>>>(tiles, copy, A, NB, S);
    else GemmDecodeCopyKernel<KK, false><<<blocks, 256>>>(tiles, copy, A, NB, 0);
  };
  if (K == 3) go(std::integral_constant<int, 3>{});
  else if (K == 4) go(std::integral_constant<int, 4>{});
  else if (K == 5) go(std::integral_constant<int, 5>{});
  else if (K == 6) go(std::integral_constant<int, 6>{});
#ifdef QWEN4_MODEL_TARGET
  else if (K == 7) go(std::integral_constant<int, 7>{});
  else if (K == 8) go(std::integral_constant<int, 8>{});
#endif
  else { std::fprintf(stderr, "internal error: half prefill GEMM copy with K%d\n", K); std::abort(); }
}
#endif  // MODULAR_BUILD / MODULAR_SKIP_SHARED_GLOBALS

struct HalfGemmJob {
  const __half* x;  // packed input [I/16][Xrows][16]
  const __half* w;  // decode copy [I/16][O][16]
  int I, O, M, Xrows;
};

// LDS plane: 128 rows (or columns) x 16 bytes (8 k values), plus a pad that moves the second plane
// of a k block to other banks.
constexpr int kHalfPlane = 128 * 16 + 64;    // bytes
constexpr int kHalfKBlock = 4 * kHalfPlane;  // A low, A high, B low, B high
constexpr int kHalfStagePad = 128 + 4;       // floats per staged output row
// k blocks per LDS stage. One beats two (bench/gemm_out_next.hip, 8,192 rows: GDN in 17.0 against
// 18.5 ms): the smaller LDS stages fit more blocks on a CU.
constexpr int kHalfKC = 1;
// Qwen4 output projections reuse the packed input across all columns of
// one row block. Wider groups reuse the weights across multiple row blocks.
constexpr int HalfGroupFor(int columns) {
#ifdef QWEN4_MODEL_TARGET
  if (columns == kHidden) return 1;
  if (columns == kGdnQkvWidth + kGdnValueWidth || columns == kQsaQWidth + 2 * kQsaKvWidth + kQsaIdxWidth) return 8;
#endif
  return columns > 4096 ? 16 : 8;
}

// Smaller launches keep the EXL3 kernels: the copy costs a fixed decode pass per launch.
constexpr int kHalfMinRows = kPrefillHalfMinRows;

// Main loop and epilogue options (prefill-dense; bench
// bench/prefill_dense_gemm.hip, 8,192 rows at the 100 W limit, against the trunk kernel: GDN input
// 19.2 to 18.2 ms, QSA input 15.8 to 15.2 ms, output projection 7.6 to 7.2 ms; every byte equal).
// kHalfDepth: register sets of the global prefetch. With 2, the loads of stage c + 2 go out in stage
// c, so they have two stages of WMMAs to arrive before their LDS stores (240 VGPRs, 6 waves per SIMD).
// kHalfEpi 0: the epilogue of PrefillGemmOutKernel as written; 1: the same with DPP lane moves for the
// output transform (Wht128Dpp, the same arithmetic and bits).
// kHalfPut: where the LDS stores of the next stage go in a stage (HalfGemmOutBody, PP; 1 is 0.5 to
// 1% faster than 0).
// Slower, not kept: a third LDS stage (15 to 20%: fewer blocks fit on a WGP) and 256-row blocks of 8
// waves (2 to 4%).
// Clang 24 drains both global prefetch sets at the loop edge. One set and a split B
// fetch leave room for another wave without changing the order of any WMMA chain.
#if defined(__clang_major__) && __clang_major__ >= 24
constexpr int kHalfDepth = 1;
#else
constexpr int kHalfDepth = 2;
#endif
constexpr int kHalfEpi = 1, kHalfPut = 1;

// 128 rows x 128 columns per block, 4 waves in a 2 x 2 grid; wave (wr, wc) owns rows m0 + 64 wr
// (4 row tiles) and columns b0 * 16 + 64 wc (4 column tiles). One k block (16 k values) per LDS
// stage, two stages, one barrier per stage. Every output keeps its WMMA chain: k blocks in
// ascending order, one WMMA per 16 k values, an fp32 accumulator from +0; DG and EP change only
// when the loads run and how the lanes move data. EPI (at most one): as PrefillGemmOutKernel's.
template <int DG, int EP, int PP, bool F16_OUT = false, int LORA_MODE = 0, class... EPI>
__device__ __forceinline__ void HalfGemmOutBody(const LinJob* __restrict__ lin,
    const HalfGemmJob* __restrict__ jobs, const Exl3GemmItem* __restrict__ items, int n,
    const float* __restrict__ lora_mid, const void* __restrict__ lora_b_t, int lora_rank, EPI... epi) {
  static_assert(sizeof...(EPI) <= 1 && (!F16_OUT || sizeof...(EPI) == 0));
  static_assert(LORA_MODE >= 0 && LORA_MODE <= 2 && (LORA_MODE == 0 || (!F16_OUT && sizeof...(EPI) == 0)));
  static_assert((DG == 1 || DG == 2) && (EP == 0 || EP == 1) && (PP == 0 || PP == 1));
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr int kStage = kHalfKBlock;
  static_assert(2 * kStage >= 2 * 16 * kHalfStagePad * 4, "the epilogue stage reuses the GEMM stages");
  __shared__ __attribute__((aligned(16))) char lds[2 * kStage];
  if ((int)blockIdx.x >= n) return;
  const Exl3GemmItem it = items[blockIdx.x];
  const HalfGemmJob j = jobs[it.job];
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5), wr = wave >> 1, wc = wave & 1;
  const int A = j.I / 16, c0 = it.b0 * 16;
  // Global loads: per k block, the A run (128 rows x 32 B) and the B run (128 columns x 32 B) are
  // 256 chunks of 16 bytes each; thread t moves chunks t and t + 128 of both.
  const uint32_t xbytes = (uint32_t)j.Xrows * j.I * 2;
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.x), xbytes);
  const auto wrs = StreamRsrc(reinterpret_cast<const uint32_t*>(j.w), (uint32_t)((size_t)j.O * j.I * 2));
  uint32_t xo[2], wo[2], lo[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int chunk = tid + q * 128, row = chunk >> 1, half = chunk & 1;
    xo[q] = it.m0 + row < j.M ? (uint32_t)(it.m0 + row) * 32 + half * 16 : xbytes;
    wo[q] = (uint32_t)(c0 + row) * 32 + half * 16;
    lo[q] = half * kHalfPlane + row * 16;
  }
  const uint32_t astep = (uint32_t)j.Xrows * 32, bstep = (uint32_t)j.O * 32;
  U4 g[DG][4];
  // Stage t's k block goes through register set t % DG (S below, a constant: a register array takes
  // only constant indices). Past the last k block the raw buffer loads return 0 (the range check
  // covers the k offset in the lane offset), and those stages are never read.
  auto fetch = [&](int t, auto S) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      g[S][q] = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo[q] + t * astep, 0, 0);
      g[S][2 + q] = __builtin_amdgcn_raw_buffer_load_b128(wrs, wo[q] + t * bstep, 0, 0);
    }
  };
  auto put = [&](int t, auto S) {
    char* base = lds + (t & 1) * kStage;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      *reinterpret_cast<U4*>(base + lo[q]) = g[S][q];
      *reinterpret_cast<U4*>(base + 2 * kHalfPlane + lo[q]) = g[S][2 + q];
    }
  };
  using S0 = std::integral_constant<int, 0>;
  using S1 = std::integral_constant<int, DG - 1>;
  GemmF8 acc[4][4];
#pragma unroll
  for (int n4 = 0; n4 < 4; ++n4)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[n4][r] = GemmF8{};
  const int ar = wr * 64 + (lane & 15), bc = wc * 64 + (lane & 15);
  // Prologue: stage 0 in LDS, stage 1 in flight with DG 2.
  constexpr bool split_b = DG == 1 && kHalfDepth == 1;
  fetch(0, S0{});
  if constexpr (split_b) __builtin_amdgcn_sched_barrier(0);
  put(0, S0{});
  if constexpr (DG == 2) fetch(1, S1{});
  GemmGroupSync();
  // Stage c; S = c % DG.
  auto step = [&](int c, auto S) {
    constexpr int o = DG == 2 ? 1 - decltype(S)::value : 0;
    fetch(c + DG, S);  // set (c + DG) % DG = S
    if constexpr (split_b) __builtin_amdgcn_sched_barrier(0);
    const char* base = lds + (c & 1) * kStage;
    GemmH16 af[4], bf[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      auto* p = reinterpret_cast<U4*>(&af[r]);
      p[0] = *reinterpret_cast<const U4*>(base + (ar + r * 16) * 16);
      p[1] = *reinterpret_cast<const U4*>(base + kHalfPlane + (ar + r * 16) * 16);
    }
    auto load_b = [&](int n4) {
      auto* p = reinterpret_cast<U4*>(&bf[n4]);
      p[0] = *reinterpret_cast<const U4*>(base + 2 * kHalfPlane + (bc + n4 * 16) * 16);
      p[1] = *reinterpret_cast<const U4*>(base + 3 * kHalfPlane + (bc + n4 * 16) * 16);
    };
#pragma unroll
    for (int n4 = 0; n4 < (split_b ? 2 : 4); ++n4) load_b(n4);
    // PP 0: the stores of stage c + 1 go after every WMMA of stage c (they wait for the prefetch,
    // vmcnt). PP 1: they go after the first 8 WMMAs, so they finish before the barrier. Stage c + 1's
    // LDS stage is the stage of c - 1, which every wave left before the last barrier.
#pragma unroll
    for (int n4 = 0; n4 < 4; ++n4) {
      if (split_b && n4 == 1) {
        // Reuse the first fragment's registers while the second fragment feeds the next four WMMAs.
        __builtin_amdgcn_sched_barrier(0);
        load_b(2);
        load_b(3);
      }
      if (PP == 1 && n4 == 2) {
        __builtin_amdgcn_sched_barrier(0);
        put(c + 1, std::integral_constant<int, o>{});  // set (c + 1) % DG
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[n4][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[r], bf[n4], acc[n4][r]);
    }
    // One k block of fragments live at a time (the next block's LDS reads would need 64 more
    // VGPRs next to the 128 accumulators and the global prefetch).
    asm volatile("" ::: "memory");
    if constexpr (PP == 0) {
      __builtin_amdgcn_sched_barrier(0);
      put(c + 1, std::integral_constant<int, o>{});  // set (c + 1) % DG
    }
    GemmGroupSync();  // LDS only: __syncthreads would also invalidate the L0 cache each stage
  };
  for (int c = 0; c < A; c += DG) {
    step(c, S0{});
    if constexpr (DG == 2) if (c + 1 < A) step(c + 1, S1{});
  }
  __syncthreads();
  // Load by value after the GEMM loop so clang 24 keeps L out of the loop's SGPR live range and does not reload L across L.dst stores.
  const LinJob L = lin[it.job];
  // Epilogue of PrefillGemmOutKernel on whole 128-column rows: row tile rt of both row halves goes
  // to two 16-row stages, then each wave transforms 8 of the 32 staged rows.
  float* stage = reinterpret_cast<float*>(lds);
  const int c = c0 + lane * 4;
  float svh[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) svh[i] = __half2float(L.svh[c + i]);
  if constexpr (sizeof...(EPI) == 1) {
    if ((epi.StreamQk(L.dst, c0) && ...)) {
      // Streaming GDN q/k epilogue: transform 16 rows at a time in-place inside stage[0..15],
      // keep a double-buffered 3-row carry and conv weights in LDS (preserving 240 VGPRs / 6 waves per SIMD),
      // compute conv1d+SiLU+L2-norm directly from LDS into pf_gdn_.q/k, and store only halo/history boundary rows.
      static_assert(2 * kStage >= (16 * kHalfStagePad + 2 * 3 * 128 + 4 * 128) * 4,
                    "streaming GDN q/k epilogue must fit inside existing GEMM LDS");
      float* const carry = stage + 16 * kHalfStagePad;
      float* const cw_lds = carry + 2 * 3 * 128;
      const float4 cwt = *reinterpret_cast<const float4*>((epi.conv, ...) + (c0 + tid) * 4);
      cw_lds[0 * 128 + tid] = cwt.x;
      cw_lds[1 * 128 + tid] = cwt.y;
      cw_lds[2 * 128 + tid] = cwt.z;
      cw_lds[3 * 128 + tid] = cwt.w;
      const bool skip_raw = (epi.skip_qk_store && ...);
      const int epi_R = (epi.R, ...);
      const int epi_cut = (epi.cut, ...);
      auto run_half = [&](auto wh_c) {
        constexpr int wh = decltype(wh_c)::value;
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
          const int t = wh * 4 + rt;
          const int r_base = it.m0 + t * 16;
          if (r_base >= j.M) break;
          if (t > 0) __syncthreads();
          if (wr == wh) {
#pragma unroll
            for (int n4 = 0; n4 < 4; ++n4)
#pragma unroll
              for (int z = 0; z < 8; ++z)
                stage[(2 * z + (lane >> 4)) * kHalfStagePad + wc * 64 + n4 * 16 + (lane & 15)] = acc[n4][rt][z];
          }
          __syncthreads();
          float* const carry_next = carry + ((t + 1) & 1) * 3 * 128;
#pragma unroll 1
          for (int h = 0; h < 4; ++h) {
            const int lr = wave * 4 + h;
            const int row = r_base + lr;
            if (row >= j.M) continue;  // wave-uniform: Wht128Dpp needs full waves
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = 0.f + stage[lr * kHalfStagePad + lane * 4 + i];
            if constexpr (EP == 1) Wht128Dpp(v);
            else Wht128(v);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= kHadNorm * svh[i];
            const float4 v4 = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(stage + lr * kHalfStagePad + lane * 4) = v4;
            if (lr >= 13) *reinterpret_cast<float4*>(carry_next + (lr - 13) * 128 + lane * 4) = v4;
            if (!skip_raw || GdnNeedRawQkStore(it.m0, row, epi_R, epi_cut)) {
              float* d = L.dst + (size_t)row * L.ldd + c;
#pragma unroll
              for (int i = 0; i < 4; ++i) d[i] = v[i];
            }
          }
          __syncthreads();
          const float* const carry_cur = carry + (t & 1) * 3 * 128;
          const float4 cw0 = *reinterpret_cast<const float4*>(cw_lds + 0 * 128 + lane * 4);
          const float4 cw1 = *reinterpret_cast<const float4*>(cw_lds + 1 * 128 + lane * 4);
          const float4 cw2 = *reinterpret_cast<const float4*>(cw_lds + 2 * 128 + lane * 4);
          const float4 cw3 = *reinterpret_cast<const float4*>(cw_lds + 3 * 128 + lane * 4);
#pragma unroll 1
          for (int h = 0; h < 4; ++h) {
            const int lr = wave * 4 + h;
            const int row = r_base + lr;
            if (row >= j.M || (t == 0 && lr < 3)) continue;  // wave-uniform
            float4 raw[4];
#pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
              const int src_lr = lr - 3 + tap;
              const float* src_ptr = src_lr < 0 ? (carry_cur + (src_lr + 3) * 128 + lane * 4)
                                                : (stage + src_lr * kHalfStagePad + lane * 4);
              raw[tap] = *reinterpret_cast<const float4*>(src_ptr);
            }
            float x[4] = {0.f, 0.f, 0.f, 0.f};
            x[0] += cw0.x * raw[0].x; x[1] += cw0.y * raw[0].y; x[2] += cw0.z * raw[0].z; x[3] += cw0.w * raw[0].w;
            x[0] += cw1.x * raw[1].x; x[1] += cw1.y * raw[1].y; x[2] += cw1.z * raw[1].z; x[3] += cw1.w * raw[1].w;
            x[0] += cw2.x * raw[2].x; x[1] += cw2.y * raw[2].y; x[2] += cw2.z * raw[2].z; x[3] += cw2.w * raw[2].w;
            x[0] += cw3.x * raw[3].x; x[1] += cw3.y * raw[3].y; x[2] += cw3.z * raw[3].z; x[3] += cw3.w * raw[3].w;
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = Silu(x[i]);
            (epi.StoreQkNormRow(row, c0, lane, x), ...);
          }
        }
      };
      run_half(std::integral_constant<int, 0>{});
      run_half(std::integral_constant<int, 1>{});
      return;
    }
  }
#pragma unroll
  for (int rt = 0; rt < 4; ++rt) {
    if (rt > 0) __syncthreads();  // the readers of the last stage are done
#pragma unroll
    for (int n4 = 0; n4 < 4; ++n4)
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[(wr * 16 + 2 * z + (lane >> 4)) * kHalfStagePad + wc * 64 + n4 * 16 + (lane & 15)] = acc[n4][rt][z];
    __syncthreads();
    if constexpr (LORA_MODE != 0) {
      const int lr0 = wave * 8;
      const int row_base = __builtin_amdgcn_readfirstlane(it.m0 + (lr0 >> 4) * 64 + rt * 16 + (lr0 & 15));
      const bool mid_vec4 = ((lora_rank & 3) == 0) && ((reinterpret_cast<uintptr_t>(lora_mid) & 15u) == 0u);
      auto load_b4 = [&](int k) -> float4 {
        const size_t off = static_cast<size_t>(k) * static_cast<size_t>(j.O) + static_cast<size_t>(c);
        if constexpr (LORA_MODE == 2) {
          const uint2 bw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(lora_b_t) + off);
          return make_float4(Bf16(static_cast<uint16_t>(bw.x & 0xFFFFu)), Bf16(static_cast<uint16_t>(bw.x >> 16)),
                             Bf16(static_cast<uint16_t>(bw.y & 0xFFFFu)), Bf16(static_cast<uint16_t>(bw.y >> 16)));
        } else {
          return *reinterpret_cast<const float4*>(static_cast<const float*>(lora_b_t) + off);
        }
      };
      auto store_row = [&](int row, const float vr[4]) {
        if (L.epi == kEpiStore) {
          float* d = L.dst + (size_t)row * L.ldd + c;
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] = vr[i];
        } else if (L.epi == kEpiResidualFp16) {
          uint16_t* base = reinterpret_cast<uint16_t*>(L.dst) + (size_t)row * (L.ldd ? L.ldd : kWide) + c;
#pragma unroll
          for (int s = 0; s < kStreams; ++s) {
            const float gs = L.aux[row * kStreams + s];
            Fp16ResidualAdd4(base + s * kHidden, vr, gs);
          }
        } else {
#pragma unroll
          for (int s = 0; s < kStreams; ++s) {
            const float gs = L.aux[row * kStreams + s];
            float* d = L.dst + (size_t)row * (L.ldd ? L.ldd : kWide) + s * kHidden + c;
#pragma unroll
            for (int i = 0; i < 4; ++i) d[i] += gs * vr[i];
          }
        }
      };
      // 4-row wave blocking (scalar s_load_b128 for wave-uniform mid, 4-deep B_T loads) with 0 scratch and 0 extra LDS.
#pragma unroll 1
      for (int g4 = 0; g4 < 2; ++g4) {
        const int r0 = __builtin_amdgcn_readfirstlane(row_base + g4 * 4);
        if (r0 >= j.M) break;
        if (r0 + 4 <= j.M) {
          float v[4][4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int lr = lr0 + g4 * 4 + q;
#pragma unroll
            for (int i = 0; i < 4; ++i) v[q][i] = 0.f + stage[lr * kHalfStagePad + lane * 4 + i];
            if constexpr (EP == 1) Wht128Dpp(v[q]);
            else Wht128(v[q]);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[q][i] *= kHadNorm * svh[i];
          }
          const float* __restrict__ const m0 = lora_mid + static_cast<size_t>(r0) * static_cast<size_t>(lora_rank);
          const float* __restrict__ const m1 = m0 + lora_rank;
          const float* __restrict__ const m2 = m0 + 2 * lora_rank;
          const float* __restrict__ const m3 = m0 + 3 * lora_rank;
          if (mid_vec4) {
#pragma unroll 1
            for (int k = 0; k < lora_rank; k += 4) {
              const float4 mv0 = *reinterpret_cast<const float4*>(m0 + k);
              const float4 mv1 = *reinterpret_cast<const float4*>(m1 + k);
              const float4 mv2 = *reinterpret_cast<const float4*>(m2 + k);
              const float4 mv3 = *reinterpret_cast<const float4*>(m3 + k);
              const float4 bw0 = load_b4(k + 0);
              const float4 bw1 = load_b4(k + 1);
              const float4 bw2 = load_b4(k + 2);
              const float4 bw3 = load_b4(k + 3);
              auto fma4 = [&](int q, float mv, float4 bw) {
                v[q][0] = __fmaf_rn(mv, bw.x, v[q][0]);
                v[q][1] = __fmaf_rn(mv, bw.y, v[q][1]);
                v[q][2] = __fmaf_rn(mv, bw.z, v[q][2]);
                v[q][3] = __fmaf_rn(mv, bw.w, v[q][3]);
              };
              fma4(0, mv0.x, bw0); fma4(1, mv1.x, bw0); fma4(2, mv2.x, bw0); fma4(3, mv3.x, bw0);
              fma4(0, mv0.y, bw1); fma4(1, mv1.y, bw1); fma4(2, mv2.y, bw1); fma4(3, mv3.y, bw1);
              fma4(0, mv0.z, bw2); fma4(1, mv1.z, bw2); fma4(2, mv2.z, bw2); fma4(3, mv3.z, bw2);
              fma4(0, mv0.w, bw3); fma4(1, mv1.w, bw3); fma4(2, mv2.w, bw3); fma4(3, mv3.w, bw3);
            }
          } else {
            for (int k = 0; k < lora_rank; ++k) {
              const float mv0 = m0[k], mv1 = m1[k], mv2 = m2[k], mv3 = m3[k];
              const float4 bw = load_b4(k);
              v[0][0] = __fmaf_rn(mv0, bw.x, v[0][0]); v[0][1] = __fmaf_rn(mv0, bw.y, v[0][1]);
              v[0][2] = __fmaf_rn(mv0, bw.z, v[0][2]); v[0][3] = __fmaf_rn(mv0, bw.w, v[0][3]);
              v[1][0] = __fmaf_rn(mv1, bw.x, v[1][0]); v[1][1] = __fmaf_rn(mv1, bw.y, v[1][1]);
              v[1][2] = __fmaf_rn(mv1, bw.z, v[1][2]); v[1][3] = __fmaf_rn(mv1, bw.w, v[1][3]);
              v[2][0] = __fmaf_rn(mv2, bw.x, v[2][0]); v[2][1] = __fmaf_rn(mv2, bw.y, v[2][1]);
              v[2][2] = __fmaf_rn(mv2, bw.z, v[2][2]); v[2][3] = __fmaf_rn(mv2, bw.w, v[2][3]);
              v[3][0] = __fmaf_rn(mv3, bw.x, v[3][0]); v[3][1] = __fmaf_rn(mv3, bw.y, v[3][1]);
              v[3][2] = __fmaf_rn(mv3, bw.z, v[3][2]); v[3][3] = __fmaf_rn(mv3, bw.w, v[3][3]);
            }
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) store_row(r0 + q, v[q]);
        } else {
          const int valid_rows = j.M - r0;
          float v[4][4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            if (q < valid_rows) {
              const int lr = lr0 + g4 * 4 + q;
#pragma unroll
              for (int i = 0; i < 4; ++i) v[q][i] = 0.f + stage[lr * kHalfStagePad + lane * 4 + i];
              if constexpr (EP == 1) Wht128Dpp(v[q]);
              else Wht128(v[q]);
#pragma unroll
              for (int i = 0; i < 4; ++i) v[q][i] *= kHadNorm * svh[i];
            }
          }
          const float* __restrict__ const m0 = lora_mid + static_cast<size_t>(r0) * static_cast<size_t>(lora_rank);
          for (int k = 0; k < lora_rank; ++k) {
            const float4 bw = load_b4(k);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              if (q < valid_rows) {
                const float mv = m0[static_cast<size_t>(q) * static_cast<size_t>(lora_rank) + k];
                v[q][0] = __fmaf_rn(mv, bw.x, v[q][0]);
                v[q][1] = __fmaf_rn(mv, bw.y, v[q][1]);
                v[q][2] = __fmaf_rn(mv, bw.z, v[q][2]);
                v[q][3] = __fmaf_rn(mv, bw.w, v[q][3]);
              }
            }
          }
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            if (q < valid_rows) store_row(r0 + q, v[q]);
          }
        }
      }
      continue;
    }
#if defined(__clang_major__) && __clang_major__ >= 24
    // Keep one copy of the output transform per row tile instead of eight.
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int h = 0; h < 8; ++h) {
      const int lr = wave * 8 + h, row = it.m0 + (lr >> 4) * 64 + rt * 16 + (lr & 15);
      if (row >= j.M) continue;  // wave-uniform: Wht128Dpp needs full waves
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = 0.f + stage[lr * kHalfStagePad + lane * 4 + i];
      if constexpr (EP == 1) Wht128Dpp(v);
      else Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= kHadNorm * svh[i];
      if constexpr (F16_OUT) {
        auto* d = reinterpret_cast<uint16_t*>(L.dst) + (size_t)row * L.ldd + c;
        *reinterpret_cast<uint2*>(d) = make_uint2(Fp16Pack2(v[0], v[1]), Fp16Pack2(v[2], v[3]));
      } else if (L.epi == kEpiStore) {
        float* d = L.dst + (size_t)row * L.ldd + c;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = v[i];
      }
      else if (L.epi == kEpiResidualFp16) {
        uint16_t* base = reinterpret_cast<uint16_t*>(L.dst) + (size_t)row * (L.ldd ? L.ldd : kWide) + c;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float gs = L.aux[row * kStreams + s];
          Fp16ResidualAdd4(base + s * kHidden, v, gs);
        }
      }
      else {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          const float gs = L.aux[row * kStreams + s];
          float* d = L.dst + (size_t)row * (L.ldd ? L.ldd : kWide) + s * kHidden + c;
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] += gs * v[i];
        }
      }
    }
  }
  if constexpr (sizeof...(EPI) == 1) {
    // StreamQk handled all q/k blocks above; non-q/k jobs return immediately in epi.Run.
  }
}

// The engine kernel (its name is in tools/devsplit_groups.tsv). KC: k blocks per LDS stage, only 1
// (two are slower: the larger stages fit fewer blocks on a CU).
template <int KC, class... EPI>
__global__ void __launch_bounds__(128) HalfGemmOutKernel(const LinJob* __restrict__ lin,
    const HalfGemmJob* __restrict__ jobs, const Exl3GemmItem* __restrict__ items, int n, EPI... epi) {
  static_assert(KC == 1);
  HalfGemmOutBody<kHalfDepth, kHalfEpi, kHalfPut, false, 0>(lin, jobs, items, n, nullptr, nullptr, 0, epi...);
}

// A separate entry point keeps the existing FP32 and streaming kernel signatures unchanged.
// The uint2 stores require an 8-byte aligned dst and an ldd divisible by four FP16 elements.
template <int KC>
__global__ void __launch_bounds__(128) HalfGemmOutF16Kernel(const LinJob* __restrict__ lin,
    const HalfGemmJob* __restrict__ jobs, const Exl3GemmItem* __restrict__ items, int n) {
  static_assert(KC == 1);
  HalfGemmOutBody<kHalfDepth, kHalfEpi, kHalfPut, true, 0>(lin, jobs, items, n, nullptr, nullptr, 0);
}

// Fused PEFT LoRA output epilogue (adds mid @ B_T in FP32 before the single HC residual RMW), eliminating
// the out-of-MALL 4-stream pf_h_fp16_ RMW pass while keeping HalfGemmOutKernel ISA untouched on stock models.
template <int KC, bool kBf16B>
__global__ void __launch_bounds__(128) HalfGemmOutLoraKernel(
    const LinJob* __restrict__ lin, const HalfGemmJob* __restrict__ jobs,
    const Exl3GemmItem* __restrict__ items, int n,
    const float* __restrict__ lora_mid, const void* __restrict__ lora_b_t, int lora_rank) {
  static_assert(KC == 1);
  HalfGemmOutBody<kHalfDepth, kHalfEpi, kHalfPut, false, kBf16B ? 2 : 1>(
      lin, jobs, items, n, lora_mid, lora_b_t, lora_rank);
}

#ifdef MODULAR_BUILD
void LaunchHalfGemmOutModular(const LinJob* lin, const HalfGemmJob* jobs, const Exl3GemmItem* items, int n);
void LaunchHalfGemmOutLoraModular(bool b_bf16, const LinJob* lin, const HalfGemmJob* jobs,
                                  const Exl3GemmItem* items, int n,
                                  const float* lora_mid, const void* lora_b_t, int lora_rank);
#endif
#ifdef MODULAR_PREFILL_LINEAR_TU
void LaunchHalfGemmOutModular(const LinJob* lin, const HalfGemmJob* jobs, const Exl3GemmItem* items, int n) {
  HalfGemmOutKernel<kHalfKC><<<n, 128>>>(lin, jobs, items, n);
}
void LaunchHalfGemmOutLoraModular(bool b_bf16, const LinJob* lin, const HalfGemmJob* jobs,
                                  const Exl3GemmItem* items, int n,
                                  const float* lora_mid, const void* lora_b_t, int lora_rank) {
  if (b_bf16) HalfGemmOutLoraKernel<kHalfKC, true><<<n, 128>>>(lin, jobs, items, n, lora_mid, lora_b_t, lora_rank);
  else HalfGemmOutLoraKernel<kHalfKC, false><<<n, 128>>>(lin, jobs, items, n, lora_mid, lora_b_t, lora_rank);
}
#endif

inline std::vector<Exl3GemmItem> HalfItems(const std::vector<HalfGemmJob>& jobs, int G) {
  std::vector<int> M, O;
  for (const auto& j : jobs) { M.push_back(j.M); O.push_back(j.O); }
  std::vector<Exl3GemmItem> v;
  for (const auto& it : PrefillHalfItemsOf(M.data(), O.data(), (int)jobs.size(), G)) v.push_back({it.job, 0, it.m0, it.b0});
  return v;
}

}  // namespace crucible
