// Zero-materialization flash attention for Inkling 2 prefill and verify (gfx1151 Wave32 WMMA, !NumericsExact).
// One workgroup holds BQ = 16 query rows of all G query heads that share one KV head, so each K/V tile is read
// once for G heads. Keys go in BN = 32 tiles. The kernel computes the relative bias in FP32 from the clipped,
// tau-scaled rel vector and rel_proj, so no [R, q_heads, rel_ext] bias table exists.
// Layout: every wave computes S^T = K Q^T and O^T = V^T P^T. A lane then owns one query row for the softmax,
// the alpha rescale and the sink fold; only one cross-lane exchange (lane ^ 16) is needed per step.
#pragma once

#include "../../exl3/kernels/exl3_gemm.h"
#include "../../gfx1151/common.h"
#include "gpu_kernels.h"
#include "gpu_state.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace crucible::inkling2 {

inline constexpr int kFlashBq = 16;
inline constexpr int kFlashBn = 32;
inline constexpr int kFlashHd = 128;

// Key range that one query tile can see. All values are absolute positions; the caller converts to int64.
struct FlashTileRange {
  int k_min, k_max;
};

#if defined(__HIPCC__)
__host__ __device__
#endif
inline FlashTileRange FlashKeyRange(int pos_min, int pos_max, int window, bool full) {
  const int lo = full ? 0 : (pos_min - window + 1 > 0 ? pos_min - window + 1 : 0);
  return {lo, pos_max};
}

// Index of the rel_proj column for (query row r, key row kk) in a tile that starts at query position pos_min
// and key position k0: dist = (pos_min + r) - (k0 + kk) = dlo + j, with dlo = pos_min - k0 - (BN - 1).
#if defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr int FlashBiasSlot(int r, int kk) { return r + (kFlashBn - 1) - kk; }

// Row offset of key position pk in the K/V source. int64 so 1M-token caches times kv_dim cannot overflow.
#if defined(__HIPCC__)
__host__ __device__
#endif
inline int64_t FlashKvRow(int pk, int pos0, int cap, bool full, bool staged, bool* from_chunk) {
  const bool chunk = staged && pk >= pos0;
  *from_chunk = chunk;
  return chunk ? int64_t(pk) - pos0 : full ? int64_t(pk) : int64_t(pk % cap);
}

template <bool Bf16>
__device__ __forceinline__ uint16_t FlashElem(float x) {
  if constexpr (Bf16) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);  // Round to nearest even. Inputs are finite.
    return uint16_t(u >> 16);
  } else {
    return __builtin_bit_cast(uint16_t, _Float16(x));
  }
}

template <bool Bf16>
__device__ __forceinline__ float FlashFloat(uint16_t e) {
  if constexpr (Bf16) return __uint_as_float(uint32_t(e) << 16);
  else return float(__builtin_bit_cast(_Float16, e));
}

// x = hi + lo with both parts in the WMMA element type. With BF16 the pair holds 16 mantissa bits.
template <bool Bf16>
__device__ __forceinline__ void FlashSplit(float x, uint16_t& hi, uint16_t& lo) {
  hi = FlashElem<Bf16>(x);
  lo = FlashElem<Bf16>(x - FlashFloat<Bf16>(hi));
}

__device__ __forceinline__ uint32_t FlashPack(uint16_t a, uint16_t b) { return uint32_t(a) | (uint32_t(b) << 16); }

using FlashV16 = short __attribute__((ext_vector_type(16)));
using FlashU4 = uint32_t __attribute__((ext_vector_type(4)));
using FlashU8 = uint32_t __attribute__((ext_vector_type(8)));

template <bool Bf16>
__device__ __forceinline__ crucible::GemmF8 FlashMma(FlashU8 a, FlashU8 b, crucible::GemmF8 c) {
  if constexpr (Bf16) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(FlashV16, a),
                                                       __builtin_bit_cast(FlashV16, b), c);
  } else {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(crucible::GemmH16, a),
                                                      __builtin_bit_cast(crucible::GemmH16, b), c);
  }
}

__device__ __forceinline__ FlashU8 FlashLoad16(const uint16_t* p) {
  const FlashU4 lo = *reinterpret_cast<const FlashU4*>(p);
  const FlashU4 hi = *reinterpret_cast<const FlashU4*>(p + 8);
  return FlashU8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

__device__ __forceinline__ FlashU8 FlashLoadSwz(const uint16_t* row, int c, int sw) {
  const FlashU4 lo = *reinterpret_cast<const FlashU4*>(row + ((2 * c) ^ sw) * 8);
  const FlashU4 hi = *reinterpret_cast<const FlashU4*>(row + ((2 * c + 1) ^ sw) * 8);
  return FlashU8{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
}

// Precision of the WMMA products. kFlashPlain rounds Q, K, V and P once. kFlashScores adds the residual terms
// Q_lo K_hi + Q_hi K_lo to the scores (softmax inputs). kFlashFull also adds V_lo P_hi + V_hi P_lo to the output.
// kFlashScoresF16Pv keeps the score residuals and does P V in FP16 (11 mantissa bits, P <= 1).
// All scaling (1/sqrt(head_dim), bias, softmax, sink) stays in FP32.
inline constexpr int kFlashPlain = 0;
inline constexpr int kFlashScores = 1;
inline constexpr int kFlashFull = 2;
inline constexpr int kFlashScoresF16Pv = 3;
// Q, K and V were already rounded. Only the softmax probability has a low part.
// In split decode the products with the zero low parts stay in the reduction as constant +0.0 operands. This keeps the
// operation sequence of kFlashFull, so equal bits need no assumption about a WMMA with a zero operand. One visible
// effect: an infinite key gives inf * +0.0 = NaN in both sequences.
inline constexpr int kFlashRounded = 4;

template <int G, int Prec, bool Bf16>
struct FlashSmem {
  static constexpr bool kScoreLo = Prec != kFlashPlain && Prec != kFlashRounded, kValueLo = Prec == kFlashFull;
  // For prefill kFlashRounded (no score_lo/value_lo), overlapping K and V^T keeps total LDS <= 32 KiB (2 WGs/CU).
  static constexpr bool kOverlapKv = (Prec == kFlashRounded);
  union {
    uint16_t k[kFlashBn][kFlashHd];                                // 8,192 B, 8-element chunks XOR (row & 7)
    uint16_t vt_ov[kOverlapKv ? kFlashHd : 1][kFlashBn + 8];       // 10,240 B when overlapped
  };
  uint16_t vt_sep[kOverlapKv ? 1 : kFlashHd][kFlashBn + 8];        // 10,240 B when separate
  uint16_t k_lo[kScoreLo ? kFlashBn : 1][kFlashHd];                // 8,192 B
  uint16_t q_lo[G][kFlashBq][kFlashHd + 8];                        // 13,056 B for G = 3 (q_lo, or q_hi when !kScoreLo)
  uint16_t vt_lo[kValueLo ? kFlashHd : 1][kFlashBn + 8];           // 10,240 B
  float rel[G][kFlashBq][16];                                       // 3,072 B, clipped rel row of each query
  __device__ __forceinline__ uint16_t* VtRow(int d) {
    if constexpr (kOverlapKv) return vt_ov[d];
    else return vt_sep[d];
  }
};

// Redistribute adjacent eight-channel vectors across the LDS banks of the
// transposed value tile. A 40-half row otherwise maps them to the same bank.
__host__ __device__ inline constexpr int PackedValueRow(int d) { return d ^ (d >> 3); }

// K and V use the same cache row. Fetch both before QK and retain V in
// registers until the other waves finish reading K from the shared tile.
template <int G>
struct PackedFlashPanel {
  static constexpr int kThreads = 32 * G;
  static constexpr int kChunks = kFlashHd / 8;
  static constexpr int kLoads = (kFlashBn * kChunks + kThreads - 1) / kThreads;
  FlashU4 values[kLoads];

  template <class Smem>
  __device__ __forceinline__ void Load(
      Smem& sm, const uint16_t* k, const uint16_t* v, const uint16_t* chunk_k, const uint16_t* chunk_v,
      int first, int last, int pos, int capacity, bool full, int width, int pitch, int head) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int index = i * kThreads + int(threadIdx.x);
      const int key = index / kChunks, col = index % kChunks;
      if (key >= kFlashBn) continue;
      FlashU4 packed = {};
      values[i] = {};
      if (first + key <= last) {
        bool staged = false;
        const int64_t row = full ? key : FlashKvRow(first + key, pos, capacity, false, chunk_k != nullptr, &staged);
        const int64_t off = row * (staged && pitch ? pitch : width) + int64_t(head) * kFlashHd + col * 8;
        __builtin_memcpy(&packed, (staged ? chunk_k : k) + off, sizeof(packed));
        __builtin_memcpy(&values[i], (staged ? chunk_v : v) + off, sizeof(packed));
      }
      *reinterpret_cast<FlashU4*>(&sm.k[key][(col ^ (key & 7)) * 8]) = packed;
    }
  }

  template <class Smem>
  __device__ __forceinline__ void Transpose(Smem& sm) const {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int index = i * kThreads + int(threadIdx.x);
      const int key = index / kChunks, col = index % kChunks;
      if (key >= kFlashBn) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sm.VtRow(PackedValueRow(col * 8 + e))[key] = uint16_t(values[i][e / 2] >> ((e & 1) * 16));
      }
    }
  }
};

inline int SplitCount(const Inkling2DeviceWorkspace& ws, int n, int pos0, bool verifying = false) {
  // A small prefill remainder is not a speculative pass.
  if (!verifying && pos0 < kSplitStart - 1) return 0;
  return AttentionSplits(ws.geom, ws.max_tokens, n, pos0);
}
// Grid: (kv_heads, ceil(n_tokens / 16)). Block: 32 * G (wave w owns query head kvh * G + w).
// rel: [n_tokens, q_heads, DR] clipped and tau-scaled rel vectors. rel_proj: [DR, rel_ext].
// Kv = uint16_t reads packed BF16 rows. Their bits are the high parts, and the low parts are +0.0.
template <int G, int DR, int Prec, bool Bf16, bool Split, bool PackedPanel = false, class Kv>
__device__ __forceinline__ void FlashAttentionTile(
    const float* __restrict__ q, const Kv* __restrict__ kv_k, const Kv* __restrict__ kv_v,
    const std::type_identity_t<Kv>* __restrict__ k_chunk, const std::type_identity_t<Kv>* __restrict__ v_chunk,
    const float* __restrict__ rel, const float* __restrict__ rel_proj,
    const float* __restrict__ sinks, const float* __restrict__ gate_lin,
    int n_tokens, int pos0, int q_heads, int rel_ext, int sliding_window, int kv_cap, bool is_full,
    bool bf16_act, float* __restrict__ attn_gated_out, int chunk_pitch, int kvh, int tile, int parts, int slice, KvPages pages) {
  constexpr int HD = kFlashHd, BQ = kFlashBq, BN = kFlashBn, NT = 32 * G;
  constexpr int SLOTS = BQ + BN;  // 47 used, one pad row.
  constexpr bool kScoreLo = Prec != kFlashPlain && Prec != kFlashRounded, kValueLo = Prec == kFlashFull;
  constexpr bool kProbLo = kValueLo || Prec == kFlashRounded;
  constexpr bool kQHiSmem = Split || !kScoreLo;
  constexpr bool kPvBf16 = Prec == kFlashScoresF16Pv ? false : Bf16;
  constexpr bool kZeroLo = Split && Prec == kFlashRounded;
  constexpr bool kPacked = std::is_same_v<Kv, uint16_t>;
  static_assert(!kPacked || (Bf16 && Prec == kFlashRounded), "packed rows hold rounded BF16 values");
  static_assert(DR == 16, "FlashSmem::rel holds 16 rel channels");
  static_assert(!PackedPanel || (kPacked && !Split));
  // Late query tiles see the most keys. Start them first so the short tiles fill the tail.
  // The last tile is private to each query. In WMMA, a zero probability
  // does not remove the rounding effect of a future, nonzero V element.
  const bool tail = Split && slice >= parts - 1;
  const int q_row0 = tail ? slice - (parts - 1) : tile * BQ;
  if (q_row0 >= n_tokens) return;
  const int tid = threadIdx.x;
  const int w = tid >> 5, lane = tid & 31, r = lane & 15, hi = lane >> 4;
  const int h = kvh * G + w;
  const int kv_dim = (q_heads / G) * HD;
  const int n_q = tail ? 1 : min(BQ, n_tokens - q_row0);
  const bool staged = !Split && k_chunk != nullptr;
  const float inv_sqrt_hd = rsqrtf(float(HD));

  __shared__ __align__(16) FlashSmem<G, Prec, Bf16> sm;
  // A 20-float stride rotates the bank group for consecutive distance slots on all paths.
  constexpr int bias_stride = DR + 4;
  __shared__ __align__(16) float s_rp[SLOTS][bias_stride];
  static_assert(!PackedPanel || sizeof(sm) + sizeof(s_rp) <= 32 * 1024);
  static_assert(sizeof(sm) + sizeof(s_rp) <= 64 * 1024);

  // Query row r of head h as 8 B fragments (dims 16c..16c+15), unscaled. Lanes r and r + 16 match.
  const int t = q_row0 + r;
  const bool live = r < n_q;
  const int64_t row_qh = int64_t(live ? t : q_row0) * q_heads + h;
  FlashU8 qf[kQHiSmem ? 1 : HD / 16];
  {
    const float4* qp = reinterpret_cast<const float4*>(q + row_qh * HD);
#pragma unroll
    for (int c = 0; c < HD / 16; ++c) {
      FlashU8 q_tmp;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float4 v = live ? qp[c * 4 + e] : make_float4(0, 0, 0, 0);
        uint16_t h4[4], l4[4];
        FlashSplit<Bf16>(v.x, h4[0], l4[0]);
        FlashSplit<Bf16>(v.y, h4[1], l4[1]);
        FlashSplit<Bf16>(v.z, h4[2], l4[2]);
        FlashSplit<Bf16>(v.w, h4[3], l4[3]);
        q_tmp[2 * e] = FlashPack(h4[0], h4[1]);
        q_tmp[2 * e + 1] = FlashPack(h4[2], h4[3]);
        if constexpr (kScoreLo) {
          if (hi == (c >> 2) && (!Split || r < 8)) {
            // Decode has at most eight queries. Use the spare rows for high fragments
            // so that the split loop does not retain 64 query registers per lane.
            if constexpr (Split) {
              *reinterpret_cast<uint2*>(&sm.q_lo[w][8 + r][c * 16 + e * 4]) =
                  make_uint2(q_tmp[2 * e], q_tmp[2 * e + 1]);
            }
            *reinterpret_cast<uint2*>(&sm.q_lo[w][r][c * 16 + e * 4]) =
                make_uint2(FlashPack(l4[0], l4[1]), FlashPack(l4[2], l4[3]));
          }
        } else {
          // Without score residuals, stage q_hi in sm.q_lo to free 64 query VGPRs.
          if (hi == (c >> 2)) {
            *reinterpret_cast<uint2*>(&sm.q_lo[w][r][c * 16 + e * 4]) =
                make_uint2(q_tmp[2 * e], q_tmp[2 * e + 1]);
          }
        }
      }
      if constexpr (!kQHiSmem) qf[c] = q_tmp;
    }
    // Lanes r and r + 16 each store half of the rel row. The first loop barrier orders it before use.
    const float4* rp = reinterpret_cast<const float4*>(rel + row_qh * DR);
#pragma unroll
    for (int e = 0; e < DR / 8; ++e) {
      const int c = hi * (DR / 8) + e;
      reinterpret_cast<float4*>(&sm.rel[w][r][0])[c] = live ? rp[c] : make_float4(0, 0, 0, 0);
    }
  }

  const int pos_min = pos0 + q_row0;
  const int pos_max = pos_min + n_q - 1;
  const int pos_q = pos_min + r;
  FlashTileRange range = FlashKeyRange(pos_min, pos_max, sliding_window, is_full);
  // Assign a tile by its absolute index. Adding a speculative row in a new
  // tile must not move earlier keys to a different partial sum.
  if constexpr (Split) {
    const int last = (pos_max / BN) * BN;
    range.k_min = tail ? last : slice * BN;
    if (!tail) range.k_max = last - 1;
  }
  const int key_stride = Split ? (parts - 1) * BN : BN;

  // All lanes participate, including the masked tail. Exchange even and odd
  // keys without using the LDS crossbar on the packed prefill path.
  auto other_half = [](uint32_t x) {
    if constexpr (PackedPanel) return uint32_t(__builtin_amdgcn_permlanex16(0u, x, 0x76543210u, 0xfedcba98u, true, true));
    else return uint32_t(__shfl_xor(int(x), 16));
  };
  float m_run = -INFINITY, l_run = 0.0f;
  crucible::GemmF8 o_acc[HD / 16] = {};

  for (int k0 = range.k_min; k0 <= range.k_max; k0 += key_stride) {
    // Distance of slot 0. The whole tile is past the rel window when the smallest distance is >= rel_ext.
    const int dlo = pos_min - k0 - (BN - 1);
    const bool need_bias = dlo < rel_ext;
    // Stage K (swizzled) and V^T for 32 keys, and rel_proj columns for the 47 distances of this tile.
    // Full tiles start at multiples of BN, even when the split stride skips tiles.
    static_assert(KvPages::kRows % BN == 0);
    const auto base = pages.Row(kv_k, kv_v, is_full ? k0 : 0, kv_dim);
    PackedFlashPanel<G> panel;
    if constexpr (PackedPanel) {
      panel.Load(sm, base.k, base.v, k_chunk, v_chunk, k0, range.k_max, pos0, kv_cap, is_full,
                 kv_dim, chunk_pitch, kvh);
    } else {
#pragma clang loop unroll_count(1)
      for (int i = tid; i < BN * (HD / 4); i += NT) {
        const int kk = i >> 5, c4 = i & 31;
        const int pk = k0 + kk;
        float4 kv = make_float4(0, 0, 0, 0), vv = make_float4(0, 0, 0, 0);
        uint2 packed = make_uint2(0, 0);
        if (pk <= range.k_max) {
          bool from_chunk = false;
          // Split decode reads only the full cache. Keep ring and staged addresses out of VGPRs.
          const int64_t row = Split || is_full ? kk : FlashKvRow(pk, pos0, kv_cap, false, staged, &from_chunk);
          const int64_t off = row * (from_chunk && chunk_pitch ? chunk_pitch : kv_dim) + int64_t(kvh) * HD + c4 * 4;
          if constexpr (kPacked) {
            packed = *reinterpret_cast<const uint2*>((from_chunk ? k_chunk : base.k) + off);
          } else {
            kv = *reinterpret_cast<const float4*>((from_chunk ? k_chunk : base.k) + off);
            if constexpr (!FlashSmem<G, Prec, Bf16>::kOverlapKv) {
              vv = *reinterpret_cast<const float4*>((from_chunk ? v_chunk : base.v) + off);
            }
          }
        }
        uint16_t kh[4], kl[4];
        const int sc = (c4 >> 1) ^ (kk & 7);
        if constexpr (!kPacked) {
          FlashSplit<Bf16>(kv.x, kh[0], kl[0]);
          FlashSplit<Bf16>(kv.y, kh[1], kl[1]);
          FlashSplit<Bf16>(kv.z, kh[2], kl[2]);
          FlashSplit<Bf16>(kv.w, kh[3], kl[3]);
          packed = make_uint2(FlashPack(kh[0], kh[1]), FlashPack(kh[2], kh[3]));
        }
        *reinterpret_cast<uint2*>(&sm.k[kk][sc * 8 + (c4 & 1) * 4]) = packed;
        if constexpr (kScoreLo) {
          *reinterpret_cast<uint2*>(&sm.k_lo[kk][sc * 8 + (c4 & 1) * 4]) =
              make_uint2(FlashPack(kl[0], kl[1]), FlashPack(kl[2], kl[3]));
        }
        if constexpr (!FlashSmem<G, Prec, Bf16>::kOverlapKv) {
          uint16_t vh[4], vl[4];
          FlashSplit<kPvBf16>(vv.x, vh[0], vl[0]);
          FlashSplit<kPvBf16>(vv.y, vh[1], vl[1]);
          FlashSplit<kPvBf16>(vv.z, vh[2], vl[2]);
          FlashSplit<kPvBf16>(vv.w, vh[3], vl[3]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            sm.VtRow(c4 * 4 + e)[kk] = vh[e];
            if constexpr (kValueLo) sm.vt_lo[c4 * 4 + e][kk] = vl[e];
          }
        }
      }
    }
    if (need_bias) {
      for (int i = tid; i < SLOTS * DR; i += NT) {
        const int j = PackedPanel ? i % SLOTS : i / DR;
        const int rr = PackedPanel ? i / SLOTS : i % DR;
        const int dist = dlo + j;
        s_rp[j][rr] = (j < SLOTS - 1 && dist >= 0 && dist < rel_ext)
                          ? rel_proj[int64_t(rr) * rel_ext + dist] : 0.0f;
      }
    }
    __syncthreads();

    // S^T[key][query] for two 16-key tiles.
    crucible::GemmF8 s_acc[2] = {};
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int kr = mt * 16 + r;
#pragma clang loop unroll_count(kQHiSmem ? 1 : 8)
      for (int c = 0; c < HD / 16; ++c) {
        if constexpr (!kQHiSmem) __builtin_amdgcn_sched_barrier(0);
        const FlashU8 kf = FlashLoadSwz(sm.k[kr], c, kr & 7);
        static_assert(!Split || kScoreLo || kZeroLo);
        const int qr = Split ? (r & 7) : r;
        FlashU8 qh;
        if constexpr (Split && kScoreLo) qh = FlashLoad16(&sm.q_lo[w][8 + qr][c * 16]);
        else if constexpr (!kScoreLo) qh = FlashLoad16(&sm.q_lo[w][qr][c * 16]);
        else qh = qf[c];
        if constexpr (kScoreLo) {
          s_acc[mt] = FlashMma<Bf16>(kf, FlashLoad16(&sm.q_lo[w][qr][c * 16]), s_acc[mt]);
          s_acc[mt] = FlashMma<Bf16>(FlashLoadSwz(sm.k_lo[kr], c, kr & 7), qh, s_acc[mt]);
        } else if constexpr (kZeroLo) {
          s_acc[mt] = FlashMma<Bf16>(kf, FlashU8{}, s_acc[mt]);
          s_acc[mt] = FlashMma<Bf16>(FlashU8{}, qh, s_acc[mt]);
        }
        s_acc[mt] = FlashMma<Bf16>(kf, qh, s_acc[mt]);
      }
    }

    // Element z of tile mt is key kk = 16 mt + 2 z + hi for query row r (this lane).
    float tile_max = -INFINITY;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int kk = mt * 16 + 2 * z + hi;
        const int pk = k0 + kk;
        const bool valid = live && pk <= pos_q && (Split ? (tail || k0 + BN <= pos_q) : (is_full || pk > pos_q - sliding_window));
        float s = s_acc[mt][z] * inv_sqrt_hd;
        if (need_bias) {
          const float4* b = reinterpret_cast<const float4*>(&s_rp[FlashBiasSlot(r, kk)][0]);
          const float4* rq = reinterpret_cast<const float4*>(&sm.rel[w][r][0]);
          float acc = 0.0f;
#pragma unroll
          for (int e = 0; e < DR / 4; ++e) {
            const float4 bv = b[e], qv = rq[e];
            acc = fmaf(qv.x, bv.x, acc);
            acc = fmaf(qv.y, bv.y, acc);
            acc = fmaf(qv.z, bv.z, acc);
            acc = fmaf(qv.w, bv.w, acc);
          }
          s += acc;
        }
        s = valid ? s : -INFINITY;
        s_acc[mt][z] = s;
        tile_max = fmaxf(tile_max, s);
      }
    }
    tile_max = fmaxf(tile_max, __uint_as_float(other_half(__float_as_uint(tile_max))));
    const float m_new = fmaxf(m_run, tile_max);
    const float alpha = m_run == -INFINITY ? 0.0f : __expf(m_run - m_new);
    __builtin_amdgcn_sched_barrier(0);
    float p_sum = 0.0f;
    FlashU8 pf[2], pl[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      uint32_t mine[4], mine_lo[4];
#pragma unroll
      for (int z = 0; z < 8; z += 2) {
        const float s0 = s_acc[mt][z], s1 = s_acc[mt][z + 1];
        const float p0 = s0 == -INFINITY ? 0.0f : __expf(s0 - m_new);
        const float p1 = s1 == -INFINITY ? 0.0f : __expf(s1 - m_new);
        p_sum += p0 + p1;
        uint16_t h0, l0, h1, l1;
        FlashSplit<kPvBf16>(p0, h0, l0);
        FlashSplit<kPvBf16>(p1, h1, l1);
        mine[z / 2] = FlashPack(h0, h1);
        mine_lo[z / 2] = FlashPack(l0, l1);
      }
      // Lane r holds even keys (hi = 0) or odd keys (hi = 1). Join with lane r ^ 16 to get all 16 keys in order.
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t other = other_half(mine[i]);
        const uint32_t ev = hi ? other : mine[i];
        const uint32_t od = hi ? mine[i] : other;
        pf[mt][2 * i] = (ev & 0xffffu) | (od << 16);
        pf[mt][2 * i + 1] = (ev >> 16) | (od & 0xffff0000u);
        if constexpr (kProbLo) {
          const uint32_t other_lo = other_half(mine_lo[i]);
          const uint32_t el = hi ? other_lo : mine_lo[i];
          const uint32_t ol = hi ? mine_lo[i] : other_lo;
          pl[mt][2 * i] = (el & 0xffffu) | (ol << 16);
          pl[mt][2 * i + 1] = (el >> 16) | (ol & 0xffff0000u);
        }
      }
    }
    p_sum += __uint_as_float(other_half(__float_as_uint(p_sum)));
    l_run = l_run * alpha + p_sum;
    m_run = m_new;

    if constexpr (FlashSmem<G, Prec, Bf16>::kOverlapKv) {
      __syncthreads();  // sm.k is dead after S = K Q^T; reuse its LDS for V^T.
      if constexpr (PackedPanel) {
        panel.Transpose(sm);
      } else {
#pragma clang loop unroll_count(1)
        for (int i = tid; i < BN * (HD / 4); i += NT) {
          const int kk = i >> 5, c4 = i & 31;
          const int pk = k0 + kk;
          float4 vv = make_float4(0, 0, 0, 0);
          uint2 packed = make_uint2(0, 0);
          if (pk <= range.k_max) {
            bool from_chunk = false;
            const int64_t row = Split || is_full ? kk : FlashKvRow(pk, pos0, kv_cap, false, staged, &from_chunk);
            const int64_t off = row * (from_chunk && chunk_pitch ? chunk_pitch : kv_dim) + int64_t(kvh) * HD + c4 * 4;
            if constexpr (kPacked) packed = *reinterpret_cast<const uint2*>((from_chunk ? v_chunk : base.v) + off);
            else vv = *reinterpret_cast<const float4*>((from_chunk ? v_chunk : base.v) + off);
          }
          uint16_t vh[4], vl[4];
          if constexpr (kPacked) {
            vh[0] = uint16_t(packed.x);
            vh[1] = uint16_t(packed.x >> 16);
            vh[2] = uint16_t(packed.y);
            vh[3] = uint16_t(packed.y >> 16);
          } else {
            FlashSplit<kPvBf16>(vv.x, vh[0], vl[0]);
            FlashSplit<kPvBf16>(vv.y, vh[1], vl[1]);
            FlashSplit<kPvBf16>(vv.z, vh[2], vl[2]);
            FlashSplit<kPvBf16>(vv.w, vh[3], vl[3]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) sm.VtRow(c4 * 4 + e)[kk] = vh[e];
        }
      }
      __syncthreads();
    }

    // O^T[dim][query] = alpha * O^T + V^T P^T.
#pragma unroll
    for (int dt = 0; dt < HD / 16; ++dt) {
      // Long splits accumulate thousands of WMMA steps. Keep the running sum out of
      // the matrix instruction so that its low bits survive small tile contributions.
      o_acc[dt] *= alpha;
      crucible::GemmF8 tile = Split ? crucible::GemmF8{} : o_acc[dt];
      const int d = dt * 16 + r;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        __builtin_amdgcn_sched_barrier(0);
        const FlashU8 vf = FlashLoad16(&sm.VtRow(PackedPanel ? PackedValueRow(d) : d)[mt * 16]);
        if constexpr (kProbLo) tile = FlashMma<kPvBf16>(vf, pl[mt], tile);
        if constexpr (kValueLo) {
          tile = FlashMma<kPvBf16>(FlashLoad16(&sm.vt_lo[d][mt * 16]), pf[mt], tile);
        } else if constexpr (kZeroLo) {
          tile = FlashMma<kPvBf16>(FlashU8{}, pf[mt], tile);
        }
        tile = FlashMma<kPvBf16>(vf, pf[mt], tile);
      }
      if constexpr (Split) {
        o_acc[dt] += tile;
      } else {
        o_acc[dt] = tile;
      }
      // Bound the number of live value fragments on gfx1151.
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  if (!live) return;
  if constexpr (Split) {
    const int part = tail ? parts - 1 : slice;
    float* p = attn_gated_out + (row_qh * parts + part) * kSplitPartStride;
    if (!hi) {
      p[0] = m_run;
      p[1] = l_run;
    }
#pragma unroll
    for (int dt = 0; dt < HD / 16; ++dt) {
#pragma unroll
      for (int z = 0; z < 8; ++z) p[2 + dt * 16 + 2 * z + hi] = o_acc[dt][z];
    }
    return;
  }
  const float sink = sinks[int64_t(t) * q_heads + h];
  const float m_fin = fmaxf(m_run, sink);
  const float ws = l_run > 0.0f ? expf(m_run - m_fin) : 0.0f;
  const float norm = ws / (l_run * ws + expf(sink - m_fin));
  const int64_t base = row_qh * HD;
#pragma unroll
  for (int dt = 0; dt < HD / 16; ++dt) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int64_t oidx = base + dt * 16 + 2 * z + hi;
      attn_gated_out[oidx] = DevMaybeBf16(o_acc[dt][z] * norm * DevSigmoid(gate_lin[oidx]), bf16_act);
    }
  }
}

template <int G, int DR, int Prec, bool Bf16, bool Split = false, class Kv = float>
__global__ void __launch_bounds__(32 * G) InklingAttnFlashKernel(
    const float* __restrict__ q, const Kv* __restrict__ kv_k, const Kv* __restrict__ kv_v,
    const std::type_identity_t<Kv>* __restrict__ k_chunk, const std::type_identity_t<Kv>* __restrict__ v_chunk,
    const float* __restrict__ rel, const float* __restrict__ rel_proj,
    const float* __restrict__ sinks, const float* __restrict__ gate_lin,
    int n_tokens, int pos_arg, int q_heads, int rel_ext, int sliding_window, int kv_cap, bool is_full,
    bool bf16_act, float* __restrict__ attn_gated_out, const int* pos_dev = nullptr, int chunk_pitch = 0,
    KvPages pages = {}) {
  const int parts = Split ? int(gridDim.z) - n_tokens + 1 : 1;
  constexpr bool packed_panel = !Split && std::is_same_v<Kv, uint16_t>;
  const int kvh = Split ? int(blockIdx.x) : int(blockIdx.y);
  const int tile = Split ? int(gridDim.y - 1 - blockIdx.y) : int(gridDim.x - 1 - blockIdx.x);
  FlashAttentionTile<G, DR, Prec, Bf16, Split, packed_panel>(q, kv_k, kv_v, k_chunk, v_chunk, rel, rel_proj, sinks,
      gate_lin, n_tokens, Split ? DevicePosition(pos_arg, pos_dev) : pos_arg, q_heads, rel_ext, sliding_window,
      kv_cap, is_full, bf16_act, attn_gated_out, chunk_pitch, kvh, tile, parts, blockIdx.z, pages);
}

// The fused path needs the Mini shape: head_dim 128, 3 query heads per KV head, d_rel 16.
inline bool FlashAttentionEligible(int head_dim, int q_heads, int kv_heads, int d_rel, int n_tokens) {
  return head_dim == kFlashHd && kv_heads > 0 && q_heads == 3 * kv_heads && d_rel == 16 && n_tokens >= kFlashBq;
}

template <int Prec = kFlashFull, bool Bf16 = true, class Kv = float>
inline void LaunchInklingAttnFlashT(
    const float* q, const Kv* kv_k, const Kv* kv_v, const std::type_identity_t<Kv>* k_chunk,
    const std::type_identity_t<Kv>* v_chunk,
    const float* rel, const float* rel_proj, const float* sinks, const float* gate_lin,
    int n_tokens, int pos0, int q_heads, int kv_heads, int rel_ext, int sliding_window, int kv_cap,
    bool is_full, bool bf16_act, float* out, hipStream_t stream, int chunk_pitch = 0, KvPages pages = {}) {
  // Schedule all query tiles of one KV head consecutively so the KV slice stays in MALL.
  const dim3 grid((n_tokens + kFlashBq - 1) / kFlashBq, kv_heads);
  InklingAttnFlashKernel<3, 16, Prec, Bf16, false, Kv><<<grid, 96, 0, stream>>>(
      q, kv_k, kv_v, k_chunk, v_chunk, rel, rel_proj, sinks, gate_lin, n_tokens, pos0, q_heads, rel_ext,
      sliding_window, kv_cap, is_full, bf16_act, out, nullptr, chunk_pitch, pages);
}


// Grid: (q_heads, n_tokens). Block: 128. Folds the chunk partials, the sink and the gate.
__global__ void __launch_bounds__(128) InklingAttnSplitKvCombineKernel(
    const float* __restrict__ part, const float* __restrict__ sinks, const float* __restrict__ gate_lin,
    int q_heads, int n_split, bool bf16_act, float* __restrict__ attn_gated_out) {
  const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
  const int64_t row = int64_t(t) * q_heads + h;
  const float* p = part + row * n_split * kSplitPartStride;
  const float sink = sinks[row];
  float m = sink;
  for (int s = 0; s < n_split; ++s) {
    if (p[s * kSplitPartStride + 1] > 0.0f) m = fmaxf(m, p[s * kSplitPartStride]);
  }
  float sum = expf(sink - m), out = 0.0f;
  for (int s = 0; s < n_split; ++s) {
    const float* ps = p + s * kSplitPartStride;
    if (ps[1] > 0.0f) {
      const float e = expf(ps[0] - m);
      sum += ps[1] * e;
      out += ps[2 + d] * e;
    }
  }
  const int64_t oidx = row * 128 + d;
  attn_gated_out[oidx] = DevMaybeBf16((out / sum) * DevSigmoid(gate_lin[oidx]), bf16_act);
}

// FP32 rows keep every residual term. Packed rows need rounded queries, whose low parts are zero too.
template <class Kv>
inline void LaunchSplitFlash(const float* q, const Kv* k, const Kv* v, const float* rel,
                             const float* proj, const float* sinks, const float* gate, int n, int pos,
                             const int* pos_dev, int heads, int kv_heads, int ext, int capacity, int splits,
                             bool bf16_act, float* parts, float* out, hipStream_t stream, KvPages pages = {}) {
  if (n < 1 || n > 8 || splits < 2 || splits > kMaxSplits || !parts) {
    throw std::invalid_argument("inkling2: invalid split attention shape or workspace");
  }
  constexpr bool packed = std::is_same_v<Kv, uint16_t>;
  if (packed && !bf16_act) throw std::invalid_argument("inkling2: packed split attention needs rounded queries");
  InklingAttnFlashKernel<3, 16, packed ? kFlashRounded : kFlashFull, true, true, Kv><<<dim3(kv_heads, 1, splits + n - 1), 96, 0, stream>>>(
      q, k, v, nullptr, nullptr, rel, proj, nullptr, nullptr, n, pos, heads, ext, 0, capacity, true,
      false, parts, pos_dev, 0, pages);
  HIP_OK(hipGetLastError());
  InklingAttnSplitKvCombineKernel<<<dim3(heads, n), 128, 0, stream>>>(
      parts, sinks, gate, heads, splits, bf16_act, out);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::inkling2
