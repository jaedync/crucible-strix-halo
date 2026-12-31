// QSA prefill attention over row tiles. Four consecutive query rows share one
// workgroup and one key list: the union of their selected blocks (plus causal
// tails, or all blocks for dense rows). Every key and value is loaded once per
// tile instead of once per row, and the 4 rows x 12 heads fill three WMMA row
// tiles. A per-block bit mask keeps each row's own selection exact.
#pragma once
#include "prefill_qsa.h"
#include "qsa_union_lds.h"
#include "qsa_union_merge.h"
#include <cstdlib>
#include <string>

namespace crucible::prefill {
constexpr int kUnionRows = 4;
constexpr int kUnionCap = kUnionRows * kSelBlocks + 2 * kUnionRows;  // sel + tail blocks
constexpr int kUnionKeys = 32;                                    // keys per flash step
constexpr int kUnionPad = kUnionKeys + 8;

struct QsaUnion {
  int* list;   // [tiles][kUnionCap]: block | row mask << 24, ascending within each bucket
  int* count;  // [tiles]
};

// One layer, one prompt launch. The GDN work buffers are idle in QSA layers.
// Append each piece once so later pieces can reuse the same dense K/V prefix.
struct QsaKvWindow {
  __half* k = nullptr;
  __half* v = nullptr;
  int capacity = 0;
  int copied = 0;
};

inline size_t QsaUnionListInts(int rows) {
  return (size_t)((rows + 7) / 8) * 2 * kUnionCap;
}

#if defined(MODULAR_BUILD) && !defined(MODULAR_QSA_TU)
void LaunchQsaPrefillUnionCb(QsaPrefill a, QsaUnion u, void (*mark)(void*, const char*), void* ctx,
                             hipStream_t stream = nullptr, int skip = 0, QsaKvWindow* window = nullptr);
template <class Mark>
inline void LaunchQsaPrefillUnion(QsaPrefill a, QsaUnion u, Mark mark, hipStream_t stream = nullptr,
                                  int skip = 0, QsaKvWindow* window = nullptr) {
  auto cb = [](void* p, const char* name) { (*static_cast<Mark*>(p))(name); };
  LaunchQsaPrefillUnionCb(a, u, cb, &mark, stream, skip, window);
}
#else
// mask[b] bit t: row t of the tile attends block b. Dense rows see blocks
// 0..p/4; sparse rows see their selected blocks and blocks nb..p/4 (the tail).
__global__ void __launch_bounds__(256) QsaUnionBuildKernel(QsaArgs a, QsaUnion u) {
  extern __shared__ unsigned char mask[];
  __shared__ int cnt[16][256], total[16], base[16];
  const int tile = blockIdx.x, r0 = tile * kUnionRows, t = threadIdx.x;
  const int rows = min(kUnionRows, a.R - r0);
  const int blocks = (a.pos0 + r0 + rows - 1) / 4 + 1;
  for (int b = t; b < blocks; b += 256) mask[b] = 0;
  __syncthreads();
  for (int i = 0; i < rows; ++i) {
    const int r = r0 + i, p = a.pos0 + r, ns = a.nsel[r];
    if (ns < 0) {
      for (int b = t; b <= p / 4; b += 256) mask[b] |= 1 << i;
    } else {
      for (int s = t; s < ns; s += 256) mask[a.sel[(size_t)r * kSelBlocks + s]] |= 1 << i;
      for (int b = (p + 1) / 4 + t; b <= p / 4; b += 256) mask[b] |= 1 << i;
    }
    __syncthreads();
  }
  // Stable sort by mask (15 down to 1), then block: each thread counts the
  // masks of one contiguous span, thread m scans mask m over the spans, and
  // each thread writes its span. Steps of one mask then leave whole WMMA row
  // tiles idle in the flash kernel. The order is deterministic.
  const int active = min(256, blocks), span = (blocks + 255) / 256, b0 = t * span, b1 = min(blocks, b0 + span);
  if (t < active) { for (int m = 0; m < 16; ++m) cnt[m][t] = 0; for (int b = b0; b < b1; ++b) ++cnt[mask[b]][t]; }
  __syncthreads();
  if (t < 16) {
    int run = 0;
    for (int i = 0; i < active; ++i) { const int c = cnt[t][i]; cnt[t][i] = run; run += c; }
    total[t] = run;
  }
  __syncthreads();
  if (t == 0) {
    int run = 0;
    for (int m = 15; m >= 1; --m) { base[m] = run; run += total[m]; }
    u.count[tile] = run;
  }
  __syncthreads();
  int* list = u.list + (size_t)tile * kUnionCap;
  if (t < active) for (int b = b0; b < b1; ++b) {
    const int m = mask[b];
    if (m) list[base[m] + cnt[m][t]++] = b | m << 24;
  }
}

// One workgroup per (row tile, KV group). M = 4 rows x 12 heads = 48 query
// rows in three WMMA tiles, m = row * 12 + head. Each step takes 32 keys:
// waves 0..5 compute the 48x32 scores (hi/lo q, exact fp16 k), all threads run
// the online softmax, then each wave applies P (hi/lo) to 32 of the 256 value
// dimensions with V transposed through LDS.
// LO adds the low halves of q and P (QsaPrefill::q_lo).
constexpr int kUnionM = kUnionRows * kQsaGqa;  // 48 (Flash-Next) or 32 (Qwen4)
constexpr int kUnionMTiles = kUnionM / 16;     // 3 (Flash-Next) or 2 (Qwen4)
static_assert(kUnionM % 16 == 0 && (kUnionMTiles == 2 || kUnionMTiles == 3));
__device__ __forceinline__ int QsaUnionTileMask(int mt) {
  const int r0 = (mt * 16) / kQsaGqa;
  const int r1 = (mt * 16 + 15) / kQsaGqa;
  int mask = 0;
  for (int r = r0; r <= r1; ++r) mask |= 1 << r;
  return mask;
}

template <bool LO = true, int KvLayout = kQsaKvLayoutFp16>
__global__ void __launch_bounds__(256) QsaUnionFlashKernel(QsaPrefill a, QsaUnion u) {
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  __shared__ float score[kUnionM][kUnionKeys], maxima[kUnionM], sums[kUnionM], scale[kUnionM];
  __shared__ __attribute__((aligned(16))) _Float16 phi[kUnionM][kUnionPad], plo[LO ? kUnionM : 1][kUnionPad];
  __shared__ __attribute__((aligned(16))) _Float16 vt[256][kUnionPad];
  __shared__ int keypos[kUnionKeys], keymask[kUnionKeys], stepmask;
  const QsaArgs q = a.input;
  const int tile = blockIdx.x, g = blockIdx.y, r0 = tile * kUnionRows;
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
  const int rows = min(kUnionRows, q.R - r0);
  const int n = u.count[tile] * 4;
  const int* list = u.list + (size_t)tile * kUnionCap;
  if (t < kUnionM) { maxima[t] = -INFINITY; sums[t] = 0.f; }
  F8 out[kUnionMTiles][2] = {};
  const int mt = wave >> 1, nt = wave & 1;
  const int qm = min(mt, kUnionMTiles - 1) * 16 + (lane & 15), qrow = qm / kQsaGqa, qhead = qm % kQsaGqa;
  const bool qvalid = qrow < rows;
  const size_t qi = ((size_t)(r0 + min(qrow, rows - 1)) * kQHeads + g * kQsaGqa + qhead) * 256;
  for (int start = 0; start < n; start += kUnionKeys) {
    __syncthreads();
    if (t < kUnionKeys) {
      const int idx = start + t;
      const int e = idx < n ? list[idx >> 2] : 0;
      const int pos = (e & 0xffffff) * 4 + (idx & 3);
      keypos[t] = idx < n && pos < q.pos0 + q.R ? pos : -1;
      int km = idx < n ? (e >> 24) & 0xff : 0;
      keymask[t] = km;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) km |= __shfl_xor(km, o);
      if (t == 0) stepmask = km;
    }
    __syncthreads();
    const int sm = stepmask;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int part = t + i * 256, key = part & 31, d0 = (part >> 5) * 8;
      const int pos = keypos[key];
      if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) {
        if (pos >= 0) {
          const uint8_t* vh = QsaCacheVPosPtr<kQsaQ4_1PosBytes>(q.c, pos) + size_t(g) * kQsaQ4_1HeadBytes;
          const uint32_t raw = *reinterpret_cast<const uint32_t*>(vh + (d0 >> 1));
          const _Float16 sc = static_cast<_Float16>(reinterpret_cast<const __half*>(vh + kQsaQ4_1ScaleOffset)[d0 >> 5]);
          const _Float16 mn = static_cast<_Float16>(reinterpret_cast<const __half*>(vh + kQsaQ4_1MinOffset)[d0 >> 5]);
          const uint4 pairs = QsaQ4_1Unpack8(raw, sc, mn);
          using Half8 = _Float16 __attribute__((ext_vector_type(8)));
          const auto h = __builtin_bit_cast(Half8, pairs);
#pragma unroll
          for (int k = 0; k < 8; ++k) vt[d0 + k][key] = h[k];
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) vt[d0 + k][key] = (_Float16)0;
        }
      } else if constexpr (KvLayout == kQsaKvLayoutQ8) {
        if (pos >= 0) {
          const uint8_t* vh = QsaCacheVPosPtr<kQsaQ8PosBytes>(q.c, pos) + size_t(g) * kQsaQ8HeadBytes;
          const uint2 raw = *reinterpret_cast<const uint2*>(vh + d0);
          const _Float16 sc = static_cast<_Float16>(reinterpret_cast<const __half*>(vh + kHeadDim)[d0 >> 5]);
          const auto a0 = QsaQ8Unpack4(raw.x, sc), a1 = QsaQ8Unpack4(raw.y, sc);
          const uint4 pairs{a0.x, a0.y, a1.x, a1.y};
          using Half8 = _Float16 __attribute__((ext_vector_type(8)));
          const auto h = __builtin_bit_cast(Half8, pairs);
#pragma unroll
          for (int k = 0; k < 8; ++k) vt[d0 + k][key] = h[k];
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) vt[d0 + k][key] = (_Float16)0;
        }
      } else {
        uint4 raw = {};
        if (pos >= 0) raw = *reinterpret_cast<const uint4*>(QsaCacheVHalfPosPtr(q.c, pos) + g * 256 + d0);
        const _Float16* h = reinterpret_cast<const _Float16*>(&raw);
#pragma unroll
        for (int k = 0; k < 8; ++k) vt[d0 + k][key] = h[k];
      }
    }
    if (wave < 2 * kUnionMTiles && !(sm & QsaUnionTileMask(mt))) {
#pragma unroll
      for (int z = 0; z < 8; ++z) score[mt * 16 + FragmentRow(z)][nt * 16 + (lane & 15)] = -INFINITY;
    } else if (wave < 2 * kUnionMTiles) {
      const int key = nt * 16 + (lane & 15), pos = keypos[key];
      const __half* kp = pos >= 0 ? (QsaCacheKHalfPosPtr(q.c, pos) + g * 256) : nullptr;
      F8 high = {}, low = {};
#pragma unroll 4
      for (int k = 0; k < 256; k += 16) {
        const H16 ah = qvalid ? HalfFragment(a.q_hi + qi + k) : H16{};
        H16 b = {};
        if (pos >= 0) {
          if constexpr (KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1) b = QsaQ8LoadH16(q.c, pos, g, k);
          else b = HalfFragment(kp + k);
        }
        high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, high);
        if constexpr (LO) {
          const H16 al = qvalid ? HalfFragment(a.q_lo + qi + k) : H16{};
          low = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, b, low);
        }
      }
      F8 dots = high;
      if constexpr (LO) dots = high + low * (1.f / kResidualScale);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int m = mt * 16 + FragmentRow(z), row = m / kQsaGqa;
        const bool visible = pos >= 0 && row < rows && (keymask[key] >> row & 1)
            && pos <= q.pos0 + r0 + row;
        score[m][key] = visible ? dots[z] * .0625f : -INFINITY;
      }
    }
    __syncthreads();
    if (t < 4 * kUnionM && (sm & QsaUnionTileMask(t >> 6))) {
      const int m = t >> 2, part = t & 3;
      float maximum = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, score[m][part * 8 + i]);
      maximum = fmaxf(maximum, __shfl_xor(maximum, 1));
      maximum = fmaxf(maximum, __shfl_xor(maximum, 2));
      const float old_max = maxima[m], new_max = fmaxf(old_max, maximum);
      const float base = new_max == -INFINITY ? 0.f : new_max;
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = part * 8 + i;
        const float p = __expf(score[m][col] - base);
        const _Float16 h = (_Float16)p;
        phi[m][col] = h;
        if constexpr (LO) plo[m][col] = (_Float16)((p - (float)h) * kResidualScale);
        sum += p;
      }
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      if (part == 0) {
        const float s = old_max == -INFINITY ? 0.f : __expf(old_max - base);
        maxima[m] = new_max; scale[m] = s; sums[m] = sums[m] * s + sum;
      }
    }
    __syncthreads();
#pragma unroll
    for (int m3 = 0; m3 < kUnionMTiles; ++m3) {
      if (!(sm & QsaUnionTileMask(m3))) continue;
      F8 high[2] = {}, low[2] = {};
#pragma unroll
      for (int k = 0; k < kUnionKeys; k += 16) {
        const H16 ah = *reinterpret_cast<const H16*>(&phi[m3 * 16 + (lane & 15)][k]);
#pragma unroll
        for (int d2 = 0; d2 < 2; ++d2) {
          const H16 b = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][k]);
          high[d2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, high[d2]);
          if constexpr (LO) {
            const H16 al = *reinterpret_cast<const H16*>(&plo[m3 * 16 + (lane & 15)][k]);
            low[d2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, b, low[d2]);
          }
        }
      }
#pragma unroll
      for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
        for (int z = 0; z < 8; ++z)
          out[m3][d2][z] = LO ? out[m3][d2][z] * scale[m3 * 16 + FragmentRow(z)]
              + high[d2][z] + low[d2][z] * (1.f / kResidualScale)
              : out[m3][d2][z] * scale[m3 * 16 + FragmentRow(z)] + high[d2][z];
    }
  }
#pragma unroll
  for (int m3 = 0; m3 < kUnionMTiles; ++m3)
#pragma unroll
    for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int m = m3 * 16 + FragmentRow(z), row = m / kQsaGqa, head = m % kQsaGqa;
        const int d = wave * 32 + d2 * 16 + (lane & 15);
        if (row < rows)
          a.context[((size_t)(r0 + row) * kQHeads + g * kQsaGqa + head) * 256 + d] = out[m3][d2][z] / sums[m];
      }
}

constexpr int kUnionScoreBytes = kUnionM * kUnionKeys * 4, kUnionPhiBytes = kUnionM * kUnionPad * 2;
constexpr int kUnionVtBytes = 256 * kUnionPad * 2;
constexpr int kUnionLoopBytes = kUnionScoreBytes + kUnionPhiBytes + kUnionVtBytes;
static_assert(kUnionM * 256 * 2 <= kUnionLoopBytes);

// Default no-lo union flash (half-q). Waves 0..2 hold q chunks 0..7 of M tile `wave` in
// VGPRs Waves 0..2 hold q chunks 0..7 of M tile `wave` in
// VGPRs and run the first half of each QK chain; waves 3..5 hold chunks 8..15
// and finish the chain from the fp32 partial sums in `score` (the WMMA C
// operand round-trips exactly). Waves 3..7 transpose V during the first half.
// All eight waves then run the production softmax and P V, so each score and
// output element keeps the production operands and accumulation order.
// Gate fuses QsaPrefillGateKernel into the epilogue (see below).
// Grid (2, tiles): the two KV groups of a tile run side by side and read the
// two halves of the same K and V rows at the same steps (DRAM locality). CU
// mode keeps the 8 waves on one CU, so the 3 waves that load the same K
// fragments share its L0, and barriers need no L0 invalidate. Forcing eight
// waves/EU spills a VGPR in the Flash-Next context-only fallback.
#ifdef __HIP_DEVICE_COMPILE__
#define QSA_UNION_CU_MODE __attribute__((target("cumode")))
#else
#define QSA_UNION_CU_MODE  // the host compile does not know the feature
#endif
template <bool Gate = true>
__global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(!Gate && kUnionMTiles == 3 ? 7 : 8, 8))) QSA_UNION_CU_MODE
QsaUnionHalfQKernel(QsaPrefill a, QsaUnion u) {
  __shared__ __attribute__((aligned(16))) unsigned char smem[kUnionLoopBytes];
  __shared__ float maxima[kUnionM], sums[kUnionM], scale[kUnionM];
  __shared__ int keypos[kUnionKeys], keymask[kUnionKeys], stepmask;
  auto score = reinterpret_cast<float(*)[kUnionKeys]>(smem);
  auto phi = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnionScoreBytes);
  auto vt = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnionScoreBytes + kUnionPhiBytes);
  const QsaArgs q = a.input;
  const int tile = blockIdx.y, g = blockIdx.x, r0 = tile * kUnionRows;
  const int t = threadIdx.x, lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int rows = min(kUnionRows, q.R - r0);
  const int n = u.count[tile] * 4;
  const int* list = u.list + (size_t)tile * kUnionCap;
  if (t < kUnionM) { maxima[t] = -INFINITY; sums[t] = 0.f; }
  F8 out[kUnionMTiles][2] = {};
  const bool first = wave < kUnionMTiles, second = wave >= kUnionMTiles && wave < 2 * kUnionMTiles;
  const int mt = first ? wave : second ? wave - kUnionMTiles : 0, c0 = second ? 8 : 0;
  const int qm = mt * 16 + (lane & 15), qrow = qm / kQsaGqa, qhead = qm % kQsaGqa;
  const size_t qi = ((size_t)(r0 + min(qrow, rows - 1)) * kQHeads + g * kQsaGqa + qhead) * 256 + c0 * 16;
  unsigned rowpack = 0;
#pragma unroll
  for (int z = 0; z < 8; ++z) rowpack |= (unsigned)((mt * 16 + FragmentRow(z)) / kQsaGqa) << (4 * z);
  H16 qf[8];
  if (wave < 2 * kUnionMTiles) {
#pragma unroll
    for (int c = 0; c < 8; ++c) qf[c] = HalfFragment(a.q_hi + qi + c * 16);
  }
  for (int start = 0; start < n; start += kUnionKeys) {
    __syncthreads();
    if (t < kUnionKeys) {
      const int idx = start + t;
      const int e = idx < n ? list[idx >> 2] : 0;
      const int pos = (e & 0xffffff) * 4 + (idx & 3);
      keypos[t] = idx < n && pos < q.pos0 + q.R ? pos : -1;
      int km = idx < n ? (e >> 24) & 0xff : 0;
      keymask[t] = km;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) km |= __shfl_xor(km, o);
      if (t == 0) stepmask = km;
    }
    __syncthreads();
    const int sm = stepmask;
    const bool live = (sm & QsaUnionTileMask(mt)) != 0;
    const int pos0 = keypos[lane & 15], pos1 = keypos[16 + (lane & 15)];
    if (first) {
      if (live) {
        const __half* kp0 = q.c.k + ((size_t)max(pos0, 0) * 2 + g) * 256;
        const __half* kp1 = q.c.k + ((size_t)max(pos1, 0) * 2 + g) * 256;
        F8 high[2] = {};
        H16 b0 = HalfFragment(kp0), b1 = HalfFragment(kp1);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          high[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], b0, high[0]);
          high[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], b1, high[1]);
          if (c < 7) { b0 = HalfFragment(kp0 + (c + 1) * 16); b1 = HalfFragment(kp1 + (c + 1) * 16); }
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int z = 0; z < 8; ++z) score[mt * 16 + FragmentRow(z)][nt * 16 + (lane & 15)] = high[nt][z];
      }
    } else {
      constexpr int kVtStart = 32 * kUnionMTiles;
      constexpr int kVtStride = 256 - kVtStart;
      for (int part = t - kVtStart; part < 1024; part += kVtStride) {
        const int key = part & 31, v0 = (part >> 5) * 8;
        const int pos = keypos[key];
        uint4 raw = {};
        if (pos >= 0) raw = *reinterpret_cast<const uint4*>(q.c.v + ((size_t)pos * 2 + g) * 256 + v0);
        const _Float16* h = reinterpret_cast<const _Float16*>(&raw);
#pragma unroll
        for (int k = 0; k < 8; ++k) vt[v0 + k][key] = h[k];
      }
    }
    __syncthreads();
    if (second) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int key = nt * 16 + (lane & 15), pos = nt ? pos1 : pos0;
        if (!live) {
#pragma unroll
          for (int z = 0; z < 8; ++z) score[mt * 16 + FragmentRow(z)][key] = -INFINITY;
          continue;
        }
        F8 high;
#pragma unroll
        for (int z = 0; z < 8; ++z) high[z] = score[mt * 16 + FragmentRow(z)][key];
        unsigned rz = rowpack;
        asm volatile("" : "+v"(rz));
        const __half* kp = q.c.k + ((size_t)max(pos, 0) * 2 + g) * 256 + 128;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], HalfFragment(kp + c * 16), high);
          if (c % 4 == 3) __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = mt * 16 + FragmentRow(z), row = rz >> (4 * z) & 15;
          const bool visible = pos >= 0 && row < rows && (keymask[key] >> row & 1)
              && pos <= q.pos0 + r0 + row;
          score[m][key] = visible ? high[z] * .0625f : -INFINITY;
        }
      }
    }
    __syncthreads();
    if (t < 4 * kUnionM && (sm & QsaUnionTileMask(t >> 6))) {
      const int m = t >> 2, part = t & 3;
      float maximum = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, score[m][part * 8 + i]);
      maximum = fmaxf(maximum, __shfl_xor(maximum, 1));
      maximum = fmaxf(maximum, __shfl_xor(maximum, 2));
      const float old_max = maxima[m], new_max = fmaxf(old_max, maximum);
      const float base = new_max == -INFINITY ? 0.f : new_max;
      float sum = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = part * 8 + i;
        const float p = __expf(score[m][col] - base);
        phi[m][col] = (_Float16)p;
        sum += p;
      }
      sum += __shfl_xor(sum, 1);
      sum += __shfl_xor(sum, 2);
      if (part == 0) {
        const float s = old_max == -INFINITY ? 0.f : __expf(old_max - base);
        maxima[m] = new_max; scale[m] = s; sums[m] = sums[m] * s + sum;
      }
    }
    __syncthreads();
#pragma unroll
    for (int m3 = 0; m3 < kUnionMTiles; ++m3) {
      if (!(sm & QsaUnionTileMask(m3))) continue;
      F8 high[2] = {};
#pragma unroll
      for (int k = 0; k < kUnionKeys; k += 16) {
        const H16 ah = *reinterpret_cast<const H16*>(&phi[m3 * 16 + (lane & 15)][k]);
#pragma unroll
        for (int d2 = 0; d2 < 2; ++d2) {
          const H16 b = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][k]);
          high[d2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, high[d2]);
        }
      }
#pragma unroll
      for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
        for (int z = 0; z < 8; ++z)
          out[m3][d2][z] = out[m3][d2][z] * scale[m3 * 16 + FragmentRow(z)] + high[d2][z];
    }
  }
  if constexpr (!Gate) {
#pragma unroll
    for (int m3 = 0; m3 < kUnionMTiles; ++m3)
#pragma unroll
      for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = m3 * 16 + FragmentRow(z), row = m / kQsaGqa, head = m % kQsaGqa;
          const int d = wave * 32 + d2 * 16 + (lane & 15);
          if (row < rows)
            a.context[((size_t)(r0 + row) * kQHeads + g * kQsaGqa + head) * 256 + d] = out[m3][d2][z] / sums[m];
        }
    return;
  }
  auto gated = reinterpret_cast<_Float16(*)[256]>(smem);
  __syncthreads();
#pragma unroll
  for (int m3 = 0; m3 < kUnionMTiles; ++m3)
#pragma unroll
    for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int m = m3 * 16 + FragmentRow(z), row = m / kQsaGqa, h = g * kQsaGqa + m % kQsaGqa;
        const int d = wave * 32 + d2 * 16 + (lane & 15);
        if (row < rows) {
          const float context = out[m3][d2][z] / sums[m];
          const float gate = Sigmoid(q.q[((size_t)(r0 + row) * kQHeads + h) * 512 + 256 + d]);
          const float x = context * gate;
#ifdef QWEN4_MODEL_TARGET
          if (!q.suh_o) {
            q.xh_o[OutProjIndex(r0 + row, h * 256 + d, q.pack_rows, q.pack_off)] = __float2half(x);
          } else
#endif
          gated[m][d] = (_Float16)(RoundH(x) * __half2float(q.suh_o[h * 256 + d]));
        }
      }
#ifdef QWEN4_MODEL_TARGET
  if (!q.suh_o) return;
#endif
  __syncthreads();
  for (int job = wave; job < 2 * kUnionM; job += 8) {
    const int m = job >> 1, half = job & 1, row = m / kQsaGqa, h = g * kQsaGqa + m % kQsaGqa;
    if (row >= rows) continue;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (float)gated[m][half * 128 + lane * 4 + i];
    Wht128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q.xh_o[OutProjIndex(r0 + row, h * 256 + half * 128 + lane * 4 + i, q.pack_rows, q.pack_off)] =
          __float2half(v[i] * kHadNorm);
  }
}

// QsaUnionStageKernel: the arithmetic of QsaUnionHalfQKernel (same steps,
// chains, softmax, P V and gate), with the key and value loads off the
// critical path. The upper kStageLoaders waves (waves 6..7 on Flash-Next with
// 16 b128 loads per lane; waves 4..7 on Qwen4 with 8 b128 loads per lane) load
// K and V rows of later steps into registers one step ahead and write them to
// LDS; the lower 2 * kUnionMTiles waves (0..5 on Flash-Next, 0..3 on Qwen4)
// each run one full 16-chunk QK chain (M tile wave / 2, key tile wave % 2) with
// all of q in VGPRs and K from LDS. The fp32 C operand of a full chain equals the half chains with the LDS
// round trip. Three barriers a step instead of five. WGP mode: the barriers
// wait for LDS only (StageBarrier), so the loads stay in flight across them.
// Map picks the lanes of the loads (StageLoad); 1 is the default, 0 is the
// plain map (bench only, same bits). Mut (bench only): 1 swaps QK chunks 0
// and 1, 2 hides key 31 of each step, 3 swaps the two P V key chunks. Each
// one must change the output bytes. Mut 4 (bench timing only, wrong output)
// skips QK, softmax and P V: the time of the loads and LDS stores alone.
constexpr int kStageKPad = 264;  // halves per staged key row: 528 B puts 16 key rows on distinct banks
constexpr int kStageKBytes = kUnionKeys * kStageKPad * 2;
constexpr int kStageListBytes = kUnionCap * (int)sizeof(int);
constexpr int kStageLoopBytes = kUnionLoopBytes + kStageKBytes;
constexpr int kStageWaves = kQsaStageWaves;
constexpr int kStageLoaders = QsaStageLoadersForMTiles(kUnionMTiles);
constexpr int kStageLoaderDims = QsaStageLoaderDims(kStageLoaders);
constexpr int kStageLoaderVecs = QsaStageLoaderVecs(kStageLoaders);
static_assert(kStageLoaders == 2 || kStageLoaders == 4);
static_assert(2 * kUnionMTiles + kStageLoaders == kStageWaves);

__device__ __forceinline__ void StageBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// The key of lane `key` in step j of a tile list (QsaUnionHalfQKernel's keypos and keymask).
__device__ __forceinline__ void StageKey(const int* list, int n, int end, int j, int key, int& pos, int& mask) {
  const int idx = j * kUnionKeys + key;
  const int e = idx < n ? list[idx >> 2] : 0;
  const int p = (e & 0xffffff) * 4 + (idx & 3);
  pos = idx < n && p < end ? p : -1;
  mask = idx < n ? (int)((unsigned)e >> 24) : 0;
}

// One half (128 dims) of the K or V row of position pos for KV group g, through a buffer resource over
// positions [0, end) (StageRsrc). An absent key (pos < 0) reads out of range, which gives zeros without
// memory traffic and without a branch, so the waitcnt pass keeps all 16 loads in flight.
typedef unsigned StageU4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ __amdgpu_buffer_rsrc_t StageRsrc(const __half* cache, int end) {
  return StreamRsrc(reinterpret_cast<const uint32_t*>(cache), (uint32_t)end * 1024);
}
__device__ __forceinline__ __amdgpu_buffer_rsrc_t StageRsrcQ8(const __half* cache, int end) {
  return StreamRsrc(reinterpret_cast<const uint32_t*>(cache), (uint32_t)((size_t)end * kQsaQ8PosBytes));
}
typedef unsigned StageU2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ __amdgpu_buffer_rsrc_t StageRsrcQ4_1(const __half* cache, int end) {
  return StreamRsrc(reinterpret_cast<const uint32_t*>(cache), (uint32_t)((size_t)end * kQsaQ4_1PosBytes));
}
// The causal mask uses logical positions. Only the loader waves translate them.
// Keep both addresses across the K/V pipeline so each key needs one page lookup.
template <bool Paged>
struct StageKeyRows {
  using Row = std::conditional_t<Paged, const uint8_t*, int>;
  Row k, v;
};

template <bool Paged, int Layout>
__device__ __forceinline__ StageKeyRows<Paged> StageRows(const QsaCache& c, int pos) {
  if constexpr (!Paged) {
    return {pos, pos};
  } else {
    if (pos < 0) return {};
    constexpr int KBytes = Layout == kQsaKvLayoutFp16 ? 1024 : kQsaQ8PosBytes;
    constexpr int VBytes = Layout == kQsaKvLayoutQ8Q4_1 ? kQsaQ4_1PosBytes : KBytes;
    const uint32_t pid = c.page_ids[pos >> 6];
    const int seg = pid >> kQsaSegShift;
    const int local = (pid & kQsaSegMask) * 64 + (pos & 63);
    return {c.paged_segs->k[seg] + local * KBytes, c.paged_segs->v[seg] + local * VBytes};
  }
}

// Null rows in the speculative lookahead and the last step must give the same
// zeros as an out-of-bounds buffer load, including quantization metadata.
template <class T, int Stride, class Row>
__device__ __forceinline__ T StageRead(__amdgpu_buffer_rsrc_t rs, Row row, int end, int base, int offset) {
  if constexpr (std::is_pointer_v<Row>) {
    return row ? *reinterpret_cast<const T*>(row + base + offset) : T{};
  } else {
    const int addr = row >= 0 ? row * Stride + base : end * Stride;
    if constexpr (sizeof(T) == 16) return __builtin_amdgcn_raw_buffer_load_b128(rs, addr, offset, 0);
    else if constexpr (sizeof(T) == 8) return __builtin_amdgcn_raw_buffer_load_b64(rs, addr, offset, 0);
    else return __builtin_amdgcn_raw_buffer_load_b32(rs, addr, offset, 0);
  }
}

// Q8_0-g32 loader staging buffer (Map == 1): hi=0 owns the lower LoaderDims/2 dims, hi=1 owns the upper
// LoaderDims/2 dims. Halves VMEM traffic and loader VGPRs relative to FP16 StageU4[Vecs].
template <int Vecs = kStageLoaderVecs>
struct StageQ8Buf {
  static constexpr int kHalfVecs = Vecs >> 2;  // 2 on Qwen4 (LoaderDims=64), 4 on Flash-Next (LoaderDims=128)
  static constexpr int kVecs = Vecs >> 1;      // 4 on Qwen4, 8 on Flash-Next
  StageU4 q[kVecs];
  uint32_t sa = 0;
  uint32_t sb = 0;
};
template <int Vecs = kStageLoaderVecs, int LoaderDims = kStageLoaderDims>
__device__ __forceinline__ void StageLoadQ8(StageQ8Buf<Vecs>& buf, __amdgpu_buffer_rsrc_t rs, int end,
                                            auto pa, auto pb, int g, int slice, int hi) {
  constexpr int kHalfVecs = StageQ8Buf<Vecs>::kHalfVecs;
  constexpr int kPosBytes = (int)kQsaQ8PosBytes;
  constexpr int kHeadBytes = (int)kQsaQ8HeadBytes;
  const int q_base = g * kHeadBytes + slice * LoaderDims + hi * (LoaderDims >> 1);
  const int s_base = g * kHeadBytes + kHeadDim +
                     (kHalfVecs == 2 ? slice * 4 : (slice * 4 + hi * 2) * 2);
#pragma unroll
  for (int i = 0; i < kHalfVecs; ++i)
    buf.q[i] = StageRead<StageU4, kPosBytes>(rs, pa, end, q_base, i * 16);
  buf.sa = StageRead<uint32_t, kPosBytes>(rs, pa, end, s_base, 0);
#pragma unroll
  for (int i = 0; i < kHalfVecs; ++i)
    buf.q[kHalfVecs + i] = StageRead<StageU4, kPosBytes>(rs, pb, end, q_base, i * 16);
  buf.sb = StageRead<uint32_t, kPosBytes>(rs, pb, end, s_base, 0);
}
__device__ __forceinline__ StageU4 QsaQ8Unpack8ToU4(uint32_t w0, uint32_t w1, _Float16 scale) {
  const uint2 a = QsaQ8Unpack4(w0, scale), b = QsaQ8Unpack4(w1, scale);
  return StageU4{a.x, a.y, b.x, b.y};
}
template <int Vecs, int LoaderDims>
__device__ __forceinline__ void StageStoreKQ8(_Float16 (*kst)[kStageKPad], const StageQ8Buf<Vecs>& buf,
                                              int slice, int lane) {
  constexpr int kHalfVecs = StageQ8Buf<Vecs>::kHalfVecs;
  const int lo = lane & 15, hi = lane >> 4;
  const int d_base = slice * LoaderDims + hi * (LoaderDims >> 1);
  auto scale_of = [&](uint32_t s, int c) -> _Float16 {
    uint16_t bits;
    if constexpr (kHalfVecs == 2) bits = static_cast<uint16_t>(hi ? (s >> 16) : (s & 0xffffu));
    else bits = static_cast<uint16_t>((c >= 2) ? (s >> 16) : (s & 0xffffu));
    return __builtin_bit_cast(_Float16, bits);
  };
#pragma unroll
  for (int c = 0; c < kHalfVecs; ++c) {
    const int d0 = d_base + c * 16;
    const _Float16 sca = scale_of(buf.sa, c);
    const StageU4 ra = buf.q[c];
    *reinterpret_cast<StageU4*>(&kst[lo][d0]) = QsaQ8Unpack8ToU4(ra[0], ra[1], sca);
    *reinterpret_cast<StageU4*>(&kst[lo][d0 + 8]) = QsaQ8Unpack8ToU4(ra[2], ra[3], sca);
    const _Float16 scb = scale_of(buf.sb, c);
    const StageU4 rb = buf.q[kHalfVecs + c];
    *reinterpret_cast<StageU4*>(&kst[16 + lo][d0]) = QsaQ8Unpack8ToU4(rb[0], rb[1], scb);
    *reinterpret_cast<StageU4*>(&kst[16 + lo][d0 + 8]) = QsaQ8Unpack8ToU4(rb[2], rb[3], scb);
  }
}
template <int Vecs, int LoaderDims>
__device__ __forceinline__ void StageStoreVQ8(_Float16 (*vt)[kUnionPad], const StageQ8Buf<Vecs>& buf,
                                              int slice, int lane) {
  constexpr int kHalfVecs = StageQ8Buf<Vecs>::kHalfVecs;
  auto vt32 = reinterpret_cast<uint32_t(*)[kUnionPad / 2]>(vt);
  const int lo = lane & 15, hi = lane >> 4, odd = lo & 1;
  const int d_base = slice * LoaderDims + hi * (LoaderDims >> 1);
  auto emit_packed = [&](const StageU4& v, int d0, int col32) {
    const int row0 = d0 + (odd << 2);
    const uint32_t mine0 = odd ? v[2] : v[0], send0 = odd ? v[0] : v[2];
    const uint32_t peer0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)send0, 0xb1, 0xf, 0xf, true);
    const uint32_t lo0 = odd ? peer0 : mine0, hi0 = odd ? mine0 : peer0;
    vt32[row0 + 0][col32] = (lo0 & 0xffffu) | (hi0 << 16);
    vt32[row0 + 1][col32] = (lo0 >> 16) | (hi0 & 0xffff0000u);
    const uint32_t mine1 = odd ? v[3] : v[1], send1 = odd ? v[1] : v[3];
    const uint32_t peer1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)send1, 0xb1, 0xf, 0xf, true);
    const uint32_t lo1 = odd ? peer1 : mine1, hi1 = odd ? mine1 : peer1;
    vt32[row0 + 2][col32] = (lo1 & 0xffffu) | (hi1 << 16);
    vt32[row0 + 3][col32] = (lo1 >> 16) | (hi1 & 0xffff0000u);
  };
  auto scale_of = [&](uint32_t s, int c) -> _Float16 {
    uint16_t bits;
    if constexpr (kHalfVecs == 2) bits = static_cast<uint16_t>(hi ? (s >> 16) : (s & 0xffffu));
    else bits = static_cast<uint16_t>((c >= 2) ? (s >> 16) : (s & 0xffffu));
    return __builtin_bit_cast(_Float16, bits);
  };
  const int col0 = QsaStageVPackedCol32(hi, lo, 0);
  const int col1 = QsaStageVPackedCol32(hi, lo, 1);
#pragma unroll
  for (int c = 0; c < kHalfVecs; ++c) {
    const int d0 = d_base + c * 16;
    // Flip (pa, pb) emit order when hi == 1 so all 32 lanes hit 32 distinct LDS banks (zero 2-way conflicts).
    const uint32_t s0 = hi ? buf.sb : buf.sa;
    const StageU4 r0 = hi ? buf.q[kHalfVecs + c] : buf.q[c];
    const _Float16 sc0 = scale_of(s0, c);
    emit_packed(QsaQ8Unpack8ToU4(r0[0], r0[1], sc0), d0, col0);
    emit_packed(QsaQ8Unpack8ToU4(r0[2], r0[3], sc0), d0 + 8, col0);
    const uint32_t s1 = hi ? buf.sa : buf.sb;
    const StageU4 r1 = hi ? buf.q[c] : buf.q[kHalfVecs + c];
    const _Float16 sc1 = scale_of(s1, c);
    emit_packed(QsaQ8Unpack8ToU4(r1[0], r1[1], sc1), d0, col1);
    emit_packed(QsaQ8Unpack8ToU4(r1[2], r1[3], sc1), d0 + 8, col1);
  }
}
// Affine Q4_1-g32 V loader staging buffer (Map == 1): each 16 dims pack into 8 bytes (StageU2).
template <int Vecs = kStageLoaderVecs>
struct StageQ4_1Buf {
  static constexpr int kHalfVecs = Vecs >> 2;
  static constexpr int kVecs = Vecs >> 1;
  StageU2 q[kVecs];
  uint32_t sa = 0, sb = 0, ma = 0, mb = 0;
};
template <int Vecs = kStageLoaderVecs, int LoaderDims = kStageLoaderDims>
__device__ __forceinline__ void StageLoadQ4_1(StageQ4_1Buf<Vecs>& buf, __amdgpu_buffer_rsrc_t rs, int end,
                                              auto pa, auto pb, int g, int slice, int hi) {
  constexpr int kHalfVecs = StageQ4_1Buf<Vecs>::kHalfVecs;
  constexpr int kPosBytes = (int)kQsaQ4_1PosBytes;
  constexpr int kHeadBytes = (int)kQsaQ4_1HeadBytes;
  const int q_base = g * kHeadBytes + (slice * LoaderDims + hi * (LoaderDims >> 1)) / 2;
  const int meta_off = (kHalfVecs == 2 ? slice * 4 : (slice * 4 + hi * 2) * 2);
  const int s_base = g * kHeadBytes + (int)kQsaQ4_1ScaleOffset + meta_off;
  const int m_base = g * kHeadBytes + (int)kQsaQ4_1MinOffset + meta_off;
#pragma unroll
  for (int i = 0; i < kHalfVecs; ++i)
    buf.q[i] = StageRead<StageU2, kPosBytes>(rs, pa, end, q_base, i * 8);
  buf.sa = StageRead<uint32_t, kPosBytes>(rs, pa, end, s_base, 0);
  buf.ma = StageRead<uint32_t, kPosBytes>(rs, pa, end, m_base, 0);
#pragma unroll
  for (int i = 0; i < kHalfVecs; ++i)
    buf.q[kHalfVecs + i] = StageRead<StageU2, kPosBytes>(rs, pb, end, q_base, i * 8);
  buf.sb = StageRead<uint32_t, kPosBytes>(rs, pb, end, s_base, 0);
  buf.mb = StageRead<uint32_t, kPosBytes>(rs, pb, end, m_base, 0);
}
__device__ __forceinline__ StageU4 QsaQ4_1Unpack8ToU4(uint32_t word, _Float16 scale, _Float16 minv) {
  const uint4 u = QsaQ4_1Unpack8(word, scale, minv);
  return StageU4{u.x, u.y, u.z, u.w};
}
template <int Vecs, int LoaderDims>
__device__ __forceinline__ void StageStoreVQ4_1(_Float16 (*vt)[kUnionPad], const StageQ4_1Buf<Vecs>& buf,
                                                int slice, int lane) {
  constexpr int kHalfVecs = StageQ4_1Buf<Vecs>::kHalfVecs;
  auto vt32 = reinterpret_cast<uint32_t(*)[kUnionPad / 2]>(vt);
  const int lo = lane & 15, hi = lane >> 4, odd = lo & 1;
  const int d_base = slice * LoaderDims + hi * (LoaderDims >> 1);
  auto emit_packed = [&](const StageU4& v, int d0, int col32) {
    const int row0 = d0 + (odd << 2);
    const uint32_t mine0 = odd ? v[2] : v[0], send0 = odd ? v[0] : v[2];
    const uint32_t peer0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)send0, 0xb1, 0xf, 0xf, true);
    const uint32_t lo0 = odd ? peer0 : mine0, hi0 = odd ? mine0 : peer0;
    vt32[row0 + 0][col32] = (lo0 & 0xffffu) | (hi0 << 16);
    vt32[row0 + 1][col32] = (lo0 >> 16) | (hi0 & 0xffff0000u);
    const uint32_t mine1 = odd ? v[3] : v[1], send1 = odd ? v[1] : v[3];
    const uint32_t peer1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)send1, 0xb1, 0xf, 0xf, true);
    const uint32_t lo1 = odd ? peer1 : mine1, hi1 = odd ? mine1 : peer1;
    vt32[row0 + 2][col32] = (lo1 & 0xffffu) | (hi1 << 16);
    vt32[row0 + 3][col32] = (lo1 >> 16) | (hi1 & 0xffff0000u);
  };
  auto half_of = [&](uint32_t s, int c) -> _Float16 {
    uint16_t bits;
    if constexpr (kHalfVecs == 2) bits = static_cast<uint16_t>(hi ? (s >> 16) : (s & 0xffffu));
    else bits = static_cast<uint16_t>((c >= 2) ? (s >> 16) : (s & 0xffffu));
    return __builtin_bit_cast(_Float16, bits);
  };
  const int col0 = QsaStageVPackedCol32(hi, lo, 0);
  const int col1 = QsaStageVPackedCol32(hi, lo, 1);
#pragma unroll
  for (int c = 0; c < kHalfVecs; ++c) {
    const int d0 = d_base + c * 16;
    const uint32_t s0 = hi ? buf.sb : buf.sa;
    const uint32_t m0 = hi ? buf.mb : buf.ma;
    const StageU2 r0 = hi ? buf.q[kHalfVecs + c] : buf.q[c];
    const _Float16 sc0 = half_of(s0, c), mn0 = half_of(m0, c);
    emit_packed(QsaQ4_1Unpack8ToU4(r0[0], sc0, mn0), d0, col0);
    emit_packed(QsaQ4_1Unpack8ToU4(r0[1], sc0, mn0), d0 + 8, col0);
    const uint32_t s1 = hi ? buf.sa : buf.sb;
    const uint32_t m1 = hi ? buf.ma : buf.mb;
    const StageU2 r1 = hi ? buf.q[c] : buf.q[kHalfVecs + c];
    const _Float16 sc1 = half_of(s1, c), mn1 = half_of(m1, c);
    emit_packed(QsaQ4_1Unpack8ToU4(r1[0], sc1, mn1), d0, col1);
    emit_packed(QsaQ4_1Unpack8ToU4(r1[1], sc1, mn1), d0 + 8, col1);
  }
}
// Map 0: load i of a lane reads dims [8 i, 8 i + 8) of the slice of key `lane` (pa). Map 1: load i reads key
// lo + 16 (i / (Vecs/2)) (pa for i < Vecs/2, pb after) at chunk 2 (i & (Vecs/2 - 1)) + hi (lo = lane & 15,
// hi = lane >> 4), so the two lane halves read neighbouring 16-byte chunks of the same 16 rows: 16 cache
// lines per load, not 32.
template <int Map, int Vecs = kStageLoaderVecs>
__device__ __forceinline__ void StageLoad(StageU4 (&r)[Vecs], __amdgpu_buffer_rsrc_t rs, int end, auto pa, auto pb,
                                          int g, int slice, int hi) {
  constexpr int kHalfVecs = Vecs >> 1;
  constexpr int kSliceBytes = Vecs * 16;  // kStageLoaderDims * 2 bytes
  const int base = g * 512 + slice * kSliceBytes + (Map == 1 ? hi * 16 : 0);
#pragma unroll
  for (int i = 0; i < Vecs; ++i)
    r[i] = StageRead<StageU4, 1024>(rs, Map == 0 || i < kHalfVecs ? pa : pb, end, base,
                                    Map == 0 ? i * 16 : (i & (kHalfVecs - 1)) * 32);
}

__device__ __forceinline__ float DppXor1F(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0xb1, 0xf, 0xf, true));
}
__device__ __forceinline__ float DppXor2F(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x4e, 0xf, 0xf, true));
}

// Wave-uniform SMEM load of the 8 block entries for step j of QsaUnionStage8Kernel.
// Uses s_load_b128 (SMEM, lgkmcnt only, zero vmcnt) so in-flight K(s+1) and V(s+1) VMEM buffer
// loads never drain during keys(s+2). Every tile's u.list span is a multiple of 8 ints (kUnionCap = 2056,
// kUnion8Cap = 4112), so when b0 = j * 8 < nb all 8 ints [b0..b0+7] lie strictly inside u.list.
__device__ __forceinline__ void StageKeys8Scalar(const int* __restrict__ list, int n, int end, int j, int lo,
                                                 int& pa, int& ma, int& pb, int& mb) {
  const int nb = __builtin_amdgcn_readfirstlane(n >> 2);
  const int b0 = __builtin_amdgcn_readfirstlane(j << 3);
  if (b0 >= nb) {
    pa = -1; ma = 0; pb = -1; mb = 0;
    return;
  }
  const int* base = list + b0;
  typedef int StageI4 __attribute__((ext_vector_type(4)));
  StageI4 e0, e1;
  asm volatile(
      "s_load_b128 %0, %2, 0x0\n\t"
      "s_load_b128 %1, %2, 0x10\n\t"
      "s_waitcnt lgkmcnt(0)"
      : "=s"(e0), "=s"(e1)
      : "s"(base)
      : "memory");
  const int ea01 = (lo & 4) ? e0[1] : e0[0], ea23 = (lo & 4) ? e0[3] : e0[2];
  const int ea = (lo & 8) ? ea23 : ea01;
  const int eb01 = (lo & 4) ? e1[1] : e1[0], eb23 = (lo & 4) ? e1[3] : e1[2];
  const int eb = (lo & 8) ? eb23 : eb01;
  const int idxa = (b0 << 2) + lo;
  const int p_a = (ea & 0xffffff) * 4 + (lo & 3);
  pa = (idxa < n && p_a < end) ? p_a : -1;
  ma = (idxa < n) ? (int)((unsigned)ea >> 24) : 0;
  const int idxb = (b0 << 2) + 16 + lo;
  const int p_b = (eb & 0xffffff) * 4 + (lo & 3);
  pb = (idxb < n && p_b < end) ? p_b : -1;
  mb = (idxb < n) ? (int)((unsigned)eb >> 24) : 0;
}

template <int Map, int Vecs, int LoaderDims>
__device__ __forceinline__ void StageStoreV(_Float16 (*vt)[kUnionPad], const StageU4 (&vr)[Vecs],
                                            int slice, int lane) {
  if constexpr (Map == 1) {
    constexpr int kHalfVecs = Vecs >> 1;
    auto vt32 = reinterpret_cast<uint32_t(*)[kUnionPad / 2]>(vt);
    const int lo = lane & 15, hi = lane >> 4, odd = lo & 1;
    auto emit_packed = [&](const StageU4& v, int d0, int col32) {
      const int row0 = d0 + (odd << 2);
      const uint32_t mine0 = odd ? v[2] : v[0], send0 = odd ? v[0] : v[2];
      // quad_perm:[1,0,3,2] (0xb1) exchanges lane <-> lane^1 in 1 VALU cycle (zero LDS/bpermute).
      const uint32_t peer0 = (uint32_t)__builtin_amdgcn_mov_dpp((int)send0, 0xb1, 0xf, 0xf, true);
      const uint32_t lo0 = odd ? peer0 : mine0, hi0 = odd ? mine0 : peer0;
      vt32[row0 + 0][col32] = (lo0 & 0xffffu) | (hi0 << 16);
      vt32[row0 + 1][col32] = (lo0 >> 16) | (hi0 & 0xffff0000u);
      const uint32_t mine1 = odd ? v[3] : v[1], send1 = odd ? v[1] : v[3];
      const uint32_t peer1 = (uint32_t)__builtin_amdgcn_mov_dpp((int)send1, 0xb1, 0xf, 0xf, true);
      const uint32_t lo1 = odd ? peer1 : mine1, hi1 = odd ? mine1 : peer1;
      vt32[row0 + 2][col32] = (lo1 & 0xffffu) | (hi1 << 16);
      vt32[row0 + 3][col32] = (lo1 >> 16) | (hi1 & 0xffff0000u);
    };
#pragma unroll
    for (int j = 0; j < kHalfVecs; ++j) {
      const int d0 = slice * LoaderDims + j * 16 + hi * 8;
      const StageU4 va = hi ? vr[j + kHalfVecs] : vr[j];
      emit_packed(va, d0, QsaStageVPackedCol32(hi, lo, 0));
      const StageU4 vb = hi ? vr[j] : vr[j + kHalfVecs];
      emit_packed(vb, d0, QsaStageVPackedCol32(hi, lo, 1));
    }
  } else {
#pragma unroll
    for (int i = 0; i < Vecs; ++i)
#pragma unroll
      for (int k = 0; k < 8; ++k)
        reinterpret_cast<unsigned short(*)[kUnionPad]>(vt)[slice * LoaderDims + QsaStageChunkOf(Map, lane, i, Vecs) * 8 + k]
                                                          [QsaStageKeyOf(Map, lane, i, Vecs)] =
            (unsigned short)(vr[i][k >> 1] >> (16 * (k & 1)));
  }
}

template <int M, int MTiles, int D2, int Waves>
__device__ __forceinline__ void QsaStageGateEpilogue(const QsaArgs& q, unsigned char* smem, const float* sums,
                                                     const F8 (&out)[MTiles][D2], int r0, int rows, int g,
                                                     int wave, int lane) {
  auto gated = reinterpret_cast<_Float16(*)[256]>(smem);
  constexpr int kWaveDims = 256 / Waves;
#pragma unroll
  for (int m3 = 0; m3 < MTiles; ++m3)
#pragma unroll
    for (int d2 = 0; d2 < D2; ++d2)
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int m = m3 * 16 + FragmentRow(z), row = m / kQsaGqa, h = g * kQsaGqa + m % kQsaGqa;
        const int d = wave * kWaveDims + d2 * 16 + (lane & 15);
        if (row < rows) {
          const float context = out[m3][d2][z] / sums[m];
          const float gate = Sigmoid(q.q[((size_t)(r0 + row) * kQHeads + h) * 512 + 256 + d]);
          const float x = context * gate;
#ifdef QWEN4_MODEL_TARGET
          if (!q.suh_o) {
            q.xh_o[OutProjIndex(r0 + row, h * 256 + d, q.pack_rows, q.pack_off)] = __float2half(x);
          } else
#endif
          gated[m][d] = (_Float16)(RoundH(x) * __half2float(q.suh_o[h * 256 + d]));
        }
      }
#ifdef QWEN4_MODEL_TARGET
  if (!q.suh_o) return;
#endif
  StageBarrier();
  for (int job = wave; job < 2 * M; job += Waves) {
    const int m = job >> 1, half = job & 1, row = m / kQsaGqa, h = g * kQsaGqa + m % kQsaGqa;
    if (row >= rows) continue;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (float)gated[m][half * 128 + lane * 4 + i];
    Wht128Dpp(v);  // Wht128's bits; the row test is wave-uniform, so every lane runs it
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q.xh_o[OutProjIndex(r0 + row, h * 256 + half * 128 + lane * 4 + i, q.pack_rows, q.pack_off)] =
          __float2half(v[i] * kHadNorm);
  }
}

template <bool Gate = true, int Mut = 0, int Map = 1, int KvLayout = kQsaKvLayoutFp16, bool Paged = false>
__global__ void __launch_bounds__(256) QsaUnionStageKernel(QsaPrefill a, QsaUnion u) {
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  static_assert(Map == 1 || KvLayout == kQsaKvLayoutFp16, "quantized union stage requires Map == 1");
  __shared__ __attribute__((aligned(16))) unsigned char smem[kStageLoopBytes];
  __shared__ int slist[kUnionCap];
  __shared__ float maxima[kUnionM], sums[kUnionM], scale[kUnionM];
  // Key positions and masks of steps s .. s + 2 live at once (slot s & 3).
  __shared__ int keypos[4][kUnionKeys], keymask[4][kUnionKeys], stepmask[4];
  auto score = reinterpret_cast<float(*)[kUnionKeys]>(smem);
  auto phi = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnionScoreBytes);
  auto vt = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnionScoreBytes + kUnionPhiBytes);
  auto kst = reinterpret_cast<_Float16(*)[kStageKPad]>(smem + kUnionLoopBytes);
  const QsaArgs q = a.input;
  const int tile = blockIdx.y, g = blockIdx.x, r0 = tile * kUnionRows;
  const int t = threadIdx.x, lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int rows = min(kUnionRows, q.R - r0);
  const int n = u.count[tile] * 4, steps = (n + kUnionKeys - 1) / kUnionKeys, end = q.pos0 + q.R;
  const int* list = u.list + (size_t)tile * kUnionCap;
  for (int i = t; i < n / 4; i += 256) slist[i] = list[i];
  if (t < kUnionM) { maxima[t] = -INFINITY; sums[t] = 0.f; }
  F8 out[kUnionMTiles][2] = {};
  auto pv = [&](int s) {
    if constexpr (Mut == 4) return;
    const int sm = stepmask[s & 3];
#pragma unroll
    for (int m3 = 0; m3 < kUnionMTiles; ++m3) {
      if (!(sm & QsaUnionTileMask(m3))) continue;
      F8 high[2] = {};
#pragma unroll
      for (int kk = 0; kk < kUnionKeys; kk += 16) {
        const int k = Mut == 3 ? kUnionKeys - 16 - kk : kk;
        const H16 ah = *reinterpret_cast<const H16*>(&phi[m3 * 16 + (lane & 15)][k]);
#pragma unroll
        for (int d2 = 0; d2 < 2; ++d2) {
          const H16 b = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][k]);
          high[d2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, high[d2]);
        }
      }
#pragma unroll
      for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
        for (int z = 0; z < 8; ++z)
          out[m3][d2][z] = out[m3][d2][z] * scale[m3 * 16 + FragmentRow(z)] + high[d2][z];
    }
  };
  if (wave >= kStageWaves - kStageLoaders) {
    // Loaders: wave (2 * kUnionMTiles) + slice holds dims [slice * kStageLoaderDims, +kStageLoaderDims) of the 32 keys.
    const int slice = wave - (kStageWaves - kStageLoaders), lo = lane & 15, hi = lane >> 4;
    constexpr bool kQuantK = (KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1);
    const auto krs = kQuantK ? StageRsrcQ8(q.c.k, end) : StageRsrc(q.c.k, end);
    const auto vrs = KvLayout == kQsaKvLayoutQ8Q4_1
                         ? StageRsrcQ4_1(q.c.v, end)
                         : (KvLayout == kQsaKvLayoutQ8 ? StageRsrcQ8(q.c.v, end) : StageRsrc(q.c.v, end));
    auto key_of = [&](int i) { return QsaStageKeyOf(Map, lane, i, kStageLoaderVecs); };
    auto chunk_of = [&](int i) { return QsaStageChunkOf(Map, lane, i, kStageLoaderVecs); };
    using KLoaderBuf = std::conditional_t<kQuantK, StageQ8Buf<kStageLoaderVecs>, StageU4[kStageLoaderVecs]>;
    using VLoaderBuf = std::conditional_t<KvLayout == kQsaKvLayoutQ8Q4_1, StageQ4_1Buf<kStageLoaderVecs>,
                                          std::conditional_t<KvLayout == kQsaKvLayoutQ8, StageQ8Buf<kStageLoaderVecs>,
                                                             StageU4[kStageLoaderVecs]>>;
    KLoaderBuf kr;
    VLoaderBuf vr;
    using KeyRows = StageKeyRows<Paged>;
    KeyRows ka, kb;  // the StageLoad positions of kr
    auto publish = [&](int j, int pos, int mask) {
      if (slice == 0) {
        keypos[j & 3][lane] = pos; keymask[j & 3][lane] = mask;
        int km = mask;
        km |= __builtin_amdgcn_mov_dpp(km, 0xb1, 0xf, 0xf, true);
        km |= __builtin_amdgcn_mov_dpp(km, 0x4e, 0xf, 0xf, true);
        km |= __shfl_xor(km, 4);
        km |= __shfl_xor(km, 8);
        km |= __shfl_xor(km, 16);
        if (lane == 0) stepmask[j & 3] = km;
      }
    };
    // The StageLoad positions of step j; publishes key `lane` of step j.
    auto keys = [&](int j, KeyRows& akey, KeyRows& bkey) {
      int pa, pb, ma, mb;
      StageKey(slist, n, end, j, Map == 0 ? lane : lo, pa, ma);
      if (Map == 1) StageKey(slist, n, end, j, 16 + lo, pb, mb);
      else { pb = pa; mb = ma; }
      publish(j, Map == 1 && hi ? pb : pa, Map == 1 && hi ? mb : ma);
      akey = StageRows<Paged, KvLayout>(q.c, pa);
      bkey = StageRows<Paged, KvLayout>(q.c, pb);
    };
    auto load_k = [&](KeyRows pa, KeyRows pb) {
      if constexpr (kQuantK) StageLoadQ8<kStageLoaderVecs, kStageLoaderDims>(kr, krs, end, pa.k, pb.k, g, slice, hi);
      else StageLoad<Map>(kr, krs, end, pa.k, pb.k, g, slice, hi);
    };
    auto load_v = [&](KeyRows pa, KeyRows pb) {
      if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) StageLoadQ4_1<kStageLoaderVecs, kStageLoaderDims>(vr, vrs, end, pa.v, pb.v, g, slice, hi);
      else if constexpr (KvLayout == kQsaKvLayoutQ8) StageLoadQ8<kStageLoaderVecs, kStageLoaderDims>(vr, vrs, end, pa.v, pb.v, g, slice, hi);
      else StageLoad<Map>(vr, vrs, end, pa.v, pb.v, g, slice, hi);
    };
    auto store_k = [&] {
      if constexpr (kQuantK) {
        StageStoreKQ8<kStageLoaderVecs, kStageLoaderDims>(kst, kr, slice, lane);
      } else {
#pragma unroll
        for (int i = 0; i < kStageLoaderVecs; ++i)
          *reinterpret_cast<StageU4*>(&kst[key_of(i)][slice * kStageLoaderDims + chunk_of(i) * 8]) = kr[i];
      }
    };
    auto store_v = [&] {
      if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) StageStoreVQ4_1<kStageLoaderVecs, kStageLoaderDims>(vt, vr, slice, lane);
      else if constexpr (KvLayout == kQsaKvLayoutQ8) StageStoreVQ8<kStageLoaderVecs, kStageLoaderDims>(vt, vr, slice, lane);
      else StageStoreV<Map, kStageLoaderVecs, kStageLoaderDims>(vt, vr, slice, lane);
    };
    StageBarrier();  // slist
    KeyRows a0, b0, a1, b1;
    keys(0, a0, b0);
    keys(1, a1, b1);
    load_k(a0, b0);
    store_k();
    load_v(a0, b0);
    load_k(ka = a1, kb = b1);
    StageBarrier();
    for (int s = 0; s < steps; ++s) {
      // QK phase: V(s) to LDS, V(s + 1) loads (the positions of K(s + 1)), keys of step s + 2.
      store_v();
      KeyRows a2, b2;
      keys(s + 2, a2, b2);
      load_v(ka, kb);
      StageBarrier();
      // Softmax phase: K(s + 1) to LDS, K(s + 2) loads.
      store_k();
      load_k(ka = a2, kb = b2);
      StageBarrier();
      pv(s);
      StageBarrier();
    }
  } else {
    // Every compute wave (0 .. 2 * kUnionMTiles - 1) owns one QK tile and one softmax slice: zero idle waves.
    const int mt = wave >> 1, nt = wave & 1;
    const int qm = mt * 16 + (lane & 15), qrow = qm / kQsaGqa, qhead = qm % kQsaGqa;
    const size_t qi = ((size_t)(r0 + min(qrow, rows - 1)) * kQHeads + g * kQsaGqa + qhead) * 256;
    H16 qf[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) qf[c] = HalfFragment(a.q_hi + qi + c * 16);
    unsigned rowpack = 0;
#pragma unroll
    for (int z = 0; z < 8; ++z) rowpack |= (unsigned)((mt * 16 + FragmentRow(z)) / kQsaGqa) << (4 * z);
    StageBarrier();  // slist
    StageBarrier();
    for (int s = 0; s < steps; ++s) {
      const int slot = s & 3, sm = stepmask[slot];
      if (Mut != 4 && (sm & QsaUnionTileMask(mt))) {
        const int key = nt * 16 + (lane & 15);
        const _Float16* kp = kst[key];
        H16 kb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) kb[c] = *reinterpret_cast<const H16*>(kp + c * 16);
        F8 high = {};
#pragma unroll
        for (int cc = 0; cc < 16; ++cc) {
          const int c = Mut == 1 && cc < 2 ? 1 - cc : cc;
          high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[c], kb[c & 3], high);
          if (c + 4 < 16) kb[c & 3] = *reinterpret_cast<const H16*>(kp + (c + 4) * 16);
          __builtin_amdgcn_sched_barrier(0);
        }
        const int pos = keypos[slot][key], km = Mut == 2 && key == kUnionKeys - 1 ? 0 : keymask[slot][key];
        unsigned rz = rowpack;
        asm volatile("" : "+v"(rz));
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = mt * 16 + FragmentRow(z), row = rz >> (4 * z) & 15;
          const bool visible = (pos >= 0) & (row < rows) & ((km >> row & 1) != 0) & (pos <= q.pos0 + r0 + row);
          score[m][key] = visible ? high[z] * .0625f : -INFINITY;
        }
      }
      StageBarrier();
      if (Mut != 4 && t < 4 * kUnionM && (sm & QsaUnionTileMask(t >> 6))) {
        const int m = t >> 2, part = t & 3;
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, score[m][part * 8 + i]);
        maximum = fmaxf(maximum, __shfl_xor(maximum, 1));
        maximum = fmaxf(maximum, __shfl_xor(maximum, 2));
        const float old_max = maxima[m], new_max = fmaxf(old_max, maximum);
        const float base = new_max == -INFINITY ? 0.f : new_max;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = part * 8 + i;
          const float p = __expf(score[m][col] - base);
          phi[m][col] = (_Float16)p;
          sum += p;
        }
        sum += __shfl_xor(sum, 1);
        sum += __shfl_xor(sum, 2);
        if (part == 0) {
          const float s = old_max == -INFINITY ? 0.f : __expf(old_max - base);
          maxima[m] = new_max; scale[m] = s; sums[m] = sums[m] * s + sum;
        }
      }
      StageBarrier();
      pv(s);
      StageBarrier();
    }
  }
  if constexpr (!Gate) {
#pragma unroll
    for (int m3 = 0; m3 < kUnionMTiles; ++m3)
#pragma unroll
      for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = m3 * 16 + FragmentRow(z), row = m / kQsaGqa, head = m % kQsaGqa;
          const int d = wave * 32 + d2 * 16 + (lane & 15);
          if (row < rows)
            a.context[((size_t)(r0 + row) * kQHeads + g * kQsaGqa + head) * 256 + d] = out[m3][d2][z] / sums[m];
        }
    return;
  }
  QsaStageGateEpilogue<kUnionM, kUnionMTiles, 2, kStageWaves>(q, smem, sums, out, r0, rows, g, wave, lane);
}

// 8-row 8-wave QSA union prefill for Qwen4 (kQsaGqa = 8, M = 64, 4 compute + 4 loader waves)
// and Flash-Next (kQsaGqa = 12, M = 96, 6 compute + 2 loader waves, 59,536 B static LDS <= 64 KiB).
// Shares one key union across 8 consecutive rows instead of 4, cutting K+V global traffic and
// barriers while keeping 8 waves/WGP: each compute wave owns 1 M-tile x both key-tiles 0..1
// and reuses q fragments across two independent WMMA accumulators h0/h1.
constexpr int kUnion8Rows = 8;
constexpr int kUnion8Cap = kUnion8Rows * kSelBlocks + 2 * kUnion8Rows;
constexpr int kUnion8M = kUnion8Rows * kQsaGqa;
constexpr int kUnion8MTiles = kUnion8M / 16;
static_assert((kQsaGqa == 8 && kUnion8M == 64 && kUnion8MTiles == 4) ||
              (kQsaGqa == 12 && kUnion8M == 96 && kUnion8MTiles == 6));
static_assert(kUnion8Cap == 2 * kUnionCap);
constexpr int kUnion8ScoreBytes = kUnion8M * kUnionKeys * 4;
constexpr int kUnion8PhiBytes = kUnion8M * kUnionPad * 2;
constexpr int kUnion8LoopBytes = kUnion8ScoreBytes + kUnion8PhiBytes + kUnionVtBytes;
constexpr int kStage8LoopBytes = kUnion8LoopBytes + kStageKBytes;
static_assert(kUnion8M * 256 * 2 <= kStage8LoopBytes);
constexpr int kStage8Waves = kQsaStageWaves;
constexpr int kStage8Loaders = QsaStage8LoadersForMTiles(kUnion8MTiles);
constexpr int kStage8LoaderDims = QsaStageLoaderDims(kStage8Loaders);
constexpr int kStage8LoaderVecs = QsaStageLoaderVecs(kStage8Loaders);
static_assert((kStage8Loaders == 4 && kStage8LoaderDims == 64 && kStage8LoaderVecs == 8) ||
              (kStage8Loaders == 2 && kStage8LoaderDims == 128 && kStage8LoaderVecs == 16));
static_assert(kUnion8MTiles + kStage8Loaders == kStage8Waves);

// Build the 8-row union list in u.list (reusing QsaUnionListInts(R) storage with zero extra VRAM).
// Each mask[b] byte holds the exact 8-bit row mask; blocks are bucket-sorted by the 4-bit M-tile
// mask (15 down to 1) so inactive M-tiles skip QK, softmax, and PV cleanly.
__global__ void __launch_bounds__(256) QsaUnionBuild8Kernel(QsaArgs a, QsaUnion u) {
  extern __shared__ unsigned char mask[];
  __shared__ int cnt[16][256], total[16], base[16];
  const int tile = blockIdx.x, r0 = tile * kUnion8Rows, t = threadIdx.x;
  const int rows = min(kUnion8Rows, a.R - r0);
  const int blocks = (a.pos0 + r0 + rows - 1) / 4 + 1;
  for (int b = t; b < blocks; b += 256) mask[b] = 0;
  __syncthreads();
  for (int i = 0; i < rows; ++i) {
    const int r = r0 + i, p = a.pos0 + r, ns = a.nsel[r];
    const unsigned char bit = (unsigned char)(1u << i);
    if (ns < 0) {
      for (int b = t; b <= p / 4; b += 256) mask[b] |= bit;
    } else {
      for (int s = t; s < ns; s += 256) mask[a.sel[(size_t)r * kSelBlocks + s]] |= bit;
      for (int b = (p + 1) / 4 + t; b <= p / 4; b += 256) mask[b] |= bit;
    }
    __syncthreads();
  }
  const int active = min(256, blocks), span = (blocks + 255) / 256, b0 = t * span, b1 = min(blocks, b0 + span);
  if (t < active) { for (int tm = 0; tm < 16; ++tm) cnt[tm][t] = 0; for (int b = b0; b < b1; ++b) ++cnt[QsaUnion8TileMaskOf(mask[b])][t]; }
  __syncthreads();
  if (t < 16) {
    int run = 0;
    for (int i = 0; i < active; ++i) { const int c = cnt[t][i]; cnt[t][i] = run; run += c; }
    total[t] = run;
  }
  __syncthreads();
  if (t == 0) {
    int run = 0;
    for (int tm = 15; tm >= 1; --tm) { base[tm] = run; run += total[tm]; }
    u.count[tile] = run;
  }
  __syncthreads();
  int* list = u.list + (size_t)tile * kUnion8Cap;
  if (t < active) for (int b = b0; b < b1; ++b) {
    const unsigned char m = mask[b];
    if (m) {
      const int tm = QsaUnion8TileMaskOf(m);
      list[base[tm] + cnt[tm][t]++] = b | (int)((unsigned)m << 24);
    }
  }
}

template <bool Gate = true, int Mut = 0, int Map = 1, int KvLayout = kQsaKvLayoutFp16, bool Paged = false>
__global__ void __launch_bounds__(256) QsaUnionStage8Kernel(QsaPrefill a, QsaUnion u) {
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  static_assert(Map == 1 || KvLayout == kQsaKvLayoutFp16, "quantized union stage8 requires Map == 1");
  __shared__ __attribute__((aligned(16))) unsigned char smem[kStage8LoopBytes];
  __shared__ float maxima[kUnion8M], sums[kUnion8M], scale[kUnion8M];
  __shared__ int keypos[4][kUnionKeys], keymask[4][kUnionKeys], stepmask[4];
  auto score = reinterpret_cast<float(*)[kUnionKeys]>(smem);
  auto phi = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnion8ScoreBytes);
  auto vt = reinterpret_cast<_Float16(*)[kUnionPad]>(smem + kUnion8ScoreBytes + kUnion8PhiBytes);
  auto kst = reinterpret_cast<_Float16(*)[kStageKPad]>(smem + kUnion8LoopBytes);
  const QsaArgs q = a.input;
  const int tile = blockIdx.y, g = blockIdx.x, r0 = tile * kUnion8Rows;
  const int t = threadIdx.x, lane = t & 31, wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const int rows = min(kUnion8Rows, q.R - r0);
  const int n = u.count[tile] * 4, steps = (n + kUnionKeys - 1) / kUnionKeys, end = q.pos0 + q.R;
  const int* __restrict__ list = u.list + (size_t)tile * kUnion8Cap;
  if (t < kUnion8M) { maxima[t] = -INFINITY; sums[t] = 0.f; }
  F8 out[kUnion8MTiles][2] = {};
  auto pv = [&](int s) {
    if constexpr (Mut == 4) return;
    const int sm = stepmask[s & 3];
    if (!sm) return;
    // Hoist V fragments per d2 across all 4 M-tiles (4x fewer vt LDS reads, 0 spills) while keeping
    // exact out * scale + high accumulation order (bit-exact on dense rows, KL < 0.004 on prose_3669).
    const int k0 = Mut == 3 ? 16 : 0, k1 = Mut == 3 ? 0 : 16;
#pragma unroll
    for (int d2 = 0; d2 < 2; ++d2) {
      const H16 b0 = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][k0]);
      const H16 b1 = *reinterpret_cast<const H16*>(&vt[wave * 32 + d2 * 16 + (lane & 15)][k1]);
#pragma unroll
      for (int m4 = 0; m4 < kUnion8MTiles; ++m4) {
        if (!(sm & QsaUnionTileMask(m4))) continue;
        F8 high = {};
        const H16 ah0 = *reinterpret_cast<const H16*>(&phi[m4 * 16 + (lane & 15)][k0]);
        high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b0, high);
        const H16 ah1 = *reinterpret_cast<const H16*>(&phi[m4 * 16 + (lane & 15)][k1]);
        high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b1, high);
#pragma unroll
        for (int z = 0; z < 8; ++z)
          out[m4][d2][z] = out[m4][d2][z] * scale[m4 * 16 + FragmentRow(z)] + high[z];
      }
    }
  };
  if (wave >= kStage8Waves - kStage8Loaders) {
    const int slice = wave - (kStage8Waves - kStage8Loaders), lo = lane & 15, hi = lane >> 4;
    constexpr bool kQuantK = (KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1);
    const auto krs = kQuantK ? StageRsrcQ8(q.c.k, end) : StageRsrc(q.c.k, end);
    const auto vrs = KvLayout == kQsaKvLayoutQ8Q4_1
                         ? StageRsrcQ4_1(q.c.v, end)
                         : (KvLayout == kQsaKvLayoutQ8 ? StageRsrcQ8(q.c.v, end) : StageRsrc(q.c.v, end));
    auto key_of = [&](int i) { return QsaStageKeyOf(Map, lane, i, kStage8LoaderVecs); };
    auto chunk_of = [&](int i) { return QsaStageChunkOf(Map, lane, i, kStage8LoaderVecs); };
    using KLoaderBuf = std::conditional_t<kQuantK, StageQ8Buf<kStage8LoaderVecs>, StageU4[kStage8LoaderVecs]>;
    using VLoaderBuf = std::conditional_t<KvLayout == kQsaKvLayoutQ8Q4_1, StageQ4_1Buf<kStage8LoaderVecs>,
                                          std::conditional_t<KvLayout == kQsaKvLayoutQ8, StageQ8Buf<kStage8LoaderVecs>,
                                                             StageU4[kStage8LoaderVecs]>>;
    KLoaderBuf kr;
    VLoaderBuf vr;
    using KeyRows = StageKeyRows<Paged>;
    KeyRows ka, kb;
    auto publish = [&](int j, int pos, int mask) {
      if (slice == 0) {
        keypos[j & 3][lane] = pos; keymask[j & 3][lane] = mask;
        int km = mask;
        km |= __builtin_amdgcn_mov_dpp(km, 0xb1, 0xf, 0xf, true);
        km |= __builtin_amdgcn_mov_dpp(km, 0x4e, 0xf, 0xf, true);
        km |= __shfl_xor(km, 4);
        km |= __shfl_xor(km, 8);
        km |= __shfl_xor(km, 16);
        if (lane == 0) stepmask[j & 3] = km;
      }
    };
    // Uniform SMEM s_load of 8 ints/step (lgkmcnt, zero vmcnt) keeps K/V buffer loads in flight.
    auto keys = [&](int j, KeyRows& akey, KeyRows& bkey) {
      int pa, pb, ma, mb;
      if constexpr (Map == 1) {
        StageKeys8Scalar(list, n, end, j, lo, pa, ma, pb, mb);
      } else {
        StageKey(list, n, end, j, lane, pa, ma);
        pb = pa; mb = ma;
      }
      publish(j, Map == 1 && hi ? pb : pa, Map == 1 && hi ? mb : ma);
      akey = StageRows<Paged, KvLayout>(q.c, pa);
      bkey = StageRows<Paged, KvLayout>(q.c, pb);
    };
    auto load_k = [&](KeyRows pa, KeyRows pb) {
      if constexpr (kQuantK) StageLoadQ8<kStage8LoaderVecs, kStage8LoaderDims>(kr, krs, end, pa.k, pb.k, g, slice, hi);
      else StageLoad<Map, kStage8LoaderVecs>(kr, krs, end, pa.k, pb.k, g, slice, hi);
    };
    auto load_v = [&](KeyRows pa, KeyRows pb) {
      if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) StageLoadQ4_1<kStage8LoaderVecs, kStage8LoaderDims>(vr, vrs, end, pa.v, pb.v, g, slice, hi);
      else if constexpr (KvLayout == kQsaKvLayoutQ8) StageLoadQ8<kStage8LoaderVecs, kStage8LoaderDims>(vr, vrs, end, pa.v, pb.v, g, slice, hi);
      else StageLoad<Map, kStage8LoaderVecs>(vr, vrs, end, pa.v, pb.v, g, slice, hi);
    };
    auto store_k = [&] {
      if constexpr (kQuantK) {
        StageStoreKQ8<kStage8LoaderVecs, kStage8LoaderDims>(kst, kr, slice, lane);
      } else {
#pragma unroll
        for (int i = 0; i < kStage8LoaderVecs; ++i)
          *reinterpret_cast<StageU4*>(&kst[key_of(i)][slice * kStage8LoaderDims + chunk_of(i) * 8]) = kr[i];
      }
    };
    auto store_v = [&] {
      if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1) StageStoreVQ4_1<kStage8LoaderVecs, kStage8LoaderDims>(vt, vr, slice, lane);
      else if constexpr (KvLayout == kQsaKvLayoutQ8) StageStoreVQ8<kStage8LoaderVecs, kStage8LoaderDims>(vt, vr, slice, lane);
      else StageStoreV<Map, kStage8LoaderVecs, kStage8LoaderDims>(vt, vr, slice, lane);
    };
    KeyRows a0, b0, a1, b1;
    keys(0, a0, b0);
    keys(1, a1, b1);
    load_k(a0, b0);
    store_k();
    load_v(a0, b0);
    ka = a1;
    kb = b1;
    if constexpr (kStage8LoaderVecs <= 8) load_k(ka, kb);
    StageBarrier();
    for (int s = 0; s < steps; ++s) {
      if constexpr (kStage8LoaderVecs > 8) {
        // Flash-Next (2 loader waves, 16 vecs/wave): keep kr and vr disjoint across barriers
        // so loader waves hold 64 VGPRs (not 128) alongside out[6][2] (96 VGPRs) -> 0 spills.
        store_v();
        load_k(ka, kb);
        StageBarrier();
        store_k();
        load_v(ka, kb);
        keys(s + 2, ka, kb);
        StageBarrier();
        pv(s);
        StageBarrier();
      } else {
        store_v();
        KeyRows a2, b2;
        keys(s + 2, a2, b2);
        load_v(ka, kb);
        StageBarrier();
        store_k();
        load_k(ka = a2, kb = b2);
        StageBarrier();
        pv(s);
        StageBarrier();
      }
    }
  } else {
    // Compute waves: wave = mt (0..kUnion8MTiles-1), owns both key tiles nt=0..1 and reuses q across h0/h1.
    // On Flash-Next (kUnion8MTiles == 6, out[6][2] = 96 VGPRs), keep qf[0..7] in VGPRs and stream
    // q[8..15] from L0 cache (8 KiB/wave = 24 KiB/CU, 100% L0-resident) to keep VGPRs <= 208 with 0 spills.
    constexpr int kQRegs = (kUnion8MTiles > 4) ? 8 : 16;
    const int mt = wave;
    const int qm = mt * 16 + (lane & 15), qrow = qm / kQsaGqa, qhead = qm % kQsaGqa;
    const size_t qi = ((size_t)(r0 + min(qrow, rows - 1)) * kQHeads + g * kQsaGqa + qhead) * 256;
    H16 qf[kQRegs];
#pragma unroll
    for (int c = 0; c < kQRegs; ++c) qf[c] = HalfFragment(a.q_hi + qi + c * 16);
    unsigned rowpack = 0;
#pragma unroll
    for (int z = 0; z < 8; ++z) rowpack |= (unsigned)((mt * 16 + FragmentRow(z)) / kQsaGqa) << (4 * z);
    StageBarrier();
    for (int s = 0; s < steps; ++s) {
      const int slot = s & 3, sm = stepmask[slot];
      if (Mut != 4 && (sm & QsaUnionTileMask(mt))) {
        const int k0 = lane & 15, k1 = 16 + k0;
        const _Float16* kp0 = kst[k0];
        const _Float16* kp1 = kst[k1];
        H16 b0 = *reinterpret_cast<const H16*>(kp0);
        H16 b1 = *reinterpret_cast<const H16*>(kp1);
        H16 q_hi_cur = {};
        F8 h0 = {}, h1 = {};
#pragma unroll
        for (int cc = 0; cc < 16; ++cc) {
          const int c = Mut == 1 && cc < 2 ? 1 - cc : cc;
          if constexpr (kQRegs < 16) {
            if (cc == kQRegs - 1) q_hi_cur = HalfFragment(a.q_hi + qi + kQRegs * 16);
          }
          const H16 qv = (c < kQRegs) ? qf[c < kQRegs ? c : 0] : q_hi_cur;
          h0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qv, b0, h0);
          h1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qv, b1, h1);
          if (cc + 1 < 16) {
            const int cn = Mut == 1 && cc + 1 < 2 ? 1 - (cc + 1) : cc + 1;
            b0 = *reinterpret_cast<const H16*>(kp0 + cn * 16);
            b1 = *reinterpret_cast<const H16*>(kp1 + cn * 16);
            if constexpr (kQRegs < 16) {
              if (cc >= kQRegs) q_hi_cur = HalfFragment(a.q_hi + qi + cn * 16);
            }
          }
          __builtin_amdgcn_sched_barrier(0);
        }
        const int pos0 = keypos[slot][k0], km0 = keymask[slot][k0];
        const int pos1 = keypos[slot][k1], km1 = Mut == 2 && k1 == kUnionKeys - 1 ? 0 : keymask[slot][k1];
        unsigned rz = rowpack;
        asm volatile("" : "+v"(rz));
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = mt * 16 + FragmentRow(z), row = rz >> (4 * z) & 15;
          const bool v0 = (pos0 >= 0) & (row < rows) & ((km0 >> row & 1) != 0) & (pos0 <= q.pos0 + r0 + row);
          const bool v1 = (pos1 >= 0) & (row < rows) & ((km1 >> row & 1) != 0) & (pos1 <= q.pos0 + r0 + row);
          score[m][k0] = v0 ? h0[z] * .0625f : -INFINITY;
          score[m][k1] = v1 ? h1[z] * .0625f : -INFINITY;
        }
      }
      StageBarrier();
      if (Mut != 4 && (sm & QsaUnionTileMask(mt))) {
        const int part = lane & 3;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int m = mt * 16 + half * 8 + (lane >> 2);
          float maximum = -INFINITY;
#pragma unroll
          for (int i = 0; i < 8; ++i) maximum = fmaxf(maximum, score[m][part * 8 + i]);
          maximum = fmaxf(maximum, DppXor1F(maximum));
          maximum = fmaxf(maximum, DppXor2F(maximum));
          const float old_max = maxima[m], new_max = fmaxf(old_max, maximum);
          const float base = new_max == -INFINITY ? 0.f : new_max;
          float sum = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int col = part * 8 + i;
            const float p = __expf(score[m][col] - base);
            phi[m][col] = (_Float16)p;
            sum += p;
          }
          sum += DppXor1F(sum);
          sum += DppXor2F(sum);
          if (part == 0) {
            const float s = old_max == -INFINITY ? 0.f : __expf(old_max - base);
            maxima[m] = new_max; scale[m] = s; sums[m] = sums[m] * s + sum;
          }
        }
      }
      StageBarrier();
      pv(s);
      StageBarrier();
    }
  }
  if constexpr (!Gate) {
#pragma unroll
    for (int m4 = 0; m4 < kUnion8MTiles; ++m4)
#pragma unroll
      for (int d2 = 0; d2 < 2; ++d2)
#pragma unroll
        for (int z = 0; z < 8; ++z) {
          const int m = m4 * 16 + FragmentRow(z), row = m / kQsaGqa, head = m % kQsaGqa;
          const int d = wave * 32 + d2 * 16 + (lane & 15);
          if (row < rows)
            a.context[((size_t)(r0 + row) * kQHeads + g * kQsaGqa + head) * 256 + d] = out[m4][d2][z] / sums[m];
        }
    return;
  }
  QsaStageGateEpilogue<kUnion8M, kUnion8MTiles, 2, kStage8Waves>(q, smem, sums, out, r0, rows, g, wave, lane);
}

// qsa-attn: QsaUnionStageKernel in place of QsaUnionHalfQKernel (same bits). On since its gate of Oct 31
// (token gates 4.05 and 3.05 pass, exact-extend load 6 of 6, cold prefill +2.62% at 32K and +3.86% at 130K);
// a constexpr, so no new CRUCIBLE_* switch. false gives the old kernel.
constexpr bool kQsaUnionStage = true;

inline bool UseQsaUnion8(const QsaPrefill& a) {
  return kQsaUnionStage && a.allow_union8 && !a.q_lo && a.input.R > kUnionRows;
}

// Keep the bitmap path at its measured shapes. Beyond its LDS limit the
// merge emits the same mask buckets, so a prefill cut may span both builders.
template<int Rows>
__global__ void __launch_bounds__(Rows * 32) QsaUnionMergeKernel(QsaArgs a, QsaUnion u) {
  using Merge = QsaUnionMerge<Rows, kSelBlocks>;
  static_assert(sizeof(Merge) <= kUnionMaxLds);
  static_assert(Merge::capacity == (Rows == 4 ? kUnionCap : kUnion8Cap));
  __shared__ Merge merge;
  const int tile = blockIdx.x, r0 = tile * Rows, t = threadIdx.x;
  merge.Load(t, a.pos0 + r0, min(Rows, a.R - r0), a.nsel + r0, a.sel + size_t(r0) * kSelBlocks);
  __syncthreads();
#pragma unroll
  for (int width = 1; width < Rows; width *= 2) {
    merge.MergePairs(t, width);
    __syncthreads();
  }
  merge.CacheEntries(t); __syncthreads();
  merge.Count(t); __syncthreads();
  if (t > 0 && t < 16) merge.Scan(t);
  __syncthreads();
  if (t == 0) u.count[tile] = merge.Bases();
  __syncthreads();
  merge.Emit(t, u.list + size_t(tile) * Merge::capacity);
}

template<int Rows>
inline void LaunchQsaUnionBuild(QsaArgs q, QsaUnion u, hipStream_t stream = nullptr) {
  const int tiles = (q.R + Rows - 1) / Rows, end = q.pos0 + q.R;
  constexpr int kMergeMinEnd = (Rows == kUnion8Rows) ? 49152 : 8192;
  if (!QsaUnionUseBitmap(end) || end > kMergeMinEnd) {
    constexpr int threads = QsaUnionMerge<Rows, kSelBlocks>::threads;
    QsaUnionMergeKernel<Rows><<<tiles, threads, 0, stream>>>(q, u);
  } else if constexpr (Rows == kUnion8Rows) {
    QsaUnionBuild8Kernel<<<tiles, 256, QsaUnionBitmapBytes(end), stream>>>(q, u);
  } else {
    QsaUnionBuildKernel<<<tiles, 256, QsaUnionBitmapBytes(end), stream>>>(q, u);
  }
}

template <bool Gate, int Layout, bool Paged>
inline void LaunchQsaUnionStage(QsaPrefill a, QsaUnion u, hipStream_t stream) {
  const auto q = a.input;
  if (UseQsaUnion8(a)) {
    const int tiles = (q.R + kUnion8Rows - 1) / kUnion8Rows;
    LaunchQsaUnionBuild<kUnion8Rows>(q, u, stream);
    QsaUnionStage8Kernel<Gate, 0, 1, Layout, Paged><<<dim3(2, tiles), 256, 0, stream>>>(a, u);
  } else {
    const int tiles = (q.R + kUnionRows - 1) / kUnionRows;
    LaunchQsaUnionBuild<kUnionRows>(q, u, stream);
    QsaUnionStageKernel<Gate, 0, 1, Layout, Paged><<<dim3(2, tiles), 256, 0, stream>>>(a, u);
  }
}

template <bool Gate, int Layout>
inline void LaunchQsaUnionLayout(QsaPrefill a, QsaUnion u, hipStream_t stream) {
  const auto q = a.input;
  if (!a.q_lo && kQsaUnionStage) {
    if (q.c.page_ids) LaunchQsaUnionStage<Gate, Layout, true>(a, u, stream);
    else LaunchQsaUnionStage<Gate, Layout, false>(a, u, stream);
    return;
  }
  const int tiles = (q.R + kUnionRows - 1) / kUnionRows;
  LaunchQsaUnionBuild<kUnionRows>(q, u, stream);
  if (a.q_lo) {
    QsaUnionFlashKernel<true, Layout><<<dim3(tiles, 2), 256, 0, stream>>>(a, u);
  } else if (q.c.page_ids) {
    QsaUnionFlashKernel<false, Layout><<<dim3(tiles, 2), 256, 0, stream>>>(a, u);
  } else {
    if constexpr (Layout != kQsaKvLayoutFp16) {
      std::fprintf(stderr, "quantized QSA KV requires kQsaUnionStage\n");
      std::abort();
    } else {
      QsaUnionHalfQKernel<Gate><<<dim3(2, tiles), 256, 0, stream>>>(a, u);
      return;
    }
  }
  if constexpr (Gate) QsaPrefillGateKernel<<<dim3(kQHeads, q.R), 256, 0, stream>>>(a);
}

template <bool Gate>
inline void LaunchQsaUnion(QsaPrefill a, QsaUnion u, hipStream_t stream) {
  const int layout = a.input.c.kv_layout;
  if (layout == kQsaKvLayoutQ8Q4_1) LaunchQsaUnionLayout<Gate, kQsaKvLayoutQ8Q4_1>(a, u, stream);
  else if (layout == kQsaKvLayoutQ8) LaunchQsaUnionLayout<Gate, kQsaKvLayoutQ8>(a, u, stream);
  else LaunchQsaUnionLayout<Gate, kQsaKvLayoutFp16>(a, u, stream);
}

inline void LaunchQsaUnionFlash(QsaPrefill a, QsaUnion u, hipStream_t stream = nullptr) {
  LaunchQsaUnion<false>(a, u, stream);
}

inline void LaunchQsaUnionFlashGate(QsaPrefill a, QsaUnion u, hipStream_t stream = nullptr) {
  LaunchQsaUnion<true>(a, u, stream);
}

__global__ void __launch_bounds__(256) QsaGatherKvKernel(QsaCache c, uint4* k, uint4* v, int first, int end) {
  constexpr int vectors = kQsaKvWidth * sizeof(__half) / sizeof(uint4);
  const int pos = first + (blockIdx.x * blockDim.x + threadIdx.x) / vectors;
  if (pos >= end) return;
  const int i = threadIdx.x % vectors;
  const auto row = StageRows<true, kQsaKvLayoutFp16>(c, pos);
  k[pos * vectors + i] = reinterpret_cast<const uint4*>(row.k)[i];
  v[pos * vectors + i] = reinterpret_cast<const uint4*>(row.v)[i];
}

inline void StageQsaWindow(QsaArgs& a, QsaKvWindow& w, hipStream_t stream) {
  const int end = a.pos0 + a.R;
  if (!a.c.page_ids || a.c.kv_layout != kQsaKvLayoutFp16 || end > w.capacity) return;
  constexpr int rows = 256 * sizeof(uint4) / (kQsaKvWidth * sizeof(__half));
  static_assert(rows * kQsaKvWidth * sizeof(__half) == 256 * sizeof(uint4));
  if (end > w.copied) {
    QsaGatherKvKernel<<<(end - w.copied + rows - 1) / rows, 256, 0, stream>>>(
        a.c, reinterpret_cast<uint4*>(w.k), reinterpret_cast<uint4*>(w.v), w.copied, end);
    w.copied = end;
  }
  a.c.k = w.k;
  a.c.v = w.v;
  a.c.page_ids = nullptr;
  a.c.paged_segs = nullptr;
}

// LaunchQsaPrefill with the row-tile union flash in place of the per-row one.
template <class Mark>
inline void LaunchQsaPrefillUnion(QsaPrefill a, QsaUnion u, Mark mark, hipStream_t stream = nullptr,
                                  int skip = 0, QsaKvWindow* window = nullptr) {
  const auto q = a.input;
  if (q.R < 1 || q.R > 2048 || q.pos0 < 0 || q.sstride < (q.pos0 + q.R) / 4
      || !a.context || !a.q_hi || !u.list || !u.count
      || ((q.pos0 + q.R) / 4 > kQsaCandidates && !a.select_scratch)) {
    std::fprintf(stderr, "QSA prefill requires 1..2048 rows and sufficient score storage\n");
    std::abort();
  }
  if (skip < 0 || skip >= q.R || skip % 16) { std::fprintf(stderr, "QSA prefill skip must be a multiple of 16 below R\n"); std::abort(); }
  LaunchQsaPrefillCache(q, stream, true);
  QsaPrefillQueryKernel<2><<<dim3(kQHeads / 2, q.R - skip), 256, 0, stream>>>(a, skip);
  mark("qsa_prep");
  a.input = QsaOutputRows(q, skip);
  const auto out = a.input;
  // Context is dead until the flash stage writes it, so select may keep its
  // query tiles there: QsaQueryTileFloats(R) <= R * 6144 floats.
  LaunchQsaPrefillSelect(out, a.select_scratch, a.context, stream);
  mark("qsa_select");
  // Sparse four- and eight-row unions sort masks differently. Keep the paged
  // engine's four-row reduction order even when K/V now has a flat view.
  if (q.c.page_ids && (q.pos0 + q.R) / 4 > kSelBlocks) a.allow_union8 = false;
  if (window) StageQsaWindow(a.input, *window, stream);
  // The gate runs inside the flash stage, so "qsa_flash" includes it.
  LaunchQsaUnionFlashGate(a, u, stream);
  mark("qsa_flash");
}
#ifdef MODULAR_QSA_TU
void LaunchQsaPrefillUnionCb(QsaPrefill a, QsaUnion u, void (*mark)(void*, const char*), void* ctx,
                             hipStream_t stream = nullptr, int skip = 0, QsaKvWindow* window = nullptr) {
  LaunchQsaPrefillUnion(a, u, [mark, ctx](const char* name) { if (mark) mark(ctx, name); }, stream, skip, window);
}
#endif
#endif  // MODULAR_BUILD && !MODULAR_QSA_TU
}  // namespace crucible::prefill
