// QSA prompt kernels. One flash workgroup shares KV across all twelve GQA
// query heads of one row, including rows with different sparse selections.
#pragma once
#include "../ops.h"
#if !defined(MODULAR_BUILD) || defined(MODULAR_QSA_TU)
#include "prefill_qsa_select.h"
#include "../../gfx1151/prefill_wmma.h"
#endif

namespace crucible::prefill {

struct QsaPrefill {
  QsaArgs input;
  float* context;  // [R][24][256], un-gated fp32 context
  // [R][24][256], low part scaled by 4096. q_lo == nullptr selects fp16 q and
  // fp16 P without their low halves (approved prefill numerics).
  __half *q_hi, *q_lo;
  // QsaSelectScratchFloats(R) floats; required when (pos0 + R) / 4 > kQsaCandidates.
  float* select_scratch = nullptr;
  // Qwen4 !NumericsExact() opt-in: 8-row 8-wave union flash (same selection mask, lower KV bandwidth).
  bool allow_union8 = false;
};

#if defined(MODULAR_BUILD) && !defined(MODULAR_QSA_TU)
void LaunchQsaPrefillCache(const QsaArgs& q, hipStream_t stream = nullptr, bool cache_units = false,
                           bool kv_only = false);
void LaunchQsaPrefillCb(QsaPrefill a, void (*mark)(void*, const char*), void* ctx,
                        hipStream_t stream = nullptr, int skip = 0);
template <class Mark>
inline void LaunchQsaPrefill(QsaPrefill a, Mark mark, hipStream_t stream = nullptr, int skip = 0) {
  auto cb = [](void* p, const char* name) { (*static_cast<Mark*>(p))(name); };
  LaunchQsaPrefillCb(a, cb, &mark, stream, skip);
}
inline void LaunchQsaPrefill(QsaPrefill a, hipStream_t stream = nullptr) {
  LaunchQsaPrefillCb(a, nullptr, nullptr, stream, 0);
}
#else
// Completion interval includes a block that started in an earlier chunk (128 active threads, 4 waves).
template <bool PoolBf16 = kQsaPoolBf16>
__global__ void __launch_bounds__(128) QsaPrefillPoolKernel(QsaArgs a) {
  __shared__ float rot[64], red[4];
  const int b = a.pos0 / 4 + blockIdx.x, j = threadIdx.x;
  if (b >= (a.pos0 + a.R) / 4) return;
  float m = 0.f;
#pragma unroll
  for (int t = 0; t < 4; ++t) m += QsaRawValue(a, b * 4 + t, j);
  const float v = RoundH(m * .25f);
  const float ws = WaveSum(v * v);
  if ((j & 31) == 0) red[j >> 5] = ws;
  __syncthreads();
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss += red[i];
  float val = v * rsqrtf(ss / 128.f + kEps) * a.ik_norm1[j];
  if (j < 64) rot[j] = val;
  float c = 0.f, s = 0.f;
  if (j < kRotDim / 2) {
    int rp = b * 4;
    if (a.mrope) {
      const int pt = a.mrope[4 * rp], ph = a.mrope[4 * rp + 1], pw = a.mrope[4 * rp + 2];
      rp = j % 3 == 1 && j < 33 ? ph : j % 3 == 2 && j < 30 ? pw : pt;
    }
    const float inv = a.rope[j], mul = a.rope[kRopeMul], ang = (float)rp * inv;
    c = cosf(ang) * mul;
    s = sinf(ang) * mul;
  }
  __syncthreads();
  if (j < kRotDim / 2) {
    const float x0 = rot[j], x1 = rot[j + 32];
    rot[j] = x0 * c - x1 * s;
    rot[j + 32] = x1 * c + x0 * s;
  }
  __syncthreads();
  if (j < 64) val = rot[j];
  QsaCachePoolStoreOf<PoolBf16>(a.c, b, j, val);
}

__device__ __forceinline__ H16 HalfFragment(const __half* x) {
  return *reinterpret_cast<const H16*>(x);
}

// Unpack 16 contiguous Q8_0-g32 elements [k..k+15] (always inside group k >> 5) to H16 (_Float16x16).
__device__ __forceinline__ H16 QsaQ8LoadH16Ptr(const uint8_t* head, int k) {
  const uint4 raw = *reinterpret_cast<const uint4*>(head + k);
  const _Float16 scale = static_cast<_Float16>(reinterpret_cast<const __half*>(head + kHeadDim)[k >> 5]);
  const auto a = QsaQ8Unpack4(raw.x, scale), b = QsaQ8Unpack4(raw.y, scale);
  const auto c = QsaQ8Unpack4(raw.z, scale), d = QsaQ8Unpack4(raw.w, scale);
  using U8 = uint32_t __attribute__((ext_vector_type(8)));
  const U8 packed{a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y};
  return __builtin_bit_cast(H16, packed);
}
__device__ __forceinline__ H16 QsaQ8LoadH16(const QsaCache& c, int pos, int group, int k) {
  const uint8_t* head = QsaCacheKPosPtr<kQsaQ8PosBytes>(c, pos) + size_t(group) * kQsaQ8HeadBytes;
  return QsaQ8LoadH16Ptr(head, k);
}

// Each adjacent lane pair loads two tokens of the same 16 dimensions.
// Exchange half the payload, then form pairs of consecutive keys before
// dequantization. Each scale applies to its own token, including a masked tail.
struct QsaQ8ValueTile {
  uint4 data;
  uint32_t scale;
};

__device__ __forceinline__ QsaQ8ValueTile QsaLoadQ8Values(const uint8_t* head) {
  const int chunk = threadIdx.x >> 4;
  return {reinterpret_cast<const uint4*>(head)[chunk],
          reinterpret_cast<const uint16_t*>(head + kHeadDim)[chunk >> 1]};
}

// The four 8-lane groups would all write the same eight banks. XOR bits
// 3..4 into 1..2 to shift the bank by 24, 16 or 8 at a 12-dword pitch.
__device__ __forceinline__ int QsaQ8ValueRow(int d) { return d ^ ((d >> 2) & 6); }

__device__ __forceinline__ void QsaStoreQ8Values(__half (&values)[256][24], QsaQ8ValueTile v) {
  const int t = threadIdx.x, odd = t & 1, col = (t >> 1) & 7;
  const int d0 = (t >> 4) * 16 + odd * 8;
  const auto other = [](uint32_t w) {
    return uint32_t(__builtin_amdgcn_mov_dpp(int(w), 0xb1, 0xf, 0xf, true));
  };
  const uint32_t peer = other(v.scale);
  const auto scales = __builtin_bit_cast(QsaHalf2, odd ? peer | (v.scale << 16) : v.scale | (peer << 16));
  auto emit = [&](uint32_t a, uint32_t b, int d) {
    const uint32_t mine = odd ? b : a, theirs = other(odd ? a : b);
    const uint32_t even_word = odd ? theirs : mine, odd_word = odd ? mine : theirs;
    const auto x = QsaQ8Unpack4(__builtin_amdgcn_perm(odd_word, even_word, 0x05010400u), scales);
    const auto y = QsaQ8Unpack4(__builtin_amdgcn_perm(odd_word, even_word, 0x07030602u), scales);
    auto rows = reinterpret_cast<uint32_t (*)[12]>(values);
    rows[QsaQ8ValueRow(d)][col] = x.x;
    rows[QsaQ8ValueRow(d + 1)][col] = x.y;
    rows[QsaQ8ValueRow(d + 2)][col] = y.x;
    rows[QsaQ8ValueRow(d + 3)][col] = y.y;
  };
  emit(v.data.x, v.data.z, d0);
  emit(v.data.y, v.data.w, d0 + 4);
}

struct QsaQ4_1ValueTile {
  uint2 data;
  uint32_t scale;
  uint32_t minv;
};

__device__ __forceinline__ QsaQ4_1ValueTile QsaLoadQ4_1Values(const uint8_t* head) {
  const int chunk = threadIdx.x >> 4;
  return {reinterpret_cast<const uint2*>(head)[chunk],
          reinterpret_cast<const uint16_t*>(head + kQsaQ4_1ScaleOffset)[chunk >> 1],
          reinterpret_cast<const uint16_t*>(head + kQsaQ4_1MinOffset)[chunk >> 1]};
}

__device__ __forceinline__ void QsaStoreQ4_1Values(__half (&values)[256][24], QsaQ4_1ValueTile v) {
  const int t = threadIdx.x, odd = t & 1, col = (t >> 1) & 7;
  const int d0 = (t >> 4) * 16 + odd * 8;
  const _Float16 sc = __builtin_bit_cast(_Float16, static_cast<uint16_t>(v.scale));
  const _Float16 mn = __builtin_bit_cast(_Float16, static_cast<uint16_t>(v.minv));
  const uint4 lo8 = QsaQ4_1Unpack8(v.data.x, sc, mn);
  const uint4 hi8 = QsaQ4_1Unpack8(v.data.y, sc, mn);
  const auto other = [](uint32_t w) {
    return uint32_t(__builtin_amdgcn_mov_dpp(int(w), 0xb1, 0xf, 0xf, true));
  };
  auto rows = reinterpret_cast<uint32_t (*)[12]>(values);
  auto emit_pair = [&](uint32_t a, uint32_t b, int d) {
    const uint32_t mine = odd ? b : a, theirs = other(odd ? a : b);
    const uint32_t even_u = odd ? theirs : mine, odd_u = odd ? mine : theirs;
    rows[QsaQ8ValueRow(d)][col] = (even_u & 0xffffu) | (odd_u << 16);
    rows[QsaQ8ValueRow(d + 1)][col] = (even_u >> 16) | (odd_u & 0xffff0000u);
  };
  emit_pair(lo8.x, hi8.x, d0);
  emit_pair(lo8.y, hi8.y, d0 + 2);
  emit_pair(lo8.z, hi8.z, d0 + 4);
  emit_pair(lo8.w, hi8.w, d0 + 6);
}

// Packed operands replace hundreds of scalar conversions/loads per WMMA.
// V is transposed once per token tile, with a padded stride for b128 LDS
// reads and reduced bank conflicts. No half conversion of the fp32 softmax.
// LO adds the low halves of q and P (two more WMMAs per product).
template <bool Dense = false, bool LO = true, int KvLayout = kQsaKvLayoutFp16>
__global__ void __launch_bounds__(256) QsaPrefillFlashKernel(QsaPrefill a) {
  static_assert(KvLayout == kQsaKvLayoutFp16 || KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1,
                "unsupported QSA KV layout");
  constexpr bool kQuantK = (KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1);
  constexpr bool kQuantV = (KvLayout == kQsaKvLayoutQ8 || KvLayout == kQsaKvLayoutQ8Q4_1);
  // A dense tile starts at a page boundary. Sparse tiles contain independent four-token blocks.
  constexpr int kBlockRows = Dense ? 64 : 4;
  __shared__ QsaKvPair<KvLayout> blocks[64 / kBlockRows];
  __shared__ float score[16 * 64], maxima[16], sums[16], scale[16];
  __shared__ __half probability[16][64], residual[LO ? 16 : 1][64], values[256][24];
  const QsaArgs q = a.input;
  const int r = Dense ? blockIdx.x * 16 : blockIdx.x;
  const int group = Dense ? blockIdx.y / kQsaGqa : blockIdx.y;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int ns = Dense ? -1 : q.nsel[r];
  const int end = Dense ? q.pos0 + min(r + 16, q.R) : q.pos0 + r + 1;
  const int n = ns < 0 ? end : ns * 4 + end % 4;
  if (threadIdx.x < 16) { maxima[threadIdx.x] = -INFINITY; sums[threadIdx.x] = 0.f; }
  F8 output[2] = {};
  for (int start = 0; start < n; start += 64) {
    const int block = threadIdx.x, first = start + block * kBlockRows;
    if (block < 64 / kBlockRows && first < n) {
      const int pos = QsaKvBlockPosition(q.sel, r, first, ns, end / 4);
      blocks[block] = QsaResolveKv<KvLayout>(q.c, pos, group);
    }
    // The final PV barrier protects the previous descriptors. Publish these before either operand load.
    __syncthreads();
    if (wave < 4) {
      const int head = lane & 15, col = wave * 16 + (lane & 15), index = start + col;
      const size_t qi = Dense ? ((size_t)(r + head) * kQHeads + blockIdx.y) * 256
          : ((size_t)r * kQHeads + group * kQsaGqa + head) * 256;
      const bool valid = Dense ? r + head < q.R : head < kQsaGqa;
      const uint8_t* kp = index < n ? blocks[col / kBlockRows].K(col % kBlockRows) : nullptr;
      F8 high = {}, low = {};
#pragma clang loop unroll_count(kQuantK ? 4 : 1)
      for (int k = 0; k < 256; k += 16) {
        const H16 ah = valid ? HalfFragment(a.q_hi + qi + k) : H16{};
        H16 b = {};
        if (index < n) {
          if constexpr (kQuantK) b = QsaQ8LoadH16Ptr(kp, k);
          else b = HalfFragment(reinterpret_cast<const __half*>(kp) + k);
        }
        high = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, high);
        if constexpr (LO) {
          const H16 al = valid ? HalfFragment(a.q_lo + qi + k) : H16{};
          low = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, b, low);
        }
      }
      F8 dots = high;
      if constexpr (LO) dots = high + low * (1.f / kResidualScale);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        const int m = FragmentRow(z);
        const bool visible = index < n && (!Dense || r + m >= q.R || index <= q.pos0 + r + m);
        score[m * 64 + col] = visible ? dots[z] * .0625f : -INFINITY;
      }
    }
    __syncthreads();
    const int head = threadIdx.x / 16, li = threadIdx.x & 15;
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 4; ++i) maximum = fmaxf(maximum, score[head * 64 + li + i * 16]);
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) maximum = fmaxf(maximum, __shfl_xor(maximum, mask));
    const float new_max = fmaxf(maxima[head], maximum), old_scale = __expf(maxima[head] - new_max);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = li + i * 16;
      const float p = __expf(score[head * 64 + col] - new_max);
      probability[head][col] = __float2half(p);
      if constexpr (LO)
        residual[head][col] = __float2half((p - __half2float(probability[head][col])) * kResidualScale);
      sum += p;
    }
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) sum += __shfl_xor(sum, mask);
    if (li == 0) {
      maxima[head] = new_max; scale[head] = old_scale; sums[head] = sums[head] * old_scale + sum;
    }
    __syncthreads();
    F8 high[2] = {}, low[2] = {};
    // Limit live registers to one value tile while the high and low accumulators overlap.
#pragma clang loop unroll(disable)
    for (int k = 0; k < 64; k += 16) {
      if constexpr (kQuantV) {
        const int col = k + (lane & 15);
        const uint8_t* vp = start + col < n ? blocks[col / kBlockRows].V(col % kBlockRows) : nullptr;
        if constexpr (KvLayout == kQsaKvLayoutQ8Q4_1)
          QsaStoreQ4_1Values(values, vp ? QsaLoadQ4_1Values(vp) : QsaQ4_1ValueTile{});
        else
          QsaStoreQ8Values(values, vp ? QsaLoadQ8Values(vp) : QsaQ8ValueTile{});
      } else {
#pragma clang loop unroll(disable)
        for (int kk = 0; kk < 16; ++kk) {
          const int col = k + kk;
          __half val = __float2half(0.f);
          if (start + col < n) {
            const uint8_t* vp = blocks[col / kBlockRows].V(col % kBlockRows);
            val = reinterpret_cast<const __half*>(vp)[threadIdx.x];
          }
          values[threadIdx.x][kk] = val;
        }
      }
      __syncthreads();
      const H16 ah = HalfFragment(probability[lane & 15] + k);
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        const int d = wave * 16 + part * 128 + (lane & 15);
        const H16 b = HalfFragment(values[kQuantV ? QsaQ8ValueRow(d) : d]);
        high[part] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, high[part]);
        if constexpr (LO) {
          const H16 al = HalfFragment(residual[lane & 15] + k);
          low[part] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, b, low[part]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      F8 pv = high[part];
      if constexpr (LO) pv = high[part] + low[part] * (1.f / kResidualScale);
#pragma unroll
      for (int z = 0; z < 8; ++z) output[part][z] = output[part][z] * scale[FragmentRow(z)] + pv[z];
    }
  }
  __syncthreads();
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int head = FragmentRow(z), d = wave * 16 + part * 128 + (lane & 15);
      if constexpr (Dense) {
        if (r + head < q.R) a.context[((size_t)(r + head) * kQHeads + blockIdx.y) * 256 + d] = output[part][z] / sums[head];
      } else {
        if (head < kQsaGqa) a.context[((size_t)r * kQHeads + group * kQsaGqa + head) * 256 + d] = output[part][z] / sums[head];
      }
    }
  }
}

template <bool LO, int KvLayout>
inline void LaunchQsaFlashSplitLayout(QsaPrefill a, hipStream_t stream) {
  if (a.input.pos0 + a.input.R <= 2048)
    QsaPrefillFlashKernel<true, LO, KvLayout><<<dim3((a.input.R + 15) / 16, kQHeads), 256, 0, stream>>>(a);
  else QsaPrefillFlashKernel<false, LO, KvLayout><<<dim3(a.input.R, kKvHeads), 256, 0, stream>>>(a);
}
template <bool LO>
inline void LaunchQsaFlashSplit(QsaPrefill a, hipStream_t stream) {
  if (a.input.c.kv_layout == kQsaKvLayoutQ8Q4_1) LaunchQsaFlashSplitLayout<LO, kQsaKvLayoutQ8Q4_1>(a, stream);
  else if (a.input.c.kv_layout == kQsaKvLayoutQ8) LaunchQsaFlashSplitLayout<LO, kQsaKvLayoutQ8>(a, stream);
  else LaunchQsaFlashSplitLayout<LO, kQsaKvLayoutFp16>(a, stream);
}
inline void LaunchQsaFlash(QsaPrefill a, hipStream_t stream = nullptr) {
  if (a.q_lo) LaunchQsaFlashSplit<true>(a, stream);
  else LaunchQsaFlashSplit<false>(a, stream);
}

__global__ void __launch_bounds__(256) QsaPrefillGateKernel(QsaPrefill a) {
  __shared__ float output[256];
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, wave = t >> 5, lane = t & 31;
  const QsaArgs q = a.input;
  const float gate = Sigmoid(q.q[((size_t)r * kQHeads + h) * 512 + 256 + t]);
  const float x = a.context[((size_t)r * kQHeads + h) * 256 + t] * gate;
#ifdef QWEN4_MODEL_TARGET
  if (!q.suh_o) {
    q.xh_o[OutProjIndex(r, h * 256 + t, q.pack_rows, q.pack_off)] = __float2half(x);
    return;
  }
#endif
  output[t] = RoundH(RoundH(x) * __half2float(q.suh_o[h * 256 + t]));
  __syncthreads();
  if (wave < 2) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = output[wave * 128 + lane * 4 + i];
    Wht128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q.xh_o[OutProjIndex(r, h * 256 + wave * 128 + lane * 4 + i, q.pack_rows, q.pack_off)] =
          __float2half(v[i] * kHadNorm);
  }
}

// The only prefill query path since train 20: QsaPrefillQueryKernel writes
// the fp16 query halves of the output rows that the older path (QsaPrepKernel's
// query units, then QsaPrefillPackKernel, now in bench/kernels/prefill_qsa_pack.h)
// computed, and the normalized fp32 query is not stored (no later prefill kernel
// reads it; the gate reads the other half of each 512-float head row). Same q_hi
// and q_lo bits, -13 ms per 4,096 rows in the engine.

// Blocks (head group, output row): the query-head units of QsaPrepKernel (the
// same norm and RoPE arithmetic per head), then QsaPrefillPackKernel's
// conversion of the value that QsaPrepKernel would store. Rows below `skip`
// have no output. HPB heads per block, the next head's value loaded early
// (bench/qsa_prep_half.hip: HPB 2 is the fastest, 0.42 of the default path).
template <int HPB> struct QsaQueryLds { float x[256], red[8]; };
template <> struct QsaQueryLds<2> { float rot[2][64], red[2][8]; };

template <int HPB = 1>
__global__ void __launch_bounds__(256) QsaPrefillQueryKernel(QsaPrefill f, int skip) {
  static_assert(kQHeads % HPB == 0);
  const QsaArgs a = f.input;
  PublishWeights(a.q_norm1);
  __shared__ QsaQueryLds<HPB> lds;
  const int o = blockIdx.y, r = skip + o, j = threadIdx.x, p = a.pos0 + r;
  const float* src = a.q + ((size_t)r * kQHeads + blockIdx.x * HPB) * 512 + j;
  if constexpr (HPB == 2) {
    const int u0 = blockIdx.x * 2, u1 = u0 + 1;
    const float v0 = src[0], v1 = src[512], w1 = a.q_norm1[j];
    const float s0 = WaveSum(v0 * v0), s1 = WaveSum(v1 * v1);
    const int wave = j >> 5;
    if ((j & 31) == 0) { lds.red[0][wave] = s0; lds.red[1][wave] = s1; }
    __syncthreads();
    float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { ss0 += lds.red[0][i]; ss1 += lds.red[1][i]; }
    float n0 = v0 * rsqrtf(ss0 / 256.f + kEps) * w1;
    float n1 = v1 * rsqrtf(ss1 / 256.f + kEps) * w1;
    if (j < 64) { lds.rot[0][j] = n0; lds.rot[1][j] = n1; }
    float c = 0.f, s = 0.f;
    if (j < kRotDim / 2) {
      int rp = p;
      if (a.mrope) {
        const int pt = a.mrope[4 * p], ph = a.mrope[4 * p + 1], pw = a.mrope[4 * p + 2];
        rp = j % 3 == 1 && j < 33 ? ph : j % 3 == 2 && j < 30 ? pw : pt;
      }
      const float inv = a.rope[j], mul = a.rope[kRopeMul], ang = (float)rp * inv;
      c = cosf(ang) * mul;
      s = sinf(ang) * mul;
    }
    __syncthreads();
    if (j < kRotDim / 2) {
      const float a0 = lds.rot[0][j], b0 = lds.rot[0][j + 32];
      const float a1 = lds.rot[1][j], b1 = lds.rot[1][j + 32];
      lds.rot[0][j] = a0 * c - b0 * s;
      lds.rot[0][j + 32] = b0 * c + a0 * s;
      lds.rot[1][j] = a1 * c - b1 * s;
      lds.rot[1][j + 32] = b1 * c + a1 * s;
    }
    __syncthreads();
    if (j < 64) { n0 = lds.rot[0][j]; n1 = lds.rot[1][j]; }
    const size_t i0 = ((size_t)o * kQHeads + u0) * 256 + j;
    const size_t i1 = ((size_t)o * kQHeads + u1) * 256 + j;
    const __half h0 = __float2half(n0), h1 = __float2half(n1);
    f.q_hi[i0] = h0;
    f.q_hi[i1] = h1;
    if (f.q_lo) {
      f.q_lo[i0] = __float2half((n0 - __half2float(h0)) * kResidualScale);
      f.q_lo[i1] = __float2half((n1 - __half2float(h1)) * kResidualScale);
    }
    return;
  } else {
    float next = src[0];
#pragma unroll
    for (int k = 0; k < HPB; ++k) {
      const int u = blockIdx.x * HPB + k;
      if (k) __syncthreads();
      lds.x[j] = next;
      if (k + 1 < HPB) next = src[(k + 1) * 512];
      __syncthreads();
      CNormLds(lds.x, 256, a.q_norm1, lds.red);
      RopeAt(lds.x, a.rope, a.mrope, p);
      const size_t i = ((size_t)o * kQHeads + u) * 256 + j;
      const __half h = __float2half(lds.x[j]);
      f.q_hi[i] = h;
      if (f.q_lo) f.q_lo[i] = __float2half((lds.x[j] - __half2float(h)) * kResidualScale);
    }
  }
}

// The cache half of a QSA prefill part: K/V rows, indexer pool blocks and raw indexer keys. Later chunks and
// decode read only these; the select and flash stages produce this part's output rows.
// cache_units: only units 24..32 of QsaPrepKernel (the query heads go to QsaPrefillQueryKernel).
#ifndef MODULAR_BUILD
inline
#endif
void LaunchQsaPrefillCache(const QsaArgs& q, hipStream_t stream = nullptr, bool cache_units = false,
                           bool kv_only = false) {
  // The cache-only path (last-layer pruning and MTP warm-up) has no select guard, so it checks its own bounds.
  if (q.R < 1 || q.R > 2048 || q.pos0 < 0 || q.sstride < (q.pos0 + q.R) / 4) {
    std::fprintf(stderr, "QSA prefill cache rows require 1..2048 rows and sufficient score stride\n");
    std::abort();
  }
  const int kvl = q.c.kv_layout;
  if (kv_only) {
    const int units = QsaRawUsesChunk(q.c.raw_slots, q.R) ? 2 * kKvHeads : 2 * kKvHeads + 1;
    if (kvl == kQsaKvLayoutQ8Q4_1) QsaPrepKernel<QsaArgs, kQHeads, false, false, kQsaPoolBf16, true, kQsaKvLayoutQ8Q4_1><<<dim3(units, q.R), 256, 0, stream>>>(q);
    else if (kvl == kQsaKvLayoutQ8) QsaPrepKernel<QsaArgs, kQHeads, false, false, kQsaPoolBf16, true, kQsaKvLayoutQ8><<<dim3(units, q.R), 256, 0, stream>>>(q);
    else QsaPrepKernel<QsaArgs, kQHeads, false, false, kQsaPoolBf16, true, kQsaKvLayoutFp16><<<dim3(units, q.R), 256, 0, stream>>>(q);
  } else if (cache_units) {
    if (kvl == kQsaKvLayoutQ8Q4_1) QsaPrepKernel<QsaArgs, kQHeads, false, false, kQsaPoolBf16, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaCacheUnits, q.R), 256, 0, stream>>>(q);
    else if (kvl == kQsaKvLayoutQ8) QsaPrepKernel<QsaArgs, kQHeads, false, false, kQsaPoolBf16, false, kQsaKvLayoutQ8><<<dim3(kQsaCacheUnits, q.R), 256, 0, stream>>>(q);
    else QsaPrepKernel<QsaArgs, kQHeads, false, false, kQsaPoolBf16, false, kQsaKvLayoutFp16><<<dim3(kQsaCacheUnits, q.R), 256, 0, stream>>>(q);
  } else {
    if (kvl == kQsaKvLayoutQ8Q4_1) QsaPrepKernel<QsaArgs, 0, false, false, kQsaPoolBf16, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits, q.R), 256, 0, stream>>>(q);
    else if (kvl == kQsaKvLayoutQ8) QsaPrepKernel<QsaArgs, 0, false, false, kQsaPoolBf16, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits, q.R), 256, 0, stream>>>(q);
    else QsaPrepKernel<QsaArgs, 0, false, false, kQsaPoolBf16, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits, q.R), 256, 0, stream>>>(q);
  }
  const int completed = (q.pos0 + q.R) / 4 - q.pos0 / 4;
  if (completed) {
    if (q.c.pool_bf16) QsaPrefillPoolKernel<true><<<completed, 128, 0, stream>>>(q);
    else QsaPrefillPoolKernel<false><<<completed, 128, 0, stream>>>(q);
  }
  LaunchQsaRetainRaw(q, stream);
}

// The output rows [skip, R) of a part (last-layer pruning): rows below skip have only cache work. Union tiles
// and dense flash blocks start at multiples of 4 and 16 rows, so a skip that is a multiple of 16 keeps every
// kept row's tile, block and arithmetic.
inline QsaArgs QsaOutputRows(QsaArgs q, int skip) {
  q.pos0 += skip; q.R -= skip;
  q.q += (size_t)skip * kQsaQWidth; q.idx += (size_t)skip * kQsaIdxWidth;
  if (q.pack_rows) q.pack_off += skip;
  else q.xh_o += (size_t)skip * kQsaOutWidth;
  return q;
}

// mark(name) runs after each stage when profiling; the default does nothing.
// skip: rows [0, skip) of the part get only the cache kernels (a multiple of 16, below R).
template <class Mark>
inline void LaunchQsaPrefill(QsaPrefill a, Mark mark, hipStream_t stream = nullptr, int skip = 0) {
  const auto q = a.input;
  if (q.R < 1 || q.R > 2048 || q.pos0 < 0 || q.sstride < (q.pos0 + q.R) / 4
      || !a.context || !a.q_hi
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
  LaunchQsaFlash(a, stream);
  mark("qsa_flash");
  QsaPrefillGateKernel<<<dim3(kQHeads, out.R), 256, 0, stream>>>(a);
}
inline void LaunchQsaPrefill(QsaPrefill a, hipStream_t stream = nullptr) {
  LaunchQsaPrefill(a, [](const char*) {}, stream);
}
#ifdef MODULAR_QSA_TU
void LaunchQsaPrefillCb(QsaPrefill a, void (*mark)(void*, const char*), void* ctx,
                        hipStream_t stream = nullptr, int skip = 0) {
  LaunchQsaPrefill(a, [mark, ctx](const char* name) { if (mark) mark(ctx, name); }, stream, skip);
}
#endif
#endif  // MODULAR_BUILD && !MODULAR_QSA_TU
}  // namespace crucible::prefill
