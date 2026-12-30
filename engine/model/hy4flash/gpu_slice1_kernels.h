// Host dispatch policy and Wave32 kernels for the target and the shared linear TU.
#pragma once

#include "mrope.h"
#ifdef __HIPCC__
#include "../../exl3/front_order.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../exl3/kernels/exl3_moe_window.h"
#include "../../exl3/transform.h"
#endif

namespace crucible::hy4flash {

// A tight scratch buffer is legal for a standalone launch. Use the arena's
// bank padding when it fits, without changing the physical weight geometry.
inline int Hy4ScratchPitch(int width, int rows, int elem, uint64_t capacity) {
  const uint64_t bytes = uint64_t(width) * elem;
  if (bytes < 4096 || bytes >= (4u << 20) || bytes % 4096) return width;
  const uint64_t padded = (bytes + 256) * rows;
  return padded <= capacity && padded < (1ull << 31) ? width + 256 / elem : width;
}

#ifdef __HIPCC__
__host__ __device__
#endif
constexpr bool Hy4ResidentExpert(const Hy4DeviceLinear& w, uintptr_t input) {
  return w.in_dim == kLatentMoe && w.out_dim == kMoeInter && input % 16 == 0;
}

inline constexpr int kHy4InputChunks = 32;
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr bool Hy4CacheInput(int width, int splits, uintptr_t address) {
  // The weight ring advances by two 128-element chunks per iteration.
  return splits > 0 && width > 0 && width % (256 * splits) == 0 &&
         width / splits <= kHy4InputChunks * 128 && address % 16 == 0;
}

inline bool Hy4StagePrefill(const Hy4DeviceLinear& w, int rows, int splits) {
  return rows >= 128 && !w.front_s && splits == 4 && (w.exl3_k == 6 || w.exl3_k == 8);
}

struct Hy4LinearLayout {
  int x_pitch, y_pitch, splits;
  bool packed, paired;
};

inline int Hy4LinearSplits(const Hy4DeviceLinear& w, int rows, uint64_t partial_bytes, bool exact) {
  if (exact || rows <= 0 || w.out_dim < 128 || w.in_dim < 128) return 1;
  if (rows >= 16) {
    // Keep long WMMA accumulators short. The epilogue reduces the four
    // quarters after they finish and before the output transform.
    const int pitch = Hy4ScratchPitch(w.out_dim, rows, 4, partial_bytes);
    const uint64_t full = uint64_t(pitch) * rows * 4 * sizeof(float);
    return !w.front_s && w.in_dim >= 8192 && full <= partial_bytes && full < (1ull << 31) ? 4 : 1;
  }
  const uint64_t one = uint64_t(rows) * w.out_dim * sizeof(float);
  const int blocks = w.in_dim / 128;
  // A fast split must contain whole 128-value chunks. Some callers reserve
  // only one row of partials, independent of the checkpoint's front layout.
  const int target = std::min(16, (160 + w.out_dim / 128 - 1) / (w.out_dim / 128));
  for (int s = std::min(target, int(std::min<uint64_t>(16, partial_bytes / one))); s > 1; --s)
    if (blocks % s == 0 && blocks / s >= 2) return s;
  return 1;
}

inline constexpr int kHy4WideGemv = 2 * kVerifyRows;
inline constexpr int kHy4SuperGemv = 4 * kVerifyRows;
inline bool Hy4CanWideDecode(const Hy4DeviceLinear& w, int tile, uint64_t inputs, uint64_t partials) {
  if ((w.exl3_k != 5 && w.exl3_k != 6 && w.exl3_k != 8) || w.front_s || w.in_dim <= 0 || w.in_dim > kVocab ||
      w.out_dim <= 0 || w.out_dim > kVocab || w.in_dim % 128 || w.out_dim % 128) return false;
  const int splits = Hy4LinearSplits(w, kVerifyRows, partials, false);
  return splits == Hy4LinearSplits(w, 1, partials, false) &&
         inputs >= uint64_t(tile) * w.in_dim * sizeof(uint16_t) &&
         partials >= uint64_t(tile) * w.out_dim * splits * sizeof(float);
}
inline bool Hy4CanPairDecode(const Hy4DeviceLinear& w, uint64_t inputs, uint64_t partials) {
  if ((w.exl3_k != 6 && w.exl3_k != 8) || w.front_s || w.in_dim <= 0 || w.in_dim > kVocab ||
      w.out_dim <= 0 || w.out_dim > kVocab || w.in_dim % 128 || w.out_dim % 128) return false;
  // Preserve the split count of each eight-row launch even in a tight arena.
  const int splits = Hy4LinearSplits(w, kVerifyRows, partials, false);
  // The smallest tail must also use the same partition. All intermediate
  // scratch limits then select that same divisor.
  return splits == Hy4LinearSplits(w, 1, partials, false) &&
         inputs >= uint64_t(kHy4WideGemv) * w.in_dim * sizeof(uint16_t) &&
         partials >= uint64_t(kHy4WideGemv) * w.out_dim * splits * sizeof(float);
}

#ifdef __HIPCC__
__host__ __device__
#endif
constexpr int Hy4GemvRows(int rows) {
  return rows == 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : kVerifyRows;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint32_t Hy4RouteKey(float score) {
  // Reserve zero for removed entries. NaNs rank after negative infinity,
  // and both signed zeros must tie before we compare expert IDs.
  if (__builtin_isnan(score)) return 1;
  const uint32_t bits = __builtin_bit_cast(uint32_t, score == 0.f ? 0.f : score);
  return bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
}

#ifdef __HIPCC__
__host__ __device__
#endif
constexpr float Hy4ClampGate(float g) { return g > kSwiGluLimit ? kSwiGluLimit : g; }
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr float Hy4ClampUp(float u) { return u < -kSwiGluLimit ? -kSwiGluLimit : Hy4ClampGate(u); }

#ifdef __HIPCC__
namespace compute {

using HalfPair = uint32_t __attribute__((ext_vector_type(2)));

// Constant-address loads let Clang 24 keep a wave-uniform descriptor in SGPRs.
template <class T>
__device__ __forceinline__ T Hy4ReadUniformDesc(const T* p, int index) {
  static_assert(std::is_trivially_copyable_v<T> && sizeof(T) % 4 == 0 && alignof(T) >= 4);
#if defined(__HIP_DEVICE_COMPILE__) && __clang_major__ >= 24
  using Word = const __attribute__((address_space(4))) uint32_t;
  const auto* src = reinterpret_cast<Word*>(reinterpret_cast<uintptr_t>(p + __builtin_amdgcn_readfirstlane(index)));
  uint32_t words[sizeof(T) / 4];
#pragma unroll
  for (int i = 0; i < int(sizeof(T) / 4); ++i) words[i] = src[i];
  return __builtin_bit_cast(T, words);
#else
  return p[index];
#endif
}

__device__ __forceinline__ void Hy4TransformIn64(float (&x)[4], const uint16_t* scale, uint16_t* dst) {
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = RoundH(RoundH(x[i]) * Fp16ToFloat(scale[i]));
  Wht128Dpp(x);
  uint16_t h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float s = x[i] * kHadNorm;
    asm volatile("" : "+v"(s));
    h[i] = __half_as_ushort(__float2half_rn(s));
  }
  if (!(uintptr_t(dst) & 7u)) *reinterpret_cast<uint2*>(dst) = {uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16)};
  else { for (int i = 0; i < 4; ++i) dst[i] = h[i]; }
}
__device__ __forceinline__ void Hy4TransformOut128(float (&x)[4], const uint16_t* scale, int valid, float* dst) {
  Wht128Dpp(x);
  if (valid >= 4 && !(uintptr_t(dst) & 15u)) *reinterpret_cast<float4*>(dst) = make_float4((x[0] * kHadNorm) * Fp16ToFloat(scale[0]), (x[1] * kHadNorm) * Fp16ToFloat(scale[1]), (x[2] * kHadNorm) * Fp16ToFloat(scale[2]), (x[3] * kHadNorm) * Fp16ToFloat(scale[3]));
  else { for (int i = 0; i < 4; ++i) if (i < valid) dst[i] = (x[i] * kHadNorm) * Fp16ToFloat(scale[i]); }
}

__global__ void __launch_bounds__(256) Hy4LinearInputKernel(
    const float* src, int stride, const uint16_t* scale, int width, Hy4LinearLayout layout, uint16_t* dst) {
  const int col = (blockIdx.x * 256 + threadIdx.x) * 4, row = blockIdx.y;
  if (col >= width) return;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = src[size_t(row) * stride + col + i];
  const int index = layout.packed ? (col / 16 * layout.x_pitch + row) * 16 + col % 16
                                  : row * layout.x_pitch + col;
  Hy4TransformIn64(v, scale + col, dst + index);
}

__global__ void __launch_bounds__(256) Hy4LinearOutputKernel(
    const float* partial, int rows, Hy4LinearLayout layout, Hy4DeviceLinear w, float* dst, int stride) {
  const int col = (blockIdx.x * 256 + threadIdx.x) * 4, row = blockIdx.y;
  if (col >= w.out_dim) return;
  float v[4]{};
  for (int s = 0; s < layout.splits; ++s) {
    const float* p = partial + (s * rows + row) * layout.y_pitch + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] += p[i];
  }
  // All 32 lanes must participate, including the padded half of KV-A.
  Hy4TransformOut128(v, w.out_scale + col, w.logical_out - col, dst + size_t(row) * stride + min(col, w.logical_out));
}

template <int K>
__device__ __forceinline__ void Decode(const uint32_t* t, LaneWindow<K> win, __half2 (&p)[4]) {
  constexpr int words = TileDwords(K);
  DecodeLane<K, kMulTrue16, kCbMul1>(t[win.d0], t[(win.d0 + 1) % words],
                                     K < 5 ? 0u : t[(win.d0 + 2) % words], win.shift, p);
}

// One thread owns both columns of all four lanes of a native fragment. This
// reproduces HostMul1MatVec's lane and element order without a tree reduction.
template <int K>
__device__ __forceinline__ void OrderedPair(Hy4DeviceLinear w, const uint16_t* xh, int pair, float* out, int tile_stride = 1) {
  const int b = pair / 8, c = pair % 8, tiles = w.in_dim / 16;
  float lo = 0, hi = 0;
  for (int a = 0; a < tiles; ++a) {
    const size_t tile = w.front_s ? FrontTile(b, a, tiles, w.out_dim / 16, w.front_s) : size_t(b) * tiles + a;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      __half2 p[4];
      Decode<K>(w.tiles + tile * TileDwords(K), LaneWindow<K>(4 * c + q), p);
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int i = a * tile_stride * 16 + 2 * q + m * 8;
        const float2 u = __half22float2(p[m]), v = __half22float2(p[m + 2]);
        const float x = Hy4Half(xh[i]), y = Hy4Half(xh[i + 1]);
        lo += u.x * x;
        hi += v.x * x;
        lo += u.y * y;
        hi += v.y * y;
      }
    }
  }
  out[b * 16 + c] = lo;
  out[b * 16 + c + 8] = hi;
}

template <int K>
__global__ void __launch_bounds__(128) Hy4Exl3GemvExact(
    Hy4DeviceLinear w, const uint16_t* xh, float* partial, Hy4LinearLayout layout) {
  const int pair = blockIdx.x * 128 + threadIdx.x, row = blockIdx.y;
  if (pair < w.out_dim / 2) OrderedPair<K>(w, xh + row * layout.x_pitch, pair, partial + row * layout.y_pitch);
}

// Eight adjacent engine tiles occupy 2*K cache lines. K5 needs two 128-bit
// loads plus one 64-bit tail per lane; never issue a padded read past a tile.
template <int K>
struct Hy4MoeChunk {
  static constexpr int kWords = 8 * TileDwords(K);
  static constexpr int kLines = kWords / 32;
  static_assert(kWords % 32 == 0);
  static constexpr int kFull = kLines / 4;
  static constexpr bool kHasHalf = (kLines % 4) >= 2;
  static constexpr bool kHasWord = (kLines % 2) == 1;
  U32x4 full[kFull > 0 ? kFull : 1];
  HalfPair tail;
  uint32_t word_tail;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, int lane, int step) {
    const unsigned offset = step * kWords * sizeof(uint32_t);
#pragma unroll
    for (int i = 0; i < kFull; ++i) full[i] = LoadB128<kCacheSlcDlc>(rs, offset + lane * 16 + i * 512, 0);
    if constexpr (kHasHalf)
      tail = __builtin_amdgcn_raw_buffer_load_b64(rs, offset + lane * 8 + kFull * 512, 0, kCacheSlcDlc);
    if constexpr (kHasWord)
      word_tail = __builtin_amdgcn_raw_buffer_load_b32(
          rs, offset + lane * 4 + kFull * 512 + (kHasHalf ? 256 : 0), 0, kCacheSlcDlc);
  }
  __device__ __forceinline__ void Store(uint32_t* dst, int lane) const {
#pragma unroll
    for (int i = 0; i < kFull; ++i) reinterpret_cast<U32x4*>(dst)[i * 32 + lane] = full[i];
    if constexpr (kHasHalf) reinterpret_cast<HalfPair*>(dst + kFull * 128)[lane] = tail;
    if constexpr (kHasWord) dst[kFull * 128 + (kHasHalf ? 64 : 0) + lane] = word_tail;
  }
};
static_assert(Hy4MoeChunk<3>::kLines == 6 && Hy4MoeChunk<35>::kLines == 7 &&
              Hy4MoeChunk<4>::kLines == 8 && Hy4MoeChunk<5>::kLines == 10);

template <int K>
__device__ __forceinline__ void FrontChunk(Hy4DeviceLinear w, int b, int a, int lane, uint32_t* wt) {
  constexpr int kRunWords = kFrontTiles * TileDwords(K);
  constexpr int kRunLines = kRunWords / 32;
  constexpr int kRemWords = kRunWords % 32;
  // The two runs can straddle a front split. Resolve each independently.
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    const size_t tile = FrontTile(b, a + f * kFrontTiles, w.in_dim / 16, w.out_dim / 16, w.front_s);
    const auto rs = StreamRsrc(w.tiles + tile * TileDwords(K), kRunWords * sizeof(uint32_t));
    auto* dst = wt + f * kRunWords;
#pragma unroll
    for (int i = 0; i < kRunLines / 4; ++i)
      reinterpret_cast<U32x4*>(dst)[32 * i + lane] = LoadB128<kCacheSlcDlc>(rs, lane * 16, 512 * i);
    if constexpr (kRunLines % 4 >= 2)
      reinterpret_cast<HalfPair*>(dst + (kRunLines / 4) * 128)[lane] =
          __builtin_amdgcn_raw_buffer_load_b64(rs, lane * 8, (kRunLines / 4) * 512, kCacheSlcDlc);
    if constexpr (kRunLines % 2)
      dst[(kRunLines - 1) * 32 + lane] =
          __builtin_amdgcn_raw_buffer_load_b32(rs, lane * 4, (kRunLines - 1) * 128, kCacheSlcDlc);
    if constexpr (kRemWords > 0) {
      if (lane < kRemWords)
        dst[kRunLines * 32 + lane] =
            __builtin_amdgcn_raw_buffer_load_b32(rs, lane * 4, kRunLines * 128, kCacheSlcDlc);
    }
  }
}

// All eight waves reuse one or two activation rows. Stage the entire
// split once, then let each wave advance through the weights independently.
template <int K, int R>
__device__ __forceinline__ void Hy4ResidentDot(Hy4DeviceLinear w, const uint16_t* xh, int b, int split, int splits,
                                               float* out, uint32_t* wt, uint32_t* xs) {
  static_assert((K == 4 && (R == 1 || R == 2)) || (K == 6 && R == 1));
  constexpr int tiles = K == 4 ? 4 : 8, depth = 16 / tiles;
  constexpr int words = tiles * TileDwords(K), vectors = words / 128;
  static_assert(words % 128 == 0 && kLatentMoe % 256 == 0);
  const int span = K == 4 ? kLatentMoe / 64 : w.in_dim / 128 / splits;
  // Map adjacent waves to consecutive weight ranges. Together the two
  // splits still fit in the original activation buffer on these shapes.
  const bool pair = K == 6 && splits == 2 && w.in_dim <= kHy4InputChunks * 128;
  if (pair) {
    const int linear = split * (w.out_dim / 16) + b;
    out += ((linear & 1) - split) * w.out_dim;
    split = linear & 1;
    b = linear / 2;
  }
  const int first = split * span;
  const int lane = threadIdx.x & 31;
  const LaneWindow<K> win(lane);
  const auto* src = w.tiles + (size_t(b) * w.in_dim / (16 * tiles) + first) * words;
  const auto rs = StreamRsrc(src, span * words * 4);
  U32x4 ring[depth][vectors];
  auto fetch = [&](int i, int step) {
#pragma unroll
    for (int v = 0; v < vectors; ++v)
      ring[i][v] = LoadB128<kCacheSlcDlc>(rs, lane * 16 + step * words * 4, v * 512);
  };
#pragma unroll
  for (int i = 0; i < depth; ++i) fetch(i, i);
  __builtin_amdgcn_sched_barrier(0);
  // The experts have no split. Their second row follows the first in memory.
  const auto* input = reinterpret_cast<const U32x4*>(xh + (pair ? 0 : first * tiles * 16));
  for (int i = threadIdx.x; i < (pair ? 2 : R) * span * tiles * 2; i += 256)
    reinterpret_cast<U32x4*>(xs)[i] = input[i];
  GemmGroupSync();
  if (pair) xs += first * tiles * 8;
  float acc[R][2]{};
#pragma clang loop unroll_count(1)
  for (int base = 0; base < span; base += depth) {
#pragma unroll
    for (int i = 0; i < depth; ++i) {
#pragma unroll
      for (int v = 0; v < vectors; ++v) reinterpret_cast<U32x4*>(wt)[v * 32 + lane] = ring[i][v];
      GemmWaveSync();
      fetch(i, base + i + depth);
      __builtin_amdgcn_sched_barrier(0);
      constexpr int unroll = K == 4 ? 4 : 2;
#pragma clang loop unroll_count(unroll)
      for (int f = 0; f < tiles; ++f) {
        __half2 p[4];
        Decode<K>(wt + f * TileDwords(K), win, p);
        const int at = ((base + i) * tiles + f) * 8 + (lane & 3);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const auto* x = reinterpret_cast<const __half2*>(xs + at + r * (kLatentMoe / 2));
          DualDot2(p, x[0], x[4], acc[r][0], acc[r][1]);
        }
      }
      GemmWaveSync();
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      float v = acc[r][m];
      v += XorLaneMov<1>(v);
      v += XorLaneMov<2>(v);
      if (!(lane & 3)) out[r * w.out_dim + 16 * b + lane / 4 + m * 8] = v;
    }
  }
}

template <int K, int R, bool Front, bool Short = false, bool Adjacent = false>
__device__ __forceinline__ void ChunkDot(Hy4DeviceLinear w, const uint16_t* xh, int rows, int b, int split,
                                         int splits, float* out, uint32_t* wt, uint32_t* xs) {
  const int lane = threadIdx.x % 32, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int span = Short ? 2 : w.in_dim / 128 / splits, first = Adjacent ? 0 : split * span;
  const LaneWindow<K> win(lane);
  float acc[R][2]{};
  // A lone row fits in each wave's private LDS segment. This avoids two
  // workgroup barriers per chunk when some waves have longer memory stalls.
  constexpr bool local = R == 1 && !Front;
  const int loader = local ? 0 : wave;
  if constexpr (local) xs += wave * 64;
  constexpr bool multi_group = R > kVerifyRows;
  constexpr int kGroups = multi_group ? (R / kVerifyRows) : 1;
  static_assert(!multi_group || (R % kVerifyRows == 0 && !Adjacent && !Short));
  static_assert(!Short || (!Adjacent && !Front));
  const auto* base_in = reinterpret_cast<const HalfPair*>(xh + first * 128);
  const auto* input = reinterpret_cast<const HalfPair*>(xh + min(loader, rows - 1) * w.in_dim + first * 128);
  uint32_t group_off[kGroups]{};
  HalfPair group_act[kGroups]{};
  HalfPair activation{};
  HalfPair upper{};
  if constexpr (multi_group) {
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      group_off[g] = uint32_t(min(loader + g * kVerifyRows, rows - 1)) * uint32_t(w.in_dim / 4);
      group_act[g] = base_in[group_off[g] + lane];
    }
  } else {
    if (loader < R) activation = input[lane];
    if constexpr (Adjacent) upper = input[span * 32 + lane];
    if constexpr (Short) upper = input[32 + lane];
  }
  Hy4MoeChunk<K> chunk, next;
  const int words = chunk.kWords;
  const auto* tile = w.tiles + (size_t(b) * (w.in_dim / 128) + split * span) * words;
  const auto rs = StreamRsrc(tile, span * words * sizeof(uint32_t));
  // The resource ends at the split boundary. The final lookahead loads
  // return zero and do not fetch another split or the next expert.
  constexpr bool pipeline = K == 6 && R > 1 && R <= 8 && !Front && !Short;
  constexpr int unroll_tiles = pipeline ? 8 : 2;
  if constexpr (!Front) chunk.Load(rs, lane, 0);
  if constexpr (pipeline) __builtin_amdgcn_sched_barrier(0);
  if constexpr (local || Short || pipeline) next.Load(rs, lane, 1);
  if constexpr (pipeline) __builtin_amdgcn_sched_barrier(0);
  for (int step = 0; step < span; ++step) {
    const int offset = first + step;
    if constexpr (Front) FrontChunk<K>(w, b, offset * 8, lane, wt);
    else chunk.Store(wt, lane);
    if constexpr (multi_group) {
#pragma unroll
      for (int g = 0; g < kGroups; ++g)
        reinterpret_cast<HalfPair*>(xs)[(g * kVerifyRows + loader) * 32 + lane] = group_act[g];
    } else {
      if (loader < R) reinterpret_cast<HalfPair*>(xs)[loader * 32 + lane] = activation;
      if constexpr (Adjacent) reinterpret_cast<HalfPair*>(xs)[(kVerifyRows + loader) * 32 + lane] = upper;
    }
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();
    if constexpr (multi_group) {
      if (step + 1 < span) {
#pragma unroll
        for (int g = 0; g < kGroups; ++g) group_act[g] = base_in[group_off[g] + (step + 1) * 32 + lane];
      }
    } else if constexpr (Short) {
      activation = upper;
    } else if (step + 1 < span && loader < R) {
      activation = input[(step + 1) * 32 + lane];
      if constexpr (Adjacent) upper = input[span * 32 + (step + 1) * 32 + lane];
    }
    if constexpr (Short) chunk = next;
    else if constexpr (local || pipeline) {
      chunk = next;
      next.Load(rs, lane, step + 2);
      if constexpr (pipeline) __builtin_amdgcn_sched_barrier(0);
    } else if constexpr (!Front) chunk.Load(rs, lane, step + 1);
#pragma clang loop unroll_count(unroll_tiles)
    for (int f = 0; f < 8; ++f) {
      __half2 p[4];
      Decode<K>(wt + f * TileDwords(K), win, p);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int row = Adjacent ? r + split * kVerifyRows : r;
        const auto* x = reinterpret_cast<const __half2*>(xs + row * 64 + f * 8 + (lane & 3));
        DualDot2(p, x[0], x[4], acc[r][0], acc[r][1]);
      }
    }
    if constexpr (local) GemmWaveSync();
    else GemmGroupSync();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      float v = acc[r][m];
      v += XorLane<1>(v);
      v += XorLane<2>(v);
      if (r < rows && !(lane & 3)) out[r * w.out_dim + 16 * b + lane / 4 + m * 8] = v;
    }
  }
}

// The tile count is uniform across the workgroup. Expert tiles often have
// only one live route even during an eight-row verification pass. Keep the
// same tile order and lane reduction as the full group for each live row.
template <int K, int MaxRows>
__device__ __forceinline__ void LiveChunkDot(Hy4DeviceLinear w, const uint16_t* xh, int rows, int b,
                                             int split, int splits, float* out, uint32_t* wt, uint32_t* xs) {
  if constexpr (MaxRows == 1) return ChunkDot<K, 1, false>(w, xh, rows, b, split, splits, out, wt, xs);
  switch (Hy4GemvRows(rows)) {
    case 1: return ChunkDot<K, 1, false>(w, xh, rows, b, split, splits, out, wt, xs);
    case 2: return ChunkDot<K, 2, false>(w, xh, rows, b, split, splits, out, wt, xs);
    case 4: return ChunkDot<K, 4, false>(w, xh, rows, b, split, splits, out, wt, xs);
    default: return ChunkDot<K, 8, false>(w, xh, rows, b, split, splits, out, wt, xs);
  }
}

// Adjacent waves consume both halves of a weight row. Keep the second
// activation strip out of the LDS budget for other split counts.
__global__ void __launch_bounds__(256) Hy4Exl3FastGemvAdjacent(
    Hy4DeviceLinear w, const uint16_t* xh, int rows, float* partial) {
  alignas(16) __shared__ uint32_t weights[8][Hy4MoeChunk<6>::kWords], xs[kHy4WideGemv * 64];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int linear = blockIdx.x * 8 + wave, split = linear & 1;
  partial += split * rows * w.out_dim;
  if (rows <= 4) ChunkDot<6, 4, false, false, true>(w, xh, rows, linear / 2, split, 2, partial, weights[wave], xs);
  else ChunkDot<6, 8, false, false, true>(w, xh, rows, linear / 2, split, 2, partial, weights[wave], xs);
}

template <int K, int R>
__global__ void __launch_bounds__(256) Hy4Exl3FastGemv(
    Hy4DeviceLinear w, const uint16_t* xh, int rows, int splits, float* partial) {
  constexpr int chunks = (K == 6 && R == 1) ? kHy4InputChunks : (R > 8 ? R : 8);
  alignas(16) __shared__ uint32_t weights[8][Hy4MoeChunk<K>::kWords], xs[chunks * 64];
  // Each wave uses one weight descriptor. Keep its base in scalar registers.
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), b = blockIdx.x * 8 + wave;
  const int row = blockIdx.y * R, s = blockIdx.z;
  xh += size_t(row) * w.in_dim;
  partial += (size_t(s) * rows + row) * w.out_dim;
  const int valid = min(R, rows - row);
  if constexpr ((K == 6 || K == 8) && R <= kVerifyRows) {
    if (!w.front_s && w.in_dim == 256 * splits)
      return ChunkDot<K, R, false, true>(w, xh, valid, b, s, splits, partial, weights[wave], xs);
  }
  if constexpr (K == 6 && R == 1) {
    if (!w.front_s && Hy4CacheInput(w.in_dim, splits, uintptr_t(xh)))
      return Hy4ResidentDot<6, 1>(w, xh, b, s, splits, partial, weights[wave], xs);
  }
  if constexpr (R > kVerifyRows) {
    if (w.front_s) ChunkDot<K, R, true>(w, xh, valid, b, s, splits, partial, weights[wave], xs);
    else ChunkDot<K, R, false>(w, xh, valid, b, s, splits, partial, weights[wave], xs);
  } else if (w.front_s) ChunkDot<K, R, true>(w, xh, valid, b, s, splits, partial, weights[wave], xs);
  else LiveChunkDot<K, R>(w, xh, valid, b, s, splits, partial, weights[wave], xs);
}

// The shared GEMM primitive reads engine order. For front order, walk four
// input tiles at a time without making a second copy of the weights.
template <int K, int RM>
__device__ __forceinline__ void Hy4FrontPrefill(Exl3GemmJob j, Exl3GemmItem it, int width, uint32_t* ws) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
  const int b = it.b0 + wave;
  const LaneWindow<K> win(lane);
  GemmF8 acc[RM]{};
  for (int a = 0; a < j.I / 16; a += kFrontTiles) {
    const size_t first = FrontTile(b, a, j.I / 16, width / 16, j.front_s);
#pragma unroll
    for (int f = 0; f < kFrontTiles; ++f) {
      __half2 p[4];
      Decode<K>(j.tiles + (first + f) * TileDwords(K), win, p);
      const GemmH16 bfrag = GemmBFragment<true>(p, ws + wave * kGemmWaveWords, lane);
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        const int row = it.m0 + r * 16 + (lane & 15);
        const auto* src = j.x + ((a + f) * j.Xrows + min(row, j.M - 1)) * 16;
        const GemmH16 afrag = *reinterpret_cast<const GemmH16*>(src);
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afrag, bfrag, acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RM; ++r) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = it.m0 + r * 16 + lane / 16 + 2 * z;
      if (row < j.M) j.partial[row * j.O + b * 16 + (lane & 15)] = acc[r][z];
    }
  }
}

inline constexpr int kHy4GemmRows = 64;
template <int K>
__global__ void __launch_bounds__(128) Hy4Exl3PrefillGemm(Exl3GemmJob job, int width) {
  __shared__ uint32_t ws[kGemmWeightWords];
  constexpr int rm = kHy4GemmRows / 16;
  const Exl3GemmItem item{0, int(blockIdx.z), int(blockIdx.y) * kHy4GemmRows, int(blockIdx.x) * 4};
  if (job.front_s) Hy4FrontPrefill<K, rm>(job, item, width, ws);
  else Exl3GemmBody<K, rm, true, false, 4, false, true, true, false>(job, item, ws);
}

inline constexpr int kHy4PairRows = 128;
// Offset the high eight halves from the low eight by half a bank cycle.
inline constexpr int kPlaneWords = kHy4PairRows * 4 + 16;
inline constexpr int kStageWords = 2 * kPlaneWords + kGemmPairWords;
inline constexpr int kDoubleStage = 2 * kStageWords;

// A wave decodes two columns of tiles. All four waves consume the same
// activation strip, so load each of its 256 vectors only once per block.
template <int K>
struct Hy4PrefillStrip {
  U32x4 x[2];
  uint32_t bits[2][3];

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t src, const uint32_t (&offset)[2], uint32_t step,
                                       const __amdgpu_buffer_rsrc_t (&weights)[2], int a, LaneWindow<K> win) {
    constexpr int words = TileDwords(K);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      x[i] = LoadB128<0>(src, offset[i] + step, 0);
      const int first = a * words;
      bits[i][0] = __builtin_amdgcn_raw_buffer_load_b32(weights[i], (first + win.d0) * 4, 0, 0);
      bits[i][1] = __builtin_amdgcn_raw_buffer_load_b32(weights[i], (first + (win.d0 + 1) % words) * 4, 0, 0);
      bits[i][2] = 0;
      if constexpr (K >= 5)
        bits[i][2] = __builtin_amdgcn_raw_buffer_load_b32(weights[i], (first + (win.d0 + 2) % words) * 4, 0, 0);
    }
  }

  __device__ __forceinline__ void Publish(uint32_t* stage, int wave, int lane, int shift) const {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      auto* dst = stage + kPlaneWords * (tid & 1) + 4 * (64 * i + tid / 2);
      *reinterpret_cast<U32x4*>(dst) = x[i];
      __half2 p[4];
      DecodeLane<K, kMulTrue16>(bits[i][0], bits[i][1], bits[i][2], shift, p);
      GemmNativeStore(p, stage + 2 * kPlaneWords + (2 * wave + i) * kGemmWaveWords, lane);
    }
  }
};

template <bool Expert>
__device__ __forceinline__ void Hy4StageDot(const uint32_t* stage, int wave, int lane, int live, GemmF8* acc) {
  const auto* weights = stage + 2 * kPlaneWords + wave * 2 * kGemmWaveWords;
  const GemmH16 b0 = GemmStoredFragment(weights, lane);
  const GemmH16 b1 = GemmStoredFragment(weights + kGemmWaveWords, lane);
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if constexpr (Expert) {
      if (r * 16 >= live) break;
    }
    const auto* row = stage + 4 * (16 * r + (lane & 15));
    GemmH16 a;
    auto* pair = reinterpret_cast<U32x4*>(&a);
    pair[0] = *reinterpret_cast<const U32x4*>(row);
    pair[1] = *reinterpret_cast<const U32x4*>(row + kPlaneWords);
    acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[r]);
    acc[r + 8] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[r + 8]);
  }
}

template <int K, bool Expert>
__device__ __forceinline__ void Hy4StagedBody(Exl3GemmJob j, Exl3GemmItem item, uint32_t* lds, GemmF8* acc) {
  constexpr int words = TileDwords(K);
  const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int tiles = j.I / 16, first = item.s * tiles / j.S, end = (item.s + 1) * tiles / j.S;
  const int b = item.b0 + 2 * wave;
  const LaneWindow<K> win(lane);
  const uint32_t bytes = j.I * j.Xrows * 2, stride = j.Xrows * 32;
  const auto x = StreamRsrc(reinterpret_cast<const uint32_t*>(j.x), bytes);
  __amdgpu_buffer_rsrc_t weights[2];
  uint32_t offset[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    weights[i] = StreamRsrc(j.tiles + (size_t(b + i) * tiles + first) * words, (end - first) * words * 4);
    const int row = item.m0 + i * 64 + tid / 2;
    // A padded route must not read a row from the next expert.
    offset[i] = row < j.M ? row * 32 + (tid & 1) * 16 : bytes;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = GemmF8{};
  Hy4PrefillStrip<K> strip;
  strip.Load(x, offset, first * stride, weights, 0, win);
  __builtin_amdgcn_sched_barrier(0);
  strip.Publish(lds, wave, lane, win.shift);
  GemmGroupSync();
#pragma clang loop unroll_count(1)
  for (int a = first; a < end; ++a) {
    const int current = (a - first) & 1;
    // Issue the next loads before WMMA. The unused final strip stays
    // within the descriptors. Raw vector offsets past the end return zero.
    strip.Load(x, offset, (a + 1) * stride, weights, a - first + 1, win);
    __builtin_amdgcn_sched_barrier(0);
    Hy4StageDot<Expert>(lds + current * kStageWords, wave, lane, j.M - item.m0, acc);
    strip.Publish(lds + (1 - current) * kStageWords, wave, lane, win.shift);
    GemmGroupSync();
  }
}

template <int K>
__global__ void __launch_bounds__(128) Hy4StagedPrefillKernel(Exl3GemmJob j) {
  alignas(16) __shared__ uint32_t lds[kDoubleStage];
  GemmF8 acc[16];
  const int first = blockIdx.x * kHy4PairRows, b = blockIdx.y * 8, split = blockIdx.z;
  Hy4StagedBody<K, false>(j, {0, split, first, b}, lds, acc);
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int col = 16 * (b + 2 * wave + i / 8) + (lane & 15);
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = first + i % 8 * 16 + z * 2 + lane / 16;
      if (row < j.M) j.partial[(split * j.M + row) * j.O + col] = acc[i][z];
    }
  }
}

// One block owns a full 128-column transform. Each wave reuses a packed
// activation fragment for two column tiles and a decoded weight for eight row
// tiles. Keep the FP32 partial in registers until all four waves can exchange it.
template <int K>
__global__ void __launch_bounds__(128) Hy4Exl3PrefillOutKernel(
    Hy4DeviceLinear w, const uint16_t* xh, int pitch, int rows, float* __restrict__ dst, int stride) {
  constexpr int rm = kHy4PairRows / 16;
  static_assert(kGemmPairWords <= 16 * 128);
  alignas(16) __shared__ uint32_t stage[16 * 128];
  const int m0 = (blockIdx.z * gridDim.x + blockIdx.x) * kHy4PairRows;
  if (m0 >= rows) return;
  const int b0 = blockIdx.y * 8;
  const Exl3GemmJob job{w.tiles, reinterpret_cast<const __half*>(xh), nullptr, nullptr,
                        w.in_dim, w.out_dim, rows, 1, K, pitch, 0};
  GemmF8 acc[2 * rm];
  MoeWindowBody<K, rm, 2, false, false, true>(job, {0, 0, m0, b0}, stage, acc);

  // Swap banks on odd rows so the two halves of a WMMA store do not collide.
  auto index = [](int row, int col) { return row * 128 + (col ^ ((row & 1) << 4)); };
  const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
  const int col = b0 * 16 + lane * 4;
#pragma unroll
  for (int r = 0; r < rm; ++r) {
    GemmGroupSync();  // Retire all weight exchanges or readers of the previous tile.
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
      for (int z = 0; z < 8; ++z)
        stage[index(2 * z + lane / 16, (2 * wave + n) * 16 + (lane & 15))] = __float_as_uint(acc[n * rm + r][z]);
    }
    GemmGroupSync();
#pragma unroll 1
    for (int h = 0; h < 4; ++h) {
      const int local = wave * 4 + h, row = m0 + 16 * r + local;
      if (row >= rows) break;  // Wave-uniform. Padded columns still participate in the transform.
      float v[4]{};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += __uint_as_float(stage[index(local, lane * 4) + i]);
      exl3::TransformOut(v, w.out_scale + col, w.logical_out - col, dst + size_t(row) * stride + min(col, w.logical_out));
    }
  }
}

// Dense sidecars are row-major [out,in]. The ordered path also handles
// non-tile widths (including the one-column confidence head).
__device__ inline float DenseWeight(Hy4DeviceLinear w, size_t i) {
  if (w.weight_f16) return Hy4Half(w.weight_f16[i]);
  if (w.weight_bf16) return Hy4Bf16(w.weight_bf16[i]);
  return w.weight_f32[i];
}

__global__ void __launch_bounds__(128) Hy4DenseOrderedKernel(
    Hy4DeviceLinear w, const float* src, int stride, float* dst, int out_stride) {
  const int row = blockIdx.y, col = blockIdx.x * 128 + threadIdx.x;
  if (col >= w.logical_out) return;
  src += size_t(row) * stride;
  float sum = 0;
#pragma unroll 8
  for (int d = 0; d < w.in_dim; ++d) sum += DenseWeight(w, size_t(col) * w.in_dim + d) * src[d];
  dst[size_t(row) * out_stride + col] = sum;
}

// A narrow output can put the entire projection on one CU if a thread
// owns a column. Split each long row across eight waves instead. The exact
// path retains the original sequential accumulation order.
template <bool F32>
__global__ void __launch_bounds__(256) Hy4DenseColumnGemvKernel(
    Hy4DeviceLinear w, const float* src, int stride, float* dst, int out_stride) {
  __shared__ float red[8];
  const int col = blockIdx.x, row = blockIdx.y;
  const size_t offset = size_t(col) * w.in_dim;
  const auto* weights = w.weight_f16 ? w.weight_f16 : w.weight_bf16;
  float sum = 0;
#pragma unroll 3
  for (int i = threadIdx.x * 4; i < w.in_dim; i += 1024) {
    float4 x;
    __builtin_memcpy(&x, src + size_t(row) * stride + i, sizeof(x));
    float4 v;
    if constexpr (F32) {
      __builtin_memcpy(&v, w.weight_f32 + offset + i, sizeof(v));
    } else {
      uint16_t bits[4];
      __builtin_memcpy(bits, weights + offset + i, sizeof(bits));
      auto value = [&](int d) { return w.weight_f16 ? Hy4Half(bits[d]) : Hy4Bf16(bits[d]); };
      v = make_float4(value(0), value(1), value(2), value(3));
    }
    sum = fmaf(v.x, x.x, sum);
    sum = fmaf(v.y, x.y, sum);
    sum = fmaf(v.z, x.z, sum);
    sum = fmaf(v.w, x.w, sum);
  }
  const float result = BlockSum<256>(sum, red);
  if (!threadIdx.x) dst[size_t(row) * out_stride + col] = result;
}

template <int R>
__global__ void __launch_bounds__(256) Hy4RouterF16GemvKernel(
    Hy4DeviceLinear w, const float* src, int rows, int stride, float* dst, int out_stride) {
  const int lane = threadIdx.x % 32, col = blockIdx.x * 8 + threadIdx.x / 32;
  if (col >= w.logical_out) return;
  const int first = blockIdx.y * R;
  float acc[R]{};
  const auto* weights = w.weight_f16 ? w.weight_f16 : w.weight_bf16;
  for (int d = lane * 8; d < w.in_dim; d += 256) {
    const uint4 word = *reinterpret_cast<const uint4*>(weights + size_t(col) * w.in_dim + d);
    const auto* v = reinterpret_cast<const uint16_t*>(&word);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float value = w.weight_f16 ? Hy4Half(v[j]) : Hy4Bf16(v[j]);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const int row = min(first + r, rows - 1);
        acc[r] = fmaf(value, src[size_t(row) * stride + d + j], acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float result = WaveSum(acc[r]);
    if (!lane && first + r < rows) dst[size_t(first + r) * out_stride + col] = result;
  }
}

// Split the FP32 operand into high and residual halves. Run four independent
// K quarters to limit accumulated WMMA error on close router scores.
using B16 = short __attribute__((ext_vector_type(16)));
template <bool Bf, bool Router>
__device__ __forceinline__ GemmF8 DenseTile(const float* x, const uint16_t* w, float scale, unsigned& risky) {
  GemmF8 dot{};
  if constexpr (Bf) {
    B16 hi, lo;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      hi[i] = Hy4BfBits(x[i]);
      lo[i] = Hy4BfBits(x[i] - Hy4Bf16(hi[i]));
    }
    const B16 b = *reinterpret_cast<const B16*>(w);
    dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lo, b, dot);
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(hi, b, dot);
  } else {
    GemmH16 hi, lo;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float scaled = x[i] * scale;
      hi[i] = _Float16(scaled);
      const float residual = scaled - float(hi[i]);
      lo[i] = _Float16(residual);
    }
    const GemmH16 b = *reinterpret_cast<const GemmH16*>(w);
    if constexpr (Router) {
      // With a scaled peak below 2^15, weights of 2^9 or more can cross
      // FP32's consecutive integer range. Test both FP16 exponents at once.
      const auto* packed = reinterpret_cast<const unsigned*>(&b);
#pragma unroll
      for (int i = 0; i < 8; ++i) risky |= packed[i] & (packed[i] >> 1) & 0x20002000u;
    }
    dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lo, b, dot);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(hi, b, dot);
  }
}

__global__ void __launch_bounds__(256) Hy4DenseScaleKernel(const float* x, int stride, int width, float* scales) {
  const int row = blockIdx.x;
  float peak = 0;
  for (int j = threadIdx.x; j < width; j += 256) peak = fmaxf(peak, fabsf(x[size_t(row) * stride + j]));
  __shared__ float maxima[8];
  for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i));
  if (!(threadIdx.x & 31)) maxima[threadIdx.x / 32] = peak;
  __syncthreads();
  if (!threadIdx.x) {
    for (float v : maxima) peak = fmaxf(peak, v);
    const int e = peak > 0 && isfinite(peak) ? min(126, 14 - ilogbf(peak)) : 0;
    scales[row] = ldexpf(1.f, e);
  }
}

template <bool Bf, bool Router = false>
__global__ void __launch_bounds__(128) Hy4RouterPrefillWmmaKernel(
    Hy4DeviceLinear w, const float* src, int rows, int stride, float* dst, int out_stride, const float* scales) {
  __shared__ GemmF8 part[4][2][32];
  // 2D band supertile groups 8 row blocks (128 rows) so weights are reused 8x and source stays in L2/MALL (W10-04).
  constexpr int kRowGroup = 8;
  const int n_cols = int(gridDim.x), n_rows = int(gridDim.y);
  const int linear = int(blockIdx.y) * n_cols + int(blockIdx.x);
  const int band = linear / (kRowGroup * n_cols);
  const int rem = linear - band * (kRowGroup * n_cols);
  const int band_rows = min(kRowGroup, n_rows - band * kRowGroup);
  const int col_blk = rem / band_rows;
  const int row_blk = band * kRowGroup + (rem - col_blk * band_rows);
  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32, col = col_blk * 32 + (lane & 15);
  const int first = row_blk * 16, m = min(first + (lane & 15), rows - 1);
  const float scale = Bf ? 1.f : scales[m];
  const uint16_t* weights = Bf ? w.weight_bf16 : w.weight_f16;
  __shared__ unsigned guard[4];
  unsigned risky[2]{};
  GemmF8 acc[2]{};
  for (int d = wave * 16; d < w.in_dim; d += 64) {
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int c = min(col + t * 16, w.logical_out - 1);
      acc[t] += DenseTile<Bf, Router>(src + size_t(m) * stride + d, weights + size_t(c) * w.in_dim + d, scale, risky[t]);
      if constexpr (Router) __builtin_amdgcn_sched_barrier(0);
    }
  }
  if constexpr (Router) {
    const unsigned lo = __builtin_amdgcn_ballot_w32(risky[0] != 0) & 0xffffu;
    const unsigned hi = __builtin_amdgcn_ballot_w32(risky[1] != 0) << 16;
    if (!lane) guard[wave] = lo | hi;
  }
  part[wave][0][lane] = acc[0];
  part[wave][1][lane] = acc[1];
  __syncthreads();
  const int t = wave / 2;
  if (col + 16 * t >= w.logical_out) return;
#pragma unroll
  for (int z = 0; z < 4; ++z) {
    const int i = z * 2 + (wave & 1), row = first + i * 2 + lane / 16;
    if (row < rows) {
      const float a = part[0][t][lane][i] + part[1][t][lane][i];
      const float b = part[2][t][lane][i] + part[3][t][lane][i];
      const int c = col + t * 16;
      float value = Bf ? (a + b) : (a + b) / scales[row];
      if constexpr (Router) {
        const unsigned mask = guard[0] | guard[1] | guard[2] | guard[3];
        if ((mask >> (c & 31)) & 1u) {
          value = 0;
#pragma unroll 1
          for (int d = 0; d < kHidden; ++d) value += src[size_t(row) * stride + d] * Hy4Half(weights[c * kHidden + d]);
        }
      }
      dst[size_t(row) * out_stride + c] = value;
    }
  }
}

constexpr float kIhcEps = 1.e-6f;
constexpr float kRmsEps = 1.e-5f;
constexpr float kEngramNormEps = 0x1p-23f;
constexpr int kFlat = kHcMult * kHidden;
constexpr int kHcColumns = 2 * kHcMult + 1;
constexpr int kPerThread = kHidden / 256;

__device__ inline float Logistic(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float InvNorm(float ss, int width, float eps = kRmsEps) {
  return 1.f / sqrtf(ss / float(width) + eps);
}

__global__ void __launch_bounds__(256) Hy4EmbedKernel(
    const uint16_t* table, const int32_t* tokens, float* streams, int stride) {
  const int row = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  const int token = tokens[row];
  const float value = token >= 0 && token < kVocab ? Hy4Bf16(table[token * kHidden + d]) : 0.f;
#pragma unroll
  for (int c = 0; c < kHcMult; ++c) streams[row * stride + c * kHidden + d] = value;
}

__global__ void __launch_bounds__(256) Hy4GatherHeadKernel(
    const int* ids, const float* normalized, int stride, int rows, float* x) {
  const int row = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  const int id = ids ? ids[row] : row;
  x[row * kHidden + d] = id >= 0 && id < rows ? normalized[id * stride + d] : 0.f;
}

template <int R>
__global__ void __launch_bounds__(256) Hy4IhcProjectTileKernel(
    const float* streams, int stride, int rows, const float* fn, int splits, float* part) {
  const int col = blockIdx.x, first = blockIdx.y * R, split = blockIdx.z;
  const int count = kFlat / splits;
  const auto* w = reinterpret_cast<const float4*>(fn);
  float sum[R]{};
  for (int i = threadIdx.x; i < count / 4; i += 256) {
    const int j = split * (count / 4) + i;
    const float4 v = col ? w[(col - 1) * (kFlat / 4) + j] : float4{};
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const auto* x = reinterpret_cast<const float4*>(streams + min(first + r, rows - 1) * stride);
      const float4 t = x[j], u = col ? v : t;
      sum[r] += (u.x * t.x + u.y * t.y) + (u.z * t.z + u.w * t.w);
    }
  }
  __shared__ float red[8];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float value = BlockSum<256>(sum[r], red);
    if (!threadIdx.x && first + r < rows) part[((first + r) * splits + split) * kHcColumns + col] = value;
  }
}

// Match the CPU inner product order when exact inference is requested.
__global__ void __launch_bounds__(32) Hy4IhcOrderedKernel(
    const float* streams, int stride, const float* fn, int cols, float* part) {
  const int row = blockIdx.x, col = threadIdx.x;
  if (col >= cols) return;
  const float* x = streams + row * stride;
  const float* w = col ? fn + (col - 1) * kFlat : x;
  float sum = 0;
#pragma unroll 8
  for (int i = 0; i < kFlat; ++i) sum += w[i] * x[i];
  part[row * kHcColumns + col] = sum;
}

__device__ inline float HcSum(const float* p, int col, int splits) {
  float sum = p[col];
  for (int s = 1; s < splits; ++s) sum += p[s * kHcColumns + col];
  return sum;
}

// In the exact path the FP32 branch is already in the output buffer, so
// lane zero can accumulate it in the CPU order without a second kernel.
template <bool Exact>
__device__ __forceinline__ float BranchInv(float ss, const float* branch, float* red) {
  if constexpr (!Exact) return InvNorm(BlockSum<256>(ss, red), kHidden);
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0;
#pragma unroll 8
    for (int i = 0; i < kHidden; ++i) sum += branch[i] * branch[i];
    red[0] = InvNorm(sum, kHidden);
  }
  __syncthreads();
  return red[0];
}

template <bool Exact>
__global__ void __launch_bounds__(256) Hy4IhcFinalizePreMixRmsNormKernel(
    const float* streams, int stride, const float* part, int splits, const float* base, const float* scale,
    const uint16_t* norm, float* post, float* y, int y_stride) {
  __shared__ float pre[kHcMult], red[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  part += row * splits * kHcColumns;
  if (tid < kHcMult) {
    const float inv = InvNorm(HcSum(part, 0, splits), kFlat);
    pre[tid] = Logistic(HcSum(part, 1 + tid, splits) * inv * scale[0] + base[tid]) + kIhcEps;
    if (post) {
      const float z = HcSum(part, 1 + kHcMult + tid, splits) * inv * scale[1] + base[kHcMult + tid];
      post[row * kHcMult + tid] = 2.f * Logistic(z) + kIhcEps;
    }
  }
  __syncthreads();
  y += row * y_stride;
  float mix[kPerThread]{}, ss = 0;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int d = tid + i * 256;
#pragma unroll
    for (int c = 0; c < kHcMult; ++c) mix[i] += pre[c] * streams[row * stride + c * kHidden + d];
    if constexpr (Exact) y[d] = mix[i];
    else ss += mix[i] * mix[i];
  }
  const float inv = BranchInv<Exact>(ss, y, red);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int d = tid + i * 256;
    y[d] = mix[i] * inv * Hy4Bf16(norm[d]);
  }
}

template <bool AddShared, bool Exact>
__global__ void __launch_bounds__(256) Hy4IhcPostNormResidualKernel(
    float* streams, int stride, const float* branch, int branch_stride, const float* shared, int shared_stride,
    const uint16_t* norm, const float* post, float* scratch) {
  __shared__ float red[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  scratch += row * kHidden;
  float v[kPerThread], ss = 0;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int d = tid + i * 256;
    v[i] = branch[row * branch_stride + d];
    if constexpr (AddShared) v[i] += shared[row * shared_stride + d];
    if constexpr (Exact) scratch[d] = v[i];
    else ss += v[i] * v[i];
  }
  const float inv = BranchInv<Exact>(ss, scratch, red);
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int d = tid + i * 256;
    const float x = v[i] * inv * Hy4Bf16(norm[d]);
#pragma unroll
    for (int c = 0; c < kHcMult; ++c) streams[row * stride + c * kHidden + d] += post[row * kHcMult + c] * x;
  }
}

__device__ inline float SwiGate(float gate, float up, bool routed) {
  if (routed) {
    gate = Hy4ClampGate(gate);
    up = Hy4ClampUp(up);
  }
  return gate * Logistic(gate) * up;
}

__global__ void __launch_bounds__(256) Hy4DenseSwiGluKernel(float* gate, const float* up, int stride, int mid) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (d >= mid) return;
  const int i = blockIdx.y * stride + d;
  gate[i] = SwiGate(gate[i], up[i], false);
}

template <bool Exact>
__global__ void __launch_bounds__(256) Hy4EngramHeadsKernel(
    const float* rows, const uint16_t* gain, float* input, int stride) {
  const int row = blockIdx.y, head = blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32, start = head * kChannels;
  rows += row * kEngramDim + start;
  float sum = 0;
  if constexpr (Exact) {
    if (!lane) for (int d = 0; d < kChannels; ++d) sum += rows[d] * rows[d];
    sum = __shfl(sum, 0);
  } else {
    for (int d = lane; d < kChannels; d += 32) sum += rows[d] * rows[d];
    sum = WaveSum(sum);
  }
  const float inv = InvNorm(sum, kChannels, kEngramNormEps);
  for (int d = lane; d < kChannels; d += 32)
    input[row * stride + start + d] = rows[d] * inv * Hy4Half(gain[start + d]);
}

// In each block the channels of a single residual stream use the same
// normalized query/key dot product. The four streams share the value signal.
struct EngramParams {
  const uint16_t *key_bias, *value_bias, *norm_key, *norm_query, *branch, *gamma;
  const int* tokens;
  const float *keys, *value;
  float* streams;
  int key_stride, value_stride, stream_stride;
};

template <bool Exact, class Term>
__device__ __forceinline__ float EngramSum(Term term, float* red) {
  float sum = 0;
  if constexpr (Exact) {
    __syncthreads();
    if (!threadIdx.x) {
#pragma unroll 4
      for (int d = 0; d < kHidden; ++d) sum += term(d);
      red[0] = sum;
    }
    __syncthreads();
    return red[0];
  } else {
#pragma unroll
    for (int d = threadIdx.x; d < kHidden; d += 256) sum += term(d);
    return BlockSum<256>(sum, red);
  }
}

template <bool Exact>
__global__ void __launch_bounds__(256) Hy4EngramMixKernel(EngramParams p) {
  const int row = blockIdx.x, start = blockIdx.y * kHidden;
  const int token = p.tokens[row];
  if (token == kPad || token == kImage) return;
  float* stream = p.streams + row * p.stream_stride + start;
  const float* key = p.keys + row * p.key_stride + start;
  const float* value = p.value + row * p.value_stride;
  __shared__ float red[8];
  auto k = [&](int d) { return key[d] + Hy4Half(p.key_bias[start + d]); };
  auto v = [&](int d) { return value[d] + Hy4Half(p.value_bias[d]); };
  auto inv = [&](auto term) { return InvNorm(EngramSum<Exact>(term, red), kHidden, kEngramNormEps); };
  const float ik = inv([&](int d) { return k(d) * k(d); });
  const float iq = inv([&](int d) { return stream[d] * stream[d]; });
  const float iv = inv([&](int d) { return v(d) * v(d); });
  const float dot = EngramSum<Exact>([&](int d) {
    const float a = k(d) * ik * Hy4Half(p.norm_key[start + d]);
    const float b = stream[d] * iq * Hy4Half(p.norm_query[start + d]);
    return a * b;
  }, red) / sqrtf(float(kHidden));
  const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float gate = Logistic(dot == 0 ? 0 : copysignf(mag, dot));
  for (int d = threadIdx.x; d < kHidden; d += 256) {
    const float signal = v(d) * iv * Hy4Bf16(p.gamma[d]);
    stream[d] += signal * (gate + Hy4Half(p.branch[start + d]));
  }
}

// One Wave32 selects one row without inter-wave reductions. Keep the score
// and ID separate: truncating the score to pack an ID changes close ties.
__global__ void __launch_bounds__(32) Hy4MoeGateSigmoidTop16Kernel(
    const float* logits, const float* correction, int* ids, float* weights) {
  static_assert(kExperts % 32 == 0 && kTopK <= 32);
  __shared__ float scores[kExperts];
  constexpr int per_lane = kExperts / 32;
  const int lane = threadIdx.x, row = blockIdx.x;
  uint32_t keys[per_lane];
#pragma unroll
  for (int i = 0; i < per_lane; ++i) {
    const int e = i * 32 + lane;
    scores[e] = Logistic(logits[row * kExperts + e]);
    keys[i] = Hy4RouteKey(scores[e] + correction[e]);
  }
  GemmWaveSync();
  float sum = 0.f;
  int selected = 0;
#pragma unroll 1
  for (int k = 0; k < kTopK; ++k) {
    uint32_t best = 0;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) best = max(best, keys[i]);
#pragma unroll
    for (int d = 16; d; d >>= 1) best = max(best, __shfl_xor(best, d));
    int id = kExperts;
#pragma unroll
    for (int i = per_lane - 1; i >= 0; --i) if (keys[i] == best) id = i * 32 + lane;
#pragma unroll
    for (int d = 16; d; d >>= 1) id = min(id, __shfl_xor(id, d));
#pragma unroll
    for (int i = 0; i < per_lane; ++i) if (id == i * 32 + lane) keys[i] = 0;
    sum += scores[id];
    if (lane == k) selected = id;
  }
  if (lane < kTopK) {
    ids[row * kTopK + lane] = selected;
    weights[row * kTopK + lane] = (scores[selected] / (sum + 1e-20f)) * kRouteScale;
  }
}

struct RouteTile { int id, first, count; };

// Each active expert consumes one initial tile. An extra tile requires
// another full tile of routes. Restore the original rank before combining.
__global__ void __launch_bounds__(256) Hy4GroupRoutesKernel(
    const int* ids, int routes, int height, int* order, RouteTile* tiles, int capacity) {
  __shared__ int count[kExperts], start[kExperts], first_tile[kExperts + 1];
  const int tid = threadIdx.x;
  for (int i = tid; i < kExperts; i += 256) count[i] = 0;
  __syncthreads();
  for (int i = tid; i < routes; i += 256) atomicAdd(count + ids[i], 1);
  __syncthreads();
  if (!tid) {
    int cursor = 0, tile = 0;
    for (int e = 0; e < kExperts; ++e) {
      start[e] = cursor;
      first_tile[e] = tile;
      cursor += count[e];
      tile += (count[e] + height - 1) / height;
    }
    first_tile[kExperts] = tile;
  }
  __syncthreads();
  for (int e = tid; e < kExperts; e += 256) {
    for (int r = 0; r < count[e]; r += height)
      tiles[first_tile[e] + r / height] = {e, start[e] + r, min(height, count[e] - r)};
  }
  for (int i = first_tile[kExperts] + tid; i < capacity; i += 256) tiles[i] = {-1, 0, 0};
  __syncthreads();
  for (int r = tid; r < routes; r += 256) order[atomicAdd(start + ids[r], 1)] = r;
}

enum class Projection : int { Gate, Up, Down };
struct ExpertJob {
  const Hy4DeviceMlp* experts;
  const int* ids;
  const int* order;
  const RouteTile* tiles;
  int routes, packed_pitch;
  Projection kind;
  uint16_t* packed;
  float* partial;
  float* result;
  const float* latent;
  int latent_stride;
  float *gate, *up;

  __device__ int RouteIndex(int packed_row) const {
    return order ? Hy4ReadUniformDesc(order, packed_row) : packed_row;
  }
  __device__ Hy4DeviceLinear Linear(int id) const {
    const auto& expert = experts[id];
    const auto* w = kind == Projection::Gate ? &expert.gate : kind == Projection::Up ? &expert.up : &expert.down;
    return Hy4ReadUniformDesc(w, 0);
  }
};
static_assert(kMoeInter == kLatentMoe && (kLatentMoe * sizeof(float)) % 4096 != 0);

template <bool Down, bool Packed>
__global__ void __launch_bounds__(256) Hy4PackRoutesKernel(ExpertJob j) {
  const int wave = blockIdx.x * 8 + threadIdx.x / 32, row = wave / (kLatentMoe / 128);
  if (row >= j.routes) return;
  const int slot = j.RouteIndex(row), id = Hy4ReadUniformDesc(j.ids, slot);
  const auto w = j.Linear(id);
  if (!Down && !w.exl3_k) return;
  const int d = wave % (kLatentMoe / 128) * 128 + (threadIdx.x % 32) * 4;
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if constexpr (Down) {
      const int offset = slot * kMoeInter + d + i;
      x[i] = SwiGate(j.gate[offset], j.up[offset], true);
      if (!w.exl3_k) j.gate[offset] = x[i];
    } else x[i] = j.latent[slot / kTopK * j.latent_stride + d + i];
  }
  if (w.exl3_k) {
    const int offset = Packed ? (d / 16 * j.packed_pitch + row) * 16 + d % 16 : row * kLatentMoe + d;
    Hy4TransformIn64(x, w.in_scale + d, j.packed + offset);
  }
}

// Use both scale vectors on the same source row. The up pack fits in the
// up buffer until the two projections finish.
__global__ void __launch_bounds__(256) Hy4PackDecodePairKernel(ExpertJob j) {
  const int wave = blockIdx.x * 8 + threadIdx.x / 32, row = wave / (kLatentMoe / 128);
  const int slot = j.RouteIndex(row), id = Hy4ReadUniformDesc(j.ids, slot);
  const int d = wave % (kLatentMoe / 128) * 128 + (threadIdx.x % 32) * 4;
  float g[4], u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) g[i] = u[i] = j.latent[slot / kTopK * j.latent_stride + d + i];
  const auto* expert = j.experts + id;
  const int offset = row * kLatentMoe + d;
  Hy4TransformIn64(g, expert->gate.in_scale + d, j.packed + offset);
  Hy4TransformIn64(u, expert->up.in_scale + d, reinterpret_cast<uint16_t*>(j.up) + offset);
}

template <int K, int R, bool GateUp = false>
__global__ void __launch_bounds__(256) Hy4MoeFastGemvKernel(ExpertJob j) {
  if constexpr (GateUp) {
    const bool up = blockIdx.z;
    j.kind = up ? Projection::Up : Projection::Gate;
    if (up) {
      j.packed = reinterpret_cast<uint16_t*>(j.up);
      j.partial = j.gate;
    }
  }
  // A single row has distinct IDs in rank order and needs no grouping.
  const RouteTile tile = R == 1 ? RouteTile{Hy4ReadUniformDesc(j.ids, blockIdx.y), int(blockIdx.y), 1}
                                : Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (tile.count == 0) return;
  const auto w = j.Linear(tile.id);
  if (w.exl3_k != K || w.front_s) return;
  constexpr int capacity = K == 4 ? kLatentMoe : 8 * 64;
  alignas(16) __shared__ uint32_t weights[8][Hy4MoeChunk<K>::kWords], xs[capacity];
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), b = blockIdx.x * 8 + wave;
  const auto* input = j.packed + tile.first * kLatentMoe;
  auto* out = j.partial + tile.first * kLatentMoe;
  if constexpr (K == 4) {
    if (Hy4ResidentExpert(w, uintptr_t(input))) {
      if (tile.count == 1) return Hy4ResidentDot<4, 1>(w, input, b, 0, 1, out, weights[wave], xs);
      if (tile.count == 2) return Hy4ResidentDot<4, 2>(w, input, b, 0, 1, out, weights[wave], xs);
    }
  }
  LiveChunkDot<K, R>(w, input, tile.count, b, 0, 1, out, weights[wave], xs);
}

template <int K, int Height, bool PackDown = false>
__global__ void __launch_bounds__(128) Hy4RouteProjectKernel(ExpertJob j) {
  const RouteTile tile = Hy4ReadUniformDesc(j.tiles, blockIdx.y);
  if (!tile.count) return;
  if constexpr (K == 4 && Height == kHy4PairRows) {
    if (tile.count <= 64) return;  // Handled by zero-spill Hy4RouteProject64Kernel.
  }
  const auto w = j.Linear(tile.id);
  if (w.exl3_k != K || w.front_s) return;
  const Exl3GemmJob job{w.tiles, reinterpret_cast<const __half*>(j.packed), j.partial, nullptr,
                        kLatentMoe, kMoeInter, tile.first + tile.count, 1, K, j.packed_pitch, 0};
  if constexpr (Height == kHy4PairRows) {
    // Keep both column tiles in registers. The four waves together own
    // all 128 columns of the output transform for this expert.
    constexpr int rm = Height / 16;
    static_assert(Height == 128 && kGemmPairWords <= 16 * 128);
    alignas(16) __shared__ uint32_t stage[K == 4 ? kDoubleStage : 16 * 128];
    GemmF8 acc[2 * rm];
    const Exl3GemmItem item{0, 0, tile.first, int(blockIdx.x * 8)};
    // Straight-line Expert=false body eliminates 8-way PHI splitting and all 96 baseline VGPR spills.
    if constexpr (K == 4) Hy4StagedBody<K, false>(job, item, stage, acc);
    else MoeWindowBody<K, rm, 2, false, true, true>(job, item, stage, acc);

    // Wave w emits rows 4*i+w. Fetch their original slots in one load
    // per wave, without reading past the last route of a partial tile.
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
    const int slots = j.order[tile.first + min(4 * lane + wave, tile.count - 1)];
    const int d = blockIdx.x * 128 + lane * 4;
    uint16_t scale[4];
    __builtin_memcpy(scale, w.out_scale + d, sizeof(scale));
    uint16_t down_scale[4];
    if constexpr (PackDown) {
      const auto down = Hy4ReadUniformDesc(&j.experts[tile.id].down, 0);
      __builtin_memcpy(down_scale, down.in_scale + d, sizeof(down_scale));
    }
    // Swap 16-column halves on odd rows to avoid LDS bank conflicts.
    auto index = [](int row, int col) { return row * 128 + (col ^ ((row & 1) << 4)); };
#pragma unroll
    for (int r = 0; r < rm; ++r) {
      if (16 * r >= tile.count) continue;
      GemmGroupSync();  // Finish weight exchanges or reads of the previous stripe.
#pragma unroll
      for (int n = 0; n < 2; ++n) {
#pragma unroll
        for (int z = 0; z < 8; ++z)
          stage[index(2 * z + lane / 16, (2 * wave + n) * 16 + (lane & 15))] = __float_as_uint(acc[n * rm + r][z]);
      }
      GemmGroupSync();
#pragma unroll 1
      for (int h = 0; h < 4; ++h) {
        const int local = 4 * h + wave;
        if (16 * r + local >= tile.count) break;  // Wave-uniform for TransformOut.
        const int slot = __builtin_amdgcn_readlane(slots, 4 * r + h);
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __uint_as_float(stage[index(local, lane * 4) + i]);
        if constexpr (PackDown) {
          // The gate stays in original rank order. Feed the down projection
          // in expert order without writing an intermediate FP32 up matrix.
          float x[4];
          exl3::TransformOut(v, scale, 4, x);
#pragma unroll
          for (int i = 0; i < 4; ++i) x[i] = SwiGate(j.gate[slot * kLatentMoe + d + i], x[i], true);
          const int row = tile.first + 16 * r + local;
          const int offset = (d / 16 * j.packed_pitch + row) * 16 + d % 16;
          Hy4TransformIn64(x, down_scale, reinterpret_cast<uint16_t*>(j.result) + offset);
        } else Hy4TransformOut128(v, scale, 4, j.result + slot * kLatentMoe + d);
      }
    }
  } else {
    __shared__ uint32_t ws[kGemmWeightWords];
    const Exl3GemmItem item{0, 0, tile.first, int(blockIdx.x * 4)};
    Exl3GemmBody<K, Height / 16, true, false, 1, false, true, true, false>(job, item, ws);
  }
}

#include "gpu_wide_kernels.h"

// All official routed widths use K4/K5 engine order. Unusual checkpoint
// widths use the same ordered dot as the target, including when grouped.
template <int K, bool Packed>
__device__ __forceinline__ void ExpertPair(Hy4DeviceLinear w, ExpertJob j, int row, int pair) {
  const auto* x = j.packed + row * (Packed ? 16 : kLatentMoe);
  OrderedPair<K>(w, x, pair, j.partial + row * kLatentMoe, Packed ? j.packed_pitch : 1);
}

template <bool Exact, bool Packed>
__global__ void __launch_bounds__(128) Hy4MoeExactGemvKernel(ExpertJob j) {
  const RouteTile tile = Exact ? RouteTile{0, int(blockIdx.x / (kLatentMoe / 256)), 1} :
                         j.tiles ? Hy4ReadUniformDesc(j.tiles, blockIdx.y) : RouteTile{0, int(blockIdx.y), 1};
  const int first = tile.first, n = tile.count;
  if (n == 0) return;
  const int id = Hy4ReadUniformDesc(j.ids, j.RouteIndex(first));
  const auto w = j.Linear(id);
  if (!Exact && (w.exl3_k == 3 || w.exl3_k == 35 || w.exl3_k == 4 || w.exl3_k == 5) && !w.front_s) return;
  const int pair = blockIdx.x % (kLatentMoe / 256) * 128 + threadIdx.x;
  for (int row = first; row < first + n; ++row) {
    switch (w.exl3_k) {
      case 3: ExpertPair<3, Packed>(w, j, row, pair); break;
      case 35: ExpertPair<35, Packed>(w, j, row, pair); break;
      case 4: ExpertPair<4, Packed>(w, j, row, pair); break;
      case 5: ExpertPair<5, Packed>(w, j, row, pair); break;
      case 6: ExpertPair<6, Packed>(w, j, row, pair); break;
      case 7: ExpertPair<7, Packed>(w, j, row, pair); break;
      case 8: ExpertPair<8, Packed>(w, j, row, pair); break;
      default: {
        const int slot = j.RouteIndex(row);
        const float* src = j.kind == Projection::Down ? j.gate + slot * kMoeInter : j.latent + slot / kTopK * j.latent_stride;
        float a = 0.f, b = 0.f;
        for (int i = 0; i < kLatentMoe; ++i) {
          a += src[i] * DenseWeight(w, (2 * pair) * kLatentMoe + i);
          b += src[i] * DenseWeight(w, (2 * pair + 1) * kLatentMoe + i);
        }
        j.partial[row * kLatentMoe + 2 * pair] = a;
        j.partial[row * kLatentMoe + 2 * pair + 1] = b;
      }
    }
  }
}

__global__ void __launch_bounds__(256) Hy4UnpackRoutesKernel(ExpertJob j) {
  const int wave = blockIdx.x * 8 + threadIdx.x / 32, row = wave / (kLatentMoe / 128);
  if (row >= j.routes) return;
  const int slot = j.RouteIndex(row), id = Hy4ReadUniformDesc(j.ids, slot);
  const auto w = j.Linear(id);
  const int d = wave % (kLatentMoe / 128) * 128 + (threadIdx.x % 32) * 4;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = j.partial[row * kLatentMoe + d + i];
  float* dst = j.result + slot * kLatentMoe + d;
  if (w.exl3_k) exl3::TransformOut(v, w.out_scale + d, 4, dst);
  else for (int i = 0; i < 4; ++i) dst[i] = v[i];
}

// Paired projections already restored their slots. Check the remaining
// formats once per expert tile, not once per 128-value transform.
__global__ void __launch_bounds__(128) Hy4UnpackFallbackRoutesKernel(ExpertJob j) {
  const auto tile = Hy4ReadUniformDesc(j.tiles, blockIdx.x);
  if (!tile.count) return;
  const auto w = j.Linear(tile.id);
  if ((w.exl3_k == 3 || w.exl3_k == 35 || w.exl3_k == 4 || w.exl3_k == 5) && !w.front_s) return;
  for (int r = threadIdx.x / 32; r < tile.count; r += 4) {
    const int row = tile.first + r, slot = j.RouteIndex(row);
    for (int d = (threadIdx.x & 31) * 4; d < kLatentMoe; d += 128) {
      float v[4];
      __builtin_memcpy(v, j.partial + row * kLatentMoe + d, sizeof(v));
      float* dst = j.result + slot * kLatentMoe + d;
      if (w.exl3_k) exl3::TransformOut(v, w.out_scale + d, 4, dst);
      else __builtin_memcpy(dst, v, sizeof(v));
    }
  }
}

__global__ void __launch_bounds__(256) Hy4MoeLatentCombineKernel(
    const float* experts, const float* weights, float* latent, int stride) {
  const int row = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
  float sum = 0;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int slot = row * kTopK + k;
    sum += weights[slot] * experts[slot * kLatentMoe + d];
  }
  latent[row * stride + d] = sum;
}

}  // namespace compute
#endif  // __HIPCC__

}  // namespace crucible::hy4flash
