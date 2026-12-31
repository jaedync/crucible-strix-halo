// gfx1151. A GEMV workgroup splits 16 dot products across four waves.
// Each wave uses a BF16 WMMA with a replicated activation row. Prefill
// fills the other rows and reuses the same weight fragment. Both paths
// visit the same K groups and reduce the same four FP32 partials.
#include "linear.h"

#include "../../gfx1151/cache_hints.h"
#include "../../gfx1151/channel_stagger.h"
#include "../../runtime/fatal.h"

namespace crucible::nemochonk {
namespace {

enum class Kind { BF16, MXFP8, MXFP4 };
using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using PackedMxWords = unsigned __attribute__((ext_vector_type(2)));
constexpr int kStrip = 128;  // Four independent 32-value MX blocks.
constexpr int kStream = 6;   // slc dlc

__device__ __forceinline__ uint16_t bf16(float x) {
  const unsigned bits = __float_as_uint(x);
  return (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
}

// A zero exponent is not a zero scale. The MX minimum is 2^-127.
__device__ __forceinline__ float pow2(unsigned biased) {
  return __uint_as_float(biased ? biased << 23 : 1u << 22);
}

// gfx11 has no FP8 WMMA. Fuse E4M3FN packing and unpacking in registers.
// For exponent p, one FP32 ulp at 2^(p+20) is 2^(p-3), exactly the FP8
// step. Clamp p at -6 for subnormals. The add rounds to nearest even;
// subtracting the bias is exact. The MX scales are powers of two.
__device__ __forceinline__ uint16_t mxfp8(uint16_t bits, unsigned e) {
  const float x = __uint_as_float(unsigned(bits & 0x7fff) << 16);
  const float a = fminf(448.f, x * pow2(254 - e));
  const unsigned exp = __float_as_uint(fmaxf(a, 0x1p-6f)) & 0x7f800000;
  const float bias = __uint_as_float(exp + (20u << 23));
  const float q = __fadd_rn(a, bias) - bias;
  return (bits & 0x8000) | (__float_as_uint(q * pow2(e)) >> 16);
}

template <int Width, bool MX>
__device__ __forceinline__ void write_x(uint16_t* dst, const float (&x)[Width]) {
  uint16_t v[Width];
  unsigned peak = 0;
#pragma unroll
  for (int i = 0; i < Width; ++i) {
    v[i] = bf16(x[i]);
    peak = max(peak, unsigned(v[i] & 0x7fff));
  }
  if constexpr (MX) {
#pragma unroll
    for (int d = 16 / Width; d > 0; d /= 2) peak = max(peak, __shfl_xor(peak, d));
    // 448 = 1.75 * 2^8. Compare the BF16 significand to 1.75 to get
    // ceil(log2(peak / 448)) without a floating log or a division.
    const int e = max(0, int(peak >> 7) - 8 + ((peak & 127) > 96));
#pragma unroll
    for (int i = 0; i < Width; ++i) v[i] = mxfp8(v[i], e);
  }
  __builtin_memcpy(dst, v, sizeof(v));
}

__device__ __forceinline__ void write_fp4(uint16_t* dst, PackedMxWords packed, unsigned e) {
  // v_perm looks up four magnitudes at once. The two source registers
  // hold the E2M1 table times two: 0, 1, 2, 3, 4, 6, 8, 12.
  const float scale = e == 255 ? __uint_as_float(0x7fc00000) : 0.5f * pow2(e);
#pragma unroll
  for (int word = 0; word < 2; ++word) {
    uint16_t values[8];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const unsigned bytes = packed[word] >> (half * 4);
      const unsigned mags = __builtin_amdgcn_perm(0x0c080604, 0x03020100, bytes & 0x07070707);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float v = float((mags >> (8 * j)) & 255) * scale;
        const unsigned sign = ((bytes >> (8 * j)) & 8) << 12;
        values[2 * j + half] = sign | (__float_as_uint(v) >> 16);
      }
    }
    __builtin_memcpy(dst + word * 8, values, sizeof(values));
  }
}

// Eight BF16 values of padding rotate consecutive rows across LDS banks.
// Reuse the storage for the reduction only after all waves have finished.
template <int M, int N>
union alignas(16) Tile {
  uint16_t data[M + N][kStrip + 8];
  float partial[4][M * N];
};

__device__ __forceinline__ B16 fragment(const uint16_t* src) {
  B16 v;
  __builtin_memcpy(&v, src, sizeof(v));
  return v;
}

// Only LDS is shared between waves. A global fence would invalidate
// read-only X lines and wait for the next strip's memory requests.
__device__ __forceinline__ void tile_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <Kind F, int M, int N, bool Gathered = false>
__device__ __forceinline__ void project(Tile<M, N>& tile, float* y, const float* x,
    const void* weight, const void* scales, int rows, int n, int k, unsigned mask,
    const int* slot_map = nullptr) {
  static_assert((N == 16 && (M == 1 || M == 4 || M == 16)) || (N == 32 && M == 32));
  constexpr int threads = 8 * N;
  constexpr int width = M == 1 ? 1 : 4;
  constexpr int loads = M * kStrip / (threads * width);
  constexpr int fragments = M == 32 ? 2 : 1;
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
  const int split = wave & 3, col0 = blockIdx.x * N;
  const int cols = min(N, n - col0);
  const size_t base = size_t(col0) * k;
  const size_t start = F == Kind::MXFP4 ? base / 2 : base * 2;
  auto* ptr = const_cast<uint8_t*>(static_cast<const uint8_t*>(weight) + start);
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(ptr, short(0), -1, kBufferWord3);
  const int ar = t * width / kStrip, ak = t * width % kStrip;
  constexpr int chunk = F == Kind::MXFP4 ? 16 : 8;
  const int br = t * chunk / kStrip, bk = t * chunk % kStrip;
  struct Strip {
    float a[loads][width];
    U32x4 dense[2];
    PackedMxWords expert;
    unsigned e[2];
  };
  auto load = [&](int begin) {
    Strip s{};
    // Adjacent lanes read adjacent bytes. Only the final K strip or
    // output tile needs a boundary check. All MX tails contain whole blocks.
    if constexpr (F == Kind::MXFP4) {
      if (br < cols && begin + bk < k) {
        const unsigned off = (unsigned(br) * k + bk) / 2;
        s.expert = __builtin_amdgcn_raw_buffer_load_b64(resource, off, begin / 2, kStream);
        s.e[0] = static_cast<const uint8_t*>(scales)[base / 32 + off / 16 + begin / 32];
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = br + j * (N / 2);
        if (r < cols && begin + bk < k) {
          const unsigned off = unsigned(r) * k + bk;
          s.dense[j] = LoadB128<kStream>(resource, 2 * off, 2 * unsigned(begin));
          if constexpr (F == Kind::MXFP8) {
            const float scale = static_cast<const float*>(scales)[base / 32 + (off + begin) / 32];
            s.e[j] = __float_as_uint(scale);
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < loads; ++j) {
      const int r = ar + j * (threads * width / kStrip);
      if (r < rows && begin + ak < k) {
        const size_t sr = Gathered ? size_t(slot_map[r]) : size_t(r);
        __builtin_memcpy(s.a[j], x + sr * k + begin + ak, sizeof(s.a[j]));
      }
    }
    return s;
  };

  // Choose the phase by physical output column, never by batch position
  // or routing order. This keeps the same dot order at every tile height.
  const int strips = (k - 1) / kStrip + 1;
  const ChannelStagger traversal{strips, DenseChannelOffset(strips, 0, col0 / 32)};
  Strip data = load(traversal(0) * kStrip);
  F8 sums[fragments]{};
  for (int step = 0; step < strips; ++step) {
    // Keep the next raw loads in flight during conversion and WMMA.
    Strip next{};
    if (step + 1 < strips) next = load(traversal(step + 1) * kStrip);
    if constexpr (F == Kind::MXFP4) {
      write_fp4(tile.data[M + br] + bk, data.expert, data.e[0]);
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint16_t values[8];
        __builtin_memcpy(values, &data.dense[j], sizeof(values));
        if constexpr (F == Kind::MXFP8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) values[i] = mxfp8(values[i], data.e[j] >> 23);
        }
        __builtin_memcpy(tile.data[M + br + j * (N / 2)] + bk, values, sizeof(values));
      }
    }
#pragma unroll
    for (int j = 0; j < loads; ++j)
      write_x<width, F != Kind::BF16>(tile.data[ar + j * (threads * width / kStrip)] + ak,
                                     data.a[j]);
    tile_barrier();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pos = split * 32 + h * 16;
      const B16 b = fragment(tile.data[M + (wave / 4) * 16 + (lane & 15)] + pos);
#pragma unroll
      for (int j = 0; j < fragments; ++j) {
        const int r = j * 16 + (lane & (M < 16 ? M - 1 : 15));
        const B16 a = fragment(tile.data[r] + pos);
        sums[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, sums[j]);
      }
    }
    tile_barrier();
    data = next;
  }
#pragma unroll
  for (int j = 0; j < fragments; ++j) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = j * 16 + 2 * z + (lane >> 4);
      const int c = (wave / 4) * 16 + (lane & 15);
      if (r < M) tile.partial[split][r * N + c] = sums[j][z];
    }
  }
  tile_barrier();
  for (int i = t; i < M * N; i += threads) {
    const int r = i / N, c = i % N;
    if (r < rows && c < cols && ((mask >> r) & 1)) {
      const float lo = tile.partial[0][i] + tile.partial[1][i];
      const float hi = tile.partial[2][i] + tile.partial[3][i];
      const size_t dr = Gathered ? size_t(slot_map[r]) : size_t(r);
      y[dr * n + col0 + c] = lo + hi;
    }
  }
}

template <Kind F, int M, int N>
__global__ void __launch_bounds__(8 * N) dense_kernel(float* y, const float* x, const uint16_t* w,
                                                       const float* s, int m, int n, int k) {
  __shared__ Tile<M, N> tile;
  const size_t row = size_t(blockIdx.y) * M;
  project<F>(tile, y + row * n, x + row * k, w, s, min(M, m - int(row)), n, k, ~0u);
}

// A partial strip fits in one wave per output, without LDS or padded WMMA
// products. On gfx1151 those products can shift an isolated -128 by one ULP.
__global__ void __launch_bounds__(128) wave_projection(float* y, const float* x, const uint16_t* w,
                                                      const float* scales, int n, int k) {
  const int lane = threadIdx.x & 31, col = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (col >= n) return;
  const size_t row = blockIdx.y;
  float sum = 0;
  for (size_t i = lane; i < size_t(k); i += 32) {
    const size_t index = size_t(col) * k + i;
    const float input[1] = {x[row * k + i]};
    uint16_t a, b = w[index];
    if (scales) {
      // MX dimensions are multiples of 32, so all lanes participate in write_x.
      write_x<1, true>(&a, input);
      b = mxfp8(b, __float_as_uint(scales[index / 32]) >> 23);
    } else {
      a = bf16(input[0]);
    }
    sum = fmaf(__uint_as_float(unsigned(a) << 16), __uint_as_float(unsigned(b) << 16), sum);
  }
  for (int d = 16; d > 0; d /= 2) sum += __shfl_down(sum, d);
  if (lane == 0) y[row * n + col] = sum;
}

template <bool Group>
__global__ void __launch_bounds__(128) experts_kernel(float* y, const float* x,
    const uint8_t* const* w, const uint8_t* const* scales, const int* ids,
    int count, int n, int k, bool broadcast) {
  const int slot = int(blockIdx.y), e = ids[slot];
  if (unsigned(e) >= 512) {
    // Device IDs cannot be validated on the host without a synchronization.
    const int col = int(blockIdx.x) * 16 + int(threadIdx.x);
    if (threadIdx.x < 16 && col < n) y[size_t(slot) * n + col] = __uint_as_float(0x7fc00000);
    return;
  }
  if constexpr (Group) {
    // Group matching routes for expert e across the full batch (not a 16-slot window,
    // which misses cross-client matches when top_k = 10). Up to 16 routes share one
    // expert weight stream per elected block (0-ULP identical K-strip order).
    __shared__ int matched[16];
    __shared__ int m_count;
    __shared__ union {
      Tile<1, 16> t1;
      Tile<4, 16> t4;
      Tile<16, 16> t16;
    } shared_tile;
    if (threadIdx.x == 0) {
      int before = 0;
      for (int s = 0; s < slot; ++s) {
        if (ids[s] == e) ++before;
      }
      if (before & 15) {
        m_count = 0;
      } else {
        int m = 0;
        for (int s = slot; s < count && m < 16; ++s) {
          if (ids[s] == e) matched[m++] = s;
        }
        m_count = m;
      }
    }
    tile_barrier();
    const int m = m_count;
    if (m == 0) return;
    if (m == 1) {
      project<Kind::MXFP4, 1, 16, false>(shared_tile.t1, y + size_t(slot) * n, x + size_t(slot) * k,
                                         w[e], scales[e], 1, n, k, 1);
    } else if (m <= 4) {
      project<Kind::MXFP4, 4, 16, true>(shared_tile.t4, y, x, w[e], scales[e], m, n, k, ~0u, matched);
    } else {
      project<Kind::MXFP4, 16, 16, true>(shared_tile.t16, y, x, w[e], scales[e], m, n, k, ~0u, matched);
    }
    return;
  }
  __shared__ Tile<1, 16> single;
  project<Kind::MXFP4>(single, y + size_t(slot) * n, broadcast ? x : x + size_t(slot) * k,
                       w[e], scales[e], 1, n, k, 1);
}

void check_launch() {
  const auto error = hipGetLastError();
  if (error != hipSuccess) throw FatalError(FatalKind::kDevice, 1, hipGetErrorString(error));
}

template <Kind F, int M, int N = 16>
void dense(float* y, const float* x, const uint16_t* w, const float* s, int m, int n, int k) {
  const dim3 grid((n - 1) / N + 1, (m - 1) / M + 1);
  dense_kernel<F, M, N><<<grid, 8 * N>>>(y, x, w, s, m, n, k);
}

}  // namespace

void gpu_linear(float* y, const float* x, const uint16_t* w, const float* scales,
                int m, int n, int k) {
  linear_detail::check_shape(m, n, k, scales != nullptr);
  if (m == 0) return;
  if (k < kStrip || k % 32) {
    wave_projection<<<dim3((n - 1) / 4 + 1, m), 128>>>(y, x, w, scales, n, k);
  } else {
    auto launch = [&]<Kind F>() {
      if (m == 1) dense<F, 1>(y, x, w, scales, m, n, k);
      else if (m <= 4) dense<F, 4>(y, x, w, scales, m, n, k);
      else if (m <= 16) dense<F, 16>(y, x, w, scales, m, n, k);
      else dense<F, 32, 32>(y, x, w, scales, m, n, k);
    };
    if (scales) launch.operator()<Kind::MXFP8>();
    else launch.operator()<Kind::BF16>();
  }
  check_launch();
}

void gpu_experts(float* y, const float* x, const uint8_t* const* w,
                 const uint8_t* const* scales, const int* ids, int count,
                 int n, int k, bool broadcast) {
  linear_detail::check_shape(count, n, k, true);
  if (count == 0) return;
  const dim3 grid((n - 1) / 16 + 1, count);
  if (count >= 16 && !broadcast)
    experts_kernel<true><<<grid, 128>>>(y, x, w, scales, ids, count, n, k, false);
  else
    experts_kernel<false><<<grid, 128>>>(y, x, w, scales, ids, count, n, k, broadcast);
  check_launch();
}

}  // namespace crucible::nemochonk
