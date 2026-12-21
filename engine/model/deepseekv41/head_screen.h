// Optional DeepSeek-V4.1-Flash head. Only the block ranking is approximate. The selected
// blocks use the same K=6 trellis, input transform and staggered FP32 GEMV as RunDeviceLinear.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../gfx1151/prefill_wmma.h"
#include "../../runtime/meminfo.h"
#include "gpu_kernels.h"

namespace crucible::deepseekv41 {
namespace head_screen {

inline constexpr int kH = kDeepseekV41Flash.hidden_size;
inline constexpr int kV = kDeepseekV41Flash.vocab_size;
inline constexpr int kQ2Groups = kH / 64;
inline constexpr int kBlocks = kV / 128;
inline constexpr int kRows = 6;
inline constexpr int kMaxB = 64;
static_assert(kH % 1024 == 0 && kV % 128 == 0 && kQ2Groups * 2 <= 256);

// One allocation. Graph replays use fixed addresses and share scratch on a single stream.
struct alignas(256) Storage {
  uint4 words[kQ2Groups * kV];
  __half scales[kQ2Groups * kV];
  __half xh[kRows * kH];
  float maxima[kRows * kBlocks];
  int chosen[kRows * kMaxB];
};

// The Q2 table, unlike the native trellis, is front ordered. A wave loads one group
// pair and one 16-token tile. The two halves of the wave own consecutive groups.
__device__ __forceinline__ int FrontIndex(int pair, int tile, int lane) {
  return (pair * (kV / 16) + tile) * 32 + lane;
}

__device__ __forceinline__ float Quantize(float x, float inv) {
  return fminf(fmaxf(rintf(x * inv + 1.5f), 0.f), 3.f);
}

// One workgroup builds 128 rows by 64 columns, entirely on the GPU. The loader transposes
// the checkpoint to [out_tile][in_tile][dword] (stream_loader.h, kExl3Trellis).
__global__ void __launch_bounds__(256) BuildQ2Kernel(const uint32_t* __restrict__ tiles,
                                                     const __half* __restrict__ out_scale,
                                                     uint4* __restrict__ words, __half* __restrict__ scales) {
  constexpr int T = TileDwords(6);
  __shared__ float mat[64][128];
  const int block = blockIdx.x, group = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const LaneWindow<6> win(lane);
  const int b = block * 8 + wave;
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    const int a = group * 4 + j;
    const uint32_t* tp = tiles + (b * (kH / 16) + a) * T;
    __half2 p[4];
    DecodeLane<6, kMulTrue16, kCbMul1>(tp[win.d0], tp[(win.d0 + 1) % T], tp[(win.d0 + 2) % T], win.shift, p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = j * 16 + (lane & 3) * 2 + (i & 1) * 8;
      const int r = wave * 16 + (lane >> 2) + (i >> 1) * 8;
      const float2 f = __half22float2(p[i]);
      mat[c][r] = f.x;
      mat[c + 1][r] = f.y;
    }
  }
  __syncthreads();

  // Fold the output transform into the coarse weights. The input stays in the EXL3 domain.
  __half sc[4];
  LinScaleLane(out_scale, block * 128 + lane * 4, sc);
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    float* src = mat[wave * 8 + i] + lane * 4;
    float v[4];
    LinOutLane<true>(src, sc, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) src[j] = v[j];
  }
  __syncthreads();
  if (tid >= 128) return;

  // Minimize squared error over 16 candidate scales, with the actual FP16 rounding.
  float amax = 0.f;
#pragma unroll 4
  for (int c = 0; c < 64; ++c) amax = fmaxf(amax, fabsf(mat[c][tid]));
  float best = 0.f, min_error = INFINITY;
  if (amax > 0.f && isfinite(amax)) {
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
      const float s = RoundH(amax / 1.5f * (1.f - 0.03f * k));
      if (!(s > 0.f)) continue;
      const float inv = 1.f / s;
      float error = 0.f;
#pragma unroll 4
      for (int c = 0; c < 64; ++c) {
        const float x = mat[c][tid];
        const float d = x - (Quantize(x, inv) - 1.5f) * s;
        error = fmaf(d, d, error);
      }
      if (error < min_error) {
        min_error = error;
        best = s;
      }
    }
  }
  const float inv = best > 0.f ? 1.f / best : 0.f;
  uint32_t w[4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = i * 16 + j * 2;
      const uint32_t lo = static_cast<uint32_t>(Quantize(mat[c][tid], inv));
      const uint32_t hi = static_cast<uint32_t>(Quantize(mat[c + 1][tid], inv));
      w[i] |= (lo | (hi << 16)) << (j * 2);
    }
  }
  const int dst = FrontIndex(group >> 1, block * 8 + (tid >> 4), (group & 1) * 16 + (tid & 15));
  words[dst] = make_uint4(w[0], w[1], w[2], w[3]);
  scales[dst] = __float2half(best);
}

// Each workgroup owns exactly one vocabulary block. Clear the old shortlist before rescoring.
__device__ __forceinline__ void ClearLogits(float* logits, int rows) {
  for (int i = threadIdx.x; i < rows * 128; i += 256) {
    logits[(i >> 7) * kV + blockIdx.x * 128 + (i & 127)] = -INFINITY;
  }
}

__device__ __forceinline__ float TileMax(float x) {
#pragma unroll
  for (int d = 1; d < 16; d *= 2) x = fmaxf(x, __shfl_xor(x, d));
  return x;
}

template <int Rows>
__device__ __forceinline__ void StoreMax(const float (&wave_max)[8][Rows], int n, float* maxima) {
  __syncthreads();
  const int r = threadIdx.x;
  if (r < n) {
    float m = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w][r]);
    maxima[r * kBlocks + blockIdx.x] = m;
  }
}

// Decode: reuse the input for all 128 tokens. Setting the FP16 exponent bits yields 1024 + q.
// Subtract 1025.5 * sum(x) once per group so each pair needs only a mask, an OR and a dot.
template <int Rows>
__global__ void __launch_bounds__(256) Q2VecKernel(const uint4* __restrict__ words,
                                                   const __half* __restrict__ scales,
                                                   const __half* __restrict__ xh, float* __restrict__ maxima,
                                                   float* __restrict__ logits) {
  static_assert(Rows == 1 || Rows == 2);
  __shared__ uint32_t xs[Rows][32][kQ2Groups + 1];  // Odd stride for the transpose into LDS.
  __shared__ float offset[Rows][kQ2Groups];
  __shared__ float wave_max[8][Rows];
  const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
  const int tile = blockIdx.x * 8 + wave;
  ClearLogits(logits, Rows);
  for (int i = t; i < Rows * (kH / 2); i += 256) {
    xs[i / (kH / 2)][i & 31][(i >> 5) % kQ2Groups] = reinterpret_cast<const uint32_t*>(xh)[i];
  }
  __syncthreads();
  if (t < Rows * kQ2Groups) {
    const int r = t / kQ2Groups, g = t % kQ2Groups;
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < 32; ++p) {
      const float2 f = __half22float2(__builtin_bit_cast(__half2, xs[r][p][g]));
      sum += f.x + f.y;
    }
    offset[r][g] = 1025.5f * sum;
  }
  __syncthreads();

  auto scale = [&](int i) {
    const uint16_t bits = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(scales) + i);
    return __half2float(__ushort_as_half(bits));
  };
  uint4 q0 = LoadNT(words + FrontIndex(0, tile, lane)), q1 = LoadNT(words + FrontIndex(1, tile, lane));
  float s0 = scale(FrontIndex(0, tile, lane)), s1 = scale(FrontIndex(1, tile, lane));
  float acc[Rows] = {};
#pragma unroll 1
  for (int pair = 0; pair < kQ2Groups / 2; pair += 2) {
    uint4 next0 = {}, next1 = {};
    float ns0 = 0.f, ns1 = 0.f;
    if (pair + 2 < kQ2Groups / 2) {
      const int i0 = FrontIndex(pair + 2, tile, lane), i1 = FrontIndex(pair + 3, tile, lane);
      next0 = LoadNT(words + i0);
      next1 = LoadNT(words + i1);
      ns0 = scale(i0);
      ns1 = scale(i1);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int g = (pair + u) * 2 + (lane >> 4);
      const uint4 q = u == 0 ? q0 : q1;
      const uint32_t w[4] = {q.x, q.y, q.z, q.w};
      float part[Rows];
#pragma unroll
      for (int r = 0; r < Rows; ++r) part[r] = -offset[r][g];
#pragma unroll
      for (int p = 0; p < 32; ++p) {
        const uint32_t raw = ((w[p >> 3] >> (2 * (p & 7))) & 0x00030003u) | 0x64006400u;
        const __half2 v = __builtin_bit_cast(__half2, raw);
#pragma unroll
        for (int r = 0; r < Rows; ++r) part[r] = Dot2(v, __builtin_bit_cast(__half2, xs[r][p][g]), part[r]);
      }
#pragma unroll
      for (int r = 0; r < Rows; ++r) acc[r] = fmaf(part[r], u == 0 ? s0 : s1, acc[r]);
    }
    q0 = next0;
    q1 = next1;
    s0 = ns0;
    s1 = ns1;
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const float m = TileMax(acc[r] + __shfl_xor(acc[r], 16));
    if (lane == 0) wave_max[wave][r] = m;
  }
  StoreMax(wave_max, Rows, maxima);
}

__device__ __forceinline__ prefill::H16 Unpack16(uint32_t w, _Float16 scale) {
  using H2 = _Float16 __attribute__((ext_vector_type(2)));
  const H2 bias = {1024.f, 1024.f}, center = {1.5f, 1.5f}, sc = {scale, scale};
  prefill::H16 result;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const uint32_t raw = ((w >> (p * 2)) & 0x00030003u) | 0x64006400u;
    const H2 v = ((__builtin_bit_cast(H2, raw) - bias) - center) * sc;
    result[p * 2] = v[0];
    result[p * 2 + 1] = v[1];
  }
  return result;
}

// Verification: a single pass over the Q2 table for 3..6 rows. Two half-waves exchange
// the group pair so WMMA sees the same 16 columns in both halves.
__global__ void __launch_bounds__(256) Q2WmmaKernel(const uint4* __restrict__ words,
                                                    const __half* __restrict__ scales,
                                                    const __half* __restrict__ xh, int rows,
                                                    float* __restrict__ maxima, float* __restrict__ logits) {
  alignas(16) __shared__ _Float16 xs[kRows][512];
  __shared__ float wave_max[8][kRows];
  const int t = threadIdx.x, wave = t >> 5, lane = t & 31, row = lane & 15;
  const int tile = blockIdx.x * 8 + wave;
  ClearLogits(logits, rows);
  prefill::F8 acc = {};
#pragma unroll 1
  for (int ch = 0; ch < kH / 512; ++ch) {
    const int i0 = FrontIndex(ch * 4, tile, lane);
    uint4 cur = LoadNT(words + i0);
    uint32_t bits = __half_as_ushort(scales[i0]);
    if (ch > 0) __syncthreads();
#pragma unroll 1
    for (int r = 0; r < rows; ++r) {
      const auto* src = reinterpret_cast<const uint32_t*>(xh + r * kH + ch * 512);
      reinterpret_cast<uint32_t*>(xs[r])[t ^ (r * 4)] = src[t];
    }
    __syncthreads();
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      uint4 next = {};
      uint32_t next_bits = 0;
      if (p != 3) {
        const int i = FrontIndex(ch * 4 + p + 1, tile, lane);
        next = LoadNT(words + i);
        next_bits = __half_as_ushort(scales[i]);
      }
      const uint4 peer = make_uint4(__shfl_xor(cur.x, 16), __shfl_xor(cur.y, 16),
                                    __shfl_xor(cur.z, 16), __shfl_xor(cur.w, 16));
      const uint32_t other = __shfl_xor(bits, 16);
      const uint4 a = lane < 16 ? cur : peer, b = lane < 16 ? peer : cur;
      const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      const _Float16 sa = __builtin_bit_cast(_Float16, static_cast<uint16_t>(lane < 16 ? bits : other));
      const _Float16 sb = __builtin_bit_cast(_Float16, static_cast<uint16_t>(lane < 16 ? other : bits));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const prefill::H16 bw = Unpack16(w[i], i < 4 ? sa : sb);
        prefill::H16 af = {};
        if (row < rows) {
          const int c = p * 16 + i * 2;
          auto* dst = reinterpret_cast<U32x4*>(&af);
          const auto* src = reinterpret_cast<const U32x4*>(xs[row]);
          dst[0] = src[c ^ row];
          dst[1] = src[(c + 1) ^ row];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc);
        __builtin_amdgcn_sched_barrier(0);
      }
      cur = next;
      bits = next_bits;
    }
  }
#pragma unroll
  for (int i = 0; i < kRows / 2; ++i) {
    const float m = TileMax(acc[i]);
    if (row == 0) wave_max[wave][prefill::FragmentRow(i)] = m;
  }
  StoreMax(wave_max, rows, maxima);
}

// Sorting key: numeric maximum first, then smaller block ID. Zero means already used.
// Canonicalize signed zero and put NaNs with -infinity. Even that key is greater than zero.
using Key = unsigned long long;
__device__ __forceinline__ Key BlockKey(float value, int block) {
  const uint32_t bits = __float_as_uint(isnan(value) ? -INFINITY : (value == 0.f ? 0.f : value));
  const uint32_t rank = (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<Key>(rank) << 32) | static_cast<uint32_t>(kBlocks - block);
}

__device__ __forceinline__ Key MaxKey(Key a, Key b) { return a > b ? a : b; }

__global__ void __launch_bounds__(256) SelectKernel(const float* __restrict__ maxima, int top_b,
                                                    int* __restrict__ chosen) {
  constexpr int per_thread = (kBlocks + 255) / 256;
  __shared__ Key wave_best[8], winner;
  const int r = blockIdx.x, t = threadIdx.x;
  Key keys[per_thread] = {};
#pragma unroll
  for (int j = 0; j < per_thread; ++j) {
    const int i = t + j * 256;
    if (i < kBlocks) keys[j] = BlockKey(maxima[r * kBlocks + i], i);
  }
  for (int slot = 0; slot < top_b; ++slot) {
    Key best = 0;
#pragma unroll
    for (int j = 0; j < per_thread; ++j) best = MaxKey(best, keys[j]);
#pragma unroll
    for (int d = 16; d > 0; d /= 2) best = MaxKey(best, __shfl_xor(best, d));
    if ((t & 31) == 0) wave_best[t >> 5] = best;
    __syncthreads();
    if (t < 32) {
      best = t < 8 ? wave_best[t] : 0;
#pragma unroll
      for (int d = 4; d > 0; d /= 2) best = MaxKey(best, __shfl_xor(best, d));
      if (t == 0) {
        winner = best;
        chosen[r * top_b + slot] = kBlocks - static_cast<int>(static_cast<uint32_t>(best));
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < per_thread; ++j) {
      if (keys[j] == winner) keys[j] = 0;
    }
  }
}

// Redirect only the workgroup's block ID. Keep the native chunk order, scale and WHT
// epilogue, including the dependence of the channel stagger on the original block ID.
__global__ void __launch_bounds__(256) RescoreKernel(const uint32_t* __restrict__ tiles,
                                                     const __half* __restrict__ out_scale,
                                                     const __half* __restrict__ xh, const int* __restrict__ chosen,
                                                     float* __restrict__ logits) {
  alignas(16) __shared__ uint32_t wt[8 * 8 * TileDwords(6)];
  alignas(16) __shared__ uint32_t xs[8 * 64];
  const int r = blockIdx.y;
  const int block = chosen[r * gridDim.x + blockIdx.x];
  Dsv41Exl3FastGemvBody<6, 1, true>(tiles, out_scale, xh + r * kH, kH, kV, 1, block, 0, 1,
                                    /*stagger=*/1, /*round_bf16=*/0, kV, 0, logits + r * kV, wt, xs);
}

// The model does not include runtime/batch_admission.h; it reads the same host guard here. Non-movable GTT allocations
// cannot use free CMA pages. Unknown availability disables the screen. This is a start-time read, so it credits the
// amdgpu page pool of freed GPU buffers (GPUReclaim) as StartHostMemoryFromMeminfo does.
inline size_t HostFreeBytes() {
  std::ifstream file("/proc/meminfo");
  std::ostringstream all;
  all << file.rdbuf();
  const std::string text = all.str();
  std::istringstream lines(text);
  size_t available = 0, cma = 0;
  for (std::string line; std::getline(lines, line);) {
    if (!line.starts_with("MemAvailable:") && !line.starts_with("CmaFree:")) continue;
    std::istringstream input(line);
    std::string key, unit, extra;
    size_t kib;
    if (!(input >> key >> kib >> unit) || unit != "kB" || input >> extra || kib > SIZE_MAX / 1024) return 0;
    (key == "MemAvailable:" ? available : cma) = kib * 1024;
  }
  const size_t base = available > cma ? available - cma : 0;
  uint64_t total = 0;
  const uint64_t credit = crucible::GpuReclaimCreditFromMeminfo(text, &total);
  if (credit == 0) return base;
  return size_t(std::min<uint64_t>(crucible::SaturatedSum(base, credit), std::max<uint64_t>(total, base)));
}

}  // namespace head_screen

class Dsv41HeadScreen {
 public:
  static constexpr size_t Bytes() noexcept { return sizeof(head_screen::Storage); }
  static constexpr bool FitsMemory(size_t device_free, size_t host_free) noexcept {
    constexpr size_t required = Bytes() + (size_t{1} << 30);
    return device_free >= required && host_free >= required;
  }

  bool Ready() const noexcept { return memory_.base != nullptr; }

  // Each launch of Score replaces this list. The draft uses it immediately
  // on the same stream to avoid reading bias rows for masked tokens.
  const int* Blocks(int row, int top_b) const {
    if (!Ready() || row < 0 || row >= head_screen::kRows || (top_b != 32 && top_b != 64)) {
      throw std::invalid_argument("deepseek_v41: invalid screen row");
    }
    return reinterpret_cast<const head_screen::Storage*>(memory_.base)->chosen + row * top_b;
  }

  // Call once, after the model and workspace allocations, outside stream capture. The
  // original device head must remain alive and immutable for every replay.
  bool Init(const Dsv41DeviceLinear& head, hipStream_t stream = nullptr) {
    using namespace head_screen;
    if (Ready()) throw std::logic_error("deepseek_v41: head screen already initialized");
    if (head.exl3_k != 6 || head.in_dim != kH || head.out_dim != kV || !head.tiles ||
        !head.in_scale || !head.out_scale) return false;
    size_t free = 0, total = 0;
    HIP_OK(hipMemGetInfo(&free, &total));
    if (!FitsMemory(free, HostFreeBytes())) return false;
    // A NaN in an unselected block would otherwise become -inf instead of
    // reaching the sampler. Check both FP16 scale arrays once at load.
    std::vector<uint16_t> bits(kV);
    auto finite = [&](const __half* values, int n) {
      HIP_OK(hipMemcpyWithStream(bits.data(), values, n * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
      return std::all_of(bits.begin(), bits.begin() + n, [](uint16_t v) { return (v & 0x7c00u) != 0x7c00u; });
    };
    if (!finite(head.in_scale, kH) || !finite(head.out_scale, kV)) return false;
    Dsv41DeviceArena pending;
    const hipError_t err = hipMalloc(&pending.base, Bytes());
    if (err == hipErrorOutOfMemory) {
      (void)hipGetLastError();  // Consume this optional allocation's error before the native fallback.
      return false;
    }
    HIP_OK(err);
    pending.capacity = Bytes();
    auto* d = reinterpret_cast<Storage*>(pending.base);
    hipLaunchKernelGGL(BuildQ2Kernel, dim3(kBlocks, kQ2Groups), dim3(256), 0, stream, head.tiles,
                       head.out_scale, d->words, d->scales);
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(stream));
    head_ = head;
    memory_ = std::move(pending);
    return true;
  }

  // All work is enqueued on stream. No allocation, CPU selection or host transfer on replay.
  void Score(const float* x, int rows, int top_b, float* logits, hipStream_t stream) const {
    using namespace head_screen;
    if (!Ready() || !x || !logits || rows < 1 || rows > kRows || (top_b != 32 && top_b != kMaxB)) {
      throw std::invalid_argument("deepseek_v41: invalid head screen arguments");
    }
    auto* d = reinterpret_cast<Storage*>(memory_.base);
    hipLaunchKernelGGL(Dsv41Exl3InTransformKernel, dim3(rows * kH / 1024), dim3(256), 0, stream,
                       x, head_.in_scale, rows, kH, d->xh);
    HIP_OK(hipGetLastError());
    if (rows == 1) {
      hipLaunchKernelGGL(Q2VecKernel<1>, dim3(kBlocks), dim3(256), 0, stream, d->words, d->scales,
                         d->xh, d->maxima, logits);
    } else if (rows == 2) {
      hipLaunchKernelGGL(Q2VecKernel<2>, dim3(kBlocks), dim3(256), 0, stream, d->words, d->scales,
                         d->xh, d->maxima, logits);
    } else {
      hipLaunchKernelGGL(Q2WmmaKernel, dim3(kBlocks), dim3(256), 0, stream, d->words, d->scales,
                         d->xh, rows, d->maxima, logits);
    }
    HIP_OK(hipGetLastError());
    hipLaunchKernelGGL(SelectKernel, dim3(rows), dim3(256), 0, stream, d->maxima, top_b, d->chosen);
    HIP_OK(hipGetLastError());
    hipLaunchKernelGGL(RescoreKernel, dim3(top_b, rows), dim3(256), 0, stream, head_.tiles,
                       head_.out_scale, d->xh, d->chosen, logits);
    HIP_OK(hipGetLastError());
  }

 private:
  Dsv41DeviceLinear head_;
  Dsv41DeviceArena memory_;
};

}  // namespace crucible::deepseekv41
