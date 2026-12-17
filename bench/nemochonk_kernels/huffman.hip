// hipcc -std=c++20 -O3 -I. --offload-arch=gfx1151 bench/nemochonk_kernels/huffman.hip -o huffman
// huffman PATH OFFSET_BYTES [ROWS]     (little-endian BF16, row-major, 3072 columns)
#include "bench/common.h"
#include "bench/moe_pair_stats.h"
#include "engine/gfx1151/cache_hints.h"
#include "huffman_wave.h"

#include <cmath>
#include <random>

namespace nemochonk::huffman {
namespace {
using crucible::LoadB128;
using crucible::StreamRsrc;
using crucible::U32x4;
constexpr unsigned kThreads = 256;
constexpr unsigned kWaves = kThreads / kLanes;
constexpr unsigned kFlushBytes = 64u << 20;
constexpr int kCold = 6;  // slc dlc for weight and row reads, not for the reused x and table.

__device__ __forceinline__ float Dot2(float acc, uint32_t pair, const float* x) {
  acc = fmaf(__uint_as_float(pair << 16), x[0], acc);
  return fmaf(__uint_as_float(pair & 0xffff0000u), x[1], acc);
}

// Each lane uses four independent chains of 24 FP32 FMAs. Never change the
// weight order between the two paths, including the native row fallback.
__device__ __forceinline__ float Reduce(const float (&a)[kStreams]) {
  float sum = (a[0] + a[1]) + (a[2] + a[3]);
#pragma unroll
  for (int step = 1; step < 32; step *= 2) sum += __shfl_xor(sum, step, 32);
  return sum;
}

__device__ __forceinline__ float NativeRow(__amdgpu_buffer_rsrc_t data, unsigned base,
                                           const float* x, unsigned lane) {
  float a[kStreams]{};
#pragma unroll
  for (unsigned t = 0; t < kSlices; ++t) {
#pragma unroll
    for (unsigned g = 0; g < kStreams; ++g) {
      const unsigned col = ((g * kSlices + t) * kLanes + lane) * 8;
      const auto w = LoadB128<kCold>(data, base + col * 2, 0);
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) a[g] = Dot2(a[g], w[i], x + col + 2 * i);
    }
  }
  return Reduce(a);
}

__global__ __launch_bounds__(kThreads) void NativeGemv(const uint16_t* weights, const float* x,
                                                        float* out, unsigned rows) {
  const unsigned row = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (row >= rows) return;
  const auto data = StreamRsrc(reinterpret_cast<const uint32_t*>(weights), rows * kCols * 2);
  const unsigned lane = threadIdx.x % kLanes;
  const float sum = NativeRow(data, row * kCols * 2, x, lane);
  if (lane == 0) out[row] = sum;
}

// Scan two 16-bit lengths per lane. The maximum sum is 32 * (128 + 31),
// so no carry can reach the upper half. Each scan yields two bit offsets.
__device__ __forceinline__ uint32_t Exclusive(uint32_t lengths, unsigned lane) {
  // DPP row_shr zero-fills at the left edge of each 16-lane row.
  // Broadcast the lower row's total to carry it into the upper row.
  uint32_t v = lengths;
  v += __builtin_amdgcn_mov_dpp(int(v), 0x111, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x112, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x114, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x118, 0xf, 0xf, true);
  const uint32_t carry = __builtin_amdgcn_readlane(v, 15);
  return v - lengths + (lane >= 16 ? carry : 0);
}

__global__ __launch_bounds__(kThreads) void HuffmanGemv(const uint32_t* words, unsigned word_bytes,
                                                         const Row* index, const U32x4* table,
                                                         unsigned escape_bits, const float* x,
                                                         float* out, unsigned rows) {
  __shared__ uint32_t lut[kTableSize];
  static_assert(kTableSize == kThreads * 4);
  const auto entry = table[threadIdx.x];
  const unsigned row = blockIdx.x * kWaves + threadIdx.x / kLanes;
  const unsigned lane = threadIdx.x % kLanes;
  const auto data = StreamRsrc(words, word_bytes);
  const auto headers = StreamRsrc(reinterpret_cast<const uint32_t*>(index), rows * sizeof(Row));
  // Keep all waves active through the barrier. Tail waves prefetch row zero.
  const unsigned header = (row < rows ? row : 0) * sizeof(Row);
  const auto start = LoadB128<kCold>(headers, header, 0);
  const auto lengths = __builtin_amdgcn_raw_buffer_load_b32(headers, header + 16 + lane * 4, 0, kCold);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) lut[4 * threadIdx.x + i] = entry[i];
  // A local-only fence lets header reads stay in flight during LUT staging.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  if (row >= rows) return;
  if (start[0] == start[1]) {
    const float sum = NativeRow(data, start[0] * 4, x, lane);
    if (lane == 0) out[row] = sum;
    return;
  }

  const unsigned even = Exclusive(lengths & 0x00ff00ff, lane);
  const unsigned odd = Exclusive((lengths >> 8) & 0x00ff00ff, lane);
  Window streams[kStreams];
#pragma unroll
  for (unsigned g = 0; g < kStreams; ++g) {
    const unsigned bit = ((g % 2 ? odd : even) >> (g / 2 * 16)) & 65535;
    streams[g] = __builtin_bit_cast(Window, LoadB128<kCold>(data, (start[g] + bit / 32) * 4, 0));
    streams[g].Advance(bit & 31);
  }

  float a[kStreams]{};
  const unsigned low_base = start[0] * 4 - kCols;
#pragma unroll
  for (unsigned t = 0; t < kSlices; ++t) {
    U32x4 low[2];
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      low[j] = LoadB128<kCold>(data, low_base + ((2 * t + j) * kLanes + lane) * 16, 0);
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
      for (unsigned g = 0; g < kStreams; ++g) {
        const unsigned col = ((g * kSlices + t) * kLanes + lane) * 8 + i * 2;
        const uint32_t bytes = low[g / 2][(g % 2) * 2 + i / 2];
        const auto pair = streams[g].Next(lut, escape_bits, bytes, i % 2);
        a[g] = Dot2(a[g], pair, x + col);
      }
    }
  }
  const float sum = Reduce(a);
  if (lane == 0) out[row] = sum;
}

// One full read and write of a separate 64 MiB allocation, in the same
// stream as the events. The start event follows this launch in stream order.
__global__ void Flush(uint4* data) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint4 v = data[i];
  data[i] = make_uint4(v.x + i + 1, v.y + i + 2, v.z + i + 3, v.w + i + 4);
}

template <typename T>
struct Device {
  T* ptr = nullptr;
  explicit Device(size_t n, const T* src = nullptr) {
    HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    if (src) HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(T), hipMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { HIP_CHECK(hipFree(ptr)); }
};

float Reference(const uint16_t* w, const float* x) {
  float lanes[32];
  for (unsigned lane = 0; lane < 32; ++lane) {
    float sum[4]{};
    for (unsigned g = 0; g < 4; ++g) {
      for (unsigned t = 0; t < 3; ++t) {
        for (unsigned j = 0; j < 8; ++j) {
          const unsigned k = g * 768 + t * 256 + lane * 8 + j;
          const auto weight = std::bit_cast<float>(uint32_t{w[k]} << 16);
          sum[g] = std::fma(weight, x[k], sum[g]);
        }
      }
    }
    lanes[lane] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
  }
  for (unsigned d = 1; d < 32; d *= 2) {
    for (unsigned i = 0; i < 32; i += 2 * d) lanes[i] += lanes[i + d];
  }
  return lanes[0];
}

void Check(const Device<float>& native, const Device<float>& decoded, const std::vector<uint16_t>& w,
           const float* x, const Packed& packed) {
  const size_t rows = packed.rows.size();
  std::vector<float> a(rows), b(rows);
  HIP_CHECK(hipMemcpy(a.data(), native.ptr, rows * 4, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(b.data(), decoded.ptr, rows * 4, hipMemcpyDeviceToHost));
  unsigned cpu_rows = 0;
  bool checked_raw = false;
  for (size_t r = 0; r < rows; ++r) {
    const bool sample = r % std::max<size_t>(1, rows / 64) == 0 || r + 1 == rows ||
                        (!checked_raw && packed.rows[r].Raw());
    float expected = a[r];
    if (sample) {
      expected = Reference(w.data() + r * kCols, x);
      checked_raw |= packed.rows[r].Raw();
      ++cpu_rows;
    }
    if (!std::isfinite(a[r]) || std::bit_cast<uint32_t>(a[r]) != std::bit_cast<uint32_t>(b[r]) ||
        std::bit_cast<uint32_t>(a[r]) != std::bit_cast<uint32_t>(expected)) {
      std::fprintf(stderr, "row=%zu native=%a decoded=%a expected=%a\n", r, a[r], b[r], expected);
      throw std::runtime_error("non-finite output or parity failure");
    }
  }
  std::printf("parity_ulp=0 gpu_rows=%zu cpu_rows=%u\n", rows, cpu_rows);
}

void Benchmark(const std::vector<uint16_t>& w, const Packed& packed) {
  const unsigned rows = packed.rows.size();
  std::array<float, kCols> x;
  std::mt19937 rng(0x6888a6c4);
  for (float& value : x) value = (int(rng() >> 8) - 0x800000) * 0x1p-23f;
  Device<uint16_t> native(w.size(), w.data());
  Device<uint32_t> words(packed.words.size(), packed.words.data());
  Device<Row> index(rows, packed.rows.data());
  Device<uint32_t> lut(kTableSize, packed.table.data());
  Device<float> input(kCols, x.data()), a(rows), b(rows);
  Device<uint4> eviction(kFlushBytes / sizeof(uint4));
  HIP_CHECK(hipMemset(eviction.ptr, 0x51, kFlushBytes));
  HIP_CHECK(hipMemset(a.ptr, 0xff, rows * 4));
  HIP_CHECK(hipMemset(b.ptr, 0x7f, rows * 4));
  const unsigned blocks = (rows + kWaves - 1) / kWaves;
  auto launch = [&](bool compressed) {
    if (compressed) {
      HuffmanGemv<<<blocks, kThreads>>>(words.ptr, packed.words.size() * 4, index.ptr,
                                        reinterpret_cast<const U32x4*>(lut.ptr), packed.escape_bits,
                                        input.ptr, b.ptr, rows);
    } else {
      NativeGemv<<<blocks, kThreads>>>(native.ptr, input.ptr, a.ptr, rows);
    }
    HIP_CHECK(hipGetLastError());
  };
  launch(false);
  launch(true);
  Check(a, b, w, x.data(), packed);

  bench::EventTimer timer;
  bench::Sampler sampler(1);
  std::vector<crucible_bench::PairSample> pairs;
  for (unsigned n = 0; n < 8; ++n) {
    crucible_bench::PairSample p{};
    for (unsigned arm = 0; arm < 4; ++arm) {
      const bool compressed = arm == 1 || arm == 2;
      Flush<<<kFlushBytes / sizeof(uint4) / kThreads, kThreads>>>(eviction.ptr);
      HIP_CHECK(hipGetLastError());
      // Telemetry may include the end of the flush. The event interval cannot.
      sampler.Start();
      timer.Begin();
      launch(compressed);
      p[arm] = timer.EndMs();
      sampler.Stop();
      std::printf("pair=%u arm=%u variant=%s ms=%.6f samples=%zu sclk_mhz=%.1f ppt_w=%.2f temp_c=%.1f\n",
                  n, arm, compressed ? "huffman" : "native", p[arm], sampler.Count(), sampler.MeanMhz(),
                  sampler.MeanWatts(), sampler.MaxTemp());
    }
    std::fflush(stdout);
    pairs.push_back(p);
  }
  Check(a, b, w, x.data(), packed);
  const auto stats = crucible_bench::PairStats(pairs);
  std::printf("pairs=8 flush_rw_mib=64 native_ms=%.6f huffman_ms=%.6f paired_delta_ms=%.6f "
              "min_delta_ms=%.6f max_delta_ms=%.6f latency_reduction_pct=%.3f "
              "native_GBs=%.3f huffman_effective_GBs=%.3f huffman_storage_GBs=%.3f\n",
              stats.baseline, stats.candidate, stats.delta, stats.minimum_delta, stats.maximum_delta,
              100 * (1 - stats.candidate / stats.baseline), w.size() * 2e-6 / stats.baseline,
              w.size() * 2e-6 / stats.candidate, packed.Bytes() * 1e-6 / stats.candidate);
}
}  // namespace
}  // namespace nemochonk::huffman

int main(int argc, char** argv) try {
  namespace h = nemochonk::huffman;
  if (argc != 3 && argc != 4) throw std::invalid_argument("usage: huffman PATH OFFSET_BYTES [ROWS=262144]");
  const auto weights = h::ReadMatrix(argv[1], argv[2], argc == 4 ? argv[3] : "262144");
  const auto packed = h::Pack(weights);
  std::printf("rows=%zu cols=%u offset_bytes=%s native_bytes=%zu packed_bytes=%zu raw_rows=%zu "
              "bits_per_weight=%.6f saved_mib=%.3f\n",
              packed.rows.size(), h::kCols, argv[2], weights.size() * 2, packed.Bytes(), packed.RawRows(),
              8.0 * packed.Bytes() / weights.size(), (weights.size() * 2.0 - packed.Bytes()) / (1 << 20));
  std::fflush(stdout);
  h::Benchmark(weights, packed);
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
