// hipcc -std=c++20 -O3 -I. --offload-arch=gfx1151 bench/nemochonk_kernels/huffman.hip -o huffman
// huffman PATH OFFSET_BYTES [ROWS]     (little-endian BF16, row-major, 3072 columns)
#include "../common.h"
#include "../moe_pair_stats.h"
#include "../../engine/model/nemochonk/kernels/huffman_device.h"
#include "huffman_input.h"

#include <cmath>
#include <random>

namespace crucible::nemochonk::kernels::huffman {
namespace {
constexpr unsigned kFlushBytes = 64u << 20;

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
           const float* x, const Packed& packed, unsigned batch) {
  const size_t rows = packed.rows.size();
  std::vector<float> a(rows*batch), b(rows*batch);
  HIP_CHECK(hipMemcpy(a.data(), native.ptr, a.size()*4, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(b.data(), decoded.ptr, b.size()*4, hipMemcpyDeviceToHost));
  unsigned cpu_rows = 0;
  bool checked_raw = false;
  for (size_t r = 0; r < a.size(); ++r) {
    const bool sample = (r%rows) % std::max<size_t>(1,rows/64)==0 || (r%rows)+1==rows ||
                        (!checked_raw && packed.rows[r%rows].Raw());
    float expected = a[r];
    if (sample) {
      expected = Reference(w.data()+(r%rows)*kCols,x+(r/rows)*kCols);
      checked_raw |= packed.rows[r%rows].Raw();
      ++cpu_rows;
    }
    if (!std::isfinite(a[r]) || std::bit_cast<uint32_t>(a[r]) != std::bit_cast<uint32_t>(b[r]) ||
        std::bit_cast<uint32_t>(a[r]) != std::bit_cast<uint32_t>(expected)) {
      std::fprintf(stderr, "row=%zu native=%a decoded=%a expected=%a\n", r, a[r], b[r], expected);
      throw std::runtime_error("non-finite output or parity failure");
    }
  }
  std::printf("parity_ulp=0 gpu_rows=%zu cpu_rows=%u R=%u\n",a.size(),cpu_rows,batch);
}

void Benchmark(const std::vector<uint16_t>& w, const Packed& packed, unsigned batch) {
  const unsigned rows = packed.rows.size();
  std::vector<float> x(batch*kCols);
  std::mt19937 rng(0x6888a6c4);
  for (float& value : x) value = (int(rng() >> 8) - 0x800000) * 0x1p-23f;
  Device<uint16_t> native(w.size(), w.data());
  Device<uint32_t> words(packed.words.size(), packed.words.data());
  Device<Row> index(rows, packed.rows.data());
  Device<uint32_t> lut(kTableSize, packed.table.data());
  Device<float> input(x.size(),x.data()), a(batch*rows), b(batch*rows);
  Device<uint4> eviction(kFlushBytes / sizeof(uint4));
  HIP_CHECK(hipMemset(eviction.ptr, 0x51, kFlushBytes));
  HIP_CHECK(hipMemset(a.ptr,0xff,batch*rows*4));
  HIP_CHECK(hipMemset(b.ptr,0x7f,batch*rows*4));
  const View view{words.ptr,index.ptr,lut.ptr,unsigned(packed.words.size()),rows,packed.escape_bits};
  auto launch = [&](bool compressed) {
    if (compressed) {
      HIP_CHECK(Project(view,input.ptr,b.ptr,batch,nullptr));
    } else {
      HIP_CHECK(crucible::nemochonk::kernels::DenseDecode(native.ptr,input.ptr,a.ptr,batch,rows,kCols,rows,nullptr));
    }
    HIP_CHECK(hipGetLastError());
  };
  launch(false);
  launch(true);
  Check(a,b,w,x.data(),packed,batch);

  bench::EventTimer timer;
  bench::Sampler sampler(1);
  std::vector<crucible_bench::PairSample> pairs;
  for (unsigned n = 0; n < 8; ++n) {
    crucible_bench::PairSample p{};
    for (unsigned arm = 0; arm < 4; ++arm) {
      const bool compressed = arm == 1 || arm == 2;
      Flush<<<kFlushBytes / sizeof(uint4) / kNemoThreads, kNemoThreads>>>(eviction.ptr);
      HIP_CHECK(hipGetLastError());
      // Telemetry may include the end of the flush. The event interval cannot.
      sampler.Start();
      timer.Begin();
      launch(compressed);
      p[arm] = timer.EndMs();
      sampler.Stop();
      if (!sampler.Count() || !(sampler.MeanMhz()>0) || !(sampler.MeanWatts()>0))
        throw std::runtime_error("missing GPU clock or package power");
      std::printf("pair=%u arm=%u variant=%s ms=%.6f samples=%zu sclk_mhz=%.1f ppt_w=%.2f temp_c=%.1f\n",
                  n, arm, compressed ? "huffman" : "native", p[arm], sampler.Count(), sampler.MeanMhz(),
                  sampler.MeanWatts(), sampler.MaxTemp());
    }
    std::fflush(stdout);
    pairs.push_back(p);
  }
  Check(a,b,w,x.data(),packed,batch);
  const auto stats = crucible_bench::PairStats(pairs);
  std::vector<double> reduction;
  for (auto p:pairs) reduction.push_back(100.*(1.-(p[1]+p[2])/(p[0]+p[3])));
  const double paired_percent=crucible_bench::PairMedian(reduction);
  std::printf("pairs=8 flush_rw_mib=64 native_ms=%.6f huffman_ms=%.6f paired_delta_ms=%.6f "
              "min_delta_ms=%.6f max_delta_ms=%.6f paired_latency_reduction_pct=%.3f "
              "native_GBs=%.3f huffman_effective_GBs=%.3f huffman_storage_GBs=%.3f\n",
              stats.baseline, stats.candidate, stats.delta, stats.minimum_delta, stats.maximum_delta,
              paired_percent, w.size() * 2e-6 / stats.baseline,
              w.size() * 2e-6 / stats.candidate, packed.Bytes() * 1e-6 / stats.candidate);
}
}  // namespace
}  // namespace crucible::nemochonk::kernels::huffman

int main(int argc, char** argv) try {
  namespace h = crucible::nemochonk::kernels::huffman;
  if (argc != 3 && argc != 4) throw std::invalid_argument("usage: huffman PATH OFFSET_BYTES [ROWS=262144]");
  const auto weights = h::ReadMatrix(argv[1], argv[2], argc == 4 ? argv[3] : "262144");
  const auto packed = h::Pack(weights);
  std::printf("rows=%zu cols=%u offset_bytes=%s native_bytes=%zu packed_bytes=%zu raw_rows=%zu "
              "bits_per_weight=%.6f saved_mib=%.3f\n",
              packed.rows.size(), h::kCols, argv[2], weights.size() * 2, packed.Bytes(), packed.RawRows(),
              8.0 * packed.Bytes() / weights.size(), (weights.size() * 2.0 - packed.Bytes()) / (1 << 20));
  std::fflush(stdout);
  for (unsigned batch : {1u,2u,3u,4u}) h::Benchmark(weights,packed,batch);
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
