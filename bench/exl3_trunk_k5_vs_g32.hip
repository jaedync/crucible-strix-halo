// SPDX-License-Identifier: Apache-2.0
// hipcc -std=c++20 -O3 --offload-arch=gfx1151 bench/exl3_trunk_k5_vs_g32.hip -o trunk_bench
#include "prefill_common.h"
#include "../engine/model/nemochonk/kernels/g64.h"
#include "../engine/model/nemochonk/trunk_device.h"

namespace {
using namespace crucible;
using prefill_bench::Buffer;
namespace g32 = nemochonk::kernels::g64;
namespace trunk = nemochonk::trunk;

__global__ void FlushMall(uint4* buf, unsigned seed) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint4 v = buf[i];
  buf[i] = make_uint4(v.x ^ seed, v.y, v.z, v.w);
}

struct Shape {
  const char* name;
  int in, out, bits, k, splits, count;
};
// Eight logical shapes. GDP uses four independent scale vectors. The
// checkpoint stores DSA Q/K/V separately, but the sidecar stacks them.
constexpr Shape shapes[] = {
  {"GDP input", 3072, 18432, 4, 5, 3, 32}, {"GDP wo", 1536, 3072, 6, 5, 3, 32},
  {"DSA qkv", 3072, 4608, 6, 5, 6, 8},     {"DSA wo", 4096, 3072, 6, 5, 8, 8},
  {"dense w1", 3072, nemochonk::kDenseWidth, 5, 5, 3, 4},   {"dense w2", nemochonk::kDenseWidth, 3072, 5, 5, 12, 4},
  {"shared w1", 3072, 4096, 5, 5, 6, 28},  {"shared w2", 4096, 3072, 5, 5, 8, 28},
};
// Also measure the historical isolated probes, without treating their
// approximate shapes or their multiplicities as the model's schedule.
constexpr Shape probes[] = {
  {"GDP q/v/gate", 3072, 9216, 4, 5, 3, 32}, {"GDP wk", 3072, 9216, 4, 4, 3, 32},
  shapes[1], {"DSA q/o", 3072, 4096, 6, 5, 6, 16}, shapes[4], shapes[5], shapes[6], shapes[7],
};

// Time the entire projection, including input and output transforms, but
// exclude the 64 MiB streaming touch from each event interval.
template<class F> double Measure(Buffer<uint4>& flush, F run) {
  for (int i = 0; i < 3; ++i) run();
  prefill_bench::CheckLaunch();
  bench::EventTimer timer;
  std::vector<double> times;
  for (int i = 1; i <= 15; ++i) {
    FlushMall<<<flush.n / 256, 256>>>(flush.p, i);
    HIP_OK(hipGetLastError());
    timer.Begin();
    run();
    times.push_back(1000. * timer.EndMs());
  }
  return bench::Median(times);
}

struct Times { double stock, front; };
Times Compare(Shape s, int rows, Buffer<uint4>& flush, bool probe) {
  const auto [name, in, out, bits, k, splits, count] = s;
  const bool gdp = out == 18432, dsa = out == 4608;
  const size_t n = size_t(in) * out;
  Buffer<float> x(prefill_bench::Random(rows * in, 0.5f, 123)), y(rows * out);
  Buffer<uint8_t> values(n * bits / 8);
  Buffer<uint16_t> scales(n / 32);
  HIP_OK(hipMemset(values.p, 0x55, values.n));
  HIP_OK(hipMemset(scales.p, 0x3c, scales.n * 2));
  auto stock = Measure(flush, [&] {
    auto project = [&](int col, int width) {
      const size_t offset = size_t(col) * in;
      g32::Matrix w{values.p + offset * bits / 8, scales.p + offset / 32, width, in, false, bits};
      HIP_OK(g32::Project<true>(w, x.p, y.p + rows * col, rows, false, !probe));
    };
    if (dsa) {
      project(0, 4096);
      project(4096, 256);
      project(4352, 256);
    } else project(0, out);
  });
  const size_t trellis = (n * k - (gdp ? size_t(in) * 9216 : 0)) / 8;
  Buffer<uint32_t> tiles(trellis / 4);
  HIP_OK(hipMemset(tiles.p, 0x55, trellis));
  Buffer<__half> su(prefill_bench::Half(prefill_bench::Random(in * (gdp ? 4 : 1), 0.5f, 1)));
  Buffer<__half> sv(prefill_bench::Half(prefill_bench::Random(out, 0.5f, 2)));
  Buffer<__half> xh(size_t(rows) * size_t(in) * (gdp ? 4 : 1));
  Buffer<float> partial(size_t(rows) * size_t(splits) * size_t(out));
  Buffer<unsigned> done(out / 128);
  auto job = [&](int i, int width, int code, int col, int bit_offset) {
    return LinJob{tiles.p + size_t(in) * bit_offset / 32, su.p + i * in, sv.p + col, x.p, xh.p,
                  partial.p, nullptr, nullptr, done.p, 0, in, width, code, splits, rows, in, width, kEpiStore};
  };
  const auto main = job(0, gdp ? 3072 : out, k, 0, 0);
  double front;
  if (gdp) {
    const auto key = job(1, 9216, 4, 3072, 3072*5);
    const auto v = job(2, 4608, 5, 3072 + 9216, 3072*5 + 9216*4);
    const auto gate = job(3, 1536, 5, 16896, 3072*5 + 9216*4 + 4608*5);
    const trunk::GdpInput input{&main, &key, &v, &gate};
    front = Measure(flush, [&] { input.ProjectInto(x.p, y.p, rows, true); });
    // Keep a same-build control so the dispatch change is separate from
    // changes to the weight loop. Only the fused time enters the sum.
    const double separate = Measure(flush, [&] {
      int col = 0;
      for (auto* j : {&main, &key, &v, &gate}) {
        trunk::Project(*j, x.p, y.p + col, rows, out, nullptr, nullptr, true);
        col += j->O;
      }
    });
    std::printf("K5455 dispatch: four launches %.1f us, one launch %.1f us (%+.2f%%)\n",
                separate, front, 100 * (front / separate - 1));
  } else if (dsa) {
    front = Measure(flush, [&] {
      trunk::Project(main, x.p, y.p, rows, 4096, y.p + rows*4096, y.p + rows*4352, true);
    });
  } else front = Measure(flush, [&] { trunk::Project(main, x.p, y.p, rows, 0, nullptr, nullptr, true); });
  const auto stock_bytes = values.n + scales.n * 2, front_bytes = trellis + (su.n + sv.n) * 2;
  std::printf("%-14s %5dx%-5d Q%d K%-3s S%2d x%2d %8.1f %7.1f %8.1f %7.1f %+6.1f%%\n",
              name, in, out, bits, gdp ? "5455" : k == 4 ? "4" : "5", splits, count,
              stock, stock_bytes / (1000 * stock), front, front_bytes / (1000 * front), 100*(front/stock-1));
  return {stock, front};
}
}  // namespace

int main(int argc, char** argv) {
  const bool probe = argc == 2 && std::string_view(argv[1]) == "--probes";
  if (argc != 1 && !probe) return 2;
  Buffer<uint4> flush((64ULL << 20) / sizeof(uint4));
  for (int rows : {1, 4, 8, 12, 16, 24, 32}) {
    std::printf("R=%d %s, cold 64 MiB, median of 15; G32 us GB/s, FrontTile us GB/s, delta\n",
                rows, probe ? "isolated probes" : "full-k54");
    Times sum{};
    for (auto shape : (probe ? probes : shapes)) {
      const auto result = Compare(shape, rows, flush, probe);
      sum.stock += shape.count * result.stock;
      sum.front += shape.count * result.front;
    }
    std::printf("R=%d weighted sum: stock %.3f ms, EXL3 %.3f ms (%+.2f%%)\n", rows,
                sum.stock / 1000, sum.front / 1000, 100 * (sum.front / sum.stock - 1));
  }
}
