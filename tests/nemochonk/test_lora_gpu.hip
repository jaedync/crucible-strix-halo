// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 check of the NemoChonk LoRA kernels. It needs no checkpoint: the weights are synthetic and have the
// full width of every module. All comparisons are bit for bit unless a check names a tolerance.
//
//  - each module shape against the host reference, for 1 to 32 rows, with guard values behind every output
//  - prompt-sized passes, BF16 input rows, the activated W2 input, the runtime scale and adapters without effect
//  - the fused decode steps that the engine splits for an adapter, against the stock steps, for 1 to 16 rows
//  - base + adapter, then ablation, then the residual write, with stock and ablated rows in one batch
//  - placement on the device, a failed allocation and cleanup while an exception is active
#include "../../engine/model/nemochonk/gpu_forward.h"
#include "../../engine/model/nemochonk/kernels/lora.h"
#include "../../engine/model/nemochonk/kernels/native_huffman_brief.h"
#include "kernel_fixture.h"
#include "kernel_gdp_ref.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace crucible::nemochonk;
namespace k = crucible::nemochonk::kernels;
namespace lora = crucible::nemochonk::kernels::lora;
namespace ref = gdp_reference;

namespace {

constexpr int kBatch = 32;         // longest batched verify pass
constexpr size_t kGuard = 4096;    // values behind each output
constexpr uint8_t kPoison = 0xa5;
size_t checked = 0;

[[noreturn]] void Fail(const std::string& what) {
  std::fprintf(stderr, "FAIL %s\n", what.c_str());
  std::exit(1);
}
void Expect(bool ok, const std::string& what) {
  if (!ok) Fail(what);
}

// Device memory with guard values behind the live part.
template <class T>
struct Guarded {
  fixture::Buffer<T> memory;
  explicit Guarded(size_t n) : memory(n + kGuard) { Clear(); }
  explicit Guarded(const std::vector<T>& values) : Guarded(values.size()) { Put(values, values.size()); }
  T* p() const { return memory.ptr; }
  void Clear() const { NK_CHECK(hipMemset(memory.ptr, kPoison, memory.n * sizeof(T))); }
  void Put(const std::vector<T>& values, size_t count) const {
    Expect(count <= values.size() && count + kGuard <= memory.n, "test buffer size");
    NK_CHECK(hipMemcpy(memory.ptr, values.data(), count * sizeof(T), hipMemcpyHostToDevice));
  }
  // The first `count` values, after a check that nothing was written behind them.
  std::vector<T> Get(size_t count, const std::string& label) const {
    auto all = memory.Get();
    const auto* bytes = reinterpret_cast<const uint8_t*>(all.data());
    for (size_t i = count * sizeof(T); i < all.size() * sizeof(T); ++i)
      if (bytes[i] != kPoison) Fail(label + ": write behind the output at byte " + std::to_string(i));
    all.resize(count);
    return all;
  }
};

template <class T>
void Same(const std::vector<T>& got, const std::vector<T>& want, size_t count, const std::string& label) {
  Expect(got.size() >= count && want.size() >= count, label + ": test size");
  checked += count;
  if (std::memcmp(got.data(), want.data(), count * sizeof(T)) == 0) return;
  for (size_t i = 0; i < count; ++i)
    if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0)
      Fail(label + ": value " + std::to_string(i) + " is " + std::to_string(got[i]) + ", expected " + std::to_string(want[i]));
}

std::mt19937 rng(20260101);

std::vector<float> Rows(int rows, int width, float scale = 0x1p-10f) {
  std::vector<float> x(size_t(rows) * size_t(width));
  for (float& v : x) v = RoundBf(float(int(rng() % 4097) - 2048) * scale);
  return x;
}
std::vector<uint16_t> Bits(const std::vector<float>& x) {
  std::vector<uint16_t> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = uint16_t(std::bit_cast<uint32_t>(RoundBf(x[i])) >> 16);
  return out;
}

NemoLoraModule MakeModule(int layer, LoraTarget target, LoraShape shape, int rank, float eff) {
  NemoLoraModule m;
  m.block = BlockOfLayer(size_t(layer));
  m.layer = layer;
  m.target = target;
  m.shape = shape;
  m.rank = rank;
  m.eff = eff;
  m.active = true;
  m.a = Bits(Rows(rank, shape.in, 0x1p-16f));
  m.b = Bits(Rows(rank, shape.out, 0x1p-16f));
  return m;
}

// One module in host and device memory.
struct Module {
  NemoLoraModule host;
  fixture::Buffer<uint16_t> a, b;
  Module(LoraShape shape, int rank, float eff)
      : host(MakeModule(0, LoraTarget::kO, shape, rank, eff)), a(host.a), b(host.b) {}
  LoraView Host() const { return {host.a.data(), host.b.data(), host.shape.in, host.shape.out, host.rank, host.eff}; }
  LoraView Device() const { return {a.ptr, b.ptr, host.shape.in, host.shape.out, host.rank, host.eff}; }
  size_t MidSize(int rows) const {
    return size_t((rows + kLoraMidRows - 1) / kLoraMidRows * kLoraMidRows) * size_t(host.rank);
  }
};

void Adapt(const Module& m, const float* x, int rows, float* y, bool round = true) {
  std::vector<float> mid(m.MidSize(rows));
  LoraProjectACpu(x, rows, m.Host(), mid.data());
  LoraAddBCpu(mid.data(), rows, m.Host(), y, round);
}

struct NamedShape {
  const char* name;
  LoraShape shape;
};
constexpr NamedShape kShapes[] = {
    {"q_proj", LoraShapeOf('*', LoraTarget::kQ)},         {"k_proj, v_proj", LoraShapeOf('*', LoraTarget::kK)},
    {"DSA o_proj", LoraShapeOf('*', LoraTarget::kO)},     {"GDP o_proj", LoraShapeOf('M', LoraTarget::kO)},
    {"shared_w1", LoraShapeOf('E', LoraTarget::kW1)},     {"shared_w2", LoraShapeOf('E', LoraTarget::kW2)},
    {"down_proj", LoraShapeOf('E', LoraTarget::kDown)},   {"up_proj", LoraShapeOf('E', LoraTarget::kUp)},
    {"dense w1", LoraShapeOf('-', LoraTarget::kW1)},      {"dense w2", LoraShapeOf('-', LoraTarget::kW2)},
};

// Every batch size gives the bits of the host reference, so decode, batched verify and prefill agree.
void CheckModules() {
  for (const auto& [name, shape] : kShapes) {
    const auto x = Rows(kBatch, shape.in), base = Rows(kBatch, shape.out);
    const size_t in = size_t(shape.in), out = size_t(shape.out);
    Guarded<float> dx(x);
    Guarded<uint16_t> dbits(Bits(x));
    Guarded<float> y(kBatch * out);
    for (const int rank : {1, 3, 8, 32, 64}) {
      if (rank == 64 && shape.in != kInner) continue;  // shared_w2 and DSA o_proj
      const Module m(shape, rank, 2.8284271f);
      const std::string label = std::string(name) + " rank " + std::to_string(rank);
      std::vector<float> mid(m.MidSize(kBatch));
      LoraProjectACpu(x.data(), kBatch, m.Host(), mid.data());
      auto rounded = base, raw = base;
      LoraAddBCpu(mid.data(), kBatch, m.Host(), rounded.data(), true);
      LoraAddBCpu(mid.data(), kBatch, m.Host(), raw.data(), false);
      Expect(rounded != base && raw != base, label + ": the adapter has no effect");
      Guarded<float> dmid(m.MidSize(kBatch));
      for (int rows = 1; rows <= kBatch; ++rows) {
        const std::string at = label + ", " + std::to_string(rows) + " rows";
        dmid.Clear();
        y.Clear();
        y.Put(base, size_t(rows) * out);
        NK_CHECK(lora::ProjectA(dx.p(), rows, m.Device(), dmid.p()));
        NK_CHECK(lora::AddB(dmid.p(), rows, m.Device(), y.p()));
        Same(y.Get(size_t(rows) * out, at), rounded, size_t(rows) * out, at);
        // The rank buffer holds these rows and nothing else.
        const auto got = dmid.Get(m.MidSize(rows), at + ", rank buffer");
        for (int r = 0; r < int(m.MidSize(rows) / size_t(rank)); ++r)
          for (int j = 0; j < rank; ++j) {
            const size_t i = LoraMidIndex(r, j, rank);
            const uint32_t want = r < rows ? std::bit_cast<uint32_t>(mid[i]) : 0xa5a5a5a5u;
            Expect(std::bit_cast<uint32_t>(got[i]) == want, at + ": rank value " + std::to_string(r) + ", " + std::to_string(j));
          }
      }
      for (const int rows : {1, 7, kBatch}) {
        const std::string at = label + ", " + std::to_string(rows) + " rows";
        // The routed down projection keeps FP32.
        y.Clear();
        y.Put(base, size_t(rows) * out);
        NK_CHECK(lora::ProjectA(dx.p(), rows, m.Device(), dmid.p()));
        NK_CHECK(lora::AddB<false>(dmid.p(), rows, m.Device(), y.p()));
        Same(y.Get(size_t(rows) * out, at), raw, size_t(rows) * out, at + ", no rounding");
        // Prefill keeps some inputs as BF16 rows.
        y.Clear();
        y.Put(base, size_t(rows) * out);
        NK_CHECK(lora::ProjectA(dbits.p(), rows, m.Device(), dmid.p()));
        NK_CHECK(lora::AddB(dmid.p(), rows, m.Device(), y.p()));
        Same(y.Get(size_t(rows) * out, at), rounded, size_t(rows) * out, at + ", BF16 input");
      }
    }
    Expect(in % 128 == 0, "input width");
  }
}

// A prompt pass repeats 32 rows, so the expected rows are known without a long host run.
void CheckPrompt() {
  constexpr int rows = 4099;
  for (const auto& [shape, rank] : {std::pair{LoraShapeOf('M', LoraTarget::kO), 8}, std::pair{LoraShapeOf('E', LoraTarget::kUp), 64}}) {
    const Module m(shape, rank, 0.5f);
    const auto x = Rows(kBatch, shape.in), base = Rows(kBatch, shape.out);
    auto want = base;
    Adapt(m, x.data(), kBatch, want.data());
    const auto repeat = [&](const std::vector<float>& src, int width) {
      std::vector<float> out(size_t(rows) * size_t(width));
      for (int r = 0; r < rows; ++r)
        std::copy_n(src.begin() + (r % kBatch) * width, width, out.begin() + ptrdiff_t(r) * width);
      return out;
    };
    Guarded<float> dx(repeat(x, shape.in)), y(repeat(base, shape.out)), mid(m.MidSize(rows));
    NK_CHECK(lora::ProjectA(dx.p(), rows, m.Device(), mid.p()));
    NK_CHECK(lora::AddB(mid.p(), rows, m.Device(), y.p()));
    const size_t count = size_t(rows) * size_t(shape.out);
    Same(y.Get(count, "prompt"), repeat(want, shape.out), count, "prompt rank " + std::to_string(rank));
    (void)mid.Get(m.MidSize(rows), "prompt rank buffer");
  }
}

// W2 reads the activated W1 result. Both inline activation and the dense_activation LUT must match bit for bit.
void CheckActivation() {
  fixture::Buffer<uint16_t> act_table(k::linear::kActivationCount), dense_table(k::linear::kActivationCount);
  NK_CHECK(k::linear::InitActivationTable(act_table.ptr, dense_table.ptr));
  for (const int width : {kInner, kDenseWidth}) {
    const Module m({width, kWidth}, 8, 1.f);
    constexpr int rows = 13;
    const size_t count = size_t(rows) * size_t(width);
    const Guarded<float> w1(Rows(rows, width, 0x1p-5f)), activated(count), direct(m.MidSize(rows)),
        lut_mid(m.MidSize(rows)), split(m.MidSize(rows));
    k::linear::InputKernel<true><<<unsigned(count / 256), 256>>>(w1.p(), activated.p(), unsigned(count), false);
    NK_CHECK(hipGetLastError());
    NK_CHECK(lora::ProjectA<true>(w1.p(), rows, m.Device(), direct.p()));
    NK_CHECK(lora::ProjectA<true>(w1.p(), rows, m.Device(), lut_mid.p(), nullptr, dense_table.ptr));
    NK_CHECK(lora::ProjectA(activated.p(), rows, m.Device(), split.p()));
    Same(direct.Get(m.MidSize(rows), "activation"), split.Get(m.MidSize(rows), "activation"), m.MidSize(rows), "activation");
    Same(lut_mid.Get(m.MidSize(rows), "activation LUT"), direct.Get(m.MidSize(rows), "activation"), m.MidSize(rows),
         "activation LUT");
    const auto values = activated.Get(count, "activation");
    std::vector<float> mid(m.MidSize(rows), std::bit_cast<float>(0xa5a5a5a5u));
    LoraProjectACpu(values.data(), rows, m.Host(), mid.data());
    Same(direct.Get(m.MidSize(rows), "activation"), mid, mid.size(), "activation against the host");
  }
  // Rank-256 (maximum supported rank) across decode and prefill regimes.
  {
    const LoraShape shape = LoraShapeOf('M', LoraTarget::kO);
    const Module m(shape, 256, 0.5f);
    const auto x = Rows(33, shape.in), base = Rows(33, shape.out);
    auto want = base;
    Adapt(m, x.data(), 33, want.data());
    Guarded<float> dx(x), dmid(m.MidSize(33)), y(33 * size_t(shape.out));
    for (const int rows : {1, 5, 33}) {
      dmid.Clear();
      y.Clear();
      y.Put(base, size_t(rows) * size_t(shape.out));
      NK_CHECK(lora::ProjectA(dx.p(), rows, m.Device(), dmid.p()));
      NK_CHECK(lora::AddB(dmid.p(), rows, m.Device(), y.p()));
      Same(y.Get(size_t(rows) * size_t(shape.out), "rank 256"), want, size_t(rows) * size_t(shape.out),
           "rank 256 rows " + std::to_string(rows));
    }
  }
}

// Shared-input paired ProjectA (DSA q_proj + v_proj) must match standalone ProjectA bit for bit.
void CheckSharedPair() {
  const Module mq(LoraShapeOf('*', LoraTarget::kQ), 8, 2.8284271f);
  const Module mv(LoraShapeOf('*', LoraTarget::kV), 8, 2.8284271f);
  const auto x = Rows(65, kWidth);
  const Guarded<float> dx(x);
  for (const int rows : {1, 2, 7, 32, 65}) {
    const size_t mq_sz = mq.MidSize(rows), mv_sz = mv.MidSize(rows);
    Guarded<float> ref_q(mq_sz), ref_v(mv_sz), pair_q(mq_sz), pair_v(mv_sz);
    NK_CHECK(lora::ProjectA(dx.p(), rows, mq.Device(), ref_q.p()));
    NK_CHECK(lora::ProjectA(dx.p(), rows, mv.Device(), ref_v.p()));
    NK_CHECK(lora::ProjectASharedPair(dx.p(), rows, mq.Device(), pair_q.p(), mv.Device(), pair_v.p()));
    const std::string tag = "shared pair " + std::to_string(rows) + " rows";
    Same(pair_q.Get(mq_sz, tag + " q"), ref_q.Get(mq_sz, tag + " ref q"), mq_sz, tag + " q");
    Same(pair_v.Get(mv_sz, tag + " v"), ref_v.Get(mv_sz, tag + " ref v"), mv_sz, tag + " v");
  }
  // Inactive max-rank module must not inflate arena_->max_rank and allow paired mid overflow.
  NemoLoraHost host;
  host.modules.push_back(MakeModule(57, LoraTarget::kQ, LoraShapeOf('*', LoraTarget::kQ), 8, 1.f));
  host.modules.push_back(MakeModule(57, LoraTarget::kV, LoraShapeOf('*', LoraTarget::kV), 8, 1.f));
  NemoLoraModule inactive = MakeModule(58, LoraTarget::kW2, LoraShapeOf('E', LoraTarget::kW2), 64, 1.f);
  inactive.active = false;
  host.modules.push_back(std::move(inactive));
  const auto arena = PlaceNemoLora<Buffer>(host, 64);
  Expect(arena && arena->max_rank == 8, "inactive module inflated arena max_rank");
}

// The delta is linear in the runtime scale, and an adapter without effect changes no bit.
void CheckScale() {
  constexpr int rows = 9;
  const LoraShape shape = LoraShapeOf('E', LoraTarget::kUp);
  const size_t count = size_t(rows) * size_t(shape.out);
  const Module m(shape, 8, 2.8284271f);
  const Guarded<float> x(Rows(rows, shape.in)), mid(m.MidSize(rows));
  const auto delta = [&](float scale) {
    LoraView v = m.Device();
    v.eff = float(double(scale) * 8.0 / std::sqrt(8.0));
    const Guarded<float> y(std::vector<float>(count, 0.f));
    NK_CHECK(lora::ProjectA(x.p(), rows, v, mid.p()));
    NK_CHECK(lora::AddB<false>(mid.p(), rows, v, y.p()));
    return y.Get(count, "scale");
  };
  const auto one = delta(1.f), part = delta(0.85f), twice = delta(2.f);
  float peak = 0;
  for (const float v : one) peak = std::max(peak, std::fabs(v));
  Expect(peak > 0, "scale: the adapter has no effect");
  for (size_t i = 0; i < count; ++i) {
    Expect(std::fabs(part[i] - 0.85f * one[i]) <= 1e-6f * peak, "scale 0.85 is not linear");
    Expect(twice[i] == 2.f * one[i], "scale 2 is not exact");
  }
  checked += count;

  const fixture::Buffer<uint16_t> zero(std::vector<uint16_t>(m.host.b.size(), 0));
  LoraView v = m.Device();
  v.b = zero.ptr;
  const auto base = Rows(rows, shape.out);
  const Guarded<float> y(base);
  NK_CHECK(lora::ProjectA(x.p(), rows, v, mid.p()));
  NK_CHECK(lora::AddB(mid.p(), rows, v, y.p()));
  Same(y.Get(count, "zero B"), base, count, "zero B");

  NK_CHECK(lora::ProjectA(x.p(), 0, v, mid.p()) == hipErrorInvalidValue ? hipSuccess : hipErrorUnknown);
  NK_CHECK(lora::AddB(mid.p(), 0, v, y.p()) == hipErrorInvalidValue ? hipSuccess : hipErrorUnknown);
}

// Native prefill keeps the GDP heads and the routed mixture as BF16 panels. The engine unpacks them for an adapter.
template <unsigned Width>
void CheckUnpack() {
  for (const int rows : {1, 8, 127, 128, 129, 300}) {
    const auto x = Rows(rows, int(Width));
    const size_t count = x.size();
    const Guarded<float> dx(x);
    const Guarded<uint16_t> panel(size_t(k::g64::PanelRows(rows)) * Width), out(count);
    NK_CHECK(k::g64::PackInput<Width>(dx.p(), panel.p(), rows));
    NK_CHECK(k::native_huffman_brief::UnpackPanelToRowMajorBf16<Width>(panel.p(), out.p(), rows));
    Same(out.Get(count, "unpack"), Bits(x), count, "unpack width " + std::to_string(Width));
  }
}

// Synthetic low-bit weights, with no structure that a wrong index could hide behind.
struct Weights {
  fixture::Buffer<uint8_t> codes;
  fixture::Buffer<uint16_t> scales;
  k::g64::Matrix view;
  Weights(int n, int width, int bits)
      : codes(Codes(size_t(n) * size_t(width) * size_t(bits) / 8)),
        scales(Bits(Rows(1, n * (width / (bits == 8 ? 64 : 32)), 0x1p-22f))),
        view{codes.ptr, scales.ptr, n, width, false, bits} {}
  static std::vector<uint8_t> Codes(size_t n) {
    std::vector<uint8_t> out(n);
    for (auto& v : out) v = uint8_t(rng());
    return out;
  }
};

// The state that the wide writer and both readers use.
struct Wide {
  static constexpr int kRows = gpu::kFusedRows;
  static constexpr size_t kAll = size_t(kRows) * size_t(kWidth);
  ref::WideFixture host{kRows};
  Guarded<float> streams{3 * kAll}, first{kAll}, second{kAll}, update{kAll}, extra{kAll};
  Guarded<uint16_t> packed{kAll};
  fixture::Buffer<unsigned> done{1};
  fixture::Buffer<float> read, read2, write, retention;
  fixture::Buffer<uint16_t> norm, norm2;
  k::WideFactors factors{};

  explicit Wide(const ref::WideFixture& x)
      : host(x), read(x.read), read2(x.read2), write(x.write), retention(x.retention), norm(x.norm), norm2(x.norm2) {
    const fixture::Buffer<k::WideFactors> out(1);
    k::PrepareWide<<<1, 32>>>(read.ptr, read2.ptr, write.ptr, retention.ptr, out.ptr);
    NK_CHECK(hipGetLastError());
    factors = out.Get()[0];
  }
  void Reset(int rows) const {
    for (const auto* b : {&streams, &first, &second, &update, &extra}) b->Clear();
    packed.Clear();
    streams.Put(host.streams, size_t(rows) * 3 * size_t(kWidth));
  }
  gpu::WideFinish Finish(int rows, k::WideAblate ablate = {}) const {
    return {streams.p(), {read.ptr, norm.ptr, first.p()}, {read2.ptr, norm2.ptr, second.p()}, factors, done.ptr,
            rows > 6 ? packed.p() : nullptr, ablate};
  }
  struct State {
    std::vector<float> streams, first, second;
    std::vector<uint16_t> packed;
  };
  State Get(int rows, const std::string& label) const {
    const size_t n = size_t(rows) * size_t(kWidth);
    return {streams.Get(3 * n, label), first.Get(n, label), second.Get(n, label), packed.Get(rows > 6 ? n : 0, label)};
  }
};
void Same(const Wide::State& got, const Wide::State& want, const std::string& label) {
  Same(got.streams, want.streams, want.streams.size(), label + ", streams");
  Same(got.first, want.first, want.first.size(), label + ", first reader");
  Same(got.second, want.second, want.second.size(), label + ", second reader");
  Same(got.packed, want.packed, want.packed.size(), label + ", packed reader");
}

// Two orthogonal directions.
std::vector<float> Basis() {
  std::vector<float> out(size_t(2 * kWidth));
  const float unit = 1.f / std::sqrt(float(kWidth));
  for (int i = 0; i < kWidth; ++i) {
    out[size_t(i)] = i % 2 ? unit : -unit;
    out[size_t(kWidth + i)] = i / 2 % 2 ? unit : -unit;
  }
  return out;
}

// The last step of a fused MoE layer. Stock code runs shared W2, routed up and the wide write in one call. With an
// adapter the engine runs the projections, adds the adapter and then writes.
void CheckMoeDecode(const Wide& wide) {
  constexpr int kRows = gpu::kFusedRows;
  const Weights w2(kWidth, kInner, 5), up(kWidth, kLatent, 8);
  const Module lora_w2(LoraShapeOf('E', LoraTarget::kW2), 64, 1.f), lora_up(LoraShapeOf('E', LoraTarget::kUp), 8, 2.8284271f);
  const auto mixture = Rows(kRows, kLatent);
  const size_t shared_count = size_t(kRows) * size_t(kInner);
  const Guarded<float> w1(Rows(kRows, kInner, 0x1p-9f)), prepared(shared_count), activated(shared_count), dmix(mixture);
  const Guarded<uint16_t> packed(shared_count);
  const Guarded<float> mid(lora_w2.MidSize(kRows));
  k::linear::InputKernel<true><<<unsigned(shared_count / 256), 256>>>(w1.p(), prepared.p(), unsigned(shared_count), true);
  NK_CHECK(hipGetLastError());
  k::linear::InputKernel<true><<<unsigned(shared_count / 256), 256>>>(w1.p(), activated.p(), unsigned(shared_count), false);
  NK_CHECK(hipGetLastError());
  k::g64::PackPrepared<true><<<unsigned(shared_count / 256), 256>>>(w1.p(), packed.p());
  NK_CHECK(hipGetLastError());
  const auto w2_input = activated.Get(shared_count, "activated W1");
  const auto basis = Basis();
  const fixture::Buffer<float> dbasis(basis);
  const float strength[2] = {1.15f, 0.9f};
  constexpr uint64_t kStock = 0x5a5a;  // these rows skip the ablation, not the adapter

  for (int rows = 1; rows <= kRows; ++rows) {
    const auto* x = rows > 6 ? reinterpret_cast<const float*>(packed.p()) : prepared.p();
    const gpu::Projection to_update{w2.view, wide.update.p()}, to_extra{up.view, wide.extra.p()};
    const size_t n = size_t(rows) * size_t(kWidth);
    for (const bool ablate : {false, true}) {
      const std::string label = std::string("MoE decode, ") + std::to_string(rows) + " rows" + (ablate ? ", ablation" : "");
      const k::WideAblate edit = ablate ? k::WideAblate{dbasis.ptr, {strength[0], strength[1], 0.f, 0.f}, 2, kStock}
                                        : k::WideAblate{};
      wide.Reset(rows);
      gpu::ProjectWide<true>(x, to_update, dmix.p(), to_extra, rows, wide.Finish(rows, edit));
      const auto stock = wide.Get(rows, label);

      // The split alone gives the stock bits.
      wide.Reset(rows);
      gpu::ProjectPair<5>(x, to_update, dmix.p(), to_extra, rows);
      auto update = wide.update.Get(n, label), extra = wide.extra.Get(n, label);
      gpu::FinishWide<true>(wide.update.p(), wide.extra.p(), rows, wide.Finish(rows, edit));
      NK_CHECK(hipGetLastError());
      Same(wide.Get(rows, label), stock, label + ", split");

      // The order of the engine: read the W2 input, project, add both adapters, write.
      wide.Reset(rows);
      NK_CHECK(lora::ProjectA<true>(w1.p(), rows, lora_w2.Device(), mid.p()));
      gpu::ProjectPair<5>(x, to_update, dmix.p(), to_extra, rows);
      NK_CHECK(lora::AddB(mid.p(), rows, lora_w2.Device(), wide.update.p()));
      NK_CHECK(lora::ProjectA(dmix.p(), rows, lora_up.Device(), mid.p()));
      NK_CHECK(lora::AddB(mid.p(), rows, lora_up.Device(), wide.extra.p()));
      gpu::FinishWide<true>(wide.update.p(), wide.extra.p(), rows, wide.Finish(rows, edit));
      NK_CHECK(hipGetLastError());
      const auto adapted = wide.Get(rows, label);
      Expect(adapted.streams != stock.streams, label + ": the adapter has no effect");

      // Host reference: base + adapter, then ablation, then the stock residual write.
      Adapt(lora_w2, w2_input.data(), rows, update.data());
      Adapt(lora_up, mixture.data(), rows, extra.data());
      for (size_t i = 0; i < n; ++i) update[i] += extra[i];
      if (ablate) AblateNemoBatchCpu(update.data(), rows, basis.data(), strength, 2, kStock);
      wide.Reset(rows);
      wide.update.Put(update, n);
      gpu::FinishWide<false>(wide.update.p(), nullptr, rows, wide.Finish(rows));
      NK_CHECK(hipGetLastError());
      Same(adapted, wide.Get(rows, label), label + ", adapter");
    }
  }
}

// A dense layer. Stock code keeps only the activated W1 result. With an adapter the engine keeps W1 in FP32.
void CheckDenseDecode(const Wide& wide) {
  constexpr int kRows = gpu::kFusedRows;
  const Weights w1(kDenseWidth, kWidth, 5), w2(kWidth, kDenseWidth, 5);
  const size_t in = size_t(kRows) * size_t(kWidth), inner = size_t(kRows) * size_t(kDenseWidth);
  const Guarded<float> x(Rows(kRows, kWidth)), prepared(in), mid(inner), activated(inner);
  k::linear::InputKernel<false><<<unsigned(in / 256), 256>>>(x.p(), prepared.p(), unsigned(in), true);
  NK_CHECK(hipGetLastError());
  for (int rows = 1; rows <= kRows; ++rows) {
    const std::string label = "dense decode, " + std::to_string(rows) + " rows";
    wide.Reset(rows);
    gpu::DenseInput(w1.view, prepared.p(), mid.p(), rows);
    gpu::ProjectWide<false>(mid.p(), {w2.view, wide.update.p()}, nullptr, {}, rows, wide.Finish(rows));
    const auto stock = wide.Get(rows, label);

    wide.Reset(rows);
    const int count = rows * kDenseWidth;
    NK_CHECK(k::g64::Project<true>(w1.view, prepared.p(), mid.p(), rows, false, true));
    k::linear::InputKernel<true><<<count / 256, 256>>>(mid.p(), activated.p(), count, true);
    NK_CHECK(hipGetLastError());
    NK_CHECK(k::g64::Project<true>(w2.view, activated.p(), wide.update.p(), rows, false, true));
    gpu::FinishWide<false>(wide.update.p(), nullptr, rows, wide.Finish(rows));
    NK_CHECK(hipGetLastError());
    Same(wide.Get(rows, label), stock, label + ", split");
  }
}

// The MX preparation of a dense or MoE input replaces the raw rows. An adapter on W1 needs them, so the engine sends
// them to a separate buffer. That must not change the prepared rows.
void CheckRawInput(const Wide& wide) {
  const Guarded<float> raw(Wide::kAll);
  for (int rows = 1; rows <= Wide::kRows; ++rows)
    for (const bool extra : {false, true}) {
      const std::string label = "raw W1 input, " + std::to_string(rows) + " rows";
      const size_t n = size_t(rows) * size_t(kWidth);
      const auto reset = [&] {
        wide.Reset(rows);
        wide.update.Put(wide.host.update, n);
        wide.extra.Put(wide.host.extra, n);
      };
      const k::WideWrite write{wide.update.p(), extra ? wide.extra.p() : nullptr, wide.write.ptr, wide.retention.ptr};
      float* y = wide.first.p();
      reset();
      gpu::WideDecode(wide.streams.p(), {wide.read.ptr, wide.norm.ptr, y}, {}, write, wide.factors, y, nullptr, rows);
      const auto prepared = wide.first.Get(n, label), streams = wide.streams.Get(3 * n, label);
      reset();
      raw.Clear();
      gpu::WideDecode(wide.streams.p(), {wide.read.ptr, wide.norm.ptr, raw.p()}, {}, write, wide.factors, y, nullptr, rows);
      Same(wide.first.Get(n, label), prepared, n, label + ", prepared rows");
      Same(wide.streams.Get(3 * n, label), streams, 3 * n, label + ", streams");
      const auto got = raw.Get(n, label);
      reset();
      auto finish = wide.Finish(rows);
      finish.packed = nullptr;
      if (extra) gpu::FinishWide<true>(wide.update.p(), wide.extra.p(), rows, finish);
      else gpu::FinishWide<false>(wide.update.p(), nullptr, rows, finish);
      NK_CHECK(hipGetLastError());
      Same(got, wide.first.Get(n, label), n, label + ", raw rows");
      Expect(got != prepared, label + ": the raw rows equal the prepared rows");
    }
}

// Buffer::TryAllocate with a size that no device has.
struct FullDevice : Buffer {
  bool TryAllocate(size_t) noexcept { return Buffer::TryAllocate(size_t{1} << 46); }
};

void CheckPlacement() {
  static_assert(std::is_nothrow_destructible_v<NemoLoraArena<Buffer>>);
  constexpr int rows = 64;
  NemoLoraHost host;
  host.modules.push_back(MakeModule(57, LoraTarget::kV, LoraShapeOf('*', LoraTarget::kV), 8, 1.f));
  host.modules.push_back(MakeModule(58, LoraTarget::kW1, LoraShapeOf('E', LoraTarget::kW1), 3, 2.f));
  host.modules.push_back(MakeModule(59, LoraTarget::kO, LoraShapeOf('M', LoraTarget::kO), 32, 3.f));
  const auto arena = PlaceNemoLora<Buffer>(host, rows);
  Expect(arena && arena->mid && arena->raw_x && arena->rows == rows, "placement");
  // Use the scratch to its last byte. That must not reach the weights.
  NK_CHECK(hipMemset(arena->mid, kPoison, size_t(rows) * 32 * sizeof(float)));
  NK_CHECK(hipMemset(arena->raw_x, kPoison, size_t(kLoraDecodeRows) * size_t(kWidth) * sizeof(float)));
  for (const NemoLoraModule& m : host.modules) {
    const LoraView& v = arena->layers[size_t(m.layer)][m.target];
    Expect(v && v.in == m.shape.in && v.out == m.shape.out && v.rank == m.rank && v.eff == m.eff, "placed view");
    std::vector<uint16_t> a(m.a.size()), b(m.b.size());
    Buffer::Fetch(a.data(), v.a, a.size() * sizeof(uint16_t));
    Buffer::Fetch(b.data(), v.b, b.size() * sizeof(uint16_t));
    Same(a, m.a, a.size(), "placed A");
    Same(b, m.b, b.size(), "placed B");
  }

  // Without an active module there is no arena, so the engine launches no adapter kernel.
  NemoLoraHost idle = host;
  for (auto& m : idle.modules) m.active = false;
  Expect(!PlaceNemoLora<Buffer>(idle, rows), "an inactive adapter has an arena");

  bool refused = false;
  try {
    (void)PlaceNemoLora<FullDevice>(host, rows);
  } catch (const NemoLoraError&) {
    refused = true;
  }
  Expect(refused, "a failed allocation was accepted");

  // Cleanup while an exception is active must not end the process, and the device must stay usable.
  bool caught = false;
  try {
    const auto doomed = PlaceNemoLora<Buffer>(host, rows);
    throw std::runtime_error("test");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  Expect(caught, "cleanup during an exception");
  const NemoLoraModule& m = host.modules[2];
  const LoraView& v = arena->layers[size_t(m.layer)][m.target];
  const LoraView twin{m.a.data(), m.b.data(), v.in, v.out, v.rank, v.eff};
  const auto x = Rows(rows, v.in);
  auto want = Rows(rows, v.out);
  const Guarded<float> dx(x), y(want);
  std::vector<float> mid(size_t(rows) * size_t(v.rank));
  LoraProjectACpu(x.data(), rows, twin, mid.data());
  LoraAddBCpu(mid.data(), rows, twin, want.data());
  NK_CHECK(lora::ProjectA(dx.p(), rows, v, arena->mid));
  NK_CHECK(lora::AddB(arena->mid, rows, v, y.p()));
  Same(y.Get(want.size(), "placed adapter"), want, want.size(), "placed adapter");
}

}  // namespace

int main() {
  static_assert(kLoraDecodeRows == gpu::kFusedRows && Wide::kRows == gpu::kFusedRows);
  CheckModules();
  std::puts("  modules: OK");
  CheckPrompt();
  CheckActivation();
  CheckSharedPair();
  CheckScale();
  CheckUnpack<unsigned(kLoraGdpHeads)>();
  CheckUnpack<unsigned(kLatent)>();
  std::puts("  prompt, activation, scale, panels: OK");
  ref::WideFixture state(Wide::kRows);
  ref::Random().init(state);
  const Wide wide(state);
  CheckMoeDecode(wide);
  CheckDenseDecode(wide);
  CheckRawInput(wide);
  std::puts("  decode steps and ablation: OK");
  CheckPlacement();
  std::printf("nemochonk_lora_gpu: OK, %zu values compared\n", checked);
}
