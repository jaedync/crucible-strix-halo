// Production-shape parity through the public TU interfaces. No test kernels.
#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

#include "../../engine/exl3/head_screen.h"
#include "../../engine/model/hy4flash/arena_plan.h"
#include "../../engine/model/hy4flash/hy4flash_tu_api.h"
#include "../../engine/model/hy4flash/ihc.h"
#include "../../engine/model/hy4flash/weights.h"

namespace {
using namespace crucible::hy4flash;
namespace host = crucible::exl3_host;
using Words = std::vector<uint16_t>;
constexpr int kFlat = kStreams * kHidden;
constexpr float kPoison = std::bit_cast<float>(0xffffffffu);

// Distinct rows share a small bank of expensive CPU projections. Check every
// output row, not just row zero. Run each input alone before mixing the bank.
struct Batch {
  int rows, start;
  bool verify = false;
  int Index(int r, int count) const { return (start + r + r / 13) % count; }
};

std::vector<Batch> Cases(int inputs, std::initializer_list<int> prefill) {
  std::vector<Batch> cases;
  for (int i = 0; i < inputs; ++i) cases.push_back({1, i});
  for (int c = 2; c <= kMaxBatchSlots; ++c) cases.push_back({c, c % inputs});
  cases.push_back({kVerifyRows, 0, true});
  cases.push_back({kMaxBatchRows, 1, true});
  for (int n : prefill) cases.push_back({n, n % inputs});
  return cases;
}

void Compare(std::string_view what, View actual, View expected, float tol, int rows = 1, int r = 0) {
  if (actual.size() != expected.size()) throw std::runtime_error(std::string(what) + ": wrong length");
  for (size_t i = 0; i < expected.size(); ++i) {
    const float a = actual[i], b = expected[i];
    if (std::isfinite(a) && std::isfinite(b) &&
        (tol ? std::abs(a - b) <= tol : std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b))) continue;
    std::ostringstream s;
    s << what << " rows=" << rows << " row=" << r << " col=" << i << " got=" << std::hexfloat << a
      << " expected=" << b << std::defaultfloat << " abs=" << std::abs(a - b) << " limit=" << tol;
    throw std::runtime_error(s.str());
  }
}

void CheckGuard(View padding, std::string_view name) {
  for (float x : padding)
    if (std::bit_cast<uint32_t>(x) != 0xffffffffu) throw std::runtime_error(std::string(name) + ": corrupt padding");
}

struct Oracle {
  Rows expected, single{};
  void Check(std::string_view name, View result, int stride, Batch b, bool exact, float tol) {
    Require(!expected.empty() && result.size() == size_t(stride) * b.rows, "parity row shape");
    if (single.empty()) single.resize(expected.size());
    for (int r = 0; r < b.rows; ++r) {
      const int i = b.Index(r, int(expected.size()));
      const auto row = result.subspan(size_t(r) * stride, stride);
      const auto values = row.first(expected[i].size());
      Compare(name, values, expected[i], tol, b.rows, r);
      CheckGuard(row.subspan(values.size()), name);
      if (!exact) continue;
      if (b.rows == 1) single[i].assign(values.begin(), values.end());
      else Compare(name, values, single[i], 0, b.rows, r);
    }
  }
};

struct Buffers {
  std::vector<void*> owned;
  Buffers() = default;
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  ~Buffers() { for (auto* p : owned) HIP_OK_CLEANUP(hipFree(p)); }

  template<class T = float> T* Alloc(size_t count) {
    T* p = nullptr;
    HIP_OK(hipMalloc(&p, count * sizeof(T)));
    owned.push_back(p);
    return p;
  }
  template<class V> auto Put(const V& values) {
    using T = typename V::value_type;
    auto* p = Alloc<T>(values.size());
    HIP_OK(hipMemcpy(p, values.data(), sizeof(T) * values.size(), hipMemcpyHostToDevice));
    return p;
  }
};

Words Encode(View v, bool bf16 = false) {
  Words bits(v.size());
  std::transform(v.begin(), v.end(), bits.begin(), bf16 ? host::F32ToBf16Bits : host::F32ToHalfBits);
  return bits;
}

Vec Flat(const auto& rows) {
  Vec result;
  for (const auto& row : rows) result.insert(result.end(), row.begin(), row.end());
  return result;
}

int Stride(Hy4Region r) { return int(r.stride_bytes / sizeof(float)); }

// Poison each destination before launch. A missing launch, a short grid or
// data left by a previous batch must not count as parity.
struct Device {
  Buffers buffers;
  bool exact = crucible::NumericsExact();
  hipStream_t stream = nullptr;
  Hy4WorkspaceLayout w;
  uint8_t* base;

  Device() {
    Hy4ArenaRequest request;
    request.slots = kMaxBatchSlots;
    request.context_tokens = kMaxPrefillRows;
    request.exact_mode = exact;
    request.vision_bytes = 0;
    const auto plan = PlanArena(request);
    Require(plan.fits(), "parity arena");
    w = plan.workspace;
    base = buffers.Alloc<uint8_t>(w.total_bytes);
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  }
  ~Device() { HIP_OK_CLEANUP(hipStreamDestroy(stream)); }

  Hy4Pass Pass(Batch b) const {
    Hy4Pass p;
    p.workspace = {base, w};
    p.stream = stream;
    p.exact_mode = exact;
    p.verify = b.verify;
    auto& batch = p.batch;
    batch.rows = b.rows;
    batch.slots = b.verify ? b.rows / kVerifyRows : b.rows <= kMaxBatchSlots ? b.rows : 1;
    const int n = b.rows / batch.slots;
    for (int s = 0; s < batch.slots; ++s) {
      batch.row_off[s] = s * n;
      batch.row_count[s] = n;
      if (batch.slots > 1) std::fill_n(batch.row_slot + s * n, n, s);
    }
    return p;
  }
  template<class T = float> T* Ptr(Hy4Region r) const { return reinterpret_cast<T*>(base + r.offset); }
  Hy4LinearScratch Scratch() const {
    return {Ptr<uint16_t>(w.linear_in), Ptr(w.linear_partial), w.linear_in.bytes,
            std::max(w.linear_partial.bytes, w.head_partial.bytes)};
  }
  void Poison(Hy4Region dst, Batch b) const {
    const size_t bytes = dst.stride_bytes * b.rows;
    Require(bytes <= dst.bytes, "poison size");
    HIP_OK(hipMemsetAsync(Ptr(dst), 0xff, bytes, stream));
  }
  void Stage(Hy4Region dst, const Rows& bank, Batch b) const {
    const int stride = Stride(dst);
    Vec host_rows(size_t(stride) * b.rows, kPoison);
    for (int r = 0; r < b.rows; ++r) {
      const auto& row = bank[b.Index(r, int(bank.size()))];
      Require(row.size() <= size_t(stride), "input stride");
      std::copy(row.begin(), row.end(), host_rows.data() + size_t(r) * stride);
    }
    Require(host_rows.size() * sizeof(float) <= dst.bytes, "input size");
    HIP_OK(hipMemcpyWithStream(Ptr(dst), host_rows.data(), host_rows.size() * sizeof(float), hipMemcpyHostToDevice, stream));
  }
  template<class T> std::vector<T> Get(const T* p, size_t count) const {
    HIP_OK(hipGetLastError());
    std::vector<T> result(count);
    HIP_OK(hipMemcpyWithStream(result.data(), p, count * sizeof(T), hipMemcpyDeviceToHost, stream));
    return result;
  }
  void Check(Oracle& ref, std::string_view name, Hy4Region region, Batch b, float tolerance) const {
    const int stride = Stride(region);
    ref.Check(name, Get(Ptr(region), size_t(stride) * b.rows), stride, b, exact, tolerance);
  }
};

// Dyadic test data survive the storage conversion exactly. Different signs
// across blocks distinguish the input and output transforms.
Vec Data(std::mt19937& rng, int n, float unit, float offset = 0) {
  Vec v(n);
  for (auto& x : v) x = (int(rng() % 17) - 8) * unit + offset;
  return v;
}

float Walsh(int i, int frequency) { return std::popcount(unsigned(i & frequency & 127)) % 2 ? -1.f : 1.f; }

Vec Basis(int seed) {
  Vec x(kHidden);
  const float scale = host::RoundF32ToHalf(1.f / std::sqrt(128.f));
  for (int i = 0; i < kHidden; ++i) x[i] = Walsh(i, seed + 19 * (i / 128)) * scale;
  return x;
}

Matrix Quant(std::mt19937& rng, int in, int out, int k, float su, float sv) {
  const int padded = (out + 127) / 128 * 128;
  PackedMatrix q{k, Words(in), Words(padded), {}};
  q.tiles.resize(size_t(in / 16) * (padded / 16) * crucible::TileDwords(k));
  for (auto& v : q.tiles) v = rng();
  const int f = rng() & 127;
  for (int i = 0; i < in; ++i) q.suh[i] = host::F32ToHalfBits(su * Walsh(i, f + i / 128));
  for (auto& v : q.svh) v = host::F32ToHalfBits((rng() & 1 ? sv : -sv) * (rng() & 1 ? 1.f : .5f));
  return {in, out, {}, std::move(q)};
}

Hy4DeviceLinear Upload(Buffers& mem, const Matrix& m, int front_s = 0) {
  const auto& q = *m.packed;
  auto d = Hy4Exl3Shape(m.in, m.out, q.width, front_s);
  d.in_scale = mem.Put(q.suh);
  d.out_scale = mem.Put(q.svh);
  if (!d.front_s) d.tiles = mem.Put(q.tiles);
  else {
    const int a = m.in / 16, b = d.out_dim / 16, words = crucible::TileDwords(q.width);
    std::vector<uint32_t> raw(q.tiles.size()), front(q.tiles.size());
    for (int x = 0; x < a; ++x)
      for (int y = 0; y < b; ++y)
        std::copy_n(q.tiles.data() + (y * a + x) * words, words, raw.data() + (x * b + y) * words);
    host::RepackTrellisToFront(reinterpret_cast<const uint8_t*>(raw.data()), m.in, d.out_dim,
                               q.width, d.front_s, front.data());
    d.tiles = mem.Put(front);
  }
  return d;
}

Hy4DeviceMlp Upload(Buffers& mem, const Mlp& m) {
  return {Upload(mem, m.gate), Upload(mem, m.up), Upload(mem, m.down)};
}

Hy4DeviceLinear F16(Buffers& mem, const Matrix& m) {
  Hy4DeviceLinear d{m.in, m.out, m.out};
  d.weight_f16 = mem.Put(Encode(m.data));
  return d;
}

void CheckLinear(const Device& gpu, const Hy4DeviceLinear& d, const Rows& inputs, Oracle& ref,
                 std::initializer_list<int> prefill) {
  const auto src = gpu.w.streams;
  auto dst = gpu.w.branch;
  const std::string name = "linear K=" + std::to_string(d.exl3_k) + " S=" + std::to_string(d.front_s) +
                           " O=" + std::to_string(d.logical_out);
  // The stride covers all physical channels plus a canary, even for KV-A.
  dst.stride_bytes = size_t(d.out_dim + 64) * sizeof(float);
  for (const Batch b : Cases(int(inputs.size()), prefill)) {
    gpu.Stage(src, inputs, b);
    gpu.Poison(dst, b);
    auto scratch = gpu.Scratch();
    const size_t one = size_t(b.rows) * d.out_dim;
    if (b.rows % 2) scratch.partial_bytes = one * sizeof(float);
    float* guard = scratch.partial + scratch.partial_bytes / sizeof(float);
    if (b.rows % 2) HIP_OK(hipMemsetAsync(guard, 0xff, 64 * sizeof(float), gpu.stream));
    RunHy4DeviceLinearTu(d, gpu.Ptr(src), b.rows, Stride(src), gpu.Ptr(dst), Stride(dst), scratch,
                         gpu.exact, gpu.stream);
    gpu.Check(ref, name, dst, b, gpu.exact ? 0 : 1e-4f);
    if (b.rows % 2) CheckGuard(gpu.Get(guard, 64), "linear partial");
  }
}

// Two binary16 terms round the positive input residual down to exactly
// 2^-11. The missing 2^-23 per pair flips membership at the sixteenth tie.
void TestRouterCancellation(const Device& gpu) {
  Buffers mem;
  Vec input(kHidden);
  for (int d = 0; d < kHidden; d += 2) {
    input[d] = 1.f + 0x1p-11f + 0x1p-23f;
    input[d + 1] = -1.f - 0x1p-11f;
  }
  Matrix router{kHidden, kExperts, Vec(kHidden * kExperts), {}};
  std::fill_n(router.data.end() - kHidden, kHidden, 4096.f);
  const auto weight = F16(mem, router);
  const auto logits = router(input);
  Require(logits.back() == .75f, "router cancellation fixture");
  const auto expected = Route(logits, Vec(kExperts), kTopK);
  const auto& w = gpu.w;
  for (int n : {1, 16, 64}) {
    gpu.Stage(w.normalized, {input}, {n, 0});
    RunHy4DeviceLinearTu(weight, gpu.Ptr(w.normalized), n, Stride(w.normalized), gpu.Ptr(w.router_scores),
                         kExperts, gpu.Scratch(), gpu.exact, gpu.stream);
    const auto result = gpu.Get(gpu.Ptr(w.router_scores), n * kExperts);
    for (int i = 0; i < n; ++i) {
      const auto row = View(result).subspan(i * kExperts, kExperts);
      Compare("router cancellation", row, logits, 0, n, i);
      Require(Route(row, Vec(kExperts), kTopK).ids == expected.ids, "cancellation changed router membership");
    }
  }
}

void TestLinearGuards(const Device& gpu) {
  const auto scratch = gpu.Scratch();
  auto w = Hy4Exl3Shape(kHidden, 576, 8);
  w.in_scale = w.out_scale = scratch.xh;
  w.tiles = reinterpret_cast<const uint32_t*>(scratch.xh);
  const auto reject = [&](Hy4DeviceLinear matrix, Hy4LinearScratch tmp, int in, int out) {
    bool caught = false;
    try {
      RunHy4DeviceLinearTu(matrix, gpu.Ptr(gpu.w.normalized), 1, in, gpu.Ptr(gpu.w.branch), out,
                           tmp, gpu.exact, gpu.stream);
    } catch (const std::invalid_argument&) {
      caught = true;
    }
    Require(caught, "invalid linear reached launch");
  };
  auto small = scratch;
  small.partial_bytes = w.logical_out * sizeof(float);
  reject(w, small, kHidden, 576);
  small = scratch;
  small.xh_bytes = kHidden * sizeof(uint16_t) - 1;
  reject(w, small, kHidden, 576);
  reject(w, scratch, kHidden - 1, 576);
  reject(w, scratch, kHidden, 575);
  w.exl3_k = 9;
  reject(w, scratch, kHidden, 576);
  w.exl3_k = 0;
  w.weight_f16 = w.weight_bf16 = scratch.xh;
  reject(w, scratch, kHidden, 576);
}

// Use launches below the pairing threshold as an independent WMMA reference.
void TestPrefillTiles(const Device& gpu, const Hy4DeviceLinear& d, const Rows& inputs) {
  const auto src = gpu.w.streams, dst = gpu.w.branch;
  constexpr Batch b{257, 0};
  gpu.Stage(src, inputs, b);
  // The cyclic input bank repeats row 128 at 256. Give the one-row tail
  // an independent input so an incorrect block offset changes the result.
  std::mt19937 gen(892);
  const auto last = Data(gen, d.in_dim, .03125f);
  HIP_OK(hipMemcpyWithStream(gpu.Ptr(src) + (b.rows - 1) * Stride(src), last.data(), last.size() * sizeof(float),
                             hipMemcpyHostToDevice, gpu.stream));
  const int stride = Stride(dst);
  auto run = [&](int first, int rows) {
    RunHy4DeviceLinearTu(d, gpu.Ptr(src) + first * Stride(src), rows, Stride(src),
                         gpu.Ptr(dst) + first * stride, stride, gpu.Scratch(), false, gpu.stream);
  };
  run(0, 96);
  run(96, 96);
  run(192, b.rows - 192);
  const auto expected = gpu.Get(gpu.Ptr(dst), b.rows * stride);
  // The last block has 2, 3, 5, 7 or 1 live row tiles and reaches every loop.
  for (int rows : {145, 170, 200, 230, b.rows}) {
    gpu.Poison(dst, b);
    run(0, rows);
    const auto actual = gpu.Get(gpu.Ptr(dst), b.rows * stride);
    for (int i = 0; i < rows; ++i) {
      const auto row = View(actual).subspan(i * stride, stride);
      Compare("prefill output", row.first(d.logical_out), View(expected).subspan(i * stride, d.logical_out), 0, rows, i);
      CheckGuard(row.subspan(d.logical_out), "prefill logical tail");
    }
    CheckGuard(View(actual).subspan(rows * stride), "prefill padded rows");
  }
}

// A paired target launch must match two eight-row GEMVs, including the
// padded half of KV-A and the tail after a full pair.
void TestPairedDecode(const Device& gpu, const Hy4DeviceLinear& d, const Rows& inputs, Batch b) {
  const auto src = gpu.w.streams, dst = gpu.w.branch;
  const int stride = Stride(dst);
  gpu.Stage(src, inputs, b);
  for (int r = 0; r < b.rows; r += kVerifyRows)
    RunHy4DeviceLinearTu(d, gpu.Ptr(src) + r * Stride(src), std::min(kVerifyRows, b.rows - r), Stride(src),
                         gpu.Ptr(dst) + r * stride, stride, gpu.Scratch(), false, gpu.stream);
  const auto expected = gpu.Get(gpu.Ptr(dst), b.rows * stride);
  gpu.Poison(dst, b);
  RunHy4TargetLinear(d, gpu.Ptr(src), b.rows, Stride(src), gpu.Ptr(dst), stride, gpu.Scratch(), gpu.Pass(b));
  const auto actual = gpu.Get(gpu.Ptr(dst), b.rows * stride);
  for (int i = 0; i < b.rows; ++i) {
    const auto row = View(actual).subspan(i * stride, stride);
    Compare("paired decode", row.first(d.logical_out), View(expected).subspan(i * stride, d.logical_out), 0, b.rows, i);
    CheckGuard(row.subspan(d.logical_out), "paired decode tail");
  }
}

// Use an eight-byte offset to force the original per-split path. Check both
// partials before the sum and output transform can hide a swapped split.
void TestAdjacentSplits(const Device& gpu, const Hy4DeviceLinear& w, const Rows& inputs) {
  const auto src = gpu.w.normalized, dst = gpu.w.branch;
  gpu.Stage(src, inputs, {kVerifyRows, 1});
  auto run = [&](int first, int rows, int shift) {
    auto scratch = gpu.Scratch();
    scratch.xh += shift;
    scratch.xh_bytes -= shift * sizeof(uint16_t);
    scratch.partial_bytes = 2 * rows * w.out_dim * sizeof(float);
    HIP_OK(hipMemsetAsync(scratch.partial, 0xff, scratch.partial_bytes, gpu.stream));
    RunHy4DeviceLinearTu(w, gpu.Ptr(src) + first * Stride(src), rows, Stride(src), gpu.Ptr(dst), Stride(dst),
                         scratch, false, gpu.stream);
    auto v = gpu.Get(scratch.partial, 2 * rows * w.out_dim);
    Require(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }), "two K6 partials");
    return v;
  };
  Rows ref;
  for (int i = 0; i < kVerifyRows; ++i) ref.push_back(run(i, 1, 4));
  for (int rows : {1, 3, 4, 5, 7, kVerifyRows}) {
    const auto paired = run(0, rows, 0);
    for (int r = 0; r < rows; ++r) for (int s = 0; s < 2; ++s) {
      const float* actual = paired.data() + (s * rows + r) * w.out_dim;
      Require(!std::memcmp(actual, ref[r].data() + s * w.out_dim, w.out_dim * sizeof(float)), "adjacent K6 splits");
    }
  }
}

// A launch of at most 32 columns uses the two-tile kernel. Join such slices to
// check every column of the four-tile kernel, including a partial last block.
void TestDenseTiles(const Device& gpu) {
  std::mt19937 rng(2024);
  std::normal_distribution<float> normal;
  constexpr int in = 1536, rows = 147;
  const auto random = [&](int n, float scale) {
    Vec v(n);
    for (auto& x : v) x = normal(rng) * scale;
    return v;
  };
  Rows input;
  for (int r = 0; r < rows; ++r) input.push_back(random(in, 1));
  const Batch b{rows, 0};
  gpu.Stage(gpu.w.streams, input, b);
  for (int out : {33, 64, 100, 192, kExperts}) for (bool bf16 : {false, true}) {
    Buffers mem;
    const auto* bits = mem.Put(Encode(random(in * out, .02f), bf16));
    const auto run = [&](int first, int count) {
      Hy4DeviceLinear d{in, count, count};
      (bf16 ? d.weight_bf16 : d.weight_f16) = bits + size_t(first) * in;
      RunHy4DeviceLinearTu(d, gpu.Ptr(gpu.w.streams), rows, Stride(gpu.w.streams), gpu.Ptr(gpu.w.branch) + first,
                           Stride(gpu.w.branch), gpu.Scratch(), false, gpu.stream);
    };
    const auto get = [&] { return gpu.Get(gpu.Ptr(gpu.w.branch), size_t(rows) * Stride(gpu.w.branch)); };
    gpu.Poison(gpu.w.branch, b);
    for (int c = 0; c < out; c += 32) run(c, std::min(32, out - c));
    const auto expected = get();
    gpu.Poison(gpu.w.branch, b);
    run(0, out);
    const auto actual = get();
    Require(!std::isnan(expected[out - 1]) && std::isnan(expected[out]), "dense slice extent");
    Require(!std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)), "dense column tiles");
  }
  std::cout << "BF16/F16 dense column tiles passed\n";
}

void TestLinear(const Device& gpu) {
  std::mt19937 rng(1701);
  for (int k = 3; k <= 8; ++k) {
    const auto m = Quant(rng, kHidden, kKvLora + kRope, k, 1, 1.f / 64);
    const Rows x{Basis(k), Data(rng, kHidden, 1.f / 16), Data(rng, kHidden, 1.f / 32)};
    Oracle ref;
    for (const auto& row : x) ref.expected.push_back(m(row));  // HostMul1MatVec, then logical trim
    for (int front : {0, 4}) {
      Buffers mem;
      const auto d = Upload(mem, m, front);
      CheckLinear(gpu, d, x, ref, {64, 65, 1024});
      if (!gpu.exact && k == 6 && !front) TestAdjacentSplits(gpu, d, x);
      if (!gpu.exact && (k == 6 || k == 8) && !front) TestPrefillTiles(gpu, d, x);
      if (!gpu.exact && (k == 6 || k == 8)) {
        for (auto b : {Batch{9, 0}, Batch{15, 0}, Batch{3 * kVerifyRows, 0, true}}) TestPairedDecode(gpu, d, x, b);
      }
    }
  }
  Buffers mem;
  // At 8192 columns, each of four K splits starts inside the weight row.
  if (!gpu.exact) for (int k : {6, 8}) {
    std::mt19937 split_rng(1810 + k);
    const auto split = Quant(split_rng, 8192, 256, k, 1, 1.f / 64);
    TestPrefillTiles(gpu, Upload(mem, split), {Data(split_rng, 8192, .03125f), Data(split_rng, 8192, .0625f)});
  }
  const auto lc = Quant(rng, kHidden, kDflyLcRank, 8, 1, 1.f / 64);
  const Rows x{Basis(5), Data(rng, kHidden, 1.f / 16)};
  Oracle ref{{lc(x[0]), lc(x[1])}};
  CheckLinear(gpu, Upload(mem, lc, 1), x, ref, {64, kMaxPrefillRows});
  // Official BF16 draft, F16 confidence, F32 indexer, and the F16 router.
  for (auto [in, out, type] : {std::array{kHidden, kKvLora + kRope, 0}, {kHidden + kDflyLcRank, 1, 1},
                               {kIdxDim, kIdxDim, 2}, {kHidden, kExperts, 1}, {kQLora, kIdxHeads * kIdxDim, 2},
                               {kHidden, kIdxDim, 2}, {kHidden, kIdxHeads, 1}, {kHidden, kIdxDim, 0}}) {
    Matrix m{in, out, Data(rng, in * out, 1.f / 256), {}};
    Hy4DeviceLinear d{in, out, out};
    if (type == 0) d.weight_bf16 = mem.Put(Encode(m.data, true));
    else if (type == 1) d = F16(mem, m);
    else d.weight_f32 = mem.Put(m.data);
    Rows input{Data(rng, in, 1.f / 16), Data(rng, in, 1.f / 32)};
    Oracle dense{{m(input[0]), m(input[1])}};
    CheckLinear(gpu, d, input, dense, {64, 79});
    if (!gpu.exact && out < 128) TestPairedDecode(gpu, d, input, {32, 0, true});
  }
  std::cout << "K3..K8 engine/front, KV-A 640->576, rank-128, BF16/F16/F32 passed\n";
}

void TestIhc(const Device& gpu, bool head) {
  Buffers mem;
  std::mt19937 rng(300 + head);
  const int outputs = head ? kStreams : 2 * kStreams;
  HyperConnection hc{{kFlat, outputs, Data(rng, kFlat * outputs, 1.f / 1024), {}},
                     Data(rng, outputs, .125f), Data(rng, outputs / kStreams, .0625f, .75f)};
  if (head) std::fill(hc.base.begin(), hc.base.end(), -32.f);  // expose the pre epsilon after RMSNorm
  else hc.base = {0, 32, 0, -32, -32, 0, 32, 0};              // expose the post epsilon
  for (size_t j = 1; j < hc.fn.data.size(); j += 2) hc.fn.data[j] = hc.fn.data[j - 1];
  const Hy4DeviceIhc device{mem.Put(hc.fn.data), mem.Put(hc.base), mem.Put(hc.scale)};
  const auto before = Data(rng, kHidden, 1.f / 64, 1), after = Data(rng, kHidden, 1.f / 32, 1);
  const auto *pre = mem.Put(Encode(before, true)), *post = mem.Put(Encode(after, true));
  Rows streams, branches;
  Oracle norm, gates, residual;
  for (int i = 0; i < 3; ++i) {
    Streams x;
    for (auto& row : x) {
      row = Data(rng, kHidden, .125f);
      if (!i) for (int j = 1; j < kHidden; j += 2) row[j] = -row[j - 1];  // exact zero projection
    }
    streams.push_back(Flat(x));
    const auto mix = MixStreams(hc, x, head);
    norm.expected.push_back(Norm(mix.input, before));
    if (head) continue;
    gates.expected.emplace_back(mix.post.begin(), mix.post.end());
    branches.push_back(Data(rng, kHidden, 1.f / 16));
    const auto y = Norm(branches.back(), after);
    for (int c = 0; c < kStreams; ++c) Accumulate(x[c], y, mix.post[c]);
    residual.expected.push_back(Flat(x));
  }
  const auto& w = gpu.w;
  for (Batch b : Cases(3, {64, 128, 1024, kMaxPrefillRows})) {
    const auto pass = gpu.Pass(b);
    gpu.Stage(w.streams, streams, b);
    gpu.Poison(w.normalized, b);
    gpu.Poison(w.post, b);
    RunHy4IhcPreTu(device, pre, head, pass);
    gpu.Check(norm, head ? "head iHC" : "layer iHC", w.normalized, b, gpu.exact ? 0 : 1e-5f);
    if (head) continue;
    gpu.Check(gates, "post gate", w.post, b, gpu.exact ? 0 : 5e-7f);
    gpu.Stage(w.branch, branches, b);
    gpu.Poison(w.shared, b);
    RunHy4IhcPostTu(post, false, pass);
    gpu.Check(residual, "post residual", w.streams, b, gpu.exact ? 0 : 1e-5f);
  }
  std::cout << (head ? "head" : "layer") << " iHC C=1..16 T=64..4096 passed\n";
}

// The head mix has no fused kernel. With the same weights, its long passes must
// give the same bits as the fused layer mix. The values are not dyadic, so that
// a different sum order changes the bits.
void TestFusedMixBits(const Device& gpu) {
  if (gpu.exact) return;  // exact mode runs the separate kernels for both
  Buffers mem;
  std::mt19937 rng(302);
  const auto real = [&](int n, float scale, float offset = 0) {
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    Vec v(n);
    for (auto& x : v) x = unit(rng) * scale + offset;
    return v;
  };
  const Hy4DeviceIhc hc{mem.Put(real(kFlat * 2 * kStreams, 1.f / 64)), mem.Put(real(2 * kStreams, 1.f)),
                        mem.Put(real(2, .25f, .75f))};
  const auto* norm = mem.Put(Encode(real(kHidden, .5f, 1.f), true));
  Rows streams;
  for (int i = 0; i < 5; ++i) streams.push_back(real(kFlat, 1.f));
  const auto& w = gpu.w;
  const int stride = Stride(w.normalized);
  for (int rows : {kHy4FlashMinRows, 131, 1024}) {
    const Batch b{rows, 1};
    const auto pass = gpu.Pass(b);
    const auto mix = [&](bool head) {
      gpu.Stage(w.streams, streams, b);
      gpu.Poison(w.normalized, b);
      RunHy4IhcPreTu(hc, norm, head, pass);
      return gpu.Get(gpu.Ptr(w.normalized), size_t(stride) * rows);
    };
    const auto fused = mix(false), separate = mix(true);
    for (int r = 0; r < rows; ++r) {
      const size_t at = size_t(r) * stride;
      Compare("fused layer mix", View(fused).subspan(at, kHidden), View(separate).subspan(at, kHidden), 0, rows, r);
    }
  }
  std::cout << "fused layer mix equals the separate kernels bit for bit\n";
}

constexpr std::array<int, 5> kTokens{kVocab - 1, kPad, kImage, 0, kMask};

std::vector<int> Tokens(Batch b) {
  std::vector<int> ids(b.rows);
  for (int r = 0; r < b.rows; ++r) ids[r] = kTokens[b.Index(r, int(kTokens.size()))];
  return ids;
}

void TestEmbed(const Device& gpu) {
  std::mt19937 rng(61);
  Buffers mem;
  auto* table = mem.Alloc<uint16_t>(size_t(kVocab) * kHidden);
  Hy4DeviceWeights weights;
  weights.embedding_bf16 = table;
  Oracle ref;
  for (int id : kTokens) {
    const auto words = Encode(Data(rng, kHidden, 1.f / 32), true);
    HIP_OK(hipMemcpy(table + size_t(id) * kHidden, words.data(), kHidden * 2, hipMemcpyHostToDevice));
    Vec row(kHidden);
    std::transform(words.begin(), words.end(), row.begin(), host::Bf16BitsToF32);
    ref.expected.push_back(Flat(Rows(kStreams, row)));
  }
  for (Batch b : Cases(int(kTokens.size()), {64})) {
    auto pass = gpu.Pass(b);
    pass.tokens = mem.Put(Tokens(b));
    gpu.Poison(gpu.w.streams, b);
    RunHy4EmbedTu(weights, pass);
    gpu.Check(ref, "embedding", gpu.w.streams, b, 0);
  }
  std::cout << "BF16 embedding in four streams passed\n";
}

void TestEngram(const Device& gpu) {
  Buffers mem;
  std::mt19937 rng(804);
  EngramMix mix;
  for (auto& h : mix.head_norm) h = Data(rng, kChannels, 1.f / 32, 1);
  mix.key = {kEngramDim, kFlat, Data(rng, kEngramDim * kFlat, 1.f / 256), {}};
  mix.value = {kEngramDim, kHidden, Data(rng, kEngramDim * kHidden, 1.f / 256), {}};
  mix.key_bias = Data(rng, kFlat, 1.f / 64);
  mix.value_bias = Data(rng, kHidden, 1.f / 64);
  mix.gamma = Data(rng, kHidden, 1.f / 64, 1);
  // Equal adjacent key channels and opposite query channels give an exact
  // zero dot on the first input. The other inputs test signed gates.
  for (int j = 1; j < kFlat; j += 2) {
    auto* p = mix.key.data.data() + j * kEngramDim;
    std::copy_n(p - kEngramDim, kEngramDim, p);
    mix.key_bias[j] = mix.key_bias[j - 1];
  }
  for (int c = 0; c < kStreams; ++c) {
    for (Vec* row : {&mix.norm_key[c], &mix.norm_query[c]}) {
      *row = Data(rng, kHidden, 1.f / 32, 1);
      for (int j = 1; j < kHidden; j += 2) (*row)[j] = (*row)[j - 1];
    }
    mix.branch[c] = Data(rng, kHidden, 1.f / 32);
  }
  Hy4DeviceEngram w{F16(mem, mix.key), F16(mem, mix.value), mem.Put(Encode(Flat(mix.head_norm))),
                    mem.Put(Encode(mix.key_bias)), mem.Put(Encode(mix.value_bias)), mem.Put(Encode(Flat(mix.norm_key))),
                    mem.Put(Encode(Flat(mix.norm_query))), mem.Put(Encode(Flat(mix.branch))), mem.Put(Encode(mix.gamma, true))};
  Rows streams, packed;
  Oracle ref;
  for (int token : kTokens) {
    Streams x;
    for (auto& row : x) {
      row = Data(rng, kHidden, .0625f);
      if (token == kTokens.front()) for (int j = 1; j < kHidden; j += 2) row[j] = -row[j - 1];
    }
    streams.push_back(Flat(x));
    EngramRows rows;
    // Mean square = 2^-23. Only the Engram epsilon gives RMS = 2^-11.
    for (auto& h : rows) for (int j = 0; j < kChannels; ++j)
      h[j] = (rng() & 1 ? 1.f : -1.f) * (j % 3 ? 1.f : 2.f) / 4096;
    packed.push_back(Flat(rows));
    if (token != kPad && token != kImage) mix.Apply(x, rows);
    ref.expected.push_back(Flat(x));
  }
  const auto region = gpu.w.streams;
  for (Batch b : Cases(int(kTokens.size()), {64, 67})) {
    auto pass = gpu.Pass(b);
    const auto ids = Tokens(b);
    pass.tokens = mem.Put(ids);
    Vec input;
    for (int r = 0; r < b.rows; ++r) {
      const auto& v = packed[b.Index(r, int(packed.size()))];
      input.insert(input.end(), v.begin(), v.end());
    }
    gpu.Stage(region, streams, b);
    RunHy4EngramMixTu(w, mem.Put(input), pass);
    const auto result = gpu.Get(gpu.Ptr(region), b.rows * Stride(region));
    ref.Check("Engram mix", result, Stride(region), b, gpu.exact, gpu.exact ? 0 : 3e-5f);
    for (int r = 0; r < b.rows; ++r) if (ids[r] == kPad || ids[r] == kImage)
      Compare("Engram skip", View(result).subspan(r * Stride(region), kFlat), streams[b.Index(r, int(streams.size()))], 0);
  }
  std::cout << "Engram mix, pad and image skips passed\n";
}

Rows Opposites(int seed) {
  Rows x{Basis(seed), Basis(seed)};
  for (auto& v : x.back()) v = -v;
  return x;
}

// Saturate the sigmoid, not the MLP. This makes the half input to the down
// projection independent of host/device expf rounding. Both signs occur.
Mlp Feed(std::mt19937& rng, int mid, int k, View x) {
  Mlp m{Quant(rng, kHidden, mid, k, 1, 1), Quant(rng, kHidden, mid, k, 1, 4),
        Quant(rng, mid, kHidden, k, 1.f / 1024, 1.f / 64)};
  const auto gate = m.gate(x);
  auto& sv = m.gate.packed->svh;
  for (int i = 0; i < mid; ++i) {
    const float scale = host::HalfBitsToF32(sv[i]);
    const float raw = std::abs(gate[i] / scale);
    // For very small dots, use a tiny scale. The half activation is then zero.
    sv[i] = host::F32ToHalfBits(std::copysign(raw < .001f ? 0x1p-14f : 32.f / raw, scale));
  }
  return m;
}

void CheckDownInput(const Device& gpu, const Mlp& m, View x) {
  const auto gate = m.gate(x), up = m.up(x);
  const auto n = gate.size();
  Compare("dense up", gpu.Get(gpu.Ptr(gpu.w.dense_up), n), up, 0);
  const auto activation = gpu.Get(gpu.Ptr(gpu.w.dense_gate), n);
  Vec expected(n);
  for (size_t i = 0; i < n; ++i) {
    const float y = SwiGlu(gate[i], up[i], false);
    if (host::RoundF32ToHalf(y) != host::RoundF32ToHalf(activation[i]))
      throw std::runtime_error("dense SiLU half mismatch at " + std::to_string(i));
    expected[i] = host::RoundF32ToHalf(host::RoundF32ToHalf(y) * host::HalfBitsToF32(m.down.packed->suh[i]));
  }
  for (size_t d = 0; d < n; d += 128) host::HostWht128Norm(expected.data() + d);
  const auto xh = gpu.Get(gpu.Scratch().xh, n);
  for (size_t d = 0; d < n; ++d) {
    if (host::HalfBitsToF32(xh[d]) == host::RoundF32ToHalf(expected[d])) continue;
    std::ostringstream out;
    out << "dense down transform mismatch K=" << m.down.packed->width << " d=" << d << std::hexfloat
        << " gpu=" << host::HalfBitsToF32(xh[d]) << " CPU=" << host::RoundF32ToHalf(expected[d])
        << " before RNE=" << expected[d];
    throw std::runtime_error(out.str());
  }
}

void TestDense(const Device& gpu, int k) {
  Buffers mem;
  std::mt19937 rng(336 + k);
  const auto x = Opposites(k + 2);
  const auto cpu = Feed(rng, kDenseInter, k, x.front());
  const auto mlp = Upload(mem, cpu);
  Oracle ref;
  for (const auto& row : x) ref.expected.push_back(cpu(row));
  for (Batch b : Cases(int(x.size()), {64, 65})) {
    gpu.Stage(gpu.w.normalized, x, b);
    gpu.Poison(gpu.w.branch, b);
    RunHy4DenseMlpTu(mlp, gpu.Pass(b));
    if (gpu.exact && b.rows == 1) CheckDownInput(gpu, cpu, x[b.start]);
    gpu.Check(ref, "dense MLP", gpu.w.branch, b, gpu.exact ? 0 : 1e-4f);
  }
  std::cout << "unclamped dense MLP K=" << k << " passed\n";
}

// Eight experts win only on x, eight different ones only on -x. The bias
// promotes four more over a 0.5 tie across both halves of the expert bank.
void Router(LatentMoE& m, View x) {
  m.router = {kHidden, kExperts, Vec(kHidden * kExperts), {}};
  m.bias.resize(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    auto* w = m.router.data.data() + e * kHidden;
    for (int d = 0; d < kHidden; ++d) w[d] = std::copysign(.015625f, x[d]) * (d % 2 ? -1.f : 1.f);
  }
  const auto set = [&](int e, float sign) {
    for (int i = 2 * e; i < 2 * e + 2; ++i) m.router.data[e * kHidden + i] = sign * std::copysign(1024.f, x[i]);
  };
  for (int e : {7, 52, 106, 143, 205, 303, 407, 508}) set(e, 1);
  for (int e : {28, 63, 116, 169, 254, 322, 418, 510}) set(e, -1);
  for (int e : {119, 238, 346, 480}) m.bias[e] = 2 + float(e) / 512;
  m.bias[0] = NAN;
  m.router.data[(kExperts - 1) * kHidden] = NAN;
}

// Fix the gate sign by 128-channel block and the up sign by Walsh code.
// The routed clamp must hit both up limits and only the upper gate limit.
Mlp Expert(std::mt19937& rng, int up_k, int down_k, View latent) {
  Mlp e{Quant(rng, kLatent, kMoeInter, up_k, 1, 1), Quant(rng, kLatent, kMoeInter, up_k, 1, 1),
        Quant(rng, kMoeInter, kLatent, down_k, 1.f / (100 * std::sqrt(128.f)), .125f)};
  for (Matrix* m : {&e.gate, &e.up}) {
    const auto y = (*m)(latent);
    for (int d = 0; d < kMoeInter; ++d) {
      const float sign = m == &e.gate ? (d / 128 % 2 ? -1.f : 1.f) : Walsh(d, 23 + d / 128);
      auto& sv = m->packed->svh[d];
      sv = host::F32ToHalfBits(48.f * sign * host::HalfBitsToF32(sv) / y[d]);
      Require(std::isfinite(host::HalfBitsToF32(sv)), "expert calibration");
    }
  }
  return e;
}

struct Routing {
  std::vector<std::vector<int>> ids;
  Oracle weights;
  Rows logits;

  Routing(const LatentMoE& m, const Rows& inputs) {
    for (const auto& x : inputs) {
      logits.push_back(m.router(x));
      const auto route = Route(logits.back(), m.bias, kTopK);
      ids.push_back(route.ids);
      weights.expected.push_back(route.weights);
    }
  }
  void Check(const Device& gpu, Batch b) {
    const auto& w = gpu.w;
    const auto chosen = gpu.Get(gpu.Ptr<int>(w.route_ids), b.rows * kTopK);
    const auto scores = gpu.Get(gpu.Ptr(w.router_scores), b.rows * kExperts);
    for (int r = 0; r < b.rows; ++r) {
      const int i = b.Index(r, int(ids.size()));
      Require(std::equal(ids[i].begin(), ids[i].end(), chosen.data() + r * kTopK), "MoE expert IDs");
      Compare("router logits", View(scores).subspan(r * kExperts, kExperts - 1), View(logits[i]).first(kExperts - 1),
              gpu.exact ? 0 : 1e-5f, b.rows, r);
      Require(std::isnan(scores[(r + 1) * kExperts - 1]), "router NaN logit");
    }
    gpu.Check(weights, "route weights", w.route_weights, b, gpu.exact ? 0 : 2e-7f);
  }
};

// A projection's absolute error is multiplied by the inverse RMS. Propagate
// the tested 1e-4 absolute input bound through the norm, including the
// change in the normalizer. Also cap the whole row's relative L2 error.
void CheckMoeResidual(View actual, View full, View gain, float post, View y, View ref) {
  const float inv = InvRms(ref), delta = std::abs(inv - InvRms(y));
  double ss = 0, error = 0;
  for (int d = 0; d < kHidden; ++d) {
    const float diff = std::abs(actual[d] - full[d]);
    const float bound = 1e-5f + std::abs(post * gain[d]) * (1e-4f * inv + std::abs(y[d]) * delta);
    if (!(diff <= bound)) throw std::runtime_error("MoE residual exceeds propagated projection bound");
    ss += double(full[d]) * full[d];
    error += double(diff) * diff;
  }
  if (!(error <= ss * 1e-8))
    throw std::runtime_error("MoE residual relative L2 = " + std::to_string(std::sqrt(error / ss)));
}

// Subtracting the shared term from the rounded sum loses bits. Compute
// the routed term separately so its exact-mode test can compare every bit.
Vec RoutedBranch(const LatentMoE& cpu, View x) {
  const auto route = Route(cpu.router(x), cpu.bias, cpu.top);
  const auto latent = cpu.reduce(x);
  Vec sum(latent.size());
  for (int i = 0; i < cpu.top; ++i)
    Accumulate(sum, cpu.experts.at(route.ids[i])(latent, true), route.weights[i]);
  return cpu.expand(sum);
}

void TestMoe(const Device& gpu, int k, int up_k) {
  Buffers mem;
  const int high = k == 5 ? 8 : 6;
  const auto x = Opposites(31 + k);
  std::mt19937 rng(699 + k);
  LatentMoE cpu;
  Router(cpu, x.front());
  Routing routing(cpu, x);
  Require(routing.ids[0] != routing.ids[1] && routing.ids[0].back() == 4, "router membership and ties");
  cpu.reduce = Quant(rng, kHidden, kLatent, high, 1, 4);
  cpu.expand = Quant(rng, kLatent, kHidden, high, 1, 1.f / 64);
  cpu.shared = Feed(rng, kMoeInter, 6, x.front());
  const auto proto = Expert(rng, up_k, k, cpu.reduce(x.front()));
  // Share trellises but not output weights. A wrong expert permutation or
  // a route weight applied before the rounded down projection changes y.
  cpu.experts.resize(kExperts);
  std::vector<Hy4DeviceMlp> descriptors(kExperts, Upload(mem, proto));
  for (const auto& ids : routing.ids) for (int id : ids) {
    auto& e = cpu.experts[id];
    if (e.down.packed) continue;
    e = proto;
    // Give a promoted expert its own weight tiles, not just its own scales.
    // Reading expert zero with the correct epilogue must also fail parity.
    if (id == 119) {
      for (auto& word : e.down.packed->tiles) word = ~word;
      descriptors[id].down.tiles = mem.Put(e.down.packed->tiles);
    }
    for (auto& v : e.down.packed->svh) v = host::F32ToHalfBits((rng() & 1 ? 1.f : -1.f) * (64 + id) / 4096);
    descriptors[id].down.out_scale = mem.Put(e.down.packed->svh);
  }
  Hy4DeviceMoe moe{F16(mem, cpu.router), Upload(mem, cpu.reduce), Upload(mem, cpu.expand), mem.Put(cpu.bias),
                   Upload(mem, cpu.shared), mem.Put(descriptors), {up_k, up_k, k}};
  const auto norm = Data(rng, kHidden, 1.f / 32, 1);
  const auto* gain = mem.Put(Encode(norm, true));
  Rows streams, post;
  Oracle shared, branch, sum, residual;
  for (const auto& input : x) {
    shared.expected.push_back(cpu.shared(input));
    sum.expected.push_back(cpu(input));
    branch.expected.push_back(RoutedBranch(cpu, input));
    Require(Dot(branch.expected.back(), branch.expected.back()) > 1, "nonzero routed branch");
    Streams s;
    for (auto& row : s) row = Data(rng, kHidden, .0625f);
    streams.push_back(Flat(s));
    post.push_back(Data(rng, kStreams, .0625f, 1));
    const auto combined = Norm(sum.expected.back(), norm);
    for (int c = 0; c < kStreams; ++c) Accumulate(s[c], combined, post.back()[c]);
    residual.expected.push_back(Flat(s));
  }
  const auto& w = gpu.w;
  auto cases = Cases(int(x.size()), {64, 65});
  if (!gpu.exact) for (int n : {128, 512, 1024, 2048, kMaxPrefillRows}) cases.push_back({n, 1});
  for (Batch b : cases) {
    const auto pass = gpu.Pass(b);
    gpu.Stage(w.normalized, x, b);
    gpu.Stage(w.streams, streams, b);
    gpu.Stage(w.post, post, b);
    for (auto r : {w.branch, w.shared, w.router_scores, w.route_ids, w.route_weights}) gpu.Poison(r, b);
    RunHy4LatentMoeTu(moe, pass);
    routing.Check(gpu, b);
    const int stride = Stride(w.branch);
    auto y = gpu.Get(gpu.Ptr(w.branch), b.rows * stride);
    const auto common = gpu.Get(gpu.Ptr(w.shared), b.rows * stride);
    branch.Check("MoE routed", y, stride, b, gpu.exact, gpu.exact ? 0 : 1e-4f);
    shared.Check("MoE shared", common, stride, b, gpu.exact, gpu.exact ? 0 : 1e-4f);
    for (int r = 0; r < b.rows; ++r)
      for (int d = 0; d < kHidden; ++d) y[r * stride + d] += common[r * stride + d];
    sum.Check("LatentMoE", y, stride, b, gpu.exact, gpu.exact ? 0 : 1e-4f);
    RunHy4IhcPostTu(gain, true, pass);
    if (!gpu.exact) {
      // Isolate the post-norm kernel from the approximation in the WMMA
      // projections. Check the complete residual against the CPU below too.
      const auto result = gpu.Get(gpu.Ptr(w.streams), b.rows * Stride(w.streams));
      for (int r = 0; r < b.rows; ++r) {
        const int i = b.Index(r, int(x.size()));
        const auto mixed = Norm(View(y).subspan(r * stride, kHidden), norm);
        for (int c = 0; c < kStreams; ++c) {
          const auto original = View(streams[i]).subspan(c * kHidden, kHidden);
          Vec local(original.begin(), original.end());
          Accumulate(local, mixed, post[i][c]);
          const auto actual = View(result).subspan(r * Stride(w.streams) + c * kHidden, kHidden);
          Compare("MoE post norm", actual, local, 1e-5f);
          const auto full = View(residual.expected[i]).subspan(c * kHidden, kHidden);
          CheckMoeResidual(actual, full, norm, post[i][c], View(y).subspan(r * stride, kHidden), sum.expected[i]);
        }
        CheckGuard(View(result).subspan(r * Stride(w.streams) + kFlat, Stride(w.streams) - kFlat), "MoE residual");
      }
    } else gpu.Check(residual, "MoE combine norm", w.streams, b, 0);
  }
  if (!gpu.exact) {
    // A mixed gate bank uses separate launches. Compare every restored
    // expert row before weighting can hide an error in either projection.
    auto separate = moe;
    separate.uniform_k[0] = 0;
    for (Batch b : {Batch{1, 1}, Batch{4, 0}, Batch{kVerifyRows, 1, true}, Batch{32, 0, true}}) {
      gpu.Stage(w.normalized, x, b);
      auto project = [&](const Hy4DeviceMoe& bank) {
        gpu.Poison(w.moe_down, {b.rows * kTopK, 0});
        RunHy4LatentMoeTu(bank, gpu.Pass(b));
        return gpu.Get(gpu.Ptr(w.moe_down), b.rows * kTopK * kLatentMoe);
      };
      const auto reference = project(separate);
      const auto actual = project(moe);
      Require(!std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)), "decode gate and up");
    }
    // Short passes must not depend on the fusion of the up and down
    // projections. The FP32 rounding of the product affects about one element
    // in 20000, so compare many independent rows.
    Rows random(kHy4SingleRoundRows - 1);
    std::normal_distribution<float> normal(0, .5f);
    for (auto& row : random) {
      row.resize(kHidden);
      for (auto& v : row) v = normal(rng);
    }
    separate = moe;
    separate.uniform_k[2] = 0;
    for (int rows : {kHy4FlashMinRows, 200, kHy4SingleRoundRows - 1}) {
      const Batch b{rows, 0};
      gpu.Stage(w.normalized, random, b);
      const auto project = [&](const Hy4DeviceMoe& bank) {
        gpu.Poison(w.moe_down, {rows * kTopK, 0});
        RunHy4LatentMoeTu(bank, gpu.Pass(b));
        return gpu.Get(gpu.Ptr(w.moe_down), size_t(rows) * kTopK * kLatentMoe);
      };
      // A bank with mixed up widths also launches every width without fusion.
      auto mixed_up = moe;
      mixed_up.uniform_k[1] = 0;
      const auto reference = project(separate);
      for (const auto& bank : {moe, mixed_up}) {
        const auto actual = project(bank);
        Require(!std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)), "fused up and down");
      }
    }
    // Expert 52 wins on only one input. Its last tile shares the launch
    // with paired tiles but must still use the front-order fallback.
    descriptors[52].down = Upload(mem, cpu.experts[52].down, 1);
    // An active expert of the other width must use its own paired kernel.
    descriptors[119].down = Upload(mem, Quant(rng, kMoeInter, kLatentMoe, k == 4 ? 5 : 4, 1.f / 1024, .125f));
    auto mixed = moe;
    mixed.experts = mem.Put(descriptors);
    mixed.uniform_k[2] = 0;
    constexpr int span = kTopK * kLatentMoe;
    const auto check_tiles = [&](const Hy4DeviceMoe& bank) {
      Vec reference;
      // The decode kernels are an independent reference for the packed tiles.
      const Batch verify{kHy4FlashMinRows, 0, true};
      gpu.Stage(w.normalized, x, verify);
      gpu.Poison(w.moe_down, {verify.rows * kTopK, 0});
      RunHy4LatentMoeTu(bank, gpu.Pass(verify));
      const auto decode = gpu.Get(gpu.Ptr(w.moe_down), x.size() * span);
      const float peak = std::abs(*std::max_element(decode.begin(), decode.end(), [](float a, float b) {
        return std::abs(a) < std::abs(b);
      }));
      Require(peak > 1e-2f, "nonzero expert output");
      for (Batch b : {Batch{kHy4FlashMinRows, 0}, Batch{kHy4SingleRoundRows, 0},
                      Batch{kHy4SingleRoundRows + 1, 0}}) {
        gpu.Stage(w.normalized, x, b);
        gpu.Poison(w.moe_down, {b.rows * kTopK, 0});
        RunHy4LatentMoeTu(bank, gpu.Pass(b));
        routing.Check(gpu, b);
        // Check each expert before the weighted sum can hide a misplaced result.
        const auto* down = gpu.Ptr(w.moe_down);
        if (reference.empty()) {
          reference = gpu.Get(down, x.size() * span);
          Compare("MoE packed and decode routes", reference, decode, 1e-5f * peak, b.rows);
          continue;
        }
        for (int r : {0, 1, b.rows - 1}) {
          const int i = b.Index(r, int(x.size()));
          Compare("MoE paired routes", gpu.Get(down + r * span, span), View(reference).subspan(i * span, span),
                  0, b.rows, r);
        }
      }
    };
    check_tiles(mixed);
    check_tiles(moe);
  }
  // A router that discards NaNs instead of ranking them last cannot fill
  // the final two slots. Keep their unbiased logits finite.
  std::fill(cpu.bias.begin(), cpu.bias.end(), NAN);
  std::fill_n(cpu.bias.begin() + 20, 14, 0.f);
  Routing tail(cpu, x);
  Require(tail.ids[0][14] == 0 && tail.ids[0][15] == 1, "NaN tie fixture");
  moe.correction_bias = mem.Put(cpu.bias);
  for (Batch b : {Batch{1, 0}, Batch{1, 1}, Batch{2, 0}}) {
    gpu.Stage(w.normalized, x, b);
    gpu.Poison(w.route_ids, b);
    gpu.Poison(w.route_weights, b);
    RunHy4LatentMoeTu(moe, gpu.Pass(b));
    tail.Check(gpu, b);
  }
  std::cout << "LatentMoE K" << up_k << "/K" << up_k << "/K" << k << ", latent K" << high << ", shared K6 passed\n";
}

// For head probes use a Walsh input with one unit coefficient per block.
// Only 24 of 3072 input channels contribute after the input transform.
// This keeps an independent CPU check of all 120832 logits per row cheap.
constexpr int kBlocks = kVocab / 128, kGroups64 = kHidden / 64;
using Block = std::array<float, 128>;

Block HeadColumn(const PackedMatrix& q, int block, int channel) {
  constexpr int words = crucible::TileDwords(6);
  Block out;
  const int e = (channel & 1) + ((channel >> 2) & 2);
  for (int c = 0; c < 128; c += 16) {
    const int tile = (8 * block + c / 16) * (kHidden / 16) + channel / 16;
    const auto* t = q.tiles.data() + size_t(tile) * words;
    for (int j = 0; j < 8; ++j) {
      const crucible::LaneWindow<6> w(j * 4 + (channel % 8) / 2);
      uint32_t states[8];
      crucible::LaneStates<6>(t[w.d0], t[(w.d0 + 1) % words], t[(w.d0 + 2) % words], w.shift, states);
      out[c + j] = host::DecodeMul1State(states[e]);
      out[c + j + 8] = host::DecodeMul1State(states[e + 4]);
    }
  }
  return out;
}

void HeadOut(const PackedMatrix& q, int block, float* y) {
  host::HostWht128Norm(y);
  for (int i = 0; i < 128; ++i) y[i] *= host::HalfBitsToF32(q.svh[block * 128 + i]);
}

// The shared rescorer reduces four lane pairs per split, then adds the
// split totals before the output WHT. Its association differs from the
// ordered CPU head. Use both references for the default screen.
Block SplitHeadBlock(const PackedMatrix& q, int block, const _Float16* xh) {
  constexpr int splits = crucible::kHeadScreenSplits;
  constexpr int width = kHidden / splits;
  std::array<std::array<Block, 4>, splits> parts{};
  for (int d = 0; d < kHidden; ++d) {
    if (xh[d] == 0) continue;
    const auto col = HeadColumn(q, block, d);
    auto& sum = parts[d / width][d % 8 / 2];
    for (int i = 0; i < 128; ++i) sum[i] += float(xh[d]) * col[i];
  }
  Block y{};
  for (const auto& p : parts) {
    for (int i = 0; i < 128; ++i) y[i] += (p[0][i] + p[1][i]) + (p[2][i] + p[3][i]);
  }
  HeadOut(q, block, y.data());
  return y;
}

Vec HeadLogits(const PackedMatrix& q, View x, _Float16* xh) {
  std::vector<int> active;
  for (int d = 0; d < kHidden; d += 128) {
    Block u;
    for (int i = 0; i < 128; ++i) u[i] = x[d + i] * host::HalfBitsToF32(q.suh[d + i]);
    host::HostWht128Norm(u.data());
    for (int i = 0; i < 128; ++i) {
      xh[d + i] = _Float16(u[i]);
      if (xh[d + i] == 0) continue;
      Require(std::abs(float(xh[d + i])) == 1, "head unit coefficient");
      active.push_back(d + i);
    }
  }
  Require(active.size() == kHidden / 128, "head active channels");
  Vec result(kVocab);
  for (int b = 0; b < kBlocks; ++b) {
    auto* y = result.data() + b * 128;
    for (int d : active) {
      const auto column = HeadColumn(q, b, d);
      for (int i = 0; i < 128; ++i) y[i] += float(xh[d]) * column[i];
    }
    HeadOut(q, b, y);
  }
  // Cross-check the sparse CPU computation with the full codec on this block.
  Block check;
  host::HostMul1MatVec(q.tiles.data(), q.suh.data(), q.svh.data(), nullptr, x.data(), kHidden, 128, 6, check.data());
  Compare("head CPU reference", View(result).first(128), check, 0);
  return result;
}

void TimeHead(const Device& gpu, const Hy4DeviceLinear& d, const float* x, size_t bytes, View expected) {
  constexpr int n = 21;
  std::array<hipEvent_t, n + 1> event;
  for (auto& e : event) HIP_OK(hipEventCreate(&e));
  const auto dst = gpu.w.logits;
  const auto run = [&] {
    RunHy4DeviceLinearTu(d, x, 1, kHidden, gpu.Ptr(dst), Stride(dst), gpu.Scratch(), false, gpu.stream);
  };
  gpu.Poison(dst, {1, 0});
  run();
  HIP_OK(hipEventRecord(event[0], gpu.stream));
  for (int i = 0; i < n; ++i) {
    run();
    HIP_OK(hipEventRecord(event[i + 1], gpu.stream));
  }
  HIP_OK(hipEventSynchronize(event.back()));
  std::array<float, n> ms;
  for (int i = 0; i < n; ++i) {
    HIP_OK(hipEventElapsedTime(&ms[i], event[i], event[i + 1]));
    Require(ms[i] > 0 && std::isfinite(ms[i]), "head event time");
  }
  for (auto e : event) HIP_OK(hipEventDestroy(e));
  Compare("timed full K6", gpu.Get(gpu.Ptr(dst), kVocab), expected, 1e-4f);
  std::sort(ms.begin(), ms.end());
  const double us = ms[n / 2] * 1000.;
  std::cout << "full K6 C=1 warmup=1 timed=" << n << " median_us=" << us << " trellis_bytes=" << bytes
            << " effective_GB/s=" << bytes / (1000. * us) << '\n';
}

void CheckScaleRejection(const Hy4DeviceLinear& d, const PackedMatrix& q) {
  for (bool input : {true, false}) for (uint16_t bad : {0x7e00, 0x7c00, 0xfc00}) {
    Buffers mem;
    Words bits = input ? q.suh : q.svh;
    bits.back() = bad;
    const auto* corrupt = mem.Put(bits);
    bool rejected = false;
    try {
      crucible::HeadScreenWeights test(d.tiles, reinterpret_cast<const __half*>(input ? corrupt : d.in_scale),
                                       reinterpret_cast<const __half*>(input ? d.out_scale : corrupt),
                                       kHidden, kVocab, 6, 1);
    } catch (const std::domain_error&) {
      rejected = true;
    }
    Require(rejected, "nonfinite head scale accepted");
  }
}

struct Q2 {
  std::vector<uint4> words;
  Words scales;

  void CheckQuant(const PackedMatrix& q, int block, int group) const {
    std::array<Block, 64> values;
    for (int j = 0; j < 64; ++j) {
      values[j] = HeadColumn(q, block, group * 64 + j);
      HeadOut(q, block, values[j].data());
    }
    for (int i = 0; i < 128; ++i) {
      float row[64];
      for (int j = 0; j < 64; ++j) row[j] = values[j][i];
      uint32_t w[4];
      _Float16 s;
      crucible::HeadScreenQuantGroup64Ref(row, w, s);
      const size_t pos = crucible::HeadScreenFrontIndex(block * 128 + i, group, kVocab);
      Require(!std::memcmp(w, &words[pos], sizeof(w)) && std::bit_cast<uint16_t>(s) == scales[pos],
              "head Q2 encoded words and scale");
    }
  }
  // The vector kernel subtracts a 1025.5 offset inside every group. For
  // one signed unit coefficient, one FP32 ulp at this offset is 2^-13.
  // Bound the maximum by the largest row sum of scaled group errors.
  float OffsetBound(const _Float16* xh, int block) const {
    float bound = 0;
    for (int i = 0; i < 128; ++i) {
      float sum = 0;
      for (int g = 0; g < kGroups64; ++g) {
        const auto* x = xh + g * 64;
        if (std::all_of(x, x + 64, [](_Float16 v) { return v == 0; })) continue;
        const size_t pos = crucible::HeadScreenFrontIndex(block * 128 + i, g, kVocab);
        sum += host::HalfBitsToF32(scales[pos]);
      }
      bound = std::max(bound, sum);
    }
    return bound * 0x1p-13f;
  }
  float Maximum(const _Float16* xh, int block, bool wmma) const {
    float best = -INFINITY;
    for (int i = 0; i < 128; ++i) {
      float partial[2]{};
      for (int g = 0; g < kGroups64; ++g) {
        const size_t pos = crucible::HeadScreenFrontIndex(block * 128 + i, g, kVocab);
        const auto w = std::bit_cast<std::array<uint32_t, 4>>(words[pos]);
        const auto scale = std::bit_cast<_Float16>(scales[pos]);
        const auto* x = xh + g * 64;
        const float dot = crucible::HeadScreenDotGroup64Ref(w.data(), scale, x);
        if (wmma) {
          // The Walsh input activates at most one coefficient per group.
          partial[0] += host::RoundF32ToHalf(dot);
        } else {
          // TileVec accumulates even and odd groups in different half-waves.
          // Reproduce its offset correction before multiplying by the scale.
          float sum = 0;
          for (int j = 0; j < 64; j += 2) sum += float(x[j]) + float(x[j + 1]);
          float part = -1025.5f * sum;
          for (int j = 0; j < 32; ++j) {
            const uint32_t bits = w[j / 8] >> (2 * (j % 8));
            part += (1024.f + (bits & 3u)) * float(x[j * 2]) +
                    (1024.f + ((bits >> 16) & 3u)) * float(x[j * 2 + 1]);
          }
          Require(part * float(scale) == dot, "TileVec offset correction");
          partial[g & 1] = std::fma(part, float(scale), partial[g & 1]);
        }
      }
      best = std::max(best, partial[0] + partial[1]);
    }
    return best;
  }
};

// Isolate each 64-channel input group before checking the combined maxima.
// This tests the Q2 encoding and vector dot without cross-group error.
void CheckScreenGroups(const Device& gpu, const Q2& ref, const uint4* words, const __half* scales,
                       const std::vector<_Float16>& xh) {
  Buffers mem;
  auto* maxima = mem.Alloc<float>(kBlocks);
  for (int g = 0; g < kGroups64; ++g) {
    const auto first = xh.begin() + g * 64;
    if (std::all_of(first, first + 64, [](_Float16 x) { return x == 0; })) continue;
    std::vector<_Float16> input(kHidden);
    std::copy_n(first, 64, input.begin() + g * 64);
    auto* device = reinterpret_cast<const __half*>(mem.Put(input));
    crucible::LaunchHeadScreenQ2Coarse(kHidden, words, scales, device, 1, kVocab, maxima, gpu.stream);
    const auto got = gpu.Get(maxima, kBlocks);
    for (int block : {0, kBlocks / 2, kBlocks - 1}) {
      const float expected = ref.Maximum(input.data(), block, false);
      Compare("Q2 group=" + std::to_string(g), View(got).subspan(block, 1), View(&expected, 1),
              ref.OffsetBound(input.data(), block));
    }
  }
}

void CheckArgmaxEdges(const Device& gpu) {
  Buffers mem;
  const std::vector<int> chosen{kBlocks - 1, 7, 2, 3, 22, 8};
  Vec scores(chosen.size() * 128, -1);
  scores[3] = scores[128 + 89] = 2;
  scores[256 + 7] = NAN;
  scores[512 + 9] = INFINITY;
  auto* ids = mem.Alloc<int>(3);
  crucible::LaunchHeadScreenArgmax(mem.Put(scores), mem.Put(chosen), 2, 3, kVocab, ids, gpu.stream);
  Require(gpu.Get(ids, 3) == std::vector<int>{7 * 128 + 89, -1, -1}, "head argmax ties and nonfinite values");
}

void TestScreen(const Device& gpu, const Hy4DeviceLinear& d, const PackedMatrix& q, const float* saved,
                const std::vector<_Float16>& xh, const Rows& logits) {
  CheckScaleRejection(d, q);
  Buffers mem;
  constexpr size_t groups = size_t(kVocab) * kGroups64;
  auto* words = mem.Alloc<uint4>(groups);
  auto* scales = mem.Alloc<__half>(groups);
  auto* input = mem.Alloc<__half>(xh.size());
  const auto* sv = reinterpret_cast<const __half*>(d.out_scale);
  crucible::LaunchBuildHeadScreenQ2(6, d.tiles, sv, kHidden, kVocab, 1, words, scales, gpu.stream);
  const Q2 ref{gpu.Get(words, groups), gpu.Get(reinterpret_cast<uint16_t*>(scales), groups)};
  ref.CheckQuant(q, 0, 0);
  ref.CheckQuant(q, kBlocks / 2, 19);
  ref.CheckQuant(q, kBlocks - 1, kGroups64 - 1);
  CheckScreenGroups(gpu, ref, words, scales, xh);
  crucible::HeadScreenWorkspace ws;
  ws.Init(kHidden, kVocab);
  auto* ids = mem.Alloc<int>(kMaxBatchSlots);
  float max_error = 0;
  int compared = 0;
  for (int n = 1; n <= kMaxBatchSlots; ++n) {
    const int top = ScreenBlocks({.top_k = n <= 2 ? 1 : 8, .rows = n});
    Require(top == (n <= 2 ? 32 : 64), "screen width");
    HIP_OK(hipMemsetAsync(ws.maxima, 0xff, n * kBlocks * sizeof(float), gpu.stream));
    HIP_OK(hipMemsetAsync(ws.chosen, 0xff, n * top * sizeof(int), gpu.stream));
    HIP_OK(hipMemsetAsync(ws.rescored, 0xff, n * top * 128 * sizeof(float), gpu.stream));
    crucible::LaunchHeadScreenLinIn(saved, reinterpret_cast<const __half*>(d.in_scale), input, kHidden, n, gpu.stream);
    crucible::LaunchHeadScreenQ2Coarse(kHidden, words, scales, input, n, kVocab, ws.maxima, gpu.stream);
    crucible::LaunchHeadScreenSelectTopB(ws.maxima, kBlocks, top, n, ws.chosen, gpu.stream);
    crucible::LaunchHeadScreenSparseRescore(6, kHidden, d.tiles, sv, input, ws.chosen, top, n, kVocab,
                                            ws.partial, ws.done, ws.rescored, gpu.stream);
    crucible::LaunchHeadScreenArgmax(ws.rescored, ws.chosen, top, n, kVocab, ids, gpu.stream);
    const auto bits = gpu.Get(reinterpret_cast<const uint16_t*>(input), n * kHidden);
    for (int i = 0; i < n * kHidden; ++i)
      Require(host::HalfBitsToF32(bits[i]) == float(xh[i]), "screen transform differs from CPU");
    const auto maxima = gpu.Get(ws.maxima, n * kBlocks);
    const auto chosen = gpu.Get(ws.chosen, n * top);
    const auto rescored = gpu.Get(ws.rescored, n * top * 128);
    const auto winners = gpu.Get(ids, n);
    Require(gpu.Get(ws.done, n * top) == std::vector<unsigned>(n * top), "rescore counter reset");
    for (int r = 0; r < n; ++r) {
      // The split dot2 path is not the ordered CPU matvec. Require the
      // same bits when the same selected blocks run without other rows.
      crucible::LaunchHeadScreenSparseRescore(6, kHidden, d.tiles, sv, input + r * kHidden, ws.chosen + r * top,
                                              top, 1, kVocab, ws.partial, ws.done, ws.rescored, gpu.stream);
      Compare("K6 singleton vs batched rescore", gpu.Get(ws.rescored, top * 128),
              View(rescored).subspan(r * top * 128, top * 128), 0, n, r);
      const auto* m = maxima.data() + r * kBlocks;
      for (int b = 0; b < kBlocks; ++b) Require(std::isfinite(m[b]), "nonfinite Q2 maximum");
      for (int b : {0, kBlocks / 2, kBlocks - 1}) {
        const float expected = ref.Maximum(xh.data() + r * kHidden, b, n >= 3);
        const float offset = n < 3 ? ref.OffsetBound(xh.data() + r * kHidden, b) : 0;
        Compare("Q2 maximum block=" + std::to_string(b), View(m + b, 1), View(&expected, 1), offset + 1e-6f, n, r);
      }
      std::vector<int> order(kBlocks);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + top, order.end(),
                        [&](int a, int b) { return crucible::HeadScreenBlockBefore(m[a], a, m[b], b); });
      int winner = -1;
      float best = -INFINITY;
      for (int j = 0; j < top; ++j) {
        const int slot = r * top + j, start = order[j] * 128;
        Require(chosen[slot] == order[j], "Q2 chosen block");
        const auto actual = View(rescored).subspan(slot * 128, 128);
        const auto split = SplitHeadBlock(q, order[j], xh.data() + r * kHidden);
        Compare("K6 four-split rescore", actual, split, 1e-6f, n, r);
        Compare("K6 rescore vs ordered head", actual, View(logits[r]).subspan(start, 128), 1e-6f, n, r);
        compared += 128;
        for (int i = 0; i < 128; ++i) max_error = std::max(max_error, std::abs(actual[i] - logits[r][start + i]));
        for (int token = start; token < start + 128; ++token) {
          const float score = logits[r][token];
          if (score > best || (score == best && token < winner)) { best = score; winner = token; }
        }
      }
      Require(winners[r] == winner, "Q2 argmax");
    }
  }
  std::cout << "K6 rescore vs CPU: n=" << compared << " max_abs=" << max_error << '\n';
  CheckArgmaxEdges(gpu);
  std::cout << "Q2 encoding, coarse scores, top blocks, K6 rescore and argmax passed\n";
}

void TestHead(const Device& gpu) {
  Buffers mem;
  std::mt19937 rng(643);
  const auto matrix = Quant(rng, kHidden, kVocab, 6, 1, 1.f / 64);
  const auto& q = *matrix.packed;
  const auto head = Upload(mem, matrix);
  Require(head.front_s == 1, "head front order");
  const Batch prompt{67, 0};
  const std::array<int, kMaxBatchSlots> ids{66, 3, 17, 9, 0, 51, 22, 9, 46, 1, 11, 35, 16, 43, 58, 64};
  Rows bank, inputs;
  for (int i = 0; i < prompt.rows; ++i) bank.push_back(Basis(i));
  for (int id : ids) inputs.push_back(bank[prompt.Index(id, int(bank.size()))]);
  gpu.Stage(gpu.w.normalized, bank, prompt);
  const size_t count = ids.size() * kHidden;
  float* saved = mem.Alloc(count + 64);
  HIP_OK(hipMemsetAsync(saved, 0xff, (count + 64) * sizeof(float), gpu.stream));
  RunHy4GatherHeadTu(mem.Put(ids), int(ids.size()), saved, gpu.Pass(prompt));
  Compare("packed gather", gpu.Get(saved, count), Flat(inputs), 0);
  CheckGuard(gpu.Get(saved + count, 64), "gather extent");
  Rows logits;
  std::vector<_Float16> xh(count);
  for (size_t i = 0; i < inputs.size(); ++i) logits.push_back(HeadLogits(q, inputs[i], xh.data() + i * kHidden));
  const auto dst = gpu.w.logits;
  for (int n : {1, kMaxBatchSlots}) {
    gpu.Poison(dst, {n, 0});
    RunHy4DeviceLinearTu(head, saved, n, kHidden, gpu.Ptr(dst), Stride(dst), gpu.Scratch(), gpu.exact, gpu.stream);
    const auto values = gpu.Get(gpu.Ptr(dst), n * Stride(dst));
    for (int r = 0; r < n; ++r) {
      const auto row = View(values).subspan(r * Stride(dst), Stride(dst));
      Compare("full K6", row.first(kVocab), logits[r], gpu.exact ? 0 : 1e-4f, n, r);
      CheckGuard(row.subspan(kVocab), "logits extent");
    }
  }
  std::cout << "packed gather and full 3072x120832 K6 head passed\n";
  if (gpu.exact) {
    Require(!crucible::HeadScreenFromEnv() && !ScreenBlocks({.exact_mode = true}), "exact screen bypass");
    return;
  }
  TimeHead(gpu, head, saved, q.tiles.size() * sizeof(uint32_t), logits.front());
  TestScreen(gpu, head, q, saved, xh, logits);
}

// An optional standalone draft provides real, independently quantized K3..K8
// trellises. Check the full manifest before picking the smallest of each K.
void TestDraftPack(const Device& gpu, const std::filesystem::path& path) {
  st::Checkpoint ck(path.has_parent_path() ? path.parent_path().string() : ".", st::Checkpoint::Unindexed{});
  ck.AddFile(path.filename().string());
  std::array<std::string, kMaxExl3K + 1> sample;
  size_t count = 0;
  WeightSchema([&](const TensorSpec& spec) {
    const auto& info = ck.Info(spec.name);
    const int k = CheckPackTensor(spec, info);
    ++count;
    if (!k) return;
    auto& best = sample.at(k);
    if (best.empty() || info.end - info.begin < ck.Info(best).end - ck.Info(best).begin) best = spec.name;
  }).Draft();
  Require(count == ck.IndexMap().size(), "unexpected draft pack entries");
  std::mt19937 rng(417);
  for (int k = kMinExl3K; k <= kMaxExl3K; ++k) {
    const auto& name = sample[k];
    Require(!name.empty(), "draft does not cover every width");
    const auto& shape = ck.Info(name).shape;
    const int in = int(shape[0]) * 16;
    const int out = name.ends_with("kv_a_proj_with_mqa.trellis") ? kKvLora + kRope : int(shape[1]) * 16;
    auto cpu = LoadProjection(ck, name.substr(0, name.size() - std::string_view(".trellis").size()), in, out);
    Buffers mem;
    auto w = Upload(mem, cpu);
    const Vec input = Data(rng, in, .03125f);
    const auto expected = cpu(input);
    for (int n : {1, 8, 64}) {
      const auto rows = mem.Put(Flat(Rows(n, input)));
      auto* result = mem.Alloc(size_t(n) * out);
      RunHy4DeviceLinearTu(w, rows, n, in, result, out, gpu.Scratch(), gpu.exact, gpu.stream);
      const auto actual = gpu.Get(result, size_t(n) * out);
      for (int r = 0; r < n; ++r) Compare(name, View(actual).subspan(r * out, out), expected, gpu.exact ? 0 : 1e-4f, n, r);
    }
    std::cout << "Draft K=" << k << " [" << out << ',' << in << "] rows=1,8,64 passed\n";
  }
}
}  // namespace

int main(int argc, char** argv) try {
  crucible::ValidateNumericsSwitches();
  hipDeviceProp_t properties{};
  HIP_OK(hipGetDeviceProperties(&properties, 0));
  Require(std::string_view(properties.gcnArchName).starts_with("gfx1151"), "gfx1151");
  std::cout << std::unitbuf << properties.gcnArchName << ' ' << crucible::NumericsModeText() << '\n';
  Device gpu;
  if (argc == 2) {
    TestDraftPack(gpu, argv[1]);
    return 0;
  }
  Require(argc == 1, "usage: slice1_parity [mtp.safetensors]");
  int failures = 0;
  const auto test = [&](auto check) {
    try {
      check();
    } catch (const std::runtime_error& e) {
      HIP_OK(hipStreamSynchronize(gpu.stream));
      std::cerr << "slice1_parity: " << e.what() << '\n';
      ++failures;
    }
  };
  TestLinearGuards(gpu);
  test([&] { TestRouterCancellation(gpu); });
  test([&] { TestLinear(gpu); });
  if (!gpu.exact) test([&] { TestDenseTiles(gpu); });
  for (bool head : {false, true}) test([&] { TestIhc(gpu, head); });
  test([&] { TestFusedMixBits(gpu); });
  test([&] { TestEmbed(gpu); });
  test([&] { TestHead(gpu); });
  test([&] { TestEngram(gpu); });
  for (int k : {5, 6}) test([&] { TestDense(gpu, k); });
  for (auto [k, up_k] : {std::pair{4, 4}, {5, 4}, {3, 3}, {4, 35}}) test([&] { TestMoe(gpu, k, up_k); });
  HIP_OK(hipStreamSynchronize(gpu.stream));
  if (failures) return 1;
  std::cout << "slice1 parity passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << "slice1_parity: " << e.what() << '\n';
  return 1;
}
