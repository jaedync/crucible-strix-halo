// Synthetic production-width tests. Only the W1 TU launches kernels. The host
// oracle expands K and V independently of the absorbed and tiled implementations.
#include <hip/hip_runtime.h>

#include "../../engine/model/hy4flash/arena_plan.h"
#include "../../engine/model/hy4flash/compressed_indexer.h"
#include "../../engine/model/hy4flash/decode_graph.h"
#include "../../engine/model/hy4flash/hy4flash_tu_api.h"

#include <bit>
#include <cstring>
#include <iostream>

namespace {
using namespace crucible::hy4flash;
namespace codec = crucible::exl3_host;
constexpr int kKv = kKvLora + kRope, kExpanded = kNope + kVHead;
using Bytes = std::vector<uint8_t>;
using Words = std::vector<uint16_t>;
using Ids = std::vector<int32_t>;

void Check(hipError_t rc) {
  if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

template <class T> void Same(const std::string& name, const std::vector<T>& got, const std::vector<T>& ref) {
  Require(got.size() == ref.size(), name + " size");
  if (!std::memcmp(got.data(), ref.data(), got.size() * sizeof(T))) return;
  size_t i = 0;
  while (!std::memcmp(&got[i], &ref[i], sizeof(T))) ++i;
  if constexpr (std::is_same_v<T, float>)
    std::cerr << name << " at " << i << ": " << std::hexfloat << got[i] << " vs " << ref[i] << std::defaultfloat << '\n';
  throw std::runtime_error(name + "[" + std::to_string(i) + "]: " + std::to_string(got[i]) +
                           " != " + std::to_string(ref[i]));
}

void Near(const std::string& name, View got, View ref, float tolerance = 3e-5f) {
  Require(got.size() == ref.size(), name + " size");
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::isfinite(ref[i]) && std::abs(got[i] - ref[i]) <= tolerance * (1 + std::abs(ref[i]))) continue;
    throw std::runtime_error(name + "[" + std::to_string(i) + "]: " + std::to_string(got[i]) +
                             " expected " + std::to_string(ref[i]));
  }
}

// Synchronous host transfers stay outside capture. The tests use a non-default
// blocking stream and synchronize it before each download.
struct Device {
  std::vector<void*> buffers;
  hipStream_t stream{};
  Device() { Check(hipStreamCreate(&stream)); }
  Device(const Device&) = delete;
  ~Device() {
    for (void* p : buffers) if (hipFree(p) != hipSuccess) std::abort();
    if (hipStreamDestroy(stream) != hipSuccess) std::abort();
  }
  template <class T> T* Alloc(size_t n, bool clear = false) {
    T* p = nullptr;
    Check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    buffers.push_back(p);
    if (clear) Check(hipMemset(p, 0, n * sizeof(T)));
    return p;
  }
  template <class V> auto Put(const V& v) {
    auto* p = Alloc<typename V::value_type>(v.size());
    Upload(p, v);
    return p;
  }
  static void Upload(void* dst, const auto& v) {
    Check(hipMemcpy(dst, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice));
  }
  template <class T> std::vector<T> Get(const T* p, size_t n) const {
    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream));
    std::vector<T> out(n);
    Check(hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return out;
  }
};

const double* Frequencies(Device& device, double theta) {
  std::array<double, kRope / 2> inv{};
  for (int i = 0; i < kRope / 2; ++i) inv[i] = std::pow(theta, -2. * i / kRope);
  return device.Put(inv);
}

// Recompose three independently rotated vectors as in the HF frequency slices.
void RotateAxes(std::span<float> tail, Hy4Axes axes, double theta) {
  Vec height(tail.begin(), tail.end()), width = height;
  Rotate(tail, axes.time, theta);
  Rotate(height, axes.height, theta);
  Rotate(width, axes.width, theta);
  for (int i = 0; i < 10; ++i) {
    std::copy_n(height.begin() + 6 * i + 2, 2, tail.begin() + 6 * i + 2);
    std::copy_n(width.begin() + 6 * i + 4, 2, tail.begin() + 6 * i + 4);
  }
}

// Phase 1 evaluates the unreduced angle. Keep that independent check, and
// compare bits against a second CPU oracle with the specified FP64 reduction.
void CheckReducedRotation(View input, View output, Hy4Axes axes, double theta) {
  constexpr double period = 0x1.921fb54442d18p+2;
  const int planes[] = {axes.time, axes.height, axes.width};
  for (int pair = 0; pair < kRope / 2; ++pair) {
    const int pos = planes[pair < 30 ? pair % 3 : 0];
    const double raw = pos * std::pow(theta, -2. * pair / kRope);
    const double phase = raw - std::nearbyint(raw / period) * period;
    const float c = float(std::cos(phase)), s = float(std::sin(phase));
    for (int h = 0; h < kIdxHeads; ++h) {
      const int d = (h + 1) * kIdxDim - kRope + 2 * pair;
      const float a = input[d], b = input[d + 1];
      const float ref[] = {a * c - b * s, a * s + b * c};
      if (std::memcmp(ref, output.data() + d, sizeof(ref)))
        throw std::runtime_error("FP64-reduced M-RoPE mismatch at pair " + std::to_string(pair) +
                                 " position " + std::to_string(pos));
    }
  }
}

void TestMRope() {
  Device d;
  constexpr int heads = kIdxHeads, stride = heads * kIdxDim + 64;
  for (double theta : {1e7, 1e4}) {
    const double* inv = Frequencies(d, theta);
    for (int pos : {0, 1, 511, 512, 131072, kMaxContext - 1}) {
      const int rows = pos == 131072 ? kMaxPrefillRows : 1;
      Vec x(rows * stride);
      for (int i = 0; i < int(x.size()); ++i) x[i] = (i % 59 - 29) / 32.f;
      const auto* first = d.Put(std::array{pos});
      for (bool image : {false, true}) {
        std::vector<Hy4Axes> axes(rows);
        Vec expected = x;
        auto* data = d.Put(x);
        for (int r = 0; r < rows; ++r) {
          axes[r] = {pos + r, 109 + r, 503 + 7 * r};
          for (int h = 0; h < heads; ++h) {
            auto tail = std::span(expected).subspan(r * stride + (h + 1) * kIdxDim - kRope, kRope);
            if (image) RotateAxes(tail, axes[r], theta);
            else Rotate(tail, pos + r, theta);
          }
        }
        RunHy4MRopeTu(data, rows, heads, kIdxDim, stride, inv, first, image ? d.Put(axes) : nullptr, d.stream);
        const auto got = d.Get(data, x.size());
        for (int r = 0; r < rows; ++r) {
          const auto coords = image ? axes[r] : Hy4Axes{pos + r, pos + r, pos + r};
          CheckReducedRotation(View(x).subspan(r * stride, stride), View(got).subspan(r * stride, stride), coords, theta);
        }
        for (size_t i = 0; i < got.size(); ++i) {
          const bool rotated = i % stride < heads * kIdxDim && i % stride % kIdxDim >= kIdxDim - kRope;
          if (!(std::abs(got[i] - expected[i]) <= (rotated ? 1e-6f : 0.f)))
            throw std::runtime_error("M-RoPE at position " + std::to_string(pos) + " element " + std::to_string(i));
        }
      }
    }
  }
}

int Stride(Hy4Region r) { return int(r.stride_bytes / sizeof(float)); }

// Allocate the frozen workspace and slot layouts, not compact test strides.
// Each installed plane has a contiguous backing store. In shuffled runs the
// GPU must follow both the page permutation and the encoded segment ID.
struct Fixture {
  Device d;
  Hy4Pass p;
  const Hy4WorkspaceLayout& w = p.workspace.layout;
  Hy4FlashKvSegTables tables{};
  Hy4FlashKvSegTables* device_tables;
  int32_t* positions;
  Hy4RotaryState* rotary;
  Hy4Axes* axes;
  int pages, segment;
  Ids physical;
  bool shuffled;

  Fixture(int capacity, int slots, int page_count, bool shuffle = true, Hy4KvTier tier = Hy4KvTier::kBf16)
      : pages(page_count), physical(pages * slots), shuffled(shuffle) {
    Hy4ArenaRequest request;
    request.prefill_rows = capacity;
    request.slots = slots;
    request.context_tokens = std::min(kMaxContext, pages * 64);
    request.kv_tier = tier;
    request.exact_mode = crucible::NumericsExact();
    request.vision_bytes = 0;
    const auto plan = PlanArena(request);
    Require(plan.fits() && plan.geometry.tier == tier, "arena plan");
    p.exact_mode = request.exact_mode;
    p.paging = plan.geometry;
    p.workspace = {d.Alloc<uint8_t>(plan.workspace.total_bytes), plan.workspace};
    p.stream = d.stream;
    device_tables = d.Alloc<Hy4FlashKvSegTables>(1, true);
    positions = d.Alloc<int32_t>(slots, true);
    axes = d.Alloc<Hy4Axes>(w.rows);
    rotary = At<Hy4RotaryState>(w.rotary);
    segment = shuffled ? 4 : 1024;
    while (int(physical.size()) > segment * 256) segment *= 2;
    Ids ids(physical.size());
    Require(std::has_single_bit(physical.size()), "power-of-two fixture pages");
    for (int i = 0; i < int(ids.size()); ++i) {
      physical[i] = shuffled ? ((i * 5) ^ 8) & int(ids.size() - 1) : i;
      ids[i] = shuffled && physical[i] == 0 ? Hy4FlashOverflowGpuPageId(0)
                                            : EncodeHy4FlashGpuPageId(physical[i], segment);
      Require(ids[i] >= 0, "encoded page ID");
    }
    auto* storage = d.Alloc<uint8_t>(slots * plan.slot.bytes, true);
    auto* rollback = d.Alloc<Hy4VerifyRollbackSpec>(slots, true);
    for (int s = 0; s < slots; ++s) {
      auto& slot = p.batch.slot[s];
      auto* base = storage + s * plan.slot.bytes;
      slot.pos_dev = positions + s;
      slot.tables = device_tables;
      slot.tails = reinterpret_cast<Hy4GroupTail*>(base + plan.slot.tails);
      slot.swa = reinterpret_cast<Hy4KvRow*>(base + plan.slot.swa);
      slot.draft_indices = reinterpret_cast<int32_t*>(base + plan.slot.indices);
      slot.rollback = rollback + s;
      auto* map = reinterpret_cast<int32_t*>(base + plan.slot.page_ids);
      d.Upload(map, std::span(ids).subspan(s * pages, pages));
      slot.page_ids = map;
    }
    Check(hipMemset(At<int>(w.verify_groups), 0xa5, w.verify_groups.bytes));
  }

  template <class T = float> T* At(Hy4Region region) const {
    return reinterpret_cast<T*>(p.workspace.base + region.offset);
  }
  template <class T = float> std::vector<T> Read(Hy4Region r, int width, int row = 0, int count = 1) const {
    static_assert(sizeof(T) == 4);
    auto data = d.Get(At<T>(r) + row * Stride(r), count * Stride(r));
    if (width != Stride(r)) {
      for (int i = 1; i < count; ++i) std::memmove(&data[i * width], &data[i * Stride(r)], width * sizeof(T));
      data.resize(count * width);
    }
    return data;
  }
  void Batch(Ids starts, Ids counts, bool verify = false) {
    auto& b = p.batch;
    b.slots = int(starts.size());
    b.rows = 0;
    p.verify = verify;
    p.index_limit = 1;
    for (int s = 0; s < b.slots; ++s) {
      b.row_off[s] = b.rows;
      b.row_count[s] = counts.at(s);
      if (b.slots > 1) std::fill_n(b.row_slot + b.rows, counts[s], s);
      b.rows += counts[s];
      const unsigned groups = (starts[s] + counts[s] + kGroup - 1) / kGroup;
      p.index_limit = std::max(p.index_limit, int(std::bit_ceil(groups)));
    }
    Require(b.rows <= w.rows, "workspace capacity");
    d.Upload(positions, starts);
  }
  uint8_t* Plane(int source, bool index) {
    auto* table = index ? tables.index[source] : tables.kv[source];
    size_t bytes = index ? p.paging.IndexPageBytes() : p.paging.KvPageBytes();
    auto* base = d.Alloc<uint8_t>(physical.size() * bytes, true);
    for (size_t i = 0; i < physical.size(); i += segment) table[i / segment] = base + bytes * i;
    if (shuffled) table[kHy4FlashKvOverflowSeg] = base;
    Check(hipMemcpy(device_tables, &tables, sizeof(tables), hipMemcpyHostToDevice));
    return base;
  }
  size_t KvOffset(int token, int s = 0) const {
    return p.paging.KvOffset(physical.at(s * pages + token / 64), token % 64);
  }
  size_t KeyOffset(int g) const { return p.paging.IndexKeyOffset(physical.at(g / 16), g % 16); }
  size_t ScaleOffset(int g) const { return p.paging.IndexScaleOffset(physical.at(g / 16), g % 16); }
};

Words Bf16(View v) {
  Words bits(v.size());
  std::transform(v.begin(), v.end(), bits.begin(), codec::F32ToBf16Bits);
  return bits;
}

// Decode E4M3FN arithmetically. Use adjacent representable values and the
// even-code tie rule instead of the device codec's FP32 bit manipulations.
float Fp8(uint8_t bits) {
  const int e = (bits >> 3) & 15, m = bits & 7;
  Require((bits & 127) != 127, "FP8 NaN");
  const float mag = std::ldexp(float(e ? 8 + m : m), e ? e - 10 : -9);
  return bits & 128 ? -mag : mag;
}
uint8_t EncodeFp8(float x) {
  static const auto table = [] {
    std::array<float, 127> t{};
    for (int i = 0; i < 127; ++i) t[i] = Fp8(i);
    return t;
  }();
  const float a = std::abs(x);
  int i = int(std::lower_bound(table.begin(), table.end(), a) - table.begin());
  Require(i < 127, "FP8 range");
  if (i && (table[i] - a > a - table[i - 1] || (table[i] - a == a - table[i - 1] && i % 2))) --i;
  return uint8_t(i | (std::signbit(x) ? 128 : 0));
}

void Compact(View values, uint8_t* codes, uint8_t* scales, bool q8 = false) {
  for (size_t i = 0; i < values.size(); i += 32) {
    float peak = 0;
    for (float v : values.subspan(i, 32)) peak = std::max(peak, std::abs(v));
    int e = peak == 0 ? -126 : int(std::ceil(std::log2(double(peak) / (q8 ? 127 : 448))));
    scales[i / 32] = uint8_t(e + 127);
    for (size_t j = i; j < i + 32; ++j) {
      const float v = std::ldexp(values[j], -e);
      codes[j] = q8 ? uint8_t(int(std::nearbyint(v))) : EncodeFp8(v);
    }
  }
}

Vec Unpack(const uint8_t* codes, const uint8_t* scales, int n, bool q8 = false) {
  Vec values(n);
  for (int i = 0; i < n; ++i) {
    const float v = q8 ? float(std::bit_cast<int8_t>(codes[i])) : Fp8(codes[i]);
    values[i] = std::ldexp(v, int(scales[i / 32]) - 127);
    Require(std::isfinite(values[i]) && codec::Bf16BitsToF32(codec::F32ToBf16Bits(values[i])) == values[i],
            "compact dequantization must be exact in BF16");
  }
  return values;
}

Hy4DeviceLinear Dense(Device& d, const Matrix& m) {
  Hy4DeviceLinear w{m.in, m.out, m.out};
  w.weight_f32 = d.Put(m.data);
  return w;
}

struct Indexer {
  Device d;
  CompressedIndexer cpu;
  Hy4DeviceIndexer gpu;
  const double* inv = Frequencies(d, 1e7);
  Indexer() {
    const auto matrix = [](int in, int out) { return Matrix{in, out, Vec(in * out), {}}; };
    cpu.query = matrix(kQLora, kIdxHeads * kIdxDim);
    cpu.token_key = matrix(kHidden, kIdxDim);
    cpu.head_weight = matrix(kHidden, kIdxHeads);
    cpu.key_gate = matrix(kIdxDim, kIdxDim);
    cpu.key_value = matrix(kIdxDim, kIdxDim);
    cpu.ape.assign(kGroup, Vec(kIdxDim));
    for (int h = 0; h < kIdxHeads; ++h) {
      cpu.query.data[(h * kIdxDim + h) * kQLora] = 4;
      cpu.head_weight.data[h * kHidden] = h == 1 ? -1.f : h == 0 ? 1.f : (h % 3 + 1) / 16.f;
      for (int i = 64; i < kIdxDim; ++i) cpu.query.data[(h * kIdxDim + i) * kQLora + 1] = (i % 11 - 5) / 8.f;
    }
    Vec ape;
    for (int i = 0; i < kIdxDim; ++i) {
      cpu.token_key.data[i * kHidden + i + 1] = (i % 7 + 1) / 4.f;
      cpu.token_norm.push_back((i % 3 + 2) / 4.f);
      cpu.key_norm.push_back((i % 5 + 2) / 4.f);
      cpu.key_gate.data[i * kIdxDim + (i + 13) % kIdxDim] = -.5f;
      cpu.key_value.data[i * kIdxDim + (i * 9) % kIdxDim] = .75f;
      for (int j = 0; j < kGroup; ++j) cpu.ape[j][i] = ((j + i) % 9 - 4) / 4.f;
    }
    for (const auto& row : cpu.ape) ape.insert(ape.end(), row.begin(), row.end());
    gpu = {Dense(d, cpu.query), Dense(d, cpu.token_key), Dense(d, cpu.head_weight),
           Dense(d, cpu.key_value), Dense(d, cpu.key_gate), d.Put(Bf16(cpu.token_norm)),
           d.Put(cpu.key_norm), d.Put(ape)};
  }
};

Vec Input(int pos) {
  Vec x(kHidden);
  for (int i = 1; i < kHidden; ++i) x[i] = ((i * 17 + pos * 13) % 61 - 30) / 32.f;
  x[0] = 1;
  return x;
}

void IndexInputs(Fixture& f, int first, bool rotated) {
  Vec x(f.p.batch.rows * Stride(f.w.normalized)), q(f.p.batch.rows * Stride(f.w.q_latent));
  for (int r = 0; r < f.p.batch.rows; ++r) {
    const auto row = Input(first + r);
    std::copy(row.begin(), row.end(), x.begin() + r * Stride(f.w.normalized));
    q[r * Stride(f.w.q_latent)] = 1;
    q[r * Stride(f.w.q_latent) + 1] = rotated ? .75f : 0;
  }
  f.d.Upload(f.At(f.w.normalized), x);
  f.d.Upload(f.At(f.w.q_latent), q);
}

Ids Selected(View scores, int pos) {
  auto tokens = SelectGroups(scores, pos);
  Ids groups;
  for (size_t i = 0; i < tokens.size(); i += kGroup) groups.push_back(tokens[i] / kGroup);
  std::sort(groups.begin(), groups.end());
  groups.resize(kGroups, -1);
  return groups;
}

Hy4Axes Image(int token) {
  if (token < 3) return {81, 17 + token, 49 - token};
  const int time = token + 105;
  return {time, time, time};
}

Vec IndexChunks(const Indexer& model, Ids chunks, bool compact) {
  Fixture f(16, 1, 1, true, compact ? Hy4KvTier::kFp8Latent : Hy4KvTier::kBf16);
  const int src = kSparseLayers - 1;
  auto* keys = f.Plane(src, true);
  auto& slot = f.p.batch.slot[0];
  slot.rotary = f.rotary;
  int first = 0;
  Rows tail;
  Vec output;
  for (int count : chunks) {
    f.Batch({first}, {count});
    f.p.index_limit = 1024;  // Force projection even when all prior groups fit.
    IndexInputs(f, first, true);
    std::vector<Hy4Axes> axes;
    for (int r = 0; r < count; ++r) axes.push_back(Image(first + r));
    f.d.Upload(f.axes, axes);
    f.p.axes = first < 3 ? f.axes : nullptr;
    f.d.Upload(f.rotary, std::array{Hy4RotaryState{Image(first - first % kGroup), Image(first).time}});
    RunHy4CompressedIndexerTu(model.gpu, src, model.inv, f.p);
    const auto groups = f.Read<int>(f.w.index_groups, kGroups, 0, count);
    Vec q(kQLora);
    q[0] = 1;
    q[1] = .75f;
    auto query = model.cpu.query(q);
    for (int h = 0; h < kIdxHeads; ++h)
      RotateAxes(std::span(query).subspan((h + 1) * kIdxDim - kRope, kRope), axes.back(), 1e7);
    Near("index query M-RoPE", f.Read(f.w.index_q, kIdxHeads * kIdxDim, count - 1), query, f.p.exact_mode ? 0.f : 3e-5f);
    for (int r = 0; r < count; ++r) {
      int pos = first + r;
      Same("own and padding", Ids(groups.begin() + r * kGroups, groups.begin() + (r + 1) * kGroups),
           Selected(Vec(pos / kGroup), pos));
      tail.push_back(Norm(model.cpu.token_key(Input(pos)), model.cpu.token_norm));
      if (tail.size() != kGroup) continue;
      auto ref = model.cpu.Compress(tail, 0, kRope);
      RotateAxes(std::span(ref).last(kRope), Image(pos - 3), 1e7);
      const int g = pos / kGroup;
      const auto* key = keys + f.KeyOffset(g);
      if (compact) {
        auto codes = f.d.Get(key, kIdxDim);
        auto scales = f.d.Get(keys + f.ScaleOffset(g), kIdxDim / 32);
        Bytes expected(kIdxDim), exponents(kIdxDim / 32);
        Compact(ref, expected.data(), exponents.data());
        Same("index scales", scales, exponents);
        Same("compact index", codes, expected);
        Unpack(codes.data(), scales.data(), kIdxDim);
      } else {
        auto got = f.d.Get(reinterpret_cast<const float*>(key), kIdxDim);
        Near("group-start M-RoPE", got, ref);
        output.insert(output.end(), got.begin(), got.end());
      }
      tail.clear();
    }
    Vec expected(3 * kIdxDim);
    for (size_t i = 0; i < tail.size(); ++i) std::copy(tail[i].begin(), tail[i].end(), expected.begin() + i * kIdxDim);
    const auto saved_tail = f.d.Get(&slot.tails[src][0][0], expected.size());
    if (f.p.exact_mode) Same("unfinished tail", saved_tail, expected);
    else Near("unfinished tail", saved_tail, expected);
    first += count;
    Ids expanded(kIdxTokens, -1);
    std::iota(expanded.begin(), expanded.begin() + first, 0);
    Same("committed draft indices", f.d.Get(slot.draft_indices + 4 * kIdxTokens, kIdxTokens), expanded);
  }
  Require(first == 16, "all index tokens");
  return output;
}

void TestIndexChunks(const Indexer& model) {
  auto baseline = IndexChunks(model, Ids(16, 1), false);
  for (auto chunks : {Ids{1, 15}, Ids{2, 14}, Ids{3, 13}, Ids{6, 6, 4}, Ids{8, 8}, Ids{16}}) {
    auto got = IndexChunks(model, chunks, false);
    if (crucible::NumericsExact()) Same("decode vs prefill pool", got, baseline);
    else Near("decode vs prefill pool", got, baseline);
  }
  if (!crucible::NumericsExact()) IndexChunks(model, {3, 13}, true);
}

struct Event {
  hipEvent_t handle{};
  Event() { Check(hipEventCreate(&handle)); }
  Event(const Event&) = delete;
  ~Event() { if (hipEventDestroy(handle) != hipSuccess) std::abort(); }
};

// Time the whole public call. Count only the FP32 key payload in the numerator,
// not query projection, radix scratch or page tables. This is not a pass gate.
void TimeMillion(const Indexer& model, int src, const Hy4Pass& p) {
  auto run = [&] { RunHy4CompressedIndexerTu(model.gpu, src, model.inv, p); };
  Event begin, end;
  std::array<float, 20> us;
  for (int i = 0; i < 3; ++i) run();
  for (float& sample : us) {
    Check(hipEventRecord(begin.handle, p.stream));
    run();
    Check(hipEventRecord(end.handle, p.stream));
    Check(hipEventSynchronize(end.handle));
    float ms = 0;
    Check(hipEventElapsedTime(&ms, begin.handle, end.handle));
    sample = ms * 1000;
  }
  std::sort(us.begin(), us.end());
  const double median = (us[9] + us[10]) * .5;
  constexpr size_t bytes = (kMaxContext / kGroup - 1) * kIdxDim * sizeof(float);
  std::cout << "1M indexer FP32 keys, median of 20: " << median << " us, "
            << bytes / (median * 1000) << " effective GB/s" << std::endl;
}

// Scores repeat across every streaming window and split. Only 491 groups
// have finite scores in the exceptional case. A selector that drops -inf
// or aliases it with NaN must choose the wrong IDs or underfill the result.
void TestRadix(const Indexer& model, int own, int rows, bool exceptional, bool compact = false) {
  const int first = own == kMaxContext / kGroup - 1 ? kMaxContext - 1 : own * kGroup;
  const int pages = std::bit_ceil(unsigned((first + rows + 63) / 64));
  Fixture f(rows, 1, pages, true, compact ? Hy4KvTier::kFp8Latent : Hy4KvTier::kBf16);
  const bool verify = rows == kVerifyRows;
  f.Batch({first}, {rows}, verify);
  IndexInputs(f, first, false);
  Vec latent(kQLora);
  latent[0] = 1;
  const auto q = model.cpu.query(latent), weights = model.cpu.head_weight(Input(first));
  std::array<Vec, 67> keys;
  Vec levels;
  for (int i = 0; i < int(keys.size()); ++i) {
    auto& key = keys[i];
    key.resize(kIdxDim);
    key[0] = 64 + i / 2.f;
    for (int h = 1; h < kIdxHeads; ++h) key[h] = ((h * 7 + i) % 13 - 5) / 4.f;
    if (i == 65 || i == 66) {
      key[1] = 1e38f;  // dot(q1, k) overflows, then its negative head weight gives -inf
      if (i == 66) key[0] = 1e38f;  // +inf and -inf yield NaN
    }
    if (compact && i < 65) {
      Bytes codes(kIdxDim), scales(kIdxDim / 32);
      Compact(key, codes.data(), scales.data());
      key = Unpack(codes.data(), scales.data(), kIdxDim);
    }
    levels.push_back(IndexScore(q, key, weights));
  }
  Require(std::isnan(levels[66]) && levels[65] == -INFINITY, "exceptional score fixture");
  const auto& slot = f.p.batch.slot[0];
  Ids retained;
  for (int layer = verify ? 0 : 4; layer < kDflyLayers; ++layer) {
    const int src = kSparseSource[kDraftSources[layer]];
    auto* plane = f.Plane(src, true);
    Bytes bytes(f.p.paging.IndexPageBytes() * pages);
    Vec scores(own + rows / kGroup + 1, -INFINITY);
    for (int g = 0; g < own; ++g) {
      const bool low = exceptional && g < own - 491;
      int code = low ? 65 + int(g % 3 == 0) : (g * 19 + layer * 11) % 65;
      scores[g] = levels[code];
      if (compact) Compact(keys[code], &bytes[f.KeyOffset(g)], &bytes[f.ScaleOffset(g)]);
      else std::memcpy(&bytes[f.KeyOffset(g)], keys[code].data(), kIdxDim * sizeof(float));
    }
    f.d.Upload(plane, bytes);
    RunHy4CompressedIndexerTu(model.gpu, src, model.inv, f.p);
    // Freshly compressed groups in the long panels cannot reach the cutoff:
    // their normalized key norm is at most 1.5*sqrt(128), below the seeded keys.
    const auto groups = f.Read<int>(f.w.index_groups, kGroups, 0, rows);
    for (int r = 0; r < rows; ++r) {
      const auto expected = Selected(scores, first + r);
      Same("radix own=" + std::to_string(own) + " row=" + std::to_string(r),
           Ids(groups.begin() + r * kGroups, groups.begin() + (r + 1) * kGroups), expected);
      if (verify) retained.insert(retained.end(), expected.begin(), expected.end());
      if (!verify && r + 1 == rows) {
        Ids draft;
        for (int group : expected) for (int t = 0; t < kGroup; ++t)
          draft.push_back(group * kGroup + t <= first + r ? group * kGroup + t : -1);
        Same("draft expansion", f.d.Get(slot.draft_indices + layer * kIdxTokens, kIdxTokens), draft);
      }
    }
    if (first == kMaxContext - 1 && !f.p.exact_mode && !compact) TimeMillion(model, src, f.p);
    const bool multi = rows <= kVerifyRows && f.p.index_limit >= 4096;
    // A rounded bucket may end in empty panels. Read the last one that wrote row zero.
    const int start = multi ? 0 : (own - 1) / kHy4IndexWindow * kHy4IndexWindow;
    if (start < own) {
      const auto got = f.Read(multi ? f.w.index_decode_scores : f.w.index_scores, own - start);
      for (int g = start; g < own; ++g) {
        float value = got[g - start], ref = scores[g];
        if (std::isnan(ref) ? std::isnan(value) : value == ref || (!f.p.exact_mode && std::abs(value - ref) <= 1e-5f))
          continue;
        throw std::runtime_error("index score group " + std::to_string(g) + ": " + std::to_string(value) +
                                 " expected " + std::to_string(ref));
      }
    }
  }
  if (verify) {
    Same("all five verify sources", f.d.Get(f.At<int>(f.w.verify_groups), retained.size()), retained);
    Same("defer draft promotion", f.d.Get(slot.draft_indices, kDflyLayers * kIdxTokens), Ids(kDflyLayers * kIdxTokens));
    Vec log;
    Vec tail(3 * kIdxDim);
    for (int r = 0; r < rows; ++r) {
      if (r % 4 == 3) std::fill(tail.begin(), tail.end(), 0);
      else {
        auto key = Norm(model.cpu.token_key(Input(first + r)), model.cpu.token_norm);
        std::copy(key.begin(), key.end(), tail.begin() + r % 4 * kIdxDim);
      }
      log.insert(log.end(), tail.begin(), tail.end());
    }
    for (int layer : kDraftSources) {
      const auto* saved = &slot.rollback->steps[kSparseSource[layer]][0][0][0];
      const auto got = f.d.Get(saved, log.size());
      if (f.p.exact_mode) Same("verify tail log", got, log);
      else Near("verify tail log", got, log);
    }
  }
  std::cout << "index prior=" << own << " rows=" << rows << " compact=" << compact << std::endl;
}

// Each row of these full-sized weight matrices has one nonzero weight. This
// keeps the CPU expansion cheap enough to check all the heads and channels.
struct Tap { int col; float scale; };
Tap Qa(int i) { return {(5 * i + 3) % kHidden, 1}; }
Tap Qb(int i) { return {(3 * i + 13) % kQLora, .25f}; }
Tap Kva(int i) { return {(17 * i + 7) % kHidden, 1}; }
Tap Gate(int i) { return {(13 * i + 3) % kHidden, 2}; }
Tap Kvb(int i) {
  if (i % kExpanded == 0) return {0, 1};
  return {1 + (37 * i + 19) % (kKvLora - 1), i % 3 ? .25f : -.125f};
}
Tap Output(int i, int heads) { return {(17 * i + 23) % (heads * kVHead), i % 2 ? 1.25f : -.75f}; }

Hy4DeviceLinear Linear(Device& d, int in, int out, auto tap) {
  Words weights(size_t(in) * out);
  for (int i = 0; i < out; ++i) {
    auto [col, scale] = tap(i);
    weights[i * in + col] = codec::F32ToHalfBits(scale);
  }
  Hy4DeviceLinear w{in, out, out};
  w.weight_f16 = d.Put(weights);
  return w;
}
Vec Project(View x, int width, auto tap) {
  Vec out(width);
  for (int i = 0; i < width; ++i) {
    auto [col, scale] = tap(i);
    out[i] = x[col] * scale;
  }
  return out;
}

struct Attention {
  Device d;
  Vec q_norm = Vec(kQLora), kv_norm = Vec(kKvLora), sinks = Vec(kHeadsSwa);
  Hy4DeviceAttention sparse, swa;
  const double *indexed = Frequencies(d, 1e7), *sliding = Frequencies(d, 1e4);
  Attention() {
    for (int i = 0; i < kQLora; ++i) q_norm[i] = (i % 3 + 2) / 4.f;
    for (int i = 0; i < kKvLora; ++i) kv_norm[i] = (i % 5 + 1) / 4.f;
    constexpr float sink[] = {0, -20, 20, 2, 5.5f, 6.25f, 1, -1};
    for (int h = 0; h < kHeadsSwa; ++h) sinks[h] = sink[h % 8];
    swa.qa = Linear(d, kHidden, kQLora, Qa);
    swa.qb = Linear(d, kQLora, kHeadsSwa * kQkHead, Qb);
    swa.kva = Linear(d, kHidden, kKv, Kva);
    swa.kvb = Linear(d, kKvLora, kHeadsSwa * kExpanded, Kvb);
    swa.gate = Linear(d, kHidden, kHeadsSwa * kVHead, Gate);
    swa.output = Linear(d, kHeadsSwa * kVHead, kHidden, [](int i) { return Output(i, kHeadsSwa); });
    swa.q_norm_bf16 = d.Put(Bf16(q_norm));
    swa.kv_norm_bf16 = d.Put(Bf16(kv_norm));
    swa.sinks.f32 = d.Put(sinks);
    sparse = swa;
    for (auto* w : {&sparse.qb, &sparse.kvb, &sparse.gate}) w->out_dim = w->logical_out = w->out_dim / 2;
    sparse.output = Linear(d, kHeadsSparse * kVHead, kHidden, [](int i) { return Output(i, kHeadsSparse); });
  }
};

Bytes KvBytes(View row, Hy4KvTier tier) {
  Bytes out(ComputeHy4FlashPagedKvGeometry(tier).kv_row_bytes);
  if (tier == Hy4KvTier::kBf16) {
    auto bits = Bf16(row);
    std::memcpy(out.data(), bits.data(), out.size());
  } else {
    Compact(row.first(kKvLora), out.data(), &out[kKvLora], tier == Hy4KvTier::kQ8Latent);
    for (int i = 0; i < kRope; ++i) {
      const float x = row[kKvLora + i];
      Require(std::isfinite(x) && std::abs(x) < 65504.f, "unexpected FP16 kpe saturation");
      const auto bits = codec::F32ToHalfBits(x);
      std::memcpy(&out[out.size() - 2 * (kRope - i)], &bits, sizeof(bits));
    }
  }
  return out;
}

Vec KvValues(const Bytes& bytes, Hy4KvTier tier) {
  Vec result;
  if (tier != Hy4KvTier::kBf16)
    result = Unpack(bytes.data(), &bytes[kKvLora], kKvLora, tier == Hy4KvTier::kQ8Latent);
  for (int i = int(result.size()); i < kKv; ++i) {
    uint16_t bits;
    std::memcpy(&bits, &bytes[bytes.size() - 2 * (kKv - i)], sizeof(bits));
    result.push_back(tier == Hy4KvTier::kBf16 ? codec::Bf16BitsToF32(bits) : codec::HalfBitsToF32(bits));
  }
  return result;
}

Mla ExpandedReference(int heads, Vec sinks) {
  Mla cpu{};
  cpu.heads = heads;
  cpu.nope = kNope;
  cpu.rope = kRope;
  cpu.value_dim = kVHead;
  cpu.sinks = std::move(sinks);
  cpu.kvb = {kKvLora, heads * kExpanded, Vec(heads * kExpanded * kKvLora), {}};
  for (int i = 0; i < cpu.kvb.out; ++i) {
    const auto t = Kvb(i);
    cpu.kvb.data[i * kKvLora + t.col] = t.scale;
  }
  return cpu;
}

// Use the original dense Phase 1 Mla::Attend directly on this short prefix.
// It expands both K and V before the softmax and appends the sink as a zero V.
void TestProjection(const Attention& model, bool sparse, Hy4KvTier tier) {
  Fixture f(2, 1, 2, true, tier);
  auto& p = f.p;
  const auto& w = sparse ? model.sparse : model.swa;
  const int heads = sparse ? kHeadsSparse : kHeadsSwa;
  const double theta = sparse ? 1e7 : 1e4;
  const auto* inv = sparse ? model.indexed : model.sliding;
  const int sources = sparse && tier == Hy4KvTier::kBf16 ? kSparseLayers : 1;
  const std::array<Hy4Axes, 2> axes{{{42, 7, 13}, {42, 8, 19}}};
  f.d.Upload(f.axes, axes);
  p.axes = f.axes;
  for (int src = 0; src < sources; ++src) {
    const int layer = sparse ? kSparseLayerIds[src] : 40;
    const bool prefix = src + 1 == sources;
    const int first = prefix ? 0 : 63;
    f.Batch({first}, {2});
    auto* pages = sparse ? f.Plane(src, false) : nullptr;
    Vec x(2 * Stride(f.w.normalized));
    for (int r = 0; r < 2; ++r) {
      const auto row = Input(2 * src + r);
      std::copy(row.begin(), row.end(), x.begin() + r * Stride(f.w.normalized));
    }
    f.d.Upload(f.At(f.w.normalized), x);
    RunHy4MlaProjectTu(w, layer, inv, p);
    LayerCache cache;
    Rows query, gate;
    for (int r = 0; r < 2; ++r) {
      const auto row = Input(2 * src + r);
      auto latent = Norm(Project(row, kQLora, Qa), model.q_norm);
      auto q = Project(latent, heads * kQkHead, Qb);
      auto kv = Project(row, kKv, Kva);
      auto normalized = Norm(View(kv).first(kKvLora), model.kv_norm);
      std::copy(normalized.begin(), normalized.end(), kv.begin());
      RotateAxes(std::span(kv).last(kRope), axes[r], theta);
      for (int h = 0; h < heads; ++h)
        RotateAxes(std::span(q).subspan((h + 1) * kQkHead - kRope, kRope), axes[r], theta);
      const auto actual_latent = f.Read(f.w.q_latent, kQLora, r);
      if (p.exact_mode) Same("q_latent", actual_latent, latent);
      else Near("q_latent", actual_latent, latent);
      Near("query", f.Read(f.w.query, heads * kQkHead, r), q, p.exact_mode ? 0.f : 5e-4f);
      gate.push_back(Project(row, heads * kVHead, Gate));
      Near("linear_gate", f.Read(f.w.gate, heads * kVHead, r), gate.back(), 0);
      query.push_back(std::move(q));
      auto staged = f.Read(f.w.kv, kKv, r);
      Near("KV norm and rotary", staged, kv, p.exact_mode ? 0.f : 3e-5f);
      auto bytes = KvBytes(staged, tier);
      if (sparse) Same("sparse page write", f.d.Get(pages + f.KvOffset(first + r), bytes.size()), bytes);
      auto decoded = KvValues(bytes, tier);
      cache.kv.push_back({Vec(decoded.begin(), decoded.begin() + kKvLora), Vec(decoded.begin() + kKvLora, decoded.end())});
    }
    if (!prefix) continue;
    Ids groups(2 * kGroups, -1);
    groups[0] = groups[kGroups] = 0;
    f.d.Upload(f.At<int>(f.w.index_groups), groups);
    RunHy4MlaAbsorbedTu(w, layer, p);
    auto got = f.Read(f.w.attention, heads * kVHead, 0, 2);
    RunHy4MlaOutputTu(w, layer, p);
    const auto cpu = ExpandedReference(heads, model.sinks);
    for (int r = 0; r < 2; ++r) {
      cache.selected.push_back(r);
      auto expected = cpu.Attend(query[r], gate[r], cache);
      auto actual = View(got).subspan(r * heads * kVHead, heads * kVHead);
      Near("Phase 1 MLA", actual, expected, p.exact_mode ? 3e-5f : 2e-3f);
      auto output = Project(actual, kHidden, [=](int i) { return Output(i, heads); });
      Near("o_proj after gate", f.Read(f.w.branch, kHidden, r), output, p.exact_mode ? 0.f : 5e-4f);
    }
  }
}

// Three different values and the zero-valued sink have equal scores. The
// Phase 1 expanded and absorbed orders then have the same exact FP32 result.
// Check a nonzero dot in each part of the query and both gate extremes.
void TestExactCanary(const Attention& model) {
  Fixture f(1, 1, 1);
  f.Batch({2}, {1});
  auto w = model.sparse;
  const auto cpu = ExpandedReference(kHeadsSparse, Vec(kHeadsSparse, 1));
  w.sinks.f32 = f.d.Put(cpu.sinks);
  Vec q(cpu.heads * kQkHead), gate(cpu.heads * kVHead);
  for (int h = 0; h < cpu.heads; ++h) q[h * kQkHead] = q[h * kQkHead + kNope] = 8;
  for (int i = 1; i < int(gate.size()); i += 2) gate[i] = 128.f;
  LayerCache cache;
  auto* plane = f.Plane(0, false);
  for (int t = 0; t < 3; ++t) {
    Vec kv(kKv);
    for (int i = 0; i < kKv; ++i) kv[i] = ((3 * i + 11 * t) % 31 + 1) / 32.f;
    kv[0] = kv[kKvLora] = 1;
    cache.kv.push_back({Vec(kv.begin(), kv.begin() + kKvLora), Vec(kv.begin() + kKvLora, kv.end())});
    cache.selected.push_back(t);
    f.d.Upload(plane + f.KvOffset(t), Bf16(kv));
  }
  f.d.Upload(f.At(f.w.query), q);
  f.d.Upload(f.At(f.w.gate), gate);
  Ids groups(kGroups, -1);
  groups[0] = 0;
  f.d.Upload(f.At<int>(f.w.index_groups), groups);
  RunHy4MlaAbsorbedTu(w, 0, f.p);
  Same("Phase 1 dyadic sink/gate", f.Read(f.w.attention, int(gate.size())), cpu.Attend(q, gate, cache));
}

Vec Key(int token, int tag = 0) {
  Vec row(kKv);
  for (int i = 0; i < kKv; ++i) {
    int value = ((token * 37 + tag * 79 + i * 13 + token * (i % 7)) % 41) - 13;
    row[i] = value / 32.f + ((token + i) % 3 - 1) / 4096.f;
  }
  // Losing a single old key at the ring boundary must change the softmax.
  if (token < 8 || token % 509 == 0) row[0] = 12;
  return row;
}

Ids Tokens(int pos, bool sparse) {
  if (!sparse) return Sliding(pos);
  Ids tokens;
  int own = pos / kGroup;
  for (int i = 0; i < std::min(kIdxTopK, own); ++i) {
    const int group = own <= kIdxTopK ? i : i * (own - 1) / (kIdxTopK - 1);
    for (int j = 0; j < kGroup; ++j) tokens.push_back(kGroup * group + j);
  }
  for (int i = own * kGroup; i <= pos; ++i) tokens.push_back(i);
  return tokens;
}

void QueryGate(int token, int tag, int heads, float* q, float* gate) {
  for (int i = 0; i < heads * kQkHead; ++i)
    q[i] = i % kQkHead == 0 ? 8.f : ((i * 11 + token * 7 + tag) % 19 - 9) / 16.f;
  for (int i = 0; i < heads * kVHead; ++i) gate[i] = ((i + token * 3 + tag * 5) % 17 - 8) / 4.f;
}

void Stage(Fixture& f, const Ids& starts, const Ids& counts, bool sparse, int base_tag = 0) {
  f.Batch(starts, counts);
  const auto& b = f.p.batch;
  Vec q(b.rows * Stride(f.w.query), NAN), gate(b.rows * Stride(f.w.gate), NAN), kv(b.rows * Stride(f.w.kv));
  Ids groups(b.rows * kGroups, -1);
  for (int s = 0; s < b.slots; ++s) {
    for (int r = 0; r < counts[s]; ++r) {
      int row = b.row_off[s] + r, token = starts[s] + r;
      auto key = Key(token, base_tag + s);
      std::copy(key.begin(), key.end(), kv.begin() + row * Stride(f.w.kv));
      QueryGate(token, base_tag + s, sparse ? kHeadsSparse : kHeadsSwa,
                &q[row * Stride(f.w.query)], &gate[row * Stride(f.w.gate)]);
      if (sparse) {
        auto tokens = Tokens(token, true);
        for (size_t i = 0; i < tokens.size(); i += kGroup) groups[row * kGroups + i / kGroup] = tokens[i] / kGroup;
      }
    }
  }
  f.d.Upload(f.At(f.w.query), q);
  f.d.Upload(f.At(f.w.gate), gate);
  f.d.Upload(f.At(f.w.kv), kv);
  f.d.Upload(f.At<int>(f.w.index_groups), groups);
  Check(hipMemset(f.At(f.w.attention), 0xff, b.rows * f.w.attention.stride_bytes));
}

// Compare the merged latent, before W_V can hide a changed query. Give the
// scalar F32 fallback exactly the same dense W_K as the F16 kernel.
void TestAbsorbOrder(const Attention& model) {
  constexpr int h = kHeadsSwa - 1, rows = 13, count = kHeadsSwa * kExpanded * kKvLora;
  Fixture f(rows, 1, 1);
  auto fast = model.swa, ref = model.swa;
  auto* half = f.d.Alloc<uint16_t>(count, true);
  auto* full = f.d.Alloc<float>(count, true);
  fast.kvb.weight_f16 = half;
  ref.kvb.weight_f16 = nullptr;
  ref.kvb.weight_f32 = full;
  Vec weights(kNope * kKvLora);
  for (int i = 0; i < int(weights.size()); ++i) weights[i] = ((53 * i + 17) % 1021 - 510) / 8192.f;
  // The first three products sum to zero in order. Reassociation can keep
  // the second product. Fusing the third multiply and add leaves -0.25.
  std::fill_n(weights.begin(), kKvLora, 8192.f);
  std::fill_n(weights.begin() + 2 * kKvLora, kKvLora, -24576.f);
  Words bits(weights.size());
  std::transform(weights.begin(), weights.end(), bits.begin(), codec::F32ToHalfBits);
  f.d.Upload(half + h * kExpanded * kKvLora, bits);
  f.d.Upload(full + h * kExpanded * kKvLora, weights);
  for (int n : {1, rows}) {  // Single row, full tile and partial tile.
    Stage(f, {0}, {n}, false);
    for (int r = 0; r < n; ++r)
      f.d.Upload(f.At(f.w.query) + r * Stride(f.w.query) + h * kQkHead, std::array{1024.f, 1.f, 1024.f / 3});
    RunHy4MlaAbsorbedTu(ref, 2, f.p);
    const auto expected = f.Read(f.w.absorbed, kHeadsSwa * kKvLora, 0, n);
    RunHy4MlaAbsorbedTu(fast, 2, f.p);
    Same("dense query absorption", f.Read(f.w.absorbed, kHeadsSwa * kKvLora, 0, n), expected);
  }
}

// The one-tap weights cannot detect a different reduction order. Use a dense
// W_V on the last head and replay the wave's FP32 sums from the merged latent.
void TestValueOrder(const Attention& model) {
  constexpr int h = kHeadsSwa - 1, rows = 17;
  Fixture f(rows, 1, 1);
  auto w = model.swa;
  auto* kvb = f.d.Alloc<uint16_t>(kHeadsSwa * kExpanded * kKvLora, true);
  w.kvb.weight_f16 = kvb;
  Vec weights(kVHead * kKvLora);
  Words bits(weights.size());
  for (int i = 0; i < int(weights.size()); ++i) {
    weights[i] = ((53 * i + 17) % 1021 - 510) / 512.f;  // Exact in FP16.
    bits[i] = codec::F32ToHalfBits(weights[i]);
  }
  f.d.Upload(kvb + (h * kExpanded + kNope) * kKvLora, bits);
  for (int n : {1, 4, 8, rows}) {  // Single row, partial wave group and two complete tiles with a tail.
    Stage(f, {0}, {n}, false);
    Check(hipMemset(f.At(f.w.gate), 0, n * f.w.gate.stride_bytes));
    RunHy4MlaAbsorbedTu(w, 2, f.p);
    for (int r = 0; r < n; ++r) {
      const auto x = f.d.Get(f.At(f.w.absorbed) + r * Stride(f.w.absorbed) + h * kKvLora, kKvLora);
      Vec expected(kVHead);
      for (int v = 0; v < kVHead; ++v) {
        float lane[32]{};
        for (int d = 0; d < kKvLora; ++d) lane[d % 32] += x[d] * weights[v * kKvLora + d];
        for (int m = 1; m < 32; m *= 2)
          for (int i = 0; i < 32; i += 2 * m) lane[i] += lane[i + m];
        expected[v] = lane[0] * .5f;  // sigmoid(0)
      }
      const auto* out = f.At(f.w.attention) + r * Stride(f.w.attention) + h * kVHead;
      Same("dense value projection row " + std::to_string(r), f.d.Get(out, kVHead), expected);
      if (n == 1) {
        // An odd half offset requires scalar loads instead of a vector descriptor.
        auto unaligned = w;
        auto* shifted = f.d.Alloc<uint16_t>(kHeadsSwa * kExpanded * kKvLora + 1, true) + 1;
        f.d.Upload(shifted + (h * kExpanded + kNope) * kKvLora, bits);
        unaligned.kvb.weight_f16 = shifted;
        RunHy4MlaAbsorbedTu(unaligned, 2, f.p);
        Same("unaligned value projection", f.d.Get(out, kVHead), expected);
      }
    }
  }
}

// A sparse representation of the same expanded CPU oracle as Mla::Attend.
// Neither a split reduction nor a query-side projection participates here.
Vec Reference(const Attention& model, const Rows& kv, int pos, bool sparse) {
  auto tokens = Tokens(pos, sparse);
  const int heads = sparse ? kHeadsSparse : kHeadsSwa;
  Vec q(heads * kQkHead), gate(heads * kVHead), result(heads * kVHead);
  QueryGate(pos, 0, heads, q.data(), gate.data());
  for (int h = 0; h < heads; ++h) {
    std::array<Tap, kExpanded> taps;
    for (int i = 0; i < kExpanded; ++i) taps[i] = Kvb(h * kExpanded + i);
    Vec scores;
    for (int token : tokens) {
      const auto& key = kv.at(token);
      float dot = 0;
      for (int i = 0; i < kNope; ++i) dot += q[h * kQkHead + i] * (key[taps[i].col] * taps[i].scale);
      dot += Dot(View(q).subspan(h * kQkHead + kNope, kRope), View(key).last(kRope));
      scores.push_back(dot / 16);
    }
    scores.push_back(model.sinks[h]);
    auto probs = Softmax(scores);
    for (size_t j = 0; j < tokens.size(); ++j) {
      const auto& key = kv[tokens[j]];
      for (int i = 0; i < kVHead; ++i) {
        const auto& t = taps[kNope + i];
        result[h * kVHead + i] += probs[j] * (key[t.col] * t.scale);
      }
    }
  }
  for (size_t i = 0; i < result.size(); ++i) result[i] *= Sigmoid(gate[i]);
  return result;
}

Words Ring(int end, int tag = 0) {
  Words ring(kSwaWindow * kKv);
  for (int i = std::max(0, end - kSwaWindow); i < end; ++i) {
    auto bits = Bf16(Key(i, tag));
    std::copy(bits.begin(), bits.end(), ring.begin() + (i % kSwaWindow) * kKv);
  }
  return ring;
}

Vec Window(const Attention& model, bool sparse, int start, int rows, int chunk, bool flash, bool shuffled,
           bool check_cpu, Hy4KvTier tier = Hy4KvTier::kBf16) {
  const int heads = sparse ? kHeadsSparse : kHeadsSwa, layer = sparse ? 41 : 40;
  const auto& w = sparse ? model.sparse : model.swa;
  const int pages = std::bit_ceil(unsigned((start + rows + 63) / 64));
  Fixture f(chunk, 1, pages, shuffled, tier);
  auto* ring = reinterpret_cast<uint16_t*>(f.p.batch.slot[0].swa + kSwaRing[40] * kSwaWindow);
  Rows reference;
  Bytes bytes(sparse ? f.p.paging.KvPageBytes() * pages : 0);
  for (int t = 0; t < start + rows; ++t) {
    auto packed = KvBytes(Key(t), tier);
    if (sparse) std::copy(packed.begin(), packed.end(), bytes.begin() + f.KvOffset(t));
    if (check_cpu) reference.push_back(KvValues(packed, tier));
  }
  if (sparse) f.d.Upload(f.Plane(kSparseSource[layer], false), bytes);
  else f.d.Upload(ring, Ring(start));
  Vec result;
  for (int off = 0; off < rows; off += chunk) {
    const int count = std::min(rows - off, chunk);
    Stage(f, {start + off}, {count}, sparse);
    f.p.verify = count > 1 && count <= kVerifyRows;
    if (flash) RunHy4MlaFlashTu(w, layer, f.p);
    else RunHy4MlaAbsorbedTu(w, layer, f.p);
    auto got = f.Read(f.w.attention, heads * kVHead, 0, count);
    Require(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }), "finite attention");
    result.insert(result.end(), got.begin(), got.end());
    if (!sparse) {
      if (off == 0) Same("uncommitted ring", f.d.Get(ring, kSwaWindow * kKv), Ring(start));
      RunHy4CommitSwaRingTu(kSwaRing[layer], f.p);
    }
  }
  if (!sparse) Same("SWA ring", f.d.Get(ring, kSwaWindow * kKv), Ring(start + rows));
  if (check_cpu) {
    for (int r = 0; r < rows; ++r) {
      int pos = start + r;
      if (r && r != rows - 1 && (pos < 510 || pos > 519)) continue;
      auto expected = Reference(model, reference, pos, sparse);
      Near(std::string(sparse ? "sparse" : "SWA") + (flash ? " flash " : " absorbed ") + std::to_string(pos),
           View(result).subspan(r * heads * kVHead, heads * kVHead), expected, f.p.exact_mode ? 3e-5f : 2e-3f);
    }
  }
  return result;
}

// Device positions can change while a graph's bucket stays fixed. An invalid
// bound must not copy an earlier row's scores or read past the flash slab.
void TestStaleBucket(const Attention& model, const Indexer& index) {
  for (int limit : {511, 4096, kHy4IndexWindow + 1}) {
    const int rows = limit > kHy4IndexWindow ? 9 : 1;
    const int first = (limit + 1) * kIdxGroup;
    Fixture f(rows, 1, std::bit_ceil(unsigned((first + rows + 63) / 64)));
    f.Plane(0, true);
    f.Batch({first}, {rows});
    f.p.index_limit = limit;
    IndexInputs(f, first, false);
    Check(hipMemset(f.At<int>(f.w.index_groups), 0, rows * f.w.index_groups.stride_bytes));
    RunHy4CompressedIndexerTu(index.gpu, 0, index.inv, f.p);
    Same("stale index bucket", f.Read<int>(f.w.index_groups, kGroups, 0, rows), Ids(rows * kGroups, -1));
    if (limit != 511 || f.p.exact_mode) continue;
    f.Plane(0, false);
    f.p.index_limit = kGroups;
    Check(hipMemset(f.At(f.w.attention), 0, f.w.attention.stride_bytes));
    RunHy4MlaFlashTu(model.sparse, 0, f.p);
    auto result = f.Read(f.w.attention, kHeadsSparse * kVHead);
    Require(std::all_of(result.begin(), result.end(), [](float x) { return std::isnan(x); }), "stale flash bucket");
  }
}

// The low three F16 bits change the BF16 result. Check both sides of the
// 64-row boundary and the first and last channels of the final head slab.
void TestExpandResidual(const Attention& model) {
  Fixture f(65, 1, 2);
  Stage(f, {0}, {65}, false);
  auto w = model.swa;
  constexpr float scale = 1.f + 7.f / 1024;
  w.kvb = Linear(f.d, kKvLora, kHeadsSwa * kExpanded, [](int) { return Tap{0, scale}; });
  Vec kv(65 * Stride(f.w.kv));
  for (int i = 0; i < 65; ++i) kv[i * Stride(f.w.kv)] = 1.f + i / 64.f;
  f.d.Upload(f.At(f.w.kv), kv);
  RunHy4MlaFlashTu(w, 2, f.p);
  for (int r : {0, 63, 64}) {
    const auto expected = codec::F32ToBf16Bits(kv[r * Stride(f.w.kv)] * scale);
    const auto* row = f.At<uint16_t>(f.w.expanded) + r * (f.w.expanded.stride_bytes / sizeof(uint16_t));
    const auto got = f.d.Get(row, kExpanded);
    Require(got.front() == expected && got.back() == expected, "F16 expansion residual");
  }
}

void TestMlaGuards(const Attention& model) {
  Fixture f(2, 1, 1);
  Stage(f, {0}, {2}, false);
  bool rejected = false;
  try {
    // This descriptor owns 32 heads, but the SWA layer needs 64.
    RunHy4MlaAbsorbedTu(model.sparse, 2, f.p);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "incorrect KV-B shape reached attention");
  if (f.p.exact_mode) return;
  // Give row zero a dyadic value, a zero score, and a zero sink. Its
  // exact answer is V/4 regardless of the contents of the second row.
  auto w = model.swa;
  w.sinks.f32 = f.d.Put(Vec(kHeadsSwa));
  f.d.Upload(f.At(f.w.kv), Vec(kKv, .5f));
  f.d.Upload(f.At(f.w.query), Vec(kHeadsSwa * kQkHead));
  f.d.Upload(f.At(f.w.gate), Vec(kHeadsSwa * kVHead));
  Vec expected(kHeadsSwa * kVHead);
  for (int i = 0; i < int(expected.size()); ++i)
    expected[i] = .125f * Kvb(i / kVHead * kExpanded + kNope + i % kVHead).scale;
  f.d.Upload(f.At(f.w.kv) + Stride(f.w.kv), Vec(kKvLora));
  RunHy4MlaFlashTu(w, 2, f.p);
  const auto prefix = f.Read(f.w.attention, kHeadsSwa * kVHead);
  // The fast WMMA path uses a reciprocal approximation. Compare the
  // analytical value within one FP32 rounding unit, then require identical
  // bits between a zero and a NaN in the same masked tile.
  for (size_t i = 0; i < prefix.size(); ++i)
    Require(std::abs(prefix[i] - expected[i]) <= std::abs(expected[i]) * 0x1p-23f, "finite flash prefix");
  f.d.Upload(f.At(f.w.kv) + Stride(f.w.kv), Vec(kKvLora, NAN));
  RunHy4MlaFlashTu(w, 2, f.p);
  Same("masked future NaN", f.Read(f.w.attention, kHeadsSwa * kVHead), prefix);
  const auto current = f.Read(f.w.attention, kHeadsSwa * kVHead, 1);
  Require(std::any_of(current.begin(), current.end(), [](float x) { return std::isnan(x); }), "live NaN was hidden");
}

void TestPackedSelections(const Indexer& model) {
  Fixture f(16, 2, 1);
  const int source = kSparseSource[41];
  f.Plane(source, true);
  f.Batch({0, 17}, {3, 5}, true);
  IndexInputs(f, 0, false);
  RunHy4CompressedIndexerTu(model.gpu, source, model.inv, f.p);
  auto* saved = f.At<Hy4VerifySelections>(f.w.verify_groups);
  for (int s = 0; s < 2; ++s) {
    const auto log = f.d.Get(saved + s, 1).front();
    for (int i = 0; i < f.p.batch.row_count[s]; ++i) {
      const int pos = (s ? 17 : 0) + i;
      const auto* row = log.Committed(4, i + 1);
      Same("per-slot verify selection", Ids(row, row + kGroups), Selected(Vec(pos / kGroup), pos));
    }
  }
  f.Batch({0, 17}, {9, 1});
  IndexInputs(f, 0, false);
  RunHy4CompressedIndexerTu(model.gpu, source, model.inv, f.p);
  Same("packed non-verify tail", f.Read<int>(f.w.index_groups, kGroups, 9), Selected(Vec(4), 17));
}

// Cause a nonfinite value in one column without changing any score.
// Only rows that can see the key should receive a nonfinite result.
void TestSwaValueMask(const Attention& model) {
  constexpr int bad = 529, rows = kIdxTokens;
  Fixture f(rows, 1, 32);
  Stage(f, {0}, {rows}, false);
  auto w = model.swa;
  w.kvb = Linear(f.d, kKvLora, kHeadsSwa * kExpanded, [](int i) {
    if (i == kExpanded - 1) return Tap{0, 256.f};
    return i == kExpanded - 2 ? Tap{0, 2.f} : Tap{1, 1.f + 7.f / 1024};
  });
  // An overflow and its finite neighbor share a pack. Both channels
  // must contribute the same zero as the reference for the prior query.
  const auto* prior = f.At(f.w.attention) + (bad - 1) * Stride(f.w.attention);
  f.d.Upload(f.At(f.w.kv) + Stride(f.w.kv) + 1, std::array{1.f});
  f.d.Upload(f.At(f.w.kv) + bad * Stride(f.w.kv), std::array{0.f});
  RunHy4MlaFlashTu(w, 2, f.p);
  const auto baseline = f.d.Get(prior, kVHead);
  f.d.Upload(f.At(f.w.kv) + bad * Stride(f.w.kv), std::array{0x1p125f});
  Check(hipMemsetAsync(f.At(f.w.absorbed), 0xff, sizeof(float), f.d.stream));
  RunHy4MlaFlashTu(w, 2, f.p);
  // The first key in the final packed slab uses staged row one. The low
  // F16 bits must round the expanded result up to the next BF16 value.
  Require(f.d.Get(f.At<uint16_t>(f.w.absorbed), 1)[0] == codec::F32ToBf16Bits(1.f + 7.f / 1024),
          "packed SWA residual");
  Same("masked SWA overflow pack", f.d.Get(prior, kVHead), baseline);
  // At row 1025 the visible key occupies bit 16 of the first tile.
  for (int row : {bad - 1, bad, 1025, bad + kSwaWindow - 1, bad + kSwaWindow}) {
    auto v = f.d.Get(f.At(f.w.attention) + row * Stride(f.w.attention), 2 * kVHead);
    const bool visible = row >= bad && row < bad + kSwaWindow;
    Require(visible ? std::isnan(v.front()) : std::isfinite(v.front()), "SWA value visibility");
    if (!visible) Require(std::isfinite(v[kVHead - 1]), "masked SWA value entered WMMA");
    Require(std::isfinite(v.back()), "SWA value crossed heads");
  }
}

void TestWindows(const Attention& model) {
  const bool exact = crucible::NumericsExact();
  for (bool sparse : {false, true}) {
    const auto absorbed = Window(model, sparse, 456, 64, 64, false, true, true);
    const auto flash = Window(model, sparse, 456, 64, 64, true, true, true);
    if (exact) Same("exact flash fallback", flash, absorbed);
    if (sparse) Same("shuffled flash", flash, Window(model, true, 456, 64, 64, true, false, false));
    const int width = (sparse ? kHeadsSparse : kHeadsSwa) * kVHead;
    Vec suffix(absorbed.end() - 16 * width, absorbed.end());
    for (int chunk : {1, 6, 16}) {
      auto decoded = Window(model, sparse, 504, 16, chunk, false, true, false);
      if (exact) Same("decode/verify/prefill", decoded, suffix);
      else Near("decode/verify/prefill", decoded, suffix, 2e-3f);
    }
    if (exact) {
      auto long_chunk = Window(model, sparse, 8, 512, 512, false, true, false);
      Same("512-row chunk suffix", Vec(long_chunk.end() - absorbed.size(), long_chunk.end()), absorbed);
    }
  }
  for (auto tier : {Hy4KvTier::kBf16, Hy4KvTier::kFp8Latent, Hy4KvTier::kQ8Latent}) {
    if (exact && tier != Hy4KvTier::kBf16) continue;
    auto flat = Window(model, true, 4096, 1, 1, false, false, true, tier);
    Same("shuffled absorbed", Window(model, true, 4096, 1, 1, false, true, false, tier), flat);
    if (tier != Hy4KvTier::kBf16) Window(model, true, 62, 64, 64, true, true, true, tier);
  }
  // At 2,048 keys every prior group still fits. One more key requires
  // sparse selection, even though the pass still contains exactly 64 rows.
  Window(model, true, 1984, 64, 64, true, true, true);
  Same("sparse flash fallback above 2048", Window(model, true, 1985, 64, 64, true, true, true),
       Window(model, true, 1985, 64, 64, false, true, false));
  if (!exact) {
    // Both launches use one split. Short chunks resolve each token directly.
    // Cross the first sparse selection and a page boundary in shuffled storage.
    Same("sparse group addresses", Window(model, true, 1981, 288, 288, false, true, false),
         Window(model, true, 1981, 288, 32, false, false, false));
    auto large = Window(model, false, 0, 1540, 1540, true, false, false);
    // The shorter launches use the original row-major flash path. Retain
    // the same 16-row query boundaries, including the final partial tile.
    Same("packed SWA tail", large, Window(model, false, 0, 1540, 512, true, false, false));
    for (int start : {1, 511, 2049}) {
      const int n = kIdxTokens - kSwaWindow + start % 32;
      Same("packed SWA ring", Window(model, false, start, n, n, true, false, false),
           Window(model, false, start, n, 512, true, false, false));
    }
    // At maximum length the last expansion block extends beyond the slab.
    Same("maximum packed SWA", Window(model, false, 1, kMaxPrefillRows, kMaxPrefillRows, true, false, false),
         Window(model, false, 1, kMaxPrefillRows, kSwaWindow, true, false, false));
    auto suffix = Window(model, false, 1534, 6, 6, false, false, true);
    Near("SWA flash slab boundary", View(large).last(suffix.size()), suffix, 2e-3f);
  }
  Fixture f(kMaxPrefillRows, 1, 1);
  f.Batch({509}, {kMaxPrefillRows});
  Vec keys(kMaxPrefillRows * Stride(f.w.kv));
  for (int i = 0; i < kMaxPrefillRows; ++i) {
    auto row = Key(509 + i);
    std::copy(row.begin(), row.end(), keys.begin() + i * Stride(f.w.kv));
  }
  f.d.Upload(f.At(f.w.kv), keys);
  RunHy4CommitSwaRingTu(0, f.p);
  Same("4096-row ring commit", f.d.Get(&f.p.batch.slot[0].swa[0][0], kSwaWindow * kKv), Ring(509 + kMaxPrefillRows));
  std::cout << "MLA projections, tiers, paged attention, flash and SWA wrap passed" << std::endl;
}

void TestBatch(const Attention& model, const Indexer& index) {
  const int src = kSparseSource[41];
  Fixture single(kVerifyRows, 1, 1, false), batch(kMaxBatchRows, kMaxBatchSlots, 1);
  auto* single_page = single.Plane(src, false);
  single.Plane(src, true);
  batch.Plane(src, false);
  batch.Plane(src, true);
  auto run = [&](Fixture& f, int base, int count) {
    Ids starts;
    Vec x(count * Stride(f.w.normalized));
    std::vector<Hy4Axes> axes;
    for (int i = 0; i < count; ++i) {
      int tag = base + i;
      starts.push_back(3 * tag);
      auto input = Input(tag);
      std::copy(input.begin(), input.end(), x.begin() + i * Stride(f.w.normalized));
      axes.push_back({107 + tag, 23 + tag, 17 - tag});
    }
    f.Batch(starts, Ids(count, 1));
    f.d.Upload(f.At(f.w.normalized), x);
    f.d.Upload(f.axes, axes);
    f.p.axes = f.axes;
    RunHy4MlaProjectTu(model.sparse, 41, model.indexed, f.p);
    RunHy4CompressedIndexerTu(index.gpu, src, index.inv, f.p);
    RunHy4MlaAbsorbedTu(model.sparse, 41, f.p);
    RunHy4MlaOutputTu(model.sparse, 41, f.p);
    const auto selected = f.Read<int>(f.w.index_groups, kGroups, 0, count);
    for (int i = 0; i < count; ++i) {
      auto expected = Selected(Vec(starts[i] / kGroup), starts[i]);
      Same("packed groups", Ids(selected.begin() + i * kGroups, selected.begin() + (i + 1) * kGroups), expected);
    }
    return f.Read(f.w.branch, kHidden, 0, count);
  };
  Vec expected;
  for (int count = 1; count <= kMaxBatchSlots; ++count) {
    Check(hipMemset(single_page, 0, single.p.paging.KvPageBytes()));
    Check(hipMemset(single.p.batch.slot[0].tails, 0, kGroupTailBytes));
    auto row = run(single, count - 1, 1);
    expected.insert(expected.end(), row.begin(), row.end());
    Same("C=1..16 sparse o_proj", run(batch, 0, count), expected);
  }

  // Compare packed verify (including the final legal row_slot entry) against
  // single-slot passes. Each slot starts at a different position in its ring.
  auto swa = [&](Fixture& f, int base, Ids counts) {
    Ids starts;
    for (int s = 0; s < int(counts.size()); ++s) {
      starts.push_back(504 + (base + s) % 11);
      f.d.Upload(f.p.batch.slot[s].swa, Ring(starts.back(), base + s));
    }
    Stage(f, starts, counts, false, base);
    f.p.verify = true;
    RunHy4MlaAbsorbedTu(model.swa, 2, f.p);
    RunHy4CommitSwaRingTu(0, f.p);
    auto result = f.Read(f.w.attention, kHeadsSwa * kVHead, 0, f.p.batch.rows);
    for (int s = 0; s < f.p.batch.slots; ++s) {
      auto* ring = &f.p.batch.slot[s].swa[0][0];
      Same("packed SWA commit", f.d.Get(ring, kSwaWindow * kKv), Ring(starts[s] + counts[s], base + s));
    }
    return result;
  };
  Rows reference;
  for (int s = 0; s < kMaxBatchSlots; ++s) reference.push_back(swa(single, s, {kVerifyRows}));
  for (int count = 1; count <= kMaxBatchSlots; ++count) {
    Ids counts(count, count == kMaxBatchSlots ? kVerifyRows : 1);
    counts.back() = count == kMaxBatchSlots ? kVerifyRows : 1 + count % kVerifyRows;
    Vec ref;
    for (int s = 0; s < count; ++s)
      ref.insert(ref.end(), reference[s].begin(), reference[s].begin() + counts[s] * kHeadsSwa * kVHead);
    Same("C=1..16 packed SWA", swa(batch, 0, counts), ref);
  }
  std::cout << "C=1..16 and 128-row verify passed" << std::endl;
}

void TestGraphBindings() {
  Fixture f(1, 1, 1);
  f.Batch({0}, {1});
  auto& p = f.p;
  Hy4DecodeGraphKey key{.allocation_id = 1, .workspace_id = 1, .weights_id = 1, .pos_dev = f.positions,
                        .index_limit = p.index_limit, .rows = 1, .exact_mode = p.exact_mode};
  Hy4DeviceWeights w;
  Vec table(2 * kHidden, 1);
  std::fill_n(table.begin() + kHidden, kHidden, 2);
  w.embedding_bf16 = f.d.Put(Bf16(table));
  auto* ids = f.d.Put(Ids{0, 1});
  Hy4DecodeGraph graph;
  int captures = 0;
  auto record = [&] { ++captures; RunHy4EmbedTu(w, p); };
  for (int i : {0, 0, 1, 1}) {
    p.tokens = ids + i;
    graph.Run(key, p, record);
    Same("token address binding", f.Read(f.w.streams, kHidden), Vec(kHidden, float(i + 1)));
  }
  Require(captures == 2, "capture address invalidation");
  ++key.allocation_id;
  graph.Run(key, p, [&] { record(); graph.SplitBefore(0); record(); }, [](int) {});
  Check(hipStreamSynchronize(p.stream));
  Check(hipMemset(f.At(f.w.streams), 0, kHidden * sizeof(float)));
  bool rejected = false;
  try { graph.Run(key, p, record); }
  catch (const std::logic_error&) { rejected = true; }
  Require(rejected, "missing graph upload");
  Same("reject before first segment", f.Read(f.w.streams, kHidden), Vec(kHidden));
  p.batch.slots = 2;
  rejected = false;
  try { graph.Run(key, p, record); }
  catch (const std::invalid_argument&) { rejected = true; }
  Require(rejected, "packed graph capture");
}

void TestGraph(const Attention& model, const Indexer& index, int rows, bool sparse) {
  constexpr int src = kSparseSource[41];
  const int heads = sparse ? kHeadsSparse : kHeadsSwa;
  const int pages = sparse ? 4096 : 1;
  Fixture eager(rows, 1, pages), replay(rows, 1, pages);
  for (auto* f : {&eager, &replay}) {
    if (sparse) {
      f->Plane(src, true);
      f->Plane(src, false);
    }
    f->p.batch.slot[0].rotary = f->rotary;
  }
  Hy4DecodeGraph graph;
  Hy4DecodeGraphKey key{};
  key.allocation_id = key.workspace_id = key.rollback_id = key.weights_id = 1;
  key.pos_dev = replay.positions;
  key.rotary = replay.rotary;
  key.rows = rows;
  key.verify = rows == kVerifyRows;
  key.mrope = key.verify;
  key.exact_mode = replay.p.exact_mode;
  key.index_limit = 65536;
  int captures = 0;
  auto launch = [&](Fixture& f) {
    auto& p = f.p;
    if (sparse) {
      RunHy4MlaProjectTu(model.sparse, 41, model.indexed, p);
      RunHy4CompressedIndexerTu(index.gpu, src, index.inv, p);
      RunHy4MlaAbsorbedTu(model.sparse, 41, p);
    } else {
      RunHy4MRopeTu(f.At(f.w.query), rows, heads, kQkHead, Stride(f.w.query), model.sliding,
                     p.batch.slot[0].pos_dev, p.axes, p.stream);
      RunHy4MlaAbsorbedTu(model.swa, 2, p);
      RunHy4CommitSwaRingTu(0, p);
    }
  };
  for (int pos : {0, 1, 2, 3, 4, 510, 511, 512, 513, 4096, 131072, 131073}) {
    for (auto* f : {&eager, &replay}) {
      Stage(*f, {pos}, {rows}, sparse);
      f->p.verify = key.verify;
      f->p.index_limit = key.index_limit;
      if (sparse) IndexInputs(*f, pos, false);
      f->d.Upload(f->rotary, std::array{Hy4RotaryState{Image(pos - pos % 4), pos + 71}});
      if (key.mrope) {
        std::vector<Hy4Axes> axes;
        for (int r = 0; r < rows; ++r) axes.push_back({pos + r + 43, 2 * r + 7, r + 29});
        f->d.Upload(f->axes, axes);
        f->p.axes = f->axes;
      }
    }
    launch(eager);
    if (pos == 131073) ++key.allocation_id;  // Same addresses, new allocation generation.
    graph.Run(key, replay.p, [&] { ++captures; launch(replay); });
    Require(captures == (pos == 131073 ? 2 : 1) && graph.Matches(key), "graph hit and invalidation");
    auto output = eager.Read(eager.w.attention, heads * kVHead, 0, rows);
    Require(std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }), "graph finite");
    Same("graph attention pos=" + std::to_string(pos), replay.Read(replay.w.attention, heads * kVHead, 0, rows), output);
    const auto& a = eager.p.batch.slot[0];
    const auto& b = replay.p.batch.slot[0];
    if (sparse) {
      Same("graph selection", replay.Read<int>(replay.w.index_groups, kGroups, 0, rows),
           eager.Read<int>(eager.w.index_groups, kGroups, 0, rows));
      Same("graph tail", replay.d.Get(&b.tails[src][0][0], 3 * kIdxDim), eager.d.Get(&a.tails[src][0][0], 3 * kIdxDim));
      const int group = (pos + rows) / kGroup - 1;
      if (group >= 0) {
        auto key_row = [&](Fixture& f) {
          auto* ptr = f.tables.index[src][0] + f.KeyOffset(group);
          return f.d.Get(ptr, f.p.paging.index_row_bytes);
        };
        Same("graph pooled key", key_row(replay), key_row(eager));
      }
    } else {
      Same("graph SWA ring", replay.d.Get(&b.swa[0][0], kSwaWindow * kKv),
           eager.d.Get(&a.swa[0][0], kSwaWindow * kKv));
    }
  }
  graph.Reset();
  Require(!graph.Matches(key), "graph reset");
  std::cout << "graph rows=" << rows << " sparse=" << sparse << " passed" << std::endl;
}

// Run the public layer entry point inside a segmented graph. An independent
// eager sequence selects the two layer types explicitly and stores each ring
// only after attention. Both streams start with the same empty KV history.
Hy4DeviceWeights CompositeWeights(Fixture& f, const Attention& model, const Indexer& index) {
  Hy4DeviceWeights w;
  w.embedding_bf16 = f.d.Put(Bf16(Input(37)));
  w.inv_freq_sparse = model.indexed;
  w.inv_freq_swa = model.sliding;
  const auto* gain = f.d.Put(Bf16(Vec(kHidden, 1.f)));
  const auto* fn = f.d.Put(Vec(8 * kHcMult * kHidden));
  const auto* base = f.d.Put(Vec{.25f, 1.f, 0.f, -.5f, .5f, -1.f, -2.f, .125f});
  w.hc_head = {fn, base, f.d.Put(Vec{1, 1})};
  w.norm_bf16 = gain;
  for (int i : {0, 2}) {
    auto& layer = w.layers[i];
    layer.hc_attn = layer.hc_mlp = w.hc_head;
    layer.attention = i ? model.swa : model.sparse;
    layer.attention.input_norm_bf16 = layer.attention.post_norm_bf16 = gain;
    layer.mlp_norm_bf16 = layer.output_norm_bf16 = gain;
  }
  auto tap = [](int i) { return Tap{i % kHidden, .25f}; };
  auto hidden = Linear(f.d, kHidden, kDenseInter, tap);
  w.layers[0].indexer = index.gpu;
  w.layers[0].dense = {hidden, hidden, Linear(f.d, kDenseInter, kHidden, tap)};
  auto latent = [](int i) { return Tap{i % kLatentMoe, -.5f}; };
  auto& m = w.layers[2].moe;
  m.router = Linear(f.d, kHidden, kExperts, tap);
  m.reduce = Linear(f.d, kHidden, kLatentMoe, tap);
  m.expand = Linear(f.d, kLatentMoe, kHidden, latent);
  m.correction_bias = f.d.Put(Vec(kExperts));
  m.shared = {m.reduce, m.reduce, m.expand};
  const auto expert = Linear(f.d, kLatentMoe, kLatentMoe, latent);
  m.experts = f.d.Put(std::vector<Hy4DeviceMlp>(kExperts, {expert, expert, expert}));
  return w;
}

void ComponentLayer(const Hy4DeviceWeights& w, int i, const Hy4Pass& p, bool flash = false) {
  const auto& l = w.layers[i];
  const auto& a = l.attention;
  const bool sparse = Sparse(i);
  const auto* freq = sparse ? w.inv_freq_sparse : w.inv_freq_swa;
  RunHy4IhcPreTu(l.hc_attn, a.input_norm_bf16, false, p);
  RunHy4MlaProjectTu(a, i, freq, p);
  if (sparse) RunHy4CompressedIndexerTu(l.indexer, kSparseSource[i], freq, p);
  if (flash) RunHy4MlaFlashTu(a, i, p);
  else RunHy4MlaAbsorbedTu(a, i, p);
  if (!sparse) RunHy4CommitSwaRingTu(kSwaRing[i], p);
  RunHy4MlaOutputTu(a, i, p);
  RunHy4IhcPostTu(a.post_norm_bf16, false, p);
  RunHy4IhcPreTu(l.hc_mlp, l.mlp_norm_bf16, false, p);
  if (i) RunHy4LatentMoeTu(l.moe, p);
  else RunHy4DenseMlpTu(l.dense, p);
  RunHy4IhcPostTu(l.output_norm_bf16, i != 0, p);
}

void ComponentPass(const Hy4DeviceWeights& w, const Hy4Pass& p) {
  RunHy4EmbedTu(w, p);
  for (int i : {0, 2}) ComponentLayer(w, i, p);
  RunHy4IhcPreTu(w.hc_head, w.norm_bf16, true, p);
}

// A long pass applies each residual in the kernel that mixes the streams for
// the next branch. Compare every layer boundary with separate launches. Layer
// 1 starts after an Engram update, and layers 2 and 3 start inside a fused launch.
void TestJoinedResiduals(const Attention& model, const Indexer& index) {
  constexpr int rows = 65, start = 448, last = 3;
  Fixture ref(rows, 1, 16, false), joined(rows, 1, 16, true);
  auto w = CompositeWeights(ref, model, index);
  auto noise = [&](int n, int seed, float unit, float offset = 0) {
    Vec v(n);
    for (int i = 0; i < n; ++i) v[i] = ((i * 53 + i / 97 * 31 + seed * 17) % 127 - 63) * unit + offset;
    return v;
  };
  int seed = 0;
  auto gain = [&] { return ref.d.Put(Bf16(noise(kHidden, ++seed, 1.f / 256, 1))); };
  auto mix = [&] {
    return Hy4DeviceIhc{ref.d.Put(noise(8 * kHcMult * kHidden, ++seed, 1.f / 4096)), ref.d.Put(noise(8, seed, 1.f / 64)),
                        ref.d.Put(Vec{.75f, .5f})};
  };
  for (int i = 1; i <= last + 1; ++i) {
    auto& l = w.layers[i];
    l = w.layers[2];
    l.attention = Sparse(i) ? model.sparse : model.swa;
    l.indexer = index.gpu;
    l.hc_attn = mix();
    l.hc_mlp = mix();
    l.attention.input_norm_bf16 = gain();
    l.attention.post_norm_bf16 = gain();
    l.mlp_norm_bf16 = gain();
    l.output_norm_bf16 = gain();
  }
  const auto streams = noise(rows * Stride(ref.w.streams), 7, 1.f / 32);
  for (auto* f : {&ref, &joined}) {
    f->Plane(kSparseSource[1], false);
    f->Plane(kSparseSource[1], true);
    f->Batch({start}, {rows});
    f->d.Upload(f->At(f->w.streams), streams);
  }
  for (int i = 1; i <= last; ++i) {
    const auto policy = PlanPrefill(rows, ref.p.index_limit * kGroup, Sparse(i), ref.p.exact_mode);
    ComponentLayer(w, i, ref.p, policy.expanded_flash && !ref.p.exact_mode);
    RunHy4LayerTu(w, i, policy, joined.p);
    const auto name = "joined residual layer " + std::to_string(i);
    const auto got = joined.Read(joined.w.streams, Stride(ref.w.streams), 0, rows);
    Require(got != streams && std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }), name);
    Same(name, got, ref.Read(ref.w.streams, Stride(ref.w.streams), 0, rows));
  }
  RunHy4IhcPreTu(w.layers[last + 1].hc_attn, w.layers[last + 1].attention.input_norm_bf16, false, ref.p);
  if (joined.p.exact_mode)
    RunHy4IhcPreTu(w.layers[last + 1].hc_attn, w.layers[last + 1].attention.input_norm_bf16, false, joined.p);
  Same("joined stream mix", joined.Read(joined.w.normalized, kHidden, 0, rows),
       ref.Read(ref.w.normalized, kHidden, 0, rows));
  Same("joined gates", joined.Read(joined.w.post, kHcMult, 0, rows), ref.Read(ref.w.post, kHcMult, 0, rows));
  std::cout << "joined residuals passed" << std::endl;
}

void TestComposite(const Attention& model, const Indexer& index) {
  Fixture ref(1, 1, 16, false), replay(1, 1, 16, true);
  const auto w = CompositeWeights(ref, model, index);
  for (auto* f : {&ref, &replay}) {
    f->Plane(0, false);
    f->Plane(0, true);
    f->p.tokens = f->d.Put(Ids{0});
  }
  Hy4DecodeGraph graph;
  const auto& p = replay.p;
  Hy4DecodeGraphKey key{.allocation_id = 1, .workspace_id = 1, .weights_id = 1, .pos_dev = replay.positions,
                        .index_limit = 256, .rows = 1, .exact_mode = p.exact_mode};
  int recordings = 0, uploads = 0;
  for (int pos = 510; pos <= 518; ++pos) {
    ref.Batch({pos}, {1});
    replay.Batch({pos}, {1});
    ref.p.index_limit = replay.p.index_limit = key.index_limit;
    ComponentPass(w, ref.p);
    graph.Run(key, p, [&] {
      ++recordings;
      RunHy4EmbedTu(w, p);
      RunHy4LayerTu(w, 0, PlanPrefill(1, 1024, true, p.exact_mode), p);
      graph.SplitBefore(0);
      RunHy4LayerTu(w, 2, PlanPrefill(1, 1024, false, p.exact_mode), p);
      RunHy4IhcPreTu(w.hc_head, w.norm_bf16, true, p);
    }, [&](int slot) {
      Require(slot == 0, "graph upload boundary");
      ++uploads;
    });
    auto hidden = replay.Read(replay.w.normalized, kHidden);
    Require(std::isfinite(Dot(hidden, hidden)) && Dot(hidden, hidden) > 1, "nonzero normalized target");
    Same("layer graph vs eager components", hidden, ref.Read(ref.w.normalized, kHidden));
    Same("graph ring", replay.d.Get(&p.batch.slot[0].swa[0][0], kSwaWindow * kKv),
         ref.d.Get(&ref.p.batch.slot[0].swa[0][0], kSwaWindow * kKv));
  }
  Require(recordings == 1 && uploads == 9, "segmented graph replay count");
  std::cout << "Target layers 0 and 2: graph, eager components, ring and head passed" << std::endl;
}
}  // namespace

int main() try {
  crucible::ValidateNumericsSwitches();
  hipDeviceProp_t properties{};
  Check(hipGetDeviceProperties(&properties, 0));
  Require(std::string_view(properties.gcnArchName).starts_with("gfx1151"), "gfx1151");
  std::cout << properties.gcnArchName << " slice2 exact=" << crucible::NumericsExact() << std::endl;
  TestMRope();
  const Indexer indexer;
  TestIndexChunks(indexer);
  TestRadix(indexer, 517, 1, true);
  TestRadix(indexer, 1024, 8, false);
  TestRadix(indexer, 32768, 9, false);
  TestRadix(indexer, 65536, 1, true);
  TestRadix(indexer, kMaxContext / kGroup - 1, 1, false);
  if (!crucible::NumericsExact()) {
    TestRadix(indexer, 2048, 16, false, true);
    TestRadix(indexer, 2048, 1, false, true);
  }
  TestPackedSelections(indexer);
  const Attention attention;
  TestProjection(attention, false, Hy4KvTier::kBf16);
  TestProjection(attention, true, Hy4KvTier::kBf16);
  if (crucible::NumericsExact()) {
    TestExactCanary(attention);
  } else {
    TestExpandResidual(attention);
    TestSwaValueMask(attention);
    TestAbsorbOrder(attention);
    TestValueOrder(attention);
    for (auto tier : {Hy4KvTier::kFp8Latent, Hy4KvTier::kQ8Latent}) TestProjection(attention, true, tier);
  }
  TestMlaGuards(attention);
  TestStaleBucket(attention, indexer);
  TestWindows(attention);
  TestBatch(attention, indexer);
  TestComposite(attention, indexer);
  TestJoinedResiduals(attention, indexer);
  TestGraphBindings();
  for (int rows : {1, kVerifyRows}) for (bool sparse : {false, true}) TestGraph(attention, indexer, rows, sparse);
  Check(hipDeviceSynchronize());
  std::cout << "slice2 parity passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
