#include <hip/hip_runtime.h>

#include "tiny.h"
#include "../../engine/model/hy4flash/gpu_kernels.h"

#include <iostream>

using namespace crucible::hy4flash;
namespace g = crucible::hy4flash::gpu;

static void Check(hipError_t rc) {
  if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

static Vec Flatten(const auto& rows) {
  Vec result;
  for (const auto& row : rows) result.insert(result.end(), row.begin(), row.end());
  return result;
}

// Explicit copies keep the test independent of managed memory and page migration settings.
struct Device {
  std::vector<void*> buffers;
  ~Device() {
    for (void* p : buffers) if (hipFree(p) != hipSuccess) std::abort();
  }
  template<class T = float> T* Alloc(size_t n) {
    T* ptr = nullptr;
    Check(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    buffers.push_back(ptr);
    Check(hipMemset(ptr, 0xff, n * sizeof(T)));
    return ptr;
  }
  template<class V> auto Put(const V& v) {
    using T = typename V::value_type;
    auto* ptr = Alloc<T>(v.size());
    Check(hipMemcpy(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return ptr;
  }
  template<class T> std::vector<T> Get(const T* p, size_t n) {
    Check(hipGetLastError());
    std::vector<T> result(n);
    Check(hipMemcpy(result.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return result;
  }
  void Near(const char* name, const float* p, View expected, float tolerance = 3e-5f) {
    const auto got = Get(p, expected.size());
    float worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      const float error = std::abs(got[i] - expected[i]);
      if (!(error <= tolerance * (1 + std::abs(expected[i]))))
        throw std::runtime_error(std::string(name) + "[" + std::to_string(i) + "] " + std::to_string(got[i]) +
                                 " expected " + std::to_string(expected[i]));
      worst = std::max(worst, error);
    }
    std::cout << name << " n=" << got.size() << " max_abs=" << worst << '\n';
  }
  float* Linear(const Matrix& m, const float* x) {
    auto* y = Alloc(m.out);
    g::Project<<<(m.out + 63) / 64, 64>>>(x, Put(m.data), m.in, m.out, y);
    return y;
  }
  g::Feed Weights(const std::vector<Mlp>& mlps) {
    Rows gate, up, down;
    for (const auto& m : mlps) {
      gate.push_back(m.gate.data);
      up.push_back(m.up.data);
      down.push_back(m.down.data);
    }
    const auto& m = mlps.front();
    return {Put(Flatten(gate)), Put(Flatten(up)), Put(Flatten(down)), m.gate.in, m.gate.out, m.down.out};
  }
};

static void TestHC(test::Tiny& gen) {
  Device dev;
  auto hc = gen.HC();
  Streams streams;
  for (auto& v : streams) v = gen.Random(gen.d);
  const auto branch = gen.Random(gen.d);
  const auto mix = MixStreams(hc, streams);
  auto* out = dev.Alloc(gen.d * 5);
  g::Ihc<<<1, 32>>>(dev.Put(Flatten(streams)), dev.Put(hc.fn.data), dev.Put(hc.base), dev.Put(hc.scale),
                     dev.Put(branch), gen.d, out);
  for (int i = 0; i < 4; ++i) Accumulate(streams[i], branch, mix.post[i]);
  dev.Near("iHC", out, Concat(mix.input, Flatten(streams)));
}

static void TestMoE(test::Tiny& gen) {
  Device dev;
  const auto x = gen.Random(gen.d);
  auto moe = gen.MoE(kExperts, kTop);
  for (auto& expert : moe.experts) {
    for (float& w : expert.gate.data) w *= 100;
    for (float& w : expert.up.data) w *= 100;
  }
  auto* input = dev.Put(x);
  auto* logits = dev.Linear(moe.router, input);
  auto* ids = dev.Alloc<int>(kTop);
  auto* weights = dev.Alloc(kTop);
  g::Route<<<8, 64>>>(logits, dev.Put(moe.bias), kExperts, kTop, ids);
  g::RouteWeights<<<1, 32>>>(logits, ids, kTop, weights);
  const auto selected = Route(moe.router(x), moe.bias, kTop);
  Require(dev.Get(ids, kTop) == selected.ids, "top-16");
  dev.Near("router", weights, selected.weights);
  auto* latent = dev.Linear(moe.reduce, input);
  auto* combined = dev.Alloc(moe.reduce.out);
  g::Experts<<<1, 32>>>(dev.Weights(moe.experts), latent, ids, weights, kTop, combined);
  auto* y = dev.Linear(moe.expand, combined);
  g::Shared<<<1, 32>>>(dev.Weights({moe.shared}), input, y);
  dev.Near("LatentMoE", y, moe(x), 1e-4f);
}

static void TestIndex(test::Tiny& gen) {
  Device dev;
  constexpr int dim = 128, heads = 16, groups = 514, pos = groups * 4 + 2;
  const auto values = gen.Batch(4, dim), gates = gen.Batch(4, dim), ape = gen.Batch(4, dim);
  auto* pool = dev.Alloc(dim);
  g::Pool4<<<2, 64>>>(dev.Put(Flatten(values)), dev.Put(Flatten(gates)), dev.Put(Flatten(ape)), dim, pool);
  dev.Near("pool4", pool, PoolGroup(values, gates, ape));
  const auto keys = gen.Batch(groups, dim);
  const auto q = gen.Random(heads * dim), hw = gen.Random(heads);
  auto* scores = dev.Alloc(groups);
  g::Scores<<<9, 64>>>(dev.Put(q), dev.Put(Flatten(keys)), dev.Put(hw), dim, heads, groups, scores);
  Vec oracle;
  for (const auto& key : keys) oracle.push_back(IndexScore(q, key, hw));
  dev.Near("index score", scores, oracle);
  auto* selected = dev.Alloc<int>(2048);
  g::Select<<<9, 64>>>(scores, pos, kGroups, selected);
  const auto ids = SelectGroups(oracle, pos);
  Require(dev.Get(selected, ids.size()) == ids, "511 prior groups plus causal tail");
}

static void TestMla(test::Tiny& gen, bool sparse) {
  Device dev;
  const auto mla = gen.Attention(sparse ? 2 : 4);
  LayerCache cache;
  Rows kv;
  for (int i = 0; i < 519; ++i) {
    cache.kv.push_back(mla.ProjectKv(gen.Random(gen.d), i, sparse ? 1e7 : 1e4));
    kv.push_back(Concat(cache.kv.back().latent, cache.kv.back().rotary));
  }
  const auto x = gen.Random(gen.d);
  auto q = mla.qb(Norm(mla.qa(x), mla.q_norm));
  RotateHeads(q, mla.heads, mla.rope, 518, sparse ? 1e7 : 1e4);
  const auto gates = mla.gate(x);
  cache.selected = sparse ? SelectGroups(gen.Random(129), 518, 12) : Sliding(518);
  auto* y = dev.Alloc(gates.size());
  g::MlaShape shape{mla.heads, mla.nope, mla.rope, mla.value_dim, mla.kvb.in};
  g::Attend<<<1, 32>>>(shape, dev.Put(q), dev.Put(Flatten(kv)), dev.Put(mla.kvb.data), dev.Put(mla.sinks),
                       dev.Put(gates), sparse ? dev.Put(cache.selected) : nullptr, int(cache.selected.size()), 518, y);
  dev.Near(sparse ? "sparse MLA" : "SWA-512", y, mla.Attend(q, gates, cache));
}

static void TestFullHash() {
  Device dev;
  Hy4FlashConfig config;
  std::unordered_set<int64_t> used;
  int64_t prime = 10312000;
  std::vector<int32_t> map(kVocab);
  std::iota(map.begin(), map.end(), 0);
  const auto* lookup = dev.Put(map);
  const TokenWindow tokens{120000, 119999, kPad};
  for (size_t i = 0; i < config.primes.size(); ++i) {
    for (auto& p : config.primes[i]) {
      prime = crucible::engram::FindNextPrime(prime, used);
      p = prime;
    }
    auto hash = MakeHash(config, i, map);
    const auto expected = hash.Rows(tokens);
    auto* rows = dev.Alloc<uint64_t>(16);
    g::Hash<<<1, 32>>>(dev.Put(tokens), lookup, dev.Put(hash.primes), dev.Put(hash.multipliers), rows);
    const auto actual = dev.Get(rows, 16);
    Require(std::equal(expected.begin(), expected.end(), actual.begin()), "full table row IDs");
  }
  std::cout << "Engram: 64 full-size row IDs match\n";
}

static void TestEngram(test::Tiny& gen, bool packed) {
  Device dev;
  Hy4FlashConfig config;
  config.primes[0].fill(17);
  std::vector<int32_t> map(kVocab);
  std::iota(map.begin(), map.end(), 0);
  std::swap(map[9], map[444]);
  const auto hash = MakeHash(config, 0, std::move(map));
  const TokenWindow history{9, 17, 35};
  const auto ids = hash.Rows(history);
  auto* selected = dev.Alloc<uint64_t>(16);
  g::Hash<<<1, 32>>>(dev.Put(history), dev.Put(hash.map), dev.Put(hash.primes), dev.Put(hash.multipliers), selected);
  const auto got = dev.Get(selected, 16);
  Require(std::equal(ids.begin(), ids.end(), got.begin()), "Engram hash");
  const int stride = packed ? kPackedWords : kChannels;
  std::vector<uint16_t> table(16 * 17 * stride);
  for (size_t i = 0; i < table.size(); ++i) {
    if (packed) table[i] = i % stride ? uint16_t(gen.rng()) : 0x3800;
    else table[i] = uint16_t(0x3e00 + gen.rng() % 512);
  }
  EngramRows rows, bias;
  for (int h = 0; h < 16; ++h) {
    for (auto& b : bias[h]) b = float(gen.rng() % 13) / 13;
    const auto* src = table.data() + ids[h] * stride;
    if (packed) rows[h] = DecodeK4(src, bias[h]);
    else std::transform(src, src + kChannels, rows[h].begin(), crucible::exl3_host::Bf16BitsToF32);
  }
  auto* out = dev.Alloc(kEngramHeads * kChannels);
  g::Gather<<<16, 96>>>(dev.Put(table), selected, dev.Put(Flatten(bias)), packed, out);
  dev.Near(packed ? "K4 gather" : "BF16 gather", out, Flatten(rows), 0);
}

static void TestDraft(test::Tiny& gen) {
  Device dev;
  auto draft = gen.Draft();
  const auto& f = draft.fusion;
  const auto seed = gen.Random(gen.d), mask = gen.Random(gen.d), h = gen.Random(gen.d);
  auto* slots = dev.Alloc(kSlots * gen.d);
  g::Fuse012<<<1, 64>>>(dev.Put(seed), dev.Put(mask), dev.Put(h), dev.Put(f.embed_norm), dev.Put(f.hidden_norm),
                        dev.Put(f.eh.data), dev.Put(Flatten(f.gates)), gen.d, slots);
  dev.Near("fuse012", slots, Flatten(f.Fuse012(seed, mask, h)));
  const auto& lc = draft.correction;
  const auto base = gen.Random(gen.vocab);
  const auto ref = lc.Apply(base, h, seed, 2);
  auto* input = dev.Alloc(2 * gen.d);
  g::ConcatNorm<<<1, 32>>>(dev.Put(h), dev.Put(seed), dev.Put(lc.hidden_norm), dev.Put(lc.embed_norm), gen.d, input);
  auto* low = dev.Alloc(kRank);
  g::LowRank<<<2, 64>>>(dev.Weights({lc.swiglu}), input, lc.scale[2], low);
  dev.Near("rank-128", low, ref.low);
  auto* corrected = dev.Alloc(gen.vocab + 1);
  g::Correct<<<1, 32>>>(dev.Put(base), low, dev.Put(h), dev.Put(lc.output.data), dev.Put(lc.confidence),
                        lc.bias, gen.d, gen.vocab, corrected);
  dev.Near("LC + confidence", corrected, Concat(ref.logits, Vec{ref.confidence}));
}

int main() try {
  hipDeviceProp_t properties{};
  Check(hipGetDeviceProperties(&properties, 0));
  std::cout << properties.gcnArchName << '\n';
  Require(std::string_view(properties.gcnArchName).starts_with("gfx1151"), "gfx1151");
  test::Tiny gen(123);
  TestHC(gen);
  TestMoE(gen);
  TestIndex(gen);
  TestMla(gen, false);
  TestMla(gen, true);
  TestFullHash();
  TestEngram(gen, false);
  TestEngram(gen, true);
  TestDraft(gen);
  Check(hipDeviceSynchronize());
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
