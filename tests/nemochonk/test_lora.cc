// SPDX-License-Identifier: Apache-2.0
// Host tests for NemoChonk PEFT LoRA adapters: the block map, the fail-closed loader, the digests, the placement, the
// host reference, its order with runtime ablation and the spill identity.
//
// An optional argument names a real adapter directory. The test then also loads it and prints a summary.
#include "../../engine/model/nemochonk/forward.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace crucible::nemochonk;

namespace {

// Blocks 32 to 38 cover every sublayer kind, and block 35 has no FFN.
static_assert(LoraMixerLayer(32) == 57 && LoraFfnLayer(32) == 58 && kPattern[57] == '*' && kPattern[58] == 'E');
static_assert(LoraMixerLayer(33) == 59 && LoraFfnLayer(33) == 60 && kPattern[59] == 'M' && kPattern[60] == 'E');
static_assert(LoraMixerLayer(34) == 61 && LoraFfnLayer(34) == 62 && kPattern[61] == 'M' && kPattern[62] == 'E');
static_assert(LoraMixerLayer(35) == 63 && LoraFfnLayer(35) == -1 && kPattern[63] == 'M');
static_assert(LoraMixerLayer(36) == 64 && LoraFfnLayer(36) == 65 && kPattern[64] == '*' && kPattern[65] == 'E');
static_assert(LoraMixerLayer(37) == 66 && LoraFfnLayer(37) == 67 && kPattern[66] == 'M' && kPattern[67] == 'E');
static_assert(LoraMixerLayer(38) == 68 && LoraFfnLayer(38) == 69 && kPattern[68] == 'M' && kPattern[69] == '-');
static_assert(LoraMixerLayer(0) == 0 && LoraFfnLayer(0) == 1 && LoraMixerLayer(39) == 70 && LoraFfnLayer(39) == 71);
static_assert(LoraMixerLayer(40) == -1 && LoraMixerLayer(-1) == -1);
static_assert(LoraShapeOf('*', LoraTarget::kQ) == LoraShape{3072, 4096});
static_assert(LoraShapeOf('*', LoraTarget::kK) == LoraShape{3072, 256});
static_assert(LoraShapeOf('*', LoraTarget::kV) == LoraShape{3072, 256});
static_assert(LoraShapeOf('*', LoraTarget::kO) == LoraShape{4096, 3072});
static_assert(LoraShapeOf('M', LoraTarget::kO) == LoraShape{1536, 3072});
static_assert(LoraShapeOf('M', LoraTarget::kQ) == LoraShape{});
static_assert(LoraShapeOf('E', LoraTarget::kW1) == LoraShape{3072, 4096});
static_assert(LoraShapeOf('E', LoraTarget::kW2) == LoraShape{4096, 3072});
static_assert(LoraShapeOf('E', LoraTarget::kDown) == LoraShape{3072, 768});
static_assert(LoraShapeOf('E', LoraTarget::kUp) == LoraShape{768, 3072});
static_assert(LoraShapeOf('-', LoraTarget::kW1) == LoraShape{3072, 12288});
static_assert(LoraShapeOf('-', LoraTarget::kW2) == LoraShape{12288, 3072});
static_assert(LoraShapeOf('-', LoraTarget::kUp) == LoraShape{} && LoraShapeOf('E', LoraTarget::kO) == LoraShape{});

// The engine interface. nemochonk_backend.h is written against these types.
static_assert(std::is_same_v<decltype(&Model::LoadLora), void (Model::*)(const std::string&, float)>);
static_assert(std::is_same_v<decltype(&Model::HasLora), bool (Model::*)() const>);
static_assert(std::is_same_v<decltype(&Model::LoraInfo), NemoLoraInfo (Model::*)() const>);
static_assert(std::is_same_v<decltype(&Model::LoraRuntimeFingerprint), std::string_view (Model::*)() const>);
static_assert(std::is_base_of_v<std::runtime_error, NemoLoraError>);
static_assert(std::is_same_v<decltype(&Network::LoadLora), void (Network::*)(const std::string&, float)>);

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    std::string name = (std::filesystem::temp_directory_path() / "nemochonk_lora_XXXXXX").string();
    if (!::mkdtemp(name.data())) throw std::runtime_error("cannot create a test directory");
    path = name;
  }
  ~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

void WriteFile(const std::filesystem::path& path, const void* data, size_t bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(static_cast<const char*>(data), std::streamsize(bytes));
  f.close();
  assert(f);
}

struct Tensor {
  std::string dtype;
  std::vector<int> shape;
  std::vector<uint8_t> bytes;
};

// Values with an eight-bit mantissa, so BF16 holds them exactly. mt19937 gives the same numbers on every platform.
Tensor Bf16(int rows, int cols, uint32_t seed) {
  std::mt19937 rng(seed);
  Tensor t{"BF16", {rows, cols}, std::vector<uint8_t>(size_t(rows) * size_t(cols) * 2)};
  for (size_t i = 0; i < t.bytes.size(); i += 2) {
    const auto bits = uint16_t(std::bit_cast<uint32_t>(float(int(rng() % 255) - 127) * 0x1p-12f) >> 16);
    std::memcpy(t.bytes.data() + i, &bits, 2);
  }
  return t;
}
void Put(Tensor& t, size_t index, uint16_t bits) { std::memcpy(t.bytes.data() + 2 * index, &bits, 2); }
uint16_t Get(const Tensor& t, size_t index) {
  uint16_t bits;
  std::memcpy(&bits, t.bytes.data() + 2 * index, 2);
  return bits;
}
void Zero(Tensor& t) { std::fill(t.bytes.begin(), t.bytes.end(), uint8_t{0}); }

struct Adapter {
  std::string type = "LORA", targets, ranks = "{}", alphas = "{}", extra;
  std::string alpha = "8.0", rslora = "true", r = "64";
  std::map<std::string, Tensor> tensors;
  bool reverse_payload = false;  // the payload order is free in safetensors

  std::string Config() const {
    return "{\"peft_type\":\"" + type + "\",\"r\":" + r + ",\"lora_alpha\":" + alpha + ",\"use_rslora\":" + rslora +
           ",\"bias\":\"none\",\"target_modules\":" + targets + ",\"rank_pattern\":" + ranks +
           ",\"alpha_pattern\":" + alphas + extra + "}";
  }
  std::vector<uint8_t> Weights() const {
    std::vector<const std::pair<const std::string, Tensor>*> order;
    for (const auto& entry : tensors) order.push_back(&entry);
    if (reverse_payload) std::reverse(order.begin(), order.end());
    std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
    size_t at = 0;
    for (const auto* entry : order) {
      const Tensor& t = entry->second;
      header += ",\"" + entry->first + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
      for (size_t i = 0; i < t.shape.size(); ++i) header += (i ? "," : "") + std::to_string(t.shape[i]);
      header += "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(at + t.bytes.size()) + "]}";
      at += t.bytes.size();
    }
    header += "}";
    while (header.size() % 8) header += ' ';
    std::vector<uint8_t> out(8);
    for (int i = 0; i < 8; ++i) out[size_t(i)] = uint8_t(uint64_t(header.size()) >> (8 * i));
    out.insert(out.end(), header.begin(), header.end());
    for (const auto* entry : order) out.insert(out.end(), entry->second.bytes.begin(), entry->second.bytes.end());
    return out;
  }
  void Write(const std::filesystem::path& dir) const {
    std::filesystem::create_directories(dir);
    const std::string config = Config();
    const auto weights = Weights();
    WriteFile(dir / "adapter_config.json", config.data(), config.size());
    WriteFile(dir / "adapter_model.safetensors", weights.data(), weights.size());
  }
  NemoLoraHost Load(float scale = 1.f) const {
    const TempDir dir;
    Write(dir.path);
    return LoadNemoLoraHost(dir.path.string(), scale, 16384);
  }
};

const std::string kPrefix = "base_model.model.";

void AddPair(Adapter& adapter, const std::string& module, int in, int out, int rank, uint32_t seed) {
  adapter.tensors[kPrefix + module + ".lora_A.weight"] = Bf16(rank, in, seed);
  adapter.tensors[kPrefix + module + ".lora_B.weight"] = Bf16(out, rank, seed + 1000);
}

struct Expected {
  std::string module;
  int layer;
  LoraTarget target;
  int in, out, rank;
  double eff;
};

// The 29 pairs of a real Mistral 5 Nano adapter: seven blocks, three ranks, rsLoRA and one alpha override.
std::vector<Expected> SampleModules() {
  const double r8 = 8.0 / std::sqrt(8.0), r64 = 8.0 / std::sqrt(64.0), r32 = 6.0 / std::sqrt(32.0);
  std::vector<Expected> out;
  const auto moe = [&](int block, int layer) {
    const std::string p = "layers." + std::to_string(block) + ".ffn.";
    out.push_back({p + "shared_w1", layer, LoraTarget::kW1, 3072, 4096, 8, r8});
    out.push_back({p + "shared_w2", layer, LoraTarget::kW2, 4096, 3072, 64, r64});
    out.push_back({p + "routed_expert_down_proj", layer, LoraTarget::kDown, 3072, 768, 8, r8});
    out.push_back({p + "routed_expert_up_proj", layer, LoraTarget::kUp, 768, 3072, 8, r8});
  };
  const auto dsa = [&](int block, int layer) {
    const std::string p = "layers." + std::to_string(block) + ".self_attn.";
    out.push_back({p + "q_proj", layer, LoraTarget::kQ, 3072, 4096, 8, r8});
    out.push_back({p + "v_proj", layer, LoraTarget::kV, 3072, 256, 8, r8});
  };
  const auto gdp = [&](int block, int layer) {
    out.push_back({"layers." + std::to_string(block) + ".self_attn.o_proj", layer, LoraTarget::kO, 1536, 3072, 8, r8});
  };
  dsa(32, 57), moe(32, 58);
  gdp(33, 59), moe(33, 60);
  gdp(34, 61), moe(34, 62);
  gdp(35, 63);
  dsa(36, 64), moe(36, 65);
  gdp(37, 66), moe(37, 67);
  out.push_back({"layers.38.ffn.w2", 69, LoraTarget::kW2, 12288, 3072, 32, r32});
  return out;
}

Adapter SampleAdapter() {
  Adapter adapter;
  adapter.targets = R"(["q_proj","v_proj","o_proj","shared_w1","shared_w2","routed_expert_down_proj",)"
                    R"("routed_expert_up_proj","w2"])";
  std::string ranks;
  uint32_t seed = 1;
  for (const Expected& e : SampleModules()) {
    AddPair(adapter, e.module, e.in, e.out, e.rank, seed++);
    if (e.rank != 64) ranks += (ranks.empty() ? "{\"" : ",\"") + e.module + "\":" + std::to_string(e.rank);
  }
  adapter.ranks = ranks + "}";
  adapter.alphas = R"({"layers.38.ffn.w2":6.0})";
  return adapter;
}

// One GDP pair, for the cases that need only a valid adapter.
Adapter SmallAdapter(int rank = 4) {
  Adapter adapter;
  adapter.r = std::to_string(rank);
  adapter.targets = R"(["o_proj"])";
  AddPair(adapter, "layers.33.self_attn.o_proj", 1536, 3072, rank, 7);
  return adapter;
}

void CheckSample() {
  const Adapter adapter = SampleAdapter();
  const auto expected = SampleModules();
  assert(expected.size() == 29 && adapter.tensors.size() == 58);
  const TempDir root;
  adapter.Write(root.path / "flat");
  adapter.Write(root.path / "nested" / "peft");

  const NemoLoraInfo seen = InspectNemoLora((root.path / "flat").string(), 0.85f);
  assert(!seen.loaded() && seen.runtime_fp.empty() && seen.active_modules == 0);
  assert(seen.registered_modules == 29 && seen.rank == 64 && seen.scale == 0.85f);

  const NemoLoraHost host = LoadNemoLoraHost((root.path / "flat").string(), 1.f, 16384);
  const NemoLoraInfo& info = host.info;
  assert(info.loaded() && info.sha256.size() == 64 && info.runtime_fp.size() == 64);
  assert(info.registered_modules == 29 && info.active_modules == 29 && info.rank == 64 && info.scale == 1.f);
  assert(info.estimated_bytes == seen.estimated_bytes);
  const NemoLoraInfo nested = InspectNemoLora((root.path / "nested").string());
  assert(nested.registered_modules == 29 && nested.estimated_bytes == info.estimated_bytes);
  assert(LoadNemoLoraHost((root.path / "nested").string(), 1.f, 16384).info.runtime_fp == info.runtime_fp);

  const auto arena = PlaceNemoLora<Buffer>(host, 16384);
  assert(arena && arena->rows == 16384 && arena->mid && arena->raw_x);
  assert(host.modules.size() == expected.size());
  uint64_t weight_bytes = 0;
  int placed = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const Expected& e = expected[i];
    const NemoLoraModule& m = host.modules[i];  // both lists are in sublayer order, then target order
    assert(m.layer == e.layer && m.target == e.target && m.active && m.rank == e.rank);
    assert(BlockOfLayer(size_t(m.layer)) == m.block);
    assert((m.shape == LoraShape{e.in, e.out}) && m.eff == float(e.eff));
    const LoraView& v = arena->layers[size_t(e.layer)][e.target];
    assert(v && v.in == e.in && v.out == e.out && v.rank == e.rank && v.eff == float(e.eff));
    const Tensor& a = adapter.tensors.at(kPrefix + e.module + ".lora_A.weight");
    const Tensor& b = adapter.tensors.at(kPrefix + e.module + ".lora_B.weight");
    assert(std::memcmp(v.a, a.bytes.data(), a.bytes.size()) == 0);
    for (int o = 0; o < e.out; ++o)
      for (int k = 0; k < e.rank; ++k)
        assert(v.b[size_t(k) * size_t(e.out) + size_t(o)] == Get(b, size_t(o) * size_t(e.rank) + size_t(k)));
    weight_bytes += a.bytes.size() + b.bytes.size();
  }
  for (const LoraLayer& layer : arena->layers)
    for (const LoraView& v : layer.views) placed += bool(v);
  assert(placed == 29);
  // FP32 rank results for the longest prompt pass, and the raw W1 input of one fused decode pass.
  const uint64_t scratch = uint64_t(16384) * 64 * 4 + uint64_t(16) * 3072 * 4;
  assert(info.estimated_bytes >= scratch + weight_bytes && info.estimated_bytes <= scratch + weight_bytes + 256 * 60);

  // Every scale goes into each module before the rounding to FP32.
  const NemoLoraHost scaled = LoadNemoLoraHost((root.path / "flat").string(), 0.85f, 16384);
  for (size_t i = 0; i < expected.size(); ++i) {
    const double alpha = expected[i].layer == 69 ? 6.0 : 8.0;
    assert(scaled.modules[i].eff == float(double(0.85f) * alpha / std::sqrt(double(expected[i].rank))));
  }
  assert(scaled.info.sha256 == info.sha256 && scaled.info.runtime_fp != info.runtime_fp && scaled.info.scale == 0.85f);
}

// The modules that the sample does not have: DSA k_proj and o_proj, dense w1, and plain LoRA scaling.
void CheckOtherTargets() {
  Adapter adapter;
  adapter.r = "3";
  adapter.rslora = "false";
  adapter.alpha = "6";
  adapter.targets = R"(["self_attn.k_proj","o_proj","ffn.w1"])";
  AddPair(adapter, "layers.32.self_attn.k_proj", 3072, 256, 3, 1);
  AddPair(adapter, "layers.32.self_attn.o_proj", 4096, 3072, 3, 2);
  AddPair(adapter, "layers.0.ffn.w1", 3072, 12288, 3, 3);
  AddPair(adapter, "layers.39.ffn.w1", 3072, 12288, 3, 4);
  const NemoLoraHost host = adapter.Load();
  assert(host.modules.size() == 4 && host.info.rank == 3);
  assert(host.modules[0].layer == 1 && host.modules[0].target == LoraTarget::kW1);
  assert(host.modules[1].layer == 57 && host.modules[1].target == LoraTarget::kK);
  assert(host.modules[2].layer == 57 && host.modules[2].target == LoraTarget::kO && host.modules[2].shape.in == 4096);
  assert(host.modules[3].layer == 71 && host.modules[3].target == LoraTarget::kW1);
  for (const auto& m : host.modules) assert(m.eff == 2.f);
}

void CheckDigests() {
  const Adapter base = SmallAdapter();
  const NemoLoraInfo info = base.Load().info;
  // Fixed digests. A change would invalidate every stored cache and every published adapter digest.
  assert(info.sha256 == "ca01e5a5a57f76dc7e7b8122cf856ffaf552ca73108d4a4adfa3495667a997e4");
  assert(info.runtime_fp == "b320de039998d47941d5e6dadc5ccf8d0258b56af7d292956322dd9ea2e0e1a7");

  // The spelling of names and the payload order do not change the adapter.
  Adapter same = base;
  same.reverse_payload = true;
  same.targets = R"(["self_attn.o_proj"])";
  assert(same.Load().info.sha256 == info.sha256);
  for (const std::string prefix : {"", "base_model.model.model.", "base_model.model.language_model.",
                                   "base_model.model.model.language_model."}) {
    same.tensors.clear();
    for (const auto& [name, t] : base.tensors) same.tensors[prefix + name.substr(kPrefix.size())] = t;
    assert(same.Load().info.sha256 == info.sha256);
  }
  same.tensors.clear();
  for (const auto& [name, t] : base.tensors) same.tensors[name.substr(0, name.size() - 6) + "default.weight"] = t;
  assert(same.Load().info.sha256 == info.sha256);

  const auto differs = [&](const std::function<void(Adapter&)>& change) {
    Adapter other = base;
    change(other);
    const NemoLoraInfo got = other.Load().info;
    assert(got.sha256 != info.sha256 && got.runtime_fp != info.runtime_fp);
  };
  differs([](Adapter& a) { a.alpha = "9"; });
  differs([](Adapter& a) { a.rslora = "false"; });
  differs([](Adapter& a) { a.tensors.begin()->second.bytes[0] ^= 1; });
  differs([](Adapter& a) { a.tensors.rbegin()->second.bytes[0] ^= 1; });
  differs([](Adapter& a) {
    std::map<std::string, Tensor> moved;
    for (auto& [name, t] : a.tensors) moved[std::string(name).replace(name.find("33"), 2, "34")] = t;
    a.tensors = std::move(moved);
  });
  assert(base.Load(0.5f).info.sha256 == info.sha256 && base.Load(0.5f).info.runtime_fp != info.runtime_fp);
}

void CheckInactive() {
  for (const char* matrix : {".lora_A.weight", ".lora_B.weight"}) {
    Adapter adapter = SmallAdapter();
    Zero(adapter.tensors.at(kPrefix + "layers.33.self_attn.o_proj" + matrix));
    const NemoLoraHost host = adapter.Load();
    assert(host.info.loaded() && host.info.runtime_fp.empty());
    assert(host.info.active_modules == 0 && host.info.registered_modules == 1 && host.info.estimated_bytes == 0);
    assert(!PlaceNemoLora<Buffer>(host, 16384));
  }
  {  // Negative zero is zero.
    Adapter adapter = SmallAdapter();
    Tensor& b = adapter.tensors.at(kPrefix + "layers.33.self_attn.o_proj.lora_B.weight");
    for (size_t i = 0; i < b.bytes.size() / 2; ++i) Put(b, i, 0x8000);
    assert(adapter.Load().info.active_modules == 0);
  }
  {  // An inactive module next to an active one takes no memory.
    Adapter adapter = SmallAdapter();
    const uint64_t one = adapter.Load().info.estimated_bytes;
    AddPair(adapter, "layers.34.self_attn.o_proj", 1536, 3072, 4, 9);
    Zero(adapter.tensors.at(kPrefix + "layers.34.self_attn.o_proj.lora_B.weight"));
    const NemoLoraHost host = adapter.Load();
    assert(host.info.active_modules == 1 && host.info.registered_modules == 2 && host.info.estimated_bytes == one);
    const auto arena = PlaceNemoLora<Buffer>(host, 16384);
    assert(arena->layers[59].Any() && !arena->layers[61].Any());
    assert(!arena->raw_x);  // no W1 module
  }
}

template <class F>
void ExpectError(const char* label, const char* text, F&& run) {
  try {
    run();
  } catch (const NemoLoraError& e) {
    if (std::strstr(e.what(), text)) return;
    std::fprintf(stderr, "FAIL %s: '%s' does not contain '%s'\n", label, e.what(), text);
    std::abort();
  }
  std::fprintf(stderr, "FAIL %s: accepted\n", label);
  std::abort();
}

// Both entry points must refuse the adapter. Inspect is what admission control sees.
void Refuse(const char* label, const char* text, const Adapter& adapter, float scale = 1.f) {
  const TempDir dir;
  adapter.Write(dir.path);
  ExpectError(label, text, [&] { (void)InspectNemoLora(dir.path.string(), scale); });
  ExpectError(label, text, [&] { (void)LoadNemoLoraHost(dir.path.string(), scale, 16384); });
}

void CheckRefusedConfigs() {
  const auto with = [](const std::function<void(Adapter&)>& change) {
    Adapter adapter = SmallAdapter();
    change(adapter);
    return adapter;
  };
  const float inf = std::numeric_limits<float>::infinity();
  for (const float scale : {0.f, -0.f, -1.f, inf, -inf, std::numeric_limits<float>::quiet_NaN()})
    Refuse("scale", "scale must be finite", SmallAdapter(), scale);
  Refuse("tiny scale", "outside the FP32 range", SmallAdapter(), std::numeric_limits<float>::denorm_min());
  Refuse("large scale", "outside the FP32 range", with([](Adapter& a) { a.alpha = "1e30"; }), 1e30f);

  Refuse("peft_type", "", with([](Adapter& a) { a.type = "LOHA"; }));
  Refuse("rank 0", "rank r", with([](Adapter& a) { a.r = "0"; }));
  Refuse("alpha 0", "lora_alpha", with([](Adapter& a) { a.alpha = "0"; }));
  Refuse("alpha < 0", "lora_alpha", with([](Adapter& a) { a.alpha = "-8"; }));
  Refuse("DoRA", "DoRA", with([](Adapter& a) { a.extra = R"(,"use_dora":true)"; }));
  Refuse("fan_in_fan_out", "fan_in_fan_out", with([](Adapter& a) { a.extra = R"(,"fan_in_fan_out":true)"; }));
  Refuse("modules_to_save", "modules_to_save", with([](Adapter& a) { a.extra = R"(,"modules_to_save":["lm_head"])"; }));
  Refuse("layers", "layers_to_transform", with([](Adapter& a) { a.extra = R"(,"layers_to_transform":[32,34])"; }));
  Refuse("truncated JSON", "", with([](Adapter& a) { a.extra = ",\"x\":"; }));

  // Names must be literal, used and unambiguous.
  Refuse("regex target", "literal module name", with([](Adapter& a) { a.targets = R"([".*o_proj"])"; }));
  Refuse("target keyword", "literal module name", with([](Adapter& a) { a.targets = R"("all-linear")"; }));
  Refuse("unlisted module", "not in target_modules", with([](Adapter& a) { a.targets = R"(["q_proj"])"; }));
  Refuse("partial name", "not in target_modules", with([](Adapter& a) { a.targets = R"(["proj"])"; }));
  Refuse("unused target", "matches no tensor", with([](Adapter& a) { a.targets = R"(["o_proj","v_proj"])"; }));
  for (const bool alpha : {false, true}) {
    const auto pattern = [&](const char* json) {
      return with([&](Adapter& a) { (alpha ? a.alphas : a.ranks) = json; });
    };
    Refuse("regex key", "literal module name", pattern(R"({"layers.(33|34).self_attn.o_proj":4})"));
    Refuse("anchored key", "literal module name", pattern(R"({"^layers.33.self_attn.o_proj":4})"));
    Refuse("unused key", "matches no tensor", pattern(R"({"layers.34.self_attn.o_proj":4})"));
    Refuse("partial key", "matches no tensor", pattern(R"({"proj":4})"));
    Refuse("ambiguous keys", "both match", pattern(R"({"o_proj":4,"layers.33.self_attn.o_proj":4})"));
    Refuse("duplicate key", "duplicate", pattern(R"({"o_proj":4,"o_proj":4})"));
    Refuse("zero value", "out of range", pattern(R"({"o_proj":0})"));
    Refuse("negative value", "out of range", pattern(R"({"o_proj":-4})"));
    Refuse("string value", "", pattern(R"({"o_proj":"4"})"));
    Refuse("array pattern", "", pattern(R"(["o_proj"])"));
  }
  Refuse("rank pattern shape", "", with([](Adapter& a) { a.ranks = R"({"o_proj":8})"; }));
}

void CheckRefusedTensors() {
  const auto only = [](const std::string& module, const char* targets, int in, int out) {
    Adapter adapter;
    adapter.r = "2";
    adapter.targets = targets;
    AddPair(adapter, module, in, out, 2, 3);
    return adapter;
  };
  // Modules outside the target layers.
  Refuse("lm_head", "no lm_head", only("lm_head", R"(["lm_head"])", 3072, 131072));
  Refuse("mtp", "no lm_head, mtp", only("mtp.layers.0.ffn.w1", R"(["w1"])", 3072, 12288));
  Refuse("vision", "no lm_head, mtp or vision",
         only("vision_tower.layers.0.self_attn.o_proj", R"(["o_proj"])", 1536, 3072));
  Refuse("block 40", "block number", only("layers.40.self_attn.o_proj", R"(["o_proj"])", 1536, 3072));
  Refuse("block 033", "block number", only("layers.033.self_attn.o_proj", R"(["o_proj"])", 1536, 3072));
  Refuse("no block", "block number", only("layers.self_attn.o_proj", R"(["o_proj"])", 1536, 3072));
  // Modules of a target layer that take no adapter.
  Refuse("gate", "not a supported", only("layers.33.ffn.gate", R"(["gate"])", 3072, 512));
  Refuse("expert", "not a supported", only("layers.33.ffn.experts.0.w1", R"(["w1"])", 768, 3072));
  Refuse("norm", "not a supported", only("layers.33.input_layernorm", R"(["input_layernorm"])", 3072, 3072));
  // The right name on the wrong kind of block.
  for (const char* name : {"q_proj", "k_proj", "v_proj"}) {
    const std::string targets = std::string("[\"") + name + "\"]";
    const int out = name[0] == 'q' ? 4096 : 256;
    Refuse("GDP q/k/v", "GDP mixer", only(std::string("layers.33.self_attn.") + name, targets.c_str(), 3072, out));
  }
  Refuse("dense name on MoE", "is MoE", only("layers.33.ffn.w1", R"(["w1"])", 3072, 12288));
  Refuse("MoE name on dense", "is dense", only("layers.38.ffn.shared_w1", R"(["shared_w1"])", 3072, 4096));
  Refuse("down on dense", "is dense", only("layers.38.ffn.routed_expert_down_proj", R"(["routed_expert_down_proj"])", 3072, 768));
  Refuse("FFN of block 35", "no FFN", only("layers.35.ffn.shared_w1", R"(["shared_w1"])", 3072, 4096));
  // The shape of a GDP output projection is not the shape of a DSA one.
  Refuse("DSA shape on GDP", "", only("layers.33.self_attn.o_proj", R"(["o_proj"])", 4096, 3072));
  Refuse("GDP shape on DSA", "", only("layers.32.self_attn.o_proj", R"(["o_proj"])", 1536, 3072));
  Refuse("swapped shape", "", only("layers.33.self_attn.o_proj", R"(["o_proj"])", 3072, 1536));

  const std::string a_name = kPrefix + "layers.33.self_attn.o_proj.lora_A.weight";
  const std::string b_name = kPrefix + "layers.33.self_attn.o_proj.lora_B.weight";
  for (const std::string& name : {a_name, b_name}) {
    Adapter adapter = SmallAdapter();
    adapter.tensors.erase(name);
    Refuse("missing matrix", "needs both", adapter);
  }
  for (const char* dtype : {"F16", "I16"}) {
    Adapter adapter = SmallAdapter();
    adapter.tensors.at(a_name).dtype = dtype;
    Refuse("dtype", "", adapter);
  }
  {
    Adapter adapter = SmallAdapter();
    Tensor& a = adapter.tensors.at(a_name);
    a.dtype = "F32";
    a.bytes.resize(a.bytes.size() * 2);
    Refuse("F32", "must be BF16", adapter);
  }
  {
    Adapter adapter = SmallAdapter();
    adapter.tensors.at(a_name).shape = {4, 1536, 1};
    Refuse("three dimensions", "", adapter);
  }
  {
    Adapter adapter = SmallAdapter();
    adapter.tensors.clear();
    Refuse("no tensors", "no LoRA tensors", adapter);
  }
  {  // One module under two names.
    Adapter adapter = SmallAdapter();
    AddPair(adapter, "model.layers.33.self_attn.o_proj", 1536, 3072, 4, 5);
    Refuse("two names", "same NemoChonk module", adapter);
  }
  {
    Adapter adapter = SmallAdapter();
    adapter.tensors[kPrefix + "layers.33.self_attn.o_proj.lora_A.default.weight"] = Bf16(4, 1536, 5);
    Refuse("two suffixes", "same matrix", adapter);
  }
  for (const char* suffix : {".lora_B.bias", ".lora_magnitude_vector", ".weight"}) {
    Adapter adapter = SmallAdapter();
    adapter.tensors[kPrefix + "layers.33.self_attn.o_proj" + suffix] = Bf16(1, 3072, 5);
    Refuse("other tensor", "unsupported tensor", adapter);
  }
}

// Only a load reads the values. It checks both matrices, also if the other one is zero.
void CheckRefusedValues() {
  const std::string module = kPrefix + "layers.33.self_attn.o_proj.lora_";
  for (const char* bad : {"A", "B"})
    for (const bool zero_other : {false, true})
      for (const uint16_t bits : {uint16_t{0x7fc0}, uint16_t{0x7f80}, uint16_t{0xff80}, uint16_t{0xffff}}) {
        Adapter adapter = SmallAdapter();
        Tensor& t = adapter.tensors.at(module + bad + ".weight");
        if (zero_other) Zero(adapter.tensors.at(module + (*bad == 'A' ? "B" : "A") + ".weight"));
        Put(t, t.bytes.size() / 2 - 1, bits);
        const TempDir dir;
        adapter.Write(dir.path);
        assert(InspectNemoLora(dir.path.string()).registered_modules == 1);
        ExpectError("non-finite value", "", [&] { (void)LoadNemoLoraHost(dir.path.string(), 1.f, 16384); });
      }
}

void CheckRefusedFiles() {
  const auto refuse = [](const char* label, const std::filesystem::path& path) {
    ExpectError(label, "NemoChonk LoRA: ", [&] { (void)InspectNemoLora(path.string()); });
    ExpectError(label, "NemoChonk LoRA: ", [&] { (void)LoadNemoLoraHost(path.string(), 1.f, 16384); });
  };
  const TempDir dir;
  refuse("empty path", "");
  refuse("missing directory", dir.path / "none");
  refuse("empty directory", dir.path);
  SmallAdapter().Write(dir.path);
  (void)InspectNemoLora(dir.path.string());
  refuse("file path", dir.path / "adapter_config.json");
  refuse("parent component", dir.path / ".." / dir.path.filename());

  const auto file = dir.path / "adapter_model.safetensors";
  const auto good = SmallAdapter().Weights();
  for (const size_t bytes : {size_t{0}, size_t{7}, size_t{8}, size_t{40}, good.size() - 1}) {
    WriteFile(file, good.data(), bytes);
    refuse("truncated weights", dir.path);
  }
  auto bad = good;
  bad.push_back(0);
  WriteFile(file, bad.data(), bad.size());
  refuse("trailing bytes", dir.path);
  bad = good;
  std::fill(bad.begin(), bad.begin() + 8, uint8_t{0xff});
  WriteFile(file, bad.data(), bad.size());
  refuse("header length", dir.path);
  WriteFile(file, good.data(), good.size());
  std::filesystem::remove(dir.path / "adapter_config.json");
  refuse("no config", dir.path);
}

// Allocation failure must leave no arena and no leak.
struct FullBuffer {
  static inline int alive = 0;
  FullBuffer() { ++alive; }
  ~FullBuffer() { --alive; }
  FullBuffer(const FullBuffer&) = delete;
  FullBuffer& operator=(const FullBuffer&) = delete;
  bool TryAllocate(size_t) noexcept { return false; }
  uint8_t* Data() const { return nullptr; }
  static void Upload(void*, const void*, size_t) { std::abort(); }
};
void CheckAllocationFailure() {
  const NemoLoraHost host = SmallAdapter().Load();
  ExpectError("allocation", "cannot allocate", [&] { (void)PlaceNemoLora<FullBuffer>(host, 16384); });
  assert(FullBuffer::alive == 0);
  ExpectError("row limit", "row limit", [&] { (void)PlaceNemoLora<Buffer>(host, 0); });
}

std::vector<float> Inputs(int rows, int width, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> x(size_t(rows) * size_t(width));
  for (float& v : x) v = RoundBf(float(int(rng() % 4097) - 2048) * 0x1p-10f);
  return x;
}

// One module with its own weights.
struct Module {
  std::vector<uint16_t> a, b;
  LoraView view;
  Module(LoraShape shape, int rank, float eff, uint32_t seed) {
    const Tensor ta = Bf16(rank, shape.in, seed), tb = Bf16(rank, shape.out, seed + 1);
    a.resize(ta.bytes.size() / 2);
    b.resize(tb.bytes.size() / 2);
    std::memcpy(a.data(), ta.bytes.data(), ta.bytes.size());
    std::memcpy(b.data(), tb.bytes.data(), tb.bytes.size());
    view = {a.data(), b.data(), shape.in, shape.out, rank, eff};
  }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
  void Add(const float* x, float* y, int rows, bool round = true) const {
    std::vector<float> mid(size_t((rows + kLoraMidRows - 1) / kLoraMidRows * kLoraMidRows) * size_t(view.rank), NAN);
    LoraProjectACpu(x, rows, view, mid.data());
    LoraAddBCpu(mid.data(), rows, view, y, round);
  }
  // The exact delta, before any rounding of the sum.
  std::vector<double> Delta(const float* x, int rows) const {
    std::vector<double> out(size_t(rows) * size_t(view.out));
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < view.rank; ++k) {
        double mid = 0;
        for (int i = 0; i < view.in; ++i)
          mid += double(x[size_t(r) * size_t(view.in) + size_t(i)]) * double(UnpackBf(view.a[size_t(k) * size_t(view.in) + size_t(i)]));
        for (int o = 0; o < view.out; ++o)
          out[size_t(r) * size_t(view.out) + size_t(o)] += double(view.eff) * mid * double(UnpackBf(view.b[size_t(k) * size_t(view.out) + size_t(o)]));
      }
    return out;
  }
};

// Every index of the rank buffer is used once.
void CheckMidIndex() {
  for (const int rank : {1, 5, 64}) {
    std::vector<int> hits(size_t(24 * rank));
    for (int r = 0; r < 24; ++r)
      for (int k = 0; k < rank; ++k) ++hits.at(LoraMidIndex(r, k, rank));
    assert(std::all_of(hits.begin(), hits.end(), [](int n) { return n == 1; }));
  }
}

// The host reference against double precision, for every module shape.
void CheckReference() {
  constexpr LoraShape kShapes[] = {{3072, 4096}, {3072, 256}, {4096, 3072}, {1536, 3072},
                                   {3072, 768},  {768, 3072}, {3072, 12288}, {12288, 3072}};
  constexpr int rows = 11;
  for (const LoraShape shape : kShapes)
    for (const int rank : {1, 3, 8}) {
      const Module m(shape, rank, 2.8284271f, uint32_t(shape.in + shape.out + rank));
      const auto x = Inputs(rows, shape.in, 5);
      const auto base = Inputs(rows, shape.out, 6);
      const auto delta = m.Delta(x.data(), rows);
      auto rounded = base, raw = base;
      m.Add(x.data(), rounded.data(), rows);
      m.Add(x.data(), raw.data(), rows, false);
      double peak = 0;
      for (const double d : delta) peak = std::max(peak, std::fabs(d));
      assert(peak > 0);
      for (size_t i = 0; i < base.size(); ++i) {
        assert(std::fabs(double(raw[i]) - (double(base[i]) + delta[i])) <= 2e-5 * (peak + std::fabs(double(base[i]))));
        assert(std::bit_cast<uint32_t>(rounded[i]) == std::bit_cast<uint32_t>(RoundBf(raw[i])));
      }
      // A row gives the same bits alone and in a batch.
      for (const int step : {1, 4, 9}) {
        auto split = base;
        for (int r = 0; r < rows; r += step)
          m.Add(x.data() + size_t(r) * size_t(shape.in), split.data() + size_t(r) * size_t(shape.out), std::min(step, rows - r));
        assert(std::memcmp(split.data(), rounded.data(), split.size() * sizeof(float)) == 0);
      }
    }
}

// An adapter gives the result of the merged weight W + eff * B A.
void CheckMergedWeight() {
  constexpr LoraShape shape{1536, 3072};
  constexpr int rows = 3;
  const Module m(shape, 8, 1.5f, 77);
  const Tensor w = Bf16(shape.out, shape.in, 78);
  const auto x = Inputs(rows, shape.in, 79);
  std::vector<float> y(size_t(rows) * size_t(shape.out));
  std::vector<double> merged(y.size()), plain(y.size());
  std::vector<double> row(static_cast<size_t>(shape.in));
  for (int o = 0; o < shape.out; ++o) {
    for (int i = 0; i < shape.in; ++i) row[size_t(i)] = double(UnpackBf(Get(w, size_t(o) * size_t(shape.in) + size_t(i))));
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < shape.in; ++i)
        plain[size_t(r) * size_t(shape.out) + size_t(o)] += row[size_t(i)] * double(x[size_t(r) * size_t(shape.in) + size_t(i)]);
    for (int k = 0; k < m.view.rank; ++k) {
      const double b = double(m.view.eff) * double(UnpackBf(m.b[size_t(k) * size_t(shape.out) + size_t(o)]));
      for (int i = 0; i < shape.in; ++i) row[size_t(i)] += b * double(UnpackBf(m.a[size_t(k) * size_t(shape.in) + size_t(i)]));
    }
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < shape.in; ++i)
        merged[size_t(r) * size_t(shape.out) + size_t(o)] += row[size_t(i)] * double(x[size_t(r) * size_t(shape.in) + size_t(i)]);
  }
  for (size_t i = 0; i < y.size(); ++i) y[i] = RoundBf(float(plain[i]));
  m.Add(x.data(), y.data(), rows);
  double peak = 0, change = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    peak = std::max(peak, std::fabs(merged[i]));
    change = std::max(change, std::fabs(merged[i] - plain[i]));
  }
  // The base and the sum each round to BF16 once: two half steps of 2^-8 relative to the larger value.
  for (size_t i = 0; i < y.size(); ++i) assert(std::fabs(double(y[i]) - merged[i]) <= peak * 0x1p-7);
  assert(change > peak * 0x1p-5);  // the adapter is not lost in the tolerance
}

void CheckScale() {
  constexpr LoraShape shape{768, 3072};
  constexpr int rows = 5;
  const Module full(shape, 8, 2.8284271f, 31), scaled(shape, 8, 0.85f * 2.8284271f, 31);
  const auto x = Inputs(rows, shape.in, 32);
  std::vector<float> one(size_t(rows) * size_t(shape.out)), part(one.size());
  full.Add(x.data(), one.data(), rows, false);
  scaled.Add(x.data(), part.data(), rows, false);
  float peak = 0;
  for (const float v : one) peak = std::max(peak, std::fabs(v));
  for (size_t i = 0; i < one.size(); ++i) assert(std::fabs(part[i] - 0.85f * one[i]) <= 1e-6f * peak);
}

// A MoE layer writes base + adapter for both branches, then the ablation, then the residual. The adapter must not put
// the ablated direction back.
void CheckAblationOrder() {
  constexpr int rows = 4;
  std::vector<float> basis(static_cast<size_t>(kWidth));
  for (int i = 0; i < kWidth; ++i) basis[size_t(i)] = (i % 3 ? 1.f : -1.f) / std::sqrt(float(kWidth));
  const float strength = 1.f;
  const Module up({768, 3072}, 8, 2.8284271f, 41), w2({4096, 3072}, 64, 1.f, 43);
  const auto mixture = Inputs(rows, 768, 44), shared = Inputs(rows, 4096, 45);
  auto routed = Inputs(rows, kWidth, 46), update = Inputs(rows, kWidth, 47);
  const auto stock_routed = routed, stock_update = update;
  up.Add(mixture.data(), routed.data(), rows);
  w2.Add(shared.data(), update.data(), rows);
  const auto delta_up = up.Delta(mixture.data(), rows), delta_w2 = w2.Delta(shared.data(), rows);

  std::vector<float> sum(update.size());
  for (size_t i = 0; i < sum.size(); ++i) sum[i] = update[i] + routed[i];
  const auto adapted = sum;
  AblateNemoBatchCpu(sum.data(), rows, basis.data(), &strength, 1, 0);
  for (int r = 0; r < rows; ++r) {
    double before = 0, after = 0, early = 0, norm = 0;
    for (int d = 0; d < kWidth; ++d) {
      const size_t i = size_t(r) * size_t(kWidth) + size_t(d);
      const double b = double(basis[size_t(d)]);
      before += b * double(adapted[i]);
      after += b * double(sum[i]);
      early += b * (delta_up[i] + delta_w2[i]);  // what stays if the adapter came after the ablation
      norm += double(adapted[i]) * double(adapted[i]);
    }
    assert(std::fabs(after) <= 1e-5 * std::sqrt(norm));
    assert(std::fabs(before) > 1e-3 && std::fabs(early) > 1e-3);
  }
  // A stock row in a mixed batch keeps the adapter and skips only the ablation.
  auto mixed = adapted;
  AblateNemoBatchCpu(mixed.data(), rows, basis.data(), &strength, 1, 0b0101);
  for (int r = 0; r < rows; ++r) {
    const auto& want = r % 2 ? sum : adapted;
    assert(std::memcmp(mixed.data() + size_t(r) * size_t(kWidth), want.data() + size_t(r) * size_t(kWidth),
                       size_t(kWidth) * sizeof(float)) == 0);
  }
  assert(stock_routed != routed && stock_update != update);
}

// The adapter of a model over the sublayers of a pass. Every module must see every row once.
void CheckRun() {
  using Run = NemoLoraRun<Buffer, LoraHostExec>;
  constexpr int rows = 6;
  const size_t count = size_t(rows) * size_t(kWidth);
  const auto missed = [](const char* label, const std::function<void()>& run) {
    try {
      run();
    } catch (const NemoLoraError&) {
      std::fprintf(stderr, "FAIL %s: the adapter is not at fault\n", label);
      std::abort();
    } catch (const std::runtime_error&) {
      return;
    }
    std::fprintf(stderr, "FAIL %s: accepted\n", label);
    std::abort();
  };
  const auto x = Inputs(rows, kWidth, 51), heads = Inputs(rows, kLoraGdpHeads, 52), w1_out = Inputs(rows, kInner, 53),
             mixture = Inputs(rows, kLatent, 54);

  {  // Without an adapter every call does nothing.
    Run run;
    auto y = x;
    const auto pass = run.Begin();
    for (size_t i = 0; i < kPattern.size(); ++i) {
      run.Enter(i);
      assert(!run.On(LoraTarget::kO) && !run.Any() && !run.Dense() && !run.NextDown() && !run.At(i));
      run.Add(LoraTarget::kO, heads.data(), y.data(), rows);
      run.W2In<false>(w1_out.data(), rows);
      run.W2Out(y.data(), rows);
      run.AddNextDown(x.data(), y.data(), rows);
      run.Leave(rows);
    }
    assert(y == x && !run.RawX() && !run.Info().loaded());
  }

  const TempDir dir;
  SampleAdapter().Write(dir.path / "sample");
  Adapter zero = SmallAdapter();
  Zero(zero.tensors.begin()->second);
  zero.Write(dir.path / "zero");
  {  // A zero adapter is loaded, but no module is on.
    Run run;
    run.Load((dir.path / "zero").string(), 1.f, 64);
    assert(run.Info().loaded() && run.Info().runtime_fp.empty() && !run.At(59));
    run.Enter(59);
    assert(!run.Any());
    run.Leave(rows);
  }

  Run run;
  ExpectError("missing adapter", "", [&] { run.Load((dir.path / "none").string(), 1.f, 64); });
  assert(!run.Info().loaded());  // a failed load changes nothing, so a second attempt works
  run.Load((dir.path / "sample").string(), 1.f, 64);
  ExpectError("second adapter", "already loaded", [&] { run.Load((dir.path / "sample").string(), 1.f, 64); });
  assert(run.Info().active_modules == 29 && run.RawX());
  for (size_t i = 0; i < kPattern.size(); ++i) {
    bool listed = false;
    for (const Expected& e : SampleModules()) listed |= size_t(e.layer) == i;
    assert(run.At(i) == listed);
  }
  assert(!run.Any());  // no module is on before the first sublayer

  // Block 33 in the order of fused decode: the mixer also adds the routed down projection of its MoE layer.
  const NemoLoraHost host = LoadNemoLoraHost((dir.path / "sample").string(), 1.f, 64);
  const auto reference = [&](int layer, LoraTarget target, const std::vector<float>& in, std::vector<float> y, bool round = true) {
    for (const NemoLoraModule& m : host.modules) {
      if (m.layer != layer || m.target != target) continue;
      const LoraView v{m.a.data(), m.b.data(), m.shape.in, m.shape.out, m.rank, m.eff};
      std::vector<float> mid(size_t(8 * m.rank));
      LoraProjectACpu(in.data(), rows, v, mid.data());
      LoraAddBCpu(mid.data(), rows, v, y.data(), round);
      return y;
    }
    std::abort();
  };
  const auto base = Inputs(rows, kWidth, 55), base_down = Inputs(rows, kLatent, 56), base_w1 = Inputs(rows, kInner, 57);
  {
    const auto pass = run.Begin();
    run.Enter(59);
    assert(run.On(LoraTarget::kO) && run.Any() && run.NextDown() && !run.Dense());
    auto y = base, down = base_down;
    run.AddNextDown(x.data(), down.data(), rows);
    run.Add(LoraTarget::kO, heads.data(), y.data(), rows);
    run.Leave(rows);
    assert(y == reference(59, LoraTarget::kO, heads, base));
    assert(down == reference(60, LoraTarget::kDown, x, base_down, false));
    assert(!run.On(LoraTarget::kO));

    run.Enter(60);
    assert(run.Dense() && !run.NextDown());
    auto w1 = base_w1, routed = base;
    y = base;
    run.Add(LoraTarget::kW1, x.data(), w1.data(), rows);
    run.W2In<false>(w1_out.data(), rows);
    {  // A pass in a layer pause has its own state, and the outer pass goes on after it.
      const auto inner = run.Begin();
      assert(!run.Any());
      run.Enter(0);
      run.Leave(1);
    }
    assert(run.On(LoraTarget::kW2));
    run.W2Out(y.data(), rows);
    run.Add(LoraTarget::kUp, mixture.data(), routed.data(), 4);  // a path may work in chunks
    run.Add(LoraTarget::kUp, mixture.data() + 4 * kLatent, routed.data() + 4 * kWidth, rows - 4);
    run.Leave(rows);
    assert(w1 == reference(60, LoraTarget::kW1, x, base_w1) && y == reference(60, LoraTarget::kW2, w1_out, base));
    assert(routed == reference(60, LoraTarget::kUp, mixture, base));
  }
  assert(!run.Any() && !run.NextDown());

  // Paths with a mistake.
  std::vector<float> y(count), down(base_down);
  missed("skipped module", [&] {
    const auto pass = run.Begin();
    run.Enter(59);
    run.Leave(rows);
  });
  missed("missing rows", [&] {
    const auto pass = run.Begin();
    run.Enter(59);
    run.Add(LoraTarget::kO, heads.data(), y.data(), rows - 1);
    run.Leave(rows);
  });
  missed("module added twice", [&] {
    const auto pass = run.Begin();
    run.Enter(59);
    for (int i = 0; i < 2; ++i) run.Add(LoraTarget::kO, heads.data(), y.data(), rows);
    run.Leave(rows);
  });
  missed("down projection added again", [&] {
    const auto pass = run.Begin();
    run.Enter(66);
    run.AddNextDown(x.data(), down.data(), rows);
    run.Add(LoraTarget::kO, heads.data(), y.data(), rows);
    run.Leave(rows);
    run.Enter(67);
    run.Add(LoraTarget::kW1, x.data(), std::vector<float>(base_w1).data(), rows);
    run.W2In<false>(w1_out.data(), rows);
    run.W2Out(y.data(), rows);
    run.Add(LoraTarget::kUp, mixture.data(), y.data(), rows);
    run.Add<false>(LoraTarget::kDown, x.data(), down.data(), rows);
    run.Leave(rows);
  });
  missed("pass above the limit", [&] {
    const auto pass = run.Begin();
    run.Enter(59);
    run.Add(LoraTarget::kO, heads.data(), y.data(), 65);
  });
  assert(!run.Any());  // the scope also ends a pass that failed

  // Loading an adapter after inference has started must be refused.
  NemoLoraRun<Buffer, LoraHostExec> late;
  { const auto pass = late.Begin(); }
  ExpectError("late load", "after inference has started", [&] { late.Load(dir.path.string(), 1.f, 64); });

  // Hand-built module with mismatched tensor vector size must be refused before upload.
  NemoLoraHost bad_host;
  NemoLoraModule bad_mod;
  bad_mod.block = 33;
  bad_mod.layer = 59;
  bad_mod.target = LoraTarget::kO;
  bad_mod.shape = LoraShapeOf('M', LoraTarget::kO);
  bad_mod.rank = 4;
  bad_mod.active = true;
  bad_mod.a.resize(16);
  bad_mod.b.resize(16);
  bad_host.modules.push_back(std::move(bad_mod));
  ExpectError("bad module size", "inconsistent tensor dimensions", [&] { (void)PlaceNemoLora<Buffer>(bad_host, 64); });

  // Allocation failure throws NemoLoraCapacityError (a NemoLoraError subclass mapped to CRUCIBLE_E_REFUSED).
  bool saw_capacity = false;
  try {
    (void)PlaceNemoLora<FullBuffer>(host, 64);
  } catch (const NemoLoraCapacityError&) {
    saw_capacity = true;
  }
  assert(saw_capacity);
}

// Stored KV of one adapter, scale or ablation mode must not load into another.
void CheckSpillIdentity() {
  const auto key = [](std::string_view fp, bool ablate, bool request) {
    trunk::SpillIdentityParts parts;
    parts.ckpt = "/ckpt";
    parts.exact = true;
    parts.ablate_active = ablate;
    parts.ablate_req = request;
    parts.ablate_sha = "sidecar";
    return Network::FormatSpillIdentityKey(parts, fp);
  };
  Adapter other = SmallAdapter();
  other.tensors.begin()->second.bytes[0] ^= 1;
  Adapter zero = SmallAdapter();
  Zero(zero.tensors.begin()->second);
  const std::vector<std::string> fps{zero.Load().info.runtime_fp, SmallAdapter().Load().info.runtime_fp,
                                     SmallAdapter().Load(0.85f).info.runtime_fp, other.Load().info.runtime_fp};
  std::set<std::string> keys;
  for (const auto& fp : fps)
    for (const auto& [ablate, request] : {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}})
      assert(keys.insert(key(fp, ablate, request)).second);
  // Without an active module the results are the stock results, so the key is the stock key.
  trunk::SpillIdentityParts stock;
  stock.ckpt = "/ckpt";
  stock.exact = true;
  assert(key(fps[0], false, false) == trunk::FormatSpillIdentityKey(stock));
  assert(key(fps[1], false, false) == trunk::FormatSpillIdentityKey(stock) + "|peft_lora=" + fps[1]);
}

void CheckRealAdapter(const char* path) {
  const NemoLoraInfo seen = InspectNemoLora(path);
  const NemoLoraHost host = LoadNemoLoraHost(path, 1.f, 16384);
  assert(seen.registered_modules == host.info.registered_modules && seen.rank == host.info.rank);
  for (const auto& m : host.modules)
    std::printf("  block %d -> sublayer %d '%c' target %d: %d -> %d, rank %d, eff %.7g%s\n", m.block, m.layer,
                kPattern[size_t(m.layer)], int(m.target), m.shape.in, m.shape.out, m.rank, double(m.eff),
                m.active ? "" : " (inactive)");
  std::printf("  %d of %d modules active, rank %d, %llu bytes, sha256 %s, runtime %s\n", host.info.active_modules,
              host.info.registered_modules, host.info.rank, static_cast<unsigned long long>(host.info.estimated_bytes),
              host.info.sha256.c_str(), host.info.runtime_fp.c_str());
  const auto arena = PlaceNemoLora<Buffer>(host, 16384);
  assert(bool(arena) == (host.info.active_modules > 0));
}

}  // namespace

int main(int argc, char** argv) {
  CheckSample();
  CheckOtherTargets();
  CheckDigests();
  CheckInactive();
  CheckRefusedConfigs();
  CheckRefusedTensors();
  CheckRefusedValues();
  CheckRefusedFiles();
  CheckAllocationFailure();
  CheckMidIndex();
  CheckReference();
  CheckMergedWeight();
  CheckScale();
  CheckAblationOrder();
  CheckRun();
  CheckSpillIdentity();
  if (argc > 1) CheckRealAdapter(argv[1]);
  std::puts("nemochonk_lora_test: OK");
}
