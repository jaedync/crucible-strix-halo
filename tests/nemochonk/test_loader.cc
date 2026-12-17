#include "../../engine/model/nemochonk/weights.h"
#include <cassert>
#include <iostream>

using namespace crucible::nemochonk;

template<class F> void rejects(F f) {
  try { f(); } catch (const std::runtime_error&) { return; }
  assert(false && "accepted invalid checkpoint");
}

int main(int argc, char** argv) {
  assert(Reservation(1048576) == 66966697216ULL);
  rejects([] { Reservation(0); });
  rejects([] { Reservation(1048577); });
  uint8_t scale = 255;
  rejects([&] { CheckScales("w1.weight_scale", &scale, 1); });
  float invalid = .7f;
  rejects([&] { CheckScales("wk.qscale_weight", reinterpret_cast<uint8_t*>(&invalid), 4); });
  const auto schema = Schema();
  assert(schema.size() == 60861);
  assert(schema.contains("layers.5.experts.511.w1.weight_scale"));
  assert(!schema.contains("layers.6.gate.weight"));
  assert(schema.at("layers.71.ffn.ffn.w1.weight").shape[0] == 12288);
  assert(schema.at("mtp_layers.0.attention.indexer.wq_b.qscale_weight").dtype == "F32");
  assert(schema.at("layers.0.attention.wk.weight").shape[0] == 9216);
  uint64_t total = 0, resident = 0;
  for (const auto& [key, t] : schema) {
    total += t.Bytes();
    if (t.resident) resident += Aligned(t.Bytes());
  }
  assert(total == 63283851710ULL && resident == 59944695040ULL);
  const std::string good = R"({"x":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}})";
  const Layout small{{"x", {"BF16", {2}}}};
  assert(ParseHeader(good, small, 4).size() == 1);
  for (auto [before, after] : {std::pair{"[2]", "[3]"}, {"BF16", "F32"}, {"[0,4]", "[1,5]"},
                               {"[2]", "[18446744073709551615]"}, {"[2]", "[2],\"shape\":[2]"}, {"[0,4]", "[0,3]"}}) {
    auto bad = good;
    bad.replace(bad.find(before), std::strlen(before), after);
    rejects([&] { ParseHeader(bad, small, 4); });
  }
  rejects([&] { ParseHeader(good, small, 5); });
  rejects([&] { ParseHeader(good.substr(0, good.size()-1) + "," + good.substr(1), small, 4); });
  rejects([&] { ParseIndex(R"({"weight_map":{"x":"../x"}})", small); });
  rejects([&] { ValidateParams(R"({"dim":3072,"dim":4})"); });
  if (argc == 2) {
    const std::string root = argv[1];
    ValidateParams(ReadText(root + "/params.json"));
    const auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"), schema);
    const uint64_t sizes[] = {19996504714ULL,19976059410ULL,19996831516ULL,3314456070ULL};
    size_t count = 0;
    for (int i = 0; i < 4; ++i) {
      File f(root + "/shard" + std::to_string(i+1) + ".head");
      auto entries = ParseHeader(f.Header(), schema, sizes[i]);
      for (const auto& e : entries) assert(index.at(e.name) == i);
      count += entries.size();
    }
    assert(count == schema.size());
    std::cout << count << " pinned tensors verified\n";
  }
}
