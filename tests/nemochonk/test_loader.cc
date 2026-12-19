#include "../../engine/model/nemochonk/weights.h"
#include "../../engine/model/nemochonk/kernels/expert_scales.h"
#include <cassert>
#include <iostream>
#include <filesystem>
#include <fstream>

using namespace crucible::nemochonk;

template<class F> void rejects(F f) {
  try { f(); } catch (const std::runtime_error&) { return; }
  assert(false && "accepted invalid checkpoint");
}

void StreamFixture() {
  namespace fs = std::filesystem;
  char pattern[] = "nemo-shards-XXXXXX";
  assert(mkdtemp(pattern));
  const std::string root = pattern;
  Layout schema;
  Index index;
  for (int i=0;i<4;++i) {
    std::string name = "x" + std::to_string(i);
    auto header = "{\"" + name + R"(":{"shape":[17],"dtype":"U8","data_offsets":[0,17]}})";
    uint64_t length = header.size();
    std::ofstream out(root+"/"+Shard(i),std::ios::binary);
    out.write(reinterpret_cast<const char*>(&length),sizeof(length));
    out << header << std::string(17,char('a'+i));
    assert(out.good());
    schema.emplace(name, Tensor{"U8",{17},i!=2});
    index.emplace(name,i);
  }
  for (size_t block : {1,4,7,16,17,32}) {
    std::array<size_t,4> ends{};
    Stream(root,schema,index,[&](const std::string& name, size_t offset, const uint8_t* src, size_t n) {
      int i = index.at(name), open = 0;
      for (const auto& fd : fs::directory_iterator("/proc/self/fd")) {
        std::error_code ec;
        if (fs::read_symlink(fd,ec).parent_path() == fs::absolute(root)) ++open;
      }
      assert(open == 1 && n && n <= block && offset == ends[i]);
      for (size_t j=0;j<n;++j) assert(src[j] == 'a'+i);
      ends[i] += n;
    },block);
    assert((ends == std::array<size_t,4>{17,17,0,17}));
  }
  auto sink = [](const auto&...) { assert(false); };
  rejects([&] { Stream(root,schema,index,sink,kStage+1); });
  index.at("x0") = 1;
  rejects([&] { Stream(root,schema,index,sink,32); });
  for (int i=0;i<4;++i) fs::remove(root+"/"+Shard(i));
  fs::remove(root);
}

namespace scales = crucible::nemochonk::kernels::expert_scales;

template<bool Down>
static void ScalePacking() {
  constexpr unsigned count=kInner*kLatent/32, width=Down ? 16 : 12;
  std::vector<uint8_t> raw(count);
  auto round_trip=[&]() {
    const auto packed=scales::Pack<Down>(raw);
    for (unsigned i=0;i<count;++i) {
      assert(scales::Read<Down>(packed.data(),i)==raw[i]);
      const auto word=scales::UnpackScaleQuad<Down>(packed.data(),i/4);
      assert(uint8_t(word>>(8*(i%4)))==raw[i]);
    }
    return packed.size();
  };
  // Cover every byte of four packed codes and all W1 bases for a full
  // four-value palette, including subnormal scales. W2 uses 119..122.
  for (unsigned i=0;i<count;++i) {
    int base=Down ? 119 : (i/width)%252;
    raw[i]=base+(((i/4)>>(2*(i%4)))&3);
  }
  assert(round_trip()==count/width);
  // The all-ones W2 code collides with the escape tag. Preserve it even
  // when all four codes are valid. Put escapes at both ends of the matrix.
  std::fill(raw.begin(),raw.begin()+width,Down ? 122 : 0);
  if constexpr (!Down) raw[width-1]=254;
  raw.back()=0;
  raw[count-2]=254;
  assert(round_trip()==count/width+2*(width/4));
  // The final escape offset must still fit if every block needs fallback.
  for (unsigned i=0;i<count;++i) raw[i]=i%255;
  assert(round_trip()==count/width+count/4);
  raw.back()=255;
  try { scales::Pack<Down>(raw); assert(false); } catch (const std::invalid_argument&) {}
  raw.pop_back();
  try { scales::Pack<Down>(raw); assert(false); } catch (const std::invalid_argument&) {}
}

int main(int argc, char** argv) {
  StreamFixture();
  ScalePacking<false>();
  ScalePacking<true>();
  assert(Reservation(1048576, true, false) == 68040439040ULL);
  assert(Reservation(1048576, false, false) == 60785914560ULL);
  assert(Reservation(1048576, true, true) == 71933318400ULL);
  assert(Reservation(1048576, false, true) == 64678793920ULL);
  constexpr uint64_t mib = 1ULL << 20;
  constexpr uint64_t saved=32ULL*(8*24*64*128 + 10*16896)*sizeof(float);
  constexpr uint64_t packed=32ULL*262144*sizeof(float);
  assert(Reservation(1)>=kResident+kTables+saved+31653888);
  assert(AdditionalReservation(1048576,1,true,2048)==(2048+64+65)*mib);
  for (int n=2; n<=kMaxSlots; ++n) {
    const int ctx=1048576;
    const uint64_t extra=uint64_t(n-1)*(272*mib)+64*mib+uint64_t(n)*(64ULL*ctx+mib);
    const uint64_t peer=saved+31653888+mib+3072*sizeof(float);
    assert(AdditionalReservation(ctx,n,false,0)>=uint64_t(n-1)*peer+packed);
    assert(AdditionalReservation(ctx,n,false,0)==extra);
    assert(AdditionalReservation(ctx,n,true,2048)==extra+(2048+32*n)*mib);
  }
  rejects([] { AdditionalReservation(0,2,false,0); });
  rejects([] { AdditionalReservation(4096,0,false,0); });
  rejects([] { AdditionalReservation(4096,kMaxSlots+1,false,0); });
  rejects([] { AdditionalReservation(4096,8,true,-1); });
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
  assert(ParseNemoHeader(good, small, 4).size() == 1);
  for (auto [before, after] : {std::pair{"[2]", "[3]"}, {"BF16", "F32"}, {"[0,4]", "[1,5]"},
                               {"[2]", "[18446744073709551615]"}, {"[2]", "[2],\"shape\":[2]"}, {"[0,4]", "[0,3]"}}) {
    auto bad = good;
    bad.replace(bad.find(before), std::strlen(before), after);
    rejects([&] { ParseNemoHeader(bad, small, 4); });
  }
  rejects([&] { ParseNemoHeader(good, small, 5); });
  rejects([&] { ParseNemoHeader(good.substr(0, good.size()-1) + "," + good.substr(1), small, 4); });
  rejects([&] { ParseIndex(R"({"weight_map":{"x":"../x"}})", small); });
  rejects([&] { ValidateParams(R"({"dim":3072,"dim":4})"); });
  if (argc == 2) {
    const std::string root = argv[1];
    auto params = ReadText(root + "/params.json");
    ValidateParams(params);
    params.replace(params.find("megatron"),8,"eagle");
    rejects([&] { ValidateParams(params); });
    const auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"), schema);
    const uint64_t sizes[] = {19996504714ULL,19976059410ULL,19996831516ULL,3314456070ULL};
    size_t count = 0;
    for (int i = 0; i < 4; ++i) {
      File f(root + "/shard" + std::to_string(i+1) + ".head");
      auto entries = ParseNemoHeader(f.Header(), schema, sizes[i]);
      for (const auto& e : entries) assert(index.at(e.name) == i);
      count += entries.size();
    }
    assert(count == schema.size());
    std::cout << count << " pinned tensors verified\n";
  }
}
