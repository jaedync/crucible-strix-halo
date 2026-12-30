// Tiny synthetic row payloads and the public geometry, independent of any checkpoint.
#include "../../engine/model/hy4flash/schema.h"
#include "tables.h"

#include <cassert>
#include <filesystem>
#include <numeric>
#include <random>

namespace hy = crucible::hy4flash;

static void Reject(auto check) {
  try {
    check();
  } catch (const std::runtime_error&) {
    return;
  }
  assert(false && "invalid checkpoint accepted");
}

static void TestSchema(const std::string& data) {
  const auto cfg = hy::ParseConfig(data);
  assert(cfg.exl3 && cfg.out_scales == "auto" && cfg.bits == 4.07);
  assert(cfg.primes[0][0] == 10312007 && cfg.primes[3][15] == 10313201);
  assert(cfg.Rows(0) == 164994380 && cfg.Rows(3) == 165008942);
  for (const auto& key : {"10312007", "3.998", "mul1", "gated", "fuse012", "hy_v4_flash", "nope_head_dim"}) {
    auto bad = data;
    bad.at(bad.find(key)) = '9';
    Reject([&] { hy::ParseConfig(bad); });
  }
  {
    auto bad = data;
    const auto pos = bad.find("\"auto\"");
    assert(pos != std::string::npos);
    bad.replace(pos, 6, "\"always\"");
    Reject([&] { hy::ParseConfig(bad); });
  }
  {
    auto bad = data;
    const auto pos = bad.find("\"attention_bias\": false");
    assert(pos != std::string::npos);
    bad.replace(pos, 23, "\"attention_bias\": true");
    Reject([&] { hy::ParseConfig(bad); });
  }
  Reject([&] { hy::ParseConfig(data + "x"); });
  Reject([&] { hy::ParseConfig("{\"model_type\":0," + data.substr(1)); });
}

static void TestHash(const hy::Hy4FlashConfig& cfg) {
  std::vector<int32_t> map(120832);
  std::iota(map.begin(), map.end(), 0);
  const std::array<int, 4> first{1827591, 4433400, 5787530, 1783289};
  const std::array<int, 4> last{161197263, 158924228, 162271056, 158060120};
  for (int layer = 0; layer < 4; ++layer) {
    const auto hash = hy::MakeHash(cfg, layer, map);
    const auto rows = hash.Rows({9, 17, 35});  // numpy.default_rng, current token first
    assert(rows.front() == first[layer] && rows.back() == last[layer]);
    std::mt19937 rng(72);
    for (int i = 0; i < 256; ++i) {
      auto window = std::array<int, 3>{int(rng() % 120832), int(rng() % 120832), int(rng() % 120832)};
      auto ids = hash.Rows(window);
      window[2] = 120002;
      auto changed = hash.Rows(window);
      uint64_t offset = 0;
      for (int h = 0; h < 16; ++h) {
        assert(ids[h] >= offset && ids[h] < offset + hash.primes[h]);
        if (h < 8) assert(ids[h] == changed[h]);
        offset += hash.primes[h];
      }
    }
  }
  map.resize(120818);
  const auto official = hy::MakeHash(cfg, 0, map);
  assert(official.Rows({1, 120831, 2}) == official.Rows({1, hy::kPad, 2}));
  map[1] = -1;
  Reject([&] { hy::MakeHash(cfg, 0, map); });
}

static void TestReads(const std::filesystem::path& dir, bool packed) {
  const std::string name = packed ? "table.trellis" : "table.weight";
  const int width = packed ? 25 : 96;
  std::vector<uint16_t> rows(33 * width);
  for (int i = 0; i < 33; ++i) rows[i * width] = packed ? 0x3c00 : 0x3f80;
  rows.back() = packed ? 0x1234 : 0xc000;
  const auto bytes = rows.size() * 2;
  std::string json = "{\"" + name + "\":{\"shape\":[33," + std::to_string(width) +
                     "],\"dtype\":\"" + (packed ? "I16" : "BF16") + "\",\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
  const uint64_t size = json.size();
  std::ofstream out(dir / name, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&size), 8) << json;
  out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(bytes));
  out.close();
  assert(out);
  st::Checkpoint ck(dir.string(), st::Checkpoint::Unindexed{});
  ck.AddFile(name);
  std::array<float, 96> bias{};
  bias[0] = 0.75f;
  const auto row = hy::ReadRow(ck, name, 32, packed, bias);
  if (packed) {
    assert(row[0] == crucible::exl3_host::DecodeMul1State(0x3210) + 0.75f);
    assert(row[95] == crucible::exl3_host::DecodeMul1State(0x4321));
  } else {
    assert(row[0] == 1 && row[95] == -2);
  }
  Reject([&] { hy::ReadRow(ck, name, 33, packed, bias); });
}

static void TestReadsK3(const std::filesystem::path& dir) {
  const std::string name = "table_k3.trellis";
  constexpr int width = hy::PackedWordsForK(3);
  static_assert(width == 19);
  std::vector<uint16_t> rows(33 * width);
  for (int i = 0; i < 33; ++i) rows[i * width] = 0x3c00;
  // Pack known 3-bit symbols s[i] = (i * 5 + 3) & 7 into row 32 (18 u16 words = 288 bits).
  uint32_t sym[96];
  uint16_t* stream = &rows[32 * width + 1];
  for (int i = 0; i < 96; ++i) {
    sym[i] = uint32_t((i * 5 + 3) & 7);
    const int bit = i * 3, w = bit >> 4, sh = bit & 15;
    stream[w] |= uint16_t((sym[i] << sh) & 0xFFFFu);
    if (sh > 13) stream[(w + 1) % 18] |= uint16_t(sym[i] >> (16 - sh));
  }
  const auto bytes = rows.size() * 2;
  std::string json = "{\"" + name + "\":{\"shape\":[33," + std::to_string(width) +
                     "],\"dtype\":\"I16\",\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
  const uint64_t size = json.size();
  std::ofstream out(dir / name, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&size), 8) << json;
  out.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(bytes));
  out.close();
  assert(out);
  st::Checkpoint ck(dir.string(), st::Checkpoint::Unindexed{});
  ck.AddFile(name);
  std::array<float, 96> bias{};
  bias[0] = 0.5f;
  bias[95] = -0.25f;
  const auto row = hy::ReadRow(ck, name, 32, true, bias);
  for (int i = 0; i < 96; ++i) {
    unsigned state = 0;
    for (int j = 0; j < 6; ++j) state |= sym[(i + 96 - j) % 96] << (3 * j);
    assert(row[i] == crucible::exl3_host::DecodeMul1State(state & 0xFFFFu) + bias[i]);
  }
  Reject([&] { hy::ReadRow(ck, name, 33, true, bias); });
}

struct ScopedDir {
  std::filesystem::path path;
  explicit ScopedDir(std::filesystem::path p) : path(std::move(p)) { std::filesystem::create_directories(path); }
  ~ScopedDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

int main(int argc, char** argv) {
  assert(argc == 3);
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const ScopedDir work(argv[2]);
  const auto data = hy::ReadConfig(argv[1]);
  TestSchema(data);
  TestHash(hy::ParseConfig(data));
  TestReads(work.path, true);
  TestReads(work.path, false);
  TestReadsK3(work.path);
  hy::test::TestProjection(work.path);
  hy::test::TestTables(work.path);
}
