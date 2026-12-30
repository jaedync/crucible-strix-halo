// Run with ASan/UBSan and separately with TSan. Both use real positional reads.
#include "../../engine/model/hy4flash/engram_ssd.h"
#include "tables.h"

#include <atomic>
#include <barrier>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <sys/inotify.h>
#include <thread>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
namespace eg = crucible::engram;
using namespace crucible::hy4flash;
using eg::PassKind;

void Reject(auto fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid Engram input succeeded");
}

struct TempDir {
  fs::path root;
  TempDir() {
    std::string path = "hy4-engram-XXXXXX";
    if (!::mkdtemp(path.data())) throw std::runtime_error("mkdtemp");
    root = fs::absolute(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

std::string Layer(int i) { return "model.layers." + std::to_string(kEngramLayers[i]) + ".engram_layer."; }
std::string Table(int i) { return Layer(i) + "multi_head_embedding.embedding."; }
std::string Official(int i) {
  constexpr std::array ids{"00102", "00072", "00040", "00001"};
  return std::string("model-") + ids[i] + "-of-00132.safetensors";
}

// Non-uniform head sizes catch decoders that infer a bias index by dividing the row number.
struct Fixture : TempDir {
  Hy4FlashConfig cfg;
  fs::path k4 = root / "ngram_embedding.safetensors";
  fs::path bf16 = root / "bf16";
  fs::path manifest = root / "external_engram.json";

  static std::vector<int32_t> Map(int slot) {
    std::vector<int32_t> map(kVocab);
    std::iota(map.begin(), map.end(), 0);
    std::swap(map[9], map[444 + slot]);
    return map;
  }

  void Maps(int last = 9) const {
    test::Shard maps;
    std::ofstream index(root / "model.safetensors.index.json");
    index << R"({"weight_map":{)";
    for (int i = 0; i < 4; ++i) {
      auto map = Map(i);
      if (i == 3) map[444 + i] = last;
      const auto key = Layer(i) + "lookup_table";
      maps.Add(key, "I32", "120832", map);
      index << (i ? "," : "") << '"' << key << R"(":"maps.safetensors")";
    }
    index << "}}";
    maps.Write(root / "maps.safetensors");
  }

  Fixture() {
    fs::create_directory(bf16);
    Maps();
    test::Shard packed;
    // NumPy 2.5.5: default_rng(10007 * (L+1)), integers in [0, INT64_MAX/(2*120832)), doubled plus one.
    constexpr Multipliers multipliers[] = {
        {62742304940187, 30423196829293, 18572685455693}, {14914883044181, 34286046113571, 64984968118255},
        {55936119470901, 16503611365097, 42923563806405}, {22327550282255, 12835476264597, 17227194522967}};
    for (int i = 0; i < 4; ++i) {
      Moduli offsets;
      std::array<uint16_t, kEngramDim> bias;
      for (int h = 0; h < 16; ++h) {
        offsets[h] = cfg.Rows(i);
        cfg.primes[i][h] = std::array{13, 13, 19, 23}[h % 4];
        for (int c = 0; c < kChannels; ++c)
          bias[h * kChannels + c] = crucible::exl3_host::F32ToHalfBits(float(h - i) + c / 128.f);
      }
      const auto key = Table(i);
      packed.Add(key + "head_vocab_sizes", "I64", "16", cfg.primes[i]);
      packed.Add(key + "head_offsets", "I64", "16", offsets);
      packed.Add(key + "layer_multipliers", "I64", "3", multipliers[i]);
      packed.Add(key + "head_bias", "F16", "16,96", bias);
      std::vector<uint16_t> rings(272 * 25), words(272 * 96);
      for (int r = 0; r < 272; ++r) {
        rings[r * 25] = uint16_t(0x3400 + r);
        for (int j = 1; j < 25; ++j) rings[r * 25 + j] = uint16_t(271 * r + j * 953 + i);
        for (int j = 0; j < 96; ++j) words[r * 96 + j] = uint16_t(0x3800 + 3 * r + j + i);
      }
      packed.Add(key + "trellis", "I16", "272,25", rings);
      test::Shard dense;
      dense.Add(key + "weight", "BF16", "272,96", words);
      dense.Write(bf16 / Official(i));
    }
    packed.Write(k4, true);
  }
};

std::vector<TokenWindow> Windows(std::span<const int> ids) {
  Hy4EngramHistory history;
  std::vector<TokenWindow> windows;
  for (int id : ids) windows.push_back(Hy4EngramWindow(history, id));
  return windows;
}

void CheckHistory() {
  constexpr std::array ids{9, kPad, 120025, 8, kImage, 6, 5, 7};
  const auto windows = Windows(ids);
  for (int n = 0; n <= kVerifyRows; ++n) {
    Hy4EngramHistory h;
    for (int r = 0; r < n; ++r) {
      const TokenWindow expected{ids[r], r ? ids[r - 1] : kPad, r > 1 ? ids[r - 2] : kPad};
      assert(windows[r] == expected);
      h.Advance(ids[r]);
    }
    const auto saved = h;
    Reject([&] { Hy4EngramWindow(h, kVocab); });
    assert(h.previous == saved.previous && h.older == saved.older);
    const auto next = Hy4EngramWindow(h, 77);
    assert(next[1] == (n ? ids[n - 1] : kPad) && next[2] == (n > 1 ? ids[n - 2] : kPad));
  }
}

// Compare the whole forward pass, not just one row. Masked positions update history
// but must not trigger a lookup or change the residual streams.
void CheckParity(const Fixture& f, const Hy4EngramReader& reader, Hy4EngramPrefetch& pool) {
  st::Checkpoint backbone(f.root.string());
  EngramTable oracle(backbone, f.cfg, f.root, reader.Packed() ? fs::path{} : f.bf16);
  constexpr std::array ids{5, kPad, 9, kImage, 1, 120025, 3};
  const auto windows = Windows(ids);
  pool.EnqueuePass(windows, PassKind::kVerify);
  test::Tiny gen(123);
  auto model = gen.Model();
  model.embedding.resize(kImage + 1);
  for (int id : {kImage, kPad, 120025}) model.embedding[id] = gen.Random(test::Tiny::d);
  model.lookup = [&](size_t slot, const TokenWindow& w) { return oracle.Lookup(slot, w); };
  const auto expected = Forward(model, ids);
  std::array<int, 4> calls{};
  model.lookup = [&](size_t slot, const TokenWindow& w) {
    auto& r = calls[slot];
    const float* data = pool.WaitSlot(int(slot));
    assert(!pool.Pinned(int(slot)));
    if (ids.at(r) == kPad || ids.at(r) == kImage) {
      for (int j = 0; j < kEngramDim; ++j) assert(data[r * kEngramDim + j] == 0.f);
      ++r;
    }
    assert(w == windows.at(r));
    EngramRows rows;
    std::memcpy(rows.data(), data + r++ * kEngramDim, sizeof(rows));
    assert(rows == oracle.Lookup(slot, w));
    return rows;
  };
  const auto actual = Forward(model, ids);
  assert(actual.logits == expected.logits && actual.hidden == expected.hidden && actual.window == expected.window);
  for (int n : calls) assert(n == int(ids.size()));
  pool.DrainAll();
}

// Force all workers to take one distinct, cold lookup before any can claim a second.
struct ColdBatch {
  const Hy4EngramReader& reader;
  mutable std::atomic<int> reads{};
  mutable std::barrier<> ready{16};
  bool IsOpen() const { return reader.IsOpen(); }
  const auto& Layers() const { return reader.Layers(); }
  bool AdviseRow(int slot, int64_t id) const { return reader.AdviseRow(slot, id); }
  void LookupSingleRow(int slot, int64_t id, float* dst) const {
    if (reads.fetch_add(1) < 16) ready.arrive_and_wait();
    reader.LookupSingleRow(slot, id, dst);
  }
};

void CheckCold(const Hy4EngramReader& reader) {
  ColdBatch batch{reader};
  Hy4EngramPrefetch::Pool pool;
  static_assert(decltype(pool)::kWorkers == 16 && decltype(pool)::kAhead == 512);
  pool.Start(&batch, 4, 16, 96);
  std::vector<int64_t> ids(64);
  std::iota(ids.begin(), ids.end(), 0);
  pool.EnqueuePass(ids, 1, PassKind::kDecode);
  pool.DrainAll();
  const auto cold = reader.Stats();
  const uint64_t expected_row_bytes =
      !reader.Packed() ? 192u : (cold.cache_bytes == sizeof(engram_ssd::PackedCacheK3) ? 38u : 50u);
  assert(cold.pread_calls == 64 && cold.pread_bytes == 64 * expected_row_bytes);
  assert(!cold.hits && !cold.advice_calls && cold.cache_bytes <= (254u << 20));
  pool.EnqueuePass(ids, 1, PassKind::kDecode);
  pool.Stop();  // Retire active readers before releasing the host buffers.
  assert(batch.reads == 128 && reader.Stats().hits == 64 && reader.Stats().pread_calls == 64);
}

void CheckPasses(const Hy4EngramReader& reader, Hy4EngramPrefetch& pool) {
  Reject([&] { pool.WaitSlot(0); });
  Reject([&] { pool.EnqueuePass({}, PassKind::kDecode); });
  Reject([&] { reader.Hashes(std::array<TokenWindow, 1>{{{kImage, -1, 3}}}); });
  EngramRow dst;
  for (int row : {-1, 272}) {
    Reject([&] { reader.LookupSingleRow(0, row, dst.data()); });
    assert(!reader.AdviseRow(0, row));
  }
  std::vector<TokenWindow> windows(128, {kPad, kImage, 9});
  windows[32][0] = kImage;
  const auto start = reader.Stats();
  pool.EnqueuePass(windows, PassKind::kPrefill);
  pool.DrainAll();
  assert(reader.Stats().hits == start.hits && reader.Stats().pread_calls == start.pread_calls);
  int token = 9;
  for (auto kind : {PassKind::kDecode, PassKind::kVerify, PassKind::kPrefill}) {
    std::fill(windows.begin(), windows.end(), TokenWindow{++token, 7, 9});
    auto pass = std::span(windows).first(kind == PassKind::kPrefill ? 127 : 128);
    pool.EnqueuePass(pass, kind);
    pool.DrainAll();
    assert(!reader.Stats().advice_calls);
  }
  std::fill(windows.begin() + 32, windows.end(), TokenWindow{777, 1, 3});
  pool.EnqueuePass(windows, PassKind::kPrefill);
  pool.DrainAll();
  const auto before = reader.Stats();
  assert(before.advice_calls > 0);
  pool.EnqueuePass(windows, PassKind::kPrefill);
  pool.DrainAll();
  const auto after = reader.Stats();
  assert(after.advice_calls == before.advice_calls && after.pread_calls == before.pread_calls);
  assert(after.hits - before.hits == 128 * 64);

  // Change the staging size while the previous generation still has work.
  for (int i = 0; i < 100; ++i) {
    windows.resize(i == 20 ? 257 : 1 + i % 8);
    for (auto& w : windows) w = {i, 9, 5};
    pool.EnqueuePass(windows, i == 20 ? PassKind::kPrefill : PassKind::kVerify);
    if (i % 5 == 4) continue;
    for (int slot = 0; slot < 4; ++slot) {
      const float* data = pool.WaitSlot(slot);
      for (size_t j = 1; j < windows.size(); ++j)
        assert(std::equal(data, data + kEngramDim, data + j * kEngramDim));
    }
    pool.DrainAll();
  }
}

uint64_t CheckFormat(const Fixture& f, bool packed) {
  st::Checkpoint index(f.root.string());
  const Hy4EngramReader reader(f.cfg, f.root, packed ? fs::path{} : f.bf16, &index);
  assert(reader.Packed() == packed && !index.MappedShardCount());
  std::ifstream maps("/proc/self/maps");
  assert(maps);
  for (std::string line; std::getline(maps, line);) assert(line.find(f.root.string()) == std::string::npos);
  CheckCold(reader);
  Hy4EngramPrefetch pool(reader);
  CheckPasses(reader, pool);
  CheckParity(f, reader, pool);
  for (const auto& layer : reader.Layers()) {
    assert((::fcntl(layer.fd, F_GETFL) & O_ACCMODE) == O_RDONLY);
    assert(::fcntl(layer.fd, F_GETFD) & FD_CLOEXEC);
    assert(::lseek(layer.fd, 0, SEEK_CUR) == 0);
  }
  return reader.Hash();
}

void CheckExternal(const Fixture& f, uint64_t packed, uint64_t dense) {
  assert(packed && dense && packed != dense);
  assert(Hy4EngramReader(f.cfg, f.root, f.root).Hash() == packed);
  fs::copy_file(f.bf16 / Official(1), f.root / Official(1));
  Reject([&] { Hy4EngramReader(f.cfg, f.root, f.root); });  // Partial BF16 cannot silently select K4.
  fs::remove(f.root / Official(1));
  std::ostringstream json;
  json << R"({"weight_map":{)";
  for (int i = 0; i < 4; ++i)
    json << (i ? "," : "") << '"' << Table(i) << "weight\":\"" << Official(i) << '"';
  json << "}}";
  const auto write = [&](const std::string& text) { std::ofstream(f.manifest) << text; };
  write(json.str());
  Reject([&] { Hy4EngramReader(f.cfg, f.root); });  // A manifest cannot fall back to the packed table.
  fs::rename(f.bf16, f.root / "external_engram");
  assert(Hy4EngramReader(f.cfg, f.root).Hash() == dense);
  fs::create_symlink(f.root / "external_engram" / Official(0), f.root / Official(0));
  Reject([&] { Hy4EngramReader(f.cfg, f.root); });
  fs::remove(f.root / Official(0));
  auto bad = json.str();
  bad.insert(bad.find(Official(0)), "../");
  for (const auto& text : {bad, std::string(R"({"weight_map":{}})"), std::string(65537, ' ')}) {
    write(text);
    Reject([&] { Hy4EngramReader(f.cfg, f.root); });
  }
  fs::rename(f.root / "external_engram", f.bf16);
  assert(Hy4EngramReader(f.cfg, f.root, f.bf16).Hash() == dense);
  fs::remove(f.manifest);
  f.Maps(15);
  assert(Hy4EngramReader(f.cfg, f.root).Hash() != packed);
  f.Maps(-1);
  Reject([&] { Hy4EngramReader(f.cfg, f.root); });
  f.Maps();

  // IMH-05: pinned DirFd + openat for external_engram sidecars, while HF snapshot symlinks keep working.
  {
    auto count_opens = [](const fs::path& path, auto&& fn) {
      const int fd = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
      assert(fd >= 0 && ::inotify_add_watch(fd, path.c_str(), IN_OPEN | IN_ACCESS | IN_CLOSE_NOWRITE) >= 0);
      fn();
      int opens = 0;
      alignas(inotify_event) char buf[4096];
      for (ssize_t n; (n = ::read(fd, buf, sizeof(buf))) > 0;) {
        for (ssize_t i = 0; i < n;) {
          const auto* e = reinterpret_cast<const inotify_event*>(buf + i);
          assert((e->mask & IN_Q_OVERFLOW) == 0);
          opens += (e->mask & IN_OPEN) != 0;
          i += ssize_t(sizeof(inotify_event) + e->len);
        }
      }
      ::close(fd);
      return opens;
    };

    const fs::path outside = f.root / "outside_engram";
    fs::create_directories(outside);
    for (int i = 0; i < 4; ++i) fs::copy_file(f.bf16 / Official(i), outside / Official(i));
    const fs::path outside_manifest = outside / "external_engram.json";
    {
      std::ofstream out(outside_manifest);
      out << json.str();
    }

    // 1. Symlink root/external_engram -> outside fails closed.
    write(json.str());
    fs::create_directory_symlink(outside, f.root / "external_engram");
    Reject([&] { Hy4EngramReader(f.cfg, f.root); });
    fs::remove(f.root / "external_engram");

    // 2. Symlink root/external_engram.json -> outside fails closed.
    fs::remove(f.manifest);
    fs::create_symlink(outside_manifest, f.manifest);
    Reject([&] { Hy4EngramReader(f.cfg, f.root); });
    fs::remove(f.manifest);

    // 3. Resolve opens manifest shards immediately via pinned DirFd + openat (0 deferred path reopens)
    //    and preserves Layout::files as std::filesystem::path entries for SpillIdentity.
    write(json.str());
    fs::rename(f.bf16, f.root / "external_engram");
    const fs::path nested_shard0 = f.root / "external_engram" / Official(0);
    assert(count_opens(nested_shard0, [&] {
             const auto layout = engram_ssd::Resolve(f.root, {});
             static_assert(std::is_same_v<std::decay_t<decltype(layout.files[0])>, fs::path>);
             assert(layout.manifest && !layout.packed);
             assert(layout.opened_files.size() == 4);
             for (int i = 0; i < 4; ++i) {
               assert(layout.files[i] == f.root / "external_engram" / Official(i));
               assert(layout.opened_files[layout.layer_file[i]].fd >= 0);
             }
           }) == 1);
    assert(count_opens(nested_shard0, [&] { assert(Hy4EngramReader(f.cfg, f.root).Hash() == dense); }) == 1);
    // Shared nested shard filename opens once via pinned nested_fd without redundant root_fd lookup.
    {
      std::ostringstream shared_json;
      shared_json << R"({"weight_map":{)";
      for (int i = 0; i < 4; ++i)
        shared_json << (i ? "," : "") << '"' << Table(i) << "weight\":\"" << Official(0) << '"';
      shared_json << "}}";
      write(shared_json.str());
      assert(count_opens(nested_shard0, [&] {
               const auto layout = engram_ssd::Resolve(f.root, {});
               assert(layout.opened_files.size() == 1);
               for (int i = 0; i < 4; ++i) {
                 assert(layout.files[i] == nested_shard0);
                 assert(layout.layer_file[i] == 0);
               }
             }) == 1);
    }
    fs::rename(f.root / "external_engram", f.bf16);
    fs::remove(f.manifest);
    fs::remove_all(outside);

    // 4. HF snapshot symlinks for root/ngram_embedding.safetensors and explicit bf16/Official(i) succeed.
    const fs::path blobs = f.root / "hf_blobs";
    const fs::path snap_root = f.root / "hf_snapshots" / "rev1";
    const fs::path snap_bf16 = f.root / "hf_snapshots" / "bf16_rev1";
    fs::create_directories(blobs);
    fs::create_directories(snap_root);
    fs::create_directories(snap_bf16);
    fs::copy_file(f.k4, blobs / "k4_sha");
    fs::copy_file(f.root / "maps.safetensors", snap_root / "maps.safetensors");
    fs::copy_file(f.root / "model.safetensors.index.json", snap_root / "model.safetensors.index.json");
    fs::create_symlink("../../hf_blobs/k4_sha", snap_root / "ngram_embedding.safetensors");
    {
      const auto layout = engram_ssd::Resolve(snap_root, {});
      assert(layout.packed && layout.opened_files.size() == 1);
      for (int i = 0; i < 4; ++i) assert(layout.files[i] == snap_root / "ngram_embedding.safetensors");
    }
    assert(Hy4EngramReader(f.cfg, snap_root).Hash() == packed);
    for (int i = 0; i < 4; ++i) {
      const std::string blob_name = "bf16_sha_" + std::to_string(i);
      fs::copy_file(f.bf16 / Official(i), blobs / blob_name);
      fs::create_symlink("../../hf_blobs/" + blob_name, snap_bf16 / Official(i));
    }
    {
      const auto layout = engram_ssd::Resolve(snap_root, snap_bf16);
      assert(!layout.packed && !layout.manifest && layout.opened_files.size() == 4);
      for (int i = 0; i < 4; ++i) assert(layout.files[i] == snap_bf16 / Official(i));
    }
    assert(Hy4EngramReader(f.cfg, snap_root, snap_bf16).Hash() == dense);
    fs::remove_all(blobs);
    fs::remove_all(f.root / "hf_snapshots");
  }
}

void CheckPackedErrors(const Fixture& f) {
  std::ifstream in(f.k4, std::ios::binary);
  const std::string good(std::istreambuf_iterator<char>{in}, {});
  uint64_t header;
  std::memcpy(&header, good.data(), 8);
  const auto write = [&](const std::string& data) { std::ofstream(f.k4, std::ios::binary) << data; };
  const auto corrupt = [&](size_t index) {
    auto bad = good;
    bad.at(index) ^= 1;
    write(bad);
    Reject([&] { Hy4EngramReader(f.cfg, f.root); });
  };
  corrupt(good.find("exl3_ngram_trellis"));
  corrupt(good.find("272,25"));
  for (size_t offset : {0, 128, 256}) corrupt(8 + header + offset);  // head sizes, offsets and multipliers
  write(good);
}

void CheckReadError(const Fixture& f) {
  const auto path = f.bf16 / Official(1);
  const auto backup = f.root / "backup";
  fs::copy_file(path, backup);
  Hy4EngramReader reader(f.cfg, f.root, f.bf16);
  Hy4EngramPrefetch pool(reader);
  fs::resize_file(path, 8);
  const auto windows = Windows(std::array{3, 2, 1});
  pool.EnqueuePass(windows, PassKind::kVerify);
  bool fenced = false;
  Reject([&] {
    eg::PrefetchDrainGuard guard(&pool, [&]() noexcept { fenced = true; });
    pool.WaitSlot(0);
    guard.pending = true;
    pool.WaitSlot(1);
  });
  assert(fenced);
  Reject([&] { Hy4EngramReader(f.cfg, f.root, f.bf16); });
  std::ofstream(path, std::ios::binary) << std::ifstream(backup, std::ios::binary).rdbuf();
  pool.EnqueuePass(windows, PassKind::kVerify);
  for (int i = 0; i < 4; ++i) pool.WaitSlot(i);
  pool.DrainAll();
}

template <size_t Bytes>
void CheckCollisions() {
  using Cache = eg::RawRowCache<Bytes>;
  static_assert(Cache::kStripes == 4096 && Cache::kWays == 4 && sizeof(Cache) <= (254u << 20));
  auto cache = std::make_unique_for_overwrite<Cache>();
  constexpr int64_t stride = Cache::kSets;
  for (int i = 0; i < 5; ++i) cache->Insert(0, i * stride, {});
  assert(!cache->Find(0, 0, nullptr));
  for (int i = 1; i < 5; ++i) assert(cache->Find(0, i * stride, nullptr));
  std::barrier ready(16);
  std::vector<std::jthread> workers;
  for (int id = 0; id < 16; ++id) workers.emplace_back([&, id] {
    typename Cache::Row row, got;
    row.fill(uint8_t(id + 1));
    ready.arrive_and_wait();
    for (int stripe = 0; stripe < 4096; ++stripe) {
      const int64_t key = stripe + (id + 5) * stride;
      cache->Insert(0, key, row);
      if (cache->Find(0, key, &got)) assert(got == row);
    }
  });
}
}  // namespace

int main() {
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  CheckHistory();
  CheckCollisions<38>();
  CheckCollisions<50>();
  CheckCollisions<192>();
  Fixture fixture;
  const auto packed = CheckFormat(fixture, true);
  const auto dense = CheckFormat(fixture, false);
  CheckExternal(fixture, packed, dense);
  CheckPackedErrors(fixture);
  CheckReadError(fixture);
  // End-to-end K=3 packed Engram shard (19 u16 words / 38 B per row) parity, cold pread stats, and mismatch rejection.
  {
    const fs::path k3_dir = fixture.root / "k3_engram";
    fs::create_directories(k3_dir);
    test::Shard k3_shard;
    constexpr Multipliers multipliers[] = {
        {62742304940187, 30423196829293, 18572685455693}, {14914883044181, 34286046113571, 64984968118255},
        {55936119470901, 16503611365097, 42923563806405}, {22327550282255, 12835476264597, 17227194522967}};
    for (int i = 0; i < 4; ++i) {
      Moduli offsets;
      std::array<uint16_t, kEngramDim> bias;
      int64_t off = 0;
      for (int h = 0; h < 16; ++h) {
        offsets[h] = off;
        off += fixture.cfg.primes[i][h];
        for (int c = 0; c < kChannels; ++c)
          bias[h * kChannels + c] = crucible::exl3_host::F32ToHalfBits(float(h - i) + c / 128.f);
      }
      const auto key = Table(i);
      k3_shard.Add(key + "head_vocab_sizes", "I64", "16", fixture.cfg.primes[i]);
      k3_shard.Add(key + "head_offsets", "I64", "16", offsets);
      k3_shard.Add(key + "layer_multipliers", "I64", "3", multipliers[i]);
      k3_shard.Add(key + "head_bias", "F16", "16,96", bias);
      std::vector<uint16_t> rings(272 * 19);
      for (int r = 0; r < 272; ++r) {
        rings[r * 19] = uint16_t(0x3400 + r);
        for (int j = 1; j < 19; ++j) rings[r * 19 + j] = uint16_t(271 * r + j * 953 + i);
      }
      k3_shard.Add(key + "trellis", "I16", "272,19", rings);
    }
    k3_shard.Write(k3_dir / "ngram_embedding.safetensors", true, 3);
    Hy4EngramReader k3_reader(fixture.cfg, fixture.root, k3_dir);
    assert(k3_reader.Packed() && k3_reader.Hash() != packed && k3_reader.Hash() != dense);
    CheckCold(k3_reader);
    Hy4EngramPrefetch k3_pool(k3_reader);
    CheckPasses(k3_reader, k3_pool);
    // Parity against EngramTable::Lookup on the same K=3 shard.
    st::Checkpoint backbone(fixture.root.string());
    fs::copy_file(k3_dir / "ngram_embedding.safetensors", fixture.k4, fs::copy_options::overwrite_existing);
    EngramTable oracle(backbone, fixture.cfg, fixture.root);
    EngramRow row{};
    const auto win = TokenWindow{5, kPad, kPad};
    const auto expected = oracle.Lookup(0, win);
    const auto ids = k3_reader.Layers()[0].hash.Rows(win);
    for (int h = 0; h < kEngramHeads; ++h) {
      k3_reader.LookupSingleRow(0, int64_t(ids[h]), row.data());
      assert(row == expected[h]);
    }
    // Reject mismatched metadata K=4 with 19-word K=3 shape, and invalid K=5 metadata.
    k3_shard.Write(k3_dir / "ngram_embedding.safetensors", true, 4);
    Reject([&] { Hy4EngramReader(fixture.cfg, fixture.root, k3_dir); });
    k3_shard.Write(k3_dir / "ngram_embedding.safetensors", true, 5);
    Reject([&] { Hy4EngramReader(fixture.cfg, fixture.root, k3_dir); });
    fs::remove_all(k3_dir);
  }
}
