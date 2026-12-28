#include "../../engine/model/hy4flash/weights.h"
#include "tables.h"

#include <cassert>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hy = crucible::hy4flash;

// Compare to a metadata stream without opening any model payload. One line per tensor:
// name dtype byte_count dim0 ... dimN. For a scalar the line ends after byte_count.
static void CheckManifest(const std::string& path, bool backbone, bool official, bool honkware) {
  std::ifstream file(path);
  assert(file);
  std::unordered_map<std::string, st::TensorInfo> entries;
  for (std::string line; std::getline(file, line);) {
    std::istringstream in(line);
    std::string key;
    st::TensorInfo ti;
    in >> key >> ti.dtype >> ti.end;
    assert(in);
    for (int64_t dim; in >> dim;) ti.shape.push_back(dim);
    const auto inserted = entries.emplace(key, ti);
    assert(inserted.second);
  }
  uint64_t total = 0;
  hy::WeightSchema schema([&](const hy::TensorSpec& spec) {
    const auto found = entries.find(spec.name);
    hy::Require(found != entries.end(), spec.name);
    hy::CheckTensor(spec, found->second);
    total += found->second.end;
    entries.erase(found);
  }, official);
  if (backbone) schema.Backbone(honkware);
  else schema.Draft();
  assert(entries.empty());
  std::cout << path << ": " << total << " payload bytes\n";
}

static void CheckSchema(bool backbone, bool official, size_t expected) {
  size_t count = 0;
  hy::WeightSchema schema([&](const hy::TensorSpec& spec) {
    st::TensorInfo ti;
    ti.shape = spec.shape;
    ti.dtype = spec.dtype;
    hy::CheckTensor(spec, ti);
    if (spec.name.ends_with(".trellis")) {
      assert(ti.shape.back() >= 48);
      ti.shape.back() = ti.shape.back() == 64 ? 80 : 64;
    } else ti.dtype = "U8";
    bool rejected = false;
    try {
      hy::CheckTensor(spec, ti);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    assert(rejected);
    ++count;
  }, official);
  if (backbone) schema.Backbone(false);
  else schema.Draft();
  assert(count == expected);
}

template <class Fn>
static void ExpectReject(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  assert(threw);
}

template <class Fn>
static int CountOpens(const std::filesystem::path& path, Fn&& fn) {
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
}

static void CheckEngramSec19() {
  namespace fs = std::filesystem;
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  const fs::path root = fs::temp_directory_path() / ("hy4flash_weights_sec19_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{root};

  hy::Hy4FlashConfig cfg;
  std::vector<int32_t> map(hy::kVocab);
  std::iota(map.begin(), map.end(), 0);
  std::swap(map[9], map[444]);
  hy::test::Shard packed, mappings;
  constexpr std::array names{"00102", "00072", "00040", "00001"};
  for (int i = 0; i < 4; ++i) {
    cfg.primes[i].fill(17);
    const std::string layer = "model.layers." + std::to_string(hy::kEngramLayers[i]) + ".engram_layer.";
    mappings.Add(layer + "lookup_table", "I32", "120832", map);
    const auto hash = hy::MakeHash(cfg, i, map);
    const auto dense_path = root / (std::string("model-") + names[i] + "-of-00132.safetensors");
    hy::test::AddTable(packed, dense_path, layer + "multi_head_embedding.embedding.", hash, i);
  }
  const fs::path blobs = root / "blobs";
  const fs::path snap = root / "snapshots" / "rev1";
  fs::create_directories(blobs);
  fs::create_directories(snap);
  const fs::path blob_k4 = blobs / "ngram_blob";
  packed.Write(blob_k4, /*metadata=*/true);
  mappings.Write(snap / "maps.safetensors");
  const fs::path sym_k4 = snap / "ngram_embedding.safetensors";
  fs::create_symlink("../../blobs/ngram_blob", sym_k4);

  // HF snapshot symlink succeeds, and EngramTable opens the shard once (no CheckTableMetadata -> AddFile reopen).
  hy::CheckTableMetadata(sym_k4, cfg);
  st::Checkpoint backbone(snap.string(), st::Checkpoint::Unindexed{});
  backbone.AddFile("maps.safetensors");
  const int opens = CountOpens(blob_k4, [&] {
    hy::EngramTable table(backbone, cfg, snap);
    const auto rows = table.Lookup(0, {9, 17, 35});
    assert(std::isfinite(rows[0][0]));
  });
  assert(opens == 1);

  // ReadRow and CheckedEngramRowOffset reject overflowing row indices.
  {
    ExpectReject([&] {
      (void)hy::CheckedEngramRowOffset(std::numeric_limits<uint64_t>::max() / (hy::kChannels * 2) + 1, hy::kChannels);
    });
    st::Checkpoint ck(blobs.string(), st::Checkpoint::Unindexed{});
    ck.AddFile("ngram_blob");
    const std::string tname =
        "model.layers." + std::to_string(hy::kEngramLayers[0]) + ".engram_layer.multi_head_embedding.embedding.trellis";
    const hy::EngramRow zero_bias{};
    ExpectReject([&] { (void)hy::ReadRow(ck, tname, std::numeric_limits<uint64_t>::max() / 2, true, zero_bias); });
  }

  // FIFO at ngram_embedding.safetensors must fail immediately in CheckTableMetadata and EngramTable.
  {
    const fs::path fifo_dir = root / "fifo_dir";
    fs::create_directories(fifo_dir);
    assert(::mkfifo((fifo_dir / "ngram_embedding.safetensors").c_str(), 0600) == 0);
    ::alarm(10);
    ExpectReject([&] { hy::CheckTableMetadata(fifo_dir / "ngram_embedding.safetensors", cfg); });
    ExpectReject([&] { hy::EngramTable table(backbone, cfg, fifo_dir); });
    ::alarm(0);
  }
}

int main(int argc, char** argv) {
  if (argc == 1) {
    CheckSchema(true, false, 255354);
    CheckSchema(false, false, 223);
    CheckSchema(false, true, 91);
    CheckEngramSec19();
    return 0;
  }
  assert(argc == 8);
  for (int i = 1; i <= 3; ++i) assert(hy::ParseConfig(hy::ReadConfig(argv[i])).exl3 == (i > 1));
  for (int i = 4; i <= 7; ++i) CheckManifest(argv[i], i <= 5, i == 7, i == 5);
}
