// Checkpoint::Override (MTP draft sidecar): replaces only existing tensors under a
// prefix, with the same dtype and shape, and stops on anything else. Also the scope of the extra files (AddFile,
// ReplacePrefixWithFile), the limits of the index and of a shard header, and the state after a refused file.
#include "../engine/exl3/safetensors.h"
#include "../engine/model/flashnext/active_config.h"
#include "../engine/model/flashnext/mtp_sidecar.h"
#include <cassert>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

// Counts the allocations of this thread down: the one that reaches 0 fails (-1: none fails).
static thread_local long allocations_left = -1;
void* operator new(size_t bytes) {
  if (allocations_left >= 0 && allocations_left-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

struct T {
  std::string name, dtype;
  std::vector<int64_t> shape;
  uint8_t fill;
};

static void Write(const fs::path& path, const std::vector<T>& ts) {
  std::string header = "{";
  std::string payload;
  for (const auto& t : ts) {
    size_t bytes = st::DtypeBytes(t.dtype);
    std::string shape;
    for (const int64_t d : t.shape) {
      bytes *= size_t(d);
      shape += (shape.empty() ? "" : ",") + std::to_string(d);
    }
    if (header.size() > 1) header += ",";
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[" +
              std::to_string(payload.size()) + "," + std::to_string(payload.size() + bytes) + "]}";
    payload.append(bytes, char(t.fill));
  }
  header += "}";
  std::ofstream file(path, std::ios::binary);
  const uint64_t size = header.size();
  for (int i = 0; i < 8; ++i) file.put(char(size >> (8 * i)));
  file << header << payload;
  file.close();
  assert(file);
}

// Runs fn in a child; returns its exit status (Fail exits with 1). The child's stderr goes to *err, so a test
// can require the exact reason: a mutant that removes one check often fails later with another message.
template <class F>
static int Child(F fn, std::string* err = nullptr) {
  char path[] = "/tmp/crucible-override-err-XXXXXX";
  const int fd = mkstemp(path);
  assert(fd >= 0);
  close(fd);
  std::fflush(nullptr);
  const pid_t pid = fork();
  assert(pid >= 0);
  if (pid == 0) {
    if (!std::freopen(path, "w", stderr)) _exit(3);
    fn();
    _exit(0);
  }
  int status = 0;
  assert(waitpid(pid, &status, 0) == pid);
  std::ifstream in(path);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (err) *err = text;
  fs::remove(path);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// A folder with one shard and its index; removed at the end of the case.
struct Pack {
  fs::path root;
  Pack() {
    char dir[] = "/tmp/crucible-override-case-XXXXXX";
    assert(mkdtemp(dir));
    root = dir;
    Write(root / "one.safetensors", {{"mtp.a", "F16", {4}, 1}, {"mtp.b", "BF16", {2, 2}, 2}, {"trunk.c", "F16", {4}, 3}});
    Index("{\"weight_map\":{\"mtp.a\":\"one.safetensors\",\"mtp.b\":\"one.safetensors\",\"trunk.c\":\"one.safetensors\"}}");
  }
  ~Pack() { fs::remove_all(root); }
  void Index(const std::string& text) const {
    std::ofstream(root / "model.safetensors.index.json", std::ios::binary | std::ios::trunc) << text;
  }
  std::string At(const char* name) const { return (root / name).string(); }
};

// A shard whose header is the given text, with `payload` zero bytes after it.
static void WriteRaw(const fs::path& path, const std::string& header, size_t payload) {
  std::ofstream file(path, std::ios::binary);
  for (int i = 0; i < 8; ++i) file.put(char(uint64_t(header.size()) >> (8 * i)));
  file << header << std::string(payload, '\0');
  file.close();
  assert(file);
}

// The message of the fatal error that fn throws (the C ABI mode), or "" when it throws none.
template <class F>
static std::string Fault(F fn) {
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  try {
    fn();
  } catch (const crucible::FatalError& error) {
    return error.what();
  }
  return "";
}
static bool Holds(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

static uint8_t First(st::Checkpoint& ck, const std::string& name) {
  uint8_t value = 0;
  ck.ReadBytes(name, &value, 1);
  return value;
}

static size_t OpenFiles() {
  return size_t(std::distance(fs::directory_iterator("/proc/self/fd"), fs::directory_iterator{}));
}

// Prefetch reads the shard headers on several threads. The result must be that of one thread: the same tensors, the same
// loaded shards and the same first error, printed once, for each damaged shard and each order of the names.
static void PrefetchReadsHeadersAsOneThread() {
  constexpr int kShards = 9, kEach = 6;
  std::mt19937 rng(2026);
  size_t refused = 0, loaded = 0;
  for (int round = 0; round < 40; ++round) {
    const Pack pack;
    std::string map;
    std::vector<std::string> names;
    for (int s = 0; s < kShards; ++s) {
      const std::string file = "part-" + std::to_string(s) + "-of-a-long-shard-name.safetensors";
      std::vector<T> tensors;
      for (int t = 0; t < kEach; ++t) {
        names.push_back("layer." + std::to_string(s) + ".a.long.tensor.name." + std::to_string(t));
        tensors.push_back({names.back(), "I16", {t + 1, 2}, uint8_t(16 * s + t)});
        map += (map.empty() ? "\"" : ",\"") + names.back() + "\":\"" + file + "\"";
      }
      const int damage = round % 3 ? int(rng() % 24) : 99;
      if (damage == 0) tensors.push_back(tensors.front());                       // a repeated name
      if (damage == 1) tensors.push_back({"layer.0.a.long.tensor.name.0", "I16", {1, 2}, 1});  // a name of shard 0
      if (damage == 2) tensors.pop_back();
      if (damage == 3) tensors.back().dtype = "F8";  // unsupported
      Write(pack.At(file.c_str()), tensors);
      if (damage == 4) fs::remove(pack.At(file.c_str()));
      if (damage == 5) fs::resize_file(pack.At(file.c_str()), 40);
    }
    pack.Index("{\"weight_map\":{" + map + "}}");
    std::shuffle(names.begin(), names.end(), rng);
    if (round % 5 == 0) names.insert(names.begin() + long(rng() % names.size()), "not.in.the.index");
    const size_t files_before = OpenFiles();
    std::string want, want_print;
    size_t want_shards = 0;
    for (const int threads : {1, 16}) {
      std::string error, print;
      size_t shards = 0;
      const auto run = [&] {
        st::Checkpoint ck(pack.root.string());
        error = Fault([&] { assert(ck.Prefetch(names, threads) == names.size()); });
        shards = ck.MappedShardCount();
        assert(OpenFiles() == files_before + shards);
        if (!error.empty()) return;
        for (const auto& name : names) {
          const auto& info = ck.Info(name);
          const int shard = std::stoi(name.substr(6)), at = name.back() - '0';
          assert(info.dtype == "I16" && info.shape == (std::vector<int64_t>{at + 1, 2}));
          assert(info.end - info.begin == size_t(4 * (at + 1)) && info.file == ck.IndexMap().at(name));
          assert(First(ck, name) == uint8_t(16 * shard + at) && *ck.Data(name) == uint8_t(16 * shard + at));
        }
        ck.EvictAndReleaseAll();
        assert(OpenFiles() == files_before);
        assert(Holds(Fault([&] { ck.Prefetch(names, threads); }), "shard mapping was released"));
        assert(OpenFiles() == files_before);
      };
      run();
      assert(Child([&] {
        st::Checkpoint ck(pack.root.string());
        ck.Prefetch(names, threads);
      }, &print) == (error.empty() ? 0 : 1));
      if (threads == 1) want = error, want_print = print, want_shards = shards;
      assert(error == want && print == want_print && shards == want_shards);
      assert(print == (error.empty() ? "" : error + "\n"));
    }
    ++(want.empty() ? loaded : refused);
  }
  assert(refused > 8 && loaded > 8);
}

// One allocation of Prefetch on the calling thread fails, a later one in each round. How many this thread makes depends on
// the shards that the other threads take, so the rounds have a fixed number. No shard stays open that the checkpoint does
// not count, and a later Prefetch gives all values.
static void PrefetchWithoutMemoryClosesShards() {
  const Pack pack;
  std::string map;
  std::vector<std::string> names;
  for (int s = 0; s < 6; ++s) {
    const std::string file = "part-" + std::to_string(s) + "-of-a-long-shard-name.safetensors";
    names.push_back("layer." + std::to_string(s) + ".a.long.tensor.name");
    Write(pack.At(file.c_str()), {{names.back(), "I16", {2}, uint8_t(s + 1)}});
    map += (map.empty() ? "\"" : ",\"") + names.back() + "\":\"" + file + "\"";
  }
  pack.Index("{\"weight_map\":{" + map + "}}");
  int refused = 0;
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  for (long fail = 0; fail < 200; ++fail) {
    const size_t before = OpenFiles();
    {
      st::Checkpoint ck(pack.root.string());
      allocations_left = fail;
      try {
        ck.Prefetch(names, 4);
      } catch (const std::bad_alloc&) {
        ++refused;
      } catch (const crucible::FatalError& error) {  // the read of a small value on this thread
        allocations_left = -1;
        assert(Holds(error.what(), "cannot allocate memory for the value"));
        ++refused;
      }
      allocations_left = -1;
      assert(OpenFiles() == before + ck.MappedShardCount());
      ck.Prefetch(names, 4);
      for (int s = 0; s < 6; ++s) assert(First(ck, names[size_t(s)]) == s + 1);
    }
    assert(OpenFiles() == before);
  }
  assert(refused > 10);
}

static void RunOnThreadsCallCount() {
  for (const size_t threads : {0, 1, 2, 8}) {
    std::atomic<size_t> calls{0};
    assert(crucible::RunOnThreads(threads, [&] { ++calls; }) == threads && calls == threads);
  }
}

// The sidecar path is a switch value, so it must name the file itself. A shard may be a link (a Hugging Face snapshot).
static void OverrideFollowsNoLink() {
  const Pack pack;
  Write(pack.At("side.safetensors"), {{"mtp.a", "F16", {4}, 9}});
  fs::create_symlink(pack.At("side.safetensors"), pack.At("link.safetensors"));
  std::string err;
  assert(Child([&] { st::Checkpoint(pack.root.string()).Override(pack.At("link.safetensors"), "mtp."); }, &err) == 1);
  assert(Holds(err, "link.safetensors") && Holds(err, "cannot open shard"));
  fs::rename(pack.At("one.safetensors"), pack.At("blob"));
  fs::create_symlink("blob", pack.At("one.safetensors"));
  st::Checkpoint ck(pack.root.string());
  assert(ck.Data("mtp.a")[0] == 1 && First(ck, "mtp.b") == 2);
}

// Prefetch holds small values by name. A file that takes over a name must drop the held value.
static void ReplacedNamesDropHeldValues() {
  const Pack pack;
  Write(pack.At("side.safetensors"), {{"mtp.a", "F16", {4}, 9}});
  st::Checkpoint ck(pack.root.string());
  assert(ck.Prefetch({"mtp.a", "mtp.b"}) == 2);
  assert(ck.Override(pack.At("side.safetensors"), "mtp.") == 1);
  assert(First(ck, "mtp.a") == 9 && First(ck, "mtp.b") == 2);
}

static void OverrideReportsItsNames() {
  const Pack pack;
  Write(pack.At("side.safetensors"), {{"mtp.b", "BF16", {2, 2}, 8}, {"mtp.a", "F16", {4}, 9}});
  Write(pack.At("bad.safetensors"), {{"mtp.a", "F16", {4}, 9}, {"trunk.c", "F16", {4}, 9}});
  st::Checkpoint ck(pack.root.string());
  std::vector<std::string> names{"stale"};
  assert(!Fault([&] { ck.Override(pack.At("bad.safetensors"), "mtp.", false, &names); }).empty());
  assert(names == std::vector<std::string>{"stale"});  // a refused file reports nothing
  assert(ck.Override(pack.At("side.safetensors"), "mtp.", false, &names) == 2);
  std::sort(names.begin(), names.end());
  assert((names == std::vector<std::string>{"mtp.a", "mtp.b"}));
}

// SEC-16: an extra file holds only the names of its role. The check comes before the first change of the checkpoint.
static void ExtraFilesKeepTheirScope() {
  const Pack pack;
  Write(pack.At("extra.safetensors"), {{"ple.x", "F16", {4}, 5}, {"trunk.c", "F16", {4}, 6}});
  Write(pack.At("scoped.safetensors"), {{"ple.x", "F16", {4}, 5}, {"ple.xy", "F16", {4}, 7}});
  for (const bool wins : {false, true}) {
    st::Checkpoint ck(pack.root.string());
    assert(Holds(Fault([&] { ck.AddFile("extra.safetensors", wins, "ple."); }), "trunk.c: tensor is outside ple."));
    assert(ck.MappedShardCount() == 0 && !ck.Has("ple.x") && First(ck, "trunk.c") == 3);
    // An exact name takes no longer name that starts with it.
    assert(Holds(Fault([&] { ck.AddFile("scoped.safetensors", wins, "ple.x", /*exact_name=*/true); }), "ple.xy"));
    assert(!ck.Has("ple.x") && !ck.Has("ple.xy"));
    ck.AddFile("scoped.safetensors", wins, "ple.");
    assert(First(ck, "ple.x") == 5 && First(ck, "ple.xy") == 7);
  }
  // The scope also holds for a file that an index shard load mapped before.
  st::Checkpoint ck(pack.root.string());
  assert(First(ck, "mtp.a") == 1);
  assert(Holds(Fault([&] { ck.AddFile("one.safetensors", false, "mtp."); }), "trunk.c"));
}

static void ReplacedPrefixKeepsItsScope() {
  const Pack pack;
  Write(pack.At("mtp4.safetensors"), {{"mtp.a", "F16", {4}, 9}, {"trunk.c", "F16", {4}, 6}});
  st::Checkpoint ck(pack.root.string());
  assert(Holds(Fault([&] { ck.ReplacePrefixWithFile("mtp4.safetensors", "mtp."); }), "trunk.c"));
  assert(ck.MappedShardCount() == 0 && ck.Has("mtp.b") && First(ck, "mtp.a") == 1 && First(ck, "trunk.c") == 3);
  // An empty prefix would drop every tensor of the index.
  assert(Holds(Fault([&] { ck.ReplacePrefixWithFile("mtp4.safetensors", ""); }), "prefix"));
  assert(ck.Has("mtp.b") && ck.Has("trunk.c"));
}

// A refused shard leaves no mapping, so a second read names the same cause.
static void RefusedShardLeavesNoState() {
  const Pack pack;
  WriteRaw(pack.At("one.safetensors"),
           "{\"mtp.a\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[0,8]},\"mtp.b\":{\"dtype\":\"F16\"}}", 8);
  st::Checkpoint ck(pack.root.string());
  const std::string first = Fault([&] { ck.Info("mtp.a"); });
  assert(Holds(first, "missing dtype, shape, or data_offsets") && ck.MappedShardCount() == 0);
  assert(Fault([&] { ck.Info("mtp.a"); }) == first);
}

static void ReleasedShardsNameTheTensor() {
  const Pack pack;
  st::Checkpoint ck(pack.root.string());
  assert(First(ck, "mtp.a") == 1);
  ck.EvictAndReleaseAll();
  assert(Holds(Fault([&] { ck.Prefetch({"mtp.a"}); }), "mtp.a: shard mapping was released"));
}

// The index is a regular file of at most 64 MiB. The alarm ends an open that waits for the writer of a FIFO.
static void IndexIsABoundedRegularFile() {
  const Pack pack;
  const std::string index = pack.At("model.safetensors.index.json");
  auto stops = [&](const std::string& reason) {
    std::string err;
    const int code = Child([&] { alarm(10); st::Checkpoint ck(pack.root.string()); }, &err);
    return code == 1 && Holds(err, reason);
  };
  fs::resize_file(index, (uintmax_t(64) << 20) + 1);
  assert(stops("larger than"));
  fs::remove(index);
  assert(mkfifo(index.c_str(), 0600) == 0);
  assert(stops("not a regular file"));
  fs::remove(index);
  fs::create_directory(index);
  assert(stops("not a regular file"));
}

static void HeaderLimits() {
  const Pack pack;
  const std::string file = pack.At("one.safetensors");
  auto fault = [&] {
    st::Checkpoint ck(pack.root.string());
    return Fault([&] { ck.Info("mtp.a"); });
  };
  auto tensor = [](const std::string& name, const std::string& dtype, const std::string& shape) {
    return "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[0,8]}";
  };
  const std::string good = tensor("mtp.a", "F16", "4");
  WriteRaw(file, "{" + good + "}", 8);
  assert(fault().empty());
  WriteRaw(file, "{" + good + "," + tensor(std::string(4096, 'n'), "F16", "4") + "}", 8);
  assert(fault().empty());
  WriteRaw(file, "{" + good + "," + tensor(std::string(4097, 'n'), "F16", "4") + "}", 8);
  assert(Holds(fault(), "string exceeds 4096 bytes"));
  WriteRaw(file, "{" + tensor("mtp.a", std::string(65, 'F'), "4") + "}", 8);
  assert(Holds(fault(), "string exceeds 64 bytes"));
  std::string ones = "4";
  for (int i = 1; i < 32; ++i) ones += ",1";
  WriteRaw(file, "{" + tensor("mtp.a", "F16", ones) + "}", 8);
  assert(fault().empty());
  WriteRaw(file, "{" + tensor("mtp.a", "F16", ones + ",1") + "}", 8);
  assert(Holds(fault(), "array exceeds 32 values"));
  // Metadata text has no limit of its own: it is checked and skipped.
  WriteRaw(file, "{\"__metadata__\":{\"note\":\"" + std::string(100000, 'm') + "\"}," + good + "}", 8);
  assert(fault().empty());
  // 100 MiB and one byte of header, in a sparse file.
  const uint64_t length = (uint64_t(100) << 20) + 1;
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    for (int i = 0; i < 8; ++i) out.put(char(length >> (8 * i)));
  }
  fs::resize_file(file, 8 + length + 8);
  assert(Holds(fault(), "header length exceeds 104857600 bytes"));
}

// SkipStr accepts and refuses the same texts as Str, and stops at the same byte.
static void SkippedStringsAreChecked() {
  const std::vector<std::string> texts = {"\"\"", "\"plain\"x", "\"a\\n\\u00e9\\ud83d\\ude00b\",", "\"open", "\"bad\\q\"",
                                          "\"\\ud83d\"", "\"\\ude00\"", "\"\\u12\"", "\"ctl\n\"", "\"end\\", "nostring"};
  for (const std::string& text : texts) {
    auto run = [&](bool skip) {
      st::Scanner sc(text, "JSON", /*recover=*/true);
      try {
        if (skip) sc.SkipStr();
        else sc.Str();
      } catch (const std::runtime_error& error) {
        return std::string(error.what());
      }
      return "ok " + std::to_string(sc.pos());
    };
    assert(run(true) == run(false));
  }
  const std::string three = "\"abc\"";
  st::Scanner fits(three, "JSON", true), over(three, "JSON", true);
  assert(fits.Str(3) == "abc");
  try { over.Str(2); assert(false); } catch (const std::runtime_error& error) { assert(Holds(error.what(), "exceeds 2 bytes")); }
}

// Hostile weight_map index with more than st::kMaxShardTensors entries must fail closed.
static void IndexWeightMapEnforcesMaxShardTensors() {
  const Pack pack;
  {
    std::ofstream out(pack.At("model.safetensors.index.json"), std::ios::binary | std::ios::trunc);
    out << "{\"weight_map\":{";
    for (size_t i = 0; i <= st::kMaxShardTensors; ++i) {
      if (i) out << ',';
      out << '"' << i << "\":\"s\"";
    }
    out << "}}";
    out.close();
    assert(out);
  }
  const std::string err = Fault([&] { st::Checkpoint ck(pack.root.string()); });
  assert(Holds(err, "index holds more than " + std::to_string(st::kMaxShardTensors) + " tensors"));
}

// OverrideFd binds to the single open descriptor across an atomic path swap (zero TOCTOU).
static void OverrideFdBindsSingleOpenAcrossPathSwap() {
  auto open_fds = [] {
    int count = 0;
    DIR* dir = opendir("/proc/self/fd");
    assert(dir);
    while (readdir(dir)) ++count;
    closedir(dir);
    return count;
  };
  const int before_fds = open_fds();
  {
    const Pack pack;
    const std::string side_a = pack.At("side_a.safetensors");
    const std::string side_b = pack.At("side_b.safetensors");
    const std::string side_live = pack.At("side_live.safetensors");
    Write(side_a, {{"mtp.a", "F16", {4}, 9}});
    Write(side_b, {{"mtp.a", "F16", {4}, 42}, {"mtp.b", "BF16", {2, 2}, 43}});
    fs::rename(side_a, side_live);
    const uint64_t expected_bytes = fs::file_size(side_live);

    std::string reason;
    const crucible::MtpSidecarFd fd = crucible::OpenMtpSidecar(side_live, &reason);
    assert(fd.Get() >= 0 && fd.Bytes() == expected_bytes);
    std::optional<uint64_t> hashed_bytes;
    const std::string id_a = crucible::SidecarIdFd(fd.Get(), &hashed_bytes);
    assert(hashed_bytes && *hashed_bytes == expected_bytes && id_a != "unreadable");

    // Atomically replace side_live with side_b before OverrideFd maps the pinned descriptor.
    fs::rename(side_b, side_live);

    st::Checkpoint ck(pack.root.string());
    std::vector<std::string> names;
    size_t mapped_bytes = 0;
    assert(ck.OverrideFd(fd.Get(), side_live, "mtp.", /*allow_empty=*/true, &names, &mapped_bytes) == 1);
    assert(mapped_bytes == expected_bytes);
    assert(names == std::vector<std::string>{"mtp.a"});
    assert(ck.Data("mtp.a")[0] == 9 && First(ck, "mtp.b") == 2);

    // Invalid, directory, and short (< 8 byte) FDs fail closed.
    assert(Holds(Fault([&] { ck.OverrideFd(-1, pack.At("bad_fd"), "mtp."); }), "invalid descriptor"));
    const st::FdGuard dir_fd(open(pack.root.c_str(), O_RDONLY | O_CLOEXEC));
    assert(dir_fd.Get() >= 0);
    assert(Holds(Fault([&] { ck.OverrideFd(dir_fd.Get(), pack.At("dir_fd"), "mtp."); }), "not a regular file"));
    const std::string short_path = pack.At("short.safetensors");
    std::ofstream(short_path, std::ios::binary) << "1234";
    const st::FdGuard short_fd(open(short_path.c_str(), O_RDONLY | O_CLOEXEC));
    assert(short_fd.Get() >= 0);
    assert(Holds(Fault([&] { ck.OverrideFd(short_fd.Get(), short_path, "mtp."); }), "shorter than 8 bytes"));
  }
  assert(open_fds() == before_fds);
}

int main() {
  PrefetchReadsHeadersAsOneThread();
  PrefetchWithoutMemoryClosesShards();
  RunOnThreadsCallCount();
  OverrideFollowsNoLink();
  ReplacedNamesDropHeldValues();
  OverrideReportsItsNames();
  ExtraFilesKeepTheirScope();
  ReplacedPrefixKeepsItsScope();
  RefusedShardLeavesNoState();
  ReleasedShardsNameTheTensor();
  IndexIsABoundedRegularFile();
  IndexWeightMapEnforcesMaxShardTensors();
  OverrideFdBindsSingleOpenAcrossPathSwap();
  HeaderLimits();
  SkippedStringsAreChecked();
  char dir[] = "/tmp/crucible-override-XXXXXX";
  assert(mkdtemp(dir));
  const fs::path root(dir);
  Write(root / "one.safetensors", {{"mtp.a", "F16", {4}, 1}, {"mtp.b", "BF16", {2, 2}, 2}, {"trunk.c", "F16", {4}, 3},
                                   {"mtp.q.trellis", "I16", {2, 2, 80}, 4}});
  {
    std::ofstream index(root / "model.safetensors.index.json");
    index << "{\"weight_map\":{\"mtp.a\":\"one.safetensors\",\"mtp.b\":\"one.safetensors\","
             "\"trunk.c\":\"one.safetensors\",\"mtp.q.trellis\":\"one.safetensors\"}}";
  }
  const std::string side = (root / "side.safetensors").string();
  Write(side, {{"mtp.a", "F16", {4}, 9}});
  {
    st::Checkpoint ck(root.string());
    assert(ck.Data("mtp.a")[0] == 1);
    assert(ck.Override(side, "mtp.") == 1);
    size_t bytes = 0;
    assert(ck.Data("mtp.a", &bytes)[0] == 9 && bytes == 8);
    assert(ck.Data("mtp.b")[0] == 2 && ck.Data("trunk.c")[0] == 3);
    assert(ck.Info("mtp.a").dtype == "F16");
  }
  {
    // Override before any original header is read.
    st::Checkpoint ck(root.string());
    assert(ck.Override(side, "mtp.") == 1);
    assert(ck.Data("mtp.a")[0] == 9 && ck.Data("mtp.b")[0] == 2);
  }
  {
    // A requantized EXL3 matrix may change its bit width: only the trellis word count differs.
    const std::string k6 = (root / "k6.safetensors").string();
    Write(k6, {{"mtp.q.trellis", "I16", {2, 2, 96}, 7}});
    st::Checkpoint ck(root.string());
    assert(ck.Override(k6, "mtp.") == 1);
    assert(ck.Info("mtp.q.trellis").shape[2] == 96 && ck.Data("mtp.q.trellis")[0] == 7);
  }
  // Each case must stop with exit 1 and name its own reason in the message.
  auto rejects = [&](const std::vector<T>& ts, const std::string& reason) {
    const std::string bad = (root / "bad.safetensors").string();
    Write(bad, ts);
    std::string err;
    const int code = Child([&] {
      st::Checkpoint ck(root.string());
      ck.Override(bad, "mtp.");
    }, &err);
    // The message names the sidecar file once, not dir_ + "//" + its absolute path.
    // Leak guard (M5): the message names the file, never the folder (a sidecar may sit in a private folder).
    return code == 1 && err.find(reason) != std::string::npos && err.find("//") == std::string::npos &&
           err.find("checkpoint error: bad.safetensors, tensor ") != std::string::npos &&
           err.find(root.string()) == std::string::npos && err.find(root.filename().string()) == std::string::npos;
  };
  const std::string shape = "override dtype or shape differs";
  assert(rejects({{"trunk.c", "F16", {4}, 9}}, "outside mtp."));
  assert(rejects({{"mtp.z", "F16", {4}, 9}}, "override tensor is not in the checkpoint"));
  assert(rejects({{"mtp.a", "BF16", {4}, 9}}, shape));           // dtype differs
  assert(rejects({{"mtp.b", "BF16", {4}, 9}}, shape));           // plain shape differs
  assert(rejects({}, "override file has no tensors"));
  {
    // The engine start asks for the empty case to be counted, not stopped here: it stops with exit 2 (mtp_sidecar.h).
    const std::string empty = (root / "empty.safetensors").string();
    Write(empty, {});
    st::Checkpoint ck(root.string());
    assert(ck.Override(empty, "mtp.", /*allow_empty=*/true) == 0);
    assert(ck.Data("mtp.a")[0] == 1);
  }
  assert(rejects({{"mtp.q.trellis", "I16", {2, 4, 96}, 7}}, shape));   // second tile dimension differs
  assert(rejects({{"mtp.q.trellis", "I16", {4, 2, 96}, 7}}, shape));   // first tile dimension differs
  assert(rejects({{"mtp.q.trellis", "I16", {2, 2, 112}, 7}}, shape));  // K7: the engine takes K 2 to 6
  assert(rejects({{"mtp.q.trellis", "I16", {2, 2, 120}, 7}}, shape));  // not a whole K
  assert(rejects({{"mtp.q.trellis", "I16", {2, 2, 40}, 7}}, shape));   // in range, not a whole K
  assert(rejects({{"mtp.q.trellis", "I16", {2, 2, 16}, 7}}, shape));   // K1
  assert(rejects({{"mtp.a", "F16", {8}, 7}}, shape));            // plain tensor shape differs
  {
    // A later geometry error on a replaced tensor names the sidecar file itself.
    std::string err;
    assert(Child([&] {
      st::Checkpoint ck(root.string());
      ck.Override(side, "mtp.");
      ck.Error("mtp.a", "geometry check");
    }, &err) == 1);
    assert(err.find("side.safetensors, tensor mtp.a: geometry check") != std::string::npos);
    assert(err.find(root.string()) == std::string::npos && err.find("//") == std::string::npos);
  }
  {
    // Leak guard (M5): no message prints a directory, also when the index or a shard is missing.
    std::string err;
    assert(Child([&] { st::Checkpoint ck(root.string()); ck.Override((root / "none").string(), "mtp."); }, &err) == 1);
    assert(err.find("none") != std::string::npos && err.find(root.string()) == std::string::npos);
    assert(Child([&] { st::Checkpoint ck(root.string()); ck.Error("not.a.tensor", "reason"); }, &err) == 1);
    assert(err.find("model.safetensors.index.json") != std::string::npos && err.find(root.string()) == std::string::npos);
    const std::string empty_dir = (root / "private-run-dir").string();
    fs::create_directory(empty_dir);
    assert(Child([&] { st::Checkpoint ck(empty_dir); }, &err) == 1);
    assert(err.find("private-run-dir") == std::string::npos && err.find(root.string()) == std::string::npos);
  }
  assert(Child([&] { st::Checkpoint ck(root.string()); ck.Override((root / "none").string(), "mtp."); }) == 1);
  fs::remove_all(root);
  std::puts("PASS: checkpoint override replaces only same-shape tensors under the prefix");
}
