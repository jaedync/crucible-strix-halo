// Faults and shared folders for engine/runtime/tap_segment_writer.h: a failed or killed system call at a chosen place, and
// two or more writers on one store. tests/formal/tap-segment-writer/ has the models of the same rules.
#undef _FORTIFY_SOURCE  // the fortified headers define some of the hooked calls too
#include "../engine/runtime/tap_segment_writer.h"

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::spec_train;

namespace {

// The hooked calls ask this function first. An errno other than 0 takes the place of the call. Each thread has its own.
thread_local std::function<int(const char* op, const std::string& file)> fault;

std::string PathOf(int fd) {
  char path[4096];
  const ssize_t n = ::readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), path, sizeof(path));
  return n > 0 ? std::string(path, static_cast<size_t>(n)) : std::string();
}

int Ask(const char* op, const std::string& file) {
  if (!fault) return 0;
  const auto now = std::exchange(fault, nullptr);  // the calls of the hook itself pass
  const int error = now(op, file);
  if (!fault) fault = now;
  return error;
}

template <class Real>
long Hooked(const char* op, const std::string& file, Real real) {
  if (const int error = Ask(op, file)) {
    errno = error;
    return -1;
  }
  return real();
}

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

template <class Fn>
bool Throws(Fn&& fn, const char* part) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(part) != std::string::npos) return true;
    std::fprintf(stderr, "expected \"%s\", got \"%s\"\n", part, e.what());
  }
  return false;
}

struct TempDir {
  fs::path path;
  TempDir() {
    std::string name = (fs::temp_directory_path() / "crucible-tsv2-fault-XXXXXX").string();
    if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
    path = name;
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

// A record of 256 bytes (channels = 20) or 384 bytes (channels = 50). The mark goes into the session, so each mark has other bytes.
Tsv2IndexEntry AppendMark(TapSegmentWriter& writer, uint64_t mark, uint32_t channels = 20) {
  Dct3Trace trace;
  trace.prompt = {1};
  trace.completion = {2};
  trace.mask = {0, 1};
  trace.vocab_size = 4;
  trace.session = mark;
  trace.is_public = true;
  const std::vector<uint16_t> taps(2 * channels, static_cast<uint16_t>(mark));
  return writer.Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, channels}, 2);
}

TapSegmentWriterOptions Group(size_t records, uint64_t segment_bytes = 640) {
  TapSegmentWriterOptions options;
  options.sync_group_records = records;
  options.max_segment_bytes = segment_bytes;
  return options;
}

// Reads each committed record with its checksum and gives the marks in index order.
std::vector<uint64_t> Marks(const fs::path& folder) {
  std::vector<uint64_t> marks;
  for (const auto& entry : ReadTsi2Index(folder)) marks.push_back(ReadTsv2Record(folder, entry).trace.session);
  return marks;
}
using List = std::vector<uint64_t>;

std::vector<std::string> Files(const fs::path& folder, const std::string& prefix) {
  std::vector<std::string> names;
  for (const auto& item : fs::directory_iterator(folder)) {
    if (item.path().filename().string().starts_with(prefix)) names.push_back(item.path().filename());
  }
  return names;
}

void TestFlushKeepsForeignCommit() {
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(4)), two(tmp.path, Group(1));
  AppendMark(one, 1);
  AppendMark(two, 2);  // it takes the same place, and commits
  CHECK(Throws([&] { one.Flush(); }, "Changed TSV2 index"));
  CHECK(Throws([&] { one.Close(); }, "Recover"));
  CHECK(Marks(tmp.path) == List{2});
  one.Recover();
  AppendMark(one, 3);
  one.Close();
  CHECK((Marks(tmp.path) == List{2, 3}));
}

void TestFlushRefusesOverwrittenRecords() {
  // The second writer has written over the first record of the group. The index is still the same.
  for (const uint32_t channels : {20u, 50u}) {
    TempDir tmp;
    TapSegmentWriter one(tmp.path, Group(4)), two(tmp.path, Group(4));
    AppendMark(one, 1);
    AppendMark(two, 2, channels);
    CHECK(Throws([&] { one.Flush(); }, "Buffered TSV2 records changed"));
    two.Flush();
    CHECK(Marks(tmp.path) == List{2});
  }
  // The same first record, and then another one of the same size: only the second header differs.
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(4)), two(tmp.path, Group(4));
  AppendMark(one, 1);
  AppendMark(one, 2);
  AppendMark(two, 1);
  AppendMark(two, 3);
  CHECK(Throws([&] { one.Flush(); }, "Buffered TSV2 records changed"));
  two.Flush();
  CHECK((Marks(tmp.path) == List{1, 3}));
}

void TestAppendDoesNotWriteIntoForeignRecord() {
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(4)), two(tmp.path, Group(4));
  AppendMark(one, 1);                                // bytes 0 to 256
  AppendMark(two, 2, 114);                           // bytes 0 to 640
  CHECK(fs::file_size(tmp.path / "00000000.tsv2") == 640);
  CHECK(Throws([&] { AppendMark(one, 3, 50); }, "Buffered TSV2 records changed"));  // it would end at 640 too
  two.Flush();
  CHECK(Marks(tmp.path) == List{2});
}

void TestFlushRefusesRemovedSegment() {
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(4)), two(tmp.path, Group(1));
  AppendMark(one, 1);
  two.Recover();  // the segment has no committed record, so it leaves
  CHECK(Throws([&] { one.Flush(); }, "Buffered TSV2 records changed"));
  CHECK(Marks(tmp.path).empty());
  AppendMark(two, 2);
  CHECK(Marks(tmp.path) == List{2});
}

void TestAppendOpensRemovedSegmentAgain() {
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(1)), two(tmp.path, Group(1));
  fault = [](const char* op, const std::string& file) {
    return std::string(op) == "pwrite" && file.ends_with(".tsv2") ? ENOSPC : 0;
  };
  CHECK(Throws([&] { AppendMark(one, 1); }, "pwrite"));
  fault = nullptr;
  two.Recover();
  AppendMark(one, 2);  // not into the file that has no name any more
  CHECK(fs::exists(tmp.path / "00000000.tsv2"));
  CHECK(Marks(tmp.path) == List{2});
}

void TestRolloverSealsAgainAtFlush() {
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(2)), two(tmp.path, Group(1));
  AppendMark(two, 1, 50);
  AppendMark(one, 2, 50);  // it does not fit, so the record waits in segment 1
  int calls = 0;
  fault = [&](const char* op, const std::string& file) {
    return std::string(op) == "pwrite" && file.ends_with(".tsv2") && ++calls > 1 ? EIO : 0;
  };
  const auto stop = fault;
  // A smaller record fits in segment 0. Its write stops after the header, and no truncate comes after it.
  fault = [&, stop](const char* op, const std::string& file) {
    return std::string(op) == "ftruncate" ? EIO : stop(op, file);
  };
  CHECK(Throws([&] { AppendMark(two, 3); }, "pwrite"));
  fault = nullptr;
  CHECK(fs::file_size(tmp.path / "00000000.tsv2") > 384);
  one.Flush();
  CHECK(fs::file_size(tmp.path / "00000000.tsv2") == 384);
  CHECK((Marks(tmp.path) == List{1, 2}));
}

void TestKilledWriteLeavesNoOldTail() {
  TempDir tmp;
  TapSegmentWriter one(tmp.path, Group(4));
  AppendMark(one, 1);
  const pid_t child = ::fork();
  if (child == 0) {
    // The same record goes over the buffered one, and a kill comes after its header. The file has the old length and the old
    // header, and other bytes can wait behind it.
    TapSegmentWriter two(tmp.path, Group(4));
    AppendMark(two, 5);
    int calls = 0;
    fault = [&](const char* op, const std::string&) {
      if (std::string(op) == "pwrite" && ++calls == 2) ::kill(::getpid(), SIGKILL);
      return 0;
    };
    TapSegmentWriter three(tmp.path, Group(4));
    AppendMark(three, 1);
    ::_exit(0);
  }
  int status = 0;
  CHECK(::waitpid(child, &status, 0) == child && WIFSIGNALED(status));
  CHECK(Throws([&] { one.Flush(); }, "Buffered TSV2 records changed"));
  CHECK(Marks(tmp.path).empty());
}

void TestSealMakesEarlierCutDurable() {
  TempDir tmp;
  const fs::path full = tmp.path / "00000000.tsv2";
  TapSegmentWriter writer(tmp.path, Group(1));
  AppendMark(writer, 1, 50);
  // The size that a power loss leaves: the one of the last fdatasync.
  uint64_t durable = 384;
  const auto watch = [&](const char* op, const std::string& file) {
    if (std::string(op) == "fdatasync" && file.ends_with(full.filename().string())) durable = fs::file_size(full);
    return 0;
  };
  // Record 2 has its bytes on the disk, and its publish fails. Then the next write cuts them and fails.
  fault = [&](const char* op, const std::string& file) { return watch(op, file) + (std::string(op) == "renameat" ? EIO : 0); };
  CHECK(Throws([&] { AppendMark(writer, 2); }, "renameat"));
  CHECK(durable == 640);
  fault = [&](const char* op, const std::string& file) { return watch(op, file) + (std::string(op) == "pwrite" ? ENOSPC : 0); };
  TapSegmentWriter next(tmp.path, Group(1));
  CHECK(Throws([&] { AppendMark(next, 3); }, "pwrite"));
  CHECK(fs::file_size(full) == 384);
  // The next record needs a new segment, so nobody cuts segment 0 after this.
  fault = watch;
  AppendMark(next, 4, 50);
  CHECK((Marks(tmp.path) == List{1, 4}));
  CHECK(durable == 384);

  // The sync of a seal fails one time. The next Recover has nothing to cut, and still needs the sync.
  TempDir again;
  const fs::path last = again.path / "00000000.tsv2";
  TapSegmentWriter one(again.path, Group(4)), two(again.path, Group(1));
  AppendMark(two, 1);
  AppendMark(one, 2);
  fault = [](const char* op, const std::string&) { return std::string(op) == "fdatasync" ? EIO : 0; };
  CHECK(Throws([&] { two.Recover(); }, "fdatasync"));
  int syncs = 0;
  fault = [&](const char* op, const std::string&) { return syncs += std::string(op) == "fdatasync", 0; };
  two.Recover();
  CHECK(syncs == 1 && fs::file_size(last) == 256);
  fault = nullptr;
}

void TestFailedDataSyncNeedsRecover() {
  TempDir tmp;
  TapSegmentWriter writer(tmp.path, Group(4));
  AppendMark(writer, 1);
  bool failed = false;
  // Linux reports a write-back error one time, and then marks the pages clean. A second fdatasync gives 0 without the data.
  fault = [&](const char* op, const std::string&) {
    return std::string(op) == "fdatasync" && !std::exchange(failed, true) ? EIO : 0;
  };
  CHECK(Throws([&] { writer.Flush(); }, "fdatasync"));
  CHECK(Throws([&] { writer.Close(); }, "Recover"));
  CHECK(Throws([&] { AppendMark(writer, 2); }, "Recover"));
  fault = nullptr;
  CHECK(ReadTsi2Index(tmp.path).empty());
  writer.Recover();
  AppendMark(writer, 3);
  writer.Close();
  CHECK(Marks(tmp.path) == List{3});
}

void TestFailedPublishDoesNotCommitLater() {
  TempDir tmp;
  TapSegmentWriter writer(tmp.path, Group(1));
  fault = [](const char* op, const std::string& file) {
    return std::string(op) == "pwrite" && file.find(".pending-") != std::string::npos ? ENOSPC : 0;
  };
  CHECK(Throws([&] { AppendMark(writer, 1); }, "pwrite"));
  fault = nullptr;
  // A retry without a look at the index can give record 1 two times.
  CHECK(Throws([&] { AppendMark(writer, 1); }, "Recover"));
  writer.Recover();
  AppendMark(writer, 1);
  CHECK(Marks(tmp.path) == List{1});
  CHECK(Files(tmp.path, ".pending-").empty());
}

void TestRecoverShowsGroupOfFailedSync() {
  TempDir tmp;
  TapSegmentWriter writer(tmp.path, Group(2));
  AppendMark(writer, 1);
  bool renamed = false;
  fault = [&](const char* op, const std::string&) {
    renamed |= std::string(op) == "renameat";
    return renamed && std::string(op) == "fsync" ? EIO : 0;
  };
  CHECK(Throws([&] { AppendMark(writer, 2); }, "fsync"));
  fault = nullptr;
  // The index has its new name already. Recover makes it durable and shows the group, so the caller does not write it again.
  writer.Recover();
  CHECK(writer.CommittedEntries().size() == 2);
  CHECK((Marks(tmp.path) == List{1, 2}));
}

void TestBackupLinkIsNotAnotherWriter() {
  TempDir tmp, backup;
  TapSegmentWriter writer(tmp.path, Group(4));
  AppendMark(writer, 1);
  fs::create_hard_link(tmp.path / "00000000.tsv2", backup.path / "00000000.tsv2");
  AppendMark(writer, 2);
  writer.Close();
  CHECK((Marks(tmp.path) == List{1, 2}));

  // The link of the backup stays when Recover of another writer removes the segment from the store.
  TempDir other;
  TapSegmentWriter one(other.path, Group(4)), two(other.path, Group(4));
  AppendMark(one, 1);
  fs::create_hard_link(other.path / "00000000.tsv2", backup.path / "removed.tsv2");
  two.Recover();
  CHECK(Throws([&] { one.Flush(); }, "Buffered TSV2 records changed"));
  one.Recover();
  AppendMark(one, 2);
  fs::create_hard_link(other.path / "00000000.tsv2", backup.path / "replaced.tsv2");
  two.Recover();
  AppendMark(two, 2);  // the same record in another file of the same name
  CHECK(Throws([&] { one.Flush(); }, "Buffered TSV2 records changed"));
  two.Flush();
  CHECK(Marks(other.path) == List{2});
}

void TestFailedWriteKeepsBufferedRecords() {
  TempDir tmp;
  TapSegmentWriter writer(tmp.path, Group(4));
  AppendMark(writer, 1);
  int calls = 0;
  fault = [&](const char* op, const std::string&) { return std::string(op) == "pwrite" && ++calls == 2 ? ENOSPC : 0; };
  CHECK(Throws([&] { AppendMark(writer, 2); }, "pwrite"));
  fault = nullptr;
  CHECK(writer.PendingCount() == 1);
  CHECK(fs::file_size(tmp.path / "00000000.tsv2") == 256);  // no part of record 2
  writer.Close();
  CHECK(Marks(tmp.path) == List{1});
}

void TestKilledPublishLeavesNoStaging() {
  TempDir tmp;
  for (int round = 0; round < 3; ++round) {
    const pid_t child = ::fork();
    if (child == 0) {
      TapSegmentWriter writer(tmp.path, Group(1));
      fault = [](const char* op, const std::string&) {
        if (std::string(op) == "renameat") ::kill(::getpid(), SIGKILL);
        return 0;
      };
      AppendMark(writer, 1);
      ::_exit(0);
    }
    int status = 0;
    CHECK(::waitpid(child, &status, 0) == child && WIFSIGNALED(status));
  }
  CHECK(Files(tmp.path, ".pending-").size() <= 1);
  // The staging file of a spool belongs to another program, which can still write it.
  std::FILE* spool = std::fopen((tmp.path / ".pending-0123456789abcdef0123456789abcdef").c_str(), "w");
  CHECK(spool != nullptr);
  if (spool) std::fclose(spool);
  TapSegmentWriter writer(tmp.path, Group(1));
  writer.Recover();
  CHECK((Files(tmp.path, ".pending-") == std::vector<std::string>{".pending-0123456789abcdef0123456789abcdef"}));
  CHECK(Files(tmp.path, "0000").empty());
  AppendMark(writer, 2);
  CHECK(Marks(tmp.path) == List{2});
}

void TestOpenSyncsFolders() {
  TempDir tmp;
  std::set<std::string> synced;
  fault = [&](const char* op, const std::string& file) {
    if (std::string(op) == "fsync") synced.insert(file);
    return 0;
  };
  const fs::path base = fs::canonical(tmp.path);
  { TapSegmentWriter writer(base / "new" / "store"); }
  CHECK(synced.contains(base) && synced.contains(base / "new") && synced.contains(base / "new" / "store"));
  // Another process made the folder and the index, and a kill came before its fsync. This writer reports what it finds as
  // committed, so it makes both durable.
  synced.clear();
  { TapSegmentWriter writer(base / "new" / "store"); }
  CHECK(synced.contains(base / "new") && synced.contains(base / "new" / "store"));
  // A process was killed after it made a folder higher in the path.
  fs::create_directory(base / "made");
  synced.clear();
  { TapSegmentWriter writer(base / "made" / "store"); }
  CHECK(synced.contains(base) && synced.contains(base / "made"));
  // A parent on a file system without a directory fsync.
  fault = [&](const char* op, const std::string& file) { return std::string(op) == "fsync" && file == base ? EINVAL : 0; };
  { TapSegmentWriter writer(base / "other"); }
  // An error of a disk is not such a file system.
  fault = [&](const char* op, const std::string& file) { return std::string(op) == "fsync" && file == base ? EIO : 0; };
  CHECK(Throws([&] { TapSegmentWriter writer(base / "last"); }, "fsync(parent)"));
  fault = nullptr;
}

// Four writers on one store, each on its own thread. A refused group is written again after Recover. Each record that a
// writer got as committed must be there one time, and each committed record must be readable.
void TestConcurrentWriters() {
  constexpr int kThreads = 4;
  constexpr int kSteps = 60;
  TempDir tmp;
  std::vector<std::vector<uint64_t>> acked(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      std::mt19937 rng(static_cast<uint32_t>(100 + t));
      TapSegmentWriter writer(tmp.path, Group(1 + static_cast<size_t>(t) % 3));
      std::vector<uint64_t> waiting;
      for (int i = 0; i < kSteps; ++i) {
        const uint64_t mark = static_cast<uint64_t>(t) * 1000 + static_cast<uint64_t>(i);
        try {
          if (rng() % 8 == 0) {
            writer.Recover();
            waiting.clear();
          }
          AppendMark(writer, mark, rng() % 2 ? 20 : 50);
          waiting.push_back(mark);
          if (rng() % 4 == 0) writer.Flush();
          if (writer.PendingCount() == 0) {
            acked[static_cast<size_t>(t)].insert(acked[static_cast<size_t>(t)].end(), waiting.begin(), waiting.end());
            waiting.clear();
          } else if (waiting.size() > writer.PendingCount()) {  // a rollover has committed the older ones
            const auto split = waiting.end() - static_cast<ptrdiff_t>(writer.PendingCount());
            acked[static_cast<size_t>(t)].insert(acked[static_cast<size_t>(t)].end(), waiting.begin(), split);
            waiting.erase(waiting.begin(), split);
          }
        } catch (const std::runtime_error&) {
          writer.Recover();
          waiting.clear();
        }
      }
    });
  }
  for (auto& thread : threads) thread.join();
  TapSegmentWriter(tmp.path, Group(1)).Recover();
  std::vector<uint64_t> marks;
  try {
    marks = Marks(tmp.path);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL a committed record is not readable: %s\n", e.what());
    ++g_failures;
  }
  std::multiset<uint64_t> found(marks.begin(), marks.end());
  for (const auto& list : acked) {
    for (const uint64_t mark : list) CHECK(found.count(mark) == 1);
  }
  std::map<uint32_t, uint64_t> ends;
  for (const auto& entry : ReadTsi2Index(tmp.path)) ends[entry.file_num] = entry.offset + entry.size;
  for (const auto& [number, end] : ends) CHECK(fs::file_size(tmp.path / io_detail::SegmentFileName(number)) == end);
}

}  // namespace

extern "C" ssize_t pwrite(int fd, const void* data, size_t size, off_t offset) {
  return Hooked("pwrite", PathOf(fd), [&] { return ::syscall(SYS_pwrite64, fd, data, size, offset); });
}
extern "C" int fdatasync(int fd) {
  return static_cast<int>(Hooked("fdatasync", PathOf(fd), [&] { return ::syscall(SYS_fdatasync, fd); }));
}
extern "C" int fsync(int fd) {
  return static_cast<int>(Hooked("fsync", PathOf(fd), [&] { return ::syscall(SYS_fsync, fd); }));
}
extern "C" int ftruncate(int fd, off_t size) noexcept {
  return static_cast<int>(Hooked("ftruncate", PathOf(fd), [&] { return ::syscall(SYS_ftruncate, fd, size); }));
}
extern "C" int renameat(int from, const char* old_name, int to, const char* name) noexcept {
  return static_cast<int>(Hooked("renameat", name, [&] { return ::syscall(SYS_renameat, from, old_name, to, name); }));
}

int main() {
  const std::pair<const char*, void (*)()> tests[] = {
      {"FlushKeepsForeignCommit", TestFlushKeepsForeignCommit},
      {"FlushRefusesOverwrittenRecords", TestFlushRefusesOverwrittenRecords},
      {"AppendDoesNotWriteIntoForeignRecord", TestAppendDoesNotWriteIntoForeignRecord},
      {"FlushRefusesRemovedSegment", TestFlushRefusesRemovedSegment},
      {"AppendOpensRemovedSegmentAgain", TestAppendOpensRemovedSegmentAgain},
      {"RolloverSealsAgainAtFlush", TestRolloverSealsAgainAtFlush},
      {"KilledWriteLeavesNoOldTail", TestKilledWriteLeavesNoOldTail},
      {"SealMakesEarlierCutDurable", TestSealMakesEarlierCutDurable},
      {"FailedDataSyncNeedsRecover", TestFailedDataSyncNeedsRecover},
      {"FailedPublishDoesNotCommitLater", TestFailedPublishDoesNotCommitLater},
      {"RecoverShowsGroupOfFailedSync", TestRecoverShowsGroupOfFailedSync},
      {"BackupLinkIsNotAnotherWriter", TestBackupLinkIsNotAnotherWriter},
      {"FailedWriteKeepsBufferedRecords", TestFailedWriteKeepsBufferedRecords},
      {"KilledPublishLeavesNoStaging", TestKilledPublishLeavesNoStaging},
      {"OpenSyncsFolders", TestOpenSyncsFolders},
      {"ConcurrentWriters", TestConcurrentWriters},
  };
  for (const auto& [name, test] : tests) {
    const int before = g_failures;
    try {
      test();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL %s: %s\n", name, e.what());
      ++g_failures;
    }
    fault = nullptr;
    std::printf("%s %s\n", g_failures == before ? "ok  " : "FAIL", name);
  }
  if (g_failures) return 1;
  std::printf("tap_segment_writer_fault_test: PASS\n");
  return 0;
}
