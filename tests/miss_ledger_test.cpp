// The miss ledger on the real BatchConversationCache and the disk tier: a state leaves by each cause
// (handover, evict, idle, budget, spill, stop, switch), and the next open of its prompt reports that lost_cause with
// best_tier and best_shared_tokens. A record that shares less than half of the prompt gives `new`. A refused stage
// reports the length of the refused disk state. The flows copy batched_serve.h (Release, Handover, OpenDisk,
// FlushToDisk); each step names its line there. Synthetic token ids only.
//
// MISS_LEDGER_JSON=PATH writes one record for each cause case.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <vector>

std::mutex pinned_mutex;
std::map<uintptr_t, size_t> pinned;
template<class T> int hipHostMalloc(T** out, size_t n) {
  std::lock_guard lock(pinned_mutex);
  *out = static_cast<T*>(std::malloc(n));
  pinned[uintptr_t(*out)] = n;
  return 0;
}
int hipHostFree(void* p) {
  std::lock_guard lock(pinned_mutex);
  assert(pinned.erase(uintptr_t(p)) == 1);
  std::free(p);
  return 0;
}
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t n, int) { std::memcpy(out, in, n); return 0; }
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) assert((expr) == 0)
#define HIP_OK_CLEANUP(x) HIP_OK(x)  // the destructor form (engine/gfx1151/common.h)
// The ledger file reaches the disk before its rename. This program's fsync counts the calls on the ledger's
// temporary file and on its folder, then does the real call (the executable's symbol comes before libc's).
#include <atomic>
#include <string>
#include <string_view>
#include <cerrno>
#include <cstdio>
#include <utility>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
std::atomic<int> ledger_file_syncs{0}, ledger_dir_syncs{0};
std::string ledger_dir;   // the folder of the ledger under test (set before the save)
// A full disk (review stop-fit L2): the fsync of the temporary ledger file fails with ENOSPC while this is set.
std::atomic<bool> fail_ledger_file_sync{false};
std::string FdPath(int fd) {
  char link[4096];
  const ssize_t n = readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), link, sizeof link - 1);
  return std::string(link, n > 0 ? size_t(n) : 0);
}
extern "C" int fsync(int fd) {
  const std::string path = FdPath(fd);
  const bool staged = path.find("/lost.ledger.tmp") != std::string::npos;
  if (staged) ++ledger_file_syncs;
  if (!ledger_dir.empty() && path == ledger_dir) ++ledger_dir_syncs;
  if (fail_ledger_file_sync && staged) {
    errno = ENOSPC;
    return -1;
  }
  return int(syscall(SYS_fsync, fd));
}
// A disk that fails in the middle of the lost ledger: while this is not negative, the first read of a lost.ledger is
// interrupted (EINTR), the next ones give that many bytes, and then each one fails with EIO.
std::atomic<int64_t> ledger_read_bytes{-1};
std::atomic<bool> ledger_read_interrupts{false};
extern "C" ssize_t read(int fd, void* data, size_t bytes) {
  if (ledger_read_bytes >= 0 && FdPath(fd).ends_with("/lost.ledger")) {
    if (ledger_read_interrupts.exchange(false)) { errno = EINTR; return -1; }
    if (ledger_read_bytes == 0) { errno = EIO; return -1; }
    const ssize_t n = ssize_t(syscall(SYS_read, fd, data, std::min(bytes, size_t(ledger_read_bytes))));
    if (n > 0) ledger_read_bytes -= n;
    return n;
  }
  return ssize_t(syscall(SYS_read, fd, data, bytes));
}
// A folder swap after the check (review stop-fit L3): the check of a folder at mode 0750 ends with the fchmod of its fd
// (state_private_dir.h Readable). When the fd is the folder `swap_after_mode`, the folder moves to `<name>.checked` and
// a new empty folder takes its path, as another process of this user could do between the check and the write.
std::string swap_after_mode;
extern "C" int fchmod(int fd, mode_t mode) noexcept {
  const int result = int(syscall(SYS_fchmod, fd, mode));
  if (!swap_after_mode.empty() && FdPath(fd) == swap_after_mode) {
    const std::string folder = std::exchange(swap_after_mode, std::string());
    if (::rename(folder.c_str(), (folder + ".checked").c_str()) != 0 || ::mkdir(folder.c_str(), 0700) != 0) std::abort();
  }
  return result;
}
#include "../engine/serve/batch_state_disk.h"
#include "../engine/serve/miss_ledger.h"
#include "support/disk_test_dir.h"
#include <chrono>
#include <fstream>
#include <future>
#include <iterator>
#include <string>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

using namespace crucible;
namespace fs = std::filesystem;

struct Snapshot {
  std::vector<int> hist;
  RetainedPrefix retained;
  ConversationResume resume;
  SnapshotBytes bytes;
  std::vector<std::pair<int, int>> qsa_layout;
};
using Tier = BatchDiskTier<Snapshot>;
using Cache = BatchConversationCache<Snapshot>;

namespace {
constexpr size_t kState = 2048;     // the tokens of each saved state (8 lost-record grid points)
constexpr size_t kBytes = 100;      // the budget bytes of each entry
constexpr size_t kTwo = 2 * kBytes + kBytes / 2;  // a host cache that holds two entries

// The temporary ledger files in `folder`.
size_t StagedLedgers(const fs::path& folder) {
  size_t files = 0;
  for (const auto& item : fs::directory_iterator(folder))
    files += item.path().filename().string().starts_with("lost.ledger.tmp");
  return files;
}

fs::path Home() {
  static const fs::path home = [] {
    const DiskTestDir dir = PickDiskTestDir("miss_ledger_test");
    ::setenv("HOME", dir.path.c_str(), 1);
    return dir.path;
  }();
  return home;
}
StateDiskOptions Options(const std::string& root, char identity = '7') {
  StateDiskOptions options;
  options.root = Home() / root;
  options.identity = std::string(64, identity);
  options.directory = std::string(16, identity) + "-" + std::string(16, identity) + "-" + std::string(16, identity);
  options.min_tokens = 12;
  options.log = [](const std::string&) {};
  options.free_space = [] { return uint64_t(1) << 40; };
  return options;
}
ConversationPolicy Policy() {
  ConversationPolicy policy;
  policy.prefill_rows = 8;
  return policy;
}
std::vector<int> Tokens(int first, size_t count) {
  std::vector<int> ids(count);
  std::iota(ids.begin(), ids.end(), first);
  return ids;
}
std::vector<int> Join(std::vector<int> a, const std::vector<int>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}
std::shared_ptr<const Snapshot> Make(std::span<const int> hist, bool tail, size_t boundary) {
  auto s = std::make_shared<Snapshot>();
  s->hist.assign(hist.begin(), hist.end());
  s->resume.length = hist.size();
  s->resume.prompt_only = !tail;
  s->resume.prompt_boundary = tail ? 0 : boundary;
  s->bytes = SnapshotBytes(3000 + hist.size());
  s->bytes.ForEachPiece(0, s->bytes.size(), [&](const SnapshotChunk& chunk, size_t inside, size_t count, size_t at) {
    for (size_t i = 0; i < count; ++i) chunk.host[inside + i] = uint8_t(at + i + hist.size());
  });
  return s;
}
// A prompt frontier of `position` tokens of `ids` (batched_serve.h Capture).
bool Save(Cache& cache, const std::vector<int>& ids, size_t position = kState, size_t bytes = kBytes) {
  return cache.Capture(ids, Policy(), {position, CacheRetention::Session}, bytes, uint64_t(64) << 30,
                       [&] { return Make(std::span<const int>(ids).first(position), false, ids.size() - 1); });
}
// A conversation: kState + 52 tokens of its own ids, so its frontier at kState is a resume point.
std::vector<int> Conversation(int n) { return Tokens(n * 1000000, kState + 52); }
// The next prompt of that conversation: its frontier, then new text.
std::vector<int> Next(int n, size_t more = 500) {
  auto ids = Conversation(n);
  ids.resize(kState);
  return Join(std::move(ids), Tokens(n * 1000000 + 700000, more));
}
DiskQuery Query(const std::vector<int>& prompt) { return {prompt, Policy(), prompt.size() - 1, prompt.size() - 1, 8, true}; }
// The open's ledger with no slot state (batched_serve.h Lookup, then BatchSession::Open's verdict): a miss.
BatchLedger Open(Cache& cache, const std::vector<int>& prompt, Tier* tier = nullptr) {
  const LedgerTiers tiers = tier ? tier->Ledger(cache, Query(prompt)) : cache.LedgerOf(prompt, Policy());
  return LedgerVerdict(tiers, prompt.size(), 0);
}
// The disk spill hook of batched_serve.h OpenDisk (`room`: what the test lets the writer hold).
void Wire(Cache& cache, Tier& tier, uint64_t room = UINT64_MAX) {
  cache.SetSpill([&cache, &tier, room](std::span<const int> key, const ConversationPolicy& policy,
                                      const std::shared_ptr<const Cache::Entry>& entry, int, uint64_t) {
    return tier.Spill(key, policy, entry, room, cache.Reading());
  });
  tier.Attach(cache);
}

struct Case { std::string name, want; BatchLedger got; };
std::vector<Case> cases;
void Expect(const std::string& name, const std::string& want, const BatchLedger& got, const char* tier, size_t shared) {
  cases.push_back({name, want, got});
  std::printf("case=%s lost_cause=%s best_tier=%s best_shared=%zu disk_shared=%zu\n", name.c_str(), got.lost_cause,
              got.best_tier, got.best_shared, got.disk_shared);
  assert(want == got.lost_cause);
  assert(std::string(tier) == got.best_tier);
  assert(got.best_shared == shared);
}

// A host entry leaves the host cache with no disk tier: `evict`. Its record shares the whole state.
void Evict() {
  Cache cache(kTwo, {}, 1, 1000, false);
  assert(Save(cache, Conversation(1)) && Save(cache, Conversation(2)) && Save(cache, Conversation(3)));
  Expect("evict", "evict", Open(cache, Next(1)), "lost", kState);
}
// Defect 2: the record shares less than half of the prompt (only the block): `new`, not the eviction.
void HalfRule() {
  Cache cache(kTwo, {}, 1, 1000, false);
  assert(Save(cache, Conversation(1)) && Save(cache, Conversation(2)) && Save(cache, Conversation(3)));
  const auto prompt = Next(1, 3 * kState);
  const BatchLedger got = Open(cache, prompt);
  assert(std::string(got.lost_cause) == "new" && std::string(got.best_tier) == "lost" && got.best_shared == kState);
  // The old miss word is kept as it was (add fields only, rename none).
  assert(std::string(cache.Diagnose(prompt, Policy(), prompt.size() - 1, prompt.size() - 1, 8, true).miss) == "evicted");
}
// The resume point of a session that no request used for the idle time leaves first: `idle`.
void Idle() {
  double now = 0;
  Cache cache(kTwo, {}, 1, 1000, false, 100);
  cache.SetClock([&] { return now; });
  assert(Save(cache, Conversation(1)));
  now = 500;
  assert(Save(cache, Conversation(2)) && Save(cache, Conversation(3)));
  Expect("idle", "idle", Open(cache, Next(1)), "lost", kState);
}
// The daily write budget refuses the spill of the evicted state: `budget`.
void Budget() {
  auto options = Options("states-budget");
  options.write_per_day = 1;
  Tier tier(options, false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, tier);
  assert(Save(cache, Conversation(1)) && Save(cache, Conversation(2)) && Save(cache, Conversation(3)));
  assert(tier.Drain(kDrainS));
  Expect("budget", "budget", Open(cache, Next(1), &tier), "lost", kState);
}
// The writer cannot hold the evicted state (no host room): `spill`.
void Spill() {
  Tier tier(Options("states-spill"), false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, tier, 0);
  assert(Save(cache, Conversation(1)) && Save(cache, Conversation(2)) && Save(cache, Conversation(3)));
  assert(tier.Drain(kDrainS));
  Expect("spill", "spill", Open(cache, Next(1), &tier), "lost", kState);
}
// Defect 1: an evicted state whose write ends is on disk: the best tier is the disk, and the record is no loss.
void Durable() {
  auto options = Options("states-durable");
  std::promise<void> release;
  std::shared_future<void> gate = release.get_future().share();
  options.before_write = [&] { gate.wait(); };
  Tier tier(options, false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, tier);
  assert(Save(cache, Conversation(1)) && Save(cache, Conversation(2)) && Save(cache, Conversation(3)));
  // The write waits: the state is queued, so the disk tier holds it (Pending).
  LedgerTiers tiers = tier.Ledger(cache, Query(Next(1)));
  assert(tiers.disk.shared == kState && tiers.lost.shared == 0);
  release.set_value();
  assert(tier.Drain(kDrainS));
  tiers = tier.Ledger(cache, Query(Next(1)));
  assert(tiers.disk.shared == kState && tiers.lost.shared == 0);
  const BatchLedger got = LedgerVerdict(tiers, Next(1).size(), 0);
  assert(std::string(got.best_tier) == "disk" && got.disk_shared == kState);
  // The open that reads it from disk uses the best state.
  const BatchLedger hit = LedgerVerdict(tiers, Next(1).size(), kState, "disk");
  assert(std::string(hit.lost_cause) == "none" && hit.resume_gap == 0 && std::string(hit.resume_tier) == "disk");
}
// A slot's tail leaves its slot at another session's open and the host cache refuses its copy (batched_serve.h
// Release: CaptureTail, then NoteRefused; no disk tier, so no direct spill): `handover`. Today it reports not_saved.
void Handover() {
  Cache cache(kTwo, {}, 1, 1000, false);
  assert(Save(cache, Conversation(1)));
  const auto tail = Join(Conversation(2), Tokens(2000000 + 900000, 100));
  const bool saved = cache.CaptureTail(tail, Policy(), 2 * kBytes, uint64_t(64) << 30,
                                       [&] { return Make(tail, true, 0); }, true);
  assert(!saved && std::string(cache.LastRefusal()) == "protected");
  cache.NoteRefused(tail, Policy(), Conversation(2).size(), "handover");
  const auto prompt = Join(tail, Tokens(2000000 + 950000, 400));
  Expect("handover", "handover", Open(cache, prompt), "lost", tail.size());
  // The legacy word stays.
  assert(std::string(cache.Diagnose(prompt, Policy(), prompt.size() - 1, prompt.size() - 1, 8, true).miss) == "not_saved");
}
// The record id of NoteRefused only saves NoteSpill a search: each result gives the same ledger with it and without it,
// also when a second refusal of the state replaced the record.
void SpillByRecord() {
  const auto tail = Join(Conversation(2), Tokens(2000000 + 900000, 100));
  for (const char* result : {"", "queued", "waiting", "present", "daily", "memory", "busy"}) {
    std::vector<uint8_t> ledgers[2];
    for (const bool by_record : {false, true}) {
      Cache cache(kTwo, {}, 1, 1000, false);
      cache.SetClock([] { return 5.0; });
      assert(Save(cache, Conversation(1)));
      const auto refuse = [&] {
        assert(!cache.CaptureTail(tail, Policy(), 2 * kBytes, uint64_t(64) << 30, [&] { return Make(tail, true, 0); }, true));
        return cache.NoteRefused(tail, Policy(), Conversation(2).size(), "handover");
      };
      const uint64_t replaced = refuse();
      assert(replaced != 0);
      cache.NoteSpill(tail, Policy(), result, by_record ? replaced : 0);
      ledgers[by_record] = cache.LedgerBytes();
      assert(refuse() != 0);
      cache.NoteSpill(tail, Policy(), result, by_record ? replaced : 0);
      const auto twice = cache.LedgerBytes();
      ledgers[by_record].insert(ledgers[by_record].end(), twice.begin(), twice.end());
    }
    assert(!ledgers[0].empty() && ledgers[0] == ledgers[1]);
  }
}
// The engine stops and its flush writes nothing (no time left, batched_serve.h FlushToDisk): the next start reads the
// ledger from the state root's side folder, and the open reports `stop`.
void Stop() {
  const auto options = Options("states-stop");
  {
    Tier tier(options, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, tier);
    assert(Save(cache, Conversation(1)));
    tier.NoteStop(cache);
    const int files = ledger_file_syncs, dirs = ledger_dir_syncs;
    const auto folder = fs::weakly_canonical(options.root).string() + ".ledger";
    ledger_dir = folder + "/" + options.directory;
    assert(tier.SaveLedger(cache));
    // The fsync of the file before the rename, and of its folder after it (a power loss keeps the old or the new
    // list, never a short one).
    if (ledger_file_syncs == files) std::fprintf(stderr, "miss_ledger_test: SaveLedger renamed an unsynced file\n");
    assert(ledger_file_syncs > files && ledger_dir_syncs > dirs);
    assert(fs::exists(ledger_dir + "/lost.ledger") && StagedLedgers(ledger_dir) == 0);
    ledger_dir.clear();
  }
  Tier tier(options, false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, tier);
  Expect("stop", "stop", Open(cache, Next(1), &tier), "lost", kState);
}
// The text that `body` writes to stderr (the tier logs there).
template<class Body>
std::string Stderr(Body body) {
  const fs::path file = Home() / "stderr.txt";
  std::fflush(stderr);
  const int saved = ::dup(2);
  const int out = ::open(file.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  assert(saved >= 0 && out >= 0 && ::dup2(out, 2) == 2);
  ::close(out);
  body();
  std::fflush(stderr);
  assert(::dup2(saved, 2) == 2);
  ::close(saved);
  std::ifstream in(file);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  fs::remove(file);
  std::fputs(text.c_str(), stderr);
  return text;
}
// Review cache-folder-r4 L-A for the side folder: the engine does not follow a `<root>.ledger` link (another user can
// make one beside a root in a shared sticky folder). The start reads no list through it, and a stop writes none.
void LedgerLink() {
  const auto source = Options("states-ledger-a");
  {
    Tier tier(source, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, tier);
    assert(Save(cache, Conversation(1)));
    tier.NoteStop(cache);
    assert(tier.SaveLedger(cache));
  }
  const fs::path planted = Home() / "states-ledger-a.ledger";
  const fs::path file = planted / source.directory / "lost.ledger";
  const auto size = fs::file_size(file);
  const auto time = fs::last_write_time(file);
  const fs::path link = Home() / "states-ledger-b.ledger";
  fs::create_symlink(planted, link);
  // Review state-dir-race L2: each refusal log names the reason (here the link).
  const std::string reason = "reason=folder error=" + link.string() + " is a link, and the engine does not follow a link";
  Tier tier(Options("states-ledger-b"), false);
  Cache cache(kTwo, {}, 1, 1000, false);
  const auto load = Stderr([&] { Wire(cache, tier); });
  assert(load.find("state_disk ledger_load result=refused " + reason) != std::string::npos);
  assert(tier.Enabled() && cache.LostRecords() == 0);
  assert(Save(cache, Conversation(2)));
  tier.NoteStop(cache);
  bool saved = true;
  const auto save = Stderr([&] { saved = tier.SaveLedger(cache); });
  assert(save.find("state_disk ledger_save result=refused " + reason) != std::string::npos);
  assert(cache.LostRecords() > 0 && !saved);
  assert(fs::file_size(file) == size && fs::last_write_time(file) == time);
}
// A failed ledger write (a full disk) keeps the old list and leaves no temporary file (review stop-fit L2: the
// `lost.ledger.tmp` file stayed until the next save).
void LedgerWriteFails() {
  const auto options = Options("states-full");
  Tier tier(options, false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, tier);
  assert(Save(cache, Conversation(1)));
  tier.NoteStop(cache);
  assert(tier.SaveLedger(cache));
  const std::string folder = fs::weakly_canonical(options.root).string() + ".ledger/" + options.directory;
  const auto size = fs::file_size(folder + "/lost.ledger");
  assert(Save(cache, Conversation(2)));
  tier.NoteStop(cache);
  fail_ledger_file_sync = true;
  bool saved = true;
  const auto log = Stderr([&] { saved = tier.SaveLedger(cache); });
  fail_ledger_file_sync = false;
  const bool left = StagedLedgers(folder) != 0;
  if (left) std::fprintf(stderr, "miss_ledger_test: a failed ledger write left a temporary file\n");
  assert(!saved && log.find("state_disk ledger_save result=refused reason=write") != std::string::npos);
  assert(fs::file_size(folder + "/lost.ledger") == size && !left);
  // The next save writes the new list.
  assert(tier.SaveLedger(cache) && fs::file_size(folder + "/lost.ledger") > size);
}
// The ledger file, its rename and the folder fsync go through the fd of the folder that the check opened (review
// stop-fit L3). A folder that takes the checked path after the check gets nothing; the checked folder gets the list.
void LedgerSwap() {
  const auto options = Options("states-swap");
  Tier tier(options, false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, tier);
  assert(Save(cache, Conversation(1)));
  tier.NoteStop(cache);
  assert(tier.SaveLedger(cache));
  const std::string folder = fs::weakly_canonical(options.root).string() + ".ledger/" + options.directory;
  const auto size = fs::file_size(folder + "/lost.ledger");
  fs::remove(folder + "/lost.ledger");
  fs::permissions(folder, fs::perms(0750));
  swap_after_mode = folder;
  const bool saved = tier.SaveLedger(cache);
  assert(swap_after_mode.empty());  // the swap came after the check
  const bool planted = fs::exists(folder + "/lost.ledger") || StagedLedgers(folder) != 0;
  if (planted) std::fprintf(stderr, "miss_ledger_test: the folder that took the checked path got the ledger\n");
  assert(!planted && fs::is_empty(folder));
  assert(saved && fs::file_size(folder + ".checked/lost.ledger") == size);
}
// Security review M-1: the lost list and its temporary name hold regular files of this user. A start reads nothing through
// a link and waits for no pipe, in its own folder and in the folder of another identity. A stop never opens what it finds
// at the temporary name, and removes the temporary files of a stopped engine.
void LedgerKinds() {
  ::alarm(60);  // an open that waits for the other end of a pipe ends the process
  const auto options = Options("states-kinds");
  const std::string side = fs::weakly_canonical(options.root).string() + ".ledger", folder = side + "/" + options.directory;
  const std::string file = folder + "/lost.ledger", target = side + "-target";
  const auto save = [&](int conversation) {
    Tier tier(options, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, tier);
    assert(Save(cache, Conversation(conversation)));
    tier.NoteStop(cache);
    assert(tier.SaveLedger(cache));
  };
  const auto records = [](const StateDiskOptions& at) {
    Tier tier(at, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, tier);
    return cache.LostRecords();
  };
  save(1);
  assert(records(options) == 1);
  // The start of another identity takes the newest list of the others, also a real one only.
  assert(records(Options("states-kinds", '8')) == 1);
  fs::rename(file, target);
  for (const bool pipe : {false, true}) {
    if (pipe) assert(::mkfifo(file.c_str(), 0600) == 0);
    else fs::create_symlink(target, file);
    assert(records(options) == 0 && records(Options("states-kinds", '8')) == 0);
    fs::remove(file);
  }
  // A folder of an identity that is a link.
  fs::rename(target, file);
  fs::rename(folder, folder + ".moved");
  fs::create_symlink(folder + ".moved", folder);
  assert(records(options) == 1);  // the moved folder itself is a folder of the side folder
  fs::rename(folder + ".moved", side + "-moved");
  fs::remove(folder);
  fs::create_symlink(side + "-moved", folder);
  assert(records(options) == 0 && records(Options("states-kinds", '8')) == 0);
  fs::remove(folder);
  fs::rename(side + "-moved", folder);
  // What stands at the names that a save uses or used: a pipe and a link stay, a file of a killed engine leaves.
  std::ofstream(target) << "keep";
  const std::string start = folder + "/lost.ledger.tmp", own = start + "." + std::to_string(::getpid()) + ".";
  assert(::mkfifo(start.c_str(), 0600) == 0 && ::mkfifo((own + "0").c_str(), 0600) == 0);
  fs::create_symlink(target, own + "1");
  std::ofstream(start + ".77.0") << "short";
  const auto size = fs::file_size(file);
  save(2);
  assert(fs::file_size(file) > size && StagedLedgers(folder) == 3 && !fs::exists(start + ".77.0"));
  assert(fs::file_size(target) == 4 && fs::is_regular_file(fs::symlink_status(file)));
  ::alarm(0);
}
// An I/O error in the middle of the list: no record of it is taken. Before, the part up to the error gave its records, as
// if the list ended there.
void LedgerReadFails() {
  const auto options = Options("states-read-fault");
  const fs::path file = fs::weakly_canonical(options.root).string() + ".ledger/" + options.directory + "/lost.ledger";
  const auto open = [&](int conversation) {
    Tier tier(options, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, tier);
    const size_t records = cache.LostRecords();
    if (conversation) {
      assert(Save(cache, Conversation(conversation)));
      tier.NoteStop(cache);
      assert(tier.SaveLedger(cache));
    }
    return records;
  };
  assert(open(1) == 0 && open(2) == 1 && open(0) == 2);
  const auto size = int64_t(fs::file_size(file));
  for (const auto& [bytes, records] : {std::pair{size - 1, size_t(0)}, {int64_t(0), size_t(0)}, {size + 1, size_t(2)}}) {
    ledger_read_interrupts = true, ledger_read_bytes = bytes;
    const size_t got = open(0);
    ledger_read_bytes = -1;
    assert(got == records && !ledger_read_interrupts);
  }
}
// The stop flush wrote the state; the next start has another state epoch, so the state is not readable: `switch`.
// With the same epoch the state is on disk (best tier disk, no loss).
void Switch() {
  const auto options = Options("states-switch");
  {
    Tier tier(options, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, tier);
    assert(Save(cache, Conversation(1)));
    assert(tier.FlushHost(cache) == 1 && tier.Drain(kDrainS));
    tier.NoteStop(cache);
    assert(tier.SaveLedger(cache));
  }
  {
    Tier same(options, false);
    Cache cache(kTwo, {}, 1, 1000, false);
    Wire(cache, same);
    const BatchLedger got = Open(cache, Next(1), &same);
    assert(std::string(got.best_tier) == "disk" && got.best_shared == kState && got.disk_shared == kState);
  }
  Tier other(Options("states-switch", '8'), false);
  Cache cache(kTwo, {}, 1, 1000, false);
  Wire(cache, other);
  Expect("switch", "switch", Open(cache, Next(1), &other), "lost", kState);
}
// The lineage counter: a later state of a conversation inherits it, another conversation gets a new one, and a state
// that a lost record holds half of inherits the record's number.
void Lineage() {
  Cache cache(kTwo, {}, 1, 1000, false);
  assert(Save(cache, Conversation(1), 1024));
  const uint64_t first = cache.LedgerOf(Next(1), Policy()).host.lineage;
  assert(first > 0);
  assert(Save(cache, Conversation(1)));
  assert(cache.LedgerOf(Next(1), Policy()).host.lineage == first);
  assert(Save(cache, Conversation(2)) && Save(cache, Conversation(3)) && Save(cache, Conversation(4)));
  const uint64_t two = cache.LedgerOf(Next(2), Policy()).lost.lineage;
  assert(two && two != first);
  // Conversation 1 left the host cache; its next turn's frontier inherits the record's number.
  const auto later = Join(Next(1, 600), Tokens(1000000 + 800000, 100));
  const LedgerTiers before = cache.LedgerOf(later, Policy());
  assert(before.lost.lineage == first);
  assert(Save(cache, later, kState + 512));
  assert(cache.LedgerOf(later, Policy()).host.lineage == first);
}
// The lost list holds 64 records and its file stays under 1 MiB.
void Bounds() {
  Cache cache(kTwo, {}, 1, 1000, false);
  for (int n = 1; n <= 70; ++n) assert(Save(cache, Conversation(n)));
  assert(cache.LostRecords() == 64);
  assert(cache.LedgerBytes().size() <= (size_t(1) << 20));
}
// A refused stage reports the length of the disk state that it refused, and what a read waits for.
void Stage() {
  Tier tier(Options("states-stage"), false);
  const auto ids = Conversation(1);
  const auto state = Make(std::span<const int>(ids).first(kState), false, ids.size() - 1);
  assert(tier.Disk().Spill(state->hist, Policy(), false, false, false, state, *state).empty() && tier.Drain(kDrainS));
  const auto refused = tier.StageWith(Query(Next(1)), 0, [](const StateMeta&) { return StageAdmit{0, "room"}; });
  assert(refused.state == StageState::None && refused.tokens == kState);
  assert(std::string(StageWaitCause(refused)) == "room");
  assert(std::string(StageWaitCause({StageState::Reading, kState, "start"})) == "reader");
  assert(std::string(StageWaitCause({StageState::Reading, kState, "writing"})) == "writer");
  assert(std::string(StageWaitCause({StageState::Reading, kState, "freeing"})) == "room");
  assert(std::string(StageWaitCause({StageState::None, 0, "nostate"})) == "none");
  assert(std::string(StageWaitCause({StageState::Ready, kState, "start"})) == "none");
}
// The verdict's rules on their own: closed words, the half rule on a live state, an undo, and the slot tiers first.
void Verdict() {
  LedgerTiers tiers;
  tiers.host = {kState, 3 * kState, nullptr, 5};
  // The prompt leaves a live state before its end: an undo.
  BatchLedger got = LedgerVerdict(tiers, kState + 100, 0);
  assert(std::string(got.lost_cause) == "undo" && std::string(got.best_tier) == "host" && got.lineage == 5);
  tiers.slot = {kState, kState, nullptr, 6};
  got = LedgerVerdict(tiers, kState + 100, 0);
  assert(std::string(got.best_tier) == "slot" && std::string(got.lost_cause) == "unknown");
  got = LedgerVerdict(tiers, kState + 100, kState, "slot", "tail");
  assert(std::string(got.lost_cause) == "none" && std::string(got.resume_point) == "tail");
  got = LedgerVerdict(LedgerTiers{}, 100, 0, "bogus", "bogus");
  assert(std::string(got.lost_cause) == "new" && std::string(got.resume_tier) == "none" &&
         std::string(got.resume_point) == "none" && std::string(got.best_tier) == "none");
  const std::string line = ReleaseLine("tail", 2, kState, "lost", "protected", 9, 0.5, 3);
  assert(line == "state_release kind=tail slot=2 tokens=2048 outcome=lost refusal=protected bytes=9 seconds=0.500000 "
                 "lineage=3\n");
  assert(ReleaseLine("tail", 2, 1, "gone", "a b", 0, 0, 0).find("outcome=- refusal=-") != std::string::npos);
}

void WriteJson() {
  const char* path = std::getenv("MISS_LEDGER_JSON");
  if (!path) return;
  std::ofstream out(path);
  out << "[";
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& c = cases[i];
    out << (i ? "," : "") << "\n {\"case\": \"" << c.name << "\", \"want\": \"" << c.want << "\", \"lost_cause\": \""
        << c.got.lost_cause << "\", \"best_tier\": \"" << c.got.best_tier << "\", \"best_shared_tokens\": "
        << c.got.best_shared << ", \"disk_shared_tokens\": " << c.got.disk_shared << "}";
  }
  out << "\n]\n";
}
}  // namespace

int main() {
  Verdict();
  Evict();
  HalfRule();
  Idle();
  Budget();
  Spill();
  Durable();
  Handover();
  SpillByRecord();
  Stop();
  Switch();
  LedgerLink();
  LedgerWriteFails();
  LedgerSwap();
  LedgerKinds();
  LedgerReadFails();
  Lineage();
  Bounds();
  Stage();
  WriteJson();
  std::printf("miss_ledger_test: %zu cause cases passed\n", cases.size());
  return 0;
}
