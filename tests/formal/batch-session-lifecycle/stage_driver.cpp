// Replays the disk-stage traces on the real BatchDiskTier::StageWith, Take and Consume. The disk below it is a fake with
// the replies of StateDisk, so the writer, the reader and the trim move only when a trace says so.
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// The pinned host memory that the disk headers name. No trace allocates a snapshot.
template <class T>
int hipHostMalloc(T** out, size_t bytes) { return (*out = static_cast<T*>(std::malloc(bytes))) ? 0 : 1; }
int hipHostFree(void* p) { return std::free(p), 0; }
constexpr int hipMemcpyDeviceToHost = 0, hipMemcpyHostToDevice = 1;
int hipMemcpy(void* out, const void* in, size_t bytes, int) { return std::memcpy(out, in, bytes), 0; }
int hipStreamSynchronize(int) { return 0; }
#define HIP_OK(expr) do { if ((expr) != 0) std::abort(); } while (0)
#define HIP_OK_CLEANUP(expr) HIP_OK(expr)
#include <engine/serve/batch_state_disk.h>

namespace {
struct Snapshot {};
constexpr size_t kPrompt = 60;
constexpr uint64_t kPayload = 100;
std::vector<int> Key(size_t rows) { return std::vector<int>(rows, 7); }
}  // namespace

template <>
class crucible::StateDisk<Snapshot> {
 public:
  struct ReadyState {
    std::shared_ptr<const Snapshot> snapshot;
    StateMeta meta;
  };
  explicit StateDisk(StateDiskOptions options) : enabled_(options.budget > 0) {}
  bool Enabled() const { return enabled_; }

  template <class Accept>
  std::optional<StageStatus> PollStaged(std::span<const int>, const ConversationPolicy&, bool, size_t floor, Accept accept) {
    for (auto it = reads.rbegin(); it != reads.rend(); ++it) {
      if (!accept(Meta(it->first))) continue;
      const auto [rows, state] = *it;
      if (state == StageState::Failed) return reads.erase(rows), StageStatus{state, rows, "io"};
      if (rows <= floor) return StageStatus{StageState::None, rows, "floor"};
      return StageStatus{state, rows, ""};
    }
    return std::nullopt;
  }
  template <class Accept>
  std::pair<std::optional<StateMeta>, std::optional<StateMeta>> BestAndPending(
      std::span<const int>, const ConversationPolicy&, bool, Accept accept, double max_age) const {
    std::optional<StateMeta> best, pending;
    for (const size_t rows : files)
      if (accept(Meta(rows))) best = Meta(rows);
    for (const auto& [rows, age] : jobs)
      if (age <= max_age && accept(Meta(rows))) pending = Meta(rows);
    return {best, pending};
  }
  StageStatus Stage(const StateMeta& meta, uint64_t room) {
    const size_t rows = meta.key.size();
    if (const auto found = reads.find(rows); found != reads.end()) return {found->second, rows, ""};
    if (!files.contains(rows)) return {StageState::Failed, rows, "missing"};
    if (meta.payload > room) return {StageState::None, rows, "memory"};
    reads[rows] = StageState::Reading;
    return {StageState::Reading, rows, ""};
  }
  template <class Accept>
  ReadyState Ready(std::span<const int>, const ConversationPolicy&, bool, Accept accept) {
    for (auto it = reads.rbegin(); it != reads.rend(); ++it)
      if (it->second == StageState::Ready && accept(Meta(it->first))) return {std::make_shared<Snapshot>(), Meta(it->first)};
    return {};
  }
  void Consume(const ReadyState& ready) { reads.erase(ready.meta.key.size()); }

  // A generated tail of these rows, as a finished turn spills it.
  static StateMeta Meta(size_t rows) {
    StateMeta meta;
    meta.key = Key(rows);
    meta.resume.length = rows;
    meta.payload = kPayload;
    return meta;
  }
  std::set<size_t> files{kPrompt};  // a state as long as the prompt never fits: it leaves no row to run
  std::map<size_t, double> jobs;    // the age of each queued write in seconds
  std::map<size_t, StageState> reads;

 private:
  bool enabled_;
};

namespace {
using Tier = crucible::BatchDiskTier<Snapshot>;
using crucible::StageState;
std::string where;
[[noreturn]] void Fail(const std::string& what) {
  std::cerr << "MISMATCH " << where << ": " << what << std::endl;
  std::_Exit(42);
}
template <class A, class B>
void Same(const std::string& what, const A& real, const B& model) {
  if (real == model) return;
  std::ostringstream text;
  text << what << ": code " << real << ", model " << model;
  Fail(text.str());
}
std::string Word(const std::string& word) { return word == "-" ? "" : word; }

struct World {
  Tier tier;
  crucible::ConversationPolicy policy;
  explicit World(const std::string& kind) : tier(Options(kind), false) {
    if (kind == "rope") policy.tenant = crucible::RopeTenant(policy.tenant, crucible::RopeMode::Yarn2);
  }
  static crucible::StateDiskOptions Options(const std::string& kind) {
    crucible::StateDiskOptions options;
    options.budget = kind == "off" ? 0 : 1;
    return options;
  }
};

struct Reply { std::string state, reason; size_t tokens = 0; int admits = 0; };

Reply Run(World& world, const std::string& op, size_t rows, const std::string& arg) {
  auto& disk = world.tier.Disk();
  const auto key = Key(kPrompt);
  crucible::DiskQuery query{.key = key, .policy = world.policy, .limit = kPrompt, .rows = 32, .replay = true};
  Reply out;
  if (op == "poll") {
    const auto status = world.tier.StageWith(query, rows, [&](const crucible::StateMeta& meta) {
      ++out.admits;
      if (arg == "refuse") return crucible::StageAdmit{kPayload, "protected"};
      if (arg == "wait") return crucible::StageAdmit{kPayload, nullptr, true};
      if (arg == "gone") disk.files.erase(meta.key.size());
      return crucible::StageAdmit{arg == "tight" ? kPayload - 1 : kPayload};
    });
    out.state = crucible::StageName(status.state), out.reason = status.reason, out.tokens = status.tokens;
  } else if (op == "take") {
    const auto ready = world.tier.Take(query, rows);
    out.state = ready.snapshot ? "taken" : "none", out.tokens = ready.meta.key.size();
    if (ready.snapshot) world.tier.Consume(ready);
  } else if (op == "queue") disk.jobs[rows] = 1;
  else if (op == "stick") disk.jobs[rows] = Tier::kPendingSeconds + 1;
  else if (op == "write") disk.jobs.erase(rows), disk.files.insert(rows);
  else if (op == "drop") disk.files.erase(rows);
  else if (op == "read") disk.reads[rows] = StageState::Ready;
  else if (op == "fail") disk.reads[rows] = StageState::Failed;
  else Fail("an unknown command " + op);
  return out;
}
}  // namespace

int main() {
  std::unique_ptr<World> world;
  std::string text, label, kind;
  size_t traces = 0, commands = 0;
  while (std::getline(std::cin, text)) {
    std::istringstream in(text);
    std::string head;
    in >> head;
    if (head == "TRACE") {
      std::string files;
      in >> label >> kind;
      world = std::make_unique<World>(kind);
      for (size_t rows; in >> rows;) world->tier.Disk().files.insert(rows);
      ++traces;
      continue;
    }
    std::string op, arg, state, reason;
    size_t rows = 0, tokens = 0;
    int admits = 0;
    in >> op >> rows >> arg >> state >> tokens >> reason >> admits;
    where = label + " (" + kind + ") step " + head + " " + op + " " + std::to_string(rows) + " " + arg;
    const Reply out = Run(*world, op, rows, arg);
    Same("state", out.state, Word(state));
    Same("tokens", out.tokens, tokens);
    Same("reason", out.reason, Word(reason));
    Same("admit calls", out.admits, admits);
    const auto& disk = world->tier.Disk();
    for (const size_t size : {size_t(32), size_t(48)}) {
      std::string file, job, read;
      if (!(in >> file >> job >> read)) Fail("the state line is short");
      const std::string name = std::to_string(size) + " rows ";
      Same(name + "on disk", disk.files.contains(size), file == "1");
      Same(name + "queued", disk.jobs.contains(size), job != "-");
      const auto found = disk.reads.find(size);
      Same(name + "read", found == disk.reads.end() ? std::string() : crucible::StageName(found->second), Word(read));
    }
    ++commands;
  }
  std::cout << "PASS " << traces << " traces, " << commands << " commands\n";
}
