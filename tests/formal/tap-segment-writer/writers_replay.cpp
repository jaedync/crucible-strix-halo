// Replays the traces of writers.qnt. Each writer of the model is a real TapSegmentWriter on its own thread, and all of them use
// one real folder. A cut stops the call at the system call that the model names. A kill is a call after which no system call of
// this writer has an effect: the folder then has the same bytes as after SIGKILL (platform_probe.py checks SIGKILL and flock).
//
// The replay passes the turn with relaxed atomics and a raw futex, which ThreadSanitizer does not count as synchronization. So
// it reports each piece of memory that two writers share without a lock.
#include "hooks.h"

#include <array>
#include <atomic>
#include <climits>
#include <ctime>
#include <linux/futex.h>
#include <memory>
#include <optional>
#include <thread>

#include <engine/runtime/tap_segment_writer.h>

namespace {

using namespace crucible::spec_train;
using hooks::Call;
using hooks::Op;
using hooks::Verdict;

constexpr uint64_t kChunk = 128;
constexpr const char* kStaging = ".pending-index.tsi2";
const wire::Input* input = nullptr;  // set before the threads start

struct Command {
  enum Kind { kOpen, kAdd, kFlush, kRecover, kStop, kEnd };
  std::atomic<int> kind{kEnd}, group{0}, cap{0}, len{0}, tag{0}, close{0}, stop{0}, at{0}, k{0};
};
enum Stop { kNone, kFail, kKill };
enum At { kNowhere, kAtWrite, kAtSync, kAtStage, kAtRename };

// The replay has its own open file of the folder. While a writer works on the store, this file cannot get even a shared lock.
void ExpectLock(int probe, const std::string& name) {
  if (::flock(probe, LOCK_SH | LOCK_NB) == 0) wire::Fail("no lock on the folder at " + name);
}

class Plan : public hooks::Listener {
 public:
  Plan(int stop, int at, int k, int probe, const std::unique_ptr<TapSegmentWriter>& writer)
      : stop_(stop), at_(at), left_(uint64_t(k) * kChunk), probe_(probe), writer_(writer) {}
  bool fired = false;

  Verdict Before(const Call& call) override {
    const bool segment = call.name.ends_with(".tsv2");
    if (segment || call.name == kStaging || call.name == "index.tsi2") ExpectLock(probe_, call.name);
    if (fired) return {};
    if (at_ == kAtWrite && call.op == Op::Write && segment) return left_ ? Verdict{0, left_} : Fire(ENOSPC);
    if (at_ == kAtSync && call.op == Op::DataSync && writer_ && call.fd == writer_->active_seg_fd_.fd) return Fire(EIO);
    if (at_ == kAtStage && call.op == Op::Write && call.name == kStaging) {
      if (stop_ == kFail || half_) return Fire(ENOSPC);
      half_ = true;
      return {0, call.size / 2};
    }
    if (at_ == kAtRename && renamed_ && call.op == Op::Sync) return Fire(EIO);
    return {};
  }
  void After(const Call& call, long result) override {
    if (at_ == kAtWrite && call.op == Op::Write && call.name.ends_with(".tsv2")) {
      left_ -= uint64_t(result);
      if (left_ == 0 && stop_ == kKill) Fire(EIO);
    }
    if (call.op == Op::Rename) renamed_ = true;
  }

 private:
  Verdict Fire(int error) {
    fired = true;
    dead = stop_ == kKill;
    return {error};
  }
  int stop_, at_;
  uint64_t left_;
  int probe_;
  const std::unique_ptr<TapSegmentWriter>& writer_;
  bool half_ = false, renamed_ = false;
};

std::string Rows(const std::vector<Tsv2IndexEntry>& rows) {
  std::string text;
  for (const auto& e : rows) {
    int tag = 0;
    for (const auto& [key, bytes] : input->records) {
      if (bytes.size() == e.size && GetLe32(reinterpret_cast<const uint8_t*>(bytes.data()) + 60) == e.crc32c) tag = key.second;
    }
    text += std::to_string(e.file_num) + ":" + std::to_string(e.offset / kChunk) + "+" + std::to_string(e.size / kChunk) + "#" +
            std::to_string(tag) + ";";
  }
  return text;
}

Dct3Trace TraceOf(int tag) {
  Dct3Trace trace;
  trace.prompt = {1};
  trace.completion = {2};
  trace.mask = {0, 1};
  trace.vocab_size = 4;
  trace.session = uint64_t(tag);
  trace.is_public = true;
  return trace;
}

// One writer, with its thread. The commands go in and the texts come out through relaxed atomics. The signal fences keep the
// compiler from moving them across turn_, and TSan does not count the fences as synchronization.
class Actor {
 public:
  Actor(const std::filesystem::path& folder, int probe) : folder_(folder.string()), probe_(probe), thread_([this] { Loop(); }) {}
  ~Actor() {
    command.kind = Command::kEnd;
    Post(turn_, 1);
    thread_.join();
  }
  Command command;
  // Runs the command and gives "<result> <state of the writer>".
  std::string Run() {
    Post(turn_, 1);
    Wait(turn_, 1);
    std::string text;
    for (auto& letter : text_) {
      const char c = letter.load(std::memory_order_relaxed);
      if (!c) break;
      text.push_back(c);
    }
    return text;
  }

 private:
  static void Wait(std::atomic<int>& word, int value) {
    const struct timespec limit{60, 0};
    while (word.load(std::memory_order_relaxed) == value) {
      if (::syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, value, &limit, nullptr, 0) != 0 && errno == ETIMEDOUT)
        wire::Fail("a call does not end");
    }
    std::atomic_signal_fence(std::memory_order_acq_rel);
  }
  static void Post(std::atomic<int>& word, int value) {
    std::atomic_signal_fence(std::memory_order_acq_rel);
    word.store(value, std::memory_order_relaxed);
    ::syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
  }
  static int Get(const std::atomic<int>& value) { return value.load(std::memory_order_relaxed); }

  void Loop() {
    for (;;) {
      Wait(turn_, 0);
      const int kind = Get(command.kind);
      if (kind == Command::kEnd) return;
      const std::string result = Call(kind);
      const std::string text = result + " " + State();
      if (text.size() >= text_.size()) wire::Fail("the state is too long");
      for (size_t i = 0; i <= text.size(); ++i) text_[i].store(i < text.size() ? text[i] : 0, std::memory_order_relaxed);
      Post(turn_, 0);
    }
  }

  std::string Call(int kind) {
    Plan plan(Get(command.stop), Get(command.at), Get(command.k), probe_, writer_);
    std::string result = "ok";
    hooks::listener = &plan;
    try {
      Operate(kind);
    } catch (const StoreBudgetExceededError&) {
      result = "budget";
    } catch (const std::system_error& error) {
      result = plan.fired ? "failed" : error.what();
    } catch (const std::exception& error) {
      const std::string what = error.what();
      result = what.starts_with("Changed TSV2 index")             ? "changed"
               : what.starts_with("Buffered TSV2 records changed") ? "buffer"
               : what.ends_with("call Recover()")                  ? "recover"
               : what == "Full TSV2 index"                         ? "full"
                                                                   : what;
    }
    hooks::listener = nullptr;
    if (plan.dead) {
      writer_.reset();
      return "killed";
    }
    if (Get(command.stop) != kNone && !plan.fired) return "the cut did not come: " + result;
    return result;
  }

  void Operate(int kind) {
    if (kind == Command::kOpen) {
      TapSegmentWriterOptions options;
      options.sync_group_records = size_t(Get(command.group));
      options.max_segment_bytes = uint64_t(Get(command.cap)) * kChunk;
      options.max_store_bytes = input->bounds.at("BUDGET");
      options.max_index_bytes = 12 + kTsi2RowBytes * input->bounds.at("MAX_ROWS");
      writer_ = std::make_unique<TapSegmentWriter>(folder_, options);
    } else if (kind == Command::kAdd) {
      const int tag = Get(command.tag);
      const uint32_t channels = Get(command.len) == 2 ? 20 : 50;
      std::vector<uint16_t> taps(2 * channels);
      for (size_t i = 0; i < taps.size(); ++i) taps[i] = uint16_t(tag * 1000 + int(i));
      writer_->Append(TraceOf(tag), taps, Tsv2Geometry{1, 1, 1, 2, channels}, 2);
    } else if (kind == Command::kFlush) {
      if (Get(command.close)) writer_->Close();
      else writer_->Flush();
    } else if (kind == Command::kRecover) {
      writer_->Recover();
    } else {
      writer_.reset();
    }
  }

  std::string State() const {
    if (!writer_) return "down";
    std::vector<Tsv2IndexEntry> pending;
    for (const auto& rec : writer_->pending_) pending.push_back(rec.entry);
    if (writer_->PendingCount() != pending.size()) wire::Fail("PendingCount");
    std::string file = "none";
    if (writer_->active_seg_fd_) {
      file = std::to_string(writer_->active_seg_num_) + (writer_->ActiveSegmentIsInStoreLocked() ? "" : " without a name");
    }
    return "group=" + std::to_string(writer_->options_.sync_group_records) +
           " cap=" + std::to_string(writer_->options_.max_segment_bytes / kChunk) + " committed=" + Rows(writer_->CommittedEntries()) +
           " pending=" + Rows(pending) + " file=" + file + " stuck=" + std::to_string(int(writer_->needs_recover_));
  }

  std::string folder_;
  int probe_;
  std::unique_ptr<TapSegmentWriter> writer_;
  std::atomic<int> turn_{0};
  std::array<std::atomic<char>, 8192> text_{};
  std::thread thread_;
};

class World {
 public:
  World(const std::filesystem::path& folder, const wire::Input&) : folder_(folder) {
    std::filesystem::create_directories(folder_);
    probe_ = ::open(folder_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    for (const char* name : {"a", "b"}) {
      actors_.emplace(name, std::make_unique<Actor>(folder_, probe_));
      states_[name] = "down";
    }
  }
  ~World() {
    actors_.clear();
    ::close(probe_);
  }

  void Do(const wire::Step& step) {
    const std::string x = step.Str("x");
    Command& c = actors_.at(x)->command;
    for (auto* field : {&c.stop, &c.at, &c.k, &c.close}) *field = 0;
    std::string expected = "ok";
    if (step.action == "open") {
      c.kind = Command::kOpen, c.group = step.Int("group"), c.cap = step.Int("cap");
      if (step.Bool("killedAtStage")) c.stop = kKill, c.at = kAtStage, expected = "killed";
    } else if (step.action == "add" || step.action == "flush") {
      if (step.action == "add") c.kind = Command::kAdd, c.len = step.Int("len"), c.tag = step.Int("tag");
      else c.kind = Command::kFlush, c.close = step.Bool("close");
      static const std::map<std::string, int> stops = {{"none", kNone}, {"fail", kFail}, {"kill", kKill}};
      static const std::map<std::string, int> places = {
          {"none", kNowhere}, {"write", kAtWrite}, {"sync", kAtSync}, {"stage", kAtStage}, {"rename", kAtRename}};
      c.stop = stops.at(step.Str("cut.stop")), c.at = places.at(step.Str("cut.at")), c.k = step.Int("cut.k");
      expected = step.Str("result");
    } else {
      c.kind = step.action == "recover" ? Command::kRecover : Command::kStop;
    }
    const std::string text = actors_.at(x)->Run();
    if (!text.starts_with(expected + " ")) wire::Fail("the model has the result " + expected + ", the code has " + text);
    states_[x] = text.substr(expected.size() + 1);
    // Recover of one writer changes the file of another one. An empty flush reads the state again and has no effect.
    for (auto& [name, state] : states_) {
      const size_t at = state.find(" file=");
      if (name != x && at != std::string::npos) state = Refresh(state, at);
    }
  }

  std::string State() const {
    std::string text;
    for (const auto& [name, state] : states_) text += name + "{" + state + "} ";
    std::map<std::string, std::string> files;
    for (const auto& item : std::filesystem::directory_iterator(folder_)) files[item.path().filename()] = wire::Bytes(item.path());
    if (files.contains("index.tsi2")) {
      const std::string& bytes = files["index.tsi2"];
      text += "index=" + Rows(UnpackTsi2Index({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()}));
      files.erase("index.tsi2");
    } else {
      text += "no index";
    }
    text += files.erase(kStaging) ? " staging" : " clean";
    for (const auto& [name, bytes] : files) text += " " + name + "=" + Chunks(bytes);
    return text;
  }

  // One Recover at the end. replay.py then reads the store with tools/spec_train/segment.py.
  void End() {
    actors_.clear();
    TapSegmentWriter(folder_).Recover();
  }

 private:
  std::string Refresh(const std::string& state, size_t at) const {
    const size_t start = at + 6, end = state.find(" stuck=");
    const std::string file = state.substr(start, end - start);
    if (file == "none" || file.ends_with("a name")) return state;
    // A segment leaves only by its unlink, and the open file then has no name.
    if (std::filesystem::exists(folder_ / io_detail::SegmentFileName(uint32_t(std::stoul(file))))) return state;
    return state.substr(0, end) + " without a name" + state.substr(end);
  }
  static std::string Chunks(const std::string& bytes) {
    std::string text;
    for (size_t at = 0; at < bytes.size(); at += kChunk) {
      std::string id = "?";
      for (const auto& [key, record] : input->records) {
        for (size_t pos = 0; pos * kChunk < record.size(); ++pos) {
          if (record.compare(pos * kChunk, kChunk, bytes, at, kChunk) == 0)
            id = std::to_string(key.first) + "#" + std::to_string(key.second) + "." + std::to_string(pos);
        }
      }
      text += id + ";";
    }
    return text;
  }

  std::filesystem::path folder_;
  int probe_ = -1;
  std::map<std::string, std::unique_ptr<Actor>> actors_;
  std::map<std::string, std::string> states_;
};

struct Replay : World {
  Replay(const std::filesystem::path& folder, const wire::Input& all) : World((input = &all, folder), all) {}
};

}  // namespace

int main(int, char** argv) { return wire::Main<Replay>("writers", argv[1]); }
