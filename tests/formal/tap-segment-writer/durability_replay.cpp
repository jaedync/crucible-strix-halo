// Replays the traces of durability.qnt. A real TapSegmentWriter runs on a real folder and stops before each system call of the
// model. The Shadow keeps what a disk has for sure: the bytes that an fdatasync covered, and the names that an fsync of the folder
// covered. A power loss makes the folder again from the shadow and from the picks of the model.
#include "gate.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <set>

#include <engine/runtime/tap_segment_writer.h>

namespace {

using namespace crucible::spec_train;
namespace fs = std::filesystem;
using hooks::Op;

constexpr uint64_t kRecord = 256;
constexpr const char* kStaging = ".pending-index.tsi2";
const std::string kHole(kRecord, '\x11');  // a slot without bytes in front of a slot with bytes

struct Segment {
  std::map<int, std::string> synced;  // by slot in the file
  std::set<int> dirty;
};
struct Index {
  std::string bytes;
  bool synced = false;
};

int NumberOf(const std::string& name) { return name.ends_with(".tsv2") && name.size() == 13 ? std::stoi(name.substr(0, 8)) : -1; }

struct Shadow {
  explicit Shadow(fs::path store) : store_(std::move(store)) {}
  bool folder = false, staging = false, staged = false;
  std::map<int, std::shared_ptr<Segment>> live, durable;
  std::optional<Index> index;    // behind the name on the disk
  std::vector<Index> renamed;    // since the last fsync of the folder
  Index draft;

  std::string LiveBytes(int segment, int slot) const {
    const std::string bytes = wire::Bytes(store_ / io_detail::SegmentFileName(uint32_t(segment)));
    return size_t(slot) * kRecord < bytes.size() ? bytes.substr(size_t(slot) * kRecord, kRecord) : std::string();
  }
  void SyncData(int segment) {
    Segment& file = *live.at(segment);
    for (const int slot : file.dirty) file.synced[slot] = LiveBytes(segment, slot);
    file.dirty.clear();
  }
  // A failed fdatasync marks the written pages clean. A cut still waits for the next one.
  void FailSync(int segment) {
    std::erase_if(live.at(segment)->dirty, [&](int slot) { return !LiveBytes(segment, slot).empty(); });
  }
  void SyncNames() {
    durable = live;
    staging = fs::exists(store_ / kStaging);
    if (!renamed.empty()) index = renamed.back();
    renamed.clear();
    staged = false;
  }
  void After(const hooks::Call& call, long result) {
    const int segment = NumberOf(call.name);
    if (result < 0) return;
    if (call.op == Op::Open && call.name == kStaging) {
      staged = true;
      draft = {};
    } else if (call.op == Op::Open && segment >= 0 && (call.size & O_CREAT) && !live.contains(segment)) {
      live[segment] = std::make_shared<Segment>();
      if (durable.contains(segment)) durable[segment] = live[segment];  // the model forgets the removed file of this name
    } else if (call.op == Op::Write && segment >= 0) {
      live.at(segment)->dirty.insert(int(call.offset / kRecord));
    } else if (call.op == Op::DataSync) {
      SyncData(segment);
    } else if (call.op == Op::Rename) {
      renamed.push_back({wire::Bytes(store_ / "index.tsi2"), draft.synced});
    } else if (call.op == Op::Unlink && segment >= 0) {
      live.erase(segment);
    } else if (call.op == Op::Sync) {
      if (call.name == kStaging) draft.synced = true;
      else if (call.name == store_.filename()) SyncNames();
      else if (call.name == store_.parent_path().filename()) folder = true;
    }
  }
  // Before an ftruncate, while the bytes are still there.
  void Cut(int segment, uint64_t size) {
    const uint64_t old = fs::file_size(store_ / io_detail::SegmentFileName(uint32_t(segment)));
    for (uint64_t at = size; at < old; at += kRecord) live.at(segment)->dirty.insert(int(at / kRecord));
  }

 private:
  fs::path store_;
};

class World {
 public:
  World(const fs::path& folder, const wire::Input& input)
      : input_(input), per_segment_(int(input.bounds.at("PER_SEGMENT"))), slots_(int(input.bounds.at("MAX_ROWS"))),
        store_(folder / "store"), shadow_(store_) {
    fs::create_directories(folder);
  }

  void Do(const wire::Step& step) {
    const std::string& action = step.action;
    const bool ok = !step.picks.contains("ok") || step.Bool("ok");
    const int error = ok ? 0 : EIO;
    if (action == "makeFolder") {
      cap_ = step.Int("cap");
      Begin(kOpen);
    } else if (action == "write") {
      stop_ = step.Str("stop");
      Begin(kAppend);
      if (KilledWrite()) writer_.reset(), call_.reset();
      stop_ = "none";
    } else if (action == "sealBefore") {
      Begin(kFlush);
      if (!ok) shadow_.FailSync(int(writer_->CommittedEntries().back().file_num));
      Go(error);
    } else if (action == "dataSync") {
      if (!call_) Begin(kFlush);
      if (!ok) shadow_.FailSync(int(writer_->active_seg_num_));
      Go(error);
    } else if (action == "seal") {
      seal_error_ = error;
      Begin(kRecover);
      seal_error_ = 0;
    } else if (action == "stage") {
      staging_error_ = ok ? 0 : ENOSPC;
      Go();
      staging_error_ = 0;
    } else if (action == "kill") {
      call_.reset();
      writer_.reset();
    } else if (action == "powerLoss") {
      call_.reset();
      writer_.reset();
      LosePower(step);
    } else if (action == "evict") {
      Evict();
    } else {
      Go(error);  // parentSync, openSync, segmentSync, stageSync, rename, nameSync, unlink, recoverSync
    }
    if (!ok && call_) wire::Fail("the call goes on after the error, to " + call_->Place());
  }

  std::string State() {
    const std::string pc = Pc();
    std::string text = "pc=" + pc;
    if (writer_) {
      std::vector<Tsv2IndexEntry> pending;
      for (const auto& rec : writer_->pending_) pending.push_back(rec.entry);
      text += " committed=" + Ids(writer_->CommittedEntries()) + " pending=" + Ids(pending);
      if (!call_) text += " stuck=" + std::to_string(int(writer_->needs_recover_));
    }
    text += " | live folder=" + std::to_string(int(fs::exists(store_))) + " segments=" + LiveSegments() + " slots=";
    std::string dirty;
    for (int s = 0; s < slots_; ++s) {
      text += std::to_string(LiveId(s)) + ",";
      const auto file = shadow_.live.find(s / per_segment_);
      if (file != shadow_.live.end() && file->second->dirty.contains(s % per_segment_)) dirty += std::to_string(s) + ",";
    }
    const fs::path index = store_ / "index.tsi2";
    text += " index=" + (fs::exists(index) ? IndexIds(wire::Bytes(index)) : "none") +
            " staging=" + std::to_string(int(fs::exists(store_ / kStaging)));
    text += " | disk folder=" + std::to_string(int(shadow_.folder)) + " segments=";
    for (const auto& [number, file] : shadow_.durable) text += std::to_string(number) + ",";
    text += " slots=";
    for (int s = 0; s < slots_; ++s) {
      const int segment = s / per_segment_;
      const auto& names = shadow_.live.contains(segment) ? shadow_.live : shadow_.durable;
      const auto file = names.find(segment);
      text += std::to_string(file == names.end() ? 0 : IdOf(file->second->synced[s % per_segment_])) + ",";
    }
    return text + " index=" + (shadow_.index ? IndexIds(shadow_.index->bytes) : "none") +
           " staging=" + std::to_string(int(shadow_.staging)) + " | dirty=" + dirty;
  }

  // One more start at the end. replay.py then reads the store with tools/spec_train/segment.py.
  void End() {
    call_.reset();
    writer_.reset();
    TapSegmentWriter(store_).Recover();
  }

 private:
  enum Kind { kOpen, kAppend, kFlush, kRecover };

  std::string Pc() const {
    if (call_) return call_->Place();
    if (writer_) return clean_ ? "clean" : "idle";
    return refused_ ? "refused" : "down";
  }

  std::string Place(const hooks::Call& call) {
    if (call.op == Op::Truncate && NumberOf(call.name) >= 0) shadow_.Cut(NumberOf(call.name), call.size);
    // PublishIndexLocked removes an old staging file first.
    if (call.op == Op::Unlink && kind_ != kRecover && !std::exchange(unlinked_, true)) return "stage";
    if (call.op == Op::DataSync && kind_ == kFlush) return call.fd == writer_->active_seg_fd_.fd ? "dataSync" : "sealBefore";
    if (call.op == Op::Unlink && kind_ == kRecover && !std::exchange(unlinked_, true)) return "unlink";
    if (call.op == Op::Rename) return "rename";
    if (call.op != Op::Sync) return "";
    if (call.name == kStaging) return "stageSync";
    if (call.name == store_.parent_path().filename()) return "parentSync";
    if (call.name != store_.filename()) return "";
    if (kind_ == kRecover) return "recoverSync";
    if (renamed_) return "nameSync";
    return kind_ == kOpen ? "openSync" : "segmentSync";
  }
  bool KilledWrite() const { return stop_ == "cut" || stop_ == "kill"; }
  hooks::Verdict Pass(const hooks::Call& call) {
    if (call.op == Op::Write && NumberOf(call.name) >= 0 && (stop_ == "cut" || stop_ == "fail")) {
      call_->dead = stop_ == "cut";
      return {ENOSPC};
    }
    if (call.op == Op::Write && call.name == kStaging) return {staging_error_};
    if (call.op == Op::DataSync && seal_error_) {
      shadow_.FailSync(NumberOf(call.name));
      return {seal_error_};
    }
    return {};
  }
  void After(const hooks::Call& call, long result) {
    shadow_.After(call, result);
    if (call.op == Op::Rename) renamed_ = true;
    if (call.op == Op::Write && stop_ == "kill") call_->dead = true;  // only the header is there
  }

  // Starts a call and goes to its first place.
  void Begin(Kind kind) {
    kind_ = kind;
    renamed_ = unlinked_ = clean_ = false;
    call_ = std::make_unique<gate::Call>();
    call_->place = [this](const hooks::Call& call) { return Place(call); };
    call_->pass = [this](const hooks::Call& call) { return Pass(call); };
    call_->after = [this](const hooks::Call& call, long result) { After(call, result); };
    const int id = kind == kAppend ? ++writes_ : 0;
    call_->Start([this, kind, id] {
      if (kind == kOpen) {
        TapSegmentWriterOptions options;
        options.max_segment_bytes = uint64_t(cap_) * kRecord;
        options.sync_group_records = 1000;
        writer_ = std::make_unique<TapSegmentWriter>(store_, options);
      } else if (kind == kAppend) {
        Dct3Trace trace;
        trace.prompt = {1}, trace.completion = {2}, trace.mask = {0, 1}, trace.vocab_size = 4;
        trace.session = uint64_t(id), trace.is_public = true;
        std::vector<uint16_t> taps(40);
        for (size_t i = 0; i < taps.size(); ++i) taps[i] = uint16_t(id * 1000 + int(i));
        writer_->Append(trace, taps, Tsv2Geometry{1, 1, 1, 2, 20}, 2);
      } else if (kind == kFlush) {
        writer_->Flush();
      } else {
        writer_->Recover();
      }
    });
    Finish();
  }
  void Go(int error = 0) {
    if (!call_) wire::Fail("the code has ended the call");
    call_->Go(error);
    Finish();
  }
  void Finish() {
    if (call_->Running() || KilledWrite()) return;
    const std::string error = call_->Error();
    call_.reset();
    clean_ = kind_ == kRecover && error.empty();
    refused_ = error == "Missing TSV2 commit index";
  }

  void Evict() {
    for (auto& [number, file] : shadow_.live) {
      for (int slot = 0; slot < per_segment_; ++slot) {
        const std::string now = shadow_.LiveBytes(number, slot);
        if (file->dirty.contains(slot) || IdOf(now) <= 0 || now == file->synced[slot]) continue;
        std::string bytes = file->synced[slot];
        bytes.resize(kRecord);
        std::fstream out(store_ / io_detail::SegmentFileName(uint32_t(number)), std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(std::streamoff(uint64_t(slot) * kRecord));
        out << bytes;
      }
    }
  }

  static bool Has(const std::string& list, int value) { return ("," + list + ",").find("," + std::to_string(value) + ",") != std::string::npos; }

  void LosePower(const wire::Step& step) {
    std::map<int, std::string> files;
    std::map<int, std::shared_ptr<Segment>> all = shadow_.durable;
    for (const auto& [number, file] : shadow_.live) all[number] = file;
    for (const auto& [number, file] : all) {
      const bool sure = shadow_.live.contains(number) && shadow_.durable.contains(number);
      if (!sure && !Has(step.Str("segments"), number)) continue;
      std::string bytes;
      for (int slot = 0; slot < per_segment_; ++slot) {
        const int s = number * per_segment_ + slot;
        std::string part = file->synced[slot];
        if (Has(step.Str("kept"), s)) part = shadow_.LiveBytes(number, slot);
        if (Has(step.Str("torn"), s)) part = std::string(100, '\x22');
        if (part.empty()) continue;
        while (bytes.size() < size_t(slot) * kRecord) bytes += kHole;
        bytes.resize(size_t(slot) * kRecord);
        bytes += part;
      }
      files[number] = bytes;
    }
    std::optional<std::string> index;
    if (step.Str("index") != "none") {
      const Index* found = nullptr;
      if (shadow_.index && IndexIds(shadow_.index->bytes) == step.Str("index")) found = &*shadow_.index;
      for (const Index& one : shadow_.renamed) if (IndexIds(one.bytes) == step.Str("index")) found = &one;
      if (!found) wire::Fail("the code did not rename the index " + step.Str("index"));
      index = found->synced ? found->bytes : std::string(found->bytes.size(), '\0');
    }
    const bool folder = shadow_.folder || step.Bool("folder");
    const bool staging = step.Bool("staging");
    fs::remove_all(store_);
    shadow_ = Shadow(store_);
    if (!folder) return;
    fs::create_directory(store_);
    shadow_.folder = true;
    for (const auto& [number, bytes] : files) {
      wire::PutBytes(store_ / io_detail::SegmentFileName(uint32_t(number)), bytes);
      auto file = std::make_shared<Segment>();
      for (int slot = 0; slot < per_segment_; ++slot) {
        if (size_t(slot) * kRecord < bytes.size()) file->synced[slot] = bytes.substr(size_t(slot) * kRecord, kRecord);
      }
      shadow_.live[number] = shadow_.durable[number] = file;
    }
    if (index) wire::PutBytes(store_ / "index.tsi2", *index), shadow_.index = Index{*index, true};
    if (staging) wire::PutBytes(store_ / kStaging, "TSI2"), shadow_.staging = true;
  }

  // 0: no bytes. -1: other bytes than a complete record.
  int IdOf(const std::string& bytes) const {
    if (bytes.empty() || bytes == kHole) return 0;
    for (const auto& [key, record] : input_.records) if (record == bytes) return key.second;
    return -1;
  }
  int LiveId(int s) const { return IdOf(shadow_.LiveBytes(s / per_segment_, s % per_segment_)); }
  std::string LiveSegments() const {
    std::set<int> numbers;
    if (fs::exists(store_)) {
      for (const auto& item : fs::directory_iterator(store_)) {
        const std::string name = item.path().filename();
        if (NumberOf(name) >= 0) numbers.insert(NumberOf(name));
        else if (name != "index.tsi2" && name != kStaging) wire::Fail("an unknown file: " + name);
      }
    }
    std::string text;
    for (const int number : numbers) text += std::to_string(number) + ",";
    return text;
  }
  std::string Ids(const std::vector<Tsv2IndexEntry>& rows) const {
    std::string text = "[";
    for (const auto& e : rows) {
      int id = -1;
      for (const auto& [key, record] : input_.records) {
        if (GetLe32(reinterpret_cast<const uint8_t*>(record.data()) + 60) == e.crc32c) id = key.second;
      }
      text += std::to_string(id) + ",";
    }
    return text + "]";
  }
  std::string IndexIds(const std::string& bytes) const {
    try {
      return Ids(UnpackTsi2Index({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()}));
    } catch (const std::exception&) {
      return "torn";
    }
  }

  const wire::Input& input_;
  const int per_segment_, slots_;
  const fs::path store_;
  Shadow shadow_;
  std::unique_ptr<TapSegmentWriter> writer_;
  Kind kind_ = kOpen;
  bool renamed_ = false, unlinked_ = false, clean_ = false, refused_ = false;
  std::string stop_ = "none";  // of a write
  int seal_error_ = 0, staging_error_ = 0, writes_ = 0, cap_ = 0;
  std::unique_ptr<gate::Call> call_;  // the last member: its end uses the others
};

}  // namespace

int main(int, char** argv) { return wire::Main<World>("durability", argv[1]); }
