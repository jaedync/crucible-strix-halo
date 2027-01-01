// Replays the traces of spool.qnt: two WriteDct3Spool calls, a ReadDct3Spool call and a Recover of a store, all in one folder.
#include "gate.h"

#include <memory>
#include <optional>

#include <engine/runtime/tap_segment_writer.h>

namespace {

using namespace crucible::spec_train;
namespace fs = std::filesystem;
using hooks::Op;

struct Program {
  std::unique_ptr<gate::Call> call;
  int version = 0, error = 0;  // the error of the next write of staging bytes
  bool synced = false;
  std::string staging;  // the name of the staging file
};

class World {
 public:
  World(const fs::path& folder, const wire::Input& input) : input_(input), folder_(folder), target_(folder / "traces.dct3") {
    fs::create_directories(folder);
  }

  void Do(const wire::Step& step) {
    const std::string& action = step.action;
    const bool ok = action == "rename" || !step.picks.contains("ok") || step.Bool("ok");  // rename has no error in the model
    if (action == "powerLoss") return LosePower(step.Int("left"));
    if (action == "recoverStore") return TapSegmentWriter(folder_).Recover();
    if (action == "readOpen") return OpenReader();
    if (action == "readRest") {
      reader_->Go();
      if (!reader_->Error().empty()) wire::Fail("the reader failed: " + reader_->Error());
      return reader_.reset();
    }
    Program& me = programs_.at(step.Str("x"));
    if (action == "stage") {
      me.error = ok ? 0 : ENOSPC;
      Write(me, ok ? ++writes_ : 99);
    } else if (action == "kill") {
      me.call.reset();
    } else {
      me.call->Go(ok ? 0 : EIO);  // sync, rename, nameSync
    }
    if (!me.call || me.call->Running()) return;
    const std::string error = me.call->Error();
    if (error.empty() != ok) wire::Fail("the call ended with \"" + error + "\"");
    me.call.reset();
  }

  std::string State() const {
    std::string text;
    size_t staging = 0;  // a killed program leaves its file, and no other program can take that name
    for (const auto& [name, program] : programs_) {
      text += name + "=" + (program.call ? program.call->Place() : "idle") + " ";
      staging += program.call && !program.staging.empty() && fs::exists(folder_ / program.staging);
    }
    const int target = fs::exists(target_) ? VersionOf(wire::Bytes(target_)) : 0;
    text += "staging=" + std::to_string(staging) + " target=" + std::to_string(target) + " disk=" + std::to_string(disk_);
    return text + " reader=" + (reader_ ? "open" : std::to_string(read_));
  }

  void End() {
    for (auto& [name, program] : programs_) program.call.reset();
    reader_.reset();
  }

 private:
  int VersionOf(const std::string& bytes) const {
    for (const auto& [key, record] : input_.records) if (key.first == 0 && record == bytes) return key.second;
    return -1;
  }
  void Write(Program& me, int version) {
    me.version = version;
    me.synced = false;
    me.staging.clear();
    me.call = std::make_unique<gate::Call>();
    me.call->place = [this](const hooks::Call& call) -> std::string {
      if (call.op == Op::Rename) return "rename";
      if (call.op != Op::Sync) return "";
      return call.name.starts_with(".pending-") ? "sync" : call.name == folder_.filename() ? "nameSync" : "";
    };
    me.call->pass = [&me](const hooks::Call& call) { return hooks::Verdict{call.op == Op::Write ? me.error : 0}; };
    me.call->after = [this, &me](const hooks::Call& call, long result) {
      if (call.op == Op::Open && call.name.starts_with(".pending-") && result >= 0) me.staging = call.name;
      if (result != 0) return;
      if (call.op == Op::Rename) renamed_[me.version] = me.synced;
      if (call.op == Op::Sync && call.name.starts_with(".pending-")) me.synced = true;
      if (call.op == Op::Sync && call.name == folder_.filename()) {
        disk_ = VersionOf(wire::Bytes(target_));
        disk_synced_ = !renamed_.contains(disk_) ? disk_synced_ : renamed_[disk_];
        renamed_.clear();
      }
    };
    me.call->Start([this, version] {
      Dct3Trace trace;
      trace.prompt = {1}, trace.completion = {2}, trace.mask = {0, 1}, trace.vocab_size = 4;
      trace.session = uint64_t(version), trace.is_public = true;
      WriteDct3Spool(target_, {&trace, 1});
    });
  }
  void OpenReader() {
    reader_ = std::make_unique<gate::Call>();
    gate::Call* me = reader_.get();  // reader_ is null while the destructor ends the call
    me->after = [this, me](const hooks::Call& call, long) {
      if (call.op == Op::Open && call.name == target_.filename()) me->StopAt("open");
    };
    me->Start([this, me] {
      const auto traces = ReadDct3Spool(target_);
      if (!me->dead) read_ = traces.size() == 1 ? int(traces[0].session) : -1;
    });
  }
  void LosePower(int left) {
    End();
    if (left != disk_ && !renamed_.contains(left)) wire::Fail("the code did not rename version " + std::to_string(left));
    const bool synced = renamed_.contains(left) ? renamed_[left] : disk_synced_;
    fs::remove_all(folder_);
    fs::create_directories(folder_);
    if (left) wire::PutBytes(target_, synced ? input_.records.at({0, left}) : "DCT3");
    renamed_.clear();
    disk_ = left, disk_synced_ = synced, read_ = 0;
  }

  const wire::Input& input_;
  const fs::path folder_, target_;
  std::map<std::string, Program> programs_ = [] {
    std::map<std::string, Program> all;
    all["p"], all["q"];
    return all;
  }();
  std::unique_ptr<gate::Call> reader_;
  std::map<int, bool> renamed_;  // version, and an fsync of its staging file
  int disk_ = 0, writes_ = 0, read_ = 0;
  bool disk_synced_ = true;
};

}  // namespace

int main(int, char** argv) { return wire::Main<World>("spool", argv[1]); }
