// SPDX-License-Identifier: Apache-2.0
// Host-only ABI inspection. The production library links hy4flash_ffi.hip instead.
#include "hy4flash_backend.h"

namespace crucible::ffi::hy4flash {

class InspectionSession final : public Hy4Session {
 public:
  explicit InspectionSession(SessionInfo info) : info_(info) {}
  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return false; }
  Events Open(uint64_t, const OpenRequest&) override { Refuse(); }
  Events Chunk(uint64_t, size_t&) override { Refuse(); }
  Events Step(const std::vector<uint64_t>&) override { Refuse(); }
  Events VerifyStep(const std::vector<uint64_t>&) override { Refuse(); }
  Events SpecStep(uint64_t) override { Refuse(); }
  void Settle() override {}
  // Open refuses every request, so this session runs none.
  void Close(uint64_t) override { throw UnknownRequest("hy4flash: unknown request ID"); }
  [[noreturn]] static void Refuse() {
    throw Failure(CRUCIBLE_E_REFUSED, "hy4flash: inference requires the GPU plugin");
  }
 private:
  SessionInfo info_;
};

// Match the GPU loader without mapping the indexed weight shards.
static bool HasDraft(const Options& opts, const std::filesystem::path& root) {
  if (!opts.load.mtp_window) return false;
  if (!opts.mtp.empty()) return std::filesystem::is_regular_file(opts.mtp);
  if (std::filesystem::is_regular_file(root / "model.safetensors.index.json") &&
      st::Checkpoint(root.string()).Has("model.dfly_layers.final_norm.weight")) return true;
  return std::filesystem::is_regular_file(root / "mtp.safetensors");
}

class Inspector final : public EngineBackend {
 public:
  explicit Inspector(const Options& opts) : opts_(opts) {
    const std::filesystem::path root(opts.load.checkpoint);
    const auto config = h::ParseConfig(h::ReadConfig((root / "config.json").string()));
    if (!config.exl3) throw Failure(CRUCIBLE_E_CONFIG, "hy4flash: the target must use EXL3");
    info_ = ModelInfo(opts, opts.vision, HasDraft(opts, root));
  }
  EngineInfo Info() const override { return info_; }
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& sc) override {
    const auto draft = opts_.mtp.empty() ? h::kExl3DraftBytes : h::kBf16DraftBytes;
    const auto plan = Arena(opts_, sc, h::kHonkwareTextBytes, info_.has_vision ? h::kPackedVisionBytes : 0,
                            info_.max_spec ? draft : 0, 6);
    if (!plan.fits()) throw Failure(CRUCIBLE_E_REFUSED, std::string(plan.refusal));
    return std::make_unique<InspectionSession>(SessionInfo{sc.slots, info_.context, info_.prefill_rows});
  }
  int LogitRows() const override { return 0; }
  void CopyLogits(int, int, float*) override { InspectionSession::Refuse(); }
 private:
  Options opts_;
  EngineInfo info_;
};

std::unique_ptr<EngineBackend> Inspect(const Options& o) { return std::make_unique<Inspector>(o); }
}  // namespace crucible::ffi::hy4flash

namespace crucible::ffi {
std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& cfg) {
  return hy4flash::Inspect(hy4flash::Defaults(cfg));
}
std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& cfg, LineSink sink) {
  return std::make_unique<hy4flash::Serve>(cfg, std::move(sink), hy4flash::Inspect);
}
}  // namespace crucible::ffi
