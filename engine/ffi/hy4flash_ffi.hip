// SPDX-License-Identifier: Apache-2.0
// GPU implementation of the v1 engine factories. The host plugin has separate factories.
#include "../model/hy4flash/gpu_model.h"
#include "../model/hy4flash/gpu_weights.h"
#include "../runtime/batch_admission.h"
#include "../runtime/constraint_vocab.h"
#include "hy4flash_backend.h"
#include "hy4flash_gpu_paged_storage.h"

#include <cstring>
#include <filesystem>
#include <set>

namespace crucible::ffi::hy4flash {
namespace {
namespace fs = std::filesystem;

// A pack replacement at the same path must not resume a previous checkpoint.
// Hash the file identities as well as the validated lookup maps. Reading every
// tensor again would turn a cold open into a second full checkpoint scan.
std::string SpillIdentity(const Options& o, h::Hy4GpuWeights& weights, const h::Hy4EngramReader& reader) {
  const fs::path root(o.load.checkpoint);
  std::set<fs::path> files{root / "config.json"};
  for (const auto& [key, shard] : weights.Checkpoint().IndexMap()) {
    if (key.starts_with("model.dfly_layers.") && (!weights.draft_bytes || !o.mtp.empty())) continue;
    files.insert(root / shard);
  }
  if (weights.draft_bytes) {
    if (!o.mtp.empty()) files.insert(o.mtp);
    else if (fs::exists(root / "mtp.safetensors")) files.insert(root / "mtp.safetensors");
  }
  const auto tables = h::engram_ssd::Resolve(root, o.engram_dir);
  files.insert(tables.files.begin(), tables.files.end());
  Sha256 hash;
  for (const auto& file : files) {
    struct stat st{};
    if (::stat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
      throw Failure(CRUCIBLE_E_CONFIG, "hy4flash: cannot identify checkpoint files");
    const uint64_t identity[] = {st.st_dev, st.st_ino, uint64_t(st.st_size), uint64_t(st.st_mtim.tv_sec),
                                 uint64_t(st.st_mtim.tv_nsec), uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec)};
    hash.Update(reinterpret_cast<const uint8_t*>(identity), sizeof(identity));
  }
  return "hy4flash|pack=" + hash.HexDigest() + "|map=" + std::to_string(reader.Hash()) +
         (reader.Packed() ? "|k4" : "|bf16") + "|draft=" + std::to_string(weights.draft_bytes);
}

Hy4FlashPagedKvOptions PoolOptions(const SessionConfig& sc, const h::Hy4ArenaPlan& plan, bool exact,
                                  const std::string& identity) {
  Hy4FlashPagedKvOptions pool;
  if (sc.kv_pages_per_segment) pool.pages_per_segment = sc.kv_pages_per_segment;
  pool.max_segments = plan.max_segments;
  pool.min_segments = sc.kv_min_segments ? sc.kv_min_segments : std::min(2u, uint32_t(plan.segments));
  pool.initial_segments = pool.min_segments;
  pool.max_slots = sc.slots;
  pool.reserve_bytes = uint64_t(sc.host_reserve_mib) << 20;
  pool.cache_budget_bytes = size_t(sc.cache_mib) << 20;
  pool.idle_shrink_seconds = sc.kv_idle_shrink_seconds;
  pool.cold_max_idle_seconds = sc.kv_cold_max_idle_seconds;
  pool.tier = plan.geometry.tier;
  pool.compact_index = plan.geometry.compact_index;
  pool.draft_enabled = plan.rollback_bytes > 0;
  pool.exact_mode = exact;
  pool.state_dir = sc.state_dir;
  pool.state_disk_gib = sc.state_disk_gib;
  pool.state_disk_write_gib_per_day = sc.state_disk_write_gib_per_day;
  pool.state_disk_max_temp_c = sc.state_disk_max_temp_c;
  pool.state_disk_write_delay_ms = sc.state_disk_write_delay_ms;
  pool.spill_identity = identity;
  return pool;
}

void Admit(const h::Hy4ArenaPlan& plan, const Hy4FlashPagedKvOptions& pool, uint64_t new_weights) {
  // The segment controller probes actual headroom again before each expansion.
  const auto fixed = plan.resident_bytes - plan.slab_bytes - plan.weights_bytes + new_weights;
  const auto device = fixed + plan.workspace.total_bytes + plan.screen_bytes + plan.segment_bytes * pool.initial_segments;
  const auto host = device + plan.staging_bytes + plan.cache_bytes + pool.reserve_bytes +
                    h::Hy4CheckpointPeakBytes(pool.cache_budget_bytes, pool.draft_enabled);
  const auto available = AvailableHostMemoryForStart();
  if (available && host > *available) throw Failure(CRUCIBLE_E_REFUSED, "hy4flash: insufficient available UMA at startup");
  size_t free = 0, total = 0;
  HIP_OK(hipMemGetInfo(&free, &total));
  if (device > free) throw Failure(CRUCIBLE_E_REFUSED, "hy4flash: insufficient device memory at startup");
}

class GpuEngine final : public EngineBackend {
  const Options options_;
  h::Hy4GpuWeights weights_;
  const h::Hy4EngramReader reader_;
  const EngineInfo info_;
  const std::string identity_;
  std::vector<float> last_;
  bool loaded_ = false;
 public:
  explicit GpuEngine(const Options& o)
      : options_(o), weights_(o.load.checkpoint, o.mtp, o.load.mtp_window != 0, o.vision),
        reader_(weights_.config, o.load.checkpoint, o.engram_dir, &weights_.Checkpoint()),
        info_(ModelInfo(o, weights_.vision_bytes != 0, weights_.draft_bytes != 0)),
        identity_(SpillIdentity(o, weights_, reader_)) {}
  EngineInfo Info() const override { return info_; }
  int LogitRows() const override { return int(last_.size() / h::kVocab); }
  void CopyLogits(int first, int rows, float* dst) override {
    if (!dst || first < 0 || rows < 1 || first > LogitRows() - rows)
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "hy4flash: invalid logit range");
    std::copy_n(last_.data() + size_t(first) * h::kVocab, size_t(rows) * h::kVocab, dst);
  }
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& sc) override {
    const auto& w = weights_;
    const auto plan = Arena(options_, sc, w.text_bytes, w.vision_bytes, w.draft_bytes, w.head_k);
    if (!plan.fits()) throw Failure(CRUCIBLE_E_REFUSED, std::string(plan.refusal));
    const auto pool = PoolOptions(sc, plan, options_.numerics.exact_mode, identity_);
    Admit(plan, pool, loaded_ ? 0 : w.DeviceBytes());
    if (!loaded_) {
      weights_.Load();
      loaded_ = true;
    }
    last_.clear();
    h::Hy4ModelView view{w.target, w.draft_bytes ? &w.draft : nullptr, w.vision_bytes ? &w.vision : nullptr};
    auto model = std::make_unique<h::Hy4GpuModel>(view, reader_, plan, sc.slots, options_.numerics);
    auto storage = std::make_unique<Hy4FlashGpuPagedStorage>(pool, model->Stream(), &model->Wait());
    for (int i = 0; i < sc.slots; ++i) {
      auto& slot = model->Slot(i);
      storage->AttachSlot(i, slot.device, slot.history, slot.rotary);
    }
    auto service = StartConstraintService([dir = options_.load.checkpoint] {
      return LoadConstraintVocab((fs::path(dir) / "tokenizer.json").string(), Hy4ConstraintFamily());
    });
    auto factory = ServeConstraintFactory(std::move(service), Hy4ConstraintFamily().think_end);
    return std::make_unique<RuntimeSession<h::Hy4GpuModel>>(options_, info_, sc, std::move(model), std::move(storage),
                                                            pool, std::move(factory), last_, w.head_k);
  }
};
}  // namespace
std::unique_ptr<EngineBackend> LoadGpu(const Options& opts) { return std::make_unique<GpuEngine>(opts); }
}  // namespace crucible::ffi::hy4flash

namespace crucible::ffi {
std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& cfg) {
  return hy4flash::LoadGpu(hy4flash::Defaults(cfg));
}
std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& cfg, LineSink sink) {
  return std::make_unique<hy4flash::Serve>(cfg, std::move(sink), hy4flash::LoadGpu);
}
}  // namespace crucible::ffi
