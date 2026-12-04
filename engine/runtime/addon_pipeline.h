// First-class composable runtime addon pipeline (Architecture 3 Phase 2 foundation).
// Host-only C++20 (zero HIP dependency): immutable canonical AddonSet, deterministic
// SHA-256 tenant isolation compatible with AblatedTenant and LoopedTenant, zero-cost-when-off
// hook descriptors (LayerScheduleHook, LoraDeltaHook, ResidualHook), and mixed-batch
// micro-bucketing that separates stock T=1 steps from looped T=2..8 steps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "sha256.h"
#include "tenant.h"

namespace crucible {

inline constexpr int kAddonMinLoopPasses = 0;
inline constexpr int kAddonMaxLoopPasses = 8;
inline constexpr int kAddonLoopStateBase = 64;
inline constexpr int kAddonDefaultCoreStart = 16;
inline constexpr int kAddonDefaultCoreEnd = 32;
inline constexpr int kAddonDefaultLayers = 48;

// Immutable canonical set of runtime addons bound to a request.
class AddonSet {
 public:
  struct Spec {
    // 0 = stock (no loop adapter), 1 = coda-only control, 2..8 = looped core T=2..8.
    int loop_passes = 0;
    // Optional loop adapter identifier (empty means the default loaded sidecar).
    std::string loop_id;
    // True when per-request abliteration is active.
    bool ablate = false;
    // Optional ablation direction identifier (empty means the default loaded sidecar).
    std::string ablate_id;
    // Optional LoRA adapter identifiers (canonicalized: sorted and deduplicated).
    std::vector<std::string> lora_ids;
    // Optional orthogonal steering vector identifiers (canonicalized: sorted and deduplicated).
    std::vector<std::string> steer_ids;
  };

  AddonSet() = default;
  static AddonSet Stock();
  static AddonSet Make(Spec spec);

  int loop_passes() const noexcept { return loop_passes_; }
  const std::string& loop_id() const noexcept { return loop_id_; }
  bool ablate() const noexcept { return ablate_; }
  const std::string& ablate_id() const noexcept { return ablate_id_; }
  const std::vector<std::string>& lora_ids() const noexcept { return lora_ids_; }
  const std::vector<std::string>& steer_ids() const noexcept { return steer_ids_; }

  bool IsStock() const noexcept {
    return loop_passes_ == 0 && !ablate_ && lora_ids_.empty() && steer_ids_.empty();
  }
  bool HasLoop() const noexcept { return loop_passes_ > 0; }
  bool IsLoopedRecurrent() const noexcept { return loop_passes_ >= 2; }
  int ExtraLoopPasses() const noexcept { return loop_passes_ >= 2 ? (loop_passes_ - 1) : 0; }
  bool HasAblate() const noexcept { return ablate_; }
  bool HasLora() const noexcept { return !lora_ids_.empty() || loop_passes_ > 0; }
  bool HasSteer() const noexcept { return !steer_ids_.empty(); }
  bool HasResidualHook() const noexcept { return ablate_ || !steer_ids_.empty(); }

  // Deterministic, unambiguous length-prefixed canonical encoding.
  const std::string& CanonicalString() const noexcept { return canonical_; }

  bool operator==(const AddonSet& other) const noexcept { return canonical_ == other.canonical_; }
  bool operator!=(const AddonSet& other) const noexcept { return canonical_ != other.canonical_; }
  bool operator<(const AddonSet& other) const noexcept { return canonical_ < other.canonical_; }

 private:
  int loop_passes_ = 0;
  std::string loop_id_;
  bool ablate_ = false;
  std::string ablate_id_;
  std::vector<std::string> lora_ids_;
  std::vector<std::string> steer_ids_;
  std::string canonical_ = "stock";
};

// Derives an isolated 32-byte cache tenant from base_tenant and addons.
// Preserves exact bit compatibility with:
//   - Stock requests: returns base_tenant unchanged.
//   - Default unnamed ablate-only requests: matches AblatedTenant(base_tenant).
//   - Default unnamed loop-only requests: matches LoopedTenant(base_tenant, loop_passes).
//   - Combined or named addons: SHA256("crucible-addon-tenant-v1\0" || base_tenant || canonical).
StateTenant DeriveAddonTenant(const StateTenant& base_tenant, const AddonSet& addons);

// Maps (physical_layer, pass) to a logical KV/GDN state layer ID disjoint from [0, n_layers).
int AddonLoopStateLayer(int physical_layer, int pass, int core_start = kAddonDefaultCoreStart,
                        int core_end = kAddonDefaultCoreEnd);

// One logical layer execution step produced by LayerScheduleHook.
struct LayerStep {
  int logical_index = 0;
  int physical_layer = 0;
  int pass = 0;
  int state_layer = 0;
  bool save_anchor_before = false;
  bool save_mprev_after = false;
  bool ws_entry_before = false;
  bool mixer_before = false;
  bool post_core_after = false;
  bool coda_lora_active = false;
};

// Typed hook descriptor for looped layer schedules (zero-cost when active == false).
struct LayerScheduleHook {
  bool active = false;
  int loop_passes = 0;
  int core_start = kAddonDefaultCoreStart;
  int core_end = kAddonDefaultCoreEnd;
  int n_layers = kAddonDefaultLayers;
  std::string adapter_id;

  bool IsZeroCost() const noexcept { return !active; }
  int TotalLogicalSteps() const noexcept;
  std::vector<LayerStep> BuildSteps() const;
};

// Bitmask of model sites where LoRA/mixer deltas apply.
enum LoraSiteMask : uint32_t {
  kLoraSiteNone = 0u,
  kLoraSitePrelude = 1u << 0,
  kLoraSiteCore = 1u << 1,
  kLoraSiteCoda = 1u << 2,
  kLoraSiteAttention = 1u << 3,
  kLoraSiteMlp = 1u << 4,
  kLoraSiteAll = kLoraSitePrelude | kLoraSiteCore | kLoraSiteCoda | kLoraSiteAttention | kLoraSiteMlp,
};

// Typed hook descriptor for tiled LoRA / loop-mixer GEMM delta dispatch (zero-cost when off).
struct LoraDeltaHook {
  bool active = false;
  uint32_t site_mask = kLoraSiteNone;
  std::vector<std::string> adapter_ids;

  bool IsZeroCost() const noexcept { return !active; }
  bool AppliesTo(LoraSiteMask site) const noexcept { return active && (site_mask & site) != 0u; }
};

// Typed hook descriptor for per-request residual transforms (abliteration + steering).
struct ResidualHook {
  bool active = false;
  bool ablate = false;
  std::string ablate_id;
  std::vector<std::string> steer_ids;

  bool IsZeroCost() const noexcept { return !active; }
};

// Compiled immutable addon pipeline for a single AddonSet.
class AddonPipeline {
 public:
  static AddonPipeline Compile(const AddonSet& addons, int n_layers = kAddonDefaultLayers,
                               int core_start = kAddonDefaultCoreStart,
                               int core_end = kAddonDefaultCoreEnd);

  const AddonSet& addons() const noexcept { return addons_; }
  bool IsStockFastPath() const noexcept { return addons_.IsStock(); }
  const LayerScheduleHook& layer_schedule() const noexcept { return layer_schedule_; }
  const LoraDeltaHook& lora_delta() const noexcept { return lora_delta_; }
  const ResidualHook& residual_hook() const noexcept { return residual_hook_; }

  StateTenant DeriveTenant(const StateTenant& base_tenant) const {
    return DeriveAddonTenant(base_tenant, addons_);
  }

 private:
  AddonSet addons_;
  LayerScheduleHook layer_schedule_;
  LoraDeltaHook lora_delta_;
  ResidualHook residual_hook_;
};

// Input request slot for mixed-batch micro-bucketing.
struct BatchSlotAddon {
  int slot_id = 0;
  int rows = 1;
  StateTenant base_tenant = kLocalTenant;
  AddonSet addons;
};

struct BucketPlannerOptions {
  // Maximum total rows per micro-bucket (0 = unlimited).
  int max_rows_per_bucket = 16;
  // When true, stock (T=0) and default-ablate (T=0) slots may share a non-looped
  // bucket using per-row stock/ablate bitmasks when row count <= 64.
  // Looped slots (T=1..8), LoRA slots, and steering slots ALWAYS isolate from stock.
  bool allow_masked_ablate_with_stock = false;
};

// One homogeneous execution micro-bucket emitted by PlanAddonBuckets.
struct AddonBucket {
  bool stock_fast_path = false;
  int loop_passes = 0;
  int total_rows = 0;
  // Bitmask over bucket rows [0..total_rows-1]: bit i is 1 when row i is stock (not ablated).
  uint64_t stock_row_mask = 0;
  // Bitmask over bucket rows [0..total_rows-1]: bit i is 1 when row i is ablated.
  uint64_t ablate_row_mask = 0;
  std::string bucket_key;
  std::vector<int> slot_ids;
  std::vector<StateTenant> derived_tenants;
  AddonPipeline pipeline;
};

// Partitions a mixed batch into execution micro-buckets:
// - Stock slots run on stock_fast_path=true with zero addon overhead.
// - T=0 (stock/ablate) never mixes with T=1 (coda) or T=2..8 (looped).
// - Distinct loop_passes T=2..8, loop_ids, lora_ids, and steer_ids never mix.
std::vector<AddonBucket> PlanAddonBuckets(const std::vector<BatchSlotAddon>& slots,
                                          const BucketPlannerOptions& options = {});

}  // namespace crucible
