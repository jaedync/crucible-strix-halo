#include <limits>
#include "addon_pipeline.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <stdexcept>
#include <utility>

namespace crucible {
namespace {

void ValidateIdentifier(std::string_view id, const char* field_name) {
  if (id.empty()) {
    throw std::invalid_argument(std::string(field_name) + " identifier must not be empty");
  }
  if (id.size() > 128) {
    throw std::invalid_argument(std::string(field_name) + " identifier exceeds 128 bytes");
  }
  for (unsigned char c : id) {
    const bool ok = std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == ':' || c == '/';
    if (!ok) {
      throw std::invalid_argument(std::string(field_name) + " identifier contains invalid character");
    }
  }
}

void AppendLengthPrefixed(std::string& out, std::string_view value) {
  out += std::to_string(value.size());
  out.push_back(':');
  out.append(value.data(), value.size());
}

std::string EncodeCanonical(int loop_passes, const std::string& loop_id, bool ablate,
                            const std::string& ablate_id, const std::vector<std::string>& lora_ids,
                            const std::vector<std::string>& steer_ids) {
  if (loop_passes == 0 && !ablate && lora_ids.empty() && steer_ids.empty()) {
    return "stock";
  }
  std::string out = "v1|";
  if (loop_passes > 0) {
    out += "loop=" + std::to_string(loop_passes);
    if (!loop_id.empty()) {
      out.push_back('@');
      AppendLengthPrefixed(out, loop_id);
    }
    out.push_back('|');
  }
  if (ablate) {
    out += "ablate=1";
    if (!ablate_id.empty()) {
      out.push_back('@');
      AppendLengthPrefixed(out, ablate_id);
    }
    out.push_back('|');
  }
  if (!lora_ids.empty()) {
    out += "lora=" + std::to_string(lora_ids.size()) + "[";
    for (size_t i = 0; i < lora_ids.size(); ++i) {
      if (i > 0) out.push_back(',');
      AppendLengthPrefixed(out, lora_ids[i]);
    }
    out += "]|";
  }
  if (!steer_ids.empty()) {
    out += "steer=" + std::to_string(steer_ids.size()) + "[";
    for (size_t i = 0; i < steer_ids.size(); ++i) {
      if (i > 0) out.push_back(',');
      AppendLengthPrefixed(out, steer_ids[i]);
    }
    out += "]|";
  }
  return out;
}

std::vector<std::string> CanonicalizeIdList(std::vector<std::string> ids, const char* field_name) {
  for (const std::string& id : ids) ValidateIdentifier(id, field_name);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

std::string BucketGroupKey(const AddonSet& addons, bool allow_masked_ablate_with_stock) {
  if (addons.IsStock()) return "0:stock";
  // Optional masked-ablate sharing with stock: only for default unnamed ablate with T=0 and no LoRA/steer.
  if (allow_masked_ablate_with_stock && addons.loop_passes() == 0 && addons.ablate() &&
      addons.ablate_id().empty() && addons.lora_ids().empty() && addons.steer_ids().empty()) {
    return "0:stock";
  }
  // Prefix with loop_passes so buckets sort cleanly: T=0 non-stock, then T=1, T=2, ..., T=8.
  return std::to_string(addons.loop_passes()) + ":" + addons.CanonicalString();
}

}  // namespace

AddonSet AddonSet::Stock() { return AddonSet(); }

AddonSet AddonSet::Make(Spec spec) {
  if (spec.loop_passes < kAddonMinLoopPasses || spec.loop_passes > kAddonMaxLoopPasses) {
    throw std::invalid_argument("loop_passes must be in [0, 8]");
  }
  if (spec.loop_passes == 0 && !spec.loop_id.empty()) {
    throw std::invalid_argument("loop_id requires loop_passes >= 1");
  }
  if (!spec.loop_id.empty()) ValidateIdentifier(spec.loop_id, "loop_id");
  if (!spec.ablate && !spec.ablate_id.empty()) {
    throw std::invalid_argument("ablate_id requires ablate == true");
  }
  if (!spec.ablate_id.empty()) ValidateIdentifier(spec.ablate_id, "ablate_id");

  AddonSet out;
  out.loop_passes_ = spec.loop_passes;
  out.loop_id_ = std::move(spec.loop_id);
  out.ablate_ = spec.ablate;
  out.ablate_id_ = std::move(spec.ablate_id);
  out.lora_ids_ = CanonicalizeIdList(std::move(spec.lora_ids), "lora_ids");
  out.steer_ids_ = CanonicalizeIdList(std::move(spec.steer_ids), "steer_ids");
  out.canonical_ = EncodeCanonical(out.loop_passes_, out.loop_id_, out.ablate_, out.ablate_id_,
                                   out.lora_ids_, out.steer_ids_);
  return out;
}

StateTenant DeriveAddonTenant(const StateTenant& base_tenant, const AddonSet& addons) {
  if (addons.IsStock()) return base_tenant;

  // Exact compatibility with engine/runtime/ablate_request.h AblatedTenant().
  if (addons.ablate() && addons.ablate_id().empty() && addons.loop_passes() == 0 &&
      addons.lora_ids().empty() && addons.steer_ids().empty()) {
    static constexpr char kAblateTag[] = "crucible-ablate-request-v1";
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kAblateTag), sizeof(kAblateTag) - 1);
    sha.Update(base_tenant.data(), base_tenant.size());
    return sha.Digest();
  }

  // Exact compatibility with feat-looped-adapter LoopedTenant().
  if (addons.loop_passes() > 0 && addons.loop_id().empty() && !addons.ablate() &&
      addons.lora_ids().empty() && addons.steer_ids().empty()) {
    const std::string tag = "crucible-loop-request-v1:" + std::to_string(addons.loop_passes());
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
    sha.Update(base_tenant.data(), base_tenant.size());
    return sha.Digest();
  }

  // Unified domain-separated derivation for combined or named addon sets.
  static constexpr char kAddonTag[] = "crucible-addon-tenant-v1";
  const uint8_t sep = 0u;
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kAddonTag), sizeof(kAddonTag) - 1);
  sha.Update(&sep, 1);
  sha.Update(base_tenant.data(), base_tenant.size());
  sha.Update(&sep, 1);
  const std::string& canon = addons.CanonicalString();
  sha.Update(reinterpret_cast<const uint8_t*>(canon.data()), canon.size());
  return sha.Digest();
}

int AddonLoopStateLayer(int physical_layer, int pass, int core_start, int core_end) {
  if (core_start < 0 || core_end <= core_start) {
    throw std::invalid_argument("invalid loop core layer range");
  }
  if (pass <= 0) return physical_layer;
  if (physical_layer < core_start || physical_layer >= core_end) {
    throw std::invalid_argument("extra loop pass physical_layer outside [core_start, core_end)");
  }
  const int core_len = core_end - core_start;
  return kAddonLoopStateBase + (pass - 1) * core_len + (physical_layer - core_start);
}

int LayerScheduleHook::TotalLogicalSteps() const noexcept {
  if (!active || loop_passes <= 1) return n_layers;
  return n_layers + (loop_passes - 1) * (core_end - core_start);
}

std::vector<LayerStep> LayerScheduleHook::BuildSteps() const {
  if (n_layers <= 0 || core_start < 0 || core_end <= core_start || core_end > n_layers) {
    throw std::invalid_argument("invalid LayerScheduleHook bounds");
  }
  if (active && loop_passes > 1 && n_layers > kAddonLoopStateBase) {
    throw std::invalid_argument("n_layers exceeds kAddonLoopStateBase for looped extra passes");
  }
  std::vector<LayerStep> steps;
  steps.reserve(static_cast<size_t>(TotalLogicalSteps()));
  int logical = 0;

  if (!active) {
    for (int l = 0; l < n_layers; ++l) {
      LayerStep s;
      s.logical_index = logical++;
      s.physical_layer = l;
      s.pass = 0;
      s.state_layer = l;
      steps.push_back(s);
    }
    return steps;
  }

  // 1. Prelude [0, core_start)
  for (int l = 0; l < core_start; ++l) {
    LayerStep s;
    s.logical_index = logical++;
    s.physical_layer = l;
    s.pass = 0;
    s.state_layer = l;
    steps.push_back(s);
  }

  // 2. Core pass 0 [core_start, core_end)
  for (int l = core_start; l < core_end; ++l) {
    LayerStep s;
    s.logical_index = logical++;
    s.physical_layer = l;
    s.pass = 0;
    s.state_layer = l;
    if (loop_passes >= 2 && l == core_start) s.save_anchor_before = true;
    if (loop_passes >= 2 && l == core_end - 1) s.save_mprev_after = true;
    steps.push_back(s);
  }

  // 3. Recurrent core passes p = 1..loop_passes-1
  for (int p = 1; p < loop_passes; ++p) {
    for (int l = core_start; l < core_end; ++l) {
      LayerStep s;
      s.logical_index = logical++;
      s.physical_layer = l;
      s.pass = p;
      s.state_layer = AddonLoopStateLayer(l, p, core_start, core_end);
      if (l == core_start) s.ws_entry_before = true;
      s.mixer_before = true;
      if (l == core_end - 1 && p + 1 < loop_passes) s.save_mprev_after = true;
      if (l == core_end - 1 && p == loop_passes - 1) s.post_core_after = true;
      steps.push_back(s);
    }
  }

  // 4. Coda [core_end, n_layers)
  for (int l = core_end; l < n_layers; ++l) {
    LayerStep s;
    s.logical_index = logical++;
    s.physical_layer = l;
    s.pass = 0;
    s.state_layer = l;
    s.coda_lora_active = true;
    steps.push_back(s);
  }
  return steps;
}

AddonPipeline AddonPipeline::Compile(const AddonSet& addons, int n_layers, int core_start, int core_end) {
  if (n_layers <= 0 || core_start < 0 || core_end <= core_start || core_end > n_layers) {
    throw std::invalid_argument("invalid layer geometry for AddonPipeline");
  }
  AddonPipeline pipe;
  pipe.addons_ = addons;

  pipe.layer_schedule_.active = addons.HasLoop();
  pipe.layer_schedule_.loop_passes = addons.loop_passes();
  pipe.layer_schedule_.core_start = core_start;
  pipe.layer_schedule_.core_end = core_end;
  pipe.layer_schedule_.n_layers = n_layers;
  pipe.layer_schedule_.adapter_id = addons.loop_id();

  if (addons.HasLora()) {
    pipe.lora_delta_.active = true;
    uint32_t mask = kLoraSiteNone;
    if (addons.HasLoop()) {
      mask |= kLoraSiteCoda;
      if (addons.IsLoopedRecurrent()) mask |= kLoraSiteCore;
      pipe.lora_delta_.adapter_ids.push_back(addons.loop_id().empty() ? "loop-default" : addons.loop_id());
    }
    if (!addons.lora_ids().empty()) {
      mask |= kLoraSiteAll;
      for (const std::string& id : addons.lora_ids()) pipe.lora_delta_.adapter_ids.push_back(id);
    }
    pipe.lora_delta_.site_mask = mask;
  }

  if (addons.HasResidualHook()) {
    pipe.residual_hook_.active = true;
    pipe.residual_hook_.ablate = addons.ablate();
    pipe.residual_hook_.ablate_id = addons.ablate_id();
    pipe.residual_hook_.steer_ids = addons.steer_ids();
  }

  return pipe;
}

std::vector<AddonBucket> PlanAddonBuckets(const std::vector<BatchSlotAddon>& slots,
                                          const BucketPlannerOptions& options) {
  if (options.max_rows_per_bucket < 0) {
    throw std::invalid_argument("max_rows_per_bucket must be >= 0");
  }
  for (const BatchSlotAddon& s : slots) {
    if (s.rows <= 0) throw std::invalid_argument("slot rows must be positive");
    if (options.max_rows_per_bucket > 0 && s.rows > options.max_rows_per_bucket) {
      throw std::invalid_argument("slot rows exceed max_rows_per_bucket");
    }
  }

  // Group deterministically by canonical compatibility key.
  std::map<std::string, std::vector<const BatchSlotAddon*>> grouped;
  for (const BatchSlotAddon& s : slots) {
    const std::string key = BucketGroupKey(s.addons, options.allow_masked_ablate_with_stock);
    grouped[key].push_back(&s);
  }

  std::vector<AddonBucket> buckets;
  for (const auto& [key, members] : grouped) {
    AddonBucket cur;
    bool has_any_ablate = false;
    bool has_any_non_stock = false;
    AddonSet representative;

    auto flush = [&]() {
      if (cur.slot_ids.empty()) return;
      cur.bucket_key = key;
      cur.stock_fast_path = !has_any_non_stock;
      // Representative pipeline: if masked ablate mixed with stock, compile with ablate enabled so
      // the caller sees ResidualHook active and uses stock_row_mask / ablate_row_mask per row.
      if (has_any_ablate && representative.IsStock()) {
        AddonSet::Spec spec;
        spec.ablate = true;
        representative = AddonSet::Make(std::move(spec));
      }
      cur.loop_passes = representative.loop_passes();
      cur.pipeline = AddonPipeline::Compile(representative);
      buckets.push_back(std::move(cur));
      cur = AddonBucket{};
      has_any_ablate = false;
      has_any_non_stock = false;
      representative = AddonSet{};
    };

    for (const BatchSlotAddon* slot : members) {
      if (options.allow_masked_ablate_with_stock && slot->rows > 64) {
        throw std::invalid_argument("masked ablate bucket slot rows exceed 64-bit row mask");
      }
      const int row_limit = options.max_rows_per_bucket > 0
                                ? options.max_rows_per_bucket
                                : (options.allow_masked_ablate_with_stock ? 64 : std::numeric_limits<int>::max());
      const bool would_overflow_rows = !cur.slot_ids.empty() && (cur.total_rows + slot->rows > row_limit);
      const bool would_overflow_mask = !cur.slot_ids.empty() && options.allow_masked_ablate_with_stock &&
                                       (cur.total_rows + slot->rows > 64);
      if (would_overflow_rows || would_overflow_mask) flush();

      if (cur.slot_ids.empty()) representative = slot->addons;
      if (!slot->addons.IsStock()) {
        has_any_non_stock = true;
        if (representative.IsStock()) representative = slot->addons;
      }
      if (slot->addons.ablate()) has_any_ablate = true;

      for (int r = 0; r < slot->rows; ++r) {
        const int bit = cur.total_rows + r;
        if (bit < 64) {
          if (slot->addons.ablate()) {
            cur.ablate_row_mask |= (uint64_t{1} << bit);
          } else {
            cur.stock_row_mask |= (uint64_t{1} << bit);
          }
        }
      }
      cur.total_rows += slot->rows;
      cur.slot_ids.push_back(slot->slot_id);
      cur.derived_tenants.push_back(DeriveAddonTenant(slot->base_tenant, slot->addons));
    }
    flush();
  }
  return buckets;
}

}  // namespace crucible
