// SPDX-License-Identifier: Apache-2.0
// crucible-kld-nemochonk: replays the frozen NemoChonk corpus through the production network: the plugin prompt
// loop (engine/ffi/nemochonk_backend.h) and one-row Target + Commit passes.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/nemochonk/forward.h"
#include "kld_replay.h"

namespace {
namespace kld = crucible::kld;
using namespace crucible::nemochonk;

class NemoReplay {
 public:
  explicit NemoReplay(const kld::Options& o) : checkpoint_(o.checkpoint) {
    kld::Require(crucible::SetRuntimeMemoryDefaults(), "cannot set the HIP host allocation policy");
    kld::Require(crucible::NumericsExact() == o.Exact(), "engine numerics differ from the role");
    // The network reads the overlay path from this switch only (weights.h). kld_gt.py removes inherited values.
    kld::Require(o.trunk.empty() || ::setenv("CRUCIBLE_NEMO_TRUNK", o.trunk.c_str(), 1) == 0, "cannot set the trunk");
    net_ = std::make_unique<Network>(checkpoint_, int(o.context), true);
    kld::Require(net_->HasVision(), "the vision tower is not loaded");
  }

  void Begin(const kld::Case& c) {
    net_->Reset();  // zeroes the GDP bank (state and convolution); position 0 overwrites each KV row before a read
    net_->SetRace(Race{});  // no noise and no screened head
    position_ = 0;
    spans_.clear();
    for (size_t i = 0; i < c.axes.size(); ++i)
      for (const uint32_t axis : c.axes[i]) kld::Require(axis == i, "NemoChonk uses one text position per token");
    for (const kld::Image& image : c.images) {
      const int grid = kld::kSide / kVisionUnit;
      kld::Require(kld::kSide % kVisionUnit == 0 && image.end - image.start == grid * (grid + 1),
                   "image span differs from the engine grid");
      for (int at = image.start; at < image.end; ++at) {
        const int cell = at - image.start + 1;
        const int want = cell == grid * (grid + 1) ? kImageEndTokenId : cell % (grid + 1) ? kImageTokenId : kImageBreakTokenId;
        kld::Require(c.ids[size_t(at)] == want, "image tokens differ from the engine layout");
      }
      spans_.push_back({image.start, image.end, grid, grid,
                        net_->EncodeVisionImage(image.rgb.data(), kld::kSide, kld::kSide)});
    }
  }

  void Prompt(std::span<const int> ids, std::span<float> row) {
    std::vector<int> rows;
    std::vector<float> embeds;
    while (position_ < ids.size()) {
      const auto chunk = ids.subspan(position_, std::min(ids.size() - position_, size_t(net_->PassRows())));
      const bool last = position_ + chunk.size() == ids.size();
      CollectChunkOverrides(spans_, int(position_), int(chunk.size()), rows, embeds);
      net_->PrefillWithOverrides(chunk, int(position_), last ? 1 : 0, false, rows, embeds);
      position_ += chunk.size();
    }
    Read(row);
  }

  // Target computes the row; Commit folds the same frozen ID into the GDP state and the KV rows.
  void Commit(int id, std::span<float> row) {
    const std::span<const int> token(&id, 1);
    net_->Target(token, int(position_), 1);
    Read(row);
    net_->Commit(token, int(position_), false);
    ++position_;
  }

  size_t Length() const { return position_; }
  std::string Trunk() const {
    const std::string& digest = net_->TrunkDigest();
    return digest.empty() ? "null" : '"' + digest + '"';
  }
  std::string Tower() const {
    return kld::TowerDigest(checkpoint_, [](const std::string& name) {
      return name.starts_with("vision_encoder.") || name.starts_with("patch_merger.") ||
             name.starts_with("pre_mm_projector_norm.") || name.starts_with("vision_language_adapter.");
    });
  }
  std::string KvProfile() const { return "dsa-row" + std::to_string(dsa_row_bytes(false)); }

 private:
  void Read(std::span<float> row) const {
    const auto logits = net_->Logits(0);
    kld::Require(logits.size() == row.size(), "logit row has the wrong width");
    std::copy(logits.begin(), logits.end(), row.begin());
  }
  const std::string checkpoint_;
  std::unique_ptr<Network> net_;
  std::vector<EncodedImageSpan> spans_;
  size_t position_ = 0;
};
}  // namespace

int main(int argc, char** argv) {
  static constexpr uint32_t kSpecialTokens = 1000;  // Tekken v15: text rank r has the ID r + 1000
  static const kld::Family family{"nemochonk", uint32_t(kVocab), "tekken.json",
                                  [](const std::filesystem::path& path, uint32_t vocab) {
                                    return kld::TekkenBytes(path, vocab, kSpecialTokens);
                                  }};
  static_assert(kVocab == 262144);
  return kld::DriverMain(argc, argv, family, [](const kld::Options& o) { return std::make_unique<NemoReplay>(o); });
}
