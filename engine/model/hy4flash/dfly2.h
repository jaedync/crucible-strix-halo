#pragma once

#include "../../runtime/dflash_accept.h"
#include "forward_ref.h"

namespace crucible::hy4flash {

struct DraftLayer {
  Vec before, after, mlp_norm;
  Mla attention;
  Mlp mlp;

  void Apply(Rows& slots, const LayerCache& target) const {
    LayerCache local;
    local.selected = target.selected;
    // The accepted KV prefix stays read-only. Causal draft rows exist only for this layer and block.
    for (auto& x : slots) {
      auto residual = attention.Apply(Norm(x, before), local, nullptr, &target);
      Accumulate(x, Norm(residual, after));
      Accumulate(x, mlp(Norm(x, mlp_norm)));
    }
  }
};

struct Fusion {
  Vec embed_norm, hidden_norm;
  Matrix eh;
  std::array<Vec, 3> gates;

  Rows Fuse012(const Vec& seed, const Vec& mask, View hidden) const {
    const auto projected = eh(Concat(Norm(seed, embed_norm), Norm(hidden, hidden_norm)));
    Rows slots(kSlots, mask);
    slots[0] = seed;
    for (size_t i = 0; i < gates.size(); ++i) {
      Require(gates[i].size() == projected.size() && slots[i].size() == projected.size(), "DFly fusion");
      for (size_t j = 0; j < projected.size(); ++j) slots[i][j] += gates[i][j] * projected[j];
    }
    return slots;
  }
};

struct Proposal {
  int token;
  Vec logits, low;
  float confidence;  // logit, not an acceptance decision
};

struct LogitCorrection {
  Vec hidden_norm, embed_norm;
  Mlp swiglu;
  Matrix output;
  std::array<float, kSlots> scale;
  Vec confidence;
  float bias;

  Proposal Apply(Vec logits, View h, View previous, size_t slot) const {
    const auto input = Concat(Norm(h, hidden_norm), Norm(previous, embed_norm));
    auto low = swiglu(input);
    Require(low.size() == kRank, "DFly rank");
    for (float& v : low) v *= scale.at(slot);
    Accumulate(logits, output(low));
    const float score = Dot(Concat(h, low), confidence) + bias;
    const int token = TopIds(logits, 1).front();
    return {token, std::move(logits), std::move(low), score};
  }
};

struct DFly2 {
  Fusion fusion;
  std::array<DraftLayer, 5> layers;
  Vec final_norm;
  LogitCorrection correction;
  int mask = kMask;
};

inline std::vector<Proposal> DraftBlock(const Target& model, const DFly2& draft, const ReferenceState& state, int seed) {
  auto slots = draft.fusion.Fuse012(model.embedding.at(seed), model.embedding.at(draft.mask), state.hidden);
  for (size_t i = 0; i < draft.layers.size(); ++i)
    draft.layers[i].Apply(slots, state.layers[kDraftSources[i]]);
  // Slot zero predicts the first draft. Only the correction depends on the preceding proposal.
  std::vector<Proposal> proposals;
  int previous = seed;
  for (size_t i = 0; i < slots.size(); ++i) {
    const auto h = Norm(slots[i], draft.final_norm);
    proposals.push_back(draft.correction.Apply(model.lm_head(h), h, model.embedding.at(previous), i));
    previous = proposals.back().token;
  }
  return proposals;
}

// Greedy target verification. The returned last token is the *next* anchor, not committed KV.
inline std::vector<int> VerifyBlock(const Target& model, ReferenceState& state, int seed, std::span<const int> ids) {
  Require(ids.size() <= kSlots, "DFly slots");
  std::vector<int> emitted;
  dflash::Walk(dflash::Linear{ids}, [&](int row, int) {
    Advance(model, row == 0 ? seed : ids[row - 1], state);
    return TopIds(state.logits, 1).front();
  }, [&](int token, bool) {
    emitted.push_back(token);
    return false;
  });
  return emitted;
}

}  // namespace crucible::hy4flash
