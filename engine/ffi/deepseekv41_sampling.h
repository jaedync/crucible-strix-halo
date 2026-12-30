// Host and GPU verification share the committed DeepSeek phase cursor and penalty history.
#pragma once

#include "../layers/numerics.h"
#include "../runtime/head_support.h"
#include "../serve/logprobs.h"
#include "../serve/plugin_batch_protocol.h"
#include "backend.h"

namespace crucible::ffi::deepseekv41 {

struct Dsv41Sampler {
  sampling::Options base;
  sampling::PhaseState state;
  sampling::PenaltyHistory history;

  Dsv41Sampler() = default;
  Dsv41Sampler(const OpenRequest& req, const sampling::Options& options, int vocab)
      : base(options), state(req.phases.InitialState()),
        history(sampling::RequestPenalties(req.ids, base, req.phases, vocab)) {}

  sampling::Phase Phase() const noexcept { return state.phase; }

  std::optional<int> DrawSupport(const OpenRequest& req, const sampling::HeadSupport& support, int vocab,
                                 uint64_t emitted, crucible::Constraint* grammar) const {
    const auto& opt = req.phases.Active(base, state.phase);
    return sampling::TryHeadDraw(support, vocab, opt, history, req.ids.size() + emitted, grammar);
  }

  int Draw(const OpenRequest& req, std::span<float> logits, uint64_t emitted,
           crucible::Constraint* grammar = nullptr, std::vector<crucible::TokenLogprob>* out_logprobs = nullptr) const {
    // Score raw model logits BEFORE applying penalties, matching batch_session.h.
    if (out_logprobs && req.top_logprobs > 0 && emitted == 0) {
      *out_logprobs = crucible::TopLogprobs(logits, req.top_logprobs);
    }
    const auto& opt = req.phases.Active(base, state.phase);
    if (!req.top_logprobs && sampling::CanScreenSupport(opt) && (!opt.top_k || opt.Penalized() || grammar) &&
        crucible::HeadScreenFromEnv()) {
      const auto packet = sampling::ScreenHostHead(logits, opt.temperature);
      if (auto token = DrawSupport(req, packet, int(logits.size()), emitted, grammar)) return *token;
    }
    return DrawFull(req, logits, emitted, grammar);
  }

  // A rejected device packet already tested this row. A second screen would also rebuild the grammar mask.
  int DrawFull(const OpenRequest& req, std::span<float> logits, uint64_t emitted, crucible::Constraint* grammar) const {
    const auto& opt = req.phases.Active(base, state.phase);
    if (!grammar) {
      if (opt.Penalized()) history.Apply(logits, opt);
      return sampling::FromLogits(logits, opt).KeyedSample(opt.seed, req.ids.size() + emitted);
    }
    if (opt.Penalized()) {
      return crucible::ChoosePenalized(*grammar, logits, opt, history, req.ids.size() + emitted);
    }
    if (opt.temperature > 0) {
      return crucible::ChooseKeyed(*grammar, logits, opt, opt.seed, req.ids.size() + emitted);
    }
    const int greedy = GreedyHostToken(logits);
    return crucible::ChooseGreedy(*grammar, greedy, [&]() {
      return std::vector<float>(logits.begin(), logits.end());
    });
  }

  void Commit(const sampling::Phases& phases, int token) {
    if (history.Active()) history.Add(token);
    state = phases.Step(state, token);
  }
};

}  // namespace crucible::ffi::deepseekv41
