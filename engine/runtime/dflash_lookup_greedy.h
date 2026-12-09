// Greedy DFlash2 + prompt n-gram lookup decode loop extracted from engine/cli/gen_cli.h so CPU
// property tests (tests/dflash_lookup_prop_test.cpp) compile and exercise the exact same loop.
#pragma once
#include <algorithm>
#include <span>
#include <vector>

#include "draft_accept.h"
#include "draft_policy.h"
#include "draft_stop.h"

namespace crucible {

template <class EngineT, class OptsT, class ResT, class StepsT, class PublishFn>
inline void RunGreedyDFlashLookupLoop(EngineT& eng, const OptsT& o, ResT& res, StepsT& st,
                                      LookupIndex& history, int ctx, int spec, int lookup,
                                      int max_dflash_proposals, int dflash_block,
                                      long& forwards, long& accepted, PublishFn&& publish) {
  std::vector<int>& gen = res.gen;
  const int n = o.n;
  int replay = 0;
  while (static_cast<int>(gen.size()) < n && !res.stopped) {
    const size_t base = eng.Length();
    const int room = DraftRoom(size_t(n) - gen.size());
    const int ctx_room = ctx - static_cast<int>(base) - 1;
    const int max_df = std::min({max_dflash_proposals, spec, room, ctx_room});
    const int max_lu = lookup ? std::min({lookup, room, ctx_room}) : 0;
    if (max_df <= 0 && max_lu <= 0) {
      gen.push_back(eng.Forward(&gen.back(), 1, replay, 1)[0]);
      if (lookup) history.Append(std::span<const int>(&gen.back(), 1));
      eng.ObserveDraft(&gen.back(), 1);
      replay = 0;
      ++forwards;
      publish(o, res, gen.size() - 1);
      continue;
    }
    std::vector<int> drafts;
    bool use_lookup = false;
    if (max_lu > 1) {
      std::vector<int> copied = history.Draft(max_lu);
      if (copied.size() > 1) {
        drafts = std::move(copied);
        use_lookup = true;
        st.Margin(0, -1.f);
        ++res.lookup_steps;
      }
    }
    if (!use_lookup && max_df > 0) {
      st.Begin();
      const bool full_head = (o.draft_head == "full");
      const auto props = eng.DFlashDraft(gen.back(), static_cast<int>(base), full_head);
      st.End(StepsT::kMtpFirst, dflash_block);
      // Cut at the first negative id (NaN drafter row) and trim low-confidence tail proposals when
      // draft_q / draft_margin is active: zero drafts run a plain one-row verify step.
      if constexpr (requires { props.tokens; props.margins; }) {
        float dq = 0.f, dm = 0.f;
        if constexpr (requires { o.draft_q; }) dq = static_cast<float>(o.draft_q);
        if constexpr (requires { o.draft_margin; }) dm = static_cast<float>(o.draft_margin);
        int usable = 0;
        while (usable < static_cast<int>(props.tokens.size()) && props.tokens[size_t(usable)] >= 0) ++usable;
        int keep = usable;
        if (usable > 0 && (dq > 0.f || dm > 0.f)) {
          keep = 0;
          float q = 1.f;
          for (int e = 0; e < usable; ++e) {
            const float m = props.margins[size_t(e)];
            if (dq > 0.f) {
              q *= (m >= 0.f) ? ::DraftAcceptProb(m) : 0.f;
              if (e > 0 && q < dq) break;
            } else if (dm > 0.f) {
              if (e > 0 && !(m >= dm)) break;
            }
            ++keep;
          }
        }
        const int kept = std::min(max_df, keep);
        for (int e = 0; e < kept; ++e) st.Margin(e, props.margins[size_t(e)]);
        drafts.assign(props.tokens.begin(), props.tokens.begin() + kept);
      } else {
        int usable = 0;
        while (usable < static_cast<int>(props.size()) && props[usable] >= 0) ++usable;
        drafts.assign(props.begin(), props.begin() + std::min(max_df, usable));
      }
    }
    TrimDrafts(drafts, o.stop_ids, room);
    const int depth = static_cast<int>(drafts.size());
    res.proposed += depth;
    std::vector<int> rows{gen.back()};
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    st.Begin();
    const std::vector<int> ys = eng.Forward(rows.data(), depth + 1, replay, 1);
    st.End(StepsT::kVerify, depth + 1);
    int a = 0;
    while (a < depth && drafts[a] == ys[a]) ++a;
    eng.Truncate(base + a + 1);
    if (depth > 0) eng.DFlashCommit(static_cast<int>(base), a + 1, 0);
    const size_t first = gen.size();
    gen.insert(gen.end(), ys.begin(), ys.begin() + a + 1);
    if (lookup) history.Append(std::span<const int>(ys.data(), a + 1));
    eng.ObserveDraft(ys.data(), a + 1);
    replay = a;
    accepted += a;
    if (use_lookup) res.lookup_accepted += a;
    ++forwards;
    st.Accepted(depth, a);
    st.StepDone();
    publish(o, res, first);
  }
  if (!res.stopped) gen.resize(n);
}

}  // namespace crucible
