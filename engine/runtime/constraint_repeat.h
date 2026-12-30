// Derived data for xgrammar's repeat counter. A regex such as [a-z]{200} has a separate
// one-byte body rule. Its caller ends at the repeat, so the upstream direct-follow analysis
// cannot see the closing delimiter in the next caller. Keep the grammar and its wire form intact.
#pragma once
#include <compiled_grammar_impl.h>
#include <algorithm>
#include <bitset>
#include <map>
#include <unordered_set>
#include <vector>

namespace crucible::constraint_detail {
namespace repeat_mask {
using Bytes = std::bitset<256>;
using Mask = xgrammar::AdaptiveTokenMask;
using Grammar = xgrammar::Grammar::Impl;

// All edges must consume one byte. For a repeat body they must also finish the rule.
inline Bytes ByteEdges(const xgrammar::CompactFSMWithStartEnd& fsm, int state, bool body) {
  Bytes bytes;
  if (fsm.IsEndState(state)) return {};
  for (const auto& edge : fsm.GetFsm().GetEdges(state)) {
    if (!edge.IsCharRange() || edge.max > 127) return {};
    if (body && (!fsm.IsEndState(edge.target) || fsm.GetFsm().GetEdges(edge.target).size())) return {};
    for (int b = edge.min; b <= edge.max; ++b) bytes.set(b);
  }
  return bytes;
}

struct Use {
  int references = 0;
  int parent = -1;
  int next = -1;
};

// Require a unique path: caller -> regex consisting of one counted edge -> byte class.
// This excludes ordinary uses of the body, including the star after an unbounded repeat.
inline std::vector<Use> References(const Grammar& grammar) {
  std::vector<Use> uses(grammar.NumRules());
  ++uses[grammar.GetRootRuleId()].references;
  for (int id = 0; id < grammar.NumRules(); ++id) {
    const auto& rule = grammar.GetRule(id);
    if (rule.max_tokens >= 0 || rule.max_chars >= 0 || rule.is_lazy || grammar.GetSuffixStopInfo(id) ||
        !grammar.per_rule_fsms[id]) return {};
    const auto& fsm = grammar.per_rule_fsms[id]->GetFsm();
    std::unordered_set<int> states;
    fsm.GetReachableStates(&states);
    for (int state : states) {
      for (const auto& edge : fsm.GetFsm().GetEdges(state)) {
        if (!edge.IsRuleRef() && !edge.IsRepeatRef()) continue;
        const int child = edge.IsRuleRef() ? edge.GetRefRuleId()
                                          : grammar.complete_fsm.GetRepeatEdgeInfo(edge.GetAuxIndex()).RuleId();
        auto& use = uses[child];
        ++use.references;
        use.parent = id;
        use.next = edge.IsRuleRef() ? edge.target : -1;
      }
    }
  }
  return uses;
}

inline Bytes Follow(const Grammar& grammar, const std::vector<Use>& uses, int body) {
  const auto& repeat = uses[body];
  if (repeat.references != 1 || repeat.parent < 0 || repeat.next >= 0) return {};
  const auto& caller = uses[repeat.parent];
  if (caller.references != 1 || caller.next < 0) return {};
  const auto& fsm = grammar.per_rule_fsms[repeat.parent]->GetFsm();
  const auto edges = fsm.GetFsm().GetEdges(fsm.GetStart());
  if (edges.size() != 1 || !edges[0].IsRepeatRef() || !fsm.IsEndState(edges[0].target) ||
      fsm.GetFsm().GetEdges(edges[0].target).size()) return {};
  return ByteEdges(grammar.per_rule_fsms[caller.parent]->GetFsm(), caller.next, false);
}

// A class-only token consumes exactly its byte length in every active repeat parent.
// A different byte can only be a delimiter. Leave delimiter crossings to the full parser.
inline void Compress(Mask& mask, const xgrammar::TokenizerInfo& info, Bytes body, Bytes follow, size_t& budget) {
  const auto& vocab = info.GetSortedDecodedVocab();
  const auto& ranges = info.GetTrieSubtreeNodesRange();
  const size_t cost = sizeof(uint32_t) * size_t(xgrammar::DynamicBitset::GetBufferSize(info.GetVocabSize()));
  std::map<int, std::vector<int>> lengths;
  std::vector<int32_t> replay;
  for (int index : mask.uncertain_indices) {
    const auto& [id, token] = vocab[index];
    // The upstream skip range uses substring containment. Preserve a replay that could skip
    // a non-descendant, even when the token itself can be decided here.
    if (!vocab[ranges[index] - 1].second.starts_with(token)) {
      replay.push_back(index);
      continue;
    }
    const auto end = std::find_if_not(token.begin(), token.end(), [&](unsigned char b) { return body[b]; });
    if (end != token.end()) {
      if (follow[static_cast<unsigned char>(*end)]) replay.push_back(index);
      continue;
    }
    lengths[int(token.size())].push_back(id);
    if (lengths.size() * cost > budget) return;
  }
  if (lengths.empty()) return;
  budget -= lengths.size() * cost;
  mask.repeat_interior_bitsets.reserve(lengths.size());
  for (const auto& [length, ids] : lengths) {
    auto& bits = mask.repeat_interior_bitsets;
    if (bits.empty()) bits.emplace_back(info.GetVocabSize());
    else bits.push_back(bits.back());
    for (int id : ids) bits.back().Set(id);
    mask.repeat_interior_char_counts.push_back(length);
  }
  mask.uncertain_indices = std::move(replay);
}

inline void Populate(xgrammar::CompiledGrammar::Impl& compiled) {
  const auto& grammar = *compiled.grammar.ImplPtr();
  if (grammar.has_token_edges) return;
  std::vector<Use> uses;
  size_t budget = 8u << 20;  // Bound the extra cache per grammar, independent of the repetition bounds.
  for (auto& [state, mask] : compiled.adaptive_token_mask_cache) {
    if (mask.uncertain_indices.empty() || mask.store_type == Mask::StoreType::kRejected ||
        !mask.repeat_interior_bitsets.empty() || !mask.repeat_exit_tokens.empty()) continue;
    const auto& rule = grammar.GetRule(state.rule_id);
    if (grammar.GetGrammarExpr(rule.body_expr_id).type != Grammar::GrammarExprType::kRegex ||
        !grammar.per_rule_fsms[state.rule_id]) continue;
    const auto& fsm = grammar.per_rule_fsms[state.rule_id]->GetFsm();
    if (state.element_id != fsm.GetStart()) continue;
    const Bytes body = ByteEdges(fsm, state.element_id, true);
    if (body.none()) continue;
    if (uses.empty()) uses = References(grammar);
    if (uses.empty()) return;
    const Bytes follow = Follow(grammar, uses, state.rule_id);
    if (follow.any() && (body & follow).none()) Compress(mask, compiled.tokenizer_info, body, follow, budget);
  }
}
}  // namespace repeat_mask
}  // namespace crucible::constraint_detail
