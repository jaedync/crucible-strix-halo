// Keep the wire contract identical for batch-v1 and the family plugins. Apply overrides after the base fields.
#pragma once
#include "../exl3/safetensors.h"
#include "../runtime/sampling.h"
#include "../runtime/sha256.h"
#include "../runtime/tenant.h"
#include <set>

namespace crucible {
inline int RequestInt(st::Scanner& scanner) {
  const int64_t value = scanner.Int();
  if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
    throw std::runtime_error("request integer exceeds the supported range");
  return int(value);
}
struct SamplingPatch {
  std::optional<double> temperature, top_p, min_p, presence_penalty, frequency_penalty, repetition_penalty;
  std::optional<int> top_k;
  sampling::Options Apply(const sampling::Options& base) const {
    sampling::Options out = base;
    if (temperature) out.temperature = *temperature;
    if (top_k) out.top_k = *top_k;
    if (top_p) out.top_p = *top_p;
    if (min_p) out.min_p = *min_p;
    if (presence_penalty) out.presence_penalty = *presence_penalty;
    if (frequency_penalty) out.frequency_penalty = *frequency_penalty;
    if (repetition_penalty) out.repetition_penalty = *repetition_penalty;
    return out;
  }
};
inline SamplingPatch ParseSamplingPatch(st::Scanner& scanner, bool tool) {
  SamplingPatch patch;
  std::set<std::string> fields;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second)
      throw std::runtime_error(tool ? "duplicate tool_sampling field" : "duplicate output_sampling field");
    scanner.Expect(':');
    if (key == "temperature") patch.temperature = scanner.Real();
    else if (key == "top_k") patch.top_k = RequestInt(scanner);
    else if (key == "top_p") patch.top_p = scanner.Real();
    else if (key == "min_p") patch.min_p = scanner.Real();
    else if (key == "presence_penalty") patch.presence_penalty = scanner.Real();
    else if (key == "frequency_penalty") patch.frequency_penalty = scanner.Real();
    else if (key == "repetition_penalty") patch.repetition_penalty = scanner.Real();
    else throw std::runtime_error(tool
        ? "unknown tool_sampling field; check the serve protocol documentation"
        : "unknown output_sampling field; check the serve protocol documentation");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  return patch;
}

struct DryPatch {
  double multiplier = 0.8;
  double base = 1.75;
  int allowed_length = 32;
  int range = 1024;
  double penalty_cap = 12.0;
  // Three copies of a text are a draft and its checks; a fourth is a loop. A server that does not send the field gets
  // the same rule, so a server and an engine of different releases still work together.
  int min_matches = 3;
  // A grid of zeros repeats for a reason, and a wrong cell count breaks the answer.
  int min_distinct = 8;
  sampling::Options Apply(const sampling::Options& base_opts) const {
    sampling::Options out = base_opts;
    out.dry_multiplier = multiplier;
    out.dry_base = base;
    out.dry_allowed_length = allowed_length;
    out.dry_range = range;
    out.dry_penalty_cap = penalty_cap;
    out.dry_min_matches = min_matches;
    out.dry_min_distinct = min_distinct;
    return out;
  }
};
inline DryPatch ParseDryPatch(st::Scanner& scanner) {
  DryPatch patch;
  std::set<std::string> fields;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate thinking_dry field");
    scanner.Expect(':');
    if (key == "multiplier") patch.multiplier = scanner.Real();
    else if (key == "base") patch.base = scanner.Real();
    else if (key == "allowed_length") patch.allowed_length = RequestInt(scanner);
    else if (key == "range") patch.range = RequestInt(scanner);
    else if (key == "penalty_cap") patch.penalty_cap = scanner.Real();
    else if (key == "min_matches") patch.min_matches = RequestInt(scanner);
    else if (key == "min_distinct") patch.min_distinct = RequestInt(scanner);
    else throw std::runtime_error("unknown thinking_dry field; check the serve protocol documentation");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  return patch;
}

class PhaseParser {
 public:
  bool Read(const std::string& key, st::Scanner& s, bool allow_moe_start = false) {
    if (key == "output_sampling") output_ = ParseSamplingPatch(s, false);
    else if (key == "tool_sampling") tool_ = ParseSamplingPatch(s, true);
    else if (key == "thinking_dry") thinking_dry_ = ParseDryPatch(s);
    else if (key == "think_end_id") options_.think_end_id = Nonnegative(key, s);
    else if (key == "tool_start_id") options_.tool_start_id = Nonnegative(key, s);
    else if (key == "tool_end_id") options_.tool_end_id = Nonnegative(key, s);
    else if (key == "tool_start_ids") options_.tool_start_ids = ToolSeq(s);
    else if (key == "tool_end_ids") options_.tool_end_ids = ToolSeq(s);
    else if (key == "in_thinking") options_.in_thinking = Flag(key, s);
    else if (key == "in_tool_call") options_.in_tool_call = Flag(key, s);
    else if (key == "tool_match_len") options_.tool_match_len = RequestInt(s);
    else if (key == "tool_start_closes_thinking") options_.tool_start_closes_thinking = Flag(key, s);
    else if (key == "think_end_closes_tool") options_.think_end_closes_tool = Flag(key, s);
    else if (key == "think_moe_top_k") {
      options_.think_moe_top_k = RequestInt(s);
      if (options_.think_moe_top_k < 1) throw std::runtime_error("think_moe_top_k must be positive");
    } else if (allow_moe_start && key == "think_moe_start") {
      options_.think_moe_start = s.Int();
      if (options_.think_moe_start < 0) throw std::runtime_error("think_moe_start must be nonnegative");
    } else if (key == "think_moe_end") options_.think_moe_end = Nonnegative(key, s);
    else if (key == "think_moe_alpha_norm") {
      has_alpha_ = true;
      if (s.Peek('t') || s.Peek('f')) {
        options_.think_moe_alpha_norm = s.Peek('t');
        s.Skip();
      } else options_.think_moe_alpha_norm = Flag(key, s);
    } else return false;
    return true;
  }
  void Apply(sampling::Phases& p, const sampling::Options& base, int vocab, int max_route_k,
             bool allow_multi_tool = false, bool router_bias = false) const {
    p = options_;
    if (thinking_dry_) {
      const sampling::Options applied = thinking_dry_->Apply(base);
      if (auto error = applied.Error(vocab); !error.empty()) throw std::runtime_error(error);
      if (applied.DryActive()) p.thinking_sampling = applied;
    }
    if (output_) p.output_sampling = output_->Apply(base);
    if (tool_) p.tool_sampling = tool_->Apply(p.output_sampling ? *p.output_sampling : base);
    if (has_alpha_ && !p.think_moe_top_k) throw std::runtime_error("think_moe_alpha_norm requires think_moe_top_k");
    if (auto error = p.Error(vocab, max_route_k, allow_multi_tool, router_bias); !error.empty())
      throw std::runtime_error(error);
  }
 private:
  static std::vector<int> ToolSeq(st::Scanner& s) {
    const auto arr = s.IntArray();
    if (arr.empty() || arr.size() > sampling::kMaxToolDelimiterTokens)
      throw std::runtime_error("tool token delimiter sequences must have 1 to 16 token IDs");
    std::vector<int> out;
    out.reserve(arr.size());
    for (int64_t value : arr) {
      if (value < 0 || value > std::numeric_limits<int>::max())
        throw std::runtime_error("tool token IDs must be in [0, vocabulary)");
      out.push_back(static_cast<int>(value));
    }
    return out;
  }
  static int Nonnegative(const std::string& key, st::Scanner& s) {
    int value = RequestInt(s);
    if (value < 0) {
      if (key == "think_moe_end") throw std::runtime_error("think_moe_end must be nonnegative");
      if (key == "think_end_id") throw std::runtime_error("think_end_id must be in [0, vocabulary)");
      throw std::runtime_error("tool token IDs must be in [0, vocabulary)");
    }
    return value;
  }
  static bool Flag(const std::string& key, st::Scanner& s) {
    int value = RequestInt(s);
    if (value != 0 && value != 1) {
      if (key == "think_moe_alpha_norm") throw std::runtime_error("think_moe_alpha_norm must be 0 or 1");
      if (key == "in_thinking") throw std::runtime_error("in_thinking must be 0 or 1");
      if (key == "tool_start_closes_thinking") throw std::runtime_error("tool_start_closes_thinking must be 0 or 1");
      if (key == "think_end_closes_tool") throw std::runtime_error("think_end_closes_tool must be 0 or 1");
      throw std::runtime_error("in_tool_call must be 0 or 1");
    }
    return value == 1;
  }
  sampling::Phases options_;
  std::optional<SamplingPatch> output_, tool_;
  std::optional<DryPatch> thinking_dry_;
  bool has_alpha_ = false;
};

// The same token prefix can contain different hidden states after a forced reasoning close.
inline StateTenant PhaseTenant(const StateTenant& tenant, const sampling::Phases& p) {
  if (!p.think_moe_top_k) return tenant;
  const std::string tag = "crucible-think-moe-v1:" + std::to_string(p.think_moe_top_k) + ":" +
      std::to_string(p.think_moe_alpha_norm) + ":" + std::to_string(p.in_thinking) + ":" +
      std::to_string(p.think_moe_end) + ":" + std::to_string(p.think_end_id);
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  sha.Update(tenant.data(), tenant.size());
  return sha.Digest();
}
}  // namespace crucible
