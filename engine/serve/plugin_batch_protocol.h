// The batch-v1 wire codec of the family plugins: request fields, the command envelope, host sampling and the reply
// lines. Host code only. engine/ffi/plugin_batch_serve.h runs the loop on top of it.
#pragma once
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../exl3/safetensors.h"
#include "../runtime/ablate_request.h"
#include "../runtime/constraint.h"
#include "../runtime/constraint_helper.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/tenant.h"
#include "phase_protocol.h"
#include "serve_limits.h"
#include "serve_line.h"

namespace crucible {

inline double SteadyNowSeconds() noexcept {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Only echo bounded field and operation names. Never put request values in an error.
inline bool ProtocolName(std::string_view text) {
  return !text.empty() && text.size() <= 48 &&
         text.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") == text.npos;
}

// ---- Request fields -----------------------------------------------------------------------------------------

enum class FieldFault { kRange, kEntryRange, kDuplicate, kCacheControl, kCacheTail, kNegative, kTenant };

// How one family reads the request object of an open.
struct RequestDialect {
  std::string_view label;  // "inkling2 serve: "
  int max_spec = -1;       // -1: the session checks the draft depth.
  bool phases = true;      // The family takes the phase sampling and expert route fields.
  bool ablate = false;
  bool labeled_faults = false;  // DeepSeek-V4.1 has its own texts, and each one starts with the label.
  std::span<const std::string_view> unsupported{};  // Known fields that the family refuses by name.
};

inline std::string FieldFaultText(const RequestDialect& d, FieldFault fault, const std::string& field) {
  const std::string label(d.label);
  const bool own = d.labeled_faults;
  switch (fault) {
    case FieldFault::kRange:
      return label + field + (own ? " out of int32 range" : " exceeds 32-bit integer range");
    case FieldFault::kEntryRange:
      return label + field + (own ? " out of int32 range" : " entry exceeds 32-bit integer range");
    case FieldFault::kDuplicate:
      return own ? label + "duplicate request field \"" + field + "\"" : "duplicate request field: " + field;
    case FieldFault::kCacheControl:
      return own ? label + "invalid cache_control" : "cache_control must be auto, bypass, or refresh";
    case FieldFault::kCacheTail:
      return own ? label + "invalid cache_tail" : "cache_tail must be auto or guard";
    case FieldFault::kNegative:
      return own ? label + "negative " + field : field + " must be nonnegative";
    case FieldFault::kTenant:
      break;
  }
  return (own ? label : std::string{}) + "tenant must be 64 hex characters";
}

[[noreturn]] inline void RefuseField(const RequestDialect& d, FieldFault fault, const std::string& field) {
  throw std::runtime_error(FieldFaultText(d, fault, field));
}

inline bool FitsInt(int64_t value) {
  return value >= std::numeric_limits<int>::min() && value <= std::numeric_limits<int>::max();
}

inline int ReadFieldInt(st::Scanner& s, const RequestDialect& d, const std::string& field) {
  const int64_t value = s.Int();
  if (!FitsInt(value)) RefuseField(d, FieldFault::kRange, field);
  return int(value);
}

inline std::vector<int> ReadFieldIntArray(st::Scanner& s, const RequestDialect& d, const std::string& field) {
  const auto wide = s.IntArray();
  std::vector<int> out;
  out.reserve(wide.size());
  for (const int64_t value : wide) {
    if (!FitsInt(value)) RefuseField(d, FieldFault::kEntryRange, field);
    out.push_back(int(value));
  }
  return out;
}

inline bool ReadFieldBool(st::Scanner& s, const std::string& field) {
  const bool value = s.Peek('t');
  if (!value && !s.Peek('f')) throw std::runtime_error(field + " must be a boolean");
  s.Skip();
  return value;
}

// Do not allocate a second, 64-bit copy of a million-token prompt.
inline std::vector<int> ReadBoundedTokens(st::Scanner& s, size_t limit, int vocab) {
  std::vector<int> tokens;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (tokens.size() == limit) throw std::runtime_error("too many token IDs");
    const int token = RequestInt(s);
    if (token < 0 || token >= vocab) throw std::runtime_error("token IDs must be in [0,vocabulary)");
    tokens.push_back(token);
    s.Separator(']');
  }
  s.Expect(']');
  return tokens;
}

inline ConstraintSpec ParseConstraintSpecObj(st::Scanner& s) {
  const auto flag = [&s](const char* error) {
    const int64_t value = s.Int();
    if (value != 0 && value != 1) throw std::runtime_error(error);
    return value == 1;
  };
  ConstraintSpec spec;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto key = s.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate constraint field");
    s.Expect(':');
    if (key == "kind") spec.kind = s.Str();
    else if (key == "spec") {
      spec.spec = s.Str();
      if (spec.spec.size() > kMaxSpecBytes)
        throw std::runtime_error("constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB");
    } else if (key == "require_answer") spec.require_answer = flag("constraint require_answer must be 0 or 1");
    else if (key == "reasoning") spec.reasoning = flag("constraint reasoning must be 0 or 1");
    else if (key == "implicit") spec.implicit = flag("constraint implicit must be 0 or 1");
    else throw std::runtime_error("unknown constraint field; check the serve protocol documentation");
    s.Separator('}');
  }
  s.Expect('}');
  if (spec.kind != "json_schema" && spec.kind != "json_object" && spec.kind != "structural_tag")
    throw std::runtime_error("constraint kind must be json_schema, json_object or structural_tag");
  return spec;
}

// Reads one base sampling field into Request (ffi::OpenRequest). False: the key names another field.
template <class Request, class ReadInt>
bool ReadSamplingField(const std::string& key, st::Scanner& s, Request& r, ReadInt&& read_int) {
  if (key == "temperature") r.temperature = s.Real();
  else if (key == "top_k") r.top_k = read_int(key);
  else if (key == "top_p") r.top_p = s.Real();
  else if (key == "min_p") r.min_p = s.Real();
  else if (key == "seed") r.seed = s.Uint();
  else if (key == "presence_penalty") r.presence_penalty = s.Real();
  else if (key == "frequency_penalty") r.frequency_penalty = s.Real();
  else if (key == "repetition_penalty") r.repetition_penalty = s.Real();
  else if (key == "penalty_prompt") r.penalty_prompt = read_int(key);
  else return false;
  return true;
}

// The cache policy fields and the draft hints. The host sends every hint to every family.
template <class Request>
bool ReadPolicyField(const std::string& key, st::Scanner& s, const RequestDialect& d, Request& r) {
  if (key == "cache_control") {
    r.cache_control = s.Str();
    if (r.cache_control != "auto" && r.cache_control != "bypass" && r.cache_control != "refresh")
      RefuseField(d, FieldFault::kCacheControl, key);
  } else if (key == "cache_tail") {
    const auto mode = s.Str();
    if (mode != "auto" && mode != "guard") RefuseField(d, FieldFault::kCacheTail, key);
  } else if (key == "cache_prefix_tokens" || key == "shared_prefix_tokens") {
    const int tokens = ReadFieldInt(s, d, key);
    if (tokens < 0) RefuseField(d, FieldFault::kNegative, key);
    (key == "cache_prefix_tokens" ? r.cache_prefix_tokens : r.shared_prefix_tokens) = tokens;
  } else if (key == "cache_breakpoints") r.cache_breakpoints = ParseCacheBreakpoints(s);
  else if (key == "lookup") r.lookup = ReadFieldInt(s, d, key);
  else if (key == "lookup_min") r.lookup_min = ReadFieldInt(s, d, key);
  else if (key == "mtp_prefix" || key == "draft_adapt" || key == "draft_detail") (void)ReadFieldInt(s, d, key);
  else if (key == "draft_q") (void)s.Real();
  else if (key == "draft_head" || key == "rope") (void)s.Str();
  else return false;
  return true;
}

template <class Request>
bool ReadOpenField(const std::string& key, st::Scanner& s, const RequestDialect& d, Request& r) {
  if (key == "ids") r.ids = ReadFieldIntArray(s, d, key);
  else if (key == "max_tokens") r.max_tokens = ReadFieldInt(s, d, key);
  else if (key == "stop_ids") {
    r.default_stop = false;
    r.stop_ids = ReadFieldIntArray(s, d, key);
  } else if (key == "spec") {
    r.spec = ReadFieldInt(s, d, key);
    if (d.max_spec >= 0 && (r.spec < 0 || r.spec > d.max_spec))
      throw std::runtime_error("spec must be in [0, " + std::to_string(d.max_spec) + "]");
  } else if (d.ablate && key == "ablate") {
    const int value = ReadFieldInt(s, d, key);
    if (value != 0 && value != 1) throw std::runtime_error("ablate must be 0 or 1");
    if (value == 1 && !AblateRequestMode())
      throw std::runtime_error("ablate requires CRUCIBLE_ABLATE_MODE=request");
    r.ablate = value == 1;
  } else {
    return ReadSamplingField(key, s, r, [&](const std::string& field) { return ReadFieldInt(s, d, field); }) ||
           ReadPolicyField(key, s, d, r);
  }
  return true;
}

// Reads the request object of an open. read_family_field(key, scanner, request) sees each key first and returns false
// for a key that it leaves to the shared fields. The caller applies the phases after it checks the base sampler.
template <class Request, class ReadFamilyField>
void ParseCommonOpenFields(st::Scanner& s, const RequestDialect& d, PhaseParser& phases, Request& r,
                           ReadFamilyField&& read_family_field) {
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    const bool repeated = !fields.insert(key).second;
    if (repeated && key != "tenant") RefuseField(d, FieldFault::kDuplicate, key);
    s.Expect(':');
    if (key == "tenant") {
      if (repeated || !s.Peek('"')) {
        s.Skip();
        RefuseField(d, FieldFault::kTenant, key);
      }
      const auto tenant = ParseTenantHex(s.Str());
      if (!tenant) RefuseField(d, FieldFault::kTenant, key);
      r.tenant = *tenant;
    } else if (!read_family_field(key, s, r) && !ReadOpenField(key, s, d, r) && !(d.phases && phases.Read(key, s))) {
      const bool known = std::ranges::find(d.unsupported, key) != d.unsupported.end();
      if (known) s.Skip();
      throw std::runtime_error(std::string(d.label) + (known ? "request feature \"" : "unknown request field \"") + key +
                               (known ? "\" is not supported" : "\""));
    }
    s.Separator('}');
  }
  s.Expect('}');
}

// ---- Host sampling ------------------------------------------------------------------------------------------

// The greedy token of one row. It allocates nothing, refuses NaN and +Inf, and keeps the lower ID of a tie.
inline int GreedyHostToken(std::span<const float> logits) {
  if (logits.empty()) throw std::invalid_argument("empty logits or mismatched token mapping");
  int best = -1;
  float best_value = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float value = logits[i];
    if (std::isnan(value) || value == std::numeric_limits<float>::infinity())
      throw std::invalid_argument("nonfinite model logits");
    if (std::isfinite(value) && (best < 0 || value > best_value)) {
      best = int(i);
      best_value = value;
    }
  }
  if (best < 0) throw std::invalid_argument("model logits have no finite value");
  return best;
}

// Every other sampler draws through the engine's keyed path, so all families give the same token for one row and seed.
inline int SampleHostToken(std::string_view family, const float* row, int vocab, const sampling::Options& options,
                           const sampling::PenaltyHistory& penalties, uint64_t position) {
  if (!row || vocab <= 0) throw std::invalid_argument(std::string(family) + " sampling: empty logits row");
  const std::span<const float> logits(row, size_t(vocab));
  return options.HostDraw() ? sampling::Draw(logits, options, penalties, position) : GreedyHostToken(logits);
}

// ---- The command envelope -----------------------------------------------------------------------------------

struct BatchEnvelope {
  std::string op;
  uint64_t id = 0;
  std::vector<uint64_t> ids;
  int every = 0;
  uint32_t target_segments = 0;
  bool has_request = false;
  std::string_view raw_request;  // Points into the command line.
  std::set<std::string> fields;

  bool HasOnly(std::initializer_list<std::string> names) const { return fields == std::set<std::string>(names); }
};

struct EnvelopeTexts {
  std::string_view duplicate;
  std::string_view unknown{};  // Empty: the family skips an unknown field.
  bool name_unknown = false;
};

template <class Accept>
std::vector<uint64_t> ReadRequestIds(st::Scanner& s, Accept&& accept) {
  std::vector<uint64_t> ids;
  s.Expect('[');
  while (!s.Peek(']')) {
    const uint64_t id = s.Uint();
    accept(ids, id);
    ids.push_back(id);
    s.Separator(']');
  }
  s.Expect(']');
  return ids;
}

// Reads one command into cmd. After a throw, cmd keeps the fields that came before the error, so a loop can still name
// the operation. read_family_field(key, scanner) sees each key first and returns false for a shared key.
template <class ReadFamilyField>
void ParseBatchEnvelope(std::string_view line, const EnvelopeTexts& texts, BatchEnvelope& cmd,
                        ReadFamilyField&& read_family_field) {
  st::Scanner s(line, "batch-v1", /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!cmd.fields.insert(key).second) throw std::runtime_error(std::string(texts.duplicate));
    s.Expect(':');
    if (read_family_field(key, s)) {
    } else if (key == "op") cmd.op = s.Str();
    else if (key == "request_id") cmd.id = s.Uint();
    else if (key == "request_ids") cmd.ids = ReadRequestIds(s, [](const auto&, uint64_t) {});
    else if (key == "request") {
      const size_t start = s.pos();
      s.Skip();
      cmd.raw_request = line.substr(start, s.pos() - start);
      cmd.has_request = true;
    } else if (texts.unknown.empty()) s.Skip();
    else throw std::runtime_error(std::string(texts.unknown) + (texts.name_unknown ? key : std::string{}));
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
}

struct StrictEnvelopeLimits {
  std::string_view label;
  size_t max_ids = 8;
  int max_every = 1;
  std::string_view every_text;
  bool kv_pool = false;  // The family takes kv_pool_status and kv_pool_release.
};

inline void CheckStrictOperation(const BatchEnvelope& cmd, const StrictEnvelopeLimits& limits) {
  const auto& op = cmd.op;
  if (op == "open") {
    if (!cmd.id || !cmd.HasOnly({"op", "request_id", "request"}))
      throw std::runtime_error("open requires a positive request_id and request object");
  } else if (op == "step" || op == "verify_step") {
    const std::set<uint64_t> unique(cmd.ids.begin(), cmd.ids.end());
    if (!cmd.HasOnly({"op", "request_ids"}) || unique.empty() || unique.size() != cmd.ids.size() || unique.contains(0))
      throw std::runtime_error("step and verify_step require unique positive request_ids");
  } else if (op == "prefill" && cmd.fields.contains("request_ids")) {
    if (!cmd.id || cmd.ids.empty() || !cmd.HasOnly({"op", "request_id", "request_ids", "every"}))
      throw std::runtime_error("invalid interleaved prefill command");
  } else if (op == "prefill" || op == "close" || op == "spec_step") {
    if (!cmd.id || !cmd.HasOnly({"op", "request_id"})) throw std::runtime_error(op + " requires a positive request_id");
  } else if (limits.kv_pool && op == "kv_pool_release") {
    if (!cmd.HasOnly({"op", "target_segments"})) throw std::runtime_error("kv_pool_release takes only target_segments");
  } else if (op == "ping" || op == "shutdown" || (limits.kv_pool && op == "kv_pool_status")) {
    if (cmd.fields.size() != 1) throw std::runtime_error(op + " takes no extra fields");
  } else {
    throw std::runtime_error(std::string(limits.label) + "unsupported batch op \"" + op + "\"");
  }
}

// The envelope of the families that take exactly the fields of each operation. It returns by value: a command that
// fails here has no operation.
inline BatchEnvelope ParseStrictBatchEnvelope(std::string_view line, const StrictEnvelopeLimits& limits) {
  constexpr EnvelopeTexts kTexts{
      .duplicate = "duplicate batch command field", .unknown = "unknown batch command field: ", .name_unknown = true};
  BatchEnvelope cmd;
  ParseBatchEnvelope(line, kTexts, cmd, [&](const std::string& key, st::Scanner& s) {
    if (key == "every") {
      const uint64_t every = s.Uint();
      if (every < 1 || every > uint64_t(limits.max_every)) throw std::runtime_error(std::string(limits.every_text));
      cmd.every = int(every);
    } else if (limits.kv_pool && key == "target_segments") cmd.target_segments = ParseKvReleaseTarget(s.Uint());
    else if (key == "request_ids") {
      cmd.ids = ReadRequestIds(s, [&](const auto& ids, uint64_t) {
        if (ids.size() >= limits.max_ids) throw std::runtime_error("batch command exceeds maximum streams");
      });
    } else return false;
    return true;
  });
  CheckStrictOperation(cmd, limits);
  return cmd;
}

// ---- Reply lines --------------------------------------------------------------------------------------------

// A finite JSON number in the "C" locale, whatever locale the host process set.
inline std::string JsonNumber(double value, std::chars_format format, int precision) {
  char text[352];  // The widest fixed double has 309 digits before the point.
  const auto end = std::to_chars(text, text + sizeof(text), std::isfinite(value) ? value : 0.0, format, precision).ptr;
  return {text, end};
}

inline std::string JsonSeconds(double seconds, int digits = 9) {
  return JsonNumber(seconds > 0 ? seconds : 0.0, std::chars_format::fixed, digits);
}

inline std::string FormatBatchEndJson(const std::string& op, std::optional<size_t> cursor,
                                      std::optional<int64_t> pass_rows, double engine_seconds, size_t restored = 0) {
  return R"({"event":"batch_end","op":)" + JsonQuote(op) +
         (cursor ? R"(,"cursor":)" + std::to_string(*cursor) : std::string{}) +
         (restored ? R"(,"restored":)" + std::to_string(restored) : std::string{}) +
         (pass_rows ? R"(,"pass_rows":)" + std::to_string(*pass_rows) : std::string{}) + R"(,"engine_s":)" +
         JsonSeconds(engine_seconds, 6) + "}";
}

inline std::string FormatCommandErrorJson(const std::string& text, bool recoverable) {
  return R"({"event":"error","error":)" + JsonQuote(text) + R"(,"recoverable":)" + (recoverable ? "true}" : "false}");
}

inline std::string FormatKvPoolStatusJson(const std::string& status) {
  return R"({"event":"kv_pool","data":)" +
         (status.empty() ? R"({"object":"crucible.kv_pool","schema_version":1,"supported":false})" : status) + "}";
}

inline std::string FormatKvPoolReleaseJson(const std::string& reply) {
  return R"({"event":"kv_pool_release","data":)" + (reply.empty() ? kKvPoolReleaseUnsupportedJson : reply) + "}";
}

}  // namespace crucible
