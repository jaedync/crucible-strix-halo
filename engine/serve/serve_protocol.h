// Recoverable JSON-line input. All request checks precede state reset and GPU writes.
#pragma once
#include "../exl3/safetensors.h"
#include "../runtime/bounds.h"
#include "../model/flashnext/geometry.h"
#include "../runtime/decode_policy.h"
#include "../runtime/sampling.h"
#include "../runtime/tenant.h"
#include "../runtime/ablate_request.h"
#include "../runtime/addon_pipeline.h"
#include "../runtime/rope_policy.h"
#include "logprobs.h"
#include "../runtime/constraint.h"
#include "../model/flashnext/multimodal.h"
#include <set>
#include <stdexcept>

namespace crucible {
// The model fields of the ready event: the server takes its model metadata from them.
inline std::string ReadyModelJson() {
  return std::string("\"model\":{\"arch\":\"") + kModelArch + "\",\"vocab\":" + std::to_string(kVocab) +
         ",\"eos\":" + std::to_string(kEos) + ",\"layers\":" + std::to_string(kLayers) +
         ",\"hidden\":" + std::to_string(kHidden) + "}";
}
struct ServeRequest : DecodePolicy {
  std::vector<int> ids;
  int max_tokens = 32;
  int cache_prefix_tokens = 0;
  // End of the system-and-tools rendering that sessions share (G7).
  int shared_prefix_tokens = 0;
  std::string cache_control = "auto";
  // "guard": the client may not send this output back (reasoning, or the server's continuation job), so the
  // request's replay tail never replaces an older resume point.
  std::string cache_tail = "auto";
  std::vector<int> stop_ids{kEos, 248046};
  sampling::Options sampling;
  // Phase-dependent sampling: optional output-phase options applied after `think_end_id` is emitted.
  std::optional<sampling::Options> output_sampling;
  int think_end_id = -1;
  bool in_thinking = false;
  // The scoring position: 0 is off. N asks for the first token's top-N log-probabilities.
  int top_logprobs = 0;
  // Only `serve --vision 1` accepts images (docs: server/README.md).
  std::vector<ImageInput> images;
  // 1: the done event adds per-token draft counters (serve --draft-stats).
  int draft_detail = 0;
  // W1: the request's tenant key, 64 hex characters on the line; no field is the local tenant. Every cache,
  // slot and disk match stays inside it. Never logged.
  StateTenant tenant = kLocalTenant;
  // 1: an ablated request (CRUCIBLE_ABLATE_MODE=request only). Its tenant is then
  // derived by DeriveAddonTenant, so no state crosses the modes.
  int ablate = 0;
  // 0: stock; 1: coda-only control; 2..8: looped core passes. Mirrors addons.loop_passes().
  int loop_passes = 0;
  // Canonical immutable runtime addon set (loop, ablate, LoRA, steering).
  AddonSet addons;
  // Structured output: the grammar of the output; none for a request without one.
  // constraint_from: where the output starts in ids (a continuation job replays ids[constraint_from:]); -1: at the end.
  std::optional<ConstraintSpec> constraint;
  int constraint_from = -1;
  // Set by the batch session at open from `constraint`; shared with the speculative decoder. Never on the line.
  std::shared_ptr<Constraint> grammar;
  // Y2: the RoPE mode that the length gate picked (RopeModeFor). A YaRN request's tenant
  // is then RopeTenant of `plain_tenant`, so no state crosses the modes; a plain request keeps its tenant.
  RopeMode rope = RopeMode::Plain;
  StateTenant plain_tenant = kLocalTenant;  // the tenant before the mode (Way A crossing count only)
  StateTenant base_tenant = kLocalTenant;   // the tenant before addon and RoPE derivation
};
// The constraint object of the request line: {"kind": ..., "spec": "<JSON text>", "reasoning": 0|1}.
inline ConstraintSpec ParseConstraintSpec(st::Scanner& scanner) {
  ConstraintSpec spec;
  std::set<std::string> fields;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate constraint field");
    scanner.Expect(':');
    if (key == "kind") spec.kind = scanner.Str();
    else if (key == "spec") spec.spec = scanner.Str();
    else if (key == "reasoning") {
      const int64_t value = scanner.Int();
      if (value != 0 && value != 1) throw std::runtime_error("constraint reasoning must be 0 or 1");
      spec.reasoning = value == 1;
    } else throw std::runtime_error("unknown constraint field; check the serve protocol documentation");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  if (spec.kind != "json_schema" && spec.kind != "json_object" && spec.kind != "structural_tag")
    throw std::runtime_error("constraint kind must be json_schema, json_object or structural_tag");
  return spec;
}
struct OutputSamplingPatch {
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
inline int RequestInt(st::Scanner& scanner);
inline OutputSamplingPatch ParseOutputSamplingPatch(st::Scanner& scanner) {
  OutputSamplingPatch patch;
  std::set<std::string> fields;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate output_sampling field");
    scanner.Expect(':');
    if (key == "temperature") patch.temperature = scanner.Real();
    else if (key == "top_k") patch.top_k = RequestInt(scanner);
    else if (key == "top_p") patch.top_p = scanner.Real();
    else if (key == "min_p") patch.min_p = scanner.Real();
    else if (key == "presence_penalty") patch.presence_penalty = scanner.Real();
    else if (key == "frequency_penalty") patch.frequency_penalty = scanner.Real();
    else if (key == "repetition_penalty") patch.repetition_penalty = scanner.Real();
    else throw std::runtime_error("unknown output_sampling field; check the serve protocol documentation");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  return patch;
}
// A tenant field that is not 64 hex characters. Only that request is refused (the batch line: a recoverable open
// error); its message is fixed and holds no part of the value.
struct ServeTenantError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// The conversation-cache key of `tokens` (the request's prompt, a prefix of it, or its generated tail). Two images
// have the same pad token IDs, so image tokens key by image digest (CacheKey); text keys equal the token IDs.
inline std::vector<int> RequestCacheKey(const ServeRequest& request, std::span<const int> tokens) {
  return CacheKey(tokens, request.images);
}
inline int RequestInt(st::Scanner& scanner) {
  const int64_t value = scanner.Int();
  if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
    throw std::runtime_error("request integer exceeds the supported range");
  return int(value);
}
inline std::vector<int> RequestIds(st::Scanner& scanner) {
  const auto wide = scanner.IntArray();
  std::vector<int> ids;
  for (const int64_t value : wide) {
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
      throw std::runtime_error("token integer exceeds the supported range");
    ids.push_back(int(value));
  }
  return ids;
}
inline std::vector<std::string> RequestStrings(st::Scanner& scanner) {
  std::vector<std::string> values;
  scanner.Expect('[');
  while (!scanner.Peek(']')) {
    if (values.size() >= 64) throw std::runtime_error("addon identifier list exceeds 64 entries");
    values.push_back(scanner.Str());
    scanner.Separator(']');
  }
  scanner.Expect(']');
  return values;
}
// Returns the canonical AddonSet for `request`, synthesizing one if a C++ caller set legacy fields directly.
inline AddonSet RequestAddons(const ServeRequest& request) {
  if (request.ablate != 0 && request.ablate != 1)
    throw std::invalid_argument("ablate must be 0 or 1");
  if (request.loop_passes < kAddonMinLoopPasses || request.loop_passes > kAddonMaxLoopPasses)
    throw std::invalid_argument("loop_passes must be in [0, 8]");
  if (!request.addons.IsStock()) {
    if ((request.ablate != 0) != request.addons.ablate() ||
        request.loop_passes != request.addons.loop_passes()) {
      throw std::invalid_argument("request ablate/loop_passes fields disagree with request.addons");
    }
    return request.addons;
  }
  if (request.ablate == 0 && request.loop_passes == 0) return request.addons;
  AddonSet::Spec spec;
  spec.ablate = request.ablate == 1;
  spec.loop_passes = request.loop_passes;
  return AddonSet::Make(std::move(spec));
}
inline ServeRequest ParseServeRequest(const std::string& line, int ctx, const DecodePolicy& defaults = {}) {
  st::Scanner scanner(line, "request", true);
  ServeRequest request;
  static_cast<DecodePolicy&>(request) = defaults;
  std::set<std::string> fields;
  std::optional<std::string> tenant;
  std::optional<std::string> rope_word;  // Y2: the server's mode of the request (a YaRN server only)
  std::optional<OutputSamplingPatch> output_patch;
  AddonSet::Spec addon_spec;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second && key != "tenant") throw std::runtime_error("duplicate request field: " + key);
    scanner.Expect(':');
    if (key == "ids") request.ids = RequestIds(scanner);
    else if (key == "max_tokens") request.max_tokens = RequestInt(scanner);
    else if (key == "spec") request.spec = RequestInt(scanner);
    else if (key == "draft_q") request.draft_q = scanner.Real();
    else if (key == "draft_head") request.draft_head = scanner.Str();
    else if (key == "mtp_prefix") request.mtp_prefix = RequestInt(scanner);
    else if (key == "draft_adapt") {
      request.draft_adapt = RequestInt(scanner);
      if (request.draft_adapt < 0) throw std::runtime_error("draft_adapt must be 0 or 1");
    }
    else if (key == "lookup") request.lookup = RequestInt(scanner);
    else if (key == "lookup_min") request.lookup_min = RequestInt(scanner);
    else if (key == "draft_value") request.draft_value = RequestInt(scanner);
    else if (key == "draft_detail") {
      request.draft_detail = RequestInt(scanner);
      if (request.draft_detail < 0 || request.draft_detail > 1) throw std::runtime_error("draft_detail must be 0 or 1");
    }
    else if (key == "stop_ids") request.stop_ids = RequestIds(scanner);
    else if (key == "cache_control") request.cache_control = scanner.Str();
    else if (key == "cache_tail") request.cache_tail = scanner.Str();
    else if (key == "cache_prefix_tokens") request.cache_prefix_tokens = RequestInt(scanner);
    else if (key == "shared_prefix_tokens") request.shared_prefix_tokens = RequestInt(scanner);
    else if (key == "temperature") request.sampling.temperature = scanner.Real();
    else if (key == "top_k") request.sampling.top_k = RequestInt(scanner);
    else if (key == "top_p") request.sampling.top_p = scanner.Real();
    else if (key == "min_p") request.sampling.min_p = scanner.Real();
    else if (key == "seed") request.sampling.seed = scanner.Uint();
    // Penalties (runtime/sampling_penalty.h): the server sends them only when they are not neutral.
    else if (key == "presence_penalty") request.sampling.presence_penalty = scanner.Real();
    else if (key == "frequency_penalty") request.sampling.frequency_penalty = scanner.Real();
    else if (key == "repetition_penalty") request.sampling.repetition_penalty = scanner.Real();
    else if (key == "penalty_prompt") request.sampling.penalty_prompt = RequestInt(scanner);
    else if (key == "output_sampling") output_patch = ParseOutputSamplingPatch(scanner);
    else if (key == "think_end_id") request.think_end_id = RequestInt(scanner);
    else if (key == "in_thinking") {
      const int value = RequestInt(scanner);
      if (value != 0 && value != 1) throw std::runtime_error("in_thinking must be 0 or 1");
      request.in_thinking = value == 1;
    }
    else if (key == "top_logprobs") request.top_logprobs = RequestInt(scanner);
    else if (key == "images") request.images = ParseImages(scanner);
    else if (key == "constraint") request.constraint = ParseConstraintSpec(scanner);
    else if (key == "constraint_from") request.constraint_from = RequestInt(scanner);
    else if (key == "ablate") {
      request.ablate = RequestInt(scanner);
      if (request.ablate < 0 || request.ablate > 1) throw std::runtime_error("ablate must be 0 or 1");
      if (request.ablate && !AblateRequestMode())
        throw std::runtime_error("ablate needs an engine started with CRUCIBLE_ABLATE_MODE=request");
      addon_spec.ablate = request.ablate == 1;
    }
    else if (key == "ablate_id") addon_spec.ablate_id = scanner.Str();
    else if (key == "loop_passes") {
      addon_spec.loop_passes = RequestInt(scanner);
      if (addon_spec.loop_passes < kAddonMinLoopPasses || addon_spec.loop_passes > kAddonMaxLoopPasses)
        throw std::runtime_error("loop_passes must be in [0, 8]");
    }
    else if (key == "loop_id") addon_spec.loop_id = scanner.Str();
    else if (key == "lora_ids") addon_spec.lora_ids = RequestStrings(scanner);
    else if (key == "steer_ids") addon_spec.steer_ids = RequestStrings(scanner);
    // A tenant that is not one JSON string (another type, or a second tenant field) is a bad tenant: the empty value
    // fails ParseTenantHex below, so only this request is refused, with the fixed message.
    else if (key == "rope") rope_word = scanner.Str();
    else if (key == "tenant") tenant = !tenant && scanner.Peek('"') ? scanner.Str() : (scanner.Skip(), std::string());
    else throw std::runtime_error("unknown request field; check the serve protocol documentation");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  scanner.Finish();
  // Explicit per-request draft_q disables Qwen4's default draft_value=1 unless draft_value was also passed.
  if (!fields.contains("draft_value") && fields.contains("draft_q")) request.draft_value = 0;
  if (request.top_logprobs < 0 || request.top_logprobs > kMaxTopLogprobs ||
      (request.top_logprobs && (request.max_tokens != 1 || request.sampling.temperature != 0)))
    throw std::runtime_error("top_logprobs must be 0 to 20 and needs max_tokens 1 and temperature 0");
  if (fields.contains("constraint_from") && (!request.constraint || request.constraint_from < 0 ||
                                            size_t(request.constraint_from) > request.ids.size()))
    throw std::runtime_error("constraint_from needs a constraint and must be inside the prompt");
  if (request.constraint && request.top_logprobs)
    throw std::runtime_error("a constrained request has no top_logprobs");
  if (request.cache_control != "auto" && request.cache_control != "bypass" && request.cache_control != "refresh")
    throw std::runtime_error("cache_control must be auto, bypass, or refresh");
  if (request.cache_tail != "auto" && request.cache_tail != "guard")
    throw std::runtime_error("cache_tail must be auto or guard");
  if (request.cache_prefix_tokens < 0 || size_t(request.cache_prefix_tokens) > request.ids.size())
    throw std::runtime_error("cache_prefix_tokens must be inside the prompt");
  if (request.shared_prefix_tokens < 0 || size_t(request.shared_prefix_tokens) > request.ids.size())
    throw std::runtime_error("shared_prefix_tokens must be inside the prompt");
  if (!ValidTokenIds(request.ids, kVocab)) throw std::runtime_error("prompt token IDs must be in [0,248320)");
  if (!ValidTokenIds(request.stop_ids, kVocab)) throw std::runtime_error("stop IDs must be in [0,248320)");
  CheckImages(request.images, request.ids);
  CheckDecodePolicy(request);
  if (const std::string error = request.sampling.Error(kVocab); !error.empty()) throw std::runtime_error(error);
  if (output_patch) {
    request.output_sampling = output_patch->Apply(request.sampling);
    if (const std::string error = request.output_sampling->Error(kVocab); !error.empty())
      throw std::runtime_error(error);
  }
  if (fields.contains("think_end_id") && (request.think_end_id < 0 || request.think_end_id >= kVocab))
    throw std::runtime_error("think_end_id must be in [0, vocabulary)");
  if (request.in_thinking && request.output_sampling && request.think_end_id < 0)
    throw std::runtime_error("in_thinking with output_sampling requires think_end_id");
  if (request.output_sampling && request.top_logprobs)
    throw std::runtime_error("top_logprobs is not supported with output_sampling");
  if (request.sampling.penalty_prompt > int64_t(request.ids.size()))
    throw std::runtime_error("penalty_prompt must be -1 or a prompt length");
  if (!RequestFitsContext(request.ids.size(), request.max_tokens, ctx))
    throw std::runtime_error("nonempty prompt and positive max_tokens must fit the configured context");
  try {
    request.addons = AddonSet::Make(std::move(addon_spec));
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }
  request.ablate = request.addons.ablate() ? 1 : 0;
  request.loop_passes = request.addons.loop_passes();
  // Last, so that a refused tenant means the rest of the request is valid.
  if (tenant) {
    const auto parsed = ParseTenantHex(*tenant);
    if (!parsed) throw ServeTenantError("tenant must be 64 hex characters");
    request.tenant = *parsed;
  }
  request.base_tenant = request.tenant;
  request.tenant = DeriveAddonTenant(request.tenant, request.addons);
  // Y2: the mode is fixed here, at the open, by the request's own length. A process without a YaRN word has only
  // plain requests, so this leaves every field of today's request unchanged.
  const RopeSetting rope = RopeSettingFromEnv();
  // A job with the server's word keeps the mode of its request (review M1, M2); without it, the length gate.
  const auto mode = rope_word ? RopeModeForWord(*rope_word, request.ids.size(), request.max_tokens, rope)
                              : RopeModeFor(request.ids.size(), request.max_tokens, rope);
  if (!mode && rope_word)
    throw std::runtime_error("rope must be plain, yarn2 or yarn4 and hold the request in a mode of this engine");
  if (!mode)
    throw std::runtime_error("prompt and max_tokens exceed the RoPE mode limit of this engine");
  request.rope = *mode;
  request.plain_tenant = request.tenant;
  // A forced process holds one mode only, so its tenants stay (as the process-wide ablation).
  if (!rope.Forced()) request.tenant = RopeTenant(request.tenant, request.rope);
  return request;
}
inline std::string JsonQuote(const std::string& value) {
  std::string out = "\"";
  for (const unsigned char c : value) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else out += c;
  }
  return out + '"';
}
}  // namespace crucible
