// Recoverable JSON-line input. All request checks precede state reset and GPU writes.
#pragma once
#include "../exl3/safetensors.h"
#include "../runtime/bounds.h"
#include "../runtime/prefill_checkpoints.h"
#include "../model/flashnext/geometry.h"
#include "../runtime/decode_policy.h"
#include "phase_protocol.h"
#include "../runtime/tenant.h"
#include "../runtime/ablate_request.h"
#include "../runtime/addon_pipeline.h"
#include "../runtime/rope_policy.h"
#include "logprobs.h"
#include "serve_line.h"
#include "../runtime/constraint.h"
#include "../runtime/constraint_helper.h"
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
struct ServeRequest : DecodePolicy, sampling::Phases {
  std::vector<int> ids;
  int max_tokens = 32;
  // The slot stops after this many output tokens and stays open for an append (0: no stop).
  int pause_at = 0;
  bool crucible_confidence = false;
  bool NativePrompt() const {
    return think_moe_top_k > 0 && think_moe_start == int64_t(ids.size());
  }
  int cache_prefix_tokens = 0;
  // End of the system-and-tools rendering that sessions share (G7).
  int shared_prefix_tokens = 0;
  // Explicit caller-declared cache breakpoints (e.g. Anthropic cache_control: ephemeral), up to 16 entries.
  std::vector<int> cache_breakpoints;
  std::string cache_control = "auto";
  // "guard": the client may not send this output back (reasoning, or the server's continuation job), so the
  // request's replay tail never replaces an older resume point.
  std::string cache_tail = "auto";
  std::vector<int> stop_ids{kEos, 248046};
  sampling::Options sampling;
  // The scoring position: 0 is off. N asks for the first token's top-N log-probabilities.
  int top_logprobs = 0;
  // Only `serve --vision 1` accepts images (docs: server/README.md).
  std::vector<ImageInput> images;
  // 1: the done event adds per-token draft counters (serve --draft-stats).
  int draft_detail = 0;
  std::string pd_ticket;
  bool pd_full_logits = false;  // producer only, for a decoder-side draw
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
  StateTenant wire_tenant = kLocalTenant;   // the tenant of the request line, before any derivation
};
// The fork fields of an open's envelope (batch-v1 fork_from and fork_children, OpenAI n > 1). They are no part of the
// request: a sibling that cannot fork opens as any other request.
struct BatchFork {
  uint64_t from = 0;  // the donor: a request that is still at the end of the same prompt (0: none)
  int children = 0;   // the siblings that will fork this request, so it keeps the outputs of its prompt end
};
inline constexpr int kMaxForkChildren = 15;  // the donor and its siblings fill sixteen slots
// The constraint object of the request line: {"kind": ..., "spec": "<JSON text>", "reasoning": 0|1, "require_answer": 0|1,
// "implicit": 0|1}.
inline ConstraintSpec ParseConstraintSpec(st::Scanner& scanner) {
  ConstraintSpec spec;
  std::set<std::string> fields;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate constraint field");
    scanner.Expect(':');
    if (key == "kind") spec.kind = scanner.Str();
    else if (key == "spec") {
      spec.spec = scanner.Str();
      if (spec.spec.size() > kMaxSpecBytes)
        throw std::runtime_error("constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB");
    } else if (key == "require_answer") {
      const int64_t value = scanner.Int();
      if (value != 0 && value != 1) throw std::runtime_error("constraint require_answer must be 0 or 1");
      spec.require_answer = value == 1;
    } else if (key == "reasoning") {
      const int64_t value = scanner.Int();
      if (value != 0 && value != 1) throw std::runtime_error("constraint reasoning must be 0 or 1");
      spec.reasoning = value == 1;
    } else if (key == "implicit") {
      const int64_t value = scanner.Int();
      if (value != 0 && value != 1) throw std::runtime_error("constraint implicit must be 0 or 1");
      spec.implicit = value == 1;
    } else throw std::runtime_error("unknown constraint field; check the serve protocol documentation");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  if (spec.kind != "json_schema" && spec.kind != "json_object" && spec.kind != "structural_tag")
    throw std::runtime_error("constraint kind must be json_schema, json_object or structural_tag");
  return spec;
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
// The key of the first `count` prompt tokens. Text already has the right key, so the result borrows the tokens of
// `request`. Only image rows need substitutions in a separate buffer.
inline std::span<const int> BatchPromptKey(const ServeRequest& request, size_t count, std::vector<int>& storage) {
  const auto tokens = std::span<const int>(request.ids).first(count);
  if (request.images.empty()) return tokens;
  storage = RequestCacheKey(request, tokens);
  return storage;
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
namespace detail {
inline void ReadServeRequestField(const std::string& key, st::Scanner& scanner, ServeRequest& request,
                                  PhaseParser& phases, AddonSet::Spec& addon_spec,
                                  std::optional<std::string>& tenant, std::optional<std::string>& rope_word) {
  if (key == "ids") request.ids = RequestIds(scanner);
  else if (key == "max_tokens") request.max_tokens = RequestInt(scanner);
  else if (key == "pause_at") {
    request.pause_at = RequestInt(scanner);
    if (request.pause_at < 1) throw std::runtime_error("pause_at must be positive and below max_tokens");
  }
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
  else if (key == "cache_breakpoints") request.cache_breakpoints = ParseCacheBreakpoints(scanner);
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
#ifdef QWEN4_MODEL_TARGET
  else if (key == "crucible_confidence") {
    if (RequestInt(scanner) != 1) throw std::runtime_error("crucible_confidence must be 1");
    request.crucible_confidence = true;
  }
  else if (phases.Read(key, scanner, /*allow_moe_start=*/true)) {}
#else
  else if (phases.Read(key, scanner)) {}
#endif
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
  else if (key == "pd_full_logits") {
    if (RequestInt(scanner) != 1) throw std::runtime_error("invalid PD ticket");
    request.pd_full_logits = true;
  }
  else if (key == "pd_ticket") {
    request.pd_ticket = scanner.Str();
    if (!ParseTenantHex(request.pd_ticket)) throw std::runtime_error("invalid PD ticket");
  }
  else if (key == "tenant") tenant = !tenant && scanner.Peek('"') ? scanner.Str() : (scanner.Skip(), std::string());
  else throw std::runtime_error("unknown request field; check the serve protocol documentation");
}
// Native prompts share a namespace across decode widths, never with the legacy widened prefill.
// A replay with a routed suffix also needs its exact start, end, width and normalization in the key.
inline StateTenant PromptRouteTenant(const ServeRequest& r) {
  if (r.think_moe_start < 0) return PhaseTenant(r.wire_tenant, r);
  const auto base = r.NativePrompt() ? r.wire_tenant : PhaseTenant(r.wire_tenant, r);
  const std::string tag = (r.NativePrompt() ? "qwen4-native-v1:" : "qwen4-replay-v1:") +
                          std::to_string(r.think_moe_start);
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
  sha.Update(base.data(), base.size());
  return sha.Digest();
}

inline void FinalizeServeRequest(ServeRequest& request, const std::set<std::string>& fields, int ctx,
                                 PhaseParser& phases, AddonSet::Spec& addon_spec,
                                 const std::optional<std::string>& tenant,
                                 const std::optional<std::string>& rope_word) {
  if (request.pd_full_logits && request.pd_ticket.empty()) throw std::runtime_error("invalid PD ticket");
  if (request.pause_at && request.pause_at >= request.max_tokens)
    throw std::runtime_error("pause_at must be positive and below max_tokens");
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
  ValidateCacheBreakpoints(request.cache_breakpoints, request.ids.size());
  if (!ValidTokenIds(request.ids, kVocab)) throw std::runtime_error("prompt token IDs must be in [0,248320)");
  if (!ValidTokenIds(request.stop_ids, kVocab)) throw std::runtime_error("stop IDs must be in [0,248320)");
  CheckImages(request.images, request.ids);
  CheckDecodePolicy(request);
  if (const std::string error = request.sampling.Error(kVocab); !error.empty()) throw std::runtime_error(error);
  phases.Apply(request, request.sampling, kVocab, 32);
  if (request.think_moe_end > int64_t(request.ids.size())) throw std::runtime_error("think_moe_end exceeds prompt");
  if (request.HasSampling() && request.top_logprobs)
    throw std::runtime_error("top_logprobs is not supported with phase sampling");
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
  request.wire_tenant = request.tenant;
  if (request.think_moe_start > int64_t(request.ids.size())) throw std::runtime_error("think_moe_start exceeds prompt length");
  request.tenant = PromptRouteTenant(request);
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
}
}  // namespace detail
inline ServeRequest ParseServeRequest(const std::string& line, int ctx, const DecodePolicy& defaults = {}) {
  st::Scanner scanner(line, "request", true);
  ServeRequest request;
  static_cast<DecodePolicy&>(request) = defaults;
  std::set<std::string> fields;
  std::optional<std::string> tenant;
  std::optional<std::string> rope_word;  // Y2: the server's mode of the request (a YaRN server only)
  PhaseParser phases;
  AddonSet::Spec addon_spec;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second && key != "tenant") throw std::runtime_error("duplicate request field: " + key);
    scanner.Expect(':');
    detail::ReadServeRequestField(key, scanner, request, phases, addon_spec, tenant, rope_word);
    scanner.Separator('}');
  }
  scanner.Expect('}');
  scanner.Finish();
  detail::FinalizeServeRequest(request, fields, ctx, phases, addon_spec, tenant, rope_word);
  return request;
}
}  // namespace crucible
