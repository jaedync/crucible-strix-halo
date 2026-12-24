// Batch-v1 bridge for the NemoChonk plugin. The Rust frontend encodes
// reasoning effort and tool delimiters in the prompt. Only token IDs reach the model.
#include "backend.h"
#include "../layers/numerics.h"
#include "../model/nemochonk/schema.h"
#include "../model/nemochonk/tree.h"
#include "../model/nemochonk/vision_cache.h"
#include "../runtime/kv_pool_release.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/batch_admission.h"
#include "../runtime/bounds.h"
#include "../runtime/decode_policy.h"
#include "../serve/phase_protocol.h"
#include "../serve/serve_line.h"
#include "../serve/serve_limits.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace crucible::ffi {
namespace {
constexpr int kContextLimit = 1 << 20;
constexpr int kGrid = nemochonk::kPrefillGrid;
constexpr int kSlots = nemochonk::kMaxSlots;
constexpr size_t kStopLimit = 1024;  // Same bound as the raw C ABI.

struct Settings {
  LoadConfig load;
  SessionConfig session;
};

Settings ParseArgs(const ServeConfig& config) {
  if (config.checkpoint.empty()) throw std::runtime_error("checkpoint path is empty");
  Settings settings;
  auto& load = settings.load;
  auto& session = settings.session;
  load.checkpoint = config.checkpoint;
  load.context = kContextLimit;
  load.prefill_rows = kGrid;
  session.fit = true;
  bool replay = false;
  std::set<std::string_view> seen;
  for (size_t i = 0; i < config.args.size(); ++i) {
    const auto& flag = config.args[i];
    if (!seen.insert(flag).second) throw std::runtime_error("duplicate serve flag: " + flag);
    if (flag == "--batch" || flag == "--batched" || flag == "--no-mtp" || flag == "--dflash-tree") {
      if (flag == "--dflash-tree") load.dflash_tree = true;
      continue;
    }
    if (++i == config.args.size()) throw std::runtime_error("missing value for " + flag);
    const auto& value = config.args[i];
    if (flag == "--ctx") {
      load.context = ServeNumber<int>(value);
      if (load.context < 1 || load.context > kContextLimit) throw std::runtime_error("--ctx must be in [1,1048576]");
    } else if (flag == "--streams") {
      session.slots = ServeNumber<int>(value);
      if (session.slots < 1 || session.slots > kSlots) throw std::runtime_error("--streams must be in [1,16]");
    } else if (flag == "--prefill") {
      const int rows = ServeNumber<int>(value);
      if (rows != 0 && rows != kGrid) throw std::runtime_error("--prefill must be 0 or 16");
    } else if (flag == "--mtp-window") {
      load.mtp_window = ServeNumber<int>(value);
      if (load.mtp_window < 0 || load.mtp_window > 262144) throw std::runtime_error("--mtp-window must be in [0,262144]");
    } else if (flag == "--fit") {
      if (value != "auto" && value != "off") throw std::runtime_error("--fit must be auto or off");
      session.fit = value == "auto";
    } else if (flag == "--kv-idle-shrink-seconds") {
      session.kv_idle_shrink_seconds = ParseKvIdleShrinkSeconds(value);
    } else if (flag == "--kv-cold-max-idle-seconds") {
      session.kv_cold_max_idle_seconds = ParseKvColdMaxIdleSeconds(value);
    } else if (flag == "--kv-min-segments") {
      session.kv_min_segments = ServeNumber<uint32_t>(value);
      if (session.kv_min_segments > 256) throw std::runtime_error("--kv-min-segments must be in [0,256]");
    } else if (flag == "--prefill-checkpoint-interval") {
      session.prefill_checkpoint_interval = ServeNumber<int>(value);
    } else if (flag == "--host-reserve-mib") {
      session.host_reserve_mib = ServeNumber<int>(value);
      CheckHostReserve(session.host_reserve_mib);
    } else if (flag == "--conversation-cache-mib") {
      session.cache_mib = ServeNumber<int>(value);
      if (session.cache_mib < 0 || session.cache_mib > kServeMaxCacheMib)
        throw std::runtime_error("--conversation-cache-mib must be in [0,131072]");
    } else if (flag == "--slot-resume" || flag == "--session-replay") {
      const int on = ServeNumber<int>(value);
      if (on != 0 && on != 1) throw std::runtime_error(flag + " must be 0 or 1");
      if (flag == "--slot-resume") session.slot_resume = on;
      else replay = on;
    } else if (flag == "--vision") {
      const int on = ServeNumber<int>(value);
      if (on != 0 && on != 1) throw std::runtime_error("--vision must be 0 or 1");
      load.vision = on != 0;
    } else if (flag == "--draft-overlay") {
      if (value.empty()) throw std::runtime_error("--draft-overlay cannot be empty");
      load.draft_overlay = value;
    } else if (flag == "--draft-overlay-sha256") {
      if (value.empty()) throw std::runtime_error("--draft-overlay-sha256 cannot be empty");
      load.draft_overlay_sha256 = value;
    } else if (flag == "--dflash") {
      if (value.empty()) throw std::runtime_error("--dflash cannot be empty");
      load.dflash_dir = value;
    } else if (flag == "--state-dir") {
      if (value.empty()) throw std::runtime_error("--state-dir cannot be empty");
      session.state_dir = value;
    } else if (flag == "--state-disk-gib") {
      session.state_disk_gib = ServeNumber<int>(value);
      if (session.state_disk_gib < 1 || session.state_disk_gib > 65536)
        throw std::runtime_error("--state-disk-gib must be in [1,65536]");
    } else if (flag == "--state-disk-write-gib-per-day") {
      session.state_disk_write_gib_per_day = ParseServeDiskLimit(ParseDailyWriteGiB, value);
    } else if (flag == "--state-disk-max-temp-c") {
      session.state_disk_max_temp_c = ParseServeDiskLimit(ParseDiskMaxTemp, value);
    } else if (flag == "--state-disk-write-delay-ms") {
      session.state_disk_write_delay_ms = ServeNumber<int>(value);
      if (session.state_disk_write_delay_ms < 0 || session.state_disk_write_delay_ms > 60000)
        throw std::runtime_error("--state-disk-write-delay-ms must be in [0,60000]");
    } else if (flag == "--short-streams" || flag == "--short-ctx" ||
               flag == "--slot-checkpoints") {
      if (ServeNumber<int>(value) != 0) throw std::runtime_error("NemoChonk supports only " + flag + " 0");
    } else {
      throw std::runtime_error("unsupported serve flag: " + flag);
    }
  }
  if (!seen.contains("--streams")) throw std::runtime_error("batch-v1 requires --streams");
  try {
    CheckPrefillCheckpointInterval(session.prefill_checkpoint_interval, NumericsExact());
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());
  }
  CheckKvColdMaxIdle(session.kv_idle_shrink_seconds, session.kv_cold_max_idle_seconds);
  if (!seen.contains("--ctx")) load.context = kContextLimit;
  if (seen.contains("--no-mtp")) load.mtp_window = 0;
  if (replay && !session.cache_mib) throw std::runtime_error("session replay needs --conversation-cache-mib");
  if (!seen.contains("--slot-resume")) session.slot_resume = replay;
  if (!load.draft_overlay_sha256.empty() && load.draft_overlay.empty())
    throw std::runtime_error("--draft-overlay-sha256 requires --draft-overlay");
  if (load.dflash_tree && load.dflash_dir.empty())
    throw std::runtime_error("--dflash-tree requires --dflash");
  if (!load.dflash_dir.empty() && !load.draft_overlay.empty())
    throw std::runtime_error("--dflash cannot be combined with --draft-overlay");
  if (!load.dflash_dir.empty() && seen.contains("--no-mtp"))
    throw std::runtime_error("--dflash cannot be combined with --no-mtp");
  if (!load.dflash_dir.empty() && load.mtp_window == 0)
    throw std::runtime_error("--dflash cannot be combined with --mtp-window 0");
  // The session admits the host cache with the extra slots after the model loads.
  load.host_reserve_mib = session.host_reserve_mib;
  session.slot_contexts.assign(session.slots, load.context);
  return settings;
}

std::string NemoReady(const EngineInfo& info, const SessionInfo& session, bool paged, bool append, bool fork) {
  const auto context = std::to_string(info.context);
  auto contexts = context;
  for (int i = 1; i < session.slots; ++i) contexts += "," + context;
  const bool multi = session.slots > 1;
  const auto rows = std::to_string(multi ? session.pass_rows : info.prefill_rows);
  const auto features = multi ? R"("prefill_interleave":true,"prefill_batch":true,"prefill_batch_rows":)" + rows
                              : R"("prefill_interleave":false)";
  const auto model = R"("vocab":)" + std::to_string(info.vocab) + R"(,"eos":)" + std::to_string(info.eos) +
                     R"(,"layers":)" + std::to_string(info.layers);
  return R"({"event":"ready","protocol":"batch-v1","family":"nemochonk",)" + model +
         R"(,"context":)" + context + R"(,"streams":)" + std::to_string(session.slots) + R"(,"slot_contexts":[)" + contexts +
         R"(],"prefill_rows":)" + rows + R"(,"ping":true,"kv_pool":true,)" +
         (paged ? R"("kv_pool_release":true,"cache_breakpoints":true,)" : "") +
         (append ? R"("append":true,)" : "") + (fork ? R"("fork":true,)" : "") +
         R"("cache_tail":false,"has_vision":)" +
         (info.has_vision ? "true," : "false,") +
         (info.ablate_request ? R"("ablate_request":1,)" : "") +
         (info.router_bias ? R"("router_bias":1,)" : "") +
         (info.route_dump ? R"("route_dump":1,)" : "") +
         (info.has_dflash ? R"("has_dflash":true,"max_spec":)" +
                                std::to_string(info.max_spec > 0 ? info.max_spec : nemochonk::kTreeDepth) + ","
                          : "") +
         R"("output_sampling":1,"tool_sampling":1,"tool_sampling_multi":1,"tool_match_len":1,"thinking_dry":1,)"
         R"("constraint":1,"think_moe_start":1,"pause_id":1,"think_moe_top_k_max":)" + std::to_string(nemochonk::kMaxRouteK) + "," + features +
         R"(,"line_bytes":)" + std::to_string(ServeLineBytes(info.context)) +
         R"(,"model":{"arch":"nemochonk",)" + model + R"(,"hidden":)" + std::to_string(info.hidden) + "}}";
}

// Do not allocate a second, 64-bit copy of a million-token prompt.
std::vector<int> Tokens(st::Scanner& s, size_t limit, int vocab) {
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

// Only echo bounded field and operation names. Never put request values in an error.
bool ProtocolName(std::string_view text) {
  return !text.empty() && text.size() <= 48 && text.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") == text.npos;
}

ConstraintSpec ParseConstraintSpec(st::Scanner& s) {
  ConstraintSpec spec;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto k = s.Str();
    if (!fields.insert(k).second) throw std::runtime_error("duplicate constraint field");
    s.Expect(':');
    if (k == "kind") spec.kind = s.Str();
    else if (k == "spec") spec.spec = s.Str();
    else if (k == "require_answer") {
      const int v = RequestInt(s);
      if (v != 0 && v != 1) throw std::runtime_error("constraint require_answer must be 0 or 1");
      spec.require_answer = v == 1;
    } else if (k == "reasoning") {
      const int v = RequestInt(s);
      if (v != 0 && v != 1) throw std::runtime_error("constraint reasoning must be 0 or 1");
      spec.reasoning = (v == 1);
    } else {
      throw std::runtime_error("unknown constraint field; check the serve protocol documentation");
    }
    s.Separator('}');
  }
  s.Expect('}');
  if (spec.kind != "json_schema" && spec.kind != "json_object" && spec.kind != "structural_tag")
    throw std::runtime_error("constraint kind must be json_schema, json_object or structural_tag");
  return spec;
}

OpenRequest ParseRequest(std::string_view json, const EngineInfo& info) {
  st::Scanner s(json, "nemochonk request", /*recover=*/true);
  OpenRequest r;
  r.max_tokens = 32;
  // Rust sends generic draft hints even for plain decode. Check their wire ranges;
  // the native MTP head has a fixed layout. Only spec and lookup select work.
  DecodePolicy draft;
  PhaseParser phases;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto k = s.Str();
    if (!fields.insert(k).second)
      throw std::runtime_error(k == "tenant" ? "tenant must be 64 hex characters" : "duplicate request field");
    s.Expect(':');
    if (k == "ids") r.ids = Tokens(s, info.context, info.vocab);
    else if (k == "max_tokens") r.max_tokens = RequestInt(s);
    else if (k == "pause_at") {
      r.pause_at = RequestInt(s);
      if (r.pause_at < 1) throw std::runtime_error("pause_at must be positive and below max_tokens");
    } else if (k == "spec") r.spec = RequestInt(s);
    else if (k == "slot_context") r.slot_context = RequestInt(s);
    else if (k == "stop_ids") r.stop_ids = Tokens(s, kStopLimit, info.vocab);
    else if (k == "default_stop") {
      if (!s.Peek('t') && !s.Peek('f')) throw std::runtime_error("default_stop must be a boolean");
      r.default_stop = s.Peek('t');
      s.Skip();
    } else if (k == "temperature") r.temperature = s.Real();
    else if (k == "top_k") r.top_k = RequestInt(s);
    else if (k == "top_p") r.top_p = s.Real();
    else if (k == "min_p") r.min_p = s.Real();
    else if (k == "seed") r.seed = s.Uint();
    else if (k == "pause_id") r.pause_id = s.Uint();
    else if (k == "presence_penalty") r.presence_penalty = s.Real();
    else if (k == "frequency_penalty") r.frequency_penalty = s.Real();
    else if (k == "repetition_penalty") r.repetition_penalty = s.Real();
    else if (k == "penalty_prompt") r.penalty_prompt = RequestInt(s);
    else if (k == "cache_control") r.cache_control = s.Str();
    else if (k == "cache_prefix_tokens") r.cache_prefix_tokens = RequestInt(s);
    else if (k == "shared_prefix_tokens") r.shared_prefix_tokens = RequestInt(s);
    else if (k == "cache_breakpoints") r.cache_breakpoints = ParseCacheBreakpoints(s);
    else if (k == "cache_tail") {
      const auto mode = s.Str();
      if (mode != "auto" && mode != "guard") throw std::runtime_error("cache_tail must be auto or guard");
    } else if (k == "tenant") {
      const auto tenant = s.Peek('"') ? ParseTenantHex(s.Str()) : std::nullopt;
      if (!tenant) throw std::runtime_error("tenant must be 64 hex characters");
      r.tenant = *tenant;
    } else if (k == "lookup") draft.lookup = RequestInt(s);
    else if (k == "lookup_min") draft.lookup_min = RequestInt(s);
    else if (k == "draft_q") draft.draft_q = s.Real();
    else if (k == "draft_head") draft.draft_head = s.Str();
    else if (k == "mtp_prefix") draft.mtp_prefix = RequestInt(s);
    else if (k == "draft_adapt" || k == "draft_detail") {
      if (RequestInt(s) != 0) throw std::runtime_error("NemoChonk supports only " + k + " 0");
    } else if (k == "ablate") {
      const int v = RequestInt(s);
      if (v != 0 && v != 1) throw std::runtime_error("ablate must be 0 or 1");
      if (v == 1 && !info.ablate_request)
        throw std::runtime_error("ablate needs an engine started with CRUCIBLE_ABLATE_MODE=request");
      r.ablate = (v == 1);
    } else if (k == "top_logprobs") r.top_logprobs = RequestInt(s);
    else if (k == "constraint") r.constraint = ParseConstraintSpec(s);
    else if (k == "constraint_from") {
      r.constraint_from = RequestInt(s);
      if (r.constraint_from < 0)
        throw std::runtime_error("constraint_from needs a constraint and must be inside the prompt");
    } else if (k == "rope") {
      if (s.Str() != "plain") throw std::runtime_error("NemoChonk does not support RoPE scaling");
    } else if (k == "images") {
      auto parsed = nemochonk::ParseImagesArray(s);
      r.images.reserve(parsed.size());
      for (auto& img : parsed)
        r.images.push_back({img.offset, img.height, img.width, std::move(img.digest), std::move(img.path)});
    } else if (!phases.Read(k, s, /*allow_moe_start=*/true)) {
      throw std::runtime_error("unsupported request field" + (ProtocolName(k) ? ": " + k : std::string{}));
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (r.slot_context && r.slot_context != info.context) throw std::runtime_error("slot_context does not match --ctx");
  r.slot_context = info.context;
  // Direct line clients can request a prompt-only pass (DONE without a TOKEN).
  // The Rust scheduler and raw session C API require positive max_tokens.
  if (r.max_tokens < 0 || !RequestFitsContext(r.ids.size(), std::max(1, r.max_tokens), info.context))
    throw std::runtime_error("a nonempty prompt and max_tokens must fit the slot");
  if (r.pause_at >= std::max(1, r.max_tokens)) throw std::runtime_error("pause_at must be positive and below max_tokens");
  if (!fields.contains("default_stop")) r.default_stop = !fields.contains("stop_ids");
  if (r.default_stop && !r.stop_ids.empty()) throw std::runtime_error("default_stop cannot specify stop IDs");
  const int max_spec = info.has_dflash && info.max_spec > 0 ? info.max_spec : nemochonk::kTreeDepth;
  if (r.spec < 0 || r.spec > max_spec)
    throw std::runtime_error("spec must be in [0," + std::to_string(max_spec) + "]");
  draft.spec = std::min(r.spec, 7);
  CheckDecodePolicy(draft);
  r.lookup = draft.lookup;
  r.lookup_min = draft.lookup_min;
  if (r.cache_control != "auto" && r.cache_control != "bypass" && r.cache_control != "refresh")
    throw std::runtime_error("cache_control must be auto, bypass, or refresh");
  if (r.cache_prefix_tokens < 0 || size_t(r.cache_prefix_tokens) > r.ids.size() ||
      r.shared_prefix_tokens < 0 || size_t(r.shared_prefix_tokens) > r.ids.size())
    throw std::runtime_error("cache and shared prefixes must be inside the prompt");
  ValidateCacheBreakpoints(r.cache_breakpoints, r.ids.size());
  const sampling::Options options{r.temperature, r.top_k, r.top_p, r.min_p, r.seed, r.presence_penalty,
                                  r.frequency_penalty, r.repetition_penalty, r.penalty_prompt};
  if (const auto error = options.Error(info.vocab); !error.empty()) throw std::runtime_error(error);
  phases.Apply(r.phases, options, info.vocab, nemochonk::kMaxRouteK, /*allow_multi_tool=*/true,
               /*router_bias=*/info.router_bias);
  if (r.phases.think_moe_start > int64_t(r.ids.size())) throw std::runtime_error("think_moe_start exceeds prompt length");
  if (r.phases.think_moe_end > int64_t(r.ids.size())) throw std::runtime_error("think_moe_end exceeds prompt length");
  if (r.penalty_prompt > int64_t(r.ids.size())) throw std::runtime_error("penalty_prompt exceeds prompt length");
  if (r.top_logprobs < 0 || r.top_logprobs > kMaxTopLogprobs ||
      (r.top_logprobs > 0 && (r.max_tokens != 1 || r.temperature != 0)))
    throw std::runtime_error("top_logprobs must be 0 to 20 and needs max_tokens 1 and temperature 0");
  if (r.top_logprobs > 0 && r.phases.HasSampling())
    throw std::runtime_error("top_logprobs is not supported with phase sampling");
  if (r.top_logprobs > 0 && r.constraint)
    throw std::runtime_error("constraint_scoring: a constrained request has no top_logprobs");
  if (r.constraint_from >= 0 && (!r.constraint || size_t(r.constraint_from) > r.ids.size()))
    throw std::runtime_error("constraint_from needs a constraint and must be inside the prompt");
  if (!r.images.empty()) {
    if (!info.has_vision) throw std::runtime_error("this engine runs without the vision tower; start serve with --vision 1");
    std::vector<nemochonk::ImageInput> imgs;
    imgs.reserve(r.images.size());
    for (const auto& img : r.images) imgs.push_back({img.offset, img.height, img.width, img.digest, img.path});
    nemochonk::ValidateImages(imgs, r.ids);
  }
  return r;
}

struct CommandLine {
  std::string op = "invalid";
  uint64_t id = 0;
  std::vector<uint64_t> ids;
  int every = 0;
  uint32_t target_segments = 0;
  uint64_t fork_from = 0;  // 0: an ordinary open
  std::optional<OpenRequest> request;
};

// fork_children tells an engine to prepare for siblings. This engine can fork any slot, so it only checks the count.
bool ValidOpen(const CommandLine& cmd, std::set<std::string> fields, uint64_t fork_children) {
  const bool from = fields.erase("fork_from"), children = fields.erase("fork_children");
  if (from && (children || !cmd.fork_from || cmd.fork_from == cmd.id)) return false;
  if (children && (fork_children < 1 || fork_children > 15)) return false;
  return cmd.id && fields == std::set<std::string>{"op", "request_id", "request"};
}

// Parse the envelope first. A rejected request must still get the open boundary
// when the request object precedes the op field.
void ParseCommand(std::string_view line, const EngineInfo& info, CommandLine& cmd) try {
  if (line.size() > ServeLineBytes(info.context)) throw std::runtime_error("request exceeds the serve JSON-line limit");
  st::Scanner s(line, "batch-v1", /*recover=*/true);
  std::string_view request;
  uint64_t fork_children = 0;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const auto k = s.Str();
    if (!fields.insert(k).second) throw std::runtime_error("duplicate batch field");
    s.Expect(':');
    if (k == "op") {
      const auto op = s.Str();
      if (!ProtocolName(op)) throw std::runtime_error("invalid operation name");
      cmd.op = op;
    } else if (k == "request_id") cmd.id = s.Uint();
    else if (k == "every") cmd.every = RequestInt(s);
    else if (k == "fork_from") cmd.fork_from = s.Uint();
    else if (k == "fork_children") fork_children = s.Uint();
    else if (k == "target_segments") cmd.target_segments = ParseKvReleaseTarget(s.Uint());
    else if (k == "request_ids") {
      s.Expect('[');
      while (!s.Peek(']')) {
        const auto id = s.Uint();
        if (!id || cmd.ids.size() == kSlots || std::ranges::find(cmd.ids, id) != cmd.ids.end())
          throw std::runtime_error("request_ids needs up to sixteen unique positive IDs");
        cmd.ids.push_back(id);
        s.Separator(']');
      }
      s.Expect(']');
      if (cmd.ids.empty()) throw std::runtime_error("request_ids cannot be empty");
    } else if (k == "request") {
      const auto start = s.pos();
      s.Skip();
      request = line.substr(start, s.pos() - start);
    } else throw std::runtime_error("unknown batch field");
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (cmd.op == "ping" || cmd.op == "shutdown" || cmd.op == "kv_pool_status") {
    if (fields.size() != 1) throw std::runtime_error(cmd.op + " takes no arguments");
  } else if (cmd.op == "kv_pool_release") {
    if (fields != std::set<std::string>{"op", "target_segments"})
      throw std::runtime_error("kv_pool_release takes only target_segments");
  } else if (cmd.op == "open") {
    if (!ValidOpen(cmd, fields, fork_children))
      throw std::runtime_error("open requires a positive request_id and a request, and takes fork_from (another "
                               "request ID) or fork_children (1 to 15)");
    cmd.request = ParseRequest(request, info);
  } else if (cmd.op == "append") {
    // Without a request: decode on to max_tokens. With one: reopen the held slot in place with a longer token list.
    if (!cmd.id || (fields != std::set<std::string>{"op", "request_id"} &&
                    fields != std::set<std::string>{"op", "request_id", "request"}))
      throw std::runtime_error("append requires a positive request_id and takes only a request");
    if (fields.contains("request")) cmd.request = ParseRequest(request, info);
  } else if (cmd.op == "prefill" && !cmd.ids.empty()) {
    if (!cmd.id || cmd.every < 1 || cmd.every > 47 || std::ranges::find(cmd.ids, cmd.id) != cmd.ids.end() ||
        fields != std::set<std::string>{"op", "request_id", "request_ids", "every"})
      throw std::runtime_error("interleaved prefill requires its request ID, other unique decoders, and every in [1,47]");
  } else if (cmd.op == "prefill" || cmd.op == "close" || cmd.op == "spec_step") {
    if (!cmd.id || fields != std::set<std::string>{"op", "request_id"})
      throw std::runtime_error(cmd.op + " requires one positive request_id");
  } else if (cmd.op == "step" || cmd.op == "verify_step" || cmd.op == "prefill_batch") {
    if (fields != std::set<std::string>{"op", "request_ids"})
      throw std::runtime_error(cmd.op + " requires request_ids");
  } else throw std::runtime_error("unsupported batch operation: " + cmd.op);
} catch (const std::runtime_error& e) {
  // Only the parser and explicit engine refusals can reject an open safely.
  throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
}

std::string EventLine(const Event& e, int context) {
  const auto lease = R"(,"request_id":)" + std::to_string(e.request_id) +
                     R"(,"slot_generation":)" + std::to_string(e.slot_generation);
  // Keep this spelling identical to sched/link.rs:plain_token in the Rust host.
  if (e.kind == CRUCIBLE_EVENT_TOKEN) {
    if (e.logprobs.empty())
      return R"({"event":"token")" + lease + R"(,"id":)" + std::to_string(e.token) + "}";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(9) << R"({"event":"token")" << lease << R"(,"id":)" << e.token << R"(,"logprobs":[)";
    for (size_t i = 0; i < e.logprobs.size(); ++i) {
      const double lp = static_cast<double>(e.logprobs[i].logprob);
      const double safe_lp = std::isfinite(lp) ? lp : 0.0;
      if (i) out << ',';
      out << '[' << e.logprobs[i].id << ',' << safe_lp << ']';
    }
    out << "]}";
    return std::move(out).str();
  }
  if (e.kind == CRUCIBLE_EVENT_OPENED)
    return R"({"event":"opened")" + lease + R"(,"slot_context":)" + std::to_string(context) +
           R"(,"cached_tokens":)" + std::to_string(e.cached_tokens) + "}";
  if (e.kind == CRUCIBLE_EVENT_ERROR)
    return R"({"event":"error")" + lease + R"(,"recoverable":true,"error":)" + JsonQuote(e.message) + "}";
  if (e.kind == kEventHeld) return R"({"event":"held")" + lease + "}";
  if (e.kind == kEventPaused)
    return R"({"event":"paused")" + lease + R"(,"reason":)" +
           JsonQuote(e.message.empty() ? std::string("kv_pool_lifo") : e.message) + "}";

  const auto seconds = [](double t) { return std::isfinite(t) && t > 0 ? t : 0.0; };
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(9) << std::boolalpha
      << R"({"event":"done")" << lease << R"(,"finish_reason":)" << (e.stopped ? "\"stop\"" : "\"length\"");
  if (e.pool_limit) out << R"(,"pool_limit":true)";
  out << R"(,"prompt_tokens":)" << e.prompt_tokens << R"(,"completion_tokens":)" << e.completion_tokens
      << R"(,"prefill_seconds":)" << seconds(e.prefill_seconds) << R"(,"decode_seconds":)" << seconds(e.decode_seconds)
      << R"(,"cache_hit":)" << (e.cached_tokens > 0) << R"(,"cached_tokens":)" << e.cached_tokens
      << R"(,"prefill_tokens":)" << e.prompt_tokens - e.cached_tokens << R"(,"cache_bytes":)" << e.cache_bytes
      << R"(,"restore_seconds":)" << seconds(e.restore_seconds) << R"(,"capture_seconds":)" << seconds(e.capture_seconds)
      << R"(,"slot_context":)" << context;
  if (e.has_draft) {
    out << R"(,"draft_proposed":)" << e.draft_proposed << R"(,"draft_accepted":)" << e.draft_accepted
        << R"(,"spec_steps":)" << e.draft_steps;
  }
  if (e.constraint_counts) {
    out << R"(,"constraint":)" << ConstraintCountsJson(*e.constraint_counts);
  }
  out << '}';
  return std::move(out).str();
}

class NemoServe final : public ServeBackend {
 public:
  NemoServe(const Settings& settings, LineSink sink)
      : sink_(std::move(sink)),
        engine_(LoadEngineBackend(settings.load)),
        no_mtp_(settings.load.mtp_window == 0) {
    if (!engine_) throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk engine did not load");
    info_ = engine_->Info();
    if (info_.context != settings.load.context || info_.prefill_rows != kGrid || info_.eos < 0 ||
        info_.eos >= info_.vocab || info_.layers <= 0 || info_.hidden <= 0)
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk engine information");
    session_ = engine_->CreateSession(settings.session);
    if (!session_ || session_->Poisoned()) throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk session did not start");
    const auto si = session_->Info();
    const int full_rows = si.PrefillChunkRows(false);
    if (si.slots != settings.session.slots || si.context != info_.context || si.pass_rows < kGrid ||
        si.pass_rows > (si.slots==1 ? nemochonk::kPromptRows : 2048) || si.pass_rows % kGrid != 0 ||
        full_rows < si.pass_rows || full_rows > nemochonk::kPromptRows || full_rows % kGrid != 0)
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk slot layout");
    layout_ = si;
    sink_(NemoReady(info_, si, !session_->KvPoolStatusJson().empty(), session_->SupportsAppend(),
                    session_->SupportsFork()));
  }

  std::optional<int> Command(std::string_view line) override {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    CommandLine cmd;
    std::optional<size_t> cursor;
    std::optional<int64_t> pass_rows;
    try {
      ParseCommand(line, info_, cmd);
      if (exit_) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "the NemoChonk serve loop has ended");
      CheckSession();
      if (cmd.op == "shutdown") {
        Finish();
        CheckSession();
      } else if (cmd.op == "open") Open(cmd);
      else if (cmd.op == "append") Append(cmd);
      else if (cmd.op == "kv_pool_status") {
        session_->TickMaintenance();
        const std::string status = session_->KvPoolStatusJson();
        if (!status.empty()) {
          sink_(R"({"event":"kv_pool","data":)" + status + "}");
        } else {
          sink_(R"({"event":"kv_pool","data":{"object":"crucible.kv_pool","schema_version":1,"supported":false}})");
        }
      } else if (cmd.op == "kv_pool_release") {
        const std::string reply = session_->KvPoolReleaseJson(cmd.target_segments);
        sink_(R"({"event":"kv_pool_release","data":)" + (reply.empty() ? std::string(kKvPoolReleaseUnsupportedJson) : reply) + "}");
      } else if (cmd.op == "ping") {
        session_->TickMaintenance();
      } else pass_rows = Run(cmd, cursor);
    } catch (const FatalError&) {
      exit_ = 1;
      throw;  // The C layer preserves the device status and ends the loop.
    } catch (const Failure& e) {
      if (e.Status() != CRUCIBLE_E_REFUSED && e.Status() != CRUCIBLE_E_INVALID_ARGUMENT) exit_ = 1;
      Error(cmd, e.what());
    } catch (const std::exception& e) {
      exit_ = 1;  // The engine can throw after it writes to the slot.
      Error(cmd, e.what());
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << R"({"event":"batch_end","op":)" << JsonQuote(cmd.op);
    if (cursor) out << R"(,"cursor":)" << *cursor;
    if (pass_rows) out << R"(,"pass_rows":)" << *pass_rows;
    out << R"(,"engine_s":)" << std::fixed << std::setprecision(6)
        << std::chrono::duration<double>(Clock::now() - start).count() << '}';
    sink_(std::move(out).str());
    if (session_->Poisoned()) exit_ = 1;
    // The C layer treats any returned status as a poisoned loop, including zero.
    if (exit_ && *exit_) return exit_;
    return std::nullopt;
  }

  int Finish() override {
    if (exit_) return *exit_;
    exit_ = 1;
    try {
      if (session_->Poisoned()) return 1;
      for (const auto& [id, slot] : slots_) {
        session_->Close(id);
        CheckSession();
      }
      slots_.clear();
      if (!session_->Poisoned()) session_->Settle();
      if (!session_->Poisoned()) exit_ = 0;
      return *exit_;
    } catch (const FatalError&) {
      throw;
    } catch (const Failure& e) {
      throw ServeEnded(e.Status(), 1, e.what());
    } catch (const std::exception& e) {
      throw ServeEnded(CRUCIBLE_E_ENGINE, 1, e.what());
    }
  }

 private:
  struct Slot {
    uint64_t generation;
    size_t prompt, cursor;
    int limit, generated, spec, mtp;
    std::vector<int> stops;
    int pause_at = 0;
    bool held = false;
    int64_t proposed = 0;
  };

  void Error(const CommandLine& cmd, const std::string& text) {
    const bool recoverable = (cmd.op == "open" || cmd.op == "append") && !exit_ && !session_->Poisoned();
    sink_(R"({"event":"error","error":)" + JsonQuote(text) + R"(,"recoverable":)" + (recoverable ? "true}" : "false}"));
  }

  void CheckSession() const {
    if (session_->Poisoned()) throw Failure(CRUCIBLE_E_POISONED, "the NemoChonk session is poisoned");
  }

  void Open(const CommandLine& cmd) {
    if (slots_.contains(cmd.id)) throw Failure(CRUCIBLE_E_REFUSED, "duplicate active request ID");
    if (slots_.size() == size_t(layout_.slots)) throw Failure(CRUCIBLE_E_REFUSED, "all NemoChonk slots are busy");
    const auto& request = *cmd.request;
    if (request.spec && no_mtp_ && !info_.has_dflash) throw Failure(CRUCIBLE_E_REFUSED, "spec requires MTP");
    const auto events = cmd.fork_from ? session_->OpenFork(cmd.id, request, cmd.fork_from) : session_->Open(cmd.id, request);
    CheckSession();
    if (events.size() != 1 || events.front().request_id != cmd.id)
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk open reply");
    const auto& e = events.front();
    if (e.kind != CRUCIBLE_EVENT_ERROR) {
      if (e.kind != CRUCIBLE_EVENT_OPENED || !e.slot_generation || (e.slot_context && e.slot_context != info_.context) ||
          e.cached_tokens > request.ids.size()) throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk slot lease");
      slots_.emplace(cmd.id, Lease(e, request));
    }
    sink_(EventLine(e, info_.context));
  }

  Slot Lease(const Event& e, const OpenRequest& request) const {
    return {e.slot_generation, request.ids.size(), e.cached_tokens, request.max_tokens, 0,
            std::max(request.spec,request.lookup), request.spec,
            request.default_stop ? std::vector<int>{info_.eos} : request.stop_ids, request.pause_at};
  }

  // Every refusal leaves the held slot as it was, so the server can close it and send the request again as an open.
  void Append(const CommandLine& cmd) {
    const auto it = slots_.find(cmd.id);
    if (it == slots_.end()) throw Failure(CRUCIBLE_E_REFUSED, "no active request with that ID");
    auto& slot = it->second;
    if (!slot.held) throw Failure(CRUCIBLE_E_REFUSED, "append needs a held request");
    if (!cmd.request) {
      session_->ReleaseHold(cmd.id);
      CheckSession();
      slot.held = false;
      slot.pause_at = 0;
      return;
    }
    if (cmd.request->spec && no_mtp_ && !info_.has_dflash) throw Failure(CRUCIBLE_E_REFUSED, "spec requires MTP");
    const auto events = session_->AppendTokens(cmd.id, *cmd.request);
    CheckSession();
    if (events.size() != 1 || events.front().kind != CRUCIBLE_EVENT_OPENED || events.front().request_id != cmd.id ||
        events.front().slot_generation != slot.generation || events.front().cached_tokens >= cmd.request->ids.size() ||
        events.front().cached_tokens + 1 != slot.prompt + size_t(slot.generated))
      throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk append reply");
    slot = Lease(events.front(), *cmd.request);
    sink_(EventLine(events.front(), info_.context));
  }

  bool HasActiveDecoder(uint64_t exclude_id) const {
    for (const auto& [id, slot] : slots_) {
      if (id != exclude_id && slot.generated > 0) return true;
    }
    return false;
  }

  Slot& Active(uint64_t id, bool prefill) {
    auto it = slots_.find(id);
    if (it == slots_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "no active request with that ID");
    if (it->second.held) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "the request is held; send append or close");
    if (prefill != (it->second.generated == 0))
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "wrong operation for the current request phase");
    return it->second;
  }

  // Validate every selected lease before publishing any token. Events from different slots may interleave.
  int64_t Publish(const std::vector<uint64_t>& ids, const Events& events, bool speculative) {
    CheckSession();
    struct Output {
      int count = 0;
      int64_t proposed = 0;
      bool stopped = false, done = false, error = false, paused = false, held = false, pool_limit = false;
    };
    std::map<uint64_t, Output> outputs;
    std::set<uint64_t> extra_paused;
    for (auto id : ids) outputs.emplace(id, Output{});
    for (const auto& e : events) {
      auto it = outputs.find(e.request_id);
      if (it == outputs.end()) {
        // LIFO preemption can pause an active peer slot that was not in this command's selected ids.
        if (e.kind == kEventPaused && slots_.contains(e.request_id) &&
            e.slot_generation == slots_.at(e.request_id).generation && extra_paused.insert(e.request_id).second) {
          continue;
        }
        throw Failure(CRUCIBLE_E_ENGINE, "unselected NemoChonk request");
      }
      auto& out = it->second;
      const auto& slot = slots_.at(e.request_id);
      if (e.slot_generation != slot.generation || out.done || out.error || out.paused ||
          (out.held && e.kind != kEventPaused))
        throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk sequence event");
      if (e.kind == CRUCIBLE_EVENT_TOKEN) {
        if (out.stopped || e.token < 0 || e.token >= info_.vocab || out.count >= (speculative ? 1 + slot.spec : 1) ||
            slot.generated + out.count >= (slot.pause_at ? slot.pause_at : slot.limit))
          throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk token event");
        out.proposed = e.draft_proposed;
        ++out.count;
        out.stopped = std::ranges::find(slot.stops, e.token) != slot.stops.end();
      } else if (e.kind == CRUCIBLE_EVENT_DONE) {
        if (e.stopped != out.stopped || e.prompt_tokens != slot.prompt ||
            e.completion_tokens != uint64_t(slot.generated + out.count) || e.cached_tokens > slot.prompt ||
            (e.slot_context && e.slot_context != info_.context))
          throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk completion");
        out.done = true;
        out.pool_limit = e.pool_limit;
      } else if (e.kind == CRUCIBLE_EVENT_ERROR) {
        out.error = true;
      } else if (e.kind == kEventHeld) {
        out.held = true;
      } else if (e.kind == kEventPaused) {
        out.paused = true;
      } else throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk output span");
    }
    int64_t rows = 0;
    for (const auto& [id, out] : outputs) {
      auto& slot = slots_.at(id);
      if (speculative && out.count) {
        // Each token carries the cumulative proposal count, including rejected drafts. Count its delta once per lease.
        const int remaining = (slot.pause_at ? slot.pause_at : slot.limit) - slot.generated - 1;
        const int max_dflash = info_.max_spec > 0 ? info_.max_spec : nemochonk::kTreeDepth;
        const int tree = info_.has_dflash ? (remaining > 0 ? 1 + std::min(slot.mtp, max_dflash) : 1)
                                          : nemochonk::TreeRows(std::min(slot.mtp, remaining));
        const int proposals = std::max(std::min(slot.spec, remaining), tree - 1);
        if (out.proposed < slot.proposed + out.count - 1 || out.proposed > slot.proposed + proposals)
          throw Failure(CRUCIBLE_E_ENGINE, "invalid NemoChonk draft count");
        rows += 1 + out.proposed - slot.proposed;
        slot.proposed = out.proposed;
      }
      slot.generated += out.count;
      const bool expect_done = out.stopped || slot.generated == slot.limit || out.pool_limit;
      const bool expect_held = slot.pause_at && slot.generated == slot.pause_at && !expect_done;
      if (!out.error && !out.paused &&
          ((!out.count && slot.limit) || out.done != expect_done || out.held != expect_held))
        throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk omitted a token or completion");
      slot.held = out.held;
      if (out.done || out.error || out.paused) slots_.erase(id);  // The session already freed this request.
    }
    for (uint64_t pid : extra_paused) slots_.erase(pid);
    for (const auto& event : events) sink_(EventLine(event, info_.context));
    return rows;
  }

  std::optional<int64_t> Run(const CommandLine& cmd, std::optional<size_t>& cursor) {
    if (cmd.op == "close") {
      if (!slots_.contains(cmd.id)) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "no active request with that ID");
      session_->Close(cmd.id);
      CheckSession();
      slots_.erase(cmd.id);
      return std::nullopt;
    }
    if (cmd.op == "spec_step") {
      Active(cmd.id, false);
      return Publish({cmd.id}, session_->SpecStep(cmd.id), true);
    }
    // Validate all inputs before any slot can advance. A prefill_batch has no per-slot cursors,
    // so every selected prompt must finish in this call.
    size_t rows = 0;
    for (auto id : cmd.ids) {
      const auto& slot = Active(id, cmd.op == "prefill_batch");
      rows += slot.prompt - slot.cursor;
    }
    if (cmd.op == "prefill_batch") {
      if (rows > size_t(layout_.pass_rows)) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "prefill_batch exceeds the pass row limit");
      Publish(cmd.ids, session_->PrefillBatch(cmd.ids), false);
    } else if (cmd.op == "step") Publish(cmd.ids, session_->Step(cmd.ids), false);
    else if (cmd.op == "verify_step") return Publish(cmd.ids, session_->VerifyStep(cmd.ids), true);
    else {
      const auto& pre_slot = Active(cmd.id, true);
      const bool contended = !cmd.ids.empty() || HasActiveDecoder(cmd.id);
      const size_t chunk_rows = layout_.PrefillChunkRows(contended, !cmd.ids.empty());
      const bool partial = pre_slot.prompt - pre_slot.cursor > chunk_rows;
      PartCallback part;
      std::vector<uint64_t> live_decoders = cmd.ids;
      if (!cmd.ids.empty()) part = [&](const Events& events) {
        const auto verified = Publish(live_decoders, events, true);
        sink_(R"({"event":"batch_part","op":"verify_step","pass_rows":)" + std::to_string(verified) + "}");
        std::erase_if(live_decoders, [&](uint64_t did) {
          const auto it = slots_.find(did);
          return it == slots_.end() || it->second.held;
        });
      };
      const auto events = session_->Prefill(cmd.id, cmd.ids, cmd.every, part);
      CheckSession();
      // Re-lookup slot after Prefill: an interleaved decode pass may have LIFO-paused and erased cmd.id (C1).
      auto it = slots_.find(cmd.id);
      if (it == slots_.end()) return std::nullopt;
      auto& slot = it->second;
      if (events.empty()) {
        if (!partial) throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk omitted a token or completion");
        slot.cursor += chunk_rows;
        cursor = slot.cursor;
        return std::nullopt;
      }
      const bool error = events.front().kind == CRUCIBLE_EVENT_ERROR;
      if (partial && !error) throw Failure(CRUCIBLE_E_ENGINE, "NemoChonk emitted before prefill completed");
      const auto end = slot.prompt;
      Publish({cmd.id}, events, false);
      if (!error) cursor = end;
    }
    return std::nullopt;
  }

  LineSink sink_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  EngineInfo info_;
  SessionInfo layout_;
  bool no_mtp_;
  std::map<uint64_t, Slot> slots_;
  std::optional<int> exit_;
};
}  // namespace

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  if (!sink) throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "missing NemoChonk line sink");
  Settings settings;
  try {
    settings = ParseArgs(config);
  } catch (const std::runtime_error& e) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, e.what());
  }
  try {
    return std::make_unique<NemoServe>(settings, sink);
  } catch (const FatalError&) {
    throw;
  } catch (const AdmissionRefused& e) {
    sink(R"({"event":"admission_refused","error":)" + JsonQuote(e.what()) + "}");
    throw ServeEnded(CRUCIBLE_E_REFUSED, 4, e.what());
  } catch (const Failure& e) {
    if (e.Status() == CRUCIBLE_E_REFUSED) {
      sink(R"({"event":"admission_refused","error":)" + JsonQuote(e.what()) + "}");
      throw ServeEnded(e.Status(), 4, e.what());
    }
    const bool option = e.Status() == CRUCIBLE_E_INVALID_ARGUMENT || e.Status() == CRUCIBLE_E_CONFIG;
    throw ServeEnded(e.Status(), option ? 2 : 1, e.what());
  } catch (const std::bad_alloc&) {
    throw ServeEnded(CRUCIBLE_E_OUT_OF_MEMORY, 1, "NemoChonk startup ran out of memory");
  } catch (const std::exception& e) {
    throw ServeEnded(CRUCIBLE_E_ENGINE, 1, e.what());
  }
}
}  // namespace crucible::ffi
