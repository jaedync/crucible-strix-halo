// Pure-host GLM-5.3-Flash (glm5_next) backend skeleton for the Crucible C ABI (backend.h / crucible_plugin_v1.h).
// Validates config.json fail-closed through LoadGlm5NextConfig and serves the batch-v1 plugin handshake
// (ready, ping, open/close validation, shutdown) so libcrucible_glm5next_host.so can be verified end-to-end
// via dlopen on CPU-only hosts prior to Phase 1B gfx1151 HIP kernel integration.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/glm5next/arena_plan.h"
#include "../model/glm5next/config.h"
#include "../model/glm5next/geometry.h"
#include "backend.h"

namespace crucible::ffi::glm5next {

inline constexpr int kGlm5NextMaxServeStreams = 8;
inline constexpr int kGlm5NextMaxPrefillRows = 4096;
inline constexpr int kGlm5NextServeLineBytes = 16 * 1024 * 1024;

inline std::string JsonQuote(std::string_view value) {
  std::string out = "\"";
  out.reserve(value.size() + 2);
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += char(c);
    }
  }
  out += '"';
  return out;
}

inline int ParseStrictIntArg(std::string_view sv, int min_v, int max_v, const char* flag_name) {
  if (sv.empty()) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("glm5next serve: empty value for ") + flag_name);
  }
  int value = 0;
  const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || value < min_v || value > max_v) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     std::string("glm5next serve: invalid ") + flag_name + " value (expected " +
                         std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
  }
  return value;
}

inline crucible::glm5next::Glm5NextConfig LoadValidatedConfig(const std::string& dir) {
  if (!crucible::glm5next::IsGlm5NextCheckpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "glm5next plugin: checkpoint is not model_type \"glm5_next\": " + dir);
  }
  try {
    return crucible::glm5next::LoadGlm5NextConfig(dir);
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
}

class Glm5NextHostSession final : public SessionBackend {
 public:
  Glm5NextHostSession(const crucible::glm5next::Glm5NextConfig& cfg, int slots, int context)
      : cfg_(cfg), info_{slots, context, 1} {
    if (slots <= 0 || slots > kGlm5NextMaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slots must be in 1..8");
    }
    if (context <= 0 || context > cfg.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: context out of range");
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next session: session is poisoned");
    if (int(active_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next session: all slots are busy");
    }
    if (active_.count(id) != 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: duplicate request id");
    }
    const int slot_ctx = request.slot_context > 0 ? request.slot_context : info_.context;
    if (slot_ctx <= 0 || slot_ctx > info_.context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slot_context out of range");
    }
    if (request.ids.empty() || request.max_tokens <= 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt ids and max_tokens must be positive");
    }
    if (int64_t(request.ids.size()) + int64_t(request.max_tokens) - 1 > int64_t(slot_ctx)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt + max_tokens exceeds slot_context");
    }
    for (int tok : request.ids) {
      if (tok < 0 || tok >= cfg_.geom.vocab_size) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: token id out of vocab range");
      }
    }
    const uint64_t gen = ++next_gen_;
    active_[id] = ActiveSlot{gen, slot_ctx};
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) override {
    if (active_.count(id) == 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: unknown request id");
    }
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host skeleton: GPU forward kernels land in Phase 1B (libcrucible_glm5next.so)");
  }

  Events Step(const std::vector<uint64_t>&) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host skeleton: GPU decode kernels land in Phase 1B (libcrucible_glm5next.so)");
  }

  Events VerifyStep(const std::vector<uint64_t>&) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host skeleton: GPU verify kernels land in Phase 1B (libcrucible_glm5next.so)");
  }

  Events SpecStep(uint64_t) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host skeleton: GPU speculative kernels land in Phase 1B (libcrucible_glm5next.so)");
  }

  void Settle() override {}

  void Close(uint64_t id) override { active_.erase(id); }

 private:
  struct ActiveSlot {
    uint64_t generation = 0;
    int slot_context = 0;
  };

  crucible::glm5next::Glm5NextConfig cfg_;
  SessionInfo info_;
  bool poisoned_ = false;
  uint64_t next_gen_ = 0;
  std::map<uint64_t, ActiveSlot> active_;
};

class Glm5NextHostEngine final : public EngineBackend {
 public:
  explicit Glm5NextHostEngine(const LoadConfig& config) : cfg_(LoadValidatedConfig(config.checkpoint)) {
    const int ctx = config.context > 0 ? config.context : cfg_.geom.max_position_embeddings;
    if (ctx <= 0 || ctx > cfg_.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_CONFIG, "glm5next plugin: requested context exceeds max_position_embeddings");
    }
    const int prefill = config.prefill_rows > 0 ? config.prefill_rows : 512;
    info_.vocab = cfg_.geom.vocab_size;
    info_.context = ctx;
    info_.prefill_rows = prefill;
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<Glm5NextHostSession>(cfg_, config.slots, info_.context);
  }

  void CopyLogits(int, int, float*) override {
    throw Failure(CRUCIBLE_E_REFUSED, "glm5next host skeleton: no logits produced in Phase 1A");
  }

  int LogitRows() const override { return 0; }

 private:
  crucible::glm5next::Glm5NextConfig cfg_;
  EngineInfo info_;
};

class Glm5NextHostServe final : public ServeBackend {
 public:
  Glm5NextHostServe(const ServeConfig& config, LineSink sink) : sink_(std::move(sink)) {
    try {
      cfg_ = LoadValidatedConfig(config.checkpoint);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 1, f.what());
    }

    int ctx = std::min(262144, cfg_.geom.max_position_embeddings);
    int streams = 1;
    int short_streams = 0;
    int short_ctx = 0;
    int prefill_rows = 512;

    for (size_t i = 0; i < config.args.size(); ++i) {
      const std::string& a = config.args[i];
      auto need_val = [&](const char* flag) -> std::string_view {
        if (i + 1 >= config.args.size()) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("glm5next serve: missing value for ") + flag);
        }
        return config.args[++i];
      };
      if (a == "--ctx") {
        ctx = ParseStrictIntArg(need_val("--ctx"), 1, cfg_.geom.max_position_embeddings, "--ctx");
      } else if (a == "--streams") {
        streams = ParseStrictIntArg(need_val("--streams"), 1, kGlm5NextMaxServeStreams, "--streams");
      } else if (a == "--short-streams") {
        short_streams = ParseStrictIntArg(need_val("--short-streams"), 0, kGlm5NextMaxServeStreams, "--short-streams");
      } else if (a == "--short-ctx") {
        short_ctx = ParseStrictIntArg(need_val("--short-ctx"), 1, cfg_.geom.max_position_embeddings, "--short-ctx");
      } else if (a == "--prefill") {
        prefill_rows = ParseStrictIntArg(need_val("--prefill"), 1, kGlm5NextMaxPrefillRows, "--prefill");
      } else if (a == "--vision") {
        (void)ParseStrictIntArg(need_val("--vision"), 0, 1, "--vision");
      } else if (a == "--session-replay") {
        (void)ParseStrictIntArg(need_val("--session-replay"), 0, 1, "--session-replay");
      } else if (a == "--conversation-cache-mib" || a == "--host-reserve-mib" || a == "--mtp-window" ||
                 a == "--state-dir" || a == "--fit") {
        (void)need_val(a.c_str());
      } else if (a == "--batched" || a == "--no-mtp") {
        continue;
      } else {
        throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: unsupported flag " + a);
      }
    }

    if (short_streams >= streams && short_streams > 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-streams must be < --streams");
    }
    if (short_ctx > 0 && short_streams == 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-ctx requires --short-streams > 0");
    }
    if (short_streams > 0 && (short_ctx <= 0 || short_ctx >= ctx)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-ctx must be in 1..ctx-1");
    }

    std::string slot_ctxs = "[";
    const int full_streams = streams - short_streams;
    for (int i = 0; i < streams; ++i) {
      if (i > 0) slot_ctxs += ',';
      slot_ctxs += std::to_string(i < full_streams ? ctx : short_ctx);
    }
    slot_ctxs += ']';

    const auto slot_bytes = crucible::glm5next::PlanGlm5NextSlotBytes(cfg_, ctx).TotalBytes();
    const int primary_eos = cfg_.PrimaryEos();
    const std::string ready =
        std::string(R"({"event":"ready","protocol":"batch-v1","family":"glm5next","vocab":)") +
        std::to_string(cfg_.geom.vocab_size) + R"(,"context":)" + std::to_string(ctx) + R"(,"eos":)" +
        std::to_string(primary_eos) + R"(,"layers":)" + std::to_string(cfg_.geom.num_hidden_layers) +
        R"(,"streams":)" + std::to_string(streams) + R"(,"prefill_rows":)" + std::to_string(prefill_rows) +
        R"(,"slot_contexts":)" + slot_ctxs + R"(,"slot_bytes":)" + std::to_string(slot_bytes) +
        R"(,"has_vision":)" + (cfg_.has_vision ? "true" : "false") +
        R"(,"ping":true,"cache_tail":false,"line_bytes":)" + std::to_string(kGlm5NextServeLineBytes) +
        R"(,"model":{"arch":"glm5_next","vocab":)" + std::to_string(cfg_.geom.vocab_size) + R"(,"eos":)" +
        std::to_string(primary_eos) + R"(,"layers":)" + std::to_string(cfg_.geom.num_hidden_layers) +
        R"(,"hidden":)" + std::to_string(cfg_.geom.hidden_size) + "}}";
    Emit(ready);
  }

  std::optional<int> Command(std::string_view line) override {
    if (finished_) return 0;
    std::string op;
    try {
      st::Scanner s(line, "command", /*recover=*/true);
      s.Expect('{');
      while (!s.Peek('}')) {
        const std::string key = s.Str();
        s.Expect(':');
        if (key == "op") {
          op = s.Str();
        } else {
          s.Skip();
        }
        s.Separator('}');
      }
      s.Expect('}');
      s.Finish();
    } catch (const std::exception& e) {
      Emit(std::string(R"({"event":"error","recoverable":true,"message":)") + JsonQuote(e.what()) + "}");
      Emit(R"({"event":"batch_end","op":"invalid"})");
      return std::nullopt;
    }

    if (op == "ping") {
      Emit(R"({"event":"batch_end","op":"ping"})");
      return std::nullopt;
    }
    if (op == "shutdown") {
      finished_ = true;
      Emit(R"({"event":"batch_end","op":"shutdown"})");
      return std::nullopt;
    }
    Emit(std::string(R"({"event":"error","recoverable":true,"message":)") +
         JsonQuote("glm5next host skeleton: op '" + op + "' requires Phase 1B GPU plugin") + "}");
    Emit(std::string(R"({"event":"batch_end","op":)") + JsonQuote(op) + "}");
    return std::nullopt;
  }

  int Finish() override {
    finished_ = true;
    return 0;
  }

 private:
  void Emit(std::string_view line) {
    if (sink_) sink_(line);
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  LineSink sink_;
  bool finished_ = false;
};

}  // namespace crucible::ffi::glm5next
