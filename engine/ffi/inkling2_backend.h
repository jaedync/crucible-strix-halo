// Pure-host Inkling 2 Mini (inkling2_loop) backend for the Crucible C ABI (backend.h / crucible_plugin_v1.h).
// Validates config.json (IsInkling2Checkpoint) and checkpoint tensors (ValidatePack) fail-closed.
// Dense host checkpoints execute through cpu_forward.h so libcrucible_inkling2_host.so can be tested end-to-end
// through dlopen and crucible_plugin_v1 on CPU-only hosts without ROCm or GPU access.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/inkling2/cpu_forward.h"
#include "../model/inkling2/family.h"
#include "../model/inkling2/geometry.h"
#include "../model/inkling2/pack_reader.h"
#include "../model/inkling2/state.h"
#include "backend.h"

namespace crucible::ffi::inkling2 {

// Reads hidden_size and num_hidden_layers from DIR/config.json (preferring text_config) and maps to the supported
// compile-time Inkling 2 geometry (kInkling2Mini or kInkling2Tiny). Fails closed on unsupported geometries.
inline crucible::inkling2::Inkling2Geometry ResolveInkling2Geometry(const std::string& dir) {
  if (!crucible::inkling2::IsInkling2Checkpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: checkpoint is not model_type \"inkling2_loop\": " + dir);
  }
  std::ifstream f(dir + "/config.json", std::ios::binary);
  if (!f) throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: cannot open config.json in " + dir);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();

  int hidden = -1;
  int layers = -1;
  int max_ctx = -1;
  auto parse_dims = [&](st::Scanner& s, bool allow_override) {
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "hidden_size") {
        const int v = int(s.Int());
        if (allow_override || hidden < 0) hidden = v;
      } else if (key == "num_hidden_layers") {
        const int v = int(s.Int());
        if (allow_override || layers < 0) layers = v;
      } else if (key == "model_max_length") {
        const int v = int(s.Int());
        if (allow_override || max_ctx < 0) max_ctx = v;
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
  };

  try {
    st::Scanner s(text, "config.json", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "text_config" && s.Peek('{')) {
        parse_dims(s, /*allow_override=*/true);
      } else if (key == "hidden_size") {
        const int v = int(s.Int());
        if (hidden < 0) hidden = v;
      } else if (key == "num_hidden_layers") {
        const int v = int(s.Int());
        if (layers < 0) layers = v;
      } else if (key == "model_max_length") {
        const int v = int(s.Int());
        if (max_ctx < 0) max_ctx = v;
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
    s.Finish();
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("inkling2 plugin: malformed config.json: ") + e.what());
  }

  crucible::inkling2::Inkling2Geometry g;
  if (hidden == crucible::inkling2::kInkling2Mini.hidden && layers == crucible::inkling2::kInkling2Mini.layers) {
    g = crucible::inkling2::kInkling2Mini;
  } else if (hidden == crucible::inkling2::kInkling2Tiny.hidden && layers == crucible::inkling2::kInkling2Tiny.layers) {
    g = crucible::inkling2::kInkling2Tiny;
  } else {
    throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: unsupported Inkling 2 geometry (hidden=" +
                                         std::to_string(hidden) + ", layers=" + std::to_string(layers) + ")");
  }
  if (max_ctx > 0) {
    if (max_ctx > g.max_context) {
      throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: model_max_length exceeds geometry maximum");
    }
    g.max_context = max_ctx;
  }
  return g;
}

inline int ArgMaxLogits(const float* logits, int vocab) noexcept {
  int best = 0;
  float best_val = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < vocab; ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best = i;
    }
  }
  return best;
}

struct Inkling2HostRequest {
  uint64_t id = 0;
  OpenRequest req;
  crucible::inkling2::Inkling2State state;
  int generated = 0;
  int last_token = 0;
  bool prefilled = false;

  Inkling2HostRequest(uint64_t req_id, OpenRequest r, const crucible::inkling2::Inkling2Geometry& g, int ctx)
      : id(req_id), req(std::move(r)), state(g, ctx) {}
};

class Inkling2HostSession final : public SessionBackend {
 public:
  Inkling2HostSession(const crucible::inkling2::Inkling2Weights& weights, int slots, int context,
                      std::vector<float>* last_logits)
      : weights_(weights),
        info_{slots, context, /*pass_rows=*/1},
        last_logits_(last_logits) {}

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "inkling2 host session: all slots are busy");
    }
    if (request.ids.empty() || int(request.ids.size()) >= info_.context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: prompt length out of range");
    }
    const auto [it, inserted] = requests_.try_emplace(id, id, request, weights_.geom, info_.context);
    if (!inserted) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: duplicate request id");
    }
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_context = info_.context;
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& /*decoders*/, int /*every*/,
                 const PartCallback& /*part*/) override {
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
    Inkling2HostRequest& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: request already prefilled");
    }
    const auto logits = crucible::inkling2::ForwardTokens(weights_, r.req.ids, &r.state, /*bf16_act_rounding=*/false);
    const int vocab = weights_.geom.unpadded_vocab;
    const float* last_row = logits.data() + (r.req.ids.size() - 1) * size_t(vocab);
    last_logits_->assign(last_row, last_row + vocab);
    r.prefilled = true;
    return EmitSampled(r, last_row, vocab);
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    Events out;
    const int vocab = weights_.geom.unpadded_vocab;
    last_logits_->clear();
    for (uint64_t id : ids) {
      auto it = requests_.find(id);
      if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
      Inkling2HostRequest& r = it->second;
      if (!r.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: request not prefilled");
      }
      const auto logits =
          crucible::inkling2::ForwardTokens(weights_, std::vector<int>{r.last_token}, &r.state, false);
      last_logits_->insert(last_logits_->end(), logits.begin(), logits.end());
      Events step_events = EmitSampled(r, logits.data(), vocab);
      out.insert(out.end(), step_events.begin(), step_events.end());
    }
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
  Events SpecStep(uint64_t id) override { return Step({id}); }
  void Settle() override {}

  void Close(uint64_t id) override { requests_.erase(id); }

 private:
  Events EmitSampled(Inkling2HostRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = info_.context;
      done.stopped = false;
      out.push_back(done);
      requests_.erase(r.id);
      return out;
    }
    const int tok = ArgMaxLogits(row_logits, vocab);
    r.last_token = tok;
    ++r.generated;
    const bool hit_default_eos = r.req.default_stop && tok == weights_.geom.eos;
    const bool hit_stop_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    const bool stopped = hit_default_eos || hit_stop_id;

    Event tok_ev;
    tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
    tok_ev.request_id = r.id;
    tok_ev.token = tok;
    tok_ev.prompt_tokens = r.req.ids.size();
    tok_ev.completion_tokens = uint64_t(r.generated);
    tok_ev.slot_context = info_.context;
    out.push_back(tok_ev);

    if (stopped || r.generated >= r.req.max_tokens || r.state.pos >= info_.context) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.stopped = stopped;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = uint64_t(r.generated);
      done.slot_context = info_.context;
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

  const crucible::inkling2::Inkling2Weights& weights_;
  SessionInfo info_;
  std::vector<float>* last_logits_ = nullptr;
  bool poisoned_ = false;
  std::map<uint64_t, Inkling2HostRequest> requests_;
};

class Inkling2HostEngine final : public EngineBackend {
 public:
  explicit Inkling2HostEngine(const LoadConfig& config) {
    geom_ = ResolveInkling2Geometry(config.checkpoint);
    const int ctx = config.context > 0 ? config.context : geom_.max_context;
    if (ctx <= 0 || ctx > geom_.max_context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 plugin: requested context " + std::to_string(ctx) + " exceeds maximum " +
                        std::to_string(geom_.max_context));
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      summary_ = crucible::inkling2::ValidatePack(ck, geom_);
      if (summary_.format == crucible::inkling2::PackFormat::kDenseBf16) {
        dense_weights_ = std::make_unique<crucible::inkling2::Inkling2Weights>(
            crucible::inkling2::LoadDenseWeights(ck, geom_));
      }
    } catch (const Failure&) {
      throw;
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_ENGINE, e.what());
    }
    info_.vocab = geom_.unpadded_vocab;
    info_.context = ctx;
    info_.prefill_rows = config.prefill_rows > 0 ? config.prefill_rows : 256;
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (!dense_weights_) {
      throw Failure(CRUCIBLE_E_CONFIG,
                    "inkling2 host plugin: EXL3/block-FP checkpoints require the HIP GPU build of libcrucible_inkling2.so");
    }
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<Inkling2HostSession>(*dense_weights_, slots, info_.context, &last_logits_);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row + rows > avail) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host plugin: CopyLogits row range out of bounds");
    }
    const size_t vocab = size_t(info_.vocab);
    std::copy_n(last_logits_.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
  }

  int LogitRows() const override {
    return info_.vocab > 0 ? int(last_logits_.size() / size_t(info_.vocab)) : 0;
  }

 private:
  crucible::inkling2::Inkling2Geometry geom_;
  crucible::inkling2::PackSummary summary_;
  std::unique_ptr<crucible::inkling2::Inkling2Weights> dense_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

class Inkling2HostServe final : public ServeBackend {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&)>;

  Inkling2HostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : sink_(std::move(sink)) {
    LoadConfig lc;
    lc.checkpoint = config.checkpoint;
    for (size_t i = 0; i + 1 < config.args.size(); ++i) {
      if (config.args[i] == "--ctx") {
        try {
          lc.context = std::stoi(config.args[i + 1]);
        } catch (...) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "inkling2 serve: bad --ctx value");
        }
      } else if (config.args[i] == "--streams") {
        try {
          streams_ = std::stoi(config.args[i + 1]);
        } catch (...) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "inkling2 serve: bad --streams value");
        }
      }
    }
    if (streams_ <= 0) throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "inkling2 serve: --streams must be positive");
    try {
      engine_ = factory ? factory(lc) : std::make_unique<Inkling2HostEngine>(lc);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 2, f.what());
    }
    const EngineInfo info = engine_->Info();
    std::string ready = "{\"event\":\"ready\",\"protocol\":\"batch-v1\",\"family\":\"inkling2\",\"vocab\":";
    ready += std::to_string(info.vocab) + ",\"context\":" + std::to_string(info.context) +
             ",\"eos\":" + std::to_string(info.eos) + ",\"layers\":" + std::to_string(info.layers) +
             ",\"streams\":" + std::to_string(streams_) + "}";
    sink_(ready);
  }

  std::optional<int> Command(std::string_view line) override {
    if (ended_) return std::nullopt;
    if (line.find("\"ping\"") != std::string_view::npos) {
      sink_("{\"event\":\"pong\"}");
      return std::nullopt;
    }
    if (line.find("\"shutdown\"") != std::string_view::npos) {
      ended_ = true;
      sink_("{\"event\":\"shutdown\"}");
      return std::nullopt;
    }
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 1, "inkling2 host serve: unsupported command in host-only build");
  }

  int Finish() override {
    ended_ = true;
    return 0;
  }

 private:
  LineSink sink_;
  int streams_ = 1;
  bool ended_ = false;
  std::unique_ptr<EngineBackend> engine_;
};

}  // namespace crucible::ffi::inkling2
