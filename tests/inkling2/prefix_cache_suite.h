// Multi-turn prefix cache scenarios for the host and GPU Inkling 2 backends. Each scenario serves a turn from the cache
// and again with cache_control "bypass", then compares every published logit row of the two runs.
#pragma once

#include "../../engine/ffi/backend.h"
#include "../../engine/ffi/crucible_c_api.h"
#include "../../engine/model/inkling2/dflash_pack.h"
#include "synthetic_checkpoint.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace inkling2_test {

using crucible::ffi::EngineBackend;
using crucible::ffi::Event;
using crucible::ffi::Events;
using crucible::ffi::LoadConfig;
using crucible::ffi::OpenRequest;
using crucible::ffi::SessionBackend;
using crucible::ffi::SessionConfig;

inline int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++inkling2_test::g_failures;                                         \
    }                                                                      \
  } while (0)

// kInkling2TinyDFlash with the wave32 head width that the GPU kernels need.
inline constexpr Inkling2DFlashGeometry kSuiteDFlash = [] {
  auto g = kInkling2TinyDFlash;
  g.head_dim = 32;
  return g;
}();

inline void WriteSyntheticTinyDFlash(const fs::path& dir) {
  fs::create_directories(dir);
  const auto& g = kSuiteDFlash;
  std::ofstream(dir / "config.json") << R"({"architectures":["DFlash2DraftModel"],"attention_bias":false,
    "dflash_config":{"block_size":4,"conv_group_size":4,"conv_kernel_size":2,"final_logit_softcapping":30.0,
    "mask_token_id":39,"selector_rank":8,"selector_softcap_mode":"after_correction","selector_top_k":4,
    "target_layer_ids":[2,6,10,16]},"head_dim":32,"hidden_act":"silu","hidden_size":32,"intermediate_size":48,
    "is_causal":false,"layer_types":["sliding_attention","sliding_attention"],"max_position_embeddings":64,
    "num_attention_heads":4,"num_hidden_layers":2,"num_key_value_heads":2,"num_target_layers":16,
    "rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"sliding_window":6,
    "tie_word_embeddings":false,"use_sliding_window":true,"vocab_size":48})";
  std::string header = "{";
  std::vector<uint8_t> data;
  uint32_t seed = 4001;
  for (const auto& spec : DFlashTensorManifest(g)) {
    const std::vector<int64_t> shape(spec.shape.begin(), spec.shape.end());
    const bool norm = spec.name.find("norm") != std::string::npos;
    const auto blob = norm ? MakeConstBf16(shape, 1.0f) : MakeBf16Blob(shape, seed += 17, 0.2f);
    if (header.size() > 1) header += ",";
    header += "\"" + spec.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) header += (i ? "," : "") + std::to_string(shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(data.size()) + ",";
    data.insert(data.end(), blob.bytes.begin(), blob.bytes.end());
    header += std::to_string(data.size()) + "]}";
  }
  header += "}";
  std::ofstream f(dir / "model.safetensors", std::ios::binary);
  const uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(header.data(), std::streamsize(header.size()));
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

enum class Draft { kNone, kMtp, kLinear, kTree };

// The largest differences of a comparison.
struct Spread {
  float prefill = 0.0f;
  float decode = 0.0f;
};

struct SuiteConfig {
  std::string tag;
  std::string checkpoint;
  std::string draft_dir;
  Draft draft = Draft::kNone;
  bool exact = true;  // Compare bit for bit. Otherwise use tolerance.
  float tolerance = 0.0f;
  Spread* spread = nullptr;  // Fast mode: collect the differences here in place of the tolerance. The caller checks them.
  int context = 64;
  int prefill_rows = -1;  // -1: the engine default.
  int spec = 0;
  std::function<std::unique_ptr<EngineBackend>(const LoadConfig&, const std::string& draft_dir, bool tree)> make;
};

struct Reply {
  uint64_t cached = 0;
  std::vector<int> tokens;
  std::map<uint64_t, std::vector<float>> logits;  // By the number of generated tokens after the pass.
  Event done;
  bool finished = false;
};

// The larger value. NaN is larger than each number, which std::max does not guarantee.
inline float Worse(float a, float b) { return std::isnan(a) || a >= b ? a : b; }

inline float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.empty() || a.size() != b.size()) return std::numeric_limits<float>::infinity();
  float worst = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    worst = Worse(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

class Suite {
 public:
  Suite(SuiteConfig config, int slots, int cache_mib) : config_(std::move(config)) {
    LoadConfig load;
    load.checkpoint = config_.checkpoint;
    load.context = config_.context;
    load.prefill_rows = config_.prefill_rows;
    engine_ = config_.make(load, config_.draft_dir, config_.draft == Draft::kTree);
    SessionConfig session;
    session.slots = slots;
    session.cache_mib = cache_mib;
    session_ = engine_->CreateSession(session);
  }

  SessionBackend& Session() { return *session_; }
  const SuiteConfig& Config() const { return config_; }

  OpenRequest Request(std::vector<int> ids, int max_tokens, const char* control = "auto") const {
    OpenRequest r;
    r.ids = std::move(ids);
    r.max_tokens = max_tokens;
    r.default_stop = false;
    r.spec = config_.spec;
    r.cache_control = control;
    return r;
  }

  uint64_t Open(const OpenRequest& request) {
    const uint64_t id = next_id_++;
    replies_[id].cached = session_->Open(id, request).at(0).cached_tokens;
    return id;
  }
  int Prefill(uint64_t id) {
    for (int i = 0; i < config_.context; ++i) {
      const auto events = session_->Prefill(id, {}, 0, {});
      if (!events.empty()) {
        Record({id}, events);
        return i + 1;
      }
      CHECK(engine_->LogitRows() == 0);
    }
    throw std::runtime_error("prefill exceeded one call per prompt row");
  }
  void Step(const std::vector<uint64_t>& ids, bool verify) {
    Record(ids, verify ? session_->VerifyStep(ids) : session_->Step(ids));
  }
  void Finish(uint64_t id) {
    for (int guard = 0; guard < 4096 && !replies_[id].finished; ++guard) Step({id}, config_.spec > 0);
    CHECK(replies_[id].finished);
  }
  const Reply& At(uint64_t id) { return replies_[id]; }

  Reply Run(const OpenRequest& request) {
    const uint64_t id = Open(request);
    Prefill(id);
    Finish(id);
    return replies_[id];
  }

  // Serves request from the cache and cold. Returns the cached reply.
  Reply Compare(const char* label, OpenRequest request, uint64_t cached) {
    const Reply hot = Run(request);
    request.cache_control = "bypass";
    const Reply cold = Run(request);
    Match(label, hot, cold, cached);
    return hot;
  }

  void Match(const char* label, const Reply& hot, const Reply& cold, uint64_t cached) {
    if (hot.cached != cached) {
      std::fprintf(stderr, "[%s] %s: cached_tokens %llu, want %llu\n", config_.tag.c_str(), label,
                   (unsigned long long)hot.cached, (unsigned long long)cached);
    }
    CHECK(hot.cached == cached && hot.done.cached_tokens == cached);
    CHECK(cold.cached == 0 && cold.done.cached_tokens == 0);
    if (hot.logits.empty() || cold.logits.empty()) {
      CHECK(!"no logits");
      return;
    }
    const float prefill = MaxAbsDiff(hot.logits.begin()->second, cold.logits.begin()->second);
    float decode = 0.0f;
    size_t rows = 0;
    if (hot.tokens == cold.tokens) {
      for (const auto& [count, row] : hot.logits) {
        const auto it = cold.logits.find(count);
        if (it == cold.logits.end()) continue;
        decode = Worse(decode, MaxAbsDiff(row, it->second));
        ++rows;
      }
    }
    std::printf("[%s] %s: cached=%llu/%llu prefill_max_abs_diff=%.7f decode_max_abs_diff=%.7f rows=%zu tokens=%s\n",
                config_.tag.c_str(), label, (unsigned long long)hot.cached, (unsigned long long)hot.done.prompt_tokens,
                prefill, decode, rows, hot.tokens == cold.tokens ? "equal" : "differ");
    if (config_.exact) {
      CHECK(prefill == 0.0f && decode == 0.0f && hot.tokens == cold.tokens);
    } else {
      CHECK(std::isfinite(prefill) && std::isfinite(decode) && hot.tokens == cold.tokens);
      if (config_.spread) {
        config_.spread->prefill = Worse(config_.spread->prefill, prefill);
        config_.spread->decode = Worse(config_.spread->decode, decode);
      } else {
        CHECK(prefill <= config_.tolerance && decode <= config_.tolerance);
      }
    }
  }

 private:
  void Record(const std::vector<uint64_t>& ids, const Events& events) {
    for (const auto& e : events) {
      Reply& r = replies_[e.request_id];
      if (e.kind == CRUCIBLE_EVENT_TOKEN) r.tokens.push_back(e.token);
      if (e.kind == CRUCIBLE_EVENT_DONE) {
        r.done = e;
        r.finished = true;
      }
    }
    CHECK(engine_->LogitRows() == int(ids.size()));
    if (engine_->LogitRows() != int(ids.size())) return;
    for (size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> row(size_t(engine_->Info().vocab));
      engine_->CopyLogits(int(i), 1, row.data());
      Reply& r = replies_[ids[i]];
      r.logits[r.tokens.size()] = std::move(row);
    }
  }

  SuiteConfig config_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  std::map<uint64_t, Reply> replies_;
  uint64_t next_id_ = 1;
};

inline std::vector<int> Join(std::vector<int> a, const std::vector<int>& b, const std::vector<int>& c = {}) {
  a.insert(a.end(), b.begin(), b.end());
  a.insert(a.end(), c.begin(), c.end());
  return a;
}

// Three turns through the sliding window (6 rows). The last token of a reply has no KV row.
inline void TestTurns(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  const std::vector<int> p1 = {3, 5, 7, 11, 13};
  const Reply r1 = s.Compare("turn 1", s.Request(p1, 6), 0);
  const auto p2 = Join(p1, r1.tokens, {17, 19});
  const Reply r2 = s.Compare("turn 2", s.Request(p2, 5), p1.size() + r1.tokens.size() - 1);
  CHECK(r2.done.cache_bytes > 0 && r2.done.restore_seconds > 0 && r2.done.capture_seconds > 0);
  const auto p3 = Join(p2, r2.tokens, {23});
  s.Compare("turn 3", s.Request(p3, 5), p2.size() + r2.tokens.size() - 1);
  // A regenerated reply keeps the prompt snapshot of the first turn.
  s.Compare("edited reply", s.Request(Join(p1, {29, 31, 37}), 4), p1.size());
}

// A restored turn end must continue as the live request does. Both make the same passes and then the same one-row pass, so
// every mode is exact. The turn ends with a close, and with a stop token that ends every request in the same pass.
inline void TestLiveContinuation(const SuiteConfig& config, const std::vector<std::vector<int>>& prompts, size_t reply,
                                 int spec) {
  const int width = int(prompts.size());
  Suite s(config, width, 4096);
  uint8_t next_tenant = 1;
  const auto start = [&](const char* control, int passes, const std::vector<int>& stops) {
    std::vector<uint64_t> ids;
    for (int b = 0; b < width; ++b) {
      auto request = s.Request(prompts[size_t(b)], 48, control);
      request.spec = spec;
      request.tenant.fill(next_tenant);
      if (!stops.empty()) request.stop_ids = {stops[size_t(b)]};
      ids.push_back(s.Open(request));
    }
    for (const uint64_t id : ids) s.Prefill(id);
    for (int p = 0; p < passes && !s.At(ids[0]).finished; ++p) s.Step(ids, spec > 0);
    return ids;
  };
  const auto close = [&](const std::vector<uint64_t>& ids) {
    for (const uint64_t id : ids) s.Session().Close(id);
  };
  // Find the last pass that gives every request a new last token, which can then be its stop token.
  const auto new_last = [&](uint64_t id) {
    const auto& t = s.At(id).tokens;
    return t.size() >= reply && std::find(t.begin(), t.end() - 1, t.back()) == t.end() - 1;
  };
  int passes = 0;
  const auto probe = start("bypass", 0, {});
  const auto has_room = [&](uint64_t id) { return s.At(id).tokens.size() < 40; };
  for (int p = 1; std::all_of(probe.begin(), probe.end(), has_room); ++p) {
    s.Step(probe, spec > 0);
    if (std::all_of(probe.begin(), probe.end(), new_last)) passes = p;
  }
  close(probe);
  CHECK(passes > 0);
  if (passes == 0) return;

  const auto live = start("bypass", passes, {});
  std::vector<Reply> turn;
  std::vector<int> stops;
  for (const uint64_t id : live) {
    turn.push_back(s.At(id));
    stops.push_back(turn.back().tokens.back());
  }
  for (const uint64_t id : live) s.Step({id}, false);
  close(live);  // The turns below need the slots. The replies stay.
  for (const char* ending : {"close", "stop"}) {
    ++next_tenant;
    const bool stop = std::string_view(ending) == "stop";
    const auto ids = start("auto", passes, stop ? stops : std::vector<int>{});
    for (int b = 0; b < width; ++b) {
      const Reply& r = s.At(ids[size_t(b)]);
      // Equal logits after each pass show that the turn made the passes of the live request.
      CHECK(r.finished == stop && r.tokens == turn[size_t(b)].tokens && r.logits == turn[size_t(b)].logits);
    }
    if (!stop) close(ids);
    for (int b = 0; b < width; ++b) {
      const auto& tokens = turn[size_t(b)].tokens;
      auto request = s.Request(Join(prompts[size_t(b)], tokens), 1);
      request.spec = spec;
      request.tenant.fill(next_tenant);
      const Reply restored = s.Run(request);
      CHECK(restored.cached == request.ids.size() - 1);
      const float diff = MaxAbsDiff(restored.logits.at(1), s.At(live[size_t(b)]).logits.at(tokens.size() + 1));
      std::printf("[%s] live continuation, spec=%d C=%d %s: cached=%llu/%zu passes=%d draft=%lld/%lld max_abs_diff=%.7f\n",
                  config.tag.c_str(), spec, width, ending, (unsigned long long)restored.cached, request.ids.size(),
                  passes, (long long)s.At(ids[size_t(b)]).done.draft_accepted,
                  (long long)s.At(ids[size_t(b)]).done.draft_proposed, diff);
      CHECK(diff == 0.0f);
    }
  }
}

// Plain passes, draft passes, and both with two requests. The tree needs one stream.
inline void TestLiveContinuations(const SuiteConfig& config, const std::vector<int>& p1, const std::vector<int>& p2,
                                  size_t reply) {
  for (const int spec : {0, config.spec}) {
    if (spec == 0 || config.spec > 0) TestLiveContinuation(config, {p1}, reply, spec);
    if (config.draft != Draft::kTree) TestLiveContinuation(config, {p1, p2}, reply, spec);
    if (config.spec == 0) break;
  }
}

// The convolution rows of a snapshot belong to its last token only.
inline void TestExactLength(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  const std::vector<int> prompt = {4, 8, 12, 16, 20, 24, 28, 32};
  s.Run(s.Request(prompt, 1));
  s.Compare("same prompt", s.Request(prompt, 3), 0);
  s.Compare("shorter prompt", s.Request({4, 8, 12, 16, 20}, 1), 0);
  s.Compare("diverging prompt", s.Request({4, 8, 12, 16, 20, 24, 27, 32, 5}, 3), 5);
}

inline void TestStopsAndCloses(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  const std::vector<int> p1 = {6, 10, 14, 18, 22};
  const Reply probe = s.Run(s.Request(p1, 8, "bypass"));
  size_t stop = 2;
  while (stop + 1 < probe.tokens.size() &&
         std::find(probe.tokens.begin(), probe.tokens.begin() + long(stop), probe.tokens[stop]) !=
             probe.tokens.begin() + long(stop)) {
    ++stop;
  }
  auto stopping = s.Request(p1, 12);
  stopping.stop_ids = {probe.tokens[stop]};
  const Reply stopped = s.Run(stopping);
  CHECK(stopped.done.stopped && stopped.tokens.back() == probe.tokens[stop]);
  s.Compare("after a stop token", s.Request(Join(p1, stopped.tokens, {9}), 3), p1.size() + stopped.tokens.size() - 1);

  const std::vector<int> p2 = {21, 9, 15, 27, 33};
  const uint64_t open = s.Open(s.Request(p2, 12));
  s.Prefill(open);
  s.Step({open}, false);
  s.Step({open}, config.spec > 0);
  const auto partial = s.At(open).tokens;
  CHECK(!s.At(open).finished && partial.size() >= 3);
  s.Session().Close(open);
  s.Compare("after a close", s.Request(Join(p2, partial, {1}), 3), p2.size() + partial.size() - 1);

  const std::vector<int> p3 = {30, 26, 22, 18};
  s.Session().Close(s.Open(s.Request(p3, 4)));
  s.Compare("after a close before prefill", s.Request(Join(p3, {1, 2}), 2), 0);
}

inline void TestControls(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  const std::vector<int> p1 = {35, 25, 15, 5, 1};
  const Reply bypass = s.Run(s.Request(p1, 3, "bypass"));
  CHECK(bypass.done.cache_bytes == 0 && bypass.done.capture_seconds == 0);
  s.Compare("after bypass", s.Request(Join(p1, bypass.tokens, {8}), 2), 0);

  const std::vector<int> p2 = {2, 12, 22, 32, 4};
  const Reply first = s.Run(s.Request(p2, 3));
  const Reply refresh = s.Run(s.Request(Join(p2, first.tokens, {8}), 2, "refresh"));
  CHECK(refresh.cached == 0 && refresh.done.capture_seconds > 0);
  auto next = s.Request(Join(p2, first.tokens, {8, 9}), 2);
  s.Compare("after refresh", next, p2.size() + first.tokens.size() + 1);
  next.tenant.fill(0xbb);
  CHECK(s.Run(next).cached == 0);

  Suite off(config, 1, 0);
  const Reply cold = off.Run(off.Request(p2, 3));
  const Reply again = off.Run(off.Request(Join(p2, cold.tokens, {8}), 2));
  CHECK(again.cached == 0 && again.done.cache_bytes == 0);
  CHECK(cold.done.capture_seconds == 0 && again.done.capture_seconds == 0 && again.done.restore_seconds == 0);
}

inline void TestEviction(const SuiteConfig& config) {
  Suite s(config, 1, 1);
  const auto prompt = [](int i) {
    std::vector<int> ids(40);
    for (size_t t = 0; t < ids.size(); ++t) ids[t] = int((t * 7 + size_t(i) * (t + 3)) % 40);
    ids[0] = i % 40;
    ids[1] = (i / 40) % 40;
    return ids;
  };
  size_t peak = 0;
  constexpr int kPrompts = 60;
  for (int i = 0; i < kPrompts; ++i) {
    const Reply r = s.Run(s.Request(prompt(i), 1));
    peak = std::max(peak, r.done.cache_bytes);
    CHECK(r.done.cache_bytes <= size_t(1) << 20);
  }
  CHECK(peak > size_t(1) << 19);
  s.Compare("evicted", s.Request(Join(prompt(0), {1}), 2), 0);
  s.Compare("newest", s.Request(Join(prompt(kPrompts - 1), {1}), 2), 40);
}

inline void TestBatches(const SuiteConfig& config) {
  for (const int width : {2, 3}) {
    for (const bool verify : {false, true}) {
      Suite s(config, width, 64);
      std::vector<std::vector<int>> prompts;
      std::vector<uint64_t> ids;
      for (int b = 0; b < width; ++b) {
        prompts.push_back({3 + b, 8 + b, 13 + b, 18 + b, 23 + b});
        ids.push_back(s.Open(s.Request(prompts.back(), 6 + b)));
        s.Prefill(ids.back());
      }
      std::vector<uint64_t> live = ids;
      for (int guard = 0; guard < 64 && !live.empty(); ++guard) {
        s.Step(live, verify);
        std::erase_if(live, [&](uint64_t id) { return s.At(id).finished; });
      }
      CHECK(live.empty());
      const std::string label = "C=" + std::to_string(width) + (verify ? " verify" : " step");
      std::vector<OpenRequest> next;
      std::vector<uint64_t> want;
      for (int b = 0; b < width; ++b) {
        const auto tokens = s.At(ids[size_t(b)]).tokens;
        next.push_back(s.Request(Join(prompts[size_t(b)], tokens, {30, 31}), 4));
        want.push_back(prompts[size_t(b)].size() + tokens.size() - 1);
      }
      // Turn 2 as one batch from the cache, then as one batch without it.
      std::vector<std::vector<Reply>> runs;
      for (const char* control : {"auto", "bypass"}) {
        std::vector<uint64_t> group;
        for (auto request : next) {
          request.cache_control = control;
          group.push_back(s.Open(request));
        }
        for (const uint64_t id : group) s.Prefill(id);
        live = group;
        for (int guard = 0; guard < 64 && !live.empty(); ++guard) {
          s.Step(live, verify);
          std::erase_if(live, [&](uint64_t id) { return s.At(id).finished; });
        }
        runs.emplace_back();
        for (const uint64_t id : group) runs.back().push_back(s.At(id));
      }
      for (size_t b = 0; b < size_t(width); ++b) s.Match(label.c_str(), runs[0][b], runs[1][b], want[b]);
    }
  }
}

// A reply that thinking routed with another expert count cannot serve a prompt that a cold prefill routes natively.
inline void TestRoutes(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  const std::vector<int> prompt = {3, 9, 27, 1, 2};
  auto thinking = s.Request(prompt, 5);
  thinking.phases.think_moe_top_k = 4;
  thinking.phases.think_end_id = 39;
  thinking.phases.in_thinking = true;
  const Reply first = s.Run(thinking);
  const auto ids = Join(prompt, first.tokens, {12, 14});

  s.Compare("native prompt after a routed turn", s.Request(ids, 3), 0);
  auto routed = thinking;
  routed.ids = ids;
  routed.max_tokens = 3;
  s.Compare("routed prompt after a routed turn", routed, prompt.size() + first.tokens.size() - 1);
  auto closed = thinking;
  closed.ids = Join(ids, {15});
  closed.max_tokens = 3;
  closed.phases.in_thinking = false;
  closed.phases.think_moe_end = int(prompt.size());
  s.Compare("routed prefix after a routed turn", closed, prompt.size());
}

// A slot with fewer rows than the window (6) has a smaller ring. Snapshots move both ways between the two sizes.
inline void TestSlotSizes(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  auto small = s.Request({3, 9}, 4);
  small.slot_context = 5;
  const Reply filled = s.Run(small);
  s.Compare("full slot after a short one", s.Request(Join({3, 9}, filled.tokens, {12}), 6), 5);

  const Reply large = s.Run(s.Request({4, 8}, 2));
  auto tight = s.Request(Join({4, 8}, large.tokens), 2);
  tight.slot_context = 5;
  s.Compare("short slot after a full one", tight, 3);
}

// A turn without a draft leaves no draft rows. The next turn must keep the target rows and warm the draft again.
inline void TestDraftChanges(const SuiteConfig& config) {
  Suite s(config, 1, 64);
  const std::vector<int> prompt = {7, 14, 21, 28, 35};
  auto plain = s.Request(prompt, 6);
  plain.spec = 0;
  const Reply first = s.Run(plain);
  const auto ids = Join(prompt, first.tokens, {2, 3});
  const Reply second = s.Compare("draft after plain", s.Request(ids, 8), prompt.size() + first.tokens.size() - 1);
  auto last = s.Request(Join(ids, second.tokens, {4}), 3);
  last.spec = 0;
  const Reply third = s.Compare("plain after draft", last, ids.size() + second.tokens.size() - 1);
  // The draft state of this snapshot ends before its target state.
  s.Compare("draft after both", s.Request(Join(last.ids, third.tokens, {6}), 6), last.ids.size() + third.tokens.size() - 1);
}

// The producer can publish after open, but a consumer that already wrote rows must not restart.
inline void TestSnapshotBetweenOpenAndPrefill(SuiteConfig config) {
  config.prefill_rows = 2;
  const std::vector<int> prefix = {3, 5, 7, 9, 11, 13, 15, 17};
  for (const int started : {0, 1, 2}) {
    Suite s(config, 2, 64);
    const auto producer = s.Open(s.Request(prefix, 1));
    CHECK(s.Session().Prefill(producer, {}, 0, {}).empty());
    auto request = s.Request(Join(prefix, {19, 21}), 3);
    const auto consumer = s.Open(request);
    CHECK(s.At(consumer).cached == 0);
    for (int i = 0; i < started; ++i) CHECK(s.Session().Prefill(consumer, {}, 0, {}).empty());
    s.Prefill(producer);
    CHECK(s.Prefill(consumer) == (started ? 5 - started : 1));
    s.Finish(consumer);
    const auto& result = s.At(consumer);
    CHECK(result.done.cached_tokens == (started ? 0 : prefix.size()));
    request.cache_control = "bypass";
    const auto cold = s.Run(request);
    CHECK(result.tokens == cold.tokens && result.logits == cold.logits);
  }
}

// Retry with the same saved state after every possible partial prefill, including a ring wrap.
inline void TestCloseDuringPrefill(SuiteConfig config) {
  config.prefill_rows = 2;
  Suite s(config, 1, 64);
  const std::vector<int> prefix = {3, 5};
  const auto request = s.Request(Join(prefix, {7, 9, 11, 13, 15, 17, 19}), 8);
  s.Run(s.Request(prefix, 1));
  for (size_t rows = 2; rows < request.ids.size() - prefix.size(); rows += 2) {
    const auto id = s.Open(request);
    CHECK(s.At(id).cached == prefix.size());
    for (size_t i = 0; i < rows; i += 2) CHECK(s.Session().Prefill(id, {}, 0, {}).empty());
    s.Session().Close(id);
    CHECK(!s.Session().Poisoned());
  }
  s.Compare("retry after partial prefill", request, prefix.size());
}

inline void RunSuite(const SuiteConfig& config) {
  const int before = g_failures;
  TestTurns(config);
  TestCloseDuringPrefill(config);
  if (config.draft != Draft::kTree) TestSnapshotBetweenOpenAndPrefill(config);
  TestLiveContinuations(config, {3, 5, 7, 11, 13}, {4, 9, 14, 19, 24}, 3);
  TestExactLength(config);
  TestStopsAndCloses(config);
  TestControls(config);
  TestEviction(config);
  TestSlotSizes(config);
  if (config.draft != Draft::kTree) TestBatches(config);  // The tree needs one stream.
  if (config.draft == Draft::kNone) TestRoutes(config);
  if (config.draft != Draft::kNone) TestDraftChanges(config);
  std::printf("[%s] %s\n", config.tag.c_str(), g_failures == before ? "PASS" : "FAIL");
}

}  // namespace inkling2_test
