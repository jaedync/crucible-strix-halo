// Pure-host GLM-5.3-Flash (glm5_next) backend and shared batch-v1 serve loop for the Crucible C ABI
// (backend.h / crucible_plugin_v1.h). Validates config.json fail-closed through LoadGlm5NextConfig and serves the
// full batch-v1 protocol (ready, open, prefill, step, verify_step, spec_step, close, ping, shutdown) over either
// the pure-host skeleton (libcrucible_glm5next_host.so) or the live gfx1151 GPU engine (libcrucible_glm5next.so).
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/glm5next/arena_plan.h"
#include "../model/glm5next/config.h"
#include "../model/glm5next/geometry.h"
#include "../runtime/ablate_request.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/sha256.h"
#include "../serve/phase_protocol.h"
#include "backend.h"

namespace crucible::ffi::glm5next {

inline constexpr int kGlm5NextMaxServeStreams = 8;
inline constexpr int kGlm5NextMaxPrefillRows = 4096;
inline constexpr int kGlm5NextServeLineBytes = 16 * 1024 * 1024;
inline constexpr int kGlm5NextMaxImages = 256;
inline constexpr int kGlm5NextMaxMtpWindow = 262144;  // C ABI limit, independent of the checkpoint context.
inline constexpr size_t kGlm5NextMaxImagePath = 4096;

inline double SteadyNowSeconds() noexcept {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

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

inline int ReadServeInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string("glm5next serve: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline std::vector<int> ReadServeIntArray(st::Scanner& s, const char* field) {
  const auto wide = s.IntArray();
  std::vector<int> out;
  out.reserve(wide.size());
  for (int64_t v : wide) {
    if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
      throw std::runtime_error(std::string("glm5next serve: ") + field + " entry exceeds 32-bit integer range");
    }
    out.push_back(static_cast<int>(v));
  }
  return out;
}

inline bool IsValidTenantHex64(std::string_view sv) noexcept {
  if (sv.size() != 64) return false;
  for (unsigned char c : sv) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!hex) return false;
  }
  return true;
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

inline bool IsGlm5NextEos(const crucible::glm5next::Glm5NextConfig& cfg, int tok) noexcept {
  if (cfg.eos_token_ids.empty()) return tok == cfg.PrimaryEos();
  return std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), tok) != cfg.eos_token_ids.end();
}

inline crucible::sampling::Options SamplingOptionsFromRequest(const OpenRequest& req) {
  crucible::sampling::Options o;
  o.temperature = req.temperature;
  o.top_k = req.top_k;
  o.top_p = req.top_p;
  o.min_p = req.min_p;
  o.seed = req.seed;
  o.presence_penalty = req.presence_penalty;
  o.frequency_penalty = req.frequency_penalty;
  o.repetition_penalty = req.repetition_penalty;
  o.penalty_prompt = req.penalty_prompt;
  return o;
}

inline int ResolveSlotContext(const OpenRequest& req, int session_context) {
  if (req.slot_context == 0) return session_context;
  if (req.slot_context < 0 || req.slot_context > session_context) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: requested slot_context out of range");
  }
  return req.slot_context;
}

inline void ValidateOpenRequest(const OpenRequest& req, const crucible::glm5next::Glm5NextGeometry& g,
                                int slot_context) {
  const int vocab = g.vocab_size;
  if (slot_context <= 0 || vocab <= 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: invalid session geometry");
  }
  if (req.ids.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt ids must be non-empty");
  }
  if (req.max_tokens < 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: max_tokens must be nonnegative");
  }
  if (req.spec < 0 || req.spec > 16) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: spec depth out of range");
  }
  if (req.lookup < 0 || req.lookup > 7 || req.lookup_min < 1 || req.lookup_min > 32) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: lookup must be in [0,7] and lookup_min in [1,32]");
  }
  const uint64_t prompt_len = uint64_t(req.ids.size());
  const uint64_t need = req.max_tokens > 0 ? (prompt_len + uint64_t(req.max_tokens) - 1u) : prompt_len;
  if (prompt_len > uint64_t(slot_context) || need > uint64_t(slot_context)) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt and max_tokens exceed slot context");
  }
  for (int tok : req.ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: prompt token id out of vocabulary range");
    }
  }
  for (int tok : req.stop_ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: stop token id out of vocabulary range");
    }
  }
  const int max_route = crucible::glm5next::Glm5NextMaxThinkingTopK(g);
  if (const auto err = req.phases.Error(vocab, max_route); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: " + err);
  }
  if (req.phases.think_moe_end > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: think_moe_end exceeds prompt length");
  }
  if (req.phases.think_moe_alpha_norm && !g.norm_topk_prob) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: think_moe_alpha_norm requires norm_topk_prob");
  }
  const crucible::sampling::Options opts = SamplingOptionsFromRequest(req);
  if (const std::string err = opts.Error(vocab); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: " + err);
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: penalty_prompt exceeds prompt length");
  }
}

inline int SampleGlm5NextToken(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                               const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  if (!row_logits || vocab <= 0) {
    throw std::invalid_argument("glm5next sampling: empty logits row");
  }
  if (!opts.HostDraw()) {
    bool found = false;
    int best_tok = 0;
    float best_val = 0.0f;
    for (int i = 0; i < vocab; ++i) {
      const float v = row_logits[i];
      if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("nonfinite model logits");
      }
      if (!std::isfinite(v)) continue;
      if (!found || v > best_val) {
        found = true;
        best_val = v;
        best_tok = i;
      }
    }
    if (!found) throw std::invalid_argument("model logits have no finite value");
    return best_tok;
  }
  return crucible::sampling::Draw(std::span<const float>(row_logits, size_t(vocab)), opts, penalties, position);
}

// ---------------------------------------------------------------------------
// Multimodal image input validation and RGB file loading (matches serve_protocol.h)
// ---------------------------------------------------------------------------

struct Glm5NextImageInput {
  int offset = 0;
  int height = 0;
  int width = 0;
  std::string digest;  // 64 hex chars: sha256(le32(height), le32(width), rgb_u8)
  std::string path;    // absolute path to height * width * 3 RGB uint8 file

  size_t Bytes() const noexcept { return size_t(height) * size_t(width) * 3u; }
};

inline std::string Glm5NextImageDigest(int height, int width, const uint8_t* rgb, size_t size) {
  uint8_t shape[8];
  for (int i = 0; i < 4; ++i) {
    shape[i] = uint8_t(uint32_t(height) >> (8 * i));
    shape[4 + i] = uint8_t(uint32_t(width) >> (8 * i));
  }
  crucible::Sha256 hash;
  hash.Update(shape, sizeof(shape));
  hash.Update(rgb, size);
  return hash.HexDigest();
}

inline int OpenGlm5NextImageFile(const Glm5NextImageInput& img) {
  const int fd = ::open(img.path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("glm5next serve: an image file could not be opened");
  struct stat info {};
  if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || size_t(info.st_size) != img.Bytes()) {
    ::close(fd);
    throw std::runtime_error("glm5next serve: an image file is not a regular file of height * width * 3 bytes");
  }
  return fd;
}

inline void CheckGlm5NextImageFile(const Glm5NextImageInput& img) { ::close(OpenGlm5NextImageFile(img)); }

inline std::vector<uint8_t> ReadGlm5NextImageRgb(const Glm5NextImageInput& img) {
  const int fd = OpenGlm5NextImageFile(img);
  struct Guard {
    int f;
    ~Guard() { ::close(f); }
  } guard{fd};
  std::vector<uint8_t> rgb(img.Bytes());
  size_t at = 0;
  while (at < rgb.size()) {
    const ssize_t got = ::read(fd, rgb.data() + at, rgb.size() - at);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    at += size_t(got);
  }
  if (at != rgb.size()) throw std::runtime_error("glm5next serve: an image file is shorter than expected");
  std::string expected_digest = img.digest;
  std::transform(expected_digest.begin(), expected_digest.end(), expected_digest.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (Glm5NextImageDigest(img.height, img.width, rgb.data(), rgb.size()) != expected_digest) {
    throw std::runtime_error("glm5next serve: an image file does not match its digest");
  }
  return rgb;
}

// Converts H x W x 3 uint8 RGB to [3, temporal_patch_size, H, W] FP32 with CLIP/GLM normalization.
inline std::vector<float> NormalizeGlm5NextRgbToCthw(const std::vector<uint8_t>& rgb, int height, int width,
                                                     int temporal_patch_size) {
  constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  const size_t hw = size_t(height) * size_t(width);
  std::vector<float> out(3u * size_t(temporal_patch_size) * hw);
  for (int c = 0; c < 3; ++c) {
    for (int t = 0; t < temporal_patch_size; ++t) {
      float* dst = out.data() + (size_t(c) * size_t(temporal_patch_size) + size_t(t)) * hw;
      for (size_t px = 0; px < hw; ++px) {
        const float v = static_cast<float>(rgb[px * 3u + size_t(c)]) / 255.0f;
        dst[px] = (v - kMean[c]) / kStd[c];
      }
    }
  }
  return out;
}

inline Glm5NextImageInput ParseGlm5NextImage(st::Scanner& s) {
  Glm5NextImageInput img;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate image field: " + key);
    s.Expect(':');
    auto number = [&] {
      const int64_t v = s.Int();
      if (v < 0 || v > (int64_t(1) << 30)) throw std::runtime_error("image integer out of range");
      return int(v);
    };
    if (key == "offset") img.offset = number();
    else if (key == "height") img.height = number();
    else if (key == "width") img.width = number();
    else if (key == "digest") img.digest = s.Str();
    else if (key == "path") img.path = s.Str();
    else throw std::runtime_error("unknown image field: " + key);
    s.Separator('}');
  }
  s.Expect('}');
  if (fields.size() != 5) throw std::runtime_error("image needs offset, height, width, digest, and path");
  return img;
}

inline std::vector<Glm5NextImageInput> ParseGlm5NextImages(st::Scanner& s) {
  std::vector<Glm5NextImageInput> out;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (out.size() >= size_t(kGlm5NextMaxImages)) {
      throw std::runtime_error("glm5next serve: request exceeds maximum 256 images");
    }
    out.push_back(ParseGlm5NextImage(s));
    s.Separator(']');
  }
  s.Expect(']');
  return out;
}

inline void ValidateGlm5NextImages(const std::vector<Glm5NextImageInput>& images, const std::vector<int>& ids,
                                   const crucible::glm5next::Glm5NextConfig& cfg) {
  if (images.empty()) return;
  if (!cfg.has_vision) {
    throw std::runtime_error("glm5next serve: checkpoint has no vision tower");
  }
  const int unit = cfg.vision.patch_size * cfg.vision.spatial_merge_size;
  if (unit <= 0) throw std::runtime_error("glm5next serve: invalid vision patch/merge unit");
  int prev_end = 0;
  for (const auto& img : images) {
    if (img.height < unit || img.width < unit || (img.height % unit) != 0 || (img.width % unit) != 0 ||
        int64_t(img.height) * int64_t(img.width) > int64_t(crucible::glm5next::kGlm5NextMaxImagePixels)) {
      throw std::runtime_error("glm5next serve: image dimensions must be multiples of patch*merge within pixel limit");
    }
    if (img.path.empty() || img.path.front() != '/' || img.path.size() > kGlm5NextMaxImagePath ||
        img.path.find('\0') != std::string::npos) {
      throw std::runtime_error("glm5next serve: image path must be absolute and at most 4096 bytes");
    }
    if (!IsValidTenantHex64(img.digest)) {
      throw std::runtime_error("glm5next serve: image digest must be 64 hex characters");
    }
    const int tokens = (img.height / unit) * (img.width / unit);
    if (img.offset < prev_end || size_t(img.offset) + size_t(tokens) > ids.size()) {
      throw std::runtime_error("glm5next serve: images must be ordered, disjoint, and inside prompt ids");
    }
    for (int i = img.offset; i < img.offset + tokens; ++i) {
      if (ids[size_t(i)] != cfg.geom.image_token_id) {
        throw std::runtime_error("glm5next serve: image span tokens must equal image_token_id");
      }
    }
    CheckGlm5NextImageFile(img);
    prev_end = img.offset + tokens;
  }
}

// ---------------------------------------------------------------------------
// Session base with optional multimodal image attachment
// ---------------------------------------------------------------------------

class Glm5NextSessionBase : public SessionBackend {
 public:
  Glm5NextSessionBase(int slots, const SessionConfig& settings) {
    if (!settings.slot_contexts.empty() && settings.slot_contexts.size() != size_t(slots)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slot_contexts must have one entry per slot");
    }
  }

  virtual void AttachImages(uint64_t id, std::vector<Glm5NextImageInput> images) = 0;

  // A terminal event can free the request. Only an unfinished command needs a live cursor.
  Events PrefillChunk(uint64_t id, size_t length, std::optional<size_t>& cursor) {
    yielded_.reset();
    Events events = Prefill(id, {}, 0, {});
    if (events.empty() != yielded_.has_value() || (yielded_ && (*yielded_ == 0 || *yielded_ >= length))) {
      throw Failure(CRUCIBLE_E_ENGINE, "glm5next: invalid prefill progress");
    }
    cursor = yielded_.value_or(length);
    return events;
  }

 protected:
  Events YieldPrefill(size_t position) {
    yielded_ = position;
    return {};
  }

 private:
  std::optional<size_t> yielded_;
};

class Glm5NextHostSession : public Glm5NextSessionBase {
 public:
  Glm5NextHostSession(const crucible::glm5next::Glm5NextConfig& cfg, int slots, int context, const SessionConfig& settings)
      : Glm5NextSessionBase(slots, settings), cfg_(cfg), info_{slots, context, 1} {
    if (slots <= 0 || slots > kGlm5NextMaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: slots must be in 1..8");
    }
    if (context <= 0 || context > cfg.geom.max_position_embeddings) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: context out of range");
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  void AttachImages(uint64_t id, std::vector<Glm5NextImageInput>) override {
    if (active_.count(id) == 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: unknown request id for AttachImages");
    }
  }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "glm5next session: session is poisoned");
    if (int(active_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "glm5next session: all slots are busy");
    }
    if (active_.count(id) != 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next session: duplicate request id");
    }
    const int slot_ctx = ResolveSlotContext(request, info_.context);
    ValidateOpenRequest(request, cfg_.geom, slot_ctx);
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
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for forward execution");
  }

  Events Step(const std::vector<uint64_t>&) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for decode execution");
  }

  Events VerifyStep(const std::vector<uint64_t>&) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for verify execution");
  }

  Events SpecStep(uint64_t) override {
    throw Failure(CRUCIBLE_E_REFUSED,
                  "glm5next host plugin: GPU weights and libcrucible_glm5next.so are required for speculative execution");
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

class Glm5NextHostEngine : public EngineBackend {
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
    return std::make_unique<Glm5NextHostSession>(cfg_, config.slots, info_.context, config);
  }

  void CopyLogits(int, int, float*) override {
    throw Failure(CRUCIBLE_E_REFUSED, "glm5next host plugin: no logits produced without GPU weights");
  }

  int LogitRows() const override { return 0; }

 protected:
  crucible::glm5next::Glm5NextConfig cfg_;
  EngineInfo info_;
};

// ---------------------------------------------------------------------------
// Batch-v1 command parser & event serializer (mirrors inkling2_backend.h)
// ---------------------------------------------------------------------------

struct Glm5NextServeCommand {
  std::string op;
  uint64_t request_id = 0;
  std::vector<uint64_t> request_ids;
  int every = 0;
  std::optional<OpenRequest> open_req;
  std::vector<Glm5NextImageInput> open_images;
  std::optional<std::string> open_error;
};

inline OpenRequest ParseGlm5NextServeRequest(std::string_view json_obj, int vocab,
                                             std::vector<Glm5NextImageInput>& out_images) {
  out_images.clear();
  st::Scanner s(json_obj, "glm5next-request", /*recover=*/true);
  OpenRequest req;
  crucible::PhaseParser phases;
  req.max_tokens = 32;
  req.default_stop = true;
  std::set<std::string> fields;
  bool saw_tenant = false;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second && key != "tenant") {
      throw std::runtime_error("duplicate request field: " + key);
    }
    s.Expect(':');
    if (key == "ids") {
      req.ids = ReadServeIntArray(s, "ids");
    } else if (key == "max_tokens") {
      req.max_tokens = ReadServeInt32(s, "max_tokens");
    } else if (key == "spec") {
      req.spec = ReadServeInt32(s, "spec");
      if (req.spec < 0 || req.spec > 16) throw std::runtime_error("spec must be in [0, 16]");
    } else if (key == "stop_ids") {
      req.default_stop = false;
      req.stop_ids = ReadServeIntArray(s, "stop_ids");
    } else if (key == "temperature") {
      req.temperature = s.Real();
    } else if (key == "top_k") {
      req.top_k = ReadServeInt32(s, "top_k");
    } else if (key == "top_p") {
      req.top_p = s.Real();
    } else if (key == "min_p") {
      req.min_p = s.Real();
    } else if (key == "seed") {
      req.seed = s.Uint();
    } else if (key == "presence_penalty") {
      req.presence_penalty = s.Real();
    } else if (key == "frequency_penalty") {
      req.frequency_penalty = s.Real();
    } else if (key == "repetition_penalty") {
      req.repetition_penalty = s.Real();
    } else if (key == "penalty_prompt") {
      req.penalty_prompt = ReadServeInt32(s, "penalty_prompt");
    } else if (key == "images") {
      out_images = ParseGlm5NextImages(s);
    } else if (key == "cache_control") {
      const std::string v = s.Str();
      if (v != "auto" && v != "bypass" && v != "refresh") {
        throw std::runtime_error("cache_control must be auto, bypass, or refresh");
      }
      req.cache_control = v;
    } else if (key == "cache_tail") {
      const std::string v = s.Str();
      if (v != "auto" && v != "guard") throw std::runtime_error("cache_tail must be auto or guard");
    } else if (key == "cache_prefix_tokens" || key == "shared_prefix_tokens") {
      const int v = ReadServeInt32(s, key.c_str());
      if (v < 0) throw std::runtime_error(key + " must be nonnegative");
      if (key == "cache_prefix_tokens") req.cache_prefix_tokens = v;
      else req.shared_prefix_tokens = v;
    } else if (key == "draft_q") {
      (void)s.Real();
    } else if (key == "draft_head" || key == "rope") {
      (void)s.Str();
    } else if (key == "lookup") {
      req.lookup = ReadServeInt32(s, key.c_str());
    } else if (key == "lookup_min") {
      req.lookup_min = ReadServeInt32(s, key.c_str());
    } else if (key == "mtp_prefix" || key == "draft_adapt" || key == "draft_detail") {
      (void)ReadServeInt32(s, key.c_str());
    } else if (key == "tenant") {
      if (saw_tenant || !s.Peek('"')) {
        s.Skip();
        throw std::runtime_error("tenant must be 64 hex characters");
      }
      saw_tenant = true;
      const auto tenant = ParseTenantHex(s.Str());
      if (!tenant) throw std::runtime_error("tenant must be 64 hex characters");
      req.tenant = *tenant;
    } else if (key == "ablate") {
      const int v = ReadServeInt32(s, "ablate");
      if (v != 0 && v != 1) throw std::runtime_error("ablate must be 0 or 1");
      if (v == 1 && !crucible::AblateRequestMode()) {
        throw std::runtime_error("ablate requires CRUCIBLE_ABLATE_MODE=request");
      }
      req.ablate = (v == 1);
    } else if (phases.Read(key, s)) {
      // Apply patches after all base options are known.
    } else if (key == "constraint" || key == "constraint_from" || key == "top_logprobs" || key == "ablate_id" ||
               key == "loop_passes" || key == "loop_id" || key == "lora_ids" || key == "steer_ids") {
      s.Skip();
      throw std::runtime_error("glm5next serve: request feature \"" + key + "\" is not supported");
    } else {
      throw std::runtime_error("glm5next serve: unknown request field \"" + key + "\"");
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (req.max_tokens <= 0) {
    throw std::runtime_error("glm5next serve: max_tokens must be positive");
  }
  const auto base = SamplingOptionsFromRequest(req);
  if (const std::string err = base.Error(vocab); !err.empty()) throw std::runtime_error(err);
  phases.Apply(req.phases, base, vocab, crucible::kMaxRuntimeMoeTopK);
  if (req.phases.think_moe_end > int64_t(req.ids.size())) {
    throw std::runtime_error("think_moe_end exceeds prompt length");
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw std::runtime_error("penalty_prompt must be -1 or a prompt length");
  }
  if (req.ablate) req.tenant = crucible::AblatedTenant(req.tenant);
  return req;
}

inline Glm5NextServeCommand ParseGlm5NextBatchCommand(std::string_view line, int vocab, int max_layers) {
  Glm5NextServeCommand cmd;
  std::set<std::string> fields;
  std::string raw_request;
  bool has_request = false;
  st::Scanner s(line, "batch-cmd", /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate batch command field");
    s.Expect(':');
    if (key == "op") {
      cmd.op = s.Str();
    } else if (key == "cmd") {
      if (cmd.op.empty()) cmd.op = s.Str();
      else (void)s.Str();
    } else if (key == "request_id") {
      cmd.request_id = s.Uint();
    } else if (key == "every") {
      const uint64_t ev = s.Uint();
      if (ev < 1 || ev > uint64_t(std::max(1, max_layers))) {
        throw std::runtime_error("prefill interval out of layer range");
      }
      cmd.every = int(ev);
    } else if (key == "request") {
      const size_t start = s.pos();
      s.Skip();
      raw_request = std::string(line.substr(start, s.pos() - start));
      has_request = true;
    } else if (key == "request_ids") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (cmd.request_ids.size() >= size_t(kGlm5NextMaxServeStreams)) {
          throw std::runtime_error("batch command exceeds maximum streams");
        }
        cmd.request_ids.push_back(s.Uint());
        s.Separator(']');
      }
      s.Expect(']');
    } else {
      throw std::runtime_error("unknown batch command field: " + key);
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  if (cmd.op == "open") {
    if (fields != std::set<std::string>{"op", "request_id", "request"} || cmd.request_id == 0 || !has_request) {
      throw std::runtime_error("open requires a positive request_id and request object");
    }
    try {
      cmd.open_req = ParseGlm5NextServeRequest(raw_request, vocab, cmd.open_images);
    } catch (const std::exception& e) {
      cmd.open_error = e.what();
    }
  } else if (cmd.op == "step" || cmd.op == "verify_step") {
    const auto& ids = cmd.request_ids;
    if (fields != std::set<std::string>{"op", "request_ids"} || ids.empty() ||
        std::set<uint64_t>(ids.begin(), ids.end()).size() != ids.size() ||
        std::find(ids.begin(), ids.end(), 0) != ids.end()) {
      throw std::runtime_error("step and verify_step require unique positive request_ids");
    }
  } else if (cmd.op == "prefill" && fields.contains("request_ids")) {
    if (fields != std::set<std::string>{"op", "request_id", "request_ids", "every"} || cmd.request_id == 0 ||
        cmd.request_ids.empty()) {
      throw std::runtime_error("invalid interleaved prefill command");
    }
  } else if (cmd.op == "prefill" || cmd.op == "close" || cmd.op == "spec_step") {
    if (fields != std::set<std::string>{"op", "request_id"} || cmd.request_id == 0) {
      throw std::runtime_error(cmd.op + " requires a positive request_id");
    }
  } else if (cmd.op == "ping" || cmd.op == "shutdown") {
    if (fields.size() != 1) throw std::runtime_error(cmd.op + " takes no extra fields");
  } else {
    throw std::runtime_error("glm5next serve: unsupported batch op \"" + cmd.op + "\"");
  }
  return cmd;
}

inline std::string FormatGlm5NextBatchEventJson(const Event& ev, int slot_context_override) {
  const auto id = static_cast<unsigned long long>(ev.request_id);
  const auto gen = static_cast<unsigned long long>(ev.slot_generation);
  const int ctx = slot_context_override > 0 ? slot_context_override : ev.slot_context;
  if (ev.kind == CRUCIBLE_EVENT_OPENED) {
    return "{\"event\":\"opened\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"slot_context\":" + std::to_string(ctx) +
           ",\"cached_tokens\":" + std::to_string(static_cast<unsigned long long>(ev.cached_tokens)) + "}";
  }
  if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
    return "{\"event\":\"token\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"id\":" + std::to_string(ev.token) + "}";
  }
  if (ev.kind == CRUCIBLE_EVENT_DONE) {
    const unsigned long long pt = static_cast<unsigned long long>(ev.prompt_tokens);
    const unsigned long long ct = static_cast<unsigned long long>(ev.completion_tokens);
    const unsigned long long cached = static_cast<unsigned long long>(ev.cached_tokens);
    const unsigned long long prefill_toks = pt >= cached ? (pt - cached) : 0ull;
    char pf_s[64];
    char dc_s[64];
    std::snprintf(pf_s, sizeof(pf_s), "%.9f", std::isfinite(ev.prefill_seconds) ? std::max(0.0, ev.prefill_seconds) : 0.0);
    std::snprintf(dc_s, sizeof(dc_s), "%.9f", std::isfinite(ev.decode_seconds) ? std::max(0.0, ev.decode_seconds) : 0.0);
    std::string out;
    out.reserve(512);
    out += "{\"event\":\"done\",\"request_id\":";
    out += std::to_string(id);
    out += ",\"slot_generation\":";
    out += std::to_string(gen);
    out += ",\"prompt_tokens\":";
    out += std::to_string(pt);
    out += ",\"completion_tokens\":";
    out += std::to_string(ct);
    out += ",\"finish_reason\":\"";
    out += (ev.stopped ? "stop" : "length");
    out += "\",\"prefill_seconds\":";
    out += pf_s;
    out += ",\"decode_seconds\":";
    out += dc_s;
    out += ",\"cache_hit\":";
    out += (cached ? "true" : "false");
    out += ",\"cached_tokens\":";
    out += std::to_string(cached);
    out += ",\"prefill_tokens\":";
    out += std::to_string(prefill_toks);
    char cache_stats[176];
    std::snprintf(cache_stats, sizeof(cache_stats),
                  ",\"cache_bytes\":%zu,\"restore_seconds\":%.9f,\"capture_seconds\":%.9f,\"slot_context\":",
                  ev.cache_bytes, ev.restore_seconds, ev.capture_seconds);
    out += cache_stats;
    out += std::to_string(ctx);
    if (ev.slot_device_bytes) {
      out += R"(,"slot_device_bytes":)" + std::to_string(ev.slot_device_bytes);
      out += R"(,"slot_checkpoint_bytes":)" + std::to_string(ev.slot_checkpoint_bytes);
    }
    if (ev.has_draft) {
      out += ",\"draft_proposed\":";
      out += std::to_string(ev.draft_proposed);
      out += ",\"draft_accepted\":";
      out += std::to_string(ev.draft_accepted);
      out += ",\"spec_steps\":";
      out += std::to_string(ev.draft_steps);
    }
    out += "}";
    return out;
  }
  return "{\"event\":\"error\",\"request_id\":" + std::to_string(id) + ",\"slot_generation\":" + std::to_string(gen) +
         ",\"error\":" + JsonQuote(ev.message) + ",\"recoverable\":true}";
}

inline std::string FormatGlm5NextBatchEndJson(const std::string& op, std::optional<size_t> cursor, double engine_s) {
  char sec[64];
  std::snprintf(sec, sizeof(sec), "%.6f", std::max(0.0, engine_s));
  std::string out = "{\"event\":\"batch_end\",\"op\":" + JsonQuote(op);
  if (cursor) out += ",\"cursor\":" + std::to_string(*cursor);
  out += ",\"engine_s\":";
  out += sec;
  out += "}";
  return out;
}

class Glm5NextHostServe final : public ServeBackend {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&)>;

  Glm5NextHostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : sink_(std::move(sink)) {
    try {
      cfg_ = LoadValidatedConfig(config.checkpoint);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 1, f.what());
    }

    int ctx = std::min(262144, cfg_.geom.max_position_embeddings);
    int short_streams = 0;
    int short_ctx = 0;
    int prefill_rows = 0;
    int mtp_window = -1;
    SessionConfig sc;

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
        streams_ = ParseStrictIntArg(need_val("--streams"), 1, kGlm5NextMaxServeStreams, "--streams");
      } else if (a == "--short-streams") {
        short_streams = ParseStrictIntArg(need_val("--short-streams"), 0, kGlm5NextMaxServeStreams, "--short-streams");
      } else if (a == "--short-ctx") {
        short_ctx = ParseStrictIntArg(need_val("--short-ctx"), 1, cfg_.geom.max_position_embeddings, "--short-ctx");
      } else if (a == "--prefill") {
        prefill_rows = ParseStrictIntArg(need_val("--prefill"), 0, kGlm5NextMaxPrefillRows, "--prefill");
      } else if (a == "--vision") {
        vision_enabled_ = ParseStrictIntArg(need_val("--vision"), 0, 1, "--vision") == 1;
      } else if (a == "--session-replay") {
        (void)ParseStrictIntArg(need_val("--session-replay"), 0, 1, "--session-replay");
      } else if (a == "--slot-resume") {
        (void)ParseStrictIntArg(need_val("--slot-resume"), 0, 1, "--slot-resume");
      } else if (a == "--slot-checkpoints") {
        sc.slot_checkpoints = ParseStrictIntArg(need_val("--slot-checkpoints"), 0, 1, "--slot-checkpoints") == 1;
      } else if (a == "--cache-probation") {
        sc.cache_probation = ParseStrictIntArg(need_val("--cache-probation"), 0, 1, "--cache-probation");
      } else if (a == "--cache-idle-minutes") {
        sc.cache_idle_minutes = ParseStrictIntArg(need_val("--cache-idle-minutes"), 1, 10080, "--cache-idle-minutes");
      } else if (a == "--state-disk-gib") {
        (void)ParseStrictIntArg(need_val("--state-disk-gib"), 1, 65536, "--state-disk-gib");
      } else if (a == "--state-disk-write-gib-per-day") {
        (void)ParseStrictIntArg(need_val("--state-disk-write-gib-per-day"), 0, 65536, "--state-disk-write-gib-per-day");
      } else if (a == "--state-disk-write-delay-ms") {
        (void)ParseStrictIntArg(need_val("--state-disk-write-delay-ms"), 0, 60000, "--state-disk-write-delay-ms");
      } else if (a == "--mtp-window") {
        mtp_window = ParseStrictIntArg(need_val("--mtp-window"), 0, kGlm5NextMaxMtpWindow, "--mtp-window");
      } else if (a == "--conversation-cache-mib") {
        sc.cache_mib = ParseStrictIntArg(need_val("--conversation-cache-mib"), 0, 131072, "--conversation-cache-mib");
      } else if (a == "--host-reserve-mib") {
        sc.host_reserve_mib = ParseStrictIntArg(need_val("--host-reserve-mib"), 1024, 131072, "--host-reserve-mib");
      } else if (a == "--state-dir" || a == "--fit") {
        (void)need_val(a.c_str());
      } else if (a == "--no-mtp") {
        mtp_window = 0;
      } else if (a == "--batched") {
        continue;
      } else {
        throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: unsupported flag " + a);
      }
    }

    if (short_streams >= streams_ && short_streams > 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-streams must be < --streams");
    }
    if (short_ctx > 0 && short_streams == 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-ctx requires --short-streams > 0");
    }
    if (short_streams > 0 && (short_ctx <= 0 || short_ctx >= ctx)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "glm5next serve: --short-ctx must be in 1..ctx-1");
    }

    if (prefill_rows <= 0) prefill_rows = std::min(2048, std::max(1, ctx));

    LoadConfig lc;
    lc.checkpoint = config.checkpoint;
    lc.context = ctx;
    lc.prefill_rows = prefill_rows;
    lc.mtp_window = mtp_window;
    try {
      engine_ = factory ? factory(lc) : std::make_unique<Glm5NextHostEngine>(lc);
      info_ = engine_->Info();
      sc.slots = streams_;
      slot_contexts_.assign(size_t(streams_), info_.context);
      std::fill_n(slot_contexts_.end() - short_streams, short_streams, short_ctx);
      sc.slot_contexts = slot_contexts_;
      session_ = engine_->CreateSession(sc);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 2, f.what());
    }

    slot_busy_.assign(size_t(streams_), false);
    std::string slot_ctxs = "[";
    for (int i = 0; i < streams_; ++i) {
      if (i > 0) slot_ctxs += ',';
      slot_ctxs += std::to_string(slot_contexts_[size_t(i)]);
    }
    slot_ctxs += ']';

    const auto slot_bytes = crucible::glm5next::PlanGlm5NextSlotBytes(cfg_, info_.context).TotalBytes();
    const bool ready_vision = cfg_.has_vision && vision_enabled_;
    const std::string ready =
        std::string(R"({"event":"ready","protocol":"batch-v1","family":"glm5next","vocab":)") +
        std::to_string(info_.vocab) + R"(,"context":)" + std::to_string(info_.context) + R"(,"eos":)" +
        std::to_string(info_.eos) + R"(,"layers":)" + std::to_string(info_.layers) + R"(,"streams":)" +
        std::to_string(streams_) + R"(,"prefill_rows":)" + std::to_string(info_.prefill_rows) +
        R"(,"slot_contexts":)" + slot_ctxs + R"(,"slot_bytes":)" + std::to_string(slot_bytes) +
        R"(,"has_vision":)" + (ready_vision ? "true" : "false") +
        R"(,"output_sampling":1,"tool_sampling":1,"think_moe_top_k_max":)" +
        std::to_string(crucible::glm5next::Glm5NextMaxThinkingTopK(cfg_.geom)) +
        (info_.ablate_request ? R"(,"ablate_request":1)" : "") +
        R"(,"ping":true,"cache_tail":false,"prefill_interleave":false,"line_bytes":)" + std::to_string(kGlm5NextServeLineBytes) +
        R"(,"model":{"arch":"glm5_next","vocab":)" + std::to_string(info_.vocab) + R"(,"eos":)" +
        std::to_string(info_.eos) + R"(,"layers":)" + std::to_string(info_.layers) + R"(,"hidden":)" +
        std::to_string(info_.hidden) + "}}";
    Emit(ready);
  }

  std::optional<int> Command(std::string_view line) override {
    if (finished_) return std::nullopt;
    const double start_s = SteadyNowSeconds();
    std::string op;
    std::optional<size_t> cursor;
    bool open_recoverable = false;
    try {
      if (line.size() > size_t(kGlm5NextServeLineBytes)) {
        throw std::runtime_error("request exceeds the serve JSON-line limit");
      }
      const Glm5NextServeCommand cmd = ParseGlm5NextBatchCommand(line, info_.vocab, info_.layers);
      op = cmd.op;
      if (op == "ping") {
        Emit(FormatGlm5NextBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }
      if (op == "shutdown") {
        finished_ = true;
        Emit(FormatGlm5NextBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }

      Events events;
      if (op == "open") {
        open_recoverable = true;
        if (cmd.open_error) throw std::runtime_error(*cmd.open_error);
        OpenRequest req = *cmd.open_req;
        if (req.ablate && !info_.ablate_request) {
          throw Failure(CRUCIBLE_E_REFUSED,
                        "glm5next serve: ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
        }
        if (!cmd.open_images.empty()) {
          if (!vision_enabled_) {
            throw Failure(CRUCIBLE_E_REFUSED, "glm5next serve: request contains images but --vision 1 is not enabled");
          }
          ValidateGlm5NextImages(cmd.open_images, req.ids, cfg_);
          // Image placeholders alone do not identify their embeddings.
          req.cache_control = "bypass";
        }
        if (active_.contains(cmd.request_id)) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: duplicate active request_id");
        }
        const uint64_t need = req.max_tokens > 0 ? (uint64_t(req.ids.size()) + uint64_t(req.max_tokens) - 1u)
                                                 : uint64_t(req.ids.size());
        const int slot_idx = FindSmallestFreeSlot(need);
        if (slot_idx < 0) {
          throw Failure(CRUCIBLE_E_REFUSED, "glm5next serve: no free slot fits the requested prompt and max_tokens");
        }
        const int slot_ctx = slot_contexts_[size_t(slot_idx)];
        req.slot_context = slot_ctx;
        ValidateOpenRequest(req, cfg_.geom, slot_ctx);
        events = session_->Open(cmd.request_id, req);
        if (!cmd.open_images.empty()) {
          if (auto* v_sess = dynamic_cast<Glm5NextSessionBase*>(session_.get())) {
            v_sess->AttachImages(cmd.request_id, cmd.open_images);
          }
        }
        slot_busy_[size_t(slot_idx)] = true;
        active_[cmd.request_id] = ActiveSlot{slot_idx, slot_ctx, req.ids.size()};
      } else if (op == "prefill") {
        if (!cmd.request_ids.empty()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: interleaved prefill is not supported");
        }
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: unknown request_id for prefill");
        }
        events = dynamic_cast<Glm5NextSessionBase&>(*session_).PrefillChunk(
            cmd.request_id, it->second.prompt_len, cursor);
      } else if (op == "step") {
        events = session_->Step(cmd.request_ids);
      } else if (op == "verify_step") {
        events = session_->VerifyStep(cmd.request_ids);
      } else if (op == "spec_step") {
        events = session_->SpecStep(cmd.request_id);
      } else if (op == "close") {
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "glm5next serve: unknown request_id for close");
        }
        session_->Close(cmd.request_id);
        ReleaseSlot(cmd.request_id);
      }

      for (const Event& ev : events) {
        int slot_ctx = ev.slot_context;
        if (auto it = active_.find(ev.request_id); it != active_.end()) {
          slot_ctx = it->second.slot_ctx;
        }
        Emit(FormatGlm5NextBatchEventJson(ev, slot_ctx));
        if (ev.kind == CRUCIBLE_EVENT_DONE || ev.kind == CRUCIBLE_EVENT_ERROR) {
          ReleaseSlot(ev.request_id);
        }
      }
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::exception& err) {
      const bool recoverable = open_recoverable && (!session_ || !session_->Poisoned());
      Emit("{\"event\":\"error\",\"error\":" + JsonQuote(err.what()) + ",\"recoverable\":" +
           (recoverable ? "true" : "false") + "}");
    }
    Emit(FormatGlm5NextBatchEndJson(op.empty() ? std::string("invalid") : op, cursor, SteadyNowSeconds() - start_s));
    if (session_ && session_->Poisoned()) {
      finished_ = true;
      return 1;
    }
    return std::nullopt;
  }

  int Finish() override {
    finished_ = true;
    return session_ && session_->Poisoned() ? 1 : 0;
  }

 private:
  struct ActiveSlot {
    int slot_idx = -1;
    int slot_ctx = 0;
    size_t prompt_len = 0;
  };

  int FindSmallestFreeSlot(uint64_t need) const noexcept {
    int best_idx = -1;
    int best_ctx = std::numeric_limits<int>::max();
    for (int s = 0; s < int(slot_contexts_.size()); ++s) {
      if (slot_busy_[size_t(s)]) continue;
      const int c = slot_contexts_[size_t(s)];
      if (uint64_t(c) >= need && c < best_ctx) {
        best_ctx = c;
        best_idx = s;
      }
    }
    return best_idx;
  }

  void ReleaseSlot(uint64_t id) noexcept {
    auto it = active_.find(id);
    if (it == active_.end()) return;
    if (it->second.slot_idx >= 0 && size_t(it->second.slot_idx) < slot_busy_.size()) {
      slot_busy_[size_t(it->second.slot_idx)] = false;
    }
    active_.erase(it);
  }

  void Emit(std::string_view line) {
    if (sink_) sink_(line);
  }

  crucible::glm5next::Glm5NextConfig cfg_;
  LineSink sink_;
  int streams_ = 1;
  bool vision_enabled_ = false;
  bool finished_ = false;
  EngineInfo info_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  std::vector<int> slot_contexts_;
  std::vector<bool> slot_busy_;
  std::map<uint64_t, ActiveSlot> active_;
};

}  // namespace crucible::ffi::glm5next
