// SPDX-License-Identifier: Apache-2.0
// Pure-host Meta Muse-Glimmer-1.5-30B backend for the Crucible C ABI (backend.h / crucible_plugin_v1.h).
// Validates config.json (IsMuseGlimmerCheckpoint) and checkpoint tensors (ValidatePack) fail-closed.
// Executes dense or EXL3 host checkpoints via cpu_forward.h and dflash_cpu_forward.h so
// libcrucible_muse_glimmer_host.so can be tested end-to-end through dlopen, crucible_plugin_v1,
// and the full batch-v1 serve protocol on CPU-only hosts without ROCm.
#pragma once

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/muse_glimmer/cpu_forward.h"
#include "../model/muse_glimmer/dflash_cpu_forward.h"
#include "../model/muse_glimmer/dflash_geometry.h"
#include "../model/muse_glimmer/dflash_pack.h"
#include "../model/muse_glimmer/family.h"
#include "../model/muse_glimmer/geometry.h"
#include "../model/muse_glimmer/pack_reader.h"
#include "../model/muse_glimmer/state.h"
#include "../runtime/dflash_tree.h"
#include "../runtime/fatal.h"
#include "../runtime/pixel_staging.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/sha256.h"
#include "backend.h"
#include "plugin_batch_serve.h"
#include "full_kv_session.h"

namespace crucible::ffi::muse_glimmer {

static_assert(crucible::muse_glimmer::kMuseKvPageTokens == kKvPageTokens);
inline constexpr int kMuseMaxServeStreams = 8;
inline constexpr int kMuseMaxSpecDrafts = 15;  // DFlash2 block_size=16 -> up to 15 proposals
inline constexpr int kMuseMaxPrefillRows = 2048;
inline constexpr int kMuseDefaultEotTokenId = 200008;  // <|eot|> in Muse-Glimmer-1.5-30B
inline constexpr std::string_view kMuseSessionLabel = "muse_glimmer session: ";

// Subtract only after checking the floor. Allocation sizes can be larger than available memory.
inline constexpr bool FitsHostReserve(uint64_t available, uint64_t bytes, uint64_t reserve) noexcept {
  return available >= reserve && bytes <= available - reserve;
}

using crucible::SteadyNowSeconds;

inline crucible::muse_glimmer::MuseGlimmerGeometry ResolveMuseGeometry(const std::string& dir) {
  if (!crucible::muse_glimmer::IsMuseGlimmerCheckpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "muse_glimmer plugin: checkpoint is not model_type \"muse_glimmer\": " + dir);
  }
  try {
    return crucible::muse_glimmer::ParseMuseGlimmerConfigJson(dir + "/config.json");
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("muse_glimmer plugin: ") + e.what());
  }
}

inline bool IsDefaultStopToken(const crucible::muse_glimmer::MuseGlimmerGeometry& g, int tok) noexcept {
  if (tok == g.eos) return true;
  if (g.vocab > kMuseDefaultEotTokenId && tok == kMuseDefaultEotTokenId) return true;
  return false;
}

inline int ResolveSlotContext(const OpenRequest& req, int session_context) {
  return ffi::ResolveSlotContext(req, session_context, kMuseSessionLabel);
}

inline void ValidateOpenRequest(const OpenRequest& req, int vocab, int slot_context) {
  ValidateCommonOpenRequest(req, vocab, slot_context, kMuseMaxSpecDrafts, /*max_route_k=*/0, kMuseSessionLabel);
}

inline int SampleMuseToken(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                           const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  return SampleHostToken("muse_glimmer", row_logits, vocab, opts, penalties, position);
}

// Trims draft proposals to valid vocab IDs, at most max_drafts, stopping before any stop token.
template <class StopFn>
inline std::vector<int> TrimSpecDrafts(const std::vector<int>& proposed, int max_drafts, int vocab, StopFn&& is_stop) {
  std::vector<int> out;
  const int lim = std::min(max_drafts, int(proposed.size()));
  out.reserve(size_t(std::max(0, lim)));
  for (int i = 0; i < lim; ++i) {
    const int tok = proposed[size_t(i)];
    if (tok < 0 || tok >= vocab) break;
    out.push_back(tok);
    if (is_stop(tok)) break;
  }
  return out;
}

struct SpecVerifyResult {
  std::vector<int> verified_tokens;
  int committed_rows = 0;
  int proposed = 0;
  int accepted_drafts = 0;
  bool done = false;
  bool stopped = false;
};

template <class DrawFn, class AddFn, class RemFn, class StopFn>
inline SpecVerifyResult VerifyDraftRows(const std::vector<int>& drafts, const float* verify_logits, int vocab,
                                        int remaining, DrawFn&& draw_row, AddFn&& add_prov, RemFn&& rem_prov,
                                        StopFn&& is_stop) {
  SpecVerifyResult res;
  res.proposed = int(drafts.size());
  std::vector<int> provisional;
  provisional.reserve(drafts.size());

  const int n_drafts = int(drafts.size());
  for (int k = 0; k < n_drafts; ++k) {
    const int target_tok = draw_row(size_t(k), verify_logits + size_t(k) * size_t(vocab), vocab);
    res.verified_tokens.push_back(target_tok);
    res.committed_rows = k + 1;
    const bool hit_stop = is_stop(target_tok);
    if (hit_stop || int(res.verified_tokens.size()) >= remaining) {
      res.done = true;
      res.stopped = hit_stop;
      for (int p : provisional) rem_prov(p);
      return res;
    }
    if (target_tok == drafts[size_t(k)]) {
      res.accepted_drafts += 1;
      add_prov(target_tok);
      provisional.push_back(target_tok);
    } else {
      for (int p : provisional) rem_prov(p);
      return res;
    }
  }

  // All drafts accepted: draw bonus token from row n_drafts.
  const int bonus_tok = draw_row(size_t(n_drafts), verify_logits + size_t(n_drafts) * size_t(vocab), vocab);
  res.verified_tokens.push_back(bonus_tok);
  res.committed_rows = n_drafts + 1;
  const bool hit_stop = is_stop(bonus_tok);
  if (hit_stop || int(res.verified_tokens.size()) >= remaining) {
    res.done = true;
    res.stopped = hit_stop;
  }
  for (int p : provisional) rem_prov(p);
  return res;
}

struct MuseImage {
  int offset = -1, height = 0, width = 0;
  std::string path, digest;
  std::vector<uint8_t> rgb;
  std::vector<float> embedding;
  int tokens = 0;
};

struct MuseOpen {
  OpenRequest request;
  std::vector<MuseImage> images;
};

inline void ParseImages(st::Scanner& s, const RequestDialect& dialect, std::vector<MuseImage>& images) {
  constexpr size_t kMaxImages = 256;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (images.size() >= kMaxImages) RefuseOpen(kMuseSessionLabel, "too many images");
    auto& img = images.emplace_back();
    using namespace crucible::muse_glimmer;
    crucible::muse_glimmer::detail::ReadVisionObject(s, {"offset", "height", "width", "digest", "path"}, [&](const std::string& key) {
      if (key == "offset") img.offset = ReadFieldInt(s, dialect, key);
      else if (key == "height") img.height = ReadFieldInt(s, dialect, key);
      else if (key == "width") img.width = ReadFieldInt(s, dialect, key);
      else if (key == "digest") img.digest = s.Str();
      else if (key == "path") img.path = s.Str();
      else RefuseOpen(kMuseSessionLabel, "unknown image field");
    });
    img.tokens = VisionGrid(img.height, img.width).tokens;
    s.Separator(']');
  }
  s.Expect(']');
}

inline void CheckImages(const MuseOpen& open, int hidden) {
  using namespace crucible::muse_glimmer;
  const auto& v = hidden == kTinyVision.text ? kTinyVision : kMuseVision;
  const auto& ids = open.request.ids;
  size_t end = 0, total = 0;
  for (const auto& image : open.images) {
    const size_t begin = size_t(image.offset);
    if (begin < end || begin > ids.size() || size_t(image.tokens) > ids.size() - begin) {
      RefuseOpen(kMuseSessionLabel, "image spans must be ordered, disjoint and inside the prompt");
    }
    end = begin + image.tokens;
    total += image.tokens;
    // Bound total staged RGB to about 37 MiB per active request, even with a million-token slot.
    if (total > 4 * v.max_tokens) RefuseOpen(kMuseSessionLabel, "images exceed 16384 prompt tokens");
    for (size_t i = begin; i < end; ++i) {
      if (ids[i] != v.image_id) RefuseOpen(kMuseSessionLabel, "image span must contain patch tokens");
    }
    if (image.path.empty() || image.path.front() != '/' || image.path.size() > 4096 ||
        image.path.find('\0') != std::string::npos || !SplitStagingPath(image.path) || !ParseTenantHex(image.digest)) {
      RefuseOpen(kMuseSessionLabel, "expected an absolute image path and a SHA-256 digest");
    }
  }
  if (size_t(std::ranges::count(ids, v.image_id)) != total) RefuseOpen(kMuseSessionLabel, "unmatched image tokens");
  if (std::ranges::find(ids, v.video_id) != ids.end()) RefuseOpen(kMuseSessionLabel, "video input is unsupported");
}

inline void HashImageInt(Sha256& hash, int value) {
  uint8_t bytes[4];
  for (int i = 0; i < 4; ++i) bytes[i] = uint8_t(uint32_t(value) >> (8 * i));
  hash.Update(bytes, sizeof(bytes));
}

inline void StageImage(MuseImage& image, Sha256& key) {
  // Read once from the checked descriptor. A rename after open must not change the encoder input.
  struct stat st{};
  st::FdGuard file = OpenBelowStaging(image.path, &st);
  const size_t bytes = crucible::muse_glimmer::VisionGrid(image.height, image.width).Bytes();
  if (file.Get() < 0 || st.st_size < 0 || size_t(st.st_size) != bytes) {
    RefuseOpen(kMuseSessionLabel, "expected a regular RGB image file with height * width * 3 bytes");
  }
  image.rgb.resize(bytes);
  for (size_t i = 0; i < bytes;) {
    const auto n = ::read(file.Get(), image.rgb.data() + i, bytes - i);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) RefuseOpen(kMuseSessionLabel, "cannot read complete RGB image");
    i += size_t(n);
  }
  Sha256 content;
  HashImageInt(content, image.height);
  HashImageInt(content, image.width);
  content.Update(image.rgb.data(), bytes);
  const auto digest = content.Digest();
  if (ParseTenantHex(image.digest) != digest) RefuseOpen(kMuseSessionLabel, "image digest mismatch");
  HashImageInt(key, image.offset);
  key.Update(digest.data(), digest.size());
}

inline void StageImages(MuseOpen& open) {
  // Partition the existing cache by tenant and the complete ordered list of (offset, shape + RGB digest).
  // Include the count for text requests on vision sessions. Token IDs used for sampling never change.
  Sha256 key;
  key.Update(open.request.tenant.data(), open.request.tenant.size());
  HashImageInt(key, int(open.images.size()));
  for (auto& image : open.images) StageImage(image, key);
  open.request.tenant = key.Digest();
}

template <class State>
struct MuseRequest {
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  sampling::Options sampling_opts;
  sampling::PenaltyHistory penalties;
  State state;
  bool prefilled = false;
  int last_token = 0;
  int generated = 0;
  int cached_tokens = 0;
  std::vector<int> kv_tokens;
  FullKvLease lease;
  const std::vector<int>& PromptKeys() const { return req.ids; }
  size_t cache_bytes = 0;
  double restore_seconds = 0.0;
  double capture_seconds = 0.0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;

  template <class... StateArgs>
  MuseRequest(uint64_t req_id, uint64_t gen, OpenRequest r, int vocab, StateArgs&&... args)
      : id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(SamplingOptionsFromRequest(req)),
        penalties(sampling::RequestPenalties(req.ids, sampling_opts, vocab)),
        state(std::forward<StateArgs>(args)...) {
    kv_tokens.reserve(req.ids.size());
  }

  std::vector<MuseImage> images;

  template<class Encode>
  std::vector<crucible::muse_glimmer::VisionSpan> ChunkImages(size_t n, int hidden, Encode encode) {
    std::vector<crucible::muse_glimmer::VisionSpan> spans;
    const size_t pos = state.pos;
    for (auto& img : images) {
      const size_t start = img.offset, end = start + img.tokens;
      const size_t left = std::max(pos, start), right = std::min(pos + n, end);
      if (left >= right) continue;
      if (img.embedding.empty()) {
        img.embedding = encode(img);
        if (img.embedding.size() != size_t(img.tokens) * hidden) throw std::runtime_error("invalid image row count");
        std::vector<uint8_t>().swap(img.rgb);
      }
      auto rows = std::span<const float>(img.embedding).subspan((left - start) * hidden, (right - left) * hidden);
      spans.push_back({left - pos, rows});
    }
    return spans;
  }

  void ReleaseConsumedImages() {
    // Forward has synchronized the stream, so no pending copy references these rows.
    if (!images.empty()) std::erase_if(images, [&](const auto& img) { return img.offset + img.tokens <= state.pos; });
  }

  void AppendKv(std::span<const int> tokens) {
    kv_tokens.insert(kv_tokens.end(), tokens.begin(), tokens.end());
  }

  void AppendTreeKv(const dflash::Tree& tree, const dflash::TreePaths& paths, int last) {
    const int depth = int(paths.depth[last]);
    for (int j = 0; j <= depth; ++j) kv_tokens.push_back(tree.tokens[size_t(paths.key[last][j])]);
  }

  void Commit(int tok) {
    last_token = tok;
    ++generated;
    if (sampling_opts.Penalized()) penalties.Add(tok);
  }

  bool IsStop(const crucible::muse_glimmer::MuseGlimmerGeometry& g, int tok) const noexcept {
    if (req.default_stop && IsDefaultStopToken(g, tok)) return true;
    return std::find(req.stop_ids.begin(), req.stop_ids.end(), tok) != req.stop_ids.end();
  }

  template <class StopFn>
  SpecVerifyResult VerifyHostDraftRows(const std::vector<int>& drafts, const float* logits, int vocab,
                                       int remaining, StopFn&& is_stop) {
    const uint64_t base_pos = uint64_t(req.ids.size()) + uint64_t(generated);
    auto draw = [&](size_t row, const float* values, int v) {
      return SampleMuseToken(values, v, sampling_opts, penalties, base_pos + row);
    };
    auto add = [&](int tok) { if (penalties.Active()) penalties.Add(tok); };
    auto remove = [&](int tok) { if (penalties.Active()) penalties.Remove(tok); };
    return VerifyDraftRows(drafts, logits, vocab, remaining, draw, add, remove, is_stop);
  }

  bool FillVerifyParams(int n_rows, uint64_t* seeds, uint64_t* positions, float* temps) const noexcept {
    const uint64_t base_pos = uint64_t(req.ids.size()) + uint64_t(generated);
    const float t = float(sampling_opts.temperature);
    for (int i = 0; i < n_rows; ++i) {
      seeds[i] = sampling_opts.seed;
      positions[i] = base_pos + uint64_t(i);
      temps[i] = t;
    }
    return t > 0.0f;
  }

  // state.pos includes restored rows and advances only on this request's forward passes.
  std::vector<int> NextPrefillChunk(int rows) const {
    const size_t end = std::min(req.ids.size(), size_t(state.pos) + size_t(rows));
    return {req.ids.begin() + state.pos, req.ids.begin() + std::ptrdiff_t(end)};
  }
};

class MuseSessionBase : public SessionBackend {
 public:
  // Text-only sessions implement Open. Never discard image input on their behalf.
  virtual Events OpenWithImages(uint64_t id, const OpenRequest& request, std::vector<MuseImage> images) {
    if (!images.empty()) RefuseOpen(kMuseSessionLabel, "this session does not support images");
    return Open(id, request);
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int, const PartCallback&) final {
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: interleaved prefill is not supported");
    }
    size_t cursor = 0;
    return PrefillChunk(id, cursor);
  }

  // batch-v1 needs the absolute position even when sampling releases the request.
  virtual Events PrefillChunk(uint64_t id, size_t& cursor, size_t* restored = nullptr) = 0;

 protected:
  template <class Request>
  Request& PrefillRequest(std::map<uint64_t, Request>& requests, uint64_t id) const {
    if (Poisoned()) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer session: poisoned");
    auto it = requests.find(id);
    if (it == requests.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: unknown request");
    if (it->second.prefilled) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: already prefilled");
    return it->second;
  }
};

using MuseHostRequest = MuseRequest<crucible::muse_glimmer::MuseGlimmerCpuState>;

template <class Request>
class MusePagedSession : public FullKvSession<MuseSessionBase, Request> {
 public:
  Events PrefillChunk(uint64_t id, size_t& cursor, size_t* restored = nullptr) final {
    auto& r = this->PrefillRequest(this->requests_, id);
    try {
      const size_t hit = this->TryLateRestore(r);
      if (restored) *restored = hit;
      const double t0 = SteadyNowSeconds();
      const auto slice = r.NextPrefillChunk(this->PrefillLimit(r, this->Info().pass_rows));
      const bool last = size_t(r.state.pos) + slice.size() == r.req.ids.size();
      const auto logits = ForwardPrefill(r, slice, last);
      r.ReleaseConsumedImages();
      r.AppendKv(slice);
      this->AfterPrefill(r);
      r.prefill_seconds += std::max(0.0, SteadyNowSeconds() - t0);
      cursor = size_t(r.state.pos);
      if (!last) return {};
      if (logits.size() != size_t(r.state.geom.vocab))
        throw std::runtime_error("muse_glimmer prefill: unexpected last-row logits size");
      r.prefilled = true;
      return this->Complete(FinishPrefill(r, logits));
    } catch (...) {
      this->poisoned_ = true;
      throw;
    }
  }

 private:
  virtual std::vector<float> ForwardPrefill(Request&, const std::vector<int>&, bool last) = 0;
  virtual Events FinishPrefill(Request&, const std::vector<float>&) = 0;
};

class MuseGlimmerHostSession final : public MusePagedSession<MuseHostRequest> {
 public:
  MuseGlimmerHostSession(const crucible::muse_glimmer::HostModelWeights& weights, int slots, int context,
                         int prefill_rows, int cache_mib, std::vector<float>* last_logits,
                         const crucible::muse_glimmer::HostVisionWeights* vision = nullptr,
                         const SessionConfig& sc = {}, const std::string& identity = {})
      : vision_(vision), weights_(weights), info_{slots, context, prefill_rows, prefill_rows}, last_logits_(last_logits) {
    InitPool(FullKvShape(weights.geom, context, sizeof(float)), sc, slots, cache_mib, identity);
  }

  SessionInfo Info() const override { return info_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer host session: poisoned");
    const int slot_ctx = ResolveSlotContext(request, info_.context);
    ValidateOpenRequest(request, weights_.geom.vocab, slot_ctx);
    return Admit(Start(id, next_generation_++, request, slot_ctx, weights_.geom.vocab, weights_.geom, slot_ctx, true));
  }

  Events OpenWithImages(uint64_t id, const OpenRequest& request, std::vector<MuseImage> images) override {
    if (!vision_) RefuseOpen(kMuseSessionLabel, "vision is disabled");
    // The verified image key is already part of the tenant before Open restores any KV rows.
    auto opened = Open(id, request);
    requests_.at(id).images = std::move(images);
    return opened;
  }

  std::vector<float> ForwardPrefill(MuseHostRequest& r, const std::vector<int>& slice, bool) override {
    const auto spans = r.ChunkImages(slice.size(), weights_.geom.hidden, [&](const MuseImage& img) {
      return crucible::muse_glimmer::EncodeVisionCpu(*vision_, img.height, img.width, img.rgb);
    });
    return crucible::muse_glimmer::ForwardTokensCpu(weights_, slice, r.state, false, false, nullptr, nullptr, spans);
  }

  Events FinishPrefill(MuseHostRequest& r, const std::vector<float>& logits) override {
    if (last_logits_) *last_logits_ = logits;
    return EmitSampled(r, logits.data(), weights_.geom.vocab);
  }

  Events RunStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer host session: poisoned");
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: empty step ids");
    Events out;
    std::vector<float> step_logits;
    bool mutated = false;
    try {
      for (uint64_t id : ids) {
        auto it = requests_.find(id);
        if (it == requests_.end() || !it->second.prefilled) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: invalid request in step");
        }
        auto& r = it->second;
        const double t0 = SteadyNowSeconds();
        mutated = true;
        const int tok_in[1] = {vision_ ? vision_->geom.TargetToken(r.last_token) : r.last_token};
        auto logits = crucible::muse_glimmer::ForwardTokensCpu(weights_, tok_in, r.state, false);
        r.kv_tokens.push_back(r.last_token);
        r.decode_seconds += std::max(0.0, SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        auto evs = EmitSampled(r, logits.data(), weights_.geom.vocab);
        out.insert(out.end(), evs.begin(), evs.end());
      }
      if (last_logits_) *last_logits_ = std::move(step_logits);
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

 private:
  Events EmitSampled(MuseHostRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      out.push_back(DoneEvent(r, false, r.state.max_ctx));
      return out;
    }
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = SampleMuseToken(row_logits, vocab, r.sampling_opts, r.penalties, draw_pos);
    r.Commit(tok);
    const bool stopped = r.IsStop(weights_.geom, tok);

    out.push_back(TokenEvent(r, tok, r.state.max_ctx));

    if (stopped || r.generated >= r.req.max_tokens) out.push_back(DoneEvent(r, stopped, r.state.max_ctx));
    return out;
  }

  const crucible::muse_glimmer::HostVisionWeights* vision_;
  const crucible::muse_glimmer::HostModelWeights& weights_;
  SessionInfo info_;
  std::vector<float>* last_logits_ = nullptr;
  uint64_t next_generation_ = 1;
};

class MuseGlimmerHostEngine final : public EngineBackend {
 public:
  explicit MuseGlimmerHostEngine(const LoadConfig& config) {
    geom_ = ResolveMuseGeometry(config.checkpoint);
    if (config.context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "muse_glimmer plugin: requested context must be positive, got " + std::to_string(config.context));
    }
    const int ctx = config.context > 0 ? config.context : geom_.max_context;
    if (ctx <= 0 || ctx > geom_.max_context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer plugin: requested context exceeds maximum");
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      identity_ = FullKvPackIdentity(config.checkpoint, ck);
      summary_ = crucible::muse_glimmer::ValidatePack(ck, geom_);
      if (config.vision) {
        using namespace crucible::muse_glimmer;
        const auto v = ParseVisionConfig(ReadConfigFileBounded(config.checkpoint + "/config.json"), geom_);
        if (geom_.hidden > 1024) ValidateVisionPack(ck, v);
        else vision_ = std::make_unique<HostVisionWeights>(LoadVisionWeights(ck, v));
        info_.has_vision = bool(vision_);
      }
      // Host CPU plugin loads tiny/dense checkpoints (and small EXL3 test checkpoints) cleanly.
      if (geom_.hidden <= 1024) {
        host_weights_ = std::make_unique<crucible::muse_glimmer::HostModelWeights>(
            crucible::muse_glimmer::LoadHostModelWeights(ck, geom_));
      }
    } catch (const Failure&) {
      throw;
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_ENGINE, e.what());
    }
    if (config.prefill_rows < 0 || config.prefill_rows > kMuseMaxPrefillRows) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "muse_glimmer plugin: prefill_rows out of range [0, " + std::to_string(kMuseMaxPrefillRows) + "]");
    }
    info_.vocab = geom_.vocab;
    info_.context = ctx;
    info_.prefill_rows = config.prefill_rows > 0 ? config.prefill_rows : 256;
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (!host_weights_) {
      throw Failure(CRUCIBLE_E_CONFIG,
                    "muse_glimmer host plugin: 30B checkpoints require the HIP GPU build of libcrucible_muse_glimmer.so");
    }
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<MuseGlimmerHostSession>(*host_weights_, slots, info_.context, info_.prefill_rows,
                                                    config.cache_mib, &last_logits_, vision_.get(), config, identity_);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host plugin: CopyLogits row range out of bounds");
    }
    const size_t vocab = size_t(info_.vocab);
    std::copy_n(last_logits_.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
  }

  int LogitRows() const override {
    return info_.vocab > 0 ? int(last_logits_.size() / size_t(info_.vocab)) : 0;
  }

 private:
  std::string identity_;
  crucible::muse_glimmer::MuseGlimmerGeometry geom_;
  crucible::muse_glimmer::PackSummary summary_;
  std::unique_ptr<crucible::muse_glimmer::HostVisionWeights> vision_;
  std::unique_ptr<crucible::muse_glimmer::HostModelWeights> host_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

// ---- batch-v1 Serve Loop ----------------------------------------------------------------------

inline constexpr std::string_view kMuseUnsupportedFields[] = {"constraint", "constraint_from", "top_logprobs", "ablate",
                                                              "ablate_id",  "lora_ids",        "steer_ids"};

// This family has no phase fields and no request ablation, so the serve and the session derive no tenant.
inline constexpr PluginServeCaps kMuseServeCaps{
    .family = "muse_glimmer",
    .arch = "muse_glimmer",
    .request = {.label = "muse_glimmer serve: ",
                .max_spec = kMuseMaxSpecDrafts,
                .phases = false,
                .unsupported = kMuseUnsupportedFields},
    .unnamed_op = ""};

enum class DraftMode { Linear, Tree, Adaptive, Ragged };

class MuseGlimmerHostServe final : public PluginBatchServe<MuseGlimmerHostServe> {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&, const std::string&, DraftMode)>;
  static constexpr const PluginServeCaps& kCaps = kMuseServeCaps;

  MuseGlimmerHostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : PluginBatchServe(std::move(sink)) {
    constexpr int kMaxContext = crucible::muse_glimmer::kMuseGlimmer15_30B.max_context;
    constexpr CommonServeLimits kLimits{.max_context = kMaxContext,
                                        .max_streams = kMuseMaxServeStreams,
                                        .max_short_streams = kMuseMaxServeStreams,
                                        .max_prefill = kMuseMaxPrefillRows};
    PluginServeStart start;
    bool adaptive = false, ragged = false;
    start.load.checkpoint = config.checkpoint;
    start.load.prefill_rows = 0;
    start.session.cache_mib = 2048;
    ServeArgs args(kCaps.family, config.args);
    while (args.Next()) {
      if (ParseCommonServeFlag(args, kLimits, start) || ParseDraftServeFlag(args, kCaps.family, bool(factory), start)) {
      } else if (args.Is("--dflash-adaptive")) {
        adaptive = true;
      } else if (args.Is("--dflash-ragged")) {
        ragged = true;
      } else if (args.Is("--vision")) {
        start.load.vision = args.Switch();
      } else if (args.Is("--cache-mib") || args.Is("--conversation-cache-mib")) {
        start.session.cache_mib = args.Int(0, 65536);
      } else if (args.Is("--host-reserve-mib")) {
        start.session.host_reserve_mib = start.load.host_reserve_mib = args.Int(0, 131072);
      } else if (ParsePagedServeFlag(args, start)) {
        continue;
      } else if (IsIgnoredFlag(args.Flag())) {
        (void)args.Value();
      } else {
        args.Refuse("unknown argument: " + args.Flag());
      }
    }
    if (ragged && (start.draft_dir.empty() || start.draft_tree || adaptive)) {
      args.Refuse("--dflash-ragged requires linear --dflash without --dflash-adaptive");
    }
    if (adaptive && (start.draft_dir.empty() || start.draft_tree)) {
      args.Refuse("--dflash-adaptive requires --dflash without --dflash-tree");
    }
    if (start.draft_tree && start.draft_dir.empty()) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "muse_glimmer: --dflash-tree requires --dflash");
    }
    CheckShortStreams(kCaps.family, start, "strictly less than --streams");
    start.session.slots = start.streams;
    CheckPagedServeStart(kCaps.family, start.session);
    StartEngine(
        [&]() -> std::unique_ptr<EngineBackend> {
          DraftMode mode = start.draft_tree ? DraftMode::Tree : DraftMode::Linear;
          if (adaptive) mode = DraftMode::Adaptive;
          if (ragged) mode = DraftMode::Ragged;
          if (factory) return factory(start.load, start.draft_dir, mode);
          return std::make_unique<MuseGlimmerHostEngine>(start.load);
        },
        start.session, [](const EngineInfo&) {});
    CheckShortContext(kCaps.family, start, info_.context, "below --ctx");
    const auto contexts = SplitSlotContexts(start, info_.context);
    slots_ = SlotTable(contexts);
    Emit(FormatReadyHead(kCaps, info_, info_.context, contexts) +
         R"(,"ping":true,"cache_tail":false,"kv_pool":true,"kv_pool_release":true,"cache_breakpoints":true)" +
         (info_.has_vision ? R"(,"has_vision":true)" : "") + FormatReadyTail(kCaps, info_));
  }

  int Finish() override {
    session_->Settle();
    return ExitStatus();
  }

 private:
  friend class PluginBatchServe<MuseGlimmerHostServe>;

  // The host passes these to every family. Each takes a value, and this engine has no use for it.
  static bool IsIgnoredFlag(std::string_view flag) {
    constexpr std::string_view kIgnored[] = {"--profile", "--admission-reserve-mib", "--fit", "--kv-cache-dtype"};
    return std::ranges::find(kIgnored, flag) != std::end(kIgnored);
  }

  static void ParseCommand(std::string_view line, BatchEnvelope& cmd) {
    cmd = ParseStrictBatchEnvelope(line, {.label = kCaps.request.label,
                                          .max_ids = kMuseMaxServeStreams,
                                          .max_every = 51,
                                          .every_text = "prefill interval must be 1 to 51 layers", .kv_pool = true});
  }
  MuseOpen ParseOpen(std::string_view json) const {
    MuseOpen open;
    open.request = ParsePluginOpenRequest(kCaps, json, info_.vocab, 0, [&](const std::string& key, st::Scanner& s, auto&) {
      if (key != "images") return false;
      if (!info_.has_vision) RefuseOpen(kCaps.request.label, "image inputs require --vision 1");
      ParseImages(s, kCaps.request, open.images);
      return true;
    });
    return open;
  }
  void CheckOpen(const MuseOpen& open) const {
    if (info_.has_vision) CheckImages(open, info_.hidden);
  }
  Events OpenSession(uint64_t id, MuseOpen& open) {
    if (info_.has_vision) StageImages(open);
    if (open.images.empty()) return session_->Open(id, open.request);
    return dynamic_cast<MuseSessionBase&>(*session_).OpenWithImages(id, open.request, std::move(open.images));
  }
  Events PrefillSession(uint64_t id, size_t, std::optional<size_t>& cursor) {
    size_t position = 0;
    Events events = dynamic_cast<MuseSessionBase&>(*session_).PrefillChunk(id, position, &prefill_restored_);
    cursor = position;
    return events;
  }
  void ValidateOpen(const OpenRequest& req) const { ValidateOpenRequest(req, info_.vocab, req.slot_context); }
};

}  // namespace crucible::ffi::muse_glimmer
