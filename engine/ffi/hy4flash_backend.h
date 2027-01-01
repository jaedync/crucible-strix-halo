// SPDX-License-Identifier: Apache-2.0
// Shared ABI and admission checks for the host inspector and the HIP plugin.
#pragma once

#include <algorithm>
#include <filesystem>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../model/hy4flash/arena_plan.h"
#include "../model/hy4flash/hy4flash_tu_api.h"
#include "../model/hy4flash/schema.h"
#include "../runtime/dflash_accept.h"
#include "../runtime/pixel_staging.h"
#include "../runtime/sha256.h"
#include "crucible_plugin_v1.h"
#include "hy4flash_paged_kv.h"
#include "plugin_batch_serve.h"

namespace crucible::ffi::hy4flash {
namespace h = ::crucible::hy4flash;
inline constexpr auto kFamily = CRUCIBLE_PLUGIN_FAMILY_HY4FLASH;
inline constexpr int kEos = 120025;
inline constexpr PluginServeCaps kCaps{
    .family = kFamily, .arch = kFamily, .request = {.label = "hy4flash: ", .max_spec = h::kDflyMaxDraft}};

struct Options : PluginServeStart {
  std::string mtp, engram_dir;
  h::Hy4KvTier tier = h::Hy4KvTier::kBf16;
  int pool_tokens = 0;
  h::Hy4Numerics numerics{};
};

inline Options Defaults(const LoadConfig& load) {
  Options o;
  o.load = load;
  o.vision = load.vision;
  if (load.prefill_rows <= 0) o.load.prefill_rows = h::kMaxPrefillRows;
  if (load.mtp_window < 0) o.load.mtp_window = 4096;
  try {
    o.numerics = h::Hy4NumericsFromEnv();
  } catch (const std::invalid_argument& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
  return o;
}

inline void ReadPath(ServeArgs& args, std::string& path) {
  auto value = args.Value();
  if (!path.empty() || value.empty() || value.starts_with("--") || value.size() > 4096 ||
      std::ranges::any_of(value, [](unsigned char c) { return c < 32 || c == 127; }))
    args.Refuse(args.Flag() + " requires one path");
  path = value;
}

inline Options ParseFlags(const ServeConfig& config) {
  constexpr CommonServeLimits limits{.max_context = h::kMaxContext, .max_streams = h::kMaxBatchSlots,
      .max_short_streams = h::kMaxBatchSlots - 1, .max_prefill = h::kMaxPrefillRows};
  LoadConfig initial{};
  initial.checkpoint = config.checkpoint;
  initial.context = h::kMaxContext;
  Options o = Defaults(initial);
  auto& sc = o.session;
  sc.host_reserve_mib = int(h::Hy4ArenaRequest{}.reserve_bytes >> 20);
  sc.kv_pages_per_segment = h::kHy4FlashKvDefaultPagesPerSegment;
  ServeArgs args(kFamily, config.args);
  while (args.Next()) {
    if (ParseCommonServeFlag(args, limits, o) || ParsePagedServeFlag(args, o)) {
      if (args.Is("--state-dir") && sc.state_dir.empty()) args.Refuse("--state-dir requires a path");
    } else if (args.Is("--mtp")) ReadPath(args, o.mtp);
    else if (args.Is("--engram-dir")) ReadPath(args, o.engram_dir);
    else if (args.Is("--kv-pages-per-segment")) {
      sc.kv_pages_per_segment = args.Int(1, h::kHy4FlashKvMaxPagesPerSeg);
      if (!h::IsValidHy4FlashPagesPerSegment(sc.kv_pages_per_segment))
        args.Refuse("--kv-pages-per-segment must be a power of two");
    } else if (args.Is("--kv-pool-tokens")) o.pool_tokens = args.Int(1, h::kMaxPoolTokens);
    else if (args.Is("--kv-tier")) {
      const auto tier = args.Value();
      if (tier == "bf16") o.tier = h::Hy4KvTier::kBf16;
      else if (tier == "fp8") o.tier = h::Hy4KvTier::kFp8Latent;
      else if (tier == "q8") o.tier = h::Hy4KvTier::kQ8Latent;
      else args.Refuse("--kv-tier requires bf16, fp8 or q8");
    } else if (args.Is("--fit")) {
      const auto mode = args.Value();
      if (mode != "off" && mode != "auto") args.Refuse("--fit requires auto or off");
      sc.fit = mode == "auto";
    } else if (args.Is("--no-mtp")) o.load.mtp_window = 0;
    else if (!args.Is("--batch")) args.Refuse("unsupported flag " + args.Flag());
  }
  if (!o.mtp.empty() && !o.load.mtp_window) args.Refuse("--mtp conflicts with --mtp-window 0");
  CheckPagedServeStart(kFamily, sc);
  CheckShortStreams(kFamily, o, "less than --streams");
  CheckShortContext(kFamily, o, o.load.context, "in 1..ctx-1");
  if (o.numerics.exact_mode) o.tier = h::Hy4KvTier::kBf16;
  if (o.load.prefill_rows == 0) o.load.prefill_rows = h::kMaxPrefillRows;
  o.load.vision = o.vision;
  o.load.host_reserve_mib = sc.host_reserve_mib;
  sc.slots = o.streams;
  sc.slot_contexts = SplitSlotContexts(o, o.load.context);
  return o;
}

inline h::Hy4ArenaPlan Arena(const Options& o, const SessionConfig& sc, uint64_t text, uint64_t vision,
                              uint64_t draft, int head_k) {
  h::Hy4ArenaRequest r;
  r.slots = sc.slots;
  r.context_tokens = o.load.context;
  r.prefill_rows = o.load.prefill_rows;
  r.pooled_tokens = o.pool_tokens;
  r.min_segments = sc.kv_min_segments;
  if (sc.kv_pages_per_segment) r.pages_per_segment = sc.kv_pages_per_segment;
  r.kv_tier = o.tier;
  r.exact_mode = o.numerics.exact_mode;
  r.head_screen = o.numerics.head_screen;
  r.head_k = head_k;
  r.text_bytes = text;
  r.vision_bytes = vision;
  r.draft_bytes = draft;
  r.reserve_bytes = (uint64_t(sc.host_reserve_mib) << 20) +
                    h::Hy4CheckpointPeakBytes(uint64_t(sc.cache_mib) << 20, draft != 0);
  return h::PlanArena(r);
}

inline EngineInfo ModelInfo(const Options& o, bool vision, bool draft) {
  return {.vocab = h::kVocab, .context = o.load.context, .prefill_rows = o.load.prefill_rows,
          .eos = kEos, .layers = h::kLayers, .hidden = h::kHidden, .has_vision = vision,
          .max_spec = draft ? h::kDflyMaxDraft : 0};
}

inline bool CanBatchDflyPropose(std::span<const int> limits, bool exact_mode) noexcept {
  if (exact_mode) return false;
  int active = 0, uniform = 0;
  for (int limit : limits) {
    if (limit <= 0) continue;
    if (uniform == 0) uniform = limit;
    else if (limit != uniform) return false;
    ++active;
  }
  return active >= 2;
}

// A newline is an embedding, not a separate text token. All patches of a frame
// share one time coordinate. The next text token follows the largest axis.
inline h::Hy4Axes AxisAt(std::span<const ImageSpanDesc> images, int pos) {
  int delta = 0;
  for (const auto& im : images) {
    if (pos < im.offset) break;
    const int rows = im.height / 32, cols = im.width / 32 + 1;
    if (pos < im.end) {
      const int t = im.offset + delta, n = pos - im.offset;
      return {t, t + n / cols, t + n % cols};
    }
    delta += std::max(rows, cols) - (im.end - im.offset);
  }
  return {pos + delta, pos + delta, pos + delta};
}

inline h::Hy4RotaryState RotaryAt(std::span<const ImageSpanDesc> images, int committed) {
  return {AxisAt(images, committed - committed % h::kIdxGroup), AxisAt(images, committed).time};
}

inline std::vector<h::Hy4Axes> AxesFor(std::span<const ImageSpanDesc> images, int first, int end) {
  std::vector<h::Hy4Axes> axes;
  for (int i = first; i < end; ++i) axes.push_back(AxisAt(images, i));
  return axes;
}

inline std::vector<RequestImage> ParseImages(st::Scanner& s) {
  std::vector<RequestImage> images;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (images.size() == 256) RefuseOpen(kCaps.request.label, "too many images");
    auto& im = images.emplace_back();
    std::set<std::string> seen;
    s.Expect('{');
    while (!s.Peek('}')) {
      const auto name = s.Str();
      s.Expect(':');
      if (!seen.insert(name).second) RefuseOpen(kCaps.request.label, "duplicate image field");
      if (name == "offset") im.offset = ReadFieldInt(s, kCaps.request, name);
      else if (name == "height") im.height = ReadFieldInt(s, kCaps.request, name);
      else if (name == "width") im.width = ReadFieldInt(s, kCaps.request, name);
      else if (name == "digest") im.digest = s.Str();
      else if (name == "path") im.path = s.Str();
      else RefuseOpen(kCaps.request.label, "unknown image field");
      s.Separator('}');
    }
    s.Expect('}');
    if (seen.size() != 5) RefuseOpen(kCaps.request.label, "missing image field");
    s.Separator(']');
  }
  s.Expect(']');
  return images;
}

inline std::vector<ImageSpanDesc> ImageSpans(const OpenRequest& req, bool vision) {
  std::vector<ImageSpanDesc> spans;
  int previous = 0;
  if (!req.images.empty() && (!vision || req.images.size() > 256)) RefuseOpen(kCaps.request.label, "invalid image count");
  for (const auto& im : req.images) {
    const auto digest = ParseTenantHex(im.digest);
    if (!digest || im.path.empty() || im.path.front() != '/' || im.path.size() > 4096 ||
        im.path.find('\0') != std::string::npos || !SplitStagingPath(im.path))
      RefuseOpen(kCaps.request.label, "invalid image digest or path");
    if (im.height < 32 || im.width < 32 || im.height % 32 || im.width % 32 ||
        int64_t(im.height) * im.width > 2048 * 2048) RefuseOpen(kCaps.request.label, "invalid image dimensions");
    const int count = (im.height / 32) * (im.width / 32 + 1);
    if (im.offset < previous || int64_t(im.offset) + count > int64_t(req.ids.size()))
      RefuseOpen(kCaps.request.label, "unordered or out-of-range image span");
    previous = im.offset + count;
    const auto pads = std::span(req.ids).subspan(im.offset, count);
    if (std::ranges::any_of(pads, [](int t) { return t != h::kImage; }))
      RefuseOpen(kCaps.request.label, "image span must contain only image tokens");
    spans.push_back({im.offset, previous, im.height, im.width, *digest});
  }
  return spans;
}

inline OpenRequest ParseOpenFields(std::string_view json) {
  std::optional<bool> default_stop;
  auto req = ParsePluginOpenRequest(kCaps, json, h::kVocab, h::kTopK,
      [&](const std::string& name, st::Scanner& s, OpenRequest& r) {
        if (name == "images") r.images = ParseImages(s);
        else if (name == "constraint") r.constraint = ParseConstraintSpecObj(s);
        else if (name == "cache_breakpoints") r.cache_breakpoints = ParseCacheBreakpoints(s);
        else if (name == "default_stop") default_stop = ReadFieldBool(s, name);
        else if (name == "slot_context") r.slot_context = ReadFieldInt(s, kCaps.request, name);
        else if (name == "top_logprobs") r.top_logprobs = ReadFieldInt(s, kCaps.request, name);
        else if (name == "constraint_from") r.constraint_from = ReadFieldInt(s, kCaps.request, name);
        else return false;
        return true;
      });
  if (default_stop) req.default_stop = *default_stop;
  return req;
}

inline void CheckRequest(const OpenRequest& r, const EngineInfo& info) {
  const auto label = kCaps.request.label;
  ValidateCommonOpenRequest(r, info.vocab, ResolveSlotContext(r, info.context, label), info.max_spec, h::kTopK, label);
  if (r.top_logprobs < 0 || r.top_logprobs > kMaxTopLogprobs) RefuseOpen(label, "invalid top_logprobs");
  if (r.constraint_from < -1 || (r.constraint_from >= 0 && (!r.constraint || size_t(r.constraint_from) > r.ids.size())))
    RefuseOpen(label, "constraint_from needs a constraint and a prompt offset");
  if (r.phases.think_moe_top_k || r.lookup || r.pause_at) RefuseOpen(label, "unsupported routing, lookup or pause");
  ValidateCacheBreakpoints(r.cache_breakpoints, r.ids.size());
}

class Hy4Session : public SessionBackend {
 public:
  virtual Events Chunk(uint64_t id, size_t& cursor) = 0;
  Events Prefill(uint64_t id, const std::vector<uint64_t>& peers, int, const PartCallback&) final {
    if (!peers.empty()) RefuseOpen(kCaps.request.label, "interleaved prefill is not supported");
    size_t cursor = 0;
    return Chunk(id, cursor);
  }
};

// Rust can unlink the private file after open. Keep the descriptor, not a
// pathname or several gigabytes of decoded pixels, until the first use.
class ImageFile {
  st::FdGuard fd_;
 public:
  explicit ImageFile(const std::string& path) : fd_(OpenBelowStaging(path)) {
    if (fd_.Get() < 0) RefuseOpen(kCaps.request.label, "cannot open image");
  }
  ImageFile(const ImageFile&) = delete;
  ImageFile& operator=(const ImageFile&) = delete;
  ImageFile(ImageFile&& other) noexcept = default;
  ~ImageFile() = default;
  void Release() noexcept { fd_ = st::FdGuard(); }
  std::vector<uint8_t> Read(const ImageSpanDesc& im) const {
    struct stat status{};
    const size_t bytes = size_t(im.height) * im.width * 3;
    if (::fstat(fd_.Get(), &status) || !S_ISREG(status.st_mode) || status.st_size < 0 || size_t(status.st_size) != bytes)
      RefuseOpen(kCaps.request.label, "image file must hold exactly height * width RGB triples");
    std::vector<uint8_t> pixels(bytes);
    for (size_t at = 0; at < bytes;) {
      const auto got = ::pread(fd_.Get(), pixels.data() + at, bytes - at, off_t(at));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) RefuseOpen(kCaps.request.label, "cannot read image");
      at += size_t(got);
    }
    Sha256 digest;
    for (uint32_t dimension : {uint32_t(im.height), uint32_t(im.width)}) {
      const auto little = std::array<uint8_t, 4>{uint8_t(dimension), uint8_t(dimension >> 8),
                                                uint8_t(dimension >> 16), uint8_t(dimension >> 24)};
      digest.Update(little.data(), little.size());
    }
    digest.Update(pixels.data(), bytes);
    if (digest.Digest() != im.digest) RefuseOpen(kCaps.request.label, "image digest mismatch");
    return pixels;
  }
};

inline std::shared_ptr<Constraint> Hy4OpenGrammar(const OpenRequest& r, const ConstraintFactory& factory) {
  if (!r.constraint) return {};
  if (!factory) RefuseOpen(kCaps.request.label, "grammar service unavailable");
  auto g = factory(*r.constraint);
  const bool stop = (r.default_stop && g->StopToken() == kEos) || std::ranges::find(r.stop_ids, g->StopToken()) != r.stop_ids.end();
  if (!stop || !g->ExcludeOtherStops(r.stop_ids)) RefuseOpen(kCaps.request.label, "invalid grammar stop policy");
  if (r.constraint_from >= 0)
    for (size_t i = r.constraint_from; i < r.ids.size(); ++i)
      if (!g->Accept(r.ids[i])) RefuseOpen(kCaps.request.label, "invalid grammar prefix");
  if (g->Terminated()) RefuseOpen(kCaps.request.label, "grammar prefix is complete");
  return g;
}

struct Turn {
  uint64_t id, slot_generation;
  int physical, capacity;
  OpenRequest req;
  std::vector<ImageSpanDesc> images;
  std::vector<ImageFile> files;
  std::vector<float> encoded;
  std::vector<int> history;
  StateTenant tenant{};
  sampling::Options base;
  sampling::PhaseState phase;
  sampling::PenaltyHistory penalties;
  std::shared_ptr<Constraint> grammar;
  size_t cached = 0;
  int generated = 0, anchor = -1;
  int64_t proposed = 0, accepted = 0, steps = 0;
  bool stopped = false, limited = false;
  double opened = SteadyNowSeconds(), prefill_seconds = 0, decode_seconds = 0, restore_seconds = 0, capture_seconds = 0;

  Turn(uint64_t request, uint64_t generation, int slot, int context, const OpenRequest& r,
       bool vision, const ConstraintFactory& factory)
      : id(request), slot_generation(generation), physical(slot), capacity(context), req(r), images(ImageSpans(r, vision)),
        base(SamplingOptionsFromRequest(r)), phase(r.phases.InitialState()),
        penalties(sampling::RequestPenalties(r.ids, base, r.phases, h::kVocab)), grammar(Hy4OpenGrammar(r, factory)) {
    for (size_t i = 0; i < images.size(); ++i) {
      files.emplace_back(r.images[i].path);
      (void)files.back().Read(images[i]);
    }
  }
  bool Finished() const { return stopped || generated >= req.max_tokens || limited || (grammar && grammar->DeadEnd()); }
  bool Cache() const { return req.cache_control != "bypass"; }
  bool Refresh() const { return req.cache_control == "refresh"; }
  size_t SharedStart() const {
    if (req.shared_prefix_tokens <= 0 || req.ids.empty()) return 0;
    // PrefillCheckpoints rounds a hint down and skips cuts inside an image.
    return AlignSafeCheckpointPos(size_t(req.shared_prefix_tokens), kKvPageTokens, req.ids.size() - 1, images);
  }
  const sampling::Options& Active() const { return req.phases.Active(base, phase.phase); }
  int DraftLimit(const Options& opts, size_t slots) const {
    if (limited) return 0;
    const int remaining = req.max_tokens - generated - 1;
    // More than two full chains need a third eight-row target pass. Shorter
    // greedy chains avoid paying for late proposals that rarely commit.
    constexpr int kBatchedDrafts = 3;
    const bool shorten = slots > 2 && !opts.numerics.exact_mode && Active().temperature == 0;
    return std::min({req.spec, remaining, shorten ? kBatchedDrafts : h::kDflyMaxDraft});
  }
  int Screen(const Options& opts, int k, int rows) const {
    const auto& o = Active();
    // Greedy selection needs one winner even when the sampler has no top-k
    // filter. Only the draft head applies LC. Decode bypasses screening on verify.
    return h::ScreenBlocks({.top_k = o.temperature == 0 ? 1 : o.top_k, .rows = rows, .head_k = k,
        .enabled = opts.numerics.head_screen && !o.Penalized(), .exact_mode = opts.numerics.exact_mode,
        .grammar = bool(grammar), .logprobs = req.top_logprobs > 0, .logit_correction = false});
  }
  int Draw(std::span<const float> logits) const {
    const auto& o = Active();
    const auto offset = uint64_t(req.ids.size()) + generated;
    if (grammar && o.Penalized()) return ChoosePenalized(*grammar, logits, o, penalties, offset);
    if (grammar && o.temperature > 0) return ChooseKeyed(*grammar, logits, o, o.seed, offset);
    if (grammar) return ChooseGreedy(*grammar, GreedyHostToken(logits), [&] {
      return std::vector<float>(logits.begin(), logits.end());
    });
    std::vector<float> modified;
    if (o.Penalized()) {
      modified.assign(logits.begin(), logits.end());
      penalties.Apply(modified, o);
      logits = modified;
    }
    if (o.temperature == 0) return GreedyHostToken(logits);
    return sampling::FromLogits(logits, o).KeyedSample(o.seed, offset);
  }
  void SetDraftCounts(Event& e) const {
    e.has_draft = req.spec > 0;
    e.draft_steps = steps;
    e.draft_proposed = proposed;
    e.draft_accepted = accepted;
  }
  bool Emit(int token, bool matched, std::span<const float> logits, Events& events) {
    if (grammar && grammar->DeadEnd()) return true;
    if (token < 0 || token >= h::kVocab) throw std::domain_error("Hy4.1: no valid target token");
    anchor = token;
    ++generated;
    accepted += matched;
    if (penalties.Active()) penalties.Add(token);
    phase = req.phases.Step(phase, token);
    Event e = TokenEvent(*this, token, capacity);
    SetDraftCounts(e);
    if (req.top_logprobs > 0) e.logprobs = TopLogprobs(logits, req.top_logprobs);
    events.push_back(std::move(e));
    stopped = (req.default_stop && token == kEos) || std::ranges::find(req.stop_ids, token) != req.stop_ids.end() ||
              (grammar && grammar->Terminated());
    return Finished();
  }
};

// The production loop is also exercised with a host transport. It commits the
// same prefix to sampling, the KV pool, Engram and M-RoPE, in that order.
template<class Model>
class RuntimeSession final : public Hy4Session {
  using Input = typename Model::Input;
  using Kind = engram::PassKind;
  Options options_;
  EngineInfo info_;
  SessionConfig config_;
  std::unique_ptr<Model> model_;
  std::unique_ptr<Hy4FlashPagedStorage> storage_;
  Hy4FlashPagedKvManager kv_;
  ConstraintFactory grammar_;
  std::vector<float>& logits_;
  int head_k_;
  SlotTable slots_;
  std::map<uint64_t, Turn> turns_;
  uint64_t next_ = 1;
  bool poisoned_ = false;

 public:
  RuntimeSession(Options opts, EngineInfo info, const SessionConfig& sc, std::unique_ptr<Model> model,
                 std::unique_ptr<Hy4FlashPagedStorage> storage, const Hy4FlashPagedKvOptions& pool,
                 ConstraintFactory grammar, std::vector<float>& logits, int head_k)
      : options_(std::move(opts)), info_(info), config_(sc), model_(std::move(model)), storage_(std::move(storage)),
        kv_(*storage_, pool), grammar_(std::move(grammar)), logits_(logits), head_k_(head_k),
        slots_(sc.slot_contexts.empty() ? std::vector<int>(sc.slots, info.context) : sc.slot_contexts) {}
  SessionInfo Info() const override { return {config_.slots, info_.context, info_.prefill_rows}; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& req) override {
    Healthy();
    CheckRequest(req, info_);
    const int physical = slots_.FindSmallestFree(SlotRowsNeeded(req));
    if (!id || turns_.contains(id)) RefuseOpen(kCaps.request.label, "invalid or duplicate request ID");
    if (physical < 0) throw Failure(CRUCIBLE_E_REFUSED, "hy4flash: no free slot fits this request");
    const int capacity = req.slot_context ? std::min(req.slot_context, slots_.Context(physical)) : slots_.Context(physical);
    auto it = turns_.try_emplace(id, id, next_++, physical, capacity, req, info_.has_vision, grammar_).first;
    auto& turn = it->second;
    const auto start = SteadyNowSeconds();
    auto match = Mutate([&] {
      return kv_.OpenSequence(physical, id, turn.slot_generation, req.tenant, "target", req.ids, turn.images,
                              req.cache_control, config_.slot_resume, ClassifyPrefix(req.penalty_prompt, req.ids.size()));
    });
    if (!match.admitted) {
      turns_.erase(it);
      throw Failure(CRUCIBLE_E_REFUSED, match.error);
    }
    return Mutate([&] {
      auto& slot = model_->Slot(physical);
      turn.cached = match.matched_tokens;
      kv_.Checkpoints().MarkSharedGridPrefix(turn.slot_generation, turn.SharedStart(), turn.cached);
      turn.tenant = match.effective_tenant;
      if (!turn.cached) slot.Reset(model_->Stream());
      slot.pos = int(turn.cached);
      slot.rotary = RotaryAt(turn.images, slot.pos);
      turn.history.assign(req.ids.begin(), req.ids.begin() + slot.pos);
      for (size_t i = 0; i < turn.images.size(); ++i)
        if (turn.images[i].end <= slot.pos) turn.files[i].Release();
      turn.restore_seconds = SteadyNowSeconds() - start;
      slots_.Bind(id, physical, req.ids.size());
      return Events{OpenedEvent(id, turn.slot_generation, capacity, turn.cached)};
    });
  }

  Events Chunk(uint64_t id, size_t& cursor) override {
    Turn& t = Find(id);
    if (t.anchor >= 0) RefuseOpen(kCaps.request.label, "prompt is complete");
    return Mutate([&] {
      Events out;
      const double begin = SteadyNowSeconds();
      const auto& ids = t.req.ids;
      const size_t first = t.history.size();
      cursor = std::min(first + info_.prefill_rows, ids.size());
      const auto cuts = kv_.PrefillCheckpoints({.range_start = first, .range_end = cursor, .prompt_len = ids.size(),
          .shared_prefix_tokens = t.req.shared_prefix_tokens, .cache_breakpoints = t.req.cache_breakpoints,
          .periodic_interval = config_.prefill_checkpoint_interval, .images = t.images,
          .cache_control = t.req.cache_control, .allow_range_end = true});
      if (!cuts.empty()) cursor = cuts.front();
      const bool image = PrepareImage(t, first, cursor);
      const auto rows = std::span(ids).subspan(first, cursor - first);
      const auto axes = t.images.empty() ? std::vector<h::Hy4Axes>{} : AxesFor(t.images, int(first), int(cursor));
      const bool final = cursor == ids.size();
      const Input input{t.physical, rows, axes, image};
      logits_ = model_->Forward(std::span(&input, 1), Kind::kPrefill, final, final ? t.Screen(options_, head_k_, 1) : 0);
      Advance(t, rows);
      kv_.MarkWrittenTokens(t.slot_generation, cursor);
      if (t.Cache()) kv_.CanonicalizeCompletedBlocks(t.physical, t.slot_generation, cursor / kKvPageTokens);
      if (final || (!cuts.empty() && cursor == cuts.front())) Capture(t);
      t.prefill_seconds += SteadyNowSeconds() - begin;
      if (final) {
        if (t.req.max_tokens > 0) t.Emit(t.Draw(logits_), false, logits_, out);
        if (t.Finished()) Finish(t, out);
      }
      return out;
    });
  }

  Events Step(const std::vector<uint64_t>& ids) override { return Decode(ids, false); }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Decode(ids, true); }
  Events SpecStep(uint64_t id) override { return Decode({id}, true); }
  void Close(uint64_t id) override {
    auto& turn = Find(id);
    Mutate([&] { Release(turn, false, true); });
  }
  void Settle() override { Mutate([&] { kv_.FlushSpills(); }); }
  void TickMaintenance() override { Mutate([&] { kv_.TickMaintenance(); }); }
  std::string KvPoolReleaseJson(uint32_t target) override {
    return Mutate([&] { return kv_.ReleaseSegmentsJson(target); });
  }
  std::string KvPoolStatusJson() override {
    Healthy();
    std::vector<KvSessionTelemetryItem> sessions;
    for (const auto& [id, t] : turns_) {
      sessions.push_back({.request_id = id, .pool_seq_id = t.slot_generation,
          .state = t.anchor < 0 ? "prefill" : "decode", .prompt_tokens = t.req.ids.size(),
          .generated_tokens = uint64_t(t.generated), .age_s = SteadyNowSeconds() - t.opened});
    }
    return kv_.StatusJson(kFamily, sessions, sessions.size());
  }

 private:
  void Healthy() const {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "hy4flash: session failed, reload the engine");
  }
  template<class Op> decltype(auto) Mutate(Op fn) {
    Healthy();
    try { return fn(); }
    catch (...) { poisoned_ = true; throw; }
  }
  Turn& Find(uint64_t id) {
    Healthy();
    auto it = turns_.find(id);
    if (it == turns_.end()) RefuseOpen(kCaps.request.label, "unknown request ID");
    return it->second;
  }
  bool PrepareImage(Turn& t, size_t first, size_t& end) {
    for (size_t i = 0; i < t.images.size(); ++i) {
      const auto& im = t.images[i];
      if (int(first) >= im.end) continue;
      if (int(first) < im.offset) {
        end = std::min(end, size_t(im.offset));
        return false;
      }
      end = std::min(end, size_t(im.end));
      if (int(first) == im.offset) {
        auto rgb = t.files[i].Read(im);
        t.files[i].Release();
        t.encoded = model_->Encode(rgb, im.height, im.width, int(end) != im.end);
      }
      model_->StageImage(t.encoded, int(first) - im.offset, int(end - first));
      if (int(end) == im.end) std::vector<float>().swap(t.encoded);
      return true;
    }
    return false;
  }
  void Advance(Turn& t, std::span<const int> inputs) {
    auto& slot = model_->Slot(t.physical);
    for (int token : inputs) slot.history.Advance(token);
    t.history.insert(t.history.end(), inputs.begin(), inputs.end());
    slot.pos = int(t.history.size());
    slot.rotary = RotaryAt(t.images, slot.pos);
  }
  void Capture(Turn& t) {
    if (!t.Cache() || t.limited || t.history.size() <= t.cached) return;
    const auto start = SteadyNowSeconds();
    kv_.CaptureCheckpoint(t.physical, t.slot_generation, t.tenant, t.history, t.images, t.Refresh(), t.SharedStart());
    t.capture_seconds += SteadyNowSeconds() - start;
  }
  void Release(Turn& t, bool pause, bool capture) {
    if (capture) Capture(t);
    if (pause) kv_.PauseSequence(t.physical, t.slot_generation, t.Cache());
    else kv_.ReleaseSequence(t.physical, t.slot_generation, t.Cache());
    slots_.Release(t.id);
    turns_.erase(t.id);
  }
  void Finish(Turn& t, Events& events) {
    if (t.grammar && t.grammar->DeadEnd()) {
      Event err = LeaseEvent(CRUCIBLE_EVENT_ERROR, t, t.capacity);
      err.message = kConstraintDeadEndMessage;
      events.push_back(std::move(err));
    } else {
      if (t.history.size() > t.req.ids.size()) Capture(t);
      Event done = DoneEvent(t, t.stopped, t.capacity);
      done.pool_limit = t.limited;
      done.cached_tokens = t.cached;
      done.cache_bytes = kv_.CachedBytes();
      done.restore_seconds = t.restore_seconds;
      done.capture_seconds = t.capture_seconds;
      t.SetDraftCounts(done);
      if (t.grammar) done.constraint_counts = t.grammar->counts;
      events.push_back(std::move(done));
    }
    Release(t, false, false);
  }
  void Pause(uint64_t seq, Events& events) {
    auto it = std::ranges::find_if(turns_, [seq](const auto& item) { return item.second.slot_generation == seq; });
    if (it == turns_.end()) throw std::logic_error("Hy4.1: pause of inactive sequence");
    auto& t = it->second;
    events.push_back(LeaseEvent(kEventPaused, t, t.capacity));
    t.SetDraftCounts(events.back());
    Release(t, true, true);
  }

  // Preempt only while every slot is still at its committed boundary. A draft
  // never takes the page needed by another slot's mandatory anchor.
  uint64_t Reserve(std::vector<uint64_t>& ids, bool spec, Events& events) {
    auto order = ids;
    std::ranges::sort(order, {}, [&](uint64_t id) { return kv_.SequenceAdmitOrder(Find(id).slot_generation); });
    uint32_t reserved = 0;
    for (auto id : order) {
      if (!turns_.contains(id)) continue;
      auto& t = Find(id);
      const auto seq = t.slot_generation;
      const auto outcome = kv_.EnsureCapacityForStep(seq, 1, true, [&](uint64_t victim) { Pause(victim, events); }, reserved);
      if (outcome == PagedCommitOutcome::SelfPaused) continue;
      if (outcome == PagedCommitOutcome::SingleSessionCeiling) t.limited = true;
      else reserved += kv_.PagesNeededToAppend(seq, 1);
      if (!kv_.MakeTailPrivate(t.physical, seq)) throw std::logic_error("Hy4.1: cannot privatize the active tail");
    }
    std::erase_if(ids, [&](auto id) { return !turns_.contains(id); });
    if (spec) {
      uint32_t desired = 0;
      for (auto id : ids) {
        const auto& t = Find(id);
        if (!t.limited) desired += kv_.PagesNeededToAppend(t.slot_generation, 1 + t.DraftLimit(options_, ids.size()));
      }
      // Try growth without preempting for optional drafts. The clamp below
      // still protects the reserved anchors if the controller refuses growth.
      if (desired > reserved && desired > kv_.AllocatableAndEvictablePages())
        kv_.TryExpandForSpeculativePages(desired);
    }
    const uint64_t available = kv_.AllocatableAndEvictablePages();
    return available > reserved ? available - reserved : 0;
  }

  struct Chain {
    std::vector<int> tokens;
    std::vector<h::Hy4Axes> axes;
    size_t offset = 0;
  };
  Chain FinalizeChain(Turn& t, int limit, std::vector<int> drafts) {
    Chain c;
    if (limit > 0) {
      if (t.grammar) CutDrafts(*t.grammar, drafts);
      t.proposed += int(drafts.size());
      ++t.steps;
      c.tokens = std::move(drafts);
    }
    c.tokens.insert(c.tokens.begin(), t.anchor);
    if (!t.images.empty()) c.axes = AxesFor(t.images, int(t.history.size()), int(t.history.size() + c.tokens.size()));
    return c;
  }
  std::vector<Chain> ProposeAll(std::span<const uint64_t> ids, bool spec, uint64_t& extra) {
    std::vector<int> limits(ids.size(), 0);
    if (spec) {
      for (size_t i = 0; i < ids.size(); ++i) {
        const auto& t = Find(ids[i]);
        limits[i] = kv_.ClampSpeculativeDraftsToCapacity(t.slot_generation, t.DraftLimit(options_, ids.size()), extra);
      }
    }
    std::vector<std::vector<int>> proposed(ids.size());
    if (CanBatchDflyPropose(limits, options_.numerics.exact_mode)) {
      std::vector<size_t> active;
      std::vector<h::Hy4DflyBatchSlotReq> reqs;
      active.reserve(ids.size());
      reqs.reserve(ids.size());
      for (size_t i = 0; i < ids.size(); ++i) {
        if (limits[i] <= 0) continue;
        const auto& t = Find(ids[i]);
        active.push_back(i);
        reqs.push_back({t.physical, t.anchor, limits[i]});
      }
      auto batched = model_->ProposeBatch(reqs);
      if (batched.size() != active.size()) throw std::logic_error("Hy4.1: batch proposal size mismatch");
      for (size_t k = 0; k < active.size(); ++k) proposed[active[k]] = std::move(batched[k]);
    } else {
      for (size_t i = 0; i < ids.size(); ++i) {
        if (limits[i] <= 0) continue;
        const auto& t = Find(ids[i]);
        proposed[i] = model_->Propose(t.physical, t.anchor, limits[i]);
      }
    }
    std::vector<Chain> chains;
    chains.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i)
      chains.push_back(FinalizeChain(Find(ids[i]), limits[i], std::move(proposed[i])));
    return chains;
  }

  int Accept(Turn& t, const Chain& chain, Events& events) {
    // The draft proposes argmax IDs, not samples from a normalized q. Draw
    // once from the target at each logical offset, just as without drafts.
    std::span<const float> scores;
    const int last = dflash::Walk(dflash::Linear{std::span(chain.tokens).subspan(1)}, [&](int row, int) {
      scores = std::span(logits_).subspan((chain.offset + row) * h::kVocab, h::kVocab);
      return t.Draw(scores);
    }, [&](int token, bool matched) { return t.Emit(token, matched, scores, events); });
    return last + 1;
  }
  void Commit(Turn& t, std::span<const int> inputs, double seconds, Events& events) {
    if (!t.limited) {
      const auto result = kv_.CommitDecodeTokens(t.physical, t.slot_generation, inputs, t.Cache(), false, [](uint64_t) {});
      if (result != PagedCommitOutcome::Ok) t.limited = true;
      else {
        Advance(t, inputs);
        kv_.MarkWrittenTokens(t.slot_generation, t.history.size());
        if (t.Cache() && !t.Finished())
          kv_.MaybeCaptureDecodeCheckpoint(t.physical, t.slot_generation, t.tenant, t.history, inputs.size(), t.images,
                                           t.Refresh());
      }
    }
    t.decode_seconds += seconds;
    if (t.Finished()) Finish(t, events);
  }
  Events Decode(std::vector<uint64_t> ids, bool spec) {
    if (ids.empty() || ids.size() > size_t(config_.slots) || std::set<uint64_t>(ids.begin(), ids.end()).size() != ids.size())
      RefuseOpen(kCaps.request.label, "invalid decode batch");
    for (auto id : ids) if (Find(id).anchor < 0) RefuseOpen(kCaps.request.label, "finish the prompt before decode");
    return Mutate([&] {
      Events events;
      auto extra = Reserve(ids, spec, events);
      if (ids.empty()) return events;
      const auto begin = SteadyNowSeconds();
      auto chains = ProposeAll(ids, spec, extra);
      std::vector<Input> batch;
      batch.reserve(ids.size());
      size_t rows = 0;
      int screen = kHeadScreenTopBGreedy;
      for (size_t i = 0; i < ids.size(); ++i) {
        auto& t = Find(ids[i]);
        auto& c = chains[i];
        c.offset = rows;
        rows += c.tokens.size();
        batch.push_back({t.physical, c.tokens, c.axes, false});
        const int top = t.Screen(options_, head_k_, int(ids.size()));
        screen = screen && top ? std::max(screen, top) : 0;
      }
      const bool verify = rows != ids.size();
      logits_ = model_->Forward(batch, verify ? Kind::kVerify : Kind::kDecode, true, verify ? 0 : screen);
      std::vector<int> committed;
      for (size_t i = 0; i < ids.size(); ++i) committed.push_back(Accept(Find(ids[i]), chains[i], events));
      if (verify) model_->CommitVerify(committed);
      const double elapsed = SteadyNowSeconds() - begin;
      for (size_t i = 0; i < ids.size(); ++i)
        Commit(Find(ids[i]), std::span(chains[i].tokens).first(committed[i]), elapsed, events);
      return events;
    });
  }
};

class Serve final : public PluginBatchServe<Serve> {
 public:
  static constexpr auto kCaps = hy4flash::kCaps;
  using Factory = std::unique_ptr<EngineBackend> (*)(const Options&);
  Serve(const ServeConfig& cfg, LineSink sink, Factory factory) : PluginBatchServe(std::move(sink)) {
    auto opts = ParseFlags(cfg);
    auto& sc = opts.session;
    StartEngine([&] { return factory(opts); }, sc, [](const EngineInfo&) {});
    slots_ = SlotTable(sc.slot_contexts);
    const auto& contexts = sc.slot_contexts;
    const auto draft = info_.max_spec > 0;
    const auto bytes = h::PlanHy4Slot(draft).bytes + (draft ? sizeof(h::Hy4VerifyRollbackSpec) : 0);
    Emit(FormatReadyHead(kCaps, info_, info_.context, contexts) + R"(,"slot_bytes":)" + std::to_string(bytes) +
        R"(,"max_spec":)" + std::to_string(info_.max_spec) + R"(,"has_vision":)" + (info_.has_vision ? "true" : "false") +
        R"(,"pass_rows":)" + std::to_string(sc.slots * h::kVerifyRows) + (sc.state_dir.empty() ? "" : R"(,"state_disk":true)") +
        R"(,"kv_pool":true,"kv_pool_release":true,"cache_breakpoints":true,"ping":true)"
        R"(,"constraint":1,"output_sampling":1,"tool_sampling":1,"prefill_interleave":false)" + FormatReadyTail(kCaps, info_));
  }
  void ParseCommand(std::string_view line, BatchEnvelope& cmd) const {
    cmd = ParseStrictBatchEnvelope(line, {.label = kCaps.request.label, .max_ids = h::kMaxBatchSlots,
        .max_every = 1, .every_text = "interleaved prefill is not supported", .kv_pool = true});
  }
  PlainOpen ParseOpen(std::string_view json) const { return {ParseOpenFields(json)}; }
  void ValidateOpen(const OpenRequest& r) const { CheckRequest(r, info_); }
  Events PrefillSession(uint64_t id, size_t, std::optional<size_t>& cursor) {
    size_t pos = 0;
    auto events = static_cast<Hy4Session&>(*session_).Chunk(id, pos);
    cursor = pos;
    return events;
  }
  int Finish() override {
    if (!session_->Poisoned()) session_->Settle();
    return PluginBatchServe::Finish();
  }
};
}  // namespace crucible::ffi::hy4flash
