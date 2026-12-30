// Included after Engine is defined. stdout contains protocol messages only.
#pragma once
#include <iostream>
#include <bit>
#include "../model/flashnext/vision_slices.h"
#include "../runtime/gen_options.h"
#include "../runtime/generation.h"
#include "../runtime/prefill_rows.h"
#include "serve_settings.h"
#include "serve_line.h"
#include "../runtime/conversation_admission.h"
#include "../runtime/batch_admission.h"
#include "../layers/peft_lora.h"
#include "../switches.h"

inline std::string VisionDoneFields(size_t images, double seconds) {
  char text[96];
  std::snprintf(text, sizeof(text), ",\"images\":%zu,\"vision_seconds\":%.9f", images, seconds);
  return text;
}
inline GenOptions BuildSerialServeOptions(Engine& eng, const ServeRequest& request, const ServeSettings& settings,
                                          int ctx) {
  if (request.constraint) throw std::runtime_error("constraint_unsupported: structured output needs the batch worker");
  if (request.HasSampling() || request.think_moe_top_k)
    throw std::runtime_error("output_sampling_unsupported: phase-dependent sampling needs the batch worker");
  const AddonSet addons = RequestAddons(request);
  if (!eng.SupportsAddons(addons))
    throw std::runtime_error("this engine does not support the requested addons");
  if (addons.IsLoopedRecurrent() && eng.LoopContext() > 0 &&
      !RequestFitsContext(request.ids.size(), request.max_tokens, eng.LoopContext()))
    throw std::runtime_error("looped prompt and max_tokens exceed the configured loop_ctx limit");
  if (!request.images.empty() && !eng.HasVision())
    throw std::runtime_error("this engine runs without the vision tower; start serve with --vision 1");
  // Bind canonical per-request runtime addons (ablate, loop_passes) on the active stream.
  eng.SetStreamAddons(std::max(0, eng.ActiveStream()), addons);
  // Y2: the request's RoPE mode; a change resets the stream first.
  crucible::ApplyStreamRope(eng, std::max(0, eng.ActiveStream()), request.rope);
  GenOptions options = CliGenOptions();
  options.ids = request.ids; options.n = request.max_tokens; options.ctx = ctx;
  options.spec = request.spec; options.stop_ids = request.stop_ids; options.sampling = request.sampling;
  options.dflash = settings.dflash;
  // ParseServeSettings already resolved --dflash default (0.15) vs non-DFlash2 MTP (0.30), and
  // ParseServeRequest applied any per-request draft_q override (including 0 opt-out).
  options.draft_q_set = true;
  options.draft_q = static_cast<float>(request.draft_q);
  options.draft_value = request.draft_value;
  options.draft_value_set = true;
  options.draft_head = request.draft_head; options.mtp_prefix = request.mtp_prefix;
  options.lookup = request.lookup; options.lookup_min = request.lookup_min;
  options.adapt_set = request.draft_adapt >= 0;
  options.adapt = std::max(0, request.draft_adapt);
  options.prefill_rows = eng.PrefillRows();
  return options;
}
inline void PrintSerialReadyEvent(Engine& eng, int ctx, size_t line_bytes) {
  std::string loop_ready;
  if (eng.LoopRequests()) {
    loop_ready = ",\"loop_request\":1,\"loop_max_passes\":" + std::to_string(eng.LoopMaxPasses());
    if (eng.LoopPassBanks() > 0) loop_ready += ",\"loop_pass_banks\":" + std::to_string(eng.LoopPassBanks());
    if (eng.LoopContext() > 0) loop_ready += ",\"loop_ctx\":" + std::to_string(eng.LoopContext());
  }
  std::string lora_ready;
  if (eng.HasPeftLora()) {
    lora_ready = ",\"lora_sha256\":" + JsonQuote(eng.PeftLoraSha256()) +
                 ",\"lora_rank\":" + std::to_string(eng.PeftLoraRank()) +
                 ",\"lora_registered_modules\":" + std::to_string(eng.PeftLoraRegisteredModules()) +
                 ",\"lora_active_modules\":" + std::to_string(eng.PeftLoraActiveModules());
  }
  std::printf("{\"event\":\"ready\",\"context\":%d,\"cache_tail\":true,\"line_bytes\":%zu,%s%s%s%s}\n", ctx, line_bytes,
              crucible::ReadyModelJson().c_str(), eng.AblateRequests() ? ",\"ablate_request\":1" : "",
              loop_ready.c_str(), lora_ready.c_str());
  std::fflush(stdout);
}
template <class GenResult>
inline void PrintSerialDoneEvent(const ServeRequest& request, const GenResult& result,
                                 const PrefixCache<ConversationSnapshot, ConversationPolicy>& cache,
                                 const ConversationHooks& hooks, int tail_replay, size_t cached_tokens,
                                 size_t hits, size_t requests, size_t saved_tokens, size_t cache_saves,
                                 size_t cache_saved_bytes, double vision_s) {
  // Opt-in draft statistics on stderr (G15 A/B: acceptance with and without session replay).
  if (crucible::SwitchText("CRUCIBLE_SPEC_STATS"))
    std::fprintf(stderr, "spec_stats replay=%d cached=%zu completion=%zu forwards=%ld accepted=%ld\n",
                 int(hooks.continue_tail), cached_tokens, result.gen.size(), result.forwards, result.accepted);
  std::printf("{\"event\":\"done\",\"prompt_tokens\":%zu,\"completion_tokens\":%zu,"
              "\"finish_reason\":\"%s\",\"prefill_seconds\":%.9f,\"decode_seconds\":%.9f,"
              "\"cache_hit\":%s,\"cached_tokens\":%zu,\"prefill_tokens\":%zu,\"cache_bytes\":%zu,"
              "\"cache_evictions\":%zu,\"cache_hits\":%zu,\"cache_requests\":%zu,\"saved_prefill_tokens\":%zu,"
              "\"cache_saves\":%zu,\"cache_saved_bytes\":%zu%s%s}\n",
              request.ids.size(), result.gen.size(), result.stopped ? "stop" : "length",
              result.prefill_s, result.decode_s, cached_tokens ? "true" : "false", cached_tokens,
              request.ids.size() - cached_tokens, cache.Bytes(), cache.Evictions(), hits, requests, saved_tokens,
              cache_saves, cache_saved_bytes,
              // Only a replay hit adds the key, so the default done line stays byte-identical.
              hooks.continue_tail ? (",\"session_replay\":true,\"replay_rows\":" + std::to_string(tail_replay)).c_str()
                                  : "",
              request.images.empty() ? "" : VisionDoneFields(request.images.size(), vision_s).c_str());
}
inline void ServeRunRequest(Engine& eng, const ServeSettings& settings, int ctx,
                            PrefixCache<ConversationSnapshot, ConversationPolicy>& cache, uint64_t host_reserve,
                            size_t& requests, size_t& hits, size_t& saved_tokens, const ServeRequest& request,
                            SequenceState*& bound) {
  GenOptions options = BuildSerialServeOptions(eng, request, settings, ctx);
  // Image tokens key the cache by their pixels, so two images never share an entry.
  const std::vector<int> cache_key = CacheKey(request.ids, request.images);
  const auto key_of = [&](const std::vector<int>& hist) { return CacheKey(hist, request.images); };
  ConversationHooks hooks;
  const auto draft_selection = ResolveDraftBlocks(options, {});
  const int effective_spec = options.n == 1 ? 0 : options.spec;
  const ConversationPolicy policy{effective_spec, options.chunk, eng.PrefillRows(),
      options.lookup, options.lookup_min, options.sampling.HostDraw(),
      options.draft_dense, AdaptiveDraft(options), options.last_head != 0, options.overlap != 0,
      std::bit_cast<uint32_t>(options.draft_margin), std::bit_cast<uint32_t>(options.draft_q), draft_selection,
      options.head_auto != 0, options.mtp_prefix, request.tenant};
  // Session replay keys tails by tokens only (as batch serve does): the draft policy changes only speed. The
  // tenant stays: a tail matches only inside its tenant.
  ConversationPolicy tail_policy = ConversationTailPolicy(eng.PrefillRows(), options.chunk);
  tail_policy.tenant = request.tenant;
  const bool enabled = cache.Budget() && request.cache_control != "bypass";
  const int rows = eng.PrefillRows() > 0 ? eng.PrefillRows() : options.chunk;
  const auto admission = ConversationAdmission::ForPrompt(request.ids.size(), request.cache_prefix_tokens,
                                                           rows, effective_spec ? options.mtp_prefix : 0,
                                                           settings.exact_retry);
  hooks.admit_prompt = [admission](size_t length) { return admission.Allows(length); };
  // The fresh-request contract (default) saves prompt states only. Session replay also saves the generated tail.
  hooks.save_generated_tail = settings.session_replay;
  hooks.defer_prompt_end_save = enabled;
  // Short bulk prompts have no aligned frontier for a changed conversation boundary.
  hooks.skip_prompt_interior_save = enabled && eng.PrefillRows() > 0 &&
                                    request.ids.size() <= size_t(eng.PrefillRows());
  std::shared_ptr<const ConversationSnapshot> snapshot;
  int tail_replay = 0;  // a replayed tail's pending GDN rows (done event evidence for the replay gate)
  ++requests;
  // Session replay: the longest earlier generated tail whose tokens this prompt repeats exactly. Any mismatch
  // finds nothing here and falls back to the default prompt-state search.
  if (enabled && settings.session_replay && request.cache_control == "auto" && request.ids.size() > 1) {
    snapshot = cache.Find(cache_key, tail_policy, request.ids.size() - 1,
                          [](const ConversationSnapshot& entry) { return !entry.resume.prompt_only; });
    hooks.continue_tail = snapshot != nullptr;
    tail_replay = snapshot ? snapshot->resume.replay : 0;
  }
  if (enabled && request.cache_control == "auto" && !snapshot) {
    const size_t limit = effective_spec && options.mtp_prefix
                       ? DraftWarmupStart(request.ids.size(), options.mtp_prefix) : request.ids.size();
    snapshot = cache.Find(cache_key, policy, limit, [&](const ConversationSnapshot& entry) {
      return entry.resume.prompt_only &&
             ConversationPromptCompatible(entry.resume, request.ids.size(), request.cache_prefix_tokens,
                                          eng.PrefillRows(), hooks.split_at_boundary);
    });
  }
  const size_t cached_tokens = snapshot ? snapshot->hist.size() : 0;
  size_t cache_saves = 0, cache_saved_bytes = 0;
  if (snapshot) { ++hits; saved_tokens += cached_tokens; }
  // Bypass uses the same explicit boundary as auto, without cache reads or writes.
  if (cache.Budget()) { hooks.boundary = request.cache_prefix_tokens; options.conversation = &hooks; }
  if (enabled) {
    if (snapshot) hooks.restore = [&](float* stk, float* carry) {
      const auto state = ConversationStateIO::Restore(eng, eng.ActiveSequence(), *snapshot, stk, carry);
      snapshot.reset();
      return state;
    };
    // Session replay saves a tail after every turn, also when the prompt has no admitted frontier (a prompt
    // shorter than one chunk); batch serve does the same.
    if (admission.Any() || settings.session_replay) hooks.save = [&](const ConversationResume& state, float* stk, float* carry) {
      // After a replay restore the prompt rows follow a shifted schedule. Saving them as prompt states would let
      // a later fallback reuse non-bulk state, so a replayed turn stores only its generated tail.
      if (state.prompt_only ? hooks.continue_tail || !admission.Allows(state.length) : !settings.session_replay)
        return;
      const size_t bytes = ConversationStateIO::Bytes(eng, eng.ActiveSequence(), state, stk, carry) +
                           crucible::kConversationPolicyBytes + policy.draft_selection.size() * sizeof(int);
      if (bytes > cache.Budget()) return;
      // MemAvailable less the free CMA pages, as every batch guard reads it (batch_admission.h, issue 18).
      size_t available = crucible::AvailableHostMemory().value_or(0);
      available += SnapshotChunkPool::Instance().IdleBytes();  // idle chunks serve a save without the system
      // Budget and the host reserve (--host-reserve-mib) together, as in batch serve: evicted snapshots count
      // toward the reserve, and a save that cannot fit evicts nothing.
      if (!cache.ReserveHost(bytes, available, host_reserve)) {
        std::fprintf(stderr, "conversation cache: skipped snapshot to retain %d MiB of host memory\n",
                     settings.host_reserve_mib);
        return;
      }
      try {
        const auto saved = ConversationStateIO::Save(eng, eng.ActiveSequence(), state, stk, carry);
        ++cache_saves;
        cache_saved_bytes += saved->bytes.size();
        cache.Insert(key_of(saved->hist), state.prompt_only ? policy : tail_policy, bytes, saved);
      } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "conversation cache: snapshot allocation failed; reduce the cache budget\n");
      }
    };
    options.conversation = &hooks;
  }
  options.emit = [](int id) {
    std::printf("{\"event\":\"token\",\"id\":%d}\n", id);
    std::fflush(stdout);
  };
  double vision_s = 0;
  if (!request.images.empty()) {
    bound = &eng.ActiveSequence();
    const auto images = BindVisionInputs(request.images, request.wire_tenant, request.cache_control, cached_tokens);
    vision_s = eng.BindImages(*bound, images, cached_tokens);
  }
  const auto result = RunGen(eng, options, draft_selection);
  if (bound) { eng.ClearImages(*bound); bound = nullptr; }
  // Reset waits on the same stream before the next request reads any state.
  HIP_OK(hipDeviceSynchronize());
  PrintSerialDoneEvent(request, result, cache, hooks, tail_replay, cached_tokens, hits, requests, saved_tokens,
                       cache_saves, cache_saved_bytes, vision_s);
}
inline int Serve(const std::string& ckpt, const ServeSettings& settings) {
  static_assert(kPrefillAuto == kServePrefillAuto && kMaxPrefillRows == kServeMaxPrefillRows);
  const int ctx = settings.ctx;
  const size_t cache_budget = size_t(settings.cache_mib) << 20;
  // A vision tower of plain HF tensors cannot run: say so before the model loads, not after.
  if (settings.vision)
    if (const std::string fault = crucible::VisionTowerFault(ckpt); !fault.empty()) {
      std::fprintf(stderr, "serve error: --vision: %s\n", fault.c_str());
      return 2;
    }
  // Validate and load --lora on host before allocating GPU model weights so bad adapters fail immediately.
  std::optional<crucible::PeftLoraHost> lora_host;
  if (!settings.lora.empty()) {
    try {
      lora_host = crucible::LoadPeftLora(settings.lora);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "serve error: --lora: %s\n", error.what());
      return 2;
    }
  }
  Engine eng(ckpt, ctx, settings.prefill_rows);
  if (lora_host) eng.LoadPeftLora(*lora_host);
  // As in batch serve: a lazy compact MTP cache or loop pass-bank pool would fail on memory at a request, not at startup.
  try {
    eng.EnsureServeMtpCaches(crucible::MtpCacheCaller::kSerialServe);
    if (eng.LoopPassBanks() > 0) eng.EnsureServeLoopBankPool();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "serve error: %s\n", error.what());
    return 2;
  }
  if (settings.vision) eng.EnableVision(ckpt);
  if (!settings.dflash.empty()) {
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
    eng.LoadDFlash2(settings.dflash);
#else
    std::fprintf(stderr, "serve error: --dflash is only supported on Qwen4 GPU builds\n");
    return 2;
#endif
  }
  PrefixCache<ConversationSnapshot, ConversationPolicy> cache(cache_budget);
  // The budget is this server's snapshot memory, so evicted snapshot chunks stay pinned for the next save.
  SnapshotChunkPool::Instance().SetPinnedLimit(cache_budget);
  const uint64_t host_reserve = uint64_t(settings.host_reserve_mib) << 20;
  if (cache_budget)
    std::fprintf(stderr, "conversation cache: %zu bytes budget, host reserve %d MiB\n", cache_budget,
                 settings.host_reserve_mib);
  size_t requests = 0, hits = 0, saved_tokens = 0;
  HIP_OK(hipDeviceSynchronize());
  // the line limit follows the context (serve_line.h); the server reads it from "line_bytes".
  crucible::ServeLineReader reader(0, crucible::ServeLineBytes(ctx));
  PrintSerialReadyEvent(eng, ctx, reader.Limit());
  std::string line;
  bool oversized;
  while (reader.Next(line, oversized)) {
    SequenceState* bound = nullptr;
    try {
      if (oversized) throw std::runtime_error("request exceeds the serve JSON-line limit");
      const ServeRequest request = ParseServeRequest(line, ctx, settings.policy);
      ServeRunRequest(eng, settings, ctx, cache, host_reserve, requests, hits, saved_tokens, request, bound);
    } catch (const std::exception& error) {
      if (bound) eng.ClearImages(*bound);
      std::printf("{\"event\":\"error\",\"error\":%s}\n", JsonQuote(error.what()).c_str());
    }
    std::fflush(stdout);
  }
  return 0;
}
