// Opt-in protocol. Each command completes before the frontend sends another command.
#pragma once
#include "../runtime/constraint_vocab.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/prefill_rows.h"
#include "../switches.h"
#include "batch_prefix_cache.h"
#include "batch_serve_loop.h"
#include "batch_session.h"
#include "batch_spec_decoder.h"
#include "batch_state_disk.h"
#include "batched_serve_protocol.h"
#include "batched_serve_settings.h"
#include "paged_pd_bridge.h"
#include "pd_native.h"
#include "serve_line.h"
#include "state_stop.h"
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>

using BatchPrefixCache = BatchPrefixCacheT<Engine>;
using PagedPdBridge = PagedPdBridgeT<Engine>;
using BatchSpecDecoder = BatchSpecDecoderT<Engine>;

// The disk tier's stop rule (kStateFlushSeconds, KeepRunningOnTerm): engine/serve/state_stop.h.
// The disk tier's options: the directory names the state epoch, the checkpoint and every state-changing setting.
inline crucible::StateDiskOptions BatchStateDiskOptions(const std::string& checkpoint, const std::string& dir, int gib,
                                                        int prefill_rows, bool vision, int write_gib_per_day, int max_temp_c,
                                                        int mtp_rows, int write_delay_ms = 0, bool ladder = false,
                                                        const std::string& lora_sha256 = {},
                                                        bool peft_trunk_lora = false) {
  // The state epoch (state_epoch.h): stamped into the binary by the build. An unstamped binary uses its own sha256.
  bool stamped = false;
  const std::string epoch = crucible::StateEpochOrHash(crucible::StateEpochSlotDigits(), [] {
    std::string binary = crucible::FileSha256("/proc/self/exe");
    if (binary.empty()) throw std::runtime_error("state disk: cannot read the engine binary");
    return binary;
  }, &stamped);
  auto settings = crucible::BatchStateDiskSettings(checkpoint, prefill_rows, vision, mtp_rows,
                                                   crucible::SwitchEnvironment(),
                                                   crucible::QsaKvLayoutFromEnv());
  // The same-second proof's states have their own folder; the default identity does not change.
  if (write_delay_ms) settings.push_back("write_delay_ms=" + std::to_string(write_delay_ms));
  if (const std::string lora_tag = crucible::LoraStateDiskSetting(lora_sha256, peft_trunk_lora); !lora_tag.empty())
    settings.push_back(lora_tag);
  const auto identity = crucible::StateDiskIdentityFor(epoch, crucible::CheckpointSha256(checkpoint), settings);
  std::fprintf(stderr, "state_disk epoch source=%s epoch=%s\n", stamped ? "stamped" : "binary", epoch.substr(0, 16).c_str());
  crucible::StateDiskOptions options;
  options.root = dir;
  options.identity = identity.sha;
  options.directory = identity.directory;
  options.budget = uint64_t(gib) << 30;
  options.write_per_day = crucible::DailyWriteBytes(write_gib_per_day);
  options.thermal_pause_celsius = max_temp_c;
  options.write_delay_ms = unsigned(std::max(write_delay_ms, 0));
  options.ladder = ladder;
  return options;
}

// The ready event's "fit" object (memory stage 2): the step, the requested layout, the fitted cache budget and the
// measured memory. The fitted slot count and --ctx are the event's own "streams" and "context". Numbers only.
inline std::string BatchFitJson(const crucible::FitLayout& layout, int streams, int context, uint64_t cache_budget) {
  return std::string("{\"step\":\"") + crucible::FitStepName(layout.step) + "\",\"requested\":{\"streams\":" +
         std::to_string(streams) + ",\"context\":" + std::to_string(context) + ",\"cache_mib\":" +
         std::to_string(cache_budget >> 20) + "},\"cache_mib\":" + std::to_string(layout.cache_budget >> 20) +
         ",\"free_bytes\":" + std::to_string(layout.free_bytes) + ",\"need_bytes\":" + std::to_string(layout.need_bytes) +
         "}";
}

// The batched serve loop (batch-v1 over BatchSession<Engine>) in three parts, so that the CLI and an in-process host
// (the serve-line functions of the C ABI, engine/ffi/engine_ffi.hip) run the same code:
// - Start: the settings, the engine, the session and its hooks, and the ready event.
// - Handle: one command line in, its event lines out (crucible::BatchCommandLoop, batch_serve_loop.h).
// - Finish: at the end of input, the states that the next start of this binary can use go to the disk.
// The event lines go to a crucible::BatchServeOutput. Exceptions leave the parts as before; the caller maps them with
// crucible::BatchedServeGuard (the CLI: TryBatchedServeCommand).
class BatchedServeLoop {
 public:
  // args: the CLI arguments after "serve CKPT". cli: the CLI's process rules (KeepRunningOnTerm with a state disk:
  // SIGTERM and SIGINT do not end the process). Returns 0 and sets loop after the ready event, or the exit status of a
  // start failure whose text is on stderr.
  static int Start(const std::string& checkpoint, std::span<const std::string_view> args, crucible::BatchServeOutput& out,
                   bool cli, std::unique_ptr<BatchedServeLoop>& loop) {
    static_assert(kMaxStreams==crucible::kServeBatchSlots);
    const auto settings=crucible::ParseBatchedServeSettings(args);
    // Read and check the head file before the model loads, so a bad file costs no load time.
    std::vector<int> draft_blocks;
    if (!settings.draft_blocks.empty())
      draft_blocks=crucible::ReadServeDraftBlocks(settings.draft_blocks,crucible::kVocab/128);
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
    // --admission-reserve-mib, before the admission check runs.
    if (settings.admission_reserve_mib > 0)
      SetAdmissionReserveBytes(AdmissionReserveFromMib(uint64_t(settings.admission_reserve_mib)));
    std::unique_ptr<BatchedServeLoop> self(new BatchedServeLoop(out));
    if (const int status = self->Setup(checkpoint, settings, draft_blocks, cli, lora_host ? &*lora_host : nullptr))
      return status;
    loop = std::move(self);
    return 0;
  }

  // One command line (oversized: it passed LineLimit()). Returns false when the session is poisoned: the engine stops,
  // and Finish must not run (the CLI exits 1).
  bool Handle(const std::string& line, bool oversized) { return commands_->Handle(line, oversized); }

  // End of input: the server stops this engine. Write the states that the next start of this binary can use.
  void Finish() {
    if (engine_ && engine_->PagedKvController()) engine_->PagedKvController()->FlushSpills();
    if (cache_) cache_->FlushToDisk(kStateFlushSeconds, session_->FrontierPoints());
  }

  // The serve line limit ("line_bytes" of the ready event): crucible::ServeLineBytes(Context()).
  size_t LineLimit() const { return line_limit_; }
  // The largest slot context after the memory fit (the "context" of the ready event).
  int Context() const { return context_; }

  ~BatchedServeLoop() {
    // Destroy members in strict reverse dependency order: commands_ refers to session_, session_ holds hooks
    // into paged_pd_, cache_, and spec_, paged_pd_/cache_ hold MTP pointers to spec_, all refer to engine_,
    // and engine_ holds a pointer to scores_.
    commands_.reset();
    session_.reset();
    paged_pd_.reset();
    cache_.reset();
    spec_.reset();
    engine_.reset();
    scores_.reset();
  }
  BatchedServeLoop(const BatchedServeLoop&) = delete;
  BatchedServeLoop& operator=(const BatchedServeLoop&) = delete;

 private:
  explicit BatchedServeLoop(crucible::BatchServeOutput& out) : out_(out) {}

  // The shape of this start: the requested one, or the largest one that the memory fit allows.
  struct Layout {
    int context, streams, mtp_rows;
    size_t cache_budget;
    bool paged;       // the unified paged KV pool
    std::string fit;  // the ready event's "fit" object (empty: the layout is the requested one)
  };

  // The engine, the session and its hooks, then the ready event. Returns the exit status of a start failure, or 0.
  int Setup(const std::string& checkpoint, const crucible::BatchedServeSettings& settings,
            const std::vector<int>& draft_blocks, bool cli, const crucible::PeftLoraHost* lora_host) {
    // A vision tower of plain HF tensors cannot run: say so before the model loads, not after.
    if (settings.vision)
      if (const std::string fault = crucible::VisionTowerFault(checkpoint); !fault.empty()) {
        std::fprintf(stderr, "serve error: --vision: %s\n", fault.c_str());
        return 2;
      }
    Layout layout{settings.ctx, settings.streams,
                  // Each slot's MTP cache holds the positions that the server's default window needs, not the context.
                  crucible::MtpSlotRows(settings.ctx, settings.mtp_window), size_t(settings.cache_mib) << 20,
                  settings.short_streams == 0 && !crucible::SwitchText("CRUCIBLE_LOOP_ADAPTER"), {}};
    LoadEngine(checkpoint, settings, layout, lora_host);
    Engine& engine = *engine_;
    // The reserve that the memory fit and the admission check use (--admission-reserve-mib), also without a cache.
    std::fprintf(stderr, "%s\n", crucible::AdmissionReserveLine().c_str());
    if (settings.fit && !layout.paged) FitMemory(settings, layout);
    session_ = std::make_unique<crucible::BatchSession<Engine>>(
        engine, layout.streams, layout.paged ? 0 : layout.cache_budget, settings.short_streams, settings.short_ctx);
    crucible::BatchSession<Engine>& session = *session_;
    // Engine::AblPass supports per-row stock+ablate masking in one GPU pass; looped/LoRA/steer still isolate.
    session.SetAddonBucketOptions(crucible::BucketPlannerOptions{crucible::kMaxStreams, true});
    engine.EnsureServeMtpCaches(crucible::MtpCacheCaller::kBatchedServe);
    if (!settings.pd.role.empty() && !layout.cache_budget)
      throw std::invalid_argument("native PD requires a conversation cache");
    if (layout.paged) ConfigurePagedPool(checkpoint, settings, layout);
    else if (layout.cache_budget) ConfigureCache(checkpoint, settings, layout);
    BatchPrefixCache* const cache = cache_.get();
    if (!ConfigureResume()) return 2;
    spec_ = std::make_unique<BatchSpecDecoder>(engine, draft_blocks);
    session.SetSpecHooks(spec_->Hooks());
    // Structured output (struct-guard.md): the compile never runs on this loop. The
    // service's worker loads the vocabulary from the checkpoint's tokenizer.json at the first constrained request (a
    // server that sends none pays nothing) and compiles in the helper process; an open of a spec that still compiles
    // is refused as constraint_pending, and the server opens it again.
    session.SetConstraintFactory(crucible::ServeConstraintFactory(crucible::StartConstraintService(
        [checkpoint] {
          return crucible::LoadConstraintVocab(crucible::FindTokenizerJson(checkpoint), crucible::kVocab, 248046);
        })));
    if (!ConfigurePassRows()) return 2;
    if (cache && settings.dflash.empty()) cache->SetMtp(spec_.get());
    if (paged_pd_ && settings.dflash.empty()) paged_pd_->SetMtp(spec_.get());
    engine.WarmPlans(session.MaxPackedCap());
    HIP_OK(hipDeviceSynchronize());
    // `memory ready` comes before the slots and checkpoints; this is the headroom that the cache really has.
    Engine::ReportMemory("serve");
    const bool disk = (cache && cache->DiskOn()) ||
                      (engine.PagedKvController() && engine.PagedKvController()->SpillStore() != nullptr);
    // An in-process host owns its signals: it stops the loop with Finish (the C ABI's crucible_serve_stop).
    if (disk && cli) KeepRunningOnTerm();
    // The line limit follows the largest slot context (serve_line.h); the server reads it from "line_bytes".
    context_ = layout.context;
    line_limit_ = crucible::ServeLineBytes(layout.context);
    const crucible::BatchReadyFields ready = ReadyFields(settings, layout);
    out_.Line(crucible::BatchReadyLine(ready));
    out_.Flush();
    commands_ = std::make_unique<crucible::BatchCommandLoop<Engine>>(engine, session, layout.context, out_,
                                                                     settings.mtp_window);
    return 0;
  }

  void LoadEngine(const std::string& checkpoint, const crucible::BatchedServeSettings& settings, const Layout& layout,
                  const crucible::PeftLoraHost* lora_host) {
#ifdef QWEN4_MODEL_TARGET
    const char* setting = crucible::SwitchText("CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF");
    if (setting && *setting && layout.paged && settings.pd.role.empty() && !crucible::NumericsExact()) {
      double high = 0;
      const char* end = setting + std::strlen(setting);
      const auto parsed = std::from_chars(setting, end, high);
      if (parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(high) && high > 0)
        scores_ = std::make_unique<crucible::DeepConfReadout>();
    }
#endif
    engine_ = std::make_unique<Engine>(checkpoint, layout.context, settings.prefill_rows, layout.mtp_rows,
                                       /*phase_routing=*/true, /*paged_kv=*/layout.paged, scores_.get());
    if (lora_host) engine_->LoadPeftLora(*lora_host);
    if (settings.vision) engine_->EnableVision(checkpoint);
    if (settings.dflash.empty()) return;
#ifdef QWEN4_MODEL_TARGET
    engine_->LoadDFlash2(settings.dflash, layout.streams);
#else
    throw std::invalid_argument("--dflash is only supported on Qwen4 GPU builds");
#endif
  }

  // Memory stage 2: the layout that fits now. A layout that fits stays as requested, and the ready event is the same.
  void FitMemory(const crucible::BatchedServeSettings& settings, Layout& layout) {
    crucible::FitLayout fit = engine_->FitServeLayout(layout.streams, layout.cache_budget, settings.short_streams,
                                                      settings.short_ctx);
    if (fit.step == crucible::FitStep::kRequested) return;
    bool measure_short = false;
    if (fit.context != layout.context) {
      layout.mtp_rows = crucible::MtpSlotRows(fit.context, settings.mtp_window);
      engine_->FitContext(fit.context, layout.mtp_rows);
      const auto measured = engine_->FitCacheAfterContext(fit.streams, layout.cache_budget, fit.cache_budget,
                                                          settings.short_streams, settings.short_ctx);
      measure_short = !measured;
      if (measured) fit.cache_budget = *measured;
    }
    layout.fit = BatchFitJson(fit, layout.streams, layout.context, layout.cache_budget);
    engine_->SetServeFitNote(
        crucible::FitRefusalNote(fit, layout.streams, layout.context, layout.cache_budget, measure_short));
    layout.streams = fit.streams;
    layout.context = fit.context;
    layout.cache_budget = fit.cache_budget;
  }

  // The unified KV pool: its segments from the memory that is free now, its options, and native PD on it.
  void ConfigurePagedPool(const std::string& checkpoint, const crucible::BatchedServeSettings& settings,
                          const Layout& layout) {
    Engine& engine = *engine_;
    const uint64_t page_bytes =
        crucible::QsaPagedPagePayloadBytes(kQsaTrunkLayers, engine.QsaKvLayout(), engine.QsaPoolBf16());
    const uint64_t seg_bytes = uint64_t(crucible::kQsaPagesPerSegment) * page_bytes;
    // ConfigurePagedKvPool allocates the paged cut buffer after this measure, so it is not free for segments. The live
    // checks of the pool measure again later and see it.
    const uint64_t host_free = crucible::AvailableHostMemoryForStart().value_or(0), cut_bytes = engine.PagedCutBytes();
    const uint64_t host_avail = host_free > cut_bytes ? host_free - cut_bytes : 0;
    const uint64_t pd_reserve_bytes =
        !settings.pd.role.empty()
            ? uint64_t(crucible::pd::Reserve::For(engine.ActiveSequence(), layout.cache_budget,
                                                  settings.pd.role == "recv", settings.pd).bytes)
            : 0;
    const uint64_t reserve_bytes = (uint64_t(settings.host_reserve_mib) << 20) + pd_reserve_bytes;
    const uint64_t headroom = host_avail > reserve_bytes ? (host_avail - reserve_bytes) : 0;
    uint32_t max_segments = static_cast<uint32_t>(std::min<uint64_t>(headroom / seg_bytes, crucible::kQsaMaxSegments));
    if (max_segments == 0) {
      if (host_avail >= seg_bytes + pd_reserve_bytes + (uint64_t(512) << 20)) max_segments = 1;
      else throw crucible::AdmissionRefused("unified KV pool: insufficient memory for minimum Qwen4 KV segment");
    }
    const uint32_t min_segments = std::min(settings.kv_min_segments ? settings.kv_min_segments : 2u, max_segments);
    crucible::QsaKvPoolOptions pool_opts;
    pool_opts.max_slots = layout.streams;
    pool_opts.pages_per_segment = crucible::kQsaPagesPerSegment;
    pool_opts.min_segments = min_segments;
    pool_opts.max_segments = max_segments;
    pool_opts.reserve_bytes = reserve_bytes;
    const uint64_t budget = layout.cache_budget;
    pool_opts.cache_budget_bytes =
        budget > 0 ? (budget > pd_reserve_bytes ? budget - pd_reserve_bytes : uint64_t(0)) : (uint64_t(2048) << 20);
    pool_opts.idle_shrink_seconds = settings.kv_idle_shrink_seconds;
    pool_opts.cold_max_idle_seconds = settings.kv_cold_max_idle_seconds;
    pool_opts.state_dir = settings.state_dir;
    pool_opts.state_disk_gib = settings.state_disk_gib;
    pool_opts.state_disk_write_gib_per_day = settings.state_write_gib_per_day;
    pool_opts.state_disk_max_temp_c = settings.state_disk_max_temp_c;
    pool_opts.state_disk_write_delay_ms = settings.state_write_delay_ms;
    const uint64_t checkpoint_budget_bytes = pool_opts.cache_budget_bytes;
    pool_opts.runtime_identity_key = engine.PagedSpillIdentityKey(checkpoint, settings.vision);
    engine.ConfigurePagedKvPool(std::move(pool_opts));
    session_->SetUnifiedKvPool(engine.PagedKvController());
    session_->SetPrefillCheckpointInterval(settings.prefill_checkpoint_interval);
    if (settings.prefill_checkpoint_interval > 0) {
      const std::string budget_warn = crucible::FormatPrefillCheckpointBudgetWarning(
          kModelArch, layout.context, settings.prefill_checkpoint_interval, engine.RecurrentCheckpointBytes(),
          checkpoint_budget_bytes);
      if (!budget_warn.empty()) std::fprintf(stderr, "%s\n", budget_warn.c_str());
    }
    std::fprintf(stderr,
                 "unified kv pool: arch=%s page_bytes=%llu seg_bytes=%llu min_seg=%u max_seg=%u state_dir=%s\n",
                 kModelArch, static_cast<unsigned long long>(page_bytes), static_cast<unsigned long long>(seg_bytes),
                 min_segments, max_segments, settings.state_dir.empty() ? "off" : "on");
    if (settings.pd.role.empty()) return;
    paged_pd_ = std::make_unique<PagedPdBridge>(engine, *engine.PagedKvController(), layout.cache_budget, settings.pd);
    session_->SetCacheHooks(paged_pd_->Hooks());
  }

  // The host cache of an unpaged session, with its disk tier.
  void ConfigureCache(const std::string& checkpoint, const crucible::BatchedServeSettings& settings,
                      const Layout& layout) {
    std::optional<crucible::StateDiskOptions> disk;
    if (!settings.state_dir.empty())
      disk = BatchStateDiskOptions(checkpoint, settings.state_dir, settings.state_disk_gib, engine_->PrefillRows(),
                                   settings.vision, settings.state_write_gib_per_day, settings.state_disk_max_temp_c,
                                   layout.mtp_rows, settings.state_write_delay_ms, settings.state_disk_ladder,
                                   engine_->PeftLoraSha256(), engine_->HasPeftTrunkLora());
    cache_ = std::make_unique<BatchPrefixCache>(*engine_, layout.cache_budget, settings.session_replay, layout.streams,
                                                settings.slot_resume, settings.slot_checkpoints,
                                                uint64_t(settings.host_reserve_mib) << 20, std::move(disk),
                                                settings.cache_probation, settings.cache_idle_minutes, settings.pd);
    cache_->SetForkPoints(settings.state_disk_fork && cache_->DiskOn());
    session_->SetCacheHooks(cache_->Hooks());
  }

  // How a prompt resumes from the slot checkpoints. Returns false for a switch value that is not 0 or 1.
  bool ConfigureResume() {
    // Re-send fix A (End points keep the prompt outputs) and fix B (the Pre point) need slot checkpoints: the session
    // asks the checkpoint hooks. The line shows whether they run; there is no switch.
    const bool points = cache_ && cache_->CheckpointsOn();
    if (points) session_->SetPreEnd(crucible::kPreEndMinTokens);
    // CRUCIBLE_EXACT_RESUME=1 makes a longer prompt resume a slot checkpoint only at a
    // core-grid point, so its prefill equals the cold one (BatchSession::SetExactResume). Default off.
    const char* exact_text = crucible::SwitchText("CRUCIBLE_EXACT_RESUME");
    if (exact_text && *exact_text && std::string(exact_text) != "0" && std::string(exact_text) != "1") {
      std::fprintf(stderr, "serve: CRUCIBLE_EXACT_RESUME must be 0 or 1\n");
      return false;
    }
    const bool exact_resume = points && exact_text && std::string(exact_text) == "1";
    session_->SetExactResume(exact_resume);
    // Twin prompts: CRUCIBLE_TWIN=1 lets the first prefill command of a
    // cold request copy the End or Pre point of another slot's prompt (BatchSession::TwinCopy). Exact resume only. Default
    // off; the line is printed only when the switch is set, so the default output keeps its bytes.
    const char* twin_text = crucible::SwitchText("CRUCIBLE_TWIN");
    if (twin_text && *twin_text && std::string(twin_text) != "0" && std::string(twin_text) != "1") {
      std::fprintf(stderr, "serve: CRUCIBLE_TWIN must be 0 or 1\n");
      return false;
    }
    const bool twin = exact_resume && twin_text && std::string(twin_text) == "1";
    session_->SetTwin(twin);
    if (twin_text && *twin_text) std::fprintf(stderr, "slot_checkpoint twin=%d\n", int(twin));
    std::fprintf(stderr, "slot_checkpoint end_resume=%d pre_end=%d pre_end_min=%zu exact_resume=%d\n", int(points),
                 int(points), points ? crucible::kPreEndMinTokens : size_t(0), int(exact_resume));
    return true;
  }

  // CRUCIBLE_PACKED_ROWS: rows of one packed verify pass (default: automatic up to 32 from 4 decoders where
  // the engine runs them, else 8; a value 8 to 32 is a fixed cap). Returns false for a refused value.
  bool ConfigurePassRows() {
    crucible::PackedRowsSetting pass_rows;
    try {
      pass_rows = crucible::PackedRowsOption(crucible::SwitchText("CRUCIBLE_PACKED_ROWS"));
      session_->SetPassRows(pass_rows.rows, pass_rows.wide_from);
    } catch (const std::invalid_argument& error) {
      std::fprintf(stderr, "serve: %s\n", error.what());
      return false;
    }
    std::fputs(crucible::PackedRowsNotice(pass_rows).c_str(), stderr);
    return true;
  }

  crucible::BatchReadyFields ReadyFields(const crucible::BatchedServeSettings& settings, const Layout& layout) {
    Engine& engine = *engine_;
    std::string contexts;
    for (const int slot_context : session_->SlotContexts())
      contexts += (contexts.empty() ? "" : ",") + std::to_string(slot_context);
    crucible::BatchReadyFields ready;
    ready.context = layout.context;
    ready.streams = layout.streams;
    ready.prefill_rows = engine.PrefillRows();
    ready.slot_contexts = contexts;
    ready.line_bytes = line_limit_;
    ready.model = crucible::ReadyModelJson();
    // "state_disk": the engine takes stage commands (the server sends them only then).
    ready.state_disk = cache_ && cache_->DiskOn();
    ready.ablate_request = engine.AblateRequests();
    ready.prefill_batch = engine.CanPrefillBatch();
    ready.prefill_batch_rows = ready.prefill_batch ? engine.PrefillLaunchRows() : 0;
    ready.kv_pool = session_->UnifiedKvPoolOn();
    // An append goes on from decode-written rows. Exact mode promises the bits of a cold prefill, so it starts a new job.
    ready.append = settings.pd.role.empty() && !crucible::NumericsExact();
    // The fork shares the pages of the pool. It copies the state that a cold prefill leaves, so exact mode takes it too.
    ready.fork = session_->UnifiedKvPoolOn() && settings.pd.role.empty();
#ifdef QWEN4_MODEL_TARGET
    ready.fork_route_jitter = ready.fork;
    ready.confidence = ready.fork && engine.ServeConfidenceReady();
#endif
    if (engine.LoopRequests()) {
      ready.loop = ",\"loop_request\":1,\"loop_max_passes\":" + std::to_string(engine.LoopMaxPasses());
      if (engine.LoopPassBanks() > 0) ready.loop += ",\"loop_pass_banks\":" + std::to_string(engine.LoopPassBanks());
      if (engine.LoopContext() > 0) ready.loop += ",\"loop_ctx\":" + std::to_string(engine.LoopContext());
    }
    ready.constraint = crucible::BatchReadyConstraintField();
    ready.output_sampling = crucible::BatchReadyOutputSamplingField();
    if (engine.HasPeftLora()) {
      ready.lora_sha256 = engine.PeftLoraSha256();
      ready.lora_rank = engine.PeftLoraRank();
      ready.lora_registered_modules = engine.PeftLoraRegisteredModules();
      ready.lora_active_modules = engine.PeftLoraActiveModules();
    }
    ready.fit = layout.fit;
    return ready;
  }

  crucible::BatchServeOutput& out_;
  std::unique_ptr<crucible::DeepConfReadout> scores_;
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<BatchSpecDecoder> spec_;
  std::unique_ptr<BatchPrefixCache> cache_;
  std::unique_ptr<PagedPdBridge> paged_pd_;
  std::unique_ptr<crucible::BatchSession<Engine>> session_;
  std::unique_ptr<crucible::BatchCommandLoop<Engine>> commands_;
  int context_ = 0;
  size_t line_limit_ = 0;
};

// The CLI: crucible serve CKPT --streams N ... reads one command per stdin line and writes the events to stdout.
inline std::optional<int> TryBatchedServeCommand(int argc, char** argv) {
  bool requested = false;
  for (int index = 3; index < argc; ++index) requested |= std::string(argv[index]) == "--streams";
  if (!requested) return std::nullopt;
  crucible::StdoutServeOutput out;
  return crucible::BatchedServeGuard(out, [&] {
    std::vector<std::string_view> args;
    for (int index=3;index<argc;++index) args.emplace_back(argv[index]);
    std::unique_ptr<BatchedServeLoop> loop;
    if (const int status = BatchedServeLoop::Start(argv[2], args, out, true, loop)) return status;
    // yarn-line: the line limit follows the largest slot context (serve_line.h), as the ready event reports it.
    const int context = loop->Context();
    crucible::ServeLineReader reader(0, crucible::ServeLineBytes(context));
    // Sampler or allocation failures can follow a state write. No retry is safe.
    if (!crucible::RunServeLines(reader, *loop)) return 1;
    loop->Finish();
    return 0;
  });
}
