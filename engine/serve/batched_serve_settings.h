// Keep startup validation independent from device allocation.
#pragma once
#include "serve_settings.h"
#include "pd_options.h"
#include "../layers/numerics.h"
#include "../runtime/prefill_checkpoints.h"
#include "../runtime/state_disk_limits.h"
#include "../switches.h"
#include "../gfx1151/limits.h"
#include <algorithm>
#include <cmath>
#include <string>
namespace crucible {
inline constexpr int kServeBatchSlots = kMaxStreams;
struct BatchedServeSettings {
  int ctx=32768, streams=0, prefill_rows=kServePrefillAuto, cache_mib=0;
  int host_reserve_mib=kServeHostReserveMib;  // MemAvailable that each cache save keeps free
  int admission_reserve_mib=0;  // --admission-reserve-mib; 0 keeps kAdmissionReserve (9216 MiB)
  // Slot classes (G4): the last short_streams slots hold short_ctx tokens.
  int short_streams=0, short_ctx=0;
  bool session_replay=false;  // G15 opt-in A/B; needs the conversation cache
  // With session replay: a turn that repeats the tail still on its slot resumes there, with no host restore.
  // 0 keeps the host restore (the A/B gate: outputs must be equal).
  bool slot_resume=true;
  // With session replay: in-slot checkpoints at a turn's start, last chunk boundary and prompt end
  // (slot_checkpoints.h). A turn that leaves the previous output resumes there. 0 turns them off (the A/B gate).
  bool slot_checkpoints=true;
  bool vision=false;          // load the vision tower and accept request images
  // A cache state that no later request used leaves first and is never a protected resume point (speed only).
  bool cache_probation=true;
  // A session state that no request used for this many minutes may leave the host cache (to disk with a state dir).
  int cache_idle_minutes=0;
  uint32_t kv_min_segments=0;
  double kv_idle_shrink_seconds=45.0;
  double kv_cold_max_idle_seconds=0.0;
  int prefill_checkpoint_interval=0;
  // The disk tier (state_disk.h): a directory inside $HOME for spilled states, empty for off, and its size limit.
  std::string state_dir;
  int state_disk_gib=64;
  bool state_disk_gib_set=false;
  // SSD wear guard: GiB that the tier may write in one local day (0: it only reads).
  int state_write_gib_per_day=300;
  int state_disk_max_temp_c=0;
  bool state_write_set=false;
  int state_write_delay_ms=0;  // the same-second GPU test only (an earlier change): each state write waits this long
  bool state_write_delay_set=false;
  // The branch ladder (state_disk.h): a new state keeps the longest older state of each
  // ladder bucket of its branch, so a backtrack finds a near state. 0 (the default): the earlier
  // prune rule (the 2 newest older states).
  bool state_disk_ladder=false;
  bool state_disk_ladder_set=false;
  // The fork point: at a release, the longest slot point below the tail goes to disk
  // too, as a derived state (one state file). Off by default until its load test passes.
  bool state_disk_fork=false;
  bool state_disk_fork_set=false;
  // The server's default MTP window (serve --mtp-window). It sizes each slot's MTP cache (draft_warmup.h MtpSlotRows,
  // an earlier change); 0 (the whole prompt) keeps the context. Requests still choose their own window.
  int mtp_window=kDefaultMtpPrefix;
  // serve --draft-blocks FILE: the block IDs of the served draft head; empty keeps the embedded 64K head.
  // The head changes only drafts, never an output.
  std::string draft_blocks;
  // serve --lora DIR: optional startup lm_head-only PEFT LoRA adapter directory.
  std::string lora;
  std::string dflash;
  // Memory stage 2 (batch_admission.h FitServeLayout): a layout that does not fit the free memory at start becomes the
  // largest one that does. "--fit off" keeps the requested layout, which the start then refuses.
  bool fit=true;
  pd::Options pd;
};
namespace detail {
inline std::optional<bool> TryParseBinaryBatchOption(std::string_view value) {
  const int parsed = ServeNumber<int>(value);
  if (parsed < 0 || parsed > 1) return std::nullopt;
  return parsed != 0;
}
inline bool IsValidBatchPathOption(std::string_view value, bool require_absolute) {
  return !value.empty() && (!require_absolute || value.front() == '/') && value.size() <= 4096 &&
         !std::any_of(value.begin(), value.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20 || c == 0x7f; });
}
inline void ApplyBatchedServeOption(std::string_view key, std::string_view value, BatchedServeSettings& result,
                                    bool& has_pd) {
  if (key.starts_with("--pd-")) {
    has_pd = true;
    result.pd.Parse(key, value);
  }
  else if (key=="--ctx") result.ctx=ServeNumber<int>(value);
  else if (key=="--streams") result.streams=ServeNumber<int>(value);
  else if (key=="--prefill") result.prefill_rows=ServeNumber<int>(value);
  else if (key=="--conversation-cache-mib") result.cache_mib=ServeNumber<int>(value);
  else if (key=="--host-reserve-mib") result.host_reserve_mib=ServeNumber<int>(value);
  else if (key=="--kv-idle-shrink-seconds") {
    result.kv_idle_shrink_seconds=ServeNumber<double>(value);
    if (!std::isfinite(result.kv_idle_shrink_seconds) || result.kv_idle_shrink_seconds<0.0)
      throw std::invalid_argument("--kv-idle-shrink-seconds must be finite and nonnegative");
  }
  else if (key=="--kv-cold-max-idle-seconds") {
    result.kv_cold_max_idle_seconds=ServeNumber<double>(value);
    if (!std::isfinite(result.kv_cold_max_idle_seconds) || result.kv_cold_max_idle_seconds<0.0)
      throw std::invalid_argument("--kv-cold-max-idle-seconds must be finite and nonnegative");
  }
  else if (key=="--kv-min-segments") {
    result.kv_min_segments=ServeNumber<uint32_t>(value);
    if (result.kv_min_segments>256) throw std::invalid_argument("--kv-min-segments must be in [0,256]");
  }
  else if (key=="--prefill-checkpoint-interval") result.prefill_checkpoint_interval=ServeNumber<int>(value);
  else if (key=="--admission-reserve-mib") {
    const int parsed=ServeNumber<int>(value);
    if (parsed<1024 || parsed>1048576) throw std::invalid_argument("admission-reserve-mib must be an integer in [1024,1048576]");
    result.admission_reserve_mib=parsed;
  }
  else if (key=="--short-streams") result.short_streams=ServeNumber<int>(value);
  else if (key=="--short-ctx") result.short_ctx=ServeNumber<int>(value);
  else if (key=="--session-replay") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("session-replay must be 0 or 1");
    result.session_replay=*parsed;
  }
  else if (key=="--slot-resume") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("slot-resume must be 0 or 1");
    result.slot_resume=*parsed;
  }
  else if (key=="--slot-checkpoints") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("slot-checkpoints must be 0 or 1");
    result.slot_checkpoints=*parsed;
  }
  else if (key=="--cache-probation") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("cache-probation must be 0 or 1");
    result.cache_probation=*parsed;
  }
  else if (key=="--cache-idle-minutes") {
    result.cache_idle_minutes=ServeNumber<int>(value);
    if (result.cache_idle_minutes<0 || result.cache_idle_minutes>10080)
      throw std::invalid_argument("cache-idle-minutes must be in [0,10080]");
  }
  else if (key=="--state-dir") {
    if (!IsValidBatchPathOption(value, true)) throw std::invalid_argument("state-dir must be an absolute directory path");
    result.state_dir=std::string(value);
  }
  else if (key=="--state-disk-gib") {
    result.state_disk_gib=ServeNumber<int>(value);
    result.state_disk_gib_set=true;
    if (result.state_disk_gib<1 || result.state_disk_gib>65536) throw std::invalid_argument("state-disk-gib must be in [1,65536]");
  }
  else if (key=="--state-disk-write-gib-per-day") {
    result.state_write_gib_per_day=ParseDailyWriteGiB(value);
    result.state_write_set=true;
  }
  else if (key=="--state-disk-max-temp-c") result.state_disk_max_temp_c=ParseDiskMaxTemp(value);
  else if (key=="--state-disk-write-delay-ms") {
    result.state_write_delay_ms=ServeNumber<int>(value);
    result.state_write_delay_set=true;
    if (result.state_write_delay_ms<0 || result.state_write_delay_ms>60000)
      throw std::invalid_argument("state-disk-write-delay-ms must be in [0,60000]");
  }
  else if (key=="--state-disk-ladder") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("state-disk-ladder must be 0 or 1");
    result.state_disk_ladder=*parsed;
    result.state_disk_ladder_set=true;
  }
  else if (key=="--state-disk-fork") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("state-disk-fork must be 0 or 1");
    result.state_disk_fork=*parsed;
    result.state_disk_fork_set=true;
  }
  else if (key=="--mtp-window") {
    result.mtp_window=ServeNumber<int>(value);
    if (result.mtp_window<0 || result.mtp_window>262144) throw std::invalid_argument("mtp-window must be in [0,262144]");
  }
  else if (key=="--draft-blocks") {
    if (!IsValidBatchPathOption(value, true)) throw std::invalid_argument("draft-blocks must be an absolute file path");
    result.draft_blocks=std::string(value);
  }
  else if (key=="--dflash") {
    if (!IsValidBatchPathOption(value, false)) throw std::invalid_argument("dflash requires a directory path");
    result.dflash=std::string(value);
  }
  else if (key=="--lora") {
    if (!IsValidBatchPathOption(value, false)) throw std::invalid_argument("lora requires a directory path");
    result.lora=std::string(value);
  }
  else if (key=="--fit") {
    if (value!="auto" && value!="off") throw std::invalid_argument("fit must be auto or off");
    result.fit=value=="auto";
  }
  else if (key=="--vision") {
    const auto parsed=TryParseBinaryBatchOption(value);
    if (!parsed) throw std::invalid_argument("vision must be 0 or 1");
    result.vision=*parsed;
  }
  else if (key=="--host" || key=="--port" || key=="--api-key-file")
    throw std::invalid_argument(std::string(key) +
        " is an option of python -m server, not of the engine. Run the server from the install folder.");
  else throw std::invalid_argument("unsupported batch option");
}
inline void ValidateBatchedServeSettings(BatchedServeSettings& result, const std::set<std::string_view>& seen,
                                         bool has_pd) {
  const RopeSetting rope=RopeSettingFromEnv();
  if (result.ctx<1 || result.ctx>rope.ContextCap() || result.streams<1 || result.streams>kServeBatchSlots)
    throw std::invalid_argument("invalid batch context or stream count");
  // v1 (review M2): a YaRN state never goes to the disk tier. The tier does not
  // record the mode yet, so any YaRN word (yarn:F and auto:F) refuses it.
  if (rope.allow != RopeMode::Plain && !result.state_dir.empty())
    throw std::invalid_argument("CRUCIBLE_ROPE_MODE=yarn:F or auto:F keeps states out of the disk tier: remove --state-dir");
  if (result.prefill_rows<kServePrefillAuto || result.prefill_rows>kServeMaxPrefillRows)
    throw std::invalid_argument("batch prefill rows exceed the supported range");
  const bool paged = result.short_streams == 0 && !SwitchText("CRUCIBLE_LOOP_ADAPTER");
  CheckPrefillCheckpointInterval(result.prefill_checkpoint_interval, NumericsExact());
  if (result.prefill_checkpoint_interval > 0 && !paged)
    throw std::invalid_argument("--prefill-checkpoint-interval requires unified paged KV");
  if (!paged && !seen.contains("--conversation-cache-mib")) result.cache_mib=kLegacyCacheMib;
  if (result.cache_mib<0 || result.cache_mib>kServeMaxCacheMib)
    throw std::invalid_argument("batch cache budget must fit 0..131072 MiB");
  CheckHostReserve(result.host_reserve_mib);
  if (result.kv_cold_max_idle_seconds>0.0 && result.kv_idle_shrink_seconds==0.0)
    throw std::invalid_argument("--kv-cold-max-idle-seconds needs idle contraction (--kv-idle-shrink-seconds above 0)");
  if (result.session_replay && !result.cache_mib && !paged)
    throw std::invalid_argument("session replay needs --conversation-cache-mib");
  if (!result.state_dir.empty() && !result.session_replay)
    throw std::invalid_argument("state-dir needs --session-replay 1 and a conversation cache");
  if (seen.contains("--state-disk-max-temp-c") && result.state_dir.empty())
    throw std::invalid_argument("state-disk-max-temp-c needs --state-dir");
  if ((result.state_disk_gib_set || result.state_write_set || result.state_write_delay_set) && result.state_dir.empty())
    throw std::invalid_argument("state-disk-gib, state-disk-write-gib-per-day and state-disk-write-delay-ms need --state-dir");
  if (result.state_disk_ladder_set && result.state_dir.empty())
    throw std::invalid_argument("state-disk-ladder needs --state-dir");
  if (result.state_disk_fork_set && result.state_dir.empty())
    throw std::invalid_argument("state-disk-fork needs --state-dir");
  // Slot 0 keeps the full context, so every request that fits --ctx has a slot.
  if (result.short_streams<0 || result.short_streams>=result.streams ||
      (result.short_streams ? result.short_ctx<1 || result.short_ctx>=result.ctx : result.short_ctx!=0))
    throw std::invalid_argument("short streams need 1..streams-1 slots and a short context below --ctx");
  if (has_pd) result.pd.Validate();
}
} // namespace detail
inline BatchedServeSettings ParseBatchedServeSettings(std::span<const std::string_view> args) {
  bool has_pd = false;
  BatchedServeSettings result;
  std::set<std::string_view> seen;
  for (size_t index=0;index<args.size();) {
    const auto key=args[index++];
    if (!seen.insert(key).second) throw std::invalid_argument("duplicate batch option");
    if (key == "--pd-sampled") {
      has_pd = result.pd.sampled = true;
      continue;
    }
    if (key == "--pd-mtp") {
      has_pd = result.pd.mtp = true;
      continue;
    }
    if (index == args.size()) throw std::invalid_argument(std::string(key) + " needs a value");
    detail::ApplyBatchedServeOption(key, args[index++], result, has_pd);
  }
  detail::ValidateBatchedServeSettings(result, seen, has_pd);
  return result;
}
} // namespace crucible
