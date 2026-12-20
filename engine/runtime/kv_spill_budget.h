// Rate-limited, wear-capped, and thermally gated async SSD spill budget for paged KV eviction.
// Every decision runs in O(1) and never blocks active requests when the spill tier saturates.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace crucible {

enum class SpillDecision : uint8_t {
  Enqueue = 0,
  DropWriteCap = 1,
  DropRateLimited = 2,
  DropQueueFull = 3,
  DropThermal = 4,
};

inline const char* SpillDecisionName(SpillDecision decision) noexcept {
  switch (decision) {
    case SpillDecision::Enqueue: return "enqueue";
    case SpillDecision::DropWriteCap: return "drop_write_cap";
    case SpillDecision::DropRateLimited: return "drop_rate_limited";
    case SpillDecision::DropQueueFull: return "drop_queue_full";
    case SpillDecision::DropThermal: return "drop_thermal";
  }
  return "unknown";
}

struct SpillBudgetConfig {
  // Daily NVMe endurance cap in bytes (matches --state-disk-write-gib-per-day; 0 disables spills).
  uint64_t daily_write_cap_bytes = uint64_t(300) << 30;
  // Sustained instantaneous spill rate in bytes/second (0 drops all spills as rate-limited).
  uint64_t max_rate_bytes_per_sec = uint64_t(256) << 20;
  // Token-bucket burst capacity in bytes (0 defaults to one second of max_rate_bytes_per_sec).
  uint64_t burst_bytes = uint64_t(512) << 20;
  // Bounded pending spill queue depth in pages and bytes (0 disables queueing).
  uint32_t max_pending_pages = 256;
  uint64_t max_pending_bytes = uint64_t(128) << 20;
  // A full page queue must still leave room for recurrent state.
  uint64_t max_pending_aux_bytes = uint64_t(256) << 20;
  // Optional NVMe temperature gate: spill proceeds only while temp_c < max_nvme_temp_c.
  bool thermal_gate_enabled = true;
  double max_nvme_temp_c = 73.0;
};

struct SpillTicket {
  uint64_t ticket_id = 0;
  uint64_t budget_id = 0;
  uint64_t bytes = 0;
  uint64_t day_id = 0;
  bool active = false;
};

struct SpillBudgetStats {
  uint64_t enqueued = 0;
  uint64_t completed = 0;
  uint64_t failed = 0;
  uint64_t drop_write_cap = 0;
  uint64_t drop_rate_limited = 0;
  uint64_t drop_queue_full = 0;
  uint64_t drop_thermal = 0;
  uint64_t total_bytes_written = 0;
};

class SpillBudget {
 public:
  explicit SpillBudget(SpillBudgetConfig config = {})
      : config_(config), budget_id_(NextBudgetId()) {
    burst_cap_ = EffectiveBurst(config_);
    tokens_ = static_cast<double>(burst_cap_);
  }

  // Decides in O(1) whether an evicted cold page of `bytes` may enter the async SSD spill queue.
  // Saturated or over-budget pages return a Drop* decision immediately without blocking.
  // Requires a SpillTicket reference so callers cannot leak pending slots by omitting the ticket.
  SpillDecision TryEnqueue(uint64_t bytes, double now_s, uint64_t day_id, double nvme_temp_c,
                           SpillTicket& ticket_out) {
    return Reserve(Kind::Eviction, bytes, now_s, day_id, nvme_temp_c, ticket_out);
  }

  // A write-through occupies a page queue slot but leaves the physical page in ColdCached.
  SpillDecision TryReserveWriteThrough(uint64_t bytes, double now_s, uint64_t day_id, double nvme_temp_c,
                                       SpillTicket& ticket_out) {
    return Reserve(Kind::WriteThrough, bytes, now_s, day_id, nvme_temp_c, ticket_out);
  }

  SpillDecision TryReserveAuxiliaryWrite(uint64_t bytes, double now_s, uint64_t day_id, double nvme_temp_c,
                                         SpillTicket& ticket_out) {
    return Reserve(Kind::Checkpoint, bytes, now_s, day_id, nvme_temp_c, ticket_out);
  }

  void RestoreDailyWrittenBytes(uint64_t day_id, uint64_t written_bytes) noexcept {
    RollDay(day_id);
    if (has_day_ && day_id == current_day_id_ && written_bytes > day_written_bytes_) {
      day_written_bytes_ = written_bytes;
    }
  }

  // Finalizes an in-flight async spill ticket in O(1).
  // Rejects copied, already-completed, fabricated, or cross-budget tickets without mutating state.
  bool Complete(SpillTicket& ticket, bool succeeded) noexcept {
    if (!ticket.active || ticket.budget_id != budget_id_) return false;
    const auto it = active_tickets_.find(ticket.ticket_id);
    if (it == active_tickets_.end()) {
      ticket.active = false;
      return false;
    }
    const ActiveTicket record = it->second;
    active_tickets_.erase(it);
    ticket.active = false;

    if (record.kind == Kind::Eviction) --pending_pages_;
    if (record.kind == Kind::Checkpoint) {
      pending_aux_bytes_ -= record.bytes;
    } else {
      --queued_pages_;
      pending_page_bytes_ -= record.bytes;
    }
    if (has_day_ && record.day_id == current_day_id_) {
      day_reserved_bytes_ = day_reserved_bytes_ >= record.bytes ? day_reserved_bytes_ - record.bytes : 0;
      if (succeeded) {
        day_written_bytes_ = SaturatingAdd(day_written_bytes_, record.bytes);
      }
    }
    if (succeeded) {
      ++stats_.completed;
      stats_.total_bytes_written = SaturatingAdd(stats_.total_bytes_written, record.bytes);
    } else {
      ++stats_.failed;
    }
    return true;
  }

  bool CheckpointQueueBusy(uint64_t bytes) const noexcept {
    return bytes <= config_.max_pending_aux_bytes && pending_aux_bytes_ > config_.max_pending_aux_bytes - bytes;
  }
  uint32_t PendingPages() const noexcept { return pending_pages_; }
  uint64_t PendingBytes() const noexcept { return SaturatingAdd(pending_page_bytes_, pending_aux_bytes_); }
  uint64_t DayWrittenBytes() const noexcept { return day_written_bytes_; }
  uint64_t DayReservedBytes() const noexcept { return day_reserved_bytes_; }
  uint64_t CurrentDayId() const noexcept { return current_day_id_; }
  double AvailableTokens() const noexcept { return tokens_; }
  const SpillBudgetConfig& Config() const noexcept { return config_; }
  const SpillBudgetStats& Stats() const noexcept { return stats_; }

 private:
  enum class Kind { Eviction, WriteThrough, Checkpoint };
  struct ActiveTicket {
    uint64_t bytes;
    uint64_t day_id;
    Kind kind;
  };

  SpillDecision Drop(SpillDecision reason, uint64_t& count) noexcept {
    ++count;
    if (last_time_s_ >= next_drop_log_s_) {
      next_drop_log_s_ = last_time_s_ + 30.0;
      std::fprintf(stderr, "kv-pool: spill_drops thermal=%llu write_cap=%llu queue_full=%llu rate_limited=%llu\n",
                   static_cast<unsigned long long>(stats_.drop_thermal),
                   static_cast<unsigned long long>(stats_.drop_write_cap),
                   static_cast<unsigned long long>(stats_.drop_queue_full),
                   static_cast<unsigned long long>(stats_.drop_rate_limited));
    }
    return reason;
  }

  SpillDecision Reserve(Kind kind, uint64_t bytes, double now_s, uint64_t day_id, double nvme_temp_c,
                        SpillTicket& ticket_out) {
    ticket_out = {};
    AdvanceClock(now_s);
    RollDay(day_id);
    if (!bytes) return Drop(SpillDecision::DropWriteCap, stats_.drop_write_cap);
    if (config_.thermal_gate_enabled && (!std::isfinite(nvme_temp_c) || !(nvme_temp_c < config_.max_nvme_temp_c))) {
      return Drop(SpillDecision::DropThermal, stats_.drop_thermal);
    }
    if (WillExceedCap(day_written_bytes_, day_reserved_bytes_, bytes, config_.daily_write_cap_bytes)) {
      return Drop(SpillDecision::DropWriteCap, stats_.drop_write_cap);
    }
    const bool checkpoint = kind == Kind::Checkpoint;
    auto& pending = checkpoint ? pending_aux_bytes_ : pending_page_bytes_;
    const auto limit = checkpoint ? config_.max_pending_aux_bytes : config_.max_pending_bytes;
    if ((!checkpoint && queued_pages_ >= config_.max_pending_pages) || bytes > limit || pending > limit - bytes) {
      return Drop(SpillDecision::DropQueueFull, stats_.drop_queue_full);
    }
    const double need = static_cast<double>(bytes);
    if (!config_.max_rate_bytes_per_sec || tokens_ + 1e-9 < need) {
      return Drop(SpillDecision::DropRateLimited, stats_.drop_rate_limited);
    }
    const uint64_t id = next_ticket_id_++;
    active_tickets_.emplace(id, ActiveTicket{bytes, current_day_id_, kind});
    tokens_ = std::max(0.0, tokens_ - need);
    if (kind == Kind::Eviction) ++pending_pages_;
    if (!checkpoint) ++queued_pages_;
    pending += bytes;
    day_reserved_bytes_ += bytes;
    ++stats_.enqueued;
    ticket_out = {id, budget_id_, bytes, current_day_id_, true};
    return SpillDecision::Enqueue;
  }

  static uint64_t NextBudgetId() noexcept {
    static std::atomic<uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
  }

  static uint64_t EffectiveBurst(const SpillBudgetConfig& cfg) noexcept {
    if (cfg.max_rate_bytes_per_sec == 0) return 0;
    return cfg.burst_bytes > 0 ? cfg.burst_bytes : cfg.max_rate_bytes_per_sec;
  }

  static uint64_t SaturatingAdd(uint64_t a, uint64_t b) noexcept {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
  }

  static bool WillExceedCap(uint64_t written, uint64_t reserved, uint64_t add, uint64_t cap) noexcept {
    if (written > cap || reserved > cap - written) return true;
    return add > cap - written - reserved;
  }

  void AdvanceClock(double now_s) noexcept {
    if (!std::isfinite(now_s)) return;
    if (!has_time_) {
      has_time_ = true;
      last_time_s_ = now_s;
      return;
    }
    if (now_s <= last_time_s_) return;
    const double dt = now_s - last_time_s_;
    last_time_s_ = now_s;
    if (config_.max_rate_bytes_per_sec == 0) {
      tokens_ = 0.0;
      return;
    }
    const double refill = dt * static_cast<double>(config_.max_rate_bytes_per_sec);
    tokens_ = std::min(static_cast<double>(burst_cap_), tokens_ + refill);
  }

  // Only advance the calendar day monotonically forward so clock/DST step-backs cannot reset wear caps.
  void RollDay(uint64_t day_id) noexcept {
    if (!has_day_) {
      has_day_ = true;
      current_day_id_ = day_id;
      return;
    }
    if (day_id <= current_day_id_) return;
    current_day_id_ = day_id;
    day_written_bytes_ = 0;
    day_reserved_bytes_ = 0;
  }

  SpillBudgetConfig config_{};
  uint64_t budget_id_ = 0;
  uint64_t next_ticket_id_ = 1;
  uint64_t burst_cap_ = 0;
  double tokens_ = 0.0;
  double last_time_s_ = 0.0;
  bool has_time_ = false;
  uint64_t current_day_id_ = 0;
  bool has_day_ = false;
  uint64_t day_written_bytes_ = 0;
  uint64_t day_reserved_bytes_ = 0;
  uint32_t pending_pages_ = 0;
  uint32_t queued_pages_ = 0;
  uint64_t pending_page_bytes_ = 0;
  uint64_t pending_aux_bytes_ = 0;
  double next_drop_log_s_ = -std::numeric_limits<double>::infinity();
  std::unordered_map<uint64_t, ActiveTicket> active_tickets_;
  SpillBudgetStats stats_{};
};

}  // namespace crucible
