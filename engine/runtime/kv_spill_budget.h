// Rate-limited, wear-capped, and thermally gated async SSD spill budget for paged KV eviction.
// Every decision runs in O(1) and never blocks active requests when the spill tier saturates.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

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
  // Optional NVMe temperature gate: spill proceeds only while temp_c < max_nvme_temp_c.
  bool thermal_gate_enabled = true;
  double max_nvme_temp_c = 73.0;
};

struct SpillTicket {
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
  explicit SpillBudget(SpillBudgetConfig config = {}) : config_(config) {
    burst_cap_ = EffectiveBurst(config_);
    tokens_ = static_cast<double>(burst_cap_);
  }

  // Decides in O(1) whether an evicted cold page of `bytes` may enter the async SSD spill queue.
  // Saturated or over-budget pages return a Drop* decision immediately without blocking.
  SpillDecision TryEnqueue(uint64_t bytes, double now_s, uint64_t day_id, double nvme_temp_c,
                           SpillTicket* ticket_out = nullptr) noexcept {
    if (ticket_out) *ticket_out = {};
    AdvanceClock(now_s);
    RollDay(day_id);

    if (bytes == 0) {
      ++stats_.drop_write_cap;
      return SpillDecision::DropWriteCap;
    }

    // 1. Optional NVMe thermal gate: require a finite temperature strictly below the ceiling.
    if (config_.thermal_gate_enabled && (!std::isfinite(nvme_temp_c) || !(nvme_temp_c < config_.max_nvme_temp_c))) {
      ++stats_.drop_thermal;
      return SpillDecision::DropThermal;
    }

    // 2. Daily wear cap across completed and reserved in-flight writes for this calendar day.
    if (config_.daily_write_cap_bytes == 0 ||
        WillExceedCap(day_written_bytes_, day_reserved_bytes_, bytes, config_.daily_write_cap_bytes)) {
      ++stats_.drop_write_cap;
      return SpillDecision::DropWriteCap;
    }

    // 3. Bounded async spill queue depth (both page count and pinned RAM byte cap).
    if (config_.max_pending_pages == 0 || pending_pages_ >= config_.max_pending_pages ||
        config_.max_pending_bytes == 0 || bytes > config_.max_pending_bytes ||
        pending_bytes_ > config_.max_pending_bytes - bytes) {
      ++stats_.drop_queue_full;
      return SpillDecision::DropQueueFull;
    }

    // 4. Instantaneous MB/s token bucket.
    const double need = static_cast<double>(bytes);
    if (config_.max_rate_bytes_per_sec == 0 || tokens_ + 1e-9 < need) {
      ++stats_.drop_rate_limited;
      return SpillDecision::DropRateLimited;
    }

    tokens_ = std::max(0.0, tokens_ - need);
    ++pending_pages_;
    pending_bytes_ += bytes;
    day_reserved_bytes_ += bytes;
    ++stats_.enqueued;

    if (ticket_out) {
      ticket_out->bytes = bytes;
      ticket_out->day_id = day_id;
      ticket_out->active = true;
    }
    return SpillDecision::Enqueue;
  }

  // Finalizes an in-flight async spill ticket in O(1). Safe against duplicate calls.
  void Complete(SpillTicket& ticket, bool succeeded) noexcept {
    if (!ticket.active) return;
    ticket.active = false;
    if (pending_pages_ > 0) --pending_pages_;
    pending_bytes_ = pending_bytes_ >= ticket.bytes ? pending_bytes_ - ticket.bytes : 0;
    if (has_day_ && ticket.day_id == current_day_id_) {
      day_reserved_bytes_ = day_reserved_bytes_ >= ticket.bytes ? day_reserved_bytes_ - ticket.bytes : 0;
      if (succeeded) {
        day_written_bytes_ = SaturatingAdd(day_written_bytes_, ticket.bytes);
      }
    }
    if (succeeded) {
      ++stats_.completed;
      stats_.total_bytes_written = SaturatingAdd(stats_.total_bytes_written, ticket.bytes);
    } else {
      ++stats_.failed;
    }
  }

  uint32_t PendingPages() const noexcept { return pending_pages_; }
  uint64_t PendingBytes() const noexcept { return pending_bytes_; }
  uint64_t DayWrittenBytes() const noexcept { return day_written_bytes_; }
  uint64_t DayReservedBytes() const noexcept { return day_reserved_bytes_; }
  double AvailableTokens() const noexcept { return tokens_; }
  const SpillBudgetConfig& Config() const noexcept { return config_; }
  const SpillBudgetStats& Stats() const noexcept { return stats_; }

 private:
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

  void RollDay(uint64_t day_id) noexcept {
    if (!has_day_) {
      has_day_ = true;
      current_day_id_ = day_id;
      return;
    }
    if (day_id != current_day_id_) {
      current_day_id_ = day_id;
      day_written_bytes_ = 0;
      day_reserved_bytes_ = 0;
    }
  }

  SpillBudgetConfig config_{};
  uint64_t burst_cap_ = 0;
  double tokens_ = 0.0;
  double last_time_s_ = 0.0;
  bool has_time_ = false;
  uint64_t current_day_id_ = 0;
  bool has_day_ = false;
  uint64_t day_written_bytes_ = 0;
  uint64_t day_reserved_bytes_ = 0;
  uint32_t pending_pages_ = 0;
  uint64_t pending_bytes_ = 0;
  SpillBudgetStats stats_{};
};

}  // namespace crucible
