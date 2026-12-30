// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "head_screen_policy.h"
#include <optional>

namespace crucible::rabitq {
inline constexpr int kCap = 8192;
inline constexpr int kSeeds = 64;
inline constexpr int kMaxDim = 3072;
inline constexpr int kMaxRank = 128;
inline constexpr float kZ = 8.5f;

// The build tile and projection scratch share the 64 MiB allowance.
// Only EXL3 also allocates a workspace for delayed full projection.
constexpr bool IndexFitsMemory(int d, int n, int rank, bool exl3, size_t device_free,
                               std::optional<uint64_t> host_free) {
  const size_t codes = size_t(n) * d / 32;
  const size_t bytes = 8 * codes + size_t(n) * (rank + 64) + (64u << 20);
  const size_t scratch = exl3 ? HeadScreenScratchBytes(d, n) : 0;
  return HeadScreenFitsMemory(device_free, host_free.value_or(device_free), bytes + scratch);
}

struct Plan {
  bool enabled = false, mass = false;
  int k = 0;
  double margin = 0, temperature = 0;
  double repetition = 1, allowance = 0;

  // This allowance controls work only. The host certifies the final
  // effective scores with the actual history, including counts above two.
#if defined(__HIPCC__)
  __host__ __device__
#endif
  double Cutoff(double best, double kth = -INFINITY) const {
    const double adjusted = (best > 0 ? best / repetition : best * repetition) - allowance;
    if (k == 1) return adjusted + margin;
    const double floor = (kth > 0 ? kth / repetition : kth * repetition) - allowance;
    return margin < 0 && adjusted + margin > floor ? adjusted + margin : floor;
  }
};

// Eligibility is independent of the proposal distribution. All omitted
// bounds are for raw logits, so positive boosts would invalidate them.
template<class Options>
Plan MakePlan(const Options& o, bool need_full = false) {
  if (need_full || !std::isfinite(o.temperature) || o.temperature < 0 ||
      !(o.presence_penalty >= 0 && o.presence_penalty <= 2 && o.frequency_penalty >= 0 &&
        o.frequency_penalty <= 2 && o.repetition_penalty >= 1 && o.repetition_penalty <= 2) ||
      o.DryActive() || o.top_k < 0 || o.top_k > kSeeds || !(o.top_p >= 0 && o.top_p <= 1) ||
      !(o.min_p >= 0 && o.min_p <= 1)) return {};
  if (!o.temperature) return {!o.BasePenalized(), false, 1};
  const double allowance = o.presence_penalty + 2 * o.frequency_penalty;
  if (o.top_k) {
    // At most k omitted weights can enter the normalization. Limit their
    // combined mass to a fraction of the discarded tail, then certify the
    // actual crossing on the host. This cutoff alone is not a proof.
    if (o.top_p < 1 && o.top_k > 1) {
      constexpr double reserve = 64;
      const double margin = o.temperature * std::log((1 - o.top_p) / (reserve * o.top_k));
      if (!std::isfinite(margin)) return {};
      return {true, false, o.top_k, margin, o.temperature, o.repetition_penalty, allowance};
    }
    return {true, false, o.top_k, 0, o.temperature, o.repetition_penalty, allowance};
  }
  // Top-p precedes min-p. A min-p floor alone cannot certify the
  // normalization mass if the request also applies a nucleus filter.
  const bool mass = o.top_p < 1;
  if (!mass && o.min_p == 0) return {};
  const double margin = o.temperature * (mass ? -12.0 : std::log(o.min_p) - 1e-7);
  if (!std::isfinite(margin)) return {};
  return {true, mass, 1, margin, o.temperature, o.repetition_penalty, allowance};
}

struct Item { int id; float score; };
struct Packet {
  int count, stage0, stage2, bad;
  float peak, omitted;
  double mass;  // Sum of exp((upper - peak)/T), excluding the retained IDs.
  Item items[kCap];
};

struct Request {
  Plan plan;
  const Packet* packet = nullptr;
};

// Only a live single-row decode can consume sparse logits. Never carry
// the request into a different slot, prefill, replay or speculative pass.
class Scope {
 public:
  template<class Engine>
  Scope(Engine& e, Plan plan) : request{plan} {
    if constexpr (requires { e.rabitq_request; }) {
      slot = &e.rabitq_request;
      previous = *slot;
      *slot = &request;
    }
  }
  ~Scope() { if (slot) *slot = previous; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  Request request;
 private:
  Request** slot = nullptr;
  Request* previous = nullptr;
};

struct AuditRow {
  float estimate[2], sigma[2], upper[2], cs_lo[2], cs_hi[2], exact;
};

#ifdef RABITQ_BENCH
// Only the standalone driver links these callbacks. A production build
// has no activation export or measurement switch.
namespace bench {
enum class Mode { Idle, Calibrate, Audit, Baseline, Screen, Full };
extern Mode mode;
extern int baseline_calls;
void Capture(const uint8_t* digest, int width, const float* input);
void Observe(const Packet& pkt);
void Inspect(int n, const AuditRow* rows, const float* full);
}
#endif
inline bool UseBaseline() {
#ifdef RABITQ_BENCH
  return bench::mode == bench::Mode::Baseline;
#else
  return false;
#endif
}
inline bool UseIndex() {
#ifdef RABITQ_BENCH
  return bench::mode == bench::Mode::Audit || bench::mode == bench::Mode::Screen;
#else
  return true;
#endif
}
inline bool Auditing() {
#ifdef RABITQ_BENCH
  return bench::mode == bench::Mode::Audit;
#else
  return false;
#endif
}
}  // namespace crucible::rabitq
