// Cached executable graphs own device addresses. Replacing an arena must
// invalidate the entry even if HIP reuses the allocation at the same address.
#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../gfx1151/common.h"
#include "../../gfx1151/graph.h"

namespace crucible::deepseekv41::gpu_detail {

struct Dsv41GraphKey {
  uint64_t state, workspace, rollback;
  int index_limit, screen_blocks, rows, parity, moe_top_k;
  bool exact, full_logits, taps, moe_alpha_norm;
  bool markov_prefix = false;
  bool operator==(const Dsv41GraphKey&) const = default;
};

// A segment never captures a host address. The producer can finish an NVMe
// read while the preceding segment runs, even when the staging buffer grows.
class Dsv41Graph {
 public:
  Dsv41Graph() = default;
  Dsv41Graph(const Dsv41Graph&) = delete;
  Dsv41Graph& operator=(const Dsv41Graph&) = delete;

  bool Matches(const Dsv41GraphKey& key) const noexcept { return !segments_.empty() && key_ == key; }

  template <class Record, class Upload>
  void Run(const Dsv41GraphKey& key, hipStream_t stream, Record record, Upload upload) {
    if (!Matches(key)) {
      segments_.clear();
      try {
        Begin(stream);
        record();
        Finish(-1);
        key_ = key;
      } catch (...) {
        if (capturing_) {
          OwnedGraph graph;
          HIP_OK_CLEANUP(hipStreamEndCapture(capturing_, &graph.handle));
          capturing_ = nullptr;
        }
        segments_.clear();
        throw;
      }
    }
    for (const auto& segment : segments_) {
      HIP_OK(hipGraphLaunch(segment.exec, stream));
      if (segment.next_slot >= 0) upload(segment.next_slot);
    }
  }

  void SplitBefore(int slot) {
    hipStream_t stream = capturing_;
    Finish(slot);
    Begin(stream);
  }

 private:
  struct OwnedGraph {
    hipGraph_t handle = nullptr;
    ~OwnedGraph() {
      if (handle) HIP_OK_CLEANUP(hipGraphDestroy(handle));
    }
  };

  struct Segment {
    hipGraphExec_t exec = nullptr;
    int next_slot = -1;
    Segment() = default;
    Segment(const Segment&) = delete;
    Segment& operator=(const Segment&) = delete;
    Segment(Segment&& s) noexcept : exec(std::exchange(s.exec, nullptr)), next_slot(s.next_slot) {}
    ~Segment() {
      if (exec) HIP_OK_CLEANUP(hipGraphExecDestroy(exec));
    }
  };

  void Begin(hipStream_t stream) {
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    capturing_ = stream;
  }
  void Finish(int next_slot) {
    OwnedGraph graph;
    HIP_OK(hipStreamEndCapture(std::exchange(capturing_, nullptr), &graph.handle));
    Segment s;
    HIP_OK(crucible::InstantiateGraph(&s.exec, graph.handle));
    s.next_slot = next_slot;
    segments_.push_back(std::move(s));
  }

  hipStream_t capturing_ = nullptr;
  Dsv41GraphKey key_{};
  std::vector<Segment> segments_;
};

// The only host-side branch that depends on the position is the two-row
// compressor. Keep even and odd starts separately, not a graph per token.
struct Dsv41GraphCache {
  static constexpr int kRows = 6;
  static constexpr int kIndexBucket = 512;
  bool enabled = true;
  bool target_safe = false;
  bool draft_safe = false;

  Dsv41Graph& Target(const Dsv41GraphKey& key) { return Select(target_, key, hits_.at(key.rows - 1)); }
  Dsv41Graph& Draft(const Dsv41GraphKey& key) { return Select(draft_, key, draft_hits_); }
  size_t TargetHits(int rows) const { return hits_.at(rows - 1); }
  size_t DraftHits() const noexcept { return draft_hits_; }

 private:
  struct Entry {
    uint64_t used = 0;
    Dsv41Graph graph;
  };

  template <size_t N>
  Dsv41Graph& Select(std::array<Entry, N>& entries, const Dsv41GraphKey& key, size_t& hits) {
    Entry* oldest = &entries.front();
    for (auto& e : entries) {
      if (e.graph.Matches(key)) {
        ++hits;
        e.used = ++clock_;
        return e.graph;
      }
      if (e.used < oldest->used) oldest = &e;
    }
    oldest->used = ++clock_;
    return oldest->graph;
  }

  // A slot needs one target graph for each pair of row count and parity in use, and one draft graph.
  // Variable draft lengths can give one slot up to 12 target graphs; the oldest entry is replaced.
  // Bound live executables independently of session count and context length.
  std::array<Entry, 16> target_;
  std::array<Entry, 8> draft_;
  uint64_t clock_ = 0;
  std::array<size_t, kRows> hits_{};
  size_t draft_hits_ = 0;
};

}  // namespace crucible::deepseekv41::gpu_detail
