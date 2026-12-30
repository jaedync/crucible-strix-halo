// A graph captures a single physical slot. The key includes allocation
// generations because the allocator can reuse a freed device address.
#pragma once

#include <array>
#include <utility>
#include <vector>

#include "../../gfx1151/common.h"
#include "../../gfx1151/graph.h"
#include "hy4flash_tu_api.h"

namespace crucible::hy4flash {

class Hy4DecodeGraph {
  // Generations catch reused addresses. The address list also catches a
  // moved row slice or page table within a still-live arena.
  using Bindings = std::array<const void*, 11>;
  static Bindings Bound(const Hy4Pass& p) {
    const auto& s = p.batch.slot[0];
    return {p.workspace.base, p.tokens, p.axes, s.tables, s.page_ids, s.swa, s.tails, s.draft_kv,
            s.draft_indices, s.rollback, s.accepted_hidden};
  }
  struct Graph {
    hipGraph_t handle = nullptr;
    ~Graph() { if (handle) HIP_OK_CLEANUP(hipGraphDestroy(handle)); }
  };
  struct Segment {
    hipGraphExec_t exec = nullptr;
    int upload;
    explicit Segment(int slot) : upload(slot) {}
    Segment(Segment&& src) noexcept : exec(std::exchange(src.exec, nullptr)), upload(src.upload) {}
    ~Segment() { if (exec) HIP_OK_CLEANUP(hipGraphExecDestroy(exec)); }
  };

 public:
  Hy4DecodeGraph() = default;
  Hy4DecodeGraph(const Hy4DecodeGraph&) = delete;
  Hy4DecodeGraph& operator=(const Hy4DecodeGraph&) = delete;

  bool Matches(const Hy4DecodeGraphKey& key) const noexcept {
    return !capturing_ && !segments_.empty() && key == key_;
  }
  void Reset() {
    if (capturing_) throw std::logic_error("Hy4.1: reset during capture");
    segments_.clear();
    key_ = {};
  }

  // Keep host staging addresses out of graphs. Record a boundary instead of
  // the upload and issue the transfer on this stream on every replay.
  void SplitBefore(int slot) {
    if (!capturing_ || slot < 0 || slot >= kEngramLayerCount)
      throw std::logic_error("Hy4.1: invalid Engram graph boundary");
    const auto stream = capturing_;
    Finish(slot);
    Begin(stream);
  }

  template <class Record>
  void Run(const Hy4DecodeGraphKey& key, const Hy4Pass& p, Record&& record) {
    Run(key, p, std::forward<Record>(record), nullptr);
  }

  template <class Record, class Upload>
  void Run(const Hy4DecodeGraphKey& key, const Hy4Pass& p, Record&& record, Upload&& upload) {
    const auto stream = p.stream;
    if (capturing_ || !stream || !Hy4CanCapture(p.batch) || !key.pos_dev || key.rows != p.batch.rows ||
        key.pos_dev != p.batch.slot[0].pos_dev || key.rotary != p.batch.slot[0].rotary ||
        key.mrope != bool(p.axes) || key.verify != p.verify || key.index_limit != p.index_limit ||
        key.exact_mode != p.exact_mode || key.kv_tier != p.paging.tier || key.compact_index != p.paging.compact_index ||
        !Hy4ValidTier(key.kv_tier) || (key.exact_mode && (key.kv_tier != Hy4KvTier::kBf16 || key.compact_index)))
      throw std::invalid_argument("Hy4.1: invalid graph capture or replay");
    const Bindings current = Bound(p);
    if (!Matches(key) || bindings_ != current) {
      Reset();
      try {
        Begin(stream);
        record();
        Finish(-1);
        bindings_ = current;
        key_ = key;
      } catch (...) {
        if (capturing_) {
          Graph discarded;
          HIP_OK_CLEANUP(hipStreamEndCapture(std::exchange(capturing_, nullptr), &discarded.handle));
        }
        Reset();
        throw;
      }
    }
    constexpr bool has_upload = !std::is_same_v<std::remove_cvref_t<Upload>, std::nullptr_t>;
    if (!has_upload && segments_.size() > 1) throw std::logic_error("Hy4.1: missing graph upload callback");
    for (const auto& segment : segments_) {
      HIP_OK(hipGraphLaunch(segment.exec, stream));
      if constexpr (has_upload) {
        if (segment.upload >= 0) upload(segment.upload);
      }
    }
  }

 private:
  static void RequireDeviceGraph(hipGraph_t graph) {
    size_t count = 0;
    HIP_OK(hipGraphGetNodes(graph, nullptr, &count));
    std::vector<hipGraphNode_t> nodes(count);
    HIP_OK(hipGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
      hipGraphNodeType type;
      HIP_OK(hipGraphNodeGetType(node, &type));
      if (type == hipGraphNodeTypeKernel || type == hipGraphNodeTypeMemset || type == hipGraphNodeTypeEmpty) continue;
      if (type == hipGraphNodeTypeMemcpy) {
        hipMemcpy3DParms copy{};
        HIP_OK(hipGraphMemcpyNodeGetParams(node, &copy));
        if (copy.kind == hipMemcpyDeviceToDevice) continue;
      }
      throw std::invalid_argument("Hy4.1: capture device work only");
    }
  }
  void Begin(hipStream_t stream) {
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    capturing_ = stream;
  }
  void Finish(int slot) {
    Graph graph;
    HIP_OK(hipStreamEndCapture(std::exchange(capturing_, nullptr), &graph.handle));
    RequireDeviceGraph(graph.handle);
    auto& segment = segments_.emplace_back(slot);
    HIP_OK(crucible::InstantiateGraph(&segment.exec, graph.handle));
  }

  hipStream_t capturing_ = nullptr;
  Hy4DecodeGraphKey key_{};
  Bindings bindings_{};
  std::vector<Segment> segments_;
};

}  // namespace crucible::hy4flash
