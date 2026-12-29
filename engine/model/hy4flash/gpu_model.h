// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <numeric>
#include <span>
#include <vector>

#include "gpu_state.h"
#include "engram_ssd.h"

// W2 also builds independently for the object-level spill gate. The full
// plugin includes the graph recorder from the target kernel component.
#if __has_include(<engine/model/hy4flash/decode_graph.h>)
#include <engine/model/hy4flash/decode_graph.h>
#endif

namespace crucible::hy4flash {

namespace {
// The server passes interleaved RGB bytes. Convert directly in the vision
// arena before the first layer reuses the staging range for hidden rows.
static __global__ void Hy4NormalizeRgbKernel(const uint8_t* rgb, int pixels, uint16_t* planar) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 3 * pixels) return;
  const float unit = float(rgb[i]) * (1.f / 255.f);
  planar[(i % 3) * pixels + i / 3] = __half_as_ushort(__float2half_rn((unit - 0.5f) * 2.f));
}
}  // namespace

struct Hy4Input {
  int physical;
  std::span<const int> tokens;
  std::span<const Hy4Axes> axes{};
  bool image = false;
};

// The session borrows immutable weight descriptors. The engine owns all
// checkpoint mappings and allocations, including optional sidecars.
struct Hy4ModelView {
  const Hy4DeviceWeights& target;
  const Hy4DeviceDflyWeights* draft;
  const Hy4DeviceVisionWeights* vision;
};

class Hy4GpuModel {
  Hy4ModelView weights_;
  const Hy4FlashKvPaging paging_;
  const Hy4Numerics mode_;
  Hy4GpuState state_;
  Hy4EngramPrefetch prefetch_;
  Hy4Pass pass_;
#if __has_include(<engine/model/hy4flash/decode_graph.h>)
  Hy4DecodeGraph graph_;
#endif

 public:
  using Input = Hy4Input;
  Hy4Wait& Wait() { return state_.wait; }
  Hy4GpuModel(Hy4ModelView weights, const Hy4EngramReader& reader, const Hy4ArenaPlan& plan,
              int slots, Hy4Numerics numerics)
      : weights_(weights), paging_(plan.geometry), mode_(numerics), state_(plan, slots, weights.target.lm_head),
        prefetch_(reader) {}
  Hy4GpuSlot& Slot(int physical) { return state_.Slot(physical); }
  hipStream_t Stream() const { return state_.stream; }

  // A verify pass retains normalized rows and per-source selections until
  // CommitVerify. No further target or draft work can reuse the arena first.
  std::vector<float> Forward(std::span<const Hy4Input> inputs, engram::PassKind kind, bool score, int top_blocks) {
    if (pass_.verify) throw std::logic_error("Hy4.1: pending verification");
    engram::PrefetchDrainGuard guard{&prefetch_, [&]() noexcept { HIP_OK_CLEANUP(hipStreamSynchronize(Stream())); }};
    Prepare(inputs, kind);
    const int count = !score ? 0 : pass_.verify ? pass_.batch.rows : pass_.batch.slots;
    const bool image = inputs.front().image;
    if (top_blocks && (pass_.verify || mode_.exact_mode || !state_.screen.saved || count > kHeadScreenMaxRows ||
                       (top_blocks != kHeadScreenTopBGreedy && top_blocks != kHeadScreenTopBSampled)))
      throw std::logic_error("Hy4.1: invalid screen policy");
    state_.wait.Begin(pass_.batch.rows >= runtime::kLongPassMinRows);
    guard.pending = true;
    Dispatch(kind, image);
    ProjectHead(count, top_blocks);
    state_.Finish();
    guard.pending = false;
    return ReadLogits(count, top_blocks);
  }

  void CommitVerify(std::span<const int> committed) {
    state_.wait.Begin(false);
    if (!pass_.verify || int(committed.size()) != pass_.batch.slots)
      throw std::logic_error("Hy4.1: invalid commit batch");
    for (int i = 0; i < pass_.batch.slots; ++i)
      if (committed[i] < 0 || committed[i] > pass_.batch.row_count[i])
        throw std::logic_error("Hy4.1: invalid committed prefix");
    state_.Upload(state_.committed, committed.data(), committed.size_bytes());
    RunHy4VerifyRollbackTu(pass_, state_.committed);
    state_.Finish();
    pass_.verify = false;
  }

  std::vector<int> Propose(int physical, int anchor, int limit) {
    state_.wait.Begin(false);
    if (pass_.verify || !weights_.draft || limit < 1 || limit > kDflyMaxDraft)
      throw std::logic_error("Hy4.1: invalid proposal");
    auto& slot = Slot(physical);
    slot.UploadPosition(Stream());
    state_.Upload(state_.tokens, &anchor, sizeof(anchor));
    const auto& d = slot.device;
    const auto& w = state_.workspace.layout;
    Hy4DflyPass draft{.seed_ids = state_.tokens, .history_indices = d.draft_indices, .accepted_hidden = d.accepted_hidden,
        .page_ids = d.page_ids, .pos_dev = d.pos_dev, .rotary = d.rotary, .tables = d.tables, .paging = paging_,
        .draft_kv = d.draft_kv, .proposals = state_.proposals, .confidence = state_.confidence,
        .logits = state_.Ptr(w.logits), .rows = mode_.exact_mode ? kDflyMaxDraft : limit,
        .exact_mode = mode_.exact_mode, .use_confidence = mode_.draft_confidence,
        .workspace = state_.workspace, .stream = Stream()};
    RunHy4DflyProposeTu(weights_.target, *weights_.draft, draft);
    state_.Finish();
    std::vector<int> ids(limit);
    HIP_OK(hipMemcpyWithStream(ids.data(), state_.proposals, limit * sizeof(int), hipMemcpyDeviceToHost, Stream()));
    if (draft.use_confidence && !draft.exact_mode && !NumericsExact()) {
      std::array<float, kDflyMaxDraft> confidence;
      HIP_OK(hipMemcpyWithStream(confidence.data(), state_.confidence, limit * sizeof(float), hipMemcpyDeviceToHost,
                                 Stream()));
      // Always verify one proposal. A low probability stops extension of the chain only.
      constexpr float kKeepProbability = 0.5f;
      for (int i = 0; i < limit; ++i) {
        if (confidence[i] >= kKeepProbability) continue;
        ids.resize(std::max(1, i));
        break;
      }
    }
    return ids;
  }

  std::vector<std::vector<int>> ProposeBatch(std::span<const Hy4DflyBatchSlotReq> reqs) {
    state_.wait.Begin(false);
    if (pass_.verify || !weights_.draft || reqs.empty() || reqs.size() > size_t(state_.Slots()))
      throw std::logic_error("Hy4.1: invalid batch proposal");
    const int limit = reqs.front().limit;
    if (limit < 1 || limit > kDflyMaxDraft) throw std::logic_error("Hy4.1: invalid batch proposal");
    const int count = int(reqs.size());
    const int stride = mode_.exact_mode ? kDflyMaxDraft : limit;
    const auto& w = state_.workspace.layout;
    Hy4DflyBatchPass draft{.slots = count, .rows = stride, .paging = paging_,
        .proposals = state_.proposals, .confidence = state_.confidence, .logits = state_.Ptr(w.logits),
        .exact_mode = mode_.exact_mode, .use_confidence = mode_.draft_confidence,
        .workspace = state_.workspace, .stream = Stream()};
    for (int s = 0; s < count; ++s) {
      const auto& req = reqs[s];
      if (req.limit != limit || req.anchor < 0 || req.anchor >= kVocab ||
          req.physical < 0 || req.physical >= state_.Slots())
        throw std::logic_error("Hy4.1: invalid batch proposal");
      for (int j = 0; j < s; ++j)
        if (reqs[j].physical == req.physical) throw std::logic_error("Hy4.1: duplicate physical slot in batch proposal");
    }
    for (int s = 0; s < count; ++s) {
      const auto& req = reqs[s];
      auto& slot = Slot(req.physical);
      slot.UploadPosition(Stream());
      const auto& d = slot.device;
      draft.slot[s] = {.physical = req.physical, .seed_id = req.anchor, .history_indices = d.draft_indices,
          .accepted_hidden = d.accepted_hidden, .page_ids = d.page_ids, .pos_dev = d.pos_dev,
          .rotary = d.rotary, .tables = d.tables, .draft_kv = d.draft_kv};
    }
    RunHy4DflyProposeBatchTu(weights_.target, *weights_.draft, draft);
    state_.Finish();
    const size_t total = size_t(count) * size_t(stride);
    const size_t cap = state_.DraftCapacity();
    const bool apply_conf = draft.use_confidence && !draft.exact_mode && !NumericsExact();
    // Proposals and confidence occupy adjacent ranges in metadata_, so one D2H read covers both.
    static_assert(sizeof(int32_t) == sizeof(uint32_t) && sizeof(float) == sizeof(uint32_t));
    const size_t words = apply_conf ? cap + total : total;
    std::vector<uint32_t> raw(words);
    HIP_OK(hipMemcpyWithStream(raw.data(), state_.proposals, words * sizeof(uint32_t), hipMemcpyDeviceToHost, Stream()));
    std::vector<std::vector<int>> out;
    out.reserve(size_t(count));
    constexpr float kKeepProbability = 0.5f;
    for (int s = 0; s < count; ++s) {
      const size_t base = size_t(s) * size_t(stride);
      int keep = limit;
      if (apply_conf) {
        for (int i = 0; i < limit; ++i) {
          float prob = 0.f;
          std::memcpy(&prob, &raw[cap + base + size_t(i)], sizeof(prob));
          if (prob >= kKeepProbability) continue;
          keep = std::max(1, i);
          break;
        }
      }
      std::vector<int> ids(static_cast<size_t>(keep));
      for (int i = 0; i < keep; ++i) {
        int32_t token = 0;
        std::memcpy(&token, &raw[base + size_t(i)], sizeof(token));
        ids[size_t(i)] = token;
      }
      out.push_back(std::move(ids));
    }
    return out;
  }

  // Keep the common single-pass image on the device. A split image may be
  // interrupted by another slot's encoder, so save its rows outside the arena.
  std::vector<float> Encode(std::span<const uint8_t> rgb, int height, int width, bool split) {
    if (pass_.verify || !weights_.vision || height <= 0 || width <= 0 || height % 32 || width % 32 ||
        int64_t(height) * width > 2048 * 2048 || rgb.size() != size_t(height) * width * 3)
      throw std::invalid_argument("Hy4.1: invalid RGB input");
    const auto& w = state_.workspace.layout;
    const auto& region = w.vision_embeddings;
    const int rows = (height / 32) * (width / 32 + 1);
    const size_t bytes = rows * region.stride_bytes;
    // A tall image may have more newline rows than a square image of equal area.
    Hy4Buffer overflow(bytes > region.bytes ? bytes : 0);
    float* output = bytes > region.bytes ? overflow.At<float>() : state_.Ptr(region);
    auto* pixels = state_.Ptr<uint16_t>(w.vision_pixels);
    auto* interleaved = state_.Ptr<uint8_t>(w.vision_hidden);
    state_.Upload(interleaved, rgb.data(), rgb.size());
    Hy4NormalizeRgbKernel<<<(rgb.size() + 255) / 256, 256, 0, Stream()>>>(interleaved, height * width, pixels);
    HIP_OK(hipGetLastError());
    state_.wait.Begin(height * width / (kVitPatch * kVitPatch) >= runtime::kLongPassMinRows);
    RunHy4VisionEncodeTu(*weights_.vision, {pixels, height / kVitPatch, width / kVitPatch, output,
                                           state_.workspace, mode_.exact_mode, Stream()});
    state_.Finish();
    if (!split && bytes <= region.bytes) return {};
    std::vector<float> saved(bytes / sizeof(float));
    HIP_OK(hipMemcpyWithStream(saved.data(), output, bytes, hipMemcpyDeviceToHost, Stream()));
    return saved;
  }

  void StageImage(std::span<const float> saved, int first_row, int count) {
    const auto& layout = state_.workspace.layout;
    const auto& region = layout.vision_embeddings;
    if (first_row < 0 || count < 1 || count > layout.rows || !weights_.vision || !region.stride_bytes ||
        (region.stride_bytes % sizeof(float)) != 0 || (saved.empty() && first_row != 0) ||
        size_t(count) > region.bytes / region.stride_bytes) {
      throw std::logic_error("Hy4.1: invalid image slice");
    }
    const size_t bytes = size_t(count) * region.stride_bytes;
    if (!saved.empty()) {
      if (size_t(first_row) > saved.size_bytes() / region.stride_bytes) {
        throw std::logic_error("Hy4.1: invalid image slice");
      }
      const size_t offset = size_t(first_row) * region.stride_bytes;
      if (bytes > saved.size_bytes() - offset) {
        throw std::logic_error("Hy4.1: invalid image slice");
      }
      state_.Upload(state_.Ptr(region), saved.data() + offset / sizeof(float), bytes);
    }
    std::vector<int> indices(static_cast<size_t>(count));
    std::iota(indices.begin(), indices.end(), 0);
    state_.Upload(state_.image_rows, indices.data(), indices.size() * sizeof(int));
  }

 private:
  void Prepare(std::span<const Hy4Input> inputs, engram::PassKind kind) {
    const bool prompt = kind == engram::PassKind::kPrefill;
    if (inputs.empty() || inputs.size() > kMaxBatchSlots || (prompt && inputs.size() != 1))
      throw std::logic_error("Hy4.1: invalid input batch");
    pass_ = {};
    pass_.paging = paging_;
    pass_.workspace = state_.workspace;
    pass_.exact_mode = mode_.exact_mode;
    pass_.verify = kind == engram::PassKind::kVerify;
    pass_.stream = Stream();
    pass_.tokens = state_.tokens;
    auto& b = pass_.batch;
    std::vector<TokenWindow> windows;
    std::vector<int> tokens, head_rows;
    std::vector<Hy4Axes> axes;
    const bool need_axes = std::ranges::any_of(inputs, [](auto in) { return !in.axes.empty(); });
    int context = 0;
    for (const auto& in : inputs) {
      auto& slot = Slot(in.physical);
      const int rows = int(in.tokens.size());
      if (rows < 1 || (!prompt && rows > (pass_.verify ? kVerifyRows : 1)) || slot.pos > kMaxContext - rows ||
          b.rows + rows > pass_.workspace.layout.rows || (pass_.verify && !slot.device.rollback) ||
          (!in.axes.empty() && int(in.axes.size()) != rows) || (in.image && !prompt))
        throw std::logic_error("Hy4.1: invalid input rows");
      const int packed = b.slots++;
      b.slot[packed] = slot.device;
      b.row_off[packed] = b.rows;
      b.row_count[packed] = rows;
      auto history = slot.history;
      for (int r = 0; r < rows; ++r, ++b.rows) {
        if (b.rows < kMaxBatchRows) b.row_slot[b.rows] = packed;
        if (pass_.verify || r == rows - 1) head_rows.push_back(b.rows);
        windows.push_back(Hy4EngramWindow(history, in.tokens[r]));
        tokens.push_back(in.tokens[r]);
        const int t = slot.rotary.next_time + r;
        if (need_axes) axes.push_back(in.axes.empty() ? Hy4Axes{t, t, t} : in.axes[r]);
      }
      context = std::max(context, slot.pos + rows);
    }
    prefetch_.EnqueuePass(windows, kind);
    for (const auto& in : inputs) Slot(in.physical).UploadPosition(Stream());
    state_.Upload(state_.tokens, tokens.data(), tokens.size() * sizeof(int));
    state_.Upload(state_.head_rows, head_rows.data(), head_rows.size() * sizeof(int));
    if (need_axes) {
      state_.Upload(state_.axes, axes.data(), axes.size() * sizeof(Hy4Axes));
      pass_.axes = state_.axes;
    }
    pass_.index_limit = int(std::bit_ceil(unsigned((context + kIdxGroup - 1) / kIdxGroup)));
  }

  void UploadEngram(int slot) {
    const auto* src = prefetch_.WaitSlot(slot);
    auto* dst = state_.Ptr(pass_.workspace.layout.branch);
    const size_t bytes = size_t(pass_.batch.rows) * kEngramDim * sizeof(float);
    if (prefetch_.Pinned(slot)) {
      HIP_OK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, Stream()));
    } else {
      state_.Upload(dst, src, bytes);
    }
  }

  template<class Boundary>
  void Layers(bool image, Boundary boundary) {
    const auto& w = weights_.target;
    const auto& l = pass_.workspace.layout;
    if (pass_.verify) RunHy4VerifySnapshotTu(pass_);
    RunHy4EmbedTu(w, pass_);
    if (image) RunHy4VisionScatterTu(state_.Ptr(l.vision_embeddings), state_.image_rows, pass_);
    for (int i = 0; i < kLayers; ++i) {
      const int e = kEngramSlot[i];
      if (e >= 0) {
        boundary(e);
        RunHy4EngramMixTu(w.engram[e], state_.Ptr(l.branch), pass_);
      }
      const auto policy = PlanPrefill(pass_.batch.rows, pass_.index_limit * kIdxGroup, Sparse(i), mode_.exact_mode);
      RunHy4LayerTu(w, i, policy, pass_);
    }
    RunHy4IhcPreTu(w.hc_head, w.norm_bf16, true, pass_);
  }

  void Dispatch(engram::PassKind kind, bool image) {
    auto upload = [this](int e) { UploadEngram(e); };
#if __has_include(<engine/model/hy4flash/decode_graph.h>)
    if (kind != engram::PassKind::kPrefill && Hy4CanCapture(pass_.batch)) {
      // The recorder lives inside this allocation's owner. Page IDs and the
      // segment table change in place and are read by the replayed kernels.
      const auto& d = pass_.batch.slot[0];
      const Hy4DecodeGraphKey key{.allocation_id = uintptr_t(d.swa), .workspace_id = uintptr_t(pass_.workspace.base),
          .rollback_id = uintptr_t(d.rollback), .weights_id = uintptr_t(weights_.target.embedding_bf16),
          .pos_dev = d.pos_dev, .rotary = d.rotary, .kv_tier = paging_.tier, .index_limit = pass_.index_limit,
          .rows = pass_.batch.rows, .exact_mode = pass_.exact_mode, .mrope = pass_.axes != nullptr,
          .compact_index = paging_.compact_index, .verify = pass_.verify};
      graph_.Run(key, pass_, [&] { Layers(false, [&](int e) { graph_.SplitBefore(e); }); }, upload);
      return;
    }
#endif
    Layers(image, upload);
  }

  void ProjectHead(int count, int top) {
    const auto& b = pass_.batch;
    const auto& w = pass_.workspace.layout;
    const auto& head = weights_.target.lm_head;
    if (!pass_.verify && weights_.draft) {
      for (int s = 0; s < b.slots; ++s) {
        const int last = b.CommittedRow(s, b.row_count[s]);
        const auto* src = pass_.workspace.base + w.normalized.offset + last * w.normalized.stride_bytes;
        HIP_OK(hipMemcpyAsync(b.slot[s].accepted_hidden, src, kHidden * sizeof(float), hipMemcpyDeviceToDevice, Stream()));
      }
    }
    if (!count) return;
    auto* packed = top ? state_.screen.saved : state_.Ptr(w.branch);
    RunHy4GatherHeadTu(state_.head_rows, count, packed, pass_);
    if (top) state_.screen.Score(head, state_.Scratch().xh, count, top, Stream());
    else RunHy4TargetLinear(head, packed, count, kHidden, state_.Ptr(w.logits), int(w.logits.stride_bytes / 4),
                            state_.Scratch(), pass_);
  }

  std::vector<float> ReadLogits(int count, int top) {
    if (!count) return {};
    std::vector<float> logits(size_t(count) * kVocab);
    if (top) state_.screen.Read(logits, count, top, Stream());
    else {
      const auto& l = pass_.workspace.layout.logits;
      const size_t width = kVocab * sizeof(float);
      HIP_OK(hipMemcpy2DAsync(logits.data(), width, state_.Ptr(l), l.stride_bytes, width, count,
                               hipMemcpyDeviceToHost, Stream()));
      HIP_OK(hipStreamSynchronize(Stream()));
    }
    return logits;
  }
};
}  // namespace crucible::hy4flash
