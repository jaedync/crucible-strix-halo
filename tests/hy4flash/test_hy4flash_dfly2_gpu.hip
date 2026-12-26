// The W2 executable links a test linear TU. The production kernels never see host weights.
#include <hip/hip_runtime.h>

#include <cstring>
#include <iostream>

#include "../../engine/model/hy4flash/arena_plan.h"
#include "../../engine/model/hy4flash/hy4flash_tu_api.h"
#include "tiny.h"

namespace {
using namespace crucible::hy4flash;
namespace ex = crucible::exl3_host;

void Check(hipError_t rc) {
  if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

struct Device {
  std::vector<void*> allocations;
  ~Device() {
    for (auto* p : allocations) if (hipFree(p) != hipSuccess) std::abort();
  }
  template<class T> T* Alloc(size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)));
    allocations.push_back(p);
    return static_cast<T*>(p);
  }
  template<class T> T* Put(const std::vector<T>& v) {
    auto* p = Alloc<T>(v.size());
    Check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
  }
  template<class T> T* One(const T& t) {
    auto* p = Alloc<T>(1);
    Check(hipMemcpy(p, &t, sizeof(T), hipMemcpyHostToDevice));
    return p;
  }
  Hy4Workspace Workspace(int slots) {
    Hy4ArenaRequest r;
    r.prefill_rows = 1;
    r.slots = slots;
    r.pooled_tokens = kMaxContext;
    r.vision_bytes = 0;
    const auto plan = PlanArena(r);
    Require(plan.fits(), "test arena");
    return {Alloc<uint8_t>(plan.workspace.total_bytes), plan.workspace};
  }
};

template<class T> std::vector<T> Get(const T* p, size_t n) {
  Check(hipGetLastError());
  std::vector<T> v(n);
  Check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

float* Row(Hy4Workspace w, Hy4Region region, int row = 0) {
  return reinterpret_cast<float*>(w.base + region.offset + row * region.stride_bytes);
}

void Near(const std::string& name, View actual, View expected, float tolerance) {
  Require(actual.size() == expected.size(), name + " length");
  for (size_t i = 0; i < actual.size(); ++i) {
    const float error = std::abs(actual[i] - expected[i]);
    if (!(error <= tolerance * (1.f + std::abs(expected[i]))))
      throw std::runtime_error(name + "[" + std::to_string(i) + "] got " + std::to_string(actual[i]) +
                               " expected " + std::to_string(expected[i]));
  }
}

std::vector<uint16_t> Bits(View v, bool bf16) {
  std::vector<uint16_t> b(v.size());
  std::transform(v.begin(), v.end(), b.begin(), bf16 ? ex::F32ToBf16Bits : ex::F32ToHalfBits);
  return b;
}

// Keep the host oracle at exactly the precision of the source tensors.
void Round(Vec& v, bool bf16) {
  for (auto& x : v) x = bf16 ? ex::Bf16BitsToF32(ex::F32ToBf16Bits(x)) : ex::RoundF32ToHalf(x);
}

struct Fixture {
  Device dev;
  test::Tiny gen{917};
  bool packed;
  static constexpr int heads = 2, mid = 128, head_input = 8;
  static constexpr int seed = 3, winner = 5, prefix = 67, next_time = 40;
  Hy4DeviceWeights target;
  Hy4DeviceDflyWeights weights;
  Hy4DflyPass pass;
  Fusion fusion;
  DraftLayer block;
  LogitCorrection lc;
  Matrix head;
  Vec seed_row, mask_row, previous, hidden, norm;
  std::array<LayerCache, kDflyLayers> history;
  std::vector<int> selection;
  std::vector<uint16_t> pages;
  uint16_t* device_pages = nullptr;

  Vec Values(int n, float amplitude = 1.f) {
    auto v = gen.Random(n, amplitude);
    Round(v, true);
    return v;
  }
  Matrix Dense(int in, int out, bool bf16) {
    auto m = gen.Mat(in, out);
    Round(m.data, bf16);
    return m;
  }
  Matrix Linear(int in, int out, int k) {
    if (!packed) return Dense(in, out, true);
    const auto shape = Hy4Exl3Shape(in, out, k);
    PackedMatrix w{k, std::vector<uint16_t>(in, ex::F32ToHalfBits(1.f)),
                   std::vector<uint16_t>(shape.out_dim, ex::F32ToHalfBits(0.5f / std::sqrt(float(in)))), {}};
    w.tiles.resize(size_t(in / 16) * (shape.out_dim / 16) * crucible::TileDwords(k));
    for (auto& word : w.tiles) word = gen.rng();
    return {in, out, {}, std::move(w)};
  }
  Hy4DeviceLinear Upload(const Matrix& m, bool bf16 = true) {
    if (m.packed) {
      const auto& w = *m.packed;
      auto l = Hy4Exl3Shape(m.in, m.out, w.width);
      l.tiles = dev.Put(w.tiles);
      l.in_scale = dev.Put(w.suh);
      l.out_scale = dev.Put(w.svh);
      return l;
    }
    Hy4DeviceLinear l{m.in, m.out, m.out};
    (bf16 ? l.weight_bf16 : l.weight_f16) = dev.Put(Bits(m.data, bf16));
    return l;
  }
  Hy4DeviceMlp Upload(const Mlp& m) { return {Upload(m.gate), Upload(m.up), Upload(m.down)}; }
  Hy4DeviceVector Vector(View v) {
    Hy4DeviceVector w;
    if (packed) w.f32 = dev.Put(Vec(v.begin(), v.end()));
    else w.bf16 = dev.Put(Bits(v, true));
    return w;
  }
  const uint16_t* Gain(const Vec& v) { return dev.Put(Bits(v, true)); }

  void MakeFusion() {
    hidden = Values(kHidden);
    seed_row = Values(kHidden);
    mask_row = Values(kHidden);
    previous = Values(kHidden);
    seed_row[0] = mask_row[0] = 16.f;
    auto* embed = dev.Alloc<uint16_t>(size_t(kVocab) * kHidden);
    const auto put = [&](int id, const Vec& row) {
      Check(hipMemcpy(embed + id * kHidden, Bits(row, true).data(), kHidden * sizeof(uint16_t), hipMemcpyHostToDevice));
    };
    put(seed, seed_row);
    put(kMask, mask_row);
    put(winner, previous);
    target.embedding_bf16 = embed;
    fusion = {Values(kHidden), Values(kHidden), Linear(2 * kHidden, kHidden, 6),
              {Values(kHidden), Values(kHidden), Values(kHidden)}};
    weights.enorm_bf16 = Gain(fusion.embed_norm);
    weights.hnorm_bf16 = Gain(fusion.hidden_norm);
    weights.eh_proj = Upload(fusion.eh);
    for (int i = 0; i < 3; ++i) weights.fusion_gate[i] = Vector(fusion.gates[i]);
    pass.seed_ids = dev.One(seed);
    pass.accepted_hidden = dev.Put(hidden);
  }

  void MakeBlock() {
    // Exercise all six EXL3 widths. Shrink the head count and MLP width, not the KV, hidden or rotary widths.
    block = {Values(kHidden), Values(kHidden, 0.125f), Values(kHidden),
             {heads, kNope, kRope, kVHead, Linear(kHidden, kQLora, 3), Linear(kQLora, heads * kQkHead, 4),
              Linear(kHidden, kKvLora + kRope, 8), Dense(kKvLora, heads * (kNope + kVHead), !packed),
              Linear(kHidden, heads * kVHead, 3), Linear(heads * kVHead, kHidden, 7),
              Values(kQLora), Values(kKvLora), Values(heads)},
             {Linear(kHidden, mid, 3), Linear(kHidden, mid, 7), Linear(mid, kHidden, 5)}};
    const auto& a = block.attention;
    Hy4DeviceDflyLayer l;
    l.attention = {Upload(a.qa), Upload(a.qb), Upload(a.kva), Upload(a.kvb, !packed), Upload(a.gate),
                   Upload(a.output), Gain(a.q_norm), Gain(a.kv_norm), Gain(block.before), Gain(block.after),
                   Vector(a.sinks)};
    l.mlp_norm_bf16 = Gain(block.mlp_norm);
    l.mlp = Upload(block.mlp);
    std::fill_n(weights.layers, kDflyLayers, l);
  }

  void MakeHistory() {
    std::vector<double> inv(kRope / 2);
    for (int i = 0; i < kRope / 2; ++i) inv[i] = std::pow(1e7, -double(2 * i) / kRope);
    target.inv_freq_sparse = dev.Put(inv);
    pass.pos_dev = dev.One(prefix);
    pass.rotary = dev.One(Hy4RotaryState{{21, 4, 5}, next_time});
    pass.page_ids = dev.Put(std::vector<int>{EncodeHy4FlashGpuPageId(3, 2), 0});
    selection.assign(kDflyLayers * kIdxTokens, -1);
    constexpr int width = kKvLora + kRope, plane = 3 * 64 * width;
    pages.assign(kDflyLayers * plane, 0x7fc0);
    device_pages = dev.Alloc<uint16_t>(pages.size());
    Hy4FlashKvSegTables tables{};
    for (int l = 0; l < kDflyLayers; ++l) {
      const int src = kSparseSource[kDraftSources[l]];
      tables.kv[src][0] = reinterpret_cast<uint8_t*>(device_pages + l * plane);
      tables.kv[src][1] = reinterpret_cast<uint8_t*>(device_pages + l * plane + 64 * width);
      auto& h = history[l];
      h.kv.resize(next_time);
      for (int i = 0; i < 3; ++i) {
        const int token = i == 0 ? 3 + l : 63 + i;
        const int physical = token < 64 ? 128 + token : token - 64;
        auto flat = Values(width, 2.f);
        const auto bits = Bits(flat, true);
        std::copy(bits.begin(), bits.end(), pages.begin() + l * plane + physical * width);
        h.kv[i] = {Vec(flat.begin(), flat.begin() + kKvLora), Vec(flat.end() - kRope, flat.end())};
        h.selected.push_back(i);
        selection[l * kIdxTokens + i] = token;
      }
    }
    Check(hipMemcpy(device_pages, pages.data(), pages.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    pass.tables = dev.One(tables);
    pass.history_indices = dev.Put(selection);
    pass.draft_kv = dev.Alloc<Hy4KvRow>(kDflyLayers * kDflyMaxDraft);
    Check(hipMemset(pass.draft_kv, 0xff, kDraftKvBytes));
  }

  void MakeHead() {
    norm = gen.Gain(kHidden);
    weights.final_norm_bf16 = Gain(norm);
    head = {head_input, kVocab, Vec(head_input * kVocab), {}};
    head.data[head_input * winner] = 1;
    target.lm_head = Upload(head);
    lc = {Values(kHidden), Values(kHidden),
          {Linear(2 * kHidden, mid, 3), Linear(2 * kHidden, mid, 3), Linear(mid, kRank, 8)},
          Dense(kRank, kVocab, !packed), {1.f, -2.f, 0.f, 0.25f, 0.75f, 1.5f, -1.f},
          Values(kHidden + kRank, 0.015625f), -0.25f};
    weights.hidden_norm_bf16 = Gain(lc.hidden_norm);
    weights.embed_norm_bf16 = Gain(lc.embed_norm);
    weights.correction = Upload(lc.swiglu);
    weights.out_proj = Upload(lc.output, !packed);
    weights.slot_scale = Vector(lc.scale);
    weights.confidence = Upload(Matrix{kHidden + kRank, 1, lc.confidence, {}}, !packed);
    (packed ? weights.confidence_bias.f16 : weights.confidence_bias.bf16) = dev.Put(Bits(Vec{lc.bias}, !packed));
    pass.proposals = dev.Alloc<int>(kSlots);
    pass.confidence = dev.Put(Vec(kSlots, -100.f));
    pass.use_confidence = true;  // Exact mode must suppress even this explicit request.
    pass.logits = Row(pass.workspace, pass.workspace.layout.logits);
    Check(hipMemset(pass.logits, 0xff, pass.workspace.layout.logits.bytes));
  }

  explicit Fixture(bool exl3) : packed(exl3) {
    pass.workspace = dev.Workspace(1);
    pass.exact_mode = crucible::NumericsExact();
    MakeFusion();
    MakeBlock();
    MakeHistory();
    MakeHead();
  }

  Rows Compare(const char* name, const Rows& expected, float tolerance) const {
    Rows got;
    for (int r = 0; r < kSlots; ++r) {
      got.push_back(Get(Row(pass.workspace, pass.workspace.layout.draft_hidden, r), kHidden));
      Near(std::string(name) + " row " + std::to_string(r), got.back(), expected[r], tolerance);
    }
    return got;
  }

  void CheckHead(const Rows& slots) {
    auto normalized = slots;
    for (auto& row : normalized) row = Norm(row, norm);
    const auto actual = Compare("final norm", normalized, 3e-5f);
    const auto ids = Get(pass.proposals, kSlots);
    const auto confidence = Get(pass.confidence, kSlots);
    const auto& w = pass.workspace.layout;
    for (int i = 0; i < kSlots; ++i) {
      const auto& h = actual[i];
      auto proposal = lc.Apply(head(View(h).first(head_input)), h, i ? previous : seed_row, i);
      Require(proposal.token == winner && ids[i] == proposal.token, "draft token at slot " + std::to_string(i));
      Near("scaled rank", Get(Row(pass.workspace, w.draft_low, i), kRank), proposal.low, 0.0005f);
      const auto row = Get(pass.logits + i * (w.logits.stride_bytes / 4), kVocab + 1);
      Near("corrected logits", View(row).first(kVocab), proposal.logits, 0.0005f);
      Require(std::isnan(row.back()), "padded logits guard");
      const float expected = pass.exact_mode ? -100.f : Sigmoid(proposal.confidence);
      Near("confidence", View(confidence).subspan(i, 1), Vec{expected}, pass.exact_mode ? 0.f : 3e-5f);
    }
    // A zero slot scale exposes the tie rule, even when token zero has a NaN logit.
    Vec ties(kVocab, -1.f);
    ties[0] = NAN;
    ties[79] = ties.back() = 8.f;
    auto* row = pass.logits + 2 * (w.logits.stride_bytes / 4);
    Check(hipMemcpy(row, ties.data(), ties.size() * 4, hipMemcpyHostToDevice));
    pass.use_confidence = false;
    RunHy4DflyLogitCorrectionTu(target, weights, 2, pass);
    Require(Get(pass.proposals + 2, 1)[0] == 79, "stable NaN-last argmax");
  }

  void Run() {
    RunHy4DflyFuse012Tu(target, weights, pass);
    auto slots = Compare("fuse012", fusion.Fuse012(seed_row, mask_row, hidden), 0.0005f);
    for (int l = 0; l < kDflyLayers; ++l) {
      RunHy4DflyLayerTu(weights.layers[l], l, target.inv_freq_sparse, pass);
      // The oracle retains FP32 local rows. The plugin stores them in the 40,320-byte BF16 block.
      const auto first = block.attention.ProjectKv(Norm(slots.front(), block.before), next_time, 1e7);
      auto local = Get(pass.draft_kv[l * kSlots], kKvLora + kRope);
      Vec actual(local.size());
      std::transform(local.begin(), local.end(), actual.begin(), ex::Bf16BitsToF32);
      Near("local KV + image rotary", actual, Concat(first.latent, first.rotary), 0.005f);
      block.Apply(slots, history[l]);
      slots = Compare("causal MLA", slots, 0.004f);
    }
    RunHy4DflyProposeTu(target, weights, pass);
    CheckHead(slots);
    Require(Get(device_pages, pages.size()) == pages, "immutable target KV");
    Require(Get(pass.history_indices, selection.size()) == selection, "immutable accepted indices");
    Require(Get(pass.accepted_hidden, kHidden) == hidden, "immutable accepted hidden");
    std::cout << (packed ? "EXL3 K3..K8" : "BF16") << ": five causal blocks, seven corrected proposals OK\n";
  }
};

// Two packed slots use different row counts, physical IDs and page tables. Only the second page is overflow.
struct VerifySlot {
  static constexpr auto layout = PlanHy4Slot(true);
  int first, count, physical;
  Hy4FlashPagedKvGeometry geo;
  Hy4DeviceSlot slot;
  std::vector<uint8_t> initial, written, pages;
  uint8_t *state, *device_pages;
  Hy4VerifyRollbackSpec snapshot;

  VerifySlot(Device& d, Hy4Pass& p, int packed, int id, int pos, int n) :
      first(pos), count(n), physical(id), geo(ComputeHy4FlashPagedKvGeometry(p.paging.tier)),
      initial(layout.bytes), pages(geo.SegmentAllocBytes(2) + geo.SegmentAllocBytes(1), 0x5b) {
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = uint8_t(i * 13 + i / 97 + id);
    state = d.Put(initial);
    written = initial;
    slot.pos_dev = d.One(pos);
    slot.swa = reinterpret_cast<Hy4KvRow*>(state + layout.swa);
    slot.tails = reinterpret_cast<Hy4GroupTail*>(state + layout.tails);
    slot.draft_indices = reinterpret_cast<int32_t*>(state + layout.indices);
    slot.accepted_hidden = p.workspace.AcceptedHidden(physical);
    slot.rollback = d.Alloc<Hy4VerifyRollbackSpec>(1);
    for (int ring = 0; ring < kSwaLayers; ++ring) for (int r = 0; r < count; ++r) {
      const size_t off = Ring(ring, r);
      std::memcpy(snapshot.swa[ring][r], initial.data() + off, sizeof(Hy4KvRow));
      std::memset(written.data() + off, 1 + r + 8 * ring, sizeof(Hy4KvRow));
    }
    std::memcpy(snapshot.initial, initial.data() + layout.tails, kGroupTailBytes);
    for (int s = 0; s < kSparseLayers; ++s) for (int r = 0; r < count; ++r) {
      auto& step = snapshot.steps[s][r];
      std::memset(step, 7 + 9 * s + r + physical, sizeof(step));
      if (r == count - 1) std::memcpy(written.data() + layout.tails + s * sizeof(step), step, sizeof(step));
    }
    device_pages = d.Put(pages);
    Hy4FlashKvSegTables tables{};
    for (int s = 0; s < kSparseLayers; ++s) {
      tables.kv[s][1] = device_pages + geo.SegmentKvOffset(s, 2);
      tables.index[s][1] = device_pages + geo.SegmentIndexOffset(s, 2);
      auto* overflow = device_pages + geo.SegmentAllocBytes(2);
      tables.kv[s][256] = overflow + geo.SegmentKvOffset(s, 1);
      tables.index[s][256] = overflow + geo.SegmentIndexOffset(s, 1);
    }
    slot.tables = d.One(tables);
    std::vector<int> page_ids(first / 64 + 2, -1);
    page_ids[first / 64] = EncodeHy4FlashGpuPageId(3, 2);
    page_ids.back() = Hy4FlashOverflowGpuPageId(0);
    slot.page_ids = d.Put(page_ids);
    p.batch.slot[packed] = slot;
    p.batch.row_count[packed] = n;
    p.batch.row_off[packed] = p.batch.rows;
    std::fill_n(p.batch.row_slot + p.batch.rows, n, packed);
    p.batch.rows += n;
    ++p.batch.slots;
  }

  size_t Ring(int ring, int r) const {
    return (ring * kSwaWindow + (first + r) % kSwaWindow) * sizeof(Hy4KvRow);
  }
  void Reset() const {
    Check(hipMemcpy(state, initial.data(), initial.size(), hipMemcpyHostToDevice));
    Check(hipMemcpy(device_pages, pages.data(), pages.size(), hipMemcpyHostToDevice));
    Check(hipMemset(slot.accepted_hidden, 0, kHidden * sizeof(float)));
  }
  void WriteVerify() const {
    // W1 writes steps after each input. The snapshot must have captured only the old tails and ring deltas.
    const auto saved = Get(slot.rollback, 1);
    Require(!std::memcmp(saved[0].initial, snapshot.initial, kGroupTailBytes), "initial group snapshot");
    for (int ring = 0; ring < kSwaLayers; ++ring)
      Require(!std::memcmp(saved[0].swa[ring], snapshot.swa[ring], count * sizeof(Hy4KvRow)), "ring snapshot");
    Check(hipMemcpy(slot.rollback->steps, snapshot.steps, sizeof(snapshot.steps), hipMemcpyHostToDevice));
    Check(hipMemcpy(state, written.data(), written.size(), hipMemcpyHostToDevice));
  }
  void CheckPages(int committed) const {
    auto expected = pages;
    for (int s = 0; s < kSparseLayers; ++s) for (int r = committed; r < count; ++r) {
      const int pos = first + r, row = pos % 64;
      const bool overflow = pos / 64 != first / 64;
      const int n = overflow ? 1 : 2, local = overflow ? 0 : 1;
      auto* seg = expected.data() + (overflow ? geo.SegmentAllocBytes(2) : 0);
      auto* kv = seg + geo.SegmentKvOffset(s, n) + (64 * local + row) * geo.kv_row_bytes;
      std::memset(kv, 0, geo.kv_row_bytes);
      if (pos % 4 != 3) continue;
      auto* index = seg + geo.SegmentIndexOffset(s, n) + local * geo.IndexPageBytes();
      if (geo.compact_index) {
        std::memset(index + (row / 4) * kIdxDim, 0, kIdxDim);
        std::memset(index + 16 * kIdxDim + (row / 4) * 4, 0, 4);
      } else std::memset(index + (row / 4) * 512, 0, 512);
    }
    Require(Get(device_pages, pages.size()) == expected, "rejected page rows and completed groups");
  }
  void CheckState(int committed, int row_off, const Hy4VerifySelections& selections) const {
    auto expected = initial;
    for (int ring = 0; ring < kSwaLayers; ++ring) for (int r = 0; r < committed; ++r) {
      const size_t off = Ring(ring, r);
      std::memcpy(expected.data() + off, written.data() + off, sizeof(Hy4KvRow));
    }
    Vec hidden(kHidden);
    if (committed) {
      for (int s = 0; s < kSparseLayers; ++s) {
        auto* tail = expected.data() + layout.tails + s * sizeof(Hy4GroupTail);
        std::memcpy(tail, snapshot.steps[s][committed - 1], sizeof(Hy4GroupTail));
      }
      for (int l = 0; l < kDflyLayers; ++l) {
        std::vector<int> ids;
        for (int g : selections.groups[l][committed - 1]) if (g >= 0)
          for (int t = 4 * g; t < 4 * g + 4 && t < first + committed; ++t) ids.push_back(t);
        ids.resize(kIdxTokens, -1);
        std::memcpy(expected.data() + layout.indices + l * kIdxTokens * 4, ids.data(), kIdxTokens * 4);
      }
      std::iota(hidden.begin(), hidden.end(), float((row_off + committed) * 10000));
    }
    Require(Get(state, expected.size()) == expected, "0-ULP rings, tails and accepted selections");
    Require(Get(slot.accepted_hidden, kHidden) == hidden, "physical slot accepted hidden");
    CheckPages(committed);
  }
};

void Rollback(Hy4KvTier tier) {
  Device dev;
  Hy4Pass pass;
  pass.workspace = dev.Workspace(3);
  pass.verify = true;
  pass.paging = ComputeHy4FlashPagedKvGeometry(tier);
  VerifySlot a(dev, pass, 0, 2, 510, 8), b(dev, pass, 1, 0, 511, 5);
  std::vector<Hy4VerifySelections> selected(2);
  for (int s = 0; s < 2; ++s) for (int r = 0; r < pass.batch.row_count[s]; ++r) {
    Vec h(kHidden);
    std::iota(h.begin(), h.end(), float((pass.batch.row_off[s] + r + 1) * 10000));
    auto* dst = Row(pass.workspace, pass.workspace.layout.normalized, pass.batch.row_off[s] + r);
    Check(hipMemcpy(dst, h.data(), h.size() * 4, hipMemcpyHostToDevice));
    for (int l = 0; l < kDflyLayers; ++l) {
      auto& g = selected[s].groups[l][r];
      std::fill_n(g, kGroups, -1);
      g[0] = 10 * l + r + s;
      g[1] = ((s ? b.first : a.first) + r) / 4;
    }
  }
  Check(hipMemcpy(pass.workspace.base + pass.workspace.layout.verify_groups.offset, selected.data(),
                  selected.size() * sizeof(Hy4VerifySelections), hipMemcpyHostToDevice));
  auto* counts = dev.Alloc<int>(2);
  for (int c = 0; c <= kVerifyRows; ++c) {
    a.Reset();
    b.Reset();
    RunHy4VerifySnapshotTu(pass);
    a.WriteVerify();
    b.WriteVerify();
    const int committed[] = {c, (8 - c) % 6};
    Check(hipMemcpy(counts, committed, sizeof(committed), hipMemcpyHostToDevice));
    RunHy4VerifyRollbackTu(pass, counts);
    a.CheckState(c, 0, selected[0]);
    b.CheckState(committed[1], a.count, selected[1]);
  }
  std::cout << "Rollback tier " << int(tier) << ": zero commits and k=0..7 accepted drafts, 0 ULP\n";
}

// Replay the host part of the contract. The mismatch or bonus is the next anchor, not a consumed input.
void History() {
  test::Tiny gen(71);
  auto model = gen.Model();
  model.embedding.resize(kVocab);
  model.embedding[kPad] = gen.Random(gen.d);
  model.embedding[kImage] = gen.Random(gen.d);
  model.lm_head = {gen.d, kVocab, Vec(gen.d * kVocab), {}};
  model.lm_head.data[gen.d * kPad] = 1;
  model.lm_head.data[gen.d * kImage] = -1;
  const std::vector<int> prefix{4, 1, kImage};
  const auto initial = Forward(model, prefix);
  for (int k = 0; k <= kDflyMaxDraft; ++k) {
    auto state = initial;
    std::vector<int> inputs{(k & 1) ? kImage : kPad};
    for (int i = 0; i <= k; ++i) {
      Advance(model, inputs.back(), state);
      inputs.push_back(TopIds(state.logits, 1)[0]);
    }
    std::vector<int> drafts(kDflyMaxDraft, 11);
    std::copy_n(inputs.begin() + 1, k, drafts.begin());
    auto verified = initial;
    const auto emitted = VerifyBlock(model, verified, inputs.front(), drafts);
    Require(int(emitted.size()) == k + 1 && emitted.back() == inputs.back(), "verify bonus or mismatch");
    Hy4EngramHistory history{initial.window[0], initial.window[1]};
    for (int i = 0; i <= k; ++i) history.Advance(inputs[i]);
    Require(verified.logits == state.logits && verified.window[0] == history.previous &&
            verified.window[1] == history.older, "committed Engram history and next logits");
  }
}
}  // namespace

int main() try {
  hipDeviceProp_t prop{};
  Check(hipGetDeviceProperties(&prop, 0));
  Require(std::string_view(prop.gcnArchName).starts_with("gfx1151"), "gfx1151");
  std::cout << prop.gcnArchName << " exact=" << crucible::NumericsExact() << '\n';
  History();
  Rollback(Hy4KvTier::kBf16);
  Rollback(Hy4KvTier::kQ8Latent);
  Fixture(false).Run();
  Fixture(true).Run();
  Check(hipDeviceSynchronize());
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
