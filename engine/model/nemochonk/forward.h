#pragma once
#include "ablation.h"
#include "route_dump.h"
#include "router_bias.h"
#include "model.h"
#include "dflash2_cpu_forward.h"
#include "weights.h"
#include "ops.h"
#include "dsa.h"
#include "gdp.h"
#include "linear.h"
#ifdef __HIPCC__
#include "gpu_forward.h"
#include "pass_wait.h"
#include "dflash2_gpu.h"
#include "vision_gpu.h"
#include "kernels/head_screen.h"
#include "kernels/routed_grouped_decode.h"
#include "kernels/native_wide.h"
#endif

namespace crucible::nemochonk {
#ifdef NEMOCHONK_TRUNK_CAPTURE
// Only the offline calibration TU observes exact pre-projection buffers.
namespace capture {
void Input(const float*, int, int);
bool Complete();
}
#endif
#ifdef __HIPCC__
using Ops = GpuOps;
#else
using Ops = CpuOps;
inline constexpr auto Linear = cpu_linear;
inline constexpr auto Experts = cpu_experts;
inline constexpr auto Gdp = cpu_gdp;
inline constexpr auto Dsa = cpu_dsa;
#endif

#ifdef __HIPCC__
#define NEMO_ROUTE_HD __host__ __device__
#else
#define NEMO_ROUTE_HD
#endif

// Pass the plan as kernel arguments. This also covers exact prompt chunks
// without a synchronous upload or a separate device allocation.
struct RoutedPlan {
  using Router=vector_ops::Router;
  static constexpr int kRanks=kMaxRouteK;
  static_assert(kExactChunk*kMaxRouteK<=UINT16_MAX && kMaxRouteK<=0x7F);  // Bit 7 of denom[i] packs bias.
  uint16_t offset[kExactChunk+1];
  uint8_t denom[kExactChunk];
  const float* alt_bias=nullptr;
  int rows;

  int Slots() const { return offset[rows]; }
  NEMO_ROUTE_HD int Offset(int i) const { return offset[i]; }
  NEMO_ROUTE_HD int Width(int i) const { return offset[i+1]-offset[i]; }
  NEMO_ROUTE_HD int Denom(int i) const { return int(denom[i]&0x7Fu); }
  NEMO_ROUTE_HD bool Biased(int i) const { return alt_bias && ((denom[i]&0x80u)!=0); }
  NEMO_ROUTE_HD int Select(int i) const { return Width(i)>Denom(i) ? Width(i) : Denom(i); }
  NEMO_ROUTE_HD Router Row(Router batch,int i) const {
    return {batch.ids+offset[i],batch.weights+offset[i],batch.logits+i*kExperts,Biased(i) ? alt_bias : batch.bias};
  }
  NEMO_ROUTE_HD void Finish(Router op,const int* ranked,int* slot_row,int i) const {
    const int k=Width(i);
    for (int s=offset[i];s<offset[i+1];++s) slot_row[s]=i;
    // Native peers use Finish's original denominator, even in a mixed batch.
    if (k==kTop) {
      for (int j=0;j<kTop;++j) op.ids[j]=ranked[j];
      op.Finish();
    } else op.FinishRanks(ranked,k,Denom(i));
  }
  NEMO_ROUTE_HD void Mix(float* dst,const float* x,const float* weights,int i,int col,int width) const {
    vector_ops::Mix{dst+i*width,x+offset[i]*width,weights+offset[i],width}.Apply(col,Width(i));
  }
};
#undef NEMO_ROUTE_HD

// Only split between complete rows. The denominator can use more ranks
// than the output width, but those ranks never need a projection slot.
template<class RouteAt>
inline RoutedPlan MakeRoutedPlan(int remaining,int capacity,RouteAt route_at,const float* alt_bias=nullptr) {
  RoutedPlan plan{};
  while (plan.rows<remaining && plan.rows<kExactChunk) {
    const int i=plan.rows;
    const auto route=route_at(i);
    if (route.top_k<1 || route.top_k>kMaxRouteK) throw std::invalid_argument("invalid NemoChonk route width");
    if (plan.offset[i]+route.top_k>capacity) break;
    plan.offset[i+1]=plan.offset[i]+route.top_k;
    const uint8_t d=uint8_t(route.alpha_norm ? kTop : route.top_k);
    const bool use_alt=alt_bias && route.bias;
    plan.denom[i]=uint8_t(d|(use_alt ? 0x80u : 0u));
    if (use_alt) plan.alt_bias=alt_bias;
    ++plan.rows;
  }
  if (!plan.rows) throw std::invalid_argument("NemoChonk route exceeds scratch capacity");
  return plan;
}

struct Workspace {
#ifdef __HIPCC__
  // Each sidecar pair joins before the next use of an alias. Readout
  // replaces the last shortcut. Teacher forcing keeps that hidden row live
  // until it copies the next anchor, but does not use the target streams.
  union {
    float streams[kChunk*3*kWidth];
    uint16_t packed_streams[kChunk*3*kWidth];
    float residual[kChunk*kWidth];
  };
  union { float shortcut[kChunk*kWidth]; float hidden[kChunk*kWidth]; };
  float x[kChunk*kWidth], update[kChunk*kWidth], anchor[kWidth], feedback[kWidth];
  union { float heads[kChunk*4096]; float routed[kChunk*kWidth]; float temp[kChunk*kWidth]; };
  // W1 writes BF16 for prefill. Decode and the exact path fit their FP32
  // intermediates in the same bytes. The fused GDP input also fits here.
  union {
    float expert_mid[kChunk*kTop*kInner/2];
    float mid[kChunk*kDenseWidth];
    float q[kChunk*4096];
    float concat[kChunk*2*kWidth];
  };
  // Exact GDP and panel attention reuse K/V at different row widths.
  float k[std::max(kExactChunk*9216,kChunk*256)], v[std::max(kExactChunk*4608,kChunk*256)];
  static_assert(kExactChunk<=kChunk/2);
  float gate[kExactChunk*1536], decay[kExactChunk*24], beta[kExactChunk*72];
  float iq[kChunk*512], ik[kChunk*128], iw[kChunk*4];
  float routing[kChunk*kExperts], down[kChunk*kLatent], mixture[kChunk*kLatent];
  gpu::Scratch gpu;
#else
  // The target hidden rows survive draft teacher forcing. Proposal rows never replace the anchor.
  float streams[kChunk*3*kWidth], hidden[kChunk*kWidth], anchor[kWidth], feedback[kWidth];
  float concat[kChunk*2*kWidth], residual[kChunk*kWidth];
  float x[kChunk*kWidth], shortcut[kChunk*kWidth], update[kChunk*kWidth];
  float q[kChunk*4096], k[kChunk*9216], v[kChunk*4608], heads[kChunk*4096];
  float gate[kChunk*1536], decay[kChunk*24], beta[kChunk*72];
  float temp[kChunk*kWidth], iq[kChunk*512], ik[kChunk*128], iw[kChunk*4];
  float mid[kChunk*kDenseWidth], routing[kChunk*kExperts], down[kChunk*kLatent];
  float mixture[kChunk*kLatent], routed[kChunk*kWidth];
  float expert_mid[kMaxRouteK*kInner], expert_out[kMaxRouteK*kLatent];
#endif
  float weights[kChunk*kTop];
  int indices[kChunk*kTop];
  static constexpr int kLogitRows=kLookupRows;
  float logits[kLogitRows*kVocab];
};
inline constexpr size_t kBank = kGdp * gdp_state_bytes();
static_assert(gdp_scratch_bytes() == 0 && kBank == 31653888);
#ifdef __HIPCC__
// The exact MXFP8 pack saves more than the workspace and snapshot bank.
static_assert(sizeof(Workspace)<kWorkspaceBudget);
// Padding is local to transposed BF16 scratch. Q/O share the tile
// allocation with the expanded matrix, not with the live K/V input.
static_assert(kernels::g64::PanelRows(kChunk)==kChunk);
static_assert(sizeof(gpu::Scratch::prepared)>=size_t(kChunk)*kDenseWidth*sizeof(uint16_t));
static_assert(sizeof(gpu::Scratch::prepared)>=4*size_t(kChunk)*kWidth*sizeof(uint16_t));
static_assert(sizeof(Workspace::mid)>=size_t(kChunk)*kDenseWidth*sizeof(uint16_t));
// The stock Q and O projections put their packed input behind the expanded matrix.
inline constexpr size_t kTileWords = std::max(size_t(kernels::kGdpInput)*kWidth,size_t(4096)*(kWidth+kChunk));
static_assert(size_t(4608+kChunk)*kWidth<=kTileWords);
static_assert(offsetof(Workspace,mid)%16==0 && offsetof(Workspace,x)%16==0 &&
              offsetof(Workspace,shortcut)%16==0 && offsetof(Workspace,gpu)%16==0);
static_assert(kBank + gpu::kSnapshots + sizeof(Workspace) < kWorkspaceBudget+(256ULL<<20));
#else
static_assert(2*kBank + sizeof(Workspace) + kStage < (256 << 20));
#endif
static_assert(kDsa*dsa_row_bytes(false) + dsa_row_bytes(true) == 6436);

#ifndef __HIPCC__
// CPU mirror of chunked dynamic gpu::UnifiedKvSlab for exact CPU parity and host tests.
class CpuUnifiedKvSlab {
 public:
  static constexpr uint32_t kMaxSegments = 256;
  static constexpr uint32_t kOverflowSegId = kMaxSegments;
  static constexpr uint32_t kTableSlots = kMaxSegments + 1;
  static constexpr uint32_t kMaxPagesPerSeg = 1024;

  void Allocate(uint32_t pool_pages, int max_slots) {
    Require(pool_pages > 0 && max_slots >= 1 && max_slots <= kMaxSlots, "invalid CPU unified KV slab size");
    const uint32_t pps = std::min<uint32_t>(pool_pages, kMaxPagesPerSeg);
    const uint32_t segs = (pool_pages + pps - 1) / pps;
    ConfigureDynamic(pps, segs, segs, max_slots);
  }
  void ConfigureDynamic(uint32_t pages_per_segment, uint32_t initial_segments, uint32_t max_segments, int max_slots) {
    Require(pages_per_segment > 0 && pages_per_segment <= kMaxPagesPerSeg &&
                initial_segments >= 1 && max_segments >= initial_segments && max_segments <= kMaxSegments &&
                max_slots >= 1 && max_slots <= kMaxSlots,
            "invalid CPU dynamic KV segment config");
    pages_per_segment_ = pages_per_segment;
    max_segments_ = max_segments;
    max_slots_ = max_slots;
    configured_ = true;
    for (int l = 0; l <= kDsa; ++l) {
      seg_ptrs_[l].fill(nullptr);
      overflow_[l].Allocate(size_t(max_slots) * 64 * dsa_row_bytes(l == kDsa));
      seg_ptrs_[l][kOverflowSegId] = overflow_[l].Data();
    }
    for (uint32_t s = 0; s < initial_segments; ++s) {
      AllocateSegment(s);
    }
  }
  bool TryAllocateSegment(uint32_t seg_id) {
    if (!configured_ || seg_id >= max_segments_ || segments_[seg_id][0].Data()) return false;
    for (int l = 0; l <= kDsa; ++l) {
      if (!segments_[seg_id][l].TryAllocate(size_t(pages_per_segment_) * 64 * dsa_row_bytes(l == kDsa))) {
        for (int k = 0; k < l; ++k) {
          seg_ptrs_[k][seg_id] = nullptr;
          segments_[seg_id][k].Reset();
        }
        return false;
      }
      seg_ptrs_[l][seg_id] = segments_[seg_id][l].Data();
    }
    ++allocated_segments_;
    return true;
  }
  void AllocateSegment(uint32_t seg_id) {
    Require(TryAllocateSegment(seg_id), "invalid or OOM CPU AllocateSegment");
  }
  void FreeSegment(uint32_t seg_id) {
    Require(configured_ && seg_id < max_segments_ && segments_[seg_id][0].Data(), "invalid CPU FreeSegment");
    for (int l = 0; l <= kDsa; ++l) {
      seg_ptrs_[l][seg_id] = nullptr;
      segments_[seg_id][l].Reset();
    }
    --allocated_segments_;
  }
  bool Allocated() const noexcept { return configured_; }
  uint32_t PoolPages() const noexcept { return allocated_segments_ * pages_per_segment_; }
  int32_t EncodeGpuPageId(int32_t pool_pid) const noexcept {
    if (pages_per_segment_ == kMaxPagesPerSeg) return pool_pid;
    const uint32_t seg = uint32_t(pool_pid) / pages_per_segment_;
    const uint32_t local = uint32_t(pool_pid) % pages_per_segment_;
    return int32_t((seg << 10) | local);
  }
  int32_t OverflowPage(int slot) const noexcept { return int32_t((kOverflowSegId << 10) | uint32_t(slot)); }
  void* const* LayerSegs(int l) const noexcept { return seg_ptrs_[l].data(); }

  void CopyPageRows(int32_t dst_gpu_page, int dst_slot, int32_t src_gpu_page, int src_slot, int count, bool include_draft) {
    if (count <= 0) return;
    const int n_layers = include_draft ? (kDsa + 1) : kDsa;
    const uint32_t d_seg = uint32_t(dst_gpu_page) >> 10, d_loc = uint32_t(dst_gpu_page) & 1023;
    const uint32_t s_seg = uint32_t(src_gpu_page) >> 10, s_loc = uint32_t(src_gpu_page) & 1023;
    for (int l = 0; l < n_layers; ++l) {
      const size_t rb = dsa_row_bytes(l == kDsa);
      auto* dst = static_cast<uint8_t*>(seg_ptrs_[l][d_seg]) + (size_t(d_loc) * 64 + size_t(dst_slot)) * rb;
      const auto* src = static_cast<const uint8_t*>(seg_ptrs_[l][s_seg]) + (size_t(s_loc) * 64 + size_t(src_slot)) * rb;
      std::memcpy(dst, src, size_t(count) * rb);
    }
  }
  void ExtractPage(int32_t gpu_page_id, uint8_t* dst) const {
    const uint32_t seg = uint32_t(gpu_page_id) >> 10, loc = uint32_t(gpu_page_id) & 1023;
    size_t off = 0;
    for (int l = 0; l <= kDsa; ++l) {
      const size_t bytes = 64 * dsa_row_bytes(l == kDsa);
      std::memcpy(dst + off, static_cast<const uint8_t*>(seg_ptrs_[l][seg]) + size_t(loc) * bytes, bytes);
      off += bytes;
    }
  }
  void RestorePage(int32_t gpu_page_id, const uint8_t* src) {
    const uint32_t seg = uint32_t(gpu_page_id) >> 10, loc = uint32_t(gpu_page_id) & 1023;
    size_t off = 0;
    for (int l = 0; l <= kDsa; ++l) {
      const size_t bytes = 64 * dsa_row_bytes(l == kDsa);
      std::memcpy(static_cast<uint8_t*>(seg_ptrs_[l][seg]) + size_t(loc) * bytes, src + off, bytes);
      off += bytes;
    }
  }

 private:
  bool configured_ = false;
  uint32_t pages_per_segment_ = 0;
  uint32_t max_segments_ = 0;
  uint32_t allocated_segments_ = 0;
  int max_slots_ = 0;
  std::array<std::array<Buffer, kDsa + 1>, kMaxSegments> segments_;
  std::array<Buffer, kDsa + 1> overflow_;
  std::array<std::array<void*, kTableSlots>, kDsa + 1> seg_ptrs_{};
};
#endif

// A slot owns O(1) recurrent state, rollback snapshots, and a lightweight device page table.
// KV and index pages live in Network's single unified UMA slab, shared zero-copy across slots.
struct SlotState {
  static constexpr size_t kMaxLogicalPages = size_t(kNemoContext) / 64 + 2;
  Buffer live{kBank}, anchor{kWidth*sizeof(float)};
  bool ablate = false;
  std::vector<int32_t> host_page_ids;
  std::vector<int32_t> synced_page_ids;
#ifdef __HIPCC__
  Buffer saved{gpu::kSnapshots}, prompt, prior;
  bool prior_valid = false;
  Buffer dev_page_ids{kMaxLogicalPages * sizeof(int32_t)};
  std::array<gpu::Cache,kDsa+1> kv;
  Race race{};
  kernels::GdpBankMap gdp_map{};
#else
  Buffer saved{kBank};
  std::array<void* const*, kDsa + 1> kv{};
  std::unique_ptr<NemoDFlashCpuState> dflash_cpu;
#endif
  SlotState() = default;
  float* Anchor() const { return reinterpret_cast<float*>(anchor.Data()); }
#ifdef __HIPCC__
  int32_t* DevPageIds() const { return reinterpret_cast<int32_t*>(dev_page_ids.Data()); }
  void BindSlab(const gpu::UnifiedKvSlab& slab) {
    for (int l = 0; l < kDsa; ++l) {
      kv[l].Bind(slab.DevTargetKvSegs(l), slab.DevTargetIdxSegs(l),
                 slab.HostTargetKvSegs(l), slab.HostTargetIdxSegs(l),
                 DevPageIds(), &host_page_ids);
    }
    kv[kDsa].Bind(slab.DevDraftKvSegs(), slab.DevDraftIdxSegs(),
                  slab.HostDraftKvSegs(), slab.HostDraftIdxSegs(),
                  DevPageIds(), &host_page_ids);
  }
#else
  void BindSlab(const CpuUnifiedKvSlab& slab) {
    for (int l = 0; l <= kDsa; ++l) kv[l] = slab.LayerSegs(l);
  }
#endif
  void SetPageIds(std::span<const int32_t> pages, int32_t overflow_pid) {
    Require(pages.size() + 1 <= kMaxLogicalPages, "page table exceeds 1M context");
    host_page_ids.resize(pages.size() + 1);
    if (!pages.empty()) std::copy(pages.begin(), pages.end(), host_page_ids.begin());
    host_page_ids.back() = overflow_pid;
    size_t diff = 0;
    const size_t common = std::min(synced_page_ids.size(), host_page_ids.size());
    while (diff < common && synced_page_ids[diff] == host_page_ids[diff]) ++diff;
    if (diff < host_page_ids.size()) {
      synced_page_ids = host_page_ids;
#ifdef __HIPCC__
      HIP_OK(hipMemcpyAsync(DevPageIds() + diff, synced_page_ids.data() + diff,
                            (synced_page_ids.size() - diff) * sizeof(int32_t),
                            hipMemcpyHostToDevice, nullptr));
#endif
    }
  }
};

class Network final : public Model {
 public:
  Network(const std::string& root, int capacity, bool vision = false,
          const std::string& draft_overlay = {}, const std::string& draft_overlay_sha256 = {},
          bool raw_bf16 = false,
          std::optional<trunk::NativePrefill> native_prefill = std::nullopt,
          bool load_native_head = false)
      : checkpoint_root_(root),
        w_(root,capacity,exact_,vision,draft_overlay,draft_overlay_sha256,raw_bf16,native_prefill,load_native_head),
        plan_(w_), work_(sizeof(Workspace)),
        a_(reinterpret_cast<Workspace*>(work_.Data())), cap_(capacity) {
#ifdef __HIPCC__
    native_prefill_.mode = w_.NativePrefill();
#endif
    slots_[0]=std::make_unique<SlotState>();
    Select(0);
    InitAblationArena();
    InitRouterBias();
    route_dump_.OpenFromEnv();
#ifdef __HIPCC__
    if (vision) vision_ws_.Init();
    if (!exact_) {
      HIP_OK(kernels::linear::InitActivationTable(a_->gpu.activation,a_->gpu.dense_activation));
      HIP_OK(hipMemsetAsync(&a_->gpu.output_done,0,sizeof(unsigned),nullptr));
      // The concatenated GDP input is the largest packed projection.
      static_assert(kernels::kGdpInput>=kDenseWidth);
      static_assert(kernels::dsa_detail::dsa_stream_select_bytes(
                        kernels::dsa_detail::kStreamMaxQueries, kernels::kDsaTopK,
                        kernels::dsa_detail::kStreamWindowF16) <=
                    size_t(kernels::kGdpInput)*kWidth*sizeof(uint16_t));
      tiles_.Allocate(kTileWords*sizeof(uint16_t));
      Buffer prepared(sizeof(wide_));
      auto* factors=reinterpret_cast<kernels::WideFactors*>(prepared.Data());
      for (size_t i=0;i<kPattern.size();++i) {
        const auto& l=plan_.layers[i];
        const auto& next=i+1<kPattern.size() ? plan_.layers[i+1].first : plan_.readout;
        const auto shortcut=i+1<kPattern.size() ? plan_.layers[i+1].shortcut.read : nullptr;
        kernels::PrepareWide<<<1,32>>>(next.read,shortcut,l.write,l.retention,factors+i);
        HIP_OK(hipGetLastError());
      }
      Buffer::Fetch(wide_.data(),factors,sizeof(wide_));
      screen_.Allocate(kernels::screen::kBytes);
      HIP_OK(kernels::screen::Build(plan_.target_head,plan_.target_tail,Screen()));
    }
#else
    scratch_.Allocate(dsa_scratch_bytes(capacity));
#endif
  }
  void Configure(int slots, bool resume) override {
    Require(slots>0 && slots<=kMaxSlots,"invalid slot count");
    // Even a single slot can verify an eight-row prompt match.
    for (int i=1;i<slots;++i) {
      if (!slots_[i]) {
        slots_[i]=std::make_unique<SlotState>();
#ifndef __HIPCC__
        if (dflash_active_) slots_[i]->dflash_cpu = std::make_unique<NemoDFlashCpuState>(dflash_geom_);
#endif
      }
    }
#ifdef __HIPCC__
    if (dflash_gpu_) {
      for (int i = 0; i < slots; ++i) dflash_gpu_->EnsureSlot(i);
    }
#endif
#ifdef __HIPCC__
    for (int i=0;i<slots;++i) {
      if (slots>1 && !exact_ && !slots_[i]->prior.Data()) slots_[i]->prior.Allocate(kVocab*sizeof(float));
      if (slots>1 && resume && NeedsRebase() && !slots_[i]->prompt.Data()) slots_[i]->prompt.Allocate(kBank+kWidth*sizeof(float));
    }
    if (!packed_logits_.Data()) packed_logits_.Allocate(gpu::kBatchRows*kVocab*sizeof(float));
    if (!metadata_.Data()) metadata_.Allocate(sizeof(gpu::Pass));
#else
    (void)resume;
#endif
    configured_slots_ = slots;
    if (!kv_slab_.Allocated()) {
      // Direct non-session callers (test_tree.hip, test_kld.hip) get disjoint identity page slices.
      const uint32_t per_slot = uint32_t((cap_ + 63) / 64);
      kv_slab_.Allocate(per_slot * uint32_t(slots), slots);
      for (int i = 0; i < slots; ++i) {
        slots_[i]->BindSlab(kv_slab_);
        std::vector<int32_t> ident(per_slot);
        for (uint32_t p = 0; p < per_slot; ++p) ident[p] = kv_slab_.EncodeGpuPageId(int32_t(uint32_t(i) * per_slot + p));
        slots_[i]->SetPageIds(ident, kv_slab_.OverflowPage(i));
      }
    }
  }
#ifdef __HIPCC__
  const std::string& TrunkDigest() const { return w_.TrunkDigest(); }
  std::string_view NativePrefillTag() const override { return trunk::NativePrefillTag(native_prefill_.mode); }
  trunk::NativePrefillState& NativePrefillConfig() noexcept { return native_prefill_; }
  const NativeOverlayBytes& NativeOverlay() const noexcept { return w_.NativeBytes(); }
#endif
  bool SupportsPagedKv() const override { return true; }
  static std::string FormatSpillIdentityKey(const trunk::SpillIdentityParts& p) {
    return trunk::FormatSpillIdentityKey(p);
  }
  std::string SpillIdentityKey(bool draft) const override {
    return FormatSpillIdentityKey({checkpoint_root_, exact_, draft, ablation_active_, ablate_request_mode_,
        ablation_sha256_, router_bias_active_, router_bias_sha256_, !NeedsRebase(),
#ifdef __HIPCC__
        w_.TrunkDigest(), NativePrefillTag(),
#else
        {}, {},
#endif
        w_.DraftOverlaySha256()});
  }
  uint32_t ConfigureKvPool(uint32_t requested_pages, int slots, bool resume) override {
    Require(requested_pages > 0 && slots >= 1 && slots <= kMaxSlots, "invalid KV pool config");
    Require(!kv_slab_.Allocated(), "KV pool already configured");
    kv_slab_.Allocate(requested_pages, slots);
    Configure(slots, resume);
    for (int i = 0; i < slots; ++i) {
      slots_[i]->BindSlab(kv_slab_);
      slots_[i]->SetPageIds({}, kv_slab_.OverflowPage(i));
    }
    return kv_slab_.PoolPages();
  }
  uint32_t ConfigureDynamicKvPool(uint32_t pages_per_segment, uint32_t initial_segments, uint32_t max_segments,
                                  int slots, bool resume) override {
    Require(!kv_slab_.Allocated(), "KV pool already configured");
    kv_slab_.ConfigureDynamic(pages_per_segment, initial_segments, max_segments, slots);
    Configure(slots, resume);
    for (int i = 0; i < slots; ++i) {
      slots_[i]->BindSlab(kv_slab_);
      slots_[i]->SetPageIds({}, kv_slab_.OverflowPage(i));
    }
    return kv_slab_.PoolPages();
  }
  void AllocateKvSegment(uint32_t seg_id) override {
    Require(kv_slab_.Allocated(), "KV pool not configured");
    kv_slab_.AllocateSegment(seg_id);
  }
  bool TryAllocateKvSegment(uint32_t seg_id) override {
    if (!kv_slab_.Allocated()) return false;
    return kv_slab_.TryAllocateSegment(seg_id);
  }
  void FreeKvSegment(uint32_t seg_id) override {
    Require(kv_slab_.Allocated(), "KV pool not configured");
    kv_slab_.FreeSegment(seg_id);
  }
  void BindSlotPages(int slot, std::span<const int32_t> page_ids) override {
    Require(slot >= 0 && slot < configured_slots_ && slots_[slot] && kv_slab_.Allocated(), "invalid slot for page bind");
    std::vector<int32_t> encoded;
    encoded.reserve(page_ids.size());
    for (int32_t pid : page_ids) encoded.push_back(kv_slab_.EncodeGpuPageId(pid));
    slots_[slot]->SetPageIds(encoded, kv_slab_.OverflowPage(slot));
  }
  void CopyPageRows(int32_t dst_page, int dst_slot, int32_t src_page, int src_slot,
                    int count, bool include_draft) override {
    Require(kv_slab_.Allocated(), "KV pool not configured");
    kv_slab_.CopyPageRows(kv_slab_.EncodeGpuPageId(dst_page), dst_slot,
                          kv_slab_.EncodeGpuPageId(src_page), src_slot, count, include_draft);
  }
  void CopyOverflowToPage(int slot, int32_t dst_page, int count, bool include_draft) override {
    Require(kv_slab_.Allocated() && slot >= 0 && slot < configured_slots_, "invalid overflow copy");
    kv_slab_.CopyPageRows(kv_slab_.EncodeGpuPageId(dst_page), 0, kv_slab_.OverflowPage(slot), 0, count, include_draft);
  }
  void ExtractGdpCheckpoint(int slot, uint8_t* dst_host) override {
    Require(slot >= 0 && slot < configured_slots_ && slots_[slot] && dst_host, "invalid GDP extract");
    auto& s = *slots_[slot];
#ifdef __HIPCC__
    MaterializeLive(s);
#endif
    Buffer::Fetch(dst_host, s.live.Data(), kBank);
    Buffer::Fetch(dst_host + kBank, s.Anchor(), kWidth * sizeof(float));
  }
  void RestoreGdpCheckpoint(int slot, const uint8_t* src_host) override {
    Require(slot >= 0 && slot < configured_slots_ && slots_[slot] && src_host, "invalid GDP restore");
    auto& s = *slots_[slot];
#ifdef __HIPCC__
    s.gdp_map.Reset();
    s.prior_valid = false;
    verifying_ = false;
    gdp_mapped_verify_ = false;
#endif
    Buffer::Upload(s.live.Data(), src_host, kBank);
    Buffer::Upload(s.Anchor(), src_host + kBank, kWidth * sizeof(float));
    logit_rows_ = 0;
  }
  bool CopyGdpState(int dst_slot, int src_slot) override {
    Require(dst_slot >= 0 && dst_slot < configured_slots_ && src_slot >= 0 && src_slot < configured_slots_ &&
            dst_slot != src_slot && slots_[dst_slot] && slots_[src_slot], "invalid GDP copy");
    auto& src = *slots_[src_slot];
    auto& dst = *slots_[dst_slot];
#ifdef __HIPCC__
    MaterializeLive(src);
    dst.gdp_map.Reset();
    dst.prior_valid = false;
    verifying_ = false;
    gdp_mapped_verify_ = false;
#endif
    Buffer::Copy(dst.live.Data(), src.live.Data(), kBank);
    Buffer::Copy(dst.Anchor(), src.Anchor(), kWidth * sizeof(float));
    logit_rows_ = 0;
    return true;
  }
  void ExtractKvPage(int32_t page_id, uint8_t* dst_host) override {
    Require(kv_slab_.Allocated(), "KV pool not configured");
    kv_slab_.ExtractPage(kv_slab_.EncodeGpuPageId(page_id), dst_host);
  }
  void RestoreKvPage(int32_t page_id, const uint8_t* src_host) override {
    Require(kv_slab_.Allocated(), "KV pool not configured");
    kv_slab_.RestorePage(kv_slab_.EncodeGpuPageId(page_id), src_host);
  }
  void TransferPartialTail(int slot, int page_idx, int rem_tokens, uint8_t* host,
                           bool restore, bool mtp) override {
    Require(slot >= 0 && slot < configured_slots_ && slots_[slot] && rem_tokens > 0 && rem_tokens < 64 && host,
            "invalid partial tail transfer");
    auto& s = *slots_[slot];
    auto copy = [&](void* device, size_t bytes) {
      if (restore) Buffer::Upload(device, host, bytes);
      else Buffer::Fetch(host, device, bytes);
      host += bytes;
    };
#ifdef __HIPCC__
    for (int i = 0; i < kDsa + int(mtp); ++i) {
      s.kv[i].TransferPartialPage(page_idx, rem_tokens, i == kDsa, copy);
    }
#else
    const int32_t phys = s.host_page_ids.at(size_t(page_idx));
    const uint32_t seg = uint32_t(phys) >> 10, loc = uint32_t(phys) & 1023;
    for (int i = 0; i < kDsa + int(mtp); ++i) {
      const size_t rb = dsa_row_bytes(i == kDsa);
      const int start_slot = (i == kDsa && page_idx == 0) ? 1 : 0;
      const int cnt = rem_tokens - start_slot;
      if (cnt <= 0) continue;
      copy(static_cast<uint8_t*>(s.kv[i][seg]) + (size_t(loc) * 64 + size_t(start_slot)) * rb, size_t(cnt) * rb);
    }
#endif
  }
  void Select(int i) override {
    Require(i>=0 && i<kMaxSlots && slots_[i],"invalid model slot");
    slot_=slots_[i].get();
    selected_slot_=i;
  }
  void LoadDFlash(const std::string& dir, bool tree) override {
    Require(!dir.empty(), "NemoChonk: empty --dflash directory");
    Require(w_.DraftOverlaySha256().empty(), "NemoChonk: --dflash cannot be combined with --draft-overlay");
    auto loaded = LoadNemoDFlashDir(dir);
    dflash_geom_ = loaded.geom;
    dflash_tree_ = tree;
    dflash_active_ = true;
#ifdef __HIPCC__
    dflash_gpu_ = std::make_unique<dflash2_gpu::GpuRuntime>();
    dflash_gpu_->Init(loaded, PassRows(), exact_, tree);
    for (int i = 0; i < kMaxSlots; ++i) {
      if (slots_[i]) dflash_gpu_->EnsureSlot(i);
    }
#else
    dflash_host_ = std::move(loaded);
    for (int i = 0; i < kMaxSlots; ++i) {
      if (slots_[i]) slots_[i]->dflash_cpu = std::make_unique<NemoDFlashCpuState>(dflash_geom_);
    }
#endif
  }
  bool HasDFlash() const override { return dflash_active_; }
  int DFlashMaxSpec() const override { return dflash_active_ ? dflash_geom_.Proposals() : 0; }
  bool DFlashTreeEnabled() const override { return dflash_active_ && dflash_tree_; }
  uint64_t DFlashKvBytesPerSlot() const override { return dflash_active_ ? dflash_geom_.RingKvBytesPerSlot() : 0; }
  size_t DFlashExpectedSnapshotBytes(int slot) const override {
    if (!dflash_active_ || slot < 0 || slot >= kMaxSlots || !slots_[slot]) return 0;
#ifdef __HIPCC__
    return dflash_gpu_ ? dflash_gpu_->ExpectedSnapshotBytes(slot) : 0;
#else
    return slots_[slot]->dflash_cpu ? slots_[slot]->dflash_cpu->ExpectedSnapshotBytes() : 0;
#endif
  }
  bool CopyDFlash(int dst_slot, int src_slot) override {
    if (!dflash_active_ || dst_slot < 0 || dst_slot >= kMaxSlots || src_slot < 0 || src_slot >= kMaxSlots ||
        !slots_[dst_slot] || !slots_[src_slot]) {
      return false;
    }
#ifdef __HIPCC__
    return dflash_gpu_ ? dflash_gpu_->CopySlot(dst_slot, src_slot) : false;
#else
    auto* dst = slots_[dst_slot]->dflash_cpu.get();
    const auto* src = slots_[src_slot]->dflash_cpu.get();
    if (!dst || !src) return false;
    dst->CopyFrom(*src);
    return true;
#endif
  }
  void ResetDFlash(int slot) override {
    if (!dflash_active_ || slot < 0 || slot >= kMaxSlots || !slots_[slot]) return;
#ifdef __HIPCC__
    if (dflash_gpu_) dflash_gpu_->ResetSlot(slot);
#else
    if (slots_[slot]->dflash_cpu) slots_[slot]->dflash_cpu->Reset();
#endif
  }
  bool RewindDFlash(int slot, int target_end) override {
    if (!dflash_active_ || slot < 0 || slot >= kMaxSlots || !slots_[slot] || target_end < 0) return false;
#ifdef __HIPCC__
    return dflash_gpu_ ? dflash_gpu_->RewindSlot(slot, target_end) : false;
#else
    return slots_[slot]->dflash_cpu ? slots_[slot]->dflash_cpu->Rewind(target_end) : false;
#endif
  }
  bool SaveDFlash(int slot, DFlashKvSnapshot& out) override {
    if (!dflash_active_ || slot < 0 || slot >= kMaxSlots || !slots_[slot]) return false;
#ifdef __HIPCC__
    return dflash_gpu_ ? dflash_gpu_->SaveSlot(slot, out) : false;
#else
    return slots_[slot]->dflash_cpu ? slots_[slot]->dflash_cpu->SaveSnapshot(out) : false;
#endif
  }
  bool RestoreDFlash(int slot, const DFlashKvSnapshot& snap, int target_end) override {
    if (!dflash_active_ || slot < 0 || slot >= kMaxSlots || !slots_[slot]) return false;
#ifdef __HIPCC__
    return dflash_gpu_ ? dflash_gpu_->RestoreSlot(slot, snap, target_end) : false;
#else
    return slots_[slot]->dflash_cpu ? slots_[slot]->dflash_cpu->RestoreSnapshot(snap, target_end) : false;
#endif
  }
  bool AblateRequestMode() const override { return ablation_active_ && ablate_request_mode_; }
  void SetAblate(bool on) override { slot_->ablate = on; }
  bool HasRouterBias() const override { return router_bias_active_; }
  std::string_view RouterBiasSha256() const override { return router_bias_sha256_; }
  bool RouteDumpEnabled() const override { return route_dump_.Enabled(); }
  void SetDumpThinkingMask(uint64_t mask) override { dump_thinking_mask_ = mask; }
  void BeginRouteDumpBuffer() override {
    if (!RouteDumpActive()) return;
    dump_buffer_.clear();
    dump_buffering_ = true;
  }
  void FlushRouteDumpBuffer(std::span<const int> committed_rows) override {
    dump_buffering_ = false;
    if (!RouteDumpActive() || committed_rows.empty()) {
      dump_buffer_.clear();
      return;
    }
    for (const RouteDumpRecord& rec : dump_buffer_) {
      const RouteDumpRecord filtered = FilterRouteDumpRecord(rec, committed_rows);
      if (!filtered.rows.empty()) {
        route_dump_.WriteRecord(filtered.moe_layer, filtered.pass_flags, filtered.rows, filtered.ids);
      }
    }
    dump_buffer_.clear();
  }
  void DiscardRouteDumpBuffer() override {
    dump_buffering_ = false;
    dump_buffer_.clear();
  }
  int PassRows() const override { return exact_ ? kExactChunk : kChunk; }
#ifdef __HIPCC__
  bool SupportsLayerInterleave() const override { return !exact_; }
#endif
  void Reset() override {
    if (!kv_slab_.Allocated()) Configure(1, false);
    slot_->live.Zero(kBank);
#ifdef __HIPCC__
    slot_->gdp_map.Reset();
    slot_->prior_valid = false;
    verifying_ = false;
    gdp_mapped_verify_ = false;
    if (dflash_gpu_) dflash_gpu_->ResetSlot(selected_slot_);
#else
    if (dflash_active_ && slot_->dflash_cpu) slot_->dflash_cpu->Reset();
#endif
    logit_rows_ = 0;
    // Position zero overwrites each KV prefix before it can be read.
  }
  size_t SnapshotBytes(int rows, bool mtp) const override {
    return kBank + (kWidth*sizeof(float)) + kDsa*dsa_row_bytes(false)*rows +
           (mtp ? dsa_row_bytes(true)*(rows-1) : 0);
  }
  void Transfer(int rows, uint8_t* host, bool restore, bool mtp) override {
    if (!kv_slab_.Allocated()) Configure(1, false);
    auto copy = [&](void* device, size_t bytes) {
      if (restore) Buffer::Upload(device,host,bytes);
      else Buffer::Fetch(host,device,bytes);
      host += bytes;
    };
#ifdef __HIPCC__
    if (restore) {
      slot_->gdp_map.Reset();
      slot_->prior_valid = false;
      verifying_ = false;
      gdp_mapped_verify_ = false;
    } else {
      MaterializeLive(*slot_);
    }
#endif
    copy(slot_->live.Data(),kBank);
    copy(slot_->Anchor(),(kWidth*sizeof(float)));
    for (int i=0;i<kDsa+int(mtp);++i) {
      // Draft row j needs target hidden j and input j+1. The final
      // target hidden is the anchor, not a completed draft KV row.
      const int n = rows - (i==kDsa);
      if (!n) break;
#ifdef __HIPCC__
      slot_->kv[i].Transfer(n,i==kDsa,copy);
#else
      const size_t rb = dsa_row_bytes(i == kDsa);
      const bool draft = (i == kDsa);
      for (int j = 0; j < n; ++j) {
        const int sp = j + (draft ? 1 : 0);
        const int32_t phys = slot_->host_page_ids.at(size_t(sp >> 6));
        const uint32_t seg = uint32_t(phys) >> 10, loc = uint32_t(phys) & 1023;
        copy(static_cast<uint8_t*>(slot_->kv[i][seg]) + (size_t(loc) * 64 + size_t(sp & 63)) * rb, rb);
      }
#endif
    }
    if (restore) logit_rows_ = 0;
  }
  void Readout() override { Head(slot_->Anchor(),1); }
  bool HasVision() const override { return plan_.vision.loaded; }
  std::vector<float> EncodeVisionImage(const uint8_t* rgb_hwc, int height, int width) override {
#ifdef __HIPCC__
    return gpu::GpuEncodeVisionImage(plan_.vision, vision_ws_, rgb_hwc, height, width);
#else
    return CpuEncodeVisionImage(plan_.vision, rgb_hwc, height, width);
#endif
  }
  void PrefillWithOverrides(std::span<const int> ids, int pos, int logits, bool mtp,
                            std::span<const int> local_rows, std::span<const float> flat_embeds) override {
    if (local_rows.empty()) return Prefill(ids, pos, logits, mtp);
    Require(plan_.vision.loaded, "embedding overrides require a loaded vision tower");
    Require(flat_embeds.size() == local_rows.size() * size_t(kWidth), "invalid embed override size");
    const size_t n = ids.size();
    for (int row : local_rows) {
      Require(row >= 0 && size_t(row) < n, "embed override row out of range");
    }
    override_rows_ = local_rows;
    override_embeds_ = flat_embeds;
    struct Clear {
      std::span<const int>& r;
      std::span<const float>& e;
      ~Clear() { r = {}; e = {}; }
    } clear{override_rows_, override_embeds_};
    Prefill(ids, pos, logits, mtp);
  }
#ifdef __HIPCC__
  void Prefill(std::span<const int> ids, int pos, int logits, bool mtp) override {
    // Even a single appended row must use the cold prompt reduction order.
    struct PrefillScope {
      bool& flag;
      bool prev;
      bool& cap_flag;
      bool prev_cap;
      int& tap_off;
      int prev_off;
      int& final_rows;
      int prev_final;
      PrefillScope(bool& f, bool& cf, int& to, bool enable_cap, int& final_ref, int final_value)
          : flag(f), prev(f), cap_flag(cf), prev_cap(cf), tap_off(to), prev_off(to),
            final_rows(final_ref), prev_final(final_ref) {
        flag = true;
        final_rows = final_value;
        if (enable_cap) {
          cap_flag = true;
          tap_off = 0;
        }
      }
      ~PrefillScope() {
        flag = prev;
        cap_flag = prev_cap;
        tap_off = prev_off;
        final_rows = prev_final;
      }
    } scope(prefill_, dflash_capture_taps_, dflash_tap_row_offset_, dflash_gpu_ && !dflash_suppress_commit_,
            final_rows_, FinalRows(logits, mtp));
    Model::Prefill(ids,pos,logits,mtp);
    if (dflash_gpu_ && !dflash_suppress_commit_ && !ids.empty()) {
      dflash_gpu_->CommitCapturedLinear(selected_slot_, 0, int(ids.size()), pos);
    }
  }
  bool NeedsRebase() const override { return !exact_ && !reuse_reply_; }
  bool ReusesRoutedReply() const override { return !exact_ && reuse_reply_; }
  void SavePrompt() override {
    if (exact_ || reuse_reply_) return;
    MaterializeLive(*slot_);
    Buffer::Copy(PromptBank(),slot_->live.Data(),kBank);
    Buffer::Copy(PromptBank()+kBank,slot_->Anchor(),(kWidth*sizeof(float)));
  }
  void FinishTail(std::span<const int> ids, int pos, bool mtp) override {
    if (exact_ || reuse_reply_) return;
    // WMMA prefill and GEMV decode round differently. The old KV rows
    // are immutable. Recompute only committed output rows in prompt order.
    struct SuppressDump {
      bool& flag;
      bool prev;
      bool& df_flag;
      bool df_prev;
      SuppressDump(bool& f, bool& df) : flag(f), prev(f), df_flag(df), df_prev(df) {
        flag = true;
        df_flag = true;
      }
      ~SuppressDump() {
        flag = prev;
        df_flag = df_prev;
      }
    } suppress{dump_suppressed_, dflash_suppress_commit_};
    Buffer::Copy(slot_->live.Data(),PromptBank(),kBank);
    slot_->gdp_map.Reset();
    Buffer::Copy(slot_->Anchor(),PromptBank()+kBank,(kWidth*sizeof(float)));
    while (!ids.empty()) {
      const auto part = ids.first(std::min(ids.size(),size_t(PassRows())));
      Prefill(part,pos,0,mtp);
      pos += int(part.size());
      ids = ids.subspan(part.size());
    }
  }
#endif
  void Save() override {
#ifdef __HIPCC__
    verifying_ = true;
#else
    Buffer::Copy(slot_->saved.Data(),slot_->live.Data(),kBank);
#endif
  }
  void Rollback(std::span<const int> kept, int pos) override {
    Require(!kept.empty() && int(kept.size()) <= logit_rows_, "invalid verification prefix");
    logit_rows_ = int(kept.size());
#ifndef __HIPCC__
    // The CPU oracle replays the prefix. Suppress route dump so committed rows are not duplicated.
    struct SuppressDump {
      bool& flag;
      bool prev;
      explicit SuppressDump(bool& f) : flag(f), prev(f) { flag = true; }
      ~SuppressDump() { flag = prev; }
    } suppress{dump_suppressed_};
    Buffer::Copy(slot_->live.Data(),slot_->saved.Data(),kBank);
    Target(kept,pos,0);
#endif
  }
  void Synchronize() override {
#ifdef __HIPCC__
    pass_wait_.Sleep();
    HIP_OK(hipStreamSynchronize(0));
#endif
  }
  void Target(std::span<const int> tokens, int pos, int rows) override {
    if (!kv_slab_.Allocated()) Configure(1, false);
    struct RestoreDumpTokens {
      std::span<const int>& slot;
      std::span<const int> prev;
      ~RestoreDumpTokens() { slot = prev; }
    } dump_tok_guard{dump_tokens_, dump_tokens_};
    if (route_dump_.Enabled()) dump_tokens_ = tokens;
    int m = int(tokens.size());
#ifdef __HIPCC__
    if (pass_) Require(m>0 && m<=gpu::kBatchRows && rows==m,"invalid packed target");
    else
    Require(m > 0 && m <= PassRows() && pos >= 0 && pos <= cap_-m && rows >= 0 &&
            rows <= std::min(m, dflash_active_ ? dflash::kBlockRows : Workspace::kLogitRows),
            "invalid target span");
    if (m > kernels::linear::kShortPass) pass_wait_.Expect();
#else
    Require(m > 0 && m <= PassRows() && pos >= 0 && pos <= cap_-m && rows >= 0 &&
            rows <= std::min(m, dflash_active_ ? dflash::kBlockRows : Workspace::kLogitRows),
            "invalid target span");
    if (dflash_active_) {
      dflash_cpu_taps_.assign(size_t(m) * size_t(dflash_geom_.FeatureWidth()), 0.0f);
      dflash_cpu_tap_rows_ = m;
    }
#endif
#ifdef __HIPCC__
    Require(!verifying_ || pass_ || m <= (dflash_wide_verify_ ? dflash::kBlockRows : kLookupRows),
            "invalid verify span");
    gdp_mapped_verify_ = verifying_ && FuseDecode(m) && !pass_ && !dflash_wide_verify_;
    if ((!FuseDecode(m) || dflash_wide_verify_) && !pass_) MaterializeLive(*slot_);
    if (FuseDecode(m)) {
      static_assert(kPattern.starts_with("M-"));
      if (!pass_ && m>1) Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
      const int* ids=pass_ ? DevicePass()->tokens : m>1 ? a_->gpu.tokens : nullptr;
      const auto& first=plan_.layers[0].first;
      gpu::EmbedWide<<<m,256>>>(a_->streams,ids ? plan_.embedding : Embedding(tokens[0]),ids,
                               {first.read,first.norm,a_->x},m>6 ? reinterpret_cast<uint16_t*>(a_->gpu.prepared) : nullptr);
    } else if (pass_) {
      gpu::EmbedRows<<<dim3(kWidth/256,m),256>>>(a_->streams,plan_.embedding,DevicePass()->tokens,3);
    } else if (!exact_ && m>gpu::kMaxVerify) {
      Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
      gpu::EmbedRows<<<dim3(kWidth/256,m),256>>>(a_->packed_streams,plan_.embedding,a_->gpu.tokens,3);
      if (!override_rows_.empty())
        gpu::ScatterEmbedOverrides(a_->packed_streams, vision_ws_, override_rows_, override_embeds_, 3, 0, m);
    } else {
      Embed(a_->streams,tokens,3);
      if (!override_rows_.empty())
        gpu::ScatterEmbedOverrides(a_->streams, vision_ws_, override_rows_, override_embeds_, 3, 0, m);
    }
#else
    for (int r=0;r<m;++r) Ops::Embed(a_->streams + r*3*kWidth,Embedding(tokens[r]),3);
    Require(override_embeds_.size() == override_rows_.size() * size_t(kWidth), "invalid embed override size");
    for (size_t idx = 0; idx < override_rows_.size(); ++idx) {
      const int row = override_rows_[idx];
      Require(row >= 0 && row < m, "embed override row out of range");
      const float* src = override_embeds_.data() + idx * kWidth;
      for (int s = 0; s < 3; ++s) {
        float* dst = a_->streams + (size_t(row) * 3 + s) * kWidth;
        for (int c = 0; c < kWidth; ++c) dst[c] = RoundBf(src[c]);
      }
    }
#endif
    bool shortcut_panel=false;
#ifdef __HIPCC__
    auto update_fmt=kernels::native_wide::BufFormat::kFp32;
    static_assert(kPattern.ends_with("M-"));
    const int skipped=UnreadFinalRows(m);
    kernels::native_wide::HeldUpdate held{};  // Local: a layer pause can run another pass.
#endif
    for (size_t i=0;i<kPattern.size();++i) {
#ifdef NEMOCHONK_TRUNK_CAPTURE
      if (capture::Complete()) return;  // Two-sublayer pilot. No readout or commit.
#endif
      const auto& l = plan_.layers[i];
      bool input_panel=false;
#ifdef __HIPCC__
      if (skipped && i+1==kPattern.size()) {
        // The last recurrent layer left only the rows that have a reader at the front of a_->update.
        m -= skipped;
        Buffer::Copy(a_->packed_streams,a_->packed_streams+size_t(skipped)*3*kWidth,size_t(m)*3*kWidth*sizeof(uint16_t));
      }
      const int tap_slot = (dflash_gpu_ && dflash_capture_taps_) ? dflash_geom_.TapSlotForSublayer(int(i)) : -1;
      // The previous writer and both readers use the same three streams.
      // Read the shortcut before this mixer changes the streams.
      kernels::native_wide::WideOutLayout wr{};
      if (!FuseDecode(m) || (i && kPattern[i-1]!='E' && kPattern[i-1]!='-'))
        wr=Wide(a_->x,l.first,l.shortcut,m,i,tap_slot<0,update_fmt,pos,&held);
      input_panel = (wr.x == kernels::native_wide::BufFormat::kPanelRaw);
      const bool prep_panel = (wr.x == kernels::native_wide::BufFormat::kPanelPrepared);
      if (tap_slot >= 0) dflash_gpu_->CaptureTap(a_->x, m, tap_slot, dflash_tap_row_offset_);
      if (l.shortcut.read) shortcut_panel = (wr.shortcut == kernels::native_wide::BufFormat::kPanelRaw);
      if (FuseDecode(m)) {
        const auto* next=l.shortcut.read ? &plan_.layers[i+1].experts : nullptr;
        update_fmt=kernels::native_wide::BufFormat::kFp32;
        switch (kPattern[i]) {
          case 'M': DecodeGdp(l.recurrent,m,l.index,next); break;
          case '*': Attention(l.attention,m,pos,l.index,next); break;
          case '-':
            FinishDense(l.dense,m,i);
            break;
          case 'E': DecodeMixture(l.experts,m,i); break;
        }
        continue;
      }
      const bool allow_bf16 = !exact_ && !pass_ && m > gpu::kMaxVerify && LayerAblate(i).rank == 0;
      auto* fmt_out = allow_bf16 ? &update_fmt : nullptr;
      update_fmt = kernels::native_wide::BufFormat::kFp32;
#else
      Wide(a_->x,l.first,m);
      if (dflash_active_) {
        const int slot_k = dflash_geom_.TapSlotForSublayer(int(i));
        if (slot_k >= 0) {
          const int fw = dflash_geom_.FeatureWidth();
          for (int r = 0; r < m; ++r) {
            std::memcpy(dflash_cpu_taps_.data() + size_t(r) * fw + size_t(slot_k) * kWidth,
                        a_->x + size_t(r) * kWidth, kWidth * sizeof(float));
          }
        }
      }
      if (l.shortcut.read) Wide(a_->shortcut,l.shortcut,m);
#endif
      switch (kPattern[i]) {
#ifdef __HIPCC__
        case 'M': Recurrent(l.recurrent,m,l.index,input_panel,fmt_out,i+2==kPattern.size() ? skipped : 0); break;
        case '*': Attention(l.attention,m,pos,l.index,nullptr,wr,fmt_out); break;
        case '-': Dense(l.dense,m,prep_panel,fmt_out); break;
        case 'E': Mixture(l.experts,m,false,shortcut_panel,prep_panel,fmt_out); break;
#else
        case 'M': Recurrent(l.recurrent,m,l.index,input_panel); break;
        case '*': Attention(l.attention,m,pos,l.index); break;
        case '-': Dense(l.dense,m); break;
        case 'E': Mixture(l.experts,m,false,shortcut_panel); break;
#endif
      }
#ifdef __HIPCC__
      if (!exact_ && !pass_ && !verifying_ && !fork_.Branched() && m > gpu::kMaxVerify &&
          Pause().run && NemoInterleaveAfterLayer(int(i), Pause().every)) {
        RunLayerPause(m, kPattern[i] == 'E');
      }
#else
      ApplyCpuAblate(i, a_->update, m);
      Ops::Write(a_->streams,a_->update,l.write,l.retention,m,kWidth);
#endif
    }
#ifdef __HIPCC__
    if (!FuseDecode(m)) (void)Wide(a_->hidden,plan_.readout,{},m,kPattern.size(),false,update_fmt,pos,&held);
    if (skipped) {
      Buffer::Copy(a_->hidden+size_t(skipped)*kWidth,a_->hidden,size_t(m)*kWidth*sizeof(float));
      m += skipped;
    }
    if (dflash_gpu_ && dflash_capture_taps_) {
      const int final_tap = dflash_geom_.TapSlotForSublayer(int(kPattern.size()));
      if (final_tap >= 0) dflash_gpu_->CaptureTap(a_->hidden, m, final_tap, dflash_tap_row_offset_);
    }
#else
    Wide(a_->hidden,plan_.readout,m);
    if (dflash_active_) {
      const int slot_k = dflash_geom_.TapSlotForSublayer(int(kPattern.size()));
      if (slot_k >= 0) {
        const int fw = dflash_geom_.FeatureWidth();
        for (int r = 0; r < m; ++r) {
          std::memcpy(dflash_cpu_taps_.data() + size_t(r) * fw + size_t(slot_k) * kWidth,
                      a_->hidden + size_t(r) * kWidth, kWidth * sizeof(float));
        }
      }
    }
#endif
    if (rows) Head(a_->hidden + (m-rows)*kWidth,rows);
    CheckLaunch();
  }
  void Commit(std::span<const int> tokens, int pos, bool mtp) override {
    CommitPath(tokens,pos,mtp,int(tokens.size())-1);
  }
  void CommitPath(std::span<const int> tokens,int pos,bool mtp,[[maybe_unused]] int last,
                  [[maybe_unused]] TreeFork fork={}) {
#ifdef __HIPCC__
    const bool proposed = verifying_;
    if (proposed) {
      if (gdp_mapped_verify_) slot_->gdp_map.Commit(int(tokens.size()),last,fork);
      else gpu::Accept(slot_->live.Data(),slot_->saved.Data(),int(tokens.size()),last,fork);
      if (!exact_ && slot_->prior.Data()) {
        Buffer::Copy(slot_->prior.Data(),a_->logits+(tokens.size()-1)*kVocab,kVocab*sizeof(float));
        slot_->prior_valid = true;
      }
      verifying_ = false;
      gdp_mapped_verify_ = false;
    }
#endif
#ifndef __HIPCC__
    if (dflash_active_ && slot_->dflash_cpu && !tokens.empty() && dflash_cpu_tap_rows_ >= int(tokens.size())) {
      CommitNemoDFlashContext(*dflash_host_, dflash_cpu_taps_.data(), int(tokens.size()), pos, slot_->dflash_cpu.get());
    }
#endif
    if (!mtp) {
      Buffer::Copy(slot_->Anchor(),a_->hidden+(tokens.size()-1)*kWidth,(kWidth*sizeof(float)));
      return;
    }
    // Replace tentative feedback with true target states. The first prompt token has no predecessor.
#ifdef __HIPCC__
    // The first proposal already stored this token with the real anchor.
    if (proposed || !pos) Teach(tokens.subspan(1),pos,false);
    else Teach(tokens,pos-1,true);
#else
    for (int i = pos ? 0 : 1; i < int(tokens.size()); ++i) {
      const float* override_row = nullptr;
      for (size_t idx = 0; idx < override_rows_.size(); ++idx) {
        if (override_rows_[idx] == i) { override_row = override_embeds_.data() + idx * kWidth; break; }
      }
      if (override_row) {
        for (int c = 0; c < kWidth; ++c) a_->concat[c] = RoundBf(override_row[c]);
        DraftBody(i ? a_->hidden + (i-1)*kWidth : slot_->Anchor(), pos+i-1);
      } else {
        Draft(tokens[i],i ? a_->hidden + (i-1)*kWidth : slot_->Anchor(),pos+i-1);
      }
    }
#endif
    Buffer::Copy(slot_->Anchor(),a_->hidden+(tokens.size()-1)*kWidth,kWidth*sizeof(float));
    CheckLaunch();
  }
  std::vector<int> Propose(int token, int pos, int depth) override {
    Require(depth >= 1 && depth <= 3 && pos > 0 && pos <= cap_-depth, "invalid draft span");
    std::vector<int> ids(depth);
#ifdef __HIPCC__
    float minimum_lead=INFINITY;
#endif
    for (int i=0;i<depth;++i) {
#ifdef __HIPCC__
      const auto* h=i ? a_->feedback : slot_->Anchor();
      if (FuseDecode(1)) {
        gpu::DraftSource src{i ? plan_.embedding : Embedding(token),i ? a_->gpu.tokens+i-1 : nullptr,
                             nullptr,h,nullptr};
        DecodeDraft(src,1,pos+i-1,a_->feedback);
      } else {
        if (i) gpu::EmbedRows<<<dim3(kWidth/256,1),256>>>(a_->concat,plan_.embedding,a_->gpu.tokens+i-1,1);
        else Ops::Embed(a_->concat,Embedding(token),1);
        DraftBody(h,pos+i-1);
      }
      if (exact_) {
        Head(a_->feedback,1,false);
        gpu::Select(&a_->gpu,a_->logits,a_->gpu.tokens+i,slot_->race,pos+i+1);
      } else {
        DraftScores(a_->gpu.draft_logits);
        gpu::Select(&a_->gpu,a_->gpu.draft_logits,a_->gpu.tokens+i,slot_->race,pos+i+1);
        if (i+1<depth) {
          minimum_lead=std::min(DraftLead(),minimum_lead);
          if (!ExtendDraft(i,minimum_lead)) {
            ids.resize(i+1);
            break;
          }
        }
      }
#else
      Draft(token,i ? a_->feedback : slot_->Anchor(),pos+i-1);
      Head(a_->feedback,1);
      auto scores = Logits(0);
      token = int(std::max_element(scores.begin(),scores.end()) - scores.begin());
      ids[i] = token;
#endif
    }
#ifdef __HIPCC__
    Buffer::Fetch(ids.data(),a_->gpu.tokens,ids.size()*sizeof(int));
#endif
    return ids;
  }
  std::span<const float> Logits(int row) override {
    Require(row >= 0 && row < logit_rows_, "unavailable logits");
#ifdef __HIPCC__
    if (compacted_) row=published_[row];
    // Keep the full rows available for the C ABI and phase changes without
    // transferring 1 MiB per row for an ordinary greedy request.
    if (host_.empty()) {
      const int n=compacted_ ? published_[logit_rows_-1]+1 : logit_rows_;
      host_.resize(n*kVocab);
      const float* source=(compacted_ || pass_ || dflash_wide_logits_) ? Scores() : a_->logits;
      if (screened_) {
        // Neither an overflow nor an ABI read may overwrite the prior for
        // the next draft. Commit, rollback and tail replay can all reuse
        // the ordinary hidden buffer before this call.
        HIP_OK(kernels::g64::Readout(plan_.target_head,plan_.target_tail,Screen()->hidden,
                                     a_->x,n,reinterpret_cast<uint32_t*>(a_->gpu.prepared)));
        source=a_->x;
      }
      Buffer::Fetch(host_.data(),source,host_.size()*sizeof(float));
    }
#endif
    return {host_.data()+row*kVocab,kVocab};
  }
#ifdef __HIPCC__
  void DecodeBatch(std::span<const DecodeRow>, const AcceptRows&) override;
  void DecodeBatchWide(std::span<const DecodeRow>, const AcceptWideRows&) override;
  // The first draft has already stored its KV using the real anchor.
  void VerifyTree(int pos,TreeWindow window,MoeRoute route,const AcceptRows&);
  void SetRace(Race race) override { slot_->race=race; }
  const Packet* Candidates(int row) const override {
    return !exact_ && (pass_ ? selected_[row]==-2 : slot_->race.temperature>0) ? &packets_[row] : nullptr;
  }
  std::span<const int> Greedy() const override {
    return {selected_.data(),exact_ || (!pass_ && slot_->race.temperature>0) ? 0u : size_t(logit_rows_)};
  }
#endif
#ifndef __HIPCC__
  void DecodeBatchWide(std::span<const DecodeRow> rows, const AcceptWideRows& accept) override {
    if (!dflash_active_) return Model::DecodeBatchWide(rows, accept);
    int index = 0;
    for (const auto& r : rows) {
      Select(r.slot);
      std::vector<int> input{r.token};
      DFlashTreeFork fork{};
      if (!r.lookup.empty()) {
        input.insert(input.end(), r.lookup.begin(), r.lookup.end());
        Save();
      } else if (r.depth > 0 && r.pos > 0 && r.pos <= cap_ - 2) {
        const auto& g = dflash_geom_;
        const int max_d = std::min({r.depth, g.Proposals(), cap_ - r.pos - 1});
        if (max_d > 0 && r.pos <= g.max_context - g.block_size) {
          std::vector<float> embeds(size_t(g.block_size) * size_t(kWidth));
          const uint16_t* anchor_emb = Embedding(r.token);
          const uint16_t* mask_emb = Embedding(g.mask_token_id);
          for (int c = 0; c < kWidth; ++c) embeds[size_t(c)] = UnpackBf(anchor_emb[c]);
          for (int b = 1; b < g.block_size; ++b) {
            for (int c = 0; c < kWidth; ++c) {
              embeds[size_t(b) * kWidth + size_t(c)] = UnpackBf(mask_emb[c]);
            }
          }
          const std::vector<float> draft_h = DraftNemoDFlashBlock(*dflash_host_, *slot_->dflash_cpu, embeds.data(), r.pos);
          const int P = g.Proposals();
          std::vector<float> dlogits(size_t(P) * size_t(kVocab));
          Linear(dlogits.data(), draft_h.data(), plan_.head, nullptr, P, kVocab, kWidth);
          std::vector<int> cand_ids(size_t(P) * size_t(g.selector_top_k));
          std::vector<float> unary(size_t(P) * size_t(g.selector_top_k));
          DFlashTopKFromLogits(g, dlogits.data(), P, cand_ids.data(), unary.data());
          const std::vector<float> hproj = DFlashSelectorHidden(*dflash_host_, draft_h.data(), P);
          if (dflash_tree_ && max_d > 1) {
            NemoDFlashTreeOptions opts;
            opts.max_nodes = max_d;
            opts.pos = r.pos;
            const auto tree = PlanNemoDFlashTree(g, *dflash_host_, hproj.data(), cand_ids.data(), unary.data(),
                                                 r.token, opts);
            input.assign(tree.tokens.begin(), tree.tokens.begin() + tree.count);
            fork = tree.fork;
          } else {
            const std::vector<float> lattice =
                BuildDFlashLattice(*dflash_host_, hproj.data(), cand_ids.data(), unary.data(), P, r.token);
            std::vector<int> path(static_cast<size_t>(P)), linear_tokens(static_cast<size_t>(P));
            DFlashGreedyWalk(g, lattice.data(), cand_ids.data(), P, path.data(), linear_tokens.data());
            for (int d = 0; d < max_d; ++d) input.push_back(linear_tokens[size_t(d)]);
          }
          Save();
        }
      }
      auto verify = [&] {
        RouteDumpBufferScope dump_scope(*this, RouteDumpEnabled() && input.size() > 1);
        Target(input, r.pos, int(input.size()));
        const int end = accept(index++, 0, input, fork);
        Require(end >= 1 && end <= int(input.size()), "invalid DFlash2 committed window");
        const int last = end - 1;
        int8_t path_buf[dflash::kBlockRows];
        const int depth = fork.Path(last, path_buf);
        const int kept = depth + 1;
        if (dump_scope.active) {
          std::vector<int> committed_rows(static_cast<size_t>(kept));
          for (int d = 0; d <= depth; ++d) committed_rows[size_t(d)] = int(path_buf[d]);
          dump_scope.Flush(committed_rows);
        }
        std::vector<int> accepted_tokens(static_cast<size_t>(kept));
        for (int d = 0; d <= depth; ++d) accepted_tokens[size_t(d)] = input[size_t(path_buf[d])];
        if (kept < int(input.size()) || fork.Lateral(last)) {
          Rollback(accepted_tokens, r.pos);
        }
        Commit(accepted_tokens, r.pos, false);
      };
      auto run_verify = [&] {
        if (!r.route.NonNative()) verify();
        else WithRoutes({&r.route, 1}, verify);
      };
      if (RouteDumpEnabled()) {
        struct RestoreMask {
          Model& m;
          ~RestoreMask() { m.SetDumpThinkingMask(0); }
        } restore{*this};
        SetDumpThinkingMask(r.thinking ? ~uint64_t(0) : 0ull);
        run_verify();
      } else {
        run_verify();
      }
    }
  }
#endif
  int LogitRows() const { return logit_rows_; }
 private:
#ifdef __HIPCC__
  // Smaller spans keep the existing prompt and decode projections.
  bool UsePanels(int m) const { return !exact_ && m>=128; }
  // The last rows of a prompt pass whose final hidden state has a reader: the anchor of the next pass, the
  // logits and the context window of a loaded drafter. Zero means all rows: MTP feedback reads each of them.
  int FinalRows(int logits, bool mtp) const {
    if (mtp) return 0;
    const int window = dflash_gpu_ && !dflash_suppress_commit_ ? dflash_geom_.MaxLayerWindow() : 1;
    return std::max({1, logits, window});
  }
  // The leading rows of an m-row pass that need no output of the last recurrent layer and no last dense layer.
  // Whole 128-row panels keep each layout and each kernel choice, so the other rows keep their bits.
  int UnreadFinalRows(int m) const {
    constexpr int panel = 128;
    if (!prefill_ || !final_rows_ || exact_ || pass_ || verifying_ || fork_.Branched()) return 0;
    if (!UseNativeMx8(m) || !UseNativeBf16(m)) return 0;
    const int first = (m - std::max(final_rows_, panel)) / panel * panel;
    return first >= m - first ? first : 0;  // The copies to the front must not overlap.
  }
  bool FuseDecode(int m) const { return !exact_ && !prefill_ && !native_prefill_.decode && m<=gpu::kFusedRows; }
  bool NativeScopeActive() const noexcept;
  bool UseNativeMx8(int m) const noexcept;
  bool UseNativeBf16(int m) const noexcept;
  void RunNativeGdpScan(const RecurrentWeights&, kernels::GdpRows, int, int, bool);
  kernels::native_wide::WideOutLayout NativeWide(float*, WideWeights, WideWeights, int, size_t, bool, kernels::native_wide::BufFormat, int, kernels::native_wide::HeldUpdate*);
  void NativeRecurrent(const RecurrentWeights&, int, int, bool, kernels::native_wide::BufFormat* = nullptr, int = 0);
  void NativeAttention(const AttentionWeights&, int, int, int, kernels::native_wide::WideOutLayout = {}, kernels::native_wide::BufFormat* = nullptr);
  void NativeDense(const DenseWeights&, int, bool = false, uint16_t* = nullptr, bool = false, uint16_t* = nullptr, bool = false, kernels::native_wide::BufFormat* = nullptr);
  void NativeMixture(const ExpertWeights&, int, bool, bool = false, kernels::native_wide::BufFormat* = nullptr);
  void NativeHead(const float*, int, bool);
  // A shorter pass cannot amortize expanding the weights. Both paths
  // use the same ordered FP16 WMMA chain and output transform.
  bool TrunkPanels(int m) const { return !exact_ && m>=768; }
  // Prompt panels change the arithmetic above four Q8 or six low-bit rows.
  bool DecodeProjection(int m) const { return pass_ || verifying_ || FuseDecode(m); }
  gpu::FusedRoutePlan MakeFusedPlan(int m, const ExpertWeights* w = nullptr) const {
    return gpu::MakeFusedRoutePlan(m,[&](int r){ return RouteAt(r); }, w ? ThinkingBias(*w) : nullptr);
  }
  kernels::routed::Scratch RoutedScratch() const {
    constexpr int slots=sizeof(Workspace::expert_mid)/sizeof(float)/kInner;
    return {a_->gpu.tiles,a_->gpu.perm,a_->gpu.ordinal,a_->indices+slots};
  }
  // Keep the existing workspace. FP32 W1 fits half as many routes as the
  // BF16 panels. Split only expert work, never attention or recurrent state.
  void RoutedMixture(const ExpertWeights& w,int m,kernels::routed::Shared shared={}) {
    const bool panel=!exact_ && prefill_;
    constexpr int slots=sizeof(Workspace::expert_mid)/sizeof(float)/kInner;
    static_assert(kTreeMaxRows<=gpu::kBatchRows && gpu::kBatchRows*kMaxRouteK<=slots);
    static_assert(2*slots==kChunk*kTop);
    static_assert(sizeof(Workspace::indices)>=2*slots*sizeof(int) && sizeof(Workspace::weights)>=2*slots*sizeof(float));
    static_assert(sizeof(gpu::Scratch::expert_out)>=2*slots*kLatent*sizeof(float));
    const int capacity=panel ? 2*slots : slots;
    std::vector<int32_t> dumped_ids;
    const bool dump=RouteDumpActive();
    const float* alt_bias=ThinkingBias(w);
    for (int first=0;first<m;) {
      if (!panel && m>1) {
        namespace rg=kernels::routed;
        static_assert(kLatent==rg::kLatent && kInner==rg::kInner && kExperts==rg::kExperts);
        const auto plan=MakeRoutedPlan(m-first,capacity,[&](int r){return RouteAt(first+r);},alt_bias);
        // FP32 decode leaves the second half of indices free for the input row map.
        rg::Scratch scratch{a_->gpu.tiles,a_->gpu.perm,a_->gpu.ordinal,a_->indices+slots};
        HIP_OK(rg::Grouped(plan,w.table,{a_->indices,a_->weights,a_->routing+first*kExperts,w.bias},
                           a_->down+first*kLatent,a_->expert_mid,a_->gpu.expert_out,
                           a_->mixture+first*kLatent,scratch,exact_,shared));
        if (dump) {
          const size_t base=dumped_ids.size();
          dumped_ids.resize(base+size_t(plan.Slots()));
          Buffer::Fetch(dumped_ids.data()+base,a_->indices,size_t(plan.Slots())*sizeof(int32_t));
        }
        first+=plan.rows;
        continue;
      }
      const auto route=RouteAt(first);
      const int k=route.top_k;
      const int rows=RouteRows(first,m-first,capacity);
      const float* bptr=(route.bias && alt_bias) ? alt_bias : w.bias;
      float* down=a_->down+first*kLatent;
      Ops::Route(a_->indices,a_->weights,a_->routing+first*kExperts,bptr,rows,route);
      HIP_OK(hipGetLastError());
      if (dump) {
        const size_t base=dumped_ids.size();
        dumped_ids.resize(base+size_t(rows)*size_t(k));
        Buffer::Fetch(dumped_ids.data()+base,a_->indices,size_t(rows)*size_t(k)*sizeof(int32_t));
      }
      HIP_OK(kernels::PrepareInput(down,down,rows*kLatent,true,nullptr));
      auto* out=a_->gpu.expert_out;
      if (panel) gpu::PanelExperts(&a_->gpu,w.table,a_->indices,down,a_->expert_mid,out,rows*k,k);
      else if (exact_) gpu::DynamicDecode<1,false>(w.table,a_->indices,down,a_->expert_mid,out,rows*k,k);
      else gpu::DynamicDecode<2,true>(w.table,a_->indices,down,a_->expert_mid,out,rows*k,k);
      Ops::Mix(a_->mixture+first*kLatent,out,a_->weights,kLatent,rows,k);
      first+=rows;
    }
    if (dump) DumpHostIndices(w.moe_index,m,dumped_ids);
    Norm(a_->mixture,a_->mixture,w.norm,m,kLatent);
  }

  void MaterializeLive(SlotState& s) {
    if (s.gdp_map.Canonical()) return;
    gpu::Materialize(s.live.Data(), s.saved.Data(), s.gdp_map);
    s.gdp_map.Reset();
  }
  void FinishDense(const DenseWeights&,int,size_t);
  void DecodeGdp(const RecurrentWeights&,int,int,const ExpertWeights*);
  template<int Bits=5,bool Draft=false> void DecodeMixture(const ExpertWeights&,int,size_t layer=0);
  void DecodeDraft(gpu::DraftSource,int,int,float*);
  kernels::g64::Matrix DraftHeadMatrix() const {
    return {Screen()->codes,Screen()->scales,32768,kWidth,false,4};
  }
  kernels::g64::Matrix ScreenFullMatrix() const {
    return {Screen()->codes,Screen()->scales,kVocab,kWidth,false,4};
  }
  void DraftScores(float* logits,int rows=1,const float* h=nullptr) {
    const float* hidden=h ? h : a_->feedback;
    const auto head=DraftHeadMatrix();
    HIP_OK(kernels::g64::Draft(head,hidden,logits,rows,kVocab));
    // Rollback truncates logit_rows_ to the accepted prefix. Never rank
    // tail tokens with a rejected row or advance the target sampler.
    const float* prior = nullptr;
    if (slot_->prior.Data()) {
      Require(slot_->prior_valid,"proposal needs a target row");
      prior = reinterpret_cast<const float*>(slot_->prior.Data());
    } else {
      Require(logit_rows_>0,"proposal needs a target row");
      prior = a_->logits+(compacted_ ? 0 : logit_rows_-1)*kVocab;
    }
    HIP_OK(kernels::g64::DraftScreenBands(ScreenFullMatrix(),hidden,logits,prior,head.n,rows,true));
  }
  void BatchHead(const float*,int);
  kernels::screen::Table* Screen() const {
    return reinterpret_cast<kernels::screen::Table*>(screen_.Data());
  }
  // The draft needs a score in every band, even if the target sampler
  // excludes the entire band. Store coarse scores as the draft prior and
  // put only exact scores in the selection buffer. Never expose either
  // through Logits(). An ineligible row sends the whole batch to Readout.
  const float* TargetScores(const float* h,float* prior,int rows) {
    static_assert(sizeof(a_->x)>=kernels::screen::max_rows*kVocab*sizeof(float));
    double margin=0;
    screened_=rows<=kernels::screen::max_rows;
    for (int i=0;i<rows && screened_;++i) {
      const auto& race=pass_ ? pass_->races[i] : slot_->race;
      screened_=race.screen && race.margin>=-6 && race.margin<=0;
      margin=std::min(margin,race.margin);
    }
    if (!screened_) {
      HIP_OK(kernels::g64::Readout(plan_.target_head,plan_.target_tail,h,prior,rows,
                                   reinterpret_cast<uint32_t*>(a_->gpu.prepared)));
      return prior;
    }
    HIP_OK(kernels::screen::Project(plan_.target_head,plan_.target_tail,Screen(),h,prior,a_->x,rows,margin));
    return a_->x;
  }
  void ProposeBatch(std::span<const DecodeRow>,gpu::Windows&);
  void DraftRows(const gpu::Pass&,int);
  void CommitBatch(std::span<const DecodeRow>,const gpu::Windows&);
  void TeachBatch(std::span<const DecodeRow>,const gpu::Windows&);
  void RunRecurrent(kernels::GdpRows,kernels::GdpWeights,int);
  // One score per block is enough to detect a close race across blocks.
  // A tie within a block can only add verification work. It cannot change
  // the target decision. For sampled drafts these are the perturbed scores.
  float DraftLead() const {
    std::array<float,gpu::kCandidates> scores;
    Buffer::Fetch(scores.data(),a_->gpu.maxima,sizeof(scores));
    return ScoreLead(scores.data());
  }
  static float ScoreLead(const float* maxima) {
    std::span<const float> scores(maxima,gpu::kCandidates);
    float best=-INFINITY, second=-INFINITY;
    for (float value:scores) {
      if (value>best) { second=best; best=value; }
      else if (value>second) second=value;
    }
    return best-second;
  }
  uint8_t* PromptBank() {
    // Another slot can prefill before this one finishes decoding.
    if (slot_->prompt.Data()) return slot_->prompt.Data();
    // The packed decode rows use only the front of the prompt workspace.
    constexpr size_t offset = sizeof(a_->expert_mid)-kBank-(kWidth*sizeof(float));
    static_assert(offset >= gpu::kBatchRows*kMaxRouteK*kInner*sizeof(float));
    return reinterpret_cast<uint8_t*>(a_->expert_mid)+offset;
  }
  // Stash live prefill state in the untouched middle of a_->expert_mid while decoders step.
  // Offset 64 MiB clears both DecodeBatch (<=16 MiB) and a 512-row FinishTail (<=40 MiB).
  void RunLayerPause(int m, bool save_routed) {
    constexpr size_t kStashOffset = size_t(64) << 20;
    constexpr size_t kPromptTail = kBank + kWidth * sizeof(float);
    constexpr size_t kMaxSaved =
        size_t(kChunk) * (3 * size_t(kWidth) * sizeof(uint16_t) + 2 * size_t(kWidth) * sizeof(float));
    static_assert(kStashOffset >= size_t(gpu::kBatchRows) * kMaxRouteK * kInner * sizeof(float));
    static_assert(kStashOffset >= size_t(kMaxSlots) * kVocab * sizeof(float));
    static_assert(kStashOffset >= size_t(512) * kTop * kInner / 2 * sizeof(float));
    static_assert(kStashOffset >= size_t(512) * kernels::kGdpInput * sizeof(float));
    static_assert(kStashOffset >= size_t(512) * kDenseWidth * sizeof(float));
    static_assert(kStashOffset + kMaxSaved + kPromptTail <= sizeof(a_->expert_mid));

    const size_t streams_bytes = size_t(m) * 3 * kWidth * sizeof(uint16_t);
    const size_t update_bytes = size_t(m) * kWidth * sizeof(float);
    const size_t routed_bytes = save_routed ? update_bytes : 0;
    uint8_t* stash = reinterpret_cast<uint8_t*>(a_->expert_mid) + kStashOffset;
    Buffer::Copy(stash, a_->packed_streams, streams_bytes);
    Buffer::Copy(stash + streams_bytes, a_->update, update_bytes);
    if (save_routed) Buffer::Copy(stash + streams_bytes + update_bytes, a_->routed, routed_bytes);

    struct PauseGuard {
      Network& net;
      SlotState* slot;
      int selected_slot;
      bool prefill;
      std::span<const MoeRoute> routes;
      LayerPause pause;
      std::span<const int> ov_rows;
      std::span<const float> ov_embeds;
      std::span<const int> dump_tokens;
      uint64_t dump_thinking_mask;
      std::vector<uint16_t> dump_batch_slots;
      bool dump_buffering;
      bool dump_suppressed;
      std::vector<RouteDumpRecord> dump_buffer;
      bool df_cap;
      int df_tap_off;
      bool df_wide;
      DFlashTreeFork df_fork;
      bool df_wide_logits;
      ~PauseGuard() {
        net.slot_ = slot;
        net.selected_slot_ = selected_slot;
        net.prefill_ = prefill;
        net.SetActiveRoutes(routes);
        net.RestorePause(std::move(pause));
        net.override_rows_ = ov_rows;
        net.override_embeds_ = ov_embeds;
        net.dump_tokens_ = dump_tokens;
        net.dump_thinking_mask_ = dump_thinking_mask;
        net.dump_batch_slots_ = std::move(dump_batch_slots);
        net.dump_buffering_ = dump_buffering;
        net.dump_suppressed_ = dump_suppressed;
        net.dump_buffer_ = std::move(dump_buffer);
        net.dflash_capture_taps_ = df_cap;
        net.dflash_tap_row_offset_ = df_tap_off;
        net.dflash_wide_verify_ = df_wide;
        net.dflash_wide_fork_ = df_fork;
        net.dflash_wide_logits_ = df_wide_logits;
      }
    } guard{*this, slot_, selected_slot_, prefill_, ActiveRoutes(), Pause(), override_rows_, override_embeds_,
            dump_tokens_, dump_thinking_mask_, std::move(dump_batch_slots_), dump_buffering_, dump_suppressed_,
            std::move(dump_buffer_), dflash_capture_taps_, dflash_tap_row_offset_, dflash_wide_verify_,
            dflash_wide_fork_, dflash_wide_logits_};

    prefill_ = false;
    SetActiveRoutes({});
    ClearPause();
    override_rows_ = {};
    override_embeds_ = {};
    dump_tokens_ = {};
    dump_thinking_mask_ = 0;
    dump_batch_slots_.clear();
    dump_buffering_ = false;
    dump_suppressed_ = false;
    dump_buffer_.clear();
    dflash_capture_taps_ = false;
    dflash_tap_row_offset_ = 0;
    dflash_wide_verify_ = false;
    dflash_wide_fork_ = {};
    dflash_wide_logits_ = false;
    guard.pause.run();

    Buffer::Copy(a_->packed_streams, stash, streams_bytes);
    Buffer::Copy(a_->update, stash + streams_bytes, update_bytes);
    if (save_routed) Buffer::Copy(a_->routed, stash + streams_bytes + update_bytes, routed_bytes);
  }
#endif
  static void CheckLaunch() {
#ifdef __HIPCC__
    HIP_OK(hipGetLastError());
#endif
  }
  const uint16_t* Embedding(int token) const {
    Require(token >= 0 && token < kVocab, "invalid input token");
    return plan_.embedding + size_t(token)*kWidth;
  }
  void Head(const float* h, int m, bool fetch=true) {
#ifdef __HIPCC__
    pass_wait_.Sleep();
    if (pass_) {
      dflash_wide_logits_ = false;
      return BatchHead(h,m);
    }
    compacted_=false;
    if (m > Workspace::kLogitRows || dflash_wide_verify_) {
      dflash_wide_logits_ = true;
      host_.clear();
      logit_rows_ = m;
      if (exact_) {
        gpu::ExactHead(plan_.head, h, Scores(), m);
        if (!fetch) return;
        host_.resize(size_t(m) * size_t(kVocab));
        Buffer::Fetch(host_.data(), Scores(), host_.size() * sizeof(float));
        return;
      }
      screened_ = false;
      HIP_OK(kernels::g64::Readout(plan_.target_head, plan_.target_tail, h, Scores(), m,
                                   reinterpret_cast<uint32_t*>(a_->gpu.prepared)));
      gpu::SelectTarget(&a_->gpu, Scores(), m, selected_.data(), packets_.data(), slot_->race);
      return;
    }
    dflash_wide_logits_ = false;
    if (!exact_ && native_prefill_.decode && plan_.head.words) return NativeHead(h, m, fetch);
    if (!exact_) {
      const auto* scores=TargetScores(h,a_->logits,m);
      gpu::SelectTarget(&a_->gpu,scores,m,selected_.data(),packets_.data(),slot_->race);
      if (!verifying_ && slot_->prior.Data()) {
        Buffer::Copy(slot_->prior.Data(),a_->logits+(m-1)*kVocab,kVocab*sizeof(float));
        slot_->prior_valid = true;
      }
      host_.clear();
      logit_rows_=m;
      return;
    }
    HIP_OK(kernels::huffman::Project(plan_.head,h,a_->logits,m,nullptr));
    if (!fetch) return;
#else
    host_.resize(size_t(m) * size_t(kVocab));
    Linear(host_.data(),h,plan_.head,nullptr,m,kVocab,kWidth);
    if (m <= Workspace::kLogitRows) {
      std::memcpy(a_->logits, host_.data(), host_.size() * sizeof(float));
    }
    logit_rows_ = m;
    return;
#endif
    host_.resize(m*kVocab);
    Buffer::Fetch(host_.data(),a_->logits,host_.size()*sizeof(float));
    logit_rows_ = m;
  }
  void Bf(float* y, const float* x, Plain w, int m, int n, int k=kWidth, bool round=true) {
#ifdef __HIPCC__
    if (w.sidecar && TrunkPanels(m)) {
      HIP_OK(kernels::g64::ProjectTrunk(*w.sidecar,x,y,m,reinterpret_cast<uint16_t*>(a_->gpu.prepared),Tiles(),n));
      return;
    }
    if (w.sidecar) return sidecar_.Run([&](hipStream_t stream) {
      trunk::Project(*w.sidecar,x,y,m,0,nullptr,nullptr,DecodeProjection(m),stream);
    });
    if (!exact_) {
      if (round && UsePanels(m) && k==1536 && w.q8.bits!=8) {
        auto* packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
        HIP_OK(kernels::g64::ProjectPanel(w.q8,x,y,m,packed,Tiles()));
      } else if (round) HIP_OK(kernels::g64::Project<true>(w.q8,x,y,m,prefill_,DecodeProjection(m)));
      else HIP_OK(kernels::g64::Project<false>(w.q8,x,y,m,prefill_,DecodeProjection(m)));
      return;
    }
    gpu::ProjectLossless(&a_->gpu,w.lossless,x,y,m,n,k);
#else
    Linear(y,x,w,nullptr,m,n,k);
#endif
    if (round) Ops::Round(y,m*n);
  }
  const float* Prepare(const float* x, int count) {
#ifdef __HIPCC__
    HIP_OK(kernels::PrepareInput(x,a_->gpu.prepared,count,!w_.RawBf16(),nullptr));
    return a_->gpu.prepared;
#else
    return x;
#endif
  }
  void Mx(float* y, const float* prepared, Scaled w, int m) {
#ifdef __HIPCC__
    if (w.raw) {
      HIP_OK(kernels::DenseDecode(w.raw,prepared,y,m,w.n,w.k,w.n,nullptr));
      Ops::Round(y,m*w.n);
      return;
    }
    if (w.sidecar) return sidecar_.Run([&](hipStream_t stream) {
      trunk::Project(*w.sidecar,prepared,y,m,0,nullptr,nullptr,DecodeProjection(m),stream);
    });
    if (exact_) HIP_OK(kernels::Mx8Project<true>(w.mx,prepared,y,m,w.n,true,nullptr));
    else if (UsePanels(m) && w.q8.bits==6 && w.n>=kWidth) {
      // The Q and O projections fit alongside a second, transposed input.
      // Keep the original input intact for K and V.
      auto* packed=Tiles()+size_t(w.n)*w.q8.k;
      HIP_OK(kernels::g64::ProjectPanel(w.q8,prepared,y,m,packed,Tiles()));
    } else HIP_OK(kernels::g64::Project<true>(w.q8,prepared,y,m,prefill_,DecodeProjection(m)));
#else
    Linear(y,prepared,w.weight,w.scales,m,w.n,w.k);
    Ops::Round(y,m*w.n);
#endif
  }
  void Norm(float* y, const float* x, BfWeight weight, int m, int width=kWidth, BfWeight bias=nullptr) {
    Ops::Norm(y,x,weight,bias,m,width,!bias);
  }
#ifdef __HIPCC__
  // Return output buffer formats explicitly so each consumer reads the exact layout produced.
  kernels::native_wide::WideOutLayout Wide(float* y, WideWeights r, WideWeights shortcut, int m, size_t i,
      bool allow_panel, kernels::native_wide::BufFormat update_fmt, int pos, kernels::native_wide::HeldUpdate* held) {
    return NativeWide(y, r, shortcut, m, i, allow_panel, update_fmt, pos, held);
  }
#else
  void Wide(float* y, WideWeights r, int m) {
    Ops::Read(y,a_->streams,r.read,m,kWidth);
    Ops::Norm(y,y,r.norm,nullptr,m,kWidth);
  }
#endif
  void Recurrent(const RecurrentWeights& w, int m, int layer, [[maybe_unused]] bool input_panel
#ifdef __HIPCC__
                 , kernels::native_wide::BufFormat* out_fmt = nullptr, int skipped = 0
#endif
  ) {
#ifdef __HIPCC__
    if (UseNativeBf16(m)) return NativeRecurrent(w, m, layer, input_panel, out_fmt, skipped);
    kernels::GdpRows io{};
    const bool compact=(w.sidecar.q ? TrunkPanels(m) : UsePanels(m)) && layer && !pass_ && !verifying_ &&
                       !fork_.Branched() && m%kernels::gdp_detail::kScanTile==0;
    if (w.sidecar.q && TrunkPanels(m)) {
      auto* packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      if (input_panel) {
        const auto* input=reinterpret_cast<const uint16_t*>(a_->x);
        w.sidecar.Panels(input,a_->expert_mid,m,compact,packed,Tiles());
        HIP_OK(kernels::g64::ProjectLogits(w.logits,input,a_->routing,m));
      } else {
        w.sidecar.Panels(a_->x,a_->expert_mid,m,compact,packed,Tiles());
        HIP_OK(kernels::g64::Project<true>(w.logits,a_->x,a_->routing,m,prefill_,DecodeProjection(m)));
      }
      io={a_->expert_mid,a_->routing,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,kernels::kGdpOutput,true};
    } else if (w.sidecar.q) {
      sidecar_.Run([&](hipStream_t stream) {
        w.sidecar.ProjectInto(a_->x,a_->expert_mid,m,DecodeProjection(m),stream);
      },[&] {
        HIP_OK(kernels::g64::Project<true>(w.logits,a_->x,a_->routing,m,prefill_,DecodeProjection(m)));
      });
      io={a_->expert_mid,a_->routing,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,kernels::kGdpOutput,true};
    } else if (UsePanels(m)) {
      // A partial scan tile needs the FP32 continuation in LaunchGdpParallel.
      auto* packed=reinterpret_cast<uint16_t*>(input_panel ? a_->x : a_->gpu.prepared);
      if (!input_panel) HIP_OK(kernels::g64::PackInput<kWidth>(a_->x,packed,m));
      if (compact) {
        auto* projected=reinterpret_cast<uint16_t*>(a_->expert_mid);
        HIP_OK(kernels::g64::ProjectGdpTiles(w.input,packed,projected,m,Tiles(),m<=2048));
      } else HIP_OK(kernels::g64::ProjectTiles<true>(w.input,packed,a_->expert_mid,m,Tiles()));
      HIP_OK(kernels::g64::ProjectLogits(w.logits,packed,a_->routing,m));
      io={a_->expert_mid,a_->routing,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,kernels::kGdpOutput,true};
    } else if (exact_) {
#ifdef NEMOCHONK_TRUNK_CAPTURE
      capture::Input(a_->x,m,kWidth);
#endif
      gpu::ProjectLossless(&a_->gpu,w.q,a_->x,a_->q,m,kWidth);
      gpu::ProjectLossless(&a_->gpu,w.k,a_->x,a_->k,m,9216);
      gpu::ProjectLossless(&a_->gpu,w.v,a_->x,a_->v,m,4608);
      gpu::ProjectLossless(&a_->gpu,w.gate,a_->x,a_->gate,m,1536);
      gpu::ProjectLossless(&a_->gpu,w.decay,a_->x,a_->decay,m,24);
      gpu::ProjectLossless(&a_->gpu,w.beta,a_->x,a_->beta,m,72);
      io={a_->q,a_->decay,a_->heads,kWidth,24,1536,true,a_->k,a_->v,a_->gate,a_->beta};
    } else {
      // GDP and MoE run on separate layers. Reuse the two expert buffers
      // for the contiguous Q/K/V/gate and decay/beta projections.
      static_assert(kTop*kInner/2>=kernels::kGdpInput && kExperts>=kernels::kGdpLogits);
      if (DecodeProjection(m) && m>6)
        HIP_OK(kernels::g64::ProjectBf(w.input,a_->x,a_->expert_mid,m,reinterpret_cast<uint32_t*>(a_->gpu.prepared),true));
      else HIP_OK(kernels::g64::Project<true>(w.input,a_->x,a_->expert_mid,m,prefill_,DecodeProjection(m)));
      HIP_OK(kernels::g64::Project<true>(w.logits,a_->x,a_->routing,m,prefill_,DecodeProjection(m)));
      io={a_->expert_mid,a_->routing,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,kernels::kGdpOutput,true};
    }
    const auto state = gpu::State(slot_->live.Data(),layer,false);
    if (pass_) RunRecurrent(io,w.params,layer);
    else if (dflash_wide_verify_) {
      dflash2_gpu::LaunchWideGdpScan(m, w.params, io, reinterpret_cast<float*>(slot_->live.Data()),
                                     dflash_gpu_->WideGdpSaved(), layer, dflash_wide_fork_, nullptr);
    } else if (fork_.Branched()) {
      const auto saved=gpu::State(slot_->saved.Data(),layer,true);
      kernels::gdp_detail::scan<512,true,false,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,state,saved,nullptr,0,fork_);
      CheckLaunch();
    } else if (verifying_)
      HIP_OK(kernels::LaunchGdpDecode(nullptr,m,w.params,io,state,gpu::State(slot_->saved.Data(),layer,true)));
    else if (compact) HIP_OK(kernels::LaunchGdpParallel<true>(nullptr,m,w.params,io,state));
    else if (!exact_ && m>=kernels::gdp_detail::kScanTile) HIP_OK(kernels::LaunchGdpParallel(nullptr,m,w.params,io,state));
    else HIP_OK(kernels::LaunchGdpPrefill(nullptr,m,w.params,io,state));
#else
    Bf(a_->q,a_->x,w.q,m,3072);
    Bf(a_->k,a_->x,w.k,m,9216);
    Bf(a_->v,a_->x,w.v,m,4608);
    Bf(a_->gate,a_->x,w.gate,m,1536);
    Bf(a_->decay,a_->x,w.decay,m,24);
    Bf(a_->beta,a_->x,w.beta,m,72);
    for (int i=0;i<m;++i)
      Gdp(a_->heads+i*1536,a_->q+i*3072,a_->k+i*9216,a_->v+i*4608,a_->gate+i*1536,
          a_->decay+i*24,a_->beta+i*72,w.qc,w.kc,w.vc,w.log,w.bias,w.norm,
          slot_->live.Data()+layer*gdp_state_bytes(),nullptr);
#endif
#ifdef NEMOCHONK_TRUNK_CAPTURE
    capture::Input(a_->heads,m,1536);
#endif
    Bf(a_->update,a_->heads,w.out,m,kWidth,1536);
  }
  void Keys(const AttentionWeights& w, const float* prepared, int m) {
    Mx(a_->k,prepared,w.k,m);
    Mx(a_->v,prepared,w.v,m);
    Bf(a_->ik,a_->x,w.ik,m,128);
    Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
  }
  void Attention(const AttentionWeights& w, int m, int pos, int layer,
                 [[maybe_unused]] const ExpertWeights* next=nullptr
#ifdef __HIPCC__
                 , kernels::native_wide::WideOutLayout wide_out = {}, kernels::native_wide::BufFormat* out_fmt = nullptr
#endif
  ) {
#ifdef __HIPCC__
    if (!next && (UseNativeMx8(m) || UseNativeBf16(m))) return NativeAttention(w, m, pos, layer, wide_out, out_fmt);
    if (next) {
      const bool draft=layer==kDsa;
      const bool routed=!draft && DynamicRouted(m);
      gpu::InputGrid grid{a_->gpu.prepared,a_->x,a_->shortcut,{w.q.q8,a_->q},{w.k.q8,a_->k},
                          {w.v.q8,a_->v},{w.ik.q8,a_->ik},{next->gate.q8,a_->routing},{next->down.q8,a_->down}};
      auto project=[&] {
        if (draft) gpu::ProjectInput<4,4>(grid,m);
        else gpu::ProjectInput<6,8>(grid,m);
      };
      if (w.q.sidecar) {
        // The attention scratch aliases prepared. Join before either attention path.
        sidecar_.Run([&](hipStream_t stream) {
          trunk::Project(*w.q.sidecar,a_->gpu.prepared,a_->q,m,4096,a_->k,a_->v,true,stream);
        },project);
      } else project();
      const int context=pass_ ? pass_->attention[layer].context : pos+m;
      if (context<=kernels::kDsaTopK && !(dflash_wide_verify_ && dflash_wide_fork_.Branched())) {
        gpu::CacheRows cache{slot_->kv[layer].Row(pos),pass_ ? DevicePass()->attention[layer].rows : nullptr};
        auto attend=[&]<bool Draft>() {
          if constexpr (!Draft) {
            if (routed) {
              const auto plan=MakeFusedPlan(m,next);
              const auto scratch=RoutedScratch();
              const gpu::DynamicRouting route{plan,{a_->indices,a_->weights,a_->routing,next->bias},
                                              scratch.slot_row,a_->down};
              gpu::DecodeAttention<false,gpu::DynamicRouting>(&a_->gpu.attention,cache,a_->q,a_->k,a_->v,
                  {nullptr,a_->ik,w.k_norm,w.k_bias,128,false},a_->heads,m,context,route,fork_);
              const gpu::Projection wo=w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8,a_->update};
              sidecar_.WithProjection(w.out.sidecar,a_->heads,a_->update,m,[&] {
                gpu::ProjectRoutedW1<6>(next->table,a_->indices,scratch,plan.Slots(),
                                        a_->down,a_->expert_mid,wo,a_->heads,m);
              });
              return;
            }
          }
          const gpu::Routing route{{a_->indices,a_->weights,a_->routing,UniformBiasPtr(*next,m,Draft)},a_->down};
          gpu::DecodeAttention<Draft>(&a_->gpu.attention,cache,a_->q,a_->k,a_->v,
              {nullptr,a_->ik,w.k_norm,w.k_bias,128,false},a_->heads,m,context,route,Draft ? draft_fork_ : fork_);
          sidecar_.WithProjection(w.out.sidecar,a_->heads,a_->update,m,[&] {
            gpu::ProjectExperts<Draft ? 4 : 6,false>({next->table,a_->indices,a_->down,a_->expert_mid,&a_->gpu},
                                                     {w.out.q8,a_->update},a_->heads,m);
          });
        };
        if (draft) attend.template operator()<true>();
        else attend.template operator()<false>();
        return;
      }
      Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
      if (routed) {
        const auto plan=MakeFusedPlan(m,next);
        kernels::routed::Route<<<m,kExperts>>>(plan,{a_->indices,a_->weights,a_->routing,next->bias},
                                               RoutedScratch().slot_row,a_->down);
        HIP_OK(hipGetLastError());
      } else gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,UniformBiasPtr(*next,m,draft),a_->down,m);
    } else
#endif
    {
      const auto* prepared = Prepare(a_->x,m*kWidth);
#ifdef NEMOCHONK_TRUNK_CAPTURE
      capture::Input(prepared,m,kWidth);
#endif
#ifdef __HIPCC__
      if (!w.q.sidecar && UsePanels(m) && w.q.q8.bits==6 && w.k.q8.bits==6 && w.v.q8.bits==6) {
        namespace g=kernels::g64;
        constexpr size_t query=size_t(4096)*kWidth, narrow=size_t(256)*kWidth;
        auto* tile=Tiles(), *packed=tile+query+2*narrow;
        HIP_OK(g::PackInput<kWidth>(prepared,packed,m));
        HIP_OK(g::Expand(w.q.q8,tile));
        HIP_OK(g::Expand(w.k.q8,tile+query));
        HIP_OK(g::Expand(w.v.q8,tile+query+narrow));
        HIP_OK(g::MultiplyAttention(packed,tile,a_->q,a_->k,a_->v,m));
        Bf(a_->ik,a_->x,w.ik,m,128);
        Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
      } else if (w.q.sidecar && TrunkPanels(m)) {
        auto* packed=Tiles()+size_t(4608)*kWidth;
        HIP_OK(kernels::g64::ProjectTrunk(*w.q.sidecar,prepared,a_->q,m,packed,Tiles(),4096,a_->k,a_->v));
        Bf(a_->ik,a_->x,w.ik,m,128);
        Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
      } else if (w.q.sidecar) {
        sidecar_.Run([&](hipStream_t stream) {
          trunk::Project(*w.q.sidecar,prepared,a_->q,m,4096,a_->k,a_->v,DecodeProjection(m),stream);
        },[&] { Bf(a_->ik,a_->x,w.ik,m,128); });
        Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
      } else
#endif
      {
        Mx(a_->q,prepared,w.q,m);
        Keys(w,prepared,m);
      }
    }
    // Before eviction, every visible position participates. Store index
    // keys for later queries, but omit queries and scores that cannot filter.
    int context=pos+m;
#ifdef __HIPCC__
    if (pass_) context=pass_->attention[layer].context;
#endif
    if (context>dsa_detail::topk) {
      Norm(a_->temp,a_->x,w.q_norm,m,kWidth,w.q_bias);
      Mx(a_->iq,Prepare(a_->temp,m*kWidth),w.iq,m);
      Bf(a_->iw,a_->x,w.iw,m,4);
    }
#ifdef __HIPCC__
    if (pass_) gpu::AttendBatch(pass_->attention[layer],&a_->gpu.attention,a_->q,a_->k,a_->v,a_->iq,a_->ik,
                               a_->iw,a_->heads,layer==kDsa,DevicePass()->attention[layer].rows);
    else if (dflash_wide_verify_ && dflash_wide_fork_.Branched()) AttendWideTree16(layer, pos, m);
    else slot_->kv[layer].Attend(&a_->gpu.attention,a_->q,a_->k,a_->v,a_->iq,a_->ik,a_->iw,a_->heads,
                                  pos,m,layer==kDsa,exact_,prefill_,Tiles(),layer==kDsa ? draft_fork_ : fork_);
#else
    for (int i=0;i<m;++i)
      Dsa(a_->heads+i*4096,a_->q+i*4096,a_->k+i*256,a_->v+i*256,a_->iq+i*512,
          a_->ik+i*128,a_->iw+i*4,nullptr,scratch_.Data(),pos+i,layer==kDsa,
          slot_->host_page_ids.data(),slot_->kv[layer]);
#endif
#ifdef __HIPCC__
    if (!next && !exact_ && pass_ && m>=8 && w.out.q8.bits==6) {
      HIP_OK((kernels::g64::PreparedBatch<6,false>(w.out.q8,a_->heads,a_->update,m,a_->gpu.prepared)));
      return;
    }
    if (w.out.sidecar && TrunkPanels(m)) {
      auto* packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      HIP_OK(kernels::g64::ProjectTrunk<true>(*w.out.sidecar,a_->heads,a_->update,m,packed,Tiles(),kWidth));
      return;
    }
#endif
    const auto* input=Prepare(a_->heads,m*4096);
#ifdef __HIPCC__
    if (next) {
      if (layer!=kDsa && DynamicRouted(m)) {
        const auto plan=MakeFusedPlan(m);
        const gpu::Projection wo=w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8,a_->update};
        return sidecar_.WithProjection(w.out.sidecar,input,a_->update,m,[&] {
          gpu::ProjectRoutedW1<6>(next->table,a_->indices,RoutedScratch(),plan.Slots(),
                                  a_->down,a_->expert_mid,wo,input,m);
        });
      }
      const gpu::ExpertGrid grid{next->table,a_->indices,a_->down,a_->expert_mid,&a_->gpu};
      return sidecar_.WithProjection(w.out.sidecar,input,a_->update,m,[&] {
        if (layer==kDsa) return gpu::ProjectExperts<4,false>(grid,{w.out.q8,a_->update},input,m);
        return gpu::ProjectExperts<6,false>(grid,{w.out.q8,a_->update},input,m);
      });
    }
#endif
#ifdef NEMOCHONK_TRUNK_CAPTURE
    capture::Input(input,m,4096);
#endif
    Mx(a_->update,input,w.out,m);
  }
  void Dense(const DenseWeights& w, int m
#ifdef __HIPCC__
             , bool input_panel = false, kernels::native_wide::BufFormat* out_fmt = nullptr
#endif
  ) {
#ifdef __HIPCC__
    if (UseNativeMx8(m)) return NativeDense(w, m, false, nullptr, false, nullptr, input_panel, out_fmt);
    if (!exact_ && pass_ && m>=8 && w.w1.q8.bits==5 && w.w2.q8.bits==5) {
      // The shared W1 at eight rows still fits the two-column path better.
      if (m==8 && w.w1.n==kInner) Mx(a_->mid,Prepare(a_->x,m*kWidth),w.w1,m);
      else HIP_OK((kernels::g64::PreparedBatch<5,false>(w.w1.q8,a_->x,a_->mid,m,a_->gpu.prepared)));
      HIP_OK((kernels::g64::PreparedBatch<5,true>(w.w2.q8,a_->mid,a_->update,m,a_->gpu.prepared)));
      return;
    }
    if (w.w1.sidecar && w.w2.sidecar && TrunkPanels(m)) {
      // Keep the BF16 W1 boundary but fold MX preparation and the dense
      // activation into the input transforms. Neither pass needs an FP32 copy.
      auto* packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      auto* mid=reinterpret_cast<uint16_t*>(a_->mid);
      HIP_OK(kernels::g64::ProjectTrunk<true>(*w.w1.sidecar,a_->x,mid,m,packed,Tiles(),w.w1.n));
      HIP_OK(kernels::g64::ProjectTrunk<true>(*w.w2.sidecar,mid,a_->update,m,packed,Tiles(),kWidth,
                                                 nullptr,nullptr,a_->gpu.dense_activation));
      return;
    }
    if (!w.w1.sidecar && !w.w2.sidecar && UsePanels(m)) {
      auto* packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      if (w.w1.q8.bits==5 && w.w2.q8.bits==5) {
        auto* mid=reinterpret_cast<uint16_t*>(a_->mid);
        HIP_OK(kernels::g64::ProjectDensePair(w.w1.q8,w.w2.q8,a_->x,a_->update,m,packed,mid,Tiles(),
                                             a_->gpu.dense_activation));
        return;
      }
      HIP_OK(kernels::g64::ProjectPanel<true>(w.w1.q8,a_->x,a_->mid,m,packed,Tiles()));
      HIP_OK((kernels::g64::ProjectPanel<true,true>(w.w2.q8,a_->mid,a_->update,m,packed,Tiles())));
      return;
    }
#endif
    const auto* prepared=Prepare(a_->x,m*kWidth);
#ifdef NEMOCHONK_TRUNK_CAPTURE
    capture::Input(prepared,m,kWidth);
#endif
    Mx(a_->mid,prepared,w.w1,m);
    const int count=m*w.w1.n;
#ifdef __HIPCC__
    kernels::linear::InputKernel<true><<<count/256,256>>>(a_->mid,a_->gpu.prepared,count,!w_.RawBf16());
#ifdef NEMOCHONK_TRUNK_CAPTURE
    capture::Input(a_->gpu.prepared,m,w.w1.n);
#endif
    Mx(a_->update,a_->gpu.prepared,w.w2,m);
#else
    Ops::Activate(a_->mid,count);
    Mx(a_->update,a_->mid,w.w2,m);
#endif
  }
  void Mixture(const ExpertWeights& w, int m, bool draft, [[maybe_unused]] bool shortcut_panel=false
#ifdef __HIPCC__
               , bool input_panel = false, kernels::native_wide::BufFormat* out_fmt = nullptr
#endif
  ) {
#ifdef __HIPCC__
    if (!draft && (UseNativeBf16(m) || UseNativeMx8(m))) return NativeMixture(w, m, shortcut_panel, input_panel, out_fmt);
    if (!draft && UsePanels(m)) {
      auto* packed=reinterpret_cast<uint16_t*>(shortcut_panel ? a_->shortcut : a_->gpu.prepared);
      if (!shortcut_panel) HIP_OK(kernels::g64::PackInput<kWidth>(a_->shortcut,packed,m));
      HIP_OK(kernels::g64::ProjectGate<false>(w.down.q8,packed,a_->down,m));
      HIP_OK(kernels::g64::ProjectGate<false>(w.gate.q8,packed,a_->routing,m));
    } else
#endif
    {
      Bf(a_->routing,a_->shortcut,w.gate,m,kExperts,kWidth,false);
      Bf(a_->down,a_->shortcut,w.down,m,kLatent,kWidth,false);
    }
    auto table = w.table;
#ifdef __HIPCC__
    if (!draft && DynamicRouted(m)) RoutedMixture(w,m);
    else {
      const float* bptr=UniformBiasPtr(w,m,draft);
      if (exact_) Ops::Route(a_->indices,a_->weights,a_->routing,bptr,m);
      else gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,bptr,a_->down,m);
      if (!draft && RouteDumpActive()) DumpGpuIndices(w.moe_index,m,false);
      gpu::Experts(&a_->gpu,table,a_->indices,a_->down,a_->expert_mid,a_->gpu.expert_out,m,exact_,prefill_,pass_!=nullptr);
      if (exact_) {
        Ops::Mix(a_->mixture,a_->gpu.expert_out,a_->weights,kLatent,m);
        Norm(a_->mixture,a_->mixture,w.norm,m,kLatent);
      } else gpu::MixAndNormalize(a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,m);
    }
#else
    std::vector<int32_t> dumped_ids;
    const bool dump=!draft && RouteDumpActive();
    const float* alt_bias=draft ? nullptr : ThinkingBias(w);
    for (int i=0;i<m;++i) {
      const auto route=draft ? MoeRoute{} : RouteAt(i);
      const int k=route.top_k;
      const float* bptr=(!draft && route.bias && alt_bias) ? alt_bias : w.bias;
      Ops::Route(a_->indices,a_->weights,a_->routing+i*kExperts,bptr,1,route);
      if (dump) dumped_ids.insert(dumped_ids.end(),a_->indices,a_->indices+k);
      Experts(a_->expert_mid,a_->down+i*kLatent,table,table+kExperts,a_->indices,k,kInner,kLatent,true);
      Ops::Activate(a_->expert_mid,k*kInner,true);
      Experts(a_->expert_out,a_->expert_mid,table+2*kExperts,table+3*kExperts,a_->indices,k,kLatent,kInner,false);
      Ops::Mix(a_->mixture+i*kLatent,a_->expert_out,a_->weights,kLatent,1,k);
    }
    if (dump) DumpHostIndices(w.moe_index,m,dumped_ids);
    Norm(a_->mixture,a_->mixture,w.norm,m,kLatent);
#endif
    Bf(a_->routed,a_->mixture,w.up,m,kWidth,kLatent);
    Dense(w.shared,m);
    // Target wide writes add the branches in FP32. The draft has no wide writer.
#ifdef __HIPCC__
    if (!draft) return;
#endif
    Ops::Add(a_->update,a_->update,a_->routed,m*kWidth,draft);
  }
#ifdef __HIPCC__
  void Embed(float* dst, std::span<const int> tokens, int streams) {
    if (tokens.size()==1) return Ops::Embed(dst,Embedding(tokens[0]),streams);
    // NemoSession validates the whole prompt before opening the slot.
    Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
    gpu::EmbedRows<<<dim3(kWidth/256,tokens.size()),256>>>(dst,plan_.embedding,a_->gpu.tokens,streams);
  }
  void Teach(std::span<const int> tokens, int pos, bool use_anchor);
#endif
  void Draft(int token, const float* h, int pos) {
    Ops::Embed(a_->concat,Embedding(token),1);
    DraftBody(h,pos);
  }
  void DraftBody(const float* h, int pos) {
    Norm(a_->concat,a_->concat,plan_.embed_norm,1);
    Norm(a_->concat+kWidth,h,plan_.hidden_norm,1);
    Mx(a_->residual,Prepare(a_->concat,2*kWidth),plan_.input,1);
    Norm(a_->shortcut,a_->residual,plan_.shortcut_norm,1);
    Norm(a_->x,a_->residual,plan_.attention_norm,1);
    Attention(plan_.draft_attention,1,pos,kDsa);
    Ops::Add(a_->residual,a_->residual,a_->update,kWidth,false);
    Norm(a_->x,a_->residual,plan_.ffn_norm,1);
    Ops::Round(a_->residual,kWidth);
    Mixture(plan_.draft_experts,1,true);
    Ops::Add(a_->residual,a_->residual,a_->update,kWidth,false);
    Norm(a_->feedback,a_->residual,plan_.final_norm,1);
  }
  struct LoadedAblation {
    std::optional<NemoAblationSet> set;
    bool request_mode = false;
    std::string path;
    LoadedAblation() { set = LoadNemoAblationFromEnv(request_mode, path); }
  };
  struct LoadedRouterBias {
    std::optional<NemoRouterBiasSet> set;
    std::string path;
    LoadedRouterBias() { set = LoadNemoRouterBiasFromEnv(path); }
  };
  void InitRouterBias() {
    if (!loaded_router_bias_.set) return;
    const NemoRouterBiasSet& set = *loaded_router_bias_.set;
    std::vector<float> combined(kRouterBiasFloats);
    std::array<float, kExperts> base{};
    int moe = 0;
    for (size_t i = 0; i < kPattern.size(); ++i) {
      if (kPattern[i] != 'E') continue;
      const auto& ew = plan_.layers[i].experts;
      Require(ew.moe_index == moe, "unexpected NemoChonk MoE layer order");
      Buffer::Fetch(base.data(), ew.bias, size_t(kExperts) * sizeof(float));
      CombineRouterBiasLayer(base.data(), set.Layer(moe), combined.data() + size_t(moe) * size_t(kExperts));
      ++moe;
    }
    Require(moe == kMoe, "unexpected NemoChonk MoE layer count");
    router_bias_arena_.Allocate(kRouterBiasPayloadBytes);
    Buffer::Upload(router_bias_arena_.Data(), combined.data(), kRouterBiasPayloadBytes);
    router_bias_active_ = true;
    router_bias_sha256_ = set.sha256;
    loaded_router_bias_.set.reset();
  }
  const float* ThinkingBias(const ExpertWeights& w) const noexcept {
    if (!router_bias_active_ || w.moe_index < 0 || w.moe_index >= kMoe) return nullptr;
    return reinterpret_cast<const float*>(router_bias_arena_.Data()) + size_t(w.moe_index) * size_t(kExperts);
  }
  const float* UniformBiasPtr(const ExpertWeights& w, int m, bool draft = false) const noexcept {
    if (!draft && UniformBiased(m)) {
      if (const float* tb = ThinkingBias(w)) return tb;
    }
    return w.bias;
  }
  bool RouteDumpActive() const noexcept { return route_dump_.Enabled() && !dump_suppressed_; }
  void DumpHostIndices(int moe_index, int m, std::span<const int32_t> ids) {
    if (!RouteDumpActive() || moe_index < 0 || moe_index >= kMoe || m <= 0) return;
    uint32_t pass_flags = 0;
#ifdef __HIPCC__
    if (prefill_) pass_flags |= kRoutePassPrefill;
    if (pass_) pass_flags |= kRoutePassBatched;
#endif
    if (exact_) pass_flags |= kRoutePassExact;
    if (router_bias_active_) pass_flags |= kRoutePassBiasLoaded;
    std::vector<RouteDumpRowMeta> meta(static_cast<size_t>(m));
    for (int r = 0; r < m; ++r) {
      const MoeRoute rt = Routed() ? RouteAt(r) : MoeRoute{};
      const bool bias_applied = rt.bias && router_bias_active_;
      const bool thinking = rt.bias || dump_thinking_mask_ == ~uint64_t(0) ||
                            (r < 64 && ((dump_thinking_mask_ >> r) & 1ull));
      uint8_t flags = 0;
      if (rt.NonNative()) flags |= kRouteRowRouted;
      if (rt.alpha_norm) flags |= kRouteRowAlphaNorm;
      if (bias_applied) flags |= kRouteRowBiasApplied;
      if (thinking) flags |= kRouteRowThinking;
      const uint16_t slot_id =
          size_t(r) < dump_batch_slots_.size() ? dump_batch_slots_[size_t(r)] : uint16_t(selected_slot_);
      const int32_t tok = size_t(r) < dump_tokens_.size() ? int32_t(dump_tokens_[size_t(r)]) : -1;
      meta[size_t(r)] = {uint8_t(rt.top_k), flags, slot_id, tok};
    }
    if (dump_buffering_) {
      RouteDumpRecord rec;
      rec.moe_layer = uint16_t(moe_index);
      rec.pass_flags = pass_flags;
      rec.rows = std::move(meta);
      rec.ids.assign(ids.begin(), ids.end());
      dump_buffer_.push_back(std::move(rec));
      return;
    }
    route_dump_.WriteRecord(uint16_t(moe_index), pass_flags, meta, ids);
  }
#ifdef __HIPCC__
  void DumpGpuIndices(int moe_index, int m, bool dynamic) {
    if (!RouteDumpActive() || moe_index < 0 || moe_index >= kMoe || m <= 0) return;
    size_t total_slots = 0;
    if (dynamic) {
      for (int r = 0; r < m; ++r) total_slots += size_t(RouteAt(r).top_k);
    } else {
      total_slots = size_t(m) * size_t(kTop);
    }
    std::vector<int32_t> ids(total_slots);
    Buffer::Fetch(ids.data(), a_->indices, total_slots * sizeof(int32_t));
    DumpHostIndices(moe_index, m, ids);
  }
#endif
  struct BlockAblate {
    const float* basis = nullptr;
    std::array<float, kNemoAblateMaxRank> strength{};
    int rank = 0;
  };
  void InitAblationArena() {
    if (!loaded_ablation_.set) return;
    const NemoAblationSet& set = *loaded_ablation_.set;
    std::vector<float> flat;
    std::vector<size_t> offsets;
    offsets.reserve(set.blocks.size());
    for (const NemoBlockEdit& edit : set.blocks) {
      offsets.push_back(flat.size());
      flat.insert(flat.end(), edit.basis.begin(), edit.basis.end());
    }
    if (!flat.empty()) {
      ablation_arena_.Allocate(flat.size() * sizeof(float));
      Buffer::Upload(ablation_arena_.Data(), flat.data(), flat.size() * sizeof(float));
      const float* base = reinterpret_cast<const float*>(ablation_arena_.Data());
      for (size_t i = 0; i < set.blocks.size(); ++i) {
        const NemoBlockEdit& edit = set.blocks[i];
        BlockAblate& dst = block_ablate_[size_t(edit.block)];
        dst.basis = base + offsets[i];
        dst.strength = edit.strength;
        dst.rank = edit.rank;
      }
      ablation_active_ = true;
      ablate_request_mode_ = loaded_ablation_.request_mode;
      ablation_sha256_ = set.sha256;
    }
    loaded_ablation_.set.reset();
  }
#ifdef __HIPCC__
  kernels::WideAblate LayerAblate(size_t layer_idx) const noexcept {
    if (!ablation_active_) return {};
    const int block = BlockOfLayer(layer_idx);
    const BlockAblate& b = block_ablate_[size_t(block)];
    if (b.rank <= 0) return {};
    if (pass_) {
      if (!batch_ablate_active_) return {};
      kernels::WideAblate out;
      out.basis = b.basis;
      for (int k = 0; k < kNemoAblateMaxRank; ++k) out.strength[k] = b.strength[size_t(k)];
      out.rank = b.rank;
      out.stock_mask = batch_stock_mask_;
      return out;
    }
    if (ablate_request_mode_ && !slot_->ablate) return {};
    kernels::WideAblate out;
    out.basis = b.basis;
    for (int k = 0; k < kNemoAblateMaxRank; ++k) out.strength[k] = b.strength[size_t(k)];
    out.rank = b.rank;
    out.stock_mask = 0;
    return out;
  }
#else
  void ApplyCpuAblate(size_t layer_idx, float* y, int m) const noexcept {
    if (!ablation_active_) return;
    if (ablate_request_mode_ && !slot_->ablate) return;
    const int block = BlockOfLayer(layer_idx);
    const BlockAblate& b = block_ablate_[size_t(block)];
    if (b.rank <= 0) return;
    AblateNemoBatchCpu(y, m, b.basis, b.strength.data(), b.rank, 0);
  }
#endif
#ifdef __HIPCC__
  const bool exact_ = NumericsExact();
  const bool reuse_reply_ = NemoReuseReplyFromEnv();
#else
  static constexpr bool exact_ = true;
  static constexpr bool reuse_reply_ = false;
#endif
  std::string checkpoint_root_;
  std::string ablation_sha256_;
  std::string router_bias_sha256_;
  LoadedAblation loaded_ablation_;       // Validate CRUCIBLE_ABLATE fail-closed before reading checkpoint weights.
  LoadedRouterBias loaded_router_bias_;  // Validate CRUCIBLE_ROUTER_BIAS fail-closed before reading checkpoint weights.
  Weights w_;
  const WeightPlan plan_;
  Buffer work_;
  Workspace* a_;
  Buffer ablation_arena_;
  Buffer router_bias_arena_;
  std::array<BlockAblate, kNemoBlocks> block_ablate_{};
  bool ablation_active_ = false;
  bool ablate_request_mode_ = false;
  bool batch_ablate_active_ = false;
  uint64_t batch_stock_mask_ = 0;
  bool router_bias_active_ = false;
  RouteDumpWriter route_dump_;
  std::span<const int> dump_tokens_;
  uint64_t dump_thinking_mask_ = 0;
  std::vector<uint16_t> dump_batch_slots_;
  bool dump_buffering_ = false;
  bool dump_suppressed_ = false;
  std::vector<RouteDumpRecord> dump_buffer_;
  std::array<std::unique_ptr<SlotState>,kMaxSlots> slots_;
  SlotState* slot_=nullptr;
  int selected_slot_ = 0;
  int configured_slots_ = 1;
#ifdef __HIPCC__
  gpu::UnifiedKvSlab kv_slab_;
  uint16_t* Tiles() const { return reinterpret_cast<uint16_t*>(tiles_.Data()); }
  Buffer tiles_;
  std::array<kernels::WideFactors,kPattern.size()> wide_{};
  Buffer metadata_, packed_logits_, screen_;
  bool screened_=false;
  const gpu::Pass* pass_=nullptr;
  gpu::Pass* DevicePass() const { return reinterpret_cast<gpu::Pass*>(metadata_.Data()); }
  float* Scores() const { return reinterpret_cast<float*>(packed_logits_.Data()); }
  std::array<Packet,gpu::kBatchRows> packets_;
  std::array<int,gpu::kBatchRows> selected_, published_;
  TreeFork fork_{}, draft_fork_{};
  bool compacted_=false;
  bool verifying_ = false, prefill_ = false, gdp_mapped_verify_ = false;
  gpu::VisionGpuWorkspace vision_ws_;
  trunk::Overlap sidecar_;
  PassWait pass_wait_;
  trunk::NativePrefillState native_prefill_{};
#else
  CpuUnifiedKvSlab kv_slab_;
  Buffer scratch_;
#endif
  std::span<const int> override_rows_;
  std::span<const float> override_embeds_;
  int cap_, logit_rows_ = 0;
  std::vector<float> host_;
#ifdef __HIPCC__
  void AttendWideTree16(int layer, int pos, int m) {
    auto& kv = slot_->kv[layer];
    auto* att = &a_->gpu.attention;
    auto row = kv.Row(pos);
    HIP_OK(kernels::launch_dsa_pack_kv(a_->k, a_->v, static_cast<kernels::DsaKvRow*>(row.kv), m, nullptr,
                                       row.page_ids, pos, row.kv_segs));
    const int context = pos + m;
    const int count = std::min(context, kernels::kDsaTopK);
    if (context <= kernels::kDsaTopK) {
      kernels::dsa_detail::pack_index<><<<m, 160>>>(nullptr, a_->ik, nullptr, nullptr, row.pages, pos,
                                                    row.page_ids, 0, row.idx_segs);
      dflash2_gpu::LaunchTreeIds16(att->ids, count, pos, m, dflash_wide_fork_, nullptr);
      kernels::DsaBatch batch{m, context, pos, row.page_ids, row.kv_segs, row.idx_segs};
      HIP_OK((kernels::launch_dsa_mqa<false, kernels::DsaKvRow>(
          a_->q, static_cast<const kernels::DsaKvRow*>(row.kv), att->ids, a_->heads, nullptr, batch, count,
          gpu::AttentionScratch::kSplits, att->partials, sizeof(att->partials), nullptr)));
    } else {
      HIP_OK(kernels::launch_dsa_pack_index(a_->iq, a_->ik, a_->iw, att->queries, row.pages, m, pos, nullptr,
                                            row.page_ids, 0, row.idx_segs));
      const int limit = std::min(gpu::AttentionScratch::kScoreCount / context, 8);
      for (int r = 0; r < m; r += limit) {
        const int q_batch = std::min(limit, m - r);
        kernels::DsaBatch batch{q_batch, context, pos + r, row.page_ids, row.kv_segs, row.idx_segs};
        HIP_OK((kernels::launch_dsa_index_scores<6, false>(att->queries + r, row.pages, att->scores, batch, nullptr)));
        dflash2_gpu::LaunchMaskSiblings16(att->scores, context, pos, r, q_batch, dflash_wide_fork_, nullptr);
        HIP_OK(kernels::launch_dsa_select_fast(att->scores, att->ids, batch, q_batch, count,
                                               att->retained, sizeof(att->retained), nullptr));
        HIP_OK((kernels::launch_dsa_mqa<false, kernels::DsaKvRow>(
            a_->q + r * 4096, static_cast<const kernels::DsaKvRow*>(row.kv), att->ids, a_->heads + r * 4096, nullptr,
            batch, count, gpu::AttentionScratch::kSplits, att->partials, sizeof(att->partials), nullptr)));
      }
    }
  }
  const float* DFlashSlotPrior(int slot_idx) const {
    if (exact_) return nullptr;
    const auto& s = *slots_[slot_idx];
    if (s.prior.Data()) {
      return s.prior_valid ? reinterpret_cast<const float*>(s.prior.Data()) : nullptr;
    }
    if (slot_idx == selected_slot_ && logit_rows_ > 0) {
      const float* base = dflash_wide_logits_ ? Scores() : a_->logits;
      return base + size_t(compacted_ ? 0 : (logit_rows_ - 1)) * size_t(kVocab);
    }
    return nullptr;
  }
  void DraftDFlash2One(int slot_idx, int anchor_token, int pos, int max_d, int route_k, bool allow_tree,
                       std::vector<int>& out_input, DFlashTreeFork& out_fork) {
    const auto& g = dflash_geom_;
    const auto& w = dflash_gpu_->Weights();
    const auto& ws = dflash_gpu_->Ws();
    const int P = g.Proposals();
    const bool run_tree = allow_tree && dflash_tree_ && max_d > 1;
    const auto curve = dflash2_gpu::ResolveAdaptiveCurve(route_k, exact_, dflash_gpu_->EstimatedDraftMs());

    out_input.clear();
    out_fork = {};

    if (!exact_ && !dflash_gpu_->UseQ8Head()) {
      dflash2_gpu::SingleStepArgs args{};
      args.slot = dflash_gpu_->MakeSlotDesc(slot_idx, anchor_token, pos, max_d, slots_[slot_idx]->race.temperature,
                                            slots_[slot_idx]->race.seed, DFlashSlotPrior(slot_idx));
      args.curve = curve;
      if (run_tree) {
        args.tree.anchor = anchor_token;
        args.tree.max_nodes = max_d;
        args.tree.temperature = slots_[slot_idx]->race.temperature;
        args.tree.seed = slots_[slot_idx]->race.seed;
        args.tree.pos = pos;
        args.tree.couple_noise = true;
        args.tree.curve = curve;
      }
      dflash2_gpu::DraftLinearOut lin_out{};
      dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> tree{};
      dflash_gpu_->RunSingleFastDraft(plan_.embedding, Screen()->codes, Screen()->scales, args, run_tree, &lin_out,
                                      &tree);
      if (run_tree) {
        out_input.assign(tree.tokens.begin(), tree.tokens.begin() + tree.count);
        out_fork = tree.fork;
      } else {
        const int d = std::clamp(lin_out.count, 0, max_d);
        out_input.resize(size_t(d + 1));
        out_input[0] = anchor_token;
        for (int j = 0; j < d; ++j) out_input[size_t(1 + j)] = lin_out.tokens[j];
      }
      return;
    }

    // Exact (CRUCIBLE_EXACT=1) or Q8 readout head path.
    const auto& st = dflash_gpu_->Slot(slot_idx);
    dflash2_gpu::LaunchDraftBlock(w, st, plan_.embedding, anchor_token, pos, ws, exact_, nullptr);
    if (exact_) {
      gpu::ExactHead(plan_.head, ws.draft_out, ws.logits, P);
    } else {
      HIP_OK(kernels::g64::Readout(plan_.target_head, plan_.target_tail, ws.draft_out, ws.logits, P,
                                   reinterpret_cast<uint32_t*>(a_->gpu.prepared)));
    }
    dflash2_gpu::LaunchScaleSoftcapLogits(ws.logits, P, kVocab, g.output_multiplier, g.final_logit_softcap, nullptr);
    dflash2_gpu::LaunchTopK32(ws.logits, P, kVocab, g.selector_top_k, ws.topk_tmp_ids, ws.topk_tmp_vals,
                              ws.cand_ids, ws.unary, nullptr);
    dflash2_gpu::LaunchLinear(w.sel_hidden_proj, ws.draft_out, P, ws.hproj, g.selector_rank, ws.exl3_xh,
                              ws.exl3_xh_elems, exact_, nullptr);

    if (run_tree) {
      dflash2_gpu::GpuTreePlanParams params{};
      params.anchor = anchor_token;
      params.max_nodes = max_d;
      params.temperature = slots_[slot_idx]->race.temperature;
      params.seed = slots_[slot_idx]->race.seed;
      params.pos = pos;
      params.couple_noise = true;
      params.curve = curve;
      dflash2_gpu::LaunchPlanTree(w, ws.hproj, ws.cand_ids, ws.unary, params, ws.sel_tree_out, nullptr);
      dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> tree{};
      Buffer::Fetch(&tree, ws.sel_tree_out, sizeof(tree));
      out_input.assign(tree.tokens.begin(), tree.tokens.begin() + tree.count);
      out_fork = tree.fork;
    } else {
      dflash2_gpu::LaunchLinearWalk(w, ws.hproj, ws.cand_ids, ws.unary, max_d, anchor_token,
                                    slots_[slot_idx]->race.temperature, slots_[slot_idx]->race.seed, pos, curve,
                                    ws.sel_linear_out, nullptr);
      dflash2_gpu::DraftLinearOut lin_out{};
      Buffer::Fetch(&lin_out, ws.sel_linear_out, sizeof(lin_out));
      const int d = std::clamp(lin_out.count, 0, max_d);
      out_input.resize(size_t(d + 1));
      out_input[0] = anchor_token;
      for (int j = 0; j < d; ++j) out_input[size_t(1 + j)] = lin_out.tokens[j];
    }
  }
  // True batched multi-slot DFlash2 drafting (C = 2..8): reads drafter & ScreenHead weights ONCE across all C slots!
  void DraftDFlash2Batch(const std::vector<dflash2_gpu::BatchSlotDesc>& descs, int route_k,
                         std::vector<dflash2_gpu::DraftLinearOut>& out_slots) {
    const int n_slots = int(descs.size());
    out_slots.assign(size_t(n_slots), {});
    if (n_slots <= 0) return;
    const auto& g = dflash_geom_;
    const auto& w = dflash_gpu_->Weights();
    const auto& ws = dflash_gpu_->Ws();
    const int P = g.Proposals();
    const int total_prop = n_slots * P;
    const auto curve = dflash2_gpu::ResolveAdaptiveCurve(route_k, exact_, dflash_gpu_->EstimatedDraftMs());

    Buffer::Upload(ws.batch_descs, descs.data(), size_t(n_slots) * sizeof(dflash2_gpu::BatchSlotDesc));
    dflash2_gpu::LaunchDraftBlockBatch(w, ws.batch_descs, n_slots, plan_.embedding, ws, exact_, nullptr);

    if (!exact_ && !dflash_gpu_->UseQ8Head()) {
      dflash2_gpu::LaunchFusedQ4ScreenTopK(Screen()->codes, Screen()->scales, kVocab, kWidth, ws.draft_out,
                                           ws.draft_out_bf16, total_prop, g.selector_top_k, g.output_multiplier,
                                           g.final_logit_softcap, dflash_gpu_->HeadMode(), ws.batch_descs, n_slots, P,
                                           ws.topk_tmp_ids, ws.topk_tmp_vals, ws.cand_ids, ws.unary, nullptr);
    } else {
      for (int s = 0; s < n_slots; ++s) {
        const float* x_s = ws.draft_out + size_t(s * P) * size_t(kWidth);
        if (exact_) {
          gpu::ExactHead(plan_.head, x_s, ws.logits, P);
        } else {
          HIP_OK(kernels::g64::Readout(plan_.target_head, plan_.target_tail, x_s, ws.logits, P,
                                       reinterpret_cast<uint32_t*>(a_->gpu.prepared)));
        }
        dflash2_gpu::LaunchScaleSoftcapLogits(ws.logits, P, kVocab, g.output_multiplier, g.final_logit_softcap,
                                              nullptr);
        dflash2_gpu::LaunchTopK32(ws.logits, P, kVocab, g.selector_top_k, ws.topk_tmp_ids, ws.topk_tmp_vals,
                                  ws.cand_ids + size_t(s * P) * size_t(g.selector_top_k),
                                  ws.unary + size_t(s * P) * size_t(g.selector_top_k), nullptr);
      }
    }

    dflash2_gpu::LaunchLinear(w.sel_hidden_proj, ws.draft_out, total_prop, ws.hproj, g.selector_rank, ws.exl3_xh,
                              ws.exl3_xh_elems, exact_, nullptr);
    dflash2_gpu::LaunchLinearWalkBatch(w, ws.hproj, ws.cand_ids, ws.unary, ws.batch_descs, n_slots, curve,
                                       ws.sel_linear_out, nullptr);
    Buffer::Fetch(out_slots.data(), ws.sel_linear_out, size_t(n_slots) * sizeof(dflash2_gpu::DraftLinearOut));
  }
#endif
  bool dflash_active_ = false;
  bool dflash_tree_ = false;
  NemoDFlashGeometry dflash_geom_{};
#ifdef __HIPCC__
  std::unique_ptr<dflash2_gpu::GpuRuntime> dflash_gpu_;
  bool dflash_capture_taps_ = false;
  int dflash_tap_row_offset_ = 0;
  int final_rows_ = 0;  // See FinalRows. Only a prompt pass sets it.
  bool dflash_wide_verify_ = false;
  DFlashTreeFork dflash_wide_fork_{};
  bool dflash_wide_logits_ = false;
  bool dflash_suppress_commit_ = false;
#else
  std::optional<NemoDFlashHostWeights> dflash_host_;
  std::vector<float> dflash_cpu_taps_;
  int dflash_cpu_tap_rows_ = 0;
#endif
};
}  // namespace crucible::nemochonk
#ifdef __HIPCC__
#include "batch_forward.h"
#include "decode_forward.h"
#include "native_prefill_forward.h"
#endif
