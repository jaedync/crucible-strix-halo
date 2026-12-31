#pragma once
#include "flash_forward.h"
#include "flash_groups.h"
#include "flash_bundle.h"
#include "flash_half.h"
#include "flash_packed.h"
#include "flash_fused_ops.h"
#include "flash_propose_head.h"
#include "vision_gpu.h"

namespace crucible::nemochonk {

namespace flash {
static __global__ void RankLogits(vector_ops::Router op, int top, int denom, int count) {
  __shared__ int ranked[kMaxRouteK];
  op = op.Row(blockIdx.x,top);
  vector_ops::RankRow<true>(op,ranked,count);
  if (!threadIdx.x) op.FinishRanks(ranked,top,denom);
}
struct Expand {
  float* dst;
  const uint16_t* src;
  __device__ void operator()(int i) const { dst[i] = UnpackBf(src[i]); }
};

static __global__ void __launch_bounds__(256) CopyStreamKernel(
    uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n4) {
  const size_t i = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
  if (i >= n4) return;
  const uint4 v = src[i];
  __builtin_nontemporal_store(v.x, &dst[i].x);
  __builtin_nontemporal_store(v.y, &dst[i].y);
  __builtin_nontemporal_store(v.z, &dst[i].z);
  __builtin_nontemporal_store(v.w, &dst[i].w);
}
constexpr int kProposalVocab = kVocab/4;

struct GpuExecution {
  using Ops = GpuOps;
  static const char* Arithmetic() { return NumericsExact() ? "hip-exact-v2" : "hip-panel-v2"; }
  static constexpr int kStride = State::kMaxSegments+1;
  explicit GpuExecution(int capacity) : dsa(dsa_scratch_bytes(capacity)),
      pages((size_t(capacity)/64+2)*kMaxSlots*sizeof(int32_t)) {}
  static int PassRows() { return NumericsExact() ? kExactChunk : groups::kRows; }
  Scratch* Work() { return reinterpret_cast<Scratch*>(workspace.Data()); }
  float* Hidden() { return reinterpret_cast<float*>(hidden.Data()); }
  static void ReadNorm(float* dst, const float* wide, const uint16_t* r, const uint16_t* n, int rows) {
    fused::ReadNorm(dst, wide, r, n, rows);
  }
  static void ReadNormPair(float* dst0, const uint16_t* r0, const uint16_t* n0,
                           float* dst1, const uint16_t* r1, const uint16_t* n1,
                           const float* wide, int rows) {
    fused::ReadNormPair(dst0, r0, n0, dst1, r1, n1, wide, rows);
  }
  template <bool HasRouted, bool Pair>
  static void StepResidualNorm(float* wide, const float* upd, const float* routed,
                               const uint16_t* wl, const uint16_t* rl,
                               float* dst0, const uint16_t* r0, const uint16_t* n0,
                               float* dst1, const uint16_t* r1, const uint16_t* n1, int rows) {
    fused::StepResidualNorm<HasRouted, Pair>(wide, upd, routed, wl, rl, dst0, r0, n0, dst1, r1, n1, rows);
  }
  static void MixNormBf(float* dst, const uint16_t* experts, const float* mix, const uint16_t* norm_w, int rows) {
    fused::MixNorm<uint16_t>(dst, experts, mix, norm_w, rows);
  }
  static void RoundQkv(float* q, float* k, float* v, int rows) {
    fused::RoundQkv(q, k, v, rows);
  }
  static void RoundLayerNorm128(float* ik, const uint16_t* w, const uint16_t* b, int rows) {
    fused::RoundLayerNorm128(ik, w, b, rows);
  }
  static void Activate(float* x, int n, bool native = false) {
    fused::Activate(x, n, native);
  }
  static void Upload(float* dst, const float* src, int n) { Buffer::Upload(dst,src,n*sizeof(float)); }
  static void Fetch(float* dst, const float* src, int n) { Buffer::Fetch(dst,src,n*sizeof(float)); }
  static void Copy(float* dst, const float* src, int n) {
    if (n>=65536 && (n&3)==0 && ((uintptr_t(dst)|uintptr_t(src))&15)==0) {
      const size_t n4=size_t(n)>>2;
      CopyStreamKernel<<<(n4+255)/256,256>>>(reinterpret_cast<uint4*>(dst),reinterpret_cast<const uint4*>(src),n4);
      HIP_OK(hipGetLastError());
      return;
    }
    Buffer::Copy(dst,src,size_t(n)*sizeof(float));
  }
  static constexpr auto Gdp = gpu_flash_gdp;
  void UploadPagesIfChanged(const int32_t* src, size_t n) {
    if (last_pages_.size() == n && std::equal(last_pages_.begin(), last_pages_.end(), src)) return;
    Buffer::Upload(pages.Data(), src, n * sizeof(int32_t));
    last_pages_.assign(src, src + n);
  }
  void Begin(const State& state, int end) {
    captured_ = 0;
    const int last = state.HasDraft() ? State::kDraftLayer : State::kDsaLayers-1;
    const size_t n = (end+63)/64;
    Require(n <= state.BoundPageCount(), "Flash attention exceeds the bound page table");
    UploadPagesIfChanged(state.PageIds(), n);
    for (int l=0; l<=last; ++l) std::copy_n(state.LayerSegments(l),kStride,table.data()+l*kStride);
    const size_t seg_n = size_t(last+1)*kStride;
    if (last_seg_n_ != seg_n || !std::equal(table.begin(), table.begin()+seg_n, last_table_.begin())) {
      Buffer::Upload(segments.Data(),table.data(),seg_n*sizeof(void*));
      std::copy_n(table.begin(),seg_n,last_table_.begin());
      last_seg_n_ = seg_n;
    }
  }
  void Bind(Batch& batch, State& state) {
    std::vector<int32_t> ids;
    for (size_t i=0;i<batch.inputs.size();i++) {
      auto& w=batch.windows[i];
      const auto& r=batch.inputs[i];
      state.Select(r.slot);
      const size_t n=(r.pos+w.depth+1+63)/64;
      Require(n<=state.BoundPageCount(),"Flash batch exceeds the bound page table");
      w.bank=state.Gdp(0);
      w.anchor=state.Anchor();
      if (w.depth) w.spare=state.ReservePrefix();
      w.pages=int(ids.size());
      ids.insert(ids.end(),state.PageIds(),state.PageIds()+n);
    }
    UploadPagesIfChanged(ids.data(), ids.size());
    const int layers=State::kDsaLayers+int(state.HasDraft());
    for (int l=0;l<layers;l++) std::copy_n(state.LayerSegments(l),kStride,table.data()+l*kStride);
    const size_t seg_n = size_t(layers)*kStride;
    if (last_seg_n_ != seg_n || !std::equal(table.begin(), table.begin()+seg_n, last_table_.begin())) {
      Buffer::Upload(segments.Data(),table.data(),seg_n*sizeof(void*));
      std::copy_n(table.begin(),seg_n,last_table_.begin());
      last_seg_n_ = seg_n;
    }
  }
  float* Scores() { return reinterpret_cast<float*>(scores_.Data()); }
  float* EnsurePinnedScores(size_t count) {
    if (count > pinned_scores_cap_) {
      if (pinned_scores_) HIP_OK(hipHostFree(pinned_scores_));
      pinned_scores_ = nullptr;
      pinned_scores_cap_ = 0;
      const size_t alloc = std::max(count, size_t(kPackedRows) * kVocab);
      HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned_scores_), alloc * sizeof(float)));
      pinned_scores_cap_ = alloc;
    }
    return pinned_scores_;
  }
  float* PinnedScoresPtr() const { return pinned_scores_; }
  ~GpuExecution() {
    if (pinned_scores_) HIP_OK_CLEANUP(hipHostFree(pinned_scores_));
  }
  GpuExecution(const GpuExecution&) = delete;
  GpuExecution& operator=(const GpuExecution&) = delete;
  void CaptureRows(int n) {
    if (n && !saved_.Data()) saved_.Allocate(3*State::kGdpBankBytes);
    captured_ = n;
  }
  void Capture(int row, int layer, float* bank) {
    if (row >= captured_) return;
    constexpr auto bytes = State::kGdpFloats*sizeof(float);
    Buffer::Copy(saved_.Data()+row*State::kGdpBankBytes+layer*bytes,bank,bytes);
  }
  bool Restore(size_t kept, float* bank) {
    if (!kept || kept>size_t(captured_)) return false;
    Buffer::Fetch(bank,saved_.Data()+(kept-1)*State::kGdpBankBytes,State::kGdpBankBytes);
    captured_ = 0;
    return true;
  }
  const int* Select(float* mix, const float* logits, const float* bias, MoeRoute route) {
    const MoeRoutingConfig cfg{route.top_k,kTop,route.alpha_norm};
    auto* ids = reinterpret_cast<int*>(indices.Data());
    RankLogits<<<1,kExperts>>>({ids,mix,logits,bias},route.top_k,cfg.DenomTopK(),cfg.SelectTopK());
    HIP_OK(hipGetLastError());
    return ids;
  }
  template<bool Draft>
  void Dsa(float* y, const float* q, const float* k, const float* v, const float* iq,
           const float* ik, const float* iw, const State&, int layer, int pos, int page=0) {
    auto** ptr = reinterpret_cast<void**>(segments.Data()) + layer*kStride;
    gpu_flash_dsa(y,q,k,v,iq,ik,iw,ptr,reinterpret_cast<int32_t*>(pages.Data())+page,dsa.Data(),pos,Draft);
  }
  std::array<void*,(State::kDsaLayers+1)*kStride> table{}, last_table_{};
  std::vector<int32_t> last_pages_;
  size_t last_seg_n_ = 0;
  Buffer dsa, pages, segments{sizeof(table)}, workspace{sizeof(Scratch)}, indices{kMaxRouteK*sizeof(int)};
  Buffer hidden{size_t(kDim)*groups::kRows*sizeof(float)}, saved_;
  Buffer scores_{size_t(kMaxSlots)*kProposalVocab*sizeof(float)};  // draft proposals; the verifier writes pinned rows
  Buffer token_ids{size_t(groups::kRows)*sizeof(int)}, override_rows{size_t(groups::kRows)*sizeof(int)};

  float* pinned_scores_ = nullptr;
  size_t pinned_scores_cap_ = 0;
  int captured_ = 0;
};

struct PinnedTop2 {
  propose_head::Top2Result* ptr = nullptr;
  PinnedTop2() = default;
  ~PinnedTop2() { if (ptr) HIP_OK_CLEANUP(hipHostFree(ptr)); }
  PinnedTop2(const PinnedTop2&) = delete;
  PinnedTop2& operator=(const PinnedTop2&) = delete;
  void Init() {
    if (!ptr) HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&ptr), size_t(kMaxSlots) * sizeof(propose_head::Top2Result)));
  }
};

// Use large slabs to bound both tail waste and the number of ROCm buffer
// objects. A compact expert consumes only its own trellis and scale bytes.
class Gpu : public Host {
  struct Projection {
    const uint8_t* data;
    const uint16_t *su = nullptr, *sv = nullptr;
    const uint8_t* scales = nullptr;
  };
 public:
  // Pre-resolved device pointers for one target sublayer (zero string/map lookups on the hot path).
  struct LayerPlan {
    char kind = 0;
    int sub_idx = 0;
    bool has_shortcut = false;
    bool idx_wq_b_is_exl = false;
    const uint16_t *read_logit = nullptr, *norm_w = nullptr;
    const uint16_t *write_logit = nullptr, *ret_logit = nullptr;
    const uint16_t *shortcut_read_logit = nullptr, *shortcut_norm_w = nullptr;
    ExpertView w0{}, w1{}, w2{}, w3{}, w4{};
    const __half *h0 = nullptr, *h1 = nullptr, *h2 = nullptr;
    const uint16_t *u0 = nullptr, *u1 = nullptr, *u2 = nullptr, *u3 = nullptr, *u4 = nullptr, *u5 = nullptr;
    const float* bias = nullptr;
    const ExpertView* experts = nullptr;
    uint8_t w1_kmask = 0xf, w2_kmask = 0xf;
  };
  Gpu(const std::string& root, bool draft, const std::string& mtp, const std::string& tower)
      : Host(root,draft,mtp,tower) {
    for (const auto& [key,v] : Vectors()) vectors_[key] = Store(v,VectorLength(key));
    for (const auto& [key,v] : Biases()) biases_[key] = Store(v,kExperts);
    if (HasVision()) BindVision([&](const std::string& key) { return Vector(key); });
    UploadMatrices();
    ExpertTables(draft);
    BuildPlans();
    ReleaseMappings();
    if (HasVision()) vision_workspace_.Init(kDim);
    AllocatePanel();
    propose_scratch_.Allocate(size_t(kMaxSlots) * sizeof(propose_head::Top2Result) + 64);
    propose_state_.top2_dev = reinterpret_cast<propose_head::Top2Result*>(propose_scratch_.Data());
    propose_top2_host_.Init();
  }
  const LayerPlan& Plan(size_t idx) const { return layer_plans_[idx]; }
  const uint16_t* TokEmbeddings() const { return tok_emb_; }
  const uint16_t* ReadoutLogit() const { return readout_logit_; }
  const uint16_t* FinalNorm() const { return final_norm_; }
  const ExpertView& OutputView() const { return output_view_; }
  const uint16_t* Vector(const std::string& key) const { return vectors_.at(key); }
  const float* Bias(const std::string& key) const { return biases_.at(key); }
  void Embed(float* x, int token) const {
    vector_ops::Gpu::Each(kDim,Expand{x,Vector("tok_embeddings.weight")+size_t(token)*kDim});
  }
  std::vector<float> Image(const uint8_t* rgb, int h, int w) {
    return gpu::GpuEncodeVisionImage(vision,vision_workspace_,rgb,h,w,kVisionLayers,kVisionHidden,kVisionHeads,kVisionInner,kDim);
  }
  void DraftExpertsShared(const int* ids, int count, const float* x, float* y) const {
    float* mid = reinterpret_cast<float*>(intermediate_.Data());
    const auto* t = draft_table_;
    gpu_experts(mid,x,t,t+kExperts,ids,count,kExpert,kRank,true);
    GpuOps::Activate(mid,count*kExpert,true);
    gpu_experts(y,mid,t+2*kExperts,t+3*kExperts,ids,count,kRank,kExpert,false);
  }
  void ExpertsView(const LayerPlan& lp, const int* ids, int count, const float* x, float* y) const {
    float* mid = reinterpret_cast<float*>(intermediate_.Data());
    GpuExpertPair(y, x, lp.experts, lp.experts + kExperts, ids, count,
                         reinterpret_cast<uint16_t*>(mid), xh_.Data());
  }
  void ExpertsViewBf(const LayerPlan& lp, const int* ids, int count, const float* x, uint16_t* y) const {
    float* mid = reinterpret_cast<float*>(intermediate_.Data());
    GpuExpertPair(y, x, lp.experts, lp.experts + kExperts, ids, count,
                            reinterpret_cast<uint16_t*>(mid), xh_.Data());
  }
  void GroupedBf(const LayerPlan& lp, groups::Plan* plan, const int* ids, int rows,
                 const float* x, float* middle, uint16_t* output, bool decode) const {
    const bool full_panel = !decode && !NumericsExact() && rows >= 32;
    groups::Run<uint16_t>(plan,lp.experts,ids,rows,kTop,x,middle,reinterpret_cast<uint16_t*>(xh_.Data()),
                          output,decode,full_panel,lp.w1_kmask,lp.w2_kmask);
  }
  void PanelFfnPairPlan(const LayerPlan& lp, const float* x, float* y, int rows) const {
    auto* xh1 = reinterpret_cast<uint16_t*>(xh_.Data());
    auto* xh2 = xh1 + size_t(rows) * size_t(lp.w0.in);
    GpuPanelFfnPair(y, x, lp.w0, lp.w1, rows, xh1, xh2);
  }
  void Half(float* y, const float* x, const __half* w, int in, int out, int rows, bool fast) const {
    ProjectHalf(y, x, w, in, out, rows, fast);
  }
  void HalfPair(float* y0, const __half* w0, int o0, float* y1, const __half* w1, int o1,
                const float* x, int rows, bool fast) const {
    ProjectHalfPair(y0, w0, o0, y1, w1, o1, x, rows, fast);
  }
  void ApplyExlView(const ExpertView& v, const float* x, float* y, int rows = 1, bool decode = false) const {
    if (decode && packed::Use(rows, v.in, v.out)) {
      static_assert(kPackedRows%8==0 && kPackedRows*linear_gpu::kMaxInputs<=groups::kRoutes*kExpert);
      Require(rows<=kPackedRows,"invalid packed Flash row count");
      return packed::Linear(y,x,v.tiles,v.su,v.sv,rows,v.in,v.out,v.k,reinterpret_cast<uint32_t*>(xh_.Data()));
    }
    const int tail = rows % kExactChunk;
    const int panel = decode ? 0 : rows - (tail < 16 ? tail : 0);
    if (panel) GpuPanel(y,x,v.tiles,v.su,v.sv,panel,v.in,v.out,v.k,reinterpret_cast<uint16_t*>(xh_.Data()),groups::kRows);
    if (rows > panel)
      GpuLinear(y+size_t(panel)*v.out,x+size_t(panel)*v.in,v.tiles,v.su,v.sv,rows-panel,v.in,v.out,v.k,
                (rows-panel<=kPackedRows)?xh_.Data():nullptr);
  }
  void RecurrentInputsPanelPlan(const LayerPlan& lp, const float* x, float* q, float* k, float* v, float* gate, int rows) const {
    const ExpertView views[4] = {lp.w0, lp.w1, lp.w2, lp.w3};
    float* const ys[4] = {q, k, v, gate};
    GpuPanelMulti<4>(views, ys, x, rows, reinterpret_cast<uint16_t*>(xh_.Data()));
  }
  void DsaInputsPanelPlan(const LayerPlan& lp, const float* x, float* q, float* k, float* v, int rows) const {
    const ExpertView views[3] = {lp.w0, lp.w1, lp.w2};
    float* const ys[3] = {q, k, v};
    GpuPanelMulti<3>(views, ys, x, rows, reinterpret_cast<uint16_t*>(xh_.Data()));
  }
  void RecurrentInputsPlan(const LayerPlan& lp, const float* x, float* q, float* k, float* v, float* gate, int rows) const {
    linear_gpu::Bundle bundle{{lp.w0, lp.w1, lp.w2, lp.w3}, {q, k, v, gate}};
    linear_gpu::RunBundle(bundle, x, rows, reinterpret_cast<uint32_t*>(xh_.Data()));
  }
  void DsaInputsPlan(const LayerPlan& lp, const float* x, float* q, float* k, float* v, int rows) const {
    linear_gpu::MultiBundle mb{};
    mb.count = 3;
    mb.views[0] = lp.w0; mb.inputs[0] = x; mb.outputs[0] = q;
    mb.views[1] = lp.w1; mb.inputs[1] = x; mb.outputs[1] = k;
    mb.views[2] = lp.w2; mb.inputs[2] = x; mb.outputs[2] = v;
    linear_gpu::RunMultiBundle(mb, rows, reinterpret_cast<uint32_t*>(xh_.Data()));
  }
  void MoePreInputsPlan(const LayerPlan& lp, const float* x_shared, const float* x_routed,
                        float* shared_mid, float* down, int rows) const {
    linear_gpu::MultiBundle mb{};
    mb.count = 2;
    mb.views[0] = lp.w0; mb.inputs[0] = x_shared; mb.outputs[0] = shared_mid;
    mb.views[1] = lp.w2; mb.inputs[1] = x_routed; mb.outputs[1] = down;
    linear_gpu::RunMultiBundle(mb, rows, reinterpret_cast<uint32_t*>(xh_.Data()));
  }
  void MoePostInputsPlan(const LayerPlan& lp, const float* shared_mid, const float* mixture,
                         float* update, float* routed, int rows) const {
    if (rows <= 2) {
      linear_gpu::MultiBundle mb{};
      mb.count = 2;
      mb.views[0] = lp.w1; mb.inputs[0] = shared_mid; mb.outputs[0] = update;
      mb.views[1] = lp.w3; mb.inputs[1] = mixture;    mb.outputs[1] = routed;
      linear_gpu::RunMultiBundle(mb, rows, reinterpret_cast<uint32_t*>(xh_.Data()));
      return;
    }
    ApplyExlView(lp.w1, shared_mid, update, rows, true);
    ApplyExlView(lp.w3, mixture, routed, rows, true);
  }
  // Proposal IDs only. Whole 128-channel output transforms are independent;
  // the verifier still scores the full vocabulary before any acceptance.
  static constexpr int kProposalRows=kProposalVocab;
  static_assert(kProposalRows%linear_gpu::kBlock==0);
  void ProposeHead(float* y,const float* x,int rows) const {
    const auto& v = output_view_;
    if (packed::Use(rows,kDim,kProposalRows))
      packed::Linear(y,x,v.tiles,v.su,v.sv,rows,kDim,kProposalRows,v.k,reinterpret_cast<uint32_t*>(xh_.Data()));
    else
      GpuLinear(y,x,v.tiles,v.su,v.sv,rows,kDim,kProposalRows,v.k,xh_.Data());
  }
  void ProposeTop2(int* tops, float* leads, const float* x, float* scores_buf, int rows) const {
    Require(rows > 0 && rows <= kMaxSlots, "Flash proposal batch out of range");
    ProposeHead(scores_buf, x, rows);
    propose_head::ExactTop2Kernel<<<rows, 256>>>(scores_buf, kProposalRows, propose_state_.top2_dev);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(propose_top2_host_.ptr, propose_state_.top2_dev,
                     size_t(rows) * sizeof(propose_head::Top2Result), hipMemcpyDeviceToHost));
    for (int i = 0; i < rows; ++i) { tops[i] = propose_top2_host_.ptr[i].top; leads[i] = propose_top2_host_.ptr[i].lead; }
  }
  void EmbedWide1(float* dst, int token) const {
    fused::EmbedWide1(dst, tok_emb_, token);
  }

  void GdpScalar(float* heads, const float* q, const float* k, const float* v, const float* gate,
                 const float* decay, const float* beta, const uint16_t* qc, const uint16_t* kc,
                 const uint16_t* vc, const uint16_t* a_log, const uint16_t* dt_bias,
                 const uint16_t* norm, float* bank) const;
  void DsaScalar(GpuExecution& exec, int layer, int pos, float* heads, const float* q,
                 const float* k, const float* v, const float* ik) const;
  ExpertView ViewAt(const std::string& key, int in, int out) const {
    const auto& w=MatrixAt(key);
    Require(w.in==in && w.out==out && w.k>0, "invalid Flash bundle matrix");
    const auto& a=projections_.at(&w);
    return {reinterpret_cast<const uint32_t*>(a.data),a.su,a.sv,w.in,w.out,w.k};
  }
  void PrepareRollback(Batch&);
  void DraftRows(GpuExecution&, State&, const Batch&);
  void TeachCommitted(GpuExecution&, const Batch&);
  void DraftExperts(float* y,float* mid,const int* ids,int slots) const {
    const auto* t=draft_table_;
    gpu_experts(mid,y,t,t+kExperts,ids,slots,kExpert,kRank,false);
    GpuOps::Activate(mid,slots*kExpert,true);
    gpu_experts(y,mid,t+2*kExperts,t+3*kExperts,ids,slots,kRank,kExpert,false);
  }
  void AllocatePanel();
  void Teach(GpuExecution&, std::span<const int>, int, int, const std::vector<const float*>&);
  void Panel(GpuExecution&, State&, std::span<const int>, int, const std::vector<const float*>&, const Batch* = nullptr);
  void Apply(const std::string& key, const float* x, float* y, int in, int out, int rows = 1, bool decode = false) const {
    const auto& w = MatrixAt(key);
    Require(w.in == in && w.out == out, "invalid Flash GPU dimensions");
    const auto& p = projections_.at(&w);
    if (w.k>0) {
      const auto* tiles = reinterpret_cast<const uint32_t*>(p.data);
      if (decode && packed::Use(rows,in,out)) {
        // The existing route workspace holds even the full dense FFN panel.
        static_assert(kPackedRows%8==0 && kPackedRows*linear_gpu::kMaxInputs<=groups::kRoutes*kExpert);
        Require(rows<=kPackedRows,"invalid packed Flash row count");
        return packed::Linear(y,x,tiles,p.su,p.sv,rows,in,out,w.k,reinterpret_cast<uint32_t*>(xh_.Data()));
      }
      const int tail=rows%kExactChunk;
      const int panel=decode ? 0 : rows-(tail<16 ? tail : 0);
      if (panel) GpuPanel(y,x,tiles,p.su,p.sv,panel,in,out,w.k,reinterpret_cast<uint16_t*>(xh_.Data()),groups::kRows);
      if (rows>panel) GpuLinear(y+size_t(panel)*out,x+size_t(panel)*in,tiles,p.su,p.sv,rows-panel,in,out,w.k,(rows-panel<=kPackedRows)?xh_.Data():nullptr);
    } else if (p.scales) {
      throw std::logic_error("use routed execution for MXFP4");
    } else if (w.k<0) {
      ProjectHalf(y,x,reinterpret_cast<const __half*>(p.data),in,out,rows,!NumericsExact()&&!decode&&rows>=32);
    } else if (!NumericsExact() && !decode && rows>=64 && in%64==0 && out>=64) {
      ProjectBfPanel(y,x,reinterpret_cast<const uint16_t*>(p.data),in,out,rows);
    } else {
      gpu_linear(y,x,reinterpret_cast<const uint16_t*>(p.data),nullptr,rows,out,in);
    }
  }
 private:
  template<class T> const T* Store(const T* src, size_t count) {
    const size_t bytes = count*sizeof(T);
    const auto block = plan_.Place(bytes);
    if (block.capacity) slabs_.emplace_back(block.capacity);
    auto* dst = slabs_[block.index].Data()+block.offset;
    Buffer::Upload(dst,src,bytes);
    return reinterpret_cast<const T*>(dst);
  }
  void UploadMatrices() {
    // Pack the 1 GiB output first. Release its staging before the rest of the weights are resident.
    const Matrix* output = &MatrixAt("output");
    {
      std::vector<uint32_t> staging;
      projections_.emplace(output,Pack(*output,staging));
    }
    std::vector<const Matrix*> order;
    for (const auto& [key,w] : Matrices()) if (&w != output) order.push_back(&w);
    std::sort(order.begin(),order.end(),[](auto a,auto b){ return std::less{}(a->data,b->data); });
    std::vector<uint32_t> staging;
    for (const auto* w : order) projections_.emplace(w,Pack(*w,staging));
  }
  void ExpertTables(bool draft) {
    std::vector<ExpertView> table(2*kExperts);
    for (auto l : Layers()) {
      if (l.kind != 'E') continue;
      auto prefix = l.Prefix(false);
      uint8_t m1 = 0, m2 = 0;
      for (int i=0;i<2*kExperts;++i) {
        auto key=prefix+"experts."+std::to_string(i%kExperts)+(i<kExperts ? ".w1" : ".w2");
        const auto& w=MatrixAt(key);
        const auto& p=projections_.at(&w);
        table[i]={reinterpret_cast<const uint32_t*>(p.data),p.su,p.sv,w.in,w.out,w.k};
        if (i < kExperts) m1 |= uint8_t(1u << ExpertKIdx(w.k));
        else m2 |= uint8_t(1u << ExpertKIdx(w.k));
      }
      targets_[prefix]=Store(table.data(),table.size());
      expert_kmasks_[prefix] = {m1, m2};
    }
    if (!draft) return;
    std::vector<const uint8_t*> packed(4*kExperts);
    for (int i=0;i<2*kExperts;++i) {
      const auto name="mtp_layers.0.experts."+std::to_string(i%kExperts)+(i<kExperts ? ".w1" : ".w2");
      const auto& w=MatrixAt(name);
      const int offset=(i/kExperts)*2*kExperts+i%kExperts;
      packed[offset]=projections_.at(&w).data;
      packed[offset+kExperts]=projections_.at(&w).scales;
    }
    draft_table_ = Store(packed.data(),packed.size());
  }
  Projection Pack(const Matrix& w, std::vector<uint32_t>& staging) {
    const size_t elements = size_t(w.in)*w.out;
    if (w.k>0) {
      staging.resize(elements/256*TileDwords(w.k));
      exl3_host::RepackTrellisToCrucible(w.data,w.in,w.out,w.k,staging.data());
      auto* tiles = Store(staging.data(),staging.size());
      return {reinterpret_cast<const uint8_t*>(tiles),Store(w.suh.data(),w.in),Store(w.svh.data(),w.out)};
    }
    if (!w.scales) return {Store(w.data,elements*2)};
    return {Store(w.data,elements/2),nullptr,nullptr,Store(w.scales,elements/32)};
  }
  std::deque<Buffer> slabs_;
  WeightSlabs plan_;
  std::unordered_map<std::string,const ExpertView*> targets_;
  std::unordered_map<std::string,std::pair<uint8_t,uint8_t>> expert_kmasks_;
  const uint8_t* const* draft_table_ = nullptr;
  Buffer intermediate_{size_t(kMaxRouteK)*kExpert*sizeof(float)};
  std::unordered_map<const Matrix*,Projection> projections_;
  std::unordered_map<std::string,const uint16_t*> vectors_;
  std::unordered_map<std::string,const float*> biases_;
  gpu::VisionGpuWorkspace vision_workspace_;
  const __half* HalfAt(const std::string& key, int in, int out) const {
    const auto& w = MatrixAt(key);
    Require(w.in == in && w.out == out && w.k < 0, "invalid Flash half matrix");
    return reinterpret_cast<const __half*>(projections_.at(&w).data);
  }
  void BuildPlans() {
    tok_emb_ = Vector("tok_embeddings.weight");
    readout_logit_ = Vector("wide_residual_readout.read_logit");
    final_norm_ = Vector("norm.weight");
    output_view_ = ViewAt("output", kDim, kVocab);
    const auto layers = Layers();
    int gdp = 0, dsa = 0;
    for (size_t idx = 0; idx < kLayers.size(); ++idx) {
      const auto l = layers[idx];
      const auto p = l.Prefix(false);
      const auto stem = p + (l.kind == 'E' || l.kind == '-' ? "ffn" : "attention");
      const auto conn = stem + "_connection.";
      auto& lp = layer_plans_[idx];
      lp.kind = l.kind;
      lp.read_logit = Vector(conn + "reader.read_logit");
      lp.norm_w = Vector(stem + "_norm.weight");
      lp.write_logit = Vector(conn + "writer.write_logit");
      lp.ret_logit = Vector(conn + "writer.retention_logit");
      lp.has_shortcut = (idx + 1 < kLayers.size() && kLayers[idx + 1] == 'E');
      if (lp.has_shortcut) {
        lp.shortcut_read_logit = Vector(p + "shortcut_moe_reader.read_logit");
        lp.shortcut_norm_w = Vector(p + "shortcut_moe_pre_norm.weight");
      }
      if (l.kind == 'M') {
        lp.sub_idx = gdp++;
        const auto ap = p + "attention.";
        lp.w0 = ViewAt(ap + "wq", kDim, kQWidth);
        lp.w1 = ViewAt(ap + "wk", kDim, kKWidth);
        lp.w2 = ViewAt(ap + "wv", kDim, kVWidth);
        lp.w3 = ViewAt(ap + "wo_gate", kDim, kGateWidth);
        lp.w4 = ViewAt(ap + "wo", kGateWidth, kDim);
        lp.h0 = HalfAt(ap + "w_decay", kDim, 40);
        lp.h1 = HalfAt(ap + "w_beta", kDim, 120);
        lp.u0 = Vector(ap + "qc");
        lp.u1 = Vector(ap + "kc");
        lp.u2 = Vector(ap + "vc");
        lp.u3 = Vector(ap + "A_log");
        lp.u4 = Vector(ap + "dt_bias");
        lp.u5 = Vector(ap + "o_norm");
      } else if (l.kind == '*') {
        lp.sub_idx = dsa++;
        const auto ap = p + "attention.";
        const auto ip = ap + "indexer.";
        lp.w0 = ViewAt(ap + "wq", kDim, 8192);
        lp.w1 = ViewAt(ap + "wk", kDim, 256);
        lp.w2 = ViewAt(ap + "wv", kDim, 256);
        lp.w3 = ViewAt(ap + "wo", 8192, kDim);
        lp.h0 = HalfAt(ip + "wk", kDim, 128);
        lp.h1 = HalfAt(ip + "weights_proj", kDim, 8);
        const auto& wqb = MatrixAt(ip + "wq_b");
        lp.idx_wq_b_is_exl = (wqb.k > 0);
        if (lp.idx_wq_b_is_exl) lp.w4 = ViewAt(ip + "wq_b", kDim, 1024);
        else lp.h2 = HalfAt(ip + "wq_b", kDim, 1024);
        lp.u0 = Vector(ip + "k_norm.weight");
        lp.u1 = Vector(ip + "k_norm.bias");
        lp.u2 = Vector(ip + "q_input_norm.weight");
        lp.u3 = Vector(ip + "q_input_norm.bias");
      } else if (l.kind == '-') {
        const auto fp = p + "ffn.";
        lp.w0 = ViewAt(fp + "w1", kDim, kDense);
        lp.w1 = ViewAt(fp + "w2", kDense, kDim);
      } else if (l.kind == 'E') {
        lp.h0 = HalfAt(p + "gate", kDim, kExperts);
        lp.bias = Bias(p);
        lp.experts = targets_.at(p);
        const auto [m1, m2] = expert_kmasks_.at(p);
        lp.w1_kmask = m1;
        lp.w2_kmask = m2;
        lp.w0 = ViewAt(p + "shared.w1", kDim, kExpert);
        lp.w1 = ViewAt(p + "shared.w2", kExpert, kDim);
        lp.w2 = ViewAt(p + "routed_expert_down_proj", kDim, kRank);
        lp.w3 = ViewAt(p + "routed_expert_up_proj", kRank, kDim);
        lp.u0 = Vector(p + "routed_expert_norm.weight");
      }
    }
  }
  std::array<LayerPlan, kLayers.size()> layer_plans_{};
  const uint16_t *tok_emb_ = nullptr, *readout_logit_ = nullptr, *final_norm_ = nullptr;
  ExpertView output_view_{};
  Buffer panel_, xh_{size_t(groups::kRoutes)*kExpert*2};
  Buffer propose_scratch_;
  propose_head::State propose_state_{};
  PinnedTop2 propose_top2_host_;
};
}  // namespace flash
}  // namespace crucible::nemochonk
#include "flash_prefill.h"
