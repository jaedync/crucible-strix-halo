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
  static void MixNorm(float* dst, const float* experts, const float* mix, const uint16_t* norm_w, int rows) {
    fused::MixNorm(dst, experts, mix, norm_w, rows);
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
  void Begin(const State& state, int end) {
    captured_ = 0;
    const int last = state.HasDraft() ? State::kDraftLayer : State::kDsaLayers-1;
    const size_t n = (end+63)/64;
    Require(n <= state.BoundPageCount(), "Flash attention exceeds the bound page table");
    Buffer::Upload(pages.Data(),state.PageIds(),n*sizeof(int32_t));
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
    Buffer::Upload(pages.Data(),ids.data(),ids.size()*sizeof(int32_t));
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
  size_t last_seg_n_ = 0;
  Buffer dsa, pages, segments{sizeof(table)}, workspace{sizeof(Scratch)}, indices{kMaxRouteK*sizeof(int)};
  Buffer hidden{size_t(kDim)*groups::kRows*sizeof(float)}, saved_;
  Buffer scores_{size_t(kPackedRows)*kVocab*sizeof(float)};
  Buffer token_ids{size_t(groups::kRows)*sizeof(int)}, override_rows{size_t(groups::kRows)*sizeof(int)};

  int captured_ = 0;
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
  Gpu(const std::string& root, bool draft, const std::string& mtp, const std::string& tower)
      : Host(root,draft,mtp,tower) {
    for (const auto& [key,v] : Vectors()) vectors_[key] = Store(v,VectorLength(key));
    for (const auto& [key,v] : Biases()) biases_[key] = Store(v,kExperts);
    if (HasVision()) BindVision([&](const std::string& key) { return Vector(key); });
    UploadMatrices();
    ExpertTables(draft);
    ReleaseMappings();
    if (HasVision()) vision_workspace_.Init(kDim);
    AllocatePanel();
    propose_scratch_.Allocate(size_t(kMaxSlots) * sizeof(propose_head::Top2Result) + 64);
    propose_state_.top2_dev = reinterpret_cast<propose_head::Top2Result*>(propose_scratch_.Data());
  }
  const uint16_t* Vector(const std::string& key) const { return vectors_.at(key); }
  const float* Bias(const std::string& key) const { return biases_.at(key); }
  void Embed(float* x, int token) const {
    vector_ops::Gpu::Each(kDim,Expand{x,Vector("tok_embeddings.weight")+size_t(token)*kDim});
  }
  std::vector<float> Image(const uint8_t* rgb, int h, int w) {
    return gpu::GpuEncodeVisionImage(vision,vision_workspace_,rgb,h,w,kVisionLayers,kVisionHidden,kVisionHeads,kVisionInner,kDim);
  }
  void Experts(const std::string& p, const int* ids, int count, const float* x, float* y, bool draft) const {
    float* mid = reinterpret_cast<float*>(intermediate_.Data());
    if (draft) {
      const auto* t = draft_table_;
      gpu_experts(mid,x,t,t+kExperts,ids,count,kExpert,kRank,true);
      GpuOps::Activate(mid,count*kExpert,true);
      gpu_experts(y,mid,t+2*kExperts,t+3*kExperts,ids,count,kRank,kExpert,false);
    } else {
      const auto* t = targets_.at(p);
      GpuExpertPair(y,x,t,t+kExperts,ids,count,reinterpret_cast<uint16_t*>(mid),xh_.Data());
    }
  }
  void Grouped(const std::string& key, groups::Plan* plan, const int* ids, int rows,
               const float* x, float* middle, float* output, bool decode) const {
    const bool full_panel = !decode && !NumericsExact() && rows >= 32;
    groups::Run(plan,targets_.at(key),ids,rows,kTop,x,middle,reinterpret_cast<uint16_t*>(xh_.Data()),output,decode,full_panel);
  }
  // Proposal IDs only. Whole 128-channel output transforms are independent;
  // the verifier still scores the full vocabulary before any acceptance.
  static constexpr int kProposalRows=kVocab/4;
  static_assert(kProposalRows%linear_gpu::kBlock==0);
  void ProposeHead(float* y,const float* x,int rows) const {
    const auto& w=MatrixAt("output");
    const auto& p=projections_.at(&w);
    const auto* tiles=reinterpret_cast<const uint32_t*>(p.data);
    if (packed::Use(rows,kDim,kProposalRows))
      packed::Linear(y,x,tiles,p.su,p.sv,rows,kDim,kProposalRows,w.k,reinterpret_cast<uint32_t*>(xh_.Data()));
    else
      GpuLinear(y,x,tiles,p.su,p.sv,rows,kDim,kProposalRows,w.k,xh_.Data());
  }
  void ProposeTop2(int* tops, float* leads, const float* x, float* scores_buf, int rows) const {
    Require(rows > 0 && rows <= kMaxSlots, "Flash proposal batch out of range");
    std::array<propose_head::Top2Result, kMaxSlots> out{};
    ProposeHead(scores_buf, x, rows);
    propose_head::ExactTop2Kernel<<<rows, 256>>>(scores_buf, kProposalRows, propose_state_.top2_dev);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(out.data(), propose_state_.top2_dev, size_t(rows) * sizeof(propose_head::Top2Result), hipMemcpyDeviceToHost));
    for (int i = 0; i < rows; ++i) { tops[i] = out[i].top; leads[i] = out[i].lead; }
  }
  void EmbedWide1(float* dst, int token) const {
    fused::EmbedWide1(dst, Vector("tok_embeddings.weight"), token);
  }

  void GdpScalar(float* heads, const float* q, const float* k, const float* v, const float* gate,
                 const float* decay, const float* beta, const uint16_t* qc, const uint16_t* kc,
                 const uint16_t* vc, const uint16_t* a_log, const uint16_t* dt_bias,
                 const uint16_t* norm, float* bank) const;
  void DsaScalar(GpuExecution& exec, int layer, int pos, float* heads, const float* q,
                 const float* k, const float* v, const float* ik) const;
  void RecurrentHalfInputs(const std::string& p,const float* x,float* decay,float* beta,int rows,bool decode) const {
    const bool fast = !NumericsExact() && !decode && rows >= 32;
    if (rows < 16 || decode || fast) {
      const auto& wd = MatrixAt(p+"w_decay");
      const auto& wb = MatrixAt(p+"w_beta");
      Require(wd.in==kDim && wd.out==40 && wd.k<0 && wb.in==kDim && wb.out==120 && wb.k<0, "invalid Flash half pair");
      ProjectHalfPair(decay, reinterpret_cast<const __half*>(projections_.at(&wd).data), 40,
                      beta, reinterpret_cast<const __half*>(projections_.at(&wb).data), 120, x, rows, fast);
      return;
    }
    Apply(p+"w_decay",x,decay,kDim,40,rows,decode);
    Apply(p+"w_beta",x,beta,kDim,120,rows,decode);
  }
  ExpertView ViewAt(const std::string& key, int in, int out) const {
    const auto& w=MatrixAt(key);
    Require(w.in==in && w.out==out && w.k>0, "invalid Flash bundle matrix");
    const auto& a=projections_.at(&w);
    return {reinterpret_cast<const uint32_t*>(a.data),a.su,a.sv,w.in,w.out,w.k};
  }
  void RecurrentInputsPanel(const std::string& p,const float* x,float* q,float* k,float* v,float* gate,int rows) const {
    const ExpertView views[4] = {
      ViewAt(p+"wq",kDim,kQWidth), ViewAt(p+"wk",kDim,kKWidth),
      ViewAt(p+"wv",kDim,kVWidth), ViewAt(p+"wo_gate",kDim,kGateWidth)
    };
    float* const ys[4] = {q, k, v, gate};
    GpuPanelMulti<4>(views, ys, x, rows, reinterpret_cast<uint16_t*>(xh_.Data()));
  }
  void DsaInputsPanel(const std::string& p,const float* x,float* q,float* k,float* v,int rows) const {
    const ExpertView views[3] = {
      ViewAt(p+"wq",kDim,8192), ViewAt(p+"wk",kDim,256), ViewAt(p+"wv",kDim,256)
    };
    float* const ys[3] = {q, k, v};
    GpuPanelMulti<3>(views, ys, x, rows, reinterpret_cast<uint16_t*>(xh_.Data()));
  }
  void RecurrentInputs(const std::string& p,const float* x,float* q,float* k,float* v,float* gate,int rows) const {
    linear_gpu::Bundle bundle{{},{q,k,v,gate}};
    bundle.views[0]=ViewAt(p+"wq",kDim,kQWidth);
    bundle.views[1]=ViewAt(p+"wk",kDim,kKWidth);
    bundle.views[2]=ViewAt(p+"wv",kDim,kVWidth);
    bundle.views[3]=ViewAt(p+"wo_gate",kDim,kGateWidth);
    linear_gpu::RunBundle(bundle,x,rows,reinterpret_cast<uint32_t*>(xh_.Data()));
  }
  void DsaInputs(const std::string& p,const float* x,float* q,float* k,float* v,int rows) const {
    linear_gpu::MultiBundle mb{};
    mb.count=3;
    mb.views[0]=ViewAt(p+"wq",kDim,8192); mb.inputs[0]=x; mb.outputs[0]=q;
    mb.views[1]=ViewAt(p+"wk",kDim,256);  mb.inputs[1]=x; mb.outputs[1]=k;
    mb.views[2]=ViewAt(p+"wv",kDim,256);  mb.inputs[2]=x; mb.outputs[2]=v;
    linear_gpu::RunMultiBundle(mb,rows,reinterpret_cast<uint32_t*>(xh_.Data()));
  }
  void MoePreInputs(const std::string& p,const float* x_shared,const float* x_routed,
                    float* shared_mid,float* down,int rows) const {
    linear_gpu::MultiBundle mb{};
    mb.count=2;
    mb.views[0]=ViewAt(p+"shared.w1",kDim,kExpert);             mb.inputs[0]=x_shared; mb.outputs[0]=shared_mid;
    mb.views[1]=ViewAt(p+"routed_expert_down_proj",kDim,kRank); mb.inputs[1]=x_routed; mb.outputs[1]=down;
    linear_gpu::RunMultiBundle(mb,rows,reinterpret_cast<uint32_t*>(xh_.Data()));
  }
  void MoePostInputs(const std::string& p,const float* shared_mid,const float* mixture,
                     float* update,float* routed,int rows) const {
    if (rows<=2) {
      linear_gpu::MultiBundle mb{};
      mb.count=2;
      mb.views[0]=ViewAt(p+"shared.w2",kExpert,kDim);           mb.inputs[0]=shared_mid; mb.outputs[0]=update;
      mb.views[1]=ViewAt(p+"routed_expert_up_proj",kRank,kDim); mb.inputs[1]=mixture;    mb.outputs[1]=routed;
      linear_gpu::RunMultiBundle(mb,rows,reinterpret_cast<uint32_t*>(xh_.Data()));
      return;
    }
    Apply(p+"shared.w2",shared_mid,update,kExpert,kDim,rows,true);
    Apply(p+"routed_expert_up_proj",mixture,routed,kRank,kDim,rows,true);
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
      for (int i=0;i<2*kExperts;++i) {
        auto key=prefix+"experts."+std::to_string(i%kExperts)+(i<kExperts ? ".w1" : ".w2");
        const auto& w=MatrixAt(key);
        const auto& p=projections_.at(&w);
        table[i]={reinterpret_cast<const uint32_t*>(p.data),p.su,p.sv,w.in,w.out,w.k};
      }
      targets_[prefix]=Store(table.data(),table.size());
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
  const uint8_t* const* draft_table_ = nullptr;
  Buffer intermediate_{size_t(kMaxRouteK)*kExpert*sizeof(float)};
  std::unordered_map<const Matrix*,Projection> projections_;
  std::unordered_map<std::string,const uint16_t*> vectors_;
  std::unordered_map<std::string,const float*> biases_;
  gpu::VisionGpuWorkspace vision_workspace_;
  Buffer panel_, xh_{size_t(groups::kRoutes)*kExpert*2};
  Buffer propose_scratch_;
  propose_head::State propose_state_{};
};
}  // namespace flash
}  // namespace crucible::nemochonk
#include "flash_prefill.h"
