#pragma once

#include "flash_attention.h"
#include "flash_scan.h"

// Layer-major prompt execution. Exact mode retains the single-row schedule.
namespace crucible::nemochonk::flash {
template<int rows> struct PanelStorage {
  float wide[rows*3*kDim], x[rows*kDim], shortcut[rows*kDim], update[rows*kDim];
  float q[rows*8192], k[rows*kKWidth], v[rows*kVWidth], gate[rows*kGateWidth];
  float beta[rows*120], decay[rows*40], heads[rows*8192];
  float iq[rows*1024], ik[rows*128], iw[rows*8], temp[rows*kDim];
  float logits[rows*kExperts], down[rows*kRank], experts[rows*kTop*kRank];
  // The attention and FFN sublayers never overlap on the default stream.
  union {
    float inner[rows*kTop*kExpert];
    attention::Query queries[attention::kBlock];
  };
  float mixture[rows*kRank], routed[rows*kDim], mix[rows*kTop];
  int ids[rows*kTop];
  groups::Plan plan;
};
using PanelBuffers=PanelStorage<groups::kRows>;
using VerifyBuffers=PanelStorage<kPackedRows>;
// Verification uses only the first 32 rows. Its extra prefix banks fit in
// the same allocation as prompt scratch, including at C=5 and depth 3.
struct VerifySpace {
  VerifyBuffers data;
  alignas(256) float banks[Batch::kExtra][State::kGdpLayers*State::kGdpFloats];
};
static_assert(sizeof(VerifySpace)<=sizeof(PanelBuffers));
static_assert(sizeof(PanelBuffers) < (768ULL<<20));

template <class DstT = float>
static __global__ void __launch_bounds__(256) EmbedWideKernel(
    DstT* dst, const uint16_t* table, const int* tokens, int streams) {
  const size_t row = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int tok = tokens[row];
  const uint16_t raw = table[size_t(tok) * kDim + c];
  if constexpr (std::is_same_v<DstT, uint16_t>) {
    for (int s = 0; s < streams; ++s) dst[(row * streams + s) * kDim + c] = raw;
  } else {
    const float val = UnpackBf(raw);
    for (int s = 0; s < streams; ++s) dst[(row * streams + s) * kDim + c] = val;
  }
}

template <class DstT = float>
static __global__ void __launch_bounds__(256) ScatterWideKernel(
    DstT* dst, const int* rows, const float* src, int streams) {
  const size_t idx = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const size_t row = size_t(rows[idx]);
  const float val = src[idx * kDim + c];
  if constexpr (std::is_same_v<DstT, uint16_t>) {
    const uint16_t bf = fused::PackBf(val);
    for (int s = 0; s < streams; ++s) dst[(row * streams + s) * kDim + c] = bf;
  } else {
    const float rval = RoundBf(val);
    for (int s = 0; s < streams; ++s) dst[(row * streams + s) * kDim + c] = rval;
  }
}

struct DraftGatherArgs {
  int tokens[kPackedRows];
  const float* prev[kPackedRows];
};

static __global__ void __launch_bounds__(256) GatherDraftInputsKernel(
    float* dst_x, float* dst_temp, const uint16_t* table, DraftGatherArgs args) {
  const size_t row = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  dst_x[row * kDim + c] = UnpackBf(table[size_t(args.tokens[row]) * kDim + c]);
  dst_temp[row * kDim + c] = args.prev[row][c];
}

template <class DstT = float>
inline void EmbedPanel(Gpu& w, GpuExecution& exec, DstT* dst, float* staging,
                       std::span<const int> tokens, const std::vector<const float*>& overrides,
                       int first, int streams) {
  const int m = int(tokens.size()) - first;
  if (m <= 0) return;
  for (int i = 0; i < m; ++i)
    Require(tokens[first + i] >= 0 && tokens[first + i] < kVocab, "invalid Flash input");
  auto* tok_dev = reinterpret_cast<int*>(exec.token_ids.Data());
  Buffer::Upload(tok_dev, tokens.data() + first, size_t(m) * sizeof(int));
  EmbedWideKernel<DstT><<<dim3(kDim / 256, m), 256>>>(dst, w.TokEmbeddings(), tok_dev, streams);
  HIP_OK(hipGetLastError());
  if (overrides.empty()) return;
  std::vector<int> ov_rows;
  std::vector<const float*> ov_ptrs;
  for (int i = 0; i < m; ++i) {
    if (const float* p = overrides.at(first + i)) {
      ov_rows.push_back(i);
      ov_ptrs.push_back(p);
    }
  }
  if (ov_rows.empty()) return;
  auto* rows_dev = reinterpret_cast<int*>(exec.override_rows.Data());
  Buffer::Upload(rows_dev, ov_rows.data(), ov_rows.size() * sizeof(int));
  bool contiguous = true;
  for (size_t i = 1; i < ov_ptrs.size(); ++i) {
    if (ov_ptrs[i] != ov_ptrs[0] + i * kDim) { contiguous = false; break; }
  }
  if (contiguous) {
    Buffer::Upload(staging, ov_ptrs[0], ov_ptrs.size() * kDim * sizeof(float));
  } else {
    std::vector<float> flat(ov_ptrs.size() * kDim);
    for (size_t i = 0; i < ov_ptrs.size(); ++i)
      std::copy_n(ov_ptrs[i], kDim, flat.data() + i * kDim);
    Buffer::Upload(staging, flat.data(), flat.size() * sizeof(float));
  }
  ScatterWideKernel<DstT><<<dim3(kDim / 256, int(ov_rows.size())), 256>>>(dst, rows_dev, staging, streams);
  HIP_OK(hipGetLastError());
}

static __global__ void __launch_bounds__(256) JoinTeacher(float* dst, const float* embeds, const float* previous) {
  const int row = blockIdx.y, c = blockIdx.x*256+threadIdx.x;
  dst[2*row*kDim+c] = embeds[row*kDim+c];
  dst[(2*row+1)*kDim+c] = previous[row*kDim+c];
}

static __global__ void BroadcastDraft(float* out,const float* down) {
  const int c=blockIdx.x*256+threadIdx.x;
  out[blockIdx.y*kRank+c]=down[blockIdx.y/kTop*kRank+c];
}

inline void DraftInput(Gpu& w,auto& a,int m) {
  GpuOps::Norm(a.x,a.x,w.Vector("mtp_norm_e"),nullptr,m,kDim,true);
  GpuOps::Norm(a.temp,a.temp,w.Vector("mtp_norm_h"),nullptr,m,kDim,true);
  JoinTeacher<<<dim3(kDim/256,m),256>>>(a.inner,a.x,a.temp);
  HIP_OK(hipGetLastError());
  w.Apply("mtp_linear",a.inner,a.wide,2*kDim,kDim,m);
  GpuOps::Round(a.wide,m*kDim);
  GpuOps::Norm(a.x,a.wide,w.Vector("mtp_layers.0.attention_norm.weight"),nullptr,m,kDim,true);
}
inline void DraftKeys(Gpu& w,auto& a,int m) {
  DraftInput(w,a,m);
  const std::string p="mtp_layers.0.attention.";
  w.Apply(p+"wk",a.x,a.k,kDim,256,m);
  w.Apply(p+"wv",a.x,a.v,kDim,256,m);
  w.Apply(p+"indexer.wk",a.x,a.ik,kDim,128,m);
  GpuOps::Round(a.ik,m*128);
  GpuOps::Norm(a.ik,a.ik,w.Vector(p+"indexer.k_norm.weight"),w.Vector(p+"indexer.k_norm.bias"),m,128);
}

template<class Storage> class PromptPanel {
 public:
  PromptPanel(Gpu& weights, GpuExecution& exec, State& state, int rows, int pos, Storage& data, const Batch* packed)
      : w(weights), runtime(exec), state(state), m(rows), pos(pos), a(data), batch(packed) {}
  void Propose() {
    const std::string p="mtp_layers.0.";
    DraftInput(w,a,m);
    DraftAttention(p+"attention.");
    GpuOps::Add(a.wide,a.wide,a.update,m*kDim,false);
    GpuOps::Norm(a.x,a.wide,w.Vector(p+"ffn_norm.weight"),nullptr,m,kDim,true);
    GpuOps::Round(a.wide,m*kDim);
    DraftMixture(p);
    GpuOps::Add(a.wide,a.wide,a.update,m*kDim,false);
    GpuOps::Norm(runtime.Hidden(),a.wide,w.Vector("mtp_norm"),nullptr,m,kDim,true);
  }
  void Run(std::span<const int> tokens, const std::vector<const float*>& overrides) {
    // Every residual write rounds to BF16. Panels keep the three streams in BF16 to halve DRAM traffic.
    // Small decode batches stay in FP32, where whole-word stores are faster.
    if (batch) RunLayers<float>(tokens, overrides);
    else RunLayers<uint16_t>(tokens, overrides);
  }
 private:
  template <class WideT>
  void RunLayers(std::span<const int> tokens, const std::vector<const float*>& overrides) {
    auto* wide = reinterpret_cast<WideT*>(a.wide);
    EmbedPanel<WideT>(w, runtime, wide, a.q, tokens, overrides, 0, 3);
    {
      const auto& lp0 = w.Plan(0);
      if (lp0.has_shortcut) {
        fused::ReadNormPair<WideT>(a.x, lp0.read_logit, lp0.norm_w,
                                      a.shortcut, lp0.shortcut_read_logit, lp0.shortcut_norm_w, wide, m);
      } else {
        fused::ReadNorm<WideT>(a.x, wide, lp0.read_logit, lp0.norm_w, m);
      }
    }
    for (size_t idx = 0; idx < kLayers.size(); ++idx) {
      const auto& lp = w.Plan(idx);
      switch (lp.kind) {
        case 'M': RecurrentPlan(lp); break;
        case '*': AttentionPlan(lp); break;
        case '-': DensePlan(lp); break;
        case 'E': MixturePlan(lp); break;
      }
      const bool routed_add = (lp.kind == 'E');
      if (idx + 1 < kLayers.size()) {
        const auto& nlp = w.Plan(idx + 1);
        const bool pair = nlp.has_shortcut;
        if (routed_add) {
          if (pair) fused::StepResidualNorm<true,true,WideT>(wide,a.update,a.routed,lp.write_logit,lp.ret_logit,a.x,nlp.read_logit,nlp.norm_w,a.shortcut,nlp.shortcut_read_logit,nlp.shortcut_norm_w,m);
          else      fused::StepResidualNorm<true,false,WideT>(wide,a.update,a.routed,lp.write_logit,lp.ret_logit,a.x,nlp.read_logit,nlp.norm_w,nullptr,nullptr,nullptr,m);
        } else {
          if (pair) fused::StepResidualNorm<false,true,WideT>(wide,a.update,nullptr,lp.write_logit,lp.ret_logit,a.x,nlp.read_logit,nlp.norm_w,a.shortcut,nlp.shortcut_read_logit,nlp.shortcut_norm_w,m);
          else      fused::StepResidualNorm<false,false,WideT>(wide,a.update,nullptr,lp.write_logit,lp.ret_logit,a.x,nlp.read_logit,nlp.norm_w,nullptr,nullptr,nullptr,m);
        }
      } else {
        if (routed_add) fused::StepResidualNorm<true,false,WideT>(wide,a.update,a.routed,lp.write_logit,lp.ret_logit,runtime.Hidden(),w.ReadoutLogit(),w.FinalNorm(),nullptr,nullptr,nullptr,m);
        else            fused::StepResidualNorm<false,false,WideT>(wide,a.update,nullptr,lp.write_logit,lp.ret_logit,runtime.Hidden(),w.ReadoutLogit(),w.FinalNorm(),nullptr,nullptr,nullptr,m);
      }
    }
  }
  void RecurrentPlan(const Gpu::LayerPlan& lp) {
    const int layer = lp.sub_idx;
    if (batch || m<16) w.RecurrentInputsPlan(lp,a.x,a.q,a.k,a.v,a.gate,m);
    else if (m%kExactChunk==0 || m%kExactChunk>=16) w.RecurrentInputsPanelPlan(lp,a.x,a.q,a.k,a.v,a.gate,m);
    else {
      w.ApplyExlView(lp.w0,a.x,a.q,m);
      w.ApplyExlView(lp.w1,a.x,a.k,m);
      w.ApplyExlView(lp.w2,a.x,a.v,m);
      w.ApplyExlView(lp.w3,a.x,a.gate,m);
    }
    const bool half_fast = !NumericsExact() && !batch && m >= 32;
    ProjectHalfPair(a.decay, lp.h0, 40, a.beta, lp.h1, 120, a.x, m, half_fast);
    if (!batch && m>=16) {
      scan::Run(a.heads,a.q,a.k,a.v,a.gate,a.decay,a.beta,lp.u0,lp.u1,lp.u2,
                lp.u3,lp.u4,lp.u5,state.Gdp(layer),m,a.inner);
    } else if (batch) {
      scan::BatchArgs args{};
      const int nslots=int(batch->inputs.size());
      for (int i=0;i<nslots;i++) {
        const auto& bw=batch->windows[i];
        args.slots[i]={bw.first,bw.size,bw.bank,{nullptr,nullptr,nullptr}};
        for (int j=0;j<bw.size && j<3;j++) args.slots[i].snapshots[j]=batch->rows[bw.first+j].snapshot;
      }
      scan::RunBatch(a.heads,a.q,a.k,a.v,a.gate,a.decay,a.beta,lp.u0,lp.u1,lp.u2,
                     lp.u3,lp.u4,lp.u5,args,layer,nslots);
    } else for (int i=0;i<m;++i) {
      auto* bank = state.Gdp(layer);
      runtime.Gdp(a.heads+i*kGateWidth,a.q+i*kQWidth,a.k+i*kKWidth,a.v+i*kVWidth,a.gate+i*kGateWidth,
          a.decay+i*40,a.beta+i*120,lp.u0,lp.u1,lp.u2,lp.u3,lp.u4,lp.u5,bank);
      runtime.Capture(i,layer,bank);
    }
    w.ApplyExlView(lp.w4,a.heads,a.update,m,batch!=nullptr);
  }
  void AttentionPlan(const Gpu::LayerPlan& lp) {
    const int layer = lp.sub_idx;
    if (batch || m<16) w.DsaInputsPlan(lp,a.x,a.q,a.k,a.v,m);
    else if (m%kExactChunk==0 || m%kExactChunk>=16) w.DsaInputsPanelPlan(lp,a.x,a.q,a.k,a.v,m);
    else {
      w.ApplyExlView(lp.w0,a.x,a.q,m,batch!=nullptr);
      w.ApplyExlView(lp.w1,a.x,a.k,m,batch!=nullptr);
      w.ApplyExlView(lp.w2,a.x,a.v,m,batch!=nullptr);
    }
    fused::RoundQkv(a.q,a.k,a.v,m);
    const bool half_fast = !NumericsExact() && !batch && m >= 32;
    ProjectHalf(a.ik,a.x,lp.h0,kDim,128,m,half_fast);
    fused::RoundLayerNorm128(a.ik,lp.u0,lp.u1,m);
    bool indexed=!batch && pos+m>dsa_detail::topk;
    if (batch) for (int i=0;i<m;i++) indexed |= batch->rows[i].pos>=dsa_detail::topk;
    if (indexed) {
      GpuOps::Norm(a.temp,a.x,lp.u2,lp.u3,m,kDim);
      if (lp.idx_wq_b_is_exl) w.ApplyExlView(lp.w4,a.temp,a.iq,m,batch!=nullptr);
      else ProjectHalf(a.iq,a.temp,lp.h2,kDim,1024,m,half_fast);
      ProjectHalf(a.iw,a.x,lp.h1,kDim,8,m,half_fast);
      GpuOps::Round(a.iq,m*1024);
      GpuOps::Round(a.iw,m*8);
    }
    if (!batch && m>=2 && pos+m<=attention::kPanelContext) {
      auto** table=reinterpret_cast<void**>(runtime.segments.Data())+layer*GpuExecution::kStride;
      attention::Panel(a.heads,a.q,a.k,a.v,a.iq,a.ik,a.iw,table,reinterpret_cast<int32_t*>(runtime.pages.Data()),
                       a.queries,pos,m,!NumericsExact() && m>=16);
    } else if (batch && !indexed && m<=kPackedRows) {
      auto** table=reinterpret_cast<void**>(runtime.segments.Data())+layer*GpuExecution::kStride;
      attention::DecodeBatchArgs dargs{};
      int max_pos=0;
      for (int i=0;i<m;++i) {
        dargs.pos[i]=batch->rows[i].pos;
        dargs.page_off[i]=batch->windows[batch->rows[i].window].pages;
        if (dargs.pos[i]>max_pos) max_pos=dargs.pos[i];
      }
      attention::DecodeBatch(a.heads,a.q,a.k,a.v,a.ik,table,reinterpret_cast<int32_t*>(runtime.pages.Data()),
                             a.queries,dargs,m,max_pos);
    } else {
      for (int i=0;i<m;++i)
        runtime.Dsa<false>(a.heads+i*8192,a.q+i*8192,a.k+i*256,a.v+i*256,a.iq+i*1024,a.ik+i*128,
                           a.iw+i*8,state,layer,batch ? batch->rows[i].pos : pos+i,
                           batch ? batch->windows[batch->rows[i].window].pages : 0);
    }
    w.ApplyExlView(lp.w3,a.heads,a.update,m,batch!=nullptr);
  }
  void DensePlan(const Gpu::LayerPlan& lp) {
    if (!batch && m >= 16 && (m % kExactChunk == 0 || m % kExactChunk >= 16) &&
        (lp.w0.k == 35 || lp.w0.k == 5 || lp.w0.k == 6)) {
      w.PanelFfnPairPlan(lp, a.x, a.update, m);
      return;
    }
    w.ApplyExlView(lp.w0,a.x,a.inner,m,batch!=nullptr);
    fused::Activate(a.inner,m*kDense,false);
    w.ApplyExlView(lp.w1,a.inner,a.update,m,batch!=nullptr);
  }
  void MixturePlan(const Gpu::LayerPlan& lp) {
    const bool half_fast = !NumericsExact() && !batch && m >= 32;
    ProjectHalf(a.logits,a.shortcut,lp.h0,kDim,kExperts,m,half_fast);
    auto* exp_bf = reinterpret_cast<uint16_t*>(a.experts);
    if (batch || m<16) {
      w.MoePreInputsPlan(lp,a.x,a.shortcut,a.q,a.down,m);
      fused::Activate(a.q,m*kExpert,false);
      RankLogits<<<m,kExperts>>>({a.ids,a.mix,a.logits,lp.bias},kTop,kTop,kTop);
      HIP_OK(hipGetLastError());
      w.GroupedBf(lp,&a.plan,a.ids,m,a.down,a.inner,exp_bf,batch!=nullptr);
      fused::MixNorm<uint16_t>(a.mixture,exp_bf,a.mix,lp.u0,m);
      w.MoePostInputsPlan(lp,a.q,a.mixture,a.update,a.routed,m);
      return;
    }
    w.ApplyExlView(lp.w2,a.shortcut,a.down,m,false);
    RankLogits<<<m,kExperts>>>({a.ids,a.mix,a.logits,lp.bias},kTop,kTop,kTop);
    HIP_OK(hipGetLastError());
    w.GroupedBf(lp,&a.plan,a.ids,m,a.down,a.inner,exp_bf,false);
    fused::MixNorm<uint16_t>(a.mixture,exp_bf,a.mix,lp.u0,m);
    w.ApplyExlView(lp.w3,a.mixture,a.routed,m,false);
    if (m % kExactChunk == 0 || m % kExactChunk >= 16) {
      w.PanelFfnPairPlan(lp, a.x, a.update, m);
    } else {
      w.ApplyExlView(lp.w0,a.x,a.inner,m,false);
      fused::Activate(a.inner,m*kExpert,false);
      w.ApplyExlView(lp.w1,a.inner,a.update,m,false);
    }
  }
  void DraftAttention(const std::string& p) {
    const bool decode = batch!=nullptr;
    w.Apply(p+"wq",a.x,a.q,kDim,8192,m,decode);
    w.Apply(p+"wk",a.x,a.k,kDim,256,m,decode);
    w.Apply(p+"wv",a.x,a.v,kDim,256,m,decode);
    fused::RoundQkv(a.q,a.k,a.v,m);
    const auto idx = p+"indexer.";
    w.Apply(idx+"wk",a.x,a.ik,kDim,128,m,decode);
    fused::RoundLayerNorm128(a.ik,w.Vector(idx+"k_norm.weight"),w.Vector(idx+"k_norm.bias"),m);
    bool indexed=!batch && pos+m>dsa_detail::topk;
    if (batch) for (int i=0;i<m;i++) indexed |= batch->rows[i].pos>=dsa_detail::topk;
    if (indexed) {
      GpuOps::Norm(a.temp,a.x,w.Vector(idx+"q_input_norm.weight"),w.Vector(idx+"q_input_norm.bias"),m,kDim);
      w.Apply(idx+"wq_b",a.temp,a.iq,kDim,1024,m,decode);
      w.Apply(idx+"weights_proj",a.x,a.iw,kDim,8,m,decode);
      GpuOps::Round(a.iq,m*1024);
      GpuOps::Round(a.iw,m*8);
    }
    for (int i=0;i<m;++i)
      runtime.Dsa<true>(a.heads+i*8192,a.q+i*8192,a.k+i*256,a.v+i*256,a.iq+i*1024,a.ik+i*128,
                        a.iw+i*8,state,State::kDraftLayer,batch ? batch->rows[i].pos : pos+i,
                        batch ? batch->windows[batch->rows[i].window].pages : 0);
    w.Apply(p+"wo",a.heads,a.update,8192,kDim,m,decode);
    GpuOps::Round(a.update,m*kDim);
  }
  // The draft has no shortcut norm: its routed and shared experts read the same input.
  void DraftMixture(const std::string& p) {
    const bool decode = batch!=nullptr;
    w.Apply(p+"gate",a.x,a.logits,kDim,kExperts,m,decode);
    w.Apply(p+"routed_expert_down_proj",a.x,a.down,kDim,kRank,m,decode);
    RankLogits<<<m,kExperts>>>({a.ids,a.mix,a.logits,w.Bias(p)},kTop,kTop,kTop);
    HIP_OK(hipGetLastError());
    BroadcastDraft<<<dim3(kRank/256,m*kTop),256>>>(a.experts,a.down);
    HIP_OK(hipGetLastError());
    w.DraftExperts(a.experts,a.inner,a.ids,m*kTop);
    fused::MixNorm(a.mixture,a.experts,a.mix,w.Vector(p+"routed_expert_norm.weight"),m);
    w.Apply(p+"routed_expert_up_proj",a.mixture,a.routed,kRank,kDim,m,decode);
    w.Apply(p+"shared.w1",a.x,a.inner,kDim,kExpert,m,decode);
    fused::Activate(a.inner,m*kExpert,false);
    w.Apply(p+"shared.w2",a.inner,a.update,kExpert,kDim,m,decode);
    GpuOps::Round(a.update,m*kDim);
    GpuOps::Round(a.routed,m*kDim);
    GpuOps::Add(a.update,a.update,a.routed,m*kDim,true);
  }
  Gpu& w;
  GpuExecution& runtime;
  State& state;
  int m, pos;
  Storage& a;
  const Batch* batch;
};

inline void Gpu::AllocatePanel() { panel_.Allocate(sizeof(PanelBuffers)); }
inline void Gpu::GdpScalar(float* heads, const float* q, const float* k, const float* v, const float* gate,
                           const float* decay, const float* beta, const uint16_t* qc, const uint16_t* kc,
                           const uint16_t* vc, const uint16_t* a_log, const uint16_t* dt_bias,
                           const uint16_t* norm, float* bank) const {
  scan::RunScalar(heads, q, k, v, gate, decay, beta, qc, kc, vc, a_log, dt_bias, norm, bank);
}
inline void Gpu::DsaScalar(GpuExecution& exec, int layer, int pos, float* heads, const float* q,
                           const float* k, const float* v, const float* ik) const {
  auto** table = reinterpret_cast<void**>(exec.segments.Data()) + layer * GpuExecution::kStride;
  auto* queries = reinterpret_cast<VerifySpace*>(panel_.Data())->data.queries;
  attention::DecodeBatchArgs dargs{};
  dargs.pos[0] = pos;
  dargs.page_off[0] = 0;
  attention::DecodeBatch(heads, q, k, v, ik, table, reinterpret_cast<int32_t*>(exec.pages.Data()), queries, dargs, 1, pos);
}

// Committed draft rows need only the cache. Their queries and FFN outputs
// never feed another step. Each input is paired with the previous target.
inline void Gpu::Teach(GpuExecution& exec, std::span<const int> tokens, int pos, int capacity,
                       const std::vector<const float*>& overrides) {
  CheckPass(tokens,pos,capacity,groups::kRows);
  const int first = pos ? 0 : 1;
  const int m = int(tokens.size())-first;
  if (!m) return;
  auto& a = *reinterpret_cast<PanelBuffers*>(panel_.Data());
  EmbedPanel(*this, exec, a.x, a.q, tokens, overrides, first, 1);
  if (pos) exec.Copy(a.temp,exec.Work()->previous,kDim);
  if (m>int(pos>0)) exec.Copy(a.temp+int(pos>0)*kDim,exec.Hidden(),(m-int(pos>0))*kDim);
  DraftKeys(*this,a,m);
  auto** table = reinterpret_cast<void**>(exec.segments.Data()) + State::kDraftLayer*GpuExecution::kStride;
  gpu_flash_teach(a.k,a.v,a.ik,table,reinterpret_cast<int32_t*>(exec.pages.Data()),pos+first-1,m);
}

inline void Gpu::PrepareRollback(Batch& batch) {
  auto* space=reinterpret_cast<VerifySpace*>(panel_.Data());
  for (int i=0;i<batch.count;i++) {
    auto& row=batch.rows[i];
    if (row.capture==-2) row.snapshot=batch.windows[row.window].spare;
    if (row.capture>=0) row.snapshot=space->banks[row.capture];
  }
}

inline void Gpu::DraftRows(GpuExecution& exec, State& state, const Batch& batch) {
  auto& a=reinterpret_cast<VerifySpace*>(panel_.Data())->data;
  DraftGatherArgs gather{};
  for (int i=0;i<batch.count;i++) {
    const auto& row=batch.rows[i];
    gather.tokens[i]=batch.tokens[i];
    gather.prev[i]=row.previous<0 ? batch.windows[row.window].anchor : exec.Hidden()+size_t(row.previous)*kDim;
  }
  GatherDraftInputsKernel<<<dim3(kDim/256,batch.count),256>>>(a.x,a.temp,Vector("tok_embeddings.weight"),gather);
  HIP_OK(hipGetLastError());
  // Gather every surviving predecessor before reusing Hidden for the new step.
  PromptPanel(*this,exec,state,batch.count,0,a,&batch).Propose();
}

inline void Gpu::TeachCommitted(GpuExecution& exec, const Batch& batch) {
  auto& a=reinterpret_cast<VerifySpace*>(panel_.Data())->data;
  DraftGatherArgs gather{};
  int n=0;
  for (size_t i=0;i<batch.inputs.size();i++) {
    const auto& r=batch.inputs[i];
    if (!r.mtp) continue;
    const auto& w=batch.windows[i];
    // Propose step 0 already computed and wrote draft KV row r.pos-1 from w.anchor.
    const int start_j=(w.depth>0 && r.pos>0) ? 1 : int(r.pos==0);
    for (int j=start_j;j<w.kept;j++,n++) {
      gather.tokens[n]=batch.tokens[w.first+j];
      gather.prev[n]=j ? exec.Hidden()+size_t(w.first+j-1)*kDim : w.anchor;
    }
  }
  if (!n) return;
  GatherDraftInputsKernel<<<dim3(kDim/256,n),256>>>(a.x,a.temp,Vector("tok_embeddings.weight"),gather);
  HIP_OK(hipGetLastError());
  DraftKeys(*this,a,n);
  auto** table=reinterpret_cast<void**>(exec.segments.Data())+State::kDraftLayer*GpuExecution::kStride;
  int off=0;
  for (size_t i=0;i<batch.inputs.size();i++) {
    const auto& r=batch.inputs[i];
    const auto& w=batch.windows[i];
    const int start_j=(w.depth>0 && r.pos>0) ? 1 : int(r.pos==0);
    const int count=w.kept-start_j;
    if (!r.mtp || count<=0) continue;
    const int teach_pos=r.pos==0 ? 0 : (r.pos-1+start_j);
    gpu_flash_teach(a.k+off*256,a.v+off*256,a.ik+off*128,table,
                    reinterpret_cast<int32_t*>(exec.pages.Data())+w.pages,teach_pos,count);
    off+=count;
  }
}

inline void Gpu::Panel(GpuExecution& exec, State& state, std::span<const int> tokens, int pos,
                       const std::vector<const float*>& overrides, const Batch* batch) {
  if (batch) {
    auto& a=reinterpret_cast<VerifySpace*>(panel_.Data())->data;
    PromptPanel(*this,exec,state,int(tokens.size()),pos,a,batch).Run(tokens,overrides);
  } else {
    auto& a=*reinterpret_cast<PanelBuffers*>(panel_.Data());
    PromptPanel(*this,exec,state,int(tokens.size()),pos,a,nullptr).Run(tokens,overrides);
  }
}
}  // namespace crucible::nemochonk::flash
