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

static __global__ void __launch_bounds__(256) EmbedWideKernel(
    float* dst, const uint16_t* table, const int* tokens, int streams) {
  const size_t row = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int tok = tokens[row];
  const float val = UnpackBf(table[size_t(tok) * kDim + c]);
  for (int s = 0; s < streams; ++s) dst[(row * streams + s) * kDim + c] = val;
}

static __global__ void __launch_bounds__(256) ScatterWideKernel(
    float* dst, const int* rows, const float* src, int streams) {
  const size_t idx = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  const size_t row = size_t(rows[idx]);
  const float val = RoundBf(src[idx * kDim + c]);
  for (int s = 0; s < streams; ++s) dst[(row * streams + s) * kDim + c] = val;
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

inline void EmbedPanel(Gpu& w, GpuExecution& exec, float* dst, float* staging,
                       std::span<const int> tokens, const std::vector<const float*>& overrides,
                       int first, int streams) {
  const int m = int(tokens.size()) - first;
  if (m <= 0) return;
  for (int i = 0; i < m; ++i)
    Require(tokens[first + i] >= 0 && tokens[first + i] < kVocab, "invalid Flash input");
  auto* tok_dev = reinterpret_cast<int*>(exec.token_ids.Data());
  Buffer::Upload(tok_dev, tokens.data() + first, size_t(m) * sizeof(int));
  EmbedWideKernel<<<dim3(kDim / 256, m), 256, 0, g_flash_stream>>>(dst, w.Vector("tok_embeddings.weight"), tok_dev, streams);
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
  ScatterWideKernel<<<dim3(kDim / 256, int(ov_rows.size())), 256>>>(dst, rows_dev, staging, streams);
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
    Attention<true>(p+"attention.",State::kDraftLayer);
    GpuOps::Add(a.wide,a.wide,a.update,m*kDim,false);
    GpuOps::Norm(a.x,a.wide,w.Vector(p+"ffn_norm.weight"),nullptr,m,kDim,true);
    GpuOps::Round(a.wide,m*kDim);
    Mixture(p,true);
    GpuOps::Add(a.wide,a.wide,a.update,m*kDim,false);
    GpuOps::Norm(runtime.Hidden(),a.wide,w.Vector("mtp_norm"),nullptr,m,kDim,true);
  }
  void Run(std::span<const int> tokens, const std::vector<const float*>& overrides) {
    EmbedPanel(w, runtime, a.wide, a.q, tokens, overrides, 0, 3);
    int gdp = 0, dsa = 0;
    const auto layers = Layers();
    struct LayerNames { std::string p, stem, conn; };
    auto layer_names = [](const auto& l) {
      const auto p = l.Prefix(false);
      const auto stem = p + (l.kind=='E' || l.kind=='-' ? "ffn" : "attention");
      return LayerNames{p, stem, stem + "_connection."};
    };
    {
      const auto [p0, stem0, conn0] = layer_names(layers[0]);
      if (kLayers.size() > 1 && kLayers[1] == 'E') {
        fused::ReadNormPair(a.x, w.Vector(conn0+"reader.read_logit"), w.Vector(stem0+"_norm.weight"),
                            a.shortcut, w.Vector(p0+"shortcut_moe_reader.read_logit"),
                            w.Vector(p0+"shortcut_moe_pre_norm.weight"), a.wide, m);
      } else {
        fused::ReadNorm(a.x, a.wide, w.Vector(conn0+"reader.read_logit"), w.Vector(stem0+"_norm.weight"), m);
      }
    }
    for (size_t idx = 0; idx < kLayers.size(); ++idx) {
      const auto l = layers[idx];
      const auto [p, stem, conn] = layer_names(l);
      switch (l.kind) {
        case 'M': Recurrent(p+"attention.",gdp++); break;
        case '*': Attention(p+"attention.",dsa++); break;
        case '-': Dense(p+"ffn.",kDense,false); break;
        case 'E': Mixture(p,false,false); break;
      }
      const uint16_t* wl = w.Vector(conn+"writer.write_logit");
      const uint16_t* rl = w.Vector(conn+"writer.retention_logit");
      const bool routed_add = (l.kind == 'E');
      if (idx + 1 < kLayers.size()) {
        const auto nl = layers[idx + 1];
        const auto [np, nstem, nconn] = layer_names(nl);
        const uint16_t* r0 = w.Vector(nconn+"reader.read_logit");
        const uint16_t* n0 = w.Vector(nstem+"_norm.weight");
        const bool pair = (idx + 2 < kLayers.size() && kLayers[idx + 2] == 'E');
        const uint16_t* r1 = pair ? w.Vector(np+"shortcut_moe_reader.read_logit") : nullptr;
        const uint16_t* n1 = pair ? w.Vector(np+"shortcut_moe_pre_norm.weight") : nullptr;
        if (routed_add) {
          if (pair) fused::StepResidualNorm<true,true>(a.wide,a.update,a.routed,wl,rl,a.x,r0,n0,a.shortcut,r1,n1,m);
          else      fused::StepResidualNorm<true,false>(a.wide,a.update,a.routed,wl,rl,a.x,r0,n0,nullptr,nullptr,nullptr,m);
        } else {
          if (pair) fused::StepResidualNorm<false,true>(a.wide,a.update,nullptr,wl,rl,a.x,r0,n0,a.shortcut,r1,n1,m);
          else      fused::StepResidualNorm<false,false>(a.wide,a.update,nullptr,wl,rl,a.x,r0,n0,nullptr,nullptr,nullptr,m);
        }
      } else {
        const uint16_t* r0 = w.Vector("wide_residual_readout.read_logit");
        const uint16_t* n0 = w.Vector("norm.weight");
        if (routed_add) fused::StepResidualNorm<true,false>(a.wide,a.update,a.routed,wl,rl,runtime.Hidden(),r0,n0,nullptr,nullptr,nullptr,m);
        else            fused::StepResidualNorm<false,false>(a.wide,a.update,nullptr,wl,rl,runtime.Hidden(),r0,n0,nullptr,nullptr,nullptr,m);
      }
    }
  }
 private:
  void Wide(float* dst, const std::string& read, const std::string& norm) {
    GpuOps::Read(dst,a.wide,w.Vector(read),m,kDim);
    GpuOps::Norm(dst,dst,w.Vector(norm),nullptr,m,kDim);
  }
  void Recurrent(const std::string& p, int layer) {
    if (batch || m<16) w.RecurrentInputs(p,a.x,a.q,a.k,a.v,a.gate,m);
    else if (m%kExactChunk==0 || m%kExactChunk>=16) w.RecurrentInputsPanel(p,a.x,a.q,a.k,a.v,a.gate,m);
    else {
      w.Apply(p+"wq",a.x,a.q,kDim,kQWidth,m);
      w.Apply(p+"wk",a.x,a.k,kDim,kKWidth,m);
      w.Apply(p+"wv",a.x,a.v,kDim,kVWidth,m);
      w.Apply(p+"wo_gate",a.x,a.gate,kDim,kGateWidth,m);
    }
    w.RecurrentHalfInputs(p,a.x,a.decay,a.beta,m,batch!=nullptr);
    if (!batch && m>=16) {
      scan::Run(a.heads,a.q,a.k,a.v,a.gate,a.decay,a.beta,w.Vector(p+"qc"),w.Vector(p+"kc"),w.Vector(p+"vc"),
                w.Vector(p+"A_log"),w.Vector(p+"dt_bias"),w.Vector(p+"o_norm"),state.Gdp(layer),m,a.inner);
    } else if (batch) {
      scan::BatchArgs args{};
      const int nslots=int(batch->inputs.size());
      for (int i=0;i<nslots;i++) {
        const auto& bw=batch->windows[i];
        args.slots[i]={bw.first,bw.size,bw.bank,{nullptr,nullptr,nullptr}};
        for (int j=0;j<bw.size && j<3;j++) args.slots[i].snapshots[j]=batch->rows[bw.first+j].snapshot;
      }
      scan::RunBatch(a.heads,a.q,a.k,a.v,a.gate,a.decay,a.beta,w.Vector(p+"qc"),w.Vector(p+"kc"),w.Vector(p+"vc"),
                     w.Vector(p+"A_log"),w.Vector(p+"dt_bias"),w.Vector(p+"o_norm"),args,layer,nslots);
    } else for (int i=0;i<m;++i) {
      auto* bank = state.Gdp(layer);
      runtime.Gdp(a.heads+i*kGateWidth,a.q+i*kQWidth,a.k+i*kKWidth,a.v+i*kVWidth,a.gate+i*kGateWidth,
          a.decay+i*40,a.beta+i*120,w.Vector(p+"qc"),w.Vector(p+"kc"),w.Vector(p+"vc"),
          w.Vector(p+"A_log"),w.Vector(p+"dt_bias"),w.Vector(p+"o_norm"),bank);
      runtime.Capture(i,layer,bank);
    }
    w.Apply(p+"wo",a.heads,a.update,kGateWidth,kDim,m,batch!=nullptr);
  }
  template<bool Draft=false> void Attention(const std::string& p, int layer) {
    if (!Draft && (batch || m<16)) w.DsaInputs(p,a.x,a.q,a.k,a.v,m);
    else if (!Draft && (m%kExactChunk==0 || m%kExactChunk>=16)) w.DsaInputsPanel(p,a.x,a.q,a.k,a.v,m);
    else {
      w.Apply(p+"wq",a.x,a.q,kDim,8192,m,batch!=nullptr);
      w.Apply(p+"wk",a.x,a.k,kDim,256,m,batch!=nullptr);
      w.Apply(p+"wv",a.x,a.v,kDim,256,m,batch!=nullptr);
    }
    fused::RoundQkv(a.q,a.k,a.v,m);
    const auto idx = p+"indexer.";
    w.Apply(idx+"wk",a.x,a.ik,kDim,128,m,batch!=nullptr);
    fused::RoundLayerNorm128(a.ik,w.Vector(idx+"k_norm.weight"),w.Vector(idx+"k_norm.bias"),m);
    bool indexed=!batch && pos+m>dsa_detail::topk;
    if (batch) for (int i=0;i<m;i++) indexed |= batch->rows[i].pos>=dsa_detail::topk;
    if (indexed) {
      GpuOps::Norm(a.temp,a.x,w.Vector(idx+"q_input_norm.weight"),w.Vector(idx+"q_input_norm.bias"),m,kDim);
      w.Apply(idx+"wq_b",a.temp,a.iq,kDim,1024,m,batch!=nullptr);
      w.Apply(idx+"weights_proj",a.x,a.iw,kDim,8,m,batch!=nullptr);
      GpuOps::Round(a.iq,m*1024);
      GpuOps::Round(a.iw,m*8);
    }
    if (!Draft && !batch && m>=16 && pos+m<=attention::kPanelContext) {
      auto** table=reinterpret_cast<void**>(runtime.segments.Data())+layer*GpuExecution::kStride;
      attention::Panel(a.heads,a.q,a.k,a.v,a.iq,a.ik,a.iw,table,reinterpret_cast<int32_t*>(runtime.pages.Data()),
                       a.queries,pos,m,!NumericsExact());
    } else if (!Draft && batch && !indexed && m<=kPackedRows) {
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
        runtime.Dsa<Draft>(a.heads+i*8192,a.q+i*8192,a.k+i*256,a.v+i*256,a.iq+i*1024,a.ik+i*128,
                           a.iw+i*8,state,layer,batch ? batch->rows[i].pos : pos+i,
                           batch ? batch->windows[batch->rows[i].window].pages : 0);
    }
    w.Apply(p+"wo",a.heads,a.update,8192,kDim,m,batch!=nullptr);
    if constexpr (Draft) GpuOps::Round(a.update,m*kDim);
  }
  void Dense(const std::string& p, int width, bool round_out = true) {
    w.Apply(p+"w1",a.x,a.inner,kDim,width,m,batch!=nullptr);
    fused::Activate(a.inner,m*width,false);
    w.Apply(p+"w2",a.inner,a.update,width,kDim,m,batch!=nullptr);
    if (round_out) GpuOps::Round(a.update,m*kDim);
  }
  void Mixture(const std::string& p, bool draft = false, bool combine_out = true) {
    const auto* src=draft ? a.x : a.shortcut;
    w.Apply(p+"gate",src,a.logits,kDim,kExperts,m,batch!=nullptr);
    if (!draft && (batch || m<16)) {
      // Reuse a.q (unused during FFN; size m*8192 >= m*kExpert) for shared.w1.
      w.MoePreInputs(p,a.x,src,a.q,a.down,m);
      fused::Activate(a.q,m*kExpert,false);
      RankLogits<<<m,kExperts,0,g_flash_stream>>>({a.ids,a.mix,a.logits,w.Bias(p)},kTop,kTop,kTop);
      HIP_OK(hipGetLastError());
      w.Grouped(p,&a.plan,a.ids,m,a.down,a.inner,a.experts,batch!=nullptr);
      fused::MixNorm(a.mixture,a.experts,a.mix,w.Vector(p+"routed_expert_norm.weight"),m);
      w.MoePostInputs(p,a.q,a.mixture,a.update,a.routed,m);
      if (combine_out) {
        GpuOps::Round(a.routed,m*kDim);
        GpuOps::Round(a.update,m*kDim);
        GpuOps::Add(a.update,a.update,a.routed,m*kDim,false);
      }
      return;
    }
    w.Apply(p+"routed_expert_down_proj",src,a.down,kDim,kRank,m,batch!=nullptr);
    RankLogits<<<m,kExperts>>>({a.ids,a.mix,a.logits,w.Bias(p)},kTop,kTop,kTop);
    HIP_OK(hipGetLastError());
    if (draft) {
      BroadcastDraft<<<dim3(kRank/256,m*kTop),256>>>(a.experts,a.down);
      HIP_OK(hipGetLastError());
      w.DraftExperts(a.experts,a.inner,a.ids,m*kTop);
    } else w.Grouped(p,&a.plan,a.ids,m,a.down,a.inner,a.experts,batch!=nullptr);
    fused::MixNorm(a.mixture,a.experts,a.mix,w.Vector(p+"routed_expert_norm.weight"),m);
    w.Apply(p+"routed_expert_up_proj",a.mixture,a.routed,kRank,kDim,m,batch!=nullptr);
    Dense(p+"shared.",kExpert,combine_out);
    if (combine_out) {
      GpuOps::Round(a.routed,m*kDim);
      GpuOps::Add(a.update,a.update,a.routed,m*kDim,draft);
    }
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
  scan::RunScalar1024(heads, q, k, v, gate, decay, beta, qc, kc, vc, a_log, dt_bias, norm, bank);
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
