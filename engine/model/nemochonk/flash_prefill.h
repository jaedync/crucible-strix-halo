#pragma once

// Layer-major prompt execution. The target uses WMMA panels. GDP and DSA
// must still visit each sequence position in order. Short verification panels
// use the batched GEMV path. Exact mode uses only the row schedule.
namespace crucible::nemochonk::flash {
struct PanelBuffers {
  static constexpr int rows = kExactChunk;
  float wide[rows*3*kDim], x[rows*kDim], shortcut[rows*kDim], update[rows*kDim];
  float q[rows*8192], k[rows*kKWidth], v[rows*kVWidth], gate[rows*kGateWidth];
  float beta[rows*120], decay[rows*40], heads[rows*8192];
  float iq[rows*1024], ik[rows*128], iw[rows*8], temp[rows*kDim];
  float logits[rows*kExperts], down[rows*kRank], inner[rows*kDense], experts[rows*kTop*kRank];
  float mixture[rows*kRank], routed[rows*kDim], mix[rows*kTop];
  float group_in[rows*kRank], group_out[rows*kRank];
  int ids[rows*kTop], order[rows*kTop];
};
static_assert(sizeof(PanelBuffers) < (192ULL<<20));

// A route index is row*top_k+rank. One expert can occur at most once per
// row, so the largest group fits in a single prompt panel.
template<bool Scatter> static __global__ void ExpertRows(float* dst, const float* src, const int* order) {
  const int col = blockIdx.x*256+threadIdx.x;
  const int slot = order[blockIdx.y];
  const int in = Scatter ? int(blockIdx.y) : slot/kTop;
  const int out = Scatter ? slot : int(blockIdx.y);
  dst[out*kRank+col] = src[in*kRank+col];
}

class PromptPanel {
 public:
  PromptPanel(Gpu& weights, GpuExecution& exec, State& state, int rows, int pos, PanelBuffers& data)
      : w(weights), runtime(exec), state(state), m(rows), pos(pos), a(data) {}
  void Run(std::span<const int> tokens, const std::vector<const float*>& overrides) {
    for (int i=0;i<m;++i) {
      auto* dst=a.wide+3*i*kDim;
      Require(tokens[i]>=0 && tokens[i]<kVocab, "invalid Flash input");
      if (!overrides.empty() && overrides.at(i)) {
        runtime.Upload(dst,overrides[i],kDim);
        GpuOps::Round(dst,kDim);
      } else w.Embed(dst,tokens[i]);
      runtime.Copy(dst+kDim,dst,kDim);
      runtime.Copy(dst+2*kDim,dst,kDim);
    }
    int gdp = 0, dsa = 0;
    for (const auto l : Layers()) {
      const auto p = l.Prefix(false);
      const auto stem = p+(l.kind=='E' || l.kind=='-' ? "ffn" : "attention");
      const auto connection = stem+"_connection.";
      Wide(a.x,connection+"reader.read_logit",stem+"_norm.weight");
      if (size_t(l.index+1)<kLayers.size() && kLayers[l.index+1]=='E')
        Wide(a.shortcut,p+"shortcut_moe_reader.read_logit",p+"shortcut_moe_pre_norm.weight");
      switch (l.kind) {
        case 'M': Recurrent(p+"attention.",gdp++); break;
        case '*': Attention(p+"attention.",dsa++); break;
        case '-': Dense(p+"ffn.",kDense); break;
        case 'E': Mixture(p); break;
      }
      GpuOps::Write(a.wide,a.update,w.Vector(connection+"writer.write_logit"),
                    w.Vector(connection+"writer.retention_logit"),m,kDim);
    }
    Wide(runtime.Hidden(),"wide_residual_readout.read_logit","norm.weight");
  }
 private:
  void Wide(float* dst, const std::string& read, const std::string& norm) {
    GpuOps::Read(dst,a.wide,w.Vector(read),m,kDim);
    GpuOps::Norm(dst,dst,w.Vector(norm),nullptr,m,kDim);
  }
  void Recurrent(const std::string& p, int layer) {
    w.Apply(p+"wq",a.x,a.q,kDim,kQWidth,m);
    w.Apply(p+"wk",a.x,a.k,kDim,kKWidth,m);
    w.Apply(p+"wv",a.x,a.v,kDim,kVWidth,m);
    w.Apply(p+"wo_gate",a.x,a.gate,kDim,kGateWidth,m);
    w.Apply(p+"w_decay",a.x,a.decay,kDim,40,m);
    w.Apply(p+"w_beta",a.x,a.beta,kDim,120,m);
    auto* bank = state.Gdp(layer);
    for (int i=0;i<m;++i) {
      runtime.Gdp(a.heads+i*kGateWidth,a.q+i*kQWidth,a.k+i*kKWidth,a.v+i*kVWidth,a.gate+i*kGateWidth,
          a.decay+i*40,a.beta+i*120,w.Vector(p+"qc"),w.Vector(p+"kc"),w.Vector(p+"vc"),
          w.Vector(p+"A_log"),w.Vector(p+"dt_bias"),w.Vector(p+"o_norm"),bank);
      runtime.Capture(i,layer,bank);
    }
    w.Apply(p+"wo",a.heads,a.update,kGateWidth,kDim,m);
    GpuOps::Round(a.update,m*kDim);
  }
  void Attention(const std::string& p, int layer) {
    w.Apply(p+"wq",a.x,a.q,kDim,8192,m);
    w.Apply(p+"wk",a.x,a.k,kDim,256,m);
    w.Apply(p+"wv",a.x,a.v,kDim,256,m);
    GpuOps::Round(a.q,m*8192);
    GpuOps::Round(a.k,m*256);
    GpuOps::Round(a.v,m*256);
    const auto idx = p+"indexer.";
    w.Apply(idx+"wk",a.x,a.ik,kDim,128,m);
    GpuOps::Round(a.ik,m*128);
    GpuOps::Norm(a.ik,a.ik,w.Vector(idx+"k_norm.weight"),w.Vector(idx+"k_norm.bias"),m,128);
    if (pos+m>dsa_detail::topk) {
      GpuOps::Norm(a.temp,a.x,w.Vector(idx+"q_input_norm.weight"),w.Vector(idx+"q_input_norm.bias"),m,kDim);
      w.Apply(idx+"wq_b",a.temp,a.iq,kDim,1024,m);
      w.Apply(idx+"weights_proj",a.x,a.iw,kDim,8,m);
      GpuOps::Round(a.iq,m*1024);
      GpuOps::Round(a.iw,m*8);
    }
    for (int i=0;i<m;++i)
      runtime.Dsa<false>(a.heads+i*8192,a.q+i*8192,a.k+i*256,a.v+i*256,a.iq+i*1024,a.ik+i*128,
                         a.iw+i*8,state,layer,pos+i);
    w.Apply(p+"wo",a.heads,a.update,8192,kDim,m);
    GpuOps::Round(a.update,m*kDim);
  }
  void Dense(const std::string& p, int width) {
    w.Apply(p+"w1",a.x,a.inner,kDim,width,m);
    GpuOps::Activate(a.inner,m*width);
    w.Apply(p+"w2",a.inner,a.update,width,kDim,m);
    GpuOps::Round(a.update,m*kDim);
  }
  void GroupedExperts(const std::string& p) {
    std::vector<int> ids(m*kTop), order(m*kTop);
    Buffer::Fetch(ids.data(),a.ids,ids.size()*sizeof(int));
    std::array<int,kExperts+1> start{};
    for (int id : ids) {
      Require(id>=0 && id<kExperts,"invalid Flash expert index");
      ++start[id+1];
    }
    std::partial_sum(start.begin(),start.end(),start.begin());
    auto next=start;
    for (int i=0;i<m*kTop;++i) order[next[ids[i]]++]=i;
    Buffer::Upload(a.order,order.data(),order.size()*sizeof(int));
    for (int id=0;id<kExperts;++id) {
      const int count = start[id+1]-start[id];
      if (!count) continue;
      Require(count<=m,"duplicate Flash expert");
      auto key=p+"experts."+std::to_string(id)+".";
      const int width=w.Inner(key);
      const auto* slots=a.order+start[id];
      ExpertRows<false><<<dim3(kRank/256,count),256>>>(a.group_in,a.down,slots);
      w.Apply(key+"w1",a.group_in,a.inner,kRank,width,count);
      GpuOps::Activate(a.inner,count*width,true);
      w.Apply(key+"w2",a.inner,a.group_out,width,kRank,count);
      ExpertRows<true><<<dim3(kRank/256,count),256>>>(a.experts,a.group_out,slots);
      HIP_OK(hipGetLastError());
    }
  }
  void Mixture(const std::string& p) {
    w.Apply(p+"gate",a.shortcut,a.logits,kDim,kExperts,m);
    w.Apply(p+"routed_expert_down_proj",a.shortcut,a.down,kDim,kRank,m);
    RankLogits<<<m,kExperts>>>({a.ids,a.mix,a.logits,w.Bias(p)},kTop,kTop,kTop);
    HIP_OK(hipGetLastError());
    GroupedExperts(p);
    GpuOps::Mix(a.mixture,a.experts,a.mix,kRank,m);
    GpuOps::Norm(a.mixture,a.mixture,w.Vector(p+"routed_expert_norm.weight"),nullptr,m,kRank,true);
    w.Apply(p+"routed_expert_up_proj",a.mixture,a.routed,kRank,kDim,m);
    GpuOps::Round(a.routed,m*kDim);
    Dense(p+"shared.",kExpert);
    GpuOps::Add(a.update,a.update,a.routed,m*kDim,false);
  }
  Gpu& w;
  GpuExecution& runtime;
  State& state;
  int m, pos;
  PanelBuffers& a;
};

inline void Gpu::AllocatePanel() { panel_.Allocate(sizeof(PanelBuffers)); }

// Committed draft rows need only the cache. Their queries and FFN outputs
// never feed another step. Each input is paired with the previous target.
static __global__ void JoinTeacher(float* dst, const float* embeds, const float* previous) {
  const int row = blockIdx.y, c = blockIdx.x*256+threadIdx.x;
  dst[2*row*kDim+c] = embeds[row*kDim+c];
  dst[(2*row+1)*kDim+c] = previous[row*kDim+c];
}

inline void Gpu::Teach(GpuExecution& exec, std::span<const int> tokens, int pos, int capacity,
                       const std::vector<const float*>& overrides) {
  CheckPass(tokens,pos,capacity);
  const int first = pos ? 0 : 1;
  const int m = int(tokens.size())-first;
  if (!m) return;
  auto& a = *reinterpret_cast<PanelBuffers*>(panel_.Data());
  for (int r=0;r<m;++r) {
    const int i = r+first;
    if (!overrides.empty() && overrides.at(i)) {
      exec.Upload(a.x+r*kDim,overrides[i],kDim);
      GpuOps::Round(a.x+r*kDim,kDim);
    } else Embed(a.x+r*kDim,tokens[i]);
  }
  if (pos) exec.Copy(a.temp,exec.Work()->previous,kDim);
  if (m>int(pos>0)) exec.Copy(a.temp+int(pos>0)*kDim,exec.Hidden(),(m-int(pos>0))*kDim);
  GpuOps::Norm(a.x,a.x,Vector("mtp_norm_e"),nullptr,m,kDim,true);
  GpuOps::Norm(a.temp,a.temp,Vector("mtp_norm_h"),nullptr,m,kDim,true);
  JoinTeacher<<<dim3(kDim/256,m),256>>>(a.inner,a.x,a.temp);
  HIP_OK(hipGetLastError());
  Apply("mtp_linear",a.inner,a.update,2*kDim,kDim,m);
  GpuOps::Round(a.update,m*kDim);
  const std::string p = "mtp_layers.0.attention.";
  GpuOps::Norm(a.x,a.update,Vector("mtp_layers.0.attention_norm.weight"),nullptr,m,kDim,true);
  Apply(p+"wk",a.x,a.k,kDim,256,m);
  Apply(p+"wv",a.x,a.v,kDim,256,m);
  Apply(p+"indexer.wk",a.x,a.ik,kDim,128,m);
  GpuOps::Round(a.ik,m*128);
  GpuOps::Norm(a.ik,a.ik,Vector(p+"indexer.k_norm.weight"),Vector(p+"indexer.k_norm.bias"),m,128);
  auto** table = reinterpret_cast<void**>(exec.segments.Data()) + State::kDraftLayer*GpuExecution::kStride;
  gpu_flash_teach(a.k,a.v,a.ik,table,reinterpret_cast<int32_t*>(exec.pages.Data()),pos+first-1,m);
}

inline void Gpu::Panel(GpuExecution& exec, State& state, std::span<const int> tokens, int pos,
                       const std::vector<const float*>& overrides) {
  auto& workspace=*reinterpret_cast<PanelBuffers*>(panel_.Data());
  PromptPanel(*this,exec,state,int(tokens.size()),pos,workspace).Run(tokens,overrides);
}
}  // namespace crucible::nemochonk::flash
