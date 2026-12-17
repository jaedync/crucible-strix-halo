#pragma once
#include "model.h"
#include "weights.h"
#include "ops.h"
#include "dsa.h"
#include "gdp.h"
#include "linear.h"
#ifdef __HIPCC__
#include "gpu_forward.h"
#endif

namespace crucible::nemochonk {
#ifdef __HIPCC__
using Ops = GpuOps;
#else
using Ops = CpuOps;
inline constexpr auto Linear = cpu_linear;
inline constexpr auto Experts = cpu_experts;
inline constexpr auto Gdp = cpu_gdp;
inline constexpr auto Dsa = cpu_dsa;
#endif

struct Workspace {
  // The target hidden rows survive draft teacher forcing. Proposal rows never replace the anchor.
  float streams[kChunk*3*kWidth], hidden[kChunk*kWidth], anchor[kWidth], feedback[kWidth];
  float concat[kChunk*2*kWidth], residual[kChunk*kWidth];
  float x[kChunk*kWidth], shortcut[kChunk*kWidth], update[kChunk*kWidth];
  float q[kChunk*4096], k[kChunk*9216], v[kChunk*4608], heads[kChunk*4096];
  float gate[kChunk*1536], decay[kChunk*24], beta[kChunk*72];
  float temp[kChunk*kWidth], iq[kChunk*512], ik[kChunk*128], iw[kChunk*4];
  float mid[kChunk*kDenseWidth], routing[kChunk*kExperts], down[kChunk*kLatent];
  float mixture[kChunk*kLatent], routed[kChunk*kWidth];
#ifdef __HIPCC__
  gpu::Scratch gpu;
  gpu::AttentionScratch attention;
  float expert_mid[kChunk*kTop*kInner], expert_out[kChunk*kTop*kLatent];
#else
  float expert_mid[kTop*kInner], expert_out[kTop*kLatent];
#endif
  float weights[kChunk*kTop];
  int indices[kChunk*kTop];
  float logits[4*kVocab];
};
inline constexpr size_t kBank = kGdp * gdp_state_bytes();
static_assert(gdp_scratch_bytes() == 0 && kBank == 31653888);
#ifdef __HIPCC__
// The existing admission bound includes the original BF16 and FP32 scale
// tensors. MXFP8 saves over 1 GiB even if every Huffman row falls back to BF16.
static_assert(kBank + gpu::kSnapshots + sizeof(Workspace) < (512 << 20));
#else
static_assert(2*kBank + sizeof(Workspace) + kStage < (256 << 20));
#endif
static_assert(kDsa*dsa_row_bytes(false) + dsa_row_bytes(true) == 6436);

class Network final : public Model {
 public:
  Network(const std::string& root, int capacity)
      : w_(root,capacity), work_(sizeof(Workspace)), a_(reinterpret_cast<Workspace*>(work_.Data())),
        state_(kBank),
#ifdef __HIPCC__
        snapshot_(gpu::kSnapshots), cap_(capacity) {
    for (int i=0;i<=kDsa;++i) kv_[i].Allocate(cap_,i==kDsa);
#else
        snapshot_(kBank), scratch_(dsa_scratch_bytes(capacity)), cap_(capacity) {
    for (int i=0;i<=kDsa;++i) kv_[i].Allocate(dsa_row_bytes(i==kDsa)*cap_);
#endif
  }
  void Reset() override {
    state_.Zero(kBank);
    logit_rows_ = 0;
    // Position zero overwrites each KV prefix before it can be read.
  }
  void Save() override {
#ifdef __HIPCC__
    verifying_ = true;
#else
    Buffer::Copy(snapshot_.Data(),state_.Data(),kBank);
#endif
  }
  void Rollback(std::span<const int> kept, int pos) override {
    Require(!kept.empty() && int(kept.size()) <= logit_rows_, "invalid verification prefix");
    logit_rows_ = int(kept.size());
#ifndef __HIPCC__
    // The CPU oracle replays the prefix. GPU verification leaves live state untouched.
    Buffer::Copy(state_.Data(),snapshot_.Data(),kBank);
    Target(kept,pos,0);
#endif
  }
  void Synchronize() override {
#ifdef __HIPCC__
    HIP_OK(hipStreamSynchronize(0));
#endif
  }
  void Target(std::span<const int> tokens, int pos, int rows) override {
    int m = int(tokens.size());
    Require(m > 0 && m <= kChunk && pos >= 0 && pos <= cap_-m && rows >= 0 && rows <= std::min(m,4),
            "invalid target span");
#ifdef __HIPCC__
    Embed(a_->streams,tokens,3);
    if (verifying_) verify_rows_ = m;
#else
    for (int r=0;r<m;++r) Ops::Embed(a_->streams + r*3*kWidth,Embedding(tokens[r]),3);
#endif
    int dsa = 0, gdp = 0, moe = 0;
    for (size_t i=0;i<kPattern.size();++i) {
      auto kind = kPattern[i];
      auto p = "layers." + std::to_string(kind=='E' ? i-1 : i) + ".";
      auto branch = p + (kind=='E' || kind=='-' ? "ffn" : "attention");
      auto conn = branch + "_connection.";
      Wide(a_->x,conn+"reader",branch+"_norm",m);
      if (i+1 < kPattern.size() && kPattern[i+1]=='E')
        Wide(a_->shortcut,p+"shortcut_moe_reader",p+"shortcut_moe_pre_norm",m);
      switch (kind) {
        case 'M': Recurrent(p+"attention.",m,gdp++); break;
        case '*': Attention(p+"attention.",m,pos,dsa++); break;
        case '-': Dense(p+"ffn.ffn.",m,kDenseWidth); break;
        case 'E': Mixture(p,m,moe++); break;
      }
      Ops::Write(a_->streams,a_->update,w_.Bf(conn+"writer.write_logit"),
                 w_.Bf(conn+"writer.discount.retention_logit"),m,kWidth);
    }
    Wide(a_->hidden,"wide_residual_readout","norm",m);
    if (rows) Head(a_->hidden + (m-rows)*kWidth,rows);
    CheckLaunch();
  }
  void Commit(std::span<const int> tokens, int pos, bool mtp) override {
#ifdef __HIPCC__
    if (verifying_) {
      for (int layer=0;layer<kGdp;++layer)
        HIP_OK(kernels::AcceptGdpPrefix(nullptr,verify_rows_,int(tokens.size()),
            gpu::State(state_.Data(),layer,false),gpu::State(snapshot_.Data(),layer,true)));
      verifying_ = false;
    }
#endif
    if (!mtp) return;
    // Replace tentative feedback with true target states. The first prompt token has no predecessor.
#ifdef __HIPCC__
    Teach(tokens,pos);
#else
    for (int i = pos ? 0 : 1; i < int(tokens.size()); ++i)
      Draft(tokens[i],i ? a_->hidden + (i-1)*kWidth : a_->anchor,pos+i-1);
#endif
    Buffer::Copy(a_->anchor,a_->hidden+(tokens.size()-1)*kWidth,kWidth*sizeof(float));
    CheckLaunch();
  }
  std::vector<int> Propose(int token, int pos, int depth) override {
    Require(depth >= 1 && depth <= 3 && pos > 0 && pos <= cap_-depth, "invalid draft span");
    std::vector<int> ids;
    for (int i=0;i<depth;++i) {
      Draft(token,i ? a_->feedback : a_->anchor,pos+i-1);
#ifdef __HIPCC__
      Head(a_->feedback,1,false);
      token = gpu::Winner(&a_->gpu,a_->logits);
#else
      Head(a_->feedback,1);
      auto scores = Logits(0);
      token = int(std::max_element(scores.begin(),scores.end()) - scores.begin());
#endif
      ids.push_back(token);
    }
    return ids;
  }
  std::span<const float> Logits(int row) override {
    Require(row >= 0 && row < logit_rows_, "unavailable logits");
    return {host_.data()+row*kVocab,kVocab};
  }
  int LogitRows() const { return logit_rows_; }
 private:
  static void CheckLaunch() {
#ifdef __HIPCC__
    HIP_OK(hipGetLastError());
#endif
  }
  const uint16_t* Embedding(int token) const {
    Require(token >= 0 && token < kVocab, "invalid input token");
    return w_.Bf("tok_embeddings.weight") + size_t(token)*kWidth;
  }
  void Head(const float* h, int m, bool fetch=true) {
#ifdef __HIPCC__
    HIP_OK(kernels::huffman::Project(w_.Lossless("output"),h,a_->logits,m,nullptr));
    if (!fetch) return;
#else
    Linear(a_->logits,h,w_.Bf("output.weight"),nullptr,m,kVocab,kWidth);
#endif
    host_.resize(m*kVocab);
    Buffer::Fetch(host_.data(),a_->logits,host_.size()*sizeof(float));
    logit_rows_ = m;
  }
  void Project(float* y, const float* x, const std::string& key, int m, int n,
               int k = kWidth, bool scaled = false) {
#ifdef __HIPCC__
    if (scaled) {
      HIP_OK(kernels::PrepareInput(x,a_->gpu.prepared,m*k,true,nullptr));
      HIP_OK(kernels::Mx8Project(w_.Mx8(key),a_->gpu.prepared,y,m,n,exact_,nullptr));
    } else {
      // Norm and the routing mix already produce BF16. Only GDP heads need conversion.
      if (x==a_->heads) {
        HIP_OK(kernels::PrepareInput(x,a_->gpu.prepared,m*k,false,nullptr));
        x = a_->gpu.prepared;
      }
      gpu::Dense(&a_->gpu,w_,key,x,y,m,n,k,exact_);
    }
#else
    auto scales = scaled ? w_.Float(key+".qscale_weight") : nullptr;
    Linear(y,x,w_.Bf(key+".weight"),scales,m,n,k);
#endif
    Ops::Round(y,m*n);
  }
  void Norm(float* y, const float* x, const std::string& name, int m, int width=kWidth, bool center=false) {
    Ops::Norm(y,x,w_.Bf(name+".weight"),center ? w_.Bf(name+".bias") : nullptr,m,width,!center);
  }
  void Wide(float* y, const std::string& reader, const std::string& norm, int m) {
    Ops::Read(y,a_->streams,w_.Bf(reader+".read_logit"),m,kWidth);
    Ops::Norm(y,y,w_.Bf(norm+".weight"),nullptr,m,kWidth);
  }
  void Recurrent(const std::string& p, int m, int layer) {
#ifdef __HIPCC__
    auto project = [&](float* y, const char* key, int n) {
      gpu::Dense(&a_->gpu,w_,p+key,a_->x,y,m,n,kWidth,exact_);
    };
    project(a_->q,"wq",3072);
    project(a_->k,"wk",9216);
    project(a_->v,"wv",4608);
    project(a_->gate,"wo_gate",1536);
    project(a_->decay,"w_decay",24);
    project(a_->beta,"w_beta",72);
    gpu::StackGdp<<<dim3(kernels::kGdpInput/256,m),256>>>(a_->gpu.gdp_input,a_->gpu.gdp_logits,
        a_->q,a_->k,a_->v,a_->gate,a_->decay,a_->beta);
    kernels::GdpRows io{a_->gpu.gdp_input,a_->gpu.gdp_logits,a_->heads};
    io.native = true;
    const auto state = gpu::State(state_.Data(),layer,false);
    if (verifying_)
      HIP_OK(kernels::LaunchGdpDecode(nullptr,m,w_.Gdp(layer),io,state,gpu::State(snapshot_.Data(),layer,true)));
    else HIP_OK(kernels::LaunchGdpPrefill(nullptr,m,w_.Gdp(layer),io,state));
#else
    Project(a_->q,a_->x,p+"wq",m,3072);
    Project(a_->k,a_->x,p+"wk",m,9216);
    Project(a_->v,a_->x,p+"wv",m,4608);
    Project(a_->gate,a_->x,p+"wo_gate",m,1536);
    Project(a_->decay,a_->x,p+"w_decay",m,24);
    Project(a_->beta,a_->x,p+"w_beta",m,72);
    for (int i=0;i<m;++i)
      Gdp(a_->heads+i*1536,a_->q+i*3072,a_->k+i*9216,a_->v+i*4608,a_->gate+i*1536,
          a_->decay+i*24,a_->beta+i*72,w_.Bf(p+"q_conv1d.weight"),w_.Bf(p+"k_conv1d.weight"),
          w_.Bf(p+"v_conv1d.weight"),w_.Bf(p+"decay.A_log"),w_.Bf(p+"decay.dt_bias"),
          w_.Bf(p+"o_norm.weight"),state_.Data()+layer*gdp_state_bytes(),nullptr);
#endif
    Project(a_->update,a_->heads,p+"wo",m,kWidth,1536);
  }
  void Attention(const std::string& p, int m, int pos, int layer) {
    Project(a_->q,a_->x,p+"wq",m,4096,kWidth,true);
    Project(a_->k,a_->x,p+"wk",m,256,kWidth,true);
    Project(a_->v,a_->x,p+"wv",m,256,kWidth,true);
    const auto index = p+"indexer.";
    Norm(a_->temp,a_->x,index+"q_input_norm",m,kWidth,true);
    Project(a_->iq,a_->temp,index+"wq_b",m,512,kWidth,true);
    Project(a_->ik,a_->x,index+"wk",m,128);
    Norm(a_->ik,a_->ik,index+"k_norm",m,128,true);
    Project(a_->iw,a_->x,index+"weights_proj",m,4);
#ifdef __HIPCC__
    kv_[layer].Attend(&a_->attention,a_->q,a_->k,a_->v,a_->iq,a_->ik,a_->iw,a_->heads,pos,m,layer==kDsa,exact_);
#else
    for (int i=0;i<m;++i)
      Dsa(a_->heads+i*4096,a_->q+i*4096,a_->k+i*256,a_->v+i*256,a_->iq+i*512,
          a_->ik+i*128,a_->iw+i*4,kv_[layer].Data(),scratch_.Data(),pos+i,layer==kDsa);
#endif
    Project(a_->update,a_->heads,p+"wo",m,kWidth,4096,true);
  }
  void Dense(const std::string& p, int m, int inner) {
    Project(a_->mid,a_->x,p+"w1",m,inner,kWidth,true);
    Ops::Activate(a_->mid,m*inner);
    Project(a_->update,a_->mid,p+"w2",m,kWidth,inner,true);
  }
  void Mixture(const std::string& p, int m, int group) {
#ifdef __HIPCC__
    gpu::Dense(&a_->gpu,w_,p+"gate",a_->shortcut,a_->routing,m,kExperts,kWidth,exact_);
#else
    Linear(a_->routing,a_->shortcut,w_.Bf(p+"gate.weight"),nullptr,m,kExperts,kWidth);
#endif
    Project(a_->down,a_->shortcut,p+"routed_expert_down_proj",m,kLatent);
    auto table = w_.Experts(group);
#ifdef __HIPCC__
    Ops::Route(a_->indices,a_->weights,a_->routing,w_.Float(p+"router_biases"),m);
    gpu::Experts(&a_->gpu,table,a_->indices,a_->down,a_->expert_mid,a_->expert_out,m,exact_);
    Ops::Mix(a_->mixture,a_->expert_out,a_->weights,kLatent,m);
#else
    for (int i=0;i<m;++i) {
      Ops::Route(a_->indices,a_->weights,a_->routing+i*kExperts,w_.Float(p+"router_biases"));
      Experts(a_->expert_mid,a_->down+i*kLatent,table,table+kExperts,a_->indices,kTop,kInner,kLatent,true);
      Ops::Activate(a_->expert_mid,kTop*kInner,true);
      Experts(a_->expert_out,a_->expert_mid,table+2*kExperts,table+3*kExperts,a_->indices,kTop,kLatent,kInner,false);
      Ops::Mix(a_->mixture+i*kLatent,a_->expert_out,a_->weights,kLatent);
    }
#endif
    Norm(a_->mixture,a_->mixture,p+"routed_expert_norm",m,kLatent);
    Project(a_->routed,a_->mixture,p+"routed_expert_up_proj",m,kWidth,kLatent);
    Dense(p+"shared_experts.",m,kInner);
    // Target streams add both BF16 branches in FP32. The MTP block returns one BF16 update.
    Ops::Add(a_->update,a_->update,a_->routed,m*kWidth,group==kMoe);
  }
#ifdef __HIPCC__
  void Embed(float* dst, std::span<const int> tokens, int streams) {
    if (tokens.size()==1) return Ops::Embed(dst,Embedding(tokens[0]),streams);
    // NemoSession validates the whole prompt before opening the slot.
    Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
    gpu::EmbedRows<<<dim3(kWidth/256,tokens.size()),256>>>(dst,w_.Bf("tok_embeddings.weight"),a_->gpu.tokens,streams);
  }
  void Teach(std::span<const int> tokens, int pos) {
    // Only the draft KV and index keys survive teacher forcing. Skip attention
    // readout and the draft FFN, and project all committed predecessors together.
    if (!pos) tokens = tokens.subspan(1);
    const int m = int(tokens.size());
    if (!m) return;
    Embed(a_->temp,tokens,1);
    Norm(a_->temp,a_->temp,"mtp_norm_e",m);
    if (pos) Buffer::Copy(a_->x,a_->anchor,kWidth*sizeof(float));
    const int from_chunk = m-(pos!=0);
    if (from_chunk) Buffer::Copy(a_->x+(pos ? kWidth : 0),a_->hidden,from_chunk*kWidth*sizeof(float));
    Norm(a_->x,a_->x,"mtp_norm_h",m);
    gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
    Project(a_->residual,a_->concat,"mtp_linear",m,kWidth,2*kWidth,true);
    Norm(a_->x,a_->residual,"mtp_layers.0.attention_norm",m);
    const std::string p = "mtp_layers.0.attention.";
    Project(a_->k,a_->x,p+"wk",m,256,kWidth,true);
    Project(a_->v,a_->x,p+"wv",m,256,kWidth,true);
    Project(a_->ik,a_->x,p+"indexer.wk",m,128);
    Norm(a_->ik,a_->ik,p+"indexer.k_norm",m,128,true);
    kv_[kDsa].StoreDraft(a_->k,a_->v,a_->ik,pos ? pos-1 : 0,m);
  }
#endif
  void Draft(int token, const float* h, int pos) {
    const std::string p = "mtp_layers.0.";
    Ops::Embed(a_->concat,Embedding(token),1);
    Norm(a_->concat,a_->concat,"mtp_norm_e",1);
    Norm(a_->concat+kWidth,h,"mtp_norm_h",1);
    Project(a_->residual,a_->concat,"mtp_linear",1,kWidth,2*kWidth,true);
    Norm(a_->shortcut,a_->residual,p+"shortcut_moe_pre_norm",1);
    Norm(a_->x,a_->residual,p+"attention_norm",1);
    Attention(p+"attention.",1,pos,kDsa);
    Ops::Add(a_->residual,a_->residual,a_->update,kWidth,false);
    Norm(a_->x,a_->residual,p+"ffn_norm",1);
    Ops::Round(a_->residual,kWidth);
    Mixture(p,1,kMoe);
    Ops::Add(a_->residual,a_->residual,a_->update,kWidth,false);
    Norm(a_->feedback,a_->residual,"mtp_norm",1);
  }
  Weights w_;
  Buffer work_;
  Workspace* a_;
  Buffer state_, snapshot_;
#ifdef __HIPCC__
  std::array<gpu::Cache,kDsa+1> kv_;
  const bool exact_ = NumericsExact();
  bool verifying_ = false;
  int verify_rows_ = 0;
#else
  Buffer scratch_;
  std::array<Buffer,kDsa+1> kv_;
#endif
  int cap_, logit_rows_ = 0;
  std::vector<float> host_;
};
}  // namespace crucible::nemochonk
