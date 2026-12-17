#pragma once
#include "model.h"
#include "weights.h"
#include "ops.h"
#include "dsa.h"
#include "gdp.h"
#include "linear.h"

namespace crucible::nemochonk {
#ifdef __HIPCC__
using Ops = GpuOps;
inline constexpr auto Linear = gpu_linear;
inline constexpr auto Experts = gpu_experts;
inline constexpr auto Gdp = gpu_gdp;
inline constexpr auto Dsa = gpu_dsa;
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
  float concat[2*kWidth], residual[kWidth];
  float x[kChunk*kWidth], shortcut[kChunk*kWidth], update[kChunk*kWidth];
  float q[kChunk*4096], k[kChunk*9216], v[kChunk*4608], heads[kChunk*4096];
  float gate[kChunk*1536], decay[kChunk*24], beta[kChunk*72];
  float temp[kChunk*kWidth], iq[kChunk*512], ik[kChunk*128], iw[kChunk*4];
  float mid[kChunk*kDenseWidth], routing[kChunk*kExperts], down[kChunk*kLatent];
  float mixture[kChunk*kLatent], routed[kChunk*kWidth];
  float expert_mid[kTop*kInner], expert_out[kTop*kLatent], weights[kTop];
  int indices[kTop];
  float logits[4*kVocab];
};
inline constexpr size_t kBank = kGdp * gdp_state_bytes();
static_assert(gdp_scratch_bytes() == 0 && kBank == 31653888);
static_assert(2*kBank + sizeof(Workspace) + kStage < (256 << 20));
static_assert(kDsa*dsa_row_bytes(false) + dsa_row_bytes(true) == 6436);

class Network final : public Model {
 public:
  Network(const std::string& root, int capacity)
      : w_(root,capacity), work_(sizeof(Workspace)), a_(reinterpret_cast<Workspace*>(work_.Data())),
        state_(kBank), snapshot_(kBank), scratch_(dsa_scratch_bytes(capacity)), cap_(capacity) {
    for (int i=0;i<=kDsa;++i) kv_[i].Allocate(dsa_row_bytes(i==kDsa)*cap_);
  }
  void Reset() override {
    state_.Zero(kBank);
    logit_rows_ = 0;
    // Position zero overwrites each KV prefix before it can be read.
  }
  void Save() override { Buffer::Copy(snapshot_.Data(),state_.Data(),kBank); }
  void Restore(int kept) override {
    Require(kept > 0 && kept <= logit_rows_, "invalid verification prefix");
    logit_rows_ = kept;
    Buffer::Copy(state_.Data(),snapshot_.Data(),kBank);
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
    for (int r=0;r<m;++r) Ops::Embed(a_->streams + r*3*kWidth,Embedding(tokens[r]),3);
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
    if (!mtp) return;
    // Replace tentative feedback with true target states. The first prompt token has no predecessor.
    for (int i = pos ? 0 : 1; i < int(tokens.size()); ++i)
      Draft(tokens[i],i ? a_->hidden + (i-1)*kWidth : a_->anchor,pos+i-1);
    Buffer::Copy(a_->anchor,a_->hidden+(tokens.size()-1)*kWidth,kWidth*sizeof(float));
    CheckLaunch();
  }
  std::vector<int> Propose(int token, int pos, int depth) override {
    Require(depth >= 1 && depth <= 3 && pos > 0 && pos <= cap_-depth, "invalid draft span");
    std::vector<int> ids;
    for (int i=0;i<depth;++i) {
      Draft(token,i ? a_->feedback : a_->anchor,pos+i-1);
      Head(a_->feedback,1);
      auto scores = Logits(0);
      token = int(std::max_element(scores.begin(),scores.end()) - scores.begin());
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
  void Head(const float* h, int m) {
    Linear(a_->logits,h,w_.Bf("output.weight"),nullptr,m,kVocab,kWidth);
    host_.resize(m*kVocab);
    Buffer::Fetch(host_.data(),a_->logits,host_.size()*sizeof(float));
    logit_rows_ = m;
  }
  void Project(float* y, const float* x, const std::string& key, int m, int n,
               int k = kWidth, bool scaled = false) {
    auto scales = scaled ? w_.Float(key+".qscale_weight") : nullptr;
    Linear(y,x,w_.Bf(key+".weight"),scales,m,n,k);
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
    for (int i=0;i<m;++i)
      Dsa(a_->heads+i*4096,a_->q+i*4096,a_->k+i*256,a_->v+i*256,a_->iq+i*512,
          a_->ik+i*128,a_->iw+i*4,kv_[layer].Data(),scratch_.Data(),pos+i,layer==kDsa);
    Project(a_->update,a_->heads,p+"wo",m,kWidth,4096,true);
  }
  void Dense(const std::string& p, int m, int inner) {
    Project(a_->mid,a_->x,p+"w1",m,inner,kWidth,true);
    Ops::Activate(a_->mid,m*inner);
    Project(a_->update,a_->mid,p+"w2",m,kWidth,inner,true);
  }
  void Mixture(const std::string& p, int m, int group) {
    Linear(a_->routing,a_->shortcut,w_.Bf(p+"gate.weight"),nullptr,m,kExperts,kWidth);
    Project(a_->down,a_->shortcut,p+"routed_expert_down_proj",m,kLatent);
    auto table = w_.Experts(group);
    for (int i=0;i<m;++i) {
      Ops::Route(a_->indices,a_->weights,a_->routing+i*kExperts,w_.Float(p+"router_biases"));
      Experts(a_->expert_mid,a_->down+i*kLatent,table,table+kExperts,a_->indices,kTop,kInner,kLatent,true);
      Ops::Activate(a_->expert_mid,kTop*kInner,true);
      Experts(a_->expert_out,a_->expert_mid,table+2*kExperts,table+3*kExperts,a_->indices,kTop,kLatent,kInner,false);
      Ops::Mix(a_->mixture+i*kLatent,a_->expert_out,a_->weights,kLatent);
    }
    Norm(a_->mixture,a_->mixture,p+"routed_expert_norm",m,kLatent);
    Project(a_->routed,a_->mixture,p+"routed_expert_up_proj",m,kWidth,kLatent);
    Dense(p+"shared_experts.",m,kInner);
    // Target streams add both BF16 branches in FP32. The MTP block returns one BF16 update.
    Ops::Add(a_->update,a_->update,a_->routed,m*kWidth,group==kMoe);
  }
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
  Buffer state_, snapshot_, scratch_;
  std::array<Buffer,kDsa+1> kv_;
  int cap_, logit_rows_ = 0;
  std::vector<float> host_;
};
}  // namespace crucible::nemochonk
