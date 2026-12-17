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
      : w_(root,capacity), plan_(w_), work_(sizeof(Workspace)), a_(reinterpret_cast<Workspace*>(work_.Data())),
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
#else
    for (int r=0;r<m;++r) Ops::Embed(a_->streams + r*3*kWidth,Embedding(tokens[r]),3);
#endif
    for (size_t i=0;i<kPattern.size();++i) {
      const auto& l = plan_.layers[i];
#ifdef __HIPCC__
      // The previous writer and both readers use the same three streams.
      // Read the shortcut before this mixer changes the streams.
      Wide(a_->x,l.first,l.shortcut,m,i);
#else
      Wide(a_->x,l.first,m);
      if (l.shortcut.read) Wide(a_->shortcut,l.shortcut,m);
#endif
      switch (kPattern[i]) {
        case 'M': Recurrent(l.recurrent,m,l.index); break;
        case '*': Attention(l.attention,m,pos,l.index); break;
        case '-': Dense(l.dense,m); break;
        case 'E': Mixture(l.experts,m,false); break;
      }
#ifndef __HIPCC__
      Ops::Write(a_->streams,a_->update,l.write,l.retention,m,kWidth);
#endif
    }
#ifdef __HIPCC__
    Wide(a_->hidden,plan_.readout,{},m,kPattern.size());
#else
    Wide(a_->hidden,plan_.readout,m);
#endif
    if (rows) Head(a_->hidden + (m-rows)*kWidth,rows);
    CheckLaunch();
  }
  void Commit(std::span<const int> tokens, int pos, bool mtp) override {
#ifdef __HIPCC__
    const bool proposed = verifying_;
    if (proposed) {
      gpu::Accept(state_.Data(),snapshot_.Data(),int(tokens.size()));
      verifying_ = false;
    }
#endif
    if (!mtp) return;
    // Replace tentative feedback with true target states. The first prompt token has no predecessor.
#ifdef __HIPCC__
    // The first proposal already stored this token with the real anchor.
    if (proposed || !pos) Teach(tokens.subspan(1),pos,false);
    else Teach(tokens,pos-1,true);
#else
    for (int i = pos ? 0 : 1; i < int(tokens.size()); ++i)
      Draft(tokens[i],i ? a_->hidden + (i-1)*kWidth : a_->anchor,pos+i-1);
#endif
    Buffer::Copy(a_->anchor,a_->hidden+(tokens.size()-1)*kWidth,kWidth*sizeof(float));
    CheckLaunch();
  }
  std::vector<int> Propose(int token, int pos, int depth) override {
    Require(depth >= 1 && depth <= 3 && pos > 0 && pos <= cap_-depth, "invalid draft span");
    std::vector<int> ids(depth);
    for (int i=0;i<depth;++i) {
#ifdef __HIPCC__
      if (i) gpu::EmbedRows<<<dim3(kWidth/256,1),256>>>(a_->concat,plan_.embedding,a_->gpu.tokens+i-1,1);
      else Ops::Embed(a_->concat,Embedding(token),1);
      DraftBody(i ? a_->feedback : a_->anchor,pos+i-1);
      Head(a_->feedback,1,false);
      gpu::Select(&a_->gpu,a_->logits,a_->gpu.tokens+i);
#else
      Draft(token,i ? a_->feedback : a_->anchor,pos+i-1);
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
    return plan_.embedding + size_t(token)*kWidth;
  }
  void Head(const float* h, int m, bool fetch=true) {
#ifdef __HIPCC__
    HIP_OK(kernels::huffman::Project(plan_.head,h,a_->logits,m,nullptr));
    if (!fetch) return;
#else
    Linear(a_->logits,h,plan_.head,nullptr,m,kVocab,kWidth);
#endif
    host_.resize(m*kVocab);
    Buffer::Fetch(host_.data(),a_->logits,host_.size()*sizeof(float));
    logit_rows_ = m;
  }
  void Bf(float* y, const float* x, BfWeight w, int m, int n, int k=kWidth, bool round=true) {
#ifdef __HIPCC__
    gpu::Dense(w,x,y,m,n,k,exact_);
#else
    Linear(y,x,w,nullptr,m,n,k);
#endif
    if (round) Ops::Round(y,m*n);
  }
  const float* Prepare(const float* x, int count) {
#ifdef __HIPCC__
    HIP_OK(kernels::PrepareInput(x,a_->gpu.prepared,count,true,nullptr));
    return a_->gpu.prepared;
#else
    return x;
#endif
  }
  void Mx(float* y, const float* prepared, Scaled w, int m) {
#ifdef __HIPCC__
    HIP_OK(kernels::Mx8Project<true>(w,prepared,y,m,w.n,exact_,nullptr));
#else
    Linear(y,prepared,w.weight,w.scales,m,w.n,w.k);
    Ops::Round(y,m*w.n);
#endif
  }
  void Norm(float* y, const float* x, BfWeight weight, int m, int width=kWidth, BfWeight bias=nullptr) {
    Ops::Norm(y,x,weight,bias,m,width,!bias);
  }
#ifdef __HIPCC__
  void Wide(float* y, WideWeights r, WideWeights shortcut, int m, size_t i) {
    kernels::WideWrite write{};
    if (i) {
      const auto& previous = plan_.layers[i-1];
      write = {a_->update,kPattern[i-1]=='E' ? a_->routed : nullptr,previous.write,previous.retention};
    }
    kernels::WideRead second{};
    if (shortcut.read) second = {shortcut.read,shortcut.norm,a_->shortcut};
    HIP_OK(kernels::LaunchWideResidual(nullptr,m,a_->streams,{r.read,r.norm,y},second,write,true));
  }
#else
  void Wide(float* y, WideWeights r, int m) {
    Ops::Read(y,a_->streams,r.read,m,kWidth);
    Ops::Norm(y,y,r.norm,nullptr,m,kWidth);
  }
#endif
  void Recurrent(const RecurrentWeights& w, int m, int layer) {
#ifdef __HIPCC__
    gpu::ProjectLossless(&a_->gpu,w.q,a_->x,a_->q,m,exact_);
    gpu::ProjectLossless(&a_->gpu,w.k,a_->x,a_->k,m,exact_);
    gpu::ProjectLossless(&a_->gpu,w.v,a_->x,a_->v,m,exact_);
    gpu::ProjectLossless(&a_->gpu,w.gate,a_->x,a_->gate,m,exact_);
    Bf(a_->decay,a_->x,w.decay,m,24,kWidth,false);
    Bf(a_->beta,a_->x,w.beta,m,72,kWidth,false);
    kernels::GdpRows io{a_->q,a_->decay,a_->heads,kWidth,24,1536,true,a_->k,a_->v,a_->gate,a_->beta};
    const auto state = gpu::State(state_.Data(),layer,false);
    if (verifying_)
      HIP_OK(kernels::LaunchGdpDecode(nullptr,m,w.params,io,state,gpu::State(snapshot_.Data(),layer,true)));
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
          state_.Data()+layer*gdp_state_bytes(),nullptr);
#endif
    Bf(a_->update,a_->heads,w.out,m,kWidth,1536);
  }
  void Keys(const AttentionWeights& w, const float* prepared, int m) {
    Mx(a_->k,prepared,w.k,m);
    Mx(a_->v,prepared,w.v,m);
    Bf(a_->ik,a_->x,w.ik,m,128);
    Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
  }
  void Attention(const AttentionWeights& w, int m, int pos, int layer) {
    const auto* prepared = Prepare(a_->x,m*kWidth);
    Mx(a_->q,prepared,w.q,m);
    Keys(w,prepared,m);
    // Before eviction, every visible position participates. Store index
    // keys for later queries, but omit queries and scores that cannot filter.
    if (pos+m>dsa_detail::topk) {
      Norm(a_->temp,a_->x,w.q_norm,m,kWidth,w.q_bias);
      Mx(a_->iq,Prepare(a_->temp,m*kWidth),w.iq,m);
      Bf(a_->iw,a_->x,w.iw,m,4);
    }
#ifdef __HIPCC__
    kv_[layer].Attend(&a_->attention,a_->q,a_->k,a_->v,a_->iq,a_->ik,a_->iw,a_->heads,pos,m,layer==kDsa,exact_);
#else
    for (int i=0;i<m;++i)
      Dsa(a_->heads+i*4096,a_->q+i*4096,a_->k+i*256,a_->v+i*256,a_->iq+i*512,
          a_->ik+i*128,a_->iw+i*4,kv_[layer].Data(),scratch_.Data(),pos+i,layer==kDsa);
#endif
    Mx(a_->update,Prepare(a_->heads,m*4096),w.out,m);
  }
  void Dense(const DenseWeights& w, int m) {
    Mx(a_->mid,Prepare(a_->x,m*kWidth),w.w1,m);
    const int count=m*w.w1.n;
#ifdef __HIPCC__
    kernels::linear::InputKernel<true><<<count/256,256>>>(a_->mid,a_->gpu.prepared,count,true);
    Mx(a_->update,a_->gpu.prepared,w.w2,m);
#else
    Ops::Activate(a_->mid,count);
    Mx(a_->update,a_->mid,w.w2,m);
#endif
  }
  void Mixture(const ExpertWeights& w, int m, bool draft) {
    Bf(a_->routing,a_->shortcut,w.gate,m,kExperts,kWidth,false);
    // The expert input preparation already rounds the latent projection.
    Bf(a_->down,a_->shortcut,w.down,m,kLatent,kWidth,false);
    auto table = w.table;
#ifdef __HIPCC__
    Ops::Route(a_->indices,a_->weights,a_->routing,w.bias,m);
    gpu::Experts(&a_->gpu,table,a_->indices,a_->down,a_->expert_mid,a_->expert_out,m,exact_);
    Ops::Mix(a_->mixture,a_->expert_out,a_->weights,kLatent,m);
#else
    for (int i=0;i<m;++i) {
      Ops::Route(a_->indices,a_->weights,a_->routing+i*kExperts,w.bias);
      Experts(a_->expert_mid,a_->down+i*kLatent,table,table+kExperts,a_->indices,kTop,kInner,kLatent,true);
      Ops::Activate(a_->expert_mid,kTop*kInner,true);
      Experts(a_->expert_out,a_->expert_mid,table+2*kExperts,table+3*kExperts,a_->indices,kTop,kLatent,kInner,false);
      Ops::Mix(a_->mixture+i*kLatent,a_->expert_out,a_->weights,kLatent);
    }
#endif
    Norm(a_->mixture,a_->mixture,w.norm,m,kLatent);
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
  void Teach(std::span<const int> tokens, int pos, bool use_anchor) {
    // Only the draft KV and index keys survive teacher forcing. Skip attention
    // readout and the draft FFN, and project all committed predecessors together.
    const int m = int(tokens.size());
    if (!m) return;
    Embed(a_->temp,tokens,1);
    Norm(a_->temp,a_->temp,plan_.embed_norm,m);
    if (!use_anchor) {
      Buffer::Copy(a_->x,a_->hidden,m*kWidth*sizeof(float));
    } else {
      Buffer::Copy(a_->x,a_->anchor,kWidth*sizeof(float));
      if (m>1) Buffer::Copy(a_->x+kWidth,a_->hidden,(m-1)*kWidth*sizeof(float));
    }
    Norm(a_->x,a_->x,plan_.hidden_norm,m);
    gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
    Mx(a_->residual,Prepare(a_->concat,m*2*kWidth),plan_.input,m);
    Norm(a_->x,a_->residual,plan_.attention_norm,m);
    Keys(plan_.draft_attention,Prepare(a_->x,m*kWidth),m);
    kv_[kDsa].StoreDraft(a_->k,a_->v,a_->ik,pos,m);
  }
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
  Weights w_;
  const WeightPlan plan_;
  Buffer work_;
  Workspace* a_;
  Buffer state_, snapshot_;
#ifdef __HIPCC__
  std::array<gpu::Cache,kDsa+1> kv_;
  const bool exact_ = NumericsExact();
  bool verifying_ = false;
#else
  Buffer scratch_;
  std::array<Buffer,kDsa+1> kv_;
#endif
  int cap_, logit_rows_ = 0;
  std::vector<float> host_;
};
}  // namespace crucible::nemochonk
