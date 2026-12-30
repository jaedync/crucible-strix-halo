#pragma once
#include "flash_ops.h"
#include "flash_batch.h"
#include "flash_state.h"

namespace crucible::nemochonk::flash {
inline void CheckPass(std::span<const int> tokens, int pos, int capacity, size_t limit) {
  Require(!tokens.empty() && tokens.size() <= limit && pos >= 0 && pos <= capacity-int(tokens.size()) &&
          std::all_of(tokens.begin(),tokens.end(),[](int id) { return id>=0 && id<kVocab; }), "invalid Flash input");
}

class Host : public Weights {
 public:
  using Weights::Weights;
  void Embed(float* x, int token) const {
    const auto* src = Vector("tok_embeddings.weight") + size_t(token)*kDim;
    std::transform(src,src+kDim,x,linear_detail::bf16_value);
  }
  void Apply(const std::string& key, const float* x, float* y, int in, int out) const {
    const auto& w = MatrixAt(key);
    Require(w.in == in && w.out == out, "invalid projection dimensions");
    ProjectCpu(w,x,y);
  }
  int Inner(const std::string& key) const { return MatrixAt(key+"w1").out; }
  bool HasVision() const { return vision.loaded; }
  std::vector<float> Image(const uint8_t* rgb, int h, int w) const {
    return CpuEncodeVisionImage(vision,rgb,h,w,kVisionLayers,kVisionHidden,kVisionHeads,kVisionInner,kDim);
  }
};

struct Scratch {
  float wide[3*kDim], x[kDim], shortcut[kDim], update[kDim], residual[kDim];
  float q[8192], k[kKWidth], v[kVWidth], gate[kGateWidth], beta[120], decay[40], heads[8192];
  float iq[1024], ik[128], iw[8], temp[kDim], concat[2*kDim], feedback[kDim];
  float logits[kExperts], down[kRank], inner[kDense], experts[kMaxRouteK*kRank];
  float mixture[kRank], routed[kDim], mix[kMaxRouteK];
  float previous[kDim], scores[kVocab];
};

struct CpuExecution {
  using Ops = CpuOps;
  static constexpr int PassRows() { return kExactChunk; }
  static const char* Arithmetic() { return "cpu-v1"; }
  explicit CpuExecution(int capacity) : dsa(dsa_scratch_bytes(capacity)/4) {}
  Scratch* Work() { return a.get(); }
  float* Hidden() { return hidden.data(); }
  static void Upload(float* dst, const float* src, int n) { std::copy_n(src,n,dst); }
  static void Fetch(float* dst, const float* src, int n) { std::copy_n(src,n,dst); }
  static void Copy(float* dst, const float* src, int n) { std::copy_n(src,n,dst); }
  static void Begin(const State&, int) {}
  static constexpr auto Select = Route;
  static constexpr auto Gdp = cpu_gdp_heads<40,true>;
  template<bool Draft>
  void Dsa(float* y, const float* q, const float* k, const float* v, const float* iq,
           const float* ik, const float* iw, const State& state, int layer, int pos) {
    Attend<Draft>(y,q,k,v,iq,ik,iw,state.LayerSegments(layer),state.PageIds(),dsa.data(),pos);
  }
  std::unique_ptr<Scratch> a = std::make_unique<Scratch>();
  std::vector<float> hidden = std::vector<float>(kDim*kExactChunk);
  std::vector<uint32_t> dsa;
};

// Each row uses the same arithmetic for prefill, verify and replay. The session
// owns acceptance. Only Commit publishes the target anchor and draft history.
template<class Projections, class Exec = CpuExecution> class Decoder final : public State {
 public:
  using Ops = typename Exec::Ops;
  template<class... Args> Decoder(int capacity, bool draft, Args&&... args)
      : State(capacity,draft), w_(std::forward<Args>(args)...),
        exec_(capacity), a_(exec_.Work()) {}
  int PassRows() const override { return Exec::PassRows(); }
  bool IsFlash() const override { return true; }
  bool HasVision() const override { return w_.HasVision(); }
  std::vector<float> EncodeVisionImage(const uint8_t* rgb, int h, int w) override {
    Require(rgb && h <= kVisionMaxImageSize && w <= kVisionMaxImageSize, "invalid Flash image");
    return w_.Image(rgb,h,w);
  }
  void DecodeBatch(std::span<const DecodeRow> rows, const AcceptRows& accept) override {
#ifdef __HIPCC__
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
      const bool scalar=rows.empty() || (rows.size()==1 && !rows.front().depth) || NumericsExact() || Routed() ||
          std::any_of(rows.begin(),rows.end(),[](const DecodeRow& r) {
            return r.route.NonNative() || !r.lookup.empty();
          });
      if (!scalar) {
        Batch batch(rows);
        ProposePacked(batch);
        batch.Pack();
        w_.PrepareRollback(batch);
        w_.Panel(exec_,*this,std::span(batch.tokens).first(batch.count),0,{},&batch);
        PackedHead(batch.count);
        logit_rows_=batch.count;
        for (int i=0;i<int(rows.size());i++)
          batch.Keep(i,accept(i,batch.windows[i].first,batch.Input(i),{}));
        CommitPacked(batch);
        return;
      }
    }
#endif
    Model::DecodeBatch(rows,accept);
  }
  void Readout() override {
    CloseWindow();
    scores_.resize(kVocab);
    exec_.Upload(a_->temp,Anchor(),kDim);
    Head(a_->temp,scores_.data());
    logit_rows_ = 1;
  }
  std::span<const float> Logits(int row) override {
    Require(row >= 0 && row < logit_rows_, "invalid Flash logit row");
    return {scores_.data()+size_t(row)*kVocab,kVocab};
  }
  void Target(std::span<const int> tokens, int pos, int rows) override {
    DiscardPass();
    CheckPass(tokens,pos,Capacity(),PassRows());
    Require(rows >= 0 && rows <= int(tokens.size()), "invalid Flash pass");
    exec_.Begin(*this,pos+int(tokens.size()));
    pending_pos_ = pos;
    std::copy(tokens.begin(),tokens.end(),pending_ids_.begin());
    if (rows) scores_.resize(size_t(rows)*kVocab);
    const int first = int(tokens.size())-rows;
#ifdef __HIPCC__
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
      if (tokens.size()>=2 && !NumericsExact() && !DynamicRouted(int(tokens.size()))) {
        exec_.CaptureRows(rows == int(tokens.size()) && rows <= 4 ? rows-1 : 0);
        w_.Panel(exec_,*this,tokens,pos,overrides_);
        for (int i=first;i<int(tokens.size());++i)
          Head(exec_.Hidden()+size_t(i)*kDim,scores_.data()+size_t(i-first)*kVocab);
        pending_ = tokens.size();
        logit_rows_ = rows;
        return;
      }

    }
#endif
    for (int i=0;i<int(tokens.size());++i) {
      float* h = exec_.Hidden()+size_t(i)*kDim;
      if constexpr (!std::is_same_v<Exec,CpuExecution>) {
        if (overrides_.empty() || !overrides_.at(i)) {
          Require(tokens[i]>=0 && tokens[i]<kVocab, "invalid Flash token");
          w_.EmbedWide1(a_->wide,tokens[i]);
        } else {
          Embed(a_->wide,tokens[i],i);
          exec_.Copy(a_->wide+kDim,a_->wide,kDim);
          exec_.Copy(a_->wide+2*kDim,a_->wide,kDim);
        }
      } else {
        Embed(a_->wide,tokens[i],i);
        exec_.Copy(a_->wide+kDim,a_->wide,kDim);
        exec_.Copy(a_->wide+2*kDim,a_->wide,kDim);
      }
      TargetRow(h,pos+i,RouteAt(i));
      if (i >= first) Head(h,scores_.data()+size_t(i-first)*kVocab);
    }
    pending_ = tokens.size();
    logit_rows_ = rows;
  }
  void Commit(std::span<const int> tokens, int pos, bool mtp) override {
    CheckPass(tokens,pos,Capacity(),PassRows());
    Require(pending_ == tokens.size() && MatchesPass(tokens,pos) && (!mtp || this->HasDraft()), "invalid Flash commit");
    if (mtp) {
      if (pos) exec_.Upload(a_->previous,Anchor(),kDim);
      if constexpr (std::is_same_v<Exec,CpuExecution>) {
        for (int i = pos ? 0 : 1; i < int(tokens.size()); ++i) {
          const auto* h = i ? exec_.Hidden()+size_t(i-1)*kDim : a_->previous;
          Draft(tokens[i],h,pos+i-1,i);
        }
      } else {
        w_.Teach(exec_,tokens,pos,Capacity(),overrides_);
      }
    }
    std::array<float,kDim> anchor;
    exec_.Fetch(anchor.data(),exec_.Hidden()+(pending_-1)*kDim,kDim);
    StoreAnchor(anchor.data());
  }
  std::vector<int> Propose(int token, int pos, int depth) override {
    Require(this->HasDraft() && depth>0 && depth<=3 && pos>0 && pos<=Capacity()-depth, "invalid Flash draft");
    exec_.Begin(*this,pos+depth);
    exec_.Upload(a_->previous,Anchor(),kDim);
    std::vector<int> ids;
    scores_.resize(kVocab);
    for (int i=0;i<depth;++i) {
      Draft(token,i ? a_->feedback : a_->previous,pos+i-1,-1);
      Head(a_->feedback,scores_.data());
      token = int(std::max_element(scores_.begin(),scores_.end()) - scores_.begin());
      ids.push_back(token);
    }
    logit_rows_ = 0;
    return ids;
  }
  void PrefillWithOverrides(std::span<const int> ids, int pos, int rows, bool mtp,
                            std::span<const int> local, std::span<const float> embeds) override {
    Require(local.size() <= ids.size() && embeds.size() == local.size()*kDim, "invalid Flash image overrides");
    overrides_.assign(ids.size(),nullptr);
    struct Clear { std::vector<const float*>& rows; ~Clear() { rows.clear(); } } clear{overrides_};
    for (size_t i=0; i<local.size(); ++i) {
      const size_t r = size_t(local[i]);
      Require(r < ids.size() && !overrides_[r], "invalid Flash image row");
      overrides_[r] = embeds.data()+i*kDim;
    }
    Prefill(ids,pos,rows,mtp);
  }
  std::string CheckpointIdentity() const override {
    return w_.Identity()+"|"+Exec::Arithmetic();
  }

 private:
  void PackedHead(int n) {
    scores_.resize(size_t(n)*kVocab);
    w_.Apply("output",exec_.Hidden(),exec_.Scores(),kDim,kVocab,n,true);
    exec_.Fetch(scores_.data(),exec_.Scores(),n*kVocab);
  }
  void ProposePacked(Batch& batch) {
    const int n=int(batch.inputs.size());
    for (int i=0;i<n;i++) {
      const auto& r=batch.inputs[i];
      const auto& w=batch.windows[i];
      Require(r.token>=0 && r.token<kVocab && r.pos>=0 && r.pos<Capacity()-w.depth &&
              (!r.mtp || this->HasDraft()) && (!w.depth || (r.pos>0 && this->HasDraft())),"invalid Flash decode window");
    }
    exec_.Bind(batch,*this);
    for (int step=0;step<3;step++) {
      batch.DraftStep(step);
      if (!batch.count) break;
      w_.DraftRows(exec_,*this,batch);
      if constexpr (!std::is_same_v<Exec,CpuExecution>) {
        std::array<int,kMaxSlots> tops{};
        std::array<float,kMaxSlots> leads{};
        w_.ProposeTop2(tops.data(),leads.data(),exec_.Hidden(),exec_.Scores(),batch.count);
        for (int i=0;i<batch.count;i++) batch.Append(batch.rows[i].window,tops[i],leads[i]);
      } else {
        constexpr int vocab=Projections::kProposalRows;
        if (scores_.size()<size_t(batch.count)*vocab) scores_.resize(size_t(batch.count)*vocab);
        w_.ProposeHead(exec_.Scores(),exec_.Hidden(),batch.count);
        exec_.Fetch(scores_.data(),exec_.Scores(),batch.count*vocab);
        for (int i=0;i<batch.count;i++) {
          const auto* p=scores_.data()+size_t(i)*vocab;
          int top=0;
          float second=-INFINITY;
          for (int t=1;t<vocab;t++) {
            if (p[t]>p[top]) { second=p[top]; top=t; }
            else second=std::max(second,p[t]);
          }
          batch.Append(batch.rows[i].window,top,p[top]-second);
        }
      }
    }
    logit_rows_=0;
  }
  void CommitPacked(const Batch& batch) {
    w_.TeachCommitted(exec_,batch);
    for (int i=0;i<int(batch.inputs.size());i++) {
      const auto& r=batch.inputs[i];
      const auto& w=batch.windows[i];
      const int last=w.first+w.kept-1;
      Select(r.slot);
      if (w.kept<w.size) {
        const float* snap=batch.rows[last].snapshot;
        if (!TrySwapPrefix(snap)) exec_.Copy(w.bank,snap,State::kGdpBankBytes/sizeof(float));
      }
      exec_.Copy(Anchor(),exec_.Hidden()+size_t(last)*kDim,kDim);
    }
    Synchronize();
    // Match the scalar API: only the final slot's committed logits remain.
    const auto& last=batch.windows[batch.inputs.size()-1];
    if (last.first) std::memmove(scores_.data(),scores_.data()+size_t(last.first)*kVocab,
                                 size_t(last.kept)*kVocab*sizeof(float));
    logit_rows_=last.kept;
  }
  bool MatchesPass(std::span<const int> tokens, int pos) const {
    return pos == pending_pos_ && tokens.size() <= pending_ && std::equal(tokens.begin(),tokens.end(),pending_ids_.begin());
  }
  void DiscardPass() override {
    pending_ = 0;
    if constexpr (!std::is_same_v<Exec,CpuExecution>) exec_.CaptureRows(0);
  }
  bool RestoreCaptured(std::span<const int> kept, int pos) override {
    Require(MatchesPass(kept,pos), "invalid Flash rollback");
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
      if (exec_.Restore(kept.size(),Gdp(0))) {
        pending_ = kept.size();
        return true;
      }
    }
    return false;
  }
  void Head(const float* h, float* dst) {
    w_.Apply("output",h,a_->scores,kDim,kVocab);
    exec_.Fetch(dst,a_->scores,kVocab);
  }
  void Embed(float* x, int token, int row) {
    Require(token>=0 && token<kVocab, "invalid Flash token");
    if (row>=0 && !overrides_.empty() && overrides_.at(row)) {
      exec_.Upload(x,overrides_[row],kDim);
      Ops::Round(x,kDim);
    } else w_.Embed(x,token);
  }
  void Wide(float* x, const std::string& read, const std::string& norm) {
    Ops::Read(x,a_->wide,w_.Vector(read),1,kDim);
    Ops::Norm(x,x,w_.Vector(norm),nullptr,1,kDim);
  }
  void TargetRow(float* h, int pos, MoeRoute route) {
    int gdp = 0, dsa = 0;
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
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
          exec_.ReadNormPair(a_->x, w_.Vector(conn0+"reader.read_logit"), w_.Vector(stem0+"_norm.weight"),
                             a_->shortcut, w_.Vector(p0+"shortcut_moe_reader.read_logit"),
                             w_.Vector(p0+"shortcut_moe_pre_norm.weight"), a_->wide, 1);
        } else {
          exec_.ReadNorm(a_->x, a_->wide, w_.Vector(conn0+"reader.read_logit"), w_.Vector(stem0+"_norm.weight"), 1);
        }
      }
      for (size_t idx = 0; idx < kLayers.size(); ++idx) {
        const auto l = layers[idx];
        const auto [p, stem, conn] = layer_names(l);
        switch (l.kind) {
          case 'M': Recurrent(p+"attention.",gdp++,false); break;
          case '*': Attention<false>(p+"attention.",dsa++,pos,false); break;
          case '-': Dense(p+"ffn.",kDense,false); break;
          case 'E': Mixture(p,route,false,false); break;
        }
        const uint16_t* wl = w_.Vector(conn+"writer.write_logit");
        const uint16_t* rl = w_.Vector(conn+"writer.retention_logit");
        const bool routed_add = (l.kind == 'E');
        if (idx + 1 < kLayers.size()) {
          const auto nl = layers[idx + 1];
          const auto [np, nstem, nconn] = layer_names(nl);
          const uint16_t* r0 = w_.Vector(nconn+"reader.read_logit");
          const uint16_t* n0 = w_.Vector(nstem+"_norm.weight");
          const bool pair = (idx + 2 < kLayers.size() && kLayers[idx + 2] == 'E');
          const uint16_t* r1 = pair ? w_.Vector(np+"shortcut_moe_reader.read_logit") : nullptr;
          const uint16_t* n1 = pair ? w_.Vector(np+"shortcut_moe_pre_norm.weight") : nullptr;
          if (routed_add) {
            if (pair) exec_.template StepResidualNorm<true,true>(a_->wide,a_->update,a_->routed,wl,rl,a_->x,r0,n0,a_->shortcut,r1,n1,1);
            else      exec_.template StepResidualNorm<true,false>(a_->wide,a_->update,a_->routed,wl,rl,a_->x,r0,n0,nullptr,nullptr,nullptr,1);
          } else {
            if (pair) exec_.template StepResidualNorm<false,true>(a_->wide,a_->update,nullptr,wl,rl,a_->x,r0,n0,a_->shortcut,r1,n1,1);
            else      exec_.template StepResidualNorm<false,false>(a_->wide,a_->update,nullptr,wl,rl,a_->x,r0,n0,nullptr,nullptr,nullptr,1);
          }
        } else {
          const uint16_t* r0 = w_.Vector("wide_residual_readout.read_logit");
          const uint16_t* n0 = w_.Vector("norm.weight");
          if (routed_add) exec_.template StepResidualNorm<true,false>(a_->wide,a_->update,a_->routed,wl,rl,h,r0,n0,nullptr,nullptr,nullptr,1);
          else            exec_.template StepResidualNorm<false,false>(a_->wide,a_->update,nullptr,wl,rl,h,r0,n0,nullptr,nullptr,nullptr,1);
        }
      }
      return;
    }
    for (const auto l : Layers()) {
      const auto p = l.Prefix(false);
      const auto stem = p+(l.kind=='E' || l.kind=='-' ? "ffn" : "attention");
      const auto connection = stem+"_connection.";
      Wide(a_->x,connection+"reader.read_logit",stem+"_norm.weight");
      if (size_t(l.index+1) < kLayers.size() && kLayers[l.index+1] == 'E')
        Wide(a_->shortcut,p+"shortcut_moe_reader.read_logit",p+"shortcut_moe_pre_norm.weight");
      switch (l.kind) {
        case 'M': Recurrent(p+"attention.",gdp++); break;
        case '*': Attention<false>(p+"attention.",dsa++,pos); break;
        case '-': Dense(p+"ffn.",kDense); break;
        case 'E': Mixture(p,route,false); break;
      }
      Ops::Write(a_->wide,a_->update,w_.Vector(connection+"writer.write_logit"),
                    w_.Vector(connection+"writer.retention_logit"),1,kDim);
    }
    Wide(h,"wide_residual_readout.read_logit","norm.weight");
  }
  void Recurrent(const std::string& p, int layer, bool round_out = true) {
    auto& a = *a_;
    if constexpr (std::is_same_v<Exec,CpuExecution>) {
      w_.Apply(p+"wq",a.x,a.q,kDim,kQWidth);
      w_.Apply(p+"wk",a.x,a.k,kDim,kKWidth);
      w_.Apply(p+"wv",a.x,a.v,kDim,kVWidth);
      w_.Apply(p+"wo_gate",a.x,a.gate,kDim,kGateWidth);
    } else w_.RecurrentInputs(p,a.x,a.q,a.k,a.v,a.gate,1);
    if constexpr (std::is_same_v<Exec,CpuExecution>) {
      w_.Apply(p+"w_decay",a.x,a.decay,kDim,40);
      w_.Apply(p+"w_beta",a.x,a.beta,kDim,120);
    } else w_.RecurrentHalfInputs(p,a.x,a.decay,a.beta,1,true);
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
      w_.GdpScalar(a.heads,a.q,a.k,a.v,a.gate,a.decay,a.beta,w_.Vector(p+"qc"),
          w_.Vector(p+"kc"),w_.Vector(p+"vc"),w_.Vector(p+"A_log"),w_.Vector(p+"dt_bias"),
          w_.Vector(p+"o_norm"),Gdp(layer));
    } else {
      exec_.Gdp(a.heads,a.q,a.k,a.v,a.gate,a.decay,a.beta,w_.Vector(p+"qc"),
          w_.Vector(p+"kc"),w_.Vector(p+"vc"),w_.Vector(p+"A_log"),w_.Vector(p+"dt_bias"),
          w_.Vector(p+"o_norm"),Gdp(layer));
    }
    w_.Apply(p+"wo",a.heads,a.update,kGateWidth,kDim);
    if (round_out) Ops::Round(a.update,kDim);
  }
  template<bool IsDraft> void Attention(const std::string& p, int layer, int pos, bool round_out = true) {
    auto& a = *a_;
    if constexpr (!std::is_same_v<Exec,CpuExecution> && !IsDraft) {
      w_.DsaInputs(p,a.x,a.q,a.k,a.v,1);
      exec_.RoundQkv(a.q,a.k,a.v,1);
    } else {
      w_.Apply(p+"wq",a.x,a.q,kDim,8192);
      w_.Apply(p+"wk",a.x,a.k,kDim,256);
      w_.Apply(p+"wv",a.x,a.v,kDim,256);
      Ops::Round(a.q,8192);
      Ops::Round(a.k,256);
      Ops::Round(a.v,256);
    }
    const auto idx = p+"indexer.";
    w_.Apply(idx+"wk",a.x,a.ik,kDim,128);
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
      exec_.RoundLayerNorm128(a.ik,w_.Vector(idx+"k_norm.weight"),w_.Vector(idx+"k_norm.bias"),1);
    } else {
      Ops::Round(a.ik,128);
      Ops::Norm(a.ik,a.ik,w_.Vector(idx+"k_norm.weight"),w_.Vector(idx+"k_norm.bias"),1,128);
    }
    if (pos >= dsa_detail::topk) {
      Ops::Norm(a.temp,a.x,w_.Vector(idx+"q_input_norm.weight"),w_.Vector(idx+"q_input_norm.bias"),1,kDim);
      w_.Apply(idx+"wq_b",a.temp,a.iq,kDim,1024);
      w_.Apply(idx+"weights_proj",a.x,a.iw,kDim,8);
      Ops::Round(a.iq,1024);
      Ops::Round(a.iw,8);
    }
    (void)Row(layer,pos);
    if constexpr (!std::is_same_v<Exec,CpuExecution> && !IsDraft) {
      if (pos < dsa_detail::topk) {
        w_.DsaScalar(exec_,layer,pos,a.heads,a.q,a.k,a.v,a.ik);
      } else {
        exec_.template Dsa<IsDraft>(a.heads,a.q,a.k,a.v,a.iq,a.ik,a.iw,*this,layer,pos);
      }
    } else {
      exec_.template Dsa<IsDraft>(a.heads,a.q,a.k,a.v,a.iq,a.ik,a.iw,*this,layer,pos);
    }
    w_.Apply(p+"wo",a.heads,a.update,8192,kDim);
    if (round_out) Ops::Round(a.update,kDim);
  }
  void Dense(const std::string& p, int width, bool round_out = true) {
    w_.Apply(p+"w1",a_->x,a_->inner,kDim,width);
    if constexpr (!std::is_same_v<Exec,CpuExecution>) exec_.Activate(a_->inner,width,false);
    else Ops::Activate(a_->inner,width);
    w_.Apply(p+"w2",a_->inner,a_->update,width,kDim);
    if (round_out) Ops::Round(a_->update,kDim);
  }
  void Mixture(const std::string& p, MoeRoute route, bool draft, bool combine_out = true) {
    auto& a = *a_;
    // Flash MTP has no shortcut norm. Both branches use the post-attention input.
    const float* src = draft ? a.x : a.shortcut;
    w_.Apply(p+"gate",src,a.logits,kDim,kExperts);
    if constexpr (!std::is_same_v<Exec,CpuExecution>) {
      if (!draft) {
        w_.MoePreInputs(p,a.x,src,a.inner,a.down,1);
        exec_.Activate(a.inner,kExpert,false);
        const int* ids = exec_.Select(a.mix,a.logits,w_.Bias(p),route);
        w_.Experts(p,ids,route.top_k,a.down,a.experts,false);
        if (route.top_k == kTop) exec_.MixNorm(a.mixture,a.experts,a.mix,w_.Vector(p+"routed_expert_norm.weight"),1);
        else {
          Ops::Mix(a.mixture,a.experts,a.mix,kRank,1,route.top_k);
          Ops::Norm(a.mixture,a.mixture,w_.Vector(p+"routed_expert_norm.weight"),nullptr,1,kRank,true);
        }
        w_.MoePostInputs(p,a.inner,a.mixture,a.update,a.routed,1);
        if (combine_out) {
          Ops::Round(a.routed,kDim);
          Ops::Round(a.update,kDim);
          Ops::Add(a.update,a.update,a.routed,kDim,false);
        }
        return;
      }
    }
    w_.Apply(p+"routed_expert_down_proj",src,a.down,kDim,kRank);
    if constexpr (std::is_same_v<Exec,CpuExecution>) {
      int selected[kMaxRouteK];
      exec_.Select(selected,a.mix,a.logits,w_.Bias(p),route);
      for (int j=0; j<route.top_k; ++j) {
        auto e = p+"experts."+std::to_string(selected[j])+".";
        const int inner = w_.Inner(e);
        w_.Apply(e+"w1",a.down,a.inner,kRank,inner);
        Ops::Activate(a.inner,inner,true);
        w_.Apply(e+"w2",a.inner,a.experts+j*kRank,inner,kRank);
      }
    } else {
      const int* ids = exec_.Select(a.mix,a.logits,w_.Bias(p),route);
      w_.Experts(p,ids,route.top_k,a.down,a.experts,draft);
    }
    Ops::Mix(a.mixture,a.experts,a.mix,kRank,1,route.top_k);
    Ops::Norm(a.mixture,a.mixture,w_.Vector(p+"routed_expert_norm.weight"),nullptr,1,kRank,true);
    w_.Apply(p+"routed_expert_up_proj",a.mixture,a.routed,kRank,kDim);
    Ops::Round(a.routed,kDim);
    Dense(p+"shared.",kExpert);
    Ops::Add(a.update,a.update,a.routed,kDim,draft);
  }
  void Draft(int token, const float* h, int pos, int row) {
    auto& a = *a_;
    const std::string p = "mtp_layers.0.";
    Embed(a.concat,token,row);
    Ops::Norm(a.concat,a.concat,w_.Vector("mtp_norm_e"),nullptr,1,kDim,true);
    Ops::Norm(a.concat+kDim,h,w_.Vector("mtp_norm_h"),nullptr,1,kDim,true);
    w_.Apply("mtp_linear",a.concat,a.residual,2*kDim,kDim);
    Ops::Round(a.residual,kDim);
    Ops::Norm(a.x,a.residual,w_.Vector(p+"attention_norm.weight"),nullptr,1,kDim,true);
    Attention<true>(p+"attention.",kDraftLayer,pos);
    Ops::Add(a.residual,a.residual,a.update,kDim,false);
    Ops::Norm(a.x,a.residual,w_.Vector(p+"ffn_norm.weight"),nullptr,1,kDim,true);
    Ops::Round(a.residual,kDim);
    Mixture(p,{},true);
    Ops::Add(a.residual,a.residual,a.update,kDim,false);
    Ops::Norm(a.feedback,a.residual,w_.Vector("mtp_norm"),nullptr,1,kDim,true);
  }
  Projections w_;
  Exec exec_;
  Scratch* a_;
  std::array<int,4*kExactChunk> pending_ids_{};
  int pending_pos_ = 0;
  size_t pending_ = 0;
  std::vector<float> scores_;
  std::vector<const float*> overrides_;
};
}  // namespace crucible::nemochonk::flash
