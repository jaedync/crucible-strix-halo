#pragma once

namespace crucible::nemochonk {
// A pass points into the caller's stack. Drafts and interrupted target
// passes must not leave any rows visible through the engine's logit API.
class PassScope {
 public:
  PassScope(const gpu::Pass*& active,int& rows,const gpu::Pass& pass,
            bool* ablate_active=nullptr,uint64_t* stock_mask=nullptr)
      : active_(active),rows_(rows),ablate_active_(ablate_active),stock_mask_(stock_mask) {
    active_=&pass;
  }
  PassScope(const PassScope&)=delete;
  PassScope& operator=(const PassScope&)=delete;
  ~PassScope() {
    active_=nullptr;
    if (ablate_active_) *ablate_active_=false;
    if (stock_mask_) *stock_mask_=0;
    if (!committed_) rows_=0;
  }
  void Publish() { committed_=true; }
 private:
  const gpu::Pass*& active_;
  int& rows_;
  bool* ablate_active_;
  uint64_t* stock_mask_;
  bool committed_=false;
};

inline void Network::RunRecurrent(kernels::GdpRows io,kernels::GdpWeights weights,int layer) {
  // The Y coordinate is a sequence, never a row. Each block advances the
  // complete interval for one head, including every tentative GDP state.
  const dim3 grid(kernels::kGdpHeads,pass_->sequences);
  auto launch=[&]<bool Save>() {
    kernels::gdp_detail::scan<512,Save,true,false,true><<<grid,512>>>(0,weights,io,{}, {},DevicePass()->gdp,layer);
    HIP_OK(hipGetLastError());
  };
  if (pass_->verify) launch.template operator()<true>();
  else launch.template operator()<false>();
}

inline void Network::BatchHead(const float* h, int m) {
  compacted_=false;
  logit_rows_=m;
  host_.clear();
  if (exact_) {
    gpu::ExactHead(plan_.head,h,Scores(),m);
    return;
  }
  auto* a=&a_->gpu;
  const auto* scores=TargetScores(h,Scores(),m);
  gpu::SelectTarget(a,scores,m,selected_.data());
  if (!pass_->sampled) return;
  HIP_OK(hipMemsetAsync(a->packets,0,m*sizeof(Packet),0));
  gpu::Gather<true><<<dim3(gpu::kCandidates,m),256>>>(scores,a->target,a->packets,0,DevicePass()->races);
  Buffer::Fetch(packets_.data(),a->packets,m*sizeof(Packet));
  for (int i=0;i<m;++i) if (pass_->races[i].temperature>0) selected_[i]=-2;
}

inline void Network::DraftRows(const gpu::Pass& p,int m) {
  if (FuseDecode(m)) {
    DecodeDraft({plan_.embedding,DevicePass()->tokens,DevicePass()->source,nullptr,nullptr},m,0,a_->hidden);
  } else {
    gpu::DraftInputs(DevicePass(),plan_.embedding,a_->temp,a_->x,m);
    Norm(a_->temp,a_->temp,plan_.embed_norm,m);
    Norm(a_->x,a_->x,plan_.hidden_norm,m);
    gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
    Mx(a_->residual,Prepare(a_->concat,2*m*kWidth),plan_.input,m);
    Norm(a_->shortcut,a_->residual,plan_.shortcut_norm,m);
    Norm(a_->x,a_->residual,plan_.attention_norm,m);
    Attention(plan_.draft_attention,m,0,kDsa);
    Ops::Add(a_->residual,a_->residual,a_->update,m*kWidth,false);
    Norm(a_->x,a_->residual,plan_.ffn_norm,m);
    Ops::Round(a_->residual,m*kWidth);
    Mixture(plan_.draft_experts,m,true);
    Ops::Add(a_->residual,a_->residual,a_->update,m*kWidth,false);
    Norm(a_->hidden,a_->residual,plan_.final_norm,m);
  }
  if (exact_) gpu::ExactHead(plan_.head,a_->hidden,Scores(),m);
  else {
    // The contextual tail must see the last committed target row, not
    // the last row that happened to occupy the shared result buffer.
    static_assert(sizeof(a_->expert_mid)>=kMaxSlots*kVocab*sizeof(float));
    gpu::GatherRows<<<dim3(kVocab/256,m),256>>>(a_->expert_mid,DevicePass()->prior,kVocab);
    HIP_OK(kernels::g64::Draft(plan_.draft_head,a_->hidden,Scores(),m,kVocab));
    HIP_OK(kernels::g64::DraftBands(plan_.target_head,plan_.target_tail,a_->hidden,Scores(),
                                    a_->expert_mid,plan_.draft_head.n,m));
  }
  gpu::SelectDraft(&a_->gpu,Scores(),m,DevicePass(),p.sampled);
}

inline void Network::ProposeBatch(std::span<const DecodeRow> rows,gpu::Windows& windows) {
  for (int step=0;step<3;++step) {
    gpu::Pass p{};
    int active[kMaxSlots];
    for (size_t i=0;i<rows.size();++i) {
      const auto& r=rows[i];
      const auto& w=windows[i];
      if (w.stopped || step>=r.depth) continue;
      auto& s=*slots_[r.slot];
      active[p.count]=int(i);
      p.source[p.count]=step ? w.feedback : s.Anchor();
      p.prior[p.count]=reinterpret_cast<float*>(s.prior.Data());
      p.attention[kDsa].Add(s.kv[kDsa],r.pos+step-1);
      p.Append(w.input[step],r.pos+step+1,s.race);
    }
    if (!p.count) break;
    PassScope scope(pass_,logit_rows_,p);
    Buffer::Upload(DevicePass(),&p,sizeof(p));
    DraftRows(p,p.count);
    int ids[kMaxSlots];
    Buffer::Fetch(ids,a_->gpu.target,p.count*sizeof(int));
    std::array<float,kMaxSlots*gpu::kCandidates> scores;
    if (!exact_) Buffer::Fetch(scores.data(),a_->gpu.maxima,p.count*gpu::kCandidates*sizeof(float));
    for (int i=0;i<p.count;++i) {
      auto& w=windows[active[i]];
      const auto action=exact_ ? DraftAction::Continue : PlanDraft(step,ScoreLead(scores.data()+i*gpu::kCandidates));
      w.stopped=action!=DraftAction::Continue;
      if (action==DraftAction::Discard) continue;
      w.feedback=a_->hidden+i*kWidth;
      w.input[w.count++]=ids[i];
    }
  }
}

inline void Network::TeachBatch(std::span<const DecodeRow> rows,const gpu::Windows& windows) {
  gpu::Pass p{};
  for (size_t i=0;i<rows.size();++i) {
    const auto& r=rows[i];
    if (!r.mtp) continue;
    const auto& w=windows[i];
    auto& s=*slots_[r.slot];
    // Proposal zero already used the true anchor. Replace subsequent
    // provisional rows with teacher-forced keys from this slot only.
    // At the AR crossover no draft KV was written. A later, narrower
    // batch may use it, so include the first row in teacher forcing.
    for (int j=r.depth>0 && UseBatchDraft(int(rows.size()),exact_);j<w.kept;++j) {
      p.source[p.count]=j ? a_->hidden+(w.first+j-1)*kWidth : s.Anchor();
      p.attention[kDsa].Add(s.kv[kDsa],r.pos+j-1);
      p.Append(w.input[j],0,{});
    }
  }
  const int m=p.count;
  if (!m) return;
  Buffer::Upload(DevicePass(),&p,sizeof(p));
  if (FuseDecode(m))
    return DecodeDraft({plan_.embedding,DevicePass()->tokens,DevicePass()->source,nullptr,nullptr},m,0,nullptr);
  gpu::DraftInputs(DevicePass(),plan_.embedding,a_->temp,a_->x,m);
  Norm(a_->temp,a_->temp,plan_.embed_norm,m);
  Norm(a_->x,a_->x,plan_.hidden_norm,m);
  gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
  Mx(a_->residual,Prepare(a_->concat,2*m*kWidth),plan_.input,m);
  Norm(a_->x,a_->residual,plan_.attention_norm,m);
  Keys(plan_.draft_attention,Prepare(a_->x,m*kWidth),m);
  gpu::PackRows<true><<<m,160>>>(DevicePass()->attention[kDsa].rows,a_->k,a_->v,nullptr,a_->ik,nullptr,nullptr);
  HIP_OK(hipGetLastError());
}

inline void Network::CommitBatch(std::span<const DecodeRow> rows,const gpu::Windows& windows) {
  TeachBatch(rows,windows);
  logit_rows_=0;
  for (size_t i=0;i<rows.size();++i) {
    const auto& w=windows[i];
    auto& s=*slots_[rows[i].slot];
    if (w.count>1) {
      if (exact_) gpu::Accept(s.live.Data(),s.saved.Data(),w.kept);
      else s.gdp_map.Commit(w.kept);
    }
    const int last=w.first+w.kept-1;
    Buffer::Copy(s.Anchor(),a_->hidden+last*kWidth,kWidth*sizeof(float));
    if (!exact_) {
      // A one-slot lookup miss returns to scalar drafting on the next pass.
      float* prior=slots_[1] ? reinterpret_cast<float*>(s.prior.Data()) : a_->logits;
      Buffer::Copy(prior,Scores()+last*kVocab,kVocab*sizeof(float));
    }
    // The ABI may copy only emitted rows, never a rejected suffix.
    for (int j=w.first;j<=last;++j) published_[logit_rows_++]=j;
  }
  compacted_=true;
  CheckLaunch();
}

inline void Network::VerifyTree(int pos,TreeWindow window,const AcceptRows& accept) {
  const auto fork=window.fork;
  Require(!exact_ && !slots_[1] && pos>0 && window.Valid() && pos<=cap_-window.count,
          "invalid tree window");
  for (int token:window.Input()) Require(token>=0 && token<kVocab,"invalid tree input");
  Save();
  fork_=fork;
  try {
    Target(window.Input(),pos,window.count);
    const int end=accept(0,0,window.Input(),fork);
    Require(end>=1 && end<=window.count,"invalid tree commit");
    const int last=end-1;
    const int depth=fork.Depth(last);
    if (fork.Lateral(last)) {
      // Compact just the final node. Its hidden state becomes the next
      // anchor, its logits rank the next draft, and the ABI sees no holes.
      for (int j=0;j<kDsa;++j) slot_->kv[j].Promote(pos+depth,pos+last);
      Buffer::Copy(a_->hidden+depth*kWidth,a_->hidden+last*kWidth,kWidth*sizeof(float));
      // Lazy full logits read this copy after the ordinary workspace changes.
      if (screened_) Buffer::Copy(Screen()->hidden+depth*kWidth,Screen()->hidden+last*kWidth,kWidth*sizeof(float));
      Buffer::Copy(a_->logits+depth*kVocab,a_->logits+last*kVocab,kVocab*sizeof(float));
      if (slot_->race.temperature>0) packets_[depth]=packets_[last];
      else selected_[depth]=selected_[last];
      host_.clear();
      window.tokens[depth]=window.tokens[last];
    }
    fork_={};
    logit_rows_=depth+1;
    CommitPath(window.Input().first(logit_rows_),pos,true,last);
  } catch (...) {
    fork_={};
    verifying_=false;
    gdp_mapped_verify_=false;
    logit_rows_=0;
    throw;
  }
}

inline void Network::DecodeBatch(std::span<const DecodeRow> rows,const AcceptRows& accept) {
  if (!exact_ && metadata_.Data() && !slots_[1] && rows.size()==1 && rows[0].depth>=3 &&
      rows[0].mtp && rows[0].lookup.empty() && (slots_[0]->race.temperature>0 || rows[0].depth>3)) {
    const auto& r=rows.front();
    Require(!r.slot && r.depth<=kTreeDepth && r.pos>0 && r.pos<cap_-r.depth,"invalid tree span");
    Select(0);
    const auto window=PlanTree(r.token,[&](int step,int token) {
      // Only the verifier branches. Drafting still follows one path.
      const auto* h=step ? a_->feedback : slot_->Anchor();
      DecodeDraft({Embedding(token),nullptr,nullptr,h,nullptr},1,r.pos+step-1,a_->feedback);
      // Gather into the existing packet scratch, which aliases the scalar
      // draft logits. Use the separate packed-pass buffer for draft scores.
      DraftScores(Scores());
      // Collect nearby greedy alternatives without perturbing the scores.
      Race gather=slot_->race;
      if (!gather.temperature) { gather.temperature=1; gather.margin=-6; }
      gpu::SelectTarget(&a_->gpu,Scores(),1,selected_.data(),packets_.data(),gather);
      return RankDraft(packets_[0],slot_->race,r.pos+step+1,step);
    },r.depth,std::min(cap_-r.pos,TreeRows(r.depth)));
    return VerifyTree(r.pos,window,accept);
  }
  if (!metadata_.Data() || (!slots_[1] && rows.size()==1 && rows[0].lookup.empty()))
    return Model::DecodeBatch(rows,accept);
  Require(!rows.empty() && rows.size()<=kMaxSlots,"invalid slot batch");
  gpu::Windows windows{};
  unsigned used=0;
  for (size_t i=0;i<rows.size();++i) {
    const auto& r=rows[i];
    Require(r.slot>=0 && r.slot<kMaxSlots && slots_[r.slot] && !(used&(1u<<r.slot)) &&
            r.depth>=0 && r.depth<=3 && r.pos>0 && r.pos<cap_-r.depth,"invalid slot window");
    used|=1u<<r.slot;
    auto& w=windows[i];
    w.input[0]=r.token;
    if (!r.lookup.empty()) {
      Require(!r.depth && r.lookup.size()<kLookupRows && int(r.lookup.size())<cap_-r.pos,
              "invalid lookup span");
      std::copy(r.lookup.begin(),r.lookup.end(),w.input+1);
      w.count+=int(r.lookup.size());
    }
  }
  if (UseBatchDraft(int(rows.size()),exact_)) ProposeBatch(rows,windows);
  gpu::Pass p{};
  for (size_t i=0;i<rows.size();++i) {
    const auto& r=rows[i];
    auto& w=windows[i];
    auto& s=*slots_[r.slot];
    w.first=p.count;
    p.verify|=w.count>1;
    if (exact_) MaterializeLive(s);
    p.gdp[p.sequences++]={reinterpret_cast<float*>(s.live.Data()),reinterpret_cast<float*>(s.saved.Data()),
                          w.first,w.count,s.gdp_map};
    for (int j=0;j<w.count;++j) {
      for (int l=0;l<kDsa;++l) p.attention[l].Add(s.kv[l],r.pos+j);
      p.Append(w.input[j],r.pos+j,s.race);
    }
  }
  PassScope scope(pass_,logit_rows_,p,&batch_ablate_active_,&batch_stock_mask_);
  if (ablation_active_) {
    if (!ablate_request_mode_) {
      batch_ablate_active_ = true;
      batch_stock_mask_ = 0;
    } else {
      std::vector<bool> row_ablate;
      row_ablate.reserve(size_t(p.count));
      for (size_t i=0;i<rows.size();++i) {
        const bool on = slots_[rows[i].slot]->ablate;
        for (int j=0;j<windows[i].count;++j) row_ablate.push_back(on);
      }
      batch_stock_mask_ = BuildBatchStockMask(row_ablate, batch_ablate_active_);
    }
  }
  Buffer::Upload(DevicePass(),&p,sizeof(p));
  Target({p.tokens,size_t(p.count)},0,p.count);
  for (size_t i=0;i<rows.size();++i) {
    auto& w=windows[i];
    w.kept=accept(int(i),w.first,{w.input,size_t(w.count)},{});
    Require(w.kept>0 && w.kept<=w.count,"invalid committed row count");
  }
  CommitBatch(rows,windows);
  scope.Publish();
}
}  // namespace crucible::nemochonk
