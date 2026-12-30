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

inline void Network::InitRabitq() {
  const char* path = RabitqPathFromEnv();
  use_v1_ = !path && HeadScreenFromEnv();
  if (!path) return;
  try {
    rq_ = std::make_unique<rabitq::Index>();
    kernels::screen::Init(*rq_, plan_.target_head, plan_.target_tail, path);
  } catch (const std::exception& e) {
    rq_.reset();
    std::fprintf(stderr, "RaBitQ: full head (%s)\n", e.what());
  }
}

// The draft needs a score in every band, even if the target sampler
// excludes the entire band. Store coarse scores as the draft prior and
// put only exact scores in the selection buffer. Never expose either
// through Logits(). An ineligible row sends the whole batch to Readout.
inline const float* Network::TargetScores(const float* h,float* prior,int rows) {
  static_assert(sizeof(a_->x)>=kernels::screen::max_rows*kVocab*sizeof(float));
  double margin=0;
  screened_=(use_v1_ || rabitq::UseBaseline()) && rows<=kernels::screen::max_rows;
  for (int i=0;i<rows && screened_;++i) {
    const auto& race=pass_ ? pass_->races[i] : slot_->race;
    screened_=race.screen && race.margin>=-6 && race.margin<=0;
    margin=std::min(margin,race.margin);
  }
  if (!screened_) {
    HIP_OK(kernels::g64::Readout(plan_.target_head,plan_.target_tail,h,prior,rows,
                                 reinterpret_cast<uint32_t*>(a_->gpu.prepared)));
    return prior;
  }
  HIP_OK(kernels::screen::Project(plan_.target_head,plan_.target_tail,Screen(),h,prior,a_->x,rows,margin));
#ifdef RABITQ_BENCH
  if (rabitq_request && rabitq::UseBaseline()) ++rabitq::bench::baseline_calls;
#endif
  return a_->x;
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
    const auto head=DraftHeadMatrix();
    HIP_OK(kernels::g64::Draft(head,a_->hidden,Scores(),m,kVocab));
    HIP_OK(kernels::g64::DraftScreenBands(ScreenFullMatrix(),a_->hidden,Scores(),
                                          a_->expert_mid,head.n,m,false));
  }
  gpu::SelectDraft(&a_->gpu,Scores(),m,DevicePass(),p.sampled);
}

inline void Network::ProposeBatch(std::span<const DecodeRow> rows,gpu::Windows& windows) {
  // Direct DecodeBatch callers may still request depth 3. Cap each step to
  // BatchDraftDepth so C=6..8 default mode stays degraded, including rollback --batch.
  const int active=int(rows.size());
  for (int step=0;step<3;++step) {
    gpu::Pass p{};
    int active_rows[kMaxSlots];
    for (size_t i=0;i<rows.size();++i) {
      const auto& r=rows[i];
      const auto& w=windows[i];
      if (w.stopped || step>=BatchProposeDepth(r.depth,active,exact_)) continue;
      auto& s=*slots_[r.slot];
      if (!exact_ && s.prior.Data()) Require(s.prior_valid,"proposal needs a target row");
      active_rows[p.count]=int(i);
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
      auto& w=windows[active_rows[i]];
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
      if (slots_[1]) s.prior_valid=true;
    }
    // The ABI may copy only emitted rows, never a rejected suffix.
    for (int j=w.first;j<=last;++j) published_[logit_rows_++]=j;
  }
  compacted_=true;
  CheckLaunch();
}

inline void Network::VerifyTree(int pos,TreeWindow window,MoeRoute route,const AcceptRows& accept) {
  const auto fork=window.fork;
  Require(!exact_ && pos>0 && window.Valid() && pos<=cap_-window.count,
          "invalid tree window");
  for (int token:window.Input()) Require(token>=0 && token<kVocab,"invalid tree input");
  Save();
  fork_=fork;
  try {
    RouteDumpBufferScope dump_scope(*this, RouteDumpActive());
    auto target=[&] { Target(window.Input(),pos,window.count); };
    if (!route.NonNative()) target();
    else WithRoutes({&route,1},target);
    const int end=accept(0,0,window.Input(),fork);
    Require(end>=1 && end<=window.count,"invalid tree commit");
    const int last=end-1;
    int8_t path[kTreeMaxRows];
    const int depth=fork.Path(last,path);
    if (dump_scope.active) {
      std::array<int, kTreeMaxRows> committed_rows{};
      for (int d = 0; d <= depth; ++d) committed_rows[size_t(d)] = int(path[d]);
      dump_scope.Flush(std::span<const int>(committed_rows.data(), size_t(depth + 1)));
    }
    for (int d=1;d<=depth;++d) {
      const int src=path[d];
      if (src==d) continue;
      // Compact every off-spine node on the accepted path in topological order
      // (src >= d always), so hidden states, KV, logits, and ABI stay hole-free.
      for (int j=0;j<kDsa;++j) slot_->kv[j].Promote(pos+d,pos+src);
      Buffer::Copy(a_->hidden+d*kWidth,a_->hidden+src*kWidth,kWidth*sizeof(float));
      if (screened_) Buffer::Copy(Screen()->hidden+d*kWidth,Screen()->hidden+src*kWidth,kWidth*sizeof(float));
      Buffer::Copy(a_->logits+d*kVocab,a_->logits+src*kVocab,kVocab*sizeof(float));
      if (slot_->race.temperature>0) packets_[d]=packets_[src];
      else selected_[d]=selected_[src];
      host_.clear();
      window.tokens[d]=window.tokens[src];
    }
    fork_={};
    logit_rows_=depth+1;
    CommitPath(window.Input().first(logit_rows_),pos,true,last,fork);
  } catch (...) {
    fork_={};
    verifying_=false;
    gdp_mapped_verify_=false;
    logit_rows_=0;
    throw;
  }
}

inline void Network::AttendWideTree16(int layer, int pos, int m) {
  auto& kv = slot_->kv[layer];
  auto* att = &a_->gpu.attention;
  auto row = kv.Row(pos);
  HIP_OK(kernels::launch_dsa_pack_kv(a_->k, a_->v, static_cast<kernels::DsaKvRow*>(row.kv), m, nullptr,
                                     row.page_ids, pos, row.kv_segs));
  const int context = pos + m;
  const int count = std::min(context, kernels::kDsaTopK);
  auto run_mqa = [&](const float* q, float* out, kernels::DsaBatch batch) {
    if (!exact_) {
      HIP_OK(kernels::dsa_decode_fast::LaunchFastMqaDecode(
          q, static_cast<const kernels::DsaKvRow*>(row.kv), att->ids, out, batch, batch.queries, count,
          att->partials, sizeof(att->partials), nullptr));
    } else {
      HIP_OK((kernels::launch_dsa_mqa<false, kernels::DsaKvRow>(
          q, static_cast<const kernels::DsaKvRow*>(row.kv), att->ids, out, nullptr, batch, count,
          gpu::AttentionScratch::kSplits, att->partials, sizeof(att->partials), nullptr)));
    }
  };
  if (context <= kernels::kDsaTopK) {
    kernels::dsa_detail::pack_index<><<<m, 160>>>(nullptr, a_->ik, nullptr, nullptr, row.pages, pos,
                                                  row.page_ids, 0, row.idx_segs);
    dflash2_gpu::LaunchTreeIds16(att->ids, count, pos, m, dflash_wide_fork_, nullptr);
    kernels::DsaBatch batch{m, context, pos, row.page_ids, row.kv_segs, row.idx_segs};
    run_mqa(a_->q, a_->heads, batch);
  } else {
    HIP_OK(kernels::launch_dsa_pack_index(a_->iq, a_->ik, a_->iw, att->queries, row.pages, m, pos, nullptr,
                                          row.page_ids, 0, row.idx_segs));
    const int limit = std::min(gpu::AttentionScratch::kScoreCount / context, 8);
    for (int r = 0; r < m; r += limit) {
      const int q_batch = std::min(limit, m - r);
      kernels::DsaBatch batch{q_batch, context, pos + r, row.page_ids, row.kv_segs, row.idx_segs};
      if (!exact_) {
        HIP_OK(kernels::dsa_decode_fast::LaunchFastIndexScoresF16<false>(
            att->queries + r, row.pages, att->scores, batch, nullptr));
      } else {
        HIP_OK((kernels::launch_dsa_index_scores<6, false>(
            att->queries + r, row.pages, att->scores, batch, nullptr)));
      }
      dflash2_gpu::LaunchMaskSiblings16(att->scores, context, pos, r, q_batch, dflash_wide_fork_, nullptr);
      HIP_OK(kernels::launch_dsa_select_fast(att->scores, att->ids, batch, q_batch, count,
                                             att->retained, sizeof(att->retained), nullptr));
      run_mqa(a_->q + r * 4096, a_->heads + r * 4096, batch);
    }
  }
}

inline void Network::VerifyWideTree(int pos, std::span<const int> tokens, DFlashTreeFork fork,
                                    float* wide_gdp_saved, const AcceptWideRows& accept) {
  const int M = int(tokens.size());
  Require(M >= 1 && M <= dflash::kBlockRows && pos > 0 && pos <= cap_ - M, "invalid wide tree window");
  for (int token : tokens) Require(token >= 0 && token < kVocab, "invalid wide tree input");
  const bool use_wide = (M > kLookupRows) || (exact_ && fork.Branched());
  if (use_wide) Require(wide_gdp_saved || dflash_gpu_, "missing wide GDP scratch");
  Save();
  struct WideGuard {
    Network& net;
    float* prev_saved;
    ~WideGuard() {
      net.dflash_wide_verify_ = false;
      net.dflash_wide_fork_ = {};
      net.fork_ = {};
      net.verifying_ = false;
      net.gdp_mapped_verify_ = false;
      net.wide_gdp_saved_override_ = prev_saved;
    }
  } guard{*this, wide_gdp_saved_override_};
  wide_gdp_saved_override_ = wide_gdp_saved;
  verifying_ = (M > 1);
  if (use_wide) {
    dflash_wide_verify_ = true;
    dflash_wide_fork_ = fork;
  } else if (fork.Branched()) {
    fork_ = NarrowDFlashFork(fork);
  }
  Target(tokens, pos, M);
  const int end = accept(0, 0, tokens, fork);
  Require(end >= 1 && end <= M, "invalid wide tree commit");
  const int last = end - 1;
  int8_t path_buf[dflash::kBlockRows];
  const int depth = fork.Path(last, path_buf);
  const int kept = depth + 1;
  float* logit_base = dflash_wide_logits_ ? Scores() : a_->logits;
  for (int d = 1; d <= depth; ++d) {
    const int src = int(path_buf[d]);
    if (src == d) continue;
    for (int j = 0; j < kDsa; ++j) slot_->kv[j].Promote(pos + d, pos + src);
    Buffer::Copy(a_->hidden + d * kWidth, a_->hidden + src * kWidth, kWidth * sizeof(float));
    if (screened_) Buffer::Copy(Screen()->hidden + d * kWidth, Screen()->hidden + src * kWidth, kWidth * sizeof(float));
    Buffer::Copy(logit_base + d * kVocab, logit_base + src * kVocab, kVocab * sizeof(float));
    if (slot_->race.temperature > 0) packets_[d] = packets_[src];
    else selected_[d] = selected_[src];
    host_.clear();
  }
  logit_rows_ = kept;
  if (M > 1) {
    if (use_wide) {
      dflash2_gpu::LaunchWideGdpAccept(reinterpret_cast<float*>(slot_->live.Data()), WideGdpSaved(), last, fork, nullptr);
    } else if (gdp_mapped_verify_) {
      slot_->gdp_map.Commit(kept, last, fork_);
    } else {
      gpu::Accept(slot_->live.Data(), slot_->saved.Data(), kept, last, fork_);
    }
  }
  Buffer::Copy(slot_->Anchor(), a_->hidden + depth * kWidth, kWidth * sizeof(float));
}

inline void Network::DecodeBatch(std::span<const DecodeRow> rows,const AcceptRows& accept) {
  if (!exact_ && metadata_.Data() && rows.size()==1 && rows[0].depth>=3 &&
      rows[0].mtp && rows[0].lookup.empty()) {
    const auto& r=rows.front();
    Require(r.slot>=0 && r.slot<kMaxSlots && slots_[r.slot] && r.depth<=kTreeDepth &&
            r.pos>0 && r.pos<cap_-r.depth,"invalid tree span");
    Select(r.slot);
    Race gather=slot_->race;
    if (!gather.temperature) { gather.temperature=1; gather.margin=-6; }
    bool paired_step1=false;
    auto propose_one=[&](int step,int token) {
      const auto* h=step==0 ? slot_->Anchor() : (step==2 && paired_step1 ? a_->anchor : a_->feedback);
      DecodeDraft({Embedding(token),nullptr,nullptr,h,nullptr},1,r.pos+step-1,a_->feedback);
      DraftScores(Scores(),1,a_->feedback);
      gpu::SelectTarget(&a_->gpu,Scores(),1,selected_.data(),packets_.data(),gather);
      return RankDraft(packets_[0],slot_->race,r.pos+step+1,step);
    };
    auto propose_pair=[&](int t0,int t1) -> std::pair<DraftPair,DraftPair> {
      // Both siblings share step-0 feedback (h0) and attend independently to [0..r.pos-1] + self.
      // Workspace stores anchor[kWidth] immediately before feedback[kWidth].
      static_assert(offsetof(Workspace,feedback)-offsetof(Workspace,anchor)==kWidth*sizeof(float));
      Buffer::Copy(a_->anchor,a_->feedback,kWidth*sizeof(float));
      const int pair_ids[2]={t0,t1};
      Buffer::Upload(a_->gpu.tokens,pair_ids,sizeof(pair_ids));
      draft_fork_=TreeFork::Siblings();
      try {
        DecodeDraft({plan_.embedding,a_->gpu.tokens,nullptr,a_->anchor,nullptr},2,r.pos,a_->anchor);
        draft_fork_={};
      } catch (...) {
        draft_fork_={};
        throw;
      }
      paired_step1=true;
      DraftScores(Scores(),2,a_->anchor);
      gpu::SelectTarget(&a_->gpu,Scores(),2,selected_.data(),packets_.data(),gather);
      return {RankDraft(packets_[0],slot_->race,r.pos+2,1), RankDraft(packets_[1],slot_->race,r.pos+2,1)};
    };
    const bool allow_pair=r.pos+2<cap_;
    const auto window=PlanTree2(r.token,propose_one,propose_pair,r.depth,
                                std::min(cap_-r.pos,TreeRows(r.depth)),allow_pair);
    if (route_dump_.Enabled()) {
      struct RestoreDump {
        Network& n;
        uint64_t mask;
        ~RestoreDump() { n.dump_thinking_mask_=mask; }
      } restore{*this,dump_thinking_mask_};
      dump_thinking_mask_=r.thinking ? ~uint64_t(0) : 0ull;
      return VerifyTree(r.pos,window,r.route,accept);
    }
    return VerifyTree(r.pos,window,r.route,accept);
  }
  if (!metadata_.Data() || (rows.size()==1 && rows[0].lookup.empty()))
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
  struct RestoreBatchDump {
    Network& n;
    uint64_t mask;
    bool active;
    ~RestoreBatchDump() {
      if (active) {
        n.dump_thinking_mask_=mask;
        n.dump_batch_slots_.clear();
      }
    }
  } dump_guard{*this,dump_thinking_mask_,route_dump_.Enabled()};
  if (route_dump_.Enabled()) {
    uint64_t mask=0;
    dump_batch_slots_.clear();
    dump_batch_slots_.reserve(size_t(p.count));
    for (size_t i=0;i<rows.size();++i) {
      for (int j=0;j<windows[i].count;++j) {
        const int row_idx=windows[i].first+j;
        if (rows[i].thinking && row_idx<64) mask|=uint64_t(1)<<row_idx;
        dump_batch_slots_.push_back(uint16_t(rows[i].slot));
      }
    }
    dump_thinking_mask_=mask;
  }
  // Keep all packed rows in one target call. The projection plan can then
  // share each weight tile across sequences, including tentative rows.
  RouteDumpBufferScope dump_scope(*this, RouteDumpActive() && p.verify);
  auto target=[&] { Target({p.tokens,size_t(p.count)},0,p.count); };
  if (std::any_of(rows.begin(),rows.end(),[](const auto& r){ return r.route.NonNative(); })) {
    // Native peers may have several verification rows. Preserve their offsets
    // for sampling, rollback and the ABI's compacted logits.
    std::array<MoeRoute,gpu::kBatchRows> routes;
    for (size_t i=0;i<rows.size();++i)
      std::fill_n(routes.begin()+windows[i].first,windows[i].count,rows[i].route);
    WithRoutes(std::span(routes).first(p.count),target);
  } else target();
  for (size_t i=0;i<rows.size();++i) {
    auto& w=windows[i];
    w.kept=accept(int(i),w.first,{w.input,size_t(w.count)},{});
    Require(w.kept>0 && w.kept<=w.count,"invalid committed row count");
  }
  if (dump_scope.active) {
    std::vector<int> committed_rows;
    committed_rows.reserve(size_t(p.count));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int j = 0; j < windows[i].kept; ++j) committed_rows.push_back(windows[i].first + j);
    }
    dump_scope.Flush(committed_rows);
  }
  CommitBatch(rows,windows);
  scope.Publish();
}

inline void Network::DecodeBatchWide(std::span<const DecodeRow> rows, const AcceptWideRows& accept) {
  if (!dflash_gpu_) return Model::DecodeBatchWide(rows, accept);
  const int decode_tap_off = PassRows();

  // Single-stream DFlash2 (supports M = 1..16, both linear and --dflash-tree, exact and fast!).
  if (rows.size() == 1) {
    const auto& r = rows.front();
    Require(r.slot >= 0 && r.slot < kMaxSlots && slots_[r.slot] && r.pos > 0 && r.pos < cap_,
            "invalid DFlash2 slot");
    Select(r.slot);
    std::vector<int> input{r.token};
    DFlashTreeFork fork{};
    if (!r.lookup.empty()) {
      input.insert(input.end(), r.lookup.begin(), r.lookup.end());
    } else if (r.depth > 0 && r.pos <= cap_ - 2 && r.pos <= dflash_geom_.max_context - dflash_geom_.block_size) {
      const int max_d = std::min({r.depth, dflash_geom_.Proposals(), cap_ - r.pos - 1});
      if (max_d > 0) {
        DraftDFlash2One(r.slot, r.token, r.pos, max_d, r.route.top_k, /*allow_tree=*/true, input, fork);
      }
    }
    const int M = int(input.size());
    const bool use_wide = (M > kLookupRows) || (exact_ && fork.Branched());
    struct VerifyGuard {
      Network& net;
      ~VerifyGuard() {
        net.dflash_capture_taps_ = false;
        net.dflash_tap_row_offset_ = 0;
        net.dflash_wide_verify_ = false;
        net.dflash_wide_fork_ = {};
        net.fork_ = {};
        net.verifying_ = false;
        net.gdp_mapped_verify_ = false;
      }
    } vguard{*this};

    dflash_capture_taps_ = true;
    dflash_tap_row_offset_ = decode_tap_off;
    verifying_ = (M > 1);
    if (use_wide) {
      dflash_wide_verify_ = true;
      dflash_wide_fork_ = fork;
    } else if (fork.Branched()) {
      fork_ = NarrowDFlashFork(fork);
    }

    struct RestoreDump {
      Network& n;
      uint64_t mask;
      bool active;
      ~RestoreDump() {
        if (active) n.dump_thinking_mask_ = mask;
      }
    } dump_restore{*this, dump_thinking_mask_, route_dump_.Enabled()};
    if (route_dump_.Enabled()) dump_thinking_mask_ = r.thinking ? ~uint64_t(0) : 0ull;

    RouteDumpBufferScope dump_scope(*this, RouteDumpActive() && M > 1);
    auto run_target = [&] { Target(input, r.pos, M); };
    if (!r.route.NonNative()) run_target();
    else WithRoutes({&r.route, 1}, run_target);

    const int end = accept(0, 0, input, fork);
    Require(end >= 1 && end <= M, "invalid DFlash2 committed window");
    const int last = end - 1;
    int8_t path_buf[dflash::kBlockRows];
    const int depth = fork.Path(last, path_buf);
    const int kept = depth + 1;
    if (dump_scope.active) {
      std::array<int, dflash::kBlockRows> committed_rows{};
      for (int d = 0; d <= depth; ++d) committed_rows[size_t(d)] = int(path_buf[d]);
      dump_scope.Flush(std::span<const int>(committed_rows.data(), size_t(kept)));
    }
    // Compact lateral accepted path rows in topological order (src >= d always).
    float* logit_base = dflash_wide_logits_ ? Scores() : a_->logits;
    for (int d = 1; d <= depth; ++d) {
      const int src = int(path_buf[d]);
      if (src == d) continue;
      for (int j = 0; j < kDsa; ++j) slot_->kv[j].Promote(r.pos + d, r.pos + src);
      Buffer::Copy(a_->hidden + d * kWidth, a_->hidden + src * kWidth, kWidth * sizeof(float));
      if (screened_) Buffer::Copy(Screen()->hidden + d * kWidth, Screen()->hidden + src * kWidth, kWidth * sizeof(float));
      Buffer::Copy(logit_base + d * kVocab, logit_base + src * kVocab, kVocab * sizeof(float));
      if (slot_->race.temperature > 0) packets_[d] = packets_[src];
      else selected_[d] = selected_[src];
      host_.clear();
    }
    logit_rows_ = kept;
    if (M > 1) {
      if (use_wide) {
        dflash2_gpu::LaunchWideGdpAccept(reinterpret_cast<float*>(slot_->live.Data()), WideGdpSaved(),
                                         last, fork, nullptr);
      } else if (gdp_mapped_verify_) {
        slot_->gdp_map.Commit(kept, last, fork_);
      } else {
        gpu::Accept(slot_->live.Data(), slot_->saved.Data(), kept, last, fork_);
      }
    }
    if (!exact_ && slot_->prior.Data()) {
      Buffer::Copy(slot_->prior.Data(), logit_base + depth * kVocab, kVocab * sizeof(float));
      slot_->prior_valid = true;
    }
    Buffer::Copy(slot_->Anchor(), a_->hidden + depth * kWidth, kWidth * sizeof(float));
    dflash_gpu_->CommitCapturedPath(r.slot, decode_tap_off, path_buf, kept, r.pos);
    CheckLaunch();
    return;
  }

  // Multi-stream batched DFlash2 (C = 2..8): ONE batched draft pass amortizes drafter & head weights by C!
  Require(!rows.empty() && rows.size() <= kMaxSlots && metadata_.Data(), "invalid batched DFlash2 slots");
  gpu::Windows windows{};
  unsigned used = 0;
  std::vector<size_t> draft_row_indices;
  std::vector<dflash2_gpu::BatchSlotDesc> draft_descs;
  int max_route_k = kTop;
  draft_row_indices.reserve(rows.size());
  draft_descs.reserve(rows.size());

  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    Require(r.slot >= 0 && r.slot < kMaxSlots && slots_[r.slot] && !(used & (1u << r.slot)) &&
                r.pos > 0 && r.pos < cap_,
            "invalid batched DFlash2 slot window");
    used |= 1u << r.slot;
    max_route_k = std::max(max_route_k, r.route.top_k);
    auto& w = windows[i];
    w.input[0] = r.token;
    w.count = 1;
    if (!r.lookup.empty()) {
      const int n = std::min<int>(int(r.lookup.size()), std::min(kLookupRows - 1, cap_ - r.pos - 1));
      std::copy_n(r.lookup.begin(), n, w.input + 1);
      w.count += n;
    } else if (r.depth > 0 && r.pos <= cap_ - 2 && r.pos <= dflash_geom_.max_context - dflash_geom_.block_size) {
      const int max_d = std::min({r.depth, kLookupRows - 1, dflash_geom_.Proposals(), cap_ - r.pos - 1});
      if (max_d > 0) {
        draft_row_indices.push_back(i);
        draft_descs.push_back(dflash_gpu_->MakeSlotDesc(r.slot, r.token, r.pos, max_d, slots_[r.slot]->race.temperature,
                                                        slots_[r.slot]->race.seed, DFlashSlotPrior(r.slot)));
      }
    }
  }

  if (!draft_descs.empty()) {
    std::vector<dflash2_gpu::DraftLinearOut> batch_out;
    DraftDFlash2Batch(draft_descs, max_route_k, batch_out);
    for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
      auto& w = windows[draft_row_indices[bi]];
      const int max_d = draft_descs[bi].max_d;
      const int n = std::clamp(batch_out[bi].count, 0, std::min(max_d, kLookupRows - 1));
      for (int j = 0; j < n; ++j) w.input[1 + j] = batch_out[bi].tokens[j];
      w.count = 1 + n;
    }
  }

  gpu::Pass p{};
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    auto& w = windows[i];
    auto& s = *slots_[r.slot];
    w.first = p.count;
    p.verify |= w.count > 1;
    if (exact_) MaterializeLive(s);
    p.gdp[p.sequences++] = {reinterpret_cast<float*>(s.live.Data()), reinterpret_cast<float*>(s.saved.Data()),
                            w.first, w.count, s.gdp_map};
    for (int j = 0; j < w.count; ++j) {
      for (int l = 0; l < kDsa; ++l) p.attention[l].Add(s.kv[l], r.pos + j);
      p.Append(w.input[j], r.pos + j, s.race);
    }
  }

  PassScope scope(pass_, logit_rows_, p, &batch_ablate_active_, &batch_stock_mask_);
  if (ablation_active_) {
    if (!ablate_request_mode_) {
      batch_ablate_active_ = true;
      batch_stock_mask_ = 0;
    } else {
      std::vector<bool> row_ablate;
      row_ablate.reserve(size_t(p.count));
      for (size_t i = 0; i < rows.size(); ++i) {
        const bool on = slots_[rows[i].slot]->ablate;
        for (int j = 0; j < windows[i].count; ++j) row_ablate.push_back(on);
      }
      batch_stock_mask_ = BuildBatchStockMask(row_ablate, batch_ablate_active_);
    }
  }
  Buffer::Upload(DevicePass(), &p, sizeof(p));

  struct BatchTapGuard {
    Network& n;
    ~BatchTapGuard() {
      n.dflash_capture_taps_ = false;
      n.dflash_tap_row_offset_ = 0;
    }
  } btguard{*this};
  dflash_capture_taps_ = true;
  dflash_tap_row_offset_ = decode_tap_off;

  struct RestoreBatchDump {
    Network& n;
    uint64_t mask;
    bool active;
    ~RestoreBatchDump() {
      if (active) {
        n.dump_thinking_mask_ = mask;
        n.dump_batch_slots_.clear();
      }
    }
  } dump_guard{*this, dump_thinking_mask_, route_dump_.Enabled()};
  if (route_dump_.Enabled()) {
    uint64_t mask = 0;
    dump_batch_slots_.clear();
    dump_batch_slots_.reserve(size_t(p.count));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int j = 0; j < windows[i].count; ++j) {
        const int row_idx = windows[i].first + j;
        if (rows[i].thinking && row_idx < 64) mask |= uint64_t(1) << row_idx;
        dump_batch_slots_.push_back(uint16_t(rows[i].slot));
      }
    }
    dump_thinking_mask_ = mask;
  }

  RouteDumpBufferScope dump_scope(*this, RouteDumpActive() && p.verify);
  auto target = [&] { Target({p.tokens, size_t(p.count)}, 0, p.count); };
  if (std::any_of(rows.begin(), rows.end(), [](const auto& r) { return r.route.NonNative(); })) {
    std::array<MoeRoute, gpu::kBatchRows> routes;
    for (size_t i = 0; i < rows.size(); ++i)
      std::fill_n(routes.begin() + windows[i].first, windows[i].count, rows[i].route);
    WithRoutes(std::span(routes).first(p.count), target);
  } else {
    target();
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    auto& w = windows[i];
    w.kept = accept(int(i), w.first, {w.input, size_t(w.count)}, {});
    Require(w.kept > 0 && w.kept <= w.count, "invalid batched DFlash2 committed row count");
  }
  if (dump_scope.active) {
    std::vector<int> committed_rows;
    committed_rows.reserve(size_t(p.count));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int j = 0; j < windows[i].kept; ++j) committed_rows.push_back(windows[i].first + j);
    }
    dump_scope.Flush(committed_rows);
  }
  CommitBatch(rows, windows);
  for (size_t i = 0; i < rows.size(); ++i) {
    dflash_gpu_->CommitCapturedLinear(rows[i].slot, decode_tap_off + windows[i].first, windows[i].kept, rows[i].pos);
  }
  scope.Publish();
}
}  // namespace crucible::nemochonk
