// Included inside Engine. Packed verification (G6d): one pass over independent spans.
#ifndef BATCH_SPEC_CLEANUP_ONLY_TEST
 private:
  bool VerificationSpansActive() const { return !verify_spans_.empty(); }
  struct ActiveVerifySpan { int stream,row,pos,rows,replay,commit; };
  std::vector<ActiveVerifySpan> verify_spans_;
  ConstraintHeadGpu constraint_head_;
  int constraint_rows_ = 0;
  // A later request in the same pass may still hold a borrowed packet from the ordinary selector.
  std::unique_ptr<sampling::GpuShortlist> masked_selector_;

  std::vector<int> VerifyHead(const std::vector<VerifySpan>& spans, const Plans& plan, int rows,
                              const std::string& dump) {
    // Loop regrouping, diagnostics and confidence can read entire rows after the pass.
#if CRUCIBLE_DEBUG_NONFINITE
    return Head(m_.final_hc, plan, rows);
#endif
    if (confidence_ || interleave_check_ || loop_request_ || !dump.empty() || plan.head_wmma.fused ||
        m_.head.IsBf16() || HasPeftLmHeadLora() ||
        std::none_of(spans.begin(), spans.end(), [](const auto& span) { return !span.constraint.empty(); }))
      return Head(m_.final_hc, plan, rows);
    ConstraintRow plain;
    std::vector<ConstraintRow*> targets;
    targets.reserve(rows);
    for (const auto& span : spans) {
      if (span.constraint.empty()) targets.insert(targets.end(), span.tokens.size(), &plain);
      else if (span.constraint.size() != span.tokens.size()) return Head(m_.final_hc, plan, rows);
      else for (auto& mask : span.constraint) targets.push_back(&mask);
    }
    if (std::none_of(targets.begin(), targets.end(), [](const auto* row) { return !row->ids.empty(); }))
      return Head(m_.final_hc, plan, rows);
    overlap_logits_.Clear();
    head_screen_ws_.active = false;
    head_screen_plan_ = nullptr;
    HcRead(m_.final_hc, rows, false);
    Mark("hc_mix");
    // A descriptor upload may synchronize the device. Stop the persistent prefetch first.
    lookahead_.Stop();
    auto ids = constraint_head_.Project(plan.head, targets, [&](const Group& group) { RunGroup(group, false, true); },
        [&](int count) {
          LaunchHeadArgmax(logits_, count, ids_, partial_, nullptr);
          HIP_OK(hipMemcpy(host_ids_.data(), ids_, sizeof(int) * count, hipMemcpyDeviceToHost));
          return std::vector<int>(host_ids_.data(), host_ids_.data() + count);
        });
    if (ids.empty()) return Head(m_.final_hc, plan, rows);
    constraint_rows_ = rows;
    Mark("head");
    Collect();
    HIP_OK(hipStreamSynchronize(0));
    FinishPleGather();
    CheckLogitRead();
    sampling::RequireFiniteHeadIds(ids);
    return ids;
  }
 public:
  sampling::GpuShortlist& MaskedSelector() {
    if (!masked_selector_) masked_selector_ = std::make_unique<sampling::GpuShortlist>();
    return *masked_selector_;
  }
  // The final HC input is still live throughout acceptance. Rebuild only on a failed compact draw.
  void RestoreConstraintLogits() {
    if (constraint_rows_) RunGroup(PlansFor(std::exchange(constraint_rows_, 0)).head, true, true);
  }
  std::vector<int> ForwardConstraintSpan(const VerifySpan& span) {
    auto ids = ForwardVerifySpans({span});
#ifdef QWEN4_MODEL_TARGET
    // Forward normally commits a one-row DFlash step. Multi-row steps wait for acceptance.
    if (dflash2_ && span.tokens.size() == 1) DFlashCommit(int(Length()) - 1, 1);
#endif
    return ids;
  }
  std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans,const std::string& dump="") {
    InPrefillScope decode_scope(in_prefill_, false);
    pass_wait_.Begin(false);
    if (!batch_streams_.empty() || VerificationSpansActive()) throw std::invalid_argument("nested verification pass");
    constraint_rows_ = 0;
    if (loop_request_ && spans.size() > 1) {
      bool valid_streams = true;
      for (const auto& sp : spans)
        if (sp.stream < 0 || size_t(sp.stream) >= sequences_.size()) { valid_streams = false; break; }
      if (valid_streams) {
        const int mode0 = StreamLoop(spans[0].stream);
        bool mixed = false;
        for (size_t i = 1; i < spans.size(); ++i)
          if (StreamLoop(spans[i].stream) != mode0) { mixed = true; break; }
        if (mixed) {
          std::vector<SpecPrefix> prefixes;
          for (size_t s = 0; s < sequences_.size(); ++s)
            prefixes.push_back({sequences_[s]->hist.size(), sequences_[s]->EffectiveCapacity(StreamLoop(int(s))), sequences_[s]->retained});
          size_t total_rows = 0;
          std::vector<size_t> span_off(spans.size(), 0);
          for (size_t i = 0; i < spans.size(); ++i) { span_off[i] = total_rows; total_rows += spans[i].tokens.size(); }
          const int cap = total_rows > size_t(kMaxRows) ? MaxPassRows() : kMaxRows;
          if (const auto error = SpecSpansError(spans, prefixes, cap, kMaxRows, kVocab); !error.empty())
            throw std::invalid_argument(error);
          EnsureLoopMixStaging();
          std::vector<int> out(total_rows, -1);
          std::vector<DeepConfReadout::SavedRow> scores(confidence_ ? total_rows : 0);
          std::map<int, std::vector<size_t>> groups;
          for (size_t i = 0; i < spans.size(); ++i) groups[StreamLoop(spans[i].stream)].push_back(i);
          for (const auto& [mode, idxs] : groups) {
            std::vector<VerifySpan> sub;
            sub.reserve(idxs.size());
            for (size_t idx : idxs) sub.push_back(spans[idx]);
            const auto sub_out = ForwardVerifySpans(sub, dump);
            EnsureFullTargetLogits();
            size_t pos = 0;
            for (size_t idx : idxs) {
              const size_t n = spans[idx].tokens.size();
              const size_t dst = span_off[idx];
              if (confidence_) confidence_->Save(scores, pos, dst, n);
              std::copy(sub_out.begin() + pos, sub_out.begin() + pos + n, out.begin() + dst);
              HIP_OK(hipMemcpyAsync(loop_mix_h_ + dst * kWide, H_ + pos * kWide,
                                    sizeof(float) * n * kWide, hipMemcpyDeviceToDevice, 0));
              HIP_OK(hipMemcpyAsync(loop_mix_logits_ + dst * kVocab, logits_ + pos * kVocab,
                                    sizeof(float) * n * kVocab, hipMemcpyDeviceToDevice, 0));
              pos += n;
            }
          }
          HIP_OK(hipMemcpyAsync(H_, loop_mix_h_, sizeof(float) * total_rows * kWide, hipMemcpyDeviceToDevice, 0));
          HIP_OK(hipMemcpyAsync(logits_, loop_mix_logits_, sizeof(float) * total_rows * kVocab, hipMemcpyDeviceToDevice, 0));
          HIP_OK(hipStreamSynchronize(0));
          if (confidence_) confidence_->Restore(scores);
          return out;
        }
      }
    }
    std::vector<SpecPrefix> prefixes;
    for (size_t s=0;s<sequences_.size();++s)
      prefixes.push_back({sequences_[s]->hist.size(),sequences_[s]->EffectiveCapacity(StreamLoop(int(s))),sequences_[s]->retained});
    // Only a pass above kMaxRows rows asks MaxPassRows (it may build the 16-row plans).
    size_t total=0;
    for (const auto& span:spans) total+=span.tokens.size();
    const int cap=total>size_t(kMaxRows)?MaxPassRows():kMaxRows;
    // CRUCIBLE_SPEC_SPAN: a lone span may hold span_rows_ rows; spans of a packed pass keep kMaxRows each.
    const int span_limit=spans.size()==1?std::min(span_rows_,cap):kMaxRows;
    if (const auto error=SpecSpansError(spans,prefixes,cap,span_limit,kVocab); !error.empty())
      throw std::invalid_argument(error);
    for (const auto& span:spans)
      CheckRopeRows(prefixes[span.stream].length,(int)span.tokens.size(),sequences_[span.stream]->rope_mode);
    SettlePleSide();
    ClearPendingSideLists();
    SideListGuard side_guard{side_gdn_sli_, side_qsa_sli_};
    std::vector<int> tokens;
    for (const auto& span:spans) tokens.insert(tokens.end(),span.tokens.begin(),span.tokens.end());
    const int rows=tokens.size();
    const Plans& P=PlansFor(rows);
    std::vector<int64_t> ple_rows(size_t(rows)*16);
    verify_spans_.reserve(spans.size());
    for (const auto& span:spans) sequences_[span.stream]->hist.reserve(prefixes[span.stream].length+span.tokens.size());
    struct Clear { std::vector<ActiveVerifySpan>& spans; ~Clear() { spans.clear(); } } clear{verify_spans_};
    for (const auto& span:spans) MaterializeGdn(*sequences_[span.stream]);
    PrepareVerifySpans(spans,ple_rows);
    const BatchHostInputs input(tokens,std::move(ple_rows));
    lookahead_.Start(P.policy);
    host_tokens_.CopyTo(tok_,input.tokens().data(),input.tokens().size());
    host_rows_.CopyTo(rows_,input.rows().data(),input.rows().size());
    PleRowsUploaded(host_rows_.data(),(int)input.rows().size());
    profile_scope_="batch_verify:";
    Mark("start");
    EmbedKernel<<<dim3(kHidden/256,rows),256>>>(m_.embed,tok_,H_);
    Mark("embed"); Dump(dump,0,rows);
    LoopPassScope loop_scope(loop_active_passes_, loop_pass_, spans.empty() ? 0 : StreamLoop(spans[0].stream));
    RunActiveTrunk(rows, H_, kWide,
                   [&](int) { Ple(rows,0); Mark("ple"); },
                   [&](int layer) { Block(layer,m_.L[layer],P.L[layer],rows,0,0,1); },
                   [&](int layer) {
                     Dump(dump,layer+1,rows);
                   });
    auto out=VerifyHead(spans,P,rows,dump);
    side_guard.armed=false;
    return out;
  }
  // One MTP pass over several requests' rows (grouped drafting). Each span is Mtp(stacks, tokens, R, mpos, score)
  // on its own stream: the shared projections run over all rows, attention per span on its stream's MTP cache.
  // Each scored span's last row gets its own HC read (as Mtp) and one draft-head pass scores all of them.
  // When all spans score, H()[i] holds span i's final stack. Otherwise H() retains the original rows.
  // Returns one choice per span ({-1, 0} when not scored).
  struct MtpSpan { int stream; const float* stacks; std::vector<int> tokens; int mpos; bool score; };
  // The greedy chain's prior for a draft not yet computed (CRUCIBLE_DRAFT_CHAIN stop=NN; default kDraftNextPrior).
  float DraftPrior() const { return draft_chain_.Prior(kDraftNextPrior); }
  std::vector<DraftChoice> MtpSpans(const std::vector<MtpSpan>& spans) {
    InPrefillScope decode_scope(in_prefill_, false);
    pass_wait_.Begin(false);
    if (!batch_streams_.empty() || VerificationSpansActive()) throw std::invalid_argument("nested MTP pass");
    if (spans.empty() || spans.size() > size_t(kMaxStreams))
      throw std::invalid_argument("an MTP pass holds one to sixteen spans");
    int rows=0;
    for (const auto& span:spans) {
      if (span.stream<0 || size_t(span.stream)>=sequences_.size() || span.tokens.empty() || !span.stacks)
        throw std::invalid_argument("invalid MTP span");
      if (!ContextRowsFit(span.mpos,int(span.tokens.size()),sequences_[span.stream]->mtp_capacity,kMaxRows) ||
          !ValidTokenIds(std::span(span.tokens),kVocab)) throw std::invalid_argument("MTP span outside its context");
      rows+=int(span.tokens.size());
    }
    const int mtp_cap = rows > kMaxRows ? MtpMaxRows() : kMaxRows;
    if (rows<1 || rows>mtp_cap) throw std::invalid_argument("MTP pass row count exceeds MtpMaxRows");
    const bool scoring=std::any_of(spans.begin(),spans.end(),[](const MtpSpan& span) { return span.score; });
    const bool block_head=draft_last_only_ && draft_blocks_ && !draft_dense_;
    // Checked before any device work, so a refused call leaves no pass behind and no lookahead running.
    if (scoring && !block_head) throw std::logic_error("grouped MTP scoring needs the block draft head in last-row mode");
    struct Restore { SequenceState*& current; SequenceState* saved; ~Restore() { current=saved; } } restore{sequence_,sequence_};
    struct Clear { std::vector<ActiveVerifySpan>& spans; ~Clear() { spans.clear(); } } clear{verify_spans_};
    std::vector<int> tokens;
    MtpStackRows stacks{};
    int offset=0;
    for (const auto& span:spans) {
      EnsureMtpCache(*sequences_[span.stream],span.mpos);
      const int count=int(span.tokens.size());
      stacks.Bind(offset, span.stacks, count);
      tokens.insert(tokens.end(),span.tokens.begin(),span.tokens.end());
      verify_spans_.push_back({span.stream,offset,span.mpos,count,0,count});
      offset+=count;
    }
    std::vector<int> scored;
    for (size_t i=0;i<spans.size();++i) if (spans[i].score) scored.push_back(int(i));
    std::vector<DraftChoice> out(spans.size(),DraftChoice{-1,0.f});
    const int n=int(scored.size());
    // When catching up multi-row spans where every span is scored, only each span's last row is consumed after QSA
    // attention. Packing those n rows before BlockMoe skips dead catch-up MoE work while preserving each scored last
    // row in H(). Resolve both MtpPlansFor(rows) and MtpPlansFor(n) before lookahead_.Start so lazy plan builds
    // never run hipMalloc/hipMemcpy while LookaheadHoldKernel is active.
    const bool compact_last_moe = scored.size() == spans.size() && n < rows;
    const Plans& P=MtpPlansFor(rows);
    const Plans& P_moe=compact_last_moe ? MtpPlansFor(n) : P;
    lookahead_.Start(P.policy);
    host_tokens_.CopyTo(tok_,tokens.data(),rows);
    profile_scope_="mtp_spans:";
    Mark("start");
    MtpPrepKernel<<<rows,1024>>>(m_.embed,tok_,stacks,m_.mtp.ne1,m_.mtp.nh1,mE_,mN_);
#ifdef QWEN4_MODEL_TARGET
    if (m_.mtp.fe.IsBf16())
      qwen4::LaunchBf16LinearView(m_.mtp.fe.bf16,m_.mtp.fe.huff,kHidden,kHidden,mE_,kHidden,mep_,kHidden,nullptr,rows,false,false);
    if (m_.mtp.fh.IsBf16())
      // mN_ and mhp_ store [rows][kStreams][kHidden] contiguously -> read m_.mtp.fh once for all streams.
      qwen4::LaunchBf16LinearView(m_.mtp.fh.bf16,m_.mtp.fh.huff,kHidden,kHidden,mN_,kHidden,mhp_,kHidden,nullptr,kStreams*rows,false,false);
    if (!m_.mtp.fe.IsBf16() || !m_.mtp.fh.IsBf16())
      RunGroup(P.mtp_in,true,true);
#else
    RunGroup(P.mtp_in,true,true);
#endif
    MtpFuseKernel<<<dim3(kWide/256,rows),256>>>(mhp_,mep_,H_);
    Mark("mtp_in");
    if (compact_last_moe) {
      BlockAttention(kLayers,m_.mtp.L,P.L[kLayers],rows,0,0,rows);
      CompactMtpLastRows(verify_spans_, [&](int dst, int src) {
        HIP_OK(hipMemcpyAsync(H_ + size_t(dst) * kWide, H_ + size_t(src) * kWide,
                              sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
      });
      BlockMoe(kLayers,m_.mtp.L,P_moe.L[kLayers],n);
    } else {
      Block(kLayers,m_.mtp.L,P.L[kLayers],rows,0,0,rows);
    }
    if (scored.empty()) {
      lookahead_.Stop();
      Collect();
      return out;
    }
    const Hc& hc=m_.mtp.mixer;
    const bool contiguous_scored = compact_last_moe || (scored.size() == spans.size() && rows == n);
    const float* hc_src = H_;
    if (!contiguous_scored) {
      for (int k=0;k<n;++k) {
        const auto& span=verify_spans_[size_t(scored[k])];
        HIP_OK(hipMemcpyAsync(mtp_stacks_+size_t(k)*kWide,H_+size_t(span.row+span.rows-1)*kWide,
                              sizeof(float)*kWide,hipMemcpyDeviceToDevice,0));
      }
      hc_src = mtp_stacks_;
    }
    if (hc_wmma_) {
#ifdef QWEN4_MODEL_TARGET
      if (UseHcQ8WmmaHiLo(hc.q8.fn != nullptr, NumericsExact(), n))
        HcQ8WmmaHiLoLaunch(hc.M, hc.w1, hc_src, n, x_, nullptr, hcw_, hc.q8, true, false);
      else if (hc.q8.fn)
        qwen4::LaunchHcQ8Rows(hc.q8,hc.M,hc.w1,hc_src,n,x_,nullptr,hcw_);
      else
#else
      if (hc.q8.fn && !NumericsExact() && hcw_.hi_only && n <= kPackedRows)
        HcQ8Launch(hc.M,hc.w1,hc_src,n,x_,nullptr,hcw_,hc.q8);
      else
#endif
      for (int o=0;o<n;o+=kHcWRows)
        HcW2Launch(hc.fn,hc.fnf,hc.M,hc.up,hc.upf,hc.w1,hc_src+size_t(o)*kWide,std::min(kHcWRows,n-o),
                   x_+size_t(o)*kHidden,nullptr,hcw_,++hcw_epoch_,hc.q8);
    } else {
      for (int k=0;k<n;++k) {
        const float* last=hc_src+size_t(k)*kWide;
        HcDotsKernel<1><<<((hc.M+1)*kStreams+7)/8,256>>>(hc.fn,hc.M,last,dots_,ss_);
        HcMixKernel<1><<<kHidden/16,256>>>(hc.up,hc.w1,dots_,hc.M,ss_,last,x_+size_t(k)*kHidden,nullptr);
      }
    }
    Mark("hc_mix");
    head_screen_ws_.active = false;
    head_screen_plan_ = nullptr;
    // DraftQGemvKernel<2|4, 1|2|4|8> has 0 spills under ROCm 10.2 on both Qwen4 and Flash-Next.
    if (draft_q_ && n <= kMaxStreams) {
      const Group& head=DraftGroup(n);
      LinInKernel<<<(head.nin+7)/8,256>>>(head.d_jobs,head.d_in,head.nin);
      draft_q_->Score(head.jobs[0].xh,n,logits_,draft_blocks_,choice_);
#ifdef QWEN4_MODEL_TARGET
    } else if (m_.head.IsBf16() && bf16_draft_q_ && n <= kMaxStreams) {
      bf16_draft_q_->Score(x_,xh_,n,logits_,draft_blocks_,choice_);
#endif
    } else {
#ifdef QWEN4_MODEL_TARGET
      if (m_.head.IsBf16())
        qwen4::LaunchBf16DraftLinearView(m_.head.bf16,m_.head.huff,draft_blocks_,draft_head_.O,x_,kHidden,logits_,
                                         draft_head_.O,n,false);
      else
#endif
      RunGroup(DraftGroup(n),true,true);
      for (int k=0;k<n;++k)
        DraftChoiceKernel<<<1,1024>>>(logits_+size_t(k)*draft_head_.O,draft_head_.O,draft_blocks_,choice_+k,false);
    }
    Mark("draft_head");
    lookahead_.Stop();
    Collect();
    std::vector<DraftChoice> choices(n);
    HIP_OK(hipMemcpy(choices.data(),choice_,sizeof(DraftChoice)*n,hipMemcpyDeviceToHost));
    for (int k=0;k<n;++k) out[size_t(scored[k])]=choices[size_t(k)];
    return out;
  }
 private:
  // The block draft head for n rows (n = 1 is draft_group_). Rebuilt with the head (RebuildDraftHead clears them).
  const Group& DraftGroup(int n) {
    if (n==1) return draft_group_;
    auto& group=draft_groups_[size_t(n)];
    if (!group) {
      auto built=std::make_unique<Group>();
      Build(*built,{Job(draft_head_,x_,kHidden,logits_,draft_head_.O,kEpiStore,nullptr,n)},n,true,0,
            {draft_head_.front_s},8,-1,0,false,nullptr,0,0,/*tracked=*/false);
      group=std::move(built);
    }
    return *group;
  }
  std::array<std::unique_ptr<Group>,kMaxStreams+1> draft_groups_;
  float* mtp_stacks_=nullptr;
  void PrepareVerifySpans(const std::vector<VerifySpan>& spans,std::vector<int64_t>& rows) {
    struct Restore { SequenceState*& current; SequenceState* saved; ~Restore() { current=saved; } } restore{sequence_,sequence_};
    int offset=0;
    for (const auto& span:spans) {
      sequence_=sequences_[span.stream].get();
      const int pos=sequence_->hist.size(),count=span.tokens.size();
      const auto error=sequence_->retained.Forward(count,span.replay,span.commit);
      if (!error.empty()) throw std::logic_error("verification prefix changed after validation");
      sequence_->hist.insert(sequence_->hist.end(),span.tokens.begin(),span.tokens.end());
      PleRows(pos,count,rows.data()+size_t(offset)*16);
      verify_spans_.push_back({span.stream,offset,pos,count,span.replay,span.commit});
      offset+=count;
    }
  }
  void VerificationAttentionCore(int li,const Layer& L,const LayerGroups& G) {
    // GDN spans share one launch, one grid row per span. Each block reads
    // only its span's arguments, so the arithmetic equals the per-span launches.
    if (!L.attn && verify_spans_.size()>1) {
      PackedStateArgs<GdnArgs,kMaxStreams> args{};
      for (size_t i=0;i<verify_spans_.size();++i) {
        const auto& span=verify_spans_[i];
        args.rows[i]=GdnRow(li,L,G,span.rows,span.pos,span.replay,span.commit,*sequences_[span.stream],span.row);
      }
      // A span whose last solo pass kept more than kMaxRows rows replays them here (gdn_pend.h).
      const bool wide_pend=std::any_of(verify_spans_.begin(),verify_spans_.end(),
                                       [](const auto& span) { return WidePend(span.rows,span.replay); });
      const dim3 grid(kGdnHeads,unsigned(verify_spans_.size()));
      const auto& last=verify_spans_.back();
      int gdn_sc = G.state_cache;
      // Streaming loads and stores (state_cache=6, bitwise equal) keep EXL3 weights and HC tables hot in MALL.
      // Qwen4: at >=8 packed spans, one GDN layer's state R+W exceeds or approaches the 32 MiB Strix Halo MALL
      // (FP32 >=32 MiB, BF16 >=16..33.5 MiB). Flash-Next: 48 V heads (3 MiB FP32 / 1.5 MiB BF16 per stream); >=4 spans.
      static const bool gdn_sc_override = crucible::SwitchText("CRUCIBLE_STATE_CACHE") != nullptr;
#ifdef QWEN4_MODEL_TARGET
      if (!gdn_sc_override && grid.y >= 8u) gdn_sc = 6;
#else
      if (!gdn_sc_override && grid.y >= 4u) gdn_sc = 6;
#endif
      if (!NumericsExact() && !gdn_ab_delta_) {
        int max_r = 0, max_kr = 0;
        for (const auto& span : verify_spans_) {
          max_r = std::max(max_r, span.rows);
          max_kr = std::max(max_kr, span.replay + span.rows);
        }
        if (PreferSplitGdnVerify(grid.y, max_r, max_kr)) {
          GdnSplitScratch sc = gdn_split_;
          sc.xh_base = G.a_out.jobs[0].xh;
          if (wide_pend)
            LaunchGdnVerifySplit(GdnSpanPackedArgs{args}, grid.y, max_r, max_kr, gdn_sc, sc, 0, gdn_state_bf16_);
          else
            LaunchGdnVerifySplit(args, grid.y, max_r, max_kr, gdn_sc, sc, 0, gdn_state_bf16_);
          return;
        }
      }
      if (wide_pend) LaunchGdnSpan(GdnSpanPackedArgs{args},grid,gdn_sc,0,gdn_state_bf16_);
      else if (!gdn_ab_delta_ && GdnVerifyOn(last.row+last.rows)) LaunchGdnVerify(args,grid.y,gdn_sc,0,gdn_state_bf16_);
      else if (gdn_state_bf16_) {
        if (G.state_cache==6) GdnKernel<4,true,PackedStateArgs<GdnArgs,kMaxStreams>,uint16_t><<<grid,256>>>(args);
        else if (G.state_cache==4) GdnKernel<4,false,PackedStateArgs<GdnArgs,kMaxStreams>,uint16_t><<<grid,256>>>(args);
        else GdnKernel<0,false,PackedStateArgs<GdnArgs,kMaxStreams>,uint16_t><<<grid,256>>>(args);
      } else if (G.state_cache==6) GdnKernel<4,true><<<grid,256>>>(args);
      else if (G.state_cache==4) GdnKernel<4><<<grid,256>>>(args);
      else GdnKernel<0><<<grid,256>>>(args);
      return;
    }
#ifndef CRUCIBLE_QSA_TRACE
    if (L.attn && verify_spans_.size()>1) {
      if (check_packed_qsa_) return CheckPackedQsa(li,L,G);
      return PackedQsaCore(li,L,G);
    }
#endif
    for (const auto& span:verify_spans_)
      AttentionCore(li,L,G,span.rows,span.pos,span.replay,span.commit,*sequences_[span.stream],span.row);
  }
  // QSA spans share each launch of AttentionCore's chain (prep, pool, score, top, split, merge); the span is the
  // grid's z index. Spans keep their own selection path (LaunchQsaTop); the scratch passes stay one per span.
  // Kill test (CRUCIBLE_VERIFY_QSA_CHECK=1; it synchronizes): the packed chain, then the per-span chains from the
  // same inputs, must give the same output rows and selections bit for bit. Prep normalizes q and the indexer
  // query in place, so both are restored; its cache writes depend only on restored or constant inputs.
  // The lookahead kernel runs on its own stream until the pass ends, so the check waits on stream 0 only:
  // a device-wide wait would deadlock.
  const bool check_packed_qsa_=crucible::SwitchText("CRUCIBLE_VERIFY_QSA_CHECK")!=nullptr;
  long qsa_checks_=0,qsa_mismatches_=0;
  void CheckPackedQsa(int li,const Layer& L,const LayerGroups& G) {
    const auto& last=verify_spans_.back();
    const size_t rows=last.row+last.rows;
    __half* xh=G.a_out.jobs[0].xh;
    auto get=[](const auto* src,size_t n) {
      std::vector<std::remove_cv_t<std::remove_pointer_t<decltype(src)>>> v(n);
      HIP_OK(hipMemcpyAsync(v.data(),src,n*sizeof(v[0]),hipMemcpyDeviceToHost,0));
      HIP_OK(hipStreamSynchronize(0));
      return v;
    };
    const auto q=get(q_,rows*kQsaQWidth),idx=get(idx_,rows*kQsaIdxWidth);
    PackedQsaCore(li,L,G);
    const auto out=get(xh,rows*kQsaOutWidth);
    const auto nsel=get(nsel_,rows);
    const auto sel=get(sel_,rows*kSelBlocks);
    HIP_OK(hipMemcpyAsync(q_,q.data(),q.size()*sizeof(float),hipMemcpyHostToDevice,0));
    HIP_OK(hipMemcpyAsync(idx_,idx.data(),idx.size()*sizeof(float),hipMemcpyHostToDevice,0));
    for (const auto& span:verify_spans_)
      AttentionCore(li,L,G,span.rows,span.pos,span.replay,span.commit,*sequences_[span.stream],span.row);
    const auto out1=get(xh,rows*kQsaOutWidth);
    const auto nsel1=get(nsel_,rows);
    const auto sel1=get(sel_,rows*kSelBlocks);
    bool same=std::memcmp(out.data(),out1.data(),out.size()*sizeof(out[0]))==0 && nsel==nsel1;
    for (size_t r=0;same && r<rows;++r)
      if (nsel[r]>0) same=std::equal(sel.begin()+r*kSelBlocks,sel.begin()+r*kSelBlocks+nsel[r],sel1.begin()+r*kSelBlocks);
    ++qsa_checks_;
    if (!same) ++qsa_mismatches_;
    if (!same || qsa_checks_%100==0)
      std::fprintf(stderr,"verify_qsa_check layer=%d spans=%zu rows=%zu checks=%ld mismatches=%ld\n",li,
                   verify_spans_.size(),rows,qsa_checks_,qsa_mismatches_);
  }
  void PackedQsaCore(int li,const Layer& L,const LayerGroups& G) {
    PackedQsaArgs p{},top{},pass{};
    std::vector<QsaArgs> scratch_top;
    const unsigned spans=verify_spans_.size();
    if (spans>unsigned(kMaxStreams)) throw std::logic_error("packed QSA exceeds kMaxStreams spans");
    int rows=0,blocks=0,ntop=0,npass=0;
    for (unsigned i=0;i<spans;++i) {
      const auto& span=verify_spans_[i];
      if (span.row+span.rows>kPackedRows) throw std::logic_error("packed QSA scratch holds kPackedRows rows");
      const QsaArgs a=QsaRow(li,L,G,span.rows,span.pos,*sequences_[span.stream],span.row);
      if (QsaRawUsesChunk(a.c.raw_slots,a.R)) throw std::logic_error("packed QSA expects decode raw rows");
      p.rows[i]=a; p.base[i]=span.row;
      rows=std::max(rows,a.R);
      const int nb=(a.pos0+a.R)/4;
      if (nb>kSelBlocks) blocks=std::max(blocks,nb);
      // The same path as LaunchQsaTop for this span alone.
      if (nb>kSelBlocks && nb<=kQsaCandidates) pass.rows[npass++]=a;
      else if (nb>kQsaCandidates) scratch_top.push_back(a);
      else top.rows[ntop++]=a;
    }
    if (qsa_kv_layout_ == kQsaKvLayoutQ8Q4_1)
      QsaPrepKernel<PackedQsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutQ8Q4_1><<<dim3(kQsaPrepUnits,rows,spans),256>>>(p);
    else if (qsa_kv_layout_ == kQsaKvLayoutQ8)
      QsaPrepKernel<PackedQsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutQ8><<<dim3(kQsaPrepUnits,rows,spans),256>>>(p);
    else
      QsaPrepKernel<PackedQsaArgs, 0, false, true, kQsaPoolBf16, false, kQsaKvLayoutFp16><<<dim3(kQsaPrepUnits,rows,spans),256>>>(p);
    if (qsa_pool_bf16_) {
      QsaPoolKernel<PackedQsaArgs, true><<<dim3(1,1,spans),256>>>(p);
      if (blocks) QsaScoreKernel<PackedQsaArgs, true><<<dim3((blocks+255)/256,rows,spans),256>>>(p);
    } else {
      QsaPoolKernel<PackedQsaArgs, false><<<dim3(1,1,spans),256>>>(p);
      if (blocks) QsaScoreKernel<PackedQsaArgs, false><<<dim3((blocks+255)/256,rows,spans),256>>>(p);
    }
    if (ntop) QsaTopKernel<<<dim3(rows,1,ntop),1024>>>(top);
    if (npass) QsaTopPassKernel<0><<<dim3(rows,1,npass),1024>>>(pass,nullptr,nullptr);
    for (const auto& a:scratch_top) LaunchQsaTop(a,qsa_scratch_);
    if (qsa_kv_layout_ == kQsaKvLayoutQ8Q4_1)
      QsaGqaSplitKernel<PackedQsaArgs, kQsaKvLayoutQ8Q4_1><<<dim3(kKvHeads,rows,kQsaSplits*spans),kQsaGqa*32>>>(p,qsa_scratch_);
    else if (qsa_kv_layout_ == kQsaKvLayoutQ8)
      QsaGqaSplitKernel<PackedQsaArgs, kQsaKvLayoutQ8><<<dim3(kKvHeads,rows,kQsaSplits*spans),kQsaGqa*32>>>(p,qsa_scratch_);
    else
      QsaGqaSplitKernel<PackedQsaArgs, kQsaKvLayoutFp16><<<dim3(kKvHeads,rows,kQsaSplits*spans),kQsaGqa*32>>>(p,qsa_scratch_);
    QsaMergeKernel<<<dim3(kQHeads,rows,spans),256>>>(p,qsa_scratch_);
    if (!warming_) for (unsigned i=0;i<spans;++i) CaptureQsa(p.rows[i],li);
  }
  void VerificationPle(float* H,int ldh) {
    if (H!=H_ || ldh!=kWide) throw std::logic_error("verification requires native stack layout");
    for (const auto& span:verify_spans_) {
      PleArgs args{kv_+size_t(span.row)*kPleKvWidth,m_.ple.nk1,m_.ple.nq1,m_.ple.nc1,m_.ple.conv,
        sequences_[span.stream]->ple_ring,H_+size_t(span.row)*kWide,span.pos,span.rows};
      if (span.rows>kMaxRows) {
        // A lone span past kMaxRows rows (CRUCIBLE_SPEC_SPAN): rows 8.. wait in the side buffer until Truncate.
        if (!ple_side_) ple_side_=Zeros<float>(size_t(kPleSideRows)*kWide);
        PleMixSpanKernel<<<kStreams,512>>>(args,ple_side_);
        side_={span.stream,span.pos,span.rows};
      } else PleMixKernel<<<kStreams,512>>>(args);
    }
  }
  // The PLE/GDN/QSA side rows of the last lone span past kMaxRows rows: stream, first position, rows.
  struct PleSide { int stream=-1,pos0=0,rows=0; };
  PleSide side_;
  float* ple_side_=nullptr;
  float* gdn_side_=nullptr;
  size_t gdn_side_slots_=0;
  std::vector<int> side_gdn_sli_;
  float* qsa_raw_side_=nullptr;
  size_t qsa_raw_side_slots_=0;
  std::vector<int> side_qsa_sli_;
  struct SideListGuard {
    std::vector<int>& gdn;
    std::vector<int>& qsa;
    bool armed = true;
    ~SideListGuard() {
      if (armed) {
        gdn.clear();
        qsa.clear();
      }
    }
  };
  void ClearPendingSideLists() {
    side_gdn_sli_.clear();
    side_qsa_sli_.clear();
  }
  void EnsureGdnSide(size_t slots) {
    if (slots <= gdn_side_slots_) return;
    const size_t base = size_t(kLayers - kLayers / kQsaPeriod);
    const size_t cap = std::max(slots, gdn_side_slots_ ? gdn_side_slots_ * 2 : base);
    const size_t layer_elems = size_t(kGdnSideRows) * kGdnQkvWidth;
    float* next = crucible::Zeros<float>(cap * layer_elems);
    try {
      if (gdn_side_ && gdn_side_slots_ > 0) {
        HIP_OK(hipMemcpyAsync(next, gdn_side_, gdn_side_slots_ * layer_elems * sizeof(float), hipMemcpyDeviceToDevice, 0));
      }
    } catch (...) {
      HIP_OK_CLEANUP(hipFree(next));
      throw;
    }
    float* old = std::exchange(gdn_side_, next);
    gdn_side_slots_ = cap;
    if (old) HIP_OK_CLEANUP(hipFree(old));
  }
  void EnsureQsaRawSide(size_t slots) {
    if (slots <= qsa_raw_side_slots_) return;
    const size_t base = size_t(kLayers / kQsaPeriod);
    const size_t cap = std::max(slots, qsa_raw_side_slots_ ? qsa_raw_side_slots_ * 2 : base);
    const size_t layer_elems = size_t(kQsaRawSideRows) * kIdxDim;
    float* next = crucible::Zeros<float>(cap * layer_elems);
    try {
      if (qsa_raw_side_ && qsa_raw_side_slots_ > 0) {
        HIP_OK(hipMemcpyAsync(next, qsa_raw_side_, qsa_raw_side_slots_ * layer_elems * sizeof(float), hipMemcpyDeviceToDevice, 0));
      }
    } catch (...) {
      HIP_OK_CLEANUP(hipFree(next));
      throw;
    }
    float* old = std::exchange(qsa_raw_side_, next);
    qsa_raw_side_slots_ = cap;
    if (old) HIP_OK_CLEANUP(hipFree(old));
  }
 public:
  // Copies the side rows that the span's stream keeps (its history length now) into its PLE, GDN, and QSA rings.
  // Truncate calls it after acceptance; each forward calls it first, so a span whose rows were all kept settles there.
  void SettlePleSide() {
    if (side_.stream<0) {
      side_gdn_sli_.clear();
      side_qsa_sli_.clear();
      return;
    }
    const PleSide side=std::exchange(side_,PleSide{});
    const auto gdn_sli=std::exchange(side_gdn_sli_,{});
    const auto qsa_sli=std::exchange(side_qsa_sli_,{});
    const SequenceState& s=*sequences_[side.stream];
    const long kept=long(s.hist.size())-side.pos0;
    const int clamped_kept=int(std::clamp<long>(kept,0,side.rows));
    const int count=PleSideKeep(side.rows,clamped_kept);
    if (count>0) PleSideCommitKernel<<<dim3((kWide+255)/256,count),256>>>(s.ple_ring,ple_side_,side.pos0);
    const int gdn_count=GdnSideKeep(side.rows,clamped_kept);
    if (gdn_count>0 && gdn_side_) {
      const size_t layer_stride=size_t(kGdnSideRows)*kGdnQkvWidth;
      for (size_t i=0; i<gdn_sli.size(); ++i) {
        const auto it=s.ghist.find(gdn_sli[i]);
        if (it!=s.ghist.end())
          GdnHistSideCommitKernel<<<dim3((kGdnQkvWidth+255)/256,gdn_count),256>>>(
              it->second, gdn_side_+i*layer_stride, side.pos0);
      }
    }
    const int qsa_count=QsaRawSideKeep(side.rows,clamped_kept);
    if (qsa_count>0 && qsa_raw_side_) {
      const size_t layer_stride=size_t(kQsaRawSideRows)*kIdxDim;
      for (size_t i=0; i<qsa_sli.size(); ++i) {
        const auto it=s.qc.find(qsa_sli[i]);
        if (it!=s.qc.end() && it->second.raw_slots>0)
          QsaRawSideCommitKernel<<<dim3(1,qsa_count),256>>>(
              it->second.ik_raw, it->second.raw_slots, qsa_raw_side_+i*layer_stride, side.pos0);
      }
    }
  }
 private:
  void TrackOwned(void* pointer, size_t bytes) {
    if (!pointer) return;
    try {
      owned_allocs_.reserve(owned_allocs_.size() + 1);
      buffers_.reserve(buffers_.size() + 1);
    } catch (...) {
      HIP_OK_CLEANUP(hipFree(pointer));
      throw;
    }
    owned_allocs_.push_back(pointer);
    buffers_.push_back({pointer, bytes});
  }
#endif
  static void FreeDraftGroup(Group& g) noexcept {
    if (LinJob* p = std::exchange(g.d_jobs, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    g.d_front = nullptr;
    if (GemvItem* p = std::exchange(g.d_items, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (XfItem* p = std::exchange(g.d_in, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (XfItem* p = std::exchange(g.d_out, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    g.nitems = 0;
    g.nin = 0;
    g.nout = 0;
    g.jobs.clear();
  }
  void ClearDraftGroups() noexcept {
    FreeDraftGroup(draft_group_);
    for (auto& group : draft_groups_) {
      if (group) FreeDraftGroup(*group);
      group.reset();
    }
  }
  void CommitBuiltGroup(Group& g, const std::vector<LinJob>& jobs, const std::vector<GemvItem>& items,
                        const std::vector<XfItem>& in, const std::vector<XfItem>& out, int R, int maxspan,
                        bool loaded_front, bool need_xf, int item_blocks, int shared_job, ExpertTable* experts,
                        int pass_rows, int stride, bool tracked) {
    auto upload_vec = [&](const auto& vec) { return tracked ? Upload(vec) : crucible::Upload(vec); };
    if (!tracked) FreeDraftGroup(g);
    g.jobs = jobs;
    g.has_k6 = std::any_of(jobs.begin(), jobs.end(), [](const LinJob& j) { return j.K == 6; });
    g.wide = std::any_of(jobs.begin(), jobs.end(), [](const LinJob& j) { return WideDecodeK(j.K); });
    try {
      g.d_jobs = upload_vec(jobs);
      if (loaded_front) g.d_front = g.d_jobs;
      if (experts && phase_routing_) BuildExpertTable(*experts, g, items, item_blocks, pass_rows, stride);
      else g.d_items = shared_job < 0 ? upload_vec(items) : upload_vec(MoeSharedFirstItems(items, shared_job));
      g.d_in = need_xf ? upload_vec(in) : nullptr;
      g.d_out = need_xf ? upload_vec(out) : nullptr;
    } catch (...) {
      if (!tracked) FreeDraftGroup(g);
      throw;
    }
    if (!experts || !phase_routing_) g.nitems = (int)items.size();
    g.nin = (int)in.size();
    g.nout = (int)out.size();
    g.R = R;
    g.lds = (size_t)R * maxspan * 32;
    g.aligned = std::all_of(jobs.begin(), jobs.end(), [](const LinJob& j) { return (j.I / 16 / j.S) % kPrefetch == 0; });
    g.aligned_chunk = std::all_of(jobs.begin(), jobs.end(),
                                  [](const LinJob& j) { return (j.I / 16 / j.S) % lin_ring::kChunk == 0; });
  }
#ifndef BATCH_SPEC_CLEANUP_ONLY_TEST
  // R rows of stride ldh as one tight device block: H itself, or a copy in the debug staging buffer.
  const float* TightRows(const float* H, int ldh, int R, bool h_fp16 = false) {
    if (ldh == kWide && !h_fp16) return H;
    const size_t floats = (size_t)R * kWide;
    if (dump_pack_floats_ < floats) {
      if (float* old = std::exchange(dump_pack_, nullptr)) {
        dump_pack_floats_ = 0;
        HIP_OK_CLEANUP(hipFree(old));
      }
      float* next = nullptr;
      HIP_OK(hipMalloc(&next, floats * sizeof(float)));
      dump_pack_ = next;
      dump_pack_floats_ = floats;
    }
    if (h_fp16) {
      Fp16RowsToFp32Kernel<<<dim3(kWide / 1024, R), 256>>>(
          reinterpret_cast<const uint16_t*>(H), ldh, dump_pack_, kWide, R);
      return dump_pack_;
    }
    HIP_OK(hipMemcpy2D(dump_pack_, kWide * sizeof(float), H, ldh * sizeof(float),
                       kWide * sizeof(float), R, hipMemcpyDeviceToDevice));
    return dump_pack_;
  }
  void Mark(const char* name) {
#ifdef CRUCIBLE_QSA_TRACE
    StageTrace(name);
#endif
    if (!prof_) return;
    hipEvent_t e = nullptr;
    HIP_OK(hipEventCreate(&e));
    try {
      HIP_OK(hipEventRecord(e, 0));
      marks_.push_back({e, profile_scope_ + name});
    } catch (...) {
      HIP_OK_CLEANUP(hipEventDestroy(e));
      throw;
    }
  }
  void Collect() {
    if (!prof_ || marks_.empty()) return;
    auto marks = std::exchange(marks_, {});
    struct MarkGuard {
      std::vector<std::pair<hipEvent_t, std::string>>& events;
      ~MarkGuard() {
        for (auto& m : events)
          if (hipEvent_t ev = std::exchange(m.first, nullptr)) HIP_OK_CLEANUP(hipEventDestroy(ev));
      }
    } guard{marks};
    HIP_OK(hipEventSynchronize(marks.back().first));
    for (size_t i = 1; i < marks.size(); ++i) {
      float ms;
      HIP_OK(hipEventElapsedTime(&ms, marks[i - 1].first, marks[i].first));
      ptime_[marks[i].second] += ms;
    }
  }
  std::vector<DeviceSpan> EnsureLoopBankPool() {
    std::vector<DeviceSpan> added;
    if (!loop_loaded_ || loop_pool_banks_ <= 0 || !loop_banks_.empty()) return added;
    const int bctx = LoopBankContext();
    const auto kv_desc = KvqLayoutDesc(qsa_kv_layout_);
    std::vector<LoopPassBankStorage> staged;
    staged.reserve(size_t(loop_pool_banks_));
    for (int b = 0; b < loop_pool_banks_; ++b) {
      LoopPassBankStorage bank;
      bank.bank_ctx = bctx;
      for (int l = loop_cfg_.core_start; l < loop_cfg_.core_end; ++l) {
        if (IsQsa(l)) {
          bank.qsa.push_back(QsaCache{});
          QsaCache& c = bank.qsa.back();
          c.raw_slots = compact_state_ ? kQsaRawSlots : 0;
          c.pool_bf16 = qsa_pool_bf16_;
          c.kv_layout = qsa_kv_layout_;
          c.k = reinterpret_cast<__half*>(crucible::Zeros<uint8_t>(size_t(bctx) * kv_desc.k_pos_bytes));
          c.v = reinterpret_cast<__half*>(crucible::Zeros<uint8_t>(size_t(bctx) * kv_desc.v_pos_bytes));
          c.ik_raw = crucible::Zeros<float>(size_t(c.raw_slots ? c.raw_slots : bctx) * 128);
          c.ik_pool = reinterpret_cast<QsaPoolElem*>(crucible::Zeros<uint8_t>(QsaPoolBytes(bctx, qsa_pool_bf16_)));
        } else {
          bank.gdn.push_back(LoopPassBankStorage::GdnBuffers{});
          auto& g = bank.gdn.back();
          g.state = crucible::Zeros<float>(kGdnStateBytes / sizeof(float));
          g.hist = crucible::Zeros<float>(kGdnHistBytes / sizeof(float));
          g.pend = crucible::Zeros<float>(SequenceState::PendBytes() / sizeof(float));
        }
      }
      const auto spans = bank.Spans();
      added.insert(added.end(), spans.begin(), spans.end());
      staged.push_back(std::move(bank));
    }
    buffers_.reserve(buffers_.size() + added.size());
    buffers_.insert(buffers_.end(), added.begin(), added.end());
    loop_banks_ = std::move(staged);
    return added;
  }
  void FinishEngineStart() {
    std::fprintf(stderr, "weights %.2f GB, context %d, prefill rows %d\n", m_.bytes / 1e9, ctx_, prefill_rows_);
    std::fprintf(stderr, "prefill: %s\n", prefill_path_.c_str());
    if (compact_state_)
      std::fprintf(stderr, "sequence storage: CRUCIBLE_COMPACT_STATE=1 raw_slots=%d mtp=lazy logical_state_bytes=%zu fixed_state_bytes=%zu\n",
                   kQsaRawSlots, SequenceState::Bytes(ctx_, true, false, mtp_rows_, 0, 0, qsa_pool_bf16_, qsa_kv_layout_), SequenceState::FixedBytes());
    if (qsa_kv_layout_ != kQsaKvLayoutFp16) {
      const auto kvd = KvqLayoutDesc(qsa_kv_layout_);
      const char* lbl = qsa_kv_layout_ == kQsaKvLayoutQ8Q4_1 ? "q8-q4_1" : "q8";
      std::fprintf(stderr, "qsa kv cache: CRUCIBLE_QSA_KV_QUANT=%s layout=%d k_head=%zu v_head=%zu pos_bytes=%zu\n",
                   lbl, qsa_kv_layout_, kvd.k_head_bytes, kvd.v_head_bytes, kvd.TotalPosBytes());
    }
    if (loop_loaded_)
      std::fprintf(stderr, "looped sequence storage: extra_gdn=%d extra_qsa=%d pooled_banks=%d loop_ctx=%d logical_state_bytes=%zu fixed_state_bytes=%zu\n",
                   SlotLoopExtraGdn(), SlotLoopExtraQsa(), loop_pool_banks_, LoopContext(),
                   SequenceState::Bytes(ctx_, compact_state_, false, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_),
                   SequenceState::FixedBytesWithExtra(SlotLoopExtraGdn()));
    if (mtp_rows_ > 0 && mtp_rows_ < ctx_) std::fprintf(stderr, "sequence storage: mtp_rows=%d of context %d\n", mtp_rows_, ctx_);
    const char* warmup = crucible::SwitchText("CRUCIBLE_WARMUP");
    if (!paged_kv_ && (!warmup || std::string(warmup) != "0")) WarmUp();
    else if (warmup && std::string(warmup) == "0") std::fprintf(stderr, "warmup disabled by CRUCIBLE_WARMUP=0\n");
    ReportMemory("ready");
  }
#endif
  void ReleaseDraftAndSideResources() noexcept {
    prefill_plans_.clear();
    prefill_plan_bytes_ = 0;
    mtp_prefill_plans_.clear();
    plans_.clear();
    for (auto& [li, pair] : pgdn_items_) {
      FreeBalancedItems(pair[0]);
      FreeBalancedItems(pair[1]);
    }
    pgdn_items_.clear();
    ClearDraftGroups();
    if (__half* p = std::exchange(draft_dense_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (int* p = std::exchange(draft_dense_blocks_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
#ifdef QWEN4_MODEL_TARGET
    if (int* p = std::exchange(bf16_draft_blocks_dev_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
#endif
    draft_blocks_ = nullptr;
    if (float* p = std::exchange(gdn_side_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    gdn_side_slots_ = 0;
    if (float* p = std::exchange(qsa_raw_side_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    qsa_raw_side_slots_ = 0;
    if (float* p = std::exchange(dump_pack_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    dump_pack_floats_ = 0;
    HcW2Free(hcw_);
    GdnSplitFree(gdn_split_);
    for (auto& mark : marks_)
      if (hipEvent_t ev = std::exchange(mark.first, nullptr)) HIP_OK_CLEANUP(hipEventDestroy(ev));
    marks_.clear();
    if (hipEvent_t ev = std::exchange(lead_ready_, nullptr)) HIP_OK_CLEANUP(hipEventDestroy(ev));
    if (DraftChoice* p = std::exchange(choice_lead_, nullptr)) HIP_OK_CLEANUP(hipHostFree(p));
  }
  void ReleaseOwnedResources() noexcept {
    const FatalMode mode = CurrentFatalMode();
    const FatalScope scope(mode == FatalMode::kExit ? mode : FatalMode::kRecord);
    if (m_.ple.host) {
      if (auto error = m_.ple.host->Drain()) {
        try {
          std::rethrow_exception(error);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "PLE host gather failed during shutdown: %s\n", e.what());
        } catch (...) {
          std::fprintf(stderr, "PLE host gather failed during shutdown: unknown exception\n");
        }
      }
    }
    lookahead_.StopAndUnpublish();
    const bool has_draft_groups =
        std::any_of(draft_groups_.begin(), draft_groups_.end(), [](const auto& g) { return g != nullptr; });
    const bool has_peft_lora = HasPeftGpuResources();
    const bool has_gpu_resources =
        !m_.buffers.empty() || !owned_allocs_.empty() || !plans_.empty() || !prefill_plans_.empty() ||
        !mtp_prefill_plans_.empty() || !pgdn_items_.empty() || !sequences_.empty() || !loop_banks_.empty() ||
        !expert_items_.empty() || paged_cut_.ptr != nullptr || draft_dense_ != nullptr ||
        draft_dense_blocks_ != nullptr || draft_group_.d_jobs != nullptr || has_draft_groups ||
        gdn_side_ != nullptr || qsa_raw_side_ != nullptr || dump_pack_ != nullptr || hcw_.part != nullptr ||
        gdn_split_.y != nullptr || lead_ready_ != nullptr || choice_lead_ != nullptr || !marks_.empty() ||
        has_peft_lora || overlap_ != nullptr || draft_q_ != nullptr || block_head_ != nullptr ||
        vision_ != nullptr || paged_kv_ctrl_ != nullptr || paged_kv_slab_ != nullptr || head_screen_ != nullptr ||
        rq_ != nullptr || lookahead_.State() != nullptr
#ifdef QWEN4_MODEL_TARGET
        || bf16_draft_blocks_dev_ != nullptr || bf16_draft_q_ != nullptr || dflash2_ != nullptr
#endif
        ;
    if (has_gpu_resources) HIP_OK_CLEANUP(hipDeviceSynchronize());
    lookahead_.Release();
#ifdef QWEN4_MODEL_TARGET
    draft_graph_.Clear();
    dflash2_.reset();
    bf16_draft_q_.reset();
#endif
    overlap_.reset();
    draft_q_.reset();
    block_head_.reset();
    vision_.reset();
    paged_kv_ctrl_.reset();
    paged_kv_slab_.reset();
    head_screen_.reset();
    rq_.reset();
    ReleaseDraftAndSideResources();
    ReleaseSharedFallbackPlans();
    for (void* p : std::exchange(owned_allocs_, {})) {
      if (p) HIP_OK_CLEANUP(hipFree(p));
    }
    buffers_.clear();
    expert_items_.clear();
    peft_lora_.Free();
    FreePeftScratch();
    sequence_ = nullptr;
    sequences_.clear();
    loop_banks_.clear();
    paged_cut_ = {};
    m_.Release();
    if (FILE* f = std::exchange(route_dump_, nullptr)) std::fclose(f);
  }
#ifndef BATCH_SPEC_CLEANUP_ONLY_TEST
 private:
#endif
