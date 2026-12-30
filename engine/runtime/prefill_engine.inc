// Engine members stay separate from decode plan construction.
// The prefill GEMMs decode EXL3 K3..8 (PrefillWidthSupported; K2 is a decode-path width).
// Returns the unsupported tensors, or an empty string. The constructor checks
// right after the weights load, before any row-sized allocation.
std::string Engine::PrefillWidthIssue() const {
  std::string bad;
  auto check=[&](const Lin& w, const std::string& name) {
    if (w.tiles && !PrefillWidthSupported(w.K)) bad+=" "+name+"(K"+std::to_string(w.K)+")";
  };
  for (int l=0; l<kLayers && bad.size()<200; ++l) {
    const auto& L=m_.L[l]; const std::string p="L"+std::to_string(l)+".";
    if (L.attn) {
      check(L.qsa.q,p+"q"); check(L.qsa.k,p+"k"); check(L.qsa.v,p+"v"); check(L.qsa.idx,p+"idx");
      check(L.qsa.o,p+"o");
    } else {
      check(L.gdn.qkv,p+"qkv"); check(L.gdn.z,p+"z"); check(L.gdn.out,p+"out");
    }
    check(L.moe.sg,p+"sg"); check(L.moe.su,p+"su"); check(L.moe.sd,p+"sd");
    // Routed experts may also be K3.5 (code 35; kPrefillMoeK7Half / kPrefillMoeK8Half) or K2 and
    // K2.5 (code 25; kPrefillMoeK6Low) (PrefillMoeKmax below).
    for (const auto& e : L.moe.experts)
      for (int i=0; i<3; ++i)
        if (!PrefillWidthSupported(e.K[i]) && !HalfDecodeK(e.K[i]) && e.K[i]!=2) {
          bad+=" "+p+"experts(K"+KName(e.K[i])+")"; break;
        }
    if (bad.empty() && !PrefillMoeKmax(MoeLayerWidths(L))) bad+=" "+p+"moe(widths)";
  }
  return bad;
}

// The widths of a layer's MoE projections (shared expert, then every routed expert): PrefillMoeKmax's input.
std::vector<int> Engine::MoeLayerWidths(const Layer& L) {
  std::vector<int> widths{L.moe.sg.K,L.moe.su.K,L.moe.sd.K};
  for (const auto& e : L.moe.experts) widths.insert(widths.end(),{e.K[0],e.K[1],e.K[2]});
  return widths;
}

// The wide K7 and K8 classes run only inside the fused packed GEMM. A group
// that cannot fuse (unpacked activations, or an output width that is not a
// multiple of 16 * kFusedWaves) would fail in PrefillLinear::Build on the
// first request; PrefillWideKOf and PrefillGroupFusable are the build-side
// pair of this startup scan, so ChoosePrefillRows can pick the small-row
// path at startup instead. The walk itself lives with the model
// (engine/model/flashnext/prefill_wide.h, ratchet R1). PrefillTilesFromEnv
// is idempotent and this runs before InitPrefill stores it.
std::string Engine::PrefillWideGroupIssue() const {
  const PrefillTiles tiles=PrefillTilesFromEnv(pf_tiles_);
  return ModelPrefillWideIssue(m_,tiles.In(kPrefillDefaultRows).packed,tiles.Out(kPrefillDefaultRows).packed,loop_loaded_);
}
// kPrefillAuto picks the GEMM path when the weights allow it and falls back
// to the small-row path otherwise; an explicit row count must be supported.
int Engine::ChoosePrefillRows(int requested) {
  if (requested==0) { prefill_path_="small-row path (--prefill 0)"; return 0; }
#ifdef QWEN4_MODEL_TARGET
  if (m_.native_fp8_bf16) {
    const int rows=requested==kPrefillAuto ? kPrefillDefaultRows : requested;
    prefill_path_="native FP8/BF16 WMMA path, "+std::to_string(rows)+"-row chunks";
    return rows;
  }
#endif
  // Routed experts have no front split (ExpertPtrs; Model::ExpertW rejects
  // one), so the shared experts are the only MoE weights to check.
  std::vector<std::pair<std::string,int>> moe_front;
  for (int l=0; l<kLayers; ++l) {
    const auto& M=m_.L[l].moe; const std::string p="L"+std::to_string(l)+".";
    moe_front.insert(moe_front.end(),{{p+"sg",M.sg.front_s},{p+"su",M.su.front_s},{p+"sd",M.sd.front_s}});
  }
  if (const std::string front=PrefillMoeFrontIssue(moe_front); !front.empty()) {
    std::fprintf(stderr,"MoE prefill GEMMs read engine-order tiles, but these are in front order:%s; "
                 "run with --prefill 0\n",front.c_str());
    std::exit(2);
  }
  const std::string bad=PrefillWidthIssue();
  const std::string wide=bad.empty() ? PrefillWideGroupIssue() : std::string();
  if (bad.empty() && wide.empty()) {
    const int rows=requested==kPrefillAuto ? kPrefillDefaultRows : requested;
    prefill_path_="GEMM path, "+std::to_string(rows)+"-row chunks";
    return rows;
  }
  const std::string why=bad.empty() ? "fused prefill GEMMs cannot carry these wide K7/K8 groups:"+wide
                                    : "prefill GEMMs need EXL3 K3..8 weights; this checkpoint has"+bad;
  if (requested!=kPrefillAuto) {
    std::fprintf(stderr,"%s; run with --prefill 0\n",why.c_str());
    std::exit(2);
  }
  prefill_path_="small-row path ("+why+")";
  return 0;
}

// True when LaunchAblateWriteFp16 can do every write-back of the loaded sidecar: rank 1 on y (abl_attn and abl_mlp). The
// extended sites (abl_attn_in, abl_routed, abl_shexp) and rank 2 write fp32 streams only.
bool Engine::AblateFp16Sites() const {
  return abl_y_ && crucible::AblateSitesRank1(abl_attn_in_.data(), abl_moe_ext_.data(), abl_attn_rank_.data(),
                                              abl_mlp_rank_.data());
}

bool Engine::CanUseFp16PrefillH(int R, bool pass_ablated) const {
  return pf_h_fp16_ && !peft_any_exl3_sh_fallback_ &&
         crucible::PrefillFp16ResidualAllowed(abl_y_ != nullptr, abl_request_, pass_ablated, abl_fp16_) &&
         R > kMaxRows && pf_H_ != nullptr && pf_tiles_.Out(R).rm <= 8;
}

// The write-back of AblateWrite on the fp16 stream. CanUseFp16PrefillH admits no rank-2 site and no mixed pass.
void Engine::AblateWriteFp16(const float* ab, int rank, float* H, int ldh, int R) {
  if (rank != 1 || abl_now_.stock) std::abort();
  LaunchAblateWriteFp16(R, abl_y_, ab, post_, reinterpret_cast<uint16_t*>(H), ldh);
}

void Engine::InitPrefill() {
  // The persistent scan needs full-row q/k/v/ut/y and g/beta for one core part.
  const size_t core=(size_t)(std::min(prefill_rows_,kPrefillCoreRows)+63)/64*64;
  constexpr size_t vectors=(size_t)kGdnHeads*64*128, matrices=(size_t)kGdnHeads*64*64;
  // The vscan path keeps q and k of the whole launch ([part][16][rows][128]): the input GEMM's
  // GdnPrepEpi writes them before the first part.
  static_assert(kPrefillCoreRows==2048,"GdnPrepEpi takes 2,048-row parts");
  const size_t gdn_parts=(size_t)(std::max(pf_room_rows_,1)+kPrefillCoreRows-1)/kPrefillCoreRows;
  const size_t qk=std::max((size_t)kGdnHeads*core*128,gdn_parts*prefill::kGdnPrepPartFloats);
  pf_gdn_.q=Scratch<float>(qk); pf_gdn_.k=Scratch<float>(qk);
  pf_gdn_.v=Scratch<float>((size_t)kGdnHeads*core*128); pf_gdn_.w=Scratch<float>(vectors);
  pf_gdn_.ut=Scratch<float>((size_t)kGdnHeads*core*128); pf_gdn_.u=Scratch<float>(vectors);
  pf_y_=Scratch<float>((size_t)kGdnHeads*core*128); pf_gdn_.y=pf_y_; pf_gdn_.wk=Scratch<float>(vectors);
  pf_gdn_.g=Scratch<float>((size_t)kGdnHeads*core); pf_gdn_.beta=Scratch<float>((size_t)kGdnHeads*core);
  // the lazy scale resets only where a cold prefill cuts a core part (positions that are multiples of
  // kPrefillCoreRows, or of the chunk rows when those divide it), so a resume at any row gives the cold bits. Another
  // chunk size keeps the reset at each part start (anchor 0).
  pf_gdn_.carry=Zeros<float>(kGdnHeads);
  pf_gdn_.anchor=prefill_rows_>0 && (prefill_rows_%kPrefillCoreRows==0 || kPrefillCoreRows%prefill_rows_==0)
                     ? std::min(prefill_rows_,kPrefillCoreRows) : 0;
  pf_gdn_micro_=NumericsOn("CRUCIBLE_PF_GDN_MICRO");
  // The fused scan and gate needs all 4*kGdnHeads blocks resident; otherwise the engine keeps the separate gate.
  if (!prefill::GdnEager() && prefill::GdnScanGateFits()) pf_gdn_prog_=Zeros<unsigned long long>(kGdnHeads*4);
  else std::fprintf(stderr,"prefill GDN: separate scan and gate (the fused kernel does not fit)\n");
  pf_gdn_.lower=Scratch<float>(matrices); pf_gdn_.qk=Scratch<float>(matrices);
  pf_ab_=Scratch<float>((size_t)pf_room_rows_*(2*kGdnHeads));
  pf_prompt_stacks_=Scratch<float>((size_t)prefill_rows_*kWide);
  if (pf_pad_h_) {
    pf_hstride_=kWide+64;
    pf_H_=Scratch<float>((size_t)pf_room_rows_*pf_hstride_);
  }
  // Fragment-order copies of the trunk HC fn and up (1.29 GB) for the bulk dots and mix: 4K -44 ms, same bits
  // The fp16 loader makes them for every site in the static arena, where decode reads them
  // too (model.h HcW, hc_wmma2.h). Only the int8 HC load (CRUCIBLE_HC_WMMA=2) still needs this buffer of W' copies.
  if (m_.L[0].hca.fnf) std::fprintf(stderr,"prefill HC: fragment-order fn and up from the loader\n");
  {
    const size_t fnh=(size_t)(kRank+kStreams+15)/16*16*kWide,uph=(size_t)kWide*kRank;
    std::vector<Hc*> need;
    for (Layer& L : m_.L)
      for (Hc* hc : {&L.hca,&L.hcm})
        if (hc->fn && !hc->fnf) need.push_back(hc);
    if (m_.mtp.L.hca.fn && !m_.mtp.L.hca.fnf) need.push_back(&m_.mtp.L.hca);
    if (!need.empty()) {
      __half* p=Zeros<__half>((fnh+uph)*need.size());
      for (Hc* hc : need) {
        if ((size_t)(hc->M+15)/16*16*kWide>fnh) std::abort();
        hc->fnf=p; hc->upf=p+fnh; p+=fnh+uph;
        LaunchHcFragFn(hc->fn,hc->M,hc->fnf);
        LaunchHcFragUp(hc->up,hc->upf);
      }
      HIP_OK(hipGetLastError()); HIP_OK(hipDeviceSynchronize());
      std::fprintf(stderr,"prefill HC: fragment-order fn and up copies (%zu sites)\n",need.size());
    }
  }
  pf_thi_=Scratch<__half>((size_t)pf_room_rows_*kRank);
  pf_tlo_=Scratch<__half>((size_t)pf_room_rows_*kRank);
  pf_context_=Scratch<float>((size_t)prefill_rows_*kQsaOutWidth);
  pf_qhi_=Scratch<__half>((size_t)prefill_rows_*kQsaOutWidth);
  // Two-pass top-k scratch, only for contexts past kQsaCandidates blocks.
  if (ctx_/4>kQsaCandidates)
    pf_qsa_select_=Scratch<float>(QsaSelectScratchFloats(std::min(prefill_rows_,kPrefillCoreRows)));
  // Approved prefill numerics: fp16 high halves for the HC dots and QSA
  // operands and fp16 pd.
  pf_split_=NumericsOn("CRUCIBLE_PF_EXACT_SPLIT");
  pf_qlo_=pf_split_ ? Scratch<__half>((size_t)prefill_rows_*kQsaOutWidth) : nullptr;
  std::fprintf(stderr,"prefill numerics: %s\n",pf_split_ ? "exact split (CRUCIBLE_PF_EXACT_SPLIT)"
               : "fp16 HC dots and QSA operands, fp16 pd");
  auto& a=pf_moe_;
  const size_t routes=(size_t)pf_room_rows_*moe_capacity_, rows=(size_t)pf_room_rows_*(moe_capacity_+1);
  a.dispatch.selected=sel_moe_;
  a.dispatch.top_k=moe_top_k_;
  a.top_k=moe_top_k_;
  a.dispatch.tile_counts=Zeros<int>(kExperts*((routes+255)/256));
  a.dispatch.counts=Zeros<int>(kExperts); a.dispatch.offsets=Zeros<int>(kExperts+1);
  a.dispatch.pairs=Zeros<int>(routes); a.dispatch.row_ids=Zeros<int>(routes);
  a.inverse=Zeros<int>(routes); a.item_counts=Zeros<int>(2);
  pf_tiles_=PrefillTilesFromEnv(pf_tiles_);
  {
    const bool hc_fused = NumericsOn("CRUCIBLE_PF_HC_FUSED");
    pf_h_fp16_ = pf_pad_h_ && !NumericsExact() && !pf_split_ && !hc_fused && !loop_loaded_ &&
                 crucible::PrefillFp16ResidualAllowed(abl_y_ != nullptr, abl_request_, false) &&
                 !m_.native_fp8_bf16 && pf_tiles_.Out(prefill_rows_).rm <= 8
#if CRUCIBLE_DEBUG_NONFINITE & 13
                 && false
#endif
        ;
    abl_fp16_ = pf_h_fp16_ && NumericsDefaultOn("CRUCIBLE_ABLATE_FP16") && AblateFp16Sites();
    if (pf_h_fp16_) std::fprintf(stderr, "prefill residual stream: fp16 pf_H_ (stride %d)\n", pf_hstride_);
  }
  pf_x_=Scratch<__half>((size_t)pf_room_rows_*kHidden);
  // Without the union list the flash runs per row: another key order.
  if (!NumericsOn("CRUCIBLE_PF_QSA_ROWS")) {
    const int part=std::min(prefill_rows_,kPrefillCoreRows);
    pf_qsa_union_={Zeros<int>(prefill::QsaUnionListInts(part)),
                   Zeros<int>((part+prefill::kUnionRows-1)/prefill::kUnionRows)};
  }
  pf_plegate_=Scratch<float>((size_t)pf_room_rows_*kStreams);
  a.gu=Zeros<LinJob>((kExperts+1)*2); a.down=Zeros<LinJob>(kExperts+1);
  a.g_gu=Zeros<Exl3GemmJob>((kExperts+1)*2); a.g_down=Zeros<Exl3GemmJob>(kExperts+1);
  const size_t items=((rows+31)/32+kExperts+1)*40;
  a.i_gu=Zeros<Exl3GemmItem>(items); a.i_down=Zeros<Exl3GemmItem>(items);
  // pg, pu, pd, xg, xu and xd live in the stage arena (AllocateStageArena).
  a.x=x_;
  a.fx_items=Zeros<int>(2*((rows+15)/16+kExperts+1));
  a.fx_uoff=Zeros<int>(kExperts+1); a.fx_xoff=Zeros<int>(kExperts+1);
  a.fx_ready=Zeros<int>((rows+15)/16+kExperts+1); a.fx_count=Zeros<int>(3);
  const char* prune=crucible::SwitchText("CRUCIBLE_PF_PRUNE");
  pf_prune_=!(prune && std::string(prune)=="0");
#ifdef QWEN4_MODEL_TARGET
  if (m_.native_fp8_bf16) {
    const size_t max_rtiles = (routes + 15) / 16 + kExperts;
    fp8_pf_gu_tiles_ = Scratch<qwen4::Fp8PrefillTile>(max_rtiles * ((kMoeInter + 63) / 64));
    fp8_pf_dn_tiles_ = Scratch<qwen4::Fp8PrefillTile>(max_rtiles * ((kHidden + 63) / 64));
    fp8_pf_counts_ = Zeros<int>(2 * (crucible::kFp8MallMaxBands + 1));
    return;
  }
#endif
  Build(pf_head_,{Job(m_.head,x_,kHidden,logits_,kVocab,kEpiStore,nullptr,1)},1,false,0,{m_.head.front_s});
}

const Engine::PrefillPlans& Engine::PrefillPlansFor(int R, bool h_fp16) {
  const std::pair<int, bool> key{R, h_fp16};
  const auto it=prefill_plans_.find(key);
  if (it!=prefill_plans_.end()) { it->second.first=++plan_tick_; return *it->second.second; }
  // A server sees many prompt lengths: keep the most recently used plan sets.
  if (prefill_plans_.size()>=kPrefillPlanCache) FreePrefillPlans(true);
  const auto t0=std::chrono::steady_clock::now();
  auto p=std::make_unique<PrefillPlans>();
  for (int l=0; l<kLayers; ++l) {
    if (m_.native_fp8_bf16) {
      p->layers[l].output.jobs.resize(1);
      p->layers[l].output.jobs[0].xh = xh_;
      p->layers[l].output.repack = nullptr;
      continue;
    }
    const auto& w=m_.L[l]; auto& g=p->layers[l];
    std::vector<LinJob> input;
    std::vector<int> front;
    if (IsQsa(l)) {
      input={Job(w.qsa.q,x_,kHidden,q_,kQsaQWidth,kEpiStore,nullptr,R),
        Job(w.qsa.k,x_,kHidden,k_,kQsaKvWidth,kEpiStore,nullptr,R),
        Job(w.qsa.v,x_,kHidden,v_,kQsaKvWidth,kEpiStore,nullptr,R),
        Job(w.qsa.idx,x_,kHidden,idx_,kQsaIdxWidth,kEpiStore,nullptr,R)};
      front={w.qsa.q.front_s,w.qsa.k.front_s,w.qsa.v.front_s,w.qsa.idx.front_s};
    } else {
      input={Job(w.gdn.qkv,x_,kHidden,qkv_,kGdnQkvWidth,kEpiStore,nullptr,R),
        Job(w.gdn.z,x_,kHidden,z_,kGdnValueWidth,kEpiStore,nullptr,R)};
      front={w.gdn.qkv.front_s,w.gdn.z.front_s};
    }
    g.input.Build(input,pf_tiles_.In(R),nullptr,partial_,partial_capacity_,xh_,xh_capacity_,front,
                  pf_wcopy_,pf_wcopy_cap_);
    const Lin& out=w.attn ? w.qsa.o : w.gdn.out;
    // An ablated output projection stores y; AblateWrite does the write-back. Request mode keeps FP16 stock plans
    // separate from FP32 ablated plans. Process-wide mode has no stock plan, and its FP16 plan runs ablated passes too.
    const LinJob ablated=Job(out,nullptr,0,abl_y_,kHidden,kEpiStore,nullptr,R);
    const bool split=abl_attn_[l] && abl_request_ && !h_fp16;
    const int out_epi=h_fp16 ? kEpiResidualFp16 : kEpiResidual;
    const LinJob oj=abl_attn_[l] && !abl_request_ ? ablated
                                 : Job(out,nullptr,0,PrefillH(R),PrefillHStride(R),out_epi,post_,R);
    g.output.Build({oj},pf_tiles_.Out(R),pf_xpack_,partial_,partial_capacity_,xh_,xh_capacity_,
                   {out.front_s},pf_wcopy_,pf_wcopy_cap_);
    if (split) {
      g.output_abl.Build({ablated},pf_tiles_.Out(R),pf_xpack_,partial_,partial_capacity_,xh_,xh_capacity_,
                         {out.front_s},pf_wcopy_,pf_wcopy_cap_);
      // The attention core writes the stock plan's input (xh or repack); the ablated plan must read the same.
      if (g.output_abl.jobs[0].xh!=g.output.jobs[0].xh || g.output_abl.repack!=g.output.repack) {
        std::fprintf(stderr,"ablated prefill output plan does not share the stock plan's input\n");
        std::exit(2);
      }
    }
    const bool want_sh_pf =
        (loop_loaded_ && l >= loop_cfg_.core_start && l < loop_cfg_.core_end + loop_cfg_.coda_lora_layers) ||
        NeedsPeftSharedFallback(l);
    if (want_sh_pf && PrefillWidthSupported(w.moe.sg.K) && PrefillWidthSupported(w.moe.su.K) &&
        PrefillWidthSupported(w.moe.sd.K)) {
      const int gu_os[2] = {w.moe.sg.O, w.moe.su.O}, dn_os[1] = {w.moe.sd.O};
      const bool gu_ok = std::max(w.moe.sg.K, w.moe.su.K) < 7 || PrefillGroupFusable(pf_tiles_.In(R).packed, gu_os, 2);
      const bool dn_ok = w.moe.sd.K < 7 || PrefillGroupFusable(pf_tiles_.Out(R).packed, dn_os, 1);
      if (gu_ok && dn_ok) {
        g.sh_gu.Build({Job(w.moe.sg, x_, kHidden, qkv_, kMoeInter, kEpiStore, nullptr, R),
                       Job(w.moe.su, x_, kHidden, z_, kMoeInter, kEpiStore, nullptr, R)},
                      pf_tiles_.In(R), nullptr, partial_, partial_capacity_, xh_, xh_capacity_,
                      {w.moe.sg.front_s, w.moe.su.front_s}, pf_wcopy_, pf_wcopy_cap_);
        g.sh_dn.Build({Job(w.moe.sd, kv_, kMoeInter, qkv_, kHidden, kEpiStore, nullptr, R)},
                      pf_tiles_.Out(R), nullptr, partial_, partial_capacity_, xh_, xh_capacity_,
                      {w.moe.sd.front_s}, pf_wcopy_, pf_wcopy_cap_);
      }
    }
  }
  const size_t bytes=p->DeviceBytes();
  if (bytes>kPrefillPlanBytes)
    std::fprintf(stderr,"prefill plan exceeds 1 GiB; retain only this custom plan\n");
  // One new plan can temporarily exceed the retained budget during its build.
  while (PrefillPlanBudgetExceeded(prefill_plans_.size(),prefill_plan_bytes_,bytes))
    FreePrefillPlans(true);
  prefill_plan_bytes_+=bytes;
  auto& slot=prefill_plans_[key];
  slot={++plan_tick_,std::move(p)};
  std::fprintf(stderr,"prefill plan for %d rows%s built in %.1f ms (%zu cached, %.1f MiB)\n",R,
               h_fp16 ? " (fp16 H)" : "",
               std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count(),
               prefill_plans_.size(),prefill_plan_bytes_/1048576.0);
  return *slot.second;
}

// Frees the least recently used plan set, or all of them. Plans own device
// arrays that queued kernels may still read, so the device drains first.
void Engine::FreePrefillPlans(bool oldest_only) {
  if (prefill_plans_.empty()) return;
  pass_wait_.Sleep();
  HIP_OK(hipDeviceSynchronize());
  auto old=prefill_plans_.begin();
  for (auto i=prefill_plans_.begin(); i!=prefill_plans_.end(); ++i)
    if (i->second.first<old->second.first) old=i;
  for (auto i=prefill_plans_.begin(); i!=prefill_plans_.end();) {
    if (oldest_only && i!=old) { ++i; continue; }
    const size_t bytes=i->second.second->DeviceBytes();
    prefill_plan_bytes_-=bytes;
    if (oldest_only)
      std::fprintf(stderr,"prefill plan for %d rows evicted (%.1f MiB)\n",i->first.first,bytes/1048576.0);
    for (auto& layer : i->second.second->layers) {
      layer.input.Free(); layer.output.Free(); layer.output_abl.Free(); layer.sh_gu.Free(); layer.sh_dn.Free();
    }
    i=prefill_plans_.erase(i);
    if (oldest_only) break;  // The erased LRU iterator is no longer comparable.
  }
}

// Last-layer row pruning (idea from Gufo, gufo-org/gufo, MIT): after the last layer writes its K/V and indexer
// rows, only the final trunk stacks remain, and a chunk whose caller reads none of them (no head, no MTP
// warm-up row) needs none. Dumps, the interleave check and the QSA captures read every row, so
// they keep the full layer.
bool Engine::PrefillPrunes(int R, bool predict, int keep, const std::string& dump) const {
  return pf_prune_ && !predict && keep>=R && dump.empty() && !interleave_check_ && m_.L[kLayers-1].attn &&
         !crucible::SwitchText("CRUCIBLE_QSA_CAPTURE_DIR");
}

// Partial pruning of a chunk with read rows: the last layer's HC, router, MoE and combine run only on rows from
// the returned row (a multiple of kPrefillPruneAlign; 0 runs every row). The head reads R-1 and the MTP warm-up
// reads rows from keep. Every skipped kernel computes each row on its own, with the shapes of the whole chunk.
int Engine::PrefillFirstRow(int R, bool predict, int keep, const std::string& dump) const {
  if (!PrefillPrunes(R,false,R,dump)) return 0;
  return PruneFirstRow(R,predict,keep,kPrefillPruneAlign);
}

#ifdef QWEN4_MODEL_TARGET
void Engine::CaptureDFlashTapSink(int target_layer, const void* X, int R, bool x_fp16) const {
  if (!dflash_tap_sink_) return;
  const int slot = qwen4::DFlashAuxSlot(target_layer);
  if (slot < 0) return;
  const int skip = std::clamp(dflash_tap_skip_, 0, R);
  const int count = R - skip;
  if (count <= 0) return;
  if (count > dflash_tap_cap_) throw std::logic_error("DFlash tap sink row overflow");
  const void* src = x_fp16
      ? static_cast<const void*>(static_cast<const __half*>(X) + size_t(skip) * kHidden)
      : static_cast<const void*>(static_cast<const float*>(X) + size_t(skip) * kHidden);
  if (x_fp16) qwen4::DFlashCaptureMixedKernel<true><<<dim3(kHidden / 256, count), 256>>>(src, dflash_tap_sink_, slot, count);
  else qwen4::DFlashCaptureMixedKernel<false><<<dim3(kHidden / 256, count), 256>>>(src, dflash_tap_sink_, slot, count);
}

void Engine::CapturePrefillMixedTap(int li, int R, bool half_x) {
  if (li <= 0 || li >= kLayers || qwen4::DFlashAuxSlot(li - 1) < 0) return;
  if (dflash2_ && prefill_draft_skip_ < R) {
    const void* src = half_x
        ? static_cast<const void*>(pf_x_ + size_t(prefill_draft_skip_) * kHidden)
        : static_cast<const void*>(x_ + size_t(prefill_draft_skip_) * kHidden);
    dflash2_->CaptureMixed(li - 1, src, R - prefill_draft_skip_, half_x, true);
  }
  if (dflash_tap_sink_) {
    CaptureDFlashTapSink(li - 1, half_x ? static_cast<const void*>(pf_x_) : static_cast<const void*>(x_), R, half_x);
  }
}
#endif

void Engine::PrefillBlock(int li, const Layer& L, const PrefillLayer& P, int R, int pos0, bool cache_only,
                          int first) {
  const int sli = StateLayer(li);
  abl_now_=li<kLayers ? AblPass(R) : AblPassRows{};
  const float* const abl_attn=AblAttn(li);
  const bool loop_qkv_lora = loop_active_passes_ > 0 && li < kLayers && HasLoopLora(loop_pass_, li, LoopTarget::kGdnQkv);
  const LoopTarget out_t = L.attn ? LoopTarget::kQsaO : LoopTarget::kGdnOut;
  const bool loop_out_lora = loop_active_passes_ > 0 && li < kLayers && HasLoopLora(loop_pass_, li, out_t);
  // Above 8 rows the bulk inputs are fp16 (x_ is fp16-exact); the fp32 opt-in was deleted in train 18.
  const bool half_x=R>8;
  const bool h_fp16=UseFp16PrefillH(R);
  HcRead(L.hca,R,!cache_only,half_x ? pf_x_ : nullptr,half_x,PrefillH(R),PrefillHStride(R),0,h_fp16); Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
  CapturePrefillMixedTap(li, R, half_x);
#endif
  const auto lin=[&](const char* n) { Mark(n); };
  const bool bf16_attn = L.attn ? L.qsa.k.IsBf16() : L.gdn.qkv.IsBf16();
  // The micro, eager, and WY WMMA scans read and write S_true only.
  const bool use_wy_wmma =
      !L.attn && !cache_only && !NumericsExact() && !pf_gdn_micro_ && !prefill::GdnEager() &&
      pf_gdn_prog_ && prefill::GdnWyWmmaFits();
  // GDN q/k prep in the input GEMM epilogue, on the vscan path (not micro, not eager).
  const bool gdn_epi=!bf16_attn && !L.attn && !cache_only && !pf_gdn_micro_ && !prefill::GdnEager() &&
                     P.input.fused && !loop_qkv_lora &&
                     !(li < kLayers && peft_lora_.HasTarget(li, crucible::PeftLoraTarget::kGdnQkv));
#ifdef QWEN4_MODEL_TARGET
  if (bf16_attn) {
    const void* xin = half_x ? static_cast<const void*>(pf_x_) : static_cast<const void*>(x_);
    uint16_t* const wtmp = reinterpret_cast<uint16_t*>(pf_wcopy_);
    if (L.attn) {
      if (!cache_only)
        qwen4::LaunchBf16LinearView(L.qsa.q.bf16,L.qsa.q.huff,kQsaQWidth,kHidden,xin,kHidden,q_,kQsaQWidth,nullptr,R,half_x,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
      qwen4::LaunchBf16LinearView(L.qsa.k.bf16,L.qsa.k.huff,kQsaKvWidth,kHidden,xin,kHidden,k_,kQsaKvWidth,nullptr,R,half_x,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
      qwen4::LaunchBf16LinearView(L.qsa.v.bf16,L.qsa.v.huff,kQsaKvWidth,kHidden,xin,kHidden,v_,kQsaKvWidth,nullptr,R,half_x,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
      qwen4::LaunchBf16LinearView(L.qsa.idx.bf16,L.qsa.idx.huff,kQsaIdxWidth,kHidden,xin,kHidden,idx_,kQsaIdxWidth,nullptr,R,half_x,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
    } else {
      qwen4::LaunchBf16LinearView(L.gdn.qkv.bf16,L.gdn.qkv.huff,kGdnQkvWidth,kHidden,xin,kHidden,qkv_,kGdnQkvWidth,nullptr,R,half_x,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
      qwen4::LaunchBf16LinearView(L.gdn.z.bf16,L.gdn.z.huff,kGdnValueWidth,kHidden,xin,kHidden,z_,kGdnValueWidth,nullptr,R,half_x,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
    }
  } else
#endif
  if (gdn_epi)
    P.input.Run(true,true,lin,false,half_x ? pf_x_ : nullptr,
                prefill::GdnPrepEpi{qkv_,pf_gdn_.q,pf_gdn_.k,L.gdn.conv,R,use_wy_wmma,!NumericsExact(),pf_cut_.cut});
  else P.input.Run(true,true,lin,false,half_x ? pf_x_ : nullptr);
  ApplyPrefillLoopAttnIn(li, L.attn, half_x, R);
  PeftApplyPrefillAttnIn(li, L.attn, half_x, cache_only, R);
  Mark(L.attn ? "qsa_proj" : "gdn_proj");
  // a Pre cut inside a core part runs that part as two pieces (crucible::PrefillPieces).
  const auto pieces=crucible::PrefillPieces(R,pf_cut_.cut);
  if (cache_only) {
    // The same KV and indexer cache kernels as LaunchQsaPrefill on the same parts; Q and IQ are dead.
    for (const auto& piece : pieces) {
      const int o=piece.offset, n=piece.rows;
      auto a=QArgs(L.qsa,sequence_->qc.at(sli),nullptr,n,pos0+o,*sequence_);
      a.q+=(size_t)o*kQsaQWidth; a.k+=(size_t)o*kQsaKvWidth; a.v+=(size_t)o*kQsaKvWidth; a.idx+=(size_t)o*kQsaIdxWidth;
      prefill::LaunchQsaPrefillCache(a,nullptr,true,true);
      PrefillCutAfter(o+n,{sequence_->qc.at(sli).ik_raw,PrefillCutPool(sli,pos0)});
    }
    Mark("qsa_prep");
    return;
  }
  // The lanes GDN and QSA gate kernels write the packed out-projection input
  // directly, so the out-projection needs no repack.
  // abl_attn_in reads the row-major projection input (xh), so its passes take the repack path.
  const bool direct=P.output.repack && !pf_gdn_micro_ && !loop_out_lora && !(abl_attn && AblAttnIn(li));
  __half* out=direct ? P.output.repack : P.output.jobs[0].xh;
  const crucible::PeftLoraDev* const peft_out_fused =
      PeftPrefillAttnOutFusedDev(li, L.attn, bf16_attn, abl_attn != nullptr, loop_out_lora, first, P.output);
  if (L.attn) {
    // Amortize the page gather over multiple parts. Allocate nothing: each GDN
    // input buffer already holds at least one kGdnPrepPartFloats span per part.
    prefill::QsaKvWindow window{};
#ifdef QWEN4_MODEL_TARGET
    if (paged_kv_slab_ && sequence_->qc.at(sli).page_ids && !pf_split_) {
      // Cache preparation writes directly to this prefix before each flash launch.
      // Mark it complete so StageQsaWindow never gathers into live KV storage.
      const int end = pos0 + R;
      const auto [k, v] = paged_kv_slab_->FlatPrefix(ActiveStream(), sli, end);
      if (k) window = {k, v, end, end};
    }
#endif
    if (!window.k && R >= 2 * kPrefillCoreRows && sequence_->qc.at(sli).page_ids && !pf_split_) {
      const size_t parts = (size_t(pf_room_rows_) + kPrefillCoreRows - 1) / kPrefillCoreRows;
      const size_t bytes = parts * prefill::kGdnPrepPartFloats * sizeof(float);
      window = {reinterpret_cast<__half*>(pf_gdn_.q), reinterpret_cast<__half*>(pf_gdn_.k),
                int(bytes / (kQsaKvWidth * sizeof(__half)))};
    }
    // The QSA and GDN prefill kernels take at most kPrefillCoreRows rows; later
    // parts see earlier parts through the cache or state, as chunks do.
    for (const auto& piece : pieces) {
      // The skip is the rows below `first` rounded down to the 16-row QSA skip: a Pre cut starts the second piece at a
      // row that is a multiple of 4, not of 16, and the QSA prefill launches take only a 16-aligned skip.
      const int o=piece.offset, n=piece.rows, skip=PrunePieceSkip(first,o,n);
      if (skip==n) {
        // No output row of this part is read: cache rows only.
        auto c=QArgs(L.qsa,sequence_->qc.at(sli),nullptr,n,pos0+o,*sequence_);
        c.q+=(size_t)o*kQsaQWidth; c.k+=(size_t)o*kQsaKvWidth; c.v+=(size_t)o*kQsaKvWidth; c.idx+=(size_t)o*kQsaIdxWidth;
        prefill::LaunchQsaPrefillCache(c,nullptr,true,true);
        PrefillCutAfter(o+n,{sequence_->qc.at(sli).ik_raw,PrefillCutPool(sli,pos0)});
        continue;
      }
      auto a=QArgs(L.qsa,sequence_->qc.at(sli),direct ? out : out+(size_t)o*kQsaOutWidth,n,pos0+o,*sequence_);
      if (direct) { a.pack_rows=R; a.pack_off=o; }
      a.q+=(size_t)o*kQsaQWidth; a.k+=(size_t)o*kQsaKvWidth; a.v+=(size_t)o*kQsaKvWidth; a.idx+=(size_t)o*kQsaIdxWidth;
      const auto mark=[&](const char* n) { Mark(n); };
      const auto mode = prefill::QsaUnionModeFor(a.pos0 + n, NumericsExact(), pf_split_, pf_exact_resume_);
      const prefill::QsaPrefill qp{a, pf_context_, pf_qhi_, pf_qlo_, pf_qsa_select_, mode == prefill::QsaUnionMode::AllowEight};
      if (pf_qsa_union_.list && mode != prefill::QsaUnionMode::PerRow)
        prefill::LaunchQsaPrefillUnion(qp, pf_qsa_union_, mark, nullptr, skip, window.k ? &window : nullptr);
      else prefill::LaunchQsaPrefill(qp,mark,nullptr,skip);
      if (peft_out_fused && direct) PeftLaunchPrefillAttnOutProjA(*peft_out_fused, out, kQsaOutWidth, true, R, o, n);
      if (!warming_) CaptureQsa(a,li,false);
      PrefillCutAfter(o+n,{sequence_->qc.at(sli).ik_raw,PrefillCutPool(sli,pos0)});
    }
    Mark("qsa_gate");
  } else {
    // x_ is fp16-exact, so one WMMA pass gives exact products for a/b.
    if (half_x) LaunchDenseHalf(L.gdn.ab,2*kGdnHeads,pf_x_,pf_ab_,2*kGdnHeads,R);
    else LaunchDense(L.gdn.ab,2*kGdnHeads,kHidden,x_,kHidden,pf_ab_,2*kGdnHeads,R);
    if (loop_active_passes_ > 0 && li < kLayers) {
      if (half_x) {
        LoopLoraAddF16(pf_x_, kHidden, pf_ab_, 2*kGdnHeads, loop_pass_, li, LoopTarget::kGdnA, R);
        LoopLoraAddF16(pf_x_, kHidden, pf_ab_ + kGdnHeads, 2*kGdnHeads, loop_pass_, li, LoopTarget::kGdnB, R);
      } else {
        LoopLoraAddF32(x_, kHidden, pf_ab_, 2*kGdnHeads, loop_pass_, li, LoopTarget::kGdnA, R);
        LoopLoraAddF32(x_, kHidden, pf_ab_ + kGdnHeads, 2*kGdnHeads, loop_pass_, li, LoopTarget::kGdnB, R);
      }
    }
    PeftApplyPrefillGdnAb(li, half_x, R);
    Mark("gdn_ab");
    const bool lazy=!use_wy_wmma && !pf_gdn_micro_ && !prefill::GdnEager() && pf_gdn_.anchor>0;
    if (!lazy && sequence_->gdn_lazy) prefill::LaunchGdnMaterialize({sequence_->gstate.at(sli)});
    if (lazy && (pos0+R)%pf_gdn_.anchor) sequence_->gdn_lazy=true;
    const auto args=[&](int o,int n) {
      auto a=pf_gdn_;
      a.input={qkv_+(size_t)o*kGdnQkvWidth,z_+(size_t)o*kGdnValueWidth,half_x ? nullptr : x_+(size_t)o*kHidden,L.gdn.ab,L.gdn.conv,
               L.gdn.A_log,L.gdn.dt_bias,L.gdn.gamma,sequence_->ghist.at(sli),sequence_->gstate.at(sli),L.gdn.out.suh,
               direct ? out : out+(size_t)o*kGdnValueWidth,sequence_->gpend.at(sli),pos0+o,n,0,n};
      if (direct) { a.input.pack_rows=R; a.input.pack_off=o; }
      a.ab_logits=pf_ab_+(size_t)o*(2*kGdnHeads); a.chunks=(n+63)/64;
      a.qk_fp16=use_wy_wmma;
      return a;
    };
    const int halo=gdn_epi ? (P.input.half ? 128 : P.input.shape.rm*16) : 0;
    for (const auto& piece : pieces) {
      const int o=piece.offset, n=piece.rows;
      auto a=args(o,n);
      if (gdn_epi) {
        // GdnPrepEpi wrote q and k per whole part: a piece reads them from its row in the part (qk_rows).
        const size_t part=(size_t)(piece.part/kPrefillCoreRows)*prefill::kGdnPrepPartFloats;
        const size_t row_off=(size_t)(o-piece.part)*128;
        if (a.qk_fp16) {
          a.q=reinterpret_cast<float*>(reinterpret_cast<__half*>(pf_gdn_.q)+part+row_off);
          a.k=reinterpret_cast<float*>(reinterpret_cast<__half*>(pf_gdn_.k)+part+row_off);
        } else {
          a.q=pf_gdn_.q+part+row_off;
          a.k=pf_gdn_.k+part+row_off;
        }
        if (n!=piece.part_rows) {
          a.qk_rows=(piece.part_rows+63)&~63;
          // The halo rows of the whole part, from the history at the part start (before its first piece's scan).
          if (o==piece.part) {
            auto w=args(o,piece.part_rows);
            if (w.qk_fp16) {
              w.q=reinterpret_cast<float*>(reinterpret_cast<__half*>(pf_gdn_.q)+part);
              w.k=reinterpret_cast<float*>(reinterpret_cast<__half*>(pf_gdn_.k)+part);
            } else {
              w.q=pf_gdn_.q+part; w.k=pf_gdn_.k+part;
            }
            prefill::LaunchGdnPrepQkHalo(w,nullptr,halo);
          }
        }
      }
      if (pf_gdn_micro_) prefill::LaunchGdnMicro(a,pf_y_);
      else if (use_wy_wmma) {
        a.anchor=0;
        prefill::LaunchGdnWyWmma(a,pf_gdn_prog_,++pf_gdn_gen_ ? pf_gdn_gen_ : ++pf_gdn_gen_,nullptr,halo);
      } else {
        // A new tag for each launch, never 0 (the counters start at 0).
        if (pf_gdn_prog_) prefill::LaunchGdnScanGate(a,pf_gdn_prog_,++pf_gdn_gen_ ? pf_gdn_gen_ : ++pf_gdn_gen_,nullptr,halo);
        else prefill::LaunchGdnLanes(a,nullptr,true,halo);
      }
      if (peft_out_fused && direct) PeftLaunchPrefillAttnOutProjA(*peft_out_fused, out, kGdnValueWidth, true, R, o, n);
      PrefillCutAfter(o+n,{sequence_->gstate.at(sli),sequence_->ghist.at(sli),sequence_->gpend.at(sli)});
    }
    Mark("gdn_core");
  }
  if (peft_out_fused) {
    PeftRunPrefillAttnOutFused(*peft_out_fused, P.output, out, L.attn ? kQsaOutWidth : kGdnValueWidth, direct, R,
                               direct, lin);
  } else {
#ifdef QWEN4_MODEL_TARGET
    if (bf16_attn) {
      const Lin& olin = L.attn ? L.qsa.o : L.gdn.out;
      uint16_t* const wtmp = reinterpret_cast<uint16_t*>(pf_wcopy_);
      if (abl_attn)
        qwen4::LaunchBf16LinearView(olin.bf16,olin.huff,kHidden,olin.I,out,olin.I,abl_y_,kHidden,nullptr,R,true,false,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
      else
        qwen4::LaunchBf16LinearView(olin.bf16,olin.huff,kHidden,olin.I,out,olin.I,PrefillH(R),PrefillHStride(R),post_,R,true,true,nullptr,false,false,wtmp,pf_wcopy_cap_,true);
    } else
#endif
    (abl_attn && abl_request_ ? P.output_abl : P.output).Run(false,true,lin,direct);
    if (loop_out_lora) {
      const int out_in = L.attn ? kQsaOutWidth : kGdnValueWidth;
      if (abl_attn) LoopLoraAddF16(P.output.jobs[0].xh, out_in, abl_y_, kHidden, loop_pass_, li, out_t, R);
      else LoopLoraAddF16Residual(P.output.jobs[0].xh, out_in, PrefillH(R), PrefillHStride(R), loop_pass_, li, out_t, R);
    }
    PeftApplyPrefillAttnOut(li, L.attn, out, direct, abl_attn != nullptr, h_fp16, R, first);
  }
  if (abl_attn) AblateWriteAttn(li,abl_attn,P.output.jobs[0].xh,PrefillH(R),PrefillHStride(R),R,h_fp16);
  Mark(L.attn ? "qsa_oproj" : "gdn_oproj");
  PrefillMoeHalf(li, L, P, R, first, half_x);
}

void Engine::LaunchPrefillMoeCombineStep(bool half_pd, bool ablated, bool h_fp16, int R, const PrefillMoe& a,
                                         float* H, int ldh) {
#ifdef MODULAR_BUILD
  LaunchPrefillMoeCombineModular(half_pd, ablated, R, a, wts_, ablated ? nullptr : post_, ablated ? abl_y_ : H,
                                 ablated ? kHidden : ldh, ablated ? false : h_fp16);
#else
  const bool moe_override = MoeOverrideActive();
  const int blocks = (R * (kHidden / 128) + 7) / 8;
  if (ablated) {
    if (!moe_override) {
      if (half_pd) PrefillMoeCombineKernel<true, true><<<blocks, 256>>>(a, wts_, nullptr, abl_y_, kHidden);
      else PrefillMoeCombineKernel<false, true><<<blocks, 256>>>(a, wts_, nullptr, abl_y_, kHidden);
    } else {
      if (half_pd) PrefillMoeCombineDynKernel<true, true><<<blocks, 256>>>(a, wts_, nullptr, abl_y_, kHidden);
      else PrefillMoeCombineDynKernel<false, true><<<blocks, 256>>>(a, wts_, nullptr, abl_y_, kHidden);
    }
    return;
  }
  if (!moe_override) {
    if (h_fp16) {
      if (half_pd) PrefillMoeCombineKernel<true, false, true><<<blocks, 256>>>(a, wts_, post_, H, ldh);
      else PrefillMoeCombineKernel<false, false, true><<<blocks, 256>>>(a, wts_, post_, H, ldh);
    } else {
      if (half_pd) PrefillMoeCombineKernel<true><<<blocks, 256>>>(a, wts_, post_, H, ldh);
      else PrefillMoeCombineKernel<false><<<blocks, 256>>>(a, wts_, post_, H, ldh);
    }
  } else {
    if (h_fp16) {
      if (half_pd) PrefillMoeCombineDynKernel<true, false, true><<<blocks, 256>>>(a, wts_, post_, H, ldh);
      else PrefillMoeCombineDynKernel<false, false, true><<<blocks, 256>>>(a, wts_, post_, H, ldh);
    } else {
      if (half_pd) PrefillMoeCombineDynKernel<true><<<blocks, 256>>>(a, wts_, post_, H, ldh);
      else PrefillMoeCombineDynKernel<false><<<blocks, 256>>>(a, wts_, post_, H, ldh);
    }
  }
#endif
}

void Engine::PrefillMoeHalf(int li, const Layer& L, const PrefillLayer& P, int R, int first, bool half_x) {
  // The MoE half keeps the shapes and numerics of all R rows; it runs on rows [first, R) only.
  const PrefillGemmShape moe=pf_tiles_.Moe(R);
  const bool half_pd=!pf_split_ && PrefillMoeHalfOut(moe);
  const int shape_rows=R;
  const bool h_fp16=UseFp16PrefillH(shape_rows);
  float* const H=PrefillHAt(shape_rows,first);
  const int ldh=PrefillHStride(shape_rows);
  R-=first;
  const bool moe_gate_lora = loop_active_passes_ > 0 && li < kLayers && HasLoopLora(loop_pass_, li, LoopTarget::kMoeGate);
  const bool peft_moe_gate = li < kLayers && peft_lora_.HasMoeGate(li);
  const bool sh_lora =
      (loop_active_passes_ > 0 && li < kLayers && HasLoopSharedLora(loop_pass_, li)) || NeedsPeftSharedFallback(li);
  const bool router_half_only = !L.moe.is_fp8 && half_x && moe.packed && !moe_gate_lora && !peft_moe_gate && !sh_lora;
  HcRead(L.hcm,R,true,xh_,router_half_only,H,ldh,shape_rows,h_fp16); Mark("hc_mix");
  if (!NumericsExact() && L.moe.router_huff.Valid() && R <= kPackedRows) {
    const bool router_in_xh =
        crucible::PrefillRouterUsesXh(router_half_only, HcReadUsesBulkPrefill(in_prefill_, R, prefill_rows_));
    crucible::huff_bf16::LaunchBf16HuffmanGemv(
        L.moe.router_huff, router_in_xh ? static_cast<const void*>(xh_) : static_cast<const void*>(x_), kHidden,
        rlog_, kExperts + 1, nullptr, R, router_in_xh, false, kExperts + 1, kStreams, R > 4);
  } else {
    LaunchDense(L.moe.router,kExperts+1,kHidden,x_,kHidden,rlog_,kExperts+1,R,true);
  }
  if (moe_gate_lora)
    LoopLoraAddF32(x_, kHidden, rlog_, kExperts + 1, loop_pass_, li, LoopTarget::kMoeGate, R);
  if (peft_moe_gate) PeftAddF32If(li, crucible::PeftLoraTarget::kMoeGate, x_, kHidden, rlog_, kExperts + 1, R);
#ifdef MODULAR_BUILD
  LaunchPrefillMoeRouteWaveModular(rlog_,sel_moe_,wts_,R,moe_top_k_,moe_alpha_norm_); Mark("moe_router");
#else
  if (!MoeOverrideActive()) PrefillMoeRouteWaveKernel<<<(R+7)/8,256>>>(rlog_,sel_moe_,wts_,R);
  else PrefillMoeRouteWaveDynKernel<<<(R+7)/8,256>>>(rlog_,sel_moe_,wts_,R,moe_top_k_,moe_alpha_norm_ ? 1 : 0);
  Mark("moe_router");
#endif
  if (sh_lora) LoopZeroSharedWeightKernel<<<(R + 255) / 256, 256>>>(wts_, SharedFallbackW(), R, moe_top_k_);
  // prefill-rows: CRUCIBLE_ROUTE_DUMP also records the bulk launches (the MoE bench replays them).
  if (route_dump_ && li<kLayers) DumpRoutes(li,R);
#ifdef QWEN4_MODEL_TARGET
  if (L.moe.is_fp8) {
    // Mixed EXL3+FP8-MTP only enters PrefillBlock via MtpWarm with cache_only=true; fail closed if MoE runs without tiles.
    if (!fp8_pf_gu_tiles_ || !fp8_pf_dn_tiles_ || !fp8_pf_counts_) std::abort();
    auto a=pf_moe_;
    a.dispatch.rows=R;
    a.dispatch.top_k=moe_top_k_;
    a.top_k=moe_top_k_;
    if (!MoeOverrideActive()) prefill::LaunchMoeDispatch(a.dispatch);
    else prefill::LaunchMoeDispatchDyn(a.dispatch);
    const int total_routes = R * moe_top_k_;
    qwen4::Fp8MoeInverseKernel<<<(total_routes+255)/256,256>>>(a.dispatch.pairs,a.inverse,total_routes);
    const int mall_bands = crucible::ChooseFp8MoeMallBands(total_routes, kExperts);
    int* const gu_band_off = fp8_pf_counts_;
    int* const dn_band_off = fp8_pf_counts_ + (crucible::kFp8MallMaxBands + 1);
    qwen4::Fp8MoePrefillPlanBandsKernel<<<1,256>>>(
        a.dispatch.offsets,mall_bands,fp8_pf_gu_tiles_,fp8_pf_dn_tiles_,gu_band_off,dn_band_off);
    Mark("moe_route");
    float* routed_mid = a.pg;
    float* shared_g = a.pg + (size_t)total_routes * kMoeInter;
    float* shared_u = a.pu;
    float* routed_dn = a.pd;
    float* shared_dn = a.pd + (size_t)total_routes * kHidden;
    for (int b = 0; b < mall_bands; ++b) {
      qwen4::Fp8MoePrefillGateUpKernel<<<1024,256>>>(
          L.moe.d_fp8_experts,fp8_pf_gu_tiles_,gu_band_off + b + 1,a.dispatch.row_ids,x_,routed_mid,gu_band_off + b);
      qwen4::Fp8MoePrefillDownKernel<<<1024,256>>>(
          L.moe.d_fp8_experts,fp8_pf_dn_tiles_,dn_band_off + b + 1,routed_mid,routed_dn,dn_band_off + b);
    }
    Mark("moe_gateup");
    const size_t moe_wcap = pf_moe_bf16_scratch_ ? static_cast<size_t>(kHidden) * kHidden : 0;
    qwen4::LaunchBf16LinearView(L.moe.sg.bf16,L.moe.sg.huff,kMoeInter,kHidden,x_,kHidden,shared_g,kMoeInter,nullptr,R,false,false,nullptr,false,false,pf_moe_bf16_scratch_,moe_wcap,true);
    qwen4::LaunchBf16LinearView(L.moe.su.bf16,L.moe.su.huff,kMoeInter,kHidden,x_,kHidden,shared_u,kMoeInter,nullptr,R,false,false,nullptr,false,false,pf_moe_bf16_scratch_,moe_wcap,true);
    if (li < kLayers && peft_lora_.HasSharedGateUp(li)) PeftApplyFp8SharedGu(li, x_, shared_g, shared_u, R);
    qwen4::SwigluKernel<<<((size_t)R*kMoeInter+255)/256,256>>>(shared_g,shared_u,shared_g,(size_t)R*kMoeInter);
    qwen4::LaunchBf16LinearView(L.moe.sd.bf16,L.moe.sd.huff,kHidden,kMoeInter,shared_g,kMoeInter,shared_dn,kHidden,nullptr,R,false,false,nullptr,false,false,pf_moe_bf16_scratch_,moe_wcap,true);
    if (li < kLayers && peft_lora_.HasSharedDown(li)) PeftAddF32If(li, crucible::PeftLoraTarget::kShDown, shared_g, kMoeInter, shared_dn, kHidden, R);
    Mark("moe_down");
    if (const float* ab=AblMlp(li)) {
      if (!MoeOverrideActive())
        qwen4::Fp8MoeCombineKernel<true><<<dim3((kHidden+255)/256,R),256>>>(
            routed_dn,shared_dn,a.inverse,wts_,nullptr,abl_y_,kHidden,R);
      else
        qwen4::Fp8MoeCombineDynKernel<true><<<dim3((kHidden+255)/256,R),256>>>(
            routed_dn,shared_dn,a.inverse,wts_,nullptr,abl_y_,kHidden,R,moe_top_k_);
      AblateWriteMoe(li,ab,shared_dn,kHidden,H,ldh,R);
    } else {
      if (!MoeOverrideActive())
        qwen4::Fp8MoeCombineKernel<false><<<dim3((kHidden+255)/256,R),256>>>(
            routed_dn,shared_dn,a.inverse,wts_,post_,H,ldh,R);
      else
        qwen4::Fp8MoeCombineDynKernel<false><<<dim3((kHidden+255)/256,R),256>>>(
            routed_dn,shared_dn,a.inverse,wts_,post_,H,ldh,R,moe_top_k_);
    }
    Mark("moe_combine");
    return;
  }
#endif
  const bool moe_override = MoeOverrideActive();
  // K6 projections (4.05 shared expert) select the K6 kernel instantiations, K7 and K8 (h6_ng8
  // shared experts) the wide ones, K3.5 with K7/K8 the kPrefillMoeK7Half/kPrefillMoeK8Half ones, and
  // K2/K2.5 with K5/K6 the kPrefillMoeK6Low ones (PrefillWidthIssue rejects any other set before GEMM runs).
  const int kmax=PrefillMoeKmax(MoeLayerWidths(L));
  const bool k6=kmax==6;
  // prefill-moe: packed RM6 shapes with the fp16 pd run 192-row items on the
  // tile kernels (gate/up with the mid step, then down), bitwise equal to the pair or FX + Mid path and the RM6
  // down kernel. All four fast paths (PC, Tile, Pair, FxK) read precomputed dispatch.row_ids and dynamic a.top_k.
  const bool tile=PrefillMoeTileLaunch(R) && PrefillMoeTileShape(moe,half_pd,kmax);
  // Above 8 rows HcRead(hcm) leaves the fp16 copy of x_ in xh_ for the router
  // and the packed input transform.
  auto a=pf_moe_; a.dispatch.rows=R; a.dispatch.top_k=moe_top_k_; a.top_k=moe_top_k_;
  a.tile_rows=tile ? kTileRows : 16*moe.rm; a.packed=moe.packed; a.xh=xh_;
  if (R<=8) LaunchPrefillPack(x_,xh_,nullptr,R*kHidden);
  // Packed inputs: one queue kernel runs the input transform and gate/up.
  const bool fused=a.packed;
  const bool tested=PrefillMoePairKSet(k6,L.moe.sg.K,L.moe.su.K,L.moe.sd.K,L.moe.experts);
  const bool pair=!tile && fused && tested && PrefillMoePairShape(moe);
  const size_t need_slots = (size_t)R * (size_t)moe_slots_;
  if (need_slots > pf_moe_slots_ || (!tile && !pair && need_slots > pf_moe_plain_slots_)) {
    std::fprintf(stderr, "prefill MoE scratch overflow: R=%d slots=%d need=%zu (max=%zu plain=%zu)\n",
                 R, moe_slots_, need_slots, pf_moe_slots_, pf_moe_plain_slots_);
    std::abort();
  }
  if (!moe_override) prefill::LaunchMoeDispatch(a.dispatch);
  else prefill::LaunchMoeDispatchDyn(a.dispatch);
  HIP_OK(hipMemsetAsync(a.item_counts,0,2*sizeof(int),0));
#ifdef MODULAR_BUILD
  LaunchPrefillMoePlanModular(fused,a,L.moe.d_experts,L.moe.sg,L.moe.su,L.moe.sd);
#else
  // PrefillBlockScan512 requires all 16 warps (512 threads); both kernels guard e < kExperts.
  if (fused) PrefillMoeFxPlanKernel<<<1,512>>>(a,L.moe.d_experts,L.moe.sg,L.moe.su,L.moe.sd);
  else if (moe_override) PrefillMoePlanDynKernel<<<1,512>>>(a,L.moe.d_experts,L.moe.sg,L.moe.su,L.moe.sd);
  else PrefillMoePlanKernel<<<1,512>>>(a,L.moe.d_experts,L.moe.sg,L.moe.su,L.moe.sd);
#endif
  Mark("moe_route");
  // The producer/consumer kernels, bitwise equal to the tile kernels, for the KMAX
  // codes 5 and 6 (and 7/8 on Qwen4). Guard the 16-unit xg ring against tiny global top_k overrides.
  const bool pc=tile && PrefillMoePcOn(kmax) && pf_moe_slots_ >= (size_t)kPcRingUnits * 2 * kTileRows;
  if (pc) {
    LaunchPrefillMoePcEngine(kmax,a,PrefillTileFxLead()); Mark("moe_gateup");
  } else if (tile) {
    LaunchPrefillMoeTilePair(kmax,a,PrefillTileFxLead()); Mark("moe_gateup");
  } else if (pair) {
    LaunchPrefillMoePair(moe.rm,a,k6); Mark("moe_gateup");
  } else if (fused) {
    LaunchPrefillMoeFxK(moe.rm,a,kmax); Mark("moe_gateup");
  } else {
#ifdef MODULAR_BUILD
    LaunchPrefillMoeInputModular(a.packed,R,a);
#else
    if (!moe_override) {
      if (a.packed) PrefillMoeInputPackedKernel<<<dim3(2*(kHidden/128),(R*kSlots+15)/16),256>>>(a);
      else PrefillMoeInputKernel<<<(R*kSlots*(2*(kHidden/128))+7)/8,256>>>(a);
    } else {
      if (a.packed) PrefillMoeInputPackedDynKernel<<<dim3((R*moe_slots_+15)/16,2*(kHidden/128)),256>>>(a);
      else PrefillMoeInputDynKernel<<<(R*moe_slots_*(2*(kHidden/128))+7)/8,256>>>(a);
    }
#endif
    Mark("moe_xform");
    LaunchPrefillMoeGemmK(moe,a.g_gu,a.i_gu,a.item_counts,kmax); Mark("moe_gateup");
  }
#ifdef MODULAR_BUILD
  if (!pair && !tile) { LaunchPrefillMoeMidModular(R,a); Mark("moe_mid"); }
#else
  if (!pair && !tile) {
    if (!moe_override) PrefillMoeMidKernel<<<(R*kSlots*(kMoeInter/128)+7)/8,256>>>(a);
    else PrefillMoeMidDynKernel<<<(R*moe_slots_*(kMoeInter/128)+7)/8,256>>>(a);
    Mark("moe_mid");
  }
#endif
  if (pc) LaunchPrefillMoePcDownEngine(kmax,a.g_down,a.i_down,a.item_counts+1);
  else if (tile) LaunchPrefillMoeTileDown(kmax,a.g_down,a.i_down,a.item_counts+1);
  else LaunchPrefillMoeGemmK(moe,a.g_down,a.i_down,a.item_counts+1,kmax,half_pd);
  Mark("moe_down");
  const bool peft_sh_fast = !sh_lora && li < kLayers && PeftUsesSharedFastPath(li);
  if (const float* ab=AblMlp(li)) {
    const bool ab_ext = AblMoeExt(li);
    LaunchPrefillMoeCombineStep(half_pd, true, h_fp16, R, a, H, ldh);
    if (sh_lora) RunSharedExpertFallbackPrefill(li, P, R, abl_y_, kHidden, false, first == 0, ab_ext ? abl_ys_ : nullptr);
    else {
#ifdef QWEN4_ABLATE_EXT_WRITE
      if (ab_ext) LaunchPrefillMoeSharedY(half_pd,a,abl_ys_,R);
#endif
      if (peft_sh_fast) PeftApplySharedDownFastPrefill(li, a, H, ldh, h_fp16, true, ab_ext, R);
    }
    AblateWriteMoe(li,ab,abl_ys_,kHidden,H,ldh,R,h_fp16);
  } else {
    if (const auto* sh_fused = PeftPrefillShDownFusedDev(li, sh_lora, peft_sh_fast, R)) {
      LaunchPrefillMoeCombineLoraStep(half_pd, false, h_fp16, R, a, H, ldh, *sh_fused);
    } else {
      LaunchPrefillMoeCombineStep(half_pd, false, h_fp16, R, a, H, ldh);
      if (sh_lora) RunSharedExpertFallbackPrefill(li, P, R, H, ldh, true, first == 0);
      else if (peft_sh_fast) PeftApplySharedDownFastPrefill(li, a, H, ldh, h_fp16, false, false, R);
    }
  }
  Mark("moe_combine");
}

// x4-tail: the spec of SetPrefillJoin for this call. The retained ledger gets the
// window start of the plan without joins (the snapshot holds it), and the cut copies arm for PrefillBlock. Runs
// after retained.Forward, before any kernel. Host code only.
void Engine::BeginPrefillJoin(int R, int pos0) {
  pf_cut_={}; pf_cut_done_.clear();
  if (!std::exchange(pf_join_set_,false)) return;
  crucible::PrefillJoinSpec join=std::exchange(pf_join_,{});
  std::vector<std::pair<const void*,size_t>> spans;
  for (const auto& span : sequence_->FixedSpans()) spans.emplace_back(span.pointer,span.bytes);
  for (const auto& [layer,cache] : sequence_->qc)
    if (layer!=kLayers && cache.raw_slots)
      spans.emplace_back(cache.ik_raw,size_t(cache.raw_slots)*kQsaRawDim*sizeof(float));
  // a cut off the 128-position pool grid copies the pool block that holds it
  // (SlotCheckpointIO::Spans, PrefillCutPool).
  const size_t at=size_t(pos0)+size_t(std::max(join.cut,0));
  if (join.cut && at%128)
    for (const auto& [layer,cache] : sequence_->qc)
      if (layer!=kLayers && cache.ik_pool)  // null with paged KV: the pages hold the pool blocks
        spans.emplace_back(QsaPoolTilePtr(cache.ik_pool, at/128, cache.pool_bf16), QsaPoolTileBytes(cache.pool_bf16));
  if (!crucible::PrefillJoinValid(join,R,prefill_rows_,spans,NumericsExact()) || (join.pre && join.start!=size_t(pos0))) {
    std::fprintf(stderr,"prefill join plan fault (x4-tail): rows %d, ledger %d, cut %d, %zu copies\n",R,join.ledger,
                 join.cut,join.copies.size());
    std::abort();
  }
  if (join.ledger) {
    const size_t end=size_t(pos0)+size_t(R);
    if (!crucible::RetainedPrefix::FromFields({end,end,size_t(pos0+join.ledger),0},sequence_->retained)) std::abort();
  }
  if (!join.cut) return;
  pf_cut_done_.assign(join.copies.size(),0);
  pf_cut_=std::move(join);
  // Looped extra pass state layers not visited by this request's pass count stay unchanged across prefill;
  // copy their cut spans immediately so every cut copy runs once.
  if (!loop_extra_layers_.empty()) {
    std::vector<const void*> skipped;
    for (const auto& [state_id, is_qsa] : loop_extra_layers_) {
      const int pass = 1 + (state_id - crucible::kLoopStateBase) / loop_cfg_.CoreLen();
      if (pass < loop_active_passes_) continue;
      if (is_qsa) {
        if (!sequence_->qc.contains(state_id)) continue;
        skipped.push_back(sequence_->qc.at(state_id).ik_raw);
        if (const void* pool = PrefillCutPool(state_id, pos0)) skipped.push_back(pool);
      } else {
        if (!sequence_->gstate.contains(state_id)) continue;
        skipped.push_back(sequence_->gstate.at(state_id));
        skipped.push_back(sequence_->ghist.at(state_id));
        skipped.push_back(sequence_->gpend.at(state_id));
      }
    }
    for (const void* src : skipped) {
      for (size_t i = 0; i < pf_cut_.copies.size(); ++i) {
        const auto& copy = pf_cut_.copies[i];
        if (copy.source != src || pf_cut_done_[i]) continue;
        HIP_OK(hipMemcpyAsync(copy.target, copy.source, copy.bytes, hipMemcpyDeviceToDevice, 0));
        pf_cut_done_[i] = 1;
      }
    }
  }
}

// x4-tail: after the core part that ends at row `end` of the launch, the copies of `sources` (when the cut is there).
// The null stream keeps them in order with the kernels: each copy reads its span as the part left it.
void Engine::PrefillCutAfter(int end, std::initializer_list<const void*> sources) {
  if (!pf_cut_.cut || end!=pf_cut_.cut) return;
  for (const void* source : sources)
    for (size_t i=0; i<pf_cut_.copies.size(); ++i) {
      const auto& copy=pf_cut_.copies[i];
      if (copy.source!=source) continue;
      if (pf_cut_done_[i]) std::abort();
      HIP_OK(hipMemcpyAsync(copy.target,copy.source,copy.bytes,hipMemcpyDeviceToDevice,0));
      pf_cut_done_[i]=1;
    }
}

// the QSA pool block that holds the cut, when the cut is off the 128-position grid (else nullptr).
// The part or piece that ends at the cut leaves it as a slot checkpoint at the cut holds it; later rows write it.
const void* Engine::PrefillCutPool(int li, int pos0) const {
  static_assert(crucible::kQsaSelectBlockSteps[0]==kSelBlocks && crucible::kQsaSelectBlockSteps[1]==kQsaCandidates &&
                crucible::kQsaSelectBlockSteps[2]==1024*32 && crucible::kQsaSelectBlockSteps[3]==kQsaTopMaxBlocks,
                "PrefillPreCutValid keeps the QSA top-k steps of qsa_long.h");
  const size_t at=size_t(pos0)+size_t(pf_cut_.cut);
  if (!pf_cut_.cut || at%128==0) return nullptr;
  const auto& cache = sequence_->qc.at(li);
  if (!cache.ik_pool) return nullptr;  // paged KV
  return QsaPoolTilePtr(cache.ik_pool, at/128, cache.pool_bf16);
}

// x4-tail: the PLE ring at the cut holds rows cut-16..cut-1 of this launch (the cut is at least one core part in).
// The ring kernel of LaunchPrefillPle runs again with the cut buffer as its ring and the cut as its rows, while
// pf_plenv_ still holds the launch's fp16 values.
void Engine::PrefillCutPle(int pos0) {
  if (!pf_cut_.cut) return;
  if (!batch_streams_.empty() || VerificationSpansActive()) std::abort();
  for (size_t i=0; i<pf_cut_.copies.size(); ++i) {
    const auto& copy=pf_cut_.copies[i];
    if (copy.source!=sequence_->ple_ring) continue;
    if (pf_cut_done_[i]) std::abort();
    PleArgs a{kv_,m_.ple.nk1,m_.ple.nq1,m_.ple.nc1,m_.ple.conv,static_cast<float*>(copy.target),nullptr,pos0,
              pf_cut_.cut,0};
    LaunchPrefillPleRing(a,pf_plenv_,16);
    HIP_OK(hipGetLastError());
    pf_cut_done_[i]=1;
  }
}

std::vector<int> Engine::Prefill(const int* tokens, int R, const std::string& dump, bool predict,
                                 const PrefillBetween* between, int keep) {
  const bool pass_ablated = abl_y_ != nullptr && (!abl_request_ || StreamAblated(ActiveStream()));
  const bool h_fp16 = CanUseFp16PrefillH(R, pass_ablated);
  InPrefillScope prefill_scope(in_prefill_, true, pf_pass_h_fp16_, h_fp16);
  SettlePleSide();
  EnsureGdnFp32(*sequence_);
  if (!ContextRowsFit((int)Length(),R,sequence_->EffectiveCapacity(ActivePassLoop()),pf_room_rows_)) std::abort();
  CheckRopeRows(sequence_->hist.size(),R,sequence_->rope_mode);
  if (!ValidTokenIds(std::span<const int>(tokens,R),kVocab)) std::abort();
  // Prefill commits every row, so the retained ledger advances like Forward(R,0,R).
  const std::string state_error=sequence_->retained.Forward(R,0,R);
  if (!state_error.empty()) {
    std::fprintf(stderr,"prefill state error: %s; use Reset() to start a new sequence\n",state_error.c_str());
    std::exit(1);
  }
  const int pos0=sequence_->hist.size();
  LoopPassScope loop_scope(loop_active_passes_, loop_pass_, ActivePassLoop());
  BeginPrefillJoin(R,pos0);
  sequence_->hist.insert(sequence_->hist.end(),tokens,tokens+R);
  const auto& plans=PrefillPlansFor(R,h_fp16);
  // Arm PassWait after PrefillPlansFor so plan-cache eviction (FreePrefillPlans -> Sleep) cannot clear pending_.
  pass_wait_.Begin(R >= crucible::runtime::kLongPassMinRows);
  if (!pf_host_tokens_) pf_host_tokens_=std::make_unique<PinnedInputBuffer<int,kMaxPrefillLaunchRows>>();
  if (!pf_host_rows_) pf_host_rows_=std::make_unique<PinnedInputBuffer<int64_t,kMaxPrefillLaunchRows*16>>();
  pf_host_tokens_->CopyTo(tok_,tokens,R);
  pf_host_rows_->FillTo(rows_,R*16,[&](int64_t* rows) { PleRows(pos0,R,rows); });
  PleRowsUploaded(pf_host_rows_->data(),R*16);
  float* const bulk_H=PrefillH(R);
  const int ldh=PrefillHStride(R);
  if (between && (!InterleaveAllowed(R,kMaxRows,bulk_H!=H_) || loop_active_passes_ > 0)) between=nullptr;
#ifdef QWEN4_MODEL_TARGET
  const int draft_slot = dflash2_ ? ActiveStream() : 0;
  const int draft_skip = dflash2_ ? dflash2_->PromptSkip(draft_slot, pos0, R) : R;
#endif
  Mark("start");
  if (h_fp16) EmbedFp16Kernel<<<dim3(kHidden/256,R),256>>>(m_.embed,tok_,PrefillHFp16(R),ldh);
  else EmbedKernel<<<dim3(kHidden/256,R),256>>>(m_.embed,tok_,bulk_H,ldh);
  OverlayImages(*sequence_,pos0,R,bulk_H,ldh,h_fp16);
  Mark("embed"); Dump(dump,0,R,bulk_H,ldh,h_fp16);
  const bool prune=PrefillPrunes(R,predict,keep,dump);
  const int first=prune ? 0 : PrefillFirstRow(R,predict,keep,dump);
#ifdef QWEN4_MODEL_TARGET
  prefill_draft_skip_ = draft_skip;
#endif
  RunActiveTrunk(R, bulk_H, ldh,
                 [&](int) { Ple(R,pos0,bulk_H,ldh,h_fp16); PrefillCutPle(pos0); Mark("ple"); },
                 [&](int l) {
                   if (between && between->abort && *between->abort) return;
                   const bool last=l==kLayers-1 && loop_pass_==0;
                   PrefillBlock(l,m_.L[l],plans.layers[l],R,pos0,prune && last,last ? first : 0);
                 },
                 [&](int l) {
                   if (between && between->abort && *between->abort) return;
                   Dump(dump,l+1,R,bulk_H,ldh,h_fp16);
                   if (between && InterleaveAfterLayer(l,between->every,kLayers)) {
                     // Sleep until the queued prefill layers finish, run decode without sleep, then restore.
                     const crucible::runtime::PassWait<crucible::runtime::StreamEvent>::Pause wait_pause(pass_wait_);
                     // The decode pass selects its own streams and profile scope; the chunk continues on this sequence.
                     SequenceState* const prefilling=sequence_;
                     const std::string scope=profile_scope_;
                     const int saved_active = loop_active_passes_, saved_pass = loop_pass_;
                     between->run();
                     sequence_=prefilling; profile_scope_=scope;
                     loop_active_passes_ = saved_active; loop_pass_ = saved_pass;
                   }
                 });
#ifdef QWEN4_MODEL_TARGET
  prefill_draft_skip_ = 0;
#endif
  if (between && between->abort && *between->abort) {
    pf_cut_={}; pf_cut_done_.clear();
    SleepForDevice(); Collect(); HIP_OK(hipDeviceSynchronize()); FinishPleGather();
    return {};
  }
  // x4-tail: every cut copy ran once (a source that no part reached is a plan fault).
  for (const char done : pf_cut_done_) if (!done) std::abort();
  pf_cut_={}; pf_cut_done_.clear();
  // The stacks stay in bulk_H: the head reads its row there, and readers copy rows with CopyPrefillStacks (T2).
  last_prefill_rows_=R;
  last_prefill_h_fp16_=h_fp16;
#ifdef QWEN4_MODEL_TARGET
  if (draft_skip < R) dflash2_->CommitContext(draft_slot, pos0 + draft_skip, R - draft_skip, 0, true);
#endif
  if (!predict) { SleepForDevice(); Collect(); HIP_OK(hipDeviceSynchronize()); FinishPleGather(); CheckChunk(pos0,R,false); return {}; }
  float* last_row_ptr = bulk_H + (size_t)(R - 1) * ldh;
  if (h_fp16) {
    Fp16RowsToFp32Kernel<<<dim3(kWide / 1024, 1), 256>>>(PrefillHFp16(R, R - 1), ldh, H_, kWide, 1);
    last_row_ptr = H_;
  }
  HcReadR<1>(m_.final_hc,false,R-1,last_row_ptr);
  if (R>1) HIP_OK(hipMemcpyAsync(x_,x_+(size_t)(R-1)*kHidden,kHidden*sizeof(float),hipMemcpyDeviceToDevice,0));
  Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
  if (m_.head.IsBf16())
    qwen4::LaunchBf16LinearView(m_.head.bf16,m_.head.huff,kVocab,kHidden,x_,kHidden,logits_,kVocab,nullptr,1,false,false);
  else
#endif
  RunGroup(pf_head_,true,true);
  if (const auto* lm_lora = peft_lora_.Find(-1, crucible::PeftLoraTarget::kLmHead))
    crucible::LaunchPeftLoraAddF32(*lm_lora, x_, kHidden, logits_, kVocab, peft_lora_.Mid(), 1,
                                   crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0, NumericsExact());
  LaunchHeadArgmax(logits_, 1, ids_, partial_, confidence_ ? confidence_->Begin(1) : nullptr);
  Mark("head"); SleepForDevice(); Collect();
  CheckChunk(pos0,R,true);
  int result; HIP_OK(hipMemcpy(&result,ids_,sizeof(int),hipMemcpyDeviceToHost));
  FinishPleGather();
#if CRUCIBLE_DEBUG_NONFINITE & 1
  RequireNoNonfiniteSites();
#endif
  sampling::RequireFiniteHeadIds(std::span(&result,1));
  return {result};
}

void Engine::PleBatch(const std::vector<PrefillSpan>& spans, const std::vector<int>& offsets,
                      const std::vector<int>& pos0s, int R, float* H, int ldh) {
#ifdef QWEN4_MODEL_TARGET
  if (m_.ple.is_fp8) {
    if (m_.ple.host)
      qwen4::PleFp8GatherKernel<true><<<dim3(kPleHeads, R), kPleRowDim>>>(
          reinterpret_cast<const uint8_t*>(GatherPle(R)), rows_, m_.ple.fp8_scale, eple_);
    else
      qwen4::PleFp8GatherKernel<false><<<dim3(kPleHeads, R), kPleRowDim>>>(
          m_.ple.fp8_table, rows_, m_.ple.fp8_scale, eple_);
  } else if (m_.ple.bf16 && !m_.ple.host) {
    qwen4::PleBf16ResidentGatherKernel<<<dim3(kPleHeads, R), kPleRowDim>>>(m_.ple.bf16_table, rows_, eple_);
  } else
#endif
  if (m_.ple.bf16) PleBf16GatherKernel<<<dim3(kPleHeads, R), kPleRowDim>>>(GatherPle(R), eple_);
  else if (m_.ple.K == 4) LaunchPleGather<4>(R);
  else if (m_.ple.K == 5) LaunchPleGather<5>(R);
  else if (m_.ple.K == 8) LaunchPleGather<8>(R);
  else LaunchPleGather<6>(R);
  if (uma_ple_active_) {
    uma_ple_ring_->RecordConsumed(uma_ple_slot_, 0);
    uma_ple_active_ = false;
  }
  LaunchDense(m_.ple.kv, kPleKvWidth, kHidden, eple_, kHidden, kv_, kPleKvWidth, R);
  const bool h_fp16 = UseFp16PrefillH(R);
  for (size_t i = 0; i < spans.size(); ++i) {
    SelectStream(spans[i].stream);
    PleArgs a{kv_ + (size_t)offsets[i] * kPleKvWidth, m_.ple.nk1, m_.ple.nq1, m_.ple.nc1, m_.ple.conv,
              sequence_->ple_ring, PrefillHAt(R, offsets[i]), pos0s[i], spans[i].rows, ldh};
    LaunchPrefillPle(a, pf_plenv_, pf_plegate_, h_fp16);
  }
}

void Engine::PrefillBlockBatch(int li, const Layer& L, const PrefillLayer& P, const std::vector<PrefillSpan>& spans,
                               const std::vector<int>& offsets, const std::vector<int>& pos0s, int R,
                               bool all_ablated) {
  const int sli = StateLayer(li);
  abl_now_ = (all_ablated && li < kLayers) ? AblPassRows{true, 0} : AblPassRows{};
  const float* const abl_attn = AblAttn(li);
  const bool half_x = true;
  const bool h_fp16 = UseFp16PrefillH(R);
  HcRead(L.hca, R, true, pf_x_, true, PrefillH(R), PrefillHStride(R), 0, h_fp16);
  Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
  if (li > 0 && li < kLayers && dflash2_ && qwen4::DFlashAuxSlot(li - 1) >= 0) {
    dflash2_->CaptureMixed(li - 1, pf_x_, R, true, true);
  }
#endif
  const auto lin = [&](const char* n) { Mark(n); };
  const bool bf16_attn = L.attn ? L.qsa.q.IsBf16() : L.gdn.qkv.IsBf16();
#ifdef QWEN4_MODEL_TARGET
  if (bf16_attn) {
    uint16_t* const wtmp = reinterpret_cast<uint16_t*>(pf_wcopy_);
    if (L.attn) {
      qwen4::LaunchBf16LinearView(L.qsa.q.bf16, L.qsa.q.huff, kQsaQWidth, kHidden, pf_x_, kHidden, q_, kQsaQWidth, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
      qwen4::LaunchBf16LinearView(L.qsa.k.bf16, L.qsa.k.huff, kQsaKvWidth, kHidden, pf_x_, kHidden, k_, kQsaKvWidth, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
      qwen4::LaunchBf16LinearView(L.qsa.v.bf16, L.qsa.v.huff, kQsaKvWidth, kHidden, pf_x_, kHidden, v_, kQsaKvWidth, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
      qwen4::LaunchBf16LinearView(L.qsa.idx.bf16, L.qsa.idx.huff, kQsaIdxWidth, kHidden, pf_x_, kHidden, idx_, kQsaIdxWidth, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
    } else {
      qwen4::LaunchBf16LinearView(L.gdn.qkv.bf16, L.gdn.qkv.huff, kGdnQkvWidth, kHidden, pf_x_, kHidden, qkv_, kGdnQkvWidth, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
      qwen4::LaunchBf16LinearView(L.gdn.z.bf16, L.gdn.z.huff, kGdnValueWidth, kHidden, pf_x_, kHidden, z_, kGdnValueWidth, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
    }
  } else
#endif
  // gdn_epi is disabled in multi-slot prefill so GDN depthwise conv never crosses span boundaries (bit-exact).
  P.input.Run(true, true, lin, false, pf_x_);
  PeftApplyPrefillAttnIn(li, L.attn, true, false, R);
  Mark(L.attn ? "qsa_proj" : "gdn_proj");
  const bool direct = P.output.repack && !pf_gdn_micro_ && !(abl_attn && AblAttnIn(li));
  __half* const out = direct ? P.output.repack : P.output.jobs[0].xh;
  const crucible::PeftLoraDev* const peft_out_fused =
      PeftPrefillAttnOutFusedDev(li, L.attn, bf16_attn, abl_attn != nullptr, false, 0, P.output);
  if (L.attn) {
    const auto mark = [&](const char* n) { Mark(n); };
    for (size_t i = 0; i < spans.size(); ++i) {
      SelectStream(spans[i].stream);
      const int o = offsets[i], n = spans[i].rows;
      auto a = QArgs(L.qsa, sequence_->qc.at(sli), direct ? out : out + (size_t)o * kQsaOutWidth, n, pos0s[i], *sequence_);
      if (direct) { a.pack_rows = R; a.pack_off = o; }
      a.q += (size_t)o * kQsaQWidth;
      a.k += (size_t)o * kQsaKvWidth;
      a.v += (size_t)o * kQsaKvWidth;
      a.idx += (size_t)o * kQsaIdxWidth;
      const auto mode = prefill::QsaUnionModeFor(a.pos0 + n, NumericsExact(), pf_split_, pf_exact_resume_);
      const prefill::QsaPrefill qp{a, pf_context_, pf_qhi_, pf_qlo_, pf_qsa_select_, mode == prefill::QsaUnionMode::AllowEight};
      if (pf_qsa_union_.list && mode != prefill::QsaUnionMode::PerRow)
        prefill::LaunchQsaPrefillUnion(qp, pf_qsa_union_, mark, nullptr, 0);
      else prefill::LaunchQsaPrefill(qp, mark, nullptr, 0);
    }
    Mark("qsa_gate");
  } else {
    LaunchDenseHalf(L.gdn.ab, 2 * kGdnHeads, pf_x_, pf_ab_, 2 * kGdnHeads, R);
    PeftApplyPrefillGdnAb(li, true, R);
    Mark("gdn_ab");
    const bool use_wy_wmma =
        !NumericsExact() && !pf_gdn_micro_ && !prefill::GdnEager() && pf_gdn_prog_ && prefill::GdnWyWmmaFits();
    const bool lazy = !use_wy_wmma && !pf_gdn_micro_ && !prefill::GdnEager() && pf_gdn_.anchor > 0;
    for (size_t i = 0; i < spans.size(); ++i) {
      SelectStream(spans[i].stream);
      const int o = offsets[i], n = spans[i].rows, p0 = pos0s[i];
      if (!lazy && sequence_->gdn_lazy) prefill::LaunchGdnMaterialize({sequence_->gstate.at(sli)});
      if (lazy && (p0 + n) % pf_gdn_.anchor) sequence_->gdn_lazy = true;
      auto a = pf_gdn_;
      a.input = {qkv_ + (size_t)o * kGdnQkvWidth, z_ + (size_t)o * kGdnValueWidth, nullptr, L.gdn.ab, L.gdn.conv,
                 L.gdn.A_log, L.gdn.dt_bias, L.gdn.gamma, sequence_->ghist.at(sli), sequence_->gstate.at(sli),
                 L.gdn.out.suh, direct ? out : out + (size_t)o * kGdnValueWidth, sequence_->gpend.at(sli), p0, n, 0, n};
      if (direct) { a.input.pack_rows = R; a.input.pack_off = o; }
      a.ab_logits = pf_ab_ + (size_t)o * (2 * kGdnHeads);
      a.chunks = (n + 63) / 64;
      if (pf_gdn_micro_) prefill::LaunchGdnMicro(a, pf_y_);
      else if (use_wy_wmma) {
        a.anchor = 0;
        a.qk_fp16 = true;
        prefill::LaunchGdnWyWmma(a, pf_gdn_prog_, ++pf_gdn_gen_ ? pf_gdn_gen_ : ++pf_gdn_gen_, nullptr, 0);
      } else if (pf_gdn_prog_) prefill::LaunchGdnScanGate(a, pf_gdn_prog_, ++pf_gdn_gen_ ? pf_gdn_gen_ : ++pf_gdn_gen_, nullptr, 0);
      else prefill::LaunchGdnLanes(a, nullptr, true, 0);
    }
    Mark("gdn_core");
  }
  if (peft_out_fused) {
    PeftRunPrefillAttnOutFused(*peft_out_fused, P.output, out, L.attn ? kQsaOutWidth : kGdnValueWidth, direct, R,
                               false, lin);
  } else {
#ifdef QWEN4_MODEL_TARGET
    if (bf16_attn) {
      const Lin& olin = L.attn ? L.qsa.o : L.gdn.out;
      uint16_t* const wtmp = reinterpret_cast<uint16_t*>(pf_wcopy_);
      if (abl_attn)
        qwen4::LaunchBf16LinearView(olin.bf16, olin.huff, kHidden, olin.I, out, olin.I, abl_y_, kHidden, nullptr, R, true, false, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
      else
        qwen4::LaunchBf16LinearView(olin.bf16, olin.huff, kHidden, olin.I, out, olin.I, PrefillH(R), PrefillHStride(R), post_, R, true, true, nullptr, false, false, wtmp, pf_wcopy_cap_, true);
    } else
#endif
    (abl_attn && abl_request_ ? P.output_abl : P.output).Run(false, true, lin, direct);
    PeftApplyPrefillAttnOut(li, L.attn, out, direct, abl_attn != nullptr, h_fp16, R, 0);
  }
  if (abl_attn) AblateWriteAttn(li, abl_attn, P.output.jobs[0].xh, PrefillH(R), PrefillHStride(R), R, h_fp16);
  Mark(L.attn ? "qsa_oproj" : "gdn_oproj");
  PrefillMoeHalf(li, L, P, R, 0, half_x);
}

std::vector<int> Engine::PrefillBatch(const std::vector<PrefillSpan>& spans) {
  if (!CanPrefillBatch() || spans.size() < 2 || spans.size() > size_t(kPackedRows)) std::abort();
  SettlePleSide();
  std::vector<int> offsets(spans.size()), pos0s(spans.size());
  int R = 0;
  for (size_t i = 0; i < spans.size(); ++i) {
    if (spans[i].rows <= kMaxRows || spans[i].rows > std::min(prefill_rows_, kPrefillCoreRows)) std::abort();
    offsets[i] = R;
    R += spans[i].rows;
  }
  // Allow packing up to min(pf_launch_rows_, PhaseMoePrefillRows(moe_top_k_)) so both stock and -prime stay in-bounds.
  const int max_rows = std::min(pf_launch_rows_, PhaseMoePrefillRows(moe_top_k_));
  if (R > max_rows) std::abort();
  const bool all_ablated = abl_y_ != nullptr && (!abl_request_ || StreamAblated(spans[0].stream));
  for (size_t i = 0; i < spans.size(); ++i) {
    SelectStream(spans[i].stream);
    const bool span_ablated = abl_y_ != nullptr && (!abl_request_ || StreamAblated(spans[i].stream));
    if (ActivePassLoop() > 0 || span_ablated != all_ablated) std::abort();
    EnsureGdnFp32(*sequence_);
    if (!ContextRowsFit((int)Length(), spans[i].rows, sequence_->EffectiveCapacity(0), pf_room_rows_)) std::abort();
    CheckRopeRows(sequence_->hist.size(), spans[i].rows, sequence_->rope_mode);
    if (!ValidTokenIds(std::span<const int>(spans[i].tokens, spans[i].rows), kVocab)) std::abort();
    const std::string state_error = sequence_->retained.Forward(spans[i].rows, 0, spans[i].rows);
    if (!state_error.empty()) {
      std::fprintf(stderr, "prefill_batch state error: %s; use Reset() to start a new sequence\n", state_error.c_str());
      std::exit(1);
    }
    pos0s[i] = int(sequence_->hist.size());
    sequence_->hist.insert(sequence_->hist.end(), spans[i].tokens, spans[i].tokens + spans[i].rows);
  }
  const bool h_fp16 = CanUseFp16PrefillH(R, all_ablated);
  InPrefillScope prefill_scope(in_prefill_, true, pf_pass_h_fp16_, h_fp16);
  const auto& plans = PrefillPlansFor(R, h_fp16);
  pass_wait_.Begin(R >= crucible::runtime::kLongPassMinRows);
  if (!pf_host_tokens_) pf_host_tokens_ = std::make_unique<PinnedInputBuffer<int, kMaxPrefillLaunchRows>>();
  if (!pf_host_rows_) pf_host_rows_ = std::make_unique<PinnedInputBuffer<int64_t, kMaxPrefillLaunchRows * 16>>();
  std::vector<int> flat_tokens(static_cast<size_t>(R));
  for (size_t i = 0; i < spans.size(); ++i)
    std::copy_n(spans[i].tokens, spans[i].rows, flat_tokens.data() + offsets[i]);
  pf_host_tokens_->CopyTo(tok_, flat_tokens.data(), R);
  pf_host_rows_->FillTo(rows_, R * 16, [&](int64_t* rows) {
    for (size_t i = 0; i < spans.size(); ++i) {
      SelectStream(spans[i].stream);
      PleRows(pos0s[i], spans[i].rows, rows + (size_t)offsets[i] * 16);
    }
  });
  PleRowsUploaded(pf_host_rows_->data(), R * 16);
  float* const bulk_H = PrefillH(R);
  const int ldh = PrefillHStride(R);
  Mark("start");
  if (h_fp16) EmbedFp16Kernel<<<dim3(kHidden / 256, R), 256>>>(m_.embed, tok_, PrefillHFp16(R), ldh);
  else EmbedKernel<<<dim3(kHidden / 256, R), 256>>>(m_.embed, tok_, bulk_H, ldh);
  Mark("embed");
  loop_pass_ = 0;
  RunTrunk([&](int) { PleBatch(spans, offsets, pos0s, R, bulk_H, ldh); Mark("ple"); },
           [&](int l) { PrefillBlockBatch(l, m_.L[l], plans.layers[l], spans, offsets, pos0s, R, all_ablated); },
           [&]([[maybe_unused]] int l) {});
#ifdef QWEN4_MODEL_TARGET
  if (dflash2_) {
    for (size_t i = 0; i < spans.size(); ++i) {
      const auto& sp = spans[i];
      const int skip = dflash2_->PromptSkip(sp.stream, pos0s[i], sp.rows);
      dflash2_->CommitContext(sp.stream, pos0s[i] + skip, sp.rows - skip, offsets[i] + skip, true);
    }
  }
#endif
  last_prefill_rows_ = R;
  last_prefill_h_fp16_ = h_fp16;
  // Run final head from last span down to 0 so logits_[0..kVocab) stays intact when copied to slot i > 0.
  bool any_predict = false;
  auto* scores = confidence_ ? confidence_->BeginPrefill(int(spans.size())) : nullptr;
  for (int i = int(spans.size()) - 1; i >= 0; --i) {
    if (!spans[i].predict) continue;
    any_predict = true;
    const int last_row = offsets[i] + spans[i].rows - 1;
    float* row_ptr = bulk_H + (size_t)last_row * ldh;
    if (h_fp16) {
      Fp16RowsToFp32Kernel<<<dim3(kWide / 1024, 1), 256>>>(PrefillHFp16(R, last_row), ldh, H_, kWide, 1);
      row_ptr = H_;
    }
    HcReadR<1>(m_.final_hc, false, last_row, row_ptr);
    if (last_row > 0)
      HIP_OK(hipMemcpyAsync(x_, x_ + (size_t)last_row * kHidden, kHidden * sizeof(float), hipMemcpyDeviceToDevice, 0));
#ifdef QWEN4_MODEL_TARGET
    if (m_.head.IsBf16())
      qwen4::LaunchBf16LinearView(m_.head.bf16, m_.head.huff, kVocab, kHidden, x_, kHidden, logits_, kVocab, nullptr, 1, false, false);
    else
#endif
    RunGroup(pf_head_, true, true);
    if (const auto* lm_lora = peft_lora_.Find(-1, crucible::PeftLoraTarget::kLmHead))
      crucible::LaunchPeftLoraAddF32(*lm_lora, x_, kHidden, logits_, kVocab, peft_lora_.Mid(), 1,
                                     crucible::PeftLoraEpilogue::kAddF32, nullptr, nullptr, 1, 0, 0, NumericsExact());
    LaunchHeadArgmax(logits_, 1, ids_ + i, partial_, scores ? scores + i : nullptr);
    if (i > 0)
      HIP_OK(hipMemcpyAsync(logits_ + (size_t)i * kVocab, logits_, kVocab * sizeof(float), hipMemcpyDeviceToDevice, 0));
  }
  Mark("head");
  SleepForDevice();
  Collect();
  HIP_OK(hipDeviceSynchronize());
  std::vector<int> results(spans.size(), -1);
  if (any_predict) {
    std::vector<int> dev_ids(spans.size(), -1);
    HIP_OK(hipMemcpy(dev_ids.data(), ids_, spans.size() * sizeof(int), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < spans.size(); ++i)
      if (spans[i].predict) results[i] = dev_ids[i];
  }
  FinishPleGather();
#if CRUCIBLE_DEBUG_NONFINITE & 1
  RequireNoNonfiniteSites();
#endif
  for (size_t i = 0; i < spans.size(); ++i)
    if (spans[i].predict) sampling::RequireFiniteHeadIds(std::span<const int>(&results[i], 1));
  SelectStream(spans.back().stream);
  return results;
}

// The plans of the bulk MTP warm-up for R rows, or null when a weight has no prefill GEMM (EXL3 K3..6) or a job does
// not fit the shared workspaces: the 8-row path then runs.
const Engine::MtpPrefillPlan* Engine::MtpPrefillPlanFor(int R) {
  const auto it=mtp_prefill_plans_.find(R);
  if (it!=mtp_prefill_plans_.end()) return it->second.get();
  // Keep the full chunk and one other row count; plans own device arrays that queued kernels may read.
  if (mtp_prefill_plans_.size()>=2) {
    pass_wait_.Sleep();
    HIP_OK(hipDeviceSynchronize());
    for (auto i=mtp_prefill_plans_.begin(); i!=mtp_prefill_plans_.end();)
      if (i->first!=prefill_rows_) {
        if (i->second) {
          for (auto& g : i->second->fuse) g.Free();
          i->second->layer.input.Free();
        }
        i=mtp_prefill_plans_.erase(i);
      } else ++i;
  }
  const auto& mtp=m_.mtp;
  const auto& qsa=mtp.L.qsa;
  for (const Lin* lin : {&mtp.fe,&mtp.fh,&qsa.k,&qsa.v,&qsa.idx})
    if (!lin->IsBf16() && !PrefillWidthSupported(lin->K)) {
      mtp_prefill_plans_[R] = nullptr;
      return nullptr;
    }
  // E (eple_), N (qkv_), fc_embedding (z_) and fc_hidden (kv_): attention scratch that the cache-only MTP block
  // never reads. Each holds R rows of its width (AllocateStageArena).
  std::vector<LinJob> jobs;
  std::vector<int> front;
  if (!mtp.fe.IsBf16()) {
    jobs.push_back(Job(mtp.fe,eple_,kHidden,z_,kHidden,kEpiStore,nullptr,R));
    front.push_back(mtp.fe.front_s);
  }
  if (!mtp.fh.IsBf16()) {
    // qkv_ and kv_ store [R][kStreams][kHidden] contiguously: one (kStreams * R) x kHidden GEMM
    // reads and decodes mtp.fh once instead of 4x with kWide strides.
    jobs.push_back(Job(mtp.fh,qkv_,kHidden,kv_,kHidden,kEpiStore,nullptr,kStreams*R));
    front.push_back(mtp.fh.front_s);
  }
  for (size_t j=0; j<jobs.size(); ++j) jobs[j].S=front[j];  // carried through PackJobs, reset by Build
  const auto groups=jobs.empty() ? std::vector<std::vector<LinJob>>{} :
      crucible::PackJobs(jobs,xh_capacity_,partial_plan_floats_,
                         [](const LinJob& a,const LinJob& b) { return a.R==b.R && (a.S>0)==(b.S>0); });
  if (!jobs.empty() && groups.empty()) {
    mtp_prefill_plans_[R] = nullptr;
    return nullptr;
  }
  auto p=std::make_unique<MtpPrefillPlan>();
  for (const auto& group : groups) {
    std::vector<int> fs;
    for (const LinJob& job : group) fs.push_back(job.S);
    std::vector<LinJob> built=group;
    for (LinJob& job : built) job.S=1;
    p->fuse.emplace_back();
    p->fuse.back().Build(built,pf_tiles_.In(R),nullptr,partial_,partial_capacity_,xh_,xh_capacity_,fs,
                         pf_wcopy_,pf_wcopy_cap_);
  }
  if (!qsa.k.IsBf16()) {
    // MtpWarm runs cache_only: qsa.q is dead, so project only K, V, and indexer keys.
    p->layer.input.Build({Job(qsa.k,x_,kHidden,k_,kQsaKvWidth,kEpiStore,nullptr,R),
                          Job(qsa.v,x_,kHidden,v_,kQsaKvWidth,kEpiStore,nullptr,R),
                          Job(qsa.idx,x_,kHidden,idx_,kQsaIdxWidth,kEpiStore,nullptr,R)},
                         pf_tiles_.In(R),nullptr,partial_,partial_capacity_,xh_,xh_capacity_,
                         {qsa.k.front_s,qsa.v.front_s,qsa.idx.front_s},pf_wcopy_,pf_wcopy_cap_);
  }
  auto& slot=mtp_prefill_plans_[R];
  slot=std::move(p);
  return slot.get();
}

bool Engine::MtpWarm(const float* first, const float* rows, const int* tokens, int count, int mpos) {
  // PrefillBlock clears abl_now_ at li >= kLayers, so MTP warm-up never writes ablation outputs.
  const bool h_fp16 = CanUseFp16PrefillH(count, false);
  InPrefillScope prefill_scope(in_prefill_, true, pf_pass_h_fp16_, h_fp16);
  if (prefill_rows_<=0 || VerificationSpansActive() || !crucible::MtpBulkFits(count,pf_launch_rows_))
    return false;
  if (!ContextRowsFit(mpos,count,sequence_->mtp_capacity,pf_launch_rows_)) {
    std::fprintf(stderr,"MTP context full or invalid row count\n"); std::exit(1);
  }
  if (!ValidTokenIds(std::span<const int>(tokens,count),kVocab)) {
    std::fprintf(stderr,"token IDs must be in [0, %d)\n",kVocab); std::exit(2);
  }
  EnsureMtpCache(*sequence_,mpos);
  const MtpPrefillPlan* plan=nullptr;
  const bool need_mtp_plan = !m_.mtp.fe.IsBf16() || !m_.mtp.fh.IsBf16() || !m_.mtp.L.qsa.k.IsBf16();
  if (need_mtp_plan) {
    plan=MtpPrefillPlanFor(count);
    if (!plan) return false;
  }
  pass_wait_.Begin(count >= crucible::runtime::kLongPassMinRows);
  if (!pf_host_tokens_) pf_host_tokens_=std::make_unique<PinnedInputBuffer<int,kMaxPrefillLaunchRows>>();
  pf_host_tokens_->CopyTo(tok_,tokens,count);
  const std::string saved_scope = profile_scope_;
  profile_scope_="mtp_bulk:";
  Mark("start");
  MtpPrepPairsKernel<<<count,1024>>>(m_.embed,tok_,first,rows,m_.mtp.ne1,m_.mtp.nh1,eple_,qkv_);
#ifdef QWEN4_MODEL_TARGET
  {
    const size_t moe_wcap = pf_moe_bf16_scratch_ ? static_cast<size_t>(kHidden) * kHidden : 0;
    if (m_.mtp.fe.IsBf16())
      qwen4::LaunchBf16LinearView(m_.mtp.fe.bf16,m_.mtp.fe.huff,kHidden,kHidden,eple_,kHidden,z_,kHidden,nullptr,count,false,false,nullptr,false,false,pf_moe_bf16_scratch_,moe_wcap,true);
    if (m_.mtp.fh.IsBf16())
      // qkv_ and kv_ store [count][kStreams][kHidden] contiguously: read m_.mtp.fh once for all streams.
      qwen4::LaunchBf16LinearView(m_.mtp.fh.bf16,m_.mtp.fh.huff,kHidden,kHidden,qkv_,kHidden,kv_,kHidden,nullptr,kStreams*count,
                                  false,false,nullptr,false,false,pf_moe_bf16_scratch_,moe_wcap,true);
  }
#endif
  if (plan && !plan->fuse.empty()) {
    const auto lin=[&](const char* n) { Mark(n); };
    for (const auto& group : plan->fuse) group.Run(true,true,lin);
  }
  if (UseFp16PrefillH(count))
    MtpFuseStrideFp16Kernel<<<dim3(kWide/256,count),256>>>(kv_,z_,PrefillHFp16(count),PrefillHStride(count));
  else MtpFuseStrideKernel<<<dim3(kWide/256,count),256>>>(kv_,z_,PrefillH(count),PrefillHStride(count));
  Mark("mtp_in");
  PrefillLayer dummy{};
  // Only the MTP cache rows matter here: the layer's output rows are dead (cache-only, as a pruned last layer).
  PrefillBlock(kLayers,m_.mtp.L,m_.mtp.L.qsa.k.IsBf16() ? dummy : plan->layer,count,mpos,true,0);
  Collect();
  profile_scope_ = saved_scope;
  return true;
}

// Check mode: the chunk's trunk stacks (tight rows) and its final logits row, keyed by the full prefix.
void Engine::CheckChunk(int pos0, int R, bool predict) {
  if (!interleave_check_) return;
  std::vector<float> host((size_t)R*kWide);
  HIP_OK(hipMemcpy(host.data(),TightRows(PrefillH(R),PrefillHStride(R),R,UseFp16PrefillH(R)),host.size()*sizeof(float),
                   hipMemcpyDeviceToHost));
  uint64_t logits=0;
  if (predict) {
    std::vector<float> row(kVocab);
    HIP_OK(hipMemcpy(row.data(),logits_,row.size()*sizeof(float),hipMemcpyDeviceToHost));
    logits=Fnv1a(row.data(),row.size()*sizeof(float));
  }
  interleave_check_.Chunk(Fnv1a(std::span<const int>(sequence_->hist.data(),sequence_->hist.size())),pos0,R,
                          Fnv1a(host.data(),host.size()*sizeof(float)),logits);
}

void Engine::DumpState(const std::string& dir, int mtp_rows, const float* stk, const float* carry) {
  if (dir.empty()) return;
  EnsureGdnFp32(*sequence_);
  for (const auto& [l,state] : sequence_->gstate) {
    const auto base=dir+"/gdn_"+std::to_string(l);
    QsaWriteCapture(base+".state.f32",state,kGdnHeads*kGdnDim*kGdnDim);
    QsaWriteCapture(base+".hist.f32",sequence_->ghist.at(l),16*kGdnQkvWidth);
  }
  QsaWriteCapture(dir+"/ple.ring.f32",sequence_->ple_ring,16*kWide);
  // QSA caches of the committed rows (the MTP layer, kLayers, up to mtp_rows), so a check can compare every cache
  // byte that the last layer and the MTP warm-up wrote.
  for (const auto& [l,c] : sequence_->qc) {
    const size_t n=l==kLayers ? (size_t)std::max(mtp_rows,0) : Length();
    if (!n) continue;
    const auto base=dir+"/qsa_"+std::to_string(l);
    QsaWriteKvCapture(base+".k.f16",c.k,(int)n,c.kv_layout,false);
    QsaWriteKvCapture(base+".v.f16",c.v,(int)n,c.kv_layout,true);
    QsaWriteCapture(base+".raw.f32",c.ik_raw,QsaRawSnapshotBytes(c.raw_slots,n)/sizeof(float));
    QsaWritePoolCapture(base+".pool.f32",c.ik_pool,(int)n,c.pool_bf16);
  }
  if (stk) QsaWriteCapture(dir+"/mtp.stk.f32",stk,(size_t)(kMaxRows+1)*kWide);
  if (carry) QsaWriteCapture(dir+"/mtp.carry.f32",carry,kWide);
}
