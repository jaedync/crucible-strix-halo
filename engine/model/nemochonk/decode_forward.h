// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk {
// The output projection of an attention layer. The heads are FP32 rows, and they stay unchanged for an adapter.
// In fused decode the routed W1 of the next layer shares the grid.
inline void Network::AttentionOutput(const AttentionWeights& w,int m,int layer,const ExpertWeights* next) {
  if (!next && !exact_ && pass_ && m>=8 && w.out.q8.bits==6) {
    HIP_OK((kernels::g64::PreparedBatch<6,false>(w.out.q8,a_->heads,a_->update,m,a_->gpu.prepared)));
    return;
  }
  if (w.out.sidecar && TrunkPanels(m)) {
    auto* packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    HIP_OK(kernels::g64::ProjectTrunk<true>(*w.out.sidecar,a_->heads,a_->update,m,packed,Tiles(),kWidth));
    return;
  }
  const auto* input=Prepare(a_->heads,m*4096);
  if (next) {
    if (layer!=kDsa && DynamicRouted(m)) {
      const auto plan=MakeFusedPlan(m);
      const gpu::Projection wo=w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8,a_->update};
      sidecar_.WithProjection(w.out.sidecar,input,a_->update,m,[&] {
        gpu::ProjectRoutedW1<6>(next->table,a_->indices,RoutedScratch(),plan.Slots(),
                                a_->down,a_->expert_mid,wo,input,m);
      });
      return;
    }
    const gpu::ExpertGrid grid{next->table,a_->indices,a_->down,a_->expert_mid,&a_->gpu};
    sidecar_.WithProjection(w.out.sidecar,input,a_->update,m,[&] {
      if (layer==kDsa) return gpu::ProjectExperts<4,false>(grid,{w.out.q8,a_->update},input,m);
      return gpu::ProjectExperts<6,false>(grid,{w.out.q8,a_->update},input,m);
    });
    return;
  }
#ifdef NEMOCHONK_TRUNK_CAPTURE
  capture::Input(input,m,4096);
#endif
  Mx(a_->update,input,w.out,m);
}

// Each dense layer feeds a GDP reader or the final readout. Neither
// needs an MX input, so the last W2 block can write the next row directly.
inline void Network::FinishDense(const DenseWeights& w,int m,size_t layer) {
  static_assert(kPattern.back()=='-' && [] {
    for (size_t i=1;i<kPattern.size();++i)
      if (kPattern[i-1]=='-' && kPattern[i]!='M') return false;
    return true;
  }());
  const bool last=layer+1==kPattern.size();
  const auto first=last ? plan_.readout : plan_.layers[layer+1].first;
  kernels::WideRead second{};
  if (!last) {
    const auto extra=plan_.layers[layer+1].shortcut;
    if (extra.read) second={extra.read,extra.norm,a_->shortcut};
  }
  gpu::WideFinish finish{a_->streams,{first.read,first.norm,last ? a_->hidden : a_->x},second,wide_[layer],
                         &a_->gpu.output_done,nullptr,LayerAblate(layer)};
  if (lora_.Dense()) {
    static_assert(kLoraDecodeRows==gpu::kFusedRows);
    // The fused W1 keeps only its activated result. An adapter needs the value before and after the activation.
    const int count=m*kDenseWidth;
    Mx(a_->mid,a_->x,w.w1,m);
    lora_.Add(LoraTarget::kW1,lora_.RawX(),a_->mid,m);
    lora_.W2In<true>(a_->mid,m,exact_ ? nullptr : a_->gpu.dense_activation);
    kernels::linear::InputKernel<true><<<count/256,256>>>(a_->mid,a_->gpu.prepared,count,true);
    HIP_OK(hipGetLastError());
    Mx(a_->update,a_->gpu.prepared,w.w2,m);
    lora_.W2Out(a_->update,m);
    if (!last && m>6 && !w.w1.sidecar) finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    gpu::FinishWide<false>(a_->update,nullptr,m,finish);
    HIP_OK(hipGetLastError());
    return;
  }
  if (w.w1.sidecar) {
    // Both projections use FP32 rows, including the second decode panel.
    sidecar_.Run([&](hipStream_t stream) {
      trunk::ProjectActivated(*w.w1.sidecar,a_->x,a_->gpu.prepared,m,stream);
      trunk::Project(*w.w2.sidecar,a_->gpu.prepared,a_->update,m,0,nullptr,nullptr,true,stream);
    });
    gpu::FinishWide<false>(a_->update,nullptr,m,finish);
    HIP_OK(hipGetLastError());
    return;
  }
  gpu::DenseInput(w.w1.q8,a_->x,a_->mid,m);
  if (!last) finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  gpu::ProjectWide<false>(a_->mid,{w.w2.q8,a_->update},nullptr,{},m,finish);
}

// A shortcut reads the same streams as GDP (or DSA), before the
// attention update. Schedule its two projections, routing and W1 in the
// three grids that produce the attention update. Only independent blocks
// share a dispatch. The next wide read remains a kernel boundary.
inline void Network::DecodeGdp(const RecurrentWeights& w,int m,int layer,const ExpertWeights* next) {
  // Unlike the prompt layout, decay/beta and routing are live together.
  static_assert(std::size_t(gpu::kFusedRows)*kernels::kGdpLogits<=kExactChunk*72);
  static_assert(kPattern.find("MM")==std::string_view::npos && kPattern.find("*M")==std::string_view::npos);
  const auto* input=m>6 ? a_->gpu.prepared : a_->x;
  gpu::InputGrid grid{input,a_->x,a_->shortcut,{w.input,a_->expert_mid},{},{},{w.logits,a_->beta},{},{}};
  if (next) {
    grid.gate={next->gate.q8,a_->routing};
    grid.down={next->down.q8,a_->down};
  }
  // A zero-width main range leaves only logits and the optional shortcut in the stock grid.
  static_assert(trunk::kGdpStride==kernels::kGdpInput);
  auto project=[&] { gpu::ProjectInput<4,8>(grid,m); };
  if (w.sidecar.q && m==1) {
    w.sidecar.Launch<1>(a_->x,a_->expert_mid,nullptr,gpu::GdpExtras{grid});
  } else if (w.sidecar.q) {
    sidecar_.Run([&](hipStream_t stream) { w.sidecar.ProjectInto(a_->x,a_->expert_mid,m,true,stream); },project);
  } else project();
  lora_.AddNextDown(a_->shortcut,a_->down,m);
  kernels::GdpRows io{a_->expert_mid,a_->beta,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,
                      kernels::kGdpOutput,true};
  const kernels::GdpState live_base{reinterpret_cast<float*>(slot_->live.Data()),nullptr};
  const kernels::GdpState saved_base{reinterpret_cast<float*>(slot_->saved.Data()),nullptr};
  if (dflash_wide_verify_) {
    dflash2_gpu::LaunchWideGdpScan(m, w.params, io, reinterpret_cast<float*>(slot_->live.Data()),
                                   WideGdpSaved(), layer, dflash_wide_fork_, nullptr);
    if (!next) return Bf(a_->update, a_->heads, w.out, m, kWidth, 1536);
    if (DynamicRouted(m)) {
      const auto plan = MakeFusedPlan(m, next);
      const auto scratch = RoutedScratch();
      kernels::routed::Route<<<m, kExperts>>>(plan, {a_->indices, a_->weights, a_->routing, next->bias},
                                              scratch.slot_row, a_->down);
      HIP_OK(hipGetLastError());
      const gpu::Projection wo = w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8, a_->update};
      sidecar_.WithProjection(w.out.sidecar, a_->heads, a_->update, m, [&] {
        gpu::ProjectRoutedW1<6>(next->table, a_->indices, scratch, plan.Slots(), a_->down, a_->expert_mid, wo,
                                a_->heads, m);
      });
      return;
    }
    gpu::RouteAndPrepare(a_->indices, a_->weights, a_->routing, UniformBiasPtr(*next, m), a_->down, m);
    sidecar_.WithProjection(w.out.sidecar, a_->heads, a_->update, m, [&] {
      gpu::ProjectExperts<6, false>({next->table, a_->indices, a_->down, a_->expert_mid, &a_->gpu},
                                    {w.out.q8, a_->update}, a_->heads, m);
    });
    return;
  }
  if (!next) {
    if (pass_) RunRecurrent(io,w.params,layer);
    else if (fork_.Branched()) {
      kernels::gdp_detail::scan<512,true,false,true,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,live_base,saved_base,nullptr,layer,fork_,slot_->gdp_map);
      HIP_OK(hipGetLastError());
    } else if (verifying_) {
      kernels::gdp_detail::scan<512,true,false,false,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,live_base,saved_base,nullptr,layer,{},slot_->gdp_map);
      HIP_OK(hipGetLastError());
    } else {
      kernels::gdp_detail::scan<512,false,false,false,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,live_base,saved_base,nullptr,layer,{},slot_->gdp_map);
      HIP_OK(hipGetLastError());
    }
    return Bf(a_->update,a_->heads,w.out,m,kWidth,1536);
  }
  const dim3 blocks(kernels::kGdpHeads+m,pass_ ? pass_->sequences : 1);
  auto run_scan=[&](auto route) {
    using RouteArg=decltype(route);
    auto launch=[&]<bool Batch,bool Save,bool Tree=false>() {
      gpu::ScanRoute<Save,Batch,Tree,true,RouteArg><<<blocks,512>>>(m,w.params,io,live_base,saved_base,
                                                Batch ? DevicePass()->gdp : nullptr,layer,route,fork_,slot_->gdp_map);
      HIP_OK(hipGetLastError());
    };
    if (pass_) {
      if (pass_->verify) launch.template operator()<true,true>();
      else launch.template operator()<true,false>();
    } else if (fork_.Branched()) launch.template operator()<false,true,true>();
    else if (verifying_) launch.template operator()<false,true>();
    else launch.template operator()<false,false>();
  };
  if (DynamicRouted(m)) {
    const auto plan=MakeFusedPlan(m,next);
    const auto scratch=RoutedScratch();
    run_scan(gpu::DynamicRouting{plan,{a_->indices,a_->weights,a_->routing,next->bias},scratch.slot_row,a_->down});
    const gpu::Projection wo=w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8,a_->update};
    sidecar_.WithProjection(w.out.sidecar,a_->heads,a_->update,m,[&] {
      gpu::ProjectRoutedW1<6>(next->table,a_->indices,scratch,plan.Slots(),a_->down,a_->expert_mid,wo,a_->heads,m);
    });
    return;
  }
  run_scan(gpu::Routing{{a_->indices,a_->weights,a_->routing,UniformBiasPtr(*next,m)},a_->down});
  sidecar_.WithProjection(w.out.sidecar,a_->heads,a_->update,m,[&] {
    gpu::ProjectExperts<6,false>({next->table,a_->indices,a_->down,a_->expert_mid,&a_->gpu},
                                 {w.out.q8,a_->update},a_->heads,m);
  });
}

template<int Bits,bool Draft> inline void Network::DecodeMixture(const ExpertWeights& w,int m,size_t layer) {
  // The ordinary shared and routed W1 outputs alias each other. DSA keys
  // are already cached, so reuse their space for the shared activation.
  static_assert(gpu::kFusedRows*kInner<=kExactChunk*9216);
  auto* shared=a_->k;
  auto* packed=Bits==5 && m>6 && !w.shared.w2.sidecar ? reinterpret_cast<uint16_t*>(a_->mid) : nullptr;
  if constexpr (!Draft) {
    if (RouteDumpActive()) DumpGpuIndices(w.moe_index,m,DynamicRouted(m));
  }
  // The mix kernel replaces the shared W1 result with its activation, so the adapter runs before it.
  const auto adapt_shared=[&] {
    if constexpr (!Draft) {
      lora_.Add(LoraTarget::kW1,lora_.RawX(),shared,m);
      lora_.W2In<true>(shared,m,exact_ ? nullptr : a_->gpu.dense_activation);
    }
  };
  if (!Draft && DynamicRouted(m)) {
    // Routed W1 already ran during the preceding w.out and WideDecode prepared expert_mid.
    static_assert(gpu::kFusedRows<=kernels::routed::kSharedRows);
    const auto plan=MakeFusedPlan(m);
    const gpu::Projection sh=w.shared.w1.sidecar ? gpu::Projection{} : gpu::Projection{w.shared.w1.q8,shared};
    sidecar_.WithProjection(w.shared.w1.sidecar,a_->x,shared,m,[&] {
      gpu::ProjectRoutedW2<Bits>(w.table,a_->indices,RoutedScratch(),plan.Slots(),
                                 a_->expert_mid,a_->gpu.expert_out,sh,a_->x,packed,m,&a_->gpu);
    });
    adapt_shared();
    HIP_OK(kernels::routed::LaunchMixNorm(plan,a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,shared,packed));
  } else {
    sidecar_.WithProjection(w.shared.w1.sidecar,a_->x,shared,m,[&] {
      gpu::ProjectExperts<Bits,true>({w.table,a_->indices,a_->expert_mid,a_->gpu.expert_out,&a_->gpu},
                                    {w.shared.w1.q8,shared},a_->x,m);
    });
    adapt_shared();
    gpu::MixAndNormalize(a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,m,shared,packed);
  }
  if constexpr (Draft) {
    gpu::ProjectPair<Bits>(packed ? a_->mid : shared,{w.shared.w2.q8,a_->update},a_->mixture,{w.up.q8,a_->routed},m);
  } else {
    static_assert([] {
      for (size_t i=0;i<kPattern.size();++i)
        if (kPattern[i]=='E' && (i+1==kPattern.size() || kPattern[i+1]!='M')) return false;
      return true;
    }());
    const auto& next=plan_.layers[layer+1];
    kernels::WideRead first{next.first.read,next.first.norm,a_->x};
    kernels::WideRead second{};
    if (next.shortcut.read) second={next.shortcut.read,next.shortcut.norm,a_->shortcut};
    gpu::WideFinish finish{a_->streams,first,second,wide_[layer],&a_->gpu.output_done,nullptr,LayerAblate(layer)};
    if (w.shared.w2.sidecar) {
      if (m==1) gpu::ProjectTrunkUp(*w.shared.w2.sidecar,shared,a_->update,a_->mixture,{w.up.q8,a_->routed});
      else sidecar_.WithProjection(w.shared.w2.sidecar,shared,a_->update,m,[&] {
        gpu::ProjectPair<Bits>(nullptr,{},a_->mixture,{w.up.q8,a_->routed},m);
      });
      lora_.W2Out(a_->update,m);
      lora_.Add(LoraTarget::kUp,a_->mixture,a_->routed,m);
      gpu::FinishWide<true>(a_->update,a_->routed,m,finish);
      HIP_OK(hipGetLastError());
      return;
    }
    if (lora_.On(LoraTarget::kW2) || lora_.On(LoraTarget::kUp)) {
      // The two halves of ProjectWide, with the adapter between them.
      gpu::ProjectPair<Bits>(packed ? a_->mid : shared,{w.shared.w2.q8,a_->update},a_->mixture,{w.up.q8,a_->routed},m);
      lora_.W2Out(a_->update,m);
      lora_.Add(LoraTarget::kUp,a_->mixture,a_->routed,m);
      if (m>6) finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
      gpu::FinishWide<true>(a_->update,a_->routed,m,finish);
      HIP_OK(hipGetLastError());
      return;
    }
    finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    gpu::ProjectWide(packed ? a_->mid : shared,{w.shared.w2.q8,a_->update},a_->mixture,{w.up.q8,a_->routed},m,finish);
  }
}

inline void Network::DecodeDraft(gpu::DraftSource src,int m,int pos,float* out) {
  // A teacher only populates the draft cache. It must not touch the
  // shortcut: that aliases the committed target hidden rows.
  gpu::DraftInput<<<dim3(m,2),256>>>(src,plan_.embed_norm,plan_.hidden_norm,a_->concat);
  Mx(a_->residual,a_->concat,plan_.input,m);
  gpu::DraftBranches<<<dim3(m,out ? 2 : 1),256>>>(a_->residual,plan_.attention_norm,plan_.shortcut_norm,
                                                 a_->x,a_->gpu.prepared,a_->shortcut);
  HIP_OK(hipGetLastError());
  const auto& w=plan_.draft_attention;
  if (!out) {
    gpu::ProjectInput<4,4>({a_->gpu.prepared,a_->x,nullptr,{},{w.k.q8,a_->k},{w.v.q8,a_->v},
                           {w.ik.q8,a_->ik},{},{}},m);
    gpu::CacheRows cache{slot_->kv[kDsa].Row(pos),pass_ ? DevicePass()->attention[kDsa].rows : nullptr};
    gpu::PackRoute<true><<<m,512>>>(cache,a_->k,a_->v,{nullptr,a_->ik,w.k_norm,w.k_bias,128,false},m,{});
    HIP_OK(hipGetLastError());
    return;
  }
  Attention(w,m,pos,kDsa,&plan_.draft_experts);
  gpu::DraftResidual(a_->residual,a_->update,nullptr,plan_.ffn_norm,a_->x,a_->expert_mid,m);
  DecodeMixture<4,true>(plan_.draft_experts,m);
  gpu::DraftResidual(a_->residual,a_->update,a_->routed,plan_.final_norm,out,nullptr,m);
}

inline void Network::Teach(std::span<const int> tokens, int pos, bool use_anchor) {
  // Only the draft KV and index keys survive teacher forcing. Skip attention
  // readout and the draft FFN, and project committed predecessors in bounded chunks
  // (<= 4096 rows) so concat (96 MiB), temp (48 MiB), and prepared (96 MiB) stay compact.
  const int total = int(tokens.size());
  if (!total) return;
  if (FuseDecode(total)) {
    if (total>1) Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
    gpu::DraftSource src{total>1 ? plan_.embedding : Embedding(tokens[0]),total>1 ? a_->gpu.tokens : nullptr,
                         nullptr,a_->hidden,use_anchor ? slot_->Anchor() : nullptr};
    return DecodeDraft(src,total,pos,nullptr);
  }
  constexpr int kTeachStep = workspace_layout::ActivePhasePlan::kTeachChunk;
  const int base_shift = use_anchor ? 0 : 1;
  for (int off = 0; off < total; off += kTeachStep) {
    const int m = std::min(kTeachStep, total - off);
    const auto slice = tokens.subspan(size_t(off), size_t(m));
    Embed(a_->temp, slice, 1);
    if (!override_rows_.empty())
      gpu::ScatterEmbedOverrides(a_->temp, vision_ws_, override_rows_, override_embeds_, 1, base_shift + off, m);
    Norm(a_->temp, a_->temp, plan_.embed_norm, m);
    if (!use_anchor) {
      Buffer::Copy(a_->x, a_->hidden + size_t(off) * kWidth, size_t(m) * kWidth * sizeof(float));
    } else if (off == 0) {
      Buffer::Copy(a_->x, slot_->Anchor(), kWidth * sizeof(float));
      if (m > 1) Buffer::Copy(a_->x + kWidth, a_->hidden, size_t(m - 1) * kWidth * sizeof(float));
    } else {
      Buffer::Copy(a_->x, a_->hidden + size_t(off - 1) * kWidth, size_t(m) * kWidth * sizeof(float));
    }
    Norm(a_->x, a_->x, plan_.hidden_norm, m);
    gpu::Concat<<<dim3(kWidth/256, m), 256>>>(a_->concat, a_->temp, a_->x);
    Mx(a_->residual, Prepare(a_->concat, m * 2 * kWidth), plan_.input, m);
    Norm(a_->x, a_->residual, plan_.attention_norm, m);
    Keys(plan_.draft_attention, Prepare(a_->x, m * kWidth), m);
    slot_->kv[kDsa].StoreDraft(a_->k, a_->v, a_->ik, pos + off, m);
  }
}
}  // namespace crucible::nemochonk
