// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk {
// A shortcut reads the same streams as GDP (or DSA), before the
// attention update. Schedule its two projections, routing and W1 in the
// three grids that produce the attention update. Only independent blocks
// share a dispatch. The next wide read remains a kernel boundary.
inline void Network::DecodeGdp(const RecurrentWeights& w,int m,int layer,const ExpertWeights* next) {
  // Unlike the prompt layout, decay/beta and routing are live together.
  static_assert(std::size_t(gpu::kMaxVerify)*kernels::kGdpLogits<=kExactChunk*72);
  gpu::InputGrid grid{a_->x,a_->x,a_->shortcut,{w.input,a_->expert_mid},{},{},{w.logits,a_->beta},{},{}};
  if (next) {
    grid.gate={next->gate.q8,a_->routing};
    grid.down={next->down.q8,a_->down};
  }
  gpu::ProjectInput<4,5>(grid,m);
  kernels::GdpRows io{a_->expert_mid,a_->beta,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,
                      kernels::kGdpOutput,true};
  const auto state=gpu::State(slot_->live.Data(),layer,false);
  const auto saved=gpu::State(slot_->saved.Data(),layer,true);
  if (!next) {
    if (pass_) RunRecurrent(io,w.params,layer);
    else if (verifying_) HIP_OK(kernels::LaunchGdpDecode(nullptr,m,w.params,io,state,saved));
    else HIP_OK(kernels::LaunchGdpPrefill(nullptr,m,w.params,io,state));
    return Bf(a_->update,a_->heads,w.out,m,kWidth,1536);
  }
  const gpu::Routing route{{a_->indices,a_->weights,a_->routing,next->bias},a_->down};
  const dim3 blocks(kernels::kGdpHeads+m,pass_ ? pass_->sequences : 1);
  auto launch=[&]<bool Batch,bool Save>() {
    gpu::ScanRoute<Save,Batch><<<blocks,512>>>(m,w.params,io,state,saved,
                                              Batch ? DevicePass()->gdp : nullptr,layer,route);
    HIP_OK(hipGetLastError());
  };
  if (pass_) {
    if (pass_->verify) launch.template operator()<true,true>();
    else launch.template operator()<true,false>();
  } else if (verifying_) launch.template operator()<false,true>();
  else launch.template operator()<false,false>();
  gpu::ProjectExperts<6,false>({next->table,a_->indices,a_->down,a_->expert_mid},
                               {w.out.q8,a_->update},a_->heads,m);
}

inline void Network::DecodeMixture(const ExpertWeights& w,int m) {
  // The ordinary shared and routed W1 outputs alias each other. DSA keys
  // are already cached, so reuse their space for the shared activation.
  static_assert(gpu::kMaxVerify*kInner<=kExactChunk*9216);
  auto* shared=a_->k;
  gpu::ProjectExperts<5,true>({w.table,a_->indices,a_->expert_mid,a_->gpu.expert_out},
                              {w.shared.w1.q8,shared},a_->x,m);
  gpu::MixAndNormalize(a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,m,shared);
  gpu::ProjectPair<5>(shared,{w.shared.w2.q8,a_->update},a_->mixture,{w.up.q8,a_->routed},m);
}
}  // namespace crucible::nemochonk
