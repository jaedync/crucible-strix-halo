#pragma once
#include "flash_weights.h"
#include "gdp.h"
#include "dsa.h"
#include "linear.h"
#include "ops.h"
#include <numeric>

namespace crucible::nemochonk {
void gpu_flash_gdp(float*,const float*,const float*,const float*,const float*,const float*,const float*,
                   const uint16_t*,const uint16_t*,const uint16_t*,const uint16_t*,const uint16_t*,const uint16_t*,float*);
void gpu_flash_teach(const float*,const float*,const float*,void* const*,const int32_t*,int,int);
void gpu_flash_dsa(float*,const float*,const float*,const float*,const float*,const float*,const float*,
                   void* const*,const int32_t*,void*,int,bool);
}  // namespace crucible::nemochonk

namespace crucible::nemochonk::flash {
// Flash adds the load-balancing bias in logit space. As in Nano, only
// unbiased sigmoid scores participate in coefficient normalization.
inline void Route(int* ids, float* mix, const float* logits, const float* bias, MoeRoute route) {
  Require(route.top_k >= 1 && route.top_k <= kMaxRouteK, "invalid Flash top-k");
  const MoeRoutingConfig cfg{route.top_k,kTop,route.alpha_norm};
  std::array<int,kExperts> ranked;
  std::iota(ranked.begin(),ranked.end(),0);
  std::partial_sort(ranked.begin(),ranked.begin()+cfg.SelectTopK(),ranked.end(),[&](int a, int b) {
    const float x = logits[a]+bias[a], y = logits[b]+bias[b];
    return x == y ? a < b : x > y;
  });
  vector_ops::Router{ids,mix,logits,bias}.FinishRanks(ranked.data(),route.top_k,cfg.DenomTopK());
}

inline void ProjectCpu(const Matrix& w, const float* x, float* y) {
  if (w.k > 0) {
    std::vector<uint32_t> tiles(size_t(w.in/16)*(w.out/16)*TileDwords(w.k));
    exl3_host::RepackTrellisToCrucible(w.data,w.in,w.out,w.k,tiles.data());
    exl3_host::HostMul1MatVec(tiles.data(),w.suh.data(),w.svh.data(),nullptr,x,w.in,w.out,w.k,y);
  } else if (w.scales) {
    const int id = 0;
    cpu_experts(y,x,&w.data,&w.scales,&id,1,w.out,w.in,true);
  } else {
    const auto* raw = reinterpret_cast<const uint16_t*>(w.data);
    if (w.k == 0) cpu_linear(y,x,raw,nullptr,1,w.out,w.in);
    else linear_detail::project(y,x,w.out,w.in,false,[&](size_t i) { return exl3_host::HalfBitsToF32(raw[i]); });
  }
}

// The indexer selects one list for all 32 query heads. Reuse the Nano
// attention reduction twice without changing the scratch layout for logits.
template<bool Draft>
inline void Attend(float* y, const float* q, const float* k, const float* v,
                   const float* iq, const float* ik, const float* iw, void* const* segments,
                   const int32_t* pages, void* scratch, int pos) {
  using namespace dsa_detail;
  auto& w = *static_cast<Work*>(scratch);
  store_row(paged_row_mut<Draft>(nullptr,segments,pages,pos),k,v,ik);
  select<Draft,8>(w,score_keys(scratch),nullptr,segments,pages,pos+1,iq,iw);
  for (int off : {0,4096})
    attend<Draft>(y+off,q+off,nullptr,segments,pages,w,std::min(topk,pos+1));
}
}  // namespace crucible::nemochonk::flash
