// SPDX-License-Identifier: Apache-2.0
#include "routed_moe_cases.h"
#include "../../engine/model/nemochonk/forward.h"
#include "../../engine/model/nemochonk/kernels/expert_scales.h"
#include <cassert>
#include <cstring>
#include <numeric>
#include <random>

using namespace crucible::nemochonk;
using namespace routed_test;

// Each miniature projection has one 32-element MX block per output.
// Use the existing CPU expert oracle and both UE8M0 encodings.
constexpr int width=8,inner=32;
template<bool Down> struct Projection {
  static constexpr int outputs=Down ? width : inner;
  std::vector<uint8_t> codes,raw,decoded;
  const uint8_t *w[kExperts],*s[kExperts],*unpacked[kExperts];
  Projection() : codes(kExperts*outputs*16),raw(kernels::expert_scales::kScalesPerMatrix),decoded(raw.size()) {
    std::mt19937 gen(Down ? 75 : 37);
    for (auto& byte:codes) byte=gen();
    for (size_t i=0;i<raw.size();++i) raw[i]=i%113 ? 119+gen()%4 : 97;
    auto packed=kernels::expert_scales::Pack<Down>(raw);
    for (size_t i=0;i<raw.size();++i) decoded[i]=kernels::expert_scales::Read<Down>(packed.data(),i);
    for (int e=0;e<kExperts;++e) {
      w[e]=codes.data()+e*outputs*16;
      s[e]=raw.data()+e*outputs;
      unpacked[e]=decoded.data()+e*outputs;
    }
  }
  void Run(float* dst,const float* x,const int* ids,int n,bool exact) const {
    cpu_experts(dst,x,w,exact ? s : unpacked,ids,n,outputs,inner,!Down);
  }
};

static void ProjectExperts(float* dst,int row,const int* ids,int n,bool exact) {
  static const Projection<false> w1;
  static const Projection<true> w2;
  float down[inner],mid[inner*kMaxRouteK];
  for (int j=0;j<inner;++j) down[j]=float((row*523+j*79)%997-498)/73.f;
  w1.Run(mid,down,ids,n,exact);
  CpuOps::Activate(mid,n*inner,true);
  w2.Run(dst,mid,ids,n,exact);
}

static void Compare(const Routes& routes,int capacity) {
  const int m=routes.size();
  auto logits=Logits(m),bias=Bias();
  for (int first=0;first<m;) {
    const auto plan=MakeRoutedPlan(m-first,capacity,[&](int r){return routes[first+r];});
    const int n=plan.Slots();
    assert(plan.rows>0 && n<=capacity && plan.offset[0]==0);
    assert(first+plan.rows==m || plan.rows==kExactChunk || n+routes[first+plan.rows].top_k>capacity);
    std::vector<int> ids(n,-1),row(n,-1),ref_ids(n),perm(n);
    std::vector<float> weights(n),ref_weights(n),x(n*width),ref(n*width);
    vector_ops::Router batch{ids.data(),weights.data(),logits.data()+first*kExperts,bias.data()};
    int base=0;
    for (int i=0;i<plan.rows;++i) {
      const auto route=routes[first+i];
      assert(plan.offset[i]==base && plan.offset[i+1]==base+route.top_k);
      CpuOps::Route(ref_ids.data()+base,ref_weights.data()+base,batch.logits+i*kExperts,batch.bias,1,route);
      const auto op=plan.Row(batch,i);
      int ranked[kMaxRouteK];
      vector_ops::Cpu::Rank(op,ranked,plan.Select(i));
      plan.Finish(op,ranked,row.data(),i);
      for (int s=base;s<base+route.top_k;++s) assert(row[s]==i);
      ProjectExperts(ref.data()+base*width,first+i,ref_ids.data()+base,route.top_k,true);
      base+=route.top_k;
    }
    assert(base==n && ids==ref_ids && !std::memcmp(weights.data(),ref_weights.data(),n*sizeof(float)));
    std::iota(perm.begin(),perm.end(),0);
    std::sort(perm.begin(),perm.end(),[&](int a,int b){return ids[a]<ids[b];});
    for (bool exact:{false,true}) {
      for (int s:perm) ProjectExperts(x.data()+s*width,first+row[s],ids.data()+s,1,exact);
      std::vector<float> got(plan.rows*width),want(plan.rows*width);
      for (int i=0;i<plan.rows;++i) {
        int start=plan.offset[i];
        CpuOps::Mix(want.data()+i*width,ref.data()+start*width,ref_weights.data()+start,width,1,routes[first+i].top_k);
        for (int j=0;j<width;++j) plan.Mix(got.data(),x.data(),weights.data(),i,j,width);
      }
      assert(!std::memcmp(got.data(),want.data(),want.size()*sizeof(float)));
    }
    first+=plan.rows;
  }
}

int main() {
  for (auto [k,capacity]:{std::pair{0,32},std::pair{33,64},std::pair{32,31}}) {
    bool rejected=false;
    try { MakeRoutedPlan(1,capacity,[&](int){return MoeRoute{k,true};}); }
    catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  Cases(Compare);
  Compare(Routes(kExactChunk+1,{1,true}),kExactChunk+1);
  std::mt19937 rng(421);
  for (int i=0;i<100;++i) {
    Routes routes(1+rng()%32);
    for (auto& route:routes) route={1+int(rng()%kMaxRouteK),bool(rng()%2)};
    Compare(routes,kMaxRouteK+rng()%512);
  }
}
