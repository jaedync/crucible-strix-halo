// SPDX-License-Identifier: Apache-2.0
#include "../../engine/model/nemochonk/forward.h"
#include "kernel_fixture.h"
#include "routed_moe_cases.h"
#include "w2_fixture.h"
#include <cstring>
#include <random>

using namespace crucible::nemochonk;
using namespace routed_test;
namespace rg=kernels::routed;
template<class T> using Device=fixture::Buffer<T>;

namespace {
std::mt19937 rng(829);
std::vector<uint8_t> Codes() {
  std::vector<uint8_t> x(kInner*kLatent/2);
  for (auto& v:x) v=rng();
  return x;
}
std::vector<uint8_t> Scales() {
  std::vector<uint8_t> x(kInner*kLatent/32);
  for (auto& v:x) v=rng()%47 ? 119+rng()%4 : 104;
  return x;
}

struct Expert {
  std::vector<uint8_t> codes2=Codes();
  Device<uint8_t> w1{Codes()},w2{codes2};
  Device<uint8_t> columns{w2_test::ColumnMajor(w2_test::RowMajor(codes2,[](size_t i){return kernels::linear::W2Offset(i);}))};
  std::vector<uint8_t> s1=Scales(),s2=Scales();
  Device<uint8_t> raw1{s1},raw2{s2};
  Device<uint32_t> packed1{kernels::expert_scales::Pack<false>(s1)},packed2{kernels::expert_scales::Pack<true>(kernels::w2::OrderScales(s2))};
};

struct Result {
  Device<int> ids;
  Device<float> weights,mid,out,mix;
  Result(int n,int rows) : ids(n),weights(n),mid((n+1)*kInner),out((n+1)*kLatent),mix((rows+1)*kLatent) {
    for (auto* b:{&mid,&out,&mix}) NK_CHECK(hipMemset(b->ptr,0xff,b->n*sizeof(float)));
  }
};

template<class T> void Same(const char* name,const Device<T>& actual,const Device<T>& expected) {
  auto a=actual.Get(),b=expected.Get();
  for (size_t i=0;i<a.size();++i) if (std::memcmp(&a[i],&b[i],sizeof(T))) {
    std::fprintf(stderr,"%s[%zu]: %a vs %a\n",name,i,double(a[i]),double(b[i]));
    throw std::runtime_error("routed MoE parity");
  }
}

void Check(const Routes& routes,int capacity,kernels::ExpertTable table,bool exact,kernels::g64::Matrix w1) {
  int m=routes.size();
  Device<float> logits(Logits(m)),bias(Bias());
  std::vector<float> input(m*kLatent);
  for (auto& v:input) v=(int(rng()%8193)-4096)/4097.f;
  Device<float> down(input),ref_down(input);
  Device<uint16_t> gain(std::vector<uint16_t>(kLatent,0x3f83));
  for (int first=0;first<m;) {
    const auto plan=MakeRoutedPlan(m-first,capacity,[&](int r){return routes[first+r];});
    const int n=plan.Slots(),rows=plan.rows;
    Device<int> perm(n),ordinal(n),slot_row(n);
    Device<kernels::Tile> tiles(kernels::TileBound<128>(n));
    Result ref(n,rows),got(n,rows);
    const bool fused=!exact && rows>1 && rows<=gpu::kFusedRows;
    std::vector<float> activation(rows*kWidth);
    for (auto& v:activation) v=RoundBf((int(rng()%8193)-4096)/4097.f);
    Device<float> x(activation),shared(rows*kInner),ref_shared(rows*kInner);
    int s=0;
    for (int i=0;i<rows;++i) {
      const auto route=routes[first+i];
      const int k=route.top_k;
      GpuOps::Route(ref.ids.ptr+s,ref.weights.ptr+s,logits.ptr+(first+i)*kExperts,bias.ptr,1,route);
      NK_CHECK(hipGetLastError());
      auto* x=ref_down.ptr+(first+i)*kLatent;
      NK_CHECK(kernels::PrepareInput(x,x,kLatent,true,nullptr));
      auto decode=exact ? gpu::DynamicDecode<1,false> : gpu::DynamicDecode<2,true>;
      decode(table,ref.ids.ptr+s,x,ref.mid.ptr+s*kInner,ref.out.ptr+s*kLatent,k,k);
      GpuOps::Mix(ref.mix.ptr+i*kLatent,ref.out.ptr+s*kLatent,ref.weights.ptr+s,kLatent,1,k);
      s+=k;
    }
    NK_CHECK(rg::Grouped(plan,table,{got.ids.ptr,got.weights.ptr,logits.ptr+first*kExperts,bias.ptr},
                         down.ptr+first*kLatent,got.mid.ptr,got.out.ptr,got.mix.ptr,
                         {tiles.ptr,perm.ptr,ordinal.ptr,slot_row.ptr},exact,
                         {w1,x.ptr,fused ? shared.ptr : nullptr,
                          fused && rows>6 ? reinterpret_cast<uint16_t*>(got.mid.ptr) : nullptr}));
    if (fused) {
      NK_CHECK(kernels::g64::Project<true>(w1,x.ptr,ref_shared.ptr,rows,false,true));
      if (rows>6) kernels::g64::PackPrepared<true><<<rows*kInner/256,256>>>(
          ref_shared.ptr,reinterpret_cast<uint16_t*>(ref.mid.ptr));
      else kernels::linear::InputKernel<true><<<rows*kInner/256,256>>>(ref_shared.ptr,ref_shared.ptr,rows*kInner,true);
      NK_CHECK(hipGetLastError());
      Same("shared activation",shared,ref_shared);
    }
    Same("ids",got.ids,ref.ids);
    Same("weights",got.weights,ref.weights);
    Same("prepared W1",got.mid,ref.mid);
    Same("W2",got.out,ref.out);
    Same("mix",got.mix,ref.mix);
    for (auto* y:{got.mix.ptr,ref.mix.ptr}) GpuOps::Norm(y,y,gain.ptr,nullptr,rows,kLatent,true);
    Same("norm",got.mix,ref.mix);
    first+=rows;
  }
  Same("down",down,ref_down);
}
}  // namespace

int main() {
  Expert experts[7];
  std::vector<uint8_t> raw(kInner*kWidth*5/8);
  for (auto& v:raw) v=rng();
  Device<uint8_t> codes(raw);
  Device<uint16_t> scales(std::vector<uint16_t>(kInner*kWidth/32,kernels::format::Bfloat(.002f)));
  kernels::g64::Matrix w1{codes.ptr,scales.ptr,kInner,kWidth,false,5};
  for (bool exact:{false,true}) {
    std::vector<const uint8_t*> planes(4*kExperts);
    for (int e=0;e<kExperts;++e) {
      auto& w=experts[e%7];
      planes[e]=w.w1.ptr;
      planes[kExperts+e]=exact ? w.raw1.ptr : reinterpret_cast<const uint8_t*>(w.packed1.ptr);
      planes[2*kExperts+e]=exact ? w.w2.ptr : w.columns.ptr;
      planes[3*kExperts+e]=exact ? w.raw2.ptr : reinterpret_cast<const uint8_t*>(w.packed2.ptr);
    }
    Device<const uint8_t*> table(planes);
    Cases([&](const Routes& routes,int capacity){Check(routes,capacity,table.ptr,exact,w1);});
  }
  std::puts("Grouped routed MoE matches independent decode rows.");
}
