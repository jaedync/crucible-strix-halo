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
    Device<float> ref_w1_mid(rows <= gpu::kFusedRows && !exact ? ref.mid.n : 1);
    if (rows <= gpu::kFusedRows && !exact)
      NK_CHECK(hipMemcpy(ref_w1_mid.ptr, ref.mid.ptr, ref.mid.n * sizeof(float), hipMemcpyDeviceToDevice));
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
    // Also verify fused decode routed W1/W2 + MixNorm (m <= kFusedRows, !exact) matches independent decode bit-for-bit.
    if (!exact && rows <= gpu::kFusedRows) {
      const auto fplan = gpu::MakeFusedRoutePlan(rows, [&](int r) { return routes[first + r]; });
      std::vector<float> fdown_host(input.begin() + first * kLatent, input.begin() + (first + rows) * kLatent);
      Device<float> fdown(fdown_host);
      Result fgot(n, rows);
      Device<int> fperm(n), fordinal(n), fslot_row(n);
      Device<kernels::Tile> ftiles(kernels::TileBound<128>(n));
      Device<float> fshared(rows * kInner);
      Device<uint16_t> fpacked(rows > 6 ? rows * kInner : 1);
      Device<float> ref_packed_ref(rows * kInner);
      rg::Scratch fscratch{ftiles.ptr, fperm.ptr, fordinal.ptr, fslot_row.ptr};
      rg::Route<<<rows, kExperts>>>(fplan, {fgot.ids.ptr, fgot.weights.ptr, logits.ptr + first * kExperts, bias.ptr},
                                    fslot_row.ptr, fdown.ptr);
      NK_CHECK(hipGetLastError());
      gpu::ProjectRoutedW1<6>(table, fgot.ids.ptr, fscratch, n, fdown.ptr, fgot.mid.ptr, {}, nullptr, rows);
      // Also verify fused w.out + routed W1 (stock non-sidecar path) matches independent W1 and g64::Project.
      Device<float> fmid_fused((n + 1) * kInner), fwo(rows * kInner), ref_wo(rows * kInner);
      NK_CHECK(hipMemset(fmid_fused.ptr, 0xff, fmid_fused.n * sizeof(float)));
      gpu::ProjectRoutedW1<5>(table, fgot.ids.ptr, fscratch, n, fdown.ptr, fmid_fused.ptr, {w1, fwo.ptr}, x.ptr, rows);
      NK_CHECK(kernels::g64::Project<true>(w1, x.ptr, ref_wo.ptr, rows, false, true));
      Same("fused w.out", fwo, ref_wo);
      NK_CHECK(kernels::PrepareInput(fmid_fused.ptr, fmid_fused.ptr, n * kInner, true, nullptr));
      Same("fused w.out+W1", fmid_fused, ref_w1_mid);
      NK_CHECK(kernels::PrepareInput(fgot.mid.ptr, fgot.mid.ptr, n * kInner, true, nullptr));
      gpu::ProjectRoutedW2<5>(table, fgot.ids.ptr, fscratch, n, fgot.mid.ptr, fgot.out.ptr,
                              {w1, fshared.ptr}, x.ptr, rows > 6 ? fpacked.ptr : nullptr, rows, nullptr);
      NK_CHECK(rg::LaunchMixNorm(fplan, fgot.mix.ptr, fgot.out.ptr, fgot.weights.ptr, gain.ptr,
                                 fshared.ptr, rows > 6 ? fpacked.ptr : nullptr));
      Same("fused ids", fgot.ids, ref.ids);
      Same("fused weights", fgot.weights, ref.weights);
      Same("fused prepared W1", fgot.mid, ref_w1_mid);
      Same("fused W2", fgot.out, ref.out);
      Same("fused mix+norm", fgot.mix, ref.mix);
      if (rows <= 6) {
        NK_CHECK(kernels::g64::Project<true>(w1, x.ptr, ref_packed_ref.ptr, rows, false, true));
        kernels::linear::InputKernel<true><<<rows * kInner / 256, 256>>>(
            ref_packed_ref.ptr, ref_packed_ref.ptr, rows * kInner, true);
        NK_CHECK(hipGetLastError());
        Same("fused shared act", fshared, ref_packed_ref);
      } else {
        Device<uint16_t> exp_packed(rows * kInner);
        NK_CHECK(kernels::g64::Project<true>(w1, x.ptr, ref_packed_ref.ptr, rows, false, true));
        kernels::g64::PackPrepared<true><<<rows * kInner / 256, 256>>>(ref_packed_ref.ptr, exp_packed.ptr);
        NK_CHECK(hipGetLastError());
        Same("fused shared packed", fpacked, exp_packed);
      }
    }
    first+=rows;
  }
  Same("down",down,ref_down);
}
void CheckMixedBias(kernels::ExpertTable table, bool exact) {
  const Routes routes = {
      MoeRoute{kTop, false, false},  // row 0: unbiased stock
      MoeRoute{kTop, false, true},   // row 1: biased k=10
      MoeRoute{14, true, true},      // row 2: biased k=14 alpha_norm
      MoeRoute{14, false, false},    // row 3: unbiased k=14
      MoeRoute{kTop, false, true},   // row 4: biased k=10
      MoeRoute{12, false, false},    // row 5: unbiased k=12
  };
  const int m = int(routes.size());
  auto base_host = Bias();
  auto alt_host = base_host;
  // Strongly suppress half the experts in alt_bias so selection diverges cleanly.
  for (int e = 0; e < kExperts; e += 2) alt_host[size_t(e)] -= 5.0f;
  Device<float> logits(Logits(m)), base_bias(base_host), alt_bias(alt_host);
  std::vector<float> input(size_t(m) * kLatent);
  for (auto& v : input) v = (int(rng() % 8193) - 4096) / 4097.f;
  Device<float> down(input), ref_down(input);

  const auto plan = MakeRoutedPlan(m, 256, [&](int r) { return routes[size_t(r)]; }, alt_bias.ptr);
  const int n = plan.Slots();
  Device<int> perm(n), ordinal(n), slot_row(n);
  Device<kernels::Tile> tiles(kernels::TileBound<128>(n));
  Result ref(n, m), got(n, m);
  int s = 0;
  for (int i = 0; i < m; ++i) {
    const auto route = routes[size_t(i)];
    const int k = route.top_k;
    const float* bptr = route.bias ? alt_bias.ptr : base_bias.ptr;
    GpuOps::Route(ref.ids.ptr + s, ref.weights.ptr + s, logits.ptr + i * kExperts, bptr, 1, route);
    NK_CHECK(hipGetLastError());
    auto* x = ref_down.ptr + i * kLatent;
    NK_CHECK(kernels::PrepareInput(x, x, kLatent, true, nullptr));
    auto decode = exact ? gpu::DynamicDecode<1, false> : gpu::DynamicDecode<2, true>;
    decode(table, ref.ids.ptr + s, x, ref.mid.ptr + s * kInner, ref.out.ptr + s * kLatent, k, k);
    GpuOps::Mix(ref.mix.ptr + i * kLatent, ref.out.ptr + s * kLatent, ref.weights.ptr + s, kLatent, 1, k);
    s += k;
  }
  NK_CHECK(rg::Grouped(plan, table, {got.ids.ptr, got.weights.ptr, logits.ptr, base_bias.ptr},
                       down.ptr, got.mid.ptr, got.out.ptr, got.mix.ptr,
                       {tiles.ptr, perm.ptr, ordinal.ptr, slot_row.ptr}, exact, {}));
  Same("mixed-bias ids", got.ids, ref.ids);
  Same("mixed-bias weights", got.weights, ref.weights);
  Same("mixed-bias mix", got.mix, ref.mix);

  if (!exact) {
    const auto fplan = gpu::MakeFusedRoutePlan(m, [&](int r) { return routes[size_t(r)]; }, alt_bias.ptr);
    Device<float> fdown(input);
    Result fgot(n, m);
    Device<int> fslot_row(n);
    rg::Route<<<m, kExperts>>>(fplan, {fgot.ids.ptr, fgot.weights.ptr, logits.ptr, base_bias.ptr},
                               fslot_row.ptr, fdown.ptr);
    NK_CHECK(hipGetLastError());
    Same("fused mixed-bias ids", fgot.ids, ref.ids);
    Same("fused mixed-bias weights", fgot.weights, ref.weights);
  }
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
    CheckMixedBias(table.ptr, exact);
  }
  std::puts("Grouped routed MoE matches independent decode rows.");
}
