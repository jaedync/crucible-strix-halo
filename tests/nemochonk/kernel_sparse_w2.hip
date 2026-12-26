// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 check. The sparse W2 must return the FP32 bits of the
// dense kernel for every pattern of zero inputs, and prefill those of its tile.
#include "kernel_fixture.h"
#include "w2_fixture.h"
#include "../../engine/model/nemochonk/kernels/batch_decode.h"
#include "../../engine/model/nemochonk/kernels/sparse_decode.h"
#include "../../engine/model/nemochonk/kernels/sparse_prompt.h"
#include "../../engine/model/nemochonk/kernels/tiled.h"

#include <cmath>
#include <cstring>
#include <random>
#include <string>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;
namespace {
constexpr int kIn=w2::kIn, kOut=w2::kOut, kExperts=linear::kExperts;
std::mt19937 rng(7919);

void Same(const std::string& name,const Buffer<float>& actual,const Buffer<float>& expected,size_t count) {
  const auto a=actual.Get(),b=expected.Get();
  for (size_t i=0;i<count;++i) if (std::memcmp(&a[i],&b[i],4)) {
    std::fprintf(stderr,"%s row %zu output %zu: %a vs %a\n",name.c_str(),i/kOut,i%kOut,a[i],b[i]);
    std::exit(1);
  }
  for (size_t i=count;i<a.size();++i) if (!std::isnan(a[i])) {
    std::fprintf(stderr,"%s wrote past the last row\n",name.c_str());
    std::exit(1);
  }
}

// Zero patterns of the clamped squared ReLU, then the edge cases.
enum Pattern { kReal, kEmpty, kOne, kFull, kClamp, kSubnormal, kNegativeZero, kPatterns };
const char* const names[]={"real","empty","one","full","clamp","subnormal","negative zero"};
void Fill(float* x,Pattern p,int row) {
  std::fill_n(x,kIn,p==kNegativeZero ? -0.f : 0.f);
  auto value=[] { return float(rng()%65536)/65536.f; };
  if (p==kOne) x[(row*1237+4095)%kIn]=0.75f;
  for (int i=0;i<kIn && p!=kOne;++i) {
    const bool live=rng()%100<17;
    if (p==kReal && live) x[i]=format::ClampedSquare(8*value());
    if (p==kFull) x[i]=.01f+value();
    if (p==kClamp && live) x[i]=rng()%2 ? 256.f : 0x1p-6f;
    if (p==kSubnormal && live) x[i]=ldexpf(1+rng()%127,-133);
    if (p==kNegativeZero && i%5==row%5) x[i]=value();
  }
}

struct Weights {
  std::vector<uint8_t> raw,exponents;
  Buffer<uint8_t> striped,columns,scales;
  Buffer<uint32_t> packed;
  Buffer<const uint8_t*> dense,sparse;
  static std::vector<uint8_t> Codes() {
    std::vector<uint8_t> v(kIn*kOut/2);
    for (auto& b:v) b=rng();
    return v;
  }
  // Mostly palette values. Some words escape, some hold the full tag.
  static std::vector<uint8_t> Exponents() {
    std::vector<uint8_t> v(w2::kScaleCodes);
    for (auto& e:v) e=rng()%997 ? 119+rng()%4 : rng()%9 ? 100+rng()%26 : rng()%3;
    for (int b=0;b<128;++b) for (int r=0;r<16;++r) v[w2::Row(r)*128+b]=122;
    return v;
  }
  static std::vector<const uint8_t*> Table(const uint8_t* w,const void* s) {
    std::vector<const uint8_t*> t(4*kExperts);
    std::fill_n(t.begin()+2*kExperts,kExperts,w);
    std::fill_n(t.begin()+3*kExperts,kExperts,static_cast<const uint8_t*>(s));
    return t;
  }
  Weights() : raw(Codes()),exponents(Exponents()),
      striped(raw),columns(w2_test::RowMajor(raw,[](size_t i){return linear::W2Offset(i);})),scales(exponents),
      packed(expert_scales::Pack<true>(w2::OrderScales(exponents))),
      dense(Table(striped.ptr,scales.ptr)),sparse(Table(columns.ptr,packed.ptr)) {
    // Reorder the checkpoint layout with the load-time kernel.
    const auto expected=w2_test::ColumnMajor(columns.Get());
    Buffer<uint8_t> work(w2::kBytes);
    Buffer<uint8_t*> plane(std::vector<uint8_t*>{columns.ptr});
    NK_CHECK(crucible::nemochonk::kernels::sparse::Reorder(plane.ptr,0,1,work.ptr,nullptr));
    if (columns.Get()!=expected) { std::fprintf(stderr,"load-time order differs\n"); std::exit(1); }
  }
};

void Decode(const Weights& w,int rows,Pattern pattern) {
  const int slots=rows*10;
  std::vector<int> ids(slots);
  std::vector<float> input(size_t(slots)*kIn);
  // One expert takes a route of every row. Others repeat in some rows.
  for (int i=0;i<slots;++i) {
    ids[i]=i%10==0 ? 3 : i%10==9 ? (i%4 ? 500 : -1) : 10*(i%10)+i/10%(i%10);
    // A batch also mixes empty and dense rows with the pattern under test.
    const auto p=pattern==kReal && i%7==6 ? Pattern(i%int(kPatterns)) : pattern;
    Fill(input.data()+size_t(i)*kIn,p,i);
  }
  Buffer<int> route(ids),perm(slots),ordinal(slots);
  Buffer<Tile> tiles(slots);
  Buffer<float> x(input),ref(slots*kOut),y((slots+1)*kOut);
  NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,true,nullptr));
  for (int r=0;r<rows;++r)
    NK_CHECK(ExpertDecode<true>(w.dense.ptr,route.ptr+r*10,1,x.ptr+size_t(r)*10*kIn,ref.ptr+r*10*kOut,true,false,nullptr));
  const std::string name=std::string(names[pattern])+" rows="+std::to_string(rows);
  NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
  NK_CHECK(sparse::Decode(w.sparse.ptr,route.ptr,slots,x.ptr,y.ptr,nullptr));
  Same(name,y,ref,ref.n);
  if (rows>32) return;
  NK_CHECK(GroupRoutes<true>(route.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
  NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
  NK_CHECK(sparse::DecodeGrouped(w.sparse.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr));
  Same(name+" grouped",y,ref,ref.n);
  if (rows>4) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK((sparse::DecodeGrouped<4>(w.sparse.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr)));
    NK_CHECK(sparse::DecodeGroupedWide(w.sparse.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr));
    Same(name+" wide",y,ref,ref.n);
  }
}

// The prompt panel reads the same columns. Compare each tile width with the
// 16-row reference on the striped layout. A pass of eight rows launches the
// sparse kernel only. It must also clear a wide tile of padding routes.
void Prefill(const Weights& w,Pattern pattern,bool brief) {
  const std::vector<int> few{1,2,3,4,5,7,8},many{1,2,3,4,5,7,8,9,16,17,32,48,49,64,96,97,128,131};
  std::vector<int> ids;
  int expert=0;
  for (int count:brief ? few : many) ids.insert(ids.end(),count,expert++);
  ids.insert(ids.end(),brief ? 20 : 1,-1);
  std::shuffle(ids.begin(),ids.end(),rng);
  const int slots=ids.size(),bound=TileBound<128>(slots),reference=TileBound(slots);
  std::vector<float> rows(size_t(slots)*kIn);
  for (int i=0;i<slots;++i) Fill(rows.data()+size_t(i)*kIn,pattern,i);
  Buffer<float> x(rows),ref(slots*kOut),y((slots+1)*kOut);
  NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,true,nullptr));
  Buffer<int> route(ids),perm(slots),ordinal(slots);
  Buffer<Tile> tiles(bound),small(reference);
  NK_CHECK(GroupRoutes(route.ptr,slots,small.ptr,perm.ptr,ordinal.ptr,nullptr));
  linear::TiledKernel<kIn,true,true><<<dim3(kOut/64,reference),128>>>(w.dense.ptr,small.ptr,perm.ptr,x.ptr,ref.ptr,false,slots);
  NK_CHECK(hipGetLastError());
  NK_CHECK((GroupRoutes<false,128>(route.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr)));
  // Gather the routes in strips of 64 inputs, as PackedW1 stores them.
  const auto order=perm.Get();
  const auto prepared=x.Get();
  std::vector<uint16_t> strips(rows.size());
  for (int r=0;r<slots;++r) for (int k=0;k<kIn;++k)
    strips[(size_t(k/64)*slots+r)*64+k%64]=format::Bfloat(prepared[size_t(order[r])*kIn+k]);
  Buffer<uint16_t> packed(strips);
  NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
  linear::PackedW2<<<dim3(kOut/64,bound),128>>>(w.sparse.ptr,tiles.ptr,perm.ptr,packed.ptr,y.ptr,slots,0);
  NK_CHECK(hipGetLastError());
  Same(std::string("prefill ")+names[pattern],y,ref,ref.n);
  // Small tiles take the sparse kernel and the others keep the dense panel. A
  // long pass launches the dense panel only.
  for (int rows:{brief ? 8 : 128,linear::kShortPass,linear::kShortPass+1}) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(sparse::Prompt(w.sparse.ptr,tiles.ptr,perm.ptr,packed.ptr,y.ptr,slots,rows));
    Same("prompt rows="+std::to_string(rows)+" "+names[pattern],y,ref,ref.n);
  }
}
}  // namespace

int main() {
  const Weights w;
  for (int p=0;p<kPatterns;++p) {
    for (int rows:{1,2,3,4,5,8,16,24,32,128}) Decode(w,rows,Pattern(p));
    for (bool brief:{false,true}) Prefill(w,Pattern(p),brief);
  }
  // Bit-exact regression: back queue with > slots/9 wide tiles (22 experts of span 6 + span 16)
  // plus replay spans 5, 8, 9, 16, 17, 32, 33, 64, 65, 155, 320 with distinct slice inputs and invalid IDs.
  auto check_wide = [&](const std::string& label, const std::vector<int>& ids, const std::vector<float>& input) {
    const int slots=int(ids.size()), rows=slots/10;
    Buffer<int> route(ids),perm(slots),ordinal(slots);
    Buffer<Tile> tiles(slots);
    Buffer<float> x(input),ref(slots*kOut),y((slots+1)*kOut);
    NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,true,nullptr));
    for (int r=0;r<rows;++r)
      NK_CHECK(ExpertDecode<true>(w.dense.ptr,route.ptr+r*10,1,x.ptr+size_t(r)*10*kIn,ref.ptr+r*10*kOut,true,false,nullptr));
    NK_CHECK(GroupRoutes<true>(route.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK((sparse::DecodeGrouped<4>(w.sparse.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr)));
    NK_CHECK(sparse::DecodeGroupedWide(w.sparse.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr));
    const auto got=y.Get(), exp=ref.Get();
    for (size_t i=0;i<ref.n;++i) {
      if (!std::isfinite(got[i]) || got[i]!=exp[i]) {
        std::fprintf(stderr,"sparse wide %s mismatch at %zu: %g vs %g\n",label.c_str(),i,got[i],exp[i]);
        std::exit(1);
      }
    }
    for (size_t i=ref.n;i<got.size();++i) if (!std::isnan(got[i])) {
      std::fprintf(stderr,"sparse wide %s wrote past end at %zu\n",label.c_str(),i);
      std::exit(1);
    }
  };
  {
    constexpr int rows=16, slots=rows*10;
    std::vector<int> ids;
    for (int e=0;e<22;++e) ids.insert(ids.end(),6,e);
    ids.insert(ids.end(),16,100);
    ids.insert(ids.end(),slots-int(ids.size()),101);
    std::shuffle(ids.begin(),ids.end(),rng);
    std::vector<float> input(size_t(slots)*kIn);
    for (int i=0;i<slots;++i) Fill(input.data()+size_t(i)*kIn,kReal,i);
    check_wide("back-queue-tail",ids,input);
  }
  for (int span : {5,8,9,16,17,32,33,64,65,155,320}) {
    const int rows=std::max(1,(span+9)/10), slots=rows*10;
    std::vector<int> ids(slots,512);
    for (int i=0;i<span;++i) ids[i]=17;
    std::vector<float> input(size_t(slots)*kIn);
    for (int i=0;i<slots;++i) Fill(input.data()+size_t(i)*kIn,(i%7==0) ? kEmpty : kReal,i*13+span);
    check_wide("span="+std::to_string(span),ids,input);
  }
  std::puts("PASS sparse W2 matches the dense decode and the prefill tile bitwise");
}
