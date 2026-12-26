// SPDX-License-Identifier: Apache-2.0
// Standalone gfx1151 check. Compare the full FP32 bit patterns, not tolerances.
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/g64.h"
#include "../../engine/model/nemochonk/kernels/batch_decode.h"
#include "../../engine/model/nemochonk/kernels/sparse_decode.h"
#include "w2_fixture.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <random>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;

static std::mt19937 rng(4357);

static std::vector<float> Input(int count) {
  std::vector<float> x(count);
  for (auto& v:x) v=(int(rng()%8193)-4096)/4097.f;
  return x;
}

static void Check(const Buffer<float>& actual, const std::vector<float>& ref, int count) {
  const auto got=actual.Get();
  assert(std::memcmp(got.data(),ref.data(),count*sizeof(float))==0);
  // Poison a guard row after the last live row. No masked store may reach it.
  for (size_t i=count;i<got.size();++i) assert(std::isnan(got[i]));
}

template<bool Round>
static void Projection(int bits, int n, int k, bool panel=false) {
  std::vector<uint8_t> codes(n*k*bits/8);
  for (auto& v:codes) v=rng();
  std::vector<uint16_t> scales(n*k/(bits==8 ? 64 : 32));
  for (auto& v:scales) v=format::Bfloat((int(rng()%513)-256)/257.f);
  Buffer<uint8_t> dw(codes);
  Buffer<uint16_t> ds(scales);
  Buffer<float> x(Input(32*k)), y(33*n), one(32*n);
  g64::Matrix a{dw.ptr,ds.ptr,n,k,panel,bits};
  for (int r=0;r<32;++r) NK_CHECK(g64::Project<Round>(a,x.ptr+r*k,one.ptr+r*n,1));
  if (bits>=4 && bits<=6) {
    // The backing buffer includes the second column. A logical row with
    // odd width must fail before a paired low-bit load or store.
    auto odd=a;
    --odd.n;
    for (int rows : {7,12,32})
      assert(g64::Project<Round>(odd,x.ptr,y.ptr,rows,false,true)==hipErrorInvalidValue);
  }
  const auto expected=one.Get();
  for (int rows=1;rows<=32;++rows) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(g64::Project<Round>(a,x.ptr,y.ptr,rows,false,true));
    Check(y,expected,rows*n);
  }
}

template<int Bits,bool Activate>
static void PreparedProjection(int k) {
  constexpr int n=128;
  std::vector<uint8_t> codes(n*k*Bits/8);
  for (auto& v:codes) v=rng();
  Buffer<uint8_t> weights(codes);
  Buffer<uint16_t> scales(std::vector<uint16_t>(n*k/32,format::Bfloat(.117f)));
  Buffer<float> x(Input(32*k)),work(32*k),y(33*n),ref(32*n);
  g64::Matrix a{weights.ptr,scales.ptr,n,k,false,Bits};
  linear::InputKernel<Activate><<<32*k/256,256>>>(x.ptr,work.ptr,32*k,true);
  NK_CHECK(hipGetLastError());
  for (int i=0;i<32;++i) NK_CHECK(g64::Project<true>(a,work.ptr+i*k,ref.ptr+i*n,1));
  const auto expected=ref.Get();
  for (int rows:{8,9,12,16,17,31,32}) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK((g64::PreparedBatch<Bits,Activate>(a,x.ptr,y.ptr,rows,work.ptr)));
    Check(y,expected,rows*n);
  }
}

static void WideBf(int bits) {
  constexpr int k=3072, n=256;
  auto data=Input(32*k);
  for (auto& v:data) v=format::Expand(format::Bfloat(v));
  std::vector<uint8_t> codes(n*k*bits/8);
  for (auto& v:codes) v=rng();
  Buffer<float> x(data), y(33*n), one(32*n);
  Buffer<uint32_t> work(32*k/2);
  Buffer<uint8_t> w(codes);
  Buffer<uint16_t> s(std::vector<uint16_t>(n*k/32,format::Bfloat(.117f)));
  g64::Matrix a{w.ptr,s.ptr,n,k,false,bits};
  for (int r=0;r<32;++r) NK_CHECK(g64::Project<false>(a,x.ptr+r*k,one.ptr+r*n,1));
  auto ref=one.Get();
  for (int m=7;m<=32;++m) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(g64::ProjectBf(a,x.ptr,y.ptr,m,work.ptr,false));
    Check(y,ref,m*n);
  }
}

// The precision boundary must not change the row pitch or expose a
// neighboring row when the batch ends inside a slice.
static void SplitHead() {
  constexpr int k=3072, first=128, high=256, low=384, n=high+low;
  auto input=Input(32*k);
  for (auto& v:input) v=format::Expand(format::Bfloat(v));
  std::vector<uint8_t> codes(n*k);
  for (auto& v:codes) v=rng();
  Buffer<uint8_t> w(codes);
  Buffer<uint16_t> scale(std::vector<uint16_t>(n*k/32,format::Bfloat(.117f)));
  Buffer<float> x(input), ref(32*n), output(33*n);
  Buffer<uint32_t> work(32*k/2);
  g64::Matrix a{w.ptr,scale.ptr,high,k}, b{w.ptr+high*k,scale.ptr+high*k/64,low,k,false,6};
  for (int r=0;r<32;++r) {
    NK_CHECK(g64::Project<false>(a,x.ptr+r*k,ref.ptr+r*n,1));
    NK_CHECK(g64::Project<false>(b,x.ptr+r*k,ref.ptr+r*n+high,1));
  }
  auto expected=ref.Get();
  for (int m=1;m<=32;++m) {
    NK_CHECK(hipMemset(output.ptr,0xff,output.n*4));
    NK_CHECK(g64::Readout(a,b,x.ptr,output.ptr,m,work.ptr));
    Check(output,expected,m*n);
  }
  NK_CHECK(hipMemset(output.ptr,0xff,output.n*4));
  NK_CHECK(g64::DraftBands(a,b,x.ptr,output.ptr,ref.ptr,first,8));
  auto values=output.Get();
  for (int r=0;r<8;++r) for (int j=first;j<n;j+=32) {
    auto start=expected.begin()+r*n+j;
    int selected=int(std::max_element(start,start+32)-start);
    for (int i=0;i<32;++i) assert(values[r*n+j+i]==(i==selected ? start[i] : -INFINITY));
  }
}

static void DraftHeads() {
  constexpr int k=3072,n=384,prefix=128;
  std::vector<uint8_t> raw(n*k);
  for (auto& v:raw) v=rng();
  std::vector<float> scores(8*n);
  for (auto& v:scores) v=float(rng()%8);
  Buffer<float> prior(scores), x(Input(8*k)), y(9*n), one(8*n);
  Buffer<uint8_t> codes(raw);
  Buffer<uint16_t> scales(std::vector<uint16_t>(n*k/64,format::Bfloat(0.17f)));
  g64::Matrix a{codes.ptr,scales.ptr,prefix,k}, b{codes.ptr,scales.ptr,n,k};
  for (int r=0;r<8;++r) {
    NK_CHECK(g64::Draft(a,x.ptr+r*k,one.ptr+r*n));
    NK_CHECK(g64::DraftTail(b,x.ptr+r*k,one.ptr+r*n,prior.ptr+r*n,prefix));
  }
  const auto expected=one.Get();
  for (int rows=1;rows<=8;++rows) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(g64::Draft(a,x.ptr,y.ptr,rows,n));
    NK_CHECK(g64::DraftTail(b,x.ptr,y.ptr,prior.ptr,prefix,rows));
    Check(y,expected,rows*n);
  }
}

// Expand the compact plan for the original 16-row reference kernels.
// Check that padding and real routes each occur once, independent of atomics.
static std::vector<Tile> ReferenceTiles(const std::vector<Tile>& plan,const std::vector<int>& perm,
                                        const std::vector<int>& routes) {
  constexpr int padding=linear::kExperts;
  auto bucket=[](int id){return unsigned(id)<linear::kExperts ? id : linear::kExperts;};
  std::vector<int> seen(routes.size()),remaining(padding+1);
  for (auto id:routes) ++remaining[bucket(id)];
  std::vector<Tile> ref;
  for (auto tile:plan) {
    if (!tile.span) continue;
    assert(unsigned(tile.expert)<=padding && tile.count==tile.span);
    assert(tile.span==std::min(128,remaining[tile.expert]));
    for (int i=0;i<tile.span;++i) {
      const int slot=perm.at(tile.first+i),id=routes.at(slot);
      assert(bucket(id)==tile.expert);
      ++seen.at(slot);
    }
    remaining[tile.expert]-=tile.span;
    for (int i=0;i<tile.span;i+=16) {
      int count=std::min(16,tile.span-i);
      ref.push_back({tile.expert,tile.first+i,count,count});
    }
  }
  for (int n:remaining) assert(n==0);
  for (int n:seen) assert(n==1);
  return ref;
}

static void CompactPlans() {
  std::mt19937 gen(349);
  for (int slots:{1,127,128,129,512,513,514,20480,40960}) {
    for (int experts:{1,13,512}) {
      std::vector<int> routes(slots);
      for (int& id:routes) id=gen()%experts;
      for (int i=0;i<slots;i+=131) routes[i]=700;
      Buffer<int> ids(routes),perm(slots),ordinal(slots);
      Buffer<Tile> tiles(TileBound<128>(slots));
      NK_CHECK((GroupRoutes<false,128>(ids.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr)));
      ReferenceTiles(tiles.Get(),perm.Get(),routes);
    }
  }
}

// Compare both production panels with the original kernels on incomplete
// strips, merged panels, padding IDs and consecutive full panels. A short
// prompt has at most 16 routes for each expert and never uses the W1 panel.
static void PrefillExperts(ExpertTable table,ExpertTable packed,bool down,bool few=false) {
  const int k=down ? 4096 : 768;
  std::vector<int> routes;
  int expert=1;
  const std::vector<int> small{1,2,3,7,8,9,15,16},
      many{1,16,17,32,33,48,49,64,65,79,80,81,95,96,97,111,112,113,127,128,129,253,509};
  for (int count:few ? small : many)
    routes.insert(routes.end(),count,expert++);
  routes.insert(routes.end(),135,-1);
  std::shuffle(routes.begin(),routes.end(),rng);
  const int slots=routes.size(),bound=TileBound<128>(slots);
  Buffer<int> ids(routes),perm(slots),ordinal(slots);
  Buffer<Tile> tiles(bound);
  NK_CHECK((GroupRoutes<false,128>(ids.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr)));
  Buffer<Tile> ref_tiles(ReferenceTiles(tiles.Get(),perm.Get(),routes));
  std::vector<uint16_t> data(slots*k);
  for (auto& v:data) v=format::Bfloat((int(rng()%8193)-4096)/4097.f);
  Buffer<uint16_t> x(data);
  if (down) {
    Buffer<float> ref(slots*768),out(ref.n+768);
    NK_CHECK(hipMemset(out.ptr,0xff,out.n*sizeof(float)));
    const dim3 grid(12,bound);
    linear::TiledKernel<4096,true,true><<<dim3(12,ref_tiles.n),128>>>(table,ref_tiles.ptr,perm.ptr,x.ptr,ref.ptr,false,slots);
    NK_CHECK(hipGetLastError());
    linear::PackedW2<<<grid,128>>>(packed,tiles.ptr,perm.ptr,x.ptr,out.ptr,slots,0);
    NK_CHECK(hipGetLastError());
    Check(out,ref.Get(),ref.n);
  } else {
    Buffer<uint16_t> activation(linear::kActivationCount),ref(slots*4096+4096),out(ref.n);
    NK_CHECK(linear::InitActivationTable(activation.ptr));
    // Both kernels leave the padding routes intact. W2 never reads them.
    NK_CHECK(hipMemset(ref.ptr,0xff,ref.n*sizeof(uint16_t)));
    NK_CHECK(hipMemset(out.ptr,0xff,out.n*sizeof(uint16_t)));
    const dim3 grid(32,bound);
    linear::ExpertPanelKernel<768><<<dim3(32,ref_tiles.n),128>>>(table,ref_tiles.ptr,perm.ptr,x.ptr,ref.ptr,true,activation.ptr,slots);
    NK_CHECK(hipGetLastError());
    linear::PackedW1<true><<<grid,128>>>(packed,tiles.ptr,x.ptr,out.ptr,activation.ptr,slots,0);
    NK_CHECK(hipGetLastError());
    assert(ref.Get()==out.Get());
    // A long pass launches the wide kernel only.
    for (int rows:{few ? 16 : 512,linear::kShortPass,linear::kShortPass+1}) {
      NK_CHECK(hipMemset(out.ptr,0xff,out.n*sizeof(uint16_t)));
      NK_CHECK(brief::First(packed,tiles.ptr,x.ptr,out.ptr,activation.ptr,slots,rows));
      assert(ref.Get()==out.Get());
    }
  }
}

static void Experts(bool down) {
  const int n=down ? 768 : 4096, k=down ? 4096 : 768;
  std::vector<uint8_t> raw(n*k/2), exponents(n*k/32);
  for (auto& v:raw) v=rng();
  for (auto& v:exponents) v=119+rng()%4;
  // Force tag collisions and raw blocks next to packed blocks in both
  // projections. Include the subnormal scale and the last scale in a row.
  for (size_t i=0;i<exponents.size();i+=113) exponents[i]=i%2 ? 0 : 109;
  exponents.back()=125;
  if (down) {
    std::fill_n(exponents.begin()+16,16,122);
    // Force different even and odd exponents in every escape position.
    // Alternate raw and packed runs across a complete W2 row.
    for (int i=0;i<128;++i) exponents[128+i]=i/16%2 ? 119+i%4 : 109+i%16;
  } else {
    // Cross both boundaries of the two W1 scale words with distinct escapes.
    for (int i=0;i<48;++i) exponents[24+i]=i/12%3 ? 119+i%4 : 109+i%12;
  }
  const auto codes=down ? expert_scales::Pack<true>(w2::OrderScales(exponents)) : expert_scales::Pack<false>(exponents);
  Buffer<uint32_t> encoded(codes);
  Buffer<uint8_t> w(raw), s(exponents), zero(std::vector<uint8_t>(raw.size()));
  std::vector<const uint8_t*> planes(4*512);
  const int base=down ? 1024 : 0;
  for (int id=0;id<512;++id) {
    planes[base+id]=id%3 ? w.ptr : zero.ptr;
    planes[base+512+id]=s.ptr;
  }
  Buffer<const uint8_t*> table(planes);
  // Packed W2 has columns in place of rows. Both tables hold equal weights.
  Buffer<uint8_t> columns(down ? w2_test::ColumnMajor(w2_test::RowMajor(raw,[](size_t i){return linear::W2Offset(i);})) : raw);
  for (int id=0;id<512;++id) {
    if (planes[base+id]==w.ptr) planes[base+id]=columns.ptr;
    planes[base+512+id]=reinterpret_cast<const uint8_t*>(encoded.ptr);
  }
  Buffer<const uint8_t*> packed(planes);
  PrefillExperts(table.ptr,packed.ptr,down);
  if (!down) PrefillExperts(table.ptr,packed.ptr,down,true);
  Buffer<float> x(Input(320*k)), y(321*n), one(320*n);
  Buffer<int> perm(320), ordinal(320);
  Buffer<Tile> tiles(TileBound(320));
  for (int rows:{1,2,3,4,5,6,7,8,9,13,16,17,23,31,32}) {
    const int slots=rows*10;
    std::vector<int> routes(slots);
    for (int r=0;r<rows;++r) for (int j=0;j<10;++j) {
      // Rotate the rank. Repeat one expert across all rows and others less often.
      routes[r*10+(j+r)%10]=j==0 ? 1 : j==9 ? -1 : 10+j+10*(r%(j+1));
    }
    // Exercise singleton groups, a partial queue, and duplicates in a replay.
    if (rows==6) for (int i=0;i<slots;++i) routes[i]=i;
    if (rows==31) for (int i=0;i<slots/2;++i) routes[i]=2;
    Buffer<int> ids(routes);
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(GroupRoutes<true>(ids.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
    const auto plan=tiles.Get();
    int covered=0;
    for (int i=0;i<slots;++i) {
      const auto& t=plan[i];
      if (t.span>4) assert(i>=slots-slots/5);
      covered+=t.span;
    }
    assert(covered==slots);
    for (int r=0;r<rows;++r)
      NK_CHECK(ExpertDecode<true>(table.ptr,ids.ptr+10*r,1,x.ptr+r*k*(down ? 10 : 1),one.ptr+10*r*n,down,!down,nullptr));
    const auto ref=one.Get();
    if (rows<=4) {
      if (down) NK_CHECK(sparse::Decode(packed.ptr,ids.ptr,slots,x.ptr,y.ptr,nullptr));
      else NK_CHECK((ExpertDecode<true,2,true>(packed.ptr,ids.ptr,rows,x.ptr,y.ptr,false,true,nullptr)));
      Check(y,ref,slots*n);
      NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    }
    for (bool compact:{false,true}) {
      auto project=compact ? ExpertDecodeGrouped<true,2,true> : ExpertDecodeGrouped<true>;
      if (compact && down) NK_CHECK(sparse::DecodeGrouped(packed.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr));
      else NK_CHECK(project(compact ? packed.ptr : table.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,down,!down,nullptr));
      Check(y,ref,slots*n);
      NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    }
    // Verify hybrid W1 (<=4 scalar + >4 wide scalar LaunchGroupedW1Wide) matches AR bitwise.
    if (!down && rows>4) {
      using namespace linear;
      const dim3 grid(4096/(kWaves*2),(slots+3)/4);
      GroupedDecodeKernel<768,4096,false,4,2,true><<<grid,kNemoThreads>>>(
          packed.ptr,tiles.ptr,perm.ptr,x.ptr,y.ptr,true,slots);
      NK_CHECK(hipGetLastError());
      NK_CHECK(LaunchGroupedW1Wide(packed.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,nullptr));
      const auto got=y.Get();
      for (int i=0;i<slots*n;++i) {
        if (!std::isfinite(got[i]) || got[i]!=ref[i]) {
          std::fprintf(stderr,"LaunchGroupedW1Wide rows=%d idx=%d: %g vs %g\n",rows,i,got[i],ref[i]);
          std::exit(1);
        }
      }
      for (size_t i=size_t(slots)*n;i<got.size();++i) if (!std::isnan(got[i])) {
        std::fprintf(stderr,"LaunchGroupedW1Wide rows=%d wrote past end\n",rows);
        std::exit(1);
      }
      NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    }
  }
  // H3/M1 replay-span regression: repeated expert IDs at exact spans 33, 64, 65, 155, and 320
  // with distinct per-slice input values, zero routes, and invalid expert padding.
  if (!down) {
    for (int span : {33,64,65,155,320}) {
      const int rows=std::max(1,(span+9)/10), slots=rows*10;
      std::vector<int> routes(slots,512);
      for (int i=0;i<span;++i) routes[i]=2;
      if (span<slots) routes[span]=0;
      std::vector<float> hx(size_t(rows)*k);
      for (int r=0;r<rows;++r) {
        // Vary magnitude and sign distinctly across every slice boundary (32 routes = 3..4 rows).
        const float bias=(r%2 ? 0.25f : -0.25f)*float(1+(r%7));
        for (int j=0;j<k;++j) hx[size_t(r)*k+j]=(r%5==0) ? 0.f : (bias+0.01f*float((r*17+j)%29-14));
      }
      Buffer<float> dx(hx), dy((slots+1)*n), done(slots*n);
      NK_CHECK(PrepareInput(dx.ptr,dx.ptr,dx.n,true,nullptr));
      Buffer<int> dids(routes);
      NK_CHECK(GroupRoutes<true>(dids.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
      {
        const auto plan=tiles.Get();
        bool saw_span=false;
        for (int i=0;i<slots;++i) if (plan[i].expert==2 && plan[i].span==span) saw_span=true;
        assert(saw_span);
      }
      for (int r=0;r<rows;++r)
        NK_CHECK(ExpertDecode<true>(table.ptr,dids.ptr+10*r,1,dx.ptr+size_t(r)*k,done.ptr+size_t(r)*10*n,false,true,nullptr));
      const auto ref=done.Get();
      NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
      using namespace linear;
      GroupedDecodeKernel<768,4096,false,4,2,true><<<dim3(4096/(kWaves*2),(slots+3)/4),kNemoThreads>>>(
          packed.ptr,tiles.ptr,perm.ptr,dx.ptr,dy.ptr,true,slots);
      NK_CHECK(hipGetLastError());
      NK_CHECK(LaunchGroupedW1Wide(packed.ptr,tiles.ptr,perm.ptr,slots,dx.ptr,dy.ptr,nullptr));
      const auto got=dy.Get();
      for (int i=0;i<slots*n;++i) {
        if (!std::isfinite(got[i]) || got[i]!=ref[i]) {
          std::fprintf(stderr,"W1 replay span=%d idx=%d: %g vs %g\n",span,i,got[i],ref[i]);
          std::exit(1);
        }
      }
      for (size_t i=size_t(slots)*n;i<got.size();++i) if (!std::isnan(got[i])) {
        std::fprintf(stderr,"W1 replay span=%d wrote past end\n",span);
        std::exit(1);
      }
    }
  }
}

int main() {
  for (int bits:{4,5,6}) {
    Projection<false>(bits,128,3072);
    Projection<true>(bits,128,4096);
  }
  Projection<false>(8,73,768);
  Projection<true>(8,128,4096);
  Projection<false>(8,128,3072,true);
  Projection<true>(8,128,3072,true);
  Projection<false>(8,257,3072);
  Projection<true>(5,128,12288);
  SplitHead();
  PreparedProjection<5,false>(3072);
  PreparedProjection<5,true>(4096);
  PreparedProjection<5,true>(12288);
  PreparedProjection<6,false>(4096);
  WideBf(4);
  WideBf(8);
  DraftHeads();
  CompactPlans();
  Experts(false);
  Experts(true);
  std::puts("PASS batched projections, draft heads and grouped experts match AR bitwise");
}
