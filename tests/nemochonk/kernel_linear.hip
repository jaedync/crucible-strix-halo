// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/panel.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <string>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;
static std::mt19937 rng(0x1151);

template<class T> std::vector<T> Read(const char* path, size_t n, size_t offset = 0) {
  std::vector<T> v(n);
  if (!std::ifstream(path, std::ios::binary).seekg(offset).read((char*)v.data(), n * sizeof(T))) {
    std::fprintf(stderr, "Failed to read %s\n", path);
    std::exit(1);
  }
  return v;
}

static std::vector<float> Input(int n, float factor) {
  std::vector<float> x(n);
  for (float& z : x) z = (int(rng() % 31) - 15) * factor;
  return x;
}

struct Error {
  float max_abs = 0;
  int different = 0, count = 0;
  unsigned max_ulp = 0;
  void Add(float have, float ref) {
    assert(std::isfinite(have) && std::isfinite(ref));
    max_abs = std::max(max_abs, std::abs(have - ref));
    auto ordered = [](float v) {
      unsigned u = std::bit_cast<unsigned>(v);
      return u & 0x80000000u ? 0u-u : (u | 0x80000000u);
    };
    auto a=ordered(have), b=ordered(ref);
    max_ulp = std::max(max_ulp, a>b ? a-b : b-a);
    different += have != ref;
    ++count;
  }
  void Report(const char* name, int k, int rows, float tol) const {
    std::printf("%s K=%d rows=%d n=%d nonidentical=%d max_ulp=%u max_abs=%.9g\n",name,k,rows,count,different,max_ulp,max_abs);
    assert(count && max_abs <= tol);
  }
};

// Accumulate sequentially, independently of the device reduction and LUT.
static float Dot(const uint8_t* packed, const uint8_t* scale, const float* x, int k) {
  constexpr float lut[] = {0,.5,1,1.5,2,3,4,6, -0.f,-.5,-1,-1.5,-2,-3,-4,-6};
  float sum = 0;
  for (int j = 0; j < k; ++j) {
    int c = (packed[j/2] >> (4*(j%2))) & 15;
    sum = std::fma(std::ldexp(lut[c],scale[j/32]-127),x[j],sum);
  }
  return sum;
}

static void Experts(bool down, int rows, bool real, bool prefill) {
  int n = down ? 768 : 4096, k = down ? 4096 : 768, top = 10, slots = rows*top;
  size_t bytes = n*k/2, off = down ? bytes + bytes/16 : 0;
  std::vector<uint8_t> w(bytes), s(bytes/16);
  if (real) {
    w = Read<uint8_t>("expert",bytes,off);
    s = Read<uint8_t>("expert",bytes/16,off + bytes);
  } else {
    for (auto& c : w) c = rng();
    for (auto& c : s) c = 118 + rng()%4;
  }
  Buffer<uint8_t> dw(w), ds(s);
  // Distinct bases catch dispatch errors without a multi-GB test fixture.
  std::vector<const uint8_t*> table(4*512,nullptr);
  int first = down ? 1024 : 0;
  for (int e=0;e<512;++e) {
    table[first+e] = dw.ptr;
    table[first+512+e] = ds.ptr;
  }
  std::vector<uint8_t> zeros(bytes,0);
  Buffer<uint8_t> dz(zeros);
  table[first+511] = dz.ptr;
  Buffer<const uint8_t*> dt(table);
  std::vector<int> ids(slots);
  for (int i=0;i<slots;++i) ids[i] = i%10 ? (i*73)%41 : 511;
  auto x = Input(k*(down ? slots : rows),real ? 1.f/64 : 1.f/16);
  Buffer<float> dx(x), dy(size_t(slots)*n);
  Buffer<int> di(ids), perm(slots), ordinal(slots);
  Buffer<Tile> groups(TileBound(slots));
  if (prefill) {
    NK_CHECK(GroupRoutes(di.ptr,slots,groups.ptr,perm.ptr,ordinal.ptr,nullptr));
    NK_CHECK(ExpertPrefill(dt.ptr,groups.ptr,perm.ptr,slots,dx.ptr,dy.ptr,down,false,nullptr));
  } else {
    NK_CHECK(ExpertDecode(dt.ptr,di.ptr,rows,dx.ptr,dy.ptr,down,false,nullptr));
  }
  auto out = dy.Get();
  if (prefill) {
    NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
    NK_CHECK(ExpertPrefillLds(dt.ptr,groups.ptr,perm.ptr,slots,dx.ptr,dy.ptr,down,false,nullptr));
    auto tiled = dy.Get();
    NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
    NK_CHECK(ExpertPrefillPacked(dt.ptr,groups.ptr,perm.ptr,slots,dx.ptr,dy.ptr,down,false,nullptr));
    auto fast=dy.Get();
    assert(std::memcmp(fast.data(),tiled.data(),fast.size()*sizeof(float))==0);
    NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
    NK_CHECK(ExpertPanel(dt.ptr,groups.ptr,perm.ptr,slots,dx.ptr,dy.ptr,down,false,nullptr));
    assert(std::memcmp(dy.Get().data(),tiled.data(),tiled.size()*sizeof(float))==0);
    if (!down) {
      Buffer<uint16_t> packed(dy.n), table(linear::kActivationCount);
      NK_CHECK(linear::InitActivationTable(table.ptr));
      NK_CHECK(ExpertPanel(dt.ptr,groups.ptr,perm.ptr,slots,dx.ptr,dy.ptr,false,true,nullptr));
      NK_CHECK(PrepareInput(dy.ptr,dy.ptr,dy.n,true,nullptr));
      const dim3 grid(n/128,TileBound(slots));
      linear::ExpertPanelKernel<768><<<grid,128>>>(dt.ptr,groups.ptr,perm.ptr,dx.ptr,packed.ptr,true,table.ptr,slots);
      NK_CHECK(hipGetLastError());
      const auto prepared=dy.Get();
      const auto compact=packed.Get();
      Buffer<uint16_t> grouped(slots*k);
      linear::GroupInput<<<(slots*k/8+255)/256,256>>>(dx.ptr,grouped.ptr,perm.ptr,slots);
      NK_CHECK(hipGetLastError());
      NK_CHECK(hipMemset(packed.ptr,0xff,packed.n*sizeof(uint16_t)));
      linear::ExpertPanelKernel<768><<<grid,128>>>(dt.ptr,groups.ptr,perm.ptr,grouped.ptr,packed.ptr,true,table.ptr,slots);
      NK_CHECK(hipGetLastError());
      assert(packed.Get()==compact);
      auto order=perm.Get();
      for (int i=0;i<slots;++i)
        for (int j=0;j<n;++j)
          assert(format::Expand(compact[(j/64*slots+i)*64+j%64])==prepared[order[i]*n+j]);
    } else {
      std::vector<uint16_t> packed(x.size());
      auto order=perm.Get();
      for (int i=0;i<slots;++i)
        for (int j=0;j<k;++j)
          packed[(j/64*slots+i)*64+j%64]=format::Bfloat(x[order[i]*k+j]);
      Buffer<uint16_t> src(packed);
      NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
      const dim3 grid(n/64,TileBound(slots));
      linear::TiledKernel<4096,true><<<grid,linear::kNemoThreads>>>(dt.ptr,groups.ptr,perm.ptr,src.ptr,dy.ptr,false,slots);
      NK_CHECK(hipGetLastError());
      assert(std::memcmp(dy.Get().data(),tiled.data(),tiled.size()*sizeof(float))==0);
    }
    Error comparison;
    for (size_t i=0;i<tiled.size();++i) comparison.Add(tiled[i],out[i]);
    comparison.Report("LDS vs register",k,rows,1e-6f);
    out = std::move(tiled);
  }
  Error error;
  for (int i=0;i<slots;++i) {
    for (int j=0;j<n;j+=(rows==1 ? 1 : 127)) {
      const float* src = x.data() + (down ? i : i/top)*k;
      float ref = ids[i]==511 ? 0 : Dot(w.data()+j*k/2,s.data()+j*k/32,src,k);
      error.Add(out[i*n+j],ref);
    }
  }
  error.Report(prefill ? "MX WMMA" : "MX GEMV",k,rows,(real || prefill) ? 1e-6f : 0.f);
}

static void Dense(int k, int n, int rows, bool real) {
  auto x = Input(k*rows,1.f/64);
  auto w = std::vector<uint16_t>(n*k);
  if (real) w = Read<uint16_t>("dense",n*k);
  else for (auto& b : w) b = format::Bfloat((int(rng()%31)-15)/256.f);
  Buffer<float> dx(x),dy((n+3)*rows);
  Buffer<uint16_t> dw(w);
  if (real) {
    auto scales = Read<float>("scales",w.size()/32);
    Buffer<float> ds(scales);
    Buffer<int> bad(std::vector<int>{0});
    NK_CHECK(PrepareDense(dw.ptr,ds.ptr,w.size(),bad.ptr,nullptr));
    assert(!bad.Get()[0]);
    const auto staged = dw.Get();
    for (size_t i=0;i<w.size();++i) {
      w[i] = format::Prepare(w[i],scales[i/32]);
      assert(w[i]==staged[i]);
    }
  }
  if (rows <= 8) NK_CHECK(DenseDecode(dw.ptr,dx.ptr,dy.ptr,rows,n,k,n+3,nullptr));
  else NK_CHECK(DensePrefill(dw.ptr,dx.ptr,dy.ptr,rows,n,k,n+3,nullptr));
  auto out = dy.Get();
  if (rows>8) {
    NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
    NK_CHECK(DensePrefillLds(dw.ptr,dx.ptr,dy.ptr,rows,n,k,n+3,nullptr));
    const auto tiled=dy.Get();
    NK_CHECK(hipMemset(dy.ptr,0xff,dy.n*sizeof(float)));
    NK_CHECK(DensePanel(dw.ptr,dx.ptr,dy.ptr,rows,n,k,n+3,nullptr));
    assert(std::memcmp(dy.Get().data(),tiled.data(),tiled.size()*sizeof(float))==0);
    for (int r=0;r<rows;++r)
      assert(std::memcmp(&tiled[r*(n+3)],&out[r*(n+3)],n*sizeof(float))==0);
  }
  if (rows>1 && rows<=8) {
    for (int r=0;r<rows;++r)
      NK_CHECK(DenseDecode(dw.ptr,dx.ptr+r*k,dy.ptr+r*(n+3),1,n,k,n+3,nullptr));
    auto ar = dy.Get();
    for (int r=0;r<rows;++r)
      assert(std::memcmp(&ar[r*(n+3)],&out[r*(n+3)],n*sizeof(float))==0);
  }
  Error error;
  for (int i=0;i<rows;++i) for (int j=0;j<n;++j) {
    float ref = 0;
    for (int l=0;l<k;++l) ref = std::fma(x[i*k+l],std::bit_cast<float>(unsigned(w[j*k+l])<<16),ref);
    error.Add(out[i*(n+3)+j],ref);
  }
  error.Report(rows<=8 ? "BF16 GEMV" : "BF16 WMMA",k,rows,(real || rows>8) ? 1e-5f : 0.f);
}

static void HeadOrder() {
  // Dense and Huffman must keep the same four 768-column chains.
  std::vector<uint16_t> w(3072);
  w[0]=format::Bfloat(1.f);
  w[8]=format::Bfloat(0x1p-25f);
  w[128]=format::Bfloat(-1.f);
  Buffer<uint16_t> dw(w);
  Buffer<float> x(std::vector<float>(4*3072,1.f)), y(4);
  for (int rows : {1,4}) {
    NK_CHECK(DenseDecode(dw.ptr,x.ptr,y.ptr,rows,1,3072,1,nullptr));
    auto host=y.Get();
    for (int i=0;i<rows;++i) assert(host[i]==0.f);
  }
}

// Cancellation at K=128 makes the rounding point observable at W2.
static void ExactOrder() {
  constexpr int rows=17, k=768, n=4096;
  std::vector<uint8_t> w(n*k/2), scales(n*k/32,127);
  std::vector<uint16_t> bf(32*k);
  for (auto [i,e] : {std::pair{0,-5},{32,-31},{128,-5},{256,-10},{320,-15},{512,-18}}) {
    w[i/2] = i==128 ? 10 : 2;
    scales[i/32] = 127+e;
    bf[i] = format::Bfloat(std::ldexp(i==128 ? -1.f : 1.f,e));
  }
  Buffer<uint8_t> dw(w), ds(scales);
  Buffer<uint16_t> db(bf);
  std::vector<const uint8_t*> table(4*512);
  table[0]=dw.ptr;
  table[512]=ds.ptr;
  Buffer<const uint8_t*> dt(table);
  Buffer<float> x(std::vector<float>(rows*k,1.f)), batch(rows*10*n), one(10*n);
  Buffer<int> ids(std::vector<int>(rows*10,0));
  for (bool fuse : {false,true}) {
    NK_CHECK(ExpertDecode(dt.ptr,ids.ptr,1,x.ptr,one.ptr,false,fuse,nullptr));
    NK_CHECK(ExpertProject(dt.ptr,ids.ptr,rows,x.ptr,batch.ptr,false,fuse,true,{},nullptr));
    auto expected=one.Get(), all=batch.Get();
    assert(expected[0]>0);
    for (int i=0;i<rows;++i)
      assert(std::memcmp(expected.data(),all.data()+i*10*n,10*n*sizeof(float))==0);
  }
  NK_CHECK(DenseDecode(db.ptr,x.ptr,one.ptr,1,32,k,32,nullptr));
  NK_CHECK(DenseProject(db.ptr,x.ptr,batch.ptr,rows,32,k,32,true,nullptr));
  auto expected=one.Get(), all=batch.Get();
  assert(expected[0]>0);
  for (int i=0;i<rows;++i) assert(std::memcmp(expected.data(),all.data()+i*32,32*sizeof(float))==0);
  const char* setting=std::getenv("CRUCIBLE_EXACT");
  const bool exact=setting && std::string(setting)=="1";
  Buffer<int> perm(rows*10), ordinal(rows*10);
  Buffer<Tile> tiles(TileBound(rows*10));
  RouteScratch scratch{tiles.ptr,perm.ptr,ordinal.ptr};
  for (int count:{8,9,16,17}) {
    const auto status=ExpertProject(dt.ptr,ids.ptr,count,x.ptr,batch.ptr,false,false,exact,{},nullptr);
    const bool wmma=!exact && count>16;
    assert(status==(wmma ? hipErrorInvalidValue : hipSuccess));
    NK_CHECK(ExpertProject(dt.ptr,ids.ptr,count,x.ptr,batch.ptr,false,false,exact,scratch,nullptr));
    const auto grouped=batch.Get();
    if (wmma) NK_CHECK(ExpertPrefillLds(dt.ptr,tiles.ptr,perm.ptr,count*10,x.ptr,batch.ptr,false,false,nullptr));
    else NK_CHECK(ExpertDecode(dt.ptr,ids.ptr,count,x.ptr,batch.ptr,false,false,nullptr));
    assert(std::memcmp(grouped.data(),batch.Get().data(),count*10*n*sizeof(float))==0);
    NK_CHECK(DenseProject(db.ptr,x.ptr,batch.ptr,count,32,k,32,exact,nullptr));
    const auto dense=batch.Get();
    if (!exact && count>8) NK_CHECK(DensePrefill(db.ptr,x.ptr,batch.ptr,count,32,k,32,nullptr));
    else NK_CHECK(DenseDecode(db.ptr,x.ptr,batch.ptr,count,32,k,32,nullptr));
    assert(std::memcmp(dense.data(),batch.Get().data(),count*32*sizeof(float))==0);
  }
  std::printf("PASS dispatch exact=%d at rows 8, 9, 16 and 17; cancellation and fused W1 match AR\n",exact);
}

static void SharedRoutes(bool down) {
  const int n=down ? 768 : 4096, k=down ? 4096 : 768;
  std::vector<uint8_t> w(n*k/2), s(n*k/32);
  for (auto& v:w) v=rng();
  for (auto& v:s) v=112+rng()%10;
  Buffer<uint8_t> dw(w), ds(s), zero(std::vector<uint8_t>(w.size(),0));
  std::vector<const uint8_t*> table(2048);
  const int start=down ? 1024 : 0;
  for (int id=0;id<512;++id) {
    table[start+id]=id%3 ? dw.ptr : zero.ptr;
    table[start+512+id]=ds.ptr;
  }
  Buffer<const uint8_t*> dt(table);
  Buffer<float> dx(Input(40*k,.017f)), y(40*n), ref(40*n);
  for (int rows:{2,3,4}) for (int shift:{0,1,6,10}) {
    std::vector<int> ids(10*rows);
    for (int i=0;i<rows*10;++i) ids[i]=i%10+(i/10)*shift;
    Buffer<int> di(ids);
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(ExpertDecode(dt.ptr,di.ptr,rows,dx.ptr,y.ptr,down,!down,nullptr));
    for (int r=0;r<rows;++r)
      NK_CHECK(ExpertDecode(dt.ptr,di.ptr+10*r,1,dx.ptr+r*k*(down?10:1),ref.ptr+r*n*10,down,!down,nullptr));
    assert(std::memcmp(y.Get().data(),ref.Get().data(),n*rows*10*sizeof(float))==0);
  }
  puts("PASS shared and distinct routes, R2..4 match separate AR bitwise");
}

static void ReplayRoutes() {
  constexpr int rows=17, slots=rows*10, n=4096, k=768;
  std::vector<uint8_t> raw(n*k/2,0x22), scales(n*k/32,127);
  // The isolated block must survive. A half conversion before scaling would
  // erase all 32 terms despite meeting a loose absolute-error check.
  std::fill(raw.begin()+16,raw.begin()+k/2,0);
  scales[0]=78;
  Buffer<uint8_t> w(raw), s(scales);
  std::vector<const uint8_t*> table(4*512);
  table[0]=w.ptr;
  table[512]=s.ptr;
  Buffer<const uint8_t*> dt(table);
  Buffer<float> x(std::vector<float>(rows*k,1.f)), y(slots*n);
  Buffer<int> ids(slots), perm(slots), ordinal(slots);
  Buffer<Tile> tiles(TileBound(slots));
  hipStream_t stream;
  NK_CHECK(hipStreamCreate(&stream));
  for (auto project : {ExpertPrefill,ExpertPrefillLds,ExpertPrefillPacked,ExpertPanel}) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    NK_CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
    NK_CHECK(GroupRoutes(ids.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,stream));
    NK_CHECK(project(dt.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,false,false,stream));
    NK_CHECK(hipStreamEndCapture(stream,&graph));
    NK_CHECK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    std::vector<int> src(slots,0);
    for (int pass=0;pass<3;++pass) {
      if (pass==1) { src.front()=-1; src.back()=512; }
      if (pass==2) std::fill(src.begin(),src.end(),-2);
      NK_CHECK(hipMemcpy(ids.ptr,src.data(),slots*sizeof(int),hipMemcpyHostToDevice));
      NK_CHECK(hipGraphLaunch(exec,stream));
      NK_CHECK(hipStreamSynchronize(stream));
      auto out=y.Get();
      for (int i=0;i<slots*n;++i) {
        float dot=i%n ? float(k) : 0x1p-44f;
        assert(out[i]==(src[i/n]==0 ? dot : 0.f));
      }
    }
    NK_CHECK(hipGraphExecDestroy(exec));
    NK_CHECK(hipGraphDestroy(graph));
  }
  NK_CHECK(hipStreamDestroy(stream));
}

static void GroupTest() {
  assert(!TileBound(-1) && !TileBound(40961));
  constexpr int n=70;
  Buffer<int> ids(n+1), perm(n), ord(n);
  Buffer<Tile> tiles(TileBound(n));
  assert(GroupRoutes(ids.ptr,n,tiles.ptr,ids.ptr,ord.ptr,nullptr)==hipErrorInvalidValue);
  assert(GroupRoutes(ids.ptr,n,tiles.ptr,perm.ptr,ids.ptr,nullptr)==hipErrorInvalidValue);
  assert(GroupRoutes(ids.ptr,n,tiles.ptr,perm.ptr,ids.ptr+1,nullptr)==hipErrorInvalidValue);
  assert(GroupRoutes(ids.ptr,n,tiles.ptr,(int*)tiles.ptr,ord.ptr,nullptr)==hipErrorInvalidValue);
  for (int slots : {1,15,16,17,511,512,513,1280,40959,40960}) {
    for (int experts : {1,17,512}) {
      std::vector<int> ids(slots);
      for (int& i : ids) i = int(rng()%experts);
      if (slots>16) ids[rng()%slots] = -1;
      Buffer<int> di(ids), perm(slots), ordinal(slots);
      Buffer<Tile> tasks(TileBound(slots));
      NK_CHECK(GroupRoutes(di.ptr,slots,tasks.ptr,perm.ptr,ordinal.ptr,nullptr));
      auto order = perm.Get();
      std::vector<int> seen(slots,0);
      int next = 0;
      const auto plan=tasks.Get();
      std::vector<int> panel_seen(slots);
      for (int i=0;i<int(plan.size());++i) {
        const auto group=plan[i];
        const int span=linear::PanelSpan(plan.data(),i,int(plan.size()));
        assert(span>=0 && span<=80 && group.first+span<=slots);
        for (int j=0;j<span;++j) {
          const int slot=order[group.first+j];
          assert(slot>=0 && slot<slots && !panel_seen[slot]);
          panel_seen[slot]=1;
          assert((ids[slot]<0 ? 512 : ids[slot])==group.expert);
        }
        if (!group.count) continue;
        assert(group.count>=1 && group.count<=16 && group.first>=0 && group.first<=slots-group.count);
        for (int j=0;j<group.count;++j) {
          int slot = order[group.first+j];
          assert(slot>=0 && slot<slots && !seen[slot]);
          assert((ids[slot]<0 ? 512 : ids[slot])==group.expert);
          seen[slot] = 1;
          ++next;
        }
      }
      assert(next==slots && seen==panel_seen);
    }
  }
}

static void ActivationTest() {
  auto x = Input(4096,.025f);
  std::fill_n(x.begin(),32,0.f);
  x[64] = 448.f;
  x[96] = 450.f;
  for (bool mx : {false,true}) {
    Buffer<float> device(x);
    NK_CHECK(PrepareInput(device.ptr,device.ptr,x.size(),mx,nullptr));
    auto y = device.Get();
    for (size_t j=0;j<x.size();j+=32) {
      float peak=0;
      for (int i=0;i<32;++i) peak=std::max(peak,std::abs(format::Expand(format::Bfloat(x[j+i]))));
      float s=peak>0 ? std::exp2(std::ceil(std::log2(double(peak)/448.))) : 1.f;
      for (int i=0;i<32;++i) {
        uint16_t raw = format::Bfloat(x[j+i]);
        assert(y[j+i]==format::Expand(mx ? format::Prepare(raw,s) : raw));
      }
    }
  }
}

static void PrepareTest() {
  std::vector<uint16_t> w(4096);
  for (auto& v : w) v = format::Bfloat((int(rng()%4001)-2000)*0x1p-14f);
  std::vector<float> scales(w.size()/32);
  for (auto& v : scales) v = std::ldexp(1.f,int(rng()%16)-16);
  Buffer<uint16_t> dw(w);
  Buffer<float> ds(scales);
  Buffer<int> bad(std::vector<int>{0});
  NK_CHECK(PrepareDense(dw.ptr,ds.ptr,w.size(),bad.ptr,nullptr));
  auto v = dw.Get();
  assert(!bad.Get()[0]);
  for (size_t i=0;i<v.size();++i) assert(v[i]==format::Prepare(w[i],scales[i/32]));
  NK_CHECK(hipMemset(ds.ptr,0,sizeof(float)));
  NK_CHECK(PrepareDense(dw.ptr,ds.ptr,w.size(),bad.ptr,nullptr));
  assert(bad.Get()[0]);
}

// Every nonnegative finite BF16 up to the activation cap, with each
// attainable group scale. Exercise ties and E4M3 subnormals on the device.
__global__ void CheckRounding(int* failures) {
  int raw=blockIdx.x*256+threadIdx.x, biased=blockIdx.y;
  if (raw>0x4380) return;
  float scale=format::Scale(biased);
  if (format::Expand(raw)>448.f*scale) return;
  if (linear::RoundActivated(raw,biased)!=format::Prepare(raw,scale)) atomicAdd(failures,1);
}

int main(int argc, char** argv) {
  Buffer<int> failures(std::vector<int>{0});
  CheckRounding<<<dim3(68,128),256>>>(failures.ptr);
  NK_CHECK(hipGetLastError());
  assert(!failures.Get()[0]);
  bool real = argc==2 && std::string(argv[1])=="--native";
  HeadOrder();
  ExactOrder();
  ActivationTest();
  SharedRoutes(false);
  SharedRoutes(true);
  ReplayRoutes();
  GroupTest();
  PrepareTest();
  for (bool down : {false,true}) {
    for (int r : {1,2,3,4,5,6,7,8}) Experts(down,r,real,false);
    Experts(down,17,real,true);
    Experts(down,135,real,true);
    Experts(down,181,real,true);
    Experts(down,277,real,true);
    Experts(down,363,real,true);
  }
  for (int rows : {1,2,3,4,8,35,65}) {
    Dense(3072,256,rows,real);
    Dense(12288,72,rows,false);
  }
  NK_CHECK(hipDeviceSynchronize());
}
