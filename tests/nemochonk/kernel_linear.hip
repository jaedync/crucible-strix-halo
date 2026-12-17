// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "engine/model/nemochonk/kernels/prefill.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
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
  Error error;
  for (int i=0;i<rows;++i) for (int j=0;j<n;++j) {
    float ref = 0;
    for (int l=0;l<k;++l) ref = std::fma(x[i*k+l],std::bit_cast<float>(unsigned(w[j*k+l])<<16),ref);
    error.Add(out[i*(n+3)+j],ref);
  }
  error.Report(rows<=8 ? "BF16 GEMV" : "BF16 WMMA",k,rows,(real || rows>8) ? 1e-5f : 0.f);
}

static void GroupTest() {
  assert(!TileBound(-1) && !TileBound(40961));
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
      for (auto group : tasks.Get()) {
        if (!group.count) continue;
        assert(group.count>=1 && group.count<=16 && group.first>=0 && group.first<=slots-group.count);
        for (int j=0;j<group.count;++j) {
          int slot = order[group.first+j];
          assert(slot>=0 && slot<slots && ids[slot]==group.expert && !seen[slot]);
          seen[slot] = 1;
          ++next;
        }
      }
      assert(next==slots-(slots>16));
      for (int i=0;i<slots;++i) assert(seen[i]==(ids[i]>=0));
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

int main(int argc, char** argv) {
  bool real = argc==2 && std::string(argv[1])=="--native";
  ActivationTest();
  GroupTest();
  PrepareTest();
  for (bool down : {false,true}) {
    for (int r : {1,2,3,4,5,6,7,8}) Experts(down,r,real,false);
    Experts(down,135,real,true);
  }
  for (int rows : {1,4,8,35}) {
    Dense(3072,256,rows,real);
    Dense(12288,72,rows,false);
  }
  NK_CHECK(hipDeviceSynchronize());
}
