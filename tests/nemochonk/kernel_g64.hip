// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/g64.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;

// Check the stored scale and every signed code independently of device unpack.
template<bool Four>
static void CheckMatrix(int n, int k) {
  constexpr int limit = Four ? 7 : 127;
  std::mt19937 rng(k+n);
  std::vector<uint16_t> w(n*k);
  std::vector<float> x(128*k);
  for (size_t j=64;j<w.size();++j) w[j]=format::Bfloat((int(rng()%1025)-512)/256.f);
  for (float& z:x) z=(int(rng()%33)-16)/16.f;
  Buffer<uint16_t> dw(w), scales(w.size()/64);
  Buffer<uint8_t> codes(w.size()/(Four ? 2 : 1));
  Buffer<int> bad(std::vector<int>{0});
  Buffer<float> dx(x), dy(128*n);
  g64::Matrix a{codes.ptr,scales.ptr,n,k,!Four && k==3072 && n%128==0};
  NK_CHECK(g64::Pack<Four>(dw.ptr,a,bad.ptr));
  assert(!bad.Get()[0]);
  const auto q=codes.Get();
  const auto s=scales.Get();
  std::vector<float> dense(w.size());
  for (int j=0;j<n*k;j+=64) {
    float peak=0;
    for (int t=0;t<64;++t) peak=std::max(peak,std::abs(format::Expand(w[j+t])));
    const float scale=format::Expand(format::Bfloat(peak/limit));
    const int row=j/k, col=j%k;
    const int off=k==4096 ? ((row/64*32+col/128)*64+row%64)*128+col%128 : j;
    assert(format::Expand(s[off/64])==scale);
    for (int t=0;t<64;++t) {
      const int want=scale ? std::clamp(int(std::nearbyint(format::Expand(w[j+t])/scale)),-limit,limit) : 0;
      const int u=(a.panel ? ((row/32*48+col/64)*32+row%32)*64 : off)+t;
      const int bits=Four ? (q[u/2]>>(4*(u%2)))&15 : q[u];
      assert((bits>limit ? bits-2*(limit+1) : bits)==want);
      dense[j+t]=scale*want;
    }
  }
  if (!Four && n%128==0 && (a.panel || k==4096 || k==12288)) {
    Buffer<uint16_t> packed(x.size());
    NK_CHECK(g64::Project<true>(a,dx.ptr,dy.ptr,128));
    auto expected=dy.Get();
    NK_CHECK(hipMemset(dy.ptr,0,dy.n*sizeof(float)));
    NK_CHECK(g64::ProjectPanel(a,dx.ptr,dy.ptr,128,packed.ptr));
    assert(dy.Get()==expected);
    Buffer<float> prepared(x.size());
    linear::InputKernel<true><<<x.size()/256,256>>>(dx.ptr,prepared.ptr,x.size(),true);
    NK_CHECK(hipGetLastError());
    NK_CHECK(g64::Project<true>(a,prepared.ptr,dy.ptr,128));
    expected=dy.Get();
    NK_CHECK(hipMemset(dy.ptr,0,dy.n*sizeof(float)));
    NK_CHECK((g64::ProjectPanel<true,true>(a,dx.ptr,dy.ptr,128,packed.ptr)));
    assert(dy.Get()==expected);
  }
  // Use non-integer inputs so a different accumulation order in the
  // two-column verifier cannot hide behind exactly representable sums.
  if (a.panel) {
    std::vector<float> probe(4*k);
    for (auto& v:probe) v=(int(rng()%8193)-4096)/4097.f;
    Buffer<float> input(probe), pair(4*n), single(n);
    NK_CHECK(g64::Project<false>(a,input.ptr,pair.ptr,4));
    const auto batch=pair.Get();
    for (int r=0;r<4;++r) {
      g64::Q8G64Decode<1,false,3072,true><<<n/linear::kWaves,linear::kNemoThreads>>>(
          a,input.ptr+r*k,single.ptr);
      NK_CHECK(hipGetLastError());
      auto expected=single.Get();
      assert(std::equal(expected.begin(),expected.end(),batch.begin()+r*n));
    }
  }
  std::vector<float> singles;
  for (int m:{1,2,3,4,67,128}) {
    if constexpr (Four) {
      if (m>1) break;
      NK_CHECK(g64::Draft(a,dx.ptr,dy.ptr));
    } else NK_CHECK(g64::Project<false>(a,dx.ptr,dy.ptr,m));
    auto y=dy.Get();
    for (int r=0;r<m;++r) {
      if (m==4) {
        NK_CHECK(g64::Project<false>(a,dx.ptr+r*k,dy.ptr,1));
        singles=dy.Get();
      }
      for (int i=0;i<n;++i) {
        double expected=0;
        for (int j=0;j<k;++j) {
          float z=dense[i*k+j];
          if (m>4) z=format::Expand(format::Bfloat(z));
          expected+=double(x[r*k+j])*z;
        }
        assert(std::abs(y[r*n+i]-expected)<0.002);
        if (m==4) assert(y[r*n+i]==singles[i]);
      }
    }
  }
  std::printf("PASS Q%d_G64 n=%d k=%d\n",Four ? 4 : 8,n,k);
}

int main() {
  for (int k:{768,1536,3072,4096,6144,12288}) CheckMatrix<false>(k==4096 ? 128 : 73,k);
  CheckMatrix<false>(256,3072);
  CheckMatrix<false>(128,12288);
  CheckMatrix<true>(73,3072);
}
