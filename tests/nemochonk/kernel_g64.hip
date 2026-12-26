// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/g64.h"
#include "../../engine/model/nemochonk/kernels/head_screen.h"
#include "../../engine/model/nemochonk/trunk_device.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <random>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;

// Poison the entire unused suffix, including the next tile. Check bytes
// rather than float equality so signed zero and NaN payloads matter.
template<class T>
static void CheckOutput(const Buffer<T>& out,const std::vector<T>& ref,size_t count) {
  const auto got=out.Get();
  assert(count<=ref.size() && count<got.size());
  assert(!std::memcmp(got.data(),ref.data(),count*sizeof(T)));
  const auto* bytes=reinterpret_cast<const uint8_t*>(got.data());
  for (size_t i=count*sizeof(T);i<got.size()*sizeof(T);++i) assert(bytes[i]==0xa5);
}

template<class T>
static void Poison(const Buffer<T>& buffer) {
  NK_CHECK(hipMemset(buffer.ptr,0xa5,buffer.n*sizeof(T)));
}

// Project with the row-major prefill reduction, not the small GEMV tree.
// Three column tiles catch a truncated 512-row swizzle even at one row.
static void CheckPartialPanels(int bits,int k) {
  constexpr int n=384, max_rows=2049;
  std::mt19937 rng(k+bits);
  std::vector<uint8_t> codes(n*k*bits/8);
  std::vector<uint16_t> scales(n*k/(bits==8 ? 64 : 32));
  std::vector<float> input(max_rows*k);
  for (auto& x:input) x=(int(rng()%257)-128)/128.f;
  for (auto& v:codes) v=rng();
  for (auto& v:scales) v=uint16_t((rng()&0x7f)|0x3b00);
  Buffer<uint8_t> dc(codes);
  Buffer<uint16_t> ds(scales), tile(n*k);
  Buffer<float> dx(input), ref(max_rows*n), out((max_rows+256)*n);
  g64::Matrix a{dc.ptr,ds.ptr,n,k,bits==8 && k==3072,bits};
  NK_CHECK(g64::Project<true>(a,dx.ptr,ref.ptr,max_rows,true));
  const auto rounded=ref.Get();
  NK_CHECK(g64::Project<false>(a,dx.ptr,ref.ptr,max_rows,true));
  const auto raw=ref.Get();
  // Up to 64 rows use the short kernels. The reference is the wide panel.
  assert(brief::DenseFits(64,k) && !brief::DenseFits(65,k));
  for (int rows:{1,2,7,8,15,16,17,31,32,33,48,49,63,64,65,127,128}) {
    Poison(out);
    NK_CHECK(g64::Project<true>(a,dx.ptr,out.ptr,rows,true));
    CheckOutput(out,rounded,rows*n);
    Poison(out);
    NK_CHECK(g64::Project<false>(a,dx.ptr,out.ptr,rows,true));
    CheckOutput(out,raw,rows*n);
  }
  for (int rows:{1,17,63,64,65,127,128,129,255,256,257,383,384,448,511,512,513,1984,2047,2048,2049}) {
    const int padded=(rows+127)/128*128;
    Buffer<uint16_t> packed(padded*k+8);
    Poison(packed);
    Poison(out);
    NK_CHECK(g64::ProjectPanel(a,dx.ptr,out.ptr,rows,packed.ptr,tile.ptr));
    CheckOutput(out,rounded,rows*n);
    const auto panels=packed.Get();
    for (int r=rows;r<padded;++r)
      for (int j=0;j<k;++j) assert(panels[r/128*128*k+(j/8*128+r%128)*8+j%8]==0);
    for (int j=0;j<8;++j) assert(panels[padded*k+j]==0xa5a5);
    if (bits!=8 || a.panel) {
      Poison(out);
      if (a.panel) NK_CHECK(g64::ProjectGate<false>(a,packed.ptr,out.ptr,rows));
      else NK_CHECK(g64::ProjectTiles<false>(a,packed.ptr,out.ptr,rows,tile.ptr));
      CheckOutput(out,raw,rows*n);
    }
    if (bits!=8 && k==3072) {
      Poison(out);
      NK_CHECK(g64::ProjectPanel(a,dx.ptr,out.ptr,rows,packed.ptr));
      CheckOutput(out,rounded,rows*n);
    }
  }
  std::printf("PASS partial Q%d K=%d: bitwise projections, zero padding and output canaries\n",bits,k);
}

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

// Unpack independently on the host, including the groups shared by
// adjacent lanes. Check both WMMA paths against the stored BF16 weights.
template<int Bits>
static void CheckLow(int k) {
  constexpr int n=128, count=512, limit=1<<(Bits-1);
  std::mt19937 rng(k+Bits);
  std::vector<uint16_t> w(n*k);
  std::vector<float> x(count*k);
  for (int i=32;i<n*k;++i) w[i]=format::Bfloat((int(rng()%1025)-512)/256.f);
  for (float& v:x) v=(int(rng()%33)-16)/16.f;
  Buffer<uint16_t> dw(w), scales(w.size()/32), packed(x.size());
  Buffer<uint8_t> codes(w.size()*Bits/8);
  Buffer<int> bad(std::vector<int>{0});
  Buffer<float> dx(x), dy(count*n), single(n);
  g64::Matrix a{codes.ptr,scales.ptr,n,k,false,Bits};
  NK_CHECK(g64::PackLow(dw.ptr,a,bad.ptr,codes.ptr+w.size()/2));
  assert(!bad.Get()[0]);
  const auto q=codes.Get();
  const auto s=scales.Get();
  std::vector<float> dense(w.size());
  double mse=0;
  for (int i=0;i<n*k;++i) {
    const int row=i/k, col=i%k;
    const int off=((row/32*(k/128)+col/128)*32+row%32)*128+col%128;
    uint64_t word=0;
    for (int j=0;j<4;++j) word|=uint64_t(q[off/8*4+j])<<(8*j);
    for (int j=0;j<Bits-4;++j) word|=uint64_t(q[w.size()/2+off/8*(Bits-4)+j])<<(32+8*j);
    const int raw=(word>>(off%8*Bits))&(2*limit-1);
    dense[i]=format::Expand(s[i/32])*(raw>=limit ? raw-2*limit : raw);
    mse+=std::pow(dense[i]-format::Expand(w[i]),2);
  }
  assert(mse/w.size()<2.0/(limit*limit));
  for (int m:{1,2,3,4,5,6,67,128}) {
    NK_CHECK(g64::Project<false>(a,dx.ptr,dy.ptr,m));
    const auto out=dy.Get();
    if (m==128 && k!=1536) {
      Buffer<uint16_t> tile(w.size());
      NK_CHECK(g64::ProjectPanel(a,dx.ptr,dy.ptr,m,packed.ptr,tile.ptr));
      auto panel=dy.Get();
      for (int i=0;i<m*n;++i) assert(panel[i]==format::Expand(format::Bfloat(out[i])));
    }
    for (int r=0;r<m;++r) {
      if (m<=6) {
        NK_CHECK(g64::Project<false>(a,dx.ptr+r*k,single.ptr,1));
        auto values=single.Get();
        assert(std::equal(values.begin(),values.end(),out.begin()+r*n));
      }
      for (int c=0;c<n;++c) {
        double total=0;
        for (int j=0;j<k;++j) {
          float v=dense[c*k+j];
          if (m>6) v=format::Expand(format::Bfloat(v));
          total+=double(v)*x[r*k+j];
        }
        assert(std::abs(total-out[r*n+c])<0.002);
      }
    }
  }
  {
    Buffer<uint16_t> tile(w.size());
    NK_CHECK(g64::Project<true>(a,dx.ptr,dy.ptr,count));
    const auto ref=dy.Get();
    NK_CHECK(hipMemset(dy.ptr,0,dy.n*sizeof(float)));
    NK_CHECK(g64::ProjectPanel(a,dx.ptr,dy.ptr,count,packed.ptr,tile.ptr));
    assert(dy.Get()==ref);
    NK_CHECK(g64::Project<false>(a,dx.ptr,dy.ptr,count));
    const auto raw=dy.Get();
    NK_CHECK(hipMemset(dy.ptr,0,dy.n*sizeof(float)));
    NK_CHECK((g64::ProjectPanel<false,false,false>(a,dx.ptr,dy.ptr,count,packed.ptr,tile.ptr)));
    assert(dy.Get()==raw);
  }
  std::printf("PASS Q%d_G32 n=%d k=%d\n",Bits,n,k);
}

// Cover both sides of each tie, including signed zero and NaN payloads.
__global__ void CheckGdpRound(int* bad) {
  const unsigned upper=(blockIdx.x*256+threadIdx.x)<<16;
  const unsigned lower[]={0,1,0x7fff,0x8000,0x8001,0xffff};
  for (unsigned tail:lower) {
    float x=__uint_as_float(upper|tail);
    if (__float_as_uint(g64::GdpRound(x))!=(unsigned(format::Bfloat(x))<<16)) atomicExch(bad,1);
  }
}

// Compare the fused GDP input against the regular two-stage kernel at
// the actual model dimensions. Compare every FP32 output bit.
static void CheckGdpPanel() {
  constexpr int n=18432,k=3072,m=512;
  std::mt19937 rng(26);
  std::vector<uint8_t> codes(n*k/2);
  std::vector<float> x(m*k);
  for (auto& v:codes) v=rng();
  for (auto& v:x) v=(int(rng()%257)-128)/128.f;
  Buffer<uint8_t> raw(codes);
  std::vector<uint16_t> s(n*k/32);
  for (auto& v:s) v=uint16_t((rng()&0x807f)|0x3b00);
  Buffer<uint16_t> scales(s);
  Buffer<uint16_t> packed(x.size()), tile(n*k);
  Buffer<float> dx(x),y(m*n);
  g64::Matrix a{raw.ptr,scales.ptr,n,k,false,4};
  NK_CHECK(g64::ProjectPanel(a,dx.ptr,y.ptr,m,packed.ptr));
  const auto ref=y.Get();
  NK_CHECK(hipMemset(y.ptr,0,y.n*sizeof(float)));
  NK_CHECK(g64::ProjectPanel(a,dx.ptr,y.ptr,m,packed.ptr,tile.ptr));
  const auto actual=y.Get();
  assert(std::memcmp(actual.data(),ref.data(),m*n*sizeof(float))==0);

  Buffer<int> bad(std::vector<int>{0});
  CheckGdpRound<<<256,256>>>(bad.ptr);
  NK_CHECK(hipGetLastError());
  assert(!bad.Get()[0]);

  Buffer<uint16_t> compact(m*n+1);
  for (bool direct:{true,false}) {
    NK_CHECK(hipMemset(compact.ptr,0xff,compact.n*sizeof(uint16_t)));
    NK_CHECK(g64::ProjectGdpTiles(a,packed.ptr,compact.ptr,m,tile.ptr,direct));
    auto result=compact.Get();
    for (int i=0;i<m*n;++i) assert((unsigned(result[i])<<16)==__builtin_bit_cast(unsigned,ref[i]));
    assert(result.back()==0xffff);
  }

  // The 96-column Q8 projection reads the input pack from the Q4 projection.
  g64::Matrix logits{raw.ptr,scales.ptr,96,k};
  Buffer<float> expected(m*96), got(m*96);
  NK_CHECK(g64::Project<true>(logits,dx.ptr,expected.ptr,m));
  NK_CHECK(g64::ProjectLogits(logits,packed.ptr,got.ptr,m));
  assert(std::memcmp(expected.Get().data(),got.Get().data(),m*96*sizeof(float))==0);
  std::vector<uint16_t> bf(m*n);
  for (int i=0;i<m*n;++i) bf[i]=__builtin_bit_cast(unsigned,ref[i])>>16;
  for (int rows:{1,63,64,65,128,129,255,256,257,448,511}) {
    Poison(y);
    NK_CHECK(g64::ProjectPanel(a,dx.ptr,y.ptr,rows,packed.ptr,tile.ptr));
    CheckOutput(y,ref,rows*n);
    for (bool direct:{true,false}) {
      Poison(compact);
      NK_CHECK(g64::ProjectGdpTiles(a,packed.ptr,compact.ptr,rows,tile.ptr,direct));
      CheckOutput(compact,bf,rows*n);
    }
    Poison(got);
    NK_CHECK(g64::ProjectLogits(logits,packed.ptr,got.ptr,rows));
    CheckOutput(got,expected.Get(),rows*96);
  }
}

// Dense W1 and W2 must use the same MX rounding as the row-major path.
// Check the packed layout directly, including both sides of each 128-row seam.
template<int K,bool Activate>
static void CheckPackedInput() {
  constexpr int m=256;
  std::mt19937 rng(K);
  std::vector<float> x(m*K);
  for (auto& v:x) v=(int(rng()%8193)-4096)/257.f;
  Buffer<float> dx(x), prepared(m*K);
  Buffer<uint16_t> packed(m*K);
  linear::InputKernel<Activate><<<m*K/256,256>>>(dx.ptr,prepared.ptr,m*K,true);
  NK_CHECK(hipGetLastError());
  g64::PackPanel<K,true,Activate><<<m*K/2048,256>>>(dx.ptr,packed.ptr);
  NK_CHECK(hipGetLastError());
  const auto want=prepared.Get();
  const auto got=packed.Get();
  for (int i=0;i<m*K;++i) {
    const int row=i/K, col=i%K;
    const int offset=row/128*128*K+(col/8*128+row%128)*8+col%8;
    assert(got[offset]==format::Bfloat(want[i]));
  }
  for (int rows:{1,17,63,65,127,129,255}) {
    Poison(packed);
    NK_CHECK((g64::PackInput<K,true,Activate>(dx.ptr,packed.ptr,rows)));
    const auto partial=packed.Get();
    for (int i=0;i<m*K;++i) {
      const int row=i/K, col=i%K;
      const int offset=row/128*128*K+(col/8*128+row%128)*8+col%8;
      const uint16_t expected=row<rows ? got[offset] : row<(rows+127)/128*128 ? 0 : 0xa5a5;
      assert(partial[offset]==expected);
    }
  }
  // Batched decode visits each 512-value strip in two wave loads.
  g64::PackPrepared<Activate><<<m*K/256,256>>>(dx.ptr,packed.ptr);
  NK_CHECK(hipGetLastError());
  const auto batch=packed.Get();
  for (int i=0;i<m*K;++i) {
    const int j=i/16, lane=j%32, half=i%16/8;
    assert(batch[(j/32*64+half*32+lane)*8+i%8]==format::Bfloat(want[i]));
  }
}

// The dense clamp rounds after squaring. Check every possible BF16 input
// and every scale that a group containing that value can require.
__global__ void CheckClamp(const float* x,const uint16_t* table,int* bad) {
  const int i=blockIdx.x*256+threadIdx.x;
  const auto raw=linear::InputValue<true>(x,i,false);
  if (raw!=table[i]) atomicExch(bad,1);
  const int first=max(0,(raw>>7)-8+((raw&127)>96));
  for (int biased=first;biased<=127;++biased)
    if (linear::RoundActivated(raw,biased)!=format::Prepare(raw,format::Scale(biased))) atomicExch(bad,1);
}

static void CheckDensePair(int n) {
  constexpr int k=3072,m=512;
  std::vector<float> probe(linear::kActivationCount);
  for (int i=0;i<linear::kActivationCount;++i) probe[i]=format::Expand(i);
  Buffer<float> values(probe);
  Buffer<uint16_t> routed(probe.size()), table(probe.size());
  Buffer<int> bad(std::vector<int>{0});
  NK_CHECK(linear::InitActivationTable(routed.ptr,table.ptr));
  CheckClamp<<<probe.size()/256,256>>>(values.ptr,table.ptr,bad.ptr);
  NK_CHECK(hipGetLastError());
  assert(!bad.Get()[0]);

  std::mt19937 rng(n);
  std::vector<uint8_t> codes(n*k*5/8);
  std::vector<uint16_t> scales(n*k/32);
  std::vector<float> x(m*k);
  for (auto& v:codes) v=rng();
  for (auto& v:scales) v=uint16_t((rng()&0x807f)|0x3b00);
  for (auto& v:x) v=(int(rng()%8193)-4096)/4097.f;
  Buffer<uint8_t> dc(codes);
  Buffer<uint16_t> ds(scales),packed(m*n),mid(m*n),tile(n*k);
  Buffer<float> dx(x),tmp(m*n),ref(m*k),out(m*k);
  g64::Matrix w1{dc.ptr,ds.ptr,n,k,false,5},w2{dc.ptr,ds.ptr,k,n,false,5};
  NK_CHECK(g64::ProjectDensePair(w1,w2,dx.ptr,out.ptr,m,packed.ptr,mid.ptr,tile.ptr,table.ptr));
  NK_CHECK(g64::ProjectPanel<true>(w1,dx.ptr,tmp.ptr,m,packed.ptr,tile.ptr));
  NK_CHECK((g64::ProjectPanel<true,true>(w2,tmp.ptr,ref.ptr,m,packed.ptr,tile.ptr)));
  assert(mid.Get()==packed.Get());
  const auto expected=ref.Get();
  assert(std::memcmp(out.Get().data(),expected.data(),m*k*sizeof(float))==0);
  for (int rows:{1,127,129,256,257,448,511}) {
    Poison(out);
    Poison(mid);
    NK_CHECK(g64::ProjectDensePair(w1,w2,dx.ptr,out.ptr,rows,packed.ptr,mid.ptr,tile.ptr,table.ptr));
    CheckOutput(out,expected,rows*k);
    const auto activations=mid.Get();
    for (int r=rows;r<m;++r) {
      const uint16_t want=r<(rows+127)/128*128 ? 0 : 0xa5a5;
      for (int j=0;j<n;++j) assert(activations[r/128*128*n+(j/8*128+r%128)*8+j%8]==want);
    }
  }
  // The same rows can straddle a prefix append and take the short paths.
  for (int first:{0,128}) {
    const int rows=first ? m-first : 128;
    NK_CHECK(g64::ProjectPanel<true>(w1,dx.ptr+first*k,tmp.ptr,rows,packed.ptr,tile.ptr));
    NK_CHECK((g64::ProjectPanel<true,true>(w2,tmp.ptr,out.ptr+first*k,rows,packed.ptr,tile.ptr)));
  }
  assert(std::memcmp(out.Get().data(),expected.data(),m*k*sizeof(float))==0);
  std::printf("PASS dense pair n=%d k=%d\n",n,k);
}

// Every band admits one contextual candidate. A high logit left from an
// earlier proposal must not remain eligible in a later band.
static void CheckTail() {
  constexpr int n=384,k=3072,first=128;
  std::vector<uint16_t> w(n*k);
  std::vector<float> x(k),p(n);
  std::mt19937 rng(779);
  for (auto& v:w) v=format::Bfloat((int(rng()%257)-128)/128.f);
  for (float& v:x) v=(int(rng()%1025)-512)/512.f;
  Buffer<uint16_t> dw(w), scales(w.size()/64);
  Buffer<uint8_t> codes(w.size());
  Buffer<int> bad(std::vector<int>{0});
  Buffer<float> dx(x), full(n), tail(std::vector<float>(n,42.f));
  g64::Matrix a{codes.ptr,scales.ptr,n,k};
  NK_CHECK(g64::Pack<false>(dw.ptr,a,bad.ptr));
  NK_CHECK(g64::Project<false>(a,dx.ptr,full.ptr,1));
  const auto ref=full.Get();
  for (int step=0;step<=32;++step) {
    for (float& v:p) v=step ? float(rng()%8) : 0.f;
    Buffer<float> device(p);
    NK_CHECK(g64::DraftTail(a,dx.ptr,tail.ptr,device.ptr,first));
    auto out=tail.Get();
    for (int i=0;i<first;++i) assert(out[i]==42.f);
    for (int i=first;i<n;i+=32) {
      const int best=std::max_element(p.begin()+i,p.begin()+i+32)-p.begin();
      for (int j=i;j<i+32;++j) assert(out[j]==(j==best ? ref[j] : -INFINITY));
    }
  }
  std::puts("PASS contextual draft tail");
}

// Force ties at the maximum and the exact min-p threshold. Exercise the
// first and last token in each format and a row outside the FP32 proof.
static void CheckScreen() {
  // These FP32 scores straddle a half-ulp when subtracting the seed.
  // Applying the allowance afterward would round away the correction.
  const float score=0x1.000002p-54f, coarse=0x1.fffffep-55f;
  const double threshold=double(score)-1;
  assert(screen::MayWin(coarse,1,1,0x1p-72f,threshold));
  assert(!screen::MayWin(coarse,1,1,0,threshold));
  constexpr int k=3072, high=65536, n=262144, low=n-high;
  Buffer<screen::Table> table(1);
  Buffer<uint8_t> codes(high*k+low*k*3/4);
  Buffer<uint16_t> scales(high*k/64+low*k/32);
  g64::Matrix a{codes.ptr,scales.ptr,high,k};
  g64::Matrix b{codes.ptr+high*k,scales.ptr+high*k/64,low,k,false,6};
  NK_CHECK(hipMemset(codes.ptr,0,codes.n));
  NK_CHECK(hipMemset(scales.ptr,0,scales.n*2));
  auto put=[&](int id,int value,float scale) {
    const auto raw=format::Bfloat(scale);
    if (id<high) {
      NK_CHECK(hipMemset(a.values+id*k,value,1));
      NK_CHECK(hipMemcpy(a.scales+id*k/64,&raw,2,hipMemcpyHostToDevice));
    } else {
      const int row=id-high, offset=(row/32*32*k+row%32*128)/2;
      NK_CHECK(hipMemset(b.values+offset,value&63,1));
      NK_CHECK(hipMemcpy(b.scales+row*k/32,&raw,2,hipMemcpyHostToDevice));
    }
  };
  put(0,20,1); put(high-1,20,1); put(1,15,1);
  put(high,-19,-1); put(n-1,15,1); put(2,1,0x1p-31f);
  NK_CHECK(screen::Build(a,b,table.ptr));
  std::vector<float> data(32*k);
  for (int i=0;i<32;++i) data[i*k]=1;
  data[5*k]=0; // No candidate cap, even for an all-zero row.
  data[6*k]=0x1p31f; // Out-of-range activation: rescore the entire row.
  data[19*k]=0; // Exercise zero row past R=16.
  data[29*k]=0x1p31f; // Exercise out-of-range activation in R=17..32.
  Buffer<float> x(data), full(32*n), sparse(32*n), rough(32*n);
  Buffer<uint32_t> work(32*k/2);
  NK_CHECK(g64::Readout(a,b,x.ptr,full.ptr,32,work.ptr));
  const auto ref=full.Get();
  assert(ref[0]==20 && ref[high-1]==20 && ref[high]==19 && ref[1]==15 && ref[n-1]==15);
  for (int rows:{1,4,8,16,24,32}) for (double margin:{0.,-5.}) {
    NK_CHECK(screen::Project(a,b,table.ptr,x.ptr,rough.ptr,sparse.ptr,rows,margin));
    const auto got=sparse.Get();
    for (int r=0;r<rows;++r) {
      const int start=r*n;
      for (int i=start;i<start+n;++i) {
        if (got[i]==-INFINITY) assert(double(ref[i])-ref[start]<margin);
        else assert(std::memcmp(&got[i],&ref[i],sizeof(float))==0);
      }
      assert(got[start+2]==ref[start+2]);
      assert(got[start+3]==(r==5 || r==6 || r==19 || r==29 ? 0 : -INFINITY));
    }
  }
  std::puts("PASS bounded target: ties, both formats, exceptional scales and activations");
}

struct StoreRows {
  float* y;
  int stride;
  __device__ void operator()(int r,int c,float x) const { y[size_t(r)*stride+c]=x; }
};

// Compare the two packed MX boundaries with the separate production
// preparation kernels. Use one partial and one full block of rows.
static void CheckTrunkPreparation(crucible::LinJob j,const float* x,const std::vector<float>& input,
                                  uint16_t* work,uint16_t* panel) {
  constexpr int rows=259;
  const int count=rows*j.I;
  std::vector<uint16_t> bf(count);
  for (int i=0;i<count;++i) bf[i]=format::Bfloat(input[i]);
  Buffer<uint16_t> compact(bf),table(linear::kActivationCount),dense(table.n);
  NK_CHECK(linear::InitActivationTable(table.ptr,dense.ptr));
  Buffer<float> prepared(count),ref(size_t(rows)*j.O),out(ref.n+j.O);
  Buffer<uint16_t> mid(ref.n+j.O);
  j.src=prepared.ptr;
  j.R=rows;
  for (bool activate:{false,true}) {
    if (activate) linear::InputKernel<true><<<count/256,256>>>(x,prepared.ptr,count,true);
    else linear::InputKernel<false><<<count/256,256>>>(x,prepared.ptr,count,true);
    NK_CHECK(hipGetLastError());
    crucible::lin_fused::Launch<5>(j,StoreRows{ref.ptr,j.O},nullptr,true);
    auto want=ref.Get();
    if (activate) {
      Poison(out);
      NK_CHECK(g64::ProjectTrunk<true>(j,compact.ptr,out.ptr,rows,work,panel,j.O,nullptr,nullptr,dense.ptr));
      for (auto& value:want) value=format::Expand(format::Bfloat(value));
      CheckOutput(out,want,want.size());
    } else {
      Poison(mid);
      NK_CHECK(g64::ProjectTrunk<true>(j,x,mid.ptr,rows,work,panel,j.O));
      std::vector<uint16_t> bits;
      for (float value:want) bits.push_back(format::Bfloat(value));
      CheckOutput(mid,bits,bits.size());
    }
  }
}

// Short cached tails use FrontPrefill. Every long panel must have the same
// BF16 result, including the last row of an incomplete workgroup.
template<int K>
static void CheckTrunkPanel(int in,int out,int splits) {
  constexpr int batch=513;
  std::mt19937 rng(in+out+K);
  std::vector<uint32_t> codes(size_t(in/16)*(out/16)*crucible::TileDwords(K));
  for (auto& v:codes) v=rng();
  std::vector<uint16_t> gains[2]{std::vector<uint16_t>(in),std::vector<uint16_t>(out)};
  for (auto& g:gains) for (auto& v:g) v=uint16_t((rng()&0x83ff)|(14+rng()%2)<<10);
  std::vector<float> input(size_t(batch)*in);
  for (auto& v:input) v=format::Expand(format::Bfloat((int(rng()%8193)-4096)/4097.f));
  // Cover saturation of the dense clamp as well as its small-signal range.
  for (size_t i=0;i<input.size();i+=17) input[i]=i%2 ? 40.f : -40.f;
  Buffer<uint32_t> tiles(codes);
  Buffer<uint16_t> suh(gains[0]),svh(gains[1]),panel(size_t(in)*out+128);
  Buffer<uint16_t> work(size_t(g64::PanelRows(batch))*in);
  Buffer<float> x(input),ref(size_t(batch)*out),y(ref.n+out);
  crucible::LinJob j{tiles.ptr,reinterpret_cast<const __half*>(suh.ptr),reinterpret_cast<const __half*>(svh.ptr),
                     x.ptr,reinterpret_cast<__half*>(work.ptr),nullptr,nullptr,nullptr,
                     nullptr,0,in,out,K,splits,batch,in,out,crucible::kEpiStore};
  crucible::lin_fused::Launch<K>(j,StoreRows{ref.ptr,out},nullptr,true);
  auto want=ref.Get();
  // The reference has 128-row blocks. The blocks of 32 and 64 rows keep more
  // tiles in flight and must give the same floats.
  static_assert(crucible::lin_fused::PrefillRows(255)==64 && crucible::lin_fused::PrefillRows(256)==128);
  for (int rows:{1,7,8,15,16,17,32,63,64,127,128,255,256,511,512}) {
    Poison(y);
    j.R=rows;
    crucible::lin_fused::Launch<K>(j,StoreRows{y.ptr,out},nullptr,true);
    CheckOutput(y,want,size_t(rows)*out);
  }
  j.R=batch;
  for (auto& v:want) v=format::Expand(format::Bfloat(v));
  Poison(panel);
  for (int rows:{5,83,103,128,257,512,513}) {
    Poison(y);
    NK_CHECK(g64::ProjectTrunk(j,x.ptr,y.ptr,rows,work.ptr,panel.ptr,out));
    CheckOutput(y,want,size_t(rows)*out);
  }
  if (out==4608) {
    Buffer<float> q(batch*4096+128),k(batch*256+128),v(k.n);
    Poison(q); Poison(k); Poison(v);
    NK_CHECK(g64::ProjectTrunk(j,x.ptr,q.ptr,batch,work.ptr,panel.ptr,4096,k.ptr,v.ptr));
    std::vector<float> parts[3];
    for (int r=0;r<batch;++r) {
      const auto* row=want.data()+r*out;
      parts[0].insert(parts[0].end(),row,row+4096);
      parts[1].insert(parts[1].end(),row+4096,row+4352);
      parts[2].insert(parts[2].end(),row+4352,row+out);
    }
    CheckOutput(q,parts[0],parts[0].size());
    CheckOutput(k,parts[1],parts[1].size());
    CheckOutput(v,parts[2],parts[2].size());
  }
  if (in==4096 && K==5) CheckTrunkPreparation(j,x.ptr,input,work.ptr,panel.ptr);
  const auto got=panel.Get();
  for (size_t i=size_t(in)*out;i<got.size();++i) assert(got[i]==0xa5a5);
  j.K=6;
  assert(g64::ProjectTrunk(j,x.ptr,y.ptr,batch,work.ptr,panel.ptr,out)==hipErrorInvalidValue);
  std::printf("PASS exact trunk panel K=%d in=%d out=%d\n",K,in,out);
}

// GDP has four input scales and two output formats. Compare its shared
// transform with four separate products, including a masked last panel.
static void CheckTrunkGdp() {
  namespace trunk=crucible::nemochonk::trunk;
  constexpr int k=3072,n=trunk::kGdpStride,batch=259;
  constexpr int widths[]={3072,9216,4608,1536};
  std::mt19937 rng(168);
  std::vector<float> input(batch*k);
  std::vector<uint16_t> scales(4*k+n);
  std::vector<uint32_t> codes(size_t(k/16)*(n/16)*crucible::TileDwords(5));
  for (auto& x:input) x=format::Expand(format::Bfloat((int(rng()%8193)-4096)/4097.f));
  for (auto& s:scales) s=uint16_t((rng()&0x83ff)|(14+rng()%2)<<10);
  for (auto& word:codes) word=rng();
  Buffer<float> x(input),ref(batch*n),out(ref.n+128);
  Buffer<uint32_t> tiles(codes);
  Buffer<uint16_t> gains(scales),panel(size_t(k)*9216),work(4*g64::PanelRows(batch)*k),mid(ref.n+128);
  auto* gain=reinterpret_cast<const __half*>(gains.ptr);
  crucible::LinJob jobs[4]{};
  int col=0;
  for (int i=0;i<4;++i) {
    const auto offset=size_t(col/16)*(k/16)*crucible::TileDwords(5);
    jobs[i]={tiles.ptr+offset,gain+i*k,gain+4*k+col,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
             0,k,widths[i],i==1 ? 4 : 5,3,batch,k,n,crucible::kEpiStore};
    NK_CHECK(g64::ProjectTrunk(jobs[i],x.ptr,ref.ptr+col,batch,work.ptr,panel.ptr,n));
    col+=widths[i];
  }
  const auto want=ref.Get();
  trunk::GdpInput g{jobs,jobs+1,jobs+2,jobs+3};
  Poison(out);
  g.Panels(x.ptr,out.ptr,batch,false,work.ptr,panel.ptr);
  CheckOutput(out,want,want.size());
  constexpr int full=256;
  Buffer<uint16_t> packed(full*k);
  NK_CHECK(g64::PackInput<k>(x.ptr,packed.ptr,full));
  Poison(mid);
  g.Panels(packed.ptr,reinterpret_cast<float*>(mid.ptr),full,true,work.ptr,panel.ptr);
  std::vector<uint16_t> bits(full*n);
  for (size_t i=0;i<bits.size();++i) bits[i]=format::Bfloat(want[i]);
  CheckOutput(mid,bits,bits.size());
  std::puts("PASS shared GDP transforms and compact output");
}

// The prompt pass packs and projects all four GDP inputs in one grid. Compare
// it with four separate products in 128-row blocks, also past one row chunk.
static void CheckPromptGdp() {
  namespace trunk=crucible::nemochonk::trunk;
  constexpr int k=3072,n=trunk::kGdpStride,batch=769;
  constexpr int widths[]={3072,9216,4608,1536};
  std::mt19937 rng(511);
  std::vector<float> input(size_t(batch)*k);
  std::vector<uint16_t> scales(4*k+n);
  std::vector<uint32_t> codes(size_t(k/16)*(n/16)*crucible::TileDwords(5));
  for (auto& x:input) x=format::Expand(format::Bfloat((int(rng()%8193)-4096)/4097.f));
  for (auto& s:scales) s=uint16_t((rng()&0x83ff)|(14+rng()%2)<<10);
  for (auto& word:codes) word=rng();
  Buffer<float> x(input),ref(size_t(batch)*n),out(ref.n+128);
  Buffer<uint32_t> tiles(codes);
  Buffer<uint16_t> gains(scales),work(size_t(4)*trunk::kPanelRows*k+128);
  Poison(work);
  auto* gain=reinterpret_cast<const __half*>(gains.ptr);
  crucible::LinJob jobs[4]{};
  int col=0;
  for (int i=0;i<4;++i) {
    const auto offset=size_t(col/16)*(k/16)*crucible::TileDwords(5);
    jobs[i]={tiles.ptr+offset,gain+i*k,gain+4*k+col,x.ptr,reinterpret_cast<__half*>(work.ptr),nullptr,nullptr,nullptr,
             nullptr,0,k,widths[i],i==1 ? 4 : 5,3,batch,k,n,crucible::kEpiStore};
    if (i==1) crucible::lin_fused::Launch<4>(jobs[i],StoreRows{ref.ptr+col,n},nullptr,true);
    else crucible::lin_fused::Launch<5>(jobs[i],StoreRows{ref.ptr+col,n},nullptr,true);
    col+=widths[i];
  }
  auto want=ref.Get();
  for (auto& v:want) v=format::Expand(format::Bfloat(v));
  const trunk::GdpInput g{jobs,jobs+1,jobs+2,jobs+3};
  for (int rows:{1,7,8,15,16,17,32,63,64,127,128,255,256,511,512,513,768,769}) {
    Poison(out);
    g.ProjectInto(x.ptr,out.ptr,rows,false,nullptr);
    CheckOutput(out,want,size_t(rows)*n);
  }
  const auto used=work.Get();
  for (size_t i=used.size()-128;i<used.size();++i) assert(used[i]==0xa5a5);
  std::puts("PASS fused GDP prompt projection");
}

// Q, K and V leave one product in three buffers. The values must equal
// one contiguous output, also for a partial last block of rows.
static void CheckAttentionSplit() {
  constexpr int n=4608,k=3072,m=512;
  std::mt19937 rng(54);
  std::vector<uint16_t> weights(size_t(n)*k),input(size_t(m)*k);
  for (auto* v:{&weights,&input}) for (auto& x:*v) x=format::Bfloat((int(rng()%8193)-4096)/4097.f);
  Buffer<uint16_t> tile(weights),packed(input);
  Buffer<float> y(size_t(m)*n),q(size_t(m)*4096+4096),key(m*256+256),value(m*256+256);
  for (int rows:{128,129,255,256,257,300,512}) {
    NK_CHECK(g64::MultiplyPanel<true>(packed.ptr,tile.ptr,y.ptr,n,k,rows));
    const auto all=y.Get();
    std::vector<float> want[3];
    for (int r=0;r<rows;++r) {
      const auto* row=all.data()+size_t(r)*n;
      want[0].insert(want[0].end(),row,row+4096);
      want[1].insert(want[1].end(),row+4096,row+4352);
      want[2].insert(want[2].end(),row+4352,row+n);
    }
    for (auto* b:{&q,&key,&value}) Poison(*b);
    NK_CHECK(g64::MultiplyAttention(packed.ptr,tile.ptr,q.ptr,key.ptr,value.ptr,rows));
    CheckOutput(q,want[0],want[0].size());
    CheckOutput(key,want[1],want[1].size());
    CheckOutput(value,want[2],want[2].size());
  }
  std::puts("PASS attention split");
}

int main() {
  CheckTrunkGdp();
  CheckPromptGdp();
  CheckTrunkPanel<5>(1536,3072,3);
  CheckTrunkPanel<5>(3072,4608,6);
  CheckTrunkPanel<4>(3072,9216,3);
  CheckTrunkPanel<5>(4096,3072,8);
  CheckTrunkPanel<5>(12288,3072,12);
  CheckAttentionSplit();
  for (int bits:{4,5,6,8}) CheckPartialPanels(bits,3072);
  CheckPartialPanels(6,1536);
  CheckPartialPanels(6,4096);
  CheckPartialPanels(8,4096);
  CheckPartialPanels(8,12288);
  CheckScreen();
  CheckGdpPanel();
  CheckPackedInput<3072,false>();
  CheckPackedInput<4096,true>();
  CheckPackedInput<12288,true>();
  CheckDensePair(4096);
  CheckDensePair(12288);
  CheckTail();
  for (int k:{1536,3072,4096,12288}) {
    CheckLow<4>(k);
    CheckLow<5>(k);
    CheckLow<6>(k);
  }
  for (int k:{768,1536,3072,4096,6144,12288}) CheckMatrix<false>(k==4096 ? 128 : 73,k);
  CheckMatrix<false>(256,3072);
  CheckMatrix<false>(128,12288);
  CheckMatrix<true>(73,3072);
}
