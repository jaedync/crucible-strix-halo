// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/kernels/mxfp8.h"

#include <bit>
#include <cstring>
#include <cassert>
#include <random>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;

static void Project(int n, int k) {
  std::mt19937 rng(0x8a8);
  std::vector<float> s(n*k/32), x(67*k);
  std::vector<uint16_t> w(n*k);
  for (float& z:x) z = (int(rng()%8193)-4096)*0x1p-12f;
  for (float& z:s) z = std::ldexp(1.f,int(rng()%14)-17);
  for (size_t i=0;i<w.size();++i) {
    const float val = (int(rng()%2049)-1024)*std::ldexp(1.f,-int(rng()%12));
    w[i]=format::Bfloat(val*s[i/32]);
  }
  for (int e=1;e<10;++e) {
    s[e]=std::ldexp(1.f,e-127);
    for (int j=0;j<32;++j) w[32*e+j]=format::Bfloat(s[e]*j/16.f);
  }
  Buffer<uint16_t> dw(w);
  Buffer<float> sx(s), dx(x), y(67*(n+3)), ref(67*(n+3));
  Buffer<uint8_t> codes(w.size()), exp(s.size());
  Buffer<int> bad(std::vector<int>{0});
  assert(PackMx8(dw.ptr,sx.ptr,codes.ptr,codes.ptr+32,n,k,bad.ptr,nullptr)==hipErrorInvalidValue);
  assert(PackMx8(dw.ptr,sx.ptr,codes.ptr,exp.ptr,n,k,(int*)codes.ptr,nullptr)==hipErrorInvalidValue);
  NK_CHECK(PackMx8(dw.ptr,sx.ptr,codes.ptr,exp.ptr,n,k,bad.ptr,nullptr));
  assert(bad.Get()[0]==0);
  auto bytes=codes.Get(), scales=exp.Get();
  for (size_t i=0;i<w.size();++i) {
    assert(scales[i/32]==(std::bit_cast<uint32_t>(s[i/32])>>23));
    const int mag=bytes[i]&127;
    float value=mag<8 ? mag*0x1p-9f : std::ldexp(1.f+(mag&7)/8.f,(mag>>3)-7);
    assert(mag!=127);
    if (bytes[i]&128) value=-value;
    assert(format::Bfloat(value*s[i/32])==format::Prepare(w[i],s[i/32]));
  }
  NK_CHECK(PrepareDense(dw.ptr,sx.ptr,w.size(),bad.ptr,nullptr));
  NK_CHECK(PrepareInput(dx.ptr,dx.ptr,x.size(),true,nullptr));
  Mx8Matrix matrix{codes.ptr,exp.ptr,n,k};
  for (int rows : {1,2,3,4,8,17,67}) for (bool exact:{false,true}) {
    NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
    NK_CHECK(hipMemset(ref.ptr,0xff,ref.n*sizeof(float)));
    NK_CHECK(Mx8Project(matrix,dx.ptr,y.ptr,rows,n+3,exact,nullptr));
    NK_CHECK(DenseProject(dw.ptr,dx.ptr,ref.ptr,rows,n,k,n+3,exact,nullptr));
    auto a=y.Get(), b=ref.Get();
    if (!exact && rows>8) {
      NK_CHECK(hipMemset(y.ptr,0xff,y.n*sizeof(float)));
      NK_CHECK(Mx8Panel(matrix,dx.ptr,y.ptr,rows,n+3,nullptr));
      assert(std::memcmp(y.Get().data(),a.data(),a.size()*sizeof(float))==0);
    }
    for (size_t i=0;i<a.size();++i) {
      if (i<size_t(rows)*(n+3) && i%(n+3)<size_t(n)) assert(std::isfinite(a[i]));
      if (std::bit_cast<unsigned>(a[i])!=std::bit_cast<unsigned>(b[i])) {
        std::fprintf(stderr,"MXFP8 mismatch rows=%d n=%d k=%d exact=%d i=%zu got=%a expected=%a\n",
                     rows,n,k,exact,i,a[i],b[i]);
        std::exit(1);
      }
    }
  }
  assert(Mx8Project(matrix,dx.ptr,y.ptr,3,n-1,true,nullptr)==hipErrorInvalidValue);
  assert(Mx8Project(matrix,dx.ptr,dx.ptr,1,n,false,nullptr)==hipErrorInvalidValue);
  assert(Mx8Project(matrix,dx.ptr,(float*)codes.ptr,1,n,false,nullptr)==hipErrorInvalidValue);
  assert(Mx8Project(matrix,dx.ptr,(float*)exp.ptr,1,n,false,nullptr)==hipErrorInvalidValue);
  const uint16_t large=0x7f78;
  const float power=0x1p120f;
  NK_CHECK(hipMemcpy(dw.ptr,&large,2,hipMemcpyHostToDevice));
  NK_CHECK(hipMemcpy(sx.ptr,&power,4,hipMemcpyHostToDevice));
  NK_CHECK(PackMx8(dw.ptr,sx.ptr,codes.ptr,exp.ptr,n,k,bad.ptr,nullptr));
  assert(bad.Get()[0]==1);
  NK_CHECK(hipMemset(bad.ptr,0,sizeof(int)));
  NK_CHECK(hipMemset(sx.ptr,0,sizeof(float)));
  NK_CHECK(PackMx8(dw.ptr,sx.ptr,codes.ptr,exp.ptr,n,k,bad.ptr,nullptr));
  assert(bad.Get()[0]==1);
  std::printf("PASS MXFP8 n=%d k=%d packing, scale checks, GEMV and WMMA bitwise parity\n",n,k);
}

static void ReplayTiny() {
  constexpr int k=4096;
  std::vector<uint16_t> w(k);
  w[0]=1;  // The least positive BF16 subnormal is 2^-133.
  Buffer<uint16_t> dw(w);
  Buffer<float> scale(std::vector<float>(k/32,0x1p-126f));
  Buffer<uint8_t> bytes(k), powers(k/32);
  Buffer<float> x{std::vector<float>(k)}, y(1);
  Buffer<int> bad(std::vector<int>{0});
  NK_CHECK(PackMx8(dw.ptr,scale.ptr,bytes.ptr,powers.ptr,1,k,bad.ptr,nullptr));
  assert(!bad.Get()[0]);
  hipStream_t stream;
  hipGraph_t graph;
  hipGraphExec_t exec;
  NK_CHECK(hipStreamCreate(&stream));
  NK_CHECK(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
  NK_CHECK(Mx8Project({bytes.ptr,powers.ptr,1,k},x.ptr,y.ptr,1,1,true,stream));
  NK_CHECK(hipStreamEndCapture(stream,&graph));
  NK_CHECK(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  for (float input : {0x1p64f,-0x1p64f,0.f}) {
    NK_CHECK(hipMemcpy(x.ptr,&input,sizeof(float),hipMemcpyHostToDevice));
    NK_CHECK(hipGraphLaunch(exec,stream));
    NK_CHECK(hipStreamSynchronize(stream));
    assert(y.Get()[0]==std::ldexp(input,-133));
  }
  NK_CHECK(hipGraphExecDestroy(exec));
  NK_CHECK(hipGraphDestroy(graph));
  NK_CHECK(hipStreamDestroy(stream));
}

int main() {
  ReplayTiny();
  for (int k:{3072,4096,6144,12288}) Project(79,k);
  NK_CHECK(hipDeviceSynchronize());
}
