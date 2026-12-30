// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/flash_ops.h"
#include "../../engine/model/nemochonk/flash_attention.h"
#include "../../engine/model/nemochonk/flash_scan.h"
#include "../../engine/model/nemochonk/flash_half.h"
#include <random>

namespace {
using namespace crucible::nemochonk;
using fixture::Buffer;

void CheckHalfPanel() {
  constexpr int in=flash::kDim;
  std::mt19937 rng(783);
  std::vector<float> x(in*67);
  for (auto& v:x) v=std::uniform_real_distribution<float>(-2,2)(rng);
  Buffer<float> input(x);
  for (int out : {8,40,120,512,1024}) {
    std::vector<uint16_t> w(in*out);
    for (auto& v:w) v=crucible::exl3_host::F32ToHalfBits(std::uniform_real_distribution<float>(-1,1)(rng));
    Buffer<uint16_t> weights(w);
    auto* data=reinterpret_cast<const __half*>(weights.ptr);
    for (int n : {1,4,8,16,17,32,67}) {
      Buffer<float> expected(n*out),actual(n*out);
      flash::HalfProjection<<<dim3((out+3)/4,n),128>>>(expected.ptr,input.ptr,data,in,out);
      NK_CHECK(hipGetLastError());
      flash::ProjectHalf(actual.ptr,input.ptr,data,in,out,n);
      Require(!std::memcmp(expected.Get().data(),actual.Get().data(),n*out*4),"Flash half projection bits differ");
    }
  }
}

void CheckScan() {
  constexpr int n=79, size=flash::kGdpHeads*64*128+3*flash::kConvChannels;
  std::mt19937 rng(864);
  std::vector<float> inputs(n*flash::kKWidth), initial(size);
  for (float& v:inputs) v=float(int(rng()%510)-255)/128;
  for (float& v:initial) v=float(int(rng()%250)-125)/128;
  std::vector<uint16_t> coefficients(4*flash::kKWidth);
  for (auto& v : coefficients) v=crucible::exl3_host::F32ToBf16Bits(float(int(rng()%256)-128)/256.f);
  Buffer<uint16_t> taps(coefficients);
  Buffer<float> x(inputs),ref(initial),bank(initial),y(n*flash::kGateWidth),want(n*flash::kGateWidth);
  auto* w=taps.ptr;
  auto* p=x.ptr;
  for (int i=0;i<n;i++)
    gpu_flash_gdp(want.ptr+i*flash::kGateWidth,p+i*flash::kQWidth,p+i*flash::kKWidth,p+i*flash::kVWidth,
                  p+i*flash::kGateWidth,p+i*40,p+i*120,w,w,w,w,w,w,ref.ptr);
  flash::scan::Run(y.ptr,p,p,p,p,p,p,w,w,w,w,w,w,bank.ptr,n);
  Require(!std::memcmp(want.Get().data(),y.Get().data(),y.n*4),"Flash GDP panel output differs");
  Require(!std::memcmp(ref.Get().data(),bank.Get().data(),size*4),"Flash GDP panel state differs");
}

void CheckGdp() {
  constexpr int heads = 40, state_size = heads*64*128 + 3*flash::kConvChannels;
  std::mt19937 rng(422);
  std::vector<float> input(flash::kKWidth), state(state_size), ref(flash::kGateWidth);
  for (float& x : input) x = float(int(rng()%256)-128)/128;
  input[heads-1] = 100;
  state[heads*64*128-1] = 1;
  std::vector<uint16_t> weights(4*flash::kKWidth,0x3f80);
  Buffer<uint16_t> taps(weights);
  Buffer<float> x(input), bank(state), y(ref.size());
  auto* w = weights.data();
  auto* h = input.data();
  cpu_gdp_heads<heads,true>(ref.data(),h,h,h,h,h,h,w,w,w,w,w,w,state.data());
  gpu_flash_gdp(y.ptr,x.ptr,x.ptr,x.ptr,x.ptr,x.ptr,x.ptr,taps.ptr,taps.ptr,taps.ptr,taps.ptr,taps.ptr,taps.ptr,bank.ptr);
  const auto actual = y.Get(), saved = bank.Get();
  for (size_t i=0;i<ref.size();++i) Require(std::abs(ref[i]-actual[i])<=1e-5f,"Flash GDP output mismatch");
  for (size_t i=0;i<state.size();++i) Require(std::abs(saved[i]-state[i])<=1e-5f,"Flash GDP state mismatch");
}

// Reverse the pages. Only the eighth index head selects the final row.
// All other scores tie, and all 32 heads have uniform attention weights.
template<bool Draft> void CheckDsa() {
  using Row = dsa_detail::Row<Draft>;
  constexpr int n = 2049, pages = 33;
  Buffer<Row> cache(pages*64);
  NK_CHECK(hipMemset(cache.ptr,0,cache.n*sizeof(Row)));
  std::vector<int32_t> ids(pages);
  std::iota(ids.rbegin(),ids.rend(),0);
  Buffer<int32_t> table(ids);
  Buffer<void*> segments(std::vector<void*>{cache.ptr});
  Buffer<uint8_t> work(dsa_scratch_bytes(n));
  std::vector<float> query(1024), key(128), weights(8), value(256);
  query[7*128] = key[0] = weights[7] = 1;
  value[255] = 2048;
  Buffer<float> zero(std::vector<float>(8192)), iq(query), ik(key), iw(weights), v(value), out(8192);
  gpu_flash_dsa(out.ptr,zero.ptr,zero.ptr,v.ptr,iq.ptr,ik.ptr,iw.ptr,segments.ptr,table.ptr,work.ptr,n-1,Draft);
  auto y = out.Get();
  for (int i=0;i<8192;++i) Require(y[i] == float(i%256==255),"Flash selected the wrong DSA rows");
}

// More than one query tile, a page boundary, ties at the sparse cutoff,
// and a tail that must not see a later key from the same panel.
void CheckAttentionPanel(int pos,int n,bool ties) {
  using Row=dsa_detail::Row<false>;
  std::mt19937 rng(122+pos);
  auto random=[&](int count) {
    std::vector<float> v(count);
    for (float& x : v) x=float(int(rng()%511)-255)/128.f;
    return v;
  };
  const int pages=(pos+n+63)/64;
  std::vector<Row> prefix(pages*64);
  for (auto& row:prefix) {
    auto kv=random(640);
    dsa_detail::store_row(row,kv.data(),kv.data()+256,kv.data()+512);
  }
  std::vector<int32_t> ids(pages);
  std::iota(ids.rbegin(),ids.rend(),0);
  Buffer<int32_t> table(ids);
  Buffer<Row> a(prefix), b(prefix);
  Buffer<void*> sa(std::vector<void*>{a.ptr}), sb(std::vector<void*>{b.ptr});
  Buffer<uint8_t> work(dsa_scratch_bytes(pos+n));
  Buffer<flash::attention::Query> scratch(flash::attention::kBlock);
  Buffer<float> q(random(n*8192)),k(random(n*256)),v(random(n*256)),iq(random(n*1024)),ik(random(n*128));
  Buffer<float> iw(ties ? std::vector<float>(n*8) : random(n*8)), ref(n*8192), out(n*8192);
  for (int i=0;i<n;i++)
    gpu_flash_dsa(ref.ptr+i*8192,q.ptr+i*8192,k.ptr+i*256,v.ptr+i*256,iq.ptr+i*1024,ik.ptr+i*128,
                  iw.ptr+i*8,sa.ptr,table.ptr,work.ptr,pos+i,false);
  flash::attention::Panel(out.ptr,q.ptr,k.ptr,v.ptr,iq.ptr,ik.ptr,iw.ptr,sb.ptr,table.ptr,scratch.ptr,pos,n);
  const auto expected=ref.Get(),actual=out.Get();
  Require(!std::memcmp(a.Get().data(),b.Get().data(),prefix.size()*sizeof(Row)),"Flash panel KV difference");
  for (size_t j=0;j<expected.size();j++) if (std::memcmp(&expected[j],&actual[j],sizeof(float))) {
    std::fprintf(stderr,"pos=%d row=%zu col=%zu want=%a got=%a\n",pos,j/8192,j%8192,expected[j],actual[j]);
    throw std::runtime_error("Flash panel attention difference");
  }
}

void CheckTeacher() {
  using Row = dsa_detail::Row<true>;
  constexpr int n=3;
  std::vector<float> data(256*n);
  for (int i=0;i<256*n;++i) data[i]=float(i-123)/17;
  Buffer<float> x(data);
  Buffer<Row> cache(128);
  Buffer<int32_t> pages(std::vector<int32_t>{1,0});
  Buffer<void*> segments(std::vector<void*>{cache.ptr});
  gpu_flash_teach(x.ptr,x.ptr,x.ptr,segments.ptr,pages.ptr,62,n);
  const auto actual = cache.Get();
  for (int i=0;i<n;++i) {
    Row expected;
    dsa_detail::store_row(expected,data.data()+i*256,data.data()+i*256,data.data()+i*128);
    Require(!std::memcmp(&actual[(127+i)%128],&expected,sizeof(Row)),"Flash MTP teach mismatch");
  }
}
}  // namespace

int main() {
  CheckGdp();
  CheckScan();
  CheckHalfPanel();
  CheckDsa<false>();
  CheckDsa<true>();
  CheckTeacher();
  CheckAttentionPanel(0,73,false);
  CheckAttentionPanel(2045,70,false);
  CheckAttentionPanel(3137,7,true);
  CheckAttentionPanel(16310,74,false);
  std::puts("Flash GDP, sparse attention and MTP: PASS");
}
