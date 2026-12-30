// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/flash_ops.h"
#include <random>

namespace {
using namespace crucible::nemochonk;
using fixture::Buffer;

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
  CheckDsa<false>();
  CheckDsa<true>();
  CheckTeacher();
  std::puts("Flash GDP, sparse attention and MTP: PASS");
}
