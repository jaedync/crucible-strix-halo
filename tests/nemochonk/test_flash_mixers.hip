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
  // Verify fused decay+beta pair matches independent HalfProjection bit for bit.
  std::vector<uint16_t> w0(in * 40), w1(in * 120);
  for (auto& v : w0) v = crucible::exl3_host::F32ToHalfBits(std::uniform_real_distribution<float>(-1, 1)(rng));
  for (auto& v : w1) v = crucible::exl3_host::F32ToHalfBits(std::uniform_real_distribution<float>(-1, 1)(rng));
  Buffer<uint16_t> dw0(w0), dw1(w1);
  auto* p0 = reinterpret_cast<const __half*>(dw0.ptr);
  auto* p1 = reinterpret_cast<const __half*>(dw1.ptr);
  for (int n : {1, 2, 3, 4, 5, 7, 8, 12}) {
    Buffer<float> e0(n * 40), e1(n * 120), a0(n * 40), a1(n * 120);
    flash::HalfProjection<<<dim3((40 + 3) / 4, n), 128>>>(e0.ptr, input.ptr, p0, in, 40);
    flash::HalfProjection<<<dim3((120 + 3) / 4, n), 128>>>(e1.ptr, input.ptr, p1, in, 120);
    NK_CHECK(hipGetLastError());
    flash::ProjectHalfPair(a0.ptr, p0, 40, a1.ptr, p1, 120, input.ptr, n);
    Require(!std::memcmp(e0.Get().data(), a0.Get().data(), n * 40 * 4), "Flash half pair decay differs");
    Require(!std::memcmp(e1.Get().data(), a1.Get().data(), n * 120 * 4), "Flash half pair beta differs");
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
  // Verify multi-slot RunBatch with non-temporal prefix snapshots.
  Buffer<float> bank0(initial), bank1(initial), snap0(size), snap1(size), ref0(initial), ref1(initial);
  Buffer<float> ybatch(5 * flash::kGateWidth), yref(5 * flash::kGateWidth);
  for (int j = 0; j < 3; j++) {
    gpu_flash_gdp(yref.ptr + j * flash::kGateWidth, p + j * flash::kQWidth, p + j * flash::kKWidth,
                  p + j * flash::kVWidth, p + j * flash::kGateWidth, p + j * 40, p + j * 120,
                  w, w, w, w, w, w, ref0.ptr);
    if (j == 0) NK_CHECK(hipMemcpy(snap0.ptr, ref0.ptr, size * 4, hipMemcpyDeviceToDevice));
    if (j == 1) NK_CHECK(hipMemcpy(snap1.ptr, ref0.ptr, size * 4, hipMemcpyDeviceToDevice));
  }
  for (int j = 3; j < 5; j++) {
    gpu_flash_gdp(yref.ptr + j * flash::kGateWidth, p + j * flash::kQWidth, p + j * flash::kKWidth,
                  p + j * flash::kVWidth, p + j * flash::kGateWidth, p + j * 40, p + j * 120,
                  w, w, w, w, w, w, ref1.ptr);
  }
  Buffer<float> got_s0(size), got_s1(size);
  flash::scan::BatchArgs bargs{};
  bargs.slots[0] = {0, 3, bank0.ptr, {got_s0.ptr, got_s1.ptr, nullptr}};
  bargs.slots[1] = {3, 2, bank1.ptr, {nullptr, nullptr, nullptr}};
  flash::scan::RunBatch(ybatch.ptr, p, p, p, p, p, p, w, w, w, w, w, w, bargs, 0, 2);
  Require(!std::memcmp(yref.Get().data(), ybatch.Get().data(), yref.n * 4), "Flash GDP batch output differs");
  Require(!std::memcmp(ref0.Get().data(), bank0.Get().data(), size * 4), "Flash GDP batch bank0 differs");
  Require(!std::memcmp(ref1.Get().data(), bank1.Get().data(), size * 4), "Flash GDP batch bank1 differs");
  Require(!std::memcmp(snap0.Get().data(), got_s0.Get().data(), size * 4), "Flash GDP batch snap0 differs");
  Require(!std::memcmp(snap1.Get().data(), got_s1.Get().data(), size * 4), "Flash GDP batch snap1 differs");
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


void CheckScanFast() {
  std::mt19937 rng(707);
  auto random = [&](int n) {
    std::vector<float> v(n);
    for (float& x : v) x = float(int(rng() % 255) - 127) / 64.f;
    return v;
  };
  auto bf = [&](int n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, float(int(rng() % 127) - 63) / 64.f) >> 16);
    return v;
  };
  for (int count : {16, 137}) {
    auto q_v = random(count * flash::kQWidth), k_v = random(count * flash::kKWidth);
    auto v_v = random(count * flash::kVWidth), g_v = random(count * flash::kGateWidth);
    auto d_v = random(count * 40), b_v = random(count * 120);
    auto qc_v = bf(4 * flash::kQWidth), kc_v = bf(4 * flash::kKWidth), vc_v = bf(4 * flash::kVWidth);
    auto al_v = bf(40), dt_v = bf(40), nm_v = bf(flash::kGateWidth);
    auto init = random(flash::scan::kLayerFloats);
    Buffer<float> q(q_v), k(k_v), v(v_v), g(g_v), d(d_v), b(b_v);
    Buffer<uint16_t> qc(qc_v), kc(kc_v), vc(vc_v), al(al_v), dt(dt_v), nm(nm_v);
    Buffer<float> s_ref(init), s_fast(init), y_ref(size_t(count) * flash::kGateWidth), y_fast(size_t(count) * flash::kGateWidth);
    Buffer<float> scratch(flash::scan::kScanScratchBytes / sizeof(float) + 256);
    flash::scan::Run(y_ref.ptr, q.ptr, k.ptr, v.ptr, g.ptr, d.ptr, b.ptr, qc.ptr, kc.ptr, vc.ptr, al.ptr, dt.ptr, nm.ptr, s_ref.ptr, count, nullptr);
    flash::scan::Run(y_fast.ptr, q.ptr, k.ptr, v.ptr, g.ptr, d.ptr, b.ptr, qc.ptr, kc.ptr, vc.ptr, al.ptr, dt.ptr, nm.ptr, s_fast.ptr, count, scratch.ptr);
    Require(y_ref.Get() == y_fast.Get(), "Flash fast tiled GDP scan output differs");
    Require(s_ref.Get() == s_fast.Get(), "Flash fast tiled GDP scan state differs");
  }
}

void CheckHalfWmma() {
  std::mt19937 rng(808);
  const int in = flash::kDim;
  for (int out : {40, 120, 512}) {
    std::vector<uint16_t> w(size_t(out) * in);
    for (auto& v : w) v = crucible::exl3_host::F32ToHalfBits(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
    Buffer<uint16_t> weight(w);
    const auto* data = reinterpret_cast<const __half*>(weight.ptr);
    for (int n : {32, 140}) {
      std::vector<float> x(size_t(n) * in);
      for (float& v : x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
      Buffer<float> input(x), expected(size_t(n) * out), actual(size_t(n) * out);
      flash::HalfProjection<<<dim3((out + 3) / 4, n), 128>>>(expected.ptr, input.ptr, data, in, out);
      HIP_OK(hipGetLastError());
      flash::ProjectHalf(actual.ptr, input.ptr, data, in, out, n, true);
      auto e = expected.Get(), a = actual.Get();
      double err2 = 0, ref2 = 0;
      for (size_t i = 0; i < e.size(); ++i) {
        double d = double(e[i]) - double(a[i]);
        err2 += d * d;
        ref2 += double(e[i]) * double(e[i]);
      }
      Require(std::sqrt(err2 / (ref2 + 1e-12)) < 5e-4, "Flash HalfWmma relative error too high");
    }
  }
}

void CheckAttentionPanelFast(int pos, int n) {
  using Row = dsa_detail::Row<false>;
  std::mt19937 rng(909 + pos);
  auto random = [&](int count) {
    std::vector<float> v(count);
    for (float& x : v) x = float(int(rng() % 511) - 255) / 128.f;
    return v;
  };
  const int pages = (pos + n + 63) / 64;
  std::vector<Row> init(size_t(pages) * 64);
  for (int i = 0; i < pos; ++i) {
    for (int m = 0; m < 2; ++m) {
      init[i].scales[m][0] = 0.25f; init[i].scales[m][1] = 0.5f;
      for (int d = 0; d < 256; ++d) init[i].kv[m][d] = uint8_t((i * 13 + d * 7 + m * 3) & 0x77);
    }
    init[i].index.scale = 0.5f;
    for (int d = 0; d < 128; ++d) init[i].index.codes[d] = uint8_t((i * 5 + d * 11) & 0x77);
  }
  Buffer<Row> kv_ref(init), kv_fast(init);
  std::vector<void*> seg_ref = {kv_ref.ptr}, seg_fast = {kv_fast.ptr};
  Buffer<void*> s_ref(seg_ref), s_fast(seg_fast);
  std::vector<int32_t> pids(pages);
  std::iota(pids.begin(), pids.end(), 0);
  Buffer<int32_t> table(pids);
  Buffer<float> q(random(n * 8192)), k(random(n * 256)), v(random(n * 256));
  Buffer<float> iq(random(n * 1024)), ik(random(n * 128)), iw(random(n * 8));
  Buffer<float> y_ref(n * 8192), y_fast(n * 8192);
  Buffer<flash::attention::Query> scratch(flash::attention::kBlock);
  flash::attention::Panel(y_ref.ptr, q.ptr, k.ptr, v.ptr, iq.ptr, ik.ptr, iw.ptr, s_ref.ptr, table.ptr, scratch.ptr, pos, n, false);
  flash::attention::Panel(y_fast.ptr, q.ptr, k.ptr, v.ptr, iq.ptr, ik.ptr, iw.ptr, s_fast.ptr, table.ptr, scratch.ptr, pos, n, true);
  auto e = y_ref.Get(), a = y_fast.Get();
  double err2 = 0, ref2 = 0;
  for (size_t i = 0; i < e.size(); ++i) {
    double d = double(e[i]) - double(a[i]);
    err2 += d * d;
    ref2 += double(e[i]) * double(e[i]);
  }
  Require(std::sqrt(err2 / (ref2 + 1e-12)) < 2e-3, "Flash WMMA attention panel relative error too high");
}

int main() {
  CheckGdp();
  CheckScan();
  CheckScanFast();
  CheckHalfPanel();
  CheckHalfWmma();
  CheckDsa<false>();
  CheckDsa<true>();
  CheckTeacher();
  CheckAttentionPanel(0,73,false);
  CheckAttentionPanel(2045,70,false);
  CheckAttentionPanel(3137,7,true);
  CheckAttentionPanel(16310,74,false);
  CheckAttentionPanelFast(0,73);
  CheckAttentionPanelFast(2045,70);
  CheckAttentionPanelFast(16310,74);
  std::puts("Flash GDP, sparse attention and MTP: PASS");
}
