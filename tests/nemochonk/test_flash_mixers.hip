// SPDX-License-Identifier: Apache-2.0
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/flash_ops.h"
#include "../../engine/model/nemochonk/flash_attention.h"
#include "../../engine/model/nemochonk/flash_scan.h"
#include "../../engine/model/nemochonk/flash_half.h"
#include "../../engine/model/nemochonk/flash_fused_ops.h"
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
    for (int n : {1,2,3,4,5,8,9,16,17,32,67}) {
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
  for (int n : {1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 32, 67}) {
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
  for (int out : {40, 120, 512, 1024}) {
    // Seven-bit mantissas are exact in FP16 and BF16, so one reference serves both panel paths.
    std::vector<uint16_t> w(size_t(out) * in), w_bf(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
      const float value = float(int(rng() % 255) - 127) / 256.f;
      w[i] = crucible::exl3_host::F32ToHalfBits(value);
      w_bf[i] = uint16_t(__builtin_bit_cast(uint32_t, value) >> 16);
    }
    Buffer<uint16_t> weight_bf(w_bf);
    Buffer<uint16_t> weight(w);
    const auto* data = reinterpret_cast<const __half*>(weight.ptr);
    for (int n : {32, 140, 520}) {
      std::vector<float> x(size_t(n) * in);
      for (float& v : x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
      Buffer<float> input(x), expected(size_t(n) * out), actual(size_t(n) * out);
      flash::HalfProjection<<<dim3((out + 3) / 4, n), 128>>>(expected.ptr, input.ptr, data, in, out);
      HIP_OK(hipGetLastError());
      for (bool dense : {false, true}) {
        if (dense) flash::ProjectBfPanel(actual.ptr, input.ptr, weight_bf.ptr, in, out, n);
        else flash::ProjectHalf(actual.ptr, input.ptr, data, in, out, n, true);
        auto e = expected.Get(), a = actual.Get();
        double err2 = 0, ref2 = 0;
        for (size_t i = 0; i < e.size(); ++i) {
          double d = double(e[i]) - double(a[i]);
          err2 += d * d;
          ref2 += double(e[i]) * double(e[i]);
        }
        Require(std::sqrt(err2 / (ref2 + 1e-12)) < 5e-4, dense ? "Flash dense panel relative error too high"
                                                                : "Flash half panel relative error too high");
      }
    }
  }
  // A NaN with a full mantissa must stay a NaN in the BF16 panel.
  {
    std::vector<float> x(size_t(32) * in, 1.f);
    x[size_t(3) * in + 5] = __builtin_bit_cast(float, 0x7fffffffu);
    x[size_t(9) * in + 6] = __builtin_bit_cast(float, 0xffffffffu);
    Buffer<float> input(x), y(size_t(32) * 40);
    Buffer<uint16_t> ones(std::vector<uint16_t>(size_t(40) * in, 0x3f80));
    flash::ProjectBfPanel(y.ptr, input.ptr, ones.ptr, in, 40, 32);
    const auto got = y.Get();
    for (int r = 0; r < 32; ++r) for (int c = 0; c < 40; ++c)
      Require(std::isnan(got[size_t(r) * 40 + c]) == (r == 3 || r == 9), "Flash dense panel changed a NaN input");
  }
  // Verify ProjectHalfPair(..., fast=true) matches independent HalfProjection calls.
  std::vector<uint16_t> w0(size_t(40) * in), w1(size_t(120) * in);
  for (auto& v : w0) v = crucible::exl3_host::F32ToHalfBits(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
  for (auto& v : w1) v = crucible::exl3_host::F32ToHalfBits(std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng));
  Buffer<uint16_t> dw0(w0), dw1(w1);
  const auto* p0 = reinterpret_cast<const __half*>(dw0.ptr);
  const auto* p1 = reinterpret_cast<const __half*>(dw1.ptr);
  for (int n : {32, 140}) {
    std::vector<float> x(size_t(n) * in);
    for (float& v : x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    Buffer<float> input(x), e0(size_t(n) * 40), e1(size_t(n) * 120), a0(size_t(n) * 40), a1(size_t(n) * 120);
    flash::HalfProjection<<<dim3((40 + 3) / 4, n), 128>>>(e0.ptr, input.ptr, p0, in, 40);
    flash::HalfProjection<<<dim3((120 + 3) / 4, n), 128>>>(e1.ptr, input.ptr, p1, in, 120);
    HIP_OK(hipGetLastError());
    flash::ProjectHalfPair(a0.ptr, p0, 40, a1.ptr, p1, 120, input.ptr, n, true);
    for (auto [ep, ap] : std::array<std::pair<std::vector<float>, std::vector<float>>, 2>{{{e0.Get(), a0.Get()}, {e1.Get(), a1.Get()}}}) {
      double err2 = 0, ref2 = 0;
      for (size_t i = 0; i < ep.size(); ++i) {
        const double d = double(ep[i]) - double(ap[i]);
        err2 += d * d;
        ref2 += double(ep[i]) * double(ep[i]);
      }
      Require(std::sqrt(err2 / (ref2 + 1e-12)) < 5e-4, "Flash ProjectHalfPair fast relative error too high");
    }
  }
}

__global__ void DecodeAllCodes(uint4* out) {
  const uint32_t c = threadIdx.x * 8;
  const uint32_t low = c | (c + 1) << 8 | (c + 2) << 16 | (c + 3) << 24;
  out[threadIdx.x] = flash::attention::DecodeCodes({low, low + 0x04040404u});
}

// WMMA panels decode the stored codes, also the subnormal ones, to the FP16 values of unpack_fp8.
void CheckCodeDecode() {
  Buffer<uint4> out(32);
  DecodeAllCodes<<<1, 32>>>(out.ptr);
  NK_CHECK(hipGetLastError());
  const auto got = out.Get();
  std::vector<uint16_t> bits(256);
  std::memcpy(bits.data(), got.data(), 512);
  for (int c = 0; c < 256; ++c) {
    if ((c & 127) == 127) continue;  // NaN is not a stored code.
    Require(bits[c] == crucible::exl3_host::F32ToHalfBits(dsa_detail::unpack_fp8(uint8_t(c))), "FP8 code decode differs");
  }
}

void CheckFusedOps() {
  std::mt19937 rng(912);
  auto rand_f = [&](int n) {
    std::vector<float> v(n);
    for (float& x : v) x = std::uniform_real_distribution<float>(-2.f, 2.f)(rng);
    return v;
  };
  auto rand_bf = [&](int n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, std::uniform_real_distribution<float>(-2.f, 2.f)(rng)) >> 16);
    return v;
  };
  constexpr int rows = 3;
  Buffer<float> wide_ref(rand_f(rows * 3 * flash::kDim)), wide_got(wide_ref.Get());
  Buffer<float> upd(rand_f(rows * flash::kDim)), routed(rand_f(rows * flash::kDim));
  Buffer<uint16_t> r0(rand_bf(3)), r1(rand_bf(3)), n0(rand_bf(flash::kDim)), n1(rand_bf(flash::kDim));
  Buffer<uint16_t> wl(rand_bf(3)), rl(rand_bf(3));
  Buffer<float> d0_ref(rows * flash::kDim), d0_got(rows * flash::kDim);
  Buffer<float> d1_ref(rows * flash::kDim), d1_got(rows * flash::kDim);

  // ReadNorm & ReadNormPair
  GpuOps::Read(d0_ref.ptr, wide_ref.ptr, r0.ptr, rows, flash::kDim);
  GpuOps::Norm(d0_ref.ptr, d0_ref.ptr, n0.ptr, nullptr, rows, flash::kDim);
  flash::fused::ReadNorm(d0_got.ptr, wide_got.ptr, r0.ptr, n0.ptr, rows);
  Require(d0_ref.Get() == d0_got.Get(), "fused ReadNorm differs");

  GpuOps::Read(d1_ref.ptr, wide_ref.ptr, r1.ptr, rows, flash::kDim);
  GpuOps::Norm(d1_ref.ptr, d1_ref.ptr, n1.ptr, nullptr, rows, flash::kDim);
  flash::fused::ReadNormPair(d0_got.ptr, r0.ptr, n0.ptr, d1_got.ptr, r1.ptr, n1.ptr, wide_got.ptr, rows);
  Require(d0_ref.Get() == d0_got.Get() && d1_ref.Get() == d1_got.Get(), "fused ReadNormPair differs");

  // The BF16 residual streams of prompt panels hold the same rounded values.
  auto to_bf = [](std::vector<float> v) {
    std::vector<uint16_t> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), crucible::exl3_host::F32ToBf16Bits);
    return out;
  };
  Buffer<float> wide_rounded(wide_ref.Get());
  GpuOps::Round(wide_rounded.ptr, rows * 3 * flash::kDim);
  const Buffer<uint16_t> wide_bf(to_bf(wide_rounded.Get()));
  flash::fused::ReadNormPair(d0_ref.ptr, r0.ptr, n0.ptr, d1_ref.ptr, r1.ptr, n1.ptr, wide_rounded.ptr, rows);
  flash::fused::ReadNormPair<uint16_t>(d0_got.ptr, r0.ptr, n0.ptr, d1_got.ptr, r1.ptr, n1.ptr, wide_bf.ptr, rows);
  Require(d0_ref.Get() == d0_got.Get() && d1_ref.Get() == d1_got.Get(), "BF16 ReadNormPair differs");
  {
    Buffer<float> wf(wide_rounded.Get());
    Buffer<uint16_t> wb(wide_bf.Get());
    flash::fused::StepResidualNorm<true, true>(wf.ptr, upd.ptr, routed.ptr, wl.ptr, rl.ptr, d0_ref.ptr, r0.ptr, n0.ptr,
                                               d1_ref.ptr, r1.ptr, n1.ptr, rows);
    flash::fused::StepResidualNorm<true, true, uint16_t>(wb.ptr, upd.ptr, routed.ptr, wl.ptr, rl.ptr, d0_got.ptr, r0.ptr,
                                                         n0.ptr, d1_got.ptr, r1.ptr, n1.ptr, rows);
    Require(to_bf(wf.Get()) == wb.Get(), "BF16 StepResidualNorm wide differs");
    Require(d0_ref.Get() == d0_got.Get() && d1_ref.Get() == d1_got.Get(), "BF16 StepResidualNorm output differs");
  }

  // StepResidualNorm across all 4 (HasRouted, Pair) specializations
  auto check_step = [&]<bool HasRouted, bool Pair>() {
    Buffer<float> wr(wide_ref.Get()), wg(wide_ref.Get());
    Buffer<float> u_ref(upd.Get()), r_ref(routed.Get());
    GpuOps::Round(u_ref.ptr, rows * flash::kDim);
    if constexpr (HasRouted) {
      GpuOps::Round(r_ref.ptr, rows * flash::kDim);
      GpuOps::Add(u_ref.ptr, u_ref.ptr, r_ref.ptr, rows * flash::kDim, false);
    }
    GpuOps::Write(wr.ptr, u_ref.ptr, wl.ptr, rl.ptr, rows, flash::kDim);
    GpuOps::Read(d0_ref.ptr, wr.ptr, r0.ptr, rows, flash::kDim);
    GpuOps::Norm(d0_ref.ptr, d0_ref.ptr, n0.ptr, nullptr, rows, flash::kDim);
    if constexpr (Pair) {
      GpuOps::Read(d1_ref.ptr, wr.ptr, r1.ptr, rows, flash::kDim);
      GpuOps::Norm(d1_ref.ptr, d1_ref.ptr, n1.ptr, nullptr, rows, flash::kDim);
    }
    flash::fused::StepResidualNorm<HasRouted, Pair>(
        wg.ptr, upd.ptr, HasRouted ? routed.ptr : nullptr, wl.ptr, rl.ptr,
        d0_got.ptr, r0.ptr, n0.ptr, Pair ? d1_got.ptr : nullptr, Pair ? r1.ptr : nullptr, Pair ? n1.ptr : nullptr, rows);
    Require(wr.Get() == wg.Get(), "fused StepResidualNorm wide differs");
    Require(d0_ref.Get() == d0_got.Get(), "fused StepResidualNorm dst0 differs");
    if constexpr (Pair) Require(d1_ref.Get() == d1_got.Get(), "fused StepResidualNorm dst1 differs");
  };
  check_step.template operator()<false, false>();
  check_step.template operator()<true, false>();
  check_step.template operator()<false, true>();
  check_step.template operator()<true, true>();

  // MixNorm
  Buffer<float> exps(rand_f(rows * kTop * flash::kRank)), exps_ref(exps.Get()), mix(rand_f(rows * kTop));
  Buffer<uint16_t> rn(rand_bf(flash::kRank));
  Buffer<float> m_ref(rows * flash::kRank), m_got(rows * flash::kRank);
  GpuOps::Round(exps_ref.ptr, rows * kTop * flash::kRank);
  GpuOps::Mix(m_ref.ptr, exps_ref.ptr, mix.ptr, flash::kRank, rows, kTop);
  GpuOps::Norm(m_ref.ptr, m_ref.ptr, rn.ptr, nullptr, rows, flash::kRank, true);
  flash::fused::MixNorm(m_got.ptr, exps.ptr, mix.ptr, rn.ptr, rows);
  Require(m_ref.Get() == m_got.Get(), "fused MixNorm differs");
  const Buffer<uint16_t> exps_bf(to_bf(exps_ref.Get()));
  flash::fused::MixNorm<uint16_t>(m_got.ptr, exps_bf.ptr, mix.ptr, rn.ptr, rows);
  Require(m_ref.Get() == m_got.Get(), "BF16 MixNorm differs");

  // RoundQkv
  Buffer<float> qr(rand_f(rows * 8192)), kr(rand_f(rows * 256)), vr(rand_f(rows * 256));
  Buffer<float> qg(qr.Get()), kg(kr.Get()), vg(vr.Get());
  GpuOps::Round(qr.ptr, rows * 8192);
  GpuOps::Round(kr.ptr, rows * 256);
  GpuOps::Round(vr.ptr, rows * 256);
  flash::fused::RoundQkv(qg.ptr, kg.ptr, vg.ptr, rows);
  Require(qr.Get() == qg.Get() && kr.Get() == kg.Get() && vr.Get() == vg.Get(), "fused RoundQkv differs");

  // EmbedWide1
  auto tbl_h = rand_bf(4 * flash::kDim);
  Buffer<uint16_t> tbl(tbl_h);
  Buffer<float> ew(3 * flash::kDim);
  flash::fused::EmbedWide1(ew.ptr, tbl.ptr, 2);
  auto ew_h = ew.Get();
  for (int c = 0; c < flash::kDim; ++c) {
    const float want = __builtin_bit_cast(float, uint32_t(tbl_h[size_t(2) * flash::kDim + c]) << 16);
    Require(ew_h[c] == want && ew_h[flash::kDim + c] == want && ew_h[2 * flash::kDim + c] == want, "fused EmbedWide1 differs");
  }

  // RoundLayerNorm128
  Buffer<float> ikr(rand_f(rows * 128)), ikg(ikr.Get());
  Buffer<uint16_t> kw(rand_bf(128)), kb(rand_bf(128));
  GpuOps::Round(ikr.ptr, rows * 128);
  GpuOps::Norm(ikr.ptr, ikr.ptr, kw.ptr, kb.ptr, rows, 128);
  flash::fused::RoundLayerNorm128(ikg.ptr, kw.ptr, kb.ptr, rows);
  Require(ikr.Get() == ikg.Get(), "fused RoundLayerNorm128 differs");

  // Activate
  for (bool native : {false, true}) {
    Buffer<float> ar(rand_f(4096)), ag(ar.Get());
    GpuOps::Activate(ar.ptr, 4096, native);
    flash::fused::Activate(ag.ptr, 4096, native);
    Require(ar.Get() == ag.Get(), "fused Activate differs");
  }
}

void CheckGdpScalar() {
  std::mt19937 rng(913);
  auto rand_f = [&](int n) {
    std::vector<float> v(n);
    for (float& x : v) x = float(int(rng() % 255) - 127) / 64.f;
    return v;
  };
  auto rand_bf = [&](int n) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = static_cast<uint16_t>(__builtin_bit_cast(uint32_t, float(int(rng() % 127) - 63) / 64.f) >> 16);
    return v;
  };
  auto init = rand_f(flash::scan::kLayerFloats);
  Buffer<float> q(rand_f(flash::kQWidth)), k(rand_f(flash::kKWidth)), v(rand_f(flash::kVWidth));
  Buffer<float> g(rand_f(flash::kGateWidth)), d(rand_f(40)), b(rand_f(120));
  Buffer<uint16_t> qc(rand_bf(4 * flash::kQWidth)), kc(rand_bf(4 * flash::kKWidth)), vc(rand_bf(4 * flash::kVWidth));
  Buffer<uint16_t> al(rand_bf(40)), dt(rand_bf(40)), nm(rand_bf(flash::kGateWidth));
  Buffer<float> s_ref(init), s_got(init), y_ref(flash::kGateWidth), y_got(flash::kGateWidth);
  gpu_flash_gdp(y_ref.ptr, q.ptr, k.ptr, v.ptr, g.ptr, d.ptr, b.ptr, qc.ptr, kc.ptr, vc.ptr, al.ptr, dt.ptr, nm.ptr, s_ref.ptr);
  flash::scan::RunScalar(y_got.ptr, q.ptr, k.ptr, v.ptr, g.ptr, d.ptr, b.ptr, qc.ptr, kc.ptr, vc.ptr, al.ptr, dt.ptr, nm.ptr, s_got.ptr);
  Require(y_ref.Get() == y_got.Get(), "GdpScalar output differs");
  Require(s_ref.Get() == s_got.Get(), "GdpScalar state differs");
}

void CheckDecodeBatch() {
  using Row = dsa_detail::Row<false>;
  std::mt19937 rng(914);
  auto rand_f = [&](int n) {
    std::vector<float> v(n);
    for (float& x : v) x = float(int(rng() % 511) - 255) / 128.f;
    return v;
  };
  constexpr int rows = 4;
  const std::array<int, rows> positions{0, 17, 65, 193};
  // Distinct non-overlapping reversed page slices per slot (total 10 pages = 640 rows).
  const std::vector<int32_t> flat_pages{9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
  const std::array<int, rows> page_offs{0, 1, 2, 4};
  std::vector<Row> init(size_t(10) * 64);
  for (int r = 0; r < rows; ++r) {
    for (int p = 0; p < positions[r]; ++p) {
      const int phys = flat_pages[page_offs[r] + p / 64] * 64 + (p % 64);
      for (int m = 0; m < 2; ++m) {
        init[phys].scales[m][0] = 0.25f;
        init[phys].scales[m][1] = 0.5f;
        for (int d = 0; d < 256; ++d) init[phys].kv[m][d] = uint8_t((phys * 13 + d * 7 + m * 3) & 0x77);
      }
      init[phys].index.scale = 0.5f;
      for (int d = 0; d < 128; ++d) init[phys].index.codes[d] = uint8_t((phys * 5 + d * 11) & 0x77);
    }
  }
  Buffer<Row> kv_ref(init), kv_got(init);
  Buffer<void*> seg_ref(std::vector<void*>{kv_ref.ptr}), seg_got(std::vector<void*>{kv_got.ptr});
  Buffer<int32_t> pages(flat_pages);
  Buffer<float> q(rand_f(rows * 8192)), k(rand_f(rows * 256)), v(rand_f(rows * 256));
  Buffer<float> iq(rand_f(rows * 1024)), ik(rand_f(rows * 128)), iw(rand_f(rows * 8));
  Buffer<float> y_ref(rows * 8192), y_got(rows * 8192);
  Buffer<uint8_t> work(dsa_scratch_bytes(256));
  Buffer<flash::attention::Query> scratch(flash::attention::kBlock);
  flash::attention::DecodeBatchArgs dargs{};
  int max_pos = 0;
  for (int r = 0; r < rows; ++r) {
    dargs.pos[r] = positions[r];
    dargs.page_off[r] = page_offs[r];
    max_pos = std::max(max_pos, positions[r]);
    gpu_flash_dsa(y_ref.ptr + r * 8192, q.ptr + r * 8192, k.ptr + r * 256, v.ptr + r * 256,
                  iq.ptr + r * 1024, ik.ptr + r * 128, iw.ptr + r * 8,
                  seg_ref.ptr, pages.ptr + page_offs[r], work.ptr, positions[r], false);
  }
  flash::attention::DecodeBatch(y_got.ptr, q.ptr, k.ptr, v.ptr, ik.ptr, seg_got.ptr, pages.ptr, scratch.ptr, dargs, rows, max_pos);
  Require(!std::memcmp(kv_ref.Get().data(), kv_got.Get().data(), init.size() * sizeof(Row)), "DecodeBatch KV differs");
  Require(y_ref.Get() == y_got.Get(), "DecodeBatch output differs");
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
  CheckGdpScalar();
  CheckScan();
  CheckScanFast();
  CheckCodeDecode();
  CheckFusedOps();
  CheckHalfPanel();
  CheckHalfWmma();
  CheckDecodeBatch();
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
