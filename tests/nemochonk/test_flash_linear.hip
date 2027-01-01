// SPDX-License-Identifier: Apache-2.0
// hipcc -std=c++20 -O3 --offload-arch=gfx1151 -I. tests/nemochonk/test_flash_linear.hip -o test_flash_linear
#include "../../engine/model/nemochonk/flash_linear_gpu.h"

#include "../../engine/model/nemochonk/flash_groups.h"
#include "../../engine/model/nemochonk/flash_bundle.h"
#include "../../engine/model/nemochonk/flash_packed.h"
#include "../../engine/model/nemochonk/flash_propose_head.h"
#include <memory>
#include <numeric>
#include <algorithm>
#include <bit>
#include <cmath>
#include <string>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "../../engine/exl3/host_exl3.h"

namespace {
using namespace crucible;
using namespace crucible::nemochonk;

constexpr int kGuard = 64;
constexpr uint32_t kCanary = 0x7fc0beefu;  // a NaN, so an unwritten output also fails the comparison

void Check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

template <class T>
struct Device {
  T* p = nullptr;
  size_t count;
  explicit Device(const std::vector<T>& host) : count(host.size()) {
    Check(hipMalloc(&p, count * sizeof(T)));
    Check(hipMemcpy(p, host.data(), count * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Device() { HIP_OK_CLEANUP(hipFree(p)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

// The exact product is just above an FP16 midpoint. Rounding the normalized
// sum to FP32 first gives a tie, so the even half (0x2a08) must win.
void NormalizationMidpoint() {
  std::vector<float> x(128);
  x[0] = 0x1.11p-1f;
  x[1] = 0x1.03p-14f;
  Device<float> input(x);
  Device<uint16_t> scales(std::vector<uint16_t>(128,0x3c00)), result(std::vector<uint16_t>(128));
  flash::Transform<true><<<1,32>>>(nullptr,input.p,reinterpret_cast<__half*>(result.p),
                                   reinterpret_cast<const __half*>(scales.p),128);
  Check(hipGetLastError());
  std::vector<uint16_t> actual(128);
  Check(hipMemcpy(actual.data(),result.p,actual.size()*sizeof(uint16_t),hipMemcpyDeviceToHost));
  exl3_host::HostWht128Norm(x.data());
  if (exl3_host::F32ToHalfBits(x[0]) != 0x2a08) throw std::runtime_error("invalid normalization fixture");
  for (int i=0;i<128;++i) {
    if (actual[i] != exl3_host::F32ToHalfBits(x[i]))
      throw std::runtime_error("FP32 normalization did not precede FP16 conversion");
  }
}

struct Matrix {
  int in, out, k;
  std::vector<uint32_t> tiles;
  std::vector<uint16_t> suh, svh;

  Matrix(int in, int out, int k, std::mt19937& rng) : in(in), out(out), k(k), suh(in), svh(out) {
    // Start from the checkpoint order, so the test also covers the repack.
    std::vector<uint32_t> file(size_t(in / 16) * (out / 16) * TileDwords(k));
    for (auto& word : file) word = rng();
    tiles.resize(file.size());
    exl3_host::RepackTrellisToCrucible(reinterpret_cast<const uint8_t*>(file.data()), in, out, k, tiles.data());
    std::uniform_real_distribution<float> scale(0.01f, 0.05f);
    for (auto* scales : {&suh, &svh})
      for (auto& s : *scales) s = exl3_host::F32ToHalfBits(rng() & 1 ? scale(rng) : -scale(rng));
  }
};

struct DeviceMatrix {
  Device<uint32_t> tiles;
  Device<uint16_t> suh, svh;
  explicit DeviceMatrix(const Matrix& m) : tiles(m.tiles), suh(m.suh), svh(m.svh) {}
};

std::vector<float> Run(const Matrix& m, const DeviceMatrix& d, const Device<float>& x, int first, int rows) {
  const size_t count = size_t(rows) * m.out;
  std::vector<uint32_t> bits(count + 2 * kGuard, kCanary);
  Device<uint32_t> y(bits);
  if (flash::GpuLinearScratchBytes(rows, m.in, m.out, m.k) != 0) throw std::runtime_error("Unexpected scratch size");
  flash::GpuLinear(reinterpret_cast<float*>(y.p) + kGuard, x.p + size_t(first) * m.in, d.tiles.p, d.suh.p, d.svh.p,
                   rows, m.in, m.out, m.k, nullptr);
  Check(hipDeviceSynchronize());
  Check(hipMemcpy(bits.data(), y.p, bits.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
  for (int i = 0; i < kGuard; ++i)
    if (bits[i] != kCanary || bits[kGuard + count + i] != kCanary) throw std::runtime_error("Write outside the output");
  std::vector<float> result(count);
  std::memcpy(result.data(), bits.data() + kGuard, count * sizeof(float));
  return result;
}

// Compare each row with the scalar reference, and each batch with single rows, bit for bit.
void TestShape(int in, int out, int k, const std::vector<int>& batches) {
  std::mt19937 rng(422 + in * 3 + out * 5 + k);
  const Matrix m(in, out, k, rng);
  const DeviceMatrix d(m);
  const int rows = *std::max_element(batches.begin(), batches.end());
  std::vector<float> x(size_t(rows) * in);
  std::normal_distribution<float> normal;
  for (auto& v : x) v = normal(rng);
  const Device<float> dx(x);

  std::vector<float> single;
  double worst = 0;
  for (int r = 0; r < rows; ++r) {
    std::vector<float> want(out);
    exl3_host::HostMul1MatVec(m.tiles.data(), m.suh.data(), m.svh.data(), nullptr, x.data() + size_t(r) * in, in, out,
                              k, want.data());
    const auto got = Run(m, d, dx, r, 1);
    double error = 0, norm = 0;
    for (int c = 0; c < out; ++c) {
      error += std::pow(double(got[c]) - want[c], 2);
      norm += std::pow(double(want[c]), 2);
    }
    const double relative = std::sqrt(error / norm);
    // The limit of tests/exl3_fronttile_k5_gpu_test.hip. The negated form also rejects a NaN.
    if (!(relative < 2.5e-5)) {
      std::fprintf(stderr, "K code %d %dx%d row %d: rel_l2=%g\n", k, in, out, r, relative);
      throw std::runtime_error("Projection differs from HostMul1MatVec");
    }
    worst = std::max(worst, relative);
    single.insert(single.end(), got.begin(), got.end());
  }
  if (rows >= 16 && (k==1 || k==15 || k==2 || k==25 || k==35 || k==5 || k==6)) {
    Device<uint16_t> xh(std::vector<uint16_t>(size_t(rows)*in));
    Device<float> out_rows(std::vector<float>(size_t(rows)*out));
    flash::GpuPanel(out_rows.p,dx.p,d.tiles.p,d.suh.p,d.svh.p,rows,in,out,k,xh.p);
    std::vector<float> got(single.size());
    Check(hipMemcpy(got.data(),out_rows.p,got.size()*sizeof(float),hipMemcpyDeviceToHost));
    double diff = 0, norm = 0;
    for (size_t i=0;i<got.size();++i) {
      diff += std::pow(double(got[i])-single[i],2);
      norm += std::pow(double(single[i]),2);
    }
    if (!(std::sqrt(diff/norm)<2.5e-5)) throw std::runtime_error("WMMA differs from single rows");
  }
  for (const int batch : batches) {
    const auto got = Run(m, d, dx, 0, batch);
    if (std::memcmp(got.data(), single.data(), got.size() * sizeof(float))) {
      std::fprintf(stderr, "K code %d %dx%d rows %d\n", k, in, out, batch);
      throw std::runtime_error("A batch differs from its single rows");
    }
  }
  std::printf("K code %d %dx%d rows<=%d rel_l2=%.3g batch=exact\n", k, in, out, rows, worst);
}

template <class Call>
void Rejects(const char* name, Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(std::string("Accepted invalid input: ") + name);
}

// A pair with different input and output widths verifies the padded row
// stride. Compare the live columns with two independent dense launches.
void RoutedPair() {
  std::mt19937 rng(1729);
  Matrix m1(128,256,15,rng),m2(128,128,25,rng);
  DeviceMatrix d1(m1), d2(m2);
  std::vector<float> x(128,0.5f);
  Device<float> input(x);
  Device<int> ids(std::vector<int>{1,0});
  Device<flash::ExpertView> views(std::vector<flash::ExpertView>{
    {d1.tiles.p,d1.suh.p,d1.svh.p,128,256,15}, {d2.tiles.p,d2.suh.p,d2.svh.p,128,128,25}});
  std::vector<float> output(512,-99.f);
  Device<float> device(output);
  flash::GpuExpertRows(device.p,input.p,views.p,ids.p,2,128,256,true);
  Check(hipMemcpy(output.data(),device.p,output.size()*sizeof(float),hipMemcpyDeviceToHost));
  const auto first=Run(m2,d2,input,0,1), second=Run(m1,d1,input,0,1);
  if (!std::equal(first.begin(),first.end(),output.begin()) ||
      !std::equal(second.begin(),second.end(),output.begin()+256) || output[128]!=-99.f)
    throw std::runtime_error("Compacted expert rows differ from dense launches");

  // Verify pre-transformed GpuLinear(xh_scratch) matches direct GpuLinear bit-for-bit
  // across out >= 16384, k in {35, 5, 6}, and both single-row and multi-group+tail rows.
  for (int k : {35, 5, 6}) {
    constexpr int in = 5632, out = 16384;
    Matrix lm(in, out, k, rng);
    DeviceMatrix dl(lm);
    for (int rows : {1, 3}) {
      std::vector<float> lx(size_t(rows) * in);
      for (float& v : lx) v = std::uniform_real_distribution<float>(-1, 1)(rng);
      Device<float> dx(lx), y0(std::vector<float>(size_t(rows) * out)), y1(std::vector<float>(size_t(rows) * out));
      Device<uint8_t> scratch(std::vector<uint8_t>(size_t(rows) * in * sizeof(__half)));
      flash::GpuLinear(y0.p, dx.p, dl.tiles.p, dl.suh.p, dl.svh.p, rows, in, out, k, nullptr);
      flash::GpuLinear(y1.p, dx.p, dl.tiles.p, dl.suh.p, dl.svh.p, rows, in, out, k, scratch.p);
      std::vector<float> h0(size_t(rows) * out), h1(size_t(rows) * out);
      Check(hipMemcpy(h0.data(), y0.p, h0.size() * 4, hipMemcpyDeviceToHost));
      Check(hipMemcpy(h1.data(), y1.p, h1.size() * 4, hipMemcpyDeviceToHost));
      if (std::memcmp(h0.data(), h1.data(), h0.size() * 4))
        throw std::runtime_error("GpuLinear pre-transformed scratch differs from direct");
    }
  }
  // Verify persistent C=1 GpuExpertPair matches reference dense W1+Activate+W2 bit-for-bit.
  {
    constexpr int rank = flash::kRank, kTop = 10;
    const std::array widths{1664, 2304, 5248, 7168, 3072, 1664, 4096, 2560, 5632, 2048};
    const std::array codes{1, 15, 2, 25};
    std::vector<std::unique_ptr<DeviceMatrix>> wm;
    std::vector<flash::ExpertView> w1v(kTop), w2v(kTop);
    for (int i = 0; i < kTop; ++i) {
      Matrix m1(rank, widths[i], codes[i % 4], rng), m2(widths[i], rank, codes[(i + 1) % 4], rng);
      auto& d1m = *wm.emplace_back(std::make_unique<DeviceMatrix>(m1));
      auto& d2m = *wm.emplace_back(std::make_unique<DeviceMatrix>(m2));
      w1v[i] = {d1m.tiles.p, d1m.suh.p, d1m.svh.p, rank, widths[i], codes[i % 4]};
      w2v[i] = {d2m.tiles.p, d2m.suh.p, d2m.svh.p, widths[i], rank, codes[(i + 1) % 4]};
    }
    Device<flash::ExpertView> dw1(w1v), dw2(w2v);
    std::vector<int> hids{9, 2, 5, 0, 7, 1, 8, 3, 6, 4};
    Device<int> dids(hids);
    std::vector<float> hx(rank);
    for (float& v : hx) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    Device<float> dx(hx), dy{std::vector<float>(kTop * rank, -99.f)}, mid{std::vector<float>(7168)};
    Device<uint16_t> xh_w2{std::vector<uint16_t>(kTop * flash::kExpert)};
    Device<uint8_t> scratch{std::vector<uint8_t>(65536)};
    flash::GpuExpertPair(dy.p, dx.p, dw1.p, dw2.p, dids.p, kTop, xh_w2.p, scratch.p);
    std::vector<float> got(kTop * rank);
    Check(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
    for (int s = 0; s < kTop; ++s) {
      const int id = hids[s];
      Device<float> ref{std::vector<float>(rank)};
      flash::GpuLinear(mid.p, dx.p, w1v[id].tiles, w1v[id].su, w1v[id].sv, 1, rank, w1v[id].out, w1v[id].k, nullptr);
      GpuOps::Activate(mid.p, w1v[id].out, true);
      flash::GpuLinear(ref.p, mid.p, w2v[id].tiles, w2v[id].su, w2v[id].sv, 1, w2v[id].in, rank, w2v[id].k, nullptr);
      std::vector<float> href(rank);
      Check(hipMemcpy(href.data(), ref.p, rank * 4, hipMemcpyDeviceToHost));
      if (std::memcmp(href.data(), got.data() + s * rank, rank * 4))
        throw std::runtime_error("GpuExpertPair persistent C=1 differs from reference");
    }
  }
}

// Compare each routed pair with the old dense launches, including the
// original 256-row arithmetic boundary inside a larger prompt panel.
void GroupedPair() {
  using crucible::nemochonk::kExperts;
  constexpr int rank=flash::kRank, width=flash::kExpert;
  std::mt19937 rng(422);
  const std::array widths{1664,2304,5248,7168};
  const std::array codes{1,15,2,25};
  std::vector<std::unique_ptr<DeviceMatrix>> weights;
  std::vector<flash::ExpertView> views(2*kExperts);
  for (int i=0;i<4;i++) for (int j=0;j<2;j++) {
    const int in=j?widths[i]:rank,out=j?rank:widths[i],bits=codes[(i+j)%4];
    Matrix matrix(in,out,bits,rng);
    const auto& w=*weights.emplace_back(std::make_unique<DeviceMatrix>(matrix));
    views[i+j*kExperts]={w.tiles.p,w.suh.p,w.svh.p,in,out,bits};
  }
  Device<flash::ExpertView> table(views);
  Device<flash::groups::Plan> plan(std::vector<flash::groups::Plan>(1));
  // A negative count is a decode batch with skewed routes, so tiles of one to eight rows run together.
  for (int shape : {1,2,3,4,5,6,7,8,9,15,16,17,63,64,65,127,128,129,130,143,144,256,257,271,512,1024,-2,-5,-8,-16,-32}) {
    const int n=std::abs(shape);
    const bool skewed=shape<0;
    std::vector<int> ids(n*4);
    for (int row=0;row<n;row++) {
      std::iota(ids.begin()+4*row,ids.begin()+4*row+4,0);
      std::shuffle(ids.begin()+4*row,ids.begin()+4*row+4,rng);
    }
    if (skewed) for (int& id : ids) id=std::countr_zero(8u|unsigned(rng()));
    std::vector<float> x(n*rank);
    for (auto& v : x) v=std::uniform_real_distribution<float>(-1,1)(rng);
    Device<int> routes(ids);
    Device<float> input(x),mid(std::vector<float>(ids.size()*width,NAN));
    Device<uint16_t> xh(std::vector<uint16_t>(ids.size()*width));
    std::vector<float> got(ids.size()*rank+2*kGuard,-99.f);
    Device<float> output(got),expected(std::vector<float>(n*rank));
    for (bool decode : {false,true}) {
      if (decode ? n>32 : skewed) continue;
      flash::groups::Run(plan.p,table.p,routes.p,n,4,input.p,mid.p,xh.p,output.p+kGuard,decode);
      Check(hipMemcpy(got.data(),output.p,got.size()*sizeof(float),hipMemcpyDeviceToHost));
      for (int i=0;i<kGuard;i++) if (got[i]!=-99.f || got[got.size()-i-1]!=-99.f)
        throw std::runtime_error("routed output guard");
      // BF16 outputs, with only the bit rates of this table launched, are the rounded FP32 outputs.
      uint8_t masks[2]={};
      for (int i=0;i<4;i++) for (int j=0;j<2;j++)
        masks[j]|=uint8_t(1u<<flash::ExpertKIdx(views[i+j*kExperts].k));
      std::vector<uint16_t> bf(ids.size()*rank);
      Device<uint16_t> rounded(bf);
      flash::groups::Run(plan.p,table.p,routes.p,n,4,input.p,mid.p,xh.p,rounded.p,decode,false,masks[0],masks[1]);
      Check(hipMemcpy(bf.data(),rounded.p,bf.size()*sizeof(uint16_t),hipMemcpyDeviceToHost));
      for (size_t i=0;i<bf.size();i++) if (bf[i]!=exl3_host::F32ToBf16Bits(got[kGuard+i]))
        throw std::runtime_error("BF16 routed output differs from the rounded FP32 output");
      for (int id=0;id<4;id++) {
        for (int r=0;r<n;r+=kExactChunk) {
          const int count=std::min(n-r,kExactChunk);
          auto project=[&](const flash::ExpertView& w,float* y,const float* src) {
            if (count>=16 && !decode) flash::GpuPanel(y,src,w.tiles,w.su,w.sv,count,w.in,w.out,w.k,xh.p);
            else flash::GpuLinear(y,src,w.tiles,w.su,w.sv,count,w.in,w.out,w.k,nullptr);
          };
          project(views[id],mid.p,input.p+r*rank);
          GpuOps::Activate(mid.p,count*widths[id],true);
          project(views[id+kExperts],expected.p+r*rank,mid.p);
        }
        std::vector<float> ref(x.size());
        Check(hipMemcpy(ref.data(),expected.p,x.size()*sizeof(float),hipMemcpyDeviceToHost));
        for (int s=0;s<int(ids.size());s++) if (ids[s]==id &&
            std::memcmp(ref.data()+s/4*rank,got.data()+kGuard+s*rank,rank*sizeof(float))) {
          std::fprintf(stderr,"group mismatch n=%d slot=%d expert=%d decode=%d\n",n,s,id,int(decode));
          throw std::runtime_error("grouped pair differs from dense");
        }
      }
    }
  }
}

// Each projection must retain its own input scale, tiles and output stride.
void Combined() {
  std::mt19937 rng(786);
  constexpr int in=5632;
  constexpr int most=32;
  std::vector<float> values(most*in);
  for (float& x : values) x=std::uniform_real_distribution<float>(-1,1)(rng);
  Device<float> inputs(values);
  for (int k : {35,5}) {
    std::array<int,4> widths={5120,15360,7680,2560};
    std::vector<std::unique_ptr<DeviceMatrix>> matrices;
    std::vector<std::unique_ptr<Device<float>>> outputs;
    flash::linear_gpu::Bundle bundle{};
    for (int i=0;i<4;i++) {
      Matrix m(in,widths[i],k,rng);
      auto& w=*matrices.emplace_back(std::make_unique<DeviceMatrix>(m));
      auto& out=*outputs.emplace_back(std::make_unique<Device<float>>(std::vector<float>(most*widths[i])));
      bundle.views[i]={w.tiles.p,w.suh.p,w.svh.p,in,widths[i],k};
      bundle.outputs[i]=out.p;
    }
    Device<uint32_t> scratch(std::vector<uint32_t>(size_t(4) * most * (in / 2)));
    for (int n : {1,2,3,4,5,6,8,9,12,13,15,16,21,28,32}) {
      // The same inputs recur at each size. Old rows must not hide a missing store.
      for (const auto& out : outputs) Check(hipMemset(out->p, 0xff, out->count * sizeof(float)));
      flash::linear_gpu::RunBundle(bundle,inputs.p,n,scratch.p);
      for (int i=0;i<4;i++) {
        const auto& m=bundle.views[i];
        std::vector<float> expected(n*m.out),got(n*m.out);
        Device<float> ref(expected);
        flash::GpuLinear(ref.p,inputs.p,m.tiles,m.su,m.sv,n,m.in,m.out,m.k,nullptr);
        Check(hipMemcpy(expected.data(),ref.p,n*m.out*4,hipMemcpyDeviceToHost));
        Check(hipMemcpy(got.data(),bundle.outputs[i],n*m.out*4,hipMemcpyDeviceToHost));
        if (std::memcmp(got.data(),expected.data(),got.size()*4)) throw std::runtime_error("combined Flash QKVG mismatch");
      }
    }
  }
}

// Fused prompt panels against one launch for each projection.
void PanelPairs() {
  std::mt19937 rng(517);
  constexpr int in=1536, width=2560;
  for (int k : {35,5,6}) {
    Matrix m1(in,width,k,rng), m2(width,in,k,rng), m3(in,1024,k,rng);
    DeviceMatrix d1(m1), d2(m2), d3(m3);
    const flash::ExpertView w1{d1.tiles.p,d1.suh.p,d1.svh.p,in,width,k}, w2{d2.tiles.p,d2.suh.p,d2.svh.p,width,in,k},
        w3{d3.tiles.p,d3.suh.p,d3.svh.p,in,1024,k};
    for (int rows : {16,17,64,65,129,256}) {
      std::vector<float> values(size_t(rows)*in);
      for (float& v : values) v=std::uniform_real_distribution<float>(-1,1)(rng);
      Device<float> x(values), mid(std::vector<float>(size_t(rows)*width)), side(std::vector<float>(size_t(rows)*1024));
      Device<float> want(values), got(values), mid_got(std::vector<float>(size_t(rows)*width)),
          side_got(std::vector<float>(size_t(rows)*1024));
      Device<uint16_t> xh1(std::vector<uint16_t>(size_t(rows)*width*2)), xh2(std::vector<uint16_t>(size_t(rows)*width));
      auto same=[](const Device<float>& a,const Device<float>& b,size_t n) {
        std::vector<float> u(n),v(n);
        Check(hipMemcpy(u.data(),a.p,n*sizeof(float),hipMemcpyDeviceToHost));
        Check(hipMemcpy(v.data(),b.p,n*sizeof(float),hipMemcpyDeviceToHost));
        return !std::memcmp(u.data(),v.data(),n*sizeof(float));
      };
      flash::GpuPanel(mid.p,x.p,w1.tiles,w1.su,w1.sv,rows,in,width,k,xh1.p);
      flash::GpuPanel(side.p,x.p,w3.tiles,w3.su,w3.sv,rows,in,1024,k,xh1.p);
      flash::GpuPanelMulti<2>({w1,w3},{mid_got.p,side_got.p},x.p,rows,xh1.p);
      if (!same(mid,mid_got,size_t(rows)*width) || !same(side,side_got,size_t(rows)*1024))
        throw std::runtime_error("shared-input panel differs from single panels");
      GpuOps::Activate(mid.p,rows*width,false);
      flash::GpuPanel(want.p,mid.p,w2.tiles,w2.su,w2.sv,rows,width,in,k,xh1.p);
      flash::GpuPanelFfnPair(got.p,x.p,w1,w2,rows,xh1.p,xh2.p);
      if (!same(want,got,values.size())) throw std::runtime_error("fused FFN panel differs from its separate launches");
    }
  }
}

// Bad arguments must fail on the host, before a kernel launch can fault. Zero rows are a no-op, also without buffers.
void PanelGuards() {
  std::mt19937 rng(518);
  constexpr int in=1536, width=2560, rows=17;
  Matrix m1(in,width,5,rng), m2(width,in,5,rng), narrow(in,width,1,rng);
  DeviceMatrix d1(m1), d2(m2), d3(narrow);
  const flash::ExpertView w1{d1.tiles.p,d1.suh.p,d1.svh.p,in,width,5}, w2{d2.tiles.p,d2.suh.p,d2.svh.p,width,in,5},
      w3{d3.tiles.p,d3.suh.p,d3.svh.p,in,width,1};
  Device<float> x(std::vector<float>(size_t(rows)*in)), y(std::vector<float>(size_t(rows+1)*width));
  Device<uint16_t> xh1(std::vector<uint16_t>(size_t(rows)*width)), xh2(std::vector<uint16_t>(size_t(rows)*width));
  auto rejects=[](const char* name,auto fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(std::string("panel accepted ")+name);
  };
  auto pair=[&](float* out,const float* src,const flash::ExpertView& a,const flash::ExpertView& b,uint16_t* s1,uint16_t* s2) {
    flash::GpuPanelFfnPair(out,src,a,b,rows,s1,s2);
  };
  rejects("a null pair output",[&]{ pair(nullptr,x.p,w1,w2,xh1.p,xh2.p); });
  rejects("an unaligned pair output",[&]{ pair(y.p+1,x.p,w1,w2,xh1.p,xh2.p); });
  rejects("a null pair input",[&]{ pair(y.p,nullptr,w1,w2,xh1.p,xh2.p); });
  rejects("null pair scratch",[&]{ pair(y.p,x.p,w1,w2,xh1.p,nullptr); });
  rejects("mismatched pair widths",[&]{ pair(y.p,x.p,w1,w1,xh1.p,xh2.p); });
  rejects("an unsupported pair width",[&]{ pair(y.p,x.p,w3,w2,xh1.p,xh2.p); });
  rejects("an unaligned output",[&]{ flash::GpuPanel(y.p+2,x.p,w1.tiles,w1.su,w1.sv,rows,in,width,5,xh1.p); });
  rejects("a null multi output",[&]{ flash::GpuPanelMulti<1>({w1},{nullptr},x.p,rows,xh1.p); });
  rejects("null multi scratch",[&]{ flash::GpuPanelMulti<1>({w1},{y.p},x.p,rows,nullptr); });
  flash::GpuPanelFfnPair(nullptr,nullptr,w1,w2,0,nullptr,nullptr);
  flash::GpuPanelMulti<1>({w1},{nullptr},nullptr,0,nullptr);
}

// The packed schedule must handle partial final groups without reading or
// writing beyond the rows. Random scales detect indexing errors after WHT.
void PackedProjection() {
  std::mt19937 rng(739);
  for (int in : {1536,2560,5632,7168,8192,22528}) for (int k : {35,5,6}) {
    constexpr int out=1536;
    const Matrix m(in,out,k,rng);
    const DeviceMatrix w(m);
    for (int rows : {1,2,3,4,5,6,7,8,9,11,12,13,15,16,21,25,28,32}) {
      std::vector<float> values(rows*in);
      for (float& v:values) v=std::uniform_real_distribution<float>(-1,1)(rng);
      Device<float> x(values);
      const auto ref=Run(m,w,x,0,rows);
      std::vector<float> got(rows*out+2*kGuard,-99.f);
      Device<float> result(got);
      Device<uint32_t> buffer(std::vector<uint32_t>(size_t((rows+7)/8)*in*4));
      flash::packed::Linear(result.p+kGuard,x.p,w.tiles.p,w.suh.p,w.svh.p,rows,in,out,k,buffer.p);
      Check(hipMemcpy(got.data(),result.p,got.size()*sizeof(float),hipMemcpyDeviceToHost));
      if (std::memcmp(got.data()+kGuard,ref.data(),ref.size()*sizeof(float)))
        throw std::runtime_error("packed Flash projection differs from GEMV");
      for (int i=0;i<kGuard;i++) if (got[i]!=-99.f || got[got.size()-i-1]!=-99.f)
        throw std::runtime_error("packed Flash projection crossed a row boundary");
    }
  }
}

void ProposeTop2Exact() {
  std::mt19937 rng(911);
  for (int vocab : {1037, 65536}) {
    constexpr int rows = 5;
    std::vector<float> scores(size_t(rows) * vocab);
    for (float& v : scores) v = std::uniform_real_distribution<float>(-5.f, 5.f)(rng);
    // Row 0: distinct random logits; Row 1: exact equal top-2 tie (lowest index wins, lead == 0);
    // Row 2: cross-wave tie (lane 17 vs lane 300); Row 3: all-negative logits; Row 4: boundary tie (0 vs vocab-1).
    scores[size_t(1) * vocab + 42] = 9.5f;
    scores[size_t(1) * vocab + 700] = 9.5f;
    scores[size_t(2) * vocab + 17] = 12.25f;
    scores[size_t(2) * vocab + 300] = 12.25f;
    for (int i = 0; i < vocab; ++i) scores[size_t(3) * vocab + i] = -10.f - float(i % 97) * 0.1f;
    scores[size_t(3) * vocab + 511] = -2.25f;
    scores[size_t(3) * vocab + 123] = -3.75f;
    scores[size_t(4) * vocab + 0] = 8.0f;
    scores[size_t(4) * vocab + vocab - 1] = 8.0f;
    Device<float> ds(scores);
    Device<flash::propose_head::Top2Result> dout{std::vector<flash::propose_head::Top2Result>(rows)};
    flash::propose_head::ExactTop2Kernel<<<rows, 256>>>(ds.p, vocab, dout.p);
    Check(hipGetLastError());
    std::vector<flash::propose_head::Top2Result> got(rows);
    Check(hipMemcpy(got.data(), dout.p, rows * sizeof(flash::propose_head::Top2Result), hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      float v1 = -INFINITY, v2 = -INFINITY;
      int i1 = 0;
      const float* row = scores.data() + size_t(r) * vocab;
      for (int i = 0; i < vocab; ++i) {
        if (row[i] > v1 || (row[i] == v1 && i < i1)) { v2 = v1; v1 = row[i]; i1 = i; }
        else if (row[i] > v2) { v2 = row[i]; }
      }
      if (got[r].top != i1 || got[r].lead != (v1 - v2))
        throw std::runtime_error("ExactTop2Kernel mismatch");
    }
  }
}

void GroupedFullPanel() {
  using crucible::nemochonk::kExperts;
  constexpr int rank = flash::kRank, width = flash::kExpert;
  std::mt19937 rng(423);
  const std::array widths{1664, 2304, 5248, 7168};
  const std::array codes{1, 15, 2, 25};
  std::vector<std::unique_ptr<DeviceMatrix>> weights;
  std::vector<flash::ExpertView> views(2 * kExperts);
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) {
    const int in = j ? widths[i] : rank, out = j ? rank : widths[i], bits = codes[(i + j) % 4];
    Matrix matrix(in, out, bits, rng);
    const auto& w = *weights.emplace_back(std::make_unique<DeviceMatrix>(matrix));
    views[i + j * kExperts] = {w.tiles.p, w.suh.p, w.svh.p, in, out, bits};
  }
  Device<flash::ExpertView> table(views);
  Device<flash::groups::Plan> plan(std::vector<flash::groups::Plan>(1));
  for (int n : {32, 72, 260}) {
    std::vector<int> ids(size_t(n) * 4);
    for (int row = 0; row < n; ++row) {
      std::iota(ids.begin() + 4 * row, ids.begin() + 4 * row + 4, 0);
      std::shuffle(ids.begin() + 4 * row, ids.begin() + 4 * row + 4, rng);
    }
    std::vector<float> x(size_t(n) * rank);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    Device<int> routes(ids);
    Device<float> input(x), mid(std::vector<float>(ids.size() * width, NAN));
    Device<uint16_t> xh(std::vector<uint16_t>(ids.size() * width));
    std::vector<float> got(ids.size() * rank + 2 * kGuard, -99.f);
    std::vector<float> ref_out(ids.size() * rank);
    Device<float> output(got), ref_dev(ref_out);
    flash::groups::Run(plan.p, table.p, routes.p, n, 4, input.p, mid.p, xh.p, ref_dev.p, false, false);
    flash::groups::Run(plan.p, table.p, routes.p, n, 4, input.p, mid.p, xh.p, output.p + kGuard, false, true);
    Check(hipMemcpy(got.data(), output.p, got.size() * sizeof(float), hipMemcpyDeviceToHost));
    Check(hipMemcpy(ref_out.data(), ref_dev.p, ref_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 0; i < kGuard; ++i)
      if (got[i] != -99.f || got[got.size() - i - 1] != -99.f)
        throw std::runtime_error("full_panel routed output guard");
    double err2 = 0, ref2 = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
      const double d = double(got[kGuard + i]) - double(ref_out[i]);
      err2 += d * d;
      ref2 += double(ref_out[i]) * double(ref_out[i]);
    }
    if (std::sqrt(err2 / (ref2 + 1e-12)) >= 2e-3)
      throw std::runtime_error("full_panel grouped MoE relative error too high");
  }
}

void TestContract() {
  using flash::GpuLinearScratchBytes;
  Rejects("rows", [] { GpuLinearScratchBytes(-1, 128, 128, 2); });
  Rejects("in", [] { GpuLinearScratchBytes(1, 64, 128, 2); });
  Rejects("out", [] { GpuLinearScratchBytes(1, 128, 0, 2); });
  Rejects("large in", [] { GpuLinearScratchBytes(1, flash::linear_gpu::kMaxInputs + 128, 128, 2); });
  for (const int k : {0, 9, 45}) Rejects("k", [k] { GpuLinearScratchBytes(1, 128, 128, k); });
  Rejects("null", [] { flash::GpuLinear(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 128, 128, 2, nullptr); });
  flash::GpuLinear(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 128, 128, 2, nullptr);
  for (const int k : flash::linear_gpu::kWidths)
    if (!exl3_host::IsSupportedHostExl3K(k)) throw std::runtime_error("The reference does not support a width");
}

}  // namespace

int main() try {
  TestContract();
  NormalizationMidpoint();
  RoutedPair();
  GroupedPair();
  GroupedFullPanel();
  ProposeTop2Exact();
  Combined();
  PanelPairs();
  PanelGuards();
  PackedProjection();
  // Every kernel: all widths with one to eight rows, and a full group with a tail.
  for (const int k : flash::linear_gpu::kWidths) {
    TestShape(128, 128, k, {1, 2, 3, 4, 5, 6, 7, 8, 9, 19, 65});
    TestShape(1664, 384, k, {2, 7, 11});
  }
  // Checkpoint shapes: experts, a compacted expert, the dense FFN and its LDS limit of one row.
  for (const int k : {1, 15, 2, 25}) {
    TestShape(1536, 7168, k, {4, 9});
    TestShape(7168, 1536, k, {4, 5});
    TestShape(5248, 1536, k, {3, 6});
  }
  for (const int k : {35, 5}) {
    TestShape(5632, 2560, k, {4, 7});
    TestShape(22528, 256, k, {1, 3});
  }
  // Three rows of 8192 inputs exceed the four-row LDS layout.
  TestShape(8192, 256, 35, {2, 3});
  TestShape(flash::linear_gpu::kMaxInputs, 128, 5, {1, 2});
  TestShape(5632, 15360, 6, {1});
  std::puts("Flash EXL3 projection: PASS");
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
