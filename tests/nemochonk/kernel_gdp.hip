// hipcc -std=c++20 -O3 --offload-arch=gfx1151 -I. tests/nemochonk/kernel_gdp.hip -o kernel_gdp
// ./kernel_gdp [--bench]
#include "kernel_gdp_ref.h"
#include "../../engine/model/nemochonk/ablation.h"
#include "../../engine/model/nemochonk/kernels/gdp.h"
#include "../../bench/nemochonk_kernels/gdp.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace k = crucible::nemochonk::kernels;
namespace r = gdp_reference;
using gdp_bench::check;

namespace {

template <class T>
struct Device {
  T* p;
  size_t count;
  explicit Device(size_t n) : count(n) { check(hipMalloc(&p, sizeof(T) * n)); }
  explicit Device(const std::vector<T>& values) : Device(values.size()) { upload(values); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p); }
  void upload(const std::vector<T>& values) const {
    if (values.size() != count) throw std::runtime_error("upload size");
    check(hipMemcpy(p, values.data(), count * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> get(size_t n = 0) const {
    if (!n) n = count;
    if (n > count) throw std::runtime_error("download size");
    std::vector<T> host(n);
    check(hipMemcpy(host.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return host;
  }
};

struct GpuState {
  Device<float> matrix, history;
  explicit GpuState(int slots = 1) : matrix(slots * r::Matrix), history((slots + 2) * r::Channels) {}
  k::GdpState view() const { return {matrix.p, history.p}; }
  void upload(const r::State& state) const {
    matrix.upload(state.matrix);
    history.upload(state.history);
  }
};

struct Fixture {
  Device<uint16_t> filter, norm;
  Device<float> a_log, bias, qkv_gate, decay_beta, out;
  const r::Inputs& in;
  GpuState live;
  Fixture(const r::Weights& w, const r::Inputs& x, const r::State& s, int rows)
      : filter(w.filter), norm(w.norm), a_log(w.a_log), bias(w.bias), qkv_gate(x.qkv_gate),
        decay_beta(x.decay_beta), out(rows * x.output_stride), in(x) {
    live.upload(s);
    check(hipMemset(out.p, 0, sizeof(float) * out.count));
  }
  k::GdpWeights weights() const { return {filter.p, norm.p, a_log.p, bias.p}; }
  k::GdpRows rows(int start = 0) const {
    return {qkv_gate.p + start * in.qkv_stride, decay_beta.p + start * in.logit_stride,
            out.p + start * in.output_stride, in.qkv_stride, in.logit_stride, in.output_stride};
  }
};

float maximum = 0;
size_t exact_values = 0;

void compare(const char* what, const r::Floats& got, const r::Floats& want, bool exact = false) {
  if (got.size() != want.size()) throw std::runtime_error("comparison size");
  for (size_t i = 0; i < got.size(); ++i) {
    float diff = std::abs(got[i] - want[i]);
    if (!std::isfinite(diff) || (exact ? std::memcmp(&got[i], &want[i], sizeof(float)) != 0 : diff > 1e-5f)) {
      std::fprintf(stderr, "%s[%zu]: %.9g != %.9g, abs=%.9g, exact=%d\n", what, i, got[i], want[i], diff, exact);
      throw std::runtime_error("GDP comparison");
    }
    maximum = std::max(diff, maximum);
  }
  if (exact) exact_values += got.size();
}

void invalid(hipError_t status) {
  if (status != hipErrorInvalidValue) throw std::runtime_error("invalid arguments accepted");
}

// Native rounding can turn a small difference in a dot product into a
// different token. Check both sides of a tile and the live continuation.
void parallel_prefill(hipStream_t stream) {
  r::Random rand;
  r::Weights w;
  r::State initial;
  constexpr int count = 2049;
  r::Inputs in(count, 7);
  rand.init(w, in, initial);
  Fixture f(w, in, initial, count);
  invalid(k::LaunchGdpParallel(stream,count,f.weights(),f.rows(),f.live.view()));
  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 127, 128, 129, 256, 1025, 2048, count}) {
    auto io = f.rows();
    io.native = true;
    f.live.upload(initial);
    check(k::LaunchGdpPrefill(stream, rows, f.weights(), io, f.live.view()));
    check(hipStreamSynchronize(stream));
    auto y = f.out.get(rows * in.output_stride);
    auto matrix = f.live.matrix.get(), history = f.live.history.get();
    f.live.upload(initial);
    check(hipMemset(f.out.p, 0, f.out.count * sizeof(float)));
    check(k::LaunchGdpParallel(stream, rows, f.weights(), io, f.live.view()));
    check(hipStreamSynchronize(stream));
    compare("parallel output", f.out.get(y.size()), y, true);
    compare("parallel state", f.live.matrix.get(), matrix, true);
    compare("parallel history", f.live.history.get(), history, true);
  }
  // The compact path transports only values already rounded by the projection.
  std::vector<uint16_t> half;
  for (auto& value:in.qkv_gate) {
    half.push_back(k::format::Bfloat(value));
    value=k::format::Expand(half.back());
  }
  f.qkv_gate.upload(in.qkv_gate);
  Device<uint16_t> compact(half);
  for (int rows:{8,512,2048}) {
    auto io=f.rows();
    io.native=true;
    f.live.upload(initial);
    check(k::LaunchGdpPrefill(stream,rows,f.weights(),io,f.live.view()));
    check(hipStreamSynchronize(stream));
    auto y=f.out.get(rows*in.output_stride),matrix=f.live.matrix.get(),history=f.live.history.get();
    f.live.upload(initial);
    check(hipMemset(f.out.p,0,f.out.count*sizeof(float)));
    io.qkv_gate=reinterpret_cast<const float*>(compact.p);
    invalid(k::LaunchGdpParallel<true>(stream,rows-1,f.weights(),io,f.live.view()));
    check(k::LaunchGdpParallel<true>(stream,rows,f.weights(),io,f.live.view()));
    check(hipStreamSynchronize(stream));
    compare("compact output",f.out.get(y.size()),y,true);
    compare("compact state",f.live.matrix.get(),matrix,true);
    compare("compact history",f.live.history.get(),history,true);
  }
}

void prefill(hipStream_t stream) {
  constexpr int count = 137;
  r::Random rand;
  r::Inputs in(count, 7);
  r::Weights w;
  r::State initial;
  rand.init(w, in, initial);
  // Include zero-length Q/K vectors, extreme logit signs and a zero gate.
  std::fill_n(w.filter.begin(), 128 * 4, 0.f);
  std::fill_n(w.filter.begin() + 3072 * 4, 3 * 128 * 4, 0.f);
  for (int t = 0; t < count; ++t) {
    float* logits = in.decay_beta.data() + t * in.logit_stride;
    logits[1] = 110;
    logits[2] = -110;
    logits[24 + 3 * 2] = -110;
    logits[24 + 3 * 2 + 2] = 110;
    std::fill_n(in.qkv_gate.begin() + t * in.qkv_stride + 16896 + 3 * 64, 64, 0.f);
  }
  Fixture f(w, in, initial, count);
  auto weights = f.weights();
  auto live = f.live.view();
  auto bad = f.rows();
  bad.qkv_stride = 18431;
  invalid(k::LaunchGdpPrefill(stream, count, weights, bad, live));
  invalid(k::LaunchGdpPrefill(stream, count, weights, f.rows(), {live.matrix, live.matrix + 64}));
  invalid(k::LaunchGdpPrefill(stream, -1, weights, f.rows(), live));
  invalid(k::LaunchGdpDecode(stream, 0, weights, f.rows(), live));
  invalid(k::LaunchGdpDecode(stream, 5, weights, f.rows(), live));
  invalid(k::LaunchGdpDecode(stream, 4, weights, f.rows(), live));
  invalid(k::LaunchGdpDecode(stream, 4, weights, f.rows(), live, live));
  invalid(k::AcceptGdpPrefix(stream, 3, 4, live, live));
  check(k::LaunchGdpPrefill(stream, count, weights, f.rows(), live));
  r::State expected = initial;
  r::Floats y(f.out.count);
  for (int t = 0; t < count; ++t) r::step(w, in, t, expected, y.data() + t * in.output_stride);
  check(hipStreamSynchronize(stream));
  auto full_y = f.out.get(), matrix = f.live.matrix.get(), history = f.live.history.get();
  compare("prefill output", full_y, y);
  compare("prefill state", matrix, expected.matrix);
  compare("prefill history", history, expected.history, true);
  for (int t = 0; t < count; ++t)
    for (int i = r::Output; i < in.output_stride; ++i)
      if (full_y[t * in.output_stride + i] != 0) throw std::runtime_error("output padding");

  f.live.upload(initial);
  check(hipMemset(f.out.p, 0, f.out.count * sizeof(float)));
  int pos = 0;
  for (int chunk : {1, 2, 4, 57, 64, 9}) {
    check(k::LaunchGdpPrefill(stream, chunk, weights, f.rows(pos), live));
    pos += chunk;
  }
  check(hipStreamSynchronize(stream));
  compare("split output", f.out.get(), full_y, true);
  compare("split state", f.live.matrix.get(), matrix, true);
  compare("split history", f.live.history.get(), history, true);
}

// Nonzero, exactly representable recurrence. SiLU(32) rounds to 32, the
// normalized key is one-hot, alpha is 1 and beta is 1/2. The first token's
// corrections yield 16, then 40, then 68 in the active column.
void exact_update(hipStream_t stream) {
  r::Weights w;
  r::Inputs x(4);
  r::State state;
  std::fill(w.norm.begin(), w.norm.end(), r::bf16(1));
  for (int i = 0; i < r::Channels; ++i) w.filter[4 * i + 3] = r::bf16(1);
  for (int t = 0; t < 4; ++t) {
    float* row = x.qkv_gate.data() + t * x.qkv_stride;
    for (int h = 0; h < 24; ++h) {
      int axis = h * 7 % 128;
      x.decay_beta[t * 96 + h] = -110;
      row[h * 128 + axis] = 32;
      for (int j = 0; j < 3; ++j) {
        int update = h * 3 + j;
        row[3072 + update * 128 + axis] = 32;
        std::fill_n(row + 12288 + update * 64, 64, float(32 * (j + 1)));
      }
      std::fill_n(row + 16896 + h * 64, 32, 64.f);
    }
  }
  Fixture f(w, x, state, 4);
  GpuState trial(4);
  check(k::LaunchGdpDecode(stream, 4, f.weights(), f.rows(), f.live.view(), trial.view()));
  r::Floats expected(4 * r::Matrix), out(4 * r::Output);
  for (int t = 0; t < 4; ++t) {
    r::step(w, x, t, state, out.data() + t * r::Output);
    std::copy(state.matrix.begin(), state.matrix.end(), expected.begin() + t * r::Matrix);
  }
  if (expected.front() != 68.f) throw std::runtime_error("invalid analytic fixture");
  check(hipStreamSynchronize(stream));
  compare("one-hot state", trial.matrix.get(), expected, true);
  compare("one-hot gate", f.out.get(), out);
}

void rollback(hipStream_t stream) {
  constexpr int windows = 32;
  r::Random rand;
  r::Weights w;
  r::Inputs in(windows * 4);
  r::State state;
  rand.init(w, in, state);
  Fixture f(w, in, state, windows * 4);
  GpuState trial(4), serial;
  Device<float> serial_output(4 * r::Output);
  auto weights = f.weights();
  auto live = f.live.view();
  invalid(k::AcceptGdpPrefix(stream, 2, -1, live, trial.view()));
  invalid(k::AcceptGdpPrefix(stream, 2, 3, live, trial.view()));
  invalid(k::LaunchGdpDecode(stream, 2, weights, f.rows(), live, {live.matrix + 128, trial.history.p}));
  r::Floats y(f.out.count);
  for (int i = 0; i < windows; ++i) {
    int rows = 1 + i % 4, start = 4 * i;
    int accepted = i < 20 ? (i / 4) % (rows + 1) : int(rand.gen() % (rows + 1));
    auto old_matrix = f.live.matrix.get();
    auto old_history = f.live.history.get();
    check(k::LaunchGdpDecode(stream, rows, weights, f.rows(start), live, trial.view()));
    r::State temp = state;
    r::Floats snapshots(rows * r::Matrix), history((rows + 2) * r::Channels);
    for (int t = 0; t < rows; ++t) {
      r::step(w, in, start + t, temp, y.data() + (start + t) * in.output_stride);
      std::copy(temp.matrix.begin(), temp.matrix.end(), snapshots.begin() + t * r::Matrix);
      std::copy(temp.history.begin(), temp.history.end(), history.begin() + t * r::Channels);
      if (t + 1 == accepted) state = temp;
    }
    check(hipStreamSynchronize(stream));
    compare("verify did not commit state", f.live.matrix.get(), old_matrix, true);
    compare("verify did not commit history", f.live.history.get(), old_history, true);
    auto trial_m = trial.matrix.get(snapshots.size()), trial_h = trial.history.get(history.size());
    compare("verify snapshots", trial_m, snapshots);
    compare("verify history", trial_h, history, true);
    // Check every speculative prefix against ordinary single-token launches.
    serial.matrix.upload(old_matrix);
    serial.history.upload(old_history);
    for (int t = 0; t < rows; ++t) {
      auto io = f.rows(start + t);
      io.output = serial_output.p + t * r::Output;
      check(k::LaunchGdpDecode(stream, 1, weights, io, serial.view()));
      check(hipStreamSynchronize(stream));
      auto m = trial_m.begin() + t * r::Matrix, h = trial_h.begin() + t * r::Channels;
      compare("serial state", serial.matrix.get(), r::Floats(m, m + r::Matrix), true);
      compare("serial history", serial.history.get(), r::Floats(h, h + 3 * r::Channels), true);
    }
    auto output = f.out.get();
    auto window = output.begin() + start * r::Output;
    compare("serial output", serial_output.get(rows * r::Output), r::Floats(window, window + rows * r::Output), true);
    check(k::AcceptGdpPrefix(stream, rows, accepted, live, trial.view()));
    check(hipStreamSynchronize(stream));
    if (accepted) {
      std::copy_n(trial_m.begin() + (accepted - 1) * r::Matrix, r::Matrix, old_matrix.begin());
      std::copy_n(trial_h.begin() + (accepted - 1) * r::Channels, old_history.size(), old_history.begin());
    }
    compare("accepted state", f.live.matrix.get(), old_matrix, true);
    compare("accepted history", f.live.history.get(), old_history, true);
    // An ordinary AR step follows every short window, even a full rollback.
    if (rows < 4) {
      check(k::LaunchGdpDecode(stream, 1, weights, f.rows(start + 3), live));
      r::step(w, in, start + 3, state, y.data() + (start + 3) * in.output_stride);
      check(hipStreamSynchronize(stream));
      compare("AR state", f.live.matrix.get(), state.matrix);
      compare("AR history", f.live.history.get(), state.history, true);
    }
  }
  compare("decode output", f.out.get(), y);
}

struct WideGpu {
  Device<float> streams, update, extra, read, read2, write, retention, first, second;
  Device<uint16_t> norm, norm2;
  explicit WideGpu(const r::WideFixture& x)
      : streams(x.streams), update(x.update), extra(x.extra), read(x.read), read2(x.read2),
        write(x.write), retention(x.retention), first(x.first), second(x.second), norm(x.norm), norm2(x.norm2) {}
  k::WideRead a() const { return {read.p, norm.p, first.p}; }
  k::WideRead b() const { return {read2.p, norm2.p, second.p}; }
  k::WideWrite writer(bool add) const { return {update.p, add ? extra.p : nullptr, write.p, retention.p}; }
};

void packed_wide(hipStream_t stream) {
  r::Random rand;
  // Check the FP32 decode path, including mixed verification windows, against
  // the native 256-thread tree and the BF16 prompt path.
  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 17, 32}) for (int mode=0;mode<6;++mode) {
    r::WideFixture x(rows);
    rand.init(x);
    std::vector<uint16_t> bits(x.streams.size());
    std::transform(x.streams.begin(),x.streams.end(),bits.begin(),r::bf16);
    std::transform(bits.begin(),bits.end(),x.streams.begin(),r::unpack);
    WideGpu f(x), g(x);
    Device<uint16_t> packed(bits);
    auto write=mode>=2 ? f.writer(mode>=4) : k::WideWrite{};
    check(k::LaunchWideResidual(stream,rows,f.streams.p,f.a(),mode%2 ? f.b() : k::WideRead{},write,true));
    invalid(k::LaunchWideResidual(stream,rows,packed.p,g.a()));
    invalid(k::LaunchWideResidual(stream,rows,packed.p,{},g.b(),write,true));
    auto second=mode%2 ? g.b() : k::WideRead{};
    if (!write.update) {
      check(k::LaunchWideResidual(stream,rows,packed.p,g.a(),second,write,true));
    } else {
      WideGpu h(x);
      Device<k::WideFactors> factors(1);
      k::PrepareWide<<<1,32,0,stream>>>(g.a().logits,second.logits,write.logits,write.retention,factors.p);
      check(hipGetLastError());
      check(hipStreamSynchronize(stream));
      const auto values=factors.get()[0];
      check(k::ApplyWide(stream,rows,packed.p,g.a(),second,write,values));
      check(k::ApplyWide(stream,rows,h.streams.p,h.a(),mode%2 ? h.b() : k::WideRead{},write,values));
      check(hipStreamSynchronize(stream));
      compare("prepared streams",h.streams.get(),f.streams.get(),true);
      compare("prepared first",h.first.get(),f.first.get(),true);
      if (mode%2) compare("prepared second",h.second.get(),f.second.get(),true);
    }
    check(hipStreamSynchronize(stream));
    auto s=packed.get();
    std::transform(s.begin(),s.end(),x.streams.begin(),r::unpack);
    compare("packed streams",x.streams,f.streams.get(),true);
    compare("packed first",g.first.get(),f.first.get(),true);
    if (mode%2) compare("packed second",g.second.get(),f.second.get(),true);
  }
}

void wide_panels(hipStream_t stream) {
  constexpr int rows=512, width=k::kWideWidth;
  r::Random random;
  r::WideFixture x(rows);
  random.init(x);
  std::vector<uint16_t> bits(x.streams.size());
  std::transform(x.streams.begin(),x.streams.end(),bits.begin(),r::bf16);
  WideGpu ref(x), actual(x);
  Device<k::WideFactors> factors(1);
  for (bool two : {false,true}) for (bool extra : {false,true}) {
    Device<uint16_t> a(bits), b(bits);
    const auto w=ref.writer(extra);
    auto second=two ? ref.b() : k::WideRead{};
    k::PrepareWide<<<1,32,0,stream>>>(ref.a().logits,second.logits,w.logits,w.retention,factors.p);
    check(hipGetLastError());
    check(hipStreamSynchronize(stream));
    const auto f=factors.get()[0];
    check(k::ApplyWide(stream,rows,a.p,ref.a(),second,w,f));
    second=two ? actual.b() : k::WideRead{};
    invalid(k::ApplyWide<true>(stream,rows-1,b.p,actual.a(),second,w,f));
    check(k::ApplyWide<true>(stream,rows,b.p,actual.a(),second,w,f));
    check(hipStreamSynchronize(stream));
    if (a.get()!=b.get()) throw std::runtime_error("packed residual stream changed");
    auto verify=[](const auto& plain,const auto& panel) {
      const auto values=plain.get();
      std::vector<uint16_t> packed(rows*width);
      check(hipMemcpy(packed.data(),panel.p,packed.size()*2,hipMemcpyDeviceToHost));
      for (int i=0;i<rows;++i) for (int j=0;j<width;++j) {
        const int at=i/128*128*width+(j/8*128+i%128)*8+j%8;
        if (packed[at]!=r::bf16(values[i*width+j])) throw std::runtime_error("wide panel mismatch");
      }
    };
    verify(ref.first,actual.first);
    if (two) verify(ref.second,actual.second);
  }
}

void native_wide(hipStream_t stream) {
  // A single changed channel distinguishes all three stream rounding rules.
  r::WideFixture x(1);
  std::fill(x.streams.begin(),x.streams.end(),1.f);
  std::fill(x.norm.begin(),x.norm.end(),r::bf16(1.f));
  x.update[0]=1.f;
  WideGpu f(x);
  check(k::LaunchWideResidual(stream,1,f.streams.p,f.a(),{},f.writer(false),true));
  check(hipStreamSynchronize(stream));
  const auto y=f.first.get(), streams=f.streams.get();
  if (y[0]!=2.0625f || streams[0]!=r::unpack(r::bf16(1.95f)))
    throw std::runtime_error("BF16 stream or normalization rounding");
  for (float v:y) if (v!=r::unpack(r::bf16(v))) throw std::runtime_error("BF16 output precision");
}

void wide(hipStream_t stream) {
  r::Random rand;
  constexpr int rows = 5;
  for (int mode = 0; mode < 6; ++mode) {
    bool write = mode >= 2, extra = mode >= 4, two = mode % 2;
    r::WideFixture x(rows);
    rand.init(x);
    WideGpu f(x);
    invalid(k::LaunchWideResidual(stream, rows, f.streams.p, {}, f.b()));
    invalid(k::LaunchWideResidual(stream, rows, f.streams.p, f.a(), {}, {f.update.p, nullptr, nullptr, nullptr}));
    check(k::LaunchWideResidual(stream, rows, f.streams.p, f.a(), two ? f.b() : k::WideRead{},
                                write ? f.writer(extra) : k::WideWrite{}));
    r::wide(x, write, extra, two);
    check(hipStreamSynchronize(stream));
    compare("wide streams", f.streams.get(), x.streams, !write);
    compare("wide first", f.first.get(), x.first);
    compare("wide second", f.second.get(), x.second, !two);
  }
}

// Compare the original prepared kernel with the load-first schedule.
// Repeat short launches to keep the event interval above the noise floor.
template<bool Two>
void prepared_benchmark(measure::Timer& timer, int rows) {
  auto stream=timer.stream;
  r::Random rand;
  r::WideFixture x(rows);
  rand.init(x);
  WideGpu f(x);
  Device<float> saved(x.streams);
  Device<k::WideFactors> factors(1);
  auto second=Two ? f.b() : k::WideRead{};
  auto write=f.writer(Two);
  k::PrepareWide<<<1,32,0,stream>>>(f.a().logits,second.logits,write.logits,write.retention,factors.p);
  check(hipGetLastError());
  check(hipStreamSynchronize(stream));
  const auto values=factors.get()[0];
  auto reset=[&] {
    check(hipMemcpyAsync(f.streams.p,saved.p,saved.count*sizeof(float),hipMemcpyDeviceToDevice,stream));
  };
  auto label=std::string("wide-prepared-32x-")+(Two ? "two-" : "one-")+std::to_string(rows);
  timer.Compare(label,0,0,reset,[&](int b) {
    for (int i=0;i<32;++i) {
      if (b) check(k::ApplyWide(stream,rows,f.streams.p,f.a(),second,write,values));
      else {
        k::gdp_detail::residual<256,true,true,Two,Two><<<rows,256,0,stream>>>(f.streams.p,f.a(),second,write,values);
        check(hipGetLastError());
      }
    }
    return hipSuccess;
  });
}

// A and B do the same work. A has eight waves per head or row. B uses
// sixteen. The two warmup launches also check the alternative mapping.
void benchmark(hipStream_t stream) {
  gdp_bench::Abba timer(stream);
  r::Random rand;
  for (int rows : {1, 2, 3, 4, 128, 4096}) {
    bool verify = rows > 1 && rows <= 4;
    r::Weights w;
    r::Inputs in(rows);
    r::State initial;
    rand.init(w, in, initial);
    Fixture f(w, in, initial, rows);
    GpuState result(verify ? rows : 1);
    auto reset = [&] {
      if (verify) return;
      check(hipMemcpyAsync(result.matrix.p, f.live.matrix.p, result.matrix.count * sizeof(float),
                           hipMemcpyDeviceToDevice, stream));
      check(hipMemcpyAsync(result.history.p, f.live.history.p, result.history.count * sizeof(float),
                           hipMemcpyDeviceToDevice, stream));
    };
    auto launch = [&](bool use_b) {
      auto io = f.rows();
      auto weights = f.weights();
      auto dst = result.view();
      if (use_b) {
        if (verify) check(k::LaunchGdpDecode(stream, rows, weights, io, f.live.view(), dst));
        else if (rows == 1) check(k::LaunchGdpDecode(stream, rows, weights, io, dst));
        else check(k::LaunchGdpPrefill(stream, rows, weights, io, dst));
      } else {
        if (verify) {
          k::gdp_detail::scan<256, true><<<24, 256, 0, stream>>>(rows, weights, io, f.live.view(), dst);
        } else {
          k::gdp_detail::scan<256, false><<<24, 256, 0, stream>>>(rows, weights, io, dst, dst);
        }
        check(hipGetLastError());
      }
    };
    reset();
    launch(false);
    check(hipStreamSynchronize(stream));
    auto y = f.out.get(), matrix = result.matrix.get(), history = result.history.get();
    reset();
    launch(true);
    check(hipStreamSynchronize(stream));
    compare("bench output", f.out.get(), y, true);
    compare("bench state", result.matrix.get(), matrix, true);
    compare("bench history", result.history.get(), history, true);
    timer.run(verify ? "GDP-verify" : rows == 1 ? "GDP-AR" : "GDP-prefill", rows, reset, launch);
  }
  for (int rows : {1, 4, 8}) {
    prepared_benchmark<false>(timer.timer,rows);
    prepared_benchmark<true>(timer.timer,rows);
  }
  for (int rows : {1, 4, 128}) {
    r::WideFixture x(rows);
    rand.init(x);
    WideGpu f(x);
    Device<float> saved(x.streams);
    auto reset = [&] {
      check(hipMemcpyAsync(f.streams.p, saved.p, saved.count * sizeof(float), hipMemcpyDeviceToDevice, stream));
    };
    auto launch = [&](bool use_b) {
      if (use_b) {
        check(k::LaunchWideResidual(stream, rows, f.streams.p, f.a(), f.b(), f.writer(true)));
      } else {
        k::gdp_detail::residual<256><<<rows, 256, 0, stream>>>(f.streams.p, f.a(), f.b(), f.writer(true));
        check(hipGetLastError());
      }
    };
    reset();
    launch(false);
    check(hipStreamSynchronize(stream));
    auto a = f.first.get(), b = f.second.get(), streams = f.streams.get();
    reset();
    launch(true);
    check(hipStreamSynchronize(stream));
    compare("bench wide first", f.first.get(), a);
    compare("bench wide second", f.second.get(), b);
    compare("bench wide streams", f.streams.get(), streams, true);
    timer.run("wide-write-two-reads", rows, reset, launch);
  }
}

}  // namespace

void wide_ablate(hipStream_t stream) {
  r::Random rand;
  constexpr int rows = 4;
  constexpr int rank = 3;
  // Build deterministic orthonormal [3, 3072] basis.
  std::vector<double> basis_d(size_t(rank) * crucible::nemochonk::kWidth);
  std::mt19937 rng(2026);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int k_idx = 0; k_idx < rank; ++k_idx) {
    for (int d = 0; d < crucible::nemochonk::kWidth; ++d) basis_d[size_t(k_idx) * crucible::nemochonk::kWidth + d] = nd(rng);
    for (int p = 0; p < k_idx; ++p) {
      double dot = 0.0;
      for (int d = 0; d < crucible::nemochonk::kWidth; ++d)
        dot += basis_d[size_t(k_idx) * crucible::nemochonk::kWidth + d] * basis_d[size_t(p) * crucible::nemochonk::kWidth + d];
      for (int d = 0; d < crucible::nemochonk::kWidth; ++d)
        basis_d[size_t(k_idx) * crucible::nemochonk::kWidth + d] -= dot * basis_d[size_t(p) * crucible::nemochonk::kWidth + d];
    }
    double norm = 0.0;
    for (int d = 0; d < crucible::nemochonk::kWidth; ++d) {
      const double v = basis_d[size_t(k_idx) * crucible::nemochonk::kWidth + d];
      norm += v * v;
    }
    norm = std::sqrt(norm);
    for (int d = 0; d < crucible::nemochonk::kWidth; ++d)
      basis_d[size_t(k_idx) * crucible::nemochonk::kWidth + d] /= norm;
  }
  std::vector<float> basis(basis_d.size());
  for (size_t i = 0; i < basis.size(); ++i) basis[i] = static_cast<float>(basis_d[i]);
  Device<float> d_basis(basis);

  // 1. Standalone LaunchNemoAblateInplace vs AblateNemoBatchCpu: 0-ULP bit-exact (mixed stock_mask + extra).
  for (bool extra : {false, true}) {
    r::WideFixture x(rows);
    rand.init(x);
    std::vector<float> cpu_u = x.update;
    if (extra) {
      for (size_t i = 0; i < cpu_u.size(); ++i) cpu_u[i] += x.extra[i];
    }
    const float s_vals[4] = {1.15f, 0.90f, 1.25f, 0.f};
    const uint64_t stock_mask = 0b0101ull;  // rows 0, 2 stock; rows 1, 3 ablated
    crucible::nemochonk::AblateNemoBatchCpu(cpu_u.data(), rows, basis.data(), s_vals, rank, stock_mask);

    Device<float> d_u(x.update), d_e(x.extra);
    k::WideAblate abl{d_basis.p, {1.15f, 0.90f, 1.25f, 0.f}, rank, stock_mask};
    check(k::LaunchNemoAblateInplace(stream, rows, d_u.p, extra ? d_e.p : nullptr, abl));
    check(hipStreamSynchronize(stream));
    compare("nemo_ablate_inplace", d_u.get(), cpu_u, true);
  }

  // 2. ApplyWide with Ablate=true vs ApplyWide with pre-ablated update: 0-ULP bit-exact (also tests s=0 identity!).
  for (bool zero_strength : {false, true}) {
    for (bool extra : {false, true}) {
      r::WideFixture x_ref(rows);
      rand.init(x_ref);
      r::WideFixture x_gpu = x_ref;
      const float s_vals[4] = {zero_strength ? 0.f : 1.15f, zero_strength ? 0.f : 1.15f,
                               zero_strength ? 0.f : 1.15f, 0.f};
      const uint64_t stock_mask = 0b1010ull;  // rows 1, 3 stock; rows 0, 2 ablated
      // Pre-compute CPU ablated update in x_ref.update (with extra folded in).
      if (extra) {
        for (size_t i = 0; i < x_ref.update.size(); ++i) x_ref.update[i] += x_ref.extra[i];
      }
      if (!zero_strength) {
        crucible::nemochonk::AblateNemoBatchCpu(x_ref.update.data(), rows, basis.data(), s_vals, rank, stock_mask);
      }

      WideGpu f_ref(x_ref), f_gpu(x_gpu);
      Device<k::WideFactors> factors(1);
      k::PrepareWide<<<1, 32, 0, stream>>>(f_ref.a().logits, f_ref.b().logits, f_ref.writer(false).logits,
                                           f_ref.writer(false).retention, factors.p);
      check(hipGetLastError());
      check(hipStreamSynchronize(stream));
      const auto vals = factors.get()[0];

      // Reference: stock ApplyWide (Ablate=false) on pre-ablated update.
      check(k::ApplyWide(stream, rows, f_ref.streams.p, f_ref.a(), f_ref.b(), f_ref.writer(false), vals));
      // Candidate: fused ApplyWide (Ablate=true) on raw update (+ extra).
      auto w_abl = f_gpu.writer(extra);
      w_abl.ablate = {d_basis.p, {s_vals[0], s_vals[1], s_vals[2], 0.f}, rank, stock_mask};
      check(k::ApplyWide(stream, rows, f_gpu.streams.p, f_gpu.a(), f_gpu.b(), w_abl, vals));
      check(hipStreamSynchronize(stream));

      compare("wide_ablate streams", f_gpu.streams.get(), f_ref.streams.get(), true);
      compare("wide_ablate first", f_gpu.first.get(), f_ref.first.get(), true);
      compare("wide_ablate second", f_gpu.second.get(), f_ref.second.get(), true);
    }
  }
}

int main(int argc, char** argv) {
  bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
  if (argc > 1 && !bench) return 2;
  try {
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    prefill(stream);
    parallel_prefill(stream);
    exact_update(stream);
    rollback(stream);
    wide(stream);
    native_wide(stream);
    packed_wide(stream);
    wide_panels(stream);
    wide_ablate(stream);
    std::printf("PASS GDP R=1..4, 32 windows, T=137 splits, wide reads: max_abs=%.9g bitwise_checks=%zu\n",
                maximum, exact_values);
    if (bench) benchmark(stream);
    check(hipStreamDestroy(stream));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
