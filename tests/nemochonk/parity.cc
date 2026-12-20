// The PyTorch fixture uses the same values and order for CPU and HIP runs.
#include "../../engine/model/nemochonk/forward.h"
#include <cstdio>
#include <vector>

namespace {
using namespace crucible::nemochonk;
#ifdef __HIPCC__
// The small PyTorch fixtures use the general shapes of the HIP controls.
constexpr auto Linear = gpu_linear;
constexpr auto Experts = gpu_experts;
constexpr auto Gdp = gpu_gdp;
constexpr auto Dsa = gpu_dsa;
#else
// A function pointer drops the default arguments for the optional page tables.
constexpr auto Dsa = [](auto... args) { cpu_dsa(args...); };
#endif

template<class T> struct Input {
  Buffer buffer;
  T* p;
  explicit Input(size_t count) : buffer(count*sizeof(T)), p(reinterpret_cast<T*>(buffer.Data())) {
    std::vector<T> values(count);
    Require(std::fread(values.data(),sizeof(T),count,stdin) == count, "short parity input");
    Buffer::Upload(p,values.data(),count*sizeof(T));
  }
};
void Compare(const char* name, const float* output, size_t count) {
  std::vector<float> expected(count), actual(count);
  Require(std::fread(expected.data(),sizeof(float),count,stdin) == count, "short reference");
  Buffer::Fetch(actual.data(),output,count*sizeof(float));
  float worst = 0;
  for (size_t i = 0; i < count; ++i) {
    const float error = std::abs(expected[i]-actual[i]);
    if (!(error <= 1e-5f)) {
      std::fprintf(stderr,"%s[%zu]: reference=%g result=%g\n",name,i,expected[i],actual[i]);
      throw std::runtime_error("PyTorch parity failure");
    }
    worst = std::max(worst,error);
  }
  std::printf("%s: %zu values, max_abs=%g\n",name,count,worst);
}
void Projections() {
  Input<float> x(3*768);
  Input<uint16_t> w(32*768);
  Input<float> scale(32*24);
  Input<uint8_t> packed(32*384), mx(32*24);
  Buffer out(96*sizeof(float));
  auto* y = reinterpret_cast<float*>(out.Data());
  Linear(y,x.p,w.p,nullptr,3,32,768);
  Compare("BF16",y,96);
  Linear(y,x.p,w.p,scale.p,3,32,768);
  Compare("MXFP8",y,96);
  Buffer pointers(2*sizeof(void*)), ids(3*sizeof(int));
  const uint8_t* host[] = {packed.p,mx.p};
  Buffer::Upload(pointers.Data(),host,sizeof(host));
  ids.Zero(3*sizeof(int));
  auto table = reinterpret_cast<const uint8_t* const*>(pointers.Data());
  Experts(y,x.p,table,table+1,reinterpret_cast<int*>(ids.Data()),3,32,768,false);
  Compare("MXFP4",y,96);
}
void Recurrent(int steps) {
  Input<float> raw(steps*16896);
  Input<uint16_t> taps(4*16896);
  Input<float> gate(steps*1536), decay(steps*24), beta(steps*72);
  Input<uint16_t> log(24), bias(24), gain(1536);
  Buffer out(steps*1536*sizeof(float)), state(gdp_state_bytes());
  state.Zero(gdp_state_bytes());
  auto* y = reinterpret_cast<float*>(out.Data());
  for (int i = 0; i < steps; ++i) {
    const auto* x = raw.p+i*16896;
    Gdp(y+i*1536,x,x+3072,x+12288,gate.p+i*1536,decay.p+i*24,beta.p+i*72,
        taps.p,taps.p+4*3072,taps.p+4*12288,log.p,bias.p,gain.p,state.Data(),nullptr);
  }
  Compare("GDP output",y,steps*1536);
  Compare("GDP state",reinterpret_cast<float*>(state.Data()),24*64*128);
}
void Attention() {
  Input<float> q(3*4096), k(3*256), v(3*256), iq(3*512), ik(3*128), iw(3*4);
  Buffer out(3*4096*sizeof(float)), scratch(dsa_scratch_bytes(3));
  auto* y = reinterpret_cast<float*>(out.Data());
  for (bool mtp : {false,true}) {
    Buffer cache(3*dsa_row_bytes(mtp));
    for (int i = 0; i < 3; ++i)
      Dsa(y+i*4096,q.p+i*4096,k.p+i*256,v.p+i*256,iq.p+i*512,ik.p+i*128,iw.p+i*4,
          cache.Data(),scratch.Data(),i,mtp);
    Compare(mtp ? "draft MQA" : "target MQA",y,3*4096);
  }
}
}  // namespace

int main() {
  try {
    Projections();
    Recurrent(2);
    Attention();
    for (int seed=0;seed<5;++seed) Recurrent(20);
    if (std::fgetc(stdin) != EOF || std::ferror(stdin)) throw std::runtime_error("bad fixture size");
  } catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
  }
}
