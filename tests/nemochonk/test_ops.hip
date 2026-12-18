#include "../../engine/model/nemochonk/gpu_forward.h"
#include "kernel_fixture.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;
namespace {
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Vectors {
  float streams[3*kWidth], x[kWidth], out[kWidth], delta[kWidth];
  float router[4*kExperts], bias[kExperts], weights[4*kTop], experts[4*kTop*kLatent];
  uint16_t read[3], write[3], keep[3], gain[kWidth];
  int selected[4*kTop];
};

template<class V> void run(Vectors* a) {
  V::Read(a->x,a->streams,a->read,1,kWidth);
  V::Norm(a->out,a->x,a->gain,nullptr,1,kWidth);
  V::Add(a->delta,a->delta,a->out,kWidth,false);
  V::Write(a->streams,a->delta,a->write,a->keep,1,kWidth);
  V::Activate(a->delta,kWidth,true);
  V::Route(a->selected,a->weights,a->router,a->bias,4);
  V::Mix(a->x,a->experts,a->weights,kLatent,4);
  V::Norm(a->x,a->x,a->gain,nullptr,1,kLatent,true);
}

template<size_t N> void compare(const float (&cpu)[N], const float (&gpu)[N], const char* label) {
  float worst = 0;
  for (size_t i=0; i<N; ++i) {
    float error = std::abs(cpu[i]-gpu[i]);
    if (!(error <= 1.e-5f)) {
      std::fprintf(stderr,"%s[%zu]: CPU=%a, GPU=%a\n",label,i,cpu[i],gpu[i]);
      throw std::runtime_error("NemoChonk vector mismatch");
    }
    worst = std::max(worst,error);
  }
  std::printf("%s max_abs=%.9g\n",label,worst);
}
void CheckFusedMixture() {
  // Exercise entire ties, including a smaller ID in a different wave, and
  // nonuniform route weights. Compare the FP32 bits before the up projection.
  constexpr int m=32;
  std::vector<float> scores(m*kExperts),bias(kExperts),input(m*kLatent),output(m*kTop*kLatent);
  for (int i=0;i<m*kExperts;++i) scores[i]=(i/kExperts%3 ? (i*37)%73-36 : 0)*0.03125f;
  for (int i=0;i<m*kLatent;++i) input[i]=(i%127-63)*0.055f;
  for (int i=0;i<m*kTop*kLatent;++i) output[i]=(i%131-65)*0.037f;
  fixture::Buffer<float> logits(scores),offset(bias),x(input),raw(output),prepared(input.size());
  fixture::Buffer<float> weights(m*kTop),w(m*kTop),reference(m*kLatent),actual(m*kLatent);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kLatent,0x3fc0));
  fixture::Buffer<int> ids(m*kTop),routes(m*kTop);
  GpuOps::Route(ids.ptr,weights.ptr,logits.ptr,offset.ptr,m);
  check(kernels::PrepareInput(x.ptr,prepared.ptr,input.size(),true,nullptr));
  GpuOps::Mix(reference.ptr,raw.ptr,weights.ptr,kLatent,m);
  GpuOps::Norm(reference.ptr,reference.ptr,gain.ptr,nullptr,m,kLatent,true);
  gpu::RouteAndPrepare(routes.ptr,w.ptr,logits.ptr,offset.ptr,x.ptr,m);
  gpu::MixAndNormalize(actual.ptr,raw.ptr,w.ptr,gain.ptr,m);
  check(hipGetLastError());
  if (ids.Get()!=routes.Get() || weights.Get()!=w.Get() || prepared.Get()!=x.Get() || reference.Get()!=actual.Get())
    throw std::runtime_error("fused expert preparation or reduction differs");
}

void CheckWinners() {
  fixture::Buffer<gpu::Scratch> scratch(1);
  std::vector<float> scores(kVocab,-10.f);
  for (int id : {kVocab-1, 131071, 65536, 4095, 255, 31, 0}) {
    scores[id] = -2;
    fixture::Buffer<float> logits(scores);
    if (gpu::Winner(scratch.ptr,logits.ptr)!=id) throw std::runtime_error("draft argmax tie order");
  }
  // An invalid uncommitted row must not affect an earlier valid winner.
  scores.resize(4*kVocab,-INFINITY);
  scores[kVocab+37]=1;
  scores[kVocab+91]=1;
  scores[2*kVocab+19]=NAN;
  scores[2*kVocab+20]=2;
  scores[3*kVocab]=INFINITY;
  fixture::Buffer<float> logits(scores);
  std::array<int,4> ids;
  gpu::SelectTarget(scratch.ptr,logits.ptr,4,ids.data());
  if (ids!=std::array<int,4>{0,37,-1,-1}) throw std::runtime_error("target argmax row or tie order");
  std::array<Packet,4> packets;
  gpu::SelectTarget(scratch.ptr,logits.ptr,4,ids.data(),packets.data(),{1,-8,1257});
  // Row zero includes all ties at the threshold. Overflow and invalid rows
  // must trigger a full draw instead of sampling a truncated packet.
  if (packets[0].count!=kVocab || packets[1].count!=2 || packets[2].count || packets[3].count)
    throw std::runtime_error("invalid min-p packet");
  for (int pos=1;pos<=64;++pos) {
    gpu::Select(scratch.ptr,logits.ptr+kVocab,scratch.ptr->tokens,{1,-8,1257},pos);
    int picked;
    Buffer::Fetch(&picked,scratch.ptr->tokens,sizeof(picked));
    auto noise = [&](int id) { return crucible::sampling::KeyedUniform(1257,pos,id); };
    if (picked!=(noise(37)>noise(91) ? 37 : 91)) throw std::runtime_error("wrong keyed draft");
  }
}

void CheckRaggedAttention() {
  // Two disjoint sequences cross the sparse cutoff in different passes.
  // With all index scores tied, the earliest 2048 values must win.
  constexpr int count=6, prefix=kernels::kDsaTopK;
  gpu::Cache slots[2];
  fixture::Buffer<gpu::AttentionScratch> scratch(1);
  fixture::Buffer<float> zero(std::vector<float>(prefix*256)), out(count*4096);
  std::vector<float> values(count*256);
  for (int i=0;i<count;++i) std::fill_n(values.data()+i*256,256,float(i+1));
  fixture::Buffer<float> input(values), past(std::vector<float>(prefix*256,16.f));
  for (bool sparse : {false,true}) {
    const int pos=sparse ? prefix : 1;
    const int split=4;
    if (!sparse) for (auto& slot:slots) slot.Allocate(prefix+count,true);
    slots[0].StoreDraft(zero.ptr,past.ptr,zero.ptr,0,pos);
    gpu::AttentionMap map{};
    for (int r=0;r<count;++r) map.Add(slots[r>=split],r<split ? pos+r : r-split);
    gpu::AttendBatch(map,scratch.ptr,zero.ptr,zero.ptr,input.ptr,zero.ptr,zero.ptr,zero.ptr,out.ptr,true);
    auto y=out.Get();
    for (int r=0;r<count;++r) {
      float mean = r>=split ? (r+6)*.5f : sparse ? 16.f : (16.f+(r+1)*(r+2)*.5f)/(r+2);
      for (int j=0;j<4096;++j)
        if (!(std::abs(y[r*4096+j]-mean)<1e-5f)) throw std::runtime_error("cross-slot attention");
    }
  }
}

void CheckDraftCache() {
  // Zero queries make the output the causal mean. Values below the E4M3
  // rounding interval distinguish draft BF16 from target storage.
  constexpr int rows = 4;
  fixture::Buffer<gpu::AttentionScratch> a(1);
  fixture::Buffer<float> zero(std::vector<float>(rows*4096,0.f)), out(rows*4096);
  std::vector<float> v(rows*256);
  for (int r=0;r<rows;++r) std::fill_n(v.data()+r*256,256,1.f+r/128.f);
  fixture::Buffer<float> value(v);
  gpu::Cache cache;
  cache.Allocate(rows+1,true);
  cache.StoreDraft(zero.ptr,value.ptr,zero.ptr,0,1);
  cache.Attend(a.ptr,zero.ptr,zero.ptr,value.ptr,zero.ptr,zero.ptr,zero.ptr,out.ptr,1,rows,true,false,false,nullptr);
  auto y = out.Get();
  for (int r=0;r<rows;++r) {
    const float expected = 1.f + r*(r+1)/(256.f*(r+2));
    for (int j=0;j<4096;++j)
      if (std::abs(y[r*4096+j]-expected)>1e-6f) throw std::runtime_error("draft KV causal mean");
  }
}
}  // namespace

int main() {
  CheckFusedMixture();
  CheckWinners();
  CheckDraftCache();
  CheckRaggedAttention();
  Vectors expected{}, result{}, *gpu = nullptr;
  for (int i=0;i<kWidth;++i) {
    expected.streams[i] = i%2 ? 107.f/512 : 2.f;
    expected.gain[i] = 0x3f80;
    expected.delta[i] = i%3 ? 1.1484375f : -.25f;
  }
  for (int i=0;i<kExperts;++i) {
    for (int r=0; r<4; ++r) expected.router[r*kExperts+i] = ((i+r*9)%43-20)*.125f;
    expected.bias[i] = (i%7-3)*.0625f;
  }
  for (int i=0;i<4*kTop*kLatent;++i) expected.experts[i] = (i%127-64)*.015625f;
  check(hipMalloc(&gpu,sizeof(Vectors)));
  check(hipMemcpy(gpu,&expected,sizeof(Vectors),hipMemcpyHostToDevice));
  run<CpuOps>(&expected);
  run<GpuOps>(gpu);
  check(hipGetLastError());
  check(hipMemcpy(&result,gpu,sizeof(Vectors),hipMemcpyDeviceToHost));
  check(hipFree(gpu));
  if (!std::equal(expected.selected,expected.selected+4*kTop,result.selected)) return 1;
  compare(expected.out,result.out,"wide RMS");
  compare(expected.streams,result.streams,"retention");
  compare(expected.delta,result.delta,"activation");
  compare(expected.weights,result.weights,"routing");
  compare(expected.x,result.x,"latent RMS");
}
