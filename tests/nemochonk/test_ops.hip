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
void CheckRouteWidths() {
  constexpr int rows=4;
  std::vector<float> scores(rows*kExperts),bias(kExperts);
  for (int i=kExperts;i<rows*kExperts;++i) scores[i]=(i*37%73-36)*.03125f;
  bias[511]=1;
  fixture::Buffer<float> logits(scores),offset(bias);
  for (int k : {1,8,10,12,14,16,31,32}) for (bool alpha : {false,true}) {
    const int slots=rows*k;
    std::vector<int> ref(slots);
    std::vector<float> factors(slots);
    CpuOps::Route(ref.data(),factors.data(),scores.data(),bias.data(),rows,{k,alpha});
    fixture::Buffer<int> ids(slots);
    fixture::Buffer<float> weights(slots);
    GpuOps::Route(ids.ptr,weights.ptr,logits.ptr,offset.ptr,rows,{k,alpha});
    check(hipGetLastError());
    if (ids.Get()!=ref) throw std::runtime_error("routed rank or stride mismatch");
    const auto actual=weights.Get();
    for (int i=0;i<slots;++i)
      if (!(std::abs(actual[i]-factors[i])<1e-6f)) throw std::runtime_error("routed weight mismatch");
  }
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
  fixture::Buffer<float> shared(output), activated(m*kInner);
  kernels::linear::InputKernel<true><<<m*kInner/256,256>>>(shared.ptr,activated.ptr,m*kInner,true);
  gpu::MixAndNormalize(actual.ptr,raw.ptr,w.ptr,gain.ptr,m,shared.ptr);
  check(hipGetLastError());
  auto ref=activated.Get(), result=shared.Get();
  if (!std::equal(ref.begin(),ref.end(),result.begin())) throw std::runtime_error("shared W2 input differs");
  if (ids.Get()!=routes.Get() || weights.Get()!=w.Get() || prepared.Get()!=x.Get() || reference.Get()!=actual.Get())
    throw std::runtime_error("fused expert preparation or reduction differs");
}

void CheckWideDecode() {
  // Use different streams, nontrivial retention and uneven MX groups. Both
  // the unquantized indexer input and the MX projection input must survive.
  constexpr int m=4, n=m*kWidth;
  std::vector<float> values(n*3), mid(m*kTop*kInner);
  for (int i=0;i<n*3;++i) values[i]=(i%103-51)*0.0137f;
  for (size_t i=0;i<mid.size();++i) mid[i]=(int(i%137)-68)*0.0271f;
  fixture::Buffer<float> ref(values),streams(values),update(values),extra(values),input(mid),expected(mid.size());
  fixture::Buffer<float> x(n),shortcut(n),prepared(n),y(n),second(n),packed(n);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kWidth,0x3fc0));
  kernels::WideFactors factors{{{.25f,.5f,.75f},{.125f,.25f,.5f},{1.f,.75f,.25f},{.95f,.99f,.91f}}};
  kernels::WideWrite w{update.ptr,extra.ptr,nullptr,nullptr};
  check(kernels::ApplyWide(nullptr,m,ref.ptr,{nullptr,gain.ptr,x.ptr},{nullptr,gain.ptr,shortcut.ptr},w,factors));
  check(kernels::PrepareInput(x.ptr,prepared.ptr,n,true,nullptr));
  check(kernels::PrepareInput(input.ptr,expected.ptr,mid.size(),true,nullptr));
  gpu::WideDecode(streams.ptr,{nullptr,gain.ptr,y.ptr},{nullptr,gain.ptr,second.ptr},w,factors,packed.ptr,input.ptr,m);
  if (streams.Get()!=ref.Get() || x.Get()!=y.Get() || shortcut.Get()!=second.Get() ||
      packed.Get()!=prepared.Get() || input.Get()!=expected.Get())
    throw std::runtime_error("decode wide, shortcut or MX rounding differs");
}

// Exercise boundaries between projection grids. Include a 768-wide Q8
// input with a partial wave and both the panel and plain Q8 layouts.
struct DecodeProbe {
  fixture::Buffer<uint8_t> codes;
  fixture::Buffer<uint16_t> scales;
  fixture::Buffer<float> expected,actual;
  kernels::g64::Matrix w;
  DecodeProbe(int n,int k,int bits,bool panel=false) :
      codes(Codes(n*k*bits/8)), scales(std::vector<uint16_t>(n*k/(bits==8 ? 64 : 32),0x3a80)),
      expected(n*16),actual(n*16),w{codes.ptr,scales.ptr,n,k,panel,bits} {}
  static std::vector<uint8_t> Codes(int size) {
    std::vector<uint8_t> data(size);
    for (int i=0;i<size;++i) data[i]=uint8_t((i%1237)*47+(i/173)%229);
    return data;
  }
  gpu::Projection Target() { return {w,actual.ptr}; }
  void Clear() { check(hipMemsetAsync(actual.ptr,0,actual.n*sizeof(float),0)); }
  template<bool Round> void Compare(const float* x,int rows) {
    check(kernels::g64::Project<Round>(w,x,expected.ptr,rows,false,true));
    auto ref=expected.Get(), result=actual.Get();
    if (std::memcmp(ref.data(),result.data(),rows*w.n*sizeof(float)))
      throw std::runtime_error("decode projection grid differs");
  }
};

const float* PackWideInput(fixture::Buffer<float>& work,const float* x,int count,int m) {
  if (m<=6) return x;
  kernels::g64::PackDecode<<<(count+2047)/2048,256>>>(x,reinterpret_cast<uint32_t*>(work.ptr),count);
  check(hipGetLastError());
  return work.ptr;
}

__global__ void RunGdpExtras(gpu::GdpExtras extras) {
  extras(blockIdx.x * kernels::linear::kWaves + threadIdx.x / 32);
}

void CheckDecodeGrids() {
  std::vector<float> input(16*4096);
  for (size_t i=0;i<input.size();++i) input[i]=RoundBf((int(i%1031)-515)*0.0017f);
  fixture::Buffer<float> src(input),work(input.size());
  DecodeProbe q(384,kWidth,4), logits(96,kWidth,8), gate(kExperts,kWidth,8,true), down(kLatent,kWidth,8,true);
  DecodeProbe dsa_q(384,kWidth,6), dsa_k(256,kWidth,6), dsa_v(256,kWidth,6), dsa_ik(128,kWidth,8,true);
  DecodeProbe mtp_k(256,kWidth,4), mtp_v(256,kWidth,4), mtp_ik(128,kWidth,4), mtp_down(kLatent,kWidth,4);
  DecodeProbe shared(384,kInner,5), up(384,kLatent,8);
  for (int m=1;m<=16;++m) {
    const float *x=src.ptr, *shortcut=src.ptr+128;
    auto* packed=PackWideInput(work,x,m*4096,m);
    gpu::InputGrid gdp_grid{packed,x,shortcut,q.Target(),{},{},logits.Target(),gate.Target(),down.Target()};
    q.Clear(); logits.Clear(); gate.Clear(); down.Clear();
    gpu::ProjectInput<4,8>(gdp_grid,m);
    q.Compare<true>(x,m);
    logits.Compare<true>(x,m);
    gate.Compare<false>(shortcut,m);
    down.Compare<false>(shortcut,m);
    if (m==1) {
      logits.Clear(); gate.Clear(); down.Clear();
      gpu::GdpExtras extras{gdp_grid};
      RunGdpExtras<<<extras.Waves()/kernels::linear::kWaves,kernels::linear::kNemoThreads>>>(extras);
      check(hipGetLastError());
      logits.Compare<true>(x,1);
      gate.Compare<false>(shortcut,1);
      down.Compare<false>(shortcut,1);
    }
    dsa_q.Clear(); dsa_k.Clear(); dsa_v.Clear(); dsa_ik.Clear(); gate.Clear(); down.Clear();
    gpu::ProjectInput<6,8>({x,x,shortcut,dsa_q.Target(),dsa_k.Target(),dsa_v.Target(),
                            dsa_ik.Target(),gate.Target(),down.Target()},m);
    dsa_q.Compare<true>(x,m);
    dsa_k.Compare<true>(x,m);
    dsa_v.Compare<true>(x,m);
    dsa_ik.Compare<true>(x,m);
    gate.Compare<false>(shortcut,m);
    down.Compare<false>(shortcut,m);
    q.Clear(); mtp_k.Clear(); mtp_v.Clear(); mtp_ik.Clear(); gate.Clear(); mtp_down.Clear();
    gpu::ProjectInput<4,4>({x,x,shortcut,q.Target(),mtp_k.Target(),mtp_v.Target(),
                            mtp_ik.Target(),gate.Target(),mtp_down.Target()},m);
    q.Compare<true>(x,m);
    mtp_k.Compare<true>(x,m);
    mtp_v.Compare<true>(x,m);
    mtp_ik.Compare<true>(x,m);
    gate.Compare<false>(shortcut,m);
    mtp_down.Compare<false>(shortcut,m);
    gpu::ProjectPair<5>(packed,shared.Target(),shortcut,up.Target(),m);
    shared.Compare<true>(x,m);
    up.Compare<true>(shortcut,m);
  }
}

void CheckOutputWide() {
  std::vector<float> input(16*kWidth*3);
  for (size_t i=0;i<input.size();++i) input[i]=RoundBf((int(i%229)-114)*0.0071f);
  fixture::Buffer<float> work(input.size());
  fixture::Buffer<float> ref(input),streams(input),src(input),first(input),second(input),a(input),b(input);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kWidth,0x3fc0));
  fixture::Buffer<unsigned> done(std::vector<unsigned>{0});
  DecodeProbe shared(kWidth,kInner,5), up(kWidth,kLatent,8);
  kernels::WideFactors factors{{{.25f,.5f,.75f},{.125f,.25f,.5f},{1.f,.75f,.25f},{.95f,.99f,.91f}}};
  kernels::WideWrite w{shared.actual.ptr,up.actual.ptr,nullptr,nullptr};
  for (int i=0;i<16;++i) {
    const int m=i+1;
    auto* x=src.ptr+i*32;
    auto* packed=PackWideInput(work,x,m*kInner,m);
    gpu::ProjectPair<5>(packed,shared.Target(),x+128,up.Target(),m);
    check(kernels::ApplyWide(nullptr,m,ref.ptr,{nullptr,gain.ptr,first.ptr},{nullptr,gain.ptr,second.ptr},w,factors));
    check(hipMemsetAsync(shared.actual.ptr,0,shared.actual.n*sizeof(float),0));
    check(hipMemsetAsync(up.actual.ptr,0,up.actual.n*sizeof(float),0));
    gpu::ProjectWide(packed,shared.Target(),x+128,up.Target(),m,
        {streams.ptr,{nullptr,gain.ptr,a.ptr},{nullptr,gain.ptr,b.ptr},factors,done.ptr});
    if (streams.Get()!=ref.Get() || a.Get()!=first.Get() || b.Get()!=second.Get() || done.Get()[0])
      throw std::runtime_error("last-block wide residual differs");
  }
}

void CheckDenseFinish() {
  std::vector<float> input(16*kDenseWidth);
  for (size_t i=0;i<input.size();++i) input[i]=RoundBf((int(i%137)-68)*0.0071f);
  fixture::Buffer<float> work(input.size());
  fixture::Buffer<float> ref(input),streams(input),src(input),first(input),second(input),a(input),b(input);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kWidth,0x3fc0));
  fixture::Buffer<unsigned> done(std::vector<unsigned>{0});
  DecodeProbe dense(kWidth,kDenseWidth,5);
  kernels::WideFactors factors{{{.25f,.5f,.75f},{.125f,.25f,.5f},{1.f,.75f,.25f},{.95f,.99f,.91f}}};
  for (int m:{1,4,2,3,5,8,16,9,1}) {
    check(kernels::g64::Project<true>(dense.w,src.ptr,dense.expected.ptr,m,false,true));
    const kernels::WideWrite w{dense.expected.ptr,nullptr,nullptr,nullptr};
    check(kernels::ApplyWide(nullptr,m,ref.ptr,{nullptr,gain.ptr,first.ptr},{nullptr,gain.ptr,second.ptr},w,factors));
    gpu::ProjectWide<false>(PackWideInput(work,src.ptr,m*kDenseWidth,m),dense.Target(),nullptr,{},m,
        {streams.ptr,{nullptr,gain.ptr,a.ptr},{nullptr,gain.ptr,b.ptr},factors,done.ptr});
    if (streams.Get()!=ref.Get() || a.Get()!=first.Get() || b.Get()!=second.Get() || done.Get()[0])
      throw std::runtime_error("last-block dense residual differs");
  }
}

void CheckDenseAndEmbed() {
  constexpr int rows=16, n=rows*kWidth;
  std::vector<float> input(n);
  std::vector<uint16_t> embed(n);
  for (int i=0;i<n;++i) embed[i]=kernels::format::Bfloat(input[i]=(i%103-51)*0.015f);
  fixture::Buffer<float> ref(3*n),streams(3*n),x(input),first(n),actual(n),weights(std::vector<float>{1.f,-.25f,.75f});
  fixture::Buffer<uint16_t> e(embed),gain(std::vector<uint16_t>(kWidth,0x3fc0));
  fixture::Buffer<int> ids(std::vector<int>{2,1,3,0,4,5,4,2,8,9,3,15,14,11,10,7});
  gpu::EmbedRows<<<dim3(kWidth/256,rows),256>>>(ref.ptr,e.ptr,ids.ptr,3);
  check(kernels::LaunchWideResidual(nullptr,rows,ref.ptr,{weights.ptr,gain.ptr,first.ptr},{},{},true));
  gpu::EmbedWide<<<rows,256>>>(streams.ptr,e.ptr,ids.ptr,{weights.ptr,gain.ptr,actual.ptr});
  if (streams.Get()!=ref.Get() || actual.Get()!=first.Get()) throw std::runtime_error("embedding RMS differs");
  DecodeProbe dense(kDenseWidth,kWidth,5);
  fixture::Buffer<float> work(rows*kDenseWidth);
  for (int m=1;m<=rows;++m) {
    check(kernels::g64::Project<true>(dense.w,x.ptr,dense.expected.ptr,m,false,true));
    kernels::linear::InputKernel<true><<<m*kDenseWidth/256,256>>>(dense.expected.ptr,dense.expected.ptr,m*kDenseWidth,true);
    gpu::DenseInput(dense.w,x.ptr,dense.actual.ptr,m);
    PackWideInput(work,dense.expected.ptr,m*kDenseWidth,m);
    auto a=dense.actual.Get(),b=m>6 ? work.Get() : dense.expected.Get();
    if (std::memcmp(a.data(),b.data(),m*kDenseWidth*(m>6 ? sizeof(uint16_t) : sizeof(float))))
      throw std::runtime_error("dense W1 pack differs");
  }
}

void CheckDraftNorm() {
  constexpr int m=4, n=m*kWidth;
  std::vector<float> x(n);
  std::vector<uint16_t> bits(n);
  for (int i=0;i<n;++i) bits[i]=kernels::format::Bfloat(x[i]=(i%251-125)*0.029f);
  fixture::Buffer<float> row(x),update(x),routed(x),mix(n),ref(n),expected(n),dst(n),hidden(n),embed(n);
  fixture::Buffer<uint16_t> e(bits),gain(std::vector<uint16_t>(kWidth,0x3fb0));
  fixture::Buffer<float> packed(2*n),pair(2*n);
  fixture::Buffer<int> ids(std::vector<int>{2,1,3,0});
  gpu::DraftInput<<<dim3(m,2),256>>>({e.ptr,ids.ptr,nullptr,row.ptr,nullptr},gain.ptr,gain.ptr,packed.ptr);
  gpu::EmbedRows<<<dim3(kWidth/256,m),256>>>(embed.ptr,e.ptr,ids.ptr,1);
  GpuOps::Norm(hidden.ptr,row.ptr,gain.ptr,nullptr,m,kWidth,true);
  GpuOps::Norm(embed.ptr,embed.ptr,gain.ptr,nullptr,m,kWidth,true);
  gpu::Concat<<<dim3(kWidth/256,m),256>>>(pair.ptr,embed.ptr,hidden.ptr);
  check(kernels::PrepareInput(pair.ptr,pair.ptr,2*n,true,nullptr));
  if (pair.Get()!=packed.Get()) throw std::runtime_error("draft input norm or concatenation differs");
  for (bool final:{false,true}) {
    if (final) GpuOps::Add(mix.ptr,update.ptr,routed.ptr,n,true);
    GpuOps::Add(ref.ptr,row.ptr,final ? mix.ptr : update.ptr,n,false);
    GpuOps::Norm(expected.ptr,ref.ptr,gain.ptr,nullptr,m,kWidth,true);
    if (!final) {
      GpuOps::Round(ref.ptr,n);
      check(kernels::PrepareInput(expected.ptr,expected.ptr,n,true,nullptr));
    }
    gpu::DraftResidual(row.ptr,update.ptr,final ? routed.ptr : nullptr,gain.ptr,dst.ptr,nullptr,m);
    if (expected.Get()!=dst.Get() || (!final && ref.Get()!=row.Get()))
      throw std::runtime_error("draft residual or RMS order differs");
  }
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

struct OwnedCache : gpu::Cache {
  void Allocate(int rows, bool draft) {
    const int pages = (rows + 2 + 63) / 64;
    const size_t row_bytes = draft ? sizeof(kernels::DsaDraftRow) : sizeof(kernels::DsaKvRow);
    rows_buf_ = std::make_unique<fixture::Buffer<uint8_t>>(size_t(pages) * 64 * row_bytes);
    pages_buf_ = std::make_unique<fixture::Buffer<kernels::DsaIndexPage>>(size_t(pages));
    host_ids_.resize(size_t(pages));
    for (int i = 0; i < pages; ++i) host_ids_[size_t(i)] = i;
    dev_ids_ = std::make_unique<fixture::Buffer<int32_t>>(host_ids_);
    Bind(rows_buf_->ptr, pages_buf_->ptr, dev_ids_->ptr, &host_ids_);
  }
  std::unique_ptr<fixture::Buffer<uint8_t>> rows_buf_;
  std::unique_ptr<fixture::Buffer<kernels::DsaIndexPage>> pages_buf_;
  std::vector<int32_t> host_ids_;
  std::unique_ptr<fixture::Buffer<int32_t>> dev_ids_;
};

void CheckRaggedAttention() {
  // Two disjoint sequences cross the sparse cutoff in different passes.
  // With all index scores tied, the earliest 2048 values must win.
  constexpr int count=6, prefix=kernels::kDsaTopK;
  OwnedCache slots[2];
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

void CheckShortAttention() {
  constexpr int m=4, n=m*4096;
  std::vector<float> x(n);
  for (int i=0;i<n;++i) x[i]=(i%131-65)*0.01371f;
  fixture::Buffer<float> in(x),ik(m*128),ref(n),out(n);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(128,0x3f90)),bias(std::vector<uint16_t>(128,0x3d80));
  fixture::Buffer<gpu::AttentionScratch> scratch(1);
  GpuOps::Norm(ik.ptr,in.ptr,gain.ptr,bias.ptr,m,128,false);
  for (bool draft:{false,true}) {
    OwnedCache a,b;
    a.Allocate(m,draft);
    b.Allocate(m,draft);
    a.Attend(scratch.ptr,in.ptr,in.ptr,in.ptr,nullptr,ik.ptr,nullptr,ref.ptr,0,m,draft,false,false,nullptr);
    check(kernels::PrepareInput(ref.ptr,ref.ptr,n,true,nullptr));
    auto launch=[&]<bool Draft>() {
      gpu::DecodeAttention<Draft>(scratch.ptr,{b.Row(0),nullptr},in.ptr,in.ptr,in.ptr,
          {nullptr,in.ptr,gain.ptr,bias.ptr,128,false},out.ptr,m,m,{});
    };
    if (draft) launch.template operator()<true>();
    else launch.template operator()<false>();
    auto cache=[&](gpu::Cache& slot) {
      std::vector<uint8_t> bytes;
      slot.Transfer(m,draft,[&](void* data,size_t size) {
        const size_t offset=bytes.size();
        bytes.resize(offset+size);
        Buffer::Fetch(bytes.data()+offset,data,size);
      });
      return bytes;
    };
    if (cache(a)!=cache(b) || ref.Get()!=out.Get()) throw std::runtime_error("decode attention or index differs");
    if (draft) continue;
    for (auto fork:{TreeFork::Legacy(0,3),TreeFork::Legacy(1,3),TreeFork::Siblings()}) {
      a.Attend(scratch.ptr,in.ptr,in.ptr,in.ptr,nullptr,ik.ptr,nullptr,ref.ptr,0,m,false,false,false,nullptr,fork);
      check(kernels::PrepareInput(ref.ptr,ref.ptr,n,true,nullptr));
      // Poison the earlier ID list. The fused pack must supply the branch mask itself.
      check(hipMemset(scratch.ptr->ids,0xff,m*m*sizeof(int)));
      gpu::DecodeAttention<false>(scratch.ptr,{b.Row(0),nullptr},in.ptr,in.ptr,in.ptr,
          {nullptr,in.ptr,gain.ptr,bias.ptr,128,false},out.ptr,m,m,{},fork);
      if (ref.Get()!=out.Get()) throw std::runtime_error("fused attention included a sibling");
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
  OwnedCache cache;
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
  CheckRouteWidths();
  CheckFusedMixture();
  CheckWideDecode();
  CheckDecodeGrids();
  CheckOutputWide();
  CheckDenseFinish();
  CheckDenseAndEmbed();
  CheckDraftNorm();
  CheckWinners();
  CheckDraftCache();
  CheckRaggedAttention();
  CheckShortAttention();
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
