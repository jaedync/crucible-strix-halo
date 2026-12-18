// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::gpu {
// A 32-lane slice of the wide reader is one MX group. Round to BF16
// before computing its peak, exactly as InputKernel does. Attention also
// needs the unprepared version for the indexer. The extra blocks prepare
// the routed W1 result while the reader prepares the shared W1 input.
template<bool Two,bool Extra>
__global__ void __launch_bounds__(256) WideMx(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,
                                              k::WideFactors factors,float* mx,float* mid,int rows) {
  if (blockIdx.x>=unsigned(rows)) {
    const int i=(blockIdx.x-rows)*256+threadIdx.x;
    mid[i]=k::format::Expand(k::linear::InputValue<false>(mid,i,true));
    return;
  }
  k::gdp_detail::WideBody<Two,Extra,false>(streams,a,b,w,factors,[=](int r,float* y,size_t i,float value) {
    if (r || mx!=y) y[i]=value;
    if (!r) mx[i]=k::format::Expand(k::linear::InputBits<false>(k::format::Bfloat(value),true));
  });
}

inline void WideDecode(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,k::WideFactors factors,
                       float* mx,float* mid,int rows) {
  static_assert(kInner%256==0);
  const int blocks=rows+(mid ? rows*kTop*kInner/256 : 0);
  auto launch=[&]<bool Two,bool Extra>() {
    WideMx<Two,Extra><<<blocks,256>>>(streams,a,b,w,factors,mx,mid,rows);
  };
  if (b.output) {
    if (w.extra) launch.template operator()<true,true>();
    else launch.template operator()<true,false>();
  } else if (w.extra) launch.template operator()<false,true>();
  else launch.template operator()<false,false>();
  HIP_OK(hipGetLastError());
}

// Independent projections occupy successive ranges of whole waves. Each
// wave calls the original dot, with the same row and the same FMA chains.
struct Projection {
  k::g64::Matrix w;
  float* y;
};
struct InputGrid {
  const float *x,*raw,*shortcut;
  Projection main,key,value,index,gate,down;
};

template<int Rows,int Bits,bool Round=true,bool Compact=false>
__device__ __forceinline__ bool LowRange(unsigned& wave,Projection p,const float* x) {
  constexpr int cols=k::g64::kLowCols<Bits,Rows>;
  const unsigned row=wave*cols;
  if (row<unsigned(p.w.n)) {
    k::g64::LowDot<Bits,Rows,false,Compact>(p.w,x,p.y,row,Rows,p.w.n,Round);
    return true;
  }
  wave-=p.w.n/cols;
  return false;
}

template<int Rows,bool Panel,bool Round>
__device__ __forceinline__ bool Q8Range(unsigned& wave,Projection p,const float* x) {
  constexpr int cols=Panel && Rows==4 ? 2 : 1;
  const unsigned row=wave*cols;
  if (row<unsigned(p.w.n)) {
    k::g64::Dot<Rows,false,Round,0,Panel,true>(p.w,x,p.y,row);
    return true;
  }
  wave-=p.w.n/cols;
  return false;
}

// GDP: Q4 QKV/gate + Q8 decay/beta. DSA: Q6 QKV + Q8 index key.
// Draft DSA uses Q4 for all four. In each case the shortcut is already
// available, so the same grid can produce both routing inputs early.
template<int Rows,int Bits,int Down>
__global__ void __launch_bounds__(k::linear::kNemoThreads) InputProjections(InputGrid p) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  if (LowRange<Rows,Bits>(wave,p.main,p.x)) return;
  if constexpr (Bits==4 && Down==5) {
    if (Q8Range<Rows,false,true>(wave,p.index,p.raw)) return;
  } else {
    if (LowRange<Rows,Bits>(wave,p.key,p.x) || LowRange<Rows,Bits>(wave,p.value,p.x)) return;
    if constexpr (Bits==4) {
      if (LowRange<Rows,4>(wave,p.index,p.raw)) return;
    } else if (Q8Range<Rows,true,true>(wave,p.index,p.raw)) return;
  }
  if (Q8Range<Rows,true,false>(wave,p.gate,p.shortcut)) return;
  LowRange<Rows,Down,false,true>(wave,p.down,p.shortcut);
}

template<class Launch> inline void DecodeWidth(int rows,Launch launch) {
  switch (rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    default: throw std::runtime_error("invalid fused decode width");
  }
  HIP_OK(hipGetLastError());
}

template<int Bits,int Down>
inline void ProjectInput(InputGrid p,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr int cols=k::g64::kLowCols<Bits,R>, panel=R==4 ? 2 : 1;
    constexpr int index=Down==4 ? cols : Bits==4 ? 1 : panel;
    const int waves=(p.main.w.n+p.key.w.n+p.value.w.n)/cols+p.index.w.n/index+
                    p.gate.w.n/panel+p.down.w.n/k::g64::kLowCols<Down,R>;
    InputProjections<R,Bits,Down><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(p);
  });
}

// The recurrence and routing both use 512 threads per block. Only the
// first sequence owns the extra blocks, one per *row* in the whole pass.
struct Routing {
  vector_ops::Router router;
  float* down;
};
template<bool Save,bool Batch>
__global__ void __launch_bounds__(512) ScanRoute(int rows,k::GdpWeights w,k::GdpRows io,
                                                 k::GdpState state,k::GdpState saved,
                                                 const k::GdpWindow* windows,int layer,Routing route) {
  if (blockIdx.x<k::kGdpHeads)
    k::gdp_detail::scan_body<512,Save,Batch>(rows,w,io,state,Save ? saved : state,windows,layer);
  else if (!blockIdx.y) RouteRow(route.router,route.down,blockIdx.x-k::kGdpHeads);
}

// Reserve the leading Y rows for the expert kernel. Its physical X
// coordinate must not change: W2 uses it to rotate the input channels.
// W1 shares the grid with the preceding attention/GDP output projection;
// W2 with shared W1. Neither projection aliases the expert buffers.
struct ExpertGrid {
  k::ExpertTable table;
  const int* ids;
  const float* x;
  float* y;
};
template<int Rows,int Bits,bool Down>
__global__ void __launch_bounds__(k::linear::kNemoThreads) ExpertProjection(ExpertGrid e,Projection p,const float* x) {
  constexpr int slots=Rows*kTop;
  if (blockIdx.y<slots) {
    using namespace k::linear;
    if constexpr (Down) ExpertBody<kCold,4096,768,true,(Rows>1),true,2,true>(e.table,e.ids,e.x,e.y,false,slots);
    else ExpertBody<kCold,768,4096,false,(Rows>1),false,2,true>(e.table,e.ids,e.x,e.y,true,slots);
    return;
  }
  unsigned wave=((blockIdx.y-slots)*gridDim.x+blockIdx.x)*k::linear::kWaves+threadIdx.x/32;
  LowRange<Rows,Bits,true,true>(wave,p,x);
}

template<int Bits,bool Down>
inline void ProjectExperts(ExpertGrid e,Projection p,const float* x,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr int waves=k::linear::kWaves, blocks=(Down ? kLatent : kInner)/(waves*2);
    const int extra=p.w.n/(waves*k::g64::kLowCols<Bits,R>);
    const dim3 grid(blocks,R*kTop+(extra+blocks-1)/blocks);
    ExpertProjection<R,Bits,Down><<<grid,k::linear::kNemoThreads>>>(e,p,x);
  });
}

template<int Rows,int Bits>
__global__ void __launch_bounds__(k::linear::kNemoThreads) OutputPair(
    const float* x,Projection shared,const float* mixture,Projection up) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  if (!LowRange<Rows,Bits>(wave,shared,x)) Q8Range<Rows,false,true>(wave,up,mixture);
}

template<int Bits>
inline void ProjectPair(const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    const int waves=shared.w.n/k::g64::kLowCols<Bits,R>+up.w.n;
    OutputPair<R,Bits><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up);
  });
}
}  // namespace crucible::nemochonk::gpu
