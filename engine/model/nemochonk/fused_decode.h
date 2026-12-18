// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::gpu {
constexpr int kFusedRows=16;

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

template<int Rows,int Bits,bool Round=true,bool Compact=false,bool Packed=false>
__device__ __forceinline__ bool LowRange(unsigned& wave,Projection p,const float* x,int rows=Rows) {
  constexpr int cols=k::g64::kLowCols<Bits,Rows,Packed>;
  const unsigned row=wave*cols;
  if (row<unsigned(p.w.n)) {
    k::g64::LowDot<Bits,Rows,Packed,Compact>(p.w,x,p.y,row,Rows<=4 ? Rows : rows,p.w.n,Round);
    return true;
  }
  wave-=p.w.n/cols;
  return false;
}

template<int Rows,bool Panel,bool Round>
__device__ __forceinline__ bool Q8Range(unsigned& wave,Projection p,const float* x,int rows=Rows) {
  constexpr int cols=Rows>4 || (Panel && Rows==4) ? 2 : 1;
  const unsigned row=wave*cols;
  if (row<unsigned(p.w.n)) {
    if constexpr (Rows>4) k::g64::BatchDot<8,Rows>(p.w,x,p.y,rows,p.w.n,Round,wave);
    else k::g64::Dot<Rows,false,Round,0,Panel,true>(p.w,x,p.y,row);
    return true;
  }
  wave-=p.w.n/cols;
  return false;
}

// GDP: Q4 QKV/gate + Q8 decay/beta. DSA: Q6 QKV + Q8 index key.
// Draft DSA uses Q4 for all four. In each case the shortcut is already
// available, so the same grid can produce both routing inputs early.
template<int Rows,int Bits,int Down>
__global__ void __launch_bounds__(k::linear::kNemoThreads) InputProjections(InputGrid p,int rows) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  constexpr bool packed=Rows>4 && Bits==4 && Down==5;
  if (LowRange<Rows,Bits,true,false,packed>(wave,p.main,p.x,rows)) return;
  if constexpr (Bits==4 && Down==5) {
    if (Q8Range<Rows,false,true>(wave,p.index,p.raw,rows)) return;
  } else {
    if (LowRange<Rows,Bits>(wave,p.key,p.x,rows) || LowRange<Rows,Bits>(wave,p.value,p.x,rows)) return;
    if constexpr (Bits==4) {
      if (LowRange<Rows,4>(wave,p.index,p.raw,rows)) return;
    } else if (Q8Range<Rows,true,true>(wave,p.index,p.raw,rows)) return;
  }
  if (Q8Range<Rows,true,false>(wave,p.gate,p.shortcut,rows)) return;
  LowRange<Rows,Down,false,true>(wave,p.down,p.shortcut,rows);
}

template<class Launch> inline void DecodeWidth(int rows,Launch launch) {
  switch (rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    default:
      // A buffer descriptor masks loads beyond the last complete row.
      if (rows>=5 && rows<=8) launch.template operator()<8>();
      else if (rows>=9 && rows<=kFusedRows) launch.template operator()<16>();
      else throw std::runtime_error("invalid fused decode width");
  }
  HIP_OK(hipGetLastError());
}

template<int Bits,int Down>
inline void ProjectInput(InputGrid p,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr bool packed=R>4 && Bits==4 && Down==5;
    constexpr int cols=k::g64::kLowCols<Bits,R,packed>, panel=R>=4 ? 2 : 1;
    constexpr int index=Down==4 ? cols : Bits==4 && R<=4 ? 1 : panel;
    const int waves=(p.main.w.n+p.key.w.n+p.value.w.n)/cols+p.index.w.n/index+
                    p.gate.w.n/panel+p.down.w.n/k::g64::kLowCols<Down,R>;
    InputProjections<R,Bits,Down><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(p,rows);
  });
}

// The recurrence and routing both use 512 threads per block. Only the
// first sequence owns the extra blocks, one per *row* in the whole pass.
struct Routing {
  vector_ops::Router router;
  float* down;
};
template<bool Save,bool Batch,bool Tree=false,bool Mapped=false>
__global__ void __launch_bounds__(512) ScanRoute(int rows,k::GdpWeights w,k::GdpRows io,
                                                 k::GdpState state,k::GdpState saved,
                                                 const k::GdpWindow* windows,int layer,Routing route,TreeFork fork,
                                                 k::GdpBankMap map={}) {
  if (blockIdx.x<k::kGdpHeads)
    k::gdp_detail::scan_body<512,Save,Batch,Tree,Mapped>(rows,w,io,state,(Mapped || Save) ? saved : state,windows,layer,fork,map);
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
  Scratch* scratch;
};

// Both projections reuse one route permutation. Keep the four-route
// register budget even for popular experts. Only the tail of the queue
// can contain groups that need a second set of weight loads.
template<bool Down>
__device__ __forceinline__ void ExpertGroups(ExpertGrid e,int slots,int groups) {
  constexpr int K=Down ? kInner : kLatent, N=Down ? kLatent : kInner;
  auto run=[&](k::Tile tile) {
    k::linear::DecodeGroup<K,N,Down,4,2,true>(e.table,tile,e.scratch->perm,e.x,e.y,!Down);
  };
  for (int i=blockIdx.y;i<slots;i+=groups) {
    const auto tile=e.scratch->tiles[i];
    if (!tile.span || tile.span>4) break;
    run(tile);
  }
  for (int i=slots-1-blockIdx.y;i>=0;i-=groups) {
    const auto tile=e.scratch->tiles[i];
    if (tile.span<=4) break;
    for (int j=0;j<tile.span;j+=4) {
      const int count=min(4,tile.span-j);
      run({tile.expert,tile.first+j,count,count});
    }
  }
}

template<int Rows,int Bits,bool Down>
__global__ void __launch_bounds__(k::linear::kNemoThreads) ExpertProjection(ExpertGrid e,Projection p,const float* x,
                                                                          int rows,int groups) {
  if (blockIdx.y<unsigned(groups)) {
    const int slots=(Rows>4 ? rows : Rows)*kTop;
    using namespace k::linear;
    if constexpr (Rows>4) ExpertGroups<Down>(e,slots,groups);
    else if constexpr (Down) ExpertBody<kCold,4096,768,true,(Rows>1),true,2,true>(e.table,e.ids,e.x,e.y,false,slots);
    else ExpertBody<kCold,768,4096,false,(Rows>1),false,2,true>(e.table,e.ids,e.x,e.y,true,slots);
    return;
  }
  unsigned wave=((blockIdx.y-groups)*gridDim.x+blockIdx.x)*k::linear::kWaves+threadIdx.x/32;
  LowRange<Rows,Bits,true,true>(wave,p,x,rows);
}

template<int Bits,bool Down>
inline void ProjectExperts(ExpertGrid e,Projection p,const float* x,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr int waves=k::linear::kWaves, blocks=(Down ? kLatent : kInner)/(waves*2);
    const int extra=p.w.n/(waves*k::g64::kLowCols<Bits,R>);
    if constexpr (R>4 && !Down)
      HIP_OK(k::GroupRoutes<true>(e.ids,rows*kTop,e.scratch->tiles,e.scratch->perm,e.scratch->ordinal,nullptr));
    const int groups=R<=4 ? R*kTop : (rows*kTop+3)/4;
    const dim3 grid(blocks,groups+(extra+blocks-1)/blocks);
    ExpertProjection<R,Bits,Down><<<grid,k::linear::kNemoThreads>>>(e,p,x,rows,groups);
  });
}

template<int Rows,int Bits>
__global__ void __launch_bounds__(k::linear::kNemoThreads) OutputPair(
    const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  if (!LowRange<Rows,Bits,true,false,(Rows>4 && Bits==5)>(wave,shared,x,rows))
    Q8Range<Rows,false,true>(wave,up,mixture,rows);
}

template<int Bits>
inline void ProjectPair(const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    const int waves=shared.w.n/k::g64::kLowCols<Bits,R,(R>4 && Bits==5)>+up.w.n/(R>4 ? 2 : 1);
    OutputPair<R,Bits><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up,rows);
  });
}

// One block owns every output of one MX group. W1 retains its per-wave
// reduction, then one wave per row applies the shared activation in LDS.
template<int Rows>
__global__ void __launch_bounds__((1024/k::g64::kLowCols<5,Rows>)) DenseActivated(
    k::g64::Matrix w,const float* x,float* out,int rows) {
  __shared__ float tile[Rows*32];
  const unsigned first=blockIdx.x*32;
  const unsigned col=first+(threadIdx.x/32)*k::g64::kLowCols<5,Rows>;
  k::g64::LowDot<5,Rows,false,true>(w,x,tile,col,Rows<=4 ? Rows : rows,32,true,first);
  __syncthreads();
  const int t=threadIdx.x;
  if (t<(Rows<=4 ? Rows : rows)*32) {
    const int col=(t/32)*kDenseWidth+first+t%32;
    const auto bits=k::linear::InputValue<true>(tile,t,true);
    if constexpr (Rows>4) k::g64::StoreDecodeBits(reinterpret_cast<uint16_t*>(out),col,bits);
    else out[col]=k::format::Expand(bits);
  }
}

inline void DenseInput(k::g64::Matrix w,const float* x,float* out,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr int threads=1024/k::g64::kLowCols<5,R>;
    DenseActivated<R><<<kDenseWidth/32,threads>>>(w,x,out,rows);
  });
}

// The first reader consumes three identical embedding streams. It has no
// previous update or shortcut. The three FMAs still round separately.
__global__ void EmbedWide(float* streams,const uint16_t* embedding,const int* ids,k::WideRead first,
                          uint16_t* packed=nullptr) {
  constexpr int threads=vector_ops::kNormThreads, cols=kWidth/threads;
  const int t=threadIdx.x, row=blockIdx.x;
  const auto* src=embedding+(ids ? ids[row]*kWidth : 0);
  __shared__ float factors[3];
  if (t<3) factors[t]=RoundBf(k::gdp_detail::sigmoid(first.logits[t]));
  __syncthreads();
  float x[cols],sum=0;
#pragma unroll
  for (int j=0;j<cols;++j) {
    const int col=t+j*threads;
    const float value=UnpackBf(src[col]);
    float mixed=0;
#pragma unroll
    for (int s=0;s<3;++s) {
      streams[(row*3+s)*kWidth+col]=value;
      mixed=fmaf(value,factors[s],mixed);
    }
    x[j]=RoundBf(mixed);
    sum=fmaf(x[j],x[j],sum);
  }
  const float inv=1.f/sqrtf(vector_ops::Sum(sum)/kWidth+k::gdp_detail::kEps);
#pragma unroll
  for (int j=0;j<cols;++j) {
    const int col=t+j*threads;
    const float v=RoundBf(x[j]*inv*UnpackBf(first.norm[col]));
    first.output[row*kWidth+col]=v;
    if (packed) k::g64::StoreDecodeBits(packed,row*kWidth+col,k::format::Bfloat(v));
  }
}

struct WideFinish {
  float* streams;
  k::WideRead first,second;
  k::WideFactors factors;
  unsigned* done;
  uint16_t* packed=nullptr;
};

// Wide GDP consumes a packed projection input and raw decay/beta input.
// Both come from the same BF16 boundary in the residual reader.
template<bool Routed,bool Two>
__global__ void __launch_bounds__(256) WideGdp(WideFinish finish,k::WideWrite w) {
  k::gdp_detail::WideBody<Two,Routed,false>(finish.streams,finish.first,finish.second,w,finish.factors,
    [=](int r,float* y,size_t i,float v) {
      y[i]=v;
      if (!r && finish.packed) k::g64::StoreDecodeBits(finish.packed,i,k::format::Bfloat(v));
    });
}

// All projection blocks publish their outputs before announcing arrival.
// The final block (not necessarily the highest ID) performs the next wide
// read. Nobody spins or waits for unscheduled work. Arrival order cannot
// affect the 256-thread RMS tree; each row still owns exactly eight waves.
template<int Rows,bool Routed>
__global__ void __launch_bounds__(256*Rows) OutputWide(
    const float* x,Projection shared,const float* mixture,Projection up,WideFinish finish) {
  const unsigned tid=threadIdx.x+256*threadIdx.y;
  unsigned wave=blockIdx.x*(8*Rows)+tid/32;
  if (!LowRange<Rows,5,true,true>(wave,shared,x) && Routed) Q8Range<Rows,false,true>(wave,up,mixture);
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (!tid) {
    last=__hip_atomic_fetch_add(finish.done,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==gridDim.x-1;
    if (last) __hip_atomic_store(finish.done,0u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (!last) return;
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
  const k::WideWrite w{shared.y,up.y,nullptr,nullptr};
  auto store=[](int,float* y,size_t i,float v) { y[i]=v; };
  if (finish.second.output)
    k::gdp_detail::WideBody<true,Routed,false,Rows>(finish.streams,finish.first,finish.second,w,finish.factors,store);
  else k::gdp_detail::WideBody<false,Routed,false,Rows>(finish.streams,finish.first,finish.second,w,finish.factors,store);
}

template<bool Routed=true>
inline void ProjectWide(const float* x,Projection shared,const float* mixture,Projection up,int rows,WideFinish finish) {
  DecodeWidth(rows,[&]<int R>() {
    if constexpr (R<=4) {
      constexpr int waves=kWidth/k::g64::kLowCols<5,R>+(Routed ? kWidth : 0);
      static_assert(waves%(8*R)==0);
      OutputWide<R,Routed><<<waves/(8*R),dim3(256,R)>>>(x,shared,mixture,up,finish);
    } else {
      // More than four RMS trees cannot fit in the last workgroup.
      constexpr int waves=kWidth/k::g64::kLowCols<5,R,true>+(Routed ? kWidth/2 : 0);
      OutputPair<R,5><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up,rows);
      HIP_OK(hipGetLastError());
      const k::WideWrite w{shared.y,up.y,nullptr,nullptr};
      if (finish.second.output) WideGdp<Routed,true><<<rows,256>>>(finish,w);
      else WideGdp<Routed,false><<<rows,256>>>(finish,w);
    }
  });
}
}  // namespace crucible::nemochonk::gpu
