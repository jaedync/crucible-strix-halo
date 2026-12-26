// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::gpu {
constexpr int kFusedRows=16;

// A 32-lane slice of the wide reader is one MX group. Round to BF16
// before computing its peak, exactly as InputKernel does. Attention also
// needs the unprepared version for the indexer. The extra blocks prepare
// the routed W1 result while the reader prepares the shared W1 input.
template<bool Two,bool Extra,bool Ablate=false>
__global__ void __launch_bounds__(256) WideMx(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,
                                              k::WideFactors factors,float* mx,float* mid,int rows) {
  if (blockIdx.x>=unsigned(rows)) {
    const int i=(blockIdx.x-rows)*256+threadIdx.x;
    mid[i]=k::format::Expand(k::linear::InputValue<false>(mid,i,true));
    return;
  }
  k::gdp_detail::WideBody<Two,Extra,false,0,Ablate>(streams,a,b,w,factors,[=](int r,float* y,size_t i,float value) {
    if (r || mx!=y) y[i]=value;
    if (!r) mx[i]=k::format::Expand(k::linear::InputBits<false>(k::format::Bfloat(value),true));
  });
}

inline void WideDecode(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,k::WideFactors factors,
                       float* mx,float* mid,int rows,int mid_slots=0) {
  static_assert(kInner%256==0);
  const int slots=mid_slots>0 ? mid_slots : rows*kTop;
  const int blocks=rows+(mid ? slots*kInner/256 : 0);
  auto launch=[&]<bool Two,bool Extra>() {
    if (w.ablate.rank > 0) WideMx<Two,Extra,true><<<blocks,256>>>(streams,a,b,w,factors,mx,mid,rows);
    else WideMx<Two,Extra,false><<<blocks,256>>>(streams,a,b,w,factors,mx,mid,rows);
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
    k::g64::LowDot<Bits,Rows,Packed,Compact>(p.w,x,p.y,row,Rows<=6 ? Rows : rows,p.w.n,Round);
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
  constexpr bool is_gdp=Bits==4 && Down!=4;
  constexpr bool packed=Rows>6 && is_gdp;
  if (LowRange<Rows,Bits,true,false,packed>(wave,p.main,p.x,rows)) return;
  if constexpr (is_gdp) {
    if (Q8Range<Rows,false,true>(wave,p.index,p.raw,rows)) return;
  } else {
    if (LowRange<Rows,Bits>(wave,p.key,p.x,rows) || LowRange<Rows,Bits>(wave,p.value,p.x,rows)) return;
    if constexpr (Bits==4) {
      if (LowRange<Rows,4>(wave,p.index,p.raw,rows)) return;
    } else if (Q8Range<Rows,true,true>(wave,p.index,p.raw,rows)) return;
  }
  if (Q8Range<Rows,true,false>(wave,p.gate,p.shortcut,rows)) return;
  if constexpr (Down==8) Q8Range<Rows,true,false>(wave,p.down,p.shortcut,rows);
  else LowRange<Rows,Down,false,true>(wave,p.down,p.shortcut,rows);
}

template<class Launch> inline void DecodeWidth(int rows,Launch launch) {
  switch (rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    default:
      // A buffer descriptor masks loads beyond the last complete row.
      if (rows>=7 && rows<=8) launch.template operator()<8>();
      else if (rows>=9 && rows<=kFusedRows) launch.template operator()<16>();
      else throw std::runtime_error("invalid fused decode width");
  }
  HIP_OK(hipGetLastError());
}

template<int Bits,int Down>
inline void ProjectInput(InputGrid p,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr bool is_gdp=Bits==4 && Down!=4;
    constexpr bool packed=R>6 && is_gdp;
    constexpr int cols=k::g64::kLowCols<Bits,R,packed>, panel=R>=4 ? 2 : 1;
    constexpr int index=Down==4 ? cols : is_gdp && R<=4 ? 1 : panel;
    constexpr int down_cols=Down==8 ? panel : k::g64::kLowCols<Down,R>;
    const int waves=(p.main.w.n+p.key.w.n+p.value.w.n)/cols+p.index.w.n/index+
                    p.gate.w.n/panel+p.down.w.n/down_cols;
    InputProjections<R,Bits,Down><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(p,rows);
  });
}

// The recurrence and routing both use 512 threads per block. Only the
// first sequence owns the extra blocks, one per *row* in the whole pass.
struct Routing {
  vector_ops::Router router;
  float* down;
};
// Register-packed route plan for fused decode passes (m <= kFusedRows).
// Avoids by-value array members so AMDGPU never creates a private scratch alloca on dynamic row lookup.
struct FusedRoutePlan {
  using Router=vector_ops::Router;
  static constexpr int kRanks=kMaxRouteK;
  static_assert(kFusedRows==16 && kFusedRows*kMaxRouteK<=UINT16_MAX && kMaxRouteK<=UINT8_MAX);
  uint64_t off0=0,off1=0,off2=0,off3=0;
  uint64_t width_lo=0,width_hi=0;
  uint64_t denom_lo=0,denom_hi=0;
  const float* alt_bias=nullptr;
  int rows=0;
  int total_slots=0;
  uint16_t bias_mask=0;

  __host__ __device__ int Slots() const { return total_slots; }
  __host__ __device__ int Offset(int i) const {
    const uint64_t w=(i<8) ? ((i<4) ? off0 : off1) : ((i<12) ? off2 : off3);
    return int((w>>((i&3)*16))&0xFFFFu);
  }
  __host__ __device__ int Width(int i) const {
    const uint64_t w=(i<8) ? width_lo : width_hi;
    return int((w>>((i&7)*8))&0xFFu);
  }
  __host__ __device__ int Denom(int i) const {
    const uint64_t w=(i<8) ? denom_lo : denom_hi;
    return int((w>>((i&7)*8))&0xFFu);
  }
  __host__ __device__ int Select(int i) const {
    const int k=Width(i),d=Denom(i);
    return k>d ? k : d;
  }
  __host__ __device__ bool Biased(int i) const {
    return alt_bias && ((bias_mask>>i)&1u);
  }
  __host__ __device__ Router Row(Router batch,int i) const {
    return {batch.ids+Offset(i),batch.weights+Offset(i),batch.logits+i*kExperts,Biased(i) ? alt_bias : batch.bias};
  }
  __host__ __device__ void Finish(Router op,const int* ranked,int* slot_row,int i) const {
    const int base=Offset(i),k=Width(i);
    for (int s=base;s<base+k;++s) slot_row[s]=i;
    if (k==kTop) {
      for (int j=0;j<kTop;++j) op.ids[j]=ranked[j];
      op.Finish();
    } else op.FinishRanks(ranked,k,Denom(i));
  }
};
template<class RouteAt>
inline FusedRoutePlan MakeFusedRoutePlan(int rows,RouteAt route_at,const float* alt_bias=nullptr) {
  Require(rows>0 && rows<=kFusedRows,"invalid fused routed decode width");
  FusedRoutePlan plan{};
  int off=0;
  for (int i=0;i<rows;++i) {
    const auto route=route_at(i);
    Require(route.top_k>=1 && route.top_k<=kMaxRouteK,"invalid NemoChonk route width");
    const uint64_t o=uint64_t(off)<<((i&3)*16);
    if (i<4) plan.off0|=o;
    else if (i<8) plan.off1|=o;
    else if (i<12) plan.off2|=o;
    else plan.off3|=o;
    const uint64_t w=uint64_t(route.top_k)<<((i&7)*8);
    const uint64_t d=uint64_t(route.alpha_norm ? kTop : route.top_k)<<((i&7)*8);
    if (i<8) { plan.width_lo|=w; plan.denom_lo|=d; }
    else { plan.width_hi|=w; plan.denom_hi|=d; }
    if (alt_bias && route.bias) plan.bias_mask|=uint16_t(1u<<i);
    off+=route.top_k;
  }
  plan.alt_bias=plan.bias_mask ? alt_bias : nullptr;
  plan.rows=rows;
  plan.total_slots=off;
  return plan;
}
struct DynamicRouting {
  FusedRoutePlan plan;
  vector_ops::Router router;
  int* slot_row;
  float* down;
};
template<bool Save,bool Batch,bool Tree=false,bool Mapped=false,class RouteArg=Routing>
__global__ void __launch_bounds__(512) ScanRoute(int rows,k::GdpWeights w,k::GdpRows io,
                                                 k::GdpState state,k::GdpState saved,
                                                 const k::GdpWindow* windows,int layer,RouteArg route,TreeFork fork,
                                                 k::GdpBankMap map={}) {
  if (blockIdx.x<k::kGdpHeads)
    k::gdp_detail::scan_body<512,Save,Batch,Tree,Mapped>(rows,w,io,state,(Mapped || Save) ? saved : state,windows,layer,fork,map);
  else if (!blockIdx.y) {
    if constexpr (std::is_same_v<RouteArg,DynamicRouting>)
      k::routed::RouteRow(route.plan,route.router,route.slot_row,route.down,blockIdx.x-k::kGdpHeads);
    else RouteRow(route.router,route.down,blockIdx.x-k::kGdpHeads);
  }
}

// Reserve the leading Y rows for the expert kernel. Its physical X
// coordinate must not change: it selects the output rows of the expert.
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
// register budget even for popular experts. When HandleWide is false,
// back-queue tiles (span > 4) run in the single-pass WMMA DecodeW1Wide kernel.
template<bool HandleWide=true>
__device__ __forceinline__ void ExpertGroups(ExpertGrid e,int slots,int groups) {
  auto run=[&](k::Tile tile) {
    k::linear::DecodeGroup<kLatent,kInner,false,4,2,true>(e.table,tile,e.scratch->perm,e.x,e.y,true);
  };
  for (int i=blockIdx.y;i<slots;i+=groups) {
    const auto tile=e.scratch->tiles[i];
    if (!tile.span || tile.span>4) break;
    run(tile);
  }
  if constexpr (HandleWide) {
    for (int i=slots-1-blockIdx.y;i>=0;i-=groups) {
      const auto tile=e.scratch->tiles[i];
      if (tile.span<=4) break;
      for (int j=0;j<tile.span;j+=4) {
        const int count=min(4,tile.span-j);
        run({tile.expert,tile.first+j,count,count});
      }
    }
  }
}

template<int Rows,int Bits>
__global__ void __launch_bounds__(k::linear::kNemoThreads) ExpertProjection(ExpertGrid e,Projection p,const float* x,
                                                                          int rows,int groups) {
  if (blockIdx.y<unsigned(groups)) {
    const int slots=(Rows>6 ? rows : Rows)*kTop;
    using namespace k::linear;
    if constexpr (Rows>1) ExpertGroups<(Rows<=4)>(e,slots,groups);
    else ExpertBody<kCold,768,4096,false,false,false,2,true>(e.table,e.ids,e.x,e.y,true,slots);
    return;
  }
  unsigned wave=((blockIdx.y-groups)*gridDim.x+blockIdx.x)*k::linear::kWaves+threadIdx.x/32;
  LowRange<Rows,Bits,true,true>(wave,p,x,rows);
}

// W2 skips the zeros of the activation. Its blocks each own 256 output rows.
template<int Rows,int Bits>
__global__ void __launch_bounds__(k::sparse::kSparseThreads) SparseProjection(ExpertGrid e,Projection p,const float* x,
                                                                       int rows,int groups) {
  using namespace k::sparse;
  if (blockIdx.y<unsigned(groups)) {
    __shared__ __attribute__((aligned(16))) float folds[kFolds<(Rows>1 ? kRoutes : 1),kSparseWaves>];
    if constexpr (Rows>1)
      Queue<kSparseWaves,kSparseDepth,kSparseCache,(Rows>8 ? 8 : 0)>(
          e.table,e.scratch->tiles,e.scratch->perm,(Rows>6 ? rows : Rows)*kTop,groups,e.x,e.y,folds);
    else {
      const int slot=blockIdx.y;
      Routes<1,kSparseWaves,kSparseDepth,kSparseCache>(e.table,e.ids[slot],&slot,1,e.x,e.y,folds);
    }
    return;
  }
  unsigned wave=((blockIdx.y-groups)*gridDim.x+blockIdx.x)*kSparseWaves+threadIdx.x/32;
  LowRange<Rows,Bits,true,true>(wave,p,x,rows);
}

template<int Bits,bool Down>
inline void ProjectExperts(ExpertGrid e,Projection p,const float* x,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr int waves=Down ? k::sparse::kSparseWaves : k::linear::kWaves;
    constexpr int blocks=Down ? k::w2::kLines : kInner/(waves*2);
    const int extra=p.w.n/(waves*k::g64::kLowCols<Bits,R>);
    if constexpr (R>1 && !Down)
      HIP_OK(k::GroupRoutes<true>(e.ids,rows*kTop,e.scratch->tiles,e.scratch->perm,e.scratch->ordinal,nullptr));
    const int groups=R==1 ? kTop : R<=4 ? R*kTop : (rows*kTop+3)/4;
    const dim3 grid(blocks,groups+(extra+blocks-1)/blocks);
    if constexpr (Down) {
      SparseProjection<R,Bits><<<grid,k::sparse::kSparseThreads>>>(e,p,x,rows,groups);
      if constexpr (R>8) {
        HIP_OK(hipGetLastError());
        HIP_OK(k::linear::LaunchDecodeW2Wide(e.table,e.scratch->tiles,e.scratch->perm,e.x,e.y,rows*kTop,8,nullptr));
      }
    } else {
      ExpertProjection<R,Bits><<<grid,k::linear::kNemoThreads>>>(e,p,x,rows,groups);
      if constexpr (R>4) {
        HIP_OK(hipGetLastError());
        HIP_OK(k::linear::LaunchDecodeW1Wide(e.table,e.scratch->tiles,e.scratch->perm,e.x,e.y,rows*kTop,nullptr));
      }
    }
  });
}

template<int Rows,int Bits>
__global__ void __launch_bounds__(k::linear::kNemoThreads) RoutedW1Projection(
    k::ExpertTable table,const int* ids,k::routed::Scratch scratch,int bound,
    const float* down,float* mid,int groups,Projection p,const float* wo_in,int rows) {
  if (blockIdx.y<unsigned(groups)) {
    if constexpr (Rows==1) {
      k::routed::W1<1,true>(table,ids[blockIdx.y],nullptr,nullptr,down,mid,1);
    } else {
      for (int i=blockIdx.y;i<bound;i+=groups) {
        const k::Tile tile=scratch.tiles[i];
        if (!tile.count) return;
        for (int start=0;start<tile.count;start+=4) {
          const int n=min(4,tile.count-start);
          if (n==1)
            k::routed::W1<1,true>(table,tile.expert,scratch.perm+tile.first+start,scratch.slot_row,down,mid,1);
          else if (n==2)
            k::routed::W1<2,true>(table,tile.expert,scratch.perm+tile.first+start,scratch.slot_row,down,mid,2);
          else
            k::routed::W1<4,true>(table,tile.expert,scratch.perm+tile.first+start,scratch.slot_row,down,mid,n);
        }
      }
    }
    return;
  }
  unsigned wave=((blockIdx.y-groups)*gridDim.x+blockIdx.x)*k::linear::kWaves+threadIdx.x/32;
  LowRange<Rows,Bits,true,true>(wave,p,wo_in,rows);
}

template<int Bits>
inline void ProjectRoutedW1(k::ExpertTable table,const int* ids,k::routed::Scratch scratch,int slots,
                            const float* down,float* mid,Projection p,const float* wo_in,int rows) {
  if (rows>1)
    HIP_OK((k::GroupRoutes<false,128>(ids,slots,scratch.tiles,scratch.perm,scratch.ordinal,nullptr)));
  // Sidecar builds run w.out on the side stream (p.w.n == 0); let routed::Launch use full Max tile reuse.
  if (rows>1 && p.w.n==0) {
    HIP_OK((k::routed::Launch<false,true>(table,scratch,slots,rows,down,mid,{})));
    return;
  }
  DecodeWidth(rows,[&]<int R>() {
    constexpr int waves=k::linear::kWaves;
    constexpr int blocks=kInner/(waves*2);
    const int bound=R==1 ? slots : k::TileBound<128>(slots);
    const int groups=R==1 ? slots : std::min(bound,(slots+3)/4);
    const int extra=p.w.n/(waves*k::g64::kLowCols<Bits,R>);
    const dim3 grid(blocks,groups+(extra+blocks-1)/blocks);
    RoutedW1Projection<R,Bits><<<grid,k::linear::kNemoThreads>>>(
        table,ids,scratch,bound,down,mid,groups,p,wo_in,rows);
  });
}

template<int Bits>
inline void ProjectRoutedW2(k::ExpertTable table,const int* ids,k::routed::Scratch scratch,int slots,
                            const float* mid,float* out,Projection shared_p,const float* x,uint16_t* packed,
                            int rows,Scratch* gpu_scratch) {
  if (rows==1) {
    constexpr int waves=k::sparse::kSparseWaves;
    constexpr int blocks=k::w2::kLines;
    const int extra=shared_p.w.n/(waves*k::g64::kLowCols<Bits,1>);
    const dim3 grid(blocks,slots+(extra+blocks-1)/blocks);
    SparseProjection<1,Bits><<<grid,k::sparse::kSparseThreads>>>(
        {table,ids,mid,out,gpu_scratch},shared_p,x,1,slots);
    HIP_OK(hipGetLastError());
    return;
  }
  const k::routed::Shared shared=shared_p.w.n ? k::routed::Shared{shared_p.w,x,shared_p.y,packed}
                                              : k::routed::Shared{};
  HIP_OK((k::routed::Launch<true,true>(table,scratch,slots,rows,mid,out,shared)));
}

template<int Rows,int Bits>
__global__ void __launch_bounds__(k::linear::kNemoThreads) OutputPair(
    const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  unsigned wave=blockIdx.x*k::linear::kWaves+threadIdx.x/32;
  if (!LowRange<Rows,Bits,true,false,(Rows>6 && Bits==5)>(wave,shared,x,rows))
    Q8Range<Rows,false,true>(wave,up,mixture,rows);
}

template<int Bits>
inline void ProjectPair(const float* x,Projection shared,const float* mixture,Projection up,int rows) {
  DecodeWidth(rows,[&]<int R>() {
    const int waves=shared.w.n/k::g64::kLowCols<Bits,R,(R>6 && Bits==5)>+up.w.n/(R>4 ? 2 : 1);
    OutputPair<R,Bits><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up,rows);
  });
}

// At one row, each remaining GDP or shortcut column occupies one wave.
// Keep those blocks in the same grid as the independent K5455 projections.
struct GdpExtras {
  InputGrid p;
  int Waves() const { return p.index.w.n + p.gate.w.n + p.down.w.n; }
  __device__ void operator()(unsigned wave) const {
    if (Q8Range<1,false,true>(wave,p.index,p.raw)) return;
    if (Q8Range<1,true,false>(wave,p.gate,p.shortcut)) return;
    Q8Range<1,true,false>(wave,p.down,p.shortcut);
  }
};

// The routed up-projection and shared W2 have independent destinations.
// Preserve the block indices used for the shared matrix's partials.
__global__ void __launch_bounds__(32 * lin_fused::kWaves<1>) TrunkUp(LinJob j,float* out,const float* mixture,Projection up) {
  constexpr int waves=lin_fused::kWaves<1>;
  const unsigned blocks=j.S*j.O/(16*waves);
  if (blockIdx.x>=blocks) {
    unsigned wave=(blockIdx.x-blocks)*waves+threadIdx.x/32;
    Q8Range<1,false,true>(wave,up,mixture);
    return;
  }
  __shared__ __attribute__((aligned(16))) uint32_t weight[waves*lin_fused::kWords<5>];
  extern __shared__ __attribute__((aligned(16))) uint32_t xs[];
  lin_fused::DecodeBlock<5,1>(j,trunk::Store{out,nullptr,nullptr,j.O},blockIdx.x/(kFrontCols/waves),weight,xs);
}

inline void ProjectTrunkUp(LinJob j,const float* x,float* out,const float* mixture,Projection up) {
  constexpr int waves=lin_fused::kWaves<1>;
  Require(j.K==5 && j.I==kInner && j.O==kWidth && j.S==8 && j.R==1,"invalid shared W2 sidecar");
  j.src=x;
  const int blocks=j.S*j.O/(16*waves)+up.w.n/waves;
  TrunkUp<<<blocks,32*waves,j.I/j.S*sizeof(__half)>>>(j,out,mixture,up);
  HIP_OK(hipGetLastError());
}

// One block owns every output of one MX group. W1 retains its per-wave
// reduction, then one wave per row applies the shared activation in LDS.
template<int Rows>
__global__ void __launch_bounds__((1024/k::g64::kLowCols<5,Rows>)) DenseActivated(
    k::g64::Matrix w,const float* x,float* out,int rows) {
  __shared__ float tile[Rows*32];
  const unsigned first=blockIdx.x*32;
  const unsigned col=first+(threadIdx.x/32)*k::g64::kLowCols<5,Rows>;
  k::g64::LowDot<5,Rows,false,true>(w,x,tile,col,Rows<=6 ? Rows : rows,32,true,first);
  __syncthreads();
  const int t=threadIdx.x;
  if (t<(Rows<=6 ? Rows : rows)*32) {
    const int col=(t/32)*kDenseWidth+first+t%32;
    const auto bits=k::linear::InputValue<true>(tile,t,true);
    if constexpr (Rows>6) k::g64::StoreDecodeBits(reinterpret_cast<uint16_t*>(out),col,bits);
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
  k::WideAblate ablate{};
};

// Wide GDP consumes a packed projection input and raw decay/beta input.
// Both come from the same BF16 boundary in the residual reader.
template<bool Routed,bool Two,bool Ablate=false>
__global__ void __launch_bounds__(256) WideGdp(WideFinish finish,k::WideWrite w) {
  k::gdp_detail::WideBody<Two,Routed,false,0,Ablate>(finish.streams,finish.first,finish.second,w,finish.factors,
    [=](int r,float* y,size_t i,float v) {
      y[i]=v;
      if (!r && finish.packed) k::g64::StoreDecodeBits(finish.packed,i,k::format::Bfloat(v));
    });
}

// Both projection formats apply the ablation after the projection, before the residual write.
template<bool Routed>
inline void FinishWide(float* update,float* extra,int rows,WideFinish finish) {
  const k::WideWrite w{update,extra,nullptr,nullptr,finish.ablate};
  const bool abl = finish.ablate.rank > 0;
  if (finish.second.output) {
    if (abl) WideGdp<Routed,true,true><<<rows,256>>>(finish,w);
    else WideGdp<Routed,true,false><<<rows,256>>>(finish,w);
  } else {
    if (abl) WideGdp<Routed,false,true><<<rows,256>>>(finish,w);
    else WideGdp<Routed,false,false><<<rows,256>>>(finish,w);
  }
}

template<bool Routed=true>
inline void ProjectWide(const float* x,Projection shared,const float* mixture,Projection up,int rows,WideFinish finish) {
  DecodeWidth(rows,[&]<int R>() {
    constexpr bool packed=R>6;
    if constexpr (Routed) {
      constexpr int waves=kWidth/k::g64::kLowCols<5,R,packed>+kWidth/(R>4 ? 2 : 1);
      OutputPair<R,5><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,mixture,up,rows);
    } else if constexpr (packed) {
      constexpr int waves=kWidth/k::g64::kLowCols<5,R,true>;
      OutputPair<R,5><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(x,shared,nullptr,{},rows);
    } else {
      constexpr int waves=kWidth/k::g64::kLowCols<5,R,false>;
      k::g64::LowDecode<5,R,true><<<waves/k::linear::kWaves,k::linear::kNemoThreads>>>(shared.w,x,shared.y);
    }
    HIP_OK(hipGetLastError());
    if constexpr (!packed) finish.packed=nullptr;
    FinishWide<Routed>(shared.y,up.y,rows,finish);
  });
}
}  // namespace crucible::nemochonk::gpu
