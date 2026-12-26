// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::gpu {
struct PrepareMx {
  __device__ float operator()(float x) const {
    return k::format::Expand(k::linear::InputBits<false>(k::format::Bfloat(x),true));
  }
};

struct CacheRows {
  CacheRow first;
  const CacheRow* batch;
  __device__ CacheRow Row(int r) const {
    if (batch) return batch[r];
    return {first.kv,first.pages,first.kv_segs,first.idx_segs,first.page_ids,first.pos+r};
  }
};

// Before the first eviction, only the index key is needed. Keep its
// 128 outputs in LDS until the packing wave has consumed all of them.
// The remaining blocks can route the shortcut while KV is packed.
template<bool Draft,class RouteArg=Routing>
__global__ void __launch_bounds__(512) PackRoute(CacheRows cache,const float* key,const float* value,
                                                 vector_ops::Normalize op,int rows,RouteArg route,
                                                 int* ids=nullptr,TreeFork fork={}) {
  const int r=blockIdx.x,t=threadIdx.x;
  if (r>=rows) {
    if constexpr (std::is_same_v<RouteArg,DynamicRouting>)
      k::routed::RouteRow(route.plan,route.router,route.slot_row,route.down,r-rows);
    else RouteRow(route.router,route.down,r-rows);
    return;
  }
  // Compact the leaf's visible keys in serial order. Each rank then
  // occupies the same lane in the softmax reduction as a scalar query.
  if (ids) {
    const int pos=cache.first.pos,count=pos+rows;
    for (int i=t;i<count;i+=512) {
      const int key=fork.Key(r,i-pos);
      ids[r*count+i]=i>=pos && key<0 ? -1 : pos+key;
    }
  }
  __shared__ float index[128];
  op.x+=r*128;
  op.y=index;
  const float mean=vector_ops::Sum(t<128 ? 0.f+op.x[t] : 0.f)/128;
  float sum=0;
  if (t<128) {
    const float x=op.Value(t,mean);
    sum=fmaf(x,x,sum);
  }
  const float inv=op.Inv(vector_ops::Sum(sum));
  if (t<128) op.Store(t,mean,inv);
  __syncthreads();
  if (t<160) PackRow<Draft>(cache.Row(r),key,value,nullptr,index,nullptr,nullptr);
}

template<bool Draft,class RouteArg=Routing>
inline void DecodeAttention(AttentionScratch* a,CacheRows cache,const float* q,const float* key,
                            const float* value,vector_ops::Normalize index,float* out,
                            int rows,int context,RouteArg route,TreeFork fork={}) {
  using namespace k::dsa_detail;
  int* ids=fork.Branched() ? a->ids : nullptr;
  PackRoute<Draft,RouteArg><<<route.down ? 2*rows : rows,512>>>(cache,key,value,index,rows,route,ids,fork);
  HIP_OK(hipGetLastError());
  // A null ID array means [0,context). Keep the same causal mask,
  // nonempty splits and merge tree as the separate attention kernels.
  if constexpr (!Draft) {
    // Match Cache::Attend and AttendBatch (LaunchFastMqaDecode) across the 2048 -> 2049 boundary.
    using k::dsa_decode_fast::FastMqaDecodeKernel;
    using k::dsa_decode_fast::FastPartial;
    auto* partials=reinterpret_cast<FastPartial*>(a->partials);
    const int splits=std::max(1,std::min(k::dsa_decode_fast::kFixedSplits,(context+7)/8));
    const dim3 grid(splits,rows);
    if (cache.batch) {
      AttentionView view{cache.batch,context};
      FastMqaDecodeKernel<AttentionView><<<grid,512>>>(q,nullptr,nullptr,out,view,context,splits,partials);
    } else {
      k::DsaBatch batch{rows,context,cache.first.pos,cache.first.page_ids,cache.first.kv_segs,cache.first.idx_segs};
      FastMqaDecodeKernel<k::DsaBatch><<<grid,512>>>(q,static_cast<const k::DsaKvRow*>(cache.first.kv),ids,out,
                                                     batch,context,splits,partials);
    }
    HIP_OK(hipGetLastError());
    if (splits>1) merge<PrepareMx><<<rows*16,256>>>(partials,out,nullptr,splits);
    else HIP_OK(k::PrepareInput(out,out,rows*4096,true,nullptr));
    HIP_OK(hipGetLastError());
    return;
  }
  using Row=std::conditional_t<Draft,k::DsaDraftRow,k::DsaKvRow>;
  auto* partials=reinterpret_cast<Partial*>(a->partials);
  const int splits=std::max(1,std::min(AttentionScratch::kSplits,(context+7)/8));
  const dim3 grid(splits,rows);
  if (cache.batch) {
    AttentionView view{cache.batch,context};
    mqa<Row,false><<<grid,512>>>(q,nullptr,nullptr,out,nullptr,view,context,splits,partials);
  } else {
    k::DsaBatch batch{rows,context,cache.first.pos,cache.first.page_ids,cache.first.kv_segs,cache.first.idx_segs};
    mqa<Row,false><<<grid,512>>>(q,static_cast<const Row*>(cache.first.kv),ids,out,nullptr,
                                 batch,context,splits,partials);
  }
  HIP_OK(hipGetLastError());
  if (splits>1) merge<PrepareMx><<<rows*16,256>>>(partials,out,nullptr,splits);
  else HIP_OK(k::PrepareInput(out,out,rows*4096,true,nullptr));
  HIP_OK(hipGetLastError());
}

// Draft input, residual and final RMS use the vector_ops::Normalize
// tree. Keep the two separate BF16 roundings around the learned gain.
constexpr int kNormCols=kWidth/vector_ops::kNormThreads;
static_assert(kWidth%vector_ops::kNormThreads==0);
template<bool Mx>
__device__ __forceinline__ void DraftNorm(const float (&x)[kNormCols],const uint16_t* gain,float* out) {
  float sum=0;
#pragma unroll
  for (int j=0;j<kNormCols;++j) sum=fmaf(x[j],x[j],sum);
  const float inv=1.f/sqrtf(vector_ops::Sum(sum)/kWidth+1.e-5f);
#pragma unroll
  for (int j=0;j<kNormCols;++j) {
    const int col=threadIdx.x+j*vector_ops::kNormThreads;
    const float y=RoundBf(fmaf(RoundBf(x[j]*inv),UnpackBf(gain[col]),0.f));
    out[col]=Mx ? PrepareMx{}(y) : y;
  }
}

struct DraftSource {
  const uint16_t* embedding;
  const int* ids;
  const float* const* batch;
  const float *hidden,*anchor;
};

// One block per half of the concatenated input, independent RMS values.
// No feedback or hidden row is overwritten until this grid completes.
__global__ void DraftInput(DraftSource src,const uint16_t* embed_gain,const uint16_t* hidden_gain,float* dst) {
  const int row=blockIdx.x,part=blockIdx.y;
  float x[kNormCols];
  if (part) {
    const float* h=src.batch ? src.batch[row] : row==0 && src.anchor ? src.anchor :
                   src.hidden+(row-int(src.anchor!=nullptr))*kWidth;
#pragma unroll
    for (int j=0;j<kNormCols;++j) x[j]=h[threadIdx.x+j*vector_ops::kNormThreads];
  } else {
    const int token=src.ids ? src.ids[row] : 0;
#pragma unroll
    for (int j=0;j<kNormCols;++j) x[j]=UnpackBf(src.embedding[token*kWidth+threadIdx.x+j*vector_ops::kNormThreads]);
  }
  DraftNorm<true>(x,part ? hidden_gain : embed_gain,dst+(2*row+part)*kWidth);
}

// The indexer consumes the unprepared attention input. Only QKV use MX.
__global__ void DraftBranches(const float* residual,const uint16_t* gain,const uint16_t* shortcut_gain,
                              float* raw,float* mx,float* shortcut) {
  const int row=blockIdx.x;
  float x[kNormCols];
#pragma unroll
  for (int j=0;j<kNormCols;++j) x[j]=residual[row*kWidth+threadIdx.x+j*vector_ops::kNormThreads];
  if (blockIdx.y) DraftNorm<false>(x,shortcut_gain,shortcut+row*kWidth);
  else {
    raw+=row*kWidth;
    DraftNorm<false>(x,gain,raw);
#pragma unroll
    for (int j=0;j<kNormCols;++j) {
      const int col=threadIdx.x+j*vector_ops::kNormThreads;
      mx[row*kWidth+col]=PrepareMx{}(raw[col]);
    }
  }
}

template<bool Final>
__global__ void AddNorm(float* residual,const float* update,const float* routed,const uint16_t* gain,
                        float* out,float* mid,int rows) {
  if (blockIdx.x>=unsigned(rows)) {
    const int i=(blockIdx.x-rows)*vector_ops::kNormThreads+threadIdx.x;
    mid[i]=k::format::Expand(k::linear::InputValue<false>(mid,i,true));
    return;
  }
  const int row=blockIdx.x*kWidth;
  float x[kNormCols];
#pragma unroll
  for (int j=0;j<kNormCols;++j) {
    const int i=row+threadIdx.x+j*vector_ops::kNormThreads;
    const float add=Final ? RoundBf(update[i]+routed[i]) : update[i];
    x[j]=residual[i]+add;
    // FFN norm reads the FP32 sum. The final residual uses its BF16 copy.
    if constexpr (!Final) residual[i]=RoundBf(x[j]+0.f);
  }
  DraftNorm<!Final>(x,gain,out+row);
}

inline void DraftResidual(float* residual,const float* update,const float* routed,const uint16_t* gain,
                          float* out,float* mid,int rows) {
  constexpr int threads=vector_ops::kNormThreads;
  if (routed) AddNorm<true><<<rows,threads>>>(residual,update,routed,gain,out,nullptr,rows);
  else {
    const int blocks=rows+(mid ? rows*kTop*kInner/threads : 0);
    AddNorm<false><<<blocks,threads>>>(residual,update,nullptr,gain,out,mid,rows);
  }
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::gpu
