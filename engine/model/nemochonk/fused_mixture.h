// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk::gpu {
__device__ __forceinline__ float WaveMax(float value) {
#pragma unroll
  for (int d=16;d;d/=2) value=fmaxf(value,__shfl_xor(value,d,32));
  return value;
}

// All waves see the same winning wave. Only that wave replaces its
// nominee. First-set-bit at both levels breaks ties by smallest ID.
__device__ __forceinline__ void RouteRow(vector_ops::Router batch,float* down,int row) {
  constexpr int waves=kExperts/32;
  static_assert(waves<=32 && kExperts%32==0 && kLatent%32==0);
  __shared__ float peaks[waves];
  __shared__ int winners[waves];
  const int t=threadIdx.x,lane=t%32,wave=t/32;
  auto op=batch.Row(row);
  float score=op.Score(t);
  if (isnan(score)) score=-INFINITY;
  down+=row*kLatent;
  for (int i=t;i<kLatent;i+=kExperts)
    down[i]=k::format::Expand(k::linear::InputValue<false>(down,i,true));
  bool refresh=true;
  for (int rank=0;rank<kTop;++rank) {
    if (refresh) {
      float peak=WaveMax(score);
      int first=__ffs(unsigned(__ballot(score==peak)))-1;
      if (!lane) {
        peaks[wave]=peak;
        winners[wave]=wave*32+first;
      }
    }
    __syncthreads();
    const float candidate=lane<waves ? peaks[lane] : -INFINITY;
    const float best=WaveMax(candidate);
    const int winner=__ffs(unsigned(__ballot(candidate==best)))-1;
    const int id=winners[winner];
    __syncthreads();
    if (!t) op.ids[rank]=id;
    if (t==id) score=-INFINITY;
    refresh=wave==winner;
  }
  if (!t) op.Finish();
}

__global__ void RoutePrepared(vector_ops::Router batch,float* down) {
  RouteRow(batch,down,blockIdx.x);
}

inline void RouteAndPrepare(int* ids,float* weights,const float* logits,const float* bias,float* down,int m) {
  RoutePrepared<<<m,kExperts>>>({ids,weights,logits,bias},down);
  HIP_OK(hipGetLastError());
}

// Keep the scalar mix order, BF16 boundaries and the RMS tree. Each
// thread owns the same three columns as the separate normalization.
__global__ void MixNorm(float* out,const float* x,const float* weights,const uint16_t* gain,
                        int rows,float* shared,uint16_t* packed) {
  constexpr int step=vector_ops::kNormThreads,cols=kLatent/step;
  static_assert(kLatent%step==0 && kInner%step==0);
  const int row=blockIdx.x, lane=threadIdx.x;
  // The shared W1 result uses the same number of threads per MX group.
  // Its activation and the routed reduction have no data dependency.
  if (row>=rows) {
    const int i=(row-rows)*step+lane;
    const auto bits=k::linear::InputValue<true>(shared,i,true);
    if (packed) k::g64::StoreDecodeBits(packed,i,bits);
    else shared[i]=k::format::Expand(bits);
    return;
  }
  x+=row*kTop*kLatent;
  weights+=row*kTop;
  float mixed[cols]={};
#pragma unroll
  for (int e=0;e<kTop;++e) {
#pragma unroll
    for (int j=0;j<cols;++j)
      mixed[j]=fmaf(RoundBf(x[e*kLatent+lane+j*step]),weights[e],mixed[j]);
  }
  float sum=0;
#pragma unroll
  for (int j=0;j<cols;++j) {
    mixed[j]=RoundBf(mixed[j]);
    sum=fmaf(mixed[j],mixed[j],sum);
  }
  const float inv=1.f/sqrtf(vector_ops::Sum(sum)/kLatent+1e-5f);
#pragma unroll
  for (int j=0;j<cols;++j) {
    const int col=lane+j*step;
    out[row*kLatent+col]=RoundBf(fmaf(RoundBf(mixed[j]*inv),UnpackBf(gain[col]),0.f));
  }
}

inline void MixAndNormalize(float* out,const float* x,const float* weights,const uint16_t* gain,int m,
                            float* shared=nullptr,uint16_t* packed=nullptr) {
  const int blocks=m+(shared ? m*kInner/vector_ops::kNormThreads : 0);
  MixNorm<<<blocks,vector_ops::kNormThreads>>>(out,x,weights,gain,m,shared,packed);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::gpu
