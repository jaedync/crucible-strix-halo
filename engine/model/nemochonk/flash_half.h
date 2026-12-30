// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ops.h"
#include "flash_schema.h"
#include "../../gfx1151/common.h"

namespace crucible::nemochonk::flash {
// The unquantized gates, indexer and decay projections in both packs are
// FP16, not BF16. Keep FP32 accumulators and the wave32 reduction order.
static __global__ void HalfProjection(float* y, const float* x, const __half* w, int in, int out) {
  const int row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
  if (row >= out) return;
  x += size_t(blockIdx.y)*in;
  y += size_t(blockIdx.y)*out;
  float sum = 0;
  for (int i=lane; i<in; i+=32) sum = fmaf(RoundBf(x[i]),__half2float(w[size_t(row)*in+i]),sum);
  for (int d=16;d;d/=2) sum += __shfl_xor(sum,d,32);
  if (!lane) y[row] = sum;
}

// The decay matrix has only 40 outputs. Give each column its own
// workgroup and expose independent memory loads ahead of the FMA chain.
static __global__ void __launch_bounds__(32) HalfWave(float* y,const float* x,const __half* w,int out) {
  const int col=blockIdx.x, lane=threadIdx.x;
  x+=size_t(blockIdx.y)*kDim;
  w+=size_t(col)*kDim;
  float sum=0;
#pragma unroll 16
  for (int i=lane;i<kDim;i+=32) sum=fmaf(RoundBf(x[i]),__half2float(w[i]),sum);
#pragma unroll
  for (int d=16;d;d/=2) sum+=__shfl_xor(sum,d,32);
  if (!lane) y[size_t(blockIdx.y)*out+col]=sum;
}

// Reuse each input across four outputs and each weight across eight
// tokens. Each result still has its own FP32 chain and XOR tree.
static __global__ void __launch_bounds__(128) HalfTile(float* y,const float* x,const __half* w,
                                                      int in,int out,int rows) {
  const int first=blockIdx.y*8, col=blockIdx.x*16+(threadIdx.x/32)*4, lane=threadIdx.x%32;
  if (col>=out) return;
  float acc[8][4]={};
  for (int c=lane;c<in;c+=32) {
    float weights[4];
#pragma unroll
    for (int j=0;j<4;j++) weights[j]=__half2float(w[size_t(col+j)*in+c]);
#pragma unroll
    for (int r=0;r<8;r++) {
      const float value=RoundBf(x[size_t(min(first+r,rows-1))*in+c]);
#pragma unroll
      for (int j=0;j<4;j++) acc[r][j]=fmaf(value,weights[j],acc[r][j]);
    }
  }
#pragma unroll
  for (int d=16;d;d/=2)
#pragma unroll
    for (int r=0;r<8;r++)
#pragma unroll
      for (int j=0;j<4;j++) acc[r][j]+=__shfl_xor(acc[r][j],d,32);
  if (!lane) {
#pragma unroll
    for (int r=0;r<8;r++) if (first+r<rows) {
#pragma unroll
      for (int j=0;j<4;j++) y[size_t(first+r)*out+col+j]=acc[r][j];
    }
  }
}
inline void ProjectHalf(float* y,const float* x,const __half* w,int in,int out,int rows) {
  if (rows>=16 && out%4==0) HalfTile<<<dim3((out+15)/16,(rows+7)/8),128>>>(y,x,w,in,out,rows);
  else if (in==kDim) HalfWave<<<dim3(out,rows),32>>>(y,x,w,out);
  else HalfProjection<<<dim3((out+3)/4,rows),128>>>(y,x,w,in,out);
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::flash
