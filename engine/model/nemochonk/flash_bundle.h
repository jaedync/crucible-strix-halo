// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "flash_linear_gpu.h"
#include "flash_schema.h"

namespace crucible::nemochonk::flash::linear_gpu {
// In isolation wo_gate has only 20 blocks for 40 CUs. Issue all four
// independent projections together without concatenating their scales.
struct Bundle {
  ExpertView views[4];
  float* outputs[4];
};
constexpr int kBundleWidth=kQWidth+kKWidth+kVWidth+kGateWidth;
static_assert(RowsPerGroup(kDim)==5);
template<int K,int R>
static __global__ void __launch_bounds__(kThreads) Combined(Bundle b,const float* x) {
  extern __shared__ __attribute__((aligned(16))) uint32_t lds[];
  const int col=blockIdx.x*kBlock;
  constexpr int v=kQWidth+kKWidth, gate=v+kVWidth;
  const int id=col<kQWidth ? 0 : col<v ? 1 : col<gate ? 2 : 3;
  const int first=id==0 ? 0 : id==1 ? kQWidth : id==2 ? v : gate;
  const auto w=b.views[id];
  const size_t row=size_t(blockIdx.y)*R;
  ProjectBlock<K,R>(b.outputs[id]+row*w.out,x+row*kDim,w.tiles,reinterpret_cast<const __half*>(w.su),
                    reinterpret_cast<const __half*>(w.sv),kDim,w.out,lds,col-first);
}
template<int K,int R=RowsPerGroup(kDim)>
inline void LaunchBundle(Bundle b,const float* x,int n) {
  if (n>=R) {
    Combined<K,R><<<dim3(kBundleWidth/kBlock,n/R),kThreads,GroupBytes(R,kDim)>>>(b,x);
    HIP_OK(hipGetLastError());
    const int done=n/R*R;
    if (done==n) return;
    for (int i=0;i<4;i++) b.outputs[i]+=size_t(done)*b.views[i].out;
    x+=size_t(done)*kDim;
    n-=done;
  }
  if constexpr (R>1) LaunchBundle<K,R-1>(b,x,n);
}
inline void RunBundle(const Bundle& b,const float* x,int n) {
  constexpr int widths[]={kQWidth,kKWidth,kVWidth,kGateWidth};
  const int k=b.views[0].k;
  for (int i=0;i<4;i++) {
    const auto& w=b.views[i];
    if (w.in!=kDim || w.out!=widths[i] || w.k!=k || !b.outputs[i] || !w.tiles || !w.su || !w.sv || !x || n<=0)
      throw std::invalid_argument("invalid Flash GDP projection bundle");
  }
  if (k==35) LaunchBundle<35>(b,x,n);
  else if (k==5) LaunchBundle<5>(b,x,n);
  else throw std::invalid_argument("invalid Flash GDP bit rate");
}
}  // namespace crucible::nemochonk::flash::linear_gpu
