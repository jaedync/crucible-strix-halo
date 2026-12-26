// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefill.h"

namespace crucible::nemochonk::kernels {
namespace linear {
// GroupRoutes gives W1 and W2 the same permutation. Keep the physical
// column and wave indices, so W2 uses the same channel rotation as AR.
// Separate the rare wide groups to keep the singleton path register-light.
template<int K, int N, bool Striped, int Max, int Cols, bool Packed>
__device__ __forceinline__ void DecodeGroup(
    ExpertTable table, Tile tile, const int* perm, const float* x, float* y, bool activate) {
  const int* slots=perm+tile.first;
  if (tile.expert==kExperts) {
    for (int i=threadIdx.x;i<tile.span*kWaves*Cols;i+=kNemoThreads)
      y[slots[i/(kWaves*Cols)]*N+blockIdx.x*kWaves*Cols+i%(kWaves*Cols)]=0;
    return;
  }
  auto run=[&]<int Count>(int start,int valid) {
    ExpertRows<kCold,K,N,K==4096,Count,Striped,Cols,Packed>(table,tile.expert,slots+start,x,y,activate,valid);
  };
  if constexpr (Max==4) {
    if (tile.span==1) run.template operator()<1>(0,1);
    else if (tile.span==2) run.template operator()<2>(0,2);
    else if (tile.span==3) run.template operator()<3>(0,3);
    else run.template operator()<4>(0,4);
  } else {
    // A legal top-10 list gives an expert at most 32 routes. Also handle
    // replay buffers that contain duplicate IDs within one row.
    for (int i=0;i<tile.span;i+=Max) {
      const int count=min(tile.span-i,Max);
      if (count<=8) run.template operator()<8>(i,count);
      else if constexpr (Max>=16) {
        if (count<=16) run.template operator()<16>(i,count);
        else if constexpr (Max==32) run.template operator()<32>(i,count);
      }
    }
  }
}

// The compact queues end at the first empty or opposite-size tile. Bound
// dispatch overhead even when every route selects a different expert.
template<int K,int N,bool Striped,int Max,int Cols=1,bool Packed=false>
__global__ void __launch_bounds__(kNemoThreads) GroupedDecodeKernel(
    ExpertTable table,const Tile* tiles,const int* perm,const float* x,float* y,bool activate,int slots) {
  for (int i=blockIdx.y;i<slots;i+=gridDim.y) {
    const Tile tile=tiles[Max==4 ? i : slots-1-i];
    if (!tile.span || (tile.span>4)!=(Max>4)) return;
    DecodeGroup<K,N,Striped,Max,Cols,Packed>(table,tile,perm,x,y,activate);
  }
}
}  // namespace linear

template<bool StripedW2=false,int Cols=1,bool Packed=false>
inline hipError_t ExpertDecodeGrouped(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                                      const float* x, float* y, bool down, bool activate, hipStream_t stream) {
  using namespace linear;
  if (!table || !tiles || !perm || slots<kTop || slots>32*kTop || slots%kTop || !x || !y || (down && (activate || Packed)))
    return hipErrorInvalidValue;
  auto launch=[&]<int Max>() {
    const int groups=Max==4 ? (slots+3)/4 : std::max(1,slots/5);
    const dim3 grid((down ? 768 : 4096)/(kWaves*Cols),groups);
    if (down) {
      // sparse_decode.h owns the packed layout.
      if constexpr (!Packed)
        GroupedDecodeKernel<4096,768,StripedW2,Max,Cols><<<grid,kNemoThreads,0,stream>>>(table,tiles,perm,x,y,false,slots);
    } else GroupedDecodeKernel<768,4096,false,Max,Cols,Packed><<<grid,kNemoThreads,0,stream>>>(table,tiles,perm,x,y,activate,slots);
    return hipGetLastError();
  };
  auto status=launch.template operator()<4>();
  if (status!=hipSuccess) return status;
  if (slots<=8*kTop) return launch.template operator()<8>();
  // With two columns, cap the accumulators so register pressure stays spill-free on gfx1151.
  if constexpr (Cols==1) {
    if (slots>16*kTop) return launch.template operator()<32>();
  }
  return launch.template operator()<16>();
}

// Launch only the bit-exact back-queue (span > 4) W1 kernel when a fused front kernel
// already handled span <= 4 tiles with its smaller four-route register budget.
inline hipError_t LaunchGroupedW1Wide(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                                      const float* x, float* y, hipStream_t stream) {
  using namespace linear;
  if (!table || !tiles || !perm || slots<kTop || slots>32*kTop || slots%kTop || !x || !y)
    return hipErrorInvalidValue;
  const int wide=slots/5;
  if (!wide) return hipSuccess;
  const dim3 grid(4096/(kWaves*2),wide);
  if (slots<=8*kTop)
    GroupedDecodeKernel<768,4096,false,8,2,true><<<grid,kNemoThreads,0,stream>>>(table,tiles,perm,x,y,true,slots);
  else
    GroupedDecodeKernel<768,4096,false,16,2,true><<<grid,kNemoThreads,0,stream>>>(table,tiles,perm,x,y,true,slots);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels
