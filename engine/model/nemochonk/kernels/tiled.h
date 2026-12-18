// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefill.h"
#include <type_traits>

namespace crucible::nemochonk::kernels {
namespace linear {
// Pad each K strip to rotate successive 16-byte loads through LDS banks.
// A wave owns 16 output columns across all M rows. The whole block reads
// each A and B element once, including the long-stride K=4096 projection.
constexpr int kStrip = 64, kPitch = kStrip+8;
struct alignas(16) Strip { short value[kPitch]; };

__device__ __forceinline__ Short16 Fragment(const Strip& row, int j) {
  Short16 v;
  __builtin_memcpy(&v,row.value+j,sizeof(v));
  return v;
}

__device__ __forceinline__ void ExpandBlock(short* dst, const uint8_t* src, unsigned e) {
  const float scale = format::Scale(e);
  U32x4 packed;
  __builtin_memcpy(&packed,src,sizeof(packed));
#pragma unroll
  for (int j=0;j<4;++j) {
    NemoHalf8 v = Unpack(packed[j]);
#pragma unroll
    for (int i=0;i<8;++i) {
      // E2M1 times an exact power of two fits BF16 with no rounding,
      // including 2^-128. Keep only the high half of the IEEE product.
      dst[8*j+i] = short(__float_as_uint(float(v[i])*scale)>>16);
    }
  }
}

__device__ __forceinline__ void ExpandPairs(short* dst, const uint8_t* src, unsigned e) {
  const format::BfTable table(e);
  U32x4 packed;
  __builtin_memcpy(&packed,src,sizeof(packed));
#pragma unroll
  for (int j=0;j<4;++j) {
    unsigned decoded[4];
    table.Unpack(packed[j],decoded);
    __builtin_memcpy(dst+8*j,decoded,sizeof(decoded));
  }
}

template<int M,int K,bool Paired,bool Striped,class Input>
__device__ __forceinline__ void TiledBody(ExpertTable table, const Tile tile, const int* perm,
                                          const Input* x, float* y, bool activate,
                                          Strip* lhs, Strip* rhs,int slots) {
  constexpr int N = K==768 ? 4096 : 768;
  constexpr int aLoad = M*kStrip/kNemoThreads;
  const int t=threadIdx.x, lane=t&31, first=blockIdx.x*64;
  const int row=t*aLoad/kStrip, kx=t*aLoad%kStrip, kw=(t&1)*32;
  const int index=(K==768 ? 0 : 2*kExperts) + tile.expert;
  const int base=(first+t/2)*K+kw;
  const uint8_t* weight=table[index];
  const uint8_t* scales=table[index+kExperts]+base/32;
  const Input* src[M/8];
#pragma unroll
  for (int i=0;i<(Paired ? M/8 : 1);++i) {
    int r=Paired ? t/16+8*i : row;
    const int grouped=tile.first+(r<tile.span ? r : 0);
    if constexpr (std::is_same_v<Input,uint16_t>) {
      static_assert(Paired && K==4096);
      src[i]=x+grouped*kStrip+(t&15)*4;
    } else {
      const int slot=perm[grouped];
      src[i]=x+size_t(K==768 ? slot/kTop : slot)*K+(Paired ? (t&15)*4 : kx);
    }
  }
  const int col=(t/32)*16+(lane&15);
  Float8 acc[M/16] = {};
#pragma unroll 1
  for (int j=0;j<K;j+=kStrip) {
    if (j) __syncthreads();
    if constexpr (Paired) {
      // Each half-wave reads one contiguous 64-element input strip.
#pragma unroll
      for (int i=0;i<M/8;++i) {
        // PrepareInput already produced BF16 values. Move pairs directly
        // to LDS without repeating the conversion for each output tile.
        const Input* z=src[i]+j*(std::is_same_v<Input,uint16_t> ? slots : 1);
        auto* dst=lhs[t/16+i*8].value+(t&15)*4;
        if constexpr (std::is_same_v<Input,uint16_t>) {
          __builtin_memcpy(dst,z,4*sizeof(uint16_t));
          continue;
        }
#pragma unroll
        for (int d=0;d<4;d+=2) {
          unsigned pair=__builtin_amdgcn_perm(__float_as_uint(z[d+1]),__float_as_uint(z[d]),0x07060302u);
          __builtin_memcpy(dst+d,&pair,sizeof(pair));
        }
      }
      unsigned offset=(base+j)/2;
      if constexpr (Striped) offset=W2Offset(offset);
      ExpandPairs(rhs[t/2].value+kw,weight+offset,scales[j/32]);
    } else {
#pragma unroll
      for (int i=0;i<aLoad;++i) lhs[row].value[kx+i]=short(format::Bfloat(src[0][j+i]));
      ExpandBlock(rhs[t/2].value+kw,weight+(base+j)/2,scales[j/32]);
    }
    __syncthreads();
#pragma unroll
    for (int l=0;l<kStrip;l+=16) {
      const Short16 b=Fragment(rhs[col],l);
#pragma unroll
      for (int m=0;m<M/16;++m) {
        const Short16 a=Fragment(lhs[m*16+(lane&15)],l);
        acc[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,acc[m]);
      }
    }
  }
#pragma unroll
  for (int m=0;m<M/16;++m) {
#pragma unroll
    for (int i=0;i<8;++i) {
      int r=m*16+2*i+(lane>>4);
      if (r>=tile.span) continue;
      const float v=acc[m][i];
      y[size_t(perm[tile.first+r])*N+first+col]=activate ? format::ClampedSquare(format::Expand(format::Bfloat(v))) : v;
    }
  }
}

template<int K,bool Paired=false,bool Striped=false,class Input>
__global__ void __launch_bounds__(kNemoThreads) TiledKernel(
    ExpertTable table, const Tile* tasks, const int* perm, const Input* x, float* y, bool activate,int slots) {
  const Tile tile = tasks[blockIdx.y];
  if (!tile.span) return;
  if (tile.expert==kExperts) {
    constexpr int n=K==768 ? 4096 : 768;
    for (int i=threadIdx.x;i<tile.span*64;i+=kNemoThreads)
      y[size_t(perm[tile.first+i/64])*n+blockIdx.x*64+i%64]=0;
    return;
  }
  __shared__ Strip lhs[64],rhs[64];
  if (tile.span<=16) TiledBody<16,K,Paired,Striped>(table,tile,perm,x,y,activate,lhs,rhs,slots);
  else if (tile.span<=32) TiledBody<32,K,Paired,Striped>(table,tile,perm,x,y,activate,lhs,rhs,slots);
  // The unpaired load width must divide a strip. A 48-row tile needs
  // 24 values per thread, which would cross the 64-value boundary.
  else if (Paired && tile.span<=48) TiledBody<48,K,Paired,Striped>(table,tile,perm,x,y,activate,lhs,rhs,slots);
  else TiledBody<64,K,Paired,Striped>(table,tile,perm,x,y,activate,lhs,rhs,slots);
}
struct DenseBf {
  const uint16_t* w;
  __device__ __forceinline__ Short16 operator()(size_t offset) const {
    Short16 b;
    __builtin_memcpy(&b,w+offset,sizeof(b));
    return b;
  }
};

// A 2x2 wave grid shares the input rows and dense weights. Both operands
// use the same padded stride. Bounds checks affect only the fringe tiles.
template<class Weight,bool Round=false>
__global__ void __launch_bounds__(kNemoThreads) DenseLdsKernel(
    Weight weight, const float* x, float* y, int rows, int n, int k, int stride) {
  __shared__ Strip lhs[64],rhs[64];
  const int t=threadIdx.x, lane=t&31;
  const int block_row=blockIdx.y*64, block_col=blockIdx.x*64;
  const int first=(t/64)*32, col=((t/32)&1)*32+(lane&15);
  const int src_row=min(block_row+t/2,rows-1), src_col=min(block_col+t/2,n-1);
  Float8 sums[2][2]={};
#pragma unroll 1
  for (int j=0;j<k;j+=32) {
    const int start=(t&1)*16;
    const Short16 a=ReadBf(x+size_t(src_row)*k+j+start);
    const Short16 b=weight(size_t(src_col)*k+j+start);
    if (j) __syncthreads();
    __builtin_memcpy(lhs[t/2].value+start,&a,sizeof(a));
    __builtin_memcpy(rhs[t/2].value+start,&b,sizeof(b));
    __syncthreads();
#pragma unroll
    for (int l=0;l<32;l+=16) {
#pragma unroll
      for (int i=0;i<2;++i) {
        const Short16 u=Fragment(lhs[first+16*i+(lane&15)],l);
#pragma unroll
        for (int h=0;h<2;++h) {
          const Short16 v=Fragment(rhs[col+16*h],l);
          sums[i][h]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(u,v,sums[i][h]);
        }
      }
    }
  }
#pragma unroll
  for (int i=0;i<16;++i) {
    int row=block_row+first+2*i+(lane>>4);
    if (row>=rows) continue;
#pragma unroll
    for (int h=0;h<2;++h) {
      const int dst=block_col+col+16*h;
      const float z=sums[i/8][h][i%8];
      if (dst<n) y[size_t(row)*stride+dst]=Round ? format::Expand(format::Bfloat(z)) : z;
    }
  }
}
}  // namespace linear

inline hipError_t DensePrefillLds(const uint16_t* w, const float* x, float* y, int rows,
                                 int n, int k, int stride, hipStream_t stream) {
  if (!w || !x || !y || !linear::DenseShape(rows,n,k,stride)) return hipErrorInvalidValue;
  linear::DenseLdsKernel<<<dim3((n+63)/64,(rows+63)/64),linear::kNemoThreads,0,stream>>>(linear::DenseBf{w},x,y,rows,n,k,stride);
  return hipGetLastError();
}

template<bool Paired,bool StripedW2=false>
inline hipError_t LaunchTiles(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                                   const float* x, float* y, bool down, bool activate, hipStream_t stream) {
  const int bound=TileBound(slots);
  if (!table || !tiles || !perm || !bound || slots%linear::kTop || !x || !y || (down && activate))
    return hipErrorInvalidValue;
  const dim3 grid((down ? 768 : 4096)/64,bound);
  if (down) linear::TiledKernel<4096,Paired,StripedW2><<<grid,linear::kNemoThreads,0,stream>>>(table,tiles,perm,x,y,false,slots);
  else linear::TiledKernel<768,Paired><<<grid,linear::kNemoThreads,0,stream>>>(table,tiles,perm,x,y,activate,slots);
  return hipGetLastError();
}
inline hipError_t ExpertPrefillLds(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                                     const float* x, float* y, bool down, bool activate, hipStream_t stream) {
  return LaunchTiles<false>(table,tiles,perm,slots,x,y,down,activate,stream);
}

inline hipError_t ExpertPrefillPacked(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                                     const float* x, float* y, bool down, bool activate, hipStream_t stream) {
  return LaunchTiles<true>(table,tiles,perm,slots,x,y,down,activate,stream);
}

// Balanced top-10 batches through 16 rows favor decode over grouping.
// Larger groups benefit from coalescing W across up to 64 routes.
inline hipError_t ExpertProject(ExpertTable table, const int* ids, int rows, const float* x,
                                float* y, bool down, bool activate, bool exact,
                                RouteScratch scratch, hipStream_t stream) {
  if (exact || rows<=16) return ExpertDecode(table,ids,rows,x,y,down,activate,stream);
  if (rows>4096 || !x || !y || !table || (down && activate)) return hipErrorInvalidValue;
  const int slots = rows*linear::kTop;
  hipError_t err = GroupRoutes(ids,slots,scratch.tiles,scratch.perm,scratch.ordinal,stream);
  if (err!=hipSuccess) return err;
  return ExpertPrefillLds(table,scratch.tiles,scratch.perm,slots,x,y,down,activate,stream);
}
}  // namespace crucible::nemochonk::kernels
