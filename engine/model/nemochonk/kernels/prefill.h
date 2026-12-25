// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode.h"

namespace crucible::nemochonk::kernels {
// span coalesces up to four consecutive tiles of the same expert. Only
// the first descriptor of a coalesced group carries a nonzero span.
struct Tile { int expert, first, count, span; };

// Each active expert can leave at most Rows-1 entries unused in its last tile.
template<int Rows=16>
constexpr int TileBound(int slots) {
  static_assert(Rows==16 || Rows==128);
#if defined(NEMOCHONK_PREFILL_16K)
  if (slots<1 || slots>163840) return 0;
#elif defined(NEMOCHONK_WIDE_PREFILL)
  if (slots<1 || slots>81920) return 0;
#else
  if (slots<1 || slots>40960) return 0;
#endif
  // The extra bucket holds padding, including IDs that changed during replay.
  return (slots + (Rows-1)*(slots<513 ? slots : 513))/Rows;
}

namespace linear {
// One workgroup, following the device grouping strategy in gpu_expert_groups.h.
// The permutation can change, but each slot writes directly to its original row.
template<bool Decode=false,int Rows=16>
static __global__ void __launch_bounds__(512) GroupKernel(
    const int* ids, int slots, int bound, Tile* tasks, int* perm, int* ordinal) {
  __shared__ int count[kExperts+1], start[kExperts+1], next, groups, wide;
  const int t = threadIdx.x;
  count[t] = 0;
  if constexpr (Decode) {
    if (t<slots) tasks[t]={};
    if (!t) wide=0;
  }
  if (!t) next = groups = count[kExperts] = 0;
  __syncthreads();
  for (int i=t;i<slots;i+=kExperts) {
    int id = unsigned(ids[i])<kExperts ? ids[i] : kExperts;
    ordinal[i] = atomicAdd(count+id,1);
  }
  __syncthreads();
  for (int id=t;id<=kExperts;id+=kExperts) {
    const int size = count[id];
    if (!size) continue;
    int pos = start[id] = atomicAdd(&next,size);
    if constexpr (Decode) {
      // Pack the two queues from opposite ends. Each wide task costs at
      // least five routes, so its launch needs at most slots/5 blocks in Y.
      int task = size>4 ? slots-1-atomicAdd(&wide,1) : atomicAdd(&groups,1);
      tasks[task]={id,pos,size,size};
    } else {
      // Packed W1 and W2 reuse the same 128-row panel. The smaller
      // reference kernels still combine up to four 16-row tiles.
      constexpr int span=Rows==16 ? 64 : Rows;
      int task = atomicAdd(&groups,(size+Rows-1)/Rows);
      for (int j=0;j<size;j+=Rows)
        tasks[task++] = {id,pos+j,min(size-j,Rows),j%span ? 0 : min(size-j,span)};
    }
  }
  __syncthreads();
  if constexpr (!Decode) for (int i=groups+t;i<bound;i+=kExperts) tasks[i] = {};
  for (int i=t;i<slots;i+=kExperts) {
    int id = unsigned(ids[i])<kExperts ? ids[i] : kExperts;
    perm[start[id]+ordinal[i]] = i;
  }
}

__device__ __forceinline__ Short16 ReadBf(const float* x) {
  Short16 a;
#pragma unroll
  for (int i=0;i<16;++i) a[i] = short(format::Bfloat(x[i]));
  return a;
}

__device__ __forceinline__ Half16 Unpack16(const uint8_t* p) {
  unsigned pair[2];
  __builtin_memcpy(pair,p,8);
  NemoHalf8 a = Unpack(pair[0]), b = Unpack(pair[1]);
  return __builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
}

// Fall back within the wave if a block needs the wider BF16 exponent range.
// E2M1 magnitudes run from 1/2 to 6. The inclusive safe half range for the
// scale is 2^-23 to 2^13. In particular, real W1 scales reach 2^-49.
__device__ __forceinline__ Float8 ExpertMma(Short16 a, Half16 unpacked, unsigned e, Float8 acc) {
  Half16 x;
  bool wide = e<104 || e>140;
#pragma unroll
  for (int i=0;i<16;++i) {
    float v = format::Expand(a[i]);
    x[i] = _Float16(v);
    wide |= float(x[i]) != v;
  }
  if (__any(wide)) {
    Short16 b;
#pragma unroll
    for (int i=0;i<16;++i) b[i] = short(format::Bfloat(float(unpacked[i])*format::Scale(e)));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,acc);
  }
  const Half16 b = unpacked * _Float16(format::Scale(e));
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x,b,acc);
}

// Each wave owns a 16 x 32 tile. The two half waves need replicated input
// fragments. Fragment row 2*i+half differs from the row used to load A.
template<int K,int N>
__global__ void __launch_bounds__(kNemoThreads) ExpertTiles(
    ExpertTable table, const Tile* tasks, const int* perm, const float* x, float* y, bool activate) {
  const Tile tile = tasks[blockIdx.y];
  if (!tile.count) return;
  if (tile.expert==kExperts) {
    for (int i=threadIdx.x;i<tile.count*128;i+=kNemoThreads)
      y[size_t(perm[tile.first+i/128])*N+blockIdx.x*128+i%128]=0;
    return;
  }
  const int lane = threadIdx.x & 31, r = lane & 15;
  const int col = (blockIdx.x*kWaves + (threadIdx.x>>5))*32 + r;
  const int slot = perm[tile.first + (r<tile.count ? r : 0)];
  const float* src = x + size_t(K==768 ? slot/kTop : slot)*K;
  const int index = (K==768 ? 0 : 2*kExperts) + tile.expert;
  const auto* weight = table[index];
  const auto* scale = table[index+kExperts];
  Float8 acc[2] = {};
#pragma unroll 1
  for (int j=0;j<K;j+=16) {
    Short16 a = ReadBf(src+j);
#pragma unroll
    for (int b=0;b<2;++b) {
      const int offset = (col+b*16)*K+j;
      const Half16 u = Unpack16(weight+offset/2);
      acc[b] = ExpertMma(a,u,scale[offset/32],acc[b]);
    }
  }
#pragma unroll
  for (int i=0;i<8;++i) {
    int row = i*2 + (lane>>4);
    if (row >= tile.count) continue;
    float* out = y + size_t(perm[tile.first+row])*N+col;
#pragma unroll
    for (int b=0;b<2;++b) {
      const float v = acc[b][i];
      out[b*16] = activate ? format::ClampedSquare(format::Expand(format::Bfloat(v))) : v;
    }
  }
}

static __global__ void __launch_bounds__(kNemoThreads) DenseTiles(
    const uint16_t* w, const float* x, float* y, int rows, int n, int k, int stride) {
  const int lane = threadIdx.x & 31, r = lane & 15;
  const int row = blockIdx.y*16, col = (blockIdx.x*kWaves + (threadIdx.x>>5))*32 + r;
  const float* src = x + size_t(min(row+r,rows-1))*k;
  Float8 acc[2] = {};
#pragma unroll 2
  for (int j=0;j<k;j+=16) {
    Short16 a = ReadBf(src+j);
#pragma unroll
    for (int b=0;b<2;++b) {
      Short16 v;
      __builtin_memcpy(&v,w+size_t(min(col+b*16,n-1))*k+j,sizeof(v));
      acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,v,acc[b]);
    }
  }
#pragma unroll
  for (int i=0;i<8;++i) {
    int dst = row + i*2 + (lane>>4);
    if (dst >= rows) continue;
#pragma unroll
    for (int b=0;b<2;++b) if (col+b*16<n) y[size_t(dst)*stride+col+b*16] = acc[b][i];
  }
}
}  // namespace linear

namespace linear {
template<class T, class U>
inline bool Overlap(const T* a, size_t n, const U* b, size_t m) {
  uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x<=y ? y-x < sizeof(T)*n : x-y < sizeof(U)*m;
}
}  // namespace linear

// Reuse the same tile plan for W1 and W2. Allocate TileBound<Rows>(slots) descriptors
// and two int[slots] arrays. The final projection writes zeros for padding IDs.
template<bool Decode=false,int Rows=16>
inline hipError_t GroupRoutes(const int* ids, int slots, Tile* tiles, int* perm, int* ordinal,
                              hipStream_t stream) {
  static_assert(!Decode || Rows==16);
  const int bound = TileBound<Rows>(slots);
  using linear::Overlap;
  if (!ids || !bound || !tiles || !perm || !ordinal) return hipErrorInvalidValue;
  // The scatter reads both ids and ordinal after the first pass. Any overlap
  // here can silently redirect a route before another thread consumes it.
  if (Overlap(ids,slots,perm,slots) || Overlap(ids,slots,ordinal,slots) || Overlap(perm,slots,ordinal,slots) ||
      Overlap(ids,slots,tiles,bound) || Overlap(perm,slots,tiles,bound) || Overlap(ordinal,slots,tiles,bound))
    return hipErrorInvalidValue;
  if (Decode && slots>320) return hipErrorInvalidValue;
  linear::GroupKernel<Decode,Rows><<<1,512,0,stream>>>(ids,slots,bound,tiles,perm,ordinal);
  return hipGetLastError();
}

inline hipError_t ExpertPrefill(ExpertTable table, const Tile* tiles, const int* perm, int slots,
                               const float* x, float* y, bool down, bool activate, hipStream_t stream) {
  using namespace linear;
  if (!table || !tiles || !perm || !TileBound(slots) || slots%linear::kTop || !x || !y || (down && activate))
    return hipErrorInvalidValue;
  const dim3 grid((down ? 768 : 4096)/(32*kWaves),TileBound(slots));
  if (down) ExpertTiles<4096,768><<<grid,kNemoThreads,0,stream>>>(table,tiles,perm,x,y,false);
  else ExpertTiles<768,4096><<<grid,kNemoThreads,0,stream>>>(table,tiles,perm,x,y,activate);
  return hipGetLastError();
}

inline hipError_t DensePrefill(const uint16_t* w, const float* x, float* y, int rows,
                               int n, int k, int stride, hipStream_t stream) {
  using namespace linear;
  if (!w || !x || !y || !DenseShape(rows,n,k,stride)) return hipErrorInvalidValue;
  DenseTiles<<<dim3((n+127)/128,(rows+15)/16),kNemoThreads,0,stream>>>(w,x,y,rows,n,k,stride);
  return hipGetLastError();
}
struct RouteScratch {
  Tile* tiles;
  int* perm;
  int* ordinal;
};

// Pass the engine's exact flag. WMMA and the wave tree have different
// accumulation orders. Even a one-bit discrepancy can cross a routing tie.
inline hipError_t DenseProject(const uint16_t* w, const float* x, float* y, int rows,
                               int n, int k, int stride, bool exact, hipStream_t stream) {
  if (exact || rows<=8) return DenseDecode(w,x,y,rows,n,k,stride,stream);
  return DensePrefill(w,x,y,rows,n,k,stride,stream);
}

}  // namespace crucible::nemochonk::kernels
