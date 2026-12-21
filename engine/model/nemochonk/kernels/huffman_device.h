// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "decode.h"
#include "huffman_wave.h"
#include <type_traits>

namespace crucible::nemochonk::kernels::huffman {
using crucible::LoadB128;
using crucible::StreamRsrc;
constexpr unsigned kNemoThreads = 256;
constexpr unsigned kWaves = kNemoThreads / kLanes;
constexpr int kCold = 6;  // slc dlc for weight and row reads, not for the reused x and table.

__device__ __forceinline__ float Dot2(float acc, uint32_t pair, const float* x) {
  acc = fmaf(__uint_as_float(pair << 16), x[0], acc);
  return fmaf(__uint_as_float(pair & 0xffff0000u), x[1], acc);
}

// Each lane uses four independent chains of 24 FP32 FMAs. Never change the
// weight order between the two paths, including the native row fallback.
__device__ __forceinline__ float Reduce(const float (&a)[kStreams]) {
  float sum = (a[0] + a[1]) + (a[2] + a[3]);
#pragma unroll
  for (int step = 1; step < 32; step *= 2) sum += __shfl_xor(sum, step, 32);
  return sum;
}

__device__ __forceinline__ float NativeRow(__amdgpu_buffer_rsrc_t data, unsigned base,
                                           const float* x, unsigned lane) {
  float a[kStreams]{};
#pragma unroll
  for (unsigned t = 0; t < kSlices; ++t) {
#pragma unroll
    for (unsigned g = 0; g < kStreams; ++g) {
      const unsigned col = ((g * kSlices + t) * kLanes + lane) * 8;
      const auto w = LoadB128<kCold>(data, base + col * 2, 0);
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) a[g] = Dot2(a[g], w[i], x + col + 2 * i);
    }
  }
  return Reduce(a);
}

// Scan two 16-bit lengths per lane. The maximum sum is 32 * (128 + 31),
// so no carry can reach the upper half. Each scan yields two bit offsets.
__device__ __forceinline__ uint32_t Exclusive(uint32_t lengths, unsigned lane) {
  // DPP row_shr zero-fills at the left edge of each 16-lane row.
  // Broadcast the lower row's total to carry it into the upper row.
  uint32_t v = lengths;
  v += __builtin_amdgcn_mov_dpp(int(v), 0x111, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x112, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x114, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x118, 0xf, 0xf, true);
  const uint32_t carry = __builtin_amdgcn_readlane(v, 15);
  return v - lengths + (lane >= 16 ? carry : 0);
}

// Use the original dense lane order for K=768 and K=1536. Each stream
// encodes 768 consecutive elements. K=4 is a separate four-tap control.
template<unsigned K, unsigned Batch>
__device__ __forceinline__ void ShortRows(__amdgpu_buffer_rsrc_t data, crucible::U32x4 start,
    const uint32_t* lut, unsigned escape_bits, Window (&streams)[4],
    const float* x, float* out, unsigned stride, unsigned lane) {
  const bool raw=start[0]==start[1];
  float acc[Batch]{};
  // Fully unrolled K=1536 at R=4 spills the live input vectors.
  constexpr int unroll = Batch==1 || K==768 ? 3 : 1;
#pragma unroll
  for (unsigned g=0;g<4;++g) {
#pragma clang loop unroll_count(unroll)
    for (unsigned t=0;t<3;++t) {
      const unsigned col=((g*3+t)*32+lane)*8;
      crucible::U32x4 v;
      if (raw) v=LoadB128<kCold>(data,start[0]*4+col*2,0);
      else v=LoadB128<kCold>(data,start[0]*4-kCols+((2*t+g/2)*32+lane)*16,0);
#pragma unroll
      for (unsigned i=0;i<4;++i) {
        const auto pair=raw ? v[i] : streams[g].Next(lut,escape_bits,v[(g%2)*2+i/2],i%2);
#pragma unroll
        for (unsigned r=0;r<Batch;++r) acc[r]=Dot2(acc[r],pair,x+r*K+(col+2*i)%K);
        if constexpr (K==4) {
          if (i&1) { out[(col+2*i)/4]=acc[0]; acc[0]=0; }
        }
      }
    }
    if constexpr (K!=4) {
      if (((g+1)*768)%K==0) {
        // DenseKernel uses one chain across all K/256 slices, then
        // shfl_down at 16,8,4,2,1. Never split the two halves of K=1536.
#pragma unroll
        for (unsigned r=0;r<Batch;++r) {
          const float sum=linear::Sum(acc[r]);
          if (!lane) out[r*stride+g*768/K]=sum;
          acc[r]=0;
        }
      }
    }
  }
}

template<unsigned K=kCols,unsigned Batch=1,class Output=float>
__global__ __launch_bounds__(kNemoThreads) void HuffmanGemv(const uint32_t* words, unsigned word_bytes,
                                                         const Row* index, const crucible::U32x4* table,
                                                         unsigned escape_bits, const float* x,
                                                         Output* out, unsigned rows) {
  constexpr bool expand=std::is_same_v<Output,uint16_t>;
  static_assert(!expand || (K==kCols && Batch==1));
  __shared__ uint32_t lut[kTableSize];
  static_assert(kTableSize == kNemoThreads * 4);
  const auto entry = table[threadIdx.x];
  const unsigned row = blockIdx.x * kWaves + threadIdx.x / kLanes;
  const unsigned lane = threadIdx.x % kLanes;
  const auto data = StreamRsrc(words, word_bytes);
  const auto headers = StreamRsrc(reinterpret_cast<const uint32_t*>(index), rows * sizeof(Row));
  // Keep all waves active through the barrier. Tail waves prefetch row zero.
  const unsigned header = (row < rows ? row : 0) * sizeof(Row);
  const auto start = LoadB128<kCold>(headers, header, 0);
  const auto lengths = __builtin_amdgcn_raw_buffer_load_b32(headers, header + 16 + lane * 4, 0, kCold);
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) lut[4 * threadIdx.x + i] = entry[i];
  // A local-only fence lets header reads stay in flight during LUT staging.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
  if (row >= rows) return;
  static_assert(K==kCols || K==768 || K==1536 || (K==4 && Batch==1));
  constexpr unsigned per_group=kCols/K;
  const unsigned stride=rows*per_group;
  if constexpr (Batch==4) {
    x+=blockIdx.y*Batch*K;
    out+=blockIdx.y*Batch*stride;
  }
  if (start[0] == start[1]) {
    if constexpr (expand) {
      for (unsigned col=lane*8;col<kCols;col+=kLanes*8) {
        const auto raw=LoadB128<kCold>(data,start[0]*4+col*2,0);
        __builtin_memcpy(out+row*kCols+col,&raw,sizeof(raw));
      }
    } else if constexpr (K==kCols) {
#pragma unroll 1
      for (unsigned r=0;r<Batch;++r) {
        const float sum=NativeRow(data,start[0]*4,x+r*K,lane);
        if (!lane) out[r*rows+row]=sum;
      }
    } else {
      Window unused[4]{};
      ShortRows<K,Batch>(data,start,lut,escape_bits,unused,x,out+row*per_group,stride,lane);
    }
    return;
  }

  const unsigned even = Exclusive(lengths & 0x00ff00ff, lane);
  const unsigned odd = Exclusive((lengths >> 8) & 0x00ff00ff, lane);
  Window streams[kStreams];
#pragma unroll
  for (unsigned g = 0; g < kStreams; ++g) {
    const unsigned bit = ((g % 2 ? odd : even) >> (g / 2 * 16)) & 65535;
    streams[g] = __builtin_bit_cast(Window, LoadB128<kCold>(data, (start[g] + bit / 32) * 4, 0));
    streams[g].Advance(bit & 31);
  }

  if constexpr (K!=kCols) {
    ShortRows<K,Batch>(data,start,lut,escape_bits,streams,x,out+row*per_group,stride,lane);
    return;
  }
  float a[Batch][kStreams]{};
  const unsigned low_base = start[0] * 4 - kCols;
  // Unrolling all three slices exhausts the register file at R=3..4.
  constexpr int unroll = Batch==1 ? 3 : 1;
#pragma clang loop unroll_count(unroll)
  for (unsigned t = 0; t < kSlices; ++t) {
    crucible::U32x4 low[2];
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      low[j] = LoadB128<kCold>(data, low_base + ((2 * t + j) * kLanes + lane) * 16, 0);
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
      for (unsigned g = 0; g < kStreams; ++g) {
        const unsigned col = ((g * kSlices + t) * kLanes + lane) * 8 + i * 2;
        const uint32_t bytes = low[g / 2][(g % 2) * 2 + i / 2];
        const auto pair = streams[g].Next(lut, escape_bits, bytes, i % 2);
        if constexpr (expand) {
          __builtin_memcpy(out+row*kCols+col,&pair,sizeof(pair));
        } else {
#pragma unroll
          for (unsigned r=0;r<Batch;++r) a[r][g]=Dot2(a[r][g],pair,x+r*K+col);
        }
      }
    }
  }
  if constexpr (!expand) {
#pragma unroll
    for (unsigned r=0;r<Batch;++r) {
      const float sum=Reduce(a[r]);
      if (!lane) out[r*rows+row]=sum;
    }
  }
}

// Each index row describes 3072 values, or 1, 2 or 4 logical rows.
// All pointers are device addresses. Row starts count words, not bytes.
struct View {
  const uint32_t* words;
  const Row* index;
  const uint32_t* table;
  unsigned word_count;
  unsigned rows;
  unsigned escape_bits;
};

// Expand whole 3072-value groups. Offsets are absolute, so the word
// payload stays at its original base, even for a subrange.
inline hipError_t ExpandRows(View view,unsigned first,unsigned count,uint16_t* dst,hipStream_t stream) {
  if (!count || first>=view.rows || count>view.rows-first || view.rows>kMaxRows ||
      !view.words || !view.index || !view.table || !dst) return hipErrorInvalidValue;
  const unsigned blocks=(count+kWaves-1)/kWaves;
  HuffmanGemv<kCols,1,uint16_t><<<blocks,kNemoThreads,0,stream>>>(view.words,view.word_count*4,view.index+first,
      reinterpret_cast<const crucible::U32x4*>(view.table),view.escape_bits,nullptr,dst,count);
  return hipGetLastError();
}

template<unsigned R, unsigned K>
inline void Launch(View view,const float* x,float* y,hipStream_t stream) {
  const unsigned blocks=(view.rows+kWaves-1)/kWaves;
  constexpr unsigned groups=R==8 ? 2 : 1;
  HuffmanGemv<K,R/groups><<<dim3(blocks,groups),kNemoThreads,0,stream>>>(view.words,view.word_count*4,view.index,
      reinterpret_cast<const crucible::U32x4*>(view.table),view.escape_bits,x,y,view.rows);
}

// FP32 x[R,K] and y[R,view.rows*3072/K]. Like DenseDecode, use two
// groups of four for R=8 to limit live accumulators per lane.
template<unsigned K=kCols>
inline hipError_t Project(View view,const float* x,float* y,int rows,hipStream_t stream) {
  if (!view.rows || view.rows>kMaxRows || !view.words || !view.index || !view.table || !x || !y)
    return hipErrorInvalidValue;
  if (rows>4 && rows<8) {
    Launch<4,K>(view,x,y,stream);
    const auto status=hipGetLastError();
    if (status!=hipSuccess) return status;
    rows-=4;
    x+=4*K;
    y+=4*view.rows*(kCols/K);
  }
  switch (rows) {
    case 1: Launch<1,K>(view,x,y,stream); break;
    case 2: Launch<2,K>(view,x,y,stream); break;
    case 3: Launch<3,K>(view,x,y,stream); break;
    case 4: Launch<4,K>(view,x,y,stream); break;
    case 8: Launch<8,K>(view,x,y,stream); break;
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
}

// Expansion restores the original row-major matrix. Exact prefill must use
// DenseDecode, not the WMMA panel, even when the batch is tile-aligned.
inline hipError_t ProjectExact(View view,const float* x,float* y,int rows,int n,int k,
                               uint16_t* scratch,size_t capacity,hipStream_t stream) {
  if (!x || !y || !linear::DenseShape(rows,n,k,n) || (k!=kCols && k!=1536 && k!=768) ||
      size_t(n)*k!=size_t(view.rows)*kCols) return hipErrorInvalidValue;
  if (rows<=8) {
    if (k==768) return Project<768>(view,x,y,rows,stream);
    if (k==1536) return Project<1536>(view,x,y,rows,stream);
    return Project(view,x,y,rows,stream);
  }
  if (!scratch || capacity<size_t(n)*k) return hipErrorInvalidValue;
  const auto status=ExpandRows(view,0,view.rows,scratch,stream);
  if (status!=hipSuccess) return status;
  return DenseDecode(scratch,x,y,rows,n,k,n,stream);
}
}  // namespace crucible::nemochonk::kernels::huffman
