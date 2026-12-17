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
template<unsigned K>
__device__ __forceinline__ void ShortRows(__amdgpu_buffer_rsrc_t data, crucible::U32x4 start,
    const uint32_t* lut, unsigned escape_bits, Window (&streams)[4],
    const float* x, float* out, unsigned lane) {
  const bool raw=start[0]==start[1];
  float acc=0;
#pragma unroll
  for (unsigned g=0;g<4;++g) {
#pragma unroll
    for (unsigned t=0;t<3;++t) {
      const unsigned col=((g*3+t)*32+lane)*8;
      crucible::U32x4 v;
      if (raw) v=LoadB128<kCold>(data,start[0]*4+col*2,0);
      else v=LoadB128<kCold>(data,start[0]*4-kCols+((2*t+g/2)*32+lane)*16,0);
#pragma unroll
      for (unsigned i=0;i<4;++i) {
        const auto pair=raw ? v[i] : streams[g].Next(lut,escape_bits,v[(g%2)*2+i/2],i%2);
        acc=Dot2(acc,pair,x+(col+2*i)%K);
        if constexpr (K==4) {
          if (i&1) { out[(col+2*i)/4]=acc; acc=0; }
        }
      }
    }
    if constexpr (K!=4) {
      if (((g+1)*768)%K==0) {
        acc=crucible::nemochonk::kernels::linear::Sum(acc);
        if (!lane) out[g*768/K]=acc;
        acc=0;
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
  static_assert(K==kCols || ((K==4 || K==768 || K==1536) && Batch==1));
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
      ShortRows<K>(data,start,lut,escape_bits,unused,x,out+row*(kCols/K),lane);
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
    ShortRows<K>(data,start,lut,escape_bits,streams,x,out+row*(kCols/K),lane);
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

// For 3072-column projections. Copy the three arrays from Pack once.
// All pointers are device addresses. Row starts count words, not bytes.
struct View {
  const uint32_t* words;
  const Row* index;
  const uint32_t* table;
  unsigned word_count;
  unsigned rows;
  unsigned escape_bits;
};

// Expand only the output rows needed by the next WMMA launch. Row
// offsets are absolute, so the word payload stays at its original base.
inline hipError_t ExpandRows(View view,unsigned first,unsigned count,uint16_t* dst,hipStream_t stream) {
  if (!count || first>=view.rows || count>view.rows-first) return hipErrorInvalidValue;
  const unsigned blocks=(count+kWaves-1)/kWaves;
  HuffmanGemv<kCols,1,uint16_t><<<blocks,kNemoThreads,0,stream>>>(view.words,view.word_count*4,view.index+first,
      reinterpret_cast<const crucible::U32x4*>(view.table),view.escape_bits,nullptr,dst,count);
  return hipGetLastError();
}

template<unsigned R>
inline void Launch(View view,const float* x,float* y,hipStream_t stream) {
  const unsigned blocks=(view.rows+kWaves-1)/kWaves;
  HuffmanGemv<kCols,R><<<blocks,kNemoThreads,0,stream>>>(view.words,view.word_count*4,view.index,
      reinterpret_cast<const crucible::U32x4*>(view.table),view.escape_bits,x,y,view.rows);
}

// FP32 x[R,3072] and y[R,view.rows]. Every decoded pair feeds all R vectors.
inline hipError_t Project(View view,const float* x,float* y,int rows,hipStream_t stream) {
  switch (rows) {
    case 1: Launch<1>(view,x,y,stream); break;
    case 2: Launch<2>(view,x,y,stream); break;
    case 3: Launch<3>(view,x,y,stream); break;
    case 4: Launch<4>(view,x,y,stream); break;
    default: return hipErrorInvalidValue;
  }
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::huffman
