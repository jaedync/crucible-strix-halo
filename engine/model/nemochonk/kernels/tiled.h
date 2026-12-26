// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prefill.h"
#include "w2_layout.h"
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
__device__ __forceinline__ void PackedSync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
}

// A 64-element strip has eight planes of eight BF16 values. Rotate the
// row in each plane so adjacent vector stores do not hit one LDS bank.
// The weights arrive in blocks of eight rows. Rotate the rows of each block
// by its number, because one store writes the same row of every block.
struct W2Stage {
  U32x4 a[8][128], b[8][64];
  __device__ __forceinline__ static int Slot(int row) { return row^(row>>3&7); }
};

// A strip of the column-major W2: 64 stored rows by 64 inputs. Two lanes share
// one 8x8 block of nibbles. Each lane reads four inputs, then swaps half of the
// block with its neighbor and keeps four rows of eight inputs.
// Four neighbor workgroups read the same lines, so these loads use the cache.
struct W2Block {
  __amdgpu_buffer_rsrc_t weight;
  const uint32_t* codes;
  int line,row;  // The first of the 64 stored rows.
  uint32_t raw[4],code;

  __device__ __forceinline__ void Read(int j) {
    const int t=threadIdx.x, group=t/2%8, plane=t/16, half=t&1;
#pragma unroll
    for (int i=0;i<4;++i)
      raw[i]=__builtin_amdgcn_raw_buffer_load_b32(weight,
          (plane*8+half*4)*w2::kLineBytes+row%w2::kLineRows/2+group*4,w2::Offset(line,j+i),kCacheDefault);
    code=codes[w2::ScaleWord(row+group*8,(j+plane*8)/32)];
  }

  template<class Store> __device__ __forceinline__ void Expand(int j,Store store) const {
    const int t=threadIdx.x, group=t/2%8, plane=t/16, half=t&1;
    constexpr uint32_t low=0x0f0f0f0fu;
    const uint32_t a0=(raw[0]&low)|((raw[1]&low)<<4), a1=((raw[0]>>4)&low)|(raw[1]&~low);
    const uint32_t b0=(raw[2]&low)|((raw[3]&low)<<4), b1=((raw[2]>>4)&low)|(raw[3]&~low);
    // Each result holds four nibbles of two rows, two rows apart.
    const uint32_t even[2]={__builtin_amdgcn_perm(b0,a0,0x05010400u),__builtin_amdgcn_perm(b0,a0,0x07030602u)};
    const uint32_t odd[2]={__builtin_amdgcn_perm(b1,a1,0x05010400u),__builtin_amdgcn_perm(b1,a1,0x07030602u)};
    // The even lane holds inputs 0 to 3 and the odd lane inputs 4 to 7.
    const uint32_t front=half ? 0x01000504u : 0x05040100u, back=half ? 0x03020706u : 0x07060302u;
    auto swap=[&](const uint32_t (&own)[2],uint32_t (&rows)[2]) {
      const uint32_t mine=half ? own[1] : own[0];
      const uint32_t peer=__builtin_amdgcn_mov_dpp(int(half ? own[0] : own[1]),0x160|1,15,15,true);
      rows[0]=__builtin_amdgcn_perm(peer,mine,front);
      rows[1]=__builtin_amdgcn_perm(peer,mine,back);
    };
    uint32_t e[2],o[2];
    swap(even,e);
    swap(odd,o);
    const uint32_t words[4]={e[0],o[0],e[1],o[1]};
    const unsigned quad=(j+plane*8)/256%2*2+half;
    auto expand=[&](auto table) {
#pragma unroll
      for (int i=0;i<4;++i) {
        unsigned v[4];
        table(i).Unpack(words[i],v);
        store(plane,group*8+half*4+i,__builtin_bit_cast(U32x4,v));
      }
    };
    // Four rows need four tables. The palette holds only normal exponents.
    const bool escape=code>=expert_scales::kEscape;
    const uint32_t palette=expert_scales::ExpandQuad(code,quad,expert_scales::kBase);
    if (!__ballot(escape))
      expand([&](unsigned i) { return format::BfTable(format::BfTable::Normal{__builtin_amdgcn_perm(palette,palette,i*0x01010101u)}); });
    else {
      const uint32_t scale=escape ? codes[(code&65535u)+quad] : palette;
      expand([&](unsigned i) { return format::BfTable((scale>>(8*i))&255u); });
    }
  }
};

template<int M>
__device__ __forceinline__ void PackedBody(ExpertTable table,Tile tile,const int* perm,const uint16_t* x,
                                           float* y,int slots,W2Stage& stage) {
  constexpr int aLoads=M/16;
  constexpr int groups=M<=64 ? M/16 : M/32;
  constexpr int outputs=M<=64 ? 1 : 2;
  const int t=threadIdx.x,lane=t&31,first=blockIdx.x*64;
  const int r0=M<=64 ? 0 : t/64*groups*16;
  const int c0=M<=64 ? (t/32)*16+lane%16 : ((t/32)&1)*32+lane%16;
  const int index=2*kExperts+tile.expert;
  W2Block block{StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]),w2::kBytes),reinterpret_cast<const uint32_t*>(table[index+kExperts]),first/w2::kLineRows,first,{},0};
  Float8 acc[groups][outputs]={};
  U32x4 input[aLoads];
  // Prefetch the code word with the weights and inputs. Wait until the
  // next iteration to test its escape tag, after WMMA on the current strip.
  auto read=[&](int j) {
    block.Read(j);
#pragma unroll
    for (int l=0;l<aLoads;++l) {
      const int r=16*l+t/8;
      const int grouped=tile.first+min(r,tile.span-1);
      const int at=((j/64)*slots+grouped)*8+t%8;
      input[l]=reinterpret_cast<const U32x4*>(x)[at];
    }
  };
  read(0);
#pragma unroll 1
  for (int j=0;j<4096;j+=64) {
    if (j) PackedSync();
#pragma unroll
    for (int l=0;l<aLoads;++l) stage.a[t%8][(16*l+t/8)^(t%8)]=input[l];
    block.Expand(j,[&](int plane,int row,U32x4 v) { stage.b[plane][W2Stage::Slot(row)]=v; });
    if (j+64<4096) read(j+64);
    PackedSync();
#pragma unroll
    for (int p=0;p<8;p+=2) {
      Short16 rhs[outputs];
#pragma unroll
      for (int h=0;h<outputs;++h) {
        const int col=W2Stage::Slot(c0+16*h);
        const U32x4 b[2]={stage.b[p][col],stage.b[p+1][col]};
        rhs[h]=__builtin_bit_cast(Short16,b);
      }
#pragma unroll
      for (int m=0;m<groups;++m) {
        const int row=r0+m*16+lane%16;
        const U32x4 a[2]={stage.a[p][row^p],stage.a[p+1][row^(p+1)]};
        const Short16 lhs=__builtin_bit_cast(Short16,a);
#pragma unroll
        for (int h=0;h<outputs;++h)
          acc[m][h]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(lhs,rhs[h],acc[m][h]);
      }
    }
  }
#pragma unroll
  for (int i=0;i<8*groups;++i) {
    const int row=r0+2*i+(lane>>4);
    if (row>=tile.span) continue;
    const int out=perm[tile.first+row];
#pragma unroll
    for (int h=0;h<outputs;++h) y[out*768+w2::Row(first+c0+16*h)]=acc[i/8][h][i%8];
  }
}

// Above this many rows, few experts are short. A second launch over all tiles
// then costs more than the short kernels save.
constexpr int kShortPass=1024;

// Tiles of at most `skip` routes belong to the sparse prompt kernel.
static __global__ void __launch_bounds__(128) PackedW2(
    ExpertTable table,const Tile* tiles,const int* perm,
    const uint16_t* x,float* y,int slots,int skip) {
  const Tile tile=tiles[blockIdx.y];
  if (tile.span<=skip) return;
  if (tile.expert==kExperts) {
    for (int i=threadIdx.x;i<tile.span*64;i+=128) y[perm[tile.first+i/64]*768+blockIdx.x*64+i%64]=0;
    return;
  }
  __shared__ W2Stage stage;
  auto call=[&]<int M>() {PackedBody<M>(table,tile,perm,x,y,slots,stage);};
  if (tile.span<=16) call.template operator()<16>();
  else if (tile.span<=32) call.template operator()<32>();
  else if (tile.span<=48) call.template operator()<48>();
  else if (tile.span<=64) call.template operator()<64>();
  else if (tile.span<=96) call.template operator()<96>();
  else call.template operator()<128>();
}

// Single-pass BF16 WMMA W2 for decode back-queue hot experts (span > skip, up to 32).
// Reads FP32 MX-prepared intermediates directly in slot order and skips all-zero 64-col strips.
template<int M>
__device__ __forceinline__ void DecodeW2WideBody(ExpertTable table,Tile tile,const int* perm,
                                                 const float* x,float* y,W2Stage& stage) {
  constexpr int aLoads=M/16;
  constexpr int groups=M/16;
  const int t=threadIdx.x, lane=t&31, first=blockIdx.x*64;
  const int c0=(t/32)*16+lane%16;
  const int index=2*kExperts+tile.expert;
  W2Block block{StreamRsrc(reinterpret_cast<const uint32_t*>(table[index]),w2::kBytes),
                reinterpret_cast<const uint32_t*>(table[index+kExperts]),first/w2::kLineRows,first,{},0};
  int slot_idx[aLoads];
#pragma unroll
  for (int l=0;l<aLoads;++l) {
    const int r=16*l+t/8;
    slot_idx[l]=perm[tile.first+min(r,tile.span-1)];
  }
  Float8 acc[groups]={};
  U32x4 input[aLoads];
#pragma unroll 1
  for (int j=0;j<4096;j+=64) {
    uint32_t nz=0;
#pragma unroll
    for (int l=0;l<aLoads;++l) {
      const float* row_x=x+size_t(slot_idx[l])*4096+j+(t&7)*8;
      U32x4 v;
#pragma unroll
      for (int i=0;i<4;++i) {
        const uint32_t w=__builtin_amdgcn_perm(__float_as_uint(row_x[2*i+1]),__float_as_uint(row_x[2*i]),0x07060302u);
        v[i]=w;
        nz|=w&0x7fff7fffu;
      }
      input[l]=v;
    }
    // Synchronize before touching LDS and skip W2 DRAM loads when all routes are zero on this strip.
    if (!__syncthreads_or(nz!=0)) continue;
    block.Read(j);
#pragma unroll
    for (int l=0;l<aLoads;++l) stage.a[t&7][(16*l+t/8)^(t&7)]=input[l];
    block.Expand(j,[&](int plane,int row,U32x4 v) { stage.b[plane][W2Stage::Slot(row)]=v; });
    PackedSync();
#pragma unroll
    for (int p=0;p<8;p+=2) {
      const int col=W2Stage::Slot(c0);
      const U32x4 b[2]={stage.b[p][col],stage.b[p+1][col]};
      const Short16 rhs=__builtin_bit_cast(Short16,b);
#pragma unroll
      for (int m=0;m<groups;++m) {
        const int row=m*16+(lane&15);
        const U32x4 a[2]={stage.a[p][row^p],stage.a[p+1][row^(p+1)]};
        acc[m]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(Short16,a),rhs,acc[m]);
      }
    }
  }
#pragma unroll
  for (int i=0;i<8*groups;++i) {
    const int row=2*i+(lane>>4);
    if (row>=tile.span) continue;
    const int out=perm[tile.first+row];
    y[size_t(out)*768+w2::Row(first+c0)]=acc[i/8][i%8];
  }
}

static __global__ void __launch_bounds__(128) DecodeW2Wide(
    ExpertTable table,const Tile* tiles,const int* perm,const float* x,float* y,int slots,int skip) {
  const Tile tile=tiles[slots-1-blockIdx.y];
  if (tile.span<=skip) return;
  if (tile.expert==kExperts) {
    for (int i=threadIdx.x;i<tile.span*64;i+=128)
      y[size_t(perm[tile.first+i/64])*768+blockIdx.x*64+i%64]=0;
    return;
  }
  __shared__ W2Stage stage;
  for (int off=0;off<tile.span;off+=32) {
    const int rem=min(32,tile.span-off);
    const Tile sub{tile.expert,tile.first+off,rem,rem};
    if (rem<=16) DecodeW2WideBody<16>(table,sub,perm,x,y,stage);
    else DecodeW2WideBody<32>(table,sub,perm,x,y,stage);
  }
}

inline hipError_t LaunchDecodeW2Wide(ExpertTable table,const Tile* tiles,const int* perm,
                                     const float* x,float* y,int slots,int skip,hipStream_t stream) {
  // GroupRoutes<true> packs every expert with size > 4 into the back queue in atomic order,
  // so a tile with span > skip can sit anywhere in the last slots/5 descriptors.
  const int wide=slots/5;
  if (!wide) return hipSuccess;
  DecodeW2Wide<<<dim3(w2::kOut/64,wide),128,0,stream>>>(table,tiles,perm,x,y,slots,skip);
  return hipGetLastError();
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
