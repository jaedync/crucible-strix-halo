// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "g32.h"

namespace crucible::nemochonk::kernels::g64 {
// Group 32 rows by their 64-byte strips. A prefill wave reads both halves
// of each strip in consecutive iterations. The two heads stay row-major.
__device__ __forceinline__ unsigned PanelOffset(unsigned row, unsigned j) {
  return (row&~31u)*3072+(j/64)*2048+(row&31)*64+j%64;
}

// The K=4096 projections have full 64-row panels. Transpose their 128-byte
// strips at load time so neighboring waves do not all hit the same channel.
__device__ __forceinline__ unsigned Offset(unsigned i, int k) {
  return k==4096 ? mx8::StripOffset(i) : i;
}

template<bool Four>
__global__ void PackGroups(const uint16_t* src, Matrix a, int* bad) {
  constexpr int limit=Four ? 7 : 127;
  const unsigned i=(blockIdx.x*blockDim.x+threadIdx.x)*2;
  if (i>=unsigned(a.n*a.k)) return;
  const float x=format::Expand(src[i]), y=format::Expand(src[i+1]);
  if (!isfinite(x) || !isfinite(y)) atomicExch(bad,1);
  float peak=fmaxf(fabsf(x),fabsf(y));
#pragma unroll
  for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
  const uint16_t bits=format::Bfloat(peak/limit);
  const float scale=format::Expand(bits);
  const unsigned group=Offset(i,a.k);
  const unsigned dst=a.panel ? PanelOffset(i/3072,i%3072) : group;
  if (!(i&63)) a.scales[group/64]=bits;
  auto code=[=](float v) {
    return scale ? int(fminf(limit,fmaxf(-limit,rintf(v/scale)))) : 0;
  };
  if constexpr (Four) a.values[dst/2]=(code(x)&15)|((code(y)&15)<<4);
  else {
    a.values[dst]=uint8_t(code(x));
    a.values[dst+1]=uint8_t(code(y));
  }
}

template<bool Four>
inline hipError_t Pack(const uint16_t* src, Matrix a, int* bad) {
  PackGroups<Four><<<(a.n*a.k+511)/512,256>>>(src,a,bad);
  return hipGetLastError();
}

template<bool Four>
__device__ __forceinline__ float Signed(unsigned word, int i) {
  constexpr int bits=Four ? 4 : 8;
  return float(int(word<<(32-bits-i*bits))>>(32-bits));
}

template<bool Panel> struct Q8G64Prefill {
  Matrix a;
  struct Raw { U32x4 values; uint16_t scale; };
  __device__ __forceinline__ Raw Read(size_t i) const {
    const unsigned off=Panel ? i : Offset(i,a.k);
    const unsigned start=Panel ? PanelOffset(off/3072,off%3072) : off;
    return Raw{*reinterpret_cast<const U32x4*>(a.values+start),a.scales[off/64]};
  }
  __device__ __forceinline__ linear::Short16 operator()(size_t i) const { return Decode(Read(i)); }
  __device__ __forceinline__ static linear::Short16 Decode(const Raw& r) {
    const auto raw=r.values;
    const float scale=format::Expand(r.scale);
    linear::Short16 fragment;
#pragma unroll
    for (int j=0;j<16;++j) {
      // PackGroups rejects nonfinite inputs. Round ties to the even BF16.
      const unsigned bits=__float_as_uint(Signed<false>(raw[j/4],j%4)*scale);
      fragment[j]=short((bits+0x7fff+((bits>>16)&1))>>16);
    }
    return fragment;
  }
};

// The 3072-wide projections have no partial column tiles. Use a compile-time
// K so the strip address and the row pitch stay outside the WMMA loop.
template<bool Round,bool Full,class Input>
__global__ void __launch_bounds__(256) Panel3072(Matrix a,const Input* x,float* y,int rows) {
  __shared__ linear::PanelStage stages[2];
  const int first=blockIdx.y*128;
  linear::PanelBody<128,0,Round,Full>(stages,linear::PanelDense<Q8G64Prefill<true>>{{a}},nullptr,
      x+first*3072,y+first*a.n,min(rows-first,128),a.n,3072,a.n,false);
}

// Each 128-row strip reuses the same activations across 144 GDP output
// tiles. Match the LDS plane order so every wave reads a contiguous strip.
template<int K,bool Prepare,bool Activate,bool Full=true>
__global__ void PackPanel(const float* x,uint16_t* dst,unsigned count=0) {
  // Transpose eight-value vectors in LDS. Each wave reads consecutive
  // inputs, and neighboring lanes write complete cache lines together.
  constexpr int rows=Prepare ? 64 : 8, cols=256/rows;
  static_assert(K%(cols*8)==0);
  __shared__ U32x4 tile[rows][cols+1];
  const unsigned t=threadIdx.x;
  const unsigned r0=blockIdx.x/(K/8/cols)*rows, c0=blockIdx.x%(K/8/cols)*cols;
  if constexpr (Prepare) {
    // Keep all 32 elements of each MX group in the same wave.
#pragma unroll
    for (int i=0;i<8;++i) {
      const unsigned r=t/32+i*8;
      const unsigned src=(r0+r)*K+c0*8+t%32;
      reinterpret_cast<uint16_t*>(tile[r])[t%32]=
          (Full || r0+r<count) ? linear::InputValue<Activate>(x,src,true) : 0;
    }
  } else {
    const unsigned row=r0+t/cols;
    tile[t/cols][t%cols]=(Full || row<count) ? linear::Prepared(x+row*K+(c0+t%cols)*8) : U32x4{};
  }
  __syncthreads();
  const unsigned row=r0+t%rows, col=c0+t/rows;
  const unsigned offset=(row/128*(K/8)+col)*128+row%128;
  reinterpret_cast<U32x4*>(dst)[offset]=tile[t%rows][t/rows];
}

template<int K,bool Prepare=false,bool Activate=false>
inline hipError_t PackInput(const float* x,uint16_t* packed,int rows) {
  if (rows<=0) return hipErrorInvalidValue;
  const int blocks=PanelRows(rows)*K/2048;
  if (rows%128==0) PackPanel<K,Prepare,Activate><<<blocks,256>>>(x,packed);
  else PackPanel<K,Prepare,Activate,false><<<blocks,256>>>(x,packed,rows);
  return hipGetLastError();
}

// Reuse the packed GDP input for decay and beta. The 96 columns fill
// three 32-column blocks, with one 32-row output tile per wave.
template<bool Full>
static __global__ void __launch_bounds__(64) LogitPanel(Matrix a,const uint16_t* x,float* y,int rows) {
  using namespace linear;
  struct Stage { U32x4 in[4][64], weight[4][32]; };
  __shared__ Stage stages[2];
  const int t=threadIdx.x, lane=t&31, first=blockIdx.y*64, col=blockIdx.x*32;
  const auto* src=reinterpret_cast<const U32x4*>(x+first/128*128*3072);
  Float8 acc[2][2]={};
#pragma unroll 2
  for (int j=0;j<3072;j+=32) {
    auto& stage=stages[j/32%2];
    const auto data=Q8G64Prefill<false>{a}((col+t/2)*3072+j+(t&1)*16);
    U32x4 pair[2];
    __builtin_memcpy(pair,&data,sizeof(data));
    stage.weight[(t&1)*2][t/2]=pair[0];
    stage.weight[(t&1)*2+1][t/2]=pair[1];
#pragma unroll
    for (int p=0;p<4;++p) stage.in[p][t]=src[(j/8+p)*128+first%128+t];
    PanelSync();
#pragma unroll
    for (int p=0;p<4;p+=2) {
      const auto b0=Join(stage.weight,lane&15,p), b1=Join(stage.weight,16+(lane&15),p);
#pragma unroll
      for (int i=0;i<2;++i) {
        const auto u=Join(stage.in,(t/32)*32+16*i+(lane&15),p);
        acc[i][0]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(u,b0,acc[i][0]);
        acc[i][1]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(u,b1,acc[i][1]);
      }
    }
  }
#pragma unroll
  for (int i=0;i<16;++i) {
    const int row=first+(t/32)*32+2*i+(lane>>4);
    if (!Full && row>=rows) continue;
#pragma unroll
    for (int h=0;h<2;++h)
      y[row*96+col+(lane&15)+h*16]=format::Expand(format::Bfloat(acc[i/8][h][i%8]));
  }
}

inline hipError_t ProjectLogits(Matrix a,const uint16_t* packed,float* y,int rows) {
  if (a.n!=96 || a.k!=3072 || a.bits!=8 || a.panel || rows<=0) return hipErrorInvalidValue;
  const dim3 grid(3,(rows+63)/64);
  if (rows%64==0) LogitPanel<true><<<grid,64>>>(a,packed,y,rows);
  else LogitPanel<false><<<grid,64>>>(a,packed,y,rows);
  return hipGetLastError();
}

template<int K,bool Full>
__global__ void __launch_bounds__(256) PackedDense(Matrix a,const uint16_t* x,float* y,int rows) {
  __shared__ linear::PanelStage stages[2];
  const int first=blockIdx.y*128;
  linear::PanelBody<128,0,true,Full>(stages,linear::PanelDense<Q8G64Prefill<false>>{{a}},nullptr,
      x+first*K,y+first*a.n,min(rows-first,128),a.n,K,a.n,false);
}

template<bool Round>
inline hipError_t ProjectGate(Matrix a,const uint16_t* packed,float* y,int rows) {
  if (rows<=0 || a.k!=3072 || !a.panel || a.bits!=8 || a.n<=0 || a.n%128) return hipErrorInvalidValue;
  const dim3 grid(a.n/128,PanelRows(rows)/128);
  if (rows%128==0) Panel3072<Round,true><<<grid,256>>>(a,packed,y,rows);
  else Panel3072<Round,false><<<grid,256>>>(a,packed,y,rows);
  return hipGetLastError();
}

template<bool Prepare=false,bool Activate=false,bool Round=true>
inline hipError_t ProjectPanel(Matrix a,const float* x,float* y,int rows,uint16_t* packed,uint16_t* tile=nullptr) {
  if (a.n<=0 || a.n%128 || rows<=0 || (a.bits!=8 && (a.bits<4 || a.bits>6)))
    return hipErrorInvalidValue;
  auto launch=[&]<int K>() {
    auto status=PackInput<K,Prepare,Activate>(x,packed,rows);
    if (status!=hipSuccess) return status;
    if (tile && a.bits!=8) return ProjectTiles<Round>(a,packed,y,rows,tile);
    if constexpr (!Round) return hipErrorInvalidValue;
    if (a.bits==8 && K==3072) return ProjectGate<true>(a,packed,y,rows);
    const dim3 grid(a.n/128,PanelRows(rows)/128);
    auto project=[&]<bool Full>() {
      if (a.bits==4) LowPanel<4,Full><<<grid,256>>>(a,packed,y,rows);
      else if (a.bits==5) LowPanel<5,Full><<<grid,256>>>(a,packed,y,rows);
      else if (a.bits==6) LowPanel<6,Full><<<grid,256>>>(a,packed,y,rows);
      else if constexpr (K!=3072) PackedDense<K,Full><<<grid,256>>>(a,packed,y,rows);
    };
    if (rows%128==0) project.template operator()<true>();
    else project.template operator()<false>();
    return hipGetLastError();
  };
  if ((a.panel || a.bits!=8) && a.k==3072) return launch.template operator()<3072>();
  if (a.bits!=8 && a.k==1536 && tile) return launch.template operator()<1536>();
  if (!a.panel && a.k==4096) return launch.template operator()<4096>();
  if (!a.panel && a.k==linear::kMaxDenseK) return launch.template operator()<linear::kMaxDenseK>();
  return hipErrorInvalidValue;
}

// Dense and shared W1 use the same activation as InputValue<true>.
// Their packed BF16 output replaces the FP32 intermediate and W2 pack.
inline hipError_t ProjectDensePair(Matrix w1,Matrix w2,const float* x,float* y,int rows,
                                   uint16_t* packed,uint16_t* mid,uint16_t* tile,const uint16_t* activation) {
  if (rows<=0 || w1.k!=3072 || w2.n!=3072 || w1.bits!=5 || w2.bits!=5 ||
      w1.n!=w2.k || (w1.n!=4096 && w1.n!=linear::kMaxDenseK)) return hipErrorInvalidValue;
  auto status=PackInput<3072,true>(x,packed,rows);
  if (status!=hipSuccess) return status;
  ExpandTile<5><<<w1.n*w1.k/4096,256>>>({w1},tile,w1.k);
  status=hipGetLastError();
  if (status!=hipSuccess) return status;
  status=MultiplyTiles<128,true>(packed,tile,mid,w1.n,w1.k,rows,activation);
  if (status!=hipSuccess) return status;
  return ProjectTiles<true>(w2,mid,y,rows,tile);
}

// Keep the same FMA and reduction trees for AR and verification. During
// four-row verification a pair of panel columns shares the activation loads.
template<int Rows,bool Four,bool Round,int K,bool Panel=false,bool Indexed=false>
__device__ __forceinline__ void Dot(Matrix a,const float* x,float* y,unsigned id=0) {
  constexpr int width=Four ? 32 : 16, cols=Panel && Rows==4 ? 2 : 1;
  const unsigned row=Indexed ? id : (blockIdx.x*linear::kWaves+threadIdx.x/32)*cols, lane=threadIdx.x&31;
  if (!Panel && row>=unsigned(a.n)) return;
  const int k=K ? K : a.k;
  const auto wr=StreamRsrc(reinterpret_cast<const uint32_t*>(a.values),a.n*k/(Four ? 2 : 1));
  const auto xr=StreamRsrc(reinterpret_cast<const uint32_t*>(x),Rows*k*sizeof(float));
  float sums[cols][Rows]={};
  // Panel reads span more cache lines per wave than the row-major head.
  constexpr int single=K==3072 && !Four && !Panel ? 6 : 3;
  constexpr int unroll=Rows==1 ? single : K==3072 ? 2 : 1;
#pragma clang loop unroll_count(unroll)
  for (unsigned base=0;base<unsigned(k);base+=32*width) {
    const unsigned j=base+lane*width;
    if (!K && j>=unsigned(k)) break;
    U32x4 raw[cols];
    float scale[cols];
#pragma unroll
    for (int c=0;c<cols;++c) {
      const unsigned off=Offset((row+c)*k+j,k);
      const unsigned address=Panel ? PanelOffset(row+c,j) : off/(Four ? 2 : 1);
      raw[c]=LoadB128<linear::kCold>(wr,address,0);
      scale[c]=format::Expand(a.scales[off/64]);
    }
    float parts[cols][Rows][4]={};
#pragma unroll
    for (int t=0;t<width;t+=4) {
      mx8::Four v[Rows];
#pragma unroll
      for (int r=0;r<Rows;++r) v[r]=__builtin_bit_cast(mx8::Four,LoadB128<0>(xr,(r*k+j+t)*4,0));
#pragma unroll
      for (int c=0;c<cols;++c) {
#pragma unroll
        for (int i=0;i<4;++i) {
          const float weight=Signed<Four>(raw[c][t/(width/4)],t%(width/4)+i);
#pragma unroll
          for (int r=0;r<Rows;++r) parts[c][r][i]=fmaf(weight,v[r][i],parts[c][r][i]);
        }
      }
    }
#pragma unroll
    for (int c=0;c<cols;++c)
#pragma unroll
      for (int r=0;r<Rows;++r) {
        const auto& p=parts[c][r];
        sums[c][r]=fmaf((p[0]+p[1])+(p[2]+p[3]),scale[c],sums[c][r]);
      }
  }
#pragma unroll
  for (int c=0;c<cols;++c)
#pragma unroll
    for (int r=0;r<Rows;++r) {
      const float v=linear::Sum(sums[c][r]);
      if (!lane) y[r*(a.pitch ? a.pitch : a.n)+row+c]=Round ? format::Expand(format::Bfloat(v)) : v;
    }
}

template<int Rows,bool Round,int K,bool Panel=false>
__global__ void __launch_bounds__(linear::kNemoThreads) Q8G64Decode(Matrix a,const float* x,float* y) {
  Dot<Rows,false,Round,K,Panel>(a,x,y);
}

static __global__ void __launch_bounds__(linear::kNemoThreads) Q4G64DraftHead(Matrix a,const float* x,float* y) {
  Dot<1,true,false,3072>(a,x,y);
}

// Rare tokens are not uniformly distributed among Tekken ranks. Keep
// the best contextual candidate in each 32-token band outside the prefix.
template<bool Batched=false,bool Low=false,bool SharedPrior=false,bool Four=false>
__global__ void __launch_bounds__(linear::kNemoThreads) DraftTailKernel(
    Matrix a,const float* x,float* y,const float* prior,int prefix) {
  if constexpr (Batched) {
    x+=blockIdx.y*3072;
    const int pitch=a.pitch ? a.pitch : a.n;
    y+=blockIdx.y*pitch;
    if constexpr (!SharedPrior) prior+=blockIdx.y*pitch;
  }
  const int lane=threadIdx.x&31;
  const unsigned first=prefix+blockIdx.x*linear::kNemoThreads+(threadIdx.x&~31u);
  const float v=prior[first+lane];
  float peak=v;
#pragma unroll
  for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
  const unsigned mask=__ballot(v==peak);
  const int selected=mask ? __ffs(mask)-1 : 0;
  if (lane!=selected) y[first+lane]=-INFINITY;
  if constexpr (Four) {
    Dot<1,true,false,3072,false,true>(a,x,y,first+selected);
  } else if constexpr (!Low) Dot<1,false,false,3072,false,true>(a,x,y,first+selected);
  else {
    // Match the four FMA chains in LowDecode for the selected tail ID.
    const auto xr = StreamRsrc(reinterpret_cast<const uint32_t*>(x), 3072 * sizeof(float));
    float sum=0;
#pragma clang loop unroll_count(6)
    for (int j=lane*16;j<3072;j+=512) {
      const Block<6,true> group(a,first+selected,j);
      float p[4]={};
#pragma unroll
      for (int t=0;t<16;t+=4) {
        const auto v=__builtin_bit_cast(mx8::Four,LoadB128<0>(xr,(j+t)*4,0));
#pragma unroll
        for (int i=0;i<4;++i) p[i]=fmaf(group.Value(t+i),v[i],p[i]);
      }
      sum=fmaf((p[0]+p[1])+(p[2]+p[3]),group.scale,sum);
    }
    const float score=linear::Sum(sum);
    if (!lane) y[first+selected]=score;
  }
}

inline hipError_t DraftTail(Matrix a,const float* x,float* y,const float* prior,int prefix,int rows=1) {
  if (prefix<0 || prefix>=a.n || (a.n-prefix)%linear::kNemoThreads || a.k!=3072 || a.panel || a.bits!=8 ||
      rows<1 || rows>8) return hipErrorInvalidValue;
  const int blocks=(a.n-prefix)/linear::kNemoThreads;
  if (rows==1) DraftTailKernel<><<<blocks,linear::kNemoThreads>>>(a,x,y,prior,prefix);
  else DraftTailKernel<true><<<dim3(blocks,rows),linear::kNemoThreads>>>(a,x,y,prior,prefix);
  return hipGetLastError();
}

inline hipError_t DraftScreenBands(Matrix q4_full,const float* x,float* y,const float* prior,int prefix,
                                   int rows=1,bool shared_prior=false) {
  if (prefix<0 || prefix>=q4_full.n || (q4_full.n-prefix)%linear::kNemoThreads || q4_full.k!=3072 ||
      q4_full.panel || q4_full.bits!=4 || rows<1 || rows>8) return hipErrorInvalidValue;
  q4_full.pitch=q4_full.n;
  const int blocks=(q4_full.n-prefix)/linear::kNemoThreads;
  if (rows==1) DraftTailKernel<false,false,false,true><<<blocks,linear::kNemoThreads>>>(q4_full,x,y,prior,prefix);
  else if (shared_prior) DraftTailKernel<true,false,true,true><<<dim3(blocks,rows),linear::kNemoThreads>>>(q4_full,x,y,prior,prefix);
  else DraftTailKernel<true,false,false,true><<<dim3(blocks,rows),linear::kNemoThreads>>>(q4_full,x,y,prior,prefix);
  return hipGetLastError();
}

inline hipError_t Draft(Matrix a,const float* x,float* y) {
  Q4G64DraftHead<<<(a.n+linear::kWaves-1)/linear::kWaves,linear::kNemoThreads>>>(a,x,y);
  return hipGetLastError();
}

// Reuse an input across two output columns and each weight across all rows.
// Keep the four FMA chains, scale application and wave reduction from Dot
// and LowDecode. WMMA would round the operands and change routing decisions.
// Bits==0 selects one wider Q4_G64 draft column, not the Q4_G32 trunk.
template<int Bits,int Rows,bool Packed=false>
__device__ __forceinline__ void BatchDot(
    Matrix a,const float* x,float* y,int rows,int stride,bool round,unsigned wave) {
  constexpr int width=Bits==0 ? 32 : 16, cols=Bits==0 ? 1 : 2;
  const unsigned lane=threadIdx.x&31;
  if constexpr (Bits>=4 && Bits<=6) {
    const unsigned first=wave*kLowCols<Bits,Rows,Packed>;
    if (first<unsigned(a.n)) LowDot<Bits,Rows,Packed>(a,x,y,first,rows,stride,round);
    return;
  }
  const unsigned row=wave*cols;
  if (row>=unsigned(a.n)) return;
  const unsigned k=a.k;
  constexpr int slice=Packed ? 4 : 2, bytes=Packed ? 2 : 4;
  const auto xr=StreamRsrc(reinterpret_cast<const uint32_t*>(x),rows*k*bytes);
  float sums[cols][Rows]={};
#pragma unroll 1
  for (unsigned j=lane*width;j<k;j+=32*width) {
    float weight[cols][width],scale[cols];
#pragma unroll
    for (int c=0;c<cols;++c) {
      const unsigned col=min(row+c,unsigned(a.n-1));
      const auto wr=StreamRsrc(reinterpret_cast<const uint32_t*>(a.values),a.n*k/(Bits==0 ? 2 : 1));
      const unsigned off=Offset(col*k+j,k);
      const unsigned addr=a.panel ? PanelOffset(col,j) : off/(Bits==0 ? 2 : 1);
      const auto packed=LoadB128<linear::kCold>(wr,addr,0);
      scale[c]=format::Expand(a.scales[off/64]);
#pragma unroll
      for (int i=0;i<width;++i) weight[c][i]=Signed<Bits==0>(packed[i/(width/4)],i%(width/4));
    }
#pragma unroll
    for (int base=0;base<Rows;base+=slice) {
      // The descriptor zero-fills missing rows in the final slice.
      // Do not let the scheduler hoist all 32 rows of input into registers.
      __builtin_amdgcn_sched_barrier(0);
      if (base>=rows) continue;
      float part[cols][slice][4]={};
#pragma unroll
      for (int t=0;t<width;t+=16) {
        U32x4 v[slice][bytes];
#pragma unroll
        for (int r=0;r<slice;++r) {
#pragma unroll
          for (int h=0;h<bytes;++h) {
            const unsigned off=Packed ? (j&~511u)+8*(lane+32*h) : j+t+4*h;
            v[r][h]=LoadB128<0>(xr,((base+r)*k+off)*bytes,0);
          }
        }
        // Issue eight independent loads before their first consumer. Without
        // this barrier the compiler waits after each individual vector load.
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int c=0;c<cols;++c) {
#pragma unroll
          for (int r=0;r<slice;++r) {
#pragma unroll
            for (int i=0;i<16;++i) {
              auto& p=part[c][r][i%4];
              const float value=Packed ? format::Expand(v[r][i/8][i/2%4]>>(i%2*16))
                                       : __builtin_bit_cast(mx8::Four,v[r][i/4])[i%4];
              p=fmaf(weight[c][t+i],value,p);
            }
          }
        }
      }
#pragma unroll
      for (int c=0;c<cols;++c) {
#pragma unroll
        for (int r=0;r<slice;++r) {
          if (base+r<Rows) {
            const auto& p=part[c][r];
            sums[c][base+r]=fmaf((p[0]+p[1])+(p[2]+p[3]),scale[c],sums[c][base+r]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int c=0;c<cols;++c) {
#pragma unroll
    for (int r=0;r<Rows;++r) {
      const float v=linear::Sum(sums[c][r]);
      if (!lane && r<rows && row+c < unsigned(a.n))
        y[r*stride+row+c]=round ? format::Expand(format::Bfloat(v)) : v;
    }
  }
}

template<int Bits,int Rows,bool Packed=false>
__global__ void __launch_bounds__(linear::kNemoThreads) BatchDecode(
    Matrix a,const float* x,float* y,int rows,int stride,bool round) {
  BatchDot<Bits,Rows,Packed>(a,x,y,rows,stride,round,blockIdx.x*linear::kWaves+threadIdx.x/32);
}

// The wide residual reader already rounded these two inputs to BF16.
// Lay out each 512-element strip as two contiguous wave loads. The extra
// pack pays off on the two largest projections, GDP input and readout.
static __global__ void PackDecode(const float* src,uint32_t* dst,int count) {
  const int z=(blockIdx.x*blockDim.x+threadIdx.x)*8;
  if (z>=count) return;
  const int offset=(z/512)*512+(z%16)*32+(z%512/16)*8;
  U32x4 values;
#pragma unroll
  for (int i=0;i<4;++i)
    values[i]=format::Bfloat(src[z+2*i])|(uint32_t(format::Bfloat(src[z+2*i+1]))<<16);
  __builtin_memcpy(dst+offset/2,&values,16);
}

__device__ __forceinline__ void StoreDecodeBits(uint16_t* dst,unsigned i,uint16_t bits) {
  const unsigned offset=i/512*512+(i%16/8)*256+(i%512/16)*8+i%8;
  dst[offset]=bits;
}

// Prepare each MX group once. Store its BF16 bits in the same two
// half-strips as PackDecode instead of expanding them to FP32 first.
template<bool Activate>
static __global__ void PackPrepared(const float* x,uint16_t* y) {
  const int i=blockIdx.x*256+threadIdx.x;
  StoreDecodeBits(y,i,linear::InputValue<Activate>(x,i,true));
}

template<int Bits,bool Activate>
inline hipError_t PreparedBatch(Matrix a,const float* x,float* y,int rows,float* work) {
  static_assert(Bits==5 || Bits==6);
  if (a.bits!=Bits || a.panel || rows<1 || rows>32 || a.k<=0 || a.k%512 || a.n<=0 || a.n%16 ||
      int64_t(a.k)*a.n>INT32_MAX || int64_t(rows)*a.k>INT32_MAX || !work || !x || !y)
    return hipErrorInvalidValue;
  PackPrepared<Activate><<<rows*a.k/256,256>>>(x,reinterpret_cast<uint16_t*>(work));
  const auto status=hipGetLastError();
  if (status!=hipSuccess) return status;
  auto launch=[&]<int R>() {
    constexpr int cols=kLowCols<Bits,R,true>;
    BatchDecode<Bits,R,true><<<a.n/(linear::kWaves*cols),linear::kNemoThreads>>>(a,work,y,rows,a.n,true);
  };
  if (rows<=8) launch.template operator()<8>();
  else if (rows<=16) launch.template operator()<16>();
  else launch.template operator()<32>();
  return hipGetLastError();
}

// A vocabulary slice starts at y and retains the pitch of the full logits.
inline hipError_t ProjectBf(Matrix a,const float* x,float* y,int rows,uint32_t* work,bool round,int stride=0) {
  if (!stride) stride=a.n;
  if (!work || rows<1 || rows>32 || a.k!=3072 || a.panel || a.n<=0 || a.n%32 ||
      (a.bits!=4 && a.bits!=5 && a.bits!=6 && a.bits!=8) || int64_t(a.n)*a.k>INT32_MAX ||
      stride<a.n || int64_t(rows-1)*stride+a.n>INT32_MAX)
    return hipErrorInvalidValue;
  PackDecode<<<(rows*a.k+2047)/2048,256>>>(x,work,rows*a.k);
  auto launch=[&]<int Bits,int R>() {
    constexpr int cols=Bits==8 ? 2 : kLowCols<Bits,R,true>;
    BatchDecode<Bits,R,true><<<a.n/(linear::kWaves*cols),linear::kNemoThreads>>>(
        a,reinterpret_cast<float*>(work),y,rows,stride,round);
  };
  auto run=[&]<int Bits>() {
    if (rows<=8) launch.template operator()<Bits,8>();
    else if (rows<=16) launch.template operator()<Bits,16>();
    else launch.template operator()<Bits,32>();
  };
  if (a.bits==4) run.template operator()<4>();
  else if (a.bits==5) run.template operator()<5>();
  else if (a.bits==6) run.template operator()<6>();
  else run.template operator()<8>();
  return hipGetLastError();
}

template<int Bits>
inline hipError_t ProjectBatch(Matrix a,const float* x,float* y,int rows,int stride,bool round) {
  if (a.n<=0 || rows<1 || rows>(Bits==0 ? 8 : 32) || stride<a.n) return hipErrorInvalidValue;
  // LowDot reads and writes both columns. Only Q8 masks a partial pair.
  if constexpr (Bits>=4 && Bits<=6) {
    if (a.n%2) return hipErrorInvalidValue;
  }
  constexpr int block=linear::kWaves*(Bits==0 ? 1 : 2);
  const int blocks=(a.n+block-1)/block;
  if (rows<=8) BatchDecode<Bits,8><<<blocks,linear::kNemoThreads>>>(a,x,y,rows,stride,round);
  else if constexpr (Bits!=0) {
    if (rows<=16) BatchDecode<Bits,16><<<blocks,linear::kNemoThreads>>>(a,x,y,rows,stride,round);
    else BatchDecode<Bits,32><<<blocks,linear::kNemoThreads>>>(a,x,y,rows,stride,round);
  }
  return hipGetLastError();
}

inline hipError_t Draft(Matrix a,const float* x,float* y,int rows,int stride) {
  if (rows<1 || rows>8 || stride<a.n || a.k!=3072 || a.panel) return hipErrorInvalidValue;
  if (rows==1) return Draft(a,x,y);
  return ProjectBatch<0>(a,x,y,rows,stride,false);
}

template<bool Round>
inline hipError_t Project(Matrix a,const float* x,float* y,int rows,bool prefill=false,bool batched=false) {
  // A direct multi-token Target call is a prompt, not a set of independent
  // decode windows. In particular the KL replay starts with 28 prompt rows.
  if (batched && rows>4 && rows<=32) {
    if (a.bits==8) return ProjectBatch<8>(a,x,y,rows,a.n,Round);
    if (rows>6) {
      if (a.bits==4) return ProjectBatch<4>(a,x,y,rows,a.n,Round);
      if (a.bits==5) return ProjectBatch<5>(a,x,y,rows,a.n,Round);
      if (a.bits==6) return ProjectBatch<6>(a,x,y,rows,a.n,Round);
    }
  }
  if (a.bits==4) return ProjectLow<4,Round>(a,x,y,rows,prefill);
  if (a.bits==5) return ProjectLow<5,Round>(a,x,y,rows,prefill);
  if (a.bits==6) return ProjectLow<6,Round>(a,x,y,rows,prefill);
  constexpr int threads=linear::kNemoThreads;
  const unsigned blocks=(a.n+linear::kWaves-1)/linear::kWaves;
  auto launch=[&]<int R>() {
    if (a.panel) Q8G64Decode<R,Round,3072,true><<<blocks/(R==4 ? 2 : 1),threads>>>(a,x,y);
    else if (a.k==3072) Q8G64Decode<R,Round,3072><<<blocks,threads>>>(a,x,y);
    else if (a.k==4096) Q8G64Decode<R,Round,4096><<<blocks,threads>>>(a,x,y);
    else Q8G64Decode<R,Round,0><<<blocks,threads>>>(a,x,y);
  };
  switch (prefill ? 0 : rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    default:
      if (brief::DenseFits(rows,a.k))
        return a.panel ? brief::LaunchDense<Round>(Q8G64Prefill<true>{a},x,y,rows,a.n,a.k)
                       : brief::LaunchDense<Round>(Q8G64Prefill<false>{a},x,y,rows,a.n,a.k);
      const dim3 grid((a.n+127)/128,(rows+127)/128);
      if (a.panel && rows%128==0) Panel3072<Round,true><<<grid,256>>>(a,x,y,rows);
      else if (a.panel) Panel3072<Round,false><<<grid,256>>>(a,x,y,rows);
      else linear::DensePanelKernel<Q8G64Prefill<false>,Round><<<grid,256>>>(
          Q8G64Prefill<false>{a},x,y,rows,a.n,a.k,a.n);
  }
  return hipGetLastError();
}
// Keep the common Tekken ranks in Q8 and use Q6 groups for the remainder.
// Both parts always score every row. The sampler sees one contiguous vector.
inline bool HeadShape(Matrix high,Matrix low) {
  return high.bits==8 && low.bits==6 && !high.panel && !low.panel && high.k==3072 && low.k==3072 &&
         high.n>0 && low.n>0 && high.n%128==0 && low.n%128==0 && int64_t(high.n)+low.n<=262144;
}
inline hipError_t Readout(Matrix high,Matrix low,const float* x,float* y,int rows,uint32_t* work) {
  if (!HeadShape(high,low) || rows<1 || rows>32) return hipErrorInvalidValue;
  high.pitch=low.pitch=high.n+low.n;
  auto part=[&](Matrix a,float* out) {
    if (rows>4) return ProjectBf(a,x,out,rows,work,false,a.pitch);
    return Project<false>(a,x,out,rows);
  };
  const auto status=part(high,y);
  return status==hipSuccess ? part(low,y+high.n) : status;
}
inline hipError_t DraftBands(Matrix high,Matrix low,const float* x,float* y,const float* prior,int prefix,int rows) {
  if (!HeadShape(high,low)) return hipErrorInvalidValue;
  high.pitch=low.pitch=high.n+low.n;
  if (prefix<high.n) {
    const auto status=DraftTail(high,x,y,prior,prefix,rows);
    if (status!=hipSuccess) return status;
  }
  DraftTailKernel<true,true><<<dim3(low.n/linear::kNemoThreads,rows),linear::kNemoThreads>>>(
      low,x,y+high.n,prior+high.n,0);
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::g64
