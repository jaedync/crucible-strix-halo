// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define NEMO_W2_INLINE __host__ __device__ __forceinline__
#else
#define NEMO_W2_INLINE inline
#endif

// Column-major expert W2, shape [768,4096]. One 128-byte cache line holds 256
// output rows of a single input column, so decode can skip a zero input.
//
// The dense decode kernel starts the accumulation of each row at one of 16
// channel phases. Rows of one phase are adjacent here. A line then spans at
// most six phases, and the FP32 sums keep the order of the dense kernel.
namespace crucible::nemochonk::kernels::w2 {
constexpr int kIn=4096, kOut=768, kLines=3, kLineRows=256, kPhases=16;
constexpr int kPhaseRows=kOut/kPhases;
constexpr unsigned kLineBytes=kLineRows/2;
constexpr unsigned kBytes=unsigned(kIn)*kOut/2;
constexpr unsigned kScaleCodes=kIn/32*kOut;

// Equal to DenseChannelOffset for ExpertRow<4096,768,2>.
NEMO_W2_INLINE constexpr int Phase(int row) {
  return (row%4*5+row%(kOut/2)/4*3)%kPhases;
}
// Output row at a stored position. The inverse of 3 modulo 16 is 11.
NEMO_W2_INLINE constexpr int Row(int at) {
  const int phase=at/kPhaseRows, i=at%kPhaseRows, half=i/24, wave=i%24/6;
  return half*(kOut/2)+(((phase+kPhases*5-wave*5)*11)%kPhases+i%6*kPhases)*4+wave;
}
NEMO_W2_INLINE constexpr int FirstPhase(int line) { return line*kLineRows/kPhaseRows; }
constexpr int kExtraPhases=5;
NEMO_W2_INLINE constexpr unsigned Offset(int line,int column) {
  return (unsigned(line)*kIn+column)*kLineBytes;
}

// Sixteen scale codes per word: eight stored rows by two blocks of 32 inputs,
// 256 inputs apart. A lane of the decode kernel reads eight adjacent words.
NEMO_W2_INLINE constexpr unsigned ScaleWord(int at,int block) {
  return (unsigned(at/kLineRows*8+block%8)*32+at%kLineRows/8)*8+block/16;
}
NEMO_W2_INLINE constexpr unsigned ScaleCode(int at,int block) {
  return ScaleWord(at,block)*16+block/8%2*8+at%8;
}

// Reorder the row-major UE8M0 matrix before expert_scales::Pack<true>.
inline std::vector<uint8_t> OrderScales(std::span<const uint8_t> raw) {
  if (raw.size()!=kScaleCodes) throw std::invalid_argument("invalid W2 scale matrix");
  std::vector<uint8_t> out(raw.size());
  for (int at=0;at<kOut;++at) for (int b=0;b<kIn/32;++b)
    out[ScaleCode(at,b)]=raw[Row(at)*(kIn/32)+b];
  return out;
}

// Transpose an 8x8 block of nibbles. Word i holds row i, low nibble first.
NEMO_W2_INLINE void Transpose(uint32_t (&v)[8]) {
  uint32_t a[8];
  for (int i=0;i<8;i+=2) {
    a[i]=(v[i]&0x0f0f0f0fu)|((v[i+1]&0x0f0f0f0fu)<<4);
    a[i+1]=((v[i]>>4)&0x0f0f0f0fu)|(v[i+1]&0xf0f0f0f0u);
  }
  uint32_t b[8];
  for (int g=0;g<8;g+=4) for (int i=0;i<2;++i) {
    b[g+i]=(a[g+i]&0x00ff00ffu)|((a[g+i+2]&0x00ff00ffu)<<8);
    b[g+i+2]=((a[g+i]>>8)&0x00ff00ffu)|(a[g+i+2]&0xff00ff00u);
  }
  for (int i=0;i<4;++i) {
    v[i]=(b[i]&0xffffu)|(b[i+4]<<16);
    v[i+4]=(b[i]>>16)|(b[i+4]&0xffff0000u);
  }
}
}  // namespace crucible::nemochonk::kernels::w2
#undef NEMO_W2_INLINE
