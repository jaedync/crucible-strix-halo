// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define NEMO_SCALE_INLINE __host__ __device__ __forceinline__
#else
#define NEMO_SCALE_INLINE inline
#endif

namespace crucible::nemochonk::kernels::expert_scales {
// W1: two words per row. Each word stores a base and twelve 2-bit deltas.
// W2: eight words per row. Sixteen 2-bit codes use the palette 119..122.
// A tagged word points to raw quads after the fixed-size code plane.
// Escape a tag collision too. No exponent or exponent ordering is lost.
constexpr unsigned kScalesPerMatrix=4096*768/32;
constexpr uint32_t kEscape=0xffff0000u;
constexpr unsigned kBase=119;
static_assert(kScalesPerMatrix/12+kScalesPerMatrix/4<65536);

template<bool Down>
inline std::vector<uint32_t> Pack(std::span<const uint8_t> raw) {
  if (raw.size()!=kScalesPerMatrix || std::memchr(raw.data(),255,kScalesPerMatrix))
    throw std::invalid_argument("invalid UE8M0 matrix");
  constexpr unsigned width=Down ? 16 : 12;
  std::vector<uint32_t> words(kScalesPerMatrix/width);
  for (unsigned i=0;i<kScalesPerMatrix;i+=width) {
    unsigned base=kBase;
    if constexpr (!Down) {
      base=raw[i];
      for (unsigned j=1;j<width;++j) if (raw[i+j]<base) base=raw[i+j];
    }
    uint32_t code=Down ? 0 : base<<24;
    unsigned range=0;
    for (unsigned j=0;j<width;++j) {
      const unsigned delta=raw[i+j]-base;
      range|=delta;
      code|=delta<<(2*j);
    }
    if (range>3 || code>=kEscape) {
      const unsigned offset=words.size();
      words.resize(offset+width/4);
      std::memcpy(words.data()+offset,raw.data()+i,width);
      code=kEscape|offset;
    }
    words[i/width]=code;
  }
  return words;
}

// First split the two nibbles. Then spread the two fields in each nibble
// to separate bytes. A single multiply would carry across adjacent fields.
NEMO_SCALE_INLINE uint32_t ExpandQuad(uint32_t word,unsigned group,unsigned base) {
  const uint32_t code=(word>>(8*group))&255u;
  const uint32_t pair=(code*0x1001u)&0x000f000fu;
  return ((pair*0x41u)&0x03030303u)+base*0x01010101u;
}

template<bool Down>
NEMO_SCALE_INLINE uint32_t UnpackScaleQuad(const uint32_t* words,unsigned q) {
  constexpr unsigned groups=Down ? 4 : 3;
  const uint32_t word=words[q/groups];
  if (word>=kEscape) return words[(word&65535u)+q%groups];
  return ExpandQuad(word,q%groups,Down ? kBase : word>>24);
}

template<bool Down>
NEMO_SCALE_INLINE uint8_t FromWord(const uint32_t* words,uint32_t word,unsigned i) {
  constexpr unsigned width=Down ? 16 : 12;
  if (word>=kEscape) return words[(word&65535u)+(i%width)/4]>>(8*(i%4));
  const unsigned base=Down ? kBase : word>>24;
  return base+((word>>(2*(i%width)))&3u);
}

template<bool Down>
NEMO_SCALE_INLINE uint8_t Read(const uint32_t* words,unsigned i) {
  constexpr unsigned width=Down ? 16 : 12;
  return FromWord<Down>(words,words[i/width],i);
}
}  // namespace crucible::nemochonk::kernels::expert_scales
#undef NEMO_SCALE_INLINE
