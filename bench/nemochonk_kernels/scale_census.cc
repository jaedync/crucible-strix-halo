// SPDX-License-Identifier: Apache-2.0
// c++ -std=c++20 -O3 bench/nemochonk_kernels/scale_census.cc -o scale_census
// ./scale_census /path/to/NemoChonk-Nano-95B-A7B-Preview
#include "../../engine/model/nemochonk/kernels/expert_scales.h"
#include "../../engine/model/nemochonk/loader.h"
#include <array>
#include <cstdio>

using namespace crucible::nemochonk;
namespace packed = kernels::expert_scales;

struct Census {
  using Histogram=std::array<uint64_t,256>;
  Histogram matrices{}, rows{}, spans{};
  uint64_t raw_bytes=0,code_bytes=0,escapes=0;

  template<bool Down> size_t Check(const uint8_t* raw) {
    const auto words=packed::Pack<Down>({raw,packed::kScalesPerMatrix});
    constexpr unsigned width=Down ? 128 : 24;
    constexpr size_t codes=packed::kScalesPerMatrix/(Down ? 16 : 12);
    escapes+=(words.size()-codes)/(Down ? 4 : 3);
    raw_bytes+=packed::kScalesPerMatrix;
    code_bytes+=words.size()*sizeof(uint32_t);
    bool seen[256]={};
    int matrix=0;
    for (unsigned i=0;i<packed::kScalesPerMatrix;i+=width) {
      bool row[256]={};
      int size=0, lo=255, hi=0;
      for (unsigned j=i;j<i+width;++j) {
        int e=raw[j];
        if (!row[e]) { ++size; row[e]=true; }
        if (!seen[e]) { ++matrix; seen[e]=true; }
        lo=std::min(lo,e);
        hi=std::max(hi,e);
        Require(packed::Read<Down>(words.data(),j)==e,"prefill mismatch");
        if (!(j%4)) {
          auto quad=packed::UnpackScaleQuad<Down>(words.data(),j/4);
          Require(!std::memcmp(raw+j,&quad,sizeof(quad)),"decode mismatch");
        }
      }
      ++rows[size];
      ++spans[hi-lo+1];
    }
    ++matrices[matrix];
    return Aligned(words.size()*sizeof(uint32_t));
  }

  void Print(const char* name) const {
    Require(raw_bytes==uint64_t(kMoe+1)*kExperts*packed::kScalesPerMatrix,"missing scale matrices");
    std::printf("%s: verified=%zu packed_bytes=%zu escapes=%zu\n",name,raw_bytes,code_bytes,escapes);
    auto print=[](const char* label,const Histogram& h) {
      std::printf("  %s",label);
      for (unsigned i=0;i<h.size();++i) if (h[i]) std::printf(" %u:%zu",i,h[i]);
      std::puts("");
    };
    print("matrix cardinality",matrices);
    print("row cardinality",rows);
    print("row span",spans);
  }
};

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  const std::string root=argv[1];
  ValidateParams(ReadText(root+"/params.json"));
  const auto schema=Schema();
  const auto index=ParseIndex(ReadText(root+"/consolidated.safetensors.index.json"),schema);
  Census w1,w2;
  size_t free=0,allocated=0;
  for (int i=0;i<4;++i) {
    File file(root+"/"+Shard(i));
    const auto header=file.Header();
    const size_t base=header.size()+8;
    for (const auto& e:ParseNemoHeader(header,schema,file.size-base)) {
      if (!e.name.ends_with(".weight_scale")) continue;
      uint8_t raw[packed::kScalesPerMatrix];
      Require(index.at(e.name)==i && e.end-e.start==sizeof(raw),"unexpected scale matrix");
      file.Read(base+e.start,raw,sizeof(raw));
      const auto bytes=e.name.ends_with(".w2.weight_scale") ? w2.Check<true>(raw) : w1.Check<false>(raw);
      if (free<bytes) { free=8<<20; allocated+=free; }
      free-=bytes;
    }
  }
  w1.Print("W1");
  w2.Print("W2");
  std::printf("Scale slabs: %zu bytes. Saved %zu bytes.\n",allocated,w1.raw_bytes+w2.raw_bytes-allocated);
}
