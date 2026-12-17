// SPDX-License-Identifier: Apache-2.0
#include "measure.h"
#include "mx8_data.h"
#include "../../engine/model/nemochonk/kernels/mxfp8.h"

#include <bit>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>

using fixture::Buffer;
using namespace crucible::nemochonk::kernels;
namespace data = mx8_data;

struct Projection {
  Buffer<uint16_t> bf;
  Buffer<float> q;
  Buffer<uint8_t> code, exp;
  Mx8Matrix mx;
  explicit Projection(const data::Matrix& m)
      : bf(m.weight),q(m.scale),code(bf.n),exp(q.n),mx{code.ptr,exp.ptr,m.n,m.k} {
    Buffer<int> bad(std::vector<int>{0});
    NK_CHECK(PackMx8(bf.ptr,q.ptr,code.ptr,exp.ptr,m.n,m.k,bad.ptr,nullptr));
    if (bad.Get()[0]) throw std::runtime_error("invalid pair: "+m.name);
  }

  void Inspect(const data::Matrix& m, data::Errors& errors) const {
    const auto gpu=code.Get(), powers=exp.Get();
    for (size_t block=0;block<powers.size();++block) {
      const float scale=m.scale[block];
      if (powers[block]!=data::ScaleExponent(scale)) throw std::runtime_error("UE8M0 mismatch: "+m.name);
      for (int i=0;i<32;++i) {
        size_t j=block*32+i;
        auto w=m.weight[j];
        if (data::Encode(data::Expand(w)/scale)!=gpu[j])
          throw std::runtime_error("E4M3FN mismatch: "+m.name+" at "+std::to_string(j));
        errors.Add(w,data::Decode(gpu[j])*scale);
      }
    }
  }

  void Compare(measure::Timer& timer) {
    const int n=mx.n,k=mx.k;
    std::mt19937 rng(1151);
    std::vector<float> host(256*k);
    for (float& x:host) x=(int(rng()%8193)-4096)*0x1p-12f;
    Buffer<float> x(host), y(256*n), reference(256*n);
    Buffer<int> bad(std::vector<int>{0});
    NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,true,nullptr));
    NK_CHECK(PrepareDense(bf.ptr,q.ptr,bf.n,bad.ptr,nullptr));
    if (bad.Get()[0]) throw std::runtime_error("bad BF16 staging scale");
    for (int rows : {1,2,3,4,256}) {
      auto launch=[&](int b) {
        if (b) return Mx8Project(mx,x.ptr,y.ptr,rows,n,false,nullptr);
        if (rows>8) return DensePrefillLds(bf.ptr,x.ptr,reference.ptr,rows,n,k,n,nullptr);
        return DenseDecode(bf.ptr,x.ptr,reference.ptr,rows,n,k,n,nullptr);
      };
      NK_CHECK(launch(0));
      NK_CHECK(launch(1));
      auto a=reference.Get(),b=y.Get();
      for (int j=0;j<rows*n;++j) {
        if (!std::isfinite(a[j]) || std::bit_cast<unsigned>(a[j])!=std::bit_cast<unsigned>(b[j]))
          throw std::runtime_error("packed projection differs from prepared BF16 at "+std::to_string(j));
      }
      std::string label="mx8_"+std::to_string(n)+"x"+std::to_string(k)+"_"+std::to_string(rows);
      std::printf("%s bitwise_outputs=%d baseline_bytes=%zu packed_bytes=%zu\n",label.c_str(),rows*n,2*bf.n,code.n+exp.n);
      // GB/s counts original BF16 bytes for both arms. The packed stream
      // contains 33/64 as many bytes. Only the GEMV reuses one complete row.
      timer.Compare(label,rows<=4 ? 2*bf.n : 0,2.*rows*n*k,launch);
      if (rows==256) {
        auto panel=[&](int wide) {
          if (wide) return Mx8Panel(mx,x.ptr,y.ptr,rows,n,nullptr);
          return launch(1);
        };
        NK_CHECK(panel(1));
        if (std::memcmp(y.Get().data(),a.data(),a.size()*sizeof(float)))
          throw std::runtime_error("wide panel differs from BF16");
        timer.Compare(label+"_panel",0,2.*rows*n*k,panel);
      }
    }
  }
};

int main(int argc, char** argv) try {
  if (argc!=3 || (std::string(argv[2])!="verify" && std::string(argv[2])!="bench")) {
    std::fprintf(stderr,"usage: mx8_bench SHARD_1 verify|bench\n");
    return 2;
  }
  bool verify=std::string(argv[2])=="verify";
  measure::Timer timer;
  std::set<std::pair<int,int>> shapes;
  data::Errors errors;
  int matrices=0;
  data::Each(argv[1],[&](const data::Matrix& m) {
    ++matrices;
    bool first=shapes.emplace(m.n,m.k).second;
    if (!verify && !first) return;
    Projection p(m);
    if (verify) p.Inspect(m,errors);
    else p.Compare(timer);
  });
  if (matrices!=104 || shapes.size()!=6) throw std::runtime_error("unexpected MXFP8 coverage");
  if (verify) {
    if (errors.count!=1233125376) throw std::runtime_error("incomplete MXFP8 scan");
    std::printf("pack_bitwise=1 matrices=%d weights=%llu scales=%llu changed=%llu rms=%.9g relative=%.9g max_abs=%.9g\n",
                matrices,(unsigned long long)errors.count,(unsigned long long)errors.count/32,
                (unsigned long long)errors.changed,errors.Rms(),errors.RelativeRms(),double(errors.max_abs));
  }
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr,"MXFP8: %s\n",ex.what());
  return 1;
}
