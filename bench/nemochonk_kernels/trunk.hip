// SPDX-License-Identifier: Apache-2.0
// Measure every unscaled main-model matrix separately. K=4 is a four-tap
// control, not an estimate of the complete fused recurrent kernel.
#include "../../engine/model/nemochonk/kernels/huffman_device.h"
#include "../../engine/model/nemochonk/kernels/panel.h"
#include "measure.h"
#include "../../tests/nemochonk/huffman_fixture.h"
#include "trunk_data.h"
#include <bit>
#include <cstring>
#include <random>
#include <stdexcept>

namespace crucible::nemochonk::kernels::huffman {
[[maybe_unused]] static __global__ void FourTap(const uint16_t* w,const float* x,float* y,int rows) {
  const int row=blockIdx.x*256+threadIdx.x;
  if (row>=rows) return;
  const auto rs=StreamRsrc(reinterpret_cast<const uint32_t*>(w),rows*8);
  const auto p=__builtin_amdgcn_raw_buffer_load_b64(rs,row*8,0,kCold);
  y[row]=Dot2(Dot2(0,p[0],x),p[1],x+2);
}

}  // namespace crucible::nemochonk::kernels::huffman

namespace {
namespace h=crucible::nemochonk::kernels::huffman;
using fixture::Buffer;

struct Probe {
  Buffer<uint16_t> native;
  Buffer<uint32_t> words, lut;
  Buffer<h::Row> index;
  Buffer<float> input, plain, packed;
  int rows, k, blocks;
  unsigned escape;

  static std::vector<float> Input(int k,int tokens=4) {
    std::vector<float> v(tokens*k);
    std::mt19937 rng(0x1151);
    for (auto& z:v) z=(int(rng()>>8)-0x800000)*0x1p-23f;
    return v;
  }

  Probe(const trunk::Matrix& m,const h::Packed& p) :
    native(m.data),words(p.words),lut(std::vector<uint32_t>(p.table.begin(),p.table.end())),
    index(p.rows),input(Input(m.k,8)),plain(m.n*8+32),packed(m.n*8+32),rows(m.n),k(m.k),
    blocks((p.rows.size()+h::kWaves-1)/h::kWaves),escape(p.escape_bits) {}

  h::View View() const {
    return {words.ptr,index.ptr,lut.ptr,unsigned(words.n),unsigned(index.n),escape};
  }

  template<unsigned K,unsigned Batch>
  hipError_t Huff() {
    h::HuffmanGemv<K,Batch><<<blocks,h::kNemoThreads>>>(words.ptr,words.n*4,index.ptr,
        reinterpret_cast<const crucible::U32x4*>(lut.ptr),escape,input.ptr,packed.ptr,index.n);
    return hipGetLastError();
  }

  template<unsigned Batch>
  hipError_t Run(bool compressed) {
    if (!compressed) {
      if (k!=4) return crucible::nemochonk::kernels::DenseDecode(
          native.ptr,input.ptr,plain.ptr,Batch,rows,k,rows,nullptr);
      h::FourTap<<<(rows+255)/256,256>>>(native.ptr,input.ptr,plain.ptr,rows);
      return hipGetLastError();
    }
    if constexpr (Batch==1) if (k==4) return Huff<4,1>();
    return h::ProjectExact(View(),input.ptr,packed.ptr,Batch,rows,k,nullptr,0,nullptr);
  }

  void Reset() {
    // Poison each batch separately so an earlier width cannot hide a missing store.
    NK_CHECK(hipMemset(plain.ptr,0xff,plain.n*sizeof(float)));
    NK_CHECK(hipMemset(packed.ptr,0x7f,packed.n*sizeof(float)));
  }

  template<unsigned Batch> void Check(const std::string& name) {
    auto a=plain.Get(),b=packed.Get();
    for (size_t i=0;i<Batch*rows;++i)
      if (!std::isfinite(a[i]) || std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))
        throw std::runtime_error(name+" output mismatch at "+std::to_string(i));
    for (size_t i=Batch*rows;i<a.size();++i)
      if (std::bit_cast<uint32_t>(a[i])!=0xffffffffu || std::bit_cast<uint32_t>(b[i])!=0x7f7f7f7fu)
        throw std::runtime_error(name+" write beyond active rows");
  }

  template<unsigned Batch> void Compare(measure::Timer& timer,const std::string& name) {
    auto launch=[&](bool b){return Run<Batch>(b);};
    Reset();
    NK_CHECK(launch(false));
    NK_CHECK(launch(true));
    Check<Batch>(name);
    const std::string label=name+"/"+std::to_string(Batch);
    std::printf("parity %s rows=%u ulp=0\n",label.c_str(),rows*Batch);
    // Warmups and measured iterations both consist of AB or BA pairs.
    // Compare the actual timed outputs before poisoning the next pair.
    int side=0;
    auto before=[&] {
      if (side%2==0) {
        if (side) Check<Batch>(name);
        Reset();
      }
      ++side;
    };
    timer.Compare(label,native.n*2,2.*native.n*Batch,before,launch);
    Check<Batch>(name);
  }
};

void Test(measure::Timer& timer,const trunk::Matrix& m,bool all_widths=false) {
  const auto pack=h::Pack(m.data);
  if (pack.rows.size()*h::kCols!=m.data.size()) throw std::runtime_error("wrong row count");
  for (size_t r=0;r<pack.rows.size();++r) {
    auto decoded=h::DecodeRow(pack,r);
    if (!std::equal(decoded.begin(),decoded.end(),m.data.data()+r*h::kCols))
      throw std::runtime_error(m.name+" host round-trip mismatch");
  }
  std::printf("matrix %s n=%d k=%d raw=%zu packed=%zu fallback=%zu\n",m.name.c_str(),
              m.n,m.k,m.data.size()*2,pack.Bytes(),pack.RawRows());
  Probe p(m,pack);
  p.Compare<1>(timer,m.name);
  if (m.k==3072 && (all_widths || m.data.size()*2>=(24u<<20))) {
    p.Compare<2>(timer,m.name);
    p.Compare<3>(timer,m.name);
    p.Compare<4>(timer,m.name);
  }
}

// Include the cost of reconstructing a temporary BF16 matrix. Only one
// workspace is live at a time, even when every layer uses compression.
void Prefill(measure::Timer& timer,const trunk::Matrix& m) {
  namespace k=crucible::nemochonk::kernels;
  Probe p(m,h::Pack(m.data));
  constexpr int tokens=256;
  Buffer<uint16_t> scratch(m.data.size());
  Buffer<float> x(Probe::Input(m.k,tokens)),a(tokens*m.n),b(a.n);
  NK_CHECK(k::PrepareInput(x.ptr,x.ptr,x.n,false,nullptr));
  auto launch=[&](int decode) {
    if (decode) NK_CHECK(h::ExpandRows(p.View(),0,m.n,scratch.ptr,nullptr));
    return k::DensePanel(decode ? scratch.ptr : p.native.ptr,x.ptr,decode ? b.ptr : a.ptr,
                         tokens,m.n,m.k,m.n,nullptr);
  };
  NK_CHECK(launch(0));
  NK_CHECK(launch(1));
  if (scratch.Get()!=m.data || std::memcmp(a.Get().data(),b.Get().data(),a.n*sizeof(float)))
    throw std::runtime_error("BF16 prefill round trip failed");
  timer.Compare("unpack_"+std::to_string(m.n),0,2.*tokens*m.k*m.n,launch);
}

void Exact(measure::Timer& timer) {
  for (const auto s : huffman_fixture::shapes) {
    trunk::Matrix m{std::to_string(s.n)+"x"+std::to_string(s.k),s.n,s.k,
                    huffman_fixture::Weights(s.n,s.k,false)};
    const auto packed=h::Pack(m.data);
    std::printf("matrix %s raw=%zu packed=%zu fallback=%zu flush_mib=64\n",
                m.name.c_str(),m.data.size()*2,packed.Bytes(),packed.RawRows());
    Probe p(m,packed);
    p.Compare<1>(timer,m.name);
    p.Compare<4>(timer,m.name);
    p.Compare<8>(timer,m.name);
  }
}

void Synthetic(measure::Timer& timer) {
  std::mt19937 rng(0xbaf);
  for (int width:{4,768,1536,3072}) {
    trunk::Matrix m{"fixture_"+std::to_string(width),9*3072/width,width,std::vector<uint16_t>(9*3072)};
    for (size_t i=0;i<m.data.size();++i)
      m.data[i]=i/3072==3 ? uint16_t((rng()%0x7000)+1) : uint16_t(0x3b00+(rng()%512));
    auto pack=h::Pack(m.data);
    if (pack.RawRows()!=1) throw std::runtime_error("fixture must cover native fallback");
    Test(timer,m);
    if (width==3072) {
      Probe p(m,pack);
      Buffer<uint16_t> restored(m.data.size());
      NK_CHECK(h::ExpandRows(p.View(),0,3,restored.ptr,nullptr));
      NK_CHECK(h::ExpandRows(p.View(),3,6,restored.ptr+3*m.k,nullptr));
      if (restored.Get()!=m.data) throw std::runtime_error("partial expansion mismatch");
      p.Compare<2>(timer,m.name);
      p.Compare<3>(timer,m.name);
      p.Compare<4>(timer,m.name);
    }
  }
}
}  // namespace

int main(int argc,char** argv) try {
  measure::Timer timer;
  if (argc==2 && std::string_view(argv[1])=="--exact") Exact(timer);
  else if (argc==2 && std::string_view(argv[1])=="--self-test") Synthetic(timer);
  else if (argc==3 && std::string_view(argv[2])=="--prefill") {
    trunk::Each(argv[1],1,[&](const auto& m) {
      if (m.name=="layers.0.attention.wk.weight" || m.name=="layers.0.attention.wv.weight") Prefill(timer,m);
    });
  } else if (argc==3 || (argc==4 && std::string_view(argv[3])=="--all-widths")) {
    std::string_view id=argv[2];
    if (id.size()!=1 || id[0]<'1' || id[0]>'3') throw std::invalid_argument("shard must be 1, 2 or 3");
    int shard=id[0]-'0';
    auto count=trunk::Each(argv[1],shard,[&](const auto& m){Test(timer,m,argc==4);});
    std::printf("complete shard=%d matrices=%d\n",shard,count);
  } else throw std::runtime_error("usage: trunk_bench --exact | --self-test | CHECKPOINT --prefill | CHECKPOINT SHARD_NUMBER [--all-widths]");
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr,"trunk: %s\n",ex.what());
  return 1;
}
