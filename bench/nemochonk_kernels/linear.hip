// SPDX-License-Identifier: Apache-2.0
#include "measure.h"
#include "../../engine/model/nemochonk/kernels/panel.h"
#include <cstring>
#include <random>

using namespace crucible::nemochonk::kernels;
using fixture::Buffer;
using std::to_string;
namespace fs = std::filesystem;

// Reference snapshot 9cd610c3. The first layer-12 expert starts at the
// supplied offset. Its 512 W1/S1/W2/S2 records are contiguous in file order.
static void Load(const fs::path& file, size_t offset, void* dst, size_t bytes) {
  std::ifstream in(file,std::ios::binary);
  in.seekg(offset);
  std::vector<char> block(8<<20);
  while (bytes) {
    size_t chunk = std::min(bytes,block.size());
    if (!in.read(block.data(),chunk)) {
      std::fprintf(stderr,"Short checkpoint read: %s\n",file.c_str());
      std::exit(1);
    }
    NK_CHECK(hipMemcpy(dst,block.data(),chunk,hipMemcpyHostToDevice));
    dst = static_cast<char*>(dst)+chunk;
    bytes -= chunk;
  }
}

static void SetInput(float* x, size_t n) {
  std::vector<float> data(1<<18);
  std::mt19937 rng(42);
  for (auto& v:data) v = (int(rng()%255)-127)/128.f;
  while (n) {
    const size_t count = std::min(n,data.size());
    NK_CHECK(hipMemcpy(x,data.data(),count*sizeof(float),hipMemcpyHostToDevice));
    x += count;
    n -= count;
  }
}

static void Dense(measure::Timer& timer, const fs::path& root, bool head) {
  const int k = 3072, n = head ? 262144 : (4 * 3072);
  const size_t bytes = size_t(n)*k*2;
  Buffer<uint16_t> w(size_t(n)*k);
  const std::string file = head ? "consolidated-00004-of-00004.safetensors" : "consolidated-00001-of-00004.safetensors";
  Load(root/file,head ? 12849768 : 288793874,w.ptr,bytes);
  Buffer<float> x(256*k), y(256*n);
  SetInput(x.ptr,x.n);
  if (!head) {
    Buffer<float> scales(size_t(n)*k/32);
    Buffer<int> bad(std::vector<int>{0});
    Load(root/file,2132128,scales.ptr,scales.n*sizeof(float));
    NK_CHECK(PrepareDense(w.ptr,scales.ptr,w.n,bad.ptr,nullptr));
    if (bad.Get()[0]) { std::fprintf(stderr,"Invalid qscale tensor\n"); std::exit(1); }
  }
  NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,!head,nullptr));
  for (int rows:{1,4}) {
    timer.Compare(std::string(head ? "head_" : "dense_")+to_string(rows),bytes,2.*k*n*rows,[&](int b) {
      if (b) return DenseDecode(w.ptr,x.ptr,y.ptr,rows,n,k,n,nullptr);
      linear::DenseKernel<linear::kCold><<<dim3(n/4,rows),linear::kNemoThreads>>>(w.ptr,x.ptr,y.ptr,n,k,n);
      return hipGetLastError();
    });
  }
  if (head) return;
  timer.Compare("dense_panel256",0,2.*k*n*256,[&](int b) {
    if (b) return DensePanel(w.ptr,x.ptr,y.ptr,256,n,k,n,nullptr);
    return DensePrefillLds(w.ptr,x.ptr,y.ptr,256,n,k,n,nullptr);
  });
  timer.Compare("dense_pf256",0,2.*k*n*256,[&](int b) {
    if (b) return DensePrefillLds(w.ptr,x.ptr,y.ptr,256,n,k,n,nullptr);
    return DensePrefill(w.ptr,x.ptr,y.ptr,256,n,k,n,nullptr);
  });
}

struct Experts {
  static constexpr size_t bytes = 4096*768/2, matrix = bytes + bytes/16;
  Buffer<uint8_t> weights{512*2*matrix};
  Buffer<const uint8_t*> table{4*512};
  explicit Experts(const fs::path& root) {
    Load(root/"consolidated-00001-of-00004.safetensors",4373216042ull,weights.ptr,weights.n);
    std::vector<const uint8_t*> views(table.n);
    // Safetensors keys use lexicographic order; the router uses numeric IDs.
    std::vector<int> order(512);
    for (int i=0;i<512;++i) order[i]=i;
    std::sort(order.begin(),order.end(),[](int a,int b){return to_string(a)<to_string(b);});
    for (int i=0;i<512;++i) {
      const int e=order[i];
      const auto* p = weights.ptr+i*2*matrix;
      views[e] = p;
      views[512+e] = p+bytes;
      views[1024+e] = p+matrix;
      views[1536+e] = p+matrix+bytes;
    }
    NK_CHECK(hipMemcpy(table.ptr,views.data(),table.n*sizeof(views[0]),hipMemcpyHostToDevice));
  }

  void Verify(measure::Timer& timer,int rows,bool down,int shift) {
    const int slots=rows*10, k=down ? 4096 : 768, n=down ? 768 : 4096;
    Buffer<float> x(size_t(down ? slots : rows)*k), y(size_t(slots)*n), ref(y.n);
    SetInput(x.ptr,x.n);
    NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,true,nullptr));
    std::vector<int> ids(slots);
    for (int i=0;i<slots;++i) ids[i]=((i%10+shift*(i/10))*73+17)%512;
    Buffer<int> di(ids);
    auto launch=[&](bool reuse) {
      if (reuse) return ExpertDecode(table.ptr,di.ptr,rows,x.ptr,y.ptr,down,false,nullptr);
      dim3 grid(n/4,slots);
      if (down) linear::ExpertKernel<6,4096,768,true><<<grid,128>>>(table.ptr,di.ptr,x.ptr,ref.ptr,false);
      else linear::ExpertKernel<6,768,4096,false><<<grid,128>>>(table.ptr,di.ptr,x.ptr,ref.ptr,false);
      return hipGetLastError();
    };
    NK_CHECK(launch(false));
    NK_CHECK(launch(true));
    if (std::memcmp(y.Get().data(),ref.Get().data(),y.n*sizeof(float))) {
      std::fprintf(stderr,"verify outputs differ\n");
      std::exit(1);
    }
    int distinct=10+(rows-1)*shift;
    auto tag=std::string(down ? "W2" : "W1")+"_R"+to_string(rows)+"_unique"+to_string(distinct);
    timer.Compare(tag,distinct*matrix,2.*k*n*slots,launch);
  }

  void Run(measure::Timer& timer, int rows, bool down, const std::string& mode) {
    const int slots = rows*10, k = down ? 4096 : 768, n = down ? 768 : 4096;
    Buffer<float> x(size_t(down ? slots : rows)*k), y(size_t(slots)*n);
    SetInput(x.ptr,x.n);
    NK_CHECK(PrepareInput(x.ptr,x.ptr,x.n,true,nullptr));
    std::vector<int> ids(slots);
    for (int i=0;i<slots;++i) ids[i] = (i*73+17)%512;
    Buffer<int> indices(ids), perm(slots), ordinal(slots);
    Buffer<Tile> tiles(TileBound(slots));
    const auto tag = std::string(down ? "W2_" : "W1_") + to_string(rows);
    if (rows<=8) {
      timer.Compare(tag,slots*matrix,2.*k*n*slots,[&](int b) {
        dim3 grid(n/4,slots);
        auto submit=[&]<bool Rotate>() {
          if (down) linear::ExpertKernel<linear::kCold,4096,768,Rotate><<<grid,128>>>(table.ptr,indices.ptr,x.ptr,y.ptr,false);
          else linear::ExpertKernel<linear::kCold,768,4096,Rotate><<<grid,128>>>(table.ptr,indices.ptr,x.ptr,y.ptr,false);
        };
        if (b) submit.template operator()<true>();
        else submit.template operator()<false>();
        return hipGetLastError();
      });
      return;
    }
    NK_CHECK(GroupRoutes(indices.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
    if (mode=="paired" || mode=="panel") {
      const bool panel=mode=="panel";
      timer.Compare(tag,0,2.*k*n*slots,[&](int b) {
        auto project=panel ? (b ? ExpertPanel : ExpertPrefillPacked) : (b ? ExpertPrefillPacked : ExpertPrefillLds);
        return project(table.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,down,false,nullptr);
      });
      return;
    }
    if (rows<=16) {
      timer.Compare(tag,0,2.*k*n*slots,[&](int b) {
        if (!b) return ExpertDecode(table.ptr,indices.ptr,rows,x.ptr,y.ptr,down,false,nullptr);
        NK_CHECK(GroupRoutes(indices.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
        return ExpertPrefillLds(table.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,down,false,nullptr);
      });
      return;
    }
    timer.Compare(tag,0,2.*k*n*slots,[&](int b) {
      if (b) return ExpertPrefillLds(table.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,down,false,nullptr);
      return ExpertPrefill(table.ptr,tiles.ptr,perm.ptr,slots,x.ptr,y.ptr,down,false,nullptr);
    });
  }
};

int main(int argc, char** argv) {
  if (argc!=3) { std::fprintf(stderr,"usage: linear_bench checkpoint-dir decode|prefill|dense|paired|panel|verify\n"); return 2; }
  measure::Timer timer;
  const fs::path root = argv[1];
  const std::string mode = argv[2];
  if (mode=="verify") {
    Experts data(root);
    for (int rows:{2,3,4}) for (int shift:{0,3,10}) for (bool down:{false,true})
      data.Verify(timer,rows,down,shift);
  } else if (mode=="dense") {
    Dense(timer,root,false);
    Dense(timer,root,true);
  } else if (mode=="prefill" || mode=="decode" || mode=="paired" || mode=="panel") {
    Experts data(root);
    for (int rows : {1,4,8,9,16,128,512,4096}) {
      if ((rows<=8) != (mode=="decode")) continue;
      if ((mode=="paired" || mode=="panel") && rows<128) continue;
      for (bool down : {false,true}) data.Run(timer,rows,down,mode);
    }
  } else return 2;
  return 0;
}
