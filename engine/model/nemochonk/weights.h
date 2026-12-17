#pragma once
#include "loader.h"
#include <array>
#include <cmath>
#include <memory>
#include <new>
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#include "kernels/gdp.h"
#include "kernels/huffman_device.h"
#include "kernels/mxfp8.h"
#endif

namespace crucible::nemochonk {
class Buffer {
 public:
  Buffer() = default;
  explicit Buffer(size_t bytes) { Allocate(bytes); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Allocate(size_t n) {
    Require(!ptr_ && n, "bad allocation request");
#ifdef __HIPCC__
    HIP_OK(hipMalloc(reinterpret_cast<void**>(&ptr_), n));
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}));
#endif
  }
  ~Buffer() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK_CLEANUP(hipFree(ptr_));
#else
    ::operator delete(ptr_,std::align_val_t{256});
#endif
  }
  uint8_t* Data() const { return ptr_; }
  static void Upload(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyHostToDevice));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Fetch(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpy(dst,src,bytes,hipMemcpyDeviceToHost));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  static void Copy(void* dst, const void* src, size_t bytes) {
#ifdef __HIPCC__
    HIP_OK(hipMemcpyAsync(dst,src,bytes,hipMemcpyDeviceToDevice,0));
#else
    std::memcpy(dst,src,bytes);
#endif
  }
  void Zero(size_t n) {
#ifdef __HIPCC__
    HIP_OK(hipMemsetAsync(ptr_,0,n,0));
#else
    std::memset(ptr_,0,n);
#endif
  }
 private:
  uint8_t* ptr_ = nullptr;
};

inline uint64_t Reservation(int context) {
  Require(context > 0 && context <= kNemoContext, "context outside 1..1048576");
  return kResident + kTables + (256ULL<<20) + 262144 + 6440ULL*context;
}
inline void CheckScales(const std::string& name, const uint8_t* src, size_t bytes) {
  if (name.ends_with(".qscale_weight")) {
    Require(bytes%4 == 0, "partial scale");
    for (size_t i = 0; i < bytes; i += 4) {
      uint32_t bits;
      std::memcpy(&bits,src+i,4);
      Require(bits && bits < 0x7f800000u && !(bits & 0x7fffffu), "expected positive power-of-two qscale");
    }
  } else if (name.ends_with(".weight_scale")) {
    Require(!std::memchr(src,255,bytes), "invalid UE8M0 scale");
  }
}

#ifdef __HIPCC__
// Build these before allocating the expert arenas. The largest transient pair
// (the BF16 head and its host encoding) never overlaps the full resident model.
struct LosslessMatrix {
  Buffer words, rows, table;
  kernels::huffman::View view{};

  void Load(std::span<const uint16_t> raw) {
    const auto packed = kernels::huffman::Pack(raw);
    words.Allocate(packed.words.size()*sizeof(uint32_t));
    rows.Allocate(packed.rows.size()*sizeof(kernels::huffman::Row));
    table.Allocate(sizeof(packed.table));
    Buffer::Upload(words.Data(),packed.words.data(),packed.words.size()*sizeof(uint32_t));
    Buffer::Upload(rows.Data(),packed.rows.data(),packed.rows.size()*sizeof(kernels::huffman::Row));
    Buffer::Upload(table.Data(),packed.table.data(),sizeof(packed.table));
    view = {reinterpret_cast<const uint32_t*>(words.Data()),
            reinterpret_cast<const kernels::huffman::Row*>(rows.Data()),
            reinterpret_cast<const uint32_t*>(table.Data()),unsigned(packed.words.size()),
            unsigned(packed.rows.size()),packed.escape_bits};
  }
};

struct ScaledMatrix {
  Buffer packed;
  kernels::Mx8Matrix view{};

  void Load(const uint16_t* w, const float* scales, int n, int k, int* bad) {
    const size_t count = size_t(n)*k;
    packed.Allocate(count+count/32);
    HIP_OK(kernels::PackMx8(w,scales,packed.Data(),packed.Data()+count,n,k,bad,nullptr));
    view = {packed.Data(),packed.Data()+count,n,k};
  }
};
#endif

struct NemoCapacityError : std::runtime_error { using std::runtime_error::runtime_error; };
class Weights {
 public:
  explicit Weights(const std::string& root, int context) {
    ValidateParams(ReadText(root + "/params.json"));
    auto schema = Schema();
    auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"),schema);
    // Reject incomplete downloads before reserving tens of GiB. Stream checks the reopened files too.
#ifdef __HIPCC__
    std::unordered_map<std::string,uint64_t> offsets;
#endif
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema) sizes[index.at(key)] += t.Bytes();
    for (int i=0;i<4;++i) {
      File file(root + "/" + Shard(i));
      auto header = file.Header();
      Require(file.size-8-header.size() == sizes[i], "incomplete shard");
      for (const auto& e : ParseNemoHeader(header,schema,sizes[i])) {
        Require(index.at(e.name) == i, "wrong shard");
#ifdef __HIPCC__
        if (schema.at(e.name).dtype != "U8") offsets.emplace(e.name,8+header.size()+e.start);
#endif
      }
    }
    const auto need = Reservation(context);
#ifdef __HIPCC__
    size_t available = 0, total = 0;
    HIP_OK(hipMemGetInfo(&available,&total));
    if (available < need) throw NemoCapacityError("insufficient GPU memory for this context");
    PackProjections(root,schema,index,offsets);
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    Require(pages > 0 && page > 0 && uint64_t(pages)*page >= need, "insufficient host memory");
#endif
    Reserve(schema,index);
    Stream(root,schema,index,[&](const std::string& key, uint64_t offset, const uint8_t* src, size_t size) {
      CheckScales(key,src,size);
#ifdef __HIPCC__
      // The 256-byte arena alignment leaves room for these expanded scalars.
      if (key.ends_with(".A_log") || key.ends_with(".dt_bias")) {
        std::array<float,kernels::kGdpHeads> expanded;
        for (size_t j=0;j<expanded.size();++j)
          expanded[j] = kernels::format::Expand(reinterpret_cast<const uint16_t*>(src)[j]);
        Buffer::Upload(address_.at(key),expanded.data(),sizeof(expanded));
        return;
      }
#endif
      Buffer::Upload(address_.at(key) + offset,src,size);
    });
    MakeTables();
#ifdef __HIPCC__
    StackFilters();
#endif
  }
  const uint16_t* Bf(const std::string& key) const {
    return reinterpret_cast<const uint16_t*>(address_.at(key));
  }
  const float* Float(const std::string& key) const {
    return reinterpret_cast<const float*>(address_.at(key));
  }
  const uint8_t* const* Experts(int group) const {
    return reinterpret_cast<const uint8_t* const*>(tables_.Data()) + group*4*kExperts;
  }
#ifdef __HIPCC__
  kernels::Mx8Matrix Mx8(const std::string& key) const { return scaled_.at(key).view; }
  kernels::huffman::View Lossless(const std::string& key) const { return lossless_.at(key).view; }
  kernels::GdpWeights Gdp(int layer) const { return gdp_[layer]; }
#endif
 private:
#ifdef __HIPCC__
  void PackProjections(const std::string& root, Layout& schema, const Index& index,
                       const std::unordered_map<std::string,uint64_t>& offsets) {
    const size_t max_count = size_t(kDenseWidth)*kWidth;
    Buffer source(max_count*2), scales(max_count/8), error(sizeof(int));
    error.Zero(sizeof(int));
    auto read = [&](const std::string& name, void* dst) {
      auto& t = schema.at(name);
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name),dst,t.Bytes());
      t.resident = false;  // Stream still checks the header, but skips this payload.
    };
    for (const auto& [name,t] : schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight")) continue;
      const auto key = name.substr(0,name.size()-7);
      const auto scale = key+".qscale_weight";
      const int n = t.shape[0], k = t.shape[1];
      if (schema.contains(scale)) {
        std::vector<uint16_t> raw(size_t(n)*k);
        std::vector<float> qs(raw.size()/32);
        read(name,raw.data());
        read(scale,qs.data());
        Buffer::Upload(source.Data(),raw.data(),t.Bytes());
        Buffer::Upload(scales.Data(),qs.data(),qs.size()*sizeof(float));
        scaled_[key].Load(reinterpret_cast<uint16_t*>(source.Data()),reinterpret_cast<float*>(scales.Data()),
                          n,k,reinterpret_cast<int*>(error.Data()));
      } else if (key=="output" || (k==kWidth && (n==9216 || n==4608))) {
        std::vector<uint16_t> raw(size_t(n)*k);
        read(name,raw.data());
        lossless_[key].Load(raw);
      }
    }
    int bad;
    Buffer::Fetch(&bad,error.Data(),sizeof(bad));
    Require(!bad,"invalid MXFP8 weight or scale");
  }
  void StackFilters() {
    filters_.Allocate(kGdp*kernels::kGdpChannels*4*sizeof(uint16_t));
    auto* dst = reinterpret_cast<uint16_t*>(filters_.Data());
    int layer = 0;
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      auto p = "layers."+std::to_string(i)+".attention.";
      gdp_[layer++] = {dst,Bf(p+"o_norm.weight"),Float(p+"decay.A_log"),Float(p+"decay.dt_bias")};
      for (auto [part,count] : {std::pair{"q",3072},{"k",9216},{"v",4608}}) {
        Buffer::Copy(dst,Bf(p+part+"_conv1d.weight"),count*4*sizeof(uint16_t));
        dst += count*4;
      }
    }
  }
  Buffer filters_;
  std::array<kernels::GdpWeights,kGdp> gdp_;
  std::unordered_map<std::string,ScaledMatrix> scaled_;
  std::unordered_map<std::string,LosslessMatrix> lossless_;
#endif
  void Reserve(const Layout& schema, const Index& index) {
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema) if (t.resident) sizes[index.at(key)] += Aligned(t.Bytes());
    for (int i=0; i<4; ++i) arenas_[i].Allocate(sizes[i]);
    for (const auto& [key,t] : schema) {
      if (!t.resident) continue;
      auto i = index.at(key);
      sizes[i] -= Aligned(t.Bytes());
      address_.emplace(key,arenas_[i].Data()+sizes[i]);
    }
  }
  void MakeTables() {
    std::vector<const uint8_t*> pointers;
    auto group = [&](const std::string& prefix) {
      for (const auto* name : {".w1.weight",".w1.weight_scale",".w2.weight",".w2.weight_scale"})
        for (int i=0;i<kExperts;++i)
          pointers.push_back(address_.at(prefix + ".experts." + std::to_string(i) + name));
    };
    for (size_t i=1;i<kPattern.size();++i)
      if (kPattern[i]=='E') group("layers." + std::to_string(i-1));
    group("mtp_layers.0");
    Require(pointers.size()*sizeof(void*) == kTables,"incorrect expert layout");
    tables_.Allocate(kTables);
    Buffer::Upload(tables_.Data(),pointers.data(),kTables);
  }
  std::array<Buffer,4> arenas_;
  std::unordered_map<std::string,uint8_t*> address_;
  Buffer tables_;
};
}  // namespace crucible::nemochonk
