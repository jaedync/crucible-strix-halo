#pragma once
#include "loader.h"
#include <array>
#include <cmath>
#include <memory>
#include <new>
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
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

struct NemoCapacityError : std::runtime_error { using std::runtime_error::runtime_error; };
class Weights {
 public:
  explicit Weights(const std::string& root, int context) {
    ValidateParams(ReadText(root + "/params.json"));
    auto schema = Schema();
    auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"),schema);
    // Reject incomplete downloads before reserving tens of GiB. Stream checks the reopened files too.
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema) sizes[index.at(key)] += t.Bytes();
    for (int i=0;i<4;++i) {
      File file(root + "/" + Shard(i));
      auto header = file.Header();
      Require(file.size-8-header.size() == sizes[i], "incomplete shard");
      for (auto& e : ParseNemoHeader(header,schema,sizes[i])) Require(index.at(e.name) == i, "wrong shard");
    }
    const auto need = Reservation(context);
#ifdef __HIPCC__
    size_t available = 0, total = 0;
    HIP_OK(hipMemGetInfo(&available,&total));
    if (available < need) throw NemoCapacityError("insufficient GPU memory for this context");
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    Require(pages > 0 && page > 0 && uint64_t(pages)*page >= need, "insufficient host memory");
#endif
    Reserve(schema,index);
    Stream(root,schema,index,[&](const std::string& key, uint64_t offset, const uint8_t* src, size_t size) {
      CheckScales(key,src,size);
      Buffer::Upload(address_.at(key) + offset,src,size);
    });
    MakeTables();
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
 private:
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
