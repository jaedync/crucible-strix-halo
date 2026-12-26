#pragma once
#include "draft_loader.h"
#include "../../switches.h"
#include "loader.h"
#include "vision.h"
#include <array>
#include <cmath>
#include <deque>
#include <memory>
#include <new>
#include <optional>
#ifdef __HIPCC__
#include "../../gfx1151/common.h"
#include "kernels/gdp.h"
#include "kernels/huffman_device.h"
#include "kernels/g64.h"
#include "kernels/native_prefill.h"
#include "kernels/sparse_decode.h"
#include "trunk_device.h"
#else
#include "trunk_pack.h"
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
  bool TryAllocate(size_t n) noexcept {
    if (ptr_ || !n) return false;
#ifdef __HIPCC__
    const hipError_t err = hipMalloc(reinterpret_cast<void**>(&ptr_), n);
    if (err != hipSuccess) {
      ptr_ = nullptr;
      (void)hipGetLastError();
      return false;
    }
    return ptr_ != nullptr;
#else
    ptr_ = static_cast<uint8_t*>(::operator new(n, std::align_val_t{256}, std::nothrow));
    return ptr_ != nullptr;
#endif
  }
  void Reset() {
    if (!ptr_) return;
#ifdef __HIPCC__
    HIP_OK(hipFree(ptr_));
#else
    ::operator delete(ptr_, std::align_val_t{256});
#endif
    ptr_ = nullptr;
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

inline uint64_t Reservation(int context, bool exact = true, bool vision = false,
                            std::optional<trunk::NativePrefill> native_override = std::nullopt) {
  Require(context > 0 && context <= kNemoContext, "context outside 1..1048576");
  // Covers sizeof(Workspace) + kBank + gpu::kSnapshots, checked in forward.h.
  const uint64_t base = (exact ? kResident : kPackedResident) + kTables + kWorkspaceBudget + (256ULL<<20) + 262144 + 6440ULL*context;
  uint64_t total = vision ? base + kVisionResident + kVisionWorkspaceBytes : base;
#ifdef __HIPCC__
  const auto opt = trunk::ParseOption(SwitchText("CRUCIBLE_NEMO_TRUNK"), exact);
  const auto mode = native_override ? *native_override : opt.native_prefill;
  Require(!exact || mode == trunk::NativePrefill::kOff, "native prefill requires non-exact inference");
  if (!opt.dir.empty()) total = trunk::Reservation(total, trunk::Pack{});
  total += trunk::NativePrefillReservation(mode);
#else
  (void)native_override;
#endif
  return total;
}
// Admission at session creation covers only allocations after engine load.
// Unified dynamic paged KV pool shares physical pages across all 1..16 slots.
// Each additional slot holds O(1) GDP bank, eight verification states, draft
// anchor, prior logits, and a 64 KiB device page table (no static per-slot KV).
inline uint64_t AdditionalReservation(int context, int slots, bool resume, int cache_mib) {
  Require(context>0 && context<=kNemoContext && slots>=1 && slots<=kMaxSlots && cache_mib>=0,
          "invalid session memory plan");
  constexpr uint64_t mib=1ULL<<20;
  // Single-slot lookup also uses the packed pass. Each peer needs
  // 104.25 MiB beyond the previous four-row rollback bank.
  const uint64_t shared=(64 + (resume && slots>1 ? slots*32 : 0))*mib;
  // LookupIndex uses up to two 14-byte chains plus a four-byte token per
  // ring entry. Round up to a power of two and allow two bucket arrays.
  const uint64_t lookup=slots*(64ULL*context + mib);
  return cache_mib*mib + shared + lookup + uint64_t(slots-1)*(272*mib);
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

// Only unscaled, non-vision matrices reach this check. Embeddings need
// random access, and the four-tap filters feed the recurrent kernel.
inline bool LosslessProjection(std::string_view key, int width) {
  return key!="tok_embeddings" && (width==kWidth || width==1536 || width==kLatent);
}

#ifdef __HIPCC__
// Slab arena eliminates per-matrix ROCm BO fragmentation (~0.6 MiB/BO) while keeping
// every suballocation 256-byte aligned.
class DeviceSlabArena {
 public:
  uint8_t* Alloc(size_t bytes) {
    const size_t n = Aligned(bytes);
    if (n == 0) return nullptr;
    if (slabs_.empty() || n > free_) {
      const size_t cap = std::max(n, kSlabBytes);
      slabs_.emplace_back(cap);
      free_ = cap;
    }
    free_ -= n;
    return slabs_.back().Data() + free_;
  }
 private:
  static constexpr size_t kSlabBytes = 32ULL << 20;
  std::deque<Buffer> slabs_;
  size_t free_ = 0;
};

// Standalone test helper for single-matrix lossless Huffman device loads.
struct LosslessMatrix {
  Buffer words, rows, table;
  kernels::huffman::View view{};

  void Load(std::span<const uint16_t> raw) {
    const auto packed = kernels::huffman::Pack(raw);
    words.Allocate(packed.words.size() * sizeof(uint32_t));
    rows.Allocate(packed.rows.size() * sizeof(kernels::huffman::Row));
    table.Allocate(sizeof(packed.table));
    Buffer::Upload(words.Data(), packed.words.data(), packed.words.size() * sizeof(uint32_t));
    Buffer::Upload(rows.Data(), packed.rows.data(), packed.rows.size() * sizeof(kernels::huffman::Row));
    Buffer::Upload(table.Data(), packed.table.data(), sizeof(packed.table));
    view = {reinterpret_cast<const uint32_t*>(words.Data()),
            reinterpret_cast<const kernels::huffman::Row*>(rows.Data()),
            reinterpret_cast<const uint32_t*>(table.Data()),
            unsigned(packed.words.size()), unsigned(packed.rows.size()), packed.escape_bits};
  }
};

inline size_t GroupedMatrixBytes(int n, int k, int bits = 8) noexcept {
  const size_t count = size_t(n) * size_t(k);
  const size_t bytes = count * size_t(bits) / 8;
  return Aligned(bytes + count / (bits == 8 ? 32 : 16));
}

inline size_t ScaledMatrixBytes(int n, int k) noexcept {
  const size_t count = size_t(n) * size_t(k);
  return Aligned(count + count / 32);
}
#endif

struct NativeOverlayBytes {
  uint64_t mx8_dsa = 0;
  uint64_t mx8_dense = 0;
  uint64_t mx8_shared = 0;
  uint64_t mx8_indexer = 0;
  uint64_t bf16_gdp = 0;
  uint64_t bf16_gdp_logits = 0;
  uint64_t bf16_routed = 0;
  uint64_t bf16_indexer = 0;
  uint64_t bf16_head = 0;
  uint64_t Total() const noexcept {
    return mx8_dsa + mx8_dense + mx8_shared + mx8_indexer + bf16_gdp + bf16_gdp_logits +
           bf16_routed + bf16_indexer + bf16_head;
  }
};

struct NemoCapacityError : std::runtime_error { using std::runtime_error::runtime_error; };
class Weights {
 public:
  explicit Weights(const std::string& root, int context, bool exact=true, bool vision=false,
                   const std::string& draft_overlay={},
                   const std::string& draft_overlay_sha256={}, bool raw_bf16=false,
                   std::optional<trunk::NativePrefill> native_prefill_override = std::nullopt,
                   bool load_native_head = false, bool load_native_lossless = false)
      : exact_(exact), vision_(vision), raw_bf16_(raw_bf16) {
    Require(!raw_bf16 || exact, "raw BF16 projections require exact mode");
    const char* trunk_spec = SwitchText("CRUCIBLE_NEMO_TRUNK");
#ifdef __HIPCC__
    const auto trunk_opt = trunk::ParseOption(trunk_spec, exact_);
    native_prefill_ = native_prefill_override ? *native_prefill_override : trunk_opt.native_prefill;
    Require(!exact_ || (native_prefill_ == trunk::NativePrefill::kOff && !load_native_head && !load_native_lossless),
            "native prefill overlay requires non-exact inference");
#else
    Require(!trunk_spec, "CRUCIBLE_NEMO_TRUNK requires a HIP build");
    Require(!native_prefill_override || *native_prefill_override == trunk::NativePrefill::kOff,
            "native prefill requires a HIP build");
    (void)load_native_head;
    (void)load_native_lossless;
#endif
    ValidateParams(ReadText(root + "/params.json"));
    auto schema = Schema(vision_,raw_bf16_);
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
    // kResident already counts full BF16 weights plus .qscale_weight, so raw_bf16
    // (which keeps BF16 weights and drops .qscale_weight) is strictly bounded by it.
    const auto need = Reservation(context, exact_, vision_, native_prefill_override);
    DraftOverlay draft(exact_,schema,draft_overlay,draft_overlay_sha256);
    draft_overlay_sha256_ = draft.Sha256Hex();
#ifdef __HIPCC__
    size_t available = 0, total = 0;
    HIP_OK(hipMemGetInfo(&available,&total));
    if (available < need) throw NemoCapacityError("insufficient GPU memory for this context");
    if (!trunk_opt.dir.empty()) trunk_.Load(trunk_opt.dir,root,schema);
    if (exact_) {
      PackProjections(root,schema,index,offsets);
    } else {
      PackG64(root,schema,index,offsets,draft);
      if (native_prefill_ != trunk::NativePrefill::kOff || load_native_head) {
        PackNativePrefill(root, schema, index, offsets, native_prefill_, load_native_head, load_native_lossless);
      }
    }
#else
    Require(!draft.Loaded(), "draft overlay requires a HIP build");
    const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    Require(pages > 0 && page > 0 && uint64_t(pages)*page >= need, "insufficient host memory");
#endif
    Reserve(schema,index);
    Stream(root,schema,index,[&](const std::string& key, uint64_t offset, const uint8_t* src, size_t size) {
#ifdef __HIPCC__
      if (auto* trained=draft.Find(key,offset,size)) src=trained;
      if (CompactScales(key)) {
        Require(offset==0,"partial expert scale matrix");
        const std::span<const uint8_t> raw(src,size);
        const auto words=key.ends_with(".w2.weight_scale") ? kernels::expert_scales::Pack<true>(kernels::w2::OrderScales(raw))
                                                          : kernels::expert_scales::Pack<false>(raw);
        StoreScales(key,words);
        return;
      }
#endif
      CheckScales(key,src,size);
#ifdef __HIPCC__
      // The 256-byte arena alignment leaves room for these expanded scalars.
      if (key.ends_with(".A_log") || key.ends_with(".dt_bias") || key.ends_with("_logit")) {
        std::array<float,kernels::kGdpHeads> expanded;
        for (size_t j=0;j<size/sizeof(uint16_t);++j)
          expanded[j] = kernels::format::Expand(reinterpret_cast<const uint16_t*>(src)[j]);
        Buffer::Upload(address_.at(key),expanded.data(),size*2);
        return;
      }
#endif
      Buffer::Upload(address_.at(key) + offset,src,size);
    });
    MakeTables();
#ifdef __HIPCC__
    draft.Finish();
    if (exact_) {
      kernels::linear::StripeW2<><<<dim3(kLatent/16,kExperts,kMoe+1),256>>>(
          reinterpret_cast<uint8_t* const*>(tables_.Data()));
      HIP_OK(hipGetLastError());
    } else ReorderW2();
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
  bool HasVision() const noexcept { return vision_; }
  bool RawBf16() const noexcept { return raw_bf16_; }
  const std::string& DraftOverlaySha256() const noexcept { return draft_overlay_sha256_; }
#ifdef __HIPCC__
  const LinJob* Trunk(const std::string& key) const { return trunk_.Find(key); }
  const std::string& TrunkDigest() const { return trunk_.Digest(); }
  trunk::NativePrefill NativePrefill() const noexcept { return native_prefill_; }
  const NativeOverlayBytes& NativeBytes() const noexcept { return native_bytes_; }
  bool HasMx8(const std::string& key) const { return scaled_.contains(key); }
  bool HasLossless(const std::string& key) const { return lossless_.contains(key); }
  bool HasNativeGdp(const std::string& key) const { return native_gdp_.contains(key); }
  bool HasQ8(const std::string& key) const { return grouped_.contains(key); }
  kernels::Mx8Matrix Mx8(const std::string& key) const { return scaled_.at(key); }
  kernels::huffman::View Lossless(const std::string& key) const { return lossless_.at(key); }
  kernels::g64::Matrix NativeGdp(const std::string& key) const { return native_gdp_.at(key); }
  kernels::GdpWeights Gdp(int layer) const { return gdp_[layer]; }
  bool Exact() const { return exact_; }
  kernels::g64::Matrix Q8(const std::string& key) const { return grouped_.at(key); }
#endif
 private:
  const bool exact_;
  const bool vision_;
  const bool raw_bf16_;
  std::string draft_overlay_sha256_;
#ifdef __HIPCC__
  trunk::Sidecar<Buffer> trunk_;
  using Offsets = std::unordered_map<std::string,uint64_t>;
  // Preserve routing, routed expert down projections, and index scores at eight bits.
  // Pack the readout separately. GDP output needs a finer scale than the concatenated input.
  static int ProjectionBits(const std::string& key,int n,int k) {
    if (key.starts_with("mtp")) return n%32==0 && k%512==0 && !key.ends_with(".gate") ? 4 : 8;
    if (!key.starts_with("layers.")) return 8;
    if (key.find(".attention.")!=std::string::npos && key.find(".indexer.")==std::string::npos) return 6;
    if (key.ends_with(".w1") || key.ends_with(".w2")) return 5;
    return 8;
  }
  kernels::huffman::View LoadLossless(const std::string& key, std::span<const uint16_t> raw) {
    const auto packed = kernels::huffman::Pack(raw);
    uint8_t* words_ptr = lossless_arena_.Alloc(packed.words.size() * sizeof(uint32_t));
    uint8_t* rows_ptr = lossless_arena_.Alloc(packed.rows.size() * sizeof(kernels::huffman::Row));
    uint8_t* table_ptr = lossless_arena_.Alloc(sizeof(packed.table));
    Buffer::Upload(words_ptr, packed.words.data(), packed.words.size() * sizeof(uint32_t));
    Buffer::Upload(rows_ptr, packed.rows.data(), packed.rows.size() * sizeof(kernels::huffman::Row));
    Buffer::Upload(table_ptr, packed.table.data(), sizeof(packed.table));
    const kernels::huffman::View view{
        reinterpret_cast<const uint32_t*>(words_ptr),
        reinterpret_cast<const kernels::huffman::Row*>(rows_ptr),
        reinterpret_cast<const uint32_t*>(table_ptr),
        unsigned(packed.words.size()),
        unsigned(packed.rows.size()),
        packed.escape_bits};
    lossless_[key] = view;
    return view;
  }
  void PackG64(const std::string& root, Layout& schema, const Index& index, const Offsets& offsets, DraftOverlay& draft) {
    // Pre-size one contiguous GPU arena for all Q4/Q5/Q6/Q8 projections (1 BO instead of ~168 BOs).
    constexpr int high = 65536;
    std::unordered_map<std::string, bool> gdp_handled;
    size_t grouped_total = 0;
    for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
      const auto p = "layers." + std::to_string(i) + ".attention.";
      if (schema.at(p + "wq.weight").resident) {
        grouped_total += GroupedMatrixBytes(kernels::kGdpInput, kWidth, 4);
        for (auto part : {"wq", "wk", "wv", "wo_gate"}) gdp_handled[p + part + ".weight"] = true;
      }
      grouped_total += GroupedMatrixBytes(kernels::kGdpLogits, kWidth, 8);
      gdp_handled[p + "w_decay.weight"] = true;
      gdp_handled[p + "w_beta.weight"] = true;
    }
    for (const auto& [name, t] : schema) {
      if (!t.resident || gdp_handled.contains(name) || t.dtype != "BF16" || t.shape.size() != 2 ||
          t.shape[1] % 64 || !name.ends_with(".weight") || name == "tok_embeddings.weight" ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0, name.size() - 7);
      if (key == "output") {
        grouped_total += GroupedMatrixBytes(high, kWidth, 8);
        grouped_total += GroupedMatrixBytes(kVocab - high, kWidth, 6);
        continue;
      }
      const int bits = ProjectionBits(key, int(t.shape[0]), int(t.shape[1]));
      grouped_total += GroupedMatrixBytes(int(t.shape[0]), int(t.shape[1]), bits);
    }
    if (grouped_total) grouped_arena_.Allocate(grouped_total);
    size_t grouped_pos = 0;
    auto alloc_grouped = [&](const std::string& key, int n, int k, int bits = 8) -> kernels::g64::Matrix& {
      const size_t count = size_t(n) * size_t(k);
      const size_t bytes = count * size_t(bits) / 8;
      const size_t span = GroupedMatrixBytes(n, k, bits);
      Require(grouped_pos + span <= grouped_total, "grouped arena overflow");
      uint8_t* ptr = grouped_arena_.Data() + grouped_pos;
      grouped_pos += span;
      auto& view = grouped_[key];
      view = {ptr, reinterpret_cast<uint16_t*>(ptr + bytes), n, k,
              bits == 8 && k == kWidth && n != kVocab && n % 128 == 0, bits};
      return view;
    };

    Buffer source(kStage), scales(kStage/16), error(sizeof(int));
    std::vector<uint16_t> raw(kStage/2);
    std::vector<float> qs(kStage/64);
    error.Zero(sizeof(int));
    auto* bad=reinterpret_cast<int*>(error.Data());
    auto* w=reinterpret_cast<uint16_t*>(source.Data());
    auto read=[&](const std::string& name, size_t start, size_t bytes, void* dst) {
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name)+start,dst,bytes);
      schema.at(name).resident=false;
    };
    // Pack complete rows into the final allocation. The two heads share
    // one BF16 upload per slice, without a second read of the checkpoint.
    auto append=[&](const std::string& key, kernels::g64::Matrix dst, int first, int source_row=0) {
      const auto name=key+".weight", scale=key+".qscale_weight";
      const int n=std::min(dst.n-first,int(schema.at(name).shape[0])-source_row), k=dst.k;
      const int step=int(raw.size()/k/64)*64;
      for (int i=0;i<n;i+=step) {
        const int rows=std::min(n-i,step);
        const size_t start=size_t(source_row+i)*k, count=size_t(rows)*k;
        auto* trained=draft.Find(name,start*2,count*2);
        if (trained) {
          schema.at(name).resident=false;
          if (schema.contains(scale)) schema.at(scale).resident=false;
          Buffer::Upload(w,trained,count*2);
        } else {
          read(name,start*2,count*2,raw.data());
          Buffer::Upload(w,raw.data(),count*2);
        }
        // The drafter file already supplies the learned BF16 values.
        if (!trained && schema.contains(scale)) {
          // Match the official projection before requantizing. The BF16
          // source already carries the exponent, not an unscaled FP8 code.
          read(scale,start/8,count/8,qs.data());
          Buffer::Upload(scales.Data(),qs.data(),count/8);
          HIP_OK(kernels::PrepareDense(w,reinterpret_cast<float*>(scales.Data()),count,bad,nullptr));
        }
        const size_t offset=size_t(first+i)*k;
        if (dst.bits==8) {
          HIP_OK(kernels::g64::Pack<false>(w,{dst.values+offset,dst.scales+offset/64,rows,k,dst.panel},bad));
        } else {
          // Each slice starts at a panel boundary in both bit planes.
          auto* extra=dst.values+size_t(dst.n)*k/2+offset*(dst.bits-4)/8;
          HIP_OK(kernels::g64::PackLow(w,{dst.values+offset/2,dst.scales+offset/32,rows,k,false,dst.bits,0,dst.row_major},bad,extra));
        }
      }
      return n;
    };
    for (size_t i=0;i<kPattern.size();++i) if (kPattern[i]=='M') {
      const auto p="layers."+std::to_string(i)+".attention.";
      if (schema.at(p+"wq.weight").resident) {
        auto& input = alloc_grouped(p+"input", kernels::kGdpInput, kWidth, 4);
        int first=0;
        for (auto part:{"wq","wk","wv","wo_gate"}) first+=append(p+part,input,first);
      }
      auto& logits = alloc_grouped(p+"logits", kernels::kGdpLogits, kWidth, 8);
      const int beta_start=append(p+"w_decay",logits,0);
      append(p+"w_beta",logits,beta_start);
    }
    for (const auto& [name,t]:schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || t.shape[1]%64 ||
          !name.ends_with(".weight") || name=="tok_embeddings.weight" || schema::IsVisionTensor(name)) continue;
      const auto key=name.substr(0,name.size()-7);
      if (key=="output") {
        auto& head = alloc_grouped(key, high, kWidth, 8);
        head.panel = false;
        append(key, head, 0);
        auto& tail = alloc_grouped("output_tail", kVocab - high, kWidth, 6);
        tail.row_major = true;
        append(key, tail, 0, high);
        continue;
      }
      const int bits=ProjectionBits(key,int(t.shape[0]),int(t.shape[1]));
      append(key, alloc_grouped(key, int(t.shape[0]), int(t.shape[1]), bits), 0);
    }
    Require(grouped_pos == grouped_total, "grouped arena size mismatch");
    int invalid;
    Buffer::Fetch(&invalid,bad,sizeof(invalid));
    Require(!invalid,"invalid projection weight or scale");
  }
  void PackNativePrefill(const std::string& root, const Layout& schema, const Index& index,
                         const Offsets& offsets, trunk::NativePrefill mode, bool load_head,
                         bool load_lossless) {
    const bool want_mx8 = trunk::NativePrefillNeedsMx8(mode);
    const bool want_bf16 = trunk::NativePrefillNeedsBf16(mode);
    const size_t max_count = size_t(kDenseWidth) * kWidth;
    Buffer source, scales, error;
    if (want_mx8 || (want_bf16 && !load_lossless)) {
      source.Allocate(max_count * 2);
      error.Allocate(sizeof(int));
      error.Zero(sizeof(int));
    }
    if (want_mx8) scales.Allocate(max_count / 8);

    // Pre-size single contiguous arena for all MXFP8 native prefill weights (1 BO instead of 152 BOs).
    size_t scaled_total = 0;
    if (want_mx8) {
      for (const auto& [name, t] : schema) {
        if (t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
            schema::IsVisionTensor(name)) continue;
        const auto key = name.substr(0, name.size() - 7);
        if (!key.starts_with("layers.")) continue;
        if (schema.contains(key + ".qscale_weight")) {
          scaled_total += ScaledMatrixBytes(int(t.shape[0]), int(t.shape[1]));
        }
      }
      if (scaled_total) scaled_arena_.Allocate(scaled_total);
    }
    size_t scaled_pos = 0;

    auto read = [&](const std::string& name, void* dst) {
      const auto& t = schema.at(name);
      File file(root + "/" + Shard(index.at(name)));
      file.Read(offsets.at(name), dst, t.Bytes());
    };

    // Compact Q5_G32 (wq/wv/wo_gate) + Q4_G32 (wk, matching full-k54 decode precision) + Q6_G32 (wo)
    // in one single GPU arena (1 BO, 1,197 MiB vs 2,869 MiB Huffman). MoE/indexer/logits reuse grouped_ Q8_G64.
    if (want_bf16 && !load_lossless) {
      constexpr std::array<std::tuple<const char*, int, int>, 4> kGdpParts{{
          {"wq", 3072, 5}, {"wk", 9216, 4}, {"wv", 4608, 5}, {"wo_gate", 1536, 5},
      }};
      size_t gdp_total = 0;
      for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
        const auto p = "layers." + std::to_string(i) + ".attention.";
        for (const auto& [part, rows, bits] : kGdpParts) gdp_total += GroupedMatrixBytes(rows, kWidth, bits);
        if (!grouped_.contains(p + "wo")) gdp_total += GroupedMatrixBytes(kWidth, 1536, 6);
      }
      if (gdp_total) native_gdp_arena_.Allocate(gdp_total);
      size_t gdp_pos = 0;
      auto alloc_gdp = [&](const std::string& key, int n, int k, int bits) -> kernels::g64::Matrix {
        const size_t count = size_t(n) * size_t(k);
        const size_t bytes = count * size_t(bits) / 8;
        const size_t span = GroupedMatrixBytes(n, k, bits);
        Require(gdp_pos + span <= gdp_total, "native GDP arena overflow");
        uint8_t* ptr = native_gdp_arena_.Data() + gdp_pos;
        gdp_pos += span;
        kernels::g64::Matrix m{ptr, reinterpret_cast<uint16_t*>(ptr + bytes), n, k, false, bits};
        native_gdp_[key] = m;
        native_bytes_.bf16_gdp += span;
        return m;
      };
      auto* bad = reinterpret_cast<int*>(error.Data());
      auto* w_dev = reinterpret_cast<uint16_t*>(source.Data());
      std::vector<uint16_t> raw;
      for (size_t i = 0; i < kPattern.size(); ++i) if (kPattern[i] == 'M') {
        const auto p = "layers." + std::to_string(i) + ".attention.";
        for (const auto& [part, rows, bits] : kGdpParts) {
          const auto dst = alloc_gdp(p + part, rows, kWidth, bits);
          const size_t count = size_t(rows) * kWidth;
          raw.resize(count);
          read(p + part + ".weight", raw.data());
          Buffer::Upload(w_dev, raw.data(), count * sizeof(uint16_t));
          uint8_t* extra = bits > 4 ? (dst.values + count / 2) : nullptr;
          HIP_OK(kernels::g64::PackLow(w_dev, dst, bad, extra));
        }
        if (!grouped_.contains(p + "wo")) {
          const auto dst_wo = alloc_gdp(p + "wo", kWidth, 1536, 6);
          const size_t count = size_t(kWidth) * 1536;
          raw.resize(count);
          read(p + "wo.weight", raw.data());
          Buffer::Upload(w_dev, raw.data(), count * sizeof(uint16_t));
          uint8_t* extra = dst_wo.values + count / 2;
          HIP_OK(kernels::g64::PackLow(w_dev, dst_wo, bad, extra));
        }
      }
      Require(gdp_pos == gdp_total, "native GDP arena size mismatch");
    }

    for (const auto& [name, t] : schema) {
      if (t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0, name.size() - 7);
      const bool is_head = (key == "output");
      if (!key.starts_with("layers.") && !(load_head && is_head)) continue;
      const auto scale = key + ".qscale_weight";
      const int n = int(t.shape[0]), k = int(t.shape[1]);
      if (schema.contains(scale)) {
        if (!want_mx8) continue;
        std::vector<uint16_t> raw(size_t(n) * k);
        std::vector<float> qs(raw.size() / 32);
        read(name, raw.data());
        read(scale, qs.data());
        Buffer::Upload(source.Data(), raw.data(), t.Bytes());
        Buffer::Upload(scales.Data(), qs.data(), qs.size() * sizeof(float));
        const size_t count = size_t(n) * k;
        const size_t span = ScaledMatrixBytes(n, k);
        Require(scaled_pos + span <= scaled_total, "scaled arena overflow");
        uint8_t* dst = scaled_arena_.Data() + scaled_pos;
        scaled_pos += span;
        const bool striped = (k == kInner);
        HIP_OK(kernels::PackMx8(reinterpret_cast<uint16_t*>(source.Data()),
                                reinterpret_cast<float*>(scales.Data()),
                                dst, dst + count, n, k,
                                reinterpret_cast<int*>(error.Data()), nullptr, striped));
        scaled_[key] = {dst, dst + count, n, k, striped};
        const uint64_t bytes = uint64_t(count) + uint64_t(count) / 32;
        if (key.find(".indexer.") != std::string::npos) native_bytes_.mx8_indexer += bytes;
        else if (key.find(".attention.") != std::string::npos) native_bytes_.mx8_dsa += bytes;
        else if (key.find(".shared_experts.") != std::string::npos) native_bytes_.mx8_shared += bytes;
        else native_bytes_.mx8_dense += bytes;
      } else if ((want_bf16 && load_lossless && LosslessProjection(key, k)) || (load_head && is_head)) {
        std::vector<uint16_t> raw(size_t(n) * k);
        read(name, raw.data());
        const auto view = LoadLossless(key, raw);
        const uint64_t bytes = uint64_t(view.word_count) * 4 +
                               uint64_t(view.rows) * sizeof(kernels::huffman::Row) +
                               kernels::huffman::kTableSize * sizeof(uint32_t);
        if (is_head) native_bytes_.bf16_head += bytes;
        else if (key.find(".indexer.") != std::string::npos) native_bytes_.bf16_indexer += bytes;
        else if (key.ends_with(".w_decay") || key.ends_with(".w_beta")) native_bytes_.bf16_gdp_logits += bytes;
        else if (key.find(".attention.") != std::string::npos) native_bytes_.bf16_gdp += bytes;
        else native_bytes_.bf16_routed += bytes;
      }
    }
    Require(!want_mx8 || scaled_pos == scaled_total, "scaled arena size mismatch");
    if (want_mx8 || (want_bf16 && !load_lossless)) {
      int bad = 0;
      Buffer::Fetch(&bad, error.Data(), sizeof(bad));
      Require(!bad, "invalid native prefill weight or scale");
    }
  }
  void PackProjections(const std::string& root, Layout& schema, const Index& index,
                       const std::unordered_map<std::string,uint64_t>& offsets) {
    const size_t max_count = size_t(kDenseWidth)*kWidth;
    Buffer source(max_count*2), scales(max_count/8), error(sizeof(int));
    error.Zero(sizeof(int));
    size_t scaled_total = 0;
    if (!raw_bf16_) {
      for (const auto& [name, t] : schema) {
        if (!t.resident || t.dtype != "BF16" || t.shape.size() != 2 || !name.ends_with(".weight") ||
            schema::IsVisionTensor(name)) continue;
        const auto key = name.substr(0, name.size() - 7);
        if (schema.contains(key + ".qscale_weight")) {
          scaled_total += ScaledMatrixBytes(int(t.shape[0]), int(t.shape[1]));
        }
      }
      if (scaled_total) scaled_arena_.Allocate(scaled_total);
    }
    size_t scaled_pos = 0;
    auto read = [&](const std::string& name, void* dst) {
      auto& t = schema.at(name);
      File file(root+"/"+Shard(index.at(name)));
      file.Read(offsets.at(name),dst,t.Bytes());
      t.resident = false;  // Stream still checks the header, but skips this payload.
    };
    for (const auto& [name,t] : schema) {
      if (!t.resident || t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight") ||
          schema::IsVisionTensor(name)) continue;
      const auto key = name.substr(0,name.size()-7);
      const auto scale = key+".qscale_weight";
      const int n = int(t.shape[0]), k = int(t.shape[1]);
      if (schema.contains(scale)) {
        // The BF16 oracle streams the original matrix into the regular arena.
        if (raw_bf16_) continue;
        std::vector<uint16_t> raw(size_t(n)*k);
        std::vector<float> qs(raw.size()/32);
        read(name,raw.data());
        read(scale,qs.data());
        Buffer::Upload(source.Data(),raw.data(),t.Bytes());
        Buffer::Upload(scales.Data(),qs.data(),qs.size()*sizeof(float));
        const size_t count = size_t(n)*k;
        const size_t span = ScaledMatrixBytes(n, k);
        Require(scaled_pos + span <= scaled_total, "exact scaled arena overflow");
        uint8_t* dst = scaled_arena_.Data() + scaled_pos;
        scaled_pos += span;
        const bool striped = (k == kInner);
        HIP_OK(kernels::PackMx8(reinterpret_cast<uint16_t*>(source.Data()),
                                reinterpret_cast<float*>(scales.Data()),
                                dst, dst + count, n, k,
                                reinterpret_cast<int*>(error.Data()), nullptr, striped));
        scaled_[key] = {dst, dst + count, n, k, striped};
      } else if (LosslessProjection(key,k)) {
        std::vector<uint16_t> raw(size_t(n)*k);
        read(name,raw.data());
        LoadLossless(key, raw);
      }
    }
    Require(scaled_pos == scaled_total, "exact scaled arena size mismatch");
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
  // Decode skips zero inputs, which needs W2 by columns. Reorder it in place.
  // The scratch copy holds a few experts and is free again after the load.
  void ReorderW2() {
    constexpr int batch=32;
    static_assert(kExperts%batch==0);
    Buffer work(size_t(batch)*kernels::w2::kBytes);
    auto* planes=reinterpret_cast<uint8_t* const*>(tables_.Data());
    for (int group=0;group<=kMoe;++group)
      for (int i=0;i<kExperts;i+=batch)
        HIP_OK(kernels::sparse::Reorder(planes,(group*4+2)*kExperts+i,batch,work.Data(),nullptr));
    HIP_OK(hipDeviceSynchronize());
  }

  // The number of escape words depends on the matrix. Grow the scale
  // storage in slabs instead of scanning the checkpoint twice or making
  // one device allocation per expert. No matrix crosses a slab boundary.
  void StoreScales(const std::string& key, std::span<const uint32_t> words) {
    const size_t slab = scale_slabs_.size() < 3 ? (256ULL << 20) : (16ULL << 20);
    const auto bytes=Aligned(words.size_bytes());
    Require(bytes<=slab,"oversized scale matrix");
    if (bytes>scale_free_) {
      scale_slabs_.emplace_back(slab);
      scale_free_=slab;
    }
    scale_free_-=bytes;
    auto* dest=scale_slabs_.back().Data()+scale_free_;
    Buffer::Upload(dest,words.data(),words.size_bytes());
    address_.emplace(key,dest);
  }
  std::deque<Buffer> scale_slabs_;
  size_t scale_free_=0;
  Buffer grouped_arena_;
  std::unordered_map<std::string,kernels::g64::Matrix> grouped_;
  Buffer native_gdp_arena_;
  std::unordered_map<std::string,kernels::g64::Matrix> native_gdp_;
  Buffer filters_;
  std::array<kernels::GdpWeights,kGdp> gdp_;
  Buffer scaled_arena_;
  std::unordered_map<std::string,kernels::Mx8Matrix> scaled_;
  DeviceSlabArena lossless_arena_;
  std::unordered_map<std::string,kernels::huffman::View> lossless_;
  trunk::NativePrefill native_prefill_ = trunk::NativePrefill::kOff;
  NativeOverlayBytes native_bytes_{};
#endif
  bool CompactScales([[maybe_unused]] const std::string& key) const {
#ifdef __HIPCC__
    return !exact_ && key.ends_with(".weight_scale");
#else
    return false;
#endif
  }
  void Reserve(const Layout& schema, const Index& index) {
    std::array<uint64_t,4> sizes{};
    for (const auto& [key,t] : schema)
      if (t.resident && !CompactScales(key)) sizes[index.at(key)] += Aligned(t.Bytes());
    for (int i=0; i<4; ++i) arenas_[i].Allocate(sizes[i]);
    for (const auto& [key,t] : schema) {
      if (!t.resident || CompactScales(key)) continue;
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

// Resolve names only while loading. The forward pass uses the same typed
// schedule on CPU and GPU, with device views for the packed projections.
using BfWeight = const uint16_t*;
#ifdef __HIPCC__
using WideLogits = const float*;
using Quantized = kernels::g64::Matrix;
struct Scaled { kernels::Mx8Matrix mx; Quantized q8; int n; BfWeight raw=nullptr; int k=0; const LinJob* sidecar=nullptr; };
using Lossless = kernels::huffman::View;
struct Plain { Lossless lossless; Quantized q8; const LinJob* sidecar=nullptr; };
#else
using WideLogits = BfWeight;
using Plain = BfWeight;
struct Scaled { BfWeight weight; const float* scales; int n,k; };
using Lossless = BfWeight;
#endif
struct WideWeights { WideLogits read; BfWeight norm; };
struct DenseWeights { Scaled w1,w2; };
struct ExpertWeights {
  Plain gate,down;
  BfWeight norm;
  Plain up;
  const float* bias;
  const uint8_t* const* table;
  DenseWeights shared;
  int moe_index = -1;
};
struct RecurrentWeights {
  Lossless q,k,v,gate,decay,beta;
  Plain out;
#ifdef __HIPCC__
  kernels::GdpWeights params;
  Quantized input,logits;
  trunk::GdpInput sidecar{};
  Quantized native_q{}, native_k{}, native_v{}, native_gate{}, native_out{};
#else
  BfWeight qc,kc,vc,log,bias,norm;
#endif
};
struct AttentionWeights {
  Scaled q,k,v,iq,out;
  Plain ik,iw;
  BfWeight q_norm,q_bias,k_norm,k_bias;
};
struct LayerWeights {
  WideWeights first,shortcut;
  WideLogits write,retention;
  RecurrentWeights recurrent;
  AttentionWeights attention;
  ExpertWeights experts;
  DenseWeights dense;
  int index;
};

struct WeightPlan {
  explicit WeightPlan(const Weights& w) : w_(w) {
    int gdp=0, dsa=0, moe=0;
    for (size_t i=0;i<layers.size();++i) {
      auto& l = layers[i];
      const char kind = kPattern[i];
      const auto p = "layers."+std::to_string(kind=='E' ? i-1 : i)+".";
      const auto branch = p+(kind=='E' || kind=='-' ? "ffn" : "attention");
      const auto conn = branch+"_connection.";
      l.first = {Logits(conn+"reader.read_logit"),w.Bf(branch+"_norm.weight")};
      if (i+1<layers.size() && kPattern[i+1]=='E')
        l.shortcut = {Logits(p+"shortcut_moe_reader.read_logit"),w.Bf(p+"shortcut_moe_pre_norm.weight")};
      l.write = Logits(conn+"writer.write_logit");
      l.retention = Logits(conn+"writer.discount.retention_logit");
      switch (kind) {
        case 'M': l.index=gdp++; l.recurrent=GdpLayer(p+"attention.",l.index); break;
        case '*': l.index=dsa++; l.attention=Attention(p+"attention."); break;
        case '-': l.dense=Dense(p+"ffn.ffn.",kDenseWidth); break;
        case 'E': l.experts=Experts(p,moe++); break;
      }
    }
    readout = {Logits("wide_residual_readout.read_logit"),w.Bf("norm.weight")};
    embedding = w.Bf("tok_embeddings.weight");
#ifdef __HIPCC__
    if (!w.Exact()) {
      target_head=w.Q8("output");
      target_tail=w.Q8("output_tail");
      if (w.HasLossless("output")) head=View("output");
    } else head=View("output");
#else
    head=View("output");
#endif
    input = Mx("mtp_linear",kWidth,2*kWidth);
    embed_norm = w.Bf("mtp_norm_e.weight");
    hidden_norm = w.Bf("mtp_norm_h.weight");
    final_norm = w.Bf("mtp_norm.weight");
    const std::string p = "mtp_layers.0.";
    shortcut_norm = w.Bf(p+"shortcut_moe_pre_norm.weight");
    attention_norm = w.Bf(p+"attention_norm.weight");
    ffn_norm = w.Bf(p+"ffn_norm.weight");
    draft_attention = Attention(p+"attention.");
    draft_experts = Experts(p,kMoe);
    if (w.HasVision()) {
      vision.loaded = true;
      vision.patch_conv = w.Bf("vision_encoder.patch_conv.weight");
      vision.ln_pre = w.Bf("vision_encoder.ln_pre.weight");
      vision.pre_mm_projector_norm = w.Bf("pre_mm_projector_norm.weight");
      vision.patch_merger = w.Bf("patch_merger.merging_layer.weight");
      vision.adapter_w_in = w.Bf("vision_language_adapter.w_in.weight");
      vision.adapter_w_out = w.Bf("vision_language_adapter.w_out.weight");
      for (int i = 0; i < kVisionLayers; ++i) {
        const std::string lp = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        vision.layers[i] = {
            w.Bf(lp + "attention_norm.weight"),
            w.Bf(lp + "ffn_norm.weight"),
            w.Bf(lp + "attention.wq.weight"),
            w.Bf(lp + "attention.wk.weight"),
            w.Bf(lp + "attention.wv.weight"),
            w.Bf(lp + "attention.wo.weight"),
            w.Bf(lp + "feed_forward.w1.weight"),
            w.Bf(lp + "feed_forward.w2.weight"),
            w.Bf(lp + "feed_forward.w3.weight"),
        };
      }
    }
  }
  std::array<LayerWeights,kPattern.size()> layers{};
  WideWeights readout;
  BfWeight embedding,embed_norm,hidden_norm,final_norm,shortcut_norm,attention_norm,ffn_norm;
  Lossless head{};
#ifdef __HIPCC__
  Quantized target_head{},target_tail{};
#endif
  Scaled input;
  AttentionWeights draft_attention;
  ExpertWeights draft_experts;
  VisionWeightsPlan vision;
 private:
  WideLogits Logits(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Float(key);
#else
    return w_.Bf(key);
#endif
  }
  Lossless View(const std::string& key) const {
#ifdef __HIPCC__
    return w_.Lossless(key);
#else
    return w_.Bf(key+".weight");
#endif
  }
  Scaled Mx(const std::string& key, int n, int k=kWidth) const {
#ifdef __HIPCC__
    if (w_.RawBf16()) return {{},{},n,w_.Bf(key+".weight"),k};
    const auto mx = w_.HasMx8(key) ? w_.Mx8(key) : kernels::Mx8Matrix{};
    if (auto* job=w_.Trunk(key)) return {mx,{},n,nullptr,0,job};
    if (w_.Exact()) return {w_.Mx8(key),{},n};
    return {mx,w_.Q8(key),n};
#else
    return {w_.Bf(key+".weight"),w_.RawBf16() ? nullptr : w_.Float(key+".qscale_weight"),n,k};
#endif
  }
  Plain Projection(const std::string& key) const {
#ifdef __HIPCC__
    const auto ll = w_.HasLossless(key) ? w_.Lossless(key) : Lossless{};
    if (auto* job=w_.Trunk(key)) return {ll,{},job};
    if (!w_.Exact()) return {ll,w_.Q8(key)};
    return {View(key),{}};
#else
    return w_.Bf(key+".weight");
#endif
  }
  DenseWeights Dense(const std::string& p, int inner) const {
    return {Mx(p+"w1",inner),Mx(p+"w2",kWidth,inner)};
  }
  ExpertWeights Experts(const std::string& p, int index) const {
    return {Projection(p+"gate"),Projection(p+"routed_expert_down_proj"),
            w_.Bf(p+"routed_expert_norm.weight"),Projection(p+"routed_expert_up_proj"),
            w_.Float(p+"router_biases"),w_.Experts(index),Dense(p+"shared_experts.",kInner),
            index};
  }
  RecurrentWeights GdpLayer(const std::string& p, int index) const {
#ifdef __HIPCC__
    const bool has_ll = w_.HasLossless(p+"wq");
    const Lossless lq = has_ll ? View(p+"wq") : Lossless{};
    const Lossless lk = has_ll ? View(p+"wk") : Lossless{};
    const Lossless lv = has_ll ? View(p+"wv") : Lossless{};
    const Lossless lg = has_ll ? View(p+"wo_gate") : Lossless{};
    const Lossless ld = has_ll ? View(p+"w_decay") : Lossless{};
    const Lossless lb = has_ll ? View(p+"w_beta") : Lossless{};
    const auto opt_gdp = [&](const std::string& name) {
      return w_.HasNativeGdp(name) ? w_.NativeGdp(name) : Quantized{};
    };
    const Quantized nq = opt_gdp(p+"wq"), nk = opt_gdp(p+"wk"), nv = opt_gdp(p+"wv"), ng = opt_gdp(p+"wo_gate");
    const Quantized nat_wo = w_.HasNativeGdp(p+"wo") ? w_.NativeGdp(p+"wo")
                                                     : (w_.HasQ8(p+"wo") ? w_.Q8(p+"wo") : Quantized{});
    if (auto* q=w_.Trunk(p+"wq")) {
      trunk::GdpInput input{q,w_.Trunk(p+"wk"),w_.Trunk(p+"wv"),w_.Trunk(p+"wo_gate")};
      Require(input.k && input.v && input.gate,"incomplete GDP input");
      return {lq,lk,lv,lg,ld,lb,Projection(p+"wo"),w_.Gdp(index),{},w_.Q8(p+"logits"),input,nq,nk,nv,ng,nat_wo};
    }
    if (!w_.Exact()) return {lq,lk,lv,lg,ld,lb,Projection(p+"wo"),w_.Gdp(index),
                              w_.Q8(p+"input"),w_.Q8(p+"logits"),{},nq,nk,nv,ng,nat_wo};
#endif
    return {View(p+"wq"),View(p+"wk"),View(p+"wv"),View(p+"wo_gate"),
            View(p+"w_decay"),View(p+"w_beta"),Projection(p+"wo"),
#ifdef __HIPCC__
            w_.Gdp(index),{},{},{},{},{},{},{},{}};
#else
            w_.Bf(p+"q_conv1d.weight"),w_.Bf(p+"k_conv1d.weight"),w_.Bf(p+"v_conv1d.weight"),
            w_.Bf(p+"decay.A_log"),w_.Bf(p+"decay.dt_bias"),w_.Bf(p+"o_norm.weight")};
#endif
  }
  AttentionWeights Attention(const std::string& p) const {
    const auto i=p+"indexer.";
#ifdef __HIPCC__
    const bool stacked=w_.Trunk(p+"qkv")!=nullptr;
    Scaled sq = stacked ? Mx(p+"qkv",4608) : Mx(p+"wq",4096);
    Scaled sk = stacked ? Scaled{} : Mx(p+"wk",256);
    Scaled sv = stacked ? Scaled{} : Mx(p+"wv",256);
    if (stacked && w_.HasMx8(p+"wq")) {
      sq.mx = w_.Mx8(p+"wq");
      sk.mx = w_.Mx8(p+"wk"); sk.n = 256;
      sv.mx = w_.Mx8(p+"wv"); sv.n = 256;
    }
    return {sq,sk,sv,Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
#else
    return {Mx(p+"wq",4096),Mx(p+"wk",256),Mx(p+"wv",256),Mx(i+"wq_b",512),Mx(p+"wo",kWidth,4096),
            Projection(i+"wk"),Projection(i+"weights_proj"),w_.Bf(i+"q_input_norm.weight"),
            w_.Bf(i+"q_input_norm.bias"),w_.Bf(i+"k_norm.weight"),w_.Bf(i+"k_norm.bias")};
#endif
  }
  const Weights& w_;
};
}  // namespace crucible::nemochonk
