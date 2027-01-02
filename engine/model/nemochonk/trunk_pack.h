// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "loader.h"
#include "../../exl3/host_exl3.h"
#include <array>
#include <future>
#include <span>
#include <sstream>
#include <utility>

namespace crucible::nemochonk::trunk {
struct Matrix {
  std::string prefix;
  int in, out, splits, stock_bits;
  std::vector<std::string> sources;  // Row order, without .weight
};

inline constexpr int kGdpSplits = 3;
inline constexpr int kGdpKey = kWidth, kGdpValue = kGdpKey + 9216, kGdpGate = kGdpValue + 4608;
inline constexpr int kGdpStride = kGdpGate + 1536;

// Each matrix occupies a contiguous range of [split, group] indices. Keep
// the original local index because each weight stream has its own stride.
struct GdpRange { int start, width, local; };
#ifdef __HIPCC__
__host__ __device__
#endif
inline constexpr GdpRange GdpSlice(int idx) {
  constexpr int key = kGdpKey / 128 * kGdpSplits, value = kGdpValue / 128 * kGdpSplits;
  constexpr int gate = kGdpGate / 128 * kGdpSplits;
  if (idx < key) return {0, kGdpKey, idx};
  if (idx < value) return {kGdpKey, kGdpValue - kGdpKey, idx - key};
  if (idx < gate) return {kGdpValue, kGdpGate - kGdpValue, idx - value};
  return {kGdpGate, kGdpStride - kGdpGate, idx - gate};
}

// Version 1 full-k54: 144 logical projections. The 32 GDP inputs split into four records each.
inline std::vector<Matrix> Schedule() {
  std::vector<Matrix> result;
  for (size_t i = 0; i < kPattern.size(); ++i) {
    char kind = kPattern[i];
    auto base = "layers." + std::to_string(kind == 'E' ? i - 1 : i) + ".";
    if (kind == 'M' || kind == '*') {
      base += "attention.";
      std::vector<std::string> stack{base + "wq", base + "wk", base + "wv"};
      if (kind == 'M') {
        // Each input has independent scales and a separate output transform.
        for (auto [name, width] : {std::pair{"wq", 3072}, {"wk", 9216}, {"wv", 4608}, {"wo_gate", 1536}})
          result.push_back({base + name, kWidth, width, kGdpSplits, 4, {base + name}});
        result.push_back({base + "wo", 1536, kWidth, 3, 6, {base + "wo"}});
      } else {
        result.push_back({base + "qkv", kWidth, 4608, 6, 6, stack});
        result.push_back({base + "wo", 4096, kWidth, 8, 6, {base + "wo"}});
      }
    } else {
      const bool shared = kind == 'E';
      base += shared ? "shared_experts." : "ffn.ffn.";
      int width = shared ? kInner : kDenseWidth;
      result.push_back({base + "w1", kWidth, width, shared ? 6 : 3, 5, {base + "w1"}});
      result.push_back({base + "w2", width, kWidth, shared ? 8 : 12, 5, {base + "w2"}});
    }
  }
  return result;
}

inline constexpr auto kFile="trunk.safetensors";
inline constexpr auto kIndex="trunk.safetensors.index.json";
inline constexpr auto kCalibration="231b1dfbfd4d50cd630a5c76d13643d15b10df9e0bbfce1cabe7eab16b5d0761";
inline constexpr auto kIndexHash="9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c";
inline constexpr const char* kShardHash[]={
    "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54"};

inline std::string ShardDigest(const File& f) {
  Sha256 hash;
  std::vector<uint8_t> buf(8<<20);
  for (uint64_t off=0;off<f.size;off+=buf.size()) {
    auto n=std::min(f.size-off,buf.size());
    f.Read(off,buf.data(),n);
    hash.Update(buf.data(),n);
  }
  return hash.HexDigest();
}
inline std::string ShardDigest(const std::string& path) { return ShardDigest(File(path)); }
inline void VerifyShards(const ShardFiles& shards, std::span<const char* const, 4> expected) {
  std::array<std::future<std::string>, 4> jobs;
  for (int i=0;i<4;++i)
    jobs[i]=std::async(std::launch::async,[&file=shards[i]] { return ShardDigest(file); });
  for (int i=0;i<4;++i) Require(jobs[i].get()==expected[i],"trunk base shard mismatch");
}
inline void VerifyBase(const BaseCheckpoint& base) {
  ValidateParams(base.params);
  Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(base.index.data()),base.index.size());
  Require(hash.HexDigest()==kIndexHash,"trunk base index mismatch");
  VerifyShards(base.shards,kShardHash);
}
// The sidecar loader knows only the root path. While Weights holds this scope, VerifyBase(root) hashes the
// descriptors that Weights reads later, not a second open of the same paths.
class BaseScope {
 public:
  explicit BaseScope(const BaseCheckpoint& base) : outer_(std::exchange(current_, &base)) {}
  BaseScope(const BaseScope&) = delete;
  BaseScope& operator=(const BaseScope&) = delete;
  ~BaseScope() { current_ = outer_; }
  static const BaseCheckpoint* Find(const std::string& root) {
    return current_ && current_->root == root ? current_ : nullptr;
  }
 private:
  const BaseCheckpoint* outer_;
  inline static thread_local const BaseCheckpoint* current_ = nullptr;
};
inline void VerifyBase(const std::string& root) {
  if (const BaseCheckpoint* open = BaseScope::Find(root)) return VerifyBase(*open);
  VerifyBase(BaseCheckpoint(root));
}

enum class NativePrefill : uint8_t {
  kOff = 0,
  kAll = 1,
  kMx8 = 2,
  kBf16 = 3,
  kAllFp32Gdp = 4,
};

struct Option {
  std::string dir;
  NativePrefill native_prefill = NativePrefill::kOff;
};

inline constexpr std::string_view NativePrefillTag(NativePrefill mode) noexcept {
  switch (mode) {
    case NativePrefill::kOff: return {};
    case NativePrefill::kAll: return "all";
    case NativePrefill::kMx8: return "mx8";
    case NativePrefill::kBf16: return "bf16";
    case NativePrefill::kAllFp32Gdp: return "fp32_gdp";
  }
  return {};
}

inline constexpr bool NativePrefillNeedsMx8(NativePrefill mode) noexcept {
  return mode == NativePrefill::kAll || mode == NativePrefill::kMx8 || mode == NativePrefill::kAllFp32Gdp;
}

inline constexpr bool NativePrefillNeedsBf16(NativePrefill mode) noexcept {
  return mode == NativePrefill::kAll || mode == NativePrefill::kBf16 || mode == NativePrefill::kAllFp32Gdp;
}

inline constexpr uint64_t NativePrefillReservation(NativePrefill mode) noexcept {
  // Exact native MXFP8 overlay is 1,271,660,544 B; Q5/Q4/Q6 GDP overlay is 1,197.0 MiB (reuses Q8 MoE/indexer/logits).
  constexpr uint64_t kMx8Bytes = 1280ULL << 20;
  constexpr uint64_t kBf16Bytes = 1408ULL << 20;
  return (NativePrefillNeedsMx8(mode) ? kMx8Bytes : 0ULL) +
         (NativePrefillNeedsBf16(mode) ? kBf16Bytes : 0ULL);
}

inline NativePrefill ParseNativePrefillValue(std::string_view opt) {
  if (opt == "native_prefill=off") return NativePrefill::kOff;
  if (opt == "native_prefill" || opt == "native_prefill=all") return NativePrefill::kAll;
  if (opt == "native_prefill=mx8") return NativePrefill::kMx8;
  if (opt == "native_prefill=bf16") return NativePrefill::kBf16;
  if (opt == "native_prefill=fp32_gdp") return NativePrefill::kAllFp32Gdp;
  Require(false, "invalid CRUCIBLE_NEMO_TRUNK native_prefill option");
  return NativePrefill::kOff;
}

inline Option ParseOption(const char* spec, bool exact) {
  if (!spec) return {{}, exact ? NativePrefill::kOff : NativePrefill::kAll};
  Require(*spec, "empty CRUCIBLE_NEMO_TRUNK");
  Require(!exact, "CRUCIBLE_NEMO_TRUNK requires non-exact inference");
  const std::string_view sv(spec);
  if (sv == "native_prefill" || sv.starts_with("native_prefill=")) {
    return {{}, ParseNativePrefillValue(sv)};
  }
  const size_t comma = sv.rfind(',');
  if (comma != std::string_view::npos) {
    const std::string_view right = sv.substr(comma + 1);
    if (right == "native_prefill" || right.starts_with("native_prefill=")) {
      const std::string_view left = sv.substr(0, comma);
      Require(!left.empty(), "empty CRUCIBLE_NEMO_TRUNK directory or option");
      return {std::string(left), ParseNativePrefillValue(right)};
    }
  }
  return {std::string(sv), NativePrefill::kAll};
}

struct SpillIdentityParts {
  std::string_view ckpt;
  bool exact = false;
  bool draft = false;
  bool ablate_active = false;
  bool ablate_req = false;
  std::string_view ablate_sha;
  bool bias_active = false;
  std::string_view bias_sha;
  bool reply_decode = false;
  std::string_view trunk_digest;
  std::string_view native_tag;
  std::string_view draft_overlay_sha;
};

inline std::string FormatSpillIdentityKey(const SpillIdentityParts& p, std::string_view lora_fp = {}) {
  std::string key = "nemochonk-kv-v3|ckpt=" + std::string(p.ckpt) +
                    "|exact=" + (p.exact ? "1" : "0") +
                    "|draft=" + (p.draft ? "1" : "0") + "|ablate=";
  if (!p.ablate_active) key += "none";
  else key += std::string(p.ablate_req ? "req:" : "proc:") + std::string(p.ablate_sha);
  if (p.bias_active) key += "|router_bias=" + std::string(p.bias_sha);
  if (!p.exact && p.reply_decode) key += "|reply=decode";
  if (!p.trunk_digest.empty()) key += "|trunk=front-v1:" + std::string(p.trunk_digest);
  if (!p.native_tag.empty()) key += "|native_prefill=" + std::string(p.native_tag);
  if (p.draft && !p.draft_overlay_sha.empty()) key += "|draft_overlay=" + std::string(p.draft_overlay_sha);
  if (!lora_fp.empty()) key += "|peft_lora=" + std::string(lora_fp);
  return key;
}

inline void CheckOption(const char* dir, bool exact) { (void)ParseOption(dir, exact); }

struct NativePrefillProfile {
  double wide_ms = 0;
  double pack_input_ms = 0;
  double expand_mx8_ms = 0;
  double expand_huff_ms = 0;
  double tile_gdp_ms = 0;
  double tile_dsa_ms = 0;
  double tile_dense_ms = 0;
  double tile_moe_wrap_ms = 0;
  double fused_scan_ms = 0;
  double dsa_attend_ms = 0;
  double experts_ms = 0;
  double other_ms = 0;
  void Reset() noexcept { *this = {}; }
  double Total() const noexcept {
    return wide_ms + pack_input_ms + expand_mx8_ms + expand_huff_ms + tile_gdp_ms + tile_dsa_ms +
           tile_dense_ms + tile_moe_wrap_ms + fused_scan_ms + dsa_attend_ms + experts_ms + other_ms;
  }
};

struct NativePrefillState {
  NativePrefill mode = NativePrefill::kOff;
  bool decode = false;
  // Default 0x0: sidecar expands during PanelExperts contend on UMA/L2 (+306 ms on 16K).
  // Mask bits (bench/tuning): bit0=GDP wo/FusedScan, bit1=DSA wo/Attend, bit2=MoE up, bit3=MoE shared.
  uint32_t overlap_mask = 0x0u;
  int mx8_tile_min = 65;  // m <= 64 uses brief::LaunchDense (no DRAM tile expand); m >= 65 uses TileProduct
  NativePrefillProfile* profile = nullptr;
};

struct Field {
  std::string key,dtype;
  std::vector<int64_t> shape;
  uint64_t offset,bytes;
  int code;
};
struct Pack {
  std::string header;
  std::vector<Matrix> matrices=Schedule();
  std::vector<Field> tensors;
  uint64_t payload=0;

  static int Width(const Matrix& m) { return m.prefix.ends_with(".wk") ? 4 : 5; }
  uint64_t Resident() const { return payload-4*matrices.size(); }
  uint64_t Displaced() const {
    uint64_t bytes=0;
    for (const auto& m:matrices) bytes+=uint64_t(m.in)*m.out*(4*m.stock_bits+2)/32;
    return bytes;
  }

  Pack() {
    auto add=[&](const Matrix& m,const char* suffix,const char* type,std::vector<int64_t> shape) {
      uint64_t bytes=shape.empty()?4:2;
      for (auto dim:shape) bytes*=dim;
      tensors.push_back({m.prefix+suffix,type,shape,payload,bytes,Width(m)});
      payload+=bytes;
    };
    for (const auto& m:matrices) {
      add(m,".trellis","I16",{m.in/16,m.out/16,2*TileDwords(Width(m))});
      add(m,".suh","F16",{m.in});
      add(m,".svh","F16",{m.out});
    }
    for (const auto& m:matrices) add(m,".mul1","I32",{});
    std::ostringstream out;
    out<<'{';
    for (const auto& t:tensors) {
      if (t.offset) out<<',';
      out<<'"'<<t.key<<"\":{\"dtype\":\""<<t.dtype<<"\",\"shape\":[";
      for (size_t i=0;i<t.shape.size();++i) out<<(i?",":"")<<t.shape[i];
      out<<"],\"data_offsets\":["<<t.offset<<','<<t.offset+t.bytes<<"]}";
    }
    out<<'}';
    header=out.str();
    header.resize(Aligned(8+header.size())-8,' ');
  }

  // Version 1 fixes the schedule, contraction order, provenance and canonical JSON serialization.
  std::string IndexJson(const std::string& digest) const {
    std::ostringstream out;
    out<<R"({"crucible_trunk":{"format":"nemochonk.exl3.mul1","version":1,"policy":"full-k54)"
       <<R"(","base_revision":"9cd610c3f4de49ebdaed5ca745acee74757713d6")"
       <<R"(,"params_sha256":"71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297")"
       <<R"(,"index_sha256":")"<<kIndexHash<<R"(","shards_sha256":[)";
    for (int i=0;i<4;++i) out<<(i?",":"")<<'"'<<kShardHash[i]<<'"';
    out<<R"(],"payload_sha256":")"<<digest<<R"(","calibration_sha256":")"<<kCalibration
       <<R"(","encoder_revision":"45399f95fad59cff1c21169be83aa292cbcaf243","seed":463)"
       <<R"(,"sigma_reg":0.3,"beam":64,"out_scales":true,"matrices":[)";
    for (const auto& m:matrices) {
      if (&m!=&matrices.front()) out<<',';
      out<<R"({"prefix":")"<<m.prefix<<R"(","sources":[)";
      for (size_t i=0;i<m.sources.size();++i) out<<(i?",":"")<<'"'<<m.sources[i]<<".weight\"";
      out<<R"(],"I":)"<<m.in<<R"(,"O":)"<<m.out<<R"(,"Ipad":)"<<m.in<<R"(,"Opad":)"<<m.out
         <<R"(,"code":)"<<Width(m)<<R"(,"splits":)"<<m.splits<<'}';
    }
    out<<R"(]},"weight_map":{)";
    for (const auto& t:tensors) out<<(t.offset?",":"")<<'"'<<t.key<<"\":\""<<kFile<<'"';
    out<<"}}\n";
    return out.str();
  }

  void ValidateFile(const File& file) const {
    Require(file.size==8+header.size()+payload && file.Header()==header,"wrong trunk header or length");
  }

  // Hash exactly the bytes we upload, on the same descriptor as the header.
  // The caller publishes the jobs only after the final digest matches.
  template<class Sink> void Upload(const File& file, const std::string& expected, Sink sink) const {
    Sha256 hash;
    const uint64_t base=8+header.size();
    std::vector<uint8_t> raw(base);
    file.Read(0,raw.data(),base);
    hash.Update(raw.data(),base);
    std::vector<uint32_t> front;
    for (size_t i=0;i<tensors.size();++i) {
      const auto& field=tensors[i];
      raw.resize(field.bytes);
      file.Read(base+field.offset,raw.data(),field.bytes);
      hash.Update(raw.data(),field.bytes);
      if (field.dtype=="I32") {
        Require(std::memcmp(raw.data(),&kMul1,sizeof(kMul1))==0,"invalid trunk mul1 marker");
      } else if (field.dtype=="F16") {
        for (size_t j=1;j<field.bytes;j+=2) Require((raw[j]&0x7c)!=0x7c,"nonfinite trunk scale");
        sink(field,raw.data());
      } else {
        const auto& m=matrices.at(i/3);
        front.resize(field.bytes/sizeof(uint32_t));
        exl3_host::RepackTrellisToFront(raw.data(),m.in,m.out,field.code,m.splits,front.data());
        sink(field,front.data());
      }
    }
    Require(hash.HexDigest()==expected,"trunk payload digest mismatch");
  }

  // Only the file digest is variable. Compare the entire canonical index, including every source,
  // before using any payload data. Allocation sizes and all file offsets come from Schedule().
  std::string ValidateIndex(const std::string& index) const {
    constexpr std::string_view tag = R"("payload_sha256":")";
    const auto pos=index.find(tag);
    Require(pos!=std::string::npos,"missing trunk payload digest");
    auto digest=index.substr(pos+tag.size(),64);
    Require(digest.size()==64 && digest.find_first_not_of("0123456789abcdef")==std::string::npos &&
            index==IndexJson(digest),"trunk provenance or schedule mismatch");
    return digest;
  }
};
}  // namespace crucible::nemochonk::trunk
