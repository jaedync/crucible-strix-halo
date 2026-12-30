#pragma once

#include "flash_schema.h"
#include "vision.h"
#include "../../exl3/host_exl3.h"
#include <memory>

namespace crucible::nemochonk::flash {
// Best fit leaves small tails available for transforms and expert tables.
// A dedicated slab for a large tensor must not displace a partly filled one.
class WeightSlabs {
 public:
  struct Block { size_t index, offset, capacity; };
  Block Place(size_t bytes) {
    constexpr size_t slab = 512ULL << 20;
    Require(bytes && bytes <= SIZE_MAX-255, "invalid Flash allocation");
    const size_t n = (bytes+255) & ~size_t(255);
    auto it = tails_.lower_bound(n);
    const size_t capacity = it == tails_.end() ? std::max(slab,n) : 0;
    const size_t index = capacity ? count_++ : it->second;
    const size_t remaining = (capacity ? capacity : it->first)-n;
    if (!capacity) tails_.erase(it);
    if (remaining) tails_.emplace(remaining,index);
    return {index,remaining,capacity};
  }
 private:
  size_t count_ = 0;
  std::multimap<size_t,size_t> tails_;
};

inline void CheckHalfScales(std::span<const uint16_t> values) {
  for (uint16_t bits : values) Require((bits & 0x7c00) != 0x7c00, "non-finite Flash EXL3 scale");
}

inline void CheckDraftScales(const uint8_t* scales, size_t bytes) {
  Require(!std::memchr(scales,255,bytes), "invalid Flash UE8M0 scale");
}

struct Matrix {
  int in, out, k;
  const uint8_t* data;
  const uint8_t* scales = nullptr;
  std::vector<uint16_t> suh, svh;
};

// A packed shard can start at an odd offset. Only byte-addressable weights
// alias the mapping directly. Copy unaligned typed views before arithmetic.
class Source {
 public:
  explicit Source(const std::string& root) : ckpt(root) {
    Require(!ckpt.mixed(), "Flash requires an unmixed index");
  }
  explicit Source(const std::filesystem::path& path)
      : ckpt(path.has_parent_path() ? path.parent_path().string() : ".", st::Checkpoint::Unindexed{}) {
    ckpt.AddFile(path.filename().string());
  }
  const uint8_t* Take(const std::string& name, const char* dtype, std::vector<int64_t> shape) {
    const auto& info = ckpt.Require(name, {dtype}, shape);
    ranges_[info.file].emplace_back(info.begin, info.end);
    bytes += info.end - info.begin;
    return ckpt.Data(name);
  }
  template<class T> const T* AlignedView(const uint8_t* src, size_t n) {
    if (reinterpret_cast<uintptr_t>(src) % alignof(T) == 0) return reinterpret_cast<const T*>(src);
    auto& data = aligned_.emplace_back(new uint8_t[n*sizeof(T)]);
    std::memcpy(data.get(), src, n*sizeof(T));
    return reinterpret_cast<const T*>(data.get());
  }
  void Release() {
    ckpt.EvictAndReleaseAll();
    aligned_.clear();
    ranges_.clear();
  }
  void Finish(bool base = false) {
    size_t expected = 0, count = 0;
    for (const auto& [key, file] : ckpt.IndexMap()) {
      if (base && key.starts_with("mtp_") && file == "model-mtp.safetensors") continue;
      ++expected;
    }
    for (auto& [file, spans] : ranges_) {
      st::FdGuard fd(ckpt.DupShardFd(file));
      struct stat sb{};
      uint64_t header = 0;
      File::ReadAt(fd.Get(),0,&header,sizeof(header));
      Require(!fstat(fd.Get(), &sb) && header && header <= st::kMaxHeaderBytes,"invalid Flash shard");
      // A replaced shard or changed sidecar must not inherit persisted prefix pages.
      fingerprint += std::to_string(sb.st_dev)+":"+std::to_string(sb.st_ino)+":"+std::to_string(sb.st_size)+
          ":"+std::to_string(sb.st_ctim.tv_sec)+":"+std::to_string(sb.st_ctim.tv_nsec)+";";
      count += spans.size();
      std::sort(spans.begin(), spans.end());
      uint64_t end = header+8;
      for (auto [a,b] : spans) {
        Require(a == end, "overlap or gap in Flash tensors");
        end = b;
      }
      Require(end == uint64_t(sb.st_size), "trailing Flash payload");
    }
    Require(count == expected, "unexpected Flash tensors");
  }
  std::string fingerprint;
  st::Checkpoint ckpt;
  uint64_t bytes = 0;
 private:
  std::vector<std::unique_ptr<uint8_t[]>> aligned_;
  std::map<std::string,std::vector<std::pair<uint64_t,uint64_t>>> ranges_;
};

class Weights {
 public:
  Weights(const std::string& root, bool draft, const std::string& mtp, const std::string& tower)
      : hf_(ParseConfig(ReadText(root+"/config.json"))), base_(root) {
    Bf("tok_embeddings.weight", hf_ ? "model.language_model.embed_tokens.weight" : "tok_embeddings.weight",
       {kVocab, kDim});
    const std::string prefix = hf_ ? "model.language_model." : "";
    Bf("norm.weight", prefix+"norm.weight", {kDim});
    Bf("wide_residual_readout.read_logit", prefix+"wide_residual_readout.read_logit", {3});
    Exl("output", hf_ ? "lm_head" : "output", kDim, kVocab);
    for (Layer layer : Layers()) LoadLayer(layer);
    base_.Finish(true);
    payload = base_.bytes;
    Require(draft || mtp.empty(), "--mtp requires MTP");
    if (draft) Draft(mtp.empty() ? root+"/model-mtp.safetensors" : mtp);
    if (!tower.empty()) Vision(tower);
  }
  const Matrix& MatrixAt(const std::string& key) const { return matrices_.at(key); }
  const uint16_t* Vector(const std::string& key) const { return vectors_.at(key); }
  const float* Bias(const std::string& prefix) const { return biases_.at(prefix); }
  const auto& Matrices() const { return matrices_; }
  const auto& Vectors() const { return vectors_; }
  const auto& Biases() const { return biases_; }
  size_t VectorLength(const std::string& key) const { return lengths_.at(key); }
  std::string Identity() const {
    Sha256 hash;
    for (const auto* part : {&base_,static_cast<const Source*>(draft_.get()),static_cast<const Source*>(tower_.get())}) {
      if (part) hash.Update(reinterpret_cast<const uint8_t*>(part->fingerprint.data()),part->fingerprint.size());
    }
    return hash.HexDigest();
  }
  uint64_t payload = 0;
  int compacted = 0;
  VisionWeightsPlan vision;

 private:
  const uint16_t* Bf(const std::string& key, const std::string& name, std::vector<int64_t> shape,
                     bool half = false) {
    size_t n = 1;
    for (auto dim : shape) n *= dim;
    auto src = current_->Take(name, half ? "F16" : "BF16", shape);
    const uint16_t* p = current_->AlignedView<uint16_t>(src, n);
    if (half) {
      auto& v = converted_[key];
      v.resize(n);
      std::transform(p, p+n, v.begin(), [](uint16_t h) {
        return exl3_host::F32ToBf16Bits(exl3_host::HalfBitsToF32(h));
      });
      p = v.data();
    }
    vectors_.emplace(key, p);
    lengths_.emplace(key,n);
    return p;
  }
  void Plain(const std::string& key, const std::string& name, int in, int out, bool half) {
    auto data = current_->Take(name+".weight", half ? "F16" : "BF16", {out,in});
    auto p = current_->AlignedView<uint16_t>(data, size_t(in)*out);
    matrices_.emplace(key, Matrix{in,out,half ? -1 : 0,reinterpret_cast<const uint8_t*>(p),nullptr,{},{}});
  }
  const std::vector<int64_t>& Tiles(const std::string& name) {
    const auto& shape = base_.ckpt.Info(name+".trellis").shape;
    Require(shape.size() == 3, "invalid Flash EXL3 rank");
    return shape;
  }
  void Exl(const std::string& key, const std::string& name, int in, int out) {
    const int k = exl3_host::WidthCodeFromTrellisWords(Tiles(name)[2]);
    const bool expert = key.find(".experts.") != std::string::npos;
    const bool valid = expert ? (k == 15 || k == 2 || k == 25 || (!hf_ && k == 1)) :
        k == (key == "output" || key.ends_with(".indexer.wq_b") ? 6 : (hf_ ? 35 : 5));
    Require(valid, "unsupported Flash EXL3 bit width");
    auto data = base_.Take(name+".trellis", "I16", {in/16,out/16,2*TileDwords(k)});
    base_.Take(name+".mul1", "I32", {});
    uint32_t marker;
    base_.ckpt.ReadBytes(name+".mul1", &marker, sizeof(marker));
    Require(marker == kMul1, "expected Flash EXL3 mul1 marker");
    Matrix m{in,out,k,data,nullptr,{},{}};
    m.suh.resize(in);
    m.svh.resize(out);
    std::memcpy(m.suh.data(), base_.Take(name+".suh", "F16", {in}), in*2);
    std::memcpy(m.svh.data(), base_.Take(name+".svh", "F16", {out}), out*2);
    CheckHalfScales(m.suh);
    CheckHalfScales(m.svh);
    matrices_.emplace(key, std::move(m));
  }
  void Projection(const std::string& key, const std::string& name, int in, int out) {
    if (current_ == &base_) Exl(key, name, in, out);
    else Plain(key, name, in, out, false);
  }
  void LoadLayer(Layer l) {
    const bool ffn = l.kind == '-' || l.kind == 'E';
    const std::string p = l.Prefix(false), src = l.Prefix(hf_);
    const std::string stem = ffn ? "ffn" : "attention";
    Bf(p+stem+"_norm.weight", src+stem+"_norm.weight", {kDim});
    for (std::string suffix : {"reader.read_logit", "writer.write_logit", "writer.retention_logit"}) {
      const auto remote = !hf_ && suffix == "writer.retention_logit" ? "writer.discount.retention_logit" : suffix;
      Bf(p+stem+"_connection."+suffix, src+stem+"_connection."+remote, {3});
    }
    const auto mixer = src+(hf_ ? "mixer." : "attention.");
    if (l.kind == 'M') Gdp(p+"attention.", mixer);
    if (l.kind == '*') Dsa(p+"attention.", mixer, hf_);
    if (l.kind == 'E') Moe(p,src+(hf_ ? "ffn." : ""),false);
    if (l.kind == '-') {
      const auto dense = src+(hf_ ? "ffn." : "ffn.ffn.");
      Exl(p+"ffn.w1",dense+"w1",kDim,kDense);
      Exl(p+"ffn.w2",dense+"w2",kDense,kDim);
    }
  }
  void Gdp(const std::string& p, const std::string& s) {
    Exl(p+"wq",s+(hf_ ? "q_proj" : "wq"),kDim,kQWidth);
    Exl(p+"wk",s+(hf_ ? "k_proj" : "wk"),kDim,kKWidth);
    Exl(p+"wv",s+(hf_ ? "v_proj" : "wv"),kDim,kVWidth);
    Exl(p+"wo_gate",s+(hf_ ? "o_gate_proj" : "wo_gate"),kDim,kGateWidth);
    Exl(p+"wo",s+(hf_ ? "o_proj" : "wo"),kGateWidth,kDim);
    Plain(p+"w_beta",s+(hf_ ? "beta_proj" : "w_beta"),kDim,120,true);
    Plain(p+"w_decay",s+(hf_ ? "decay_proj" : "w_decay"),kDim,40,true);
    Bf(p+"o_norm",s+"o_norm.weight",{kGateWidth});
    for (std::string name : {"A_log", "dt_bias"}) Bf(p+name,s+(hf_ ? "" : "decay.")+name,{40});
    if (hf_) {
      const auto* conv = Bf(p+"qc",s+"conv1d.weight",{kConvChannels,1,4});
      lengths_[p+"qc"] = kQWidth*4;
      lengths_[p+"kc"] = kKWidth*4;
      lengths_[p+"vc"] = kVWidth*4;
      vectors_[p+"kc"] = conv + kQWidth*4;
      vectors_[p+"vc"] = conv + (kQWidth+kKWidth)*4;
    } else {
      Bf(p+"qc",s+"q_conv1d.weight",{kQWidth,4});
      Bf(p+"kc",s+"k_conv1d.weight",{kKWidth,4});
      Bf(p+"vc",s+"v_conv1d.weight",{kVWidth,4});
    }
  }
  void Dsa(const std::string& p, const std::string& s, bool hf) {
    const bool target = current_ == &base_;
    Projection(p+"wq",s+(hf ? "q_proj" : "wq"),kDim,8192);
    Projection(p+"wk",s+(hf ? "k_proj" : "wk"),kDim,256);
    Projection(p+"wv",s+(hf ? "v_proj" : "wv"),kDim,256);
    Projection(p+"wo",s+(hf ? "o_proj" : "wo"),8192,kDim);
    const auto idx = s+(hf ? "indexer_" : "indexer."), dst = p+"indexer.";
    if (hf) Plain(dst+"wq_b",idx+"wq_b",kDim,1024,true);
    else Projection(dst+"wq_b",idx+"wq_b",kDim,1024);
    Plain(dst+"wk",idx+"wk",kDim,128,target);
    Plain(dst+"weights_proj",idx+"weights_proj",kDim,8,target);
    for (std::string suf : {".weight", ".bias"}) {
      Bf(dst+"q_input_norm"+suf,idx+"q_input_norm"+suf,{kDim},target);
      Bf(dst+"k_norm"+suf,idx+"k_norm"+suf,{128},target);
    }
  }
  void Moe(const std::string& p, const std::string& s, bool draft) {
    const bool hf = hf_ && !draft;
    if (!draft) {
      Bf(p+"shortcut_moe_reader.read_logit",s+"shortcut_moe_reader.read_logit",{3});
      Bf(p+"shortcut_moe_pre_norm.weight",s+"shortcut_moe_pre_norm.weight",{kDim});
    }
    Plain(p+"gate",s+"gate",kDim,kExperts,!draft);
    auto bias = current_->Take(s+"router_biases", "F32", {kExperts});
    biases_[p] = current_->AlignedView<float>(bias,kExperts);
    Bf(p+"routed_expert_norm.weight",s+"routed_expert_norm.weight",{kRank});
    Projection(p+"routed_expert_down_proj",s+"routed_expert_down_proj",kDim,kRank);
    Projection(p+"routed_expert_up_proj",s+"routed_expert_up_proj",kRank,kDim);
    Projection(p+"shared.w1",s+(hf ? "shared_w1" : "shared_experts.w1"),kDim,kExpert);
    Projection(p+"shared.w2",s+(hf ? "shared_w2" : "shared_experts.w2"),kExpert,kDim);
    for (int i = 0; i < kExperts; ++i) {
      const auto e = "experts."+std::to_string(i)+".";
      if (draft) {
        Packed(p+e+"w1", kRank, kExpert);
        Packed(p+e+"w2", kExpert, kRank);
      } else {
        const auto& a = Tiles(s+e+"w1");
        const auto& b = Tiles(s+e+"w2");
        const int width = ExpertWidth(a[0],a[1],b[0],b[1],hf);
        compacted += width != kExpert;
        Exl(p+e+"w1",s+e+"w1",kRank,width);
        Exl(p+e+"w2",s+e+"w2",width,kRank);
      }
    }
  }
  void Packed(const std::string& name, int in, int out) {
    auto w = current_->Take(name+".weight", "U8", {out,in/2});
    auto scale = current_->Take(name+".weight_scale", "U8", {out,in/32});
    CheckDraftScales(scale,size_t(out)*(in/32));
    matrices_.emplace(name, Matrix{in,out,0,w,scale,{},{}});
  }
  void Draft(const std::string& file) {
    draft_ = std::make_unique<Source>(std::filesystem::path(file));
    current_ = draft_.get();
    const std::string p = "mtp_layers.0.";
    for (std::string key : {"mtp_norm", "mtp_norm_e", "mtp_norm_h"}) Bf(key,key+".weight",{kDim});
    Plain("mtp_linear","mtp_linear",2*kDim,kDim,false);
    for (std::string key : {"attention_norm.weight", "ffn_norm.weight"}) Bf(p+key,p+key,{kDim});
    Dsa(p+"attention.",p+"attention.",false);
    Moe(p,p,true);
    current_->Finish();
    payload += current_->bytes;
  }
  void Vision(const std::string& file) {
    tower_ = std::make_unique<Source>(std::filesystem::path(file));
    current_ = tower_.get();
    Layout layout;
    schema::Vision(layout,true);
    layout.at("vision_language_adapter.w_in.weight").shape = {kDim,2048};
    layout.at("vision_language_adapter.w_out.weight").shape = {kDim,kDim};
    for (const auto& [name,t] : layout) Bf(name,name,t.shape);
    current_->Finish();
    payload += current_->bytes;
    BindVision([&](const std::string& key) { return Vector(key); });
  }
 protected:
  void ReleaseMappings() {
    base_.Release();
    if (tower_) tower_->Release();
    if (draft_) draft_->Release();
    vectors_.clear();
    biases_.clear();
    converted_.clear();
    for (auto& [key,m] : matrices_) {
      m.data = m.scales = nullptr;
      std::vector<uint16_t>().swap(m.suh);
      std::vector<uint16_t>().swap(m.svh);
    }
  }
  template<class Get> void BindVision(Get get) {
    vision.loaded = true;
    vision.patch_conv = get("vision_encoder.patch_conv.weight");
    vision.ln_pre = get("vision_encoder.ln_pre.weight");
    vision.patch_merger = get("patch_merger.merging_layer.weight");
    vision.pre_mm_projector_norm = get("pre_mm_projector_norm.weight");
    vision.adapter_w_in = get("vision_language_adapter.w_in.weight");
    vision.adapter_w_out = get("vision_language_adapter.w_out.weight");
    for (int i=0; i<kVisionLayers; ++i) {
      auto p = "vision_encoder.transformer.layers."+std::to_string(i)+".";
      vision.layers[i] = {get(p+"attention_norm.weight"),get(p+"ffn_norm.weight"),
        get(p+"attention.wq.weight"),get(p+"attention.wk.weight"),get(p+"attention.wv.weight"),
        get(p+"attention.wo.weight"),get(p+"feed_forward.w1.weight"),
        get(p+"feed_forward.w2.weight"),get(p+"feed_forward.w3.weight")};
    }
  }
 private:
  bool hf_;
  Source base_;
  std::unique_ptr<Source> draft_, tower_;
  Source* current_ = &base_;
  std::unordered_map<std::string,Matrix> matrices_;
  std::unordered_map<std::string,const uint16_t*> vectors_;
  std::unordered_map<std::string,size_t> lengths_;
  std::unordered_map<std::string,const float*> biases_;
  std::unordered_map<std::string,std::vector<uint16_t>> converted_;
};
}  // namespace crucible::nemochonk::flash
