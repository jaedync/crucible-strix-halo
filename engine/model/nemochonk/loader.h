#pragma once

#include "schema.h"
#include "../../exl3/safetensors.h"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace crucible::nemochonk {
inline void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(std::string("NemoChonk: ") + message);
}
inline constexpr size_t kStage = 64 << 20;
inline constexpr size_t kHeaderLimit = 8 << 20;
inline std::string Shard(int i) {
  return "consolidated-0000" + std::to_string(i+1) + "-of-00004.safetensors";
}
class File {
 public:
  explicit File(const std::string& path) : fd_(open(path.c_str(), O_RDONLY|O_CLOEXEC|O_NONBLOCK)) {
    Require(fd_ >= 0, "cannot open checkpoint file");
    struct stat s{};
    if (fstat(fd_, &s) || !S_ISREG(s.st_mode) || s.st_size <= 0) {
      close(fd_);
      throw std::runtime_error("NemoChonk: expected nonempty regular file");
    }
    size = uint64_t(s.st_size);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { close(fd_); }
  void Read(uint64_t off, void* buf, size_t n) const {
    Require(off <= size && n <= size - off, "truncated file");
    auto dst = static_cast<uint8_t*>(buf);
    while (n) {
      auto got = pread(fd_, dst, n, off);
      if (got < 0 && errno == EINTR) continue;
      Require(got > 0, "failed to read checkpoint");
      off += got;
      dst += got;
      n -= got;
    }
  }
  std::string Header() const {
    static_assert(std::endian::native == std::endian::little);
    uint64_t n;
    Read(0, &n, sizeof(n));
    Require(n && n <= kHeaderLimit && n <= size-8, "invalid safetensors header length");
    std::string header(n, '\0');
    Read(8, header.data(), n);
    return header;
  }
  uint64_t size;
 private:
  int fd_;
};
inline std::string ReadText(const std::string& path) {
  File file(path);
  Require(file.size <= kHeaderLimit, "oversized JSON");
  std::string s(file.size, '\0');
  file.Read(0, s.data(), s.size());
  return s;
}

template<class F> void Object(st::Scanner& s, F field) {
  std::unordered_set<std::string> keys;
  s.Expect('{');
  while (!s.Peek('}')) {
    std::string name = s.Str();
    Require(name.size() <= 256 && keys.insert(name).second, "duplicate or oversized key");
    s.Expect(':');
    field(name);
    s.Separator('}');
  }
  s.Expect('}');
}

using Fields = std::unordered_map<std::string,std::string>;
inline void FieldsFrom(st::Scanner& s, std::string_view text, Fields& fields,
                       const std::string& prefix = "", unsigned depth = 0) {
  Require(depth < 12, "params nesting too deep");
  Object(s, [&](const auto& name) {
    Require(name.find('.') == std::string::npos, "invalid params key");
    const auto key = prefix + name;
    if (s.Peek('{')) return FieldsFrom(s, text, fields, key + ".", depth+1);
    s.Ws();
    auto start = s.pos();
    s.Skip();
    fields.emplace(key, text.substr(start, s.pos()-start));
  });
}
inline void ValidateParams(std::string_view text) {
  st::Scanner s(text, "params.json", true);
  Fields values;
  FieldsFrom(s, text, values);
  s.Finish();
  const Fields expected{
    {"dim","3072"},{"n_layers","72"},{"vocab_size","262144"},{"max_position_embeddings","1048576"},
    {"hybrid_layer_pattern","\"" + std::string(kPattern) + "\""},{"norm_eps","1e-05"},
    {"n_heads","16"},{"n_kv_heads","1"},{"head_dim","256"},{"nope","\"nope\""},
    {"dsa.topk","2048"},{"dsa.n_heads","4"},{"dsa.head_dim","128"},{"dsa.norm_eps","1e-06"},
    {"dsa.fp8_indexer","true"},{"dsa.fp8_kv_cache","true"},{"dsa.match_nope","true"},
    {"gdp.n_qk_heads","24"},{"gdp.n_v_heads","24"},{"gdp.qk_head_dim","128"},
    {"gdp.v_head_dim","64"},{"gdp.conv_kernel_size","4"},{"gdp.num_householder","3"},
    {"gdp.decay.activation","\"softplus\""},{"gdp.output_gate","\"mamba2\""},
    {"residual.wide_residual.num_residuals","3"},{"residual.wide_residual.retention.max_forget","0.1"},
    {"moe.num_experts","512"},{"moe.num_experts_per_tok","10"},{"moe.routed_scale","3.16"},
    {"moe.expert_latent_dim","768"},{"moe.expert_hidden_dim","4096"},{"moe.num_shared_experts","1"},
    {"moe.expert_latent_rms_norm","true"},{"moe.shortcut_moe_pos1","true"},
    {"moe.renorm_strategy","\"NORMALIZED_SIGMOID\""},{"moe.router_bias_space","\"score\""},
    {"ffn_type","\"squared_relu\""},{"squared_relu_tanh_clamp_scale","16.0"},
    {"converted.PackMxfp4RoutedExperts","true"},{"quantization.qformat_weight","\"fp8_e4m3\""},
    {"quantization.block_size_in","32"},{"quantization.block_size_out","1"},
    {"mtp.depth","3"},{"mtp.n_layers","1"},{"mtp.shortcut_moe","true"},{"mtp.is_moe","true"},
    {"mtp.dsa.fp8_kv_cache","false"},{"mtp.dsa.fp8_indexer","true"},{"mtp.dsa.topk","2048"}};
  for (const auto& [k,v] : expected) {
    if (values[k] != v) throw std::runtime_error("NemoChonk: incompatible params.json field " + k);
  }
}
using Index = std::unordered_map<std::string,int>;
inline Index ParseIndex(std::string_view json, const Layout& schema) {
  st::Scanner s(json, "index", true);
  Index index;
  Object(s, [&](const auto& field) {
    if (field == "metadata") return s.Skip();
    Require(field == "weight_map", "unexpected index field");
    Object(s, [&](const auto& key) {
      auto file = s.Str();
      int i = 0;
      while (i < 4 && file != Shard(i)) ++i;
      Require(i < 4 && schema.contains(key), "unexpected shard or tensor");
      index.emplace(key,i);
    });
  });
  s.Finish();
  Require(index.size() == schema.size(), "incomplete tensor index");
  return index;
}
struct Entry { std::string name; uint64_t start, end; };
inline std::vector<Entry> ParseNemoHeader(std::string_view text, const Layout& schema, uint64_t payload) {
  st::Scanner s(text, "shard", true);
  std::vector<Entry> entries;
  Object(s, [&](const std::string& key) {
    if (key == "__metadata__") return s.Skip();
    Require(schema.contains(key), "unknown tensor");
    const auto& t = schema.at(key);
    Entry e{key,0,0};
    int fields = 0;
    Object(s, [&](const auto& tag) {
      if (tag == "shape") Require(s.IntArray() == t.shape, "wrong shape");
      else if (tag == "dtype") Require(s.Str() == t.dtype, "wrong dtype");
      else if (tag == "data_offsets") {
        s.Expect('['); e.start = s.Uint(); s.Expect(','); e.end = s.Uint(); s.Expect(']');
      } else throw std::runtime_error("NemoChonk: unexpected tensor attribute");
      ++fields;
    });
    Require(fields == 3 && e.end <= payload && e.end >= e.start && e.end-e.start == t.Bytes(),
            "invalid tensor extent");
    entries.push_back(std::move(e));
  });
  s.Finish();
  std::sort(entries.begin(), entries.end(), [](auto& a, auto& b) { return a.start < b.start; });
  uint64_t next = 0;
  for (const auto& e : entries) {
    Require(e.start == next, "overlapping or missing payload");
    next = e.end;
  }
  Require(next == payload, "trailing payload");
  return entries;
}

// Copy is synchronous: the next chunk reuses the same host storage. Only one shard is open.
template<class Copy> void Stream(const std::string& root, const Layout& schema, const Index& index,
                                 Copy copy, size_t chunk = kStage) {
  Require(chunk && chunk <= kStage, "invalid staging size");
  std::vector<uint8_t> staging(chunk);
  size_t count = 0;
  for (int i = 0; i < 4; ++i) {
    File file(root + "/" + Shard(i));
    auto header = file.Header();
    uint64_t base = 8 + header.size();
    auto entries = ParseNemoHeader(header, schema, file.size-base);
    for (const auto& e : entries) {
      Require(index.at(e.name) == i, "wrong shard");
      ++count;
      if (!schema.at(e.name).resident) continue;
      for (auto p = e.start; p < e.end;) {
        const auto bytes = std::min<uint64_t>(chunk,e.end-p);
        file.Read(base+p, staging.data(), bytes);
        copy(e.name, p-e.start, staging.data(), bytes);
        p += bytes;
      }
    }
  }
  Require(count == index.size(), "missing tensors");
}
}  // namespace crucible::nemochonk
