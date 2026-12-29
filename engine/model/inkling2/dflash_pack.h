// Fail-closed single-file safetensors reader, 81-tensor manifest validator, and host BF16 loader for the
// Inkling 2 Mini DFlash 2 drafter (incoai/Inkling-2-Mini-DFlash2 model.safetensors, all tensors BF16).
// The upstream repo ships one model.safetensors and no index file, so this header does not use st::Checkpoint.
#pragma once

#include "dflash_geometry.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace crucible::inkling2 {

struct DFlashTensorSpec {
  std::string name;
  std::vector<int64_t> shape;
};

// Canonical tensor list in upstream order of meaning (selector, context projection, layers, final norm).
inline std::vector<DFlashTensorSpec> DFlashTensorManifest(const Inkling2DFlashGeometry& g) {
  if (!g.IsValid()) throw std::invalid_argument("inkling2 dflash: invalid geometry for manifest");
  const int64_t D = g.hidden, R = g.selector_rank, V = g.vocab, F = g.FeatureWidth();
  const int64_t Q = g.QDim(), KV = g.KvDim(), I = g.intermediate, HD = g.head_dim, NC = g.ConvProjOut();
  std::vector<DFlashTensorSpec> m = {
      {"candidate_selector.hidden_projection.weight", {R, D}},
      {"candidate_selector.predecessor_codebook", {V, R}},
      {"candidate_selector.successor_codebook", {V, R}},
      {"fc.weight", {D, F}},
      {"hidden_norm.weight", {D}},
  };
  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    m.push_back({p + "attention_conv.base_kernel", {2, g.conv_taps, D}});
    m.push_back({p + "attention_conv.kernel_projection.weight", {NC, D}});
    m.push_back({p + "input_layernorm.weight", {D}});
    m.push_back({p + "mlp.down_proj.weight", {D, I}});
    m.push_back({p + "mlp.gate_proj.weight", {I, D}});
    m.push_back({p + "mlp.up_proj.weight", {I, D}});
    m.push_back({p + "mlp_conv.base_kernel", {2, g.conv_taps, D}});
    m.push_back({p + "mlp_conv.kernel_projection.weight", {NC, D}});
    m.push_back({p + "post_attention_layernorm.weight", {D}});
    m.push_back({p + "self_attn.k_norm.weight", {HD}});
    m.push_back({p + "self_attn.k_proj.weight", {KV, D}});
    m.push_back({p + "self_attn.o_proj.weight", {D, Q}});
    m.push_back({p + "self_attn.q_norm.weight", {HD}});
    m.push_back({p + "self_attn.q_proj.weight", {Q, D}});
    m.push_back({p + "self_attn.v_proj.weight", {KV, D}});
  }
  m.push_back({"norm.weight", {D}});
  return m;
}

inline uint64_t DFlashElems(const std::vector<int64_t>& shape) {
  uint64_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::runtime_error("inkling2 dflash: negative tensor dimension");
    const uint64_t ud = uint64_t(d);
    if (ud != 0 && n > std::numeric_limits<uint64_t>::max() / ud) {
      throw std::runtime_error("inkling2 dflash: tensor element count overflow");
    }
    n *= ud;
  }
  return n;
}

// Absolute file offsets for every tensor of one safetensors file.
struct DFlashSafetensorsHeader {
  uint64_t file_bytes = 0;
  uint64_t data_begin = 0;
  std::map<std::string, st::TensorInfo> tensors;
};

inline DFlashSafetensorsHeader ParseDFlashSafetensorsHeader(const std::string& json, uint64_t header_len,
                                                           uint64_t file_bytes, const std::string& origin) {
  DFlashSafetensorsHeader h;
  h.file_bytes = file_bytes;
  if (header_len > std::numeric_limits<uint64_t>::max() - 8) {
    throw std::runtime_error("inkling2 dflash: header length overflow in " + origin);
  }
  h.data_begin = 8 + header_len;
  if (h.data_begin > file_bytes) throw std::runtime_error("inkling2 dflash: header runs past end of " + origin);
  const uint64_t data_bytes = file_bytes - h.data_begin;
  st::Scanner s(json, origin, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string name = s.Str();
    s.Expect(':');
    if (name == "__metadata__") {
      s.Skip();
      s.Separator('}');
      continue;
    }
    st::TensorInfo ti;
    std::vector<int64_t> off;
    bool have_dtype = false, have_shape = false, have_off = false;
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string k = s.Str();
      s.Expect(':');
      if ((k == "dtype" && have_dtype) || (k == "shape" && have_shape) || (k == "data_offsets" && have_off))
        throw std::runtime_error("inkling2 dflash: duplicate tensor field " + k + " on " + name);
      if (k == "dtype") { ti.dtype = s.Str(); have_dtype = true; }
      else if (k == "shape") { ti.shape = s.IntArray(); have_shape = true; }
      else if (k == "data_offsets") { off = s.IntArray(); have_off = true; }
      else throw std::runtime_error("inkling2 dflash: unknown tensor field " + k + " on " + name);
      s.Separator('}');
    }
    s.Expect('}');
    if (!have_dtype || !have_shape || !have_off || off.size() != 2 || off[0] < 0 || off[1] < off[0]) {
      throw std::runtime_error("inkling2 dflash: malformed tensor entry " + name);
    }
    if (uint64_t(off[1]) > data_bytes) throw std::runtime_error("inkling2 dflash: tensor past end of file " + name);
    const size_t bpe = st::DtypeBytes(ti.dtype);
    if (bpe == 0) {
      throw std::runtime_error("inkling2 dflash: unsupported dtype " + ti.dtype + " on " + name);
    }
    const uint64_t elems = DFlashElems(ti.shape);
    if (elems > std::numeric_limits<uint64_t>::max() / uint64_t(bpe)) {
      throw std::runtime_error("inkling2 dflash: tensor byte size overflow on " + name);
    }
    if (elems * uint64_t(bpe) != uint64_t(off[1] - off[0])) {
      throw std::runtime_error("inkling2 dflash: byte size mismatch on " + name);
    }
    ti.begin = h.data_begin + uint64_t(off[0]);
    ti.end = h.data_begin + uint64_t(off[1]);
    if (!h.tensors.emplace(name, std::move(ti)).second) {
      throw std::runtime_error("inkling2 dflash: duplicate tensor " + name);
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (const auto& [n, t] : h.tensors) spans.emplace_back(t.begin, t.end);
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i].first < spans[i - 1].second) throw std::runtime_error("inkling2 dflash: overlapping tensors");
  }
  return h;
}

namespace dflash_detail {

struct ScopedFd {
  int fd = -1;
  uint64_t size = 0;

  ScopedFd() = default;
  explicit ScopedFd(const std::string& path) {
    // Omit O_NOFOLLOW so Hugging Face snapshot symlinks to ../../blobs/<sha256> remain valid.
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
      throw std::runtime_error("inkling2 dflash: cannot open " + st::BaseName(path) + ": " + std::strerror(errno));
    }
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 8) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("inkling2 dflash: file too small or not a regular file: " + st::BaseName(path));
    }
    size = uint64_t(sb.st_size);
  }
  ~ScopedFd() {
    if (fd >= 0) ::close(fd);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&& o) noexcept : fd(o.fd), size(o.size) {
    o.fd = -1;
    o.size = 0;
  }
  ScopedFd& operator=(ScopedFd&& o) noexcept {
    if (this != &o) {
      if (fd >= 0) ::close(fd);
      fd = o.fd;
      size = o.size;
      o.fd = -1;
      o.size = 0;
    }
    return *this;
  }
};

inline void PreadExact(int fd, uint64_t offset, void* dst, size_t bytes, const std::string& what) {
  constexpr uint64_t kMaxOff = uint64_t(std::numeric_limits<off_t>::max());
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < bytes) {
    if (offset > kMaxOff || uint64_t(done) > kMaxOff - offset) {
      throw std::runtime_error("inkling2 dflash: offset overflow on " + what);
    }
    const uint64_t pos = offset + uint64_t(done);
    const ssize_t got = ::pread(fd, out + done, bytes - done, off_t(pos));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("inkling2 dflash: read failed on " + what + ": " + std::strerror(errno));
    }
    if (got == 0) {
      throw std::runtime_error("inkling2 dflash: short read on " + what);
    }
    done += size_t(got);
  }
}

inline DFlashSafetensorsHeader ReadHeaderFromFd(const ScopedFd& f, const std::string& origin) {
  if (f.size < 8) {
    throw std::runtime_error("inkling2 dflash: bad header length");
  }
  uint8_t len8[8];
  PreadExact(f.fd, 0, len8, sizeof(len8), st::BaseName(origin));
  uint64_t n = 0;
  for (int i = 7; i >= 0; --i) n = (n << 8) | len8[i];
  if (n == 0 || n > (64ULL << 20) || n > f.size - 8) {
    throw std::runtime_error("inkling2 dflash: bad header length");
  }
  std::string json(size_t(n), '\0');
  PreadExact(f.fd, 8, json.data(), size_t(n), st::BaseName(origin));
  return ParseDFlashSafetensorsHeader(json, n, f.size, origin);
}

}  // namespace dflash_detail

inline DFlashSafetensorsHeader OpenAndReadDFlashHeader(const std::string& path, dflash_detail::ScopedFd& fd_out) {
  dflash_detail::ScopedFd f(path);
  DFlashSafetensorsHeader h = dflash_detail::ReadHeaderFromFd(f, path);
  fd_out = std::move(f);
  return h;
}

inline DFlashSafetensorsHeader ReadDFlashSafetensorsHeader(const std::string& path) {
  dflash_detail::ScopedFd fd;
  return OpenAndReadDFlashHeader(path, fd);
}

// Exact set, BF16 dtype, and shape check. Returns the tensor count (81 for Inkling 2 Mini).
inline int ValidateDFlashHeader(const DFlashSafetensorsHeader& h, const Inkling2DFlashGeometry& g) {
  const auto manifest = DFlashTensorManifest(g);
  for (const auto& spec : manifest) {
    auto it = h.tensors.find(spec.name);
    if (it == h.tensors.end()) throw std::runtime_error("inkling2 dflash: missing tensor " + spec.name);
    if (it->second.dtype != "BF16") throw std::runtime_error("inkling2 dflash: tensor " + spec.name + " is not BF16");
    if (it->second.shape != spec.shape) throw std::runtime_error("inkling2 dflash: shape mismatch on " + spec.name);
  }
  if (h.tensors.size() != manifest.size()) throw std::runtime_error("inkling2 dflash: unexpected extra tensors");
  return int(manifest.size());
}

struct Inkling2DFlashLayerWeights {  // raw BF16 bits, upstream row-major layout
  std::vector<uint16_t> attn_conv_base, attn_conv_proj, input_norm;
  std::vector<uint16_t> down_proj, gate_proj, up_proj;
  std::vector<uint16_t> mlp_conv_base, mlp_conv_proj, post_attn_norm;
  std::vector<uint16_t> k_norm, k_proj, o_proj, q_norm, q_proj, v_proj;
};

struct Inkling2DFlashWeights {
  Inkling2DFlashGeometry geom;
  std::vector<uint16_t> sel_hidden_proj, sel_pred, sel_succ;  // [R, D], [V, R], [V, R]
  std::vector<uint16_t> fc, hidden_norm, norm;                // [D, F], [D], [D]
  std::vector<Inkling2DFlashLayerWeights> layers;
};

// Ordered destination slots that match DFlashTensorManifest one to one.
inline std::vector<std::vector<uint16_t>*> DFlashWeightSlots(Inkling2DFlashWeights& w) {
  std::vector<std::vector<uint16_t>*> s = {&w.sel_hidden_proj, &w.sel_pred, &w.sel_succ, &w.fc, &w.hidden_norm};
  for (auto& L : w.layers) {
    for (auto* p : {&L.attn_conv_base, &L.attn_conv_proj, &L.input_norm, &L.down_proj, &L.gate_proj, &L.up_proj,
                    &L.mlp_conv_base, &L.mlp_conv_proj, &L.post_attn_norm, &L.k_norm, &L.k_proj, &L.o_proj,
                    &L.q_norm, &L.q_proj, &L.v_proj}) {
      s.push_back(p);
    }
  }
  s.push_back(&w.norm);
  return s;
}

inline Inkling2DFlashWeights LoadDFlashWeights(const std::string& path, const Inkling2DFlashGeometry& g) {
  dflash_detail::ScopedFd fd;
  const DFlashSafetensorsHeader h = OpenAndReadDFlashHeader(path, fd);
  ValidateDFlashHeader(h, g);
  Inkling2DFlashWeights w;
  w.geom = g;
  w.layers.resize(size_t(g.layers));
  const auto manifest = DFlashTensorManifest(g);
  const auto slots = DFlashWeightSlots(w);
  if (slots.size() != manifest.size()) throw std::logic_error("inkling2 dflash: slot table drift");
  for (size_t i = 0; i < manifest.size(); ++i) {
    const st::TensorInfo& ti = h.tensors.at(manifest[i].name);
    const uint64_t elems = DFlashElems(manifest[i].shape);
    if (elems > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
      throw std::runtime_error("inkling2 dflash: tensor byte size overflow on " + manifest[i].name);
    }
    const size_t bytes = size_t(elems) * sizeof(uint16_t);
    if (ti.end - ti.begin != bytes) {
      throw std::runtime_error("inkling2 dflash: byte length mismatch on " + manifest[i].name);
    }
    slots[i]->resize(size_t(elems));
    dflash_detail::PreadExact(fd.fd, ti.begin, slots[i]->data(), bytes, manifest[i].name);
  }
  return w;
}

}  // namespace crucible::inkling2
