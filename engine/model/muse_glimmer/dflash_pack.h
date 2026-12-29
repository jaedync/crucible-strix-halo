// SPDX-License-Identifier: Apache-2.0
// Pure-host single-file safetensors reader, validator, and loader for Muse-Glimmer-1.5 DFlash 2 drafters.
// Supports BOTH:
//   - EXL3 mul1 drafters (Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-{3,4,6,8}.0bpw: 189 tensors =
//     36 EXL3 mul1 matrices + 45 BF16/F16 dense tensors), including half-integer K = 1.5/2.5/3.5.
//   - Dense BF16/F16/F32 drafters (meta-models/Muse-Glimmer-1.5-30B-assistant: 81 tensors).
#pragma once

#include "../../exl3/host_exl3.h"
#include "dflash_geometry.h"
#include "pack_reader.h"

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

namespace crucible::muse_glimmer {

struct DFlashSafetensorsHeader {
  uint64_t file_bytes = 0;
  uint64_t data_begin = 0;
  std::map<std::string, st::TensorInfo> tensors;
};

inline uint64_t DFlashElems(const std::vector<int64_t>& shape) {
  uint64_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::runtime_error("muse_glimmer dflash: negative tensor dimension");
    const uint64_t ud = uint64_t(d);
    if (ud != 0 && n > std::numeric_limits<uint64_t>::max() / ud) {
      throw std::runtime_error("muse_glimmer dflash: tensor element count overflow");
    }
    n *= ud;
  }
  return n;
}

inline DFlashSafetensorsHeader ParseDFlashSafetensorsHeader(const std::string& json, uint64_t header_len,
                                                           uint64_t file_bytes, const std::string& origin) {
  DFlashSafetensorsHeader h;
  h.file_bytes = file_bytes;
  if (header_len > std::numeric_limits<uint64_t>::max() - 8) {
    throw std::runtime_error("muse_glimmer dflash: header length overflow in " + origin);
  }
  h.data_begin = 8 + header_len;
  if (h.data_begin > file_bytes) throw std::runtime_error("muse_glimmer dflash: header runs past end of " + origin);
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
      if ((k == "dtype" && have_dtype) || (k == "shape" && have_shape) || (k == "data_offsets" && have_off)) {
        throw std::runtime_error("muse_glimmer dflash: duplicate tensor field " + k + " on " + name);
      }
      if (k == "dtype") {
        ti.dtype = s.Str();
        have_dtype = true;
      } else if (k == "shape") {
        ti.shape = s.IntArray();
        have_shape = true;
      } else if (k == "data_offsets") {
        off = s.IntArray();
        have_off = true;
      } else {
        throw std::runtime_error("muse_glimmer dflash: unknown tensor field " + k + " on " + name);
      }
      s.Separator('}');
    }
    s.Expect('}');
    if (!have_dtype || !have_shape || !have_off || off.size() != 2 || off[0] < 0 || off[1] < off[0]) {
      throw std::runtime_error("muse_glimmer dflash: malformed tensor entry " + name);
    }
    if (uint64_t(off[1]) > data_bytes) {
      throw std::runtime_error("muse_glimmer dflash: tensor past end of file " + name);
    }
    const size_t bpe = st::DtypeBytes(ti.dtype);
    if (bpe == 0) {
      throw std::runtime_error("muse_glimmer dflash: unsupported dtype " + ti.dtype + " on " + name);
    }
    const uint64_t elems = DFlashElems(ti.shape);
    if (elems > std::numeric_limits<uint64_t>::max() / uint64_t(bpe)) {
      throw std::runtime_error("muse_glimmer dflash: tensor byte size overflow on " + name);
    }
    if (elems * uint64_t(bpe) != uint64_t(off[1] - off[0])) {
      throw std::runtime_error("muse_glimmer dflash: byte size mismatch on " + name);
    }
    ti.begin = h.data_begin + uint64_t(off[0]);
    ti.end = h.data_begin + uint64_t(off[1]);
    if (!h.tensors.emplace(name, std::move(ti)).second) {
      throw std::runtime_error("muse_glimmer dflash: duplicate tensor " + name);
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  for (const auto& [n, t] : h.tensors) spans.emplace_back(t.begin, t.end);
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i].first < spans[i - 1].second) throw std::runtime_error("muse_glimmer dflash: overlapping tensors");
  }
  return h;
}

struct DFlashPackSummary {
  PackFormat format = PackFormat::kDenseBf16;
  int tensor_count = 0;
  std::vector<Exl3LinearMeta> exl3_linears;
};

namespace dflash_detail {

struct ScopedFd {
  int fd = -1;
  uint64_t size = 0;

  ScopedFd() = default;
  explicit ScopedFd(const std::string& path) {
    // Omit O_NOFOLLOW so Hugging Face snapshot symlinks to ../../blobs/<sha256> remain valid.
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
      throw std::runtime_error("muse_glimmer dflash: cannot open " + st::BaseName(path) + ": " + std::strerror(errno));
    }
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 8) {
      ::close(fd);
      fd = -1;
      throw std::runtime_error("muse_glimmer dflash: file too small or not a regular file: " + st::BaseName(path));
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
      throw std::runtime_error("muse_glimmer dflash: file offset overflow on " + what);
    }
    const uint64_t pos = offset + uint64_t(done);
    const ssize_t got = ::pread(fd, out + done, bytes - done, off_t(pos));
    if (got < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("muse_glimmer dflash: read failed on " + what + ": " + std::strerror(errno));
    }
    if (got == 0) {
      throw std::runtime_error("muse_glimmer dflash: short read on " + what);
    }
    done += size_t(got);
  }
}

inline DFlashSafetensorsHeader ReadHeaderFromFd(const ScopedFd& f, const std::string& origin) {
  if (f.size < 8) {
    throw std::runtime_error("muse_glimmer dflash: bad header length");
  }
  uint8_t len8[8];
  PreadExact(f.fd, 0, len8, sizeof(len8), st::BaseName(origin));
  uint64_t n = 0;
  for (int i = 7; i >= 0; --i) n = (n << 8) | len8[i];
  if (n == 0 || n > (64ULL << 20) || n > f.size - 8) {
    throw std::runtime_error("muse_glimmer dflash: bad header length");
  }
  std::string json(size_t(n), '\0');
  PreadExact(f.fd, 8, json.data(), size_t(n), st::BaseName(origin));
  return ParseDFlashSafetensorsHeader(json, n, f.size, origin);
}

inline bool IsFloat(const std::string& dt) noexcept { return dt == "BF16" || dt == "F16" || dt == "F32"; }

inline st::TensorInfo Require(const DFlashSafetensorsHeader& h, const std::string& name) {
  auto it = h.tensors.find(name);
  if (it == h.tensors.end()) throw std::runtime_error("muse_glimmer dflash: missing tensor " + name);
  return it->second;
}

inline void RequireFloat(const DFlashSafetensorsHeader& h, const std::string& name, const std::vector<int64_t>& shape) {
  const st::TensorInfo ti = Require(h, name);
  if (!IsFloat(ti.dtype)) throw std::runtime_error("muse_glimmer dflash: bad float dtype on " + name);
  if (ti.shape != shape) throw std::runtime_error("muse_glimmer dflash: shape mismatch on " + name);
}

inline Exl3LinearMeta ValidateExl3(const DFlashSafetensorsHeader& h, int fd, const std::string& prefix,
                                   int in_dim, int out_dim) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 128) != 0 || (out_dim % 128) != 0) {
    throw std::runtime_error("muse_glimmer dflash: unaligned EXL3 dims on " + prefix);
  }
  const st::TensorInfo tr = Require(h, prefix + ".trellis");
  const st::TensorInfo suh = Require(h, prefix + ".suh");
  const st::TensorInfo svh = Require(h, prefix + ".svh");
  const st::TensorInfo mul1 = Require(h, prefix + ".mul1");
  if (tr.dtype != "I16" || tr.shape.size() != 3 || tr.shape[0] != in_dim / 16 || tr.shape[1] != out_dim / 16) {
    throw std::runtime_error("muse_glimmer dflash: bad trellis shape/dtype on " + prefix);
  }
  const int k = crucible::exl3_host::WidthCodeFromTrellisWords(tr.shape[2]);
  if (!crucible::exl3_host::IsSupportedHostExl3K(k)) {
    throw std::runtime_error("muse_glimmer dflash: unsupported EXL3 K on " + prefix);
  }
  if (suh.dtype != "F16" || suh.shape != std::vector<int64_t>{in_dim}) {
    throw std::runtime_error("muse_glimmer dflash: bad suh on " + prefix);
  }
  if (svh.dtype != "F16" || svh.shape != std::vector<int64_t>{out_dim}) {
    throw std::runtime_error("muse_glimmer dflash: bad svh on " + prefix);
  }
  if (mul1.dtype != "I32" || !mul1.shape.empty() || mul1.end - mul1.begin != sizeof(uint32_t)) {
    throw std::runtime_error("muse_glimmer dflash: bad mul1 on " + prefix);
  }
  uint32_t marker = 0;
  PreadExact(fd, mul1.begin, &marker, sizeof(marker), prefix + ".mul1");
  if (marker != kExl3Mul1Marker) {
    throw std::runtime_error("muse_glimmer dflash: invalid mul1 marker on " + prefix);
  }
  return Exl3LinearMeta{prefix, in_dim, out_dim, k, marker};
}

inline std::vector<float> ReadFloatF32(const DFlashSafetensorsHeader& h, int fd, const std::string& name,
                                       const std::vector<int64_t>& expected_shape) {
  RequireFloat(h, name, expected_shape);
  const st::TensorInfo ti = Require(h, name);
  const uint64_t elems_u64 = DFlashElems(ti.shape);
  if (elems_u64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
    throw std::runtime_error("muse_glimmer dflash: tensor byte size overflow on " + name);
  }
  const size_t elems = size_t(elems_u64);
  std::vector<float> out(elems);
  if (ti.dtype == "F32") {
    const size_t bytes = elems * sizeof(float);
    if (ti.end - ti.begin != bytes) throw std::runtime_error("muse_glimmer dflash: byte size mismatch on " + name);
    PreadExact(fd, ti.begin, out.data(), bytes, name);
  } else if (ti.dtype == "BF16") {
    const size_t bytes = elems * sizeof(uint16_t);
    if (ti.end - ti.begin != bytes) throw std::runtime_error("muse_glimmer dflash: byte size mismatch on " + name);
    std::vector<uint16_t> raw(elems);
    PreadExact(fd, ti.begin, raw.data(), bytes, name);
    for (size_t i = 0; i < elems; ++i) out[i] = crucible::exl3_host::Bf16BitsToF32(raw[i]);
  } else if (ti.dtype == "F16") {
    const size_t bytes = elems * sizeof(uint16_t);
    if (ti.end - ti.begin != bytes) throw std::runtime_error("muse_glimmer dflash: byte size mismatch on " + name);
    std::vector<uint16_t> raw(elems);
    PreadExact(fd, ti.begin, raw.data(), bytes, name);
    for (size_t i = 0; i < elems; ++i) out[i] = crucible::exl3_host::HalfBitsToF32(raw[i]);
  } else {
    throw std::runtime_error("muse_glimmer dflash: unsupported float dtype on " + name);
  }
  return out;
}

inline std::vector<uint16_t> ReadFloatAsBf16(const DFlashSafetensorsHeader& h, int fd, const std::string& name,
                                             const std::vector<int64_t>& expected_shape) {
  RequireFloat(h, name, expected_shape);
  const st::TensorInfo ti = Require(h, name);
  const uint64_t elems_u64 = DFlashElems(ti.shape);
  if (elems_u64 > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
    throw std::runtime_error("muse_glimmer dflash: tensor byte size overflow on " + name);
  }
  const size_t elems = size_t(elems_u64);
  std::vector<uint16_t> out(elems);
  if (ti.dtype == "BF16") {
    const size_t bytes = elems * sizeof(uint16_t);
    if (ti.end - ti.begin != bytes) throw std::runtime_error("muse_glimmer dflash: byte size mismatch on " + name);
    PreadExact(fd, ti.begin, out.data(), bytes, name);
  } else {
    const std::vector<float> tmp = ReadFloatF32(h, fd, name, expected_shape);
    for (size_t i = 0; i < elems; ++i) out[i] = DFlashF32ToBf16(tmp[i]);
  }
  return out;
}

inline HostLinear ReadLinear(const DFlashSafetensorsHeader& h, int fd, const std::string& prefix,
                             int in_dim, int out_dim) {
  HostLinear lin;
  if (h.tensors.find(prefix + ".trellis") != h.tensors.end()) {
    const Exl3LinearMeta m = ValidateExl3(h, fd, prefix, in_dim, out_dim);
    lin.in_dim = m.in_dim;
    lin.out_dim = m.out_dim;
    lin.k = m.k;
    const size_t t_dwords = size_t(crucible::TileDwords(m.k));
    const size_t n_tiles = CheckedMulBytes(size_t(m.in_dim / 16), size_t(m.out_dim / 16));
    const size_t raw_bytes = CheckedMul3(n_tiles, t_dwords, sizeof(uint32_t));
    std::vector<uint8_t> raw(raw_bytes);
    const st::TensorInfo tr = Require(h, prefix + ".trellis");
    if (tr.end - tr.begin != raw.size()) {
      throw std::runtime_error("muse_glimmer dflash: trellis byte length mismatch on " + prefix);
    }
    PreadExact(fd, tr.begin, raw.data(), raw.size(), prefix + ".trellis");
    lin.tiles.resize(CheckedMulBytes(n_tiles, t_dwords));
    crucible::exl3_host::RepackTrellisToCrucible(raw.data(), m.in_dim, m.out_dim, m.k, lin.tiles.data());
    lin.suh.resize(size_t(m.in_dim));
    lin.svh.resize(size_t(m.out_dim));
    const st::TensorInfo suh_ti = Require(h, prefix + ".suh");
    const st::TensorInfo svh_ti = Require(h, prefix + ".svh");
    const size_t suh_bytes = CheckedMulBytes(lin.suh.size(), sizeof(uint16_t));
    const size_t svh_bytes = CheckedMulBytes(lin.svh.size(), sizeof(uint16_t));
    if (suh_ti.end - suh_ti.begin != suh_bytes || svh_ti.end - svh_ti.begin != svh_bytes) {
      throw std::runtime_error("muse_glimmer dflash: suh/svh byte length mismatch on " + prefix);
    }
    PreadExact(fd, suh_ti.begin, lin.suh.data(), suh_bytes, prefix + ".suh");
    PreadExact(fd, svh_ti.begin, lin.svh.data(), svh_bytes, prefix + ".svh");
  } else {
    lin.in_dim = in_dim;
    lin.out_dim = out_dim;
    lin.k = 0;
    lin.dense = ReadFloatF32(h, fd, prefix + ".weight", {out_dim, in_dim});
  }
  return lin;
}

}  // namespace dflash_detail

inline DFlashSafetensorsHeader ReadDFlashSafetensorsHeader(const std::string& path) {
  dflash_detail::ScopedFd f(path);
  return dflash_detail::ReadHeaderFromFd(f, path);
}

struct ValidatedDFlashPack {
  dflash_detail::ScopedFd fd;
  DFlashSafetensorsHeader header;
  DFlashPackSummary summary;
};

inline ValidatedDFlashPack OpenAndValidateDFlashPack(const std::string& path, const MuseGlimmerDFlashGeometry& g) {
  if (!g.IsValid()) throw std::invalid_argument("muse_glimmer dflash: invalid geometry");
  dflash_detail::ScopedFd f(path);
  DFlashSafetensorsHeader h = dflash_detail::ReadHeaderFromFd(f, path);

  const int64_t D = g.hidden, R = g.selector_rank, V = g.vocab, F = g.FeatureWidth();
  const int64_t Q = g.QDim(), KV = g.KvDim(), I = g.intermediate, HD = g.head_dim, NC = g.ConvProjOut();

  DFlashPackSummary sum;
  int expected_tensors = 0;

  dflash_detail::RequireFloat(h, "candidate_selector.hidden_projection.weight", {R, D});
  dflash_detail::RequireFloat(h, "candidate_selector.predecessor_codebook", {V, R});
  dflash_detail::RequireFloat(h, "candidate_selector.successor_codebook", {V, R});
  dflash_detail::RequireFloat(h, "hidden_norm.weight", {D});
  dflash_detail::RequireFloat(h, "norm.weight", {D});
  expected_tensors += 5;

  auto check_lin = [&](const std::string& prefix, int in_d, int out_d) {
    if (h.tensors.find(prefix + ".trellis") != h.tensors.end()) {
      sum.format = PackFormat::kExl3Mul1;
      sum.exl3_linears.push_back(dflash_detail::ValidateExl3(h, f.fd, prefix, in_d, out_d));
      expected_tensors += 4;
    } else {
      dflash_detail::RequireFloat(h, prefix + ".weight", {out_d, in_d});
      expected_tensors += 1;
    }
  };

  check_lin("fc", int(F), int(D));
  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    dflash_detail::RequireFloat(h, p + "attention_conv.base_kernel", {2, g.conv_taps, D});
    dflash_detail::RequireFloat(h, p + "attention_conv.kernel_projection.weight", {NC, D});
    dflash_detail::RequireFloat(h, p + "input_layernorm.weight", {D});
    dflash_detail::RequireFloat(h, p + "mlp_conv.base_kernel", {2, g.conv_taps, D});
    dflash_detail::RequireFloat(h, p + "mlp_conv.kernel_projection.weight", {NC, D});
    dflash_detail::RequireFloat(h, p + "post_attention_layernorm.weight", {D});
    dflash_detail::RequireFloat(h, p + "self_attn.q_norm.weight", {HD});
    dflash_detail::RequireFloat(h, p + "self_attn.k_norm.weight", {HD});
    expected_tensors += 8;
    check_lin(p + "self_attn.q_proj", int(D), int(Q));
    check_lin(p + "self_attn.k_proj", int(D), int(KV));
    check_lin(p + "self_attn.v_proj", int(D), int(KV));
    check_lin(p + "self_attn.o_proj", int(Q), int(D));
    check_lin(p + "mlp.gate_proj", int(D), int(I));
    check_lin(p + "mlp.up_proj", int(D), int(I));
    check_lin(p + "mlp.down_proj", int(I), int(D));
  }
  if (int(h.tensors.size()) != expected_tensors) {
    throw std::runtime_error("muse_glimmer dflash: unexpected tensor count (" + std::to_string(h.tensors.size()) +
                             " vs expected " + std::to_string(expected_tensors) + ")");
  }
  sum.tensor_count = expected_tensors;
  return {std::move(f), std::move(h), std::move(sum)};
}

inline DFlashPackSummary ValidateDFlashPack(const std::string& path, const MuseGlimmerDFlashGeometry& g) {
  return OpenAndValidateDFlashPack(path, g).summary;
}

struct MuseGlimmerDFlashLayerWeights {
  std::vector<uint16_t> attn_conv_base, mlp_conv_base;  // BF16 [2, conv_taps, D]
  std::vector<float> attn_conv_proj, mlp_conv_proj;     // F32 (from F16/BF16) [NC, D]
  std::vector<float> input_norm, post_attn_norm;        // F32 [D]
  std::vector<float> q_norm, k_norm;                    // F32 [HD]
  HostLinear q_proj, k_proj, v_proj, o_proj;
  HostLinear gate_proj, up_proj, down_proj;
};

struct MuseGlimmerDFlashWeights {
  MuseGlimmerDFlashGeometry geom;
  PackFormat format = PackFormat::kDenseBf16;
  std::vector<float> sel_hidden_proj;          // F32 (from F16/BF16) [R, D]
  std::vector<uint16_t> sel_pred, sel_succ;    // BF16 [V, R]
  HostLinear fc;                               // [D, FeatureWidth]
  std::vector<float> hidden_norm, norm;        // F32 [D]
  std::vector<MuseGlimmerDFlashLayerWeights> layers;
};

inline MuseGlimmerDFlashWeights LoadDFlashWeights(const std::string& path, const MuseGlimmerDFlashGeometry& g) {
  const ValidatedDFlashPack vf = OpenAndValidateDFlashPack(path, g);
  const DFlashSafetensorsHeader& h = vf.header;
  const int fd = vf.fd.fd;
  const int64_t D = g.hidden, R = g.selector_rank, V = g.vocab, HD = g.head_dim, NC = g.ConvProjOut();

  MuseGlimmerDFlashWeights w;
  w.geom = g;
  w.format = vf.summary.format;
  w.sel_hidden_proj = dflash_detail::ReadFloatF32(h, fd, "candidate_selector.hidden_projection.weight", {R, D});
  w.sel_pred = dflash_detail::ReadFloatAsBf16(h, fd, "candidate_selector.predecessor_codebook", {V, R});
  w.sel_succ = dflash_detail::ReadFloatAsBf16(h, fd, "candidate_selector.successor_codebook", {V, R});
  w.fc = dflash_detail::ReadLinear(h, fd, "fc", g.FeatureWidth(), g.hidden);
  w.hidden_norm = dflash_detail::ReadFloatF32(h, fd, "hidden_norm.weight", {D});
  w.norm = dflash_detail::ReadFloatF32(h, fd, "norm.weight", {D});
  w.layers.resize(size_t(g.layers));

  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    auto& L = w.layers[size_t(l)];
    L.attn_conv_base = dflash_detail::ReadFloatAsBf16(h, fd, p + "attention_conv.base_kernel", {2, g.conv_taps, D});
    L.attn_conv_proj = dflash_detail::ReadFloatF32(h, fd, p + "attention_conv.kernel_projection.weight", {NC, D});
    L.input_norm = dflash_detail::ReadFloatF32(h, fd, p + "input_layernorm.weight", {D});
    L.mlp_conv_base = dflash_detail::ReadFloatAsBf16(h, fd, p + "mlp_conv.base_kernel", {2, g.conv_taps, D});
    L.mlp_conv_proj = dflash_detail::ReadFloatF32(h, fd, p + "mlp_conv.kernel_projection.weight", {NC, D});
    L.post_attn_norm = dflash_detail::ReadFloatF32(h, fd, p + "post_attention_layernorm.weight", {D});
    L.q_norm = dflash_detail::ReadFloatF32(h, fd, p + "self_attn.q_norm.weight", {HD});
    L.k_norm = dflash_detail::ReadFloatF32(h, fd, p + "self_attn.k_norm.weight", {HD});
    L.q_proj = dflash_detail::ReadLinear(h, fd, p + "self_attn.q_proj", g.hidden, g.QDim());
    L.k_proj = dflash_detail::ReadLinear(h, fd, p + "self_attn.k_proj", g.hidden, g.KvDim());
    L.v_proj = dflash_detail::ReadLinear(h, fd, p + "self_attn.v_proj", g.hidden, g.KvDim());
    L.o_proj = dflash_detail::ReadLinear(h, fd, p + "self_attn.o_proj", g.QDim(), g.hidden);
    L.gate_proj = dflash_detail::ReadLinear(h, fd, p + "mlp.gate_proj", g.hidden, g.intermediate);
    L.up_proj = dflash_detail::ReadLinear(h, fd, p + "mlp.up_proj", g.hidden, g.intermediate);
    L.down_proj = dflash_detail::ReadLinear(h, fd, p + "mlp.down_proj", g.intermediate, g.hidden);
  }
  return w;
}

}  // namespace crucible::muse_glimmer
