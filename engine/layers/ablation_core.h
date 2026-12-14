// Pure-host, family-agnostic runtime abliteration (CRUCIBLE_ABLATE=FILE):
// sidecar parsing, fail-closed validation, SHA-256 hashing, buffer packing,
// and exact CPU FP32/FP64 references for Rank-1 and Rank-2 edits.
// Zero HIP dependency and zero model-geometry dependency so Flash-Next, Qwen4,
// GLM-5.3-Flash, and Inkling-2-Mini share one verified implementation.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"

namespace crucible {

// Reviewed sidecar pin metadata (used by Flash-Next and Qwen4 reviewed packs).
struct AblationPin {
  const char* sha256;
  const char* source;
  int expert_k, head_k;
};

// A sidecar is well under 4 MB; this cap bounds reads of an accidental wrong path.
constexpr size_t kAblationMaxBytes = size_t(16) << 20;
// Every read direction row a[k] must be a unit vector within this tolerance.
constexpr double kAblationUnitTolerance = 1e-3;
// Supported runtime abliteration ranks: r=1 (1D [W]) and r=2 (2D [2, W]).
constexpr int kAblationMaxRank = 2;
// Fixed thread block width for deterministic dot reductions across all families.
constexpr int kAblateThreads = 256;

// The order of the values is the order of the sites inside a layer: attention first.
enum class AblationKind : uint8_t { kAttn = 0, kAttnIn = 1, kMlp = 2, kRouted = 3, kShexp = 4 };

struct AblationGeometry {
  int layers = 0;
  int hidden = 0;
  int mixer_out_width = 0;
  bool allow_extended = false;
  const char* family = nullptr;
};

struct AblationSite {
  int layer = 0;
  bool mlp = false;  // false: attention/mixer output projection; true: MLP/MoE output
  AblationKind kind = AblationKind::kAttn;
  // Row-major [rank, read_width] and [rank, hidden].
  std::vector<float> a, b;
  int rank = 1;
};

struct AblationSet {
  std::string sha256;
  const AblationPin* pin = nullptr;
  std::vector<AblationSite> sites;  // sorted by layer, attention first
  std::string format;

  int MaxRank() const noexcept {
    int r = 0;
    for (const AblationSite& s : sites) r = std::max(r, s.rank);
    return r;
  }
};

namespace sha256_detail {
inline uint32_t Rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline void Block(uint32_t h[8], const uint8_t* p) {
  static constexpr uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t w[64];
  for (int i = 0; i < 16; ++i)
    w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t t1 = hh + (Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
    const uint32_t t2 = (Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
}  // namespace sha256_detail

inline std::string Sha256Hex(const uint8_t* p, size_t n) {
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const size_t full = n / 64 * 64;
  for (size_t i = 0; i < full; i += 64) sha256_detail::Block(h, p + i);
  uint8_t tail[128] = {};
  const size_t rest = n - full;
  if (rest) std::memcpy(tail, p + full, rest);
  tail[rest] = 0x80;
  const size_t blocks = rest + 9 > 64 ? 2 : 1;
  const uint64_t bits = uint64_t(n) * 8;
  for (int i = 0; i < 8; ++i) tail[blocks * 64 - 1 - i] = uint8_t(bits >> (8 * i));
  for (size_t i = 0; i < blocks; ++i) sha256_detail::Block(h, tail + 64 * i);
  static constexpr char hex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (const uint32_t v : h)
    for (int s = 28; s >= 0; s -= 4) out += hex[(v >> s) & 15];
  return out;
}

namespace ablation_detail {

[[noreturn]] inline void Reject(const std::string& reason) {
  throw std::invalid_argument("ablation file: " + reason);
}

// Parses "model.language_model.layers.N.abl_SITE.X"; returns false otherwise.
inline bool SplitKey(const std::string& name, int& layer, AblationKind& kind, char& part) {
  static const std::string prefix = "model.language_model.layers.";
  if (name.compare(0, prefix.size(), prefix) != 0) return false;
  size_t i = prefix.size(), j = i;
  while (j < name.size() && j - i < 3 && name[j] >= '0' && name[j] <= '9') ++j;
  if (j == i || (name[i] == '0' && j - i > 1)) return false;
  layer = std::stoi(name.substr(i, j - i));
  const std::string rest = name.substr(j);
  static const std::pair<const char*, AblationKind> sites[] = {
      {".abl_attn.", AblationKind::kAttn},     {".abl_attn_in.", AblationKind::kAttnIn},
      {".abl_mlp.", AblationKind::kMlp},       {".abl_routed.", AblationKind::kRouted},
      {".abl_shexp.", AblationKind::kShexp}};
  for (const auto& [site, k] : sites) {
    const std::string s(site);
    if (rest.size() == s.size() + 1 && rest.compare(0, s.size(), s) == 0 && (rest.back() == 'a' || rest.back() == 'b')) {
      kind = k;
      part = rest.back();
      return true;
    }
  }
  return false;
}

inline bool IsMoeSite(AblationKind kind) noexcept {
  return kind == AblationKind::kMlp || kind == AblationKind::kRouted || kind == AblationKind::kShexp;
}

inline const char* SiteName(AblationKind kind) noexcept {
  switch (kind) {
    case AblationKind::kAttn: return "attn";
    case AblationKind::kAttnIn: return "attn_in";
    case AblationKind::kMlp: return "mlp";
    case AblationKind::kRouted: return "routed";
    case AblationKind::kShexp: return "shexp";
  }
  return "?";
}

inline int SiteReadWidth(AblationKind kind, const AblationGeometry& geom) noexcept {
  return kind == AblationKind::kAttnIn ? geom.mixer_out_width : geom.hidden;
}

inline bool ParseStrictPositiveInt(std::string_view text, int& out) noexcept {
  if (text.empty() || text.size() > 9) return false;
  int v = 0;
  for (char c : text) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + (c - '0');
  }
  if (v <= 0) return false;
  out = v;
  return true;
}

}  // namespace ablation_detail

inline bool AblationNeedsExtendedWrite(const AblationSet& set) noexcept {
  for (const AblationSite& site : set.sites)
    if (site.kind != AblationKind::kAttn && site.kind != AblationKind::kMlp) return true;
  return false;
}

inline bool AblationIsZeroExpertTouch(const AblationSet& set) noexcept {
  for (const AblationSite& site : set.sites)
    if (site.kind == AblationKind::kRouted || site.kind == AblationKind::kShexp) return false;
  return true;
}

// Validates a safetensors ablation sidecar against an arbitrary model family geometry.
// Supports Rank-1 (shape [W]) and Rank-2 (shape [2, W]) F32 direction pairs.
inline AblationSet ParseAblationForGeometry(const std::vector<uint8_t>& bytes, const AblationGeometry& geom) {
  using ablation_detail::Reject;
  if (geom.layers <= 0 || geom.hidden <= 0) Reject("invalid model geometry");
  if (bytes.size() < 8) Reject("file is too short for a safetensors header");
  uint64_t hlen = 0;
  for (int i = 0; i < 8; ++i) hlen |= uint64_t(bytes[i]) << (8 * i);
  if (hlen > bytes.size() - 8) Reject("header length exceeds the file size");
  const uint8_t* payload = bytes.data() + 8 + hlen;
  const uint64_t payload_bytes = bytes.size() - 8 - hlen;

  struct PartData {
    int rank = 0;
    std::vector<float> values;
  };
  // key: (layer, kind) -> {a, b}
  std::map<std::pair<int, AblationKind>, std::array<PartData, 2>> found;
  std::string format;
  try {
    st::Scanner sc(std::string_view(reinterpret_cast<const char*>(bytes.data() + 8), size_t(hlen)),
                   "ablation", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
        if (sc.Peek('{')) {
          sc.Expect('{');
          while (!sc.Peek('}')) {
            const std::string mk = sc.Str();
            sc.Expect(':');
            if (sc.Peek('"')) {
              const std::string mv = sc.Str();
              if (mk == "format") {
                format = mv;
              } else if (mk == "hidden") {
                int h = 0;
                if (ablation_detail::ParseStrictPositiveInt(mv, h) && h != geom.hidden) {
                  Reject("metadata hidden " + mv + " does not match model hidden " + std::to_string(geom.hidden));
                }
              } else if (mk == "family" && geom.family && *geom.family && !mv.empty() && mv != geom.family) {
                Reject("metadata family " + mv + " does not match model family " + std::string(geom.family));
              }
            } else {
              sc.Skip();
            }
            sc.Separator('}');
          }
          sc.Expect('}');
        } else {
          sc.Skip();
        }
        sc.Separator('}');
        continue;
      }
      int layer = 0;
      AblationKind kind = AblationKind::kAttn;
      char part = 0;
      if (!ablation_detail::SplitKey(name, layer, kind, part)) Reject("unexpected tensor " + name);
      if (!geom.allow_extended && kind != AblationKind::kAttn && kind != AblationKind::kMlp) {
        Reject("site abl_" + std::string(ablation_detail::SiteName(kind)) +
               " is not supported for this model family");
      }
      const int width = part == 'a' ? ablation_detail::SiteReadWidth(kind, geom) : geom.hidden;
      if (width <= 0) Reject("unsupported width for " + name);
      if (layer < 0 || layer >= geom.layers) Reject("layer out of range in " + name);
      std::string dtype;
      std::vector<int64_t> shape, offsets;
      unsigned fields = 0;
      sc.Expect('{');
      while (!sc.Peek('}')) {
        const std::string key = sc.Str();
        sc.Expect(':');
        if (key == "dtype") { dtype = sc.Str(); fields |= 1; }
        else if (key == "shape") { shape = sc.IntArray(); fields |= 2; }
        else if (key == "data_offsets") { offsets = sc.IntArray(); fields |= 4; }
        else sc.Skip();
        sc.Separator('}');
      }
      sc.Expect('}');
      if (fields != 7) Reject("missing dtype, shape or data_offsets for " + name);
      if (dtype != "F32") Reject(name + " must be F32, not " + dtype);
      int rank = 0;
      if (shape == std::vector<int64_t>{width}) {
        rank = 1;
      } else if (shape == std::vector<int64_t>{2, width}) {
        rank = 2;
      } else {
        Reject(name + " must have shape [" + std::to_string(width) + "] or [2, " + std::to_string(width) + "]");
      }
      const int64_t elems = int64_t(rank) * int64_t(width);
      if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0] ||
          uint64_t(offsets[1]) > payload_bytes ||
          uint64_t(offsets[1]) - uint64_t(offsets[0]) != uint64_t(elems) * 4) {
        Reject("data_offsets of " + name + " lie outside the payload or do not match the shape");
      }
      auto& slot = found[{layer, kind}][part == 'a' ? 0 : 1];
      if (!slot.values.empty()) Reject("duplicate tensor " + name);
      slot.rank = rank;
      slot.values.resize(size_t(elems));
      std::memcpy(slot.values.data(), payload + offsets[0], size_t(elems) * sizeof(float));
      for (const float v : slot.values)
        if (!std::isfinite(v)) Reject(name + " has a value that is not finite");
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::runtime_error& e) {
    Reject(std::string("malformed header: ") + e.what());
  }
  if (found.empty()) Reject("the file has no ablation vectors");
  // One pair on y and the extended sites of the same sublayer do not combine.
  for (const auto& [key, ab] : found) {
    const auto has = [&](AblationKind k) { return found.count({key.first, k}) != 0; };
    if (key.second == AblationKind::kAttn && has(AblationKind::kAttnIn))
      Reject("layer " + std::to_string(key.first) + " mixes abl_attn and abl_attn_in");
    if (key.second == AblationKind::kMlp && (has(AblationKind::kRouted) || has(AblationKind::kShexp)))
      Reject("layer " + std::to_string(key.first) + " mixes abl_mlp with abl_routed or abl_shexp");
  }
  AblationSet set;
  set.format = std::move(format);
  for (auto& [key, ab] : found) {
    const std::string where = "layer " + std::to_string(key.first) + " " + ablation_detail::SiteName(key.second);
    if (ab[0].values.empty() || ab[1].values.empty()) Reject(where + " needs both a and b");
    if (ab[0].rank != ab[1].rank) Reject(where + ": a and b have different ranks");
    const int rank = ab[0].rank;
    const int read_width = ablation_detail::SiteReadWidth(key.second, geom);
    for (int r = 0; r < rank; ++r) {
      double n = 0;
      const float* row = ab[0].values.data() + size_t(r) * size_t(read_width);
      for (int i = 0; i < read_width; ++i) n += double(row[i]) * row[i];
      if (std::fabs(std::sqrt(n) - 1.0) > kAblationUnitTolerance) Reject(where + ": a is not a unit vector");
    }
    AblationSite site;
    site.layer = key.first;
    site.mlp = ablation_detail::IsMoeSite(key.second);
    site.kind = key.second;
    site.a = std::move(ab[0].values);
    site.b = std::move(ab[1].values);
    site.rank = rank;
    set.sites.push_back(std::move(site));
  }
  return set;
}

inline std::vector<uint8_t> ReadAblationFileBytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::invalid_argument("cannot open ablation file " + path + ": " + std::strerror(errno));
  const std::streamoff size = f.tellg();
  if (size < 0 || uint64_t(size) > kAblationMaxBytes)
    throw std::invalid_argument("ablation file " + path + " is larger than 16 MiB");
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  f.seekg(0);
  if (size > 0 && !f.read(reinterpret_cast<char*>(bytes.data()), size))
    throw std::invalid_argument("cannot read ablation file " + path);
  return bytes;
}

// Loads and validates a sidecar for GLM-5.3-Flash, Inkling-2-Mini, or an explicit family geometry.
inline AblationSet LoadFamilyAblationFile(const std::string& path, const AblationGeometry& geom) {
  const std::vector<uint8_t> bytes = ReadAblationFileBytes(path);
  AblationSet set = ParseAblationForGeometry(bytes, geom);
  set.sha256 = Sha256Hex(bytes.data(), bytes.size());
  return set;
}

// Packs row-major a[rank, read_width] and b[rank, hidden] into device order:
//   rank == 1: [a0 (read_width), b0 (hidden)]
//   rank == 2: [a0 (read_width), b0 (hidden), a1 (read_width), b1 (hidden)]
inline std::vector<float> PackAblationPair(const std::vector<float>& a, const std::vector<float>& b, int rank,
                                           int read_width, int hidden) {
  if (rank < 1 || rank > kAblationMaxRank) {
    throw std::invalid_argument("ablation pack: unsupported rank");
  }
  if (a.size() != size_t(rank) * size_t(read_width) || b.size() != size_t(rank) * size_t(hidden)) {
    throw std::invalid_argument("ablation pack: vector length does not match rank and dimensions");
  }
  std::vector<float> out;
  out.reserve(size_t(rank) * size_t(read_width + hidden));
  for (int r = 0; r < rank; ++r) {
    const float* ar = a.data() + size_t(r) * size_t(read_width);
    const float* br = b.data() + size_t(r) * size_t(hidden);
    out.insert(out.end(), ar, ar + read_width);
    out.insert(out.end(), br, br + hidden);
  }
  return out;
}

// CPU reference of AblateInplaceRank{1,2}Kernel's reduction order, bit for bit for any hidden > 0:
// thread t of 256 accumulates elements t, t + 256, ... with fma, then a 256-entry halving tree.
inline float AblationDotRefDyn(const float* y, const float* a, int n) noexcept {
  float part[kAblateThreads];
  for (int t = 0; t < kAblateThreads; ++t) {
    float acc = 0.f;
    for (int d = t; d < n; d += kAblateThreads) acc = std::fmaf(y[d], a[d], acc);
    part[t] = acc;
  }
  for (int s = kAblateThreads / 2; s > 0; s >>= 1)
    for (int t = 0; t < s; ++t) part[t] = part[t] + part[t + s];
  return part[0];
}

// Exact bit-for-bit CPU FP32 reference for in-place Rank-1 / Rank-2 sublayer output abliteration:
//   rank 1: y <- y - dot(y, a0) * b0
//   rank 2: y <- y - dot(y, a0) * b0 - dot(y, a1) * b1  (both dots use the pre-edit y).
// `ab` uses PackAblationPair layout: [a0, b0] (rank 1) or [a0, b0, a1, b1] (rank 2).
inline void AblateInplaceRef(float* y, int hidden, const float* ab, int rank) noexcept {
  if (!y || !ab || hidden <= 0 || rank <= 0) return;
  const float* a0 = ab;
  const float* b0 = ab + hidden;
  const float c0 = AblationDotRefDyn(y, a0, hidden);
  if (rank == 1) {
    for (int d = 0; d < hidden; ++d) y[d] = std::fmaf(-c0, b0[d], y[d]);
    return;
  }
  const float* a1 = ab + 2 * hidden;
  const float* b1 = ab + 3 * hidden;
  const float c1 = AblationDotRefDyn(y, a1, hidden);
  for (int d = 0; d < hidden; ++d) {
    const float v = std::fmaf(-c0, b0[d], y[d]);
    y[d] = std::fmaf(-c1, b1[d], v);
  }
}

// True FP64 CPU reference for Rank-1 / Rank-2 linear projection edit:
//   y_out[d] = y_in[d] - sum_{r=0..rank-1} (dot_fp64(x_in, a_r) * b_r[d]).
inline void AblateLinearRefFp64(const float* y_in, const float* x_in, int read_width, int hidden,
                                const float* a, const float* b, int rank, double* y_out) {
  std::array<double, kAblationMaxRank> dots{};
  for (int r = 0; r < rank; ++r) {
    double acc = 0.0;
    const float* ar = a + size_t(r) * size_t(read_width);
    for (int i = 0; i < read_width; ++i) acc += double(x_in[i]) * double(ar[i]);
    dots[size_t(r)] = acc;
  }
  for (int d = 0; d < hidden; ++d) {
    double v = double(y_in[d]);
    for (int r = 0; r < rank; ++r) {
      const float* br = b + size_t(r) * size_t(hidden);
      v -= dots[size_t(r)] * double(br[d]);
    }
    y_out[d] = v;
  }
}

// Builds the 64-bit stock row bitmask for a batch where row_ablate[r] is true iff row r is ablated.
// Sets any_ablate=false and returns 0 for all-stock batches of any size (including R > 64).
// Throws std::invalid_argument only when a mixed batch has a stock row at index >= 64.
inline uint64_t BuildBatchStockMask(const std::vector<bool>& row_ablate, bool& any_ablate) {
  any_ablate = false;
  bool has_high_stock = false;
  uint64_t stock_mask = 0;
  for (size_t r = 0; r < row_ablate.size(); ++r) {
    if (row_ablate[r]) {
      any_ablate = true;
    } else if (r >= 64) {
      has_high_stock = true;
    } else {
      stock_mask |= (1ull << r);
    }
  }
  if (!any_ablate) return 0;
  if (has_high_stock) {
    throw std::invalid_argument("mixed stock/ablated batch exceeds 64-row stock_mask capacity");
  }
  return stock_mask;
}

}  // namespace crucible
