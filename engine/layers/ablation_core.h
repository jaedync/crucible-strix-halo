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
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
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
// Every read direction row a[k] (and gated refusal direction r) must be a unit vector within this tolerance.
constexpr double kAblationUnitTolerance = 1e-3;
// Supported runtime abliteration ranks for linear pairs: r=1 (1D [W]) and r=2 (2D [2, W]).
constexpr int kAblationMaxRank = 2;
// Strict bounds for crucible.ablate.4 gated ablation parameters (fail-closed against corrupt sidecars).
constexpr float kAblationMaxWeight = 16.0f;
constexpr float kAblationMaxAbsOffset = 1e4f;
constexpr float kAblationMaxAbsThreshold = 1e4f;
// Fixed thread block width for deterministic dot reductions across all families.
constexpr int kAblateThreads = 256;

// The order of the values is the order of the sites inside a layer/visit: attention first.
enum class AblationKind : uint8_t {
  kAttn = 0,
  kAttnIn = 1,
  kMlp = 2,
  kRouted = 3,
  kShexp = 4,
  kPostAttn = 5,
  kPostMlp = 6,
};

struct AblationGeometry {
  int layers = 0;
  int hidden = 0;
  int mixer_out_width = 0;
  bool allow_extended = false;
  const char* family = nullptr;
  int visits = 0;                // Logical loop visits (e.g. 48 on Inkling-2-Mini); 0 => layer-indexed only.
  bool allow_gated = false;      // Enables crucible.ablate.4 per-token detector-gated projection sites.
  bool allow_post_conv = false;  // Enables abl_post_attn and abl_post_mlp post-ShortConv residual sites.
};

struct AblationSite {
  int layer = 0;
  bool mlp = false;  // false: attention/mixer output projection; true: MLP/MoE output
  AblationKind kind = AblationKind::kAttn;
  // Row-major [rank, read_width] and [rank, hidden].
  std::vector<float> a, b;
  int rank = 1;
};

// Format crucible.ablate.4 site: per-token detector-gated projection with affine offset and optional clamp:
//   if (d.empty() || dot(d, y) > threshold):
//     proj = dot(r, y) - offset
//     if (clamp_positive) proj = max(proj, 0)
//     y' = y - (weight * proj) * r
struct GatedAblationSite {
  int index = 0;  // physical layer (0..layers-1) or logical loop visit (0..visits-1)
  bool mlp = false;
  AblationKind kind = AblationKind::kPostAttn;
  std::vector<float> r;       // [hidden] unit refusal direction
  std::vector<float> d;       // [hidden] optional detector (empty => ungated fallback)
  float weight = 0.0f;        // w in [0, kAblationMaxWeight]
  float offset = 0.0f;        // c in [-kAblationMaxAbsOffset, kAblationMaxAbsOffset]
  float threshold = 0.0f;     // t in [-kAblationMaxAbsThreshold, kAblationMaxAbsThreshold] (0 when d is empty)
  bool clamp_positive = true; // true => max(dot(r, y) - c, 0)

  bool HasDetector() const noexcept { return !d.empty(); }
};

struct AblationSet {
  std::string sha256;
  const AblationPin* pin = nullptr;
  std::vector<AblationSite> sites;              // sorted by layer, attention first (crucible.ablate.1/.2/.3)
  std::vector<GatedAblationSite> gated_sites;   // sorted by index, attention first (crucible.ablate.4)
  std::string format;
  bool visit_indexed = false;

  bool HasGated() const noexcept { return !gated_sites.empty(); }
  size_t TotalSites() const noexcept { return sites.size() + gated_sites.size(); }

  int MaxRank() const noexcept {
    int r = 0;
    for (const AblationSite& s : sites) r = std::max(r, s.rank);
    if (r == 0 && !gated_sites.empty()) r = 1;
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

enum class AblationPart : uint8_t { kA = 0, kB = 1, kR = 2, kD = 3, kParams = 4 };

inline bool IsGatedPart(AblationPart part) noexcept {
  return part == AblationPart::kR || part == AblationPart::kD || part == AblationPart::kParams;
}

inline bool IsPostConvSite(AblationKind kind) noexcept {
  return kind == AblationKind::kPostAttn || kind == AblationKind::kPostMlp;
}

// Parses "model.language_model.layers.N.abl_SITE.PART"; returns false otherwise.
inline bool SplitKey(const std::string& name, int& index, AblationKind& kind, AblationPart& part) {
  static const std::string prefix = "model.language_model.layers.";
  if (name.compare(0, prefix.size(), prefix) != 0) return false;
  size_t i = prefix.size(), j = i;
  while (j < name.size() && j - i < 3 && name[j] >= '0' && name[j] <= '9') ++j;
  if (j == i || (name[i] == '0' && j - i > 1)) return false;
  index = std::stoi(name.substr(i, j - i));
  const std::string rest = name.substr(j);
  static const std::pair<const char*, AblationKind> sites[] = {
      {".abl_attn.", AblationKind::kAttn},       {".abl_attn_in.", AblationKind::kAttnIn},
      {".abl_mlp.", AblationKind::kMlp},         {".abl_routed.", AblationKind::kRouted},
      {".abl_shexp.", AblationKind::kShexp},     {".abl_post_attn.", AblationKind::kPostAttn},
      {".abl_post_mlp.", AblationKind::kPostMlp}};
  for (const auto& [site, k] : sites) {
    const std::string s(site);
    if (rest.compare(0, s.size(), s) == 0) {
      const std::string_view suffix(rest.data() + s.size(), rest.size() - s.size());
      if (suffix == "a") {
        kind = k;
        part = AblationPart::kA;
        return true;
      }
      if (suffix == "b") {
        kind = k;
        part = AblationPart::kB;
        return true;
      }
      if (suffix == "r") {
        kind = k;
        part = AblationPart::kR;
        return true;
      }
      if (suffix == "d") {
        kind = k;
        part = AblationPart::kD;
        return true;
      }
      if (suffix == "params") {
        kind = k;
        part = AblationPart::kParams;
        return true;
      }
      return false;
    }
  }
  return false;
}

inline bool IsMoeSite(AblationKind kind) noexcept {
  return kind == AblationKind::kMlp || kind == AblationKind::kRouted || kind == AblationKind::kShexp ||
         kind == AblationKind::kPostMlp;
}

inline const char* SiteName(AblationKind kind) noexcept {
  switch (kind) {
    case AblationKind::kAttn: return "attn";
    case AblationKind::kAttnIn: return "attn_in";
    case AblationKind::kMlp: return "mlp";
    case AblationKind::kRouted: return "routed";
    case AblationKind::kShexp: return "shexp";
    case AblationKind::kPostAttn: return "post_attn";
    case AblationKind::kPostMlp: return "post_mlp";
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
// Supports linear Rank-1/Rank-2 pairs (crucible.ablate.1/.2/.3) and per-token detector-gated
// projection sites (crucible.ablate.4) in layer or visit index space.
inline AblationSet ParseAblationForGeometry(const std::vector<uint8_t>& bytes, const AblationGeometry& geom) {
  using ablation_detail::AblationPart;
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
  struct GatedPartData {
    std::vector<float> r;
    std::vector<float> d;
    std::vector<float> params;
  };
  // key: (index, kind) -> {a, b} for linear sites, or {r, d, params} for gated sites.
  std::map<std::pair<int, AblationKind>, std::array<PartData, 2>> found;
  std::map<std::pair<int, AblationKind>, GatedPartData> found_gated;
  std::string format;
  std::string index_space;
  std::string meta_visits;
  std::string meta_hidden;
  const int max_possible_index = std::max(geom.layers, geom.visits);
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
                meta_hidden = mv;
                int h = 0;
                if (ablation_detail::ParseStrictPositiveInt(mv, h) && h != geom.hidden) {
                  Reject("metadata hidden " + mv + " does not match model hidden " + std::to_string(geom.hidden));
                }
              } else if (mk == "family" && geom.family && *geom.family && !mv.empty() && mv != geom.family) {
                Reject("metadata family " + mv + " does not match model family " + std::string(geom.family));
              } else if (mk == "index_space") {
                index_space = mv;
              } else if (mk == "visits") {
                meta_visits = mv;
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
      int index = 0;
      AblationKind kind = AblationKind::kAttn;
      AblationPart part = AblationPart::kA;
      if (!ablation_detail::SplitKey(name, index, kind, part)) Reject("unexpected tensor " + name);
      if (index < 0 || index >= max_possible_index) Reject("layer/visit index out of range in " + name);
      const bool gated_part = ablation_detail::IsGatedPart(part);
      if (!gated_part && ablation_detail::IsPostConvSite(kind)) {
        Reject("site abl_" + std::string(ablation_detail::SiteName(kind)) +
               " requires format crucible.ablate.4");
      }
      if (!gated_part && !geom.allow_extended && kind != AblationKind::kAttn && kind != AblationKind::kMlp) {
        Reject("site abl_" + std::string(ablation_detail::SiteName(kind)) +
               " is not supported for this model family");
      }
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

      if (gated_part) {
        if (ablation_detail::IsPostConvSite(kind) && !geom.allow_post_conv) {
          Reject("site abl_" + std::string(ablation_detail::SiteName(kind)) +
                 " (post_attn/post_mlp) is not supported for this model family");
        }
        if (kind == AblationKind::kAttnIn || kind == AblationKind::kRouted || kind == AblationKind::kShexp) {
          Reject("gated ablation does not support extended site abl_" +
                 std::string(ablation_detail::SiteName(kind)));
        }
        const int64_t expected_len = (part == AblationPart::kParams) ? 4 : int64_t(geom.hidden);
        if (shape != std::vector<int64_t>{expected_len}) {
          Reject(name + " must have shape [" + std::to_string(expected_len) + "]");
        }
        if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0] ||
            uint64_t(offsets[1]) > payload_bytes ||
            uint64_t(offsets[1]) - uint64_t(offsets[0]) != uint64_t(expected_len) * 4) {
          Reject("data_offsets of " + name + " lie outside the payload or do not match the shape");
        }
        auto& gslot = found_gated[{index, kind}];
        std::vector<float>& dst = (part == AblationPart::kR) ? gslot.r
                                : (part == AblationPart::kD) ? gslot.d
                                                             : gslot.params;
        if (!dst.empty()) Reject("duplicate tensor " + name);
        dst.resize(size_t(expected_len));
        std::memcpy(dst.data(), payload + offsets[0], size_t(expected_len) * sizeof(float));
        for (const float v : dst)
          if (!std::isfinite(v)) Reject(name + " has a value that is not finite");
      } else {
        const int width = part == AblationPart::kA ? ablation_detail::SiteReadWidth(kind, geom) : geom.hidden;
        if (width <= 0) Reject("unsupported width for " + name);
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
        auto& slot = found[{index, kind}][part == AblationPart::kA ? 0 : 1];
        if (!slot.values.empty()) Reject("duplicate tensor " + name);
        slot.rank = rank;
        slot.values.resize(size_t(elems));
        std::memcpy(slot.values.data(), payload + offsets[0], size_t(elems) * sizeof(float));
        for (const float v : slot.values)
          if (!std::isfinite(v)) Reject(name + " has a value that is not finite");
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::runtime_error& e) {
    Reject(std::string("malformed header: ") + e.what());
  }

  // Validate format and index_space after scanning the entire header so JSON key order does not matter.
  const bool is_v4 = (format == "crucible.ablate.4");
  bool visit_indexed = false;
  if (!index_space.empty()) {
    if (index_space == "visit") {
      if (!is_v4) Reject("index_space visit requires format crucible.ablate.4");
      if (geom.visits <= 0) Reject("index_space visit is not supported for this model family");
      visit_indexed = true;
    } else if (index_space == "layer") {
      visit_indexed = false;
    } else {
      Reject("unsupported metadata index_space " + index_space);
    }
  }
  if (!meta_visits.empty()) {
    int v = 0;
    if (!ablation_detail::ParseStrictPositiveInt(meta_visits, v) || v != geom.visits) {
      Reject("metadata visits " + meta_visits + " does not match model visits " + std::to_string(geom.visits));
    }
  }
  if (is_v4) {
    if (!geom.allow_gated) Reject("format crucible.ablate.4 is not supported for this model family");
    if (!meta_hidden.empty()) {
      int h = 0;
      if (!ablation_detail::ParseStrictPositiveInt(meta_hidden, h) || h != geom.hidden) {
        Reject("metadata hidden " + meta_hidden + " does not match model hidden " + std::to_string(geom.hidden));
      }
    }
    if (!found.empty()) Reject("crucible.ablate.4 does not allow linear a/b tensors");
    if (found_gated.empty()) Reject("the file has no gated ablation vectors");
    const int index_limit = visit_indexed ? geom.visits : geom.layers;
    for (const auto& [key, g] : found_gated) {
      if (key.first < 0 || key.first >= index_limit) {
        Reject((visit_indexed ? "visit " : "layer ") + std::to_string(key.first) + " out of range");
      }
      const auto has = [&](AblationKind k) { return found_gated.count({key.first, k}) != 0; };
      if (key.second == AblationKind::kAttn && has(AblationKind::kPostAttn))
        Reject("index " + std::to_string(key.first) + " mixes abl_attn and abl_post_attn");
      if (key.second == AblationKind::kMlp && has(AblationKind::kPostMlp))
        Reject("index " + std::to_string(key.first) + " mixes abl_mlp and abl_post_mlp");
    }
    AblationSet set;
    set.format = std::move(format);
    set.visit_indexed = visit_indexed;
    for (auto& [key, g] : found_gated) {
      const std::string where = (visit_indexed ? "visit " : "layer ") + std::to_string(key.first) + " " +
                                ablation_detail::SiteName(key.second);
      if (g.r.empty()) Reject(where + " needs r");
      if (g.params.size() != 4) Reject(where + " needs params [weight, offset, threshold, clamp]");
      double rn = 0.0;
      for (int i = 0; i < geom.hidden; ++i) rn += double(g.r[size_t(i)]) * g.r[size_t(i)];
      if (std::fabs(std::sqrt(rn) - 1.0) > kAblationUnitTolerance) Reject(where + ": r is not a unit vector");
      const float weight = g.params[0];
      const float offset = g.params[1];
      const float threshold = g.params[2];
      const float clamp_flag = g.params[3];
      if (!(weight >= 0.0f && weight <= kAblationMaxWeight)) Reject(where + ": weight out of range [0, 16]");
      if (!(std::fabs(offset) <= kAblationMaxAbsOffset)) Reject(where + ": offset out of range");
      if (clamp_flag != 0.0f && clamp_flag != 1.0f) Reject(where + ": clamp flag must be 0 or 1");
      if (!g.d.empty()) {
        double dn = 0.0;
        for (int i = 0; i < geom.hidden; ++i) dn += double(g.d[size_t(i)]) * g.d[size_t(i)];
        if (!(dn > 0.0)) Reject(where + ": detector d must be non-zero");
        if (!(std::fabs(threshold) <= kAblationMaxAbsThreshold)) Reject(where + ": threshold out of range");
      } else if (threshold != 0.0f) {
        Reject(where + ": non-zero threshold requires a detector vector d");
      }
      GatedAblationSite site;
      site.index = key.first;
      site.mlp = ablation_detail::IsMoeSite(key.second);
      site.kind = key.second;
      site.r = std::move(g.r);
      site.d = std::move(g.d);
      site.weight = weight;
      site.offset = offset;
      site.threshold = threshold;
      site.clamp_positive = (clamp_flag == 1.0f);
      set.gated_sites.push_back(std::move(site));
    }
    return set;
  }

  if (!found_gated.empty()) Reject("gated r/d/params tensors require format crucible.ablate.4");
  if (found.empty()) Reject("the file has no ablation vectors");
  for (const auto& [key, ab] : found) {
    if (key.first < 0 || key.first >= geom.layers) {
      Reject("layer " + std::to_string(key.first) + " out of range");
    }
    // One pair on y and the extended sites of the same sublayer do not combine.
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
  struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) noexcept : fd(f) {}
    ~ScopedFd() {
      if (fd >= 0) ::close(fd);
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
  };
  ScopedFd file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
  if (file.fd < 0) {
    const int err = errno;
    if (err == ELOOP) throw std::invalid_argument("ablation file " + path + " must not be a symlink");
    throw std::invalid_argument("cannot open ablation file " + path + ": " + std::strerror(err));
  }
  struct stat st_buf {};
  if (::fstat(file.fd, &st_buf) != 0) {
    throw std::invalid_argument("cannot stat ablation file " + path + ": " + std::strerror(errno));
  }
  if (!S_ISREG(st_buf.st_mode)) {
    throw std::invalid_argument("ablation file " + path + " must be a regular file");
  }
  if (st_buf.st_size < 0 || static_cast<uint64_t>(st_buf.st_size) > kAblationMaxBytes) {
    throw std::invalid_argument("ablation file " + path + " is larger than 16 MiB");
  }
  const size_t total = static_cast<size_t>(st_buf.st_size);
  std::vector<uint8_t> bytes(total);
  size_t off = 0;
  while (off < total) {
    const ssize_t n = ::read(file.fd, bytes.data() + off, total - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::invalid_argument("cannot read ablation file " + path + ": " + std::strerror(errno));
    }
    if (n == 0) {
      throw std::invalid_argument("ablation file " + path + " truncated during read");
    }
    off += static_cast<size_t>(n);
  }
  uint8_t extra = 0;
  for (;;) {
    const ssize_t n = ::read(file.fd, &extra, 1);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) {
      throw std::invalid_argument("cannot read ablation file " + path + ": " + std::strerror(errno));
    }
    if (n > 0) {
      throw std::invalid_argument("ablation file " + path + " changed size during read");
    }
    break;
  }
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

// Exact bit-for-bit CPU FP32 reference matching AblateGatedInplaceKernel / AblateGatedResidualTapKernel:
//   if (weight == 0) return (0-ULP untouched)
//   if (d != nullptr && !(AblationDotRefDyn(y, d, hidden) > threshold)) return (0-ULP untouched)
//   proj = AblationDotRefDyn(y, r, hidden) - offset
//   if (clamp_positive && proj < 0) proj = 0
//   scale = weight * proj
//   if (scale == 0) return (0-ULP untouched)
//   y[i] = fmaf(-scale, r[i], y[i])
inline void AblateGatedInplaceRef(float* y, int hidden, const float* r, const float* d, float weight, float offset,
                                  float threshold, bool clamp_positive) noexcept {
  if (!y || !r || hidden <= 0 || weight == 0.0f) return;
  if (d != nullptr) {
    const float det_dot = AblationDotRefDyn(y, d, hidden);
    if (!(det_dot > threshold)) return;
  }
  float proj = AblationDotRefDyn(y, r, hidden) - offset;
  if (clamp_positive && proj < 0.0f) proj = 0.0f;
  const float scale = weight * proj;
  if (scale == 0.0f) return;
  for (int i = 0; i < hidden; ++i) y[i] = std::fmaf(-scale, r[i], y[i]);
}

// True FP64 CPU reference for per-token detector-gated projection with affine offset and optional clamp.
inline void AblateGatedRefFp64(const float* y_in, int hidden, const float* r, const float* d, float weight,
                               float offset, float threshold, bool clamp_positive, double* y_out) {
  for (int i = 0; i < hidden; ++i) y_out[i] = double(y_in[i]);
  if (!y_in || !r || hidden <= 0 || weight == 0.0f) return;
  if (d != nullptr) {
    double det_dot = 0.0;
    for (int i = 0; i < hidden; ++i) det_dot += double(y_in[i]) * double(d[i]);
    if (!(det_dot > double(threshold))) return;
  }
  double proj = 0.0;
  for (int i = 0; i < hidden; ++i) proj += double(y_in[i]) * double(r[i]);
  proj -= double(offset);
  if (clamp_positive && proj < 0.0) proj = 0.0;
  const double scale = double(weight) * proj;
  if (scale == 0.0) return;
  for (int i = 0; i < hidden; ++i) y_out[i] = double(y_in[i]) - scale * double(r[i]);
}

// Pure-host indexed ablation table for CPU reference forward passes (e.g. inkling2/cpu_forward.h).
// Supports both legacy physical-layer linear sites (crucible.ablate.1/.3) and layer- or visit-indexed
// gated sites (crucible.ablate.4) at pre-ShortConv and post-ShortConv residual positions.
struct HostFamilyAblation {
  struct LinearEntry {
    std::vector<float> packed;
    int rank = 0;
    bool Active() const noexcept { return rank > 0 && !packed.empty(); }
  };
  struct GatedEntry {
    std::vector<float> r;
    std::vector<float> d;
    float weight = 0.0f;
    float offset = 0.0f;
    float threshold = 0.0f;
    bool clamp_positive = true;
    bool Active() const noexcept { return !r.empty() && weight != 0.0f; }
  };

  int num_layers = 0;
  int num_visits = 0;
  int hidden = 0;
  bool visit_indexed = false;
  std::vector<LinearEntry> attn;
  std::vector<LinearEntry> mlp;
  std::vector<GatedEntry> gated_attn;
  std::vector<GatedEntry> gated_mlp;
  std::vector<GatedEntry> gated_post_attn;
  std::vector<GatedEntry> gated_post_mlp;

  int SiteIndex(int layer, int visit) const noexcept { return visit_indexed ? visit : layer; }
  int NumSlots() const noexcept { return visit_indexed ? num_visits : num_layers; }

  static HostFamilyAblation FromSet(const AblationSet& set, int layers, int hidden_dim, int visits = 0) {
    if (layers <= 0 || hidden_dim <= 0) {
      throw std::invalid_argument("HostFamilyAblation: invalid geometry");
    }
    if (set.visit_indexed && visits <= 0) {
      throw std::invalid_argument("HostFamilyAblation: visit-indexed sidecar requires visits > 0");
    }
    HostFamilyAblation out;
    out.num_layers = layers;
    out.num_visits = visits;
    out.hidden = hidden_dim;
    out.visit_indexed = set.visit_indexed;
    const size_t n_slots = static_cast<size_t>(out.NumSlots());
    out.attn.resize(n_slots);
    out.mlp.resize(n_slots);
    out.gated_attn.resize(n_slots);
    out.gated_mlp.resize(n_slots);
    out.gated_post_attn.resize(n_slots);
    out.gated_post_mlp.resize(n_slots);
    for (const AblationSite& site : set.sites) {
      if (site.kind != AblationKind::kAttn && site.kind != AblationKind::kMlp) {
        throw std::invalid_argument("HostFamilyAblation: only abl_attn and abl_mlp linear sites are supported");
      }
      if (site.layer < 0 || site.layer >= out.NumSlots()) {
        throw std::invalid_argument("HostFamilyAblation: linear site index out of range");
      }
      LinearEntry& dst = site.mlp ? out.mlp[size_t(site.layer)] : out.attn[size_t(site.layer)];
      dst.packed = PackAblationPair(site.a, site.b, site.rank, hidden_dim, hidden_dim);
      dst.rank = site.rank;
    }
    for (const GatedAblationSite& site : set.gated_sites) {
      if (site.index < 0 || site.index >= out.NumSlots()) {
        throw std::invalid_argument("HostFamilyAblation: gated site index out of range");
      }
      GatedEntry entry{site.r, site.d, site.weight, site.offset, site.threshold, site.clamp_positive};
      switch (site.kind) {
        case AblationKind::kAttn: out.gated_attn[size_t(site.index)] = std::move(entry); break;
        case AblationKind::kMlp: out.gated_mlp[size_t(site.index)] = std::move(entry); break;
        case AblationKind::kPostAttn: out.gated_post_attn[size_t(site.index)] = std::move(entry); break;
        case AblationKind::kPostMlp: out.gated_post_mlp[size_t(site.index)] = std::move(entry); break;
        default: throw std::invalid_argument("HostFamilyAblation: unsupported gated site kind");
      }
    }
    return out;
  }

  void ApplyAttn(int layer, int visit, float* y) const noexcept {
    const int idx = SiteIndex(layer, visit);
    if (idx < 0 || idx >= NumSlots()) return;
    if (attn[size_t(idx)].Active()) {
      AblateInplaceRef(y, hidden, attn[size_t(idx)].packed.data(), attn[size_t(idx)].rank);
    }
    const GatedEntry& g = gated_attn[size_t(idx)];
    if (g.Active()) {
      AblateGatedInplaceRef(y, hidden, g.r.data(), g.d.empty() ? nullptr : g.d.data(), g.weight, g.offset, g.threshold,
                            g.clamp_positive);
    }
  }

  void ApplyMlp(int layer, int visit, float* y) const noexcept {
    const int idx = SiteIndex(layer, visit);
    if (idx < 0 || idx >= NumSlots()) return;
    if (mlp[size_t(idx)].Active()) {
      AblateInplaceRef(y, hidden, mlp[size_t(idx)].packed.data(), mlp[size_t(idx)].rank);
    }
    const GatedEntry& g = gated_mlp[size_t(idx)];
    if (g.Active()) {
      AblateGatedInplaceRef(y, hidden, g.r.data(), g.d.empty() ? nullptr : g.d.data(), g.weight, g.offset, g.threshold,
                            g.clamp_positive);
    }
  }

  void ApplyPostAttn(int layer, int visit, float* y) const noexcept {
    const int idx = SiteIndex(layer, visit);
    if (idx < 0 || idx >= NumSlots()) return;
    const GatedEntry& g = gated_post_attn[size_t(idx)];
    if (g.Active()) {
      AblateGatedInplaceRef(y, hidden, g.r.data(), g.d.empty() ? nullptr : g.d.data(), g.weight, g.offset, g.threshold,
                            g.clamp_positive);
    }
  }

  void ApplyPostMlp(int layer, int visit, float* y) const noexcept {
    const int idx = SiteIndex(layer, visit);
    if (idx < 0 || idx >= NumSlots()) return;
    const GatedEntry& g = gated_post_mlp[size_t(idx)];
    if (g.Active()) {
      AblateGatedInplaceRef(y, hidden, g.r.data(), g.d.empty() ? nullptr : g.d.data(), g.weight, g.offset, g.threshold,
                            g.clamp_positive);
    }
  }
};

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
