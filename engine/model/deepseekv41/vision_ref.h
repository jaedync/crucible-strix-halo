// Pure-host C++20 reference implementation for DeepSeek-V4.1 vision tower, 3x3 aligner,
// image protocol validation, pixel file loading, and image-aware conversation-cache keys.
// Zero HIP dependency; matches deepseek-ai/DeepSeek-V4.1-Flash-1214 inference/{vision.py,image_processor.py,model.py}.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "../../runtime/pixel_staging.h"
#include "../../runtime/sha256.h"
#include "../../runtime/vision_token_cache.h"
#include "config.h"
#include "pack_reader.h"

namespace crucible::deepseekv41 {

inline constexpr int kDsv41MaxImages = 256;
inline constexpr size_t kDsv41MaxImagePath = 4096;
inline constexpr int64_t kDsv41MaxVisionPixels = 16777216;
// Image cache keys start at 2^30. Vocab token IDs stay well below 2^20, so text and image keys never overlap.
inline constexpr int kDsv41ImageKeyBase = 1 << 30;

// ---------------------------------------------------------------------------
// Image input protocol, digest verification, pixel loading, and cache keys
// ---------------------------------------------------------------------------

struct Dsv41ImageInput {
  int offset = 0;
  int height = 0;
  int width = 0;
  std::string digest;  // 64 lowercase hex chars: sha256(le32(height), le32(width), rgb_u8)
  std::string path;    // absolute path to private height * width * 3 RGB byte file

  int VitGridH(const DeepseekV41VisionGeometry& vg) const noexcept { return vg.VitGridH(height); }
  int VitGridW(const DeepseekV41VisionGeometry& vg) const noexcept { return vg.VitGridW(width); }
  int LlmGridH(const DeepseekV41VisionGeometry& vg) const noexcept { return vg.LlmGridH(height); }
  int LlmGridW(const DeepseekV41VisionGeometry& vg) const noexcept { return vg.LlmGridW(width); }
  int Tokens(const DeepseekV41VisionGeometry& vg) const noexcept { return vg.NumImageTokens(height, width); }
  int End(const DeepseekV41VisionGeometry& vg) const noexcept { return offset + Tokens(vg); }
  size_t Bytes() const noexcept { return static_cast<size_t>(height) * static_cast<size_t>(width) * 3u; }
};

// Compact image identity stored alongside prefix cache entries for exact full-256-bit prefix verification.
struct Dsv41CachedImageMeta {
  int offset = 0;
  int end = 0;
  int height = 0;
  int width = 0;
  std::string digest;

  bool operator==(const Dsv41CachedImageMeta&) const = default;
};

inline std::string LowercaseHex(std::string_view hex) {
  std::string out(hex.size(), '\0');
  for (size_t i = 0; i < hex.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(hex[i])));
  }
  return out;
}

inline bool IsHex64(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}

// Matches rust/crucible-server/src/vision/mod.rs::image_digest: sha256(le32(height) || le32(width) || rgb).
inline std::string ComputeDsv41ImageDigest(int height, int width, const uint8_t* rgb, size_t size) {
  uint8_t shape[8];
  for (int i = 0; i < 4; ++i) {
    shape[i] = static_cast<uint8_t>(static_cast<uint32_t>(height) >> (8 * i));
    shape[4 + i] = static_cast<uint8_t>(static_cast<uint32_t>(width) >> (8 * i));
  }
  crucible::Sha256 hash;
  hash.Update(shape, sizeof(shape));
  if (size > 0 && rgb != nullptr) hash.Update(rgb, size);
  return hash.HexDigest();
}

// Error messages omit filesystem paths so internal paths never leak to clients or logs.
// OpenBelowStaging confines reads to staging roots without following intermediate symlinks or blocking on FIFOs.
inline int OpenDsv41ImageFile(const Dsv41ImageInput& image) {
  struct stat info {};
  st::FdGuard file = crucible::OpenBelowStaging(image.path, &info);
  if (file.Get() < 0) throw std::runtime_error("deepseekv41 vision: an image file could not be opened");
  if (info.st_size < 0 || static_cast<size_t>(info.st_size) != image.Bytes()) {
    throw std::runtime_error("deepseekv41 vision: an image file is not a regular file of height * width * 3 bytes");
  }
  return file.Release();
}

inline void CheckDsv41ImageFile(const Dsv41ImageInput& image) { ::close(OpenDsv41ImageFile(image)); }

inline std::vector<uint8_t> ReadDsv41ImageFdAndVerify(int fd, const Dsv41ImageInput& image) {
  std::vector<uint8_t> rgb(image.Bytes());
  size_t at = 0;
  while (at < rgb.size()) {
    const ssize_t got = ::pread(fd, rgb.data() + at, rgb.size() - at, static_cast<off_t>(at));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    at += static_cast<size_t>(got);
  }
  if (at != rgb.size()) {
    throw std::runtime_error("deepseekv41 vision: an image file is shorter than height * width * 3 bytes");
  }
  if (ComputeDsv41ImageDigest(image.height, image.width, rgb.data(), rgb.size()) != LowercaseHex(image.digest)) {
    throw std::runtime_error("deepseekv41 vision: an image file does not match its digest");
  }
  return rgb;
}

inline std::vector<uint8_t> ReadDsv41ImagePixels(const Dsv41ImageInput& image) {
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  };
  const FdGuard guard{OpenDsv41ImageFile(image)};
  return ReadDsv41ImageFdAndVerify(guard.fd, image);
}

// Verified pixel buffer or pinned file descriptor staged during recoverable open() so bad digests,
// FIFOs, or unlink races never fail mid-prefill or poison the GPU session.
struct Dsv41StagedImage {
  std::vector<uint8_t> rgb;
  int fd = -1;
  bool verified = false;

  Dsv41StagedImage() = default;
  ~Dsv41StagedImage() { Reset(); }
  Dsv41StagedImage(const Dsv41StagedImage&) = delete;
  Dsv41StagedImage& operator=(const Dsv41StagedImage&) = delete;
  Dsv41StagedImage(Dsv41StagedImage&& o) noexcept : rgb(std::move(o.rgb)), fd(o.fd), verified(o.verified) {
    o.fd = -1;
    o.verified = false;
  }
  Dsv41StagedImage& operator=(Dsv41StagedImage&& o) noexcept {
    if (this != &o) {
      Reset();
      rgb = std::move(o.rgb);
      fd = o.fd;
      verified = o.verified;
      o.fd = -1;
      o.verified = false;
    }
    return *this;
  }
  void Reset() noexcept {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
    rgb.clear();
    rgb.shrink_to_fit();
    verified = false;
  }
};

inline constexpr size_t kDsv41StagedRgbBudgetBytes = size_t(64) << 20;

inline Dsv41StagedImage VerifyAndStageDsv41Image(const Dsv41ImageInput& image, bool keep_rgb) {
  Dsv41StagedImage out;
  out.fd = OpenDsv41ImageFile(image);
  std::vector<uint8_t> pixels = ReadDsv41ImageFdAndVerify(out.fd, image);
  out.verified = true;
  if (keep_rgb) {
    ::close(out.fd);
    out.fd = -1;
    out.rgb = std::move(pixels);
  }
  return out;
}

inline std::vector<uint8_t> ConsumeDsv41StagedImage(Dsv41StagedImage& staged, const Dsv41ImageInput& image) {
  if (!staged.rgb.empty()) {
    std::vector<uint8_t> pixels = std::move(staged.rgb);
    staged.Reset();
    return pixels;
  }
  if (staged.fd >= 0) {
    std::vector<uint8_t> pixels = ReadDsv41ImageFdAndVerify(staged.fd, image);
    staged.Reset();
    return pixels;
  }
  return ReadDsv41ImagePixels(image);
}

inline Dsv41ImageInput ParseDsv41Image(st::Scanner& scanner) {
  Dsv41ImageInput img;
  std::set<std::string> fields;
  scanner.Expect('{');
  while (!scanner.Peek('}')) {
    const std::string key = scanner.Str();
    if (!fields.insert(key).second) {
      throw std::runtime_error("deepseekv41 vision: duplicate image field \"" + key + "\"");
    }
    scanner.Expect(':');
    auto read_nonneg = [&]() -> int {
      const int64_t v = scanner.Int();
      if (v < 0 || v > (int64_t(1) << 30)) {
        throw std::runtime_error("deepseekv41 vision: image integer out of range");
      }
      return static_cast<int>(v);
    };
    if (key == "offset") img.offset = read_nonneg();
    else if (key == "height") img.height = read_nonneg();
    else if (key == "width") img.width = read_nonneg();
    else if (key == "digest") img.digest = LowercaseHex(scanner.Str());
    else if (key == "path") img.path = scanner.Str();
    else throw std::runtime_error("deepseekv41 vision: unknown image field \"" + key + "\"");
    scanner.Separator('}');
  }
  scanner.Expect('}');
  if (fields.size() != 5) {
    throw std::runtime_error("deepseekv41 vision: image requires offset, height, width, digest, and path");
  }
  return img;
}

inline std::vector<Dsv41ImageInput> ParseDsv41Images(st::Scanner& scanner) {
  std::vector<Dsv41ImageInput> images;
  scanner.Expect('[');
  while (!scanner.Peek(']')) {
    if (images.size() >= static_cast<size_t>(kDsv41MaxImages)) {
      throw std::runtime_error("deepseekv41 vision: a request can contain at most 256 images");
    }
    images.push_back(ParseDsv41Image(scanner));
    scanner.Separator(']');
  }
  scanner.Expect(']');
  return images;
}

// Fail-closed validation of all request image spans before mutating any session or cache state.
inline void CheckDsv41Images(std::span<const Dsv41ImageInput> images, std::span<const int> ids,
                             const DeepseekV41Config& cfg) {
  if (images.empty()) return;
  if (!cfg.has_vision || !cfg.vision.IsValid()) {
    throw std::runtime_error("deepseekv41 vision: checkpoint config has no valid vision_config");
  }
  if (images.size() > static_cast<size_t>(kDsv41MaxImages)) {
    throw std::runtime_error("deepseekv41 vision: a request can contain at most 256 images");
  }
  const DeepseekV41VisionGeometry& vg = cfg.vision;
  const int p = vg.patch_size;
  int prev_end = 0;
  for (const auto& img : images) {
    if (img.height <= 0 || img.width <= 0 || (img.height % p) != 0 || (img.width % p) != 0 ||
        static_cast<int64_t>(img.height) * static_cast<int64_t>(img.width) > kDsv41MaxVisionPixels) {
      throw std::runtime_error("deepseekv41 vision: image sides must be positive multiples of patch_size within pixel cap");
    }
    const int n_tok = img.Tokens(vg);
    if (n_tok <= 0 || n_tok > vg.max_image_tokens) {
      throw std::runtime_error("deepseekv41 vision: image token count exceeds vision_config.max_image_tokens");
    }
    if (img.path.empty() || img.path.front() != '/' || img.path.size() > kDsv41MaxImagePath ||
        img.path.find('\0') != std::string::npos) {
      throw std::runtime_error("deepseekv41 vision: image path must be absolute and at most 4096 bytes");
    }
    if (!crucible::SplitStagingPath(img.path)) {
      throw std::runtime_error("deepseekv41 vision: an image file could not be opened");
    }
    if (!IsHex64(img.digest)) {
      throw std::runtime_error("deepseekv41 vision: image digest must be 64 hex characters");
    }
    if (img.offset < prev_end || static_cast<int64_t>(img.offset) + static_cast<int64_t>(n_tok) >
                                     static_cast<int64_t>(ids.size())) {
      throw std::runtime_error("deepseekv41 vision: images must be ordered, disjoint, and inside the prompt");
    }
    const int end = img.offset + n_tok;
    for (int i = img.offset; i < end; ++i) {
      if (ids[static_cast<size_t>(i)] != cfg.geom.image_token_id) {
        throw std::runtime_error("deepseekv41 vision: every image span position must carry image_token_id");
      }
    }
    prev_end = end;
  }
}

// 30-bit content-dependent key per image token position (digest + height + width + position inside span).
inline int Dsv41ImageTokenKey(std::string_view digest, int height, int width, int token_idx) noexcept {
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](uint8_t byte) noexcept { h = (h ^ byte) * 1099511628211ull; };
  for (char c : digest) mix(static_cast<uint8_t>(std::tolower(static_cast<unsigned char>(c))));
  for (int s = 0; s < 32; s += 8) mix(static_cast<uint8_t>(static_cast<uint32_t>(height) >> s));
  for (int s = 0; s < 32; s += 8) mix(static_cast<uint8_t>(static_cast<uint32_t>(width) >> s));
  for (int s = 0; s < 32; s += 8) mix(static_cast<uint8_t>(static_cast<uint32_t>(token_idx) >> s));
  h ^= h >> 29;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 32;
  return kDsv41ImageKeyBase + static_cast<int>(h & ((1u << 30) - 1u));
}

// Image-aware conversation cache key: text tokens keep their raw IDs; image-span positions carry content-hashed keys.
inline std::vector<int> BuildDsv41CacheKey(std::span<const int> ids, std::span<const Dsv41ImageInput> images,
                                           const DeepseekV41VisionGeometry& vg) {
  std::vector<int> key(ids.begin(), ids.end());
  if (images.empty() || !vg.IsValid()) return key;
  for (const auto& img : images) {
    const int n_tok = img.Tokens(vg);
    for (int k = 0; k < n_tok && static_cast<size_t>(img.offset + k) < key.size(); ++k) {
      key[static_cast<size_t>(img.offset + k)] = Dsv41ImageTokenKey(img.digest, img.height, img.width, k);
    }
  }
  return key;
}

inline std::vector<Dsv41CachedImageMeta> ExtractDsv41CachedImageMeta(std::span<const Dsv41ImageInput> images,
                                                                     const DeepseekV41VisionGeometry& vg,
                                                                     size_t prefix_len) {
  std::vector<Dsv41CachedImageMeta> out;
  if (images.empty() || !vg.IsValid()) return out;
  for (const auto& img : images) {
    if (static_cast<size_t>(img.offset) >= prefix_len) break;
    out.push_back({img.offset, img.End(vg), img.height, img.width, LowercaseHex(img.digest)});
  }
  return out;
}

// Allocation-free case-insensitive ASCII digest match so Dsv41ImagesPrefixMatch is strictly noexcept.
inline bool AsciiEqualIgnoreCase(const std::string& a, const std::string& b) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    unsigned char ca = static_cast<unsigned char>(a[i]);
    unsigned char cb = static_cast<unsigned char>(b[i]);
    if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
    if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
    if (ca != cb) return false;
  }
  return true;
}

// Full 256-bit digest + geometry verification for every image overlapping [0, prefix_len).
// Prevents any 30-bit hash collision from producing a false prefix cache hit.
inline bool Dsv41ImagesPrefixMatch(std::span<const Dsv41CachedImageMeta> saved,
                                   std::span<const Dsv41ImageInput> req_images, const DeepseekV41VisionGeometry& vg,
                                   size_t prefix_len) noexcept {
  size_t ri = 0;
  for (const auto& s : saved) {
    if (static_cast<size_t>(s.offset) >= prefix_len) break;
    if (ri >= req_images.size()) return false;
    const auto& r = req_images[ri++];
    if (r.offset != s.offset || r.height != s.height || r.width != s.width || r.End(vg) != s.end ||
        !AsciiEqualIgnoreCase(r.digest, s.digest)) {
      return false;
    }
  }
  // Ensure the new request has no additional image starting strictly before prefix_len.
  if (ri < req_images.size() && static_cast<size_t>(req_images[ri].offset) < prefix_len) {
    return false;
  }
  return true;
}

// Indices of images whose spans reach past `cached_tokens` and therefore still require encoding.
inline std::vector<size_t> Dsv41ImagesToEncode(std::span<const Dsv41ImageInput> images,
                                               const DeepseekV41VisionGeometry& vg, size_t cached_tokens) {
  std::vector<size_t> out;
  for (size_t i = 0; i < images.size(); ++i) {
    if (static_cast<size_t>(images[i].End(vg)) > cached_tokens) out.push_back(i);
  }
  return out;
}

// Per-chunk image_mask (1 inside an image span, 0 for text). Returns empty vector if no image overlaps the chunk.
inline std::vector<uint8_t> BuildDsv41ChunkImageMask(std::span<const Dsv41ImageInput> images,
                                                     const DeepseekV41VisionGeometry& vg, size_t chunk_off,
                                                     size_t chunk_len) {
  if (images.empty() || chunk_len == 0 || !vg.IsValid()) return {};
  const size_t chunk_end = chunk_off + chunk_len;
  bool any = false;
  for (const auto& img : images) {
    const size_t s = static_cast<size_t>(img.offset);
    const size_t e = static_cast<size_t>(img.End(vg));
    if (s < chunk_end && e > chunk_off) {
      any = true;
      break;
    }
  }
  if (!any) return {};
  std::vector<uint8_t> mask(chunk_len, 0u);
  for (const auto& img : images) {
    const size_t s = std::max(chunk_off, static_cast<size_t>(img.offset));
    const size_t e = std::min(chunk_end, static_cast<size_t>(img.End(vg)));
    for (size_t p = s; p < e; ++p) mask[p - chunk_off] = 1u;
  }
  return mask;
}

// ---------------------------------------------------------------------------
// Pure-host ViT + 3x3 Aligner reference math (matches inference/vision.py)
// ---------------------------------------------------------------------------

namespace vision_detail {

inline float VisRoundBf16(float x) noexcept {
  return crucible::exl3_host::Bf16BitsToF32(crucible::exl3_host::F32ToBf16Bits(x));
}

inline void VisRmsNorm(const float* x, const float* w, int dim, float eps, bool round_bf16, float* out) noexcept {
  double sum_sq = 0.0;
  for (int i = 0; i < dim; ++i) sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float rstd = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
  for (int i = 0; i < dim; ++i) {
    const float v = x[i] * rstd * w[i];
    out[i] = round_bf16 ? VisRoundBf16(v) : v;
  }
}

inline void VisLinearBiasRow(const HostLinear& lin, const std::vector<float>* bias, const float* x, bool round_bf16,
                             float* y) {
  lin.ApplyRow(x, y, /*round_out_bf16=*/false);
  if (bias != nullptr && !bias->empty()) {
    for (int o = 0; o < lin.out_dim; ++o) y[o] += (*bias)[static_cast<size_t>(o)];
  }
  if (round_bf16) {
    for (int o = 0; o < lin.out_dim; ++o) y[o] = VisRoundBf16(y[o]);
  }
}

inline float VisGeluExact(float x) noexcept {
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  const double xd = static_cast<double>(x);
  return static_cast<float>(0.5 * xd * (1.0 + std::erf(xd * kInvSqrt2)));
}

inline float VisSilu(float x) noexcept { return x / (1.0f + std::exp(-x)); }

}  // namespace vision_detail

// Normalizes uint8 RGB [H, W, 3] via (u / 255 - 0.5) / 0.5 and extracts [n_vit_h * n_vit_w, 3 * p * p] patches
// in row-major patch order and channel-major (c, ph, pw) order (matching inference/image_processor.py:126-128).
inline std::vector<float> NormalizeAndExtractPatchesHost(const uint8_t* rgb_hwc, int height, int width, int patch_size,
                                                         bool round_bf16 = true) {
  if (rgb_hwc == nullptr || height <= 0 || width <= 0 || patch_size <= 0 || (height % patch_size) != 0 ||
      (width % patch_size) != 0) {
    throw std::invalid_argument("deepseekv41 vision: invalid image dimensions for patch extraction");
  }
  const int n_h = height / patch_size;
  const int n_w = width / patch_size;
  const int pdim = 3 * patch_size * patch_size;
  std::vector<float> out(static_cast<size_t>(n_h) * static_cast<size_t>(n_w) * static_cast<size_t>(pdim));
  for (int gh = 0; gh < n_h; ++gh) {
    for (int gw = 0; gw < n_w; ++gw) {
      float* dst = out.data() + static_cast<size_t>(gh * n_w + gw) * static_cast<size_t>(pdim);
      int k = 0;
      for (int c = 0; c < 3; ++c) {
        for (int ph = 0; ph < patch_size; ++ph) {
          const int y = gh * patch_size + ph;
          for (int pw = 0; pw < patch_size; ++pw) {
            const int x = gw * patch_size + pw;
            const uint8_t u = rgb_hwc[(static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) *
                                          3u +
                                      static_cast<size_t>(c)];
            const float norm = (static_cast<float>(u) / 255.0f - 0.5f) / 0.5f;
            dst[k++] = round_bf16 ? vision_detail::VisRoundBf16(norm) : norm;
          }
        }
      }
    }
  }
  return out;
}

// 2D axial split-half RoPE matching inference/vision.py:8-21, 92:
//   rope_dim = head_dim / 2, quarter = head_dim / 4
//   inv_freq[k] = 1 / theta^(2k / rope_dim)
//   freqs = [h_pos * inv_freq, w_pos * inv_freq] (length head_dim / 2)
//   (x1, x2) = split_half(vec) -> (x1*cos - x2*sin, x2*cos + x1*sin).
inline void ApplyDsv41Vision2DRope(float* vec, int head_dim, int h_pos, int w_pos, float theta = 10000.0f,
                                   bool round_bf16 = true) {
  if (head_dim <= 0 || (head_dim % 4) != 0) {
    throw std::invalid_argument("deepseekv41 vision: head_dim must be a positive multiple of 4 for 2D RoPE");
  }
  const int half = head_dim / 2;
  const int quarter = head_dim / 4;
  for (int k = 0; k < quarter; ++k) {
    const double inv_freq = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * k) / static_cast<double>(half));
    const double ah = static_cast<double>(h_pos) * inv_freq;
    const double ch = std::cos(ah);
    const double sh = std::sin(ah);
    const double xh0 = static_cast<double>(vec[k]);
    const double xh1 = static_cast<double>(vec[k + half]);
    const float rh0 = static_cast<float>(xh0 * ch - xh1 * sh);
    const float rh1 = static_cast<float>(xh1 * ch + xh0 * sh);
    vec[k] = round_bf16 ? vision_detail::VisRoundBf16(rh0) : rh0;
    vec[k + half] = round_bf16 ? vision_detail::VisRoundBf16(rh1) : rh1;

    const double aw = static_cast<double>(w_pos) * inv_freq;
    const double cw = std::cos(aw);
    const double sw = std::sin(aw);
    const double xw0 = static_cast<double>(vec[quarter + k]);
    const double xw1 = static_cast<double>(vec[quarter + k + half]);
    const float rw0 = static_cast<float>(xw0 * cw - xw1 * sw);
    const float rw1 = static_cast<float>(xw1 * cw + xw0 * sw);
    vec[quarter + k] = round_bf16 ? vision_detail::VisRoundBf16(rw0) : rw0;
    vec[quarter + k + half] = round_bf16 ? vision_detail::VisRoundBf16(rw1) : rw1;
  }
}

// The full block and the large-grid parity test use the same FP64 oracle. Each query sees every key.
inline void Dsv41VisionAttentionRowHost(const float* query, const float* k, const float* v, int n, int heads, int dim,
                                       bool round_bf16, double* scores, float* out) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
  const size_t stride = static_cast<size_t>(heads) * dim;
  for (int h = 0; h < heads; ++h) {
    const float* qh = query + h * dim;
    double max_s = -std::numeric_limits<double>::infinity();
    for (int s = 0; s < n; ++s) {
      const float* kh = k + s * stride + h * dim;
      double dot = 0.0;
      for (int d = 0; d < dim; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kh[d]);
      scores[s] = dot * scale;
      if (scores[s] > max_s) max_s = scores[s];
    }
    double sum_e = 0.0;
    for (int s = 0; s < n; ++s) {
      scores[s] = std::exp(scores[s] - max_s);
      sum_e += scores[s];
    }
    const double inv_e = 1.0 / sum_e;
    for (int d = 0; d < dim; ++d) {
      double acc = 0.0;
      for (int s = 0; s < n; ++s) acc += (scores[s] * inv_e) * static_cast<double>(v[s * stride + h * dim + d]);
      const float value = static_cast<float>(acc);
      out[h * dim + d] = round_bf16 ? vision_detail::VisRoundBf16(value) : value;
    }
  }
}

// Single ViT block: RMSNorm(1e-6) -> QKV(+bias) -> 2D RoPE -> full bidirectional SDPA -> wo(+bias) -> res ->
// RMSNorm(1e-6) -> unclamped SwiGLU MLP (no bias) -> res.
inline void RunDsv41VisionBlockHost(const DeepseekV41VisionGeometry& vg, const HostVisionBlock& blk, int n_vit_h,
                                    int n_vit_w, float* x_nxh, bool round_bf16 = true) {
  const int N = n_vit_h * n_vit_w;
  const int H = vg.hidden_size;
  const int I = vg.intermediate_size;
  const int nh = vg.num_attention_heads;
  const int hd = vg.HeadDim();

  std::vector<float> q(static_cast<size_t>(N) * static_cast<size_t>(H));
  std::vector<float> k(static_cast<size_t>(N) * static_cast<size_t>(H));
  std::vector<float> v(static_cast<size_t>(N) * static_cast<size_t>(H));
  std::vector<float> norm_buf(static_cast<size_t>(H));
  std::vector<float> qkv_buf(static_cast<size_t>(3 * H));

  for (int t = 0; t < N; ++t) {
    const int gh = t / n_vit_w;
    const int gw = t % n_vit_w;
    vision_detail::VisRmsNorm(x_nxh + static_cast<size_t>(t) * static_cast<size_t>(H), blk.norm1.data(), H,
                              vg.rms_norm_eps, round_bf16, norm_buf.data());
    float* qt = q.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
    float* kt = k.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
    float* vt = v.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
    if (!blk.split_qkv) {
      vision_detail::VisLinearBiasRow(blk.wqkv, &blk.wqkv_bias, norm_buf.data(), round_bf16, qkv_buf.data());
      std::memcpy(qt, qkv_buf.data(), static_cast<size_t>(H) * sizeof(float));
      std::memcpy(kt, qkv_buf.data() + static_cast<size_t>(H), static_cast<size_t>(H) * sizeof(float));
      std::memcpy(vt, qkv_buf.data() + static_cast<size_t>(2 * H), static_cast<size_t>(H) * sizeof(float));
    } else {
      vision_detail::VisLinearBiasRow(blk.q_proj, &blk.q_bias, norm_buf.data(), round_bf16, qt);
      vision_detail::VisLinearBiasRow(blk.k_proj, &blk.k_bias, norm_buf.data(), round_bf16, kt);
      vision_detail::VisLinearBiasRow(blk.v_proj, &blk.v_bias, norm_buf.data(), round_bf16, vt);
    }
    for (int h = 0; h < nh; ++h) {
      ApplyDsv41Vision2DRope(qt + static_cast<size_t>(h * hd), hd, gh, gw, vg.rope_theta, round_bf16);
      ApplyDsv41Vision2DRope(kt + static_cast<size_t>(h * hd), hd, gh, gw, vg.rope_theta, round_bf16);
    }
  }

  std::vector<float> attn_out(static_cast<size_t>(N) * static_cast<size_t>(H), 0.0f);
  std::vector<double> scores(static_cast<size_t>(N));
  for (int t = 0; t < N; ++t) {
    const size_t offset = static_cast<size_t>(t) * H;
    Dsv41VisionAttentionRowHost(q.data() + offset, k.data(), v.data(), N, nh, hd, round_bf16, scores.data(),
                                attn_out.data() + offset);
  }

  std::vector<float> proj_buf(static_cast<size_t>(H));
  std::vector<float> gu_buf(static_cast<size_t>(2 * I));
  std::vector<float> mid_buf(static_cast<size_t>(I));
  for (int t = 0; t < N; ++t) {
    float* xt = x_nxh + static_cast<size_t>(t) * static_cast<size_t>(H);
    vision_detail::VisLinearBiasRow(blk.wo, &blk.wo_bias, attn_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H),
                                    round_bf16, proj_buf.data());
    for (int i = 0; i < H; ++i) {
      const float sum = xt[i] + proj_buf[static_cast<size_t>(i)];
      xt[i] = round_bf16 ? vision_detail::VisRoundBf16(sum) : sum;
    }

    vision_detail::VisRmsNorm(xt, blk.norm2.data(), H, vg.rms_norm_eps, round_bf16, norm_buf.data());
    if (!blk.split_mlp) {
      vision_detail::VisLinearBiasRow(blk.mlp_w1, nullptr, norm_buf.data(), round_bf16, gu_buf.data());
    } else {
      vision_detail::VisLinearBiasRow(blk.gate_proj, nullptr, norm_buf.data(), round_bf16, gu_buf.data());
      vision_detail::VisLinearBiasRow(blk.up_proj, nullptr, norm_buf.data(), round_bf16,
                                      gu_buf.data() + static_cast<size_t>(I));
    }
    for (int i = 0; i < I; ++i) {
      const float g = gu_buf[static_cast<size_t>(i)];
      const float u = gu_buf[static_cast<size_t>(I + i)];
      const float act = vision_detail::VisSilu(g) * u;  // unclamped SwiGLU (vision.py:71)
      mid_buf[static_cast<size_t>(i)] = round_bf16 ? vision_detail::VisRoundBf16(act) : act;
    }
    vision_detail::VisLinearBiasRow(blk.mlp_w2, nullptr, mid_buf.data(), round_bf16, proj_buf.data());
    for (int i = 0; i < H; ++i) {
      const float sum = xt[i] + proj_buf[static_cast<size_t>(i)];
      xt[i] = round_bf16 ? vision_detail::VisRoundBf16(sum) : sum;
    }
  }
}

// Final ViT RMSNorm + zero-padded r x r channel-major unfold + 2-layer GELU Aligner -> [n_llm_h * n_llm_w, text_hidden].
inline std::vector<float> RunDsv41AlignerHost(const DeepseekV41HostVisionWeights& w, const float* vit_x_nxh,
                                              int n_vit_h, int n_vit_w, bool round_bf16 = true) {
  const DeepseekV41VisionGeometry& vg = w.vg;
  const int r = vg.downsample_ratio;
  const int H = vg.hidden_size;
  const int D = w.text_hidden_size;
  const int N = n_vit_h * n_vit_w;
  const int n_llm_h = (n_vit_h + r - 1) / r;
  const int n_llm_w = (n_vit_w + r - 1) / r;
  const int n_llm = n_llm_h * n_llm_w;
  const int in_dim = vg.AlignerInDim();

  std::vector<float> normed(static_cast<size_t>(N) * static_cast<size_t>(H));
  for (int t = 0; t < N; ++t) {
    vision_detail::VisRmsNorm(vit_x_nxh + static_cast<size_t>(t) * static_cast<size_t>(H), w.final_norm.data(), H,
                              vg.rms_norm_eps, round_bf16, normed.data() + static_cast<size_t>(t) * static_cast<size_t>(H));
  }

  std::vector<float> out(static_cast<size_t>(n_llm) * static_cast<size_t>(D));
  std::vector<float> unfolded(static_cast<size_t>(in_dim));
  std::vector<float> mid(static_cast<size_t>(D));

  for (int bh = 0; bh < n_llm_h; ++bh) {
    for (int bw = 0; bw < n_llm_w; ++bw) {
      // Channel-major [d, dh, dw] matching F.unfold(x.permute(2, 0, 1).pad(...), r, stride=r) (vision.py:116-118).
      for (int d = 0; d < H; ++d) {
        for (int dh = 0; dh < r; ++dh) {
          const int y = bh * r + dh;
          for (int dw = 0; dw < r; ++dw) {
            const int x = bw * r + dw;
            const size_t dst_idx = (static_cast<size_t>(d) * static_cast<size_t>(r) + static_cast<size_t>(dh)) *
                                       static_cast<size_t>(r) +
                                   static_cast<size_t>(dw);
            if (y < n_vit_h && x < n_vit_w) {
              unfolded[dst_idx] = normed[static_cast<size_t>(y * n_vit_w + x) * static_cast<size_t>(H) + static_cast<size_t>(d)];
            } else {
              unfolded[dst_idx] = 0.0f;
            }
          }
        }
      }
      vision_detail::VisLinearBiasRow(w.aligner_w1, &w.aligner_b1, unfolded.data(), round_bf16, mid.data());
      for (int i = 0; i < D; ++i) {
        const float g = vision_detail::VisGeluExact(mid[static_cast<size_t>(i)]);
        mid[static_cast<size_t>(i)] = round_bf16 ? vision_detail::VisRoundBf16(g) : g;
      }
      float* dst = out.data() + static_cast<size_t>(bh * n_llm_w + bw) * static_cast<size_t>(D);
      vision_detail::VisLinearBiasRow(w.aligner_w2, &w.aligner_b2, mid.data(), round_bf16, dst);
    }
  }
  return out;
}

// Runs ViT + Aligner from pre-extracted patches [n_vit_h * n_vit_w, 3*P*P] -> aligner features [n_llm_h * n_llm_w, text_hidden].
inline std::vector<float> EncodeDsv41PatchesHost(const DeepseekV41HostVisionWeights& w, const float* patches,
                                                 int n_vit_h, int n_vit_w, bool round_bf16 = true) {
  if (!w.loaded || !w.vg.IsValid()) {
    throw std::runtime_error("deepseekv41 vision: host vision weights are not loaded");
  }
  if (n_vit_h <= 0 || n_vit_w <= 0) {
    throw std::invalid_argument("deepseekv41 vision: non-positive ViT grid");
  }
  const DeepseekV41VisionGeometry& vg = w.vg;
  const int N = n_vit_h * n_vit_w;
  const int H = vg.hidden_size;
  const int pdim = vg.PatchDim();

  std::vector<float> x(static_cast<size_t>(N) * static_cast<size_t>(H));
  for (int t = 0; t < N; ++t) {
    const float* pt = patches + static_cast<size_t>(t) * static_cast<size_t>(pdim);
    float* dst = x.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
    for (int o = 0; o < H; ++o) {
      const float* wrow = w.patch_embed_w.data() + static_cast<size_t>(o) * static_cast<size_t>(pdim);
      double acc = static_cast<double>(w.patch_embed_b[static_cast<size_t>(o)]);
      for (int k = 0; k < pdim; ++k) acc += static_cast<double>(wrow[k]) * static_cast<double>(pt[k]);
      dst[o] = round_bf16 ? vision_detail::VisRoundBf16(static_cast<float>(acc)) : static_cast<float>(acc);
    }
  }
  for (int l = 0; l < vg.num_hidden_layers; ++l) {
    RunDsv41VisionBlockHost(vg, w.blocks[static_cast<size_t>(l)], n_vit_h, n_vit_w, x.data(), round_bf16);
  }
  return RunDsv41AlignerHost(w, x.data(), n_vit_h, n_vit_w, round_bf16);
}

// Encodes one RGB image [H, W, 3] into its complete LLM token span embedding table:
//   [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
// Shape: [span_len * text_hidden_size].
inline std::vector<float> BuildDsv41ImageSpanEmbedsHost(const DeepseekV41HostVisionWeights& w, const uint8_t* rgb_hwc,
                                                        int height, int width, bool round_bf16 = true) {
  const DeepseekV41VisionGeometry& vg = w.vg;
  const std::vector<float> patches = NormalizeAndExtractPatchesHost(rgb_hwc, height, width, vg.patch_size, round_bf16);
  const int n_vit_h = vg.VitGridH(height);
  const int n_vit_w = vg.VitGridW(width);
  const int n_llm_h = vg.LlmGridH(height);
  const int n_llm_w = vg.LlmGridW(width);
  const int D = w.text_hidden_size;
  const std::vector<float> aligned = EncodeDsv41PatchesHost(w, patches.data(), n_vit_h, n_vit_w, round_bf16);

  const int span_len = n_llm_h * (n_llm_w + 1) + 2;
  std::vector<float> span(static_cast<size_t>(span_len) * static_cast<size_t>(D));
  auto copy_row = [&](int row_idx, const float* src) {
    float* dst = span.data() + static_cast<size_t>(row_idx) * static_cast<size_t>(D);
    for (int d = 0; d < D; ++d) dst[d] = round_bf16 ? vision_detail::VisRoundBf16(src[d]) : src[d];
  };

  int cursor = 0;
  copy_row(cursor++, w.image_start.data());
  for (int r = 0; r < n_llm_h; ++r) {
    for (int c = 0; c < n_llm_w; ++c) {
      copy_row(cursor++, aligned.data() + static_cast<size_t>(r * n_llm_w + c) * static_cast<size_t>(D));
    }
    copy_row(cursor++, w.image_newline.data());
  }
  copy_row(cursor++, w.image_end.data());
  return span;
}

using Dsv41EncodedImageSpan = VisionTokenSpan;

inline void EncodeDsv41ChunkImages(auto& sl, const DeepseekV41Config& cfg, size_t start, size_t end,
                                   VisionTokenCache& cache, std::string_view pack, bool exact, uint64_t& calls,
                                   auto encode) {
  for (size_t i = 0; i < sl.images.size(); ++i) {
    const auto& img = sl.images[i];
    const int stop = img.End(cfg.vision);
    if (size_t(img.offset) >= end || size_t(stop) <= start || sl.encoded_image_flags[i]) continue;
    const auto rgb = i < sl.staged_images.size() ? ConsumeDsv41StagedImage(sl.staged_images[i], img)
                                                 : ReadDsv41ImagePixels(img);
    const auto key = VisionTokenKey::FromRgb(pack, exact ? "dsv41:align3-v1:exact" : "dsv41:align3-v1",
                                             img.height, img.width, rgb, sl.req.tenant);
    BindVisionSpan(cache, key, sl.req.cache_control, sl.images, sl.encoded_spans, i, stop, cfg.geom.hidden_size, [&] {
      auto rows = encode(img, rgb.data());
      ++calls;
      return rows;
    });
    sl.encoded_image_flags[i] = 1u;
  }
}

// Slices encoded image spans into local chunk row overrides for [chunk_off, chunk_off + chunk_len).
inline void CollectDsv41ChunkOverrides(std::span<const Dsv41EncodedImageSpan> spans, size_t chunk_off, size_t chunk_len,
                                       int hidden_size, std::vector<int>& out_rows, std::vector<float>& out_embeds) {
  out_rows.clear();
  out_embeds.clear();
  if (spans.empty() || chunk_len == 0) return;
  const size_t chunk_end = chunk_off + chunk_len;
  for (const auto& sp : spans) {
    const size_t s = std::max(chunk_off, static_cast<size_t>(sp.offset));
    const size_t e = std::min(chunk_end, static_cast<size_t>(sp.end));
    if (s >= e) continue;
    if (!sp.rows || hidden_size <= 0) throw std::invalid_argument("invalid DeepSeek vision rows");
    sp.rows->AppendTo(out_embeds, (s - size_t(sp.offset)) * size_t(hidden_size), (e - s) * size_t(hidden_size));
    for (size_t pos = s; pos < e; ++pos) out_rows.push_back(static_cast<int>(pos - chunk_off));
  }
}

}  // namespace crucible::deepseekv41
