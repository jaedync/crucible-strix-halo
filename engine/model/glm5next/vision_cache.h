// Pure-host image input validation, pixel staging, and content-digest image-aware prefix-cache helpers
// for GLM-5.3-Flash (glm5_next). Zero HIP dependency.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../exl3/safetensors.h"
#include "../../runtime/pixel_staging.h"
#include "../../runtime/sha256.h"
#include "../../runtime/vision_token_cache.h"
#include "arena_plan.h"
#include "config.h"
#include "geometry.h"

namespace crucible::glm5next {

inline constexpr int kGlm5NextMaxImages = 256;
inline constexpr size_t kGlm5NextMaxImagePath = 4096;
inline constexpr size_t kGlm5NextStagedRgbBudgetBytes = size_t(64) << 20;

// ---------------------------------------------------------------------------
// Hex digest helpers (noexcept, allocation-free comparison)
// ---------------------------------------------------------------------------

inline bool IsValidGlm5NextHex64(std::string_view sv) noexcept {
  if (sv.size() != 64u) return false;
  for (unsigned char c : sv) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!hex) return false;
  }
  return true;
}

inline std::string LowercaseGlm5NextHex(std::string_view hex) {
  std::string out(hex.size(), '\0');
  for (size_t i = 0; i < hex.size(); ++i) {
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(hex[i])));
  }
  return out;
}

inline bool AsciiEqualIgnoreCase(std::string_view a, std::string_view b) noexcept {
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

// ---------------------------------------------------------------------------
// Image descriptors, SHA-256 content digest, and safe pixel staging
// ---------------------------------------------------------------------------

struct Glm5NextImageInput {
  int offset = 0;
  int height = 0;
  int width = 0;
  std::string digest;  // 64 hex chars: sha256(le32(height), le32(width), rgb_u8)
  std::string path;    // absolute path to height * width * 3 RGB uint8 file

  int Tokens(const Glm5NextVisionGeometry& vg) const noexcept {
    const int unit = vg.patch_size * vg.spatial_merge_size;
    if (unit <= 0 || height < unit || width < unit || (height % unit) != 0 || (width % unit) != 0) return 0;
    const int64_t pixels = int64_t(height) * int64_t(width);
    if (pixels <= 0 || pixels > int64_t(kGlm5NextMaxImagePixels)) return 0;
    const int64_t tok = int64_t(height / unit) * int64_t(width / unit);
    if (tok <= 0 || tok > int64_t(std::numeric_limits<int>::max())) return 0;
    return static_cast<int>(tok);
  }

  int End(const Glm5NextVisionGeometry& vg) const noexcept {
    const int tok = Tokens(vg);
    if (offset < 0 || tok <= 0) return offset;
    const int64_t end = int64_t(offset) + int64_t(tok);
    if (end > int64_t(std::numeric_limits<int>::max())) return std::numeric_limits<int>::max();
    return static_cast<int>(end);
  }

  size_t Bytes() const noexcept {
    if (height <= 0 || width <= 0) return 0;
    return size_t(height) * size_t(width) * 3u;
  }
};

// Compact image identity stored alongside prefix cache entries and slot cuts for full 256-bit verification.
struct Glm5NextCachedImageMeta {
  int offset = 0;
  int end = 0;
  int height = 0;
  int width = 0;
  std::string digest;  // normalized 64 lowercase hex chars

  bool operator==(const Glm5NextCachedImageMeta&) const = default;
};

using Glm5NextEncodedImageSpan = VisionTokenSpan;

inline std::string Glm5NextImageDigest(int height, int width, const uint8_t* rgb, size_t size) {
  uint8_t shape[8];
  for (int i = 0; i < 4; ++i) {
    shape[i] = uint8_t(uint32_t(height) >> (8 * i));
    shape[4 + i] = uint8_t(uint32_t(width) >> (8 * i));
  }
  crucible::Sha256 hash;
  hash.Update(shape, sizeof(shape));
  if (size > 0 && rgb != nullptr) hash.Update(rgb, size);
  return hash.HexDigest();
}

// Error messages omit paths so host paths never leak into client errors or logs.
// OpenBelowStaging confines reads to staging roots without following intermediate symlinks or blocking on FIFOs.
inline int OpenGlm5NextImageFile(const Glm5NextImageInput& img) {
  struct stat info {};
  st::FdGuard file = crucible::OpenBelowStaging(img.path, &info);
  if (file.Get() < 0) throw std::runtime_error("glm5next serve: an image file could not be opened");
  if (info.st_size < 0 || size_t(info.st_size) != img.Bytes()) {
    throw std::runtime_error("glm5next serve: an image file is not a regular file of height * width * 3 bytes");
  }
  return file.Release();
}

inline void CheckGlm5NextImageFile(const Glm5NextImageInput& img) { ::close(OpenGlm5NextImageFile(img)); }

inline std::vector<uint8_t> ReadGlm5NextImageFdAndVerify(int fd, const Glm5NextImageInput& img) {
  if (!IsValidGlm5NextHex64(img.digest)) {
    throw std::runtime_error("glm5next serve: image digest must be 64 hex characters");
  }
  std::vector<uint8_t> rgb(img.Bytes());
  size_t at = 0;
  while (at < rgb.size()) {
    const ssize_t got = ::pread(fd, rgb.data() + at, rgb.size() - at, static_cast<off_t>(at));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    at += size_t(got);
  }
  if (at != rgb.size()) throw std::runtime_error("glm5next serve: an image file is shorter than expected");
  if (!AsciiEqualIgnoreCase(Glm5NextImageDigest(img.height, img.width, rgb.data(), rgb.size()), img.digest)) {
    throw std::runtime_error("glm5next serve: an image file does not match its digest");
  }
  return rgb;
}

inline std::vector<uint8_t> ReadGlm5NextImageRgb(const Glm5NextImageInput& img) {
  struct Guard {
    int fd = -1;
    ~Guard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{OpenGlm5NextImageFile(img)};
  return ReadGlm5NextImageFdAndVerify(guard.fd, img);
}

// Verified pixel buffer or pinned file descriptor staged during recoverable open() so bad digests,
// FIFOs, or unlink races fail cleanly before slot acquisition or device state mutation.
struct Glm5NextStagedImage {
  std::vector<uint8_t> rgb;
  int fd = -1;
  bool verified = false;

  Glm5NextStagedImage() = default;
  ~Glm5NextStagedImage() { Reset(); }
  Glm5NextStagedImage(const Glm5NextStagedImage&) = delete;
  Glm5NextStagedImage& operator=(const Glm5NextStagedImage&) = delete;
  Glm5NextStagedImage(Glm5NextStagedImage&& o) noexcept : rgb(std::move(o.rgb)), fd(o.fd), verified(o.verified) {
    o.fd = -1;
    o.verified = false;
  }
  Glm5NextStagedImage& operator=(Glm5NextStagedImage&& o) noexcept {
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

inline Glm5NextStagedImage VerifyAndStageGlm5NextImage(const Glm5NextImageInput& img, bool keep_rgb) {
  Glm5NextStagedImage out;
  out.fd = OpenGlm5NextImageFile(img);
  std::vector<uint8_t> pixels = ReadGlm5NextImageFdAndVerify(out.fd, img);
  out.verified = true;
  if (keep_rgb) {
    ::close(out.fd);
    out.fd = -1;
    out.rgb = std::move(pixels);
  }
  return out;
}

inline std::vector<uint8_t> ConsumeGlm5NextStagedImage(Glm5NextStagedImage& staged, const Glm5NextImageInput& img) {
  if (!staged.rgb.empty()) {
    std::vector<uint8_t> pixels = std::move(staged.rgb);
    staged.Reset();
    return pixels;
  }
  if (staged.fd >= 0) {
    std::vector<uint8_t> pixels = ReadGlm5NextImageFdAndVerify(staged.fd, img);
    staged.Reset();
    return pixels;
  }
  return ReadGlm5NextImageRgb(img);
}

// Converts H x W x 3 uint8 RGB to [3, temporal_patch_size, H, W] FP32 with CLIP/GLM normalization.
inline std::vector<float> NormalizeGlm5NextRgbToCthw(const std::vector<uint8_t>& rgb, int height, int width,
                                                     int temporal_patch_size) {
  constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  const size_t hw = size_t(height) * size_t(width);
  std::vector<float> out(3u * size_t(temporal_patch_size) * hw);
  for (int c = 0; c < 3; ++c) {
    for (int t = 0; t < temporal_patch_size; ++t) {
      float* dst = out.data() + (size_t(c) * size_t(temporal_patch_size) + size_t(t)) * hw;
      for (size_t px = 0; px < hw; ++px) {
        const float v = static_cast<float>(rgb[px * 3u + size_t(c)]) / 255.0f;
        dst[px] = (v - kMean[c]) / kStd[c];
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// JSON parsing and fail-closed request validation
// ---------------------------------------------------------------------------

inline Glm5NextImageInput ParseGlm5NextImage(st::Scanner& s) {
  Glm5NextImageInput img;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate image field: " + key);
    s.Expect(':');
    auto number = [&] {
      const int64_t v = s.Int();
      if (v < 0 || v > (int64_t(1) << 30)) throw std::runtime_error("image integer out of range");
      return int(v);
    };
    if (key == "offset") img.offset = number();
    else if (key == "height") img.height = number();
    else if (key == "width") img.width = number();
    else if (key == "digest") img.digest = s.Str();
    else if (key == "path") img.path = s.Str();
    else throw std::runtime_error("unknown image field: " + key);
    s.Separator('}');
  }
  s.Expect('}');
  if (fields.size() != 5) throw std::runtime_error("image needs offset, height, width, digest, and path");
  return img;
}

inline std::vector<Glm5NextImageInput> ParseGlm5NextImages(st::Scanner& s) {
  std::vector<Glm5NextImageInput> out;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (out.size() >= size_t(kGlm5NextMaxImages)) {
      throw std::runtime_error("glm5next serve: request exceeds maximum 256 images");
    }
    out.push_back(ParseGlm5NextImage(s));
    s.Separator(']');
  }
  s.Expect(']');
  return out;
}

inline void ValidateGlm5NextImages(const std::vector<Glm5NextImageInput>& images, const std::vector<int>& ids,
                                   const Glm5NextConfig& cfg) {
  if (images.empty()) return;
  if (!cfg.has_vision || !cfg.vision.IsValid()) {
    throw std::runtime_error("glm5next serve: checkpoint has no vision tower");
  }
  if (images.size() > size_t(kGlm5NextMaxImages)) {
    throw std::runtime_error("glm5next serve: request exceeds maximum 256 images");
  }
  const int unit = cfg.vision.patch_size * cfg.vision.spatial_merge_size;
  if (unit <= 0) throw std::runtime_error("glm5next serve: invalid vision patch/merge unit");
  int prev_end = 0;
  for (const auto& img : images) {
    if (img.height < unit || img.width < unit || (img.height % unit) != 0 || (img.width % unit) != 0 ||
        int64_t(img.height) * int64_t(img.width) > int64_t(kGlm5NextMaxImagePixels)) {
      throw std::runtime_error("glm5next serve: image dimensions must be multiples of patch*merge within pixel limit");
    }
    if (img.path.empty() || img.path.front() != '/' || img.path.size() > kGlm5NextMaxImagePath ||
        img.path.find('\0') != std::string::npos) {
      throw std::runtime_error("glm5next serve: image path must be absolute and at most 4096 bytes");
    }
    if (!crucible::SplitStagingPath(img.path)) {
      throw std::runtime_error("glm5next serve: an image file could not be opened");
    }
    if (!IsValidGlm5NextHex64(img.digest)) {
      throw std::runtime_error("glm5next serve: image digest must be 64 hex characters");
    }
    const int tokens = (img.height / unit) * (img.width / unit);
    if (img.offset < prev_end || size_t(img.offset) + size_t(tokens) > ids.size()) {
      throw std::runtime_error("glm5next serve: images must be ordered, disjoint, and inside prompt ids");
    }
    for (int i = img.offset; i < img.offset + tokens; ++i) {
      if (ids[size_t(i)] != cfg.geom.image_token_id) {
        throw std::runtime_error("glm5next serve: image span tokens must equal image_token_id");
      }
    }
    CheckGlm5NextImageFile(img);
    prev_end = img.offset + tokens;
  }
}

// ---------------------------------------------------------------------------
// Image-aware conversation cache keys, boundary clamping, and prefix matching
// ---------------------------------------------------------------------------

// Negative 31-bit content-dependent cache key per image token position.
// All valid vocab token IDs are non-negative, so negative keys never collide with text token IDs.
inline int Glm5NextImageTokenKey(std::string_view digest, int height, int width, int token_idx) noexcept {
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](uint8_t byte) noexcept { h = (h ^ byte) * 1099511628211ull; };
  for (unsigned char c : digest) {
    mix(static_cast<uint8_t>(std::tolower(c)));
  }
  for (int s = 0; s < 32; s += 8) mix(static_cast<uint8_t>(static_cast<uint32_t>(height) >> s));
  for (int s = 0; s < 32; s += 8) mix(static_cast<uint8_t>(static_cast<uint32_t>(width) >> s));
  for (int s = 0; s < 32; s += 8) mix(static_cast<uint8_t>(static_cast<uint32_t>(token_idx) >> s));
  h ^= h >> 29;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 32;
  const uint32_t neg_bits = 0x80000000u | static_cast<uint32_t>(h & 0x7FFFFFFFu);
  return static_cast<int>(neg_bits);
}

// Image-aware conversation cache key: text positions keep raw token IDs; image spans carry negative
// content-digest keys. Fails closed on blank/malformed digest, invalid geometry, or unsorted/overlapping spans.
inline std::vector<int> BuildGlm5NextCacheKey(std::span<const int> ids, std::span<const Glm5NextImageInput> images,
                                              const Glm5NextVisionGeometry& vg) {
  std::vector<int> key(ids.begin(), ids.end());
  if (images.empty()) return key;
  if (!vg.IsValid()) {
    throw std::invalid_argument("glm5next vision cache: invalid vision geometry");
  }
  int prev_end = 0;
  for (const auto& img : images) {
    if (!IsValidGlm5NextHex64(img.digest)) {
      throw std::invalid_argument("glm5next vision cache: image digest must be 64 hex characters");
    }
    const int n_tok = img.Tokens(vg);
    if (n_tok <= 0 || img.offset < prev_end || static_cast<size_t>(img.offset) + static_cast<size_t>(n_tok) > key.size()) {
      throw std::invalid_argument("glm5next vision cache: invalid or unsorted image span");
    }
    for (int k = 0; k < n_tok; ++k) {
      key[static_cast<size_t>(img.offset + k)] = Glm5NextImageTokenKey(img.digest, img.height, img.width, k);
    }
    prev_end = img.offset + n_tok;
  }
  return key;
}

// Snap cached prefix length down to image start if it falls strictly inside any image span (offset < cached < end).
inline size_t ClampGlm5NextCachedTokens(size_t cached, std::span<const Glm5NextImageInput> images,
                                        const Glm5NextVisionGeometry& vg) noexcept {
  if (cached == 0 || images.empty() || !vg.IsValid()) return cached;
  for (const auto& img : images) {
    const int n_tok = img.Tokens(vg);
    if (img.offset < 0 || n_tok <= 0) continue;
    const size_t start = static_cast<size_t>(img.offset);
    const size_t end = start + static_cast<size_t>(n_tok);
    if (start < cached && cached < end) return start;
  }
  return cached;
}

inline size_t ClampGlm5NextCachedTokens(size_t cached, std::span<const Glm5NextCachedImageMeta> meta) noexcept {
  if (cached == 0 || meta.empty()) return cached;
  for (const auto& img : meta) {
    if (img.offset < 0 || img.end <= img.offset) continue;
    const size_t start = static_cast<size_t>(img.offset);
    const size_t end = static_cast<size_t>(img.end);
    if (start < cached && cached < end) return start;
  }
  return cached;
}

inline std::vector<Glm5NextCachedImageMeta> ExtractGlm5NextCachedImageMeta(std::span<const Glm5NextImageInput> images,
                                                                           const Glm5NextVisionGeometry& vg,
                                                                           size_t prefix_len) {
  std::vector<Glm5NextCachedImageMeta> out;
  if (images.empty() || !vg.IsValid() || prefix_len == 0) return out;
  for (const auto& img : images) {
    if (static_cast<size_t>(img.offset) >= prefix_len) break;
    out.push_back({img.offset, img.End(vg), img.height, img.width, LowercaseGlm5NextHex(img.digest)});
  }
  return out;
}

// Full 256-bit digest, geometry, and boundary verification over [0, prefix_len) between saved metadata and
// request metadata. Zero allocations, strictly noexcept, O(1) fast path for text-only requests.
inline bool Glm5NextCachedImageMetaPrefixMatch(std::span<const Glm5NextCachedImageMeta> saved,
                                               std::span<const Glm5NextCachedImageMeta> req,
                                               size_t prefix_len) noexcept {
  if (saved.empty() && req.empty()) return true;
  size_t ri = 0;
  for (const auto& s : saved) {
    if (s.offset < 0 || s.end <= s.offset || !IsValidGlm5NextHex64(s.digest)) return false;
    if (static_cast<size_t>(s.offset) >= prefix_len) break;
    if (static_cast<size_t>(s.end) > prefix_len) return false;
    if (ri >= req.size()) return false;
    const auto& r = req[ri++];
    if (r.offset != s.offset || r.end != s.end || r.height != s.height || r.width != s.width ||
        !IsValidGlm5NextHex64(r.digest) || !AsciiEqualIgnoreCase(r.digest, s.digest)) {
      return false;
    }
  }
  if (ri < req.size() && (req[ri].offset < 0 || static_cast<size_t>(req[ri].offset) < prefix_len)) {
    return false;
  }
  return true;
}

// Full 256-bit digest, geometry, and boundary verification between saved metadata and request Glm5NextImageInput list.
inline bool Glm5NextImagesPrefixMatch(std::span<const Glm5NextCachedImageMeta> saved,
                                      std::span<const Glm5NextImageInput> req_images, const Glm5NextVisionGeometry& vg,
                                      size_t prefix_len) noexcept {
  if (saved.empty() && req_images.empty()) return true;
  if (!vg.IsValid()) return false;
  size_t ri = 0;
  for (const auto& s : saved) {
    if (s.offset < 0 || s.end <= s.offset || !IsValidGlm5NextHex64(s.digest)) return false;
    if (static_cast<size_t>(s.offset) >= prefix_len) break;
    if (static_cast<size_t>(s.end) > prefix_len) return false;
    if (ri >= req_images.size()) return false;
    const auto& r = req_images[ri++];
    const int r_end = r.End(vg);
    if (r.offset != s.offset || r.height != s.height || r.width != s.width || r_end != s.end ||
        !IsValidGlm5NextHex64(r.digest) || !AsciiEqualIgnoreCase(r.digest, s.digest)) {
      return false;
    }
  }
  if (ri < req_images.size() && (req_images[ri].offset < 0 || static_cast<size_t>(req_images[ri].offset) < prefix_len)) {
    return false;
  }
  return true;
}

// Indices of images whose spans reach past cached_tokens and therefore require ViT encoding.
inline std::vector<size_t> Glm5NextImagesToEncode(std::span<const Glm5NextImageInput> images,
                                                  const Glm5NextVisionGeometry& vg, size_t cached_tokens) {
  std::vector<size_t> out;
  if (images.empty() || !vg.IsValid()) return out;
  for (size_t i = 0; i < images.size(); ++i) {
    if (static_cast<size_t>(images[i].End(vg)) > cached_tokens) out.push_back(i);
  }
  return out;
}

struct Glm5NextPreparedImage {
  size_t index;
  std::vector<uint8_t> rgb;
};

// Recheck every pinned file before any device mutation, even on a cache hit or a duplicate span.
inline std::vector<Glm5NextPreparedImage> PrepareGlm5NextImages(auto& r, const Glm5NextVisionGeometry& v,
                                                               size_t start, size_t end) {
  std::vector<Glm5NextPreparedImage> out;
  for (size_t i = 0; i < r.images.size(); ++i) {
    const auto& img = r.images[i];
    if (size_t(img.offset) >= end || size_t(img.End(v)) <= start || r.encoded_image_flags[i]) continue;
    out.push_back({i, i < r.staged_images.size() ? ConsumeGlm5NextStagedImage(r.staged_images[i], img)
                                                : ReadGlm5NextImageRgb(img)});
  }
  return out;
}

inline void EncodeGlm5NextImages(auto& r, const Glm5NextConfig& cfg, std::span<const Glm5NextPreparedImage> prepared,
                                 VisionTokenCache& cache, std::string_view pack, bool exact, uint64_t& calls,
                                 auto encode) {
  const auto& v = cfg.vision;
  for (const auto& item : prepared) {
    const auto& img = r.images[item.index];
    const auto key = VisionTokenKey::FromRgb(pack, exact ? "glm5next:cthw-v1:exact" : "glm5next:cthw-v1",
                                             img.height, img.width, item.rgb, r.req.tenant);
    BindVisionSpan(cache, key, r.req.cache_control, r.images, r.encoded_spans, item.index, img.End(v),
                   cfg.geom.hidden_size, [&] {
      const auto pixels = NormalizeGlm5NextRgbToCthw(item.rgb, img.height, img.width, v.temporal_patch_size);
      auto rows = encode(pixels.data(), img.height / v.patch_size, img.width / v.patch_size);
      ++calls;
      return rows;
    });
    r.encoded_image_flags[item.index] = 1u;
  }
}

// Collect compact per-chunk image embeddings and slot map for chunk [chunk_off, chunk_off + chunk_len).
// Leaves out_embeds and out_slot_map empty if no encoded image span overlaps this chunk.
inline void CollectGlm5NextChunkImageEmbeds(std::span<const Glm5NextEncodedImageSpan> spans, size_t chunk_off,
                                            size_t chunk_len, int hidden_size, std::vector<float>& out_embeds,
                                            std::vector<int>& out_slot_map) {
  out_embeds.clear();
  out_slot_map.clear();
  if (spans.empty() || chunk_len == 0 || hidden_size <= 0) return;
  const size_t chunk_end = chunk_off + chunk_len;
  size_t total_rows = 0;
  for (const auto& sp : spans) {
    if (!sp.rows || sp.offset < 0 || sp.end <= sp.offset) continue;
    const size_t span_rows = static_cast<size_t>(sp.end - sp.offset);
    if (sp.rows->Size() < span_rows * static_cast<size_t>(hidden_size)) {
      throw std::runtime_error("glm5next vision cache: truncated encoded image span");
    }
    const size_t lo = std::max(chunk_off, static_cast<size_t>(sp.offset));
    const size_t hi = std::min(chunk_end, static_cast<size_t>(sp.end));
    if (lo < hi) total_rows += (hi - lo);
  }
  if (total_rows == 0) return;
  out_embeds.reserve(total_rows * static_cast<size_t>(hidden_size));
  out_slot_map.assign(chunk_len, -1);
  int next_slot = 0;
  for (const auto& sp : spans) {
    if (!sp.rows || sp.offset < 0 || sp.end <= sp.offset) continue;
    const size_t lo = std::max(chunk_off, static_cast<size_t>(sp.offset));
    const size_t hi = std::min(chunk_end, static_cast<size_t>(sp.end));
    if (lo >= hi) continue;
    const size_t local_start = lo - static_cast<size_t>(sp.offset);
    const size_t count = hi - lo;
    sp.rows->AppendTo(out_embeds, local_start * size_t(hidden_size), count * size_t(hidden_size));
    for (size_t p = lo; p < hi; ++p) {
      out_slot_map[p - chunk_off] = next_slot++;
    }
  }
}

}  // namespace crucible::glm5next
