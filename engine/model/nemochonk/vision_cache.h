// Pure-host image input validation, pixel staging, and content-digest image-aware prefix-cache helpers
// for NemoChonk Nano (Mistral 5 Nano Pixtral vision tower). Zero HIP dependency.
#pragma once

#include "schema.h"
#include "../../exl3/safetensors.h"
#include "../../runtime/pixel_staging.h"
#include "../../runtime/sha256.h"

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

namespace crucible::nemochonk {

inline constexpr int kVisionPatch = 14;
inline constexpr int kVisionMerge = 2;
inline constexpr int kVisionUnit = kVisionPatch * kVisionMerge;  // 28
inline constexpr int kVisionMaxImageSize = 1540;                 // 55 * 28
inline constexpr int kVisionMaxPatchesPerSide = kVisionMaxImageSize / kVisionPatch;  // 110
inline constexpr int kVisionMaxPatches = kVisionMaxPatchesPerSide * kVisionMaxPatchesPerSide;  // 12100
inline constexpr int kVisionMaxGridPerSide = kVisionMaxImageSize / kVisionUnit;  // 55
inline constexpr int kVisionMaxMergedTokens = kVisionMaxGridPerSide * kVisionMaxGridPerSide;  // 3025
inline constexpr int kVisionHidden = 2048;
inline constexpr int kVisionHeads = 16;
inline constexpr int kVisionHeadDim = kVisionHidden / kVisionHeads;  // 128
inline constexpr int kVisionLayers = 30;
inline constexpr float kVisionRopeTheta = 10000.0f;
inline constexpr float kVisionNormEps = 1e-5f;
inline constexpr int kImageTokenId = 10;
inline constexpr int kImageBreakTokenId = 12;
inline constexpr int kImageEndTokenId = 13;

inline constexpr int kVisionMaxImages = 256;
inline constexpr size_t kVisionMaxImagePath = 4096;
inline constexpr size_t kVisionStagedRgbBudget = size_t(64) << 20;

// Aligned sum of all schema::Vision BF16 tensors (exact payload = 3,339,231,232 bytes).
inline constexpr uint64_t kVisionResident = 3339231232ULL;
// Dedicated GPU vision scratch workspace (holds x, buf_h, aliased q/k/v or merge/adapter, out, rgb_u8).
// Override scattering slices at kVisionMaxMergedTokens so vision scratch stays fixed at 528 MiB across 4K..16K passes.
inline constexpr uint64_t kVisionWorkspaceBytes = 528ULL << 20;

inline constexpr float kVisionMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float kVisionStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

inline bool IsValidHex64(std::string_view sv) noexcept {
  if (sv.size() != 64u) return false;
  for (unsigned char c : sv) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!hex) return false;
  }
  return true;
}

inline std::string LowercaseHex(std::string_view hex) {
  std::string out(hex.size(), '\0');
  for (size_t i = 0; i < hex.size(); ++i)
    out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(hex[i])));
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

struct ImageInput {
  int offset = 0;
  int height = 0;
  int width = 0;
  std::string digest;  // 64 hex chars: sha256(le32(height), le32(width), rgb_u8)
  std::string path;    // absolute path to height * width * 3 RGB uint8 file

  bool ValidGeometry() const noexcept {
    return height >= kVisionUnit && height <= kVisionMaxImageSize && (height % kVisionUnit) == 0 &&
           width >= kVisionUnit && width <= kVisionMaxImageSize && (width % kVisionUnit) == 0;
  }
  int GridH() const noexcept { return ValidGeometry() ? height / kVisionUnit : 0; }
  int GridW() const noexcept { return ValidGeometry() ? width / kVisionUnit : 0; }
  int MergedTokens() const noexcept { return GridH() * GridW(); }
  // Total prompt tokens: h_tok * (w_tok + 1) ([IMG]*w_tok + [IMG_BREAK] per row, final [IMG_END]).
  int SpanTokens() const noexcept {
    const int gh = GridH(), gw = GridW();
    return (gh > 0 && gw > 0) ? gh * (gw + 1) : 0;
  }
  int End() const noexcept {
    const int span = SpanTokens();
    if (offset < 0 || span <= 0) return offset;
    const int64_t end = int64_t(offset) + int64_t(span);
    return end > int64_t(std::numeric_limits<int>::max()) ? std::numeric_limits<int>::max() : static_cast<int>(end);
  }
  size_t Bytes() const noexcept {
    if (!ValidGeometry()) return 0;
    return size_t(height) * size_t(width) * 3u;
  }
};

struct CachedImageMeta {
  int offset = 0;
  int end = 0;
  int height = 0;
  int width = 0;
  std::string digest;  // 64 lowercase hex chars

  bool operator==(const CachedImageMeta&) const = default;
};

struct EncodedImageSpan {
  int offset = 0;
  int end = 0;
  int grid_h = 0;
  int grid_w = 0;
  std::vector<float> embeds;  // [grid_h * grid_w * kWidth]
};

inline std::string ComputeImageDigest(int height, int width, const uint8_t* rgb, size_t size) {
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

// OpenBelowStaging confines reads to staging roots without following intermediate symlinks or blocking on FIFOs.
// Error messages omit host paths so private paths never leak into client responses.
inline int OpenImageFile(const ImageInput& img) {
  struct stat info {};
  st::FdGuard file = crucible::OpenBelowStaging(img.path, &info);
  if (file.Get() < 0) throw std::runtime_error("NemoChonk: an image file could not be opened");
  if (info.st_size < 0 || size_t(info.st_size) != img.Bytes()) {
    throw std::runtime_error("NemoChonk: an image file is not a regular file of height * width * 3 bytes");
  }
  return file.Release();
}

inline std::vector<uint8_t> ReadImageFdAndVerify(int fd, const ImageInput& img) {
  if (!IsValidHex64(img.digest)) throw std::runtime_error("NemoChonk: image digest must be 64 hex characters");
  std::vector<uint8_t> rgb(img.Bytes());
  size_t at = 0;
  while (at < rgb.size()) {
    const ssize_t got = ::pread(fd, rgb.data() + at, rgb.size() - at, static_cast<off_t>(at));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    at += size_t(got);
  }
  if (at != rgb.size()) throw std::runtime_error("NemoChonk: an image file is shorter than expected");
  if (!AsciiEqualIgnoreCase(ComputeImageDigest(img.height, img.width, rgb.data(), rgb.size()), img.digest))
    throw std::runtime_error("NemoChonk: an image file does not match its digest");
  return rgb;
}

inline std::vector<uint8_t> ReadImageRgb(const ImageInput& img) {
  struct Guard {
    int fd = -1;
    ~Guard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{OpenImageFile(img)};
  return ReadImageFdAndVerify(guard.fd, img);
}

struct StagedImage {
  std::vector<uint8_t> rgb;
  int fd = -1;
  bool verified = false;

  StagedImage() = default;
  ~StagedImage() { Reset(); }
  StagedImage(const StagedImage&) = delete;
  StagedImage& operator=(const StagedImage&) = delete;
  StagedImage(StagedImage&& o) noexcept : rgb(std::move(o.rgb)), fd(o.fd), verified(o.verified) {
    o.fd = -1;
    o.verified = false;
  }
  StagedImage& operator=(StagedImage&& o) noexcept {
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

inline StagedImage VerifyAndStageImage(const ImageInput& img, bool keep_rgb) {
  StagedImage out;
  out.fd = OpenImageFile(img);
  std::vector<uint8_t> pixels = ReadImageFdAndVerify(out.fd, img);
  out.verified = true;
  if (keep_rgb) {
    ::close(out.fd);
    out.fd = -1;
    out.rgb = std::move(pixels);
  }
  return out;
}

inline std::vector<uint8_t> ConsumeStagedImage(StagedImage& staged, const ImageInput& img) {
  if (!staged.rgb.empty()) {
    std::vector<uint8_t> pixels = std::move(staged.rgb);
    staged.Reset();
    return pixels;
  }
  if (staged.fd >= 0) {
    std::vector<uint8_t> pixels = ReadImageFdAndVerify(staged.fd, img);
    staged.Reset();
    return pixels;
  }
  return ReadImageRgb(img);
}

inline void ValidateImages(const std::vector<ImageInput>& images, std::span<const int> prompt_ids) {
  if (images.size() > size_t(kVisionMaxImages))
    throw std::runtime_error("NemoChonk: too many images in one request");
  int prev_end = 0;
  for (const auto& img : images) {
    if (!img.ValidGeometry())
      throw std::runtime_error("NemoChonk: image height and width must be multiples of 28 in [28,1540]");
    if (img.path.empty() || img.path.size() > kVisionMaxImagePath || img.path.front() != '/' ||
        img.path.find('\0') != std::string::npos)
      throw std::runtime_error("NemoChonk: image path must be a valid absolute path");
    if (!crucible::SplitStagingPath(img.path))
      throw std::runtime_error("NemoChonk: an image file could not be opened");
    if (!IsValidHex64(img.digest))
      throw std::runtime_error("NemoChonk: image digest must be 64 hex characters");
    const int span = img.SpanTokens();
    if (img.offset < prev_end || span <= 0 || int64_t(img.offset) + int64_t(span) > int64_t(prompt_ids.size()))
      throw std::runtime_error("NemoChonk: image span is out of bounds or overlaps a previous image");
    const int gh = img.GridH(), gw = img.GridW();
    for (int r = 0; r < gh; ++r) {
      const int row_base = img.offset + r * (gw + 1);
      for (int c = 0; c < gw; ++c) {
        if (prompt_ids[row_base + c] != kImageTokenId)
          throw std::runtime_error("NemoChonk: image span does not match [IMG] placeholder tokens");
      }
      const int expected_term = (r + 1 == gh) ? kImageEndTokenId : kImageBreakTokenId;
      if (prompt_ids[row_base + gw] != expected_term)
        throw std::runtime_error("NemoChonk: image span does not match [IMG_BREAK]/[IMG_END] tokens");
    }
    prev_end = img.End();
  }
}

inline int ClampCachedTokens(int count, const std::vector<ImageInput>& images) noexcept {
  for (const auto& img : images) {
    if (img.offset < count && count < img.End()) return img.offset;
  }
  return count;
}

// Preserve every image that overlaps [0, prefix_len), including any image split by prefix_len,
// so CachedImagesMatch fails closed against partially prefilled image spans.
inline std::vector<CachedImageMeta> ExtractCachedImageMeta(const std::vector<ImageInput>& images, size_t prefix_len) {
  std::vector<CachedImageMeta> out;
  for (const auto& img : images) {
    if (size_t(img.offset) >= prefix_len) break;
    out.push_back({img.offset, img.End(), img.height, img.width, LowercaseHex(img.digest)});
  }
  return out;
}

// Verify that every image overlapping [0, prefix_len) in cached matches request images exactly.
// Also rejects any prefix_len that splits an image span in either list.
inline bool CachedImagesMatch(const std::vector<CachedImageMeta>& cached, const std::vector<ImageInput>& req_images,
                              size_t prefix_len) noexcept {
  size_t ci = 0;
  while (ci < cached.size() && size_t(cached[ci].end) <= prefix_len) ++ci;
  if (ci < cached.size() && size_t(cached[ci].offset) < prefix_len) return false;

  size_t ri = 0;
  while (ri < req_images.size() && size_t(req_images[ri].End()) <= prefix_len) ++ri;
  if (ri < req_images.size() && size_t(req_images[ri].offset) < prefix_len) return false;

  if (ci != ri) return false;
  for (size_t i = 0; i < ci; ++i) {
    const auto& c = cached[i];
    const auto& r = req_images[i];
    if (c.offset != r.offset || c.end != r.End() || c.height != r.height || c.width != r.width ||
        !AsciiEqualIgnoreCase(c.digest, r.digest))
      return false;
  }
  return true;
}

inline bool CachedImageMetaEqualPrefix(const std::vector<CachedImageMeta>& a, const std::vector<CachedImageMeta>& b,
                                       size_t prefix_len) noexcept {
  size_t ai = 0, bi = 0;
  while (ai < a.size() && size_t(a[ai].end) <= prefix_len) ++ai;
  if (ai < a.size() && size_t(a[ai].offset) < prefix_len) return false;
  while (bi < b.size() && size_t(b[bi].end) <= prefix_len) ++bi;
  if (bi < b.size() && size_t(b[bi].offset) < prefix_len) return false;
  if (ai != bi) return false;
  for (size_t i = 0; i < ai; ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

// Returns indices of images that are NOT covered by restored_cursor (i.e. img.End() > restored_cursor).
inline std::vector<size_t> ImagesToEncode(const std::vector<ImageInput>& images, size_t restored_cursor) {
  std::vector<size_t> indices;
  for (size_t i = 0; i < images.size(); ++i) {
    if (size_t(images[i].End()) > restored_cursor) indices.push_back(i);
  }
  return indices;
}

// Collect (local_row, embed_ptr) overrides for all [IMG] tokens falling in [chunk_start, chunk_start + chunk_len).
inline void CollectChunkOverrides(const std::vector<EncodedImageSpan>& spans, int chunk_start, int chunk_len,
                                  std::vector<int>& local_rows, std::vector<float>& flat_embeds, int width = kWidth) {
  local_rows.clear();
  flat_embeds.clear();
  const int chunk_end = chunk_start + chunk_len;
  for (const auto& sp : spans) {
    if (sp.embeds.empty() || sp.end <= chunk_start || sp.offset >= chunk_end) continue;
    if (width <= 0 || sp.grid_h <= 0 || sp.grid_w <= 0 ||
        sp.embeds.size() != size_t(sp.grid_h)*sp.grid_w*width)
      throw std::runtime_error("NemoChonk: invalid projected image dimensions");
    const int row_stride = sp.grid_w + 1;
    for (int r = 0; r < sp.grid_h; ++r) {
      const int row_pos = sp.offset + r * row_stride;
      if (row_pos + sp.grid_w <= chunk_start) continue;
      if (row_pos >= chunk_end) break;
      for (int c = 0; c < sp.grid_w; ++c) {
        const int pos = row_pos + c;
        if (pos < chunk_start || pos >= chunk_end) continue;
        local_rows.push_back(pos - chunk_start);
        const size_t img_idx = size_t(r) * size_t(sp.grid_w) + size_t(c);
        const float* src = sp.embeds.data() + img_idx * size_t(width);
        flat_embeds.insert(flat_embeds.end(), src, src + width);
      }
    }
  }
}

inline ImageInput ParseImageObject(st::Scanner& s) {
  ImageInput img;
  std::set<std::string> fields;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string k = s.Str();
    if (!fields.insert(k).second) throw std::runtime_error("NemoChonk: duplicate image field");
    s.Expect(':');
    auto read_i32 = [&]() -> int {
      const int64_t v = s.Int();
      if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("NemoChonk: image integer field out of range");
      return static_cast<int>(v);
    };
    if (k == "offset") img.offset = read_i32();
    else if (k == "height") img.height = read_i32();
    else if (k == "width") img.width = read_i32();
    else if (k == "digest") img.digest = s.Str();
    else if (k == "path") img.path = s.Str();
    else throw std::runtime_error("NemoChonk: unsupported image field");
    s.Separator('}');
  }
  s.Expect('}');
  if (fields.size() != 5u) throw std::runtime_error("NemoChonk: image object requires offset, height, width, digest, path");
  return img;
}

inline std::vector<ImageInput> ParseImagesArray(st::Scanner& s) {
  std::vector<ImageInput> out;
  s.Expect('[');
  while (!s.Peek(']')) {
    if (out.size() >= size_t(kVisionMaxImages))
      throw std::runtime_error("NemoChonk: too many images in one request");
    out.push_back(ParseImageObject(s));
    s.Separator(']');
  }
  s.Expect(']');
  return out;
}

}  // namespace crucible::nemochonk
