// Host ASan+UBSan regression tests for FN-09 pixel staging confinement across all 6 vision families,
// bounded config readers (hy4flash/schema.h, glm5next/config.h), and <8-byte safetensors header guards.
#include "../engine/ffi/hy4flash_backend.h"
#include "../engine/ffi/muse_glimmer_backend.h"
#include "../engine/model/deepseekv41/vision_ref.h"
#include "../engine/model/flashnext/multimodal.h"
#include "../engine/model/glm5next/config.h"
#include "../engine/model/glm5next/vision_cache.h"
#include "../engine/model/hy4flash/engram.h"
#include "../engine/model/hy4flash/schema.h"
#include "../engine/model/inkling2/dflash_pack.h"
#include "../engine/model/muse_glimmer/dflash_pack.h"
#include "../engine/model/nemochonk/vision_cache.h"

#include "../engine/runtime/pixel_staging.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

struct TempDirVar {
  std::string saved;
  bool had = false;
  explicit TempDirVar(const char* value) {
    const char* old = std::getenv("TMPDIR");
    had = old != nullptr;
    if (had) saved = old;
    if (value) ::setenv("TMPDIR", value, 1);
    else ::unsetenv("TMPDIR");
  }
  ~TempDirVar() {
    if (had) ::setenv("TMPDIR", saved.c_str(), 1);
    else ::unsetenv("TMPDIR");
  }
};

struct ScopedTempDir {
  fs::path path;
  explicit ScopedTempDir(const std::string& pattern_prefix) {
    std::string pat = pattern_prefix + "-XXXXXX";
    char* created = ::mkdtemp(pat.data());
    assert(created != nullptr);
    path = created;
  }
  static ScopedTempDir OutsideStaging() {
    std::string pat = "/var/tmp/crucible-stage-out-XXXXXX";
    if (char* created = ::mkdtemp(pat.data())) {
      ScopedTempDir d;
      d.path = created;
      return d;
    }
    std::string fallback = (fs::current_path() / ".crucible-stage-out-XXXXXX").string();
    char* created = ::mkdtemp(fallback.data());
    assert(created != nullptr);
    ScopedTempDir d;
    d.path = created;
    return d;
  }
  ScopedTempDir(ScopedTempDir&& other) noexcept : path(std::move(other.path)) { other.path.clear(); }
  ScopedTempDir& operator=(ScopedTempDir&& other) noexcept {
    if (this != &other) {
      Cleanup();
      path = std::move(other.path);
      other.path.clear();
    }
    return *this;
  }
  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
  ~ScopedTempDir() { Cleanup(); }

 private:
  ScopedTempDir() = default;
  void Cleanup() noexcept {
    if (!path.empty()) {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  }
};

void WriteBytes(const fs::path& p, const void* data, size_t n) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
  assert(out.good());
}

std::string WriteRgbFile(const fs::path& p, int height, int width, uint8_t fill) {
  std::vector<uint8_t> rgb(static_cast<size_t>(height) * static_cast<size_t>(width) * 3u, fill);
  WriteBytes(p, rgb.data(), rgb.size());
  return crucible::ImageDigest(height, width, rgb.data(), rgb.size());
}

template <class Fn>
bool ThrowsWithoutSlash(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (msg.find('/') != std::string::npos) {
      std::fprintf(stderr, "FAIL: error leaked path separator: %s\n", msg.c_str());
      ++g_failures;
    }
    return true;
  }
  return false;
}

template <class Fn>
bool ThrowsAny(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

struct StagingFixtures {
  ScopedTempDir outside = ScopedTempDir::OutsideStaging();
  ScopedTempDir inside{"/tmp/crucible-stage-in"};
  fs::path real_sub;
  fs::path alias_in;
  fs::path alias_out;
  fs::path fifo_path;

  StagingFixtures() {
    real_sub = inside.path / "real";
    fs::create_directories(real_sub);
    alias_in = inside.path / "alias_in";
    alias_out = inside.path / "alias_out";
    fs::create_symlink("real", alias_in);
    fs::create_symlink(outside.path, alias_out);
    fifo_path = inside.path / "pipe.rgb";
    assert(::mkfifo(fifo_path.c_str(), 0600) == 0);
  }
};

// Verify one family's validation + open/read entrypoints against all FN-09 cases.
template <class ValidateFn, class OpenFn>
void CheckFamilyConfinement(const char* name, const StagingFixtures& fx, int height, int width,
                            ValidateFn&& validate, OpenFn&& open_and_read) {
  const fs::path inside_file = fx.real_sub / (std::string(name) + ".rgb");
  const fs::path outside_file = fx.outside.path / (std::string(name) + ".rgb");
  const fs::path leaf_link = fx.inside.path / (std::string(name) + "_leaf.rgb");
  const std::string digest = WriteRgbFile(inside_file, height, width, 0x3Au);
  const std::string digest_out = WriteRgbFile(outside_file, height, width, 0x3Au);
  assert(digest == digest_out);
  std::error_code ec;
  fs::remove(leaf_link, ec);
  fs::create_symlink(inside_file, leaf_link);

  const std::string traversal = "/tmp/.." + outside_file.string();
  assert(::access(traversal.c_str(), R_OK) == 0);
  const std::string via_out_link = (fx.alias_out / (std::string(name) + ".rgb")).string();
  const std::string via_in_link = (fx.alias_in / (std::string(name) + ".rgb")).string();

  {
    TempDirVar unset_tmp(nullptr);
    // Legitimate file inside /tmp succeeds.
    validate(inside_file.string(), digest);
    open_and_read(inside_file.string(), digest);

    // Outside staging root must fail closed in both validation and open.
    CHECK(ThrowsWithoutSlash([&] { validate(outside_file.string(), digest); }));
    CHECK(ThrowsWithoutSlash([&] { open_and_read(outside_file.string(), digest); }));

    // .. traversal escaping /tmp must fail closed.
    CHECK(ThrowsWithoutSlash([&] { validate(traversal, digest); }));
    CHECK(ThrowsWithoutSlash([&] { open_and_read(traversal, digest); }));

    // Intermediate directory symlinks (pointing outside OR inside /tmp) must fail closed on open.
    CHECK(ThrowsWithoutSlash([&] { open_and_read(via_out_link, digest); }));
    CHECK(ThrowsWithoutSlash([&] { open_and_read(via_in_link, digest); }));

    // Leaf symlink must fail closed on open.
    CHECK(ThrowsWithoutSlash([&] { open_and_read(leaf_link.string(), digest); }));

    // FIFO and directory must fail closed without blocking.
    ::alarm(5);
    CHECK(ThrowsWithoutSlash([&] { open_and_read(fx.fifo_path.string(), digest); }));
    ::alarm(0);
    CHECK(ThrowsWithoutSlash([&] { open_and_read(fx.inside.path.string(), digest); }));
  }

  // Legitimate file under custom TMPDIR must succeed.
  {
    TempDirVar custom_tmp(fx.outside.path.c_str());
    validate(outside_file.string(), digest);
    open_and_read(outside_file.string(), digest);
  }
}

void TestAllSixVisionFamilies() {
  StagingFixtures fx;

  // 1. Flash-Next (multimodal.h): 32x32 -> 1 image token.
  {
    const std::vector<int> ids{crucible::kImagePad};
    CheckFamilyConfinement(
        "flashnext", fx, 32, 32,
        [&](const std::string& p, const std::string& d) {
          crucible::ImageInput im{0, 32, 32, d, p, std::nullopt};
          crucible::CheckImages(std::span<const crucible::ImageInput>(&im, 1), ids);
        },
        [&](const std::string& p, const std::string& d) {
          crucible::ImageInput im{0, 32, 32, d, p, std::nullopt};
          crucible::CheckImageFile(im);
          (void)crucible::ReadImagePixels(im);
        });
  }

  // 2. GLM-5.3-Flash (glm5next/vision_cache.h): tiny vision unit=8 -> 16x16 = 4 tokens.
  {
    crucible::glm5next::Glm5NextConfig cfg;
    cfg.geom = crucible::glm5next::kGlm5NextTiny;
    cfg.geom.image_token_id = 60;
    cfg.has_vision = true;
    cfg.vision = crucible::glm5next::kGlm5NextVisionTiny;
    const std::vector<int> ids{60, 60, 60, 60};
    CheckFamilyConfinement(
        "glm5next", fx, 16, 16,
        [&](const std::string& p, const std::string& d) {
          std::vector<crucible::glm5next::Glm5NextImageInput> imgs{{0, 16, 16, d, p}};
          crucible::glm5next::ValidateGlm5NextImages(imgs, ids, cfg);
        },
        [&](const std::string& p, const std::string& d) {
          crucible::glm5next::Glm5NextImageInput im{0, 16, 16, d, p};
          (void)crucible::glm5next::ReadGlm5NextImageRgb(im);
        });
  }

  // 3. DeepSeek-V4.1 (deepseekv41/vision_ref.h): tiny vision 16x16 -> 8 tokens.
  {
    crucible::deepseekv41::DeepseekV41Config cfg;
    cfg.geom = crucible::deepseekv41::kDeepseekV41Tiny;
    cfg.has_vision = true;
    cfg.vision = crucible::deepseekv41::kDeepseekV41TinyVision;
    const int n_tok = cfg.vision.NumImageTokens(16, 16);
    const std::vector<int> ids(static_cast<size_t>(n_tok), cfg.geom.image_token_id);
    CheckFamilyConfinement(
        "deepseekv41", fx, 16, 16,
        [&](const std::string& p, const std::string& d) {
          crucible::deepseekv41::Dsv41ImageInput im{0, 16, 16, d, p};
          crucible::deepseekv41::CheckDsv41Images(std::span<const crucible::deepseekv41::Dsv41ImageInput>(&im, 1), ids,
                                                  cfg);
        },
        [&](const std::string& p, const std::string& d) {
          crucible::deepseekv41::Dsv41ImageInput im{0, 16, 16, d, p};
          (void)crucible::deepseekv41::ReadDsv41ImagePixels(im);
        });
  }

  // 4. NemoChonk (nemochonk/vision_cache.h): 28x28 -> 1x(1+1) = [IMG, IMG_END].
  {
    const std::vector<int> ids{crucible::nemochonk::kImageTokenId, crucible::nemochonk::kImageEndTokenId};
    CheckFamilyConfinement(
        "nemochonk", fx, 28, 28,
        [&](const std::string& p, const std::string& d) {
          std::vector<crucible::nemochonk::ImageInput> imgs{{0, 28, 28, d, p}};
          crucible::nemochonk::ValidateImages(imgs, ids);
        },
        [&](const std::string& p, const std::string& d) {
          crucible::nemochonk::ImageInput im{0, 28, 28, d, p};
          (void)crucible::nemochonk::ReadImageRgb(im);
        });
  }

  // 5. Muse-Glimmer (ffi/muse_glimmer_backend.h): 28x28 -> 1 token (kTinyVision).
  {
    const auto grid = crucible::muse_glimmer::VisionGrid(28, 28);
    const int img_id = crucible::muse_glimmer::kTinyVision.image_id;
    CheckFamilyConfinement(
        "muse_glimmer", fx, 28, 28,
        [&](const std::string& p, const std::string& d) {
          crucible::ffi::muse_glimmer::MuseOpen open;
          open.request.ids.assign(static_cast<size_t>(grid.tokens), img_id);
          crucible::ffi::muse_glimmer::MuseImage im;
          im.offset = 0;
          im.height = 28;
          im.width = 28;
          im.path = p;
          im.digest = d;
          im.tokens = grid.tokens;
          open.images.push_back(std::move(im));
          crucible::ffi::muse_glimmer::CheckImages(open, crucible::muse_glimmer::kTinyVision.text);
        },
        [&](const std::string& p, const std::string& d) {
          crucible::ffi::muse_glimmer::MuseImage im;
          im.offset = 0;
          im.height = 28;
          im.width = 28;
          im.path = p;
          im.digest = d;
          im.tokens = grid.tokens;
          crucible::Sha256 key;
          crucible::ffi::muse_glimmer::StageImage(im, key);
        });
  }

  // 6. Hy4.1-Flash (ffi/hy4flash_backend.h): 32x32 -> (32/32)*(32/32 + 1) = 2 tokens.
  {
    const std::vector<int> ids{crucible::hy4flash::kImage, crucible::hy4flash::kImage};
    CheckFamilyConfinement(
        "hy4flash", fx, 32, 32,
        [&](const std::string& p, const std::string& d) {
          crucible::ffi::OpenRequest req;
          req.ids = ids;
          req.images = {{0, 32, 32, d, p}};
          (void)crucible::ffi::hy4flash::ImageSpans(req, /*vision=*/true);
        },
        [&](const std::string& p, const std::string& d) {
          crucible::ffi::OpenRequest req;
          req.ids = ids;
          req.images = {{0, 32, 32, d, p}};
          const auto digest = crucible::ParseTenantHex(d);
          assert(digest.has_value());
          crucible::ffi::hy4flash::ImageFile file(p);
          crucible::ImageSpanDesc span{0, 2, 32, 32, *digest};
          (void)file.Read(span);
        });
  }
}

void TestBoundedConfigReaders() {
  ScopedTempDir tmp("/tmp/crucible-cfg-read");

  // Valid regular file and symlink (HF snapshot blobs style).
  const fs::path valid = tmp.path / "config.json";
  const std::string body = R"({"model_type":"hy_v4_flash"})";
  WriteBytes(valid, body.data(), body.size());
  const fs::path sym = tmp.path / "config_link.json";
  fs::create_symlink(valid, sym);
  CHECK(crucible::hy4flash::ReadConfig(valid.string()) == body);
  CHECK(crucible::hy4flash::ReadConfig(sym.string()) == body);
  CHECK(crucible::glm5next::detail::ReadConfigJsonBounded(valid.string()) == body);
  CHECK(crucible::glm5next::detail::ReadConfigJsonBounded(sym.string()) == body);

  // Empty file fails in hy4flash::ReadConfig.
  const fs::path empty = tmp.path / "empty.json";
  WriteBytes(empty, "", 0);
  CHECK(ThrowsAny([&] { (void)crucible::hy4flash::ReadConfig(empty.string()); }));

  // Oversized > 1 MiB fails in hy4flash::ReadConfig.
  const fs::path over1m = tmp.path / "over1m.json";
  const std::string big1m((size_t(1) << 20) + 1u, ' ');
  WriteBytes(over1m, big1m.data(), big1m.size());
  CHECK(ThrowsAny([&] { (void)crucible::hy4flash::ReadConfig(over1m.string()); }));

  // Oversized > 4 MiB fails in glm5next::detail::ReadConfigJsonBounded.
  const fs::path over4m = tmp.path / "over4m.json";
  const std::string big4m((size_t(4) << 20) + 1u, ' ');
  WriteBytes(over4m, big4m.data(), big4m.size());
  CHECK(ThrowsAny([&] { (void)crucible::glm5next::detail::ReadConfigJsonBounded(over4m.string()); }));

  // Directory fails in both.
  CHECK(ThrowsAny([&] { (void)crucible::hy4flash::ReadConfig(tmp.path.string()); }));
  CHECK(ThrowsAny([&] { (void)crucible::glm5next::detail::ReadConfigJsonBounded(tmp.path.string()); }));

  // FIFO must fail fast without blocking in both.
  const fs::path fifo = tmp.path / "config_fifo.json";
  assert(::mkfifo(fifo.c_str(), 0600) == 0);
  ::alarm(5);
  CHECK(ThrowsAny([&] { (void)crucible::hy4flash::ReadConfig(fifo.string()); }));
  CHECK(ThrowsAny([&] { (void)crucible::glm5next::detail::ReadConfigJsonBounded(fifo.string()); }));
  ::alarm(0);
}

void TestShortHeaderUnderflowGuards() {
  ScopedTempDir tmp("/tmp/crucible-hdr-guard");

  // Physical <8-byte files fail cleanly through path APIs.
  for (size_t sz : {size_t(0), size_t(4), size_t(7)}) {
    const fs::path p = tmp.path / ("short_" + std::to_string(sz) + ".safetensors");
    std::vector<uint8_t> raw(sz, 0x02u);
    WriteBytes(p, raw.data(), raw.size());
    CHECK(ThrowsAny([&] { (void)crucible::inkling2::ReadDFlashSafetensorsHeader(p.string()); }));
    CHECK(ThrowsAny([&] { (void)crucible::muse_glimmer::ReadDFlashSafetensorsHeader(p.string()); }));
    crucible::hy4flash::Hy4FlashConfig cfg;
    CHECK(ThrowsAny([&] { crucible::hy4flash::CheckTableMetadata(p, cfg); }));
  }

  // Synthetic 16-byte valid header file [le64(2), '{', '}'] paired with ScopedFd.size = 4 (< 8).
  // Without an explicit f.size < 8 guard, `f.size - 8` underflows to UINT64_MAX - 3.
  const fs::path hdr_file = tmp.path / "tiny_hdr.safetensors";
  uint8_t bytes[16]{};
  bytes[0] = 2;  // le64 header length = 2
  bytes[8] = '{';
  bytes[9] = '}';
  WriteBytes(hdr_file, bytes, sizeof(bytes));

  // hy4flash/engram.h: ReadHeaderJson must throw instead of returning "{}" via unsigned underflow.
  {
    crucible::hy4flash::engram_detail::ScopedFd f;
    f.fd = ::open(hdr_file.c_str(), O_RDONLY | O_CLOEXEC);
    assert(f.fd >= 0);
    f.size = 4;
    CHECK(ThrowsAny([&] { (void)crucible::hy4flash::engram_detail::ReadHeaderJson(f, 1u << 20); }));
  }

  // muse_glimmer/dflash_pack.h: ReadHeaderFromFd must reject at header-length check before allocating/parsing JSON.
  {
    crucible::muse_glimmer::dflash_detail::ScopedFd f;
    f.fd = ::open(hdr_file.c_str(), O_RDONLY | O_CLOEXEC);
    assert(f.fd >= 0);
    f.size = 4;
    bool saw_bad_header_len = false;
    try {
      (void)crucible::muse_glimmer::dflash_detail::ReadHeaderFromFd(f, hdr_file.string());
    } catch (const std::runtime_error& e) {
      saw_bad_header_len = std::string(e.what()).find("bad header length") != std::string::npos;
    }
    CHECK(saw_bad_header_len);
  }

  // inkling2/dflash_pack.h: ReadHeaderFromFd must reject at header-length check before allocating/parsing JSON.
  {
    crucible::inkling2::dflash_detail::ScopedFd f;
    f.fd = ::open(hdr_file.c_str(), O_RDONLY | O_CLOEXEC);
    assert(f.fd >= 0);
    f.size = 4;
    bool saw_bad_header_len = false;
    try {
      (void)crucible::inkling2::dflash_detail::ReadHeaderFromFd(f, hdr_file.string());
    } catch (const std::runtime_error& e) {
      saw_bad_header_len = std::string(e.what()).find("bad header length") != std::string::npos;
    }
    CHECK(saw_bad_header_len);
  }
}

void TestStagingHelperEdges() {
  StagingFixtures fx;
  const fs::path inside_file = fx.real_sub / "edge.rgb";
  const fs::path outside_file = fx.outside.path / "edge.rgb";
  WriteBytes(inside_file, "abc", 3);
  WriteBytes(outside_file, "abc", 3);

  {
    TempDirVar unset_tmp(nullptr);
    CHECK(!crucible::SplitStagingPath("").has_value());
    CHECK(!crucible::SplitStagingPath("relative/a.rgb").has_value());
    CHECK(!crucible::SplitStagingPath("/tmp").has_value());
    CHECK(!crucible::SplitStagingPath("/dev/shm").has_value());
    CHECK(!crucible::SplitStagingPath("/tmpx/a.rgb").has_value());
    std::string nul_path = "/tmp/a";
    nul_path.push_back('\0');
    nul_path += "b.rgb";
    CHECK(!crucible::SplitStagingPath(nul_path).has_value());
    CHECK(crucible::OpenBelowStaging(nul_path).Get() < 0);

    struct stat sb{};
    auto ok_fd = crucible::OpenBelowStaging(inside_file.string(), &sb);
    CHECK(ok_fd.Get() >= 0 && S_ISREG(sb.st_mode) && sb.st_size == 3);

    // Repeated slashes inside /tmp remain confined and open the same file.
    const std::string dup_slash = "/tmp//" + inside_file.string().substr(5);
    CHECK(crucible::OpenBelowStaging(dup_slash).Get() >= 0);

    // TMPDIR="/" grants no confinement and must not allow outside files.
    TempDirVar root_tmp("/");
    CHECK(!crucible::SplitStagingPath(outside_file.string()).has_value());
    CHECK(crucible::OpenBelowStaging(outside_file.string()).Get() < 0);
    CHECK(crucible::OpenBelowStaging(inside_file.string()).Get() >= 0);
  }

  // Symlinked TMPDIR root itself is allowed (operator-selected staging directory).
  {
    const fs::path link_root = fx.inside.path / "link_root";
    fs::create_symlink(fx.outside.path, link_root);
    TempDirVar sym_tmp(link_root.c_str());
    CHECK(crucible::OpenBelowStaging((link_root / "edge.rgb").string()).Get() >= 0);
  }
}

}  // namespace

int main() {
  TestStagingHelperEdges();
  TestAllSixVisionFamilies();
  TestShortHeaderUnderflowGuards();
  TestBoundedConfigReaders();
  if (g_failures != 0) {
    std::fprintf(stderr, "pixel_staging_test: %d failures\n", g_failures);
    return 1;
  }
  std::puts("pixel_staging_test: ok");
  return 0;
}
