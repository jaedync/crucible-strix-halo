// Opt-in per-phase MoE router bias delta sidecar for Mistral 5 Nano (NemoChonk):
// safetensors format crucible.router_bias.1 (float32[28, 512] = 57,344 bytes),
// fail-closed parsing/validation, SHA-256 provenance, and load-time pre-addition.
#pragma once

#include "schema.h"
#include "../../layers/ablation_core.h"
#include "../../switches.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace crucible::nemochonk {

inline constexpr std::string_view kRouterBiasFormat = "crucible.router_bias.1";
inline constexpr std::string_view kRouterBiasFamily = "nemochonk";
inline constexpr std::string_view kRouterBiasTensorName = "router_bias_delta";
inline constexpr size_t kRouterBiasFloats = size_t(kMoe) * size_t(kExperts);
inline constexpr size_t kRouterBiasPayloadBytes = kRouterBiasFloats * sizeof(float);
inline constexpr size_t kRouterBiasMaxHeaderBytes = 16384;
inline constexpr size_t kRouterBiasMaxBytes = size_t(256) << 10;
inline constexpr float kRouterBiasMaxAbs = 1000.0f;

static_assert(kRouterBiasFloats == 14336);
static_assert(kRouterBiasPayloadBytes == 57344);

struct NemoRouterBiasError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

struct NemoRouterBiasSet {
  std::string sha256;
  std::vector<float> delta;  // row-major [kMoe, kExperts]
  size_t nonzero_count = 0;

  bool AllZero() const noexcept { return nonzero_count == 0; }
  const float* Layer(int moe_layer) const {
    if (moe_layer < 0 || moe_layer >= kMoe || delta.size() != kRouterBiasFloats) {
      throw NemoRouterBiasError("invalid MoE layer index for router bias");
    }
    return delta.data() + size_t(moe_layer) * size_t(kExperts);
  }
};

namespace router_bias_detail {

[[noreturn]] inline void Reject(const std::string& reason) {
  throw NemoRouterBiasError("nemochonk router bias file: " + reason);
}

inline std::vector<uint8_t> ReadBoundedBytes(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) {
    Reject("cannot open " + path + ": " + std::strerror(errno));
  }
  struct stat st_info {};
  if (::fstat(fd, &st_info) != 0) {
    const int err = errno;
    ::close(fd);
    Reject("cannot stat " + path + ": " + std::strerror(err));
  }
  if (!S_ISREG(st_info.st_mode)) {
    ::close(fd);
    Reject(path + " must be a regular file");
  }
  if (st_info.st_size < 0 || uint64_t(st_info.st_size) > kRouterBiasMaxBytes) {
    ::close(fd);
    Reject(path + " exceeds maximum sidecar size (" + std::to_string(kRouterBiasMaxBytes) + " bytes)");
  }
  FILE* f = ::fdopen(fd, "rb");
  if (!f) {
    const int err = errno;
    ::close(fd);
    Reject("cannot open stream for " + path + ": " + std::strerror(err));
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(st_info.st_size));
  const size_t got = bytes.empty() ? 0 : std::fread(bytes.data(), 1, bytes.size(), f);
  const int err = std::ferror(f);
  std::fclose(f);
  if (err || got != bytes.size()) {
    Reject("failed to read " + path);
  }
  return bytes;
}

}  // namespace router_bias_detail

// Parses and strictly validates a crucible.router_bias.1 safetensors sidecar.
inline NemoRouterBiasSet ParseNemoRouterBias(const std::vector<uint8_t>& bytes) {
  using router_bias_detail::Reject;
  if (bytes.size() > kRouterBiasMaxBytes) {
    Reject("file exceeds maximum sidecar size");
  }
  if (bytes.size() < 8) {
    Reject("file is too short for a safetensors header");
  }
  uint64_t hlen = 0;
  for (int i = 0; i < 8; ++i) hlen |= uint64_t(bytes[size_t(i)]) << (8 * i);
  if (hlen < 2 || hlen > kRouterBiasMaxHeaderBytes || hlen > bytes.size() - 8) {
    Reject("header length is invalid or exceeds limits");
  }
  const uint8_t* payload = bytes.data() + 8 + hlen;
  const uint64_t payload_bytes = bytes.size() - 8 - hlen;
  if (payload_bytes != kRouterBiasPayloadBytes) {
    Reject("payload size must be " + std::to_string(kRouterBiasPayloadBytes) + " bytes, got " +
           std::to_string(payload_bytes));
  }

  std::string format;
  std::string family;
  bool has_metadata = false;
  bool has_family = false;
  bool has_tensor = false;
  std::vector<int64_t> offsets;

  try {
    st::Scanner sc(std::string_view(reinterpret_cast<const char*>(bytes.data() + 8), size_t(hlen)),
                   "nemochonk_router_bias", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
        if (has_metadata) Reject("duplicate __metadata__");
        has_metadata = true;
        sc.Expect('{');
        while (!sc.Peek('}')) {
          const std::string mk = sc.Str();
          sc.Expect(':');
          if (mk == "format") {
            if (!sc.Peek('"')) Reject("metadata format must be a string");
            format = sc.Str();
          } else if (mk == "family") {
            if (!sc.Peek('"')) Reject("metadata family must be a string");
            family = sc.Str();
            has_family = true;
          } else {
            sc.Skip();
          }
          sc.Separator('}');
        }
        sc.Expect('}');
        sc.Separator('}');
        continue;
      }
      if (name != kRouterBiasTensorName) {
        Reject("unexpected tensor " + name);
      }
      if (has_tensor) {
        Reject("duplicate tensor " + name);
      }
      has_tensor = true;
      std::string dtype;
      std::vector<int64_t> shape;
      unsigned fields = 0;
      sc.Expect('{');
      while (!sc.Peek('}')) {
        const std::string key = sc.Str();
        sc.Expect(':');
        if (key == "dtype") {
          dtype = sc.Str();
          fields |= 1;
        } else if (key == "shape") {
          shape = sc.IntArray();
          fields |= 2;
        } else if (key == "data_offsets") {
          offsets = sc.IntArray();
          fields |= 4;
        } else {
          sc.Skip();
        }
        sc.Separator('}');
      }
      sc.Expect('}');
      if (fields != 7) Reject("missing dtype, shape or data_offsets for " + name);
      if (dtype != "F32") Reject(name + " must be F32, not " + dtype);
      if (shape.size() != 2 || shape[0] != kMoe || shape[1] != kExperts) {
        Reject(name + " must have shape [" + std::to_string(kMoe) + ", " + std::to_string(kExperts) + "]");
      }
      if (offsets.size() != 2 || offsets[0] != 0 || offsets[1] != int64_t(kRouterBiasPayloadBytes)) {
        Reject("data_offsets of " + name + " must be [0, " + std::to_string(kRouterBiasPayloadBytes) + "]");
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const NemoRouterBiasError&) {
    throw;
  } catch (const std::runtime_error& e) {
    Reject(std::string("malformed header: ") + e.what());
  }

  if (!has_metadata || format != kRouterBiasFormat) {
    Reject("metadata format must be " + std::string(kRouterBiasFormat));
  }
  if (has_family && family != kRouterBiasFamily) {
    Reject("metadata family " + family + " does not match " + std::string(kRouterBiasFamily));
  }
  if (!has_tensor) {
    Reject("missing tensor " + std::string(kRouterBiasTensorName));
  }

  NemoRouterBiasSet out;
  out.delta.resize(kRouterBiasFloats);
  std::memcpy(out.delta.data(), payload, kRouterBiasPayloadBytes);
  size_t nz = 0;
  for (size_t i = 0; i < out.delta.size(); ++i) {
    const float v = out.delta[i];
    if (!std::isfinite(v)) {
      Reject("non-finite value at index " + std::to_string(i));
    }
    if (std::fabs(v) > kRouterBiasMaxAbs) {
      Reject("value magnitude exceeds limit at index " + std::to_string(i));
    }
    if (v != 0.0f) ++nz;
  }
  out.nonzero_count = nz;
  out.sha256 = Sha256Hex(bytes.data(), bytes.size());
  return out;
}

inline NemoRouterBiasSet LoadNemoRouterBiasFile(const std::string& path) {
  return ParseNemoRouterBias(router_bias_detail::ReadBoundedBytes(path));
}

// Loads CRUCIBLE_ROUTER_BIAS for NemoChonk. Returns std::nullopt when unset.
// Fail-closed on missing file, bad format, wrong shape, or non-finite values.
inline std::optional<NemoRouterBiasSet> LoadNemoRouterBiasFromEnv(std::string& path_out) {
  path_out.clear();
  const char* path = SwitchText("CRUCIBLE_ROUTER_BIAS");
  if (!path || !*path) return std::nullopt;
  NemoRouterBiasSet set = LoadNemoRouterBiasFile(path);
  path_out = path;
  std::fprintf(stderr, "router_bias (nemochonk): %zu/%zu nonzero entries from %s (sha256 %s)\n",
               set.nonzero_count, kRouterBiasFloats, path, set.sha256.c_str());
  return set;
}

// Pre-adds delta onto base_bias into out[kExperts]. Preserves base_bias bit-for-bit wherever delta == 0.0f.
inline void CombineRouterBiasLayer(const float* base_bias, const float* delta, float* out) {
  for (int e = 0; e < kExperts; ++e) {
    const float d = delta[e];
    const float v = (d == 0.0f) ? base_bias[e] : (base_bias[e] + d);
    if (!std::isfinite(v)) {
      throw NemoRouterBiasError("combined router bias is non-finite at expert " + std::to_string(e));
    }
    out[e] = v;
  }
}

}  // namespace crucible::nemochonk
