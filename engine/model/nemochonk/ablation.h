// Opt-in runtime abliteration for Mistral 5 Nano (NemoChonk):
// host-side loading, strict validation, SHA-256 pinning, block-to-sublayer mapping,
// and bit-exact CPU FP32/FP64 references for y' = y - sum_{r=0..rank-1} s_r * dot(y, B_r) * B_r.
#pragma once

#include "schema.h"
#include "../../layers/ablation_core.h"
#include "../../switches.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace crucible::nemochonk {

inline constexpr int kNemoBlocks = kGdp + kDsa;  // 40 logical mixer+optional-FFN blocks
inline constexpr int kNemoAblateMaxRank = 4;
inline constexpr float kNemoAblateMaxStrength = 10.f;

// Maps a kPattern sublayer index [0, 72) to its logical Mistral 5 Nano block index [0, 40).
// Each block starts at a mixer ('M' GDP or '*' DSA) and includes its trailing FFN ('-' dense or 'E' MoE).
constexpr int BlockOfLayer(size_t layer_idx) noexcept {
  int block = -1;
  for (size_t i = 0; i <= layer_idx && i < kPattern.size(); ++i) {
    if (kPattern[i] == 'M' || kPattern[i] == '*') ++block;
  }
  return block;
}

static_assert(kNemoBlocks == 40);
static_assert(BlockOfLayer(0) == 0);
static_assert(BlockOfLayer(1) == 0);
static_assert(BlockOfLayer(14) == 8);
static_assert(BlockOfLayer(63) == 35);
static_assert(BlockOfLayer(71) == 39);
static_assert([] {
  // Blocks 8..35 hold 28 mixers ('M'/'*') + 22 MoE layers ('E', two dense writers each) = 72 dense residual writers.
  int writers = 0;
  for (size_t i = 0; i < kPattern.size(); ++i) {
    const int b = BlockOfLayer(i);
    if (b >= 8 && b <= 35) writers += (kPattern[i] == 'E') ? 2 : 1;
  }
  return writers == 72;
}());

struct NemoAblationPin {
  const char* sha256;
  const char* source;
};

// Reviewed NemoChonk sidecars pinned by SHA-256 after live verification.
inline constexpr std::array<NemoAblationPin, 1> kNemoAblationPins{{
    {
        "29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b",
        "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored@ebe02149e9b716be26b00563031bbeed35c69ba2 abliteration_edit.safetensors",
    },
}};

inline const NemoAblationPin* FindNemoAblationPin(const std::string& sha256) noexcept {
  for (const NemoAblationPin& pin : kNemoAblationPins) {
    if (sha256 == pin.sha256) return &pin;
  }
  return nullptr;
}

struct NemoBlockEdit {
  int block = 0;
  int rank = 0;
  std::array<float, kNemoAblateMaxRank> strength{};
  // Row-major [rank, kWidth]: basis[r * kWidth + d] = B[d, r].
  std::vector<float> basis;
};

struct NemoAblationSet {
  std::string sha256;
  const NemoAblationPin* pin = nullptr;
  std::vector<NemoBlockEdit> blocks;  // sorted by block index

  int MaxRank() const noexcept {
    int r = 0;
    for (const NemoBlockEdit& b : blocks) r = std::max(r, b.rank);
    return r;
  }

  size_t SublayerCount() const noexcept {
    std::array<bool, kNemoBlocks> edited{};
    for (const NemoBlockEdit& b : blocks) {
      if (b.block >= 0 && b.block < kNemoBlocks) edited[size_t(b.block)] = true;
    }
    size_t count = 0;
    for (size_t i = 0; i < kPattern.size(); ++i) {
      if (edited[size_t(BlockOfLayer(i))]) ++count;
    }
    return count;
  }
};

namespace nemo_ablation_detail {

[[noreturn]] inline void Reject(const std::string& reason) {
  throw std::invalid_argument("nemochonk ablation file: " + reason);
}

// Parses "B.<block>" or "s.<block>" with canonical integer block in [0, kNemoBlocks).
inline bool SplitNemoKey(const std::string& name, char& kind, int& block) {
  if (name.size() < 3 || (name[0] != 'B' && name[0] != 's') || name[1] != '.') return false;
  const std::string_view digits(name.data() + 2, name.size() - 2);
  if (digits.empty() || digits.size() > 2) return false;
  if (digits.size() > 1 && digits[0] == '0') return false;
  int v = 0;
  for (char c : digits) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + (c - '0');
  }
  if (v < 0 || v >= kNemoBlocks) return false;
  kind = name[0];
  block = v;
  return true;
}

}  // namespace nemo_ablation_detail

// Parses and strictly validates a NemoChonk per-block orthonormal basis sidecar (B.<block> [3072, R], s.<block> [R]).
inline NemoAblationSet ParseNemoAblation(const std::vector<uint8_t>& bytes) {
  using nemo_ablation_detail::Reject;
  if (bytes.size() < 8) Reject("file is too short for a safetensors header");
  uint64_t hlen = 0;
  for (int i = 0; i < 8; ++i) hlen |= uint64_t(bytes[i]) << (8 * i);
  if (hlen > bytes.size() - 8) Reject("header length exceeds the file size");
  const uint8_t* payload = bytes.data() + 8 + hlen;
  const uint64_t payload_bytes = bytes.size() - 8 - hlen;

  struct RawBlock {
    int rank = 0;
    std::vector<float> b_col_major;  // [kWidth, rank]
    std::vector<float> s_vals;       // [rank] or [1] (scalar broadcast)
    bool has_b = false;
    bool has_s = false;
  };
  std::map<int, RawBlock> found;

  try {
    st::Scanner sc(std::string_view(reinterpret_cast<const char*>(bytes.data() + 8), size_t(hlen)),
                   "nemochonk_ablation", true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string name = sc.Str();
      sc.Expect(':');
      if (name == "__metadata__") {
        sc.Skip();
        sc.Separator('}');
        continue;
      }
      char kind = 0;
      int block = -1;
      if (!nemo_ablation_detail::SplitNemoKey(name, kind, block)) Reject("unexpected tensor " + name);
      std::string dtype;
      std::vector<int64_t> shape, offsets;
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

      int64_t elems = 0;
      auto& slot = found[block];
      if (kind == 'B') {
        if (slot.has_b) Reject("duplicate tensor " + name);
        if (shape.size() != 2 || shape[0] != kWidth || shape[1] < 1 || shape[1] > kNemoAblateMaxRank) {
          Reject(name + " must have shape [3072, R] with R in 1.." + std::to_string(kNemoAblateMaxRank));
        }
        slot.rank = static_cast<int>(shape[1]);
        elems = int64_t(kWidth) * shape[1];
      } else {
        if (slot.has_s) Reject("duplicate tensor " + name);
        if (shape.empty()) {
          elems = 1;
        } else if (shape.size() == 1 && shape[0] >= 1 && shape[0] <= kNemoAblateMaxRank) {
          elems = shape[0];
        } else {
          Reject(name + " must be scalar [] or 1D [R] with R in 1.." + std::to_string(kNemoAblateMaxRank));
        }
      }
      if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0] ||
          uint64_t(offsets[1]) > payload_bytes ||
          uint64_t(offsets[1]) - uint64_t(offsets[0]) != uint64_t(elems) * sizeof(float)) {
        Reject("data_offsets of " + name + " lie outside the payload or do not match the shape");
      }
      std::vector<float> vals(static_cast<size_t>(elems));
      std::memcpy(vals.data(), payload + offsets[0], static_cast<size_t>(elems) * sizeof(float));
      for (float v : vals) {
        if (!std::isfinite(v)) Reject(name + " has a non-finite value");
      }
      if (kind == 'B') {
        slot.b_col_major = std::move(vals);
        slot.has_b = true;
      } else {
        for (float v : vals) {
          if (v < 0.f || v > kNemoAblateMaxStrength) {
            Reject(name + " has strength outside [0, " + std::to_string(int(kNemoAblateMaxStrength)) + "]");
          }
        }
        slot.s_vals = std::move(vals);
        slot.has_s = true;
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::runtime_error& e) {
    Reject(std::string("malformed header: ") + e.what());
  }

  if (found.empty()) Reject("the file has no ablation blocks");

  NemoAblationSet out;
  out.blocks.reserve(found.size());
  for (auto& [block, raw] : found) {
    const std::string where = "block " + std::to_string(block);
    if (!raw.has_b || !raw.has_s) Reject(where + " needs both B." + std::to_string(block) + " and s." + std::to_string(block));
    if (raw.s_vals.size() != 1 && raw.s_vals.size() != size_t(raw.rank)) {
      Reject(where + ": s length does not match B rank " + std::to_string(raw.rank));
    }

    NemoBlockEdit edit;
    edit.block = block;
    edit.rank = raw.rank;
    for (int r = 0; r < raw.rank; ++r) {
      edit.strength[size_t(r)] = raw.s_vals.size() == 1 ? raw.s_vals[0] : raw.s_vals[size_t(r)];
    }
    // Transpose [kWidth, rank] -> row-major [rank, kWidth] for coalesced reads on GPU and CPU.
    edit.basis.resize(size_t(raw.rank) * size_t(kWidth));
    for (int d = 0; d < kWidth; ++d) {
      for (int r = 0; r < raw.rank; ++r) {
        edit.basis[size_t(r) * size_t(kWidth) + size_t(d)] = raw.b_col_major[size_t(d) * size_t(raw.rank) + size_t(r)];
      }
    }
    // Verify column orthonormality: B^T B = I_rank within kAblationUnitTolerance.
    for (int r0 = 0; r0 < raw.rank; ++r0) {
      const float* v0 = edit.basis.data() + size_t(r0) * size_t(kWidth);
      for (int r1 = r0; r1 < raw.rank; ++r1) {
        const float* v1 = edit.basis.data() + size_t(r1) * size_t(kWidth);
        double dot = 0.0;
        for (int d = 0; d < kWidth; ++d) dot += double(v0[d]) * double(v1[d]);
        if (r0 == r1) {
          if (std::fabs(std::sqrt(dot) - 1.0) > kAblationUnitTolerance) {
            Reject(where + ": column " + std::to_string(r0) + " of B is not a unit vector");
          }
        } else {
          if (std::fabs(dot) > kAblationUnitTolerance) {
            Reject(where + ": columns " + std::to_string(r0) + " and " + std::to_string(r1) +
                   " of B are not orthogonal");
          }
        }
      }
    }
    out.blocks.push_back(std::move(edit));
  }
  return out;
}

inline NemoAblationSet LoadNemoAblationFile(const std::string& path, bool allow_unpinned = false) {
  const std::vector<uint8_t> bytes = ReadAblationFileBytes(path);
  const std::string sha = Sha256Hex(bytes.data(), bytes.size());
  const NemoAblationPin* pin = FindNemoAblationPin(sha);
  if (!pin && !allow_unpinned) {
    throw std::invalid_argument("ablation file " + path + " has sha256 " + sha +
                                ", which is not a reviewed sidecar (see kNemoAblationPins in engine/model/nemochonk/ablation.h)");
  }
  NemoAblationSet set = ParseNemoAblation(bytes);
  set.sha256 = sha;
  set.pin = pin;
  return set;
}

// Dedicated exception for NemoChonk ablation loading/config failures so FFI error attribution
// stays scoped to CRUCIBLE_ABLATE without catching unrelated std::invalid_argument exceptions.
struct NemoAblationError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// Loads CRUCIBLE_ABLATE / CRUCIBLE_ABLATE_MODE for NemoChonk. Returns std::nullopt when unset.
// Fail-closed on invalid CRUCIBLE_ABLATE_MODE, missing file, bad format, or unpinned SHA-256.
inline std::optional<NemoAblationSet> LoadNemoAblationFromEnv(bool& request_mode, std::string& path_out) {
  request_mode = false;
  path_out.clear();
  const char* path = SwitchText("CRUCIBLE_ABLATE");
  const char* mode = SwitchText("CRUCIBLE_ABLATE_MODE");
  if (mode && *mode) {
    if (std::string_view(mode) != "request") {
      throw NemoAblationError("CRUCIBLE_ABLATE_MODE must be request (or unset for process-wide ablation)");
    }
    if (!path || !*path) {
      throw NemoAblationError("CRUCIBLE_ABLATE_MODE=request needs CRUCIBLE_ABLATE=FILE");
    }
    request_mode = true;
  }
  if (!path || !*path) return std::nullopt;
  const char* any = SwitchText("CRUCIBLE_ABLATE_ANY_CHECKPOINT");
  const bool allow_unpinned = any && std::string_view(any) == "1";
  NemoAblationSet set;
  try {
    set = LoadNemoAblationFile(path, allow_unpinned);
  } catch (const std::invalid_argument& e) {
    throw NemoAblationError(e.what());
  }
  path_out = path;
  if (!set.pin && allow_unpinned) {
    std::fprintf(stderr, "CRUCIBLE_ABLATE_ANY_CHECKPOINT=1: NemoChonk sidecar pin check skipped (measurement only)\n");
  }
  std::fprintf(stderr, "ablation (nemochonk): %zu blocks (%zu sublayers, max_rank=%d) from %s (sha256 %s%s%s)%s\n",
               set.blocks.size(), set.SublayerCount(), set.MaxRank(), path, set.sha256.c_str(),
               set.pin ? ", " : "", set.pin ? set.pin->source : "", request_mode ? ", per request" : "");
  return set;
}

// Exact bit-for-bit CPU FP32 dot product matching WideBody's 256-thread, 8-wave reduction tree:
// thread t in [0, 256) accumulates col = t + i * 256 (i = 0..11) with fmaf,
// wave32 shfl_down reduction, then wave partials 0..7 summed in order.
inline float NemoAblateDotCpu(const float* y, const float* basis_row) noexcept {
  constexpr int kThreads = 256;
  constexpr int kCount = kWidth / kThreads;
  static_assert(kWidth % kThreads == 0);
  float lanes[kThreads]{};
  for (int t = 0; t < kThreads; ++t) {
    float acc = 0.f;
    for (int i = 0; i < kCount; ++i) {
      const int col = t + i * kThreads;
      acc = std::fmaf(y[col], basis_row[col], acc);
    }
    lanes[t] = acc;
  }
  float total = 0.f;
  for (int base = 0; base < kThreads; base += 32) {
    for (int d = 16; d > 0; d >>= 1) {
      for (int lane = 0; lane < d; ++lane) {
        lanes[base + lane] = lanes[base + lane] + lanes[base + lane + d];
      }
    }
    total = total + lanes[base];
  }
  return total;
}

// Bit-exact CPU FP32 reference for in-place per-block rank-R orthonormal projection:
//   for k in 0..rank-1: y <- y - (s[k] * dot(y, B_k)) * B_k
// Because B^T B = I_rank (verified on load), sequential orthonormal projection matches
// y - B diag(s) B^T y while reading each B_k only once on GPU. Any k with strength[k] == 0.f
// is skipped so s == 0 leaves y bit-identical.
inline void AblateNemoRowCpu(float* y, const float* basis, const float* strength, int rank) noexcept {
  if (!y || !basis || !strength || rank <= 0) return;
  for (int k = 0; k < rank; ++k) {
    if (strength[k] == 0.f) continue;
    const float* bk = basis + size_t(k) * size_t(kWidth);
    const float coeff = strength[k] * NemoAblateDotCpu(y, bk);
    for (int d = 0; d < kWidth; ++d) {
      y[d] = std::fmaf(-coeff, bk[d], y[d]);
    }
  }
}

inline void AblateNemoBatchCpu(float* y, int rows, const float* basis, const float* strength, int rank,
                               uint64_t stock_mask) noexcept {
  if (!y || !basis || !strength || rows <= 0 || rank <= 0) return;
  for (int r = 0; r < rows; ++r) {
    if (r < 64 && ((stock_mask >> r) & 1ull)) continue;
    AblateNemoRowCpu(y + size_t(r) * size_t(kWidth), basis, strength, rank);
  }
}

// FP64 mathematical reference for linearity checks against W' = W - B diag(s) B^T W.
inline void AblateNemoRowFp64(const float* y, const float* basis, const float* strength, int rank, double* out) {
  std::array<double, kNemoAblateMaxRank> coeff{};
  for (int k = 0; k < rank; ++k) {
    double dot = 0.0;
    const float* bk = basis + size_t(k) * size_t(kWidth);
    for (int d = 0; d < kWidth; ++d) dot += double(y[d]) * double(bk[d]);
    coeff[size_t(k)] = double(strength[k]) * dot;
  }
  for (int d = 0; d < kWidth; ++d) {
    double v = double(y[d]);
    for (int k = 0; k < rank; ++k) {
      v -= coeff[size_t(k)] * double(basis[size_t(k) * size_t(kWidth) + size_t(d)]);
    }
    out[d] = v;
  }
}

}  // namespace crucible::nemochonk
