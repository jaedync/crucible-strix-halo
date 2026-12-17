// Shared 0-ULP Wave32 Canonical Length-Limited BF16 Exponent-Huffman Codec (host + device metadata).
//
// Pure C++20 header (no HIP runtime dependency) so host unit/fuzz tests compile with GCC/Clang + ASan/UBSan/LSan
// and device kernels (huffman_bf16_gemv.cuh) share identical bit layouts and constants.
//
// BF16 bit decomposition:
//   exp8 = (bf16 >> 7) & 0xFF              (8-bit IEEE exponent, canonical Huffman coded, LMax=11)
//   sm   = ((bf16 >> 8) & 0x80) | (bf16 & 0x7F)  (sign + 7-bit mantissa, stored raw as 1 B/weight)
//
// Superblocking:
//   - Whole-row mode (rows_per_sb == 1) when K >= 2048 (B = K).
//   - Multi-row mode (rows_per_sb > 1) when K < 2048 (K % 64 == 0, e.g. K = 256, 320, 512, 1024 -> B >= 4096),
//     packing rows_per_sb consecutive rows into one continuous 32-lane Huffman bitstream so lane skew stays < 2%.
//
// Safety invariants:
//   - Never compress FP8 weights (BF16 / exact-F16 only).
//   - Never strip F16 mantissa bits: F16 tensors are admitted only when 100% of elements pass bit-exact
//     F16 -> BF16 (RNE) -> F16 round-trip (zero ULP).
//   - Strict admission guard: total packed device blob bytes < raw_bytes.
//   - Load-time 0-ULP self-check verifies decoded rows bit-for-bit against raw BF16 for both S1 and S2 LUTs.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <vector>

namespace crucible::huff_bf16 {

constexpr int kWaveSize = 32;
constexpr int kBf16ChunkWeightsPerLane = 8;
constexpr int kBf16ChunkWeights = kWaveSize * kBf16ChunkWeightsPerLane;  // 256
constexpr int kBf16L1 = 8;
constexpr int kBf16LMax = 11;
constexpr int kBf16S1Entries = 1 << kBf16L1;      // 256 (1 KiB)
constexpr int kBf16LutEntries = 1 << kBf16LMax;   // 2048 (8 KiB)
constexpr int kMaxBf16S2Entries = 1024;           // Proven upper bound for 256-sym L1=8, LMax=11 (<= 127*8 = 1016)
constexpr int kGuardWordRows = 8;                 // 8 guard rows of 32 dwords for 2-deep prefetch lookahead
constexpr size_t kBlobAlign = 256;

// Device-side POD view into one contiguous GPU allocation holding a compressed BF16 matrix.
struct Bf16HuffmanDeviceView {
  const uint32_t* sm_u32x2 = nullptr;     // [M * (K/256) * 32 * 2] (uint2 per lane per 256-chunk)
  const uint8_t* sm_tail = nullptr;       // [M * (K%256)] packed per (row, lane, tail_per_lane), or nullptr
  const uint32_t* huff_words = nullptr;   // [total_word_rows * 32] (includes kGuardWordRows tail guard)
  const uint32_t* sb_word_off = nullptr;  // [num_superblocks] word-row offset in units of 32 dwords
  const uint32_t* lut_u32 = nullptr;      // [2048] S1 LUT: (exp8 << 23) | clen
  const uint32_t* s1_u32 = nullptr;       // [256]  S2 stage-1 LUT (bit 31 = escape)
  const uint32_t* s2_u32 = nullptr;       // [s2_len] S2 stage-2 LUT
  uint64_t huff_total_bytes = 0;          // huff_words.size() * 4
  int M = 0;
  int K = 0;
  int rows_per_sb = 1;
  int num_superblocks = 0;
  int s2_len = 0;
  size_t raw_bytes = 0;
  size_t comp_bytes = 0;

  constexpr bool Valid() const noexcept { return sm_u32x2 != nullptr && huff_words != nullptr && M > 0 && K > 0; }
};

inline constexpr size_t AlignBlob(size_t n) noexcept {
  return (n + kBlobAlign - 1) & ~(kBlobAlign - 1);
}

// Residual broadcast writes y[r * ldy + s * out_hidden + row] += post[r * num_streams + s] * v
// for row in [0, M) and s in [0, num_streams). Disjoint in-bounds writes require out_hidden >= M
// and ldy >= num_streams * out_hidden with a non-null post pointer.
inline constexpr bool IsValidBf16ResidualLayout(int M, int out_hidden, int num_streams, int ldy,
                                                bool has_post) noexcept {
  if (M <= 0 || out_hidden < M || num_streams <= 0 || !has_post) return false;
  return static_cast<int64_t>(ldy) >= static_cast<int64_t>(num_streams) * static_cast<int64_t>(out_hidden);
}

inline constexpr int ChooseBf16SuperblockRows(int K) noexcept {
  if (K >= 2048) return 1;
  if (K <= 0) return 1;
  const int need = (4096 + K - 1) / K;
  int r = 1;
  while (r < need && r < 16) r <<= 1;
  return r;
}

// Live-silicon (gfx1151) admission policy for production Wave32 BF16 Huffman-in-LDS.
// Gates compression strictly to whole-row shapes measured faster than production raw BF16 kernels
// (Bf16HeadGemvKernel, Bf16FusedProj2/4, Bf16OprojSplit4, Bf16SquareSplit4) across R = 1..4:
//   - Rejects multi-row superblocks (K < 2048: 0.41x-0.48x vs prod raw).
//   - Rejects 4 KiB-multiple sm_u32x2 row strides (K % 4096 == 0, e.g. gdn.out/qsa.o K=4096: 0.59x prod).
//   - Rejects small/MALL-resident matrices (< 128 MiB at K=2048) that lose to Bf16HeadGemv/FusedProj
//     (gdn_z 0.76x-0.86x, gdn_qkv/qsa_q 0.92x-0.96x at R=2..4 + unfused launch overhead).
//   - Admits large cold-DRAM head/vocab matrices (>= 128 MiB, > 4x the 32 MiB MALL; never fused;
//     measured 1.04x-1.05x faster than Bf16HeadGemvKernel across R = 1..4, saving ~300 MB on 248K vocab).
//   - Admits wide odd-multiple-of-2048 unfused matrices (K > 2048, K % 2048 == 0, >= 24 MiB, e.g.
//     K=6144 gdn.out measured 1.23x prod / 1.31x ref).
inline constexpr bool ShouldCompressBf16Matrix(int M, int K) noexcept {
  if (M <= 0 || K < 2048 || (K % 256) != 0) return false;
  if ((K % 4096) == 0) return false;
  const uint64_t raw_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(K) * 2ULL;
  if (raw_bytes >= (128ULL << 20)) return true;
  if (K > 2048 && (K % 2048) == 0 && raw_bytes >= (24ULL << 20)) return true;
  return false;
}

inline float BitsToF32Host(uint32_t u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint32_t F32ToBitsHost(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline float DecodeBf16Host(uint16_t u) noexcept {
  return BitsToF32Host(static_cast<uint32_t>(u) << 16);
}

// IEEE-754 RNE float32 -> BF16.
inline uint16_t F32ToBf16RneHost(float f) noexcept {
  uint32_t u = F32ToBitsHost(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// Pure bit-level IEEE-754 binary16 -> float32 (identical across GCC/Clang/architectures).
inline float F16BitsToF32Host(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  if (exp == 0u) {
    if (mant == 0u) return BitsToF32Host(sign);
    // Normalize F16 subnormal into F32 normal.
    uint32_t m = mant;
    int e = -14;
    while ((m & 0x400u) == 0u) {
      m <<= 1;
      --e;
    }
    m &= 0x3FFu;
    const uint32_t f32_exp = static_cast<uint32_t>(e + 127) << 23;
    return BitsToF32Host(sign | f32_exp | (m << 13));
  }
  if (exp == 31u) {
    if (mant == 0u) return BitsToF32Host(sign | 0x7F800000u);
    return BitsToF32Host(sign | 0x7FC00000u | (mant << 13));
  }
  const uint32_t f32_exp = (exp + (127u - 15u)) << 23;
  return BitsToF32Host(sign | f32_exp | (mant << 13));
}

// Pure bit-level IEEE-754 float32 -> binary16 (RNE).
inline uint16_t F32ToF16RneHost(float f) noexcept {
  const uint32_t u = F32ToBitsHost(f);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));  // NaN
  if (abs_u >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);  // Inf / overflow
  if (abs_u < 0x38800000u) {
    // Subnormal or underflow in F16.
    if (abs_u < 0x33000000u) return sign;  // < 2^-25 rounds to signed zero
    const int exp = static_cast<int>(abs_u >> 23) - 127;
    const uint32_t sig = (abs_u & 0x7FFFFFu) | 0x800000u;
    const int shift = (-14 - exp) + 13;  // shift in [14..24]
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem_mask = (1u << shift) - 1u;
    const uint32_t rem = sig & rem_mask;
    uint32_t mant = sig >> shift;
    if (rem > half_bit || (rem == half_bit && (mant & 1u) != 0u)) ++mant;
    return static_cast<uint16_t>(sign | mant);
  }
  const uint32_t exp = ((abs_u >> 23) - (127u - 15u)) << 10;
  const uint32_t mant = (abs_u >> 13) & 0x3FFu;
  const uint32_t rem = abs_u & 0x1FFFu;
  uint32_t h = exp | mant;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) ++h;
  return static_cast<uint16_t>(sign | h);
}

// Strict 0-ULP gate: returns true iff f16_bits -> BF16 (RNE) -> F16 (RNE) equals f16_bits identically.
// Rejects all NaNs and all normal/subnormal values requiring > 7 mantissa bits.
inline bool F16RoundTripsExactThroughBf16(uint16_t f16_bits, uint16_t& bf16_out) noexcept {
  if ((f16_bits & 0x7FFFu) > 0x7C00u) return false;  // reject NaN
  const float f = F16BitsToF32Host(f16_bits);
  const uint16_t bf = F32ToBf16RneHost(f);
  const uint16_t rt = F32ToF16RneHost(DecodeBf16Host(bf));
  if (rt != f16_bits) return false;
  bf16_out = bf;
  return true;
}

// Converts an F16 tensor to BF16 iff 100.00% of elements pass F16RoundTripsExactThroughBf16 (zero ULP).
// Fails fast on the first non-exact element.
inline bool ConvertF16ExactToBf16(const uint16_t* f16_src, size_t count, std::vector<uint16_t>& bf16_out) {
  bf16_out.resize(count);
  for (size_t i = 0; i < count; ++i) {
    uint16_t bf = 0;
    if (!F16RoundTripsExactThroughBf16(f16_src[i], bf)) {
      bf16_out.clear();
      return false;
    }
    bf16_out[i] = bf;
  }
  return true;
}

// Same 0-ULP check reading unaligned bytes (e.g., safetensors mmap payload).
inline bool ConvertF16BytesExactToBf16(const uint8_t* f16_bytes, size_t count, std::vector<uint16_t>& bf16_out) {
  bf16_out.resize(count);
  for (size_t i = 0; i < count; ++i) {
    uint16_t h = 0;
    std::memcpy(&h, f16_bytes + i * 2, sizeof(h));
    uint16_t bf = 0;
    if (!F16RoundTripsExactThroughBf16(h, bf)) {
      bf16_out.clear();
      return false;
    }
    bf16_out[i] = bf;
  }
  return true;
}

inline uint16_t ReconstructBf16BitsHost(uint8_t sm_byte, uint32_t exp8) noexcept {
  const uint16_t s = static_cast<uint16_t>(sm_byte & 0x80u) << 8;
  const uint16_t e = static_cast<uint16_t>(exp8 & 0xFFu) << 7;
  const uint16_t m = static_cast<uint16_t>(sm_byte & 0x7Fu);
  return static_cast<uint16_t>(s | e | m);
}

struct Bf16HuffmanCodebook {
  int l_max = kBf16LMax;
  int l1 = kBf16L1;
  int actual_max_len = 0;
  std::array<uint32_t, 256> code{};
  std::array<uint8_t, 256> len{};
  std::vector<uint32_t> lut_u32;  // [2048]: (exp8 << 23) | clen
  std::vector<uint32_t> s1_u32;   // [256]:  leaf or (0x80000000 | sub_base)
  std::vector<uint32_t> s2_u32;   // [<= 1024]: (exp8 << 23) | clen
};

inline Bf16HuffmanCodebook BuildBf16Codebook(const std::vector<uint64_t>& freq, int l_max = kBf16LMax,
                                             int l1 = kBf16L1) {
  if (freq.size() != 256u) throw std::invalid_argument("BuildBf16Codebook: freq must have 256 entries");
  if (l_max < 8 || l_max > 12) throw std::invalid_argument("BuildBf16Codebook: l_max out of range [8, 12]");
  if (l1 < 1 || l1 >= l_max) l1 = std::max(1, l_max - 3);

  struct Node {
    uint64_t f;
    int min_sym;
    std::vector<int> syms;
    bool operator>(const Node& o) const noexcept {
      if (f != o.f) return f > o.f;
      return min_sym > o.min_sym;
    }
  };

  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
  std::vector<int> active;
  active.reserve(256);
  for (int i = 0; i < 256; ++i) {
    if (freq[i] > 0) {
      pq.push({freq[i], i, {i}});
      active.push_back(i);
    }
  }
  if (active.empty()) throw std::invalid_argument("BuildBf16Codebook: all frequencies are zero");

  std::array<int, 256> lens{};
  if (active.size() == 1u) {
    lens[active[0]] = 1;
  } else {
    while (pq.size() > 1u) {
      Node a = pq.top();
      pq.pop();
      Node b = pq.top();
      pq.pop();
      for (int s : a.syms) lens[s]++;
      for (int s : b.syms) lens[s]++;
      a.syms.insert(a.syms.end(), b.syms.begin(), b.syms.end());
      pq.push({a.f + b.f, std::min(a.min_sym, b.min_sym), std::move(a.syms)});
    }
  }

  std::sort(active.begin(), active.end(), [&](int a, int b) {
    return (freq[a] != freq[b]) ? (freq[a] > freq[b]) : (a < b);
  });

  bool clamped = false;
  for (int s : active) {
    if (lens[s] > l_max) {
      lens[s] = l_max;
      clamped = true;
    }
  }
  if (clamped) {
    const int64_t cap = int64_t(1) << l_max;
    int64_t ksum = 0;
    for (int s : active) ksum += int64_t(1) << (l_max - lens[s]);
    while (ksum > cap) {
      bool moved = false;
      for (int i = static_cast<int>(active.size()) - 1; i >= 0; --i) {
        const int s = active[i];
        if (lens[s] < l_max) {
          ksum -= int64_t(1) << (l_max - lens[s]);
          lens[s]++;
          ksum += int64_t(1) << (l_max - lens[s]);
          moved = true;
          if (ksum <= cap) break;
        }
      }
      if (!moved) throw std::runtime_error("BuildBf16Codebook: Kraft repair failed");
    }
    while (ksum < cap) {
      bool improved = false;
      for (int s : active) {
        if (lens[s] > 1) {
          const int64_t delta = int64_t(1) << (l_max - lens[s]);
          if (ksum + delta <= cap) {
            lens[s]--;
            ksum += delta;
            improved = true;
            break;
          }
        }
      }
      if (!improved) break;
    }
  }

  int64_t kcheck = 0;
  int actual_max = 0;
  for (int s : active) {
    if (lens[s] < 1 || lens[s] > l_max) throw std::runtime_error("BuildBf16Codebook: invalid code length");
    kcheck += int64_t(1) << (l_max - lens[s]);
    actual_max = std::max(actual_max, lens[s]);
  }
  if (kcheck > (int64_t(1) << l_max)) throw std::runtime_error("BuildBf16Codebook: Kraft violation");

  std::vector<int> ordered = active;
  std::sort(ordered.begin(), ordered.end(), [&](int a, int b) {
    return (lens[a] != lens[b]) ? (lens[a] < lens[b]) : (a < b);
  });

  Bf16HuffmanCodebook cb;
  cb.l_max = l_max;
  cb.l1 = l1;
  cb.actual_max_len = actual_max;
  cb.lut_u32.assign(size_t(1) << l_max, 0u);

  uint32_t c = 0;
  int prev_l = 0;
  for (int s : ordered) {
    c <<= (lens[s] - prev_l);
    cb.code[s] = c;
    cb.len[s] = static_cast<uint8_t>(lens[s]);
    const int pad = l_max - lens[s];
    const uint32_t base = c << pad;
    const uint32_t span = 1u << pad;
    const uint32_t entry = (static_cast<uint32_t>(s & 0xFF) << 23) | static_cast<uint32_t>(lens[s] & 0xF);
    for (uint32_t k = 0; k < span; ++k) cb.lut_u32[base + k] = entry;
    ++c;
    prev_l = lens[s];
  }

  // Two-stage hierarchical LUT (stage 1: l1 bits, stage 2: l2 = l_max - l1 bits).
  const int l2 = l_max - l1;
  const uint32_t s1_size = 1u << l1;
  const uint32_t s2_stride = 1u << l2;
  cb.s1_u32.assign(s1_size, 0u);
  cb.s2_u32.clear();

  for (uint32_t p1 = 0; p1 < s1_size; ++p1) {
    const uint32_t full_base = p1 << l2;
    const uint32_t first = cb.lut_u32[full_base];
    const uint32_t first_len = first & 0xFu;
    bool all_short = (first_len >= 1u && first_len <= static_cast<uint32_t>(l1));
    if (all_short) {
      for (uint32_t k = 1; k < s2_stride; ++k) {
        if (cb.lut_u32[full_base + k] != first) {
          all_short = false;
          break;
        }
      }
    }
    if (all_short) {
      cb.s1_u32[p1] = first;
    } else {
      bool any_valid = false;
      for (uint32_t k = 0; k < s2_stride; ++k) {
        if ((cb.lut_u32[full_base + k] & 0xFu) != 0u) {
          any_valid = true;
          break;
        }
      }
      if (!any_valid) continue;
      const uint32_t sub_base = static_cast<uint32_t>(cb.s2_u32.size());
      cb.s1_u32[p1] = 0x80000000u | sub_base;
      for (uint32_t k = 0; k < s2_stride; ++k) cb.s2_u32.push_back(cb.lut_u32[full_base + k]);
    }
  }
  if (cb.s2_u32.empty()) cb.s2_u32.push_back(0u);
  if (cb.s2_u32.size() > static_cast<size_t>(kMaxBf16S2Entries)) {
    throw std::runtime_error("BuildBf16Codebook: stage-2 table exceeded kMaxBf16S2Entries");
  }
  return cb;
}

struct EncodedBf16Matrix {
  int M = 0;
  int K = 0;
  int rows_per_sb = 1;
  int num_superblocks = 0;
  Bf16HuffmanCodebook cb;
  std::vector<uint32_t> sm_u32x2;     // [M * (K/256) * 32 * 2]
  std::vector<uint8_t> sm_tail;       // [M * (K%256)] stored as (row, lane, tail_per_lane)
  std::vector<uint32_t> sb_word_off;  // [num_superblocks] word-row offset in units of 32 dwords
  std::vector<uint32_t> huff_words;   // [total_word_rows * 32] (includes kGuardWordRows guard rows)
  size_t raw_bytes = 0;
  size_t comp_bytes = 0;  // exact aligned single-blob device allocation size
  double bits_per_weight = 0.0;
};

// Exact byte size of one contiguous aligned GPU blob containing all compressed arrays and LUTs.
inline size_t ComputeDeviceBlobBytes(const EncodedBf16Matrix& enc) noexcept {
  size_t off = 0;
  off = AlignBlob(off + enc.sm_u32x2.size() * sizeof(uint32_t));
  if (!enc.sm_tail.empty()) off = AlignBlob(off + enc.sm_tail.size() * sizeof(uint8_t));
  off = AlignBlob(off + enc.huff_words.size() * sizeof(uint32_t));
  off = AlignBlob(off + enc.sb_word_off.size() * sizeof(uint32_t));
  off = AlignBlob(off + enc.cb.lut_u32.size() * sizeof(uint32_t));
  off = AlignBlob(off + enc.cb.s1_u32.size() * sizeof(uint32_t));
  off = AlignBlob(off + enc.cb.s2_u32.size() * sizeof(uint32_t));
  return off;
}

// Packs EncodedBf16Matrix into host staging buffer `dst_host` (size >= ComputeDeviceBlobBytes(enc))
// and populates device pointers relative to `dev_base`.
inline Bf16HuffmanDeviceView PackDeviceBlob(const EncodedBf16Matrix& enc, uint8_t* dst_host, uint8_t* dev_base) {
  const size_t total = ComputeDeviceBlobBytes(enc);
  std::memset(dst_host, 0, total);
  Bf16HuffmanDeviceView v{};
  v.M = enc.M;
  v.K = enc.K;
  v.rows_per_sb = enc.rows_per_sb;
  v.num_superblocks = enc.num_superblocks;
  v.s2_len = static_cast<int>(enc.cb.s2_u32.size());
  v.huff_total_bytes = static_cast<uint64_t>(enc.huff_words.size()) * sizeof(uint32_t);
  v.raw_bytes = enc.raw_bytes;
  v.comp_bytes = total;

  size_t off = 0;
  auto emit = [&](const void* src, size_t bytes) -> const uint8_t* {
    if (bytes > 0) std::memcpy(dst_host + off, src, bytes);
    const uint8_t* dev_p = dev_base + off;
    off = AlignBlob(off + bytes);
    return dev_p;
  };

  v.sm_u32x2 = reinterpret_cast<const uint32_t*>(emit(enc.sm_u32x2.data(), enc.sm_u32x2.size() * sizeof(uint32_t)));
  if (!enc.sm_tail.empty()) {
    v.sm_tail = emit(enc.sm_tail.data(), enc.sm_tail.size() * sizeof(uint8_t));
  }
  v.huff_words =
      reinterpret_cast<const uint32_t*>(emit(enc.huff_words.data(), enc.huff_words.size() * sizeof(uint32_t)));
  v.sb_word_off =
      reinterpret_cast<const uint32_t*>(emit(enc.sb_word_off.data(), enc.sb_word_off.size() * sizeof(uint32_t)));
  v.lut_u32 = reinterpret_cast<const uint32_t*>(emit(enc.cb.lut_u32.data(), enc.cb.lut_u32.size() * sizeof(uint32_t)));
  v.s1_u32 = reinterpret_cast<const uint32_t*>(emit(enc.cb.s1_u32.data(), enc.cb.s1_u32.size() * sizeof(uint32_t)));
  v.s2_u32 = reinterpret_cast<const uint32_t*>(emit(enc.cb.s2_u32.data(), enc.cb.s2_u32.size() * sizeof(uint32_t)));
  return v;
}

// Decodes a single row from EncodedBf16Matrix on host (supports both S1 and S2 LUTs, whole-row and superblock).
inline void DecodeBf16RowHost(const EncodedBf16Matrix& enc, int row, uint16_t* dst_row, bool use_s2 = false) {
  if (row < 0 || row >= enc.M) throw std::out_of_range("DecodeBf16RowHost: row out of range");
  const int sb = row / enc.rows_per_sb;
  const int row0 = sb * enc.rows_per_sb;
  const int target_rr = row - row0;
  const int n_full = enc.K / kBf16ChunkWeights;
  const int tail_pl = (enc.K % kBf16ChunkWeights) / kWaveSize;
  const uint32_t w0 = enc.sb_word_off[sb];
  const uint32_t* hbase = enc.huff_words.data() + static_cast<size_t>(w0) * kWaveSize;
  const size_t total_words = enc.huff_words.size() - static_cast<size_t>(w0) * kWaveSize;

  for (int lane = 0; lane < kWaveSize; ++lane) {
    size_t widx = 0;
    auto next_word = [&]() -> uint32_t {
      const size_t pos = widx * kWaveSize + static_cast<size_t>(lane);
      ++widx;
      return (pos < total_words) ? hbase[pos] : 0u;
    };
    const uint32_t hi_w = next_word();
    const uint32_t lo_w = next_word();
    uint64_t bitbuf = (static_cast<uint64_t>(hi_w) << 32) | lo_w;
    int avail = 64;

    auto ensure_bits = [&]() {
      if (avail <= 32) {
        const uint32_t nw = next_word();
        bitbuf |= static_cast<uint64_t>(nw) << (32 - avail);
        avail += 32;
      }
    };

    auto next_exp = [&]() -> uint32_t {
      ensure_bits();
      uint32_t entry = 0u;
      if (!use_s2) {
        entry = enc.cb.lut_u32[static_cast<uint32_t>(bitbuf >> (64 - enc.cb.l_max))];
      } else {
        entry = enc.cb.s1_u32[static_cast<uint32_t>(bitbuf >> (64 - enc.cb.l1))];
        if ((entry & 0x80000000u) != 0u) {
          const uint32_t sub = entry & 0x7FFFFFFFu;
          const uint32_t low = static_cast<uint32_t>(bitbuf >> (64 - enc.cb.l_max)) &
                               ((1u << (enc.cb.l_max - enc.cb.l1)) - 1u);
          entry = enc.cb.s2_u32[sub + low];
        }
      }
      const uint32_t clen = entry & 0xFu;
      bitbuf <<= clen;
      avail -= static_cast<int>(clen);
      return (entry >> 23) & 0xFFu;
    };

    for (int rr = 0; rr <= target_rr; ++rr) {
      const int cur_row = row0 + rr;
      const size_t row_sm_base = static_cast<size_t>(cur_row) * n_full * kWaveSize;
      for (int g = 0; g < n_full; ++g) {
        const size_t vp = row_sm_base + static_cast<size_t>(g) * kWaveSize + lane;
        const uint32_t smx = enc.sm_u32x2[vp * 2 + 0];
        const uint32_t smy = enc.sm_u32x2[vp * 2 + 1];
        const uint32_t smw[2] = {smx, smy};
        for (int j = 0; j < 8; ++j) {
          const uint32_t exp8 = next_exp();
          if (rr == target_rr) {
            const uint8_t sm = static_cast<uint8_t>((smw[j >> 2] >> ((j & 3) * 8)) & 0xFFu);
            dst_row[g * kBf16ChunkWeights + lane * 8 + j] = ReconstructBf16BitsHost(sm, exp8);
          }
        }
      }
      if (tail_pl > 0) {
        const uint8_t* tptr = enc.sm_tail.data() + (static_cast<size_t>(cur_row) * kWaveSize + lane) * tail_pl;
        for (int j = 0; j < tail_pl; ++j) {
          const uint32_t exp8 = next_exp();
          if (rr == target_rr) {
            dst_row[n_full * kBf16ChunkWeights + lane * tail_pl + j] = ReconstructBf16BitsHost(tptr[j], exp8);
          }
        }
      }
    }
  }
}

// Load-time 0-ULP round-trip verifier: checks boundary rows (0, M/2, M-1) plus strided sample rows
// across both S1 and S2 LUTs. Returns true iff every checked weight is bit-for-bit identical.
inline bool SelfCheckBf16Huffman(const EncodedBf16Matrix& enc, const uint16_t* w_rowmajor) {
  if (enc.M <= 0 || enc.K <= 0) return false;
  std::vector<int> rows;
  rows.reserve(16);
  rows.push_back(0);
  if (enc.M > 1) rows.push_back(enc.M - 1);
  if (enc.M > 2) rows.push_back(enc.M / 2);
  // Check first and last row of several superblocks across the matrix.
  const int step = std::max(1, enc.M / 8);
  for (int r = step; r < enc.M; r += step) rows.push_back(r);
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

  std::vector<uint16_t> dec(static_cast<size_t>(enc.K));
  for (int r : rows) {
    const uint16_t* ref = w_rowmajor + static_cast<size_t>(r) * enc.K;
    DecodeBf16RowHost(enc, r, dec.data(), false);
    if (std::memcmp(dec.data(), ref, static_cast<size_t>(enc.K) * sizeof(uint16_t)) != 0) return false;
    DecodeBf16RowHost(enc, r, dec.data(), true);
    if (std::memcmp(dec.data(), ref, static_cast<size_t>(enc.K) * sizeof(uint16_t)) != 0) return false;
  }
  return true;
}

// Encodes row-major BF16 matrix [M, K] (K multiple of 64, K >= 256) with deterministic parallel workers.
// When enforce_size_guard is true (production default), enforces strict comp_bytes < raw_bytes admission.
// Always runs SelfCheckBf16Huffman before returning true.
inline bool TryEncodeBf16Matrix(const uint16_t* w_rowmajor, int M, int K, EncodedBf16Matrix& out,
                                int num_threads = 1, bool enforce_size_guard = true) {
  out = EncodedBf16Matrix{};
  if (!w_rowmajor || M <= 0 || K < 256 || (K % 64) != 0) return false;
  const int n_full = K / kBf16ChunkWeights;
  const int rem = K % kBf16ChunkWeights;
  const int tail_pl = rem / kWaveSize;  // 0, 2, 4, or 6
  if (tail_pl != 0 && tail_pl != 2 && tail_pl != 4 && tail_pl != 6) return false;

  const size_t n_w = static_cast<size_t>(M) * static_cast<size_t>(K);
  const size_t raw_bytes = n_w * sizeof(uint16_t);
  const int rps = ChooseBf16SuperblockRows(K);
  const int n_sb = (M + rps - 1) / rps;
  const int workers = std::max(1, std::min(num_threads, n_sb));

  // 1. Exponent histogram (parallelized deterministically across workers, exception-safe join).
  std::vector<uint64_t> freq(256, 0);
  if (workers == 1) {
    for (size_t i = 0; i < n_w; ++i) freq[(w_rowmajor[i] >> 7) & 0xFFu]++;
  } else {
    std::vector<std::array<uint64_t, 256>> local_freq(static_cast<size_t>(workers));
    for (auto& lf : local_freq) lf.fill(0);
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(workers));
    struct JoinGuard {
      std::vector<std::thread>& threads;
      ~JoinGuard() {
        for (auto& th : threads) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{ts};
    for (int t = 0; t < workers; ++t) {
      const size_t i0 = (n_w * static_cast<size_t>(t)) / static_cast<size_t>(workers);
      const size_t i1 = (n_w * static_cast<size_t>(t + 1)) / static_cast<size_t>(workers);
      ts.emplace_back([&, t, i0, i1]() noexcept {
        auto& lf = local_freq[static_cast<size_t>(t)];
        for (size_t i = i0; i < i1; ++i) lf[(w_rowmajor[i] >> 7) & 0xFFu]++;
      });
    }
    for (auto& th : ts) th.join();
    for (int t = 0; t < workers; ++t) {
      for (int s = 0; s < 256; ++s) freq[s] += local_freq[static_cast<size_t>(t)][s];
    }
  }

  Bf16HuffmanCodebook cb = BuildBf16Codebook(freq, kBf16LMax, kBf16L1);

  // Fast entropy pre-check before allocating output arrays when size guard is active.
  if (enforce_size_guard) {
    uint64_t total_exp_bits = 0;
    for (int s = 0; s < 256; ++s) total_exp_bits += freq[s] * cb.len[s];
    if (total_exp_bits >= n_w * 8ULL) return false;
  }

  // 2. Allocate SM arrays and per-worker bitstream buffers.
  out.M = M;
  out.K = K;
  out.rows_per_sb = rps;
  out.num_superblocks = n_sb;
  out.cb = std::move(cb);
  out.raw_bytes = raw_bytes;
  out.sm_u32x2.resize(static_cast<size_t>(M) * n_full * kWaveSize * 2);
  if (rem > 0) out.sm_tail.resize(static_cast<size_t>(M) * rem);
  out.sb_word_off.resize(static_cast<size_t>(n_sb));

  struct WorkerPart {
    std::vector<uint32_t> words;
    std::vector<uint32_t> local_off;
    int sb0 = 0;
    int sb1 = 0;
  };
  std::vector<WorkerPart> parts(static_cast<size_t>(workers));

  auto encode_range = [&](int t) {
    WorkerPart& part = parts[static_cast<size_t>(t)];
    part.sb0 = static_cast<int>((static_cast<size_t>(n_sb) * static_cast<size_t>(t)) / static_cast<size_t>(workers));
    part.sb1 =
        static_cast<int>((static_cast<size_t>(n_sb) * static_cast<size_t>(t + 1)) / static_cast<size_t>(workers));
    const int count = part.sb1 - part.sb0;
    part.local_off.resize(static_cast<size_t>(count));
    part.words.reserve(static_cast<size_t>(count) * static_cast<size_t>(rps) * (static_cast<size_t>(K) / 10 + 128));

    std::array<std::vector<uint32_t>, kWaveSize> lane_tmp;
    for (int l = 0; l < kWaveSize; ++l) lane_tmp[l].reserve(static_cast<size_t>(rps) * (K / 128 + 8));

    for (int sb = part.sb0; sb < part.sb1; ++sb) {
      const int row0 = sb * rps;
      const int row_end = std::min(M, row0 + rps);
      part.local_off[static_cast<size_t>(sb - part.sb0)] = static_cast<uint32_t>(part.words.size() / kWaveSize);
      size_t max_w = 4;  // >= 4 dwords so hi_w, lo_w, pref0, pend_w prime stays within superblock

      for (int lane = 0; lane < kWaveSize; ++lane) {
        auto& lvec = lane_tmp[static_cast<size_t>(lane)];
        lvec.clear();
        uint64_t cur = 0;
        int bits_in = 0;

        auto push_sym = [&](uint16_t u) {
          const uint32_t exp8 = (u >> 7) & 0xFFu;
          const uint8_t clen = out.cb.len[exp8];
          cur = (cur << clen) | out.cb.code[exp8];
          bits_in += clen;
          if (bits_in >= 32) {
            bits_in -= 32;
            lvec.push_back(static_cast<uint32_t>(cur >> bits_in));
            cur &= (bits_in == 0 ? 0ULL : ((1ULL << bits_in) - 1ULL));
          }
        };

        for (int r = row0; r < row_end; ++r) {
          const uint16_t* w_row = w_rowmajor + static_cast<size_t>(r) * K;
          const size_t row_sm_base = static_cast<size_t>(r) * n_full * kWaveSize;
          for (int g = 0; g < n_full; ++g) {
            uint8_t s8[8];
            const int k_base = g * kBf16ChunkWeights + lane * 8;
            for (int j = 0; j < 8; ++j) {
              const uint16_t u = w_row[k_base + j];
              s8[j] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
              push_sym(u);
            }
            const size_t vp = row_sm_base + static_cast<size_t>(g) * kWaveSize + lane;
            out.sm_u32x2[vp * 2 + 0] =
                static_cast<uint32_t>(s8[0]) | (static_cast<uint32_t>(s8[1]) << 8) |
                (static_cast<uint32_t>(s8[2]) << 16) | (static_cast<uint32_t>(s8[3]) << 24);
            out.sm_u32x2[vp * 2 + 1] =
                static_cast<uint32_t>(s8[4]) | (static_cast<uint32_t>(s8[5]) << 8) |
                (static_cast<uint32_t>(s8[6]) << 16) | (static_cast<uint32_t>(s8[7]) << 24);
          }
          if (tail_pl > 0) {
            uint8_t* tdst = out.sm_tail.data() + (static_cast<size_t>(r) * kWaveSize + lane) * tail_pl;
            const int k_base = n_full * kBf16ChunkWeights + lane * tail_pl;
            for (int j = 0; j < tail_pl; ++j) {
              const uint16_t u = w_row[k_base + j];
              tdst[j] = static_cast<uint8_t>(((u >> 8) & 0x80u) | (u & 0x7Fu));
              push_sym(u);
            }
          }
        }
        if (bits_in > 0) lvec.push_back(static_cast<uint32_t>(cur << (32 - bits_in)));
        max_w = std::max(max_w, lvec.size());
      }

      const size_t base_idx = part.words.size();
      part.words.resize(base_idx + max_w * kWaveSize, 0u);
      for (int lane = 0; lane < kWaveSize; ++lane) {
        const auto& lvec = lane_tmp[static_cast<size_t>(lane)];
        for (size_t w = 0; w < lvec.size(); ++w) {
          part.words[base_idx + w * kWaveSize + lane] = lvec[w];
        }
      }
    }
  };

  if (workers == 1) {
    encode_range(0);
  } else {
    std::exception_ptr worker_err;
    std::mutex err_mu;
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(workers));
    struct JoinGuard {
      std::vector<std::thread>& threads;
      ~JoinGuard() {
        for (auto& th : threads) {
          if (th.joinable()) th.join();
        }
      }
    } join_guard{ts};
    for (int t = 0; t < workers; ++t) {
      ts.emplace_back([&, t]() {
        try {
          encode_range(t);
        } catch (...) {
          const std::lock_guard<std::mutex> lk(err_mu);
          if (!worker_err) worker_err = std::current_exception();
        }
      });
    }
    for (auto& th : ts) th.join();
    if (worker_err) std::rethrow_exception(worker_err);
  }

  // 3. Deterministic prefix-sum merge of worker word streams + kGuardWordRows tail guard.
  size_t total_words = 0;
  for (const auto& p : parts) total_words += p.words.size();
  const size_t total_word_rows = total_words / kWaveSize;
  if (total_word_rows > 0xFFFFFFFFULL) {
    out = EncodedBf16Matrix{};
    return false;
  }
  out.huff_words.resize(total_words + static_cast<size_t>(kGuardWordRows) * kWaveSize, 0u);

  size_t dst_words = 0;
  for (const auto& p : parts) {
    const uint32_t row_base = static_cast<uint32_t>(dst_words / kWaveSize);
    for (int sb = p.sb0; sb < p.sb1; ++sb) {
      out.sb_word_off[static_cast<size_t>(sb)] = row_base + p.local_off[static_cast<size_t>(sb - p.sb0)];
    }
    if (!p.words.empty()) {
      std::memcpy(out.huff_words.data() + dst_words, p.words.data(), p.words.size() * sizeof(uint32_t));
      dst_words += p.words.size();
    }
  }

  out.comp_bytes = ComputeDeviceBlobBytes(out);
  out.bits_per_weight = static_cast<double>(out.comp_bytes) * 8.0 / static_cast<double>(n_w);

  // Strict admission guard + load-time 0-ULP round-trip verification.
  if ((enforce_size_guard && out.comp_bytes >= out.raw_bytes) || !SelfCheckBf16Huffman(out, w_rowmajor)) {
    out = EncodedBf16Matrix{};
    return false;
  }
  return true;
}

}  // namespace crucible::huff_bf16
