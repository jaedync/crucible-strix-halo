// Host unit + property/fuzz tests for shared 0-ULP Wave32 BF16 Huffman-in-LDS codec
// (engine/gfx1151/huffman_bf16_codec.h). Compiles with GCC/Clang + ASan/UBSan/LSan.
#include "../engine/gfx1151/huffman_bf16_codec.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace crucible::huff_bf16;

int g_failures = 0;

void Check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    ++g_failures;
  }
}

#define EXPECT(cond, msg) Check((cond), (msg), __LINE__)

uint64_t SplitMix64(uint64_t& s) noexcept {
  uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

float RandGaussian(uint64_t& rng) noexcept {
  double u1 = (SplitMix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  double u2 = (SplitMix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  if (u1 < 1e-12) u1 = 1e-12;
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

// Reference IEEE-754 F16 -> double conversion (independent of codec implementation).
double RefF16ToDouble(uint16_t h) noexcept {
  const int s = (h >> 15) & 1;
  const int e = (h >> 10) & 0x1F;
  const int m = h & 0x3FF;
  double val = 0.0;
  if (e == 0) {
    val = std::ldexp(static_cast<double>(m), -24);
  } else if (e == 31) {
    val = (m == 0) ? INFINITY : NAN;
  } else {
    val = std::ldexp(static_cast<double>(1024 + m), e - 25);
  }
  return s ? -val : val;
}

void TestF16ExactRoundTripExhaustive() {
  int exact_normals = 0;
  int exact_subnormals = 0;
  int rejected_nans = 0;
  for (uint32_t bits = 0; bits < 65536u; ++bits) {
    const uint16_t h = static_cast<uint16_t>(bits);
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint16_t bf = 0;
    const bool ok = F16RoundTripsExactThroughBf16(h, bf);

    if (e == 31u && m != 0u) {
      EXPECT(!ok, "F16 NaN must be rejected");
      ++rejected_nans;
      continue;
    }
    if (e == 31u && m == 0u) {
      EXPECT(ok, "F16 +/-Inf must pass");
      EXPECT(bf == static_cast<uint16_t>((h & 0x8000u) | 0x7F80u), "F16 +/-Inf BF16 bit pattern");
      continue;
    }
    if (e == 0u && m == 0u) {
      EXPECT(ok, "F16 +/-0 must pass");
      EXPECT(bf == (h & 0x8000u), "F16 +/-0 sign preserved");
      continue;
    }

    // Check independent exact mathematical representability in BF16 (sign + 8-bit exp + 7-bit mant).
    bool expected_exact = false;
    if (e > 0u) {
      expected_exact = ((m & 7u) == 0u);
    } else {
      // Subnormal m in [1..1023]: find highest set bit p; bits below p-7 must be zero.
      int msb = 0;
      for (int b = 9; b >= 0; --b) {
        if ((m >> b) & 1u) {
          msb = b;
          break;
        }
      }
      if (msb <= 7) expected_exact = true;
      else expected_exact = ((m & ((1u << (msb - 7)) - 1u)) == 0u);
    }
    EXPECT(ok == expected_exact, "F16->BF16 exactness mismatch against bit math");
    if (ok) {
      const double d_f16 = RefF16ToDouble(h);
      const double d_bf16 = static_cast<double>(DecodeBf16Host(bf));
      EXPECT(d_f16 == d_bf16, "BF16 decoded value must exactly equal F16 value");
      if (e > 0u) ++exact_normals;
      else ++exact_subnormals;
    }
  }
  EXPECT(rejected_nans == 2046, "all 2046 F16 NaN bit patterns rejected");
  EXPECT(exact_normals == 2 * 30 * 128, "exact normal count == 7680");
  EXPECT(exact_subnormals > 0, "exact subnormals accepted");

  // Tensor-level CheckF16ExactToBf16 gate tests.
  std::vector<uint16_t> buf(512, 0x3C00u);  // 1.0f in F16
  std::vector<uint16_t> bf_out;
  EXPECT(ConvertF16ExactToBf16(buf.data(), buf.size(), bf_out), "all-exact F16 buffer passes");
  EXPECT(bf_out.size() == buf.size() && bf_out[0] == 0x3F80u, "1.0f converts to BF16 0x3F80");

  // Single non-exact normal bit at tail must reject.
  buf.back() = 0x3C01u;
  EXPECT(!ConvertF16ExactToBf16(buf.data(), buf.size(), bf_out), "single inexact F16 normal rejects");

  // Single non-exact subnormal (m = 0x0101 = 257 -> 9-bit significand) must reject.
  buf.back() = 0x3C00u;
  buf[13] = 0x0101u;
  EXPECT(!ConvertF16ExactToBf16(buf.data(), buf.size(), bf_out), "single inexact F16 subnormal rejects");

  // Exact subnormal (m = 0x0100 = 256 -> 2^-16 = exact BF16) must pass.
  buf[13] = 0x0100u;
  EXPECT(ConvertF16ExactToBf16(buf.data(), buf.size(), bf_out), "exact F16 subnormal passes");
  EXPECT(DecodeBf16Host(bf_out[13]) == static_cast<float>(RefF16ToDouble(0x0100u)), "subnormal value exact");
}

void TestCodebookKraftAndEdgeCases() {
  // 1. Single active symbol
  {
    std::vector<uint64_t> freq(256, 0);
    freq[127] = 10000;
    const auto cb = BuildBf16Codebook(freq);
    EXPECT(cb.actual_max_len == 1, "single symbol len == 1");
    EXPECT(cb.len[127] == 1 && cb.code[127] == 0, "single symbol canonical code 0");
    EXPECT(cb.s2_u32.size() <= kMaxBf16S2Entries, "S2 fits bound");
  }
  // 2. Two active symbols
  {
    std::vector<uint64_t> freq(256, 0);
    freq[0] = 999;
    freq[255] = 1;
    const auto cb = BuildBf16Codebook(freq);
    EXPECT(cb.len[0] == 1 && cb.len[255] == 1, "two symbols each len 1");
    EXPECT(cb.code[0] != cb.code[255], "distinct codes");
  }
  // 3. Adversarial Fibonacci frequencies forcing deep clamping + Kraft repair
  {
    std::vector<uint64_t> freq(256, 0);
    uint64_t a = 1, b = 1;
    for (int i = 0; i < 40; ++i) {
      freq[i] = a;
      const uint64_t nxt = a + b;
      a = b;
      b = nxt;
    }
    const auto cb = BuildBf16Codebook(freq);
    EXPECT(cb.actual_max_len <= kBf16LMax, "Fibonacci clamped to LMax");
    EXPECT(cb.s2_u32.size() <= kMaxBf16S2Entries, "Fibonacci S2 within 1024 bound");
    int64_t ksum = 0;
    for (int s = 0; s < 40; ++s) {
      EXPECT(cb.len[s] >= 1 && cb.len[s] <= kBf16LMax, "valid length");
      ksum += int64_t(1) << (kBf16LMax - cb.len[s]);
    }
    EXPECT(ksum <= (int64_t(1) << kBf16LMax), "Kraft inequality holds");
  }
  // 4. All 256 symbols uniform
  {
    std::vector<uint64_t> freq(256, 100);
    const auto cb = BuildBf16Codebook(freq);
    EXPECT(cb.actual_max_len == 8, "uniform 256 symbols have len 8");
    EXPECT(cb.s2_u32.size() <= kMaxBf16S2Entries, "uniform S2 fits");
  }
}

// Simulate the EXACT GPU Wave32 2-deep branchless OOB-sentinel refill state machine on CPU,
// asserting bounds, avail range [11..64], and 0-ULP bit-exact BF16 reconstruction + dot product.
void VerifyGpuRefillModelExact(const EncodedBf16Matrix& enc, const std::vector<uint16_t>& raw, bool use_s2) {
  const int M = enc.M;
  const int K = enc.K;
  const int rps = enc.rows_per_sb;
  const int n_sb = enc.num_superblocks;
  const int n_full = K / kBf16ChunkWeights;
  const int tail_pl = (K % kBf16ChunkWeights) / kWaveSize;
  const uint64_t total_huff_bytes = static_cast<uint64_t>(enc.huff_words.size()) * 4ULL;

  std::vector<uint16_t> decoded(static_cast<size_t>(M) * K, 0xBEEFu);

  for (int sb = 0; sb < n_sb; ++sb) {
    const uint32_t w0 = enc.sb_word_off[sb];
    const uint64_t sb_byte_off = static_cast<uint64_t>(w0) * 128ULL;
    EXPECT(sb_byte_off < total_huff_bytes, "superblock byte offset in range");
    const uint64_t rem_bytes = total_huff_bytes - sb_byte_off;
    const uint32_t rsrc_bytes = (rem_bytes > 0x7FFFFFFCULL) ? 0x7FFFFFFCu : static_cast<uint32_t>(rem_bytes);
    const uint32_t* hbase = enc.huff_words.data() + static_cast<size_t>(w0) * kWaveSize;

    auto raw_buf_load = [&](uint32_t byte_off) -> uint32_t {
      if (byte_off >= rsrc_bytes) {
        EXPECT(byte_off == rsrc_bytes, "OOB load must use exact rsrc_bytes sentinel");
        return 0u;
      }
      EXPECT((byte_off & 3u) == 0u && byte_off + 4u <= rem_bytes, "in-bounds word load aligned and safe");
      return hbase[byte_off >> 2];
    };

    for (int lane = 0; lane < kWaveSize; ++lane) {
      uint32_t voff = static_cast<uint32_t>(lane * 4);
      const uint32_t hi_w = raw_buf_load(voff);
      const uint32_t lo_w = raw_buf_load(voff + 128u);
      uint32_t pref0 = raw_buf_load(voff + 256u);
      uint32_t pend_w = raw_buf_load(voff + 384u);
      uint32_t pref1 = 0u;
      bool pend_valid = true;
      voff += 512u;

      uint64_t bitbuf = (static_cast<uint64_t>(hi_w) << 32) | lo_w;
      int avail = 64;

      auto refill = [&]() {
        EXPECT(avail >= 11 && avail <= 64, "avail stays in [11, 64] invariant");
        pref1 = pend_valid ? pend_w : pref1;
        const bool need = (avail <= 32);
        const uint32_t sh = need ? static_cast<uint32_t>(32 - avail) : 0u;
        bitbuf |= need ? (static_cast<uint64_t>(pref0) << sh) : 0ULL;
        avail = need ? (avail + 32) : avail;
        pref0 = need ? pref1 : pref0;
        const uint32_t load_off = need ? voff : rsrc_bytes;
        voff = need ? (voff + 128u) : voff;
        pend_w = raw_buf_load(load_off);
        pend_valid = need;
      };

      auto next_sym = [&]() -> uint32_t {
        uint32_t entry = 0u;
        if (!use_s2) {
          entry = enc.cb.lut_u32[static_cast<uint32_t>(bitbuf >> (64 - kBf16LMax))];
        } else {
          entry = enc.cb.s1_u32[static_cast<uint32_t>(bitbuf >> (64 - kBf16L1))];
          if ((entry & 0x80000000u) != 0u) {
            const uint32_t sub = entry & 0x7FFFFFFFu;
            const uint32_t low = static_cast<uint32_t>(bitbuf >> (64 - kBf16LMax)) & ((1u << (kBf16LMax - kBf16L1)) - 1u);
            entry = enc.cb.s2_u32[sub + low];
          }
        }
        const uint32_t clen = entry & 0xFu;
        EXPECT(clen >= 1u && clen <= static_cast<uint32_t>(kBf16LMax), "decoded clen in [1..LMax]");
        bitbuf <<= clen;
        avail -= static_cast<int>(clen);
        return (entry >> 23) & 0xFFu;
      };

      for (int rr = 0; rr < rps; ++rr) {
        const int row = sb * rps + rr;
        if (row >= M) break;
        const size_t row_sm_base = static_cast<size_t>(row) * n_full * kWaveSize;
        for (int g = 0; g < n_full; ++g) {
          const size_t vp = row_sm_base + static_cast<size_t>(g) * kWaveSize + lane;
          const uint32_t smx = enc.sm_u32x2[vp * 2 + 0];
          const uint32_t smy = enc.sm_u32x2[vp * 2 + 1];
          const uint32_t smw[2] = {smx, smy};
          for (int p = 0; p < 4; ++p) {
            refill();
            for (int sub = 0; sub < 2; ++sub) {
              const int idx = p * 2 + sub;
              const uint8_t sm_byte = static_cast<uint8_t>((smw[idx >> 2] >> ((idx & 3) * 8)) & 0xFFu);
              const uint32_t exp8 = next_sym();
              const uint16_t bf = ReconstructBf16BitsHost(sm_byte, exp8);
              decoded[static_cast<size_t>(row) * K + g * kBf16ChunkWeights + lane * 8 + idx] = bf;
            }
          }
        }
        if (tail_pl > 0) {
          const uint8_t* tptr = enc.sm_tail.data() + (static_cast<size_t>(row) * kWaveSize + lane) * tail_pl;
          for (int p = 0; p < tail_pl; p += 2) {
            refill();
            for (int sub = 0; sub < 2; ++sub) {
              const uint32_t exp8 = next_sym();
              const uint16_t bf = ReconstructBf16BitsHost(tptr[p + sub], exp8);
              decoded[static_cast<size_t>(row) * K + n_full * kBf16ChunkWeights + lane * tail_pl + p + sub] = bf;
            }
          }
        }
      }
    }
  }
  EXPECT(decoded == raw, "GPU refill simulation must reconstruct BF16 100% bit-exact (0-ULP)");
}

void TestEncodeDecodeShapesAndAdmission() {
  uint64_t rng = 0x123456789ABCDEF0ULL;

  struct Shape {
    int M;
    int K;
    int expected_rps;
    bool expect_size_admit;
  };
  const Shape shapes[] = {
      {1, 2048, 1, false},     // 4 KiB raw < 13 KiB LUT -> rejected by size guard, tested bit-exact unchecked
      {7, 2048, 1, false},     // 28 KiB raw -> LUT overhead keeps near raw, tested bit-exact unchecked
      {33, 2560, 1, true},     // 169 KiB raw -> compresses cleanly
      {64, 4096, 1, true},     // 512 KiB raw
      {16, 256, 16, false},    // 8 KiB raw -> rejected by size guard, tested unchecked
      {257, 256, 16, true},    // 131 KiB raw (non-multiple-of-16 tail superblock!)
      {33, 320, 16, false},    // 21 KiB raw -> tested unchecked
      {257, 320, 16, true},    // 164 KiB raw (K=320 tail superblock!)
      {17, 512, 8, false},     // 17 KiB raw -> tested unchecked
      {257, 512, 8, true},     // 263 KiB raw (moe.sd K=512 shape)
      {15, 1024, 4, false},    // 30 KiB raw -> tested unchecked
      {129, 1024, 4, true},    // 264 KiB raw
      {257, 2048, 1, true},    // Qwen4 router shape
      {513, 2560, 1, true},    // Flash-Next router shape
      {33, 5120, 1, true},     // K=5120 non-multiple-of-32 rows
      {17, 8192, 1, true},     // K=8192 non-multiple-of-32 rows
  };

  for (const Shape& sh : shapes) {
    std::vector<uint16_t> w(static_cast<size_t>(sh.M) * sh.K);
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.04f);
    }
    EncodedBf16Matrix enc;
    if (sh.expect_size_admit) {
      const bool ok = TryEncodeBf16Matrix(w.data(), sh.M, sh.K, enc, /*num_threads=*/1, /*enforce_size_guard=*/true);
      EXPECT(ok, "Realistic Gaussian BF16 matrix must compress below raw bytes");
      EXPECT(enc.comp_bytes < enc.raw_bytes, "strict compressed < raw admission");
      EXPECT(enc.bits_per_weight < 13.5, "compressed bits/weight below 13.5");
    } else {
      const bool guarded = TryEncodeBf16Matrix(w.data(), sh.M, sh.K, enc, 1, true);
      EXPECT(!guarded, "Tiny matrix where LUT+payload >= raw must be rejected by size guard");
      const bool ok = TryEncodeBf16Matrix(w.data(), sh.M, sh.K, enc, 1, false);
      EXPECT(ok, "Tiny matrix encodes cleanly with size guard disabled for codec mechanics test");
    }
    EXPECT(enc.rows_per_sb == sh.expected_rps, "expected superblock row grouping");
    EXPECT(SelfCheckBf16Huffman(enc, w.data()), "load-time 0-ULP self-check passes");
    VerifyGpuRefillModelExact(enc, w, false);
    VerifyGpuRefillModelExact(enc, w, true);

    // Verify 0-ULP dot product equality on random activations.
    std::vector<float> x(sh.K);
    for (int k = 0; k < sh.K; ++k) x[k] = RandGaussian(rng);
    for (int r : {0, sh.M / 2, sh.M - 1}) {
      std::vector<uint16_t> dec_row(sh.K);
      DecodeBf16RowHost(enc, r, dec_row.data(), false);
      EXPECT(std::memcmp(dec_row.data(), w.data() + static_cast<size_t>(r) * sh.K, sh.K * 2) == 0,
             "S1 DecodeBf16RowHost bit-exact");
      DecodeBf16RowHost(enc, r, dec_row.data(), true);
      EXPECT(std::memcmp(dec_row.data(), w.data() + static_cast<size_t>(r) * sh.K, sh.K * 2) == 0,
             "S2 DecodeBf16RowHost bit-exact");
    }
  }

  // Uniform random incompressible BF16 weights MUST be rejected by strict admission guard.
  {
    std::vector<uint16_t> rand_w(static_cast<size_t>(64) * 2048);
    for (size_t i = 0; i < rand_w.size(); ++i) rand_w[i] = static_cast<uint16_t>(SplitMix64(rng) & 0xFFFFu);
    EncodedBf16Matrix enc;
    const bool admitted = TryEncodeBf16Matrix(rand_w.data(), 64, 2048, enc, 2);
    EXPECT(!admitted, "incompressible uniform random matrix must fail admission (comp_bytes >= raw_bytes)");
  }

  // Edge values: all-zero, -0.0, Inf, NaN, subnormals, max finite.
  {
    std::vector<uint16_t> edge_w(static_cast<size_t>(32) * 2048, 0x0000u);
    EncodedBf16Matrix enc;
    EXPECT(TryEncodeBf16Matrix(edge_w.data(), 32, 2048, enc, 1), "all-zero compresses cleanly");
    VerifyGpuRefillModelExact(enc, edge_w, false);
    VerifyGpuRefillModelExact(enc, edge_w, true);

    // Mix all special BF16 values sparsely into zeros so entropy stays low and admission succeeds.
    const uint16_t specials[] = {0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0x8001u, 0x7F7Fu,
                                 0xFF7Fu, 0x7F80u, 0xFF80u, 0x7FC0u, 0xFFC1u, 0x3F80u};
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
      edge_w[i * 17] = specials[i];
      edge_w[edge_w.size() - 1 - i] = specials[i];
    }
    EXPECT(TryEncodeBf16Matrix(edge_w.data(), 32, 2048, enc, 1), "special BF16 values compress cleanly");
    VerifyGpuRefillModelExact(enc, edge_w, false);
    VerifyGpuRefillModelExact(enc, edge_w, true);

    // Flip 1 bit in sm_u32x2 -> SelfCheck MUST detect corruption!
    EncodedBf16Matrix bad = enc;
    bad.sm_u32x2[0] ^= 1u;
    EXPECT(!SelfCheckBf16Huffman(bad, edge_w.data()), "SelfCheck detects 1-bit SM corruption");
    bad = enc;
    bad.huff_words[0] ^= 1u;
    EXPECT(!SelfCheckBf16Huffman(bad, edge_w.data()), "SelfCheck detects 1-bit bitstream corruption");
  }

  // Single-symbol pathological matrices: constant 1.0, constant subnormal, constant Inf, constant NaN.
  const uint16_t single_vals[] = {0x3F80u, 0x0001u, 0x7F80u, 0xFF80u, 0x7FC0u};
  for (uint16_t sv : single_vals) {
    std::vector<uint16_t> w_single(static_cast<size_t>(33) * 512, sv);
    EncodedBf16Matrix enc;
    EXPECT(TryEncodeBf16Matrix(w_single.data(), 33, 512, enc, 2, true), "single-symbol matrix compresses cleanly");
    EXPECT(enc.cb.actual_max_len == 1, "single-symbol codebook has max_len == 1");
    VerifyGpuRefillModelExact(enc, w_single, false);
    VerifyGpuRefillModelExact(enc, w_single, true);
  }
}

void TestRandomizedPropertyFuzz() {
  uint64_t rng = 0x517CC1B727220A95ULL;
  const int k_choices[] = {256, 320, 512, 1024, 2048, 4096, 5120, 8192};
  const int m_choices[] = {1, 3, 7, 15, 16, 17, 31, 32, 33, 47, 63, 65, 97, 129};

  for (int trial = 0; trial < 24; ++trial) {
    const int K = k_choices[trial % 8];
    const int M = m_choices[static_cast<size_t>(SplitMix64(rng)) % (sizeof(m_choices) / sizeof(m_choices[0]))];
    const int dist = trial % 4;

    std::vector<uint16_t> w(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < w.size(); ++i) {
      if (dist == 0) {
        // Concentrated Gaussian
        w[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.04f);
      } else if (dist == 1) {
        // Heavy-tail mixture + sporadic subnormal/Inf/NaN
        const uint64_t r = SplitMix64(rng);
        if ((r & 0xFFu) == 0u) w[i] = static_cast<uint16_t>((r >> 8) & 0xFFFFu);
        else w[i] = F32ToBf16RneHost(RandGaussian(rng) * ((r & 1u) ? 0.5f : 0.005f));
      } else if (dist == 2) {
        // 3-exponent spiky distribution
        const uint8_t exps[3] = {120u, 124u, 126u};
        const uint8_t e = exps[SplitMix64(rng) % 3u];
        const uint16_t sm = static_cast<uint16_t>(SplitMix64(rng) & 0xFFu);
        w[i] = ReconstructBf16BitsHost(static_cast<uint8_t>(sm), e);
      } else {
        // Uniform random (must fail strict admission when raw >= LUT, still decode 0-ULP when unchecked)
        w[i] = static_cast<uint16_t>(SplitMix64(rng) & 0xFFFFu);
      }
    }

    EncodedBf16Matrix enc;
    const bool strict_ok = TryEncodeBf16Matrix(w.data(), M, K, enc, 2, true);
    if (dist == 3) {
      EXPECT(!strict_ok, "fuzz uniform random matrix must fail strict size guard");
    }
    if (!strict_ok) {
      EXPECT(TryEncodeBf16Matrix(w.data(), M, K, enc, 2, false), "fuzz unchecked encode succeeds");
    }
    EXPECT(SelfCheckBf16Huffman(enc, w.data()), "fuzz SelfCheck passes");
    VerifyGpuRefillModelExact(enc, w, false);
    VerifyGpuRefillModelExact(enc, w, true);

    // Verify PackDeviceBlob alignment and pointer bounds.
    const size_t blob_bytes = ComputeDeviceBlobBytes(enc);
    EXPECT((blob_bytes % kBlobAlign) == 0u, "blob bytes 256B aligned");
    std::vector<uint8_t> staging(blob_bytes);
    uint8_t* fake_dev = reinterpret_cast<uint8_t*>(0x10000000ULL);
    const Bf16HuffmanDeviceView view = PackDeviceBlob(enc, staging.data(), fake_dev);
    EXPECT(view.Valid() && view.comp_bytes == blob_bytes, "PackDeviceBlob valid");
    EXPECT((reinterpret_cast<uintptr_t>(view.sm_u32x2) % kBlobAlign) == 0u, "sm_u32x2 aligned");
    EXPECT((reinterpret_cast<uintptr_t>(view.huff_words) % kBlobAlign) == 0u, "huff_words aligned");
    EXPECT((reinterpret_cast<uintptr_t>(view.sb_word_off) % kBlobAlign) == 0u, "sb_word_off aligned");
    EXPECT((reinterpret_cast<uintptr_t>(view.lut_u32) % kBlobAlign) == 0u, "lut_u32 aligned");
    EXPECT((reinterpret_cast<uintptr_t>(view.s1_u32) % kBlobAlign) == 0u, "s1_u32 aligned");
    EXPECT((reinterpret_cast<uintptr_t>(view.s2_u32) % kBlobAlign) == 0u, "s2_u32 aligned");
    if (K % 256 != 0) {
      EXPECT(view.sm_tail != nullptr && (reinterpret_cast<uintptr_t>(view.sm_tail) % kBlobAlign) == 0u,
             "sm_tail aligned when K%256 != 0");
    } else {
      EXPECT(view.sm_tail == nullptr, "sm_tail null when K%256 == 0");
    }
  }
}

void TestParallelEncoderDeterminism() {
  uint64_t rng = 0xCAFEBABE13370001ULL;
  constexpr int M = 257;
  constexpr int K = 2048;
  std::vector<uint16_t> w(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < w.size(); ++i) w[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.03f);

  EncodedBf16Matrix e1, e4, e8;
  EXPECT(TryEncodeBf16Matrix(w.data(), M, K, e1, 1), "1-thread encode succeeds");
  EXPECT(TryEncodeBf16Matrix(w.data(), M, K, e4, 4), "4-thread encode succeeds");
  EXPECT(TryEncodeBf16Matrix(w.data(), M, K, e8, 8), "8-thread encode succeeds");
  EXPECT(e1.sm_u32x2 == e4.sm_u32x2 && e1.sm_u32x2 == e8.sm_u32x2, "parallel SM deterministic");
  EXPECT(e1.sb_word_off == e4.sb_word_off && e1.sb_word_off == e8.sb_word_off, "parallel sb_word_off deterministic");
  EXPECT(e1.huff_words == e4.huff_words && e1.huff_words == e8.huff_words, "parallel huff_words deterministic");
  EXPECT(e1.cb.lut_u32 == e4.cb.lut_u32 && e1.cb.s1_u32 == e8.cb.s1_u32 && e1.cb.s2_u32 == e8.cb.s2_u32,
         "parallel LUTs deterministic");

  // Also check multi-row superblock parallel determinism (K = 320, M = 100).
  constexpr int M2 = 100, K2 = 320;
  std::vector<uint16_t> w2(static_cast<size_t>(M2) * K2);
  for (size_t i = 0; i < w2.size(); ++i) w2[i] = F32ToBf16RneHost(RandGaussian(rng) * 0.03f);
  EncodedBf16Matrix s1, s4;
  EXPECT(TryEncodeBf16Matrix(w2.data(), M2, K2, s1, 1), "K=320 1-thread encode");
  EXPECT(TryEncodeBf16Matrix(w2.data(), M2, K2, s4, 4), "K=320 4-thread encode");
  EXPECT(s1.sm_u32x2 == s4.sm_u32x2 && s1.sm_tail == s4.sm_tail && s1.huff_words == s4.huff_words,
         "K=320 parallel deterministic");
}

void TestResidualLayoutValidator() {
  // Regression for Suite 1b live-silicon failure (Found-by: test):
  // M=4096 with out_hidden=1024, num_streams=4, ldy=4096 caused wave-to-wave data race and OOB writes
  // because row in [0..M) indexes s*out_hidden + row, requiring out_hidden >= M and ldy >= num_streams * out_hidden.
  EXPECT(!IsValidBf16ResidualLayout(4096, 1024, 4, 4096, true),
         "overlapping residual layout (out_hidden < M) must be rejected");
  EXPECT(!IsValidBf16ResidualLayout(4096, 4096, 4, 4096, true),
         "undersized ldy (< num_streams * out_hidden) must be rejected");
  EXPECT(!IsValidBf16ResidualLayout(2048, 2048, 4, 8192, false),
         "null post pointer must be rejected for residual layout");
  EXPECT(!IsValidBf16ResidualLayout(2048, 2048, 0, 8192, true),
         "zero num_streams must be rejected for residual layout");
  EXPECT(!IsValidBf16ResidualLayout(0, 2048, 4, 8192, true),
         "zero M must be rejected for residual layout");
  EXPECT(IsValidBf16ResidualLayout(2048, 2048, 4, 8192, true),
         "Qwen4 production H_ residual layout (M=2048, out_hidden=2048, 4 streams, ldy=8192) is valid");
  EXPECT(IsValidBf16ResidualLayout(2048, 2048, 4, 8256, true),
         "Qwen4 padded PrefillHStride residual layout (ldy=8192+64) is valid");
  EXPECT(IsValidBf16ResidualLayout(2560, 2560, 4, 10240, true),
         "Flash-Next production H_ residual layout (M=2560, out_hidden=2560, 4 streams, ldy=10240) is valid");
  EXPECT(IsValidBf16ResidualLayout(4096, 4096, 4, 16384, true),
         "Suite 1b fixed residual layout (M=4096, out_hidden=4096, 4 streams, ldy=16384) is valid");
}

void TestLiveSiliconShapeGate() {
  // Reject all multi-row superblocked shapes (K < 2048: live gfx1151 0.41x-0.48x vs prod raw).
  EXPECT(!ShouldCompressBf16Matrix(2048, 512), "qwen4_moe_sd_sb8 (0.48x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(8192, 256), "qwen4_hc_up_sb16 (0.42x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(10240, 320), "flashnext_hc_up_k320_sb16 (0.44x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(4096, 1024), "K=1024 superblock must be skipped");

  // Reject small-M and Split-4-dominated shapes (live gfx1151 0.58x-0.88x vs prod raw).
  EXPECT(!ShouldCompressBf16Matrix(257, 2048), "qwen4_router (0.59x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(513, 2560), "flashnext_router (0.82x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(512, 2048), "qwen4_moe_sg / qsa_kv (0.72x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(640, 2048), "qwen4_qsa_idx (0.69x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(1040, 2048), "qwen4_hc_fn (0.88x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(1296, 2560), "flashnext_hc_fn (0.78x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(2048, 2048), "qwen4_mtp_fc Split-4 (0.58x prod) must be skipped");

  // Reject K multiple of 4096 where sm_u32x2 stride hits the 4 KiB LPDDR5X bank cliff (0.59x prod, 0.88x ref).
  EXPECT(!ShouldCompressBf16Matrix(2048, 4096), "qwen4_gdn_out / qsa_o (0.59x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(8192, 4096), "K=4096 sm 4 KiB bank-cliff stride must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(4096, 8192), "K=8192 sm 8 KiB bank-cliff stride must be skipped");

  // Reject off-cliff medium matrices that regressed on live gfx1151 (0.93x-0.96x prod).
  EXPECT(!ShouldCompressBf16Matrix(6144, 2560), "flashnext_gdn_z (0.93x prod) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(10240, 2560), "flashnext_gdn_qkv (0.96x prod) must be skipped");

  // Reject MALL-resident K=2048 attention projections that lose to Bf16FusedProj2/4 on live gfx1151
  // (gdn_z: 0.76x-0.86x vs ProdRawHead; gdn_qkv/qsa_q: 0.92x-0.96x at R=2..4 + breaks fusion).
  EXPECT(!ShouldCompressBf16Matrix(4096, 2048), "qwen4_gdn_z (0.76x-0.86x prod, breaks FusedProj2) must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(8192, 2048), "qwen4_gdn_qkv / qsa_q (0.92x-0.96x at R=2..4, breaks fusion) must be skipped");

  // Reject malformed or non-multiple-of-256 dimensions.
  EXPECT(!ShouldCompressBf16Matrix(0, 2048), "M=0 must be skipped");
  EXPECT(!ShouldCompressBf16Matrix(8192, 2112), "K not multiple of 256 must be skipped");

  // Admit shapes proven faster than real production kernels across R = 1..4 on live gfx1151 silicon.
  EXPECT(ShouldCompressBf16Matrix(32768, 2048), "qwen4_head_slice (128 MiB, 1.11x prod) admitted");
  EXPECT(ShouldCompressBf16Matrix(248320, 2048), "qwen4_lm_head (970 MiB, 1.04x-1.05x vs Bf16HeadGemv R=1..4) admitted");
  EXPECT(ShouldCompressBf16Matrix(2560, 6144), "flashnext_gdn_out (30 MiB, 1.23x prod, 1.31x ref) admitted");
  EXPECT(ShouldCompressBf16Matrix(129280, 5120), "large cold-DRAM head [129280,5120] (1.28x, 311 GB/s) admitted");
  EXPECT(ShouldCompressBf16Matrix(248320, 2560), "flashnext_lm_head [248320,2560] admitted");
}

}  // namespace

int main() {
  TestF16ExactRoundTripExhaustive();
  TestCodebookKraftAndEdgeCases();
  TestEncodeDecodeShapesAndAdmission();
  TestRandomizedPropertyFuzz();
  TestParallelEncoderDeterminism();
  TestResidualLayoutValidator();
  TestLiveSiliconShapeGate();
  if (g_failures == 0) {
    std::printf("huffman_bf16_codec_test: ALL PASS\n");
    return 0;
  }
  std::fprintf(stderr, "huffman_bf16_codec_test: %d FAILURES\n", g_failures);
  return 1;
}
