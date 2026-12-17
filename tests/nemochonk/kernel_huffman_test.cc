// clang++ -std=c++20 -O2 -I. tests/nemochonk/kernel_huffman_test.cc -o test-huffman
// Optional: test-huffman PATH OFFSET_BYTES ROWS
#include "../../bench/nemochonk_kernels/huffman_input.h"
#include "../../engine/model/nemochonk/kernels/huffman_wave.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace h = crucible::nemochonk::kernels::huffman;

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// Exercise the device reader against the original bits. The independent host
// reader below uses absolute bit positions instead of this sliding window.
void CheckWave(const h::Packed& packed, size_t r, const uint16_t* input) {
  const auto& row = packed.rows[r];
  if (row.Raw()) return;
  const auto* low = packed.words.data() + row.start[0] - h::kCols / 4;
  for (unsigned lane = 0; lane < 32; ++lane) {
    uint32_t even = 0, odd = 0;
    for (unsigned j = 0; j < lane; ++j) {
      even += row.lengths[j] & 0x00ff00ff;
      odd += (row.lengths[j] >> 8) & 0x00ff00ff;
    }
    for (unsigned g = 0; g < 4; ++g) {
      const unsigned start = ((g % 2 ? odd : even) >> (g / 2 * 16)) & 0xffff;
      h::Window window;
      std::memcpy(&window, packed.words.data() + row.start[g] + start / 32, sizeof(window));
      window.Advance(start & 31);
      for (unsigned t = 0; t < 3; ++t) {
        const auto* bytes = low + ((t * 2 + g / 2) * 32 + lane) * 4 + g % 2 * 2;
        const auto* w = input + g * 768 + t * 256 + lane * 8;
        for (unsigned j = 0; j < 4; ++j) {
          const auto pair = window.Next(packed.table.data(), packed.escape_bits, bytes[j / 2], j % 2);
          Check((pair & 65535) == w[2 * j] && (pair >> 16) == w[2 * j + 1], "lane reader");
        }
      }
    }
  }
}

h::Packed RoundTrip(std::span<const uint16_t> input) {
  auto packed = h::Pack(input);
  Check(packed.rows.size() * h::kCols == input.size(), "row count");
  for (size_t r = 0; r < packed.rows.size(); ++r) {
    CheckWave(packed, r, input.data() + r * h::kCols);
    const auto decoded = h::DecodeRow(packed, r);
    Check(std::equal(decoded.begin(), decoded.end(), input.data() + r * h::kCols), "round trip");
  }
  return packed;
}

void TestWindowLimit() {
  // Lane 0 uses 120 bits. Lane 1 needs the entire next window, including
  // one 18-bit literal. The eight alignment bits belong to lane 0.
  std::vector<h::detail::Code> codes(65536,{0,10});
  std::array<uint16_t,h::kCols> input{};
  const unsigned at = h::detail::Column(0,0,1);
  input[at]=0x0100;
  const unsigned symbol=h::detail::HuffPair(input.data()+at);
  codes[symbol]={1,18};
  std::array<uint32_t,h::kCols/2> words{};
  h::Row row;
  unsigned used;
  Check(h::detail::EncodeRow(input.data(),codes,0,row,words.data(),used),"128-bit window");
  Check((row.lengths[0]&255)==128 && (row.lengths[1]&255)==128,"lane alignment");
  Check(words[row.start[0]+4]==1,"literal position");
  codes[symbol].length=19;
  row={};
  words.fill(0);
  Check(!h::detail::EncodeRow(input.data(),codes,0,row,words.data(),used),"129-bit row fallback");
}

void TestSynthetic() {
  TestWindowLimit();
  std::mt19937 rng(0x345fa106);
  std::vector<uint16_t> weights(48 * h::kCols, 0x8000);
  const auto constant = RoundTrip(weights);
  Check(constant.RawRows() == 0 && constant.Bytes() < weights.size() * 3 / 2, "one-symbol alphabet");

  // Include both signs of zero, subnormals, infinities and every NaN payload.
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint16_t>(i);
  RoundTrip(weights);
  for (auto& w : weights) w = static_cast<uint16_t>(rng());
  Check(RoundTrip(weights).RawRows() == 48, "incompressible fallback");

  // The low bytes are arbitrary. Inject an infrequent pair into each row to
  // exercise the literal path, then place raw rows between compressed rows.
  constexpr unsigned high[] = {0x3c, 0xbc, 0x3c, 0xbc, 0x3b, 0xbb, 0x3d, 0xbd};
  for (auto& w : weights) w = static_cast<uint16_t>((high[rng() % 8] << 8) | (rng() & 255));
  for (unsigned r = 0; r < 48; ++r) {
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned index = r * h::kCols + i * 32 + 2 * (r % 4);
      weights[index] = static_cast<uint16_t>(rng());
      weights[index + 1] = static_cast<uint16_t>(rng());
    }
    if (r % 13 == 3) {
      for (unsigned i = 0; i < h::kCols; ++i) weights[r * h::kCols + i] = static_cast<uint16_t>(rng());
    }
  }
  const auto mixed = RoundTrip(weights);
  Check(mixed.RawRows() == 4, "mixed row layout");
  const auto again = h::Pack(weights);
  Check(mixed.words == again.words && mixed.rows == again.rows && mixed.table == again.table &&
            mixed.escape_bits == again.escape_bits,
        "non-deterministic codebook or packing");

  for (size_t n : {size_t(0), size_t(h::kCols - 1), size_t(h::kCols + 1)}) {
    try {
      h::Pack(std::span(weights).first(n));
      throw std::runtime_error("invalid matrix size accepted");
    } catch (const std::invalid_argument&) {
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  TestSynthetic();
  std::puts("PASS deterministic Huffman round trip, all BF16 bit patterns and raw fallback");
  if (argc == 4) {
    const auto weights = h::ReadMatrix(argv[1], argv[2], argv[3]);
    const auto packed = RoundTrip(weights);
    std::printf("PASS rows=%zu cols=%u raw_rows=%zu native_bytes=%zu packed_bytes=%zu bits_per_weight=%.6f\n",
                packed.rows.size(), h::kCols, packed.RawRows(), weights.size() * 2, packed.Bytes(),
                8.0 * packed.Bytes() / weights.size());
  } else if (argc != 1) {
    throw std::invalid_argument("usage: test-huffman [PATH OFFSET_BYTES ROWS]");
  }
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
