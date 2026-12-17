// Lossless, in-memory BF16 format for the 3072-column Wave32 probe.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace nemochonk::huffman {

static_assert(std::endian::native == std::endian::little);
constexpr unsigned kCols = 3072;
constexpr unsigned kMaxRows = 262144;
constexpr unsigned kLanes = 32;
constexpr unsigned kStreams = 4;
constexpr unsigned kSlices = 3;
constexpr unsigned kTableBits = 10;
constexpr unsigned kTableSize = 1 << kTableBits;
static_assert(kStreams * kSlices * kLanes * 8 == kCols);

// The four starts are absolute word offsets into the payload. Equal starts
// denote a native BF16 row. For compressed rows each lane gets four bytes:
// one bit count per stream, including any gap before the next lane.
struct Row {
  uint32_t start[kStreams]{};
  uint32_t lengths[kLanes]{};
  bool operator==(const Row&) const = default;
  bool Raw() const { return start[0] == start[1]; }
};
static_assert(sizeof(Row) == 144);

struct Packed {
  std::vector<Row> rows;
  std::vector<uint32_t> words;
  // Each entry holds the high-byte pair in bits 31:16 and the number of
  // consumed bits in 15:0. A length above 16 includes a literal pair.
  std::array<uint32_t, kTableSize> table{};
  unsigned escape_bits = 0;

  size_t RawRows() const {
    return std::count_if(rows.begin(), rows.end(), [](const Row& r) { return r.Raw(); });
  }
  size_t Bytes() const {
    return words.size() * 4 + rows.size() * sizeof(Row) + sizeof(table) + sizeof(escape_bits);
  }
};

namespace detail {
constexpr unsigned kDirect = 128;
constexpr unsigned kEscape = 65536;
struct Code {
  uint32_t bits;
  unsigned length;
};

// Binary package-merge gives length-limited Huffman codes. At each depth,
// pair the cheapest items and merge those packages with the original leaves.
// Propagate the final selection back down to count each leaf's code bits.
inline std::vector<unsigned> CodeLengths(const std::vector<uint32_t>& counts,
                                         const std::vector<unsigned>& symbols) {
  struct Node {
    uint64_t weight;
    unsigned left, right;
  };
  std::vector<Node> nodes;
  const unsigned n = symbols.size();
  for (unsigned s : symbols) nodes.push_back({counts[s], 0, 0});
  const auto cheaper = [&](unsigned a, unsigned b) {
    return nodes[a].weight != nodes[b].weight ? nodes[a].weight < nodes[b].weight : a < b;
  };
  std::vector<unsigned> leaves(n);
  std::iota(leaves.begin(), leaves.end(), 0);
  std::sort(leaves.begin(), leaves.end(), cheaper);
  auto list = leaves;
  for (unsigned depth = 1; depth < kTableBits; ++depth) {
    auto next = leaves;
    for (unsigned i = 1; i < list.size(); i += 2) {
      const unsigned a = list[i - 1], b = list[i];
      next.push_back(nodes.size());
      nodes.push_back({nodes[a].weight + nodes[b].weight, a, b});
    }
    std::sort(next.begin(), next.end(), cheaper);
    list = std::move(next);
  }
  std::vector<unsigned> uses(nodes.size());
  for (unsigned i = 0; i < 2 * n - 2; ++i) ++uses[list[i]];
  for (unsigned i = nodes.size(); i-- > n;) {
    uses[nodes[i].left] += uses[i];
    uses[nodes[i].right] += uses[i];
  }
  uses.resize(n);
  return uses;
}

inline unsigned Pair(const uint16_t* w) { return (w[0] >> 8) | (w[1] & 0xff00u); }

inline std::vector<Code> Train(std::span<const uint16_t> input, Packed& out) {
  std::vector<uint32_t> counts(kEscape + 1);
  for (size_t j = 0; j < input.size(); j += 2) ++counts[Pair(&input[j])];
  std::vector<unsigned> symbols;
  for (unsigned s = 0; s < kEscape; ++s) {
    if (counts[s]) symbols.push_back(s);
  }
  const unsigned keep = std::min<unsigned>(kDirect, symbols.size());
  std::partial_sort(symbols.begin(), symbols.begin() + keep, symbols.end(), [&](unsigned a, unsigned b) {
    return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
  });
  symbols.resize(keep);
  counts[kEscape] = input.size() / 2;
  for (unsigned s : symbols) counts[kEscape] -= counts[s];
  if (!counts[kEscape]) counts[kEscape] = 1;
  symbols.push_back(kEscape);
  const auto lengths = CodeLengths(counts, symbols);

  // Canonical prefixes, reversed for the lane's least-significant-bit-first reader.
  std::vector<Code> codes(kEscape + 1);
  unsigned prefix = 0;
  for (unsigned len = 1; len <= kTableBits; ++len) {
    for (unsigned i = 0; i < symbols.size(); ++i) {
      if (lengths[i] != len) continue;
      const unsigned s = symbols[i];
      unsigned bits = 0;
      for (unsigned j = 0; j < len; ++j) bits = (bits << 1) | ((prefix >> j) & 1);
      codes[s] = {bits, len};
      const uint32_t entry = s == kEscape ? 16 + len : (s << 16) | len;
      for (unsigned j = bits; j < kTableSize; j += 1u << len) out.table[j] = entry;
      ++prefix;
    }
    prefix <<= 1;
  }
  if (prefix != kTableSize * 2) throw std::logic_error("incomplete Huffman tree");
  const Code esc = codes[kEscape];
  out.escape_bits = esc.length;
  for (unsigned s = 0; s < kEscape; ++s) {
    if (!codes[s].length) codes[s] = {esc.bits | (s << esc.length), esc.length + 16};
  }
  return codes;
}

// Each wave reads 12 native slices of 32 x 8 BF16 values. The four streams
// partition those slices into independent groups of three. Interleave two
// streams per low-byte load so each lane reads exactly 16 bytes at a time.
inline unsigned Column(unsigned stream, unsigned slice, unsigned lane) {
  return ((stream * kSlices + slice) * kLanes + lane) * 8;
}
inline unsigned LowByte(unsigned stream, unsigned slice, unsigned lane) {
  return ((slice * 2 + stream / 2) * kLanes + lane) * 16 + (stream % 2) * 8;
}

inline bool EncodeRow(const uint16_t* input, const std::vector<Code>& codes, uint32_t base,
                      Row& row, uint32_t* words, unsigned& used) {
  used = kCols / 4;
  auto* low = reinterpret_cast<uint8_t*>(words);
  for (unsigned g = 0; g < kStreams; ++g) {
    row.start[g] = base + used;
    unsigned bit = 0;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      Code group[12];
      unsigned length = 0;
      for (unsigned t = 0; t < kSlices; ++t) {
        const uint16_t* w = input + Column(g, t, lane);
        uint8_t* bytes = low + LowByte(g, t, lane);
        for (unsigned j = 0; j < 8; j += 2) {
          bytes[j] = static_cast<uint8_t>(w[j]);
          bytes[j + 1] = static_cast<uint8_t>(w[j + 1]);
          const Code code = codes[Pair(w + j)];
          group[t * 4 + j / 2] = code;
          length += code.length;
        }
      }
      // Each lane gets one dword-aligned 128-bit window per stream. If a
      // stream cannot fit even after alignment, store the entire row raw.
      if (length > 128) return false;
      if ((bit & 31) + length > 128) {
        const unsigned gap = 32 - (bit & 31);
        row.lengths[lane - 1] += gap << (g * 8);
        bit += gap;
      }
      row.lengths[lane] |= length << (g * 8);
      for (Code c : group) {
        const unsigned word = used + bit / 32, shift = bit & 31;
        words[word] |= c.bits << shift;
        if (shift + c.length > 32) words[word + 1] |= c.bits >> (32 - shift);
        bit += c.length;
      }
    }
    used += (bit + 31) / 32;
  }
  used = (used + 3) & ~3u;
  return true;
}
}  // namespace detail

inline Packed Pack(std::span<const uint16_t> input) {
  if (input.empty() || input.size() % kCols || input.size() / kCols > kMaxRows) {
    throw std::invalid_argument("expected 1..262144 rows of 3072 BF16 values");
  }
  Packed out;
  const auto codes = detail::Train(input, out);
  out.rows.resize(input.size() / kCols);
  out.words.reserve(input.size() / 2 + 4);
  for (size_t r = 0; r < out.rows.size(); ++r) {
    const auto* w = input.data() + r * kCols;
    const uint32_t base = out.words.size();
    auto& row = out.rows[r];
    uint32_t words[kCols / 2]{};
    unsigned used;
    if (!detail::EncodeRow(w, codes, base, row, words, used)) {
      row = {};
      for (auto& start : row.start) start = base;
      std::memcpy(words, w, sizeof(words));
      used = kCols / 2;
    }
    out.words.insert(out.words.end(), words, words + used);
  }
  // The final B128 read may extend beyond the final code. Do not depend on
  // the buffer descriptor's behavior at a partially out-of-bounds vector.
  out.words.resize(out.words.size() + 4);
  return out;
}

// Independent reader for host tests. Decode only the in-memory result of Pack.
inline std::array<uint16_t, kCols> DecodeRow(const Packed& packed, size_t r) {
  std::array<uint16_t, kCols> decoded;
  const Row& row = packed.rows.at(r);
  if (row.Raw()) {
    std::memcpy(decoded.data(), packed.words.data() + row.start[0], sizeof(decoded));
    return decoded;
  }
  const auto* low = reinterpret_cast<const uint8_t*>(packed.words.data() + row.start[0] - kCols / 4);
  for (unsigned g = 0; g < kStreams; ++g) {
    unsigned bit = 0;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      const unsigned start = bit;
      for (unsigned t = 0; t < kSlices; ++t) {
        const auto* bytes = low + detail::LowByte(g, t, lane);
        auto* dst = decoded.data() + detail::Column(g, t, lane);
        for (unsigned j = 0; j < 8; j += 2) {
          const uint32_t* p = packed.words.data() + row.start[g] + bit / 32;
          const uint32_t window = (p[0] | (uint64_t{p[1]} << 32)) >> (bit & 31);
          const uint32_t entry = packed.table[window & (kTableSize - 1)];
          const unsigned length = entry & 0xffff;
          const unsigned hi = length > 16 ? window >> packed.escape_bits : entry >> 16;
          dst[j] = static_cast<uint16_t>(bytes[j] | (hi << 8));
          dst[j + 1] = static_cast<uint16_t>(bytes[j + 1] | (hi & 0xff00));
          bit += length;
        }
      }
      const unsigned next = start + ((row.lengths[lane] >> (g * 8)) & 255);
      if (bit > next || bit - (start & ~31u) > 128) throw std::logic_error("invalid lane extent");
      bit = next;
    }
  }
  return decoded;
}

inline std::vector<uint16_t> ReadMatrix(const char* path, std::string_view offset, std::string_view rows) {
  const auto parse = [](std::string_view s) {
    uint64_t n = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
    if (result.ec != std::errc{} || result.ptr != s.data() + s.size()) {
      throw std::invalid_argument("expected a decimal byte offset and row count");
    }
    return n;
  };
  const uint64_t start = parse(offset), count = parse(rows);
  if (!count || count > kMaxRows) throw std::invalid_argument("rows must be in 1..262144");
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = file.tellg();
  if (size < 0) throw std::runtime_error("cannot open or size matrix file");
  const auto bytes = count * kCols * 2;
  if (start > uint64_t(size) || bytes > uint64_t(size) - start) {
    throw std::invalid_argument("requested BF16 rows exceed file size");
  }
  std::vector<uint16_t> weights(count * kCols);
  if (!file.seekg(start).read(reinterpret_cast<char*>(weights.data()), bytes)) {
    throw std::runtime_error("cannot read BF16 matrix");
  }
  return weights;
}

}  // namespace nemochonk::huffman
