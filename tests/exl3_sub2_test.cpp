// Check every possible adjacent pair, including the suffix needed to advance the trellis.
#include "../bench/kernels/exl3_sub2.h"

#include <cstdio>
#include <random>

using namespace crucible;

// Read each position through the new lane mapping. Compare before the byte sum, so a
// collision in the codebook cannot hide a wrong state, lane, or end-of-tile wrap.
template <int K>
bool CheckPacked(const uint32_t* tile, int lane, const uint32_t st[8]) {
  using Window = sub2::PairedWindow<K>;
  for (int j = 0; j < 8; ++j) {
    uint32_t state;
    if constexpr (K == 15) {
      const int pair = j / 2;
      if (j & 1) state = Window::Word(tile, lane, pair) >> 16;
      else state = Window::Word(tile, Window::Peer(lane, pair), (pair + 2) % 4) & 65535u;
    } else {
      const int q = lane % 4;
      const int packed = (lane & ~3) + 2 * (j / 4) + (q / K) % 2;
      const auto word = Window::Word(tile, packed, j % 4);
      if (q == Window::First(packed)) state = word >> 16;
      else if (q == Window::Second(packed)) state = word & 65535u;
      else return false;
    }
    if (state != (st[j] & 65535u)) {
      std::fprintf(stderr, "K=%d bad packed state at lane %d position %d\n", K, lane, j);
      return false;
    }
  }
  return true;
}

template <int K>
bool Check() {
  using Lut = sub2::PairTable<K>;
  typename Lut::Entry entries[Lut::size];
  for (unsigned i = 0; i < Lut::size; ++i) entries[i] = Lut::Make(i);
  constexpr int step = K == 1 ? 1 : 2;
  for (unsigned i = 0; i < (1u << (16 + step)); ++i) {
    const auto p = Lut::Products(entries, i);
    if (p.x != (i >> step) * kMul1 || p.y != (i & 65535u) * kMul1) {
      std::fprintf(stderr, "K=%d bad pair %x\n", K, i);
      return false;
    }
  }

  std::mt19937 gen(817 + K);
  for (int t = 0; t < 4096; ++t) {
    uint32_t w[TileDwords(K)];
    for (auto& v : w) v = t < 2 ? -uint32_t(t) : gen();
    for (int lane = 0; lane < 32; ++lane) {
      const LaneWindow<K> win(lane);
      const auto a = w[win.d0], b = w[(win.d0 + 1) % TileDwords(K)];
      uint32_t st[8];
      LaneStates<K>(a, b, 0, win.shift, st);
      if (!CheckPacked<K>(w, lane, st)) return false;
      const auto bits = AlignBit(a, b, 32 - win.shift);
      for (int j = 0; j < 4; ++j) {
        const auto pair = Lut::Products(entries, bits >> (16 - sub2::Offset<K>(2 * j + 1)));
        if (pair.x != (st[2 * j] & 65535u) * kMul1 || pair.y != (st[2 * j + 1] & 65535u) * kMul1)
          return false;
      }
      for (int j = 0; j < 8; ++j)
        if (((bits << sub2::Offset<K>(j)) >> 16) != (st[j] & 65535u)) return false;
    }
  }
  return true;
}

// A stripe transposes one group of columns at a time. Check both group boundaries
// and the last packet of an odd-length stream against a destination-first walk.
bool CheckStripes() {
  for (int count : {1, 3, 18, 40, 128}) {
    size_t expected = 0;
    for (int group = 0; group < 3; ++group) {
      for (int chunk = 0; chunk < count; ++chunk) {
        for (int b = 0; b < sub2::kStripe; ++b) {
          const int column = group * sub2::kStripe + b;
          const size_t index = sub2::StripeBase(column, count) + chunk * sub2::kStripe;
          if (index != expected++) return false;
        }
      }
    }
  }
  return true;
}

// The vector read must feed the original two q chains in tile order.
template <int K>
bool CheckActivations() {
  using Window = sub2::PairedWindow<K>;
  int lds[64]{};
  for (int i = 0; i < 64; ++i) {
    const auto offset = Window::ActivationSlot(i);
    if (offset < 0 || offset >= 64) return false;
    lds[offset] = i;
  }
  for (int lane = 0; lane < 32; ++lane) {
    for (int tile = 0; tile < 8; ++tile) {
      const int start = tile * 8 + (lane & 1) * 4;
      for (int half = 0; half < 2; ++half) {
        const int base = tile * 8 + half * 4;
        if (lds[start + half * 2] != base + Window::First(lane) ||
            lds[start + half * 2 + 1] != base + Window::Second(lane)) return false;
      }
    }
  }
  return true;
}

// A final stripe can cover fewer than 32 blocks, including 2,304 rows.
bool CheckTail(int width) {
  for (int blocks : {4, 16, 32, 36, 128, 144, 320, 512, 528, 4096, 4112}) {
    for (int count : {1, 3, 18, 40, 128}) {
      size_t index = 0;
      for (int group = 0; group < blocks; group += width) {
        for (int chunk = 0; chunk < count; ++chunk) {
          for (int b = group; b < blocks && b < group + width; ++b) {
            if (sub2::StripeBase(b, count, width) + chunk * sub2::StripeWidth(b, blocks, width) != index++) return false;
          }
        }
      }
      if (index != size_t(blocks) * count) return false;
    }
  }
  return true;
}

int main() {
  for (int width : {32, 512, 4096}) if (!CheckTail(width)) return 1;
  if (!CheckActivations<1>() || !CheckActivations<2>()) return 1;
  if (!CheckStripes()) return 1;
  if (!Check<1>() || !Check<15>() || !Check<2>()) return 1;
  std::puts("PASS: 655360 pairs and 393216 lane windows");
}
