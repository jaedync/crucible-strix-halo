// Check every possible adjacent pair, including the suffix needed to advance the trellis.
#include "../bench/kernels/exl3_sub2.h"

#include <cstdio>
#include <random>

using namespace crucible;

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

int main() {
  if (!Check<1>() || !Check<15>() || !Check<2>()) return 1;
  std::puts("PASS: 655360 pairs and 393216 lane windows");
}
