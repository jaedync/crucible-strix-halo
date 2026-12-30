// Pure host tests. No checkpoint, HIP runtime, or pixel staging directory is required.
#include "../engine/runtime/vision_token_cache.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cstring>
#include <future>
#include <random>
#include <thread>

namespace {
using namespace crucible;
using Pixels = std::array<uint8_t, 6>;
constexpr Pixels kRgb = {0, 1, 2, 3, 4, 5};

VisionTokenKey Key(uint8_t first) {
  Pixels rgb = kRgb;
  rgb[0] = first;
  return VisionTokenKey::FromRgb("pack", "prep", 1, 2, rgb);
}

template <class F>
void Reject(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  assert(false);
}

void TestKeys() {
  const auto key = Key(0);
  // hashlib.sha256 with LE32 length delimiters, LE32 height and width, then packed RGB.
  constexpr std::array<uint8_t, 32> expected = {
      0xed,0xb6,0xe4,0x9f,0xaa,0x93,0xcf,0x4b,0x0d,0xf9,0x41,0x80,0x31,0xed,0x78,0xd5,
      0x0b,0x29,0x95,0xe5,0x2f,0x43,0x73,0xf4,0x99,0x60,0x33,0xfe,0xa1,0x88,0x0e,0xd3};
  assert(key.digest == expected);
  auto other = key;
  other.tenant[31] = 1;
  VisionTokenCache cache(1024);
  int calls = 0;
  auto encode = [&] { return std::vector<uint16_t>{uint16_t(++calls)}; };
  for (const auto& variant : {key, Key(1), other, VisionTokenKey::FromRgb("pack2", "prep", 1, 2, kRgb),
                              VisionTokenKey::FromRgb("pack", "prep2", 1, 2, kRgb),
                              VisionTokenKey::FromRgb("packp", "rep", 1, 2, kRgb),
                              VisionTokenKey::FromRgb("pack", "prep", 2, 1, kRgb)}) {
    const auto rows = cache.GetOrEncode(variant, 1, encode);
    assert(cache.GetOrEncode(variant, 1, encode) == rows);
  }
  assert(calls == 7);
  Reject([&] { VisionTokenKey::FromRgb("", "prep", 1, 2, kRgb); });
  Reject([&] { VisionTokenKey::FromRgb("pack", "", 1, 2, kRgb); });
  Reject([&] { VisionTokenKey::FromRgb("pack", "prep", 0, 2, kRgb); });
  Reject([&] { VisionTokenKey::FromRgb("pack", "prep", 2, 2, kRgb); });
  Reject([&] { cache.GetOrEncode(key, 2, encode); });
  Reject([&] { cache.GetOrEncode(Key(9), 2, encode); });
  assert(!cache.Lookup(Key(9)));
}

void TestLosslessStorage() {
  std::vector<float> values;
  for (uint32_t bits = 0; bits < 65536; ++bits) values.push_back(std::bit_cast<float>(bits << 16));
  for (bool full_precision : {false, true}) {
    if (full_precision) values.back() = std::bit_cast<float>(0x3f800001u);
    VisionTokenRows rows(values);
    assert(rows.Bytes() == values.size() * (full_precision ? 4 : 2));
    std::vector<float> copy;
    rows.AppendTo(copy, 0, 17);
    rows.AppendTo(copy, 17, rows.Size() - 17);
    assert(copy.size() == values.size());
    assert(std::memcmp(copy.data(), values.data(), copy.size() * sizeof(float)) == 0);
    Reject([&] { rows.AppendTo(copy, 1, SIZE_MAX); });
  }
}

void TestLru() {
  // Model recency independently across different byte charges, refresh, bypass and oversized rows.
  std::mt19937 rng(20261230);
  for (size_t budget : {0, 1, 8, 23, 128}) {
    VisionTokenCache cache(budget);
    std::vector<int> order;
    size_t bytes = 0;
    VisionTokenHandle retained;
    for (int step = 0; step < 2000; ++step) {
      int id = 1 + int(rng() % 10);
      auto pos = std::find(order.begin(), order.end(), id);
      const int mode = int(rng() % 8);
      const bool hit = pos != order.end() && mode > 1;
      int calls = 0;
      auto handle = cache.GetOrEncode(Key(uint8_t(id)), id, [&] {
        ++calls;
        return std::vector<uint16_t>(id, uint16_t(id));
      }, mode == 0 ? "bypass" : mode == 1 ? "refresh" : "auto");
      assert(calls == !hit && handle->Bf16().front() == id);
      if (!retained) retained = handle;
      if (mode != 0 && size_t(2 * id) <= budget) {
        if (pos != order.end()) order.erase(pos);
        else bytes += size_t(2 * id);
        order.push_back(id);
        while (bytes > budget) {
          bytes -= size_t(order.front() * 2);
          order.erase(order.begin());
        }
      }
      assert(cache.Bytes() == bytes);
      assert(cache.Entries() == order.size());
    }
    assert(retained->Bf16().front() == retained->Size());
  }
}

void TestFlight(bool fail) {
  // Zero retention means a late arrival would run the encoder again. Gate publication on all waiters joining.
  VisionTokenCache cache(0);
  constexpr int n = 12;
  std::barrier start(n);
  std::atomic<int> calls = 0;
  std::vector<std::future<VisionTokenHandle>> threads;
  for (int i = 0; i < n; ++i) {
    threads.push_back(std::async(std::launch::async, [&] {
      start.arrive_and_wait();
      return cache.GetOrEncode(Key(0), 1, [&] {
        ++calls;
        while (cache.Waits() < n - 1) std::this_thread::yield();
        // A distinct image must make progress while the first encoder runs.
        cache.GetOrEncode(Key(1), 1, [] { return std::vector<uint16_t>{2}; });
        if (fail) throw std::runtime_error("encoder failed");
        return std::vector<uint16_t>{42};
      });
    }));
  }
  VisionTokenHandle first;
  for (auto& thread : threads) {
    try {
      auto rows = thread.get();
      if (!first) first = rows;
      assert(!fail && rows == first && rows->Bf16()[0] == 42);
    } catch (const std::runtime_error& e) {
      assert(fail && std::string_view(e.what()) == "encoder failed");
    }
  }
  assert(calls == 1 && cache.Entries() == 0);
  auto retry = cache.GetOrEncode(Key(0), 1, [] { return std::vector<uint16_t>{43}; });
  assert(retry->Bf16()[0] == 43);
}

void TestRequestAliases() {
  struct Image { int offset, height, width; std::string digest; };
  std::vector<Image> images{{2, 1, 2, "same"}, {9, 1, 2, "other"}, {20, 1, 2, "same"}};
  std::vector<VisionTokenSpan> spans(3);
  VisionTokenCache cache(0);
  int calls = 0;
  auto bind = [&](int i, uint8_t content) {
    BindVisionSpan(cache, Key(content), "auto", images, spans, i, images[i].offset + 1, 1,
                   [&] { return std::vector<uint16_t>{uint16_t(++calls)}; });
  };
  bind(0, 0);
  auto first = spans[0].rows;
  spans[0].rows.reset();
  bind(1, 1);
  bind(2, 0);
  assert(spans[2].offset == 20 && spans[2].end == 21 && spans[2].rows == first && calls == 2);
  // A caller-supplied digest cannot override the actual key.
  spans.assign(3, {});
  bind(0, 0);
  bind(2, 1);
  assert(spans[0].rows != spans[2].rows && calls == 4);
}
}  // namespace

int main() {
  TestKeys();
  TestLosslessStorage();
  TestLru();
  TestFlight(false);
  TestFlight(true);
  TestRequestAliases();
}
