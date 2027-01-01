// Pure host tests. No checkpoint, HIP runtime, or pixel staging directory is required.
#include "../engine/runtime/vision_token_cache.h"
#include "../engine/model/flashnext/vision_slices.h"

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

void TestOversizedRefresh() {
  VisionTokenCache cache(4);
  auto small = [] { return std::vector<uint16_t>{1}; };
  const auto old = cache.GetOrEncode(Key(1), 1, small);
  const auto keep = cache.GetOrEncode(Key(2), 1, small);
  // The shape is unchanged, but this encoder reserves more backing storage than the budget.
  const auto fresh = cache.GetOrEncode(Key(1), 1, [] {
    std::vector<uint16_t> rows{2};
    rows.reserve(3);
    return rows;
  }, "refresh");
  assert(old->Bf16()[0] == 1 && fresh->Bf16()[0] == 2);
  assert(!cache.Lookup(Key(1)) && cache.Lookup(Key(2)) == keep);
  assert(cache.Bytes() == 2 && cache.Entries() == 1);
}

void TestInvalidControls() {
  VisionTokenCache cache(8);
  FlashVisionCache flash("pack");
  ImageInput image;
  image.width = image.height = 32;
  std::vector<uint8_t> rgb(image.Bytes(), 42);
  image.digest = ImageDigest(32, 32, rgb.data(), rgb.size());
  auto images = BindVisionInputs({image, image}, {}, "auto");
  images[1].offset = 2;
  std::vector<VisionTokenSpan> spans(2);
  int calls = 0;
  auto encode = [&] { return std::vector<uint16_t>{uint16_t(++calls)}; };
  BindVisionSpan(cache, Key(0), "auto", images, spans, 0, 1, 1, encode);
  for (const std::string control : {"", "off", "Auto"}) {
    Reject([&] { cache.GetOrEncode(Key(0), 1, encode, control); });
    Reject([&] { BindVisionInputs({image}, {}, control); });
    Reject([&] { BindVisionSpan(cache, Key(0), control, images, spans, 1, 3, 1, encode); });
    assert(spans[1].pending.reservation && !spans[1].rows);
    BoundVisionImage slot(images[0]);
    slot.vision_policy->control = control;
    Reject([&] { flash.Encode(slot, rgb.data(), 1, encode); });
    float x = 0;
    Reject([&] {
      flash.Step(slot, rgb.data(), &x, 0, 1, 1, [&] { ++calls; }, [](float*, const float*) {},
                 encode, [](std::span<const uint16_t>) {});
    });
    assert(!slot.flight && calls == 1);
  }
}

void TestAliasCase() {
  struct Image { int offset, height, width; std::string digest; };
  std::vector<Image> images{{0, 1, 2, "Aa9"}, {2, 1, 2, "aA9"}};
  VisionTokenCache cache(2);
  std::vector<VisionTokenSpan> spans(2);
  auto bind = [&] {
    BindVisionSpan(cache, Key(0), "bypass", images, spans, 0, 1, 1, [] { return std::vector<uint16_t>{1}; });
  };
  bind();
  assert(spans[1].pending.reservation);
  spans.assign(2, {});
  // Only ASCII letters have case. Punctuation separated by 32 must not consume a reservation.
  images[0].digest = "[";
  images[1].digest = "{";
  bind();
  assert(!spans[1].pending.reservation);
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

// The storage of a result does not depend on where its first unrounded value is, also at the end of a packed block.
void TestUnroundedAnywhere() {
  for (const size_t size : {1, 511, 512, 513, 1024, 1337}) {
    std::vector<float> rounded(size, 1.0f);
    assert(VisionTokenRows(rounded).Bytes() == 2 * size);
    for (size_t at = 0; at < size; ++at) {
      auto values = rounded;
      values[at] = std::bit_cast<float>(0x7f800001u);  // a NaN with a low bit
      const VisionTokenRows rows(values);
      std::vector<float> copy;
      rows.AppendTo(copy, 0, size);
      assert(rows.Bytes() == 4 * size && rows.Bf16().empty());
      assert(std::memcmp(copy.data(), values.data(), size * sizeof(float)) == 0);
    }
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
  VisionTokenCache cache(2);
  int calls = 0;
  auto bind = [&](int i, uint8_t content) {
    BindVisionSpan(cache, Key(content), "bypass", images, spans, i, images[i].offset + 1, 1,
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
void TestPendingBudget() {
  // Each group has a second span far beyond the current chunk. A bypass must not pin all 13 buffers.
  struct Image { int offset, height, width; std::string digest; };
  std::vector<Image> images;
  constexpr int groups = 13;
  for (int i = 0; i < 2 * groups; ++i) images.push_back({i, 1, 2, std::to_string(i % groups)});
  VisionTokenCache cache(4);
  std::vector<VisionTokenSpan> spans(images.size());
  std::vector<std::weak_ptr<const VisionTokenRows>> held;
  int calls = 0;
  auto bind = [&](int i) {
    const int id = i % groups;
    BindVisionSpan(cache, Key(uint8_t(id)), "bypass", images, spans, i, i + 1, 2, [&] {
      ++calls;
      return std::vector<uint16_t>{uint16_t(id), 123};
    });
    assert(spans[i].rows->Bf16()[0] == id);
    held.push_back(spans[i].rows);
    spans[i].rows.reset();
    assert(cache.Bytes() == 0);
  };
  for (int i = 0; i < groups; ++i) bind(i);
  assert(std::count_if(held.begin(), held.end(), [](auto& ref) { return !ref.expired(); }) == 1);
  for (int i = groups; i < 2 * groups; ++i) bind(i);
  assert(calls == 2 * groups - 1);
  assert(std::all_of(held.begin(), held.end(), [](auto& ref) { return ref.expired(); }));
  bind(0);
  assert(!held.back().expired());
  spans.clear();
  assert(held.back().expired());
}

struct SliceSlot {
  BoundVisionImage image;
  float residual = 0;
  uint16_t result = 0;
};

struct SliceFixture {
  FlashVisionCache cache{"pack", 32};
  ImageInput image;
  std::vector<uint8_t> rgb;
  enum class Fault { None, Copy, Download, Shape };

  SliceFixture() {
    image.width = image.height = 32;
    rgb.assign(image.Bytes(), 17);
    image.digest = ImageDigest(32, 32, rgb.data(), rgb.size());
  }

  void Step(SliceSlot& slot, int slice, Fault fault = Fault::None, int count = 3) {
    int copies = 0;
    cache.Step(slot.image, slice ? nullptr : rgb.data(), &slot.residual, slice, count, 1,
               [&] {
                 if (slice < 2) ++slot.residual;
                 else slot.result = uint16_t(100 + slot.residual);
               },
               [&](float* to, const float* from) {
                 if (fault == Fault::Copy && ++copies == 2) throw std::runtime_error("copy failed");
                 *to = *from;
               },
               [&] {
                 if (fault == Fault::Download) throw std::runtime_error("download failed");
                 if (fault == Fault::Shape) return std::vector<uint16_t>{};
                 return std::vector<uint16_t>{slot.result};
               },
               [&](std::span<const uint16_t> rows) { slot.result = rows.front(); });
  }
};

void TestSliceFailure(SliceFixture::Fault fault, bool copied_first) {
  SliceFixture f;
  SliceSlot a{f.image}, b{f.image}, c{f.image};
  for (auto* slot : {&a, &b, &c}) f.Step(*slot, 0);
  const int failed = fault == SliceFixture::Fault::Copy ? 1 : 2;
  if (failed == 2) f.Step(a, 1);
  try {
    f.Step(a, failed, fault);
    assert(false);
  } catch (const std::logic_error&) {
    assert(fault == SliceFixture::Fault::Shape);
  } catch (const std::runtime_error&) {
    assert(fault != SliceFixture::Fault::Shape);
  }
  assert(b.image.flight->next == failed && !b.image.flight->ready);
  // Simulate the failing slot closing. Either follower can be the first to advance after a partial copy.
  a.image = BoundVisionImage(f.image);
  for (auto* slot : {copied_first ? &b : &c, copied_first ? &c : &b}) {
    f.Step(*slot, 1);
    f.Step(*slot, 2);
    assert(slot->result == 102);
  }
}

void TestInvalidSlices() {
  SliceFixture f;
  auto images = BindVisionInputs({f.image, f.image}, {}, "bypass");
  SliceSlot first{images[0]}, next{images[1]};
  for (int slice = 0; slice < 3; ++slice) f.Step(first, slice);
  auto& pin = next.image.vision_policy->pin;
  assert(pin.reservation);
  try {
    f.Step(next, 0, SliceFixture::Fault::None, 0);
    assert(false);
  } catch (const std::logic_error&) {
    assert(pin.reservation && !next.image.flight && !next.image.residual);
  }
  for (int slice = 0; slice < 3; ++slice) f.Step(next, slice);
  assert(next.result == 102 && next.residual == 0);
}

void TestSkippedMerger() {
  SliceFixture f;
  SliceSlot slot{f.image};
  f.Step(slot, 0);
  try {
    f.Step(slot, 2);
    assert(false);
  } catch (const std::logic_error&) {
    assert(slot.image.flight && !slot.image.flight->ready);
  }
}

void TestInterleavedSlices() {
  TestSliceFailure(SliceFixture::Fault::Download, false);
  TestSliceFailure(SliceFixture::Fault::Shape, false);
  TestSliceFailure(SliceFixture::Fault::Copy, false);
  TestSliceFailure(SliceFixture::Fault::Copy, true);
  TestInvalidSlices();
  TestSkippedMerger();
  FlashVisionCache cache("pack", 128);
  ImageInput image;
  image.height = image.width = 32;
  std::vector<uint8_t> rgb(image.Bytes(), 21);
  image.digest = ImageDigest(32, 32, rgb.data(), rgb.size());
  auto second = image;
  second.offset = 6;
  int calls = 0;
  struct Slot {
    BoundVisionImage image;
    float residual = 0;
    uint16_t result = 0;
  };
  auto step = [&](Slot& slot, int slice) {
    cache.Step(slot.image, slice ? nullptr : rgb.data(), &slot.residual, slice, 5, 1,
               [&] {
                 assert(slot.residual == slice);
                 ++calls;
                 if (slice < 4) ++slot.residual;
                 else slot.result = uint16_t(100 + slot.residual);
               },
               [](float* to, const float* from) { *to = *from; },
               [&] { return std::vector<uint16_t>{slot.result}; },
               [&](std::span<const uint16_t> rows) { slot.result = rows[0]; });
  };
  auto finish = [&](Slot& slot, int slice) {
    for (; slice < 5; ++slice) step(slot, slice);
    assert(slot.result == 104);
  };
  // One device thread interleaves the two slots. The first one cancels while the second is still behind it.
  Slot b{image};
  {
    Slot a{image};
    step(a, 0);
    step(a, 1);
    step(b, 0);
    step(a, 2);
  }
  finish(b, 1);
  Slot hit{second};
  finish(hit, 0);
  assert(calls == 5);
  auto inputs = BindVisionInputs({image, second}, {}, "bypass");
  Slot first{inputs[0]}, alias{inputs[1]};
  finish(first, 0);
  finish(alias, 0);
  assert(calls == 10);
  Slot tenant{BindVisionInputs({image}, {1}, "auto")[0]};
  finish(tenant, 0);
  assert(calls == 15);
  rgb.back() ^= 1;
  Slot distinct{image};
  finish(distinct, 0);
  assert(calls == 20);

  // Each trial has one racing group. Cancel arbitrary participants, but keep one live from the start.
  std::mt19937 rng(761);
  for (int trial = 0; trial < 100; ++trial) {
    rgb[0] = uint8_t(trial);
    rgb[1] = 99;
    const auto start = calls;
    std::vector<std::pair<std::unique_ptr<Slot>, int>> group;
    for (int i = 0; i < 6; ++i) group.emplace_back(std::make_unique<Slot>(Slot{image}), 0);
    step(*group.front().first, 0);
    group.front().second = 1;
    while (!group.empty()) {
      auto it = group.begin() + rng() % group.size();
      if (it != group.begin() && rng() % 4 == 0) {
        group.erase(it);
        continue;
      }
      step(*it->first, it->second++);
      if (it->second == 5) {
        assert(it->first->result == 104);
        group.erase(it);
      }
    }
    assert(calls - start == 5);
  }
}
}  // namespace

int main() {
  TestKeys();
  TestOversizedRefresh();
  TestAliasCase();
  TestInvalidControls();
  TestLosslessStorage();
  TestUnroundedAnywhere();
  TestLru();
  TestFlight(false);
  TestFlight(true);
  TestRequestAliases();
  TestPendingBudget();
  TestInterleavedSlices();
}
