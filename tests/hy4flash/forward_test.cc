#include "tiny.h"

#include <cassert>
#include <iostream>
#include <random>

using namespace crucible::hy4flash;

static void TestRouter() {
  Vec scores(512, 0), bias(512, 0);
  scores[511] = -2;
  bias[511] = 2;
  auto selected = Route(scores, bias, 16);
  assert(selected.ids.size() == 16 && selected.ids[0] == 511 && selected.ids.back() == 14);
  assert(std::abs(Sum(selected.weights) - 3.998f) < 2e-6f);
  assert(selected.weights[0] < selected.weights[1]);
  scores[4] = std::numeric_limits<float>::quiet_NaN();
  assert(Route(scores, bias, 16).ids.back() == 15);
  assert(std::abs(SwiGlu(20, -11, true) + 100 / (1 + std::exp(-10.f))) < 1e-5f);
  assert(SwiGlu(-15, 1, true) > -0.00001f);
  assert(SwiGlu(20, 11, false) > 200);
}

static void TestIndices() {
  Vec scores(514);
  std::iota(scores.begin(), scores.end(), 0.f);
  const auto ids = SelectGroups(scores, 2055);
  assert(ids.size() == 2048 && ids.front() == 2048 && ids.back() == 2055);
  assert(SelectGroups({}, 0) == std::vector<int>{0});
  assert(Sliding(511).front() == 0 && Sliding(512).front() == 1);
  assert(Sliding(512).size() == 512 && Sliding(512).back() == 512);
  for (int p = 0; p < 2056; ++p) {
    const auto result = SelectGroups(scores, p);
    assert(result.size() == std::min(511, p / 4) * 4u + p % 4 + 1);
    assert(result.back() == p && *std::max_element(result.begin(), result.end()) == p);
  }
}

static void TestForward() {
  test::Tiny gen(123);
  const auto model = gen.Model();
  const auto draft = gen.Draft();
  const std::array<int, 9> tokens{7, 1, 0, 12, 3, 1, 4, 2, 1};
  const auto full = Forward(model, tokens);
  assert(full.layers.size() == 42 && full.logits.size() == model.embedding.size());
  assert(full.layers[0].selected.size() == 5 && full.layers[2].selected.size() == 9);
  const auto drafts = DraftBlock(model, draft, full, 4);
  assert(drafts.size() == 7);
  assert(drafts[0].low.size() == 128);
  for (const auto& d : drafts) assert(std::isfinite(d.confidence) && std::isfinite(Sum(d.logits)));
  auto changed = full;
  changed.layers[25].selected.clear();
  assert(DraftBlock(model, draft, changed, 4).front().logits != drafts.front().logits);
  ReferenceState incremental;
  for (int id : tokens) Advance(model, id, incremental);
  assert(incremental.logits == full.logits);
  std::array<int, kSlots + 1> greedy;
  int seed = 4;
  for (auto& id : greedy) {
    Advance(model, seed, incremental);
    id = seed = TopIds(incremental.logits, 1).front();
  }
  for (int accepted = 0; accepted <= kSlots; ++accepted) {
    auto prefix = full;
    auto candidates = greedy;
    candidates[accepted] = (candidates[accepted] + 1) % test::Tiny::vocab;
    auto out = VerifyBlock(model, prefix, 4, std::span(candidates).first(kSlots));
    assert(out.size() == size_t(accepted + 1) && std::equal(out.begin(), out.end(), greedy.begin()));
    assert(prefix.layers[41].kv.size() == tokens.size() + out.size());
  }
  auto altered = model;
  altered.layers[1].engram.reset();
  assert(Forward(altered, tokens).logits != full.logits);
  assert(std::isfinite(Sum(full.logits)));
}

int main() {
  TestRouter();
  TestIndices();
  TestForward();
  std::cout << "HY4.1 CPU reference: 42 layers, 7 draft slots passed\n";
}
