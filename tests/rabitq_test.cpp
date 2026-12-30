// SPDX-License-Identifier: Apache-2.0
#include "../engine/runtime/rabitq_sampling.h"
#include <cassert>
#include <random>
#include "../engine/exl3/rabitq_cache.h"

using namespace crucible;
using namespace crucible::rabitq;

static void Policy() {
  sampling::Options o;
  o.temperature = 1;
  assert(!MakePlan(o).enabled);
  o.min_p = .005;
  auto p = MakePlan(o);
  assert(p.enabled && p.k == 1 && p.margin <= std::log(.005));
  assert(!MakePlan(o, true).enabled);
  o.presence_penalty = .3;
  o.frequency_penalty = .1;
  o.repetition_penalty = 1.2;
  assert(MakePlan(o).enabled);
  o.repetition_penalty = .99;
  assert(!MakePlan(o).enabled);
  o.repetition_penalty = 1;
  o.frequency_penalty = -.1;
  assert(!MakePlan(o).enabled);
  o.frequency_penalty = 0;
  o.presence_penalty = -.1;
  assert(!MakePlan(o).enabled);
  o.presence_penalty = 0;
  o.top_k = 65;
  assert(!MakePlan(o).enabled);
  o.top_k = 64;
  o.top_p = .95;
  assert(MakePlan(o).k == 64 && !MakePlan(o).mass);
  o.top_k = 0;
  assert(MakePlan(o).mass);
  o.presence_penalty = INFINITY;
  assert(!MakePlan(o).enabled);
  o.presence_penalty = 0;
  o.temperature = INFINITY;
  assert(!MakePlan(o).enabled);
  o.temperature = 0;
  assert(MakePlan(o).enabled);
  o.presence_penalty = .5;
  assert(!MakePlan(o).enabled);
  assert(ResolveHeadScreenMode("v2:head.pca", false));
  assert(!ResolveHeadScreenMode("v2:head.pca", true));
}

static void Certificates() {
  Packet pkt{};
  pkt.count = 2;
  pkt.items[0] = {5, 0};
  pkt.items[1] = {2, -2};
  pkt.peak = 0;
  pkt.omitted = -6;
  sampling::Options o;
  o.temperature = 1;
  o.min_p = .005;
  sampling::PenaltyHistory history({}, 0, 32);
  assert(Verify(pkt, 32, o, history));
  history.Add(5);
  o.presence_penalty = 1;
  assert(!Verify(pkt, 32, o, history));
  o.presence_penalty = 0;
  o.top_p = .95;
  o.min_p = 0;
  pkt.mass = .001;
  assert(Verify(pkt, 32, o, history));
  pkt.mass = .07;
  assert(!Verify(pkt, 32, o, history));
  pkt.mass = .001;
  pkt.omitted = -2;
  assert(!Verify(pkt, 32, o, history));
  o.top_k = 2;
  assert(!Verify(pkt, 32, o, history));
  pkt.omitted = -3;
  assert(Verify(pkt, 32, o, history));
  pkt.bad = 1;
  assert(!Verify(pkt, 32, o, history));
  pkt.bad = 0;
  pkt.mass = INFINITY;
  assert(!Verify(pkt, 32, o, history));
  pkt.mass = 0;
  pkt.items[0].score = NAN;
  assert(!Verify(pkt, 32, o, history));
  pkt.count = kCap;
  assert(!Verify(pkt, 32, o, history));
}

// Each omitted upper bound is valid by construction. Every certified draw
// must match the dense sampler through penalty history additions and rollbacks.
static void Draws() {
  std::mt19937 rng(371);
  sampling::PenaltyHistory h({}, 0, 96);
  for (int step = 0; step < 250; ++step) {
    sampling::Options o;
    o.temperature = step % 2 ? .6 : 1;
    o.top_k = step % 3 == 0 ? 1 + int(rng() % 64) : 0;
    o.min_p = step % 3 == 1 ? .005 : 0;
    o.top_p = o.min_p ? 1 : .95;
    o.presence_penalty = .3;
    o.frequency_penalty = .05;
    o.repetition_penalty = 1.1;
    std::vector<float> x(96);
    Packet pkt{};
    pkt.peak = 10;
    pkt.omitted = -20;
    for (int i = 0; i < 96; ++i) {
      x[i] = i == 0 ? 10 : i < 72 ? (int(rng() % 200) - 100) * .1f : -21.f;
      if (i < 72) pkt.items[pkt.count++] = {i, x[i]};
    }
    pkt.mass = 24 * std::exp(-30 / o.temperature);
    auto d = Verify(pkt, 96, o, h);
    assert(d);
    auto dense = x;
    h.Apply(dense, o);
    int token = sampling::FromLogits(dense, o).KeyedSample(371, step);
    assert(d->KeyedSample(371, step) == token);
    h.Add(token);
    if (rng() % 2) h.Remove(token);
  }
}

static void RoundedTie() {
  sampling::Options o;
  o.top_p = .4;
  o.temperature = 1;
  o.frequency_penalty = 2;
  sampling::PenaltyHistory history({}, 0, 2);
  for (int j = 0; j < 7; ++j) history.Add(1);
  Packet p{};
  p.count = 1;
  p.items[0] = {1, 14};
  p.peak = 14;
  p.omitted = -1e-20f;
  p.mass = std::exp(-14) * (1 + 1e-8);
  const float dense[] = {p.omitted, 14};
  assert(sampling::Draw(dense, o, history, 0) == 0);
  assert(!Verify(p, 2, o, history));
}

static void LostSeed() {
  sampling::Options o;
  o.top_k = 1;
  o.temperature = 1;
  Packet p{};
  p.count = 1;
  p.items[0] = {1, 9};
  p.peak = 10;
  p.omitted = 8;
  assert(!Verify(p, 2, o, {}));
}

static void Cache() {
  CacheHeader h{.width = 128, .rank = 64};
  h.weights[0] = 1;
  h.calibration[0] = 2;
  std::vector<double> basis(h.width * h.rank);
  for (unsigned i = 0; i < h.rank; ++i) basis[i * h.width + i] = 1;
  auto digest = CacheDigest(h, basis);
  assert(CheckCache(h, 128, h.weights, basis, digest));
  assert(!CheckCache(h, 128, {}, basis, digest));
  assert(!CheckCache(h, 256, h.weights, basis, digest));
  h.calibration[3]++;
  assert(!CheckCache(h, 128, h.weights, basis, digest));
  basis[1] = 1;
  assert(!CheckCache(h, 128, h.weights, basis, CacheDigest(h, basis)));
  basis[1] = NAN;
  assert(!CheckCache(h, 128, h.weights, basis, CacheDigest(h, basis)));
}

static void RequestLifetime() {
  struct Engine { Request* rabitq_request = nullptr; } e;
  std::mt19937 rng(9);
  for (int r = 0; r < 500; ++r) {
    try {
      Scope outer(e, {true, false, 1});
      assert(e.rabitq_request == &outer.request && !outer.request.packet);
      for (unsigned j = rng() % 6; j; --j) {
        Scope inner(e, {});
        assert(!e.rabitq_request->plan.enabled);
        if (rng() % 11 == 0) throw std::runtime_error("interrupted pass");
      }
      assert(e.rabitq_request == &outer.request);
    } catch (const std::runtime_error& e) {
      assert(std::string(e.what()) == "interrupted pass");
    }
    assert(!e.rabitq_request);
  }
}

int main() { Policy(); Certificates(); Draws(); Cache(); RequestLifetime(); RoundedTie(); LostSeed(); }
