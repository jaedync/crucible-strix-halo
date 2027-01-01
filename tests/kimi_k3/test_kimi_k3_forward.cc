// Kimi K3 tiny model, all layers: parity with the independent FP64 oracle, prefill splits, prefix restore, rollback after
// an error, random event orders, and threads that share one set of weights.
#include "fixture.h"
#include "oracle.h"

#include <memory>
#include <thread>

using namespace kimi_k3_test;
using Values = std::vector<float>;
using Tokens = std::vector<int>;
using k3::AttentionPath;

namespace {

Values RunAll(const k3::KimiK3RefWeights& w, const Tokens& tokens, AttentionPath path = AttentionPath::kDecompressed) {
  k3::KimiK3State state(w.geometry, w.schedule);
  return k3::Forward(w, tokens, state, path);
}

std::span<const float> RowOf(const Values& rows, int row, int width) {
  return std::span<const float>(rows).subspan(size_t(row) * size_t(width), size_t(width));
}

void TestOracleParity() {
  for (const bool dsa : {false, true}) {
    for (uint64_t seed = 1; seed <= 4; ++seed) {
      const auto w = RandomWeights(TinyGeometry(dsa), seed);
      Random rng(seed + 100);
      const int count = 24;  // past the tiny top-k of 5
      const Tokens tokens = RandomTokens(rng, count, w.geometry.vocab);
      const auto want = oracle::Run(w, tokens);
      for (const AttentionPath path : {AttentionPath::kDecompressed, AttentionPath::kAbsorbed}) {
        k3::KimiK3State state(w.geometry, w.schedule);
        k3::ForwardTrace trace;
        const Values logits = k3::Forward(w, tokens, state, path, &trace);
        CHECK(logits.size() == size_t(count) * size_t(w.geometry.vocab) && state.tokens == tokens);
        double worst = 0.0;
        for (int t = 0; t < count; ++t) {
          for (int l = 0; l < w.geometry.layers; ++l) {
            worst = std::max(worst, oracle::MaxRelDiff(RowOf(trace.attention[size_t(l)], t, w.geometry.hidden),
                                                       want.attention[size_t(l)][size_t(t)]));
            worst = std::max(worst, oracle::MaxRelDiff(RowOf(trace.mlp[size_t(l)], t, w.geometry.hidden),
                                                       want.mlp[size_t(l)][size_t(t)]));
          }
          worst = std::max(
              worst, oracle::MaxRelDiff(RowOf(trace.output_residual, t, w.geometry.hidden), want.residual[size_t(t)]));
          worst = std::max(worst, oracle::MaxRelDiff(RowOf(logits, t, w.geometry.vocab), want.logits[size_t(t)]));
        }
        std::printf("oracle parity dsa=%d seed=%d path=%d: worst relative difference %.2e\n", int(dsa), int(seed),
                    int(path), worst);
        // Nine layers of norms amplify FP32 rounding: one step in the embedding alone moves the oracle by up to 1e-4.
        // TestLayerParity has the tight bound.
        CHECK(worst < 2e-3);
      }
    }
  }
}

// Each sublayer by itself on the input of the oracle, so no rounding error comes from the layer before.
void TestLayerParity() {
  double worst = 0.0;
  for (const bool dsa : {false, true}) {
    for (uint64_t seed = 1; seed <= 4; ++seed) {
      const auto w = RandomWeights(TinyGeometry(dsa), seed);
      const auto& g = w.geometry;
      Random rng(seed + 100);
      const auto want = oracle::Run(w, RandomTokens(rng, 24, g.vocab));
      for (size_t l = 0; l < w.layers.size(); ++l) {
        const auto& lw = w.layers[l];
        k3::KdaState recurrent(g);
        k3::GlobalCache cache;
        for (size_t t = 0; t < 24; ++t) {
          const auto& a = want.attention_input[l][t];
          const auto& m = want.mlp_input[l][t];
          const Values x(a.begin(), a.end()), z(m.begin(), m.end());
          Values y;
          if (w.schedule.attention[l] == k3::AttentionKind::kKda) {
            y = k3::KdaStep(lw.kda, g, recurrent, x);
          } else {
            k3::AppendGlobalRow(lw.mla, lw.indexer, g, x, cache);
            y = k3::GlobalAttention(lw.mla, lw.indexer, g, x, cache, int(t), AttentionPath::kAbsorbed);
          }
          worst = std::max(worst, oracle::MaxRelDiff(y, want.attention[l][t]));
          y = w.schedule.mlp[l] == k3::MlpKind::kDense ? k3::RunGlu(lw.dense, z, g.situ_gate_cap, g.situ_up_cap)
                                                       : k3::LatentMoe(lw.moe, g, z);
          worst = std::max(worst, oracle::MaxRelDiff(y, want.mlp[l][t]));
        }
      }
    }
  }
  std::printf("layer parity: worst relative difference %.2e\n", worst);
  CHECK(worst < 1e-5);
}

// The recurrent state after each token: the matrix of each head and the three filter histories.
void TestRecurrentStateParity() {
  const auto w = RandomWeights(TinyGeometry(true), 5);
  Random rng(6);
  const Tokens tokens = RandomTokens(rng, 12, w.geometry.vocab);
  const auto want = oracle::Run(w, tokens);
  k3::KimiK3State state(w.geometry, w.schedule);
  for (size_t t = 0; t < tokens.size(); ++t) {
    k3::Forward(w, std::span(tokens).subspan(t, 1), state, AttentionPath::kAbsorbed);
    for (size_t l = 0; l < state.kda.size(); ++l) {
      if (w.schedule.attention[l] != k3::AttentionKind::kKda) continue;
      CHECK(oracle::MaxRelDiff(state.kda[l].matrix, want.kda[l].matrix[t]) < 1e-3);
      CHECK(oracle::MaxRelDiff(state.kda[l].history, want.kda[l].history[t]) < 1e-3);
    }
  }
  CHECK(MaxDiff(Values{200, NAN, 1}, Values{1, 1, 1}) == INFINITY && MaxDiff(Values{NAN}, Values{1}) == INFINITY);
  CHECK(oracle::MaxRelDiff(Values{200, NAN, 1}, {1, 1, 1}) == INFINITY);
}

// With a top-k of at least the sequence length, the sparse mode is the dense mode.
void TestSparseCoversDense() {
  auto sparse = RandomWeights(TinyGeometry(true), 21);
  sparse.geometry.index_topk = 64;
  auto dense = sparse;
  dense.geometry = TinyGeometry(false);
  dense.schedule = TinySchedule(dense.geometry);
  Random rng(22);
  const Tokens tokens = RandomTokens(rng, 20, 11);
  CHECK(RunAll(sparse, tokens) == RunAll(dense, tokens));
  sparse.geometry.index_topk = 5;
  const Values cut = RunAll(sparse, tokens), all = RunAll(dense, tokens);
  CHECK(MaxDiff(RowOf(cut, 4, 11), RowOf(all, 4, 11)) == 0.0f);  // five keys: nothing to drop yet
  CHECK(MaxDiff(RowOf(cut, 19, 11), RowOf(all, 19, 11)) > 1e-3f);
}

void TestPrefillSplits() {
  for (const bool dsa : {false, true}) {
    const auto w = RandomWeights(TinyGeometry(dsa), 31);
    Random rng(32);
    const Tokens tokens = RandomTokens(rng, 70, 11);
    const Values whole = RunAll(w, tokens), absorbed = RunAll(w, tokens, AttentionPath::kAbsorbed);
    CHECK(MaxDiff(whole, absorbed) < 1e-3f);
    for (const int chunk : {1, 3, 4, 31, 32, 33}) {
      k3::KimiK3State state(w.geometry, w.schedule);
      Values rows;
      for (size_t at = 0; at < tokens.size(); at += size_t(chunk)) {
        const size_t end = std::min(tokens.size(), at + size_t(chunk));
        const Values part =
            k3::Forward(w, std::span(tokens).subspan(at, end - at), state, AttentionPath::kDecompressed);
        rows.insert(rows.end(), part.begin(), part.end());
      }
      CHECK(rows == whole);  // the same arithmetic in another order of calls: the bits are equal
    }
    // Prefill with the decompressed path, then decode with the absorbed path.
    k3::KimiK3State state(w.geometry, w.schedule);
    k3::Forward(w, std::span(tokens).first(50), state, AttentionPath::kDecompressed);
    Values tail;
    for (size_t t = 50; t < tokens.size(); ++t) {
      const Values row = k3::Forward(w, std::span(tokens).subspan(t, 1), state, AttentionPath::kAbsorbed);
      tail.insert(tail.end(), row.begin(), row.end());
    }
    CHECK(MaxDiff(tail, std::span(whole).subspan(50 * 11)) < 1e-3f);
  }
}

void TestRestore() {
  const auto w = RandomWeights(TinyGeometry(true), 41);
  const Tokens shared = {1, 2, 3, 4, 5, 6, 7}, first = {8, 9, 10}, second = {0, 3};
  k3::KimiK3State state(w.geometry, w.schedule);
  k3::Forward(w, shared, state, AttentionPath::kDecompressed);
  const k3::KimiK3Checkpoint saved = k3::SaveCheckpoint(state);
  k3::Forward(w, first, state, AttentionPath::kDecompressed);
  const k3::KimiK3Checkpoint longer = k3::SaveCheckpoint(state);
  k3::RestoreCheckpoint(saved, state);
  CHECK(state.tokens == shared);
  const Values got = k3::Forward(w, second, state, AttentionPath::kDecompressed);
  Tokens joined = shared;
  joined.insert(joined.end(), second.begin(), second.end());
  const Values want = RunAll(w, joined);
  CHECK(MaxDiff(got, std::span(want).subspan(7 * 11)) == 0.0f);

  // The state no longer holds the rows of the longer prefix, and a slot with other tokens never held them.
  const Values before =
      k3::Forward(w, Tokens{5}, *std::make_unique<k3::KimiK3State>(state), AttentionPath::kDecompressed);
  CHECK_REFUSES(k3::RestoreCheckpoint(longer, state), "prefix");
  k3::KimiK3State other(w.geometry, w.schedule);
  k3::Forward(w, Tokens{1, 2, 3, 4, 5, 6, 8, 8}, other, AttentionPath::kDecompressed);
  CHECK_REFUSES(k3::RestoreCheckpoint(saved, other), "prefix");
  CHECK(state.tokens == joined && k3::Forward(w, Tokens{5}, state, AttentionPath::kDecompressed) == before);

  // The same damage in the state and in its checkpoint does not hide it.
  auto unscheduled = state;
  unscheduled.schedule.attention.clear();
  const auto same_damage = k3::SaveCheckpoint(unscheduled);
  CHECK_REFUSES(k3::RestoreCheckpoint(same_damage, unscheduled), "schedule");

  // A damaged state or checkpoint is refused before a pass reads it.
  auto damaged = saved;
  damaged.kda.clear();
  CHECK_REFUSES(k3::RestoreCheckpoint(damaged, state), "damaged");
  damaged = saved;
  damaged.kda[1].history.pop_back();
  CHECK_REFUSES(k3::RestoreCheckpoint(damaged, state), "damaged");
  const auto broken_state = [&](auto edit) {
    auto copy = state;
    edit(copy);
    return [&w, copy]() mutable { return k3::Forward(w, Tokens{1}, copy, AttentionPath::kAbsorbed); };
  };
  CHECK_REFUSES(broken_state([](auto& s) { s.kda[0].matrix.clear(); })(), "damaged");
  CHECK_REFUSES(broken_state([](auto& s) { s.global.pop_back(); })(), "damaged");
  CHECK_REFUSES(broken_state([](auto& s) { s.global[3].rows.pop_back(); })(), "damaged");
  CHECK_REFUSES(broken_state([](auto& s) { s.global[3].index.clear(); })(), "damaged");
  CHECK_REFUSES(broken_state([](auto& s) { s.tokens.pop_back(); })(), "damaged");
}

void TestRefusedInput() {
  const auto w = RandomWeights(TinyGeometry(true), 51);
  const auto run = [&](const Tokens& tokens) { return RunAll(w, tokens); };
  CHECK_REFUSES(run({}), "token");
  CHECK_REFUSES(run({1, 11}), "token");
  CHECK_REFUSES(run({-1}), "token");
  auto short_context = w;
  short_context.geometry.max_positions = 4;
  CHECK_REFUSES(RunAll(short_context, {1, 2, 3, 4, 5}), "max_positions");
  k3::KimiK3State dense(TinyGeometry(false), TinySchedule(TinyGeometry(false)));
  CHECK_REFUSES(k3::Forward(w, Tokens{1}, dense, AttentionPath::kAbsorbed), "state");

  const auto broken = [&](auto edit) {
    auto copy = w;
    edit(copy);
    return [copy] { k3::RequireShapes(copy); };
  };
  k3::RequireShapes(w);
  CHECK_REFUSES(broken([](auto& b) { b.embed.pop_back(); })(), "embed");
  CHECK_REFUSES(broken([](auto& b) { b.layers.pop_back(); })(), "layers");
  CHECK_REFUSES(broken([](auto& b) { b.layers[0].kda.g.resize(4 * 16); })(),
                "layer 0 kda.g");  // one shared narrow gate
  CHECK_REFUSES(broken([](auto& b) { b.layers[1].kda.a_log.resize(2); })(), "layer 1 kda.a_log");
  CHECK_REFUSES(broken([](auto& b) { b.layers[3].mla.q_b.resize(2 * 4 * 6); })(),
                "layer 3 mla.q_b");  // no extra channels
  CHECK_REFUSES(broken([](auto& b) { b.layers[8].indexer.k_norm_bias.clear(); })(), "layer 8 indexer.k_norm_bias");
  CHECK_REFUSES(broken([](auto& b) { b.layers[2].moe.norm.resize(16); })(), "layer 2 moe.norm");  // the norm is latent
  CHECK_REFUSES(broken([](auto& b) { b.layers[2].moe.experts.pop_back(); })(), "layer 2 moe.experts");
  CHECK_REFUSES(broken([](auto& b) { b.layers[2].moe.shared.mid = 6; })(), "layer 2 moe.shared");
  CHECK_REFUSES(broken([](auto& b) { b.layers[0].dense.in = 8; })(), "layer 0 dense");
  CHECK_REFUSES(broken([](auto& b) { b.layers[5].mlp_read.projection.pop_back(); })(), "layer 5 mlp_read");
  CHECK_REFUSES(broken([](auto& b) { b.schedule.attention[3] = k3::AttentionKind::kGatedMla; })(), "schedule");
  CHECK_REFUSES(broken([](auto& b) { std::swap(b.schedule.mlp[0], b.schedule.mlp[1]); })(), "schedule");
  CHECK_REFUSES(broken([](auto& b) { b.schedule.kda_layers = INT32_MAX; })(), "schedule");
  auto no_frequency = w.geometry;
  no_frequency.moe_layer_freq = 0;
  CHECK_REFUSES(k3::RequireMatches(no_frequency, w.schedule), "moe_layer_freq");
}

// An error in the middle of a step leaves the slot as it was before the step.
void TestRollbackAfterError() {
  const auto w = RandomWeights(TinyGeometry(true), 61);
  auto poisoned = w;
  poisoned.layers[7].indexer.wk.assign(w.layers[7].indexer.wk.size(), NAN);  // fails after the KDA states moved
  k3::KimiK3State state(w.geometry, w.schedule), clean(w.geometry, w.schedule);
  const Tokens prompt = {3, 1, 4, 1, 5};
  k3::Forward(w, prompt, state, AttentionPath::kAbsorbed);
  k3::Forward(w, prompt, clean, AttentionPath::kAbsorbed);
  CHECK_REFUSES(k3::Forward(poisoned, Tokens{9, 2}, state, AttentionPath::kAbsorbed), "finite");
  CHECK(state.tokens == prompt && state == clean);
  CHECK(k3::Forward(w, Tokens{9, 2}, state, AttentionPath::kAbsorbed) ==
        k3::Forward(w, Tokens{9, 2}, clean, AttentionPath::kAbsorbed));
}

// Random orders of steps, errors, saves and restores on one slot. After each step the last logits equal a fresh run.
void TestEventOrders() {
  const auto w = RandomWeights(TinyGeometry(true), 71);
  auto poisoned = w;
  poisoned.layers[8].indexer.weights_proj.assign(w.layers[8].indexer.weights_proj.size(), INFINITY);
  int restored = 0, refused = 0, failed = 0;
  for (uint64_t seed = 1; seed <= 12; ++seed) {
    Random rng(seed);
    k3::KimiK3State state(w.geometry, w.schedule);
    Tokens model;  // what the slot must hold
    std::vector<k3::KimiK3Checkpoint> saved;
    for (int event = 0; event < 30; ++event) {
      const int kind = rng.Below(10);
      if (kind < 5) {
        const Tokens add = RandomTokens(rng, 1 + rng.Below(6), 3);  // three token values: prefixes match by chance too
        const Values got = k3::Forward(w, add, state, AttentionPath::kDecompressed);
        model.insert(model.end(), add.begin(), add.end());
        const Values want = RunAll(w, model);
        CHECK(MaxDiff(RowOf(got, int(add.size()) - 1, 11), RowOf(want, int(model.size()) - 1, 11)) == 0.0f);
      } else if (kind < 6) {
        ++failed;
        CHECK_REFUSES(k3::Forward(poisoned, Tokens{1, 2}, state, AttentionPath::kDecompressed), "finite");
      } else if (kind < 8) {
        saved.push_back(k3::SaveCheckpoint(state));
      } else if (!saved.empty()) {
        const auto& point = saved[size_t(rng.Below(int(saved.size())))];
        const bool prefix =
            point.tokens.size() <= model.size() && std::equal(point.tokens.begin(), point.tokens.end(), model.begin());
        if (prefix) {
          ++restored;
          k3::RestoreCheckpoint(point, state);
          model = point.tokens;
        } else {
          ++refused;
          CHECK_REFUSES(k3::RestoreCheckpoint(point, state), "prefix");
        }
      }
      CHECK(state.tokens == model);
    }
  }
  CHECK(restored > 20 && refused > 5 && failed > 10);
}

void TestSharedWeightsAcrossThreads() {
  const auto w = RandomWeights(TinyGeometry(true), 81);
  Random rng(82);
  std::vector<Tokens> prompts;
  std::vector<Values> want, got(4);
  for (int i = 0; i < 4; ++i) {
    prompts.push_back(RandomTokens(rng, 16 + i, 11));
    want.push_back(RunAll(w, prompts.back()));
  }
  std::vector<std::thread> threads;
  for (size_t i = 0; i < 4; ++i) threads.emplace_back([&, i] { got[i] = RunAll(w, prompts[i]); });
  for (auto& thread : threads) thread.join();
  CHECK(got == want);
}

}  // namespace

int main() {
  TestOracleParity();
  TestLayerParity();
  TestRecurrentStateParity();
  TestSparseCoversDense();
  TestPrefillSplits();
  TestRestore();
  TestRefusedInput();
  TestRollbackAfterError();
  TestEventOrders();
  TestSharedWeightsAcrossThreads();
  return Report("kimi_k3_forward");
}
