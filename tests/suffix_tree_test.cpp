// CPU-only: suffix selection, isolation, eviction, and keyed verification.
#include "../engine/runtime/suffix_tree.h"
#include "../engine/runtime/draft_policy.h"
#include "../engine/runtime/sampling_penalty.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>

namespace {
using crucible::SuffixTree;
using Tokens = std::vector<int>;

SuffixTree::Owner Owner(int id) {
  crucible::StateTenant tenant{};
  tenant.back() = uint8_t(id);
  return {tenant, tenant};
}

void BoundedHistory() {
  crucible::LookupIndex history(2, 10);
  std::array<int, 32> scratch;
  assert(history.Tail(scratch).empty());
  Tokens ids(68);
  std::iota(ids.begin(), ids.end(), 1);
  history.Append(ids);
  auto tail = history.Tail(scratch);
  assert(Tokens(tail.begin(), tail.end()) == Tokens(ids.end() - 10, ids.end()));
  tail = history.Tail(scratch, 64);
  assert(Tokens(tail.begin(), tail.end()) == Tokens({65, 66, 67, 68}));
  assert(history.Tail(scratch, 68).empty());
  tail = history.Tail(std::span(scratch).first(2));
  assert(Tokens(tail.begin(), tail.end()) == Tokens({67, 68}));
}

void ShortLocalSplice() {
  // Inject the copy result at the policy boundary. The current list builder normally
  // appends a closing token, so an ordinary history cannot force a singleton at depth 3.
  struct Single : crucible::LookupIndex {
    Single() : LookupIndex(3, 16) { Append(Tokens{11, 12, 13}); }
    Tokens StackedDraft(int) const { return {14}; }
    Tokens Continue(int, int first) const { return {first}; }
  } history;
  SuffixTree tree;
  tree.Publish(Owner(1), Tokens{11, 12, 13, 14, 15, 16});
  assert(tree.Lookup(Owner(0), history, 3, 3) == Tokens({14}));
  assert(tree.Lookup(Owner(1), history, 3, 3) == Tokens({14, 15, 16}));
  assert(tree.Lookup(Owner(1), history, 3, 3, 14) == Tokens({14, 15, 16}));
  assert(tree.Lookup(Owner(1), history, 3, 3, 42).empty());
  assert(tree.Lookup(Owner(2), history, 3, 3).empty());
}

void Selection() {
  SuffixTree tree;
  const auto a = Owner(1);
  const Tokens prefix{9, 1, 2, 3};
  tree.Publish(a, Tokens{1, 2, 3, 4, 5, 6});
  tree.Publish(a, Tokens{2, 3, 8, 9, 0});
  tree.Publish(a, Tokens{2, 3, 8, 7, 0});
  assert(tree.Draft(a, prefix, 2, 8) == Tokens({4, 5, 6}));  // longest suffix, even mid-edge
  assert(tree.Draft(a, prefix, 4, 8).empty());
  assert(tree.Draft(a, prefix, 2, 2, 8) == Tokens({8, 7}));  // neural first token selects another match
  assert(tree.Draft(a, prefix, 2, 8, 42).empty());
  assert(tree.Draft(a, prefix, 2, 0).empty());
  crucible::LookupIndex local(3, 16);
  local.Append(Tokens{1, 2, 3, 90, 91, 1, 2, 3});
  assert(tree.Lookup(a, local, 3, 2) == Tokens({90, 91}));  // local match has priority
  assert(tree.Lookup(a, local, 3, 2, 4) == Tokens({4, 5}));
  tree.Publish(a, Tokens{1, 2, 3, 4, 5, 7});
  tree.Publish(a, Tokens{1, 2, 3, 4, 5, 6});
  tree.Publish(a, Tokens{1, 2, 3, 4, 0, 9});
  tree.Publish(a, Tokens{1, 2, 3, 1, 1, 1});
  assert(tree.Draft(a, prefix, 2, 7) == Tokens({4, 5, 6}));  // most frequent branch at each split
  assert(tree.Draft(a, prefix, 2, 7, 1) == Tokens({1, 1, 1}));
  assert(tree.Draft(a, Tokens{7, 1, 2}, 3, 7).empty());  // no edge across output boundaries
}

void IsolationAndEviction() {
  SuffixTree tree;
  const Tokens ctx{11, 22, 33};
  const auto a = Owner(1);
  auto missing = a;
  missing.wire = crucible::kLocalTenant;
  tree.Publish(missing, Tokens{11, 22, 33, 40, 41});
  assert(tree.Draft(missing, ctx, 3, 7).empty());
  assert(tree.Draft(a, ctx, 3, 7).empty());
  for (int i = 1; i <= SuffixTree::kTenants; ++i) {
    tree.Publish(Owner(i), Tokens{11, 22, 33, i, i + 1});
    assert(tree.Draft(Owner(i), ctx, 3, 7) == Tokens({i, i + 1}));
  }
  for (int i = 1; i <= SuffixTree::kTenants; ++i)
    assert(tree.Draft(Owner(i), ctx, 3, 7) == Tokens({i, i + 1}));
  const auto next = Owner(SuffixTree::kTenants + 1);
  tree.Publish(next, Tokens{11, 22, 33, 99, 100});
  assert(tree.Draft(a, ctx, 3, 7).empty());
  assert(tree.Draft(next, ctx, 3, 7) == Tokens({99, 100}));
  assert(tree.Draft(next, ctx, 3, 7, 1).empty());  // recycled storage has no old edges
  Tokens huge(2 * SuffixTree::kTokens, 12);
  huge.insert(huge.end(), {11, 22, 33, 55, 66});
  tree.Publish(next, huge);
  assert(tree.Draft(next, ctx, 3, 7) == Tokens({55, 66}));
  assert(tree.Draft(next, Tokens{12, 12, 12}, 3, 8) == Tokens(8, 12));
  assert(tree.Draft(Owner(2), ctx, 3, 7) == Tokens({2, 3}));
  assert(tree.MemoryBytes() <= 4 * 1024 * 1024);
}

// Enumerate every occurrence in separate outputs. Compare the compressed tree to
// this independent vote after edge splits, including paths that end inside an edge.
Tokens Reference(const std::vector<Tokens>& corpus, std::span<const int> query, int first) {
  for (; query.size() >= 2; query = query.subspan(1)) {
    std::vector<std::span<const int>> choices;
    for (const auto& text : corpus) {
      for (size_t i = 0; i + query.size() < text.size(); ++i) {
        if (!std::equal(query.begin(), query.end(), text.begin() + i)) continue;
        const auto tail = std::span(text).subspan(i + query.size());
        if (first < 0 || tail.front() == first) choices.push_back(tail);
      }
    }
    Tokens out;
    for (size_t k = 0; k < 7 && !choices.empty(); ++k) {
      std::array<int, 8> votes{};
      int winner = 0, most = 0;
      for (const auto tail : choices) {
        const int token = tail[k];
        if (++votes[token] >= most) {
          winner = token;
          most = votes[token];
        }
      }
      out.push_back(winner);
      std::erase_if(choices, [&](auto tail) { return tail[k] != winner || tail.size() == k + 1; });
    }
    if (out.size() >= 2) return out;
  }
  return {};
}

void Differential() {
  SuffixTree tree;
  std::mt19937 rng(7);
  std::vector<Tokens> corpus;
  for (int i = 0; i < 40; ++i) {
    auto& text = corpus.emplace_back(3 + rng() % 64);
    for (int& token : text) token = int(rng() % 8);
    tree.Publish(Owner(1), text);
    for (int j = 0; j < 10; ++j) {
      const size_t n = 2 + rng() % std::min<size_t>(31, text.size() - 1);
      const auto context = std::span(text).subspan(rng() % (text.size() - n + 1), n);
      const int first = j % 2 ? int(rng() % 8) : -1;
      assert(tree.Draft(Owner(1), context, 2, 7, first) == Reference(corpus, context, first));
    }
  }
}

struct Counts {
  int proposed = 0, accepted = 0, rounds = 0;
  double Yield() const { return double(accepted) / (proposed + rounds); }
};

// Character IDs and a noisy target make the same template vary by seed. The fallback
// is the existing per-request lookup alone, not a model of a particular neural head.
Tokens Decode(const std::string& trace, uint64_t seed, int spec, SuffixTree* tree, Counts& stats) {
  namespace sampling = crucible::sampling;
  sampling::Options o;
  o.seed = seed;
  o.temperature = 0.85;
  o.presence_penalty = 0.3;
  sampling::PenaltyHistory penalties({}, 0, 128);
  crucible::LookupIndex history(8, 256);
  Tokens output;
  while (output.size() < trace.size()) {
    const int depth = std::min(spec, int(trace.size() - output.size()) - 1);
    auto drafts = tree ? tree->Lookup(Owner(1), history, 8, depth) : history.StackedDraft(depth);
    const auto target = [&](size_t row) {
      const size_t pos = output.size() + row;
      std::array<float, 128> logits;
      logits.fill(-100.f);
      logits[int(trace[pos])] = 3.f;
      logits['~'] = 0.f;
      return sampling::Draw(logits, o, penalties, pos);
    };
    const auto verified = spec ? sampling::MatchAccept(drafts, &penalties, target) : Tokens{target(0)};
    stats.proposed += int(drafts.size());
    stats.accepted += int(verified.size()) - 1;
    ++stats.rounds;
    history.ObserveCopy(int(drafts.size()), int(verified.size()) - 1);
    history.Append(verified);
    for (int token : verified) penalties.Add(token);
    output.insert(output.end(), verified.begin(), verified.end());
  }
  if (tree) tree->Publish(Owner(1), output);
  return output;
}

void Replay(const char* name, const std::string& trace) {
  SuffixTree tree;
  Counts serial, local, shared;
  for (uint64_t seed = 1; seed <= 100; ++seed) {
    const auto expected = Decode(trace, seed, 0, nullptr, serial);
    assert(Decode(trace, seed, 7, nullptr, local) == expected);
    assert(Decode(trace, seed, 7, &tree, shared) == expected);
  }
  std::printf("%s seeds=100 parity=%d tokens; accepted/proposed over rounds: "
              "local=%d/%d over %d, shared=%d/%d over %d\n",
              name, serial.rounds, local.accepted, local.proposed, local.rounds,
              shared.accepted, shared.proposed, shared.rounds);
  assert(int64_t(shared.accepted) * local.proposed > int64_t(local.accepted) * shared.proposed);
  assert(shared.Yield() > local.Yield());
  assert(shared.rounds < local.rounds);
  assert(shared.accepted > 0 && shared.accepted < shared.proposed);
}

void TimeLookups() {
  SuffixTree tree;
  Tokens ids(SuffixTree::kTokens);
  std::mt19937 rng(91);
  for (int& id : ids) id = int(rng() % 10000);
  for (int i = 1; i <= SuffixTree::kTenants; ++i) tree.Publish(Owner(i), ids);
  using Clock = std::chrono::steady_clock;
  constexpr int kRuns = 20000;
  int drafted = 0;
  const auto begin = Clock::now();
  for (int i = 0; i < kRuns; ++i) {
    const int start = i % (SuffixTree::kTokens - 40);
    auto ctx = std::span(ids).subspan(start, 32);
    const auto chain = tree.Draft(Owner(SuffixTree::kTenants), ctx, 8, 8);
    drafted += int(chain.size());
    assert(std::equal(chain.begin(), chain.end(), ids.begin() + start + 32));
  }
  const auto us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
  assert(drafted == 8 * kRuns);
  std::printf("%d lookups, 8 drafts: %.3f us/lookup, %zu bytes\n", kRuns, us / kRuns, tree.MemoryBytes());
}
}  // namespace

int main() {
  ShortLocalSplice();
  BoundedHistory();
  Selection();
  IsolationAndEviction();
  Differential();
  Replay("code", "def read_config(path):\n    with open(path) as source:\n        return json.load(source)\n"
                 "def write_config(path, data):\n    with open(path, 'w') as target:\n"
                 "        json.dump(data, target)\n");
  Replay("agent", R"([{"name":"list_dir","arguments":{"path":"src/"}},)"
                  R"({"name":"read_file","arguments":{"path":"src/main.rs"}},)"
                  R"({"name":"run_tests","arguments":{"package":"server"}}])");
  TimeLookups();
}
