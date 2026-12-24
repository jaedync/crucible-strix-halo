// A remote prompt sends the unsampled final row. Check the decoder against
// local generation at the same seed, including one accepted draft and a correction.
#include "batch_snapshot_fixture.h"
#include "batch_mock_engine.h"
#include "../engine/gfx1151/limits.h"
#include "../engine/serve/batch_conversation_cache.h"
#include "../engine/serve/pd_handoff.h"
#include <set>
using namespace crucible;

namespace {
struct Target : MockEngine {
  HeadScreenHint hint = HeadScreenHint::kGreedy;
  mutable HeadScreenHint captured = HeadScreenHint::kGreedy;
  HeadScreenHint SetHeadScreenHint(HeadScreenHint next) { return std::exchange(hint, next); }
  std::vector<float> CopyLogits(int count, int row = 0) const {
    captured = hint;
    auto logits = MockEngine::CopyLogits(count, row);
    // Repetition can change the first winner only if its prompt membership
    // survived the transfer. Use positive scores so a divisor matters.
    logits.at(7) = 4;
    logits.at(8) = 3.75f;
    return logits;
  }
};

void CheckSampledTurn(ServeRequest request, std::set<int>& first_tokens) {
  Target reference;
  reference.prefill_rows = 4;
  BatchSession<Target> local(reference, 1);
  const auto expected = Complete(local, 1, request);
  assert(expected.size() == 3);
  first_tokens.insert(expected.front());
  if (request.sampling.temperature == 0) assert(expected.front() == 8);

  Target producer;
  producer.prefill_rows = 4;
  BatchSession<Target> source(producer, 1);
  std::shared_ptr<const PromptOutputs> snapshot;
  BatchCacheHooks send;
  send.pd_claim = [](const auto&) { return BatchCacheHooks::PdRestore{}; };
  send.pd_export = [&](uint64_t, const ServeRequest&, int greedy, std::vector<float> row) {
    assert(greedy == 7 && row.size() == 16);
    for (int id = 0; id < 16; ++id) {
      const float expected_score = id == 7 ? 4.f : id == 8 ? 3.75f : -float(std::abs(7 - id));
      assert(row.at(id) == expected_score);
    }
    assert(producer.captured == HeadScreenHint::kExact);
    snapshot = std::make_shared<PromptOutputs>(PromptOutputs{greedy,
        std::make_shared<const std::vector<float>>(std::move(row)), true});
    return [] {};
  };
  source.SetCacheHooks(send);
  BatchSpecHooks spec;
  spec.check = [](const auto&) { return std::string{}; };
  spec.open = [](auto, auto, const auto&, size_t) {};
  spec.close = [](auto) {};
  spec.first = [](auto, int) { assert(false); };
  spec.step = [](auto, int, size_t, uint64_t) { return std::vector<int>{}; };
  spec.chunk = [&](auto, size_t, int, bool) { producer.last = {0}; };
  source.SetSpecHooks(spec);
  request.spec = 4;
  request.pd_ticket = std::string(64, 'd');
  const auto normalized = ParseServeRequest(
      R"({"ids":[7,7,1,2,3,6],"temperature":0,"spec":4,"stop_ids":[],"max_tokens":2,"pd_full_logits":1,"pd_ticket":")"
      + request.pd_ticket + R"("})", 64);
  assert(normalized.ids == request.ids && !normalized.sampling.HostDraw() && normalized.pd_full_logits);
  source.Open(1, normalized, true);
  assert(source.Prefill(1).empty());
  assert(source.Prefill(1).empty());
  assert(snapshot && producer.copied_logits == 1);
  source.Close(1);

  Target decoder;
  decoder.prefill_rows = 4;
  BatchSession<Target> target(decoder, 1);
  BatchCacheHooks receive;
  receive.restore = [](const ServeRequest&) -> BatchRestore {
    assert(false && "remote import unexpectedly fell back to the ordinary cache");
    return {};
  };
  receive.pd_claim = [&](const auto&) {
    return [&](const ServeRequest& r) {
      BatchRestore hit{r.ids.size()};
      hit.pd_outputs = snapshot;
      return hit;
    };
  };
  target.SetCacheHooks(receive);
  auto history = sampling::RequestPenalties(request.ids, request.sampling, 16);
  spec.chunk = [](auto, size_t, int, bool) { assert(false); };
  spec.first = [&](auto, int token) {
    assert(token == expected[0]);
    if (history.Active()) history.Add(token);
  };
  const std::vector<int> drafts{expected[1], (expected[2] + 1) % 16};
  spec.propose = [&](uint64_t, int last, size_t, uint64_t position, int cap) {
    assert(position == request.ids.size() + 1 && last == expected[0] && cap >= 2);
    return VerifySpan{0, {last, drafts[0], drafts[1]}, 0, 3};
  };
  spec.accept = [&](uint64_t, int first, std::span<const int> greedy) {
    return sampling::MatchAcceptPhased(drafts, greedy, request.sampling, request, request.Initial(),
        request.ids.size() + 1, {}, 16, [&](int row) { return decoder.CopyLogits(1, first + row); }, &history);
  };
  spec.settle = [] {};
  target.SetSpecHooks(spec);
  request.cache_control = "refresh";
  const auto first = target.Open(2, request);
  assert(first.at(0).token == expected[0] && decoder.copied_logits == 0);
  const auto verified = target.VerifyStep({2});
  assert(verified.at(0).token == expected[1] && verified.at(1).token == expected[2]);
  assert(verified.at(1).token != drafts[1] && !target.Active());
  assert(decoder.pass_widths == std::vector<int>{3});
}
}  // namespace

int main() {
  std::set<int> draws;
  auto request = Request(6, 3, 1.25);
  request.ids = {7, 7, 1, 2, 3, 6};
  request.sampling.top_k = 4;
  for (uint64_t seed = 1; seed <= 16; ++seed) {
    request.sampling.seed = seed;
    CheckSampledTurn(request, draws);
  }
  assert(draws.size() >= 2);
  request.sampling.top_k = 0;
  CheckSampledTurn(request, draws);
  request.sampling.top_p = 0.85;
  CheckSampledTurn(request, draws);
  request.sampling.min_p = 0.05;
  CheckSampledTurn(request, draws);
  request.sampling.frequency_penalty = 0.4;
  CheckSampledTurn(request, draws);
  request.sampling.presence_penalty = 1.5;
  CheckSampledTurn(request, draws);
  request.sampling.repetition_penalty = 2;
  CheckSampledTurn(request, draws);
  request.sampling.temperature = 0;
  CheckSampledTurn(request, draws);

  // H1 regression: thinking_dry (thinking_sampling) is allowed under --pd-sampled and rejected without it,
  // while output_sampling and tool_sampling remain rejected on PD.
  const auto dry_req = ParseServeRequest(
      R"({"ids":[7,7,1,2,3,6],"temperature":0.7,"spec":0,"max_tokens":3,"thinking_dry":{"multiplier":0.8,"base":1.75,"allowed_length":8,"range":1024,"penalty_cap":12.0},"think_end_id":14,"in_thinking":1})",
      64);
  assert(dry_req.thinking_sampling.has_value());
  pd::Check(dry_req, /*mtp=*/false, /*sampled=*/true);
  bool rejected_unsampled = false;
  try { pd::Check(dry_req, /*mtp=*/false, /*sampled=*/false); } catch (const std::runtime_error&) { rejected_unsampled = true; }
  assert(rejected_unsampled);

  const auto greedy_dry_req = ParseServeRequest(
      R"({"ids":[7,7,1,2,3,6],"temperature":0,"spec":0,"max_tokens":3,"thinking_dry":{"multiplier":0.8},"think_end_id":14,"in_thinking":1})",
      64);
  pd::Check(greedy_dry_req, /*mtp=*/false, /*sampled=*/true);
  bool rejected_greedy_unsampled = false;
  try { pd::Check(greedy_dry_req, /*mtp=*/false, /*sampled=*/false); } catch (const std::runtime_error&) { rejected_greedy_unsampled = true; }
  assert(rejected_greedy_unsampled);

  const auto out_req = ParseServeRequest(
      R"({"ids":[7,7,1,2,3,6],"temperature":0.7,"spec":0,"max_tokens":3,"output_sampling":{"temperature":0.5},"think_end_id":14,"in_thinking":1})",
      64);
  bool rejected_output = false;
  try { pd::Check(out_req, /*mtp=*/false, /*sampled=*/true); } catch (const std::runtime_error&) { rejected_output = true; }
  assert(rejected_output);
}
