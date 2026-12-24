// Checks the engine rules that schedForkPd.qnt assumes, on the real BatchSession and the real paged KV pool with the
// fake engine of tests/batch_fork_test.cpp. It needs no GPU. README.md has the build command and the list of rules.
#define BATCH_FORK_TEST_LIBRARY
#include "../../batch_fork_test.cpp"

namespace {

template <class F>
std::string Refusal(F&& open) {
  try {
    open();
  } catch (const RecoverableOpenError& error) {
    return error.what();
  }
  return "";
}

// openAnswer: first a full engine, then the grammar, then the slot class. A refusal leaves no lease.
void OrderOfTheRefusals() {
  MockEngine engine;
  engine.context = 16;
  BatchSession<MockEngine> session(engine, 2, 0, 1, 8);
  auto large = Request(1, 6);
  large.ids.assign(6, 1);
  auto constrained = large;
  constrained.constraint = ConstraintSpec{"json_schema", "{}", false};
  session.Open(1, large, true);  // the slot of 16 rows
  const auto refused = Refusal([&] { session.Open(2, constrained, true); });
  CHECK(refused.find("constraint") != std::string::npos && refused.find("no free sequence slot") == std::string::npos);
  CHECK(Refusal([&] { session.Open(2, large, true); }).starts_with("no free sequence slot"));
  CHECK(session.Active() == 1);
  session.Open(3, Request(1, 2), true);
  bool full = false;
  try {
    session.Open(4, constrained, true);
  } catch (const std::invalid_argument& error) {
    full = std::string(error.what()) == "all sequence slots are in use";
  }
  CHECK(full && session.Active() == 2);
}

// engineSlot: the smallest free class that holds prompt + max_tokens - 1.
void SmallestClass() {
  MockEngine engine;
  engine.context = 16;
  BatchSession<MockEngine> session(engine, 2, 0, 1, 8);
  const auto context = [&](uint64_t id, int prompt, int max_tokens) {
    auto request = Request(1, max_tokens);
    request.ids.assign(size_t(prompt), 1);
    return session.Open(id, request, true).at(0).slot_context;
  };
  CHECK(context(1, 4, 5) == 8);  // 4 + 5 - 1 = 8 rows
  CHECK(context(2, 4, 5) == 16);
  session.Close(1);
  session.Close(2);
  CHECK(context(3, 4, 6) == 16);
}

// donorOk: a donor with fork_children, at its first token, with no decode row. Another open is an ordinary one.
void ForkOnlyAtThePromptEnd() {
  const auto request = Job(100, 24);
  Rig fresh;
  fresh.Donor(1, request);
  CHECK(fresh.Open(2, Seeded(request, 2), {.from = 1}) == 100 && fresh.slab.state_copies == 1);
  Rig stepped;
  stepped.Donor(1, request);
  stepped.Step({1});
  CHECK(stepped.Open(2, Seeded(request, 2), {.from = 1}) < 100 && stepped.slab.state_copies == 0);
  Rig childless;
  childless.Donor(1, request, 0);
  CHECK(childless.Open(2, Seeded(request, 2), {.from = 1}) < 100 && childless.slab.state_copies == 0);
  Rig before;
  before.Open(1, request, {.children = 1});
  CHECK(before.Open(2, Seeded(request, 2), {.from = 1}) < 100 && before.slab.state_copies == 0);
  Rig other;
  auto tenant = Seeded(request, 2);
  tenant.tenant.fill(0xbb);
  other.Donor(1, request);
  CHECK(other.Open(2, tenant, {.from = 1}) < 100 && other.slab.state_copies == 0);
}

// oneToken and appendTo: the lease stops at pause_at, a refused append keeps the hold, and an append keeps the lease.
void HoldAndAppend() {
  Rig rig;
  auto first = Job(20, 12, 1, 0);
  first.pause_at = 2;
  const auto generation = rig.session.Open(1, first, true).at(0).slot_generation;
  std::vector<int> thought;
  bool held = false;
  const auto note = [&](const std::vector<BatchEvent>& events) {
    for (const auto& event : events) {
      if (event.token) thought.push_back(*event.token);
      held |= event.held;
    }
  };
  while (thought.empty()) note(rig.session.Prefill(1));
  CHECK(!held);
  note(rig.session.Step({1}));
  CHECK(held && thought.size() == 2);
  auto next = first;
  next.pause_at = 0;
  next.ids.insert(next.ids.end(), thought.begin(), thought.end());
  next.ids.push_back(13);
  auto stranger = next;
  stranger.tenant.fill(0xbb);
  CHECK(!Refusal([&] { rig.session.Append(1, stranger); }).empty());
  auto constrained = next;
  constrained.constraint = ConstraintSpec{"json_schema", "{}", false};
  CHECK(!Refusal([&] { rig.session.Append(1, constrained); }).empty());
  const auto opened = rig.session.Append(1, next);  // it is held still
  CHECK(opened.at(0).slot_generation == generation && !opened.at(0).token && rig.session.Active() == 1);
}

// pauseLease and victims: the pool pauses the newest lease and never the only one. The pause has no token.
void PauseTheNewest() {
  Rig rig(2, 5);
  rig.Open(9, Job(60, 200, 3));
  rig.Prefill(9);
  rig.Open(1, Job(70, 100));
  rig.Prefill(1);
  bool paused = false;
  while (!paused) {
    for (const auto& event : rig.session.Step({9, 1})) {
      if (!event.paused) continue;
      CHECK(event.request_id == 1 && !event.token && !event.done);
      paused = true;
    }
  }
  CHECK(rig.session.Active() == 1);
  rig.streams.at(1).paused = true;
  rig.Run({9});
  CHECK(rig.streams.at(9).done && !rig.streams.at(9).paused);
}

// The refusal of a full pool leaves the other leases as they are.
void BusyKeepsTheOthers() {
  Rig rig(2, 2);
  const auto request = Job(100, 8);
  rig.Donor(1, request);
  CHECK(Refusal([&] { rig.session.Open(2, Seeded(request, 2), true); }).starts_with("kv_pool_busy:"));
  CHECK(rig.session.Active() == 1 && !rig.session.Poisoned());
  rig.Run({1});
  CHECK(rig.streams.at(1).done);
}

}  // namespace

int main() {
  OrderOfTheRefusals();
  SmallestClass();
  ForkOnlyAtThePromptEnd();
  HoldAndAppend();
  PauseTheNewest();
  BusyKeepsTheOthers();
  std::puts("engine_rules_probe: 6 groups of engine rules hold");
}
