// Replays the model's command traces on the real BatchSession and compares its private state after each command.
// The engine and the cache hooks below are fakes: the engine keeps the token of each row, and a checkpoint buffer keeps
// the rows that its save copied. A hook that reads or writes the wrong rows is a mismatch.
#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>
// The replay reads Request, resident_ and checkpoints_. Every standard header that the session uses comes before this.
#define private public
#include "engine/serve/batch_session.h"
#undef private

namespace {
using crucible::BatchEvent;
using crucible::BatchRestore;
using crucible::CheckpointKind;
using crucible::ServeRequest;
using crucible::SlotCheckpoint;
using Tokens = std::vector<int>;

std::string where;
[[noreturn]] void Fail(const std::string& what) {
  std::cerr << "MISMATCH " << where << ": " << what << std::endl;
  std::_Exit(42);
}
void Need(bool ok, const std::string& what) {
  if (!ok) Fail(what);
}
template <class A, class B>
void Same(const std::string& what, const A& real, const B& model) {
  if (real == model) return;
  std::ostringstream text;
  text << what << ": code " << real << ", model " << model;
  Fail(text.str());
}

// The next token after a row. Each token of the alphabet has its own successor, so a wrong logits row shows.
int Next(int token) { return token + 5000; }

// The prompts of the model (batchSessionLifecycle.qnt, canon): which rows two prompts share.
Tokens Prompt(const std::string& kind) {
  Tokens a(54);
  std::iota(a.begin(), a.end(), 1000);
  const auto branch = [&](size_t keep, int first) {
    Tokens ids(a.begin(), a.begin() + std::ptrdiff_t(keep));
    while (ids.size() < 54) ids.push_back(first + int(ids.size()));
    return ids;
  };
  if (kind == "B") return branch(46, 2000);
  if (kind == "C") return branch(36, 3000);
  if (kind == "D" || kind == "E") {
    Tokens ids = a;
    ids.push_back(Next(ids.back()));
    ids.push_back(Next(ids.back()));
    while (ids.size() < 78) ids.push_back((kind == "D" ? 4000 : 4500) + int(ids.size()));
    return ids;
  }
  return a;  // A, R, N, T, X
}
// The rows of a prompt and of its own output after it.
Tokens Rows(const std::string& kind, size_t rows) {
  if (!rows) return {};
  Tokens ids = Prompt(kind);
  while (ids.size() < rows) ids.push_back(Next(ids.back()));
  ids.resize(rows);
  return ids;
}
bool Starts(const Tokens& whole, const Tokens& head) {
  return whole.size() >= head.size() && std::equal(head.begin(), head.end(), whole.begin());
}

struct Engine {
  int selected = 0;
  bool crash = false;
  std::map<int, Tokens> rows;
  std::vector<int> launches, last;
  Tokens capacities;
  int Context() const { return 128; }
  int PrefillRows() const { return 32; }
  int PrefillLaunchRows() const { return 32; }
  int MaxPassRows() const { return crucible::kPackedRows; }
  void ConfigureServeStreams(int count, uint64_t = 0, int = 0, int = 0) { capacities.assign(size_t(count), Context()); }
  int StreamCapacity(int slot) const { return capacities.at(size_t(slot)); }
  void SelectStream(int slot) { selected = slot; }
  int Length() const { return int(rows.at(selected).size()); }
  void Reset() { rows[selected].clear(); }
  std::vector<int> Forward(const int* ids, int count, int, int) {
    Need(count > 0, "the engine ran a launch without rows");
    if (crash) throw std::runtime_error("injected engine failure");
    launches.push_back(count);
    last.clear();
    for (int row = 0; row < count; ++row) {
      rows[selected].push_back(ids[row]);
      last.push_back(Next(ids[row]));
    }
    return last;
  }
  std::vector<int> Prefill(const int* ids, int count, const std::string&, bool predict,
                           const crucible::PrefillBetween* = nullptr, int = 0) {
    Forward(ids, count, 0, count);
    last = {last.back()};
    return predict ? last : std::vector<int>{};
  }
  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    last.clear();
    for (size_t row = 0; row < ids.size(); ++row) {
      rows[slots[row]].push_back(ids[row]);
      last.push_back(Next(ids[row]));
    }
    return last;
  }
  std::vector<int> ForwardVerifySpans(const std::vector<crucible::VerifySpan>&) { return {}; }
  std::vector<float> CopyLogits(int, int row = 0) const { return {float(last.at(size_t(row)))}; }
};

crucible::StateTenant OtherTenant() {
  crucible::StateTenant tenant = crucible::kLocalTenant;
  tenant[3] = 0x5a;
  return tenant;
}

// The hooks of BatchPrefixCache in miniature: one host tail, one host frontier for each tenant, and the slot buffers.
struct Cache {
  Engine& engine;
  const std::string mode;
  size_t tail_rows = 0;
  std::set<std::string> fronts;
  std::map<std::pair<int, int>, Tokens> buffers;
  std::map<int, std::pair<Tokens, std::string>> held;  // slot: the resident tail and its content
  bool copies = true, ticket = false;
  // What the current command did: the frontiers that a slot gave to the host, and the prompts and floors of stage calls.
  std::map<int, int> handed;
  std::vector<std::pair<Tokens, size_t>> staged;
  std::map<int, SlotCheckpoint> copied;  // slot: the point that a prefill command copied to it
  std::map<uint64_t, int> exported;  // request: the sends of its state

  static std::string Content(const ServeRequest& r) { return r.tenant == OtherTenant() ? "T" : "A"; }
  size_t HostTail(const ServeRequest& r) const {
    return tail_rows && r.cache_control == "auto" && tail_rows < r.ids.size() && Content(r) == "A" &&
                   Starts(r.ids, Rows("A", tail_rows)) ? tail_rows : 0;
  }
  size_t HostFront(const ServeRequest& r) const {
    return r.cache_control == "auto" && fronts.contains(Content(r)) ? 32 : 0;
  }
  // The rows of a point are on its slot, and its buffer holds the state at its length.
  void Holds(int slot, int index, const SlotCheckpoint& point, const char* by) const {
    const auto found = buffers.find({slot, index});
    Need(found != buffers.end() && found->second == point.hist, std::string(by) + " uses a buffer with another state");
    Need(Starts(engine.rows.at(slot), point.hist), std::string(by) + " uses a point whose rows left the slot");
  }
  crucible::BatchCacheHooks Hooks() {
    crucible::BatchCacheHooks hooks;
    hooks.bytes = [] { return size_t(0); };
    if (mode == "export") {
      hooks.restore = [](const ServeRequest&) { return BatchRestore(); };
      hooks.pd_claim = [](const ServeRequest&) { return crucible::BatchCacheHooks::PdRestore(); };
      hooks.pd_export = [this](uint64_t id, const ServeRequest& r, int greedy, std::vector<float>) {
        Need(engine.rows.at(engine.selected) == r.ids && greedy == Next(r.ids.back()), "the export has the wrong rows");
        return [this, id] { ++exported[id]; };
      };
      return hooks;
    }
    hooks.restore = [this](const ServeRequest& r) -> BatchRestore {
      if (const size_t tail = HostTail(r)) {
        engine.rows[engine.selected] = Rows("A", tail);
        return {tail, false, 0, true};
      }
      const size_t front = HostFront(r);
      if (front) engine.rows[engine.selected] = Rows("A", front);
      return front;
    };
    hooks.peek = [this](const ServeRequest& r) { return std::max(HostTail(r), HostFront(r)); };
    hooks.capture = [this](const ServeRequest& r, size_t cursor) {
      if (cursor == 32 && r.cache_control != "bypass") fronts.insert(Content(r));
    };
    hooks.next_capture = [](const ServeRequest&, size_t cursor) { return cursor < 32 ? size_t(32) : SIZE_MAX; };
    hooks.tail = [this](const ServeRequest& r, std::span<const int> generated, int,
                        crucible::BatchTailSource source) -> std::optional<crucible::BatchResident> {
      Tokens rows = r.ids;
      rows.insert(rows.end(), generated.begin(), generated.end() - 1);
      Need(source.slot == engine.selected && engine.rows.at(engine.selected) == rows, "the tail has other rows than its slot");
      held[engine.selected] = {rows, Content(r)};
      return crucible::BatchResident{rows.size(), 0, false};
    };
    hooks.resume = [this](const ServeRequest& r, crucible::BatchResident resident) -> BatchRestore {
      Need(engine.rows.at(engine.selected).size() == resident.length, "a slot resume after the rows of the tail changed");
      if (crucible::HostTailFirst(HostTail(r), 0, resident)) {
        engine.rows[engine.selected] = Rows("A", HostTail(r));
        return {HostTail(r), false, 0, true};
      }
      return {resident.length, false, resident.replay, true, true, resident.guarded};
    };
    hooks.resume_host = [this](const ServeRequest& r, crucible::BatchResident resident) {
      return crucible::HostTailFirst(HostTail(r), 0, resident);
    };
    hooks.release = [this](int slot, bool) {
      const auto& [rows, content] = held.at(slot);
      Need(Starts(engine.rows.at(slot), rows), "a release after the rows of the tail changed");
      if (content == "A" && rows == Rows("A", rows.size())) tail_rows = std::max(tail_rows, rows.size());
      held.erase(slot);
    };
    hooks.drop = [this](int slot) { Need(held.erase(slot) == 1, "a drop of a slot without a tail"); };
    hooks.checkpoint_save = [this](int slot, int index) {
      Need(slot == engine.selected, "a save reads the stream of another slot");
      buffers[{slot, index}] = engine.rows.at(slot);
    };
    hooks.checkpoint_load = [this](int slot, int index, const SlotCheckpoint& point) {
      Need(slot == engine.selected, "a load writes the stream of another slot");
      Holds(slot, index, point, "a load");
      engine.rows[slot] = point.hist;
    };
    hooks.frontier = [](const ServeRequest&, size_t cursor, const std::function<bool(const crucible::SlotFrontier&)>& keep) {
      return cursor == 32 && keep({0, false, false});
    };
    hooks.frontier_fits = [](const ServeRequest& r, const SlotCheckpoint& point) { return point.hist.size() < r.ids.size(); };
    hooks.handover = [this](int slot, int index, const SlotCheckpoint& point) {
      Holds(slot, index, point, "a handover");
      ++handed[slot];
      fronts.insert(point.tenant == OtherTenant() ? "T" : "A");
    };
    hooks.frontier_copy = [this](const ServeRequest&, int from, int index, const SlotCheckpoint& point) {
      return BatchRestore(Copy(from, index, point));
    };
    hooks.point_copy = [this](const ServeRequest&, int from, int index, const SlotCheckpoint& point) {
      return Copy(from, index, point);
    };
    hooks.stage = [this](const ServeRequest& r, size_t floor, const crucible::BatchStageQueue& queue) {
      Need(r.pd_ticket.empty() && r.cache_control == "auto", "a disk read for a prompt that is not local");
      Need(queue.position == 0 && queue.read && queue.job == 42, "a disk read for another turn of the queue");
      staged.emplace_back(r.ids, floor);
      return crucible::BatchStage{"reading", floor + 1};
    };
    if (mode == "pd") {
      hooks.pd_skip_stage = [this](const ServeRequest& r, bool front) {
        Need(!r.pd_ticket.empty() && front, "the receiver looks for a ticket of another turn");
        return ticket;
      };
      hooks.pd_claim = [this](const ServeRequest& r) -> crucible::BatchCacheHooks::PdRestore {
        if (r.pd_ticket.empty() || !ticket) return {};
        return [this](const ServeRequest& request) {
          engine.rows[engine.selected] = request.ids;
          BatchRestore hit{request.ids.size()};
          hit.pd_outputs = std::make_shared<const crucible::PromptOutputs>(crucible::PromptOutputs{
              Next(request.ids.back()), std::make_shared<const std::vector<float>>(1, 0.0f), false});
          return hit;
        };
      };
    }
    return hooks;
  }
  // As SlotCheckpointIO::CopyTo: reads the donor's stream. The stream stays selected, so the session must select its own.
  size_t Copy(int from, int index, const SlotCheckpoint& point) {
    const int target = engine.selected;
    Need(from != target, "a copy from the slot itself");
    Holds(from, index, point, "a copy");
    engine.SelectStream(from);
    if (!copies) return 0;
    engine.rows[target] = point.hist;
    copied.insert_or_assign(target, point);
    return point.hist.size();
  }
};

// Where a request started, as each event reports it.
struct Origin {
  size_t cached = 0;
  bool tail = false, live = false, ckpt = false, fcopy = false, end = false;
  bool operator==(const Origin&) const = default;
};
std::ostream& operator<<(std::ostream& out, const Origin& o) {
  return out << o.cached << " rows, tail=" << o.tail << " slot=" << o.live << " point=" << o.ckpt << " copy=" << o.fcopy
             << " end=" << o.end;
}
// A running request as its client sees it. sent: the tokens that its events gave. origin: as the model has it.
struct Running {
  uint64_t id = 0, generation = 0;
  std::string kind;
  int sent = 0, limit = 0, pause = 0;
  Origin origin;
};

struct World {
  Engine engine;
  Cache cache;
  crucible::BatchSession<Engine> session;
  std::map<int, Running> running;          // by slot
  std::array<uint64_t, 2> generations{};  // the opens of a slot
  uint64_t next = 1;
  explicit World(const std::string& mode) : cache{engine, mode}, session(engine, 2) {
    session.SetCoreRows(16);
    session.SetExactResume(true);
    session.SetTwin(mode != "header" && mode != "export");
    session.SetSavePoints(0, mode == "header" ? 40 : 0);
    session.SetCacheHooks(cache.Hooks());
  }
};

ServeRequest Make(const World& world, const std::string& kind, const std::string& life = "run") {
  ServeRequest r;
  r.ids = Prompt(kind);
  r.max_tokens = life == "one" ? 1 : 2;
  r.pause_at = life == "pause" ? 1 : 0;
  r.spec = 0;
  r.stop_ids.clear();
  r.shared_prefix_tokens = world.cache.mode == "header" ? 46 : 0;
  if (kind == "T") r.tenant = r.base_tenant = r.wire_tenant = OtherTenant();
  if (kind == "N") r.cache_control = "bypass";
  if (kind == "R" || kind == "X") r.cache_control = "refresh", r.pd_ticket = std::string(64, 'a');
  return r;
}

// One token of the model's state line.
struct Line {
  std::istringstream in;
  std::string Word() {
    std::string word;
    if (!(in >> word)) Fail("the state line is short");
    return word == "-" ? "" : word;
  }
  int Int() { return std::stoi(Word()); }
  bool Bool() { return Int() != 0; }
};

const char* Word(CheckpointKind kind) {
  switch (kind) {
    case CheckpointKind::Start: return "Start";
    case CheckpointKind::Grid: return "Grid";
    case CheckpointKind::End: return "End";
    case CheckpointKind::Frontier: return "Frontier";
    case CheckpointKind::Pre: return "Pre";
  }
  return "?";
}

void CompareRequest(World& world, int slot, Line& model) {
  const bool on = model.Bool();
  const std::string kind = model.Word();
  const std::string name = "slot " + std::to_string(slot) + " ";
  Same(name + "has a request", world.running.contains(slot), on);
  std::array<int, 3> numbers;  // cursor, cached, count
  for (int& x : numbers) x = model.Int();
  std::array<bool, 13> flags;  // held, due, tail, ckpt, fcopy, grid, core, live, bulk, twin, tried, cold, end_resumed
  for (bool& x : flags) x = model.Bool();
  const std::string outputs = model.Word();
  if (!on) return;
  world.running.at(slot).origin = {size_t(numbers[1]), flags[2], flags[7], flags[3], flags[4], flags[12]};
  const auto& state = *world.session.active_.at(world.running.at(slot).id);
  Same(name + "slot", state.slot, slot);
  Need(state.options.ids == Prompt(kind), name + "runs another prompt than " + kind);
  Same(name + "has a ticket", !state.options.pd_ticket.empty(), kind == "R" || kind == "X");
  Same(name + "cursor", state.cursor, size_t(numbers[0]));
  Same(name + "cached", state.cached, size_t(numbers[1]));
  Same(name + "count", state.count, size_t(numbers[2]));
  Same(name + "last token", state.last, numbers[2] ? Next(state.options.ids.back()) : -1);
  Same(name + "tokens in events", world.running.at(slot).sent, numbers[2]);
  if (world.cache.mode == "export")
    Same(name + "sends", world.cache.exported[state.id], int(size_t(numbers[0]) == state.options.ids.size()));
  // Each entry of the request counts, also a wrong one: the session would run it too.
  int queued = 0;
  for (const auto& end : world.session.prompt_ends_) {
    if (end.id != state.id) continue;
    ++queued;
    Same(name + "token of a queued prompt end", end.token, Next(state.options.ids.back()));
    Same(name + "last row of a queued prompt end", end.start + size_t(end.rows), state.options.ids.size());
  }
  Same(name + "queued prompt ends", queued, int(flags[1]));
  const std::array<std::pair<const char*, bool>, 13> real{{
      {"held", state.held}, {"prompt end queued", queued == 1}, {"from_tail", state.from_tail},
      {"from_checkpoint", state.from_checkpoint}, {"frontier_copy", state.frontier_copy}, {"grid_point", state.grid_point},
      {"core_point", state.core_point}, {"slot_resume", state.slot_resume}, {"append_bulk", state.append_bulk},
      {"twin", state.twin}, {"header_tried", state.header_tried}, {"cold_plan", state.cold_plan},
      {"end_resumed", state.end_resumed}}};
  for (size_t i = 0; i < real.size(); ++i) Same(name + real[i].first, real[i].second, flags[i]);
  Same(name + "has outputs", state.end_outputs != nullptr, !outputs.empty());
  if (state.end_outputs) Same(name + "outputs", state.end_outputs->greedy, Next(Prompt(outputs).back()));
}

void CompareSlot(World& world, int slot, Line& model) {
  const std::string name = "slot " + std::to_string(slot) + " ";
  const std::string content = model.Word();
  const size_t rows = size_t(model.Int());
  Need(world.engine.rows[slot] == Rows(content, rows), name + "rows: the code has " +
           std::to_string(world.engine.rows[slot].size()) + " rows, the model " + std::to_string(rows) + " of " + content);
  const std::string tail = model.Word();
  const size_t length = size_t(model.Int());
  const auto& resident = world.session.resident_.at(size_t(slot));
  Same(name + "has a tail", resident.has_value(), length != 0);
  if (resident) {
    Need(resident->key == Rows(tail, length), name + "tail: other tokens than the model");
    Same(name + "tail of another tenant", resident->tenant == OtherTenant(), tail == "T");
  }
  CompareRequest(world, slot, model);
  Same(name + "frontiers given to the host", world.cache.handed[slot], model.Int());
  for (int index = 0; index < crucible::kSlotCheckpoints; ++index) {
    const std::string point = name + "point " + std::to_string(index) + " ";
    const size_t at = size_t(model.Int());
    const std::string held = model.Word(), kind = model.Word();
    const bool mine = model.Bool(), cold = model.Bool();
    const std::string outputs = model.Word();
    const auto& real = world.session.checkpoints_.Slot(slot).at(size_t(index));
    Same(point + "rows", real ? real->hist.size() : 0, at);
    if (!real) continue;
    Need(real->hist == Rows(held, at), point + "has other tokens than the model");
    Need(world.cache.buffers.at({slot, index}) == real->hist, point + "has another state in its buffer");
    Same(point + "kind", std::string(Word(real->kind)), kind);
    Same(point + "cold", real->cold, cold);
    Same(point + "of another tenant", real->tenant == OtherTenant(), held == "T");
    const bool owned =
        world.running.contains(slot) && world.session.active_.at(world.running.at(slot).id)->owner == real->owner;
    Same(point + "is the request's own", owned, mine);
    Same(point + "has outputs", real->outputs != nullptr, !outputs.empty());
    if (real->outputs) Same(point + "outputs", real->outputs->greedy, Next(Prompt(outputs).back()));
  }
}

void Compare(World& world, Line& model) {
  const bool poisoned = model.Bool();
  Same("poisoned", world.session.Poisoned(), poisoned);
  const int tails = model.Int();
  const bool front = model.Bool(), other = model.Bool();
  const int recent = model.Int();
  if (poisoned) return;
  Same("host tail", world.cache.tail_rows, size_t(tails));
  Same("host frontier", world.cache.fronts.contains("A"), front);
  Same("host frontier of the other tenant", world.cache.fronts.contains("T"), other);
  std::array<uint64_t, 2> used{};
  for (size_t slot = 0; slot < 2; ++slot) {
    const auto& tail = world.session.resident_[slot];
    used[slot] = std::max(world.session.slot_used_[slot], tail ? tail->used : 0);
  }
  // FreeSlot reads the order only between free slots. An open drops the tail of its slot with the tail's tick.
  if (recent >= 0 && world.running.empty()) Same("slot left last", used[size_t(recent)] > used[size_t(1 - recent)], true);
  Same("requests", world.session.active_.size(), world.running.size());
  for (int slot = 0; slot < 2; ++slot) CompareSlot(world, slot, model);
  for (const auto& end : world.session.prompt_ends_) Need(world.session.active_.contains(end.id), "a prompt end without a request");
  std::string rest;
  if (model.in >> rest) Fail("the state line is long");
}

// The fields that each event of a request has. ends: the event ends the request.
void CheckEvent(const BatchEvent& event, const Running& request, bool token, bool ends, bool held) {
  const std::string name = "event of request " + std::to_string(request.id) + ": ";
  Need(!event.error, name + "error " + event.error.value_or(""));
  Same(name + "request", event.request_id, request.id);
  Same(name + "generation", event.slot_generation, request.generation);
  Same(name + "has a token", event.token.has_value(), token);
  Same(name + "done", event.done, ends);
  Same(name + "held", event.held, held);
  Need(!event.stopped && !event.paused && !event.pool_limit, name + "another end than max_tokens");
  Same(name + "prompt tokens", event.prompt_tokens, held ? 0 : Prompt(request.kind).size());
  Same(name + "completion tokens", event.completion_tokens, size_t(token || ends ? request.sent : 0));
}
void CheckOpened(const std::vector<BatchEvent>& events, const Running& request, size_t cached) {
  Same("events of an open", events.size(), size_t(1));
  CheckEvent(events[0], request, false, false, false);
  Same("cached tokens of an open", events[0].cached_tokens, cached);
  Same("slot context of an open", events[0].slot_context, 128);
}
// The origin in a token or done event. A copy of the same command comes before the token.
void CheckOrigin(World& world, const BatchEvent& event, int slot) {
  Origin origin = world.running.at(slot).origin;
  if (const auto copy = world.cache.copied.find(slot); copy != world.cache.copied.end()) {
    const bool frontier = copy->second.kind == CheckpointKind::Frontier;
    const size_t rows = copy->second.hist.size();
    origin = {rows, !frontier, false, !frontier, frontier, rows == Prompt(world.running.at(slot).kind).size()};
  }
  const Origin real{event.cached_tokens, event.cache_tail, event.slot_resume, event.checkpoint_resume,
                    event.frontier_copy, event.end_resume};
  Same("origin in an event of slot " + std::to_string(slot), real, origin);
  Need(!event.cache_shared && !event.tail_replay, "an event names a shared or a replayed state");
}
// The events of one command on `slots`: at most one token for each request, and its end or its hold directly after it.
// ordered: the requests answer in the order of the command.
void CheckEvents(World& world, const std::vector<BatchEvent>& events, std::set<int> slots, bool ordered) {
  for (auto event = events.begin(); event != events.end();) {
    const auto found = std::ranges::find(world.running, event->request_id, [](const auto& entry) { return entry.second.id; });
    Need(found != world.running.end() && slots.erase(found->first) == 1, "an event of request " +
             std::to_string(event->request_id) + ", which has no event due");
    auto& [slot, request] = *found;
    Need(!ordered || slots.empty() || slot < *slots.begin(), "the requests of a step answer out of order");
    ++request.sent;
    CheckEvent(*event, request, true, false, false);
    CheckOrigin(world, *event, slot);
    Same("token of slot " + std::to_string(slot), *event->token,
         Rows(request.kind, Prompt(request.kind).size() + size_t(request.sent)).back());
    ++event;
    const bool ends = request.sent == request.limit, held = !ends && request.sent == request.pause;
    Same("slot " + std::to_string(slot) + " runs", world.session.active_.contains(request.id), !ends);
    if (!ends && !held) continue;
    Need(event != events.end(), "the last event of slot " + std::to_string(slot) + " is missing");
    if (ends) CheckOrigin(world, *event, slot), Same("slot context of a done event", event->slot_context, 128);
    CheckEvent(*event++, request, false, ends, held);
    if (ends) world.running.erase(found);
  }
}

template <class Call>
std::string Refused(Call&& call) {
  try { call(); }
  catch (const std::invalid_argument&) { return "refused"; }  // RecoverableOpenError too
  catch (const std::runtime_error& error) {
    return std::string(error.what()).find("state is uncertain") != std::string::npos ? "poisoned" : error.what();
  }
  return "ok";
}

// After a device failure every call refuses and no request goes away.
void Probe(World& world) {
  const size_t active = world.session.active_.size();
  const uint64_t id = world.running.begin()->second.id;
  const std::vector<std::pair<const char*, std::function<void()>>> calls{
      {"open", [&] { world.session.Open(99, Make(world, "A"), true); }},
      {"prefill", [&] { world.session.Prefill(id); }},
      {"prefill_batch", [&] { world.session.PrefillBatch({id}); }},
      {"step", [&] { world.session.Step({id}); }},
      {"verify_step", [&] { world.session.VerifyStep({id}); }},
      {"append", [&] { world.session.Append(id, Make(world, "D")); }},
      {"release", [&] { world.session.ReleaseHold(id); }},
      {"stage", [&] { world.session.Stage(Make(world, "A")); }},
      {"close", [&] { world.session.Close(id); }}};
  for (const auto& [name, call] : calls) Same(std::string(name) + " on a poisoned session", Refused(call), std::string("poisoned"));
  Same("requests of a poisoned session", world.session.active_.size(), active);
}

struct Command { std::string op, kind, arg, out; int slot = 0, n = 0; };

std::string Run(World& world, const Command& c) {
  auto& session = world.session;
  const auto id = [&] { return world.running.at(c.slot).id; };
  const auto events = [&](std::set<int> slots, auto&& call) {
    CheckEvents(world, call(), std::move(slots), c.op == "step");
  };
  world.cache.copies = c.arg != "refuse";
  world.cache.ticket = c.arg == "hit";
  world.cache.handed.clear();
  world.cache.copied.clear();
  if (c.op == "open") {
    const uint64_t open = world.next++;
    const ServeRequest request = Make(world, c.kind, c.arg);
    const auto opened = session.Open(open, request, true);
    const auto& state = *session.active_.at(open);
    Same("the slot of the open", state.slot, c.n);
    Need(!world.running.contains(state.slot), "an open took the slot of a running request");
    const uint64_t generation = ++world.generations.at(size_t(state.slot));
    world.running[state.slot] = {open, generation, c.kind, 0, request.max_tokens, int(request.pause_at), {}};
    CheckOpened(opened, world.running[state.slot], state.cached);
    return "ok";
  }
  if (c.op == "prefill") {
    world.engine.crash = c.arg == "crash";
    world.engine.launches.clear();
    const auto out = Refused([&] { events({c.slot}, [&] { return session.Prefill(id()); }); });
    if (out == "ok") Need(world.engine.launches.size() <= 1, "a prefill command ran more than one launch");
    return c.arg == "crash" && session.Poisoned() ? "poisoned" : out;
  }
  if (c.op == "batch" || c.arg == "both") {
    const std::vector<uint64_t> ids{world.running.at(0).id, world.running.at(1).id};
    return events({0, 1}, [&] { return c.op == "batch" ? session.PrefillBatch(ids) : session.Step(ids); }), "ok";
  }
  if (c.op == "step") return events({c.slot}, [&] { return session.Step({id()}); }), "ok";
  if (c.op == "append") {
    const ServeRequest request = Make(world, c.kind);
    const auto opened = session.Append(id(), request);
    Running& running = world.running.at(c.slot);
    running = {running.id, running.generation, c.kind, 0, request.max_tokens, 0, {}};
    CheckOpened(opened, running, 54);
    return "ok";
  }
  if (c.op == "release") return session.ReleaseHold(id()), "ok";
  if (c.op == "close") return session.Close(id()), world.running.erase(c.slot), "ok";
  if (c.op == "stage") {
    auto& staged = world.cache.staged;
    staged.clear();
    const auto reply = session.Stage(Make(world, c.kind), 0, true, 42);
    Same("stage calls", staged.size(), size_t(c.n >= 0));
    Same("stage reply", reply.state, std::string(staged.empty() ? "none" : "reading"));
    if (!staged.empty()) Same("stage floor", staged[0].second, size_t(c.n));
    Need(staged.empty() || staged[0].first == Prompt(c.kind), "a disk read for another prompt");
    return "ok";
  }
  if (c.op == "probe") return Probe(world), "poisoned";
  if (c.op == "open-full") return Refused([&] { session.Open(world.next + 90, Make(world, "A"), true); });
  if (c.op == "open-again") return Refused([&] { session.Open(id(), Make(world, "A"), true); });
  if (c.op == "prefill-again") return Refused([&] { session.Prefill(id()); });
  if (c.op == "step-early" || c.op == "step-held") return Refused([&] { session.Step({id()}); });
  if (c.op == "append-early") return Refused([&] { session.Append(id(), Make(world, "D")); });
  if (c.op == "append-other") return Refused([&] { session.Append(id(), Make(world, "C")); });
  Fail("an unknown command " + c.op);
}
}  // namespace

int main() {
  std::unique_ptr<World> world;
  std::string text, label, mode;
  size_t traces = 0, commands = 0;
  std::map<std::string, size_t> counts;
  while (std::getline(std::cin, text)) {
    Line line{std::istringstream(text)};
    const std::string head = line.Word();
    if (head == "TRACE") {
      label = line.Word(), mode = line.Word();
      world = std::make_unique<World>(mode);
      ++traces;
      continue;
    }
    Command c;
    c.op = line.Word(), c.slot = line.Int(), c.kind = line.Word(), c.arg = line.Word(), c.out = line.Word(), c.n = line.Int();
    where = label + " (" + mode + ") step " + head + " " + c.op + " slot=" + std::to_string(c.slot) + " " + c.kind + " " + c.arg;
    std::string out;
    if (c.op == "restart") world = std::make_unique<World>(mode), out = "ok";
    else try { out = Run(*world, c); }
    catch (const std::exception& error) { Fail(std::string("the command failed: ") + error.what()); }
    Same("result", out, c.out);
    Compare(*world, line);
    ++commands, ++counts[c.op];
  }
  std::cout << "PASS " << traces << " traces, " << commands << " commands:";
  for (const auto& [op, count] : counts) std::cout << " " << op << "=" << count;
  std::cout << "\n";
}
