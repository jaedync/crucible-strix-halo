// Conformance of the real stores with siblings.qnt, store.qnt and ledger.qnt. replay.py makes and runs this program.
//   conformance <folder with the three .itf.jsonl.gz files> <empty scratch folder> [ledger|store|siblings]
// It exits with 1 at the first step where the code and the model differ.
#include "conformance_common.h"
#include "conformance_ledger.h"
#include "conformance_siblings.h"
#include "conformance_store.h"

namespace {

using namespace replay;

template <class Run>
void ReplayAll(const std::string& model, const std::filesystem::path& folder, Run run) {
  const auto traces = ReadTraces(folder / (model + ".itf.jsonl.gz"));
  if (traces.size() < 100) Fail("too few traces of " + model);
  std::map<std::string, size_t> actions;
  size_t steps = 0;
  for (const Trace& trace : traces) {
    run(trace);
    for (size_t i = 1; i < trace.states.size(); ++i, ++steps) ++actions[trace.Action(i)];
  }
  std::cout << model << ": " << traces.size() << " traces, " << steps << " steps, the code agrees at each step\n ";
  for (const auto& [action, count] : actions) std::cout << " " << action << "=" << count;
  std::cout << std::endl;
}

// The crash and start actions of store.qnt with a real SIGKILL at each gate of the worker. Page 1 is on the disk; the kill
// comes while the worker writes page 2. A start finds page 1, finds page 2 only after its rename, and no staging file.
void KillAtEachGate(const std::filesystem::path& root) {
  constexpr uint64_t kFile = store::kFile;
  for (const std::string gate_name : {"make", "write", "rename", "finish"}) {
    where = "kill at " + gate_name;
    MakeRoot(root);
    int ready[2];
    if (::pipe(ready) != 0) Fail("pipe");
    const pid_t child = ForkChild();
    if (child == 0) {
      ::close(ready[0]);
      store::role = store::Role::Replay;
      store::ForgetTrace();
      store::Thread thread;
      store::worker = &thread;
      KvPageSpillStore store(Config(root, "engine", 2 * kFile, store::kPayload));
      store.EnqueueSpill(1, Key(1), std::vector<uint8_t>(store::kPayload, 1));
      store.Flush();
      store::live = &store;
      gate::hook = store::Hook;
      gate::before_lock = store::LockHook;
      store.EnqueueSpill(2, Key(2), std::vector<uint8_t>(store::kPayload, 2));
      thread.Arrive();
      while (!thread.At(gate_name)) thread.Go();
      if (::syscall(SYS_write, ready[1], "k", 1) != 1) ::_exit(1);
      ::pause();
    }
    ::close(ready[1]);  // a child that ends early gives an end of file
    char byte;
    if (::read(ready[0], &byte, 1) != 1) Fail("the engine did not reach the gate");
    ::kill(child, SIGKILL);
    ::waitpid(child, nullptr, 0);
    ::close(ready[0]);
    KvPageSpillStore store(Config(root, "engine", 2 * kFile, store::kPayload));
    const bool renamed = gate_name == "finish";
    Expect("page 1 after the start", true, store.HasPage(Key(1)));
    Expect("page 2 after the start", renamed, store.HasPage(Key(2)));
    std::vector<uint8_t> page(store::kPayload);
    if (renamed && !store.TryReloadPage(Key(2), page.data(), page.size())) Fail("page 2 does not reload");
    size_t files = 0;
    for (const auto& item : std::filesystem::directory_iterator(store.PageDirectory())) files += item.path().filename() != ".lock";
    Expect("files after the start", size_t(renamed ? 2 : 1), files);
  }
  std::cout << "store: 4 kills of the worker, one at each gate; each start gives the state of the model" << std::endl;
}

// TouchCheckpointLru (kv_spill_policy.h:14-24) has one thread and no I/O, so random operations against a plain list check it.
// Both index forms: map<id, iterator> and map<id, entry with lru_it>.
template <class Index, class Make>
void TouchOrder(Make make, uint32_t seed) {
  std::mt19937 random(seed);
  std::list<uint64_t> lru;
  Index index;
  std::vector<uint64_t> model;
  for (int step = 0; step < 20000; ++step) {
    const uint64_t id = random() % 12;
    const auto known = std::find(model.begin(), model.end(), id);
    where = "TouchCheckpointLru step " + std::to_string(step);
    if (random() % 3 == 0 && known == model.end()) {
      lru.push_back(id);
      index.emplace(id, make(std::prev(lru.end())));
      model.push_back(id);
    } else if (random() % 5 == 0 && !model.empty()) {
      index.erase(lru.front());
      lru.pop_front();
      model.erase(model.begin());
    } else {
      Expect("the result", known != model.end(), crucible::TouchCheckpointLru(lru, index, id));
      if (known != model.end()) std::rotate(known, known + 1, model.end());
    }
    if (!std::equal(lru.begin(), lru.end(), model.begin(), model.end()) || index.size() != lru.size()) Fail("the order differs");
  }
}

void CheckTouchOrder() {
  using Position = std::list<uint64_t>::iterator;
  struct Entry { int data; Position lru_it; };
  TouchOrder<std::unordered_map<uint64_t, Position>>([](Position at) { return at; }, 1);
  TouchOrder<std::unordered_map<uint64_t, Entry>>([](Position at) { return Entry{0, at}; }, 2);
  std::cout << "TouchCheckpointLru: 40000 random operations agree with a plain list" << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "usage: conformance <folder with the traces> <scratch folder> [model]\n";
    return 2;
  }
  ::umask(077);
  const std::filesystem::path scratch = std::filesystem::absolute(argv[2]);
  const std::string only = argc == 4 ? argv[3] : "";
  const auto wanted = [&](std::string_view model) { return only.empty() || only == model; };
  if (wanted("ledger")) ReplayAll("ledger", argv[1], [&](const Trace& trace) { ledger::Replay(scratch / "ledger", trace); });
  if (wanted("store")) {
    ReplayAll("store", argv[1], [&](const Trace& trace) { store::Replay(scratch / "store", trace); });
    KillAtEachGate(scratch / "kill");
    CheckTouchOrder();
  }
  if (wanted("siblings")) ReplayAll("siblings", argv[1], [&](const Trace& trace) { siblings::Replay(scratch / "siblings", trace); });
}
