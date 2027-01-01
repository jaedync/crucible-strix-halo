#include <sys/mman.h>
#include <sys/stat.h>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <utility>

// ASan-safe std::malloc-forwarding OOM injector (same pattern as tail_incr_test.cpp).
static thread_local long g_pd_fail_after = -1;
// The same for one size only: the copy of a 64-character ticket.
static thread_local long g_pd_fail_ticket_after = -1;
constexpr size_t kTicketBytes = 65;
[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_pd_fail_after >= 0 && g_pd_fail_after-- == 0) throw std::bad_alloc();
  if (bytes == kTicketBytes && g_pd_fail_ticket_after >= 0 && g_pd_fail_ticket_after-- == 0) throw std::bad_alloc();
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  if (g_pd_fail_after >= 0 && g_pd_fail_after-- == 0) return nullptr;
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
[[gnu::noinline]] void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
#include "pd_loopback.h"
#include "batch_snapshot_fixture.h"
#include "batch_mock_engine.h"
#include "../engine/gfx1151/limits.h"
#include "../engine/serve/batch_conversation_cache.h"
#include "../engine/serve/batch_mtp_history.h"
#include "../engine/serve/pd_native.h"

namespace {
std::set<void*> g_pd_bridge_device_allocs;
int g_pd_bridge_fail_zeros_after = -1;
}  // namespace

inline int hipFree(void* p) {
  if (!p) return 0;
  assert(g_pd_bridge_device_allocs.erase(p) == 1);
  std::free(p);
  return 0;
}

template <class T>
T* Zeros(size_t n) {
  if (g_pd_bridge_fail_zeros_after >= 0 && g_pd_bridge_fail_zeros_after-- == 0) {
    throw std::runtime_error("injected device allocation OOM");
  }
  T* p = static_cast<T*>(std::calloc(std::max<size_t>(1, n), sizeof(T)));
  if (!p) throw std::bad_alloc();
  g_pd_bridge_device_allocs.insert(p);
  return p;
}

#include "../engine/runtime/generation.h"
#include "../engine/serve/paged_pd_bridge.h"

static void TestPagedPdBridgeCtorOomFreesStk() {
  struct BridgeSlab final : crucible::QsaKvSlabBackend {
    void ConfigureDynamic(uint32_t, uint32_t, uint32_t, int) override {}
    bool TryAllocateKvSegment(uint32_t) override { return true; }
    void FreeKvSegment(uint32_t) override {}
    void BindSlotPages(int, std::span<const int32_t>, bool) override {}
    void CopyPageRows(int32_t, int, int32_t, int, int) override {}
    void CopyFromOverflow(int32_t, int, int) override {}
    void ExtractKvPage(int32_t, uint8_t*) override {}
    void RestoreKvPage(int32_t, const uint8_t*) override {}
    bool SaveRecurrentCheckpoint(int, uint8_t*) override { return false; }
    void RestoreRecurrentCheckpoint(int, const uint8_t*) override {}
    void Synchronize() override {}
  } bridge_slab;

  struct BridgeEngine : Engine {
    int stream = 0;
    int prefill_rows = 4096;
    SequenceState& ActiveSequence() { return *sequences_.at(size_t(stream)); }
    int ActiveStream() const { return stream; }
    int PrefillRows() const { return prefill_rows; }
    int StreamMtpRows(int) const { return 4096; }
  } bridge_engine;
  bridge_engine.sequences_.push_back(std::make_unique<SequenceState>(4096));

  crucible::QsaKvPoolOptions pool_opts;
  pool_opts.max_slots = 1;
  pool_opts.pages_per_segment = 2;
  pool_opts.min_segments = 1;
  pool_opts.max_segments = 1;
  pool_opts.page_payload_bytes = 256;
  pool_opts.recurrent_checkpoint_bytes = 64;
  pool_opts.cache_budget_bytes = 1024;
  crucible::QsaUnifiedKvController kv_ctrl(bridge_slab, pool_opts);

  crucible::pd::Options pd_opts;
  pd_opts.role = "send";
  constexpr size_t kBudget = size_t(64) << 20;

  // Fail on stk_ allocation (0th Zeros call): zero device leaks.
  g_pd_bridge_fail_zeros_after = 0;
  bool threw_stk = false;
  try {
    PagedPdBridgeT<BridgeEngine> bridge(bridge_engine, kv_ctrl, kBudget, pd_opts);
  } catch (const std::runtime_error&) {
    threw_stk = true;
  }
  g_pd_bridge_fail_zeros_after = -1;
  assert(threw_stk && g_pd_bridge_device_allocs.empty());

  // Fail on carry_ allocation (1st Zeros call): stk_ must be freed with zero device leaks.
  g_pd_bridge_fail_zeros_after = 1;
  bool threw_carry = false;
  try {
    PagedPdBridgeT<BridgeEngine> bridge(bridge_engine, kv_ctrl, kBudget, pd_opts);
  } catch (const std::runtime_error&) {
    threw_carry = true;
  }
  g_pd_bridge_fail_zeros_after = -1;
  assert(threw_carry && g_pd_bridge_device_allocs.empty());

  // Normal construction and destruction allocates both stk_ and carry_ and frees both cleanly.
  {
    PagedPdBridgeT<BridgeEngine> bridge(bridge_engine, kv_ctrl, kBudget, pd_opts);
    assert(g_pd_bridge_device_allocs.size() == 2);
  }
  assert(g_pd_bridge_device_allocs.empty());
}

static void TestLayoutAndIdentityMismatch(pd::Receiver& listener, pd::Config config,
                                          ServeRequest request, const ConversationSnapshot& snapshot,
                                          size_t head, const std::vector<float>& logits) {
  auto reject = [&](auto send, std::string_view expected) {
    // The sender sees a disconnect for every rejection. Verify the actual
    // receiver diagnosis, not a staging-budget or connection failure.
    assert(listener.ReserveTicket(request.pd_ticket, request.ids.size(), false));
    int log[2];
    assert(pipe(log) == 0);
    const int saved = dup(STDERR_FILENO);
    assert(saved >= 0 && dup2(log[1], STDERR_FILENO) >= 0);
    close(log[1]);
    bool rejected = false;
    try {
      send();
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    pollfd ready{log[0], POLLIN, 0};
    const int lines = poll(&ready, 1, 5000);
    assert(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    assert(rejected && lines == 1);
    char line[256]{};
    assert(read(log[0], line, sizeof(line) - 1) > 0);
    close(log[0]);
    assert(std::string_view(line) == expected);
    assert(!listener.Claim(request));
  };
  request.pd_ticket = std::string(64, 'f');
  constexpr auto mismatch = "pd_receive refused: PD metadata mismatch\n";
  reject([&] { pd::Publish(config, request, snapshot, head, 2048, 48, logits); }, mismatch);
  // Keep every field except the metadata version identical to a non-MTP publish.
  auto view = pd::Views(snapshot, head, logits);
  auto append = [&](const auto& field) {
    const auto* bytes = reinterpret_cast<const char*>(&field);
    view.header.insert(view.header.end(), bytes, bytes + sizeof(field));
  };
  append(uint64_t(request.ids.size()));
  append(snapshot.retained.Fields());
  append(int(48));
  append(std::array<int, 5>{});
  auto prefix = pd::Prefix(request, snapshot, 4096, config.identity, config.numerics_exact, config.gdn_state_bf16);
  assert(prefix.starts_with("PD_META4"));
  prefix[7] = '3';
  view.header.insert(view.header.end(), prefix.begin(), prefix.end());
  const auto send = [&] { pd::wire::Send(config, request.pd_ticket, view); };
  reject(send, mismatch);
  // Q4-01: mismatched NumericsExact() or gdn_state_bf16_ must fail closed with PD metadata mismatch.
  {
    auto exact_cfg = config;
    exact_cfg.numerics_exact = !config.numerics_exact;
    reject([&] { pd::Publish(exact_cfg, request, snapshot, head, 4096, 48, logits); }, mismatch);
    auto bf16_cfg = config;
    bf16_cfg.gdn_state_bf16 = !config.gdn_state_bf16;
    reject([&] { pd::Publish(bf16_cfg, request, snapshot, head, 4096, 48, logits); }, mismatch);
    // PEFT LoRA: stock receiver must reject LoRA sender, and mismatched lora_sha256 must fail closed.
    auto lora_cfg = config;
    lora_cfg.lora_sha256 = std::string(64, 'c');
    reject([&] { pd::Publish(lora_cfg, request, snapshot, head, 4096, 48, logits); }, mismatch);
  }
  // Verify matching lora_sha256 preserves PD_META4 tail unpacking (tenant + ids) and isolates distinct digests.
  {
    const std::string stock_prefix =
        pd::Prefix(request, snapshot, 4096, config.identity, config.numerics_exact, config.gdn_state_bf16);
    const std::string lora_a_prefix = pd::Prefix(request, snapshot, 4096, config.identity, config.numerics_exact,
                                                 config.gdn_state_bf16, std::string(64, 'a'));
    const std::string lora_b_prefix = pd::Prefix(request, snapshot, 4096, config.identity, config.numerics_exact,
                                                 config.gdn_state_bf16, std::string(64, 'b'));
    assert(lora_a_prefix.starts_with("PD_META4"));
    assert(lora_a_prefix != stock_prefix && lora_a_prefix != lora_b_prefix);
    const size_t ids_bytes = request.ids.size() * sizeof(int);
    assert(std::memcmp(lora_a_prefix.data() + lora_a_prefix.size() - ids_bytes, request.ids.data(), ids_bytes) == 0);
  }
  view.header.resize(7);
  reject(send, "pd_receive refused: truncated PD metadata\n");
  config.identity[0] = 'b';
  reject([&] { pd::Publish(config, request, snapshot, head, 4096, 48, logits); }, mismatch);
}

// SCHED-PD-001: a 40K-token speculative PD request with mtp_prefix=0 on a 37,120-row MTP slot must fail
// with RecoverableOpenError before DeviceUpdate, leaving the session unpoisoned for subsequent PD requests.
static void TestPdMtpWarmupExceedsSlotRowsRecoverable() {
  const int mtp_rows = MtpSlotRows(262144, 4096);  // 37,120
  MockEngine engine;
  engine.context = 65536;
  engine.prefill_rows = 4096;
  BatchSession<MockEngine> session(engine, 1);
  BatchSpecHooks sh;
  sh.check = [](const ServeRequest&) { return std::string(); };
  sh.open = [](uint64_t, int, const ServeRequest&, size_t) {};
  sh.chunk = [](uint64_t, size_t, int, bool) {};
  sh.first = [](uint64_t, int) {};
  sh.step = [](uint64_t, int last, size_t, uint64_t) { return std::vector<int>{(last + 1) % 16}; };
  sh.close = [](uint64_t) {};
  session.SetSpecHooks(sh);

  bool exported = false;
  BatchCacheHooks ch;
  ch.pd_claim = [mtp_rows](const ServeRequest& r) -> BatchCacheHooks::PdRestore {
    if (r.spec && !PdMtpWarmupFits(r, mtp_rows))
      throw RecoverableOpenError("PD prompt MTP warmup exceeds slot MTP capacity");
    return {};
  };
  ch.pd_export = [&](uint64_t, const ServeRequest&, int, std::vector<float>) {
    exported = true;
    return [] {};
  };
  session.SetCacheHooks(ch);

  ServeRequest big;
  big.ids.assign(40000, 1);
  big.max_tokens = 2;
  big.spec = 7;
  big.mtp_prefix = 0;
  big.pd_ticket = std::string(64, 'a');
  bool got_recoverable = false;
  try {
    (void)session.Open(1, big, true);
  } catch (const RecoverableOpenError&) {
    got_recoverable = true;
  }
  assert(got_recoverable);
  assert(!session.Poisoned());
  assert(engine.calls == 0);

  // Follow-up valid PD request (mtp_prefix=4096 <= 37,120) must succeed on the same unpoisoned producer.
  ServeRequest ok = big;
  ok.ids.assign(4096, 2);
  ok.mtp_prefix = 4096;
  ok.pd_ticket = std::string(64, 'b');
  (void)session.Open(2, ok, true);
  assert(session.Prefill(2).empty());
  assert(exported && !session.Poisoned());
  session.Close(2);
}

static void GeneratedReservations(pd::Receiver& receiver, size_t rows, size_t charge) {
  using namespace std::chrono_literals;
  std::mt19937 rng(40949);
  auto now = std::chrono::steady_clock::now();
  std::map<std::string, decltype(now)> live;
  for (int step = 0; step < 2048; ++step) {
    const std::string ticket(64, char('0' + rng() % 5));
    if (rng() % 3 == 0) {
      now += std::chrono::seconds(rng() % 601);
      receiver.Expire(now);
      std::erase_if(live, [&](const auto& entry) { return entry.second <= now; });
    } else if (rng() % 2) {
      receiver.Cancel(ticket);
      live.erase(ticket);
    } else if (live.contains(ticket)) {
      try {
        receiver.ReserveTicket(ticket, rows, false, now);
        assert(false);
      } catch (const std::invalid_argument&) {}
    } else {
      const bool room = live.size() < 2;
      assert(receiver.ReserveTicket(ticket, rows, false, now) == room);
      if (room) live.emplace(ticket, now + 10min);
    }
    assert(receiver.HeldBytes() == live.size() * charge);
  }
  receiver.Expire(now + 10min);
  assert(receiver.HeldBytes() == 0);
}

// The commit of a transfer adds its ticket to two indexes. An allocation that fails between them must leave neither:
// the decoder then computes the prompt itself, in place of an error that says that the ticket was consumed.
static void TestCommitOutOfMemory(pd::Config rx, pd::Config tx, const SequenceState& seq, size_t budget,
                                  ServeRequest request, const ConversationSnapshot& source, size_t head,
                                  const std::vector<float>& logits) {
  const size_t rows = request.ids.size();
  std::atomic<long> fail_at{0};
  // The lookup runs on the receiver's thread, after the header and before the commit.
  auto receiver = ListenForTest<pd::Receiver>(rx, seq, 4096, budget, rows, [&](std::span<const int>, const StateTenant&) {
    g_pd_fail_ticket_after = fail_at;
    return pd::BaseMatch{};
  });
  tx.port = rx.port;
  int refused = 0;
  for (bool delivered = false; !delivered; ++fail_at) {
    assert(fail_at < 8);
    request.pd_ticket.assign(64, char('0' + fail_at));
    assert(receiver->ReserveTicket(request.pd_ticket, rows, false));
    try {
      pd::Publish(tx, request, source, head, 4096, 48, logits);
      delivered = true;
    } catch (const std::runtime_error&) {
      ++refused;
      // The sender can see the closed socket before the receiver drops the transfer.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (receiver->HeldBytes() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      assert(!receiver->HeldBytes());
    }
    assert(bool(receiver->Claim(request)) == delivered);
  }
  assert(refused >= 2);  // one for each index
}

static void TestExpiredTicketLocalPrefill(pd::Receiver& listener, ServeRequest request) {
  auto later = std::chrono::steady_clock::now() + std::chrono::seconds(601);
  request.cache_control = "refresh";
  request.max_tokens = 2;
  for (int id : {1, 2}) {
    if (id == 2) request.pd_ticket = std::string(64, 'd');  // missing after index cleanup
    MockEngine engine;
    engine.context = 16384;
    engine.prefill_rows = 4096;
    BatchSession<MockEngine> session(engine, 1);
    BatchCacheHooks cache;
    bool missed = false, resumed = false;
    cache.pd_claim = [&](const ServeRequest& r) -> BatchCacheHooks::PdRestore {
      if (!r.pd_ticket.empty()) {
        assert(!listener.Claim(r, later));
        missed = true;
      }
      return {};
    };
    cache.restore = [](const ServeRequest&) { return BatchRestore{}; };
    cache.tail = [&](const ServeRequest& r, std::span<const int>, int, BatchTailSource) {
      assert(engine.histories[0] == r.ids);
      return BatchResident{r.ids.size(), 0, false};
    };
    cache.resume = [&](const ServeRequest& local, BatchResident resident) {
      assert(missed && local.cache_control == "auto" && local.pd_ticket.empty());
      resumed = true;
      return BatchRestore{resident.length, false, resident.replay, true, true, resident.guarded};
    };
    session.SetCacheHooks(cache);
    // Generate one token from a real prefix so the slot retains its prompt.
    auto prefix = request;
    prefix.pd_ticket.clear();
    prefix.cache_control = "auto";
    prefix.max_tokens = 1;
    prefix.ids.resize(8192);
    assert(Complete(session, 3, prefix).size() == 1);
    engine.chunks.clear();
    auto opened = session.Open(id, request, true);
    assert(missed && resumed && opened.at(0).cached_tokens == 8192);
    auto first = session.Prefill(id);
    // A tail starts with a short replay head before the remaining bulk rows.
    for (size_t n = 0; first.empty() && n < request.ids.size() - 8192; ++n)
      first = session.Prefill(id);
    assert(!first.empty());
    assert(first.at(0).token == (request.ids.back() + 1) % 16);
    int computed = 0;
    for (int chunk : engine.chunks) computed += std::abs(chunk);
    assert(computed == 128);
    assert(engine.histories[0] == request.ids);
    session.Close(id);
  }
}

static void TestExpiredTicketDiskStage(pd::Receiver& listener, ServeRequest request) {
  request.cache_control = "refresh";
  request.max_tokens = 2;
  request.sampling.temperature = 1.;
  // Pick a draw distinguishable from the default seed on this exact row.
  MockEngine oracle;
  oracle.last = {(request.ids.back() + 1) % 16};
  const auto row = oracle.CopyLogits(1);
  request.sampling.seed = 0;
  const auto draw = [&] { return sampling::Draw(row, request.sampling, {}, request.ids.size()); };
  const int zero = draw();
  while (request.sampling.seed < 128 && draw() == zero) ++request.sampling.seed;
  assert(draw() != zero);
  auto now = std::chrono::steady_clock::now();
  pd::Ready probe;
  using namespace std::chrono_literals;
  probe.expiry = now + 100ms;
  assert(probe.AtAdmission(now, false) && probe.expiry == now + 100ms);
  assert(probe.AtAdmission(now, true) && probe.expiry == now + 1s);
  assert(probe.AtAdmission(now + 900ms, true) && probe.expiry == now + 1s);
  assert(!probe.AtAdmission(now + 1s, true));
  MockEngine engine;
  engine.context = 16384;
  engine.prefill_rows = 4096;
  BatchSession<MockEngine> session(engine, 1);
  BatchCacheHooks cache;
  int polls = 0;
  cache.pd_skip_stage = [&](const ServeRequest& r, bool front) { return listener.SkipStage(r, front, now); };
  cache.stage = [&](const ServeRequest& local, size_t floor, const BatchStageQueue& queue) {
    assert(local.pd_ticket.empty() && local.cache_control == "auto");
    assert(local.ids == request.ids && floor == 0 && queue.job == 42 && queue.read);
    return BatchStage{++polls == 1 ? "reading" : "ready", 8192};
  };
  cache.pd_claim = [&](const ServeRequest& r) -> BatchCacheHooks::PdRestore {
    assert(!listener.Claim(r, now));
    return {};
  };
  cache.restore = [&](const ServeRequest& local) {
    assert(local.sampling.seed == request.sampling.seed);
    assert(polls == 2 && local.pd_ticket.empty() && local.cache_control == "auto");
    engine.histories[0].assign(local.ids.begin(), local.ids.begin() + 8192);
    BatchRestore hit{8192};
    hit.tier = BatchCacheTier::Disk;
    return hit;
  };
  session.SetCacheHooks(cache);
  assert(session.Stage(request, 0, true, 42).state == "none" && polls == 0);
  request.tenant[0] ^= 1;
  assert(session.Stage(request, 0, true, 42).state == "none" && polls == 0);
  request.tenant[0] ^= 1;
  now += 602s;
  assert(session.Stage(request, 0, true, 42).state == "reading");
  assert(session.Stage(request, 0, true, 42).state == "ready");
  assert(engine.calls == 0);
  auto opened = session.Open(1, request, true);
  assert(opened.at(0).cached_tokens == 8192);
  const auto first = session.Prefill(1).at(0).token;
  const auto scores = engine.CopyLogits(1);
  assert(scores == row && first == draw() && first != zero);
  assert(engine.chunks.size() == 1 && std::abs(engine.chunks[0]) == 128);
  session.Close(1);
}

// The engine reads the key itself, so it repeats the server's check.
void TestKeyFileMustBePrivate() {
  namespace fs = std::filesystem;
  char path[] = "/tmp/pd-key-XXXXXX";
  const int fd = mkstemp(path);
  assert(fd >= 0);
  const std::string key(32, '*');
  assert(write(fd, key.data(), key.size()) == ssize_t(key.size()));
  close(fd);
  crucible::pd::Options options;
  options.key_file = path;
  for (auto [mode, allowed] : {std::pair{0600, true}, {0400, true}, {0640, false}, {0604, false}, {0610, false}}) {
    fs::permissions(path, fs::perms(mode));
    bool refused = false;
    try {
      assert(crucible::pd::LoadConfig(options).key[0] == '*');
    } catch (const std::invalid_argument& e) {
      refused = std::string_view(e.what()).find("chmod 600") != std::string_view::npos;
    }
    assert(refused != allowed);
  }
  fs::remove(path);
}

// CRU-M7: pd::LoadConfig must reject FIFOs without hanging, symlinks, dangling symlinks,
// directories, non-existent files, wrong-sized files, and all-zero keys.
void TestKeyFileHardening() {
  namespace fs = std::filesystem;
  char dir_tmpl[] = "/tmp/pd-key-hardening-XXXXXX";
  assert(mkdtemp(dir_tmpl) != nullptr);
  const fs::path dir(dir_tmpl);
  fs::permissions(dir, fs::perms::owner_all);

  const auto expect_refused = [](const std::string& path) {
    crucible::pd::Options options;
    options.key_file = path;
    bool refused = false;
    try {
      (void)crucible::pd::LoadConfig(options);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    assert(refused);
  };

  // Valid regular file (mode 0600, 32 nonzero bytes).
  const fs::path regular = dir / "valid.key";
  {
    const int fd = ::open(regular.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(fd >= 0);
    const std::string key(32, 'K');
    assert(::write(fd, key.data(), key.size()) == 32);
    ::close(fd);
  }
  {
    crucible::pd::Options ok_opts;
    ok_opts.key_file = regular.string();
    assert(crucible::pd::LoadConfig(ok_opts).key[0] == 'K');
  }

  // 1. Mode-0600 FIFO with no writer: must refuse immediately without hanging!
  const fs::path fifo = dir / "fifo.key";
  assert(::mkfifo(fifo.c_str(), 0600) == 0);
  expect_refused(fifo.string());

  // 2. Symlink to valid mode-0600 regular file: must refuse (O_NOFOLLOW).
  const fs::path link = dir / "link.key";
  fs::create_symlink(regular, link);
  expect_refused(link.string());

  // 3. Dangling symlink: must refuse.
  const fs::path dangling = dir / "dangling.key";
  fs::create_symlink(dir / "missing.target", dangling);
  expect_refused(dangling.string());

  // 4. Non-existent file, empty path, and embedded NUL byte: must refuse.
  expect_refused((dir / "does-not-exist.key").string());
  expect_refused("");
  expect_refused(regular.string() + std::string("\0ignored", 8));

  // 5. Directory (mode 0700): must refuse.
  const fs::path subdir = dir / "subdir.key";
  fs::create_directory(subdir);
  fs::permissions(subdir, fs::perms::owner_all);
  expect_refused(subdir.string());

  // 6. World-readable (0644) regular file: must refuse.
  fs::permissions(regular, fs::perms(0644));
  expect_refused(regular.string());
  fs::permissions(regular, fs::perms(0600));

  // 7. Wrong lengths (0, 31, 33 bytes) and 32 all-zero bytes: must refuse.
  for (const auto& [name, content] : std::vector<std::pair<std::string, std::string>>{
           {"empty.key", ""},
           {"short.key", std::string(31, 'x')},
           {"long.key", std::string(33, 'x')},
           {"zero.key", std::string(32, '\0')},
       }) {
    const fs::path p = dir / name;
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(fd >= 0);
    if (!content.empty()) assert(::write(fd, content.data(), content.size()) == ssize_t(content.size()));
    ::close(fd);
    expect_refused(p.string());
  }

  fs::remove_all(dir);
}

// CRU-L2: BaseCache::Insert replacement and EvictForLocked must not underflow or drift total_bytes_
// when std::bad_alloc is thrown inside Insert.
void TestBaseCacheOomNoUnderflow() {
  const auto make_snap = [](int seed) {
    auto s = std::make_shared<ConversationSnapshot>();
    s->hist.resize(kStateBlockRows);
    std::iota(s->hist.begin(), s->hist.end(), seed);
    s->bytes = SnapshotBytes(4096);
    return std::shared_ptr<const ConversationSnapshot>(std::move(s));
  };
  StateTenant tenant{};
  tenant[0] = 0x55;
  const auto snap_a = make_snap(100);
  const auto snap_b = make_snap(200);
  const auto snap_b_replacement = make_snap(200);
  const auto snap_c = make_snap(300);
  const size_t charge = pd::BaseCache::EntryCharge(*snap_a);
  assert(charge == pd::BaseCache::EntryCharge(*snap_b));
  assert(charge == pd::BaseCache::EntryCharge(*snap_b_replacement));
  assert(charge == pd::BaseCache::EntryCharge(*snap_c));

  // Case 1: OOM during replacement path (garbage.push_back throws on first alloc).
  for (long fail_at = 0; fail_at < 8; ++fail_at) {
    pd::BaseCache cache(charge * 2);
    cache.Insert(tenant, snap_a);
    cache.Insert(tenant, snap_b);
    assert(cache.Size() == 2 && cache.Bytes() == charge * 2);
    bool threw = false;
    g_pd_fail_after = fail_at;
    try {
      cache.Insert(tenant, snap_b_replacement);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_pd_fail_after = -1;
    // Invariant: Bytes() MUST always equal Size() * charge (never decremented without erase!).
    assert(cache.Bytes() == cache.Size() * charge);
    // Draining all entries must reach exactly 0 bytes with zero size_t underflow.
    while (cache.EvictOldest()) {
      assert(cache.Bytes() == cache.Size() * charge);
    }
    assert(cache.Size() == 0 && cache.Bytes() == 0);
    if (!threw) break;
  }

  // Case 2: OOM during EvictForLocked path (budget full, inserting C evicts oldest A).
  for (long fail_at = 0; fail_at < 8; ++fail_at) {
    pd::BaseCache cache(charge * 2);
    cache.Insert(tenant, snap_a);
    cache.Insert(tenant, snap_b);
    assert(cache.Size() == 2 && cache.Bytes() == charge * 2);
    bool threw = false;
    g_pd_fail_after = fail_at;
    try {
      cache.Insert(tenant, snap_c);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_pd_fail_after = -1;
    assert(cache.Bytes() == cache.Size() * charge);
    while (cache.EvictOldest()) {
      assert(cache.Bytes() == cache.Size() * charge);
    }
    assert(cache.Size() == 0 && cache.Bytes() == 0);
    if (!threw) break;
  }
}

static void TestPoisonedProducerRefusesBeforeAnyPrefill() {
  MockEngine engine;
  engine.context = 16384;
  BatchSession<MockEngine> session(engine, 1);
  pd::Options opts;
  opts.usb4 = std::array<int,4>{3,4,5,6};
  opts.streams = std::make_shared<pd::wire::HostStreams>(*opts.usb4);
  char key_path[] = "/tmp/usb4-key-XXXXXX";
  const int key = mkstemp(key_path);
  assert(key >= 0);
  std::string bytes(32, 'a');
  assert(fchmod(key, 0600) == 0);
  assert(write(key, bytes.data(), bytes.size()) == 32);
  close(key);
  opts.key_file = key_path;
  auto config = pd::LoadConfig(opts);
  std::filesystem::remove(key_path);
  assert(config.streams == opts.streams);
  opts.streams->poisoned = true;
  BatchCacheHooks cache;
  pd::InstallExport(cache, config, [](auto&&...) -> std::function<void()> {
    assert(false);
    return {};
  });
  session.SetCacheHooks(cache);
  ServeRequest request;
  request.ids = {1,2,3};
  request.spec = 0;
  request.max_tokens = 8;
  request.pd_ticket = std::string(64, 'e');
  try {
    session.Open(1, request, true);
    assert(false);
  } catch (const RecoverableOpenError& e) {
    assert(std::string_view(e.what()).find("fenced") != std::string_view::npos);
  }
  assert(session.Active() == 0 && engine.calls == 0 && engine.chunks.empty());
}

static void TestTransferFenceReleasesRequest() {
  MockEngine engine;
  engine.context = 16384;
  engine.prefill_rows = 4096;
  BatchSession<MockEngine> session(engine, 1);
  pd::Config cfg{};
  cfg.streams = std::make_shared<pd::wire::HostStreams>(std::array<int,4>{});
  BatchCacheHooks hooks;
  hooks.pd_claim = [](const auto&) { return BatchCacheHooks::PdRestore{}; };
  pd::InstallExport(hooks, cfg, [&](auto&&...) {
    return [&] {
      cfg.streams->poisoned = true;
      throw std::runtime_error("lane lost");
    };
  });
  session.SetCacheHooks(std::move(hooks));
  ServeRequest request;
  request.ids = {1, 2, 3};
  request.spec = 0;
  request.max_tokens = 1;
  request.pd_ticket = std::string(64, 'd');
  session.Open(1, request, true);
  const auto events = session.Prefill(1);
  assert(events.size() == 1 && events[0].error == "USB4 group fenced");
  assert(!events[0].token && !session.Active() && !session.Poisoned());
}

// The cache against a plain model of its rule: the most whole shared blocks win, the last use breaks a tie, an equal key
// is replaced, and the least recently used entries leave first.
static void TestBaseCacheEqualsAPlainModel() {
  struct Kept { StateTenant tenant; std::shared_ptr<const ConversationSnapshot> snapshot; size_t bytes; uint64_t tick; };
  std::mt19937 rng(17);
  const auto ids = [&] {
    std::vector<int> out;
    for (int blocks = int(rng() % 5); blocks > 0; --blocks) {
      out.insert(out.end(), kStateBlockRows, int(rng() % 4 == 0));
      if (rng() % 6 == 0) out[out.size() - (rng() % 2 ? 1 : kStateBlockRows)] = 9;  // the first or the last token of a block
    }
    out.insert(out.end(), rng() % 3, 5);
    return out;
  };
  size_t hits = 0, evicted = 0, ties = 0;
  for (int round = 0; round < 40; ++round) {
    std::vector<Kept> model;
    uint64_t clock = 0;
    ConversationSnapshot one;
    one.hist.resize(2 * kStateBlockRows);
    one.bytes = SnapshotBytes(4096);
    const size_t limit = pd::BaseCache::EntryCharge(one) * (1 + rng() % 6) + rng() % (1 << 16);
    pd::BaseCache cache(limit);
    const auto used = [&] { size_t sum = 0; for (const Kept& k : model) sum += k.bytes; return sum; };
    const auto oldest = [&] { return std::min_element(model.begin(), model.end(), [](auto& a, auto& b) { return a.tick < b.tick; }); };
    for (int op = 0; op < 120; ++op) {
      StateTenant tenant{};
      tenant[0] = uint8_t(rng() % 2);
      if (rng() % 2) {
        auto made = std::make_shared<ConversationSnapshot>();
        made->hist = ids();
        made->bytes = SnapshotBytes(4096);
        std::shared_ptr<const ConversationSnapshot> snapshot = std::move(made);
        if (rng() % 5 == 0 && !model.empty()) snapshot = model[rng() % model.size()].snapshot;  // the same object again
        const size_t bytes = pd::BaseCache::EntryCharge(*snapshot);
        cache.Insert(tenant, snapshot);
        if (snapshot->hist.size() >= kStateBlockRows && bytes <= limit) {
          std::erase_if(model, [&](const Kept& k) { return k.tenant == tenant && k.snapshot->hist == snapshot->hist; });
          while (used() + bytes > limit) model.erase(oldest()), ++evicted;
          model.push_back({tenant, snapshot, bytes, ++clock});
        }
      } else if (rng() % 12 == 0) {
        assert(cache.EvictOldest() == !model.empty());
        if (!model.empty()) model.erase(oldest());
      } else {
        const auto prompt = ids();
        const size_t least = rng() % 3 ? kStateBlockRows : 2 * kStateBlockRows - rng() % 2;
        Kept* best = nullptr;
        size_t blocks = 0;
        for (Kept& k : model) {
          const auto& hist = k.snapshot->hist;
          const size_t common = size_t(std::mismatch(hist.begin(), hist.end(), prompt.begin(), prompt.end()).first - hist.begin());
          const size_t shared = common / kStateBlockRows;
          if (k.tenant != tenant || !shared || prompt.size() < least || shared * kStateBlockRows < least) continue;
          ties += best && shared == blocks;
          if (shared > blocks || (shared == blocks && k.tick > best->tick)) best = &k, blocks = shared;
        }
        const auto got = cache.FindLongestPrefix(prompt, tenant, least);
        assert(got.snapshot == (best ? best->snapshot : nullptr));
        if (best) {
          assert(got.blocks && *got.blocks == blocks);
          best->tick = ++clock;
          ++hits;
        }
      }
      assert(cache.Size() == model.size() && cache.Bytes() == used());
    }
  }
  std::fprintf(stderr, "base cache model: %zu hits, %zu ties, %zu evictions\n", hits, ties, evicted);
  assert(hits > 200 && ties > 50 && evicted > 50);
}

static void TestCacheBaseBudget() {
  constexpr size_t rows = 16384, floor = 1ULL << 30;
  Engine engine;
  auto& seq = *engine.sequences_.emplace_back(std::make_unique<SequenceState>(rows));
  seq.compact_state = true;
  seq.qc.erase(kLayers);
  seq.qc.at(3).raw_slots = 16;
  std::vector<float> stk((kMaxRows + 1) * kWide), carry(kWide);
  ConversationPolicy policy;
  policy.prefill_rows = 4096;
  const auto reserve = pd::Reserve::For(seq, 256ULL << 20, true, {});
  const size_t capacity = reserve.pinned / 2;
  auto& pool = SnapshotChunkPool::Instance();
  pool.SetPinnedLimit(reserve.pinned + capacity);
  SnapshotBytes previous(capacity), incoming(capacity);  // both PD buffers are occupied
  BatchConversationCache<ConversationSnapshot> cache(capacity, {}, 1, floor);
  auto save = [&](int value, size_t available) {
    seq.hist.assign(rows, value);
    seq.retained.Reset();
    assert(seq.retained.Forward(rows, 0, rows).empty());
    const auto state = BatchFrontierResume(rows, 0);
    const size_t bytes = ConversationStateIO::Bytes(engine, seq, state, stk.data(), carry.data());
    return cache.Capture(seq.hist, policy, {rows, CacheRetention::Shared}, bytes, available, [&] {
      return ConversationStateIO::Save(engine, seq, state, stk.data(), carry.data());
    });
  };
  assert(save(7, floor + capacity));
  auto base = cache.FindLongestPrefix(seq.hist, policy, kStateBlockRows);
  assert(base);
  const bool admitted = save(8, floor);
  assert(pool.PinnedBytes() <= reserve.bytes + capacity);
  assert(!admitted && !cache.Evictions());
  // Host memory is available, but the cache still has room for only one snapshot.
  assert(!save(8, floor + capacity));
  base.reset();
  assert(save(8, floor) && cache.Evictions() == 1);
  assert(pool.PinnedBytes() <= reserve.bytes + capacity);
  pool.SetPinnedLimit(0);
}

static void TestCacheBaseLookup(Engine& e, SequenceState& a, SequenceState& b,
                                pd::Config rx, pd::Config cfg, size_t budget, size_t max_rows,
                                std::vector<float>& stk, std::vector<float>& carry,
                                const std::vector<float>& logits) {
  rx.mtp = false;
  cfg.mtp = false;
  constexpr int kPrefillRows = 4096;
  const size_t head = ConversationStateIO::HeadBytes(a);
  BatchConversationCache<ConversationSnapshot> cache(budget, {}, 4, 0, false);
  const auto policy_for = [](const StateTenant& tenant) {
    ConversationPolicy p;
    p.prefill_rows = kPrefillRows;
    p.tenant = tenant;
    return p;
  };
  auto receiver = ListenForTest<pd::Receiver>(
      rx, b, kPrefillRows, budget * 2, max_rows,
      [&](std::span<const int> ids, const StateTenant& tenant) {
        return cache.FindLongestPrefix(ids, policy_for(tenant), kStateBlockRows);
      });
  cfg.port = rx.port;

  auto make_snapshot = [&](std::vector<int> ids) {
    a.hist = std::move(ids);
    a.retained.Reset();
    assert(a.retained.Forward(a.hist.size(), 0, a.hist.size()).empty());
    ConversationResume r;
    r.length = a.hist.size();
    r.prompt_only = true;
    return ConversationStateIO::Save(e, a, r, stk.data(), carry.data());
  };

  StateTenant tenant_a{};
  tenant_a[0] = 0x11;
  StateTenant tenant_b{};
  tenant_b[0] = 0x22;

  // Save session A's 8192-row shared prefix (2 full KV blocks) into the decoder's prefix cache.
  std::vector<int> prefix_a(8192);
  std::iota(prefix_a.begin(), prefix_a.end(), 100);
  auto snap_a = make_snapshot(prefix_a);
  const auto frontier_a = CacheFrontier{prefix_a.size(), CacheRetention::Shared, false};
  assert(cache.Capture(prefix_a, policy_for(tenant_a), frontier_a, snap_a->bytes.size(),
                       budget, [&] { return std::make_shared<ConversationSnapshot>(*snap_a); }));

  // 1) Interleave a completely unrelated session B so Receiver::base_ becomes B.
  std::vector<int> prompt_b(8192);
  std::iota(prompt_b.begin(), prompt_b.end(), 500000);
  auto snap_b = make_snapshot(prompt_b);
  ServeRequest req_b;
  req_b.spec = 0;
  req_b.sampling.temperature = 0;
  req_b.ids = prompt_b;
  req_b.tenant = tenant_a;
  req_b.pd_ticket = std::string(64, '1');
  req_b.pd_full_logits = true;
  assert(receiver->ReserveTicket(req_b.pd_ticket, req_b.ids.size(), false));
  const auto stats_b = pd::Publish(cfg, req_b, *snap_b, head, kPrefillRows, 48, logits);
  assert(stats_b.reused_blocks == 0);
  assert(receiver->Claim(req_b) != nullptr);

  // 2) Send session A's continuation (8320 rows sharing the first 8192 tokens with cached A).
  // Receiver::base_ is B (0 matching blocks), so it must hit BatchConversationCache and reuse both blocks.
  std::vector<int> prompt_a2(8320);
  std::iota(prompt_a2.begin(), prompt_a2.end(), 100);
  a.g[0] += 1;
  auto snap_a2 = make_snapshot(prompt_a2);
  ServeRequest req_a2;
  req_a2.spec = 0;
  req_a2.sampling.temperature = 0;
  req_a2.ids = prompt_a2;
  req_a2.tenant = tenant_a;
  req_a2.pd_ticket = std::string(64, '2');
  req_a2.pd_full_logits = true;
  assert(receiver->ReserveTicket(req_a2.pd_ticket, req_a2.ids.size(), false));
  const auto stats_a2 = pd::Publish(cfg, req_a2, *snap_a2, head, kPrefillRows, 48, logits);
  assert(stats_a2.reused_blocks == 2);
  assert(stats_a2.wire_bytes < stats_a2.bytes);
  auto out_a2 = receiver->Claim(req_a2);
  assert(out_a2 != nullptr);
  std::vector<StreamRange> all_a2{{0, snap_a2->bytes.size()}};
  assert(DigestRanges(snap_a2->bytes, all_a2) == DigestRanges(out_a2->snapshot->bytes, all_a2));
  out_a2.reset();

  // 3) Tenant isolation: identical tokens under tenant_b must NOT reuse tenant_a's cached prefix.
  ServeRequest req_other = req_a2;
  req_other.tenant = tenant_b;
  req_other.pd_ticket = std::string(64, '3');
  assert(receiver->ReserveTicket(req_other.pd_ticket, req_other.ids.size(), false));
  const auto stats_other = pd::Publish(cfg, req_other, *snap_a2, head, kPrefillRows, 48, logits);
  assert(stats_other.reused_blocks == 0);
  assert(receiver->Claim(req_other) != nullptr);

  // 4) Interleave B again and resend A' to exercise memoized block_hashes_ on the cached snapshot.
  req_b.pd_ticket = std::string(64, '4');
  assert(receiver->ReserveTicket(req_b.pd_ticket, req_b.ids.size(), false));
  pd::Publish(cfg, req_b, *snap_b, head, kPrefillRows, 48, logits);
  assert(receiver->Claim(req_b) != nullptr);

  req_a2.pd_ticket = std::string(64, '5');
  assert(receiver->ReserveTicket(req_a2.pd_ticket, req_a2.ids.size(), false));
  const auto stats_a2_repeat = pd::Publish(cfg, req_a2, *snap_a2, head, kPrefillRows, 48, logits);
  assert(stats_a2_repeat.reused_blocks == 2);
  assert(receiver->Claim(req_a2) != nullptr);

  // 5) Multi-threaded concurrent lookup + cache mutation under ASan/UBSan.
  std::atomic<bool> stop_mutator{false};
  std::jthread mutator([&] {
    int iter = 0;
    while (!stop_mutator.load(std::memory_order_relaxed)) {
      std::vector<int> churn(4096);
      std::iota(churn.begin(), churn.end(), 900000 + (iter++ % 16) * 4096);
      auto s = std::make_shared<ConversationSnapshot>(*snap_a);
      s->hist = churn;
      s->resume.length = churn.size();
      const auto f = CacheFrontier{churn.size(), CacheRetention::Session, false};
      cache.Capture(churn, policy_for(tenant_a), f, s->bytes.size(), budget, [&] { return s; });
      (void)cache.Find(prefix_a, policy_for(tenant_a), prefix_a.size(), prefix_a.size(), kPrefillRows);
    }
  });
  for (int i = 0; i < 6; ++i) {
    ServeRequest req = req_a2;
    req.pd_ticket = std::string(63, '6') + char('a' + i);
    assert(receiver->ReserveTicket(req.pd_ticket, req.ids.size(), false));
    const auto st = pd::Publish(cfg, req, *snap_a2, head, kPrefillRows, 48, logits);
    assert(st.reused_blocks == 2);
    assert(receiver->Claim(req) != nullptr);
  }
  stop_mutator.store(true, std::memory_order_relaxed);
  mutator.join();

  // Reuse a cancelled ticket after Prepare but before commit. Neither the old
  // commit nor its error cleanup may consume the new one-row reservation.
  auto old = req_b;
  old.pd_ticket.assign(64, '7');
  old.ids.resize(kPrefillRows);
  auto stale = make_snapshot(old.ids);
  auto replacement = old;
  replacement.ids.resize(1);
  auto fresh = make_snapshot(replacement.ids);
  SnapshotChunkPool::Instance().SetPinnedLimit(0);
  assert(receiver->ReserveTicket(old.pd_ticket, old.ids.size(), false));
  std::function<void()> reuse = [&] {
    receiver->Cancel(old.pd_ticket);
    assert(receiver->ReserveTicket(replacement.pd_ticket, replacement.ids.size(), false));
  };
  before_pin.store(&reuse);
  Reject([&] { pd::Publish(cfg, old, *stale, head, kPrefillRows, 48, logits); });
  assert(!receiver->Claim(old));
  pd::Publish(cfg, replacement, *fresh, head, kPrefillRows, 48, logits);
  assert(receiver->Claim(replacement));
}

static void TestPagedKvScatterGatherAndRoundTrip(Engine& e, pd::Config rx, pd::Config cfg,
                                                 const std::vector<float>& stk, const std::vector<float>& carry,
                                                 const std::vector<float>& logits) {
  // 1. Pure scatter/gather round-trip parity across odd/even page counts, partial tails, multi-block
  //    prompts (4096+), and both FP32 and BF16 ik_pool layouts, plus exact QsaPoolWordOffsetOf equivalence.
  for (const bool pool_bf16 : {false, true}) {
    const int trunk_layers = 2;
    const auto layout = crucible::PagedQsaLayout::Make(trunk_layers, kQsaKvLayoutFp16, pool_bf16, 128);
    for (const size_t total_tokens : {size_t(1), size_t(63), size_t(64), size_t(65), size_t(127), size_t(128),
                                      size_t(129), size_t(4096), size_t(4160)}) {
      const size_t num_pages = (total_tokens + 63u) / 64u;
      std::vector<crucible::PagedQsaLayerOffsets> offsets;
      size_t off = 128;  // simulate fixed head bytes
      for (int qi = 0; qi < trunk_layers; ++qi) {
        const auto sizes = QsaSnapshotSpans(kQsaKvLayoutFp16, kQsaRawSlots, total_tokens, pool_bf16);
        crucible::PagedQsaLayerOffsets lo;
        lo.k_off = off;
        off += sizes[0].bytes;
        lo.v_off = off;
        off += sizes[1].bytes;
        off += sizes[2].bytes;  // ik_raw
        lo.pool_off = off;
        off += sizes[3].bytes;
        offsets.push_back(lo);
      }
      SnapshotBytes snap(off + 64);
      std::vector<std::vector<uint8_t>> src_pages(num_pages, std::vector<uint8_t>(layout.page_payload_bytes, 0));
      for (size_t p = 0; p < num_pages; ++p) {
        const size_t rows = std::min<size_t>(64, total_tokens - p * 64);
        for (int qi = 0; qi < trunk_layers; ++qi) {
          uint8_t* lf = src_pages[p].data() + size_t(qi) * layout.layer_page_bytes;
          for (size_t r = 0; r < rows * layout.k_pos_bytes; ++r)
            lf[r] = static_cast<uint8_t>((p * 31 + qi * 17 + r) & 0xFF);
          for (size_t r = 0; r < rows * layout.v_pos_bytes; ++r)
            lf[layout.k_page_bytes + r] = static_cast<uint8_t>((p * 43 + qi * 23 + r + 5) & 0xFF);
          auto* fp = reinterpret_cast<uint32_t*>(lf + layout.k_page_bytes + layout.v_page_bytes);
          const int words = layout.PoolWordsPerDim();
          for (int w = 0; w < words; ++w) {
            for (int blk = 0; blk < 16; ++blk) {
              fp[w * 16 + blk] = static_cast<uint32_t>((qi << 24) | (p << 16) | (w << 8) | blk);
            }
          }
        }
        crucible::ScatterPagedQsaPageToSnapshot(layout, p, total_tokens, offsets, src_pages[p].data(), snap);
      }
      crucible::ZeroTrailingHalfTileInSnapshot(layout, num_pages, offsets, snap);

      // Verify exact QsaPoolWordOffsetOf equivalence for block b and dim d in contiguous snapshot,
      // and verify trailing padding blocks in partial pages are deterministically zeroed.
      const auto flat_snap = snap.Copy();
      const int dims_per_word = pool_bf16 ? 2 : 1;
      for (int qi = 0; qi < trunk_layers; ++qi) {
        const auto* contig_pool = reinterpret_cast<const uint32_t*>(flat_snap.data() + offsets[size_t(qi)].pool_off);
        for (size_t p = 0; p < num_pages; ++p) {
          const size_t rows = std::min<size_t>(64, total_tokens - p * 64);
          const size_t valid_blocks = (rows + 3) / 4;
          for (int blk = 0; blk < 16; ++blk) {
            const int global_b = static_cast<int>(p * 16 + size_t(blk));
            for (int w = 0; w < layout.PoolWordsPerDim(); ++w) {
              const int d = w * dims_per_word;
              const size_t word_off = pool_bf16 ? QsaPoolWordOffsetOf<true>(global_b, d)
                                                : QsaPoolWordOffsetOf<false>(global_b, d);
              const uint32_t expected = (size_t(blk) < valid_blocks)
                                            ? static_cast<uint32_t>((qi << 24) | (p << 16) | (w << 8) | blk)
                                            : 0u;
              assert(contig_pool[word_off] == expected);
            }
          }
        }
      }

      // Gather back into 64-token pages and verify bit-exact parity (with trailing partial-page pool blocks zeroed).
      std::vector<uint8_t> dst_page(layout.page_payload_bytes);
      for (size_t p = 0; p < num_pages; ++p) {
        const size_t rows = std::min<size_t>(64, total_tokens - p * 64);
        const size_t valid_blocks = (rows + 3) / 4;
        std::vector<uint8_t> expected_page = src_pages[p];
        if (valid_blocks < 16) {
          for (int qi = 0; qi < trunk_layers; ++qi) {
            auto* fp = reinterpret_cast<uint32_t*>(expected_page.data() + size_t(qi) * layout.layer_page_bytes +
                                                   layout.k_page_bytes + layout.v_page_bytes);
            for (int w = 0; w < layout.PoolWordsPerDim(); ++w) {
              for (size_t blk = valid_blocks; blk < 16; ++blk) {
                fp[size_t(w) * 16 + blk] = 0u;
              }
            }
          }
        }
        std::fill(dst_page.begin(), dst_page.end(), 0xa5);
        crucible::GatherSnapshotToPagedQsaPage(layout, p, total_tokens, offsets, snap, dst_page.data());
        assert(dst_page == expected_page);
      }
      crucible::GatherSnapshotToPagedQsaPage(layout, num_pages, total_tokens, offsets, snap, dst_page.data());
      assert(std::ranges::all_of(dst_page, [](uint8_t byte) { return byte == 0; }));
    }
  }

  // An odd BF16 dimension leaves an unwritten half-word in each row of a full page.
  {
    const auto padded = crucible::PagedQsaLayout::Make(1, kQsaKvLayoutFp16, true, 127);
    const std::array<crucible::PagedQsaLayerOffsets, 1> offsets{};
    SnapshotBytes snap(padded.page_payload_bytes);
    std::vector<uint8_t> page(padded.page_payload_bytes, 0xa5);
    crucible::WriteSnapshotRange(snap, 0, page.data(), page.size());
    crucible::GatherSnapshotToPagedQsaPage(padded, 0, 64, offsets, snap, page.data());
    const size_t covered = padded.k_page_bytes + padded.v_page_bytes + size_t(padded.PoolWordsPerDim()) * 64;
    assert(page[covered - 1] == 0xa5 && covered < page.size());
    assert(std::all_of(page.begin() + covered, page.end(), [](uint8_t byte) { return byte == 0; }));
  }

  // 2. End-to-end SavePaged -> pd::Publish -> pd::Receiver (empty BaseLookup) -> RestorePaged with MtpHeld.
  struct MockKvPool {
    size_t payload_bytes;
    std::vector<int32_t> pages;
    std::vector<std::vector<uint8_t>> storage;
    size_t canonicalized = 0;
    size_t checkpoint_pos = 0;
    bool prepared = false;
    bool synced = false;
    std::vector<std::string> hook_order;
    std::vector<int32_t> SlotPages(int) const { return pages; }
    size_t PagePayloadBytes() const noexcept { return payload_bytes; }
    void ExtractPage(int32_t pid, uint8_t* dst) {
      std::memcpy(dst, storage.at(size_t(pid)).data(), payload_bytes);
    }
    void RestorePage(int32_t pid, const uint8_t* src) {
      std::memcpy(storage.at(size_t(pid)).data(), src, payload_bytes);
    }
    void Synchronize() { synced = true; }
    void PromotePdRestoredSlot(int) { hook_order.push_back("promote"); }
    void CanonicalizeCompleted(int, size_t n) {
      canonicalized = n;
      hook_order.push_back("canonicalize");
    }
    void SaveRecurrentCheckpointAt(int, size_t n) {
      checkpoint_pos = n;
      hook_order.push_back("checkpoint");
    }
    void PrepareSlotForDecode(int) { prepared = true; }
  };

  auto src_seq = std::make_unique<SequenceState>(4096);
  auto dst_seq = std::make_unique<SequenceState>(4096);
  // Simulate paged trunk QSA: c.k == nullptr, c.v == nullptr, c.ik_pool == nullptr, c.ik_raw != nullptr.
  src_seq->qc[3].k = nullptr;
  src_seq->qc[3].v = nullptr;
  src_seq->qc[3].ik_pool = nullptr;
  dst_seq->qc[3].k = nullptr;
  dst_seq->qc[3].v = nullptr;
  dst_seq->qc[3].ik_pool = nullptr;
  e.sequences_.push_back(std::move(src_seq));
  e.sequences_.push_back(std::move(dst_seq));
  auto& ps = *e.sequences_[e.sequences_.size() - 2];
  auto& pd_dst = *e.sequences_[e.sequences_.size() - 1];

  const size_t n = 192;  // 3 pages (odd page count)
  const size_t num_pages = 3;
  const auto layout = crucible::PagedQsaLayout::Make(1, kQsaKvLayoutFp16, kQsaPoolBf16, 128);
  MockKvPool src_pool{layout.page_payload_bytes, {0, 1, 2},
                      std::vector<std::vector<uint8_t>>(num_pages, std::vector<uint8_t>(layout.page_payload_bytes, 0))};
  MockKvPool dst_pool{layout.page_payload_bytes, {0, 1, 2},
                      std::vector<std::vector<uint8_t>>(num_pages, std::vector<uint8_t>(layout.page_payload_bytes, 0))};
  for (size_t p = 0; p < num_pages; ++p) {
    for (size_t i = 0; i < layout.page_payload_bytes; ++i)
      src_pool.storage[p][i] = static_cast<uint8_t>((p * 53 + i * 7 + 11) & 0xFF);
  }
  ps.g[0] = 42;
  ps.hist.resize(n);
  std::iota(ps.hist.begin(), ps.hist.end(), 100);
  ps.retained.Reset();
  assert(ps.retained.Forward(n, 0, n).empty());
  e.EnsureMtpCache(ps, 0);
  std::fill(ps.k.begin(), ps.k.end(), 61);
  std::fill(ps.v.begin(), ps.v.end(), 62);
  std::fill(ps.raw.begin(), ps.raw.end(), 63);
  std::fill(ps.pool.begin(), ps.pool.end(), 64);

  ConversationResume r;
  r.length = n;
  r.mpos = 63;
  r.prompt_only = true;
  r.have_carry = true;
  auto saved = ConversationStateIO::SavePaged(e, ps, src_pool, 0, r, const_cast<float*>(stk.data()),
                                              const_cast<float*>(carry.data()));

  rx.mtp = cfg.mtp = true;
  const auto reserve = pd::Reserve::For(pd_dst, size_t(512) << 20, true, pd::Options{.max_rows = 4096, .mtp = true});
  auto receiver = ListenForTest<pd::Receiver>(rx, pd_dst, 4096, reserve.bytes, reserve.rows);
  cfg.port = rx.port;

  ServeRequest req;
  req.ids = ps.hist;
  req.max_tokens = 64;
  req.cache_control = "refresh";
  req.spec = 4;
  req.mtp_prefix = 64;
  req.pd_ticket = std::string(64, 'f');
  assert(receiver->ReserveTicket(req.pd_ticket, n, true));
  pd::Publish(cfg, req, *saved, ConversationStateIO::HeadBytes(ps), 4096, 48, logits);
  auto item = receiver->Claim(req);
  assert(item && item->greedy == 48 && *item->logits == logits);

  std::vector<float> dst_stk(stk.size(), 0.0f), dst_carry(carry.size(), 0.0f);
  const auto resumed = ConversationStateIO::RestorePaged(e, pd_dst, dst_pool, 0, *item->snapshot,
                                                         dst_stk.data(), dst_carry.data());
  assert(resumed.length == n && resumed.mpos == 63 && resumed.have_carry);
  assert(dst_stk == stk && dst_carry == carry);
  assert(pd_dst.g[0] == 42 && pd_dst.hist == ps.hist);
  assert(dst_pool.synced && dst_pool.prepared && dst_pool.canonicalized == n && dst_pool.checkpoint_pos == n);
  assert((dst_pool.hook_order == std::vector<std::string>{"promote", "canonicalize", "checkpoint"}));
  assert(dst_pool.storage == src_pool.storage);
  assert(pd_dst.qc.contains(kLayers));
  assert(pd_dst.k[512 * 63 - 1] == 61 && pd_dst.v[512 * 63 - 1] == 62);
  e.sequences_.pop_back();
  e.sequences_.pop_back();
}

static void TestPagedPdBaseCache(Engine& e, SequenceState& a, SequenceState& b,
                                 pd::Config rx, pd::Config cfg,
                                 size_t budget, size_t rows,
                                 const std::vector<float>& stk, const std::vector<float>& carry,
                                 const std::vector<float>& logits) {
  rx.mtp = false;
  cfg.mtp = false;
  pd::BaseCache base_cache(budget);
  auto receiver = ListenForTest<pd::Receiver>(
      rx, b, 4096, budget * 2, rows,
      [&base_cache](std::span<const int> ids, const StateTenant& tenant) {
        return base_cache.FindLongestPrefix(ids, tenant, kStateBlockRows);
      });
  cfg.port = rx.port;

  const auto make_snapshot = [&](std::vector<int> ids) {
    a.hist = std::move(ids);
    a.retained.Reset();
    assert(a.retained.Forward(a.hist.size(), 0, a.hist.size()).empty());
    ConversationResume r;
    r.length = a.hist.size();
    r.prompt_only = true;
    return ConversationStateIO::Save(e, a, r, const_cast<float*>(stk.data()),
                                     const_cast<float*>(carry.data()));
  };
  const auto make_req = [](const std::vector<int>& ids, char ticket_ch, StateTenant tenant) {
    ServeRequest r;
    r.ids = ids;
    r.max_tokens = 16;
    r.spec = 0;
    r.sampling.temperature = 0.0f;
    r.cache_control = "refresh";
    r.pd_ticket = std::string(64, ticket_ch);
    r.tenant = tenant;
    return r;
  };
  const auto publish_and_claim = [&](const ServeRequest& r, const ConversationSnapshot& snap,
                                     size_t* reused_out = nullptr) {
    assert(receiver->ReserveTicket(r.pd_ticket, r.ids.size(), false));
    const auto stats = pd::Publish(cfg, r, snap, ConversationStateIO::HeadBytes(a), 4096, 7, logits);
    if (reused_out) *reused_out = stats.reused_blocks;
    auto item = receiver->Claim(r);
    assert(item && item->greedy == 7);
    return item;
  };

  std::vector<int> prompt_a(kStateBlockRows + 8);
  std::iota(prompt_a.begin(), prompt_a.end(), 100);
  std::vector<int> prompt_b(kStateBlockRows + 8);
  std::iota(prompt_b.begin(), prompt_b.end(), 5000);
  std::vector<int> prompt_a2 = prompt_a;
  prompt_a2.push_back(999);

  auto snap_a = make_snapshot(prompt_a);
  StateTenant tenant_1{};
  tenant_1[0] = 1;
  StateTenant tenant_2{};
  tenant_2[0] = 2;

  // 1. Receive A on tenant_1 and record in BaseCache (as PagedPdBridge::Restore does).
  auto item_a = publish_and_claim(make_req(prompt_a, '1', tenant_1), *snap_a);
  base_cache.Insert(tenant_1, item_a->snapshot);
  assert(base_cache.Size() == 1);
  assert(base_cache.Bytes() == pd::BaseCache::EntryCharge(*item_a->snapshot));

  // 2. Receive unrelated B on tenant_1 so Receiver::base_ is overwritten by B.
  auto snap_b = make_snapshot(prompt_b);
  auto item_b = publish_and_claim(make_req(prompt_b, '2', tenant_1), *snap_b);
  base_cache.Insert(tenant_1, item_b->snapshot);
  assert(base_cache.Size() == 2);

  // 3. Strict tenant isolation: tenant_2 must NOT see tenant_1's cached base.
  assert(!base_cache.FindLongestPrefix(prompt_a2, tenant_2, kStateBlockRows).snapshot);
  // tenant_1 DOES see A's snapshot even though Receiver::base_ is now B.
  auto hit = base_cache.FindLongestPrefix(prompt_a2, tenant_1, kStateBlockRows).snapshot;
  assert(hit && hit->hist == prompt_a);

  // 4. Receive A2 on tenant_1: Receiver uses BaseLookup (A) for delta reuse and verifies SHA-256.
  auto snap_a2 = make_snapshot(prompt_a2);
  size_t reused_a2 = 0;
  auto item_a2 = publish_and_claim(make_req(prompt_a2, '3', tenant_1), *snap_a2, &reused_a2);
  assert(item_a2->snapshot->hist == prompt_a2 && reused_a2 >= 1);

  // 5. Deficit-checked eviction:
  //    (a) when Receiver's deficit exceeds BaseCache::Bytes(), 0 evictions occur;
  //    (b) when deficit is covered by a Receiver-tracked snapshot in BaseCache, eviction frees it and admits.
  {
    auto tight_rx = rx;
    tight_rx.port = 0;
    const size_t one_charge = pd::BaseCache::EntryCharge(*item_a->snapshot);
    const size_t big_rows = prompt_a.size() + kStateBlockRows;
    assert(big_rows <= rows);
    auto tight = ListenForTest<pd::Receiver>(tight_rx, b, 4096, one_charge * 2, rows);
    auto tight_cfg = cfg;
    tight_cfg.port = tight_rx.port;

    const auto req_t1 = make_req(prompt_a, 'a', tenant_1);
    assert(tight->ReserveTicket(req_t1.pd_ticket, prompt_a.size(), false));
    pd::Publish(tight_cfg, req_t1, *snap_a, ConversationStateIO::HeadBytes(a), 4096, 7, logits);
    auto tight_item = tight->Claim(req_t1);
    assert(tight_item);

    pd::BaseCache small_cache(one_charge * 2);
    small_cache.Insert(tenant_1, tight_item->snapshot);
    tight_item.reset();  // BaseCache and tight->base_ are now the only owners of this snapshot.
    assert(small_cache.Size() == 1);

    auto try_reserve = [&](const std::string& ticket, size_t req_rows) {
      if (tight->ReserveTicket(ticket, req_rows, false)) return true;
      while (true) {
        const size_t deficit = tight->ReserveDeficit(req_rows, false);
        if (deficit == 0) return tight->ReserveTicket(ticket, req_rows, false);
        if (small_cache.Bytes() < deficit) return false;
        if (!small_cache.EvictOldest()) return false;
        if (tight->ReserveTicket(ticket, req_rows, false)) return true;
      }
    };

    // (a) Hold the second half of tight's budget with a promised ticket so avail == 0.
    //     Requesting big_rows has deficit > one_charge == small_cache.Bytes(), so 0 evictions occur.
    const std::string blocker_ticket(64, 'b');
    assert(tight->ReserveTicket(blocker_ticket, prompt_a.size(), false));
    assert(tight->ReserveDeficit(big_rows, false) > small_cache.Bytes());
    assert(!try_reserve(std::string(64, 'c'), big_rows));
    assert(small_cache.Size() == 1);

    // (b) Release the promised ticket: now avail == one_charge, so big_rows has
    //     0 < deficit <= small_cache.Bytes(). Evicting the Receiver-tracked snapshot admits it.
    tight->Cancel(blocker_ticket);
    assert(tight->ReserveDeficit(big_rows, false) > 0);
    assert(tight->ReserveDeficit(big_rows, false) <= small_cache.Bytes());
    assert(try_reserve(std::string(64, 'd'), big_rows));
    assert(small_cache.Size() == 0);
    tight->Cancel(std::string(64, 'd'));

    // (c) Regression for Receiver::Loop retaining loop-local shared_ptrs past the commit ACK:
    //     an immediate Claim + reset + ReserveTicket(big_rows) right after Publish returns must
    //     always see base_.use_count() == 1 and admit without racing Loop's post-ACK logging.
    for (int iter = 0; iter < 16; ++iter) {
      std::string pub_ticket(64, '0');
      pub_ticket[62] = static_cast<char>('a' + (iter / 10));
      pub_ticket[63] = static_cast<char>('0' + (iter % 10));
      auto req_i = make_req(prompt_a, 'a', tenant_1);
      req_i.pd_ticket = pub_ticket;
      assert(tight->ReserveTicket(req_i.pd_ticket, prompt_a.size(), false));
      pd::Publish(tight_cfg, req_i, *snap_a, ConversationStateIO::HeadBytes(a), 4096, 7, logits);
      auto claimed_i = tight->Claim(req_i);
      assert(claimed_i);
      claimed_i.reset();
      std::string next_ticket(64, '1');
      next_ticket[62] = static_cast<char>('a' + (iter / 10));
      next_ticket[63] = static_cast<char>('0' + (iter % 10));
      assert(tight->ReserveDeficit(big_rows, false) == 0);
      assert(tight->ReserveTicket(next_ticket, big_rows, false));
      tight->Cancel(next_ticket);
    }
  }

  // 5b. ASan regression for BaseCache::Insert replacement triggering LRU eviction of another entry.
  {
    auto b2 = std::make_shared<ConversationSnapshot>(*item_b->snapshot);
    b2->bytes = SnapshotBytes(item_b->snapshot->bytes.size() + SnapshotChunkPool::kChunkBytes);
    const size_t charge_a = pd::BaseCache::EntryCharge(*item_a->snapshot);
    const size_t charge_b1 = pd::BaseCache::EntryCharge(*item_b->snapshot);
    const size_t charge_b2 = pd::BaseCache::EntryCharge(*b2);
    assert(charge_b2 > charge_b1);
    const size_t cap = charge_a + charge_b1;
    assert(charge_b2 <= cap && charge_a + charge_b2 > cap);

    pd::BaseCache replace_cache(cap);
    replace_cache.Insert(tenant_1, item_a->snapshot);
    replace_cache.Insert(tenant_1, item_b->snapshot);
    assert(replace_cache.Size() == 2 && replace_cache.Bytes() == charge_a + charge_b1);

    // Replacing B1 with larger B2 must evict LRU entry A without dangling references.
    replace_cache.Insert(tenant_1, b2);
    assert(replace_cache.Size() == 1);
    assert(replace_cache.Bytes() == charge_b2);
    assert(!replace_cache.FindLongestPrefix(prompt_a, tenant_1, kStateBlockRows).snapshot);
    auto found_b2 = replace_cache.FindLongestPrefix(prompt_b, tenant_1, kStateBlockRows).snapshot;
    assert(found_b2 == b2);
  }

  // 6. Concurrent BaseCache reads/writes/evictions under ASan/UBSan.
  {
    pd::BaseCache conc_cache(budget);
    std::atomic<bool> stop{false};
    std::thread reader([&] {
      while (!stop.load(std::memory_order_relaxed)) {
        auto found = conc_cache.FindLongestPrefix(prompt_a2, tenant_1, kStateBlockRows).snapshot;
        if (found) assert(found->hist == prompt_a);
        assert(!conc_cache.FindLongestPrefix(prompt_a2, tenant_2, kStateBlockRows).snapshot);
      }
    });
    for (int iter = 0; iter < 64; ++iter) {
      conc_cache.Insert(tenant_1, item_a->snapshot);
      conc_cache.Insert(tenant_1, item_b->snapshot);
      conc_cache.EvictOldest();
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    conc_cache.Clear();
    assert(conc_cache.Size() == 0 && conc_cache.Bytes() == 0);
  }

  // 7. LRU eviction releases oldest entry cleanly.
  assert(base_cache.EvictOldest());
  assert(base_cache.Size() == 1);
  base_cache.Clear();
  assert(base_cache.Size() == 0 && base_cache.Bytes() == 0);
}

int main() {
  TestPagedPdBridgeCtorOomFreesStk();
  TestCacheBaseBudget();
  TestKeyFileMustBePrivate();
  TestKeyFileHardening();
  TestBaseCacheOomNoUnderflow();
  TestBaseCacheEqualsAPlainModel();
  TestTransferFenceReleasesRequest();
  TestPoisonedProducerRefusesBeforeAnyPrefill();
  pd::Config cfg{};
  cfg.bind = {"127.0.0.1", "127.0.0.5"};
  cfg.peer = {"127.0.0.2", "127.0.0.6"};
  cfg.key.fill(42);
  cfg.timeout_ms = 5000;
  cfg.identity = std::string(64, 'a');
  pd::Options options;
  // A matching full causal block permits negotiation but never replaces a byte digest.
  std::vector<int> prior(kStateBlockRows + 1, 7), incoming = prior;
  assert(pd::SharedBlocks(prior, incoming) == 1);
  incoming.back()++;
  assert(pd::SharedBlocks(prior, incoming) == 1);
  incoming[kStateBlockRows - 1]++;
  assert(pd::SharedBlocks(prior, incoming) == 0);
  prior.resize(kStateBlockRows - 1);
  assert(pd::SharedBlocks(prior, prior) == 0);
  assert(pd::SharedBlocks(incoming, prior) == 0);
  Engine e;
  constexpr int n = 8320;
  for (int i = 0; i < 2; ++i) {
    auto& seq = *e.sequences_.emplace_back(std::make_unique<SequenceState>(n));
    seq.compact_state = true;
    seq.qc.erase(kLayers);
    seq.qc.at(3).raw_slots = 16;
  }
  SequenceState& a = *e.sequences_[0];
  SequenceState& b = *e.sequences_[1];
  a.g[0] = 11;
  a.h[0] = 12;
  a.p[0] = 13;
  a.ple[0] = 14;
  std::iota(a.trunk_k.begin(), a.trunk_k.end(), 20);
  std::iota(a.trunk_v.begin(), a.trunk_v.end(), 100);
  std::iota(a.trunk_pool.begin(), a.trunk_pool.end(), 150);
  std::fill_n(a.trunk_raw.begin(), 16 * 128, 19);
  std::vector<float> stk((kMaxRows + 1) * kWide, 31), carry(kWide, 32);
  std::vector<float> logits(kVocab);
  std::iota(logits.begin(), logits.end(), 0.f);
  ServeRequest request;
  request.spec = 0;
  {
    const std::string prefix = R"({"ids":[1],"temperature":0,"spec":0,"stop_ids":[],"max_tokens":2,"pd_full_logits":)";
    const auto suffix = std::string(R"(,"pd_ticket":")") + std::string(64, 'a') + R"("})";
    assert(ParseServeRequest(prefix + "1" + suffix, 64).pd_full_logits);
    Reject([&] { ParseServeRequest(prefix + "2" + suffix, 64); });
    Reject([&] { ParseServeRequest(prefix + "1}", 64); });
    auto sampled = request;
    sampled.sampling.temperature = 0.7;
    Reject([&] { pd::Check(sampled, false); });
    pd::Check(sampled, false, true);
    sampled.sampling.temperature = 0;
    sampled.sampling.presence_penalty = 1.5;
    Reject([&] { pd::Check(sampled, false); });
    pd::Check(sampled, false, true);
    sampled.think_moe_top_k = 1;
    Reject([&] { pd::Check(sampled, false, true); });
    sampled.think_moe_top_k = 0;
    sampled.output_sampling = sampled.sampling;
    Reject([&] { pd::Check(sampled, false, true); });
    sampled.output_sampling.reset();
    sampled.tool_sampling = sampled.sampling;
    Reject([&] { pd::Check(sampled, false, true); });
  }
  auto rx = cfg;
  std::swap(rx.peer, rx.bind);
  const auto send = pd::Reserve::For(a, 256ULL << 20, false, options);
  const auto receive = pd::Reserve::For(b, 256ULL << 20, true, options);
  assert(receive.pinned == 2 * send.pinned);
  assert(receive.bytes == 2 * send.bytes && send.bytes > send.pinned);
  assert(receive.rows == n && receive.pinned % SnapshotChunkPool::kChunkBytes == 0);
  try {
    pd::Reserve::For(b, receive.bytes, true, options);
    assert(false);
  } catch (const std::invalid_argument&) {
  }
  options.max_rows = 4096;
  assert(pd::Reserve::For(a, 256ULL << 20, false, options).rows == 4096);
  options.max_rows = n;
  {
    // A fenced decoder must refuse credit before the producer starts work.
    auto usb_rx = rx;
    usb_rx.streams = std::make_shared<pd::wire::HostStreams>(std::array<int, 4>{});
    auto usb = ListenForTest<pd::Receiver>(usb_rx, b, 4096, receive.bytes, receive.rows);
    const std::string first(64, 'a'), second(64, 'b');
    assert(usb->ReserveTicket(first, 4096, false));
    usb->Cancel(first);
    const auto held = usb->HeldBytes();
    usb_rx.streams->poisoned = true;
    try {
      usb->ReserveTicket(second, 4096, false);
      assert(false);
    } catch (const std::invalid_argument& error) {
      assert(std::string_view(error.what()) == "USB4 group fenced");
    }
    assert(usb->HeldBytes() == held);
  }
  auto receiver = ListenForTest<pd::Receiver>(rx, b, 4096, receive.bytes, receive.rows);
  cfg.port = rx.port;
  auto& listener = *receiver;
  for (int rows : {8192, 8320}) {
    a.g[0] += 1;  // Recurrent bytes must change even when every full KV block is identical.
    a.hist.resize(rows);
    std::iota(a.hist.begin(), a.hist.end(), 1);
    a.retained.Reset();
    assert(a.retained.Forward(rows, 0, rows).empty());
    request.ids = a.hist;

    ConversationResume r;
    r.length = rows;
    r.prompt_only = true;
    auto source = ConversationStateIO::Save(e, a, r, stk.data(), carry.data());
    request.pd_ticket = std::string(64, rows == 8192 ? 'a' : 'b');
    if (rows == 8192) {
      TestLayoutAndIdentityMismatch(listener, cfg, request, *source, ConversationStateIO::HeadBytes(a), logits);
    }
    request.pd_full_logits = true;
    assert(listener.ReserveTicket(request.pd_ticket, rows, false));
    if (rows == 8192) {
      // The receiver is ready for this ticket. Only the producer's policy
      // check should stop it, before it can consume the reservation.
      auto bad = request;
      bad.sampling.temperature = 0.7;
      try {
        pd::Publish(cfg, bad, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
        assert(false);
      } catch (const std::runtime_error& error) {
        assert(std::string_view(error.what()).starts_with("PD supports single-policy text only;"));
      }
    }
    pd::Publish(cfg, request, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
    auto refuse = [&] {
      try {
        listener.Claim(request);
        assert(false);
      } catch (const RecoverableOpenError&) {
      }
    };
    request.tenant[0] ^= 1;
    refuse();
    request.tenant[0] ^= 1;
    request.ids[0]++;
    refuse();
    request.ids[0]--;
    auto decoder = request;
    decoder.pd_full_logits = false;
    decoder.sampling.temperature = 0.7;
    decoder.sampling.seed = 42;
    decoder.sampling.presence_penalty = 1.5;
    pd::Check(decoder, false, true);
    auto out = listener.Claim(decoder);
    refuse();
    // Claim is strictly single-use, even if a client replays a signed transaction with the same ID.
    if (rows == 8192) {
      try {
        pd::Publish(cfg, request, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
        assert(false);
      } catch (const std::runtime_error&) {
      }
      refuse();
    }
    if (rows == 8320) {
      // Room for one pending ticket only. A rejected second transfer must not
      // invalidate or overwrite the first, and cannot create a claim.
      auto small_rx = rx, small_tx = cfg;
      auto small = ListenForTest<pd::Receiver>(small_rx, b, 4096, out->Charge(), receive.rows);
      small_tx.port = small_rx.port;
      const auto push = [&] {
        pd::Publish(small_tx, request, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
      };
      assert(small->ReserveTicket(request.pd_ticket, n, false));
      push();
      auto first = request;
      request.pd_ticket = std::string(64, 'e');
      assert(!small->ReserveTicket(request.pd_ticket, n, false));
      Reject(push);
      assert(!small->Claim(request));
      auto idle = small->Claim(first);
      assert(idle && idle->greedy == 48);
      assert(idle->expiry <= std::chrono::steady_clock::now() + std::chrono::seconds(60));
      assert(!small->ReserveTicket(request.pd_ticket, n, false));
      std::weak_ptr<pd::Ready> prior = idle;
      idle.reset();
      assert(small->ReserveTicket(request.pd_ticket, n, false));
      assert(prior.expired());  // the sole idle delta base yielded its bytes
      small->Cancel(request.pd_ticket);

      TestCommitOutOfMemory(rx, cfg, b, receive.bytes, request, *source, ConversationStateIO::HeadBytes(a), logits);

      // A claimed ticket is charged until the final reader leaves. The
      // receiver must not waste producer work when the next import cannot fit.
      auto credit_rx = rx, credit_tx = cfg;
      auto credit = ListenForTest<pd::Receiver>(credit_rx, b, 4096, 2 * out->Charge(), receive.rows);
      credit_tx.port = credit_rx.port;
      GeneratedReservations(*credit, n, out->Charge());
      auto publish = [&](char key) {
        auto r = request;
        r.pd_ticket.assign(64, key);
        assert(credit->ReserveTicket(r.pd_ticket, n, false));
        pd::Publish(credit_tx, r, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
        return r;
      };
      using namespace std::chrono_literals;
      auto expect_empty = [&] {
        const auto until = std::chrono::steady_clock::now() + 2s;
        while (credit->HeldBytes() && std::chrono::steady_clock::now() < until)
          std::this_thread::sleep_for(1ms);
        assert(credit->HeldBytes() == 0);
      };
      auto one = publish('1'), two = publish('2');
      const std::string third(64, '3');
      assert(!credit->ReserveTicket(third, n, false));
      auto held = credit->Claim(one, std::chrono::steady_clock::now() + 90s);
      assert(held && !credit->ReserveTicket(third, n, false));
      std::weak_ptr<pd::Ready> reader = held;
      held.reset();
      // The acknowledgement may precede destruction of the listener's
      // temporary delta reader. Its bytes must remain charged until then.
      const auto deadline = std::chrono::steady_clock::now() + 2s;
      while (credit->HeldBytes() > out->Charge() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
      assert(reader.expired());
      assert(credit->ReserveTicket(third, n, false));
      credit->Cancel(third);
      credit->Cancel(two.pd_ticket);
      assert(!credit->Claim(two));
      expect_empty();
      const std::string fourth(64, '4');
      const std::string fifth(64, '5');
      assert(credit->ReserveTicket(third, n, false));
      assert(credit->ReserveTicket(fourth, n, false));
      assert(!credit->ReserveTicket(fifth, n, false));
      credit->Cancel(third);
      credit->Cancel(fourth);
      // Exercise the same expiry sweep as the background timer.
      assert(credit->ReserveTicket(third, n, false));
      credit->Expire(std::chrono::steady_clock::now() + 11min);
      assert(credit->ReserveTicket(third, n, false));
      credit->Cancel(third);
      auto late = request;
      late.pd_ticket = third;
      auto deliver = [&] {
        pd::Publish(credit_tx, late, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
      };
      assert(credit->ReserveTicket(third, 1, false));
      Reject(deliver);  // a larger transfer cannot use the smaller reservation
      assert(!credit->Claim(late));
      expect_empty();  // Socket close can precede release of the refused ticket.
      assert(credit->ReserveTicket(third, n, false, std::chrono::steady_clock::now() - 11min));
      Reject(deliver);
      assert(!credit->Claim(late));
      expect_empty();  // Socket close can precede release of the refused ticket.
      // The mock's next pin happens after Prepare has transferred its
      // promise to the in-flight credit but before the receiver can commit.
      SnapshotChunkPool::Instance().SetPinnedLimit(0);
      std::atomic<bool> hit{false};
      std::function<void()> cancel = [&] {
        assert(credit->ReserveTicket(fourth, n, false));  // no double charge
        assert(!credit->ReserveTicket(fifth, n, false));
        credit->Cancel(fourth);
        credit->Cancel(third);
        hit.store(true);
      };
      assert(credit->ReserveTicket(third, n, false));
      before_pin.store(&cancel);
      Reject(deliver);
      assert(hit.load() && !credit->Claim(late));
      expect_empty();
      auto expired = publish('4');
      assert(!credit->Claim(expired, std::chrono::steady_clock::now() + 11min));
      expect_empty();
      assert(credit->ReserveTicket(third, n, false));
      auto next = publish('5');
      credit->Cancel(third);
      assert(credit->Claim(next));

      request.pd_ticket = std::string(64, 'c');
      assert(listener.ReserveTicket(request.pd_ticket, n, false));
      pd::Publish(cfg, request, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
      TestExpiredTicketLocalPrefill(listener, request);
      // Keep this admission independent of the immutable reader and base
      // already charged to the first listener.
      auto disk_rx = rx, disk_tx = cfg;
      auto disk = ListenForTest<pd::Receiver>(disk_rx, b, 4096, receive.bytes, receive.rows);
      disk_tx.port = disk_rx.port;
      request.pd_ticket.assign(64, 'e');
      assert(disk->ReserveTicket(request.pd_ticket, n, false));
      pd::Publish(disk_tx, request, *source, ConversationStateIO::HeadBytes(a), 4096, 48, logits);
      TestExpiredTicketDiskStage(*disk, request);
    }
    auto& target = *out->snapshot;
    assert(out->greedy == 48 && *out->logits == logits);
    assert(source->hist == target.hist);
    assert(source->retained.Fields() == target.retained.Fields());
    std::vector<StreamRange> all{{0, source->bytes.size()}};
    assert(DigestRanges(source->bytes, all) == DigestRanges(target.bytes, all));
    ConversationStateIO::Restore(e, b, target, stk.data(), carry.data());
    assert(a.hist == b.hist && a.retained.Fields() == b.retained.Fields());
    assert(a.g == b.g && a.h == b.h && a.p == b.p && a.ple == b.ple);
  }
  // Speculative prompt: the last verified trunk row stays in carry and
  // the draft starts at the exact mpos, even with a bounded warm-up.
  request.spec = 4;
  request.max_tokens = 64;
  Reject([&]{ pd::Check(request, options.mtp); });
  options.mtp = cfg.mtp = rx.mtp = true;
  pd::Check(request, options.mtp);
  Reject([&]{ pd::CheckPairs(4,256,n,256,true,true, true); });
  Reject([&]{ pd::CheckPairs(4,0,n,n,true,true, true); });
  Reject([&]{ pd::CheckPairs(4,0,n,1,true,false, true); });
  Reject([&]{ pd::CheckPairs(4,0,n,0,false,false, true); });
  Reject([&]{ pd::CheckPairs(0,0,n,0,true,false, true); });
  auto mtp = pd::Reserve::For(b, 256ULL << 20, true, options);
  assert(mtp.pinned>receive.pinned);
  auto spec_rx = ListenForTest<pd::Receiver>(rx, b, 4096, mtp.bytes, mtp.rows);
  cfg.port = rx.port;
  int ticket=0;
  for (int window : {1,256,0,0}) {
    request.mtp_prefix=window;
    if(window!=1 && !a.qc.contains(kLayers)){
      e.EnsureMtpCache(a,0);
      std::fill(a.k.begin(),a.k.end(),77);
      std::fill(a.v.begin(),a.v.end(),78);
      std::fill(a.raw.begin(),a.raw.end(),79);
      std::fill(a.pool.begin(),a.pool.end(),80);
    }
    request.pd_ticket=std::string(64, "cdef"[ticket++]);
    ConversationResume r;
    r.length=n;
    r.mpos=window ? window-1 : n-1;
    r.prompt_only=true;
    r.have_carry=true;
    auto source=ConversationStateIO::Save(e,a,r,stk.data(),carry.data());
    auto publish=[&]{pd::Publish(cfg,request,*source,ConversationStateIO::HeadBytes(a),4096,48,logits);};
    auto invalid = *source;
    invalid.resume.pending_tokens.push_back(1);
    Reject([&]{ pd::Publish(cfg,request,invalid,ConversationStateIO::HeadBytes(a),4096,48,logits); });
    assert(spec_rx->ReserveTicket(request.pd_ticket, n, true));
    publish();
    auto refuse=[&]{
      try {spec_rx->Claim(request);assert(false);} catch(const RecoverableOpenError&){}
    };
    request.spec=0;refuse();request.spec=4;
    request.mtp_prefix++;refuse();request.mtp_prefix--;
    request.max_tokens=1;refuse();request.max_tokens=64;
    auto out=spec_rx->Claim(request);
    assert(out->spec==4 && out->window==window && *out->logits==logits);
    std::vector<StreamRange> all{{0,source->bytes.size()}};
    assert(DigestRanges(source->bytes,all)==DigestRanges(out->snapshot->bytes,all));
    std::vector<float> dst_stk(stk.size()),dst_carry(carry.size());
    auto resumed=ConversationStateIO::Restore(e,b,*out->snapshot,dst_stk.data(),dst_carry.data());
    assert(resumed.mpos==r.mpos && resumed.have_carry && resumed.pending_tokens.empty());
    assert(stk==dst_stk && carry==dst_carry);
    if(r.mpos){
      assert(b.qc.contains(kLayers));
      assert(b.k[512*r.mpos-1]==77 && b.v[512*r.mpos-1]==78);
      assert(b.raw.back()==79 && b.pool[0]==80);
    }
  }
  TestCacheBaseLookup(e, a, b, rx, cfg, receive.bytes, receive.rows, stk, carry, logits);
  TestPagedPdBaseCache(e, a, b, rx, cfg, receive.bytes, receive.rows, stk, carry, logits);
  TestPagedKvScatterGatherAndRoundTrip(e, rx, cfg, stk, carry, logits);

  // Busy KV pool must not consume a single-use PD ticket before admission.
  {
    struct StubSlab final : crucible::QsaKvSlabBackend {
      void ConfigureDynamic(uint32_t, uint32_t, uint32_t, int) override {}
      bool TryAllocateKvSegment(uint32_t) override { return true; }
      void FreeKvSegment(uint32_t) override {}
      void BindSlotPages(int, std::span<const int32_t>, bool) override {}
      void CopyPageRows(int32_t, int, int32_t, int, int) override {}
      void CopyFromOverflow(int32_t, int, int) override {}
      void ExtractKvPage(int32_t, uint8_t*) override {}
      void RestoreKvPage(int32_t, const uint8_t*) override {}
      bool SaveRecurrentCheckpoint(int, uint8_t*) override { return false; }
      void RestoreRecurrentCheckpoint(int, const uint8_t*) override {}
      void Synchronize() override {}
    } stub_slab;

    MockEngine mock_engine;
    mock_engine.context = 256;
    crucible::QsaKvPoolOptions pool_opts;
    pool_opts.max_slots = 2;
    pool_opts.pages_per_segment = 2;
    pool_opts.min_segments = 1;
    pool_opts.max_segments = 1;
    pool_opts.page_payload_bytes = 256;
    pool_opts.recurrent_checkpoint_bytes = 64;
    pool_opts.cache_budget_bytes = 1024;
    crucible::QsaUnifiedKvController kv_ctrl(stub_slab, pool_opts);

    crucible::BatchSession<MockEngine> session(mock_engine, /*streams=*/2, /*cache_budget=*/0);
    session.SetUnifiedKvPool(&kv_ctrl);

    const size_t pd_tokens = 65;  // 2 pages = full 1-segment pool
    ServeRequest pd_req;
    pd_req.ids.assign(pd_tokens, 1);
    pd_req.max_tokens = 4;
    pd_req.spec = 0;
    pd_req.cache_control = "auto";
    pd_req.pd_ticket = std::string(64, 'd');

    e.sequences_.push_back(std::make_unique<SequenceState>(4096));
    auto& busy_seq = *e.sequences_.back();
    busy_seq.hist.assign(pd_req.ids.begin(), pd_req.ids.end());
    busy_seq.retained.Reset();
    assert(busy_seq.retained.Forward(pd_tokens, 0, pd_tokens).empty());
    ConversationResume pd_r;
    pd_r.length = pd_tokens;
    pd_r.mpos = 0;
    pd_r.prompt_only = true;
    pd_r.have_carry = false;
    auto pd_src = ConversationStateIO::Save(e, busy_seq, pd_r, stk.data(), carry.data());

    pd::Config busy_rx = rx;
    pd::Config busy_cfg = cfg;
    busy_rx.mtp = busy_cfg.mtp = false;
    auto busy_receiver = ListenForTest<pd::Receiver>(busy_rx, busy_seq, 4096, receive.bytes, receive.rows);
    busy_cfg.port = busy_rx.port;
    assert(busy_receiver->ReserveTicket(pd_req.pd_ticket, pd_tokens, false));
    pd::Publish(busy_cfg, pd_req, *pd_src, ConversationStateIO::HeadBytes(busy_seq), 4096, 48, logits);

    bool restore_called = false;
    crucible::BatchCacheHooks hooks;
    hooks.pd_claim = [&](const ServeRequest& req) -> crucible::BatchCacheHooks::PdRestore {
      auto handoff = busy_receiver->Claim(req);
      if (!handoff) return {};
      return [&, handoff](const ServeRequest&) -> BatchRestore {
        restore_called = true;
        BatchRestore out;
        out.tokens = handoff->snapshot->resume.length;
        auto po = std::make_shared<PromptOutputs>();
        po->greedy = handoff->greedy;
        po->logits = handoff->logits;
        out.pd_outputs = std::move(po);
        return out;
      };
    };
    session.SetCacheHooks(std::move(hooks));

    // Occupy all 2 pages in the pool with an active request.
    ServeRequest blocker;
    blocker.ids.assign(pd_tokens, 2);
    blocker.max_tokens = 4;
    blocker.spec = 0;
    blocker.cache_control = "bypass";
    session.Open(1, blocker);

    // Opening the PD request while the pool is full must fail with kv_pool_busy without claiming the ticket.
    bool got_busy = false;
    try {
      session.Open(2, pd_req);
    } catch (const RecoverableOpenError& err) {
      got_busy = std::string_view(err.what()).starts_with("kv_pool_busy:");
    }
    assert(got_busy);
    assert(!restore_called);

    // Free the blocker's pages and retry with the exact same PD ticket.
    session.Close(1);
    session.Open(3, pd_req);
    assert(restore_called);
    session.Close(3);
  }
  TestPdMtpWarmupExceedsSlotRowsRecoverable();
  std::puts("PASS native loopback, updated recurrence, rejected tenant, prompt, duplicate claims, cache base lookup, paged KV round-trip, and busy-pool PD retry");
}
