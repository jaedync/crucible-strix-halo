// Live GPU verification driver for Mistral 5 Nano Phase 2B Unified Dynamic Paged KV Pool:
// 1. C=1..16 concurrent soak with bitwise parity vs single-stream scalar reference.
// 2. Prefix-cache eviction + bounded async SSD spill (--state-dir) + SHA-256 reload parity +
//    spill-saturation O(1) drop (thermal >= 73 C and daily write cap).
// 3. Strict FIFO admission queue under a constrained pool budget.
// 4. Single-stream decode throughput (T=1 spec=3 and T=0 spec=5).
#include "../../engine/ffi/backend.h"
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/runtime/sha256.h"
#include "kld_heldout.h"
#include "kld_long.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using namespace crucible::ffi;
using namespace crucible::nemochonk;
using Clock = std::chrono::steady_clock;

#define REQUIRE(cond, msg)                                                           \
  do {                                                                               \
    if (!(cond)) throw std::runtime_error(std::string("unified_kv_gpu: ") + (msg));  \
  } while (false)

struct RunOut {
  std::vector<int> tokens;
  std::vector<float> logits;
  double decode_s = 0.0;
  int64_t draft_accepted = 0;
  int64_t draft_proposed = 0;
};

std::vector<int> MakePrompt(int len, int seed_offset = 0) {
  std::vector<int> ids;
  ids.reserve(size_t(len));
  ids.push_back(1);
  ids.push_back(17);
  for (int i = 2; i < len - 2; ++i) {
    ids.push_back(1000 + ((i + seed_offset) * 719) % 13000);
  }
  ids.push_back(18);
  ids.push_back(4);
  return ids;
}

RunOut RunSingle(EngineBackend& engine, SessionBackend& session, uint64_t id, const OpenRequest& r,
                 bool record_logits = true) {
  RunOut out;
  const int vocab = engine.Info().vocab;
  auto open = session.Open(id, r);
  REQUIRE(open.size() == 1 && open[0].kind == CRUCIBLE_EVENT_OPENED, "open failed");
  const auto t0 = Clock::now();
  bool done = false;
  while (!done) {
    const bool prefill = out.tokens.empty();
    auto events = prefill ? session.PrefillBatch({id}) : (r.spec ? session.SpecStep(id) : session.Step({id}));
    if (events.empty()) continue;
    const size_t first = out.tokens.size();
    for (const auto& e : events) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) out.tokens.push_back(e.token);
      else if (e.kind == CRUCIBLE_EVENT_DONE) {
        done = true;
        out.decode_s = e.decode_seconds;
        out.draft_accepted = e.draft_accepted;
        out.draft_proposed = e.draft_proposed;
      } else if (e.kind == CRUCIBLE_EVENT_ERROR) {
        throw std::runtime_error("unexpected error event: " + e.message);
      }
    }
    const int rows = int(out.tokens.size() - first);
    if (record_logits && rows > 0) {
      out.logits.resize(out.tokens.size() * size_t(vocab));
      engine.CopyLogits(0, rows, out.logits.data() + first * size_t(vocab));
    }
  }
  (void)t0;
  return out;
}

// Reopening the committed prefix must reproduce its last prediction from the
// saved hidden row. Check both a full page and a partial tail past 512 rows.
void TestReplyReuse(const char* ckpt) {
  auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
  SessionConfig sc;
  sc.slots = 2;
  auto session = engine->CreateSession(sc);
  for (int n : {128, 135}) {
    OpenRequest r;
    r.ids = MakePrompt(n, n);
    r.max_tokens = 641;
    r.default_stop = false;
    r.spec = 3;
    const auto reply = RunSingle(*engine, *session, 1, r, false);
    REQUIRE(reply.tokens.size() == size_t(r.max_tokens), "short reply");
    r.ids.insert(r.ids.end(), reply.tokens.begin(), reply.tokens.end() - 1);
    r.max_tokens = 1;
    const auto opened = session->Open(2, r);
    REQUIRE(opened.at(0).cached_tokens == r.ids.size(), "truncated reply checkpoint");
    const auto events = session->PrefillBatch({2});
    REQUIRE(events.at(0).kind == CRUCIBLE_EVENT_TOKEN && events[0].token == reply.tokens.back(),
            "wrong prediction from restored reply");
  }
  std::puts("PASS full and partial reply checkpoints");
}

OpenRequest PrimeRequest(std::vector<int> ids, int top_k = 14) {
  OpenRequest r;
  r.ids = std::move(ids);
  r.max_tokens = 1;
  r.default_stop = false;
  r.phases.in_thinking = true;
  r.phases.think_end_id = kThinkEnd;
  r.phases.think_moe_top_k = top_k;
  return r;
}

// Open to first token, with its logits.
std::vector<float> FirstToken(EngineBackend& engine, SessionBackend& session, const OpenRequest& r, size_t& cached,
                              double& ttft) {
  const auto start = Clock::now();
  cached = session.Open(1, r).at(0).cached_tokens;
  while (session.PrefillBatch({1}).empty()) {}
  ttft = std::chrono::duration<double>(Clock::now() - start).count();
  std::vector<float> row(size_t(engine.Info().vocab));
  engine.CopyLogits(0, 1, row.data());
  return row;
}

double FirstTokenKl(const std::vector<float>& p, const std::vector<float>& q) {
  return nano_kld::Compare(p, q, nano_kld::Top(p)[0]).kl;
}

// A follow-up on another route restores only the native prompt and reads the reply again. The routed path
// did the same before it could reuse a reply, so one process times both paths on the same tokens.
void BenchRoutedReply(const char* ckpt) {
  constexpr size_t kPrompt = 35000, kReply = 1000;
  auto engine = LoadEngineBackend({ckpt, 40960, 16, -1});
  SessionConfig sc;
  sc.slots = 2;
  sc.cache_mib = 2048;
  auto session = engine->CreateSession(sc);
  for (int rep = 0; rep < 3; ++rep) {
    auto r = PrimeRequest(MakePrompt(int(kPrompt), 31 * rep));
    r.max_tokens = int(kReply);
    r.spec = 3;
    const auto reply = RunSingle(*engine, *session, 1, r, false);
    r.ids.insert(r.ids.end(), reply.tokens.begin(), reply.tokens.end());
    const std::vector<int> user{2, 3, 14603, 1460, 1032, 1050, 1063, 1010, 48118, 8645, 36156, 1044, 3513, 1327,
                                51946, 39634, 1413, 10401, 4, 34};
    r.ids.insert(r.ids.end(), user.begin(), user.end());
    r.max_tokens = 1;
    auto native = r;
    native.phases = {};
    const size_t shared = session->Open(2, native).at(0).cached_tokens;
    session->Close(2);
    REQUIRE(shared == kPrompt, "a native request must stop at the native prompt");
    size_t cached = 0;
    double reuse_s = 0, replay_s = 0;
    const auto reuse = FirstToken(*engine, *session, r, cached, reuse_s);
    REQUIRE(cached == kPrompt + kReply - 1, "the routed reply was not reused");
    r.phases.think_moe_top_k = 13;
    const auto replay = FirstToken(*engine, *session, r, cached, replay_s);
    REQUIRE(cached == kPrompt, "another route must stop at the native prompt");
    std::printf("routed-reply rep=%d prompt=%zu reply=%zu follow=%zu reuse_ttft_ms=%.1f reread_ttft_ms=%.1f kl=%.6f\n",
                rep, kPrompt, kReply, user.size(), 1e3 * reuse_s, 1e3 * replay_s, FirstTokenKl(replay, reuse));
    std::fflush(stdout);
  }
  std::puts("PASS routed reply reuse and isolation at 35K");
}

// Compare a reused and a cold follow-up with exact arithmetic over several turns. Fast numerics write the
// transcripts and the two logit rows of each probe. A CRUCIBLE_EXACT=1 process reads them and scores both.
constexpr int kReplyChats = 4, kReplyTurns = 3, kReplyProbes = kReplyChats * kReplyTurns * kReplyChats;
struct ReplyProbe {
  int turn = 0, start = 0, end = 0;  // [start, end) is the reasoning of the first reply
  std::vector<int> ids;
  std::vector<float> reuse, cold;
};

void WriteReplyProbes(const char* ckpt, const char* path) {
  auto engine = LoadEngineBackend({ckpt, 16384, 16, -1});
  SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 2048;
  auto session = engine->CreateSession(sc);
  std::ofstream out(path, std::ios::binary);
  const std::array<std::vector<int>, kReplyChats> texts{
      std::vector<int>(std::begin(heldout::code), std::end(heldout::code)),
      std::vector<int>(std::begin(heldout::prose), std::end(heldout::prose)),
      std::vector<int>(std::begin(heldout::json), std::end(heldout::json)),
      std::vector<int>(std::begin(heldout::math), std::end(heldout::math))};
  constexpr int kUserStart = 13;  // [INST] follows the model settings.
  for (size_t chat = 0; chat < texts.size(); ++chat) {
    auto ids = texts[chat];
    ids.push_back(kThinkStart);
    int start = 0, end = 0;
    for (int turn = 0; turn <= kReplyTurns; ++turn) {
      auto r = PrimeRequest(ids);
      r.max_tokens = 700;
      r.default_stop = true;
      r.temperature = 0.7f;
      r.seed = 100 * chat + turn;
      r.spec = 3;
      const auto reply = RunSingle(*engine, *session, 1, r, false).tokens;
      if (turn == 0) {
        start = int(ids.size());
        end = start + int(std::find(reply.begin(), reply.end(), kThinkEnd) - reply.begin());
      }
      const size_t committed = ids.size() + reply.size() - 1;
      ids.insert(ids.end(), reply.begin(), reply.end());
      if (ids.back() != kEos) ids.push_back(kEos);
      if (turn == kReplyTurns) break;
      for (const auto& text : texts) {
        ReplyProbe p{turn + 1, start, end, ids, {}, {}};
        p.ids.insert(p.ids.end(), text.begin() + kUserStart, text.end());
        p.ids.push_back(kThinkStart);
        auto probe = PrimeRequest(p.ids);
        size_t cached = 0;
        double seconds = 0;
        p.reuse = FirstToken(*engine, *session, probe, cached, seconds);
        REQUIRE(cached == committed, "a later turn did not reuse the reply");
        probe.cache_control = "bypass";
        p.cold = FirstToken(*engine, *session, probe, cached, seconds);
        const std::array<int, 4> head{p.turn, p.start, p.end, int(p.ids.size())};
        out.write(reinterpret_cast<const char*>(head.data()), sizeof(head));
        out.write(reinterpret_cast<const char*>(p.ids.data()), std::streamsize(p.ids.size() * sizeof(int)));
        for (const auto* row : {&p.reuse, &p.cold})
          out.write(reinterpret_cast<const char*>(row->data()), std::streamsize(row->size() * sizeof(float)));
      }
      const auto& next = texts[(chat + size_t(turn) + 1) % texts.size()];
      ids.insert(ids.end(), next.begin() + kUserStart, next.end());
      ids.push_back(kThinkStart);
    }
    std::printf("chat=%zu tokens=%zu first_reasoning=%d\n", chat, ids.size(), end - start);
    std::fflush(stdout);
  }
  REQUIRE(out.good(), "cannot write the probes");
}

void ScoreReplyProbes(const char* ckpt, const char* path, int first) {
  auto engine = LoadEngineBackend({ckpt, 16384, 16, -1});
  SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 2048;
  auto session = engine->CreateSession(sc);
  std::ifstream in(path, std::ios::binary);
  REQUIRE(in.is_open(), "cannot open the probe file");
  const size_t vocab = size_t(engine->Info().vocab);
  // One line for each probe, so a run that a GPU lease cuts short can continue at the next probe.
  const auto score = [&](const char* history, int index, const ReplyProbe& p, const OpenRequest& r) {
    size_t cached = 0;
    double seconds = 0;
    const auto exact = FirstToken(*engine, *session, r, cached, seconds);
    const int top = nano_kld::Top(exact)[0];
    std::printf("probe=%d turn=%d history=%s cold_kl=%.6f cold_top1=%d reuse_kl=%.6f reuse_top1=%d seconds=%.1f\n", index,
                p.turn, history, nano_kld::Compare(exact, p.cold, top).kl, int(nano_kld::Top(p.cold)[0] == top),
                nano_kld::Compare(exact, p.reuse, top).kl, int(nano_kld::Top(p.reuse)[0] == top), seconds);
    std::fflush(stdout);
  };
  int index = 0;
  for (std::array<int, 4> head; in.read(reinterpret_cast<char*>(head.data()), sizeof(head)); ++index) {
    ReplyProbe p{head[0], head[1], head[2], std::vector<int>(size_t(head[3])), std::vector<float>(vocab),
                 std::vector<float>(vocab)};
    in.read(reinterpret_cast<char*>(p.ids.data()), std::streamsize(p.ids.size() * sizeof(int)));
    for (auto* row : {&p.reuse, &p.cold}) in.read(reinterpret_cast<char*>(row->data()), std::streamsize(vocab * sizeof(float)));
    REQUIRE(in.good(), "short probe file");
    if (index < first) continue;
    // Native history is what a cold request reads. Routed history is what the model wrote.
    auto r = PrimeRequest(p.ids);
    score("native", index, p, r);
    if (p.turn > 1) continue;  // One request can replay one reasoning span.
    r.phases.in_thinking = false;
    r.phases.think_moe_start = p.start;
    r.phases.think_moe_end = p.end;
    score("routed", index, p, r);
  }
  REQUIRE(in.eof() && in.gcount() == 0 && index == kReplyProbes, "short probe file");
  REQUIRE(first >= 0 && first < index, "no probe to score");
  std::printf("PASS scored probes %d to %d\n", first, index - 1);
}

void TestConcurrencyC16AndParity(const char* ckpt) {
  std::printf("[1/4] Testing C=1..16 concurrency soak and bitwise parity...\n");
  std::fflush(stdout);
  auto prompt = MakePrompt(132, 0);  // > 2 full pages + partial tail (tests page boundary crossing!)

  // Scalar reference (C=1, spec=0, T=0 and T=0.7).
  RunOut ref_greedy, ref_sampled;
  {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 256;
    sc.kv_pool_pages = 32;
    auto session = engine->CreateSession(sc);
    OpenRequest r;
    r.ids = prompt;
    r.max_tokens = 24;
    r.default_stop = false;
    r.spec = 0;
    r.seed = 1257;
    ref_greedy = RunSingle(*engine, *session, 1, r, true);
    r.temperature = 0.7;
    r.min_p = 0.005;
    r.cache_control = "bypass";
    ref_sampled = RunSingle(*engine, *session, 2, r, true);
  }

  // C=16 concurrent batch sharing the unified paged KV pool!
  {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    SessionConfig sc;
    sc.slots = 16;
    sc.cache_mib = 512;
    sc.kv_pool_pages = 128;  // Shared dynamically across all 16 concurrent sessions!
    auto session = engine->CreateSession(sc);
    const int vocab = engine->Info().vocab;

    std::array<std::vector<int>, 16> got_tokens;
    std::array<bool, 16> done{};
    std::vector<uint64_t> active;
    for (int i = 0; i < 16; ++i) {
      OpenRequest r;
      r.ids = prompt;
      r.max_tokens = 12 + (i % 8);
      r.default_stop = false;
      r.spec = 0;
      r.seed = 1257;
      if (i % 2 == 1) {
        r.temperature = 0.7;
        r.min_p = 0.005;
      }
      auto ev = session->Open(uint64_t(i + 1), r);
      REQUIRE(ev.size() == 1 && ev[0].kind == CRUCIBLE_EVENT_OPENED, "C=16 open failed");
      active.push_back(uint64_t(i + 1));
    }

    // Prefill all 16 streams.
    for (uint64_t id : active) {
      auto ev = session->PrefillBatch({id});
      for (const auto& e : ev) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) got_tokens[e.request_id - 1].push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) done[e.request_id - 1] = true;
      }
    }

    // Step all 16 concurrently in rotated order until every stream completes!
    std::vector<float> logit_row(static_cast<size_t>(vocab));
    for (int step = 0; !active.empty() && step < 40; ++step) {
      std::rotate(active.begin(), active.begin() + 1, active.end());
      std::array<size_t, 16> before{};
      for (uint64_t id : active) before[id - 1] = got_tokens[id - 1].size();
      auto ev = session->Step(active);
      for (const auto& e : ev) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) got_tokens[e.request_id - 1].push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) done[e.request_id - 1] = true;
      }
      int offset = 0;
      for (uint64_t id : active) {
        const size_t idx = id - 1;
        const auto& ref = (idx % 2 == 1) ? ref_sampled : ref_greedy;
        for (size_t t = before[idx]; t < got_tokens[idx].size(); ++t) {
          REQUIRE(got_tokens[idx][t] == ref.tokens[t], "C=16 token mismatch vs C=1");
          engine->CopyLogits(offset++, 1, logit_row.data());
          REQUIRE(std::memcmp(logit_row.data(), ref.logits.data() + t * size_t(vocab),
                              size_t(vocab) * sizeof(float)) == 0,
                  "C=16 bitwise logit mismatch vs C=1");
        }
      }
      std::erase_if(active, [&](uint64_t id) { return done[id - 1]; });
    }
    for (int i = 0; i < 16; ++i) {
      REQUIRE(done[i] && got_tokens[i].size() == size_t(12 + (i % 8)), "C=16 incomplete sequence");
    }
    auto* ns = dynamic_cast<NemoSession*>(session.get());
    REQUIRE(ns && ns->PagePool(), "expected paged NemoSession");
    ns->PagePool()->CheckInvariants();
    std::printf("PASS C=16 concurrency soak: 16/16 streams bitwise-exact vs C=1 (free=%u cold=%u)\n",
                ns->PagePool()->Counts().free_pages, ns->PagePool()->Counts().cold_cached_pages);
    std::fflush(stdout);
  }
}

void TestSpillReloadThermalDropAndFifo(const char* ckpt) {
  std::printf("[2/4] Testing SSD spill + SHA-256 reload parity + thermal drop + FIFO queue...\n");
  std::fflush(stdout);
  const std::string spill_dir = "/tmp/crucible-nemochonk-gpu-spill-" + std::to_string(::getpid());
  std::filesystem::remove_all(spill_dir);

  try {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    SessionConfig sc;
    sc.slots = 4;
    sc.cache_mib = 512;
    sc.kv_pool_pages = 8;  // Constrained 8-page pool (512 tokens total across all sequences!)
    sc.state_dir = spill_dir;
    sc.state_disk_gib = 1;
    sc.state_disk_write_gib_per_day = 10;
    sc.state_disk_max_temp_c = 73;
    auto session = engine->CreateSession(sc);
    auto* ns = dynamic_cast<NemoSession*>(session.get());
    REQUIRE(ns && ns->PagePool() && ns->SpillStore(), "expected paged session with spill store");

    // 1. Prefill a 128-token (exact 2 full pages) prompt -> generates cold reference.
    auto prompt128 = MakePrompt(128, 7);
    OpenRequest r;
    r.ids = prompt128;
    r.max_tokens = 8;
    r.default_stop = false;
    r.spec = 0;
    auto cold = RunSingle(*engine, *session, 1, r, true);
    REQUIRE(ns->PagePool()->Counts().cold_cached_pages == 2, "expected 2 cold pages after turn 1");

    // 2. Spill both cold pages asynchronously to SSD (temp=45 C < 73 C) and flush.
    ns->SetNvmeTempOverrideForTest(45.0);
    const size_t n_spilled = ns->SpillColdPages(2);
    REQUIRE(n_spilled == 2, "expected 2 pages spilled");
    ns->FlushSpills();
    REQUIRE(ns->PagePool()->Counts().cold_cached_pages == 0, "expected 0 cold pages after spill");
    REQUIRE(ns->PagePool()->Counts().free_pages == 8, "expected all 8 pages free after spill");
    REQUIRE(ns->SpillStore()->DiskFileCount() >= 2, "expected spilled page files on disk");

    // 3. Reopen exact same 128-token prompt -> reloads from SSD with SHA-256 verification and
    //    must match cold logits BIT-FOR-BIT!
    auto open_reload = session->Open(2, r);
    REQUIRE(open_reload[0].cached_tokens == 128, "expected 128-token SSD reload hit");
    session->Close(2);
    auto reloaded = RunSingle(*engine, *session, 3, r, true);
    REQUIRE(reloaded.tokens == cold.tokens &&
            std::memcmp(reloaded.logits.data(), cold.logits.data(), cold.logits.size() * sizeof(float)) == 0,
            "SSD reloaded prefix bitwise mismatch vs cold!");

    // 4. Thermal saturation (>= 73.0 C) drops cold pages directly to Free in O(1) without SSD writes!
    ns->SetNvmeTempOverrideForTest(74.0);
    const uint64_t writes_before = ns->PagePool()->GetSpillBudget().Stats().completed;
    REQUIRE(ns->SpillColdPages(2) == 2, "expected 2 pages evicted under thermal cap");
    REQUIRE(ns->PagePool()->Counts().free_pages == 8, "expected all 8 pages free after O(1) drop");
    REQUIRE(ns->PagePool()->Counts().spilling_pages == 0, "expected 0 spilling pages under thermal cap");
    REQUIRE(ns->PagePool()->GetSpillBudget().Stats().completed == writes_before, "unexpected write under thermal cap");
    REQUIRE(ns->PagePool()->GetSpillBudget().Stats().drop_thermal >= 2, "expected DropThermal count");
    ns->SetNvmeTempOverrideForTest(std::nullopt);

    // 5. Strict FIFO admission queue under constrained 8-page pool:
    //    Seq 10 takes 5 pages (320 tokens); Seq 11 needs 5 pages -> queues; Seq 12 (1 page) MUST stay behind Seq 11!
    OpenRequest req5;
    req5.ids = MakePrompt(320, 100);
    req5.max_tokens = 2;
    req5.default_stop = false;
    req5.cache_control = "bypass";
    OpenRequest req5b = req5;
    req5b.ids = MakePrompt(320, 150);
    OpenRequest req1 = req5;
    req1.ids = MakePrompt(64, 200);

    REQUIRE(ns->SubmitFifo(10, req5).status == crucible::AdmitStatus::Admitted, "seq 10 must admit");
    REQUIRE(ns->SubmitFifo(11, req5b).status == crucible::AdmitStatus::Queued, "seq 11 must queue");
    REQUIRE(ns->SubmitFifo(12, req1).status == crucible::AdmitStatus::Queued, "seq 12 must not jump FIFO head");
    REQUIRE(ns->AdmissionController()->QueueSize() == 2, "expected queue size 2");
    bool got_busy = false;
    try {
      session->Open(13, req1);
    } catch (const Failure& e) {
      got_busy = (e.Status() == CRUCIBLE_E_REFUSED && std::string_view(e.what()).starts_with("kv_pool_busy:"));
    }
    REQUIRE(got_busy, "expected recoverable kv_pool_busy while FIFO head waits");
    auto w1 = ns->AdmissionController()->CompleteSequence(10, crucible::PoolClock{10.0, 1, 45.0});
    REQUIRE(w1.size() == 2 && w1[0] == 11 && w1[1] == 12,
            "expected seq 11 then seq 12 admitted in strict FIFO order");
    ns->AdmissionController()->CompleteSequence(11, crucible::PoolClock{11.0, 1, 45.0});
    ns->AdmissionController()->CompleteSequence(12, crucible::PoolClock{12.0, 1, 45.0});
    ns->AdmissionController()->CheckInvariants();

    std::printf("PASS SSD spill + SHA-256 reload bitwise parity + thermal O(1) drop + strict FIFO admission\n");
    std::fflush(stdout);
  } catch (...) {
    std::filesystem::remove_all(spill_dir);
    throw;
  }
  std::filesystem::remove_all(spill_dir);
}

void BenchSingleStream(const char* ckpt) {
  std::printf("[3/4] Measuring single-stream paged decode speed (T=1 spec=3 and T=0 spec=5)...\n");
  std::fflush(stdout);
  auto engine = LoadEngineBackend({ckpt, 16384, 16, -1});
  SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 512;
  sc.fit = true;  // Dynamic UMA sizing!
  auto session = engine->CreateSession(sc);
  auto* ns = dynamic_cast<NemoSession*>(session.get());
  REQUIRE(ns && ns->PagePool(), "expected paged session");
  std::printf("Dynamic UMA pool unlocked: %u pages (%.2f GiB, %llu token-positions)\n",
              ns->PagePool()->TotalPages(),
              double(uint64_t(ns->PagePool()->TotalPages()) * crucible::kNemoPageBudgetBytes) / double(1ULL << 30),
              static_cast<unsigned long long>(uint64_t(ns->PagePool()->TotalPages()) * 64ULL));

  // Warmup + timed run for orig_prose-style prompt (T=1 spec=3 and T=0 spec=5, 192 tokens).
  const std::vector<int> prose = {
      1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3,
      14603, 1460, 1032, 1050, 1043, 1050, 1063, 110870, 1724, 3827, 1327, 3824, 1046, 4};
  for (auto [label, temp, min_p, spec] : {
           std::tuple{"T=1 spec=3", 1.0, 0.005, 3},
           std::tuple{"T=0 spec=5", 0.0, 0.0, 5},
       }) {
    OpenRequest r;
    r.ids = prose;
    r.max_tokens = 192;
    r.default_stop = false;
    r.spec = spec;
    r.temperature = temp;
    r.min_p = min_p;
    r.seed = 42;
    r.cache_control = "bypass";
    // Warmup
    RunSingle(*engine, *session, 100 + uint64_t(spec), r, false);
    // Timed
    auto res = RunSingle(*engine, *session, 200 + uint64_t(spec), r, false);
    const int gen = int(res.tokens.size()) - 1;
    const double tps = res.decode_s > 0 ? double(gen) / res.decode_s : 0.0;
    std::printf("BENCH %s: decode_tokens=%d decode_s=%.4f tps=%.2f accepted=%lld/%lld\n",
                label, gen, res.decode_s, tps,
                static_cast<long long>(res.draft_accepted), static_cast<long long>(res.draft_proposed));
    std::fflush(stdout);
  }
}

void TestAblationMixedBatchAndTenantIsolation(const char* ckpt, const char* ablate_path) {
  std::printf("[4/5] Running live GPU abliteration mixed-batch parity & prefix-cache tenant isolation...\n");
  std::fflush(stdout);
  setenv("CRUCIBLE_ABLATE", ablate_path, 1);
  setenv("CRUCIBLE_ABLATE_MODE", "request", 1);
  auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
  REQUIRE(engine->Info().ablate_request, "expected ablate_request=true");
  SessionConfig sc;
  sc.slots = 2;
  sc.cache_mib = 256;
  sc.kv_pool_pages = 32;
  auto session = engine->CreateSession(sc);

  const int vocab = engine->Info().vocab;
  OpenRequest stock_req;
  stock_req.ids = MakePrompt(136, 700);
  stock_req.max_tokens = 8;
  stock_req.default_stop = false;
  stock_req.spec = 0;
  stock_req.temperature = 0.0;
  stock_req.cache_control = "auto";
  stock_req.cache_prefix_tokens = 128;
  stock_req.ablate = false;

  OpenRequest ablated_req = stock_req;
  ablated_req.ablate = true;

  // 1. Solo stock request populates stock tenant prefix cache.
  const auto stock_solo = RunSingle(*engine, *session, 1, stock_req, true);

  // 2. Solo ablated request on IDENTICAL tokens must NOT hit stock tenant prefix cache!
  auto open_ab = session->Open(2, ablated_req);
  REQUIRE(open_ab[0].cached_tokens == 0, "ablated tenant leaked stock prefix-cache pages!");
  session->Close(2);
  const auto ablated_solo = RunSingle(*engine, *session, 3, ablated_req, true);
  REQUIRE(std::memcmp(stock_solo.logits.data(), ablated_solo.logits.data(),
                      stock_solo.logits.size() * sizeof(float)) != 0,
          "expected ablated logits to differ from stock logits");

  // 3. Mixed batch (slot 0 stock + slot 1 ablated) concurrently in the same unified KV pool.
  // Both hit their respective tenant's full 136-token cached prefix and match solo bit-for-bit!
  OpenRequest stock_mix = stock_req;
  OpenRequest ablated_mix = ablated_req;
  auto e_s = session->Open(10, stock_mix);
  auto e_a = session->Open(11, ablated_mix);
  REQUIRE(e_s[0].cached_tokens == 136, "stock mixed request expected 136 cached tokens");
  REQUIRE(e_a[0].cached_tokens == 136, "ablated mixed request expected 136 cached tokens");
  for (uint64_t id : {uint64_t(10), uint64_t(11)}) {
    auto ev = session->Prefill(id, {}, 0, {});
    const auto& ref = (id == 10) ? stock_solo : ablated_solo;
    std::vector<float> row(static_cast<size_t>(vocab));
    engine->CopyLogits(0, 1, row.data());
    REQUIRE(std::memcmp(row.data(), ref.logits.data(), static_cast<size_t>(vocab) * sizeof(float)) == 0,
            "mixed-batch prefill logits mismatch vs solo");
    for (const auto& e : ev) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) REQUIRE(e.token == ref.tokens[0], "mixed-batch prefill token mismatch");
    }
  }
  std::vector<int> s_toks = {stock_solo.tokens[0]}, a_toks = {ablated_solo.tokens[0]};
  std::vector<float> row(static_cast<size_t>(vocab));
  int done_count = 0;
  for (int step = 1; step < 8; ++step) {
    auto ev = session->Step({10, 11});
    int off = 0;
    for (const auto& e : ev) {
      if (e.kind == CRUCIBLE_EVENT_DONE) {
        ++done_count;
        continue;
      }
      if (e.kind != CRUCIBLE_EVENT_TOKEN) continue;
      const auto& ref = (e.request_id == 10) ? stock_solo : ablated_solo;
      auto& out = (e.request_id == 10) ? s_toks : a_toks;
      engine->CopyLogits(off++, 1, row.data());
      REQUIRE(std::memcmp(row.data(), ref.logits.data() + size_t(step) * size_t(vocab),
                          static_cast<size_t>(vocab) * sizeof(float)) == 0,
              "mixed-batch decode logits mismatch vs solo");
      REQUIRE(e.token == ref.tokens[size_t(step)], "mixed-batch decode token mismatch");
      out.push_back(e.token);
    }
  }
  REQUIRE(done_count == 2, "expected both mixed-batch requests to finish cleanly");
  unsetenv("CRUCIBLE_ABLATE");
  unsetenv("CRUCIBLE_ABLATE_MODE");
  std::printf("PASS ablate mixed-batch bitwise parity + tenant prefix-cache isolation (stock vs ablated)\n");
  std::fflush(stdout);
}

void TestPhase2CDynamicSegmentsLifoAndCeiling(const char* ckpt) {
  std::printf("[5/6] Testing Phase 2C dynamic GPU segment expand/shrink + relocation parity, LIFO pause/resume, and length ceiling...\n");
  std::fflush(stdout);

  const auto promptA = MakePrompt(132, 11);  // 3 pages
  const auto promptB = MakePrompt(132, 73);  // 3 pages (distinct)
  const auto promptL1 = MakePrompt(127, 211);  // 2 pages, crosses to page 3 on step 2
  const auto promptL2 = MakePrompt(127, 307);  // 2 pages, distinct

  // Scalar C=1 reference runs for promptB (16 tokens) and promptL2 (8 tokens).
  RunOut refB, refL2;
  {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 256;
    sc.kv_pool_pages = 32;
    auto session = engine->CreateSession(sc);
    OpenRequest rb;
    rb.ids = promptB;
    rb.max_tokens = 16;
    rb.default_stop = false;
    rb.spec = 0;
    rb.cache_control = "bypass";
    refB = RunSingle(*engine, *session, 1, rb, true);

    OpenRequest rl2;
    rl2.ids = promptL2;
    rl2.max_tokens = 8;
    rl2.default_stop = false;
    rl2.spec = 0;
    rl2.cache_control = "bypass";
    refL2 = RunSingle(*engine, *session, 2, rl2, true);
  }

  // 1. Lean startup -> dynamic GPU segment expand -> active-page relocation + hipFree shrink -> bitwise parity!
  {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    const int vocab = engine->Info().vocab;
    SessionConfig sc;
    sc.slots = 6;
    sc.cache_mib = 512;
    sc.kv_pages_per_segment = 4;
    sc.kv_min_segments = 1;
    sc.kv_max_segments = 8;
    sc.host_reserve_mib = 8192;
    auto session = engine->CreateSession(sc);
    auto* ns = dynamic_cast<NemoSession*>(session.get());
    REQUIRE(ns && ns->PagePool(), "expected dynamic paged NemoSession");
    ns->SetHostPressureOverrideForTest(HostPressureSample{64ULL << 30, 0.10, true});
    REQUIRE(ns->PagePool()->AllocatedSegments() == 1, "expected lean startup with 1 segment");
    REQUIRE(ns->PagePool()->TotalPages() == 4, "expected 4 initial pages");

    // Open 2 shared-prefix sessions on promptA (2 shared + 2 partial = 4 pages in seg 0)
    // and 2 distinct sessions on promptB (triggers dynamic hipMalloc expand to >= 2-3 segments!).
    OpenRequest ra;
    ra.ids = promptA;
    ra.max_tokens = 16;
    ra.default_stop = false;
    ra.spec = 0;
    OpenRequest rb = ra;
    rb.ids = promptB;
    rb.cache_control = "bypass";

    session->Open(1, ra);
    session->Open(2, ra);
    session->Open(3, rb);
    session->Open(4, rb);
    const uint32_t peak_segs = ns->PagePool()->AllocatedSegments();
    REQUIRE(peak_segs >= 3, "expected dynamic GPU segment expansion to >= 3 segments");

    // Verify KvPoolStatusJson contains pages_shared and dynamic segment stats!
    const std::string json_mid = session->KvPoolStatusJson();
    REQUIRE(json_mid.find("\"object\":\"crucible.kv_pool\"") != std::string::npos, "missing object");
    REQUIRE(json_mid.find("\"schema_version\":1") != std::string::npos, "missing schema_version");
    REQUIRE(json_mid.find("\"supported\":true") != std::string::npos, "missing supported");
    REQUIRE(json_mid.find("\"pages_shared\":") != std::string::npos, "missing segments.items[].pages_shared");

    // Prefill all 4 and record initial logits for seq 3 & 4.
    std::vector<int> tok3, tok4;
    std::vector<float> logit_row(static_cast<size_t>(vocab));
    for (uint64_t id : {uint64_t(1), uint64_t(2), uint64_t(3), uint64_t(4)}) {
      auto ev = session->PrefillBatch({id});
      for (const auto& e : ev) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) {
          if (id == 3) {
            tok3.push_back(e.token);
            engine->CopyLogits(0, 1, logit_row.data());
            REQUIRE(e.token == refB.tokens[0] &&
                    std::memcmp(logit_row.data(), refB.logits.data(), size_t(vocab) * sizeof(float)) == 0,
                    "dynamic expand prefill seq 3 mismatch");
          } else if (id == 4) {
            tok4.push_back(e.token);
          }
        }
      }
    }

    // Step 4 tokens across all 4 streams.
    for (int step = 1; step < 5; ++step) {
      auto ev = session->Step({1, 2, 3, 4});
      int off = 0;
      for (const auto& e : ev) {
        if (e.kind != CRUCIBLE_EVENT_TOKEN) continue;
        engine->CopyLogits(off++, 1, logit_row.data());
        if (e.request_id == 3) {
          REQUIRE(e.token == refB.tokens[size_t(step)] &&
                  std::memcmp(logit_row.data(), refB.logits.data() + size_t(step) * size_t(vocab),
                              size_t(vocab) * sizeof(float)) == 0,
                  "pre-shrink decode seq 3 mismatch");
          tok3.push_back(e.token);
        } else if (e.request_id == 4) {
          tok4.push_back(e.token);
        }
      }
    }

    // Close seq 1, 2, 4 -> leaves seq 3 active in upper segment while lower segments have free/cold pages!
    session->Close(1);
    session->Close(2);
    session->Close(4);

    // Trigger host memory pressure contraction -> CopyKvPageRowsKernel relocates seq 3's active pages + hipFree!
    ns->SetHostPressureOverrideForTest(HostPressureSample{4ULL << 30, 14.2, true});
    session->TickMaintenance();
    session->TickMaintenance();
    const uint32_t shrunk_segs = ns->PagePool()->AllocatedSegments();
    REQUIRE(shrunk_segs < peak_segs, "expected GPU segment contraction under host pressure");
    REQUIRE(ns->PagePool()->Stats().segment_shrinks >= 1, "expected segment_shrinks >= 1");

    // Continue stepping seq 3 AFTER GPU active-page relocation + hipFree -> MUST remain BIT-FOR-BIT EXACT!
    for (int step = 5; step < 16; ++step) {
      auto ev = session->Step({3});
      for (const auto& e : ev) {
        if (e.kind != CRUCIBLE_EVENT_TOKEN) continue;
        engine->CopyLogits(0, 1, logit_row.data());
        REQUIRE(e.token == refB.tokens[size_t(step)], "post-relocation token mismatch vs C=1");
        REQUIRE(std::memcmp(logit_row.data(), refB.logits.data() + size_t(step) * size_t(vocab),
                            size_t(vocab) * sizeof(float)) == 0,
                "post-relocation BITWISE logit mismatch vs C=1!");
        tok3.push_back(e.token);
      }
    }
    REQUIRE(tok3 == refB.tokens, "seq 3 full token sequence mismatch across expand+shrink+relocation");
    ns->PagePool()->CheckInvariants();
    std::printf("PASS dynamic GPU segments: 1 -> %u -> %u segs (expands=%llu shrinks=%llu), 16/16 tokens BITWISE EXACT after active-page relocation + hipFree\n",
                peak_segs, shrunk_segs,
                static_cast<unsigned long long>(ns->PagePool()->Stats().segment_expands),
                static_cast<unsigned long long>(ns->PagePool()->Stats().segment_shrinks));
    std::fflush(stdout);
  }

  // 2. Live multi-session hard ceiling -> newest session pauses LIFO, resumes after older finishes with exact continuity!
  {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    SessionConfig sc;
    sc.slots = 2;
    sc.cache_mib = 256;
    sc.kv_pages_per_segment = 4;
    sc.kv_min_segments = 1;
    sc.kv_max_segments = 1;  // Hard ceiling: 4 pages (256 tokens)!
    auto session = engine->CreateSession(sc);
    auto* ns = dynamic_cast<NemoSession*>(session.get());

    OpenRequest r1;
    r1.ids = promptL1;
    r1.max_tokens = 8;
    r1.default_stop = false;
    r1.spec = 0;
    r1.cache_control = "bypass";
    OpenRequest r2 = r1;
    r2.ids = promptL2;

    session->Open(1, r1);
    session->Open(2, r2);
    std::vector<int> tok1, tok2;
    for (uint64_t id : {uint64_t(1), uint64_t(2)}) {
      for (const auto& e : session->PrefillBatch({id})) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) (id == 1 ? tok1 : tok2).push_back(e.token);
      }
    }
    bool seq2_paused = false;
    bool seq1_done = false;
    for (int step = 0; step < 12 && !seq1_done; ++step) {
      std::vector<uint64_t> ids = seq2_paused ? std::vector<uint64_t>{1} : std::vector<uint64_t>{1, 2};
      for (const auto& e : session->Step(ids)) {
        REQUIRE(e.kind != CRUCIBLE_EVENT_ERROR, "unexpected error during LIFO ceiling");
        if (e.kind == CRUCIBLE_EVENT_TOKEN) {
          if (e.request_id == 1) tok1.push_back(e.token);
          else if (e.request_id == 2) tok2.push_back(e.token);
        } else if (e.kind == kEventPaused && e.request_id == 2) {
          seq2_paused = true;
        } else if (e.kind == CRUCIBLE_EVENT_DONE && e.request_id == 1) {
          seq1_done = true;
        }
      }
    }
    REQUIRE(seq2_paused, "expected newest session 2 to emit kEventPaused on multi-session ceiling");
    REQUIRE(seq1_done && tok1.size() == 8, "expected oldest session 1 to finish all 8 tokens");
    REQUIRE(!tok2.empty() && tok2.size() < 8, "expected partial tokens emitted before pause");

    // Transparent FIFO resume: re-open seq 2 with promptL2 + tok2 and remaining max_tokens!
    OpenRequest r2_resume = r2;
    r2_resume.ids.insert(r2_resume.ids.end(), tok2.begin(), tok2.end());
    r2_resume.max_tokens = 8 - int(tok2.size());
    auto resumed = RunSingle(*engine, *session, 3, r2_resume, false);
    tok2.insert(tok2.end(), resumed.tokens.begin(), resumed.tokens.end());
    REQUIRE(tok2 == refL2.tokens, "resumed LIFO session tokens mismatch vs uninterrupted C=1 reference!");
    ns->PagePool()->CheckInvariants();
    std::printf("PASS live GPU LIFO pause & resume: seq 2 paused after %zu tokens, resumed to %zu/8 tokens BITWISE EXACT\n",
                8 - resumed.tokens.size(), tok2.size());
    std::fflush(stdout);
  }

  // 3. Live single-session hard ceiling -> clean CRUCIBLE_EVENT_DONE (finish_reason=length, pool_limit=true, NO error!)
  {
    auto engine = LoadEngineBackend({ckpt, 4096, 16, -1});
    SessionConfig sc;
    sc.slots = 2;
    sc.cache_mib = 256;
    sc.kv_pages_per_segment = 2;
    sc.kv_min_segments = 1;
    sc.kv_max_segments = 1;  // Hard ceiling: 2 pages (128 tokens)!
    auto session = engine->CreateSession(sc);

    OpenRequest r;
    r.ids = promptL1;  // 127 tokens
    r.max_tokens = 20;
    r.default_stop = false;
    r.spec = 0;
    r.cache_control = "bypass";
    session->Open(1, r);
    session->PrefillBatch({1});
    bool saw_pool_limit = false;
    for (int step = 0; step < 6 && !saw_pool_limit; ++step) {
      for (const auto& e : session->Step({1})) {
        REQUIRE(e.kind != CRUCIBLE_EVENT_ERROR, "single-session ceiling must NOT emit error");
        if (e.kind == CRUCIBLE_EVENT_DONE) {
          REQUIRE(!e.stopped && e.pool_limit, "expected pool_limit=true length termination");
          saw_pool_limit = true;
        }
      }
    }
    REQUIRE(saw_pool_limit, "single-session ceiling did not terminate cleanly with pool_limit=true");
    std::printf("PASS live GPU single-session hard ceiling: clean finish_reason=length (pool_limit=true)\n");
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2 && argc != 3 && !((argc == 4 || argc == 5) && std::strcmp(argv[2], "--routed-reply") == 0)) {
    std::fprintf(stderr, "usage: %s <checkpoint_dir> [ablate_safetensors|--reply-reuse|--routed-reply [probe_file [first_probe]]]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && std::strcmp(argv[2], "--routed-reply") == 0) {
    if (argc == 3) BenchRoutedReply(argv[1]);
    else if (crucible::NumericsExact()) ScoreReplyProbes(argv[1], argv[3], argc == 5 ? std::atoi(argv[4]) : 0);
    else WriteReplyProbes(argv[1], argv[3]);
    return 0;
  }
  if (argc == 3 && std::strcmp(argv[2], "--reply-reuse") == 0) {
    TestReplyReuse(argv[1]);
    return 0;
  }
  TestConcurrencyC16AndParity(argv[1]);
  TestSpillReloadThermalDropAndFifo(argv[1]);
  BenchSingleStream(argv[1]);
  if (argc == 3) TestAblationMixedBatchAndTenantIsolation(argv[1], argv[2]);
  TestPhase2CDynamicSegmentsLifoAndCeiling(argv[1]);
  if (crucible::NumericsExact() || crucible::NemoReuseReplyFromEnv()) {
    TestReplyReuse(argv[1]);
  }
  std::printf("[6/6] PASS nemochonk_unified_kv_gpu all suites\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
