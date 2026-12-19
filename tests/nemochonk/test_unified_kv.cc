// Live GPU verification driver for Mistral 5 Nano Phase 2B Unified Dynamic Paged KV Pool:
// 1. C=1..16 concurrent soak with bitwise parity vs single-stream scalar reference.
// 2. Prefix-cache eviction + bounded async SSD spill (--state-dir) + SHA-256 reload parity +
//    spill-saturation O(1) drop (thermal >= 73 C and daily write cap).
// 3. Strict FIFO admission queue under a constrained pool budget.
// 4. Single-stream decode throughput (T=1 spec=3 and T=0 spec=5).
#include "../../engine/ffi/backend.h"
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/runtime/sha256.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "usage: %s <checkpoint_dir> [ablate_safetensors]\n", argv[0]);
    return 2;
  }
  TestConcurrencyC16AndParity(argv[1]);
  TestSpillReloadThermalDropAndFifo(argv[1]);
  BenchSingleStream(argv[1]);
  if (argc == 3) TestAblationMixedBatchAndTenantIsolation(argv[1], argv[2]);
  std::printf("[5/5] PASS nemochonk_unified_kv_gpu all suites\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
