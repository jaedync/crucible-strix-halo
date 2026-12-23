// Live 95B silicon verification harness for NemoChonk per-phase router bias and CRUCIBLE_ROUTE_DUMP.
// Links the plugin objects directly so it can inspect full FP32 logits, token digests, decode speed,
// and KV prefix-cache hit counts across stock, zero-delta, and biased runs.
#include "../../engine/ffi/backend.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/runtime/sha256.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace crucible::ffi;
using Clock = std::chrono::steady_clock;

std::vector<int> ParseIds(const std::string& csv) {
  std::vector<int> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  if (out.empty()) throw std::runtime_error("empty token ID list");
  return out;
}

struct RunOut {
  std::vector<int> tokens;
  std::string logits_sha256;
  std::string tokens_sha256;
  size_t cached_tokens = 0;
  double prefill_s = 0.0;
  double decode_s = 0.0;
  int decode_tokens = 0;
};

RunOut RunOnce(EngineBackend& engine, SessionBackend& session, uint64_t req_id, const OpenRequest& r) {
  RunOut out;
  const int vocab = engine.Info().vocab;
  auto opened = session.Open(req_id, r).at(0);
  out.cached_tokens = opened.cached_tokens;

  std::vector<float> logits;
  const auto t0 = Clock::now();
  Clock::time_point t_decode_start{};
  bool decoding = false;

  for (;;) {
    const bool prefill = out.tokens.empty();
    auto events = prefill ? session.PrefillBatch({req_id}) : (r.spec > 0 ? session.SpecStep(req_id) : session.Step({req_id}));
    if (events.empty()) continue;
    if (prefill) {
      out.prefill_s = std::chrono::duration<double>(Clock::now() - t0).count();
      t_decode_start = Clock::now();
      decoding = true;
    }
    const size_t first = out.tokens.size();
    for (const auto& e : events) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) out.tokens.push_back(e.token);
      else if (e.kind != CRUCIBLE_EVENT_DONE) throw std::runtime_error("unexpected event: " + e.message);
    }
    const int rows = int(out.tokens.size() - first);
    if (rows != engine.LogitRows()) throw std::runtime_error("logit row count mismatch");
    logits.resize(out.tokens.size() * size_t(vocab));
    engine.CopyLogits(0, rows, logits.data() + first * size_t(vocab));
    if (events.back().kind == CRUCIBLE_EVENT_DONE) {
      if (decoding) out.decode_s = std::chrono::duration<double>(Clock::now() - t_decode_start).count();
      out.decode_tokens = int(out.tokens.size()) > 1 ? int(out.tokens.size()) - 1 : 0;
      break;
    }
  }

  for (size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) throw std::runtime_error("non-finite logit at " + std::to_string(i));
  }
  crucible::Sha256 lsha;
  lsha.Update(reinterpret_cast<const uint8_t*>(logits.data()), logits.size() * sizeof(float));
  out.logits_sha256 = lsha.HexDigest();

  crucible::Sha256 tsha;
  tsha.Update(reinterpret_cast<const uint8_t*>(out.tokens.data()), out.tokens.size() * sizeof(int));
  out.tokens_sha256 = tsha.HexDigest();
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s CHECKPOINT [--prompt CSV] [--steps N] [--spec S] [--thinking 0|1] "
                 "[--think-top-k K] [--repeats R] [--check-reply-cache]\n",
                 argv[0]);
    return 2;
  }
  const std::string checkpoint = argv[1];
  // Default prompt: valid Mistral Tekken v15 tokens ending in [INST] ... [/INST] [THINK].
  std::vector<int> prompt_ids = {1, 3, 14603, 1460, 1032, 1050, 1063, 4, 34};
  int steps = 32;
  int spec = -1;
  bool thinking = true;
  int think_top_k = 0;
  int repeats = 1;
  bool check_reply_cache = false;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + flag);
      return argv[++i];
    };
    if (a == "--prompt") prompt_ids = ParseIds(need("--prompt"));
    else if (a == "--steps") steps = std::stoi(need("--steps"));
    else if (a == "--spec") spec = std::stoi(need("--spec"));
    else if (a == "--thinking") thinking = std::stoi(need("--thinking")) != 0;
    else if (a == "--think-top-k") think_top_k = std::stoi(need("--think-top-k"));
    else if (a == "--repeats") repeats = std::stoi(need("--repeats"));
    else if (a == "--check-reply-cache") check_reply_cache = true;
    else throw std::runtime_error("unknown flag: " + a);
  }

  const bool exact = crucible::NumericsExact();
  if (spec < 0) spec = exact ? 3 : 5;

  LoadConfig lcfg;
  lcfg.checkpoint = checkpoint;
  lcfg.context = 4096;
  lcfg.vision = false;
  lcfg.mtp_window = 5;
  auto engine = LoadEngineBackend(lcfg);

  SessionConfig scfg;
  scfg.slots = 1;
  scfg.cache_mib = 512;
  scfg.slot_resume = true;
  scfg.kv_pool_pages = 128;
  auto session = engine->CreateSession(scfg);

  OpenRequest r;
  r.ids = prompt_ids;
  r.max_tokens = steps;
  r.default_stop = false;
  r.spec = spec;
  r.temperature = 0.0;
  r.cache_control = check_reply_cache ? "auto" : "bypass";
  if (thinking) {
    r.phases.in_thinking = true;
    r.phases.think_end_id = 35;
    r.phases.think_moe_top_k = think_top_k;
  }

  for (int rep = 0; rep < repeats; ++rep) {
    const auto res = RunOnce(*engine, *session, uint64_t(rep + 1), r);
    const double tps = res.decode_s > 0.0 ? (double(res.decode_tokens) / res.decode_s) : 0.0;
    std::printf(
        "run=%d exact=%d thinking=%d spec=%d prompt=%zu gen=%zu cached=%zu "
        "prefill_s=%.4f decode_s=%.4f decode_tps=%.2f tokens_sha256=%s logits_sha256=%s tokens=",
        rep, int(exact), int(thinking), spec, r.ids.size(), res.tokens.size(), res.cached_tokens,
        res.prefill_s, res.decode_s, tps, res.tokens_sha256.c_str(), res.logits_sha256.c_str());
    for (size_t i = 0; i < res.tokens.size(); ++i) {
      std::printf("%s%d", i ? "," : "", res.tokens[i]);
    }
    std::printf("\n");
    std::fflush(stdout);

    if (check_reply_cache && rep == 0) {
      OpenRequest follow = r;
      follow.ids.insert(follow.ids.end(), res.tokens.begin(), res.tokens.end());
      follow.ids.push_back(4);
      follow.max_tokens = 2;
      follow.spec = 0;
      const auto f = RunOnce(*engine, *session, uint64_t(repeats + 10), follow);
      std::printf("reply_cache_check prompt=%zu follow_prompt=%zu follow_cached=%zu\n",
                  r.ids.size(), follow.ids.size(), f.cached_tokens);
      std::fflush(stdout);
    }
  }
  return 0;
}
