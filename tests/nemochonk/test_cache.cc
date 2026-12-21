// Opt-in silicon gate. Link the plugin objects directly to compare all logits,
// including those that the batch-v1 protocol does not transmit.
#include "../../engine/ffi/backend.h"
#include "../../engine/runtime/sha256.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
using namespace crucible::ffi;
using Clock = std::chrono::steady_clock;
constexpr int kSteps = 8;
struct Result {
  std::vector<int> tokens;
  std::vector<float> logits;
};

Result Generate(EngineBackend& engine, SessionBackend& session, const OpenRequest& r, size_t cached) {
  Result result;
  const int vocab = engine.Info().vocab;
  const auto start = Clock::now();
  auto open = session.Open(1,r).at(0);
  if (open.cached_tokens != cached) throw std::runtime_error("wrong prefix length");
  double ttft = 0;
  for (;;) {
    const bool prefill = result.tokens.empty();
    auto events = prefill ? session.PrefillBatch({1}) : session.SpecStep(1);
    if (events.empty()) continue;
    if (prefill) ttft = std::chrono::duration<double>(Clock::now()-start).count();
    const auto first = result.tokens.size();
    for (auto& e : events) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) result.tokens.push_back(e.token);
      else if (e.kind != CRUCIBLE_EVENT_DONE) throw std::runtime_error("bad event");
    }
    const int rows = int(result.tokens.size()-first);
    if (rows != engine.LogitRows()) throw std::runtime_error("wrong committed logit count");
    result.logits.resize(result.tokens.size()*vocab);
    engine.CopyLogits(0,rows,result.logits.data()+first*vocab);
    if (events.back().kind != CRUCIBLE_EVENT_DONE) continue;
    if (events.back().cached_tokens!=cached || result.tokens.size()!=size_t(r.max_tokens))
      throw std::runtime_error("bad completion");
    crucible::Sha256 digest;
    digest.Update(reinterpret_cast<const uint8_t*>(result.logits.data()),result.logits.size()*sizeof(float));
    std::printf("prompt=%zu spec=%d cached=%zu cache_bytes=%zu ttft=%.6f logits=%zu sha256=%s\n",
                r.ids.size(),r.spec,cached,events.back().cache_bytes,ttft,result.logits.size(),digest.HexDigest().c_str());
    std::fflush(stdout);
    return result;
  }
}
void Compare(const Result& hot, const Result& cold) {
  for (size_t i=0;i<hot.logits.size();++i) {
    if (!std::isfinite(hot.logits[i]) || std::memcmp(&hot.logits[i],&cold.logits[i],sizeof(float)))
      throw std::runtime_error("logit mismatch at index "+std::to_string(i));
  }
  if (hot.tokens!=cold.tokens) throw std::runtime_error("token mismatch");
}
void RoutedReplay(EngineBackend& engine, SessionBackend& session) {
  OpenRequest r;
  // End one token short of the second page so a third token forces a LIFO pause.
  r.ids = {1,17};
  for (int i = 2; i < 118; ++i) r.ids.push_back(1000 + (i * 719) % 13000);
  r.ids.insert(r.ids.end(), {18,3,14603,1460,1032,1050,1063,4,34});
  r.max_tokens = 1;
  r.default_stop = false;
  Generate(engine, session, r, 0);
  const auto prompt = r.ids.size();
  r.phases.in_thinking = true;
  r.phases.think_end_id = 35;
  r.phases.think_moe_top_k = 14;
  r.max_tokens = kSteps;
  const auto full = Generate(engine, session, r, prompt);
  OpenRequest holder;
  holder.ids.assign(128, 1);
  session.Open(2, holder);
  if (session.Open(1, r).at(0).cached_tokens != prompt) throw std::runtime_error("lost native prefix");
  std::vector<int> partial;
  auto events = session.PrefillBatch({1});
  for (;;) {
    if (events.at(0).kind != CRUCIBLE_EVENT_TOKEN) throw std::runtime_error("missing reasoning token");
    partial.push_back(events.front().token);
    if (events.back().kind == kEventPaused) break;
    if (partial.size() >= kSteps) throw std::runtime_error("missing LIFO pause");
    events = session.Step({1});
  }
  session.Close(2);
  if (partial.size() != 3 || std::find(partial.begin(), partial.end(), 35) != partial.end() ||
      !std::equal(partial.begin(), partial.end(), full.tokens.begin()))
    throw std::runtime_error("expected an identical open reasoning prefix");
  r.ids.insert(r.ids.end(), partial.begin(), partial.end());
  r.phases.think_moe_start = prompt;
  r.max_tokens = kSteps - int(partial.size());
  const auto resumed = Generate(engine, session, r, prompt);
  if (!std::equal(resumed.tokens.begin(), resumed.tokens.end(), full.tokens.begin() + partial.size()))
    throw std::runtime_error("routed replay token mismatch");
  std::printf("PASS native prompt hit %zu/%zu, k=14 greedy LIFO replay %d/%d tokens\n", prompt, prompt, kSteps, kSteps);
}
void Exercise(EngineBackend& engine, SessionBackend& session, int n) {
  OpenRequest first;
  // Isolate each cold start from earlier 64-row checkpoints.
  first.ids = {1,17,1000+n};
  for (int i=3;i<n-8;++i) first.ids.push_back(1000+(i*719)%13000);
  first.ids.insert(first.ids.end(),{18,3,14603,1460,1032,1050,1063,4});
  first.max_tokens = kSteps;
  first.default_stop = false;
  first.spec = 3;
  first.cache_prefix_tokens = n-7;
  auto reply = Generate(engine,session,first,0);
  auto append = first;
  append.shared_prefix_tokens = n;  // Preserve the first prompt for the later retry.
  append.ids.insert(append.ids.end(),reply.tokens.begin(),reply.tokens.end());
  append.ids.insert(append.ids.end(),{2,3,110870,4});
  auto follow = Generate(engine,session,append,n+kSteps-1);
  auto branch = first;
  branch.ids.resize(first.cache_prefix_tokens);
  branch.ids.insert(branch.ids.end(),{3,1032,4});
  auto fork = Generate(engine,session,branch,first.cache_prefix_tokens);
  auto retry = first;
  retry.spec = 0;
  Compare(Generate(engine,session,retry,n),reply);
  // Remove all hints for the reference. Neither admission nor a split pass
  // may influence a cold result, even when only three new rows were appended.
  for (auto* r : {&append,&branch}) {
    r->cache_control = "bypass";
    r->cache_prefix_tokens = 0;
    r->shared_prefix_tokens = 0;
    r->spec = 0;
  }
  Compare(follow,Generate(engine,session,append,0));
  Compare(fork,Generate(engine,session,branch,0));
  std::printf("PASS n=%d live, branch, exact retry\n",n);
}
}  // namespace
int main(int argc,char** argv) try {
  const bool routed = argc == 3 && std::string_view(argv[2]) == "--routed";
  if (argc != 2 && !routed) return 2;
  auto engine = LoadEngineBackend({argv[1],32768,16,-1});
  SessionConfig cfg;
  cfg.cache_mib = 2048;
  if (routed) {
    cfg.slots = 2;
    cfg.kv_pool_pages = 4;
  }
  auto session = engine->CreateSession(cfg);
  if (routed) {
    RoutedReplay(*engine, *session);
    return 0;
  }
  // The 125-token append crosses the first WMMA attention tile.
  // At 2053 the branch resumes at 2046. Its bypass reference crosses
  // the DSA top-k boundary in one 2049-row pass.
  for (int n : {83,125,2053,26718}) Exercise(*engine,*session,n);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr,"Nano cache: %s\n",e.what());
  return 1;
}
