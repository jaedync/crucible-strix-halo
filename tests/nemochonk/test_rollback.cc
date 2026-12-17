// Opt-in real-weight check. Link the same C ABI and device objects as the plugin.
#include "../../engine/ffi/crucible_c_api.h"
#include "../../engine/runtime/sha256.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr int kSteps = 48;
// Tekken v15, low effort: What is 2+2? Reply with just the number.
constexpr int32_t prompt[] = {1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,
                              14603,1460,1032,1050,1043,1050,1063,110870,1724,3827,1327,3824,1046,4};

void Check(int status) {
  if (status == CRUCIBLE_OK) return;
  char message[512]{};
  crucible_last_error(message,sizeof(message));
  throw std::runtime_error(message);
}

struct Run {
  std::vector<int> tokens;
  std::vector<float> logits;
  bool done = false, error = false;
  int64_t proposed = 0, accepted = 0;
};

void Record(const crucible_event_t* e, void* data) {
  auto& run = *static_cast<Run*>(data);
  if (run.done || e->kind == CRUCIBLE_EVENT_ERROR) run.error = true;
  if (e->kind == CRUCIBLE_EVENT_TOKEN) run.tokens.push_back(e->token);
  if (e->kind == CRUCIBLE_EVENT_DONE) {
    run.done = true;
    run.accepted = e->draft_accepted;
    run.proposed = e->draft_proposed;
  }
}

Run Generate(crucible_engine_t* engine, crucible_session_t* session, int vocab, int spec, double temperature) {
  Run run;
  run.tokens.reserve(kSteps);
  // A missing write must fail the finite check, even if both passes skip it.
  run.logits.resize(size_t(vocab)*kSteps,std::numeric_limits<float>::quiet_NaN());
  const uint64_t id = 1 + spec;
  crucible_open_req_t r{};
  r.struct_size = sizeof(r);
  r.ids = prompt;
  r.n_ids = std::size(prompt);
  r.max_tokens = kSteps;
  r.stop_mode = CRUCIBLE_STOP_LIST;  // Force equal lengths even across EOS.
  r.spec = spec;
  r.top_p = r.repetition_penalty = 1;
  r.temperature = temperature;
  r.seed = 1257;
  Check(crucible_session_open(session,id,&r,Record,&run));
  for (int pass=0; !run.done && pass<kSteps+2; ++pass) {
    size_t first = run.tokens.size();
    if (!first) Check(crucible_session_prefill(session,id,nullptr,0,0,Record,&run));
    else if (spec) Check(crucible_session_spec_step(session,id,Record,&run));
    else Check(crucible_session_step(session,&id,1,Record,&run));
    if (run.error || run.tokens.size()>kSteps) throw std::runtime_error("bad event sequence");
    const int rows = int(run.tokens.size()-first);
    if (!rows) continue;
    float* dst = run.logits.data()+first*vocab;
    Check(crucible_engine_copy_logits(engine,0,rows,dst,size_t(rows)*vocab));
    if (crucible_engine_copy_logits(engine,rows,1,dst,vocab) != CRUCIBLE_E_INVALID_ARGUMENT)
      throw std::runtime_error("uncommitted logits visible");
  }
  if (!run.done || run.tokens.size()!=kSteps ||
      !std::all_of(run.logits.begin(),run.logits.end(),[](float x){ return std::isfinite(x); }))
    throw std::runtime_error("short or nonfinite output");
  return run;
}

void Compare(crucible_engine_t* engine, crucible_session_t* session, int vocab, double temperature) {
  auto ar = Generate(engine,session,vocab,0,temperature);
  const size_t bytes = ar.logits.size()*sizeof(float);
  crucible::Sha256 digest;
  digest.Update(reinterpret_cast<const uint8_t*>(ar.logits.data()),bytes);
  std::printf("temperature=%g rows=%d logits=%zu sha256=%s\n",temperature,kSteps,ar.logits.size(),digest.HexDigest().c_str());
  for (int spec : {1,2,3}) {
    auto mtp = Generate(engine,session,vocab,spec,temperature);
    if (ar.tokens != mtp.tokens || std::memcmp(ar.logits.data(),mtp.logits.data(),bytes))
      throw std::runtime_error("speculative output differs from AR");
    if (mtp.accepted <= 0 || mtp.proposed <= mtp.accepted)
      throw std::runtime_error("expected both accepted and rejected drafts");
    std::printf("spec=%d accepted=%lld proposed=%lld bitwise match\n",spec,
                static_cast<long long>(mtp.accepted),static_cast<long long>(mtp.proposed));
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    crucible_load_cfg_t cfg{sizeof(cfg),argv[1],1048576,16,-1,0};
    crucible_engine_t* engine = nullptr;
    Check(crucible_engine_load(&cfg,&engine));
    std::unique_ptr<crucible_engine_t,decltype(&crucible_engine_free)> owned(engine,crucible_engine_free);
    crucible_engine_info_t info{};
    info.struct_size = sizeof(info);
    Check(crucible_engine_get_info(engine,&info));
    if (info.is_fake || info.vocab != 262144) throw std::runtime_error("expected Nano");
    crucible_session_cfg_t options{sizeof(options),1,0,0};
    crucible_session_t* session = nullptr;
    Check(crucible_session_create(engine,&options,&session));
    std::unique_ptr<crucible_session_t,decltype(&crucible_session_free)> active(session,crucible_session_free);
    for (double temperature : {0.,0.7}) Compare(engine,session,info.vocab,temperature);
    Check(crucible_session_free(active.release()));
    Check(crucible_engine_free(owned.release()));
  } catch (const std::exception& error) {
    std::fprintf(stderr,"Nano rollback: %s\n",error.what());
    return 1;
  }
}
