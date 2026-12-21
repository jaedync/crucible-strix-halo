// Opt-in real-weight check. Link the same C ABI and device objects as the plugin.
#include "../../engine/ffi/crucible_c_api.h"
#include "../../engine/runtime/sha256.h"

#include <algorithm>
#include <array>
#include <chrono>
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

Run Generate(crucible_engine_t* engine, crucible_session_t* session, int vocab, int spec, double temperature, double min_p=0) {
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
  r.min_p = min_p;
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
// Change the order, width, sampling policy and depth in the same session.
// A single-row AR reference fixes every committed bit, including the logits
// after a rejection and the first row after cancellation and reuse.
struct Batch {
  std::array<Run,8> runs;
  static void Event(const crucible_event_t* e, void* opaque) {
    auto& batch=*static_cast<Batch*>(opaque);
    Record(e,&batch.runs.at(e->request_id-1));
  }
};

struct Reference { Run greedy, sampled; };

void Mixed(crucible_engine_t* engine, crucible_session_t* session, int vocab, int slots, const Reference& scalar) {
  Batch batch;
  std::vector<float> row(vocab);
  auto check=[&](uint64_t id,size_t index,int offset) {
    auto& r=batch.runs[id-1];
    const auto& ref=id%2 ? scalar.sampled : scalar.greedy;
    Check(crucible_engine_copy_logits(engine,offset,1,row.data(),row.size()));
    if (r.error || r.tokens.at(index)!=ref.tokens.at(index) ||
        std::memcmp(row.data(),ref.logits.data()+index*vocab,vocab*sizeof(float)))
      throw std::runtime_error("cross-slot token or logit mismatch");
  };
  auto open=[&](uint64_t id) {
    crucible_open_req_t r{};
    r.struct_size=sizeof(r);
    r.ids=prompt;
    r.n_ids=std::size(prompt);
    r.stop_mode=CRUCIBLE_STOP_LIST;
    r.max_tokens=16+int(id);
    r.spec=int(id%4);
    r.top_p=r.repetition_penalty=1;
    r.seed=1257;
    if (id%2) { r.temperature=.7; r.min_p=.005; }
    Check(crucible_session_open(session,id,&r,Batch::Event,&batch));
    Check(crucible_session_prefill(session,id,nullptr,0,0,Batch::Event,&batch));
    check(id,0,0);
  };
  std::vector<uint64_t> ids{1,2,3,4,5,6,7,8};
  ids.resize(slots);
  for (auto id:ids) open(id);
  for (int pass=0;!ids.empty() && pass<kSteps;++pass) {
    if (pass==2) {
      Check(crucible_session_close(session,3));
      batch.runs[2]={};
      open(3);
    }
    std::rotate(ids.begin(),ids.begin()+1,ids.end());
    std::array<size_t,8> first{};
    for (auto id:ids) first[id-1]=batch.runs[id-1].tokens.size();
    Check(crucible_session_verify_step(session,ids.data(),ids.size(),Batch::Event,&batch));
    int offset=0;
    for (auto id:ids) {
      const auto& run=batch.runs[id-1];
      if (run.tokens.size()<=first[id-1]) throw std::runtime_error("no decode progress");
      for (size_t i=first[id-1];i<run.tokens.size();++i) check(id,i,offset++);
    }
    if (crucible_engine_copy_logits(engine,offset,1,row.data(),row.size())!=CRUCIBLE_E_INVALID_ARGUMENT)
      throw std::runtime_error("uncommitted batch row visible");
    std::erase_if(ids,[&](auto id){return batch.runs[id-1].done;});
  }
  for (size_t i=0;i<size_t(slots);++i)
    if (!batch.runs[i].done || batch.runs[i].tokens.size()!=17+i) throw std::runtime_error("incomplete batch");
  std::printf("PASS slots=%d vs one slot: mixed token and full-logit parity, cancellation and reuse\n",slots);
}
// Time real session calls without the rollback probe's full-logit copies.
// Exclude load and the first token. Compare equal-length runs even across EOS.
void TimeDecode(crucible_session_t* session, int spec) {
  constexpr int tokens=192;
  std::vector<int> reference;
  for (int trial=0; trial<4; ++trial) {
    const uint64_t id=1+4*spec+trial;
    Run run;
    run.tokens.reserve(tokens+1);
    crucible_open_req_t r{};
    r.struct_size=sizeof(r);
    r.ids=prompt;
    r.n_ids=std::size(prompt);
    r.max_tokens=tokens+1;
    r.stop_mode=CRUCIBLE_STOP_LIST;
    r.spec=spec;
    r.top_p=r.repetition_penalty=1;
    Check(crucible_session_open(session,id,&r,Record,&run));
    for (size_t i=0; run.tokens.empty() && !run.error && i<=r.n_ids; ++i)
      Check(crucible_session_prefill(session,id,nullptr,0,0,Record,&run));
    if (run.error || run.tokens.size()!=1) throw std::runtime_error("missing first token");
    const auto start=std::chrono::steady_clock::now();
    // Keep the original end-to-end interval. Also isolate the last step:
    // it can replay the generated tail to make the KV prefix reusable.
    auto last=start;
    size_t steady=0;
    for (int i=0; !run.done && !run.error && i<=tokens; ++i) {
      last=std::chrono::steady_clock::now();
      steady=run.tokens.size()-1;
      if (spec) Check(crucible_session_spec_step(session,id,Record,&run));
      else Check(crucible_session_step(session,&id,1,Record,&run));
    }
    const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (run.error || !run.done || run.tokens.size()!=tokens+1 || (spec && !run.proposed))
      throw std::runtime_error("incomplete decode benchmark");
    if (!trial) { reference=run.tokens; continue; }
    if (reference!=run.tokens) throw std::runtime_error("unstable greedy replay");
    const double decode=std::chrono::duration<double>(last-start).count();
    std::printf("spec=%d trial=%d tokens=%d seconds=%.6f tok/s=%.3f accepted=%lld proposed=%lld "
                "steady_tokens=%zu steady_tps=%.3f last_ms=%.3f\n",
                spec,trial,tokens,sec,tokens/sec,(long long)run.accepted,(long long)run.proposed,
                steady,steady/decode,1000*(sec-decode));
  }
}

// Measure the fixed eight-row AR grid. Mixed() checks logit parity, but its
// variable row counts and host copies cannot measure batch throughput.
void TimeBatch(crucible_session_t* session) {
  constexpr int steps=96;
  constexpr std::array<uint64_t,8> ids{1,2,3,4,5,6,7,8};
  std::vector<int> reference;
  for (int trial=0;trial<4;++trial) {
    Batch batch;
    for (auto id:ids) {
      auto& run=batch.runs[id-1];
      run.tokens.reserve(steps+1);
      crucible_open_req_t r{};
      r.struct_size=sizeof(r);
      r.ids=prompt;
      r.n_ids=std::size(prompt);
      // One more token keeps all eight FinishTail replays outside the interval.
      r.max_tokens=steps+2;
      r.stop_mode=CRUCIBLE_STOP_LIST;
      r.top_p=r.repetition_penalty=1;
      Check(crucible_session_open(session,id,&r,Batch::Event,&batch));
      Check(crucible_session_prefill(session,id,nullptr,0,0,Batch::Event,&batch));
      if (run.error || run.tokens.size()!=1) throw std::runtime_error("missing batch first token");
    }
    const auto start=std::chrono::steady_clock::now();
    for (int i=0;i<steps;++i)
      Check(crucible_session_step(session,ids.data(),ids.size(),Batch::Event,&batch));
    const double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (!trial) reference=batch.runs.front().tokens;
    for (const auto& run:batch.runs)
      if (run.done || run.error || run.tokens.size()!=steps+1 || run.tokens!=reference)
        throw std::runtime_error("premature completion or unstable batch replay");
    for (auto id:ids) Check(crucible_session_close(session,id));
    constexpr int tokens=steps*int(ids.size());
    if (trial) std::printf("slots=8 spec=0 trial=%d tokens=%d seconds=%.6f tok/s=%.3f\n",trial,tokens,sec,tokens/sec);
  }
}

template<class F> void WithSession(const char* root,int slots,F test, int context=1048576) {
  crucible_load_cfg_t cfg{sizeof(cfg),root,context/slots,16,-1,0};
  crucible_engine_t* engine = nullptr;
  Check(crucible_engine_load(&cfg,&engine));
  std::unique_ptr<crucible_engine_t,decltype(&crucible_engine_free)> owned(engine,crucible_engine_free);
  crucible_engine_info_t info{};
  info.struct_size = sizeof(info);
  Check(crucible_engine_get_info(engine,&info));
  if (info.is_fake || info.vocab != 262144) throw std::runtime_error("expected Nano");
  crucible_session_cfg_t options{sizeof(options),slots,0,0};
  crucible_session_t* session = nullptr;
  Check(crucible_session_create(engine,&options,&session));
  std::unique_ptr<crucible_session_t,decltype(&crucible_session_free)> active(session,crucible_session_free);
  test(engine,session,info.vocab);
  Check(crucible_session_free(active.release()));
  Check(crucible_engine_free(owned.release()));
}
}  // namespace

int main(int argc, char** argv) {
  const bool batch=argc==3 && !std::strcmp(argv[2],"--batch");
  const bool timing=argc==3 && !std::strcmp(argv[2],"--timing");
  const bool rate=argc==3 && !std::strcmp(argv[2],"--timing-batch");
  if (argc!=2 && !batch && !timing && !rate) return 2;
  try {
    if (rate) {
      WithSession(argv[1],8,[](auto*,auto* session,int) { TimeBatch(session); },8*2048);
      return 0;
    }
    if (timing) {
      WithSession(argv[1],1,[](auto*,auto* session,int) {
        for (int spec : {0,3}) TimeDecode(session,spec);
      },2048);
      return 0;
    }
    Reference scalar;
    WithSession(argv[1],1,[&](auto* engine,auto* session,int vocab) {
      if (batch) {
        scalar.greedy=Generate(engine,session,vocab,0,0);
        scalar.sampled=Generate(engine,session,vocab,0,.7,.005);
      } else for (double temperature : {0.,0.7}) Compare(engine,session,vocab,temperature);
    });
    if (batch) for (int slots : {4,8}) {
      WithSession(argv[1],slots,[&](auto* engine,auto* session,int vocab) {
        Mixed(engine,session,vocab,slots,scalar);
      });
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr,"Nano rollback: %s\n",error.what());
    return 1;
  }
}
