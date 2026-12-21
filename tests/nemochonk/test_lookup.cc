// SPDX-License-Identifier: Apache-2.0
// Link the same backend as the plugin. Lookup is a batch-v1 option, so the
// public session C ABI cannot request it and copy full logits in one test.
#include "../../engine/ffi/backend.h"
#include "../../engine/runtime/draft_policy.h"
#include "../../engine/runtime/sha256.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace {
using namespace crucible::ffi;
constexpr int kLength=128;
// Tekken v15. Rename by_content to seen in a Python duplicate-file finder.
// Unchanged lines give long matches. Each rename breaks a copied span.
constexpr int prompt[]={
    1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,203256,1327,
    10995,1834,26912,1376,15404,1046,12813,1327,8030,13488,4035,3756,1369,4558,177335,2644,
    20768,1010,4558,41793,2644,179454,2733,2884,3882,2564,124930,30251,1058,20768,3620,1284,
    1834,9443,1354,179454,25612,1472,1284,1476,5336,1320,33493,30251,5615,172169,120124,13782,
    1708,1358,1784,5336,6502,10400,1622,1413,1913,5336,6502,2484,1121,207110,13698,1483,
    1834,9443,1091,8261,101041,3549,1371,9443,3233,19012,20897,1472,1284,1476,5022,1044,
    5160,1320,1834,9443,31940,13698,1358,1784,8787,63061,1041,1453,1032,1050,1708,1483,
    9757,1010,1358,1834,26912,1354,179454,25612,1472,1358,1476,5336,1320,5160,1708,1483,
    1834,26912,1091,8261,12284,55416,1622,3233,19012,20897,1472,1358,1476,24098,1320,1834,
    26912,34345,13698,1483,1784,8787,5363,27852,1041,2485,1032,1049,1708,1678,16964,5022,
    1044,24098,2733,1414,6044,2061,2075,2576,52537,4512,72526,1284,1476,5022,1044,36156,
    1320,3882,2564,124930,129161,2496,18299,149817,1358,4123,29225,1044,36156,1472,4,34,
    35};

void Check(bool ok,const char* message) {
  if (!ok) throw std::runtime_error(message);
}
#ifdef NEMO_LOOKUP_HOST_TEST
// Replay edits against the linear reference, including a gap older than the default ring.
void CheckHostLookup() {
  using crucible::LookupIndex;
  for (int minimum : {1,4,5,8,32}) {
    std::vector<int> history(std::begin(prompt),std::end(prompt));
    history.resize(33000,0);
    LookupIndex index(minimum,history.size()+std::size(prompt),LookupIndex::Mode::PrimaryOnly);
    index.Append(history);
    const auto single=LookupIndex::ExpectedMemoryBytes(minimum,index.WindowCapacity(),LookupIndex::Mode::PrimaryOnly);
    Check(index.MemoryBytes()==single && single==LookupIndex::ExpectedMemoryBytes(4,index.WindowCapacity()),
          "fixed lookup allocated a short-anchor table");
    int hits=0,misses=0;
    for (int token:prompt) {
      if (token==1834) token=42;
      history.push_back(token);
      index.Append({&token,1});
      const auto proposal=index.Draft(7);
      Check(proposal==crucible::LookupDraft(history,7,minimum),"edit differs from linear lookup");
      if (proposal.empty()) ++misses; else ++hits;
    }
    Check(hits && misses,"edit must cover both hits and misses");
  }
}
}  // namespace

int main() {
  CheckHostLookup();
  std::puts("PASS: Nano host lookup edit replay");
}
#else
struct Transcript {
  std::vector<int> ids;
  std::vector<std::array<uint8_t,32>> hashes;
  int proposed=0,accepted=0,peak=0;
  bool done=false;
};

void Record(EngineBackend& engine,const Events& events,std::vector<Transcript>& runs) {
  int row=0;
  std::vector<float> logits(engine.Info().vocab);
  for (const auto& event:events) {
    auto& run=runs.at(event.request_id-1);
    Check(!run.done,"event after completion");
    if (event.kind==CRUCIBLE_EVENT_DONE) {
      run.done=true;
      run.accepted=int(event.draft_accepted);
      continue;
    }
    Check(event.kind==CRUCIBLE_EVENT_TOKEN,"unexpected event");
    run.peak=std::max(run.peak,int(event.draft_proposed)-run.proposed);
    run.proposed=int(event.draft_proposed);
    run.ids.push_back(event.token);
    engine.CopyLogits(row++,1,logits.data());
    Check(std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}),"invalid target logits");
    crucible::Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(logits.data()),logits.size()*sizeof(float));
    run.hashes.push_back(hash.Digest());
  }
  Check(row>0 && row==engine.LogitRows(),"uncommitted or missing logits");
}

constexpr double temperatures[]={0,0.7,1};
// Align all four widest streams so one pass fills all 32 physical rows.
enum class Routing { Native, Mixed, Widest };
std::vector<Transcript> Generate(EngineBackend& engine,SessionBackend& session,int width,int start,int spec,int lookup,
                                 Routing routing=Routing::Native) {
  OpenRequest r;
  r.ids.assign(std::begin(prompt),std::end(prompt));
  r.default_stop=false;
  r.cache_control="bypass";
  r.max_tokens=kLength;
  r.seed=42;
  r.spec=spec;
  r.lookup=lookup;
  std::vector<Transcript> runs(width);
  std::vector<uint64_t> active(width);
  std::iota(active.begin(),active.end(),1);
  for (auto id:active) {
    // Different draws expose a swapped row map even for identical prompts.
    const int policy=routing==Routing::Widest ? 0 : (start+id-1)%3;
    r.temperature=temperatures[policy];
    if (routing!=Routing::Native) {
      constexpr int widths[]={32,10,12};
      r.phases.in_thinking=true;
      r.phases.think_end_id=35;
      r.phases.think_moe_top_k=widths[policy];
      r.phases.think_moe_alpha_norm=policy==2;
    }
    r.min_p=r.temperature ? 0.005 : 0;
    session.Open(id,r);
    Record(engine,session.Prefill(id,{},0,{}),runs);
  }
  for (int i=1;!active.empty() && i<kLength;++i) {
    auto events=spec || lookup ? session.VerifyStep(active) : session.Step(active);
    Record(engine,events,runs);
    std::erase_if(active,[&](uint64_t id){return runs[id-1].done;});
    std::reverse(active.begin(),active.end());
  }
  for (const auto& run:runs) Check(run.done && run.ids.size()==kLength,"incomplete copy");
  return runs;
}
}  // namespace

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  try {
    std::array<Transcript,3> serial,routed;
    for (int width:{1,4,8}) {
      auto engine=LoadEngineBackend({argv[1],1048576/width,16,-1});
      SessionConfig config;
      config.slots=width;
      config.slot_resume=false;
      auto session=engine->CreateSession(config);
      if (width==1) {
        for (int t=0;t<3;++t) routed[t]=Generate(*engine,*session,1,t,0,0,Routing::Mixed).front();
      } else {
        for (auto mode:{Routing::Widest,Routing::Mixed}) {
          if (width>4 && mode==Routing::Widest) continue;  // Four eight-row windows fill the batch.
          const auto runs=Generate(*engine,*session,width,0,mode==Routing::Mixed ? 3 : 0,7,mode);
          for (int i=0;i<width;++i) {
            const auto& run=runs[i];
            const auto& reference=routed[mode==Routing::Widest ? 0 : i%3];
            Check(run.ids==reference.ids && run.hashes==reference.hashes,"routed lookup differs from serial AR");
            if (mode==Routing::Widest) Check(run.peak==7 && run.accepted>0,"missing full-width routed lookup");
          }
          std::printf("PASS slots=%d routed=%s lookup=7 full_rows=%d\n",width,
                      mode==Routing::Widest ? "k32" : "mixed",width*kLength);
        }
      }
      for (int t=0;t<3;++t) {
        const double temp=temperatures[t];
        if (width==1) serial[t]=Generate(*engine,*session,1,t,0,0).front();
        for (int depth:{0,3}) {
          const auto runs=Generate(*engine,*session,width,t,depth,7);
          for (int i=0;i<width;++i) {
            const auto& run=runs[i];
            const auto& reference=serial[(t+i)%3];
            Check(run.ids==reference.ids && run.hashes==reference.hashes,"lookup differs from serial AR");
            if (!depth) Check(run.peak>=(width==8 ? 3 : 7) && run.accepted>0 && run.accepted<run.proposed,
                              "missing full match or lookup rejection");
          }
          const auto& r=runs.front();
          std::printf("PASS slots=%d T=%g spec=%d lookup=7 accepted=%d/%d full_rows=%d\n",
                      width,temp,depth,r.accepted,r.proposed,width*kLength);
          std::fflush(stdout);
        }
      }
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr,"lookup: %s\n",error.what());
    return 1;
  }
}
#endif
