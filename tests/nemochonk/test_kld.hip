// SPDX-License-Identifier: Apache-2.0
// Opt-in full-vocabulary comparison. Only one checkpoint lives on the GPU at a time.
// Use --original for tuning. Run both gates together only on a frozen candidate.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "kld_heldout.h"
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/nemochonk/forward.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using namespace crucible::nemochonk;

// Tekken v15: short arithmetic and a prose/code instruction.
constexpr int math[]={
    1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,14603,1460,
    1032,1050,1043,1050,1063,110870,1724,3827,1327,3824,1046,4};
constexpr int prose[]={
    1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,19089,1263,
    9210,19553,2663,1721,13351,1263,3381,1398,3670,19785,1834,5516,1044,112843,3120,7374,
    5706,1046,19239,7048,14148,1263,29370,1413,1263,5483,1046,114556,2615,6217,1320,42182,
    12938,1413,6817,1263,6989,6518,1724,3644,11035,7231,1046,4};

// The public session poisons itself after a sampling failure. Check the
// underlying network separately so an expired batch cannot expose logits.
static void CheckInterruptedPass(Network& net) {
  net.Configure(1,false);
  net.Reset();
  net.Prefill(math,0,1,true);
  const int lookup[]={1460};
  const DecodeRow row{0,1032,int(std::size(math)),0,true,lookup};
  struct Interrupted {};
  try {
    net.DecodeBatch({&row,1},[](int,int,std::span<const int>,TreeFork) -> int { throw Interrupted{}; });
    throw std::runtime_error("accept callback did not run");
  } catch (const Interrupted&) {
    Require(net.LogitRows()==0,"interrupted pass exposed uncommitted logits");
  }
  net.Reset();
  net.Prefill(math,0,1,false);
  Require(net.LogitRows()==1,"scalar prefill retained a packed pass");
  net.Synchronize();
}

struct Example {
  const char* name;
  std::span<const int> prompt;
  int limit;
  std::vector<int> tokens{};
  std::vector<float> logits{};
};

struct Score {
  size_t rows=0;
  int matches=0;
  double sum=0;

  double Mean() const { return sum/rows; }
  void Report(const char* suite) const {
    Require(rows>0 && std::isfinite(sum),"insufficient valid logit rows");
    std::printf("KL(exact||runtime) nats=%.17g top1=%d/%zu (%.10f%%) vocab=%d suite=%s\n",
                Mean(),matches,rows,100.*matches/rows,kVocab,suite);
  }
};

int Best(std::span<const float> v) {
  Require(v.size()==kVocab && std::all_of(v.begin(),v.end(),[](float z){return std::isfinite(z);}),
          "nonfinite or short logit row");
  return int(std::max_element(v.begin(),v.end())-v.begin());
}

// Shift both rows before exponentiation. Accumulate in double precision,
// without truncating the probability tails or taking log of underflowed values.
double Divergence(std::span<const float> p, std::span<const float> q, int a, int b) {
  double sp=0, sq=0, diff=0;
  for (int i=0;i<kVocab;++i) {
    const double x=double(p[i])-p[a], y=double(q[i])-q[b];
    const double w=std::exp(x);
    sp+=w;
    sq+=std::exp(y);
    diff+=w*(x-y);
  }
  return diff/sp+std::log(sq/sp);
}

void Replay(Network& net, Example& e, bool exact, Score& score) {
  net.Reset();
  int pos=0;
  auto input=e.prompt;
  double sum=0;
  int hits=0;
  e.tokens.reserve(e.limit);
  e.logits.reserve(size_t(e.limit)*kVocab);
  // Exact mode takes a long prompt in shorter passes than the runtime.
  while (input.size()>size_t(net.PassRows())) {
    const auto part=input.first(net.PassRows());
    net.Target(part,pos,0);
    net.Commit(part,pos,false);
    pos+=int(part.size());
    input=input.subspan(part.size());
  }
  for (int r=0;r<(exact ? e.limit : int(e.tokens.size()));++r) {
    net.Target(input,pos,1);
    net.Commit(input,pos,false);
    pos+=int(input.size());
    auto row=net.Logits(0);
    int id=Best(row);
    if (exact) {
      e.logits.insert(e.logits.end(),row.begin(),row.end());
      e.tokens.push_back(id);
      if (id==2) break;
    } else {
      auto ref=std::span<const float>(e.logits).subspan(size_t(r)*kVocab,kVocab);
      sum+=Divergence(ref,row,e.tokens[r],id);
      hits+=id==e.tokens[r];
    }
    // Both arms consume the reference continuation, even after a disagreement.
    input=std::span<const int>(e.tokens).subspan(r,1);
  }
  if (exact) return;
  std::printf("prompt=%zu rows=%zu KLD=%.17g top1=%d case=%s\n",
              e.prompt.size(),e.tokens.size(),sum/e.tokens.size(),hits,e.name);
  score.rows+=e.tokens.size();
  score.sum+=sum;
  score.matches+=hits;
}

// Exercise Network::Prefill at m>=128 so native_prefill=mx8 dispatches NativeMixture panel paths.
void CheckPrefillPanel(Network& net, std::span<const int> text) {
  net.Configure(1,false);
  for (int n:{256,257}) {
    net.Reset();
    net.Prefill(text.first(n),0,1,false);
    Require(net.LogitRows()==1,"prefill panel logit count mismatch");
    (void)Best(net.Logits(0));
  }
  net.Synchronize();
  std::printf("prefill panel check PASS (rows=256,257)\n");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string_view option=argc==3 ? argv[2] : "";
  const bool run_original=argc==2 || option=="--original";
  const bool run_heldout=argc==2 || option=="--heldout";
  const bool run_prefill=option=="--prefill";
  if ((!run_original && !run_heldout && !run_prefill) || std::string_view(argv[1]).starts_with("--")) {
    std::fprintf(stderr,"usage: nemochonk_kld_gpu CHECKPOINT [--original|--heldout|--prefill]\n");
    return 2;
  }
  try {
    Require(crucible::SetRuntimeMemoryDefaults(),"cannot configure HIP memory defaults");
    Example original[]={{"original/math",math,48},{"original/prose",prose,128}};
    // Cap each domain at 72 rows. Even with early EOS, a passing set needs at least 40 from each.
    Example ood[]={{"heldout/code",heldout::code,72},{"heldout/prose",heldout::prose,72},
                   {"heldout/json",heldout::json,72},{"heldout/math",heldout::math,72}};
    // Prompts of 128 tokens or more use the panel products. Only one held-out
    // prompt is that long. Join them for a full scan tile and a partial one.
    std::vector<int> joined{1};
    while (joined.size()<1024)
      for (const auto& e:ood) joined.insert(joined.end(),e.prompt.begin()+1,e.prompt.end());
    const std::span<const int> text(joined);
    Example panels[]={{"prefill/411",text.first(411),72},{"prefill/640",text.first(640),72},
                      {"prefill/1024",text.first(1024),72}};
    Score reference, held_out, prefill;
    // The reference must always use the original checkpoint. The production
    // loader rejects an explicit sidecar combined with exact inference.
    const char* dir=std::getenv("CRUCIBLE_NEMO_TRUNK");
    const std::string sidecar=dir ? dir : "";
    const bool use_sidecar=dir!=nullptr;
    for (bool exact:{true,false}) {
      if (use_sidecar) {
        const int rc=exact ? unsetenv("CRUCIBLE_NEMO_TRUNK") : setenv("CRUCIBLE_NEMO_TRUNK",sidecar.c_str(),1);
        Require(rc==0,"cannot configure trunk comparison");
      }
      Require(setenv("CRUCIBLE_EXACT",exact ? "1" : "0",1)==0 && crucible::NumericsExact()==exact,"mode error");
      Network net(argv[1],kNemoContext);
      std::printf("loaded exact=%d workspace=%zu\n",exact,sizeof(Workspace));
      std::fflush(stdout);
      if (run_original) for (auto& e:original) Replay(net,e,exact,reference);
      if (run_heldout) for (auto& e:ood) Replay(net,e,exact,held_out);
      if (run_prefill) for (auto& e:panels) Replay(net,e,exact,prefill);
      if (run_prefill && !exact) CheckPrefillPanel(net,text);
      if (run_original) CheckInterruptedPass(net);
    }
    if (run_original) reference.Report("original");
    if (run_heldout) held_out.Report("heldout");
    if (run_prefill) prefill.Report("prefill");
    // A changed dispatch can improve mean KL while losing a top-1 match.
    // Q8 routed_expert_down_proj baselines: default 0.011542 (153/162, heldout 0.010712),
    // full-k54 0.009645 (155/162, heldout 281/288).
    if (run_original) Require(reference.rows==162 && reference.Mean()<=0.0130 && reference.matches>=151,
                              "Nano reference accuracy gate failed");
    if (run_heldout) Require(held_out.rows>=256 && held_out.Mean()<=0.020,"Nano held-out accuracy gate failed");
    // Joined prompts change topic often. The stock weights measure 0.030 here.
    if (run_prefill) Require(prefill.rows>=128 && prefill.Mean()<=0.040,"Nano prefill accuracy gate failed");
  } catch (const std::exception& e) {
    std::fprintf(stderr,"KLD: %s\n",e.what());
    return 1;
  }
}
