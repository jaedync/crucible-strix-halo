// SPDX-License-Identifier: Apache-2.0
// Opt-in full-vocabulary comparison. Only one checkpoint lives on the GPU at a time.
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/nemochonk/forward.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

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

struct Example {
  std::span<const int> prompt;
  int limit;
  std::vector<int> tokens;
  std::vector<float> logits;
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

void Replay(Network& net, Example& e, bool exact, double& total, int& matches) {
  net.Reset();
  int pos=0;
  auto input=e.prompt;
  double sum=0;
  int hits=0;
  e.tokens.reserve(e.limit);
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
  std::printf("prompt=%zu rows=%zu KLD=%.17g top1=%d\n",e.prompt.size(),e.tokens.size(),sum/e.tokens.size(),hits);
  total+=sum;
  matches+=hits;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc!=2) return 2;
  try {
    Require(crucible::SetRuntimeMemoryDefaults(),"cannot configure HIP memory defaults");
    Example cases[]={{math,48,{},{}},{prose,128,{},{}}};
    double sum=0;
    int matches=0;
    for (bool exact:{true,false}) {
      Require(setenv("CRUCIBLE_EXACT",exact ? "1" : "0",1)==0 && crucible::NumericsExact()==exact,"mode error");
      Network net(argv[1],kNemoContext);
      std::printf("loaded exact=%d workspace=%zu\n",exact,sizeof(Workspace));
      std::fflush(stdout);
      for (auto& e:cases) Replay(net,e,exact,sum,matches);
    }
    const auto rows=cases[0].tokens.size()+cases[1].tokens.size();
    Require(rows>=64 && std::isfinite(sum),"insufficient valid logit rows");
    std::printf("KL(exact||runtime) nats=%.17g top1=%d/%zu (%.10f%%) vocab=%d\n",sum/rows,matches,rows,100.*matches/rows,kVocab);
    // A changed dispatch can improve mean KL while losing a top-1 match.
    Require(rows==162 && sum/rows<=0.0115 && matches>=157,"Nano reference accuracy gate failed");
  } catch (const std::exception& e) {
    std::fprintf(stderr,"KLD: %s\n",e.what());
    return 1;
  }
}
