// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <string>
#include <numeric>
#include <ostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace nano_kld {
// The loader validates the digest against the file it uploads. Never label a
// run with an environment path or a second read of the index.
inline std::string TrunkField(const std::string& digest) {
  if (digest.empty()) return R"("trunk":"stock")";
  return "\"trunk_digest\":\""+digest+"\"";
}

// Exact weights and a runtime sidecar are mutually exclusive. Keep the
// environment change local to the oracle passes in this single-threaded tool.
template<class F> void WithStockTrunk(F oracle) {
  constexpr auto name="CRUCIBLE_NEMO_TRUNK";
  const char* value=std::getenv(name);
  if (!value) return oracle();
  const std::string saved(value);
  if (unsetenv(name)) throw std::runtime_error("cannot disable runtime trunk");
  auto restore=[&] {
    if (setenv(name,saved.c_str(),1)) throw std::runtime_error("cannot restore runtime trunk");
  };
  try { oracle(); }
  catch (...) { restore(); throw; }
  restore();
}

struct Row {
  double kl, ref_nll, run_nll;
  bool top1, top5;
};

// Break ties by ascending ID, including a tie at the top-five boundary.
inline std::array<int,5> Top(std::span<const float> v) {
  std::array<int,5> ids{-1,-1,-1,-1,-1};
  for (int i=0;i<int(v.size());++i) {
    if (!std::isfinite(v[i])) throw std::runtime_error("nonfinite logits");
    if (ids.back()>=0 && v[i]<=v[ids.back()]) continue;
    int j=4;
    while (j>0 && (ids[j-1]<0 || v[i]>v[ids[j-1]])) {
      ids[j]=ids[j-1];
      --j;
    }
    ids[j]=i;
  }
  return ids;
}

inline Row Compare(std::span<const float> p, std::span<const float> q, int target) {
  if (p.size()!=q.size() || p.size()<5 || size_t(target)>=p.size())
    throw std::runtime_error("invalid logit row or target");
  const int best=Top(p)[0];
  const auto top=Top(q);
  const double a=p[best], b=q[top[0]];
  double sp=0, sq=0, diff=0;
  for (size_t i=0;i<p.size();++i) {
    const double x=p[i]-a, y=q[i]-b, w=std::exp(x);
    sp+=w;
    sq+=std::exp(y);
    diff+=w*(x-y);
  }
  const double kl=diff/sp+std::log(sq/sp);
  if (!std::isfinite(kl)) throw std::runtime_error("invalid divergence");
  return {std::max(0.,kl),std::log(sp)+(a-p[target]),std::log(sq)+(b-q[target]),
          best==top[0],std::find(top.begin(),top.end(),best)!=top.end()};
}

struct Stats {
  std::vector<double> kl;
  double ref=0, run=0;
  int top1=0, top5=0;
  void Add(Row r) {
    kl.push_back(r.kl);
    ref+=r.ref_nll;
    run+=r.run_nll;
    top1+=r.top1;
    top5+=r.top5;
  }
  double Mean() const { return std::accumulate(kl.begin(),kl.end(),0.)/kl.size(); }
  double Quantile(double p) const {
    auto sorted=kl;
    std::sort(sorted.begin(),sorted.end());
    const double index=p*(sorted.size()-1);
    return std::lerp(sorted[size_t(index)],sorted[size_t(std::ceil(index))],index-std::floor(index));
  }
  void Write(std::ostream& out) const {
    const double n=kl.size();
    if (!n || !std::isfinite(std::exp(ref/n)) || !std::isfinite(std::exp(run/n)))
      throw std::runtime_error("missing rows or invalid perplexity");
    out << "{\"rows\":" << kl.size() << ",\"mean_kl\":" << Mean()
        << ",\"median_kl\":" << Quantile(.5) << ",\"p95_kl\":" << Quantile(.95)
        << ",\"top1_pct\":" << 100.*top1/n << ",\"top5_pct\":" << 100.*top5/n
        << ",\"reference_nll\":" << ref/n << ",\"reference_ppl\":" << std::exp(ref/n)
        << ",\"runtime_nll\":" << run/n << ",\"runtime_ppl\":" << std::exp(run/n) << '}';
  }
};

constexpr int kBoundary=2048;
// The exact Huffman head supports fewer simultaneous rows than the logit buffer.
constexpr int kReplayRows=4;
struct Scores {
  Stats all, before, after;
  void Add(int pos, Row r) {
    all.Add(r);
    (pos<=kBoundary ? before : after).Add(r);
  }
  bool Pass(double limit) const {
    return all.Mean()<=limit && before.Mean()<=limit && after.Mean()<=limit;
  }
  void Write(std::ostream& out) const {
    out << "\"all\":";
    all.Write(out);
    out << ",\"pos_le_2048\":";
    before.Write(out);
    out << ",\"pos_gt_2048\":";
    after.Write(out);
  }
};

// pos is the number of visible tokens, also the index of the next label.
// Split on context length, never on the last position of a whole chunk.
template<class Model, class Callback>
void Replay(Model& net, std::span<const int> ids, Callback consume) {
  net.Reset();
  const int count=int(ids.size())-1;
  for (int start=0;start<count;start+=kReplayRows) {
    const int rows=std::min(kReplayRows,count-start);
    auto input=ids.subspan(start,rows);
    net.Target(input,start,rows);
    net.Commit(input,start,false);
    if (net.LogitRows()!=rows) throw std::runtime_error("missing teacher-forced rows");
    for (int r=0;r<rows;++r) {
      const int pos=start+r+1;
      consume(pos,ids[pos],net.Logits(r));
    }
  }
}
}  // namespace nano_kld
