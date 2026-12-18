#pragma once
#include "../../layers/keyed_noise.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace crucible::nemochonk {
// A draft and its target race with the same noise at each absolute position.
// Only the target draw can emit a token. A zero temperature disables the race.
struct Race {
  double temperature = 0, margin = 0;
  uint64_t seed = 0;
  // Only an unmodified greedy or compact min-p draw can skip logits.
  bool screen = false;
};
struct Packet {
  static constexpr int capacity = 1024;
  int count;
  struct Item { int id; float value; } items[capacity];
};

inline constexpr int kTreeDepth=5;
// A depth of three retains the four-row ABI limit. Deeper requests
// reserve two extra target rows, not two extra emitted tokens.
inline constexpr int TreeRows(int depth) { return 1+depth+(depth>3 ? 2 : 0); }

// The spine comes first. Up to two terminal siblings follow it. Both
// parents are on the spine, so every commit needs at most one row move.
struct TreeFork {
  int parent=-1, leaf=-1, second=-1;  // second is the parent of leaf+1
  bool operator==(const TreeFork&) const = default;
  bool Branched() const { return leaf>=0; }
  bool Lateral(int row) const { return Branched() && row>=leaf; }
#ifdef __HIPCC__
  __host__ __device__
#endif
  int Parent(int row) const {
    return leaf<0 || row<leaf ? row-1 : row==leaf ? parent : second;
  }
  int Depth(int row) const { return Parent(row)+1; }
  int Child(std::span<const int> input,int row,int token) const {
    if (row+1<int(input.size()) && !Lateral(row+1) && input[row+1]==token) return row+1;
    if (row==parent && input[leaf]==token) return leaf;
    if (row==second && input[leaf+1]==token) return leaf+1;
    return -1;
  }
  // Dense attention indexes by logical rank. Replace the sibling's
  // missing ancestors with its own KV, then pad, never leave an inner hole.
#ifdef __HIPCC__
  __host__ __device__
#endif
  int Key(int row,int rank) const {
    if (leaf<0 || row<leaf || rank<=Parent(row)) return rank;
    return rank==Parent(row)+1 ? row : -1;
  }
};

struct DraftPair {
  int first=-1, second=-1;
  float primary=0, alternate=0;
};

// The target shares the draft noise, so rank *perturbed* scores. Temper
// the race to estimate the chance of agreement, with less confidence at
// greater depth. The target sampler never uses these estimates.
inline DraftPair RankDraft(const Packet& p,Race race,int position,int step) {
  if (p.count<=0 || p.count>Packet::capacity) return {};
  double peak=-INFINITY;
  for (int i=0;i<p.count;++i) peak=std::max(peak,double(p.items[i].value));
  double mass=0;
  struct Entry { int id=-1; double score=-INFINITY, weight=0; } first,second;
  auto better=[](Entry a,Entry b) { return a.score>b.score || (a.score==b.score && a.id<b.id); };
  for (int i=0;i<p.count;++i) {
    const auto [id,value]=p.items[i];
    double score=value-peak;
    if (race.temperature>0) {
      const double u=sampling::KeyedUniform(race.seed,position,id);
      score=score/race.temperature-std::log(-std::log(u));
    }
    const Entry item{id,score,std::exp((.7-.1*step)*score)};
    mass+=item.weight;
    if (better(item,first)) { second=first; first=item; }
    else if (better(item,second)) second=item;
  }
  if (!(mass>0) || first.id<0) return {};
  return {first.id,second.id,float(first.weight/mass),float(second.weight/mass)};
}

struct TreeWindow {
  std::array<int,TreeRows(kTreeDepth)> tokens{};
  int count=1;
  TreeFork fork{};
  std::span<const int> Input() const { return {tokens.data(),size_t(count)}; }
  void Append(int id) { tokens[count++]=id; }
  void Split(int parent,int id) {
    if (fork.Branched()) fork.second=parent;
    else fork={parent,count};
    Append(id);
  }
  bool Valid() const {
    if (!fork.Branched()) return fork==TreeFork{} && count>=1 && count<=kTreeDepth+1;
    const int spine=fork.leaf;
    auto valid=[&](int p) { return p>=0 && p<=1 && p+1<spine; };
    return spine>=2 && spine<=kTreeDepth+1 && valid(fork.parent) &&
        (fork.second==-1 ? count==spine+1 :
         count==spine+2 && valid(fork.second) && fork.second!=fork.parent);
  }
};

// Eight sampled requests took about 14 ms/token. Another target row
// cost about 3 ms. Score each node by the chance of reaching it. A sibling
// reuses a draft score. Extending the chain also costs a draft pass.
template<class Propose>
TreeWindow PlanTree(int root,Propose propose,int depth=3,int budget=4) {
  TreeWindow w;
  w.tokens[0]=root;
  budget=std::min(budget,int(w.tokens.size()));
  depth=std::min({depth,kTreeDepth,budget-1});
  if (depth<1) return w;
  const auto a=propose(0,root);
  constexpr float first=.25f, extend=.45f, extra=.22f;
  if (a.primary<first) return w;
  w.Append(a.first);
  const auto b=depth>=2 && a.primary>=extend ? propose(1,a.first) : DraftPair{};
  float path=a.primary*b.primary;
  if (path<extra) {
    if (w.count<budget && a.alternate>=first) w.Split(0,a.second);
    return w;
  }
  w.Append(b.first);
  const float child=a.primary*b.alternate, side=std::max(a.alternate,child);
  // A late step is useful only when every preceding draft agrees. Keep
  // the final row for a better sibling if the two paths compete for it.
  for (int j=2;j<depth && path>=extend;++j) {
    const bool last=w.count+1==budget;
    if (last && path*.5f<side) break;
    const auto next=propose(j,w.tokens[w.count-1]);
    path*=next.primary;
    if (path<extra || (last && path<side)) break;
    w.Append(next.first);
  }
  auto branch=[&](int parent) {
    if (w.count<budget && (parent ? child : a.alternate)>=extra)
      w.Split(parent,parent ? b.second : a.second);
  };
  const int best=child>=a.alternate;
  branch(best);
  if (depth>3) branch(1-best);
  return w;
}
}  // namespace crucible::nemochonk
