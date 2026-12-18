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

// Lay out the main path first. Only the last physical row can be a
// sibling. All its ancestors are contiguous, even after a partial commit.
struct TreeFork {
  int parent=-1, leaf=-1;
  bool Branched() const { return leaf>=0; }
  int Parent(int row) const { return row==leaf ? parent : row-1; }
  int Depth(int row) const { return Parent(row)+1; }
  int Child(std::span<const int> input,int row,int token) const {
    if (row+1<int(input.size()) && row+1!=leaf && input[row+1]==token) return row+1;
    if (row==parent && input[leaf]==token) return leaf;
    return -1;
  }
  // Dense attention indexes by logical rank. Replace the sibling's
  // missing ancestors with its own KV, then pad, never leave an inner hole.
#ifdef __HIPCC__
  __host__ __device__
#endif
  int Key(int row,int rank) const {
    if (row!=leaf || rank<=parent) return rank;
    return rank==parent+1 ? leaf : -1;
  }
};

struct DraftPair {
  int first=-1, second=-1;
  float lead=0, mass=0;
  bool Split() const { return second>=0 && lead<1.5f && mass>=.85f; }
};

// Use the two highest *perturbed* scores, but measure their combined
// probability before adding noise. Neither packet order nor block boundaries
// can hide the runner-up. The target sampler never uses these probabilities.
inline DraftPair RankDraft(const Packet& p,Race race,int position) {
  if (p.count<=0 || p.count>Packet::capacity) return {};
  double peak=-INFINITY;
  for (int i=0;i<p.count;++i) peak=std::max(peak,double(p.items[i].value));
  double mass=0;
  struct Entry { int id=-1; double score=-INFINITY, weight=0; } first,second;
  auto better=[](Entry a,Entry b) { return a.score>b.score || (a.score==b.score && a.id<b.id); };
  for (int i=0;i<p.count;++i) {
    const auto [id,value]=p.items[i];
    const double logp=(value-peak)/race.temperature;
    const double u=sampling::KeyedUniform(race.seed,position,id);
    const Entry item{id,logp-std::log(-std::log(u)),std::exp(logp)};
    mass+=item.weight;
    if (better(item,first)) { second=first; first=item; }
    else if (better(item,second)) second=item;
  }
  if (!(mass>0) || first.id<0) return {};
  return {first.id,second.id,float(first.score-second.score),float((first.weight+second.weight)/mass)};
}

struct TreeWindow {
  std::array<int,4> tokens{};
  int count=1;
  TreeFork fork{};
  std::span<const int> Input() const { return {tokens.data(),size_t(count)}; }
  void Append(int id) { tokens[count++]=id; }
  void Split(int parent,int id) { fork={parent,count}; Append(id); }
};

// On 1,008 sampled frontiers, a close first race was often diffuse. Buy
// a sibling only for a concentrated pair. Otherwise use the linear policy,
// dropping low-mass guesses as the cost of another target row increases.
template<class Propose>
TreeWindow PlanTree(int root,Propose propose) {
  TreeWindow w;
  w.tokens[0]=root;
  const auto a=propose(0,root);
  if (a.first<0 || (a.lead<2 && a.mass<.25f)) return w;
  w.Append(a.first);
  if (!a.Split() && a.lead<2) return w;
  const auto b=propose(1,a.first);
  if (a.Split()) {
    if (b.first>=0 && b.lead>=1 && b.mass>=.5f) w.Append(b.first);
    w.Split(0,a.second);
    return w;
  }
  if (b.first<0 || (b.lead<2 && b.mass<.5f)) return w;
  w.Append(b.first);
  if (b.Split()) w.Split(1,b.second);
  else if (std::min(a.lead,b.lead)>=3) {
    const auto c=propose(2,b.first);
    if (c.first>=0 && (c.lead>=2 || c.mass>=.75f)) w.Append(c.first);
  }
  return w;
}
}  // namespace crucible::nemochonk
