// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../engine/model/nemochonk/schema.h"

namespace routed_test {
using namespace crucible::nemochonk;
using Routes=std::vector<MoeRoute>;

template<class Check> void Cases(Check check) {
  constexpr int full=kExactChunk*kMaxRouteK;
  for (int m:{1,2,4,6,8,16,32}) {
    for (int k:{1,8,10,12,16,24,32})
      for (bool alpha:{false,true}) check(Routes(m,{k,alpha}),full);
    Routes mixed;
    constexpr int widths[]={10,10,12,14,16,20,24,12};
    for (int i=0;i<m;++i) mixed.push_back({widths[i%8],bool(i%2)});
    check(mixed,full);
    check(mixed,32);  // Exactly full first chunk at row 3, then partial chunks.
  }
  Routes every;
  for (int k=1;k<=kMaxRouteK;++k) every.push_back({k,bool(k%2)});
  check(every,full);
  check(every,63);
  check(Routes(32,{32,true}),511);
  check(Routes(32,{32,false}),512);
  for (int rows:{3,5,7,9,17,31,129}) check(Routes(rows,{1,true}),full);
}

// The first expert spans every row. Rotate the other ranks, including ties,
// to separate the input row, the rank and the position in the permutation.
inline std::vector<float> Logits(int rows) {
  std::vector<float> result(rows*kExperts);
  for (int r=0;r<rows;++r) for (int e=0;e<kExperts;++e)
    result[r*kExperts+e]=e==0 ? 7.f : 2.f-float(((e+17*r)%kExperts)/2)/16.f;
  // For k=10, adding the dynamic denominator epsilon would change every weight.
  if (rows==2) std::fill_n(result.begin()+kExperts,kExperts,-60.f);
  return result;
}
inline std::vector<float> Bias() {
  std::vector<float> bias(kExperts);
  for (int i=0;i<kExperts;++i) bias[i]=float(i%7)/512.f;
  return bias;
}
}  // namespace routed_test
