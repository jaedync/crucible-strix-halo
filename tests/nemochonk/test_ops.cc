#include "../../engine/model/nemochonk/ops.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <numeric>
using namespace crucible::nemochonk;
static void CheckRouteWidths() {
  std::array<float,2*kExperts> logits{};
  std::array<float,kExperts> bias{};
  bias[511]=1;
  logits[511]=-2;
  logits[kExperts+42]=2;
  std::array<int,2*kTop> stock;
  std::array<float,2*kTop> native;
  CpuOps::Route(stock.data(),native.data(),logits.data(),bias.data(),2);
  for (int k=1;k<=32;++k) for (bool alpha : {false,true}) {
    std::array<int,65> ids{};
    std::array<float,65> weights{};
    ids[2*k]=-1;
    CpuOps::Route(ids.data(),weights.data(),logits.data(),bias.data(),2,{k,alpha});
    assert(ids[2*k]==-1 && weights[2*k]==0);
    for (int r=0;r<2;++r) {
      auto expected=[&](int i) { return !i ? 511 : r && i==1 ? 42 : i-1-r; };
      auto score=[&](int i) { return 1.f/(1.f+std::exp(-logits[r*kExperts+expected(i)])); };
      float denom=0;
      for (int i=0;i<(alpha ? kTop : k);++i) denom+=score(i);
      for (int i=0;i<k;++i) {
        const int j=r*k+i;
        assert(ids[j]==expected(i) && weights[j]==score(i)/denom*3.16f);
        if (k==kTop) assert(ids[j]==stock[j] && std::bit_cast<unsigned>(weights[j])==std::bit_cast<unsigned>(native[j]));
      }
    }
    std::array<float,64> values{};
    values[k-1]=2;
    values[2*k-1]=3;
    float mixed[2];
    CpuOps::Mix(mixed,values.data(),weights.data(),1,2,k);
    assert(mixed[0]==RoundBf(2*weights[k-1]) && mixed[1]==RoundBf(3*weights[2*k-1]));
  }
}

int main() {
  CheckRouteWidths();
  assert(RoundBf(1.00390625f) == 1.f && RoundBf(1.01171875f) == 1.015625f);
  float streams[12] = {1,2,3,4,5,6, 1,1,1,1,1,1};
  float input[4] = {1,1,0,0}, out[4];
  uint16_t logit[3] = {}, weight[2] = {0x3f80, 0x3f80};
  CpuOps::Read(out, streams, logit, 2, 2);
  assert(out[0] == 4.5f && out[1] == 6.f && out[3] == 1.5f);
  CpuOps::Write(streams, input, logit, logit, 2, 2);
  for (int i=0;i<6;++i) assert(streams[i] == RoundBf(0.95f * float(i+1) + 1.f));
  assert(streams[11] == RoundBf(.95f));
  CpuOps::Norm(out, input, weight, nullptr, 2, 2);
  assert(out[0] == 1 && out[2] == 0);
  float x[] = {1,7,-3,5};
  CpuOps::Norm(x, x, weight, weight, 2, 2);
  assert(std::abs(x[0]) < 1e-6f && x[1] == 2 && std::abs(x[2]) < 1e-6f && x[3] == 2);
  std::array<float,3072> row;
  std::array<uint16_t,3072> gamma;
  gamma.fill(0x3f80);
  for (size_t i=0; i<row.size(); ++i) row[i] = i%2 ? 107.f/1024 : 1.f;
  CpuOps::Norm(row.data(),row.data(),gamma.data(),nullptr,1,3072);
  assert(row[1] == .146484375f);
  float act[] = {-10,0,16,128};
  CpuOps::Activate(act, 4);
  assert(act[0] == 0 && act[1] == 0 && act[3] == 256);
  assert(act[2] == RoundBf(std::pow(16*std::tanh(1.f),2)));
  std::array<float,512> scores{}, bias{};
  scores[511] = -2;
  bias[511] = 1;
  int ids[10];
  float weights[10];
  CpuOps::Route(ids, weights, scores.data(), bias.data());
  assert(ids[0] == 511 && ids[1] == 0 && ids[9] == 8);
  assert(std::abs(std::accumulate(weights,weights+10,0.f)-3.16f) < 1e-6f);
  assert(std::abs(weights[0]/weights[1] - 2.f/(1.f+std::exp(2.f))) < 1e-6f);
  // These BF16 boundary cases distinguish the routed path from the shared FFN.
  float routed[] = {1.1484375f};
  CpuOps::Activate(routed,1,true);
  assert(routed[0] == RoundBf(std::pow(RoundBf(16*std::tanh(1.1484375f/16)),2)));
  uint16_t gain[] = {0x3f82,0x3f82};
  float pair[] = {1.f,2.f}, delta[] = {1.f/256,-1.f/256};
  CpuOps::Norm(out,pair,gain,nullptr,1,2,true);
  assert(out[0] == .64453125f);
  CpuOps::Add(out,pair,delta,2,false);
  CpuOps::Norm(out,out,weight,nullptr,1,2,true);
  assert(out[0] == .63671875f);
  float prior[] = {-1,-1,-1};
  CpuOps::Add(out,pair,delta,1,false);
  CpuOps::Write(prior,out,logit,logit,1,1);
  assert(prior[0] == .053955078125f);
  // The second row has a different winner and reads only its own ten outputs.
  std::array<float,2*kExperts> batch{};
  bias.fill(0);
  batch[511] = 1;
  batch[kExperts+42] = 2;
  int routes[2*kTop];
  float factors[2*kTop];
  CpuOps::Route(routes,factors,batch.data(),bias.data(),2);
  assert(routes[0] == 511 && routes[kTop] == 42 && routes[kTop+1] == 0);
  float values[2*kTop*2] = {1,2};
  values[(kTop+1)*2] = 7;
  CpuOps::Mix(out,values,factors,2,2);
  assert(out[0] == RoundBf(factors[0]) && out[1] == RoundBf(2*factors[0]));
  assert(out[2] == RoundBf(7*factors[kTop+1]) && out[3] == 0);
  float experts[20] = {2,4};
  CpuOps::Mix(out, experts, weights, 2);
  assert(out[0] == RoundBf(2*weights[0]) && out[1] == RoundBf(4*weights[0]));
}
