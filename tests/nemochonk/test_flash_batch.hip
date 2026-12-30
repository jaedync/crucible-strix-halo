// SPDX-License-Identifier: Apache-2.0
// Live test. Link with the same linear, GDP and DSA objects as test_flash_mixers.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/nemochonk/flash_gpu.h"
#include "../../engine/runtime/sampling.h"
#include "kld_heldout.h"
#include <iostream>

namespace {
using namespace crucible::nemochonk;
using Net=flash::Decoder<flash::Gpu,flash::GpuExecution>;
constexpr int kOutput=12;
struct Trace {
  std::vector<int> ids;
  std::vector<std::string> logits;
  std::string snapshot, target;
  bool operator==(const Trace&) const = default;
};
std::string Digest(const void* data,size_t bytes) {
  crucible::Sha256 hash;
  hash.Update(static_cast<const uint8_t*>(data),bytes);
  return hash.HexDigest();
}
int Sample(std::span<const float> logits,int slot,int pos) {
  crucible::sampling::Options opts;
  opts.temperature=0.8;
  opts.top_k=40;
  opts.top_p=0.95;
  opts.seed=901+slot;
  return crucible::sampling::FromLogits(logits,opts).KeyedSample(opts.seed,pos);
}
std::vector<int> Prompt(int slot) {
  const std::array<std::span<const int>,4> source{heldout::prose,heldout::code,heldout::math,heldout::json};
  const auto tokens=source[slot%4];
  const int length=slot==0?2045:slot==1?63:int(tokens.size())-slot;
  std::vector<int> ids;
  while (int(ids.size())<length) ids.insert(ids.end(),tokens.begin(),tokens.end());
  ids.resize(length);
  return ids;
}
Trace Finish(Net& net,int slot,int end,Trace trace) {
  net.Select(slot);
  std::vector<uint8_t> state(net.SnapshotBytes(end,true));
  net.Transfer(end,state.data(),false,true);
  trace.snapshot=Digest(state.data(),state.size());
  state.resize(net.SnapshotBytes(end,false));
  net.Transfer(end,state.data(),false,false);
  trace.target=Digest(state.data(),state.size());
  return trace;
}
void Prepare(Net& net,int slot,std::span<const int> ids) {
  net.Select(slot);
  net.Reset();
  int pos=0;
  while (!ids.empty()) {
    const auto block=ids.first(std::min(ids.size(),size_t(net.PassRows())));
    net.Prefill(block,pos,block.size()==ids.size(),true);
    pos+=int(block.size());
    ids=ids.subspan(block.size());
  }
}
void Check(Net& net,int n,int depth,const std::vector<Trace>& oracle,
           std::vector<std::vector<uint8_t>>& initial,const std::vector<int>& root,bool mixed=false) {
  std::vector<Trace> result(n);
  std::vector<int> next=root,pos(n);
  for (int i=0;i<n;i++) {
    pos[i]=int(Prompt(i).size());
    net.Select(i);
    net.Transfer(pos[i],initial[i].data(),true,true);
  }
  int rejected=0, passes=0;
  for (;;) {
    std::vector<DecodeRow> rows;
    for (int i=0;i<n;i++) {
      int slot=(passes+i)%n, left=kOutput-int(result[slot].ids.size());
      const bool mtp=!mixed || slot%2==0;
      if (left) rows.push_back({slot,next[slot],pos[slot],mtp?std::min(depth,left-1):0,mtp});
    }
    if (rows.empty()) break;
    ++passes;
    net.DecodeBatch(rows,[&](int index,int first,std::span<const int> input,TreeFork fork) {
      Require(!fork.Branched(),"unexpected Flash fork");
      const auto slot=rows.at(index).slot;
      int kept=0;
      auto& trace=result[slot];
      do {
        auto scores=net.Logits(first+kept);
        trace.ids.push_back(input[kept++]);
        trace.logits.push_back(Digest(scores.data(),scores.size_bytes()));
        next[slot]=Sample(scores,slot,++pos[slot]);
      } while (kept<int(input.size()) && input[kept]==next[slot]);
      rejected+=int(input.size())-kept;
      return kept;
    });
  }
  for (int i=0;i<n;i++) {
    const auto got=Finish(net,i,pos[i],std::move(result[i]));
    Require(got.ids==oracle[i].ids,"seeded Flash token mismatch");
    Require(got.logits==oracle[i].logits,"Flash logit bits differ");
    Require(got.target==oracle[i].target,"Flash target state differs");
    if (!mixed || i%2==0) Require(got.snapshot==oracle[i].snapshot,"Flash committed draft state differs");
  }
  std::cout<<"exact C="<<n<<" depth="<<depth<<" mixed="<<mixed<<" rows="<<n*kOutput<<" passes="<<passes
           <<" rejected="<<rejected<<std::endl;
}
}  // namespace

int main(int argc,char** argv) try {
  Require(argc==3,"expected CHECKPOINT MTP");
  Require(crucible::SetRuntimeMemoryDefaults(),"memory defaults");
  Net net(2112,true,std::string(argv[1]),true,std::string(argv[2]),std::string{});
  net.Configure(8,false);
  std::vector<std::vector<uint8_t>> initial(8);
  std::vector<Trace> oracle;
  std::vector<int> root(8);
  for (int i=0;i<8;i++) {
    auto ids=Prompt(i);
    Prepare(net,i,ids);
    int pos=int(ids.size());
    int token=root[i]=Sample(net.Logits(0),i,pos);
    initial[i].resize(net.SnapshotBytes(pos,true));
    net.Transfer(pos,initial[i].data(),false,true);
    Trace trace;
    for (int j=0;j<kOutput;j++) {
      trace.ids.push_back(token);
      net.Prefill({&token,1},pos++,1,true);
      auto scores=net.Logits(0);
      trace.logits.push_back(Digest(scores.data(),scores.size_bytes()));
      token=Sample(scores,i,pos);
    }
    oracle.push_back(Finish(net,i,pos,std::move(trace)));
    std::cout<<"oracle="<<i<<" state="<<oracle.back().snapshot<<std::endl;
  }
  for (int c=1;c<=8;c++) for (int depth : {0,1,2,3}) Check(net,c,depth,oracle,initial,root);
  Check(net,8,3,oracle,initial,root,true);
  return 0;
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
