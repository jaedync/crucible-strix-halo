// SPDX-License-Identifier: Apache-2.0
// Exercise every physical leaf against scalar decode. Synthetic tokens only.
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "../../engine/model/nemochonk/forward.h"
#include "../../engine/runtime/sampling.h"
#include <cstdio>
#include <cstring>

namespace {
using namespace crucible::nemochonk;

void Exercise(Network& net,int pos,MoeRoute route={}) {
  std::vector<int> prefix(pos,1460);
  prefix.front()=1;
  net.Reset();
  net.SetRace({1.,std::log(.005)-1e-6,42,true});
  net.Prefill(prefix,0,1,true);
  std::vector<uint8_t> saved(net.SnapshotBytes(pos,true));
  net.Transfer(pos,saved.data(),false,true);
  auto restore=[&] {
    net.Transfer(pos,saved.data(),true,true);
    net.Readout();
  };
  int rows=0,commits=0;
  struct Case { int count; TreeFork fork; };
  auto two_branch = []() {
    TreeFork f;
    f.branched = true;
    // [0 -> 1 -> 2 -> 3] + [0 -> 4 -> 5]
    f.parent[4] = 0;
    f.parent[5] = 4;
    return f;
  }();
  auto wide_two_branch = []() {
    TreeFork f;
    f.branched = true;
    // [0 -> 1 -> 2] + [0 -> 3 -> 4] + [1 -> 5]
    f.parent[3] = 0;
    f.parent[4] = 3;
    f.parent[5] = 1;
    return f;
  }();
  const Case cases[] = {
      {3, TreeFork::Legacy(0,2)},
      {4, TreeFork::Legacy(0,3)},
      {4, TreeFork::Legacy(1,3)},
      {6, TreeFork::Legacy(0,4,1)},
      {7, TreeFork::Legacy(1,5,0)},
      {8, TreeFork::Legacy(0,6,1)},
      {8, TreeFork::Legacy(1,6,0)},
      {6, two_branch},
      {6, wide_two_branch},
  };
  for (const auto& [count, fork] : cases) {
    TreeWindow window{{1032,1050,1043,1418,1034,1055,1077,1110},count,fork};
    const auto input=window.Input();
    for (int last=-1;last<window.count;++last) {
      restore();
      // The first draft always writes the KV row at pos-1. Later draft
      // predictions can be wrong. Force both accepted and rejected siblings.
      net.Propose(input[0],pos,3);
      std::vector<float> raw;
      struct Cancel {};
      try {
        net.VerifyTree(pos,window,route,[&](int,int,std::span<const int> tokens,TreeFork plan) {
          Require(plan==fork && tokens.size()==input.size(),"tree changed");
          if (last<0) throw Cancel{};
          for (int j=0;j<window.count;++j) {
            auto row=net.Logits(j);
            raw.insert(raw.end(),row.begin(),row.end());
          }
          return last+1;
        });
        Require(last>=0,"tree ignored cancellation");
      } catch (const Cancel&) {
        Require(last<0 && !net.LogitRows(),"cancelled tree exposed logits");
        std::vector<uint8_t> cancelled(saved.size());
        net.Transfer(pos,cancelled.data(),false,true);
        Require(cancelled==saved,"cancelled tree changed the live prefix");
        continue;
      }
      int8_t path[kTreeMaxRows];
      const int kept=fork.Path(last,path)+1;
      Require(net.LogitRows()==kept,"rejected row visible");
      std::vector<uint8_t> expected(net.SnapshotBytes(pos+kept,true)),actual(expected.size());
      net.Transfer(pos+kept,actual.data(),false,true);
      auto check=[&](int j,int row) {
        const auto logits=net.Logits(row);
        if (std::memcmp(raw.data()+j*kVocab,logits.data(),kVocab*sizeof(float))) {
          std::fprintf(stderr,"pos=%d k=%d count=%d last=%d physical=%d logical=%d\n",
                       pos,route.top_k,count,last,j,row);
          throw std::runtime_error("tree logit mismatch");
        }
      };
      for (int j=0;j<kept;++j) check(path[j],j);
      restore();
      for (int j=0;j<kept;++j) {
        const int index=path[j];
        auto token=input.subspan(index,1);
        auto target=[&] { net.Target(token,pos+j,1); };
        if (route.top_k==kTop) target();
        else net.WithRoutes({&route,1},target);
        net.Commit(token,pos+j,true);
        check(index,0);
        ++rows;
      }
      net.Transfer(pos+kept,expected.data(),false,true);
      Require(actual==expected,"tree left a different GDP, anchor, KV or index prefix");
      ++commits;
    }
  }
  std::printf("pos=%d k=%d rows=%d commits=%d full-logit and full-state parity\n",pos,route.top_k,rows,commits);
}

// Issue #270: verify a lone active decoder on a non-zero slot of a 4-slot server
// matches a 1-slot server bit-for-bit across Tree MTP (depth=5), peer prefill
// clobbering a_->logits, 2-slot DecodeBatch, and solo AR (depth=0) transitions.
void ExerciseMultiSlotSingleActive(const char* ckpt) {
  std::vector<int> p0(62, 1460);
  p0.front() = 1;
  std::vector<int> p1(62, 1589);
  p1.front() = 1;
  auto pick = [](Network& net, int row, const Race& race, int pos) {
    if (race.temperature > 0) {
      const auto* p = net.Candidates(row);
      Require(p && p->count > 0 && p->count <= Packet::capacity, "missing candidates");
      std::vector<crucible::sampling::Candidate> cs;
      cs.reserve(p->count);
      for (int i = 0; i < p->count; ++i) cs.push_back({p->items[i].id, p->items[i].value});
      return crucible::sampling::FromCandidates(std::move(cs), {race.temperature, 0, 1, .005, race.seed})
          .KeyedSample(race.seed, size_t(pos));
    }
    const auto g = net.Greedy();
    Require(row < int(g.size()) && g[row] >= 0, "missing greedy");
    return g[row];
  };
  for (bool sampled : {false, true}) {
    const Race race = sampled ? Race{1., std::log(.005) - 1e-6, 77, true} : Race{0., 0., 77, true};
    auto run_steps = [&](Network& net, int target_slot, int peer_slot, int total_tokens) {
      std::vector<int> emitted;
      net.Select(target_slot);
      net.Reset();
      net.SetRace(race);
      net.Prefill(p0, 0, 1, true);
      int pos = int(p0.size());
      int last = pick(net, 0, race, pos);
      emitted.push_back(last);
      int peer_pos = 0, peer_last = 0;
      bool saw_peer_prefill = false, saw_two_slot_batch = false;
      bool saw_post_batch_solo_tree = false, saw_solo_ar = false;
      auto accept_slot = [&](int offset, std::span<const int> input, TreeFork fork, int& cur_pos, int& cur_last,
                             std::vector<int>* record) {
        int row = 0;
        for (;;) {
          const int tok = pick(net, offset + row, race, cur_pos + 1);
          cur_last = tok;
          ++cur_pos;
          if (record) record->push_back(tok);
          if (record && int(record->size()) >= total_tokens) break;
          const int next = fork.Child(input, row, tok);
          if (next < 0) break;
          row = next;
        }
        return row + 1;
      };
      int round = 0;
      while (int(emitted.size()) < total_tokens) {
        ++round;
        if (peer_slot >= 0 && round == 2) {
          // Peer prefill overwrites a_->logits; target_slot must keep its own prior intact.
          net.Select(peer_slot);
          net.Reset();
          net.SetRace(race);
          net.Prefill(p1, 0, 1, true);
          peer_pos = int(p1.size());
          peer_last = pick(net, 0, race, peer_pos);
          saw_peer_prefill = true;
        }
        if (peer_slot >= 0 && round == 4) {
          // Multi-slot 2-decoder pass, then return to solo decode on round 5.
          DecodeRow batch[2] = {
              {peer_slot, peer_last, peer_pos, 3, true, {}, {}},
              {target_slot, last, pos, 3, true, {}, {}},
          };
          net.DecodeBatch(batch, [&](int idx, int offset, std::span<const int> input, TreeFork fork) {
            if (idx == 0) return accept_slot(offset, input, fork, peer_pos, peer_last, nullptr);
            return accept_slot(offset, input, fork, pos, last, &emitted);
          });
          saw_two_slot_batch = true;
          continue;
        }
        // Solo step: depth=5 Tree MTP on most rounds, depth=0 AR on round 6.
        const int depth = (round == 6) ? 0 : std::min(5, total_tokens - int(emitted.size()));
        if (round == 5) saw_post_batch_solo_tree = true;
        if (round == 6) saw_solo_ar = true;
        DecodeRow solo[1] = {{target_slot, last, pos, depth, true, {}, {}}};
        net.DecodeBatch(solo, [&](int, int offset, std::span<const int> input, TreeFork fork) {
          return accept_slot(offset, input, fork, pos, last, &emitted);
        });
      }
      if (peer_slot >= 0) {
        Require(saw_peer_prefill && saw_two_slot_batch && saw_post_batch_solo_tree && saw_solo_ar,
                "multi-slot transition coverage incomplete");
      }
      return emitted;
    };
    std::vector<int> ref;
    {
      Network one(ckpt, 4096);
      one.Configure(1, false);
      ref = run_steps(one, 0, -1, 48);
    }
    Network four(ckpt, 4096);
    four.Configure(4, false);
    // Run Exercise on non-zero slot 2 directly too.
    if (!sampled) {
      four.Select(2);
      Exercise(four, 62);
    }
    const auto multi = run_steps(four, 2, 1, 48);
    Require(multi == ref, sampled ? "multi-slot solo sampled mismatch" : "multi-slot solo greedy mismatch");
    std::printf("multi-slot single-active parity PASS (sampled=%d, tokens=%zu)\n", int(sampled), multi.size());
  }
}

// R2-H2: verify non-exact M=8 (narrow) and M=9/16 (wide linear + wide branched tree)
// match serial M=1 decode bitwise across logits and target state, including the 2048->2049 boundary.
void ExerciseWideVerify(Network& net, int pos) {
  std::vector<int> prefix(pos, 1460);
  prefix.front() = 1;
  net.Reset();
  net.SetRace({1., std::log(.005) - 1e-6, 42, true});
  net.Prefill(prefix, 0, 1, true);
  std::vector<uint8_t> saved(net.SnapshotBytes(pos, false));
  net.Transfer(pos, saved.data(), false, false);
  auto restore = [&] {
    net.Transfer(pos, saved.data(), true, false);
    net.Readout();
  };

  float* wide_gdp_saved = nullptr;
  Require(hipMalloc(&wide_gdp_saved, dflash2_gpu::kWideGdpSavedBytes) == hipSuccess, "hipMalloc wide_gdp_saved");
  struct WideFree {
    float* ptr;
    ~WideFree() {
      if (ptr) (void)hipFree(ptr);
    }
  } wide_guard{wide_gdp_saved};

  const std::array<int, 16> pool = {
      1032, 1050, 1043, 1418, 1034, 1055, 1077, 1110, 1122, 1150, 1201, 1217, 1230, 1255, 1280, 1301};
  auto make_fork = [](int m, bool branched) {
    DFlashTreeFork f{};
    if (!branched) return f;
    f.branched = true;
    if (m == 8) {
      // [0..5] + [0 -> 6 -> 7]
      f.parent[6] = 0;
      f.parent[7] = 6;
    } else if (m == 9) {
      // [0..6] + [0 -> 7 -> 8]
      f.parent[7] = 0;
      f.parent[8] = 7;
    } else {
      // [0..9] + [0 -> 10 -> 11 -> 12] + [2 -> 13 -> 14 -> 15]
      f.parent[10] = 0;
      f.parent[11] = 10;
      f.parent[12] = 11;
      f.parent[13] = 2;
      f.parent[14] = 13;
      f.parent[15] = 14;
    }
    return f;
  };

  int cases_ok = 0;
  for (int m : {8, 9, 16}) {
    for (bool branched : {false, true}) {
      const DFlashTreeFork fork = make_fork(m, branched);
      const std::span<const int> input(pool.data(), size_t(m));
      const std::vector<int> leaves = branched ? std::vector<int>{m - 1, (m == 16 ? 9 : m - 3)}
                                               : std::vector<int>{m - 1};
      for (int last : leaves) {
        restore();
        std::vector<float> raw;
        net.VerifyWideTree(pos, input, fork, wide_gdp_saved,
                           [&](int, int, std::span<const int> toks, DFlashTreeFork plan) {
                             Require(plan == fork && toks.size() == input.size(), "wide tree changed");
                             for (int j = 0; j < m; ++j) {
                               auto row = net.Logits(j);
                               raw.insert(raw.end(), row.begin(), row.end());
                             }
                             return last + 1;
                           });
        int8_t path[crucible::dflash::kBlockRows];
        const int kept = fork.Path(last, path) + 1;
        Require(net.LogitRows() == kept, "wide tree rejected row visible");
        std::vector<uint8_t> expected(net.SnapshotBytes(pos + kept, false)), actual(expected.size());
        net.Transfer(pos + kept, actual.data(), false, false);
        auto check = [&](int phys, int row) {
          const auto logits = net.Logits(row);
          if (std::memcmp(raw.data() + size_t(phys) * kVocab, logits.data(), kVocab * sizeof(float))) {
            std::fprintf(stderr, "wide pos=%d m=%d branched=%d last=%d phys=%d row=%d\n", pos, m, int(branched), last,
                         phys, row);
            throw std::runtime_error("wide tree logit mismatch");
          }
        };
        for (int j = 0; j < kept; ++j) check(path[j], j);
        restore();
        for (int j = 0; j < kept; ++j) {
          const int idx = path[j];
          auto tok = input.subspan(idx, 1);
          net.Target(tok, pos + j, 1);
          net.Commit(tok, pos + j, false);
          check(idx, 0);
        }
        net.Transfer(pos + kept, expected.data(), false, false);
        Require(actual == expected, "wide tree left a different GDP, anchor, KV or index prefix");
        ++cases_ok;
      }
    }
  }
  std::printf("wide verify pos=%d M=8/9/16 linear+branched cases=%d full-logit and full-state parity PASS\n", pos,
              cases_ok);
}
}  // namespace

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  try {
    Require(crucible::SetRuntimeMemoryDefaults(),"cannot configure HIP memory defaults");
    Require(!crucible::NumericsExact(),"use default numerics for the sampled tree test");
    {
      Network net(argv[1],4096);
      net.Configure(1,false);
      // Cross a 64-entry index page and the first sparse-selection boundary.
      for (int pos:{62,2046,2110}) Exercise(net,pos);
      Exercise(net,62,{12,false});
      Exercise(net,2046,{32,true});
      for (int pos:{62,2046,2110}) ExerciseWideVerify(net,pos);
    }
    ExerciseMultiSlotSingleActive(argv[1]);
  } catch (const std::exception& e) {
    std::fprintf(stderr,"tree: %s\n",e.what());
    return 1;
  }
}
