#include "../../engine/model/nemochonk/flash_ops.h"
#include "../../engine/ffi/nemochonk_screen.h"
#include <cassert>
#include <random>
#include <numeric>
#include "../../engine/ffi/nemochonk_memory.h"

using namespace crucible::nemochonk;
namespace f = crucible::nemochonk::flash;

static void TestFlashDraw() {
  using namespace crucible::sampling;
  std::mt19937 rng(422);
  std::vector<float> row(kVocab, -INFINITY);
  PenaltyHistory history({}, 0, kVocab);
  history.Add(0);
  const auto check = [&](Options options = {}) {
    const auto draw = [&](bool fast) -> std::string {
      try {
        return std::to_string(fast ? screen_cert::DrawFlash(row, options, history, 19)
                                   : Draw(row, options, history, 19));
      } catch (const std::invalid_argument& error) {
        return error.what();
      }
    };
    assert(draw(true) == draw(false));
  };
  check();
  row.back() = -0.f;
  check();
  row[4095] = 0.f;
  row[4096] = -0.f;
  check();
  row[0] = 1.f;
  check({.presence_penalty = 2});
  check({.temperature = 0.7, .seed = 42});
  check({.top_k = -1});
  for (float bad : {NAN, INFINITY}) {
    row.back() = bad;
    check();
  }
  for (int trial = 0; trial < 32; ++trial) {
    for (float& v : row) v = float(int(rng() % 128) - 100);
    check();
  }
}

int main() {
  TestFlashDraw();
  for (bool draft : {false,true}) {
    crucible::ffi::SessionConfig config;
    config.slots = 4;
    config.fit = true;
    NemoPagedOptions opts;
    NemoLayout layout{true,draft};
    assert(layout.PagePayload() == (draft ? 580864u : 506880u));
    assert(layout.Checkpoint() == 65968128u);
    const uint64_t need = (1024*3+4)*layout.PageBudget();
    PlanNemoPool(config,3*65536,layout,0,need,need,0,opts);
    assert(opts.kv_max_segments == 3 && opts.kv_min_segments == 1);
    bool refused = false;
    try { PlanNemoPool(config,3*65536,layout,0,need-1,need,0,opts); }
    catch (const crucible::ffi::Failure&) { refused = true; }
    assert(refused);
  }
  // Startup fit cannot cap later pool growth or silently lower a requested floor.
  for (NemoLayout layout : {NemoLayout{false,true}, NemoLayout{true,false}, NemoLayout{true,true}}) {
    crucible::ffi::SessionConfig config;
    config.fit = false;
    config.slots = 2;
    const uint64_t available = (3*crucible::kKvDefaultPagesPerSegment+config.slots)*layout.PageBudget();
    NemoPagedOptions opts;
    PlanNemoPool(config,64,layout,0,available,available,0,opts);
    assert(opts.kv_min_segments == 1 && opts.kv_max_segments == 3);
    config.kv_min_segments = 3;
    PlanNemoPool(config,64,layout,0,available,available,0,opts);
    assert(opts.kv_min_segments == 3 && opts.kv_max_segments == 3);
    bool refused = false;
    try { PlanNemoPool(config,64,layout,0,available,available-1,0,opts); }
    catch (const crucible::ffi::Failure& e) { refused = e.Status() == CRUCIBLE_E_REFUSED; }
    assert(refused);
  }
  float logits[kExperts]{}, bias[kExperts]{}, mix[kTop]{};
  int ids[kTop]{};
  logits[0] = 2;
  bias[1] = 1; // sigmoid(2) < sigmoid(0)+1, but 2 > 0+1.
  f::Route(ids,mix,logits,bias,{});
  assert(ids[0] == 0 && ids[1] == 1 && ids[9] == 9);
  assert(std::abs(mix[0]/mix[1] - 2/(1+std::exp(-2.f))) < 1e-5f);
  assert(std::abs(std::accumulate(mix,mix+10,0.f)-3.16f)<1e-5f);
  for (int k : {1,15,2,25,35,5,6}) {
    std::vector<uint32_t> bits(8*8*crucible::TileDwords(k),0);
    f::Matrix a{128,128,k,reinterpret_cast<const uint8_t*>(bits.data()),nullptr,
                std::vector<uint16_t>(128,0x3c00),std::vector<uint16_t>(128,0x3c00)};
    float x[128]{1}, y[128]{};
    f::ProjectCpu(a,x,y);
    assert(std::abs(y[0] - 128*crucible::exl3_host::DecodeMul1State(0)) < 0.1f);
    assert(y[1] == 0.f);
  }
  uint8_t packed[16]{0x32}, scale[1]{127};
  float x[32]{1,2}, y[1]{};
  f::ProjectCpu({32,1,0,packed,scale,{},{}},x,y);
  assert(y[0] == 4.f);
  std::vector<float> q(5120), k(15360), v(7680), gate(2560), d(40), b(120), state(412160), out(2560);
  std::vector<uint16_t> conv(4*15360,0x3f80);
  state[(40*64-1)*128] = 1;
  d.back() = 100;
  cpu_gdp_heads<40,true>(out.data(),q.data(),k.data(),v.data(),gate.data(),d.data(),b.data(),
      conv.data(),conv.data(),conv.data(),conv.data(),conv.data(),conv.data(),state.data());
  assert(state[(40*64-1)*128] == gdp_detail::exp32(-20.f));
  std::vector<dsa_detail::Row<false>> rows(2049);
  std::vector<float> iq(1024), iw(8), keys(128), attn(8192), scratch(dsa_scratch_bytes(2049)/4);
  std::vector<uint32_t> scores(2049);
  keys[0]=1; iq[7*128]=1; iw[7]=1;
  rows.back().index.scale=dsa_detail::quantize(keys.data(),rows.back().index.codes);
  auto& work=*reinterpret_cast<dsa_detail::Work*>(scratch.data());
  dsa_detail::select<false,8>(work,scores.data(),rows.data(),nullptr,nullptr,2049,iq.data(),iw.data());
  assert(work.selected[2047]==2048 && work.selected[2046]==2046);
}
