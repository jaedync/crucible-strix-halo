#include "../../engine/model/nemochonk/flash_forward.h"
#include "../../engine/model/nemochonk/flash_vision.h"
#include <cassert>
#include <cmath>

using namespace crucible::nemochonk;
namespace f = crucible::nemochonk::flash;

// A row of the identity replaces each wide projection. The real GDP,
// sparse-attention, residual, route and draft schedules still run at full width.
struct Synthetic {
  std::array<uint16_t,4*15360> ones;
  std::array<float,512> biases{};
  bool compact;
  std::unique_ptr<f::Weights> pack;
  Synthetic(bool hf, const char* path, const std::string& draft) : compact(hf) {
    ones.fill(0x3f80);
    if (path) pack=std::make_unique<f::Weights>(path,true,draft,"");
  }
  const uint16_t* Vector(const std::string& key) const {
    if (pack) assert(pack->Vector(key));
    return ones.data();
  }
  const float* Bias(const std::string& p) const {
    if (pack) assert(pack->Bias(p));
    return biases.data();
  }
  void Embed(float* x, int token) const {
    std::fill_n(x,f::kDim,0.f);
    x[token%64] = 1;
  }
  int Inner(const std::string& key) const {
    if (pack) return pack->MatrixAt(key+"w1").out;
    return compact && !key.starts_with("mtp_") ? 128 : f::kExpert;
  }
  void Apply(const std::string& key, const float* x, float* y, int in, int out) const {
    if (pack) {
      const auto& matrix = pack->MatrixAt(key);
      assert(matrix.in == in && matrix.out == out);
    }
    std::fill_n(y,out,0.f);
    const int count = std::min({64,in,out});
    for (int i=0;i<count;++i) y[i]=x[i]*(key=="output" ? 1.f : 0.01f);
  }
  bool HasVision() const { return true; }
  std::vector<float> Image(const uint8_t*, int, int) { return {}; }
  std::string Identity() const { return "synthetic"; }
};

static void TestPixtralCache() {
  struct Encoder {
    int calls = 0;
    std::string SpillIdentityKey(bool) const { return "fixture"; }
    std::vector<float> EncodeVisionImage(const uint8_t* p, int h, int w) {
      ++calls;
      return std::vector<float>(size_t(h/28)*(w/28)*f::kDim, p[0]+0.1234567f);
    }
  } net;
  f::VisionCache cache;
  std::vector<uint8_t> rgb(28*56*3);
  auto encode = [&](int h, int w, int tenant, std::string_view control) {
    return cache.Encode(net,rgb,h,w,{uint8_t(tenant)},control);
  };
  const auto first=encode(28,56,0,"auto");
  assert(first.size()==2*f::kDim && first[0]==0.1234567f);
  assert(encode(28,56,0,"auto")==first && net.calls==1);
  assert(encode(28,56,1,"auto")==first && net.calls==2);
  assert(encode(56,28,0,"auto")==first && net.calls==3);
  assert(encode(28,56,0,"bypass")==first && net.calls==4);
  assert(encode(28,56,0,"refresh")==first && net.calls==5);
  rgb[0]=127;
  assert(encode(28,56,0,"auto")[0]==127.1234567f && net.calls==6);
  for (int h : {-28, 0, 27, 56}) {
    bool rejected=false;
    try { encode(h,56,0,"auto"); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected && net.calls==6);
  }
}

int main(int argc, char** argv) {
  TestPixtralCache();
  assert(argc == 1 || argc == 3);
  std::vector<float> expected;
  for (bool hf : {false,true}) {
    const char* path = argc == 3 ? argv[1+hf] : nullptr;
    const auto draft_path = hf && path ? std::string(argv[1])+"/model-mtp.safetensors" : "";
    f::Decoder<Synthetic> model(32,true,hf,path,draft_path);
    assert(model.SpillIdentityKey(true).find("cpu-v1") != std::string::npos);
    model.Configure(1,false);
    model.Reset();
    std::array<int,2> ids{1,2};
    std::array<int,1> rows{1};
    std::vector<float> image(f::kDim);
    image[9] = 1;
    model.PrefillWithOverrides(ids,0,1,true,rows,image);
    auto output = model.Logits(0);
    assert(std::max_element(output.begin(),output.end())-output.begin()==9);
    assert(std::isfinite(output[9]));
    if (!hf) expected.assign(output.begin(),output.end());
    else assert(std::equal(output.begin(),output.end(),expected.begin()));
    auto draft=model.Propose(7,2,3);
    assert(draft.size()==3);
    model.Save();
    model.Target(ids,2,2);
    const std::vector<float> accepted(model.Logits(0).begin(),model.Logits(0).end());
    const auto one = std::span<const int>(ids).first(1);
    model.Rollback(one,2);
    auto invalid = [&](int token, int pos) {
      try { model.Commit(std::array<int,1>{token},pos,false); }
      catch (const std::runtime_error&) { return true; }
      return false;
    };
    assert(invalid(kVocab,2) && invalid(-1,2) && invalid(1,-1) && invalid(1,32) && invalid(1,3));
    model.Commit(one,2,true);
    model.Readout();
    assert(std::equal(accepted.begin(),accepted.end(),model.Logits(0).begin()));
    // Readout replaces the verification logits with a single anchor row.
    model.Save();
    model.Target(ids,3,2);
    model.Readout();
    bool rejected = false;
    try { model.Rollback(one,3); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected && model.LogitRows() == 1);
    rejected = false;
    try { model.Commit(ids,3,false); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
  }
}
