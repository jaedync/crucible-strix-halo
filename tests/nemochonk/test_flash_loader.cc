#include "../../engine/model/nemochonk/flash_weights.h"
#include <cassert>
#include <iostream>

using namespace crucible::nemochonk::flash;

template<class F> void Refuses(F fn) {
  try { fn(); } catch (const std::runtime_error&) { return; }
  assert(false);
}

// Four input patches merge into one row. The only live projector column
// is the final Flash column, past the end of the Nano embedding.
void VisionProjection() {
  using namespace crucible::nemochonk;
  constexpr int h = 8, dim = flash::kDim;
  constexpr uint16_t one = 0x3f80;
  std::vector<uint8_t> rgb(28*28*3,255);
  std::vector<uint16_t> conv(h*588), norm(h,one), merge(h*h*4), adapter(h*dim), out(dim*dim);
  conv[0]=merge[0]=adapter[(dim-1)*h]=out.back()=one;
  VisionWeightsPlan w;
  w.loaded=true;
  w.patch_conv=conv.data();
  w.ln_pre=w.pre_mm_projector_norm=norm.data();
  w.patch_merger=merge.data();
  w.adapter_w_in=adapter.data();
  w.adapter_w_out=out.data();
  const auto projected=CpuEncodeVisionImage(w,rgb.data(),28,28,0,h,1,h,dim);
  assert(projected.size()==dim && projected.back()>2.7f && projected.back()<2.9f);
  assert(std::all_of(projected.begin(),projected.end()-1,[](float x) { return x==0; }));
  std::vector<EncodedImageSpan> spans{{5,7,1,1,projected}};
  std::vector<int> rows;
  std::vector<float> values;
  CollectChunkOverrides(spans,4,2,rows,values,dim);
  assert(rows==std::vector<int>{1} && values==projected);
  Refuses([&] { CollectChunkOverrides(spans,4,2,rows,values); });
}

int main(int argc, char** argv) {
  VisionProjection();
  static_assert(kLayers.size() == 92);
  static_assert(Count('M') == 40 && Count('*') == 12 && Count('E') == 36 && Count('-') == 4);
  assert(ExpertWidth(96, 448, 448, 96, false) == 7168);
  assert(ExpertWidth(96, 8, 8, 96, true) == 128);
  Refuses([] { ExpertWidth(96, 8, 8, 96, false); });
  Refuses([] { ExpertWidth(96, 9, 9, 96, true); });
  Refuses([] { ExpertWidth(96, 8, 16, 96, true); });
  Refuses([] { ExpertWidth(96, 456, 456, 96, true); });
  Refuses([] { ExpertWidth(96, 0, 0, 96, true); });
  Refuses([] { ExpertWidth(96, INT64_MAX, INT64_MAX, 96, true); });
  Refuses([] { ParseConfig(R"({"model_type":"mistral_large5"})"); });
  Refuses([] { ParseConfig(R"({"model_type":"nemochonk","model_type":"nemochonk"})"); });
  if (argc == 1) return 0;
  assert(argc == 4);
  const std::string mtp = std::string(argv[1]) + "/model-mtp.safetensors";
  for (bool compact : {false,true}) {
    Weights w(argv[1+compact], true, compact ? mtp : "", argv[3]);
    assert(w.compacted == (compact ? 7496 : 0));
    assert(w.payload == (compact ? 94647013530ULL : 102097848010ULL) + 6521661952ULL + 3394281472ULL);
    assert(w.MatrixAt("layers.5.experts.0.w1").out == (compact ? 2560 : 7168));
    assert(w.MatrixAt("mtp_layers.0.experts.511.w2").in == 7168);
    assert(w.MatrixAt("output").k == 6 && w.vision.loaded);
    std::cout << "Payload: " << w.payload << " compacted: " << w.compacted << '\n';
  }
}
