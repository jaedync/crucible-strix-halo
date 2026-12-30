#include "../../engine/model/nemochonk/flash_weights.h"
#include "../../engine/ffi/nemochonk_memory.h"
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

void SlabTails() {
  constexpr size_t mib = 1ULL << 20;
  WeightSlabs slabs;
  auto first = slabs.Place(8*mib);
  auto embedding = slabs.Place(2816*mib);
  auto scales = slabs.Place(16*mib);
  auto output = slabs.Place(1056*mib);
  auto last = slabs.Place(488*mib);
  assert(first.capacity == 512*mib && embedding.capacity == 2816*mib && output.capacity == 1056*mib);
  assert(first.index == scales.index && last.index == first.index && last.offset == 0);
  assert(scales.capacity == 0 && last.capacity == 0);
  assert(slabs.Place(256).capacity == 512*mib);
}

void MemoryPlan() {
  using namespace crucible::nemochonk;
  constexpr uint64_t mib = 1ULL << 20;
  for (int n : {1,4,16}) {
    const uint64_t slot = 2*65968128ULL + (n > 1 ? 37 : 5)*mib;
    const uint64_t shared = 64*mib + 3*65945600ULL;
    // Slot zero is live already. The pool and FitsSession price overflow and cache separately.
    assert(FlashSessionExtra(65536,n,true,512) == slot*n + shared);
    assert(FlashSessionExtra(65536,n,true,0) == slot*n + shared + 4*65968128ULL);
  }
  crucible::ffi::LoadConfig cfg;
  cfg.vision_tower = "external";
  assert(FlashTower(cfg) == "external");
  for (const auto name : {"CRUCIBLE_ABLATE", "CRUCIBLE_ABLATE_MODE", "CRUCIBLE_ROUTER_BIAS"}) {
    assert(setenv(name,"",1) == 0);
    CheckFlashProfile();
    assert(setenv(name,"test",1) == 0);
    Refuses([] { CheckFlashProfile(); });
    assert(unsetenv(name) == 0);
  }
}

void PayloadChecks() {
  for (uint16_t value : {0x7c00, 0xfc00, 0x7e00, 0xffff}) {
    uint16_t scales[] = {0, value};
    Refuses([&] { CheckHalfScales(scales); });
  }
  const uint16_t valid[] = {0x7bff, 0xfbff, 0};
  CheckHalfScales(valid);
  const uint8_t bad[] = {0, 254, 255};
  CheckDraftScales(bad,2);
  Refuses([&] { CheckDraftScales(bad,3); });
  int calls = 0;
  auto read = [&](int, void* out, size_t n, off_t off) -> ssize_t {
    if (!calls++) { errno = EINTR; return -1; }
    assert(off == calls-2 && n == size_t(10-calls));
    *static_cast<uint8_t*>(out) = off ? 0 : 42;
    return 1;
  };
  uint64_t header = 0;
  crucible::nemochonk::File::ReadAt(0,0,&header,sizeof(header),read);
  assert(header == 42 && calls == 9);
  Refuses([&] { crucible::nemochonk::File::ReadAt(0,0,&header,sizeof(header),
      [](int, void*, size_t, off_t) { return 0; }); });
}

int main(int argc, char** argv) {
  SlabTails();
  MemoryPlan();
  PayloadChecks();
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
    crucible::ffi::LoadConfig cfg;
    cfg.checkpoint = argv[1+compact];
    cfg.vision_tower = argv[3];
    if (compact) cfg.mtp_file = mtp;
    assert(crucible::nemochonk::FlashPayload(cfg,true) == w.payload);
    assert(w.compacted == (compact ? 7496 : 0));
    assert(w.payload == (compact ? 94647013530ULL : 102097848010ULL) + 6521661952ULL + 3394281472ULL);
    assert(w.MatrixAt("layers.5.experts.0.w1").out == (compact ? 2560 : 7168));
    assert(w.MatrixAt("mtp_layers.0.experts.511.w2").in == 7168);
    assert(w.MatrixAt("output").k == 6 && w.vision.loaded);
    std::cout << "Payload: " << w.payload << " compacted: " << w.compacted << '\n';
  }
}
