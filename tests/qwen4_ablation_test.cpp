// Qwen4 abliteration sidecar (format crucible.ablate.2): the
// parser for the abl_attn_in, abl_routed and abl_shexp sites, the Qwen4 pins, and the CPU
// references of the extended write. Built with the Qwen4 geometry.
#define QWEN4_MODEL_TARGET 1
#include "../engine/layers/ablation.h"
#include "../engine/exl3/loop_rotate.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using crucible::AblationKind;
using crucible::kHidden;
using crucible::kMixerOutWidth;
using crucible::kStreams;

namespace {

static_assert(kHidden == 2048 && kMixerOutWidth == 4096, "Qwen4 geometry");

struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  std::vector<float> values;
};

std::vector<uint8_t> Safetensors(const std::vector<Tensor>& tensors) {
  std::string header = "{\"__metadata__\":{\"format\":\"crucible.ablate.2\"}";
  std::vector<uint8_t> payload;
  for (const Tensor& t : tensors) {
    const size_t begin = payload.size();
    const auto* p = reinterpret_cast<const uint8_t*>(t.values.data());
    payload.insert(payload.end(), p, p + t.values.size() * sizeof(float));
    std::string shape;
    for (const int64_t d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
    header += ",\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" +
              std::to_string(begin) + "," + std::to_string(payload.size()) + "]}";
  }
  header += "}";
  std::vector<uint8_t> out(8);
  for (int i = 0; i < 8; ++i) out[i] = uint8_t(uint64_t(header.size()) >> (8 * i));
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

std::vector<float> Unit(int n, int seed) {
  std::vector<float> v(n);
  double s = 0;
  for (int i = 0; i < n; ++i) {
    v[i] = float(std::sin(0.37 * (i + 1) * (seed + 1)) + 0.01 * seed);
    s += double(v[i]) * v[i];
  }
  for (float& x : v) x = float(x / std::sqrt(s));
  return v;
}

std::vector<float> Wave(int n, double f, double scale) {
  std::vector<float> v(n);
  for (int i = 0; i < n; ++i) v[i] = float(scale * std::cos(f * i + 0.3));
  return v;
}

std::string Key(int layer, const char* site, char part) {
  return "model.language_model.layers." + std::to_string(layer) + ".abl_" + site + "." + part;
}

std::vector<Tensor> Site(int layer, const char* site, int read_width, int seed, double b_scale) {
  return {{Key(layer, site, 'a'), {read_width}, Unit(read_width, seed)},
          {Key(layer, site, 'b'), {kHidden}, Wave(kHidden, 0.013 * (seed + 1), b_scale)}};
}

std::vector<Tensor> Join(std::initializer_list<std::vector<Tensor>> parts) {
  std::vector<Tensor> out;
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

void Rejects(const std::vector<uint8_t>& bytes, const char* needle) {
  try {
    crucible::ParseAblation(bytes);
  } catch (const std::invalid_argument& e) {
    if (!std::strstr(e.what(), needle)) {
      std::fprintf(stderr, "message '%s' lacks '%s'\n", e.what(), needle);
      assert(false);
    }
    return;
  }
  std::fprintf(stderr, "accepted a file that should fail with '%s'\n", needle);
  assert(false);
}

void TestParseExtendedSites() {
  const auto t = Join({Site(23, "shexp", kHidden, 3, 0.2), Site(23, "routed", kHidden, 2, 0.01),
                       Site(23, "attn_in", kMixerOutWidth, 1, 0.5), Site(20, "routed", kHidden, 4, 0.01)});
  const crucible::AblationSet set = crucible::ParseAblation(Safetensors(t));
  assert(set.sites.size() == 4);
  // Layer order; inside a layer: attention, then routed, then shared expert.
  assert(set.sites[0].layer == 20 && set.sites[0].kind == AblationKind::kRouted && set.sites[0].mlp);
  assert(set.sites[1].layer == 23 && set.sites[1].kind == AblationKind::kAttnIn && !set.sites[1].mlp);
  assert(set.sites[2].kind == AblationKind::kRouted && set.sites[3].kind == AblationKind::kShexp);
  assert(set.sites[1].a.size() == size_t(kMixerOutWidth) && set.sites[1].b.size() == size_t(kHidden));
  assert(set.sites[1].a == t[4].values && set.sites[1].b == t[5].values);
  assert(crucible::AblationNeedsExtendedWrite(set));
  const crucible::AblationSet plain = crucible::ParseAblation(Safetensors(Site(5, "mlp", kHidden, 1, 0.1)));
  assert(plain.sites[0].kind == AblationKind::kMlp && !crucible::AblationNeedsExtendedWrite(plain));
}

void TestRejects() {
  auto narrow = Site(23, "attn_in", kMixerOutWidth, 1, 0.5);
  narrow[0].shape = {kHidden};
  narrow[0].values.resize(kHidden);
  Rejects(Safetensors(narrow), "shape");
  auto wide_b = Site(23, "shexp", kHidden, 1, 0.5);
  wide_b[1].shape = {kMixerOutWidth};
  wide_b[1].values.resize(kMixerOutWidth);
  Rejects(Safetensors(wide_b), "shape");
  auto norm = Site(23, "attn_in", kMixerOutWidth, 1, 0.5);
  for (float& v : norm[0].values) v *= 1.1f;
  Rejects(Safetensors(norm), "unit");
  Rejects(Safetensors(Join({Site(23, "attn", kHidden, 1, 1), Site(23, "attn_in", kMixerOutWidth, 2, 1)})), "mixes");
  Rejects(Safetensors(Join({Site(23, "mlp", kHidden, 1, 1), Site(23, "shexp", kHidden, 2, 1)})), "mixes");
  Rejects(Safetensors(Join({Site(23, "mlp", kHidden, 1, 1), Site(23, "routed", kHidden, 2, 1)})), "mixes");
  Rejects(Safetensors(Site(40, "routed", kHidden, 1, 1)), "layer");
  auto other = Site(23, "routed", kHidden, 1, 1);
  other[0].name = Key(23, "shared", 'a');
  other[1].name = Key(23, "shared", 'b');
  Rejects(Safetensors(other), "unexpected tensor");
}

// y' = y - b dot(x, a) on the attention projection input x; then H[s] += post[s] * y'.
void TestAttnInReference() {
  const auto a = Unit(kMixerOutWidth, 7);
  const auto b = Wave(kHidden, 0.02, 0.8);
  const auto x = Wave(kMixerOutWidth, 0.031, 1.5);
  const auto y = Wave(kHidden, 0.017, 2.0);
  const float post[kStreams] = {1.f, 0.5f, -0.25f, 0.f};
  double c = 0;
  for (int i = 0; i < kMixerOutWidth; ++i) c += double(x[i]) * a[i];
  std::vector<float> H(size_t(kStreams) * kHidden, 0.5f);
  crucible::AblateAttnInWriteRef(y.data(), x.data(), a.data(), b.data(), post, H.data());
  for (int s = 0; s < kStreams; ++s)
    for (int d = 0; d < kHidden; ++d) {
      const double want = 0.5 + post[s] * (double(y[d]) - double(b[d]) * c);
      assert(std::fabs(H[size_t(s) * kHidden + d] - want) < 1e-4);
    }
  // b = 0 is the stock write, bit for bit.
  std::vector<float> stock(size_t(kStreams) * kHidden, 0.5f), ident(stock);
  const std::vector<float> zero(kHidden, 0.f);
  crucible::AblateWriteStockRef(y.data(), post, stock.data());
  crucible::AblateAttnInWriteRef(y.data(), x.data(), a.data(), zero.data(), post, ident.data());
  assert(std::memcmp(stock.data(), ident.data(), stock.size() * sizeof(float)) == 0);
}

// The MoE write: the routed edit on y_r = y - g y_s and the shared edit on y_s, from y and y_s.
void TestMoeReference() {
  const auto a_r = Unit(kHidden, 2), a_s = Unit(kHidden, 3);
  const auto b_r = Wave(kHidden, 0.011, 0.07), b_s = Wave(kHidden, 0.023, 0.3);
  const auto y_r = Wave(kHidden, 0.019, 1.0), y_s = Wave(kHidden, 0.029, 1.7);
  const float g = 0.37f;
  std::vector<float> y(kHidden);
  for (int d = 0; d < kHidden; ++d) y[d] = y_r[d] + g * y_s[d];
  double cr = 0, cs = 0;
  for (int d = 0; d < kHidden; ++d) {
    cr += double(a_r[d]) * (double(y[d]) - g * double(y_s[d]));
    cs += double(a_s[d]) * y_s[d];
  }
  const float post[kStreams] = {1.f, 0.75f, 0.5f, 2.f};
  for (const bool shexp : {true, false}) {
    std::vector<float> H(size_t(kStreams) * kHidden, -1.f);
    crucible::AblateMoeWriteRef(y.data(), y_s.data(), g, a_r.data(), b_r.data(), shexp ? a_s.data() : nullptr,
                                shexp ? b_s.data() : nullptr, post, H.data());
    for (int s = 0; s < kStreams; ++s)
      for (int d = 0; d < kHidden; ++d) {
        double v = double(y[d]) - double(b_r[d]) * cr;
        if (shexp) v -= g * double(b_s[d]) * cs;
        assert(std::fabs(H[size_t(s) * kHidden + d] - (-1.0 + post[s] * v)) < 1e-4);
      }
  }
  std::vector<float> stock(size_t(kStreams) * kHidden, -1.f), ident(stock);
  const std::vector<float> zero(kHidden, 0.f);
  crucible::AblateWriteStockRef(y.data(), post, stock.data());
  crucible::AblateMoeWriteRef(y.data(), y_s.data(), g, a_r.data(), zero.data(), a_s.data(), zero.data(), post,
                              ident.data());
  assert(std::memcmp(stock.data(), ident.data(), stock.size() * sizeof(float)) == 0);
}

void TestQwen4Pins() {
  const struct { const char* sha; int expert_k, head_k; } want[] = {
      {"4c207abd5aa20955bc7f445ccc429b300aae866bf34e4f8df343eff64d61a4b4", 0, 0},
      {"731a9ef5ce5b0803231f865b3403714ba9c8a0e1c971b715708b7ccef2578155", 0, 0},
      {"8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af", 4, 6},
      {"bf0fa4fb4842767f3a08b0ca79a7e9061ae831c8b5bdf0b9783734fa51796244", 4, 6},
      {"2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece", 5, 8},
      {"a8ea429a9727e5cd82a958e625316d91ac8a5ecf61c0c3bed1a4755480d88c6e", 5, 8},
  };
  for (const auto& w : want) {
    const crucible::AblationPin* p = crucible::FindAblationPin(w.sha);
    assert(p && p->expert_k == w.expert_k && p->head_k == w.head_k);
  }
  bool threw = false;
  try { crucible::CheckAblationCheckpoint(*crucible::FindAblationPin(want[2].sha), 5, 8); }
  catch (const std::invalid_argument&) { threw = true; }
  assert(threw);
  // The routed-only file is a partial ablation for the KL reference. The release allow list must not hold it; only a
  // measurement build with -DABLATE_TEST_PINS (allow_test) may load it. This test is a release build.
  static_assert(!crucible::kAblationTestPinsBuild, "a default build must not accept test pins");
  const std::string routed = "f49fa03bd10355729615acbf22417eb43365aa13e896b0638dc1d0bf7e823dbd";
  for (const crucible::AblationPin& pin : crucible::kAblationPins) assert(routed != pin.sha256);
  assert(crucible::FindAblationPin(routed) == nullptr);
  const crucible::AblationPin* test_pin = crucible::FindAblationPin(routed, /*allow_test=*/true);
  assert(test_pin && test_pin->expert_k == 0 && test_pin->head_k == 0);
  assert(crucible::FindAblationPin(want[0].sha, /*allow_test=*/true) == crucible::FindAblationPin(want[0].sha));
}

// H1 of the 2026-12-04 review: on an EXL3 pack the GDN and QSA output kernels store
// xh = RoundH(WHT128(RoundH(RoundH(x) * suh)) / sqrt(128)), not x (ops.h Wht128; prefill_gdn.h). The engine rotates
// each abl_attn_in a with the output projection's suh (RotateLoraAForExl3F16Scale, as for the loop adapter), so that
// dot(xh, a_rot) = dot(x, a). The unrotated a must fail here: it is the defect, and the identity sidecar cannot show it.
void TestAttnInExl3Rotation() {
  constexpr int n = 4096;
  auto round_h = [](float v) { return float(_Float16(v)); };
  std::mt19937 rng(20261204);
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> uni(0.5f, 2.f);
  std::vector<float> a(n);
  double norm = 0;
  for (float& v : a) { v = normal(rng); norm += double(v) * v; }
  for (float& v : a) v = float(v / std::sqrt(norm));
  std::vector<uint16_t> suh(n);
  std::vector<float> suh_f(n);
  for (int i = 0; i < n; ++i) {
    const _Float16 h = _Float16((rng() & 1 ? -1.f : 1.f) * uni(rng));
    std::memcpy(&suh[i], &h, 2);
    suh_f[i] = float(h);
  }
  const std::vector<float> a_rot = crucible::RotateLoraAForExl3F16Scale(a, 1, n, suh.data());
  double err_rot = 0, err_plain = 0, ref = 0;
  for (int trial = 0; trial < 32; ++trial) {
    std::vector<float> x(n), xh(n);
    for (float& v : x) v = normal(rng);
    for (int b0 = 0; b0 < n; b0 += 128) {
      float buf[128];
      for (int i = 0; i < 128; ++i) buf[i] = round_h(round_h(x[b0 + i]) * suh_f[b0 + i]);
      for (int stride = 1; stride < 128; stride <<= 1)
        for (int base = 0; base < 128; base += 2 * stride)
          for (int i = 0; i < stride; ++i) {
            const float p = buf[base + i], q = buf[base + i + stride];
            buf[base + i] = p + q;
            buf[base + i + stride] = p - q;
          }
      for (int i = 0; i < 128; ++i) xh[b0 + i] = round_h(buf[i] * 0.08838834764831845f);
    }
    double want = 0, got_rot = 0, got_plain = 0;
    for (int i = 0; i < n; ++i) {
      want += double(x[i]) * a[i];
      got_rot += double(xh[i]) * a_rot[i];
      got_plain += double(xh[i]) * a[i];
    }
    ref += want * want;
    err_rot += (got_rot - want) * (got_rot - want);
    err_plain += (got_plain - want) * (got_plain - want);
  }
  const double rel_rot = std::sqrt(err_rot / ref), rel_plain = std::sqrt(err_plain / ref);
  std::printf("attn_in EXL3 dot: rel error %.2e rotated, %.2f unrotated\n", rel_rot, rel_plain);
  assert(rel_rot < 1e-2);
  assert(rel_plain > 0.5);
}

// Optional: a converted file (tools/qwen4_heretic_sidecar.py) through the loader.
bool CheckFile(const char* path) {
  crucible::AblationSet set;
  try {
    set = crucible::LoadAblationFile(path, /*allow_test=*/true);
  } catch (const std::invalid_argument& e) {
    std::printf("file: refused %s\n", e.what());
    return false;
  }
  int count[5] = {};
  bool zero_b = true;
  for (const auto& s : set.sites) {
    ++count[int(s.kind)];
    for (const float v : s.b) zero_b = zero_b && v == 0.f;
  }
  std::printf("file: ok sites=%zu attn_in=%d routed=%d shexp=%d identity=%d release=%d K=%d,%d sha256=%s\n", set.sites.size(),
              count[int(AblationKind::kAttnIn)], count[int(AblationKind::kRouted)], count[int(AblationKind::kShexp)],
              int(zero_b), int(crucible::FindAblationPin(set.sha256) != nullptr), set.pin->expert_k, set.pin->head_k,
              set.sha256.c_str());
  if (count[int(AblationKind::kAttnIn)] == 0 && count[int(AblationKind::kShexp)] == 0)
    return set.sites.size() == 11 && count[int(AblationKind::kRouted)] == 11;  // the routed-only test file
  return set.sites.size() == 27 && count[int(AblationKind::kAttnIn)] == 5 && count[int(AblationKind::kRouted)] == 11 &&
         count[int(AblationKind::kShexp)] == 11;
}

void TestRank2ExtendedReferencesAndRotation() {
  // Rank-2 abl_attn_in reference vs FP64 and b=0 bit-exact identity.
  std::vector<float> a_in = Unit(kMixerOutWidth, 10), a_in1 = Unit(kMixerOutWidth, 11);
  a_in.insert(a_in.end(), a_in1.begin(), a_in1.end());
  std::vector<float> b_in = Wave(kHidden, 0.017, 0.6), b_in1 = Wave(kHidden, 0.023, -0.4);
  b_in.insert(b_in.end(), b_in1.begin(), b_in1.end());
  const auto x = Wave(kMixerOutWidth, 0.031, 1.5);
  const auto y = Wave(kHidden, 0.019, 1.8);
  const float post[kStreams] = {1.f, 0.5f, -0.25f, 0.f};

  std::vector<double> y_fp64(kHidden);
  crucible::AblateLinearRefFp64(y.data(), x.data(), kMixerOutWidth, kHidden, a_in.data(), b_in.data(), 2,
                                y_fp64.data());
  std::vector<float> H(size_t(kStreams) * kHidden, 0.5f);
  crucible::AblateAttnInWriteRankRef(y.data(), x.data(), a_in.data(), b_in.data(), 2, post, H.data());
  for (int s = 0; s < kStreams; ++s) {
    for (int d = 0; d < kHidden; ++d) {
      const double want = 0.5 + double(post[s]) * y_fp64[size_t(d)];
      assert(std::fabs(double(H[size_t(s) * kHidden + d]) - want) < 1e-4);
    }
  }
  std::vector<float> stock(size_t(kStreams) * kHidden, 0.5f), ident(stock);
  const std::vector<float> zero2(2 * size_t(kHidden), 0.f);
  crucible::AblateWriteStockRef(y.data(), post, stock.data());
  crucible::AblateAttnInWriteRankRef(y.data(), x.data(), a_in.data(), zero2.data(), 2, post, ident.data());
  assert(std::memcmp(stock.data(), ident.data(), stock.size() * sizeof(float)) == 0);

  // Rank-2 abl_routed + abl_shexp reference vs FP64 and b=0 identity.
  std::vector<float> ar = Unit(kHidden, 21), ar1 = Unit(kHidden, 22);
  ar.insert(ar.end(), ar1.begin(), ar1.end());
  std::vector<float> br = Wave(kHidden, 0.013, 0.09), br1 = Wave(kHidden, 0.029, -0.05);
  br.insert(br.end(), br1.begin(), br1.end());
  std::vector<float> as = Unit(kHidden, 31), as1 = Unit(kHidden, 32);
  as.insert(as.end(), as1.begin(), as1.end());
  std::vector<float> bs = Wave(kHidden, 0.019, 0.25), bs1 = Wave(kHidden, 0.037, -0.15);
  bs.insert(bs.end(), bs1.begin(), bs1.end());
  const auto y_r = Wave(kHidden, 0.015, 1.1), y_s = Wave(kHidden, 0.027, 1.4);
  const float g = 0.41f;
  std::vector<float> ym(kHidden);
  for (int d = 0; d < kHidden; ++d) ym[d] = y_r[d] + g * y_s[d];
  double cr0 = 0, cr1 = 0, cs0 = 0, cs1 = 0;
  for (int d = 0; d < kHidden; ++d) {
    const double yr_d = double(ym[d]) - g * double(y_s[d]);
    cr0 += double(ar[d]) * yr_d;
    cr1 += double(ar[kHidden + d]) * yr_d;
    cs0 += double(as[d]) * double(y_s[d]);
    cs1 += double(as[kHidden + d]) * double(y_s[d]);
  }
  std::vector<float> Hm(size_t(kStreams) * kHidden, -0.5f);
  crucible::AblateMoeWriteRankRef(ym.data(), y_s.data(), g, ar.data(), br.data(), 2, as.data(), bs.data(), 2, post,
                                  Hm.data());
  for (int s = 0; s < kStreams; ++s) {
    for (int d = 0; d < kHidden; ++d) {
      const double v = double(ym[d]) - double(br[d]) * cr0 - double(br[kHidden + d]) * cr1 -
                       g * double(bs[d]) * cs0 - g * double(bs[kHidden + d]) * cs1;
      assert(std::fabs(double(Hm[size_t(s) * kHidden + d]) - (-0.5 + double(post[s]) * v)) < 1e-4);
    }
  }
  std::vector<float> mstock(size_t(kStreams) * kHidden, -0.5f), mident(mstock);
  crucible::AblateWriteStockRef(ym.data(), post, mstock.data());
  crucible::AblateMoeWriteRankRef(ym.data(), y_s.data(), g, ar.data(), zero2.data(), 2, as.data(), zero2.data(), 2,
                                  post, mident.data());
  assert(std::memcmp(mstock.data(), mident.data(), mstock.size() * sizeof(float)) == 0);

  // Rank-2 EXL3 suh rotation preserves both rows independently.
  std::mt19937 rng(20261214);
  std::uniform_real_distribution<float> uni(0.5f, 2.f);
  std::vector<uint16_t> suh(kMixerOutWidth);
  for (int i = 0; i < kMixerOutWidth; ++i) {
    const _Float16 h = _Float16((rng() & 1 ? -1.f : 1.f) * uni(rng));
    std::memcpy(&suh[size_t(i)], &h, 2);
  }
  const std::vector<float> r2 = crucible::RotateLoraAForExl3F16Scale(a_in, 2, kMixerOutWidth, suh.data());
  const std::vector<float> r0 = crucible::RotateLoraAForExl3F16Scale(
      std::vector<float>(a_in.begin(), a_in.begin() + kMixerOutWidth), 1, kMixerOutWidth, suh.data());
  const std::vector<float> r1 = crucible::RotateLoraAForExl3F16Scale(
      std::vector<float>(a_in.begin() + kMixerOutWidth, a_in.end()), 1, kMixerOutWidth, suh.data());
  assert(r2.size() == 2 * size_t(kMixerOutWidth));
  assert(std::memcmp(r2.data(), r0.data(), size_t(kMixerOutWidth) * sizeof(float)) == 0);
  assert(std::memcmp(r2.data() + kMixerOutWidth, r1.data(), size_t(kMixerOutWidth) * sizeof(float)) == 0);
}

}  // namespace

int main(int argc, char** argv) {
  TestParseExtendedSites();
  TestRejects();
  TestAttnInReference();
  TestMoeReference();
  TestQwen4Pins();
  TestAttnInExl3Rotation();
  TestRank2ExtendedReferencesAndRotation();
  std::puts("qwen4_ablation_test: ok");
  int bad = 0;
  for (int i = 1; i < argc; ++i) bad += CheckFile(argv[i]) ? 0 : 1;
  return bad == 0 ? 0 : 1;
}
