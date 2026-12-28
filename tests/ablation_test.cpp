#include "../engine/layers/ablation.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

using crucible::kHidden;
using crucible::kStreams;

namespace {

struct Tensor {
  std::string name, dtype = "F32";
  std::vector<int64_t> shape{kHidden};
  std::vector<float> values;
};

std::vector<uint8_t> Safetensors(const std::vector<Tensor>& tensors, const std::string& extra = "",
                                const std::string& metadata = "\"tool\":\"test\"") {
  std::string header = "{\"__metadata__\":{" + metadata + "}";
  std::vector<uint8_t> payload;
  for (const Tensor& t : tensors) {
    const size_t begin = payload.size();
    const auto* p = reinterpret_cast<const uint8_t*>(t.values.data());
    payload.insert(payload.end(), p, p + t.values.size() * sizeof(float));
    std::string shape;
    for (const int64_t d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
    header += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape +
              "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(payload.size()) + "]}";
  }
  header += extra + "}";
  std::vector<uint8_t> out(8);
  for (int i = 0; i < 8; ++i) out[i] = uint8_t(uint64_t(header.size()) >> (8 * i));
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

std::vector<float> Unit(int seed) {
  std::vector<float> v(kHidden);
  double n = 0;
  for (int i = 0; i < kHidden; ++i) {
    v[i] = std::sin(0.37 * (i + 1) * (seed + 1)) + 0.01f * seed;
    n += double(v[i]) * v[i];
  }
  for (float& x : v) x = float(x / std::sqrt(n));
  return v;
}

std::vector<float> Scaled(const std::vector<float>& v, float s) {
  std::vector<float> o(v);
  for (float& x : o) x *= s;
  return o;
}

std::string Key(int layer, const char* site, char ab) {
  return "model.language_model.layers." + std::to_string(layer) + ".abl_" + site + "." + ab;
}

std::vector<Tensor> Pair(int layer, const char* site, float lambda) {
  const std::vector<float> a = Unit(layer * 2 + (site[0] == 'm'));
  return {{Key(layer, site, 'a'), "F32", {kHidden}, a}, {Key(layer, site, 'b'), "F32", {kHidden}, Scaled(a, lambda)}};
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

void TestSha256() {
  const std::string abc = "abc";
  assert(crucible::Sha256Hex(reinterpret_cast<const uint8_t*>(abc.data()), abc.size()) ==
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  assert(crucible::Sha256Hex(nullptr, 0) ==
         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  // 1,000,000 times 'a' crosses many block boundaries and the length padding.
  const std::string million(1000000, 'a');
  assert(crucible::Sha256Hex(reinterpret_cast<const uint8_t*>(million.data()), million.size()) ==
         "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  const std::string two_blocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  assert(crucible::Sha256Hex(reinterpret_cast<const uint8_t*>(two_blocks.data()), two_blocks.size()) ==
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void TestParse() {
  std::vector<Tensor> t = Pair(30, "attn", 2.9f);
  for (const Tensor& x : Pair(17, "mlp", 0.8f)) t.push_back(x);
  const crucible::AblationSet set = crucible::ParseAblation(Safetensors(t));
  assert(set.sites.size() == 2);
  // Sites are sorted by layer, then attention before MoE.
  assert(set.sites[0].layer == 17 && set.sites[0].mlp);
  assert(set.sites[1].layer == 30 && !set.sites[1].mlp);
  assert(set.sites[1].a == t[0].values && set.sites[1].b == t[1].values);

  Rejects(Safetensors({}), "no ablation vectors");
  Rejects(Safetensors({Pair(30, "attn", 2.f)[0]}), "needs both");
  Rejects(Safetensors({Pair(30, "attn", 2.f)[1]}), "needs both");
  auto bad_layer = Pair(48, "attn", 2.f);
  Rejects(Safetensors(bad_layer), "layer");
  auto mtp = Pair(3, "attn", 2.f);
  mtp[0].name = "mtp.layers.0.abl_attn.a";
  mtp[1].name = "mtp.layers.0.abl_attn.b";
  Rejects(Safetensors(mtp), "unexpected tensor");
  auto scale = Pair(30, "attn", 2.f);
  scale.push_back({Key(30, "attn", 's'), "F32", {kHidden}, std::vector<float>(kHidden, 1.f)});
  Rejects(Safetensors(scale), "unexpected tensor");
  auto f16 = Pair(30, "attn", 2.f);
  f16[0].dtype = "F16";
  f16[0].values.resize(kHidden / 2);
  Rejects(Safetensors(f16), "F32");
  auto shape = Pair(30, "attn", 2.f);
  shape[0].shape = {1, kHidden};
  Rejects(Safetensors(shape), "shape");
  auto nan = Pair(30, "attn", 2.f);
  nan[1].values[7] = std::nanf("");
  Rejects(Safetensors(nan), "finite");
  auto norm = Pair(30, "attn", 2.f);
  norm[0].values = Scaled(norm[0].values, 1.1f);
  Rejects(Safetensors(norm), "unit");
  auto dup = Pair(30, "attn", 2.f);
  Rejects(Safetensors(dup, ",\"" + Key(30, "attn", 'a') + "\":{\"dtype\":\"F32\",\"shape\":[2560],\"data_offsets\":[0,10240]}"),
          "duplicate");
  std::vector<uint8_t> truncated = Safetensors(Pair(30, "attn", 2.f));
  truncated.resize(truncated.size() - 4);
  Rejects(truncated, "payload");
  Rejects(std::vector<uint8_t>(4, 0), "short");
}

// The B1 pack layout: one direction for every
// attention and MoE site of all 48 layers, b = lambda * a, pack in the
// metadata. That is 96 sites from one vector.
std::vector<Tensor> OneDirection(const std::vector<float>& a, float lambda) {
  std::vector<Tensor> t;
  for (int layer = 0; layer < 48; ++layer)
    for (const char* site : {"attn", "mlp"}) {
      t.push_back({Key(layer, site, 'a'), "F32", {kHidden}, a});
      t.push_back({Key(layer, site, 'b'), "F32", {kHidden}, Scaled(a, lambda)});
    }
  return t;
}

void TestPackLayout() {
  const std::vector<float> r = Unit(34);
  const std::string metadata = "\"pack\":\"3.05bpw_h5_ng5\",\"expert_k\":\"3\",\"head_k\":\"5\"";
  const crucible::AblationSet set =
      crucible::ParseAblation(Safetensors(OneDirection(r, 1.25f), "", metadata));
  assert(set.sites.size() == 96);
  for (size_t i = 0; i < set.sites.size(); ++i) {
    const crucible::AblationSite& s = set.sites[i];
    assert(s.layer == int(i / 2));
    assert(s.mlp == (i % 2 == 1));
    assert(s.a == r);
    assert(s.b == Scaled(r, 1.25f));
  }
}

// Optional: check a generated sidecar file through the engine loader, so an
// unpinned file (one changed byte) is refused as CRUCIBLE_ABLATE would refuse it.
// Returns false on refusal.
bool CheckPackFile(const char* path) {
  crucible::AblationSet set;
  try {
    set = crucible::LoadAblationFile(path);
  } catch (const std::invalid_argument& e) {
    std::printf("pack file: refused %s\n", e.what());
    return false;
  }
  // 96 sites for a direction pack, 36 for the repacked Heretic sidecar. Every
  // site carries b = lambda * a, with lambda its own (Heretic: per-site directions and lambdas).
  assert(!set.sites.empty() && set.sites.size() <= 96);
  for (const crucible::AblationSite& s : set.sites) {
    size_t big = 0;
    for (size_t k = 1; k < s.a.size(); ++k)
      if (std::fabs(s.a[k]) > std::fabs(s.a[big])) big = k;
    assert(s.a[big] != 0.f);
    const double lambda = double(s.b[big]) / double(s.a[big]);
    assert(lambda > 0.1);  // an edit that removes something, not an identity
    double worst = 0;
    for (size_t k = 0; k < s.a.size(); ++k)
      worst = std::max(worst, std::fabs(double(s.b[k]) - lambda * double(s.a[k])));
    assert(worst <= 1e-5);
  }
  std::printf("pack file: ok sites=%zu K=%d,%d sha256=%s\n", set.sites.size(), set.pin->expert_k,
              set.pin->head_k, set.sha256.c_str());
  return true;
}

void TestPin() {
  assert(crucible::FindAblationPin(
             "05f77ae18082de58b31fb645f52ec5689dce22820add8bb81439e06f01998e5f") != nullptr);
  assert(crucible::FindAblationPin(std::string(64, '0')) == nullptr);
  const crucible::AblationPin& pin = crucible::kAblationPins[0];
  crucible::CheckAblationCheckpoint(pin, 3, 5);  // 3.05bpw_h5
  bool threw = false;
  try { crucible::CheckAblationCheckpoint(pin, 4, 6); } catch (const std::invalid_argument&) { threw = true; }
  assert(threw);
  // The 4.05 metadata copy names the pack it was built for.
  const struct { const char* sha; int expert_k, head_k; } b1[] = {
      {"1bb0d4132a5798d2a7da7820b65af1e5d37e39a0cf5726f1986be924f2678baa", 4, 6},
  };
  for (const auto& want : b1) {
    const crucible::AblationPin* p = crucible::FindAblationPin(want.sha);
    assert(p && p->expert_k == want.expert_k && p->head_k == want.head_k);
  }
}

void TestReference() {
  const std::vector<float> a = Unit(3);
  std::vector<float> y(kHidden);
  for (int i = 0; i < kHidden; ++i) y[i] = std::cos(0.11f * i) + 0.5f * a[i];
  double exact = 0;
  for (int i = 0; i < kHidden; ++i) exact += double(y[i]) * a[i];
  const float c = crucible::AblationDotRef(y.data(), a.data());
  assert(std::fabs(c - exact) < 1e-5 * (1 + std::fabs(exact)));

  // lambda = 2 reflects the component along a; post gates scale the write.
  const std::vector<float> b = Scaled(a, 2.f);
  const float post[kStreams] = {1.f, 0.5f, 2.f, 0.f};
  std::vector<float> H(size_t(kStreams) * kHidden, 1.f);
  crucible::AblateWriteRef(y.data(), a.data(), b.data(), post, H.data());
  for (int s = 0; s < kStreams; ++s) {
    double along = 0, n = 0;
    for (int i = 0; i < kHidden; ++i) {
      const double d = (H[size_t(s) * kHidden + i] - 1.0) ;
      along += d * a[i];
      n += 1;
    }
    assert(std::fabs(along + post[s] * exact) < 1e-4 * (1 + std::fabs(exact)));
  }
  // A stream with gate 0 is unchanged bit for bit.
  for (int i = 0; i < kHidden; ++i) assert(H[3 * size_t(kHidden) + i] == 1.f);
}

void TestRank2AndFamilies() {
  // Rank-2 pair on Flash-Next geometry: shape [2, kHidden] for both a and b.
  const std::vector<float> a0 = Unit(11), a1 = Unit(29);
  std::vector<float> a2(a0);
  a2.insert(a2.end(), a1.begin(), a1.end());
  std::vector<float> b2 = Scaled(a0, 1.3f);
  const std::vector<float> b1 = Scaled(a1, 0.7f);
  b2.insert(b2.end(), b1.begin(), b1.end());

  std::vector<Tensor> t = {
      {Key(12, "attn", 'a'), "F32", {2, kHidden}, a2},
      {Key(12, "attn", 'b'), "F32", {2, kHidden}, b2},
      Pair(12, "mlp", 0.5f)[0],
      Pair(12, "mlp", 0.5f)[1],
  };
  const auto bytes = Safetensors(t, "", "\"format\":\"crucible.ablate.3\",\"hidden\":\"2560\"");
  const crucible::AblationSet set = crucible::ParseAblation(bytes);
  assert(set.sites.size() == 2);
  assert(set.sites[0].layer == 12 && !set.sites[0].mlp && set.sites[0].rank == 2);
  assert(set.sites[1].layer == 12 && set.sites[1].mlp && set.sites[1].rank == 1);
  assert(set.MaxRank() == 2);
  assert(crucible::AblationIsZeroExpertTouch(set));
  assert(set.format == "crucible.ablate.3");

  // Reject rank 3, mismatched rank between a and b, non-unit second row, and wrong hidden metadata.
  {
    std::vector<float> a3(a2);
    a3.insert(a3.end(), a0.begin(), a0.end());
    std::vector<Tensor> bad3 = {
        {Key(5, "attn", 'a'), "F32", {3, kHidden}, a3},
        {Key(5, "attn", 'b'), "F32", {3, kHidden}, a3},
    };
    Rejects(Safetensors(bad3), "shape");
  }
  {
    std::vector<Tensor> mismatch = {
        {Key(5, "attn", 'a'), "F32", {2, kHidden}, a2},
        {Key(5, "attn", 'b'), "F32", {kHidden}, a0},
    };
    Rejects(Safetensors(mismatch), "different ranks");
  }
  {
    std::vector<float> bad_a2(a0);
    const std::vector<float> bad_row = Scaled(a1, 1.05f);
    bad_a2.insert(bad_a2.end(), bad_row.begin(), bad_row.end());
    std::vector<Tensor> non_unit = {
        {Key(5, "attn", 'a'), "F32", {2, kHidden}, bad_a2},
        {Key(5, "attn", 'b'), "F32", {2, kHidden}, b2},
    };
    Rejects(Safetensors(non_unit), "unit");
  }
  {
    Rejects(Safetensors(t, "", "\"hidden\":\"4096\""), "metadata hidden");
  }

  // Rank-2 CPU reference matches FP64 reference and gives 0-ULP identity when b = 0.
  std::vector<float> y(kHidden);
  for (int i = 0; i < kHidden; ++i) y[i] = std::sin(0.17f * i) + 0.4f * a0[i] - 0.3f * a1[i];
  const float post[kStreams] = {1.f, 0.5f, -0.75f, 0.f};
  std::vector<float> H(size_t(kStreams) * kHidden, 0.25f);
  crucible::AblateWriteRankRef(y.data(), a2.data(), b2.data(), 2, post, H.data());
  std::vector<double> y_fp64(kHidden);
  crucible::AblateLinearRefFp64(y.data(), y.data(), kHidden, kHidden, a2.data(), b2.data(), 2, y_fp64.data());
  for (int s = 0; s < kStreams; ++s) {
    for (int d = 0; d < kHidden; ++d) {
      const double want = 0.25 + double(post[s]) * y_fp64[size_t(d)];
      assert(std::fabs(double(H[size_t(s) * kHidden + d]) - want) < 1e-4);
    }
  }
  std::vector<float> stock(size_t(kStreams) * kHidden, 0.25f), ident(stock);
  const std::vector<float> zero2(2 * size_t(kHidden), 0.f);
  crucible::AblateWriteStockRef(y.data(), post, stock.data());
  crucible::AblateWriteRankRef(y.data(), a2.data(), zero2.data(), 2, post, ident.data());
  assert(std::memcmp(stock.data(), ident.data(), stock.size() * sizeof(float)) == 0);

  // Family-agnostic parser and AblateInplaceRef for GLM-5.3-Flash (45L, H=4096) and Inkling-2-Mini (24L, H=2304).
  for (const auto& [family, layers, hidden] :
       std::vector<std::tuple<const char*, int, int>>{{"glm5next", 45, 4096}, {"inkling2", 24, 2304}}) {
    auto unit_n = [](int n, int seed) {
      std::vector<float> v(static_cast<size_t>(n));
      double sum = 0.0;
      for (int i = 0; i < n; ++i) {
        v[size_t(i)] = float(std::sin(0.23 * (i + 1) * (seed + 1)) + 0.02 * seed);
        sum += double(v[size_t(i)]) * v[size_t(i)];
      }
      for (float& x : v) x = float(x / std::sqrt(sum));
      return v;
    };
    std::vector<float> fa = unit_n(hidden, 3), fa1 = unit_n(hidden, 7);
    fa.insert(fa.end(), fa1.begin(), fa1.end());
    std::vector<float> fb = Scaled(unit_n(hidden, 3), 0.9f), fb1 = Scaled(unit_n(hidden, 7), -0.4f);
    fb.insert(fb.end(), fb1.begin(), fb1.end());
    std::vector<Tensor> ft = {
        {Key(layers - 1, "attn", 'a'), "F32", {2, hidden}, fa},
        {Key(layers - 1, "attn", 'b'), "F32", {2, hidden}, fb},
    };
    const std::string meta = std::string("\"format\":\"crucible.ablate.3\",\"family\":\"") + family +
                             "\",\"hidden\":\"" + std::to_string(hidden) + "\"";
    const crucible::AblationGeometry geom{layers, hidden, 0, false, family};
    const crucible::AblationSet fset = crucible::ParseAblationForGeometry(Safetensors(ft, "", meta), geom);
    assert(fset.sites.size() == 1 && fset.sites[0].rank == 2 && fset.sites[0].layer == layers - 1);
    const std::vector<float> packed = crucible::PackAblationPair(fset.sites[0].a, fset.sites[0].b, 2, hidden, hidden);
    std::vector<float> fy(static_cast<size_t>(hidden));
    for (int i = 0; i < hidden; ++i) fy[size_t(i)] = float(std::cos(0.07 * i) + 0.3 * fa[size_t(i)]);
    std::vector<double> fy_fp64(static_cast<size_t>(hidden));
    crucible::AblateLinearRefFp64(fy.data(), fy.data(), hidden, hidden, fa.data(), fb.data(), 2, fy_fp64.data());
    std::vector<float> fy_got = fy;
    crucible::AblateInplaceRef(fy_got.data(), hidden, packed.data(), 2);
    for (int i = 0; i < hidden; ++i) assert(std::fabs(double(fy_got[size_t(i)]) - fy_fp64[size_t(i)]) < 1e-4);
    // Zero b leaves fy unchanged bit for bit.
    std::vector<float> fy_ident = fy;
    const std::vector<float> packed_zero =
        crucible::PackAblationPair(fset.sites[0].a, std::vector<float>(2 * size_t(hidden), 0.f), 2, hidden, hidden);
    crucible::AblateInplaceRef(fy_ident.data(), hidden, packed_zero.data(), 2);
    assert(std::memcmp(fy.data(), fy_ident.data(), fy.size() * sizeof(float)) == 0);

    // Extended expert site must be rejected when allow_extended == false.
    std::vector<Tensor> bad_ext = {
        {Key(0, "routed", 'a'), "F32", {hidden}, unit_n(hidden, 1)},
        {Key(0, "routed", 'b'), "F32", {hidden}, unit_n(hidden, 1)},
    };
    bool threw = false;
    try {
      (void)crucible::ParseAblationForGeometry(Safetensors(bad_ext, "", meta), geom);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }
}

void TestCraftedOffsetsAndBatchStockMask() {
  // Note 4.1: crafted data_offsets (INT64_MIN, reversed, negative, beyond payload, wrong arity) must reject
  // cleanly with zero signed-overflow UB.
  auto make_raw = [](const std::string& header, size_t payload_bytes) {
    std::vector<uint8_t> out(8 + header.size() + payload_bytes, 0);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out[size_t(i)] = uint8_t((n >> (8 * i)) & 0xffu);
    std::memcpy(out.data() + 8, header.data(), header.size());
    return out;
  };
  const std::string key_a = Key(0, "attn", 'a');
  const std::string shape_s = "[" + std::to_string(kHidden) + "]";
  const std::vector<std::string> bad_offsets = {
      "[100,-9223372036854775808]",
      "[10240,0]",
      "[-4,10236]",
      "[0,9223372036854775807]",
      "[0]",
      "[0,4,8]",
      "[9223372036854775807,-9223372036854775808]",
  };
  for (const std::string& offs : bad_offsets) {
    const std::string hdr = "{\"" + key_a + "\":{\"dtype\":\"F32\",\"shape\":" + shape_s +
                            ",\"data_offsets\":" + offs + "}}";
    Rejects(make_raw(hdr, size_t(kHidden) * 4), "data_offsets");
  }

  // Note 4.2: BuildBatchStockMask must return inactive (any_ablate=false, mask=0) for all-stock batches
  // even when R > 64, allow all-ablated R > 64, allow mixed batches with stock only at r < 64, and throw
  // std::invalid_argument when a mixed batch has any stock row at r >= 64.
  {
    bool any = true;
    const uint64_t mask = crucible::BuildBatchStockMask(std::vector<bool>(70, false), any);
    assert(!any && mask == 0ull);
  }
  {
    bool any = false;
    const uint64_t mask = crucible::BuildBatchStockMask(std::vector<bool>(70, true), any);
    assert(any && mask == 0ull);
  }
  {
    std::vector<bool> flags(70, true);
    flags[0] = false;
    flags[63] = false;
    bool any = false;
    const uint64_t mask = crucible::BuildBatchStockMask(flags, any);
    assert(any && mask == ((1ull << 0) | (1ull << 63)));
  }
  for (const auto& flags : {
           [] {
             std::vector<bool> f(70, true);
             f[64] = false;
             return f;
           }(),
           [] {
             std::vector<bool> f(70, false);
             f[65] = true;
             return f;
           }(),
       }) {
    bool threw = false;
    try {
      bool any = false;
      (void)crucible::BuildBatchStockMask(flags, any);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }
}

void TestGatedAblationFormatAndRef() {
  // Inkling-2-Mini geometry: 24 physical layers, 48 loop visits, hidden=2304, gated + post_conv enabled.
  const crucible::AblationGeometry ink_geom{24, 2304, 0, false, "inkling2", 48, true, true};
  auto unit_n = [](int n, int seed) {
    std::vector<float> v(static_cast<size_t>(n));
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      v[size_t(i)] = float(std::sin(0.19 * (i + 1) * (seed + 1)) + 0.015 * seed);
      sum += double(v[size_t(i)]) * v[size_t(i)];
    }
    for (float& x : v) x = float(x / std::sqrt(sum));
    return v;
  };
  auto gkey = [](int idx, const char* site, const char* part) {
    return "model.language_model.layers." + std::to_string(idx) + ".abl_" + site + "." + part;
  };
  const std::string meta_visit =
      "\"format\":\"crucible.ablate.4\",\"family\":\"inkling2\",\"hidden\":\"2304\","
      "\"index_space\":\"visit\",\"visits\":\"48\"";
  auto rejects_geom = [&](const std::vector<uint8_t>& bytes, const crucible::AblationGeometry& g, const char* needle) {
    try {
      (void)crucible::ParseAblationForGeometry(bytes, g);
    } catch (const std::invalid_argument& e) {
      if (!std::strstr(e.what(), needle)) {
        std::fprintf(stderr, "gated message '%s' lacks '%s'\n", e.what(), needle);
        assert(false);
      }
      return;
    }
    std::fprintf(stderr, "gated accepted file that should fail with '%s'\n", needle);
    assert(false);
  };

  // Valid visit-indexed post-ShortConv file with 1 detector-gated site (visit 47) and 1 ungated fallback (visit 0).
  const std::vector<float> r0 = unit_n(2304, 3);
  const std::vector<float> r47 = unit_n(2304, 17);
  std::vector<float> d47 = unit_n(2304, 29);
  for (float& x : d47) x *= 7.5f;  // Whitened Fisher detectors are non-unit.
  const std::vector<Tensor> valid = {
      {gkey(47, "post_mlp", "r"), "F32", {2304}, r47},
      {gkey(47, "post_mlp", "d"), "F32", {2304}, d47},
      {gkey(47, "post_mlp", "params"), "F32", {4}, {1.75f, 0.4f, 2.5f, 1.0f}},
      {gkey(0, "post_attn", "r"), "F32", {2304}, r0},
      {gkey(0, "post_attn", "params"), "F32", {4}, {1.1f, -0.25f, 0.0f, 1.0f}},
  };
  const auto valid_bytes = Safetensors(valid, "", meta_visit);
  const crucible::AblationSet set = crucible::ParseAblationForGeometry(valid_bytes, ink_geom);
  assert(set.format == "crucible.ablate.4");
  assert(set.visit_indexed);
  assert(set.sites.empty() && set.gated_sites.size() == 2);
  assert(set.gated_sites[0].index == 0 && set.gated_sites[0].kind == crucible::AblationKind::kPostAttn);
  assert(!set.gated_sites[0].HasDetector() && set.gated_sites[0].weight == 1.1f && set.gated_sites[0].offset == -0.25f);
  assert(set.gated_sites[1].index == 47 && set.gated_sites[1].kind == crucible::AblationKind::kPostMlp);
  assert(set.gated_sites[1].HasDetector() && set.gated_sites[1].weight == 1.75f &&
         set.gated_sites[1].threshold == 2.5f && set.gated_sites[1].clamp_positive);

  // Order-independent JSON: __metadata__ placed AFTER tensor entries must parse identically.
  {
    std::string hdr = "{";
    std::vector<uint8_t> payload;
    for (size_t i = 0; i < valid.size(); ++i) {
      const Tensor& t = valid[i];
      const size_t begin = payload.size();
      const auto* p = reinterpret_cast<const uint8_t*>(t.values.data());
      payload.insert(payload.end(), p, p + t.values.size() * sizeof(float));
      hdr += (i ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"F32\",\"shape\":[" +
             std::to_string(t.shape[0]) + "],\"data_offsets\":[" + std::to_string(begin) + "," +
             std::to_string(payload.size()) + "]}";
    }
    hdr += ",\"__metadata__\":{" + meta_visit + "}}";
    std::vector<uint8_t> late_meta(8);
    for (int i = 0; i < 8; ++i) late_meta[size_t(i)] = uint8_t(uint64_t(hdr.size()) >> (8 * i));
    late_meta.insert(late_meta.end(), hdr.begin(), hdr.end());
    late_meta.insert(late_meta.end(), payload.begin(), payload.end());
    const crucible::AblationSet set2 = crucible::ParseAblationForGeometry(late_meta, ink_geom);
    assert(set2.visit_indexed && set2.gated_sites.size() == 2 && set2.gated_sites[1].index == 47);
  }

  // Fail-closed validation checks:
  // 1. Disallowed family (Flash-Next / GLM without allow_gated / allow_post_conv).
  rejects_geom(valid_bytes, crucible::AblationGeometry{24, 2304, 0, false, "inkling2", 48, false, true}, "not supported");
  rejects_geom(valid_bytes, crucible::AblationGeometry{24, 2304, 0, false, "inkling2", 48, true, false}, "post_");
  rejects_geom(valid_bytes, crucible::AblationGeometry{24, 2304, 0, false, "inkling2", 0, true, true}, "visit");
  // 2. Out-of-range visit index (48 >= 48) and layer index (24 >= 24 in layer space).
  {
    std::vector<Tensor> oob = {
        {gkey(48, "post_attn", "r"), "F32", {2304}, r0},
        {gkey(48, "post_attn", "params"), "F32", {4}, {1.0f, 0.0f, 0.0f, 1.0f}},
    };
    rejects_geom(Safetensors(oob, "", meta_visit), ink_geom, "out of range");
  }
  {
    const std::string meta_layer =
        "\"format\":\"crucible.ablate.4\",\"family\":\"inkling2\",\"hidden\":\"2304\",\"index_space\":\"layer\"";
    std::vector<Tensor> oob = {
        {gkey(24, "post_attn", "r"), "F32", {2304}, r0},
        {gkey(24, "post_attn", "params"), "F32", {4}, {1.0f, 0.0f, 0.0f, 1.0f}},
    };
    rejects_geom(Safetensors(oob, "", meta_layer), ink_geom, "out of range");
  }
  // 3. Invalid index_space / wrong visits metadata / missing format.
  rejects_geom(Safetensors(valid, "", "\"format\":\"crucible.ablate.4\",\"index_space\":\"bogus\""), ink_geom, "index_space");
  rejects_geom(Safetensors(valid, "", "\"format\":\"crucible.ablate.4\",\"index_space\":\"visit\",\"visits\":\"24\""),
               ink_geom, "visits");
  rejects_geom(Safetensors(valid, "", "\"format\":\"crucible.ablate.3\""), ink_geom, "crucible.ablate.4");
  // 4. NaN/Inf in r, d, params; negative or huge weight; invalid clamp flag; non-zero threshold without d; zero d; non-unit r.
  {
    auto bad = valid;
    bad[0].values[5] = std::nanf("");
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "finite");
  }
  {
    auto bad = valid;
    bad[1].values[9] = std::numeric_limits<float>::infinity();
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "finite");
  }
  {
    auto bad = valid;
    bad[2].values[0] = -0.1f;
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "weight");
  }
  {
    auto bad = valid;
    bad[2].values[0] = 25.0f;
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "weight");
  }
  {
    auto bad = valid;
    bad[2].values[3] = 0.5f;
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "clamp");
  }
  {
    auto bad = valid;
    bad[4].values[2] = 1.5f;  // non-zero threshold with no detector d
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "threshold");
  }
  {
    auto bad = valid;
    bad[1].values.assign(2304, 0.0f);  // all-zero detector
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "detector");
  }
  {
    auto bad = valid;
    for (float& x : bad[0].values) x *= 1.05f;
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "unit");
  }
  {
    // Wrong params shape ([3] instead of [4]).
    std::vector<Tensor> bad = {
        {gkey(0, "post_attn", "r"), "F32", {2304}, r0},
        {gkey(0, "post_attn", "params"), "F32", {3}, {1.0f, 0.0f, 0.0f}},
    };
    rejects_geom(Safetensors(bad, "", meta_visit), ink_geom, "shape");
  }
  {
    // Missing params or missing r.
    rejects_geom(Safetensors({{gkey(0, "post_attn", "r"), "F32", {2304}, r0}}, "", meta_visit), ink_geom, "params");
    rejects_geom(Safetensors({{gkey(0, "post_attn", "params"), "F32", {4}, {1.0f, 0.0f, 0.0f, 1.0f}}}, "", meta_visit),
                 ink_geom, "needs r");
  }
  {
    // Mixing linear a/b with crucible.ablate.4.
    std::vector<Tensor> mix = valid;
    mix.push_back({gkey(1, "attn", "a"), "F32", {2304}, r0});
    mix.push_back({gkey(1, "attn", "b"), "F32", {2304}, r0});
    rejects_geom(Safetensors(mix, "", meta_visit), ink_geom, "crucible.ablate.4");
  }
  {
    // Truncated payload.
    auto trunc = valid_bytes;
    trunc.resize(trunc.size() - 8);
    rejects_geom(trunc, ink_geom, "payload");
  }
  {
    // HIGH-1 regression: linear a/b tensors on post_attn / post_mlp must be rejected
    // by ParseAblation (Flash-Next/Qwen4 allow_extended=true), ParseAblationForGeometry,
    // and LoadEngineAblationFile (unpinned crucible.ablate.3).
    const std::string meta_v3 = "\"format\":\"crucible.ablate.3\"";
    std::vector<Tensor> linear_post_attn = Pair(0, "post_attn", 1.0f);
    std::vector<Tensor> linear_post_mlp = Pair(0, "post_mlp", 1.0f);
    Rejects(Safetensors(linear_post_attn, "", meta_v3), "crucible.ablate.4");
    Rejects(Safetensors(linear_post_mlp, "", meta_v3), "crucible.ablate.4");

    // Combined unpinned crucible.ablate.3 file matching the exact review repro.
    std::vector<Tensor> combined = Pair(0, "attn", 1.0f);
    for (const Tensor& t : linear_post_attn) combined.push_back(t);
    for (const Tensor& t : linear_post_mlp) combined.push_back(t);
    const std::vector<uint8_t> combined_bytes = Safetensors(combined, "", meta_v3);
    Rejects(combined_bytes, "crucible.ablate.4");

    // Also verify Inkling2 geometry (allow_post_conv=true) rejects linear a/b on post_attn.
    const std::vector<Tensor> ink_lin_post = {
        {gkey(0, "post_attn", "a"), "F32", {2304}, r0},
        {gkey(0, "post_attn", "b"), "F32", {2304}, r0},
    };
    rejects_geom(Safetensors(ink_lin_post, "", meta_v3), ink_geom, "crucible.ablate.4");

    const std::string tmp_path = "/tmp/ablation_test_linear_post_conv.safetensors";
    struct Cleanup {
      std::string p;
      ~Cleanup() { std::remove(p.c_str()); }
    } cleanup{tmp_path};
    {
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      assert(out.good());
      out.write(reinterpret_cast<const char*>(combined_bytes.data()), std::streamsize(combined_bytes.size()));
      assert(out.good());
    }
    bool threw = false;
    try {
      (void)crucible::LoadEngineAblationFile(tmp_path);
    } catch (const std::invalid_argument& e) {
      assert(std::strstr(e.what(), "crucible.ablate.4") != nullptr);
      threw = true;
    }
    assert(threw);
  }

  // Exact CPU reference vs FP64 reference across all gate regimes:
  // (a) detector fires + clamped positive, (b) detector below threshold -> 0-ULP untouched,
  // (c) detector fires + dot(r,y) < c with clamp=true -> 0-ULP untouched,
  // (d) clamp=false (signed affine), (e) d==nullptr ungated fallback, (f) w==0 -> 0-ULP untouched.
  std::vector<float> y_base(2304);
  for (int i = 0; i < 2304; ++i) {
    y_base[size_t(i)] = float(std::cos(0.13 * i)) + 2.0f * r47[size_t(i)] + 0.5f * d47[size_t(i)];
  }
  const double dot_d_exact = [&] {
    double s = 0.0;
    for (int i = 0; i < 2304; ++i) s += double(y_base[size_t(i)]) * double(d47[size_t(i)]);
    return s;
  }();
  const double dot_r_exact = [&] {
    double s = 0.0;
    for (int i = 0; i < 2304; ++i) s += double(y_base[size_t(i)]) * double(r47[size_t(i)]);
    return s;
  }();
  assert(dot_d_exact > 5.0 && dot_r_exact > 1.0);

  auto check_case = [&](const float* d_ptr, float w, float c, float t, bool clamp, bool expect_untouched) {
    std::vector<float> got = y_base;
    crucible::AblateGatedInplaceRef(got.data(), 2304, r47.data(), d_ptr, w, c, t, clamp);
    std::vector<double> want(2304);
    crucible::AblateGatedRefFp64(y_base.data(), 2304, r47.data(), d_ptr, w, c, t, clamp, want.data());
    if (expect_untouched) {
      assert(std::memcmp(got.data(), y_base.data(), got.size() * sizeof(float)) == 0);
    } else {
      double max_delta = 0.0;
      for (int i = 0; i < 2304; ++i) max_delta = std::max(max_delta, std::fabs(double(got[size_t(i)]) - double(y_base[size_t(i)])));
      assert(max_delta > 1e-2);
    }
    double max_err = 0.0;
    for (int i = 0; i < 2304; ++i) max_err = std::max(max_err, std::fabs(double(got[size_t(i)]) - want[size_t(i)]));
    assert(max_err < 1e-4);
  };
  check_case(d47.data(), 1.75f, 0.4f, float(dot_d_exact - 1.0), true, false);   // fires + clamped positive
  check_case(d47.data(), 1.75f, 0.4f, float(dot_d_exact + 1.0), true, true);    // below threshold -> 0-ULP
  check_case(d47.data(), 1.75f, float(dot_r_exact + 1.0), float(dot_d_exact - 1.0), true, true);  // clamped to 0 -> 0-ULP
  check_case(d47.data(), 1.75f, float(dot_r_exact + 1.0), float(dot_d_exact - 1.0), false, false);  // signed affine
  check_case(nullptr, 1.75f, 0.4f, 0.0f, true, false);                          // ungated fallback
  check_case(d47.data(), 0.0f, 0.4f, -100.0f, true, true);                      // w=0 -> 0-ULP
}

void TestRsc06BoundedNonBlockingIo() {
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / ("crucible_ablation_rsc06_" + std::to_string(static_cast<long>(::getpid())));
  struct Cleanup {
    fs::path p;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } cleanup{dir};
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);

  auto expect_bad_file = [](const std::string& path, const char* label) {
    try {
      (void)crucible::ReadAblationFileBytes(path);
    } catch (const std::invalid_argument&) {
      return;
    }
    std::fprintf(stderr, "FAIL: ReadAblationFileBytes accepted %s\n", label);
    assert(false);
  };

  // Valid regular file reads exact bytes.
  const fs::path regular = dir / "valid.safetensors";
  const std::vector<uint8_t> payload = Safetensors(Pair(0, "attn", 1.0f));
  {
    std::ofstream out(regular, std::ios::binary | std::ios::trunc);
    assert(out.good());
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    assert(out.good());
  }
  assert(crucible::ReadAblationFileBytes(regular.string()) == payload);

  // FIFO must fail immediately without blocking.
  const fs::path fifo = dir / "ablation.fifo";
  assert(::mkfifo(fifo.c_str(), 0600) == 0);
  expect_bad_file(fifo.string(), "FIFO");

  // Symlink must fail closed.
  const fs::path link = dir / "ablation.link";
  fs::create_symlink(regular, link);
  expect_bad_file(link.string(), "symlink");

  // Directory, /dev/zero, oversized (> 16 MiB) sparse file, and missing path must fail closed.
  expect_bad_file(dir.string(), "directory");
  if (fs::exists("/dev/zero")) {
    expect_bad_file("/dev/zero", "/dev/zero");
  }
  {
    const fs::path big = dir / "oversized.safetensors";
    const int fd = ::open(big.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    assert(fd >= 0);
    assert(::ftruncate(fd, static_cast<off_t>(crucible::kAblationMaxBytes + 1)) == 0);
    ::close(fd);
    expect_bad_file(big.string(), "oversized >16 MiB file");
  }
  expect_bad_file((dir / "missing.safetensors").string(), "missing file");
}

}  // namespace

int main(int argc, char** argv) {
  TestSha256();
  TestParse();
  TestPackLayout();
  TestPin();
  TestReference();
  TestRank2AndFamilies();
  TestCraftedOffsetsAndBatchStockMask();
  TestGatedAblationFormatAndRef();
  TestRsc06BoundedNonBlockingIo();
  std::puts("ablation_test: ok");
  int refused = 0;
  for (int i = 1; i < argc; ++i) refused += CheckPackFile(argv[i]) ? 0 : 1;
  return refused == 0 ? 0 : 1;
}
