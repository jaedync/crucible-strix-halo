// Host C++20 tests for the Inkling 2 Mini DFlash 2 drafter: pinned upstream geometry and config.json, 81-tensor
// manifest and fail-closed safetensors reader, BF16 loader, and CPU oracle laws (grouped conv, bidirectional
// sliding-window attention, context ring, after-correction selector softcap, greedy and sampled walks, lossless verify).
#include "../../engine/model/inkling2/dflash_cpu_forward.h"
#include "../../engine/model/inkling2/dflash_geometry.h"
#include "../../engine/model/inkling2/dflash_pack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::inkling2;

static int g_failures = 0;
#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)
#define CHECK_THROWS(expr)                                                         \
  do {                                                                             \
    bool threw = false;                                                            \
    try {                                                                          \
      (void)(expr);                                                                \
    } catch (const std::exception&) {                                              \
      threw = true;                                                                \
    }                                                                              \
    if (!threw) {                                                                  \
      std::fprintf(stderr, "FAIL %s:%d: expected throw: %s\n", __FILE__, __LINE__, #expr); \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)

// Verbatim upstream config.json (incoai/Inkling-2-Mini-DFlash2 @ 4f9088ea66c21f2b99ed657d1941c306b03e84d2).
static const char* kUpstreamConfig = R"JSON({
  "architectures": [
    "DFlash2DraftModel"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": null,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "final_logit_softcapping": 30.0,
    "mask_token_id": 200056,
    "selector_rank": 256,
    "selector_softcap_mode": "after_correction",
    "selector_top_k": 16,
    "target_layer_ids": [
      5,
      23,
      41,
      48
    ]
  },
  "dtype": "bfloat16",
  "eos_token_id": null,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 2304,
  "initializer_range": 0.02,
  "intermediate_size": 6912,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "max_position_embeddings": 1048576,
  "max_window_layers": 5,
  "model_type": "qwen3",
  "num_attention_heads": 32,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 48,
  "pad_token_id": null,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "sliding_window": 2048,
  "tie_word_embeddings": false,
  "transformers_version": "5.12.1",
  "use_cache": false,
  "use_sliding_window": true,
  "vocab_size": 201024
})JSON";

static std::string Replace(std::string s, const std::string& a, const std::string& b) {
  const size_t p = s.find(a);
  if (p == std::string::npos) {
    std::fprintf(stderr, "test bug: pattern not found: %s\n", a.c_str());
    std::abort();
  }
  return s.replace(p, a.size(), b);
}

struct Lcg {
  uint64_t s;
  explicit Lcg(uint64_t seed) : s(seed) {}
  float Next() {  // [-1, 1)
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return float((s >> 40) & 0xFFFFFF) / float(1 << 23) - 1.0f;
  }
};

static void TestGeometry() {
  constexpr auto g = kInkling2MiniDFlash;
  static_assert(g.IsValid());
  static_assert(ValidateDFlashAgainstTarget(kInkling2MiniDFlash, kInkling2Mini));
  static_assert(ValidateDFlashAgainstTarget(kInkling2TinyDFlash, kInkling2Tiny));
  static_assert(kInkling2Mini.LogicalApps() == 48);
  CHECK(g.ConvGroups() == 144);
  CHECK(g.ConvProjOut() == 576);
  CHECK(g.FeatureWidth() == 9216);
  CHECK(g.GqaRatio() == 4);
  CHECK(g.Proposals() == 7);
  CHECK(DFlashRingKvBytes(g) == 40ULL * 1024 * 1024);
  CHECK(DFlashTapAfterApp(g, kInkling2Mini, 4) == 0);
  CHECK(DFlashTapAfterApp(g, kInkling2Mini, 22) == 1);
  CHECK(DFlashTapAfterApp(g, kInkling2Mini, 40) == 2);
  CHECK(DFlashTapAfterApp(g, kInkling2Mini, 47) == -1);  // id 48 is the final-norm row, not app 47 output
  CHECK(DFlashTapAfterApp(g, kInkling2Mini, 5) == -1);
  CHECK(DFlashFinalNormTap(g) == 3);
  CHECK(DFlashTapForEmbedding(g) == -1);
  auto bad = g;
  bad.target_layer_ids[3] = 47;
  CHECK(!ValidateDFlashAgainstTarget(bad, kInkling2Mini));
  bad = g;
  bad.unpadded_vocab = 201024;
  CHECK(!ValidateDFlashAgainstTarget(bad, kInkling2Mini));
  bad = g;
  bad.target_layer_ids = {5, 5, 41, 48, 0, 0, 0, 0};
  CHECK(!bad.IsValid());
  auto inf_g = kInkling2MiniDFlash;
  inf_g.rms_norm_eps = std::numeric_limits<float>::infinity();
  CHECK(!inf_g.IsValid());
  inf_g = kInkling2MiniDFlash;
  inf_g.final_logit_softcap = std::numeric_limits<float>::infinity();
  CHECK(!inf_g.IsValid());
}

static fs::path g_dir;

static void TestConfig() {
  const std::string up = kUpstreamConfig;
  const auto g = ParseDFlashConfigText(up, kInkling2Mini);
  CHECK(g == kInkling2MiniDFlash);
  // Matching widths and vocabulary alone do not establish the selector or tap contract.
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "      23,", "      24,"), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"selector_top_k\": 16", "\"selector_top_k\": 8"), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"sliding_window\": 2048", "\"sliding_window\": 4096"), kInkling2Mini));
  const auto routed = kInkling2Mini.WithRoute({.top_k = 16, .alpha_norm = false});
  CHECK(ParseDFlashConfigText(up, routed) == kInkling2MiniDFlash);
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"sliding_window\": 2048", "\"sliding_window\": 65536"), routed));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"is_causal\": false", "\"is_causal\": true"), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"after_correction\"", "\"before_correction\""), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "      48\n", "      47\n"), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"num_target_layers\": 48", "\"num_target_layers\": 24"),
                                     kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"DFlash2DraftModel\"", "\"DFlashDraftModel\""), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"mask_token_id\": 200056", "\"mask_token_id\": 200100"),
                                     kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\""),
                                     kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(Replace(up, R"("rope_theta": 10000.0)",
                                             R"("rope_theta": 5000.0, "rope_theta": 10000.0)"), kInkling2Mini));
  CHECK_THROWS(ParseDFlashConfigText(up, kInkling2Tiny));
  // A second field must not replace a conflicting description of the same tensor.
  for (const char* field : {R"("dtype":"F16")", R"("shape":[2])", R"("data_offsets":[2,4])"}) {
    const std::string json = std::string(R"({"x":{)") + field +
        R"(,"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})";
    CHECK_THROWS(ParseDFlashSafetensorsHeader(json, json.size(), 8 + json.size() + 2, "duplicate"));
  }
  // Overflow and size-cap hardening checks.
  CHECK_THROWS(DFlashElems({4294967296LL, 4294967296LL}));
  CHECK_THROWS(ParseDFlashSafetensorsHeader("{}", std::numeric_limits<uint64_t>::max(), 16, "overflow"));
  CHECK_THROWS(ParseDFlashSafetensorsHeader(
      "{\"x\":{\"dtype\":\"BF16\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,0]}}", 80, 100, "mul"));
  {
    const fs::path big = g_dir / "oversized_config.json";
    std::ofstream out(big, std::ios::binary);
    out << std::string((1ULL << 20) + 16, ' ');
    out.close();
    CHECK_THROWS(ParseDFlashConfigJson(big.string(), kInkling2Mini));
  }
}

static void TestManifest() {
  const auto m = DFlashTensorManifest(kInkling2MiniDFlash);
  CHECK(m.size() == 81);
  uint64_t bytes = 0;
  for (const auto& s : m) bytes += DFlashElems(s.shape) * 2;
  CHECK(bytes == 989966848ULL);  // data bytes of the pinned upstream model.safetensors
  // Optional: validate the real pinned header (first 8 + 8760 bytes of model.safetensors, 989975616 bytes total).
  if (const char* p = std::getenv("INKLING2_DFLASH_HEADER")) {
    std::ifstream f(p, std::ios::binary);
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    CHECK(raw.size() >= 8);
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | uint8_t(raw[size_t(i)]);
    CHECK(n == 8760);
    const auto h = ParseDFlashSafetensorsHeader(raw.substr(8, size_t(n)), n, 989975616ULL, p);
    CHECK(ValidateDFlashHeader(h, kInkling2MiniDFlash) == 81);
    CHECK(h.tensors.at("norm.weight").end == 989975616ULL);
    std::printf("pinned upstream header: 81 tensors validated\n");
  }
}

// Writes a BF16 safetensors file for the given manifest with deterministic values.
static void WriteFixture(const fs::path& path, const Inkling2DFlashGeometry& g, uint64_t seed,
                         const std::string& drop = "", const std::string& f32_name = "", bool extra = false,
                         bool overlap = false) {
  auto m = DFlashTensorManifest(g);
  if (extra) m.push_back({"extra.weight", {4}});
  std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
  std::vector<uint8_t> data;
  Lcg rng(seed);
  uint64_t off = 0;
  for (const auto& s : m) {
    if (s.name == drop) continue;
    const bool f32 = s.name == f32_name;
    const uint64_t n = DFlashElems(s.shape);
    const bool is_norm = s.name.find("norm") != std::string::npos;
    const bool is_base = s.name.find("base_kernel") != std::string::npos;
    for (uint64_t i = 0; i < n; ++i) {
      float v = rng.Next() * 0.25f;
      if (is_norm) v = 1.0f + 0.1f * v;
      if (is_base) v = ((i / uint64_t(g.hidden)) % uint64_t(g.conv_taps) == 0 ? 1.0f : 0.0f) + 0.2f * v;
      if (f32) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        data.insert(data.end(), b, b + 4);
      } else {
        const uint16_t h = DFlashF32ToBf16(v);
        data.push_back(uint8_t(h & 0xFF));
        data.push_back(uint8_t(h >> 8));
      }
    }
    const uint64_t len = n * (f32 ? 4 : 2);
    const uint64_t begin = overlap && off >= 2 ? off - 2 : off;
    hdr += ",\"" + s.name + "\":{\"dtype\":\"" + (f32 ? "F32" : "BF16") + "\",\"shape\":[";
    for (size_t i = 0; i < s.shape.size(); ++i) hdr += (i ? "," : "") + std::to_string(s.shape[i]);
    hdr += "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(begin + len) + "]}";
    off += len;
  }
  hdr += "}";
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = hdr.size();
  for (int i = 0; i < 8; ++i) f.put(char((n >> (8 * i)) & 0xFF));
  f.write(hdr.data(), std::streamsize(hdr.size()));
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

static Inkling2DFlashWeights TinyWeights(uint64_t seed = 7) {
  const fs::path p = g_dir / ("tiny_" + std::to_string(seed) + ".safetensors");
  WriteFixture(p, kInkling2TinyDFlash, seed);
  return LoadDFlashWeights(p.string(), kInkling2TinyDFlash);
}

static void TestPack() {
  const auto g = kInkling2TinyDFlash;
  const auto w = TinyWeights();
  CHECK(w.layers.size() == 2);
  CHECK(w.fc.size() == size_t(g.hidden) * size_t(g.FeatureWidth()));
  CHECK(w.sel_pred.size() == size_t(g.vocab) * size_t(g.selector_rank));
  CHECK(w.layers[1].attn_conv_base.size() == size_t(2 * g.conv_taps * g.hidden));
  const fs::path p = g_dir / "bad.safetensors";
  WriteFixture(p, g, 1, "layers.1.self_attn.q_norm.weight");
  CHECK_THROWS(LoadDFlashWeights(p.string(), g));
  WriteFixture(p, g, 1, "", "norm.weight");
  CHECK_THROWS(LoadDFlashWeights(p.string(), g));
  WriteFixture(p, g, 1, "", "", /*extra=*/true);
  CHECK_THROWS(LoadDFlashWeights(p.string(), g));
  WriteFixture(p, g, 1, "", "", false, /*overlap=*/true);
  CHECK_THROWS(LoadDFlashWeights(p.string(), g));
  WriteFixture(p, g, 1);
  fs::resize_file(p, fs::file_size(p) - 1);  // truncated data
  CHECK_THROWS(LoadDFlashWeights(p.string(), g));
}

static void TestBf16() {
  CHECK(DFlashF32ToBf16(1.0f) == 0x3F80);
  CHECK(DFlashF32ToBf16(1.00390625f) == 0x3F80);  // exact tie rounds to even
  CHECK(DFlashF32ToBf16(1.01171875f) == 0x3F82);  // tie with odd low bit rounds up
  CHECK(std::isnan(DFlashBf16ToF32(DFlashF32ToBf16(NAN))));
  CHECK(DFlashSoftcap(1000.0f, 30.0f) <= 30.0f);
}

static void TestGroupedConv() {
  const auto g = kInkling2TinyDFlash;
  const int D = g.hidden, NC = g.ConvProjOut(), Bk = 3;
  std::vector<float> x(size_t(Bk) * D), proj(size_t(Bk) * NC, 0.0f), y(x.size());
  for (size_t i = 0; i < x.size(); ++i) x[i] = DFlashRoundBf16(0.01f * float(i) - 0.3f);
  std::vector<uint16_t> base(size_t(2 * g.conv_taps * D), 0);
  for (int c = 0; c < D; ++c) base[size_t(c)] = DFlashF32ToBf16(1.0f);  // side 0 tap 0 = 1
  dflash_ops::GroupedConv(g, x.data(), proj.data(), base.data(), 0, Bk, y.data());
  CHECK(y == x);
  // side 0 tap 1 delta of group 1 on row 2 = 0.5; base tap 1 = 0.
  const int G = g.ConvGroups();
  proj[size_t(2) * NC + size_t(0 * g.conv_taps * G + 1 * G + 1)] = 0.5f;
  dflash_ops::GroupedConv(g, x.data(), proj.data(), base.data(), 0, Bk, y.data());
  const int c = 1 * g.conv_group_size + 2;
  CHECK(y[size_t(2) * D + c] == DFlashRoundBf16(x[size_t(2) * D + c] + 0.5f * x[size_t(1) * D + c]));
  CHECK(y[size_t(2) * D + 0] == x[size_t(2) * D + 0]);
  // Row 0 never reads a previous row, whatever its tap-1 delta.
  proj[size_t(0 * g.conv_taps * G + 1 * G + 0)] = 9.0f;
  dflash_ops::GroupedConv(g, x.data(), proj.data(), base.data(), 0, Bk, y.data());
  CHECK(y[0] == x[0]);
  // Side 1 reads the second half of the projection.
  std::vector<float> y1(x.size());
  dflash_ops::GroupedConv(g, x.data(), proj.data(), base.data(), 1, Bk, y1.data());
  CHECK(y1[0] == 0.0f);  // side-1 base is zero and side-1 delta is zero
}

static void TestContextAndAttention() {
  const auto g = kInkling2TinyDFlash;  // window 6, block 4
  const auto w = TinyWeights();
  Inkling2DFlashState st(g);
  Lcg rng(3);
  std::vector<float> feats(size_t(12) * g.FeatureWidth());
  for (auto& f : feats) f = rng.Next();
  CommitDFlashContext(w, feats.data(), 3, 0, &st);
  CHECK(st.end == 3 && st.valid == 3);
  CommitDFlashContext(w, feats.data(), 5, 3, &st);
  CHECK(st.end == 8 && st.valid == 6);  // capped at the window
  CommitDFlashContext(w, feats.data(), 2, 10, &st);
  CHECK(st.end == 12 && st.valid == 2);  // a gap drops the old suffix
  CHECK(st.RowsAt(11) == 0);
  CHECK_THROWS(CommitDFlashContext(w, feats.data(), 2, 63, &st));

  // Attention window law at pos = 10 with 6 valid rows (positions 4..9).
  st.end = 10;
  st.valid = 6;
  for (auto& v : st.k) v = DFlashF32ToBf16(rng.Next());
  for (auto& v : st.v) v = DFlashF32ToBf16(rng.Next());
  const int Bk = g.block_size, Q = g.QDim(), KV = g.KvDim();
  std::vector<float> q(size_t(Bk) * Q), kb(size_t(Bk) * KV), vb(size_t(Bk) * KV), o1(q.size()), o2(q.size());
  for (auto& x : q) x = rng.Next();
  for (auto& x : kb) x = rng.Next();
  for (auto& x : vb) x = rng.Next();
  DFlashBlockAttention(g, st, 0, 10, q.data(), kb.data(), vb.data(), o1.data());
  // Row r reads context from max(4, 10 + r - 5) = 5, 6, 7, 8. Change position 6 in layer 0.
  const size_t off = st.RowOffset(0, 6);
  for (int i = 0; i < KV; ++i) st.v[off + size_t(i)] = DFlashF32ToBf16(5.0f);
  DFlashBlockAttention(g, st, 0, 10, q.data(), kb.data(), vb.data(), o2.data());
  auto row_same = [&](int r) {
    for (int i = 0; i < Q; ++i) if (o1[size_t(r) * Q + i] != o2[size_t(r) * Q + i]) return false;
    return true;
  };
  CHECK(!row_same(0) && !row_same(1) && row_same(2) && row_same(3));
  // Bidirectional block: row 0 sees block row 3.
  DFlashBlockAttention(g, st, 0, 10, q.data(), kb.data(), vb.data(), o1.data());
  for (int i = 0; i < KV; ++i) vb[size_t(3) * KV + i] += 1.0f;
  DFlashBlockAttention(g, st, 0, 10, q.data(), kb.data(), vb.data(), o2.data());
  CHECK(!row_same(0));
  // With a context gap, only block rows count: softmax of one-row blocks equals that row.
  st.end = 0;
  st.valid = 0;
  DFlashBlockAttention(g, st, 0, 10, q.data(), kb.data(), vb.data(), o1.data());
  for (const float x : o1) CHECK(std::isfinite(x));
}

static void TestDraftBlock() {
  const auto g = kInkling2TinyDFlash;
  const auto w = TinyWeights();
  Inkling2DFlashState st(g);
  Lcg rng(11);
  std::vector<float> feats(size_t(5) * g.FeatureWidth()), emb(size_t(g.block_size) * g.hidden);
  for (auto& f : feats) f = rng.Next();
  for (auto& e : emb) e = rng.Next();
  CommitDFlashContext(w, feats.data(), 5, 0, &st);
  const auto h1 = DraftDFlashBlock(w, st, emb.data(), 5);
  const auto h2 = DraftDFlashBlock(w, st, emb.data(), 5);
  CHECK(h1.size() == size_t(g.Proposals()) * g.hidden);
  CHECK(h1 == h2);
  for (float x : h1) CHECK(std::isfinite(x) && x == DFlashRoundBf16(x));
  emb[0] += 0.5f;  // anchor row reaches every proposal through attention
  const auto h3 = DraftDFlashBlock(w, st, emb.data(), 5);
  bool last_row_changed = false;
  for (int i = 0; i < g.hidden; ++i) {
    if (h3[size_t(g.Proposals() - 1) * g.hidden + i] != h1[size_t(g.Proposals() - 1) * g.hidden + i]) {
      last_row_changed = true;
    }
  }
  CHECK(last_row_changed);
  CHECK_THROWS(DraftDFlashBlock(w, st, emb.data(), 61));
}

static void TestSelector() {
  const auto g = kInkling2TinyDFlash;
  auto w = TinyWeights();
  const int K = g.selector_top_k, R = g.selector_rank, P = g.Proposals();
  // Candidates: unpadded mask and tie order.
  std::vector<float> unembed(size_t(g.vocab) * g.hidden, 0.0f), hidden(size_t(P) * g.hidden, 0.0f);
  for (int e = 0; e < P; ++e) hidden[size_t(e) * g.hidden] = 1.0f;
  for (int v = 0; v < g.vocab; ++v) unembed[size_t(v) * g.hidden] = float(v % 7);
  unembed[size_t(45) * g.hidden] = 100.0f;  // padded row beyond unpadded_vocab (40) must never win
  std::vector<int> cand(size_t(P) * K);
  std::vector<float> unary(cand.size());
  DFlashCandidates(g, unembed.data(), hidden.data(), P, cand.data(), unary.data());
  CHECK(cand[0] == 6 && cand[1] == 13 && cand[2] == 20 && cand[3] == 27);  // value 6, ids ascending
  for (int id : cand) CHECK(id < g.unpadded_vocab);

  // Zero codebooks: scores are softcap(unary) and the greedy path takes candidate 0 at every slot.
  std::fill(w.sel_pred.begin(), w.sel_pred.end(), uint16_t(0));
  std::vector<float> hproj(size_t(P) * R, 1.0f);
  std::vector<float> un2(cand.size());
  for (int e = 0; e < P; ++e) for (int c = 0; c < K; ++c) un2[size_t(e) * K + c] = float(K - c) * 20.0f;
  auto s = BuildDFlashLattice(w, hproj.data(), cand.data(), un2.data(), P, /*anchor=*/3);
  CHECK(s[1] == DFlashSoftcap(un2[1], 30.0f));
  for (float x : s) CHECK(std::fabs(x) <= 30.0f);
  std::vector<int> path(static_cast<size_t>(P)), tok(static_cast<size_t>(P));
  DFlashGreedyWalk(g, s.data(), cand.data(), P, path.data(), tok.data());
  for (int e = 0; e < P; ++e) CHECK(path[size_t(e)] == 0 && tok[size_t(e)] == cand[size_t(e) * K]);

  // The anchor row of the predecessor codebook drives slot 0 only through the anchor.
  for (int r = 0; r < R; ++r) w.sel_pred[size_t(3) * R + r] = DFlashF32ToBf16(1.0f);
  for (int c = 0; c < K; ++c) {
    for (int r = 0; r < R; ++r) {
      w.sel_succ[size_t(cand[size_t(c)]) * R + r] = DFlashF32ToBf16(c == K - 1 ? 2.0f : 0.0f);
    }
  }
  std::vector<float> un0(cand.size(), 0.0f);
  s = BuildDFlashLattice(w, hproj.data(), cand.data(), un0.data(), P, 3);
  // Bookworm libm can differ from compiler-folded tanhf by one ULP. Keep
  // the exact comparison, but evaluate both softcaps at run time.
  const volatile float correction = DFlashRoundBf16(2.0f * R);
  CHECK(s[size_t(K - 1)] == DFlashSoftcap(correction, 30.0f));
  DFlashGreedyWalk(g, s.data(), cand.data(), P, path.data(), tok.data());
  CHECK(path[0] == K - 1);
  // After-correction softcap: cap(unary + dot), not cap(unary) + dot.
  std::fill(un0.begin(), un0.end(), 25.0f);
  s = BuildDFlashLattice(w, hproj.data(), cand.data(), un0.data(), P, 3);
  CHECK(s[size_t(K - 1)] == DFlashSoftcap(25.0f + correction, 30.0f));
  CHECK(s[size_t(K - 1)] < 30.0f);

  // Sampled walk law: u = 0 -> index 0; u near 1 -> last index; q rows are softmax(scores / T).
  std::vector<float> u(static_cast<size_t>(P), 0.0f), q(static_cast<size_t>(P) * K);
  DFlashSampleWalk(g, s.data(), cand.data(), P, u.data(), 1.0f, path.data(), tok.data(), q.data());
  CHECK(path[0] == 0);
  std::fill(u.begin(), u.end(), 0.9999999f);
  DFlashSampleWalk(g, s.data(), cand.data(), P, u.data(), 1.0f, path.data(), tok.data(), q.data());
  for (int e = 0; e < P; ++e) CHECK(path[size_t(e)] == K - 1 || q[size_t(e) * K + K - 1] < 1e-6f);
  float qsum = 0.0f;
  for (int c = 0; c < K; ++c) qsum += q[size_t(c)];
  CHECK(std::fabs(qsum - 1.0f) < 1e-5f);
  CHECK_THROWS(DFlashSampleWalk(g, s.data(), cand.data(), P, u.data(), 0.0f, path.data(), tok.data(), q.data()));
  // A finite positive temperature can overflow the unshifted scores.
  DFlashSampleWalk(g, s.data(), cand.data(), 1, u.data(), std::numeric_limits<float>::min(),
                   path.data(), tok.data(), q.data());
  CHECK(path[0] == K - 1 && q[size_t(K - 1)] == 1.0f);
}

// Exact law: draft from q, accept with min(1, p/q), else residual -> the emitted token has distribution p.
static void TestLosslessVerify() {
  const int V = 12, K = 4;
  Lcg rng(5);
  for (int trial = 0; trial < 50; ++trial) {
    std::vector<float> p(V), q(K);
    float zp = 0.0f, zq = 0.0f;
    for (auto& x : p) { x = std::fabs(rng.Next()) + (trial % 3 == 0 ? 0.0f : 0.01f); zp += x; }
    for (auto& x : q) { x = std::fabs(rng.Next()) + 0.01f; zq += x; }
    for (auto& x : p) x /= zp;
    for (auto& x : q) x /= zq;
    const int cand[K] = {1, 4, 7, 11};
    std::vector<double> res;
    const double z = DFlashResidual(p.data(), V, cand, q.data(), K, &res);
    double accept_total = 0.0;
    std::vector<double> out(V, 0.0);
    for (int c = 0; c < K; ++c) {
      const double a = std::min(1.0, double(p[size_t(cand[c])]) / double(q[size_t(c)]));
      accept_total += q[size_t(c)] * a;
      out[size_t(cand[c])] += q[size_t(c)] * a;
    }
    for (int v = 0; v < V; ++v) if (z > 0) out[size_t(v)] += (1.0 - accept_total) * res[size_t(v)] / z;
    for (int v = 0; v < V; ++v) CHECK(std::fabs(out[size_t(v)] - p[size_t(v)]) < 1e-6);
  }
  CHECK(DFlashAcceptDraft(0.5f, 0.25f, 0.99f));
  CHECK(!DFlashAcceptDraft(0.1f, 0.5f, 0.3f));
}

struct HangGuard {
  HangGuard() { ::alarm(10); }
  HangGuard(const HangGuard&) = delete;
  HangGuard& operator=(const HangGuard&) = delete;
  ~HangGuard() { ::alarm(0); }
};

template <class Fn>
static int CountOpens(const fs::path& path, Fn&& fn) {
  const int fd = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
  CHECK(fd >= 0 && ::inotify_add_watch(fd, path.c_str(), IN_OPEN | IN_ACCESS | IN_CLOSE_NOWRITE) >= 0);
  fn();
  int opens = 0;
  alignas(inotify_event) char buf[4096];
  for (ssize_t n; (n = ::read(fd, buf, sizeof(buf))) > 0;) {
    for (ssize_t i = 0; i < n;) {
      const auto* e = reinterpret_cast<const inotify_event*>(buf + i);
      CHECK((e->mask & IN_Q_OVERFLOW) == 0);
      opens += (e->mask & IN_OPEN) != 0;
      i += ssize_t(sizeof(inotify_event) + e->len);
    }
  }
  ::close(fd);
  return opens;
}

static void TestSecurityPr9() {
  // SEC-10: 64-bit overflow checks in IsValid() and saturating DFlashRingKvBytes().
  {
    auto bad = kInkling2TinyDFlash;
    bad.q_heads = (1 << 27) + 1;
    bad.kv_heads = (1 << 27) + 1;
    bad.head_dim = 32;
    CHECK(!bad.IsValid());

    const std::string bad_json = R"JSON({
      "architectures": ["DFlash2DraftModel"],
      "is_causal": false,
      "use_sliding_window": true,
      "layer_types": ["sliding_attention", "sliding_attention"],
      "hidden_act": "silu",
      "attention_bias": false,
      "tie_word_embeddings": false,
      "num_target_layers": 16,
      "hidden_size": 32,
      "intermediate_size": 48,
      "num_hidden_layers": 2,
      "num_attention_heads": 134217729,
      "num_key_value_heads": 134217729,
      "head_dim": 32,
      "vocab_size": 48,
      "max_position_embeddings": 64,
      "sliding_window": 6,
      "rms_norm_eps": 1e-6,
      "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
      "dflash_config": {
        "block_size": 4,
        "conv_group_size": 4,
        "conv_kernel_size": 2,
        "final_logit_softcapping": 30.0,
        "mask_token_id": 39,
        "selector_rank": 8,
        "selector_softcap_mode": "after_correction",
        "selector_top_k": 4,
        "target_layer_ids": [2, 6, 10, 16]
      }
    })JSON";
    CHECK_THROWS(ParseDFlashConfigText(bad_json, kInkling2Tiny));

    bad = kInkling2TinyDFlash;
    bad.hidden = 1 << 29;
    bad.conv_group_size = 1 << 29;
    bad.num_taps = 4;
    CHECK(!bad.IsValid());  // FeatureWidth() overflows int32

    bad = kInkling2TinyDFlash;
    bad.hidden = 1 << 30;
    bad.conv_group_size = 1;
    bad.conv_taps = 2;
    bad.num_taps = 1;
    bad.target_layer_ids = {16, 0, 0, 0, 0, 0, 0, 0};
    CHECK(!bad.IsValid());  // ConvProjOut() overflows int32

    bad = kInkling2TinyDFlash;
    bad.sliding_window = bad.max_context + 1;
    CHECK(!bad.IsValid());

    auto huge = kInkling2TinyDFlash;
    huge.layers = 1 << 20;
    huge.sliding_window = 1 << 28;
    huge.max_context = 1 << 28;
    huge.q_heads = 1 << 20;
    huge.kv_heads = 1 << 20;
    huge.head_dim = 2;
    CHECK(huge.IsValid());
    CHECK(DFlashRingKvBytes(huge) == std::numeric_limits<uint64_t>::max());

    // Pure-host checked device state and workspace planners throw std::overflow_error on overflow.
    {
      const auto ok_state = PlanDFlashDeviceStateBytes(kInkling2MiniDFlash, 256);
      CHECK(ok_state.kv_bytes == 20ULL * 1024 * 1024);
      CHECK(ok_state.total_bytes >= 2 * ok_state.kv_bytes + ok_state.pending_bytes);
      const auto ok_ws = PlanDFlashWorkspaceBytes(kInkling2MiniDFlash, 256, 1);
      CHECK(ok_ws.logits_stride_cap == 201088 && ok_ws.total_bytes > 0);

      bool threw_state_ovf = false;
      try {
        (void)PlanDFlashDeviceStateBytes(huge, 256);
      } catch (const std::overflow_error&) {
        threw_state_ovf = true;
      }
      CHECK(threw_state_ovf);

      auto ws_vocab_ovf = kInkling2TinyDFlash;
      ws_vocab_ovf.vocab = std::numeric_limits<int>::max();
      CHECK(ws_vocab_ovf.IsValid());
      bool threw_ws_vocab = false;
      try {
        (void)PlanDFlashWorkspaceBytes(ws_vocab_ovf, 256, 1);
      } catch (const std::overflow_error&) {
        threw_ws_vocab = true;
      }
      CHECK(threw_ws_vocab);

      auto ws_sum_ovf = kInkling2TinyDFlash;
      ws_sum_ovf.hidden = 1 << 30;
      ws_sum_ovf.conv_group_size = 1 << 30;
      ws_sum_ovf.conv_taps = 1;
      ws_sum_ovf.num_taps = 1;
      ws_sum_ovf.target_layer_ids = {16, 0, 0, 0, 0, 0, 0, 0};
      ws_sum_ovf.q_heads = 1 << 29;
      ws_sum_ovf.kv_heads = 1 << 29;
      ws_sum_ovf.head_dim = 2;
      ws_sum_ovf.intermediate = 1 << 30;
      CHECK(ws_sum_ovf.IsValid());
      bool threw_ws_sum = false;
      try {
        (void)PlanDFlashWorkspaceBytes(ws_sum_ovf, 1 << 30, 1);
      } catch (const std::overflow_error&) {
        threw_ws_sum = true;
      }
      CHECK(threw_ws_sum);
    }
  }

  // SEC-19: bpe == 0 rejected, malformed header throws instead of exiting, single-open load, HF symlinks, FIFO reject.
  {
    const std::string bad_dtype = R"({"x":{"dtype":"Q99","shape":[4096],"data_offsets":[0,0]}})";
    CHECK_THROWS(ParseDFlashSafetensorsHeader(bad_dtype, bad_dtype.size(), 8 + bad_dtype.size(), "bad_dtype"));
    const std::string malformed = "{bad";
    CHECK_THROWS(ParseDFlashSafetensorsHeader(malformed, malformed.size(), 8 + malformed.size(), "malformed"));

    const fs::path blobs = g_dir / "blobs";
    const fs::path snap = g_dir / "snapshots" / "rev1";
    fs::create_directories(blobs);
    fs::create_directories(snap);
    const fs::path blob_model = blobs / "sha_model";
    const fs::path blob_cfg = blobs / "sha_cfg";
    WriteFixture(blob_model, kInkling2TinyDFlash, 17);
    {
      std::ofstream out(blob_cfg, std::ios::binary);
      out << kUpstreamConfig;
    }
    const fs::path sym_model = snap / "model.safetensors";
    const fs::path sym_cfg = snap / "config.json";
    fs::create_symlink("../../blobs/sha_model", sym_model);
    fs::create_symlink("../../blobs/sha_cfg", sym_cfg);

    CHECK(ParseDFlashConfigJson(sym_cfg.string(), kInkling2Mini) == kInkling2MiniDFlash);
    CHECK(CountOpens(blob_model, [&] {
            const auto loaded = LoadDFlashWeights(sym_model.string(), kInkling2TinyDFlash);
            CHECK(loaded.layers.size() == size_t(kInkling2TinyDFlash.layers));
          }) == 1);
    {
      const dflash_detail::ScopedFd sfd(sym_model.string());
      uint8_t byte = 0;
      CHECK_THROWS(dflash_detail::PreadExact(sfd.fd, std::numeric_limits<uint64_t>::max() - 1, &byte, 1, "ovf"));
    }

    const fs::path fifo_cfg = g_dir / "fifo_config.json";
    const fs::path fifo_st = g_dir / "fifo_model.safetensors";
    CHECK(::mkfifo(fifo_cfg.c_str(), 0600) == 0);
    CHECK(::mkfifo(fifo_st.c_str(), 0600) == 0);
    {
      const HangGuard guard;
      CHECK_THROWS(ParseDFlashConfigJson(fifo_cfg.string(), kInkling2Mini));
      CHECK_THROWS(ReadDFlashSafetensorsHeader(fifo_st.string()));
      CHECK_THROWS(LoadDFlashWeights(fifo_st.string(), kInkling2TinyDFlash));
    }
  }
}

int main() {
  char tmpl[] = "/tmp/inkling2_dflash_XXXXXX";
  const char* td = std::getenv("TMPDIR");
  std::string base = td ? std::string(td) + "/inkling2_dflash_XXXXXX" : std::string(tmpl);
  std::vector<char> buf(base.begin(), base.end());
  buf.push_back('\0');
  if (!mkdtemp(buf.data())) {
    std::perror("mkdtemp");
    return 2;
  }
  g_dir = buf.data();
  TestGeometry();
  TestConfig();
  TestManifest();
  TestPack();
  TestBf16();
  TestGroupedConv();
  TestContextAndAttention();
  TestDraftBlock();
  TestSelector();
  TestLosslessVerify();
  TestSecurityPr9();
  fs::remove_all(g_dir);
  if (g_failures) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("inkling2_dflash_test: all checks passed\n");
  return 0;
}
