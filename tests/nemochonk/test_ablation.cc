// Unit tests for Mistral 5 Nano (NemoChonk) runtime abliteration:
// safetensors parser & fail-closed validation, orthonormal basis check,
// linearity against baked W' = W - B diag(s) B^T W, identity (s = 0) bit-exactness,
// mixed-batch stock_mask preservation, and NemoSession prefix-cache tenant isolation.
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/model/nemochonk/ablation.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace crucible::ffi;
using namespace crucible::nemochonk;

namespace {

struct TensorSpec {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> raw;
};

std::vector<uint8_t> FloatBytes(const std::vector<float>& vals) {
  std::vector<uint8_t> out(vals.size() * sizeof(float));
  if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

std::vector<uint8_t> BuildSafetensors(const std::map<std::string, TensorSpec>& tensors,
                                      const std::string& meta_json = {}) {
  std::vector<uint8_t> payload;
  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  if (!meta_json.empty()) {
    hdr << "\"__metadata__\":" << meta_json;
    first = false;
  }
  for (const auto& [name, t] : tensors) {
    if (!first) hdr << ",";
    first = false;
    const size_t start = payload.size();
    payload.insert(payload.end(), t.raw.begin(), t.raw.end());
    const size_t end = payload.size();
    hdr << "\"" << name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i) hdr << ",";
      hdr << t.shape[i];
    }
    hdr << "],\"data_offsets\":[" << start << "," << end << "]}";
  }
  hdr << "}";
  const std::string h = hdr.str();
  const uint64_t hlen = h.size();
  std::vector<uint8_t> out(8 + h.size() + payload.size());
  for (int i = 0; i < 8; ++i) out[size_t(i)] = uint8_t(hlen >> (8 * i));
  std::memcpy(out.data() + 8, h.data(), h.size());
  if (!payload.empty()) std::memcpy(out.data() + 8 + h.size(), payload.data(), payload.size());
  return out;
}

// Gram-Schmidt orthonormal [kWidth, rank] basis stored column-major [d, r].
std::vector<float> MakeOrthonormalBasisColMajor(int rank, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<std::vector<double>> cols(static_cast<size_t>(rank), std::vector<double>(static_cast<size_t>(kWidth)));
  for (int r = 0; r < rank; ++r) {
    for (int d = 0; d < kWidth; ++d) cols[size_t(r)][size_t(d)] = dist(rng);
    for (int p = 0; p < r; ++p) {
      double dot = 0.0;
      for (int d = 0; d < kWidth; ++d) dot += cols[size_t(r)][size_t(d)] * cols[size_t(p)][size_t(d)];
      for (int d = 0; d < kWidth; ++d) cols[size_t(r)][size_t(d)] -= dot * cols[size_t(p)][size_t(d)];
    }
    double norm = 0.0;
    for (int d = 0; d < kWidth; ++d) norm += cols[size_t(r)][size_t(d)] * cols[size_t(r)][size_t(d)];
    norm = std::sqrt(norm);
    for (int d = 0; d < kWidth; ++d) cols[size_t(r)][size_t(d)] /= norm;
  }
  std::vector<float> col_major(size_t(kWidth) * size_t(rank));
  for (int d = 0; d < kWidth; ++d) {
    for (int r = 0; r < rank; ++r) {
      col_major[size_t(d) * size_t(rank) + size_t(r)] = static_cast<float>(cols[size_t(r)][size_t(d)]);
    }
  }
  return col_major;
}

template <class F>
void ExpectThrows(F&& fn, const char* label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL: expected invalid_argument for %s\n", label);
    std::abort();
  }
}

void CheckParserAndValidation() {
  // Valid rank-3 sidecar across blocks 8..35 (matching OpenUncensored's format).
  std::map<std::string, TensorSpec> valid;
  for (int b = 8; b <= 35; ++b) {
    auto B = MakeOrthonormalBasisColMajor(3, 100u + uint32_t(b));
    valid["B." + std::to_string(b)] = {"F32", {kWidth, 3}, FloatBytes(B)};
    valid["s." + std::to_string(b)] = {"F32", {3}, FloatBytes({1.15f, 1.15f, 1.15f})};
  }
  auto bytes = BuildSafetensors(valid, R"({"basis":"pl2pcasub","blocks":"8-35","strength":"1.15"})");
  const NemoAblationSet set = ParseNemoAblation(bytes);
  assert(set.blocks.size() == 28);
  assert(set.MaxRank() == 3);
  assert(set.SublayerCount() == 50);
  assert(set.blocks.front().block == 8 && set.blocks.back().block == 35);
  assert(std::fabs(set.blocks[0].strength[2] - 1.15f) < 1e-6f);

  // Scalar s=[] broadcast to rank-2.
  {
    auto B = MakeOrthonormalBasisColMajor(2, 7);
    std::map<std::string, TensorSpec> m;
    m["B.8"] = {"F32", {kWidth, 2}, FloatBytes(B)};
    m["s.8"] = {"F32", {}, FloatBytes({0.85f})};
    const auto parsed = ParseNemoAblation(BuildSafetensors(m));
    assert(parsed.blocks.size() == 1 && parsed.blocks[0].rank == 2);
    assert(parsed.blocks[0].strength[0] == 0.85f && parsed.blocks[0].strength[1] == 0.85f);
  }

  // Fail-closed rejections:
  // 1. Unknown tensor name
  {
    auto B = MakeOrthonormalBasisColMajor(1, 1);
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 1}, FloatBytes(B)}},
                                        {"s.8", {"F32", {1}, FloatBytes({1.0f})}},
                                        {"extra.8", {"F32", {1}, FloatBytes({1.0f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "unknown tensor");
  }
  // 2. Out-of-range block 40 and leading zero B.08
  {
    auto B = MakeOrthonormalBasisColMajor(1, 2);
    std::map<std::string, TensorSpec> m{{"B.40", {"F32", {kWidth, 1}, FloatBytes(B)}},
                                        {"s.40", {"F32", {1}, FloatBytes({1.0f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "block 40 out of range");
    std::map<std::string, TensorSpec> m2{{"B.08", {"F32", {kWidth, 1}, FloatBytes(B)}},
                                         {"s.08", {"F32", {1}, FloatBytes({1.0f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m2)); }, "leading zero block");
  }
  // 3. Transposed shape [3, 3072] rejected
  {
    auto B = MakeOrthonormalBasisColMajor(3, 3);
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {3, kWidth}, FloatBytes(B)}},
                                        {"s.8", {"F32", {3}, FloatBytes({1.f, 1.f, 1.f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "transposed shape");
  }
  // 4. Rank 5 rejected (> kNemoAblateMaxRank)
  {
    auto B = MakeOrthonormalBasisColMajor(5, 4);
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 5}, FloatBytes(B)}},
                                        {"s.8", {"F32", {5}, FloatBytes({1.f, 1.f, 1.f, 1.f, 1.f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "rank 5");
  }
  // 5. Non-orthogonal columns rejected
  {
    auto B = MakeOrthonormalBasisColMajor(2, 5);
    for (int d = 0; d < kWidth; ++d) B[size_t(d) * 2 + 1] = B[size_t(d) * 2 + 0];
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 2}, FloatBytes(B)}},
                                        {"s.8", {"F32", {2}, FloatBytes({1.f, 1.f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "non-orthogonal columns");
  }
  // 6. Non-unit column rejected
  {
    auto B = MakeOrthonormalBasisColMajor(1, 6);
    for (float& v : B) v *= 1.5f;
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 1}, FloatBytes(B)}},
                                        {"s.8", {"F32", {1}, FloatBytes({1.f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "non-unit column");
  }
  // 7. Missing s.8 or mismatched s length
  {
    auto B = MakeOrthonormalBasisColMajor(3, 8);
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 3}, FloatBytes(B)}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "missing s");
    m["s.8"] = {"F32", {2}, FloatBytes({1.f, 1.f})};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "mismatched s length");
  }
  // 8. Negative / excessive strength or NaN rejected
  {
    auto B = MakeOrthonormalBasisColMajor(2, 9);
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 2}, FloatBytes(B)}},
                                        {"s.8", {"F32", {2}, FloatBytes({-0.1f, 1.f})}}};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "negative strength");
    m["s.8"] = {"F32", {2}, FloatBytes({11.f, 1.f})};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "excessive strength");
    B[17] = std::nanf("");
    m["B.8"] = {"F32", {kWidth, 2}, FloatBytes(B)};
    m["s.8"] = {"F32", {2}, FloatBytes({1.f, 1.f})};
    ExpectThrows([&] { (void)ParseNemoAblation(BuildSafetensors(m)); }, "NaN in B");
  }
  // 9. Reviewed SHA-256 pin lookup and strict pin enforcement.
  {
    const auto* pin = FindNemoAblationPin("29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b");
    assert(pin != nullptr);
    assert(std::string_view(pin->source).find("OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored@ebe02149e9b716be26b00563031bbeed35c69ba2") != std::string_view::npos);
    assert(FindNemoAblationPin("0000000000000000000000000000000000000000000000000000000000000000") == nullptr);
    auto B = MakeOrthonormalBasisColMajor(3, 12);
    std::map<std::string, TensorSpec> m{{"B.8", {"F32", {kWidth, 3}, FloatBytes(B)}},
                                        {"s.8", {"F32", {3}, FloatBytes({1.15f, 1.15f, 1.15f})}}};
    const auto bytes = BuildSafetensors(m);
    const std::string tmp_path =
        "/tmp/nemochonk_ablation_pin_test_" + std::to_string(static_cast<long>(getpid())) + ".safetensors";
    {
      FILE* f = std::fopen(tmp_path.c_str(), "wb");
      assert(f != nullptr);
      assert(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
      std::fclose(f);
    }
    ExpectThrows([&] { (void)LoadNemoAblationFile(tmp_path, /*allow_unpinned=*/false); }, "unpinned sha256");
    const auto loaded = LoadNemoAblationFile(tmp_path, /*allow_unpinned=*/true);
    assert(loaded.pin == nullptr);
    assert(loaded.blocks.size() == 1 && loaded.blocks[0].rank == 3);
    std::remove(tmp_path.c_str());
  }
}

// Verify mathematically that runtime projection on the combined MoE residual write
// P(W_shared x_s + W_routed x_r) matches baking W' = W - B diag(s) B^T W into each writer.
void CheckLinearityAgainstBakedWeights() {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.f, 0.5f);
  constexpr int kInS = 64, kInR = 32, kRank = 3;
  auto B_col = MakeOrthonormalBasisColMajor(kRank, 99);
  std::map<std::string, TensorSpec> m{
      {"B.10", {"F32", {kWidth, kRank}, FloatBytes(B_col)}},
      {"s.10", {"F32", {kRank}, FloatBytes({1.15f, 0.90f, 1.25f})}},
  };
  const NemoAblationSet set = ParseNemoAblation(BuildSafetensors(m));
  const NemoBlockEdit& edit = set.blocks[0];

  // Random weights W_s [kWidth, kInS], W_r [kWidth, kInR] and inputs x_s [kInS], x_r [kInR].
  std::vector<double> Ws(size_t(kWidth) * kInS), Wr(size_t(kWidth) * kInR);
  std::vector<double> xs(kInS), xr(kInR);
  for (double& v : Ws) v = dist(rng);
  for (double& v : Wr) v = dist(rng);
  for (double& v : xs) v = dist(rng);
  for (double& v : xr) v = dist(rng);

  auto bake = [&](const std::vector<double>& W, int cols) {
    std::vector<double> Wp = W;
    // W' = W - sum_k s_k * B_k * (B_k^T W)
    for (int k = 0; k < kRank; ++k) {
      const double sk = edit.strength[size_t(k)];
      const float* bk = edit.basis.data() + size_t(k) * kWidth;
      for (int c = 0; c < cols; ++c) {
        double dot = 0.0;
        for (int d = 0; d < kWidth; ++d) dot += double(bk[d]) * W[size_t(d) * cols + size_t(c)];
        for (int d = 0; d < kWidth; ++d) Wp[size_t(d) * cols + size_t(c)] -= sk * double(bk[d]) * dot;
      }
    }
    return Wp;
  };
  const auto Ws_baked = bake(Ws, kInS);
  const auto Wr_baked = bake(Wr, kInR);

  std::vector<float> y_stock(kWidth, 0.f);
  std::vector<double> y_baked(kWidth, 0.0);
  for (int d = 0; d < kWidth; ++d) {
    double stock = 0.0, baked = 0.0;
    for (int c = 0; c < kInS; ++c) {
      stock += Ws[size_t(d) * kInS + size_t(c)] * xs[size_t(c)];
      baked += Ws_baked[size_t(d) * kInS + size_t(c)] * xs[size_t(c)];
    }
    for (int c = 0; c < kInR; ++c) {
      stock += Wr[size_t(d) * kInR + size_t(c)] * xr[size_t(c)];
      baked += Wr_baked[size_t(d) * kInR + size_t(c)] * xr[size_t(c)];
    }
    y_stock[size_t(d)] = static_cast<float>(stock);
    y_baked[size_t(d)] = baked;
  }

  std::vector<double> y_fp64(kWidth, 0.0);
  AblateNemoRowFp64(y_stock.data(), edit.basis.data(), edit.strength.data(), edit.rank, y_fp64.data());

  std::vector<float> y_fp32 = y_stock;
  AblateNemoRowCpu(y_fp32.data(), edit.basis.data(), edit.strength.data(), edit.rank);

  double max_fp64_err = 0.0, max_fp32_err = 0.0;
  for (int d = 0; d < kWidth; ++d) {
    max_fp64_err = std::max(max_fp64_err, std::fabs(y_fp64[size_t(d)] - y_baked[size_t(d)]));
    max_fp32_err = std::max(max_fp32_err, std::fabs(double(y_fp32[size_t(d)]) - y_baked[size_t(d)]));
  }
  assert(max_fp64_err < 1e-5);  // limited only by float32 quantization of y_stock
  assert(max_fp32_err < 1e-4);
}

void CheckIdentityAndMixedBatchMask() {
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  auto B_col = MakeOrthonormalBasisColMajor(3, 123);
  std::map<std::string, TensorSpec> m_zero{
      {"B.12", {"F32", {kWidth, 3}, FloatBytes(B_col)}},
      {"s.12", {"F32", {3}, FloatBytes({0.f, 0.f, 0.f})}},
  };
  const NemoAblationSet zero_set = ParseNemoAblation(BuildSafetensors(m_zero));

  std::vector<float> orig(kWidth);
  for (float& v : orig) v = dist(rng);
  orig[0] = -0.0f;  // negative zero must survive bit-identically
  orig[13] = 0.0f;
  std::vector<float> out = orig;
  AblateNemoRowCpu(out.data(), zero_set.blocks[0].basis.data(), zero_set.blocks[0].strength.data(),
                   zero_set.blocks[0].rank);
  assert(std::memcmp(orig.data(), out.data(), orig.size() * sizeof(float)) == 0);

  // Mixed batch: rows {0: stock, 1: ablated, 2: stock, 3: ablated}
  std::map<std::string, TensorSpec> m_live{
      {"B.12", {"F32", {kWidth, 3}, FloatBytes(B_col)}},
      {"s.12", {"F32", {3}, FloatBytes({1.15f, 1.15f, 1.15f})}},
  };
  const NemoAblationSet live_set = ParseNemoAblation(BuildSafetensors(m_live));
  const auto& ed = live_set.blocks[0];
  std::vector<float> batch(4 * kWidth);
  for (float& v : batch) v = dist(rng);
  batch[0] = -0.0f;
  batch[2 * kWidth + 5] = -0.0f;
  const std::vector<float> before = batch;

  bool any = false;
  const uint64_t stock_mask = crucible::BuildBatchStockMask({false, true, false, true}, any);
  assert(any && stock_mask == 0b0101ull);
  AblateNemoBatchCpu(batch.data(), 4, ed.basis.data(), ed.strength.data(), ed.rank, stock_mask);

  // Stock rows 0 and 2 must be bit-identical to pre-call input.
  assert(std::memcmp(batch.data(), before.data(), kWidth * sizeof(float)) == 0);
  assert(std::memcmp(batch.data() + 2 * kWidth, before.data() + 2 * kWidth, kWidth * sizeof(float)) == 0);

  // Ablated rows 1 and 3 must match standalone ablated rows bit-for-bit.
  for (int r : {1, 3}) {
    std::vector<float> standalone(before.begin() + r * kWidth, before.begin() + (r + 1) * kWidth);
    AblateNemoRowCpu(standalone.data(), ed.basis.data(), ed.strength.data(), ed.rank);
    assert(std::memcmp(batch.data() + r * kWidth, standalone.data(), kWidth * sizeof(float)) == 0);
    assert(std::memcmp(batch.data() + r * kWidth, before.data() + r * kWidth, kWidth * sizeof(float)) != 0);
  }
}

// Fake multi-slot Model whose outputs depend on slot ablation mode so we verify
// NemoSession per-request routing, mixed-batch execution, and strict prefix-cache tenant isolation.
struct AblateFakeModel final : Model {
  struct SlotData {
    uint32_t state = 0;
    bool ablate = false;
  };
  std::array<SlotData, kMaxSlots> slots{};
  int current = 0;
  bool req_mode = true;
  std::array<int, kPackedRows> greedy{};
  std::vector<float> scores = std::vector<float>(kPackedRows * 32, -100.f);

  bool AblateRequestMode() const override { return req_mode; }
  void Select(int i) override { current = i; }
  void SetAblate(bool on) override { slots[size_t(current)].ablate = on; }
  void Reset() override { slots[size_t(current)].state = 0; }
  size_t SnapshotBytes(int, bool) const override { return sizeof(uint32_t); }
  void Transfer(int, uint8_t* data, bool restore, bool) override {
    if (restore) std::memcpy(&slots[size_t(current)].state, data, sizeof(uint32_t));
    else std::memcpy(data, &slots[size_t(current)].state, sizeof(uint32_t));
  }
  static int Step(uint32_t& s, int token, bool ablate) {
    s = s * 31u + uint32_t(token) + (ablate ? 777u : 13u);
    return 3 + int(s % 29u);
  }
  void Readout() override {
    const int tok = 3 + int(slots[size_t(current)].state % 29u);
    greedy[0] = tok;
    std::fill(scores.begin(), scores.begin() + 32, -100.f);
    scores[size_t(tok)] = 100.f;
  }
  void Save() override {}
  void Rollback(std::span<const int>, int) override {}
  void Synchronize() override {}
  std::vector<int> Propose(int, int, int) override { return {}; }
  void Target(std::span<const int> tokens, int, int rows) override {
    auto& st = slots[size_t(current)];
    int skip = int(tokens.size()) - rows;
    for (int t : tokens) {
      const int tok = Step(st.state, t, st.ablate);
      if (skip <= 0) {
        const int r = -skip;
        greedy[size_t(r)] = tok;
        std::fill(scores.begin() + r * 32, scores.begin() + (r + 1) * 32, -100.f);
        scores[size_t(r * 32 + tok)] = 100.f;
      }
      --skip;
    }
  }
  void Commit(std::span<const int>, int, bool) override {}
  std::span<const float> Logits(int row) override { return {scores.data() + row * 32, 32}; }
  std::span<const int> Greedy() const override { return greedy; }
};

void CheckSessionTenantIsolationAndMixedBatch() {
  AblateFakeModel model;
  NemoSession session(model, 256, /*draft=*/false, /*cache_mib=*/4, /*resume=*/true, /*slots=*/2);

  OpenRequest base;
  base.ids = {10, 20, 30, 40};
  base.max_tokens = 4;
  base.default_stop = false;

  auto run_solo = [&](bool ablate, size_t expected_hit) {
    OpenRequest r = base;
    r.ablate = ablate;
    const auto opened = session.Open(1, r).front();
    assert(opened.cached_tokens == expected_hit);
    std::vector<int> tokens;
    auto ev = session.PrefillBatch({1});
    for (;;) {
      bool done = false;
      for (const auto& e : ev) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) tokens.push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
      }
      if (done) break;
      ev = session.Step({1});
    }
    return tokens;
  };

  // 1. Stock request populates both live slot and host prefix cache.
  const auto stock_solo = run_solo(false, 0);
  // 2. Ablated request with IDENTICAL prompt and tenant MUST miss both caches (0 cached tokens)!
  const auto ablated_solo = run_solo(true, 0);
  assert(stock_solo != ablated_solo);
  // 3. Repeat stock -> hits stock cache; repeat ablated -> hits ablated cache!
  assert(run_solo(false, 4) == stock_solo);
  assert(run_solo(true, 4) == ablated_solo);

  // 4. Simultaneous mixed batch (slot 0 stock, slot 1 ablated) matches standalone runs bit-for-bit.
  OpenRequest r_stock = base;
  r_stock.ablate = false;
  r_stock.cache_control = "bypass";
  OpenRequest r_abl = base;
  r_abl.ablate = true;
  r_abl.cache_control = "bypass";
  assert(session.Open(10, r_stock).front().cached_tokens == 0);
  assert(session.Open(11, r_abl).front().cached_tokens == 0);
  std::vector<int> mix_stock, mix_abl;
  auto collect = [&](const Events& evs, bool& d10, bool& d11) {
    for (const auto& e : evs) {
      if (e.kind == CRUCIBLE_EVENT_TOKEN) {
        (e.request_id == 10 ? mix_stock : mix_abl).push_back(e.token);
      } else if (e.kind == CRUCIBLE_EVENT_DONE) {
        if (e.request_id == 10) d10 = true;
        if (e.request_id == 11) d11 = true;
      }
    }
  };
  bool d10 = false, d11 = false;
  collect(session.PrefillBatch({10, 11}), d10, d11);
  while (!d10 || !d11) {
    std::vector<uint64_t> active;
    if (!d10) active.push_back(10);
    if (!d11) active.push_back(11);
    collect(session.Step(active), d10, d11);
  }
  assert(mix_stock == stock_solo);
  assert(mix_abl == ablated_solo);

  // 5. Stock-only model refuses r.ablate=true fail-closed.
  model.req_mode = false;
  bool refused = false;
  try {
    (void)session.Open(99, r_abl);
  } catch (const Failure& e) {
    refused = e.Status() == CRUCIBLE_E_REFUSED;
  }
  assert(refused);
}

}  // namespace

int main() {
  CheckParserAndValidation();
  CheckLinearityAgainstBakedWeights();
  CheckIdentityAndMixedBatchMask();
  CheckSessionTenantIsolationAndMixedBatch();
  std::printf("PASS: nemochonk_ablation_test\n");
  return 0;
}
