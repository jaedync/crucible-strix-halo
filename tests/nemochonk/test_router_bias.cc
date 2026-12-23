// CPU unit and property tests for NemoChonk per-phase router bias sidecars
// (crucible.router_bias.1), RoutedPlan mixed-batch bias selection, zero-delta bit identity,
// RoutedTenant SHA-256 cache isolation, and CRUCIBLE_ROUTE_DUMP binary record round-trip.
#include "../../engine/ffi/nemochonk_backend.h"
#include "../../engine/model/nemochonk/forward.h"
#include "../../engine/model/nemochonk/route_dump.h"
#include "../../engine/model/nemochonk/router_bias.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace crucible::ffi;
using namespace crucible::nemochonk;

namespace {

std::vector<uint8_t> BuildRouterBiasBytes(
    const std::vector<float>& vals,
    const std::string& dtype = "F32",
    const std::vector<int64_t>& shape = {kMoe, kExperts},
    const std::string& tensor_name = std::string(kRouterBiasTensorName),
    const std::string& meta_json = R"({"format":"crucible.router_bias.1","family":"nemochonk"})",
    const std::string& extra_tensor_json = {},
    int64_t override_end = -1) {
  const size_t payload_bytes = vals.size() * sizeof(float);
  const int64_t end_off = override_end >= 0 ? override_end : int64_t(payload_bytes);
  std::ostringstream hdr;
  hdr << "{";
  bool first = true;
  if (!meta_json.empty()) {
    hdr << "\"__metadata__\":" << meta_json;
    first = false;
  }
  if (!tensor_name.empty()) {
    if (!first) hdr << ",";
    first = false;
    hdr << "\"" << tensor_name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) hdr << ",";
      hdr << shape[i];
    }
    hdr << "],\"data_offsets\":[0," << end_off << "]}";
  }
  if (!extra_tensor_json.empty()) {
    if (!first) hdr << ",";
    hdr << extra_tensor_json;
  }
  hdr << "}";
  const std::string h = hdr.str();
  const uint64_t hlen = h.size();
  std::vector<uint8_t> out(8 + h.size() + payload_bytes);
  for (int i = 0; i < 8; ++i) out[size_t(i)] = uint8_t(hlen >> (8 * i));
  std::memcpy(out.data() + 8, h.data(), h.size());
  if (payload_bytes) std::memcpy(out.data() + 8 + h.size(), vals.data(), payload_bytes);
  return out;
}

template <class F>
void ExpectBiasError(F&& fn, const char* label) {
  bool threw = false;
  try {
    fn();
  } catch (const NemoRouterBiasError&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "FAIL: expected NemoRouterBiasError for %s\n", label);
    std::abort();
  }
}

void CheckParserValidation() {
  // 1. Valid zero-delta sidecar.
  const std::vector<float> zeros(kRouterBiasFloats, 0.0f);
  const auto zero_bytes = BuildRouterBiasBytes(zeros);
  const auto zero_set = ParseNemoRouterBias(zero_bytes);
  assert(zero_set.AllZero());
  assert(zero_set.nonzero_count == 0);
  assert(zero_set.delta.size() == kRouterBiasFloats);
  assert(zero_set.sha256.size() == 64);

  // 2. Valid non-zero sidecar round-trip.
  std::vector<float> sparse(kRouterBiasFloats, 0.0f);
  sparse[0 * kExperts + 7] = -0.35f;
  sparse[13 * kExperts + 511] = -2.5f;
  sparse[27 * kExperts + 0] = -0.125f;
  const auto sparse_bytes = BuildRouterBiasBytes(sparse);
  const auto sparse_set = ParseNemoRouterBias(sparse_bytes);
  assert(!sparse_set.AllZero());
  assert(sparse_set.nonzero_count == 3);
  assert(sparse_set.sha256 != zero_set.sha256);
  assert(sparse_set.Layer(0)[7] == -0.35f);
  assert(sparse_set.Layer(13)[511] == -2.5f);
  assert(sparse_set.Layer(27)[0] == -0.125f);

  // 3. Reject NaN, +Inf, -Inf, and excessive magnitudes.
  for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity(), 1000.5f, -1001.0f}) {
    auto v = zeros;
    v[123] = bad;
    ExpectBiasError([&] { (void)ParseNemoRouterBias(BuildRouterBiasBytes(v)); }, "bad float value");
  }

  // 4. Reject bad shapes, dtype, format, family, missing/extra tensors, truncated/oversized files.
  ExpectBiasError([&] { (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "BF16")); }, "wrong dtype");
  ExpectBiasError([&] { (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {kExperts, kMoe})); },
                  "transposed shape");
  ExpectBiasError([&] { (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {kMoe - 1, kExperts})); },
                  "wrong layers");
  ExpectBiasError([&] { (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {int64_t(kRouterBiasFloats)})); },
                  "1D shape");
  ExpectBiasError([&] {
    (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {kMoe, kExperts}, std::string(kRouterBiasTensorName),
                                                   R"({"format":"crucible.router_bias.2","family":"nemochonk"})"));
  }, "wrong format version");
  ExpectBiasError([&] {
    (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {kMoe, kExperts}, std::string(kRouterBiasTensorName),
                                                   R"({"format":"crucible.router_bias.1","family":"qwen4"})"));
  }, "wrong family");
  ExpectBiasError([&] {
    (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {kMoe, kExperts}, std::string(kRouterBiasTensorName), ""));
  }, "missing metadata");
  ExpectBiasError([&] {
    (void)ParseNemoRouterBias(BuildRouterBiasBytes(zeros, "F32", {kMoe, kExperts}, "wrong_name"));
  }, "unexpected tensor name");
  ExpectBiasError([&] {
    (void)ParseNemoRouterBias(BuildRouterBiasBytes(
        zeros, "F32", {kMoe, kExperts}, std::string(kRouterBiasTensorName),
        R"({"format":"crucible.router_bias.1","family":"nemochonk"})",
        R"("extra":{"dtype":"F32","shape":[1],"data_offsets":[0,4]})"));
  }, "extra tensor");
  ExpectBiasError([&] {
    auto trunc = sparse_bytes;
    trunc.resize(trunc.size() - 4);
    (void)ParseNemoRouterBias(trunc);
  }, "truncated payload");
  ExpectBiasError([&] {
    std::vector<uint8_t> huge(kRouterBiasMaxBytes + 1, 0);
    (void)ParseNemoRouterBias(huge);
  }, "oversized file");
  ExpectBiasError([&] {
    std::vector<uint8_t> tiny = {1, 2, 3};
    (void)ParseNemoRouterBias(tiny);
  }, "short header");
  ExpectBiasError([&] {
    auto bad_hdr = sparse_bytes;
    // Set header length to an extreme uint64 value.
    for (int i = 0; i < 8; ++i) bad_hdr[size_t(i)] = 0xFF;
    (void)ParseNemoRouterBias(bad_hdr);
  }, "extreme header length");

  // 5. File load + env round-trip.
  const std::string path =
      "/tmp/nemochonk_router_bias_test_" + std::to_string(static_cast<long>(getpid())) + ".safetensors";
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    assert(std::fwrite(sparse_bytes.data(), 1, sparse_bytes.size(), f) == sparse_bytes.size());
    std::fclose(f);
  }
  const auto loaded = LoadNemoRouterBiasFile(path);
  assert(loaded.sha256 == sparse_set.sha256);
  assert(loaded.nonzero_count == 3);
  setenv("CRUCIBLE_ROUTER_BIAS", path.c_str(), 1);
  std::string env_path;
  const auto env_loaded = LoadNemoRouterBiasFromEnv(env_path);
  unsetenv("CRUCIBLE_ROUTER_BIAS");
  assert(env_loaded.has_value());
  assert(env_path == path);
  assert(env_loaded->sha256 == sparse_set.sha256);
  std::remove(path.c_str());

  // Missing file throws NemoRouterBiasError.
  ExpectBiasError([&] { (void)LoadNemoRouterBiasFile(path + ".missing"); }, "missing file");
}

void CheckCombineAndCpuRouter() {
  std::mt19937 rng(20261223);
  std::normal_distribution<float> dist(0.0f, 1.5f);
  std::array<float, kExperts> base_bias{};
  for (int e = 0; e < kExperts; ++e) base_bias[size_t(e)] = dist(rng) * 0.2f;
  base_bias[0] = -0.0f;  // verify sign-bit preservation on zero delta

  // Zero-delta combination must be bit-identical to base_bias.
  std::array<float, kExperts> zero_delta{};
  std::array<float, kExperts> combined_zero{};
  CombineRouterBiasLayer(base_bias.data(), zero_delta.data(), combined_zero.data());
  assert(std::memcmp(base_bias.data(), combined_zero.data(), sizeof(base_bias)) == 0);

  // Zero-delta CPU routing matches stock bit-for-bit across random logits, k=10 and k=14.
  for (int trial = 0; trial < 100; ++trial) {
    std::array<float, kExperts> logits{};
    for (int e = 0; e < kExperts; ++e) logits[size_t(e)] = dist(rng);
    for (MoeRoute rt : {MoeRoute{kTop, false, false}, MoeRoute{14, false, false}, MoeRoute{14, true, false}}) {
      std::array<int, kMaxRouteK> ids_stock{}, ids_zero{};
      std::array<float, kMaxRouteK> w_stock{}, w_zero{};
      CpuOps::Route(ids_stock.data(), w_stock.data(), logits.data(), base_bias.data(), 1, rt);
      CpuOps::Route(ids_zero.data(), w_zero.data(), logits.data(), combined_zero.data(), 1, rt);
      assert(std::memcmp(ids_stock.data(), ids_zero.data(), size_t(rt.top_k) * sizeof(int)) == 0);
      assert(std::memcmp(w_stock.data(), w_zero.data(), size_t(rt.top_k) * sizeof(float)) == 0);
    }
  }

  // Non-zero negative delta suppresses top experts cleanly while preserving unbiased weight formula.
  std::array<float, kExperts> logits{};
  for (int e = 0; e < kExperts; ++e) logits[size_t(e)] = dist(rng);
  std::array<int, kTop> base_ids{};
  std::array<float, kTop> base_w{};
  CpuOps::Route(base_ids.data(), base_w.data(), logits.data(), base_bias.data(), 1, {});

  std::array<float, kExperts> delta{};
  delta[size_t(base_ids[0])] = -50.0f;
  delta[size_t(base_ids[1])] = -50.0f;
  std::array<float, kExperts> biased{};
  CombineRouterBiasLayer(base_bias.data(), delta.data(), biased.data());

  std::array<int, kTop> biased_ids{};
  std::array<float, kTop> biased_w{};
  CpuOps::Route(biased_ids.data(), biased_w.data(), logits.data(), biased.data(), 1, {});
  for (int id : biased_ids) {
    assert(id != base_ids[0] && id != base_ids[1]);
  }
  // Verify mixture weights use unbiased Logistic(logits[id]) normalized * 3.16f.
  float sum_sig = 0.0f;
  for (int i = 0; i < kTop; ++i) sum_sig += vector_ops::Logistic(logits[size_t(biased_ids[size_t(i)])]);
  for (int i = 0; i < kTop; ++i) {
    const float expected_w = vector_ops::Logistic(logits[size_t(biased_ids[size_t(i)])]) / sum_sig * 3.16f;
    assert(std::fabs(biased_w[size_t(i)] - expected_w) < 1e-6f);
  }

  // Mixed-batch RoutedPlan applies alt_bias ONLY to rows with route.bias == true.
  const std::array<MoeRoute, 4> routes = {
      MoeRoute{kTop, false, false},  // row 0: stock answer
      MoeRoute{kTop, false, true},   // row 1: biased thinking (k=10)
      MoeRoute{14, true, true},      // row 2: biased thinking (k=14, alpha_norm)
      MoeRoute{14, false, false},    // row 3: unbiased wide
  };
  std::vector<float> batch_logits(4 * kExperts);
  for (int r = 0; r < 4; ++r) std::memcpy(batch_logits.data() + size_t(r) * kExperts, logits.data(), sizeof(logits));

  const auto plan = MakeRoutedPlan(4, 128, [&](int r) { return routes[size_t(r)]; }, biased.data());
  assert(plan.rows == 4 && plan.Slots() == 48);
  assert(!plan.Biased(0) && plan.Biased(1) && plan.Biased(2) && !plan.Biased(3));
  std::vector<int> ids(size_t(plan.Slots())), slot_row(size_t(plan.Slots()));
  std::vector<float> weights(size_t(plan.Slots()));
  vector_ops::Router batch{ids.data(), weights.data(), batch_logits.data(), base_bias.data()};
  for (int r = 0; r < 4; ++r) {
    const auto op = plan.Row(batch, r);
    int ranked[kMaxRouteK];
    vector_ops::Cpu::Rank(op, ranked, plan.Select(r));
    plan.Finish(op, ranked, slot_row.data(), r);
  }
  // Row 0 must match base_ids bit-for-bit; row 1 must match biased_ids bit-for-bit.
  assert(std::memcmp(ids.data() + plan.Offset(0), base_ids.data(), kTop * sizeof(int)) == 0);
  assert(std::memcmp(weights.data() + plan.Offset(0), base_w.data(), kTop * sizeof(float)) == 0);
  assert(std::memcmp(ids.data() + plan.Offset(1), biased_ids.data(), kTop * sizeof(int)) == 0);
  assert(std::memcmp(weights.data() + plan.Offset(1), biased_w.data(), kTop * sizeof(float)) == 0);
  // Row 2 suppresses base_ids[0..1], row 3 keeps them.
  for (int j = 0; j < 14; ++j) assert(ids[size_t(plan.Offset(2) + j)] != base_ids[0]);
  assert(ids[size_t(plan.Offset(3))] == base_ids[0]);
}

void CheckTenantIsolation() {
  crucible::StateTenant base_tenant{};
  base_tenant[0] = 0x42;
  const std::string sha_a(64, 'a');
  const std::string sha_b(64, 'b');

  // Stock tenant unchanged when bias is false or sha is empty.
  const auto stock_k10 = NemoRoutedTenant(base_tenant, MoeRoute{kTop, false, false}, "");
  const auto stock_k10_with_unused_sha = NemoRoutedTenant(base_tenant, MoeRoute{kTop, false, false}, sha_a);
  assert(stock_k10 == stock_k10_with_unused_sha);

  // Biased thinking tenants differ from stock and from each other.
  const auto bias_a = NemoRoutedTenant(base_tenant, MoeRoute{kTop, false, true}, sha_a);
  const auto bias_b = NemoRoutedTenant(base_tenant, MoeRoute{kTop, false, true}, sha_b);
  const auto bias_a_k14 = NemoRoutedTenant(base_tenant, MoeRoute{14, false, true}, sha_a);
  const auto bias_a_k14_alpha = NemoRoutedTenant(base_tenant, MoeRoute{14, true, true}, sha_a);
  assert(bias_a != stock_k10);
  assert(bias_b != stock_k10);
  assert(bias_a != bias_b);
  assert(bias_a != bias_a_k14);
  assert(bias_a_k14 != bias_a_k14_alpha);

  // End-to-end NemoSession check: prompt prefill runs unbiased and shares native cache,
  // thinking decode runs biased and isolates reply KV pages by bias SHA-256,
  // answer decode after [/THINK] runs unbiased again.
  struct BiasMockModel : Model {
    bool has_bias = false;
    std::string sha;
    int close_at = -1;
    std::vector<MoeRoute> observed_routes;
    struct Bank {
      uint32_t state = 0;
      int end = 0;
      int greedy = 0;
    };
    std::array<Bank, kMaxSlots> banks{};
    std::vector<std::vector<uint8_t>> pages;
    int selected = 0;
    std::array<float, 40> last_logits{};

    bool HasRouterBias() const override { return has_bias; }
    std::string_view RouterBiasSha256() const override { return sha; }
    bool SupportsPagedKv() const override { return true; }
    bool ReusesRoutedReply() const override { return true; }
    uint32_t ConfigureKvPool(uint32_t req, int, bool) override {
      pages.resize(req);
      return req;
    }
    void Select(int s) override { selected = s; }
    void Reset() override { banks[size_t(selected)] = {}; }
    size_t SnapshotBytes(int, bool) const override { return sizeof(Bank); }
    void Transfer(int, uint8_t* host, bool restore, bool) override {
      if (restore) std::memcpy(&banks[size_t(selected)], host, sizeof(Bank));
      else std::memcpy(host, &banks[size_t(selected)], sizeof(Bank));
    }
    void ExtractGdpCheckpoint(int s, uint8_t* dst) override {
      std::memset(dst, 0, kBank + kWidth * sizeof(float));
      std::memcpy(dst, &banks[size_t(s)], sizeof(Bank));
    }
    void RestoreGdpCheckpoint(int s, const uint8_t* src) override {
      std::memcpy(&banks[size_t(s)], src, sizeof(Bank));
    }
    void Readout() override {
      auto& b = banks[size_t(selected)];
      last_logits.fill(0.0f);
      const int next_tok = (b.end == close_at) ? kThinkEnd : int(10 + (b.state % 20));
      last_logits[size_t(next_tok)] = 100.0f;
      b.greedy = next_tok;
    }
    void Save() override {}
    void Rollback(std::span<const int>, int) override {}
    void Synchronize() override {}
    std::vector<int> Propose(int, int, int) override { return {10}; }
    void Target(std::span<const int> tokens, int pos, int rows) override {
      auto& b = banks[size_t(selected)];
      assert(b.end == pos && rows <= 1);
      const auto rt = RouteAt(0);
      for (int tok : tokens) {
        observed_routes.push_back(rt);
        const uint32_t salt = rt.bias ? (sha.empty() ? 1u : uint32_t(sha[0])) : 0u;
        b.state = (b.state ^ (uint32_t(rt.top_k) * 1009u + salt * 97u + uint32_t(tok))) * 16777619u;
        ++b.end;
      }
      if (rows) Readout();
    }
    void Commit(std::span<const int>, int, bool) override {}
    std::span<const float> Logits(int) override { return last_logits; }
    std::span<const int> Greedy() const override { return {&banks[size_t(selected)].greedy, 1}; }
  };

  auto run_request = [](NemoSession& sess, uint64_t id, const OpenRequest& r, int& cached_out) {
    auto ev = sess.Open(id, r);
    cached_out = int(ev.front().cached_tokens);
    std::vector<int> out;
    auto collect = [&](const Events& es) {
      for (const auto& e : es) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) out.push_back(e.token);
      }
    };
    collect(sess.PrefillBatch({id}));
    while (int(out.size()) < r.max_tokens) {
      collect(sess.Step({id}));
    }
    return out;
  };

  BiasMockModel model;
  model.has_bias = true;
  model.sha = sha_a;
  model.close_at = 67;  // prompt len 64 + 3 thinking decode steps -> emits kThinkEnd at pos 67
  NemoPagedOptions opts;
  opts.kv_pool_pages = 32;
  NemoSession sess(model, 512, false, 64, true, 1, {}, opts);

  OpenRequest r;
  r.ids.resize(64);
  std::iota(r.ids.begin(), r.ids.end(), 100);
  r.max_tokens = 6;
  r.default_stop = false;
  r.phases.in_thinking = true;
  r.phases.think_end_id = kThinkEnd;

  int cached1 = -1;
  const auto out_a = run_request(sess, 1, r, cached1);
  assert(cached1 == 0);
  assert(out_a.size() == 6 && out_a[3] == kThinkEnd);
  // First 64 prompt tokens MUST be prefilled unbiased (bias == false).
  assert(model.observed_routes.size() == 64 + 5);
  for (int i = 0; i < 64; ++i) assert(!model.observed_routes[size_t(i)].bias);
  // Thinking decode rows (pos 64, 65, 66) MUST be biased (bias == true).
  for (int i = 64; i < 67; ++i) assert(model.observed_routes[size_t(i)].bias);
  // Answer decode rows after kThinkEnd (pos 67, 68) MUST be unbiased (bias == false).
  for (int i = 67; i < 69; ++i) assert(!model.observed_routes[size_t(i)].bias);

  // Multi-turn follow-up with SAME bias SHA hits cached prompt (64) + 5 committed reply tokens = 69!
  OpenRequest followup = r;
  followup.ids.insert(followup.ids.end(), out_a.begin(), out_a.end());
  followup.ids.push_back(200);
  followup.ids.push_back(201);
  followup.max_tokens = 1;
  int cached_same = -1;
  (void)run_request(sess, 2, followup, cached_same);
  assert(cached_same == 69);  // Full reply cache hit under bias A!

  // Switch active bias to SHA B: native prompt (64 tokens) STILL hits, biased reply pages MUST NOT collide!
  model.sha = sha_b;
  int cached_diff = -1;
  (void)run_request(sess, 3, followup, cached_diff);
  assert(cached_diff == 64);  // Prompt shared, biased thinking pages isolated!

  // Fresh session: bias A followed immediately by stock (has_bias = false) must NOT collide on biased reply pages!
  {
    BiasMockModel m2;
    m2.has_bias = true;
    m2.sha = sha_a;
    m2.close_at = 67;
    NemoSession s2(m2, 512, false, 64, true, 1, {}, opts);
    int c1 = -1;
    const auto out2 = run_request(s2, 1, r, c1);
    assert(c1 == 0 && out2 == out_a);
    m2.has_bias = false;
    m2.sha.clear();
    int c_stock = -1;
    (void)run_request(s2, 2, followup, c_stock);
    assert(c_stock == 64);  // Native prompt shared, biased thinking reply isolated from stock!
  }

  // Restore bias A and verify explicit think_moe_start/end replay (k=10 + bias) also isolates cleanly.
  model.has_bias = true;
  model.sha = sha_a;
  OpenRequest explicit_replay = r;
  explicit_replay.ids.insert(explicit_replay.ids.end(), out_a.begin(), out_a.end());
  explicit_replay.max_tokens = 1;
  explicit_replay.phases.in_thinking = false;
  explicit_replay.phases.think_moe_top_k = kTop;
  explicit_replay.phases.think_moe_start = 64;
  explicit_replay.phases.think_moe_end = 67;
  int cached_explicit = -1;
  (void)run_request(sess, 5, explicit_replay, cached_explicit);
  assert(cached_explicit == 64);

  // Non-thinking request stays completely unbiased even when HasRouterBias() == true.
  model.observed_routes.clear();
  OpenRequest plain;
  plain.ids.resize(64);
  std::iota(plain.ids.begin(), plain.ids.end(), 100);
  plain.max_tokens = 3;
  plain.default_stop = false;
  int cached_plain = -1;
  (void)run_request(sess, 6, plain, cached_plain);
  assert(cached_plain == 64);
  for (const auto& rt : model.observed_routes) assert(!rt.bias);
}

void CheckRouteDumpRoundTrip() {
  const std::string path =
      "/tmp/nemochonk_route_dump_test_" + std::to_string(static_cast<long>(getpid())) + ".routes";
  std::remove(path.c_str());

  // 1. Write mixed top_k=10 and top_k=14 rows across layers and verify round-trip.
  {
    RouteDumpWriter writer(path);
    assert(writer.Enabled());
    const std::vector<RouteDumpRowMeta> meta = {
        {10, kRouteRowThinking | kRouteRowBiasApplied | kRouteRowRouted, 0, 1234},
        {14, kRouteRowThinking | kRouteRowRouted | kRouteRowAlphaNorm, 1, 5678},
        {10, 0, 2, 9012},
    };
    std::vector<int32_t> ids;
    for (int i = 0; i < 10; ++i) ids.push_back(i * 3);
    for (int i = 0; i < 14; ++i) ids.push_back(100 + i * 2);
    for (int i = 0; i < 10; ++i) ids.push_back(400 + i);
    writer.WriteRecord(5, kRoutePassBatched | kRoutePassBiasLoaded, meta, ids);
    writer.Close();
  }

  // 2. Re-open same file and append concurrently from 4 threads.
  {
    RouteDumpWriter writer(path);
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back([&, t] {
        for (int iter = 0; iter < 5; ++iter) {
          const uint16_t layer = uint16_t((t * 7 + iter) % kMoe);
          const RouteDumpRowMeta m{10, kRouteRowThinking, uint16_t(t), 1000 + t * 10 + iter};
          std::array<int32_t, 10> ids{};
          for (int k = 0; k < 10; ++k) ids[size_t(k)] = (t * 50 + iter * 10 + k) % kExperts;
          writer.WriteRecord(layer, 0, {&m, 1}, ids);
        }
      });
    }
    for (auto& th : threads) th.join();
  }

  const auto records = ReadRouteDump(path);
  assert(records.size() == 1 + 20);
  assert(records[0].moe_layer == 5);
  assert(records[0].pass_flags == (kRoutePassBatched | kRoutePassBiasLoaded));
  assert(records[0].rows.size() == 3);
  assert(records[0].rows[0].top_k == 10 && records[0].rows[0].token_id == 1234);
  assert(records[0].rows[1].top_k == 14 && records[0].rows[1].slot_id == 1 && records[0].rows[1].token_id == 5678);
  assert(records[0].rows[2].top_k == 10 && records[0].rows[2].flags == 0);
  assert(records[0].ids.size() == 34);
  assert(records[0].ids[0] == 0 && records[0].ids[10] == 100 && records[0].ids[24] == 400);

  // 3. Reject truncated file on read.
  {
    const auto sz = std::filesystem::file_size(path);
    std::filesystem::resize_file(path, sz - 4);
    bool threw = false;
    try {
      (void)ReadRouteDump(path);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }
  std::remove(path.c_str());
}

}  // namespace

int main() {
  CheckParserValidation();
  CheckCombineAndCpuRouter();
  CheckTenantIsolation();
  CheckRouteDumpRoundTrip();
  std::puts("nemochonk_router_bias_test passed");
  return 0;
}
