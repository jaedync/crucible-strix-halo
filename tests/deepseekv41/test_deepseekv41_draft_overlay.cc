// Pure-host C++20 unit & ASan/UBSan/LSan tests for DeepSeek-V4.1 DSpark draft overlay loader
// (engine/model/deepseekv41/draft_overlay.h), streaming upload parity (stream_loader.h),
// host DSpark integration (dspark.h), FFI backend & serve flags (deepseekv41_backend.h),
// spill identity / tenant cache isolation, and real tools/spec_train/dspark_export.py overlays.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/draft_overlay.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/stream_loader.h"
#include "../../engine/runtime/sha256.h"
#include "synthetic_ckpt.h"

#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static_assert(!std::is_copy_constructible_v<Dsv41DraftOverlay>);
static_assert(!std::is_copy_assignable_v<Dsv41DraftOverlay>);
static_assert(std::is_move_constructible_v<Dsv41DraftOverlay>);
static_assert(std::is_move_assignable_v<Dsv41DraftOverlay>);

struct ScopedExactEnv {
  explicit ScopedExactEnv(const char* value) {
    if (const char* cur = std::getenv("CRUCIBLE_EXACT")) {
      had_prev = true;
      prev = cur;
    }
    ::setenv("CRUCIBLE_EXACT", value, 1);
  }
  ~ScopedExactEnv() {
    if (had_prev) ::setenv("CRUCIBLE_EXACT", prev.c_str(), 1);
    else ::unsetenv("CRUCIBLE_EXACT");
  }
  bool had_prev = false;
  std::string prev;
};

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct HostDeviceSink {
  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int) { std::memcpy(dst, src, bytes); }
  void Copy2D(uint8_t* dst, size_t dpitch, const uint8_t* src, size_t spitch, size_t width, size_t height, int) {
    for (size_t r = 0; r < height; ++r) std::memcpy(dst + r * dpitch, src + r * spitch, width);
  }
};

static std::string FileSha256(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.good());
  crucible::Sha256 sha;
  std::vector<uint8_t> buf(65536);
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) sha.Update(buf.data(), static_cast<size_t>(got));
  }
  return sha.HexDigest();
}

static std::vector<test_util::RawTensor> BuildDsparkOverlayTensors(const DeepseekV41Config& cfg, uint32_t seed,
                                                                   bool use_exl3 = true,
                                                                   bool scalar_mul1_0d = true) {
  std::mt19937 rng(seed);
  const auto& g = cfg.geom;
  const int n_mtp = g.num_nextn_predict_layers;
  const int n_taps = std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size()));
  const int dspark_e = g.dspark_n_routed_experts > 0 ? g.dspark_n_routed_experts : g.n_routed_experts;
  const int grp_in = g.OGroupInDim();
  std::vector<test_util::RawTensor> out;

  auto append_lin = [&](const std::string& prefix, int out_dim, int in_dim, int k) {
    const size_t before = out.size();
    test_util::AppendLinear(out, rng, prefix, out_dim, in_dim, use_exl3, k, 0.04f);
    if (scalar_mul1_0d) {
      for (size_t i = before; i < out.size(); ++i) {
        if (out[i].name.ends_with(".mul1")) out[i].shape.clear();
      }
    }
  };
  auto append_norm_bf16 = [&](const std::string& name, int dim) {
    std::uniform_real_distribution<float> dist(0.85f, 1.15f);
    std::vector<float> v(static_cast<size_t>(dim));
    for (int i = 0; i < dim; ++i) v[static_cast<size_t>(i)] = dist(rng);
    out.push_back({name, "BF16", {dim}, test_util::PackBf16(v)});
  };

  append_lin("mtp.0.main_proj", g.hidden_size, n_taps * g.hidden_size, 4);
  append_norm_bf16("mtp.0.main_norm.weight", g.hidden_size);
  for (int m = 0; m < n_mtp; ++m) {
    const std::string mp = "mtp." + std::to_string(m);
    const std::string ap = mp + ".attn";
    const std::string fp = mp + ".ffn";
    append_norm_bf16(mp + ".attn_norm.weight", g.hidden_size);
    append_norm_bf16(mp + ".ffn_norm.weight", g.hidden_size);
    test_util::AppendHcParams(out, rng, mp + ".hc_attn", g.hc_mult, g.hidden_size);
    test_util::AppendHcParams(out, rng, mp + ".hc_ffn", g.hc_mult, g.hidden_size);

    append_lin(ap + ".wq_a", g.q_lora_rank, g.hidden_size, 6);
    append_norm_bf16(ap + ".q_norm.weight", g.q_lora_rank);
    append_lin(ap + ".wq_b", g.num_attention_heads * g.head_dim, g.q_lora_rank, 6);
    append_lin(ap + ".wkv", g.head_dim, g.hidden_size, 6);
    append_norm_bf16(ap + ".kv_norm.weight", g.head_dim);
    out.push_back({ap + ".attn_sink", "F32", {g.num_attention_heads},
                   test_util::PackF32(test_util::RandNormal(rng, static_cast<size_t>(g.num_attention_heads), 0.2f))});
    for (int grp = 0; grp < g.o_groups; ++grp) {
      append_lin(ap + ".wo_a.slice." + std::to_string(grp), g.o_lora_rank, grp_in, 6);
    }
    append_lin(ap + ".wo_b", g.hidden_size, g.OTotalRank(), 6);

    out.push_back({fp + ".gate.weight", "BF16", {dspark_e, g.hidden_size},
                   test_util::PackBf16(
                       test_util::RandNormal(rng, static_cast<size_t>(dspark_e * g.hidden_size), 0.05f))});
    out.push_back({fp + ".gate.bias", "BF16", {dspark_e},
                   test_util::PackBf16(test_util::RandNormal(rng, static_cast<size_t>(dspark_e), 0.05f))});
    for (int e = 0; e < dspark_e; ++e) {
      const std::string ep = fp + ".experts." + std::to_string(e);
      append_lin(ep + ".w1", g.moe_intermediate_size, g.hidden_size, 2);
      append_lin(ep + ".w2", g.hidden_size, g.moe_intermediate_size, 2);
      append_lin(ep + ".w3", g.moe_intermediate_size, g.hidden_size, 2);
    }
    if (g.n_shared_experts > 0) {
      const int shared_inter = g.moe_intermediate_size * g.n_shared_experts;
      append_lin(fp + ".shared_experts.w1", shared_inter, g.hidden_size, 6);
      append_lin(fp + ".shared_experts.w2", g.hidden_size, shared_inter, 6);
      append_lin(fp + ".shared_experts.w3", shared_inter, g.hidden_size, 6);
    }
  }
  const std::string last = "mtp." + std::to_string(n_mtp - 1);
  append_norm_bf16(last + ".norm.weight", g.hidden_size);
  if (g.dspark_markov_rank > 0) {
    out.push_back({last + ".markov_head.markov_w1.weight", "BF16", {g.vocab_size, g.dspark_markov_rank},
                   test_util::PackBf16(
                       test_util::RandNormal(rng, static_cast<size_t>(g.vocab_size * g.dspark_markov_rank), 0.1f))});
    out.push_back({last + ".markov_head.markov_w2.weight", "BF16", {g.vocab_size, g.dspark_markov_rank},
                   test_util::PackBf16(
                       test_util::RandNormal(rng, static_cast<size_t>(g.vocab_size * g.dspark_markov_rank), 0.08f))});
  }
  out.push_back({last + ".confidence_head.proj.weight", "BF16", {1, g.hidden_size + g.dspark_markov_rank},
                 test_util::PackBf16(
                     test_util::RandNormal(rng, static_cast<size_t>(g.hidden_size + g.dspark_markov_rank), 0.05f))});
  return out;
}

static void WriteSafetensorsWithMeta(const fs::path& path, const std::vector<test_util::RawTensor>& tensors,
                                     const std::string& metadata_json = {}) {
  std::string hdr = "{";
  bool first = true;
  if (!metadata_json.empty()) {
    hdr += "\"__metadata__\":" + metadata_json;
    first = false;
  }
  uint64_t off = 0;
  for (const auto& t : tensors) {
    if (!first) hdr += ",";
    first = false;
    hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t s = 0; s < t.shape.size(); ++s) {
      if (s > 0) hdr += ",";
      hdr += std::to_string(t.shape[s]);
    }
    const uint64_t end = off + t.bytes.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  const uint64_t hlen = hdr.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hlen));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
}

static bool ExpectThrows(const auto& fn, const char* needle = nullptr) {
  try {
    fn();
    return false;
  } catch (const std::exception& e) {
    if (needle && std::string(e.what()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "Unexpected error text: '%s' (expected '%s')\n", e.what(), needle);
      return false;
    }
    return true;
  }
}

static void TestValidationAndFailClosed(const fs::path& base, const DeepseekV41Config& cfg) {
  const auto good_tensors = BuildDsparkOverlayTensors(cfg, 9001u, /*use_exl3=*/true, /*scalar_mul1_0d=*/true);
  const fs::path good_path = base / "good_overlay.safetensors";
  WriteSafetensorsWithMeta(good_path, good_tensors, R"({"crucible_provenance":"public"})");
  const std::string good_sha = FileSha256(good_path);

  // Valid load: without expected sha, lowercase sha, uppercase sha, and move-constructed / move-assigned.
  {
    Dsv41DraftOverlay ov(cfg, /*mtp_enabled=*/true, good_path.string());
    CHECK(ov.Loaded());
    CHECK(ov.Sha256Hex() == good_sha);
    Dsv41DraftOverlay moved(std::move(ov));
    CHECK(moved.Loaded() && moved.Sha256Hex() == good_sha);
    Dsv41DraftOverlay assigned;
    assigned = std::move(moved);
    CHECK(assigned.Loaded() && assigned.Sha256Hex() == good_sha);
    CHECK(LoadHostDsparkWeightsFromOverlay(assigned, cfg).loaded);
  }
  {
    std::string upper = good_sha;
    for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    Dsv41DraftOverlay ov(cfg, true, good_path.string(), upper);
    CHECK(ov.Loaded() && ov.Sha256Hex() == good_sha);
  }
  // Exact mode (CRUCIBLE_EXACT=1) permits DeepSeek-V4.1 draft overlays; --mtp-window 0 still refuses.
  {
    ScopedExactEnv exact_on("1");
    CHECK(crucible::NumericsExact());
    Dsv41DraftOverlay ov(cfg, true, good_path.string(), good_sha);
    CHECK(ov.Loaded() && ov.Sha256Hex() == good_sha);
  }
  CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, /*mtp_enabled=*/false, good_path.string(), good_sha); },
                     "mtp-window"));

  // Config with num_nextn_predict_layers == 0 refused (checked before !mtp_enabled).
  {
    DeepseekV41Config no_mtp = cfg;
    no_mtp.geom.num_nextn_predict_layers = 0;
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(no_mtp, true, good_path.string(), good_sha); },
                       "num_nextn_predict_layers"));
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(no_mtp, false, good_path.string(), good_sha); },
                       "num_nextn_predict_layers"));
  }

  // Orphan SHA-256, bad hex, and SHA-256 mismatch.
  CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, "", good_sha); }, "--draft-overlay"));
  CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, good_path.string(), "abcd"); }, "64"));
  CHECK(ExpectThrows([&] {
    std::string wrong = good_sha;
    wrong[0] = (wrong[0] == 'a') ? 'b' : 'a';
    Dsv41DraftOverlay ov(cfg, true, good_path.string(), wrong);
  }, "SHA-256 mismatch"));

  // Symlink, directory, missing file, and FIFO refusals.
  {
    const fs::path sym = base / "symlink_overlay.safetensors";
    fs::create_symlink(good_path, sym);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, sym.string()); }, "symbolic link"));
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, base.string()); }));
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, (base / "absent.safetensors").string()); }));
    const fs::path fifo = base / "fifo_overlay.safetensors";
    CHECK(::mkfifo(fifo.c_str(), 0600) == 0);
    ::alarm(2);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, fifo.string()); }));
    ::alarm(0);
  }

  // Non-finite F32, BF16, and F16 (EXL3 suh/svh) weights rejected.
  {
    auto bad_f32 = good_tensors;
    for (auto& t : bad_f32) {
      if (t.name == "mtp.0.attn.attn_sink") {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(t.bytes.data(), &nan, 4);
      }
    }
    const fs::path p = base / "nan_f32.safetensors";
    WriteSafetensorsWithMeta(p, bad_f32);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "non-finite"));
  }
  {
    auto bad_bf16 = good_tensors;
    for (auto& t : bad_bf16) {
      if (t.name == "mtp.0.main_norm.weight") {
        const uint16_t inf = 0x7F80u;
        std::memcpy(t.bytes.data(), &inf, 2);
      }
    }
    const fs::path p = base / "inf_bf16.safetensors";
    WriteSafetensorsWithMeta(p, bad_bf16);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "non-finite"));
  }
  {
    auto bad_f16 = good_tensors;
    for (auto& t : bad_f16) {
      if (t.name == "mtp.0.ffn.experts.0.w1.suh") {
        const uint16_t nan16 = 0x7E00u;
        std::memcpy(t.bytes.data(), &nan16, 2);
      }
    }
    const fs::path p = base / "nan_suh.safetensors";
    WriteSafetensorsWithMeta(p, bad_f16);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "non-finite"));
  }

  // Bad EXL3 mul1 marker rejected.
  {
    auto bad_mul1 = good_tensors;
    for (auto& t : bad_mul1) {
      if (t.name == "mtp.0.main_proj.mul1") {
        const uint32_t mcg = 0xCBAC1FEDu;
        std::memcpy(t.bytes.data(), &mcg, 4);
      }
    }
    const fs::path p = base / "bad_mul1.safetensors";
    WriteSafetensorsWithMeta(p, bad_mul1);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }));
  }

  // Missing required tensor and unexpected extra tensor rejected.
  {
    auto missing = good_tensors;
    missing.pop_back();  // drops confidence_head.proj.weight
    const fs::path p = base / "missing_tensor.safetensors";
    WriteSafetensorsWithMeta(p, missing);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }));
  }
  {
    auto extra = good_tensors;
    extra.push_back({"layers.0.attn_norm.weight", "BF16", {cfg.geom.hidden_size},
                     test_util::PackBf16(std::vector<float>(static_cast<size_t>(cfg.geom.hidden_size), 1.0f))});
    const fs::path p = base / "extra_tensor.safetensors";
    WriteSafetensorsWithMeta(p, extra);
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "unexpected"));
  }

  // Trailing garbage bytes past last tensor offset rejected.
  {
    const fs::path p = base / "trailing_bytes.safetensors";
    fs::copy_file(good_path, p, fs::copy_options::overwrite_existing);
    std::ofstream app(p, std::ios::binary | std::ios::app);
    app.write("\0\0\0\0", 4);
    app.close();
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }));
  }

  // Non-string __metadata__ value rejected.
  {
    const fs::path p = base / "bad_meta.safetensors";
    WriteSafetensorsWithMeta(p, good_tensors, R"({"bad":123})");
    CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }));
  }
}

static void TestHostOverlayExecutionAndIsolation(const fs::path& base) {
  const fs::path ckpt_dir = base / "ckpt_with_dspark";
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  opt.include_dspark = true;
  opt.seed = 20261229u;
  test_util::BuildSyntheticCheckpoint(ckpt_dir, opt);
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir.string());

  const fs::path ov_a_path = base / "overlay_a.safetensors";
  const fs::path ov_b_path = base / "overlay_b.safetensors";
  WriteSafetensorsWithMeta(ov_a_path, BuildDsparkOverlayTensors(cfg, 11111u, true, true),
                           R"({"crucible_provenance":"public"})");
  WriteSafetensorsWithMeta(ov_b_path, BuildDsparkOverlayTensors(cfg, 22222u, true, true),
                           R"({"crucible_provenance":"public"})");
  const std::string sha_a = FileSha256(ov_a_path);
  const std::string sha_b = FileSha256(ov_b_path);
  CHECK(sha_a != sha_b);

  // 1. Load host DSpark weights from base vs overlay A and prove draft proposals change while target AR == SpecStep.
  DeepseekV41HostWeights hw = LoadDeepseekV41HostCheckpoint(ckpt_dir.string());
  HostDsparkWeights base_dw = LoadHostDsparkWeightsFromDir(ckpt_dir.string(), cfg);
  HostDsparkWeights ov_a_dw = LoadHostDsparkWeightsFromDir(ckpt_dir.string(), cfg, ov_a_path.string(), sha_a);
  CHECK(base_dw.loaded && base_dw.draft_overlay_sha256.empty());
  CHECK(ov_a_dw.loaded && ov_a_dw.draft_overlay_sha256 == sha_a);

  DeepseekV41CpuModel model(std::move(hw), 128);
  DeepseekV41DsparkCpuModel base_dspark(model, std::move(base_dw));
  DeepseekV41DsparkCpuModel ov_dspark(model, std::move(ov_a_dw));

  const std::vector<int> prompt = {5, 11, 19, 23, 29, 31, 37, 41, 43, 47};
  DeepseekV41CpuState st = model.CreateState();
  if (!cfg.engram_layer_ids.empty()) {
    std::vector<int> tok_map(static_cast<size_t>(cfg.geom.vocab_size));
    for (int i = 0; i < cfg.geom.vocab_size; ++i) tok_map[i] = i % cfg.geom.engram_compressed_vocab_size;
    st.engram_hash.Init(cfg, tok_map);
  }
  std::vector<float> taps;
  const std::vector<float> lg = model.Forward(prompt, st, false, nullptr, &taps, nullptr);
  const int seed_tok = static_cast<int>(std::max_element(lg.begin(), lg.end()) - lg.begin());

  DeepseekV41DsparkCpuState s_base = base_dspark.CreateState();
  DeepseekV41DsparkCpuState s_ov = ov_dspark.CreateState();
  base_dspark.UpdateKvFromTarget(taps, static_cast<int>(prompt.size()), s_base);
  ov_dspark.UpdateKvFromTarget(taps, static_cast<int>(prompt.size()), s_ov);
  const DsparkProposal p_base = base_dspark.ProposeBlock(seed_tok, s_base, 5, 0.0f, true);
  const DsparkProposal p_ov = ov_dspark.ProposeBlock(seed_tok, s_ov, 5, 0.0f, true);
  CHECK(p_ov.draft_tokens.size() == 5u && p_ov.confidences.size() == 5u);
  CHECK(p_base.draft_tokens != p_ov.draft_tokens || p_base.confidences != p_ov.confidences);

  // 2. ExecuteDsv41StreamPlan works directly on ops created from Dsv41DraftOverlay (verifies GPU streaming path!).
  {
    Dsv41DraftOverlay ov(cfg, true, ov_a_path.string(), sha_a);
    const st::TensorInfo& ti = ov.Info("mtp.0.main_proj.trellis");
    const int k = crucible::exl3_host::WidthCodeFromTrellisWords(ti.shape[2]);
    CHECK(k == 4);
    const int in_dim = 3 * cfg.geom.hidden_size;
    const int out_dim = cfg.geom.hidden_size;
    const size_t tile_bytes = static_cast<size_t>(in_dim / 16) * static_cast<size_t>(out_dim / 16) *
                              static_cast<size_t>(crucible::TileDwords(k)) * sizeof(uint32_t);
    std::vector<uint8_t> streamed_tiles(tile_bytes, 0);
    std::vector<float> streamed_norm(static_cast<size_t>(cfg.geom.hidden_size), 0.0f);
    std::vector<Dsv41UploadOp> ops;
    ops.push_back(MakeDsv41Exl3TrellisOp(ov, "mtp.0.main_proj.trellis", streamed_tiles.data(), in_dim, out_dim, k));
    ops.push_back(MakeDsv41ToF32Op(ov, "mtp.0.main_norm.weight",
                                   reinterpret_cast<uint8_t*>(streamed_norm.data()),
                                   static_cast<size_t>(cfg.geom.hidden_size)));
    HostDeviceSink sink;
    const Dsv41StreamStats stats = ExecuteDsv41StreamPlan(ckpt_dir.string(), ops, {2, 16384, 65536}, sink);
    ov.VerifyUnmodified();
    CHECK(stats.ops_completed == 2u && stats.max_open_shard_fds == 1u);
    CHECK(std::memcmp(streamed_tiles.data(), ov_dspark.Weights().main_proj.exl3_tiles.data(), tile_bytes) == 0);
    CHECK(std::memcmp(streamed_norm.data(), ov_dspark.Weights().main_norm.data(),
                      streamed_norm.size() * sizeof(float)) == 0);
  }

  // 3. Base checkpoint WITHOUT mtp.* shards loads DSpark cleanly from overlay.
  {
    const fs::path no_base_mtp = base / "ckpt_no_base_mtp";
    test_util::SyntheticCkptOptions opt2 = opt;
    opt2.include_dspark = false;
    test_util::BuildSyntheticCheckpoint(no_base_mtp, opt2);
    // Re-enable num_nextn_predict_layers=3 in config.json while keeping base shards free of mtp.* tensors.
    std::ifstream in(no_base_mtp / "config.json");
    std::string cfg_text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const std::string needle = "\"num_nextn_predict_layers\": 0";
    const size_t pos = cfg_text.find(needle);
    CHECK(pos != std::string::npos);
    cfg_text.replace(pos, needle.size(), "\"num_nextn_predict_layers\": 3");
    std::ofstream(no_base_mtp / "config.json") << cfg_text;

    crucible::ffi::LoadConfig lc;
    lc.checkpoint = no_base_mtp.string();
    lc.context = 128;
    lc.prefill_rows = 32;
    lc.mtp_window = 16;
    lc.draft_overlay = ov_a_path.string();
    lc.draft_overlay_sha256 = sha_a;
    crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc);
    crucible::ffi::SessionConfig sc;
    sc.slots = 2;
    auto sess = eng.CreateSession(sc);
    auto& dsv_sess = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(*sess);
    dsv_sess.SetDraftConfidenceForTest(0.0f);
    if (!cfg.engram_layer_ids.empty()) {
      std::vector<int> tok_map(static_cast<size_t>(cfg.geom.vocab_size));
      for (int i = 0; i < cfg.geom.vocab_size; ++i) tok_map[i] = i % cfg.geom.engram_compressed_vocab_size;
      dsv_sess.SetEngramTokenMap(tok_map);
    }

    crucible::ffi::OpenRequest req;
    req.ids = prompt;
    req.max_tokens = 8;
    req.default_stop = false;
    req.spec = 5;
    (void)sess->Open(1, req);
    (void)sess->Open(2, req);
    std::vector<int> ar_toks, sp_toks;
    bool ar_done = false, sp_done = false;
    auto drain = [](const crucible::ffi::Events& evs, std::vector<int>& dst, bool& done) {
      for (const auto& e : evs) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) dst.push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
      }
    };
    drain(sess->Prefill(1, {}, 0, {}), ar_toks, ar_done);
    drain(sess->Prefill(2, {}, 0, {}), sp_toks, sp_done);
    while (!ar_done) drain(sess->Step({1}), ar_toks, ar_done);
    while (!sp_done) drain(sess->VerifyStep({2}), sp_toks, sp_done);
    CHECK(ar_toks.size() == 8u && sp_toks == ar_toks);
  }

  // 4. DeepseekV41HostServe CLI flag parsing & fail-closed refusals.
  {
    auto run_serve_start = [&](std::vector<std::string> args, bool expect_ok) {
      crucible::ffi::ServeConfig scfg;
      scfg.checkpoint = ckpt_dir.string();
      scfg.args = std::move(args);
      std::vector<std::string> lines;
      try {
        crucible::ffi::deepseekv41::DeepseekV41HostServe srv(
            scfg, [&](std::string_view line) { lines.emplace_back(line); });
        CHECK(expect_ok);
        CHECK(!lines.empty() && lines[0].find("\"event\":\"ready\"") != std::string::npos);
        (void)srv.Command(R"({"op":"shutdown"})");
        CHECK(srv.Finish() == 0);
      } catch (const crucible::ffi::ServeEnded& se) {
        CHECK(!expect_ok);
        (void)se;
      }
    };
    run_serve_start({"--ctx", "128", "--streams", "1", "--draft-overlay", ov_a_path.string(),
                     "--draft-overlay-sha256", sha_a}, true);
    run_serve_start({"--ctx", "128", "--streams", "1", "--mtp-window", "0",
                     "--draft-overlay", ov_a_path.string()}, false);
    run_serve_start({"--ctx", "128", "--streams", "1", "--no-mtp",
                     "--draft-overlay", ov_a_path.string()}, false);
    run_serve_start({"--ctx", "128", "--streams", "1", "--draft-overlay-sha256", sha_a}, false);
    run_serve_start({"--ctx", "128", "--streams", "1", "--draft-overlay", ov_a_path.string(),
                     "--draft-overlay-sha256", "badhex"}, false);
    // Exact mode (CRUCIBLE_EXACT=1) allows DeepSeek-V4.1 --draft-overlay and keeps AR == VerifyStep parity.
    {
      ScopedExactEnv exact_on("1");
      run_serve_start({"--ctx", "128", "--streams", "1", "--draft-overlay", ov_a_path.string(),
                       "--draft-overlay-sha256", sha_a}, true);
      run_serve_start({"--ctx", "128", "--streams", "1", "--mtp-window", "0",
                       "--draft-overlay", ov_a_path.string()}, false);
      crucible::ffi::LoadConfig lc;
      lc.checkpoint = ckpt_dir.string();
      lc.context = 128;
      lc.prefill_rows = 32;
      lc.mtp_window = 16;
      lc.draft_overlay = ov_a_path.string();
      lc.draft_overlay_sha256 = sha_a;
      crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc);
      crucible::ffi::SessionConfig sc;
      sc.slots = 2;
      auto sess = eng.CreateSession(sc);
      auto& dsv_sess = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(*sess);
      dsv_sess.SetDraftConfidenceForTest(0.0f);
      if (!cfg.engram_layer_ids.empty()) {
        std::vector<int> tok_map(static_cast<size_t>(cfg.geom.vocab_size));
        for (int i = 0; i < cfg.geom.vocab_size; ++i) tok_map[i] = i % cfg.geom.engram_compressed_vocab_size;
        dsv_sess.SetEngramTokenMap(tok_map);
      }
      crucible::ffi::OpenRequest req;
      req.ids = prompt;
      req.max_tokens = 8;
      req.default_stop = false;
      req.spec = 5;
      (void)sess->Open(1, req);
      (void)sess->Open(2, req);
      std::vector<int> ar_toks, sp_toks;
      bool ar_done = false, sp_done = false;
      auto drain = [](const crucible::ffi::Events& evs, std::vector<int>& dst, bool& done) {
        for (const auto& e : evs) {
          if (e.kind == CRUCIBLE_EVENT_TOKEN) dst.push_back(e.token);
          if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
        }
      };
      drain(sess->Prefill(1, {}, 0, {}), ar_toks, ar_done);
      drain(sess->Prefill(2, {}, 0, {}), sp_toks, sp_done);
      while (!ar_done) drain(sess->Step({1}), ar_toks, ar_done);
      while (!sp_done) drain(sess->VerifyStep({2}), sp_toks, sp_done);
      CHECK(ar_toks.size() == 8u && sp_toks == ar_toks);
    }
  }

  // 5. Dense overlay, monolithic wo_a.weight + collisions, 1214 alternate names + alias collisions,
  // and VerifyUnmodified() mid-load mutation detection.
  {
    const auto& g = cfg.geom;
    const int n_mtp = g.num_nextn_predict_layers;
    const std::string last = "mtp." + std::to_string(n_mtp - 1);
    auto dense_tensors = BuildDsparkOverlayTensors(cfg, 33333u, /*use_exl3=*/false, /*scalar_mul1_0d=*/false);
    const fs::path dense_path = base / "dense_overlay.safetensors";
    WriteSafetensorsWithMeta(dense_path, dense_tensors, R"({"crucible_provenance":"public"})");
    const std::string dense_sha = FileSha256(dense_path);
    {
      Dsv41DraftOverlay dense_ov(cfg, true, dense_path.string(), dense_sha);
      CHECK(dense_ov.Loaded() && dense_ov.Sha256Hex() == dense_sha);
      HostDsparkWeights dense_dw = LoadHostDsparkWeightsFromOverlay(dense_ov, cfg);
      CHECK(dense_dw.loaded && dense_dw.main_proj.exl3_k == 0);
      // Stream a dense weight from the overlay through ExecuteDsv41StreamPlan.
      const size_t main_elems = static_cast<size_t>(g.hidden_size) *
                                static_cast<size_t>(std::max<int>(1, static_cast<int>(cfg.dspark_target_layer_ids.size())) *
                                                    g.hidden_size);
      std::vector<float> streamed_main(main_elems, 0.0f);
      std::vector<Dsv41UploadOp> ops{MakeDsv41ToF32Op(dense_ov, "mtp.0.main_proj.weight",
                                                      reinterpret_cast<uint8_t*>(streamed_main.data()), main_elems)};
      HostDeviceSink sink;
      const Dsv41StreamStats stats = ExecuteDsv41StreamPlan(ckpt_dir.string(), ops, {2, 16384, 65536}, sink);
      CHECK(stats.ops_completed == 1u);
      CHECK(std::memcmp(streamed_main.data(), dense_dw.main_proj.weight_f32.data(), main_elems * sizeof(float)) == 0);
      // End-to-end host engine parity with dense overlay.
      crucible::ffi::LoadConfig lc;
      lc.checkpoint = ckpt_dir.string();
      lc.context = 128;
      lc.prefill_rows = 32;
      lc.mtp_window = 16;
      lc.draft_overlay = dense_path.string();
      lc.draft_overlay_sha256 = dense_sha;
      crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc);
      crucible::ffi::SessionConfig sc;
      sc.slots = 2;
      auto sess = eng.CreateSession(sc);
      auto& dsv_sess = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(*sess);
      dsv_sess.SetDraftConfidenceForTest(0.0f);
      if (!cfg.engram_layer_ids.empty()) {
        std::vector<int> tok_map(static_cast<size_t>(g.vocab_size));
        for (int i = 0; i < g.vocab_size; ++i) tok_map[i] = i % g.engram_compressed_vocab_size;
        dsv_sess.SetEngramTokenMap(tok_map);
      }
      crucible::ffi::OpenRequest req;
      req.ids = prompt;
      req.max_tokens = 6;
      req.default_stop = false;
      req.spec = 5;
      (void)sess->Open(1, req);
      (void)sess->Open(2, req);
      std::vector<int> ar_toks, sp_toks;
      bool ar_done = false, sp_done = false;
      auto drain = [](const crucible::ffi::Events& evs, std::vector<int>& dst, bool& done) {
        for (const auto& e : evs) {
          if (e.kind == CRUCIBLE_EVENT_TOKEN) dst.push_back(e.token);
          if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
        }
      };
      drain(sess->Prefill(1, {}, 0, {}), ar_toks, ar_done);
      drain(sess->Prefill(2, {}, 0, {}), sp_toks, sp_done);
      while (!ar_done) drain(sess->Step({1}), ar_toks, ar_done);
      while (!sp_done) drain(sess->VerifyStep({2}), sp_toks, sp_done);
      CHECK(ar_toks.size() == 6u && sp_toks == ar_toks);
    }

    // Monolithic wo_a.weight (valid) + collision with wo_a.slice.0.{weight,trellis} (refused).
    {
      std::mt19937 rng(44444u);
      std::vector<test_util::RawTensor> mono;
      for (const auto& t : dense_tensors) {
        if (t.name.find(".attn.wo_a.slice.") != std::string::npos) continue;
        mono.push_back(t);
      }
      for (int m = 0; m < n_mtp; ++m) {
        const std::string name = "mtp." + std::to_string(m) + ".attn.wo_a.weight";
        const size_t elems = static_cast<size_t>(g.OTotalRank()) * static_cast<size_t>(g.OGroupInDim());
        mono.push_back({name, "BF16", {g.OTotalRank(), g.OGroupInDim()},
                        test_util::PackBf16(test_util::RandNormal(rng, elems, 0.04f))});
      }
      const fs::path mono_path = base / "mono_woa.safetensors";
      WriteSafetensorsWithMeta(mono_path, mono);
      Dsv41DraftOverlay mono_ov(cfg, true, mono_path.string());
      HostDsparkWeights mono_dw = LoadHostDsparkWeightsFromOverlay(mono_ov, cfg);
      CHECK(mono_dw.loaded);
      DeepseekV41DsparkCpuModel mono_dspark(model, std::move(mono_dw));
      DeepseekV41DsparkCpuState s_mono = mono_dspark.CreateState();
      mono_dspark.UpdateKvFromTarget(taps, static_cast<int>(prompt.size()), s_mono);
      CHECK(mono_dspark.ProposeBlock(seed_tok, s_mono, 5, 0.0f, true).draft_tokens.size() == 5u);

      // Collision: monolithic wo_a.weight + sliced wo_a.slice.0.weight (dense).
      auto collide_dense = dense_tensors;
      const size_t elems = static_cast<size_t>(g.OTotalRank()) * static_cast<size_t>(g.OGroupInDim());
      collide_dense.push_back({"mtp.0.attn.wo_a.weight", "BF16", {g.OTotalRank(), g.OGroupInDim()},
                               test_util::PackBf16(std::vector<float>(elems, 0.01f))});
      const fs::path cd_path = base / "collide_woa_dense.safetensors";
      WriteSafetensorsWithMeta(cd_path, collide_dense);
      CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, cd_path.string()); }, "ambiguous wo_a"));

      // Collision: monolithic wo_a.weight + sliced wo_a.slice.0.trellis (EXL3).
      auto collide_exl3 = BuildDsparkOverlayTensors(cfg, 55555u, true, true);
      collide_exl3.push_back({"mtp.0.attn.wo_a.weight", "BF16", {g.OTotalRank(), g.OGroupInDim()},
                              test_util::PackBf16(std::vector<float>(elems, 0.01f))});
      const fs::path ce_path = base / "collide_woa_exl3.safetensors";
      WriteSafetensorsWithMeta(ce_path, collide_exl3);
      CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, ce_path.string()); }, "ambiguous wo_a"));
    }

    // 1214 alternate tensor names (valid) + all three alias collisions (refused).
    {
      auto alt_tensors = dense_tensors;
      for (auto& t : alt_tensors) {
        if (t.name.ends_with(".ffn.gate.bias")) {
          t.name.replace(t.name.size() - 4u, 4u, "e_score_correction_bias");
        } else if (t.name == last + ".markov_head.markov_w1.weight") {
          t.name = last + ".markov_head.embed.weight";
        } else if (t.name == last + ".markov_head.markov_w2.weight") {
          t.name = last + ".markov_head.head.weight";
        }
      }
      const fs::path alt_path = base / "alt_1214_names.safetensors";
      WriteSafetensorsWithMeta(alt_path, alt_tensors);
      Dsv41DraftOverlay alt_ov(cfg, true, alt_path.string());
      HostDsparkWeights alt_dw = LoadHostDsparkWeightsFromOverlay(alt_ov, cfg);
      CHECK(alt_dw.loaded);
      DeepseekV41DsparkCpuModel alt_dspark(model, std::move(alt_dw));
      DeepseekV41DsparkCpuState s_alt = alt_dspark.CreateState();
      alt_dspark.UpdateKvFromTarget(taps, static_cast<int>(prompt.size()), s_alt);
      CHECK(alt_dspark.ProposeBlock(seed_tok, s_alt, 5, 0.0f, true).draft_tokens.size() == 5u);

      // Collision 1: gate.bias + gate.e_score_correction_bias.
      {
        auto c = dense_tensors;
        for (const auto& t : dense_tensors) {
          if (t.name == "mtp.0.ffn.gate.bias") {
            auto dup = t;
            dup.name = "mtp.0.ffn.gate.e_score_correction_bias";
            c.push_back(std::move(dup));
            break;
          }
        }
        const fs::path p = base / "collide_gate_bias.safetensors";
        WriteSafetensorsWithMeta(p, c);
        CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "ambiguous"));
      }
      // Collision 2: markov_w1.weight + embed.weight.
      {
        auto c = dense_tensors;
        for (const auto& t : dense_tensors) {
          if (t.name == last + ".markov_head.markov_w1.weight") {
            auto dup = t;
            dup.name = last + ".markov_head.embed.weight";
            c.push_back(std::move(dup));
            break;
          }
        }
        const fs::path p = base / "collide_markov_w1.safetensors";
        WriteSafetensorsWithMeta(p, c);
        CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "ambiguous"));
      }
      // Collision 3: markov_w2.weight + head.weight.
      {
        auto c = dense_tensors;
        for (const auto& t : dense_tensors) {
          if (t.name == last + ".markov_head.markov_w2.weight") {
            auto dup = t;
            dup.name = last + ".markov_head.head.weight";
            c.push_back(std::move(dup));
            break;
          }
        }
        const fs::path p = base / "collide_markov_w2.safetensors";
        WriteSafetensorsWithMeta(p, c);
        CHECK(ExpectThrows([&] { Dsv41DraftOverlay ov(cfg, true, p.string()); }, "ambiguous"));
      }
    }

    // VerifyUnmodified() mid-load mutation detection (same-size mtime bump + size growth).
    {
      const fs::path mut_same = base / "mut_same_size.safetensors";
      fs::copy_file(dense_path, mut_same, fs::copy_options::overwrite_existing);
      Dsv41DraftOverlay ov_same(cfg, true, mut_same.string(), dense_sha);
      ov_same.VerifyUnmodified();
      struct stat before{};
      CHECK(::stat(mut_same.c_str(), &before) == 0);
      {
        std::fstream rw(mut_same, std::ios::in | std::ios::out | std::ios::binary);
        rw.seekp(static_cast<std::streamoff>(before.st_size - 1));
        char b = 0;
        rw.read(&b, 1);
        rw.seekp(static_cast<std::streamoff>(before.st_size - 1));
        b ^= 0x01;
        rw.write(&b, 1);
        rw.flush();
      }
      struct timespec ts[2]{before.st_atim, {before.st_mtim.tv_sec + 2, before.st_mtim.tv_nsec}};
      CHECK(::utimensat(AT_FDCWD, mut_same.c_str(), ts, 0) == 0);
      CHECK(ExpectThrows([&] { ov_same.VerifyUnmodified(); }, "changed after validation"));
      std::vector<uint8_t> norm_buf(static_cast<size_t>(g.hidden_size) * 2u);
      CHECK(ExpectThrows([&] { ov_same.ReadBytes("mtp.0.main_norm.weight", norm_buf.data(), norm_buf.size()); },
                         "changed after validation"));
      CHECK(ExpectThrows([&] { (void)LoadHostDsparkWeightsFromOverlay(ov_same, cfg); }, "changed after validation"));

      const fs::path mut_grow = base / "mut_grow_size.safetensors";
      fs::copy_file(dense_path, mut_grow, fs::copy_options::overwrite_existing);
      Dsv41DraftOverlay ov_grow(cfg, true, mut_grow.string(), dense_sha);
      ov_grow.VerifyUnmodified();
      {
        std::ofstream app(mut_grow, std::ios::binary | std::ios::app);
        app.put('\0');
      }
      CHECK(ExpectThrows([&] { ov_grow.VerifyUnmodified(); }, "changed after validation"));
    }
  }

  // 6. Spill-identity and tenant/cache-key isolation: base != overlay A != overlay B.
  {
    const std::string id_base = crucible::ffi::deepseekv41::Dsv41SpillIdentity(ckpt_dir.string(), 6, true);
    const std::string id_a = crucible::ffi::deepseekv41::Dsv41SpillIdentity(ckpt_dir.string(), 6, true, sha_a);
    const std::string id_b = crucible::ffi::deepseekv41::Dsv41SpillIdentity(ckpt_dir.string(), 6, true, sha_b);
    const std::string id_nomtp = crucible::ffi::deepseekv41::Dsv41SpillIdentity(ckpt_dir.string(), 6, false, sha_a);
    CHECK(id_base != id_a && id_base != id_b && id_a != id_b);
    CHECK(id_a.find(sha_a) != std::string::npos);
    CHECK(id_nomtp.find(sha_a) == std::string::npos);

    crucible::sampling::Phases phases;
    const crucible::StateTenant t_base =
        crucible::ffi::deepseekv41::Dsv41PolicyTenant(crucible::kLocalTenant, phases, 0);
    const crucible::StateTenant t_a =
        crucible::ffi::deepseekv41::Dsv41PolicyTenant(crucible::kLocalTenant, phases, 0, sha_a);
    const crucible::StateTenant t_b =
        crucible::ffi::deepseekv41::Dsv41PolicyTenant(crucible::kLocalTenant, phases, 0, sha_b);
    CHECK(t_base != t_a && t_base != t_b && t_a != t_b);
  }
}

static void TestExportedOverlayFromArgs(const std::string& ckpt_dir, const std::string& overlay_path,
                                        const std::string& expected_sha) {
  const DeepseekV41Config cfg = LoadDeepseekV41Config(ckpt_dir);
  Dsv41DraftOverlay ov(cfg, /*mtp_enabled=*/true, overlay_path, expected_sha);
  CHECK(ov.Loaded() && ov.Sha256Hex() == expected_sha);

  // Verify loading into HostDsparkWeights + running end-to-end speculative verification via DeepseekV41HostEngine.
  crucible::ffi::LoadConfig lc;
  lc.checkpoint = ckpt_dir;
  lc.context = 128;
  lc.prefill_rows = 32;
  lc.mtp_window = 16;
  lc.draft_overlay = overlay_path;
  lc.draft_overlay_sha256 = expected_sha;
  crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc);
  crucible::ffi::SessionConfig sc;
  sc.slots = 2;
  auto sess = eng.CreateSession(sc);
  auto& dsv_sess = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41Session&>(*sess);
  dsv_sess.SetDraftConfidenceForTest(0.0f);
  if (!cfg.engram_layer_ids.empty()) {
    std::vector<int> tok_map(static_cast<size_t>(cfg.geom.vocab_size));
    for (int i = 0; i < cfg.geom.vocab_size; ++i) tok_map[i] = i % cfg.geom.engram_compressed_vocab_size;
    dsv_sess.SetEngramTokenMap(tok_map);
  }
  const HostDsparkWeights dw = LoadHostDsparkWeightsFromOverlay(ov, cfg);
  CHECK(dw.loaded && dw.draft_overlay_sha256 == expected_sha);

  if (fs::exists(fs::path(ckpt_dir) / "model.safetensors.index.json")) {
    crucible::ffi::OpenRequest req;
    req.ids = {5, 11, 19, 23, 29, 31, 37, 41};
    req.max_tokens = 6;
    req.default_stop = false;
    req.spec = 5;
    (void)sess->Open(1, req);
    (void)sess->Open(2, req);
    std::vector<int> ar_toks, sp_toks;
    bool ar_done = false, sp_done = false;
    auto drain = [](const crucible::ffi::Events& evs, std::vector<int>& dst, bool& done) {
      for (const auto& e : evs) {
        if (e.kind == CRUCIBLE_EVENT_TOKEN) dst.push_back(e.token);
        if (e.kind == CRUCIBLE_EVENT_DONE) done = true;
      }
    };
    drain(sess->Prefill(1, {}, 0, {}), ar_toks, ar_done);
    drain(sess->Prefill(2, {}, 0, {}), sp_toks, sp_done);
    while (!ar_done) drain(sess->Step({1}), ar_toks, ar_done);
    while (!sp_done) drain(sess->VerifyStep({2}), sp_toks, sp_done);
    CHECK(ar_toks.size() == 6u && sp_toks == ar_toks);
  }
}

int main(int argc, char** argv) {
  if (argc == 5 && std::strcmp(argv[1], "--exported-overlay") == 0) {
    TestExportedOverlayFromArgs(argv[2], argv[3], argv[4]);
    if (g_failures != 0) {
      std::fprintf(stderr, "deepseekv41_draft_overlay_test (--exported-overlay): %d failure(s)\n", g_failures);
      return 1;
    }
    std::printf("deepseekv41_draft_overlay_test (--exported-overlay): ALL PASS\n");
    return 0;
  }

  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_overlay_" + std::to_string(::getpid()));
  fs::remove_all(base);
  fs::create_directories(base);

  const fs::path cfg_ckpt = base / "cfg_ckpt";
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  opt.include_dspark = true;
  test_util::BuildSyntheticCheckpoint(cfg_ckpt, opt);
  const DeepseekV41Config cfg = LoadDeepseekV41Config(cfg_ckpt.string());

  TestValidationAndFailClosed(base, cfg);
  TestHostOverlayExecutionAndIsolation(base);

  fs::remove_all(base);
  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_draft_overlay_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_draft_overlay_test: ALL PASS\n");
  return 0;
}
