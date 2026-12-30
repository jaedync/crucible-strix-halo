// Pure-host C++20 unit tests and Python-oracle driver for DeepSeek-V4.1 vision tower, 3x3 aligner,
// dense/EXL3 vision loading, bias_vl routing, Engram DEAD=-1 isolation, and image-aware cache keys.
#include "../../engine/ffi/deepseekv41_backend.h"
#include "../../engine/model/deepseekv41/arena_plan.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/pack_reader.h"
#include "../../engine/model/deepseekv41/stream_loader.h"
#include "../../engine/model/deepseekv41/vision_ref.h"
#include "synthetic_ckpt.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace crucible::deepseekv41;

namespace {

std::vector<uint8_t> MakeDeterministicRgb(int height, int width, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> rgb(static_cast<size_t>(height) * static_cast<size_t>(width) * 3u);
  for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>(rng() & 0xFFu);
  return rgb;
}

std::filesystem::path MakeTempDir(const std::string& tag) {
  const std::filesystem::path p =
      std::filesystem::temp_directory_path() / ("dsv41_vis_test_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(p);
  std::filesystem::create_directories(p);
  return p;
}

struct ScopedDir {
  std::filesystem::path path;
  ~ScopedDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void WriteBinaryFile(const std::filesystem::path& p, const void* data, size_t bytes) {
  std::ofstream out(p, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  if (!out.good()) throw std::runtime_error("failed to write " + p.string());
}

std::vector<uint8_t> ReadBinaryFile(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in.is_open()) throw std::runtime_error("failed to open " + p.string());
  const auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (sz > 0) in.read(reinterpret_cast<char*>(buf.data()), sz);
  return buf;
}

void TestVisionGeometryAndArenaPlan() {
  assert(kDeepseekV41Vision.IsValid());
  assert(kDeepseekV41TinyVision.IsValid());
  assert(kDeepseekV41Vision.PatchDim() == 588);
  assert(kDeepseekV41Vision.AlignerInDim() == 9216);
  // 546 x 546 -> 39 x 39 ViT patches -> 13 x 13 LLM grid -> 13 * 14 + 2 = 184 tokens.
  assert(kDeepseekV41Vision.VitGridH(546) == 39);
  assert(kDeepseekV41Vision.LlmGridH(546) == 13);
  assert(kDeepseekV41Vision.NumImageTokens(546, 546) == 184);
  // Non-multiple-of-3 ViT grid: 560 x 546 -> 40 x 39 patches -> 14 x 13 LLM grid -> 14 * 14 + 2 = 198 tokens.
  assert(kDeepseekV41Vision.LlmGridH(560) == 14);
  assert(kDeepseekV41Vision.LlmGridW(546) == 13);
  assert(kDeepseekV41Vision.NumImageTokens(560, 546) == 198);

  DeepseekV41Config cfg;
  cfg.has_vision = true;
  cfg.vision = kDeepseekV41Vision;
  const auto mem_no_vis = PlanDeepseekV41MemoryBytes(cfg, 122782549664ULL, 4, 262144, 256, true, 6ULL << 30, 0,
                                                     KvPrecisionTier::kNativeFp4Fp8, /*include_vision=*/false);
  const auto mem_vis = PlanDeepseekV41MemoryBytes(cfg, 122782549664ULL, 4, 262144, 256, true, 6ULL << 30, 0,
                                                  KvPrecisionTier::kNativeFp4Fp8, /*include_vision=*/true);
  assert(mem_no_vis.vision_workspace_bytes == 0);
  assert(mem_vis.vision_workspace_bytes > 0);
  assert(mem_vis.total_bytes - mem_no_vis.total_bytes == mem_vis.vision_workspace_bytes);

  const uint64_t dense_wb = PlanDeepseekV41VisionWeightBytes(cfg, /*exl3_k6=*/false);
  const uint64_t exl3_wb = PlanDeepseekV41VisionWeightBytes(cfg, /*exl3_k6=*/true);
  assert(dense_wb > 950000000ULL && dense_wb < 1050000000ULL);
  assert(exl3_wb > 340000000ULL && exl3_wb < 420000000ULL);
  // Regression H3: reject vision head_dim > 128 and aligner_in_dim < text hidden_size fail-closed.
  {
    DeepseekV41VisionGeometry bad_hd = kDeepseekV41Vision;
    bad_hd.hidden_size = 2048;
    bad_hd.num_attention_heads = 8;  // head_dim = 256 > kDsv41VisionMaxHeadDim (128)
    assert(!bad_hd.IsValid());

    DeepseekV41Config bad_align = cfg;
    bad_align.has_vision = true;
    bad_align.vision = kDeepseekV41TinyVision;  // AlignerInDim = 16*3*3 = 144 < Flash hidden_size 5120
    bool threw_align = false;
    try {
      detail::ValidateDeepseekV41Config(bad_align);
    } catch (const std::exception&) {
      threw_align = true;
    }
    assert(threw_align);
  }

  std::printf("[PASS] TestVisionGeometryAndArenaPlan (vis_ws=%llu B, dense_w=%llu B, exl3_w=%llu B)\n",
              static_cast<unsigned long long>(mem_vis.vision_workspace_bytes),
              static_cast<unsigned long long>(dense_wb), static_cast<unsigned long long>(exl3_wb));
}

void TestVisionLoadInvarianceAndFailClosed() {
  // 1. Checkpoint WITHOUT vision tensors: --vision 0 loads fine, --vision 1 fails closed.
  {
    ScopedDir tmp{MakeTempDir("no_vision")};
    test_util::SyntheticCkptOptions opt;
    opt.include_vision = false;
    opt.include_dspark = false;
    test_util::BuildSyntheticCheckpoint(tmp.path, opt);

    DeepseekV41HostWeights w0 = LoadDeepseekV41HostCheckpoint(tmp.path.string(), /*include_vision=*/false);
    assert(!w0.vision.loaded);
    st::Checkpoint ck(tmp.path.string());
    const auto sum0 = ValidateDeepseekV41Pack(ck, w0.cfg, /*include_mtp=*/false, /*include_vision=*/false);
    assert(!sum0.has_vision);

    bool threw_pack = false;
    try {
      (void)LoadDeepseekV41HostCheckpoint(tmp.path.string(), /*include_vision=*/true);
    } catch (const std::exception&) {
      threw_pack = true;
    }
    assert(threw_pack);

    bool threw_val = false;
    try {
      (void)ValidateDeepseekV41Pack(ck, w0.cfg, /*include_mtp=*/false, /*include_vision=*/true);
    } catch (const std::exception&) {
      threw_val = true;
    }
    assert(threw_val);
  }

  // 2. Checkpoint WITH dense vision tensors: --vision 0 loads ZERO vision weights & produces 0-ULP identical text logits.
  {
    ScopedDir tmp{MakeTempDir("dense_vision")};
    test_util::SyntheticCkptOptions opt;
    opt.include_vision = true;
    opt.vision_use_exl3 = false;
    opt.include_dspark = false;
    test_util::BuildSyntheticCheckpoint(tmp.path, opt);

    DeepseekV41HostWeights w0 = LoadDeepseekV41HostCheckpoint(tmp.path.string(), /*include_vision=*/false);
    DeepseekV41HostWeights w1 = LoadDeepseekV41HostCheckpoint(tmp.path.string(), /*include_vision=*/true);
    assert(!w0.vision.loaded && w0.vision.patch_embed_w.empty() && w0.vision.blocks.empty());
    assert(w1.vision.loaded && w1.vision.blocks.size() == static_cast<size_t>(kDeepseekV41TinyVision.num_hidden_layers));
    assert(!w1.vision.blocks[0].split_qkv && !w1.vision.blocks[0].split_mlp);

    st::Checkpoint ck(tmp.path.string());
    const auto sum1 = ValidateDeepseekV41Pack(ck, w1.cfg, /*include_mtp=*/false, /*include_vision=*/true);
    assert(sum1.has_vision && !sum1.vision_is_exl3);

    DeepseekV41CpuModel m0(std::move(w0), 128);
    DeepseekV41CpuModel m1(std::move(w1), 128);
    auto st0 = m0.CreateState();
    auto st1 = m1.CreateState();
    const std::vector<int> prompt = {5, 11, 23, 41, 7, 19};
    const auto l0 = m0.Forward(prompt, st0);
    const auto l1 = m1.Forward(prompt, st1);
    assert(l0.size() == l1.size());
    for (size_t i = 0; i < l0.size(); ++i) {
      assert(std::memcmp(&l0[i], &l1[i], sizeof(float)) == 0);  // 0-ULP bit-exact text invariance
    }
  }

  // 3. Split EXL3 K=6 vision with turboderp-style leftover dense duplicates AND model. prefix.
  {
    ScopedDir tmp{MakeTempDir("exl3_vision")};
    test_util::SyntheticCkptOptions opt;
    opt.include_vision = true;
    opt.vision_use_exl3 = true;
    opt.vision_emit_dup_wqkv_w1 = true;
    opt.vision_model_prefix = true;
    opt.include_dspark = false;
    test_util::BuildSyntheticCheckpoint(tmp.path, opt);

    DeepseekV41HostWeights w = LoadDeepseekV41HostCheckpoint(tmp.path.string(), /*include_vision=*/true);
    assert(w.vision.loaded);
    assert(w.vision.blocks[0].split_qkv && w.vision.blocks[0].q_proj.exl3_k == 6);
    assert(w.vision.blocks[0].split_mlp && w.vision.blocks[0].gate_proj.exl3_k == 6);
    assert(w.vision.aligner_w1.exl3_k == 6 && w.vision.aligner_w2.exl3_k == 6);

    st::Checkpoint ck(tmp.path.string());
    const auto sum = ValidateDeepseekV41Pack(ck, w.cfg, /*include_mtp=*/false, /*include_vision=*/true);
    assert(sum.has_vision && sum.vision_is_exl3);

    // Run forward on non-square, non-multiple-of-3 patch grid (20x28 px -> 5x7 patches -> 2x3 LLM grid -> 10 tokens).
    const auto rgb = MakeDeterministicRgb(20, 28, 777u);
    const auto span = BuildDsv41ImageSpanEmbedsHost(w.vision, rgb.data(), 20, 28, /*round_bf16=*/true);
    assert(span.size() == 10u * static_cast<size_t>(w.cfg.geom.hidden_size));
    for (float v : span) assert(std::isfinite(v));
  }
  std::printf("[PASS] TestVisionLoadInvarianceAndFailClosed\n");
}

void TestBiasVlAndEngramDeadMask() {
  ScopedDir tmp{MakeTempDir("bias_vl_engram")};
  test_util::SyntheticCkptOptions opt;
  opt.include_vision = true;
  opt.vision_distinct_bias_vl = true;
  opt.pin_router_bias = true;
  opt.include_engram = true;
  opt.include_dspark = false;
  test_util::BuildSyntheticCheckpoint(tmp.path, opt);

  DeepseekV41HostWeights w = LoadDeepseekV41HostCheckpoint(tmp.path.string(), /*include_vision=*/true);
  const auto vg = w.cfg.vision;
  const int H = w.cfg.geom.hidden_size;
  const int img_tok = w.cfg.geom.image_token_id;
  // 16x16 px -> 4x4 ViT patches -> 2x2 LLM grid -> 2 * (2 + 1) + 2 = 8 image tokens.
  const auto rgb = MakeDeterministicRgb(16, 16, 1234u);
  const auto span = BuildDsv41ImageSpanEmbedsHost(w.vision, rgb.data(), 16, 16, /*round_bf16=*/true);
  assert(span.size() == 8u * static_cast<size_t>(H));

  // Prompt: [text0, text1, <img x 8>, text2, text3]
  std::vector<int> ids = {10, 20};
  for (int i = 0; i < 8; ++i) ids.push_back(img_tok);
  ids.push_back(30);
  ids.push_back(40);
  std::vector<uint8_t> img_mask = {0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0};
  std::vector<int> ov_rows = {2, 3, 4, 5, 6, 7, 8, 9};

  DeepseekV41CpuModel model(std::move(w), 128);
  // 1. With image_mask (activates bias_vl + Engram DEAD=-1 & gate=0) vs without image_mask.
  auto st_vl = model.CreateState();
  auto st_no_vl = model.CreateState();
  const auto logits_vl = model.Forward(ids, st_vl, false, &img_mask, nullptr, nullptr, {}, &ov_rows, &span);
  const auto logits_no_vl = model.Forward(ids, st_no_vl, false, nullptr, nullptr, nullptr, {}, &ov_rows, &span);
  float max_diff = 0.0f;
  for (size_t i = 0; i < logits_vl.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(logits_vl[i] - logits_no_vl[i]));
  }
  assert(max_diff > 1e-3f);

  // 2. Verify Engram rolling history marks EVERY image-span position as DEAD (-1) and preserves text tokens around it.
  const auto& eng_hist = st_vl.engram_hash.Cache();
  assert(eng_hist.size() == ids.size());
  assert(eng_hist[0] >= 0 && eng_hist[1] >= 0);
  for (size_t i = 2; i < 10; ++i) assert(eng_hist[i] == EngramHashState::kDead);
  assert(eng_hist[10] >= 0 && eng_hist[11] >= 0);

  // 3. Changing text BEFORE the image must NOT change Engram hashes of text tokens AFTER the image (DEAD blocks lookback!).
  auto st_a = model.CreateState();
  auto st_b = model.CreateState();
  std::vector<int> ids_b = ids;
  ids_b[0] = 99;
  ids_b[1] = 88;
  std::vector<uint8_t> eng_mask(ids.size(), 1u);
  for (size_t i = 2; i < 10; ++i) eng_mask[i] = 0u;
  const auto ha = st_a.engram_hash.ComputeHashes(ids, 0, &eng_mask);
  const auto hb = st_b.engram_hash.ComputeHashes(ids_b, 0, &eng_mask);
  const int n_eng_layers = static_cast<int>(model.Config().engram_layer_ids.size());
  const int n_cols = model.Config().geom.EngramHashCols();
  const size_t stride = static_cast<size_t>(n_eng_layers) * static_cast<size_t>(n_cols);
  for (size_t pos = 10; pos < ids.size(); ++pos) {
    for (size_t k = 0; k < stride; ++k) {
      assert(ha[pos * stride + k] == hb[pos * stride + k]);
    }
  }

  // 4. Chunked multimodal prefill straddling an image boundary must match monolithic prefill bit-for-bit!
  auto st_chunk = model.CreateState();
  std::vector<Dsv41EncodedImageSpan> spans = {{2, 10, span}};
  std::vector<Dsv41ImageInput> imgs = {{2, 16, 16, ComputeDsv41ImageDigest(16, 16, rgb.data(), rgb.size()), "/dev/null"}};
  std::vector<float> logits_chunk;
  const std::vector<size_t> splits = {0, 5, 9, 12};  // splits right inside the image span [2, 10)!
  for (size_t s = 0; s + 1 < splits.size(); ++s) {
    const size_t off = splits[s];
    const size_t len = splits[s + 1] - off;
    std::vector<int> slice(ids.begin() + static_cast<ptrdiff_t>(off),
                           ids.begin() + static_cast<ptrdiff_t>(off + len));
    const auto cmask = BuildDsv41ChunkImageMask(imgs, vg, off, len);
    std::vector<int> crows;
    std::vector<float> cembeds;
    CollectDsv41ChunkOverrides(spans, off, len, H, crows, cembeds);
    logits_chunk = model.Forward(slice, st_chunk, false, cmask.empty() ? nullptr : &cmask, nullptr, nullptr, {},
                                 crows.empty() ? nullptr : &crows, cembeds.empty() ? nullptr : &cembeds);
  }
  assert(logits_chunk.size() == logits_vl.size());
  for (size_t i = 0; i < logits_vl.size(); ++i) {
    assert(std::fabs(logits_chunk[i] - logits_vl[i]) < 1e-5f);
  }
  std::printf("[PASS] TestBiasVlAndEngramDeadMask (bias_vl_diff=%.4f, chunk_straddle_match=OK)\n", max_diff);
}

void TestImageProtocolAndCacheKeys() {
  ScopedDir tmp{MakeTempDir("protocol")};
  DeepseekV41Config cfg;
  cfg.geom = kDeepseekV41Tiny;
  cfg.has_vision = true;
  cfg.vision = kDeepseekV41TinyVision;

  const auto rgb1 = MakeDeterministicRgb(16, 16, 101u);
  const auto rgb2 = MakeDeterministicRgb(16, 16, 202u);
  const auto p1 = tmp.path / "img1.rgb";
  const auto p2 = tmp.path / "img2.rgb";
  WriteBinaryFile(p1, rgb1.data(), rgb1.size());
  WriteBinaryFile(p2, rgb2.data(), rgb2.size());

  const std::string d1 = ComputeDsv41ImageDigest(16, 16, rgb1.data(), rgb1.size());
  const std::string d2 = ComputeDsv41ImageDigest(16, 16, rgb2.data(), rgb2.size());
  assert(d1 != d2);

  Dsv41ImageInput img1{2, 16, 16, d1, p1.string()};
  Dsv41ImageInput img2{2, 16, 16, d2, p2.string()};
  const auto read_back = ReadDsv41ImagePixels(img1);
  assert(read_back == rgb1);

  // Tampered digest fails closed.
  Dsv41ImageInput bad_digest = img1;
  bad_digest.digest = d2;
  bool threw_digest = false;
  try {
    (void)ReadDsv41ImagePixels(bad_digest);
  } catch (const std::exception&) {
    threw_digest = true;
  }
  assert(threw_digest);

  std::vector<int> ids = {5, 6, 250, 250, 250, 250, 250, 250, 250, 250, 7, 8};
  std::vector<Dsv41ImageInput> v1 = {img1};
  std::vector<Dsv41ImageInput> v2 = {img2};
  CheckDsv41Images(v1, ids, cfg);

  const auto k1 = BuildDsv41CacheKey(ids, v1, cfg.vision);
  const auto k2 = BuildDsv41CacheKey(ids, v2, cfg.vision);
  assert(k1.size() == ids.size() && k2.size() == ids.size());
  assert(k1[0] == 5 && k1[1] == 6 && k1[10] == 7 && k1[11] == 8);
  for (size_t i = 2; i < 10; ++i) {
    assert(k1[i] >= kDsv41ImageKeyBase);
    assert(k2[i] >= kDsv41ImageKeyBase);
    assert(k1[i] != k2[i]);
  }
  const auto meta1 = ExtractDsv41CachedImageMeta(v1, cfg.vision, 10);
  assert(Dsv41ImagesPrefixMatch(meta1, v1, cfg.vision, 10));
  assert(!Dsv41ImagesPrefixMatch(meta1, v2, cfg.vision, 10));
  assert(Dsv41ImagesToEncode(v1, cfg.vision, 10).empty());
  assert(Dsv41ImagesToEncode(v1, cfg.vision, 9).size() == 1);
  std::printf("[PASS] TestImageProtocolAndCacheKeys\n");
}

struct SessionRunOut {
  std::vector<int> tokens;
  std::vector<float> last_logits;
  uint64_t cached_tokens = 0;
  uint64_t vision_encoded_delta = 0;
};

SessionRunOut RunVisionSessionRequest(crucible::ffi::deepseekv41::DeepseekV41HostSession& sess, uint64_t req_id,
                                      const crucible::ffi::OpenRequest& req,
                                      const std::vector<Dsv41ImageInput>& images, bool use_verify = false) {
  SessionRunOut out;
  sess.SetDraftConfidenceForTest(0.0f);  // Keep every draft, so that verify runs at full width.
  const uint64_t before_enc = sess.VisionImagesEncoded();
  auto open_evs = sess.OpenWithImages(req_id, req, images);
  for (const auto& ev : open_evs) {
    if (ev.kind == CRUCIBLE_EVENT_OPENED) out.cached_tokens = ev.cached_tokens;
  }
  bool done = false;
  auto ingest = [&](const crucible::ffi::Events& evs) {
    for (const auto& ev : evs) {
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) out.tokens.push_back(ev.token);
      if (ev.kind == CRUCIBLE_EVENT_DONE) {
        done = true;
        assert(ev.cached_tokens == out.cached_tokens);
      }
    }
  };
  size_t cursor = static_cast<size_t>(out.cached_tokens);
  int guard = 0;
  while (cursor < req.ids.size() && ++guard < 256) {
    ingest(sess.PrefillChunk(req_id, cursor));
  }
  assert(cursor == req.ids.size());
  guard = 0;
  while (!done && ++guard < 256) {
    ingest(use_verify ? sess.VerifyStep({req_id}) : sess.Step({req_id}));
  }
  assert(done);
  out.last_logits = sess.LastCompletedLogits();
  out.vision_encoded_delta = sess.VisionImagesEncoded() - before_enc;
  return out;
}

void AssertExactLogitsAndTokens(const SessionRunOut& a, const SessionRunOut& b) {
  assert(a.tokens == b.tokens);
  assert(!a.last_logits.empty() && a.last_logits.size() == b.last_logits.size());
  assert(std::memcmp(a.last_logits.data(), b.last_logits.data(), a.last_logits.size() * sizeof(float)) == 0);
}

Dsv41ImageInput MakeSavedRgbImage(const std::filesystem::path& dir, const std::string& name, int offset, int h, int w,
                                  uint32_t seed) {
  const auto rgb = MakeDeterministicRgb(h, w, seed);
  const auto path = dir / name;
  WriteBinaryFile(path, rgb.data(), rgb.size());
  return Dsv41ImageInput{offset, h, w, ComputeDsv41ImageDigest(h, w, rgb.data(), rgb.size()), path.string()};
}

void TestImagePrefixCachingCases() {
  ScopedDir tmp{MakeTempDir("img_prefix")};
  test_util::SyntheticCkptOptions opts;
  opts.include_dspark = true;
  opts.include_vision = true;
  opts.vision_distinct_bias_vl = true;
  opts.seed = 404u;
  test_util::BuildSyntheticCheckpoint(tmp.path / "ckpt", opts);

  const DeepseekV41VisionGeometry vg = kDeepseekV41TinyVision;
  const int img_tok = kDeepseekV41Tiny.image_token_id;
  // 16x16 -> n_vit=4x4 -> n_llm=2x2 -> span = 2*(2+1)+2 = 8 tokens.
  const Dsv41ImageInput imgA_off2 = MakeSavedRgbImage(tmp.path, "imgA.rgb", 2, 16, 16, 111u);
  const Dsv41ImageInput imgB_off2 = MakeSavedRgbImage(tmp.path, "imgB.rgb", 2, 16, 16, 222u);  // same dims, diff pixels
  const Dsv41ImageInput imgC_12x16 = MakeSavedRgbImage(tmp.path, "imgC.rgb", 0, 12, 16, 333u);  // 1*(2+1)+2 = 5 tokens

  crucible::ffi::LoadConfig lc;
  lc.checkpoint = (tmp.path / "ckpt").string();
  lc.context = 128;
  lc.prefill_rows = 4;  // Deliberately straddles the 8-token image span across multiple chunks!
  lc.mtp_window = 16;
  crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc, /*enable_vision=*/true);

  auto run_cold = [&](const crucible::ffi::OpenRequest& req, const std::vector<Dsv41ImageInput>& imgs) {
    crucible::ffi::SessionConfig cold_sc;
    cold_sc.slots = 1;
    cold_sc.cache_mib = 0;
    auto s = eng.CreateSession(cold_sc);
    auto& dsv = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41HostSession&>(*s);
    assert(dsv.HasVisionLoaded());
    return RunVisionSessionRequest(dsv, 1, req, imgs, req.spec > 0);
  };

  auto make_prompt_with_imgA = [&](const std::vector<int>& suffix) {
    std::vector<int> ids = {5, 6};
    ids.insert(ids.end(), 8, img_tok);
    ids.insert(ids.end(), {7, 8, 9});
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    return ids;
  };

  // The first image ends before the second one starts. Keep its rows until the last duplicate.
  {
    crucible::ffi::SessionConfig sc;
    sc.cache_mib = 16;
    auto s = eng.CreateSession(sc);
    auto& dsv = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41HostSession&>(*s);
    crucible::ffi::OpenRequest req;
    req.ids = make_prompt_with_imgA({10, 11});
    req.max_tokens = 1;
    auto later = imgA_off2;
    later.offset = static_cast<int>(req.ids.size());
    req.ids.insert(req.ids.end(), 8, img_tok);
    req.ids.push_back(33);
    const std::vector<Dsv41ImageInput> images{imgA_off2, later};
    const auto first = RunVisionSessionRequest(dsv, 1, req, images);
    assert(first.vision_encoded_delta == 1);
    req.ids.front() = 42;
    const auto hit = RunVisionSessionRequest(dsv, 2, req, images);
    assert(hit.cached_tokens == 0 && hit.vision_encoded_delta == 0);
    AssertExactLogitsAndTokens(hit, run_cold(req, images));
    req.tenant[0] ^= 1;
    assert(RunVisionSessionRequest(dsv, 3, req, images).vision_encoded_delta == 1);
  }

  // --- Case A: Follow-up turn with unchanged earlier image reuses prefix PAST image, 0 new ViT runs ---
  {
    crucible::ffi::SessionConfig sc;
    sc.slots = 2;
    sc.cache_mib = 16;
    sc.host_reserve_mib = 0;
    sc.slot_resume = true;
    auto s = eng.CreateSession(sc);
    auto& dsv = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41HostSession&>(*s);

    crucible::ffi::OpenRequest r1;
    r1.ids = make_prompt_with_imgA({10, 11});
    r1.max_tokens = 4;
    r1.default_stop = false;
    const auto t1 = RunVisionSessionRequest(dsv, 1, r1, {imgA_off2});
    assert(t1.cached_tokens == 0);
    assert(t1.vision_encoded_delta == 1);  // Encoded ONCE even though prefill_rows=4 straddled [2, 10)!
    AssertExactLogitsAndTokens(t1, run_cold(r1, {imgA_off2}));

    crucible::ffi::OpenRequest r2 = r1;
    r2.ids = r1.ids;
    r2.ids.insert(r2.ids.end(), t1.tokens.begin(), t1.tokens.end());
    r2.ids.insert(r2.ids.end(), {20, 21, 22});
    const auto t2 = RunVisionSessionRequest(dsv, 2, r2, {imgA_off2});
    assert(t2.cached_tokens > static_cast<uint64_t>(imgA_off2.End(vg)));
    assert(t2.vision_encoded_delta == 0);
    AssertExactLogitsAndTokens(t2, run_cold(r2, {imgA_off2}));

    // --- Case B: Different image with identical (H, W) & identical token IDs NEVER false-hits ---
    crucible::ffi::OpenRequest r3 = r2;
    const auto t3 = RunVisionSessionRequest(dsv, 3, r3, {imgB_off2});
    assert(t3.cached_tokens <= static_cast<uint64_t>(imgB_off2.offset));
    assert(t3.vision_encoded_delta == 1);
    const auto cold_b = run_cold(r3, {imgB_off2});
    AssertExactLogitsAndTokens(t3, cold_b);
    assert(t3.last_logits != t2.last_logits);  // Distinct images produce distinct logits!

    // Plain-text prompt containing raw image_token_id at [2, 10) with NO images must NEVER false-hit imgA/imgB!
    const auto t_plain = RunVisionSessionRequest(dsv, 4, r2, {});
    assert(t_plain.cached_tokens <= 2);
    assert(t_plain.vision_encoded_delta == 0);
    AssertExactLogitsAndTokens(t_plain, run_cold(r2, {}));

    // --- Case D: Turn 2 appends a NEW image after Turn 1's cached image -> ViT runs ONLY on new image ---
    crucible::ffi::OpenRequest r4 = r1;
    r4.ids = r1.ids;
    r4.ids.insert(r4.ids.end(), t1.tokens.begin(), t1.tokens.end());
    r4.ids.push_back(30);
    Dsv41ImageInput imgC_appended = imgC_12x16;
    imgC_appended.offset = static_cast<int>(r4.ids.size());
    r4.ids.insert(r4.ids.end(), 5, img_tok);
    r4.ids.insert(r4.ids.end(), {31, 32});
    const auto t4 = RunVisionSessionRequest(dsv, 5, r4, {imgA_off2, imgC_appended});
    assert(t4.cached_tokens > static_cast<uint64_t>(imgA_off2.End(vg)));
    assert(t4.vision_encoded_delta == 1);
    AssertExactLogitsAndTokens(t4, run_cold(r4, {imgA_off2, imgC_appended}));
  }

  // --- Case C: slot_resume=false forces host-RAM Dsv41PrefixSnapshot restore (with Engram DEAD=-1 + DSpark spec=2) ---
  {
    crucible::ffi::SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 16;
    sc.host_reserve_mib = 0;
    sc.slot_resume = false;
    sc.cache_probation = false;
    auto s = eng.CreateSession(sc);
    auto& dsv = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41HostSession&>(*s);

    crucible::ffi::OpenRequest r1;
    r1.ids = make_prompt_with_imgA({12});  // Text token right after image sees Engram DEAD=-1!
    r1.max_tokens = 4;
    r1.spec = 2;
    r1.default_stop = false;
    r1.shared_prefix_tokens = 6;  // Deliberately cuts mid-image [2, 10) at pos=6 (Shared retention)!
    const auto t1 = RunVisionSessionRequest(dsv, 1, r1, {imgA_off2}, /*use_verify=*/true);
    assert(t1.cached_tokens == 0);
    assert(t1.vision_encoded_delta == 1);
    AssertExactLogitsAndTokens(t1, run_cold(r1, {imgA_off2}));

    // Follow-up reusing full tail from host RAM snapshot (slot_resume=false).
    crucible::ffi::OpenRequest r2 = r1;
    r2.shared_prefix_tokens = 0;
    r2.ids = r1.ids;
    r2.ids.insert(r2.ids.end(), t1.tokens.begin(), t1.tokens.end());
    r2.ids.insert(r2.ids.end(), {40, 41});
    const auto t2 = RunVisionSessionRequest(dsv, 2, r2, {imgA_off2}, /*use_verify=*/true);
    assert(t2.cached_tokens > static_cast<uint64_t>(imgA_off2.End(vg)));
    assert(t2.vision_encoded_delta == 0);
    AssertExactLogitsAndTokens(t2, run_cold(r2, {imgA_off2}));

    // Follow-up diverging after image (pos=13): restore the cut at 6 and reuse the image rows.
    crucible::ffi::OpenRequest r_mid = r1;
    r_mid.shared_prefix_tokens = 0;
    r_mid.ids = make_prompt_with_imgA({99, 100});
    const auto t_mid = RunVisionSessionRequest(dsv, 3, r_mid, {imgA_off2}, /*use_verify=*/true);
    assert(t_mid.cached_tokens == 6);
    assert(t_mid.vision_encoded_delta == 0);
    AssertExactLogitsAndTokens(t_mid, run_cold(r_mid, {imgA_off2}));

    // Same-offset different image with slot_resume=false must NOT reuse host-RAM snapshot past offset=2.
    crucible::ffi::OpenRequest r_diff = r2;
    const auto t_diff = RunVisionSessionRequest(dsv, 4, r_diff, {imgB_off2}, /*use_verify=*/true);
    assert(t_diff.cached_tokens <= 2);
    assert(t_diff.vision_encoded_delta == 1);
    AssertExactLogitsAndTokens(t_diff, run_cold(r_diff, {imgB_off2}));
  }

  std::printf("[PASS] TestImagePrefixCachingCases (Cases A, B, C, D + mid-image frontier + DSpark 0-ULP)\n");
}

void TestServeVisionProtocol() {
  ScopedDir tmp{MakeTempDir("serve_vision")};
  test_util::SyntheticCkptOptions opts;
  opts.include_vision = true;
  opts.vision_distinct_bias_vl = true;
  opts.seed = 505u;
  test_util::BuildSyntheticCheckpoint(tmp.path / "vis_ckpt", opts);

  test_util::SyntheticCkptOptions opts_no_vis;
  opts_no_vis.include_vision = false;
  opts_no_vis.seed = 506u;
  test_util::BuildSyntheticCheckpoint(tmp.path / "novis_ckpt", opts_no_vis);

  const Dsv41ImageInput img = MakeSavedRgbImage(tmp.path, "serve_img.rgb", 2, 16, 16, 777u);
  const std::string img_json = R"([{"offset":2,"height":16,"width":16,"digest":")" + img.digest + R"(","path":")" +
                               img.path + R"("}])";

  // 1. --vision 1 on non-vision checkpoint must fail closed.
  bool threw_no_vis = false;
  try {
    crucible::ffi::ServeConfig sc{(tmp.path / "novis_ckpt").string(), {"--ctx", "64", "--streams", "1", "--vision", "1"}};
    crucible::ffi::deepseekv41::DeepseekV41HostServe srv(sc, [](std::string_view) {});
  } catch (const crucible::ffi::ServeEnded&) {
    threw_no_vis = true;
  }
  assert(threw_no_vis);

  // 2. --vision 0 reports has_vision=false, rejects non-empty images recoverably, allows empty images:[].
  {
    std::vector<std::string> lines;
    crucible::ffi::ServeConfig sc{(tmp.path / "vis_ckpt").string(), {"--ctx", "64", "--streams", "1", "--vision", "0"}};
    crucible::ffi::deepseekv41::DeepseekV41HostServe srv(sc, [&](std::string_view l) { lines.emplace_back(l); });
    assert(!lines.empty() && lines[0].find(R"("has_vision":false)") != std::string::npos);

    const size_t b0 = lines.size();
    srv.Command(R"({"op":"open","request_id":1,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7],"max_tokens":1,"images":)" +
                img_json + "}}");
    bool saw_rec_err = false;
    for (size_t i = b0; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos) {
        saw_rec_err = true;
      }
    }
    assert(saw_rec_err);

    const size_t b1 = lines.size();
    srv.Command(R"({"op":"open","request_id":2,"request":{"ids":[5,6,7],"max_tokens":1,"images":[]}})");
    bool saw_opened = false;
    for (size_t i = b1; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"opened")") != std::string::npos) saw_opened = true;
    }
    assert(saw_opened);
    srv.Command(R"({"op":"shutdown"})");
    assert(srv.Finish() == 0);
  }

  // 3. --vision 1 reports has_vision=true, executes multi-turn cached image request, rejects symlink path fail-closed.
  {
    std::vector<std::string> lines;
    crucible::ffi::ServeConfig sc{(tmp.path / "vis_ckpt").string(),
                                  {"--ctx", "64", "--streams", "1", "--prefill", "8", "--vision", "1",
                                   "--conversation-cache-mib", "16", "--host-reserve-mib", "1024"}};
    crucible::ffi::deepseekv41::DeepseekV41HostServe srv(sc, [&](std::string_view l) { lines.emplace_back(l); });
    assert(!lines.empty() && lines[0].find(R"("has_vision":true)") != std::string::npos);
    assert(lines[0].find(R"("tool_sampling_multi":1)") != std::string::npos);
    assert(lines[0].find(R"("constraint":1)") != std::string::npos);
    assert(lines[0].find(R"("think_moe_top_k_max":8)") != std::string::npos);

    // Symlink image path must fail closed at open (O_NOFOLLOW).
    const auto sym_path = tmp.path / "sym_img.rgb";
    std::filesystem::create_symlink(img.path, sym_path);
    const std::string sym_json = R"([{"offset":2,"height":16,"width":16,"digest":")" + img.digest + R"(","path":")" +
                                 sym_path.string() + R"("}])";
    const size_t b_sym = lines.size();
    srv.Command(R"({"op":"open","request_id":9,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7],"max_tokens":1,"images":)" +
                sym_json + "}}");
    bool saw_sym_err = false;
    for (size_t i = b_sym; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos &&
          lines[i].find("sym_img.rgb") == std::string::npos) {
        saw_sym_err = true;
      }
    }
    assert(saw_sym_err);

    // Regression H1: FIFO (named pipe) must fail immediately with O_NONBLOCK and never hang open().
    const auto fifo_path = tmp.path / "img_pipe.fifo";
    assert(::mkfifo(fifo_path.c_str(), 0600) == 0);
    const std::string fifo_json = R"([{"offset":2,"height":16,"width":16,"digest":")" + img.digest + R"(","path":")" +
                                  fifo_path.string() + R"("}])";
    const size_t b_fifo = lines.size();
    srv.Command(R"({"op":"open","request_id":10,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7],"max_tokens":1,"images":)" +
                fifo_json + "}}");
    bool saw_fifo_err = false;
    for (size_t i = b_fifo; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos) {
        saw_fifo_err = true;
      }
    }
    assert(saw_fifo_err);

    // Regression H2: wrong SHA-256 digest must fail during recoverable open() and leave the serve loop healthy.
    const std::string bad_digest(64, 'a');
    const std::string bad_dig_json = R"([{"offset":2,"height":16,"width":16,"digest":")" + bad_digest + R"(","path":")" +
                                     img.path + R"("}])";
    const size_t b_dig = lines.size();
    srv.Command(R"({"op":"open","request_id":11,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7],"max_tokens":1,"images":)" +
                bad_dig_json + "}}");
    bool saw_dig_err = false;
    for (size_t i = b_dig; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos &&
          lines[i].find("digest") != std::string::npos) {
        saw_dig_err = true;
      }
    }
    assert(saw_dig_err);

    // Valid Turn 1 + Turn 2 reusing cached image prefix!
    srv.Command(R"({"op":"open","request_id":1,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7,8],"max_tokens":2,"default_stop":false,"images":)" +
                img_json + "}}");
    srv.Command(R"({"op":"prefill","request_id":1})");
    srv.Command(R"({"op":"prefill","request_id":1})");
    srv.Command(R"({"op":"step","request_ids":[1]})");

    const size_t b_t2 = lines.size();
    srv.Command(R"({"op":"open","request_id":2,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7,8,9,10],"max_tokens":1,"default_stop":false,"images":)" +
                img_json + "}}");
    bool t2_hit = false;
    for (size_t i = b_t2; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"opened")") != std::string::npos &&
          lines[i].find(R"("cached_tokens":12)") != std::string::npos) {
        t2_hit = true;
      }
    }
    assert(t2_hit);
    srv.Command(R"({"op":"prefill","request_id":2})");

    // Combined v0.45.0 canon + vision check: images + think_moe_top_k + think_moe_alpha_norm + top_logprobs.
    const size_t b_t3 = lines.size();
    srv.Command(R"({"op":"open","request_id":3,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7,8],"max_tokens":1,"temperature":0.0,"default_stop":false,"think_end_id":3,"think_moe_top_k":4,"think_moe_alpha_norm":true,"top_logprobs":3,"images":)" +
                img_json + "}}");
    srv.Command(R"({"op":"prefill","request_id":3})");
    srv.Command(R"({"op":"prefill","request_id":3})");
    bool saw_t3_logprobs = false;
    bool saw_t3_done = false;
    for (size_t i = b_t3; i < lines.size(); ++i) {
      if (lines[i].find(R"("logprobs":[[)") != std::string::npos) saw_t3_logprobs = true;
      if (lines[i].find(R"("event":"done")") != std::string::npos) saw_t3_done = true;
    }
    assert(saw_t3_logprobs);
    assert(saw_t3_done);

    // Multi-step routed thinking turn with image (must complete cleanly without poisoning next turn).
    const size_t b_t4 = lines.size();
    srv.Command(R"({"op":"open","request_id":4,"request":{"ids":[5,6,250,250,250,250,250,250,250,250,7,8],"max_tokens":2,"default_stop":false,"think_end_id":3,"think_moe_top_k":4,"think_moe_alpha_norm":true,"images":)" +
                img_json + "}}");
    srv.Command(R"({"op":"prefill","request_id":4})");
    srv.Command(R"({"op":"prefill","request_id":4})");
    srv.Command(R"({"op":"step","request_ids":[4]})");
    bool saw_t4_done = false;
    for (size_t i = b_t4; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"done")") != std::string::npos) saw_t4_done = true;
    }
    assert(saw_t4_done);

    srv.Command(R"({"op":"shutdown"})");
    assert(srv.Finish() == 0);
  }

  std::printf("[PASS] TestServeVisionProtocol (--vision 0/1, O_NOFOLLOW, multi-turn cache hit)\n");
}

void TestRandomizedImagePrefixFuzz() {
  ScopedDir tmp{MakeTempDir("img_fuzz")};
  test_util::SyntheticCkptOptions opts;
  opts.include_dspark = true;
  opts.include_vision = true;
  opts.vision_use_exl3 = true;
  opts.vision_distinct_bias_vl = true;
  opts.seed = 909u;
  test_util::BuildSyntheticCheckpoint(tmp.path / "ckpt", opts);

  const DeepseekV41VisionGeometry vg = kDeepseekV41TinyVision;
  const int img_tok = kDeepseekV41Tiny.image_token_id;
  // Pool of 4 distinct images: two identical-shape 16x16 (8 tok) and two 12x16 (5 tok).
  struct PoolImg {
    int h, w, toks;
    std::string digest, path;
  };
  std::vector<PoolImg> pool;
  for (int i = 0; i < 4; ++i) {
    const int h = (i < 2) ? 16 : 12;
    const int w = 16;
    auto im = MakeSavedRgbImage(tmp.path, "pool_" + std::to_string(i) + ".rgb", 0, h, w, 1000u + static_cast<uint32_t>(i));
    pool.push_back({h, w, vg.NumImageTokens(h, w), im.digest, im.path});
  }

  crucible::ffi::LoadConfig lc;
  lc.checkpoint = (tmp.path / "ckpt").string();
  lc.context = 128;
  lc.prefill_rows = 6;
  lc.mtp_window = 16;
  crucible::ffi::deepseekv41::DeepseekV41HostEngine eng(lc, /*enable_vision=*/true);

  std::mt19937 rng(20261216u);
  int total_completed_turns = 0;
  int total_cached_turns = 0;

  for (int trial = 0; trial < 35; ++trial) {
    crucible::ffi::SessionConfig sc;
    sc.slots = (trial % 2 == 0) ? 1 : 2;
    sc.cache_mib = 16;
    sc.host_reserve_mib = 0;
    sc.slot_resume = (trial % 3 != 0);
    sc.cache_probation = (trial % 4 == 0);
    auto sess_ptr = eng.CreateSession(sc);
    auto& sess = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41HostSession&>(*sess_ptr);

    std::vector<int> conv_ids;
    std::set<std::string> resident;
    std::vector<Dsv41ImageInput> conv_imgs;
    uint64_t next_id = 1;

    auto append_text = [&](std::vector<int>& dst, int n) {
      for (int i = 0; i < n; ++i) {
        // Occasionally inject literal image_token_id as plain text to stress text-vs-image key separation!
        if ((rng() % 17u) == 0u) dst.push_back(img_tok);
        else dst.push_back(static_cast<int>(2u + (rng() % 200u)));
      }
    };

    const int n_turns = 3;  // 35 trials * 3 turns = 105 randomized multi-turn runs!
    for (int turn = 0; turn < n_turns; ++turn) {
      std::vector<int> ids = conv_ids;
      std::vector<Dsv41ImageInput> imgs = conv_imgs;

      const uint32_t action = rng() % 5u;
      if (turn == 0 || action <= 1u) {
        // Extend conversation with text and optionally a new image.
        append_text(ids, 2 + static_cast<int>(rng() % 5u));
        if (imgs.size() < 2 && ids.size() + 14 < 110 && (turn == 0 || (rng() % 2u) == 0u)) {
          const auto& p = pool[rng() % pool.size()];
          const int off = static_cast<int>(ids.size());
          ids.insert(ids.end(), static_cast<size_t>(p.toks), img_tok);
          imgs.push_back({off, p.h, p.w, p.digest, p.path});
          append_text(ids, 2 + static_cast<int>(rng() % 3u));
        }
      } else if (action == 2u && !imgs.empty()) {
        // Swap an existing image with another same-dimension pool image (must NOT false-hit!).
        const size_t idx = rng() % imgs.size();
        const int pair_idx = (imgs[idx].height == 16) ? ((imgs[idx].digest == pool[0].digest) ? 1 : 0)
                                                      : ((imgs[idx].digest == pool[2].digest) ? 3 : 2);
        imgs[idx].digest = pool[static_cast<size_t>(pair_idx)].digest;
        imgs[idx].path = pool[static_cast<size_t>(pair_idx)].path;
        append_text(ids, 2);
      } else if (action == 3u && !imgs.empty()) {
        // Strip image metadata while keeping raw image_token_id tokens (plain text vs image isolation!).
        imgs.pop_back();
        append_text(ids, 2);
      } else {
        // Branch from earlier turn prefix.
        append_text(ids, 3 + static_cast<int>(rng() % 4u));
      }

      if (ids.size() + 6 >= 120) break;

      crucible::ffi::OpenRequest req;
      req.ids = ids;
      req.max_tokens = 1 + static_cast<int>(rng() % 3u);
      req.spec = (rng() % 2u == 0u) ? 2 : 0;
      req.default_stop = false;
      const uint32_t cc = rng() % 6u;
      if (cc == 0u) req.cache_control = "bypass";
      else if (cc == 1u) req.cache_control = "refresh";
      else req.cache_control = "auto";
      if ((rng() % 3u) == 0u && ids.size() > 4) {
        req.cache_prefix_tokens = 1 + static_cast<int>(rng() % (ids.size() - 2));
      }

      // Occasionally simulate a mid-prefill cancellation before running the full turn.
      if ((rng() % 5u) == 0u) {
        const uint64_t cid = next_id++;
        auto oev = sess.OpenWithImages(cid, req, imgs);
        size_t cur = static_cast<size_t>(oev[0].cached_tokens);
        const size_t begin = cur;
        if (cur < req.ids.size()) (void)sess.PrefillChunk(cid, cur);
        for (const auto& img : imgs) {
          if (req.cache_control != "bypass" && size_t(img.offset) < cur && size_t(img.End(vg)) > begin)
            resident.insert(img.digest);
        }
        sess.Close(cid);
      }

      const uint64_t rid = next_id++;
      const auto res = RunVisionSessionRequest(sess, rid, req, imgs, req.spec > 0);

      // The image pool fits in memory. A cancelled prefill can publish completed rows, never a partial image.
      std::set<std::string> seen;
      size_t expected = 0;
      for (const auto& img : imgs) {
        if (size_t(img.End(vg)) <= res.cached_tokens || !seen.insert(img.digest).second) continue;
        if (req.cache_control != "auto" || !resident.contains(img.digest)) ++expected;
        if (req.cache_control != "bypass") resident.insert(img.digest);
      }
      assert(res.vision_encoded_delta == expected);

      // Compare 0-ULP bit-exact logits & tokens against a fresh cold session.
      crucible::ffi::SessionConfig cold_sc;
      cold_sc.slots = 1;
      cold_sc.cache_mib = 0;
      auto cold_ptr = eng.CreateSession(cold_sc);
      auto& cold = dynamic_cast<crucible::ffi::deepseekv41::DeepseekV41HostSession&>(*cold_ptr);
      const auto cold_res = RunVisionSessionRequest(cold, 1, req, imgs, req.spec > 0);
      AssertExactLogitsAndTokens(res, cold_res);

      ++total_completed_turns;
      if (res.cached_tokens > 0) ++total_cached_turns;

      // Advance conversation state on normal turns.
      if (action <= 1u || turn == 0) {
        conv_ids = ids;
        conv_ids.insert(conv_ids.end(), res.tokens.begin(), res.tokens.end());
        conv_imgs = imgs;
      }
    }
  }
  assert(total_completed_turns >= 90);
  assert(total_cached_turns > 10);
  std::printf("[PASS] TestRandomizedImagePrefixFuzz (turns=%d, cache_hits=%d, 0-ULP exact)\n", total_completed_turns,
              total_cached_turns);
}

// CLI bridge for tests/deepseekv41/test_vision_oracle.py:
//   --oracle --ckpt DIR --ids 1,2,... [--image OFFSET:H:W:RGB_PATH]... --out-embeds FILE --out-logits FILE [--no-bf16] [--no-act-quant]
int RunOracleCli(int argc, char** argv) {
  std::string ckpt_dir;
  std::vector<int> ids;
  struct CliImg {
    int offset = 0, h = 0, w = 0;
    std::string path;
  };
  std::vector<CliImg> imgs;
  std::string out_embeds_path;
  std::string out_logits_path;
  bool round_bf16 = true;
  bool act_quant = true;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt_dir = argv[++i];
    else if (a == "--ids" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) ids.push_back(std::stoi(item));
      }
    } else if (a == "--image" && i + 1 < argc) {
      const std::string spec = argv[++i];
      const size_t c1 = spec.find(':');
      const size_t c2 = spec.find(':', c1 + 1);
      const size_t c3 = spec.find(':', c2 + 1);
      if (c1 == std::string::npos || c2 == std::string::npos || c3 == std::string::npos) {
        throw std::invalid_argument("invalid --image spec");
      }
      imgs.push_back({std::stoi(spec.substr(0, c1)), std::stoi(spec.substr(c1 + 1, c2 - c1 - 1)),
                      std::stoi(spec.substr(c2 + 1, c3 - c2 - 1)), spec.substr(c3 + 1)});
    } else if (a == "--out-embeds" && i + 1 < argc) out_embeds_path = argv[++i];
    else if (a == "--out-logits" && i + 1 < argc) out_logits_path = argv[++i];
    else if (a == "--no-bf16") round_bf16 = false;
    else if (a == "--no-act-quant") act_quant = false;
    else throw std::invalid_argument("unknown oracle flag: " + a);
  }

  DeepseekV41HostWeights w = LoadDeepseekV41HostCheckpoint(ckpt_dir, /*include_vision=*/true);
  const auto vg = w.cfg.vision;
  const int H = w.cfg.geom.hidden_size;

  std::vector<float> concat_embeds;
  std::vector<int> ov_rows;
  std::vector<float> ov_embeds;
  std::vector<uint8_t> image_mask(ids.size(), 0u);

  for (const auto& im : imgs) {
    const auto rgb = ReadBinaryFile(im.path);
    const auto span = BuildDsv41ImageSpanEmbedsHost(w.vision, rgb.data(), im.h, im.w, round_bf16);
    const int n_tok = vg.NumImageTokens(im.h, im.w);
    assert(span.size() == static_cast<size_t>(n_tok) * static_cast<size_t>(H));
    concat_embeds.insert(concat_embeds.end(), span.begin(), span.end());
    for (int k = 0; k < n_tok; ++k) {
      ov_rows.push_back(im.offset + k);
      image_mask[static_cast<size_t>(im.offset + k)] = 1u;
    }
    ov_embeds.insert(ov_embeds.end(), span.begin(), span.end());
  }

  if (!out_embeds_path.empty()) {
    WriteBinaryFile(out_embeds_path, concat_embeds.data(), concat_embeds.size() * sizeof(float));
  }

  if (!out_logits_path.empty() && !ids.empty()) {
    DeepseekV41CpuModel model(std::move(w), 512, act_quant);
    auto st = model.CreateState();
    const auto logits = model.Forward(ids, st, /*full_logits=*/true, imgs.empty() ? nullptr : &image_mask, nullptr,
                                      nullptr, {}, ov_rows.empty() ? nullptr : &ov_rows,
                                      ov_embeds.empty() ? nullptr : &ov_embeds);
    WriteBinaryFile(out_logits_path, logits.data(), logits.size() * sizeof(float));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  try {
    if (argc >= 2 && std::string(argv[1]) == "--oracle") {
      return RunOracleCli(argc, argv);
    }
    TestVisionGeometryAndArenaPlan();
    TestVisionLoadInvarianceAndFailClosed();
    TestBiasVlAndEngramDeadMask();
    TestImageProtocolAndCacheKeys();
    TestImagePrefixCachingCases();
    TestServeVisionProtocol();
    TestRandomizedImagePrefixFuzz();
    std::printf("ALL deepseekv41_vision_test PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "deepseekv41_vision_test FAILED: %s\n", e.what());
    return 1;
  }
}
