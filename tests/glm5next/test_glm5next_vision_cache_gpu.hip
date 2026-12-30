// Synthetic gfx1151 GPU parity test for GLM-5.3-Flash (Glm5NextGpuSession) image-aware prefix caching:
//   - Multimodal prefix hit past earlier image (images_encoded == 0, 0-ULP under CRUCIBLE_EXACT=1)
//   - Digest collision invalidation (same geometry/offset/token_count, different pixels -> never false-hits)
//   - Multi-image incremental turn (reuses KV past image A, runs GPU ViT ONLY on new image B)
//   - Host-RAM snapshot restore (slot_checkpoints=0) and reserved slot frontiers (slot_checkpoints=1)
//   - Mid-image boundary clamping, cache_control="bypass", tenant isolation, MTP spec=2, and batch-v1 JSON telemetry
// A follow-up turn resumes from the end of the earlier prompt, or from a whole 64-token page when the prompts branch.
// The prompts end on the prefill grid of 8, so a resumed turn runs the same passes as a cold one (0-ULP in exact mode).
// Links GLM5NEXT_FFI_OBJ + GLM5NEXT_KERNELS_OBJ + crucible_host (zero duplicate HSACO kernels).
#include "../../engine/gfx1151/runtime_memory_policy.h"
#include "gpu_session_fixture.h"

namespace {

Glm5NextImageInput WriteImage(const fs::path& dir, const std::string& name, int offset, int h, int w, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> rgb(static_cast<size_t>(h) * static_cast<size_t>(w) * 3u);
  for (auto& b : rgb) b = static_cast<uint8_t>(rng() & 0xFFu);
  const fs::path p = dir / name;
  std::ofstream out(p, std::ios::binary);
  out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  out.flush();
  CHECK(out.good());
  return Glm5NextImageInput{offset, h, w, Glm5NextImageDigest(h, w, rgb.data(), rgb.size()), p.string()};
}

void RunSessionSuite(EngineBackend& eng, const fs::path& tmp, bool slot_checkpoints) {
  constexpr int kImgTok = 125;
  // 16x16 with unit=8 -> 4 tokens; 8x16 -> 2 tokens; 16x32 -> 8 tokens.
  const auto imgA = WriteImage(tmp, "gpu_imgA.rgb", 2, 16, 16, 1001u);
  const auto imgB = WriteImage(tmp, "gpu_imgB.rgb", 2, 16, 16, 2002u);  // identical shape, different pixels
  const auto imgC = WriteImage(tmp, "gpu_imgC.rgb", 18, 8, 16, 3003u);  // 2 tokens at [18, 20)
  const auto imgW = WriteImage(tmp, "gpu_imgW.rgb", 124, 16, 32, 4004u);  // 8 tokens at [124, 132) across the page end 128
  const auto imgX = WriteImage(tmp, "gpu_imgX.rgb", 124, 16, 32, 5005u);  // identical shape, different pixels

  auto run_cold = [&](const OpenRequest& req, const std::vector<Glm5NextImageInput>& imgs) {
    SessionConfig cold_sc;
    cold_sc.slots = 1;
    cold_sc.cache_mib = 0;
    cold_sc.slot_checkpoints = false;
    auto s = eng.CreateSession(cold_sc);
    return RunGpuTurn(eng, dynamic_cast<Glm5NextSessionBase&>(*s), 1, req, imgs);
  };

  SessionConfig sc;
  sc.slots = 2;
  sc.cache_mib = 32;
  sc.host_reserve_mib = 0;
  sc.cache_probation = false;
  sc.slot_checkpoints = slot_checkpoints;
  auto s = eng.CreateSession(sc);
  auto& sess = dynamic_cast<Glm5NextSessionBase&>(*s);

  // A cached prompt can end off the pass grid. Preserve the original image forward widths on extension.
  OpenRequest short_turn;
  short_turn.tenant[0] = 0x33;
  short_turn.ids = {5, 6, kImgTok, kImgTok, kImgTok, kImgTok, 7, 8, 9};
  short_turn.max_tokens = 1;
  short_turn.temperature = 0.8;  // Sampling publishes a host row, not a pointer to the device workspace.
  RunGpuTurn(eng, sess, 15, short_turn, {imgA});
  CHECK(eng.LogitRows() == 1);
  auto extension = short_turn;
  extension.ids.resize(32, 10);
  CHECK(sess.OpenWithImages(16, extension, {imgA}).at(0).cached_tokens == 9);
  std::optional<size_t> resumed;
  for (const size_t end : {16, 24, 32}) {
    const auto events = sess.PrefillChunk(16, extension.ids.size(), resumed);
    CHECK(resumed == end && events.empty() == (end < extension.ids.size()));
    CHECK(eng.LogitRows() == (end < extension.ids.size() ? 0 : 1));
  }

  // The text before the image changes. Neither KV nor a prefix checkpoint can supply this result.
  {
    auto req = short_turn;
    req.ids.front() = 27;
    const auto hit = RunGpuTurn(eng, sess, 31, req, {imgA});
    CHECK(hit.opened_cached == 0 && hit.images_encoded == 0);
    AssertGpuParity(hit, run_cold(req, {imgA}), "image_after_prefix_change");
  }

  // 1. Follow-up turn reuse past image A (images_encoded == 0, 0-ULP under CRUCIBLE_EXACT=1).
  OpenRequest r1;
  r1.ids = {5, 6, kImgTok, kImgTok, kImgTok, kImgTok, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};  // len=16
  r1.max_tokens = 3;
  r1.default_stop = false;
  const auto t1 = RunGpuTurn(eng, sess, 1, r1, {imgA});
  CHECK(t1.opened_cached == 0 && t1.images_encoded == 1);
  AssertGpuParity(t1, run_cold(r1, {imgA}), "turn1_imgA");

  OpenRequest r2 = r1;
  r2.ids.insert(r2.ids.end(), {17, 18, 19, 20, 21, 22, 23, 24});  // len=24
  const auto t2 = RunGpuTurn(eng, sess, 2, r2, {imgA});
  CHECK(t2.opened_cached == 16 && t2.done_cached == 16 && t2.images_encoded == 0);
  AssertGpuParity(t2, run_cold(r2, {imgA}), "turn2_hit_past_imgA");

  if (slot_checkpoints) {
    OpenRequest r2_retry = r2;
    r2_retry.temperature = 0.8;
    r2_retry.top_k = 4;
    r2_retry.seed = 12345u;
    const auto t2_retry = RunGpuTurn(eng, sess, 3, r2_retry, {imgA});
    // The last prompt token must run for its logits, so the checkpoint at 24 cannot serve the same prompt.
    CHECK(t2_retry.opened_cached == 16 && t2_retry.done_cached == 16 && t2_retry.images_encoded == 0);
    AssertGpuParity(t2_retry, run_cold(r2_retry, {imgA}), "turn2_retry");
  }

  // 2. Digest collision invalidation (same geometry/offset/token_count, different pixels).
  const auto t3 = RunGpuTurn(eng, sess, 4, r2, {imgB});
  CHECK(t3.opened_cached == 0 && t3.done_cached == 0 && t3.images_encoded == 1);
  AssertGpuParity(t3, run_cold(r2, {imgB}), "turn3_imgB_no_false_hit");
  CHECK(t3.prefill_logits != t2.prefill_logits);

  // Plain-text prompt with raw image_token_id never false-hits cached image entry.
  const auto t_plain = RunGpuTurn(eng, sess, 5, r2, {});
  CHECK(t_plain.opened_cached == 0 && t_plain.images_encoded == 0);
  AssertGpuParity(t_plain, run_cold(r2, {}), "plain_text_no_false_hit");

  // 3. Multi-image incremental turn: Turn 1 has imgA; Turn 2 adds imgC -> ViT runs ONLY on imgC!
  OpenRequest rm1 = r1;
  rm1.tenant[0] = 0x55;
  const auto m1 = RunGpuTurn(eng, sess, 6, rm1, {imgA});
  CHECK(m1.opened_cached == 0 && m1.images_encoded == 1);

  OpenRequest rm2 = rm1;
  rm2.ids = {5, 6, kImgTok, kImgTok, kImgTok, kImgTok, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
             17, 18, kImgTok, kImgTok, 21, 22, 23, 24};  // imgC at [18, 20), len=24
  const auto m2 = RunGpuTurn(eng, sess, 7, rm2, {imgA, imgC});
  CHECK(m2.opened_cached == 16 && m2.done_cached == 16 && m2.images_encoded == 1);
  AssertGpuParity(m2, run_cold(rm2, {imgA, imgC}), "multi_img_partial_encode");

  OpenRequest rm3 = rm2;
  rm3.ids.insert(rm3.ids.end(), {25, 26, 27, 28, 29, 30});  // len=30 -> hits 24 past BOTH images!
  const auto m3 = RunGpuTurn(eng, sess, 8, rm3, {imgA, imgC});
  CHECK(m3.opened_cached == 24 && m3.done_cached == 24 && m3.images_encoded == 0);
  AssertGpuParity(m3, run_cold(rm3, {imgA, imgC}), "multi_img_hit_past_both");

  // 4. Mid-image boundary clamping + bypass + tenant + MTP spec=2.
  OpenRequest rb1;
  rb1.tenant[0] = 0x77;
  for (int i = 0; i < 136; ++i) rb1.ids.push_back(i >= 124 && i < 132 ? kImgTok : 3 + i * 7 % 100);  // imgW at [124, 132)
  rb1.max_tokens = 3;
  rb1.spec = 2;
  rb1.default_stop = false;
  // Cancel halfway through the image, while the request still owns the second half of the embedding.
  auto cancel = rb1;
  cancel.cache_control = "bypass";
  sess.OpenWithImages(14, cancel, {imgW});
  std::optional<size_t> cursor;
  for (size_t end = 8; end <= 128; end += 8) {
    CHECK(sess.PrefillChunk(14, cancel.ids.size(), cursor).empty());
    CHECK(cursor == end);
  }
  sess.Close(14);
  CHECK(!sess.Poisoned());
  const auto b1 = RunGpuTurn(eng, sess, 9, rb1, {imgW});
  CHECK(b1.opened_cached == 0 && b1.images_encoded == 1);
  AssertGpuParity(b1, run_cold(rb1, {imgW}), "mid_img_turn1");

  // Another image at 124: the page end 128 is inside the image, so the hit is 120, the last row of the prefill grid
  // before it (never 128!). Exact mode has a checkpoint at the prompt end only.
  const uint64_t clamped = crucible::NumericsExact() ? 0 : 120;
  const auto b2 = RunGpuTurn(eng, sess, 10, rb1, {imgX});
  CHECK(b2.opened_cached == clamped && b2.done_cached == clamped && b2.images_encoded == 1);
  AssertGpuParity(b2, run_cold(rb1, {imgX}), "mid_img_turn2_clamped_120");
  CHECK(b2.prefill_logits != b1.prefill_logits);

  OpenRequest rb3 = rb1;
  rb3.ids.insert(rb3.ids.end(), {17, 18, 19, 20, 21, 22, 23, 24});  // len=144 -> hits 136 (past imgW!), 0 images encoded!
  const auto b3 = RunGpuTurn(eng, sess, 11, rb3, {imgW});
  CHECK(b3.opened_cached == 136 && b3.done_cached == 136 && b3.images_encoded == 0);
  AssertGpuParity(b3, run_cold(rb3, {imgW}), "mid_img_turn3_past_136");

  OpenRequest rb_byp = rb3;
  rb_byp.cache_control = "bypass";
  const auto bb = RunGpuTurn(eng, sess, 12, rb_byp, {imgW});
  CHECK(bb.opened_cached == 0 && bb.images_encoded == 1);
  AssertGpuParity(bb, run_cold(rb_byp, {imgW}), "bypass_imgW");

  OpenRequest rb_other = rb3;
  rb_other.tenant[0] = 0x88;
  const auto bo = RunGpuTurn(eng, sess, 13, rb_other, {imgW});
  CHECK(bo.opened_cached == 0 && bo.images_encoded == 1);
  AssertGpuParity(bo, run_cold(rb_other, {imgW}), "tenant_isolation");

  // Each prompt starts with a new text prefix. A fresh session supplies the independent cold logits.
  for (int i = 0; i < 25; ++i) {
    const auto image = WriteImage(tmp, "varied.rgb", 2, 16, 16, 5000u + 25u * slot_checkpoints + i);
    auto req = short_turn;
    req.tenant[0] = 0xe3;
    req.ids.front() = 30 + i;
    const auto first = RunGpuTurn(eng, sess, 100 + 2 * i, req, {image});
    CHECK(!first.opened_cached && first.images_encoded == 1);
    req.ids.front() += 40;
    const auto hit = RunGpuTurn(eng, sess, 101 + 2 * i, req, {image});
    CHECK(!hit.opened_cached && !hit.images_encoded);
    AssertGpuParity(hit, run_cold(req, {image}), "varied_image");
  }
  std::printf("[PASS] GPU Glm5NextGpuSession suite (slot_checkpoints=%d exact=%d)\n",
              slot_checkpoints ? 1 : 0, crucible::NumericsExact() ? 1 : 0);
}

void RunServeTelemetrySmoke(const fs::path& ckpt_dir, const fs::path& tmp) {
  const auto imgA = WriteImage(tmp, "srv_imgA.rgb", 2, 16, 16, 9001u);
  const auto imgB = WriteImage(tmp, "srv_imgB.rgb", 2, 16, 16, 9002u);
  auto img_json = [](const Glm5NextImageInput& im) {
    return std::string(R"([{"offset":)") + std::to_string(im.offset) + R"(,"height":)" + std::to_string(im.height) +
           R"(,"width":)" + std::to_string(im.width) + R"(,"digest":")" + im.digest + R"(","path":")" + im.path +
           R"("}])";
  };

  std::vector<std::string> lines;
  ServeConfig sc{ckpt_dir.string(),
                 {"--ctx", "64", "--streams", "1", "--prefill", "8", "--vision", "1",
                  "--conversation-cache-mib", "32", "--host-reserve-mib", "1024", "--cache-probation", "0"}};
  auto srv = StartServeBackend(sc, [&](std::string_view l) { lines.emplace_back(l); });

  // Turn 1 caches at 16; Turn 2 hits 16 on OPENED and DONE; Turn 3 swaps imgB and gets cached_tokens:0.
  srv->Command(
      R"({"op":"open","request_id":1,"request":{"ids":[5,6,125,125,125,125,7,8,9,10,11,12,13,14,15,16],"max_tokens":1,"stop_ids":[],"images":)" +
      img_json(imgA) + "}}");
  for (const int pos : {8, 16}) {
    srv->Command(R"({"op":"prefill","request_id":1})");
    CHECK(lines.back().find(R"("cursor":)" + std::to_string(pos)) != std::string::npos);
  }

  const size_t b2 = lines.size();
  srv->Command(
      R"({"op":"open","request_id":2,"request":{"ids":[5,6,125,125,125,125,7,8,9,10,11,12,13,14,15,16,17,18,19,20],"max_tokens":1,"stop_ids":[],"images":)" +
      img_json(imgA) + "}}");
  srv->Command(R"({"op":"prefill","request_id":2})");
  bool saw_open_16 = false, saw_done_16 = false;
  for (size_t i = b2; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":16)") != std::string::npos) {
      saw_open_16 = true;
    }
    if (lines[i].find(R"("event":"done")") != std::string::npos &&
        lines[i].find(R"("cache_hit":true,"cached_tokens":16,"prefill_tokens":4)") != std::string::npos) {
      saw_done_16 = true;
    }
  }
  CHECK(saw_open_16 && saw_done_16);

  const size_t b3 = lines.size();
  srv->Command(
      R"({"op":"open","request_id":3,"request":{"ids":[5,6,125,125,125,125,7,8,9,10,11,12,13,14,15,16,17,18,19,20],"max_tokens":1,"stop_ids":[],"images":)" +
      img_json(imgB) + "}}");
  for (const int pos : {8, 16, 20}) {
    srv->Command(R"({"op":"prefill","request_id":3})");
    CHECK(lines.back().find(R"("cursor":)" + std::to_string(pos)) != std::string::npos);
  }
  bool saw_open_0 = false;
  for (size_t i = b3; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":0)") != std::string::npos) {
      saw_open_0 = true;
    }
  }
  CHECK(saw_open_0);

  srv->Command(R"({"op":"shutdown"})");
  CHECK(srv->Finish() == 0);
  std::printf("[PASS] GPU Glm5NextHostServe batch-v1 multimodal cache telemetry\n");
}

}  // namespace

int main() {
  try {
    // hipGetDeviceCount can start worker threads. After that, the loader must not change the environment.
    if (!crucible::SetRuntimeMemoryDefaults()) throw std::runtime_error("cannot set the HIP host allocation policy");
    int dev_count = 0;
    const hipError_t err = hipGetDeviceCount(&dev_count);
    if (err != hipSuccess || dev_count <= 0) {
      std::fprintf(stderr, "test_glm5next_vision_cache_gpu: no HIP GPU visible (%s)\n", hipGetErrorString(err));
      return 2;
    }

    ScopedDir tmp(fs::temp_directory_path() / ("crucible_glm5next_vis_cache_gpu_" + std::to_string(::getpid())));
    const fs::path ckpt_dir = tmp.path / "ckpt";
    WriteSyntheticExl3Checkpoint(ckpt_dir, {.max_positions = 192});

    LoadConfig lc;
    lc.checkpoint = ckpt_dir.string();
    lc.context = 192;
    lc.prefill_rows = 8;
    lc.mtp_window = 16;
    auto eng = LoadEngineBackend(lc);

    RunSessionSuite(*eng, tmp.path, /*slot_checkpoints=*/false);
    RunSessionSuite(*eng, tmp.path, /*slot_checkpoints=*/true);
    RunServeTelemetrySmoke(ckpt_dir, tmp.path);

    if (g_failures != 0) {
      std::fprintf(stderr, "test_glm5next_vision_cache_gpu: %d failures\n", g_failures);
      return 1;
    }
    std::printf("ALL test_glm5next_vision_cache_gpu PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_glm5next_vision_cache_gpu FAILED: %s\n", e.what());
    return 1;
  }
}
