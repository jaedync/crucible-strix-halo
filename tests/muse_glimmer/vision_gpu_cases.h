// SPDX-License-Identifier: Apache-2.0
// Included by the parity executable so these cases share the synthetic pack and ABI harness.
#pragma once

// Exercise the production 96-channel head and the short window at the right edge without a 30B pack.
static void TestVisionHeads(hipStream_t stream) {
  const auto& v = kMuseVision;
  const VisionGrid grid(56, 476);
  const auto order = VisionWindows(grid, v);
  const int n = grid.patches, d = v.hidden;
  std::vector<float> q(n * d), k(q.size()), values(q.size()), gpu(q.size());
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = float(int((i * 47) % 101) - 50) / 32.0f;
    k[i] = float(int((i * 13) % 251) - 125) / 64.0f;
    values[i] = float(int((i * 89) % 167) - 83) / 48.0f;
  }
  const size_t bytes = q.size() * sizeof(float);
  DeviceArena arena(4 * bytes + Align256(order.size() * sizeof(VisionPatch)) + Align256(d * sizeof(float)));
  auto* dq = arena.UploadVector(q);
  auto* dk = arena.UploadVector(k);
  auto* dv = arena.UploadVector(values);
  auto* map = arena.UploadVector(order);
  auto* bias = arena.UploadVector(std::vector<float>(d));
  auto* dst = reinterpret_cast<float*>(arena.AllocBytes(bytes));
  VisionQkvKernel<<<n, 256, 0, stream>>>(dq, dk, dv, bias, bias, bias, map, grid.cols, d, v.HeadDim());
  HIP_OK(hipGetLastError());
  cpu_ops::VisionRotate(q, v, grid, order);
  cpu_ops::VisionRotate(k, v, grid, order);
  for (bool full : {false, true}) {
    VisionAttentionKernel<3><<<n * v.q_heads / 4, 128, 0, stream>>>(dq, dk, dv, map, n, v.q_heads, full, dst);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpyAsync(gpu.data(), dst, bytes, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const auto cpu = cpu_ops::VisionAttention(v, order, full, q, k, values);
    CHECK(std::ranges::all_of(gpu, [](float value) { return std::isfinite(value); }));
    const float error = MaxAbsDiff(cpu, gpu);
    std::printf("[vision] dim=96 full=%d max_abs=%.8g\n", full, error);
    CHECK(error < 1e-5f);
  }
}

// The arbitrary scale of a synthetic lm_head can make relative logit error misleading.
// Use the engine's 0.0005 KL budget on each row, not just an average over the prompt.
static double WorstVisionKl(const std::vector<float>& ref, const std::vector<float>& gpu, int vocab) {
  double worst = 0;
  for (size_t row = 0; row < ref.size(); row += vocab) {
    double z = 0, zg = 0, sum = 0;
    for (int j = 0; j < vocab; ++j) {
      const double a = ref[row + j], b = gpu[row + j];
      // Both logit vectors have already passed through the target softcap.
      z += std::exp(a);
      zg += std::exp(b);
      sum += std::exp(a) * (a - b);
    }
    const double kl = sum / z + std::log(zg / z);
    if (!std::isfinite(kl)) return INFINITY;
    worst = std::max(kl, worst);
  }
  return worst;
}

static void TestVisionGpu(const fs::path& root, bool quant, hipStream_t stream) {
  const auto path = root / (quant ? "eye_quant" : "eye_dense");
  WriteTinyTarget(path, quant, true);
  st::Checkpoint ck(path.string());
  const auto& g = kMuseGlimmerTiny;
  const auto v = ParseVisionConfig(ReadConfigFileBounded((path / "config.json").string()), g);
  auto cpu = LoadVisionWeights(ck, v);
  auto gpu = UploadVisionCheckpoint(ck, v);
  VisionWorkspace scratch(v, g.max_context);
  auto hw = LoadHostModelWeights(ck, g);
  auto dw = UploadMuseCheckpoint(ck, g);
  MuseDeviceWorkspace ws(g, 64, 64, dw.lm_head.out_dim);
  ws.vision = &v;
  // Generated placeholders have no image features. Only the target maps these IDs to zero.
  auto decode = [&](std::vector<int> ids) {
    MuseDeviceState state(g, 64, KvFormat::kF32);
    return ForwardTokensGpu(dw, ids, state, ws, false, stream, ForwardLogitsMode::kAllRows);
  };
  CHECK(decode({v.image_id, v.video_id}) == decode({0, 0}));
  for (bool exact : {true, false}) {
    std::vector<int> prompt{1};
    std::vector<std::vector<float>> encoded_cpu, encoded_gpu;
    std::vector<VisionSpan> cs, gs;
    for (auto [h, w] : {std::pair{28, 28}, {56, 84}, {84, 56}, {140, 140}}) {
      auto pixels = vision_fixture::Pixels(h, w, 77);
      auto& ref = encoded_cpu.emplace_back(EncodeVisionCpu(cpu, h, w, pixels));
      auto& actual = encoded_gpu.emplace_back(EncodeVisionGpu(*gpu, scratch, ws, h, w, pixels, stream, exact));
      CHECK(ref.size() == size_t(VisionGrid(h, w).tokens) * g.hidden);
      CHECK(actual.size() == ref.size());
      CHECK(std::ranges::all_of(actual, [](float x) { return std::isfinite(x); }));
      const float diff = MaxAbsDiff(ref, actual);
      std::printf("[vision] quant=%d exact=%d %dx%d max_abs=%.7g\n", quant, exact, h, w, diff);
      CHECK(diff < (quant ? 2e-3f : (exact ? 1e-5f : 0.02f)));
      cs.push_back({prompt.size(), ref});
      gs.push_back({prompt.size(), actual});
      prompt.insert(prompt.end(), VisionGrid(h, w).tokens, v.image_id);
      prompt.push_back(12);
      if (cs.size() != 1 && cs.size() != 4) continue;
      MuseGlimmerCpuState cpu_state(g, 64);
      MuseDeviceState gpu_state(g, 64, KvFormat::kF32);
      auto logits = ForwardTokensCpu(hw, prompt, cpu_state, true, false, nullptr, nullptr, cs);
      auto result = ForwardTokensGpu(dw, prompt, gpu_state, ws, false, stream, ForwardLogitsMode::kAllRows,
                                     nullptr, {}, nullptr, exact, nullptr, gs);
      // Separate the target's own reduction error from the error propagated by the encoder.
      // This matters for EXL3: a small activation change can cross an FP16 rounding boundary.
      MuseGlimmerCpuState same_state(g, 64);
      const auto same = ForwardTokensCpu(hw, prompt, same_state, true, false, nullptr, nullptr, gs);
      CHECK(result.size() == logits.size() && same.size() == result.size());
      CHECK(std::ranges::all_of(result, [](float x) { return std::isfinite(x); }));
      const float splice = MaxAbsDiff(same, result), delta = MaxAbsDiff(logits, result);
      float last = 0;
      double squares = 0, norm = 0;
      for (size_t j = 0; j < logits.size(); ++j) {
        const float err = std::abs(logits[j] - result[j]);
        squares += double(err) * err;
        norm += double(logits[j]) * logits[j];
        if (j + g.vocab >= logits.size()) last = std::max(last, err);
      }
      const double relative = std::sqrt(squares / norm);
      std::printf("[vision] %zu images splice=%.7g end_to_end=%.7g last=%.7g relative=%.7g\n",
                  cs.size(), splice, delta, last, relative);
      const double kl = WorstVisionKl(logits, result, g.vocab);
      std::printf("[vision] max per-row KL=%.8g\n", kl);
      CHECK(kl < (exact || quant ? 5e-6 : 5e-4));
      CHECK(splice < (exact || quant ? 2e-3f : 0.04f));
      CHECK(last < (exact || quant ? 2e-3f : 0.04f));
      CHECK(delta < (exact || quant ? 0.005f : 0.08f));
      if (exact && !quant) CHECK(relative < 1e-5);
    }
  }
}

static void RunImageServe(const crucible_plugin_v1_t& vt, const std::string& target, const std::string& draft) {
  setenv("CRUCIBLE_EXACT", "1", 1);
  const auto a = WriteImage(target, 1), b = WriteImage(target, 103);
  const std::vector<const char*> args{"--streams", "1", "--ctx", "64", "--vision", "1", "--prefill", "3", "--cache-mib", "64",
                                      "--dflash", draft.c_str()};
  crucible_serve_cfg_t cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.checkpoint = target.c_str();
  cfg.args = args.data();
  cfg.n_args = args.size();
  crucible_serve_t* srv = nullptr;
  int32_t status = -1;
  std::vector<std::string> lines;
  CHECK(vt.serve_start(&cfg, PluginLineSink, &lines, &srv, &status) == CRUCIBLE_OK);
  if (!srv) return;
  CHECK(!lines.empty() && lines.front().find(R"("has_vision":true)") != std::string::npos);
  auto send = [&](const std::string& cmd) { CHECK(vt.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK); };
  auto run = [&](int id, const std::string& image, int cached, int count, bool spec, bool bypass = false) {
    const auto key = std::to_string(id);
    const size_t start = lines.size();
    send(R"({"op":"open","request_id":)" + key + R"(,"request":{"ids":[1,248,248,248,248,248,248,12],"images":[)" +
         image + R"(],"temperature":0,"stop_ids":[],"spec":)" + (spec ? "4" : "0") +
         R"(,"max_tokens":)" + std::to_string(count) + (bypass ? R"(,"cache_control":"bypass"}})" : "}}"));
    const int hit = FindCachedTokensLine(lines, start);
    CHECK(hit == cached);
    if (hit >= 0) {
      for (int i = hit; i < 8; i += 3) send(R"({"op":"prefill","request_id":)" + key + "}");
      for (int i = 0; i < count && !SawDoneFor(lines, start, id); ++i) {
        if (spec) send(R"({"op":"spec_step","request_id":)" + key + "}");
        else send(R"({"op":"step","request_ids":[)" + key + "]}");
      }
      CHECK(SawDoneFor(lines, start, id));
      if (spec && count > 1) {
        int steps = 0;
        for (size_t j = start; j < lines.size(); ++j) {
          if (ParseJsonIntField(lines[j], "\"spec_steps\":", steps)) break;
        }
        CHECK(steps > 0);
      }
    }
    return CollectEventTokensFor(lines, start, id);
  };
  auto forged = a;
  const size_t first = forged.find(R"("digest":")") + 10;
  forged[first] = forged[first] == 'a' ? 'b' : 'a';
  CHECK(run(1, forged, -1, 1, false).empty());
  const auto first_a = run(2, a, 0, 1, true);
  CHECK(first_a.size() == 1);
  CHECK(run(3, b, 0, 1, true).size() == 1);
  CHECK(run(4, a, 7, 1, true) == first_a);
  CHECK(run(5, forged, -1, 1, true).empty());
  const auto greedy = run(6, a, 7, 5, false);
  const auto assisted = run(7, b, 7, 5, true);
  CHECK(greedy.size() == 5 && assisted.size() == 5);
  CHECK(run(8, b, 0, 5, false, true) == assisted);
  send(R"({"op":"shutdown"})");
  CHECK(vt.serve_stop(srv, &status) == CRUCIBLE_OK);
  CHECK(status == 0);
}
