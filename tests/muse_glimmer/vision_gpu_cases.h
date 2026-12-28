// SPDX-License-Identifier: Apache-2.0
// Included by the parity executable so these cases share the synthetic pack and ABI harness.
#pragma once

// The patch tile changes reuse, not the order of the FP32 dot products or the wave reduction.
static void TestVisionPatchLinear(hipStream_t stream) {
  constexpr int n = 20, d = 128, width = VisionGeometry::patch_dim;
  std::vector<float> x(n * width), w(d * width), expected(n * d), actual(n * d);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i * 17 % 233) - 116) / 117.f;
  for (size_t i = 0; i < w.size(); ++i) w[i] = float(int(i * 31 % 307) - 153) / 251.f;
  const size_t bytes = actual.size() * sizeof(float);
  DeviceArena arena(Align256(x.size() * sizeof(float)) + Align256(w.size() * sizeof(float)) + bytes);
  auto *dx = arena.UploadVector(x), *dw = arena.UploadVector(w);
  auto* out = reinterpret_cast<float*>(arena.AllocBytes(bytes));
  MuseDenseF32LinearKernel<false><<<dim3(d / 8, n), 256, 0, stream>>>(dx, n, dw, d, width, out, d);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpyAsync(expected.data(), out, bytes, hipMemcpyDeviceToHost, stream));
  HIP_OK(hipMemsetAsync(out, 0xff, bytes, stream));
  VisionPatchLinearKernel<<<dim3(d / 32, (n + 7) / 8), 256, 0, stream>>>(dx, dw, n, d, out);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpyAsync(actual.data(), out, bytes, hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  CHECK(actual == expected);
}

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
  const size_t scratch = vision::PackedBytes(n, v.q_heads) + v.q_heads * sizeof(int);
  DeviceArena arena(4 * bytes + Align256(order.size() * sizeof(VisionPatch)) + Align256(d * sizeof(float)) +
                    Align256(scratch));
  auto* spare = arena.AllocBytes(scratch);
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
    const auto cpu = cpu_ops::VisionAttention(v, order, full, q, k, values);
    auto run = [&](bool exact, size_t cap) {
      HIP_OK(hipMemsetAsync(dst, 0xff, bytes, stream));
      vision::LaunchAttention(dq, dk, dv, map, n, v.q_heads, full, spare, cap, dst, exact, stream);
      HIP_OK(hipMemcpyAsync(gpu.data(), dst, bytes, hipMemcpyDeviceToHost, stream));
      HIP_OK(hipStreamSynchronize(stream));
      CHECK(std::ranges::all_of(gpu, [](float x) { return std::isfinite(x); }));
      return gpu;
    };
    const auto fp32 = run(true, scratch);
    CHECK(MaxAbsDiff(cpu, fp32) < 1e-5f);
    CHECK(run(false, scratch - 1) == fp32);
    const auto fast = run(false, scratch);
    CHECK((fast == fp32) == crucible::NumericsExact());
    double diff = 0, norm = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
      diff += std::pow(double(cpu[i]) - fast[i], 2);
      norm += double(cpu[i]) * cpu[i];
    }
    std::printf("[vision] dim=96 full=%d relative=%.8g fp32_max_abs=%.8g\n", full, std::sqrt(diff / norm),
                MaxAbsDiff(cpu, fp32));
    CHECK(std::sqrt(diff / norm) < 0.001);
  }
}

// Each of Q, K and V can independently overflow FP16. Only the affected heads must use FP32.
static void TestVisionWideHeads(hipStream_t stream) {
  constexpr int heads = 4, dim = vision::kDim, width = heads * dim;
  const VisionGrid grid(28, 1820);  // Four windows of 64 keys, then four keys in a partial tile.
  const auto order = VisionWindows(grid, kMuseVision);
  const int n = grid.patches;
  std::vector<float> x(n * width), exact(x.size()), actual(x.size());
  for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 19) % 101) - 50) / 51.f;
  const size_t bytes = x.size() * sizeof(float);
  const size_t cap = vision::PackedBytes(n, heads) + heads * sizeof(int);
  DeviceArena arena(4 * bytes + Align256(cap) + Align256(order.size() * sizeof(VisionPatch)));
  auto *q = arena.UploadVector(x), *k = arena.UploadVector(x), *v = arena.UploadVector(x);
  auto* dst = reinterpret_cast<float*>(arena.AllocBytes(bytes));
  auto* map = arena.UploadVector(order);
  auto* spare = arena.AllocBytes(cap);
  const float wide = -70000.f;
  for (int h = 0; h < 3; ++h) {
    float* p = h == 0 ? q : h == 1 ? k : v;
    HIP_OK(hipMemcpyAsync(p + x.size() - width + h * dim, &wide, sizeof(float), hipMemcpyHostToDevice, stream));
  }
  for (bool full : {true, false}) {
    for (bool force : {true, false}) {
      HIP_OK(hipMemsetAsync(dst, 0xff, bytes, stream));
      vision::LaunchAttention(q, k, v, map, n, heads, full, spare, cap, dst, force, stream);
      HIP_OK(hipMemcpyAsync((force ? exact : actual).data(), dst, bytes, hipMemcpyDeviceToHost, stream));
    }
    HIP_OK(hipStreamSynchronize(stream));
    CHECK(std::ranges::all_of(actual, [](float a) { return std::isfinite(a); }));
    bool same = true;
    float max_error = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      if (i % width < 3 * dim) same &= actual[i] == exact[i];
      else max_error = std::max(max_error, std::abs(actual[i] - exact[i]));
    }
    CHECK(same);
    CHECK(max_error < 0.001f);
    CHECK((max_error == 0) == crucible::NumericsExact());
  }
  // A leading tile of invalid scores is visible, not padding. The encoder must reject its output.
  HIP_OK(hipMemsetAsync(k, 0xff, 32 * width * sizeof(float), stream));
  HIP_OK(hipMemsetAsync(dst, 0, bytes, stream));
  vision::LaunchAttention(q, k, v, map, n, heads, true, spare, cap, dst, false, stream);
  HIP_OK(hipMemcpyAsync(actual.data(), dst, bytes, hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  CHECK(std::ranges::all_of(actual, [](float a) { return std::isnan(a); }));
}

// The two groups differ by one in the raw dot product. Scaling before peak subtraction loses precision.
static void TestVisionScoreOffset(hipStream_t stream) {
  constexpr int n = 8, dim = vision::kDim;
  std::vector<float> q(n * dim), k(q.size()), v(q.size()), y(q.size());
  for (int t = 0; t < n; ++t) {
    q[t * dim] = k[t * dim] = 1024.f;
    q[t * dim + 1] = 1.f;
    k[t * dim + 1] = t < n / 2 ? 1.f : 0.f;
    std::fill_n(v.data() + t * dim, dim, t < n / 2 ? 1.f : -1.f);
  }
  const size_t bytes = q.size() * sizeof(float), cap = vision::PackedBytes(n, 1) + sizeof(int);
  DeviceArena arena(4 * bytes + Align256(cap));
  auto *dq = arena.UploadVector(q), *dk = arena.UploadVector(k), *dv = arena.UploadVector(v);
  auto* dst = reinterpret_cast<float*>(arena.AllocBytes(bytes));
  auto* spare = arena.AllocBytes(cap);
  const float expected = std::tanh(0.5f / std::sqrt(float(dim)));
  for (bool force : {true, false}) {
    vision::LaunchAttention(dq, dk, dv, nullptr, n, 1, true, spare, cap, dst, force, stream);
    HIP_OK(hipMemcpyAsync(y.data(), dst, bytes, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    const float tolerance = force || crucible::NumericsExact() ? 1e-6f : 3e-4f;
    CHECK(std::ranges::all_of(y, [&](float a) { return std::abs(a - expected) < tolerance; }));
  }
}

// An analytic mean checks every row at the image limit without a quadratic CPU reference.
static void TestVisionMaxGrid(hipStream_t stream) {
  const VisionGrid grid(1792, 1792);
  const auto order = VisionWindows(grid, kMuseVision);
  const int n = grid.patches, dim = vision::kDim;
  std::vector<float> x(n * dim);
  const size_t bytes = x.size() * sizeof(float), cap = vision::PackedBytes(n, 1) + sizeof(int);
  DeviceArena arena(3 * bytes + Align256(cap) + Align256(order.size() * sizeof(VisionPatch)));
  auto* q = arena.UploadVector(x);
  auto* map = arena.UploadVector(order);
  auto* spare = arena.AllocBytes(cap);
  auto* dst = reinterpret_cast<float*>(arena.AllocBytes(bytes));
  // Opposite signs cancel. Each window retains a distinct offset.
  for (int t = 0; t < n; ++t) std::fill_n(x.data() + t * dim, dim, float(t / 1024 + (t % 2 ? 512 : -512)));
  auto* v = arena.UploadVector(x);
  for (bool full : {true, false}) {
    HIP_OK(hipMemsetAsync(dst, 0xff, bytes, stream));
    vision::LaunchAttention(q, q, v, map, n, 1, full, spare, cap, dst, false, stream);
    HIP_OK(hipMemcpyAsync(x.data(), dst, bytes, hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    // WMMA rounds partial sums of opposite signs. Use an absolute bound, including at zero.
    float error = 0;
    CHECK(std::ranges::all_of(x, [](float a) { return std::isfinite(a); }));
    for (size_t i = 0; i < x.size(); ++i) {
      const float mean = full ? 7.5f : float(i / dim / 1024);
      error = std::max(error, std::abs(x[i] - mean));
    }
    std::printf("[vision] patches=%d full=%d cancellation_max_abs=%.8g\n", n, full, error);
    CHECK(error <= (crucible::NumericsExact() ? 0.f : 1e-5f));
  }
  // The mass of each 32-key tail tile is below half an ULP of the first key. A constant
  // value must survive normalization even when the first key dominates the full image.
  std::fill(x.begin(), x.end(), 1.f);
  HIP_OK(hipMemcpy(q, x.data(), bytes, hipMemcpyHostToDevice));
  std::fill(x.begin() + dim, x.end(), -1.0625f);
  HIP_OK(hipMemcpy(v, x.data(), bytes, hipMemcpyHostToDevice));
  vision::LaunchAttention(q, v, q, map, n, 1, true, spare, cap, dst, true, stream);
  HIP_OK(hipMemcpyAsync(x.data(), dst, bytes, hipMemcpyDeviceToHost, stream));
  HIP_OK(hipStreamSynchronize(stream));
  CHECK(std::ranges::all_of(x, [](float a) { return std::abs(a - 1.f) < 1e-6f; }));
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

static void RunImageServe(const crucible_plugin_v1_t& vt, const std::string& target, const std::string& draft, bool exact) {
  setenv("CRUCIBLE_EXACT", exact ? "1" : "0", 1);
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
  // Close while the image spans the next chunk. The next open must see a free slot and a cold prefix.
  const size_t start = lines.size();
  send(R"({"op":"open","request_id":90,"request":{"ids":[1,248,248,248,248,248,248,12],"images":[)" + a +
       R"(],"temperature":0,"stop_ids":[],"spec":0,"max_tokens":1}})");
  CHECK(FindCachedTokensLine(lines, start) == 0);
  send(R"({"op":"prefill","request_id":90})");
  CHECK(!SawDoneFor(lines, start, 90));
  send(R"({"op":"close","request_id":90})");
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
