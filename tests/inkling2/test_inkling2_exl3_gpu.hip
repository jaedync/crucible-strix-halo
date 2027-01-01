// End-to-end EXL3 pack upload: heterogeneous K, quantized embed, 128-row padded head.
#include "../../engine/model/inkling2/gpu_checkpoint.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "../../engine/model/inkling2/gpu_forward_graph.h"
#include "../../engine/model/inkling2/gpu_mtp_kernels.h"
#include "../../engine/model/inkling2/gpu_slot_batch.h"
#include "../../engine/runtime/sampling.h"
#include "pack_fixture.h"

#include <cstring>
#include <memory>
#include <random>
#include <unistd.h>

namespace {
void FillPack(std::map<std::string, RawTensor>& tensors, const ink::Inkling2Geometry& g) {
  if (tensors.contains("model.llm.embed.trellis")) for (int e = 0; e < g.n_experts; ++e) {
    const std::string key = "model.llm.layers.0.mlp.experts." + std::to_string(e) + ".";
    AddExl3Linear(tensors, key + "gate_proj", g.hidden, g.moe_inter, 2 + e);
    AddExl3Linear(tensors, key + "up_proj", g.hidden, g.moe_inter, 8 - e);
    AddExl3Linear(tensors, key + "down_proj", g.moe_inter, g.hidden, 3 + e);
  }
  std::mt19937 rng(199);
  for (auto& [name, t] : tensors) {
    if (t.dtype == "I16") {
      for (auto& b : t.bytes) b = uint8_t(rng());
      if (name == "model.llm.embed.trellis") {
        const uint16_t scale = F32ToF16(.25f);
        for (int i = 0; i < g.vocab; ++i) std::memcpy(t.bytes.data() + i * t.shape[1] * 2, &scale, 2);
      }
    } else if (t.dtype == "BF16" || t.dtype == "F16") {
      const bool unit = name.ends_with("norm.weight") || name.ends_with(".signs") || name.ends_with(".scale");
      for (size_t i = 0; i < t.bytes.size(); i += 2) {
        float x = unit ? 1.f : float(int(rng() % 127) - 63) / 1024;
        if (name.ends_with(".suh") || name.ends_with(".svh")) x = (rng() & 1) ? .125f : -.125f;
        const uint16_t bits = t.dtype == "BF16" ? F32ToBf16(x) : F32ToF16(x);
        std::memcpy(t.bytes.data() + i, &bits, 2);
      }
    }
  }
}

void TestExl3Draft(const fs::path& dir, const ink::Inkling2DeviceWeights& target,
                   ink::Inkling2DeviceWorkspace& ws, const std::vector<float>& anchor) {
  auto g = ink::kInkling2TinyMtp;
  g.hidden = g.intermediate = 128;
  g.head_dim = 64;
  const int q = g.q_heads * g.head_dim, kv = g.kv_heads * g.head_dim;
  std::map<std::string, RawTensor> tensors;
  auto vec = [&](const std::string& key, std::vector<int64_t> shape) {
    tensors[key] = MakeZeros("BF16", shape);
  };
  vec("fuse_weight", {g.layers + 1, g.num_taps});
  vec("mask_embed", {g.hidden});
  vec("norm.weight", {g.hidden});
  for (int l = 0; l < g.layers; ++l) {
    const auto p = "layers." + std::to_string(l) + ".";
    for (auto name : {"input_layernorm", "dflare_norm", "post_attention_layernorm"}) vec(p + name + ".weight", {g.hidden});
    for (auto name : {"q_norm", "k_norm", "k_norm_ctx"}) vec(p + "self_attn." + name + ".weight", {g.head_dim});
    AddExl3Linear(tensors, p + "self_attn.q_proj", g.hidden, q, 8);
    AddExl3Linear(tensors, p + "self_attn.o_proj", q, g.hidden, 8);
    for (auto name : {"k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"}) {
      AddExl3Linear(tensors, p + "self_attn." + name, g.hidden, kv, 7);
    }
    for (auto name : {"gate_proj", "up_proj", "down_proj"}) AddExl3Linear(tensors, p + "mlp." + name, 128, 128, 6);
  }
  vec("markov_head.dflare_norm.weight", {g.hidden});
  vec("markov_head.markov_w1.weight", {g.vocab, g.markov_rank});
  vec("markov_head.rnn_proj.weight", {g.RnnProjOutDim(), g.RnnProjInDim()});
  vec("markov_head.rnn_proj.bias", {g.RnnProjOutDim()});
  vec("markov_head.hidden_out.weight", {g.hidden, g.markov_rank});
  vec("markov_head.hidden_out.bias", {g.hidden});
  FillPack(tensors, target.geom);
  WriteSafetensors(dir / "mtp.safetensors", tensors);
  st::Checkpoint ck(dir.string());
  ck.AddFile("mtp.safetensors");
  auto draft = ink::UploadInkling2MtpCheckpoint(ck, g, ink::ValidateMtpPack(ck, g));
  assert(draft.layers[0].q_proj.k == 8 && draft.layers[1].gate_proj.k == 6);
  assert(draft.arena.capacity == draft.arena.offset);
  ink::Inkling2MtpDeviceState state(g, 16);
  ink::Inkling2MtpDeviceWorkspace work(g, 4);
  std::vector<float> taps(4 * g.num_taps * g.hidden, .125f);
  ink::WarmMtpContextGpu(draft, taps.data(), 4, state, work, &ws);
  const float* ptr = ink::DraftAnchor(target, 7, work, nullptr);
  std::vector<float> raw(g.hidden);
  HIP_OK(hipMemcpy(raw.data(), ptr, raw.size() * sizeof(float), hipMemcpyDeviceToHost));
  assert(raw == anchor);
  auto prop = ink::ProposeMtpBlockGpu(draft, state, 7, ptr, target.unembed, 30, work, &ws);
  assert(prop.draft_tokens.size() == 3 && state.pos == 4);
  for (const auto& logits : prop.step_logits) {
    assert(logits.size() == size_t(g.unpadded_vocab));
    assert(std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }));
  }
}

// Exercise both native expert layouts with the EXL3 projection path in one upload.
void UseBlockExperts(std::map<std::string, RawTensor>& tensors, const ink::Inkling2Geometry& g) {
  std::erase_if(tensors, [](const auto& t) { return t.first.find(".mlp.experts.") != std::string::npos; });
  for (int l = 0; l < g.layers; ++l) {
    const auto prefix = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
    const bool nv = l < g.loop_end;
    auto add = [&](std::string key, int rows, int cols) {
      auto& values = tensors[key] = MakeZeros(nv ? "U8" : "F8_E4M3", {g.n_experts, rows, cols / (nv ? 2 : 1)});
      auto& scales = tensors[key + "_scale"] = MakeZeros(nv ? "F8_E4M3" : "U8", {g.n_experts, rows, cols / (nv ? 16 : 32)});
      std::fill(values.bytes.begin(), values.bytes.end(), nv ? 0x91 : 0x30);
      std::fill(scales.bytes.begin(), scales.bytes.end(), nv ? 0x38 : 120);
      if (nv) {
        tensors[key + "_amax"] = MakeTensor<float>("F32", {g.n_experts}, std::vector<float>(g.n_experts, 1.f));
        tensors[key + "_outer_scale_denominator"] = MakeTensor<float>("F32", {1}, {128.f});
      }
    };
    add(prefix + "w13_weight", 2 * g.moe_inter, g.hidden);
    add(prefix + "w2_weight", g.hidden, g.moe_inter);
  }
}

// A helper can run without the graph. It must skip consumed matrices, read each tail
// once, and exit even if nothing publishes the next visit.
void TestStaticLookahead() {
  constexpr unsigned bytes = (1 << 20) + 256;
  std::vector<uint32_t> words(bytes / sizeof(uint32_t));
  std::mt19937 rng(401);
  uint32_t all = 0;
  for (auto& w : words) {
    w = rng();
    all ^= w;
  }
  ink::DeviceArena arena(bytes + 512);
  const auto* tiles = arena.UploadVector(words);
  const std::vector<ink::InklingLookaheadSpan> spans{
      {tiles, 0, bytes}, {tiles, bytes, 256}, {tiles, bytes + 256, bytes}};
  const auto* table = arena.UploadVector(spans);
  auto* state = reinterpret_cast<ink::InklingLookaheadState*>(arena.AllocBytes(sizeof(ink::InklingLookaheadState)));
  auto read = [&](unsigned progress, unsigned window) {
    ink::InklingLookaheadState s{progress, 0};
    HIP_OK(hipMemcpy(state, &s, sizeof(s), hipMemcpyHostToDevice));
    ink::InklingLookaheadKernel<<<4, 256>>>(table, unsigned(spans.size()), window, state);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(&s, state, sizeof(s), hipMemcpyDeviceToHost));
    assert(s.progress == progress);
    return s.sink;
  };
  uint32_t head = 0;
  for (int i = 0; i < 64; ++i) head ^= words[i];
  assert(read(0, 4 << 20) == head);
  assert(read(1, 4 << 20) == (head ^ all));
  assert(read(2, 4 << 20) == all);
  assert(read(3, 4 << 20) == 0);
  assert(read(0, bytes) == all);
}

// The forward graph must advance through repeated physical layers after every reset.
void TestLookaheadReplay(const ink::Inkling2DeviceWeights& dw, int token) {
  ink::InklingLookahead helper;
  helper.Init(dw);
  if (!helper.Progress()) {
    assert(crucible::RowPolicyInt("CRUCIBLE_LOOKAHEAD", 4, 0, 8) == 0);
    return;
  }
  ink::Inkling2DeviceWorkspace ws(dw.geom, 1);
  ink::Inkling2DeviceState state(dw.geom, 16);
  HIP_OK(hipMemcpy(ws.tokens, &token, sizeof(token), hipMemcpyHostToDevice));
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipGraphExec_t exec = nullptr;
  {
    crucible::HipGraphCapture capture(stream);
    ink::EnqueueForwardBody(dw, 1, 0, nullptr, state, ws, true, {}, stream, ink::ForwardLogitsMode::kAllRows, 0,
                            nullptr, nullptr, {}, {}, ink::SerialRows{}, helper.Progress());
    HIP_OK(crucible::InstantiateGraph(&exec, capture.Finish()));
  }
  for (int run = 0; run < 3; ++run) {
    unsigned cursor = 0;
    helper.Launch(exec, stream);
    HIP_OK(hipMemcpyAsync(&cursor, helper.Progress(), sizeof(cursor), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    assert(cursor == unsigned(dw.geom.LogicalApps()) * ink::kLookaheadMatrices);
  }
  HIP_OK(hipGraphExecDestroy(exec));
  HIP_OK(hipStreamDestroy(stream));
}

void TestUpload(const fs::path& dir, bool hybrid) {
  auto g = ink::kInkling2Tiny;
  g.hidden = 128;
  g.head_dim = 64;
  g.d_rel = 32;
  g.moe_inter = 128;
  g.max_context = 128;
  auto tensors = BuildSyntheticExl3Pack(g, true, 128);
  const std::string loop = "model.llm.layers." + std::to_string(g.loop_start) + ".";
  tensors.at(loop + "mlp.gate.weight").dtype = "BF16";
  tensors.at(loop + "controllers.attn.gain_weight").dtype = "BF16";
  std::vector<float> forget(g.hidden * g.loop_gate_rank);
  for (size_t i = 0; i < forget.size(); ++i) forget[i] = float(i + 1) * 0.000012345f;
  tensors.at(loop + "controllers.k.forget_weight") = MakeTensor<float>("F32", {g.hidden, g.loop_gate_rank}, forget);
  FillPack(tensors, g);
  const std::vector<float> bias = {0.25f, 0.25000012f, 0.25000006f, 0.25f};
  assert(g.n_experts == int(bias.size()));
  tensors.at(loop + "mlp.gate.bias") = MakeTensor<float>("F32", {g.n_experts}, bias);
  if (hybrid) UseBlockExperts(tensors, g);
  WriteSafetensors(dir / "model.safetensors", tensors);
  WriteIndex(dir, "model.safetensors", tensors);
  st::Checkpoint ck(dir.string());
  auto dw = ink::UploadInkling2Checkpoint(ck, g);
  assert(dw.quant_embed && dw.unembed.IsExl3() && dw.unembed.out_dim == 128);
  const auto& mixed = dw.layers[g.loop_start];
  assert(mixed.router_w.type == ink::PrepType::kBf16);
  assert(mixed.ctrl_q.gain.type == ink::PrepType::kBf16);
  assert(mixed.ctrl_q.forget.type == ink::PrepType::kF16);
  assert(mixed.ctrl_k.forget.type == ink::PrepType::kF32);
  std::vector<float> transposed(forget.size());
  HIP_OK(hipMemcpy(transposed.data(), mixed.ctrl_k.forget.data, forget.size() * sizeof(float), hipMemcpyDeviceToHost));
  for (int i = 0; i < g.hidden; ++i) for (int r = 0; r < g.loop_gate_rank; ++r) {
    assert(transposed[r * g.hidden + i] == forget[i * g.loop_gate_rank + r]);
  }
  std::vector<float> copied(bias.size());
  HIP_OK(hipMemcpy(copied.data(), mixed.router_bias, copied.size() * sizeof(float), hipMemcpyDeviceToHost));
  assert(copied == bias);
  for (int l = 0; l < g.layers; ++l) {
    const auto& arena = dw.arena0_moe_layers[l];
    const auto& layer = dw.layers[l];
    assert(arena.offset == arena.capacity && layer.wq.IsExl3());
    if (hybrid) {
      assert(!layer.exl3_experts && arena.Contains(layer.block_gu.values) && arena.Contains(layer.block_down.values));
      assert((layer.block_gu.outer != nullptr) == (l < g.loop_end));
    } else {
      assert(arena.Contains(layer.exl3_experts));
    }
  }
  assert(dw.arena1_attn_head.offset == dw.arena1_attn_head.capacity);
  assert(dw.arena2_small_embed.offset == dw.arena2_small_embed.capacity);
  const auto& attn = dw.arena1_attn_head;
  assert(ink::PlanInkling2Lookahead(g, dw.layers, attn.base, attn.offset).size() == size_t(g.LogicalApps()) * 6);
  // 4 + 4 + 2 + 1 checks all GEMV row counts against serial execution.
  const std::vector<int> prompt{7, 3, 6, 9, 1, 4, 7, 3, 5, 8, 2};
  ink::Inkling2DeviceWorkspace ws(g, int(prompt.size()));
  const auto& codes = tensors.at("model.llm.embed.trellis").bytes;
  const auto& signs = tensors.at("model.llm.embed.signs").bytes;
  const auto view = ink::MakeQuantEmbedView(codes.data(), codes.size(), signs.data(), signs.size(), g.vocab, g.hidden, 6);
  std::vector<float> anchor(g.hidden);
  ink::DecodeQuantEmbedRowF32(view, 7, anchor.data());
  TestExl3Draft(dir, dw, ws, anchor);
  TestLookaheadReplay(dw, prompt.front());
  for (bool bf16 : {false, true}) {
    ink::Inkling2DeviceState bulk(g, 16), serial(g, 16);
    auto all = ink::ForwardTokensGpu(dw, prompt, bulk, ws, bf16);
    std::vector<float> rows;
    for (int token : prompt) {
      auto row = ink::ForwardTokensGpu(dw, {token}, serial, ws, bf16);
      rows.insert(rows.end(), row.begin(), row.end());
    }
    assert(rows.size() == prompt.size() * g.unpadded_vocab && rows.size() == all.size());
    assert(std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); }));
    assert(std::any_of(rows.begin(), rows.end(), [](float v) { return v != 0; }));
    assert(std::memcmp(all.data(), rows.data(), all.size() * sizeof(float)) == 0);

    // HIP graph replay over EXL3 linears and experts: AR rows and 2..8 token
    // chunks must match the eager forward bit for bit, with real reuse.
    hipStream_t stream = nullptr;
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    {
      ink::Inkling2ForwardGraphs graphs(dw);
      ink::Inkling2DeviceState graphed(g, 16);
      std::vector<float> replayed;
      for (int token : prompt) {
        auto row = graphs.Forward(dw, {token}, graphed, ws, bf16, stream);
        replayed.insert(replayed.end(), row.begin(), row.end());
      }
      assert(replayed.size() == rows.size());
      assert(std::memcmp(replayed.data(), rows.data(), rows.size() * sizeof(float)) == 0);
      assert(graphs.Stats().captures <= 2 && graphs.Stats().replays + graphs.Stats().captures == prompt.size());
      ink::Inkling2DeviceState eager(g, 16), chunked(g, 16);
      size_t at = 0;
      for (int n : {2, 3, 2, 8}) {
        if (at + size_t(n) > prompt.size()) at = 0;
        const std::vector<int> chunk(prompt.begin() + long(at), prompt.begin() + long(at + size_t(n)));
        at += size_t(n);
        if (eager.pos + n > eager.max_ctx) break;
        const auto a = ink::ForwardTokensGpu(dw, chunk, eager, ws, bf16, nullptr, stream);
        const auto b = graphs.Forward(dw, chunk, chunked, ws, bf16, stream);
        assert(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
      }
      assert(eager.pos == chunked.pos && eager.pos == 15);
      graphs.Clear();
      ink::Inkling2DeviceState direct(g, 16);
      // Fail after capture starts. The next capture must reuse the owner safely.
      float* saved = ws.q_lin;
      ws.q_lin = nullptr;
      bool rejected = false;
      try {
        graphs.ForwardOnDevice(dw, {prompt[0]}, direct, ws, bf16, stream);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      ws.q_lin = saved;
      assert(rejected && direct.pos == 0 && graphs.Size() == 0);
      std::vector<float> logits(g.unpadded_vocab);
      for (size_t i = 0; i < 3; ++i) {
        graphs.ForwardOnDevice(dw, {prompt[i]}, direct, ws, bf16, stream);
        HIP_OK(hipMemcpyAsync(logits.data(), ws.logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_OK(hipStreamSynchronize(stream));
        assert(std::memcmp(logits.data(), rows.data() + i * logits.size(), logits.size() * sizeof(float)) == 0);
      }
      graphs.Clear();
    }
    HIP_OK(hipStreamDestroy(stream));
  }
  // Multi-slot decode with ragged contexts: grouped EXL3 or block FP experts
  // and EXL3 projections over B rows must match B = 1 decode byte for byte.
  for (bool bf16 : {false, true}) {
    for (const std::vector<int>& lens : {std::vector<int>{0, 6, 11}, std::vector<int>{0, 1, 2, 3, 5, 6, 9, 11}}) {
      const int n = int(lens.size());
      std::vector<std::unique_ptr<ink::Inkling2DeviceState>> batch, ref;
      for (int b = 0; b < n; ++b) {
        batch.push_back(std::make_unique<ink::Inkling2DeviceState>(g, 16));
        ref.push_back(std::make_unique<ink::Inkling2DeviceState>(g, 16));
        const std::vector<int> head(prompt.begin(), prompt.begin() + lens[b]);
        if (!head.empty()) {
          (void)ink::ForwardTokensGpu(dw, head, *batch.back(), ws, bf16);
          (void)ink::ForwardTokensGpu(dw, head, *ref.back(), ws, bf16);
        }
      }
      for (int step = 0; step < 3; ++step) {
        std::vector<int> tokens;
        std::vector<ink::Inkling2DeviceState*> states;
        for (int b = 0; b < n; ++b) {
          tokens.push_back(prompt[(b + 3 * step) % prompt.size()]);
          states.push_back(batch[b].get());
        }
        const auto got = ink::ForwardSlotBatchGpu(dw, tokens, states, ws, bf16);
        for (int b = 0; b < n; ++b) {
          const auto want = ink::ForwardTokensGpu(dw, {tokens[b]}, *ref[b], ws, bf16);
          assert(batch[b]->pos == ref[b]->pos);
          assert(std::memcmp(got.data() + size_t(b) * g.unpadded_vocab, want.data(), want.size() * sizeof(float)) == 0);
        }
      }
    }
  }
  // End-to-end wide prefill (n_tokens = 65 >= 64, bf16_act_rounding = true) exercises
  // LaunchExl3WmmaPacked<128>, LaunchExl3Wmma128Routed, and InklingMoeGroupWmmaKernel vs serial R=1.
  if (!hybrid) {
    constexpr int kWideN = 65;
    std::vector<int> wide_prompt(kWideN);
    for (int i = 0; i < kWideN; ++i) wide_prompt[i] = prompt[size_t(i) % prompt.size()];
    ink::Inkling2DeviceWorkspace wide_ws(g, kWideN, kWideN);
    ink::Inkling2DeviceState st_bulk(g, g.max_context), st_serial(g, g.max_context);
    const auto bulk_logits = ink::ForwardTokensGpu(dw, wide_prompt, st_bulk, wide_ws, true);
    std::vector<float> serial_logits;
    serial_logits.reserve(bulk_logits.size());
    for (int tok : wide_prompt) {
      const auto row = ink::ForwardTokensGpu(dw, {tok}, st_serial, wide_ws, true);
      serial_logits.insert(serial_logits.end(), row.begin(), row.end());
    }
    assert(bulk_logits.size() == serial_logits.size() && st_bulk.pos == kWideN && st_serial.pos == kWideN);
    double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < bulk_logits.size(); ++i) {
      assert(std::isfinite(bulk_logits[i]) && std::isfinite(serial_logits[i]));
      const float diff = std::fabs(bulk_logits[i] - serial_logits[i]);
      max_abs = std::max(max_abs, diff);
      sum_sq_diff += double(diff) * double(diff);
      sum_sq_ref += double(serial_logits[i]) * double(serial_logits[i]);
    }
    const double rel_l2 = std::sqrt(sum_sq_diff / std::max(sum_sq_ref, 1e-12));
    assert(rel_l2 < 2e-2 && max_abs < 0.25f);
    std::printf("PASS: End-to-end EXL3 prefill parity (n_tokens=%d, WMMA128 vs R=1) rel_l2=%.3e max_abs=%.3e\n",
                kWideN, rel_l2, max_abs);

    // Inline verify staging (single-stream under CRUCIBLE_EXACT=1) + Batched Multi-Stream Verify
    // (B = 2, 4, 8; kv_rows = 2, 5, 8; mixed starting positions; CommitVerifyPrefix + next AR token parity).
    {
      const char* prev_exact = std::getenv("CRUCIBLE_EXACT");
      const std::string saved_exact = prev_exact ? prev_exact : "";
      const bool had_exact = (prev_exact != nullptr);
      auto restore_exact = [&]() {
        if (had_exact) setenv("CRUCIBLE_EXACT", saved_exact.c_str(), 1);
        else unsetenv("CRUCIBLE_EXACT");
      };
      setenv("CRUCIBLE_EXACT", "1", 1);
      ink::Inkling2DeviceState st_ver(g, g.max_context), st_ref(g, g.max_context);
      ink::Inkling2VerifyStaging stg(g, 8);
      const std::vector<int> pfx{7, 3, 6};
      (void)ink::ForwardTokensGpu(dw, pfx, st_ver, wide_ws, true);
      (void)ink::ForwardTokensGpu(dw, pfx, st_ref, wide_ws, true);
      const std::vector<int> ver_toks{9, 1, 4, 7, 3};
      const auto ver_l = ink::ForwardTokensGpu(dw, ver_toks, st_ver, wide_ws, true, nullptr, nullptr,
                                               ink::ForwardLogitsMode::kAllRows, ~0ULL, nullptr, &stg);
      ink::CommitVerifyPrefix(st_ver, stg, 3, nullptr);
      const auto post_ver = ink::ForwardTokensGpu(dw, {5}, st_ver, wide_ws, true);
      std::vector<float> ref_l;
      for (int i = 0; i < 5; ++i) {
        const auto row = ink::ForwardTokensGpu(dw, {ver_toks[size_t(i)]}, st_ref, wide_ws, true);
        ref_l.insert(ref_l.end(), row.begin(), row.end());
      }
      assert(std::memcmp(ver_l.data(), ref_l.data(), ver_l.size() * sizeof(float)) == 0);
      // Re-run serial ref committing only 3 tokens then token 5.
      ink::Inkling2DeviceState st_ref3(g, g.max_context);
      (void)ink::ForwardTokensGpu(dw, pfx, st_ref3, wide_ws, true);
      for (int i = 0; i < 3; ++i) (void)ink::ForwardTokensGpu(dw, {ver_toks[size_t(i)]}, st_ref3, wide_ws, true);
      const auto post_ref = ink::ForwardTokensGpu(dw, {5}, st_ref3, wide_ws, true);
      assert(st_ver.pos == st_ref3.pos && std::memcmp(post_ver.data(), post_ref.data(), post_ver.size() * sizeof(float)) == 0);
      unsetenv("CRUCIBLE_EXACT");

      // Multi-slot batched verify (B = 4, kv_rows = 5 and B = 8, kv_rows = 8) vs serial verify.
      for (auto [B, kv_rows] : std::vector<std::pair<int, int>>{{4, 5}, {8, 8}}) {
        const int n_tot = B * kv_rows;
        ink::Inkling2DeviceWorkspace vws(g, n_tot, n_tot);
        std::vector<std::unique_ptr<ink::Inkling2DeviceState>> b_st, s_st;
        std::vector<std::unique_ptr<ink::Inkling2VerifyStaging>> b_stg, s_stg;
        std::vector<ink::Inkling2DeviceState*> b_st_p;
        std::vector<ink::Inkling2VerifyStaging*> b_stg_p;
        const int lens[8] = {0, 2, 5, 1, 4, 6, 3, 7};
        const int keeps[8] = {1, 3, 5, 2, 4, 5, 2, 3};
        std::vector<int> vtoks(static_cast<size_t>(n_tot));
        for (int b = 0; b < B; ++b) {
          b_st.push_back(std::make_unique<ink::Inkling2DeviceState>(g, g.max_context));
          s_st.push_back(std::make_unique<ink::Inkling2DeviceState>(g, g.max_context));
          b_stg.push_back(std::make_unique<ink::Inkling2VerifyStaging>(g, 8));
          s_stg.push_back(std::make_unique<ink::Inkling2VerifyStaging>(g, 8));
          b_st_p.push_back(b_st.back().get());
          b_stg_p.push_back(b_stg.back().get());
          if (lens[b] > 0) {
            std::vector<int> hp(prompt.begin(), prompt.begin() + lens[b]);
            (void)ink::ForwardTokensGpu(dw, hp, *b_st.back(), vws, true);
            (void)ink::ForwardTokensGpu(dw, hp, *s_st.back(), vws, true);
          }
          for (int t = 0; t < kv_rows; ++t) {
            vtoks[size_t(b * kv_rows + t)] = prompt[size_t(b * 3 + t) % prompt.size()];
          }
        }
        ink::ForwardVerifySlotBatchOnDevice(dw, vtoks, b_st_p, b_stg_p, kv_rows, vws, true, nullptr);
        HIP_OK(hipDeviceSynchronize());
        const int ustride = dw.unembed.IsExl3() ? dw.unembed.out_dim : g.unpadded_vocab;
        std::vector<float> got_all(size_t(n_tot) * size_t(g.unpadded_vocab));
        HIP_OK(hipMemcpy2D(got_all.data(), size_t(g.unpadded_vocab) * sizeof(float), vws.logits,
                           size_t(ustride) * sizeof(float), size_t(g.unpadded_vocab) * sizeof(float),
                           size_t(n_tot), hipMemcpyDeviceToHost));
        double d2 = 0.0, r2 = 0.0;
        for (int b = 0; b < B; ++b) {
          std::vector<int> sub_t(vtoks.begin() + long(b * kv_rows), vtoks.begin() + long((b + 1) * kv_rows));
          const auto ref_sub = ink::ForwardTokensGpu(dw, sub_t, *s_st[b], vws, true, nullptr, nullptr,
                                                     ink::ForwardLogitsMode::kAllRows, ~0ULL, nullptr, s_stg[b].get());
          for (size_t i = 0; i < ref_sub.size(); ++i) {
            const float gv = got_all[size_t(b * kv_rows) * size_t(g.unpadded_vocab) + i];
            assert(std::isfinite(gv) && std::isfinite(ref_sub[i]));
            const double df = double(gv) - double(ref_sub[i]);
            d2 += df * df;
            r2 += double(ref_sub[i]) * double(ref_sub[i]);
          }
          const int keep = std::min(keeps[b], kv_rows);
          ink::CommitVerifyPrefix(*b_st[b], *b_stg[b], keep, nullptr);
          ink::CommitVerifyPrefix(*s_st[b], *s_stg[b], keep, nullptr);
          assert(b_st[b]->pos == s_st[b]->pos);
          const auto post_b = ink::ForwardTokensGpu(dw, {2}, *b_st[b], vws, true);
          const auto post_s = ink::ForwardTokensGpu(dw, {2}, *s_st[b], vws, true);
          double pd2 = 0.0, pr2 = 0.0;
          for (size_t i = 0; i < post_b.size(); ++i) {
            const double df = double(post_b[i]) - double(post_s[i]);
            pd2 += df * df;
            pr2 += double(post_s[i]) * double(post_s[i]);
          }
          assert(std::sqrt(pd2 / std::max(pr2, 1e-12)) < 1e-2);
        }
        assert(std::sqrt(d2 / std::max(r2, 1e-12)) < 2e-2);
      }
      restore_exact();
      std::puts("PASS: Inline verify staging (CRUCIBLE_EXACT=1) and ForwardVerifySlotBatchOnDevice (B=4,8) parity");

      // C1 regression: d = 128, moe_inter = 128 with uniform K = 4 experts under CRUCIBLE_EXACT=0 must NOT
      // skip InklingMoeSoftcapActKernel when LaunchRoutedExl3K4Row1 preconditions (A >= 16) are unmet.
      setenv("CRUCIBLE_EXACT", "0", 1);
      ink::Inkling2DeviceState st_c1_ser(g, g.max_context), st_c1_blk(g, g.max_context);
      const std::vector<int> c1_toks{7, 3, 6, 9};
      const auto c1_blk = ink::ForwardTokensGpu(dw, c1_toks, st_c1_blk, wide_ws, true);
      std::vector<float> c1_ser;
      for (int tok : c1_toks) {
        const auto row = ink::ForwardTokensGpu(dw, {tok}, st_c1_ser, wide_ws, true);
        c1_ser.insert(c1_ser.end(), row.begin(), row.end());
      }
      assert(c1_blk.size() == c1_ser.size() && std::memcmp(c1_blk.data(), c1_ser.data(), c1_blk.size() * sizeof(float)) == 0);
      restore_exact();
      std::puts("PASS: C1 regression (d=128, moe_inter=128, K=4 experts under CRUCIBLE_EXACT=0 serial==bulk)");
    }
  }
}
}  // namespace

// Exercise LaunchExl3ProjectionsSplit1 (a/4 % 8 == 0) and LaunchExl3ProjectionsSplit8 (S=2, S=4)
// plus null-partial fail-closed guards against LaunchExl3Projections.
void TestSplitProjectionKernels(const fs::path& dir) {
  constexpr int kIn = 512;   // a = 32 -> a/4 = 8 (% 8 == 0) and a/2 = 16 (% 8 == 0)
  constexpr int kOut = 256;  // 2 blocks of 128
  std::map<std::string, RawTensor> tensors;
  AddExl3Linear(tensors, "w0", kIn, kOut, 6);
  AddExl3Linear(tensors, "w1", kIn, kOut, 4);
  std::mt19937 rng(701);
  for (auto& [name, t] : tensors) {
    if (t.dtype == "I16") {
      for (auto& b : t.bytes) b = uint8_t(rng());
    } else if (t.dtype == "F16") {
      for (size_t i = 0; i < t.bytes.size(); i += 2) {
        const float x = (rng() & 1) ? 0.125f : -0.125f;
        const uint16_t bits = F32ToF16(x);
        std::memcpy(t.bytes.data() + i, &bits, 2);
      }
    }
  }
  size_t arena_bytes = 0;
  for (const auto& [name, t] : tensors) arena_bytes += ink::Align256(t.bytes.size()) + 256;
  ink::DeviceArena arena(arena_bytes + 4096);
  auto upload_mat = [&](const std::string& key, int k) {
    const auto& tr = tensors.at(key + ".trellis");
    const auto& su = tensors.at(key + ".suh");
    const auto& sv = tensors.at(key + ".svh");
    return ink::UploadExl3LinearToArena(arena, tr.bytes.data(),
                                        reinterpret_cast<const uint16_t*>(su.bytes.data()),
                                        reinterpret_cast<const uint16_t*>(sv.bytes.data()), kIn, kOut, k);
  };
  const ink::Inkling2LinearRef w0 = upload_mat("w0", 6);
  const ink::Inkling2LinearRef w1 = upload_mat("w1", 4);

  std::vector<float> h_x(8 * kIn);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = float(int(rng() % 31) - 15) * 0.0625f;
  ink::DeviceArena io_arena(1024 * 1024);
  float* d_x = reinterpret_cast<float*>(io_arena.UploadRaw(h_x.data(), h_x.size() * sizeof(float)));
  float* d_ref0 = reinterpret_cast<float*>(io_arena.AllocBytes(8 * kOut * sizeof(float)));
  float* d_ref1 = reinterpret_cast<float*>(io_arena.AllocBytes(8 * kOut * sizeof(float)));
  float* d_got0 = reinterpret_cast<float*>(io_arena.AllocBytes(8 * kOut * sizeof(float)));
  float* d_got1 = reinterpret_cast<float*>(io_arena.AllocBytes(8 * kOut * sizeof(float)));
  constexpr size_t kPartCap = 4 * 8 * 2 * kOut;
  float* d_part = reinterpret_cast<float*>(io_arena.AllocBytes(kPartCap * sizeof(float)));

  ink::Exl3ProjectionBatch ref_batch, got_batch;
  ref_batch.Add(w0, d_x, d_ref0, kIn, kOut);
  ref_batch.Add(w1, d_x, d_ref1, kIn, kOut);
  got_batch.Add(w0, d_x, d_got0, kIn, kOut);
  got_batch.Add(w1, d_x, d_got1, kIn, kOut);

  // Guard checks: null partial must return false.
  const bool null_s1 = ink::LaunchExl3ProjectionsSplit1(got_batch, nullptr, kPartCap, 4, nullptr);
  const bool null_s8 = ink::LaunchExl3ProjectionsSplit8(got_batch, nullptr, kPartCap, 4, nullptr);
  assert(!null_s1 && !null_s8);

  // B=1 Split-K (S=4) vs unsplit LaunchExl3Projections (poison outputs/partial to prove real writes).
  ink::LaunchExl3Projections(ref_batch, 1, nullptr);
  HIP_OK(hipMemset(d_got0, 0xA5, 8 * kOut * sizeof(float)));
  HIP_OK(hipMemset(d_got1, 0xA5, 8 * kOut * sizeof(float)));
  HIP_OK(hipMemset(d_part, 0xA5, kPartCap * sizeof(float)));
  const bool ok_s1 = ink::LaunchExl3ProjectionsSplit1(got_batch, d_part, kPartCap, 4, nullptr);
  assert(ok_s1);
  HIP_OK(hipDeviceSynchronize());
  auto check_close = [&](const float* d_a, const float* d_b, int rows, float tol) {
    std::vector<float> a(size_t(rows) * kOut), b(size_t(rows) * kOut);
    HIP_OK(hipMemcpy(a.data(), d_a, a.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b.data(), d_b, b.size() * sizeof(float), hipMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
      assert(std::isfinite(a[i]) && std::isfinite(b[i]));
      max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    assert(max_diff < tol);
  };
  check_close(d_ref0, d_got0, 1, 1e-4f);
  check_close(d_ref1, d_got1, 1, 1e-4f);

  // B=8 Split-K (S=2 and S=4) vs unsplit LaunchExl3Projections.
  ink::LaunchExl3Projections(ref_batch, 8, nullptr);
  for (int splits : {2, 4}) {
    HIP_OK(hipMemset(d_got0, 0xA5, 8 * kOut * sizeof(float)));
    HIP_OK(hipMemset(d_got1, 0xA5, 8 * kOut * sizeof(float)));
    HIP_OK(hipMemset(d_part, 0xA5, kPartCap * sizeof(float)));
    const bool ok_s8 = ink::LaunchExl3ProjectionsSplit8(got_batch, d_part, kPartCap, splits, nullptr);
    assert(ok_s8);
    HIP_OK(hipDeviceSynchronize());
    check_close(d_ref0, d_got0, 8, 1e-4f);
    check_close(d_ref1, d_got1, 8, 1e-4f);
  }
  std::puts("PASS: TestSplitProjectionKernels (Split1 S=4 and Split8 S=2,4 + null-partial guards)");
}

// Attention batches share one scratch buffer. Distinct matrices and a guard
// catch overlap between jobs or a final store past a partial group.
static void CheckWmmaBatch(const std::vector<ink::Inkling2LinearRef>& weights, const float* input,
                           ink::DeviceArena& arena) {
  constexpr int jobs = 5, width = 256, guard = 128;
  for (int rows : {7, 16, 31, 40, 48, 129}) {
    const size_t count = size_t(jobs) * rows * width;
    auto* scratch = reinterpret_cast<__half*>(arena.AllocBytes((count + guard) * sizeof(__half)));
    auto* ref = reinterpret_cast<float*>(arena.AllocBytes(count * sizeof(float)));
    auto* got = reinterpret_cast<float*>(arena.AllocBytes(count * sizeof(float)));
    ink::Exl3ProjectionBatch a, b;
    for (int j = 0; j < jobs; ++j) {
      a.Add(weights[j + 2], input, ref + j * rows * width, width, width);
      b.Add(weights[j + 2], input, got + j * rows * width, width, width);
    }
    HIP_OK(hipMemset(scratch, 0xff, (count + guard) * sizeof(__half)));
    HIP_OK(hipMemset(got, 0xff, count * sizeof(float)));
    ink::LaunchExl3Wmma32Projections(a, rows, nullptr);
    const size_t bytes = count * sizeof(__half);
    ink::LaunchExl3WmmaProjections(b, rows, reinterpret_cast<float*>(scratch), bytes, nullptr);
    std::vector<float> expected(count), actual(count), inlined(count);
    std::vector<uint16_t> padding(guard);
    HIP_OK(hipMemcpy(expected.data(), ref, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(actual.data(), got, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(padding.data(), scratch + count, guard * sizeof(__half), hipMemcpyDeviceToHost));
    assert(std::memcmp(expected.data(), actual.data(), count * sizeof(float)) == 0);
    for (auto word : padding) assert(word == 0xffff);
    // A scratch that is one element short stays untouched, and the inline kernel gives the same bits.
    HIP_OK(hipMemset(scratch, 0xff, (count + guard) * sizeof(__half)));
    HIP_OK(hipMemset(got, 0xff, count * sizeof(float)));
    ink::LaunchExl3WmmaProjections(b, rows, reinterpret_cast<float*>(scratch), bytes - sizeof(__half), nullptr);
    HIP_OK(hipMemcpy(inlined.data(), got, count * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(padding.data(), scratch, guard * sizeof(__half), hipMemcpyDeviceToHost));
    assert(std::memcmp(expected.data(), inlined.data(), count * sizeof(float)) == 0);
    for (auto word : padding) assert(word == 0xffff);
  }
}

// Exercise LaunchExl3WmmaPacked<128> and LaunchExl3Wmma128Routed across K=2..8, tail row counts,
// poisoned scratch/output buffers, and fail-closed invalid-argument checks.
void TestWmma128ProjectionAndRoutedParity() {
  constexpr int kIn = 256;
  constexpr int kOut = 256;
  constexpr int kMaxRows = 145;
  std::map<std::string, RawTensor> tensors;
  for (int k = 2; k <= 8; ++k) {
    AddExl3Linear(tensors, "p_k" + std::to_string(k), kIn, kOut, k);
    AddExl3Linear(tensors, "g_k" + std::to_string(k), kIn, kOut, k);
    AddExl3Linear(tensors, "u_k" + std::to_string(k), kIn, kOut, k);
    AddExl3Linear(tensors, "d_k" + std::to_string(k), kIn, kOut, k);
  }
  std::mt19937 rng(913);
  for (auto& [name, t] : tensors) {
    if (t.dtype == "I16") {
      for (auto& b : t.bytes) b = uint8_t(rng());
    } else if (t.dtype == "F16") {
      for (size_t i = 0; i < t.bytes.size(); i += 2) {
        const float x = (rng() & 1) ? 0.125f : -0.125f;
        const uint16_t bits = F32ToF16(x);
        std::memcpy(t.bytes.data() + i, &bits, 2);
      }
    }
  }
  size_t arena_bytes = 0;
  for (const auto& [name, t] : tensors) arena_bytes += ink::Align256(t.bytes.size()) + 256;
  ink::DeviceArena w_arena(arena_bytes + 8192);
  auto upload_mat = [&](const std::string& key, int k) {
    const auto& tr = tensors.at(key + ".trellis");
    const auto& su = tensors.at(key + ".suh");
    const auto& sv = tensors.at(key + ".svh");
    return ink::UploadExl3LinearToArena(w_arena, tr.bytes.data(),
                                        reinterpret_cast<const uint16_t*>(su.bytes.data()),
                                        reinterpret_cast<const uint16_t*>(sv.bytes.data()), kIn, kOut, k);
  };

  std::vector<ink::Inkling2LinearRef> proj_w(9);
  std::vector<ink::DeviceExl3Expert> h_experts(9);
  for (int k = 2; k <= 8; ++k) {
    proj_w[k] = upload_mat("p_k" + std::to_string(k), k);
    h_experts[k].gate = upload_mat("g_k" + std::to_string(k), k);
    h_experts[k].up = upload_mat("u_k" + std::to_string(k), k);
    h_experts[k].down = upload_mat("d_k" + std::to_string(k), k);
  }
  ink::DeviceArena io_arena(64 * 1024 * 1024);
  auto* d_experts = reinterpret_cast<ink::DeviceExl3Expert*>(
      io_arena.UploadRaw(h_experts.data(), h_experts.size() * sizeof(ink::DeviceExl3Expert)));

  // 1. LaunchExl3WmmaPacked<128> vs LaunchExl3Projections across K=2..8 and tail rows.
  std::vector<float> h_x(size_t(kMaxRows) * kIn);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = float(int(rng() % 31) - 15) * 0.0625f;
  float* d_x = reinterpret_cast<float*>(io_arena.UploadRaw(h_x.data(), h_x.size() * sizeof(float)));
  float* d_ref = reinterpret_cast<float*>(io_arena.AllocBytes(size_t(kMaxRows) * kOut * sizeof(float)));
  float* d_got = reinterpret_cast<float*>(io_arena.AllocBytes(size_t(kMaxRows) * kOut * sizeof(float)));
  __half* d_xh = reinterpret_cast<__half*>(io_arena.AllocBytes(size_t(kMaxRows) * kIn * sizeof(__half)));

  // Fail-closed guard checks on LaunchExl3WmmaPacked<128>.
  auto expect_throw = [](auto fn) {
    bool threw = false;
    try { fn(); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
  };
  {
    ink::Exl3ProjectionBatch bad_b;
    bad_b.Add(proj_w[4], d_x, d_got, kIn, kOut);
    expect_throw([&] { ink::LaunchExl3WmmaPacked<128>(bad_b, 64, nullptr, nullptr); });
    expect_throw([&] { ink::LaunchExl3WmmaPacked<128>(bad_b, 0, d_xh, nullptr); });
    ink::Exl3ProjectionBatch empty_b;
    expect_throw([&] { ink::LaunchExl3WmmaPacked<128>(empty_b, 64, d_xh, nullptr); });
  }

  for (int k = 2; k <= 8; ++k) {
    for (int rows : {64, 65, 127, 128, 129, 143, 145}) {
      ink::Exl3ProjectionBatch ref_b, got_b;
      ref_b.Add(proj_w[k], d_x, d_ref, kIn, kOut);
      got_b.Add(proj_w[k], d_x, d_got, kIn, kOut);
      HIP_OK(hipMemset(d_got, 0xA5, size_t(rows) * kOut * sizeof(float)));
      HIP_OK(hipMemset(d_xh, 0xA5, size_t(rows) * kIn * sizeof(__half)));
      ink::LaunchExl3Projections(ref_b, rows, nullptr);
      ink::LaunchExl3WmmaPacked<128>(got_b, rows, d_xh, nullptr);
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> a(size_t(rows) * kOut), b(size_t(rows) * kOut);
      HIP_OK(hipMemcpy(a.data(), d_ref, a.size() * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(b.data(), d_got, b.size() * sizeof(float), hipMemcpyDeviceToHost));
      double diff2 = 0.0, ref2 = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double d = double(a[i]) - double(b[i]);
        diff2 += d * d;
        ref2 += double(a[i]) * double(a[i]);
      }
      assert(std::sqrt(diff2 / std::max(ref2, 1e-12)) < 2e-3);
      // The inline kernel has independent activation addressing but the same WMMA order.
      ink::LaunchExl3Wmma32Projections(ref_b, rows, nullptr);
      HIP_OK(hipMemcpy(a.data(), d_ref, a.size() * sizeof(float), hipMemcpyDeviceToHost));
      assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    }
  }

  CheckWmmaBatch(proj_w, d_x, io_arena);

  // 2. LaunchExl3Wmma128Routed (down=false and down=true) vs LaunchRoutedExl3 across K=2..8 and group tail sizes.
  const std::vector<int> group_sizes{1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128};
  int total_slots = 0;
  for (int n : group_sizes) total_slots += n;
  std::vector<float> h_rx(size_t(total_slots) * kIn);
  for (size_t i = 0; i < h_rx.size(); ++i) h_rx[i] = float(int(rng() % 31) - 15) * 0.0625f;
  float* d_rx = reinterpret_cast<float*>(io_arena.UploadRaw(h_rx.data(), h_rx.size() * sizeof(float)));
  float* d_rref = reinterpret_cast<float*>(io_arena.AllocBytes(size_t(2 * total_slots) * kOut * sizeof(float)));
  float* d_rgot = reinterpret_cast<float*>(io_arena.AllocBytes(size_t(2 * total_slots) * kOut * sizeof(float)));
  // Gate and up share one launch, so the scratch holds both packed inputs. A guard follows each used span.
  const size_t xh_bytes = size_t(2 * total_slots) * kIn * sizeof(__half);
  __half* d_rxh = reinterpret_cast<__half*>(io_arena.AllocBytes(xh_bytes + 256));
  auto* d_tasks = reinterpret_cast<ink::ExpertGroup*>(
      io_arena.AllocBytes(group_sizes.size() * sizeof(ink::ExpertGroup)));
  auto* d_ref_tasks = reinterpret_cast<ink::ExpertGroup*>(
      io_arena.AllocBytes(size_t(total_slots) * sizeof(ink::ExpertGroup)));

  // Compare the fused gate/up reads with an explicit gather, including repeated and reordered token rows.
  constexpr int top_k = 3;
  std::vector<int> perm(total_slots);
  std::vector<float> gathered(h_rx.size());
  for (int i = 0; i < total_slots; ++i) {
    perm[i] = total_slots - 1 - i;
    std::copy_n(h_rx.data() + size_t(perm[i] / top_k) * kIn, kIn, gathered.data() + size_t(i) * kIn);
  }
  auto* d_perm = reinterpret_cast<int*>(io_arena.UploadRaw(perm.data(), perm.size() * sizeof(int)));
  auto* d_gathered = reinterpret_cast<float*>(io_arena.UploadRaw(gathered.data(), gathered.size() * sizeof(float)));

  // Fail-closed guard checks on LaunchExl3Wmma128Routed.
  expect_throw([&] { ink::LaunchExl3Wmma128Routed(d_experts, d_rx, d_rgot, nullptr, total_slots, kIn, kOut, false, d_tasks, 1, nullptr); });
  expect_throw([&] { ink::LaunchExl3Wmma128Routed(d_experts, d_rx, d_rgot, d_rxh, total_slots, kIn, kOut, false, d_tasks, 0, nullptr); });
  expect_throw([&] { ink::LaunchExl3Wmma128Routed(d_experts, d_rx, d_rgot, d_rxh, total_slots, 96, kOut, false, d_tasks, 1, nullptr); });
  expect_throw([&] { ink::LaunchExl3Wmma128Routed(d_experts, d_rx, d_rgot, d_rxh, total_slots, kIn, 96, true, d_tasks, 1, nullptr); });

  for (int k = 2; k <= 8; ++k) {
    std::vector<ink::ExpertGroup> h_tasks;
    std::vector<ink::ExpertGroup> h_ref_tasks;
    int off = 0;
    for (int n : group_sizes) {
      h_tasks.push_back({k, off, n});
      // Split into <=4-row tasks for LaunchRoutedExl3 reference (valid for all K=2..8).
      int left = n, cur = off;
      while (left > 0) {
        const int step = ink::ExpertGroupRows(left, false);
        h_ref_tasks.push_back({k, cur, step});
        cur += step;
        left -= step;
      }
      off += n;
    }
    HIP_OK(hipMemcpy(d_tasks, h_tasks.data(), h_tasks.size() * sizeof(ink::ExpertGroup), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(d_ref_tasks, h_ref_tasks.data(), h_ref_tasks.size() * sizeof(ink::ExpertGroup), hipMemcpyHostToDevice));
    for (bool down : {false, true}) {
      const size_t y_elems = size_t(down ? 1 : 2) * size_t(total_slots) * kOut;
      HIP_OK(hipMemset(d_rgot, 0xA5, y_elems * sizeof(float)));
      HIP_OK(hipMemset(d_rxh, 0xA5, xh_bytes + 256));
      ink::LaunchRoutedExl3(d_experts, nullptr, d_rx, d_rref, total_slots, 1, kIn, kOut, down, nullptr,
                            d_ref_tasks, int(h_ref_tasks.size()), false);
      ink::LaunchExl3Wmma128Routed(d_experts, d_rx, d_rgot, d_rxh, total_slots, kIn, kOut, down, d_tasks,
                                   int(h_tasks.size()), nullptr);
      HIP_OK(hipDeviceSynchronize());
      std::vector<float> a(y_elems), b(y_elems);
      HIP_OK(hipMemcpy(a.data(), d_rref, y_elems * sizeof(float), hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(b.data(), d_rgot, y_elems * sizeof(float), hipMemcpyDeviceToHost));
      std::vector<uint8_t> guard(256);
      HIP_OK(hipMemcpy(guard.data(), reinterpret_cast<const uint8_t*>(d_rxh) + (down ? xh_bytes / 2 : xh_bytes),
                       guard.size(), hipMemcpyDeviceToHost));
      for (auto byte : guard) assert(byte == 0xA5);
      double diff2 = 0.0, ref2 = 0.0;
      for (size_t i = 0; i < y_elems; ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double d = double(a[i]) - double(b[i]);
        diff2 += d * d;
        ref2 += double(a[i]) * double(a[i]);
      }
      assert(std::sqrt(diff2 / std::max(ref2, 1e-12)) < 2e-3);
      ink::LaunchExl3Wmma32Routed(d_experts, d_rx, d_rref, total_slots, kIn, kOut, down, d_ref_tasks,
                                  int(h_ref_tasks.size()), nullptr);
      HIP_OK(hipMemcpy(a.data(), d_rref, y_elems * sizeof(float), hipMemcpyDeviceToHost));
      assert(std::memcmp(a.data(), b.data(), y_elems * sizeof(float)) == 0);
      if (!down) {
        ink::LaunchExl3Wmma128Routed(d_experts, d_gathered, d_rref, d_rxh, total_slots, kIn, kOut, false,
                                     d_tasks, int(h_tasks.size()), nullptr);
        ink::LaunchExl3Wmma128Routed(d_experts, d_rx, d_rgot, d_rxh, total_slots, kIn, kOut, false,
                                     d_tasks, int(h_tasks.size()), nullptr, d_perm, top_k);
        HIP_OK(hipMemcpy(a.data(), d_rref, y_elems * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(b.data(), d_rgot, y_elems * sizeof(float), hipMemcpyDeviceToHost));
        assert(a == b);
      }
    }
  }
  std::puts("PASS: TestWmma128ProjectionAndRoutedParity (K=2..8, tail rows/groups, poisoned buffers, guards)");
}

// Exercise LaunchExl3WmmaPacked<64>, K=4 specialized MoE kernels (Row1 + Grouped72 + fused SoftcapAct),
// and exact GPU argmax / keyed-noise sampler (including NaN / +Inf / -Inf fail-closed cases).
void TestApexKernelsAndGpuSampler() {
  // 1. LaunchExl3WmmaPacked<64> across K=2..8 and row counts 33..65 + fail-closed guards.
  {
    constexpr int kIn = 256, kOut = 256, kMaxR = 65;
    std::map<std::string, RawTensor> tensors;
    for (int k = 2; k <= 8; ++k) AddExl3Linear(tensors, "w" + std::to_string(k), kIn, kOut, k);
    std::mt19937 rng(1207);
    for (auto& [name, t] : tensors) {
      if (t.dtype == "I16") {
        for (auto& b : t.bytes) b = uint8_t(rng());
      } else if (t.dtype == "F16") {
        for (size_t i = 0; i < t.bytes.size(); i += 2) {
          const uint16_t bits = F32ToF16((rng() & 1) ? 0.125f : -0.125f);
          std::memcpy(t.bytes.data() + i, &bits, 2);
        }
      }
    }
    size_t ab = 0;
    for (const auto& [name, t] : tensors) ab += ink::Align256(t.bytes.size()) + 256;
    ink::DeviceArena w_arena(ab + 4096);
    std::vector<ink::Inkling2LinearRef> ws_m(9);
    for (int k = 2; k <= 8; ++k) {
      const std::string p = "w" + std::to_string(k);
      ws_m[k] = ink::UploadExl3LinearToArena(w_arena, tensors.at(p + ".trellis").bytes.data(),
                                             reinterpret_cast<const uint16_t*>(tensors.at(p + ".suh").bytes.data()),
                                             reinterpret_cast<const uint16_t*>(tensors.at(p + ".svh").bytes.data()),
                                             kIn, kOut, k);
    }
    ink::DeviceArena io(8 * 1024 * 1024);
    std::vector<float> hx(size_t(kMaxR) * kIn);
    for (auto& v : hx) v = float(int(rng() % 31) - 15) * 0.0625f;
    float* dx = reinterpret_cast<float*>(io.UploadRaw(hx.data(), hx.size() * sizeof(float)));
    float* dref = reinterpret_cast<float*>(io.AllocBytes(size_t(kMaxR) * kOut * sizeof(float)));
    float* dgot = reinterpret_cast<float*>(io.AllocBytes(size_t(kMaxR) * kOut * sizeof(float)));
    __half* dxh = reinterpret_cast<__half*>(io.AllocBytes(size_t(kMaxR) * kIn * sizeof(__half)));
    bool threw = false;
    try {
      ink::Exl3ProjectionBatch b;
      b.Add(ws_m[6], dx, dgot, kIn, kOut);
      ink::LaunchExl3WmmaPacked<64>(b, 56, nullptr, nullptr);
    } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    for (int k = 2; k <= 8; ++k) {
      for (int rows : {7, 16, 17, 32, 33, 48, 56, 63, 64, 65}) {
        ink::Exl3ProjectionBatch rb, gb;
        rb.Add(ws_m[k], dx, dref, kIn, kOut);
        gb.Add(ws_m[k], dx, dgot, kIn, kOut);
        HIP_OK(hipMemset(dgot, 0xA5, size_t(rows) * kOut * sizeof(float)));
        ink::LaunchExl3Projections(rb, rows, nullptr);
        HIP_OK(hipMemset(dxh, 0xff, size_t(rows) * kIn * sizeof(__half)));
        ink::LaunchExl3WmmaPacked<64>(gb, rows, dxh, nullptr);
        HIP_OK(hipDeviceSynchronize());
        std::vector<float> a(size_t(rows) * kOut), b(size_t(rows) * kOut);
        HIP_OK(hipMemcpy(a.data(), dref, a.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(b.data(), dgot, b.size() * sizeof(float), hipMemcpyDeviceToHost));
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
          const double df = double(a[i]) - double(b[i]);
          d2 += df * df;
          r2 += double(a[i]) * double(a[i]);
        }
        assert(std::sqrt(d2 / std::max(r2, 1e-12)) < 2e-3);
        ink::LaunchExl3Wmma32Projections(rb, rows, nullptr);
        HIP_OK(hipMemcpy(a.data(), dref, a.size() * sizeof(float), hipMemcpyDeviceToHost));
        assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        // The 32-row tiles split the same rows into more groups.
        HIP_OK(hipMemset(dgot, 0xA5, size_t(rows) * kOut * sizeof(float)));
        ink::LaunchExl3WmmaPacked<32>(gb, rows, dxh, nullptr);
        HIP_OK(hipMemcpy(b.data(), dgot, b.size() * sizeof(float), hipMemcpyDeviceToHost));
        assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
      }
    }
  }

  // 2. K=4 specialized MoE kernels: LaunchRoutedExl3K4Row1 and LaunchRoutedExl3K4Grouped (ChunkTiles=72, fused SoftcapAct).
  {
    constexpr int kD = 1152, kI = 1152, kE = 4;
    std::map<std::string, RawTensor> tensors;
    for (int e = 0; e < kE; ++e) {
      const std::string p = "e" + std::to_string(e) + ".";
      AddExl3Linear(tensors, p + "g", kD, kI, 4);
      AddExl3Linear(tensors, p + "u", kD, kI, 4);
      AddExl3Linear(tensors, p + "d", kI, kD, 4);
    }
    std::mt19937 rng(2026);
    for (auto& [name, t] : tensors) {
      if (t.dtype == "I16") {
        for (auto& b : t.bytes) b = uint8_t(rng());
      } else if (t.dtype == "F16") {
        for (size_t i = 0; i < t.bytes.size(); i += 2) {
          const uint16_t bits = F32ToF16((rng() & 1) ? 0.125f : -0.125f);
          std::memcpy(t.bytes.data() + i, &bits, 2);
        }
      }
    }
    size_t ab = 0;
    for (const auto& [name, t] : tensors) ab += ink::Align256(t.bytes.size()) + 256;
    ink::DeviceArena w_arena(ab + 8192);
    std::vector<ink::DeviceExl3Expert> h_exp(kE);
    auto up_m = [&](const std::string& p, int in, int out) {
      return ink::UploadExl3LinearToArena(w_arena, tensors.at(p + ".trellis").bytes.data(),
                                           reinterpret_cast<const uint16_t*>(tensors.at(p + ".suh").bytes.data()),
                                           reinterpret_cast<const uint16_t*>(tensors.at(p + ".svh").bytes.data()),
                                           in, out, 4);
    };
    for (int e = 0; e < kE; ++e) {
      const std::string p = "e" + std::to_string(e) + ".";
      h_exp[e].gate = up_m(p + "g", kD, kI);
      h_exp[e].up = up_m(p + "u", kD, kI);
      h_exp[e].down = up_m(p + "d", kI, kD);
    }
    ink::DeviceArena io(32 * 1024 * 1024);
    auto* d_exp = reinterpret_cast<ink::DeviceExl3Expert*>(
        io.UploadRaw(h_exp.data(), h_exp.size() * sizeof(ink::DeviceExl3Expert)));

    // 2a. Row1 (slots = 4, B = 1) gate/up + fused down vs LaunchRoutedExl3 + InklingMoeSoftcapActKernel.
    std::vector<int> h_ids{0, 1, 2, 3};
    int* d_ids = reinterpret_cast<int*>(io.UploadRaw(h_ids.data(), h_ids.size() * sizeof(int)));
    std::vector<float> hx1(kD);
    for (auto& v : hx1) v = float(int(rng() % 31) - 15) * 0.0625f;
    float* dx1 = reinterpret_cast<float*>(io.UploadRaw(hx1.data(), hx1.size() * sizeof(float)));
    float* d_gu_ref = reinterpret_cast<float*>(io.AllocBytes(4 * 2 * kI * sizeof(float)));
    float* d_gu_got = reinterpret_cast<float*>(io.AllocBytes(4 * 2 * kI * sizeof(float)));
    float* d_act_ref = reinterpret_cast<float*>(io.AllocBytes(4 * kI * sizeof(float)));
    float* d_out_ref = reinterpret_cast<float*>(io.AllocBytes(4 * kD * sizeof(float)));
    float* d_out_got = reinterpret_cast<float*>(io.AllocBytes(4 * kD * sizeof(float)));
    ink::LaunchRoutedExl3(d_exp, d_ids, dx1, d_gu_ref, 4, 4, kD, kI, false, nullptr);
    ink::InklingMoeSoftcapActKernel<<<(4 * kI + 255) / 256, 256, 0, nullptr>>>(
        d_gu_ref, 1, 4, kI, 10.0f, 10.0f, true, d_act_ref, false);
    ink::LaunchRoutedExl3(d_exp, d_ids, d_act_ref, d_out_ref, 4, 4, kI, kD, true, nullptr);
    assert(ink::LaunchRoutedExl3K4Row1(d_exp, d_ids, dx1, d_gu_got, 4, kD, kI, false, false, 10.0f, 10.0f, true, nullptr));
    assert(ink::LaunchRoutedExl3K4Row1(d_exp, d_ids, d_gu_got, d_out_got, 4, kI, kD, true, true, 10.0f, 10.0f, true, nullptr));
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> a1(4 * kD), b1(4 * kD);
    HIP_OK(hipMemcpy(a1.data(), d_out_ref, a1.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b1.data(), d_out_got, b1.size() * sizeof(float), hipMemcpyDeviceToHost));
    assert(std::memcmp(a1.data(), b1.data(), a1.size() * sizeof(float)) == 0);

    // 2b. Grouped72 (rows 1..8 across 8 groups = 36 slots) gate/up + fused down vs LaunchRoutedExl3.
    std::vector<ink::ExpertGroup> h_g;
    int off = 0;
    for (int r = 1; r <= 8; ++r) {
      h_g.push_back({r % kE, off, r});
      off += r;
    }
    const int tot = off;
    auto* d_g = reinterpret_cast<ink::ExpertGroup*>(io.UploadRaw(h_g.data(), h_g.size() * sizeof(ink::ExpertGroup)));
    std::vector<float> hxg(size_t(tot) * kD);
    for (auto& v : hxg) v = float(int(rng() % 31) - 15) * 0.0625f;
    float* dxg = reinterpret_cast<float*>(io.UploadRaw(hxg.data(), hxg.size() * sizeof(float)));
    float* d_ggu_ref = reinterpret_cast<float*>(io.AllocBytes(size_t(2 * tot) * kI * sizeof(float)));
    float* d_ggu_got = reinterpret_cast<float*>(io.AllocBytes(size_t(2 * tot) * kI * sizeof(float)));
    float* d_gact_ref = reinterpret_cast<float*>(io.AllocBytes(size_t(tot) * kI * sizeof(float)));
    float* d_gout_ref = reinterpret_cast<float*>(io.AllocBytes(size_t(tot) * kD * sizeof(float)));
    float* d_gout_got = reinterpret_cast<float*>(io.AllocBytes(size_t(tot) * kD * sizeof(float)));
    ink::LaunchRoutedExl3(d_exp, nullptr, dxg, d_ggu_ref, tot, 1, kD, kI, false, nullptr, d_g, int(h_g.size()), true);
    ink::InklingMoeSoftcapActKernel<<<(tot * kI + 255) / 256, 256, 0, nullptr>>>(
        d_ggu_ref, tot, 1, kI, 10.0f, 10.0f, true, d_gact_ref, true);
    ink::LaunchRoutedExl3(d_exp, nullptr, d_gact_ref, d_gout_ref, tot, 1, kI, kD, true, nullptr, d_g, int(h_g.size()), true);
    ink::LaunchRoutedExl3K4Grouped(d_exp, dxg, d_ggu_got, tot, kD, kI, false, d_g, int(h_g.size()), false, 10.0f, 10.0f, true, nullptr);
    ink::LaunchRoutedExl3K4Grouped(d_exp, d_ggu_got, d_gout_got, tot, kI, kD, true, d_g, int(h_g.size()), true, 10.0f, 10.0f, true, nullptr);
    HIP_OK(hipDeviceSynchronize());
    std::vector<float> ag(size_t(tot) * kD), bg(size_t(tot) * kD);
    HIP_OK(hipMemcpy(ag.data(), d_gout_ref, ag.size() * sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(bg.data(), d_gout_got, bg.size() * sizeof(float), hipMemcpyDeviceToHost));
    assert(std::memcmp(ag.data(), bg.data(), ag.size() * sizeof(float)) == 0);
  }

  // 3. Exact GPU argmax and keyed-noise sampler (n_rows = 64, mixed T = 0 / 0.7 / 1.0, NaN / +Inf / -Inf).
  {
    auto g = ink::kInkling2Tiny;
    g.vocab = 4096;
    g.unpadded_vocab = 4000;
    ink::Inkling2DeviceWorkspace ws(g, 64, 64);
    const int stride = int(ws.max_vocab_pad);
    constexpr int kRows = 64;
    std::mt19937 rng(31415);
    std::vector<float> hlog(size_t(kRows) * size_t(stride), -5.0f);
    std::vector<uint64_t> seeds(kRows), poss(kRows);
    std::vector<float> temps(kRows);
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < g.unpadded_vocab; ++c) {
        hlog[size_t(r) * size_t(stride) + size_t(c)] = float(int(rng() % 2001) - 1000) * 0.01f;
      }
      seeds[size_t(r)] = 777u + uint64_t(r);
      poss[size_t(r)] = 100u + uint64_t(r * 3);
      temps[size_t(r)] = (r % 3 == 0) ? 0.0f : ((r % 3 == 1) ? 1.0f : 0.7f);
    }
    HIP_OK(hipMemcpy(ws.logits, hlog.data(), hlog.size() * sizeof(float), hipMemcpyHostToDevice));
    const auto gpu_toks = ink::SampleLogitsOnGpu(ws, kRows, g.unpadded_vocab, stride,
                                                 seeds.data(), poss.data(), temps.data(), true, nullptr);
    for (int r = 0; r < kRows; ++r) {
      crucible::sampling::Options opts;
      opts.temperature = double(temps[size_t(r)]);
      opts.seed = seeds[size_t(r)];
      const std::span<const float> row(hlog.data() + size_t(r) * size_t(stride), size_t(g.unpadded_vocab));
      const int cpu_tok = (temps[size_t(r)] > 0.0f)
                              ? crucible::sampling::FromLogits(row, opts).KeyedSample(opts.seed, poss[size_t(r)])
                              : int(std::max_element(row.begin(), row.end()) - row.begin());
      assert(gpu_toks[size_t(r)] == cpu_tok);
    }
    // Fail-closed nonfinite checks: row 0 = NaN -> -1, row 1 = +Inf -> -1, row 2 = all -Inf -> -2.
    std::fill_n(hlog.data(), stride, 0.0f);
    hlog[123] = std::numeric_limits<float>::quiet_NaN();
    std::fill_n(hlog.data() + stride, stride, 0.0f);
    hlog[stride + 456] = std::numeric_limits<float>::infinity();
    std::fill_n(hlog.data() + 2 * stride, stride, -std::numeric_limits<float>::infinity());
    HIP_OK(hipMemcpy(ws.logits, hlog.data(), 3 * size_t(stride) * sizeof(float), hipMemcpyHostToDevice));
    const auto bad = ink::SampleLogitsOnGpu(ws, 3, g.unpadded_vocab, stride,
                                            seeds.data(), poss.data(), temps.data(), true, nullptr);
    assert(bad[0] == -1 && bad[1] == -1 && bad[2] == -2);
  }
  std::puts("PASS: TestApexKernelsAndGpuSampler (Wmma64, K4Row1/K4Grouped72 bit-exact, GPU sampler 64 rows + nonfinite)");
}

int main() {
  const auto dir = fs::temp_directory_path() / ("inkling2-exl3-" + std::to_string(getpid()));
  if (!fs::create_directory(dir)) return 1;
  TestStaticLookahead();
  TestUpload(dir, false);
  fs::create_directory(dir / "hybrid");
  TestUpload(dir / "hybrid", true);
  fs::create_directory(dir / "split");
  TestSplitProjectionKernels(dir / "split");
  TestWmma128ProjectionAndRoutedParity();
  TestApexKernelsAndGpuSampler();
  fs::remove_all(dir);
  std::puts("PASS: EXL3 and hybrid chunk, graph, split-K, WMMA128 and slot batch parity");
}
