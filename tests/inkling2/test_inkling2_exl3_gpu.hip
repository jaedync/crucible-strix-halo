// End-to-end EXL3 pack upload: heterogeneous K, quantized embed, 128-row padded head.
#include "../../engine/model/inkling2/gpu_checkpoint.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "../../engine/model/inkling2/gpu_forward_graph.h"
#include "../../engine/model/inkling2/gpu_mtp_kernels.h"
#include "../../engine/model/inkling2/gpu_slot_batch.h"
#include "pack_fixture.h"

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

void TestUpload(const fs::path& dir, bool hybrid) {
  auto g = ink::kInkling2Tiny;
  g.hidden = 128;
  g.head_dim = 64;
  g.d_rel = 32;
  g.moe_inter = 128;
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
  // 4 + 4 + 2 + 1 checks all GEMV row counts against serial execution.
  const std::vector<int> prompt{7, 3, 6, 9, 1, 4, 7, 3, 5, 8, 2};
  ink::Inkling2DeviceWorkspace ws(g, int(prompt.size()));
  const auto& codes = tensors.at("model.llm.embed.trellis").bytes;
  const auto& signs = tensors.at("model.llm.embed.signs").bytes;
  const auto view = ink::MakeQuantEmbedView(codes.data(), codes.size(), signs.data(), signs.size(), g.vocab, g.hidden, 6);
  std::vector<float> anchor(g.hidden);
  ink::DecodeQuantEmbedRowF32(view, 7, anchor.data());
  TestExl3Draft(dir, dw, ws, anchor);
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

int main() {
  const auto dir = fs::temp_directory_path() / ("inkling2-exl3-" + std::to_string(getpid()));
  if (!fs::create_directory(dir)) return 1;
  TestUpload(dir, false);
  fs::create_directory(dir / "hybrid");
  TestUpload(dir / "hybrid", true);
  fs::create_directory(dir / "split");
  TestSplitProjectionKernels(dir / "split");
  fs::remove_all(dir);
  std::puts("PASS: EXL3 and hybrid chunk, graph, split-K and slot batch parity");
}
