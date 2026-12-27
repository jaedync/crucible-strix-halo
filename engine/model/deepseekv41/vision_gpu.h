// Device weight uploader, aliased scratch workspace, and external TU entry points for DeepSeek-V4.1 vision on gfx1151.
// Zero __global__ definitions in this header: all vision kernels live strictly in deepseekv41_vision_kernels_tu.hip
// so every kernel has a single HSACO symbol with zero -fgpu-rdc.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../exl3/host_exl3.h"
#include "../../exl3/safetensors.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "config.h"
#include "gpu_weights.h"
#include "stream_loader.h"

namespace crucible::deepseekv41 {

struct Dsv41DeviceVisionBlock {
  const float* attn_norm = nullptr;  // [H]
  const float* ffn_norm = nullptr;   // [H]

  bool qkv_fused = true;
  Dsv41DeviceLinear wqkv;       // [H -> 3H] when qkv_fused
  Dsv41DeviceLinear wq;         // [H -> H] when !qkv_fused
  Dsv41DeviceLinear wk;         // [H -> H] when !qkv_fused
  Dsv41DeviceLinear wv;         // [H -> H] when !qkv_fused
  const float* bqkv = nullptr;  // [3H] when qkv_fused
  const float* bq = nullptr;    // [H] when !qkv_fused
  const float* bk = nullptr;    // [H] when !qkv_fused
  const float* bv = nullptr;    // [H] when !qkv_fused

  Dsv41DeviceLinear wo;         // [H -> H]
  const float* bo = nullptr;    // [H]

  bool mlp_fused = true;
  Dsv41DeviceLinear w13;        // [H -> 2I] when mlp_fused
  Dsv41DeviceLinear w_gate;     // [H -> I] when !mlp_fused
  Dsv41DeviceLinear w_up;       // [H -> I] when !mlp_fused
  Dsv41DeviceLinear w2;         // [I -> H]
};

struct Dsv41DeviceVisionWeights {
  bool loaded = false;
  DeepseekV41VisionGeometry vg;
  int text_hidden_size = 0;

  // Dedicated UMA arena allocated only when --vision 1 is active.
  Dsv41DeviceArena arena_vision;

  const float* patch_embed_w = nullptr;  // [H, 3*P*P] FP32
  const float* patch_embed_b = nullptr;  // [H] FP32
  std::vector<Dsv41DeviceVisionBlock> blocks;
  const float* final_norm = nullptr;     // [H] FP32

  Dsv41DeviceLinear aligner_w1;          // [H*r*r -> D_txt]
  const float* aligner_b1 = nullptr;     // [D_txt] FP32
  Dsv41DeviceLinear aligner_w2;          // [D_txt -> D_txt]
  const float* aligner_b2 = nullptr;     // [D_txt] FP32

  const float* image_start = nullptr;    // [D_txt] FP32
  const float* image_newline = nullptr;  // [D_txt] FP32
  const float* image_end = nullptr;      // [D_txt] FP32

  Dsv41StreamStats stream_stats;
};

// Single-arena aliased GPU workspace for DeepSeek-V4.1 ViT + 3x3 aligner + per-chunk override scatter.
// Exact capacity equals PlanDeepseekV41VisionWorkspaceBytes(cfg). Allocated only when --vision 1 is active.
struct Dsv41VisionGpuWorkspace {
  DeepseekV41VisionGeometry vg;
  int text_hidden_size = 0;
  int max_patches = 0;
  int tile_rows = 0;
  int max_llm = 0;
  int max_tokens = 0;
  size_t exl3_part_cap = 0;
  Dsv41DeviceArena arena;

  // Persistent across phases.
  float* x = nullptr;                // [max_patches, H]
  float* buf_h = nullptr;            // [max_patches, H] (norm1, attn_o, norm2, wo_out)
  float* span = nullptr;             // [max_tokens, D_txt] (encoded span & override staging)
  int* d_override_rows = nullptr;    // [max_tokens]
  __half* exl3_xh = nullptr;         // [tile_rows, max_in]
  float* exl3_part = nullptr;        // [tile_rows, max_out]

  // Disjoint phase 0 (patch upload).
  uint8_t* rgb_u8 = nullptr;         // [max_patches * 3 * P * P]

  // Disjoint phase 1 (attention).
  float* q = nullptr;                // [max_patches, H]
  float* k = nullptr;                // [max_patches, H]
  float* v = nullptr;                // [max_patches, H]
  float* qkv_chunk = nullptr;        // [tile_rows, 3*H]

  // Disjoint phase 2 (MLP, 256-row chunked).
  float* mlp_gu_chunk = nullptr;     // [tile_rows, 2*I]
  float* mlp_mid_chunk = nullptr;    // [tile_rows, I]

  // Disjoint phase 3 (3x3 aligner).
  float* unfold = nullptr;           // [max_llm, H * r * r]
  float* al_mid = nullptr;           // [max_llm, D_txt]

  void Init(const DeepseekV41Config& cfg) {
    if (!cfg.has_vision || !cfg.vision.IsValid()) {
      throw std::invalid_argument("deepseek_v41 vision_gpu: checkpoint has no valid vision_config");
    }
    vg = cfg.vision;
    text_hidden_size = cfg.geom.hidden_size;
    max_patches = vg.MaxVitPatches();
    tile_rows = std::min(max_patches, 256);
    max_llm = std::max(1, vg.max_image_tokens - 2);
    max_tokens = vg.max_image_tokens;

    const size_t N = static_cast<size_t>(max_patches);
    const size_t H = static_cast<size_t>(vg.hidden_size);
    const size_t I = static_cast<size_t>(vg.intermediate_size);
    const size_t P = static_cast<size_t>(vg.PatchDim());
    const size_t A_in = static_cast<size_t>(vg.AlignerInDim());
    const size_t D_txt = static_cast<size_t>(text_hidden_size);
    const size_t T = static_cast<size_t>(tile_rows);
    const size_t max_in = std::max({H, I, A_in, D_txt});
    const size_t max_out = std::max({3u * H, 2u * I, D_txt});
    exl3_part_cap = T * max_out;

    const uint64_t total_bytes = PlanDeepseekV41VisionWorkspaceBytes(cfg);
    arena = Dsv41DeviceArena(static_cast<size_t>(total_bytes));

    x = reinterpret_cast<float*>(arena.AllocBytes(N * H * sizeof(float)));
    buf_h = reinterpret_cast<float*>(arena.AllocBytes(N * H * sizeof(float)));
    span = reinterpret_cast<float*>(arena.AllocBytes(static_cast<size_t>(max_tokens) * D_txt * sizeof(float)));
    d_override_rows = reinterpret_cast<int*>(arena.AllocBytes(static_cast<size_t>(max_tokens) * sizeof(int)));
    exl3_xh = reinterpret_cast<__half*>(arena.AllocBytes(T * max_in * sizeof(uint16_t)));
    exl3_part = reinterpret_cast<float*>(arena.AllocBytes(T * max_out * sizeof(float)));

    const size_t phase_base = arena.offset;
    auto take_from = [&](size_t& cursor, size_t bytes) -> uint8_t* {
      const size_t aligned = static_cast<size_t>(AlignUp256(bytes));
      if (aligned > arena.capacity - cursor) {
        throw std::runtime_error("deepseek_v41 vision_gpu: workspace phase overflow");
      }
      uint8_t* ptr = arena.base + cursor;
      cursor += aligned;
      return ptr;
    };

    // Phase 0: raw RGB upload buffer.
    {
      size_t cur = phase_base;
      rgb_u8 = take_from(cur, N * P * sizeof(uint8_t));
    }
    // Phase 1: Q, K, V + chunked QKV staging.
    {
      size_t cur = phase_base;
      q = reinterpret_cast<float*>(take_from(cur, N * H * sizeof(float)));
      k = reinterpret_cast<float*>(take_from(cur, N * H * sizeof(float)));
      v = reinterpret_cast<float*>(take_from(cur, N * H * sizeof(float)));
      qkv_chunk = reinterpret_cast<float*>(take_from(cur, T * 3u * H * sizeof(float)));
    }
    // Phase 2: chunked MLP gate+up and silu*up.
    {
      size_t cur = phase_base;
      mlp_gu_chunk = reinterpret_cast<float*>(take_from(cur, T * 2u * I * sizeof(float)));
      mlp_mid_chunk = reinterpret_cast<float*>(take_from(cur, T * I * sizeof(float)));
    }
    // Phase 3: 3x3 aligner unfold + intermediate.
    {
      size_t cur = phase_base;
      unfold = reinterpret_cast<float*>(take_from(cur, static_cast<size_t>(max_llm) * A_in * sizeof(float)));
      al_mid = reinterpret_cast<float*>(take_from(cur, static_cast<size_t>(max_llm) * D_txt * sizeof(float)));
    }
  }
};

namespace vision_gpu_detail {

inline size_t AlignSz(size_t n) { return static_cast<size_t>(AlignUp256(n)); }

inline bool HasExl3(Dsv41TensorReader& ck, const std::string& p) { return ck.Has(p + ".trellis"); }
inline bool HasDense(Dsv41TensorReader& ck, const std::string& p) { return ck.Has(p + ".weight"); }

// Dense BF16/F16 vision linears upload as native F16 (2 B/elem) so dense BF16 checkpoints stay ~926 MiB
// and run through FP16 WMMA on gfx1151. Dense F32 uploads as F32; EXL3 mul1 uploads via PlanLinearUpload.
inline size_t VisionLinearArenaBytes(Dsv41TensorReader& ck, const std::string& prefix, int in_dim, int out_dim) {
  if (HasExl3(ck, prefix) || ck.Info(prefix + ".weight").dtype == "F8_E4M3") {
    return gpu_weights_detail::LinearArenaBytes(ck, prefix, in_dim, out_dim);
  }
  const std::string wname = prefix + ".weight";
  const st::TensorInfo& ti = ck.Info(wname);
  const size_t elems = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
  if (ti.dtype == "F16" || ti.dtype == "BF16") return AlignSz(elems * sizeof(uint16_t));
  return AlignSz(elems * sizeof(float));
}

inline Dsv41DeviceLinear PlanVisionLinearUpload(Dsv41TensorReader& ck, const std::string& prefix, int in_dim, int out_dim,
                                                Dsv41DeviceArena& arena, std::vector<Dsv41UploadOp>& ops) {
  if (HasExl3(ck, prefix) || ck.Info(prefix + ".weight").dtype == "F8_E4M3") {
    return gpu_weights_detail::PlanLinearUpload(ck, prefix, in_dim, out_dim, arena, ops);
  }
  Dsv41DeviceLinear lin;
  lin.in_dim = in_dim;
  lin.out_dim = out_dim;
  const std::string wname = prefix + ".weight";
  const st::TensorInfo& ti = ck.Info(wname);
  const size_t elems = static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim);
  if (ti.dtype == "F16" || ti.dtype == "BF16") {
    uint8_t* dst_w = arena.AllocBytes(elems * sizeof(uint16_t));
    ops.push_back(MakeDsv41ToF16Op(ck, wname, dst_w, elems));
    lin.exl3_k = -1;
    lin.weight_f16 = reinterpret_cast<const __half*>(dst_w);
    return lin;
  }
  uint8_t* dst_w = arena.AllocBytes(elems * sizeof(float));
  ops.push_back(MakeDsv41ToF32Op(ck, wname, dst_w, elems));
  lin.exl3_k = 0;
  lin.weight_f32 = reinterpret_cast<const float*>(dst_w);
  return lin;
}

}  // namespace vision_gpu_detail

// Validates and streams DeepSeek-V4.1 vision weights (dense BF16/F16/F32 or EXL3 mul1 K=1..8, fused or split QKV/MLP,
// optional model. prefix) into a single contiguous UMA arena using bounded pinned staging.
inline Dsv41DeviceVisionWeights LoadDeepseekV41GpuVisionWeights(const std::string& dir, const DeepseekV41Config& cfg,
                                                                const Dsv41StreamConfig& stream_cfg = {}) {
  if (!cfg.has_vision || !cfg.vision.IsValid()) {
    throw std::invalid_argument("deepseek_v41 vision_gpu: checkpoint has no valid vision_config");
  }
  st::Checkpoint index(dir);
  Dsv41TensorReader ck(index);
  // Fail-closed validation of all vision tensor shapes, dtypes, and EXL3 mul1 codebooks before allocating VRAM.
  (void)ValidateDeepseekV41Pack(ck, cfg, /*include_dspark=*/false, /*include_vision=*/true);
  const DeepseekV41VisionGeometry& vg = cfg.vision;
  const int H = vg.hidden_size;
  const int I = vg.intermediate_size;
  const int P = vg.PatchDim();
  const int A_in = vg.AlignerInDim();
  const int D_txt = cfg.geom.hidden_size;

  const stream_detail::Dsv41VisionPrefixes pfx = stream_detail::ResolveDsv41VisionPrefixes(ck);
  const std::string& vp = pfx.vision;
  const std::string& ap = pfx.aligner;
  const std::string& dp = pfx.delim;

  auto pick_qkv_fused = [&](const std::string& attn) -> bool {
    const std::string f = attn + ".wqkv";
    if (vision_gpu_detail::HasExl3(ck, f)) return true;
    if (vision_gpu_detail::HasExl3(ck, attn + ".q_proj")) return false;
    return vision_gpu_detail::HasDense(ck, f);
  };
  auto pick_mlp_fused = [&](const std::string& mlp) -> bool {
    const std::string f = mlp + ".w1";
    if (vision_gpu_detail::HasExl3(ck, f)) return true;
    if (vision_gpu_detail::HasExl3(ck, mlp + ".gate_proj")) return false;
    return vision_gpu_detail::HasDense(ck, f);
  };

  // Pass 1: exact single-arena byte budget.
  size_t arena_bytes = 0;
  auto add_f32 = [&](size_t elems) { arena_bytes += vision_gpu_detail::AlignSz(elems * sizeof(float)); };
  add_f32(static_cast<size_t>(H) * static_cast<size_t>(P));  // patch_embed.weight
  add_f32(static_cast<size_t>(H));                           // patch_embed.bias
  add_f32(static_cast<size_t>(H));                           // final_norm.weight
  add_f32(static_cast<size_t>(D_txt));                       // image_start
  add_f32(static_cast<size_t>(D_txt));                       // image_newline
  add_f32(static_cast<size_t>(D_txt));                       // image_end

  for (int l = 0; l < vg.num_hidden_layers; ++l) {
    const std::string bp = vp + ".blocks." + std::to_string(l);
    const std::string attn = bp + ".attn";
    const std::string mlp = bp + ".mlp";
    add_f32(static_cast<size_t>(H));  // norm1
    add_f32(static_cast<size_t>(H));  // norm2
    if (pick_qkv_fused(attn)) {
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, attn + ".wqkv", H, 3 * H);
      if (ck.Has(attn + ".wqkv.bias")) add_f32(static_cast<size_t>(3 * H));
    } else {
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, attn + ".q_proj", H, H);
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, attn + ".k_proj", H, H);
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, attn + ".v_proj", H, H);
      if (ck.Has(attn + ".q_proj.bias")) add_f32(static_cast<size_t>(H));
      if (ck.Has(attn + ".k_proj.bias")) add_f32(static_cast<size_t>(H));
      if (ck.Has(attn + ".v_proj.bias")) add_f32(static_cast<size_t>(H));
    }
    arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, attn + ".wo", H, H);
    if (ck.Has(attn + ".wo.bias")) add_f32(static_cast<size_t>(H));
    if (pick_mlp_fused(mlp)) {
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, mlp + ".w1", H, 2 * I);
    } else {
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, mlp + ".gate_proj", H, I);
      arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, mlp + ".up_proj", H, I);
    }
    arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, mlp + ".w2", I, H);
  }
  arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, ap + ".w1", A_in, D_txt);
  if (ck.Has(ap + ".w1.bias")) add_f32(static_cast<size_t>(D_txt));
  arena_bytes += vision_gpu_detail::VisionLinearArenaBytes(ck, ap + ".w2", D_txt, D_txt);
  if (ck.Has(ap + ".w2.bias")) add_f32(static_cast<size_t>(D_txt));

  // Pass 2: allocate single arena and emit streaming upload ops.
  Dsv41DeviceVisionWeights out;
  out.vg = vg;
  out.text_hidden_size = D_txt;
  out.arena_vision = Dsv41DeviceArena(arena_bytes);
  std::vector<Dsv41UploadOp> ops;

  out.patch_embed_w = gpu_weights_detail::PlanF32Upload(
      ck, vp + ".patch_embed.proj.weight", static_cast<size_t>(H) * static_cast<size_t>(P), out.arena_vision, ops);
  out.patch_embed_b = gpu_weights_detail::PlanF32Upload(ck, vp + ".patch_embed.proj.bias", static_cast<size_t>(H),
                                                        out.arena_vision, ops);
  out.final_norm =
      gpu_weights_detail::PlanF32Upload(ck, vp + ".norm.weight", static_cast<size_t>(H), out.arena_vision, ops);
  out.image_start =
      gpu_weights_detail::PlanF32Upload(ck, dp + "image_start", static_cast<size_t>(D_txt), out.arena_vision, ops);
  out.image_newline =
      gpu_weights_detail::PlanF32Upload(ck, dp + "image_newline", static_cast<size_t>(D_txt), out.arena_vision, ops);
  out.image_end =
      gpu_weights_detail::PlanF32Upload(ck, dp + "image_end", static_cast<size_t>(D_txt), out.arena_vision, ops);

  out.blocks.resize(static_cast<size_t>(vg.num_hidden_layers));
  for (int l = 0; l < vg.num_hidden_layers; ++l) {
    Dsv41DeviceVisionBlock& blk = out.blocks[static_cast<size_t>(l)];
    const std::string bp = vp + ".blocks." + std::to_string(l);
    const std::string attn = bp + ".attn";
    const std::string mlp = bp + ".mlp";
    blk.attn_norm =
        gpu_weights_detail::PlanF32Upload(ck, bp + ".norm1.weight", static_cast<size_t>(H), out.arena_vision, ops);
    blk.ffn_norm =
        gpu_weights_detail::PlanF32Upload(ck, bp + ".norm2.weight", static_cast<size_t>(H), out.arena_vision, ops);
    blk.qkv_fused = pick_qkv_fused(attn);
    if (blk.qkv_fused) {
      blk.wqkv = vision_gpu_detail::PlanVisionLinearUpload(ck, attn + ".wqkv", H, 3 * H, out.arena_vision, ops);
      if (ck.Has(attn + ".wqkv.bias")) {
        blk.bqkv =
            gpu_weights_detail::PlanF32Upload(ck, attn + ".wqkv.bias", static_cast<size_t>(3 * H), out.arena_vision, ops);
      }
    } else {
      blk.wq = vision_gpu_detail::PlanVisionLinearUpload(ck, attn + ".q_proj", H, H, out.arena_vision, ops);
      blk.wk = vision_gpu_detail::PlanVisionLinearUpload(ck, attn + ".k_proj", H, H, out.arena_vision, ops);
      blk.wv = vision_gpu_detail::PlanVisionLinearUpload(ck, attn + ".v_proj", H, H, out.arena_vision, ops);
      if (ck.Has(attn + ".q_proj.bias")) {
        blk.bq =
            gpu_weights_detail::PlanF32Upload(ck, attn + ".q_proj.bias", static_cast<size_t>(H), out.arena_vision, ops);
      }
      if (ck.Has(attn + ".k_proj.bias")) {
        blk.bk =
            gpu_weights_detail::PlanF32Upload(ck, attn + ".k_proj.bias", static_cast<size_t>(H), out.arena_vision, ops);
      }
      if (ck.Has(attn + ".v_proj.bias")) {
        blk.bv =
            gpu_weights_detail::PlanF32Upload(ck, attn + ".v_proj.bias", static_cast<size_t>(H), out.arena_vision, ops);
      }
    }
    blk.wo = vision_gpu_detail::PlanVisionLinearUpload(ck, attn + ".wo", H, H, out.arena_vision, ops);
    if (ck.Has(attn + ".wo.bias")) {
      blk.bo = gpu_weights_detail::PlanF32Upload(ck, attn + ".wo.bias", static_cast<size_t>(H), out.arena_vision, ops);
    }
    blk.mlp_fused = pick_mlp_fused(mlp);
    if (blk.mlp_fused) {
      blk.w13 = vision_gpu_detail::PlanVisionLinearUpload(ck, mlp + ".w1", H, 2 * I, out.arena_vision, ops);
    } else {
      blk.w_gate = vision_gpu_detail::PlanVisionLinearUpload(ck, mlp + ".gate_proj", H, I, out.arena_vision, ops);
      blk.w_up = vision_gpu_detail::PlanVisionLinearUpload(ck, mlp + ".up_proj", H, I, out.arena_vision, ops);
    }
    blk.w2 = vision_gpu_detail::PlanVisionLinearUpload(ck, mlp + ".w2", I, H, out.arena_vision, ops);
  }
  out.aligner_w1 = vision_gpu_detail::PlanVisionLinearUpload(ck, ap + ".w1", A_in, D_txt, out.arena_vision, ops);
  if (ck.Has(ap + ".w1.bias")) {
    out.aligner_b1 =
        gpu_weights_detail::PlanF32Upload(ck, ap + ".w1.bias", static_cast<size_t>(D_txt), out.arena_vision, ops);
  }
  out.aligner_w2 = vision_gpu_detail::PlanVisionLinearUpload(ck, ap + ".w2", D_txt, D_txt, out.arena_vision, ops);
  if (ck.Has(ap + ".w2.bias")) {
    out.aligner_b2 =
        gpu_weights_detail::PlanF32Upload(ck, ap + ".w2.bias", static_cast<size_t>(D_txt), out.arena_vision, ops);
  }

  // Pass 3: execute bounded-staging stream upload.
  const int eff_workers = std::max(1, stream_cfg.num_workers);
  const size_t eff_stage = Dsv41StageBytes(ops, stream_cfg);
  gpu_weights_detail::HipPinnedStages pinned(eff_workers, eff_stage);
  gpu_weights_detail::HipDeviceStreamSink sink(eff_workers);
  out.stream_stats = ExecuteDsv41StreamPlan(dir, ops, stream_cfg, sink, &pinned);
  out.loaded = true;
  return out;
}

// External TU entry point in deepseekv41_kernels_tu.hip so vision TU reuses backbone F16/F32/EXL3 linear kernels
// without duplicating any __global__ instantiations across translation units.
void RunDsv41DeviceLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, bool exact_mode,
                            __half* xh_scratch, float* part_scratch, float* dst, hipStream_t stream,
                            size_t part_cap = 0);

// External TU entry points in deepseekv41_vision_kernels_tu.hip (sole TU instantiating vision __global__ kernels).
void RunDsv41VisionLinearTu(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_out, bool exact_mode,
                            Dsv41VisionGpuWorkspace& ws, float* dst, hipStream_t stream);
// Attention consumes Q/K/V and returns a workspace view valid until the output projection.
const float* RunDsv41VisionAttentionTu(Dsv41VisionGpuWorkspace& ws, int rows, bool bf16_inputs, bool round_bf16,
                                       bool exact_mode, hipStream_t stream);
void RunDsv41VisionEncodeSpanTu(const Dsv41DeviceVisionWeights& w, Dsv41VisionGpuWorkspace& ws, const uint8_t* rgb_hwc,
                                int height, int width, bool round_bf16, bool exact_mode, float* dst_host_span,
                                hipStream_t stream);
void LaunchDsv41ScatterImageEmbedsTu(const int* d_rows, const float* d_embeds, int n_override, int hc, int dim,
                                     bool round_bf16, float* h_cur, hipStream_t stream);
const void* Dsv41VisionKernelTableAnchor() noexcept;

}  // namespace crucible::deepseekv41
