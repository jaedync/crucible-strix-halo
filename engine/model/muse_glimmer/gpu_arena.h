// SPDX-License-Identifier: Apache-2.0
// HIP device arena allocator and weight uploader for Meta Muse-Glimmer-1.5-30B (gfx1151).
// Supports both Honkware EXL3 mul1 packs (standard exl3 and exl3-SC, integer K=2..8 and half-integer
// K=1.5/2.5/3.5) and dense BF16/F16/F32 checkpoints, with a separate opt-in vision arena.
#pragma once

#include "../../exl3/host_exl3.h"
#include "../../gfx1151/common.h"
#include "dflash_pack.h"
#include "geometry.h"
#include "pack_reader.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace crucible::muse_glimmer {

struct DeviceArena {
  uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t offset = 0;

  DeviceArena() = default;
  explicit DeviceArena(size_t bytes) : capacity(Align256(bytes)), offset(0) {
    if (capacity > 0) HIP_OK(hipMalloc(&base, capacity));
  }
  ~DeviceArena() { Release(); }

  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
  DeviceArena(DeviceArena&& o) noexcept : base(o.base), capacity(o.capacity), offset(o.offset) {
    o.base = nullptr;
    o.capacity = 0;
    o.offset = 0;
  }
  DeviceArena& operator=(DeviceArena&& o) noexcept {
    if (this != &o) {
      Release();
      base = o.base;
      capacity = o.capacity;
      offset = o.offset;
      o.base = nullptr;
      o.capacity = 0;
      o.offset = 0;
    }
    return *this;
  }

  void Release() noexcept {
    if (base) {
      HIP_OK_CLEANUP(hipFree(base));
      base = nullptr;
    }
    capacity = 0;
    offset = 0;
  }

  uint8_t* AllocBytes(size_t n) {
    const size_t aligned = Align256(n);
    if (aligned > capacity - offset) {
      throw std::runtime_error("muse_glimmer: DeviceArena capacity exceeded");
    }
    uint8_t* p = base + offset;
    offset += aligned;
    return p;
  }

  template <class T>
  T* UploadVector(const std::vector<T>& host) {
    if (host.empty()) return nullptr;
    const size_t bytes = CheckedMulBytes(host.size(), sizeof(T));
    uint8_t* dst = AllocBytes(bytes);
    HIP_OK(hipMemcpy(dst, host.data(), bytes, hipMemcpyHostToDevice));
    return reinterpret_cast<T*>(dst);
  }

  uint8_t* UploadRaw(const void* src, size_t bytes) {
    if (bytes == 0) return nullptr;
    if (!src) throw std::invalid_argument("muse_glimmer: null source pointer in DeviceArena::UploadRaw");
    uint8_t* dst = AllocBytes(bytes);
    HIP_OK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
    return dst;
  }
};

inline bool IsSupportedGpuExl3K(int k) noexcept {
  return (k >= 2 && k <= 8) || k == 25 || k == 35;
}

inline size_t Exl3MatrixBytes(int in_dim, int out_dim, int k) {
  if (in_dim <= 0 || out_dim <= 0 || (in_dim % 16) != 0 || (out_dim % 16) != 0) {
    throw std::invalid_argument("muse_glimmer: invalid EXL3 matrix dimensions");
  }
  const size_t n_tiles = CheckedMulBytes(size_t(in_dim / 16), size_t(out_dim / 16));
  const size_t tile_bytes = CheckedMul3(n_tiles, size_t(crucible::TileDwords(k)), sizeof(uint32_t));
  const size_t suh_bytes = CheckedMulBytes(size_t(in_dim), sizeof(uint16_t));
  const size_t svh_bytes = CheckedMulBytes(size_t(out_dim), sizeof(uint16_t));
  return CheckedAddBytes(Align256(tile_bytes), CheckedAddBytes(Align256(suh_bytes), Align256(svh_bytes)));
}

// Device linear weight reference: either EXL3 mul1 (K in {2,25,3,35,4,5,6,7,8}) or dense BF16/FP32.
struct MuseLinearRef {
  int in_dim = 0;
  int out_dim = 0;
  int k = 0;        // 0 => dense; nonzero => EXL3 mul1 width code
  int front_s = 0;  // 0 => Crucible [B][A][T] order; >= 1 => FrontTile order with split count front_s
  const uint32_t* tiles = nullptr;
  const __half* suh = nullptr;
  const __half* svh = nullptr;
  const uint16_t* bf16_w = nullptr;  // [out_dim, in_dim] BF16 when k == 0 and dense_w == nullptr
  const float* dense_w = nullptr;    // [out_dim, in_dim] FP32 when k == 0 and bf16_w == nullptr

  bool IsExl3() const noexcept { return k != 0 && tiles != nullptr; }
};

struct MuseDeviceLayer {
  bool is_full = false;
  bool use_rope = false;
  const float* input_norm = nullptr;
  const float* post_attn_norm = nullptr;
  const float* pre_ffn_norm = nullptr;
  const float* post_ffn_norm = nullptr;
  MuseLinearRef q_proj;
  MuseLinearRef k_proj;
  MuseLinearRef v_proj;
  MuseLinearRef gate_proj;
  MuseLinearRef o_proj;
  MuseLinearRef mlp_gate;
  MuseLinearRef mlp_up;
  MuseLinearRef mlp_down;
};

struct MuseDeviceWeights {
  MuseGlimmerGeometry geom;
  PackFormat format = PackFormat::kDenseBf16;
  std::vector<DeviceArena> layer_arenas;  // one arena per layer (or grouped) to stay well under KFD limits
  DeviceArena global_arena;               // embed_tokens (BF16), final_norm (FP32), lm_head
  const uint16_t* embed_tokens = nullptr;  // [vocab, hidden] BF16 raw embeddings
  const float* final_norm = nullptr;       // [hidden] FP32 plain RMSNorm weights
  MuseLinearRef lm_head;                   // [lm_head_out_dim, hidden]
  std::vector<MuseDeviceLayer> layers;
  uint64_t total_weight_bytes = 0;
};

inline MuseLinearRef UploadExl3Linear(DeviceArena& arena, const uint8_t* raw_trellis, const uint16_t* suh_f16,
                                      const uint16_t* svh_f16, int in_dim, int out_dim, int k, int front_s = 0) {
  if (!raw_trellis || !suh_f16 || !svh_f16 || !IsSupportedGpuExl3K(k)) {
    throw std::invalid_argument("muse_glimmer: invalid EXL3 linear upload parameters");
  }
  const size_t n_tiles = CheckedMulBytes(size_t(in_dim / 16), size_t(out_dim / 16));
  const size_t t_dwords = size_t(crucible::TileDwords(k));
  std::vector<uint32_t> repacked(CheckedMulBytes(n_tiles, t_dwords));
  if (front_s > 0) {
    crucible::exl3_host::RepackTrellisToFront(raw_trellis, in_dim, out_dim, k, front_s, repacked.data());
  } else {
    crucible::exl3_host::RepackTrellisToCrucible(raw_trellis, in_dim, out_dim, k, repacked.data());
  }
  MuseLinearRef ref{};
  ref.in_dim = in_dim;
  ref.out_dim = out_dim;
  ref.k = k;
  ref.front_s = front_s;
  ref.tiles = arena.UploadVector(repacked);
  ref.suh = reinterpret_cast<const __half*>(arena.UploadRaw(suh_f16, CheckedMulBytes(size_t(in_dim), sizeof(uint16_t))));
  ref.svh = reinterpret_cast<const __half*>(arena.UploadRaw(svh_f16, CheckedMulBytes(size_t(out_dim), sizeof(uint16_t))));
  return ref;
}

inline std::vector<uint16_t> ReadFloatTensorAsBf16(st::Checkpoint& ck, const std::string& name) {
  const st::TensorInfo ti = detail::RequireTensor(ck, name);
  size_t elems = 1;
  for (int64_t d : ti.shape) {
    if (d < 0) throw std::runtime_error("muse_glimmer: negative tensor dimension on " + name);
    elems = CheckedMulBytes(elems, size_t(d));
  }
  std::vector<uint16_t> out(elems);
  if (ti.dtype == "BF16") {
    ck.ReadBytes(name, out.data(), CheckedMulBytes(elems, sizeof(uint16_t)));
  } else {
    const std::vector<float> f32 = detail::ReadFloatTensorF32(ck, name);
    for (size_t i = 0; i < elems; ++i) out[i] = crucible::exl3_host::F32ToBf16Bits(f32[i]);
  }
  return out;
}

inline MuseLinearRef UploadCheckpointLinear(st::Checkpoint& ck, DeviceArena& arena, const std::string& prefix,
                                            int in_dim, int out_dim, bool exl3, bool allow_padded_out = false,
                                            int group_out_dim = 0) {
  if (exl3) {
    const Exl3LinearMeta m = detail::ValidateExl3Linear(ck, prefix, in_dim, out_dim, allow_padded_out);
    if (!IsSupportedGpuExl3K(m.k)) {
      throw std::runtime_error("muse_glimmer: unsupported GPU EXL3 K=" + std::to_string(m.k) + " on " + prefix);
    }
    const size_t n_tiles = CheckedMulBytes(size_t(m.in_dim / 16), size_t(m.out_dim / 16));
    const size_t t_bytes = CheckedMul3(n_tiles, size_t(crucible::TileDwords(m.k)), sizeof(uint32_t));
    std::vector<uint8_t> raw(t_bytes);
    std::vector<uint16_t> suh(size_t(m.in_dim)), svh(size_t(m.out_dim));
    ck.ReadBytes(prefix + ".trellis", raw.data(), raw.size());
    ck.ReadBytes(prefix + ".suh", suh.data(), CheckedMulBytes(suh.size(), sizeof(uint16_t)));
    ck.ReadBytes(prefix + ".svh", svh.data(), CheckedMulBytes(svh.size(), sizeof(uint16_t)));
    const int front_s = SelectMuseFrontSplits(m.in_dim, group_out_dim > 0 ? group_out_dim : m.out_dim, m.k);
    return UploadExl3Linear(arena, raw.data(), suh.data(), svh.data(), m.in_dim, m.out_dim, m.k, front_s);
  }
  MuseLinearRef ref{};
  ref.in_dim = in_dim;
  ref.out_dim = out_dim;
  ref.k = 0;
  const st::TensorInfo ti = detail::RequireTensor(ck, prefix + ".weight");
  if (ti.dtype == "F32") {
    const auto w = detail::ReadFloatTensorF32(ck, prefix + ".weight");
    ref.dense_w = arena.UploadVector(w);
  } else {
    const auto w = ReadFloatTensorAsBf16(ck, prefix + ".weight");
    ref.bf16_w = arena.UploadVector(w);
  }
  return ref;
}

inline size_t EstimateLinearBytes(st::Checkpoint& ck, const std::string& prefix, int in_dim, int out_dim,
                                  bool exl3, bool allow_padded_out = false) {
  if (exl3) {
    const Exl3LinearMeta m = detail::ValidateExl3Linear(ck, prefix, in_dim, out_dim, allow_padded_out);
    return Exl3MatrixBytes(m.in_dim, m.out_dim, m.k);
  }
  const st::TensorInfo ti = detail::RequireTensor(ck, prefix + ".weight");
  const size_t elem_b = (ti.dtype == "F32") ? sizeof(float) : sizeof(uint16_t);
  return Align256(CheckedMul3(size_t(out_dim), size_t(in_dim), elem_b));
}

inline MuseDeviceWeights UploadMuseCheckpoint(st::Checkpoint& ck, const MuseGlimmerGeometry& g,
                                               const std::function<void(size_t)>& check = {}) {
  if (!g.IsValid() || g.head_dim > 128 || (g.head_dim % 32) != 0) {
    throw std::invalid_argument("muse_glimmer GPU: unsupported geometry (requires valid geometry with head_dim in {32,64,96,128})");
  }
  const PackSummary sum = ValidatePack(ck, g);
  st::NoMappedReads no_mapped_reads(ck);
  const bool exl3 = (sum.format == PackFormat::kExl3Mul1);
  const std::string& kp = sum.key_prefix;

  MuseDeviceWeights dw;
  dw.geom = g;
  dw.format = sum.format;

  // Global arena: embed_tokens (BF16) + final_norm (FP32) + lm_head.
  const size_t embed_bytes = Align256(CheckedMul3(size_t(g.vocab), size_t(g.hidden), sizeof(uint16_t)));
  const size_t norm_bytes = Align256(CheckedMulBytes(size_t(g.hidden), sizeof(float)));
  const size_t head_bytes = EstimateLinearBytes(ck, "lm_head", g.hidden, g.vocab, exl3, /*allow_padded_out=*/true);
  const size_t global_bytes = CheckedAddBytes(CheckedAddBytes(embed_bytes, norm_bytes), head_bytes);
  if (check) check(global_bytes);
  dw.global_arena = DeviceArena(global_bytes);
  dw.embed_tokens = dw.global_arena.UploadVector(ReadFloatTensorAsBf16(ck, kp + "embed_tokens.weight"));
  dw.final_norm = dw.global_arena.UploadVector(detail::ReadFloatTensorF32(ck, kp + "norm.weight"));
  dw.lm_head = UploadCheckpointLinear(ck, dw.global_arena, "lm_head", g.hidden, g.vocab, exl3, true);
  dw.total_weight_bytes = dw.global_arena.capacity;

  // Consolidate layers into 4 contiguous arenas (13 layers each for 52 layers) for low KFD map count.
  const int n_groups = std::min(4, g.layers);
  dw.layer_arenas.resize(size_t(n_groups));
  dw.layers.resize(size_t(g.layers));
  const int q_dim = g.QDim(), kv_dim = g.KvDim();

  auto layer_bytes = [&](int l) -> size_t {
    const std::string lp = kp + "layers." + std::to_string(l) + ".";
    size_t b = CheckedMulBytes(4, Align256(CheckedMulBytes(size_t(g.hidden), sizeof(float))));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "self_attn.q_proj", g.hidden, q_dim, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "self_attn.k_proj", g.hidden, kv_dim, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "self_attn.v_proj", g.hidden, kv_dim, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "self_attn.gate_proj", g.hidden, q_dim, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "self_attn.o_proj", q_dim, g.hidden, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "mlp.gate_proj", g.hidden, g.intermediate, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "mlp.up_proj", g.hidden, g.intermediate, exl3));
    b = CheckedAddBytes(b, EstimateLinearBytes(ck, lp + "mlp.down_proj", g.intermediate, g.hidden, exl3));
    return b;
  };

  for (int grp = 0; grp < n_groups; ++grp) {
    const int l0 = (grp * g.layers) / n_groups;
    const int l1 = ((grp + 1) * g.layers) / n_groups;
    size_t grp_bytes = 0;
    for (int l = l0; l < l1; ++l) grp_bytes = CheckedAddBytes(grp_bytes, layer_bytes(l));
    if (check) check(grp_bytes);
    dw.layer_arenas[size_t(grp)] = DeviceArena(grp_bytes);
    dw.total_weight_bytes += dw.layer_arenas[size_t(grp)].capacity;
    DeviceArena& arena = dw.layer_arenas[size_t(grp)];
    for (int l = l0; l < l1; ++l) {
      const std::string lp = kp + "layers." + std::to_string(l) + ".";
      auto& dl = dw.layers[size_t(l)];
      dl.is_full = g.IsFullAttn(l);
      dl.use_rope = g.UsesRope(l);
      dl.input_norm = arena.UploadVector(detail::ReadFloatTensorF32(ck, lp + "input_layernorm.weight"));
      dl.post_attn_norm = arena.UploadVector(detail::ReadFloatTensorF32(ck, lp + "post_attention_layernorm.weight"));
      dl.pre_ffn_norm = arena.UploadVector(detail::ReadFloatTensorF32(ck, lp + "pre_feedforward_layernorm.weight"));
      dl.post_ffn_norm = arena.UploadVector(detail::ReadFloatTensorF32(ck, lp + "post_feedforward_layernorm.weight"));
      const int qkvg_out = 2 * q_dim + 2 * kv_dim;
      const int mlp_gu_out = 2 * g.intermediate;
      dl.q_proj = UploadCheckpointLinear(ck, arena, lp + "self_attn.q_proj", g.hidden, q_dim, exl3, false, qkvg_out);
      dl.k_proj = UploadCheckpointLinear(ck, arena, lp + "self_attn.k_proj", g.hidden, kv_dim, exl3, false, qkvg_out);
      dl.v_proj = UploadCheckpointLinear(ck, arena, lp + "self_attn.v_proj", g.hidden, kv_dim, exl3, false, qkvg_out);
      dl.gate_proj = UploadCheckpointLinear(ck, arena, lp + "self_attn.gate_proj", g.hidden, q_dim, exl3, false, qkvg_out);
      dl.o_proj = UploadCheckpointLinear(ck, arena, lp + "self_attn.o_proj", q_dim, g.hidden, exl3, false, g.hidden);
      dl.mlp_gate = UploadCheckpointLinear(ck, arena, lp + "mlp.gate_proj", g.hidden, g.intermediate, exl3, false, mlp_gu_out);
      dl.mlp_up = UploadCheckpointLinear(ck, arena, lp + "mlp.up_proj", g.hidden, g.intermediate, exl3, false, mlp_gu_out);
      dl.mlp_down = UploadCheckpointLinear(ck, arena, lp + "mlp.down_proj", g.intermediate, g.hidden, exl3, false, g.hidden);
    }
  }
  return dw;
}

// ---- DFlash 2 Device Weights (supports BOTH EXL3 mul1 and dense BF16/F16/F32 drafters) --------

struct MuseDFlashDeviceLayer {
  const uint16_t* attn_conv_base = nullptr;  // BF16 [2, conv_taps, D]
  const uint16_t* attn_conv_proj = nullptr;  // BF16 [NC, D]
  const uint16_t* input_norm = nullptr;      // BF16 [D]
  const uint16_t* mlp_conv_base = nullptr;   // BF16 [2, conv_taps, D]
  const uint16_t* mlp_conv_proj = nullptr;   // BF16 [NC, D]
  const uint16_t* post_attn_norm = nullptr;  // BF16 [D]
  const uint16_t* q_norm = nullptr;          // BF16 [HD]
  const uint16_t* k_norm = nullptr;          // BF16 [HD]
  MuseLinearRef q_proj, k_proj, v_proj, o_proj;
  MuseLinearRef gate_proj, up_proj, down_proj;
};

struct MuseDFlashDeviceWeights {
  MuseGlimmerDFlashGeometry geom;
  PackFormat format = PackFormat::kDenseBf16;
  DeviceArena arena;
  const uint16_t* sel_hidden_proj = nullptr;  // BF16 [R, D]
  const uint16_t* sel_pred = nullptr;         // BF16 [V, R]
  const uint16_t* sel_succ = nullptr;         // BF16 [V, R]
  MuseLinearRef fc;                           // [D, FeatureWidth] EXL3 or BF16
  const uint16_t* hidden_norm = nullptr;      // BF16 [D]
  const uint16_t* norm = nullptr;             // BF16 [D]
  std::vector<MuseDFlashDeviceLayer> layers;
};

inline std::unique_ptr<MuseDFlashDeviceWeights> LoadDFlashDeviceWeights(const std::string& dir,
                                                                        const MuseGlimmerGeometry& target,
                                                                        const std::function<void(size_t)>& check = {}) {
  const MuseGlimmerDFlashGeometry g = ParseDFlashConfigJson(dir + "/config.json", target);
  if (g.head_dim > 128 || (g.head_dim % 32) != 0 || g.selector_rank > 256 || (g.FeatureWidth() % 4) != 0) {
    throw std::invalid_argument(
        "muse_glimmer dflash GPU: unsupported geometry (requires head_dim in {32,64,96,128}, selector_rank<=256, FeatureWidth%4==0)");
  }
  const std::string path = dir + "/model.safetensors";
  const ValidatedDFlashPack vf = OpenAndValidateDFlashPack(path, g);
  const DFlashSafetensorsHeader& h = vf.header;
  const int fd = vf.fd.fd;
  const int64_t D = g.hidden, R = g.selector_rank, V = g.vocab, HD = g.head_dim, NC = g.ConvProjOut();

  auto est_lin = [&](const std::string& prefix, int in_d, int out_d) -> size_t {
    if (h.tensors.find(prefix + ".trellis") != h.tensors.end()) {
      const Exl3LinearMeta m = dflash_detail::ValidateExl3(h, fd, prefix, in_d, out_d);
      if (!IsSupportedGpuExl3K(m.k)) {
        throw std::runtime_error("muse_glimmer dflash: unsupported GPU EXL3 K=" + std::to_string(m.k));
      }
      return Exl3MatrixBytes(m.in_dim, m.out_dim, m.k);
    }
    return Align256(CheckedMul3(size_t(out_d), size_t(in_d), sizeof(uint16_t)));
  };

  size_t total = 0;
  total = CheckedAddBytes(total, Align256(CheckedMul3(size_t(g.selector_rank), size_t(g.hidden), sizeof(uint16_t))));
  total = CheckedAddBytes(total, CheckedMulBytes(2, Align256(CheckedMul3(size_t(g.vocab), size_t(g.selector_rank), sizeof(uint16_t)))));
  total = CheckedAddBytes(total, CheckedMulBytes(2, Align256(CheckedMulBytes(size_t(g.hidden), sizeof(uint16_t)))));
  total = CheckedAddBytes(total, est_lin("fc", g.FeatureWidth(), g.hidden));
  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const size_t conv_base_b = Align256(CheckedMul3(2, CheckedMulBytes(size_t(g.conv_taps), size_t(g.hidden)), sizeof(uint16_t)));
    total = CheckedAddBytes(total, CheckedMulBytes(2, conv_base_b));
    total = CheckedAddBytes(total, CheckedMulBytes(2, Align256(CheckedMul3(size_t(g.ConvProjOut()), size_t(g.hidden), sizeof(uint16_t)))));
    total = CheckedAddBytes(total, CheckedMulBytes(2, Align256(CheckedMulBytes(size_t(g.hidden), sizeof(uint16_t)))));
    total = CheckedAddBytes(total, CheckedMulBytes(2, Align256(CheckedMulBytes(size_t(g.head_dim), sizeof(uint16_t)))));
    total = CheckedAddBytes(total, est_lin(p + "self_attn.q_proj", g.hidden, g.QDim()));
    total = CheckedAddBytes(total, est_lin(p + "self_attn.k_proj", g.hidden, g.KvDim()));
    total = CheckedAddBytes(total, est_lin(p + "self_attn.v_proj", g.hidden, g.KvDim()));
    total = CheckedAddBytes(total, est_lin(p + "self_attn.o_proj", g.QDim(), g.hidden));
    total = CheckedAddBytes(total, est_lin(p + "mlp.gate_proj", g.hidden, g.intermediate));
    total = CheckedAddBytes(total, est_lin(p + "mlp.up_proj", g.hidden, g.intermediate));
    total = CheckedAddBytes(total, est_lin(p + "mlp.down_proj", g.intermediate, g.hidden));
  }

  auto w = std::make_unique<MuseDFlashDeviceWeights>();
  w->geom = g;
  w->format = vf.summary.format;
  if (check) check(total);
  w->arena = DeviceArena(total);

  auto up_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape) -> const uint16_t* {
    return w->arena.UploadVector(dflash_detail::ReadFloatAsBf16(h, fd, name, shape));
  };
  auto up_lin = [&](const std::string& prefix, int in_d, int out_d, int group_out_d = 0) -> MuseLinearRef {
    if (h.tensors.find(prefix + ".trellis") != h.tensors.end()) {
      const Exl3LinearMeta m = dflash_detail::ValidateExl3(h, fd, prefix, in_d, out_d);
      const size_t n_tiles = CheckedMulBytes(size_t(m.in_dim / 16), size_t(m.out_dim / 16));
      const size_t t_bytes = CheckedMul3(n_tiles, size_t(crucible::TileDwords(m.k)), sizeof(uint32_t));
      std::vector<uint8_t> raw(t_bytes);
      std::vector<uint16_t> suh(size_t(m.in_dim)), svh(size_t(m.out_dim));
      const st::TensorInfo tr = dflash_detail::Require(h, prefix + ".trellis");
      const st::TensorInfo suh_ti = dflash_detail::Require(h, prefix + ".suh");
      const st::TensorInfo svh_ti = dflash_detail::Require(h, prefix + ".svh");
      const size_t suh_bytes = CheckedMulBytes(suh.size(), sizeof(uint16_t));
      const size_t svh_bytes = CheckedMulBytes(svh.size(), sizeof(uint16_t));
      if (tr.end - tr.begin != raw.size() || suh_ti.end - suh_ti.begin != suh_bytes ||
          svh_ti.end - svh_ti.begin != svh_bytes) {
        throw std::runtime_error("muse_glimmer dflash: byte size mismatch on EXL3 " + prefix);
      }
      dflash_detail::PreadExact(fd, tr.begin, raw.data(), raw.size(), prefix + ".trellis");
      dflash_detail::PreadExact(fd, suh_ti.begin, suh.data(), suh_bytes, prefix + ".suh");
      dflash_detail::PreadExact(fd, svh_ti.begin, svh.data(), svh_bytes, prefix + ".svh");
      const int front_s = SelectMuseFrontSplits(m.in_dim, group_out_d > 0 ? group_out_d : m.out_dim, m.k);
      return UploadExl3Linear(w->arena, raw.data(), suh.data(), svh.data(), m.in_dim, m.out_dim, m.k, front_s);
    }
    MuseLinearRef ref{};
    ref.in_dim = in_d;
    ref.out_dim = out_d;
    ref.k = 0;
    ref.bf16_w = up_bf16(prefix + ".weight", {out_d, in_d});
    return ref;
  };

  w->sel_hidden_proj = up_bf16("candidate_selector.hidden_projection.weight", {R, D});
  w->sel_pred = up_bf16("candidate_selector.predecessor_codebook", {V, R});
  w->sel_succ = up_bf16("candidate_selector.successor_codebook", {V, R});
  w->hidden_norm = up_bf16("hidden_norm.weight", {D});
  w->norm = up_bf16("norm.weight", {D});
  w->fc = up_lin("fc", g.FeatureWidth(), g.hidden, g.hidden);
  w->layers.resize(size_t(g.layers));
  const int df_qkv_out = g.QDim() + 2 * g.KvDim();
  const int df_gu_out = 2 * g.intermediate;
  for (int l = 0; l < g.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    auto& L = w->layers[size_t(l)];
    L.attn_conv_base = up_bf16(p + "attention_conv.base_kernel", {2, g.conv_taps, D});
    L.attn_conv_proj = up_bf16(p + "attention_conv.kernel_projection.weight", {NC, D});
    L.input_norm = up_bf16(p + "input_layernorm.weight", {D});
    L.mlp_conv_base = up_bf16(p + "mlp_conv.base_kernel", {2, g.conv_taps, D});
    L.mlp_conv_proj = up_bf16(p + "mlp_conv.kernel_projection.weight", {NC, D});
    L.post_attn_norm = up_bf16(p + "post_attention_layernorm.weight", {D});
    L.q_norm = up_bf16(p + "self_attn.q_norm.weight", {HD});
    L.k_norm = up_bf16(p + "self_attn.k_norm.weight", {HD});
    L.q_proj = up_lin(p + "self_attn.q_proj", g.hidden, g.QDim(), df_qkv_out);
    L.k_proj = up_lin(p + "self_attn.k_proj", g.hidden, g.KvDim(), df_qkv_out);
    L.v_proj = up_lin(p + "self_attn.v_proj", g.hidden, g.KvDim(), df_qkv_out);
    L.o_proj = up_lin(p + "self_attn.o_proj", g.QDim(), g.hidden, g.hidden);
    L.gate_proj = up_lin(p + "mlp.gate_proj", g.hidden, g.intermediate, df_gu_out);
    L.up_proj = up_lin(p + "mlp.up_proj", g.hidden, g.intermediate, df_gu_out);
    L.down_proj = up_lin(p + "mlp.down_proj", g.intermediate, g.hidden, g.hidden);
  }
  return w;
}

using GpuVisionWeights = VisionWeights<MuseLinearRef, const float*>;

struct VisionDeviceWeights {
  std::vector<DeviceArena> arenas;
  GpuVisionWeights tower;
  size_t bytes = 0;
};

inline std::unique_ptr<VisionDeviceWeights> UploadVisionCheckpoint(
    st::Checkpoint& ck, const VisionGeometry& v, const std::function<void(size_t)>& check = {}) {
  ValidateVisionPack(ck, v);
  st::NoMappedReads no_maps(ck);
  auto device = std::make_unique<VisionDeviceWeights>();
  // Split large dense towers at tensor boundaries. Keep each KFD allocation below 1 GiB.
  std::vector<size_t> capacities{0};
  auto reserve = [&](size_t bytes) {
    if (CheckedAddBytes(capacities.back(), bytes) > (size_t(1) << 30)) capacities.push_back(0);
    capacities.back() = CheckedAddBytes(capacities.back(), bytes);
    device->bytes = CheckedAddBytes(device->bytes, bytes);
    return 0;
  };
  auto half = [&](const std::string& name) {
    return ck.Has(name + ".weight") && ck.Info(name + ".weight").dtype == "F16";
  };
  ReadVisionSchema<VisionWeights<int, int>>(v, [&](const std::string& name, int in, int out) {
    if (in <= 0 || out <= 0) throw std::invalid_argument("muse_glimmer: invalid vision linear dims");
    if (half(name)) return reserve(Align256(CheckedMul3(size_t(in), size_t(out), sizeof(float))));
    return reserve(EstimateLinearBytes(ck, name, in, out, ck.Has(name + ".trellis")));
  }, [&](const std::string&, const std::vector<int64_t>& shape) {
    if (shape.empty() || shape.front() <= 0 || shape.back() <= 0) {
      throw std::invalid_argument("muse_glimmer: invalid vision tensor shape");
    }
    return reserve(Align256(CheckedMul3(size_t(shape.front()), size_t(shape.size() == 1 ? 1 : shape.back()), sizeof(float))));
  });
  if (check) check(device->bytes);
  for (auto size : capacities) device->arenas.emplace_back(size);
  size_t part = 0;
  auto next = [&]() -> DeviceArena& {
    const auto& current = device->arenas.at(part);
    if (current.offset == current.capacity) ++part;
    return device->arenas.at(part);
  };
  device->tower = ReadVisionSchema<GpuVisionWeights>(v, [&](const std::string& name, int in, int out) {
    if (!half(name)) return UploadCheckpointLinear(ck, next(), name, in, out, ck.Has(name + ".trellis"));
    // Preserve the FP16 patch weights exactly instead of rounding them through BF16.
    MuseLinearRef ref{.in_dim = in, .out_dim = out};
    ref.dense_w = next().UploadVector(detail::ReadFloatTensorF32(ck, name + ".weight"));
    return ref;
  }, [&](const std::string& name, const std::vector<int64_t>&) {
    return next().UploadVector(detail::ReadFloatTensorF32(ck, name));
  });
  return device;
}

}  // namespace crucible::muse_glimmer
