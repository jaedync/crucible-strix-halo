// CPU-only validation must finish before device allocation or tensor conversion.
#pragma once
#include <algorithm>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../../exl3/safetensors.h"
#include "../../exl3/decode_support.h"
#include "../../exl3/embed_trellis.h"
#include "bf16_half.h"
#include "geometry.h"
#include "load_plan.h"

namespace crucible {

// Returns the matrix width K (TrellisK: a half width as its code 10 KA + 5). Only routed experts
// (expert = true) may have a half width.
inline int ValidateLinear(st::Checkpoint& ck, const std::string& p, int I, int O, bool expert = false) {
  const std::string name = p + ".trellis";
  const auto& ti = ck.Info(name);
  const int K = ti.shape.size() == 3 ? TrellisK(ti.shape[2]) : 0;
  if (K == 0 || !(expert ? LoadableExpertK(K) : LoadableDecodeK(K))) {
    std::string supported;
    for (const int k : kSupportedDecodeK) supported += (supported.empty() ? "" : ",") + std::to_string(k);
    for (const int k : kWideDecodeK) supported += "," + std::to_string(k);
    std::string half;
    for (const int k : kHalfDecodeK) half += (half.empty() ? "" : ",") + KName(k);
    ck.Error(name, "supported K values are " + supported + " (routed experts also " + half +
                       "); other fractional widths are not supported");
  }
  ck.Require(name, {"I16"}, {I / 16, O / 16, WidthHalves(K) * 8});
  ck.Require(p + ".suh", {"F16"}, {I});
  ck.Require(p + ".svh", {"F16"}, {O});
  ck.Require(p + ".mul1", {"I32"}, {});
  if (ck.Has(p + ".mcg")) ck.Error(p + ".mcg", "only the mul1 codebook is supported");
  uint32_t marker;
  ck.ReadBytes(p + ".mul1", &marker, sizeof(marker));
  if (marker != 0x83DCD12D) ck.Error(p + ".mul1", "unsupported mul1 codebook constant");
  return K;
}

// The text that stops a --vision start on a checkpoint that stores the vision tower as plain HF tensors.
// For Flash-Next, the EXL3 tower of the stock weights is the file vision_k6.safetensors of the quantized repo. The Qwen4
// towers have another output width. rust/crucible-server/src/vision/mod.rs has the same texts.
inline std::string VisionTowerMissingText() {
  return "this checkpoint stores the vision tower as plain BF16 tensors (for example model.visual.blocks.0.attn.qkv.weight), "
         "and the engine runs the EXL3 tower. "
#ifdef QWEN4_MODEL_TARGET
         "Put the EXL3 tower of this model in the model folder as vision_k6.safetensors: "
         "docs/QWEN4.md shows how to make the file for Qwen4-35B-A3B. The Qwen3.8-Flash-Next tower does not fit. "
#else
         "Put the file vision_k6.safetensors in the model folder: "
         "hf download turboderp/Qwen3.8-Flash-Next-exl3 vision_k6.safetensors --revision 4.05bpw_h6_ng6 --local-dir <model folder>. "
#endif
         "The images are exact only when the weights of the HF tower are the stock weights; the engine does not compare them";
}

// True for a tower of plain HF tensors with no EXL3 tower beside it.
inline bool VisionTowerIsHf(st::Checkpoint& ck, const std::string& P) {
  return !ck.Has(P + "blocks.0.attn.q_proj.trellis") && ck.Has(P + "blocks.0.attn.qkv.weight");
}

// Empty when the tower can run. Reads the index only (no tensor header), so the server can ask before it loads the model.
inline std::string VisionTowerFault(const std::string& dir) {
  if (std::filesystem::exists(std::filesystem::path(dir) / "vision_k6.safetensors")) return "";
  st::Checkpoint ck(dir);
  return VisionTowerIsHf(ck, "model.visual.") ? VisionTowerMissingText() : "";
}

// The vision tower: fixed geometry and one EXL3 width for every linear.
inline void ValidateVision(st::Checkpoint& ck, const std::string& P) {
  if (VisionTowerIsHf(ck, P)) ck.Error(P + "blocks.0.attn.qkv.weight", VisionTowerMissingText());
  int k = 0;
  auto VisionHalf = [&](const std::string& n, const std::vector<int64_t>& shape) {
    if (ck.Require(n, {"F16", "BF16"}, shape).dtype == "BF16") ReadHalfTensor(ck, n);
  };
  auto lin = [&](const std::string& n, int I, int O) {
    const int kn = ValidateLinear(ck, n, I, O);
    if (k && kn != k) ck.Error(n + ".trellis", "every vision linear must use the same EXL3 width");
    if (kn < 3 || kn > 8) ck.Error(n + ".trellis", "vision GEMMs need EXL3 K3..8");
    k = kn;
    VisionHalf(n + ".bias", {O});
  };
  // The patch embedding and the biases are F16 for the kernels. A BF16 tensor is converted once at load
  // (Loader::Concat16); this check reads it first, so a value that does not fit in F16 stops the load here.
  VisionHalf(P + "patch_embed.proj.weight", {1152, 3, 2, 16, 16});
  VisionHalf(P + "patch_embed.proj.bias", {1152});
  ck.Require(P + "pos_embed.weight", {"F16", "BF16"}, {2304, 1152});
  for (int i = 0; i < 27; ++i) {
    const std::string B = P + "blocks." + std::to_string(i) + ".";
    for (const char* n : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"}) lin(B + n, 1152, 1152);
    lin(B + "mlp.linear_fc1", 1152, 4352);
    lin(B + "mlp.linear_fc2", 4352, 1152);
    for (const char* n : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"})
      ck.Require(B + n, {"F16", "BF16"}, {1152});
  }
  lin(P + "merger.linear_fc1", 4608, 4608);
  lin(P + "merger.linear_fc2", 4608, kHidden);
  ck.Require(P + "merger.norm.weight", {"F16", "BF16"}, {1152});
  ck.Require(P + "merger.norm.bias", {"F16", "BF16"}, {1152});
}

// Only the Qwen4 build runs a checkpoint of BF16 linears and FP8 experts.
inline bool CheckpointIsNativeFp8Bf16([[maybe_unused]] const st::Checkpoint& ck) {
#ifdef QWEN4_MODEL_TARGET
  return !ck.Has("model.language_model.layers.0.linear_attn.in_proj_qkv.trellis") &&
         ck.Has("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
#else
  return false;
#endif
}

// True when mtp.layers.0 uses native BF16 dense + FP8 128x128 MoE weights (either a native FP8
// checkpoint or a mixed Qwen4 EXL3 checkpoint paired with an official BF16/FP8 mtp4.safetensors).
inline bool MtpLayerIsNativeFp8Bf16(const st::Checkpoint& ck) {
  if (CheckpointIsNativeFp8Bf16(ck)) return true;
#ifdef QWEN4_MODEL_TARGET
  return !ck.Has("mtp.layers.0.self_attn.q_proj.trellis") &&
         (ck.Has("mtp.layers.0.self_attn.q_proj.weight") ||
          ck.Has("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"));
#else
  return false;
#endif
}

inline void ValidateBf16Linear(st::Checkpoint& ck, const std::string& p, int I, int O) {
  ck.Require(p + ".weight", {"BF16"}, {O, I});
}

inline void ValidateFp8ExpertLinear(st::Checkpoint& ck, const std::string& p, int I, int O) {
  ck.Require(p + ".weight", {"F8_E4M3"}, {O, I});
  const int go = (O + 127) / 128;
  const int gi = (I + 127) / 128;
  ck.Require(p + ".weight_scale_inv", {"F32", "BF16", "F16"}, {go, gi});
}

inline void ValidateHc(st::Checkpoint& ck, const std::string& p, bool inject) {
  ck.Require(p + "hc_norm.weight", {"F16", "BF16"}, {kWide});
  ck.Require(p + "input_mix_weight_down.weight", {"F16", "BF16"}, {kRank, kWide});
  ck.Require(p + "input_mix_weight_up.weight", {"F16", "BF16"}, {kWide, kRank});
  if (inject) ck.Require(p + "block_inject_weight.weight", {"F16", "BF16"}, {kStreams, kWide});
}

inline void ValidateLayer(st::Checkpoint& ck, const std::string& p, bool attn, bool native_fp8_bf16 = false) {
  ValidateHc(ck, p + "attn_hyper_connection.", true);
  ValidateHc(ck, p + "mlp_hyper_connection.", true);
  if (attn) {
    const std::string a = p + "self_attn.";
    if (native_fp8_bf16) {
      ValidateBf16Linear(ck, a + "q_proj", kHidden, kQsaQWidth);
      ValidateBf16Linear(ck, a + "k_proj", kHidden, kQsaKvWidth);
      ValidateBf16Linear(ck, a + "v_proj", kHidden, kQsaKvWidth);
      ValidateBf16Linear(ck, a + "indexer.index_qk_proj", kHidden, kQsaIdxWidth);
      ValidateBf16Linear(ck, a + "o_proj", kQsaOutWidth, kHidden);
    } else {
      ValidateLinear(ck, a + "q_proj", kHidden, kQsaQWidth);
      ValidateLinear(ck, a + "k_proj", kHidden, kQsaKvWidth);
      ValidateLinear(ck, a + "v_proj", kHidden, kQsaKvWidth);
      ValidateLinear(ck, a + "indexer.index_qk_proj", kHidden, kQsaIdxWidth);
      ValidateLinear(ck, a + "o_proj", kQsaOutWidth, kHidden);
    }
    ck.Require(a + "q_norm.weight", {"F16", "BF16"}, {kHeadDim});
    ck.Require(a + "k_norm.weight", {"F16", "BF16"}, {kHeadDim});
    ck.Require(a + "indexer.q_layernorm.weight", {"F16", "BF16"}, {kIdxDim});
    ck.Require(a + "indexer.k_layernorm.weight", {"F16", "BF16"}, {kIdxDim});
  } else {
    const std::string g = p + "linear_attn.";
    if (native_fp8_bf16) {
      ValidateBf16Linear(ck, g + "in_proj_qkv", kHidden, kGdnQkvWidth);
      ValidateBf16Linear(ck, g + "in_proj_z", kHidden, kGdnValueWidth);
      ValidateBf16Linear(ck, g + "out_proj", kGdnValueWidth, kHidden);
    } else {
      ValidateLinear(ck, g + "in_proj_qkv", kHidden, kGdnQkvWidth);
      ValidateLinear(ck, g + "in_proj_z", kHidden, kGdnValueWidth);
      ValidateLinear(ck, g + "out_proj", kGdnValueWidth, kHidden);
    }
    ck.Require(g + "in_proj_a.weight", {"F16", "BF16"}, {kGdnHeads, kHidden});
    ck.Require(g + "in_proj_b.weight", {"F16", "BF16"}, {kGdnHeads, kHidden});
    ck.Require(g + "conv1d.weight", {"F16", "BF16"}, {kGdnQkvWidth, 1, 4});
    ck.Require(g + "A_log", {"F16", "BF16", "F32"}, {kGdnHeads});
    ck.Require(g + "dt_bias", {"F16", "BF16", "F32"}, {kGdnHeads});
    ck.Require(g + "norm.weight", {"F16", "BF16", "F32"}, {kGdnDim});
  }
  const std::string m = p + "mlp.";
  ck.Require(m + "gate.weight", {"F16", "BF16"}, {kExperts, kHidden});
  ck.Require(m + "shared_expert_gate.weight", {"F16", "BF16"}, {1, kHidden});
  if (native_fp8_bf16) {
    ValidateBf16Linear(ck, m + "shared_expert.gate_proj", kHidden, kMoeInter);
    ValidateBf16Linear(ck, m + "shared_expert.up_proj", kHidden, kMoeInter);
    ValidateBf16Linear(ck, m + "shared_expert.down_proj", kMoeInter, kHidden);
    for (int e = 0; e < kExperts; ++e) {
      const std::string ep = m + "experts." + std::to_string(e) + ".";
      ValidateFp8ExpertLinear(ck, ep + "gate_proj", kHidden, kMoeInter);
      ValidateFp8ExpertLinear(ck, ep + "up_proj", kHidden, kMoeInter);
      ValidateFp8ExpertLinear(ck, ep + "down_proj", kMoeInter, kHidden);
    }
    return;
  }
  // MoeFusedKernel<R, KR> (moe_rows.h) runs uniform routed width KR (3 or 4) with shared width KR + 2.
  // MoeFusedKernelWide runs all other entries in kSupportedMoeWidths, including uniform K4+5/K2.5+5/K4+4
  // and split routed gate/up vs down widths (e.g. K3/K5+K8, K3.5/K5+K8).
  const std::string e0_gu = m + "experts.0.gate_proj";
  const std::string e0_dn = m + "experts.0.down_proj";
  const int kr_gu = ValidateLinear(ck, e0_gu, kHidden, kMoeInter, true);
  const int kr_dn = ValidateLinear(ck, e0_dn, kMoeInter, kHidden, true);
  std::string pairs;
  bool routed = false;
  for (const MoeWidths& w : kSupportedMoeWidths) {
    const std::string tag = w.UniformRouted() ? KName(w.kr) + "+" + KName(w.ks)
                                              : KName(w.kr) + "/" + KName(w.kr_dn) + "+" + KName(w.ks);
    pairs += (pairs.empty() ? "" : ", ") + tag;
    routed = routed || (w.kr == kr_gu && w.kr_dn == kr_dn);
  }
  const std::string routed_desc =
      kr_gu == kr_dn ? "K" + KName(kr_gu) : "K" + KName(kr_gu) + "/K" + KName(kr_dn);
  if (!routed)
    ck.Error((kr_gu == kr_dn ? e0_gu : e0_dn) + ".trellis",
             "routed experts of " + routed_desc +
                 " are not supported on this engine (routed+shared K: " + pairs + ")");
  int ks0 = -1;
  for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
    const bool down = proj == "down_proj";
    const std::string sp = m + "shared_expert." + proj;
    const int ks = ValidateLinear(ck, sp, down ? kMoeInter : kHidden, down ? kHidden : kMoeInter);
    if (!SupportedMoeWidths(MoeWidths::Split(kr_gu, kr_dn, ks)))
      ck.Error(sp + ".trellis", "a K" + KName(ks) + " shared expert with " + routed_desc +
                                    " routed experts is not supported on this engine (routed+shared K: " + pairs + ")");
    if (ks0 < 0) ks0 = ks;
    else if (ks != ks0)
      ck.Error(sp + ".trellis", "all shared expert projections require one K on this engine");
  }
  for (int e = 0; e < kExperts; ++e) {
    const std::string ep = m + "experts." + std::to_string(e) + ".";
    for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
      const bool down = proj == "down_proj";
      const int want = down ? kr_dn : kr_gu;
      if (ValidateLinear(ck, ep + proj, down ? kMoeInter : kHidden, down ? kHidden : kMoeInter, true) != want)
        ck.Error(ep + proj + ".trellis",
                 down ? "all routed expert down projections require one K on this engine"
                      : "all routed expert gate/up projections require one K on this engine");
    }
  }
}

inline void ValidatePle(st::Checkpoint& ck, const std::string& p) {
  ck.Require(p + "key_proj.weight", {"F16", "BF16"}, {kWide, kHidden});
  ck.Require(p + "value_proj.weight", {"F16", "BF16"}, {kHidden, kHidden});
  for (const std::string norm : {"norm_key", "norm_query", "norm_conv"})
    ck.Require(p + norm + ".weight", {"F16", "BF16"}, {kWide});
  ck.Require(p + "conv1d.weight", {"F16", "BF16"}, {kWide, 1, 4});
  const std::string pe = p + "ple_embedding.";
  const std::string n = pe + "ngram_embedding.";
  const bool qwen4_meta = ck.Has(pe + "layer_multipliers");
  const std::string mult_name = qwen4_meta ? (pe + "layer_multipliers") : (n + "layer_multipliers");
  const std::string vocab_name = qwen4_meta ? (pe + "ngram_heads_vocab_sizes") : (n + "head_vocab_sizes");
  const std::string off_name = qwen4_meta ? (pe + "ngram_heads_offsets") : (n + "head_offsets");
  ck.Require(mult_name, {"I64"}, {3});
  ck.Require(vocab_name, {"I64"}, {kPleHeads});
  ck.Require(off_name, {"I64"}, {kPleHeads});
  if (ck.Has(n + "head_bias")) ck.Require(n + "head_bias", {"F16", "BF16"}, {kPleHeads, kPleRowDim});

  int64_t rows = 0;
  // (1) EXL3 trellis table/shards. The Qwen4 build also takes (2) FP8 shards + weight_scale and (3) BF16 shards.
  const bool has_exl3 = ck.Has(n + "trellis") || ck.Has(n + "shard_0.trellis");
  if (has_exl3) {
    if (!qwen4_meta && !ck.Has(n + "head_bias")) ck.Error(n + "head_bias", "EXL3 PLE table requires head_bias");
    std::vector<std::string> tables;
    if (ck.Has(n + "trellis")) tables.push_back(n + "trellis");
    else
      for (int shard = 0; ck.Has(n + "shard_" + std::to_string(shard) + ".trellis"); ++shard)
        tables.push_back(n + "shard_" + std::to_string(shard) + ".trellis");
    for (const std::string& name : tables) {
      const auto& ti = ck.Info(name);
      if (ti.shape.size() != 2 || ti.shape[0] <= 0 || PleRowK(ti.shape[1]) == 0)
        ck.Error(name, "PLE gather requires nonempty 4-, 5-, 6- or 8-bit rows on this engine");
      // The host table and the gather kernel step through all shards with one row size.
      if (ti.shape[1] != ck.Info(tables[0]).shape[1]) ck.Error(name, "a PLE table in shards needs one row width");
      ck.Require(name, {"I16"}, ti.shape);
      if (rows > std::numeric_limits<int64_t>::max() - ti.shape[0]) ck.Error(name, "PLE row count overflow");
      rows += ti.shape[0];
      if (uint64_t(rows) > (std::numeric_limits<size_t>::max() - 255) / (size_t(ti.shape[1]) * 2))
        ck.Error(name, "PLE table byte count exceeds the host address space");
    }
  } else {
#ifdef QWEN4_MODEL_TARGET
    std::vector<std::string> tables;
    if (ck.Has(n + "weight")) tables.push_back(n + "weight");
    else
      for (int shard = 0; ck.Has(n + "shard_" + std::to_string(shard) + ".weight"); ++shard)
        tables.push_back(n + "shard_" + std::to_string(shard) + ".weight");
    if (tables.empty()) ck.Error(n + "shard_0.weight", "required PLE table is missing");
    const std::string dtype = ck.Info(tables[0]).dtype;
    if (dtype != "F8_E4M3" && dtype != "BF16")
      ck.Error(tables[0], "native PLE table requires F8_E4M3 or BF16 shards, got " + dtype);
    if (dtype == "F8_E4M3") {
      const auto& sc = ck.Info(n + "weight_scale");
      if (sc.dtype != "F32" && sc.dtype != "BF16" && sc.dtype != "F16")
        ck.Error(n + "weight_scale", "PLE weight_scale must be F32, BF16, or F16");
      for (const int64_t d : sc.shape)
        if (d != 1) ck.Error(n + "weight_scale", "PLE weight_scale must be a scalar tensor");
    }
    for (const std::string& name : tables) {
      const auto& ti = ck.Info(name);
      if (ti.shape.size() != 2 || ti.shape[0] <= 0 || ti.shape[1] != kPleRowDim)
        ck.Error(name, "PLE shard shape must be [rows, " + std::to_string(kPleRowDim) + "]");
      ck.Require(name, {dtype}, ti.shape);
      if (rows > std::numeric_limits<int64_t>::max() - ti.shape[0]) ck.Error(name, "PLE row count overflow");
      rows += ti.shape[0];
      if (uint64_t(rows) > (std::numeric_limits<size_t>::max() - 255) / (size_t(kPleRowDim) * st::DtypeBytes(dtype)))
        ck.Error(name, "PLE table byte count exceeds the host address space");
    }
#else
    ck.Error(n + "shard_0.trellis", "required PLE table is missing");
#endif
  }
  if (!rows) ck.Error(n + "shard_0.trellis", "required PLE table is missing");
  int64_t vocab[kPleHeads], offsets[kPleHeads];
  ck.ReadBytes(vocab_name, vocab, sizeof(vocab));
  ck.ReadBytes(off_name, offsets, sizeof(offsets));
  for (int h = 0; h < kPleHeads; ++h) {
    if (vocab[h] <= 0) ck.Error(vocab_name, "PLE moduli must be positive");
    if (offsets[h] < 0 || offsets[h] > rows || vocab[h] > rows - offsets[h])
      ck.Error(off_name, "PLE head range exceeds the packed table");
  }
}

// CRUCIBLE_PLE_BF16: the n-gram table of the original weights, one BF16 tensor [rows][kPleRowDim]
// (tools/ngram16/convert.py). Global row r of the pack's table is row r of this tensor.
constexpr size_t kPleBf16RowBytes = size_t(kPleRowDim) * 2;
struct PleBf16File {
  uint64_t offset = 0;  // absolute file offset of row 0
  int64_t rows = 0;
};

// The value that PleBf16GatherKernel writes for one BF16 word: the BF16 number rounded to fp16
// (round to nearest even, fp16 subnormals kept). Exact for |v| in [2^-14, 65504] and for 0.
// The CPU tests and the GPU check use it as the reference.
inline float PleBf16HostValue(uint16_t bits) {
  const uint32_t word = uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &word, sizeof(f));
  return float(_Float16(f));
}

// The BF16 table path, or null when the switch is unset or empty. The resident table has no BF16
// form: a device copy would take 102 GB.
inline const char* PleBf16Path(const char* value, bool ple_host) {
  if (!value || !*value) return nullptr;
  if (!ple_host) throw std::invalid_argument("CRUCIBLE_PLE_BF16 needs CRUCIBLE_PLE_HOST=1");
  return value;
}

// Checks the header with pread only: a mapping fault would read megabytes of rows, and a hash of
// the 102 GB file would take minutes. Throws std::runtime_error with the reason.
// out_fd: takes the open file that passed the check (the caller closes it), so the path is not opened again.
inline PleBf16File CheckPleBf16File(const std::string& path, const std::string& tensor, int64_t rows,
                                    int* out_fd = nullptr) {
  auto fail = [&](const std::string& reason) -> void {
    throw std::runtime_error("CRUCIBLE_PLE_BF16 file " + path + ": " + reason);
  };
  if (rows <= 0 || uint64_t(rows) > (std::numeric_limits<size_t>::max() - 255) / kPleBf16RowBytes)
    fail("a table of " + std::to_string(rows) + " rows has no valid row count");
  st::FdGuard file(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));  // the open of a FIFO must not wait
  if (file.Get() < 0) fail(std::string("cannot open: ") + std::strerror(errno));
  struct stat sb{};
  if (fstat(file.Get(), &sb) != 0 || !S_ISREG(sb.st_mode)) fail("not a regular file");
  if (sb.st_size < 0) fail("negative file size");
  const uint64_t size = uint64_t(sb.st_size);
  auto read_at = [&](void* dst, size_t n, uint64_t at) {
    auto* out = static_cast<uint8_t*>(dst);
    for (size_t done = 0; done < n;) {
      const ssize_t got = pread(file.Get(), out + done, n - done, off_t(at + done));
      if (got < 0 && errno == EINTR) continue;
      if (got <= 0) fail("short header read");
      done += size_t(got);
    }
  };
  if (size < 8) fail("shorter than a safetensors header");
  uint8_t len_bytes[8];
  read_at(len_bytes, 8, 0);
  uint64_t hlen = 0;
  for (int b = 0; b < 8; ++b) hlen |= uint64_t(len_bytes[b]) << (8 * b);
  if (hlen > size - 8 || hlen > st::kMaxHeaderBytes) fail("header length is not plausible");
  std::string header(size_t(hlen), '\0');
  read_at(header.data(), header.size(), 8);
  std::string name, dtype;
  std::vector<int64_t> shape, offsets;
  int tensors = 0;
  try {
    st::Scanner sc(header, path, true);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str(st::kMaxNameBytes);
      sc.Expect(':');
      if (key == "__metadata__") sc.Skip();
      else {
        ++tensors;
        name = key;
        sc.Expect('{');
        while (!sc.Peek('}')) {
          const std::string field = sc.Str(st::kMaxNameBytes);
          sc.Expect(':');
          if (field == "dtype") dtype = sc.Str(st::kMaxDtypeBytes);
          else if (field == "shape") shape = sc.IntArray(st::kMaxRank);
          else if (field == "data_offsets") offsets = sc.IntArray(st::kMaxRank);
          else sc.Skip();
          sc.Separator('}');
        }
        sc.Expect('}');
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
  } catch (const std::runtime_error& error) {
    fail(std::string("bad header: ") + error.what());
  }
  if (tensors != 1 || name != tensor) fail("want one tensor " + tensor);
  if (dtype != "BF16") fail("dtype is " + dtype + ", want BF16");
  if (shape != std::vector<int64_t>{rows, kPleRowDim})
    fail("shape does not match the pack's " + std::to_string(rows) + " rows of " + std::to_string(kPleRowDim));
  const uint64_t bytes = uint64_t(rows) * kPleBf16RowBytes;
  if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0] || uint64_t(offsets[1] - offsets[0]) != bytes)
    fail("data_offsets do not match the shape");
  const uint64_t data = 8 + hlen, begin = uint64_t(offsets[0]);
  // Exact size: a short file would end in SIGBUS at a row read, a longer one is not this table.
  if (begin > size - data || bytes != size - data - begin)
    fail("file size " + std::to_string(size) + " does not match the header");
  if (out_fd) *out_fd = file.Release();
  return {data + begin, rows};
}

inline void ValidateCheckpoint(st::Checkpoint& ck) {
  const bool native_fp8_bf16 = CheckpointIsNativeFp8Bf16(ck);
  // About 37,000 marker reads: through the mapping each one read up to 4 MB, and the
  // arena evicted those pages before the load read them again (1.55x the checkpoint).
  st::NoMappedReads small_reads_only(ck);
  // The markers are independent 4-byte reads; read them all at once on several threads.
  if (!native_fp8_bf16) ck.Prefetch(ck.NamesEndingWith(".mul1"));
  const std::string p = "model.language_model.";
  const std::string emb = p + "embed_tokens";
  if (!native_fp8_bf16 && !ck.Has(emb + ".weight") && ck.Has(emb + ".trellis")) {
    const auto& ti = ck.Info(emb + ".trellis");
    const int ek = ti.shape.size() == 2 ? EmbedTrellisK(ti.shape[1], kHidden) : 0;
    if (ek == 0) ck.Error(emb + ".trellis", "unsupported EXL3 embed_tokens trellis shape");
    const int groups = EmbedTrellisGroups(kHidden);
    ck.Require(emb + ".trellis", {"I16"}, {kVocab, EmbedTrellisRowWords(groups, ek)});
    ck.Require(emb + ".signs", {"F16"}, {groups, kEmbedGroupDim});
  } else {
    ck.Require(emb + ".weight", {"BF16"}, {kVocab, kHidden});
  }
  for (int l = 0; l < kLayers; ++l)
    ValidateLayer(ck, p + "layers." + std::to_string(l) + ".", IsQsa(l), native_fp8_bf16);
  const bool mtp_native_fp8 = MtpLayerIsNativeFp8Bf16(ck);
  if (mtp_native_fp8 || (ck.Has("mtp.fc_embedding.weight") && ck.Info("mtp.fc_embedding.weight").dtype == "BF16"))
    ValidateBf16Linear(ck, "mtp.fc_embedding", kHidden, kHidden);
  else
    ValidateLinear(ck, "mtp.fc_embedding", kHidden, kHidden);
  if (mtp_native_fp8 || (ck.Has("mtp.fc_hidden.weight") && ck.Info("mtp.fc_hidden.weight").dtype == "BF16"))
    ValidateBf16Linear(ck, "mtp.fc_hidden", kHidden, kHidden);
  else
    ValidateLinear(ck, "mtp.fc_hidden", kHidden, kHidden);
  ck.Require("mtp.pre_fc_norm_embedding.weight", {"F16", "BF16"}, {kHidden});
  ck.Require("mtp.pre_fc_norm_hidden.weight", {"F16", "BF16"}, {kWide});
  ValidateLayer(ck, "mtp.layers.0.", IsQsa(kMtpLayer), mtp_native_fp8);
  ValidateHc(ck, "mtp.hyper_connection_mixer.", false);
  ValidateHc(ck, p + "hyper_connection_mixer.", false);
  if (native_fp8_bf16) ValidateBf16Linear(ck, "lm_head", kHidden, kVocab);
  else ValidateLinear(ck, "lm_head", kHidden, kVocab);
  ValidatePle(ck, p + kPleTensor);
}

// Attach optional sidecar safetensors files in `dir` onto `ck` before any indexed shard header loads.
// Each file may hold only the tensors of its role; any other name in it stops the load.
// Returns true when `mtp_fc_hidden_bf16.safetensors` was attached.
inline bool AttachCheckpointSidecars(st::Checkpoint& ck, const std::string& dir, bool vision = false) {
  const std::filesystem::path root(dir);
  const std::string ple = std::string("model.language_model.") + kPleTensor + "ple_embedding.";
  if (std::filesystem::exists(root / "ngram_embedding.safetensors")) {
    ck.AddFile("ngram_embedding.safetensors", /*wins=*/false, ple);
  } else {
    std::error_code ec;
    std::vector<std::string> ple_shards;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
      const std::string name = entry.path().filename().string();
      // Matches ngram_embedding-<shard>.safetensors (for example ngram_embedding-00001-of-00002.safetensors).
      if (name.rfind("ngram_embedding-", 0) == 0 && name.size() > 28 &&
          name.compare(name.size() - 12, 12, ".safetensors") == 0) {
        std::error_code fec;
        if (std::filesystem::is_regular_file(entry.path(), fec)) ple_shards.push_back(name);
      }
    }
    std::sort(ple_shards.begin(), ple_shards.end());
    for (const std::string& shard : ple_shards) ck.AddFile(shard, /*wins=*/false, ple);
  }
  // The 4.05 pack keeps its 6-bit tower outside the index; 3.05 keeps it in a shard.
  if (vision && std::filesystem::exists(root / "vision_k6.safetensors"))
    ck.AddFile("vision_k6.safetensors", /*wins=*/true, "model.visual.");
  // Some Qwen4 EXL3 packs ship updated MTP weights in mtp4.safetensors alongside an older index.json.
  // Replace the full mtp.* prefix so stale EXL3 (.mul1/.trellis) or BF16 (.weight) index entries are pruned.
  if (std::filesystem::exists(root / "mtp4.safetensors"))
    ck.ReplacePrefixWithFile("mtp4.safetensors", "mtp.");
  if (!ck.Has("mtp.hyper_connection_mixer.hc_norm.weight") &&
      std::filesystem::exists(root / "mtp_hyper_connection_mixer_patch.safetensors"))
    ck.AddFile("mtp_hyper_connection_mixer_patch.safetensors", /*wins=*/false, "mtp.hyper_connection_mixer.");
  // Skip mtp_fc_hidden_bf16.safetensors when mtp4.safetensors or the checkpoint already ships mtp.fc_hidden.weight.
  if (!ck.Has("mtp.fc_hidden.weight") &&
      std::filesystem::exists(root / "mtp_fc_hidden_bf16.safetensors")) {
    ck.AddFile("mtp_fc_hidden_bf16.safetensors", /*wins=*/true, "mtp.fc_hidden.weight", /*exact_name=*/true);
    return ck.Has("mtp.fc_hidden.weight");
  }
  return false;
}
}  // namespace crucible
