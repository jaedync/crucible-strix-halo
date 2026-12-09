// Qwen3.8-Flash-Next model configuration: the layer schedule and the named geometry
// (docs/FLASHNEXT_FORWARD.md sections 1 and 2), shared by the loader and device code.
// Compile-time values only: a sibling model changes this file and rebuilds. There is no runtime
// descriptor and no virtual dispatch, so each name costs nothing over the literal that it
// replaces. tests/test_model_geometry.py keeps new literals out of other files.
// This header is a leaf: it includes nothing, so kernels may include it.
#pragma once
namespace crucible {

#ifdef QWEN4_MODEL_TARGET
// ---- Trunk (Qwen4-35B-A3B / Qwen4-35B-A3B-FP8) -------------------------------------------
constexpr char kModelArch[] = "qwen4_moe";  // the HF architecture name
constexpr int kHidden = 2048;
constexpr int kStreams = 4;                // hyper-connection streams
constexpr int kWide = kStreams * kHidden;  // 8192
constexpr int kRank = 256;                 // hyper-connection mixer rank
constexpr int kLayers = 40;
constexpr int kVocab = 248320;
constexpr int kEos = 248044;
constexpr float kEps = 1e-6f;              // every norm epsilon
constexpr float kInvSqrtHidden = 0.02209708691207961f;  // 1/sqrt(2048)
constexpr int kNativeCtx = 1048576;        // 1M native context
#else
// ---- Trunk (Qwen3.8-Flash-Next) ----------------------------------------------------------
constexpr char kModelArch[] = "qwen4_exp";  // the HF architecture name
constexpr int kHidden = 2560;
constexpr int kStreams = 4;                // hyper-connection streams
constexpr int kWide = kStreams * kHidden;  // 10240
constexpr int kRank = 320;                 // hyper-connection mixer rank
constexpr int kLayers = 48;
constexpr int kVocab = 248320;
constexpr int kEos = 248044;
constexpr float kEps = 1e-6f;              // every norm epsilon
constexpr float kInvSqrtHidden = 0.019764235376052372f;  // 1/sqrt(2560)
constexpr int kNativeCtx = 262144;         // 256K native context
#endif

// ---- Layer schedule ----------------------------------------------------------------------
// Zero-based trunk layers 3, 7, ..., kLayers - 1 use QSA attention; the others use Gated DeltaNet.
// Layer index kMtpLayer (= kLayers) is the MTP block, a QSA block; the engine stores it at L[kLayers].
enum class LayerKind { kGdn, kQsa };
constexpr int kQsaPeriod = 4;
constexpr int kMtpLayer = kLayers;
constexpr LayerKind Kind(int layer) {
  return layer == kMtpLayer || layer % kQsaPeriod == kQsaPeriod - 1 ? LayerKind::kQsa : LayerKind::kGdn;
}
constexpr bool IsQsa(int layer) { return Kind(layer) == LayerKind::kQsa; }
// PLE runs before zero-based layer 1 (the checkpoint's one-based ple_layer_ids=[2]).
constexpr int kPleLayer = 1;
constexpr bool PleBefore(int layer) { return layer == kPleLayer; }
constexpr char kPleTensor[] = "layers.1.ple.";  // the PLE weights, under the PLE layer
static_assert(kPleTensor[7] == '0' + kPleLayer && kPleTensor[8] == '.');
// Each position gathers one n-gram table row per head; the rows fill the hidden width.
constexpr int kPleHeads = 16;
constexpr int kPleRowDim = kHidden / kPleHeads;  // 128 (Qwen4) or 160 (Flash-Next)
constexpr int kPleKvWidth = kWide + kHidden;     // 10240 (Qwen4) or 12800 (Flash-Next)
static_assert(kPleHeads * kPleRowDim == kHidden);

// ---- MoE (every layer) -------------------------------------------------------------------
#ifdef QWEN4_MODEL_TARGET
constexpr int kExperts = 256;
constexpr int kTopK = 8;
constexpr int kSlots = kTopK + 1;  // routed slots + shared expert (9)
constexpr int kMoeInter = 512;
#else
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kSlots = kTopK + 1;  // routed slots + shared expert (11)
constexpr int kMoeInter = 640;
#endif

// ---- Gated DeltaNet ----------------------------------------------------------------------
#ifdef QWEN4_MODEL_TARGET
constexpr int kGdnHeads = 32;  // value heads
#else
constexpr int kGdnHeads = 48;  // value heads
#endif
constexpr int kGdnKeyHeads = 16;
constexpr int kGdnVPerK = kGdnHeads / kGdnKeyHeads;            // 2 (Qwen4) or 3 (Flash-Next)
constexpr int kGdnDim = 128;
constexpr int kGdnKeyWidth = kGdnKeyHeads * kGdnDim;           // 2048: q, and k
constexpr int kGdnValueWidth = kGdnHeads * kGdnDim;            // 4096 (Qwen4) or 6144 (Flash-Next)
constexpr int kGdnQkvWidth = 2 * kGdnKeyWidth + kGdnValueWidth;  // 8192 (Qwen4) or 10240 (Flash-Next)
static_assert(kGdnHeads % kGdnKeyHeads == 0);
// One layer's recurrent state, then the per-head lazy scale of the bulk prefill scan (prefill_gdn.h
// GdnScanSgprKernel): kGdnHeads floats used, 64 kept so the buffer stays 256-byte aligned. A copy of the state carries it.
constexpr int kGdnStateFloats = kGdnHeads * kGdnDim * kGdnDim;
constexpr int kGdnScaleFloats = 64;

// ---- QSA sparse attention ----------------------------------------------------------------
#ifdef QWEN4_MODEL_TARGET
constexpr int kQHeads = 16;
#else
constexpr int kQHeads = 24;
#endif
constexpr int kKvHeads = 2, kHeadDim = 256, kIdxHeads = 4, kIdxDim = 128;
constexpr int kQsaGqa = kQHeads / kKvHeads;                    // 8 (Qwen4) or 12 (Flash-Next)
constexpr int kQsaPrepUnits = kQHeads + 2 * kKvHeads + kIdxHeads + 1;  // 25 (Qwen4) or 33 (Flash-Next)
constexpr int kQsaCacheUnits = 2 * kKvHeads + kIdxHeads + 1;           // 9
constexpr int kRotDim = 64;
constexpr float kRopeTheta = 10000000.f;
constexpr int kSelBlocks = 512;  // selected index blocks (512 * 4 = 2048 token budget)
constexpr int kQsaQWidth = kQHeads * 2 * kHeadDim;          // 8192 (Qwen4) or 12288 (Flash-Next): per head [q | gate]
constexpr int kQsaKvWidth = kKvHeads * kHeadDim;            // 512: k, and v
constexpr int kQsaIdxWidth = (kIdxHeads + 1) * kIdxDim;     // 640: index queries + raw key
constexpr int kQsaOutWidth = kQHeads * kHeadDim;            // 4096 (Qwen4) or 6144 (Flash-Next)
// Both mixers feed their output projection the same width, so they share its input buffers.
constexpr int kMixerOutWidth = kGdnValueWidth;
static_assert(kQsaOutWidth == kMixerOutWidth);
static_assert(kQHeads % kKvHeads == 0);

// ---- Engine limits (not model geometry) ----------------------------------------------------
constexpr int kMaxRows = 8;      // rows of one forward, one verify span and one expert job
constexpr int kMaxStreams = 16;  // concurrent serve slots / batch streams (decoupled from kMaxRows)
constexpr int kPackedRows = 32;  // rows of one packed multi-session verify pass
constexpr float kHadNorm = 0.088388347648f;  // 1/sqrt(128), ExLlamaV3's constant

// ---- Qwen4 dense (qwen4 / qwen4_text, transformers#51678 defaults) -------------------------
constexpr char kQwen4DenseArch[] = "qwen4";
constexpr char kQwen4DenseTextArch[] = "qwen4_text";
constexpr int kQwen4DenseHidden = 2048;
constexpr int kQwen4DenseLayers = 40;
constexpr int kQwen4DenseIntermediate = 12288;
constexpr int kQwen4DenseHcCount = 4;
constexpr int kQwen4DenseHcLowrank = 320;
constexpr int kQwen4DenseQHeads = 16;
constexpr int kQwen4DenseKvHeads = 2;
constexpr int kQwen4DenseHeadDim = 256;
constexpr int kQwen4DenseRotDim = 64;
constexpr int kQwen4DenseGdnKeyHeads = 16;
constexpr int kQwen4DenseGdnValueHeads = 32;
constexpr int kQwen4DenseGdnDim = 128;
constexpr int kQwen4DenseConvKernel = 4;
constexpr int kQwen4DenseIdxHeads = 16;
constexpr int kQwen4DenseIdxKvHeads = 1;
constexpr int kQwen4DenseIdxDim = 256;
constexpr int kQwen4DenseIdxBudget = 2048;
constexpr int kQwen4DenseIdxCompress = 4;
constexpr int kQwen4DenseMaxCtx = 1048576;

#ifdef QWEN4_MODEL_TARGET
static_assert(kWide == 8192 && kGdnQkvWidth == 8192 && kGdnValueWidth == 4096);
static_assert(kQsaQWidth == 8192 && kQsaKvWidth == 512 && kQsaIdxWidth == 640 && kQsaOutWidth == 4096);
static_assert(kPleRowDim == 128 && kPleKvWidth == 10240 && kGdnVPerK == 2 && kQsaGqa == 8);
#else
static_assert(kWide == 10240 && kGdnQkvWidth == 10240 && kGdnValueWidth == 6144);
static_assert(kQsaQWidth == 12288 && kQsaKvWidth == 512 && kQsaIdxWidth == 640 && kQsaOutWidth == 6144);
static_assert(kPleRowDim == 160 && kPleKvWidth == 12800 && kGdnVPerK == 3 && kQsaGqa == 12);
#endif
static_assert(kLayers % kQsaPeriod == 0 && IsQsa(kLayers - 1) && IsQsa(kMtpLayer) && !IsQsa(0) &&
              !PleBefore(0) && PleBefore(1));

}  // namespace crucible
