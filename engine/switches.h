// The CRUCIBLE_* switch registry: the only list of engine switches and
// the only reader of the environment. A read goes through SwitchText (or a
// parser that takes a SwitchName): a name that is not in kSwitches or
// kExternalVariables stops the build. tests/test_switch_registry.py checks
// this table against the engine's reads and against the hand-kept lists in
// tools/gates.py, tools/batch_gate_report.py and server/backend.py.
// This header includes no engine code, so kernels/ may include it.
//
// Columns: name; kind; default (the behavior when unset); module; issue (0:
// the switch is older than the issue backlog, Oct 9); decide_by (the train
// that makes an exact-speed or layout switch the code default or deletes it;
// 0: no deadline); use (kServe: serve passes it to the engine; kRecord: gate
// records publish its value); note.
#pragma once
#include <cstddef>
#include <cstdlib>
#include <unistd.h>

namespace crucible {
enum class SwitchKind {
  kNumerics,    // selects a non-bitwise path; docs/ARCHITECTURE.md (Exactness rules), off when CRUCIBLE_EXACT=1
  kExactSpeed,  // a bitwise speed A/B or rollback
  kLayout,      // a bitwise memory or storage layout that a profile selects
  kDiagnostic,  // prints, counts, captures or dumps; outputs do not change
  kBuild,       // a compile-time macro; the environment does not set it
  kProfile,     // changes the model on purpose (a user profile input)
};
enum SwitchUse : unsigned { kNone = 0, kServe = 1, kRecord = 2 };

struct SwitchInfo {
  const char* name;
  SwitchKind kind;
  const char* default_value;
  const char* module;
  int issue;
  int decide_by;
  unsigned use;
  const char* note;
};

namespace switch_table {
using K = SwitchKind;
constexpr unsigned N = kNone, S = kServe, R = kRecord, SR = kServe | kRecord;
// Sorted by name (a static_assert below checks it).
inline constexpr SwitchInfo kSwitches[] = {
  {"CRUCIBLE_ABLATE", K::kProfile, "unset", "model", 0, 0, SR, "abliterated profile: direction file (read only)"},
  {"CRUCIBLE_ABLATE_ANY_CHECKPOINT", K::kDiagnostic, "off", "model", 0, 0, R, "measurement-only bypass of the ablation geometry check"},
  {"CRUCIBLE_ABLATE_FP16", K::kNumerics, "1", "runtime", 0, 0, SR, "1 (default): a process-wide ablation with rank-1 sites on y only (abl_attn, abl_mlp) keeps the fp16 residual stream of bulk prefill, as a stock run does; 0: its bulk prefill uses the fp32 stream (the rollback; CRUCIBLE_EXACT=1 gives it too)"},
  {"CRUCIBLE_ABLATE_MODE", K::kProfile, "unset", "model", 0, 0, SR, "request: one process serves stock and ablated requests, selected per request; unset: the CRUCIBLE_ABLATE file applies to every request"},
  {"CRUCIBLE_COMPACT_STATE", K::kLayout, "1", "runtime", 0, 20, SR, "1: compact sequence storage (default on; 0: full)"},
  {"CRUCIBLE_DEBUG_NONFINITE", K::kBuild, "unset", "runtime", 116, 0, N, "compile-time mask (debug build): 1 non-finite probes, 2 NaN poison of scratch, 4 inject probe, 8 FLIP control, 16 NaN poison of the KV tail"},
  {"CRUCIBLE_DECODE_RING", K::kExactSpeed, "front", "exl3", 0, 20, SR, "decode ring order: 0 off, 1 on"},
  {"CRUCIBLE_DRAFT_CHAIN", K::kExactSpeed, "unset", "runtime", 0, 20, SR, "MTP draft calls (draft_chain_switch.h): a comma list of hc8 (int8 HC for the MTP sites), lead (the next round's first MTP pass runs during the server's step handling) and stop=NN (the serve greedy chain's prior before a call is NN/100, default 0.75); drafts only, the verify pass keeps the output"},
  {"CRUCIBLE_DRAFT_HEAD", K::kExactSpeed, "exl3", "runtime", 0, 20, SR, "MTP draft head (draft_quant.h): exl3 (default) the EXL3 block head; q4 or q2 a 4- or 2-bit copy of its rows for coarse logits, the 8 best 128-token blocks recomputed from the EXL3 tiles; drafts only, the verify pass keeps the output"},
  {"CRUCIBLE_EXACT", K::kNumerics, "0", "runtime", 0, 0, SR, "master switch: 1 is option A, bitwise to the baseline"},
  {"CRUCIBLE_EXACT_RESUME", K::kExactSpeed, "0", "serve", 562, 20, SR, "1: a longer prompt resumes a slot checkpoint only where its prefill is the cold one: at a multiple of 4 rows with more than 8 new rows (costs at most 20 extra prefill rows, one small launch and one Pre save per prompt)"},
  {"CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF", K::kDiagnostic, "off", "serve", 0, 0, S, "positive calibrated DeepConf threshold: opt in to experimental Qwen4 pro synthesis outside exact mode"},
  {"CRUCIBLE_FUSE", K::kExactSpeed, "tuned", "runtime", 0, 20, SR, "row policy fuse level 0..3"},
  {"CRUCIBLE_GDN_STATE_BF16", K::kNumerics, "auto", "layers", 0, 0, SR, "GDN recurrent state storage in DRAM (100% FP32 arithmetic in registers; layers/gdn_state_bf16.h): unset or auto enables BF16 on Qwen4 and Flash-Next when CRUCIBLE_PERSISTENT_GDN=0; 1 forces BF16; 0 forces FP32; CRUCIBLE_EXACT=1 forces FP32"},
  {"CRUCIBLE_GDN_VERIFY", K::kExactSpeed, "1", "layers", 0, 20, SR, "GDN verify core in one launch (gdn_verify.h): N = 1..8 runs GdnVerifyKernel for forwards and packed passes of N or more rows (default 1), 0 GdnKernel; bitwise equal"},
  {"CRUCIBLE_GDN_VSCAN_MUTANT", K::kBuild, "unset", "layers", 69, 0, N, "compile-time macro (bench/gdn_vscan.hip mutant: other conv tap order)"},
  {"CRUCIBLE_HC_MIX_HI", K::kNumerics, "1", "layers", 0, 0, SR, "1 (default with the WMMA HC read): the HC mix of bulk prefill and of the WMMA HC read uses the fp16 high half of t only, and one VALU read keeps both halves, the final HC of the last row of each predicting bulk prefill chunk (HcReadR in prefill_engine.inc) (a quality change: bulk prefill one WMMA chain per output, the WMMA read a zero low half); 0: both halves (the rollback; CRUCIBLE_EXACT=1 gives it too); unset with CRUCIBLE_HC_WMMA=0 is 0, and 1 with it stops the start"},
  {"CRUCIBLE_HC_WMMA", K::kNumerics, "2", "layers", 0, 0, SR, "2 (default): WMMA with int8 HC weights (hc_int8.h, a quality change; CRUCIBLE_EXACT=1 gives 1); 1: WMMA with fp16 HC weights; 0: VALU HC kernels"},
  {"CRUCIBLE_HEAD_SCREEN", K::kNumerics, "auto", "exl3", 0, 0, SR, "2-bit EXL3 lm_head screen with exact block-128 rescore: auto/1 enables eligible heads with >= 1 GiB UMA headroom (B=32 greedy / B=64 bounded top-k). Grammar, logprobs, LoRA and sampled top_k=0 use full logits. 0 or CRUCIBLE_EXACT=1 disables screening."},
  {"CRUCIBLE_INTERLEAVE_CHECK", K::kDiagnostic, "unset", "runtime", 0, 0, N, "appends verified rows' token IDs and prompt hashes to a file"},
  {"CRUCIBLE_LAZY_SHADOW", K::kDiagnostic, "off", "serve", 578, 0, S, "1: a lazy direct spill also keeps the eager copy of its device rows, compares each piece that the disk writer reads, and refuses the write on a difference (memory use as before the lazy spill; soak correctness check)"},
  {"CRUCIBLE_LOOKAHEAD", K::kExactSpeed, "tuned", "runtime", 0, 20, SR, "row policy prefetch blocks 0..8"},
  {"CRUCIBLE_LOOKAHEAD_MIB", K::kExactSpeed, "tuned", "runtime", 0, 20, SR, "row policy prefetch MiB 1..32"},
  {"CRUCIBLE_LOOP_ADAPTER", K::kProfile, "unset", "model", 0, 0, SR, "looped recurrent-depth adapter: PATH[,mode=request|all][,passes=2..8][,omega=F][,banks=1..56][,loop_ctx=C] (read only)"},
  {"CRUCIBLE_MOE_ALPHA_NORM", K::kProfile, "0", "layers", 0, 0, SR, "per-token MoE alpha_norm (arXiv:2612.13386 Eq. 4): 1 preserves trained top-k denominator Z_k when CRUCIBLE_MOE_TOP_K overrides active experts; 0 (default) renormalizes over top-r"},
  {"CRUCIBLE_MOE_B128", K::kExactSpeed, "13", "layers", 539, 20, SR, "decode expert body (moe_b128_switch.h): 13 unified fused-stage stream grid (default; MoeSgStageKernel fuses route, unique, on-the-fly input WHT, b128 gate/up/mid/down with LookaheadHold, and combine for R=1..5 on Flash-Next and R=1..4 on Qwen4; mode 12 for larger passes), 12 grid-capped unfused stream grid (moe-r35b; R=1 keeps MoeStageKernel), 3 stream grid of t28 (moe_sg.h), 0 the v0 MoeFusedKernel (rollback), 1 b64 loads (B64), 2 b128 loads (Q4, 20-block items at R > 1); K4/K6, K4/K5/K6+K8, and K3/K3.5/K4+K7 routed/shared experts in modes 12/13 (K4/K6 only in modes 1..3), else fallback"},
  {"CRUCIBLE_MOE_DOWN_LIVE", K::kExactSpeed, "1", "layers", 0, 20, SR, "1 (default): the 192-row MoE down items of bulk prefill multiply only the row tiles that hold rows of the expert; 0: all 12 row tiles, and the store drops the empty ones (rollback); bitwise equal"},
  {"CRUCIBLE_MOE_TOP_K", K::kProfile, "unset", "layers", 0, 0, SR, "runtime MoE active experts per token override (moe_routing_config.h; default: checkpoint native top_k); valid range 1..min(num_experts, kernel_max)"},
  {"CRUCIBLE_MOE_WINDOW_PROBE", K::kBuild, "1", "exl3", 0, 0, N, "compile-time macro (moe_window_policy.h)"},
  {"CRUCIBLE_MTP_SIDECAR", K::kExactSpeed, "unset", "model", 0, 20, SR, "tuned MTP draft head file (read only; drafts only)"},
  {"CRUCIBLE_NEMO_REUSE_REPLY", K::kNumerics, "1", "model", 268, 0, SR, "1 (default): reuse committed Nano decode state directly across turns (skips FinishTail rebase, 512-token multi-slot cap, and per-slot prompt rebase banks; separate spill identity |reply=decode); 0: rollback to FinishTail prompt-reduction rebase (512-token multi-slot cap); CRUCIBLE_EXACT=1 ignores it and reuses exact state directly"},
  {"CRUCIBLE_NEMO_ROUTER_BIAS", K::kProfile, "unset", "model", 0, 0, R, "NemoChonk Flash rejects this unsupported router bias override"},
  {"CRUCIBLE_NEMO_TRUNK", K::kProfile, "unset", "model", 0, 0, SR, "Nano full-k54 EXL3 trunk directory (read only; non-exact inference); native_prefill=all (exact MXFP8 plus 4-to-6-bit compact GDP) is ON by default in non-exact mode, override with ,native_prefill[=all|mx8|bf16|fp32_gdp|off]"},
  {"CRUCIBLE_PACKED_ROWS", K::kExactSpeed, "auto", "serve", 0, 20, SR, "packed verify rows: unset auto (16 at C=2..3 and up to 32 on Flash-Next; 24 at C=3 and up to 32 on Qwen4; 8 at C=1); 8..32 fixed"},
  {"CRUCIBLE_PAGED_CUT", K::kExactSpeed, "1", "runtime", 0, 20, SR, "1 (default): with the paged KV pool and join rows, the last launch of a prompt that runs alone passes the last 64-token page boundary and copies the fixed state there for its checkpoint (one more fixed slab on the device); 0: the launch ends at the boundary and the 9 to 72 rows after it take a launch of their own"},
  {"CRUCIBLE_PERSISTENT_DECODE", K::kExactSpeed, "0", "layers", 0, 20, SR, "1: fuse Qwen4 int8 HC dots+mix (R=1..16) into a 36/40-WG resident persistent kernel (layers/persistent_decode.h); bitwise equal to unfused HcQ8Dots+HcQ8Mix; 0 (default) unfused"},
  {"CRUCIBLE_PERSISTENT_GDN", K::kNumerics, "off", "layers", 0, 0, SR, "1: persistent GDN kernel"},
  {"CRUCIBLE_PERSISTENT_GDN_PREFETCH", K::kBuild, "1", "layers", 0, 0, N, "compile-time macro"},
  {"CRUCIBLE_PERSISTENT_HC_PIPE", K::kBuild, "2", "layers", 0, 0, N, "compile-time macro"},
  {"CRUCIBLE_PFBENCH_PASSES", K::kDiagnostic, "2", "cli", 0, 0, N, "pfbench timing passes"},
  {"CRUCIBLE_PF_EXACT_SPLIT", K::kNumerics, "off", "layers", 0, 0, SR, "1: prefill split numerics A/B"},
  {"CRUCIBLE_PF_GDN_EAGER", K::kNumerics, "off", "layers", 0, 0, SR, "1: prefill GDN eager scan"},
  {"CRUCIBLE_PF_GDN_MICRO", K::kNumerics, "off", "layers", 0, 0, SR, "1: prefill GDN micro kernel"},
  {"CRUCIBLE_PF_HC_FUSED", K::kNumerics, "off", "layers", 0, 0, SR, "1: prefill HC dots kernel"},
  {"CRUCIBLE_PF_LAUNCH_ROWS", K::kExactSpeed, "16384+3584", "runtime", 24, 20, SR, "prefill rows per bulk launch, \"L+T\" joins a cold tail of up to T rows (default 16384+3584 for 19,968 room rows; 16384: no join; 4096: one grid chunk, the off value; 8192+128 and 32768 adjust stage arena size, and the join takes a cut buffer from the cache budget)"},
  {"CRUCIBLE_PF_OUT", K::kDiagnostic, "unset", "cli", 0, 0, R, "pfbench output path (writes a file)"},
  {"CRUCIBLE_PF_PAD_H", K::kLayout, "1", "runtime", 0, 20, SR, "0: tight prefill H storage"},
  {"CRUCIBLE_PF_PRUNE", K::kExactSpeed, "on", "runtime", 0, 20, SR, "0: no last-layer row pruning"},
  {"CRUCIBLE_PF_QSA_ROWS", K::kNumerics, "off", "layers", 0, 0, SR, "1: prefill QSA rows per part"},
  {"CRUCIBLE_PF_QSA_SCORE_MODE", K::kBuild, "1", "layers", 0, 0, N, "compile-time macro (prefill_qsa_select.h)"},
  {"CRUCIBLE_PF_TILES", K::kExactSpeed, "auto", "exl3", 0, 20, SR, "prefill GEMM tiles: six integers"},
  {"CRUCIBLE_PLE_BF16", K::kProfile, "unset", "model", 129, 24, SR, "BF16 n-gram table of the original weights (file, read only; needs CRUCIBLE_PLE_HOST=1)"},
  {"CRUCIBLE_PLE_FETCH", K::kExactSpeed, "0", "model", 0, 20, SR, "PLE host gather reads (needs CRUCIBLE_PLE_HOST=1): 1 hints every page of a gather in blocks of 64 rows with 2 blocks in flight per part (a plain gather hints a page once, so a hinted page that the kernel evicted is read by one synchronous fault at a time); 2 also splits gathers of 160 rows or more over the 16 gather parts; 1,inflight=N or 2,inflight=N (N in 1..2048, unset by default) keeps at most N reads in flight and pauses the background hints while a gather runs, for a drive that is slower with a deep queue; same bytes"},
  {"CRUCIBLE_PLE_HOST", K::kLayout, "0", "model", 0, 20, SR, "1: PLE table on the host (the long profiles set it)"},
  {"CRUCIBLE_PLE_TRACE", K::kDiagnostic, "off", "model", 0, 0, SR, "PLE host gather timings on stderr"},
  {"CRUCIBLE_PROFILE", K::kDiagnostic, "off", "cli", 0, 0, SR, "stage timings on stderr"},
  {"CRUCIBLE_QSA_CAPTURE_AT", K::kDiagnostic, "unset", "layers", 0, 0, R, "QSA capture: writes attention tensors to files"},
  {"CRUCIBLE_QSA_CAPTURE_DIR", K::kDiagnostic, "unset", "layers", 0, 0, R, "QSA capture: writes attention tensors to files"},
  {"CRUCIBLE_QSA_CAPTURE_INDEX_ONLY", K::kDiagnostic, "unset", "layers", 0, 0, R, "QSA capture: writes attention tensors to files"},
  {"CRUCIBLE_QSA_KV_QUANT", K::kNumerics, "fp16", "layers", 0, 0, SR, "QSA K/V cache quantization (layers/cache_storage.h): fp16 (default, 2048 B/pos), q8 (inline Q8_0-g32, 1088 B/pos), q8-q4_1 (hybrid Q8_0-g32 K + affine Q4_1-g32 V, 864 B/pos); CRUCIBLE_EXACT=1 forces fp16"},
  {"CRUCIBLE_QSA_POOL_BF16", K::kNumerics, "auto", "layers", 0, 0, SR, "QSA indexer pool storage (layers/cache_storage.h): auto (default) stores BF16 on EXL3 checkpoints and FP32 on FP8 checkpoints; 1 forces BF16; 0 forces FP32; CRUCIBLE_EXACT=1 forces FP32"},
  {"CRUCIBLE_QSA_TRACE", K::kBuild, "unset", "layers", 0, 0, N, "compile-time macro (trace build)"},
  {"CRUCIBLE_ROPE_MODE", K::kProfile, "plain", "runtime", 606, 0, SR, "RoPE mode (rope_mode.h): plain (default, native 262,144); yarn:2 or yarn:4 TEST ONLY, every sequence YaRN from token 0, context cap 524,288 or 1,048,576, no --state-dir; auto:2 or auto:4 sequences start plain and the host sets YaRN per request"},
  {"CRUCIBLE_ROUTER_BIAS", K::kProfile, "unset", "model", 0, 0, SR, "thinking-phase MoE router bias delta sidecar (crucible.router_bias.1, read only)"},
  {"CRUCIBLE_ROUTE_DUMP", K::kDiagnostic, "unset", "runtime", 0, 0, S, "appends every MoE routing record to a file"},
  {"CRUCIBLE_SERVE_PROFILE", K::kDiagnostic, "0", "serve", 0, 0, S, "packed-pass timings on stderr every N passes"},
  {"CRUCIBLE_SPEC_SPAN", K::kExactSpeed, "16", "serve", 0, 20, SR, "most rows of one single-session verify span, 8..16 (default 16): a request at lookup 7 copies up to N - 1 tokens while its copies are accepted, and at most 7 after a miss; 8 is the rollback; a named span above 8 also lets solo neural MTP and DFlash2 draft blocks grow to it; bitwise equal"},
  {"CRUCIBLE_SPEC_STATS", K::kDiagnostic, "off", "serve", 0, 0, S, "draft counts on stderr"},
  {"CRUCIBLE_STATE_CACHE", K::kExactSpeed, "tuned", "runtime", 0, 20, SR, "row policy state cache 0..6"},
  {"CRUCIBLE_STATIC_CACHE", K::kExactSpeed, "tuned", "runtime", 0, 20, SR, "row policy static cache 0..4"},
  {"CRUCIBLE_TUNE_ROWS", K::kExactSpeed, "1", "runtime", 0, 20, SR, "0: untuned row policy"},
  {"CRUCIBLE_TWIN", K::kExactSpeed, "0", "serve", 0, 20, SR, "1 (needs CRUCIBLE_EXACT_RESUME=1): twin prompts: the first prefill command of a cold request copies the End or Pre point of another slot's prompt that it resumes exactly (a cold state, PointFits), device to device, and prefills only the rest; 4 identical new prompts then prefill once"},
  {"CRUCIBLE_UMA_OVERLAP", K::kExactSpeed, "off", "gfx1151", 0, 20, SR, "1: UMA zero-copy coherent CPU/GPU ring for host PLE gather (gfx1151/uma_ring.h); bitwise equal"},
  {"CRUCIBLE_VERIFY_QSA_CHECK", K::kDiagnostic, "off", "serve", 0, 0, S, "kill check counts; synchronizes"},
  {"CRUCIBLE_WARMUP", K::kExactSpeed, "on", "runtime", 0, 20, SR, "0: no startup buffer warm-up"},
};
}  // namespace switch_table
using switch_table::kSwitches;

// Variables that the engine reads but does not own (the ROCm runtime and the
// state disk root). Sorted by name.
inline constexpr const char* kExternalVariables[] = {
    "GPU_PINNED_MIN_XFER_SIZE", "HOME", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_USE_SVM",
};

namespace switch_detail {
constexpr int Compare(const char* a, const char* b) {
  while (*a && *a == *b) ++a, ++b;
  return (unsigned char)*a - (unsigned char)*b;
}
constexpr bool Sorted() {
  for (std::size_t i = 1; i < sizeof(kSwitches) / sizeof(kSwitches[0]); ++i)
    if (Compare(kSwitches[i - 1].name, kSwitches[i].name) >= 0) return false;
  for (std::size_t i = 1; i < sizeof(kExternalVariables) / sizeof(kExternalVariables[0]); ++i)
    if (Compare(kExternalVariables[i - 1], kExternalVariables[i]) >= 0) return false;
  return true;
}
// A build macro is not an environment variable, so it is not readable.
constexpr bool Readable(const char* name) {
  for (const SwitchInfo& s : kSwitches)
    if (Compare(s.name, name) == 0) return s.kind != SwitchKind::kBuild;
  for (const char* v : kExternalVariables)
    if (Compare(v, name) == 0) return true;
  return false;
}
// Not constexpr: a call during constant evaluation stops the build.
inline void UnregisteredSwitch() {}
}  // namespace switch_detail
static_assert(switch_detail::Sorted(), "keep kSwitches and kExternalVariables sorted and unique");

// A registered switch name. The constructor runs at compile time, so a name
// outside the registry does not build.
class SwitchName {
 public:
  consteval SwitchName(const char* name) : text_(name) {
    if (!switch_detail::Readable(name)) switch_detail::UnregisteredSwitch();
  }
  // C++ tests only: a fixture name outside the registry. engine/ and kernels/
  // never use it (tests/test_switch_registry.py).
  static constexpr SwitchName Unchecked(const char* name) { return SwitchName(name, 0); }
  constexpr const char* text() const { return text_; }

 private:
  constexpr SwitchName(const char* name, int) : text_(name) {}
  const char* text_;
};

// The environment text of a switch, or null when it is unset. Every parser
// starts here; this is the engine's only getenv.
inline const char* SwitchText(SwitchName name) { return std::getenv(name.text()); }

// The text of a registry row, for code that walks the table (ValidateNumericsSwitches).
inline const char* SwitchText(const SwitchInfo& info) { return std::getenv(info.name); }

// The whole environment, for the state disk settings record.
inline char** SwitchEnvironment() { return ::environ; }
}  // namespace crucible
