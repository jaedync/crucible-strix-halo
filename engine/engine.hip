// Crucible: Qwen3.8-Flash-Next EXL3 inference on gfx1151.
//
//   crucible gen CKPT --ids 1,2,3 [--n 64] [--chunk 8] [--dump DIR] [--ctx 32768]
//
// Prints the greedy continuation as token ids plus prefill/decode timing.
// --dump writes the residual stack after the embedding and after every layer
// for every processed position: DIR/h_XX.f32, [positions][4][2560] float32.
#include <algorithm>
#include <chrono>
#include <thread>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>

#include "model/flashnext/model.h"
#include "model/flashnext/prefill_wide.h"
#include "runtime/qsa_kv_slab.h"
#include "switches.h"
#include "runtime/bounds.h"
#include "runtime/sampling.h"
#include "runtime/sampling_topk_gpu.h"
#include "runtime/draft_accept.h"
#include "runtime/retained_prefix.h"
#include "runtime/layer_loop.h"
#include "runtime/conversation_cache.h"
#include "runtime/conversation_resume.h"
#include "runtime/batch_contract.h"
#include "runtime/batch_admission.h"
#include "runtime/batch_inputs.h"
#include "runtime/batch_spec_contract.h"
#include "runtime/sequence_state.h"
#include "runtime/engine_start_switches.h"
#include "runtime/fatal.h"
#include "runtime/device_zero.h"
#include "cli/gen_job_state.h"
#include "runtime/dump_io.h"
#include "gfx1151/pinned_buffer.h"
#include "gfx1151/uma_ring.h"
#include "runtime/pass_wait.h"
#include "gfx1151/pinned_allocator.h"
#include "gfx1151/stride_pad.h"
#include "layers/qsa_long.h"
#include "layers/qsa_capture.h"
#include "layers/kernels/hc_multirow.h"
#include "exl3/plans.h"
#include "runtime/draft_ops.h"
#include "runtime/deepconf_readout.h"
#include "runtime/draft_dense.h"
#include "runtime/draft_adapt.h"
#include "runtime/draft_quant.h"
#include "model/flashnext/draft_chain_switch.h"
#include "runtime/draft_policy.h"
#include "layers/expert_count.h"
#include "runtime/prefill_prune.h"
#include "layers/moe_rows.h"
#include "layers/moe_b128.h"
#include "layers/moe_b128_switch.h"
#include "layers/moe_sg.h"
#include "layers/moe_stage.h"
#include "layers/moe_sg_stage.h"
#include "layers/moe_shared_first.h"
#include "layers/dense_rows.h"
#include "exl3/exl3_ring.h"
#include "exl3/ring_rows.h"
#include "exl3/front6.h"
#include "exl3/head_screen.h"
#include "runtime/pass_rows.h"
#include "runtime/verify_dispatch.h"

#include "layers/gdn_rows.h"
#ifdef QWEN4_MODEL_TARGET
#include "layers/gdn_verify_split.h"
#endif
#include "layers/persistent_decode.h"
#include "layers/persistent_gdn.h"
#include "layers/ablation_device.h"
#include "runtime/ablate_request.h"
#include "layers/lm_head_lora_device.h"
#include "layers/loop_adapter_device.h"
#include "runtime/loop_request.h"
#include "runtime/loop_pass_pool.h"
#include "layers/prefill_moe.h"
#if defined(QWEN4_MODEL_TARGET)
// The extended ablation write (abl_attn_in, abl_routed, abl_shexp): every Qwen4 build. The modular build gets the
// launchers here and the kernels from layers/ablation_ext_tu.hip.
#define QWEN4_ABLATE_EXT_WRITE 1
#include "layers/ablation_ext_device.h"
static_assert(crucible::kAblationExtWriteBuild, "the Qwen4 engine applies the extended ablation sites");
#else
static_assert(!crucible::kAblationExtWriteBuild, "only the Qwen4 engine has the extended ablation write");
#endif
#include "layers/prefill_moe_pair.h"
#include "layers/prefill_moe_tile.h"
#include "runtime/prefill_front_check.h"
#include "layers/prefill_ple.h"
#include "runtime/prefill_plan_budget.h"
#include "model/flashnext/prefill_launch.h"
#include "model/flashnext/ple_stage.h"
#include "runtime/mtp_bulk.h"
#include "runtime/stage_arena.h"
#include "runtime/stage_plan.h"
#include "layers/kernels/prefill_qsa_union.h"
#include "layers/prefill_hc.h"
#include "layers/prefill_hc_hi.h"
#include "runtime/prefill_interleave.h"
#include "layers/hc_wmma2.h"
#ifdef QWEN4_MODEL_TARGET
#include "layers/hc_wmma_hilo.h"
#endif
#include "layers/kernels/prefill_gdn.h"
#include "layers/numerics.h"
#include "layers/kernels/prefill_qsa.h"
#include "model/flashnext/vision.h"
#ifdef QWEN4_MODEL_TARGET
#include "layers/qwen4_kernels.h"
#include "runtime/qwen4_draft_quant.h"
#include "runtime/qwen4_dflash2.h"
#endif

using namespace crucible;

struct ConversationStateIO;
namespace {

#include "runtime/draft_overlap.h"

#include "runtime/prefill_rows.h"
#if CRUCIBLE_DEBUG_NONFINITE & 8
__global__ void FlipLowBitKernel(float* p) { *p = __uint_as_float(__float_as_uint(*p) ^ 1u); }
#endif
static_assert(kPrefillCoreRows == kPrefillLaunchCoreRows, "merged launches cut GDN/QSA parts on the grid");
static_assert(prefill::kUnionRows == kQsaUnionTileRows, "resume points keep the QSA union tiles");

class Engine {
  friend struct EngineStateIO;  // long-context benchmark checkpoints, not a serving API
  friend struct ::ConversationStateIO;
 public:
  // mtp_rows: positions of each slot's MTP cache (batch serve MtpSlotRows); 0 keeps the context.
  // paged_kv: skip static per-slot trunk QSA KV buffers and defer warmup until ConfigurePagedKvPool binds dynamic segments.
  Engine(const std::string& dir, int max_ctx, int prefill_rows = 0, int mtp_rows = 0, bool phase_routing = false,
         bool paged_kv = false, DeepConfReadout* confidence = nullptr)
      : paged_kv_(paged_kv), ctx_(max_ctx), mtp_rows_(mtp_rows), confidence_(confidence) {
    // The start switch checks (runtime/engine_start_switches.h, shared with the C ABI's CPU fake): a bad value is
    // fatal (exit 2 in the CLI, CRUCIBLE_E_CONFIG in a C ABI load).
    const EngineStartSwitches start = ReadEngineStartSwitches(hc_wmma_, ctx_);
    const RowPolicy explicit_policy = start.explicit_policy;
    hc_mix_hi_ = start.hc_mix_hi;
    compact_state_ = start.compact_state;
    qsa_kv_layout_ = start.qsa_kv_layout;
    rope_ = start.rope;
    moe_routing_ = start.moe_routing;
    phase_routing_ = phase_routing;
    moe_capacity_ = phase_routing ? std::min(kExperts, kMaxRuntimeMoeTopK) : moe_routing_.top_k;
    moe_top_k_ = moe_routing_.top_k;
    moe_slots_ = moe_top_k_ + 1;
    moe_alpha_norm_ = moe_routing_.alpha_norm;
    if (MoeOverrideActive() || moe_alpha_norm_) {
      std::fprintf(stderr, "moe routing: top_k=%d (native=%d) alpha_norm=%d\n",
                   moe_top_k_, kTopK, moe_alpha_norm_ ? 1 : 0);
    }
    // Two literals: the first one stays one line of `strings` (the night unit check binary_has of hcmix-on).
    if (hc_mix_hi_) std::fprintf(stderr, "%s; the VALU final HC of a bulk prefill chunk keeps both halves\n",
                                 "hc mix: fp16 high half of t only (CRUCIBLE_HC_MIX_HI default on, every HC read; =0 turns it off)");
    const bool streaming = explicit_policy.blocks != 0 || RowPolicyInt("CRUCIBLE_TUNE_ROWS", 1, 0, 1) != 0;
    Loader(dir).Load(m_, streaming);
    token_classes_ = crucible::LoadLookupTokenClasses(dir, kVocab);
    try {
      qsa_pool_bf16_ = QsaPoolBf16FromEnv(m_.native_fp8_bf16);
    } catch (const std::invalid_argument& e) {
      crucible::SwitchFatal(e.what());
    }
    rope_tables_ = Scratch<float>((size_t)kRopeModes * kRopeTableFloats);
    FillRopeTables(rope_tables_);
    if (rope_.start != RopeMode::Plain || rope_.allow != RopeMode::Plain) {
      float m = 1.f;
      if (rope_.start != RopeMode::Plain) m = kYarnTable[static_cast<int>(rope_.start) - 1][kRopeMul];
      std::fprintf(stderr, "rope: mode=%s allow=%s m=%.7f max_ctx=%d%s\n", RopeModeName(rope_.start),
                   RopeModeName(rope_.allow), m, rope_.ContextCap(), rope_.Forced() ? " forced (test only)" : " auto");
    }
    // Decide the prefill path before the row-sized buffers.
    prefill_rows_ = ChoosePrefillRows(prefill_rows);
    const char* launch_value = crucible::SwitchText("CRUCIBLE_PF_LAUNCH_ROWS");
    pf_launch_rows_ = PrefillLaunchSetting(launch_value, prefill_rows_);
    if (pf_launch_rows_ < 0) {
      crucible::SwitchFatal(crucible::FatalText(
                   "CRUCIBLE_PF_LAUNCH_ROWS must be a multiple of the prefill rows (%d) up to %d, "
                   "and above them only for prefill rows that are a multiple of %d; a \"+T\" suffix (join rows, "
                   "x4-tail) needs launch rows above the prefill rows, T from 1 to the prefill rows less 1, and the "
                   "sum at most %d",
                   prefill_rows_, kMaxPrefillLaunchRows, kPrefillLaunchCoreRows, kMaxPrefillLaunchRows));
    }
    // x4-tail: join rows only with "L+T"; else 0, and the row buffers hold the launch rows as before.
    pf_join_rows_ = PrefillJoinSetting(launch_value, prefill_rows_);
    pf_room_rows_ = PrefillRoomRows(pf_launch_rows_, pf_join_rows_);
#ifdef MODULAR_BUILD
    lookahead_.AddHook(HcLookaheadInit);
    lookahead_.AddHook(DecodePolicyLookaheadInit);
    lookahead_.AddHook(DecodePolicyHiLookaheadInit);
    lookahead_.AddHook(DecodeBaseLookaheadInit);
    lookahead_.AddHook(DecodeRingLookaheadInit);
    lookahead_.AddHook(DecodeMoeSgLookaheadInit);
#if CRUCIBLE_DEBUG_NONFINITE & 1
    RegisterNonfiniteHook(QsaTakeNonfiniteSites);
    RegisterNonfiniteHook(PrefillMoeTakeNonfiniteSites);
#endif
#endif
    lookahead_.Init(m_.static_base, m_.static_bytes, streaming && !m_.native_fp8_bf16, MoeSgHoldsLookahead(moe_b128_));
    if (!draft_chain_.Default())
      std::fprintf(stderr, "draft chain: %s (CRUCIBLE_DRAFT_CHAIN)\n", DraftChainLabel(draft_chain_).c_str());
    // Row buffers hold a packed verify pass (kPackedRows) or one bulk launch with its join rows (PrefillRoomRows).
    const int capacity = std::max(kPackedRows, pf_room_rows_);
    // Padding avoids cache conflicts. CRUCIBLE_PF_PAD_H=0 keeps tight storage for A/B checks.
    const char* pad_h = crucible::SwitchText("CRUCIBLE_PF_PAD_H");
    pf_pad_h_ = prefill_rows_ > 0 && (!pad_h || std::string(pad_h) == "1");
    H_ = Scratch<float>((size_t)TightStackRows(capacity, pf_pad_h_, kPackedRows) * kWide);
    x_ = Scratch<float>((size_t)capacity * kHidden);
    dots_ = Scratch<float>((size_t)capacity * (kRank + kStreams) * kStreams);
    ss_ = Scratch<float>(capacity * kStreams);
    post_ = Scratch<float>(capacity * kStreams);
    AllocateStageArena(capacity);
    rlog_ = Scratch<float>(capacity * (kExperts + 1));
    wts_ = Scratch<float>((size_t)capacity * (moe_capacity_ + 1));

    logits_ = Scratch<float>((size_t)kPackedRows * kVocab);
    tok_ = Zeros<int>(capacity);
    rows_ = Zeros<int64_t>(capacity * kPleHeads);
    if (m_.ple.host) {
      ple_packed_ = Zeros<uint16_t>((size_t)capacity * kPleHeads * m_.ple.RowWords());
      // A BF16 row does not fit the K-bit stage; it gets its own whole-launch stage (ple_stage.h).
      if (m_.ple.bf16) ple_stage16_ = std::make_unique<PinnedInputBuffer<uint16_t, kPleStageRows * kPleHeads * kPleRowDim>>();
      // An 8-bit row (the h6_ng8 table or FP8 PLE) uses the 81-word stage.
      else if (m_.ple.RowWords() > 61) ple_stage8_ = std::make_unique<PinnedInputBuffer<uint16_t, kPleStageRows * kPleHeads * 81>>();
      else ple_stage_ = std::make_unique<PinnedInputBuffer<uint16_t, kPleStageRows * kPleHeads * 61>>();
    }
    ids_ = Zeros<int>(kPackedRows);
    if (m_.ple.host && uma_overlap_) {
      uma_ple_ring_ = std::make_unique<uma::UmaCoherentRing<uint16_t, 2>>(
          (size_t)kPackedRows * kPleHeads * m_.ple.RowWords());
    }
    choice_ = Zeros<DraftChoice>(kMaxStreams);
    if (draft_chain_.lead) {
      HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&choice_lead_), sizeof(DraftChoice)));
      *choice_lead_ = DraftChoice{-1, 0.f};
      HIP_OK(hipEventCreateWithFlags(&lead_ready_, hipEventDisableTiming));
    }
    mtp_stacks_ = Scratch<float>((size_t)kPackedRows * kWide);
    xh_capacity_ = std::max({kXh, (size_t)capacity * (size_t)std::max(kWide, kGdnQkvWidth),
                             MoeDownXhOffset(moe_capacity_) + MoeDownHalves(kPackedRows, moe_capacity_)});
    xh_ = Scratch<__half>(xh_capacity_);
    mE_ = Scratch<float>((size_t)kPackedRows * kHidden);
    mN_ = Scratch<float>((size_t)kPackedRows * kWide);
    mhp_ = Scratch<float>((size_t)kPackedRows * kWide);
    mep_ = Scratch<float>((size_t)kPackedRows * kHidden);
    LoadLoopAdapter(capacity);
    AddSequence();
    sequence_ = sequences_[0].get();
    // QSA runs at most kPrefillCoreRows rows per call; pad pow2 >= 4 KiB row strides off the LPDDR5X bank cliff.
    scores_stride_ = crucible::PadLpddr5xFloatStride(ctx_ / 4);
    scores_ = Scratch<float>((size_t)std::min(capacity, kPrefillCoreRows) * scores_stride_);
    // A packed pass of up to kPackedRows rows indexes split partials by its
    // row in the pass (12.7 MB at 32 splits).
    qsa_scratch_ = Scratch<float>(QsaScratchFloats(kPackedRows));
    sel_ = Zeros<int>(capacity * kSelBlocks);
    nsel_ = Zeros<int>(capacity);
    sel_moe_ = Zeros<int>((size_t)capacity * moe_capacity_);
    map_ = Zeros<int>((size_t)kPackedRows * moe_capacity_);
    mapj_ = Zeros<int>((size_t)kPackedRows * moe_capacity_);
    rowl_ = Zeros<int>((size_t)MoeExpertJobs(kPackedRows, moe_capacity_) * kMaxRows);
    moe_done_ = Zeros<unsigned>(MoeExpertJobs(kPackedRows, moe_capacity_));
    if (!m_.native_fp8_bf16 && MoeSgCtlNeeded(moe_b128_)) {
      moe_sg_ctl_ = Zeros<unsigned>(MoeSgCtlWords(moe_capacity_));
      MoeSgCheckGrids(moe_b128_);  // every instance of the active mode now: a device with no room for the kernel stops at start-up, not at a first verify
      if (moe_b128_ == kMoeB128Stage) MoeSgStageCheckGrids();
    }
#ifdef QWEN4_MODEL_TARGET
    if (m_.native_fp8_bf16 || m_.mtp.L.moe.is_fp8) {
      const int fp8_rows = m_.native_fp8_bf16 ? kPackedRows : kMaxRows;
      fp8_u_exp_ = Zeros<int>(kExperts);
      fp8_u_off_ = Zeros<int>(kExperts + 1);
      fp8_u_rows_ = Zeros<int>((size_t)fp8_rows * moe_capacity_);
      fp8_slot_map_ = Zeros<int>((size_t)fp8_rows * moe_capacity_);
      fp8_num_unique_ = Zeros<int>(1);
      fp8_moe_mid_ = Scratch<float>((size_t)fp8_rows * moe_capacity_ * kMoeInter);
      fp8_moe_dn_ = Scratch<float>((size_t)fp8_rows * moe_capacity_ * kHidden);
      fp8_sh_g_ = Scratch<float>((size_t)fp8_rows * kMoeInter);
      fp8_sh_u_ = Scratch<float>((size_t)fp8_rows * kMoeInter);
      fp8_sh_dn_ = Scratch<float>((size_t)fp8_rows * kHidden);
    }
    if (prefill_rows_ > 16 &&
        (m_.native_fp8_bf16 || m_.mtp_native_fp8_bf16 || m_.mtp.L.moe.is_fp8 || m_.mtp.fe.IsBf16() || m_.mtp.fh.IsBf16()))
      pf_moe_bf16_scratch_ = Scratch<uint16_t>(static_cast<size_t>(kHidden) * kHidden);
#endif
    moe_sync_ = Zeros<unsigned>(kMoeStageWords);
    qsa_sync_ = Zeros<unsigned>(4);
    hcw_ = HcW2Alloc();
    hcw_.hi_only = hc_mix_hi_;
#ifdef QWEN4_MODEL_TARGET
    gdn_split_ = GdnSplitAlloc();
#endif
    LoadAblation(capacity);
    if (prefill_rows_) InitPrefill();
    InitHeadScreen();
    std::fprintf(stderr, "weights %.2f GB, context %d, prefill rows %d\n", m_.bytes / 1e9, ctx_, prefill_rows_);
    std::fprintf(stderr, "prefill: %s\n", prefill_path_.c_str());
    if (compact_state_)
      std::fprintf(stderr, "sequence storage: CRUCIBLE_COMPACT_STATE=1 raw_slots=%d mtp=lazy logical_state_bytes=%zu fixed_state_bytes=%zu\n",
                   kQsaRawSlots, SequenceState::Bytes(ctx_, true, false, mtp_rows_, 0, 0, qsa_pool_bf16_, qsa_kv_layout_), SequenceState::FixedBytes());
    if (qsa_kv_layout_ != kQsaKvLayoutFp16) {
      const auto kvd = KvqLayoutDesc(qsa_kv_layout_);
      const char* lbl = qsa_kv_layout_ == kQsaKvLayoutQ8Q4_1 ? "q8-q4_1" : "q8";
      std::fprintf(stderr, "qsa kv cache: CRUCIBLE_QSA_KV_QUANT=%s layout=%d k_head=%zu v_head=%zu pos_bytes=%zu\n",
                   lbl, qsa_kv_layout_, kvd.k_head_bytes, kvd.v_head_bytes, kvd.TotalPosBytes());
    }
    if (loop_loaded_)
      std::fprintf(stderr, "looped sequence storage: extra_gdn=%d extra_qsa=%d pooled_banks=%d loop_ctx=%d logical_state_bytes=%zu fixed_state_bytes=%zu\n",
                   SlotLoopExtraGdn(), SlotLoopExtraQsa(), loop_pool_banks_, LoopContext(),
                   SequenceState::Bytes(ctx_, compact_state_, false, mtp_rows_, SlotLoopExtraGdn(), SlotLoopExtraQsa(), qsa_pool_bf16_, qsa_kv_layout_),
                   SequenceState::FixedBytesWithExtra(SlotLoopExtraGdn()));
    if (mtp_rows_ > 0 && mtp_rows_ < ctx_) std::fprintf(stderr, "sequence storage: mtp_rows=%d of context %d\n", mtp_rows_, ctx_);
    const char* warmup = crucible::SwitchText("CRUCIBLE_WARMUP");
    if (!paged_kv_ && (!warmup || std::string(warmup) != "0")) WarmUp();
    else if (warmup && std::string(warmup) == "0") std::fprintf(stderr, "warmup disabled by CRUCIBLE_WARMUP=0\n");
    ReportMemory("ready");
  }

  bool PagedKvEnabled() const noexcept { return paged_kv_ && paged_kv_ctrl_ != nullptr; }
  QsaUnifiedKvController* PagedKvController() noexcept { return paged_kv_ctrl_.get(); }
  QsaUnifiedKvSlab* PagedKvSlab() noexcept { return paged_kv_slab_.get(); }
  int QsaKvLayout() const noexcept { return qsa_kv_layout_; }
  bool QsaPoolBf16() const noexcept { return qsa_pool_bf16_; }
  size_t RecurrentCheckpointBytes() const noexcept {
    return sequences_.empty() ? SequenceState::FixedBytes() : sequences_[0]->FixedSlabBytes();
  }

  std::string PagedSpillIdentityKey(const std::string& checkpoint, bool vision) const {
    const char* abl_path = crucible::SwitchText("CRUCIBLE_ABLATE");
    std::string abl_sha;
    if (abl_path && *abl_path) {
      std::ifstream in(abl_path, std::ios::binary);
      if (in) {
        Sha256 sha;
        char buf[8192];
        while (in.read(buf, sizeof(buf)) || in.gcount() > 0) {
          sha.Update(reinterpret_cast<const uint8_t*>(buf), static_cast<size_t>(in.gcount()));
        }
        abl_sha = sha.HexDigest();
      }
    }
    std::ostringstream oss;
    oss << "qwen4-kv-v1|arch=" << kModelArch << "|layers=" << kLayers << "|hidden=" << kHidden
        << "|ckpt=" << checkpoint << "|fp8=" << (m_.native_fp8_bf16 ? 1 : 0)
        << "|exact=" << (NumericsExact() ? 1 : 0) << "|kvl=" << qsa_kv_layout_
        << "|pool_bf16=" << (qsa_pool_bf16_ ? 1 : 0)
        << "|gdn_bf16=" << (gdn_state_bf16_ ? 1 : 0)
        << "|rope_start=" << RopeModeName(rope_.start)
        << "|rope_forced=" << (rope_.Forced() ? 1 : 0)
        << "|moe_k=" << moe_routing_.top_k
        << "|moe_anorm=" << (moe_routing_.alpha_norm ? 1 : 0)
        << "|abl_req=" << (abl_request_ ? 1 : 0) << "|abl_fp16=" << (abl_fp16_ ? 1 : 0)
        << "|abl_sha=" << abl_sha << "|lora_sha=" << lm_head_lora_.sha256
        << "|vision=" << (vision ? 1 : 0);
    // A long union uses 32-key steps, not the old per-row reduction. Never
    // restore its recurrent state or K/V across that arithmetic change.
    if (pf_qsa_union_.list && !NumericsExact()) oss << "|qsa_union=long";
    return oss.str();
  }

  void ConfigurePagedKvPool(QsaKvPoolOptions opts) {
    if (!paged_kv_) throw std::logic_error("ConfigurePagedKvPool requires Engine constructed with paged_kv=true");
    if (opts.max_slots < 1 || opts.max_slots > kMaxStreams)
      throw std::invalid_argument("paged KV max_slots must be in [1,16]");
    opts.page_payload_bytes = QsaPagedPagePayloadBytes(kQsaTrunkLayers, qsa_kv_layout_, qsa_pool_bf16_);
    opts.page_budget_bytes = opts.page_payload_bytes;
    opts.recurrent_checkpoint_bytes = RecurrentCheckpointBytes();

    while (static_cast<int>(sequences_.size()) < opts.max_slots) {
      AddSequence(ctx_);
    }

    paged_kv_slab_ = std::make_unique<QsaUnifiedKvSlab>(
        qsa_kv_layout_, qsa_pool_bf16_, ctx_,
        [this](int slot, uint8_t* host_buf, bool restore, size_t token_pos) -> bool {
          SequenceState& s = *sequences_.at(size_t(slot));
          if (restore) {
            HIP_OK(hipMemcpy(const_cast<uint8_t*>(s.FixedSlabBase()), host_buf, s.FixedSlabBytes(), hipMemcpyHostToDevice));
            s.gdn_lazy = s.gdn_bf16 = s.gdn_bf16_unknown = false;
            return true;
          }
          static_assert(kGdnPendFloats == kPend, "host pending-row fold layout must match GdnKernel");
          if (!s.borrowed_gdn_layers.empty()) return false;
          SettlePleSide();
          const int fold_rows = PendingGdnFoldRowsForCheckpoint(
              s.retained.Fields(), s.hist.size(), token_pos, SpecPendRows(SpecSpanRows()), kKvPageTokens);
          if (fold_rows < 0) return false;
          const auto gdn_ptrs = [&]() {
            std::vector<float*> states;
            states.reserve(s.gstate.size());
            for (const auto& [layer, state] : s.gstate) states.push_back(state);
            return states;
          };
          // Materialize lazy scale into FP32 without invoking MaterializeGdn()'s lossy FP32->BF16 pack.
          const bool was_bf16 = s.gdn_bf16;
          EnsureGdnFp32(s);
          if (s.gdn_lazy) {
            prefill::LaunchGdnMaterialize(gdn_ptrs());
            s.gdn_lazy = false;
          }
          HIP_OK(hipMemcpy(host_buf, s.FixedSlabBase(), s.FixedSlabBytes(), hipMemcpyDeviceToHost));
          if (was_bf16 && gdn_state_bf16_) {
            LaunchGdnStateFp32ToBf16(gdn_ptrs());
            s.gdn_bf16 = true; s.gdn_bf16_unknown = false;
          }
          return FoldSequenceSlabPendingGdn(host_buf, s, SequenceState::PendBytes(), fold_rows, was_bf16);
        },
        [this](int dst_slot, int src_slot) { return CopyPagedSlotState(dst_slot, src_slot); });
    paged_kv_ctrl_ = std::make_unique<QsaUnifiedKvController>(*paged_kv_slab_, opts);

    for (int slot = 0; slot < opts.max_slots; ++slot) {
      SequenceState& s = *sequences_[size_t(slot)];
      for (const auto& [l, _] : s.qc) {
        const int qi = QsaUnifiedKvSlab::TrunkQsaIndex(l);
        if (qi >= 0) {
          s.BindPagedQsa(l, paged_kv_slab_->LayerSegsPtr(qi), paged_kv_slab_->SlotPageIdsPtr(slot));
        }
      }
    }

    // Run deferred kernel warmup using page 0 of segment 0, then reset slot 0 cleanly.
    const char* warmup = crucible::SwitchText("CRUCIBLE_WARMUP");
    if (!warmup || std::string(warmup) != "0") {
      const int32_t warm_page = 0;
      paged_kv_slab_->BindSlotPages(0, std::span<const int32_t>(&warm_page, 1), /*attach_overflow=*/true);
      SelectStream(0);
      WarmUp();
      paged_kv_slab_->BindSlotPages(0, {}, /*attach_overflow=*/false);
    }
  }

  // The state of `src_slot` outside the paged KV, for a sibling that goes on from the same row (QsaUnifiedKvController::
  // ForkSlot). The bytes and the flags go verbatim: a lazy GDN scale stays lazy, so the first decode row of each slot
  // materializes it as a cold run does. The raw ring holds the keys of the open 4-row group, which no page has yet.
  // Every check comes before the first write. The copies run on the null stream, in order with the passes around them.
  bool CopyPagedSlotState(int dst_slot, int src_slot) {
    if (dst_slot == src_slot) return false;
    SequenceState& dst = *sequences_.at(size_t(dst_slot));
    const SequenceState& src = *sequences_.at(size_t(src_slot));
    const auto rows = src.retained.Fields();
    if (rows[0] != rows[1] || rows[0] != src.hist.size() || src.hist.empty() || src.rope_mode != dst.rope_mode ||
        !src.borrowed_qsa_layers.empty() || !src.borrowed_gdn_layers.empty() || !dst.borrowed_qsa_layers.empty() ||
        !dst.borrowed_gdn_layers.empty() || !src.FixedSlabBytes() || src.FixedSlabBytes() != dst.FixedSlabBytes())
      return false;
    std::vector<std::pair<float*, const float*>> rings;
    for (const auto& [layer, cache] : src.qc) {
      if (QsaUnifiedKvSlab::TrunkQsaIndex(layer) < 0) continue;
      const auto found = dst.qc.find(layer);
      if (found == dst.qc.end() || cache.raw_slots != kQsaRawSlots || found->second.raw_slots != kQsaRawSlots) return false;
      rings.emplace_back(found->second.ik_raw, cache.ik_raw);
    }
    HIP_OK(hipMemcpyAsync(const_cast<uint8_t*>(dst.FixedSlabBase()), src.FixedSlabBase(), src.FixedSlabBytes(),
                          hipMemcpyDeviceToDevice, 0));
    for (const auto& [to, from] : rings)
      HIP_OK(hipMemcpyAsync(to, from, size_t(kQsaRawSlots) * kQsaRawDim * sizeof(float), hipMemcpyDeviceToDevice, 0));
    dst.gdn_lazy = src.gdn_lazy;
    dst.gdn_bf16 = src.gdn_bf16;
    dst.gdn_bf16_unknown = src.gdn_bf16_unknown;
    dst.hist = src.hist;
    dst.retained = src.retained;
    return true;
  }

  void RestorePagedPrefixState(int slot, std::span<const int> prefix_tokens) {
    SequenceState& s = *sequences_.at(size_t(slot));
    s.hist.assign(prefix_tokens.begin(), prefix_tokens.end());
    const size_t n = prefix_tokens.size();
    if (!RetainedPrefix::FromFields({n, n, n, 0}, s.retained)) {
      throw std::logic_error("invalid paged prefix retained state");
    }
  }

  // Retain full output-Hadamard blocks, not individual trellis columns.
  void DraftHead(const std::vector<int>& blocks, bool last_only, bool dense = false, bool adapt = false) {
    // A resident harness reconfigures the head between requests. Dense mode
    // owns its uploaded selection; block mode's mapping belongs to block_head_.
    if (draft_dense_) {
      HIP_OK(hipFree(draft_dense_));
      if (draft_blocks_) HIP_OK(hipFree(draft_blocks_));
    }
#ifdef QWEN4_MODEL_TARGET
    // Captured nodes own the current draft head's device addresses.
    draft_graph_.Clear();
    if (bf16_draft_blocks_dev_) {
      HIP_OK(hipFree(bf16_draft_blocks_dev_));
      bf16_draft_blocks_dev_ = nullptr;
    }
    bf16_draft_q_.reset();
    bf16_draft_active_ = false;
    bf16_draft_dense_ = false;
    bf16_draft_adaptive_ = false;
    bf16_draft_blocks_host_.clear();
    bf16_draft_seen_.clear();
#endif
    draft_q_.reset();  // it reads the block head's tiles
    block_head_.reset();
    draft_blocks_ = nullptr;
    draft_dense_ = nullptr;
    draft_size_ = 0;
    draft_head_.O = 0;
    draft_last_only_ = last_only || !blocks.empty();
    if (blocks.empty()) return;
    const int limit = dense ? kVocab : kVocab / 128;
    if (!ValidDraftSelection(blocks, limit)) {
      std::fprintf(stderr, "draft selection must be sorted unique IDs in [0, %d)\n", limit);
      std::exit(2);
    }
#ifdef QWEN4_MODEL_TARGET
    if (m_.head.IsBf16()) {
      bf16_draft_active_ = true;
      bf16_draft_dense_ = dense;
      bf16_draft_adaptive_ = !dense && adapt;
      bf16_draft_blocks_host_ = blocks;
      const size_t cap = dense ? blocks.size() : (adapt ? (size_t)(kVocab / 128) : blocks.size());
      HIP_OK(hipMalloc(&bf16_draft_blocks_dev_, cap * sizeof(int)));
      HIP_OK(hipMemcpy(bf16_draft_blocks_dev_, blocks.data(), blocks.size() * sizeof(int), hipMemcpyHostToDevice));
      draft_blocks_ = bf16_draft_blocks_dev_;
      if (dense) {
        draft_size_ = (int)blocks.size();
      } else {
        draft_head_.O = (int)blocks.size() * 128;
        if (adapt) {
          bf16_draft_seen_.assign(kVocab / 128, 0);
          for (int b : blocks) bf16_draft_seen_[size_t(b)] = 1;
        }
      }
      const int v = dense ? draft_size_ : draft_head_.O;
      std::fprintf(stderr, "draft head %d tokens, %.2f MB, BF16 %s (zero copy)\n",
                   v, (double)v * kHidden * 2 / 1e6, dense ? "selected rows" : "blocks");
      // Low-bit BF16 draft head (proposer-only, exact BF16 rescoring of top-8 blocks):
      // defaults to q2 on Qwen4 BF16 unless CRUCIBLE_DRAFT_HEAD=exl3 (exact BF16) or q4 is set.
      const int bf16_q_bits = [] {
        const char* raw = crucible::SwitchText("CRUCIBLE_DRAFT_HEAD");
        if (!raw || !*raw) return 2;
        return ResolveDraftHeadBits(raw);
      }();
      if (!dense && bf16_q_bits > 0) {
        const int cap_blocks = adapt ? std::min(kDraftQMaxBlocks, std::max((int)blocks.size() + 256, 768))
                                     : (int)blocks.size();
        bf16_draft_q_ = std::make_unique<qwen4::Bf16DraftQuantHead>(
            m_.head.bf16, bf16_draft_blocks_dev_, (int)blocks.size(), cap_blocks, bf16_q_bits, m_.head.huff);
        HIP_OK(hipDeviceSynchronize());
        std::fprintf(stderr, "draft head q%d (BF16 GPU-quantized): %d tokens, %.2f MB coarse copy, %d blocks rescored\n",
                     bf16_q_bits, bf16_draft_q_->Vocabulary(), bf16_draft_q_->Bytes() / 1e6, kDraftQBlocks);
      }
      return;
    }
#endif
    if (m_.head.IsBf16()) return;
    if (dense) {
      draft_blocks_ = Upload(blocks);
      draft_size_ = (int)blocks.size();
      draft_dense_ = PackDraftDense(m_.head, blocks);
      std::fprintf(stderr, "draft head %d tokens, %.2f MB, fp16 selected rows\n",
                   draft_size_, (double)draft_size_ * kHidden * sizeof(__half) / 1e6);
      return;
    }
#ifdef QWEN4_MODEL_TARGET
    const bool build_front = !dflash2_;
#else
    constexpr bool build_front = true;
#endif
    block_head_ = std::make_unique<BlockDraftHead>(m_.head, blocks, adapt, build_front);
    RebuildDraftHead();
    std::fprintf(stderr, "draft head %d tokens, %.2f MB, original EXL3 blocks\n",
                 draft_head_.O, (double)draft_head_.O * (m_.head.I * m_.head.K / 8 + 2) / 1e6);
    // CRUCIBLE_DRAFT_HEAD=q4|q2 (draft_quant.h): defaults to q2 and supports adaptive block append.
    const int exl3_q_bits = [] {
      const char* raw = crucible::SwitchText("CRUCIBLE_DRAFT_HEAD");
      if (!raw || !*raw) return 2;
      return ResolveDraftHeadBits(raw);
    }();
    if (exl3_q_bits > 0) {
      const int cap_blocks = adapt ? std::min(kDraftQMaxBlocks, std::max((int)blocks.size() + 256, 768))
                                   : (int)blocks.size();
      // Use WMMA tile-pair layout for DFlash2 multi-row drafting (n=3..16); keep DraftQGemv for MTP (n=1).
      draft_q_ = std::make_unique<DraftQuantHead>(m_.head, block_head_->Weights(), blocks, exl3_q_bits, cap_blocks,
                                                  !build_front);
      HIP_OK(hipDeviceSynchronize());
      std::fprintf(stderr, "draft head q%d (CRUCIBLE_DRAFT_HEAD): %d tokens, %.2f MB coarse copy, %d blocks rescored\n",
                   exl3_q_bits, draft_q_->Vocabulary(), draft_q_->Bytes() / 1e6, kDraftQBlocks);
    }
  }

  void ObserveDraft(const int* tokens, int count) {
#ifdef QWEN4_MODEL_TARGET
    if (bf16_draft_active_ && bf16_draft_adaptive_) {
      const size_t before = bf16_draft_blocks_host_.size();
      for (int i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= kVocab) std::abort();
        const int b = tokens[i] / 128;
        if (!bf16_draft_seen_[size_t(b)]) {
          bf16_draft_seen_[size_t(b)] = 1;
          bf16_draft_blocks_host_.push_back(b);
        }
      }
      if (bf16_draft_blocks_host_.size() > before) {
        const int added = (int)(bf16_draft_blocks_host_.size() - before);
        HIP_OK(hipMemcpyAsync(bf16_draft_blocks_dev_ + before, bf16_draft_blocks_host_.data() + before,
                              (size_t)added * sizeof(int), hipMemcpyHostToDevice, 0));
        draft_head_.O = (int)bf16_draft_blocks_host_.size() * 128;
        if (bf16_draft_q_ && !bf16_draft_q_->AppendBlocks(bf16_draft_blocks_dev_ + before, added)) {
          bf16_draft_q_.reset();
        }
      }
      return;
    }
#endif
    if (block_head_) {
      const size_t before = block_head_->Blocks().size();
      if (block_head_->Observe(tokens, count)) {
        RebuildDraftHead();
        if (draft_q_) {
          const int added = (int)(block_head_->Blocks().size() - before);
          if (!draft_q_->AppendBlocks(m_.head, block_head_->Blocks().data() + before, added)) draft_q_.reset();
        }
      }
    }
  }
  float DraftMargin() const { return draft_margin_; }
  int DraftVocabulary() const {
#ifdef QWEN4_MODEL_TARGET
    if (bf16_draft_active_) return bf16_draft_dense_ ? draft_size_ : draft_head_.O;
#endif
    return draft_dense_ ? draft_size_ : draft_head_.O;
  }
  // Bytes of one row of the block draft head (EXL3 tiles plus the fp16 scale, or BF16 row).
  size_t DraftTokenBytes() const {
    return m_.head.IsBf16() ? (size_t)m_.head.I * 2 : (size_t)m_.head.I * m_.head.K / 8 + 2;
  }

  void Reset() {
    sequence_->Reset();
    ClearPendingSideLists();
    overlap_logits_.Clear();
    head_screen_ws_.active = false;
    head_screen_plan_ = nullptr;
#ifdef QWEN4_MODEL_TARGET
    if (dflash2_) dflash2_->Reset(ActiveStream());
#endif
  }

  void LoadLmHeadLora(const crucible::LmHeadLoraHost& host) {
    lm_head_lora_.Load(host);
    std::fprintf(stderr, "lm_head lora: r=%d alpha=%.6g scale=%.6g dtype=%s sha256=%.16s\n",
                 host.cfg.r, host.cfg.lora_alpha, host.cfg.scale, host.dtype.c_str(), host.sha256.c_str());
  }
  void LoadLmHeadLora(const std::string& dir) {
    LoadLmHeadLora(crucible::LoadLmHeadLora(dir, kHidden, kVocab));
  }
  bool HasLmHeadLora() const { return lm_head_lora_.dev.Valid(); }
  const std::string& LmHeadLoraSha256() const { return lm_head_lora_.sha256; }
#ifdef QWEN4_MODEL_TARGET
  void LoadDFlash2(const std::string& dir, int slots = 1) {
    draft_graph_.Clear();
    if (slots > 1 && loop_request_)
      throw std::invalid_argument("batched --dflash requires a single target pass");
    dflash2_ = std::make_unique<qwen4::DFlash2Drafter>(dir, true, slots);
  }
  void DFlashStart(int slot, int prompt_end) { dflash2_->Reset(slot, prompt_end); }
  bool DFlashExtend(int slot, int prompt_end, int live) { return dflash2_->ExtendWindow(slot, prompt_end, live); }
  bool HasDFlash2() const { return dflash2_ != nullptr; }
  void DFlashCommit(int pos0, int count, int row_offset = 0) {
    if (!dflash2_) return;
    const bool standalone = prof_ && marks_.empty();
    if (standalone) Mark("start");
    dflash2_->CommitContext(ActiveStream(), pos0, count, row_offset);
    if (prof_) Mark("dflash_commit");
    if (standalone) Collect();
  }
  void DFlashCommitPacked(std::span<const qwen4::DFlashCommitSpan> spans) {
    const bool standalone = prof_ && marks_.empty();
    if (standalone) Mark("start");
    dflash2_->CommitPacked(spans);
    if (prof_) Mark("dflash_commit");
    if (standalone) Collect();
  }
  // On the EXL3 block head the entire diffusion pass, vocabulary projection, rescoring and
  // transition walk need one launch and one readback. Verification remains target-only.
  qwen4::DFlashSelection ReplayDFlash(int slot, qwen4::DFlashStep step, int block_size = qwen4::kDFlashBlock) {
    const int B = std::clamp(block_size, qwen4::kDFlashBlock, qwen4::kDFlashMaxBlock);
    const int rows = B - 1;
    const Group& hg = PlansFor(rows).head;
    const int width = draft_q_->Vocabulary();
    const auto stream = draft_graph_.Replay({slot, dflash2_->Splits(step), width, B}, step,
        [&](hipStream_t capture, qwen4::DFlashStep params) {
          dflash2_->ForwardBlock(m_.embed, nullptr, true, slot, params, x_, capture, {}, B);
          LinInKernel<<<(hg.nin + 7) / 8, 256, 0, capture>>>(hg.d_jobs, hg.d_in, hg.nin);
          draft_q_->Score(hg.jobs[0].xh, rows, logits_, draft_blocks_, nullptr, capture);
          dflash2_->LaunchSelector(x_, logits_, width, width, draft_blocks_, params, capture, {}, rows);
        });
    return dflash2_->ReadSelection(stream, rows);
  }
  template <int N>
  std::array<qwen4::DFlashSelection, N> DFlashPacked(const std::array<int, N>& slots,
                                                     const std::array<int, N>& tokens) {
    static_assert(N == 2 || N == 4);
    SelectStream(slots[0]);
    std::array<qwen4::DFlashPartner, N - 1> peers;
    for (int i = 1; i < N; ++i) {
      const int pos = int(sequences_.at(slots[i])->hist.size());
      peers[i - 1] = {slots[i], dflash2_->Step(slots[i], pos, tokens[i])};
    }
    return qwen4::DFlashUnpack<N>(DFlashDraft(tokens[0], int(Length()), false, peers));
  }
  qwen4::DFlashSelection DFlashDraft(int anchor_tok, int cur_pos, bool full_head,
                                     std::span<const qwen4::DFlashPartner> peers = {},
                                     int block_size = qwen4::kDFlashBlock) {
    const int slot = ActiveStream();
    const int B = !peers.empty() ? qwen4::kDFlashBlock
                                 : std::clamp(block_size, qwen4::kDFlashBlock, qwen4::kDFlashMaxBlock);
    const int proposals = B - 1;
    const auto step = dflash2_->Step(slot, cur_pos, anchor_tok);
    head_screen_ws_.active = false;
    if (peers.empty() && !prof_ && !full_head && draft_blocks_ && draft_q_ && !m_.head.IsBf16())
      return ReplayDFlash(slot, step, B);
    profile_scope_ = "dflash2:";
    Mark("start");
    dflash2_->ForwardBlock(m_.embed, nullptr, true, slot, step, x_, nullptr, peers, B);
    Mark("dflash_body");
    const bool block_head = draft_blocks_ && !full_head;
    const bool bf16_q_head = m_.head.IsBf16() && block_head && bf16_draft_q_;
    const bool exl3_q_head = !m_.head.IsBf16() && block_head && draft_q_;
    int stride = kVocab, V = kVocab;
    const int* b_ids = nullptr;
    if (m_.head.IsBf16()) {
      if (bf16_q_head) {
        bf16_draft_q_->Score(x_, xh_, proposals, logits_, draft_blocks_, nullptr);
        stride = draft_head_.O;
        V = draft_head_.O;
        b_ids = draft_blocks_;
      } else {
        qwen4::LaunchBf16LinearView(m_.head.bf16, m_.head.huff, kVocab, kHidden, x_, kHidden, logits_, kVocab, nullptr,
                                    proposals, false, false);
        if (lm_head_lora_.dev.Valid())
          crucible::LaunchLmHeadLoraAdd(lm_head_lora_.dev, x_, kHidden, logits_, kVocab, lm_head_lora_.mid,
                                        proposals, 0);
      }
    } else if (exl3_q_head) {
      const Group& hg = PlansFor(proposals).head;
      LinInKernel<<<(hg.nin + 7) / 8, 256>>>(hg.d_jobs, hg.d_in, hg.nin);
      draft_q_->Score(hg.jobs[0].xh, proposals, logits_, draft_blocks_, nullptr);
      stride = draft_head_.O;
      V = draft_head_.O;
      b_ids = draft_blocks_;
    } else {
      const Plans& P7 = PlansFor(proposals);
      lookahead_.Start(P7.policy);
      RunGroup(P7.head, true, true);
      lookahead_.Stop();
      if (lm_head_lora_.dev.Valid())
        crucible::LaunchLmHeadLoraAdd(lm_head_lora_.dev, x_, kHidden, logits_, kVocab, lm_head_lora_.mid,
                                      proposals, 0);
    }
    Mark("dflash_head");
    dflash2_->LaunchSelector(x_, logits_, stride, V, b_ids, step, nullptr, peers, proposals);
    auto out = dflash2_->ReadSelection(nullptr, proposals);
    Mark("dflash_select");
    Collect();
    return out;
  }
#endif

  // gen --jobs: returns every piece of per-request state to its value after construction.
  // Weights, decode and prefill plans, and warmup stay.
  void ResetForJob() {
    HIP_OK(hipDeviceSynchronize());
    for (const DeviceSpan& span : sequence_->Spans())
      HIP_OK(hipMemset(const_cast<void*>(span.pointer), 0, span.bytes));
    sequence_->hist.clear();
    sequence_->retained.Reset();
    sequence_->gdn_lazy = false;
    sequence_->gdn_bf16 = false;
    sequence_->gdn_bf16_unknown = false;
    DraftHead({}, true);
    draft_margin_ = INFINITY;
    overlap_.reset();
    overlap_logits_.Clear();
    head_screen_ws_.active = false;
    head_screen_plan_ = nullptr;
    head_screen_hint_ = crucible::HeadScreenHint::kTopK;
    for (auto& mark : marks_) HIP_OK(hipEventDestroy(mark.first));
    marks_.clear();
    prof_ = false;
    ptime_.clear();
    ecount_ = nullptr;
    ClearExpertCounts();
    HIP_OK(hipDeviceSynchronize());
  }

#if CRUCIBLE_DEBUG_NONFINITE & 13
  // Debug hooks after each trunk layer (Dump calls this for every pass, also without a dump directory).
  // idx: layers done (0 after the embedding). H: the pass's rows, ldh floats apart.
  void DebugAfterLayer(int idx, int R, float* H, int ldh) {
#if CRUCIBLE_DEBUG_NONFINITE & 1
    ScanNonfiniteRows(H, R, ldh, kWide);
#endif
#if CRUCIBLE_DEBUG_NONFINITE & 8
    // FLIP: the real-binary negative control of the gates. One low bit of row 0 after layer 1, every pass.
    if (idx == 2) FlipLowBitKernel<<<1, 1>>>(H);
#endif
#if CRUCIBLE_DEBUG_NONFINITE & 4
    InjectAfterLayer(idx, R, H, ldh);
#endif
  }
#endif
#if CRUCIBLE_DEBUG_NONFINITE & 4
  // Inject probe: the plan comes from ParseInjectPlan (layers/nonfinite_probe.h).
  std::optional<InjectPlan> inject_;
  void SetInject(const std::string& spec) { inject_ = ParseInjectPlan(spec); }
  // (stream, position) of row r of the current pass. Every pass appends its tokens to hist first.
  std::pair<int, int> RowAt(int r, int R) const {
    for (const auto& span : verify_spans_)
      if (r >= span.row && r < span.row + span.rows) return {span.stream, span.pos + r - span.row};
    if (!batch_streams_.empty()) {
      const int s = batch_streams_[r];
      return {s, (int)sequences_[s]->hist.size() - 1};
    }
    return {ActiveStream(), (int)sequence_->hist.size() - R + r};
  }
  void InjectAfterLayer(int idx, int R, float* H, int ldh) {
    if (!inject_ || inject_->done || idx != inject_->layer + 1) return;
    InjectPlan& p = *inject_;
    for (int r = 0; r < R; ++r) {
      const auto [stream, pos] = RowAt(r, R);
      if (stream != p.stream || pos < p.pos || size_t(stream) >= sequences_.size()) continue;
      SequenceState& s = *sequences_[stream];
      void* at;
      if (p.kind == "hidden") at = H + (size_t)r * ldh;
      else if (p.kind == "kv") {
        const auto& c = s.qc.at(p.layer);
        at = (c.kv_layout == kQsaKvLayoutQ8 || c.kv_layout == kQsaKvLayoutQ8Q4_1)
                 ? static_cast<void*>(reinterpret_cast<uint8_t*>(c.k) + (size_t)p.pos * kQsaQ8PosBytes + kHeadDim)
                 : static_cast<void*>(c.k + (size_t)p.pos * 512);
      }
      else if (p.kind == "index") at = QsaPoolElemPtr(s.qc.at(p.layer).ik_pool, p.pos / 4, 0, s.qc.at(p.layer).pool_bf16);
      else at = s.gstate.at(p.layer);
      if (p.kind == "kv") HIP_OK(hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(at), 0x7e00, 1, 0));
      else if (p.kind == "index" && s.qc.at(p.layer).pool_bf16)  // a BF16 quiet NaN in dim 0 of the block
        HIP_OK(hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(at), 0x7fc0, 1, 0));
      else HIP_OK(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(at), 0x7fc00000, 1, 0));
      p.done = true;
      std::fprintf(stderr, "debug inject: %s layer %d stream %d position %d (row %d of %d, at position %d)\n",
                   p.kind.c_str(), p.layer, stream, p.pos, r, R, pos);
      return;
    }
  }
#endif

  // Reads the state that ResetForJob must clear, including device buffers. scratch: caller buffers that must be zero.
  // This checks the reset, not completeness: projection and prefill scratch is not cleared or checked.
  GenJobState JobState(const std::vector<DeviceSpan>& scratch) {
    GenJobState s;
    s.history = sequence_->hist.size();
    s.retained_clean = sequence_->retained.Clean();
    s.sequences = sequences_.size();
    s.active_first = !sequences_.empty() && sequence_ == sequences_[0].get();
    s.batch_streams = batch_streams_.size();
    s.verification_spans = VerificationSpansActive();
    s.sequence_zero = DeviceSpansZero(sequence_->Spans());
    s.scratch_zero = DeviceSpansZero(scratch);
    s.draft_selection = draft_blocks_ || draft_dense_ || block_head_;
    s.draft_last_only = draft_last_only_;
    s.draft_margin_reset = std::isinf(draft_margin_) && draft_margin_ > 0;
    s.overlap_head = overlap_ != nullptr;
    s.profile = prof_;
    s.profile_entries = ptime_.size();
    s.profile_marks = marks_.size();
    s.expert_counting = ecount_ != nullptr;
    s.expert_counts_zero = !ecbuf_ || DeviceSpansZero({{ecbuf_, sizeof(unsigned long long) * 4 * (kPackedRows + 1)}});
    return s;
  }

  // S_true in every GDN state of `s` before a small-row forward reads it (a bulk prefill or a restore may
  // have left the lazy form, prefill_gdn.h). Once per request; a no-op kernel for heads whose scale is 1.
  // When CRUCIBLE_GDN_STATE_BF16=1, also packs the materialized state into tight BF16 once before decode/verify.
  void MaterializeGdn(SequenceState& s) {
    if (NeedGdnMaterializeFp32Unpack(gdn_state_bf16_, s.gdn_bf16, s.gdn_bf16_unknown)) EnsureGdnFp32(s);
    if (s.gdn_lazy) {
      std::vector<float*> states;
      for (const auto& [layer, state] : s.gstate) states.push_back(state);
      prefill::LaunchGdnMaterialize(states);
      s.gdn_lazy = false;
    }
    if (NeedGdnPackToBf16(gdn_state_bf16_, s.gdn_bf16, s.gdn_bf16_unknown)) {
      std::vector<float*> states;
      for (const auto& [layer, state] : s.gstate) states.push_back(state);
      LaunchGdnStateFp32ToBf16(states);
      s.gdn_bf16 = true; s.gdn_bf16_unknown = false;
    }
  }
  void EnsureGdnFp32(SequenceState& s) {
    if (!NeedGdnUnpackToFp32(s.gdn_bf16, s.gdn_bf16_unknown)) return;
    std::vector<float*> states;
    for (const auto& [layer, state] : s.gstate) states.push_back(state);
    LaunchGdnStateBf16ToFp32(states);
    s.gdn_bf16 = false; s.gdn_bf16_unknown = false;
  }

  // Runs rows tokens[0..R) at positions pos0..pos0+R-1; returns greedy ids.
  // replay: accepted draft rows of the previous forward to fold into GDN state;
  // commit: rows of this forward whose GDN updates are certain (R unless verifying).
  std::vector<int> Forward(const int* tokens, int R, int replay, int commit,
                           const std::string& dump = "", int mtp_pos = -1) {
    InPrefillScope decode_scope(in_prefill_, false);
    pass_wait_.Begin(false);
    SettlePleSide();
    ClearPendingSideLists();
    SideListGuard side_guard{side_gdn_sli_, side_qsa_sli_};
    const int pos0 = (int)sequence_->hist.size();
    const int row_limit = R > kMaxRows ? SpanRows() : kMaxRows;
    const int cap = sequence_->EffectiveCapacity(ActivePassLoop());
    if (!ContextRowsFit(pos0, R, cap, row_limit) || !VerifyScratchFits(R, moe_top_k_)) {
      std::fprintf(stderr, "context full or invalid forward row count\n");
      std::exit(1);
    }
    CheckRopeRows(sequence_->hist.size(), R, sequence_->rope_mode);
    if (!ValidTokenIds(std::span(tokens, R), kVocab)) {
      std::fprintf(stderr, "token IDs must be in [0, %d)\n", kVocab);
      std::exit(2);
    }
    if (mtp_pos >= 0 && !OverlappingMtpWindowFits(mtp_pos, R, sequence_->mtp_capacity)) {
      std::fprintf(stderr, "invalid overlapping MTP window\n");
      std::exit(2);
    }
    const std::string state_error = sequence_->retained.Forward(R, replay, commit);
    if (!state_error.empty()) {
      std::fprintf(stderr, "forward state error: %s; use Reset() to start a new sequence\n", state_error.c_str());
      std::exit(1);
    }
    sequence_->hist.insert(sequence_->hist.end(), tokens, tokens + R);
    MaterializeGdn(*sequence_);
    const Plans& P = PlansFor(R);
    lookahead_.Start(P.policy);
    host_tokens_.CopyTo(tok_, tokens, R);
    host_rows_.FillTo(rows_, R * kPleHeads, [&](int64_t* rows) { PleRows(pos0, R, rows); });
    PleRowsUploaded(host_rows_.data(), R * kPleHeads);
    profile_scope_ = "verify:";
    Mark("start");
    EmbedKernel<<<dim3(kHidden / 256, R), 256>>>(m_.embed, tok_, H_);
    OverlayImages(*sequence_, pos0, R, H_, kWide);
    Mark("embed");
    Dump(dump, 0, R);
    LoopPassScope loop_scope(loop_active_passes_, loop_pass_, ActivePassLoop());
    RunActiveTrunk(R, H_, kWide,
                   [&](int) { Ple(R, pos0); Mark("ple"); },
                   [&](int l) { Block(l, m_.L[l], P.L[l], R, pos0, replay, commit); },
                   [&](int l) {
                     Dump(dump, l + 1, R);
                   });
#ifdef QWEN4_MODEL_TARGET
    if (dflash2_ && commit == R) DFlashCommit(pos0, R);
#endif
    if (mtp_pos >= 0) {
      if (!overlap_) overlap_ = std::make_unique<AsyncHead>(confidence_);
      HcRead(m_.final_hc, R, false);
      Mark("hc_mix");
      lookahead_.Stop();
      struct OverlapScope {
        bool& active;
        explicit OverlapScope(bool& flag) : active(flag) { active = true; }
        ~OverlapScope() { active = false; }
      };
      std::vector<int> ids;
      {
        OverlapScope overlap_guard(overlap_active_);
        const crucible::LmHeadLoraDev* const lora_dev = lm_head_lora_.dev.Valid() ? &lm_head_lora_.dev : nullptr;
#ifdef QWEN4_MODEL_TARGET
        if (m_.head.IsBf16()) overlap_->BeginBf16(m_.head.bf16, m_.head.huff, x_, H_, R, lora_dev);
        else
#endif
        overlap_->Begin(P.head, x_, H_, R, lora_dev, head_screen_.get(), head_screen_hint_);
        // Pair each known next token with its exact trunk stack. On rejection,
        // later calls overwrite the unused suffix of the MTP cache.
        Mtp(overlap_->Stacks(), tokens + 1, R - 1, mtp_pos, false);
        ids = overlap_->Finish(H_, R);
      }
      overlap_logits_.Set(sequence_, sequence_->hist.size());
      FinishPleGather();
      side_guard.armed = false;
      return ids;
    }
    overlap_logits_.Clear();
    auto out = Head(m_.final_hc, P, R);
    side_guard.armed = false;
    return out;
  }

  bool CanOverlapMtp(int mtp_pos, int R) const {
    return OverlappingMtpWindowFits(mtp_pos, R, sequence_->mtp_capacity);
  }

  // One MTP step for R consecutive rows at MTP positions mpos..: inputs are
  // trunk (or draft) stacks [R][10240] on the device and the next tokens.
  // Leaves each row's stack in H(). By default only the last ID is scored;
  // earlier IDs are -1. score=false skips the head and returns no IDs.
  // A scored call with the last-row head leaves only the last row's stack in H() (row R - 1): the earlier rows
  // populate only the MTP KV cache (see MtpLastRowMoe / MtpAttentionLastRow). An unscored call (score=false)
  // populates only the MTP KV cache for all R rows (see MtpKvOnly).
  // CRUCIBLE_DRAFT_CHAIN lead (lead_keep set; DraftLead(), scored, the q block head): no host wait. The choice goes
  // to its own pinned slot (MtpLeadWait), the last row's stack to lead_keep (H() is scratch for every later pass),
  // and the call returns no IDs.
  std::vector<int> Mtp(const float* stacks, const int* tokens, int R, int mpos,
                       bool score = true, bool full_head = false, float* lead_keep = nullptr,
                       bool sync_choice = true) {
    InPrefillScope decode_scope(in_prefill_, false);
    pass_wait_.Begin(false);
    if (!ContextRowsFit(mpos, R, sequence_->mtp_capacity, kMaxRows)) {
      std::fprintf(stderr, "MTP context full or invalid row count\n");
      std::exit(1);
    }
    if (!ValidTokenIds(std::span(tokens, R), kVocab)) {
      std::fprintf(stderr, "token IDs must be in [0, %d)\n", kVocab);
      std::exit(2);
    }
    if (lead_keep && (!DraftLead() || !score || full_head))
      throw std::logic_error("an MTP lead needs CRUCIBLE_DRAFT_CHAIN lead, a scored call and the q block head");
    EnsureMtpCache(*sequence_, mpos);
    const Plans& P = PlansFor(R);
    const Plans& P1 = (R > 1) ? PlansFor(1) : P;
    lookahead_.Start(P.policy);
    host_tokens_.CopyTo(tok_, tokens, R);
    profile_scope_ = "mtp:";
    Mark("start");
    MtpInputFusion(P, tok_, stacks, R);
    if (MtpKvOnly(R, score)) {
      MtpAttentionKvOnly(m_.mtp.L, P.L[kLayers], R, mpos);
      lookahead_.Stop();
      Collect();
      return {};
    }
    RunMtpBlock(P, P1, R, mpos, MtpLastRowMoe(R, score), true);
    if (!score) {
      lookahead_.Stop();
      Collect();
      return {};
    }
    if (!draft_last_only_) return Head(m_.mtp.mixer, P, R, true);
    head_screen_ws_.active = false;
    const float* last = H_ + (size_t)(R - 1) * kWide;
    DraftChoice* const out_choice = lead_keep ? choice_lead_ : (sync_choice ? choice_ : nullptr);
    MtpScoreLastRow(last, full_head, out_choice);
    if (lead_keep) {
      HIP_OK(hipMemcpyAsync(lead_keep, last, sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
      Mark("draft_head");
      lookahead_.StopAsync();
      HIP_OK(hipEventRecord(lead_ready_, 0));
      Collect();  // profile runs only: waits for the marks
      ++lead_epoch_;
      return {};
    }
    if (!sync_choice) {
      Mark("draft_head");
      lookahead_.StopAsync();
      Collect();
      return {};
    }
    Mark("draft_head");
    lookahead_.Stop();
    Collect();
    DraftChoice choice;
    HIP_OK(hipMemcpy(&choice, choice_, sizeof(choice), hipMemcpyDeviceToHost));
    draft_margin_ = choice.margin;
    std::vector<int> out(R, -1);
    out.back() = choice.token;
    return out;
  }

  // GPU-resident MTP draft chain: runs `steps` consecutive greedy draft steps on the GPU with one D2H readback.
  // Step 0 catches up `rc` rows at `mpos` (KV-only for 0..rc-2, full R=1 for rc-1); steps 1..steps-1 chain directly
  // from device choice_[k-1].token and H_[0] with zero intermediate H2D/D2D/D2H syncs. Leaves step `steps-1`'s stack
  // in H()[0] so callers may extend the chain if needed.
  std::vector<DraftChoice> MtpChainGpu(const float* stacks, const int* tokens, int rc, int mpos, int steps,
                                       bool full_head = false) {
    InPrefillScope decode_scope(in_prefill_, false);
    pass_wait_.Begin(false);
    if (steps < 1 || steps > kMaxRows || rc < 1 || rc > kMaxRows) {
      std::fprintf(stderr, "invalid MTP chain parameters\n");
      std::exit(2);
    }
    if (!ContextRowsFit(mpos, rc + steps - 1, sequence_->mtp_capacity, kMaxRows + kMaxRows)) {
      std::fprintf(stderr, "MTP context full or invalid chain length\n");
      std::exit(1);
    }
    if (!ValidTokenIds(std::span(tokens, rc), kVocab)) {
      std::fprintf(stderr, "token IDs must be in [0, %d)\n", kVocab);
      std::exit(2);
    }
    if (!draft_last_only_ || ecount_ || !batch_streams_.empty() || VerificationSpansActive()) {
      std::fprintf(stderr, "MtpChainGpu requires single-stream last-row greedy drafting\n");
      std::exit(2);
    }
    EnsureMtpCache(*sequence_, mpos);
    const Plans& P = PlansFor(rc);
    const Plans& P1 = (rc > 1) ? PlansFor(1) : P;
    lookahead_.Start(P1.policy);
    host_tokens_.CopyTo(tok_, tokens, rc);
    profile_scope_ = "mtp:";
    Mark("start");
    // Step 0: rc catch-up rows (0..rc-2 KV-only, rc-1 full R=1 on row 0).
    MtpInputFusion(P, tok_, stacks, rc);
    RunMtpBlock(P, P1, rc, mpos, rc > 1, false);
    MtpScoreLastRow(H_, full_head, choice_);
    Mark("draft_head");
    // Steps 1..steps-1: R=1 directly from device choice_[k-1].token and H_[0].
    for (int k = 1; k < steps; ++k) {
      MtpInputFusion(P1, &choice_[k - 1].token, H_, 1);
      RunMtpBlock(P1, P1, 1, mpos + rc + k - 1, false, false);
      MtpScoreLastRow(H_, full_head, choice_ + k);
      Mark("draft_head");
    }
    lookahead_.Stop();
    Collect();
    std::vector<DraftChoice> out(static_cast<size_t>(steps));
    HIP_OK(hipMemcpy(out.data(), choice_, sizeof(DraftChoice) * static_cast<size_t>(steps), hipMemcpyDeviceToHost));
    draft_margin_ = out.back().margin;
    return out;
  }

  // An unscored single-stream MTP call (overlap catch-up, warmup, flush) only populates the MTP KV/index cache.
  bool MtpKvOnly(int R, bool score) const {
    return !score && R >= 1 && R <= kMaxRows && !ecount_ && batch_streams_.empty() && !VerificationSpansActive();
  }

  // A scored call with the last-row head reads only the last row after the MTP layer: the HC mixer and the draft head
  // take row R - 1, and every caller chains from that row's stack. Catch-up rows 0..R-2 populate only the MTP KV/index
  // cache (skipping q_proj, QSA select/attn, o_proj, and MoE); row R - 1 runs full R = 1 attention and MoE. The expert
  // counter keeps the R-row pass, so its MTP counts stay those of every row. Verification commits the target's tokens,
  // so the output does not change.
  bool MtpLastRowMoe(int R, bool score) const {
    return score && draft_last_only_ && R > 1 && !ecount_ && batch_streams_.empty() && !VerificationSpansActive();
  }

  // CRUCIBLE_DRAFT_CHAIN lead: the first MTP pass of the next round, launched at the end of a solo step (after the
  // accept), so it runs while the server handles the step's tokens: Mtp with `lead_keep` (see there). LeadEpoch()
  // names the latest such pass; MtpLeadWait(epoch) gives its choice.
  bool DraftLead() const { return draft_chain_.lead && draft_last_only_ && draft_blocks_ && !draft_dense_ && draft_q_; }
  uint64_t LeadEpoch() const { return lead_epoch_; }
  // The choice of the lead `epoch` (the host spins on its event); sets DraftMargin() as Mtp does.
  DraftChoice MtpLeadWait(uint64_t epoch) {
    if (epoch == 0 || epoch != lead_epoch_) throw std::logic_error("MtpLeadWait: the lead is not the latest");
    for (hipError_t e; (e = hipEventQuery(lead_ready_)) != hipSuccess;)
      if (e != hipErrorNotReady) HIP_OK(e);
    const DraftChoice choice = *choice_lead_;
    draft_margin_ = choice.margin;
    return choice;
  }

  // Builds the plans before the ready report, so the first packed step does
  // not allocate and the startup memory report holds the packed-row plans.
  // max_rows > 0 caps warmed packed plans to session.PassRows() (bounded by kPackedRows).
  void WarmPlans(int max_rows = 0) {
    for (int r = 1; r <= kMaxRows; ++r) PlansFor(r);
    const int cap = max_rows > 0 ? std::min(max_rows, kPackedRows) : kPackedRows;
    if (sequences_.size() > 1 && MaxPassRows() > kMaxRows)
      for (int r = kMaxRows + 1; r <= cap; ++r) PlansFor(r);
    else if (span_rows_ > kMaxRows && MaxPassRows() > kMaxRows)
      for (int r = kMaxRows + 1; r <= std::min(span_rows_, cap); ++r) PlansFor(r);
  }
  // Rows of one lone verify span (CRUCIBLE_SPEC_SPAN): span_rows_ where the engine runs passes of that many rows
  // (MaxPassRows), else kMaxRows. The first call with a span builds the 16-row plans.
  int SpanRows() { return span_rows_ > kMaxRows && MaxPassRows() >= span_rows_ ? span_rows_ : kMaxRows; }

  // Rows one packed verify pass may hold (pass_rows.h): kMaxRows when a static
  // group has neither front order nor chunk-aligned spans. The first call
  // with packing allowed builds the 16-row plans.
  int MaxPassRows() {
    if (max_pass_rows_) return max_pass_rows_;
    if (m_.native_fp8_bf16) {
      max_pass_rows_ = crucible::MaxPassRows(true);
      return max_pass_rows_;
    }
    const Plans& P = PlansFor(kPackedRows);
    bool fit = true;
    for (int l = 0; l < kLayers && fit; ++l) fit = PackedFits(P.L[l].a_in) && PackedFits(P.L[l].a_out);
    fit = fit && PackedFits(P.head);
    max_pass_rows_ = crucible::MaxPassRows(fit);
    return max_pass_rows_;
  }
  // Maximum total rows in one grouped MtpSpans pass (up to kPackedRows when the MTP block fits packed passes).
  int MtpMaxRows() {
    if (mtp_max_rows_) return mtp_max_rows_;
    if (m_.mtp.L.moe.is_fp8 && !m_.native_fp8_bf16) {
      mtp_max_rows_ = kMaxRows;
      return mtp_max_rows_;
    }
    const int cap = MaxPassRows();
    if (cap <= kMaxRows || m_.native_fp8_bf16) {
      mtp_max_rows_ = cap;
      return mtp_max_rows_;
    }
    const Plans& P = MtpPlansFor(cap);
    bool fit = PackedFits(P.L[kLayers].a_in) && PackedFits(P.L[kLayers].a_out);
    if (!P.mtp_in.jobs.empty()) fit = fit && PackedFits(P.mtp_in);
    mtp_max_rows_ = fit ? cap : kMaxRows;
    return mtp_max_rows_;
  }

  void SetPhaseRouting(int top_k, bool alpha_norm) {
    const int width = top_k ? top_k : moe_routing_.top_k;
    if (width < 1 || width > moe_capacity_ || width > kExperts)
      throw std::invalid_argument("think_moe_top_k exceeds the scratch plan");
    moe_top_k_ = width;
    moe_slots_ = width + 1;
    moe_alpha_norm_ = top_k ? alpha_norm && width != kTopK : moe_routing_.alpha_norm;
  }

  static void ReportMemory(const char* phase) {
    size_t free, total;
    HIP_OK(hipMemGetInfo(&free, &total));
    std::fprintf(stderr, "memory %s: device free %zu / %zu bytes\n", phase, free, total);
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while (std::getline(mem, line))
      if (line.starts_with("MemAvailable:") ||
          (line.starts_with("CmaFree:") && line.find_first_of("123456789") != std::string::npos))
        std::fprintf(stderr, "memory %s: %s\n", phase, line.c_str());  // free CMA: not for GPU memory (issue 18)
  }

  // between: optional decode passes between layers (prefill_interleave.h); ignored where InterleaveAllowed fails.
  // keep: the first row whose final trunk stacks (H()) the caller reads after the call; R if none. A chunk
  // without predict and without kept rows skips the last layer's output (PrefillPrunes).
  std::vector<int> Prefill(const int* tokens, int R, const std::string& dump = "", bool predict = true,
                           const PrefillBetween* between = nullptr, int keep = 0);
  struct PrefillSpan {
    int stream = 0;
    const int* tokens = nullptr;
    int rows = 0;
    bool predict = true;
  };
  int PhaseMoePrefillRows(int width) const {
    if (prefill_rows_ <= 0) return 0;
    return crucible::PhaseMoePrefillRowLimit(width, pf_launch_rows_, pf_moe_slots_, pf_moe_plain_slots_,
                                             pf_moe_all_tile_, kPrefillMoeTileRows, prefill_rows_);
  }
  bool CanPrefillBatch() const {
    if (prefill_rows_ < 64 ||
        !crucible::PrefillBatchAllowedByAddons(abl_y_ != nullptr, abl_request_, loop_loaded_, loop_request_) ||
        route_dump_ || interleave_check_ || crucible::SwitchText("CRUCIBLE_QSA_CAPTURE_DIR"))
      return false;
    return true;
  }
  std::vector<int> PrefillBatch(const std::vector<PrefillSpan>& spans);
  // Bulk MTP warm-up (mtp_bulk.h): writes the MTP cache rows of `count` pairs at MTP positions mpos.. with the
  // prefill kernels and returns true, or returns false (nothing written) when the 8-row path must run. Pair j pairs
  // stack j with tokens[j]: stack 0 is `first` when set, and the others are consecutive rows of `rows` (kWide floats
  // each). It overwrites H() and the row scratch, so callers copy the stacks they still need first.
  bool MtpWarm(const float* first, const float* rows, const int* tokens, int count, int mpos);
  // mtp_rows: committed rows of the MTP cache; stk and carry: the MTP pair buffers (optional).
  void DumpState(const std::string& dir, int mtp_rows = 0, const float* stk = nullptr, const float* carry = nullptr);
  void ResetProfile() { ptime_.clear(); }
  // The final trunk stacks of the last decode, verify or small-row pass (at most kPackedRows rows). A bulk Prefill
  // leaves its rows in the padded buffer: read them with CopyPrefillStacks.
  float* H() { return H_; }
  // Copies the final trunk stacks of rows [first, first + rows) of the last Prefill call to dst (tight rows, null
  // stream). Call it before any other device work, which may write that buffer.
  void CopyPrefillStacks(float* dst, int first, int rows) const {
    if (first < 0 || rows < 1 || first + rows > last_prefill_rows_) std::abort();
    const int ldh = PrefillHStride(last_prefill_rows_);
    if (last_prefill_h_fp16_) {
      Fp16RowsToFp32Kernel<<<dim3(kWide / 1024, rows), 256>>>(
          PrefillHFp16(last_prefill_rows_, first), ldh, dst, kWide, rows);
      return;
    }
    HIP_OK(hipMemcpy2DAsync(dst, kWide * sizeof(float), PrefillH(last_prefill_rows_) + (size_t)first * ldh,
                            ldh * sizeof(float), kWide * sizeof(float), rows, hipMemcpyDeviceToDevice, 0));
  }
  void Truncate(size_t n) {
    overlap_logits_.Clear();
    const std::string state_error = sequence_->retained.Truncate(n);
    if (!state_error.empty()) {
      std::fprintf(stderr, "truncate state error: %s; use Reset() to start a new sequence\n", state_error.c_str());
      std::exit(1);
    }
    sequence_->hist.resize(n);
    SettlePleSide();
  }
  size_t Length() const { return sequence_->hist.size(); }
  int Context() const { return ctx_; }

  const float* logits() const {
    EnsureFullTargetLogits(false);
    return logits_;
  }
  crucible::HeadScreenHint SetHeadScreenHint(crucible::HeadScreenHint hint) {
    const auto prev = head_screen_hint_;
    head_screen_hint_ = hint;
    return prev;
  }
  bool HasHeadScreen() const { return head_screen_ != nullptr; }
  bool HasDeepConf() const { return confidence_ != nullptr; }
  bool ServeConfidenceReady() const { return configured_confidence_ != nullptr; }
  void SetServeConfidence(bool on) { confidence_ = on ? configured_confidence_ : nullptr; }
  double TokenConfidence(int row) {
    if (!confidence_ || size_t(row) >= confidence_->Rows().size()) throw std::logic_error("missing target head row");
    return ConfidenceTracker::DeviceConfidence(confidence_->Rows()[row]);
  }
  SequenceState& ActiveSequence() { return *sequence_; }

  // ---- image input (serve --vision 1) ----
  void EnableVision(const std::string& dir) {
    if (vision_) return;
    vision_ = std::make_unique<VisionEncoder>(dir, partial_, partial_capacity_, xh_, xh_capacity_);
    ReportMemory("vision");
  }
  bool HasVision() const { return vision_ != nullptr; }

  // Binds a request's images to state before its prompt runs. Images that end inside the first
  // `cached` prompt tokens come from a restored snapshot: they need no encoder pass and no pixels.
  // Deferred binding leaves the encoder work to EncodeVisionSlice (batch serve runs it between other
  // sessions' commands); otherwise it runs here. Returns the encoder seconds (device time included).
  double BindImages(SequenceState& state, const std::vector<ImageInput>& images, size_t cached,
                    bool deferred = false) {
    ClearImages(state);
    if (images.empty()) return 0;
    if (!vision_) throw std::runtime_error("this engine runs without the vision tower; start serve with --vision 1");
    const auto t0 = std::chrono::steady_clock::now();
    const auto table = MropeTable(images, size_t(state.capacity));
    if (!state.mrope) HIP_OK(hipMalloc(&state.mrope, table.size() * sizeof(int)));
    HIP_OK(hipMemcpy(state.mrope, table.data(), table.size() * sizeof(int), hipMemcpyHostToDevice));
    for (const size_t i : ImagesToEncode(images, cached)) {
      state.vision_images.push_back({images[i]});
      state.image_spans.push_back({images[i].offset, images[i].Tokens(), nullptr});
    }
    state.mrope_on = true;
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!deferred)
      while (VisionSlicesLeft(state)) seconds += EncodeVisionSlice(state);
    return seconds;
  }
  int VisionSlicesLeft(const SequenceState& state) const {
    return VisionSlicesBefore(state, std::numeric_limits<size_t>::max());
  }
  // Slices still owed by images that start before prompt row `end`: a chunk that ends there reads them.
  int VisionSlicesBefore(const SequenceState& state, size_t end) const {
    int left = -state.vision_slice;
    for (size_t i = state.vision_next; i < state.vision_images.size(); ++i)
      if (size_t(state.vision_images[i].image.offset) < end) left += VisionEncoder::Slices(state.vision_images[i].image);
    return std::max(left, 0);
  }
  // One encoder slice of the request's first unfinished image. Slice 0 reads and checks the image file and
  // allocates the image's embeddings.
  double EncodeVisionSlice(SequenceState& state) {
    if (state.vision_next >= state.vision_images.size()) throw std::logic_error("no encoder work is pending");
    const auto t0 = std::chrono::steady_clock::now();
    auto& bound = state.vision_images[state.vision_next];
    if (state.vision_slice == 0) {
      PrepareVisionPixels(state);  // serial serve reads here; batch serve read before the command's device work
      HIP_OK(hipMalloc(&bound.embeds, size_t(bound.image.Tokens()) * kHidden * sizeof(uint16_t)));
      state.image_spans[state.vision_next].embeds = bound.embeds;
      if (!state.vision_x) {
        size_t residual = 0;
        for (size_t i = state.vision_next; i < state.vision_images.size(); ++i)
          residual = std::max(residual, VisionEncoder::ResidualFloats(state.vision_images[i].image));
        HIP_OK(hipMalloc(&state.vision_x, residual * sizeof(float)));
      }
    }
    vision_->EncodeSlice(bound.image, state.vision_slice == 0 ? state.vision_rgb.data() : nullptr, state.vision_x,
                         state.vision_slice, bound.embeds);
    // The host pixels and the stall bound both need the slice to finish here.
    HIP_OK(hipDeviceSynchronize());
    if (state.vision_slice == 0) std::vector<uint8_t>().swap(state.vision_rgb);
    if (++state.vision_slice == VisionEncoder::Slices(bound.image)) {
      ++state.vision_next;
      state.vision_slice = 0;
    }
    if (state.vision_next == state.vision_images.size() && state.vision_x) {
      HIP_OK(hipFree(state.vision_x));
      state.vision_x = nullptr;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  // Host only: reads and checks the file of the next image before its first slice. Throws std::runtime_error (a
  // fixed text) when the file is gone, short, or does not match the digest; no device state changes.
  void PrepareVisionPixels(SequenceState& state) const {
    if (state.vision_next >= state.vision_images.size() || state.vision_slice || !state.vision_rgb.empty()) return;
    state.vision_rgb = ReadImagePixels(state.vision_images[state.vision_next].image);
  }
  // Frees the embeddings of encoded images that end at or before prompt row `cursor`: no later chunk reads them.
  void ReleaseImageRows(SequenceState& state, size_t cursor) {
    bool synced = false;
    for (size_t i = 0; i < state.vision_next; ++i) {
      auto& bound = state.vision_images[i];
      if (!bound.embeds || size_t(bound.image.End()) > cursor) continue;
      if (!synced) { HIP_OK(hipDeviceSynchronize()); synced = true; }
      HIP_OK(hipFree(bound.embeds));
      bound.embeds = nullptr;
      state.image_spans[i].embeds = nullptr;
    }
  }
  void ClearImages(SequenceState& state) {
    const bool held = state.vision_x || std::any_of(state.vision_images.begin(), state.vision_images.end(),
                                                    [](const auto& bound) { return bound.embeds != nullptr; });
    if (held) HIP_OK(hipDeviceSynchronize());
    for (const auto& bound : state.vision_images) if (bound.embeds) HIP_OK(hipFree(bound.embeds));
    if (state.vision_x) HIP_OK(hipFree(state.vision_x));
    state.vision_x = nullptr;
    state.vision_images.clear();
    std::vector<uint8_t>().swap(state.vision_rgb);
    state.image_spans.clear();
    state.vision_next = 0;
    state.vision_slice = 0;
    state.mrope_on = false;
  }
  // Startup admission (train13-audit L1): the encoder scratch at the largest image, and per slot the residual stream
  // and the embeddings of the images that can overlap one bulk launch (a merged launch can pass the grid).
  uint64_t VisionReserveBytes(const std::vector<int>& slot_contexts) const {
    if (!vision_) return 0;
    static_assert(kMaxRows == 8, "VisionReserveRows takes 8 rows without bulk prefill");
    const int chunk = VisionReserveRows(PrefillRows(), pf_room_rows_);
    uint64_t bytes = VisionEncoder::ScratchBytesFor(kVisionMaxPixels / 256, size_t(kVisionMaxPixels) * 3);
    bytes -= std::min<uint64_t>(bytes, vision_->ScratchBytes());
    for (const int context : slot_contexts) bytes += VisionSlotBytes(context, chunk, kHidden);
    return bytes;
  }
  // Test hook: encoder output of one image, bf16 rows copied to the host.
  std::vector<uint16_t> EncodeImage(const ImageInput& image, const std::vector<uint8_t>& rgb) {
    if (!vision_) throw std::runtime_error("vision is not enabled");
    uint16_t* out = nullptr;
    HIP_OK(hipMalloc(&out, size_t(image.Tokens()) * kHidden * sizeof(uint16_t)));
    vision_->Encode(image, rgb.data(), out);
    std::vector<uint16_t> host(size_t(image.Tokens()) * kHidden);
    HIP_OK(hipMemcpy(host.data(), out, host.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    HIP_OK(hipFree(out));
    return host;
  }
  void ResetMtp() {
    ResetQsaCache(sequence_->qc, kLayers, sequence_->mtp_capacity,
                  [](void* pointer, size_t bytes) { HIP_OK(hipMemset(pointer, 0, bytes)); },
                  qsa_pool_bf16_, qsa_kv_layout_);
  }
  int Vocabulary() const { return kVocab; }
  const crucible::LookupTokenClasses& TokenClasses() const { return token_classes_; }
  void Synchronize() const {
    pass_wait_.Sleep();
    HIP_OK(hipStreamSynchronize(0));
  }
  // Sleep in 200 us steps while a long prompt pass runs on stream 0 (runtime/pass_wait.h).
  // Short decode and verify passes reset pass_wait_ to false and return immediately.
  void SleepForDevice() { pass_wait_.Sleep(); }

  void EnsureFullTargetLogits(bool from_overlap = false) const {
    if (from_overlap) {
      if (overlap_ && overlap_->IsScreened()) {
        const crucible::LmHeadLoraDev* const lora_dev = lm_head_lora_.dev.Valid() ? &lm_head_lora_.dev : nullptr;
        overlap_->EnsureFullLogits(lora_dev);
      }
      return;
    }
    if (head_screen_ws_.active) const_cast<Engine*>(this)->MaterializeFullTargetLogits();
  }
  const float* TargetLogits(int rows, int first) const {
    if (rows < 1 || first < 0 || rows > kPackedRows - first)
      throw std::runtime_error("invalid sampling logit rows");
    const bool from_overlap =
        overlap_ && overlap_logits_.Matches(sequence_, sequence_->hist.size(), rows, first, kMaxRows);
    EnsureFullTargetLogits(from_overlap);
    const float* base = from_overlap ? overlap_->Logits() : logits_;
    return base + size_t(first) * kVocab;
  }
  sampling::ShortlistPackets TargetShortlistPackets(int rows, int first, const sampling::ShortlistRowSpecs& specs) {
    if (rows < 1 || first < 0 || rows > kPackedRows - first)
      throw std::runtime_error("invalid sampling logit rows");
    const bool from_overlap =
        overlap_ && overlap_logits_.Matches(sequence_, sequence_->hist.size(), rows, first, kMaxRows);
    const crucible::HeadScreenWorkspace* sws = nullptr;
    if (from_overlap) {
      if (overlap_->IsScreened()) sws = &overlap_->ScreenWs();
    } else if (head_screen_ws_.active) {
      sws = &head_screen_ws_;
    }
    if (sws && first + rows <= sws->active_rows && HeadScreenCanSelect(specs, rows)) {
      const size_t offset = size_t(first) * sws->active_top_b;
      auto packets = shortlist_.SelectRescoredPackets(sws->rescored + offset * 128, sws->chosen + offset,
                                                      sws->active_top_b, rows, kVocab, specs);
      CheckLogitRead();
      return packets;
    }
    auto packets = shortlist_.SelectPackets(TargetLogits(rows, first), rows, kVocab, kVocab, specs);
    CheckLogitRead();
    return packets;
  }
  sampling::CandidateRows TargetShortlist(int rows, int first, int k) {
    auto result = shortlist_.Select(TargetLogits(rows, first), rows, kVocab, kVocab, k);
    CheckLogitRead();
    return result;
  }
  bool IndividualDraft() const {
#ifdef QWEN4_MODEL_TARGET
    if (bf16_draft_active_ && bf16_draft_dense_) return true;
#endif
    return draft_dense_ != nullptr;
  }
  const sampling::ShortlistPacket* DraftShortlistPacket(int rows, const sampling::Options& o) {
    if (!sampling::CanPenaltyShortlist(o)) return nullptr;
    const bool individual = IndividualDraft();
    const int vocab = individual ? draft_size_ : draft_blocks_ ? draft_head_.O : kVocab;
    if (rows < 1 || rows > kMaxRows || vocab < 1) throw std::runtime_error("invalid sampled draft head");
    if (vocab <= o.top_k) return nullptr;
    const int first = draft_last_only_ ? 0 : rows - 1;
    sampling::ShortlistRowSpecs specs{};
    specs.k[0] = uint8_t(o.top_k);
    specs.margin[0] = sampling::PenaltyShortlistMargin(o);
    const auto packets = shortlist_.SelectPackets(logits_ + size_t(first) * kVocab, 1, kVocab, vocab, specs,
                                                  draft_blocks_, individual);
    CheckLogitRead();
    return packets.empty() ? nullptr : &packets[0];
  }
  sampling::ShortlistPackets MtpSpanShortlistPackets(int n, const sampling::ShortlistRowSpecs& specs) {
    if (n < 1 || n > kMaxStreams || !draft_blocks_ || draft_dense_) return {};
    const int vocab = draft_head_.O;
    if (vocab < 2) return {};
    int max_k = 0;
    for (int r = 0; r < n; ++r) max_k = std::max(max_k, int(specs.k[r]));
    if (max_k == 0 || vocab <= max_k) return {};
    auto packets = shortlist_.SelectPackets(logits_, n, vocab, vocab, specs, draft_blocks_, false);
    CheckLogitRead();
    return packets;
  }
  sampling::CandidateRows DraftShortlist(int rows, int k) {
    const bool individual = IndividualDraft();
    const int vocab = individual ? draft_size_ : draft_blocks_ ? draft_head_.O : kVocab;
    if (rows < 1 || rows > kMaxRows || vocab < 1) throw std::runtime_error("invalid sampled draft head");
    const int first = draft_last_only_ ? 0 : rows - 1;
    auto result = shortlist_.Select(logits_ + size_t(first) * kVocab, 1, kVocab, vocab, k, draft_blocks_, individual);
    CheckLogitRead();
    return result;
  }
  std::vector<float> CopyLogits(int rows, int first = 0) const {
    const float* host = HostLogits(TargetLogits(rows, first), size_t(rows) * kVocab);
    return {host, host + size_t(rows) * kVocab};
  }
  // One staging buffer for sampled logits: a pinned allocation and free per copy cost more than the copy.
  const float* HostLogits(const float* device, size_t count) const {
    if (logit_host_.size() < size_t(kPackedRows) * kVocab) logit_host_.resize(size_t(kPackedRows) * kVocab);
    if (count > logit_host_.size()) throw std::runtime_error("invalid sampling logit count");
    HIP_OK(hipMemcpy(logit_host_.data(), device, count * sizeof(float), hipMemcpyDeviceToHost));
    CheckLogitRead();
    return logit_host_.data();
  }
  // Check the producer only after the device-to-host transfer has completed.
  void CheckLogitRead() const {
    if (uma_ple_ring_) {
      const uint32_t err = uma_ple_ring_->ErrorFlag();
      if (err != 0u) {
        std::fprintf(stderr, "PLE UMA ring failed before logit read: error=0x%x\n", err);
        std::abort();
      }
    }
  }

  // Selected draft columns can change after ObserveDraft(). Snapshot the actual
  // mapping with the logits, not the original selection or the next selection.
  std::pair<std::vector<float>, std::vector<int>> DraftLogits(int rows) const {
    const bool individual = IndividualDraft();
    const int vocabulary = individual ? draft_size_ : draft_blocks_ ? draft_head_.O : kVocab;
    const int first = draft_last_only_ ? 0 : rows - 1;
    if (rows < 1 || rows > kMaxRows || vocabulary < 1)
      throw std::runtime_error("invalid sampled draft head");
    const float* host = HostLogits(logits_ + size_t(first) * kVocab, size_t(vocabulary));
    std::vector<int> ids;
    if (draft_blocks_) {
      PinnedVector<int> selection(individual ? vocabulary : vocabulary / 128);
      HIP_OK(hipMemcpy(selection.data(), draft_blocks_, selection.size() * sizeof(int), hipMemcpyDeviceToHost));
      if (individual) ids.assign(selection.begin(), selection.end());
      else {
        ids.reserve(vocabulary);
        for (int block : selection) for (int column = 0; column < 128; ++column) ids.push_back(block * 128 + column);
      }
    }
    return {{host, host + vocabulary}, std::move(ids)};
  }
  // Rows per Engine::Prefill chunk; 0 means the prompt uses Forward (8 rows).
  int PrefillRows() const { return prefill_rows_; }
  // Most rows of one Prefill call: whole PrefillRows() chunks that a caller merges
  // (PrefillLaunchRows in prefill_launch.h); CRUCIBLE_PF_LAUNCH_ROWS, default 16384 for the 4,096-row grid
  // (kDefaultPrefillLaunchRows, with kDefaultPrefillJoinRows join rows), else PrefillRows().
  int PrefillLaunchRows() const { return pf_launch_rows_; }
  // x4-tail: rows that the prompt's last partial chunk may add to a launch; 0 without
  // "+T" in CRUCIBLE_PF_LAUNCH_ROWS.
  int PrefillJoinRows() const { return pf_join_rows_; }
  void SetExactResume(bool on) { pf_exact_resume_ = on; }
  // x4-tail: the next Prefill call sets the retained ledger of the plan without joins and copies the slot's state at
  // the cut (section 5). Only an engine with join rows takes a spec, and only one per call.
  void SetPrefillJoin(crucible::PrefillJoinSpec spec) {
    if (pf_join_rows_ <= 0 || pf_join_set_) std::abort();
    pf_join_ = std::move(spec);
    pf_join_set_ = true;
  }
  // PrefillRows() trunk stacks for MTP prompt pairing (nullptr without prefill).
  float* PromptStacks() const { return pf_prompt_stacks_; }

  // Per-stage GPU time via events between consecutive marks (CRUCIBLE_PROFILE=1).
  void EnableProfile(bool on = true) {
    prof_ = on;
    ptime_.clear();
  }

  // Distinct routed experts per MoE call: [scope][R] = {sum, calls}, scope 0
  // trunk and 1 MTP.
  void CountExperts(bool on) {
    if (!ecbuf_) ecbuf_ = Zeros<unsigned long long>(4 * (kPackedRows + 1));
    HIP_OK(hipMemset(ecbuf_, 0, sizeof(unsigned long long) * 4 * (kPackedRows + 1)));
    ecount_ = on ? ecbuf_ : nullptr;
  }
  void ClearExpertCounts() {
    if (ecbuf_) HIP_OK(hipMemset(ecbuf_, 0, sizeof(unsigned long long) * 4 * (kPackedRows + 1)));
  }
  std::vector<unsigned long long> ExpertCounts() const {
    std::vector<unsigned long long> v(4 * (kPackedRows + 1));
    if (ecbuf_) HIP_OK(hipMemcpy(v.data(), ecbuf_, v.size() * sizeof(v[0]), hipMemcpyDeviceToHost));
    return v;
  }
  // Benchmark hook: new GEMM row tiles take effect on the next plan build.
  void SetPrefillTiles(const PrefillTiles& t) {
    pf_tiles_ = t;
    FreePrefillPlans(false);
  }
  void DisableProfile() { prof_ = false; }
  void Report(int forwards) {
    if (!prof_ || forwards <= 0) return;
    double total = 0;
    for (auto& [k, v] : ptime_) total += v;
    std::fprintf(stderr, "profile over %d forwards: %.3f ms/forward\n", forwards, total / forwards);
    std::vector<std::pair<double, std::string>> rows;
    for (auto& [k, v] : ptime_) rows.push_back({v, k});
    std::sort(rows.rbegin(), rows.rend());
    for (auto& [v, k] : rows)
      std::fprintf(stderr, "  %-12s %8.3f ms  %5.1f%%\n", k.c_str(), v / forwards, 100 * v / total);
  }

  // CRUCIBLE_PLE_HOST: starts the disk reads for prompt positions [begin, end)
  // of ids, which later chunks will gather. Only a hint; no result depends on it.
  void HintPle(std::span<const int> ids, size_t begin, size_t end) {
    end = std::min(end, ids.size());
    if (!m_.ple.host || begin >= end) return;
    std::vector<int64_t> rows((end - begin) * 16);
    PleRowsOf(ids.data(), (int)begin, (int)(end - begin), rows.data());
    m_.ple.host->Hint(std::move(rows));
  }

 private:
  // caller: gen (a lazy cache), or the serial or batched serve start (EnsureServeMtpCaches); it selects the refusal text.
  void EnsureMtpCache(SequenceState& state, int position, crucible::MtpCacheCaller caller = crucible::MtpCacheCaller::kGen) {
    if (state.qc.contains(kLayers)) return;
    if (position != 0)
      throw std::runtime_error("MTP cache is absent; restart prompt warmup before a nonzero MTP position");
    const auto bytes = QsaCacheBytes(state.mtp_capacity, state.compact_state, state.qsa_pool_bf16, state.qsa_kv_layout);
    const size_t needed = bytes[0] + bytes[1] + bytes[2] + bytes[3];
    size_t free, total;
    HIP_OK(hipMemGetInfo(&free, &total));
    // Preserve the post-warm reserve for the OS, later plans and the frontend.
    const size_t reserve = crucible::MtpCacheReserveBytes();
    if (!CacheAllocationFits(free, needed, reserve))
      throw std::runtime_error(crucible::MtpCacheRefusal(caller));
    // Reserve host registry space before device ownership changes.
    buffers_.reserve(buffers_.size() + 4);
    state.AllocateMtpCache();
    const auto& cache = state.qc.at(kLayers);
    for (size_t i = 0; i < bytes.size(); ++i) {
      void* pointer = i == 0 ? static_cast<void*>(cache.k) : i == 1 ? static_cast<void*>(cache.v)
                      : i == 2 ? static_cast<void*>(cache.ik_raw) : static_cast<void*>(cache.ik_pool);
      buffers_.push_back({pointer, bytes[i]});
    }
  }

  void AddSequence(int capacity = 0) {
    static const std::vector<std::pair<int, bool>> kNoExtra;
    const auto& extra = loop_pool_banks_ > 0 ? kNoExtra : loop_extra_layers_;
    auto state = std::make_unique<SequenceState>(m_, capacity ? capacity : ctx_, compact_state_, mtp_rows_, extra,
                                                 qsa_pool_bf16_, qsa_kv_layout_, paged_kv_);
    state->rope_mode = rope_.start;
    const auto spans = state->Spans();
    buffers_.insert(buffers_.end(), spans.begin(), spans.end());
    sequences_.push_back(std::move(state));
  }

  template <class T> T* Zeros(size_t n) {
    T* pointer = crucible::Zeros<T>(n);
    buffers_.push_back({pointer, n * sizeof(T)});
    return pointer;
  }

  template <class T> T* Scratch(size_t n) {
    T* pointer = crucible::Scratch<T>(n);
    buffers_.push_back({pointer, n * sizeof(T)});
    return pointer;
  }

  // The attention-stage row buffers (projections, GDN and QSA inputs, PLE, split-K partials) and the prefill MoE
  // scratch share one allocation: a layer writes its MoE scratch only after its attention outputs are consumed,
  // and the scratch is dead before the next layer or an interleaved decode pass starts. Inside each view, buffers
  // whose live ranges never meet share bytes (stage_plan.h, tests/stage_plan_test.cpp): about 117 KB of attention
  // buffers and 127 KB of MoE buffers a prefill row (the plan before arena-trim: 281 KB and 296 KB).
  // Shared prefill stage arena (attention and MoE live ranges never overlap).
  // The prefill GEMM groups are all fused packed groups (O % 128 == 0), which never write the fp32 split-K
  // partial. A run with CRUCIBLE_PF_TILES may use an unfused group, which keeps the full workspace.
  // The MoE plain path (fp32 pg and pu) runs only on launches of fewer than kPrefillMoeTileRows rows when every
  // layer takes the tile path on larger ones (MoeAllTile); a pack with a layer that does not keeps pg and pu whole.
  bool MoeAllTile() const {
    if (m_.native_fp8_bf16) return false;
    if (!prefill_rows_ || NumericsOn("CRUCIBLE_PF_EXACT_SPLIT")) return false;
    const PrefillGemmShape moe = PrefillTilesFromEnv(PrefillTiles{}).Moe(kPrefillMoeTileRows);
    if (!PrefillMoeHalfOut(moe)) return false;
    return m_.AllLayers([&](const Layer& L) { return PrefillMoeTileShape(moe, true, PrefillMoeKmax(MoeLayerWidths(L))); });
  }
  void AllocateStageArena(int capacity) {
    crucible::StageInputs in;
    in.capacity = (size_t)capacity;
    in.launch = (size_t)pf_room_rows_;
    in.bulk = prefill_rows_ > 0;
    // The half path's decode copy (prefill_half.h) and native BF16 Huffman unpack scratch: largest dense group (~80 MiB).
    if (prefill_rows_ >= kHalfMinRows || ((m_.native_fp8_bf16 || m_.mtp_native_fp8_bf16) && prefill_rows_ > 16)) {
      pf_wcopy_cap_ = std::max({(size_t)kHidden * (kGdnQkvWidth + kGdnValueWidth),
                                (size_t)kHidden * (kQsaQWidth + 2 * kQsaKvWidth + kQsaIdxWidth),
                                (size_t)kMixerOutWidth * kHidden, (size_t)kQsaOutWidth * kHidden});
      in.wcopy_halves = pf_wcopy_cap_;
    }
    const size_t moe_decode_partial =
        (size_t)MoeExpertJobs(kPackedRows, moe_capacity_) * kMaxRows * (2 * kMoeInter + kHidden);
    in.decode_partial = std::max(kPartial, moe_decode_partial);
    in.unfused = crucible::SwitchText("CRUCIBLE_PF_TILES") != nullptr;
    in.moe_all_tile = MoeAllTile();
    in.moe_slots = (size_t)moe_slots_;
    in.phase_capacity = phase_routing_ ? moe_capacity_ : 0;
    partial_capacity_ = crucible::StagePartialFloats(in);
    partial_plan_floats_ = crucible::StagePlanFloats(in);
    const crucible::AttentionPlan ap = crucible::PlanAttention(in);
    const crucible::MoePlan mp = crucible::PlanMoe(in);
    pf_moe_slots_ = mp.slots;
    pf_moe_plain_slots_ = mp.plain_slots;
    pf_moe_all_tile_ = in.moe_all_tile;
    constexpr bool shared = true;
    const StageLayout layout = StageArenaLayout(ap.bytes, mp.bytes, shared);
    char* arena = Scratch<char>(layout.bytes);
    char* at = arena;
    qkv_ = (float*)(at + ap.qkv); z_ = (float*)(at + ap.z);
    q_ = (float*)(at + ap.q); k_ = (float*)(at + ap.k); v_ = (float*)(at + ap.v); idx_ = (float*)(at + ap.idx);
    eple_ = (float*)(at + ap.eple); kv_ = (float*)(at + ap.kv);
    partial_ = (float*)(at + ap.partial);
    if (in.bulk) { pf_xpack_ = (__half*)(at + ap.xpack); pf_plenv_ = (__half*)(at + ap.plenv); }
    if (in.wcopy_halves) pf_wcopy_ = (__half*)(at + ap.wcopy);
    if (in.bulk) {
      char* mo = arena + layout.second_offset;
      auto& a = pf_moe_;
      a.pg = (float*)(mo + mp.pg); a.pu = (float*)(mo + mp.pu); a.pd = (float*)(mo + mp.pd);
      a.xg = (__half*)(mo + mp.xg); a.xu = (__half*)(mo + mp.xu); a.xd = (__half*)(mo + mp.xd);
    }
    std::fprintf(stderr, "stage arena: %.1f MiB (%s; attention %.1f MiB, MoE %.1f MiB)\n", layout.bytes / 1048576.0,
                 shared ? "shared" : "separate", layout.first / 1048576.0, layout.second / 1048576.0);
  }

  template <class T> T* Upload(const std::vector<T>& values) {
    T* pointer = crucible::Upload(values);
    if (pointer) buffers_.push_back({pointer, values.size() * sizeof(T)});
    return pointer;
  }

  // Warm only at startup, before draft allocations can be replaced or freed.
  void WarmUp() {
    warming_ = true;
    const int token = kEos;
    Forward(&token, 1, 0, 1);
    // The warmup plan pre-build is disabled until a correct fix exists: a
    // 4096-row plan built here faults on the first 4096-token prompt (GPU
    // page fault; train 3 gate bulk4k305). The first request builds it.
    Reset();
    std::vector<DeviceSpan> spans = m_.buffers;
    spans.insert(spans.end(), buffers_.begin(), buffers_.end());
    WarmDeviceBuffers(spans);
    warming_ = false;
  }

  static constexpr size_t kPartial = size_t(16) << 20;  // floats
  static constexpr size_t kXh = size_t(4) << 20;        // halves

  // For each row count there is one full set of job descriptors. Only the routed prefix moves.
  // Job indices in the item arrays are relative to the selected view. The native array retains
  // the shared-first scheduling order. Other widths take a prefix of the job-ordered array.
  struct ExpertTable {
    LinJob* jobs = nullptr;
    GemvItem* ordered = nullptr;
    GemvItem* native = nullptr;
    int per_job = 0;
    void Bind(Group& group, MoeJobWindow window, int stride, bool stock) const {
      if (!jobs) return;
      group.d_jobs = jobs + window.first * stride;
      group.d_items = stock ? native : ordered;
      group.nitems = window.count * stride * per_job;
    }
  };
  struct LayerGroups {
    Group a_in, a_out, gu, dn;
    ExpertTable gu_table, dn_table;
    // MTP layer (li == kLayers, R <= kMaxRows): KV+indexer-only input projection for catch-up rows, and R=1 q_proj.
    Group a_in_kv, a_in_q;
    // Spill-free fused WMMA plan for wide-verify dense attention input projections.
    PrefillLinear a_in_wmma;
    // CRUCIBLE_ABLATE_MODE=request: the ablated output projection of an ablated layer (a_out is then the stock one).
    Group a_out_abl;
    // CRUCIBLE_LOOP_ADAPTER: standalone shared-expert groups for layers with shared_expert LoRAs.
    Group sh_gu, sh_dn;
    int kr = 3;     // routed expert gate/up K
    int kr_dn = 3;  // routed expert down K (equals kr for uniform routed packs)
    // The shared expert's width: kr + 2 on the K3..6 packs, or 4..8 on wide/v2/sc packs.
    int ks = 5;
    // R = 1: the gate/up items again in 8-block items (MoeStageKernel).
    GemvItem* d_gu8 = nullptr;
    int n_gu8 = 0;
    bool moe_chunk_fits = false;  // every expert split span is whole kMoeChunk stages
    bool moe_uniform_k = false;  // all routed experts and shared projections share G.kr and G.ks
    int moe_ib = 16;  // column blocks per expert item: 16, or 20 for the Q4 body (CRUCIBLE_MOE_B128=2, R > 1)
    int state_cache = 0;
  };
  // output_abl: CRUCIBLE_ABLATE_MODE=request only, the ablated output projection (output is then the stock one).
  // sh_gu, sh_dn: CRUCIBLE_LOOP_ADAPTER bulk shared-expert prefill GEMMs for layers with shared-expert LoRAs.
  struct PrefillLayer { PrefillLinear input, output, output_abl, sh_gu, sh_dn; };
  // The bulk MTP warm-up of one row count: fc_embedding and fc_hidden groups, and the MTP layer's input projections.
  struct MtpPrefillPlan {
    std::vector<PrefillLinear> fuse;
    PrefillLayer layer;
  };
  struct PrefillPlans {
    PrefillLayer layers[kLayers];
    size_t DeviceBytes() const {
      size_t bytes = 0;
      for (const auto& layer : layers)
        bytes += layer.input.DeviceBytes() + layer.output.DeviceBytes() + layer.output_abl.DeviceBytes() +
                 layer.sh_gu.DeviceBytes() + layer.sh_dn.DeviceBytes();
      return bytes;
    }
  };
  struct Plans {
    int moe_width = 0;
    LayerGroups L[kLayers + 1];  // index kLayers: the MTP block
    Group head, mtp_in;
    // Spill-free fused WMMA plan for wide-verify LM head projections.
    PrefillLinear head_wmma;
    ~Plans() {
      for (auto& layer : L) layer.a_in_wmma.Free();
      head_wmma.Free();
    }
    RowPolicy policy;
  };

#include "runtime/batch_forward.h"
#include "runtime/batch_spec_forward.h"

  void RebuildDraftHead() {
#ifdef QWEN4_MODEL_TARGET
    if (dflash2_) {
      // The quantized head uses the target group's input transform, even on a full-head fallback.
      draft_head_ = block_head_->Weights();
      draft_blocks_ = block_head_->Mapping();
      return;
    }
#endif
    for (void* p : {(void*)draft_group_.d_jobs, (void*)draft_group_.d_items,
                    (void*)draft_group_.d_in, (void*)draft_group_.d_out})
      if (p) HIP_OK(hipFree(p));
    for (auto& group : draft_groups_) {
      if (!group) continue;
      for (void* p : {(void*)group->d_jobs, (void*)group->d_items, (void*)group->d_in, (void*)group->d_out})
        if (p) HIP_OK(hipFree(p));
      group.reset();
    }
    draft_head_ = block_head_->Front();
    draft_blocks_ = block_head_->Mapping();
    Build(draft_group_, {Job(draft_head_, x_, kHidden, logits_, draft_head_.O,
                              kEpiStore, nullptr, 1)}, 1, true, 0, {draft_head_.front_s});
  }

  // front_s: one entry per job for dense decode groups that may use the front
  // tile order; entries > 0 mean the loader already stored that order.
  // item_blocks: column blocks per item (MoeFusedKernel<..., C> needs 8 * C).
  // poff0, xoff0: the group's first partial float and first xh half.
  // The item schedule depends on geometry only. All layers can share it, including the MTP layer.
  GemvItem* ExpertItems(const std::vector<GemvItem>& items, int width, int blocks, int first_shared) {
    auto& table = expert_items_[{items.size(), width, blocks, first_shared}];
    if (!table) table = first_shared < 0 ? Upload(items) : Upload(MoeSharedFirstItems(items, first_shared));
    return table;
  }
  void BuildExpertTable(ExpertTable& table, Group& group, const std::vector<GemvItem>& items, int blocks,
                        int rows, int stride) {
    const int width = group.jobs.front().O;
    table.jobs = group.d_jobs;
    table.per_job = int(items.size() / group.jobs.size());
    table.ordered = ExpertItems(items, width, blocks, -1);
    table.native = table.ordered;
    if (rows > 1) {
      const size_t n = size_t(MoeExpertJobs(rows)) * stride * table.per_job;
      const std::vector<GemvItem> native(items.begin(), items.begin() + n);
      table.native = ExpertItems(native, width, blocks, rows * kTopK * stride);
    }
    table.Bind(group, MoeJobWindowFor(rows, moe_top_k_, moe_capacity_), stride, !MoeOverrideActive());
  }

  void Build(Group& g, std::vector<LinJob> jobs, int R, bool fixedS, size_t poff0 = 0,
             const std::vector<int>& front_s = {}, int item_blocks = 8, int shared_job = -1, size_t xoff0 = 0,
             bool use_front_splits = false, ExpertTable* experts = nullptr, int pass_rows = 0, int stride = 0) {
    std::vector<std::pair<int, int>> io;
    for (const LinJob& j : jobs) io.push_back({j.I, j.O});
    const bool pin_front = use_front_splits && !fixedS && !front_s.empty() && front_s[0] > 0;
    const std::vector<int> splits = fixedS ? std::vector<int>(jobs.size(), 1)
                                           : (pin_front ? front_s : DecodeSplits(io));
    for (size_t ji = 0; ji < jobs.size(); ++ji) jobs[ji].S = splits[ji];
    const RowPolicy policy = ResolveRowPolicy(R, m_.head.K, m_.L[0].moe.experts[0].K[0]);
    g.fuse = fixedS ? 0 : policy.fuse;
    g.cache = policy.cache;
    size_t poff = poff0, xoff = xoff0;
    int maxspan = 0;
    std::vector<GemvItem> items;
    // MoE expert groups (fixedS with dst == nullptr: G.gu and G.dn) use MoeRowsInSlotsKernel /
    // MoeFusedKernel / MoeSgKernel / MoeRowsCombineKernel and never read d_in/d_out XfItem tables.
    // Skipping their unused XfItem allocations cuts WarmPlans(32) device memory by >90%.
    const bool need_xf = !fixedS || (!jobs.empty() && jobs[0].dst != nullptr);
    std::vector<XfItem> in, out;
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
      LinJob& j = jobs[ji];
      j.cache_policy = policy.cache;
      if (!fixedS) j.done = Zeros<unsigned>(j.O / 128);
      if (!fixedS && (g.fuse & 1) && (j.I / 16 / j.S) % 8) {
        std::fprintf(stderr, "fused input requires aligned Hadamard blocks\n");
        std::exit(2);
      }
      j.partial = partial_ + poff;
      poff += (size_t)j.S * j.R * j.O;
      j.xh = xh_ + xoff;
      xoff += (size_t)j.R * j.I;
      maxspan = std::max(maxspan, j.I / 16 / j.S);
      for (int s = 0; s < j.S; ++s)
        for (int b0 = 0; b0 < j.O / 16; b0 += item_blocks)
          items.push_back({(int)ji, s, b0, std::min(item_blocks, j.O / 16 - b0)});
      if (need_xf) {
        for (int r = 0; r < j.R; ++r) {
          for (int b = 0; b < j.I / 128; ++b) in.push_back({(int)ji, r, b});
          for (int b = 0; b < j.O / 128; ++b) out.push_back({(int)ji, r, b});
        }
      }
    }
    if (poff > partial_capacity_ || xoff > xh_capacity_) {
      std::fprintf(stderr, "scratch overflow\n");
      std::exit(1);
    }
    g.jobs = jobs;
    g.has_k6 = std::any_of(jobs.begin(), jobs.end(), [](const LinJob& j) { return j.K == 6; });
    g.wide = std::any_of(jobs.begin(), jobs.end(), [](const LinJob& j) { return WideDecodeK(j.K); });
    g.d_jobs = Upload(jobs);
    const bool loaded_front = !front_s.empty() && front_s[0] > 0;
    for (size_t i = 0; loaded_front && i < jobs.size(); ++i)
      if (front_s[i] != jobs[i].S) {
        std::fprintf(stderr, "front tile order split %d differs from decode split %d\n", front_s[i], jobs[i].S);
        std::exit(1);
      }
    if (loaded_front) g.d_front = g.d_jobs;
    if (experts && phase_routing_) BuildExpertTable(*experts, g, items, item_blocks, pass_rows, stride);
    else g.d_items = shared_job<0?Upload(items):Upload(MoeSharedFirstItems(items,shared_job));
    g.d_in = need_xf ? Upload(in) : nullptr;
    g.d_out = need_xf ? Upload(out) : nullptr;
    if (!experts || !phase_routing_) g.nitems = (int)items.size();
    g.nin = (int)in.size();
    g.nout = (int)out.size();
    g.R = R;
    g.lds = (size_t)R * maxspan * 32;
    g.aligned = std::all_of(jobs.begin(), jobs.end(), [](const LinJob& j) { return (j.I / 16 / j.S) % kPrefetch == 0; });
    g.aligned_chunk = std::all_of(jobs.begin(), jobs.end(),
                                  [](const LinJob& j) { return (j.I / 16 / j.S) % lin_ring::kChunk == 0; });
  }

  static_assert(kHcWRows == kHcWRowsMax);
  static constexpr int StaticRows(int R) { return VerifyStaticRows(R); }

  // The tile order GemvR reads for this group.
  bool ReadsFront(const Group& g) const { return g.d_front != nullptr; }
  // The rows ring (ring_rows.h) supports K <= 6 (LinRingRowsKernel) and on Qwen4 K7/K8 (LinRingRowsWideKernel).
  bool PackedFits(const Group& g) const {
#ifdef QWEN4_MODEL_TARGET
    return PackedGroupFits({g.jobs[0].dst != nullptr, ReadsFront(g), g.aligned_chunk});
#else
    return !g.wide && PackedGroupFits({g.jobs[0].dst != nullptr, ReadsFront(g), g.aligned_chunk});
#endif
  }

  static LinJob Job(const Lin& L, const float* src, int lds, float* dst, int ldd, int epi,
                    const float* aux, int R) {
    LinJob j{};
    j.tiles = L.tiles;
    j.suh = L.suh;
    j.svh = L.svh;
    j.src = src;
    j.dst = dst;
    j.aux = aux;
    j.I = L.I;
    j.O = L.O;
    j.K = L.K;
    j.S = 1;
    j.R = R;
    j.lds = lds;
    j.ldd = ldd;
    j.epi = epi;
    return j;
  }

  static bool EnvOn(crucible::SwitchName name) {
    const char* v = crucible::SwitchText(name);
    return v && std::string(v) == "1";
  }

  // abl_attn_in on an EXL3 pack: the GDN and QSA output kernels store xh = WHT128(diag(suh) x) / sqrt(128) with F16
  // rounding (ops.h Wht128, prefill_gdn.h, qsa_long.h), not x. Rotate a as the loop adapter rotates its out_proj
  // LoRA A, so that dot(xh, a_rot) = dot(x, a) (tests/qwen4_ablation_test.cpp, TestAttnInExl3Rotation).
  std::vector<float> RotateAttnInRead(const AblationSite& site) {
    const __half* suh = IsQsa(site.layer) ? m_.L[site.layer].qsa.o.suh : m_.L[site.layer].gdn.out.suh;
    try {
      if (!suh) throw std::invalid_argument("the EXL3 output projection of the layer has no input scale (suh)");
      std::vector<uint16_t> bits(kMixerOutWidth);
      HIP_OK(hipMemcpy(bits.data(), suh, sizeof(uint16_t) * bits.size(), hipMemcpyDeviceToHost));
      return RotateLoraAForExl3F16Scale(site.a, site.rank, kMixerOutWidth, bits.data());
    } catch (const std::invalid_argument& error) {
      crucible::SwitchFatal(crucible::FatalText(
          "CRUCIBLE_ABLATE error: abl_attn_in of layer %d: %s; unset CRUCIBLE_ABLATE for the stock model", site.layer,
          error.what()));
    }
  }

  // Opt-in (CRUCIBLE_ABLATE=FILE, ablation.h): fail closed on any file that
  // is not a reviewed sidecar (or validated Rank-2 / crucible.ablate.3 zero-expert-touch sidecar).
  void LoadAblation(int rows) {
    const char* path = crucible::SwitchText("CRUCIBLE_ABLATE");
    if (const char* mode = crucible::SwitchText("CRUCIBLE_ABLATE_MODE")) {
      if (std::string(mode) != "request") {
        crucible::SwitchFatal("CRUCIBLE_ABLATE_MODE must be request (or unset for the process-wide ablation)");
      }
      if (!path || !*path) {
        crucible::SwitchFatal("CRUCIBLE_ABLATE_MODE=request needs CRUCIBLE_ABLATE=FILE");
      }
      abl_request_ = true;
    }
    if (!path || !*path) return;
    const bool any_ckpt = EnvOn("CRUCIBLE_ABLATE_ANY_CHECKPOINT");
    AblationSet set;
    try {
      set = LoadEngineAblationFile(path, kAblationTestPinsBuild, any_ckpt);
      // The Qwen4 Heretic sites (abl_attn_in, abl_routed, abl_shexp) need the extended write (ablation_ext_device.h).
      CheckAblationWriteSupport(set);
      if (AblationNeedsExtendedWrite(set)) {
        // abl_routed and abl_shexp read the stock shared expert and its gate; the loop adapter replaces both.
        // LoadLoopAdapter runs before LoadAblation, so loop_loaded_ is final here.
        if (loop_loaded_)
          throw std::invalid_argument("the extended ablation sites do not combine with CRUCIBLE_LOOP_ADAPTER");
      }
      if (set.pin && !m_.native_fp8_bf16 && !any_ckpt)
        CheckAblationCheckpoint(*set.pin, m_.L[0].moe.experts[0].K[0], m_.head.K);
    } catch (const std::invalid_argument& error) {
      crucible::SwitchFatal(
          crucible::FatalText("CRUCIBLE_ABLATE error: %s; unset CRUCIBLE_ABLATE for the stock model", error.what()));
    }
    if (any_ckpt)
      std::fprintf(stderr, "CRUCIBLE_ABLATE_ANY_CHECKPOINT=1: checkpoint geometry check skipped (measurement only)\n");
    if (set.pin && !FindAblationPin(set.sha256))
      std::fprintf(stderr, "ablation: test-only sidecar %s (a build with -DABLATE_TEST_PINS; measurement only)\n",
                   set.pin->source);
    // Track extended MoE sites per layer so Rank-1 uses [a_r, b_r, a_s, b_s] and Rank-2 uses 8*kHidden layout.
    std::array<const AblationSite*, kLayers> moe_routed_site{}, moe_shexp_site{};
    for (const AblationSite& site : set.sites) {
      if (site.kind == AblationKind::kRouted) {
        moe_routed_site[site.layer] = &site;
        abl_moe_routed_rank_[site.layer] = site.rank;
        continue;
      }
      if (site.kind == AblationKind::kShexp) {
        moe_shexp_site[site.layer] = &site;
        abl_moe_shexp_[site.layer] = true;
        abl_moe_shexp_rank_[site.layer] = site.rank;
        continue;
      }
      const int read_width = AblationReadWidth(site.kind);
      const std::vector<float> a_use =
          (site.kind == AblationKind::kAttnIn && !m_.native_fp8_bf16) ? RotateAttnInRead(site) : site.a;
      const std::vector<float> ab = PackAblationPair(a_use, site.b, site.rank, read_width, kHidden);
      if (site.mlp) {
        abl_mlp_[site.layer] = Upload(ab);
        abl_mlp_rank_[site.layer] = site.rank;
      } else {
        abl_attn_[site.layer] = Upload(ab);
        abl_attn_rank_[site.layer] = site.rank;
      }
      if (site.kind == AblationKind::kAttnIn) abl_attn_in_[site.layer] = true;
    }
    bool moe_ys = false;
    for (const AblationSite& site : set.sites) {
      if ((site.kind != AblationKind::kRouted && site.kind != AblationKind::kShexp) || abl_moe_ext_[site.layer])
        continue;
      const int l = site.layer;
      const int rr = abl_moe_routed_rank_[l];
      const int sr = abl_moe_shexp_rank_[l];
      const bool use_r2 = (rr > 1 || sr > 1);
      std::vector<float> buf((use_r2 ? 8 : 4) * size_t(kHidden), 0.f);
      if (moe_routed_site[l]) {
        const std::vector<float> pr =
            PackAblationPair(moe_routed_site[l]->a, moe_routed_site[l]->b, rr, kHidden, kHidden);
        std::copy(pr.begin(), pr.end(), buf.begin());
      }
      if (moe_shexp_site[l]) {
        const std::vector<float> ps =
            PackAblationPair(moe_shexp_site[l]->a, moe_shexp_site[l]->b, sr, kHidden, kHidden);
        const size_t at = (use_r2 ? 4 : 2) * size_t(kHidden);
        std::copy(ps.begin(), ps.end(), buf.begin() + at);
      }
      abl_mlp_[l] = Upload(buf);
      abl_mlp_rank_[l] = use_r2 ? 2 : 1;
      abl_moe_ext_[l] = moe_ys = true;
    }
    abl_rows_ = rows;
    abl_y_ = Scratch<float>((size_t)rows * kHidden);
    if (moe_ys) abl_ys_ = Scratch<float>((size_t)rows * kHidden);
    const char* source_label = set.pin ? set.pin->source : (set.format.empty() ? "unpinned" : set.format.c_str());
    std::fprintf(stderr, "ablation: %zu sublayers (max_rank=%d) from %s (sha256 %s, %s)%s\n", set.sites.size(),
                 set.MaxRank(), path, set.sha256.c_str(), source_label, abl_request_ ? ", per request" : "");
  }

 public:
  // CRUCIBLE_ABLATE_MODE=request: each request chooses.
  bool AblateRequests() const { return abl_request_; }
  // CRUCIBLE_LOOP_ADAPTER (mode=request): each request chooses 0 (stock), 1 (coda-only), or 2..T (looped).
  bool LoopRequests() const { return loop_request_; }
  int LoopMaxPasses() const { return loop_loaded_ ? loop_cfg_.max_passes : 0; }
  int LoopPassBanks() const { return loop_loaded_ ? loop_pool_banks_ : 0; }
  void EnsureServeLoopBankPool() { EnsureLoopBankPool(); }
  int LoopContext() const { return (loop_loaded_ && loop_ctx_ > 0) ? std::min(loop_ctx_, ctx_) : 0; }
  int MaxSlotPooledExtraGdn() const {
    if (!loop_loaded_ || loop_pool_banks_ <= 0) return 0;
    const int passes = std::min(loop_pool_banks_, loop_cfg_.ExtraPasses());
    int gdn_per_pass = 0;
    for (int l = loop_cfg_.core_start; l < loop_cfg_.core_end; ++l)
      if (!IsQsa(l)) ++gdn_per_pass;
    return passes * gdn_per_pass;
  }
  int MaxSlotPooledExtraQsa() const {
    if (!loop_loaded_ || loop_pool_banks_ <= 0) return 0;
    const int passes = std::min(loop_pool_banks_, loop_cfg_.ExtraPasses());
    int qsa_per_pass = 0;
    for (int l = loop_cfg_.core_start; l < loop_cfg_.core_end; ++l)
      if (IsQsa(l)) ++qsa_per_pass;
    return passes * qsa_per_pass;
  }
  EngineAddonCapabilities AddonCapabilities() const {
    return EngineAddonCapabilities{abl_request_, loop_request_, LoopMaxPasses(), LoopPassBanks(), LoopContext()};
  }
  void BindSlotLoopBanks(int stream, const std::vector<int>& bank_ids) {
    if (stream < 0 || size_t(stream) >= sequences_.size())
      throw std::out_of_range("BindSlotLoopBanks: no such stream");
    EnsureLoopBankPool();
    SequenceState& state = *sequences_[size_t(stream)];
    state.DetachBorrowedLayers();
    const int core_start = loop_cfg_.core_start;
    const int core_end = loop_cfg_.core_end;
    for (size_t idx = 0; idx < bank_ids.size(); ++idx) {
      const int bank_id = bank_ids[idx];
      if (bank_id < 0 || size_t(bank_id) >= loop_banks_.size())
        throw std::out_of_range("BindSlotLoopBanks: bank ID out of range");
      const int pass = int(idx) + 1;
      const LoopPassBankStorage& bank = loop_banks_[size_t(bank_id)];
      size_t q_i = 0, g_i = 0;
      for (int l = core_start; l < core_end; ++l) {
        const int state_id = LoopStateLayer(l, pass, core_start, core_end);
        if (IsQsa(l)) {
          state.AttachBorrowedQsa(state_id, bank.qsa[q_i++], bank.bank_ctx);
        } else {
          const auto& g = bank.gdn[g_i++];
          state.AttachBorrowedGdn(state_id, g.state, g.hist, g.pend);
        }
      }
    }
  }
  void DetachSlotLoopBanks(int stream) {
    if (stream < 0 || size_t(stream) >= sequences_.size())
      throw std::out_of_range("DetachSlotLoopBanks: no such stream");
    sequences_[size_t(stream)]->DetachBorrowedLayers();
  }
  bool SupportsLoopPasses(int passes) const { return AddonCapabilities().SupportsLoopPasses(passes); }
  bool SupportsAddons(const AddonSet& addons) const { return AddonCapabilities().Supports(addons); }
  void SetStreamLoop(int stream, int passes) {
    if (stream < 0 || size_t(stream) >= sequences_.size()) throw std::out_of_range("SetStreamLoop: no such stream");
    if (!SupportsLoopPasses(passes)) {
      throw std::invalid_argument("loop_passes value is not supported by this engine");
    }
    // Serial serve calls SetStreamAddons/SetStreamLoop directly without BatchSession; bind banks [0..need-1] on demand.
    if (loop_pool_banks_ > 0 && sequences_.size() == 1 && stream == 0) {
      const int need = crucible::LoopPassesToBanks(passes);
      const size_t expected_layers = size_t(need) * size_t(loop_cfg_.CoreLen());
      SequenceState& st = *sequences_[0];
      if (st.borrowed_qsa_layers.size() + st.borrowed_gdn_layers.size() != expected_layers) {
        std::vector<int> ids;
        ids.reserve(size_t(need));
        for (int i = 0; i < need; ++i) ids.push_back(i);
        BindSlotLoopBanks(0, ids);
      }
    }
    if (size_t(stream) >= stream_loop_.size()) stream_loop_.resize(size_t(stream) + 1, 0);
    stream_loop_[size_t(stream)] = static_cast<uint8_t>(passes);
  }
  int StreamLoop(int stream) const {
    if (!loop_loaded_) return 0;
    if (!loop_request_) return loop_cfg_.max_passes;
    return stream >= 0 && size_t(stream) < stream_loop_.size() ? int(stream_loop_[size_t(stream)]) : 0;
  }
  void SetStreamAddons(int stream, const AddonSet& addons) {
    if (stream < 0 || size_t(stream) >= sequences_.size()) throw std::out_of_range("SetStreamAddons: no such stream");
    if (!SupportsAddons(addons)) {
      throw std::invalid_argument("this engine does not support the requested addons");
    }
    SetStreamAblate(stream, addons.ablate());
    SetStreamLoop(stream, addons.loop_passes());
    if (size_t(stream) >= stream_addons_.size()) stream_addons_.resize(size_t(stream) + 1, AddonSet::Stock());
    stream_addons_[size_t(stream)] = addons;
  }
  AddonSet StreamAddons(int stream) const {
    return stream >= 0 && size_t(stream) < stream_addons_.size() ? stream_addons_[size_t(stream)] : AddonSet::Stock();
  }
  // The mode of the request on `stream`; BatchSession::Open and serial serve set it before the request's forwards.
  // The RoPE mode of the sequence on `stream` (rope_mode.h). The same mode does
  // nothing. A different mode needs an empty sequence (a full prefill from token 0) and a mode that the process allows;
  // a forced process (CRUCIBLE_ROPE_MODE=yarn:F) keeps its mode.
  void SetStreamRope(int stream, RopeMode mode) {
    if (stream < 0 || size_t(stream) >= sequences_.size()) throw std::out_of_range("SetStreamRope: no such stream");
    SequenceState& s = *sequences_[size_t(stream)];
    if (s.rope_mode == mode) return;
    if (!s.hist.empty()) throw std::logic_error("a RoPE mode change needs an empty sequence");
    if (rope_.Forced() || RopeFactor(mode) > RopeFactor(rope_.allow))
      throw std::logic_error(std::string("CRUCIBLE_ROPE_MODE does not allow ") + RopeModeName(mode));
    s.rope_mode = mode;
  }
  RopeMode StreamRope(int stream) const {
    if (stream < 0 || size_t(stream) >= sequences_.size()) throw std::out_of_range("StreamRope: no such stream");
    return sequences_[size_t(stream)]->rope_mode;
  }
  const RopeSetting& Rope() const { return rope_; }

  void SetStreamAblate(int stream, bool on) {
    if (on && !abl_request_) {
      crucible::SwitchFatal("an ablated request needs CRUCIBLE_ABLATE_MODE=request");
    }
    if (stream < 0) std::abort();
    if (size_t(stream) >= stream_ablate_.size()) stream_ablate_.resize(size_t(stream) + 1, 0);
    stream_ablate_[size_t(stream)] = on;
  }

 private:
  bool StreamAblated(int stream) const {
    return stream >= 0 && size_t(stream) < stream_ablate_.size() && stream_ablate_[size_t(stream)];
  }
  // The ablation of the current pass: `on` when some row is ablated; `stock` marks the stock rows of a mixed pass.
  // Process-wide mode: every row. Request mode: each row's stream. A pass with no ablated row takes the stock path.
  struct AblPassRows { bool on = false; uint32_t stock = 0; };
  AblPassRows AblPass(int R) const {
    if (!abl_y_) return {};
    if (!abl_request_) return {true, 0};
    AblPassRows pass;
    const auto row = [&](int r, int stream) {
      if (StreamAblated(stream)) pass.on = true;
      else {
        if (r >= 32) std::abort();  // the kernel's mask holds 32 rows; a batch or verify pass has at most 16
        pass.stock |= 1u << r;
      }
    };
    if (!batch_streams_.empty()) {
      for (int r = 0; r < R; ++r) row(r, batch_streams_[size_t(r)]);
    } else if (VerificationSpansActive()) {
      for (const auto& span : verify_spans_)
        for (int r = span.row; r < span.row + span.rows; ++r) row(r, span.stream);
    } else {
      return {StreamAblated(ActiveStream()), 0};
    }
    if (!pass.on) pass.stock = 0;
    return pass;
  }

  const float* AblMlp(int li) const { return li < kLayers && abl_now_.on ? abl_mlp_[li] : nullptr; }
  const float* AblAttn(int li) const { return li < kLayers && abl_now_.on ? abl_attn_[li] : nullptr; }

  bool AblAttnIn(int li) const { return li < kLayers && abl_attn_in_[li]; }
  bool AblMoeExt(int li) const { return li < kLayers && abl_moe_ext_[li]; }

  void CheckAblRows(int R) const {
    if (R > abl_rows_) {
      std::fprintf(stderr, "ablation scratch holds %d rows, not %d\n", abl_rows_, R);
      std::abort();
    }
  }

  // y is in abl_y_; post_ holds the inject gates of the current HC read. h_fp16: H is the fp16 stream of a bulk prefill.
  void AblateWrite(const float* ab, int rank, float* H, int ldh, int R, bool h_fp16 = false) {
    CheckAblRows(R);
    if (h_fp16) AblateWriteFp16(ab, rank, H, ldh, R);
    else if (rank == 2) LaunchAblateWriteRank2(R, abl_y_, ab, post_, H, ldh, abl_now_.stock);
    else LaunchAblateWrite(R, abl_y_, ab, post_, H, ldh, abl_now_.stock);
  }
  void AblateWriteFp16(const float* ab, int rank, float* H, int ldh, int R);

  // The attention site of layer li; x is the output projection's input (F16 rows of kMixerOutWidth), which only
  // abl_attn_in reads.
  void AblateWriteAttn(int li, const float* ab, const __half* x, float* H, int ldh, int R, bool h_fp16 = false) {
    const int rank = abl_attn_rank_[li];
#ifdef QWEN4_ABLATE_EXT_WRITE
    if (AblAttnIn(li)) {
      CheckAblRows(R);
      if (rank == 2) LaunchAblateWriteAttnInRank2(R, abl_y_, x, kMixerOutWidth, ab, post_, H, ldh, abl_now_.stock);
      else LaunchAblateWriteAttnIn(R, abl_y_, x, kMixerOutWidth, ab, post_, H, ldh, abl_now_.stock);
      return;
    }
#endif
    (void)x;
    AblateWrite(ab, rank, H, ldh, R, h_fp16);
  }

  // The MoE site of layer li; ys is the shared expert output before its gate (rows of ldys), which only
  // abl_routed and abl_shexp read.
  void AblateWriteMoe(int li, const float* ab, const float* ys, int ldys, float* H, int ldh, int R, bool h_fp16 = false) {
    const int rank = abl_mlp_rank_[li];
#ifdef QWEN4_ABLATE_EXT_WRITE
    if (AblMoeExt(li)) {
      CheckAblRows(R);
      if (rank == 2) {
        LaunchAblateWriteMoeRank2(R, abl_y_, ys, ldys, ab, abl_moe_routed_rank_[li], abl_moe_shexp_rank_[li], wts_,
                                  post_, H, ldh, abl_now_.stock, moe_top_k_);
      } else {
        LaunchAblateWriteMoe(R, abl_y_, ys, ldys, ab, abl_moe_shexp_[li], wts_, post_, H, ldh, abl_now_.stock,
                             moe_top_k_);
      }
      return;
    }
#endif
    (void)ys;
    (void)ldys;
    AblateWrite(ab, rank, H, ldh, R, h_fp16);
  }

  // Opt-in (CRUCIBLE_PERSISTENT_GDN=1): one persistent kernel runs the R=1
  // GDN attention side (HC read, projections, recurrence, residual).
  bool PersistentGdnOn() const { return !m_.native_fp8_bf16 && use_pgdn_; }

  void PersistentGdnSide(int li, const Layer& L, const LayerGroups& G, int pos0) {
    if (!pgdn_bar_) {
      pgdn_bar_ = Zeros<uint32_t>(2);
      pgdn_error_ = Zeros<uint32_t>(1);
    }
    const size_t lds = std::max(G.a_in.lds, G.a_out.lds);
    auto& b = pgdn_items_[li];
    if (!b[0].items) {
      const int grid = PersistentGdnBlocks(lds);
      b[0] = BuildBalancedItems(G.a_in.jobs, grid, true);
      b[1] = BuildBalancedItems(G.a_out.jobs, grid, true);
    }
    // The grid barriers need every block resident; lookahead blocks take CU slots.
    if (PlansFor(1).policy.blocks != 0) {
      crucible::SwitchFatal("CRUCIBLE_PERSISTENT_GDN=1 needs CRUCIBLE_LOOKAHEAD=0");
    }
    // Its HC read has the VALU arithmetic; R > 1 would use the WMMA one.
    if (hc_wmma_) {
      crucible::SwitchFatal("CRUCIBLE_PERSISTENT_GDN=1 needs CRUCIBLE_HC_WMMA=0");
    }
    SequenceState& s = *sequence_;
    GdnArgs g{qkv_, z_, x_, L.gdn.ab, L.gdn.conv, L.gdn.A_log, L.gdn.dt_bias, L.gdn.gamma,
              s.ghist.at(li), s.gstate.at(li), L.gdn.out.suh, G.a_out.jobs[0].xh, s.gpend.at(li),
              pos0, 1, 0, 1};
    const bool front = G.a_in.d_front && G.a_out.d_front;
    LaunchPersistentGdn({L.hca, front ? PersistentFrontGroup(G.a_in, &b[0]) : PersistentGroup(G.a_in, &b[0]),
                         front ? PersistentFrontGroup(G.a_out, &b[1]) : PersistentGroup(G.a_out, &b[1]), g,
                         H_, dots_, ss_, x_, post_, pgdn_bar_, pgdn_error_, nullptr},
                        lds, b[0].blocks, front);
  }

  void Block(int li, const Layer& L, const LayerGroups& G, int R, int pos0, int replay,
             int commit) {
    abl_now_ = li < kLayers ? AblPass(R) : AblPassRows{};
    const float* const abl_attn = AblAttn(li);
    if (li < kLayers && !L.attn && R == 1 && replay == 0 && commit == 1 && batch_streams_.empty() && !VerificationSpansActive() &&
        PersistentGdnOn() && !abl_attn && loop_active_passes_ == 0) {
      PersistentGdnSide(li, L, G, pos0);
      Mark("gdn_side");
#ifdef QWEN4_MODEL_TARGET
      // PersistentGdnKernel writes L.hca's exact mixed output to x_ and does not overwrite it before BlockMoe.
      if (li > 0 && dflash2_ && qwen4::DFlashAuxSlot(li - 1) >= 0) {
        if (prof_) Mark("before_tap");
        dflash2_->CaptureMixed(li - 1, x_, 1, false, false);
        if (prof_) Mark("dflash_tap");
      }
#endif
      BlockMoe(li, L, G, R);
      return;
    }
    BlockAttention(li, L, G, R, pos0, replay, commit);
    BlockMoe(li, L, G, R);
  }

  // Scores the last row stack at `last` through the MTP mixer and active draft head, writing `out_choice`.
  void MtpScoreLastRow(const float* last, bool full_head, DraftChoice* out_choice) {
    head_screen_ws_.active = false;
    head_screen_plan_ = nullptr;
    const Hc& hc = m_.mtp.mixer;
    if (hc_wmma_) {
#ifdef QWEN4_MODEL_TARGET
      if (hc.q8.fn)
        qwen4::LaunchHcQ8Valu(hc.q8, hc.M, hc.w1, last, 1, x_, nullptr, hcw_);
      else
#else
      if (hc.q8.fn && !NumericsExact() && hcw_.hi_only)
        HcQ8Launch(hc.M, hc.w1, last, 1, x_, nullptr, hcw_, hc.q8);
      else
#endif
      HcW2Launch(hc.fn, hc.fnf, hc.M, hc.up, hc.upf, hc.w1, last, 1, x_, nullptr, hcw_, ++hcw_epoch_, hc.q8);
    } else {
      HcDotsKernel<1><<<((hc.M + 1) * kStreams + 7) / 8, 256>>>(hc.fn, hc.M, last, dots_, ss_);
      Mark("hc_dots");
      HcMixKernel<1><<<kHidden / 16, 256>>>(hc.up, hc.w1, dots_, hc.M, ss_, last, x_, nullptr);
    }
    Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
    const bool bf16_dense = bf16_draft_active_ && bf16_draft_dense_;
#else
    const bool bf16_dense = false;
#endif
    const bool dense_head = (draft_dense_ != nullptr || bf16_dense) && !full_head;
    const bool block_head = draft_blocks_ && !dense_head && !full_head;
    const Group& head = block_head ? draft_group_ : PlansFor(1).head;
#ifdef QWEN4_MODEL_TARGET
    const bool bf16_q_head = m_.head.IsBf16() && block_head && bf16_draft_q_;
#else
    const bool bf16_q_head = false;
#endif
    const bool q_head = (block_head && draft_q_) || bf16_q_head;
#ifdef QWEN4_MODEL_TARGET
    if (m_.head.IsBf16()) {
      if (bf16_q_head)
        bf16_draft_q_->Score(x_, xh_, 1, logits_, draft_blocks_, out_choice);
      else if (dense_head)
        qwen4::LaunchBf16DraftLinearView(m_.head.bf16, m_.head.huff, draft_blocks_, draft_size_, x_, kHidden, logits_,
                                         kVocab, 1, true);
      else if (block_head)
        qwen4::LaunchBf16DraftLinearView(m_.head.bf16, m_.head.huff, draft_blocks_, draft_head_.O, x_, kHidden, logits_,
                                         kVocab, 1, false);
      else
        qwen4::LaunchBf16LinearView(m_.head.bf16, m_.head.huff, kVocab, kHidden, x_, kHidden, logits_, kVocab, nullptr,
                                    1, false, false);
    } else
#endif
    if (dense_head) {
      LinInKernel<<<(head.nin + 7) / 8, 256>>>(head.d_jobs, head.d_in, head.nin);
      DraftDenseGemvKernel<<<(draft_size_ + 7) / 8, 256>>>(draft_dense_, head.jobs[0].xh, logits_, draft_size_);
    } else if (q_head) {
      LinInKernel<<<(head.nin + 7) / 8, 256>>>(head.d_jobs, head.d_in, head.nin);
      draft_q_->Score(head.jobs[0].xh, 1, logits_, draft_blocks_, out_choice);
    } else RunGroup(head, true, true);
    if (!dense_head && !block_head && !q_head && lm_head_lora_.dev.Valid())
      crucible::LaunchLmHeadLoraAdd(lm_head_lora_.dev, x_, kHidden, logits_, kVocab, lm_head_lora_.mid, 1, 0);
    if (!q_head && out_choice)
      DraftChoiceKernel<<<1, 1024>>>(logits_, dense_head ? draft_size_ : block_head ? draft_head_.O : kVocab,
                                    full_head ? nullptr : draft_blocks_, out_choice, dense_head);
  }

  // Runs the MTP input fusion (embed + stack -> H_) for R rows reading device token IDs `d_tok` and stacks `stacks`.
  void MtpInputFusion(const Plans& P, const int* d_tok, const float* stacks, int R) {
    MtpPrepKernel<<<R, 1024>>>(m_.embed, d_tok, stacks, m_.mtp.ne1, m_.mtp.nh1, mE_, mN_);
#ifdef QWEN4_MODEL_TARGET
    if (m_.mtp.fe.IsBf16())
      qwen4::LaunchBf16LinearView(m_.mtp.fe.bf16, m_.mtp.fe.huff, kHidden, kHidden, mE_, kHidden, mep_, kHidden,
                                  nullptr, R, false, false);
    if (m_.mtp.fh.IsBf16())
      // mN_ and mhp_ store [R][kStreams][kHidden] contiguously -> read m_.mtp.fh ONCE for all streams!
      qwen4::LaunchBf16LinearView(m_.mtp.fh.bf16, m_.mtp.fh.huff, kHidden, kHidden, mN_, kHidden, mhp_, kHidden,
                                  nullptr, kStreams * R, false, false);
    if (!m_.mtp.fe.IsBf16() || !m_.mtp.fh.IsBf16())
      RunGroup(P.mtp_in, true, true);
#else
    RunGroup(P.mtp_in, true, true);
#endif
    MtpFuseKernel<<<dim3(kWide / 256, R), 256>>>(mhp_, mep_, H_);
    Mark("mtp_in");
  }

  // KV-only MTP catch-up for all R rows at `mpos`: skips q_proj, QSA select/attn, o_proj, and MoE.
  void MtpAttentionKvOnly(const Layer& L, const LayerGroups& G, int R, int mpos) {
    HcRead(L.hca, R, false);
    Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
    if (L.qsa.k.IsBf16()) {
      if (L.qsa.k.huff.Valid() || L.qsa.v.huff.Valid()) {
        qwen4::LaunchBf16LinearView(L.qsa.k.bf16, L.qsa.k.huff, kQsaKvWidth, kHidden, x_, kHidden, k_, kQsaKvWidth,
                                    nullptr, R, false, false);
        qwen4::LaunchBf16LinearView(L.qsa.v.bf16, L.qsa.v.huff, kQsaKvWidth, kHidden, x_, kHidden, v_, kQsaKvWidth,
                                    nullptr, R, false, false);
      } else {
        qwen4::LaunchBf16FusedProj2(L.qsa.k.bf16, kQsaKvWidth, k_, L.qsa.v.bf16, kQsaKvWidth, v_, x_, kHidden, R);
      }
      qwen4::LaunchBf16LinearView(L.qsa.idx.bf16, L.qsa.idx.huff, kQsaIdxWidth, kHidden, x_, kHidden, idx_,
                                  kQsaIdxWidth, nullptr, R, false, false);
    } else
#endif
    RunGroup(G.a_in_kv, true, true);
    Mark("qsa_proj");
    const QsaArgs a = QsaRow(kLayers, L, G, R, mpos, *sequence_, 0);
    crucible::prefill::LaunchQsaPrefillCache(a, nullptr, true, true);
    Mark("qsa_core");
  }

  // Scored multi-row MTP attention (R > 1): rows 0..R-2 populate MTP KV/index cache only; row R-1 runs full R=1 QSA
  // attention and o_proj on row 0, leaving its post-attention stack in H_[0].
  void MtpAttentionLastRow(const Layer& L, const LayerGroups& G, const LayerGroups& G1, int R, int mpos) {
    HcRead(L.hca, R, true);
    Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
    const bool bf16_attn = L.qsa.q.IsBf16();
    if (bf16_attn) {
      if (L.qsa.k.huff.Valid() || L.qsa.v.huff.Valid()) {
        qwen4::LaunchBf16LinearView(L.qsa.k.bf16, L.qsa.k.huff, kQsaKvWidth, kHidden, x_, kHidden, k_, kQsaKvWidth,
                                    nullptr, R, false, false);
        qwen4::LaunchBf16LinearView(L.qsa.v.bf16, L.qsa.v.huff, kQsaKvWidth, kHidden, x_, kHidden, v_, kQsaKvWidth,
                                    nullptr, R, false, false);
      } else {
        qwen4::LaunchBf16FusedProj2(L.qsa.k.bf16, kQsaKvWidth, k_, L.qsa.v.bf16, kQsaKvWidth, v_, x_, kHidden, R);
      }
      qwen4::LaunchBf16LinearView(L.qsa.idx.bf16, L.qsa.idx.huff, kQsaIdxWidth, kHidden, x_, kHidden, idx_,
                                  kQsaIdxWidth, nullptr, R, false, false);
    } else
#endif
    RunGroup(G.a_in_kv, true, true);
    HIP_OK(hipMemcpyAsync(x_, x_ + (size_t)(R - 1) * kHidden, sizeof(float) * kHidden, hipMemcpyDeviceToDevice, 0));
    HIP_OK(hipMemcpyAsync(post_, post_ + (size_t)(R - 1) * kStreams, sizeof(float) * kStreams, hipMemcpyDeviceToDevice,
                          0));
    HIP_OK(hipMemcpyAsync(H_, H_ + (size_t)(R - 1) * kWide, sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
#ifdef QWEN4_MODEL_TARGET
    if (bf16_attn)
      qwen4::LaunchBf16LinearView(L.qsa.q.bf16, L.qsa.q.huff, kQsaQWidth, kHidden, x_, kHidden, q_, kQsaQWidth,
                                  nullptr, 1, false, false);
    else
#endif
    RunGroup(G1.a_in_q, true, true);
    Mark("qsa_proj");
    const QsaArgs kv_a = QsaRow(kLayers, L, G, R - 1, mpos, *sequence_, 0);
    crucible::prefill::LaunchQsaPrefillCache(kv_a, nullptr, true, true);
    QsaArgs last_a = QsaRow(kLayers, L, G1, 1, mpos + R - 1, *sequence_, 0);
    last_a.k = k_ + (size_t)(R - 1) * kQsaKvWidth;
    last_a.v = v_ + (size_t)(R - 1) * kQsaKvWidth;
    last_a.idx = idx_ + (size_t)(R - 1) * kQsaIdxWidth;
    QsaCoreOneRow(kLayers, last_a);
    Mark("qsa_core");
#ifdef QWEN4_MODEL_TARGET
    if (bf16_attn)
      qwen4::LaunchBf16LinearView(L.qsa.o.bf16, L.qsa.o.huff, kHidden, L.qsa.o.I, G1.a_out.jobs[0].xh, L.qsa.o.I, H_,
                                  kWide, post_, 1, true, true);
    else
#endif
    RunGroup(G1.a_out, false, true);
    Mark("qsa_oproj");
  }

  // The attention half of Block: HC read, projections, attention core and output projection into H().
  // Block sets abl_now_ for layer li < kLayers; the scored MTP catch-up (li == kLayers) has no ablation: AblAttn is null there.
  void BlockAttention(int li, const Layer& L, const LayerGroups& G, int R, int pos0, int replay, int commit) {
    const float* const abl_attn = AblAttn(li);
    HcRead(L.hca, R, true);
    Mark("hc_mix");
#ifdef QWEN4_MODEL_TARGET
    // Exact %next_mixed DFlash2 feature tap: layer[l+1].hca output x_[R, 2048] for l in {19, 23, 27, 31, 35}.
    if (li > 0 && li < kLayers && dflash2_ && qwen4::DFlashAuxSlot(li - 1) >= 0) {
      if (prof_) Mark("before_tap");
      dflash2_->CaptureMixed(li - 1, x_, R, false, false);
      if (prof_) Mark("dflash_tap");
    }
#endif
#ifdef QWEN4_MODEL_TARGET
    const bool bf16_attn = L.attn ? L.qsa.q.IsBf16() : L.gdn.qkv.IsBf16();
    if (bf16_attn) {
      if (L.attn) {
        if (L.qsa.q.huff.Valid() || L.qsa.k.huff.Valid() || L.qsa.v.huff.Valid() || L.qsa.idx.huff.Valid()) {
          qwen4::LaunchBf16LinearView(L.qsa.q.bf16, L.qsa.q.huff, kQsaQWidth, kHidden, x_, kHidden, q_, kQsaQWidth,
                                      nullptr, R, false, false);
          if (!L.qsa.k.huff.Valid() && !L.qsa.v.huff.Valid()) {
            qwen4::LaunchBf16FusedProj2(L.qsa.k.bf16, kQsaKvWidth, k_, L.qsa.v.bf16, kQsaKvWidth, v_, x_, kHidden, R);
          } else {
            qwen4::LaunchBf16LinearView(L.qsa.k.bf16, L.qsa.k.huff, kQsaKvWidth, kHidden, x_, kHidden, k_, kQsaKvWidth,
                                        nullptr, R, false, false);
            qwen4::LaunchBf16LinearView(L.qsa.v.bf16, L.qsa.v.huff, kQsaKvWidth, kHidden, x_, kHidden, v_, kQsaKvWidth,
                                        nullptr, R, false, false);
          }
          qwen4::LaunchBf16LinearView(L.qsa.idx.bf16, L.qsa.idx.huff, kQsaIdxWidth, kHidden, x_, kHidden, idx_,
                                      kQsaIdxWidth, nullptr, R, false, false);
        } else {
          qwen4::LaunchBf16FusedProj4(L.qsa.q.bf16, kQsaQWidth, q_, L.qsa.k.bf16, kQsaKvWidth, k_, L.qsa.v.bf16,
                                      kQsaKvWidth, v_, L.qsa.idx.bf16, kQsaIdxWidth, idx_, x_, kHidden, R);
        }
      } else {
        if (L.gdn.qkv.huff.Valid() || L.gdn.z.huff.Valid()) {
          qwen4::LaunchBf16LinearView(L.gdn.qkv.bf16, L.gdn.qkv.huff, kGdnQkvWidth, kHidden, x_, kHidden, qkv_,
                                      kGdnQkvWidth, nullptr, R, false, false);
          qwen4::LaunchBf16LinearView(L.gdn.z.bf16, L.gdn.z.huff, kGdnValueWidth, kHidden, x_, kHidden, z_,
                                      kGdnValueWidth, nullptr, R, false, false);
        } else {
          qwen4::LaunchBf16FusedProj2(L.gdn.qkv.bf16, kGdnQkvWidth, qkv_, L.gdn.z.bf16, kGdnValueWidth, z_, x_,
                                      kHidden, R);
        }
      }
    } else
#endif
    if (G.a_in_wmma.fused) {
      G.a_in_wmma.Run(true, true);
    } else
    RunGroup(G.a_in, true, true);
    loop_ab_delta_active_ = false;
    if (loop_active_passes_ > 0 && li < kLayers) {
      if (L.attn) {
        LoopLoraAddF32(x_, kHidden, q_, kQsaQWidth, loop_pass_, li, LoopTarget::kQsaQ, R);
        LoopLoraAddF32(x_, kHidden, k_, kQsaKvWidth, loop_pass_, li, LoopTarget::kQsaK, R);
        LoopLoraAddF32(x_, kHidden, v_, kQsaKvWidth, loop_pass_, li, LoopTarget::kQsaV, R);
      } else {
        LoopLoraAddF32(x_, kHidden, qkv_, kGdnQkvWidth, loop_pass_, li, LoopTarget::kGdnQkv, R);
        LoopLoraAddF32(x_, kHidden, z_, kGdnValueWidth, loop_pass_, li, LoopTarget::kGdnZ, R);
        if (HasLoopLora(loop_pass_, li, LoopTarget::kGdnA) || HasLoopLora(loop_pass_, li, LoopTarget::kGdnB)) {
          HIP_OK(hipMemsetAsync(loop_ab_delta_, 0, sizeof(float) * (size_t)R * (2 * kGdnHeads), 0));
          LoopLoraAddF32(x_, kHidden, loop_ab_delta_, 2 * kGdnHeads, loop_pass_, li, LoopTarget::kGdnA, R);
          LoopLoraAddF32(x_, kHidden, loop_ab_delta_ + kGdnHeads, 2 * kGdnHeads, loop_pass_, li, LoopTarget::kGdnB, R);
          loop_ab_delta_active_ = true;
        }
      }
    }
    Mark(L.attn ? "qsa_proj" : "gdn_proj");
    if (VerificationSpansActive()) VerificationAttentionCore(li,L,G);
    else
    if (batch_streams_.empty()) {
      AttentionCore(li, L, G, R, pos0, replay, commit, *sequence_, 0);
    } else {
      BatchAttentionCore(li, L, G, R);
    }
    loop_ab_delta_active_ = false;
    Mark(L.attn ? "qsa_core" : "gdn_core");
#ifdef QWEN4_MODEL_TARGET
    if (bf16_attn) {
      const Lin& olin = L.attn ? L.qsa.o : L.gdn.out;
      if (abl_attn)
        qwen4::LaunchBf16LinearView(olin.bf16, olin.huff, kHidden, olin.I, G.a_out.jobs[0].xh, olin.I, abl_y_, kHidden,
                                    nullptr, R, true, false);
      else
        qwen4::LaunchBf16LinearView(olin.bf16, olin.huff, kHidden, olin.I, G.a_out.jobs[0].xh, olin.I, H_, kWide,
                                    post_, R, true, true);
    } else
#endif
#ifdef QWEN4_MODEL_TARGET
    {
      const Group& aout = abl_attn && abl_request_ ? G.a_out_abl : G.a_out;
      if (!NumericsExact() && R > ring_rows::kRingChunkRows && R <= kPackedRows && ReadsFront(aout) &&
          aout.jobs.size() == 1 && VerifyWmmaOutSplitWidthSupported(aout.jobs[0].K) && aout.jobs[0].O % 128 == 0 &&
          aout.jobs[0].S >= 1 && (aout.jobs[0].I / 16) % (aout.jobs[0].S * kFrontTiles) == 0 && aout.jobs[0].epi != kEpiResidualFp16) {
#ifdef MODULAR_BUILD
        LaunchVerifyWmmaOutSplitModular(aout.jobs[0].K, aout.d_front, R, aout.jobs[0].O / 128, aout.jobs[0].S);
#else
        LaunchVerifyWmmaOutSplit(aout.jobs[0].K, aout.d_front, R, aout.jobs[0].O / 128, aout.jobs[0].S);
#endif
      } else {
        RunGroup(aout, false, true);
      }
    }
#else
    RunGroup(abl_attn && abl_request_ ? G.a_out_abl : G.a_out, false, true);
#endif
    if (loop_active_passes_ > 0 && li < kLayers) {
      const LoopTarget out_t = L.attn ? LoopTarget::kQsaO : LoopTarget::kGdnOut;
      const int out_in = L.attn ? kQsaOutWidth : kGdnValueWidth;
      if (HasLoopLora(loop_pass_, li, out_t)) {
        if (abl_attn) LoopLoraAddF16(G.a_out.jobs[0].xh, out_in, abl_y_, kHidden, loop_pass_, li, out_t, R);
        else LoopLoraAddF16Residual(G.a_out.jobs[0].xh, out_in, H_, kWide, loop_pass_, li, out_t, R);
      }
    }
    if (abl_attn) AblateWriteAttn(li, abl_attn, G.a_out.jobs[0].xh, H_, kWide, R);
    Mark(L.attn ? "qsa_oproj" : "gdn_oproj");
  }

  void BlockMoe(int li, const Layer& L, const LayerGroups& G, int R) {
    HcRead(L.hcm, R, true, nullptr, false, nullptr, kWide, 0, false, true);
    Mark("hc_mix");
    // The stage has the K3 and K4 instances only (MoeFusedKernelWide keeps wide and split packs).
    const bool sg_stage = MoeSgStageOn(li, R, G);
    const bool stage = !sg_stage && MoeStageOn(li, R) && G.gu.cache == 4 &&
                       NarrowMoeWidths(MoeWidths::Split(G.kr, G.kr_dn, G.ks));
    if (!NumericsExact() && L.moe.router_huff.Valid() && R <= kPackedRows) {
      crucible::huff_bf16::LaunchBf16HuffmanGemv(L.moe.router_huff, x_, kHidden, rlog_, kExperts + 1, nullptr, R,
                                                 false, false, kExperts + 1, kStreams, R > 4);
    } else
#ifdef QWEN4_MODEL_TARGET
    if (R <= kPackedRows)
      qwen4::LaunchF16RouterSplit4(L.moe.router, kExperts + 1, x_, kHidden, rlog_, kExperts + 1, R);
    else
#else
    if (!NumericsExact() && R <= kPackedRows)
      LaunchF16RouterSplit5(L.moe.router, kExperts + 1, x_, kHidden, rlog_, kExperts + 1, R);
    else
#endif
    LaunchDense(L.moe.router, kExperts + 1, kHidden, x_, kHidden, rlog_, kExperts + 1, R);
    if (loop_active_passes_ > 0 && li < kLayers)
      LoopLoraAddF32(x_, kHidden, rlog_, kExperts + 1, loop_pass_, li, LoopTarget::kMoeGate, R);
    if (sg_stage) {
      if (const float* ab = AblMlp(li)) {
        MoeSgStage(L, G, R, true, AblMoeExt(li));
        Mark("moe_gateup");
        AblateWriteMoe(li, ab, abl_ys_, kHidden, H_, kWide, R);
        Mark("moe_combine");
      } else {
        MoeSgStage(L, G, R, false, false);
        Mark("moe_gateup");
      }
      return;
    }
    if (stage) {
      const float* ab = AblMlp(li);
      MoeStage(L, G, ab != nullptr, ab && AblMoeExt(li));
      Mark("moe_gateup");
      if (ab) { AblateWriteMoe(li, ab, abl_ys_, kHidden, H_, kWide, R); Mark("moe_combine"); }
      return;
    }
    const bool sh_lora = loop_active_passes_ > 0 && li < kLayers && HasLoopSharedLora(loop_pass_, li);
#ifdef QWEN4_MODEL_TARGET
#if !(CRUCIBLE_DEBUG_NONFINITE & 1)
    if (L.moe.is_fp8 && !route_dump_ && !ecount_ && !sh_lora && R == 1) {
      qwen4::LaunchFp8MoeRouteAndUniqueSingleRow(MoeOverrideActive(), moe_top_k_, moe_alpha_norm_, rlog_, sel_moe_,
                                                 wts_, fp8_u_exp_, fp8_u_off_, fp8_u_rows_, fp8_slot_map_, fp8_num_unique_);
      Mark("moe_route");
      MoeRows(li, L, G, 1, false, true);
      return;
    }
#endif
#endif
    if (!MoeOverrideActive()) MoeRouteKernel<<<R, kExperts>>>(rlog_, sel_moe_, wts_);
    else MoeRouteDynKernel<<<R, kExperts>>>(rlog_, sel_moe_, wts_, moe_top_k_, moe_alpha_norm_ ? 1 : 0);
    if (route_dump_ && li < kLayers) DumpRoutes(li, R);
    if (ecount_) CountExpertsKernel<<<1, 32>>>(sel_moe_, R, ecount_ + (li == kLayers ? 2 * (kPackedRows + 1) : 0),
                                               moe_top_k_);
    if (sh_lora) LoopZeroSharedWeightKernel<<<(R + 255) / 256, 256>>>(wts_, loop_sh_w_, R, moe_top_k_);
    MoeRows(li, L, G, R, sh_lora);
  }

  // Routed experts with compact rows (moe_rows.h): each distinct expert runs
  // only the rows routed to it.
  void MoeRows(int li, const Layer& L, const LayerGroups& G, int R, bool sh_lora = false, bool route_fused = false) {
#ifdef QWEN4_MODEL_TARGET
    if (L.moe.is_fp8) {
      // Mixed EXL3+FP8-MTP allocates FP8 decode scratch for kMaxRows (MTP passes never exceed kMaxRows).
      if (!m_.native_fp8_bf16 && R > kMaxRows) std::abort();
      if (!route_fused) {
        if (!MoeOverrideActive())
          qwen4::Fp8MoeUniqueKernel<<<1, kExperts>>>(sel_moe_, R, fp8_u_exp_, fp8_u_off_, fp8_u_rows_, fp8_slot_map_,
                                                     fp8_num_unique_);
        else
          qwen4::Fp8MoeUniqueDynKernel<<<1, kExperts>>>(sel_moe_, R, moe_top_k_, fp8_u_exp_, fp8_u_off_, fp8_u_rows_,
                                                        fp8_slot_map_, fp8_num_unique_);
        Mark("moe_route");
      }
      const int max_u = std::min(R * moe_top_k_, kExperts);
      qwen4::LaunchFp8MoeDecode(L.moe.d_fp8_experts, fp8_u_exp_, fp8_u_off_, fp8_u_rows_, fp8_num_unique_, x_,
                                fp8_moe_mid_, fp8_moe_dn_, max_u, R);
      if (R > kMaxRows) {
        // Packed verify (R = 9..32): shared sg+su+sd then combine.
        if (L.moe.sg.huff.Valid() || L.moe.su.huff.Valid()) {
          qwen4::LaunchBf16LinearView(L.moe.sg.bf16, L.moe.sg.huff, kMoeInter, kHidden, x_, kHidden, fp8_sh_g_,
                                      kMoeInter, nullptr, R, false, false);
          qwen4::LaunchBf16LinearView(L.moe.su.bf16, L.moe.su.huff, kMoeInter, kHidden, x_, kHidden, fp8_sh_u_,
                                      kMoeInter, nullptr, R, false, false);
          qwen4::SwigluKernel<<<((size_t)R * kMoeInter + 255) / 256, 256>>>(fp8_sh_g_, fp8_sh_u_, fp8_sh_g_,
                                                                            (size_t)R * kMoeInter);
        } else {
          qwen4::LaunchBf16FusedProj2Split4(L.moe.sg.bf16, kMoeInter, fp8_sh_g_, L.moe.su.bf16, kMoeInter, fp8_sh_u_,
                                            x_, kHidden, R);
          qwen4::SwigluKernel<<<((size_t)R * kMoeInter + 255) / 256, 256>>>(fp8_sh_g_, fp8_sh_u_, fp8_sh_g_,
                                                                            (size_t)R * kMoeInter);
        }
        qwen4::LaunchBf16LinearView(L.moe.sd.bf16, L.moe.sd.huff, kHidden, kMoeInter, fp8_sh_g_, kMoeInter, fp8_sh_dn_,
                                    kHidden, nullptr, R, false, false);
        Mark("moe_gateup");
        if (const float* ab = AblMlp(li)) {
          if (!MoeOverrideActive())
            qwen4::Fp8MoeCombineKernel<true><<<dim3((kHidden + 255) / 256, R), 256>>>(
                fp8_moe_dn_, fp8_sh_dn_, fp8_slot_map_, wts_, nullptr, abl_y_, kHidden, R);
          else
            qwen4::Fp8MoeCombineDynKernel<true><<<dim3((kHidden + 255) / 256, R), 256>>>(
                fp8_moe_dn_, fp8_sh_dn_, fp8_slot_map_, wts_, nullptr, abl_y_, kHidden, R, moe_top_k_);
          AblateWriteMoe(li, ab, fp8_sh_dn_, kHidden, H_, kWide, R);
        } else {
          if (!MoeOverrideActive())
            qwen4::Fp8MoeCombineKernel<false><<<dim3((kHidden + 255) / 256, R), 256>>>(
                fp8_moe_dn_, fp8_sh_dn_, fp8_slot_map_, wts_, post_, H_, kWide, R);
          else
            qwen4::Fp8MoeCombineDynKernel<false><<<dim3((kHidden + 255) / 256, R), 256>>>(
                fp8_moe_dn_, fp8_sh_dn_, fp8_slot_map_, wts_, post_, H_, kWide, R, moe_top_k_);
        }
        Mark("moe_combine");
        return;
      }
      if (L.moe.sg.huff.Valid() || L.moe.su.huff.Valid()) {
        qwen4::LaunchBf16LinearView(L.moe.sg.bf16, L.moe.sg.huff, kMoeInter, kHidden, x_, kHidden, fp8_sh_g_, kMoeInter,
                                    nullptr, R, false, false);
        qwen4::LaunchBf16LinearView(L.moe.su.bf16, L.moe.su.huff, kMoeInter, kHidden, x_, kHidden, fp8_sh_u_, kMoeInter,
                                    nullptr, R, false, false);
        qwen4::SwigluKernel<<<((size_t)R * kMoeInter + 255) / 256, 256>>>(fp8_sh_g_, fp8_sh_u_, fp8_sh_g_,
                                                                          (size_t)R * kMoeInter);
      } else {
        qwen4::LaunchBf16GateUpSwiglu(L.moe.sg.bf16, L.moe.su.bf16, kMoeInter, x_, kHidden, fp8_sh_g_, kMoeInter, R);
      }
      Mark("moe_gateup");
      if (const float* ab = AblMlp(li)) {
        qwen4::LaunchFp8MoeSharedDownCombineView(L.moe.sd.bf16, L.moe.sd.huff, fp8_sh_g_, fp8_moe_dn_, fp8_slot_map_,
                                                 wts_, nullptr, abl_y_, kHidden, R, true,
                                                 AblMoeExt(li) ? abl_ys_ : nullptr, nullptr, moe_top_k_);
        AblateWriteMoe(li, ab, abl_ys_, kHidden, H_, kWide, R);
      } else {
        qwen4::LaunchFp8MoeSharedDownCombineView(L.moe.sd.bf16, L.moe.sd.huff, fp8_sh_g_, fp8_moe_dn_, fp8_slot_map_,
                                                 wts_, post_, H_, kWide, R, false, nullptr, nullptr, moe_top_k_);
      }
      Mark("moe_combine");
      return;
    }
#endif
#ifdef MODULAR_BUILD
    LaunchMoeRowsUniqueModular(sel_moe_, R, L.moe.d_experts, G.gu.d_jobs, G.dn.d_jobs, map_, mapj_, rowl_, moe_done_,
                               moe_top_k_);
    Mark("moe_route");
    LaunchMoeRowsInSlotsModular(G.gu.d_jobs, map_, mapj_, R, moe_top_k_);
    MoeFused(G, R);
    Mark("moe_gateup");
    if (const float* ab = AblMlp(li)) {
      LaunchMoeRowsCombineModular(true, G.dn.d_jobs, map_, mapj_, wts_, nullptr, abl_y_, R, moe_top_k_);
      if (sh_lora) LoopRunSharedExpertDecode(loop_pass_, li, G, R, abl_y_, kHidden, false);
#ifdef QWEN4_ABLATE_EXT_WRITE
      if (AblMoeExt(li)) LaunchMoeRowsSharedY(G.dn.d_jobs, abl_ys_, R, moe_top_k_);
#endif
      AblateWriteMoe(li, ab, abl_ys_, kHidden, H_, kWide, R);
    } else {
      LaunchMoeRowsCombineModular(false, G.dn.d_jobs, map_, mapj_, wts_, post_, H_, R, moe_top_k_);
      if (sh_lora) LoopRunSharedExpertDecode(loop_pass_, li, G, R, H_, kWide, true);
    }
    Mark("moe_combine");
#else
    if (!MoeOverrideActive())
      MoeRowsUniqueKernel<<<1, 512>>>(sel_moe_, R, L.moe.d_experts, G.gu.d_jobs, G.dn.d_jobs, map_, mapj_,
                                      rowl_, moe_done_);
    else
      MoeRowsUniqueDynKernel<<<1, 512>>>(sel_moe_, R, moe_top_k_, L.moe.d_experts, G.gu.d_jobs, G.dn.d_jobs, map_,
                                         mapj_, rowl_, moe_done_);
    Mark("moe_route");
    if (!MoeOverrideActive())
      MoeRowsInSlotsKernel<<<MoeInSlotsBlocks(R), 256>>>(G.gu.d_jobs, map_, mapj_, R);
    else
      MoeRowsInSlotsDynKernel<<<MoeInSlotsBlocks(R, moe_top_k_), 256>>>(G.gu.d_jobs, map_, mapj_, R, moe_top_k_);
    MoeFused(G, R);
    Mark("moe_gateup");
    if (const float* ab = AblMlp(li)) {
      if (!MoeOverrideActive())
        MoeRowsCombineKernel<true><<<(R * (kHidden / 128) + 7) / 8, 256>>>(G.dn.d_jobs, map_, mapj_, wts_, nullptr, abl_y_, R);
      else
        MoeRowsCombineDynKernel<true><<<(R * (kHidden / 128) + 7) / 8, 256>>>(G.dn.d_jobs, map_, mapj_, wts_, nullptr, abl_y_, R, moe_top_k_);
      if (sh_lora) LoopRunSharedExpertDecode(loop_pass_, li, G, R, abl_y_, kHidden, false);
#ifdef QWEN4_ABLATE_EXT_WRITE
      if (AblMoeExt(li)) LaunchMoeRowsSharedY(G.dn.d_jobs, abl_ys_, R, moe_top_k_);
#endif
      AblateWriteMoe(li, ab, abl_ys_, kHidden, H_, kWide, R);
    } else {
      if (!MoeOverrideActive())
        MoeRowsCombineKernel<<<(R * (kHidden / 128) + 7) / 8, 256>>>(G.dn.d_jobs, map_, mapj_, wts_, post_, H_, R);
      else
        MoeRowsCombineDynKernel<<<(R * (kHidden / 128) + 7) / 8, 256>>>(G.dn.d_jobs, map_, mapj_, wts_, post_, H_, R, moe_top_k_);
      if (sh_lora) LoopRunSharedExpertDecode(loop_pass_, li, G, R, H_, kWide, true);
    }
    Mark("moe_combine");
#endif
  }

  // Unified fused-stage stream-grid MoE for R = 1..kMoeSgStageMaxR (1..5 Flash-Next, 1..4 Qwen4; CRUCIBLE_MOE_B128=13),
  // plus R = 1 DynK = true under -prime / CRUCIBLE_MOE_TOP_K overrides.
  bool MoeSgStageOn(int li, int R, const LayerGroups& G) const {
#if CRUCIBLE_DEBUG_NONFINITE & 1
    constexpr bool kDebugNonfinite = true;
#else
    constexpr bool kDebugNonfinite = false;
#endif
    const auto& moe = li == kLayers ? m_.mtp.L.moe : m_.L[li].moe;
    const bool layer_fp8 = moe.is_fp8;
    return G.moe_uniform_k && G.kr == G.kr_dn &&
           MoeSgStageEligible(moe_b128_, R, G.kr, G.ks, G.gu.cache, m_.native_fp8_bf16, layer_fp8,
                              route_dump_ != nullptr, ecount_ != nullptr, AblMlp(li) != nullptr,
                              loop_active_passes_ > 0, kDebugNonfinite, G.kr_dn, MoeOverrideActive());
  }

  // Unfused stream-grid MoE (R = 2..32): requires uniform routed widths (kr == kr_dn) so split-routed layers
  // (e.g. Vemloir Split(3, 5, 8) / Split(35, 5, 8)) always route fail-closed to MoeFusedKernelWide.
  bool MoeSgOn(const LayerGroups& G, int pass_rows) const {
    return G.moe_uniform_k && G.kr == G.kr_dn && G.gu.cache == 4 &&
           MoeB128UsesStreamGrid(moe_b128_, pass_rows) &&
           MoeSgModeSupportsWidths(moe_b128_, G.kr, G.kr_dn, G.ks);
  }

  void MoeSgStage(const Layer& L, const LayerGroups& G, int R, bool ablate_store_y = false, bool ablate_ext = false) {
    const MoeSgStageArgs a{G.gu.d_jobs, G.dn.d_jobs, rlog_, L.moe.d_experts, ablate_store_y ? nullptr : post_,
                           ablate_store_y ? abl_y_ : H_, moe_sg_ctl_, ablate_ext ? abl_ys_ : nullptr,
                           ablate_ext ? wts_ : nullptr, moe_top_k_, moe_alpha_norm_ ? 1 : 0};
#ifdef MODULAR_BUILD
    LaunchMoeSgStageModeModular(R, moe_b128_, G.kr, G.ks, a);
#else
    switch (R) {
      case 1: MoeOverrideActive() ? MoeSgStageDispatchWidths<1, 0, true>(moe_b128_, G.kr, G.ks, a)
                                  : MoeSgStageDispatchWidths<1, 0, false>(moe_b128_, G.kr, G.ks, a); break;
      case 2: MoeSgStageDispatchWidths<2>(moe_b128_, G.kr, G.ks, a); break;
      case 3: MoeSgStageDispatchWidths<3>(moe_b128_, G.kr, G.ks, a); break;
      case 4: MoeSgStageDispatchWidths<4>(moe_b128_, G.kr, G.ks, a); break;
#ifdef QWEN4_MODEL_TARGET
      static_assert(kMoeSgStageMaxR == 4);
#else
      static_assert(kMoeSgStageMaxR == 5);
      case 5: MoeSgStageDispatchWidths<5>(moe_b128_, G.kr, G.ks, a); break;
#endif
      default: std::fprintf(stderr, "internal error: MoeSgStage invalid R=%d (max %d)\n", R, kMoeSgStageMaxR); std::abort();
    }
#endif
  }

  // The route, map, input transform and combine inside the expert launch (moe_stage.h).
  bool MoeStageOn(int li, int R) const {
    if (MoeOverrideActive()) return false;
#if CRUCIBLE_DEBUG_NONFINITE & 1
    return false;  // the probes sit in MoeRouteKernel
#endif
    const bool layer_fp8 = li == kLayers ? m_.mtp.L.moe.is_fp8 : m_.L[li].moe.is_fp8;
    return !m_.native_fp8_bf16 && !layer_fp8 && R == 1 && !route_dump_ && !ecount_ && loop_active_passes_ == 0;
  }

  void MoeStage(const Layer& L, const LayerGroups& G, bool ablate_store_y = false, bool ablate_ext = false) {
    const MoeStageArgs a{G.gu.d_jobs, G.d_gu8, G.n_gu8, G.dn.d_jobs, G.dn.d_items, G.dn.nitems, rlog_, L.moe.d_experts,
                         ablate_store_y ? nullptr : post_, ablate_store_y ? abl_y_ : H_, moe_sync_,
                         ablate_ext ? abl_ys_ : nullptr, ablate_ext ? wts_ : nullptr};
    const int grid = G.n_gu8 + G.dn.nitems;
#ifdef MODULAR_BUILD
    LaunchMoeStageModular(G.kr, grid, MoeFusedLds(1, 0, G.gu.lds, G.dn.lds), a);
#else
    const auto kernel = G.kr == 4 ? MoeStageKernel<1, 4, kMoePf, 4> : MoeStageKernel<1, 3, kMoePf, 4>;
    hipLaunchKernelGGL(kernel, dim3(grid), dim3(256), MoeFusedLds(1, 0, G.gu.lds, G.dn.lds), 0, a);
#endif
  }

#ifndef MODULAR_BUILD
  // pass_rows: rows of the forward (up to kPackedRows); R = min(pass_rows, kMaxRows).
  template <int R>
  void MoeFusedR(const LayerGroups& G, int pass_rows) {
    const MoeWidths w = MoeWidths::Split(G.kr, G.kr_dn, G.ks);
    if constexpr (R <= kMaxRows) {
      if (MoeSgOn(G, pass_rows)) {
        MoeSgLaunch<R>(G, pass_rows);
        return;
      }
    }
    if (NarrowMoeWidths(w)) {
      if (G.kr == 4) MoeFusedLaunch<R, 4>(G, pass_rows);
      else MoeFusedLaunch<R, 3>(G, pass_rows);
    } else {
      MoeFusedWideR<R>(G);
    }
  }

  // One MoeFusedKernelWide launch for each entry of kWideMoeWidths (moe_widths_test checks the list).
  template <int R, size_t N = 0>
  void MoeFusedWideR(const LayerGroups& G) {
    if constexpr (N < kWideMoeWidths.size()) {
      constexpr MoeWidths w = kWideMoeWidths[N];
      if (G.kr == w.kr && G.kr_dn == w.kr_dn && G.ks == w.ks) MoeFusedWideLaunch<R, w.kr, w.ks, w.kr_dn>(G);
      else MoeFusedWideR<R, N + 1>(G);
    } else {
      // ValidateLayer admits no other set of widths.
      std::fprintf(stderr, "internal error: MoE widths routed %d/%d shared %d\n", G.kr, G.kr_dn, G.ks);
      std::abort();
    }
  }

  // MoeFusedLaunch for non-narrow packs (MoeFusedKernelWide), with the same chunk rule; K2, K2.5 and
  // K3.5 routed experts (codes 25, 35) stage in chunks as K3 does (not measured against full staging).
  template <int R, int KR, int KS, int KRDN = KR>
  void MoeFusedWideLaunch(const LayerGroups& G) {
    bool chunk = false;
    auto kernel = G.gu.cache == 4 ? MoeFusedKernelWide<R, KR, KS, kMoePf, 4, kMoeCols, 0, KRDN>
                                  : MoeFusedKernelWide<R, KR, KS, kMoePf, 0, kMoeCols, 0, KRDN>;
    if constexpr (R > 1 && (KR == 2 || KR == 25 || KR == 3 || KR == 35)) {
      chunk = G.moe_chunk_fits;
      if (chunk)
        kernel = G.gu.cache == 4 ? MoeFusedKernelWide<R, KR, KS, kMoePf, 4, kMoeCols, kMoeChunk, KRDN>
                                 : MoeFusedKernelWide<R, KR, KS, kMoePf, 0, kMoeCols, kMoeChunk, KRDN>;
    }
    const size_t lds = MoeFusedLds(R, chunk ? kMoeChunk : 0, G.gu.lds, G.dn.lds);
    hipLaunchKernelGGL(kernel, dim3(G.gu.nitems + G.dn.nitems), dim3(256), lds, 0,
        G.gu.d_jobs, G.gu.d_items, G.gu.nitems, G.dn.d_jobs, G.dn.d_items, G.dn.nitems, moe_done_);
  }

  // CRUCIBLE_MOE_B128=13 (default), 12 and 3: the stream-grid kernel (moe_sg.h) on the jobs of BuildLayer (it ignores
  // the items); 12/13 use the grid-capped shape with LookaheadHold across all supported multi-K width pairs.
  template <int R>
  void MoeSgLaunch(const LayerGroups& G, int pass_rows) {
    MoeSgDispatchWidths<R>(moe_b128_, G.kr, G.ks, G.gu.d_jobs, G.dn.d_jobs, moe_sg_ctl_, pass_rows, 0, moe_top_k_);
  }

  template <int R, int KR>
  void MoeFusedLaunch(const LayerGroups& G, int pass_rows) {
    // CRUCIBLE_MOE_B128 (moe_b128.h, bitwise equal): K4 routed and K6 shared experts, cache policy 4, full
    // staging. 1: the B64 body on the engine items; 2: the Q4 body on the 20-block items of BuildLayer.
    if constexpr (KR == 4) {
      if (moe_b128_ != 0 && G.kr_dn == 4 && G.ks == 6 && G.gu.cache == 4) {
        if (G.moe_ib == 20) {
          hipLaunchKernelGGL((MoeQ4Kernel<R, 4, 5, 0>), dim3(G.gu.nitems + G.dn.nitems), dim3(160),
                             MoeFusedLds(R, 0, G.gu.lds, G.dn.lds), 0, G.gu.d_jobs, G.gu.d_items, G.gu.nitems,
                             G.dn.d_jobs, G.dn.d_items, G.dn.nitems, moe_done_);
          return;
        }
        if (MoeNarrowUsesB64(moe_b128_, pass_rows)) {
          hipLaunchKernelGGL((MoeQ4Kernel<R, 4, 8, 1>), dim3(G.gu.nitems + G.dn.nitems), dim3(256),
                             MoeFusedLds(R, 0, G.gu.lds, G.dn.lds), 0, G.gu.d_jobs, G.gu.d_items, G.gu.nitems,
                             G.dn.d_jobs, G.dn.d_items, G.dn.nitems, moe_done_);
          return;
        }
      }
    }
    // Chunked x staging pays from R=2 on with K3 experts (3.05); at R=1 the
    // full span is 5 KB. With K4 experts (4.05) it lost 0.2-0.5 ms at R=3..5
    // and was even at R=6..8 (v8-405.txt), so only K3 builds it. It stages gate/up activations in 40-tile
    // chunks (half the LDS of a full span at R=8): 3.05 forward -0.15 ms at R=2..5, -0.4 to -0.9 ms at R=6..8.
    bool chunk = false;
    auto kernel = G.gu.cache == 4 ? MoeFusedKernel<R, KR, kMoePf, 4> : MoeFusedKernel<R, KR>;
    if constexpr (R > 1 && KR == 3) {
      chunk = G.moe_chunk_fits;
      if (chunk)
        kernel = G.gu.cache == 4 ? MoeFusedKernel<R, KR, kMoePf, 4, kMoeCols, kMoeChunk>
                                 : MoeFusedKernel<R, KR, kMoePf, 0, kMoeCols, kMoeChunk>;
    }
    const size_t lds = MoeFusedLds(R, chunk ? kMoeChunk : 0, G.gu.lds, G.dn.lds);
    hipLaunchKernelGGL(kernel, dim3(G.gu.nitems + G.dn.nitems), dim3(256), lds, 0,
        G.gu.d_jobs, G.gu.d_items, G.gu.nitems, G.dn.d_jobs, G.dn.d_items, G.dn.nitems, moe_done_);
  }
#endif  // !MODULAR_BUILD

  // R: rows of the forward. Expert jobs hold at most kMaxRows compact rows (moe_chunk_map.h), so the kernels run
  // at min(R, kMaxRows) rows.
  void MoeFused(const LayerGroups& G, int R) {
#ifdef MODULAR_BUILD
    const int r = std::min(R, kMaxRows);
    const MoeWidths w = MoeWidths::Split(G.kr, G.kr_dn, G.ks);
    if (MoeSgOn(G, R)) {
      LaunchMoeSgModeModular(r, moe_b128_, G.kr, G.ks, G.gu.d_jobs, G.dn.d_jobs, moe_sg_ctl_, R, moe_top_k_);
      return;
    }
    const MoeFusedLaunchArgs a{G.kr, G.ks, G.gu.cache, G.moe_ib, moe_b128_, G.moe_chunk_fits, G.gu.lds, G.dn.lds,
                               G.gu.d_jobs, G.gu.d_items, G.gu.nitems, G.dn.d_jobs, G.dn.d_items, G.dn.nitems,
                               moe_done_, moe_sg_ctl_, moe_top_k_, G.kr_dn};
    if (NarrowMoeWidths(w)) {
      LaunchMoeFusedNarrowModular(r, R, a);
    } else if (r <= 2) {
      LaunchMoeFusedWideR12Modular(r, a);
    } else if (r <= 4) {
      if (WideMoeIsGroupA(w)) LaunchMoeFusedWideR34AModular(r, a);
      else LaunchMoeFusedWideR34BModular(r, a);
    } else if (r == 5) {
      if (WideMoeIsGroupA(w)) LaunchMoeFusedWideR5AModular(a);
      else LaunchMoeFusedWideR5BModular(a);
    } else if (r == 6) {
      if (WideMoeIsGroupA(w)) LaunchMoeFusedWideR6AModular(a);
      else LaunchMoeFusedWideR6BModular(a);
    } else if (r == 7) {
      if (WideMoeIsGroupA(w)) LaunchMoeFusedWideR7AModular(a);
      else LaunchMoeFusedWideR7BModular(a);
    } else {
      if (WideMoeIsGroupA(w)) LaunchMoeFusedWideR8AModular(a);
      else LaunchMoeFusedWideR8BModular(a);
    }
#else
    switch (std::min(R, kMaxRows)) {
      case 1: MoeFusedR<1>(G, R); break;
      case 2: MoeFusedR<2>(G, R); break;
      case 3: MoeFusedR<3>(G, R); break;
      case 4: MoeFusedR<4>(G, R); break;
      case 5: MoeFusedR<5>(G, R); break;
      case 6: MoeFusedR<6>(G, R); break;
      case 7: MoeFusedR<7>(G, R); break;
      default: MoeFusedR<8>(G, R); break;
    }
#endif
  }

  // Single one-layer MTP block driver shared by Mtp() and MtpChainGpu().
  // When last_row_moe is true (R > 1), rows 0..R-2 populate MTP KV/index cache only and row R-1 runs R=1 QSA + MoE
  // into H_[0] (optionally copied to H_[R-1]); otherwise runs full Block(kLayers, ...) for all R rows.
  void RunMtpBlock(const Plans& P, const Plans& P1, int R, int mpos, bool last_row_moe, bool copy_last_row) {
    if (last_row_moe) {
      MtpAttentionLastRow(m_.mtp.L, P.L[kLayers], P1.L[kLayers], R, mpos);
      BlockMoe(kLayers, m_.mtp.L, P1.L[kLayers], 1);
      if (copy_last_row) {
        float* const last_row = H_ + (size_t)(R - 1) * kWide;
        HIP_OK(hipMemcpyAsync(last_row, H_, sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
      }
    } else {
      Block(kLayers, m_.mtp.L, P.L[kLayers], R, mpos, 0, R);
    }
  }

  void InitHeadScreen() {
    if (!crucible::HeadScreenFromEnv() || (confidence_ && m_.head.I != kHeadScreenDimQwen4)) return;
    if (m_.head.IsBf16() || !m_.head.tiles || !m_.head.suh || !m_.head.svh) return;
    if (!crucible::HeadScreenSupportsLinear(m_.head.I, m_.head.O, m_.head.K, m_.head.front_s)) return;
    const size_t need = crucible::HeadScreenTotalBytes(m_.head.I, m_.head.O, confidence_ != nullptr);
    size_t dev_free = 0, dev_total = 0;
    HIP_OK(hipMemGetInfo(&dev_free, &dev_total));
    const auto host_avail = crucible::AvailableHostMemoryForStart();
    const size_t host_free = host_avail.value_or(dev_free);
    if (!crucible::HeadScreenFitsMemory(dev_free, host_free, need)) {
      std::fprintf(stderr, "head screen: auto-disabled (need %.1f MB + headroom, avail %.1f MB)\n",
                   need / 1e6, std::min(dev_free, host_free) / 1e6);
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    try {
      head_screen_ = std::make_unique<crucible::HeadScreenWeights>(
          m_.head.tiles, m_.head.suh, m_.head.svh, m_.head.I, m_.head.O, m_.head.K, m_.head.front_s, confidence_ != nullptr);
      head_screen_ws_.Init(m_.head.I, m_.head.O);
    } catch (const std::exception& e) {
      head_screen_.reset();
      head_screen_ws_.Release();
      std::fprintf(stderr, "head screen: auto-disabled (%s)\n", e.what());
      return;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "head screen: 2-bit front-ordered Q2 g64 enabled (K=%d, %.2f MB, build %.1f ms)\n",
                 m_.head.K, head_screen_->WeightBytes() / 1e6, ms);
  }

  void MaterializeFullTargetLogits() {
    if (!head_screen_ws_.active) return;
    const int R = head_screen_ws_.active_rows;
    const Plans& P = head_screen_plan_ ? *head_screen_plan_ : PlansFor(R);
    HIP_OK(hipMemcpyAsync(x_, head_screen_ws_.x_saved, sizeof(float) * size_t(R) * kHidden,
                          hipMemcpyDeviceToDevice, 0));
    if (P.head_wmma.fused) P.head_wmma.Run(true, true);
    else RunGroup(P.head, true, true);
    if (lm_head_lora_.dev.Valid())
      crucible::LaunchLmHeadLoraAdd(lm_head_lora_.dev, x_, kHidden, logits_, kVocab, lm_head_lora_.mid, R, 0);
    head_screen_ws_.active = false;
  }

  // draft: the MTP head, whose rows only propose (sampling::ReplaceNonfiniteDraftIds); else a target head.
  std::vector<int> Head(const Hc& mixer, const Plans& P, int R, bool draft = false) {
    overlap_logits_.Clear();
    head_screen_ws_.active = false;
    head_screen_plan_ = nullptr;
    HcRead(mixer, R, false);
    Mark("hc_mix");
    auto* scores = confidence_ && !draft ? confidence_->Begin(R) : nullptr;
    const bool use_screen = !draft && head_screen_ != nullptr && !m_.head.IsBf16() &&
                            !lm_head_lora_.dev.Valid() && R >= 1 && R <= crucible::kHeadScreenMaxRows &&
                            head_screen_hint_ != crucible::HeadScreenHint::kExact;
    if (use_screen) {
      // Stop the static-weight lookahead before streaming the 2-bit screen table so it does not prefetch full lm_head.
      lookahead_.Stop();
      const int top_b = crucible::HeadScreenTopBForHint(head_screen_hint_);
      head_screen_->Score(x_, xh_, R, top_b, ids_, head_screen_ws_, nullptr, scores, logits_);
      head_screen_plan_ = &P;
    } else {
#ifdef QWEN4_MODEL_TARGET
      if (m_.head.IsBf16())
        qwen4::LaunchBf16LinearView(m_.head.bf16, m_.head.huff, kVocab, kHidden, x_, kHidden, logits_, kVocab, nullptr,
                                    R, false, false);
      else
#endif
      if (P.head_wmma.fused)
        P.head_wmma.Run(true, true);
      else
      RunGroup(P.head, true, true);
      if (lm_head_lora_.dev.Valid())
        crucible::LaunchLmHeadLoraAdd(lm_head_lora_.dev, x_, kHidden, logits_, kVocab, lm_head_lora_.mid, R, 0);
      LaunchHeadArgmax(logits_, R, ids_, partial_, scores);
    }
    Mark("head");
    if (!use_screen) lookahead_.Stop();
    Collect();
    HIP_OK(hipMemcpyAsync(host_ids_.data(), ids_, sizeof(int) * R, hipMemcpyDeviceToHost, 0));
    // This also completes input transfers before the next Forward or Mtp reuse.
    HIP_OK(hipStreamSynchronize(0));
    FinishPleGather();
#if CRUCIBLE_DEBUG_NONFINITE & 1
    RequireNoNonfiniteSites();
#endif
    std::vector<int> ids(host_ids_.data(), host_ids_.data() + R);
    if (use_screen && scores) confidence_->Resolve(ids, logits_, partial_, nullptr, [&] {
      MaterializeFullTargetLogits();
      head_screen_ws_.active = true;  // Sampling still uses the original rescored blocks.
    });
    if (draft) sampling::ReplaceNonfiniteDraftIds(ids);
    else sampling::RequireFiniteHeadIds(ids);
    return ids;
  }

  // True when an EXL3 dense group in wide verify fits the fused packed WMMA path:
  // Qwen4 uses R > 16 (RM=2); Flash-Next uses R > 8 (RM=1 for R=9..16, RM=2 for R=17..32).
  static bool CanUseVerifyWmma(const std::vector<LinJob>& jobs, const std::vector<int>& front_s) {
    constexpr int kMinWmmaRows = ring_rows::kRingChunkRows;
    if (NumericsExact() || jobs.empty() || jobs[0].R <= kMinWmmaRows) return false;
    std::vector<int> widths;
    widths.reserve(jobs.size());
    bool front = false;
    for (size_t i = 0; i < jobs.size(); ++i) {
      const LinJob& j = jobs[i];
      if (!j.tiles || !PrefillWidthSupported(j.K) || j.O % (16 * kFusedWaves) != 0) return false;
      const int fs = i < front_s.size() ? front_s[i] : 0;
      if (i > 0 && (fs > 0) != front) return false;
      front = fs > 0;
      if (front && !FrontFitsShape(j.I / 16, j.O / 16, fs)) return false;
      widths.push_back(j.K);
    }
    const PrefillFusedClasses classes = PrefillFusedClassesOf(widths.data(), (int)widths.size(), true);
    const int wide = PrefillWideKOf(widths.data(), (int)widths.size());
    return classes.fused && (wide == 0 || (wide > 0 && jobs[0].R > ring_rows::kRingChunkRows));
  }
  static PrefillGemmShape VerifyWmmaShape(int R) {
    return PrefillGemmShape{R <= ring_rows::kRingChunkRows ? 1 : 2, true};
  }

  // li == kLayers is the MTP block, which the ablation never changes.
  void BuildLayer(LayerGroups& G, const Layer& L, int R, int li) {
    // An ablated output projection stores y; AblateWrite does the write-back.
    const bool abl = li < kLayers && abl_attn_[li];
    if (abl && StaticRows(R) > abl_rows_) {
      std::fprintf(stderr, "ablation scratch holds %d rows, not %d\n", abl_rows_, StaticRows(R));
      std::exit(2);
    }
    // Request mode: a_out is the stock plan and a_out_abl the ablated one; each pass picks (Block).
    const bool split = abl && abl_request_;
    float* const out_dst = abl && !split ? abl_y_ : H_;
    const int out_ld = abl && !split ? kHidden : 0, out_epi = abl && !split ? kEpiStore : kEpiResidual;
    float* const out_aux = abl && !split ? nullptr : post_;
    G.state_cache = ResolveRowPolicy(R, m_.head.K, m_.L[0].moe.experts[0].K[0]).state;
    // Static projections of a packed pass (R > kMaxRows) run kPackedRows rows;
    // each row's values do not depend on the row count, and rows >= R are
    // scratch that no later step reads.
    const int N = StaticRows(R);
    if (IsQsa(li)) {
      std::vector<LinJob> a_in_jobs{
          Job(L.qsa.q, x_, kHidden, q_, kQsaQWidth, kEpiStore, nullptr, N),
          Job(L.qsa.k, x_, kHidden, k_, kQsaKvWidth, kEpiStore, nullptr, N),
          Job(L.qsa.v, x_, kHidden, v_, kQsaKvWidth, kEpiStore, nullptr, N),
          Job(L.qsa.idx, x_, kHidden, idx_, kQsaIdxWidth, kEpiStore, nullptr, N)};
      const std::vector<int> a_in_front{L.qsa.q.front_s, L.qsa.k.front_s, L.qsa.v.front_s, L.qsa.idx.front_s};
      Build(G.a_in, a_in_jobs, N, false, 0, a_in_front);
      if (li == kLayers && R <= kMaxRows) {
        std::vector<LinJob> kv_jobs{
            Job(L.qsa.k, x_, kHidden, k_, kQsaKvWidth, kEpiStore, nullptr, N),
            Job(L.qsa.v, x_, kHidden, v_, kQsaKvWidth, kEpiStore, nullptr, N),
            Job(L.qsa.idx, x_, kHidden, idx_, kQsaIdxWidth, kEpiStore, nullptr, N)};
        const std::vector<int> kv_front{L.qsa.k.front_s, L.qsa.v.front_s, L.qsa.idx.front_s};
        Build(G.a_in_kv, kv_jobs, N, false, 0, kv_front, 8, -1, 0, true);
        if (R == 1) {
          Build(G.a_in_q, {Job(L.qsa.q, x_, kHidden, q_, kQsaQWidth, kEpiStore, nullptr, 1)}, 1, false, 0,
                {L.qsa.q.front_s}, 8, -1, 0, true);
        }
      }
      if (CanUseVerifyWmma(a_in_jobs, a_in_front))
        G.a_in_wmma.Build(a_in_jobs, VerifyWmmaShape(N), nullptr, partial_, partial_capacity_, xh_,
                          xh_capacity_, a_in_front);
      Build(G.a_out, {Job(L.qsa.o, nullptr, 0, out_dst, out_ld, out_epi, out_aux, N)}, N, false, 0,
            {L.qsa.o.front_s});
      if (split)
        Build(G.a_out_abl, {Job(L.qsa.o, nullptr, 0, abl_y_, kHidden, kEpiStore, nullptr, N)}, N, false, 0,
              {L.qsa.o.front_s});
    } else {
      std::vector<LinJob> a_in_jobs{
          Job(L.gdn.qkv, x_, kHidden, qkv_, kGdnQkvWidth, kEpiStore, nullptr, N),
          Job(L.gdn.z, x_, kHidden, z_, kGdnValueWidth, kEpiStore, nullptr, N)};
      const std::vector<int> a_in_front{L.gdn.qkv.front_s, L.gdn.z.front_s};
      Build(G.a_in, a_in_jobs, N, false, 0, a_in_front);
      if (CanUseVerifyWmma(a_in_jobs, a_in_front))
        G.a_in_wmma.Build(a_in_jobs, VerifyWmmaShape(N), nullptr, partial_, partial_capacity_, xh_,
                          xh_capacity_, a_in_front);
      Build(G.a_out, {Job(L.gdn.out, nullptr, 0, out_dst, out_ld, out_epi, out_aux, N)}, N, false, 0,
            {L.gdn.out.front_s});
      if (split)
        Build(G.a_out_abl, {Job(L.gdn.out, nullptr, 0, abl_y_, kHidden, kEpiStore, nullptr, N)}, N, false, 0,
              {L.gdn.out.front_s});
    }
    // The attention core writes the input of G.a_out (its xh); the ablated plan must read the same rows.
    if (split && (G.a_out_abl.jobs[0].xh != G.a_out.jobs[0].xh || G.a_out_abl.R != G.a_out.R)) {
      std::fprintf(stderr, "ablated output plan does not share the stock plan's input\n");
      std::exit(2);
    }
    if (loop_loaded_ && li < kLayers && li >= loop_cfg_.core_start &&
        li < loop_cfg_.core_end + loop_cfg_.coda_lora_layers) {
      Build(G.sh_gu,
            {Job(L.moe.sg, loop_sh_x_, kHidden, loop_sh_g_, kMoeInter, kEpiStore, nullptr, N),
             Job(L.moe.su, loop_sh_x_, kHidden, loop_sh_u_, kMoeInter, kEpiStore, nullptr, N)},
            N, true);
      Build(G.sh_dn, {Job(L.moe.sd, loop_sh_mid_, kMoeInter, loop_sh_y_, kHidden, kEpiStore, nullptr, N)}, N, true);
    }
    // Unique-expert jobs [0, R*kTopK), then the shared expert in chunks of
    // kMaxRows rows (moe_chunk_map.h). Routed slots start on expert 0;
    // MoeRowsUniqueKernel retargets them per forward.
    const ExpertPtrs& e0 = L.moe.experts[0];
    Lin rg{kHidden, kMoeInter, e0.K[0], (uint32_t*)e0.tiles[0], (__half*)e0.suh[0], (__half*)e0.svh[0]};
    Lin ru{kHidden, kMoeInter, e0.K[1], (uint32_t*)e0.tiles[1], (__half*)e0.suh[1], (__half*)e0.svh[1]};
    Lin rd{kMoeInter, kHidden, e0.K[2], (uint32_t*)e0.tiles[2], (__half*)e0.suh[2], (__half*)e0.svh[2]};
    std::vector<LinJob> gu, dn;
    const int U = R * moe_capacity_, expert_rows = std::min(R, kMaxRows);
    for (int u = 0; u < MoeExpertJobs(R, moe_capacity_); ++u) {
      const bool sh = u >= U;
      // Every job slot plans expert_rows rows. The last shared chunk of a
      // packed pass computes scratch rows past R (each row is independent),
      // so MoeFusedKernel<8> needs no shorter shared body (half its code).
      const int nr = expert_rows;
      gu.push_back(Job(sh ? L.moe.sg : rg, x_, kHidden, nullptr, 0, kEpiStore, nullptr, nr));
      gu.push_back(Job(sh ? L.moe.su : ru, x_, kHidden, nullptr, 0, kEpiStore, nullptr, nr));
      dn.push_back(Job(sh ? L.moe.sd : rd, nullptr, 0, nullptr, 0, kEpiStore, nullptr, nr));
    }
    G.kr = e0.K[0];
    G.kr_dn = e0.K[2];
    G.ks = L.moe.sg.K;
    bool uniform_k = L.moe.sg.K == L.moe.su.K && L.moe.sg.K == L.moe.sd.K;
    for (int e = 0; uniform_k && e < kExperts; ++e) {
      const ExpertPtrs& ep = L.moe.experts[e];
      uniform_k = ep.K[0] == G.kr && ep.K[1] == G.kr && ep.K[2] == G.kr;
    }
    G.moe_uniform_k = uniform_k;
    // MoeFusedKernel<..., kMoeCols> items span kMoeItemBlocks columns.
    // CRUCIBLE_MOE_B128=2: the Q4 body takes 20-block items (MoeQ4Kernel W = 5) at R > 1. R = 1 keeps 16-block
    // items, because MoeStage needs one combine group per down item.
    const bool q4 = moe_b128_ == 2 && R > 1 && G.kr == 4 && G.kr_dn == 4 && G.ks == 6;
    const int ib = q4 ? 20 : kMoeItemBlocks<kMoeCols>;
    G.moe_ib = ib;
    const int gu_items = q4 ? 2 * ((kMoeInter / 16 + 19) / 20) : kMoeGuItems<kMoeCols>;
    const bool shared_first=R>1;
    Build(G.gu, gu, expert_rows, true, 0, {}, ib, shared_first ? 2 * R * moe_top_k_ : -1, 0, false,
          &G.gu_table, R, 2);
    if (G.gu.nitems != MoeExpertJobs(R, moe_top_k_) * gu_items) {
      std::fprintf(stderr, "MoE gate/up items do not match the down-item wait count\n");
      std::exit(1);
    }
    if (R == 1) {
      std::vector<GemvItem> items;
      for (size_t ji = 0; ji < G.gu.jobs.size(); ++ji)
        for (int b0 = 0; b0 < G.gu.jobs[ji].O / 16; b0 += kMoeItemBlocks<1>)
          items.push_back({(int)ji, 0, b0, std::min(kMoeItemBlocks<1>, G.gu.jobs[ji].O / 16 - b0)});
      if (items.size() != gu.size() / 2 * kMoeGuItems<1>) {
        std::fprintf(stderr, "MoE 8-block gate/up items do not match the down-item wait count\n");
        std::exit(1);
      }
      G.d_gu8 = Upload(items);
      G.n_gu8 = phase_routing_ ? MoeExpertJobs(1) * kMoeGuItems<1> : int(items.size());
    }
    // MoeFusedKernel reads gate/up partials while down items already write
    // theirs, so the two groups need disjoint partial scratch.
    size_t gu_partial = 0;
    for (const LinJob& j : G.gu.jobs) gu_partial += (size_t)j.S * j.R * j.O;
    // The stream-grid kernel (CRUCIBLE_MOE_B128=3 and 12) writes the mid to the down jobs' xh while gate/up jobs still
    // read theirs, so the down group's xh starts after the gate/up inputs of the largest pass.
    Build(G.dn, dn, expert_rows, true, gu_partial, {}, ib, shared_first ? R * moe_top_k_ : -1,
          MoeDownXhOffset(moe_capacity_), false, &G.dn_table, R, 1);
    // The chunked bodies (MoeGemvCoreChunked; the bench MoeGemvChunked in
    // bench/kernels/moe_rows.h) stage whole kMoeChunk-tile chunks; another span runs
    // the full-span stage (bitwise equal).
    const auto whole = [](const LinJob& j) { return (j.I / 16 / j.S) % kMoeChunk == 0; };
    G.moe_chunk_fits = std::all_of(G.gu.jobs.begin(), G.gu.jobs.end(), whole) &&
                       std::all_of(G.dn.jobs.begin(), G.dn.jobs.end(), whole);
  }

  const Plans& PlansFor(int R) {
    auto it = plans_.find(R);
    if (it != plans_.end()) {
      auto& plan = *it->second;
      if (plan.moe_width != moe_top_k_) {
        const auto window = MoeJobWindowFor(R, moe_top_k_, moe_capacity_);
        for (auto& layer : plan.L) {
          layer.gu_table.Bind(layer.gu, window, 2, !MoeOverrideActive());
          layer.dn_table.Bind(layer.dn, window, 1, !MoeOverrideActive());
        }
        plan.moe_width = moe_top_k_;
      }
      return plan;
    }
    auto P = std::make_unique<Plans>();
    P->moe_width = moe_top_k_;
    if (R < 1 || R > kPackedRows) {
      std::fprintf(stderr, "invalid forward row count %d\n", R);
      std::exit(2);
    }
    if (!m_.native_fp8_bf16) P->policy = ResolveRowPolicy(R, m_.head.K, m_.L[0].moe.experts[0].K[0]);
    for (int l = 0; l < kLayers; ++l) {
      if (m_.native_fp8_bf16) {
        P->L[l].a_out.jobs.resize(1);
        P->L[l].a_out.jobs[0].xh = xh_;
      } else {
        BuildLayer(P->L[l], m_.L[l], R, l);
      }
    }
    if (m_.native_fp8_bf16) {
      P->L[kLayers].a_out.jobs.resize(1);
      P->L[kLayers].a_out.jobs[0].xh = xh_;
      plans_[R] = std::move(P);
      return *plans_[R];
    }
    if (R <= kMaxRows) {
      if (m_.mtp.L.moe.is_fp8) {
        P->L[kLayers].a_out.jobs.resize(1);
        P->L[kLayers].a_out.jobs[0].xh = xh_;
      } else {
        BuildLayer(P->L[kLayers], m_.mtp.L, R, kLayers);
      }
    }
    const int N = StaticRows(R);
    std::vector<LinJob> head_jobs{Job(m_.head, x_, kHidden, logits_, kVocab, kEpiStore, nullptr, N)};
    const std::vector<int> head_front{m_.head.front_s};
    Build(P->head, head_jobs, N, false, 0, head_front);
    if (CanUseVerifyWmma(head_jobs, head_front))
      P->head_wmma.Build(head_jobs, VerifyWmmaShape(N), nullptr, partial_, partial_capacity_, xh_, xh_capacity_,
                         head_front);
    // The MTP block runs at most kMaxRows rows.
    if (R > kMaxRows) {
      plans_[R] = std::move(P);
      return *plans_[R];
    }
    std::vector<LinJob> mi;
    if (!m_.mtp.fe.IsBf16()) mi.push_back(Job(m_.mtp.fe, mE_, kHidden, mep_, kHidden, kEpiStore, nullptr, R));
    if (!m_.mtp.fh.IsBf16()) {
      for (int st = 0; st < kStreams; ++st)
        mi.push_back(Job(m_.mtp.fh, mN_ + st * kHidden, kWide, mhp_ + st * kHidden, kWide, kEpiStore,
                         nullptr, R));
    }
    if (!mi.empty()) Build(P->mtp_in, mi, R, false);
    plans_[R] = std::move(P);
    return *plans_[R];
  }

  // Ensures the MTP layer (L[kLayers]) and projection (mtp_in) plans exist for R (1..kPackedRows).
  // R <= kMaxRows is already populated by PlansFor(R); R > kMaxRows builds lazily on first grouped MtpSpans call.
  const Plans& MtpPlansFor(int R) {
    PlansFor(R);
    Plans& P = *plans_.at(R);
    if (R <= kMaxRows || m_.native_fp8_bf16) return P;
    if (P.L[kLayers].a_out.jobs.empty()) {
      if (m_.mtp.L.moe.is_fp8) {
        P.L[kLayers].a_out.jobs.resize(1);
        P.L[kLayers].a_out.jobs[0].xh = xh_;
      } else {
        BuildLayer(P.L[kLayers], m_.mtp.L, R, kLayers);
      }
    }
    if (P.mtp_in.jobs.empty() && (!m_.mtp.fe.IsBf16() || !m_.mtp.fh.IsBf16())) {
      std::vector<LinJob> mi;
      if (!m_.mtp.fe.IsBf16()) mi.push_back(Job(m_.mtp.fe, mE_, kHidden, mep_, kHidden, kEpiStore, nullptr, R));
      if (!m_.mtp.fh.IsBf16()) {
        for (int st = 0; st < kStreams; ++st)
          mi.push_back(Job(m_.mtp.fh, mN_ + st * kHidden, kWide, mhp_ + st * kHidden, kWide, kEpiStore, nullptr, R));
      }
      if (!mi.empty()) Build(P.mtp_in, mi, R, false);
    }
    return P;
  }

  template <int R>
  void GemvR(const Group& g, bool in, bool out) {
    // A loaded front order (d_front == d_jobs) has no engine-order fallback.
    const bool front = ReadsFront(g);
    const LinJob* jobs = front ? g.d_front : g.d_jobs;
    if constexpr (R == 1) {
      // Expert jobs have no destination. Their fused schedule remains unchanged.
      const bool ring = ring_mode_ == kRingOn || (ring_mode_ == kRingFront && front);
      if (ring && g.jobs[0].dst) {
        // LinRingFlowKernel: no barrier between items and fused transforms. A wide group (K7, K8: the h6_ng8
        // packs) takes the MaxK 8 instantiation, bitwise equal to LinPolicyKernel<1, 8> (bench/p418_dense.hip:
        // 4.18 dense K8 front order 218 GB/s cold against 149 GB/s for LinPolicyKernel<1, 8> in engine order).
        const int grid = std::min(kRingBlocks, g.nitems), words = (int)(g.lds / 4);
        if (g.wide) {
          if (front) {
            LinRingFlowKernel<true, kMaxWideDecodeK><<<grid, 320, 2 * g.lds>>>(jobs, g.d_items, g.nitems, words, in,
                                                                              out);
          } else {
            LinRingFlowKernel<false, kMaxWideDecodeK><<<grid, 320, 2 * g.lds>>>(jobs, g.d_items, g.nitems, words, in,
                                                                               out);
          }
        } else if (front) {
          LinRingFlowKernel<true><<<grid, 320, 2 * g.lds>>>(jobs, g.d_items, g.nitems, words, in, out);
        } else {
          LinRingFlowKernel<false><<<grid, 320, 2 * g.lds>>>(jobs, g.d_items, g.nitems, words, in, out);
        }
        return;
      }
    }
    if constexpr (R > 1) {
      // R > 1 front-order dense groups through the ring (ring_rows.h): 3.05 dense groups 9.7-10.5 ms against
      // 10.7-12.5 ms for LinPolicyKernel at R=2..8, and each whole verify forward is faster with the lookahead
      // kept.
#ifdef QWEN4_MODEL_TARGET
      if (front && g.jobs[0].dst) {
        if (in) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
        if (g.wide) LinRingRowsWideKernel<R><<<std::min(kRingBlocks, g.nitems), 320>>>(jobs, g.d_items, g.nitems, out);
        else LinRingRowsKernel<R><<<std::min(kRingBlocks, g.nitems), 320>>>(jobs, g.d_items, g.nitems, out);
        return;
      }
#else
      if (front && g.jobs[0].dst && !g.wide) {
        if (in) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
        LinRingRowsKernel<R><<<std::min(kRingBlocks, g.nitems), 320>>>(jobs, g.d_items, g.nitems, out);
        return;
      }
#endif
    }
    if constexpr (R > kMaxRows) {
      // A full-span activation stage for 16 rows needs 80 KB of LDS, so a
      // packed pass reads an engine-order group through the ring too. Since
      // qsa-front both stock packs load every dense group in front order
      // (the front branch above), so this is the fallback for other packs.
      // MaxPassRows admits a packed pass only when every group fits.
      if (!PackedFits(g)) {
        std::fprintf(stderr, "internal error: a %d-row pass reached a group that MaxPassRows rejects\n", R);
        std::abort();
      }
      if (in) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
#ifdef QWEN4_MODEL_TARGET
      if (g.wide) LinRingRowsWideKernel<R, false><<<std::min(kRingBlocks, g.nitems), 320>>>(jobs, g.d_items, g.nitems, out);
      else LinRingRowsKernel<R, false><<<std::min(kRingBlocks, g.nitems), 320>>>(jobs, g.d_items, g.nitems, out);
#else
      LinRingRowsKernel<R, false><<<std::min(kRingBlocks, g.nitems), 320>>>(jobs, g.d_items, g.nitems, out);
#endif
    } else if (g.wide) {
      // K7 and K8 (the h6_ng8 packs) have their own instantiations, so K3..6 keep their code.
      if (g.fuse || g.cache) {
        if (front) LinPolicyKernel<R, kMaxWideDecodeK, true><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems, in, out);
        else LinPolicyKernel<R, kMaxWideDecodeK><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems, in, out);
      } else if (front) {
        LinGemvKernel<R, kMaxWideDecodeK, true><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems);
      } else {
        LinGemvKernel<R, kMaxWideDecodeK><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems);
      }
    } else {
    // Keep K6 register pressure out of both lower-width dispatch variants.
    if (g.fuse || g.cache) {
      if (front) {
        if (g.has_k6) LinPolicyKernel<R, 6, true><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems, in, out);
        else LinPolicyKernel<R, 5, true><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems, in, out);
      } else if (g.has_k6) {
        LinPolicyKernel<R><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems, in, out);
      } else {
        LinPolicyKernel<R, 5><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems, in, out);
      }
    } else if (front) {
      if (g.has_k6) LinGemvKernel<R, 6, true><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems);
      else LinGemvKernel<R, 5, true><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems);
    } else if (g.has_k6) {
      LinGemvKernel<R><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems);
    } else {
      LinGemvKernel<R, 5><<<g.nitems, 256, g.lds>>>(jobs, g.d_items, g.nitems);
    }
    }
  }

  void RunGroup(const Group& g, bool in, bool out) {
    const bool fi = in && (g.fuse & 1), fo = out && (g.fuse & 2);
    if (in && !fi) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
    if (!in && fo && ReadsFront(g) && g.jobs.size() == 1 && g.jobs.front().dst && Front6Fits(g.jobs.front(), g.R)) {
      LaunchFront6(g.R, g.d_front, g.d_items, g.nitems, g.lds);
      return;
    }
#ifdef MODULAR_BUILD
    const bool front = ReadsFront(g);
    const LinJob* jobs = front ? g.d_front : g.d_jobs;
    if (g.R == 1) {
      const bool ring = ring_mode_ == kRingOn || (ring_mode_ == kRingFront && front);
      if (ring && g.jobs[0].dst) {
        LaunchLinRingFlowModular(g.wide, front, std::min(kRingBlocks, g.nitems), 2 * g.lds, jobs, g.d_items, g.nitems,
                                 (int)(g.lds / 4), fi, fo);
        if (out && !fo) LinOutKernel<<<(g.nout + 7) / 8, 256>>>(g.d_jobs, g.d_out, g.nout);
        return;
      }
    }
#ifdef QWEN4_MODEL_TARGET
    if (g.R > 1 && front && g.jobs[0].dst) {
      if (fi) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
      LaunchLinRingRowsModular(g.R, g.wide, true, std::min(kRingBlocks, g.nitems), jobs, g.d_items, g.nitems, fo);
      if (out && !fo) LinOutKernel<<<(g.nout + 7) / 8, 256>>>(g.d_jobs, g.d_out, g.nout);
      return;
    }
#else
    if (g.R > 1 && front && g.jobs[0].dst && !g.wide) {
      if (fi) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
      LaunchLinRingRowsModular(g.R, true, std::min(kRingBlocks, g.nitems), jobs, g.d_items, g.nitems, fo);
      if (out && !fo) LinOutKernel<<<(g.nout + 7) / 8, 256>>>(g.d_jobs, g.d_out, g.nout);
      return;
    }
#endif
    if (g.R > kMaxRows) {
      if (!PackedFits(g)) {
        std::fprintf(stderr, "internal error: a %d-row pass reached a group that MaxPassRows rejects\n", g.R);
        std::abort();
      }
      if (fi) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
#ifdef QWEN4_MODEL_TARGET
      LaunchLinRingRowsModular(g.R, g.wide, false, std::min(kRingBlocks, g.nitems), jobs, g.d_items, g.nitems, fo);
#else
      LaunchLinRingRowsModular(g.R, false, std::min(kRingBlocks, g.nitems), jobs, g.d_items, g.nitems, fo);
#endif
    } else if (g.fuse || g.cache) {
      LaunchLinPolicyModular(g.R, g.wide, g.has_k6, front, jobs, g.d_items, g.nitems, g.lds, fi, fo);
    } else {
      LaunchLinGemvModular(g.R, g.wide, g.has_k6, front, jobs, g.d_items, g.nitems, g.lds);
    }
#else
    if (g.R > ring_rows::kRingChunkRows) {
      if (!PackedFits(g)) {
        std::fprintf(stderr, "internal error: a %d-row pass reached a group that MaxPassRows rejects\n", g.R);
        std::abort();
      }
      if (fi) LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
      const bool front = ReadsFront(g);
      const LinJob* jobs = front ? g.d_front : g.d_jobs;
      const int grid = std::min(kRingBlocks, g.nitems);
      auto launch_chunk = [&]<bool F>(int n, int row_off) {
#ifdef QWEN4_MODEL_TARGET
        if (g.wide) {
          switch (n) {
            case 1: LinRingRowsWideKernel<1, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 2: LinRingRowsWideKernel<2, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 3: LinRingRowsWideKernel<3, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 4: LinRingRowsWideKernel<4, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 5: LinRingRowsWideKernel<5, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 6: LinRingRowsWideKernel<6, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 7: LinRingRowsWideKernel<7, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 8: LinRingRowsWideKernel<8, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 9: LinRingRowsWideKernel<9, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 10: LinRingRowsWideKernel<10, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 11: LinRingRowsWideKernel<11, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 12: LinRingRowsWideKernel<12, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 13: LinRingRowsWideKernel<13, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 14: LinRingRowsWideKernel<14, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            case 15: LinRingRowsWideKernel<15, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
            default: LinRingRowsWideKernel<16, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          }
          return;
        }
#endif
        switch (n) {
          case 1: LinRingRowsKernel<1, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 2: LinRingRowsKernel<2, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 3: LinRingRowsKernel<3, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 4: LinRingRowsKernel<4, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 5: LinRingRowsKernel<5, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 6: LinRingRowsKernel<6, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 7: LinRingRowsKernel<7, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 8: LinRingRowsKernel<8, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 9: LinRingRowsKernel<9, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 10: LinRingRowsKernel<10, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 11: LinRingRowsKernel<11, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 12: LinRingRowsKernel<12, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 13: LinRingRowsKernel<13, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 14: LinRingRowsKernel<14, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          case 15: LinRingRowsKernel<15, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
          default: LinRingRowsKernel<16, F><<<grid, 320>>>(jobs, g.d_items, g.nitems, fo, row_off); break;
        }
      };
      for (int row_off = 0; row_off < g.R; row_off += ring_rows::kRingChunkRows) {
        const int n = std::min(ring_rows::kRingChunkRows, g.R - row_off);
        if (front) launch_chunk.template operator()<true>(n, row_off);
        else launch_chunk.template operator()<false>(n, row_off);
      }
    } else switch (g.R) {
      case 1: GemvR<1>(g, fi, fo); break;
      case 2: GemvR<2>(g, fi, fo); break;
      case 3: GemvR<3>(g, fi, fo); break;
      case 4: GemvR<4>(g, fi, fo); break;
      case 5: GemvR<5>(g, fi, fo); break;
      case 6: GemvR<6>(g, fi, fo); break;
      case 7: GemvR<7>(g, fi, fo); break;
      case 8: GemvR<8>(g, fi, fo); break;
      case 9: GemvR<9>(g, fi, fo); break;
      case 10: GemvR<10>(g, fi, fo); break;
      case 11: GemvR<11>(g, fi, fo); break;
      case 12: GemvR<12>(g, fi, fo); break;
      case 13: GemvR<13>(g, fi, fo); break;
      case 14: GemvR<14>(g, fi, fo); break;
      case 15: GemvR<15>(g, fi, fo); break;
      default: GemvR<16>(g, fi, fo); break;
    }
#endif
    if (out && !fo) LinOutKernel<<<(g.nout + 7) / 8, 256>>>(g.d_jobs, g.d_out, g.nout);
  }

  template <int R>
  void HcReadR(const Hc& hc, bool inject, int offset = 0, float* rows = nullptr) {
    // Clearing on final_hc invalidates overlap_logits_ for Prefill() and PrefillBatch() head paths too;
    // overlapped Forward() sets overlap_logits_ only after overlap_->Finish().
    if (&hc == &m_.final_hc) {
      overlap_logits_.Clear();
      head_screen_ws_.active = false;
    }
    // offset selects one row block of a prefill chunk (the final HC); rows, when set, holds that block's stacks
    // (a bulk chunk's rows stay in pf_H_).
    float* h = rows ? rows : H_ + (size_t)offset * kWide;
    float* dots = dots_ + (size_t)offset * hc.M * kStreams;
    float* ss = ss_ + offset * kStreams;
    float* x = x_ + (size_t)offset * kHidden;
    float* post = inject ? post_ + offset * kStreams : nullptr;
    if constexpr (R >= 4)
      HcRowsDotsShared<R, false, 2><<<dim3((hc.M + 15) / 16 + 1, kStreams), 256>>>(
          hc.fn, hc.M, h, dots, ss);
    else
      HcDotsKernel<R><<<((hc.M + 1) * kStreams + 7) / 8, 256>>>(hc.fn, hc.M, h, dots, ss);
    Mark("hc_dots");
    if constexpr (R >= 4)
      HcRowsMix<R, HcMixMode::Ordered><<<kHidden / 16, 256>>>(
          hc.up, hc.w1, dots, hc.M, ss, h, x, post);
    else
      HcMixKernel<R><<<kHidden / 16, 256>>>(hc.up, hc.w1, dots, hc.M, ss, h, x, post);
  }

  // Bulk consumers can use only the half copy because HC rounds x to fp16.
  // shape_rows: the row count that picks the bulk kernels (default R), so a row range of a chunk runs the
  // same kernels as the whole chunk.
  void HcRead(const Hc& hc, int R, bool inject, __half* xh = nullptr, bool half_only = false,
              const float* H = nullptr, int ldh = kWide, int shape_rows = 0, bool h_fp16 = false,
              bool is_hcm = false) {
    (void)is_hcm;
    if (&hc == &m_.final_hc) {
      overlap_logits_.Clear();
      head_screen_ws_.active = false;
      head_screen_plan_ = nullptr;
    }
    H = H ? H : H_;
    if (half_only && !xh) std::abort();
    const int S = shape_rows ? shape_rows : R;
    // Single-stream verify spans (R = 9..16) and packed verify passes keep the decode HC path below, not the bulk one.
    if (HcReadUsesBulkPrefill(in_prefill_, R, prefill_rows_)) {
      if (hc.M>kHcWsTiles*16) std::abort();
      // CRUCIBLE_PF_HC_FUSED selects the previous dots kernel (A/B tests).
      static const bool fused=NumericsOn("CRUCIBLE_PF_HC_FUSED");
      LaunchPrefillHcDots(fused,pf_split_,S,hc.fn,hc.fnf,hc.M,H,dots_,ss_,R,ldh,h_fp16);
      Mark("hc_dots");
      LaunchPrefillHcMidPack(hc_mix_hi_,dots_,hc.M,ss_,pf_thi_,pf_tlo_,inject ? post_ : nullptr,R);
      LaunchPrefillHcMix(hc_mix_hi_,hc.up,hc.upf,hc.w1,pf_thi_,pf_tlo_,ss_,H,half_only ? nullptr : x_,R,xh,ldh,h_fp16);
      return;
    }
    if (h_fp16 || H != H_ || ldh != kWide) std::abort();
    // Non-INT8 exact-F16 HC sites where fn and up passed 0-ULP F16->BF16 Huffman admission (non-exact mode only so
    // CRUCIBLE_EXACT=1 keeps Option A HcW2Launch reduction trees bit-exact).
    if (!NumericsExact() && !hc.q8.fn && !half_only && hc.fn_huff.Valid() && hc.up_huff.Valid() && R <= kPackedRows) {
      if (!hc_huff_inv_) {
        hc_huff_inv_ = Scratch<float>(static_cast<size_t>(kPackedRows) * kStreams);
        hc_huff_t_ = Scratch<float>(static_cast<size_t>(kPackedRows) * kRank);
        hc_huff_g_ = Scratch<float>(static_cast<size_t>(kPackedRows) * kWide);
      }
      LaunchHcHuffmanDots(hc.fn_huff, hc.M, H_, dots_, ss_, R);
      Mark("hc_dots");
      LaunchHcHuffmanMix(hc.up_huff, hc.w1, dots_, hc.M, ss_, H_, R, x_, inject ? post_ : nullptr, hc_huff_inv_,
                         hc_huff_t_, hc_huff_g_);
      return;
    }
    if (hc_wmma_) {
#ifdef QWEN4_MODEL_TARGET
      // R <= 16 decode/verify passes keep LaunchHcQ8Rows (exact R = 1 VALU arithmetic, 100% bit-exact for C1..C8).
      // Above 16 rows (packed verify R = 17..32), HcW2Launch (16-row int8 WMMA) avoids the RDNA 3.5 VALU ceiling.
      if (hc.q8.fn && (R <= kHcWRowsMax || NumericsExact())) {
        const int lookahead_blocks = lookahead_.ActiveBlocks();
        if (crucible::persistent_decode::PersistentHcQ8Eligible(
                use_pdecode_, R, true, lookahead_blocks, 40, overlap_active_)) {
          if (!pdecode_bar_) pdecode_bar_ = Zeros<uint32_t>(3);
          const int grid_wgs = crucible::persistent_decode::PersistentHcQ8GridWgs(lookahead_blocks, 40);
          const crucible::persistent_decode::PersistentGridBarrier bar{
              pdecode_bar_, pdecode_bar_ + 1, pdecode_bar_ + 2, static_cast<uint32_t>(grid_wgs)};
          qwen4::LaunchPersistentHcQ8Rows(hc.q8, hc.M, hc.w1, H_, R, x_, inject ? post_ : nullptr, hcw_, bar,
                                          pdecode_gen_);
          return;
        }
        // Regime-aware static-arena lookahead publishing (100% bit-exact):
        // - R == 1 (AR): publish fnq + upq on all HC sites so the lookahead helper prefetches both the
        //   next dense projection (gdn_proj/qsa_proj/head) and the next layer's hca across short 1-token MoE.
        // - R >= 2 (MTP/verify): publish fnq on hca + final_hc only, keeping lookahead quiet during hcm so it
        //   does not contend with multi-row routed MoE traffic immediately following BlockMoe's HC read.
        const bool pub_dots = (R == 1) || !is_hcm;
        const bool pub_mix = (R == 1);
        // HcQ8WmmaHiLo wins from R >= 7 on gfx1151 silicon (R=8: 1.12x, R=12: 1.73x, R=16: 2.01x);
        // R = 1..6 stays on LaunchHcQ8Rows (scalar VALU avoids WMMA tile waste and atomic Mid overhead).
        if (UseHcQ8WmmaHiLo(true, NumericsExact(), R)) {
          HcQ8WmmaHiLoLaunch(hc.M, hc.w1, H_, R, x_, inject ? post_ : nullptr, hcw_, hc.q8, pub_dots, pub_mix);
        } else {
          qwen4::LaunchHcQ8Rows(hc.q8, hc.M, hc.w1, H_, R, x_, inject ? post_ : nullptr, hcw_, nullptr, pub_dots,
                                pub_mix);
        }
        return;
      }
      if (hc.q8.fn && !NumericsExact() && R > kHcWRowsMax && R <= kPackedRows) {
        HcQ8Wmma32Launch(hc.M, hc.w1, H_, R, x_, inject ? post_ : nullptr, hcw_, hc.q8);
        return;
      }
#else
      if (hc.q8.fn && !NumericsExact() && hcw_.hi_only && R <= kPackedRows) {
        const bool pub_dots = (R == 1) || !is_hcm;
        const bool pub_mix = (R == 1);
        HcQ8Launch(hc.M, hc.w1, H_, R, x_, inject ? post_ : nullptr, hcw_, hc.q8, pub_dots, pub_mix);
        return;
      }
#endif
      // One arithmetic for every R: each row's x and post are bitwise equal
      // for any R and any row offset (Gates 2 and 3).
      for (int o = 0; o < R; o += kHcWRows)
        HcW2Launch(hc.fn, hc.fnf, hc.M, hc.up, hc.upf, hc.w1, H_ + (size_t)o * kWide, std::min(kHcWRows, R - o),
                  x_ + (size_t)o * kHidden, inject ? post_ + o * kStreams : nullptr, hcw_, ++hcw_epoch_, hc.q8);
      return;
    }
    for (int o=0; o<R; o+=8) {
      switch (std::min(8,R-o)) {
        case 1: HcReadR<1>(hc, inject,o); break;
        case 2: HcReadR<2>(hc, inject,o); break;
        case 3: HcReadR<3>(hc, inject,o); break;
        case 4: HcReadR<4>(hc, inject,o); break;
        case 5: HcReadR<5>(hc, inject,o); break;
        case 6: HcReadR<6>(hc, inject,o); break;
        case 7: HcReadR<7>(hc, inject,o); break;
        default: HcReadR<8>(hc, inject,o); break;
      }
    }
  }

  template <int R>
  void DenseR(const __half* W, int O, int I, const float* x, int ldx, float* y, int ldy) {
    if (I != kHidden) std::abort();
    // dense_rows.h shares each activation chunk through LDS. It wins from
    // R=4 (router 31.5 -> 20.8 us, R=8 81.4 -> 28.5 us); below that the
    // one-wave-per-output kernel is faster. Both are bitwise equal per row.
    if constexpr (R >= 4) LaunchDenseRows<R, 1>(W, O, x, ldx, y, ldy);
    else DenseGemvKernel<R><<<(O + 7) / 8, 256>>>(W, O, x, ldx, y, ldy);
  }

  // Supertile grids (bench/dense_next.hip, R8192, cold caches): router O=513 1,930 -> 826 us, a/b O=96
  // 1,150 -> 561 us, PLE kv O=12800 28.1 -> 17.1 ms. All dense kernels are bitwise equal.
  void LaunchDenseHalf(const __half* W, int O, const __half* x, float* y, int ldy, int R) {
    LaunchPrefillDenseHalf(W, O, x, y, ldy, R);
  }

  // x_in_xh: above 8 rows in bulk prefill, xh_ already holds the fp16 copy of x.
  void LaunchDense(const __half* W, int O, int I, const float* x, int ldx, float* y, int ldy,
                   int R, bool x_in_xh = false) {
    if (DenseUsesBulkPrefill(in_prefill_, R)) {
      if (I != kHidden || ldx != kHidden) std::abort();
      if (!x_in_xh) LaunchPrefillPack(x, xh_, nullptr, R * kHidden);
      // Measured (bench/prefill_dense.hip, us at R4096 / R1024): a/b O=96
      // tile 116 / 32, big 98 / 51; router O=513 big 557 / 113, fast 410 /
      // 104; PLE kv O=12800 big 8015 / 2144, fast 8066 / 2108. All are
      // bitwise equal.
      LaunchDenseHalf(W,O,xh_,y,ldy,R);
      return;
    }
#ifdef QWEN4_MODEL_TARGET
    if (R > kHcWRowsMax && R <= kPackedRows && I == kHidden) {
      LaunchDenseRowsDyn32(W, O, x, ldx, y, ldy, R);
      return;
    }
#endif
    if (VerifyDenseRows(R) < 0) std::abort();
    // Chunk R > 16 into <=16-row bit-exact passes (0 VGPR spill, 0 new DenseR instantiations).
    for (int r0 = 0; r0 < R; r0 += kHcWRowsMax) {
      const int n = std::min(kHcWRowsMax, R - r0);
      const float* xr = x + (size_t)r0 * ldx;
      float* yr = y + (size_t)r0 * ldy;
      switch (n) {
        case 1: DenseR<1>(W, O, I, xr, ldx, yr, ldy); break;
        case 2: DenseR<2>(W, O, I, xr, ldx, yr, ldy); break;
        case 3: DenseR<3>(W, O, I, xr, ldx, yr, ldy); break;
        case 4: DenseR<4>(W, O, I, xr, ldx, yr, ldy); break;
        case 5: DenseR<5>(W, O, I, xr, ldx, yr, ldy); break;
        case 6: DenseR<6>(W, O, I, xr, ldx, yr, ldy); break;
        case 7: DenseR<7>(W, O, I, xr, ldx, yr, ldy); break;
        case 8: DenseR<8>(W, O, I, xr, ldx, yr, ldy); break;
        case 9: DenseR<9>(W, O, I, xr, ldx, yr, ldy); break;
        case 10: DenseR<10>(W, O, I, xr, ldx, yr, ldy); break;
        case 11: DenseR<11>(W, O, I, xr, ldx, yr, ldy); break;
        case 12: DenseR<12>(W, O, I, xr, ldx, yr, ldy); break;
        case 13: DenseR<13>(W, O, I, xr, ldx, yr, ldy); break;
        case 14: DenseR<14>(W, O, I, xr, ldx, yr, ldy); break;
        case 15: DenseR<15>(W, O, I, xr, ldx, yr, ldy); break;
        default: DenseR<16>(W, O, I, xr, ldx, yr, ldy); break;
      }
    }
  }

  // With CRUCIBLE_PLE_HOST, every row upload starts the CPU gather of those
  // rows, so the reads overlap the embedding and layer 0 on the device.
  void PleRowsUploaded(const int64_t* host, int count) {
    if (!m_.ple.host) return;
    FinishPleGather();  // a forward that threw before Ple() or prior UMA step leaves one behind
    ple_host_rows_.assign(host, host + count);
    ple_gather_start_ = std::chrono::steady_clock::now();
    ple_host_count_ = count;
    uma_ple_active_ = false;
    // A launch above the pinned stage's rows is gathered in pieces by GatherPle.
    if (count > PleStageRows() * 16) return;
    if (uma_ple_ring_ && count > 0 && count <= kPackedRows * 16) {
      uint16_t* out = uma_ple_ring_->BeginSlot((size_t)count * m_.ple.RowWords(), &uma_ple_slot_, &uma_ple_seq_);
      m_.ple.host->Start(ple_host_rows_.data(), (size_t)count, reinterpret_cast<uint8_t*>(out),
                         uma_ple_ring_->ReadyHostPtr(uma_ple_slot_), uma_ple_seq_, uma_ple_ring_->ErrorHostPtr());
      uma_ple_active_ = true;
      uma_ple_needs_drain_ = true;
      return;
    }
    uint16_t* out = nullptr;
    WithPleStage([&](auto& stage) { out = stage.Begin((size_t)count * m_.ple.RowWords()); });
    m_.ple.host->Start(ple_host_rows_.data(), (size_t)count, reinterpret_cast<uint8_t*>(out));
  }

  void FinishPleGather() {
    if (!ple_host_count_ && !uma_ple_needs_drain_) return;
    try {
      m_.ple.host->Wait();
    } catch (const std::exception& error) {
      std::fprintf(stderr, "PLE host gather failed: %s\n", error.what());
      std::abort();
    }
    if (uma_ple_needs_drain_) {
      uma_ple_needs_drain_ = false;
      if (uma_ple_ring_) {
        const uint32_t err = uma_ple_ring_->ErrorFlag();
        if (err != 0u) {
          std::fprintf(stderr, "PLE UMA ring failed: error=0x%x\n", err);
          std::abort();
        }
      }
    }
  }

  // The packed rows in [R][16] order: the file bytes the resident path uploads.
  const uint16_t* GatherPle(int R) {
    if (ple_host_count_ != R * 16) {
      std::fprintf(stderr, "PLE host gather has no rows for this step\n");
      std::abort();
    }
    if (uma_ple_active_) {
      ple_host_count_ = 0;
      return uma_ple_ring_->EnqueueWaitAndGetDevicePtr(uma_ple_slot_, uma_ple_seq_, 0);
    }
    const auto waited = std::chrono::steady_clock::now();
    const size_t per_row = 16 * m_.ple.RowWords();
    const int stage_rows = PleStageRows();
    if (R <= stage_rows) {
      FinishPleGather();
      ple_host_count_ = 0;
      WithPleStage([&](auto& stage) { stage.Commit(ple_packed_, (size_t)R * per_row); });
    } else {
      // A launch above the stage rows (CRUCIBLE_PF_LAUNCH_ROWS) started no gather in PleRowsUploaded and fills
      // the stage once a piece. Each piece after the first waits for the previous piece's copy, which runs
      // after layer 0 on the stream, so the device idles while the host gathers the next piece.
      ple_host_count_ = 0;
      for (int o = 0; o < R; o += stage_rows) {
        const int n = std::min(stage_rows, R - o);
        WithPleStage([&](auto& stage) {
          stage.FillTo(ple_packed_ + (size_t)o * per_row, (size_t)n * per_row, [&](uint16_t* out) {
            m_.ple.host->Gather(ple_host_rows_.data() + (size_t)o * 16, (size_t)n * 16, reinterpret_cast<uint8_t*>(out));
          });
        });
      }
    }
    if (ple_trace_) {
      auto& st = m_.ple.host->stats();
      const auto now = std::chrono::steady_clock::now();
      std::fprintf(stderr, "ple host gather: %d rows, %.3f ms since start, %.3f ms waited (sum hint %.3f ms, "
                   "copy %.3f ms, fresh pages %llu, fetch %d, major faults %llu)\n", R,
                   std::chrono::duration<double, std::milli>(now - ple_gather_start_).count(),
                   std::chrono::duration<double, std::milli>(now - waited).count(),
                   st.hint_ns.exchange(0) / 1e6, st.copy_ns.exchange(0) / 1e6,
                   (unsigned long long)st.fresh_pages.exchange(0), m_.ple.host->Fetch(),
                   (unsigned long long)st.major_faults.exchange(0));
    }
    return ple_packed_;
  }

  // The stages have the same interface; one exists (CRUCIBLE_PLE_BF16 or the row width picks it).
  template <class F>
  void WithPleStage(F&& f) {
    if (ple_stage16_) f(*ple_stage16_);
    else if (ple_stage8_) f(*ple_stage8_);
    else f(*ple_stage_);
  }

  template <int K>
  void LaunchPleGather(int R) {
    if (m_.ple.host)
      PleGatherKernel<K, true><<<dim3(kPleHeads, R), kPleRowDim>>>(GatherPle(R), rows_, m_.ple.head_bias, eple_);
    else
      PleGatherKernel<K><<<dim3(kPleHeads, R), kPleRowDim>>>(m_.ple.table, rows_, m_.ple.head_bias, eple_);
  }

  void Ple(int R, int pos0, float* H = nullptr, int ldh = kWide, bool h_fp16 = false) {
    H = H ? H : H_;
#ifdef QWEN4_MODEL_TARGET
    if (m_.ple.is_fp8) {
      if (m_.ple.host)
        qwen4::PleFp8GatherKernel<true><<<dim3(kPleHeads, R), kPleRowDim>>>(
            reinterpret_cast<const uint8_t*>(GatherPle(R)), rows_, m_.ple.fp8_scale, eple_);
      else
        qwen4::PleFp8GatherKernel<false><<<dim3(kPleHeads, R), kPleRowDim>>>(
            m_.ple.fp8_table, rows_, m_.ple.fp8_scale, eple_);
    } else if (m_.ple.bf16 && !m_.ple.host) {
      qwen4::PleBf16ResidentGatherKernel<<<dim3(kPleHeads, R), kPleRowDim>>>(m_.ple.bf16_table, rows_, eple_);
    } else
#endif
    if (m_.ple.bf16) PleBf16GatherKernel<<<dim3(kPleHeads, R), kPleRowDim>>>(GatherPle(R), eple_);
    else if (m_.ple.K == 4) LaunchPleGather<4>(R);
    else if (m_.ple.K == 5) LaunchPleGather<5>(R);
    else if (m_.ple.K == 8) LaunchPleGather<8>(R);
    else LaunchPleGather<6>(R);
    if (uma_ple_active_) {
      uma_ple_ring_->RecordConsumed(uma_ple_slot_, 0);
      uma_ple_active_ = false;
    }
    LaunchDense(m_.ple.kv, kPleKvWidth, kHidden, eple_, kHidden, kv_, kPleKvWidth, R);
    if (VerificationSpansActive()) VerificationPle(H,ldh);
    else
    if (batch_streams_.empty()) {
      PleArgs a{kv_, m_.ple.nk1, m_.ple.nq1, m_.ple.nc1, m_.ple.conv, sequence_->ple_ring, H, pos0, R, ldh};
      if (PleUsesBulkPrefill(in_prefill_, R, prefill_rows_)) LaunchPrefillPle(a, pf_plenv_, pf_plegate_, h_fp16);
      else if (PleUsesSpanSide(in_prefill_, 0, R)) {
        if (h_fp16 || H != H_ || ldh != kWide) std::abort();
        if (!ple_side_) ple_side_ = Zeros<float>(size_t(kPleSideRows) * kWide);
        PleMixSpanKernel<<<kStreams, 512>>>(a, ple_side_);
        side_ = {ActiveStream(), pos0, R};
      } else {
        if (h_fp16) std::abort();
        PleMixKernel<<<kStreams, 512>>>(a);
      }
    } else {
      if (h_fp16 || H != H_ || ldh != kWide) std::abort();
      for (int r = 0; r < R; ++r) {
        SequenceState& s = *sequences_[batch_streams_[r]];
        PleArgs a{kv_ + (size_t)r * kPleKvWidth, m_.ple.nk1, m_.ple.nq1, m_.ple.nc1, m_.ple.conv,
                  s.ple_ring, H_ + (size_t)r * kWide, (int)s.hist.size() - 1, 1};
        PleMixKernel<<<kStreams, 512>>>(a);
      }
    }
  }

  // Image token rows take the encoder output instead of the pad embedding (HF masked_scatter).
  static void OverlayImages(const SequenceState& state, int pos0, int R, float* H, int ldh, bool h_fp16 = false) {
    for (const auto& span : state.image_spans) {
      const int begin = std::max(pos0, span.offset), end = std::min(pos0 + R, span.offset + span.count);
      if (begin >= end) continue;
      if (h_fp16) {
        vision::OverlayFp16Kernel<<<dim3(kHidden / 256, end - begin), 256>>>(
            span.embeds + size_t(begin - span.offset) * kHidden,
            reinterpret_cast<uint16_t*>(H) + size_t(begin - pos0) * ldh, ldh);
      } else {
        vision::OverlayKernel<<<dim3(kHidden / 256, end - begin), 256>>>(
            span.embeds + size_t(begin - span.offset) * kHidden, H + size_t(begin - pos0) * ldh, ldh);
      }
    }
  }

  QsaArgs QArgs(const Qsa& w, const QsaCache& c, __half* xh_o, int R, int pos0, const SequenceState& state) {
    // A row never runs above its mode's positions: plain stays within the native 262,144 (yarn-interface.md). The
    // entry of each forward checks this before any kernel (CheckRopeRows); this is the last line of defense.
    CheckRopeRows(size_t(pos0), R, state.rope_mode);
    QsaArgs a{};
    a.mrope = state.Mrope();
    a.rope = rope_tables_ + kRopeTableFloats * static_cast<int>(state.rope_mode);
    a.q = q_;
    a.k = k_;
    a.v = v_;
    a.idx = idx_;
    a.q_norm1 = w.q_norm1;
    a.k_norm1 = w.k_norm1;
    a.iq_norm1 = w.iq_norm1;
    a.ik_norm1 = w.ik_norm1;
    a.c = c;
    a.scores = scores_;
    a.sstride = scores_stride_;
    a.sel = sel_;
    a.nsel = nsel_;
    a.suh_o = w.o.suh;
    a.xh_o = xh_o;
    a.pos0 = pos0;
    a.R = R;
    return a;
  }

  // Bulk prefill keeps its larger temporary alive through its blocking result.
  std::vector<int64_t> PleRows(int pos0, int R) {
    std::vector<int64_t> rows((size_t)R * 16);
    PleRows(pos0, R, rows.data());
    return rows;
  }

  // Hashed n-gram rows. Only <|endoftext|> (248044) cuts history; the
  // current token never erases its own context.
  void PleRows(int pos0, int R, int64_t* rows) { PleRowsOf(sequence_->hist.data(), pos0, R, rows); }

  // hist holds the tokens at positions 0 .. pos0 + R - 1.
  void PleRowsOf(const int* hist, int pos0, int R, int64_t* rows) const {
    const struct Ple& p = m_.ple;
    for (int r = 0; r < R; ++r) {
      const int t = pos0 + r;
      int e = -1;
      for (int i = t - 1; i >= 0 && i >= t - 2; --i)
        if (hist[i] == kEos) {
          e = i;
          break;
        }
      auto tok = [&](int k) -> uint64_t {
        const int s = t - k;
        return (s < 0 || s <= e) ? (uint64_t)kEos : (uint64_t)hist[s];
      };
      const uint64_t h2 = (tok(0) * (uint64_t)p.mult[0]) ^ (tok(1) * (uint64_t)p.mult[1]);
      const uint64_t h3 = h2 ^ (tok(2) * (uint64_t)p.mult[2]);
      for (int h = 0; h < 16; ++h)
        rows[r * 16 + h] = (int64_t)((h < 8 ? h2 : h3) % (uint64_t)p.vocab[h]) + p.offset[h];
    }
  }

  // R rows of stride ldh as one tight device block: H itself, or a copy in the debug staging buffer.
  const float* TightRows(const float* H, int ldh, int R, bool h_fp16 = false) {
    if (ldh == kWide && !h_fp16) return H;
    const size_t floats = (size_t)R * kWide;
    if (dump_pack_floats_ < floats) {
      if (dump_pack_) HIP_OK(hipFree(dump_pack_));
      HIP_OK(hipMalloc(&dump_pack_, floats * sizeof(float)));
      dump_pack_floats_ = floats;
    }
    if (h_fp16) {
      Fp16RowsToFp32Kernel<<<dim3(kWide / 1024, R), 256>>>(
          reinterpret_cast<const uint16_t*>(H), ldh, dump_pack_, kWide, R);
      return dump_pack_;
    }
    HIP_OK(hipMemcpy2D(dump_pack_,kWide*sizeof(float),H,ldh*sizeof(float),
                       kWide*sizeof(float),R,hipMemcpyDeviceToDevice));
    return dump_pack_;
  }

  void Dump(const std::string& dir, int idx, int R, const float* H = nullptr, int ldh = kWide, bool h_fp16 = false) {
#if CRUCIBLE_DEBUG_NONFINITE & 13
    DebugAfterLayer(idx, R, const_cast<float*>(H ? H : H_), ldh);
#endif
    if (dir.empty()) return;
    H = H ? H : H_;
    std::vector<float> h((size_t)R * kWide);
    // A strided copy to pageable memory is a GPU blit that writes the host
    // pages directly; with HSA_USE_SVM=0 (runtime_memory_policy.h) it faults.
    // Pack on the device first, then copy one contiguous block to the host.
    // Decode dumps every layer on every step, so the staging buffer persists.
    HIP_OK(hipMemcpy(h.data(), TightRows(H, ldh, R, h_fp16), h.size() * sizeof(float), hipMemcpyDeviceToHost));
    char name[64];
    std::snprintf(name, sizeof(name), "/h_%02d.f32", idx);
    if (batch_streams_.empty()) AppendDump(dir + name, h.data(), h.size());
    else for (int r = 0; r < R; ++r)
      AppendDump(dir + "/stream_" + std::to_string(batch_streams_[r]) + name,
                 h.data() + (size_t)r * kWide, kWide);
  }

  void Mark(const char* name) {
#ifdef CRUCIBLE_QSA_TRACE
    StageTrace(name);
#endif
    if (!prof_) return;
    hipEvent_t e;
    HIP_OK(hipEventCreate(&e));
    HIP_OK(hipEventRecord(e, 0));
    marks_.push_back({e, profile_scope_ + name});
  }
  void Collect() {
    if (!prof_ || marks_.empty()) return;
    HIP_OK(hipEventSynchronize(marks_.back().first));
    for (size_t i = 1; i < marks_.size(); ++i) {
      float ms;
      HIP_OK(hipEventElapsedTime(&ms, marks_[i - 1].first, marks_[i].first));
      ptime_[marks_[i].second] += ms;
    }
    for (auto& m : marks_) HIP_OK(hipEventDestroy(m.first));
    marks_.clear();
  }

  // CRUCIBLE_ROUTE_DUMP=FILE (analysis only; it synchronizes): appends one record per trunk MoE call:
  // int32 layer, int32 R, then R x kTopK int32 expert IDs.
  FILE* route_dump_ = crucible::SwitchText("CRUCIBLE_ROUTE_DUMP") ? std::fopen(crucible::SwitchText("CRUCIBLE_ROUTE_DUMP"), "ab") : nullptr;
  void DumpRoutes(int li, int R) {
    std::vector<int> ids(size_t(R) * moe_top_k_);
    HIP_OK(hipMemcpy(ids.data(), sel_moe_, ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    const int head[2] = {li, R};
    std::fwrite(head, sizeof(int), 2, route_dump_);
    std::fwrite(ids.data(), sizeof(int), ids.size(), route_dump_);
    std::fflush(route_dump_);
  }
  bool MoeOverrideActive() const { return moe_top_k_ != kTopK; }
  MoeRoutingConfig moe_routing_{kTopK, kTopK, false};
  bool phase_routing_ = false;
  int moe_capacity_ = kTopK;
  std::map<std::tuple<size_t, int, int, int>, GemvItem*> expert_items_;
  int moe_top_k_ = kTopK;
  int moe_slots_ = kSlots;
  bool moe_alpha_norm_ = false;
  LookaheadRunner lookahead_;
  unsigned long long *ecount_ = nullptr, *ecbuf_ = nullptr;
  int *mapj_ = nullptr, *rowl_ = nullptr;
  unsigned* moe_done_ = nullptr;
  unsigned* moe_sg_ctl_ = nullptr;  // MoeSgKernel control words (CRUCIBLE_MOE_B128=3 and 12; zero between launches)
  unsigned* moe_sync_ = nullptr;  // MoeStageKernel's counters (zero between its launches)
  unsigned* qsa_sync_ = nullptr;  // QsaAttnTailKernel's counters (zero between its launches)
  std::unique_ptr<AsyncHead> overlap_;
  std::unique_ptr<BlockDraftHead> block_head_;
  bool draft_last_only_ = true;
  int* draft_blocks_ = nullptr;
  // CRUCIBLE_DRAFT_HEAD (draft_quant_host.h): 0 the EXL3 block head; 4 or 2 the low-bit copy with rescoring.
  static int DraftHeadBits() {
    const int bits = ResolveDraftHeadBits(crucible::SwitchText("CRUCIBLE_DRAFT_HEAD"));
    if (bits < 0) {
      crucible::SwitchFatal("CRUCIBLE_DRAFT_HEAD must be exl3, q4 or q2");
    }
    return bits;
  }
  [[maybe_unused]] const int draft_q_bits_ = DraftHeadBits();
  // CRUCIBLE_DRAFT_CHAIN (draft_chain_switch.h): proposer-only changes to the MTP draft calls.
  static DraftChain DraftChainFromEnv() {
    DraftChain d;
    if (!ResolveDraftChain(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), d)) {
      crucible::SwitchFatal("CRUCIBLE_DRAFT_CHAIN must be a comma list of hc8, lead and stop=01..99");
    }
    return d;
  }
  const DraftChain draft_chain_ = DraftChainFromEnv();
  std::unique_ptr<DraftQuantHead> draft_q_;
  Lin draft_head_;
  __half* draft_dense_ = nullptr;
  int draft_size_ = 0;
  Group draft_group_;
  DraftChoice* choice_ = nullptr;
  DraftChoice* choice_lead_ = nullptr;  // CRUCIBLE_DRAFT_CHAIN lead only (pinned)
  hipEvent_t lead_ready_{};
  mutable crucible::runtime::PassWait<crucible::runtime::StreamEvent> pass_wait_;
  uint64_t lead_epoch_ = 0;
  float draft_margin_ = INFINITY;
  std::string profile_scope_;
  std::string PrefillWidthIssue() const;
  std::string PrefillWideGroupIssue() const;
  static std::vector<int> MoeLayerWidths(const Layer& L);
  int ChoosePrefillRows(int requested);
  void InitPrefill();
  const PrefillPlans& PrefillPlansFor(int R, bool h_fp16);
  void FreePrefillPlans(bool oldest_only);
  void PrefillBlock(int li, const Layer& L, const PrefillLayer& P, int R, int pos0, bool cache_only = false,
                    int first = 0);
  void PrefillMoeHalf(int li, const Layer& L, const PrefillLayer& P, int R, int first, bool half_x);
  void PleBatch(const std::vector<PrefillSpan>& spans, const std::vector<int>& offsets, const std::vector<int>& pos0s,
                int R, float* H, int ldh);
  void PrefillBlockBatch(int li, const Layer& L, const PrefillLayer& P, const std::vector<PrefillSpan>& spans,
                         const std::vector<int>& offsets, const std::vector<int>& pos0s, int R, bool all_ablated);
  bool PrefillPrunes(int R, bool predict, int keep, const std::string& dump) const;
  int PrefillFirstRow(int R, bool predict, int keep, const std::string& dump) const;
  void CheckChunk(int pos0, int R, bool predict);
  void BeginPrefillJoin(int R, int pos0);
  void PrefillCutAfter(int end, std::initializer_list<const void*> sources);
  void PrefillCutPle(int pos0);
  const void* PrefillCutPool(int li, int pos0) const;
  const MtpPrefillPlan* MtpPrefillPlanFor(int R);
  // Bulk MTP plans by row count (a full chunk and the last partial chunk); null: the 8-row path for that count.
  std::map<int, std::unique_ptr<MtpPrefillPlan>> mtp_prefill_plans_;
  InterleaveCheck interleave_check_;

  std::unique_ptr<PinnedInputBuffer<int, kMaxPrefillLaunchRows>> pf_host_tokens_;
  std::unique_ptr<PinnedInputBuffer<int64_t, kMaxPrefillLaunchRows * 16>> pf_host_rows_;
  PinnedInputBuffer<int, kPackedRows> host_tokens_;
  PinnedInputBuffer<int64_t, kPackedRows * 16> host_rows_;
  PinnedBuffer<int, kPackedRows> host_ids_;
  bool prof_ = false, warming_ = false;
  std::vector<DeviceSpan> buffers_;
  std::vector<std::pair<hipEvent_t, std::string>> marks_;
  std::map<std::string, double> ptime_;
  Model m_;
  // Fixed pre-allocated pass banks owned by Engine when CRUCIBLE_LOOP_ADAPTER sets banks=N.
  struct LoopPassBankStorage {
    struct GdnBuffers {
      float* state = nullptr;
      float* hist = nullptr;
      float* pend = nullptr;
    };
    int bank_ctx = 0;
    std::vector<QsaCache> qsa;
    std::vector<GdnBuffers> gdn;
    LoopPassBankStorage() = default;
    LoopPassBankStorage(const LoopPassBankStorage&) = delete;
    LoopPassBankStorage& operator=(const LoopPassBankStorage&) = delete;
    LoopPassBankStorage(LoopPassBankStorage&& other) noexcept
        : bank_ctx(other.bank_ctx), qsa(std::move(other.qsa)), gdn(std::move(other.gdn)) {
      other.qsa.clear();
      other.gdn.clear();
    }
    LoopPassBankStorage& operator=(LoopPassBankStorage&& other) noexcept {
      if (this != &other) {
        Free();
        bank_ctx = other.bank_ctx;
        qsa = std::move(other.qsa);
        gdn = std::move(other.gdn);
        other.qsa.clear();
        other.gdn.clear();
      }
      return *this;
    }
    ~LoopPassBankStorage() { Free(); }
    void Free() {
      for (const auto& c : qsa)
        for (void* p : {(void*)c.k, (void*)c.v, (void*)c.ik_raw, (void*)c.ik_pool})
          if (p) HIP_OK_CLEANUP(hipFree(p));
      for (const auto& g : gdn)
        for (void* p : {(void*)g.state, (void*)g.hist, (void*)g.pend})
          if (p) HIP_OK_CLEANUP(hipFree(p));
      qsa.clear();
      gdn.clear();
    }
    std::vector<DeviceSpan> Spans() const {
      std::vector<DeviceSpan> spans;
      for (const auto& c : qsa) {
        const auto kv_desc = KvqLayoutDesc(c.kv_layout);
        spans.push_back({c.k, size_t(bank_ctx) * kv_desc.k_pos_bytes});
        spans.push_back({c.v, size_t(bank_ctx) * kv_desc.v_pos_bytes});
        spans.push_back({c.ik_raw, size_t(c.raw_slots ? c.raw_slots : bank_ctx) * 128 * sizeof(float)});
        spans.push_back({c.ik_pool, QsaPoolBytes(bank_ctx, c.pool_bf16)});
      }
      const size_t pend_bytes = SequenceState::PendBytes();
      for (const auto& g : gdn) {
        spans.push_back({g.state, kGdnStateBytes});
        spans.push_back({g.hist, kGdnHistBytes});
        spans.push_back({g.pend, pend_bytes});
      }
      return spans;
    }
  };
  std::vector<LoopPassBankStorage> loop_banks_;
  std::vector<std::unique_ptr<SequenceState>> sequences_;
  SequenceState* sequence_ = nullptr;
  bool paged_kv_ = false;
  std::unique_ptr<QsaUnifiedKvSlab> paged_kv_slab_;
  std::unique_ptr<QsaUnifiedKvController> paged_kv_ctrl_;
  std::unique_ptr<VisionEncoder> vision_;
  bool compact_state_ = false;
  RopeSetting rope_;               // CRUCIBLE_ROPE_MODE
  float* rope_tables_ = nullptr;   // kRopeModes tables of kRopeTableFloats (FillRopeTables)
  std::vector<int> batch_streams_;
  int ctx_, mtp_rows_, prefill_rows_, pf_launch_rows_ = 0;
  int pf_join_rows_ = 0, pf_room_rows_ = 0;  // x4-tail: join rows, and launch rows plus join rows
  // x4-tail: the spec of the next Prefill call, and the cut of the running call with its copies done.
  crucible::PrefillJoinSpec pf_join_{}, pf_cut_{};
  bool pf_join_set_ = false;
  std::vector<char> pf_cut_done_;
  size_t xh_capacity_, partial_capacity_, partial_plan_floats_ = 0;  // floats; the plan size is the old partial size
  // Budget: 1 GiB and 16 entries, or one oversized custom plan. Keyed by {rows, h_fp16} so
  // --ablate-mode request keeps FP16 residual plans for stock prompts and FP32 plans for ablated prompts.
  std::map<std::pair<int, bool>, std::pair<uint64_t, std::unique_ptr<PrefillPlans>>> prefill_plans_;
  size_t prefill_plan_bytes_ = 0;
  float* dump_pack_ = nullptr;  // --dump staging for strided bulk H; debug only, never freed
  size_t dump_pack_floats_ = 0;
  uint64_t plan_tick_ = 0;
  std::string prefill_path_;
  prefill::GdnPrefill pf_gdn_{};
  // The fused GDN scan and gate: 192 progress counters and the tag of the last launch.
  unsigned long long* pf_gdn_prog_=nullptr;
  unsigned pf_gdn_gen_=0;
  PrefillMoe pf_moe_{};
  size_t pf_moe_slots_ = 0;
  size_t pf_moe_plain_slots_ = 0;
  bool pf_moe_all_tile_ = false;
  Group pf_head_;
  float *pf_ab_, *pf_y_, *pf_context_;
  __half *pf_qhi_, *pf_qlo_, *pf_thi_, *pf_tlo_;
  PrefillTiles pf_tiles_;
  bool pf_gdn_micro_ = false;
  // Last-layer row pruning (idea from Gufo, gufo-org/gufo, MIT). CRUCIBLE_PF_PRUNE=0 turns it off.
  bool pf_prune_ = true;
  // CRUCIBLE_PF_EXACT_SPLIT: keep the low halves of the HC dots and QSA
  // operands and fp32 pd (the bitwise pre-numerics path).
  bool pf_split_ = false;
  bool pf_exact_resume_ = false;
  prefill::QsaUnion pf_qsa_union_{};
  float* pf_qsa_select_ = nullptr;
  float* pf_prompt_stacks_ = nullptr;
  __half* pf_xpack_ = nullptr;
  __half* pf_wcopy_ = nullptr;  // half path decode copy, pf_wcopy_cap_ halves (AllocateStageArena)
  size_t pf_wcopy_cap_ = 0;
  __half* pf_x_ = nullptr;
  // Keep public H() tight for decode, MTP, batching and retained-prefix readers.
  float* pf_H_ = nullptr;
  int pf_hstride_ = kWide;
  bool pf_pad_h_ = false;      // pf_H_ exists (CRUCIBLE_PF_PAD_H), so H_ holds only kPackedRows rows
  bool pf_h_fp16_ = false;     // !NumericsExact(): store stock bulk prefill pf_H_ as FP16 uint16_t inside pf_H_ storage
  bool pf_pass_h_fp16_ = false;
  // RAII guard separating bulk prefill passes from single-stream/packed decode passes (R = 9..16),
  // safe across interleaved decode calls inside Prefill.
  struct InPrefillScope {
    bool& flag;
    bool* h_fp16 = nullptr;
    bool prev_flag;
    bool prev_h_fp16 = false;
    InPrefillScope(bool& f, bool v) : flag(f), prev_flag(f) { flag = v; }
    InPrefillScope(bool& f, bool v, bool& h, bool hv)
        : flag(f), h_fp16(&h), prev_flag(f), prev_h_fp16(h) {
      flag = v;
      h = hv;
    }
    ~InPrefillScope() {
      flag = prev_flag;
      if (h_fp16) *h_fp16 = prev_h_fp16;
    }
  };
  bool in_prefill_ = false;
  int last_prefill_rows_ = 0;  // rows of the last Prefill call, for CopyPrefillStacks
  bool last_prefill_h_fp16_ = false;
  float* PrefillH(int R) const { return R > kMaxRows && pf_H_ ? pf_H_ : H_; }
  int PrefillHStride(int R) const { return R > kMaxRows && pf_H_ ? pf_hstride_ : kWide; }
  bool CanUseFp16PrefillH(int R, bool pass_ablated) const;
  bool AblateFp16Sites() const;
  bool UseFp16PrefillH(int R) const {
    return pf_pass_h_fp16_ && R > kMaxRows && pf_H_ != nullptr && pf_tiles_.Out(R).rm <= 8;
  }
  float* PrefillHAt(int shape_rows, int row_offset) const {
    if (UseFp16PrefillH(shape_rows))
      return reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(pf_H_) + (size_t)row_offset * pf_hstride_);
    return PrefillH(shape_rows) + (size_t)row_offset * PrefillHStride(shape_rows);
  }
  uint16_t* PrefillHFp16(int shape_rows, int row_offset = 0) const {
    (void)shape_rows;
    return reinterpret_cast<uint16_t*>(pf_H_) + (size_t)row_offset * pf_hstride_;
  }
  __half* pf_plenv_ = nullptr;
  float* pf_plegate_ = nullptr;
  std::map<int, std::unique_ptr<Plans>> plans_;
  std::map<int, std::array<BalancedItems, 2>> pgdn_items_;
  uint32_t *pgdn_bar_ = nullptr, *pgdn_error_ = nullptr;
  uint32_t* pdecode_bar_ = nullptr;
  uint32_t pdecode_gen_ = 0;
  bool overlap_active_ = false;
  crucible::OverlapLogitsState overlap_logits_;
  DeepConfReadout* confidence_ = nullptr;
  DeepConfReadout* const configured_confidence_ = confidence_;
  std::unique_ptr<crucible::HeadScreenWeights> head_screen_;
  mutable crucible::HeadScreenWorkspace head_screen_ws_;
  mutable const Plans* head_screen_plan_ = nullptr;
  crucible::HeadScreenHint head_screen_hint_ = crucible::HeadScreenHint::kTopK;
  crucible::LookupTokenClasses token_classes_;
  // The persistent R=1 path has the VALU HC arithmetic, so it is a numerics switch.
  bool use_pgdn_ = NumericsOn("CRUCIBLE_PERSISTENT_GDN");
  // Opt-in persistent 32-WG Qwen4 R=1 int8 HC fusion (CRUCIBLE_PERSISTENT_DECODE=1, bitwise equal).
  const bool use_pdecode_ = [] {
    try {
      return crucible::PersistentDecodeSwitchOn();
    } catch (const std::invalid_argument& e) {
      crucible::SwitchFatal(e.what());
    }
  }();
  // The R=1 ring keeps strided chain ranges: balanced ranges put concurrent
  // blocks on distant front chunks and cost 12.7 points of DRAM rate (dense
  // R=1, fwd v3); an earlier change deleted them.
  int max_pass_rows_ = 0;  // MaxPassRows, once known
  int mtp_max_rows_ = 0;   // MtpMaxRows, once known
  // The R=1 ring reads front order at 84% of DRAM against 73% for LinGemv, but
  // engine order at 72% (fwd v3). CRUCIBLE_DECODE_RING=0 or 1 forces it.
  enum RingMode { kRingOff, kRingOn, kRingFront };
  // CRUCIBLE_MOE_B128 (moe_b128_switch.h): 12 (default) the grid-capped stream-grid kernel that holds the lookahead
  // helper (moe-r35b, MoeSgModeShape) and 3 the stream-grid kernel of t28 (moe_sg.h), both for passes of 2..16 rows
  // (R = 1 keeps MoeStageKernel); 0 MoeFusedKernel (rollback), 1 the B64 body, 2 the Q4 body (moe_b128.h).
  const int moe_b128_ = [] {
    const int v = ResolveMoeB128(crucible::SwitchText("CRUCIBLE_MOE_B128"));
    if (v < 0) {
      crucible::SwitchFatal("CRUCIBLE_MOE_B128 must be 0, 1, 2, 3, 12 or 13");
    }
    return v;
  }();
  // CRUCIBLE_GDN_VERIFY (gdn_verify_switch.h): resolved here so a bad value stops the engine at start, not at the first
  // GDN launch. The launch paths read the same value through GdnVerifyOn.
  [[maybe_unused]] const int gdn_verify_ = GdnVerifyMinRows();
  // CRUCIBLE_GDN_STATE_BF16 (layers/gdn_state_bf16.h): BF16 recurrent state storage (100% FP32 arithmetic;
  // default on for Qwen4 in numerics B, opt-in on Flash-Next, off under CRUCIBLE_EXACT=1).
  const bool gdn_state_bf16_ = [this] {
    const bool on = GdnStateBf16On(use_pgdn_);
    if (on && use_pgdn_) {
      crucible::SwitchFatal("CRUCIBLE_GDN_STATE_BF16=1 needs CRUCIBLE_PERSISTENT_GDN=0");
    }
    return on;
  }();
  // CRUCIBLE_QSA_POOL_BF16 (layers/cache_storage.h): resolved after Loader(dir).Load(m_, streaming) sets
  // m_.native_fp8_bf16. Auto enables BF16 ik_pool on EXL3 checkpoints while keeping FP32 on FP8 checkpoints.
  bool qsa_pool_bf16_ = false;
  int qsa_kv_layout_ = kQsaKvLayoutFp16;
  // CRUCIBLE_SPEC_SPAN (runtime/spec_span.h): rows of one single-session verify span.
  const int span_rows_ = SpecSpanRows();
  RingMode ring_mode_ = [] {
    const char* v = crucible::SwitchText("CRUCIBLE_DECODE_RING");
    if (v && std::string(v) == "0") return kRingOff;
    if (v && std::string(v) == "1") return kRingOn;
    return kRingFront;
  }();
  static constexpr int kRingBlocks = 80;
  float *mE_, *mN_, *mhp_, *mep_;
  // The WMMA HC read (hc_wmma.h) serves decode, verify, the MTP last row and
  // chunked prefill with one arithmetic for every R. Bulk prefill (R > 8)
  // keeps its own kernels. CRUCIBLE_HC_WMMA=0 selects the VALU kernels; 2 (the
  // default; option A gives 1) also loads int8 HC weights (hc_int8.h; the
  // loader reads it, and the WMMA read takes the int8 blocks).
  const bool hc_wmma_ = NumericsDefaultInt("CRUCIBLE_HC_WMMA", 2, 1, 0, 2) != 0;
  // CRUCIBLE_HC_MIX_HI (hc_mix_hi.h, default on with the WMMA read): bulk prefill and the WMMA read mix with the fp16
  // high half of t only. Set first in the constructor (a bad value stops the start with exit 2).
  bool hc_mix_hi_ = false;
  HcWScratch hcw_{};
  unsigned hcw_epoch_ = 0;
#ifdef QWEN4_MODEL_TARGET
  GdnSplitScratch gdn_split_{};
#endif
  float *H_, *x_, *dots_, *ss_, *post_, *qkv_, *z_, *q_, *k_, *v_, *idx_, *rlog_, *wts_;
  // CRUCIBLE_ABLATE: per layer [a; b] (or Rank-2 [a0; b0; a1; b1]) on the device, or null; y scratch [rows][kHidden].
  std::array<const float*, kLayers> abl_attn_{}, abl_mlp_{};
  std::array<int, kLayers> abl_attn_rank_{}, abl_mlp_rank_{}, abl_moe_routed_rank_{}, abl_moe_shexp_rank_{};
  // Format crucible.ablate.2 / .3: abl_attn_[l] holds abl_attn_in; abl_mlp_[l] holds
  // abl_routed and abl_shexp. abl_ys_ is the shared expert output that they read.
  std::array<bool, kLayers> abl_attn_in_{}, abl_moe_ext_{}, abl_moe_shexp_{};
  float* abl_ys_ = nullptr;
  float* abl_y_ = nullptr;
  int abl_rows_ = 0;
  // CRUCIBLE_ABLATE_MODE=request: the mode of each stream's request, and the rows of the current pass.
  bool abl_request_ = false;
  bool abl_fp16_ = false;  // ablated bulk prefill passes keep the fp16 residual stream (InitPrefill)
  std::vector<uint8_t> stream_ablate_;
  AblPassRows abl_now_;
  std::vector<AddonSet> stream_addons_;

  // CRUCIBLE_LOOP_ADAPTER: recurrent-depth adapter (loop_adapter.h, loop_adapter_device.h, loop_request.h).
  struct LoopPassScope {
    int& active;
    int& pass;
    int prev_active;
    int prev_pass;
    LoopPassScope(int& a, int& p, int next_active) : active(a), pass(p), prev_active(a), prev_pass(p) {
      active = next_active;
      pass = 0;
    }
    ~LoopPassScope() {
      active = prev_active;
      pass = prev_pass;
    }
  };
  bool loop_loaded_ = false;
  bool loop_request_ = false;
  bool loop_exact_ = false;
  LoopAdapterConfig loop_cfg_{};
  std::vector<std::pair<int, bool>> loop_extra_layers_;
  int loop_extra_gdn_ = 0;
  int loop_extra_qsa_ = 0;
  int loop_pool_banks_ = 0;
  int loop_ctx_ = 0;
  LoopDevWorkspaceEntry loop_we_{};
  std::vector<LoopDevMixer> loop_mixers_;
  std::vector<LoopDevLora> loop_core_loras_;
  std::vector<LoopDevLora> loop_coda_loras_;
  std::vector<uint8_t> stream_loop_;
  int loop_active_passes_ = 0;
  int loop_pass_ = 0;
  bool loop_ab_delta_active_ = false;
  float *loop_anchor_ = nullptr, *loop_mprev_ = nullptr, *loop_mref_ = nullptr;
  float *loop_ws_ns_ = nullptr, *loop_ws_na_ = nullptr, *loop_ws_rms_ = nullptr;
  float *loop_tmp_ = nullptr, *loop_ab_delta_ = nullptr;
  float *loop_sh_x_ = nullptr, *loop_sh_g_ = nullptr, *loop_sh_u_ = nullptr;
  float *loop_sh_mid_ = nullptr, *loop_sh_y_ = nullptr, *loop_sh_w_ = nullptr;
  float *loop_mix_h_ = nullptr, *loop_mix_logits_ = nullptr;
  int loop_rows_ = 0;

  void EnsureLoopMixStaging() {
    if (!loop_mix_h_) loop_mix_h_ = Scratch<float>((size_t)kPackedRows * kWide);
    if (!loop_mix_logits_) loop_mix_logits_ = Scratch<float>((size_t)kPackedRows * kVocab);
  }
  int LoopExtraGdn() const { return loop_extra_gdn_; }
  int LoopExtraQsa() const { return loop_extra_qsa_; }
  int SlotLoopExtraGdn() const { return loop_pool_banks_ > 0 ? 0 : loop_extra_gdn_; }
  int SlotLoopExtraQsa() const { return loop_pool_banks_ > 0 ? 0 : loop_extra_qsa_; }
  int LoopBankContext(int context = 0) const {
    const int base = context > 0 ? context : ctx_;
    return loop_ctx_ > 0 ? std::min(loop_ctx_, base) : base;
  }
  uint64_t LoopPoolBytes(int context = 0) const {
    if (!loop_loaded_ || loop_pool_banks_ <= 0) return 0;
    return uint64_t(loop_pool_banks_) *
           crucible::LoopBankBytes(LoopBankContext(context), compact_state_, SequenceState::PendBytes(),
                                   loop_cfg_.core_start, loop_cfg_.core_end, qsa_pool_bf16_, qsa_kv_layout_);
  }
  std::vector<DeviceSpan> EnsureLoopBankPool() {
    std::vector<DeviceSpan> added;
    if (!loop_loaded_ || loop_pool_banks_ <= 0 || !loop_banks_.empty()) return added;
    const int bctx = LoopBankContext();
    const auto kv_desc = KvqLayoutDesc(qsa_kv_layout_);
    loop_banks_.reserve(size_t(loop_pool_banks_));
    for (int b = 0; b < loop_pool_banks_; ++b) {
      LoopPassBankStorage bank;
      bank.bank_ctx = bctx;
      for (int l = loop_cfg_.core_start; l < loop_cfg_.core_end; ++l) {
        if (IsQsa(l)) {
          QsaCache c{};
          c.k = reinterpret_cast<__half*>(crucible::Zeros<uint8_t>(size_t(bctx) * kv_desc.k_pos_bytes));
          c.v = reinterpret_cast<__half*>(crucible::Zeros<uint8_t>(size_t(bctx) * kv_desc.v_pos_bytes));
          c.raw_slots = compact_state_ ? kQsaRawSlots : 0;
          c.ik_raw = crucible::Zeros<float>(size_t(c.raw_slots ? c.raw_slots : bctx) * 128);
          c.ik_pool = reinterpret_cast<QsaPoolElem*>(crucible::Zeros<uint8_t>(QsaPoolBytes(bctx, qsa_pool_bf16_)));
          c.pool_bf16 = qsa_pool_bf16_;
          c.kv_layout = qsa_kv_layout_;
          bank.qsa.push_back(c);
        } else {
          LoopPassBankStorage::GdnBuffers g{};
          g.state = crucible::Zeros<float>(kGdnStateBytes / sizeof(float));
          g.hist = crucible::Zeros<float>(kGdnHistBytes / sizeof(float));
          g.pend = crucible::Zeros<float>(SequenceState::PendBytes() / sizeof(float));
          bank.gdn.push_back(g);
        }
      }
      const auto spans = bank.Spans();
      added.insert(added.end(), spans.begin(), spans.end());
      buffers_.insert(buffers_.end(), spans.begin(), spans.end());
      loop_banks_.push_back(std::move(bank));
    }
    return added;
  }
  int StateLayer(int li) const {
    return (li < kLayers && loop_pass_ > 0) ? LoopStateLayer(li, loop_pass_, loop_cfg_.core_start, loop_cfg_.core_end) : li;
  }
  int ActivePassLoop() const {
    if (!loop_loaded_) return 0;
    if (!loop_request_) return loop_cfg_.max_passes;
    return StreamLoop(ActiveStream());
  }

  void LoadLoopAdapter(int capacity) {
    LoopAdapterSwitch sw;
    try {
      sw = LoopAdapterSwitchFromEnv();
    } catch (const std::exception& error) {
      crucible::SwitchFatal(crucible::FatalText("CRUCIBLE_LOOP_ADAPTER error: %s", error.what()));
    }
    if (!sw.enabled) return;
    loop_request_ = sw.request_mode;
    loop_exact_ = NumericsExact();
    loop_pool_banks_ = sw.pool_banks;
    loop_ctx_ = sw.loop_ctx;
    if (loop_ctx_ > ctx_) {
      std::fprintf(stderr, "CRUCIBLE_LOOP_ADAPTER error: loop_ctx=%d exceeds engine context %d\n", loop_ctx_, ctx_);
      std::exit(2);
    }
    LoopHostAdapter host;
    try {
      host = LoadLoopAdapterHost(sw.path, sw.max_passes, sw.cd_omega);
    } catch (const std::exception& error) {
      crucible::SwitchFatal(crucible::FatalText("CRUCIBLE_LOOP_ADAPTER error: %s", error.what()));
    }
    loop_cfg_ = host.cfg;
    loop_extra_layers_ = LoopExtraStateLayers(loop_cfg_.ExtraPasses(), loop_cfg_.core_start, loop_cfg_.core_end);
    loop_extra_gdn_ = 0;
    loop_extra_qsa_ = 0;
    for (const auto& [id, is_qsa] : loop_extra_layers_) (is_qsa ? loop_extra_qsa_ : loop_extra_gdn_)++;

    loop_we_.norm_s_w = Upload(host.workspace_entry.norm_s_w);
    loop_we_.norm_a_w = Upload(host.workspace_entry.norm_a_w);
    loop_we_.entry_a = Upload(host.workspace_entry.entry_a);
    loop_we_.entry_b = Upload(host.workspace_entry.entry_b);
    for (const auto& v : host.workspace_entry.gs_eff) loop_we_.gs_eff.push_back(Upload(v));
    for (const auto& v : host.workspace_entry.gm_eff) loop_we_.gm_eff.push_back(Upload(v));

    loop_mixers_.resize(host.mixers.size());
    for (size_t i = 0; i < host.mixers.size(); ++i) {
      loop_mixers_[i].norm_w = Upload(host.mixers[i].norm_w);
      loop_mixers_[i].mix_a = Upload(host.mixers[i].mix_a);
      loop_mixers_[i].mix_b = Upload(host.mixers[i].mix_b);
      for (const auto& v : host.mixers[i].g_eff) loop_mixers_[i].g_eff.push_back(Upload(v));
      for (const auto& v : host.mixers[i].dk_eff) loop_mixers_[i].dk_eff.push_back(Upload(v));
    }

    auto upload_lora = [&](const LoopHostLora& src, int layer, LoopTarget target,
                           const float* shared_a = nullptr) -> LoopDevLora {
      LoopDevLora d{};
      if (!src.Valid()) return d;
      if (shared_a != nullptr) {
        d.a = shared_a;
      } else {
        const std::vector<float>* a_host = &src.a;
        std::vector<float> a_rotated;
        if (target == LoopTarget::kGdnOut || target == LoopTarget::kQsaO) {
          const __half* scale_dev = (target == LoopTarget::kQsaO) ? m_.L[layer].qsa.o.suh : m_.L[layer].gdn.out.suh;
          std::vector<uint16_t> scale_bits((size_t)src.in_dim);
          HIP_OK(hipMemcpy(scale_bits.data(), scale_dev, sizeof(uint16_t) * (size_t)src.in_dim, hipMemcpyDeviceToHost));
          a_rotated = RotateLoraAForExl3F16Scale(src.a, src.rank, src.in_dim, scale_bits.data());
          a_host = &a_rotated;
        }
        d.a = Upload(*a_host);
      }
      d.b_eff = Upload(src.b_eff);
      d.in_dim = src.in_dim;
      d.out_dim = src.out_dim;
      d.rank = src.rank;
      return d;
    };

    const int n_slots = LoopPassSlotCount(loop_cfg_.max_passes);
    const int core_len = loop_cfg_.CoreLen();
    const size_t n_tgt = (size_t)LoopTarget::kCount;
    std::vector<const float*> shared_core_a((size_t)core_len * n_tgt, nullptr);
    loop_core_loras_.resize(host.core_loras.size());
    for (int slot = 0; slot < n_slots; ++slot) {
      for (int i = 0; i < core_len; ++i) {
        const int layer = loop_cfg_.core_start + i;
        for (int t = 0; t < (int)LoopTarget::kCount; ++t) {
          const size_t key = (size_t)i * n_tgt + (size_t)t;
          const size_t idx = ((size_t)slot * (size_t)core_len + (size_t)i) * n_tgt + (size_t)t;
          LoopDevLora d = upload_lora(host.core_loras[idx], layer, (LoopTarget)t, shared_core_a[key]);
          if (shared_core_a[key] == nullptr && d.Valid()) shared_core_a[key] = d.a;
          loop_core_loras_[idx] = d;
        }
      }
    }
    loop_coda_loras_.resize(host.coda_loras.size());
    for (int j = 0; j < loop_cfg_.coda_lora_layers; ++j) {
      const int layer = loop_cfg_.core_end + j;
      for (int t = 0; t < (int)LoopTarget::kCount; ++t) {
        const size_t idx = (size_t)j * n_tgt + (size_t)t;
        loop_coda_loras_[idx] = upload_lora(host.coda_loras[idx], layer, (LoopTarget)t);
      }
    }

    loop_rows_ = capacity;
    loop_anchor_ = Scratch<float>((size_t)capacity * kWide);
    loop_mprev_ = Scratch<float>((size_t)capacity * kWide);
    if (loop_cfg_.cd_omega != 0.f) loop_mref_ = Scratch<float>((size_t)capacity * kWide);
    loop_ws_ns_ = Scratch<float>((size_t)capacity * kWide);
    loop_ws_na_ = Scratch<float>((size_t)capacity * kWide);
    loop_ws_rms_ = Scratch<float>((size_t)capacity * kStreams);
    loop_tmp_ = Scratch<float>((size_t)capacity * kLoopMaxRank);
    loop_ab_delta_ = Scratch<float>((size_t)capacity * (2 * kGdnHeads));
    loop_sh_x_ = Scratch<float>((size_t)kPackedRows * kHidden);
    loop_sh_g_ = Scratch<float>((size_t)kPackedRows * kMoeInter);
    loop_sh_u_ = Scratch<float>((size_t)kPackedRows * kMoeInter);
    loop_sh_mid_ = Scratch<float>((size_t)kPackedRows * kMoeInter);
    loop_sh_y_ = Scratch<float>((size_t)kPackedRows * kHidden);
    loop_sh_w_ = Scratch<float>((size_t)capacity);
    loop_loaded_ = true;

    std::fprintf(stderr, "loop adapter: T=%d core=[%d,%d) coda=%d hooks=%d extra_gdn=%d extra_qsa=%d banks=%d loop_ctx=%d cd_omega=%.3f%s (%s)\n",
                 loop_cfg_.max_passes, loop_cfg_.core_start, loop_cfg_.core_end, loop_cfg_.coda_lora_layers,
                 host.total_lora_hooks, SlotLoopExtraGdn(), SlotLoopExtraQsa(), loop_pool_banks_, LoopContext(),
                 loop_cfg_.cd_omega, loop_request_ ? ", per request" : "", sw.path.c_str());
  }

  const LoopDevLora* LoopLora(int pass, int li, LoopTarget target) const {
    if (!loop_loaded_ || loop_active_passes_ <= 0) return nullptr;
    const size_t n_tgt = (size_t)LoopTarget::kCount;
    if (pass >= 1 && loop_active_passes_ >= 2 && pass < loop_active_passes_ &&
        loop_active_passes_ <= loop_cfg_.max_passes && li >= loop_cfg_.core_start && li < loop_cfg_.core_end) {
      const int slot = LoopPassSlot(loop_active_passes_, pass);
      const size_t idx =
          ((size_t)slot * (size_t)loop_cfg_.CoreLen() + (size_t)(li - loop_cfg_.core_start)) * n_tgt +
          (size_t)target;
      return idx < loop_core_loras_.size() && loop_core_loras_[idx].Valid() ? &loop_core_loras_[idx] : nullptr;
    }
    if (pass == 0 && li >= loop_cfg_.core_end && li < loop_cfg_.core_end + loop_cfg_.coda_lora_layers) {
      const size_t idx = (size_t)(li - loop_cfg_.core_end) * n_tgt + (size_t)target;
      return idx < loop_coda_loras_.size() && loop_coda_loras_[idx].Valid() ? &loop_coda_loras_[idx] : nullptr;
    }
    return nullptr;
  }

  bool HasLoopLora(int pass, int li, LoopTarget target) const { return LoopLora(pass, li, target) != nullptr; }
  bool HasLoopSharedLora(int pass, int li) const {
    return HasLoopLora(pass, li, LoopTarget::kShGate) || HasLoopLora(pass, li, LoopTarget::kShUp) ||
           HasLoopLora(pass, li, LoopTarget::kShDown);
  }

  void LoopLoraAddF32(const float* x, int x_ld, float* y, int y_ld, int pass, int li, LoopTarget target, int R) {
    const LoopDevLora* lp = LoopLora(pass, li, target);
    if (!lp || R <= 0) return;
    if (LoopUsesTiledProjection(in_prefill_, R, loop_exact_)) {
      LoopLoraProjAF32TiledKernel<<<dim3((unsigned)((lp->rank + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          x, x_ld, lp->a, loop_tmp_, R, lp->in_dim, lp->rank);
      LoopLoraProjBAddTiledKernel<<<dim3((unsigned)((lp->out_dim + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          loop_tmp_, lp->b_eff, y, y_ld, R, lp->out_dim, lp->rank);
    } else {
      LoopLoraProjAF32Kernel<<<dim3((unsigned)lp->rank, (unsigned)R), 256>>>(x, x_ld, lp->a, loop_tmp_, lp->in_dim,
                                                                             lp->rank);
      LoopLoraProjBAddKernel<<<dim3((unsigned)((lp->out_dim + 255) / 256), (unsigned)R), 256>>>(
          loop_tmp_, lp->b_eff, y, y_ld, lp->out_dim, lp->rank);
    }
  }

  void LoopLoraAddF16(const __half* x, int x_ld, float* y, int y_ld, int pass, int li, LoopTarget target, int R) {
    const LoopDevLora* lp = LoopLora(pass, li, target);
    if (!lp || R <= 0) return;
    if (LoopUsesTiledProjection(in_prefill_, R, loop_exact_)) {
      LoopLoraProjAF16TiledKernel<<<dim3((unsigned)((lp->rank + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          x, x_ld, lp->a, loop_tmp_, R, lp->in_dim, lp->rank);
      LoopLoraProjBAddTiledKernel<<<dim3((unsigned)((lp->out_dim + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          loop_tmp_, lp->b_eff, y, y_ld, R, lp->out_dim, lp->rank);
    } else {
      LoopLoraProjAF16Kernel<<<dim3((unsigned)lp->rank, (unsigned)R), 256>>>(x, x_ld, lp->a, loop_tmp_, lp->in_dim,
                                                                             lp->rank);
      LoopLoraProjBAddKernel<<<dim3((unsigned)((lp->out_dim + 255) / 256), (unsigned)R), 256>>>(
          loop_tmp_, lp->b_eff, y, y_ld, lp->out_dim, lp->rank);
    }
  }

  void LoopLoraAddF16Residual(const __half* x, int x_ld, float* H, int ldh, int pass, int li, LoopTarget target,
                              int R) {
    const LoopDevLora* lp = LoopLora(pass, li, target);
    if (!lp || R <= 0) return;
    if (LoopUsesTiledProjection(in_prefill_, R, loop_exact_)) {
      LoopLoraProjAF16TiledKernel<<<dim3((unsigned)((lp->rank + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          x, x_ld, lp->a, loop_tmp_, R, lp->in_dim, lp->rank);
      LoopLoraProjBResidualTiledKernel<<<dim3((unsigned)((kHidden + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          loop_tmp_, lp->b_eff, post_, H, ldh, R, lp->rank);
    } else {
      LoopLoraProjAF16Kernel<<<dim3((unsigned)lp->rank, (unsigned)R), 256>>>(x, x_ld, lp->a, loop_tmp_, lp->in_dim,
                                                                             lp->rank);
      LoopLoraProjBResidualKernel<<<dim3((unsigned)((kHidden + 255) / 256), (unsigned)R), 256>>>(
          loop_tmp_, lp->b_eff, post_, H, ldh, lp->rank);
    }
  }

  void LoopSaveFlatH(const float* H, int ldh, float* dst, int R) {
    if (ldh == kWide) {
      HIP_OK(hipMemcpyAsync(dst, H, sizeof(float) * (size_t)R * kWide, hipMemcpyDeviceToDevice, 0));
    } else {
      LoopCopyStridedHToFlatKernel<<<dim3((kWide + 255) / 256, (unsigned)R), 256>>>(H, ldh, dst, R);
    }
  }

  void LoopRunWorkspaceEntry(float* H, int ldh, int pass_idx, int R) {
    const int slot = LoopPassSlot(loop_active_passes_, pass_idx + 1);
    LoopGroupedRmsNormKernel<<<dim3(kStreams, (unsigned)R), 256>>>(loop_mprev_, kWide, loop_we_.norm_s_w, loop_ws_ns_,
                                                                   nullptr);
    LoopGroupedRmsNormKernel<<<dim3(kStreams, (unsigned)R), 256>>>(loop_anchor_, kWide, loop_we_.norm_a_w, loop_ws_na_,
                                                                   loop_ws_rms_);
    if (LoopUsesTiledProjection(in_prefill_, R, loop_exact_)) {
      LoopWorkspaceProjATiledKernel<<<dim3((unsigned)((loop_cfg_.entry_rank + 31) / 32), (unsigned)((R + 63) / 64)),
                                      256>>>(loop_ws_ns_, loop_ws_na_, loop_we_.entry_a, loop_tmp_, R,
                                             loop_cfg_.entry_rank);
      LoopWorkspaceCombineTiledKernel<<<dim3((unsigned)((kWide + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          loop_anchor_, loop_ws_ns_, loop_ws_rms_, loop_tmp_, loop_we_.entry_b, loop_we_.gs_eff[(size_t)slot],
          loop_we_.gm_eff[(size_t)slot], H, ldh, R, loop_cfg_.entry_rank);
    } else {
      LoopWorkspaceProjAKernel<<<dim3((unsigned)loop_cfg_.entry_rank, (unsigned)R), 256>>>(
          loop_ws_ns_, loop_ws_na_, loop_we_.entry_a, loop_tmp_, loop_cfg_.entry_rank);
      LoopWorkspaceCombineKernel<<<dim3((kWide + 255) / 256, (unsigned)R), 256>>>(
          loop_anchor_, loop_ws_ns_, loop_ws_rms_, loop_tmp_, loop_we_.entry_b, loop_we_.gs_eff[(size_t)slot],
          loop_we_.gm_eff[(size_t)slot], H, ldh, loop_cfg_.entry_rank);
    }
  }

  void LoopRunCrossPassMixer(float* H, int ldh, int pass_idx, int core_step, int R) {
    const int slot = LoopPassSlot(loop_active_passes_, pass_idx + 1);
    const auto& mx = loop_mixers_[(size_t)core_step];
    LoopGroupedRmsNormKernel<<<dim3(kStreams, (unsigned)R), 256>>>(loop_mprev_, kWide, mx.norm_w, loop_ws_ns_, nullptr);
    if (LoopUsesTiledProjection(in_prefill_, R, loop_exact_)) {
      LoopLoraProjAF32TiledKernel<<<dim3((unsigned)((loop_cfg_.mixer_rank + 31) / 32), (unsigned)((R + 63) / 64)),
                                    256>>>(loop_ws_ns_, kWide, mx.mix_a, loop_tmp_, R, kWide, loop_cfg_.mixer_rank);
      LoopMixerCombineTiledKernel<<<dim3((unsigned)((kWide + 31) / 32), (unsigned)((R + 63) / 64)), 256>>>(
          H, ldh, loop_tmp_, mx.mix_b, mx.g_eff[(size_t)slot], mx.dk_eff[(size_t)slot], H, ldh, R,
          loop_cfg_.mixer_rank);
    } else {
      LoopLoraProjAF32Kernel<<<dim3((unsigned)loop_cfg_.mixer_rank, (unsigned)R), 256>>>(
          loop_ws_ns_, kWide, mx.mix_a, loop_tmp_, kWide, loop_cfg_.mixer_rank);
      LoopMixerCombineKernel<<<dim3((kWide + 255) / 256, (unsigned)R), 256>>>(
          H, ldh, loop_tmp_, mx.mix_b, mx.g_eff[(size_t)slot], mx.dk_eff[(size_t)slot], H, ldh,
          loop_cfg_.mixer_rank);
    }
  }

  void LoopRunPostCore(float* H, int ldh, int R) {
    if (loop_cfg_.cd_omega != 0.f && loop_mref_) {
      LoopCdHiddenKernel<<<dim3(kStreams, (unsigned)R), 256>>>(H, ldh, loop_mref_, H, ldh, loop_cfg_.cd_omega);
    }
  }

  void LoopRunSharedExpertDecode(int pass, int li, const LayerGroups& G, int R, float* dst, int ldd, bool to_hc) {
    HIP_OK(hipMemcpyAsync(loop_sh_x_, x_, sizeof(float) * (size_t)R * kHidden, hipMemcpyDeviceToDevice, 0));
    RunGroup(G.sh_gu, true, true);
    LoopLoraAddF32(loop_sh_x_, kHidden, loop_sh_g_, kMoeInter, pass, li, LoopTarget::kShGate, R);
    LoopLoraAddF32(loop_sh_x_, kHidden, loop_sh_u_, kMoeInter, pass, li, LoopTarget::kShUp, R);
    LoopSharedSiluMulKernel<<<(R * kMoeInter + 255) / 256, 256>>>(loop_sh_g_, loop_sh_u_, loop_sh_mid_, R * kMoeInter);
    RunGroup(G.sh_dn, true, true);
    LoopLoraAddF32(loop_sh_mid_, kMoeInter, loop_sh_y_, kHidden, pass, li, LoopTarget::kShDown, R);
    LoopSharedWriteKernel<<<dim3((kHidden + 255) / 256, (unsigned)R), 256>>>(loop_sh_y_, loop_sh_w_, post_, dst, ldd,
                                                                             to_hc);
  }

  void LoopRunSharedExpertPrefill(int pass, int li, const PrefillLayer& P, int R, float* dst, int ldd, bool to_hc,
                                  bool bulk_ok) {
    if (bulk_ok && P.sh_gu.count > 0 && P.sh_dn.count > 0) {
      const auto lin = [&](const char* n) { Mark(n); };
      // Stage attention buffers qkv_, z_, kv_ are dead after PrefillMoeCombineKernel and disjoint from partial_/wcopy_/xh_.
      P.sh_gu.Run(true, true, lin);
      LoopLoraAddF32(x_, kHidden, qkv_, kMoeInter, pass, li, LoopTarget::kShGate, R);
      LoopLoraAddF32(x_, kHidden, z_, kMoeInter, pass, li, LoopTarget::kShUp, R);
      LoopSharedSiluMulKernel<<<(R * kMoeInter + 255) / 256, 256>>>(qkv_, z_, kv_, R * kMoeInter);
      P.sh_dn.Run(true, true, lin);
      LoopLoraAddF32(kv_, kMoeInter, qkv_, kHidden, pass, li, LoopTarget::kShDown, R);
      LoopSharedWriteKernel<<<dim3((kHidden + 255) / 256, (unsigned)R), 256>>>(qkv_, loop_sh_w_, post_, dst, ldd, to_hc);
      return;
    }
    for (int r0 = 0; r0 < R; r0 += kMaxRows) {
      const int nr = std::min(kMaxRows, R - r0);
      const LayerGroups& G = PlansFor(nr).L[li];
      HIP_OK(hipMemcpyAsync(loop_sh_x_, x_ + (size_t)r0 * kHidden, sizeof(float) * (size_t)nr * kHidden,
                            hipMemcpyDeviceToDevice, 0));
      RunGroup(G.sh_gu, true, true);
      LoopLoraAddF32(loop_sh_x_, kHidden, loop_sh_g_, kMoeInter, pass, li, LoopTarget::kShGate, nr);
      LoopLoraAddF32(loop_sh_x_, kHidden, loop_sh_u_, kMoeInter, pass, li, LoopTarget::kShUp, nr);
      LoopSharedSiluMulKernel<<<(nr * kMoeInter + 255) / 256, 256>>>(loop_sh_g_, loop_sh_u_, loop_sh_mid_,
                                                                     nr * kMoeInter);
      RunGroup(G.sh_dn, true, true);
      LoopLoraAddF32(loop_sh_mid_, kMoeInter, loop_sh_y_, kHidden, pass, li, LoopTarget::kShDown, nr);
      LoopSharedWriteKernel<<<dim3((kHidden + 255) / 256, (unsigned)nr), 256>>>(
          loop_sh_y_, loop_sh_w_ + r0, post_ + (size_t)r0 * kStreams, dst + (size_t)r0 * (size_t)ldd, ldd, to_hc);
    }
  }

  template <class Pre, class Body, class After>
  void RunActiveTrunk(int R, float* H, int ldh, Pre&& pre, Body&& body, After&& after) {
    if (loop_active_passes_ <= 0) {
      loop_pass_ = 0;
      RunTrunk(std::forward<Pre>(pre), std::forward<Body>(body), std::forward<After>(after));
      return;
    }
    RunTrunkLooped(
        loop_active_passes_, loop_cfg_.core_start, loop_cfg_.core_end, kLayers,
        std::forward<Pre>(pre),
        [&](int l, int p) {
          loop_pass_ = p;
          body(l);
        },
        std::forward<After>(after),
        [&]() { LoopSaveFlatH(H, ldh, loop_anchor_, R); },
        [&]() {
          LoopSaveFlatH(H, ldh, loop_mprev_, R);
          if (loop_mref_) LoopSaveFlatH(H, ldh, loop_mref_, R);
        },
        [&](int pass_idx) { LoopRunWorkspaceEntry(H, ldh, pass_idx, R); },
        [&](int pass_idx, int core_step) { LoopRunCrossPassMixer(H, ldh, pass_idx, core_step, R); },
        [&]() { LoopRunPostCore(H, ldh, R); });
    loop_pass_ = 0;
  }
  float *eple_, *kv_, *logits_, *partial_, *scores_, *qsa_scratch_;
  int scores_stride_ = 0;
  sampling::GpuShortlist shortlist_;
  mutable PinnedVector<float> logit_host_;
  __half* xh_;
  int *tok_, *ids_, *sel_, *nsel_, *sel_moe_, *map_;
  int64_t* rows_;
  uint16_t* ple_packed_ = nullptr;
  // prefill-x, prefill-plestage: every stage holds the largest launch (CRUCIBLE_PF_LAUNCH_ROWS with its join), so the
  // gather starts at the upload and overlaps layer 0 (ple_stage.h). 64 MiB (61-word rows), 81 MiB (81-word rows) or
  // 160 MiB (BF16 rows) pinned; only one of them exists.
  static constexpr int kPleStageRows = PleStageRowsFor(false);
  static_assert(PleStageRowsFor(true) == kPleStageRows);
  int PleStageRows() const { return kPleStageRows; }
  std::unique_ptr<PinnedInputBuffer<uint16_t, kPleStageRows * kPleHeads * 61>> ple_stage_;
  std::unique_ptr<PinnedInputBuffer<uint16_t, kPleStageRows * kPleHeads * kPleRowDim>> ple_stage16_;
  std::unique_ptr<PinnedInputBuffer<uint16_t, kPleStageRows * kPleHeads * 81>> ple_stage8_;
  std::unique_ptr<uma::UmaCoherentRing<uint16_t, 2>> uma_ple_ring_;
  int uma_ple_slot_ = 0;
  uint32_t uma_ple_seq_ = 0;
  bool uma_ple_active_ = false;
  bool uma_ple_needs_drain_ = false;
  const bool uma_overlap_ = EnvOn("CRUCIBLE_UMA_OVERLAP");
#ifdef QWEN4_MODEL_TARGET
  int *fp8_u_exp_ = nullptr, *fp8_u_off_ = nullptr, *fp8_u_rows_ = nullptr, *fp8_slot_map_ = nullptr;
  int *fp8_num_unique_ = nullptr, *fp8_pf_counts_ = nullptr;
  float *fp8_moe_mid_ = nullptr, *fp8_moe_dn_ = nullptr;
  float *fp8_sh_g_ = nullptr, *fp8_sh_u_ = nullptr, *fp8_sh_dn_ = nullptr;
  uint16_t* pf_moe_bf16_scratch_ = nullptr;
  qwen4::Fp8PrefillTile *fp8_pf_gu_tiles_ = nullptr, *fp8_pf_dn_tiles_ = nullptr;
  bool bf16_draft_active_ = false, bf16_draft_dense_ = false, bf16_draft_adaptive_ = false;
  std::vector<int> bf16_draft_blocks_host_;
  std::vector<uint8_t> bf16_draft_seen_;
  int* bf16_draft_blocks_dev_ = nullptr;
  std::unique_ptr<qwen4::Bf16DraftQuantHead> bf16_draft_q_;
  std::unique_ptr<qwen4::DFlash2Drafter> dflash2_;
  qwen4::DFlashGraphRuntime draft_graph_;
  int prefill_draft_skip_ = 0;
#endif
  float* hc_huff_inv_ = nullptr;
  float* hc_huff_t_ = nullptr;
  float* hc_huff_g_ = nullptr;
  std::vector<int64_t> ple_host_rows_;
  // Destroyed before the rows and the stages: a forward that threw between
  // PleRowsUploaded and Ple() leaves a gather that still writes there.
  PleDrainGuard ple_drain_{&m_.ple.host};
  int ple_host_count_ = 0;
  std::chrono::steady_clock::time_point ple_gather_start_;
  const bool ple_trace_ = crucible::SwitchText("CRUCIBLE_PLE_TRACE") != nullptr;
  struct LmHeadLoraGpuStorage {
    crucible::LmHeadLoraDev dev;
    float* a = nullptr;
    uint16_t* b_bf16_t = nullptr;
    float* b_f32_t = nullptr;
    float* mid = nullptr;
    std::string sha256;

    ~LmHeadLoraGpuStorage() { Free(); }
    void Free() {
      if (a) { HIP_OK_CLEANUP(hipFree(a)); a = nullptr; }
      if (b_bf16_t) { HIP_OK_CLEANUP(hipFree(b_bf16_t)); b_bf16_t = nullptr; }
      if (b_f32_t) { HIP_OK_CLEANUP(hipFree(b_f32_t)); b_f32_t = nullptr; }
      if (mid) { HIP_OK_CLEANUP(hipFree(mid)); mid = nullptr; }
      dev = {};
      sha256.clear();
    }
    void Load(const crucible::LmHeadLoraHost& host) {
      Free();
      if (!host.Valid()) return;
      HIP_OK(hipMalloc(&a, host.a.size() * sizeof(float)));
      HIP_OK(hipMemcpy(a, host.a.data(), host.a.size() * sizeof(float), hipMemcpyHostToDevice));
      if (host.b_is_bf16) {
        HIP_OK(hipMalloc(&b_bf16_t, host.b_bf16_t.size() * sizeof(uint16_t)));
        HIP_OK(hipMemcpy(b_bf16_t, host.b_bf16_t.data(), host.b_bf16_t.size() * sizeof(uint16_t),
                         hipMemcpyHostToDevice));
      } else {
        HIP_OK(hipMalloc(&b_f32_t, host.b_f32_t.size() * sizeof(float)));
        HIP_OK(hipMemcpy(b_f32_t, host.b_f32_t.data(), host.b_f32_t.size() * sizeof(float),
                         hipMemcpyHostToDevice));
      }
      HIP_OK(hipMalloc(&mid, static_cast<size_t>(kPackedRows) * static_cast<size_t>(host.cfg.r) * sizeof(float)));
      dev.a = a;
      dev.b_bf16_t = b_bf16_t;
      dev.b_f32_t = b_f32_t;
      dev.hidden = host.hidden;
      dev.vocab = host.vocab;
      dev.rank = host.cfg.r;
      dev.scale = host.cfg.scale;
      sha256 = host.sha256;
    }
  };
  LmHeadLoraGpuStorage lm_head_lora_;
};

#include "runtime/prefill_engine.inc"

std::vector<int> ParseIds(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ','))
    if (!t.empty()) v.push_back(std::stoi(t));
  return v;
}

double Now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// Copies stack rows [r0, r0 + n) of the engine's residual buffer to dst rows.
void CopyRows(Engine& e, float* dst, int dst_row, int r0, int n) {
  HIP_OK(hipMemcpyAsync(dst + (size_t)dst_row * kWide, e.H() + (size_t)r0 * kWide,
                        sizeof(float) * kWide * n, hipMemcpyDeviceToDevice, 0));
}

#include "runtime/conversation_snapshot.h"
#include "runtime/slot_checkpoint_io.h"
#include "runtime/decode_policy.h"
#include "cli/prefill_bench.h"
#include "cli/gen_cli.h"
