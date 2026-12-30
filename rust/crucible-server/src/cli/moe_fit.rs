//! Runtime routing geometry, resolved before the CLI installs engine environment overrides.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MoePack {
    pub native_fp8: bool,
    pub mtp_fp8: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MoeFit {
    pub top_k: Option<i64>,
    pub prefill: Option<i64>,
    pub dflash: bool,
    pub dflash_tree: bool,
    pub serial: bool,
    pub kv_min_segments: u64,
    pub pack: MoePack,
    pub lora: Option<super::uma_fit::lora::LoraFit>,
    pub muse: Option<super::muse_fit::Draft>,
    pub hy4flash: Option<super::memory_fit::hy4flash::Arena>,
}

const INKLING_DRAFT_WEIGHTS: u64 = 989_966_848;

// The sidecar is in the target weight count. The dense BF16 payload expands its Markov
// head and norms to FP32. Use the same upper bound for mixed-precision packs.
pub(super) const INKLING_MTP_EXPANSION: u64 = 747_827_968 - 635_795_744;

impl MoeFit {
    pub fn resolve(cli: Option<i64>, prefill: Option<i64>, dflash: bool) -> Self {
        let env = std::env::var("CRUCIBLE_MOE_TOP_K").ok();
        Self { top_k: routing_k(cli, env.as_deref()), prefill, dflash, ..Self::default() }
    }

    pub fn with_tree(self, enabled: bool) -> Self {
        Self { dflash_tree: self.dflash && enabled, ..self }
    }

    pub fn muse_draft(self) -> Option<super::muse_fit::Draft> {
        self.dflash.then(|| self.muse.unwrap_or(super::muse_fit::DENSE))
    }

    fn solo_rows(self) -> u64 {
        if self.dflash_tree { 32 } else { 17 }
    }

    /// Batch serve can receive a wider route than the launch default. The native reserve covers stock K.
    pub fn stage_bytes(self, qwen4: bool) -> u64 {
        super::stage_fit::batch_extra_bytes(qwen4, self.prefill, self.top_k, self.pack)
    }

    /// The QSA block scores of a context above 256K.
    pub fn score_growth_bytes(self, ctx: i64) -> u64 {
        super::stage_fit::score_growth_bytes(self.prefill, ctx)
    }

    // UploadDFlashWeights retains the 81 BF16 tensors until the device arena has a copy.
    pub fn inkling_upload_bytes(self, mtp: bool) -> u64 {
        if self.dflash {
            return 2 * INKLING_DRAFT_WEIGHTS;
        }
        if !mtp {
            return 0;
        }
        // UploadMtpFloatWeights retains FP32 host vectors. The checkpoint measurement already
        // includes the on-disk sidecar. Only the non-matrix tensors expand on the device.
        const HOST_FLOATS: u64 = 1_271_591_488;
        HOST_FLOATS + INKLING_MTP_EXPANSION
    }

    // The Mini loader requires the pinned 81-tensor BF16 manifest (test_inkling2_dflash.cc).
    pub fn inkling_draft_bytes(self, slots: i64, exact: bool) -> u64 {
        if !self.dflash {
            return 0;
        }
        const FEATURE_BYTES: u64 = 4 * 2304 * 4;
        // FP32 convolution rows and BF16 sliding K and V rows (Inkling2VerifyStaging).
        const VERIFY_ROW: u64 = (48 * (1024 + 2304) * 4 + 40 * 1024 * 2) * 2;
        let batch = slots.clamp(1, 8) as u64;
        // The session also keeps a solo verification buffer. Each open slot owns its
        // draft ring and 256 pending tap rows, including slots outside the current batch.
        let taps = self.inkling_rows(exact).max(self.solo_rows()).max(17 * batch) * FEATURE_BYTES;
        let shared = INKLING_DRAFT_WEIGHTS + inkling_draft_workspace(batch) + (self.solo_rows() + 17 * batch) * VERIFY_ROW + taps;
        (slots.max(0) as u64).saturating_mul((40 << 20) + 256 * FEATURE_BYTES).saturating_add(shared)
    }

    // Inkling2MtpDeviceWorkspace: warm taps, hidden rows, K/V, then fixed block and sampler spans.
    pub fn inkling_mtp_bytes(self, exact: bool) -> u64 {
        const WARM_ROW: u64 = (5 * 2304 + 2 * 1024) * 4;
        const FIXED: u64 = 2_290_432;
        const VERIFY: u64 = 17 * (48 * (1024 + 2304) * 4 + 40 * 1024 * 2) * 2;
        self.inkling_rows(exact).max(17) * WARM_ROW + FIXED + VERIFY
    }

    fn inkling_rows(self, exact: bool) -> u64 {
        let requested = self.prefill.filter(|n| *n > 0).unwrap_or(if exact { 256 } else { 2048 }).min(4096);
        inkling_prefill(requested, self.top_k) as u64
    }

    // Inkling2GpuSession reserves one shared target pool. DFlash can verify eight slots in one pass.
    pub fn inkling_workspace(self, slots: i64, exact: bool) -> u64 {
        let k = self.top_k.unwrap_or(8);
        let batch = if self.dflash { slots.clamp(1, 8) as u64 } else { 1 };
        let logit_rows = self.solo_rows().max(17 * batch);
        inkling_pool(self.inkling_rows(exact).max(logit_rows), logit_rows, k as u64)
    }
}

// Inkling2DFlashDeviceWorkspace pads each float or int span by 16 bytes before alignment.
fn inkling_draft_workspace(batch: u64) -> u64 {
    let block = 8 * batch;
    let proposals = 7 * batch;
    let span = |n: u64| (4 * n + 16).next_multiple_of(256);
    let commit = span(64 * 9216) + 2 * span(256 * 2304) + 2 * span(256 * 1024);
    let layers = 4 * span(block * 2304) + 2 * span(block * 576) + 2 * span(block * 4096)
        + 2 * span(block * 1024) + 2 * span(block * 6912);
    let head = span(proposals * 2304) + span(proposals * 201_088) + 2 * span(proposals * 32 * 16)
        + 3 * span(proposals * 16) + 2 * span(proposals * 256);
    commit + layers + head + span(block) + 2 * span(proposals) + 3 * span(64)
}

// The reported grid and the fit must both match Inkling2MaxPrefillRowsForTopK.
// Preserve out-of-range requests for validation rather than making them valid by clamping.
pub(super) fn inkling_prefill(rows: i64, top_k: Option<i64>) -> i64 {
    match top_k {
        Some(k @ 1..=32) if k != 8 && (1..=4096).contains(&rows) => rows.min(16_384 / k),
        _ => rows,
    }
}

pub(super) fn routing_k(cli: Option<i64>, env: Option<&str>) -> Option<i64> {
    // Invalid values are rejected by the CLI or plugin. Never use them in allocation arithmetic.
    cli.or_else(|| env.filter(|s| s.bytes().all(|c| c.is_ascii_digit()))?.parse().ok()).filter(|k| (1..=32).contains(k))
}

// PlanInkling2WorkspaceBytes, for the Mini geometry accepted by formats::inkling2_config.
fn inkling_pool(r: u64, logits: u64, k: u64) -> u64 {
    const D: u64 = 2304;
    const INTER: u64 = 1152;
    const VOCAB: u64 = 201_088;
    const Q: u64 = 24 * 128;
    const KV: u64 = 8 * 128;
    const GATE_STRIDE: u64 = (D + 64 + 2).next_multiple_of(4);
    let span = |bytes: u64| bytes.next_multiple_of(256);
    let floats = |width: u64| span(r * width * 4);
    // The grouped path splits phase requests at 16384 routes. Preserve any larger native grid.
    let routes = (r * k).max((r * crate::request::MAX_THINK_MOE_TOP_K as u64).min(16_384));
    let routed = |width: u64| span(routes * width * 4);
    // Four hidden rows, four blocks, one pre-loop block, one previous block and the message MLP.
    let hidden = 7 * floats(D) + floats(4 * D) + floats(3 * GATE_STRIDE);
    let attention = 5 * floats(D) + 3 * floats(Q) + 4 * floats(KV) + floats(24 * 16) + floats(24 * 1024) + floats(24);
    // One three-int ExpertGroup and two int indices per grouped route.
    let experts =
        floats(D) + 2 * routed(1) + span(routes.min(16_384) * 20) + routed(2 * INTER) + routed(INTER) + routed(D);
    let head = span(logits * VOCAB * 4) + span(r.min(8) * VOCAB * 2) + span(r.min(8) * VOCAB * 4);
    span(r * 4) + hidden + attention + experts + head
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_prefill_prices_the_same_inkling_grid_as_an_omitted_flag() {
        for exact in [true, false] {
            for k in 1..=32 {
                let run = MoeFit { top_k: Some(k), ..Default::default() };
                let zero = MoeFit { prefill: Some(0), ..run };
                assert_eq!(zero.inkling_workspace(8, exact), run.inkling_workspace(8, exact));
                assert_eq!(zero.inkling_rows(exact), if exact { 256 } else { 2048.min(16_384 / k as u64) });
            }
        }
    }

    #[test]
    fn tree_reserves_one_wider_solo_stage_and_full_target_rows() {
        let linear = MoeFit { dflash: true, prefill: Some(1), ..MoeFit::default() };
        let tree = linear.with_tree(true);
        let stage_row = 2 * (48 * (1024 + 2304) * 4 + 40 * 1024 * 2);
        let tap_row = 4 * 2304 * 4;
        assert_eq!(tree.inkling_workspace(1, true), inkling_pool(32, 32, 8));
        assert_eq!(tree.inkling_draft_bytes(1, true) - linear.inkling_draft_bytes(1, true),
                   15 * (stage_row + tap_row));
        let large = MoeFit { prefill: Some(256), ..linear };
        assert_eq!(large.with_tree(true).inkling_draft_bytes(1, true) - large.inkling_draft_bytes(1, true),
                   15 * stage_row);
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn grouped_routing_respects_capacity_and_draft_workspace(
            rows in 1i64..=4096, k in 1i64..=32, slots in 1i64..=16, exact: bool,
        ) {
            let run = MoeFit { top_k: Some(k), prefill: Some(rows), ..Default::default() };
            let effective = inkling_prefill(rows, Some(k));
            prop_assert_eq!(effective, if k == 8 { rows } else { rows.min(16_384 / k) });
            let draft = MoeFit { dflash: true, ..run };
            prop_assert!(draft.inkling_workspace(slots, exact) >= run.inkling_workspace(slots, exact));
            prop_assert!(draft.inkling_workspace(slots, exact) >= draft.inkling_workspace(slots - 1, exact));
            let capped = MoeFit { prefill: Some(effective), ..draft };
            prop_assert_eq!(draft.inkling_workspace(slots, exact), capped.inkling_workspace(slots, exact));
        }
    }

    #[test]
    fn eight_drafts_include_verification_and_pending_taps() {
        let run = MoeFit { dflash: true, prefill: Some(4096), ..Default::default() };
        // Inkling2GpuSession allocates one extra staging buffer for solo verification.
        let staging = 9 * 24_510_464;
        let taps = (4096 + 8 * 256) * 9216 * 4;
        let draft = 989_966_848 + 8 * (40 << 20) + 63_913_472;
        assert_eq!(run.inkling_draft_bytes(8, false), draft + staging + taps);
    }

    #[test]
    fn mini_workspace_uses_the_effective_prefill_and_verify_rows() {
        let run = MoeFit::default();
        assert_eq!(run.inkling_workspace(4, false), 1_094_159_872);
        // A short exact prefill fits all 32 routes per token. The 2048-row grid hits the grouped limit.
        assert_eq!(run.inkling_workspace(4, true), 298_910_208);
        let dflash = MoeFit { dflash: true, ..run };
        assert_eq!(dflash.inkling_workspace(8, true), 298_910_208 + 119 * 201_088 * 4);
        assert_eq!(dflash.inkling_workspace(9, true), dflash.inkling_workspace(8, true));
    }

    #[test]
    fn batch_stage_reserves_the_largest_request_even_without_a_launch_override() {
        let full = MoeFit { top_k: Some(32), prefill: Some(0), ..MoeFit::default() };
        for qwen4 in [true, false] {
            let expected = full.stage_bytes(qwen4);
            assert!(expected > 0);
            for top_k in [None, Some(1), Some(8), Some(16)] {
                assert_eq!(MoeFit { top_k, ..full }.stage_bytes(qwen4), expected);
            }
        }
    }

    #[test]
    fn cli_precedes_environment_and_invalid_values_do_not_size_buffers() {
        assert_eq!(routing_k(Some(4), Some("16")), Some(4));
        assert_eq!(routing_k(None, Some("016")), Some(16));
        for raw in ["", " 8", "+8", "0", "33", "9223372036854775808"] {
            assert_eq!(routing_k(None, Some(raw)), None);
        }
    }
}
