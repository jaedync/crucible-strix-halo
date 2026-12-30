//! Scheduler rules of a model family. `cli/family.rs` holds the facts of each family.
//!
//! Replaces raw `arch == "..."` string branching across `src/sched/`.
use super::batch::{pass_row_cap, AR_DECODERS, DEFAULT_PACKED_ROWS, PACKED_ROWS, WIDE_DECODERS};
use crate::cli::family::{detect_family, DefaultPrefill, FamilyId};
pub use crate::cli::family::{PackedRowCapPolicy, PrefixAdmissionKind, SchedFamilyPolicy};
use std::path::Path;

impl SchedFamilyPolicy {
    /// Return the static scheduler policy for `family`.
    pub const fn for_family(family: FamilyId) -> Self {
        family.sched_policy()
    }

    /// Resolve scheduler policy from an engine `ready.model.arch` string.
    pub fn from_arch(arch: &str) -> Self {
        Self::for_family(FamilyId::from_engine_arch(arch))
    }

    /// Resolve scheduler policy by inspecting a checkpoint directory once.
    pub fn from_checkpoint(checkpoint: &Path) -> Self {
        Self::for_family(detect_family(checkpoint))
    }

    /// Return the optional thinking-open token ID when the prompt tail can open thinking directly.
    /// Tekken v15 can emit an answer or a tool call directly after `[/INST]` (4) or `[/TOOL_RESULTS]` (8).
    pub fn optional_think_start(self, prompt_last: Option<i64>) -> Option<i64> {
        prompt_last
            .is_some_and(|token| self.optional_think_tails.contains(&token))
            .then_some(i64::from(crucible_chat::nemochonk::THINK))
    }

    /// Resolve `--prefill 0` (or family default sentinel) against the engine's reported `prefill_rows`.
    pub fn resolve_requested_prefill(
        self,
        requested: Option<i64>,
        reported_rows: Option<i64>,
        context: i64,
    ) -> Option<i64> {
        match (self.default_prefill, requested) {
            (DefaultPrefill::EngineReported { fixed }, Some(rows)) if rows == 0 || rows == fixed => reported_rows,
            (DefaultPrefill::ContextCap(cap), Some(0)) => Some(context.min(cap)),
            (DefaultPrefill::RoutedFastOrExact, Some(0)) => {
                let valid = |&rows: &i64| rows == 256 || (8..=32).any(|k| rows == 16_384 / k);
                Some(reported_rows.filter(valid).unwrap_or(-1))
            }
            (DefaultPrefill::ReportedFastOrExact, Some(0)) => {
                let fast_def = context.min(2048);
                let exact_def = context.min(256);
                Some(reported_rows.filter(|&r| r == fast_def || r == exact_def || r == 256 || r == 512).unwrap_or(-1))
            }
            (_, other) => other,
        }
    }

    /// Compute `(prefix_grid, prefix_min_cut)` for shared-prefix admission.
    /// Inkling, Muse-Glimmer and NemoChonk need host checkpoints to restore a prefix.
    /// Exact mode disables extra prefill cuts on the 64-token grid.
    pub fn prefix_admission_plan(
        self,
        conversation_cache_mib: i64,
        kv_pool_op: bool,
        streams: i64,
        prefill_rows: Option<i64>,
        exact_mode: bool,
    ) -> (Option<usize>, usize) {
        let cache_at_zero = kv_pool_op && self.family.caps().has_cache_at_zero;
        if streams <= 1 || (conversation_cache_mib <= 0 && !cache_at_zero) {
            return (None, 0);
        }
        match self.prefix_admission {
            PrefixAdmissionKind::GlmGrid => (prefill_rows.filter(|&grid| grid > 0).map(|grid| grid as usize), 0),
            PrefixAdmissionKind::HostBoundaryOnly if conversation_cache_mib > 0 => (Some(1), 256),
            PrefixAdmissionKind::PagedQsa if kv_pool_op && !exact_mode => (Some(64), 256),
            _ => (None, 0),
        }
    }

    /// Architecture-aware mirror of C++ `PackedPassRowCap` for telemetry (`rows_per_pass`).
    pub fn pass_row_cap(self, setting: &str, decoders: i64, slots: i64) -> i64 {
        if self.packed_row_cap == PackedRowCapPolicy::Dfly {
            return decoders.clamp(1, 16) * (self.family.caps().max_spec + 1);
        }
        if setting.is_empty() && slots >= WIDE_DECODERS {
            match self.packed_row_cap {
                PackedRowCapPolicy::Qwen4Linear4x if decoders == 3 => return 24,
                PackedRowCapPolicy::Qwen4Linear4x if decoders >= WIDE_DECODERS => {
                    return (decoders * 4).clamp(DEFAULT_PACKED_ROWS, PACKED_ROWS);
                }
                PackedRowCapPolicy::FlashNextArFull if matches!(decoders, 2 | 3) => return DEFAULT_PACKED_ROWS,
                PackedRowCapPolicy::FlashNextArFull if decoders == AR_DECODERS => return PACKED_ROWS,
                _ => {}
            }
        }
        pass_row_cap(setting, decoders, slots)
    }

    /// True when prefill interleave for `prefill_rows` runs a single pre-chunk verify pass.
    pub fn single_pass_interleave(self, prefill_rows: Option<i64>) -> bool {
        self.single_pass_interleave_cap.is_some_and(|cap| prefill_rows.is_some_and(|r| r <= cap))
    }

    /// True when `(vocab, layers, hidden)` matches a supported PD engine geometry for this family.
    pub fn supports_pd_geometry(self, vocab: i64, layers: i64, hidden: i64) -> bool {
        vocab == 248_320 && self.pd_geometry == Some((layers, hidden))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_engine_arch_resolves_every_known_family_and_unknown() {
        let cases = [
            ("qwen4_exp", FamilyId::FlashNext),
            ("qwen4_moe", FamilyId::Qwen4Moe),
            ("qwen4_dense", FamilyId::Qwen4Dense),
            ("glm5_next", FamilyId::Glm),
            ("deepseek_v41", FamilyId::DeepseekV41),
            ("nemochonk", FamilyId::NemoChonk),
            ("inkling2_loop", FamilyId::Inkling),
            ("muse_glimmer", FamilyId::MuseGlimmer),
            ("hy4flash", FamilyId::Hy4Flash),
            ("hy_v4_flash", FamilyId::Hy4),
            ("unknown", FamilyId::Unknown),
            ("", FamilyId::Unknown),
        ];
        for (arch, expected) in cases {
            assert_eq!(FamilyId::from_engine_arch(arch), expected, "arch={arch}");
            let policy = SchedFamilyPolicy::from_arch(arch);
            assert_eq!(policy.family, expected, "policy.family for {arch}");
        }
    }

    /// The parsers in crucible-chat: nemochonk/output.rs and deepseekv41/dsml/prose.rs end an open thought at a tool start.
    /// The others read a thought up to its end tag (thinking.rs) or the end of its message (inkling2.rs). Some of them
    /// also accept a call at the end of an open thought (CompletionResponse::calls_from_reasoning), but only the end of
    /// the reply shows that it is a call and not a quote.
    #[test]
    fn only_two_reply_parsers_end_a_thought_at_a_tool_start() {
        for family in FamilyId::ALL {
            let policy = SchedFamilyPolicy::for_family(family);
            let expected = match family {
                FamilyId::NemoChonk => (true, true),
                FamilyId::DeepseekV41 => (true, false),
                _ => (false, false),
            };
            assert_eq!((policy.tool_start_closes_thinking, policy.think_end_closes_tool), expected, "{family:?}");
        }
    }

    #[test]
    fn capability_flags_match_contract_for_all_ten_families() {
        // Flash-Next
        let flash = SchedFamilyPolicy::for_family(FamilyId::FlashNext);
        assert!(!flash.forwards_zero_conversation_cache);
        assert!(flash.forwards_mtp_window_flag);
        assert!(!flash.allows_slot_resume_without_replay);
        assert!(flash.supports_think_moe_override);
        assert!(!flash.supports_think_moe_start);
        assert!(!flash.requires_engram_map);
        assert!(!flash.think_open_from_model);
        assert_eq!(flash.prefix_admission, PrefixAdmissionKind::PagedQsa);
        assert_eq!(flash.packed_row_cap, PackedRowCapPolicy::FlashNextArFull);
        assert!(flash.supports_pd_geometry(248_320, 48, 2560));
        assert!(!flash.supports_pd_geometry(248_320, 40, 2048));

        // Qwen4 MoE
        let q4m = SchedFamilyPolicy::for_family(FamilyId::Qwen4Moe);
        assert!(!q4m.forwards_zero_conversation_cache);
        assert!(q4m.forwards_mtp_window_flag);
        assert!(q4m.supports_think_moe_override);
        assert!(!q4m.supports_think_moe_start);
        assert_eq!(q4m.prefix_admission, PrefixAdmissionKind::PagedQsa);
        assert_eq!(q4m.packed_row_cap, PackedRowCapPolicy::Qwen4Linear4x);
        assert!(q4m.supports_pd_geometry(248_320, 40, 2048));
        assert!(!q4m.supports_pd_geometry(248_320, 48, 2560));

        // Qwen4 Dense
        let q4d = SchedFamilyPolicy::for_family(FamilyId::Qwen4Dense);
        assert!(q4d.forwards_mtp_window_flag);
        assert!(!q4d.supports_think_moe_override);
        assert_eq!(q4d.prefix_admission, PrefixAdmissionKind::PagedQsa);
        assert_eq!(q4d.packed_row_cap, PackedRowCapPolicy::Qwen4Linear4x);
        assert!(!q4d.supports_pd_geometry(248_320, 40, 2048));

        // GLM-5.3-Flash
        let glm = SchedFamilyPolicy::for_family(FamilyId::Glm);
        assert!(glm.forwards_mtp_window_flag);
        assert!(glm.supports_think_moe_override);
        assert!(!glm.requires_engram_map);
        assert_eq!(glm.prefix_admission, PrefixAdmissionKind::GlmGrid);
        assert_eq!(glm.resolve_requested_prefill(Some(0), Some(2048), 262_144), Some(2048));
        assert_eq!(glm.resolve_requested_prefill(Some(0), Some(512), 512), Some(512));

        // DeepSeek-V4.1
        let dsv = SchedFamilyPolicy::for_family(FamilyId::DeepseekV41);
        assert!(dsv.forwards_mtp_window_flag);
        assert!(dsv.supports_think_moe_override);
        assert!(dsv.requires_engram_map);
        assert_eq!(dsv.prefix_admission, PrefixAdmissionKind::None);
        assert_eq!(dsv.resolve_requested_prefill(Some(0), Some(4096), 262_144), Some(4096));
        assert_eq!(dsv.resolve_requested_prefill(Some(0), Some(128), 128), Some(128));

        // NemoChonk
        let nano = SchedFamilyPolicy::for_family(FamilyId::NemoChonk);
        assert!(!nano.forwards_zero_conversation_cache);
        assert!(nano.forwards_mtp_window_flag);
        assert!(nano.allows_slot_resume_without_replay);
        assert!(nano.supports_think_moe_override);
        assert!(nano.supports_think_moe_start);
        assert!(nano.supports_router_bias);
        assert!(nano.supports_route_dump);
        assert!(nano.penalty_prompt_when_thinking);
        assert!(nano.think_open_from_model);
        assert!(nano.validates_nano_ready_layout);
        assert!(nano.uses_reported_decode_rows);
        assert!(nano.single_pass_interleave(Some(512)));
        assert!(!nano.single_pass_interleave(Some(2048)));
        assert!(nano.supports_short_decoder_tail_burst);
        assert_eq!(nano.prefix_admission, PrefixAdmissionKind::HostBoundaryOnly);
        assert_eq!(nano.optional_think_start(Some(4)), Some(i64::from(crucible_chat::nemochonk::THINK)));
        assert_eq!(nano.optional_think_start(Some(8)), Some(i64::from(crucible_chat::nemochonk::THINK)));
        assert_eq!(nano.optional_think_start(Some(7)), None);
        assert_eq!(nano.resolve_requested_prefill(Some(0), Some(512), 131_072), Some(512));
        assert_eq!(nano.resolve_requested_prefill(Some(16), Some(512), 131_072), Some(512));

        // Inkling 2
        let ink = SchedFamilyPolicy::for_family(FamilyId::Inkling);
        assert!(ink.forwards_mtp_window_flag);
        assert!(ink.supports_think_moe_override);
        assert!(!ink.supports_think_moe_start);
        assert!(!ink.requires_engram_map);
        assert_eq!(ink.prefix_admission, PrefixAdmissionKind::PagedQsa);
        for grid in [256, 512, 682, 1024, 2048] {
            assert_eq!(ink.resolve_requested_prefill(Some(0), Some(grid), 128), Some(grid));
        }
        for grid in [0, 1, 128, 4096] {
            assert_eq!(ink.resolve_requested_prefill(Some(0), Some(grid), 128), Some(-1));
        }

        // Muse-Glimmer
        let mg = SchedFamilyPolicy::for_family(FamilyId::MuseGlimmer);
        assert!(mg.forwards_zero_conversation_cache);
        assert!(mg.forwards_mtp_window_flag);
        assert!(!mg.supports_think_moe_override);
        assert_eq!(mg.prefix_admission, PrefixAdmissionKind::PagedQsa);
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(2048), 262_144), Some(2048));
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(256), 262_144), Some(256));
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(512), 262_144), Some(512));
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(1024), 262_144), Some(-1));

        // Hy4
        let flash = SchedFamilyPolicy::for_family(FamilyId::Hy4Flash);
        assert!(flash.forwards_mtp_window_flag && flash.uses_reported_decode_rows);
        assert_eq!(flash.prefix_admission_plan(0, true, 16, Some(4096), false), (Some(64), 256));
        assert_eq!(flash.prefix_admission_plan(0, true, 16, Some(4096), true), (None, 0));

        let hy4 = SchedFamilyPolicy::for_family(FamilyId::Hy4);
        assert!(!hy4.forwards_zero_conversation_cache);
        assert!(!hy4.forwards_mtp_window_flag);
        assert!(!hy4.supports_think_moe_override);
        assert_eq!(hy4.prefix_admission, PrefixAdmissionKind::None);

        // Unknown
        let unk = SchedFamilyPolicy::for_family(FamilyId::Unknown);
        assert!(!unk.forwards_zero_conversation_cache);
        assert!(unk.forwards_mtp_window_flag);
        assert!(!unk.supports_think_moe_override);
        assert!(!unk.supports_think_moe_start);
        assert!(!unk.requires_engram_map);
        assert_eq!(unk.prefix_admission, PrefixAdmissionKind::None);
        assert_eq!(unk.optional_think_start(Some(4)), None);
    }

    #[test]
    fn prefix_admission_plan_matches_all_families() {
        for fam in [FamilyId::Qwen4Moe, FamilyId::FlashNext, FamilyId::Qwen4Dense] {
            let p = SchedFamilyPolicy::for_family(fam);
            assert_eq!(p.prefix_admission_plan(0, true, 8, Some(4096), false), (Some(64), 256), "{fam:?}");
            assert_eq!(p.prefix_admission_plan(2048, false, 8, Some(4096), false), (None, 0), "{fam:?}");
            assert_eq!(p.prefix_admission_plan(0, true, 1, Some(4096), false), (None, 0), "{fam:?}");
            assert_eq!(p.prefix_admission_plan(0, true, 8, Some(4096), true), (None, 0), "{fam:?} exact");
        }
        let glm = SchedFamilyPolicy::for_family(FamilyId::Glm);
        assert_eq!(glm.prefix_admission_plan(0, true, 4, Some(2048), false), (Some(2048), 0));
        assert_eq!(glm.prefix_admission_plan(0, false, 4, Some(2048), false), (None, 0));

        let nano = SchedFamilyPolicy::for_family(FamilyId::NemoChonk);
        assert_eq!(nano.prefix_admission_plan(0, true, 4, Some(512), false), (None, 0));
        assert_eq!(nano.prefix_admission_plan(256, true, 4, Some(512), false), (Some(1), 256));

        for fam in [FamilyId::Inkling, FamilyId::MuseGlimmer] {
            let p = SchedFamilyPolicy::for_family(fam);
            assert_eq!(p.prefix_admission_plan(2048, true, 8, Some(2048), false), (Some(64), 256));
            assert_eq!(p.prefix_admission_plan(0, true, 8, Some(2048), false), (None, 0));
            assert_eq!(p.prefix_admission_plan(2048, true, 8, Some(2048), true), (None, 0));
        }
        for fam in [FamilyId::DeepseekV41, FamilyId::Hy4, FamilyId::Unknown] {
            let p = SchedFamilyPolicy::for_family(fam);
            assert_eq!(p.prefix_admission_plan(2048, true, 4, Some(2048), false), (None, 0), "{fam:?}");
        }
    }
}
