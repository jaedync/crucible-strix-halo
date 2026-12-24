//! Typed scheduler capability table derived once from [`FamilyId`].
//!
//! Replaces raw `arch == "..."` string branching across `src/sched/`.
use super::batch::{pass_row_cap, AR_DECODERS, DEFAULT_PACKED_ROWS, NANO_CONTENDED_ROWS, PACKED_ROWS, WIDE_DECODERS};
use crate::cli::family::{detect_family, FamilyId};
use std::path::Path;

/// Shared-prefix admission strategy for a batched engine family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixAdmissionKind {
    None,
    /// GLM-5.3: align shared cuts to the engine's reported prefill row grid.
    GlmGrid,
    /// NemoChonk: share only explicit system/tools boundaries when host cache > 0.
    HostBoundaryOnly,
    /// Paged QSA (Qwen4 MoE, Qwen4 dense, Flash-Next): 64-token grid, 256-token floor, disabled under exact mode.
    PagedQsa,
}

/// Architecture-specific override of C++ `PackedPassRowCap` for telemetry (`rows_per_pass`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedRowCapPolicy {
    Standard,
    /// Qwen4 MoE and Qwen4 dense scale packed pass rows linearly (`decoders * 4`, clamped to 16..=32).
    Qwen4Linear4x,
    /// Flash-Next at `AR_DECODERS` decoders reaches full `PACKED_ROWS`.
    FlashNextArFull,
}

/// Complete typed scheduler policy for one model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedFamilyPolicy {
    pub family: FamilyId,
    /// Forward `--conversation-cache-mib 0` explicitly because the engine defaults higher when omitted.
    pub forwards_zero_conversation_cache: bool,
    /// Forward `--mtp-window` to the engine CLI.
    pub forwards_mtp_window_flag: bool,
    /// Allow `--slot-resume` even when `--session-replay` is disabled.
    pub allows_slot_resume_without_replay: bool,
    /// Expose `think_moe_top_k_max` in sampling limits when `model_reported` is true.
    pub supports_think_moe_override: bool,
    /// Accept `think_moe_start`, `router_bias`, and `route_dump` ready flags.
    pub supports_think_moe_start: bool,
    pub supports_router_bias: bool,
    pub supports_route_dump: bool,
    /// Attach `penalty_prompt` during thinking turns even with neutral penalties.
    pub penalty_prompt_when_thinking: bool,
    /// Model family opens thinking by default without relying on GLM marker IDs.
    pub think_open_from_model: bool,
    /// Require the engine's `engram_token_map` handshake after `ready`.
    pub requires_engram_map: bool,
    /// Validate NemoChonk Nano fixed ready layout invariants.
    pub validates_nano_ready_layout: bool,
    /// Trust engine-reported decode row counts on speculative verify passes.
    pub uses_reported_decode_rows: bool,
    /// Cap prefill interleave to a single pass when `prefill_rows <= cap`.
    pub single_pass_interleave_cap: Option<i64>,
    /// Allow bounded solo short-decoder burst ahead of waiting long prefills.
    pub supports_short_decoder_tail_burst: bool,
    pub prefix_admission: PrefixAdmissionKind,
    pub packed_row_cap: PackedRowCapPolicy,
}

impl SchedFamilyPolicy {
    /// Return the static scheduler policy for `family`.
    pub const fn for_family(family: FamilyId) -> Self {
        let base = Self {
            family,
            forwards_zero_conversation_cache: false,
            forwards_mtp_window_flag: true,
            allows_slot_resume_without_replay: false,
            supports_think_moe_override: false,
            supports_think_moe_start: false,
            supports_router_bias: false,
            supports_route_dump: false,
            penalty_prompt_when_thinking: false,
            think_open_from_model: false,
            requires_engram_map: false,
            validates_nano_ready_layout: false,
            uses_reported_decode_rows: false,
            single_pass_interleave_cap: None,
            supports_short_decoder_tail_burst: false,
            prefix_admission: PrefixAdmissionKind::None,
            packed_row_cap: PackedRowCapPolicy::Standard,
        };
        match family {
            FamilyId::NemoChonk => Self {
                allows_slot_resume_without_replay: true,
                supports_think_moe_override: true,
                supports_think_moe_start: true,
                supports_router_bias: true,
                supports_route_dump: true,
                penalty_prompt_when_thinking: true,
                think_open_from_model: true,
                validates_nano_ready_layout: true,
                uses_reported_decode_rows: true,
                single_pass_interleave_cap: Some(NANO_CONTENDED_ROWS),
                supports_short_decoder_tail_burst: true,
                prefix_admission: PrefixAdmissionKind::HostBoundaryOnly,
                ..base
            },
            FamilyId::DeepseekV41 => Self {
                supports_think_moe_override: true,
                requires_engram_map: true,
                ..base
            },
            FamilyId::Glm => Self {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::GlmGrid,
                ..base
            },
            FamilyId::Inkling => Self {
                supports_think_moe_override: true,
                ..base
            },
            FamilyId::MuseGlimmer => Self {
                forwards_zero_conversation_cache: true,
                ..base
            },
            FamilyId::Hy4 => Self {
                forwards_mtp_window_flag: false,
                ..base
            },
            FamilyId::Qwen4Dense => Self {
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                packed_row_cap: PackedRowCapPolicy::Qwen4Linear4x,
                ..base
            },
            FamilyId::Qwen4Moe => Self {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                packed_row_cap: PackedRowCapPolicy::Qwen4Linear4x,
                ..base
            },
            FamilyId::FlashNext => Self {
                supports_think_moe_override: true,
                prefix_admission: PrefixAdmissionKind::PagedQsa,
                packed_row_cap: PackedRowCapPolicy::FlashNextArFull,
                ..base
            },
            FamilyId::Unknown => base,
        }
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
        (self.family == FamilyId::NemoChonk && matches!(prompt_last, Some(4 | 8)))
            .then_some(i64::from(crucible_chat::nemochonk::THINK))
    }

    /// Resolve `--prefill 0` (or family default sentinel) against the engine's reported `prefill_rows`.
    pub fn resolve_requested_prefill(
        self,
        requested: Option<i64>,
        reported_rows: Option<i64>,
        context: i64,
    ) -> Option<i64> {
        match (self.family, requested) {
            (FamilyId::NemoChonk, Some(0 | crate::cli::nemochonk::PREFILL)) => reported_rows,
            (FamilyId::Glm, Some(0)) => Some(context.min(2048)),
            (FamilyId::DeepseekV41, Some(0)) => Some(context.min(4096)),
            (FamilyId::MuseGlimmer, Some(0)) => {
                let fast_def = context.min(2048);
                let exact_def = context.min(256);
                Some(reported_rows.filter(|&r| r == fast_def || r == exact_def || r == 256 || r == 512).unwrap_or(-1))
            }
            (_, other) => other,
        }
    }

    /// Compute `(prefix_grid, prefix_min_cut)` for shared-prefix admission.
    /// Paged-KV Qwen4/Flash-Next and GLM-5.3 keep recurrent checkpoints in host RAM even when auto-fit
    /// sets `--conversation-cache-mib 0`, so `kv_pool_op` enables shared-prefix admission independently.
    /// NemoChonk requires `conversation_cache_mib > 0` because its host checkpoint path disables when 0.
    /// Under `CRUCIBLE_EXACT=1` (`exact_mode`), Qwen4/Flash-Next skip off-grid cuts so GDN stays exact.
    pub fn prefix_admission_plan(
        self,
        conversation_cache_mib: i64,
        kv_pool_op: bool,
        streams: i64,
        prefill_rows: Option<i64>,
        exact_mode: bool,
    ) -> (Option<usize>, usize) {
        if streams <= 1 || (conversation_cache_mib <= 0 && !kv_pool_op) {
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
        if setting.is_empty() && slots >= WIDE_DECODERS && decoders >= WIDE_DECODERS {
            match self.packed_row_cap {
                PackedRowCapPolicy::Qwen4Linear4x => {
                    return (decoders * 4).clamp(DEFAULT_PACKED_ROWS, PACKED_ROWS);
                }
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
        vocab == 248_320
            && matches!((self.family, layers, hidden), (FamilyId::Qwen4Moe, 40, 2048) | (FamilyId::FlashNext, 48, 2560))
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
        assert_eq!(ink.prefix_admission, PrefixAdmissionKind::None);
        assert_eq!(ink.resolve_requested_prefill(Some(0), Some(2048), 262_144), Some(0));

        // Muse-Glimmer
        let mg = SchedFamilyPolicy::for_family(FamilyId::MuseGlimmer);
        assert!(mg.forwards_zero_conversation_cache);
        assert!(mg.forwards_mtp_window_flag);
        assert!(!mg.supports_think_moe_override);
        assert_eq!(mg.prefix_admission, PrefixAdmissionKind::None);
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(2048), 262_144), Some(2048));
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(256), 262_144), Some(256));
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(512), 262_144), Some(512));
        assert_eq!(mg.resolve_requested_prefill(Some(0), Some(1024), 262_144), Some(-1));

        // Hy4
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

        for fam in [
            FamilyId::DeepseekV41,
            FamilyId::Inkling,
            FamilyId::MuseGlimmer,
            FamilyId::Hy4,
            FamilyId::Unknown,
        ] {
            let p = SchedFamilyPolicy::for_family(fam);
            assert_eq!(p.prefix_admission_plan(2048, true, 4, Some(2048), false), (None, 0), "{fam:?}");
        }
    }
}
