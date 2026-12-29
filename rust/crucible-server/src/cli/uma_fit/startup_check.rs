//! The startup check of the final layout on direct `crucible-server`, `--no-auto-fit` and `--serial` starts.
use super::super::family::UmaSizing;
use super::super::memory_fit;
use super::super::moe_fit::MoeFit;
use super::{
    budget_for_family, measure_checkpoint_for_run_with_overlay, reserve_mib_for_class, CheckpointFootprint,
    Dsv41ExpertStream, HostMemory, QsaLayout, SlotStorage, UmaDefaults, BYTES_PER_GIB, BYTES_PER_MIB,
    DEEPSEEKV41_RESERVE_MIB_128G,
};
use std::path::Path;

/// Outcome of the shared startup vision UMA check used on direct `crucible-server`, `--no-auto-fit`, and `--serial`.
pub(in crate::cli) enum VisionUmaOutcome {
    /// Vision fits in UMA (or checkpoint has no measurable weights / host memory budget is unknown).
    Fit,
    /// Vision exceeds UMA while text-only fits (safe to degrade to text-only in `VisionMode::Auto`).
    DegradeToText(String),
    /// Vision exceeds UMA and text-only also exceeds UMA (refuse without logging text-only degradation).
    Refuse(String),
}

pub(in crate::cli) struct ServeVisionCheck<'a> {
    pub checkpoint: &'a Path,
    pub host: &'a HostMemory,
    pub mtp_window: i64,
    pub kv_cache_dtype: Option<&'a str>,
    pub moe_base: MoeFit,
    pub ple_host_active: bool,
    pub static_backend: bool,
    pub streams: i64,
    pub ctx: i64,
    pub short_streams: i64,
    pub short_ctx: i64,
    pub cache_mib: i64,
    pub reserve_override_mib: Option<i64>,
    pub kv_min_segments: u64,
    pub expert_stream: Option<&'a Dsv41ExpertStream>,
    pub draft_overlay: Option<&'a Path>,
}

// GLM and DeepSeek include a two-segment minimum in their layout functions. Replace it once.
// QSA prices the selected floor directly, including a one-segment override.
pub(in crate::cli) fn kv_floor_delta(fp: &CheckpointFootprint, ctx: i64, segments: u64) -> i64 {
    use super::super::glm5next_fit as glm;
    if segments == 0 || !fp.family.uma_policy().has_kv_segment_floor {
        return 0;
    }
    let ctx = u64::try_from(ctx).unwrap_or(0);
    let pooled = |page_tokens: u64, pages: u64, default: u64, bytes: u64| {
        let required = ctx.div_ceil(page_tokens * pages);
        let delta = required.max(segments) as i64 - required.max(default) as i64;
        delta.saturating_mul(i64::try_from(bytes).unwrap_or(i64::MAX))
    };
    if fp.family.uma_policy().sizing == UmaSizing::Hy4Flash {
        let pps = memory_fit::hy4flash::DEFAULT_PPS;
        return pooled(64, pps, 0, 983_040 * pps);
    }
    if let Some(cfg) = &fp.deepseekv41_config {
        let pages = memory_fit::DEEPSEEKV41_KV_PAGES_PER_SEGMENT;
        return pooled(
            memory_fit::DEEPSEEKV41_KV_PAGE_TOKENS, pages, memory_fit::DEEPSEEKV41_KV_MIN_SEGMENTS,
            memory_fit::deepseekv41_segment_alloc_bytes(cfg, pages),
        );
    }
    if let Some(cfg) = &fp.glm5next_config {
        let pages = glm::KV_PAGES_PER_SEGMENT;
        return pooled(glm::KV_PAGE_TOKENS, pages, glm::KV_MIN_SEGMENTS, glm::segment_alloc_bytes(cfg, pages));
    }
    0
}

/// Shared UMA fit check for vision-enabled startup.
pub(in crate::cli) fn check_serve_vision_uma(req: &ServeVisionCheck<'_>) -> VisionUmaOutcome {
    check_serve_uma(req, true)
}

/// Shared UMA fit check for text-only startup on direct `crucible-server`, `--no-auto-fit`, and `--serial`.
pub(in crate::cli) fn check_serve_text_uma(req: &ServeVisionCheck<'_>) -> VisionUmaOutcome {
    check_serve_uma(req, false)
}

/// One startup layout with the measured checkpoint that it serves.
struct StartupLayout<'a> {
    req: &'a ServeVisionCheck<'a>,
    fp: CheckpointFootprint,
    storage: SlotStorage,
    moe: MoeFit,
    vision: bool,
    streams: i64,
    full: i64,
    short: i64,
}

fn check_serve_uma(req: &ServeVisionCheck<'_>, vision: bool) -> VisionUmaOutcome {
    if req.reserve_override_mib.is_some_and(|r| r < 0) {
        return VisionUmaOutcome::Refuse("--host-reserve-mib must be non-negative".into());
    }
    if req.cache_mib < 0 {
        return VisionUmaOutcome::Refuse("--conversation-cache-mib must be non-negative".into());
    }
    let (fp, storage, moe) = match measure(req, vision) {
        Ok(v) => v,
        Err(msg) => return VisionUmaOutcome::Refuse(msg),
    };
    let policy = fp.family.uma_policy();
    if fp.weights_bytes == 0 || !policy.checks_startup_layout {
        return VisionUmaOutcome::Fit;
    }
    let Some(budget) = budget_for_family(req.host, fp.family) else { return VisionUmaOutcome::Fit };
    let streams = req.streams.max(1);
    let short = req.short_streams.clamp(0, streams);
    let layout = StartupLayout { req, fp, storage, moe, vision, streams, full: streams - short, short };
    match policy.sizing {
        UmaSizing::Inkling => layout.check_inkling(budget),
        UmaSizing::MuseGlimmer => layout.check_muse_glimmer(budget),
        UmaSizing::Hy4Flash => layout.check_hy4flash(budget),
        UmaSizing::DeepseekV41 => layout.check_deepseekv41(budget),
        UmaSizing::Glm => layout.check_glm(budget),
        UmaSizing::Qsa | UmaSizing::DenseQsa => layout.check_qsa(budget),
    }
}

fn measure(
    req: &ServeVisionCheck<'_>,
    vision: bool,
) -> Result<(CheckpointFootprint, SlotStorage, MoeFit), String> {
    measure_checkpoint_for_run_with_overlay(
        req.checkpoint,
        req.mtp_window,
        req.kv_cache_dtype,
        req.moe_base,
        vision,
        req.expert_stream,
        req.draft_overlay,
    )
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / BYTES_PER_GIB as f64
}

impl StartupLayout<'_> {
    fn reserve_mib(&self) -> i64 {
        self.req.reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(self.req.host.class))
    }

    /// The reserve with the change of the KV segment floor against the default floor of the layout functions.
    fn reserve_with_kv_floor(&self, reserve_mib: i64) -> u64 {
        let delta = kv_floor_delta(&self.fp, self.req.ctx, self.req.kv_min_segments);
        u64::try_from(reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB).saturating_add_signed(delta)
    }

    fn paged_refusal(&self, family: &str, need: u64, budget: u64) -> String {
        let (layout, action) = if self.vision {
            ("layout with vision", "Use --no-vision or lower")
        } else {
            ("text-only layout", "Lower")
        };
        format!(
            "{family} UMA memory fit refused: {layout} needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
             {action} --prefill, --streams, --ctx or --conversation-cache-mib.",
            gib(need),
            gib(budget),
            self.req.host.class.label()
        )
    }

    // Direct and serial starts bypass the default ladder. Check the final split slots too.
    fn check_inkling(&self, budget: u64) -> VisionUmaOutcome {
        let req = self.req;
        let Some(cfg) = &self.fp.inkling2_config else {
            return VisionUmaOutcome::Refuse("Inkling 2 needs a valid config.json".into());
        };
        let exact = std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1");
        let layout = UmaDefaults {
            class: req.host.class, streams: self.streams, ctx: req.ctx, short_streams: self.short,
            short_ctx: req.short_ctx, conversation_cache_mib: req.cache_mib, host_reserve_mib: self.reserve_mib(),
        };
        match layout.inkling_fit(budget, &self.fp, cfg, self.moe, exact) {
            Ok(_) => VisionUmaOutcome::Fit,
            Err(need) => VisionUmaOutcome::Refuse(format!(
                "Inkling 2 UMA memory fit refused: layout needs {:.1} GiB, exceeding {:.1} GiB budget. \
                 Lower --streams, --ctx or --conversation-cache-mib.",
                gib(need), gib(budget),
            )),
        }
    }

    fn check_muse_glimmer(&self, budget: u64) -> VisionUmaOutcome {
        let req = self.req;
        let Some(cfg) = &self.fp.muse_glimmer_config else {
            return VisionUmaOutcome::Refuse("Muse-Glimmer needs a valid config.json".into());
        };
        let reserve_bytes = u64::try_from(self.reserve_mib()).unwrap_or(0).saturating_mul(BYTES_PER_MIB);
        let plan = crate::cli::muse_fit::Layout {
            full: (self.full, req.ctx), short: (self.short, req.short_ctx), cache_mib: req.cache_mib,
            prefill_rows: self.moe.prefill.unwrap_or(0), draft: self.moe.muse_draft(), vision: self.vision,
            exact: std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1"),
        };
        match plan.fits(budget, self.fp.weights_bytes, reserve_bytes, cfg) {
            Ok(_) => VisionUmaOutcome::Fit,
            Err(need) => VisionUmaOutcome::Refuse(format!(
                "Muse-Glimmer UMA memory fit refused: layout needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                 Lower --streams, --ctx or --conversation-cache-mib.",
                gib(need),
                gib(budget),
                req.host.class.label(),
            )),
        }
    }

    fn check_hy4flash(&self, budget: u64) -> VisionUmaOutcome {
        use memory_fit::hy4flash::{Arena, RESERVE_MIB};
        let req = self.req;
        if self.short != 0 {
            return VisionUmaOutcome::Refuse("Hy4.1-flash requires equal slot contexts".into());
        }
        let mut arena = match self.moe.hy4flash {
            Some(arena) => arena,
            None => match crate::cli::formats::hy4flash_weights(req.checkpoint, req.mtp_window, None) {
                Ok(a) => a,
                Err(e) => return VisionUmaOutcome::Refuse(e),
            },
        };
        if !self.vision { arena.vision = 0; }
        arena.min_segments = req.kv_min_segments;
        let reserve = req.reserve_override_mib.unwrap_or(RESERVE_MIB);
        let layout = arena.layout(req.streams, req.ctx, reserve, req.cache_mib, budget);
        let Err(reason) = layout.plan() else { return VisionUmaOutcome::Fit };
        let msg = format!("Hy4.1-flash UMA memory fit refused: {reason}");
        if self.vision && (Arena { vision: 0, ..layout }).plan().is_ok() {
            VisionUmaOutcome::DegradeToText(msg)
        } else {
            VisionUmaOutcome::Refuse(msg)
        }
    }

    fn check_deepseekv41(&self, budget: u64) -> VisionUmaOutcome {
        let req = self.req;
        let Some(cfg) = &self.fp.deepseekv41_config else {
            return VisionUmaOutcome::Refuse("DeepSeek-V4.1 needs a valid config.json".into());
        };
        let reserve_mib = req.reserve_override_mib.unwrap_or(DEEPSEEKV41_RESERVE_MIB_128G);
        let reserve_bytes = self.reserve_with_kv_floor(reserve_mib);
        let include_mtp = req.mtp_window != 0 && cfg.num_nextn_predict_layers > 0;
        let fit = |weights_bytes, vision| {
            memory_fit::deepseekv41_layout_fits_uma_with_vision(
                budget,
                weights_bytes,
                reserve_bytes,
                cfg,
                self.full,
                req.ctx,
                self.short,
                req.short_ctx,
                req.cache_mib,
                self.moe.prefill.unwrap_or(0),
                include_mtp,
                vision,
            )
        };
        let Err(need) = fit(self.fp.weights_bytes, self.vision) else { return VisionUmaOutcome::Fit };
        let msg = self.paged_refusal("DeepSeek-V4.1", need, budget);
        if !self.vision {
            return VisionUmaOutcome::Refuse(msg);
        }
        let (fp_txt, _, _) = match measure(req, false) {
            Ok(v) => v,
            Err(msg) => return VisionUmaOutcome::Refuse(msg),
        };
        if fit(fp_txt.weights_bytes, false).is_ok() {
            VisionUmaOutcome::DegradeToText(msg)
        } else {
            VisionUmaOutcome::Refuse(msg)
        }
    }

    fn check_glm(&self, budget: u64) -> VisionUmaOutcome {
        let req = self.req;
        let Some(cfg) = &self.fp.glm5next_config else {
            return VisionUmaOutcome::Refuse("GLM-5.3-Flash needs a valid config.json".into());
        };
        let reserve_bytes = self.reserve_with_kv_floor(self.reserve_mib());
        let fit = |vision| {
            let run = memory_fit::GlmRun {
                prefill: self.moe.prefill.unwrap_or(0),
                mtp: req.mtp_window != 0,
                vision,
                ..Default::default()
            };
            memory_fit::glm5next_layout_fits_uma(
                budget,
                self.fp.weights_bytes,
                reserve_bytes,
                cfg,
                self.full,
                req.ctx,
                self.short,
                req.short_ctx,
                req.cache_mib,
                run,
            )
        };
        let Err(need) = fit(self.vision) else { return VisionUmaOutcome::Fit };
        let msg = self.paged_refusal("GLM-5.3-Flash", need, budget);
        if self.vision && fit(false).is_ok() {
            VisionUmaOutcome::DegradeToText(msg)
        } else {
            VisionUmaOutcome::Refuse(msg)
        }
    }

    fn check_qsa(&self, budget: u64) -> VisionUmaOutcome {
        let req = self.req;
        let qsa = QsaLayout {
            streams: self.streams, ctx: req.ctx, short_streams: self.short, short_ctx: req.short_ctx,
            static_backend: req.static_backend, kv_min_segments: req.kv_min_segments,
            cache_mib: req.cache_mib, reserve_mib: self.reserve_mib(), ple_host_active: req.ple_host_active,
            vision: self.vision,
        };
        let need = qsa.budget(req.checkpoint, &self.fp, self.storage, self.moe);
        if need.total() <= budget {
            return VisionUmaOutcome::Fit;
        }
        let layout = if self.vision { "layout with vision" } else { "text-only layout" };
        let msg = need.refusal(&format!("UMA memory fit: {layout}"), budget);
        if !self.vision {
            return VisionUmaOutcome::Refuse(msg);
        }
        let (fp_txt, storage_txt, moe_txt) = match measure(req, false) {
            Ok(v) => v,
            Err(msg) => return VisionUmaOutcome::Refuse(msg),
        };
        let text = QsaLayout { vision: false, ..qsa };
        if text.budget(req.checkpoint, &fp_txt, storage_txt, moe_txt).total() <= budget {
            VisionUmaOutcome::DegradeToText(msg)
        } else {
            VisionUmaOutcome::Refuse(msg)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::uma_fit::{MemoryClass, KIB_PER_GIB};
    use crate::testkit::TestDir;

    #[test]
    fn cru_m7_invalid_glm5next_and_deepseekv41_configs_refuse_in_startup_check() {
        let host = HostMemory {
            mem_total_kb: Some(128 * KIB_PER_GIB),
            mem_available_kb: Some(120 * KIB_PER_GIB),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        for (tag, cfg_json) in [
            ("glm", r#"{"model_type":"glm5_next","num_hidden_layers":0}"#),
            ("dsv41", r#"{"model_type":"deepseek_v41","num_hidden_layers":0}"#),
        ] {
            let dir = TestDir::new(&format!("cru-m7-startup-{tag}"));
            dir.write("config.json", cfg_json);
            dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":21474836480}}"#);
            let req = ServeVisionCheck {
                checkpoint: &dir.0,
                host: &host,
                mtp_window: 0,
                kv_cache_dtype: None,
                moe_base: MoeFit::default(),
                ple_host_active: false,
                static_backend: false,
                streams: 1,
                ctx: 32_768,
                short_streams: 0,
                short_ctx: 0,
                cache_mib: 0,
                reserve_override_mib: None,
                kv_min_segments: 0,
                expert_stream: None,
                draft_overlay: None,
            };
            assert!(matches!(check_serve_text_uma(&req), VisionUmaOutcome::Refuse(_)), "{tag} text must refuse");
            assert!(matches!(check_serve_vision_uma(&req), VisionUmaOutcome::Refuse(_)), "{tag} vision must refuse");
        }
    }
}
