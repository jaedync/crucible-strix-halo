//! UMA fit verification, paged-KV step-down policy, and PLE page-cache RAM margin enforcement.
use super::PreFlightFlags;
use crate::cli::family::{FamilyId, KvPoolKind, StepDownOrder, UmaSizing};
use crate::cli::memory_fit;
use crate::cli::moe_fit::MoeFit;
use crate::cli::options;
use crate::cli::run::CTX_DEFAULT;
use crate::cli::uma_fit::{self, HostMemory};

pub(super) enum FitCheck {
    Ok,
    /// The layout also fits with this larger prefill pass.
    Prefill(i64),
    UmaRefused(String),
    HardError(String),
}

/// Effective serve layout values resolved from explicit CLI flags over recommended UMA defaults.
struct EffectiveLayout {
    streams: i64,
    ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    reserve_mib: i64,
}

impl EffectiveLayout {
    fn from_flags(flags: &PreFlightFlags, rec: &uma_fit::UmaDefaults, inject_ctx: bool) -> Self {
        Self {
            streams: flags.explicit_streams.unwrap_or(rec.streams),
            ctx: flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT }),
            short_streams: flags.explicit_short_streams.unwrap_or(rec.short_streams),
            short_ctx: flags.explicit_short_ctx.unwrap_or(rec.short_ctx),
            cache_mib: flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib),
            reserve_mib: flags.explicit_uma_reserve_mib.unwrap_or(rec.host_reserve_mib),
        }
    }

    fn reserve_bytes(&self) -> u64 {
        u64::try_from(self.reserve_mib).unwrap_or(0).saturating_mul(1u64 << 20)
    }

    fn full_streams(&self) -> i64 {
        self.streams - self.short_streams
    }

    fn validate_strict_bounds(&self, label: &str, max_pos: i64) -> Result<(), String> {
        if self.ctx <= 0 {
            return Err(format!("{label} requested --ctx {} must be positive", self.ctx));
        }
        if self.ctx > max_pos {
            return Err(format!("{label} requested --ctx {} exceeds max_position_embeddings {max_pos}", self.ctx));
        }
        if self.short_streams < 0 || (self.short_streams > 0 && self.short_streams >= self.streams) {
            return Err(format!("{label} --short-streams {} must be in 0..{}", self.short_streams, self.streams));
        }
        if self.short_streams > 0 && (self.short_ctx <= 0 || self.short_ctx >= self.ctx) {
            return Err(format!(
                "{label} --short-ctx {} must be in 1..{} when --short-streams > 0",
                self.short_ctx, self.ctx
            ));
        }
        Ok(())
    }

    fn paged_refusal(&self, label: &str, need: u64, budget: u64, host_label: &str) -> String {
        format!(
            "{label} UMA memory fit refused: shared KV pool for {} context tokens, {} MiB cache and \
             {} MiB reserve needs {:.1} GiB, exceeding {:.1} GiB {host_label} budget. \
             Lower --prefill, --ctx or --conversation-cache-mib.",
            self.ctx, self.cache_mib, self.reserve_mib, need as f64 / (1u64 << 30) as f64,
            budget as f64 / (1u64 << 30) as f64,
        )
    }

    fn format_refusal(&self, label: &str, need: u64, budget: u64, host_label: &str, hint: &str) -> String {
        format!(
            "{label} UMA memory fit refused: {} full x {} ctx + {} short x {} ctx + {} MiB cache + \
             {} MiB reserve needs {:.1} GiB, exceeding {:.1} GiB {host_label} budget. {hint}",
            self.full_streams(),
            self.ctx,
            self.short_streams,
            self.short_ctx,
            self.cache_mib,
            self.reserve_mib,
            need as f64 / (1u64 << 30) as f64,
            budget as f64 / (1u64 << 30) as f64,
        )
    }
}

// Keep the selected context and vision mode. Step down streams or cache in the family's preferred order.
pub(super) fn step_down_paged_defaults(
    family: FamilyId,
    rec: &mut uma_fit::UmaDefaults,
    parsed: &options::Args,
    fits: impl Fn(i64, i64) -> bool,
) -> bool {
    let caps = family.caps();
    if caps.step_down == StepDownOrder::None {
        return false;
    }
    let streams = parsed.int("streams");
    // options.rs defaults --short-streams to 0; ignore 0 so rec.short_streams still bounds step-down.
    let short = parsed.int("short_streams").filter(|&n| n != 0).unwrap_or(rec.short_streams);
    let cache = parsed.int("conversation_cache_mib");
    let serial = parsed.flag("serial");
    let paged_pool = match caps.kv_pool {
        KvPoolKind::AlwaysPaged => !serial,
        KvPoolKind::QsaPaged => !serial && short == 0,
        KvPoolKind::None => false,
    };
    let has_cache_at_zero = paged_pool && caps.has_cache_at_zero;
    let host_reserve_needs_cache = !(paged_pool && caps.host_reserve_without_cache);
    // Match run.rs and batch_backend.rs: any explicit --cache-probation (0 or 1) requires a cache when !has_cache_at_zero.
    let needs_nonzero_cache = !has_cache_at_zero
        && ((host_reserve_needs_cache && !parsed.get("host_reserve_mib").is_none())
            || !parsed.get("state_dir").is_none()
            || !parsed.get("cache_probation").is_none()
            || ["session_replay", "extend_tool_tails", "cache_idle_minutes"]
                .iter()
                .any(|key| parsed.int(key).is_some_and(|n| n != 0)));
    let initial_cache = cache.unwrap_or(rec.conversation_cache_mib);
    let cache_candidates: Vec<i64> = std::iter::once(initial_cache)
        .chain(
            [1024, 0]
                .into_iter()
                .filter(|&mib| cache.is_none() && mib < initial_cache && (mib > 0 || !needs_nonzero_cache)),
        )
        .collect();
    let target_streams = streams.unwrap_or(rec.streams);
    let stream_candidates: Vec<i64> = std::iter::once(target_streams)
        .chain([4, 2, 1].into_iter().filter(|&n| streams.is_none() && n < target_streams && n > short))
        .collect();
    match caps.step_down {
        StepDownOrder::StreamsFirst => {
            for &mib in &cache_candidates {
                for &count in &stream_candidates {
                    if fits(count, mib) {
                        rec.streams = count;
                        rec.conversation_cache_mib = mib;
                        return true;
                    }
                }
            }
        }
        StepDownOrder::CacheFirst => {
            for &count in &stream_candidates {
                for &mib in &cache_candidates {
                    if fits(count, mib) {
                        rec.streams = count;
                        rec.conversation_cache_mib = mib;
                        return true;
                    }
                }
            }
        }
        StepDownOrder::None => {}
    }
    false
}

// A larger pass must not cost a stream, context or cache. The engine keeps 2,048 rows when this returns None.
// A 4,096-row pass takes about 5.3 s against 2.8 s, and other streams wait for it, so only one stream gets it.
pub(super) fn glm_prefill_default(
    run: memory_fit::GlmRun,
    streams: i64,
    ctx: i64,
    fits: impl Fn(memory_fit::GlmRun) -> bool,
) -> Option<i64> {
    let wide = memory_fit::GlmRun { prefill: crate::cli::glm5next_fit::WIDE_PREFILL, ..run };
    (run.prefill == 0 && !run.exact && streams == 1 && ctx >= wide.prefill && fits(wide)).then_some(wide.prefill)
}

#[allow(clippy::too_many_arguments)]
fn check_deepseek_uma_fit(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    rec: &mut uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    run: memory_fit::GlmRun,
    inject_ctx: bool,
    kv_delta: i64,
) -> FitCheck {
    let Some(ref cfg) = fp.deepseekv41_config else {
        return FitCheck::HardError(format!("{} needs a valid config.json", fp.family.display_name()));
    };
    let Some(budget) = uma_fit::budget_for_family(host, fp.family) else {
        return FitCheck::Ok;
    };
    let label = fp.family.display_name();
    let eff = EffectiveLayout::from_flags(flags, rec, inject_ctx);
    if let Err(msg) = eff.validate_strict_bounds(label, cfg.max_position_embeddings) {
        return FitCheck::HardError(msg);
    }
    if run.vision && !cfg.has_vision {
        return FitCheck::HardError(format!("{label} --vision: {}", crate::vision::DEEPSEEKV41_TOWER_MISSING));
    }
    if fp.weights_bytes == 0 {
        return FitCheck::Ok;
    }
    let mtp_on = run.mtp && cfg.num_nextn_predict_layers > 0;
    let check = |streams: i64, cache: i64| {
        memory_fit::deepseekv41_layout_fits_uma_with_vision(
            budget,
            fp.weights_bytes,
            eff.reserve_bytes().saturating_add_signed(kv_delta),
            cfg,
            streams - eff.short_streams,
            eff.ctx,
            eff.short_streams,
            eff.short_ctx,
            cache,
            run.prefill,
            mtp_on,
            run.vision,
        )
    };
    if let Err(need) = check(eff.streams, eff.cache_mib) {
        if need == u64::MAX {
            return FitCheck::HardError(format!(
                "{label} UMA memory fit refused: layout parameters out of range \
                 (ctx {}, prefill {}). Use --prefill <= 4096.",
                eff.ctx, run.prefill
            ));
        }
        if step_down_paged_defaults(fp.family, rec, parsed, |n, mib| check(n, mib).is_ok()) {
            return FitCheck::Ok;
        }
        return FitCheck::UmaRefused(eff.paged_refusal(label, need, budget, host.class.label()));
    }
    FitCheck::Ok
}

#[allow(clippy::too_many_arguments)]
fn check_glm_uma_fit(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    rec: &mut uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    run: memory_fit::GlmRun,
    inject_ctx: bool,
    kv_delta: i64,
) -> FitCheck {
    let Some(ref cfg) = fp.glm5next_config else {
        return FitCheck::HardError(format!("{} needs a valid config.json", fp.family.display_name()));
    };
    let Some(budget) = uma_fit::budget_for_family(host, fp.family) else {
        return FitCheck::Ok;
    };
    let label = fp.family.display_name();
    let eff = EffectiveLayout::from_flags(flags, rec, inject_ctx);
    if let Err(msg) = eff.validate_strict_bounds(label, cfg.max_position_embeddings) {
        return FitCheck::HardError(msg);
    }
    if run.vision && cfg.vision.is_none() {
        return FitCheck::HardError(format!("{label} --vision: {}", crate::vision::GLM5NEXT_TOWER_MISSING));
    }
    if fp.weights_bytes == 0 {
        return FitCheck::Ok;
    }
    let layout = |streams: i64, cache, glm_run| {
        memory_fit::glm5next_layout_fits_uma(
            budget,
            fp.weights_bytes,
            eff.reserve_bytes().saturating_add_signed(kv_delta),
            cfg,
            streams - eff.short_streams,
            eff.ctx,
            eff.short_streams,
            eff.short_ctx,
            cache,
            glm_run,
        )
    };
    let check = |streams, cache| layout(streams, cache, run);
    if let Err(need) = check(eff.streams, eff.cache_mib) {
        if step_down_paged_defaults(fp.family, rec, parsed, |n, mib| check(n, mib).is_ok()) {
            return FitCheck::Ok;
        }
        return FitCheck::UmaRefused(eff.paged_refusal(label, need, budget, host.class.label()));
    }
    if let Some(rows) =
        glm_prefill_default(run, eff.streams, eff.ctx, |wide| layout(eff.streams, eff.cache_mib, wide).is_ok())
    {
        return FitCheck::Prefill(rows);
    }
    FitCheck::Ok
}

#[allow(clippy::too_many_arguments)]
fn check_inkling_uma_fit(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    moe: &MoeFit,
    rec: &mut uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    run: memory_fit::GlmRun,
    inject_ctx: bool,
) -> FitCheck {
    let Some(ref cfg) = fp.inkling2_config else {
        return FitCheck::HardError(format!("{} needs a valid config.json", fp.family.display_name()));
    };
    let Some(budget) = uma_fit::budget_for_family(host, fp.family) else {
        return FitCheck::Ok;
    };
    let label = fp.family.display_name();
    let mut eff = EffectiveLayout::from_flags(flags, rec, inject_ctx);
    if eff.ctx <= 0 {
        return FitCheck::HardError(format!("{label} requested --ctx {} must be positive", eff.ctx));
    }
    if eff.ctx > cfg.max_position_embeddings {
        return FitCheck::HardError(format!(
            "{label} requested --ctx {} exceeds model_max_length {}",
            eff.ctx, cfg.max_position_embeddings
        ));
    }
    if eff.short_streams < 0 || eff.short_streams > eff.streams {
        return FitCheck::HardError(format!(
            "{label} --short-streams {} out of range for --streams {}",
            eff.short_streams, eff.streams
        ));
    }
    if eff.short_streams > 0 && (eff.short_ctx <= 0 || eff.short_ctx > eff.ctx) {
        return FitCheck::HardError(format!(
            "{label} --short-ctx {} must be in 1..={} when --short-streams > 0",
            eff.short_ctx, eff.ctx
        ));
    }
    if fp.weights_bytes > 0 {
        let mut layout = uma_fit::UmaDefaults {
            class: host.class,
            streams: eff.streams,
            ctx: eff.ctx,
            short_streams: eff.short_streams,
            short_ctx: eff.short_ctx,
            conversation_cache_mib: eff.cache_mib,
            host_reserve_mib: eff.reserve_mib,
        };
        let mut fit = layout.inkling_fit(budget, fp, cfg, *moe, run.exact);
        if !flags.has_cache_mib {
            // The user chose the slots. Only the default cache can give way to them.
            for mib in uma_fit::SMALLER_CACHES_MIB {
                if fit.is_err() && mib < layout.conversation_cache_mib {
                    layout.conversation_cache_mib = mib;
                    fit = layout.inkling_fit(budget, fp, cfg, *moe, run.exact);
                }
            }
            eff.cache_mib = layout.conversation_cache_mib;
            rec.conversation_cache_mib = layout.conversation_cache_mib;
        }
        if let Err(need) = fit {
            return FitCheck::HardError(eff.format_refusal(
                label,
                need,
                budget,
                host.class.label(),
                "Lower --streams/--ctx/--conversation-cache-mib or pass --no-auto-fit.",
            ));
        }
    }
    FitCheck::Ok
}

fn check_muse_glimmer_uma_fit(
    run: memory_fit::GlmRun,
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    moe: &MoeFit,
    rec: &uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    inject_ctx: bool,
) -> FitCheck {
    let Some(ref cfg) = fp.muse_glimmer_config else {
        return FitCheck::HardError(format!("{} needs a valid config.json", fp.family.display_name()));
    };
    let Some(budget) = uma_fit::budget_for_family(host, fp.family) else {
        return FitCheck::Ok;
    };
    let label = fp.family.display_name();
    let eff = EffectiveLayout::from_flags(flags, rec, inject_ctx);
    if let Err(msg) = eff.validate_strict_bounds(label, cfg.max_position_embeddings) {
        return FitCheck::HardError(msg);
    }
    if fp.weights_bytes > 0 {
        let plan = crate::cli::muse_fit::Layout {
            full: (eff.full_streams(), eff.ctx), short: (eff.short_streams, eff.short_ctx), cache_mib: eff.cache_mib,
            prefill_rows: moe.prefill.unwrap_or(0), draft: moe.muse_draft(), exact: run.exact, vision: run.vision,
        };
        if let Err(need) = plan.fits(budget, fp.weights_bytes, eff.reserve_bytes(), cfg) {
            return FitCheck::HardError(eff.format_refusal(
                label,
                need,
                budget,
                host.class.label(),
                "Lower --streams/--ctx/--conversation-cache-mib or pass --no-auto-fit.",
            ));
        }
    }
    FitCheck::Ok
}

/// Use the same complete byte estimate as the direct startup check. Recompute the PLE margin
/// for each candidate from the original cache and reserve, not the previous candidate's limits.
pub(super) fn price_qsa(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    rec: &mut uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    paged: bool,
    mut price: impl FnMut(&mut uma_fit::UmaDefaults) -> uma_fit::UmaBudget,
) -> uma_fit::UmaBudget {
    let budget = uma_fit::budget_for_family(host, fp.family).unwrap_or(u64::MAX);
    let target = rec.streams;
    loop {
        let mut candidate = rec.clone();
        let need = price(&mut candidate);
        let wide = rec.streams > 4 || (rec.streams == 4 && fp.family.uma_policy().sizing == UmaSizing::DenseQsa);
        let cushion = if wide && !flags.has_streams { uma_fit::WIDE_STREAM_SCRATCH_CUSHION_BYTES } else { 0 };
        let fits = need.total().saturating_add(cushion) <= budget;
        if paged && fp.weights_bytes != 0 && !fits {
            if !flags.has_streams && rec.streams > 1 {
                rec.streams = match rec.streams {
                    12 => 8,
                    8 => 6,
                    6 => 4,
                    n => n / 2,
                };
                continue;
            }
            if !flags.has_ctx && !flags.has_short_ctx && rec.ctx > 32_768 {
                rec.ctx /= 2;
                rec.streams = target;
                continue;
            }
        }
        *rec = candidate;
        return need;
    }
}

/// The QSA layout was priced before this check. need is None when it could not be.
fn check_qsa_uma_fit(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    need: Option<uma_fit::UmaBudget>,
    vision: bool,
) -> FitCheck {
    if fp.weights_bytes == 0 {
        return FitCheck::Ok;
    }
    match (need, uma_fit::budget_for_family(host, fp.family)) {
        (Some(need), Some(budget)) if need.total() > budget => {
            let mode = if vision { "layout with vision" } else { "text-only layout" };
            FitCheck::UmaRefused(need.refusal(&format!("UMA memory fit: {mode}"), budget))
        }
        _ => FitCheck::Ok,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_family_uma_fit(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    qsa: Option<uma_fit::UmaBudget>,
    moe: &MoeFit,
    rec: &mut uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    run: memory_fit::GlmRun,
    inject_ctx: bool,
    kv_delta: i64,
) -> FitCheck {
    let policy = fp.family.uma_policy();
    if !policy.checks_startup_layout {
        return FitCheck::Ok;
    }
    match policy.sizing {
        UmaSizing::Hy4Flash => {
            let Some(arena) = moe.hy4flash else {
                return FitCheck::HardError("Missing Hy4.1-flash layout".into());
            };
            let cache = flags.explicit_cache_mib.unwrap_or(0);
            let budget = uma_fit::budget_for_family(host, fp.family).unwrap_or(u64::MAX);
            *rec = uma_fit::hy4flash_defaults(host, budget, arena, rec.host_reserve_mib, flags.explicit_streams, flags.explicit_ctx, cache);
            match arena.layout(rec.streams, rec.ctx, rec.host_reserve_mib, cache, budget).plan() {
                Ok(_) => FitCheck::Ok,
                Err(reason) => FitCheck::UmaRefused(format!("Hy4.1-flash UMA memory fit refused: {reason}")),
            }
        }
        UmaSizing::DeepseekV41 => check_deepseek_uma_fit(host, fp, rec, flags, parsed, run, inject_ctx, kv_delta),
        UmaSizing::Glm => check_glm_uma_fit(host, fp, rec, flags, parsed, run, inject_ctx, kv_delta),
        UmaSizing::Inkling => check_inkling_uma_fit(host, fp, moe, rec, flags, run, inject_ctx),
        UmaSizing::MuseGlimmer => check_muse_glimmer_uma_fit(run, host, fp, moe, rec, flags, inject_ctx),
        UmaSizing::Qsa | UmaSizing::DenseQsa => check_qsa_uma_fit(host, fp, qsa, run.vision),
    }
}

/// Resolve the PLE margin before admission so both the check and the final argv use the same cache.
pub(super) fn apply_ple_margin(
    host: &HostMemory,
    flags: &PreFlightFlags,
    explicit_margin: Option<i64>,
    paged_qsa: bool,
    rec: &mut uma_fit::UmaDefaults,
    need: &mut uma_fit::UmaBudget,
) -> Option<String> {
    use crate::sched::slot_lru::{
        guard_prompt_cache_ram_margin, PromptCacheRamMarginRequest, DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB,
    };
    let requested_cache_mib = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
    if !paged_qsa && requested_cache_mib <= 0 {
        return None;
    }
    let available_for_cache_and_reserve_mib =
        uma_fit::effective_budget_bytes(host).map(|budget| budget.saturating_sub(need.device()) / (1u64 << 20));
    let margin_gib = explicit_margin.unwrap_or(DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB);
    let dec = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
        available_for_cache_and_reserve_mib,
        requested_cache_mib,
        host_reserve_mib: flags.explicit_host_reserve_mib.unwrap_or(rec.host_reserve_mib),
        explicit_host_reserve: flags.has_host_reserve,
        ple_host_streaming: true,
        prompt_cache_ram_margin_gib: margin_gib,
        explicit_margin: explicit_margin.is_some(),
    });
    if !flags.has_cache_mib {
        // The admission reserve can exceed the host margin without changing the host flag.
        let mut cache = dec.effective_cache_mib;
        if let (Some(available), Some(reserve)) =
            (available_for_cache_and_reserve_mib, flags.explicit_uma_reserve_mib)
        {
            cache = cache.min(available.saturating_sub(u64::try_from(reserve).unwrap_or(0)) as i64);
        }
        rec.conversation_cache_mib = cache;
        need.cache = uma_fit::qsa_cache_bytes(cache, paged_qsa);
    }
    let cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
    let reserve = dec.effective_host_reserve_mib;
    let apply_reserve = paged_qsa || cache > 0;
    if apply_reserve && (!flags.has_host_reserve || dec.raised_reserve) {
        rec.host_reserve_mib = reserve;
        need.reserve = need.reserve.max(u64::try_from(reserve).unwrap_or(0).saturating_mul(1u64 << 20));
    }
    if !(apply_reserve && dec.raised_reserve) && cache == requested_cache_mib {
        return None;
    }
    if apply_reserve {
        Some(format!(
            "crucible: PLE page-cache RAM margin ({margin_gib} GiB): --conversation-cache-mib {cache} --host-reserve-mib {reserve}"
        ))
    } else {
        Some(format!("crucible: PLE page-cache RAM margin ({margin_gib} GiB): --conversation-cache-mib {cache}"))
    }
}

#[cfg(test)]
mod tests {
    use super::super::prepare_serve_with;
    use crate::cli::uma_fit::{HostMemory, MemoryClass};
    use crate::testkit::TestDir;

    #[test]
    fn cru_m7_zero_config_inkling2_fallback_and_invalid_configs_fail_closed() {
        // 1. 20 GiB Inkling-2 checkpoint on a 16 GiB host with zero explicit layout flags must fail closed.
        let ink = TestDir::new("cru-m7-zero-inkling");
        ink.write("config.json", r#"{"model_type":"inkling2_loop"}"#);
        ink.write("model.safetensors.index.json", r#"{"metadata":{"total_size":21474836480}}"#);
        let host_16 = HostMemory {
            mem_total_kb: Some(16 << 20),
            mem_available_kb: Some(16 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Small,
        };
        let argv = ["crucible", "--offline", "--no-state-dir", ink.0.to_str().unwrap()].map(String::from);
        let err = prepare_serve_with(&argv, None, &host_16, &Default::default(), &Default::default())
            .expect_err("20 GiB zero-config Inkling-2 on 16 GiB host must fail closed");
        assert!(err.contains("Inkling") && err.contains("UMA"), "err={err}");

        // 2. Invalid family config.json must fail closed across zero-config admission.
        let host_128 = HostMemory {
            mem_total_kb: Some(128 << 20),
            mem_available_kb: Some(120 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        for (tag, bad_cfg) in [
            ("glm", r#"{"model_type":"glm5_next","num_hidden_layers":0}"#),
            ("dsv41", r#"{"model_type":"deepseek_v41","num_hidden_layers":0}"#),
            ("inkling", r#"{"model_type":"inkling2_loop","num_hidden_layers":0}"#),
            ("muse", r#"{"model_type":"muse_glimmer","text_config":{"num_hidden_layers":0}}"#),
        ] {
            let dir = TestDir::new(&format!("cru-m7-bad-cfg-{tag}"));
            dir.write("config.json", bad_cfg);
            dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":21474836480}}"#);
            let argv = ["crucible", "--offline", "--no-state-dir", "--no-vision", dir.0.to_str().unwrap()]
                .map(String::from);
            let res = prepare_serve_with(&argv, None, &host_128, &Default::default(), &Default::default());
            assert!(res.is_err(), "{tag} invalid config.json must fail closed in zero-config: {res:?}");
        }
    }

    #[test]
    fn r1_l2_zero_or_negative_ctx_rejected_for_inkling2_and_muse_glimmer() {
        let host_128 = HostMemory {
            mem_total_kb: Some(128 << 20),
            mem_available_kb: Some(120 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        for (tag, cfg_json) in [
            ("inkling2", r#"{"model_type":"inkling2_loop"}"#),
            ("muse_glimmer", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#),
        ] {
            let dir = TestDir::new(&format!("r1-l2-ctx-{tag}"));
            dir.write("config.json", cfg_json);
            dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":10737418240}}"#);
            for bad_ctx in ["0", "-1"] {
                let argv = [
                    "crucible",
                    "--offline",
                    "--no-state-dir",
                    "--no-vision",
                    "--ctx",
                    bad_ctx,
                    dir.0.to_str().unwrap(),
                ]
                .map(String::from);
                let err = prepare_serve_with(&argv, None, &host_128, &Default::default(), &Default::default())
                    .expect_err(&format!("{tag} --ctx {bad_ctx} must fail closed"));
                assert!(err.contains("--ctx"), "{tag} --ctx {bad_ctx} err={err}");
            }
        }
    }
}
