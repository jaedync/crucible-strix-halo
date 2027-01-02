//! Backend preparation pipeline for `crucible serve`: HF discovery, MTP sidecar fetch, and UMA auto-fit injection.
use super::argv::{precheck_trunk, resolve_cli_path, scan_serve_argv, should_auto_ple_host, PreFlightFlags, PreparedServe};
use super::uma_policy::{apply_ple_margin, check_family_uma_fit, FitCheck};
use crate::cli::catalog;
use crate::cli::family::{detect_family, FamilyCapabilities, FamilyId, KvPoolKind, StartupSetup};
use crate::cli::formats;
use crate::cli::hf_hub::{self, HfOptions};
use crate::cli::memory_fit;
use crate::cli::moe_fit::MoeFit;
use crate::cli::mtp_fetch::{self, MtpFetchOptions};
use crate::cli::nemochonk;
use crate::cli::options;
use crate::cli::run::{CONVERSATION_CACHE_MIB_DEFAULT, CTX_DEFAULT};
use crate::cli::uma_fit::{self, Dsv41ExpertStream, HostMemory};
use std::path::{Path, PathBuf};

/// Resolve the serve layout without probing or enabling an SSD state directory.
pub fn prepare_serve_with(
    argv: &[String],
    existing_ple_env: Option<&str>,
    host: &HostMemory,
    hf_opts: &HfOptions,
    mtp_opts: &MtpFetchOptions,
) -> Result<PreparedServe, String> {
    prepare_for_backend(
        argv,
        existing_ple_env,
        host,
        hf_opts,
        mtp_opts,
        std::env::var_os("CRUCIBLE_LOOP_ADAPTER").is_some(),
    )
}

fn ensure_auto_mtp_patch(
    ckpt: &Path,
    flags: &PreFlightFlags,
    caps: &FamilyCapabilities,
    mtp_opts: &MtpFetchOptions,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    if flags.no_auto_mtp || flags.has_dflash || !caps.auto_mtp_patch {
        return Ok(());
    }
    let mut m_opts = mtp_opts.clone();
    m_opts.offline = m_opts.offline || flags.offline;
    if let Some(applied) = mtp_fetch::ensure_mtp_patch(ckpt, &m_opts)? {
        if let Some(old_rev) = applied.replaced_revision {
            notes.push(format!(
                "crucible: replaced mismatched {} {} with {} (SHA-256 {}... verified)",
                old_rev.label(),
                mtp_fetch::OUTPUT_NAME,
                applied.revision.label(),
                &applied.sha256[..16]
            ));
        } else {
            notes.push(format!(
                "crucible: fetched {} ({}, SHA-256 {}... verified)",
                mtp_fetch::OUTPUT_NAME,
                applied.revision.label(),
                &applied.sha256[..16]
            ));
        }
    } else if !ckpt.join(mtp_fetch::OUTPUT_NAME).is_file()
        && mtp_fetch::has_quantized_mtp_fc_hidden(ckpt)
        && matches!(mtp_fetch::probe_mtp_revision(ckpt), mtp_fetch::MtpRevisionProbe::Unknown)
    {
        notes.push(format!(
            "crucible: unrecognized Qwen4 MTP weights; skipping automatic {} fetch.",
            mtp_fetch::OUTPUT_NAME
        ));
    }
    Ok(())
}

struct ParsedPreFlight {
    kv_min_segments: u64,
    dsv41_expert_stream: Option<Dsv41ExpertStream>,
    draft_overlay: Option<PathBuf>,
    lora: Option<uma_fit::lora::LoraFit>,
    window: i64,
    explicit_window: Option<i64>,
    explicit_margin: Option<i64>,
    mem_reserve_mib: Option<i64>,
    vision_mode: options::VisionMode,
}

fn validate_parsed_preflight(
    parsed: &options::Args,
    ckpt: &Path,
    family: FamilyId,
    caps: &FamilyCapabilities,
) -> Result<ParsedPreFlight, String> {
    let (_, _, kv_min_segments) = parsed.kv_pool_controls()?;
    parsed.prefill_checkpoint_interval()?;
    let dsv41_expert_stream = if family == FamilyId::DeepseekV41 {
        let expert_store = match parsed.str("dsv41_expert_store") {
            Some(raw) => Some(resolve_cli_path(&raw)?),
            None => None,
        };
        // Auto-fit only needs the validated layout. Native admission hashes the current
        // source bytes once and forwards that digest to the fit checks and plugin.
        uma_fit::resolve_dsv41_expert_stream(
            parsed.int("dsv41_expert_cache"),
            expert_store.as_deref(),
            parsed.flag("dsv41_expert_trace"),
            ckpt,
        )
        .map_err(|e| e.to_string())?
    } else {
        if parsed.int("dsv41_expert_cache").is_some()
            || parsed.str("dsv41_expert_store").is_some()
            || parsed.flag("dsv41_expert_trace")
        {
            return Err(
                "--dsv41-expert-cache/--dsv41-expert-store/--dsv41-expert-trace are for DeepSeek-V4.1-Flash checkpoints only"
                    .into(),
            );
        }
        None
    };
    let explicit_window = parsed.int("mtp_window");
    let window = if family.startup_policy().setup == StartupSetup::Dfly {
        formats::hy4flash_window(ckpt, parsed)
    } else {
        explicit_window.unwrap_or(caps.default_mtp_window)
    };
    if !(0..=crate::api::MAX_MTP_WINDOW).contains(&window) {
        return Err(format!("--mtp-window must be in [0,{}]", crate::api::MAX_MTP_WINDOW));
    }
    let (draft_overlay_path, overlay_valid) = match parsed.str("draft_overlay") {
        Some(raw) if caps.supports_draft_overlay => {
            let valid = !raw.is_empty() && raw.len() <= 4096 && !raw.chars().any(char::is_control);
            let path = if valid { PathBuf::from(resolve_cli_path(&raw)?) } else { PathBuf::from(&raw) };
            (Some(path), valid)
        }
        Some(raw) => (Some(PathBuf::from(raw)), true),
        None => (None, true),
    };
    let exact = std::env::var("CRUCIBLE_EXACT").ok().as_deref().map(str::trim) == Some("1");
    let (draft_overlay, _) = crate::cli::run::validate_draft_overlay_preflight(
        family,
        ckpt,
        draft_overlay_path.as_deref(),
        overlay_valid,
        parsed.str("draft_overlay_sha256").as_deref(),
        Some(window),
        exact,
    )?;
    // Nano prices the adapter in its own preflight, after distinguishing Flash.
    let lora = if caps.uses_nano_lora() {
        None
    } else if let Some(raw) = parsed.str("lora") {
        uma_fit::lora::validate_path(&raw)?;
        Some(uma_fit::lora::inspect(Path::new(&resolve_cli_path(&raw)?), family, 1.0)?)
    } else {
        None
    };
    let explicit_margin = parsed.int("prompt_cache_ram_margin_gib");
    if explicit_margin.is_some_and(|g| !(0..=crate::sched::slot_lru::MAX_PROMPT_CACHE_RAM_MARGIN_GIB).contains(&g)) {
        return Err(format!(
            "--prompt-cache-ram-margin-gib must be in [0,{}]",
            crate::sched::slot_lru::MAX_PROMPT_CACHE_RAM_MARGIN_GIB
        ));
    }
    let explicit_mem_reserve_gib = parsed.int("memory_reserve_gib");
    if explicit_mem_reserve_gib.is_some_and(|g| !(1..=128).contains(&g)) {
        return Err("--memory-reserve-gib must be in [1,128] GiB".into());
    }
    if parsed.int("host_reserve_mib").is_some_and(|h| h < 0) {
        return Err("--host-reserve-mib must be non-negative".into());
    }
    if parsed.int("conversation_cache_mib").is_some_and(|c| c < 0) {
        return Err("--conversation-cache-mib must be non-negative".into());
    }
    let mem_reserve_mib = explicit_mem_reserve_gib.map(|g| g * 1024);
    let vision_mode = options::VisionMode::from_args(parsed);
    // --vision-tower gives the tower that the checkpoint folder does not have. The layout check reads it.
    if vision_mode == options::VisionMode::On && parsed.str("vision_tower").is_none() {
        if let Some(fault) = formats::tower_fault(ckpt) {
            if caps.prefix_vision_fault_with_family {
                return Err(format!("{} --vision: {fault}", family.display_name()));
            }
            return Err(format!("--vision: {fault}"));
        }
    }
    Ok(ParsedPreFlight {
        kv_min_segments,
        dsv41_expert_stream,
        draft_overlay: draft_overlay.map(PathBuf::from),
        lora,
        window,
        explicit_window,
        explicit_margin,
        mem_reserve_mib,
        vision_mode,
    })
}

fn prepare_nemochonk_layout(
    ckpt: &Path,
    parsed: &options::Args,
    host: &HostMemory,
    no_auto_fit: bool,
    out: &mut Vec<String>,
    notes: &mut Vec<String>,
) -> Result<(), String> {
    // Disabling auto-fit does not bypass admission.
    let plan = nemochonk::preflight(ckpt, parsed, host)?;
    if plan.vision_degraded {
        let insert_pos = usize::from(!out.is_empty());
        out.insert(insert_pos, "--no-vision".into());
        notes.push(formats::VISION_DEGRADED_NOTE.into());
    }
    if !no_auto_fit {
        let mut layout = Vec::new();
        for (dest, value) in
            [("ctx", plan.ctx), ("streams", plan.streams), ("conversation_cache_mib", plan.cache)]
        {
            if parsed.get(dest).is_none() {
                layout.extend([format!("--{}", dest.replace('_', "-")), value.to_string()]);
            }
        }
        out.splice(1..1, layout);
        notes.push(format!(
            "crucible: {}, {} context tokens, shared KV pool, vision {}, {} estimated bytes before cache and reserve",
            if plan.flash.is_some() { "NemoChonk Flash" } else { "NemoChonk Nano Preview" },
            plan.ctx,
            if plan.vision { "on" } else { "off" },
            plan.device
        ));
    }
    Ok(())
}

fn normalize_explicit_flags(
    mut flags: PreFlightFlags,
    parsed: &options::Args,
    mem_reserve_mib: Option<i64>,
) -> Result<PreFlightFlags, String> {
    // The native parser resolves abbreviations, repeated flags and Python integer syntax.
    let explicit_host = parsed.int("host_reserve_mib");
    if explicit_host.is_some_and(|h| h < 0) {
        return Err("--host-reserve-mib must be non-negative".into());
    }
    let explicit_cache = parsed.int("conversation_cache_mib");
    if explicit_cache.is_some_and(|c| c < 0) {
        return Err("--conversation-cache-mib must be non-negative".into());
    }
    let explicit_adm = parsed.int("admission_reserve_mib");
    if explicit_adm.is_some_and(|a| !(1024..=1_048_576).contains(&a)) {
        return Err("--admission-reserve-mib must be in [1024,1048576] MiB".into());
    }
    flags.explicit_ctx = parsed.int("ctx");
    flags.explicit_streams = parsed.int("streams");
    flags.explicit_cache_mib = explicit_cache;
    flags.explicit_host_reserve_mib = explicit_host.or(mem_reserve_mib);
    flags.explicit_uma_reserve_mib = match (explicit_host, explicit_adm, mem_reserve_mib) {
        (Some(h), Some(a), _) => Some(h.max(a)),
        (None, Some(a), _) => Some(a),
        (Some(h), None, Some(m)) => Some(h.max(m)),
        (Some(h), None, None) => Some(h),
        (None, None, Some(m)) => Some(m),
        (None, None, None) => None,
    };
    flags.has_ctx = flags.explicit_ctx.is_some();
    flags.has_streams = flags.explicit_streams.is_some();
    flags.has_cache_mib = flags.explicit_cache_mib.is_some();
    flags.has_host_reserve = explicit_host.is_some() || mem_reserve_mib.is_some();
    // The parser supplies zero for omitted short-slot flags, unlike the four fields above.
    flags.explicit_short_ctx = parsed.int("short_ctx").filter(|&n| flags.has_short_ctx || n != 0);
    flags.explicit_short_streams = parsed.int("short_streams").filter(|&n| flags.has_short_streams || n != 0);
    flags.has_short_ctx = flags.explicit_short_ctx.is_some();
    flags.has_short_streams = flags.explicit_short_streams.is_some();
    flags.has_dflash = parsed.str("dflash").is_some();
    Ok(flags)
}

struct ResolvedAutoFit {
    fp: uma_fit::CheckpointFootprint,
    rec: uma_fit::UmaDefaults,
    vision_degraded: bool,
    inject_short: bool,
    ple_margin_note: Option<String>,
    paged_qsa: bool,
    prefill: Option<i64>,
}

enum AttemptOutcome {
    Resolved(Box<ResolvedAutoFit>),
    NoRecommendation,
    DegradeRetry,
    Err(String),
}

#[allow(clippy::too_many_arguments)]
fn evaluate_auto_fit_attempt(
    ckpt: &Path,
    host: &HostMemory,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    pf: &ParsedPreFlight,
    moe_base: MoeFit,
    ple_host_active: bool,
    static_backend: bool,
    full_paged: bool,
    full_cache: i64,
    try_vision: bool,
    vision_degraded: bool,
    can_degrade: bool,
) -> Result<AttemptOutcome, String> {
    let dtype = parsed.str("kv_cache_dtype");
    let (fp, storage, moe) = uma_fit::measure_checkpoint_for_run_with_overlay(
        ckpt,
        pf.window,
        dtype.as_deref(),
        moe_base,
        try_vision,
        pf.dsv41_expert_stream.as_ref(),
        pf.draft_overlay.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    let run = memory_fit::GlmRun {
        prefill: moe.prefill.unwrap_or(0),
        mtp: pf.window != 0,
        vision: try_vision,
        ..Default::default()
    };
    let paged_qsa = full_paged && flags.explicit_short_streams.unwrap_or(0) == 0;
    let opts = uma_fit::RecommendRunOpts {
        ple_host: ple_host_active, run, moe, reserve_override_mib: flags.explicit_uma_reserve_mib,
        full_cache_mib: full_cache, paged_qsa,
        require_host_cache: !fp.family.caps().has_cache_at_zero && super::uma_policy::requires_cache(parsed),
    };
    let Some(mut rec) = uma_fit::recommend_with_checkpoint(ckpt, host, &fp, opts) else {
        return Ok(AttemptOutcome::NoRecommendation);
    };
    let inject_ctx = !flags.has_ctx && !(flags.has_short_ctx && rec.ctx < CTX_DEFAULT);
    let no_explicit_layout =
        !flags.has_streams && !flags.has_ctx && !flags.has_short_streams && !flags.has_short_ctx;
    let inject_short = rec.short_streams > 0 && no_explicit_layout;
    let ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
    let kv_delta = uma_fit::kv_floor_delta(&fp, ctx, pf.kv_min_segments);
    let mut ple_margin_note = None;
    let short_streams = if inject_short { rec.short_streams } else { flags.explicit_short_streams.unwrap_or(0) };
    let is_qsa = fp.family.is_qsa() || fp.family == FamilyId::Unknown;
    let qsa = is_qsa.then(|| {
        rec.conversation_cache_mib = if short_streams == 0 { full_cache } else { CONVERSATION_CACHE_MIB_DEFAULT };
        let price = |candidate: &mut uma_fit::UmaDefaults| {
            let mut need = uma_fit::QsaLayout {
                streams: flags.explicit_streams.unwrap_or(candidate.streams),
                ctx: if inject_ctx { candidate.ctx } else { ctx },
                short_streams,
                short_ctx: if inject_short { candidate.short_ctx } else { flags.explicit_short_ctx.unwrap_or(0) },
                static_backend,
                kv_min_segments: pf.kv_min_segments,
                cache_mib: flags.explicit_cache_mib.unwrap_or(candidate.conversation_cache_mib),
                reserve_mib: flags.explicit_uma_reserve_mib.unwrap_or(candidate.host_reserve_mib),
                ple_host_active,
                vision: try_vision,
            }.budget(ckpt, &fp, storage, moe);
            if ple_host_active && fp.ple_bytes > 0 {
                ple_margin_note = apply_ple_margin(host, flags, pf.explicit_margin, paged_qsa, candidate, &mut need);
            }
            need
        };
        super::uma_policy::price_qsa(host, &fp, &mut rec, flags, paged_qsa, price)
    });
    let fit = check_family_uma_fit(host, &fp, qsa, &moe, &mut rec, flags, parsed, run, inject_ctx, kv_delta);
    let prefill = if let FitCheck::Prefill(rows) = fit { Some(rows) } else { None };
    Ok(match fit {
        FitCheck::Ok | FitCheck::Prefill(_) => AttemptOutcome::Resolved(Box::new(ResolvedAutoFit {
            fp,
            rec,
            vision_degraded,
            inject_short,
            ple_margin_note,
            paged_qsa,
            prefill,
        })),
        FitCheck::UmaRefused(_) if can_degrade && try_vision => AttemptOutcome::DegradeRetry,
        FitCheck::UmaRefused(msg) | FitCheck::HardError(msg) => AttemptOutcome::Err(msg),
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_auto_fit_layout(
    ckpt: &Path,
    host: &HostMemory,
    caps: &FamilyCapabilities,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    pf: &ParsedPreFlight,
    ple_host_active: bool,
    static_backend: bool,
) -> Result<Option<ResolvedAutoFit>, String> {
    let mut moe_base = MoeFit::resolve(parsed.int("moe_top_k"), parsed.int("prefill"), flags.has_dflash)
        .with_tree(parsed.flag("dflash_tree"));
    moe_base.lora = pf.lora;
    moe_base.kv_min_segments = pf.kv_min_segments;
    if caps.id.startup_policy().setup == StartupSetup::Dfly {
        moe_base.hy4flash = Some(formats::hy4flash_arena(ckpt, parsed, pf.window)?);
    }
    if caps.id.uma_policy().sizing == crate::cli::family::UmaSizing::MuseGlimmer {
        crate::cli::muse_fit::validate_prefill(moe_base.prefill)?;
        if let Some(path) = parsed.str("dflash") {
            let dir = resolve_cli_path(&path)?;
            moe_base.muse = Some(crate::cli::muse_fit::Draft::inspect(Path::new(&dir), moe_base.dflash_tree)?);
        }
    }
    let initial_vision = match pf.vision_mode {
        options::VisionMode::On => true,
        options::VisionMode::Off => false,
        options::VisionMode::Auto => caps.vision_template.auto_vision(ckpt),
    };
    let can_degrade =
        pf.vision_mode == options::VisionMode::Auto && initial_vision && !options::vision_required_by_flags(parsed);
    let attempts: &[bool] = if can_degrade { &[true, false] } else { &[initial_vision] };
    let full_paged = caps.kv_pool == KvPoolKind::QsaPaged && !static_backend;
    let full_cache = uma_fit::qsa_cache_mib(full_paged, parsed.str("pd_config").is_some());

    for (idx_try, &try_vision) in attempts.iter().enumerate() {
        match evaluate_auto_fit_attempt(
            ckpt,
            host,
            flags,
            parsed,
            pf,
            moe_base,
            ple_host_active,
            static_backend,
            full_paged,
            full_cache,
            try_vision,
            idx_try > 0,
            can_degrade,
        )? {
            AttemptOutcome::Resolved(r) => return Ok(Some(*r)),
            AttemptOutcome::NoRecommendation => break,
            AttemptOutcome::DegradeRetry => continue,
            AttemptOutcome::Err(msg) => return Err(msg),
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn inject_resolved_auto_fit(
    resolved: ResolvedAutoFit,
    caps: &FamilyCapabilities,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    ple_host_active: bool,
    out: &mut Vec<String>,
    notes: &mut Vec<String>,
) {
    let ResolvedAutoFit { fp, rec, vision_degraded, inject_short, ple_margin_note, paged_qsa, prefill } = resolved;
    if vision_degraded {
        let insert_pos = usize::from(!out.is_empty());
        out.insert(insert_pos, "--no-vision".into());
        notes.push(formats::VISION_DEGRADED_NOTE.into());
    }
    let inject_ctx = !flags.has_ctx && !(flags.has_short_ctx && rec.ctx < CTX_DEFAULT);
    let chosen_cache_mib = rec.conversation_cache_mib;
    let chosen_reserve_mib = rec.host_reserve_mib;
    let mut injected: Vec<String> = Vec::new();
    let mut applied = Vec::new();
    let paged_pool = match caps.kv_pool {
        KvPoolKind::QsaPaged => paged_qsa,
        KvPoolKind::AlwaysPaged => true,
        KvPoolKind::None => false,
    };
    if !flags.has_streams {
        injected.extend(["--streams".into(), rec.streams.to_string()]);
        if !paged_pool {
            applied.push(format!("--streams {}", rec.streams));
        }
    }
    // Do not lower --ctx below CTX_DEFAULT when the user explicitly passed --short-ctx.
    if inject_ctx {
        injected.extend(["--ctx".into(), rec.ctx.to_string()]);
        applied.push(format!("--ctx {}", rec.ctx));
    }
    if inject_short {
        injected.extend([
            "--short-streams".into(),
            rec.short_streams.to_string(),
            "--short-ctx".into(),
            rec.short_ctx.to_string(),
        ]);
        applied.push(format!("--short-streams {} --short-ctx {}", rec.short_streams, rec.short_ctx));
    }
    if !flags.has_cache_mib {
        injected.extend(["--conversation-cache-mib".into(), chosen_cache_mib.to_string()]);
        applied.push(format!("--conversation-cache-mib {chosen_cache_mib}"));
        if !flags.has_host_reserve && (chosen_cache_mib > 0 || (paged_pool && caps.host_reserve_without_cache)) {
            injected.extend(["--host-reserve-mib".into(), chosen_reserve_mib.to_string()]);
            applied.push(format!("--host-reserve-mib {chosen_reserve_mib}"));
        }
    } else if flags.has_cache_mib
        && !flags.has_host_reserve
        && (caps.always_inject_host_reserve_with_cache
            || ((paged_qsa || flags.explicit_cache_mib.is_some_and(|c| c > 0))
                && ple_host_active
                && fp.ple_bytes > 0
                && chosen_reserve_mib > 8192))
    {
        injected.extend(["--host-reserve-mib".into(), chosen_reserve_mib.to_string()]);
        applied.push(format!("--host-reserve-mib {chosen_reserve_mib}"));
    }
    if let Some(rows) = prefill.filter(|_| parsed.get("prefill").is_none()) {
        injected.extend(["--prefill".into(), rows.to_string()]);
        applied.push(format!("--prefill {rows}"));
    }
    if let Some(note) = ple_margin_note {
        notes.push(note);
    }
    if !injected.is_empty() {
        let insert_pos = usize::from(!out.is_empty());
        out.splice(insert_pos..insert_pos, injected);
    }
    if !applied.is_empty() {
        let wt_gb = fp.weights_bytes as f64 / 1e9;
        notes.push(format!(
            "crucible: auto-fit ({}, weights {:.1} GB): {}",
            rec.class.label(),
            wt_gb,
            applied.join(" ")
        ));
    }
}

pub(super) fn prepare_for_backend(
    argv: &[String],
    existing_ple_env: Option<&str>,
    host: &HostMemory,
    hf_opts: &HfOptions,
    mtp_opts: &MtpFetchOptions,
    static_backend: bool,
) -> Result<PreparedServe, String> {
    let (mut out, ckpt_idx, flags) = scan_serve_argv(argv);
    if flags.help_or_version {
        return Ok(PreparedServe { argv: out, set_ple_host: false, notes: vec![] });
    }
    let offline_needs_no_update_check = flags.offline && !flags.no_update_check;
    let Some(idx) = ckpt_idx else {
        return Ok(PreparedServe { argv: out, set_ple_host: false, notes: vec![] });
    };
    let mut notes = Vec::new();

    // 1. Curated catalog alias or Hugging Face repo resolution (<alias> or <org>/<repo>[@<rev>])
    if let Some((spec, catalog_entry)) = catalog::resolve_model_spec(&out[idx]) {
        precheck_trunk(&out[1..], catalog_entry)?;
        if let Some(entry) = catalog_entry {
            notes.push(format!("crucible: resolved model alias '{}' -> {}", entry.alias, entry.repo_display()));
        }
        let mut opts = hf_opts.clone();
        opts.offline = opts.offline || flags.offline;
        let snap = hf_hub::resolve_or_pull(&spec, &opts, &mut |line| notes.push(line.to_string()))?;
        out[idx] = snap.to_string_lossy().into_owned();
    }

    let ckpt = PathBuf::from(&out[idx]);
    if !ckpt.is_dir() {
        return Ok(PreparedServe { argv: out, set_ple_host: false, notes });
    }

    // 2. Automatic CRUCIBLE_PLE_HOST=1 for Qwen4 checkpoints with ngram_embedding.safetensors
    let set_ple_host = should_auto_ple_host(&ckpt, existing_ple_env);
    if set_ple_host {
        notes.push(
            "crucible: Qwen4 n-gram table detected; using host PLE residency (CRUCIBLE_PLE_HOST=1). \
             Set CRUCIBLE_PLE_HOST=0 to override."
                .into(),
        );
    }
    let ple_host_active = set_ple_host || existing_ple_env == Some("1");
    let family = detect_family(&ckpt);
    let caps = family.caps();

    // 3. Native Rust Qwen4 mtp_fc_hidden_bf16.safetensors fetch (only families with auto_mtp_patch)
    ensure_auto_mtp_patch(&ckpt, &flags, caps, mtp_opts, &mut notes)?;

    // Carry the same resolved window through layout selection, engine startup and HTTP defaults.
    let Ok(parsed) = options::parser("crucible", "", 80).parse_args(&out[1..]) else {
        return Ok(PreparedServe { argv: out, set_ple_host, notes });
    };
    let mut parsed = options::Args(parsed);
    if parsed.normalize_streams(family, static_backend)? {
        super::argv::drop_stream_hints(&mut out);
    }
    if family.startup_policy().setup == StartupSetup::Dfly
        || ["mtp", "vision_tower", "engram_dir", "kv_pages_per_segment", "kv_pool_tokens", "kv_tier", "lora", "lora_scale"]
            .iter().any(|key| !parsed.get(key).is_none())
    {
        crate::cli::run::validate_family_flags(family, &parsed)?;
        if let Some(raw) = parsed.str("lora").filter(|_| caps.uses_nano_lora() && !nemochonk::is_flash(&ckpt)) {
            uma_fit::lora::validate_path(&raw)?;
            parsed.set("lora", crate::cli::argparse::Arg::Str(resolve_cli_path(&raw)?));
        }
        for key in ["mtp", "vision_tower", "engram_dir"] {
            if let Some(raw) = parsed.str(key) {
                parsed.set(key, crate::cli::argparse::Arg::Str(resolve_cli_path(&raw)?));
            }
        }
    }
    let pf = validate_parsed_preflight(&parsed, &ckpt, family, caps)?;
    if pf.explicit_window.is_none() && caps.inject_mtp_window {
        out.splice(1..1, ["--mtp-window".into(), pf.window.to_string()]);
    }

    // 4. 96 GB / 128 GB Strix Halo UMA auto-fit for omitted layout flags (inserted before `--` at index 1).
    if family == FamilyId::NemoChonk {
        prepare_nemochonk_layout(&ckpt, &parsed, host, flags.no_auto_fit, &mut out, &mut notes)?;
    } else if !flags.no_auto_fit && !parsed.flag("serial") {
        let flags = normalize_explicit_flags(flags, &parsed, pf.mem_reserve_mib)?;
        if let Some(resolved) =
            resolve_auto_fit_layout(&ckpt, host, caps, &flags, &parsed, &pf, ple_host_active, static_backend)?
        {
            inject_resolved_auto_fit(resolved, caps, &flags, &parsed, ple_host_active, &mut out, &mut notes);
        }
    }

    if offline_needs_no_update_check {
        let insert_pos = usize::from(!out.is_empty());
        out.insert(insert_pos, "--no-update-check".into());
    }
    Ok(PreparedServe { argv: out, set_ple_host, notes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::uma_fit::MemoryClass;
    use crate::testkit::TestDir;

    #[test]
    fn cru_m6_prepare_serve_rejects_negative_host_reserve_and_cache_mib() {
        let dir = TestDir::new("cru-m6-neg-mib");
        dir.write("config.json", r#"{"model_type":"glm5_next"}"#);
        dir.write("model.safetensors.index.json", r#"{"metadata":{"total_size":21474836480}}"#);
        let host = HostMemory {
            mem_total_kb: Some(128 << 20),
            mem_available_kb: Some(120 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let path = dir.0.to_str().unwrap();
        for (flag, extra) in [
            ("--host-reserve-mib", vec!["--host-reserve-mib", "-1"]),
            ("--conversation-cache-mib", vec!["--conversation-cache-mib", "-1"]),
            ("--host-reserve-mib", vec!["--no-auto-fit", "--host-reserve-mib", "-1"]),
            ("--conversation-cache-mib", vec!["--no-auto-fit", "--conversation-cache-mib", "-1"]),
        ] {
            let mut argv = vec!["crucible".into(), "--offline".into(), "--no-state-dir".into(), path.into()];
            argv.extend(extra.into_iter().map(String::from));
            let err = prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default())
                .expect_err(&format!("expected negative {flag} rejection for {argv:?}"));
            assert!(err.contains(flag), "expected {flag} in error: {err}");
        }
    }
}
