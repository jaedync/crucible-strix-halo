//! Family detection, checkpoint config inspection, and family-gated CLI flag validation for `cli::run`.
use super::{Early, Family, Main};
use crate::cli::argparse::Arg;
use crate::cli::family::{detect_family, format_family_list, FamilyId, StartupSetup, UmaSizing};
use crate::cli::formats;
use crate::cli::options::{normalize_path, Args};
use crate::cli::startup::{Flow, Startup};
use std::path::{Path, PathBuf};

/// Validate shared family-gated CLI flags against [`crate::cli::family::FAMILY_CAPABILITIES`].
pub(in crate::cli) fn validate_family_flags(family: FamilyId, args: &Args) -> Result<(), String> {
    let caps = family.caps();
    let setup = family.startup_policy().setup;
    // NemoChonk takes both sidecars for Flash only. Its layout check knows the checkpoint.
    if setup != StartupSetup::CheckedLayout {
        if args.str("vision_tower").is_some() {
            return Err("--vision-tower requires a NemoChonk Flash checkpoint".into());
        }
        if args.str("mtp").is_some() && setup != StartupSetup::Dfly {
            return Err("--mtp requires a Hy4.1-flash or NemoChonk Flash checkpoint".into());
        }
    }
    if setup != StartupSetup::Dfly {
        for key in ["engram_dir", "kv_pages_per_segment", "kv_pool_tokens", "kv_tier"] {
            if !args.get(key).is_none() {
                return Err(format!("--{} requires a Hy4.1-flash checkpoint", key.replace('_', "-")));
            }
        }
    }
    if args.flag("dflash_adaptive")
        && (!family.supports_dflash_adaptive() || args.str("dflash").is_none() || args.flag("dflash_tree"))
    {
        return Err("--dflash-adaptive requires Muse-Glimmer with --dflash and without --dflash-tree".into());
    }
    if args.get("dflash").str().is_some() {
        if !caps.supports_dflash {
            let supported = format_family_list(|c| c.supports_dflash);
            return Err(format!("--dflash is only supported for {supported} checkpoints"));
        }
        if caps.dflash_batch_only && args.flag("serial") {
            return Err(format!("{} DFlash requires the batch plugin. Remove --serial.", family.display_name()));
        }
    }
    if args.get("lora").str().is_some() && caps.lora_format.is_none() {
        return Err("--lora is only supported for NemoChonk Nano, Flash-Next and Qwen4 MoE checkpoints".into());
    }
    if let Some(scale) = args.get("lora_scale").float() {
        if args.get("lora").is_none() {
            return Err("--lora-scale requires --lora".into());
        }
        if !scale.is_finite() || scale as f32 <= 0.0 || scale > 64.0 {
            return Err("--lora-scale must be a finite positive FP32 value at most 64".into());
        }
        if !caps.uses_nano_lora() && scale != 1.0 {
            return Err("A non-default --lora-scale requires NemoChonk Nano".into());
        }
    }
    if (args.str("ablate").is_some() || args.str("ablate_mode").is_some()) && !caps.supports_ablate {
        return Err(format!("--ablate is not supported for {} checkpoints", family.display_name()));
    }
    if (args.int("moe_top_k").is_some() || args.flag("moe_alpha_norm")) && !caps.supports_startup_moe_override {
        return Err(format!(
            "--moe-top-k and --moe-alpha-norm are not supported for {} checkpoints",
            family.display_name()
        ));
    }
    if let Some(dt @ ("q8" | "q8-q4_1")) = args.str("kv_cache_dtype").as_deref() {
        if !caps.supports_kv_cache_quant {
            return Err(format!(
                "--kv-cache-dtype {dt} is only supported for Qwen4 MoE and Flash-Next checkpoints"
            ));
        }
    }
    if args.flag("serial") && !caps.supports_serial {
        return Err(format!("--serial is not supported for {} checkpoints", family.display_name()));
    }
    if args.str("state_dir").is_some() && !caps.supports_state_dir {
        return Err(format!("--state-dir is not supported for {} checkpoints", family.display_name()));
    }
    if !family.sched_policy().forwards_mtp_window_flag && args.int("mtp_window").is_some_and(|v| v != 0) {
        return Err("--mtp-window must be 0 or omitted for Hy4-flash checkpoints (Hy4-flash has no draft head)".into());
    }
    Ok(())
}

/// The absolute `--trunk` directory after the checks that need no engine.
fn check_trunk<S: Startup>(m: &mut Main<S>, raw: &str, is_nemo: bool) -> Result<String, Early> {
    if !is_nemo {
        return Err(m.error("--trunk is only supported for NemoChonk checkpoints"));
    }
    let trunk = m.expanduser(raw).map_err(Flow::Raise)?;
    let dir = m.fs(&trunk);
    let exact = m.s.env("CRUCIBLE_EXACT");
    if let Some(fault) = crate::cli::nemochonk::trunk_option_fault(&trunk, &dir, exact.as_deref()) {
        return Err(m.error(&fault));
    }
    Ok(normalize_path(&dir.to_string_lossy()))
}

/// Validate `--draft-overlay` and `--draft-overlay-sha256` against family support, exact mode,
/// MTP window, DSpark config, symlink refusal, and digest format.
pub(in crate::cli) fn validate_draft_overlay_preflight(
    family: FamilyId,
    ckpt: &Path,
    overlay_path: Option<&Path>,
    overlay_raw_valid: bool,
    sha_raw: Option<&str>,
    mtp_window: Option<i64>,
    exact: bool,
) -> Result<(Option<String>, Option<String>), String> {
    let caps = family.caps();
    let is_dsv41 = family.uma_policy().sizing == UmaSizing::DeepseekV41;
    let overlay = if let Some(path) = overlay_path {
        if !caps.supports_draft_overlay {
            let supported = format_family_list(|c| c.supports_draft_overlay);
            return Err(format!("--draft-overlay is only supported for {supported} checkpoints"));
        }
        if exact && !is_dsv41 {
            return Err("--draft-overlay is disabled in exact mode (CRUCIBLE_EXACT=1)".into());
        }
        if is_dsv41 {
            let cfg = formats::deepseekv41_config(ckpt)?;
            if cfg.num_nextn_predict_layers <= 0 {
                return Err(
                    "--draft-overlay requires a DeepSeek-V4.1 checkpoint with num_nextn_predict_layers > 0".into(),
                );
            }
        }
        if mtp_window == Some(0) {
            return Err("--draft-overlay cannot be combined with --mtp-window 0".into());
        }
        if !overlay_raw_valid {
            return Err("--draft-overlay must be a valid file path".into());
        }
        if is_dsv41 && std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!("--draft-overlay must be a regular file, not a symbolic link: {}", path.display()));
        }
        if !path.is_file() {
            return Err(format!("--draft-overlay must be an existing file: {}", path.display()));
        }
        Some(normalize_path(&path.to_string_lossy()))
    } else {
        None
    };
    let sha = if let Some(raw) = sha_raw {
        if !caps.supports_draft_overlay {
            let supported = format_family_list(|c| c.supports_draft_overlay);
            return Err(format!("--draft-overlay-sha256 is only supported for {supported} checkpoints"));
        }
        if overlay.is_none() {
            return Err("--draft-overlay-sha256 requires --draft-overlay PATH".into());
        }
        if raw.len() != 64 || !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("--draft-overlay-sha256 must be 64 hexadecimal characters".into());
        }
        Some(raw.to_ascii_lowercase())
    } else {
        None
    };
    Ok((overlay, sha))
}

fn validate_nemo_overlay_and_trunk<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    family_id: FamilyId,
    ckpt: &Path,
) -> Result<(), Early> {
    let caps = family_id.caps();
    let (overlay_fs, overlay_valid) = match args.str("draft_overlay") {
        Some(overlay_raw) if caps.supports_draft_overlay => {
            let overlay = m.expanduser(&overlay_raw).map_err(Flow::Raise)?;
            let valid = !overlay.is_empty() && overlay.len() <= 4096 && !overlay.chars().any(char::is_control);
            (Some(m.fs(&overlay)), valid)
        }
        Some(overlay_raw) => (Some(PathBuf::from(overlay_raw)), true),
        None => (None, true),
    };
    let exact = m.s.env("CRUCIBLE_EXACT").as_deref().map(str::trim) == Some("1");
    let (overlay_norm, sha_norm) = validate_draft_overlay_preflight(
        family_id,
        ckpt,
        overlay_fs.as_deref(),
        overlay_valid,
        args.str("draft_overlay_sha256").as_deref(),
        args.int("mtp_window"),
        exact,
    )
    .map_err(|msg| m.error(&msg))?;
    if let Some(norm) = overlay_norm {
        args.set("draft_overlay", Arg::Str(norm));
    }
    if let Some(norm) = sha_norm {
        args.set("draft_overlay_sha256", Arg::Str(norm));
    }
    if let Some(raw) = args.str("trunk") {
        let trunk = check_trunk(m, &raw, family_id.startup_policy().accepts_trunk_options)?;
        args.set("trunk", Arg::Str(trunk));
    }
    Ok(())
}

/// Store the absolute path of the sidecar option KEY in ARGS, and return it.
fn resolve_sidecar<S: Startup>(m: &mut Main<S>, args: &mut Args, key: &str) -> Result<Option<String>, Early> {
    let Some(raw) = args.str(key) else { return Ok(None) };
    let flag = format!("--{}", key.replace('_', "-"));
    if raw.is_empty() || raw.starts_with("--") || raw.chars().any(char::is_control) {
        return Err(m.error(&format!("{flag} requires a valid path")));
    }
    let expanded = m.expanduser(&raw).map_err(Flow::Raise)?;
    let path = normalize_path(&m.fs(&expanded).to_string_lossy());
    if path.len() > 4096 {
        return Err(m.error(&format!("{flag} path exceeds 4096 bytes")));
    }
    args.set(key, Arg::Str(path.clone()));
    Ok(Some(path))
}

/// Check the layout, fill in the slot options, and return the engine options of the sidecars.
fn configure_nemochonk_startup<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    ckpt: &Path,
) -> Result<Vec<String>, Early> {
    if let Some(dflash_raw) = args.str("dflash") {
        let dflash = m.expanduser(&dflash_raw).map_err(Flow::Raise)?;
        if dflash.is_empty() || dflash.len() > 4096 || dflash.chars().any(char::is_control) {
            return Err(m.error("--dflash must be an existing directory"));
        }
        let dflash_fs = m.fs(&dflash);
        if !dflash_fs.is_dir() {
            return Err(m.error("--dflash must be an existing directory"));
        }
        args.set("dflash", Arg::Str(normalize_path(&dflash_fs.to_string_lossy())));
    }
    for key in ["mtp", "vision_tower"] {
        resolve_sidecar(m, args, key)?;
    }
    // Direct crucible-server starts bypass zero_config. Check the final options and current free memory too.
    let meminfo = std::fs::read_to_string("/proc/meminfo").map_err(|e| m.error(&format!("/proc/meminfo: {e}")))?;
    let host = crate::cli::nemochonk::host_from_meminfo(&meminfo).map_err(|msg| m.error(&msg))?;
    let host = crate::cli::uma_fit::cap_host(host, Path::new("/proc"), Path::new("/sys"));
    let layout = crate::cli::nemochonk::preflight(ckpt, args, &host).map_err(|msg| m.error(&msg))?;
    if layout.vision_degraded {
        m.say(formats::VISION_DEGRADED_NOTE);
    }
    args.set("vision", Arg::Bool(layout.vision));
    args.set("host_reserve_mib", Arg::Int(layout.reserve));
    args.set("ctx", Arg::Int(layout.ctx));
    args.set("streams", Arg::Int(layout.streams));
    if args.int("conversation_cache_mib").is_none() {
        args.set("conversation_cache_mib", Arg::Int(layout.cache));
    }
    args.set("prefill", Arg::Int(crate::cli::nemochonk::PREFILL));
    args.set("slot_checkpoints", Arg::None);
    Ok(layout.flash.map_or_else(Vec::new, |sidecars| set_flash_options(m, args, &sidecars)))
}

/// Store what a Flash plan loads in ARGS for the later steps, and return the engine options.
pub(super) fn set_flash_options<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    sidecars: &crate::cli::nemochonk::flash::Sidecars,
) -> Vec<String> {
    if !sidecars.has_draft {
        if args.int("mtp_window") != Some(0) {
            m.say("crucible: this checkpoint has no MTP draft. Give the file with --mtp to use speculative decoding.");
        }
        args.set("mtp_window", Arg::Int(0));
    }
    // The vision setup trusts this path, so it must name only a tower that the plan loads.
    args.set("vision_tower", sidecars.vision_tower.clone().map_or(Arg::None, Arg::Str));
    if args.str("model_name").as_deref() == crate::cli::nemochonk::FAMILY.caps().default_model_name {
        args.set("model_name", Arg::Str(crate::cli::nemochonk::flash::MODEL_NAME.into()));
    }
    sidecars.engine_options()
}

fn configure_hy4_startup<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    k4mc: bool,
    engram: Option<String>,
    view: Option<String>,
) -> Result<Vec<String>, Early> {
    let mut hy4_engine_options = Vec::new();
    if k4mc {
        let Some(engram) = engram else {
            return Err(m.error("a K4-MC pack has no Engram tables: give --hy4-engram <the kusuriya pack folder>"));
        };
        hy4_engine_options = vec![
            "--view".into(),
            view.unwrap_or_else(|| formats::K4MC_VIEWS[0].into()),
            "--engram".into(),
            engram,
        ];
    }
    let set = |d: &str| !args.get(d).is_none();
    let refused = [
        ("--conversation-cache-mib", args.int("conversation_cache_mib").is_some_and(|v| v != 0)),
        ("--short-streams", args.int("short_streams").is_some_and(|v| v != 0)),
        ("--fit", set("fit")),
        ("--memory-reserve-gib", set("memory_reserve_gib")),
        ("--admission-reserve-mib", set("admission_reserve_mib")),
        ("--prompt-cache-ram-margin-gib", set("prompt_cache_ram_margin_gib")),
        ("--draft-blocks", set("draft_blocks")),
        ("--draft-capture", set("draft_capture")),
    ];
    for (flag, used) in refused {
        if used {
            return Err(m.error(&format!(
                "{flag} is an option of the Flash-Next engine; the Hy4-flash engine (step a) runs one slot with spec 0 and \
                 no conversation cache"
            )));
        }
    }
    if !matches!(args.int("streams"), None | Some(1)) {
        return Err(m.error("the Hy4-flash engine runs one slot (step a): use --streams 1"));
    }
    Ok(hy4_engine_options)
}

fn configure_hy4flash<S: Startup>(
    m: &mut Main<S>, args: &mut Args, ckpt: &Path, options: &mut Vec<String>,
) -> Result<crate::cli::memory_fit::hy4flash::Arena, Early> {
    use crate::cli::memory_fit::hy4flash::RESERVE_MIB;
    for (key, flag) in [("mtp", "--mtp"), ("engram_dir", "--engram-dir")] {
        if let Some(path) = resolve_sidecar(m, args, key)? {
            options.extend([flag.into(), path]);
        }
    }
    let window = formats::hy4flash_window(ckpt, args);
    let mut arena = formats::hy4flash_arena(ckpt, args, window).map_err(|msg| m.error(&msg))?;
    arena.exact = m.s.env("CRUCIBLE_EXACT").as_deref() == Some("1");
    arena.head_screen = m.s.env("CRUCIBLE_HEAD_SCREEN").as_deref() != Some("0");
    args.set("prefill", Arg::Int(arena.prefill as i64));
    if args.int("conversation_cache_mib").is_none() {
        args.set("conversation_cache_mib", Arg::Int(0));
    }
    if args.int("host_reserve_mib").is_none() && args.int("memory_reserve_gib").is_none() {
        args.set("host_reserve_mib", Arg::Int(RESERVE_MIB));
    }
    if arena.pooled != 0 {
        options.extend(["--kv-pool-tokens".into(), arena.pooled.to_string()]);
    }
    if args.int("kv_pages_per_segment").is_some() {
        options.extend(["--kv-pages-per-segment".into(), arena.pps.to_string()]);
    }
    if let Some(tier) = args.str("kv_tier") {
        options.extend(["--kv-tier".into(), if arena.exact { "bf16".into() } else { tier }]);
    }
    Ok(arena)
}

pub(super) fn hy4_start<S: Startup>(m: &mut Main<S>, args: &mut Args) -> Result<Family, Early> {
    m.s.set_engine_explicit(!args.get("engine").is_none());
    let build = m.s.root().join("build/engine");
    let checkpoint = args.str("checkpoint").unwrap_or_default();
    let ckpt = m.fs(&checkpoint);
    let family_id = detect_family(&ckpt);
    let caps = family_id.caps();
    let policy = family_id.startup_policy();
    // Direct crucible-server starts bypass zero_config. Resolve omitted --mtp-window from the family table.
    if args.int("mtp_window").is_none() {
        let window = if policy.setup == StartupSetup::Dfly { formats::hy4flash_window(&ckpt, args) } else { caps.default_mtp_window };
        args.set("mtp_window", Arg::Int(window));
    }
    let k4mc = formats::is_k4mc(&ckpt);
    let engram = args.str("hy4_engram");
    let view = args.str("hy4_view");
    if (engram.is_some() || view.is_some()) && !(k4mc && policy.accepts_pack_options) {
        return Err(
            m.error("--hy4-engram and --hy4-view are for a K4-MC pack (crucible_pack.json format hy4-exl3-mc) only")
        );
    }
    validate_nemo_overlay_and_trunk(m, args, family_id, &ckpt)?;
    // Parse family-specific config.json before applying engine/name defaults.
    let native_positions = family_id.read_max_positions(&ckpt).map_err(|msg| m.error(&msg))?;
    validate_family_flags(family_id, args).map_err(|msg| m.error(&msg))?;
    if args.str("lora").is_some() && !(caps.uses_nano_lora() && crate::cli::nemochonk::is_flash(&ckpt)) {
        super::config::resolve_lora_path(m, args)?;
    }
    args.normalize_streams(family_id, m.s.env_os("CRUCIBLE_LOOP_ADAPTER").is_some()).map_err(|msg| m.error(msg))?;
    let path_text = |p: PathBuf| normalize_path(&p.to_string_lossy());
    if args.get("engine").is_none() {
        args.set("engine", Arg::Str(path_text(build.join(caps.engine_binary))));
    }
    if args.str("model_name").unwrap_or_default().is_empty() {
        if let Some(default_name) = caps.default_model_name {
            args.set("model_name", Arg::Str(default_name.into()));
        }
    }
    let mut hy4_engine_options = vec![];
    let mut hy4flash = None;
    match policy.setup {
        StartupSetup::Dfly => {
            hy4flash = Some(configure_hy4flash(m, args, &ckpt, &mut hy4_engine_options)?);
        }
        StartupSetup::CheckedLayout => hy4_engine_options = configure_nemochonk_startup(m, args, &ckpt)?,
        StartupSetup::RoutedPrefill => {
            if let Some(rows) = args.int("prefill") {
                let env = m.s.env("CRUCIBLE_MOE_TOP_K");
                let k = crate::cli::moe_fit::routing_k(args.int("moe_top_k"), env.as_deref());
                args.set("prefill", Arg::Int(crate::cli::moe_fit::inkling_prefill(rows, k)));
            }
        }
        StartupSetup::SingleSlot => {
            hy4_engine_options = configure_hy4_startup(m, args, k4mc, engram, view)?;
        }
        StartupSetup::Common => {}
    }
    Ok(Family { model: family_id, hy4_engine_options, native_positions, hy4flash })
}
