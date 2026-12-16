//! Zero-config orchestration for the unified `crucible` CLI (Pillar 2 M3b):
//! - `crucible serve`: HF repo resolution, automatic `CRUCIBLE_PLE_HOST=1`, native `mtp_fc_hidden_bf16.safetensors`
//!   fetch with SHA-256 verification (`--offline` opt-out), and 96 GB / 128 GB Strix Halo UMA auto-fit.
//! - `crucible setup`: machine/ROCm/plugin inspection (`--check`) and pinned ROCm runtime bootstrap.
//! - `crucible pull`: native Hugging Face Hub checkpoint download.
//! - `crucible fetch-mtp`: standalone native Qwen4 BF16 MTP sidecar fetch or `--from-local` extraction.
use super::argparse::Kind;
use super::formats;
use super::hf_hub::{self, HfOptions};
use super::memory_fit;
use super::mtp_fetch::{self, MtpFetchOptions};
use super::options;
use super::plugin_link;
use super::rocm_setup;
use super::run::CTX_DEFAULT;
use super::uma_fit::{self, HostMemory};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Zero-argument flags derived directly from `cli::options::parser(...)` (so `scan_serve_argv` can never drift from
/// `cli::run`'s real argparse table) plus the `crucible`-only pre-flight flags.
fn zero_arg_flags() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut set: HashSet<String> = options::parser("crucible", "", 80)
            .actions
            .into_iter()
            .filter(|a| !matches!(a.kind, Kind::Store | Kind::Append))
            .flat_map(|a| a.option_strings)
            .collect();
        for extra in ["--offline", "--no-auto-fit", "--no-auto-mtp"] {
            set.insert(extra.to_string());
        }
        set
    })
}

#[derive(Clone, Debug, Default)]
pub struct PreFlightFlags {
    pub offline: bool,
    pub no_auto_fit: bool,
    pub no_auto_mtp: bool,
    pub help_or_version: bool,
    pub serial: bool,
    pub has_streams: bool,
    pub explicit_streams: Option<i64>,
    pub has_ctx: bool,
    pub explicit_ctx: Option<i64>,
    pub has_short_streams: bool,
    pub explicit_short_streams: Option<i64>,
    pub has_short_ctx: bool,
    pub explicit_short_ctx: Option<i64>,
    pub has_cache_mib: bool,
    pub explicit_cache_mib: Option<i64>,
    pub has_host_reserve: bool,
    pub explicit_host_reserve_mib: Option<i64>,
    pub has_dflash: bool,
}

#[derive(Clone, Debug)]
pub struct PreparedServe {
    pub argv: Vec<String>,
    pub set_ple_host: bool,
    pub notes: Vec<String>,
}

fn flag_name(arg: &str) -> &str {
    arg.split_once('=').map(|(k, _)| k).unwrap_or(arg)
}

fn flag_inline_val(arg: &str) -> Option<&str> {
    arg.split_once('=').map(|(_, v)| v)
}

fn is_help_or_version_flag(name: &str) -> bool {
    name == "-h"
        || (name.len() >= 4 && "--help".starts_with(name))
        || (name.len() >= 4 && "--version".starts_with(name))
}

/// Strip `crucible`-only zero-config flags (`--offline`, `--no-auto-fit`, `--no-auto-mtp`) from `serve` argv (where
/// `argv[0]` is program name and `argv[1..]` are `serve` args), returning `(filtered_argv, checkpoint_index, flags)`.
pub fn scan_serve_argv(argv: &[String]) -> (Vec<String>, Option<usize>, PreFlightFlags) {
    let bool_flags = zero_arg_flags();
    let mut out = Vec::with_capacity(argv.len());
    let mut flags = PreFlightFlags::default();
    let mut ckpt_idx: Option<usize> = None;
    if let Some(prog) = argv.first() {
        out.push(prog.clone());
    }
    let mut i = 1;
    let mut after_double_dash = false;
    while i < argv.len() {
        let arg = &argv[i];
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            out.push(arg.clone());
            i += 1;
            continue;
        }
        if !after_double_dash && arg.starts_with('-') {
            let name = flag_name(arg);
            let inline = flag_inline_val(arg);
            match name {
                "--offline" => {
                    flags.offline = true;
                    i += 1;
                    continue;
                }
                "--no-auto-fit" => {
                    flags.no_auto_fit = true;
                    i += 1;
                    continue;
                }
                "--no-auto-mtp" => {
                    flags.no_auto_mtp = true;
                    i += 1;
                    continue;
                }
                n if is_help_or_version_flag(n) => flags.help_or_version = true,
                "--serial" => flags.serial = true,
                "--streams" => {
                    flags.has_streams = true;
                    flags.explicit_streams = inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
                }
                "--ctx" => {
                    flags.has_ctx = true;
                    flags.explicit_ctx = inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
                }
                "--short-streams" => {
                    flags.has_short_streams = true;
                    flags.explicit_short_streams =
                        inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
                }
                "--short-ctx" => {
                    flags.has_short_ctx = true;
                    flags.explicit_short_ctx =
                        inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
                }
                "--conversation-cache-mib" => {
                    flags.has_cache_mib = true;
                    flags.explicit_cache_mib = inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
                }
                "--host-reserve-mib" => {
                    flags.has_host_reserve = true;
                    flags.explicit_host_reserve_mib =
                        inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
                }
                "--dflash" => flags.has_dflash = true,
                _ => {}
            }
            out.push(arg.clone());
            // Advance over the separate value token if this flag takes an argument and did not use `--flag=value`.
            if inline.is_none() && !bool_flags.contains(name) {
                if let Some(next) = argv.get(i + 1) {
                    out.push(next.clone());
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if ckpt_idx.is_none() {
            ckpt_idx = Some(out.len());
        }
        out.push(arg.clone());
        i += 1;
    }
    (out, ckpt_idx, flags)
}

/// True when Qwen4 automatic `CRUCIBLE_PLE_HOST=1` should activate (checkpoint is Qwen4 with
/// `ngram_embedding.safetensors` and the user did not explicitly set `CRUCIBLE_PLE_HOST`).
pub fn should_auto_ple_host(checkpoint: &Path, existing_ple_env: Option<&str>) -> bool {
    if existing_ple_env.is_some_and(|v| !v.is_empty()) {
        return false;
    }
    formats::is_qwen4_moe(checkpoint) && super::uma_fit::has_ple_sidecar(checkpoint)
}

/// Run the M3b zero-config pre-flight on `serve` argv using injectable host memory, env, and fetch options.
/// Does NOT mutate process environment itself; returns `set_ple_host: true` so the caller sets `CRUCIBLE_PLE_HOST=1`
/// on the single-threaded startup path before `NativeStartup::new`.
pub fn prepare_serve_with(
    argv: &[String],
    existing_ple_env: Option<&str>,
    host: &HostMemory,
    hf_opts: &HfOptions,
    mtp_opts: &MtpFetchOptions,
) -> Result<PreparedServe, String> {
    let (mut out, ckpt_idx, flags) = scan_serve_argv(argv);
    if flags.help_or_version {
        return Ok(PreparedServe { argv: out, set_ple_host: false, notes: vec![] });
    }
    let Some(idx) = ckpt_idx else {
        return Ok(PreparedServe { argv: out, set_ple_host: false, notes: vec![] });
    };
    let mut notes = Vec::new();

    // 1. Native Hugging Face repo resolution (<org>/<repo>[@<rev>])
    if let Some(spec) = hf_hub::parse_repo_spec(&out[idx]) {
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

    let is_inkling2 = formats::is_inkling2(&ckpt);
    let is_glm5next = formats::is_glm5next(&ckpt);
    let is_deepseekv41 = formats::is_deepseekv41(&ckpt);

    // 3. Native Rust Qwen4 mtp_fc_hidden_bf16.safetensors fetch (not applicable to Inkling 2, GLM-5.3-Flash, or DeepSeek-V4.1)
    if !flags.no_auto_mtp && !flags.has_dflash && !is_inkling2 && !is_glm5next && !is_deepseekv41 {
        let mut m_opts = mtp_opts.clone();
        m_opts.offline = m_opts.offline || flags.offline;
        if let Some(applied) = mtp_fetch::ensure_mtp_patch(&ckpt, &m_opts)? {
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
        } else if formats::is_qwen4_moe(&ckpt)
            && !ckpt.join(mtp_fetch::OUTPUT_NAME).is_file()
            && mtp_fetch::has_quantized_mtp_fc_hidden(&ckpt)
            && matches!(mtp_fetch::probe_mtp_revision(&ckpt), mtp_fetch::MtpRevisionProbe::Unknown)
        {
            notes.push(format!(
                "crucible: unrecognized Qwen4 MTP weights; skipping automatic {} fetch.",
                mtp_fetch::OUTPUT_NAME
            ));
        }
    }

    // Carry the same resolved window through layout selection, engine startup and HTTP defaults.
    let qwen4 = formats::is_qwen4(&ckpt);
    // Use the serve parser for abbreviations, repeated flags and integers such as 4_096.
    let Ok(parsed) = options::parser("crucible", "", 80).parse_args(&out[1..]) else {
        // Native serve prints its own usage and exits before loading anything.
        return Ok(PreparedServe { argv: out, set_ple_host, notes });
    };
    let parsed = options::Args(parsed);
    let explicit_window = parsed.int("mtp_window");
    let window = explicit_window.unwrap_or_else(|| crate::request::default_mtp_window(qwen4));
    if !(0..=crate::api::MAX_MTP_WINDOW).contains(&window) {
        return Err(format!("--mtp-window must be in [0,{}]", crate::api::MAX_MTP_WINDOW));
    }
    let explicit_margin = parsed.int("prompt_cache_ram_margin_gib");
    if explicit_margin.is_some_and(|g| !(0..=crate::sched::slot_lru::MAX_PROMPT_CACHE_RAM_MARGIN_GIB).contains(&g)) {
        return Err(format!(
            "--prompt-cache-ram-margin-gib must be in [0,{}]",
            crate::sched::slot_lru::MAX_PROMPT_CACHE_RAM_MARGIN_GIB
        ));
    }
    if explicit_window.is_none() && (qwen4 || is_glm5next || formats::is_flashnext(&ckpt)) {
        out.splice(1..1, ["--mtp-window".into(), window.to_string()]);
    }

    // 4. 96 GB / 128 GB Strix Halo UMA auto-fit for omitted layout flags (inserted before `--` at index 1).
    if !flags.no_auto_fit && !flags.serial {
        // The native parser resolves abbreviations, repeated flags and Python integer syntax.
        let mut flags = flags;
        flags.explicit_ctx = parsed.int("ctx");
        flags.explicit_streams = parsed.int("streams");
        flags.explicit_cache_mib = parsed.int("conversation_cache_mib");
        flags.explicit_host_reserve_mib = parsed.int("host_reserve_mib");
        flags.has_ctx = flags.explicit_ctx.is_some();
        flags.has_streams = flags.explicit_streams.is_some();
        flags.has_cache_mib = flags.explicit_cache_mib.is_some();
        flags.has_host_reserve = flags.explicit_host_reserve_mib.is_some();
        // The parser supplies zero for omitted short-slot flags, unlike the four fields above.
        flags.explicit_short_ctx = parsed.int("short_ctx").filter(|&n| flags.has_short_ctx || n != 0);
        flags.explicit_short_streams = parsed.int("short_streams").filter(|&n| flags.has_short_streams || n != 0);
        flags.has_short_ctx = flags.explicit_short_ctx.is_some();
        flags.has_short_streams = flags.explicit_short_streams.is_some();
        let dtype = parsed.str("kv_cache_dtype");
        let moe = super::moe_fit::MoeFit::resolve(
            parsed.int("moe_top_k"),
            parsed.int("prefill"),
            parsed.str("dflash").is_some(),
        );
        let (fp, storage, moe) = uma_fit::measure_checkpoint_for_window(&ckpt, window, dtype.as_deref(), moe);
        let run = memory_fit::GlmRun {
            prefill: moe.prefill.unwrap_or(0),
            mtp: window != 0,
            vision: parsed.flag("vision"),
            ..Default::default()
        };
        if let Some(rec) = uma_fit::recommend_with_run(host, &fp, ple_host_active, run, moe) {
            let inject_ctx = !flags.has_ctx && !(flags.has_short_ctx && rec.ctx < CTX_DEFAULT);
            // Check the final layout, including the smallest fallback when no candidate fits.
            if fp.is_deepseekv41 {
                if let (Some(budget), Some(ref cfg)) = (uma_fit::glm5next_budget_bytes(host), &fp.deepseekv41_config) {
                    let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                    let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                    let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                    let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                    let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                    let eff_reserve_mib = flags.explicit_host_reserve_mib.unwrap_or(rec.host_reserve_mib);
                    let reserve_bytes = (eff_reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
                    if eff_ctx > cfg.max_position_embeddings {
                        return Err(format!(
                            "DeepSeek-V4.1 requested --ctx {eff_ctx} exceeds max_position_embeddings {}",
                            cfg.max_position_embeddings
                        ));
                    }
                    if eff_short_streams < 0 || (eff_short_streams > 0 && eff_short_streams >= eff_streams) {
                        return Err(format!(
                            "DeepSeek-V4.1 --short-streams {eff_short_streams} must be in 0..{eff_streams}"
                        ));
                    }
                    if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx >= eff_ctx) {
                        return Err(format!(
                            "DeepSeek-V4.1 --short-ctx {eff_short_ctx} must be in 1..{eff_ctx} when --short-streams > 0"
                        ));
                    }
                    if run.vision && !cfg.has_vision {
                        return Err(format!("DeepSeek-V4.1 --vision: {}", crate::vision::DEEPSEEKV41_TOWER_MISSING));
                    }
                    if fp.weights_bytes > 0 {
                        let full_streams = eff_streams - eff_short_streams;
                        if let Err(need) = memory_fit::deepseekv41_layout_fits_uma_with_vision(
                            budget,
                            fp.weights_bytes,
                            reserve_bytes,
                            cfg,
                            full_streams,
                            eff_ctx,
                            eff_short_streams,
                            eff_short_ctx,
                            eff_cache,
                            run.prefill,
                            run.mtp && cfg.num_nextn_predict_layers > 0,
                            run.vision,
                        ) {
                            if need == u64::MAX {
                                return Err(format!(
                                    "DeepSeek-V4.1 UMA memory fit refused: layout parameters out of range \
                                     ({eff_streams} streams, ctx {eff_ctx}, prefill {}). \
                                     Use --streams 1..8 and --prefill <= 4096.",
                                    run.prefill
                                ));
                            }
                            return Err(format!(
                                "DeepSeek-V4.1 UMA memory fit refused: {full_streams} full x {eff_ctx} ctx + \
                                 {eff_short_streams} short x {eff_short_ctx} ctx + {eff_cache} MiB cache + \
                                 {eff_reserve_mib} MiB reserve needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                                 Lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                                need as f64 / (1u64 << 30) as f64,
                                budget as f64 / (1u64 << 30) as f64,
                                host.class.label()
                            ));
                        }
                    }
                }
            }
            if fp.is_glm5next {
                if let (Some(budget), Some(ref cfg)) = (uma_fit::glm5next_budget_bytes(host), &fp.glm5next_config) {
                    let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                    let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                    let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                    let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                    let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                    let eff_reserve_mib = flags.explicit_host_reserve_mib.unwrap_or(rec.host_reserve_mib);
                    let reserve_bytes = (eff_reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
                    if eff_ctx > cfg.max_position_embeddings {
                        return Err(format!(
                            "GLM-5.3-Flash requested --ctx {eff_ctx} exceeds max_position_embeddings {}",
                            cfg.max_position_embeddings
                        ));
                    }
                    if eff_short_streams < 0 || (eff_short_streams > 0 && eff_short_streams >= eff_streams) {
                        return Err(format!(
                            "GLM-5.3-Flash --short-streams {eff_short_streams} must be in 0..{eff_streams}"
                        ));
                    }
                    if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx >= eff_ctx) {
                        return Err(format!(
                            "GLM-5.3-Flash --short-ctx {eff_short_ctx} must be in 1..{eff_ctx} when --short-streams > 0"
                        ));
                    }
                    if fp.weights_bytes > 0 {
                        let full_streams = eff_streams - eff_short_streams;
                        if let Err(need) = memory_fit::glm5next_layout_fits_uma(
                            budget,
                            fp.weights_bytes,
                            reserve_bytes,
                            cfg,
                            full_streams,
                            eff_ctx,
                            eff_short_streams,
                            eff_short_ctx,
                            eff_cache,
                            run,
                        ) {
                            return Err(format!(
                                "GLM-5.3-Flash UMA memory fit refused: {full_streams} full x {eff_ctx} ctx + \
                                 {eff_short_streams} short x {eff_short_ctx} ctx + {eff_cache} MiB cache + \
                                 {eff_reserve_mib} MiB reserve needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                                 Lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                                need as f64 / (1u64 << 30) as f64,
                                budget as f64 / (1u64 << 30) as f64,
                                host.class.label()
                            ));
                        }
                    }
                }
            }
            if fp.is_inkling2
                && (flags.has_streams
                    || flags.has_ctx
                    || flags.has_cache_mib
                    || flags.has_host_reserve
                    || flags.has_short_streams
                    || flags.has_short_ctx)
            {
                if let (Some(budget), Some(ref cfg)) = (uma_fit::effective_budget_bytes(host), &fp.inkling2_config) {
                    let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                    let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                    let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                    let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                    let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                    let eff_reserve_mib = flags.explicit_host_reserve_mib.unwrap_or(rec.host_reserve_mib);
                    let reserve_bytes = (eff_reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
                    if eff_ctx > cfg.max_position_embeddings {
                        return Err(format!(
                            "Inkling 2 requested --ctx {eff_ctx} exceeds model_max_length {}",
                            cfg.max_position_embeddings
                        ));
                    }
                    if eff_short_streams < 0 || eff_short_streams > eff_streams {
                        return Err(format!(
                            "Inkling 2 --short-streams {eff_short_streams} out of range for --streams {eff_streams}"
                        ));
                    }
                    if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx > eff_ctx) {
                        return Err(format!(
                            "Inkling 2 --short-ctx {eff_short_ctx} must be in 1..={eff_ctx} when --short-streams > 0"
                        ));
                    }
                    if fp.weights_bytes > 0 {
                        let full_streams = eff_streams - eff_short_streams;
                        let dflash_bytes: u64 = if let Some(dir) = parsed.str("dflash") {
                            let st_bytes = std::fs::metadata(Path::new(&dir).join("model.safetensors"))
                                .map(|m| m.len())
                                .unwrap_or(1_000_000_000);
                            st_bytes
                                .saturating_add(160 * (1u64 << 20))
                                .saturating_add((eff_streams.max(1) as u64).saturating_mul(40 * (1u64 << 20)))
                        } else {
                            0
                        };
                        if let Err(need) = memory_fit::inkling2_layout_fits_uma(
                            budget,
                            fp.weights_bytes.saturating_add(dflash_bytes),
                            reserve_bytes
                                .saturating_add(fp.head_screen_bytes)
                                .saturating_add(moe.inkling_workspace(eff_streams, run.exact)),
                            cfg,
                            full_streams,
                            eff_ctx,
                            eff_short_streams,
                            eff_short_ctx,
                            eff_cache,
                            cfg.has_mtp,
                        ) {
                            return Err(format!(
                                "Inkling 2 UMA memory fit refused: {full_streams} full x {eff_ctx} ctx + \
                                 {eff_short_streams} short x {eff_short_ctx} ctx + {eff_cache} MiB cache + \
                                 {eff_reserve_mib} MiB reserve needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                                 Lower --streams/--ctx/--conversation-cache-mib or pass --no-auto-fit.",
                                need as f64 / (1u64 << 30) as f64,
                                budget as f64 / (1u64 << 30) as f64,
                                host.class.label()
                            ));
                        }
                    }
                }
            }
            let inject_short = rec.short_streams > 0
                && !flags.has_streams
                && !flags.has_ctx
                && !flags.has_short_streams
                && !flags.has_short_ctx;
            let mut chosen_cache_mib = rec.conversation_cache_mib;
            let mut chosen_reserve_mib = rec.host_reserve_mib;
            let mut ple_margin_note: Option<String> = None;
            if ple_host_active && fp.ple_bytes > 0 && !flags.has_dflash && !fp.is_deepseekv41 {
                let eff_streams = flags.explicit_streams.unwrap_or(rec.streams).max(0);
                let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                // Only charge short slots when the final argv requests them. Fixed state and bounded
                // MTP do not scale with context. SlotContext adds one verify span to each short slot.
                let short = if inject_short { rec.short_streams } else { flags.explicit_short_streams.unwrap_or(0) };
                let short_ctx = if inject_short { rec.short_ctx } else { flags.explicit_short_ctx.unwrap_or(0) };
                let full_ctx = eff_ctx.clamp(1, crate::rope::ROPE_MAX_POSITIONS);
                let short_ctx = short_ctx.clamp(0, full_ctx) + crate::sched::batch::PASS_ROWS;
                let short = short.clamp(0, eff_streams);
                let full = eff_streams - short;
                let slots_bytes = (full as u64)
                    .saturating_mul(storage.serve_slot_bytes(fp.is_qwen4, full_ctx, full_ctx))
                    .saturating_add(
                        (short as u64).saturating_mul(storage.serve_slot_bytes(fp.is_qwen4, short_ctx, full_ctx)),
                    );
                let fixed = fp.weights_bytes.saturating_add(moe.stage_bytes(fp.is_qwen4));
                let available_for_cache_and_reserve_mib = uma_fit::effective_budget_bytes(host)
                    .map(|budget| budget.saturating_sub(fixed).saturating_sub(slots_bytes) / (1u64 << 20));
                let margin_gib =
                    explicit_margin.unwrap_or(crate::sched::slot_lru::DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB);
                let req_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                let req_reserve = flags.explicit_host_reserve_mib.unwrap_or(rec.host_reserve_mib);
                let dec = crate::sched::slot_lru::guard_prompt_cache_ram_margin(
                    crate::sched::slot_lru::PromptCacheRamMarginRequest {
                        available_for_cache_and_reserve_mib,
                        requested_cache_mib: req_cache,
                        host_reserve_mib: req_reserve,
                        explicit_host_reserve: flags.has_host_reserve,
                        ple_host_streaming: true,
                        prompt_cache_ram_margin_gib: margin_gib,
                        explicit_margin: explicit_margin.is_some(),
                    },
                );
                if !flags.has_cache_mib {
                    chosen_cache_mib = dec.effective_cache_mib;
                }
                if !flags.has_host_reserve {
                    chosen_reserve_mib = dec.effective_host_reserve_mib;
                }
                if dec.clamped_cache || dec.raised_reserve {
                    let eff_cache = if flags.has_cache_mib { req_cache } else { chosen_cache_mib };
                    let eff_reserve = if flags.has_host_reserve && explicit_margin.is_none() {
                        req_reserve
                    } else {
                        dec.effective_host_reserve_mib
                    };
                    if eff_cache > 0 {
                        ple_margin_note = Some(format!(
                            "crucible: PLE page-cache RAM margin ({margin_gib} GiB): --conversation-cache-mib {eff_cache} --host-reserve-mib {eff_reserve}"
                        ));
                    } else {
                        ple_margin_note = Some(format!(
                            "crucible: PLE page-cache RAM margin ({margin_gib} GiB): --conversation-cache-mib 0"
                        ));
                    }
                }
            }
            let mut injected: Vec<String> = Vec::new();
            let mut applied = Vec::new();
            if !flags.has_streams {
                injected.push("--streams".into());
                injected.push(rec.streams.to_string());
                applied.push(format!("--streams {}", rec.streams));
            }
            // Do not lower --ctx below CTX_DEFAULT when the user explicitly passed --short-ctx.
            if inject_ctx {
                injected.push("--ctx".into());
                injected.push(rec.ctx.to_string());
                applied.push(format!("--ctx {}", rec.ctx));
            }
            if inject_short {
                injected.push("--short-streams".into());
                injected.push(rec.short_streams.to_string());
                injected.push("--short-ctx".into());
                injected.push(rec.short_ctx.to_string());
                applied.push(format!("--short-streams {} --short-ctx {}", rec.short_streams, rec.short_ctx));
            }
            if !flags.has_cache_mib && !flags.has_dflash {
                injected.push("--conversation-cache-mib".into());
                injected.push(chosen_cache_mib.to_string());
                applied.push(format!("--conversation-cache-mib {chosen_cache_mib}"));
                if !flags.has_host_reserve && chosen_cache_mib > 0 {
                    injected.push("--host-reserve-mib".into());
                    injected.push(chosen_reserve_mib.to_string());
                    applied.push(format!("--host-reserve-mib {chosen_reserve_mib}"));
                }
            } else if flags.has_cache_mib
                && !flags.has_host_reserve
                && !flags.has_dflash
                && flags.explicit_cache_mib.is_some_and(|c| c > 0)
                && ple_host_active
                && fp.ple_bytes > 0
                && chosen_reserve_mib > 8192
            {
                injected.push("--host-reserve-mib".into());
                injected.push(chosen_reserve_mib.to_string());
                applied.push(format!("--host-reserve-mib {chosen_reserve_mib}"));
            }
            if let Some(note) = ple_margin_note {
                notes.push(note);
            }
            if !injected.is_empty() {
                let insert_pos = usize::from(!out.is_empty());
                out.splice(insert_pos..insert_pos, injected);
                let wt_gb = fp.weights_bytes as f64 / 1e9;
                notes.push(format!(
                    "crucible: auto-fit ({}, weights {:.1} GB): {}",
                    rec.class.label(),
                    wt_gb,
                    applied.join(" ")
                ));
            }
        }
    }

    Ok(PreparedServe { argv: out, set_ple_host, notes })
}

/// Entrypoint for `crucible serve`: runs zero-config pre-flight and enters `cli::native::serve`.
pub fn run_serve(argv: Vec<String>) -> i32 {
    let (_, _, flags) = scan_serve_argv(&argv);
    if !flags.help_or_version {
        if let Err(err) = super::temp_env::check_process_temp_env() {
            eprintln!("crucible: error: {err}");
            return 2;
        }
    }
    let existing_ple = std::env::var("CRUCIBLE_PLE_HOST").ok();
    let host = uma_fit::probe_host(Path::new("/proc"), Path::new("/sys"));
    let hf_opts = HfOptions::default();
    let mtp_opts = MtpFetchOptions::default();
    let prepared = match prepare_serve_with(&argv, existing_ple.as_deref(), &host, &hf_opts, &mtp_opts) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("crucible: error: {err}");
            return 1;
        }
    };
    for note in &prepared.notes {
        eprintln!("{note}");
    }
    if prepared.set_ple_host {
        // Precondition: still single-threaded prior to NativeStartup::new and plugin dlopen.
        std::env::set_var("CRUCIBLE_PLE_HOST", "1");
    }
    super::native::serve(prepared.argv)
}

/// Entrypoint for `crucible setup [--check] [--dry-run] [--offline] [--dest DIR] [--pin-file PATH]`.
pub fn run_setup(args: &[String]) -> i32 {
    let mut check_only = false;
    let mut dry_run = false;
    let mut offline = false;
    let mut allow_insecure_local = false;
    let mut dest: Option<PathBuf> = None;
    let mut pin_file: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible setup [--check] [--dry-run] [--offline] [--dest DIR] [--pin-file PATH]\n\
                     \n\
                     Check host GPU, memory tier, engine plugins, and install the pinned ROCm runtime when needed."
                );
                return 0;
            }
            "--check" => check_only = true,
            "--dry-run" => dry_run = true,
            "--offline" => offline = true,
            "--allow-insecure-local" => allow_insecure_local = true,
            "--dest" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible setup: --dest requires a directory path");
                    return 2;
                };
                dest = Some(PathBuf::from(v));
                i += 1;
            }
            "--pin-file" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible setup: --pin-file requires a path");
                    return 2;
                };
                pin_file = Some(PathBuf::from(v));
                i += 1;
            }
            other => {
                eprintln!("crucible setup: unknown option {other:?}");
                return 2;
            }
        }
        i += 1;
    }

    let pin_json = match &pin_file {
        Some(path) => match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("crucible setup: cannot read {}: {e}", path.display());
                return 1;
            }
        },
        None => rocm_setup::EMBEDDED_RUNTIME_PIN_JSON.to_string(),
    };
    let pin = match rocm_setup::parse_pin_with_local(&pin_json, allow_insecure_local) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("crucible setup: {e}");
            return 1;
        }
    };

    let dest_base = dest.or_else(rocm_setup::default_user_runtime_dir);
    let repo_root = crate::version::root();
    let exe_path = std::env::current_exe().ok();
    let mut private_bases = Vec::new();
    if let Some(ref db) = dest_base {
        private_bases.push(db.clone());
    }
    private_bases.push(repo_root.join(".crucible").join(rocm_setup::PRIVATE_DIR_NAME));
    if let Some(parent) = exe_path.as_deref().and_then(Path::parent).and_then(Path::parent) {
        private_bases.push(parent.join("share/crucible").join(rocm_setup::PRIVATE_DIR_NAME));
    }
    let ld_env = std::env::var_os("LD_LIBRARY_PATH");
    let rt = rocm_setup::detect_rocm_os(Path::new("/opt/rocm"), ld_env.as_deref(), &private_bases);
    let host = uma_fit::probe_host(Path::new("/proc"), Path::new("/sys"));
    let plugin_env = std::env::var("CRUCIBLE_PLUGIN_DIR").ok();

    println!("Crucible {}", crate::version::binary_version());
    println!(
        "Host memory: {} (MemTotal {} GiB, MemAvailable {} GiB)",
        host.class.label(),
        host.mem_total_kb.map(|k| format!("{:.1}", k as f64 / 1048576.0)).unwrap_or_else(|| "unknown".into()),
        host.mem_available_kb.map(|k| format!("{:.1}", k as f64 / 1048576.0)).unwrap_or_else(|| "unknown".into()),
    );
    println!("KFD GPU targets: {}", if host.kfd_gfx.is_empty() { "none detected".into() } else { host.kfd_gfx.join(", ") });
    println!(
        "ROCm runtime: {} (state={}, version={}, lib={})",
        rt.source,
        rt.state,
        rt.version.as_deref().unwrap_or("unknown"),
        rt.lib.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none".into()),
    );
    println!("Pinned fallback runtime: ROCm {} (HIP {}, {} files)", pin.rocm, pin.hip, pin.members.len());
    for fam in ["qwen4", "flashnext", "hy4", "inkling2", "glm5next", "deepseekv41"] {
        if let Some(p) = plugin_link::find_plugin(fam, plugin_env.as_deref(), exe_path.as_deref()) {
            println!("Plugin {fam}: {}", p.display());
        }
    }
    if let Err(err) = super::temp_env::check_process_temp_env() {
        eprintln!("crucible setup: warning: {err}");
    }

    if check_only {
        return 0;
    }
    if matches!(rt.state, "current" | "tested") && rt.source == "system" {
        println!("System ROCm {} is supported; no private runtime download needed.", rt.version.as_deref().unwrap_or(""));
        return 0;
    }
    let Some(dest_base) = dest_base else {
        eprintln!("crucible setup: cannot determine install folder (set HOME, XDG_DATA_HOME, or pass --dest DIR)");
        return 1;
    };
    if rocm_setup::installed_ok(&dest_base, &pin) {
        println!("Private ROCm {} runtime is already installed in {}.", pin.rocm, dest_base.display());
        return 0;
    }
    if dry_run {
        println!(
            "Dry run: would download ROCm {} ({:.1} MiB) into {}.",
            pin.rocm,
            pin.download_bytes as f64 / (1u64 << 20) as f64,
            dest_base.display()
        );
        return 0;
    }
    if offline {
        eprintln!(
            "crucible setup: no supported ROCm runtime is installed and --offline is set (target {}).",
            dest_base.display()
        );
        return 1;
    }
    let url_override = std::env::var(rocm_setup::RUNTIME_URL_ENV).ok();
    match rocm_setup::install_pinned_runtime(
        &dest_base,
        &pin,
        url_override.as_deref(),
        allow_insecure_local,
        &mut |line| println!("{line}"),
    ) {
        Ok(msg) => {
            println!("{msg}");
            0
        }
        Err(err) => {
            eprintln!("crucible setup: error: {err}");
            1
        }
    }
}

/// Entrypoint for `crucible pull <org>/<repo>[@<rev>] [--offline]`.
pub fn run_pull(args: &[String]) -> i32 {
    let mut offline = false;
    let mut spec_arg: Option<String> = None;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("usage: crucible pull <org>/<repo>[@<rev>] [--offline]");
                return 0;
            }
            "--offline" => offline = true,
            s if s.starts_with('-') => {
                eprintln!("crucible pull: unknown option {s:?}");
                return 2;
            }
            s => {
                if spec_arg.is_some() {
                    eprintln!("crucible pull: unexpected extra argument {s:?}");
                    return 2;
                }
                spec_arg = Some(s.to_string());
            }
        }
    }
    let Some(raw) = spec_arg else {
        eprintln!("usage: crucible pull <org>/<repo>[@<rev>] [--offline]");
        return 2;
    };
    let Some(spec) = hf_hub::parse_repo_spec(&raw) else {
        eprintln!("crucible pull: invalid Hugging Face repo spec {raw:?} (expected <org>/<repo>[@<rev>])");
        return 2;
    };
    let opts = HfOptions { offline, ..HfOptions::default() };
    match hf_hub::resolve_or_pull(&spec, &opts, &mut |line| eprintln!("{line}")) {
        Ok(path) => {
            println!("{}", path.display());
            0
        }
        Err(err) => {
            eprintln!("crucible pull: error: {err}");
            1
        }
    }
}

/// Entrypoint for `crucible fetch-mtp TARGET_DIR [--revision pre-1207|1207] [--from-local DIR] [--force] [--offline]`.
pub fn run_fetch_mtp(args: &[String]) -> i32 {
    let mut opts = MtpFetchOptions::default();
    let mut from_local: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible fetch-mtp TARGET_DIR [--revision pre-1207|1207] [--from-local DIR] [--base-url URL] [--force] [--offline]"
                );
                return 0;
            }
            "--force" => opts.force = true,
            "--offline" => opts.offline = true,
            "--allow-insecure-local" => opts.allow_insecure_local = true,
            "--revision" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible fetch-mtp: --revision requires pre-1207 or 1207");
                    return 2;
                };
                let Some(rev) = mtp_fetch::MtpRevision::parse(v) else {
                    eprintln!("crucible fetch-mtp: unknown --revision {v:?} (expected pre-1207 or 1207)");
                    return 2;
                };
                opts.revision = Some(rev);
                i += 1;
            }
            "--from-local" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible fetch-mtp: --from-local requires a directory");
                    return 2;
                };
                from_local = Some(PathBuf::from(v));
                i += 1;
            }
            "--base-url" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible fetch-mtp: --base-url requires a URL");
                    return 2;
                };
                opts.base_url = v.clone();
                i += 1;
            }
            s if s.starts_with('-') => {
                eprintln!("crucible fetch-mtp: unknown option {s:?}");
                return 2;
            }
            s => {
                if target.is_some() {
                    eprintln!("crucible fetch-mtp: unexpected extra argument {s:?}");
                    return 2;
                }
                target = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let Some(target) = target else {
        eprintln!("usage: crucible fetch-mtp TARGET_DIR [--from-local DIR] [--force] [--offline]");
        return 2;
    };
    match mtp_fetch::fetch_or_extract(&target, from_local.as_deref(), &opts) {
        Ok(sha) => {
            println!("Wrote {} (SHA-256 {})", target.join(mtp_fetch::OUTPUT_NAME).display(), sha);
            0
        }
        Err(err) => {
            eprintln!("crucible fetch-mtp: error: {err}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::uma_fit::MemoryClass;

    #[test]
    fn scan_serve_argv_matches_options_parser_and_handles_value_and_bool_flags() {
        let a1: Vec<String> = ["crucible", "--vision", "Qwen/Qwen4-35B-A3B-FP8"].iter().map(|s| s.to_string()).collect();
        let (f1, idx1, _) = scan_serve_argv(&a1);
        assert_eq!(idx1, Some(2));
        assert_eq!(f1[2], "Qwen/Qwen4-35B-A3B-FP8");

        let a2: Vec<String> =
            ["crucible", "--systemd", "--streams", "2", "/models/q4"].iter().map(|s| s.to_string()).collect();
        let (_, idx2, fl2) = scan_serve_argv(&a2);
        assert!(fl2.has_streams);
        assert_eq!(idx2, Some(4));

        // --lenient-fields and --extend-tool-tails take a value token; must not treat value as checkpoint.
        let a3: Vec<String> =
            ["crucible", "--lenient-fields", "off", "--extend-tool-tails", "0", "/models/q4"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        let (f3, idx3, _) = scan_serve_argv(&a3);
        assert_eq!(idx3, Some(5));
        assert_eq!(f3[5], "/models/q4");

        let a4: Vec<String> = ["crucible", "--version"].iter().map(|s| s.to_string()).collect();
        let (_, _, fl4) = scan_serve_argv(&a4);
        assert!(fl4.help_or_version);
    }

    #[test]
    fn batch_moe_fit_reserves_phase_scratch_at_every_launch_width() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-moe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
        let checkpoint = dir.to_str().unwrap();
        let (fp, _, _) =
            uma_fit::measure_checkpoint_for_window(&dir, 4096, None, crate::cli::moe_fit::MoeFit::default());
        // Native K fits the phase arena in the remaining 512 MiB. A wider launch also needs its full grid.
        let budget =
            fp.weights_bytes + fp.head_screen_bytes + 12 * fp.slot_256k_bytes + ((11264 + 9700 + 4096 + 512) << 20);
        let host = HostMemory {
            mem_total_kb: Some(budget / 1024),
            mem_available_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        for (k, streams) in [("8", "12"), ("16", "8"), ("32", "8")] {
            let argv =
                ["crucible", "--no-auto-mtp", "--mtp-window=4096", "--moe-top-k", k, checkpoint].map(String::from);
            let launch =
                prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
            assert!(launch.argv.windows(2).any(|p| p == ["--streams", streams]), "{:?}", launch.argv);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mtp_window_changes_auto_fit_before_engine_start() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-window-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        // 122 GiB minus 11 GiB reserve, 9700 MiB cache, 4 GiB cushion, phase scratch and 30 GiB weights:
        // 12 bounded slots fit, but 12 full slots do not (both BF16 and FP32 pools).
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(122 * 1024 * 1024),
            mem_available_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        for (args, streams) in [
            (vec![], "8"),
            (vec!["--mtp-window=4096"], "12"),
            (vec!["--kv-cache-dtype=q8", "--mtp-window=0"], "12"),
            (vec!["--kv-cache-dtype=q8", "--kv-cache-dtype=fp16"], "8"),
            (vec!["--mtp-win", "4_096"], "12"),
            (vec!["--mtp-window", "4096", "--mtp-window=0"], "8"),
        ] {
            let mut argv = vec!["crucible".to_owned(), "--no-auto-mtp".to_owned()];
            argv.extend(args.into_iter().map(str::to_owned));
            argv.push(dir.to_string_lossy().into_owned());
            let prepared = prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
            assert!(prepared.argv.windows(2).any(|p| p == ["--streams", streams]), "{:?}", prepared.argv);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn prepare_serve_inserts_before_double_dash_and_respects_short_ctx_and_mtp_window_zero() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("ngram_embedding.safetensors"), vec![0u8; 64]).unwrap();

        let host_128 = HostMemory {
            mem_total_kb: Some(125 * 1024 * 1024),
            mem_available_kb: Some(120 * 1024 * 1024),
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let argv: Vec<String> = ["crucible", "--", dir.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
        let prep = prepare_serve_with(&argv, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(prep.set_ple_host);
        let dd_pos = prep.argv.iter().position(|a| a == "--").unwrap();
        let st_pos = prep.argv.iter().position(|a| a == "--streams").unwrap();
        assert!(st_pos < dd_pos, "injected flags must come before '--': {:?}", prep.argv);

        // On a small/tight host with explicit --short-ctx 131072, auto-fit must not inject a smaller --ctx.
        let host_small = HostMemory {
            mem_total_kb: Some(64 * 1024 * 1024),
            mem_available_kb: Some(60 * 1024 * 1024),
            kfd_gfx: vec![],
            class: MemoryClass::Small,
        };
        let argv_sc: Vec<String> = [
            "crucible",
            dir.to_str().unwrap(),
            "--streams",
            "2",
            "--short-streams",
            "1",
            "--short-ctx",
            "131072",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let prep_sc =
            prepare_serve_with(&argv_sc, Some("0"), &host_small, &HfOptions::default(), &MtpFetchOptions::default())
                .unwrap();
        assert!(!prep_sc.argv.iter().any(|a| a == "--ctx"), "must not lower --ctx below --short-ctx: {:?}", prep_sc.argv);

        // --mtp-window 0 warms full prompt and does NOT disable MTP auto-fetch; unrecognized MTP weights skip safely.
        let unk_norm: Vec<u8> = vec![0x42; mtp_fetch::MTP_NORM_DIM * 2];
        let norm_hdr = format!(
            "{{\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
            mtp_fetch::MTP_NORM_TENSOR_NAME,
            mtp_fetch::MTP_NORM_DIM,
            unk_norm.len()
        );
        let mut norm_blob = Vec::new();
        norm_blob.extend_from_slice(&(norm_hdr.len() as u64).to_le_bytes());
        norm_blob.extend_from_slice(norm_hdr.as_bytes());
        norm_blob.extend_from_slice(&unk_norm);
        std::fs::write(dir.join("s1.safetensors"), norm_blob).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"s1.safetensors","mtp.fc_hidden.trellis":"s1.safetensors"}}"#,
        )
        .unwrap();
        let argv_mtp0: Vec<String> =
            ["crucible", "--offline", dir.to_str().unwrap(), "--mtp-window", "0"].iter().map(|s| s.to_string()).collect();
        let prep_unk =
            prepare_serve_with(&argv_mtp0, Some("1"), &host_128, &HfOptions::default(), &MtpFetchOptions::default())
                .unwrap();
        assert!(
            prep_unk.notes.iter().any(|n| n.contains("unrecognized Qwen4 MTP weights")),
            "expected skip note for unrecognized MTP pack, got {:?}",
            prep_unk.notes
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_margin_charges_the_slots_that_serve_will_start() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-layout-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("ngram_embedding.safetensors"), [0u8; 64]).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(94 * 1024 * 1024),
            mem_available_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Mid96G,
        };
        // The recommendation includes a short slot, but --streams alone starts four full slots.
        // A 14 GiB reserve leaves 20 GiB for state, phase scratch and cache after 60 GiB of weights.
        let cache = |short: bool, window: &str| {
            let mut args = vec!["crucible", "--no-auto-mtp", dir.to_str().unwrap()];
            args.extend(["--streams", "4", "--mtp-window", window]);
            if short {
                args.extend(["--short-streams", "1", "--short-ctx", "65536"]);
            }
            let argv = args.into_iter().map(str::to_owned).collect::<Vec<_>>();
            let prep = prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
            let pos = prep.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
            prep.argv[pos + 1].parse::<i64>().unwrap()
        };
        // ServeBytes charges 20,741,830,656 bytes with one short slot, or 19,211,008,000 with bounded MTP.
        // Charge 428,371,200 more bytes for phase routes. Spans above eight double the pending GDN rows.
        let expected = match std::env::var("CRUCIBLE_SPEC_SPAN").as_deref() {
            Ok("9" | "10" | "11" | "12" | "13") => [0, 260, 1720],
            _ => [0, 290, 1750],
        };
        assert_eq!([cache(false, "0"), cache(true, "0"), cache(true, "4096")], expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ple_page_cache_ram_margin_applies_default_14_gib_and_respects_flags() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-ple-margin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("ngram_embedding.safetensors"), vec![0u8; 64]).unwrap();
        // 74 GiB weights on 96 GiB UMA => tight RAM where 14 GiB PLE margin must clamp cache and raise reserve.
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":79456894976}}"#,
        )
        .unwrap();

        let host_96 = HostMemory {
            mem_total_kb: Some(94 * 1024 * 1024),
            mem_available_kb: Some(90 * 1024 * 1024),
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Mid96G,
        };
        let argv_def: Vec<String> =
            ["crucible", "--no-auto-mtp", dir.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
        let prep_def =
            prepare_serve_with(&argv_def, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(prep_def.set_ple_host);
        let cache_pos = prep_def.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
        let cache_val: i64 = prep_def.argv[cache_pos + 1].parse().unwrap();
        assert!(cache_val < 4096, "expected PLE 14 GiB margin to clamp cache below 4096 MiB, got {cache_val}");
        if cache_val > 0 {
            let res_pos = prep_def.argv.iter().position(|a| a == "--host-reserve-mib").unwrap();
            let res_val: i64 = prep_def.argv[res_pos + 1].parse().unwrap();
            assert_eq!(res_val, 14 * 1024);
        }

        // Opt-out with --prompt-cache-ram-margin-gib 0 keeps standard auto-fit cache/reserve.
        let argv_zero: Vec<String> = [
            "crucible",
            "--no-auto-mtp",
            "--prompt-cache-ram-margin-gib",
            "0",
            dir.to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let prep_zero =
            prepare_serve_with(&argv_zero, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(
            !prep_zero.notes.iter().any(|n| n.contains("PLE page-cache RAM margin")),
            "margin 0 must disable PLE margin guard: {:?}",
            prep_zero.notes
        );

        // Out-of-range margin fails cleanly.
        let argv_bad: Vec<String> = [
            "crucible",
            "--no-auto-mtp",
            "--prompt-cache-ram-margin-gib",
            "200",
            dir.to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(
            prepare_serve_with(&argv_bad, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default()).is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
