//! Serve argv scanning, CLI path resolution, automatic host PLE detection, and `--trunk` pre-flight checks.
use crate::cli::argparse::Kind;
use crate::cli::catalog;
use crate::cli::family::detect_family;
use crate::cli::nemochonk;
use crate::cli::options;
use crate::cli::run;
use crate::cli::uma_fit;
use std::collections::HashSet;
use std::path::Path;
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
        for extra in ["--offline", "--no-auto-fit", "--no-auto-mtp", "--no-state-dir"] {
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
    pub update_check: bool,
    pub no_update_check: bool,
    pub systemd: bool,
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
    pub explicit_uma_reserve_mib: Option<i64>,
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

/// An oversized hint means automatic width. Drop every spelling before `--` so a repeated
/// option cannot override the selected width. `--stream` is ambiguous with `--stream-tool-calls`.
pub(super) fn drop_stream_hints(argv: &mut Vec<String>) {
    let mut after_separator = false;
    let mut value = false;
    argv.retain(|arg| {
        if std::mem::take(&mut value) {
            return false;
        }
        after_separator |= arg == "--";
        if !after_separator && flag_name(arg) == "--streams" {
            value = arg == "--streams";
            return false;
        }
        true
    });
}

fn flag_inline_val(arg: &str) -> Option<&str> {
    arg.split_once('=').map(|(_, v)| v)
}

fn is_help_or_version_flag(name: &str) -> bool {
    name == "-h" || (name.len() >= 4 && "--help".starts_with(name)) || (name.len() >= 4 && "--version".starts_with(name))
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
            let next_val = || inline.or_else(|| argv.get(i + 1).map(String::as_str)).and_then(|s| s.parse().ok());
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
                "--no-state-dir" => {
                    i += 1;
                    continue;
                }
                "--update-check" if inline.is_none() => flags.update_check = true,
                "--no-update-check" => flags.no_update_check = true,
                "--systemd" => flags.systemd = true,
                n if is_help_or_version_flag(n) => flags.help_or_version = true,
                "--serial" => flags.serial = true,
                "--streams" => {
                    flags.has_streams = true;
                    flags.explicit_streams = next_val();
                }
                "--ctx" => {
                    flags.has_ctx = true;
                    flags.explicit_ctx = next_val();
                }
                "--short-streams" => {
                    flags.has_short_streams = true;
                    flags.explicit_short_streams = next_val();
                }
                "--short-ctx" => {
                    flags.has_short_ctx = true;
                    flags.explicit_short_ctx = next_val();
                }
                "--conversation-cache-mib" => {
                    flags.has_cache_mib = true;
                    flags.explicit_cache_mib = next_val();
                }
                "--host-reserve-mib" => {
                    flags.has_host_reserve = true;
                    flags.explicit_host_reserve_mib = next_val();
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
    detect_family(checkpoint).caps().auto_ple_host && uma_fit::has_ple_sidecar(checkpoint)
}

/// Check `--trunk` before a checkpoint download starts. `run.rs` makes the full check on the local checkpoint.
pub(super) fn precheck_trunk(args: &[String], entry: Option<&catalog::CatalogEntry>) -> Result<(), String> {
    let Ok(parsed) = options::parser("crucible", "", 80).parse_args(args) else {
        return Ok(()); // Native serve prints its own usage.
    };
    let Some(raw) = options::Args(parsed).str("trunk") else { return Ok(()) };
    if let Some(entry) = entry.filter(|e| e.family != "nemochonk") {
        return Err(format!("--trunk is only supported for NemoChonk checkpoints, not {}", entry.alias));
    }
    let dir = resolve_cli_path(&raw)?;
    let exact = std::env::var("CRUCIBLE_EXACT").ok();
    nemochonk::trunk_option_fault(&dir, Path::new(&dir), exact.as_deref()).map_or(Ok(()), Err)
}

/// Resolve a path option such as `--dsv41-expert-store` the way `run.rs` resolves `m.expanduser` + `m.fs`: expand a
/// leading `~`, then anchor a relative path at the current directory, matching `--dflash` / `--lora`.
pub(super) fn resolve_cli_path(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Ok(String::new());
    }
    let expanded = if let Some(stripped) = raw.strip_prefix('~') {
        let (user, rest) = match stripped.find('/') {
            Some(i) => (&stripped[..i], &stripped[i..]),
            None => (stripped, ""),
        };
        let home = if user.is_empty() {
            std::env::var("HOME").ok().filter(|h| !h.is_empty())
        } else {
            run::home_of(Some(user))
        };
        let home = home.ok_or_else(|| "Could not determine home directory.".to_string())?;
        format!("{}{}", home.trim_end_matches('/'), rest)
    } else {
        raw.to_string()
    };
    if expanded.starts_with('/') {
        Ok(options::normalize_path(&expanded))
    } else {
        let cwd = std::env::current_dir().map_err(|e| format!("cannot determine current directory: {e}"))?;
        Ok(options::normalize_path(&format!("{}/{}", cwd.to_string_lossy(), expanded)))
    }
}
