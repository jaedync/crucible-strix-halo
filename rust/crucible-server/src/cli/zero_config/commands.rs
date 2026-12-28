//! Zero-config CLI subcommands: `models`, `list`, `setup`, `pull`, `fetch-mtp`, and host inspection helpers.
use super::state_dir::{decide_auto_state_dir, default_auto_state_dir, probe_live_state_dir, suggest_state_dir};
use super::{reexec_after_update, run_serve};
use crate::cli::catalog;
use crate::cli::family::unique_plugin_names;
use crate::cli::hf_hub::{self, HfOptions};
use crate::cli::http_fetch;
use crate::cli::mtp_fetch::{self, MtpFetchOptions};
use crate::cli::plugin_link;
use crate::cli::rocm_setup;
use crate::cli::uma_fit::{self, HostMemory, MemoryClass};
use crate::cli::update_check::{self, PromptOutcome};
use std::io::{BufRead, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};

/// Entrypoint for `crucible models [--json] [--update-check | --no-update-check]`.
pub fn run_models(args: &[String]) -> i32 {
    let mut as_json = false;
    let mut no_update_check = false;
    let mut check_updates = false;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible models [--json] [--update-check | --no-update-check]\n\
                     \n\
                     List verified Crucible models, RAM fit for this host, disk sizes, and local cache status."
                );
                return 0;
            }
            "--json" => as_json = true,
            "--update-check" => check_updates = true,
            "--no-update-check" => no_update_check = true,
            other => {
                eprintln!("crucible models: unknown option {other:?}");
                return 2;
            }
        }
    }
    if !as_json
        && !update_check::startup_disabled(
            check_updates,
            no_update_check,
            std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
        )
    {
        let exe_before = std::env::current_exe().ok();
        let outcome =
            update_check::maybe_prompt_on_cli(&crate::version::binary_version(), no_update_check, false, false, true);
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
    }
    let host = uma_fit::probe_host(Path::new("/proc"), Path::new("/sys"));
    let Some(cache_dir) = hf_hub::default_hub_cache() else {
        eprintln!("crucible models: error: {}", hf_hub::MISSING_CACHE_DIR_ERR);
        return 1;
    };
    if !as_json {
        crate::cli::banner::print_to_stderr_if_tty(true);
    }
    println!("{}", catalog::render_models(&host, &cache_dir, as_json));
    0
}

/// Entrypoint for `crucible list [--json] [--dir DIR]... [--update-check | --no-update-check]`.
pub fn run_list(args: &[String]) -> i32 {
    let mut as_json = false;
    let mut no_update_check = false;
    let mut check_updates = false;
    let mut extra_dirs: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible list [--json] [--dir DIR]... [--update-check | --no-update-check]\n\
                     \n\
                     List cached Hugging Face and local Crucible checkpoints with family, disk size, status, and modifiers."
                );
                return 0;
            }
            "--json" => as_json = true,
            "--update-check" => check_updates = true,
            "--no-update-check" => no_update_check = true,
            "--dir" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible list: --dir requires a directory path");
                    return 2;
                };
                extra_dirs.push(PathBuf::from(v));
                i += 1;
            }
            other => {
                eprintln!("crucible list: unknown option {other:?}");
                return 2;
            }
        }
        i += 1;
    }
    if !as_json
        && !update_check::startup_disabled(
            check_updates,
            no_update_check,
            std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
        )
    {
        let exe_before = std::env::current_exe().ok();
        let outcome =
            update_check::maybe_prompt_on_cli(&crate::version::binary_version(), no_update_check, false, false, true);
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
    }
    let Some(cache_dir) = hf_hub::default_hub_cache() else {
        eprintln!("crucible list: error: {}", hf_hub::MISSING_CACHE_DIR_ERR);
        return 1;
    };
    let items = catalog::scan_local_checkpoints(&cache_dir, &extra_dirs);
    println!("{}", catalog::render_list(&items, &cache_dir, as_json));
    0
}

/// Inspect DRM GTT limit and kernel cmdline against host memory class (matches `tools/crucible_cli/machine.py`).
pub fn check_kernel_gtt(proc_root: &Path, sysfs_root: &Path, host: &HostMemory) -> String {
    let mut best_gtt: Option<u64> = None;
    if let Ok(entries) = std::fs::read_dir(sysfs_root.join("class/drm")) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            if !s.starts_with("card") || s.contains('-') {
                continue;
            }
            let p = entry.path().join("device/mem_info_gtt_total");
            if let Ok(txt) = std::fs::read_to_string(p) {
                if let Ok(val) = txt.trim().parse::<u64>() {
                    best_gtt = Some(best_gtt.map_or(val, |cur| cur.max(val)));
                }
            }
        }
    }
    let (target_bytes, params) = match (host.class, host.mem_total_kb) {
        (MemoryClass::Full128G, _) => {
            (130_000_000_000u64, "amdgpu.gttsize=126976 ttm.pages_limit=32505856".to_string())
        }
        (MemoryClass::Mid96G | MemoryClass::Low64G, Some(kb)) => {
            let gib = (kb / (1024 * 1024)).saturating_sub(1);
            let min_b = gib.saturating_sub(3).saturating_mul(1u64 << 30);
            (min_b, format!("amdgpu.gttsize={} ttm.pages_limit={}", gib * 1024, gib * 262_144))
        }
        _ => (0, String::new()),
    };
    match best_gtt {
        Some(gtt) if target_bytes > 0 && gtt >= target_bytes => format!("{:.1} GB (ok)", gtt as f64 / 1e9),
        Some(gtt) if target_bytes > 0 => {
            let cmdline = std::fs::read_to_string(proc_root.join("cmdline")).unwrap_or_default();
            let has_params = cmdline.contains("amdgpu.gttsize=")
                && (cmdline.contains("ttm.pages_limit=") || cmdline.contains("amdttm.pages_limit="));
            if has_params {
                format!(
                    "{:.1} GB (below {:.0} GB target; check BIOS UMA frame buffer size is 512 MB and verify: {params})",
                    gtt as f64 / 1e9,
                    target_bytes as f64 / 1e9
                )
            } else {
                format!(
                    "{:.1} GB (below {:.0} GB target; add to kernel command line and reboot: {params})",
                    gtt as f64 / 1e9,
                    target_bytes as f64 / 1e9
                )
            }
        }
        Some(gtt) => format!("{:.1} GB", gtt as f64 / 1e9),
        None => "not detected".into(),
    }
}

/// Read-only sysfs NVMe max temperature probe (Celsius) across `/sys/class/nvme/nvme*/hwmon*/temp*_input`.
pub fn read_nvme_max_temp_c(sysfs_root: &Path) -> Option<i32> {
    let nvme_root = sysfs_root.join("class/nvme");
    let entries = std::fs::read_dir(nvme_root).ok()?;
    let mut max_c: Option<i32> = None;
    for entry in entries.flatten() {
        let cname = entry.file_name();
        if !cname.to_str().is_some_and(|s| s.starts_with("nvme")) {
            continue;
        }
        let mut hwmon_dirs = Vec::new();
        let nested = entry.path().join("hwmon");
        if let Ok(sub) = std::fs::read_dir(&nested) {
            for s in sub.flatten() {
                if s.file_name().to_str().is_some_and(|n| n.starts_with("hwmon")) {
                    hwmon_dirs.push(s.path());
                }
            }
        }
        if let Ok(direct) = std::fs::read_dir(entry.path()) {
            for d in direct.flatten() {
                if d.file_name().to_str().is_some_and(|n| n.starts_with("hwmon") && n != "hwmon") {
                    hwmon_dirs.push(d.path());
                }
            }
        }
        for hdir in hwmon_dirs {
            let Ok(files) = std::fs::read_dir(hdir) else { continue };
            for f in files.flatten() {
                let fname = f.file_name();
                if !fname.to_str().is_some_and(|n| n.starts_with("temp") && n.ends_with("_input")) {
                    continue;
                }
                if let Ok(txt) = std::fs::read_to_string(f.path()) {
                    if let Ok(millic) = txt.trim().parse::<i64>() {
                        if millic > 0 && millic < 200_000 {
                            let c = (millic / 1000) as i32;
                            max_c = Some(max_c.map_or(c, |cur| cur.max(c)));
                        }
                    }
                }
            }
        }
    }
    max_c
}

/// Options for the guided setup model picker and safe defaults step.
pub struct GuidedModelOpts<'a> {
    pub host: &'a HostMemory,
    pub cache_dir: &'a Path,
    pub explicit_model: Option<&'a str>,
    pub is_tty: bool,
    pub offline: bool,
}

fn pick_guided_model<R: BufRead, W: Write>(
    opts: &GuidedModelOpts<'_>,
    reader: &mut R,
    writer: &mut W,
) -> Result<Option<&'static catalog::CatalogEntry>, String> {
    let picks = catalog::setup_picks(opts.host);
    if let Some(raw) = opts.explicit_model {
        let Some(entry) = catalog::find_alias(raw) else {
            return Err(format!("unknown model alias {raw:?}. Run 'crucible models' to list supported aliases."));
        };
        return Ok(Some(entry));
    }
    if !opts.is_tty {
        return Ok(None);
    }
    let _ = writeln!(writer, "\nStep 2: Choose a starter model for this {} machine:", opts.host.class.label());
    if opts.host.class == MemoryClass::Small {
        let _ = writeln!(
            writer,
            "Warning: this host has less than 56 GiB RAM; catalog models need a 64 GB, 96 GB or 128 GB Strix Halo machine."
        );
    }
    for (idx, entry) in picks.iter().enumerate() {
        let cached = if catalog::entry_cached(entry, opts.cache_dir) { " [cached]" } else { "" };
        let _ = writeln!(
            writer,
            "  {}. {:<15} {:<30} ({}, ~{} GB disk, {}){cached}",
            idx + 1,
            entry.alias,
            entry.display_name,
            entry.ram_tier,
            entry.disk_gb,
            entry.license
        );
    }
    let _ = write!(writer, "Select [1-{}] or 's' to skip (default 1): ", picks.len());
    let _ = writer.flush();
    let mut line = String::new();
    let nread = reader.by_ref().take(64).read_line(&mut line).unwrap_or(0);
    if nread == 0 {
        // EOF (Ctrl-D / closed stdin) skips safely instead of starting a large download.
        return Ok(None);
    }
    let ans = line.trim().to_ascii_lowercase();
    if matches!(ans.as_str(), "s" | "skip" | "none") {
        Ok(None)
    } else if ans.is_empty() {
        Ok(picks.first().copied())
    } else if let Ok(n) = ans.parse::<usize>() {
        if n >= 1 && n <= picks.len() {
            Ok(Some(picks[n - 1]))
        } else {
            Err(format!("selection {n} out of range (1..={})", picks.len()))
        }
    } else if let Some(entry) = catalog::find_alias(&ans) {
        Ok(Some(entry))
    } else {
        Err(format!("unrecognized selection {ans:?}"))
    }
}

/// Interactive or `--model`-driven Step 2 & Step 3 of `crucible setup`: select a fitting model and summarize safe defaults.
/// Returns `Ok(Some((alias, snapshot_path)))` if a model was selected (and downloaded/verified), `Ok(None)` if skipped.
pub fn run_guided_model_step<R: BufRead, W: Write>(
    opts: &GuidedModelOpts<'_>,
    reader: &mut R,
    writer: &mut W,
    mut pull_fn: impl FnMut(&hf_hub::RepoSpec) -> Result<PathBuf, String>,
) -> Result<Option<(String, PathBuf)>, String> {
    let Some(entry) = pick_guided_model(opts, reader, writer)? else {
        let _ = writeln!(writer, "\nNext: run 'crucible models' to pick a model, then 'crucible serve <alias>'.");
        return Ok(None);
    };
    let snap_path = if let Some(cached_path) = hf_hub::cached_snapshot(&entry.repo_spec(), opts.cache_dir) {
        let _ = writeln!(writer, "Model '{}' ({}) is already cached.", entry.alias, entry.repo_display());
        cached_path
    } else if opts.offline {
        return Err(format!(
            "model '{}' ({}) is not cached locally and --offline is set.",
            entry.alias,
            entry.repo_display()
        ));
    } else {
        let _ = writeln!(
            writer,
            "Downloading '{}' ({}, ~{} GB) with 16 GiB SSD free-space guard...",
            entry.alias,
            entry.repo_display(),
            entry.disk_gb
        );
        pull_fn(&entry.repo_spec())?
    };

    let _ = writeln!(writer, "\nStep 3: Safe host defaults summary:");
    let _ = writeln!(writer, "  - UMA auto-fit: sizes sessions and context for {} memory", opts.host.class.label());
    let _ = writeln!(writer, "  - Host RAM guard: keeps host reserve and 14 GiB PLE page-cache margin");
    let _ = writeln!(writer, "  - SSD KV cache: off by default");
    if suggest_state_dir(entry.family, std::env::var("CRUCIBLE_ROPE_MODE").ok().as_deref()) {
        if let Some(path) = default_auto_state_dir() {
            if let Ok((dir, cap)) = decide_auto_state_dir(probe_live_state_dir(&path)) {
                let _ = writeln!(
                    writer,
                    "    Optional local SSD (300 GiB/day): --state-dir {} --state-disk-gib {cap}",
                    dir.display()
                );
            }
        }
    }
    let _ = writeln!(writer, "\nReady to serve:\n  crucible serve {}", entry.alias);
    Ok(Some((entry.alias.to_string(), snap_path)))
}

#[derive(Default)]
struct SetupArgs {
    check_only: bool,
    dry_run: bool,
    offline: bool,
    yes: bool,
    no_update_check: bool,
    check_updates: bool,
    allow_insecure_local: bool,
    model_alias: Option<String>,
    dest: Option<PathBuf>,
    pin_file: Option<PathBuf>,
}

fn parse_setup_args(args: &[String]) -> Result<SetupArgs, i32> {
    let mut cfg = SetupArgs::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible setup [--check] [--dry-run] [--offline] [--model ALIAS] [--yes] [--update-check | --no-update-check] [--dest DIR] [--pin-file PATH]\n\
                     \n\
                     Check host GPU, GTT memory, NVMe health, plugins, install the pinned ROCm runtime, and pick a model."
                );
                return Err(0);
            }
            "--check" => cfg.check_only = true,
            "--dry-run" => cfg.dry_run = true,
            "--offline" => cfg.offline = true,
            "--yes" | "-y" => cfg.yes = true,
            "--update-check" => cfg.check_updates = true,
            "--no-update-check" => cfg.no_update_check = true,
            "--allow-insecure-local" => cfg.allow_insecure_local = true,
            "--model" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible setup: --model requires a model alias (run 'crucible models')");
                    return Err(2);
                };
                cfg.model_alias = Some(v.clone());
                i += 1;
            }
            "--dest" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible setup: --dest requires a directory path");
                    return Err(2);
                };
                cfg.dest = Some(PathBuf::from(v));
                i += 1;
            }
            "--pin-file" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible setup: --pin-file requires a path");
                    return Err(2);
                };
                cfg.pin_file = Some(PathBuf::from(v));
                i += 1;
            }
            other => {
                eprintln!("crucible setup: unknown option {other:?}");
                return Err(2);
            }
        }
        i += 1;
    }
    Ok(cfg)
}

fn print_setup_host_report(
    host: &HostMemory,
    rt: &rocm_setup::DetectedRuntime,
    pin: &rocm_setup::RuntimePin,
    exe_path: Option<&Path>,
) {
    let plugin_env = std::env::var("CRUCIBLE_PLUGIN_DIR").ok();
    println!("Crucible {}", crate::version::binary_version());
    println!(
        "Host memory: {} (MemTotal {} GiB, MemAvailable {} GiB)",
        host.class.label(),
        host.mem_total_kb.map(|k| format!("{:.1}", k as f64 / 1048576.0)).unwrap_or_else(|| "unknown".into()),
        host.mem_available_kb.map(|k| format!("{:.1}", k as f64 / 1048576.0)).unwrap_or_else(|| "unknown".into()),
    );
    println!(
        "KFD GPU targets: {}",
        if host.kfd_gfx.is_empty() { "none detected".into() } else { host.kfd_gfx.join(", ") }
    );
    println!("GPU memory (GTT): {}", check_kernel_gtt(Path::new("/proc"), Path::new("/sys"), host));
    if let Some(temp_c) = read_nvme_max_temp_c(Path::new("/sys")) {
        if temp_c >= 70 {
            println!("NVMe temperature: {temp_c} C (warning: improve M.2 cooling)");
        } else {
            println!("NVMe temperature: {temp_c} C (ok)");
        }
    }
    println!(
        "ROCm runtime: {} (state={}, version={}, lib={})",
        rt.source,
        rt.state,
        rt.version.as_deref().unwrap_or("unknown"),
        rt.lib.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none".into()),
    );
    println!("Pinned fallback runtime: ROCm {} (HIP {}, {} files)", pin.rocm, pin.hip, pin.members.len());
    for fam in unique_plugin_names() {
        if let Some(p) = plugin_link::find_plugin(fam, plugin_env.as_deref(), exe_path) {
            println!("Plugin {fam}: {}", p.display());
        }
    }
    if let Err(err) = crate::cli::temp_env::check_process_temp_env() {
        eprintln!("crucible setup: warning: {err}");
    }
}

fn ensure_setup_rocm_runtime(
    cfg: &SetupArgs,
    rt: &rocm_setup::DetectedRuntime,
    pin: &rocm_setup::RuntimePin,
    dest_base: Option<&Path>,
) -> Result<bool, i32> {
    if matches!(rt.state, "current" | "tested") && rt.source == "system" {
        println!(
            "System ROCm {} is supported; no private runtime download needed.",
            rt.version.as_deref().unwrap_or("")
        );
        return Ok(true);
    }
    let Some(dest_base) = dest_base else {
        eprintln!("crucible setup: cannot determine install folder (set HOME, XDG_DATA_HOME, or pass --dest DIR)");
        return Err(1);
    };
    if rocm_setup::installed_ok(dest_base, pin) {
        println!("Private ROCm {} runtime is already installed in {}.", pin.rocm, dest_base.display());
        return Ok(true);
    }
    if cfg.dry_run {
        println!(
            "Dry run: would download ROCm {} ({:.1} MiB) into {}.",
            pin.rocm,
            pin.download_bytes as f64 / (1u64 << 20) as f64,
            dest_base.display()
        );
        return Ok(false);
    }
    if cfg.offline {
        eprintln!(
            "crucible setup: no supported ROCm runtime is installed and --offline is set (target {}).",
            dest_base.display()
        );
        return Err(1);
    }
    let url_override = std::env::var(rocm_setup::RUNTIME_URL_ENV).ok();
    match rocm_setup::install_pinned_runtime(
        dest_base,
        pin,
        url_override.as_deref(),
        cfg.allow_insecure_local,
        &mut |line| println!("{line}"),
    ) {
        Ok(msg) => {
            println!("{msg}");
            Ok(true)
        }
        Err(err) => {
            eprintln!("crucible setup: error: {err}");
            Err(1)
        }
    }
}

fn auto_serve_exec_args(snap_path: &Path) -> Vec<std::ffi::OsString> {
    vec![
        std::ffi::OsString::from("serve"),
        std::ffi::OsString::from("--no-update-check"),
        std::ffi::OsString::from("--"),
        snap_path.as_os_str().to_os_string(),
    ]
}

fn auto_serve_fallback_argv(snap_path: &Path) -> Vec<String> {
    vec![
        "crucible".into(),
        "--no-update-check".into(),
        "--".into(),
        snap_path.to_string_lossy().into_owned(),
    ]
}

fn run_setup_guided_step(cfg: &SetupArgs, host: &HostMemory) -> i32 {
    let is_tty = !cfg.yes && update_check::stdin_stdout_are_tty();
    if cfg.model_alias.is_none() && !is_tty {
        return 0;
    }
    let Some(cache_dir) = hf_hub::default_hub_cache() else {
        eprintln!("crucible setup: error: {}", hf_hub::MISSING_CACHE_DIR_ERR);
        return 1;
    };
    let hf_opts = HfOptions {
        cache_dir: cache_dir.clone(),
        offline: cfg.offline,
        allow_insecure_local: cfg.allow_insecure_local,
        ..HfOptions::default()
    };
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    let chosen = match run_guided_model_step(
        &GuidedModelOpts {
            host,
            cache_dir: &cache_dir,
            explicit_model: cfg.model_alias.as_deref(),
            is_tty,
            offline: cfg.offline,
        },
        &mut reader,
        &mut writer,
        |spec| hf_hub::resolve_or_pull(spec, &hf_opts, &mut |line| eprintln!("{line}")),
    ) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("crucible setup: error: {err}");
            return 1;
        }
    };
    if let Some((_alias, snap_path)) = chosen {
        if is_tty && !cfg.offline {
            let _ = write!(writer, "Start server now? [y/N] ");
            let _ = writer.flush();
            let mut ans = String::new();
            let nread = reader.by_ref().take(64).read_line(&mut ans).unwrap_or(0);
            if nread > 0 && matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                drop(reader);
                drop(writer);
                // Re-exec `crucible serve --no-update-check -- <snapshot_path>` so bin/crucible.rs runs private ROCm
                // re-exec and server allocator setup, skips duplicate update prompts, and never parses leading '-'.
                if let Ok(exe) = std::env::current_exe() {
                    let err = std::process::Command::new(&exe)
                        .args(auto_serve_exec_args(&snap_path))
                        .env("CRUCIBLE_NO_UPDATE_CHECK", "1")
                        .exec();
                    eprintln!("crucible setup: failed to exec {} serve: {err}", exe.display());
                    return 1;
                }
                return run_serve(auto_serve_fallback_argv(&snap_path));
            }
        }
    }
    0
}

/// Entrypoint for `crucible setup [--check] [--dry-run] [--offline] [--model ALIAS] [--yes] [--dest DIR] [--pin-file PATH]`.
pub fn run_setup(args: &[String]) -> i32 {
    let cfg = match parse_setup_args(args) {
        Ok(c) => c,
        Err(code) => return code,
    };
    if !cfg.check_only
        && !cfg.dry_run
        && !cfg.offline
        && !update_check::startup_disabled(
            cfg.check_updates,
            cfg.no_update_check,
            std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
        )
    {
        let exe_before = std::env::current_exe().ok();
        let outcome = update_check::maybe_prompt_on_cli(
            &crate::version::binary_version(),
            cfg.no_update_check,
            cfg.offline,
            false,
            !cfg.yes,
        );
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
    }
    let pin_json = match &cfg.pin_file {
        Some(path) => match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("crucible setup: cannot read {}: {e}", path.display());
                return 1;
            }
        },
        None => rocm_setup::EMBEDDED_RUNTIME_PIN_JSON.to_string(),
    };
    let pin = match rocm_setup::parse_pin_with_local(&pin_json, cfg.allow_insecure_local) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("crucible setup: {e}");
            return 1;
        }
    };
    let dest_base = cfg.dest.clone().or_else(rocm_setup::default_user_runtime_dir);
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
    crate::cli::banner::print_to_stderr_if_tty(true);
    print_setup_host_report(&host, &rt, &pin, exe_path.as_deref());
    if cfg.check_only {
        return 0;
    }
    let rocm_ready = match ensure_setup_rocm_runtime(&cfg, &rt, &pin, dest_base.as_deref()) {
        Ok(ready) => ready,
        Err(code) => return code,
    };
    if let Some(ref raw_model) = cfg.model_alias {
        let Some(entry) = catalog::find_alias(raw_model) else {
            eprintln!("crucible setup: unknown model alias {raw_model:?}. Run 'crucible models' to list supported aliases.");
            return 2;
        };
        if cfg.dry_run {
            let Some(cache_dir) = hf_hub::default_hub_cache() else {
                eprintln!("crucible setup: error: {}", hf_hub::MISSING_CACHE_DIR_ERR);
                return 1;
            };
            let cached = catalog::entry_cached(entry, &cache_dir);
            if cached {
                println!("Dry run: model '{}' ({}) is already cached.", entry.alias, entry.repo_display());
            } else {
                println!(
                    "Dry run: would download model '{}' ({}, ~{} GB).",
                    entry.alias,
                    entry.repo_display(),
                    entry.disk_gb
                );
            }
        }
    }
    if cfg.dry_run || !rocm_ready {
        return 0;
    }
    run_setup_guided_step(&cfg, &host)
}

/// Entrypoint for `crucible pull <alias | org/repo[@rev]> [--offline] [--limit-rate MB/s] [--force-space]`.
pub fn run_pull(args: &[String]) -> i32 {
    let mut offline = false;
    let mut force_space = false;
    let mut limit_rate_bps: Option<u64> = None;
    let mut spec_arg: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible pull <alias | org/repo[@rev]> [--offline] [--limit-rate RATE] [--force-space]\n\
                     \n\
                     Download a model into the local Hugging Face cache with progress, 16 GiB SSD space guard, and optional rate cap (e.g. --limit-rate 60M)."
                );
                return 0;
            }
            "--offline" => offline = true,
            "--force-space" => force_space = true,
            "--limit-rate" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible pull: --limit-rate requires a value such as 60 or 60M");
                    return 2;
                };
                match http_fetch::parse_rate_limit(v) {
                    Ok(bps) => limit_rate_bps = Some(bps),
                    Err(err) => {
                        eprintln!("crucible pull: {err}");
                        return 2;
                    }
                }
                i += 1;
            }
            s if s.starts_with("--limit-rate=") => {
                let v = &s["--limit-rate=".len()..];
                match http_fetch::parse_rate_limit(v) {
                    Ok(bps) => limit_rate_bps = Some(bps),
                    Err(err) => {
                        eprintln!("crucible pull: {err}");
                        return 2;
                    }
                }
            }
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
        i += 1;
    }
    let Some(raw) = spec_arg else {
        eprintln!("usage: crucible pull <alias | org/repo[@rev]> [--offline] [--limit-rate RATE] [--force-space]");
        return 2;
    };
    let Some((spec, catalog_entry)) = catalog::resolve_pull_spec(&raw) else {
        eprintln!(
            "crucible pull: invalid model alias or repo spec {raw:?} (run 'crucible models' or pass <org>/<repo>[@<rev>])"
        );
        return 2;
    };
    if let Some(entry) = catalog_entry {
        eprintln!("crucible: resolved model alias '{}' -> {}", entry.alias, entry.repo_display());
    }
    let opts = HfOptions { offline, force_space, limit_rate_bps, ..HfOptions::default() };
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
    use crate::cli::options;
    use crate::cli::zero_config::scan_serve_argv;
    use std::ffi::OsStr;

    #[test]
    fn sec_l8_auto_serve_inserts_double_dash_before_snapshot_path() {
        for tricky in ["-evil-cache/snapshots/abc", "--help", "--host=0.0.0.0"] {
            let snap = Path::new(tricky);
            let exec_args = auto_serve_exec_args(snap);
            assert_eq!(
                exec_args,
                vec![
                    OsStr::new("serve"),
                    OsStr::new("--no-update-check"),
                    OsStr::new("--"),
                    OsStr::new(tricky),
                ]
            );
            let fallback = auto_serve_fallback_argv(snap);
            let (out, ckpt_idx, flags) = scan_serve_argv(&fallback);
            assert!(!flags.help_or_version, "leading-dash snap path {tricky:?} parsed as help/version flag");
            assert_eq!(ckpt_idx.and_then(|i| out.get(i)).map(String::as_str), Some(tricky));
            let parsed = options::parser("crucible", "", 80)
                .parse_args(&out[1..])
                .expect("argparse must treat snap_path after -- as positional checkpoint");
            assert_eq!(options::Args(parsed).str("checkpoint").as_deref(), Some(tricky));
        }
    }
}
