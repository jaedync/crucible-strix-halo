//! Zero-config orchestration for the unified `crucible` CLI (Pillar 2 M3b):
//! - `crucible serve`: HF repo resolution, automatic `CRUCIBLE_PLE_HOST=1`, native `mtp_fc_hidden_bf16.safetensors`
//!   fetch with SHA-256 verification (`--offline` opt-out), and 96 GB / 128 GB Strix Halo UMA auto-fit.
//! - `crucible setup`: machine/ROCm/plugin inspection (`--check`) and pinned ROCm runtime bootstrap.
//! - `crucible pull`: native Hugging Face Hub checkpoint download.
//! - `crucible fetch-mtp`: standalone native Qwen4 BF16 MTP sidecar fetch or `--from-local` extraction.
use super::argparse::Kind;
use super::catalog;
use super::family::{detect_family, unique_plugin_names, FamilyId, KvPoolKind, StepDownOrder, FAMILY_CAPABILITIES};
use super::formats;
use super::hf_hub::{self, HfOptions};
use super::http_fetch;
use super::memory_fit;
use super::mtp_fetch::{self, MtpFetchOptions};
use super::options;
use super::plugin_link;
use super::rocm_setup;
use super::run::CTX_DEFAULT;
use super::uma_fit::{self, HostMemory, MemoryClass};
use super::update_check::{self, PromptOutcome};
use std::collections::HashSet;
use std::ffi::CString;
use std::io::{BufRead, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Minimum free space on the SSD state-dir mount for the setup suggestion (48 GiB).
pub const AUTO_STATE_DIR_MIN_FREE_BYTES: u64 = 48u64 << 30;
/// Maximum suggested SSD KV spillover cap (64 GiB).
pub const AUTO_STATE_DIR_MAX_CAP_GIB: u64 = 64;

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
    detect_family(checkpoint) == FamilyId::Qwen4Moe && super::uma_fit::has_ple_sidecar(checkpoint)
}

/// Probed filesystem info for the optional SSD cache (`--state-dir`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateDirProbe {
    pub path: PathBuf,
    pub free_bytes: u64,
}

/// Suggested SSD KV spillover directory (`$XDG_CACHE_HOME/crucible/states` or `$HOME/.cache/crucible/states`).
pub fn default_auto_state_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let p = PathBuf::from(&xdg);
        if !xdg.is_empty() && p.is_absolute() {
            return Some(p.join("crucible/states"));
        }
    }
    let home = std::env::var("HOME").ok().filter(|s| !s.is_empty())?;
    let p = PathBuf::from(home);
    p.is_absolute().then(|| p.join(".cache/crucible/states"))
}

/// Return a short filesystem name when `f_type` (from `statfs`) is unsuitable for SSD KV spillover (tmpfs, ZFS, remote).
pub fn unsuitable_state_fs_name(f_type: i64) -> Option<&'static str> {
    match f_type {
        0x0102_1994 => Some("tmpfs"),
        0x8584_58f6 => Some("ramfs"),
        0x2fc1_2fc1 => Some("ZFS"),
        0x0000_6969 => Some("NFS"),
        0x0000_517b | 0xfe53_4d42 | 0xff53_4d42 => Some("SMB/CIFS"),
        0x6573_5546 => Some("FUSE"),
        0x794c_7630 => Some("overlayfs"),
        _ => None,
    }
}

fn is_state_identity_dir_name(name: &str) -> bool {
    let parts: Vec<&str> = name.split('-').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| p.len() == 16 && p.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

fn is_system_state_path(path: &Path) -> bool {
    const SYSTEM_ROOTS: &[&str] = &[
        "/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/dev", "/proc", "/sys", "/run", "/var/run",
        "/root", "/var/lib", "/opt",
    ];
    if path == Path::new("/") {
        return true;
    }
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        if path == Path::new(&home) {
            return true;
        }
    }
    SYSTEM_ROOTS.iter().any(|root| path == Path::new(root) || path.starts_with(root))
}

/// Check that an existing `path` holds only Crucible state-tier files owned by `my_uid` (no symlinks or foreign entries).
fn state_dir_has_no_foreign_files(path: &Path, my_uid: u32) -> Result<(), String> {
    let entries = std::fs::read_dir(path)
        .map_err(|e| format!("cannot read state folder {}: {e}", path.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot inspect entry in {}: {e}", path.display()))?;
        let meta = match std::fs::symlink_metadata(entry.path()) {
            Ok(meta) => meta,
            // A running engine just removed this unused identity folder.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("cannot stat entry in {}: {e}", path.display())),
        };
        if meta.file_type().is_symlink() {
            return Err(format!("existing folder {} contains symlink {:?}", path.display(), entry.file_name()));
        }
        if meta.uid() != my_uid {
            return Err(format!("existing folder {} contains foreign-owned entry {:?}", path.display(), entry.file_name()));
        }
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            return Err("existing state folder contains non-UTF-8 entries".into());
        };
        if s == "write-ledger" && meta.file_type().is_file() {
            continue;
        }
        if s == "kv_pages_v1" && meta.file_type().is_dir() {
            continue;
        }
        if is_state_identity_dir_name(s) && meta.file_type().is_dir() {
            continue;
        }
        return Err(format!("existing folder {} contains unrelated entry {s:?}", path.display()));
    }
    Ok(())
}

// A local filesystem and its actual block device must both be identifiable.
fn resolve_mountinfo_btrfs_source(proc: &Path, dev_id: &str) -> Option<String> {
    let text = std::fs::read_to_string(proc.join("self/mountinfo")).ok()?;
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 10 || fields[2] != dev_id {
            continue;
        }
        let sep = fields.iter().position(|&f| f == "-")?;
        let fs_type = *fields.get(sep + 1)?;
        let source = *fields.get(sep + 2)?;
        if fs_type == "btrfs" && source.starts_with("/dev/") {
            return Some(source.to_string());
        }
    }
    None
}

fn is_local_pci_nvme_controller(sys: &Path, ctrl_path: &Path) -> bool {
    let Ok(ctrl) = ctrl_path.canonicalize() else { return false };
    let Ok(rel) = ctrl.strip_prefix(sys.join("devices")) else { return false };
    let Some(first) = rel.iter().next() else { return false };
    first.as_bytes().starts_with(b"pci")
        && ctrl.parent().and_then(Path::file_name) == Some("nvme".as_ref())
}

fn local_ssd_block(sys: &Path, mut disk: PathBuf) -> bool {
    if disk.join("partition").exists() {
        disk.pop();
    }
    let Ok(relative) = disk.strip_prefix(sys.join("devices")) else { return false };
    let Some(first) = relative.iter().next() else { return false };
    let Some(name) = disk.file_name().and_then(|n| n.to_str()) else { return false };
    // Device-mapper, virtio and network volumes can report zero without a local SSD.
    let nvme_direct = first.as_bytes().starts_with(b"pci")
        && name.starts_with("nvme")
        && disk.ancestors().nth(2).and_then(Path::file_name) == Some("nvme".as_ref());
    let nvme_multipath = first == "virtual"
        && name.starts_with("nvme")
        && disk.parent().and_then(Path::file_name).and_then(|n| n.to_str()).is_some_and(|s| s.starts_with("nvme-subsys"))
        && disk.ancestors().nth(2).and_then(Path::file_name) == Some("nvme-subsystem".as_ref())
        && disk.parent().is_some_and(|subsys| {
            let Ok(entries) = std::fs::read_dir(subsys) else { return false };
            let mut found = false;
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let Some(s) = fname.to_str() else { continue };
                if let Some(rest) = s.strip_prefix("nvme") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        if !is_local_pci_nvme_controller(sys, &entry.path()) {
                            return false;
                        }
                        found = true;
                    }
                }
            }
            found
        });
    let sata = first.as_bytes().starts_with(b"pci")
        && name.starts_with("sd")
        && relative.iter().any(|p| {
            p.to_str().and_then(|s| s.strip_prefix("ata")).is_some_and(|n| n.parse::<u32>().is_ok())
        });
    let block = sys.join("block").join(name);
    if !(nvme_direct || nvme_multipath || sata) || !block.canonicalize().is_ok_and(|p| p == disk) {
        return false;
    }
    std::fs::read_to_string(block.join("queue/rotational")).is_ok_and(|v| v.trim() == "0")
}

fn local_ssd(sys: &Path, proc: &Path, dev: libc::dev_t, fs_type: i64) -> bool {
    if !matches!(fs_type, 0xef53 | 0x5846_5342 | 0xf2f5_2010 | 0x9123_683e) {
        return false; // ext, XFS, F2FS or Btrfs only
    }
    let id = format!("{}:{}", libc::major(dev), libc::minor(dev));
    let disk = match sys.join("dev/block").join(&id).canonicalize() {
        Ok(d) => d,
        Err(_) if fs_type == 0x9123_683e => {
            // Btrfs subvolumes report an anonymous st_dev (0:N); resolve the backing /dev block node from mountinfo.
            let Some(source) = resolve_mountinfo_btrfs_source(proc, &id) else { return false };
            let src_path = Path::new(&source);
            let name = if src_path.parent() == Some(Path::new("/dev")) {
                src_path.file_name().map(std::ffi::OsStr::to_os_string)
            } else {
                src_path.canonicalize().ok().and_then(|p| p.file_name().map(std::ffi::OsStr::to_os_string))
            };
            let Some(name) = name else { return false };
            let Ok(d) = sys.join("class/block").join(&name).canonicalize() else { return false };
            // If sys/fs/btrfs exposes multiple member devices for this volume, require every member to be a local SSD.
            if let Ok(entries) = std::fs::read_dir(sys.join("fs/btrfs")) {
                for entry in entries.flatten() {
                    let devices = entry.path().join("devices");
                    if devices.join(&name).exists() {
                        let Ok(members) = std::fs::read_dir(&devices) else { return false };
                        let mut count = 0usize;
                        for member in members.flatten() {
                            let Ok(m) = member.path().canonicalize() else { return false };
                            if !local_ssd_block(sys, m) {
                                return false;
                            }
                            count += 1;
                        }
                        return count > 0;
                    }
                }
            }
            d
        }
        Err(_) => return false,
    };
    local_ssd_block(sys, disk)
}

fn suggest_state_dir(family: &str, rope: Option<&str>) -> bool {
    FAMILY_CAPABILITIES
        .iter()
        .any(|c| c.id != FamilyId::Unknown && c.plugin_name == family && c.supports_state_dir)
        && !is_rope_non_plain(rope)
}

fn is_rope_non_plain(rope_env: Option<&str>) -> bool {
    rope_env.map(str::trim).is_some_and(|v| !v.is_empty() && !v.eq_ignore_ascii_case("plain"))
}

/// Inspect `path` against `engine/runtime/state_root.h` rules (ownership, permissions, no symlink ancestors,
/// non-system path, `statfs` local FS, `statvfs` free space) for the setup suggestion.
pub fn probe_live_state_dir(path: &Path) -> Result<StateDirProbe, String> {
    if !path.is_absolute() {
        return Err("state directory path is not absolute".into());
    }
    if path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err(format!("state directory path {} contains '..' components", path.display()));
    }
    if is_system_state_path(path) {
        return Err(format!("{} is a system or home directory", path.display()));
    }
    // SAFETY: geteuid and getegid have no preconditions.
    let my_uid = unsafe { libc::geteuid() };
    let my_gid = unsafe { libc::getegid() };

    // Walk every existing ancestor from leaf up to `/` so StateDisk::PrepareRoot will never reject it.
    let mut nearest_existing: Option<&Path> = None;
    for anc in path.ancestors() {
        match std::fs::symlink_metadata(anc) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!("{} is a symlink", anc.display()));
                }
                if !meta.file_type().is_dir() {
                    return Err(format!("{} is not a directory", anc.display()));
                }
                let uid = meta.uid();
                let gid = meta.gid();
                let mode = meta.mode();
                if anc == path {
                    if uid != my_uid {
                        return Err(format!("{} is owned by another user", anc.display()));
                    }
                    // Match state_root.h:229: leaf cannot be sticky or group/world writable.
                    if (mode & 0o1022) != 0 {
                        return Err(format!(
                            "{} has unsafe mode {:04o} (must not be sticky or writable by other users)",
                            anc.display(),
                            mode & 0o7777
                        ));
                    }
                    state_dir_has_no_foreign_files(path, my_uid)?;
                } else {
                    if uid != my_uid && uid != 0 {
                        return Err(format!("parent {} is owned by another user", anc.display()));
                    }
                    // Match state_root.h:138: permit S_IWGRP for User Private Groups (gid == my_gid),
                    // while rejecting world-writable or foreign-group-writable non-sticky parents.
                    let open_to_others = (mode & 0o002) != 0 || ((mode & 0o020) != 0 && gid != my_gid);
                    if open_to_others && (mode & 0o1000) == 0 {
                        return Err(format!(
                            "parent {} is writable by other users without sticky bit (mode {:04o})",
                            anc.display(),
                            mode & 0o7777
                        ));
                    }
                }
                if nearest_existing.is_none() {
                    nearest_existing = Some(anc);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("cannot inspect {}: {e}", anc.display())),
        }
    }
    let probe = nearest_existing.ok_or_else(|| format!("no existing ancestor for {}", path.display()))?;
    let cpath = CString::new(probe.as_os_str().as_bytes())
        .map_err(|_| format!("invalid path {}", probe.display()))?;
    // SAFETY: cpath is a valid NUL-terminated path.
    if unsafe { libc::access(cpath.as_ptr(), libc::W_OK | libc::X_OK) } != 0 {
        return Err(format!("{} is not writable", probe.display()));
    }
    let mut sfs: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: cpath is valid and sfs is valid writable memory.
    if unsafe { libc::statfs(cpath.as_ptr(), &mut sfs) } != 0 {
        return Err(format!("statfs {} failed: {}", probe.display(), std::io::Error::last_os_error()));
    }
    if let Some(fs_name) = unsuitable_state_fs_name(sfs.f_type) {
        return Err(format!("filesystem on {} is {fs_name}", probe.display()));
    }
    let dev = std::fs::metadata(probe).map_err(|e| e.to_string())?.dev();
    if !local_ssd(Path::new("/sys"), Path::new("/proc"), dev, sfs.f_type) {
        return Err("cannot confirm a local SSD".into());
    }
    let free_bytes = hf_hub::available_disk_bytes(probe)?;
    Ok(StateDirProbe { path: path.to_path_buf(), free_bytes })
}

/// Decide conservative `--state-dir` cap from a [`StateDirProbe`]: requires `>= 48 GiB` free, caps at
/// `min(64 GiB, 25% of free space)` rounded down.
pub fn decide_auto_state_dir(probe: Result<StateDirProbe, String>) -> Result<(PathBuf, u64), String> {
    let info = probe?;
    if info.free_bytes < AUTO_STATE_DIR_MIN_FREE_BYTES {
        return Err(format!(
            "only {:.1} GiB free on {} (setup recommends at least 48 GiB free)",
            info.free_bytes as f64 / (1u64 << 30) as f64,
            info.path.display()
        ));
    }
    let quarter_gib = (info.free_bytes / 4) >> 30;
    let cap_gib = quarter_gib.clamp(1, AUTO_STATE_DIR_MAX_CAP_GIB);
    Ok((info.path, cap_gib))
}

enum FitCheck {
    Ok,
    /// The layout also fits with this larger prefill pass.
    Prefill(i64),
    UmaRefused(String),
    HardError(String),
}

// Keep the selected context and vision mode. Step down streams or cache in the family's preferred order.
fn step_down_paged_defaults(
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
fn glm_prefill_default(
    run: memory_fit::GlmRun, streams: i64, ctx: i64, fits: impl Fn(memory_fit::GlmRun) -> bool,
) -> Option<i64> {
    let wide = memory_fit::GlmRun { prefill: super::glm5next_fit::WIDE_PREFILL, ..run };
    (run.prefill == 0 && !run.exact && streams == 1 && ctx >= wide.prefill && fits(wide)).then_some(wide.prefill)
}

#[allow(clippy::too_many_arguments)]
fn check_family_uma_fit(
    host: &HostMemory,
    fp: &uma_fit::CheckpointFootprint,
    qsa: Option<uma_fit::UmaBudget>,
    moe: &super::moe_fit::MoeFit,
    rec: &mut uma_fit::UmaDefaults,
    flags: &PreFlightFlags,
    parsed: &options::Args,
    run: memory_fit::GlmRun,
    inject_ctx: bool,
    kv_delta: i64,
) -> FitCheck {
    match fp.family {
        FamilyId::DeepseekV41 => {
            if let (Some(budget), Some(ref cfg)) = (uma_fit::budget_for_family(host, fp.family), &fp.deepseekv41_config) {
                let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                let eff_reserve_mib = flags.explicit_uma_reserve_mib.unwrap_or(rec.host_reserve_mib);
                let reserve_bytes = (eff_reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
                if eff_ctx > cfg.max_position_embeddings {
                    return FitCheck::HardError(format!(
                        "DeepSeek-V4.1 requested --ctx {eff_ctx} exceeds max_position_embeddings {}",
                        cfg.max_position_embeddings
                    ));
                }
                if eff_short_streams < 0 || (eff_short_streams > 0 && eff_short_streams >= eff_streams) {
                    return FitCheck::HardError(format!(
                        "DeepSeek-V4.1 --short-streams {eff_short_streams} must be in 0..{eff_streams}"
                    ));
                }
                if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx >= eff_ctx) {
                    return FitCheck::HardError(format!(
                        "DeepSeek-V4.1 --short-ctx {eff_short_ctx} must be in 1..{eff_ctx} when --short-streams > 0"
                    ));
                }
                if run.vision && !cfg.has_vision {
                    return FitCheck::HardError(format!(
                        "DeepSeek-V4.1 --vision: {}",
                        crate::vision::DEEPSEEKV41_TOWER_MISSING
                    ));
                }
                if fp.weights_bytes > 0 {
                    let full_streams = eff_streams - eff_short_streams;
                    let mtp_on = run.mtp && cfg.num_nextn_predict_layers > 0;
                    let check = |streams: i64, cache: i64| {
                        memory_fit::deepseekv41_layout_fits_uma_with_vision(
                            budget,
                            fp.weights_bytes,
                            reserve_bytes.saturating_add_signed(kv_delta),
                            cfg,
                            streams - eff_short_streams,
                            eff_ctx,
                            eff_short_streams,
                            eff_short_ctx,
                            cache,
                            run.prefill,
                            mtp_on,
                            run.vision,
                        )
                    };
                    if let Err(need) = check(eff_streams, eff_cache) {
                        if need == u64::MAX {
                            return FitCheck::HardError(format!(
                                "DeepSeek-V4.1 UMA memory fit refused: layout parameters out of range \
                                 ({eff_streams} streams, ctx {eff_ctx}, prefill {}). \
                                 Use --streams 1..8 and --prefill <= 4096.",
                                run.prefill
                            ));
                        }
                        if step_down_paged_defaults(fp.family, rec, parsed, |n, mib| check(n, mib).is_ok()) {
                            return FitCheck::Ok;
                        }
                        return FitCheck::UmaRefused(format!(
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
            FitCheck::Ok
        }
        FamilyId::Glm => {
            if let (Some(budget), Some(ref cfg)) = (uma_fit::budget_for_family(host, fp.family), &fp.glm5next_config) {
                let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                let eff_reserve_mib = flags.explicit_uma_reserve_mib.unwrap_or(rec.host_reserve_mib);
                let reserve_bytes = (eff_reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
                if eff_ctx > cfg.max_position_embeddings {
                    return FitCheck::HardError(format!(
                        "GLM-5.3-Flash requested --ctx {eff_ctx} exceeds max_position_embeddings {}",
                        cfg.max_position_embeddings
                    ));
                }
                if eff_short_streams < 0 || (eff_short_streams > 0 && eff_short_streams >= eff_streams) {
                    return FitCheck::HardError(format!(
                        "GLM-5.3-Flash --short-streams {eff_short_streams} must be in 0..{eff_streams}"
                    ));
                }
                if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx >= eff_ctx) {
                    return FitCheck::HardError(format!(
                        "GLM-5.3-Flash --short-ctx {eff_short_ctx} must be in 1..{eff_ctx} when --short-streams > 0"
                    ));
                }
                if run.vision && cfg.vision.is_none() {
                    return FitCheck::HardError(format!(
                        "GLM-5.3-Flash --vision: {}",
                        crate::vision::GLM5NEXT_TOWER_MISSING
                    ));
                }
                if fp.weights_bytes > 0 {
                    let full_streams = eff_streams - eff_short_streams;
                    let layout = |streams: i64, cache, run| {
                        memory_fit::glm5next_layout_fits_uma(
                            budget, fp.weights_bytes, reserve_bytes.saturating_add_signed(kv_delta), cfg,
                            streams - eff_short_streams, eff_ctx, eff_short_streams, eff_short_ctx, cache, run,
                        )
                    };
                    let check = |streams, cache| layout(streams, cache, run);
                    if let Err(need) = check(eff_streams, eff_cache) {
                        if step_down_paged_defaults(fp.family, rec, parsed, |n, mib| check(n, mib).is_ok()) {
                            return FitCheck::Ok;
                        }
                        return FitCheck::UmaRefused(format!(
                            "GLM-5.3-Flash UMA memory fit refused: {full_streams} full x {eff_ctx} ctx + \
                             {eff_short_streams} short x {eff_short_ctx} ctx + {eff_cache} MiB cache + \
                             {eff_reserve_mib} MiB reserve needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                             Lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                            need as f64 / (1u64 << 30) as f64,
                            budget as f64 / (1u64 << 30) as f64,
                            host.class.label()
                        ));
                    }
                    if let Some(rows) = glm_prefill_default(run, eff_streams, eff_ctx, |wide| layout(eff_streams, eff_cache, wide).is_ok()) {
                        return FitCheck::Prefill(rows);
                    }
                }
            }
            FitCheck::Ok
        }
        FamilyId::Inkling => {
            if moe.dflash
                || flags.has_streams
                || flags.has_ctx
                || flags.has_cache_mib
                || flags.has_host_reserve
                || flags.explicit_uma_reserve_mib.is_some()
                || flags.has_short_streams
                || flags.has_short_ctx
            {
                if let (Some(budget), Some(ref cfg)) = (uma_fit::budget_for_family(host, fp.family), &fp.inkling2_config) {
                    let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                    let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                    let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                    let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                    let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                    let eff_reserve_mib = flags.explicit_uma_reserve_mib.unwrap_or(rec.host_reserve_mib);
                    if eff_ctx > cfg.max_position_embeddings {
                        return FitCheck::HardError(format!(
                            "Inkling 2 requested --ctx {eff_ctx} exceeds model_max_length {}",
                            cfg.max_position_embeddings
                        ));
                    }
                    if eff_short_streams < 0 || eff_short_streams > eff_streams {
                        return FitCheck::HardError(format!(
                            "Inkling 2 --short-streams {eff_short_streams} out of range for --streams {eff_streams}"
                        ));
                    }
                    if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx > eff_ctx) {
                        return FitCheck::HardError(format!(
                            "Inkling 2 --short-ctx {eff_short_ctx} must be in 1..={eff_ctx} when --short-streams > 0"
                        ));
                    }
                    if fp.weights_bytes > 0 {
                        let full_streams = eff_streams - eff_short_streams;
                        let layout = uma_fit::UmaDefaults {
                            class: host.class, streams: eff_streams, ctx: eff_ctx,
                            short_streams: eff_short_streams, short_ctx: eff_short_ctx,
                            conversation_cache_mib: eff_cache, host_reserve_mib: eff_reserve_mib,
                        };
                        if let Err(need) = layout.inkling_fit(budget, fp, cfg, *moe, run.exact) {
                            return FitCheck::HardError(format!(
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
            FitCheck::Ok
        }
        FamilyId::MuseGlimmer => {
            if let (Some(budget), Some(ref cfg)) = (uma_fit::budget_for_family(host, fp.family), &fp.muse_glimmer_config) {
                let eff_streams = flags.explicit_streams.unwrap_or(rec.streams);
                let eff_ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
                let eff_short_streams = flags.explicit_short_streams.unwrap_or(rec.short_streams);
                let eff_short_ctx = flags.explicit_short_ctx.unwrap_or(rec.short_ctx);
                let eff_cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
                let eff_reserve_mib = flags.explicit_uma_reserve_mib.unwrap_or(rec.host_reserve_mib);
                let reserve_bytes = (eff_reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
                if eff_ctx > cfg.max_position_embeddings {
                    return FitCheck::HardError(format!(
                        "Muse-Glimmer requested --ctx {eff_ctx} exceeds max_position_embeddings {}",
                        cfg.max_position_embeddings
                    ));
                }
                if eff_short_streams < 0 || (eff_short_streams > 0 && eff_short_streams >= eff_streams) {
                    return FitCheck::HardError(format!(
                        "Muse-Glimmer --short-streams {eff_short_streams} must be in 0..{eff_streams}"
                    ));
                }
                if eff_short_streams > 0 && (eff_short_ctx <= 0 || eff_short_ctx >= eff_ctx) {
                    return FitCheck::HardError(format!(
                        "Muse-Glimmer --short-ctx {eff_short_ctx} must be in 1..{eff_ctx} when --short-streams > 0"
                    ));
                }
                if fp.weights_bytes > 0 {
                    let full_streams = eff_streams - eff_short_streams;
                    if let Err(need) = memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
                        budget,
                        fp.weights_bytes,
                        reserve_bytes,
                        cfg,
                        full_streams,
                        eff_ctx,
                        eff_short_streams,
                        eff_short_ctx,
                        eff_cache,
                        moe.prefill.unwrap_or(0),
                        moe.dflash,
                    ) {
                        return FitCheck::HardError(format!(
                            "Muse-Glimmer UMA memory fit refused: {full_streams} full x {eff_ctx} ctx + \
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
            FitCheck::Ok
        }
        FamilyId::Hy4 | FamilyId::NemoChonk => FitCheck::Ok,
        FamilyId::FlashNext | FamilyId::Qwen4Moe | FamilyId::Qwen4Dense | FamilyId::Unknown => {
            if fp.weights_bytes > 0 {
                if let (Some(need), Some(budget)) = (qsa, uma_fit::budget_for_family(host, fp.family)) {
                    if need.total() > budget {
                        let mode = if run.vision { "layout with vision" } else { "text-only layout" };
                        return FitCheck::UmaRefused(need.refusal(&format!("UMA memory fit: {mode}"), budget));
                    }
                }
            }
            FitCheck::Ok
        }
    }
}

/// Resolve the PLE margin before admission so both the check and the final argv use the same cache.
fn apply_ple_margin(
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
    let available_for_cache_and_reserve_mib = uma_fit::effective_budget_bytes(host)
        .map(|budget| budget.saturating_sub(need.device()) / (1u64 << 20));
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
        if let (Some(available), Some(reserve)) = (available_for_cache_and_reserve_mib, flags.explicit_uma_reserve_mib) {
            cache = cache.min(available.saturating_sub(reserve.max(0) as u64) as i64);
        }
        rec.conversation_cache_mib = cache;
        need.cache = (cache as u64) << 20;
    }
    let cache = flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib);
    let reserve = dec.effective_host_reserve_mib;
    let apply_reserve = paged_qsa || cache > 0;
    if apply_reserve && (!flags.has_host_reserve || dec.raised_reserve) {
        rec.host_reserve_mib = reserve;
        need.reserve = need.reserve.max((reserve as u64) << 20);
    }
    if !(apply_reserve && dec.raised_reserve) && cache == requested_cache_mib {
        return None;
    }
    if apply_reserve {
        Some(format!("crucible: PLE page-cache RAM margin ({margin_gib} GiB): --conversation-cache-mib {cache} --host-reserve-mib {reserve}"))
    } else {
        Some(format!("crucible: PLE page-cache RAM margin ({margin_gib} GiB): --conversation-cache-mib {cache}"))
    }
}

/// Check `--trunk` before a checkpoint download starts. `run.rs` makes the full check on the local checkpoint.
fn precheck_trunk(args: &[String], entry: Option<&catalog::CatalogEntry>) -> Result<(), String> {
    let Ok(parsed) = options::parser("crucible", "", 80).parse_args(args) else {
        return Ok(()); // Native serve prints its own usage.
    };
    let Some(raw) = options::Args(parsed).str("trunk") else { return Ok(()) };
    if let Some(entry) = entry.filter(|e| e.family != "nemochonk") {
        return Err(format!("--trunk is only supported for NemoChonk checkpoints, not {}", entry.alias));
    }
    let dir = resolve_cli_path(&raw)?;
    let exact = std::env::var("CRUCIBLE_EXACT").ok();
    super::nemochonk::trunk_option_fault(&dir, Path::new(&dir), exact.as_deref()).map_or(Ok(()), Err)
}

/// Resolve a path option such as `--dsv41-expert-store` the way `run.rs` resolves `m.expanduser` + `m.fs`: expand a
/// leading `~`, then anchor a relative path at the current directory, matching `--dflash` / `--lora`.
fn resolve_cli_path(raw: &str) -> Result<String, String> {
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
            super::run::home_of(Some(user))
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

/// Resolve the serve layout without probing or enabling an SSD state directory.
pub fn prepare_serve_with(
    argv: &[String],
    existing_ple_env: Option<&str>,
    host: &HostMemory,
    hf_opts: &HfOptions,
    mtp_opts: &MtpFetchOptions,
) -> Result<PreparedServe, String> {
    prepare_for_backend(argv, existing_ple_env, host, hf_opts, mtp_opts, std::env::var_os("CRUCIBLE_LOOP_ADAPTER").is_some())
}

fn prepare_for_backend(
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
    if !flags.no_auto_mtp && !flags.has_dflash && caps.auto_mtp_patch {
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
        } else if !ckpt.join(mtp_fetch::OUTPUT_NAME).is_file()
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
    // Use the serve parser for abbreviations, repeated flags and integers such as 4_096.
    let Ok(parsed) = options::parser("crucible", "", 80).parse_args(&out[1..]) else {
        // Native serve prints its own usage and exits before loading anything.
        return Ok(PreparedServe { argv: out, set_ple_host, notes });
    };
    let parsed = options::Args(parsed);
    let (kv_idle_seconds, kv_cold_seconds, kv_min_segments) = parsed.kv_pool_controls()?;
    let prefill_checkpoint_interval = parsed.prefill_checkpoint_interval()?;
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
            &ckpt,
        )
        .map_err(|e| e.to_string())?
    } else {
        if parsed.int("dsv41_expert_cache").is_some()
            || parsed.str("dsv41_expert_store").is_some()
            || parsed.flag("dsv41_expert_trace")
        {
            return Err("--dsv41-expert-cache/--dsv41-expert-store/--dsv41-expert-trace are for DeepSeek-V4.1-Flash checkpoints only".into());
        }
        None
    };
    let explicit_window = parsed.int("mtp_window");
    let window = explicit_window.unwrap_or(caps.default_mtp_window);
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
    let explicit_mem_reserve_gib = parsed.int("memory_reserve_gib");
    if explicit_mem_reserve_gib.is_some_and(|g| !(1..=128).contains(&g)) {
        return Err("--memory-reserve-gib must be in [1,128] GiB".into());
    }
    let mem_reserve_mib = explicit_mem_reserve_gib.map(|g| g * 1024);
    let vision_mode = options::VisionMode::from_args(&parsed);
    if vision_mode == options::VisionMode::On {
        if let Some(fault) = formats::tower_fault(&ckpt) {
            if family == FamilyId::DeepseekV41 {
                return Err(format!("DeepSeek-V4.1 --vision: {fault}"));
            }
            if family == FamilyId::Glm {
                return Err(format!("GLM-5.3-Flash --vision: {fault}"));
            }
            return Err(format!("--vision: {fault}"));
        }
    }
    if explicit_window.is_none() && caps.inject_mtp_window {
        out.splice(1..1, ["--mtp-window".into(), window.to_string()]);
    }

    // 4. 96 GB / 128 GB Strix Halo UMA auto-fit for omitted layout flags (inserted before `--` at index 1).
    if family == FamilyId::NemoChonk {
        // Disabling auto-fit does not bypass admission.
        let plan = super::nemochonk::preflight(&ckpt, &parsed, host)?;
        if plan.vision_degraded {
            let insert_pos = usize::from(!out.is_empty());
            out.insert(insert_pos, "--no-vision".into());
            notes.push(formats::VISION_DEGRADED_NOTE.into());
        }
        if !flags.no_auto_fit {
            let mut layout = Vec::new();
            let cache = super::nemochonk::DEFAULT_CACHE_MIB;
            for (dest, value) in [("ctx", plan.ctx), ("streams", plan.streams), ("conversation_cache_mib", cache)] {
                if parsed.get(dest).is_none() {
                    layout.extend([format!("--{}", dest.replace('_', "-")), value.to_string()]);
                }
            }
            out.splice(1..1, layout);
            notes.push(format!(
                "crucible: NemoChonk Nano Preview, {} x {} positions, vision {}, {} estimated bytes before cache and reserve",
                plan.streams,
                plan.ctx,
                if plan.vision { "on" } else { "off" },
                plan.device
            ));
        }
    } else if !flags.no_auto_fit && !parsed.flag("serial") {
        // The native parser resolves abbreviations, repeated flags and Python integer syntax.
        let mut flags = flags;
        let explicit_host = parsed.int("host_reserve_mib");
        let explicit_adm = parsed.int("admission_reserve_mib");
        if explicit_adm.is_some_and(|a| !(1024..=1_048_576).contains(&a)) {
            return Err("--admission-reserve-mib must be in [1024,1048576] MiB".into());
        }
        flags.explicit_ctx = parsed.int("ctx");
        flags.explicit_streams = parsed.int("streams");
        flags.explicit_cache_mib = parsed.int("conversation_cache_mib");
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
        let dtype = parsed.str("kv_cache_dtype");
        flags.has_dflash = parsed.str("dflash").is_some();
        let moe_base = super::moe_fit::MoeFit::resolve(
            parsed.int("moe_top_k"),
            parsed.int("prefill"),
            flags.has_dflash,
        )
        .with_tree(parsed.flag("dflash_tree"));
        let has_vision = formats::has_runnable_vision_tower(&ckpt);
        let initial_vision = match vision_mode {
            options::VisionMode::On => true,
            options::VisionMode::Off => false,
            options::VisionMode::Auto => has_vision,
        };
        let can_degrade =
            vision_mode == options::VisionMode::Auto && initial_vision && !options::vision_required_by_flags(&parsed);
        let attempts: &[bool] = if can_degrade { &[true, false] } else { &[initial_vision] };
        let mut resolved = None;
        let supports_paging = caps.kv_pool == KvPoolKind::QsaPaged;
        let full_paged = supports_paging && !static_backend;
        let full_cache = uma_fit::qsa_cache_mib(full_paged, parsed.str("pd_config").is_some());
        for (idx_try, &try_vision) in attempts.iter().enumerate() {
            let (fp, storage, moe) = uma_fit::measure_checkpoint_for_run(
                &ckpt,
                window,
                dtype.as_deref(),
                moe_base,
                try_vision,
                dsv41_expert_stream.as_ref(),
            )
            .map_err(|e| e.to_string())?;
            let run = memory_fit::GlmRun {
                prefill: moe.prefill.unwrap_or(0),
                mtp: window != 0,
                vision: try_vision,
                ..Default::default()
            };
            let Some(mut rec) = uma_fit::recommend_with_run(
                host,
                &fp,
                ple_host_active,
                run,
                moe,
                flags.explicit_uma_reserve_mib,
                full_cache,
            ) else {
                break;
            };
            let inject_ctx = !flags.has_ctx && !(flags.has_short_ctx && rec.ctx < CTX_DEFAULT);
            // Short QSA slots select a non-paged backend. Keep the full slots when paged controls are explicit.
            if (kv_idle_seconds.is_some()
                || kv_cold_seconds.is_some()
                || kv_min_segments != 0
                || prefill_checkpoint_interval != 0)
                && rec.short_streams > 0
                && !flags.has_streams && !flags.has_ctx && !flags.has_short_streams && !flags.has_short_ctx
            {
                rec.streams -= rec.short_streams;
                rec.short_streams = 0;
                rec.short_ctx = 0;
            }
            let inject_short = rec.short_streams > 0
                && !flags.has_streams
                && !flags.has_ctx
                && !flags.has_short_streams
                && !flags.has_short_ctx;
            let ctx = flags.explicit_ctx.unwrap_or(if inject_ctx { rec.ctx } else { CTX_DEFAULT });
            let kv_delta = uma_fit::kv_floor_delta(&fp, ctx, kv_min_segments);
            // Price only the slots that will reach the engine. Explicit --ctx or --streams suppresses
            // recommended short slots. The PLE margin must use the same pool as the vision check.
            let mut ple_margin_note = None;
            let short_streams = if inject_short { rec.short_streams } else { flags.explicit_short_streams.unwrap_or(0) };
            // Unknown checkpoints fall back to QSA weight/slot estimation without QSA sidecars or paged-KV claims.
            let is_qsa = fp.family.is_qsa() || fp.family == FamilyId::Unknown;
            let paged_qsa = full_paged && short_streams == 0;
            let qsa = is_qsa.then(|| {
                rec.conversation_cache_mib = if short_streams == 0 { full_cache } else { super::run::CONVERSATION_CACHE_MIB_DEFAULT };
                let mut need = uma_fit::QsaLayout {
                    streams: flags.explicit_streams.unwrap_or(rec.streams),
                    ctx,
                    short_streams,
                    short_ctx: if inject_short { rec.short_ctx } else { flags.explicit_short_ctx.unwrap_or(0) },
                    static_backend,
                    kv_min_segments,
                    cache_mib: flags.explicit_cache_mib.unwrap_or(rec.conversation_cache_mib),
                    reserve_mib: flags.explicit_uma_reserve_mib.unwrap_or(rec.host_reserve_mib),
                    ple_host_active,
                    vision: try_vision,
                }.budget(&ckpt, &fp, storage, moe);
                if ple_host_active && fp.ple_bytes > 0 {
                    ple_margin_note = apply_ple_margin(host, &flags, explicit_margin, paged_qsa, &mut rec, &mut need);
                }
                need
            });
            let degrade_this = can_degrade && try_vision;
            let fit = check_family_uma_fit(
                host, &fp, qsa, &moe, &mut rec, &flags, &parsed, run, inject_ctx,
                kv_delta,
            );
            let prefill = if let FitCheck::Prefill(rows) = fit { Some(rows) } else { None };
            match fit {
                FitCheck::Ok | FitCheck::Prefill(_) => {
                    resolved = Some((fp, rec, idx_try > 0, inject_short, ple_margin_note, paged_qsa, prefill));
                    break;
                }
                FitCheck::UmaRefused(msg) => {
                    if degrade_this {
                        continue;
                    }
                    return Err(msg);
                }
                FitCheck::HardError(msg) => return Err(msg),
            }
        }
        if let Some((fp, rec, vision_degraded, inject_short, ple_margin_note, paged_qsa, prefill)) = resolved {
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
            let paged_pool = match caps.kv_pool {
                KvPoolKind::QsaPaged => paged_qsa,
                KvPoolKind::AlwaysPaged => true,
                KvPoolKind::None => false,
            };
            if !flags.has_cache_mib {
                injected.push("--conversation-cache-mib".into());
                injected.push(chosen_cache_mib.to_string());
                applied.push(format!("--conversation-cache-mib {chosen_cache_mib}"));
                if !flags.has_host_reserve && (chosen_cache_mib > 0 || (paged_pool && caps.host_reserve_without_cache)) {
                    injected.push("--host-reserve-mib".into());
                    injected.push(chosen_reserve_mib.to_string());
                    applied.push(format!("--host-reserve-mib {chosen_reserve_mib}"));
                }
            } else if flags.has_cache_mib
                && !flags.has_host_reserve
                && (fp.family == FamilyId::DeepseekV41
                    || ((paged_qsa || flags.explicit_cache_mib.is_some_and(|c| c > 0))
                        && ple_host_active
                        && fp.ple_bytes > 0
                        && chosen_reserve_mib > 8192))
            {
                injected.push("--host-reserve-mib".into());
                injected.push(chosen_reserve_mib.to_string());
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

    if offline_needs_no_update_check {
        let insert_pos = usize::from(!out.is_empty());
        out.insert(insert_pos, "--no-update-check".into());
    }
    Ok(PreparedServe { argv: out, set_ple_host, notes })
}

fn reexec_after_update(exe_path: Option<&Path>, full_args: &[String]) -> i32 {
    let Some(exe) = exe_path else {
        eprintln!("crucible: updated successfully; re-exec skipped (binary path unavailable). Run the command again.");
        return 1;
    };
    if !exe.is_file() {
        eprintln!("crucible: updated successfully; re-exec skipped ({} missing). Run the command again.", exe.display());
        return 1;
    }
    let mut cmd = std::process::Command::new(exe);
    // One-shot guard prevents an update re-exec loop if version metadata lags.
    cmd.env("CRUCIBLE_NO_UPDATE_CHECK", "1");
    if let Some(a0) = full_args.first() {
        cmd.arg0(a0);
    }
    if full_args.len() > 1 {
        cmd.args(&full_args[1..]);
    }
    let err = cmd.exec();
    eprintln!("crucible: updated successfully; re-exec failed ({err}), run the command again.");
    1
}

/// Entrypoint for `crucible serve`: runs zero-config pre-flight and enters `cli::native::serve`.
pub fn run_serve(argv: Vec<String>) -> i32 {
    let (_, _, flags) = scan_serve_argv(&argv);
    if !flags.help_or_version {
        if let Err(err) = super::temp_env::check_process_temp_env() {
            eprintln!("crucible: error: {err}");
            return 2;
        }
        let exe_before = std::env::current_exe().ok();
        let outcome = update_check::maybe_prompt_on_cli(
            &crate::version::binary_version(),
            update_check::startup_disabled(flags.update_check, flags.no_update_check, std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref()),
            flags.offline,
            flags.systemd,
            true,
        );
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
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
    if !as_json && !update_check::startup_disabled(
        check_updates, no_update_check, std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
    ) {
        let exe_before = std::env::current_exe().ok();
        let outcome = update_check::maybe_prompt_on_cli(
            &crate::version::binary_version(),
            no_update_check,
            false,
            false,
            true,
        );
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
    }
    let host = uma_fit::probe_host(Path::new("/proc"), Path::new("/sys"));
    let cache_dir = hf_hub::default_hub_cache();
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
    if !as_json && !update_check::startup_disabled(
        check_updates, no_update_check, std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
    ) {
        let exe_before = std::env::current_exe().ok();
        let outcome = update_check::maybe_prompt_on_cli(
            &crate::version::binary_version(),
            no_update_check,
            false,
            false,
            true,
        );
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
    }
    let cache_dir = hf_hub::default_hub_cache();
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
        Some(gtt) if target_bytes > 0 && gtt >= target_bytes => {
            format!("{:.1} GB (ok)", gtt as f64 / 1e9)
        }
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

/// Interactive or `--model`-driven Step 2 & Step 3 of `crucible setup`: select a fitting model and summarize safe defaults.
/// Returns `Ok(Some((alias, snapshot_path)))` if a model was selected (and downloaded/verified), `Ok(None)` if skipped.
pub fn run_guided_model_step<R: BufRead, W: Write>(
    opts: &GuidedModelOpts<'_>,
    reader: &mut R,
    writer: &mut W,
    mut pull_fn: impl FnMut(&hf_hub::RepoSpec) -> Result<PathBuf, String>,
) -> Result<Option<(String, PathBuf)>, String> {
    let picks = catalog::setup_picks(opts.host);
    let selected: Option<&'static catalog::CatalogEntry> = if let Some(raw) = opts.explicit_model {
        let Some(entry) = catalog::find_alias(raw) else {
            return Err(format!(
                "unknown model alias {raw:?}. Run 'crucible models' to list supported aliases."
            ));
        };
        Some(entry)
    } else if opts.is_tty {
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
            None
        } else {
            let ans = line.trim().to_ascii_lowercase();
            if matches!(ans.as_str(), "s" | "skip" | "none") {
                None
            } else if ans.is_empty() {
                picks.first().copied()
            } else if let Ok(n) = ans.parse::<usize>() {
                if n >= 1 && n <= picks.len() {
                    Some(picks[n - 1])
                } else {
                    return Err(format!("selection {n} out of range (1..={})", picks.len()));
                }
            } else if let Some(entry) = catalog::find_alias(&ans) {
                Some(entry)
            } else {
                return Err(format!("unrecognized selection {ans:?}"));
            }
        }
    } else {
        None
    };

    let Some(entry) = selected else {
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
                let _ = writeln!(writer, "    Optional local SSD (300 GiB/day): --state-dir {} --state-disk-gib {cap}", dir.display());
            }
        }
    }
    let _ = writeln!(writer, "\nReady to serve:\n  crucible serve {}", entry.alias);
    Ok(Some((entry.alias.to_string(), snap_path)))
}

/// Entrypoint for `crucible setup [--check] [--dry-run] [--offline] [--model ALIAS] [--yes] [--dest DIR] [--pin-file PATH]`.
pub fn run_setup(args: &[String]) -> i32 {
    let mut check_only = false;
    let mut dry_run = false;
    let mut offline = false;
    let mut yes = false;
    let mut no_update_check = false;
    let mut check_updates = false;
    let mut allow_insecure_local = false;
    let mut model_alias: Option<String> = None;
    let mut dest: Option<PathBuf> = None;
    let mut pin_file: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible setup [--check] [--dry-run] [--offline] [--model ALIAS] [--yes] [--update-check | --no-update-check] [--dest DIR] [--pin-file PATH]\n\
                     \n\
                     Check host GPU, GTT memory, NVMe health, plugins, install the pinned ROCm runtime, and pick a model."
                );
                return 0;
            }
            "--check" => check_only = true,
            "--dry-run" => dry_run = true,
            "--offline" => offline = true,
            "--yes" | "-y" => yes = true,
            "--update-check" => check_updates = true,
            "--no-update-check" => no_update_check = true,
            "--allow-insecure-local" => allow_insecure_local = true,
            "--model" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible setup: --model requires a model alias (run 'crucible models')");
                    return 2;
                };
                model_alias = Some(v.clone());
                i += 1;
            }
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

    if !check_only && !dry_run && !offline && !update_check::startup_disabled(
        check_updates, no_update_check, std::env::var("CRUCIBLE_UPDATE_CHECK").ok().as_deref(),
    ) {
        let exe_before = std::env::current_exe().ok();
        let outcome = update_check::maybe_prompt_on_cli(
            &crate::version::binary_version(),
            no_update_check,
            offline,
            false,
            !yes,
        );
        if matches!(outcome, PromptOutcome::Updated { .. }) {
            let full_args: Vec<String> = std::env::args().collect();
            return reexec_after_update(exe_before.as_deref(), &full_args);
        }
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
    println!("GPU memory (GTT): {}", check_kernel_gtt(Path::new("/proc"), Path::new("/sys"), &host));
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
    let rocm_ready = if matches!(rt.state, "current" | "tested") && rt.source == "system" {
        println!("System ROCm {} is supported; no private runtime download needed.", rt.version.as_deref().unwrap_or(""));
        true
    } else {
        let Some(dest_base) = dest_base else {
            eprintln!("crucible setup: cannot determine install folder (set HOME, XDG_DATA_HOME, or pass --dest DIR)");
            return 1;
        };
        if rocm_setup::installed_ok(&dest_base, &pin) {
            println!("Private ROCm {} runtime is already installed in {}.", pin.rocm, dest_base.display());
            true
        } else if dry_run {
            println!(
                "Dry run: would download ROCm {} ({:.1} MiB) into {}.",
                pin.rocm,
                pin.download_bytes as f64 / (1u64 << 20) as f64,
                dest_base.display()
            );
            false
        } else if offline {
            eprintln!(
                "crucible setup: no supported ROCm runtime is installed and --offline is set (target {}).",
                dest_base.display()
            );
            return 1;
        } else {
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
                    true
                }
                Err(err) => {
                    eprintln!("crucible setup: error: {err}");
                    return 1;
                }
            }
        }
    };
    if let Some(ref raw_model) = model_alias {
        let Some(entry) = catalog::find_alias(raw_model) else {
            eprintln!("crucible setup: unknown model alias {raw_model:?}. Run 'crucible models' to list supported aliases.");
            return 2;
        };
        if dry_run {
            let cached = catalog::entry_cached(entry, &hf_hub::default_hub_cache());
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
    if dry_run || !rocm_ready {
        return 0;
    }

    let is_tty = !yes && update_check::stdin_stdout_are_tty();
    if model_alias.is_none() && !is_tty {
        return 0;
    }
    let cache_dir = hf_hub::default_hub_cache();
    let hf_opts = HfOptions { offline, allow_insecure_local, ..HfOptions::default() };
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    let chosen = match run_guided_model_step(
        &GuidedModelOpts {
            host: &host,
            cache_dir: &cache_dir,
            explicit_model: model_alias.as_deref(),
            is_tty,
            offline,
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
        if is_tty && !offline {
            let _ = write!(writer, "Start server now? [y/N] ");
            let _ = writer.flush();
            let mut ans = String::new();
            let nread = reader.by_ref().take(64).read_line(&mut ans).unwrap_or(0);
            if nread > 0 && matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                drop(reader);
                drop(writer);
                // Re-exec `crucible serve --no-update-check <snapshot_path>` so bin/crucible.rs runs private ROCm
                // re-exec and server allocator setup, skips duplicate update prompts, and avoids alias collisions.
                if let Ok(exe) = std::env::current_exe() {
                    let err = std::process::Command::new(&exe)
                        .arg("serve")
                        .arg("--no-update-check")
                        .arg(&snap_path)
                        .env("CRUCIBLE_NO_UPDATE_CHECK", "1")
                        .exec();
                    eprintln!("crucible setup: failed to exec {} serve: {err}", exe.display());
                    return 1;
                }
                return run_serve(vec![
                    "crucible".into(),
                    "--no-update-check".into(),
                    snap_path.to_string_lossy().into_owned(),
                ]);
            }
        }
    }
    0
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
            fp.weights_bytes + fp.head_screen_bytes + 12 * fp.slot_256k_bytes + ((11264 + 4096 + 512) << 20);
        let host = HostMemory {
            mem_total_kb: Some(budget / 1024),
            mem_available_kb: None,
            hard_cap_kb: None,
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
        // 113 GiB minus 11 GiB reserve, 4 GiB cushion, phase scratch and 30 GiB weights:
        // 12 bounded slots fit, but 12 full slots do not (both BF16 and FP32 pools).
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(113 * 1024 * 1024),
            mem_available_kb: None,
            hard_cap_kb: None,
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
    fn paged_kv_controls_keep_auto_fit_from_selecting_short_slots() {
        let dir = std::env::temp_dir().join(format!("crucible-kv-fit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(94 * 1024 * 1024),
            mem_available_kb: Some(76 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Mid96G,
        };
        let prepare = |extra: &[&str]| {
            let mut argv = vec!["crucible".into(), "--offline".into(), "--no-state-dir".into(), dir.to_string_lossy().into_owned()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap().argv
        };
        assert!(prepare(&[]).iter().any(|s| s == "--short-streams"));
        for option in
            [["--kv-idle-shrink-seconds", "0"], ["--kv-cold-max-idle-seconds", "600"], ["--kv-min-segments", "2"]]
        {
            let args = prepare(&option);
            assert!(!args.iter().any(|s| s == "--short-streams"), "{args:?}");
            assert!(args.windows(2).any(|w| w == ["--streams", "1"]), "{args:?}");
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
            hard_cap_kb: None,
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
            hard_cap_kb: None,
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
    fn colocated_qwen_keeps_vision_cache_and_ple_reserve() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-colocated-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480}}"#).unwrap();
        std::fs::write(dir.join("ngram_embedding.safetensors"), [0; 64]).unwrap();
        std::fs::write(dir.join("vision_k6.safetensors"), [0; 4096]).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(128 << 20), mem_available_kb: Some(64 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        let argv = ["crucible", "--offline", "--no-state-dir", dir.to_str().unwrap(), "--streams", "3",
            "--ctx", "524288", "--vision", "--fit", "off"].map(String::from);
        let prepare = |args: &[String]| prepare_serve_with(args, Some("1"), &host, &HfOptions::default(), &MtpFetchOptions::default());
        let prepared = prepare(&argv).unwrap();
        for pair in [["--streams", "3"], ["--conversation-cache-mib", "0"], ["--host-reserve-mib", "14336"]] {
            assert!(prepared.argv.windows(2).any(|w| w == pair), "{:?}", prepared.argv);
        }
        let mut raised = argv.to_vec();
        raised.extend(["--host-reserve-mib=8192".into(), "--prompt-cache-ram-margin-gib=16".into()]);
        let notes = prepare(&raised).unwrap().notes;
        assert!(notes.iter().any(|n| n.contains("--host-reserve-mib 16384")), "{notes:?}");
        let tight = HostMemory { mem_available_kb: Some(53 << 20), ..host.clone() };
        let prepare_reserved = |args: &[String]| {
            prepare_serve_with(args, Some("1"), &tight, &HfOptions::default(), &MtpFetchOptions::default())
        };
        let mut reserved = argv.to_vec();
        reserved.extend(["--admission-reserve-mib".into(), "20480".into()]);
        let admitted = prepare_reserved(&reserved).unwrap();
        let cache = |prep: &PreparedServe| {
            let pos = prep.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
            prep.argv[pos + 1].parse::<i64>().unwrap()
        };
        assert_eq!(cache(&admitted), 0, "{:?}", admitted.argv);
        reserved.extend(["--host-reserve-mib".into(), "14336".into()]);
        assert_eq!(cache(&prepare_reserved(&reserved).unwrap()), cache(&admitted));
        reserved.extend(["--conversation-cache-mib".into(), "9700".into()]);
        assert!(prepare_reserved(&reserved).unwrap_err().contains("cache 9700 MiB"));
        let mut large = argv.to_vec();
        large.extend(["--kv-min-segments".into(), "128".into()]);
        let err = prepare(&large).unwrap_err();
        assert!(err.contains("shared KV pool (segment floor)") && err.contains("cache 0 MiB"), "{err}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn opt_in_update_requires_a_bare_flag() {
        for arg in ["--update-check=false", "--update-check=0", "--update-check="] {
            let (_, _, flags) = scan_serve_argv(&["crucible", arg, "ckpt"].map(String::from));
            assert!(!flags.update_check, "{arg}");
        }
    }

    #[test]
    fn opt_in_zero_idle_allows_glm_to_drop_the_host_cache() {
        let parser = options::parser("serve", "", 80);
        // --cache-idle-minutes 0 allows dropping cache even in serial mode, and batch mode allows --cache-probation 0.
        for extra in [&["--cache-idle-minutes", "0"][..], &["--serial", "--cache-idle-minutes", "0"][..], &["--cache-probation", "0"][..]] {
            let mut argv = vec!["model".to_string()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            let args = options::Args(parser.parse_args(&argv).unwrap());
            let mut rec = uma_fit::UmaDefaults {
                class: MemoryClass::Full128G, streams: 2, ctx: 262144, short_streams: 0, short_ctx: 0,
                conversation_cache_mib: 2048, host_reserve_mib: 11264,
            };
            assert!(step_down_paged_defaults(FamilyId::Glm, &mut rec, &args, |_, cache| cache == 0), "{extra:?}");
            assert_eq!(rec.conversation_cache_mib, 0, "{extra:?}");
        }
        // When !has_cache_at_zero (--serial), any explicit --cache-probation (0 or 1) requires a nonzero cache
        // so step_down_paged_defaults agrees with run.rs and batch_backend.rs.
        for prob in ["0", "1"] {
            let args = options::Args(
                parser
                    .parse_args(&["model", "--serial", "--cache-probation", prob].map(String::from))
                    .unwrap(),
            );
            let mut rec = uma_fit::UmaDefaults {
                class: MemoryClass::Full128G, streams: 2, ctx: 262144, short_streams: 0, short_ctx: 0,
                conversation_cache_mib: 2048, host_reserve_mib: 11264,
            };
            assert!(
                !step_down_paged_defaults(FamilyId::Glm, &mut rec, &args, |_, cache| cache == 0),
                "--serial --cache-probation {prob} must not drop cache to 0"
            );
        }
        // When --short-streams is omitted (parser defaults it to 0), rec.short_streams still bounds stream step-down.
        let omitted_short = options::Args(parser.parse_args(&["model".to_string()]).unwrap());
        let mut rec = uma_fit::UmaDefaults {
            class: MemoryClass::Full128G, streams: 4, ctx: 262144, short_streams: 2, short_ctx: 65536,
            conversation_cache_mib: 2048, host_reserve_mib: 11264,
        };
        assert!(
            !step_down_paged_defaults(FamilyId::Glm, &mut rec, &omitted_short, |streams, _| streams <= 2),
            "step_down_paged_defaults must not lower streams to <= rec.short_streams"
        );
    }

    #[test]
    fn glm_paged_kv_steps_to_zero_cache_with_state_dir_and_keeps_host_reserve() {
        let parser = options::parser("serve", "", 80);
        let args = options::Args(
            parser
                .parse_args(
                    &["model", "--state-dir", "/tmp/states", "--host-reserve-mib", "6144"].map(String::from),
                )
                .unwrap(),
        );
        let mut rec = uma_fit::UmaDefaults {
            class: MemoryClass::Full128G,
            streams: 2,
            ctx: 262144,
            short_streams: 0,
            short_ctx: 0,
            conversation_cache_mib: 2048,
            host_reserve_mib: 11264,
        };
        assert!(step_down_paged_defaults(FamilyId::Glm, &mut rec, &args, |_, cache| cache == 0));
        assert_eq!(rec.conversation_cache_mib, 0);

        // When GLM auto-fit chooses 0 MiB cache (tight 128 GB memory), --host-reserve-mib is still injected.
        let dir = std::env::temp_dir().join(format!("crucible-zc-glm-zero-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":109000000000}}"#)
            .unwrap();
        let host = HostMemory {
            mem_total_kb: Some(124 << 20),
            mem_available_kb: Some(117 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let argv = ["crucible", "--offline", "--no-auto-mtp", "--state-dir", "/tmp/states", dir.to_str().unwrap()]
            .map(String::from);
        let prep = prepare_for_backend(&argv, None, &host, &Default::default(), &Default::default(), true).unwrap();
        assert!(prep.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep.argv);
        assert!(prep.argv.iter().any(|a| a == "--host-reserve-mib"), "{:?}", prep.argv);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_glm_stream_prefills_4096_rows_only_when_the_same_layout_still_fits() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-glm-prefill-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
        let prepare = |available_kb: u64, extra: &[&str]| {
            let host = HostMemory {
                mem_total_kb: Some(124 << 20), mem_available_kb: Some(available_kb), hard_cap_kb: None,
                kfd_gfx: vec![], class: MemoryClass::Full128G,
            };
            let mut argv = ["crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap()].map(String::from).to_vec();
            argv.extend(extra.iter().map(|s| s.to_string()));
            prepare_for_backend(&argv, None, &host, &Default::default(), &Default::default(), true)
        };
        let count = |prep: &PreparedServe, flag: &str| prep.argv.iter().filter(|a| *a == flag).count();
        let has = |prep: &PreparedServe, flag: &str, value: &str| prep.argv.windows(2).any(|w| w == [flag, value]);

        let roomy = prepare(120 << 20, &["--streams", "1"]).unwrap();
        assert!(has(&roomy, "--prefill", "4096"), "{:?}", roomy.argv);
        assert_eq!(count(&prepare(120 << 20, &["--streams", "2"]).unwrap(), "--prefill"), 0);
        // An explicit value stays the only one. Zero selects the engine default.
        for rows in ["0", "2048", "4096"] {
            let prep = prepare(120 << 20, &["--streams", "1", "--prefill", rows]).unwrap();
            assert!(has(&prep, "--prefill", rows) && count(&prep, "--prefill") == 1, "{:?}", prep.argv);
        }
        assert_eq!(count(&prepare(120 << 20, &["--streams", "1", "--ctx", "2048"]).unwrap(), "--prefill"), 0);

        // Find the least memory that starts this layout. The wide pass needs exactly its workspace on top.
        let layout = ["--streams", "1", "--ctx", "262144", "--conversation-cache-mib", "2048"];
        let least = |wide: bool| {
            let (mut low, mut high) = (0u64, 120 << 20);
            while low + 1 < high {
                let mid = (low + high) / 2;
                let ok = prepare(mid, &layout).is_ok_and(|p| !wide || count(&p, "--prefill") == 1);
                if ok { high = mid } else { low = mid }
            }
            high
        };
        let (narrow_kb, wide_kb) = (least(false), least(true));
        assert_eq!((wide_kb - narrow_kb) * 1024, 4_921_775_872 - 3_184_981_760);
        for flag in ["--streams", "--ctx", "--conversation-cache-mib"] {
            assert_eq!(count(&prepare(narrow_kb, &layout).unwrap(), flag), 1);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exact_glm_keeps_the_engine_prefill() {
        let run = memory_fit::GlmRun { exact: true, ..Default::default() };
        assert_eq!(glm_prefill_default(run, 1, 262_144, |_| true), None);
        let run = memory_fit::GlmRun { exact: false, ..run };
        assert_eq!(glm_prefill_default(run, 1, 262_144, |_| true), Some(4096));
        assert_eq!(glm_prefill_default(run, 4, 262_144, |_| true), None);
        assert_eq!(glm_prefill_default(run, 1, 262_144, |_| false), None);
    }

    #[test]
    fn opt_in_loop_adapter_prices_cache_before_stream_selection() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-loop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":64424509440}}"#).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(94 << 20), mem_available_kb: None, hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Mid96G,
        };
        let argv = ["crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap()].map(String::from);
        let prep = prepare_for_backend(&argv, None, &host, &Default::default(), &Default::default(), true).unwrap();
        for pair in [["--streams", "3"], ["--short-streams", "1"], ["--conversation-cache-mib", "2048"]] {
            assert!(prep.argv.windows(2).any(|w| w == pair), "{:?}", prep.argv);
        }
        std::fs::remove_dir_all(dir).unwrap();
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
            hard_cap_kb: None,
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
            Ok("8") => [0, 290, 1750],
            _ => [0, 260, 1720],
        };
        assert_eq!([cache(false, "0"), cache(true, "0"), cache(true, "4096")], expected);

        // A larger segment floor does not allocate separate host snapshots.
        let clamped = |floor: &str| {
            let argv = ["crucible", "--no-auto-mtp", dir.to_str().unwrap(), "--streams", "1", "--ctx", "262144",
                "--mtp-window", "0", "--host-reserve-mib", "26624", "--no-vision", "--kv-min-segments", floor]
                .map(String::from);
            let prep = prepare_serve_with(&argv, None, &host, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
            let pos = prep.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
            prep.argv[pos + 1].parse::<i64>().unwrap()
        };
        assert_eq!(clamped("0"), clamped("1"));
        assert_eq!((clamped("16"), clamped("17")), (0, 0));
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
            hard_cap_kb: None,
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

        // Explicit --conversation-cache-mib 0 on a non-paged PLE model must not raise reserve or emit PLE margin note.
        let argv_no_cache: Vec<String> = [
            "crucible",
            "--no-auto-mtp",
            "--conversation-cache-mib",
            "0",
            dir.to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let prep_no_cache =
            prepare_serve_with(&argv_no_cache, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default())
                .unwrap();
        assert!(
            !prep_no_cache.notes.iter().any(|n| n.contains("PLE page-cache RAM margin")),
            "cache=0 non-paged PLE must not emit PLE margin note: {:?}",
            prep_no_cache.notes
        );
        assert!(
            !prep_no_cache.argv.iter().any(|a| a == "--host-reserve-mib"),
            "cache=0 non-paged PLE must not inject --host-reserve-mib: {:?}",
            prep_no_cache.argv
        );

        // Tight RAM that clamps default cache down to 0 on non-paged PLE must not raise reserve or refuse a fitting layout.
        let host_tight = HostMemory {
            mem_total_kb: Some(88 * 1024 * 1024),
            mem_available_kb: Some(86 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Mid96G,
        };
        let prep_tight =
            prepare_serve_with(&argv_def, None, &host_tight, &HfOptions::default(), &MtpFetchOptions::default())
                .unwrap();
        let tight_cache_pos = prep_tight.argv.iter().position(|a| a == "--conversation-cache-mib").unwrap();
        assert_eq!(prep_tight.argv[tight_cache_pos + 1], "0");
        assert!(
            !prep_tight.argv.iter().any(|a| a == "--host-reserve-mib"),
            "clamped cache=0 non-paged PLE must not inject --host-reserve-mib: {:?}",
            prep_tight.argv
        );
        for note in &prep_tight.notes {
            if note.contains("PLE page-cache RAM margin") {
                assert!(
                    !note.contains("--host-reserve-mib"),
                    "clamped cache=0 note must omit --host-reserve-mib: {note}"
                );
            }
        }

        // Explicit positive --conversation-cache-mib on non-paged PLE still raises host reserve and emits note.
        let argv_pos_cache: Vec<String> = [
            "crucible",
            "--no-auto-mtp",
            "--conversation-cache-mib",
            "1024",
            dir.to_str().unwrap(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let prep_pos =
            prepare_serve_with(&argv_pos_cache, None, &host_96, &HfOptions::default(), &MtpFetchOptions::default())
                .unwrap();
        let pos_res = prep_pos.argv.iter().position(|a| a == "--host-reserve-mib").unwrap();
        assert_eq!(prep_pos.argv[pos_res + 1], "14336");
        assert!(prep_pos.notes.iter().any(|n| n.contains("PLE page-cache RAM margin") && n.contains("--host-reserve-mib 14336")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn opt_in_state_dir_even_with_free_space() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-statedir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();

        let host_128 = HostMemory {
            mem_total_kb: Some(125 * 1024 * 1024),
            mem_available_kb: Some(120 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let argv = ["crucible", "--no-auto-mtp", dir.to_str().unwrap()].map(String::from);

        let p_500 = || Ok(StateDirProbe { path: PathBuf::from("/var/cache/crucible-test/states"), free_bytes: 500u64 << 30 });
        let prep = prepare_serve_with(&argv, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(!prep.argv.iter().any(|a| a.starts_with("--state-")), "{:?}", prep.argv);
        assert!(prep.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep.argv);
        assert_eq!(decide_auto_state_dir(p_500()).unwrap().1, 64);
        assert!(decide_auto_state_dir(Ok(StateDirProbe { path: dir.clone(), free_bytes: 32u64 << 30 })).is_err());
        assert_eq!(unsuitable_state_fs_name(0x0102_1994), Some("tmpfs"));
        assert_eq!(unsuitable_state_fs_name(0x2fc1_2fc1), Some("ZFS"));
        assert_eq!(unsuitable_state_fs_name(0x0000_6969), Some("NFS"));
        assert_eq!(unsuitable_state_fs_name(0xEF53), None);

        // --no-state-dir opts out cleanly and is stripped from serve argv.
        let argv_no = ["crucible", "--no-auto-mtp", "--no-state-dir", dir.to_str().unwrap()].map(String::from);
        let prep_no = prepare_serve_with(&argv_no, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(!prep_no.argv.iter().any(|a| a == "--state-dir" || a == "--no-state-dir"), "{:?}", prep_no.argv);

        // Explicit --state-dir is preserved without overriding.
        let argv_exp = ["crucible", "--no-auto-mtp", "--state-dir", "/mnt/nvme/states", dir.to_str().unwrap()].map(String::from);
        let prep_exp = prepare_serve_with(&argv_exp, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert_eq!(prep_exp.argv.iter().filter(|a| a.as_str() == "--state-dir").count(), 1);

        // --offline appends --no-update-check so NativeStartup never contacts GitHub.
        let argv_off = ["crucible", "--no-auto-mtp", "--offline", dir.to_str().unwrap()].map(String::from);
        let prep_off = prepare_serve_with(&argv_off, None, &host_128, &HfOptions::default(), &MtpFetchOptions::default()).unwrap();
        assert!(prep_off.argv.iter().any(|a| a == "--no-update-check"), "{:?}", prep_off.argv);

        // 8. H4: probe_live_state_dir rejects system dirs, symlink ancestors, and world-writable non-sticky parents;
        // Non-plain RoPE suppresses the setup suggestion.
        assert!(is_rope_non_plain(Some("auto:2")));
        assert!(is_rope_non_plain(Some("yarn:4")));
        assert!(!is_rope_non_plain(Some("plain")));
        assert!(!is_rope_non_plain(None));
        assert!(probe_live_state_dir(Path::new("/var/lib/crucible/states")).is_err());
        let probe_tmp = std::env::temp_dir().join(format!("crucible-zc-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&probe_tmp);
        let open_parent = probe_tmp.join("open");
        std::fs::create_dir_all(&open_parent).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&probe_tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&open_parent, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(probe_live_state_dir(&open_parent.join("states")).is_err());
        let sym_parent = probe_tmp.join("sym-parent");
        std::os::unix::fs::symlink(probe_tmp.join("missing-target"), &sym_parent).unwrap();
        assert!(probe_live_state_dir(&sym_parent.join("states")).is_err());
        // M-R2-2: reject '..' components, sticky leaf dir, and a regular file pretending to be an identity dir.
        assert!(probe_live_state_dir(&probe_tmp.join("x/../states")).is_err());
        let sticky_leaf = probe_tmp.join("sticky-leaf");
        std::fs::create_dir_all(&sticky_leaf).unwrap();
        std::fs::set_permissions(&sticky_leaf, std::fs::Permissions::from_mode(0o1700)).unwrap();
        assert!(probe_live_state_dir(&sticky_leaf).is_err());
        let bad_ident_leaf = probe_tmp.join("bad-ident-leaf");
        std::fs::create_dir_all(&bad_ident_leaf).unwrap();
        std::fs::set_permissions(&bad_ident_leaf, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::write(bad_ident_leaf.join("0123456789abcdef-0123456789abcdef-0123456789abcdef"), b"not-a-dir").unwrap();
        assert!(probe_live_state_dir(&bad_ident_leaf).is_err());
        // Directory named `write-ledger` (must be regular file) is rejected.
        let bad_ledger_leaf = probe_tmp.join("bad-ledger-leaf");
        std::fs::create_dir_all(bad_ledger_leaf.join("write-ledger")).unwrap();
        std::fs::set_permissions(&bad_ledger_leaf, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(probe_live_state_dir(&bad_ledger_leaf).is_err());
        // M-R2-1: 0o775 parent owned by current user's primary group passes parent permission check
        // (fails only if /tmp is tmpfs, never with "writable by other users").
        let upg_parent = probe_tmp.join("upg-parent");
        std::fs::create_dir_all(&upg_parent).unwrap();
        std::fs::set_permissions(&upg_parent, std::fs::Permissions::from_mode(0o775)).unwrap();
        if let Err(err) = probe_live_state_dir(&upg_parent.join("states")) {
            assert!(!err.contains("writable by other users"), "UPG 0775 parent wrongly rejected: {err}");
        }
        let _ = std::fs::remove_dir_all(&probe_tmp);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn opt_in_setup_only_recommends_supported_disk_tiers() {
        for family in ["qwen4", "flashnext", "nemochonk", "glm5next", "deepseekv41"] {
            assert!(suggest_state_dir(family, None));
            assert!(!suggest_state_dir(family, Some("yarn:2")));
        }
        assert!(!suggest_state_dir("inkling2", None));
        assert!(!suggest_state_dir("unknown", None));
    }

    #[test]
    fn opt_in_setup_requires_a_local_solid_state_device() {
        let root = std::env::temp_dir().join(format!("crucible-ssd-sys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let sys = root.join("sys");
        let proc = root.join("proc");
        std::fs::create_dir_all(proc.join("self")).unwrap();
        let disk = sys.join("devices/pci0000:00/0000:01:00.0/nvme/nvme0/nvme0n1");
        std::fs::create_dir_all(sys.join("block")).unwrap();
        std::fs::create_dir_all(sys.join("class/block")).unwrap();
        std::os::unix::fs::symlink(&disk, sys.join("block/nvme0n1")).unwrap();
        std::fs::create_dir_all(disk.join("nvme0n1p1")).unwrap();
        std::os::unix::fs::symlink(disk.join("nvme0n1p1"), sys.join("class/block/nvme0n1p1")).unwrap();
        std::fs::create_dir_all(disk.join("queue")).unwrap();
        std::fs::create_dir_all(sys.join("dev/block")).unwrap();
        std::os::unix::fs::symlink(disk.join("nvme0n1p1"), sys.join("dev/block/259:1")).unwrap();
        std::fs::write(disk.join("nvme0n1p1/partition"), "1").unwrap();
        let dev = libc::makedev(259, 1);
        let check = |fs| local_ssd(&sys, &proc, dev, fs);
        assert!(!check(0xef53));
        for (value, expected) in [("0\n", true), ("1", false), ("?", false), ("0", true)] {
            std::fs::write(disk.join("queue/rotational"), value).unwrap();
            assert_eq!(check(0xef53), expected);
            for fs in [0x6969, 0xff53_4d42, 0x0102_1994, 0x794c_7630, 0] {
                assert!(!check(fs));
            }
        }
        // Btrfs subvolume with anonymous st_dev (0:25) resolves backing /dev/nvme0n1p1 through mountinfo.
        std::fs::write(
            proc.join("self/mountinfo"),
            "26 1 0:25 /@ / rw,relatime shared:1 - btrfs /dev/nvme0n1p1 rw,ssd\n",
        )
        .unwrap();
        std::fs::write(disk.join("queue/rotational"), "0\n").unwrap();
        assert!(local_ssd(&sys, &proc, libc::makedev(0, 25), 0x9123_683e));
        std::fs::write(disk.join("queue/rotational"), "1\n").unwrap();
        assert!(!local_ssd(&sys, &proc, libc::makedev(0, 25), 0x9123_683e));
        std::fs::write(disk.join("queue/rotational"), "0\n").unwrap();

        // Native Linux NVMe multipath (nvme_core.multipath=Y) backed by local PCIe controller passes;
        // nvme-fabrics controller under nvme-subsystem is rejected.
        let mp_ctrl = sys.join("devices/pci0000:00/0000:02:00.0/nvme/nvme2");
        let mp_subsys = sys.join("devices/virtual/nvme-subsystem/nvme-subsys2");
        let mp_ns = mp_subsys.join("nvme2n1");
        std::fs::create_dir_all(&mp_ctrl).unwrap();
        std::fs::create_dir_all(mp_ns.join("queue")).unwrap();
        std::fs::write(mp_ns.join("queue/rotational"), "0\n").unwrap();
        std::os::unix::fs::symlink(&mp_ctrl, mp_subsys.join("nvme2")).unwrap();
        std::os::unix::fs::symlink(&mp_ns, sys.join("dev/block/259:20")).unwrap();
        std::os::unix::fs::symlink(&mp_ns, sys.join("block/nvme2n1")).unwrap();
        assert!(local_ssd(&sys, &proc, libc::makedev(259, 20), 0xef53));

        let fab_ctrl = sys.join("devices/virtual/nvme-fabrics/ctl/nvme3");
        let fab_subsys = sys.join("devices/virtual/nvme-subsystem/nvme-subsys3");
        let fab_ns = fab_subsys.join("nvme3n1");
        std::fs::create_dir_all(&fab_ctrl).unwrap();
        std::fs::create_dir_all(fab_ns.join("queue")).unwrap();
        std::fs::write(fab_ns.join("queue/rotational"), "0\n").unwrap();
        std::os::unix::fs::symlink(&fab_ctrl, fab_subsys.join("nvme3")).unwrap();
        std::os::unix::fs::symlink(&fab_ns, sys.join("dev/block/259:30")).unwrap();
        std::os::unix::fs::symlink(&fab_ns, sys.join("block/nvme3n1")).unwrap();
        assert!(!local_ssd(&sys, &proc, libc::makedev(259, 30), 0xef53));

        assert!(!local_ssd(&sys, &proc, libc::makedev(8, 0), 0xef53));
        for (id, path, expected) in [
            (0, "pci0000:00/ata1/host1/block/sda", true),
            (1, "pci0000:00/virtio0/block/vda", false),
            (2, "virtual/block/loop0", false),
            (3, "virtual/nvme-fabrics/ctl/nvme1/nvme1n1", false),
        ] {
            let device = sys.join("devices").join(path);
            std::fs::create_dir_all(device.join("queue")).unwrap();
            std::fs::write(device.join("queue/rotational"), "0").unwrap();
            std::os::unix::fs::symlink(&device, sys.join("dev/block").join(format!("8:{id}"))).unwrap();
            std::os::unix::fs::symlink(&device, sys.join("block").join(device.file_name().unwrap())).unwrap();
            assert_eq!(local_ssd(&sys, &proc, libc::makedev(8, id), 0xef53), expected, "{path}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn guided_setup_model_picker_and_gtt_nvme_checks() {
        let root = std::env::temp_dir().join(format!("crucible-zc-guided-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let proc_dir = root.join("proc");
        let sys_dir = root.join("sys");
        let cache_dir = root.join("hub");
        std::fs::create_dir_all(sys_dir.join("class/drm/card0/device")).unwrap();
        std::fs::create_dir_all(sys_dir.join("class/nvme/nvme0/hwmon/hwmon1")).unwrap();
        std::fs::create_dir_all(&proc_dir).unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();
        std::fs::write(sys_dir.join("class/drm/card0/device/mem_info_gtt_total"), "68719476736\n").unwrap();
        std::fs::write(proc_dir.join("cmdline"), "root=/dev/nvme0n1p2 quiet\n").unwrap();
        std::fs::write(sys_dir.join("class/nvme/nvme0/hwmon/hwmon1/temp1_input"), "52000\n").unwrap();

        let host_128 = HostMemory {
            mem_total_kb: Some(125 * 1024 * 1024),
            mem_available_kb: Some(120 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let gtt_msg = check_kernel_gtt(&proc_dir, &sys_dir, &host_128);
        assert!(gtt_msg.contains("amdgpu.gttsize=126976 ttm.pages_limit=32505856"), "{gtt_msg}");
        assert_eq!(read_nvme_max_temp_c(&sys_dir), Some(52));

        // Guided picker: pressing Enter chooses pick #1 (nemochonk on 128 GB) and invokes pull_fn.
        let mut out = Vec::new();
        let mut pulled = None;
        let chosen = run_guided_model_step(
            &GuidedModelOpts {
                host: &host_128,
                cache_dir: &cache_dir,
                explicit_model: None,
                is_tty: true,
                offline: false,
            },
            &mut std::io::Cursor::new(b"\n".as_slice()),
            &mut out,
            |spec| {
                pulled = Some(spec.repo_id());
                Ok(cache_dir.join("fake-snap"))
            },
        )
        .unwrap();
        assert_eq!(chosen.as_ref().map(|(a, _)| a.as_str()), Some("nemochonk"));
        assert_eq!(chosen.as_ref().map(|(_, p)| p.as_path()), Some(cache_dir.join("fake-snap").as_path()));
        assert_eq!(pulled.as_deref(), Some("mistralai/NemoChonk-Nano-95B-A7B-Preview"));
        let txt = String::from_utf8(out).unwrap();
        assert!(txt.contains("crucible serve nemochonk") && txt.contains("SSD KV cache: off by default"), "{txt}");

        // EOF on stdin (Ctrl-D) skips cleanly without downloading pick #1 (M4 regression).
        let mut out_eof = Vec::new();
        let mut pulled_eof = false;
        let chosen_eof = run_guided_model_step(
            &GuidedModelOpts {
                host: &host_128,
                cache_dir: &cache_dir,
                explicit_model: None,
                is_tty: true,
                offline: false,
            },
            &mut std::io::Cursor::new(b"".as_slice()),
            &mut out_eof,
            |_| {
                pulled_eof = true;
                Ok(cache_dir.join("never"))
            },
        )
        .unwrap();
        assert!(chosen_eof.is_none() && !pulled_eof);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_vision_degrades_gracefully_on_tight_uma_and_memory_reserve_gib_guides_fit() {
        let root = std::env::temp_dir().join(format!("crucible-zc-autovis-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let hf = HfOptions { offline: true, ..HfOptions::default() };
        let mtp = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };

        // 1. Qwen4 MoE with vision_k6.safetensors: vision stays ON when UMA fits, degrades with one-line note when tight.
        let q4 = root.join("q4");
        std::fs::create_dir_all(&q4).unwrap();
        std::fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(q4.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
        std::fs::write(q4.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
        let q4_s = q4.to_string_lossy().into_owned();

        let host_128 = HostMemory {
            mem_total_kb: Some(125 * 1024 * 1024),
            mem_available_kb: Some(120 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let prep_ok = prepare_serve_with(
            &["crucible", "--no-auto-mtp", &q4_s].map(String::from),
            None,
            &host_128,
            &hf,
            &mtp,
        )
        .unwrap();
        assert!(!prep_ok.argv.iter().any(|a| a == "--no-vision"), "{:?}", prep_ok.argv);
        assert!(!prep_ok.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", prep_ok.notes);

        // Compute exact budget that fits text-only 2x256K + 2048 MiB cache + 8192 MiB reserve, NOT +448 MiB vision scratch.
        let (fp_txt, storage_txt, moe_txt) = uma_fit::measure_checkpoint_for_run(
            &q4,
            0,
            None,
            super::super::moe_fit::MoeFit::default(),
            false,
            None,
        )
        .unwrap();
        let text_need = uma_fit::QsaLayout {
            streams: 2, ctx: CTX_DEFAULT, cache_mib: 2048, reserve_mib: 8192, ..Default::default()
        }.budget(&q4, &fp_txt, storage_txt, moe_txt).total();
        let tight_host = HostMemory {
            mem_total_kb: Some((text_need + (64 << 20)) / 1024),
            mem_available_kb: Some((text_need + (64 << 20)) / 1024),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Small,
        };
        let prep_deg = prepare_serve_with(
            &[
                "crucible",
                "--no-auto-mtp",
                &q4_s,
                "--streams",
                "2",
                "--ctx",
                "262144",
                "--conversation-cache-mib",
                "2048",
                "--host-reserve-mib",
                "8192",
            ]
            .map(String::from),
            None,
            &tight_host,
            &hf,
            &mtp,
        )
        .unwrap();
        assert!(prep_deg.argv.iter().any(|a| a == "--no-vision"), "{:?}", prep_deg.argv);
        assert!(prep_deg.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", prep_deg.notes);

        let mut large_floor = prep_deg.argv.clone();
        large_floor.extend(["--kv-min-segments".into(), "128".into(), "--no-auto-mtp".into()]);
        let refused = prepare_serve_with(&large_floor, None, &tight_host, &hf, &mtp);
        assert!(matches!(refused, Err(ref msg) if msg.contains("UMA memory fit")));

        // Explicit --no-vision produces no degradation note and no duplicate flag.
        let prep_off = prepare_serve_with(
            &[
                "crucible",
                "--no-auto-mtp",
                &q4_s,
                "--no-vision",
                "--streams",
                "2",
                "--ctx",
                "262144",
                "--conversation-cache-mib",
                "2048",
                "--host-reserve-mib",
                "8192",
            ]
            .map(String::from),
            None,
            &tight_host,
            &hf,
            &mtp,
        )
        .unwrap();
        assert_eq!(prep_off.argv.iter().filter(|a| a.as_str() == "--no-vision").count(), 1);
        assert!(!prep_off.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE));

        // 2. --memory-reserve-gib guides auto-fit and avoids injecting conflicting --host-reserve-mib.
        let prep_res = prepare_serve_with(
            &["crucible", "--no-auto-mtp", &q4_s, "--memory-reserve-gib", "40"].map(String::from),
            None,
            &host_128,
            &hf,
            &mtp,
        )
        .unwrap();
        assert!(!prep_res.argv.iter().any(|a| a == "--host-reserve-mib"), "{:?}", prep_res.argv);
        let st_idx = prep_res.argv.iter().position(|a| a == "--streams").unwrap();
        let st_with_40g: i64 = prep_res.argv[st_idx + 1].parse().unwrap();
        let st_idx_def = prep_ok.argv.iter().position(|a| a == "--streams").unwrap();
        let st_def: i64 = prep_ok.argv[st_idx_def + 1].parse().unwrap();
        assert!(st_with_40g < st_def, "40 GiB reserve ({st_with_40g}) must fit fewer streams than default ({st_def})");

        // 3. Inkling 2 Mini: silent text-only by default; explicit --vision fails closed.
        let ink = root.join("ink");
        std::fs::create_dir_all(&ink).unwrap();
        std::fs::write(ink.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
        let ink_s = ink.to_string_lossy().into_owned();
        let prep_ink = prepare_serve_with(&["crucible", &ink_s].map(String::from), None, &host_128, &hf, &mtp).unwrap();
        assert!(!prep_ink.argv.iter().any(|a| a == "--no-vision"));
        assert!(!prep_ink.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE));
        let err_ink = prepare_serve_with(&["crucible", &ink_s, "--vision"].map(String::from), None, &host_128, &hf, &mtp)
            .unwrap_err();
        assert!(err_ink.contains("text-only"), "{err_ink}");

        // 4. Out-of-range --memory-reserve-gib fails cleanly in prepare_serve_with.
        assert!(prepare_serve_with(
            &["crucible", "--no-auto-mtp", &q4_s, "--memory-reserve-gib", "0"].map(String::from),
            None,
            &host_128,
            &hf,
            &mtp,
        )
        .is_err());

        // 5. H1 + M1 + M2 regressions:
        //    - Explicit --vision fails closed on tight_host (never skips UMA fit).
        let err_vis = prepare_serve_with(
            &[
                "crucible",
                "--no-auto-mtp",
                &q4_s,
                "--vision",
                "--streams",
                "2",
                "--ctx",
                "262144",
                "--conversation-cache-mib",
                "2048",
                "--host-reserve-mib",
                "8192",
            ]
            .map(String::from),
            None,
            &tight_host,
            &hf,
            &mtp,
        )
        .unwrap_err();
        assert!(err_vis.contains("UMA memory fit"), "{err_vis}");

        //    - M1: explicit --vision-max-pixels or --max-body-mib > 64 fails closed on tight_host without degrading.
        for extra in [vec!["--vision-max-pixels", "1000000"], vec!["--max-body-mib", "128"]] {
            let mut argv = vec![
                "crucible",
                "--no-auto-mtp",
                &q4_s,
                "--streams",
                "2",
                "--ctx",
                "262144",
                "--conversation-cache-mib",
                "2048",
                "--host-reserve-mib",
                "8192",
            ];
            argv.extend(extra);
            let err_req =
                prepare_serve_with(&argv.into_iter().map(String::from).collect::<Vec<_>>(), None, &tight_host, &hf, &mtp)
                    .unwrap_err();
            assert!(err_req.contains("UMA memory fit"), "{err_req}");
        }

        //    - M2: when even text-only exceeds UMA, prepare_serve_with fails cleanly and never emits VISION_DEGRADED_NOTE.
        let impossible_host = HostMemory {
            mem_total_kb: Some(16 * 1024 * 1024),
            mem_available_kb: Some(16 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Small,
        };
        let err_txt = prepare_serve_with(
            &[
                "crucible",
                "--no-auto-mtp",
                &q4_s,
                "--streams",
                "2",
                "--ctx",
                "262144",
                "--conversation-cache-mib",
                "2048",
                "--host-reserve-mib",
                "8192",
            ]
            .map(String::from),
            None,
            &impossible_host,
            &hf,
            &mtp,
        )
        .unwrap_err();
        assert!(err_txt.contains("text-only layout"), "{err_txt}");

        // 6. M4 regression: Qwen4-27B Dense scales UMA fit by --ctx and --short-ctx instead of hardcoding slot_256k_bytes.
        let dense = root.join("q4-dense");
        std::fs::create_dir_all(&dense).unwrap();
        std::fs::write(
            dense.join("config.json"),
            r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":64,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"indexer_compress_ratio":4,"max_position_embeddings":524288}}"#,
        )
        .unwrap();
        std::fs::write(dense.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480}}"#).unwrap();
        std::fs::write(dense.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
        let dense_s = dense.to_string_lossy().into_owned();
        let (fp_d, st_d, moe_d) = uma_fit::measure_checkpoint_for_run(
            &dense,
            0,
            None,
            super::super::moe_fit::MoeFit::default(),
            true,
            None,
        )
        .unwrap();
        let dense_need = |ctx| uma_fit::QsaLayout {
            streams: 4, ctx, cache_mib: 2048, reserve_mib: 8192, vision: true, ..Default::default()
        }.budget(&dense, &fp_d, st_d, moe_d).total();
        let need_d_32k = dense_need(32_768);
        let need_d_524k = dense_need(524_288);
        assert!(need_d_524k > need_d_32k + (8u64 << 30));
        let mid_dense_host = HostMemory {
            mem_total_kb: Some((need_d_32k + (512 << 20)) / 1024),
            mem_available_kb: Some((need_d_32k + (512 << 20)) / 1024),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Small,
        };
        // 32K fits with explicit --vision; 524K refuses with explicit --vision.
        assert!(prepare_serve_with(
            &[
                "crucible", "--no-auto-mtp", &dense_s, "--vision", "--streams", "4", "--ctx", "32768",
                "--conversation-cache-mib", "2048", "--host-reserve-mib", "8192",
            ]
            .map(String::from),
            None,
            &mid_dense_host,
            &hf,
            &mtp,
        )
        .is_ok());
        assert!(prepare_serve_with(
            &[
                "crucible", "--no-auto-mtp", &dense_s, "--vision", "--streams", "4", "--ctx", "524288",
                "--conversation-cache-mib", "2048", "--host-reserve-mib", "8192",
            ]
            .map(String::from),
            None,
            &mid_dense_host,
            &hf,
            &mtp,
        )
        .is_err());

        // 7. L1 regression: --admission-reserve-mib guides UMA fit and explicit lower --admission-reserve-mib wins over --memory-reserve-gib.
        assert!(prepare_serve_with(
            &[
                "crucible", "--no-auto-mtp", &q4_s, "--vision", "--streams", "2", "--ctx", "262144",
                "--conversation-cache-mib", "2048", "--admission-reserve-mib", "16384",
            ]
            .map(String::from),
            None,
            &tight_host,
            &hf,
            &mtp,
        )
        .is_err());
        // With --memory-reserve-gib 16 and explicit lower --admission-reserve-mib 4096, vision fits tight_host.
        let prep_lower_adm = prepare_serve_with(
            &[
                "crucible", "--no-auto-mtp", &q4_s, "--vision", "--streams", "2", "--ctx", "262144",
                "--conversation-cache-mib", "2048", "--memory-reserve-gib", "16", "--admission-reserve-mib", "4096",
            ]
            .map(String::from),
            None,
            &tight_host,
            &hf,
            &mtp,
        );
        assert!(prep_lower_adm.is_ok(), "explicit lower --admission-reserve-mib must win: {prep_lower_adm:?}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn state_dir_accepts_kv_pages_v1_subdir_for_shared_state_root() {
        let dir = std::env::temp_dir().join(format!("crucible-zero-cfg-kv-pages-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("kv_pages_v1")).unwrap();
        std::fs::write(dir.join("write-ledger"), b"20261218 0\n").unwrap();
        let uid = unsafe { libc::geteuid() };
        assert!(state_dir_has_no_foreign_files(&dir, uid).is_ok());
        // Still rejects unrelated foreign directories.
        std::fs::create_dir_all(dir.join("unrelated_dir")).unwrap();
        assert!(state_dir_has_no_foreign_files(&dir, uid).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dsv41_expert_store_path_resolves_relative_and_absolute() {
        assert_eq!(resolve_cli_path("").unwrap(), "");
        assert_eq!(
            resolve_cli_path("/tmp/./sidecar//").unwrap(),
            options::normalize_path("/tmp/sidecar")
        );
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(
            resolve_cli_path("relative/sidecar").unwrap(),
            cwd.join("relative/sidecar").to_string_lossy()
        );
        let stream = uma_fit::resolve_dsv41_expert_stream(
            Some(512),
            None,
            false,
            std::path::Path::new("/tmp/ckpt/"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(stream.store_dir, std::path::PathBuf::from("/tmp/ckpt-expert-sidecar"));
    }

    #[test]
    fn muse_glimmer_prepare_serve_refuses_oversized_layout_on_64g() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-mg-oversized-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let weights = 18u64 << 30;
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":202048,"sliding_window":2048,"max_position_embeddings":1048576}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
        )
        .unwrap();
        let host_64 = HostMemory {
            mem_total_kb: Some(61 << 20),
            mem_available_kb: Some(56 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Low64G,
        };
        let argv = [
            "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
            "--streams", "8", "--ctx", "1048576",
        ]
        .map(String::from);
        let err = prepare_serve_with(&argv, None, &host_64, &Default::default(), &Default::default())
            .expect_err("oversized 8x1M Muse-Glimmer on 64 GB host must be refused");
        assert!(err.contains("Muse-Glimmer"), "err={err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v41_injects_mtp_window_and_steps_down_1m_with_state_dir() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-dsv41-stepdown-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
        )
        .unwrap();
        // ~114.35 GiB weights: fits 8x256K with 1024 MiB cache, needs cache=0 (and fewer streams if needed) for 1M.
        let weights = 122_782_000_000u64;
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
        )
        .unwrap();
        // 124.5 GiB available: 256K picks cache=1024 (~124.4 GiB), while explicit --ctx 1048576 adds +2 KV segments
        // (~445 MiB -> ~124.8 GiB) and must step implicit cache down to 0 (~123.8 GiB) via CacheFirst step-down.
        let host_128 = HostMemory {
            mem_total_kb: Some(125 << 20),
            mem_available_kb: Some((124 << 20) + (512 << 10)),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let sd = dir.join("states");
        let argv = [
            "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
            "--ctx", "1048576", "--state-dir", sd.to_str().unwrap(),
        ]
        .map(String::from);
        let prep = prepare_serve_with(&argv, None, &host_128, &Default::default(), &Default::default())
            .expect("DeepSeek-V4.1 1M with --state-dir must step down cache to 0 and succeed");
        assert!(prep.argv.windows(2).any(|w| w == ["--mtp-window", "4096"]), "{:?}", prep.argv);
        assert!(prep.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep.argv);
        assert!(prep.argv.iter().any(|a| a == "--host-reserve-mib"), "{:?}", prep.argv);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn glm_tight_memory_steps_down_streams_without_kv_delta() {
        let dir = std::env::temp_dir().join(format!("crucible-zc-glm-tight-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text","max_position_embeddings":1048576,"num_nextn_predict_layers":1}}"#,
        )
        .unwrap();
        // ~105.2 GiB weights: 8x256K fits 124 GiB, while explicit --ctx 524288 (kv_delta == 0) exceeds 124 GiB
        // at 8 streams and must step down streams before refusing.
        let weights = 113_000_000_000u64;
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
        )
        .unwrap();
        let host_ample = HostMemory {
            mem_total_kb: Some(125 << 20),
            mem_available_kb: Some(124 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        // Explicit --ctx 524288 with kv_min_segments == 0 (kv_delta == 0) must step down streams/cache instead of refusing.
        let argv = [
            "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
            "--ctx", "524288",
        ]
        .map(String::from);
        let prep = prepare_serve_with(&argv, None, &host_ample, &Default::default(), &Default::default())
            .expect("GLM explicit --ctx 524288 with kv_delta==0 must step down streams/cache instead of refusing");
        let streams_pos = prep.argv.iter().position(|a| a == "--streams").unwrap();
        let streams: i64 = prep.argv[streams_pos + 1].parse().unwrap();
        assert!(streams < 8, "expected streams stepped down below 8, got {:?} (argv={:?})", streams, prep.argv);

        // Tighter memory with explicit --ctx 262144 (kv_delta == 0) also steps down streams cleanly.
        let host_tight = HostMemory {
            mem_total_kb: Some(125 << 20),
            mem_available_kb: Some(122 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let argv_256 = [
            "crucible", "--offline", "--no-auto-mtp", dir.to_str().unwrap(),
            "--ctx", "262144",
        ]
        .map(String::from);
        let prep_256 = prepare_serve_with(&argv_256, None, &host_tight, &Default::default(), &Default::default())
            .expect("GLM explicit --ctx 262144 on tight memory must step down cleanly");
        let s256_pos = prep_256.argv.iter().position(|a| a == "--streams").unwrap();
        let s256: i64 = prep_256.argv[s256_pos + 1].parse().unwrap();
        assert!(s256 < 8, "expected streams stepped down below 8, got {:?} (argv={:?})", s256, prep_256.argv);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
