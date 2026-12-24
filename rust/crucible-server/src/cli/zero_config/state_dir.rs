//! SSD KV-cache state directory validation, local block-device probing, and auto-cap policy.
use crate::cli::family::{FamilyId, FAMILY_CAPABILITIES};
use crate::cli::hf_hub;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// Minimum free space on the SSD state-dir mount for the setup suggestion (48 GiB).
pub const AUTO_STATE_DIR_MIN_FREE_BYTES: u64 = 48u64 << 30;
/// Maximum suggested SSD KV spillover cap (64 GiB).
pub const AUTO_STATE_DIR_MAX_CAP_GIB: u64 = 64;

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
pub(super) fn state_dir_has_no_foreign_files(path: &Path, my_uid: u32) -> Result<(), String> {
    let entries =
        std::fs::read_dir(path).map_err(|e| format!("cannot read state folder {}: {e}", path.display()))?;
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
            return Err(format!(
                "existing folder {} contains foreign-owned entry {:?}",
                path.display(),
                entry.file_name()
            ));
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
    first.as_bytes().starts_with(b"pci") && ctrl.parent().and_then(Path::file_name) == Some("nvme".as_ref())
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
        && disk
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .is_some_and(|s| s.starts_with("nvme-subsys"))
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

pub(super) fn local_ssd(sys: &Path, proc: &Path, dev: libc::dev_t, fs_type: i64) -> bool {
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

pub(super) fn suggest_state_dir(family: &str, rope: Option<&str>) -> bool {
    FAMILY_CAPABILITIES
        .iter()
        .any(|c| c.id != FamilyId::Unknown && c.plugin_name == family && c.supports_state_dir)
        && !is_rope_non_plain(rope)
}

pub(super) fn is_rope_non_plain(rope_env: Option<&str>) -> bool {
    rope_env.map(str::trim).is_some_and(|v| !v.is_empty() && !v.eq_ignore_ascii_case("plain"))
}

fn validate_state_dir_ancestors(path: &Path, my_uid: u32, my_gid: u32) -> Result<&Path, String> {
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
                let (uid, gid, mode) = (meta.uid(), meta.gid(), meta.mode());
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
    nearest_existing.ok_or_else(|| format!("no existing ancestor for {}", path.display()))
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
    let (my_uid, my_gid) = unsafe { (libc::geteuid(), libc::getegid()) };
    let probe = validate_state_dir_ancestors(path, my_uid, my_gid)?;
    let cpath = CString::new(probe.as_os_str().as_bytes()).map_err(|_| format!("invalid path {}", probe.display()))?;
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
