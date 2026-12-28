//! Crash-safe atomic directory activation, stale stage cleanup, and `openat`/`O_NOFOLLOW` sidecar helpers.
use ring::rand::{SecureRandom, SystemRandom};
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

pub(super) fn my_euid() -> u32 {
    // SAFETY: geteuid has no preconditions.
    unsafe { libc::geteuid() }
}

pub(super) fn verify_owned_dir(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!("refusing symlinked cache directory {}", path.display()));
    }
    if !meta.file_type().is_dir() {
        return Err(format!("cache path {} is not a directory", path.display()));
    }
    if meta.uid() != my_euid() {
        return Err(format!("refusing cache directory {} owned by another user", path.display()));
    }
    Ok(())
}

pub(super) fn ensure_owned_dir(path: &Path) -> Result<(), String> {
    if fs::symlink_metadata(path).is_err() {
        fs::create_dir_all(path).map_err(|e| format!("mkdir {} failed: {e}", path.display()))?;
    }
    verify_owned_dir(path)
}

/// Non-blocking exclusive advisory `flock` guard on a private `0600` regular file owned by `euid`.
/// Explicitly calls `LOCK_UN` on drop so a sibling thread's concurrent `fork()` cannot keep the lock held.
pub(super) struct FlockFile(File);

impl FlockFile {
    pub(super) fn acquire(lock_path: &Path, label: &str, busy_msg: &str) -> Result<Self, String> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .mode(0o600)
            .open(lock_path)
            .map_err(|e| format!("cannot open {label} {}: {e}", lock_path.display()))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("cannot stat {label} {}: {e}", lock_path.display()))?;
        if !meta.file_type().is_file() || meta.uid() != my_euid() {
            return Err(format!("refusing untrusted {label} {}", lock_path.display()));
        }
        // SAFETY: flock operates on an open regular file descriptor owned by `file`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(busy_msg.to_string());
        }
        Ok(Self(file))
    }
}

impl Drop for FlockFile {
    fn drop(&mut self) {
        // SAFETY: unlocks the open file description owned by `self.0` before closing it.
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

pub(super) fn random_hex_suffix() -> Result<String, String> {
    let mut raw = [0u8; 8];
    SystemRandom::new()
        .fill(&mut raw)
        .map_err(|_| "cannot read random bytes from the system".to_string())?;
    Ok(raw.iter().map(|b| format!("{b:02x}")).collect())
}

pub(super) fn sync_dir(dir: &Path) {
    if let Ok(f) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(dir)
    {
        let _ = f.sync_all();
    }
}

#[cfg(target_os = "linux")]
fn try_rename_exchange(stage: &Path, dest: &Path) -> Result<bool, String> {
    let c_stage =
        CString::new(stage.as_os_str().as_bytes()).map_err(|_| format!("invalid stage path {}", stage.display()))?;
    let c_dest =
        CString::new(dest.as_os_str().as_bytes()).map_err(|_| format!("invalid dest path {}", dest.display()))?;
    // SAFETY: c_stage and c_dest are valid NUL-terminated paths for renameat2(RENAME_EXCHANGE).
    let rc = unsafe {
        libc::renameat2(libc::AT_FDCWD, c_stage.as_ptr(), libc::AT_FDCWD, c_dest.as_ptr(), libc::RENAME_EXCHANGE)
    };
    if rc == 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    if matches!(err.raw_os_error(), Some(libc::ENOSYS | libc::EINVAL | libc::EXDEV | libc::EOPNOTSUPP)) {
        return Ok(false);
    }
    Err(format!("activate {} via rename exchange failed: {err}", dest.display()))
}

#[cfg(not(target_os = "linux"))]
fn try_rename_exchange(_stage: &Path, _dest: &Path) -> Result<bool, String> {
    Ok(false)
}

/// Atomically replace `dest` with `stage`. Uses Linux `renameat2(RENAME_EXCHANGE)` when `dest` exists so there
/// is no window where `dest` is missing, with backup-rename fallback on `ENOSYS`/`EINVAL`/`EXDEV`/`EOPNOTSUPP`.
pub(super) fn activate_dir_atomic(stage: &Path, dest: &Path, old: &Path) -> Result<(), String> {
    match fs::symlink_metadata(dest) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            fs::rename(stage, dest).map_err(|e| format!("activate {} failed: {e}", dest.display()))?;
            if let Some(parent) = dest.parent() {
                sync_dir(parent);
            }
            return Ok(());
        }
        Err(e) => return Err(format!("cannot inspect {}: {e}", dest.display())),
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!("refusing symlinked destination {}", dest.display()));
            }
            if !meta.file_type().is_dir() {
                return Err(format!("destination {} is not a directory", dest.display()));
            }
        }
    }

    if try_rename_exchange(stage, dest)? {
        if let Some(parent) = dest.parent() {
            sync_dir(parent);
        }
        // After RENAME_EXCHANGE, the previous directory resides at `stage`.
        let _ = fs::remove_dir_all(stage);
        return Ok(());
    }

    fs::rename(dest, old).map_err(|e| format!("backup {} failed: {e}", dest.display()))?;
    if let Err(e) = fs::rename(stage, dest) {
        if fs::symlink_metadata(old).is_ok() {
            let _ = fs::rename(old, dest);
        }
        return Err(format!("activate {} failed: {e}", dest.display()));
    }
    if let Some(parent) = dest.parent() {
        sync_dir(parent);
    }
    let _ = fs::remove_dir_all(old);
    Ok(())
}

/// Under an exclusive parent lock, restore the newest valid `old_prefix` or `new_prefix` directory when `dest`
/// is missing, then prune remaining stale non-symlink `euid`-owned stage directories. Returns `Ok(true)` when
/// `dest` was restored from a backup or stage directory.
pub(super) fn recover_or_clean_dir(
    parent: &Path,
    dest: &Path,
    old_prefix: &str,
    new_prefix: &str,
    is_valid: impl Fn(&Path) -> bool,
) -> Result<bool, String> {
    let dest_missing = match fs::symlink_metadata(dest) {
        Ok(_) => false,
        Err(e) if e.kind() == ErrorKind::NotFound => true,
        Err(e) => return Err(format!("cannot inspect {}: {e}", dest.display())),
    };
    let entries = match fs::read_dir(parent) {
        Ok(e) => e,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("cannot scan {}: {e}", parent.display())),
    };
    let euid = my_euid();
    let dest_name = dest.file_name();
    let mut candidates: Vec<(i64, i64, bool, PathBuf)> = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let fname = entry.file_name();
        if dest_name.is_some_and(|dn| dn == fname.as_os_str()) {
            continue;
        }
        let Some(name_str) = fname.to_str() else { continue };
        let is_new = name_str.starts_with(new_prefix);
        let is_old = name_str.starts_with(old_prefix);
        if !is_new && !is_old {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else { continue };
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() || meta.uid() != euid {
            continue;
        }
        candidates.push((meta.mtime(), meta.mtime_nsec(), is_new, path));
    }
    candidates.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
    });

    let mut restored_idx: Option<usize> = None;
    if dest_missing {
        for (idx, (_, _, _, cand)) in candidates.iter().enumerate() {
            if is_valid(cand) {
                fs::rename(cand, dest)
                    .map_err(|e| format!("recover {} from {} failed: {e}", dest.display(), cand.display()))?;
                sync_dir(parent);
                restored_idx = Some(idx);
                break;
            }
        }
    }
    for (idx, (_, _, _, cand)) in candidates.iter().enumerate() {
        if restored_idx != Some(idx) {
            let _ = fs::remove_dir_all(cand);
        }
    }
    Ok(restored_idx.is_some())
}

/// Remove stale non-symlink `euid`-owned directories matching `prefix*suffix` under `parent`.
pub(super) fn cleanup_stale_dirs(parent: &Path, prefix: &str, suffix: &str) {
    let Ok(entries) = fs::read_dir(parent) else { return };
    let euid = my_euid();
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else { continue };
        if !name_str.starts_with(prefix)
            || !name_str.ends_with(suffix)
            || name_str.len() <= prefix.len() + suffix.len()
        {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else { continue };
        if !meta.file_type().is_symlink() && meta.file_type().is_dir() && meta.uid() == euid {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

/// Open a regular non-symlink sidecar file below `dir_fd` without blocking on FIFOs.
fn openat_sidecar_regular(dir_fd: &OwnedFd, leaf: &str) -> io::Result<(File, u64)> {
    if leaf.is_empty() || leaf.contains('/') {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    let c_leaf = CString::new(leaf).map_err(|_| io::Error::from_raw_os_error(libc::EINVAL))?;
    // SAFETY: dir_fd is an open directory fd and c_leaf is NUL-terminated.
    let fd = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            c_leaf.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd >= 0 was just returned by openat and is uniquely owned here.
    let file = unsafe { File::from_raw_fd(fd) };
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    Ok((file, meta.len()))
}

/// Pinned checkpoint directory handle for `openat` + `O_NOFOLLOW` external Engram sidecar validation (SEC-21).
pub(super) struct SidecarRoot {
    root: OwnedFd,
    nested: Option<OwnedFd>,
}

impl SidecarRoot {
    pub(super) fn open(dir: &Path) -> Result<Self, String> {
        let c_dir =
            CString::new(dir.as_os_str().as_bytes()).map_err(|_| format!("invalid directory {}", dir.display()))?;
        // SAFETY: c_dir is a valid NUL-terminated path.
        let fd = unsafe { libc::open(c_dir.as_ptr(), libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(format!("cannot open {}: {}", dir.display(), io::Error::last_os_error()));
        }
        // SAFETY: fd >= 0 was just returned by open and is uniquely owned here.
        Ok(Self { root: unsafe { OwnedFd::from_raw_fd(fd) }, nested: None })
    }

    pub(super) fn read_file_bounded(&self, leaf: &str, max_bytes: u64) -> io::Result<Vec<u8>> {
        let (file, len) = openat_sidecar_regular(&self.root, leaf)?;
        if len == 0 || len > max_bytes {
            return Err(io::Error::from_raw_os_error(if len == 0 { libc::EINVAL } else { libc::EFBIG }));
        }
        let mut buf = Vec::new();
        file.take(max_bytes.saturating_add(1)).read_to_end(&mut buf)?;
        if buf.is_empty() || buf.len() as u64 > max_bytes {
            return Err(io::Error::from_raw_os_error(if buf.is_empty() { libc::EINVAL } else { libc::EFBIG }));
        }
        Ok(buf)
    }

    /// Validate a non-empty regular non-symlink sidecar shard at root, falling back to `external_engram/` ONLY on `ENOENT`.
    pub(super) fn check_shard(&mut self, leaf: &str) -> Result<(), String> {
        match openat_sidecar_regular(&self.root, leaf) {
            Ok((_, len)) if len > 0 => return Ok(()),
            Ok(_) => return Err(format!("missing or empty external Engram shard {leaf:?}")),
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => {}
            Err(e) => return Err(format!("invalid external Engram shard {leaf:?}: {e}")),
        }
        if self.nested.is_none() {
            let c_sub = CString::new("external_engram").map_err(|_| "invalid external_engram path".to_string())?;
            // SAFETY: self.root is an open directory fd and c_sub is NUL-terminated.
            let nfd = unsafe {
                libc::openat(
                    self.root.as_raw_fd(),
                    c_sub.as_ptr(),
                    libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if nfd < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ENOENT) {
                    return Err(format!("missing or empty external Engram shard {leaf:?}"));
                }
                return Err(format!("external_engram must be a directory, not a symlink or file ({err})"));
            }
            // SAFETY: nfd >= 0 was just returned by openat and is uniquely owned here.
            self.nested = Some(unsafe { OwnedFd::from_raw_fd(nfd) });
        }
        let nested = self.nested.as_ref().ok_or_else(|| "missing external_engram directory".to_string())?;
        match openat_sidecar_regular(nested, leaf) {
            Ok((_, len)) if len > 0 => Ok(()),
            Ok(_) => Err(format!("missing or empty external Engram shard {leaf:?}")),
            Err(e) => Err(format!("missing or empty external Engram shard {leaf:?}: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn scratch(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let d = std::env::temp_dir().join(format!(
            "crucible-stage-swap-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn activate_dir_atomic_replaces_existing_and_refuses_symlink() {
        let dir = scratch("activate");
        let dest = dir.join("live");
        let stage1 = dir.join("live.new.1");
        let old1 = dir.join("live.old.1");
        fs::create_dir_all(&stage1).unwrap();
        fs::write(stage1.join("v"), b"v1").unwrap();
        activate_dir_atomic(&stage1, &dest, &old1).unwrap();
        assert_eq!(fs::read(dest.join("v")).unwrap(), b"v1");
        assert!(!stage1.exists());

        // Atomic replace of existing directory cleans up the replaced directory.
        let stage2 = dir.join("live.new.2");
        let old2 = dir.join("live.old.2");
        fs::create_dir_all(&stage2).unwrap();
        fs::write(stage2.join("v"), b"v2").unwrap();
        activate_dir_atomic(&stage2, &dest, &old2).unwrap();
        assert_eq!(fs::read(dest.join("v")).unwrap(), b"v2");
        assert!(!stage2.exists());
        assert!(!old2.exists());

        // Symlinked destination fails closed.
        let real = dir.join("real");
        let sym = dir.join("sym");
        let stage3 = dir.join("sym.new.3");
        fs::create_dir_all(&real).unwrap();
        fs::create_dir_all(&stage3).unwrap();
        std::os::unix::fs::symlink(&real, &sym).unwrap();
        assert!(activate_dir_atomic(&stage3, &sym, &dir.join("sym.old.3")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recover_or_clean_dir_matrix_and_cleanup_stale_dirs() {
        // Check all combinations of (dest_present, old_valid, new_valid) plus symlink protection.
        for dest_present in [false, true] {
            for old_valid in [false, true] {
                for new_valid in [false, true] {
                    let dir = scratch("matrix");
                    let dest = dir.join("target");
                    let victim = dir.join("victim");
                    fs::create_dir_all(&victim).unwrap();
                    fs::write(victim.join("keep"), b"ok").unwrap();
                    std::os::unix::fs::symlink(&victim, dir.join("target.old.sym")).unwrap();
                    if dest_present {
                        fs::create_dir_all(&dest).unwrap();
                        fs::write(dest.join("ok"), b"dest").unwrap();
                    }
                    let old_d = dir.join("target.old.aaa");
                    fs::create_dir_all(&old_d).unwrap();
                    if old_valid {
                        fs::write(old_d.join("ok"), b"old").unwrap();
                    }
                    let new_d = dir.join("target.new.bbb");
                    fs::create_dir_all(&new_d).unwrap();
                    if new_valid {
                        fs::write(new_d.join("ok"), b"new").unwrap();
                    }
                    let recovered =
                        recover_or_clean_dir(&dir, &dest, "target.old.", "target.new.", |p| p.join("ok").is_file())
                            .unwrap();
                    let expect_recover = !dest_present && (old_valid || new_valid);
                    assert_eq!(recovered, expect_recover);
                    assert_eq!(dest.join("ok").is_file(), dest_present || expect_recover);
                    assert!(!old_d.exists());
                    assert!(!new_d.exists());
                    assert!(victim.join("keep").is_file(), "symlink target must remain intact");
                    let _ = fs::remove_dir_all(&dir);
                }
            }
        }

        let dir = scratch("cleanup");
        let stale = dir.join(".crucible-update-1234.tmp");
        let keep = dir.join(".crucible-update-keep");
        let victim = dir.join("victim");
        fs::create_dir_all(&stale).unwrap();
        fs::create_dir_all(&keep).unwrap();
        fs::create_dir_all(&victim).unwrap();
        fs::write(victim.join("f"), b"1").unwrap();
        std::os::unix::fs::symlink(&victim, dir.join(".crucible-update-sym.tmp")).unwrap();
        cleanup_stale_dirs(&dir, ".crucible-update-", ".tmp");
        assert!(!stale.exists());
        assert!(keep.exists());
        assert!(victim.join("f").is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}
