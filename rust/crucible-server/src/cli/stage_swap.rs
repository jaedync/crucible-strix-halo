//! Crash-safe atomic directory activation, stale stage cleanup, and `openat`/`O_NOFOLLOW` sidecar helpers.
use crucible_chat::pyjson::{self, Duplicates, LoadOptions};
use crucible_chat::Value;
use ring::rand::{SecureRandom, SystemRandom};
use std::collections::HashSet;
use std::ffi::CString;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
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
    let target = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    if let Ok(f) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(target)
    {
        let _ = f.sync_all();
        #[cfg(test)]
        tests::LAST_SYNCED_DIR.set(Some(target.to_owned()));
    }
}

/// Unlocked pre-check for `euid`-owned non-symlink stage/backup directories matching `old_prefix` or `new_prefix`.
pub(super) fn has_dir_candidates(parent: &Path, old_prefix: &str, new_prefix: &str) -> bool {
    let Ok(entries) = fs::read_dir(parent) else { return false };
    let euid = my_euid();
    for entry in entries {
        let Ok(entry) = entry else { continue };
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else { continue };
        if !name_str.starts_with(old_prefix) && !name_str.starts_with(new_prefix) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(entry.path()) else { continue };
        if !meta.file_type().is_symlink() && meta.file_type().is_dir() && meta.uid() == euid {
            return true;
        }
    }
    false
}

pub(super) fn verify_ref_target(ref_file: &Path) -> Result<(), String> {
    let meta = match fs::symlink_metadata(ref_file) {
        Ok(meta) => meta,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("cannot inspect ref file {}: {e}", ref_file.display())),
    };
    if !meta.is_file() {
        return Err(format!("refusing symlinked or non-regular ref file {}", ref_file.display()));
    }
    if meta.uid() != my_euid() {
        return Err(format!("refusing ref file {} owned by another user", ref_file.display()));
    }
    Ok(())
}

pub(super) fn write_ref_atomic(refs_dir: &Path, revision: &str, commit: &str) -> Result<(), String> {
    let mut cur = refs_dir.to_path_buf();
    let parts: Vec<&str> = revision.split('/').collect();
    for seg in &parts[..parts.len().saturating_sub(1)] {
        cur.push(seg);
        if fs::symlink_metadata(&cur).is_err() {
            DirBuilder::new()
                .mode(0o700)
                .create(&cur)
                .map_err(|e| format!("mkdir {} failed: {e}", cur.display()))?;
        }
        verify_owned_dir(&cur)?;
    }
    let ref_file = refs_dir.join(revision);
    verify_ref_target(&ref_file)?;
    let ref_parent = ref_file.parent().ok_or_else(|| format!("ref {} has no parent", ref_file.display()))?;
    verify_owned_dir(ref_parent)?;
    let ref_tmp = ref_parent.join(format!(".ref.{}.tmp", random_hex_suffix()?));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(&ref_tmp)
        .map_err(|e| format!("create {} failed: {e}", ref_tmp.display()))?;
    let res = (|| -> Result<(), String> {
        f.write_all(commit.as_bytes())
            .and_then(|()| f.set_permissions(fs::Permissions::from_mode(0o600)))
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("write {} failed: {e}", ref_tmp.display()))?;
        drop(f);
        fs::rename(&ref_tmp, &ref_file)
            .map_err(|e| format!("rename {} -> {} failed: {e}", ref_tmp.display(), ref_file.display()))?;
        sync_dir(ref_parent);
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&ref_tmp);
    }
    res
}

pub(super) fn promote_pending_ref(refs_dir: &Path, revision: &str) -> Result<(), String> {
    let src = refs_dir.join(format!("{revision}.pending"));
    let dst = refs_dir.join(revision);
    verify_ref_target(&src)?;
    verify_ref_target(&dst)?;
    fs::rename(&src, &dst).map_err(|e| format!("rename {} -> {} failed: {e}", src.display(), dst.display()))?;
    if let Some(parent) = dst.parent() {
        sync_dir(parent);
    }
    Ok(())
}

/// Journal and ref files must be small enough to read under the update or pull lock.
pub(super) fn read_owned_text(path: &Path, limit: u64) -> Result<Option<String>, String> {
    let file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("open {} failed: {e}", path.display())),
    };
    let meta = file.metadata().map_err(|e| format!("stat {} failed: {e}", path.display()))?;
    if !meta.is_file() || meta.uid() != my_euid() || meta.len() > limit {
        return Err(format!("invalid or untrusted file {}", path.display()));
    }
    let mut text = String::new();
    file.take(limit.saturating_add(1))
        .read_to_string(&mut text)
        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
    if text.len() as u64 > limit {
        return Err(format!("file {} exceeds size limit", path.display()));
    }
    Ok(Some(text))
}

pub(super) const MAX_REF_FILE_BYTES: u64 = 256;

fn read_owned_ref_commit(path: &Path) -> Option<String> {
    let text = read_owned_text(path, MAX_REF_FILE_BYTES).ok()??;
    let commit = text.trim();
    (!commit.is_empty()).then(|| commit.to_owned())
}

/// A pending ref can outlive either side of snapshot activation. Only replace a live ref
/// after validating the pending snapshot under the same lock used by the pull.
pub(super) fn best_effort_promote_pending_ref(
    model_dir: &Path,
    repo_id: &str,
    revision: &str,
    validate_commit: impl Fn(&str) -> Option<PathBuf>,
) -> Option<PathBuf> {
    let refs_dir = model_dir.join("refs");
    let src = refs_dir.join(format!("{revision}.pending"));
    fs::symlink_metadata(&src).ok()?;
    let _lock = FlockFile::acquire(
        &model_dir.join(".pull.lock"),
        "repo lock",
        &format!("another download is already in progress for {repo_id}"),
    )
    .ok()?;
    fs::symlink_metadata(&src).ok()?;
    verify_ref_target(&src).ok()?;
    verify_ref_target(&refs_dir.join(revision)).ok()?;
    if let Some(snapshot) = read_owned_ref_commit(&src).as_deref().and_then(validate_commit) {
        promote_pending_ref(&refs_dir, revision).ok()?;
        return Some(snapshot);
    }
    if fs::remove_file(&src).is_ok() {
        sync_dir(src.parent()?);
    }
    None
}

/// Materialize a blob into a snapshot as a regular non-symlink file via `hard_link`, falling back to a
/// regular file copy only on `EXDEV`/`EMLINK` (required for `O_NOFOLLOW` external Engram files).
pub(super) fn materialize_blob_file(blob_path: &Path, snap_file: &Path) -> Result<(), String> {
    if let Some(parent) = snap_file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {} failed: {e}", parent.display()))?;
    }
    if fs::symlink_metadata(snap_file).is_ok() {
        let _ = fs::remove_file(snap_file);
    }
    match fs::hard_link(blob_path, snap_file) {
        Ok(()) => Ok(()),
        Err(e) if matches!(e.raw_os_error(), Some(libc::EXDEV | libc::EMLINK)) => {
            let mut src = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
                .open(blob_path)
                .map_err(|err| format!("open {} failed: {err}", blob_path.display()))?;
            let meta = src.metadata().map_err(|err| format!("stat {} failed: {err}", blob_path.display()))?;
            if !meta.file_type().is_file() {
                return Err(format!("refusing non-regular blob {}", blob_path.display()));
            }
            let mut dst = OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .mode(0o644)
                .open(snap_file)
                .map_err(|err| format!("create {} failed: {err}", snap_file.display()))?;
            let copy_res = io::copy(&mut src, &mut dst)
                .and_then(|_| dst.sync_all())
                .map_err(|err| format!("copy {} -> {} failed: {err}", blob_path.display(), snap_file.display()));
            if copy_res.is_err() {
                let _ = fs::remove_file(snap_file);
            }
            copy_res
        }
        Err(e) => Err(format!("hard_link {} -> {} failed: {e}", blob_path.display(), snap_file.display())),
    }
}

/// Read shard basenames declared in a staged `external_engram.json` blob so root-level shards are also
/// materialized as regular non-symlink files (returns an empty set on malformed JSON for later validation).
pub(super) fn collect_external_engram_shards(
    manifest_blob: &Path,
    max_bytes: u64,
    is_valid_shard: impl Fn(&str) -> bool,
) -> HashSet<String> {
    let Ok(file) = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(manifest_blob)
    else {
        return HashSet::new();
    };
    let Ok(meta) = file.metadata() else { return HashSet::new() };
    if !meta.file_type().is_file() || meta.len() == 0 || meta.len() > max_bytes {
        return HashSet::new();
    }
    let mut buf = Vec::new();
    if file.take(max_bytes.saturating_add(1)).read_to_end(&mut buf).is_err()
        || buf.is_empty()
        || buf.len() as u64 > max_bytes
    {
        return HashSet::new();
    }
    let Ok(text) = std::str::from_utf8(&buf) else { return HashSet::new() };
    let opts = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    let Ok(doc) = pyjson::loads_with(text, opts) else { return HashSet::new() };
    let Some(map) = doc.get("weight_map").and_then(Value::as_dict) else { return HashSet::new() };
    map.values()
        .filter_map(Value::as_str)
        .filter(|s| is_valid_shard(s))
        .map(str::to_string)
        .collect()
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

pub(super) fn sync_parent_dir(path: &Path) -> Result<(), String> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    File::open(dir).and_then(|d| d.sync_all()).map_err(|e| format!("sync {} failed: {e}", dir.display()))
}

pub(super) fn copy_file_atomic(src: &Path, dst: &Path, mode: u32) -> Result<(), String> {
    let parent = dst.parent().ok_or_else(|| format!("destination {} has no parent", dst.display()))?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        dst.file_name().and_then(|s| s.to_str()).unwrap_or("crucible"),
        random_hex_suffix()?
    ));
    let mut reader = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(src)
        .map_err(|e| format!("open {} failed: {e}", src.display()))?;
    let mut writer = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(mode)
        .open(&tmp)
        .map_err(|e| format!("create {} failed: {e}", tmp.display()))?;
    let copy_res = (|| -> Result<(), String> {
        io::copy(&mut reader, &mut writer)
            .map_err(|e| format!("copy {} -> {} failed: {e}", src.display(), tmp.display()))?;
        writer
            .set_permissions(fs::Permissions::from_mode(mode))
            .map_err(|e| format!("chmod {} failed: {e}", tmp.display()))?;
        writer.sync_all().map_err(|e| format!("sync {} failed: {e}", tmp.display()))?;
        drop(writer);
        fs::rename(&tmp, dst).map_err(|e| format!("rename {} -> {} failed: {e}", tmp.display(), dst.display()))?;
        Ok(())
    })();
    if copy_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    copy_res?;
    sync_parent_dir(dst)
}

pub(super) fn replace_file_atomic(src: &Path, dst: &Path, mode: u32) -> Result<(), String> {
    if fs::rename(src, dst).is_ok() {
        return sync_parent_dir(dst);
    }
    // Cross-device fallback (e.g. plugin_dir on a separate mount): copy to sibling temp with O_NOFOLLOW, sync, rename.
    copy_file_atomic(src, dst, mode)?;
    let _ = fs::remove_file(src);
    Ok(())
}

/// Atomically replace `dest` with `stage`. Uses Linux `renameat2(RENAME_EXCHANGE)` when `dest` exists so there
/// is no window where `dest` is missing, with backup-rename fallback on `ENOSYS`/`EINVAL`/`EXDEV`/`EOPNOTSUPP`.
pub(super) fn activate_dir_atomic(stage: &Path, dest: &Path, old: &Path) -> Result<(), String> {
    activate_dir_with(stage, dest, old, try_rename_exchange, |_| false)
}

pub(super) fn activate_snapshot_atomic(
    stage: &Path,
    dest: &Path,
    old: &Path,
    complete: impl Fn(&Path) -> bool,
) -> Result<(), String> {
    if fs::symlink_metadata(dest).is_ok() {
        verify_owned_dir(dest)?;
    }
    activate_dir_with(stage, dest, old, try_rename_exchange, complete)
}

fn activate_dir_with(
    stage: &Path,
    dest: &Path,
    old: &Path,
    exchange: impl FnOnce(&Path, &Path) -> Result<bool, String>,
    reusable: impl FnOnce(&Path) -> bool,
) -> Result<(), String> {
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

    if exchange(stage, dest)? {
        if let Some(parent) = dest.parent() {
            sync_dir(parent);
        }
        // After RENAME_EXCHANGE, the previous directory resides at `stage`.
        let _ = fs::remove_dir_all(stage);
        return Ok(());
    }

    // Other refs can name the same immutable commit. Never expose a two-rename gap for a complete snapshot.
    if reusable(dest) {
        fs::remove_dir_all(stage).map_err(|e| format!("discard {} failed: {e}", stage.display()))?;
        if let Some(parent) = dest.parent() {
            sync_dir(parent);
        }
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

    proptest::proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(24))]
        #[test]
        fn s7_7_pending_retries_respect_pull_lock(
            events in proptest::collection::vec((0..3u8, proptest::bool::ANY), 1..12),
        ) {
            let model = scratch("ref-retry");
            let refs = model.join("refs");
            fs::create_dir(&refs).unwrap();
            let live = refs.join("main");
            let pending = refs.join("main.pending");
            let mut expected = "first";
            fs::write(&live, expected).unwrap();
            for (candidate, busy) in events {
                let commit = ["first", "second", "incomplete"][candidate as usize];
                fs::write(&pending, commit).unwrap();
                let lock = busy.then(|| FlockFile::acquire(&model.join(".pull.lock"), "test", "busy").unwrap());
                let promoted = best_effort_promote_pending_ref(&model, "org/model", "main", |value| {
                    assert!(FlockFile::acquire(&model.join(".pull.lock"), "test", "busy").is_err());
                    (value != "incomplete").then(|| model.join(value))
                });
                let valid = !busy && commit != "incomplete";
                proptest::prop_assert_eq!(promoted, valid.then(|| model.join(commit)));
                if valid {
                    expected = commit;
                }
                proptest::prop_assert_eq!(fs::read_to_string(&live).unwrap(), expected);
                proptest::prop_assert_eq!(pending.exists(), busy);
                drop(lock);
            }
            fs::remove_dir_all(model).unwrap();
        }
    }

    #[test]
    fn s7_7_promote_pending_ref_rejects_either_symlink() {
        for link_pending in [true, false] {
            let refs = scratch("pending");
            let src = refs.join("main.pending");
            let dst = refs.join("main");
            let target = refs.join("target");
            let (link, plain) = if link_pending { (&src, &dst) } else { (&dst, &src) };
            fs::write(&target, b"protected").unwrap();
            fs::write(plain, b"original").unwrap();
            std::os::unix::fs::symlink(&target, link).unwrap();
            assert!(promote_pending_ref(&refs, "main").is_err());
            assert!(link.is_symlink());
            assert_eq!(fs::read(plain).unwrap(), b"original");
            assert_eq!(fs::read(target).unwrap(), b"protected");
            fs::remove_dir_all(refs).unwrap();
        }
    }

    #[test]
    fn flock_guard_unlocks_immediately_even_when_open_file_description_is_duplicated() {
        let dir = scratch("flock");
        let path = dir.join(".crucible-update.lock");
        let acquire = || FlockFile::acquire(&path, "update lock", "busy");
        let guard = acquire().unwrap();
        assert!(acquire().is_err());
        // A fork can keep the open file description alive after the original guard drops.
        let sibling = guard.0.try_clone().unwrap();
        drop(guard);
        let successor = acquire().expect("LOCK_UN must release the lock before the duplicate closes");
        drop(sibling);
        drop(successor);
        fs::remove_dir_all(dir).unwrap();
    }

    thread_local! {
        pub(super) static LAST_SYNCED_DIR: std::cell::RefCell<Option<PathBuf>> =
            const { std::cell::RefCell::new(None) };
    }

    #[test]
    fn r1_review_reused_snapshot_syncs_the_parent_before_return() {
        let dir = scratch("reuse-sync");
        let dest = dir.join("C2");
        let stage = dir.join(".C2.tmp");
        fs::create_dir(&dest).unwrap();
        fs::create_dir(&stage).unwrap();
        LAST_SYNCED_DIR.set(None);
        activate_dir_with(&stage, &dest, &dir.join(".C2.old"), |_, _| Ok(false), |_| true).unwrap();
        assert_eq!(LAST_SYNCED_DIR.take().as_deref(), Some(dir.as_path()));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn s7_7_no_exchange_reuses_complete_shared_snapshot() {
        for complete in [true, false] {
            let dir = scratch("shared-commit");
            let dest = dir.join("C2");
            let stage = dir.join(".C2.tmp");
            let old = dir.join(".C2.old");
            fs::create_dir(&dest).unwrap();
            fs::create_dir(&stage).unwrap();
            fs::write(stage.join("ok"), b"fresh").unwrap();
            if complete {
                fs::write(dest.join("ok"), b"shared").unwrap();
            }
            let inode = fs::metadata(&dest).unwrap().ino();
            activate_dir_with(&stage, &dest, &old, |_, _| Ok(false), |p| p.join("ok").is_file()).unwrap();
            assert_eq!(fs::metadata(&dest).unwrap().ino() == inode, complete);
            assert_eq!(fs::read(dest.join("ok")).unwrap(), if complete { "shared" } else { "fresh" }.as_bytes());
            assert!(!old.exists() && !stage.exists());
            fs::remove_dir_all(dir).unwrap();
        }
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

        // L3: sync_dir accepts empty path without panicking and maps it to ".".
        sync_dir(Path::new(""));
        // H1: materialize_blob_file creates a non-symlink regular file sharing blob content.
        let blob = dir.join("blob.bin");
        let snap_f = dir.join("sub/external_engram.json");
        fs::write(&blob, b"manifest").unwrap();
        materialize_blob_file(&blob, &snap_f).unwrap();
        let meta = fs::symlink_metadata(&snap_f).unwrap();
        assert!(!meta.file_type().is_symlink() && meta.file_type().is_file());
        assert_eq!(fs::read(&snap_f).unwrap(), b"manifest");

        let _ = fs::remove_dir_all(&dir);
    }
}
