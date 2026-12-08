//! Leak guard canary, git-worktree refusal, folder shield, UTC day math, and atomic private day-file writes.
//! Mirrors v0.42.13 `server/leak_canary.py` and `write_day_file` in `server/draft_capture.py`.
use crucible_chat::pyjson;
use crucible_chat::Value;
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{FromRawFd, RawFd};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use super::CaptureErr;

const SEED: &[u8] =
    b"crucible draft-capture canary v1: a file with this marker holds recordings or data made from them";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Computed capture canary string. Never stored as a literal in source files.
pub fn canary() -> &'static str {
    static C: OnceLock<String> = OnceLock::new();
    C.get_or_init(|| {
        let digest = Sha256::digest(SEED);
        let mut hex = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        format!("CRUCIBLE-CAPTURE-CANARY-v1-{}", &hex[..40])
    })
}

pub fn canary_bytes() -> &'static [u8] {
    canary().as_bytes()
}

pub fn shield_bytes() -> &'static [u8] {
    static S: OnceLock<Vec<u8>> = OnceLock::new();
    S.get_or_init(|| format!("*\n# {}\n", canary()).into_bytes())
}

/// Lexical normalization matching Python `os.path.abspath` (resolves `.` and `..` without following symlinks).
pub fn abspath_lexical(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")).join(path)
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from("/")
    } else {
        out
    }
}

/// Resolve symlinks component-by-component before collapsing `..` (matching Python `os.path.realpath`
/// on both existing paths and paths with non-existent tails).
pub fn realpath_best_effort(path: &Path) -> PathBuf {
    const MAX_SYMLINKS: usize = 40;
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")).join(path)
    };
    let mut stack: Vec<std::ffi::OsString> = Vec::new();
    let push_components = |p: &Path, dst: &mut Vec<std::ffi::OsString>| {
        let comps: Vec<std::ffi::OsString> = p
            .components()
            .filter_map(|c| match c {
                Component::RootDir => Some(std::ffi::OsString::from("/")),
                Component::CurDir => None,
                Component::ParentDir => Some(std::ffi::OsString::from("..")),
                Component::Normal(s) => Some(s.to_os_string()),
                Component::Prefix(pre) => Some(pre.as_os_str().to_os_string()),
            })
            .collect();
        for item in comps.into_iter().rev() {
            dst.push(item);
        }
    };
    push_components(&joined, &mut stack);

    let mut resolved = PathBuf::from("/");
    let mut symlinks = 0usize;
    while let Some(part) = stack.pop() {
        if part == "/" {
            resolved = PathBuf::from("/");
        } else if part == ".." {
            resolved.pop();
        } else {
            let candidate = resolved.join(&part);
            if symlinks < MAX_SYMLINKS {
                if let Ok(target) = fs::read_link(&candidate) {
                    symlinks += 1;
                    if target.is_absolute() {
                        resolved = PathBuf::from("/");
                    }
                    push_components(&target, &mut stack);
                    continue;
                }
            }
            resolved = candidate;
        }
    }
    resolved
}

fn is_inside(path: &Path, root: &Path) -> bool {
    for candidate in [abspath_lexical(path), realpath_best_effort(path)] {
        if candidate == root || candidate.ancestors().any(|a| a == root) {
            return true;
        }
    }
    false
}

/// Return the git work tree that holds `path`, or `None`.
/// Mirrors `server/leak_canary.py:git_root_of`.
pub fn git_root_of(path: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("GIT_WORK_TREE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("GIT_DIR")
                .filter(|v| !v.is_empty())
                .and_then(|_| std::env::current_dir().ok())
        });
    if let Some(named) = named {
        let root = abspath_lexical(&named);
        let real_root = realpath_best_effort(&named);
        if is_inside(path, &root) || is_inside(path, &real_root) {
            return Some(root);
        }
    }
    for start in [abspath_lexical(path), realpath_best_effort(path)] {
        for folder in start.ancestors() {
            if fs::symlink_metadata(folder.join(".git")).is_ok() {
                return Some(folder.to_path_buf());
            }
        }
    }
    None
}

/// Refuse any output directory inside a git work tree before creating it.
pub fn refuse_inside_git_tree(path: &Path, what: &str) -> Result<(), CaptureErr> {
    if let Some(root) = git_root_of(path) {
        return Err(CaptureErr::value(format!(
            "the folder {} is inside the git work tree {}. This folder holds {what}, and a commit must never \
             carry it. Choose a folder outside every git work tree, for example ~/.local/share/crucible/draft-capture",
            path.display(),
            root.display()
        )));
    }
    Ok(())
}

pub fn c_path(path: &Path) -> Result<CString, CaptureErr> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| CaptureErr::value("draft capture path contains an interior NUL byte"))
}

pub fn open_nofollow(path: &Path, flags: libc::c_int, mode: libc::mode_t) -> Result<RawFd, CaptureErr> {
    let cp = c_path(path)?;
    // SAFETY: valid NUL-terminated path; mode is supplied for O_CREAT.
    let fd = unsafe { libc::open(cp.as_ptr(), flags | libc::O_NOFOLLOW | libc::O_CLOEXEC, mode as libc::c_uint) };
    if fd < 0 {
        return Err(CaptureErr::io(io::Error::last_os_error()));
    }
    // SAFETY: valid open file descriptor.
    if unsafe { libc::fchmod(fd, mode) } != 0 {
        let err = io::Error::last_os_error();
        unsafe { libc::close(fd) };
        return Err(CaptureErr::io(err));
    }
    Ok(fd)
}

/// Set atime and mtime without following symlinks (nanosecond precision).
pub fn utime_ns_nofollow(path: &Path, atime_sec: i64, atime_nsec: i64, mtime_sec: i64, mtime_nsec: i64) -> Result<(), CaptureErr> {
    let cp = c_path(path)?;
    let times = [
        libc::timespec { tv_sec: atime_sec as libc::time_t, tv_nsec: atime_nsec as libc::c_long },
        libc::timespec { tv_sec: mtime_sec as libc::time_t, tv_nsec: mtime_nsec as libc::c_long },
    ];
    // SAFETY: AT_FDCWD with valid NUL-terminated path and two-element timespec array.
    let rc = unsafe { libc::utimensat(libc::AT_FDCWD, cp.as_ptr(), times.as_ptr(), libc::AT_SYMLINK_NOFOLLOW) };
    if rc != 0 {
        return Err(CaptureErr::io(io::Error::last_os_error()));
    }
    Ok(())
}

/// Idempotently write `.gitignore` (`*\n# <CANARY>\n`, mode 0600, O_NOFOLLOW) inside `dir`.
pub fn shield_folder(dir: &Path) -> Result<(), CaptureErr> {
    let target = dir.join(".gitignore");
    let want = shield_bytes();
    let cp = c_path(&target)?;
    // SAFETY: valid NUL-terminated path; O_NOFOLLOW refuses symlinks.
    let rfd = unsafe { libc::open(cp.as_ptr(), libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC) };
    if rfd >= 0 {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let mode_ok = unsafe { libc::fstat(rfd, &mut st) } == 0 && (st.st_mode & 0o777) == 0o600;
        // SAFETY: rfd ownership transfers to File.
        let mut f = unsafe { File::from_raw_fd(rfd) };
        if mode_ok {
            let mut buf = vec![0u8; want.len() + 1];
            if let Ok(n) = f.read(&mut buf) {
                if n == want.len() && &buf[..n] == want {
                    return Ok(());
                }
            }
        }
    }
    let fd = open_nofollow(&target, libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC, 0o600)?;
    // SAFETY: fd was just opened exclusively for this File handle.
    let mut file = unsafe { File::from_raw_fd(fd) };
    file.write_all(want).map_err(CaptureErr::io)?;
    Ok(())
}

/// Create a unique private temp file `.draft-<pid>-<seq>.tmp` in `dir` (mode 0600, O_EXCL | O_NOFOLLOW).
pub fn create_temp_private(dir: &Path) -> Result<(File, PathBuf), CaptureErr> {
    let pid = std::process::id();
    for _ in 0..128 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".draft-{pid}-{seq}.tmp"));
        let cp = c_path(&temp)?;
        // SAFETY: valid NUL-terminated path; O_EXCL ensures fresh file creation.
        let fd = unsafe {
            libc::open(
                cp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::AlreadyExists {
                continue;
            }
            return Err(CaptureErr::io(err));
        }
        // SAFETY: valid open file descriptor.
        if unsafe { libc::fchmod(fd, 0o600) } != 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            let _ = fs::remove_file(&temp);
            return Err(CaptureErr::io(err));
        }
        // SAFETY: fd ownership transfers to File.
        return Ok((unsafe { File::from_raw_fd(fd) }, temp));
    }
    Err(CaptureErr::io(io::Error::new(io::ErrorKind::AlreadyExists, "failed to create unique temp file")))
}

/// Write a JSON object `doc` with the `"canary"` key atomically to `path` (0600, fsync, rename, day mtime).
pub fn write_day_file(dir: &Path, path: &Path, mut doc: crucible_chat::Dict, day_start: i64) -> Result<(), CaptureErr> {
    shield_folder(dir)?;
    doc.insert("canary".into(), Value::Str(canary().into()));
    let text = pyjson::dumps_compact(&Value::Dict(doc))
        .map_err(|e| CaptureErr::value(format!("json encode failed: {e}")))?;
    let (mut file, temp) = create_temp_private(dir)?;
    let write_res = (|| -> Result<(), CaptureErr> {
        file.write_all(text.as_bytes()).map_err(CaptureErr::io)?;
        file.flush().map_err(CaptureErr::io)?;
        file.sync_all().map_err(CaptureErr::io)?;
        drop(file);
        fs::rename(&temp, path).map_err(CaptureErr::io)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&temp);
        return Err(err);
    }
    utime_ns_nofollow(path, day_start, 0, day_start, 0)?;
    Ok(())
}

/// Convert UNIX epoch seconds (floor) to UTC `YYYY-MM-DD` string using Howard Hinnant's civil calendar formula.
pub fn format_utc_day(epoch_secs: f64) -> String {
    let secs = epoch_secs.floor() as i64;
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Convert UTC `YYYY-MM-DD` to UNIX epoch seconds at `00:00:00 UTC`.
pub fn day_start_epoch(day: &str) -> Result<i64, CaptureErr> {
    let parts: Vec<&str> = day.split('-').collect();
    if parts.len() != 3 || parts[0].len() != 4 || parts[1].len() != 2 || parts[2].len() != 2 {
        return Err(CaptureErr::value(format!("invalid UTC day: {day:?}")));
    }
    let y: i64 = parts[0].parse().map_err(|_| CaptureErr::value(format!("invalid year in {day:?}")))?;
    let m: i64 = parts[1].parse().map_err(|_| CaptureErr::value(format!("invalid month in {day:?}")))?;
    let d: i64 = parts[2].parse().map_err(|_| CaptureErr::value(format!("invalid day in {day:?}")))?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(CaptureErr::value(format!("out-of-range UTC day: {day:?}")));
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let mp = (if m > 2 { m - 3 } else { m + 9 }) as u64;
    let doy = (153 * mp + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    Ok(days * 86_400)
}
