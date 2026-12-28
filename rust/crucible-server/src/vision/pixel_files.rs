//! server/pixel_files.py: private, short-lived pixel files. The engine reads image pixels from them, not from the
//! JSON line.
//!
//! Each image goes to a mode-0600 file with a random name in a mode-0700 directory under /dev/shm (memory, not
//! disk). The backend removes a request's files when the engine has finished with the request, and close() removes
//! the directory. A new store removes the directories of dead servers of this user. A request whose bytes do not fit
//! in /dev/shm (statvfs, less the bytes of writes in progress and SHM_MARGIN) goes to the temp folder; a fault during
//! a write to /dev/shm removes the partial files and writes the request to the temp folder once.
use super::VisionImage;
use crate::error::ApiError;
use indexmap::IndexMap;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub const PREFIX: &str = "crucible-vision-";
/// Room in /dev/shm that pixel files never take.
pub const SHM_MARGIN: u64 = 16 << 20;
pub const NO_ROOM: &str = "The server has no room for the image pixels. Try again later.";

/// Environment variables that pixel staging and C++ temp_directory_path read.
pub const TEMP_ENV_NAMES: [&str; 4] = ["TMPDIR", "TEMP", "TMP", "TEMPDIR"];

fn resolve_temp_dir<F, P>(mut lookup: F) -> PathBuf
where
    F: FnMut(&str) -> Option<P>,
    P: Into<PathBuf>,
{
    for name in ["TMPDIR", "TEMP", "TMP"] {
        if let Some(value) = lookup(name) {
            let path = value.into();
            if path.is_dir() {
                return path;
            }
        }
    }
    PathBuf::from("/tmp")
}

/// tempfile.gettempdir(): TMPDIR, TEMP or TMP when it names a directory, else /tmp.
pub fn temp_dir() -> PathBuf {
    resolve_temp_dir(|name| std::env::var_os(name))
}

/// Return the temp directory for pixel staging from an explicit environment map.
pub fn temp_dir_from(environ: &IndexMap<String, String>) -> PathBuf {
    resolve_temp_dir(|name| environ.get(name).map(PathBuf::from))
}

pub fn default_root() -> PathBuf {
    let shm = Path::new("/dev/shm");
    if shm.is_dir() {
        shm.to_path_buf()
    } else {
        temp_dir()
    }
}

/// The files of one engine request. remove() is idempotent. The jobs of one n > 1 request share them, and the last
/// remove() deletes them.
#[derive(Debug)]
pub struct PixelFiles {
    pub paths: Vec<PathBuf>,
    removed: AtomicBool,
    owners: Arc<AtomicUsize>,
}

impl PixelFiles {
    pub fn new(paths: Vec<PathBuf>) -> PixelFiles {
        PixelFiles { paths, removed: AtomicBool::new(false), owners: Arc::new(AtomicUsize::new(1)) }
    }

    /// The same files for one more owner. The caller still owns them.
    pub fn share(&self) -> PixelFiles {
        self.owners.fetch_add(1, Ordering::SeqCst);
        PixelFiles { paths: self.paths.clone(), removed: AtomicBool::new(false), owners: self.owners.clone() }
    }

    /// The paths as the engine protocol sends them.
    pub fn path_strings(&self) -> Vec<String> {
        self.paths.iter().map(|p| p.to_string_lossy().into_owned()).collect()
    }

    pub fn remove(&self) -> io::Result<()> {
        if self.removed.swap(true, Ordering::SeqCst) || self.owners.fetch_sub(1, Ordering::SeqCst) > 1 {
            return Ok(());
        }
        // A failure on one file must not leave the other images in the staging directory.
        let mut first = None;
        for path in &self.paths {
            if let Err(error) = fs::remove_file(path) {
                if error.kind() != io::ErrorKind::NotFound && first.is_none() {
                    first = Some(error);
                }
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl Drop for PixelFiles {
    fn drop(&mut self) {
        // Jobs can leave the queue before the normal terminal event. remove() is idempotent per owner.
        if let Err(error) = self.remove() {
            eprintln!("crucible: failed to remove staged pixels: {error}");
        }
    }
}

/// How write() fails: the 503 of a full temp folder, or another OSError.
#[derive(Debug)]
pub enum PixelError {
    Api(ApiError),
    Io(io::Error),
}

impl std::fmt::Display for PixelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PixelError::Api(e) => write!(f, "{e}"),
            PixelError::Io(e) => write!(f, "{e}"),
        }
    }
}

#[derive(Default)]
struct State {
    directories: HashMap<PathBuf, PathBuf>,
    pending: u64,
    logged: bool,
}

/// The free bytes of a folder, or None when statvfs fails.
type FreeBytes = Box<dyn Fn(&Path) -> Option<u64> + Send + Sync>;

/// Where the one fallback line goes (stderr in the server; tests collect it).
pub type LogSink = Arc<dyn Fn(&str) + Send + Sync>;

pub struct PixelStore {
    pub root: PathBuf,
    pub fallback: PathBuf,
    state: Mutex<State>,
    log: LogSink,
    /// statvfs of the root: (f_bavail * f_frsize), or None when it fails. Tests replace it.
    free_bytes: FreeBytes,
}

fn is_no_space(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ENOSPC) | Some(libc::EDQUOT))
}

/// errno.errorcode for the codes a write can give.
fn errno_name(code: i32) -> &'static str {
    match code {
        libc::EPERM => "EPERM",
        libc::ENOENT => "ENOENT",
        libc::EIO => "EIO",
        libc::EBADF => "EBADF",
        libc::ENOMEM => "ENOMEM",
        libc::EACCES => "EACCES",
        libc::EFAULT => "EFAULT",
        libc::EBUSY => "EBUSY",
        libc::EEXIST => "EEXIST",
        libc::ENOTDIR => "ENOTDIR",
        libc::EISDIR => "EISDIR",
        libc::EINVAL => "EINVAL",
        libc::ENFILE => "ENFILE",
        libc::EMFILE => "EMFILE",
        libc::EFBIG => "EFBIG",
        libc::ENOSPC => "ENOSPC",
        libc::EROFS => "EROFS",
        libc::EMLINK => "EMLINK",
        libc::ENAMETOOLONG => "ENAMETOOLONG",
        libc::ELOOP => "ELOOP",
        libc::EDQUOT => "EDQUOT",
        _ => "OSError",
    }
}

/// statvfs(path): f_bavail * f_frsize.
pub fn statvfs_free(path: &Path) -> Option<u64> {
    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: c_path is a valid NUL-terminated string and stats points to writable memory of the right type;
    // statvfs fills it when it returns 0, and it is read only then.
    let result = unsafe { libc::statvfs(c_path.as_ptr(), stats.as_mut_ptr()) };
    if result != 0 {
        return None;
    }
    // SAFETY: statvfs returned 0, so it initialized stats.
    let stats = unsafe { stats.assume_init() };
    Some(stats.f_bavail.saturating_mul(stats.f_frsize))
}

/// secrets.token_hex(16): 32 hex digits from the kernel's random source.
fn token_hex() -> io::Result<String> {
    let mut bytes = [0u8; 16];
    let mut filled = 0;
    while filled < bytes.len() {
        // SAFETY: the pointer and length name the unfilled tail of bytes.
        let n = unsafe { libc::getrandom(bytes[filled..].as_mut_ptr().cast(), bytes.len() - filled, 0) };
        if n < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        filled += n as usize;
    }
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// tempfile.mkdtemp(prefix, dir): a new mode-0700 directory with a random suffix.
fn mkdtemp(root: &Path, prefix: &str) -> io::Result<PathBuf> {
    let template = root.join(format!("{prefix}XXXXXX"));
    let mut bytes = CString::new(template.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))?
        .into_bytes_with_nul();
    // SAFETY: bytes is a writable NUL-terminated template that ends in X characters; mkdtemp rewrites them in place.
    let result = unsafe { libc::mkdtemp(bytes.as_mut_ptr().cast()) };
    if result.is_null() {
        return Err(io::Error::last_os_error());
    }
    bytes.pop();
    let name: std::ffi::OsString = std::os::unix::ffi::OsStringExt::from_vec(bytes);
    Ok(PathBuf::from(name))
}

impl PixelStore {
    pub fn new(root: Option<PathBuf>, fallback: Option<PathBuf>) -> PixelStore {
        let stderr: LogSink = Arc::new(|line: &str| {
            let mut err = io::stderr();
            // A log line that cannot be written must not fail the request (the Python print would raise; the
            // request then still goes to the temp folder there too).
            let _ = writeln!(err, "{line}").and_then(|_| err.flush());
        });
        PixelStore {
            root: root.unwrap_or_else(default_root),
            fallback: fallback.unwrap_or_else(temp_dir),
            state: Mutex::new(State::default()),
            log: stderr,
            free_bytes: Box::new(statvfs_free),
        }
    }

    pub fn with_log(mut self, log: LogSink) -> PixelStore {
        self.log = log;
        self
    }

    pub fn with_free_bytes(mut self, free: impl Fn(&Path) -> Option<u64> + Send + Sync + 'static) -> PixelStore {
        self.free_bytes = Box::new(free);
        self
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn ensure(&self, root: &Path) -> io::Result<PathBuf> {
        let mut state = self.lock();
        if let Some(directory) = state.directories.get(root) {
            return Ok(directory.clone());
        }
        remove_stale(root);
        let directory = mkdtemp(&std::path::absolute(root)?, &format!("{PREFIX}{}-", std::process::id()))?;
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o700))?;
        state.directories.insert(root.to_path_buf(), directory.clone());
        Ok(directory)
    }

    /// Under the lock. Unknown free space counts as room: a fault during the write still goes to the fallback.
    fn has_room(&self, state: &State, size: u64) -> bool {
        match (self.free_bytes)(&self.root) {
            None => true,
            Some(free) => size + state.pending + SHM_MARGIN <= free,
        }
    }

    fn note_fallback(&self, size: u64, error: Option<&io::Error>) {
        {
            let mut state = self.lock();
            if state.logged {
                return;
            }
            state.logged = true;
        }
        let cause = match error {
            None => "has no room for".to_string(),
            Some(e) if is_no_space(e) => "has no room for".to_string(),
            Some(e) => format!("failed ({}) to take", e.raw_os_error().map(errno_name).unwrap_or("OSError")),
        };
        (self.log)(&format!(
            "crucible: {} {cause} the pixel files of a request ({:.1} MB); they go to the temp folder. In a container, set --shm-size (docs/DOCKER.md).",
            self.root.display(),
            size as f64 / 1e6
        ));
    }

    /// Write each image's RGB bytes to a new private file. Returns PixelFiles in image order.
    pub fn write(&self, images: &[VisionImage]) -> Result<PixelFiles, PixelError> {
        let size: u64 = images.iter().map(|image| image.rgb.len() as u64).sum();
        if self.fallback == self.root {
            return self.write_last(&self.root, images);
        }
        let fits = {
            let mut state = self.lock();
            let fits = self.has_room(&state, size);
            if fits {
                state.pending += size;
            }
            fits
        };
        let mut failure = None;
        if fits {
            let result = self.write_in(&self.root, images);
            self.lock().pending -= size;
            match result {
                Ok(files) => return Ok(files),
                Err(error) => failure = Some(error),
            }
        }
        self.note_fallback(size, failure.as_ref());
        self.write_last(&self.fallback, images)
    }

    fn write_last(&self, root: &Path, images: &[VisionImage]) -> Result<PixelFiles, PixelError> {
        self.write_in(root, images).map_err(|error| {
            if is_no_space(&error) {
                PixelError::Api(ApiError::status(NO_ROOM, 503).with_code("pixel_space"))
            } else {
                PixelError::Io(error)
            }
        })
    }

    fn write_in(&self, root: &Path, images: &[VisionImage]) -> io::Result<PixelFiles> {
        let directory = self.ensure(root)?;
        let mut paths = vec![];
        let result = (|| -> io::Result<()> {
            for image in images {
                let path = directory.join(token_hex()?);
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                    .open(&path)?;
                paths.push(path);
                file.write_all(&image.rgb)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            // The partial files go; the write error is the one to report.
            let partial = PixelFiles::new(paths);
            if let Err(remove_error) = partial.remove() {
                (self.log)(&format!("crucible: a partial pixel file could not be removed: {remove_error}"));
            }
            return Err(error);
        }
        Ok(PixelFiles::new(paths))
    }

    /// Remove this server's directories (and the files that requests still hold).
    pub fn close(&self) {
        let mut state = self.lock();
        for directory in state.directories.values() {
            // shutil.rmtree(ignore_errors=True): a directory that is already gone is the goal.
            if let Err(error) = fs::remove_dir_all(directory) {
                if error.kind() != io::ErrorKind::NotFound {
                    (self.log)(&format!("crucible: the pixel folder could not be removed: {error}"));
                }
            }
        }
        state.directories.clear();
    }
}

/// Remove pixel directories of this user whose server process no longer exists.
pub fn remove_stale(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else { return };
    // SAFETY: getuid has no preconditions and cannot fail.
    let uid = unsafe { libc::getuid() };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix(PREFIX) else { continue };
        let pid = rest.split('-').next().unwrap_or("");
        if pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(entry.path()) else { continue };
        if meta.uid() != uid || !meta.is_dir() {
            continue;
        }
        let Ok(pid) = pid.parse::<libc::pid_t>() else { continue };
        // SAFETY: kill with signal 0 only checks that the process exists; it sends nothing.
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        if !alive && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            // shutil.rmtree(ignore_errors=True)
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
mod temp_dir_tests {
    use super::*;
    use tests::Scratch;

    fn env_map(pairs: &[(&str, &str)]) -> IndexMap<String, String> {
        pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
    }

    #[test]
    fn temp_dir_from_prefers_valid_tmpdir_then_temp_then_tmp_else_slash_tmp() {
        let scratch = Scratch::new();
        let dir_tmpdir = scratch.dir("tmpdir");
        let dir_temp = scratch.dir("temp");
        let dir_tmp = scratch.dir("tmp");
        let dir_tempdir = scratch.dir("tempdir");
        let plain_file = scratch.dir("holder").join("not-a-dir");
        fs::write(&plain_file, b"x").expect("write file");
        let missing = scratch.dir("missing-parent").join("absent");

        let s_tmpdir = dir_tmpdir.to_string_lossy().into_owned();
        let s_temp = dir_temp.to_string_lossy().into_owned();
        let s_tmp = dir_tmp.to_string_lossy().into_owned();
        let s_tempdir = dir_tempdir.to_string_lossy().into_owned();
        let s_file = plain_file.to_string_lossy().into_owned();
        let s_missing = missing.to_string_lossy().into_owned();

        // Valid TMPDIR wins over TEMP and TMP.
        assert_eq!(temp_dir_from(&env_map(&[("TMPDIR", &s_tmpdir), ("TEMP", &s_temp), ("TMP", &s_tmp)])), dir_tmpdir);
        // Unset TMPDIR falls back to TEMP before TMP.
        assert_eq!(temp_dir_from(&env_map(&[("TEMP", &s_temp), ("TMP", &s_tmp)])), dir_temp);
        // Nonexistent TMPDIR is skipped in favor of TEMP.
        assert_eq!(temp_dir_from(&env_map(&[("TMPDIR", &s_missing), ("TEMP", &s_temp)])), dir_temp);
        // File path or empty string in TMPDIR is skipped in favor of TMP.
        assert_eq!(temp_dir_from(&env_map(&[("TMPDIR", &s_file), ("TMP", &s_tmp)])), dir_tmp);
        assert_eq!(temp_dir_from(&env_map(&[("TMPDIR", ""), ("TEMP", &s_temp)])), dir_temp);
        // TEMPDIR is ignored by pixel staging, matching temp_dir().
        assert_eq!(temp_dir_from(&env_map(&[("TEMPDIR", &s_tempdir)])), PathBuf::from("/tmp"));
        // Empty environment falls back to /tmp.
        assert_eq!(temp_dir_from(&env_map(&[])), PathBuf::from("/tmp"));
    }
}
