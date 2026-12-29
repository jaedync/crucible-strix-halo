//! Bounded regular-file readers safe against FIFOs, device nodes, directories, and oversized files (VTF-09).
//!
//! Opens files with `O_RDONLY | O_NONBLOCK | O_CLOEXEC` (omitting `O_NOFOLLOW` so Hugging Face snapshot symlinks
//! to `../../blobs/<oid>` remain readable), checks `fstat` (`S_ISREG`) on the open file descriptor to eliminate
//! TOCTOU windows, and enforces an explicit byte ceiling both before and while reading.

use crate::pyjson::LoadLimits;
use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::path::Path;

/// 1 MiB ceiling for small model/draft parameter files (`params.json`, DFlash `config.json`).
pub const MAX_PARAMS_BYTES: u64 = 1 << 20;
/// 4 MiB ceiling for model config and pack manifests (`config.json`, `crucible_pack.json`).
pub const MAX_CONFIG_BYTES: u64 = 4 << 20;
/// 4 MiB ceiling for Jinja chat template files (`chat_template.jinja`).
pub const MAX_TEMPLATE_BYTES: u64 = 4 << 20;
/// 16 MiB ceiling for `tokenizer_config.json`.
pub const MAX_TOKENIZER_CONFIG_BYTES: u64 = 16 << 20;
/// 64 MiB ceiling for `tokenizer.json` and `tekken.json`.
pub const MAX_TOKENIZER_JSON_BYTES: u64 = 64 << 20;
/// 64 MiB ceiling for `.tiktoken` vocabulary files.
pub const MAX_TIKTOKEN_VOCAB_BYTES: u64 = 64 << 20;

/// Structural JSON decode ceiling for local config and `tokenizer_config.json` files.
pub const CONFIG_JSON_LIMITS: LoadLimits = LoadLimits::bounded(500_000, 64 << 20);

#[cfg(all(unix, target_os = "macos"))]
const OPEN_NONBLOCK_CLOEXEC: i32 = 0x0004 | 0x0100_0000;
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
const OPEN_NONBLOCK_CLOEXEC: i32 = 0x0800 | 0x0008_0000;
#[cfg(all(
    unix,
    not(target_os = "macos"),
    not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))
))]
compile_error!("fs_bounded: verify O_NONBLOCK | O_CLOEXEC constants for this Unix target");

const ERRNO_EISDIR: i32 = 21;
const ERRNO_EINVAL: i32 = 22;
const ERRNO_EFBIG: i32 = 27;

#[cfg(unix)]
fn os_err(code: i32, _fallback: &str) -> io::Error {
    io::Error::from_raw_os_error(code)
}

#[cfg(not(unix))]
fn os_err(_code: i32, fallback: &str) -> io::Error {
    io::Error::other(fallback)
}

/// True when `err` signals that a bounded read exceeded `max_bytes` (`EFBIG`).
pub fn is_file_too_large(err: &io::Error) -> bool {
    err.raw_os_error() == Some(ERRNO_EFBIG)
}

/// Open `path` without blocking on FIFOs or device nodes, verify via `fstat` that the opened descriptor is a
/// regular file (`S_ISREG`), and return `(file, byte_len)`.
pub fn open_regular_file(path: &Path) -> io::Result<(File, u64)> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(OPEN_NONBLOCK_CLOEXEC);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if meta.is_dir() {
        return Err(os_err(ERRNO_EISDIR, "is a directory"));
    }
    if !meta.file_type().is_file() {
        return Err(os_err(ERRNO_EINVAL, "not a regular file"));
    }
    Ok((file, meta.len()))
}

/// Read at most `max_bytes` from a regular file without blocking on FIFOs or device nodes.
/// Fails with `EFBIG` if either `fstat` length or actual bytes read exceed `max_bytes`.
pub fn read_regular_file_bounded(path: &Path, max_bytes: u64) -> io::Result<Vec<u8>> {
    let (file, len) = open_regular_file(path)?;
    if len > max_bytes {
        return Err(os_err(ERRNO_EFBIG, "file exceeds size limit"));
    }
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(os_err(ERRNO_EFBIG, "file exceeds size limit"));
    }
    Ok(buf)
}

/// Read at most `max_bytes` of valid UTF-8 text from a regular file without blocking on FIFOs or device nodes.
pub fn read_regular_utf8_bounded(path: &Path, max_bytes: u64) -> io::Result<String> {
    let bytes = read_regular_file_bounded(path, max_bytes)?;
    String::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_regular_file_and_enforces_exact_cap_and_directory_rejection() {
        let dir = std::env::temp_dir().join(format!("crucible-fs-bounded-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p = dir.join("sample.txt");
        std::fs::write(&p, b"hello").unwrap();
        assert_eq!(read_regular_utf8_bounded(&p, 5).unwrap(), "hello");

        let too_big = read_regular_file_bounded(&p, 4).unwrap_err();
        assert!(is_file_too_large(&too_big));

        let is_dir = read_regular_file_bounded(&dir, 64).unwrap_err();
        assert_eq!(is_dir.raw_os_error(), Some(ERRNO_EISDIR));

        let bad_utf8 = dir.join("bad.bin");
        std::fs::write(&bad_utf8, [0xffu8, 0xfe]).unwrap();
        let err = read_regular_utf8_bounded(&bad_utf8, 64).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_fifo_without_blocking_and_follows_regular_symlink() {
        use std::os::unix::fs::OpenOptionsExt;
        use std::process::Command;
        use std::sync::mpsc;
        use std::time::Duration;

        #[cfg(target_os = "macos")]
        const NONBLOCK: i32 = 0x0004;
        #[cfg(not(target_os = "macos"))]
        const NONBLOCK: i32 = 0x0800;

        let dir = std::env::temp_dir().join(format!("crucible-fs-bounded-unix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let fifo = dir.join("pipe");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let fifo_c = fifo.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(read_regular_file_bounded(&fifo_c, 64));
        });
        let res = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("read_regular_file_bounded blocked on FIFO");
            }
        };
        assert_eq!(res.unwrap_err().raw_os_error(), Some(ERRNO_EINVAL));

        let target = dir.join("blob");
        let link = dir.join("snap");
        std::fs::write(&target, b"ok").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(read_regular_utf8_bounded(&link, 64).unwrap(), "ok");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
