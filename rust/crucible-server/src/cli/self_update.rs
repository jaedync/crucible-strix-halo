//! Native zero-Python `crucible update [--check] [--yes] [--tag vX.Y.Z]` with strict SHA256SUMS,
//! flat USTAR/gzip `manifest.json` verification, pre/post self-test, `.prev` backup, and automatic rollback.
use super::hf_hub::{self, DownloadProgress};
use super::http_fetch::{build_agent, build_metadata_agent, get_bytes, hex_digest, stream_to_writer_with, TransferHooks};
use super::stage_swap;
use super::update_check::{self, is_valid_release_tag, SemVer, DEFAULT_RELEASES_API_URL};
use crucible_chat::pyjson::{self, Duplicates, LoadOptions};
use crucible_chat::{Dict, Value};
use flate2::bufread::GzDecoder;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub const DEFAULT_RELEASE_DOWNLOAD_BASE: &str = "https://github.com/jaedync/crucible-strix-halo/releases/download";
pub const ARCH: &str = "gfx1151";
pub const ROCM_SERIES: &str = "10.2";
// Append in release order. Each historical bundle requires the corresponding prefix.
pub const CORE_FAMILIES: [&str; 8] = [
    "deepseekv41", "flashnext", "glm5next", "inkling2", "qwen4", "nemochonk", "muse_glimmer", "hy4flash",
];
const MAX_SUMS_BYTES: u64 = 1024;
const MAX_ARCHIVE_BYTES: u64 = 3u64 << 30;
const MAX_UNPACKED_BYTES: u64 = 4u64 << 30;
const MAX_MANIFEST_BYTES: u64 = 1u64 << 20;
const MAX_ARCHIVE_MEMBERS: usize = 64;
const MIN_UPDATE_FREE_BYTES: u64 = 1u64 << 30;
const SELF_TEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_SELF_TEST_OUTPUT_BYTES: u64 = 64 * 1024;
const TAR_BLOCK: usize = 512;
const TAR_RECORDSIZE: usize = 10240;

pub const EXIT_OK: i32 = 0;
pub const EXIT_FAILED: i32 = 1;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_ROLLED_BACK: i32 = 4;
pub const EXIT_ROLLBACK_FAILED: i32 = 5;

/// Expected release archive filename for `tag`.
pub fn asset_name(tag: &str) -> String {
    format!("crucible-{tag}-linux-x86_64-{ARCH}.tar.gz")
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Strictly parse `SHA256SUMS` (must contain exactly one line matching `expected_asset`).
pub fn parse_sums(data: &[u8], expected_asset: &str) -> Result<String, String> {
    let text = std::str::from_utf8(data).map_err(|_| "SHA256SUMS is not valid UTF-8".to_string())?;
    let trimmed = text.strip_suffix('\n').unwrap_or(text);
    let hash = trimmed
        .strip_suffix(expected_asset)
        .and_then(|line| line.strip_suffix("  ").or_else(|| line.strip_suffix(" *")))
        .filter(|hash| is_hex(hash, 64) && !trimmed.contains(['\n', '\r']))
        .ok_or_else(|| format!("SHA256SUMS must list only {expected_asset} with one SHA-256 hash."))?;
    Ok(hash.to_string())
}

/// True when `name` is a valid flat bundle member (`manifest.json`, `crucible`, or `libcrucible_<fam>.so`).
pub fn is_valid_member_name(name: &str) -> bool {
    if name == "manifest.json" || name == "crucible" {
        return true;
    }
    let Some(rest) = name.strip_prefix("libcrucible_") else { return false };
    let Some(fam) = rest.strip_suffix(".so") else { return false };
    !fam.is_empty() && fam.len() <= 32 && fam.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Validated `manifest.json` from a schema-2 release bundle.
#[derive(Clone, Debug)]
pub struct VerifiedManifest {
    pub raw_doc: Dict,
    pub tag: String,
    pub commit: String,
    pub members: BTreeMap<String, (u64, String)>,
}

/// Strictly validate `manifest.json` against schema v2 rules (`tag`, `arch`, `rocm_series`, `dirty=0`, member hashes,
/// and no duplicate JSON object keys via `pyjson::loads_with(..., Duplicates::Refuse)`).
pub fn parse_and_validate_manifest(bytes: &[u8], expected_tag: &str) -> Result<VerifiedManifest, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "manifest.json is not valid UTF-8".to_string())?;
    let load_opts = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    let Value::Dict(doc) = pyjson::loads_with(text, load_opts).map_err(|e| format!("invalid manifest.json: {e}"))?
    else {
        return Err("manifest.json must be a JSON object".into());
    };
    if !matches!(doc.get("schema_version"), Some(Value::Int(2))) {
        return Err("unknown release manifest format (expected schema_version 2)".into());
    }
    for (key, expected) in [("tag", expected_tag), ("arch", ARCH), ("rocm_series", ROCM_SERIES)] {
        if doc.get(key).and_then(Value::as_str) != Some(expected) {
            return Err(format!("release manifest {key} mismatch (expected {expected:?})"));
        }
    }
    let commit = doc
        .get("commit")
        .and_then(Value::as_str)
        .filter(|s| is_hex(s, 40))
        .ok_or_else(|| "invalid release manifest commit".to_string())?
        .to_string();
    let Some(Value::Dict(build_info)) = doc.get("build_info") else {
        return Err("release manifest missing build_info".into());
    };
    let dirty_ok = match build_info.get("dirty") {
        Some(Value::Str(s)) => s == "0",
        Some(Value::Int(0)) => true,
        _ => false,
    };
    if !dirty_ok {
        return Err("release manifest build_info.dirty must be 0".into());
    }
    if build_info.get("commit").and_then(Value::as_str) != Some(commit.as_str()) {
        return Err("release manifest build_info.commit differs from manifest commit".into());
    }
    let Some(Value::Dict(raw_members)) = doc.get("members") else {
        return Err("release manifest missing members map".into());
    };
    let mut members = BTreeMap::new();
    for (name, val) in raw_members {
        if name == "manifest.json" || !is_valid_member_name(name) {
            return Err(format!("invalid release manifest member {name:?}"));
        }
        let Value::Dict(entry) = val else {
            return Err(format!("invalid manifest entry for {name}"));
        };
        let size = match entry.get("size") {
            Some(Value::Int(i)) if *i > 0 => *i as u64,
            _ => return Err(format!("invalid size for {name} in release manifest")),
        };
        let sha = entry
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| is_hex(s, 64))
            .ok_or_else(|| format!("invalid SHA-256 for {name} in release manifest"))?
            .to_string();
        members.insert(name.clone(), (size, sha));
    }
    if !members.contains_key("crucible") {
        return Err("release manifest missing crucible binary".into());
    }
    // Only the listed releases predate newer plugins. Do not exempt new backports.
    let historical_five = matches!(expected_tag,
        "v0.44.27" | "v0.44.28" | "v0.44.29" | "v0.44.30" | "v0.44.31" | "v0.44.32" | "v0.44.33" | "v0.45.0" | "v0.45.1");
    let historical_six = matches!(expected_tag,
        "v0.46.0" | "v0.46.1" | "v0.46.2" | "v0.46.3" | "v0.46.4" | "v0.46.5" | "v0.46.6" | "v0.46.7" | "v0.46.8"
        | "v0.47.0" | "v0.48.0" | "v0.48.1" | "v0.49.0" | "v0.50.0" | "v0.51.0" | "v0.51.1" | "v0.51.2" | "v0.51.3"
        | "v0.51.4" | "v0.51.5" | "v0.51.6" | "v0.52.0" | "v0.53.0" | "v0.54.0" | "v0.55.0");
    let historical_seven = matches!(expected_tag, "v0.56.0" | "v0.57.0" | "v0.58.0" | "v0.58.1" | "v0.58.2");
    let required = if historical_five { 5 } else if historical_six { 6 } else if historical_seven { 7 } else { CORE_FAMILIES.len() };
    for fam in &CORE_FAMILIES[..required] {
        let plugin = format!("libcrucible_{fam}.so");
        if !members.contains_key(&plugin) {
            return Err(format!("release manifest missing required plugin {plugin}"));
        }
    }
    Ok(VerifiedManifest { raw_doc: doc, tag: expected_tag.to_string(), commit, members })
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut got = 0;
    while got < buf.len() {
        let n = r.read(&mut buf[got..]).map_err(|e| format!("archive read failed: {e}"))?;
        if n == 0 {
            break;
        }
        got += n;
    }
    Ok(got)
}

fn parse_octal(field: &[u8]) -> Result<u64, String> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..end]).map_err(|_| "non-ASCII octal field in tar header".to_string())?.trim();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|_| format!("invalid octal field {s:?} in tar header"))
}

fn verify_tar_checksum(hdr: &[u8; TAR_BLOCK]) -> Result<(), String> {
    let stored = parse_octal(&hdr[148..156])?;
    let mut sum: u64 = 0;
    for (idx, &b) in hdr.iter().enumerate() {
        if (148..156).contains(&idx) {
            sum += b' ' as u64;
        } else {
            sum += b as u64;
        }
    }
    if sum != stored {
        return Err("invalid tar header checksum".into());
    }
    Ok(())
}

fn cstr_field(field: &[u8]) -> Result<&str, String> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    std::str::from_utf8(&field[..end]).map_err(|_| "non-UTF-8 tar header field".to_string())
}

/// Read a flat USTAR `.tar.gz` release archive in one pass, verifying every entry, padding, trailer, and SHA-256,
/// and extracting binaries directly into the private `0700` `stage_dir`.
pub fn verify_and_extract_bundle(
    archive_path: &Path,
    expected_tag: &str,
    stage_dir: &Path,
) -> Result<VerifiedManifest, String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(archive_path)
        .map_err(|e| format!("open {} failed: {e}", archive_path.display()))?;
    let mut gz = GzDecoder::new(BufReader::new(file));
    let mut actual: HashMap<String, (u64, String)> = HashMap::new();
    let mut manifest: Option<VerifiedManifest> = None;
    let mut total_unpacked: u64 = 0;
    let mut member_count: usize = 0;

    loop {
        let mut hdr = [0u8; TAR_BLOCK];
        let n = read_exact_or_eof(&mut gz, &mut hdr)?;
        if n == 0 {
            return Err("truncated release archive (missing end markers)".into());
        }
        if n != TAR_BLOCK {
            return Err("truncated tar header in release archive".into());
        }
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        member_count += 1;
        if member_count > MAX_ARCHIVE_MEMBERS {
            return Err(format!("release archive exceeds maximum member count ({MAX_ARCHIVE_MEMBERS})"));
        }
        verify_tar_checksum(&hdr)?;
        let typeflag = hdr[156];
        if !matches!(typeflag, b'0' | 0) {
            return Err(format!("non-regular archive member rejected (typeflag {typeflag})"));
        }
        if !cstr_field(&hdr[157..257])?.is_empty() {
            return Err("linked archive member rejected".into());
        }
        if !cstr_field(&hdr[345..500])?.is_empty() {
            return Err("nested path prefix in archive member rejected".into());
        }
        let name = cstr_field(&hdr[0..100])?;
        if !is_valid_member_name(name) {
            return Err(format!("unexpected or unsafe archive member {name:?}"));
        }
        let size = parse_octal(&hdr[124..136])?;
        if size == 0 {
            return Err(format!("empty archive member {name:?}"));
        }
        total_unpacked = total_unpacked.saturating_add(size);
        if total_unpacked > MAX_UNPACKED_BYTES || (name == "manifest.json" && size > MAX_MANIFEST_BYTES) {
            return Err(format!("archive member {name:?} exceeds size limit"));
        }
        if name == "manifest.json" {
            if manifest.is_some() {
                return Err("duplicate manifest.json in release archive".into());
            }
            let mut mbytes = vec![0u8; size as usize];
            if read_exact_or_eof(&mut gz, &mut mbytes)? != mbytes.len() {
                return Err("truncated manifest.json in release archive".into());
            }
            manifest = Some(parse_and_validate_manifest(&mbytes, expected_tag)?);
        } else {
            if actual.contains_key(name) {
                return Err(format!("duplicate archive member {name:?}"));
            }
            let dest = stage_dir.join(name);
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .mode(0o755)
                .open(&dest)
                .map_err(|e| format!("create staged {} failed: {e}", dest.display()))?;
            let mut hasher = Sha256::new();
            let mut rem = size;
            let mut buf = vec![0u8; 256 * 1024];
            while rem > 0 {
                let want = (rem as usize).min(buf.len());
                let got = read_exact_or_eof(&mut gz, &mut buf[..want])?;
                if got != want {
                    return Err(format!("truncated archive payload for {name}"));
                }
                hasher.update(&buf[..got]);
                out.write_all(&buf[..got]).map_err(|e| format!("write staged {name} failed: {e}"))?;
                rem -= got as u64;
            }
            out.set_permissions(fs::Permissions::from_mode(0o755))
                .map_err(|e| format!("chmod staged {name} failed: {e}"))?;
            out.sync_all().map_err(|e| format!("sync staged {name} failed: {e}"))?;
            actual.insert(name.to_string(), (size, hex_digest(&hasher.finalize())));
        }

        let pad = (TAR_BLOCK - (size as usize % TAR_BLOCK)) % TAR_BLOCK;
        if pad > 0 {
            let mut pad_buf = [0u8; TAR_BLOCK];
            if read_exact_or_eof(&mut gz, &mut pad_buf[..pad])? != pad {
                return Err(format!("truncated padding after {name}"));
            }
            if pad_buf[..pad].iter().any(|&b| b != 0) {
                return Err(format!("invalid non-zero padding after {name}"));
            }
        }
    }

    // Consume trailing zero blocks and verify gzip trailer CRC/ISIZE cleanly.
    let mut tail = Vec::new();
    std::io::Read::by_ref(&mut gz)
        .take((TAR_RECORDSIZE + 1025) as u64)
        .read_to_end(&mut tail)
        .map_err(|e| format!("corrupt release archive trailer: {e}"))?;
    let total_tail = TAR_BLOCK + tail.len();
    if total_tail < 1024
        || !total_tail.is_multiple_of(TAR_BLOCK)
        || total_tail > TAR_RECORDSIZE + TAR_BLOCK
        || tail.iter().any(|&b| b != 0)
    {
        return Err("unexpected trailing data or invalid end of release archive".into());
    }
    // Reject trailing bytes or a concatenated second gzip stream after the single release gzip member.
    let mut inner = gz.into_inner();
    let mut extra = [0u8; 1];
    if inner.read(&mut extra).map_err(|e| format!("read archive EOF failed: {e}"))? != 0 {
        return Err("unexpected trailing bytes after gzip stream in release archive".into());
    }

    let manifest = manifest.ok_or_else(|| "release archive missing manifest.json".to_string())?;
    if actual.len() != manifest.members.len() {
        return Err("release archive member set does not match manifest.json".into());
    }
    for (name, expected) in &manifest.members {
        match actual.get(name) {
            Some(got) if got == expected => {}
            _ => return Err(format!("size or SHA-256 of {name} does not match manifest.json")),
        }
    }
    Ok(manifest)
}

/// Detected layout of the currently running `crucible` installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstallLayout {
    SourceCheckout { exe_path: PathBuf },
    Bundle {
        bin_path: PathBuf,
        plugin_dir: PathBuf,
        release_record: Option<PathBuf>,
    },
}

fn is_regular_non_symlink_file(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_file())
}

fn verify_not_symlink(path: &Path, label: &str) -> Result<(), String> {
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing symlinked {label} {}", path.display()));
    }
    Ok(())
}

/// Inspect `exe_path` to determine whether it is a source-tree dev build or an updatable bundle installation.
pub fn detect_install_layout(exe_path: &Path) -> Result<InstallLayout, String> {
    let meta = fs::symlink_metadata(exe_path)
        .map_err(|e| format!("cannot inspect executable {}: {e}", exe_path.display()))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(format!("refusing to update through symlink or non-file {}", exe_path.display()));
    }
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| format!("executable {} has no parent directory", exe_path.display()))?;

    // Cargo dev/release output under `<repo>/rust/target/...`.
    let path_str = exe_path.to_string_lossy();
    if path_str.contains("/rust/target/") || path_str.contains("/rust/target-asan/") {
        return Ok(InstallLayout::SourceCheckout { exe_path: exe_path.to_path_buf() });
    }

    // Check bundle layouts.
    let fhs_lib = exe_dir.parent().map(|p| p.join("lib/crucible"));
    if let Some(ref lib) = fhs_lib {
        if fs::symlink_metadata(lib).is_ok_and(|m| !m.file_type().is_symlink() && m.file_type().is_dir()) {
            return Ok(InstallLayout::Bundle {
                bin_path: exe_path.to_path_buf(),
                plugin_dir: lib.clone(),
                release_record: None,
            });
        }
    }

    let sibling_lib = exe_dir.join("lib");
    let engine_dir = exe_dir.join("engine");
    verify_not_symlink(&engine_dir, "engine directory")?;
    let release_json = engine_dir.join("release.json");
    verify_not_symlink(&release_json, "release record")?;
    let has_release_json = is_regular_non_symlink_file(&release_json);
    let has_flat_plugins = CORE_FAMILIES
        .iter()
        .any(|f| is_regular_non_symlink_file(&exe_dir.join(format!("libcrucible_{f}.so"))));

    // Source checkout `<repo>/build/crucible` without a release bundle record (even if plugins were built from source).
    if exe_dir.file_name().and_then(|n| n.to_str()) == Some("build") {
        if let Some(repo) = exe_dir.parent() {
            if repo.join(".git").exists() && !has_release_json {
                return Ok(InstallLayout::SourceCheckout { exe_path: exe_path.to_path_buf() });
            }
        }
    }

    if has_flat_plugins && !sibling_lib.is_dir() {
        return Ok(InstallLayout::Bundle {
            bin_path: exe_path.to_path_buf(),
            plugin_dir: exe_dir.to_path_buf(),
            release_record: None,
        });
    }

    let record = has_release_json.then_some(release_json);
    Ok(InstallLayout::Bundle {
        bin_path: exe_path.to_path_buf(),
        plugin_dir: sibling_lib,
        release_record: record,
    })
}

/// Optional post-swap verification hook injected by tests.
pub type PostSwapHook = Box<dyn Fn(&Path, &Path) -> Result<(), String>>;

/// Configuration for executing a native self-update (fully injectable for mock-HTTP tests).
pub struct UpdateConfig {
    pub api_url: String,
    pub release_base: String,
    pub installed_version: String,
    pub exe_path: PathBuf,
    pub allow_insecure_local: bool,
    pub free_space_override: Option<u64>,
    pub progress_tty_override: Option<bool>,
    pub check_only: bool,
    pub yes: bool,
    pub target_tag: Option<String>,
    pub post_swap_hook: Option<PostSwapHook>,
}

impl UpdateConfig {
    pub fn from_env(check_only: bool, yes: bool, target_tag: Option<String>) -> Result<Self, String> {
        let exe_path = std::env::current_exe().map_err(|e| format!("cannot locate current executable: {e}"))?;
        let release_base = std::env::var("CRUCIBLE_RELEASE_BASE")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_RELEASE_DOWNLOAD_BASE.into());
        Ok(Self {
            api_url: DEFAULT_RELEASES_API_URL.into(),
            release_base,
            installed_version: crate::version::binary_version(),
            exe_path,
            allow_insecure_local: false,
            free_space_override: None,
            progress_tty_override: None,
            check_only,
            yes,
            target_tag,
            post_swap_hook: None,
        })
    }
}

fn spawn_retry_etxtbsy(cmd: &mut Command) -> std::io::Result<std::process::Child> {
    // On Linux, executing a freshly written binary can transiently return ETXTBSY if a sibling thread
    // forked while the writable descriptor was open. Retry briefly only on ETXTBSY.
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0);
    for attempt in 0..6 {
        match cmd.spawn() {
            Ok(child) => return Ok(child),
            Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) && attempt < 5 => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e),
        }
    }
    cmd.spawn()
}

fn kill_process_group_pid(pid: u32) {
    if let Ok(pgid) = i32::try_from(pid) {
        if pgid > 0 {
            // SAFETY: child was spawned with process_group(0), so -pgid targets only its process group.
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }
}

fn kill_and_reap_process_group(child: &mut std::process::Child) {
    kill_process_group_pid(child.id());
    let _ = child.kill();
    let _ = child.wait();
}

fn drain_bounded_pipe<R: Read + Send + 'static>(pipe: Option<R>) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(r) = pipe {
            let _ = r.take(MAX_SELF_TEST_OUTPUT_BYTES).read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    rx
}

fn collect_pipe_bounded(
    rx: mpsc::Receiver<Vec<u8>>,
    pid: u32,
    deadline: Instant,
    timeout: Duration,
    label: &str,
) -> Result<Vec<u8>, String> {
    let rem = deadline.saturating_duration_since(Instant::now());
    match rx.recv_timeout(rem) {
        Ok(buf) => Ok(buf),
        Err(_) => {
            kill_process_group_pid(pid);
            Err(format!("timed out waiting for {label} after {:.1}s", timeout.as_secs_f64()))
        }
    }
}

fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> Result<Output, String> {
    let mut child = spawn_retry_etxtbsy(cmd).map_err(|e| e.to_string())?;
    let pid = child.id();
    let out_rx = drain_bounded_pipe(child.stdout.take());
    let err_rx = drain_bounded_pipe(child.stderr.take());
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = collect_pipe_bounded(out_rx, pid, deadline, timeout, "stdout")?;
                let stderr = collect_pipe_bounded(err_rx, pid, deadline, timeout, "stderr")?;
                return Ok(Output { status, stdout, stderr });
            }
            Ok(None) => {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    kill_and_reap_process_group(&mut child);
                    return Err(format!("timed out after {:.1}s", timeout.as_secs_f64()));
                }
                std::thread::sleep(Duration::from_millis(10).min(rem));
            }
            Err(e) => {
                kill_and_reap_process_group(&mut child);
                return Err(e.to_string());
            }
        }
    }
}

fn run_binary_self_test_with_timeout(
    bin_path: &Path,
    plugin_dir: &Path,
    expected_tag: &str,
    timeout: Duration,
) -> Result<(), String> {
    let want_ver = expected_tag.strip_prefix('v').unwrap_or(expected_tag);
    // Isolate from any ambient CRUCIBLE_ROOT/VERSION so --version tests the staged binary's own embedded version.
    let mut ver_cmd = Command::new(bin_path);
    ver_cmd
        .arg("--version")
        .env("CRUCIBLE_ROOT", "/nonexistent-crucible-root")
        .env("CRUCIBLE_NO_UPDATE_CHECK", "1");
    let ver_out = run_command_with_timeout(&mut ver_cmd, timeout)
        .map_err(|e| format!("self-test '{} --version' failed to run: {e}", bin_path.display()))?;
    if !ver_out.status.success() {
        return Err(format!("self-test '{} --version' exited {}", bin_path.display(), ver_out.status));
    }
    let ver_stdout = String::from_utf8_lossy(&ver_out.stdout);
    let trimmed = ver_stdout.trim();
    let expected_line = format!("crucible {want_ver}");
    if trimmed != expected_line && trimmed != want_ver {
        return Err(format!("self-test version mismatch: expected {expected_line:?}, got {trimmed:?}"));
    }
    let mut chk_cmd = Command::new(bin_path);
    chk_cmd
        .args(["setup", "--check"])
        .env("CRUCIBLE_ROOT", "/nonexistent-crucible-root")
        .env("CRUCIBLE_PLUGIN_DIR", plugin_dir)
        .env("CRUCIBLE_NO_UPDATE_CHECK", "1");
    let chk_out = run_command_with_timeout(&mut chk_cmd, timeout)
        .map_err(|e| format!("self-test '{} setup --check' failed to run: {e}", bin_path.display()))?;
    if !chk_out.status.success() {
        return Err(format!(
            "self-test '{} setup --check' exited {}: {}",
            bin_path.display(),
            chk_out.status,
            String::from_utf8_lossy(&chk_out.stderr).trim()
        ));
    }
    Ok(())
}

fn run_binary_self_test(bin_path: &Path, plugin_dir: &Path, expected_tag: &str) -> Result<(), String> {
    run_binary_self_test_with_timeout(bin_path, plugin_dir, expected_tag, SELF_TEST_TIMEOUT)
}

fn prev_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".prev");
    path.with_file_name(name)
}

fn sync_parent_dir(path: &Path) {
    if let Some(parent) = path.parent() {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
}

fn copy_file_atomic(src: &Path, dst: &Path, mode: u32) -> Result<(), String> {
    let parent = dst.parent().ok_or_else(|| format!("destination {} has no parent", dst.display()))?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        dst.file_name().and_then(|s| s.to_str()).unwrap_or("crucible"),
        stage_swap::random_hex_suffix()?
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
        std::io::copy(&mut reader, &mut writer)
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
    sync_parent_dir(dst);
    Ok(())
}

fn replace_file_atomic(src: &Path, dst: &Path, mode: u32) -> Result<(), String> {
    if fs::rename(src, dst).is_ok() {
        sync_parent_dir(dst);
        return Ok(());
    }
    // Cross-device fallback (e.g. plugin_dir on a separate mount): copy to sibling temp with O_NOFOLLOW, sync, rename.
    copy_file_atomic(src, dst, mode)?;
    let _ = fs::remove_file(src);
    Ok(())
}

fn rollback_files(backups: &[(PathBuf, PathBuf, u32)], created: &[PathBuf], log: &mut dyn FnMut(&str)) -> bool {
    let mut all_ok = true;
    for path in created {
        if path.exists() {
            if let Err(e) = fs::remove_file(path) {
                log(&format!("crucible update: rollback error removing {}: {e}", path.display()));
                all_ok = false;
            }
        }
    }
    for (live, bak, mode) in backups.iter().rev() {
        if bak.exists() {
            if let Err(e) = replace_file_atomic(bak, live, *mode) {
                log(&format!("crucible update: rollback error restoring {}: {e}", live.display()));
                all_ok = false;
            }
        }
    }
    all_ok
}

fn create_update_stage_dir(bin_dir: &Path) -> Result<PathBuf, String> {
    let stage_dir = bin_dir.join(format!(".crucible-update-{}.tmp", stage_swap::random_hex_suffix()?));
    DirBuilder::new()
        .mode(0o700)
        .create(&stage_dir)
        .map_err(|e| format!("cannot create staging directory {}: {e}", stage_dir.display()))?;
    Ok(stage_dir)
}

fn say_line<W: Write>(writer: &mut W, line: &str) {
    let _ = writeln!(writer, "{line}");
    let _ = writer.flush();
}

fn read_release_record_tag(path: &Path) -> Result<Option<String>, String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| format!("stat {} failed: {e}", path.display()))?;
    if !meta.file_type().is_file() || meta.len() > MAX_MANIFEST_BYTES {
        return Err(format!("invalid release record {}", path.display()));
    }
    let mut text = String::new();
    file.take(MAX_MANIFEST_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
    if text.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(format!("release record {} exceeds limit", path.display()));
    }
    let doc = pyjson::loads(&text).map_err(|e| format!("parse {} failed: {e}", path.display()))?;
    Ok(doc.get("tag").and_then(Value::as_str).map(str::to_string))
}

fn mismatched_release_tag(release_record: Option<&Path>, installed_tag: &str) -> Option<String> {
    let path = release_record?;
    match read_release_record_tag(path) {
        Ok(Some(tag)) if tag == installed_tag => None,
        Ok(Some(tag)) => Some(tag),
        Ok(None) | Err(_) => Some("unknown".to_string()),
    }
}

fn repair_tag_for_mismatch(installed_tag: &str, installed_ver: Option<SemVer>, rec_tag: &str, latest_tag: &str) -> String {
    if is_valid_release_tag(rec_tag) && SemVer::parse(rec_tag) > installed_ver {
        return rec_tag.to_string();
    }
    if is_valid_release_tag(installed_tag) {
        return installed_tag.to_string();
    }
    latest_tag.to_string()
}

fn resolve_target_tag<W: Write>(
    cfg: &UpdateConfig,
    installed_ver: Option<SemVer>,
    installed_tag: &str,
    release_record: Option<&Path>,
    writer: &mut W,
) -> Result<String, i32> {
    if let Some(tag) = &cfg.target_tag {
        return Ok(tag.clone());
    }
    let info = match update_check::fetch_latest_release(
        &cfg.api_url,
        Duration::from_secs(10),
        cfg.allow_insecure_local,
    ) {
        Ok(info) => info,
        Err(err) => {
            say_line(writer, &format!("crucible update: {err}"));
            return Err(EXIT_FAILED);
        }
    };
    if installed_ver.is_some_and(|cur| info.version <= cur) {
        if let Some(rec_tag) = mismatched_release_tag(release_record, installed_tag) {
            let repair = repair_tag_for_mismatch(installed_tag, installed_ver, &rec_tag, &info.tag);
            let safe_rec = hf_hub::sanitize_terminal_str(&rec_tag);
            say_line(
                writer,
                &format!(
                    "crucible update: binary is {installed_tag} but release.json records {safe_rec} (partial update). Run 'crucible update --tag {repair} --yes' to repair."
                ),
            );
            return Err(EXIT_FAILED);
        }
        say_line(writer, &format!("Crucible is up to date ({installed_tag})."));
        return Err(EXIT_OK);
    }
    Ok(info.tag)
}

fn acquire_update_lock<W: Write>(bin_dir: &Path, writer: &mut W) -> Result<FlockGuard, i32> {
    // Acquire non-blocking lock on a persistent file (never unlinked while locked, avoids flock unlink races).
    let lock_path = bin_dir.join(".crucible-update.lock");
    let lock_file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(&lock_path)
    {
        Ok(f) => f,
        Err(e) => {
            say_line(writer, &format!("crucible update: cannot open lock file in {}: {e}", bin_dir.display()));
            return Err(EXIT_FAILED);
        }
    };
    let Some(lock_guard) = FlockGuard::try_lock_exclusive(lock_file) else {
        say_line(writer, "crucible update: another update is already running. Nothing was changed.");
        return Err(EXIT_FAILED);
    };
    stage_swap::cleanup_stale_dirs(bin_dir, ".crucible-update-", ".tmp");
    Ok(lock_guard)
}

fn run_check_only<W: Write>(
    cfg: &UpdateConfig,
    installed_ver: Option<SemVer>,
    installed_tag: &str,
    writer: &mut W,
) -> i32 {
    if cfg.target_tag.is_some() {
        say_line(writer, "crucible update: --tag cannot be combined with --check");
        return EXIT_USAGE;
    }
    let latest = match update_check::fetch_latest_release(
        &cfg.api_url,
        Duration::from_secs(10),
        cfg.allow_insecure_local,
    ) {
        Ok(info) => info,
        Err(err) => {
            say_line(writer, &format!("crucible update: {err}"));
            return EXIT_FAILED;
        }
    };
    let mismatch = match detect_install_layout(&cfg.exe_path) {
        Ok(InstallLayout::Bundle { release_record, .. }) => {
            mismatched_release_tag(release_record.as_deref(), installed_tag)
        }
        _ => None,
    };
    let status = if mismatch.is_some() {
        "partial update; repair needed"
    } else {
        match installed_ver {
            Some(cur) if latest.version > cur => "update available",
            Some(_) => "up to date",
            None => "unknown installed version",
        }
    };
    say_line(writer, &format!("Installed: {installed_tag}"));
    say_line(writer, &format!("Latest:    {} ({status})", latest.tag));
    say_line(writer, &format!("Release:   {}", latest.html_url));
    if let Some(rec_tag) = mismatch {
        let repair = repair_tag_for_mismatch(installed_tag, installed_ver, &rec_tag, &latest.tag);
        let safe_rec = hf_hub::sanitize_terminal_str(&rec_tag);
        say_line(
            writer,
            &format!(
                "Warning:   release.json records {safe_rec} (binary is {installed_tag}). Run 'crucible update --tag {repair} --yes' to repair."
            ),
        );
        return EXIT_FAILED;
    }
    EXIT_OK
}

/// Execute `crucible update` with injectable reader/writer for tests.
pub fn execute_update<R: BufRead, W: Write>(
    cfg: &UpdateConfig,
    is_tty: bool,
    reader: &mut R,
    writer: &mut W,
) -> i32 {
    let installed_ver = SemVer::parse(&cfg.installed_version);
    let installed_tag = installed_ver
        .map(SemVer::tag_string)
        .unwrap_or_else(|| cfg.installed_version.clone());

    if let Some(ref tag) = cfg.target_tag {
        if !is_valid_release_tag(tag) {
            say_line(writer, &format!("crucible update: invalid release tag {tag:?} (expected vX.Y.Z)"));
            return EXIT_USAGE;
        }
    }

    if cfg.check_only {
        return run_check_only(cfg, installed_ver, &installed_tag, writer);
    }

    let layout = match detect_install_layout(&cfg.exe_path) {
        Ok(l) => l,
        Err(err) => {
            say_line(writer, &format!("crucible update: {err}"));
            return EXIT_FAILED;
        }
    };
    let (bin_path, plugin_dir, release_record) = match layout {
        InstallLayout::SourceCheckout { exe_path } => {
            say_line(
                writer,
                &format!(
                    "This binary is a source-tree build ({}). Run './crucible update' or 'make update' to update a source checkout.",
                    exe_path.display()
                ),
            );
            return EXIT_FAILED;
        }
        InstallLayout::Bundle { bin_path, plugin_dir, release_record } => (bin_path, plugin_dir, release_record),
    };

    let target_tag = match resolve_target_tag(cfg, installed_ver, &installed_tag, release_record.as_deref(), writer) {
        Ok(tag) => tag,
        Err(code) => return code,
    };

    if !cfg.yes {
        if !is_tty {
            say_line(writer, "crucible update: confirmation requires a terminal. Pass --yes to update without prompting.");
            return EXIT_USAGE;
        }
        let _ = write!(writer, "Update Crucible from {installed_tag} to {target_tag}? [y/N] ");
        let _ = writer.flush();
        let mut line = String::new();
        let _ = std::io::Read::by_ref(reader).take(64).read_line(&mut line);
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            say_line(writer, "Stopped. Nothing was changed.");
            return EXIT_OK;
        }
    }

    let bin_dir = bin_path.parent().unwrap_or_else(|| Path::new("."));
    if plugin_dir.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        say_line(writer, &format!("crucible update: refusing symlinked plugin folder {}", plugin_dir.display()));
        return EXIT_FAILED;
    }

    let lock_guard = match acquire_update_lock(bin_dir, writer) {
        Ok(g) => g,
        Err(code) => return code,
    };

    // Pre-download statvfs space check (fail closed before downloading).
    if let Err(err) = hf_hub::check_download_space(bin_dir, 0, MIN_UPDATE_FREE_BYTES, cfg.free_space_override) {
        say_line(writer, &format!("crucible update: {err}"));
        return EXIT_FAILED;
    }

    let Ok(stage_dir) = create_update_stage_dir(bin_dir)
        .map_err(|e| say_line(writer, &format!("crucible update: {e}")))
    else {
        return EXIT_FAILED;
    };

    let adopt_existing_prev =
        installed_tag != target_tag || mismatched_release_tag(release_record.as_deref(), &installed_tag).is_some();
    let targets = StageTargets {
        target_tag: &target_tag,
        stage_dir: &stage_dir,
        bin_path: &bin_path,
        plugin_dir: &plugin_dir,
        release_record: release_record.as_deref(),
        adopt_existing_prev,
    };
    let mut say = |line: &str| say_line(writer, line);
    let res = stage_and_swap(cfg, &targets, &mut say);
    let _ = fs::remove_dir_all(&stage_dir);
    drop(lock_guard);
    res
}

/// Exclusive advisory `flock` guard that explicitly unlocks (`LOCK_UN`) before closing the fd.
/// Without explicit `LOCK_UN`, a sibling thread's concurrent `fork()` briefly duplicates the open
/// file description until `exec()` fires `O_CLOEXEC`, keeping the lock held across `close()`.
struct FlockGuard(fs::File);

impl FlockGuard {
    fn try_lock_exclusive(file: fs::File) -> Option<Self> {
        // SAFETY: flock on an open regular file descriptor owned by `file`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            Some(Self(file))
        } else {
            None
        }
    }
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        // SAFETY: unlocks the open file description owned by `self.0` before closing it.
        unsafe {
            libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

struct StageTargets<'a> {
    target_tag: &'a str,
    stage_dir: &'a Path,
    bin_path: &'a Path,
    plugin_dir: &'a Path,
    release_record: Option<&'a Path>,
    adopt_existing_prev: bool,
}

fn write_staged_release_record(
    stage_dir: &Path,
    manifest: &VerifiedManifest,
    archive_name: &str,
) -> Result<(PathBuf, String), String> {
    let mut rec = manifest.raw_doc.clone();
    rec.insert("format".into(), Value::Int(2));
    rec.insert("asset".into(), Value::str(archive_name));
    let body = format!("{}\n", pyjson::dumps(&Value::Dict(rec)));
    let digest = hex_digest(&Sha256::digest(body.as_bytes()));
    let rec_stage = stage_dir.join("release.json");
    let mut rf = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o644)
        .open(&rec_stage)
        .map_err(|e| format!("create staged release.json failed: {e}"))?;
    rf.write_all(body.as_bytes())
        .and_then(|()| rf.set_permissions(fs::Permissions::from_mode(0o644)))
        .and_then(|()| rf.sync_all())
        .map_err(|e| format!("write staged release.json failed: {e}"))?;
    Ok((rec_stage, digest))
}

fn swap_one_file(
    src: &Path,
    dst: &Path,
    mode: u32,
    expected_sha: &str,
    adopt_existing_prev: bool,
    backups: &mut Vec<(PathBuf, PathBuf, u32)>,
    created: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if dst.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing to replace symlink {}", dst.display()));
    }
    let bak = prev_path(dst);
    if bak.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing to overwrite symlinked backup {}", bak.display()));
    }
    // Skip already-matching targets; adopt existing `.prev` only during crash/mismatch recovery so
    // a clean same-version reinstall never downgrades a healthy install to an N-2 `.prev`.
    if is_regular_non_symlink_file(dst) && sha256_file(dst).is_ok_and(|got| got == expected_sha) {
        if adopt_existing_prev && is_regular_non_symlink_file(&bak) {
            backups.push((dst.to_path_buf(), bak, mode));
        }
        return Ok(());
    }
    if dst.exists() {
        // Write `.prev` atomically while `dst` remains live on disk so a crash leaves zero gap.
        copy_file_atomic(dst, &bak, mode)?;
        backups.push((dst.to_path_buf(), bak, mode));
    } else {
        created.push(dst.to_path_buf());
    }
    replace_file_atomic(src, dst, mode)
}

fn any_bundle_member_differs(manifest: &VerifiedManifest, targets: &StageTargets<'_>) -> bool {
    manifest.members.iter().any(|(name, (_, sha))| {
        let dst = if name == "crucible" {
            targets.bin_path.to_path_buf()
        } else {
            targets.plugin_dir.join(name)
        };
        !(is_regular_non_symlink_file(&dst) && sha256_file(&dst).is_ok_and(|got| got == *sha))
    })
}

fn swap_bundle_files(
    manifest: &VerifiedManifest,
    extract_dir: &Path,
    targets: &StageTargets<'_>,
    archive_name: &str,
    backups: &mut Vec<(PathBuf, PathBuf, u32)>,
    created: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let adopt_prev =
        targets.adopt_existing_prev || (targets.release_record.is_none() && any_bundle_member_differs(manifest, targets));
    // Swap plugins first, release.json second, and the crucible binary LAST so an interrupted update
    // never leaves a newer binary claiming "up to date" over stale plugins.
    for (name, (_, sha)) in &manifest.members {
        if name == "crucible" {
            continue;
        }
        swap_one_file(&extract_dir.join(name), &targets.plugin_dir.join(name), 0o755, sha, adopt_prev, backups, created)?;
    }
    if let Some(rec_path) = targets.release_record {
        let (rec_stage, rec_sha) = write_staged_release_record(targets.stage_dir, manifest, archive_name)?;
        swap_one_file(&rec_stage, rec_path, 0o644, &rec_sha, adopt_prev, backups, created)?;
    }
    let (_, bin_sha) = manifest
        .members
        .get("crucible")
        .ok_or_else(|| "release manifest missing crucible binary".to_string())?;
    swap_one_file(&extract_dir.join("crucible"), targets.bin_path, 0o755, bin_sha, adopt_prev, backups, created)
}

fn stage_and_swap(cfg: &UpdateConfig, targets: &StageTargets<'_>, say: &mut dyn FnMut(&str)) -> i32 {
    let target_tag = targets.target_tag;
    let stage_dir = targets.stage_dir;
    let base = cfg.release_base.trim_end_matches('/');
    let tag_base = if base.ends_with(target_tag) {
        base.to_string()
    } else {
        format!("{base}/{target_tag}")
    };
    let archive_name = asset_name(target_tag);
    let sums_url = format!("{tag_base}/SHA256SUMS");
    let archive_url = format!("{tag_base}/{archive_name}");

    let meta_agent = build_metadata_agent(cfg.allow_insecure_local);
    let dl_agent = build_agent(cfg.allow_insecure_local);

    say(&format!("Downloading Crucible {target_tag} ({archive_name})..."));
    let sums_bytes = match get_bytes(&meta_agent, &sums_url, MAX_SUMS_BYTES, None, None, cfg.allow_insecure_local) {
        Ok(b) => b,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };
    let expected_sha = match parse_sums(&sums_bytes, &archive_name) {
        Ok(h) => h,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };

    let archive_path = stage_dir.join(&archive_name);
    let mut archive_file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(0o600)
        .open(&archive_path)
    {
        Ok(f) => f,
        Err(e) => {
            say(&format!("crucible update: cannot create {}: {e}", archive_path.display()));
            return EXIT_FAILED;
        }
    };
    let mut progress = DownloadProgress::new(1, 0, 0, cfg.progress_tty_override);
    let mut dl_bytes = 0u64;
    let total_expected = std::cell::Cell::new(0u64);
    let dl_res = {
        let progress_cell = std::cell::RefCell::new(&mut progress);
        let mut on_len = |len: u64| {
            total_expected.set(len);
            progress_cell.borrow_mut().set_overall_total(len);
        };
        let mut on_bytes = |delta: u64| {
            dl_bytes = dl_bytes.saturating_add(delta);
            progress_cell.borrow_mut().on_chunk(1, &archive_name, dl_bytes, total_expected.get(), delta, say);
        };
        stream_to_writer_with(
            &dl_agent,
            &archive_url,
            MAX_ARCHIVE_BYTES,
            None,
            None,
            cfg.allow_insecure_local,
            &mut archive_file,
            TransferHooks {
                limit_rate_bps: None,
                on_content_length: Some(&mut on_len),
                on_bytes: Some(&mut on_bytes),
            },
        )
    };
    if let Err(e) = dl_res {
        progress.abort_line();
        say(&format!("crucible update: {e}"));
        return EXIT_FAILED;
    }
    if let Err(e) = archive_file.sync_all() {
        say(&format!("crucible update: sync failed: {e}"));
        return EXIT_FAILED;
    }
    drop(archive_file);
    progress.finish_file(1, &archive_name, dl_bytes, false, say);

    // Verify archive SHA-256 against SHA256SUMS.
    let got_sha = match sha256_file(&archive_path) {
        Ok(h) => h,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };
    if got_sha != expected_sha {
        say(&format!("crucible update: SHA-256 mismatch for {archive_name} (expected {expected_sha}, got {got_sha})"));
        return EXIT_FAILED;
    }

    // Verify flat USTAR archive, manifest.json, and all member sizes & SHA-256 hashes.
    let extract_dir = stage_dir.join("files");
    if let Err(e) = DirBuilder::new().mode(0o700).create(&extract_dir) {
        say(&format!("crucible update: mkdir failed: {e}"));
        return EXIT_FAILED;
    }
    let manifest = match verify_and_extract_bundle(&archive_path, target_tag, &extract_dir) {
        Ok(m) => m,
        Err(e) => {
            say(&format!("crucible update: {e}"));
            return EXIT_FAILED;
        }
    };
    say(&format!("Verified {archive_name} (server + {} plugins).", manifest.members.len() - 1));

    // Pre-swap self-test on staged binaries BEFORE touching the live installation.
    let staged_bin = extract_dir.join("crucible");
    if let Err(e) = run_binary_self_test(&staged_bin, &extract_dir, target_tag) {
        say(&format!("crucible update: staged self-test failed (live installation untouched): {e}"));
        return EXIT_FAILED;
    }

    if let Err(e) = fs::create_dir_all(targets.plugin_dir) {
        say(&format!("crucible update: cannot create plugin directory {}: {e}", targets.plugin_dir.display()));
        return EXIT_FAILED;
    }

    let mut backups: Vec<(PathBuf, PathBuf, u32)> = Vec::new();
    let mut created: Vec<PathBuf> = Vec::new();
    if let Err(e) = swap_bundle_files(&manifest, &extract_dir, targets, &archive_name, &mut backups, &mut created) {
        say(&format!("crucible update: swap failed ({e}); rolling back..."));
        return if rollback_files(&backups, &created, say) { EXIT_ROLLED_BACK } else { EXIT_ROLLBACK_FAILED };
    }

    // Post-swap verification; roll back automatically from .prev on failure.
    let verify_res = match &cfg.post_swap_hook {
        Some(hook) => hook(targets.bin_path, targets.plugin_dir),
        None => run_binary_self_test(targets.bin_path, targets.plugin_dir, target_tag),
    };
    if let Err(e) = verify_res {
        say(&format!("crucible update: post-swap verification failed ({e}); rolling back to previous version..."));
        return if rollback_files(&backups, &created, say) { EXIT_ROLLED_BACK } else { EXIT_ROLLBACK_FAILED };
    }

    say(&format!("Updated Crucible to {target_tag}. Previous binaries saved with .prev suffix."));
    EXIT_OK
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let meta = f.metadata().map_err(|e| format!("stat {} failed: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("refusing non-regular file {}", path.display()));
    }
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {} failed: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex_digest(&h.finalize()))
}

/// CLI entrypoint for `crucible update [--check] [--yes] [--tag vX.Y.Z]`.
pub fn run_update(args: &[String]) -> i32 {
    let mut check_only = false;
    let mut yes = false;
    let mut target_tag: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!(
                    "usage: crucible update [--check] [--yes] [--tag vX.Y.Z]\n\
                     \n\
                     Check GitHub for a newer Crucible release or update a bundle installation in place."
                );
                return EXIT_OK;
            }
            "--check" => check_only = true,
            "--yes" | "-y" => yes = true,
            "--tag" => {
                let Some(v) = args.get(i + 1) else {
                    eprintln!("crucible update: --tag requires a release tag such as v0.45.0");
                    return EXIT_USAGE;
                };
                target_tag = Some(v.clone());
                i += 1;
            }
            other => {
                eprintln!("crucible update: unknown option {other:?}");
                return EXIT_USAGE;
            }
        }
        i += 1;
    }
    let cfg = match UpdateConfig::from_env(check_only, yes, target_tag) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("crucible update: {e}");
            return EXIT_FAILED;
        }
    };
    let is_tty = update_check::stdin_stderr_are_tty();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let stderr = std::io::stderr();
    let mut writer = stderr.lock();
    execute_update(&cfg, is_tty, &mut reader, &mut writer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::sync::Arc;

    fn temp_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("crucible-selfupd-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn tar_header(name: &str, size: u64, typeflag: u8, linkname: &str) -> [u8; TAR_BLOCK] {
        let mut hdr = [0u8; TAR_BLOCK];
        hdr[..name.len()].copy_from_slice(name.as_bytes());
        hdr[100..108].copy_from_slice(b"0000755\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz = format!("{size:011o}\0");
        hdr[124..136].copy_from_slice(sz.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = typeflag;
        hdr[157..157 + linkname.len()].copy_from_slice(linkname.as_bytes());
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u64 = hdr.iter().map(|&b| b as u64).sum();
        let cks = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(cks.as_bytes());
        hdr
    }

    fn build_tar_gz(entries: &[(&str, &[u8], u8, &str)], extra_tail: &[u8]) -> Vec<u8> {
        let mut tar = Vec::new();
        for &(name, data, tf, link) in entries {
            tar.extend_from_slice(&tar_header(name, data.len() as u64, tf, link));
            tar.extend_from_slice(data);
            let pad = (TAR_BLOCK - (data.len() % TAR_BLOCK)) % TAR_BLOCK;
            tar.extend(std::iter::repeat_n(0u8, pad));
        }
        tar.extend(std::iter::repeat_n(0u8, 1024));
        tar.extend_from_slice(extra_tail);
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&tar).unwrap();
        enc.finish().unwrap()
    }

    fn make_fake_bundle(tag: &str, ver_script: &str, dirty: &str) -> (Vec<u8>, String) {
        let commit = "b".repeat(40);
        let bin_bytes = ver_script.as_bytes().to_vec();
        let mut payloads: Vec<(String, Vec<u8>)> = vec![("crucible".into(), bin_bytes)];
        for fam in CORE_FAMILIES {
            payloads.push((format!("libcrucible_{fam}.so"), format!("plugin-{fam}-{tag}\n").into_bytes()));
        }
        let mut members = Dict::new();
        for (name, data) in &payloads {
            let mut entry = Dict::new();
            entry.insert("size".into(), Value::Int(data.len() as i64));
            entry.insert("sha256".into(), Value::str(hex_digest(&Sha256::digest(data))));
            members.insert(name.clone(), Value::Dict(entry));
        }
        let mut build_info = Dict::new();
        build_info.insert("commit".into(), Value::str(&commit));
        build_info.insert("dirty".into(), Value::str(dirty));
        let mut manifest = Dict::new();
        manifest.insert("schema_version".into(), Value::Int(2));
        manifest.insert("tag".into(), Value::str(tag));
        manifest.insert("commit".into(), Value::str(&commit));
        manifest.insert("arch".into(), Value::str(ARCH));
        manifest.insert("rocm_series".into(), Value::str(ROCM_SERIES));
        manifest.insert("build_info".into(), Value::Dict(build_info));
        manifest.insert("members".into(), Value::Dict(members));
        let manifest_bytes = pyjson::dumps(&Value::Dict(manifest)).into_bytes();

        let mut tar_entries: Vec<(&str, &[u8], u8, &str)> = Vec::new();
        for (name, data) in &payloads {
            tar_entries.push((name.as_str(), data.as_slice(), b'0', ""));
        }
        tar_entries.push(("manifest.json", &manifest_bytes, b'0', ""));
        let gz = build_tar_gz(&tar_entries, &[]);
        let sums = format!("{}  {}\n", hex_digest(&Sha256::digest(&gz)), asset_name(tag));
        (gz, sums)
    }

    fn spawn_mock_http(routes: HashMap<String, Vec<u8>>, max_reqs: usize) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let routes = Arc::new(routes);
        let handle = std::thread::spawn(move || {
            for _ in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let path = req.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
                if let Some(body) = routes.get(path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(body);
                } else {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });
        (format!("http://127.0.0.1:{port}"), handle)
    }

    fn write_exec(path: &Path, content: &str) {
        fs::write(path, content).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn regression_manifest_historical_five_six_and_seven_plugin_tags() {
        let make_manifest = |tag: &str, fams: &[&str]| {
            let commit = "c".repeat(40);
            let mut members = Dict::new();
            let add = |m: &mut Dict, name: &str| {
                let mut e = Dict::new();
                e.insert("size".into(), Value::Int(128));
                e.insert("sha256".into(), Value::str("a".repeat(64)));
                m.insert(name.into(), Value::Dict(e));
            };
            add(&mut members, "crucible");
            for f in fams {
                add(&mut members, &format!("libcrucible_{f}.so"));
            }
            let mut bi = Dict::new();
            bi.insert("commit".into(), Value::str(&commit));
            bi.insert("dirty".into(), Value::str("0"));
            let mut doc = Dict::new();
            doc.insert("schema_version".into(), Value::Int(2));
            doc.insert("tag".into(), Value::str(tag));
            doc.insert("commit".into(), Value::str(&commit));
            doc.insert("arch".into(), Value::str(ARCH));
            doc.insert("rocm_series".into(), Value::str(ROCM_SERIES));
            doc.insert("build_info".into(), Value::Dict(bi));
            doc.insert("members".into(), Value::Dict(members));
            pyjson::dumps(&Value::Dict(doc)).into_bytes()
        };
        let five = ["deepseekv41", "flashnext", "glm5next", "inkling2", "qwen4"];
        let six = ["deepseekv41", "flashnext", "glm5next", "inkling2", "nemochonk", "qwen4"];
        assert!(parse_and_validate_manifest(&make_manifest("v0.45.1", &five), "v0.45.1").is_ok());
        assert!(parse_and_validate_manifest(&make_manifest("v0.46.0", &five), "v0.46.0").is_err());
        assert!(parse_and_validate_manifest(&make_manifest("v0.54.0", &six), "v0.54.0").is_ok());
        assert!(parse_and_validate_manifest(&make_manifest("v0.55.0", &six), "v0.55.0").is_ok());
        assert!(parse_and_validate_manifest(&make_manifest("v0.56.0", &six), "v0.56.0").is_err());
        let seven = ["deepseekv41", "flashnext", "glm5next", "inkling2", "muse_glimmer", "nemochonk", "qwen4"];
        for tag in ["v0.56.0", "v0.57.0", "v0.58.0", "v0.58.1", "v0.58.2"] {
            assert!(parse_and_validate_manifest(&make_manifest(tag, &seven), tag).is_ok());
        }
        let tag = "v0.58.3";
        assert!(parse_and_validate_manifest(&make_manifest(tag, &seven), tag).is_err());
        assert!(parse_and_validate_manifest(&make_manifest(tag, &CORE_FAMILIES), tag).is_ok());
    }

    #[test]
    fn regression_sums_rejects_non_ascii_at_field_boundaries() {
        for offset in [63, 65] {
            let line = format!("{}é  bundle", "0".repeat(offset));
            assert!(parse_sums(line.as_bytes(), "bundle").is_err());
        }
    }

    proptest! {
        #[test]
        fn prop_flat_plugin_name_grammar(family in "[a-z0-9_]{0,35}", extra in "[A-Z./-]") {
            let name = format!("libcrucible_{family}.so");
            prop_assert_eq!(is_valid_member_name(&name), (1..=32).contains(&family.len()));
            let other = format!("libcrucible_{family}{extra}.so");
            prop_assert!(!is_valid_member_name(&other));
        }

        #[test]
        fn prop_bundle_members_must_be_flat(dir in "[a-z0-9_]{0,16}", index in 0..CORE_FAMILIES.len()) {
            let plugin = format!("libcrucible_{}.so", CORE_FAMILIES[index]);
            for name in ["crucible", "manifest.json", &plugin] {
                prop_assert!(is_valid_member_name(name));
                let nested = format!("{dir}/{name}");
                prop_assert!(!is_valid_member_name(&nested));
            }
        }

        #[test]
        fn prop_sums_matches_exactly_one_asset(hash in "[0-9a-f]{64}", binary in any::<bool>(), patch in any::<u16>()) {
            let name = asset_name(&format!("v1.0.{patch}"));
            let marker = if binary { '*' } else { ' ' };
            let line = format!("{hash} {marker}{name}\n");
            prop_assert_eq!(parse_sums(line.as_bytes(), &name).unwrap(), hash);
            prop_assert!(parse_sums(line.as_bytes(), "another").is_err());
            prop_assert!(parse_sums(line.repeat(2).as_bytes(), &name).is_err());
        }
    }

    #[test]
    fn verify_bundle_rejects_traversal_symlinks_dirty_and_duplicate_json_keys() {
        let dir = temp_dir("sec");
        // Path traversal member
        let bad_trav = dir.join("trav.tar.gz");
        fs::write(&bad_trav, build_tar_gz(&[("../evil", b"x", b'0', "")], &[])).unwrap();
        assert!(verify_and_extract_bundle(&bad_trav, "v0.45.0", &dir.join("s1")).is_err());

        // Symlink member
        let bad_sym = dir.join("sym.tar.gz");
        fs::write(&bad_sym, build_tar_gz(&[("crucible", b"", b'2', "/etc/passwd")], &[])).unwrap();
        let s2 = dir.join("s2");
        fs::create_dir_all(&s2).unwrap();
        assert!(verify_and_extract_bundle(&bad_sym, "v0.45.0", &s2).is_err());

        // Dirty build_info
        let (dirty_gz, _) = make_fake_bundle("v0.45.0", "#!/bin/sh\necho 0.45.0\n", "1");
        let bad_dirty = dir.join("dirty.tar.gz");
        fs::write(&bad_dirty, dirty_gz).unwrap();
        let s3 = dir.join("s3");
        fs::create_dir_all(&s3).unwrap();
        assert!(verify_and_extract_bundle(&bad_dirty, "v0.45.0", &s3).unwrap_err().contains("dirty"));

        // Duplicate JSON keys in manifest
        let strict_json = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
        assert!(pyjson::loads_with(r#"{"a":1,"a":2}"#, strict_json).is_err());
        assert!(pyjson::loads_with(r#"{"a":1,"b":{"a":2}}"#, strict_json).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn self_update_valid_swap_bad_sha_refusal_and_automatic_rollback() {
        let dir = temp_dir("e2e");
        let build = dir.join("build");
        let lib = build.join("lib");
        fs::create_dir_all(&lib).unwrap();

        let old_script = "#!/bin/sh\necho 'crucible 0.44.33'\n";
        let new_script = "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'crucible 0.45.0'; exit 0; fi\nexit 0\n";
        let bin = build.join("crucible");
        write_exec(&bin, old_script);
        for fam in CORE_FAMILIES {
            write_exec(&lib.join(format!("libcrucible_{fam}.so")), &format!("old-{fam}\n"));
        }

        let (gz, sums) = make_fake_bundle("v0.45.0", new_script, "0");
        let api_json = r#"{"tag_name":"v0.45.0","html_url":"https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.45.0"}"#;

        // 1. --check prints latest version cleanly.
        let mut routes = HashMap::new();
        routes.insert("/api/latest".into(), api_json.as_bytes().to_vec());
        let (base, h) = spawn_mock_http(routes, 1);
        let cfg_chk = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: true,
            yes: false,
            target_tag: None,
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_chk, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_OK);
        let _ = h.join();
        let txt = String::from_utf8(out).unwrap();
        assert!(txt.contains("v0.44.33") && txt.contains("v0.45.0") && txt.contains("update available"), "{txt}");

        // 2. Bad SHA256SUMS fails BEFORE touching live binary!
        let mut bad_routes = HashMap::new();
        bad_routes.insert("/dl/v0.45.0/SHA256SUMS".into(), format!("{}  {}\n", "0".repeat(64), asset_name("v0.45.0")).into_bytes());
        bad_routes.insert(format!("/dl/v0.45.0/{}", asset_name("v0.45.0")), gz.clone());
        let (base, h) = spawn_mock_http(bad_routes, 2);
        let cfg_bad = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.45.0".into()),
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_bad, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_FAILED);
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), old_script);

        // 3. Failed post-swap verification rolls back automatically from .prev!
        let mut good_routes = HashMap::new();
        good_routes.insert("/dl/v0.45.0/SHA256SUMS".into(), sums.as_bytes().to_vec());
        good_routes.insert(format!("/dl/v0.45.0/{}", asset_name("v0.45.0")), gz.clone());
        let (base, h) = spawn_mock_http(good_routes.clone(), 2);
        let cfg_rb = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.45.0".into()),
            post_swap_hook: Some(Box::new(|_, _| Err("simulated post-swap failure".into()))),
        };
        let mut out = Vec::new();
        assert_eq!(
            execute_update(&cfg_rb, false, &mut Cursor::new(b"".as_slice()), &mut out),
            EXIT_ROLLED_BACK,
            "out={}",
            String::from_utf8_lossy(&out)
        );
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), old_script);
        assert_eq!(fs::read_to_string(lib.join("libcrucible_qwen4.so")).unwrap(), "old-qwen4\n");

        // 4. A valid update swaps the binary and all plugins and keeps .prev backups.
        let (base, h) = spawn_mock_http(good_routes, 2);
        let cfg_ok = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.45.0".into()),
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(
            execute_update(&cfg_ok, false, &mut Cursor::new(b"".as_slice()), &mut out),
            EXIT_OK,
            "out={}",
            String::from_utf8_lossy(&out)
        );
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), new_script);
        assert_eq!(fs::read_to_string(prev_path(&bin)).unwrap(), old_script);
        assert_eq!(fs::read_to_string(lib.join("libcrucible_qwen4.so")).unwrap(), "plugin-qwen4-v0.45.0\n");

        // 5. Source-tree dev build refuses in-place overwrite with clear hint (also when build/lib plugins exist, H5).
        let dev_bin = dir.join("rust/target/release/crucible");
        fs::create_dir_all(dev_bin.parent().unwrap()).unwrap();
        write_exec(&dev_bin, old_script);
        assert!(matches!(detect_install_layout(&dev_bin).unwrap(), InstallLayout::SourceCheckout { .. }));

        let src_repo = dir.join("src-repo");
        fs::create_dir_all(src_repo.join(".git")).unwrap();
        fs::create_dir_all(src_repo.join("build/lib")).unwrap();
        let src_bin = src_repo.join("build/crucible");
        write_exec(&src_bin, old_script);
        fs::write(src_repo.join("build/lib/libcrucible_qwen4.so"), b"src-plugin").unwrap();
        assert!(matches!(detect_install_layout(&src_bin).unwrap(), InstallLayout::SourceCheckout { .. }));

        // H5: exact version matching rejects prefix/substring match like "crucible 0.45.01" when expecting v0.45.0.
        let bad_ver_bin = dir.join("bad-ver-bin");
        write_exec(&bad_ver_bin, "#!/bin/sh\necho 'crucible 0.45.01'\n");
        assert!(run_binary_self_test(&bad_ver_bin, &lib, "v0.45.0").is_err());

        // H6: trailing bytes or concatenated second gzip stream after a valid archive must be rejected.
        let mut with_garbage = gz.clone();
        with_garbage.extend_from_slice(b"TRAILING_GARBAGE");
        let bad_arc = dir.join("trailing.tar.gz");
        fs::write(&bad_arc, &with_garbage).unwrap();
        let ext = dir.join("ext-trailing");
        fs::create_dir_all(&ext).unwrap();
        assert!(verify_and_extract_bundle(&bad_arc, "v0.45.0", &ext).is_err());

        let mut with_second_gz = gz.clone();
        with_second_gz.extend_from_slice(&gz);
        let bad_arc2 = dir.join("concat.tar.gz");
        fs::write(&bad_arc2, &with_second_gz).unwrap();
        let ext2 = dir.join("ext-concat");
        fs::create_dir_all(&ext2).unwrap();
        assert!(verify_and_extract_bundle(&bad_arc2, "v0.45.0", &ext2).is_err());

        // M8: Unicode-escaped duplicate keys in manifest.json are rejected by pyjson Duplicates::Refuse.
        let dup_unicode = br#"{"schema_version":2,"tag":"v0.45.0","\u0074ag":"v0.45.0"}"#;
        assert!(parse_and_validate_manifest(dup_unicode, "v0.45.0").is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flock_guard_unlocks_immediately_even_when_open_file_description_is_duplicated() {
        let dir = temp_dir("flock");
        let lock_path = dir.join(".crucible-update.lock");
        let f1 = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&lock_path).unwrap();
        let guard = FlockGuard::try_lock_exclusive(f1).expect("initial lock must succeed");

        // A second independent open must fail while the guard is held.
        let f_busy = OpenOptions::new().read(true).write(true).open(&lock_path).unwrap();
        assert!(FlockGuard::try_lock_exclusive(f_busy).is_none(), "active lock must reject concurrent updater");

        // Simulate a sibling test thread's fork() duplicating the open file description before exec().
        let dup_fd = unsafe { libc::dup(guard.0.as_raw_fd()) };
        assert!(dup_fd >= 0);

        // Dropping FlockGuard must call LOCK_UN so a subsequent open acquires the lock immediately even
        // before the duplicated fd is closed.
        drop(guard);
        let f2 = OpenOptions::new().read(true).write(true).open(&lock_path).unwrap();
        let guard2 = FlockGuard::try_lock_exclusive(f2);
        unsafe { libc::close(dup_fd) };
        assert!(guard2.is_some(), "LOCK_UN on drop must release flock even with a duplicated fd");
        drop(guard2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sec_m7_member_cap_and_symlink_rejections() {
        let dir = temp_dir("m7");

        // 1. Archive with > 64 members before manifest.json must be rejected at the cap.
        let names: Vec<String> = (0..65).map(|i| format!("libcrucible_p{i:02}.so")).collect();
        let entries: Vec<(&str, &[u8], u8, &str)> = names.iter().map(|n| (n.as_str(), b"x".as_slice(), b'0', "")).collect();
        let bomb_path = dir.join("many-members.tar.gz");
        fs::write(&bomb_path, build_tar_gz(&entries, &[])).unwrap();
        let stage = dir.join("stage-cap");
        fs::create_dir_all(&stage).unwrap();
        let err_cap = verify_and_extract_bundle(&bomb_path, "v0.45.0", &stage).unwrap_err();
        assert!(err_cap.contains("member count"), "expected member count cap error, got: {err_cap}");
        assert!(fs::read_dir(&stage).unwrap().count() <= 64);

        // 2. detect_install_layout rejects symlinked exe_dir/engine and symlinked engine/release.json.
        let b1 = dir.join("b1");
        fs::create_dir_all(&b1).unwrap();
        let bin1 = b1.join("crucible");
        write_exec(&bin1, "#!/bin/sh\necho 0.45.0\n");
        let real_eng = dir.join("real-eng");
        fs::create_dir_all(&real_eng).unwrap();
        fs::write(real_eng.join("release.json"), "{}").unwrap();
        std::os::unix::fs::symlink(&real_eng, b1.join("engine")).unwrap();
        assert!(
            detect_install_layout(&bin1).unwrap_err().contains("symlink"),
            "symlinked engine dir must be rejected"
        );

        let b2 = dir.join("b2");
        fs::create_dir_all(b2.join("engine")).unwrap();
        let bin2 = b2.join("crucible");
        write_exec(&bin2, "#!/bin/sh\necho 0.45.0\n");
        std::os::unix::fs::symlink(real_eng.join("release.json"), b2.join("engine/release.json")).unwrap();
        assert!(
            detect_install_layout(&bin2).unwrap_err().contains("symlink"),
            "symlinked release.json must be rejected"
        );

        // 3. copy_file_atomic refuses symlinked src via O_NOFOLLOW.
        let real_src = dir.join("real-src");
        fs::write(&real_src, b"secret").unwrap();
        let sym_src = dir.join("sym-src");
        std::os::unix::fs::symlink(&real_src, &sym_src).unwrap();
        assert!(copy_file_atomic(&sym_src, &dir.join("dst"), 0o644).is_err());

        // 4. Hung binary in run_binary_self_test times out cleanly and kills the child.
        let hung = dir.join("hung-bin");
        write_exec(&hung, "#!/bin/sh\nexec sleep 60\n");
        let err_timeout =
            run_binary_self_test_with_timeout(&hung, &dir, "v0.45.0", Duration::from_millis(120)).unwrap_err();
        assert!(err_timeout.contains("timed out"), "expected timeout error, got: {err_timeout}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sec_r1_m1_grandchild_holding_stdout_is_bounded_and_killed() {
        let dir = temp_dir("r1-m1");
        let holder = dir.join("grandchild-stdout-holder");
        write_exec(
            &holder,
            "#!/bin/sh\n(sleep 5) &\nif [ \"$1\" = \"--version\" ]; then echo 'crucible 0.45.0'; fi\nexit 0\n",
        );
        let err = run_binary_self_test_with_timeout(&holder, &dir, "v0.45.0", Duration::from_millis(150)).unwrap_err();
        assert!(err.contains("timed out"), "expected bounded pipe timeout error, got: {err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ism1_d3_crash_retry_mismatched_release_and_stale_tmp_cleanup() {
        let dir = temp_dir("ism1-d3");
        let build = dir.join("build");
        let lib = build.join("lib");
        let engine = build.join("engine");
        fs::create_dir_all(&lib).unwrap();
        fs::create_dir_all(&engine).unwrap();

        let old_script = "#!/bin/sh\necho 'crucible 0.44.33'\n";
        let new_script = "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'crucible 0.45.0'; exit 0; fi\nexit 0\n";
        let bin = build.join("crucible");
        write_exec(&bin, old_script);
        for fam in CORE_FAMILIES {
            write_exec(&lib.join(format!("libcrucible_{fam}.so")), &format!("old-{fam}\n"));
        }
        fs::write(engine.join("release.json"), r#"{"tag":"v0.44.33"}"#).unwrap();

        // Plant a stale `.crucible-update-*.tmp` directory from an earlier killed run.
        let stale_tmp = build.join(".crucible-update-deadbeef12345678.tmp");
        fs::create_dir_all(&stale_tmp).unwrap();
        fs::write(stale_tmp.join("partial"), b"stale").unwrap();

        // Simulate a crash after the first plugin swapped (new bytes live, old bytes in .prev) before binary swap.
        let first_plugin = lib.join("libcrucible_qwen4.so");
        let first_prev = prev_path(&first_plugin);
        write_exec(&first_prev, "old-qwen4\n");
        write_exec(&first_plugin, "plugin-qwen4-v0.45.0\n");

        let (gz, sums) = make_fake_bundle("v0.45.0", new_script, "0");
        let api_json = r#"{"tag_name":"v0.45.0","html_url":"https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.45.0"}"#;
        let mut routes = HashMap::new();
        routes.insert("/api/latest".into(), api_json.as_bytes().to_vec());
        routes.insert("/dl/v0.45.0/SHA256SUMS".into(), sums.as_bytes().to_vec());
        routes.insert(format!("/dl/v0.45.0/{}", asset_name("v0.45.0")), gz.clone());

        // 1. Retry with post-swap failure must preserve old .prev and roll back even the already-swapped plugin!
        let (base, h) = spawn_mock_http(routes.clone(), 3);
        let cfg_rb = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: None,
            post_swap_hook: Some(Box::new(|_, _| Err("simulated retry failure".into()))),
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_rb, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_ROLLED_BACK);
        let _ = h.join();
        assert!(!stale_tmp.exists(), "stale .crucible-update-*.tmp must be pruned under FlockGuard");
        assert_eq!(
            fs::read_to_string(&first_plugin).unwrap(),
            "old-qwen4\n",
            "retry rollback must restore already-swapped plugin from preserved .prev"
        );
        assert_eq!(fs::read_to_string(&bin).unwrap(), old_script);

        // 2. Re-plant post-plugin-swap state; clean retry must succeed and preserve v1 in .prev.
        write_exec(&first_prev, "old-qwen4\n");
        write_exec(&first_plugin, "plugin-qwen4-v0.45.0\n");
        let (base, h) = spawn_mock_http(routes.clone(), 3);
        let cfg_ok = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.44.33".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: None,
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        assert_eq!(
            execute_update(&cfg_ok, false, &mut Cursor::new(b"".as_slice()), &mut out),
            EXIT_OK,
            "out={}",
            String::from_utf8_lossy(&out)
        );
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), new_script);
        assert_eq!(fs::read_to_string(&first_prev).unwrap(), "old-qwen4\n", "retry must not clobber existing .prev");

        // 3. Mismatched release.json (binary v0.45.0 vs release.json v0.44.33) must print repair hint and not exit up-to-date.
        fs::write(engine.join("release.json"), r#"{"tag":"v0.44.33"}"#).unwrap();
        let (base, h) = spawn_mock_http(routes, 1);
        let cfg_mismatch = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.45.0".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: None,
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        let rc = execute_update(&cfg_mismatch, false, &mut Cursor::new(b"".as_slice()), &mut out);
        let _ = h.join();
        let txt = String::from_utf8(out).unwrap();
        assert_ne!(rc, EXIT_OK, "mismatched release.json must not exit EXIT_OK: {txt}");
        assert!(!txt.contains("up to date"), "must not claim up to date on mismatched release.json: {txt}");
        assert!(
            txt.contains("crucible update --tag v0.45.0 --yes"),
            "expected repair hint in output, got: {txt}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ism1_d3_swap_bundle_files_swaps_plugins_then_release_json_then_binary_last() {
        let dir = temp_dir("ism1-d3-order");
        let build = dir.join("build");
        let lib = build.join("lib");
        let engine = build.join("engine");
        let stage = dir.join("stage");
        let extract = stage.join("files");
        fs::create_dir_all(&lib).unwrap();
        fs::create_dir_all(&engine).unwrap();
        fs::create_dir_all(&extract).unwrap();

        let old_script = "#!/bin/sh\necho 'crucible 0.44.33'\n";
        let new_script = "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'crucible 0.45.0'; exit 0; fi\nexit 0\n";
        let bin = build.join("crucible");
        write_exec(&bin, old_script);
        for fam in CORE_FAMILIES {
            write_exec(&lib.join(format!("libcrucible_{fam}.so")), &format!("old-{fam}\n"));
        }
        let rec_path = engine.join("release.json");
        fs::write(&rec_path, r#"{"tag":"v0.44.33"}"#).unwrap();

        let (gz, _) = make_fake_bundle("v0.45.0", new_script, "0");
        let arc = stage.join(asset_name("v0.45.0"));
        fs::write(&arc, &gz).unwrap();
        let manifest = verify_and_extract_bundle(&arc, "v0.45.0", &extract).unwrap();

        // Inject a failure right at the binary swap by making crucible.prev a symlink.
        std::os::unix::fs::symlink(dir.join("outside"), prev_path(&bin)).unwrap();
        let targets = StageTargets {
            target_tag: "v0.45.0",
            stage_dir: &stage,
            bin_path: &bin,
            plugin_dir: &lib,
            release_record: Some(&rec_path),
            adopt_existing_prev: true,
        };
        let mut backups = Vec::new();
        let mut created = Vec::new();
        let err = swap_bundle_files(&manifest, &extract, &targets, &asset_name("v0.45.0"), &mut backups, &mut created)
            .unwrap_err();
        assert!(err.contains("symlinked backup"), "unexpected err={err}");

        // Because binary swaps LAST, all plugins and release.json were already swapped before the binary fault!
        for fam in CORE_FAMILIES {
            assert_eq!(
                fs::read_to_string(lib.join(format!("libcrucible_{fam}.so"))).unwrap(),
                format!("plugin-{fam}-v0.45.0\n")
            );
            assert_eq!(
                fs::read_to_string(lib.join(format!("libcrucible_{fam}.so.prev"))).unwrap(),
                format!("old-{fam}\n")
            );
        }
        assert!(fs::read_to_string(&rec_path).unwrap().contains("\"v0.45.0\""));
        assert_eq!(fs::read_to_string(prev_path(&rec_path)).unwrap(), r#"{"tag":"v0.44.33"}"#);
        assert_eq!(fs::read_to_string(&bin).unwrap(), old_script, "binary must still be old before binary swap");

        // Remove injected symlink fault and retry swap_bundle_files: skips matching plugins/release.json, swaps binary!
        fs::remove_file(prev_path(&bin)).unwrap();
        let stage2 = dir.join("stage2");
        let extract2 = stage2.join("files");
        fs::create_dir_all(&extract2).unwrap();
        let manifest2 = verify_and_extract_bundle(&arc, "v0.45.0", &extract2).unwrap();
        let targets2 = StageTargets {
            target_tag: "v0.45.0",
            stage_dir: &stage2,
            bin_path: &bin,
            plugin_dir: &lib,
            release_record: Some(&rec_path),
            adopt_existing_prev: true,
        };
        let mut backups2 = Vec::new();
        let mut created2 = Vec::new();
        swap_bundle_files(&manifest2, &extract2, &targets2, &asset_name("v0.45.0"), &mut backups2, &mut created2)
            .unwrap();
        assert_eq!(fs::read_to_string(&bin).unwrap(), new_script);
        assert_eq!(fs::read_to_string(prev_path(&bin)).unwrap(), old_script);
        // Every skipped file's original v1 .prev backup must remain intact and registered in backups2.
        assert_eq!(backups2.len(), CORE_FAMILIES.len() + 2);
        for fam in CORE_FAMILIES {
            assert_eq!(
                fs::read_to_string(lib.join(format!("libcrucible_{fam}.so.prev"))).unwrap(),
                format!("old-{fam}\n")
            );
        }
        assert_eq!(fs::read_to_string(prev_path(&rec_path)).unwrap(), r#"{"tag":"v0.44.33"}"#);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn r1_m2_clean_reinstall_keeps_healthy_version_and_l2_check_reports_mismatch() {
        let dir = temp_dir("r1-m2-l2");
        let build = dir.join("build");
        let lib = build.join("lib");
        let engine = build.join("engine");
        fs::create_dir_all(&lib).unwrap();
        fs::create_dir_all(&engine).unwrap();

        let v58_script = "#!/bin/sh\necho 'crucible 0.58.0'\n";
        let v59_script = "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'crucible 0.59.0'; exit 0; fi\nexit 0\n";
        let bin = build.join("crucible");

        // Install a healthy v0.59.0 bundle with stale N-2 (v0.58.0) .prev files on disk.
        let (gz, sums) = make_fake_bundle("v0.59.0", v59_script, "0");
        write_exec(&bin, v59_script);
        write_exec(&prev_path(&bin), v58_script);
        for fam in CORE_FAMILIES {
            write_exec(&lib.join(format!("libcrucible_{fam}.so")), &format!("plugin-{fam}-v0.59.0\n"));
            write_exec(&lib.join(format!("libcrucible_{fam}.so.prev")), &format!("old-v58-{fam}\n"));
        }
        let rec_path = engine.join("release.json");
        fs::write(&rec_path, r#"{"tag":"v0.59.0"}"#).unwrap();
        fs::write(prev_path(&rec_path), r#"{"tag":"v0.58.0"}"#).unwrap();

        let mut routes = HashMap::new();
        routes.insert(
            "/api/latest".into(),
            br#"{"tag_name":"v0.59.0","html_url":"https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.59.0"}"#
                .to_vec(),
        );
        routes.insert("/dl/v0.59.0/SHA256SUMS".into(), sums.as_bytes().to_vec());
        routes.insert(format!("/dl/v0.59.0/{}", asset_name("v0.59.0")), gz);

        // M2: Clean same-version reinstall whose post-swap verification fails must NOT downgrade v0.59.0 to stale v0.58.0 .prev!
        let (base, h) = spawn_mock_http(routes.clone(), 2);
        let cfg_reinstall = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.59.0".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.59.0".into()),
            post_swap_hook: Some(Box::new(|_, _| Err("simulated reinstall check failure".into()))),
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_reinstall, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_ROLLED_BACK);
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), v59_script, "clean reinstall must not downgrade binary to N-2 .prev");
        assert_eq!(
            fs::read_to_string(lib.join("libcrucible_qwen4.so")).unwrap(),
            "plugin-qwen4-v0.59.0\n",
            "clean reinstall must not downgrade plugins to N-2 .prev"
        );
        assert!(fs::read_to_string(&rec_path).unwrap().contains("v0.59.0"));

        // Also test clean reinstall without release.json (flat/FHS layout) with stale v0.58.0 .prev.
        fs::remove_file(&rec_path).unwrap();
        let (base, h) = spawn_mock_http(routes.clone(), 2);
        let cfg_no_rec = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.59.0".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: false,
            yes: true,
            target_tag: Some("v0.59.0".into()),
            post_swap_hook: Some(Box::new(|_, _| Err("simulated reinstall check failure".into()))),
        };
        let mut out = Vec::new();
        assert_eq!(execute_update(&cfg_no_rec, false, &mut Cursor::new(b"".as_slice()), &mut out), EXIT_ROLLED_BACK);
        let _ = h.join();
        assert_eq!(fs::read_to_string(&bin).unwrap(), v59_script);
        assert_eq!(fs::read_to_string(lib.join("libcrucible_qwen4.so")).unwrap(), "plugin-qwen4-v0.59.0\n");

        // L2: `crucible update --check` with mismatched release.json must report repair command, not "(up to date)".
        fs::write(&rec_path, r#"{"tag":"v0.58.0"}"#).unwrap();
        let (base, h) = spawn_mock_http(routes, 1);
        let cfg_chk = UpdateConfig {
            api_url: format!("{base}/api/latest"),
            release_base: format!("{base}/dl"),
            installed_version: "0.59.0".into(),
            exe_path: bin.clone(),
            allow_insecure_local: true,
            free_space_override: Some(10u64 << 30),
            progress_tty_override: Some(false),
            check_only: true,
            yes: false,
            target_tag: None,
            post_swap_hook: None,
        };
        let mut out = Vec::new();
        let rc = execute_update(&cfg_chk, false, &mut Cursor::new(b"".as_slice()), &mut out);
        let _ = h.join();
        let txt = String::from_utf8(out).unwrap();
        assert_ne!(rc, EXIT_OK, "--check must not exit EXIT_OK on mismatched release.json: {txt}");
        assert!(!txt.contains("up to date"), "--check must not report up to date on mismatched release.json: {txt}");
        assert!(
            txt.contains("crucible update --tag v0.59.0 --yes"),
            "--check must print repair command, got: {txt}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
