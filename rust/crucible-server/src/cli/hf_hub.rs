//! Native Hugging Face Hub repo resolution and download (`<org>/<repo>[@<rev>]`) in pure Rust (`ureq` + `rustls`),
//! reusing the standard `~/.cache/huggingface/hub` layout (`models--<org>--<repo>/blobs/` + `snapshots/<commit>/` +
//! `refs/<rev>`) without Python `huggingface_hub`.
use super::http_fetch::{
    self, build_agent, build_metadata_agent, get_bytes, percent_encode_segment, stream_resumable_with,
    url_matches_hf_host, ResumeStatus, TransferHooks,
};
use super::stage_swap::{
    self, best_effort_promote_pending_ref, collect_external_engram_shards, ensure_owned_dir, git_blob_sha1_file,
    has_dir_candidates, is_reusable_snapshot_file, materialize_blob_file, promote_pending_ref, sha256_file, sync_dir,
    sync_owned_file, try_reuse_snapshot_blob, verify_owned_dir, verify_ref_target, write_ref_atomic, LocalBlobReuse,
    EXTERNAL_ENGRAM_JSON_LIMITS, HF_API_JSON_LIMITS, MAX_REF_FILE_BYTES, WEIGHT_INDEX_JSON_LIMITS,
};
use crucible_chat::pyjson::{self, Duplicates, LoadOptions};
use crucible_chat::Value;
use std::collections::{HashMap, HashSet};
use std::ffi::{CString, OsStr};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
/// Error returned when no absolute Hugging Face Hub cache directory can be determined from the environment.
pub const MISSING_CACHE_DIR_ERR: &str =
    "cannot determine Hugging Face cache directory (set HF_HUB_CACHE, HF_HOME, or HOME to an absolute path)";
/// Safety headroom kept free on the target filesystem before starting a download (16 GiB).
pub const DEFAULT_PULL_SPACE_RESERVE_BYTES: u64 = 16u64 << 30;
const MAX_API_BYTES: u64 = 16 << 20;
const MAX_METADATA_JSON_BYTES: u64 = 16 << 20;
const MAX_WEIGHT_INDEX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SINGLE_FILE_BYTES: u64 = 64u64 << 30;
const MAX_ENGRAM_FILE_BYTES: u64 = 256u64 << 30;
const MAX_EXTERNAL_ENGRAM_MANIFEST_BYTES: u64 = 64 * 1024;
const TTY_REFRESH_INTERVAL: Duration = Duration::from_millis(250);
const LOG_REFRESH_INTERVAL: Duration = Duration::from_secs(15);

/// Parsed Hugging Face model repository specification (`<org>/<repo>[@<rev>]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoSpec {
    pub org: String,
    pub repo: String,
    pub revision: String,
}

impl RepoSpec {
    pub fn repo_id(&self) -> String {
        format!("{}/{}", self.org, self.repo)
    }
    pub fn cache_folder_name(&self) -> String {
        format!("models--{}--{}", self.org, self.repo)
    }
}

/// Options for resolving or downloading a Hugging Face model repository.
#[derive(Clone, Debug)]
pub struct HfOptions {
    pub endpoint: String,
    pub cache_dir: PathBuf,
    pub offline: bool,
    pub allow_insecure_local: bool,
    pub token: Option<String>,
    pub limit_rate_bps: Option<u64>,
    pub force_space: bool,
    pub space_reserve_bytes: u64,
    pub free_space_override: Option<u64>,
    pub progress_tty_override: Option<bool>,
}

impl Default for HfOptions {
    fn default() -> Self {
        Self {
            endpoint: std::env::var("HF_ENDPOINT")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.into()),
            cache_dir: default_hub_cache().unwrap_or_default(),
            offline: false,
            allow_insecure_local: false,
            token: std::env::var("HF_TOKEN").ok().filter(|s| !s.is_empty()),
            limit_rate_bps: None,
            force_space: false,
            space_reserve_bytes: DEFAULT_PULL_SPACE_RESERVE_BYTES,
            free_space_override: None,
            progress_tty_override: None,
        }
    }
}

/// Strip C0/C1/DEL control characters (including ANSI ESC, CR, LF) before printing untrusted names to a terminal.
pub fn sanitize_terminal_str(s: &str) -> String {
    s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect()
}

/// Query available non-root disk bytes on `path` (walking up to the nearest existing ancestor) via `statvfs`.
/// Rejects broken symlinks along `path` and handles relative nonexistent paths cleanly.
pub fn available_disk_bytes(path: &Path) -> Result<u64, String> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| PathBuf::from(".").join(path))
    };
    // Strip trailing slashes so Linux lstat inspects a trailing-slash dangling symlink instead of returning ENOENT.
    let raw_bytes = abs.as_os_str().as_bytes();
    let trimmed_bytes = if raw_bytes.len() > 1 {
        let mut end = raw_bytes.len();
        while end > 1 && raw_bytes[end - 1] == b'/' {
            end -= 1;
        }
        &raw_bytes[..end]
    } else {
        raw_bytes
    };
    let abs = PathBuf::from(std::ffi::OsStr::from_bytes(trimmed_bytes));
    // Reject dangling symlinks rather than silently probing the parent filesystem.
    for anc in abs.ancestors() {
        if let Ok(meta) = fs::symlink_metadata(anc) {
            if meta.file_type().is_symlink() && fs::metadata(anc).is_err() {
                return Err(format!("broken symlink along target path: {}", anc.display()));
            }
            break;
        }
    }
    let mut probe: &Path = &abs;
    while !probe.exists() {
        let Some(parent) = probe.parent() else {
            break;
        };
        if parent == probe || parent.as_os_str().is_empty() {
            probe = Path::new(".");
            break;
        }
        probe = parent;
    }
    if probe.as_os_str().is_empty() {
        probe = Path::new(".");
    }
    let cpath = CString::new(probe.as_os_str().as_bytes())
        .map_err(|_| format!("invalid path for statvfs: {}", probe.display()))?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: cpath is a valid NUL-terminated path and `st` is valid writable storage.
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut st) };
    if rc != 0 {
        return Err(format!("statvfs {} failed: {}", probe.display(), std::io::Error::last_os_error()));
    }
    Ok((st.f_bavail as u64).saturating_mul(st.f_frsize as u64))
}

/// Verify that the filesystem holding `target_dir` has at least `remaining_bytes + reserve_bytes` free.
pub fn check_download_space(
    target_dir: &Path,
    remaining_bytes: u64,
    reserve_bytes: u64,
    avail_override: Option<u64>,
) -> Result<u64, String> {
    let avail = match avail_override {
        Some(v) => v,
        None => available_disk_bytes(target_dir)?,
    };
    let needed = remaining_bytes.saturating_add(reserve_bytes);
    if avail < needed {
        let gib = (1u64 << 30) as f64;
        return Err(format!(
            "insufficient free disk space in {}: need {:.2} GiB ({:.2} GiB remaining download + {:.1} GiB safety reserve), only {:.2} GiB available. Free space, set HF_HUB_CACHE to another drive, or pass --force-space.",
            target_dir.display(),
            needed as f64 / gib,
            remaining_bytes as f64 / gib,
            reserve_bytes as f64 / gib,
            avail as f64 / gib,
        ));
    }
    Ok(avail)
}

/// Format an ETA from remaining bytes and average bytes per second.
pub fn format_eta(remaining_bytes: u64, bytes_per_sec: f64) -> String {
    if remaining_bytes == 0 {
        return "0s".into();
    }
    if !bytes_per_sec.is_finite() || bytes_per_sec <= 1.0 {
        return "--".into();
    }
    let secs = (remaining_bytes as f64 / bytes_per_sec).ceil() as u64;
    if secs >= 3600 {
        format!("{}h{:02}m", secs / 3600, (secs % 3600) / 60)
    } else if secs >= 60 {
        format!("{}m{:02}s", secs / 60, secs % 60)
    } else {
        format!("{secs}s")
    }
}

/// Format a single clean download progress line (shared by TTY and non-TTY output).
#[allow(clippy::too_many_arguments)]
pub fn format_progress_line(
    file_idx: usize,
    total_files: usize,
    file_name: &str,
    file_done: u64,
    file_total: u64,
    overall_done: u64,
    overall_total: u64,
    speed_bps: f64,
) -> String {
    let safe_name = sanitize_terminal_str(file_name);
    let speed_mbs = if speed_bps.is_finite() && speed_bps > 0.0 { speed_bps / 1e6 } else { 0.0 };
    if file_total == 0 {
        return format!(
            "[{file_idx}/{total_files}] {safe_name} | {:.2} MB | {speed_mbs:.1} MB/s",
            file_done as f64 / 1e6
        );
    }
    let file_pct = ((file_done.min(file_total) as f64) * 100.0 / (file_total as f64)).min(100.0);
    let rem_overall = overall_total.saturating_sub(overall_done);
    let eta = format_eta(rem_overall, speed_bps);
    let base = format!(
        "[{file_idx}/{total_files}] {safe_name} | {:.2} / {:.2} GB ({file_pct:.1}%) | {speed_mbs:.1} MB/s | ETA {eta}",
        file_done as f64 / 1e9,
        file_total as f64 / 1e9,
    );
    if total_files > 1 && overall_total > 0 {
        let ov_pct = ((overall_done.min(overall_total) as f64) * 100.0 / (overall_total as f64)).min(100.0);
        format!("{base} | total {ov_pct:.1}%")
    } else {
        base
    }
}

/// Live streaming download progress reporter (TTY single-line 4 Hz update vs clean non-TTY newline summaries).
pub struct DownloadProgress {
    is_tty: bool,
    total_files: usize,
    overall_total: u64,
    overall_done: u64,
    session_bytes: u64,
    started: Instant,
    last_tty_emit: Instant,
    last_log_emit: Instant,
    last_log_bucket: u8,
    tty_active: bool,
}

impl DownloadProgress {
    pub fn new(total_files: usize, overall_total: u64, already_done: u64, tty_override: Option<bool>) -> Self {
        let is_tty = tty_override.unwrap_or_else(|| {
            // SAFETY: querying isatty on stderr fd 2 has no preconditions.
            unsafe { libc::isatty(libc::STDERR_FILENO) == 1 }
        });
        let now = Instant::now();
        let start_pct = if overall_total == 0 {
            100u8
        } else {
            ((already_done.min(overall_total) as f64 * 100.0) / overall_total as f64) as u8
        };
        Self {
            is_tty,
            total_files,
            overall_total,
            overall_done: already_done.min(overall_total),
            session_bytes: 0,
            started: now,
            last_tty_emit: now.checked_sub(TTY_REFRESH_INTERVAL).unwrap_or(now),
            last_log_emit: now,
            last_log_bucket: start_pct / 10,
            tty_active: false,
        }
    }

    pub fn is_tty(&self) -> bool {
        self.is_tty
    }

    pub fn speed_bps(&self) -> f64 {
        let secs = self.started.elapsed().as_secs_f64();
        if secs <= 1e-6 {
            0.0
        } else {
            self.session_bytes as f64 / secs
        }
    }

    /// Update total expected bytes once HTTP `Content-Length` is known (e.g., release archive downloads).
    pub fn set_overall_total(&mut self, total: u64) {
        self.overall_total = total;
        if total > 0 {
            let pct = ((self.overall_done.min(total) as f64 * 100.0) / total as f64) as u8;
            self.last_log_bucket = pct / 10;
        }
    }

    /// Rewind accounted progress when a resumed download receives HTTP 200 or re-downloads a corrupt cached blob.
    pub fn rewind(&mut self, bytes: u64) {
        self.overall_done = self.overall_done.saturating_sub(bytes);
        if self.overall_total > 0 {
            let pct = ((self.overall_done as f64 * 100.0) / self.overall_total as f64) as u8;
            self.last_log_bucket = pct / 10;
        }
    }

    /// Record `delta` newly downloaded bytes and emit a progress update if the throttle allows.
    pub fn on_chunk(
        &mut self,
        file_idx: usize,
        file_name: &str,
        file_done: u64,
        file_total: u64,
        delta: u64,
        log: &mut dyn FnMut(&str),
    ) {
        self.overall_done = if self.overall_total > 0 {
            self.overall_done.saturating_add(delta).min(self.overall_total)
        } else {
            self.overall_done.saturating_add(delta)
        };
        self.session_bytes = self.session_bytes.saturating_add(delta);
        let now = Instant::now();
        if self.is_tty {
            if now.duration_since(self.last_tty_emit) >= TTY_REFRESH_INTERVAL {
                self.last_tty_emit = now;
                let line = format_progress_line(
                    file_idx,
                    self.total_files,
                    file_name,
                    file_done,
                    file_total,
                    self.overall_done,
                    self.overall_total,
                    self.speed_bps(),
                );
                let mut err = std::io::stderr().lock();
                let _ = write!(err, "\r\x1b[2K{line}");
                let _ = err.flush();
                self.tty_active = true;
            }
        } else {
            let bucket_advanced = if self.overall_total > 0 {
                let pct = ((self.overall_done as f64 * 100.0) / self.overall_total as f64) as u8;
                let bucket = pct / 10;
                if bucket > self.last_log_bucket {
                    self.last_log_bucket = bucket;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if bucket_advanced || now.duration_since(self.last_log_emit) >= LOG_REFRESH_INTERVAL {
                self.last_log_emit = now;
                let line = format_progress_line(
                    file_idx,
                    self.total_files,
                    file_name,
                    file_done,
                    file_total,
                    self.overall_done,
                    self.overall_total,
                    self.speed_bps(),
                );
                log(&format!("  {line}"));
            }
        }
    }

    /// Mark a file complete (clears the in-place TTY line or logs completion in non-TTY mode).
    pub fn finish_file(
        &mut self,
        file_idx: usize,
        file_name: &str,
        file_total: u64,
        skipped: bool,
        log: &mut dyn FnMut(&str),
    ) {
        let safe_name = sanitize_terminal_str(file_name);
        if self.is_tty {
            let line = format_progress_line(
                file_idx,
                self.total_files,
                &safe_name,
                file_total,
                file_total,
                self.overall_done,
                self.overall_total,
                self.speed_bps(),
            );
            let mut err = std::io::stderr().lock();
            if skipped {
                if self.tty_active {
                    let _ = write!(err, "\r\x1b[2K");
                }
                let _ = writeln!(err, "  [{file_idx}/{}] {safe_name} (cached)", self.total_files);
            } else {
                let _ = writeln!(err, "\r\x1b[2K{line}");
            }
            let _ = err.flush();
            self.tty_active = false;
        } else if skipped {
            log(&format!("  [{file_idx}/{}] {safe_name} ({file_total} bytes, cached)", self.total_files));
        } else {
            let line = format_progress_line(
                file_idx,
                self.total_files,
                &safe_name,
                file_total,
                file_total,
                self.overall_done,
                self.overall_total,
                self.speed_bps(),
            );
            log(&format!("  {line}"));
        }
    }

    /// Flush a trailing newline if an error occurs while a TTY progress line is active.
    pub fn abort_line(&mut self) {
        if self.is_tty && self.tty_active {
            let mut err = std::io::stderr().lock();
            let _ = writeln!(err);
            let _ = err.flush();
            self.tty_active = false;
        }
    }
}

/// Pure helper resolving the standard Hugging Face Hub cache directory from explicit environment values.
/// Returns `None` when no absolute cache root can be determined (never falls back to `/tmp`).
pub fn default_hub_cache_from(
    hf_hub_cache: Option<&OsStr>,
    hf_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(v) = hf_hub_cache.filter(|s| !s.is_empty()) {
        let p = PathBuf::from(v);
        return p.is_absolute().then_some(p);
    }
    if let Some(v) = hf_home.filter(|s| !s.is_empty()) {
        let p = PathBuf::from(v);
        return p.is_absolute().then(|| p.join("hub"));
    }
    let h = home.filter(|s| !s.is_empty())?;
    let p = PathBuf::from(h);
    p.is_absolute().then(|| p.join(".cache/huggingface/hub"))
}

/// Resolve the standard Hugging Face Hub cache directory (`$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
/// `$HOME/.cache/huggingface/hub`). Returns `None` when unset, empty, or relative (never falls back to `/tmp`).
pub fn default_hub_cache() -> Option<PathBuf> {
    default_hub_cache_from(
        std::env::var_os("HF_HUB_CACHE").as_deref(),
        std::env::var_os("HF_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

struct RepoLockGuard {
    _lock: stage_swap::FlockFile,
}

impl RepoLockGuard {
    fn acquire(model_dir: &Path, repo_id: &str) -> Result<Self, String> {
        stage_swap::FlockFile::acquire(
            &model_dir.join(".pull.lock"),
            "repo lock",
            &format!("another download is already in progress for {repo_id}"),
        )
        .map(|_lock| Self { _lock })
    }
}

fn read_ref_file(ref_path: &Path) -> Result<Option<String>, String> {
    let f = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(ref_path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(format!("refusing symlinked ref file {}", ref_path.display()));
        }
        Err(e) => return Err(format!("cannot read ref file {}: {e}", ref_path.display())),
    };
    let meta = f
        .metadata()
        .map_err(|e| format!("cannot stat ref file {}: {e}", ref_path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("refusing non-regular ref file {}", ref_path.display()));
    }
    if meta.uid() != stage_swap::my_euid() {
        return Err(format!("refusing ref file {} owned by another user", ref_path.display()));
    }
    if meta.len() > MAX_REF_FILE_BYTES {
        return Err(format!("ref file {} exceeds size limit", ref_path.display()));
    }
    let mut text = String::new();
    f.take(MAX_REF_FILE_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| format!("cannot read ref file {}: {e}", ref_path.display()))?;
    if text.len() as u64 > MAX_REF_FILE_BYTES {
        return Err(format!("ref file {} exceeds size limit", ref_path.display()));
    }
    Ok(Some(text.trim().to_string()))
}

fn valid_segment(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn valid_revision(s: &str) -> bool {
    !s.is_empty() && s.split('/').all(valid_segment)
}

fn is_commit_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parse `<org>/<repo>` or `<org>/<repo>@<rev>` regardless of local working directory entries (used by `crucible pull`).
pub fn parse_repo_spec_unconditional(raw: &str) -> Option<RepoSpec> {
    if raw.is_empty()
        || raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with('~')
    {
        return None;
    }
    let (repo_part, rev) = match raw.split_once('@') {
        Some((left, right)) => (left, right),
        None => (raw, "main"),
    };
    let mut parts = repo_part.split('/');
    let org = parts.next()?;
    let repo = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if !valid_segment(org) || !valid_segment(repo) || !valid_revision(rev) {
        return None;
    }
    Some(RepoSpec { org: org.to_string(), repo: repo.to_string(), revision: rev.to_string() })
}

/// Parse `<org>/<repo>` or `<org>/<repo>@<rev>` when `raw` is not an existing local path and not explicitly path-like
/// (`/`, `./`, `../`, `~`).
pub fn parse_repo_spec(raw: &str) -> Option<RepoSpec> {
    if Path::new(raw).exists() {
        return None;
    }
    parse_repo_spec_unconditional(raw)
}

fn nonempty(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn valid_external_engram_shard(file: &str) -> bool {
    file.ends_with(".safetensors")
        && !file.starts_with('.')
        && !file.contains("..")
        && file.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub(super) fn check_external_engram_manifest(dir: &Path, expected_keys: &HashSet<String>) -> Result<usize, String> {
    let mut root = stage_swap::SidecarRoot::open(dir)
        .map_err(|_| "invalid external_engram.json size or type".to_string())?;
    let raw = root
        .read_file_bounded("external_engram.json", MAX_EXTERNAL_ENGRAM_MANIFEST_BYTES)
        .map_err(|_| "invalid external_engram.json size or type")?;
    let text = std::str::from_utf8(&raw).map_err(|_| "invalid external_engram.json")?;
    let load_opts = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    let doc = pyjson::loads_with_limits(text, load_opts, EXTERNAL_ENGRAM_JSON_LIMITS)
        .map_err(|_| "invalid external_engram.json")?;
    let map = doc
        .get("weight_map")
        .and_then(Value::as_dict)
        .filter(|m| !m.is_empty())
        .ok_or("missing or empty weight_map in external_engram.json")?;
    if map.len() != expected_keys.len() {
        return Err("incomplete or unexpected entries in external_engram.json".into());
    }
    let mut shards = HashSet::new();
    for key in expected_keys {
        let file = map
            .get(key)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("missing external Engram tensor {key:?} in external_engram.json"))?;
        if !valid_external_engram_shard(file) {
            return Err(format!("invalid external Engram shard {file:?} in external_engram.json"));
        }
        shards.insert(file);
    }
    for file in &shards {
        root.check_shard(file)?;
    }
    Ok(shards.len())
}

fn check_deepseek_engram(dir: &Path, weight_map: Option<&crucible_chat::Dict>) -> Result<(), String> {
    if !super::formats::is_deepseekv41(dir) {
        return Ok(());
    }
    let cfg = super::formats::deepseekv41_config(dir)?;
    if cfg.engram_layer_ids.is_empty() {
        return Ok(());
    }
    if let Some(map) = weight_map.filter(|m| {
        m.keys().any(|k| {
            k.ends_with(".engram.embed.weight")
                || k.ends_with(".engram.embed.scale")
                || k.ends_with(".engram.wkv.scale")
        })
    }) {
        for &lid in &cfg.engram_layer_ids {
            for suffix in ["embed.weight", "embed.scale"] {
                let key = format!("layers.{lid}.engram.{suffix}");
                if !map.contains_key(&key) {
                    return Err(format!("missing indexed Engram tensor {key:?} in model.safetensors.index.json"));
                }
            }
        }
        return Ok(());
    }
    if dir.join("external_engram.json").symlink_metadata().is_ok() {
        let mut keys = HashSet::new();
        for &lid in &cfg.engram_layer_ids {
            keys.insert(format!("layers.{lid}.engram.embed.weight"));
            keys.insert(format!("layers.{lid}.engram.embed.scale"));
        }
        return check_external_engram_manifest(dir, &keys).map(|_| ());
    }
    if !nonempty(&dir.join("ngram_embedding.safetensors")) {
        return Err("missing or empty ngram_embedding.safetensors for deepseek_v41 Engram layers".into());
    }
    Ok(())
}

fn check_weights(dir: &Path) -> Result<(), String> {
    let index = dir.join("model.safetensors.index.json");
    // A dangling index link is an incomplete indexed snapshot, not an unindexed pack.
    if index.symlink_metadata().is_ok() {
        let raw = super::mtp_fetch::read_bounded_file(&index, MAX_WEIGHT_INDEX_BYTES).map_err(|e| {
            match e.raw_os_error() {
                Some(libc::EFBIG) => "weight index exceeds 64 MiB limit",
                Some(libc::EISDIR | libc::EINVAL) => "invalid weight index size or type",
                _ => "unreadable weight index",
            }
        })?;
        let text = std::str::from_utf8(&raw).map_err(|_| "invalid weight index")?;
        let doc = pyjson::loads_with_limits(text, LoadOptions::default(), WEIGHT_INDEX_JSON_LIMITS)
            .map_err(|_| "invalid weight index")?;
        let map = doc
            .get("weight_map")
            .and_then(Value::as_dict)
            .filter(|m| !m.is_empty())
            .ok_or("missing or empty weight_map")?;
        let mut seen = std::collections::HashSet::new();
        for shard in map.values() {
            let name = shard.as_str().ok_or("invalid weight shard name")?;
            if !seen.insert(name) {
                continue;
            }
            if safe_rel_path(name).is_err() || !name.ends_with(".safetensors") {
                return Err("invalid weight shard path".into());
            }
            if !nonempty(&dir.join(name)) {
                return Err(format!("missing or empty weight shard {name:?}"));
            }
        }
        return check_deepseek_engram(dir, Some(map));
    }

    // A sidecar can arrive before the model or survive an interrupted pull. Numbered model
    // shards require model.safetensors.index.json so the native loader can map every tensor.
    let entries = fs::read_dir(dir).map_err(|_| "cannot read the weight directory")?;
    let mut standalone = false;
    for entry in entries {
        let path = entry.map_err(|_| "cannot read the weight inventory")?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(stem) = name.strip_suffix(".safetensors") else { continue };
        if matches!(stem, "vision_k6" | "mtp" | "mtp4" | "mtp_fc_hidden_bf16" | "adapter_model")
            || super::memory_fit::is_engram_sidecar(name)
        {
            continue;
        }
        if numbered_shard(stem).is_some() {
            return Err("missing model.safetensors.index.json for sharded weights".into());
        }
        if nonempty(&path) {
            standalone = true;
        }
    }
    if standalone {
        check_deepseek_engram(dir, None)
    } else {
        Err("missing .safetensors weights".into())
    }
}

fn numbered_shard(stem: &str) -> Option<(&str, usize, usize)> {
    let (base, total) = stem.rsplit_once("-of-")?;
    let (prefix, number) = base.rsplit_once('-')?;
    Some((prefix, number.parse().ok()?, total.parse().ok()?))
}

pub fn check_snapshot(dir: &Path) -> Result<(), String> {
    if super::nemochonk::is_nano(dir) {
        return super::nemochonk::check_snapshot(dir);
    }
    if super::nemochonk::is_flash(dir) {
        return super::nemochonk::flash::check_snapshot(dir);
    }
    let mut problems = Vec::new();
    if !nonempty(&dir.join("config.json")) && !nonempty(&dir.join("config.k8.json")) {
        problems.push("missing model config".into());
    }
    if let Err(problem) = check_weights(dir) {
        problems.push(problem);
    }
    let caps = super::family::detect_family(dir).caps();
    if caps.id.startup_policy().setup == super::family::StartupSetup::Dfly {
        if let Err(problem) = super::formats::hy4flash_engram(dir, None) {
            problems.push(problem);
        }
    }
    let valid_rel_nonempty = |path: PathBuf| {
        path.strip_prefix(dir).is_ok_and(|p| p.components().all(|c| matches!(c, std::path::Component::Normal(_))))
            && nonempty(&path)
    };
    let tiktoken = caps
        .accepts_tiktoken_vocab
        .then(|| crucible_chat::tokenizer::find_tiktoken_vocab(dir))
        .flatten();
    let tokenizer_path = tiktoken.or_else(|| {
        if caps.accepts_compat_tokenizer_json {
            crucible_chat::tokenizer::find_tokenizer_json(dir)
        } else {
            Some(dir.join("tokenizer.json"))
        }
    });
    let tokenizer = tokenizer_path.is_some_and(valid_rel_nonempty);
    if !tokenizer {
        problems.push(
            match (caps.accepts_compat_tokenizer_json, caps.accepts_tiktoken_vocab) {
                (true, true) => {
                    "missing tokenizer.json, tokenizer-compat/tokenizer.json, tiktoken.model or a .tiktoken vocabulary"
                }
                (true, false) => "missing tokenizer.json or tokenizer-compat/tokenizer.json",
                (false, true) => "missing tokenizer.json, tiktoken.model or a .tiktoken vocabulary",
                (false, false) => "missing tokenizer.json",
            }
            .into(),
        );
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems.join("; "))
    }
}

/// Check the asset inventory without reading the weight data.
pub fn snapshot_complete(snapshot_dir: &Path) -> bool {
    check_snapshot(snapshot_dir).is_ok()
}

fn resolve_cached_commit(model_dir: &Path, spec: &RepoSpec) -> Result<Option<(String, bool)>, String> {
    if is_commit_sha(&spec.revision) {
        return Ok(Some((spec.revision.clone(), false)));
    }
    let refs_dir = model_dir.join("refs");
    if fs::symlink_metadata(&refs_dir).is_err() {
        return Ok(None);
    }
    verify_owned_dir(&refs_dir)?;
    let mut cur = refs_dir.clone();
    let parts: Vec<&str> = spec.revision.split('/').collect();
    for seg in &parts[..parts.len().saturating_sub(1)] {
        cur.push(seg);
        if fs::symlink_metadata(&cur).is_err() {
            return Ok(None);
        }
        verify_owned_dir(&cur)?;
    }
    if let Some(c) = read_ref_file(&refs_dir.join(&spec.revision))? {
        return Ok(Some((c, false)));
    }
    Ok(read_ref_file(&refs_dir.join(format!("{}.pending", spec.revision)))?.map(|c| (c, true)))
}

fn snapshot_path_checked(spec: &RepoSpec, cache_dir: &Path) -> Result<Option<PathBuf>, String> {
    if cache_dir.as_os_str().is_empty() || !cache_dir.is_absolute() {
        return Err(MISSING_CACHE_DIR_ERR.into());
    }
    let model_dir = cache_dir.join(spec.cache_folder_name());
    if fs::symlink_metadata(&model_dir).is_err() {
        return Ok(None);
    }
    verify_owned_dir(&model_dir)?;
    let Some((commit, from_pending)) = resolve_cached_commit(&model_dir, spec)? else {
        return Ok(None);
    };
    if !valid_segment(&commit) {
        return Ok(None);
    }
    let snaps_dir = model_dir.join("snapshots");
    if fs::symlink_metadata(&snaps_dir).is_ok() {
        verify_owned_dir(&snaps_dir)?;
    }
    let snap = snaps_dir.join(commit);
    if fs::symlink_metadata(&snap).is_ok() {
        verify_owned_dir(&snap)?;
        if !from_pending || check_snapshot(&snap).is_ok() {
            return Ok(Some(snap));
        }
    }
    Ok(None)
}

fn recover_cached_snapshot(spec: &RepoSpec, cache_dir: &Path) -> Result<Option<PathBuf>, String> {
    let model_dir = cache_dir.join(spec.cache_folder_name());
    if fs::symlink_metadata(&model_dir).is_err() {
        return Ok(None);
    }
    verify_owned_dir(&model_dir)?;
    let Some((pre_commit, _)) = resolve_cached_commit(&model_dir, spec)? else {
        return Ok(None);
    };
    if !valid_segment(&pre_commit) {
        return Ok(None);
    }
    let snaps_dir = model_dir.join("snapshots");
    if fs::symlink_metadata(&snaps_dir).is_err() {
        return Ok(None);
    }
    verify_owned_dir(&snaps_dir)?;
    if !has_dir_candidates(&snaps_dir, &format!(".{pre_commit}.old."), &format!(".{pre_commit}.tmp.")) {
        return Ok(None);
    }
    let _lock = RepoLockGuard::acquire(&model_dir, &spec.repo_id())?;
    let Some((commit, from_pending)) = resolve_cached_commit(&model_dir, spec)? else {
        return Ok(None);
    };
    if !valid_segment(&commit) {
        return Ok(None);
    }
    verify_owned_dir(&snaps_dir)?;
    let snap_dir = snaps_dir.join(&commit);
    stage_swap::recover_or_clean_dir(
        &snaps_dir,
        &snap_dir,
        &format!(".{commit}.old."),
        &format!(".{commit}.tmp."),
        snapshot_complete,
    )?;
    if fs::symlink_metadata(&snap_dir).is_ok() {
        verify_owned_dir(&snap_dir)?;
        if !from_pending || snapshot_complete(&snap_dir) {
            return Ok(Some(snap_dir));
        }
    }
    Ok(None)
}

fn snapshot_path(spec: &RepoSpec, cache_dir: &Path) -> Option<PathBuf> {
    snapshot_path_checked(spec, cache_dir).ok().flatten()
}

/// Look up an already-cached complete snapshot for `spec` inside `cache_dir`.
pub fn cached_snapshot(spec: &RepoSpec, cache_dir: &Path) -> Option<PathBuf> {
    snapshot_path(spec, cache_dir).filter(|snap| snapshot_complete(snap))
}

#[derive(Debug)]
struct RemoteFile {
    path: String,
    size: u64,
    oid: String,
    lfs_sha256: Option<String>,
    git_sha1: Option<String>,
}

fn safe_rel_path(p: &str) -> Result<(), String> {
    if p.is_empty() || p.starts_with('/') || p.contains('\\') || p.chars().any(char::is_control) {
        return Err(format!("unsafe file path: {p:?}"));
    }
    for comp in p.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(format!("unsafe path component: {p:?}"));
        }
    }
    Ok(())
}

fn encode_rel_path(p: &str) -> String {
    p.split('/').map(percent_encode_segment).collect::<Vec<_>>().join("/")
}

fn blob_digest_mismatch(path: &Path, file: &RemoteFile) -> Result<Option<String>, String> {
    if let Some(want) = &file.lfs_sha256 {
        let got = sha256_file(path)?;
        return Ok((got != *want).then(|| format!("SHA-256 mismatch (expected {want}, got {got})")));
    }
    if let Some(want) = &file.git_sha1 {
        let got = git_blob_sha1_file(path, file.size)?;
        return Ok((got != *want).then(|| format!("Git blob SHA-1 mismatch (expected {want}, got {got})")));
    }
    Err(format!("{}: missing expected blob digest", file.path))
}

fn tree_file_size_limit(path: &str) -> u64 {
    let lower = path.to_ascii_lowercase();
    if lower == "external_engram.json" {
        MAX_EXTERNAL_ENGRAM_MANIFEST_BYTES
    } else if lower.ends_with(".index.json") {
        MAX_WEIGHT_INDEX_BYTES
    } else if matches!(lower.as_str(), "tokenizer.json" | "tekken.json")
        || lower.ends_with("/tokenizer.json")
        || lower.ends_with("/tekken.json")
    {
        super::mtp_fetch::MAX_TOKENIZER_JSON_BYTES
    } else if lower.ends_with(".json") {
        MAX_METADATA_JSON_BYTES
    } else if super::memory_fit::is_engram_sidecar(path)
        || path.strip_prefix("external_engram/").is_some_and(valid_external_engram_shard)
    {
        MAX_ENGRAM_FILE_BYTES
    } else {
        MAX_SINGLE_FILE_BYTES
    }
}

fn parse_tree(bytes: &[u8]) -> Result<Vec<RemoteFile>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("HF tree response is not UTF-8: {e}"))?;
    let val = pyjson::loads_with_limits(text, LoadOptions::default(), HF_API_JSON_LIMITS)
        .map_err(|e| format!("invalid HF tree JSON: {e}"))?;
    let Value::List(items) = val else { return Err("HF tree response was not a JSON array".into()) };
    let mut files = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    let mut seen_oids: HashMap<String, (u64, Option<String>)> = HashMap::new();
    for item in items {
        if item.get("type").and_then(Value::as_str) != Some("file") {
            continue;
        }
        let path = item.get("path").and_then(Value::as_str).ok_or("HF tree item missing path")?.to_string();
        safe_rel_path(&path)?;
        if !seen_paths.insert(path.clone()) {
            return Err(format!("duplicate HF tree path: {path}"));
        }
        let size = item
            .get("size")
            .and_then(|v| match v {
                Value::Int(i) if *i >= 0 => Some(*i as u64),
                _ => None,
            })
            .ok_or_else(|| format!("HF tree item {path} missing valid size"))?;
        let limit = tree_file_size_limit(&path);
        if size > limit {
            return Err(format!("HF tree item {path} size {size} exceeds limit {limit}"));
        }
        let (lfs_sha256, git_sha1) = match item.get("lfs").filter(|v| !v.is_null()) {
            Some(lfs) => {
                let lfs_oid = lfs
                    .get("oid")
                    .and_then(Value::as_str)
                    .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .map(str::to_ascii_lowercase)
                    .ok_or_else(|| format!("HF tree item {path} has invalid lfs.oid"))?;
                let lfs_size = lfs
                    .get("size")
                    .and_then(|v| match v {
                        Value::Int(i) if *i >= 0 => Some(*i as u64),
                        _ => None,
                    })
                    .ok_or_else(|| format!("HF tree item {path} missing valid lfs.size"))?;
                if lfs_size != size {
                    return Err(format!("HF tree item {path} lfs.size {lfs_size} != size {size}"));
                }
                (Some(lfs_oid), None)
            }
            None => {
                let sha1 = item
                    .get("oid")
                    .and_then(Value::as_str)
                    .filter(|s| is_commit_sha(s))
                    .map(str::to_ascii_lowercase)
                    .ok_or_else(|| format!("HF tree item {path} missing valid 40-hex git blob oid"))?;
                (None, Some(sha1))
            }
        };
        let oid = lfs_sha256
            .clone()
            .or_else(|| git_sha1.clone())
            .ok_or_else(|| format!("HF tree item {path} missing valid blob oid"))?;
        if !valid_segment(&oid) {
            return Err(format!("unsafe blob oid {oid:?} for {path}"));
        }
        if let Some((prev_size, prev_lfs)) = seen_oids.get(&oid) {
            if *prev_size != size || *prev_lfs != lfs_sha256 {
                return Err(format!("HF tree oid {oid} has conflicting metadata for {path}"));
            }
        } else {
            seen_oids.insert(oid.clone(), (size, lfs_sha256.clone()));
        }
        files.push(RemoteFile { path, size, oid, lfs_sha256, git_sha1 });
    }
    Ok(files)
}

fn resolve_commit_sha(
    agent: &ureq::Agent,
    endpoint: &str,
    spec: &RepoSpec,
    token: Option<&str>,
    opts: &HfOptions,
) -> Result<String, String> {
    if is_commit_sha(&spec.revision) {
        return Ok(spec.revision.clone());
    }
    let rev_enc = percent_encode_segment(&spec.revision);
    let url = format!("{endpoint}/api/models/{}/revision/{rev_enc}", spec.repo_id());
    let raw = get_bytes(agent, &url, MAX_API_BYTES, None, token, opts.allow_insecure_local)?;
    let text = std::str::from_utf8(&raw).map_err(|e| format!("HF revision JSON not UTF-8: {e}"))?;
    let doc = pyjson::loads_with_limits(text, LoadOptions::default(), HF_API_JSON_LIMITS)
        .map_err(|e| format!("invalid HF revision JSON: {e}"))?;
    let sha = doc.get("sha").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if !is_commit_sha(&sha) {
        return Err(format!("HF revision API returned invalid commit sha {sha:?}"));
    }
    Ok(sha)
}

struct PullCtx<'a> {
    agent: &'a ureq::Agent,
    endpoint: &'a str,
    spec: &'a RepoSpec,
    commit: &'a str,
    cache_dir: &'a Path,
    blobs_dir: &'a Path,
    token: Option<&'a str>,
    allow_insecure_local: bool,
    limit_rate_bps: Option<u64>,
    force_space: bool,
    space_reserve_bytes: u64,
    free_space_override: Option<u64>,
}

fn effective_hf_token<'a>(
    endpoint: &str,
    opts_token: Option<&'a str>,
    env_hf_endpoint: Option<&str>,
) -> Option<&'a str> {
    if url_matches_hf_host(endpoint, env_hf_endpoint) { opts_token } else { None }
}

/// Compute `(already_on_disk_bytes, remaining_download_bytes)` before downloading any file,
/// deduplicating shared blob OIDs so repeated references do not double-count required space.
fn estimate_remaining_bytes(files: &[RemoteFile], blobs_dir: &Path, snap_dir: &Path) -> (u64, u64) {
    let mut have = 0u64;
    let mut remaining = 0u64;
    let mut seen_oids: HashSet<&str> = HashSet::new();
    for file in files {
        if !seen_oids.insert(file.oid.as_str()) {
            continue;
        }
        let blob_path = blobs_dir.join(&file.oid);
        match fs::symlink_metadata(&blob_path) {
            Ok(m) => {
                if !m.file_type().is_symlink() && m.file_type().is_file() && m.len() == file.size {
                    have = have.saturating_add(file.size);
                    continue;
                }
            }
            Err(_) => {
                if file.lfs_sha256.is_some() && is_reusable_snapshot_file(snap_dir, &file.path, file.size) {
                    have = have.saturating_add(file.size);
                    continue;
                }
            }
        }
        let tmp = blobs_dir.join(format!("{}.incomplete", file.oid));
        let partial = fs::symlink_metadata(&tmp)
            .ok()
            .filter(|m| !m.file_type().is_symlink() && m.file_type().is_file() && m.len() <= file.size)
            .map(|m| m.len())
            .unwrap_or(0);
        have = have.saturating_add(partial);
        remaining = remaining.saturating_add(file.size.saturating_sub(partial));
    }
    (have, remaining)
}

fn open_fresh_incomplete(tmp: &Path, remove_verified_existing: bool) -> Result<File, String> {
    if remove_verified_existing {
        let _ = fs::remove_file(tmp);
    }
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(tmp)
        .map_err(|e| format!("create {} failed: {e}", tmp.display()))
}

/// Download or reuse one blob. Returns `Ok(true)` if reused from cache, `Ok(false)` if downloaded.
fn download_blob(
    ctx: &PullCtx<'_>,
    file: &RemoteFile,
    snapshot: &Path,
    file_idx: usize,
    progress: &mut DownloadProgress,
    log: &mut dyn FnMut(&str),
) -> Result<bool, String> {
    let blob_path = ctx.blobs_dir.join(&file.oid);
    if let Ok(meta) = fs::symlink_metadata(&blob_path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(format!("refusing symlinked or non-regular blob {}", blob_path.display()));
        }
        if meta.uid() != stage_swap::my_euid() {
            return Err(format!("refusing blob {} owned by another user", blob_path.display()));
        }
        if meta.len() == file.size {
            if blob_digest_mismatch(&blob_path, file)?.is_none() {
                return Ok(true);
            }
            // Corrupt cached blob counted as already present by estimate_remaining_bytes; rewind and check space.
            progress.rewind(file.size);
            if !ctx.force_space {
                check_download_space(ctx.cache_dir, file.size, ctx.space_reserve_bytes, ctx.free_space_override)?;
            }
        }
    }
    // Standard caches use blob links. A copied snapshot can instead contain an unshared owned regular file.
    // Walk via openat/O_NOFOLLOW with uid and nlink == 1 checks; fall back to HTTP on any local reuse failure.
    if let Some(want) = &file.lfs_sha256 {
        if fs::symlink_metadata(&blob_path).is_err() {
            match try_reuse_snapshot_blob(snapshot, &file.path, ctx.blobs_dir, &file.oid, file.size, want) {
                LocalBlobReuse::Reused => return Ok(true),
                LocalBlobReuse::FailedCandidate => {
                    progress.rewind(file.size);
                    if !ctx.force_space {
                        check_download_space(
                            ctx.cache_dir,
                            file.size,
                            ctx.space_reserve_bytes,
                            ctx.free_space_override,
                        )?;
                    }
                }
                LocalBlobReuse::NotCandidate => {}
            }
        }
    }
    let url = format!("{}/{}/resolve/{}/{}", ctx.endpoint, ctx.spec.repo_id(), ctx.commit, encode_rel_path(&file.path));
    // Deterministic `<oid>.incomplete` path so interrupted pulls resume cleanly across runs.
    let tmp = ctx.blobs_dir.join(format!("{}.incomplete", file.oid));
    let (mut existing_len, mut existed) = match fs::symlink_metadata(&tmp) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(format!("refusing symlink or non-regular incomplete file {}", tmp.display()));
            }
            if meta.uid() != stage_swap::my_euid() {
                return Err(format!("refusing incomplete file {} owned by another user", tmp.display()));
            }
            (meta.len(), true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (0, false),
        Err(e) => return Err(format!("stat {} failed: {e}", tmp.display())),
    };
    if existing_len > file.size {
        fs::remove_file(&tmp).map_err(|e| format!("remove oversized {} failed: {e}", tmp.display()))?;
        existing_len = 0;
        existed = false;
    }

    if file.size == 0 {
        if !existed {
            open_fresh_incomplete(&tmp, false)?;
        }
    } else if existing_len < file.size {
        let mut file_done = existing_len;
        let rewound = std::cell::Cell::new(false);
        let res = {
            let mut on_bytes = |delta: u64| {
                if rewound.replace(false) {
                    file_done = 0;
                    progress.rewind(existing_len);
                }
                file_done = file_done.saturating_add(delta);
                progress.on_chunk(file_idx, &file.path, file_done, file.size, delta, log);
            };
            stream_resumable_with(
                ctx.agent,
                &url,
                file.size,
                existing_len,
                ctx.token,
                ctx.allow_insecure_local,
                TransferHooks {
                    limit_rate_bps: ctx.limit_rate_bps,
                    on_content_length: None,
                    on_bytes: Some(&mut on_bytes),
                },
                |status| match status {
                    ResumeStatus::Partial206 => {
                        let f = OpenOptions::new()
                            .append(true)
                            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                            .open(&tmp)
                            .map_err(|e| format!("open {} for resume failed: {e}", tmp.display()))?;
                        let meta = f
                            .metadata()
                            .map_err(|e| format!("stat {} failed: {e}", tmp.display()))?;
                        if !meta.file_type().is_file() || meta.uid() != stage_swap::my_euid() {
                            return Err(format!("refusing untrusted incomplete file {}", tmp.display()));
                        }
                        Ok(f)
                    }
                    ResumeStatus::Full200 => {
                        if existing_len > 0 {
                            rewound.set(true);
                        }
                        open_fresh_incomplete(&tmp, existed)
                    }
                },
            )
        };
        if let Err(err) = res {
            progress.abort_line();
            return Err(err);
        }
    }

    let tmp_meta = fs::symlink_metadata(&tmp).map_err(|e| format!("stat {} failed: {e}", tmp.display()))?;
    if tmp_meta.file_type().is_symlink() || !tmp_meta.file_type().is_file() {
        return Err(format!("refusing symlink or non-regular incomplete file {}", tmp.display()));
    }
    let got_size = tmp_meta.len();
    if got_size > file.size {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: size overflow (got {got_size}, expected {})", file.path, file.size));
    }
    if got_size < file.size {
        // Keep `<oid>.incomplete` on disk so a retry resumes from `got_size`.
        return Err(format!("{}: incomplete download ({got_size} of {} bytes); re-run to resume", file.path, file.size));
    }
    if let Some(mismatch) = blob_digest_mismatch(&tmp, file)? {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {mismatch}", file.path));
    }
    sync_owned_file(&tmp)?;
    fs::rename(&tmp, &blob_path).map_err(|e| format!("rename {} failed: {e}", blob_path.display()))?;
    sync_dir(ctx.blobs_dir);
    Ok(false)
}

fn link_snapshot_file(blob_path: &Path, snap_file: &Path, rel_path: &str) -> Result<(), String> {
    if let Some(parent) = snap_file.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {} failed: {e}", parent.display()))?;
    }
    if snap_file.exists() || snap_file.symlink_metadata().is_ok() {
        let _ = fs::remove_file(snap_file);
    }
    let depth = rel_path.matches('/').count() + 2;
    let mut target = PathBuf::new();
    for _ in 0..depth {
        target.push("..");
    }
    target.push("blobs");
    target.push(blob_path.file_name().ok_or("blob missing filename")?);
    std::os::unix::fs::symlink(&target, snap_file)
        .map_err(|e| format!("symlink {} -> {} failed: {e}", snap_file.display(), target.display()))
}

fn stage_and_activate_snapshot(
    spec: &RepoSpec,
    commit: &str,
    files: &[RemoteFile],
    blobs_dir: &Path,
    snaps_dir: &Path,
    snap_dir: &Path,
) -> Result<(), String> {
    let snap_stage = snaps_dir.join(format!(".{commit}.tmp.{}", stage_swap::random_hex_suffix()?));
    let snap_old = snaps_dir.join(format!(".{commit}.old.{}", stage_swap::random_hex_suffix()?));
    DirBuilder::new()
        .mode(0o700)
        .create(&snap_stage)
        .map_err(|e| format!("mkdir {} failed: {e}", snap_stage.display()))?;
    let stage_res = (|| -> Result<(), String> {
        let engram_shards = files
            .iter()
            .find(|f| f.path == "external_engram.json")
            .map(|f| {
                collect_external_engram_shards(
                    &blobs_dir.join(&f.oid),
                    MAX_EXTERNAL_ENGRAM_MANIFEST_BYTES,
                    valid_external_engram_shard,
                )
            })
            .unwrap_or_default();
        for file in files {
            let blob_path = blobs_dir.join(&file.oid);
            let snap_file = snap_stage.join(&file.path);
            let needs_regular = file.path == "external_engram.json"
                || file.path.strip_prefix("external_engram/").is_some_and(valid_external_engram_shard)
                || engram_shards.contains(file.path.as_str());
            if needs_regular {
                materialize_blob_file(&blob_path, &snap_file)?;
            } else {
                link_snapshot_file(&blob_path, &snap_file, &file.path)?;
            }
        }
        check_snapshot(&snap_stage)
            .map_err(|problem| format!("incomplete snapshot {}@{commit}: {problem}", spec.repo_id()))?;
        stage_swap::activate_snapshot_atomic(&snap_stage, snap_dir, &snap_old, snapshot_complete)
    })();
    if stage_res.is_err() {
        let _ = fs::remove_dir_all(&snap_stage);
    }
    stage_res
}

/// Resolve `spec` from the local Hugging Face cache or download it into `opts.cache_dir` (standard HF hub layout).
pub fn resolve_or_pull(spec: &RepoSpec, opts: &HfOptions, log: &mut dyn FnMut(&str)) -> Result<PathBuf, String> {
    if opts.cache_dir.as_os_str().is_empty() || !opts.cache_dir.is_absolute() {
        return Err(MISSING_CACHE_DIR_ERR.into());
    }
    let mut existing = match snapshot_path_checked(spec, &opts.cache_dir)? {
        Some(p) => Some(p),
        None => recover_cached_snapshot(spec, &opts.cache_dir)?,
    };
    // Activation can complete while the previous live snapshot is missing or needs repair.
    if !opts.offline && !is_commit_sha(&spec.revision) {
        let model = opts.cache_dir.join(spec.cache_folder_name());
        let validate = |commit: &str| {
            let snaps = model.join("snapshots");
            let snap = snaps.join(commit);
            (valid_segment(commit)
                && verify_owned_dir(&snaps).is_ok()
                && verify_owned_dir(&snap).is_ok()
                && check_snapshot(&snap).is_ok())
            .then_some(snap)
        };
        existing = best_effort_promote_pending_ref(&model, &spec.repo_id(), &spec.revision, validate).or(existing);
    }
    if let Some(existing) = existing {
        match check_snapshot(&existing) {
            Ok(()) => {
                log(&format!("crucible: using cached HF snapshot {} -> {}", spec.repo_id(), existing.display()));
                return Ok(existing);
            }
            Err(problem) if opts.offline => {
                return Err(format!(
                    "incomplete snapshot {}@{}: {problem}. Run crucible pull without --offline.",
                    spec.repo_id(),
                    spec.revision
                ))
            }
            Err(problem) => log(&format!("crucible: repairing {}: {problem}", spec.repo_id())),
        }
    }
    if opts.offline {
        return Err(format!(
            "model {}@{} is not in the local Hugging Face cache ({}) and --offline is set.",
            spec.repo_id(),
            spec.revision,
            opts.cache_dir.display()
        ));
    }
    let endpoint = opts.endpoint.trim_end_matches('/');
    http_fetch::validate_url(endpoint, opts.allow_insecure_local)?;
    let meta_agent = build_metadata_agent(opts.allow_insecure_local);
    let dl_agent = build_agent(opts.allow_insecure_local);
    let hf_endpoint = std::env::var("HF_ENDPOINT").ok();
    let token = effective_hf_token(endpoint, opts.token.as_deref(), hf_endpoint.as_deref());

    let commit = resolve_commit_sha(&meta_agent, endpoint, spec, token, opts)?;
    let tree_url = format!("{endpoint}/api/models/{}/tree/{commit}?recursive=1", spec.repo_id());
    let tree_bytes = get_bytes(&meta_agent, &tree_url, MAX_API_BYTES, None, token, opts.allow_insecure_local)?;
    let files = parse_tree(&tree_bytes)?;
    if files.is_empty() {
        return Err(format!("HF repository {}@{} has no downloadable files", spec.repo_id(), spec.revision));
    }
    let model_dir = opts.cache_dir.join(spec.cache_folder_name());
    let blobs_dir = model_dir.join("blobs");
    let snaps_dir = model_dir.join("snapshots");
    let snap_dir = snaps_dir.join(&commit);
    let refs_dir = model_dir.join("refs");

    // Pre-download statvfs free-space guard (fail closed before writing to disk).
    let (already_have, remaining_bytes) = estimate_remaining_bytes(&files, &blobs_dir, &snap_dir);
    // Multiple snapshot paths can share one blob. Count its bytes once, just as the transfer does.
    let total_bytes = already_have.saturating_add(remaining_bytes);
    if !opts.force_space && remaining_bytes > 0 {
        check_download_space(
            &opts.cache_dir,
            remaining_bytes,
            opts.space_reserve_bytes,
            opts.free_space_override,
        )?;
    }

    log(&format!(
        "crucible: pulling {}@{} ({} files, {:.2} GB total, {:.2} GB remaining) -> {}",
        spec.repo_id(),
        &commit[..12],
        files.len(),
        total_bytes as f64 / 1e9,
        remaining_bytes as f64 / 1e9,
        opts.cache_dir.display()
    ));

    ensure_owned_dir(&model_dir)?;
    let _repo_lock = RepoLockGuard::acquire(&model_dir, &spec.repo_id())?;
    ensure_owned_dir(&blobs_dir)?;
    ensure_owned_dir(&snaps_dir)?;
    ensure_owned_dir(&refs_dir)?;
    stage_swap::recover_or_clean_dir(
        &snaps_dir,
        &snap_dir,
        &format!(".{commit}.old."),
        &format!(".{commit}.tmp."),
        snapshot_complete,
    )?;
    if fs::symlink_metadata(&snap_dir).is_ok() {
        verify_owned_dir(&snap_dir)?;
    }

    // Download and verify ALL blobs before exposing snapshots/<commit> (prevents partial commit-SHA snapshots).
    let ctx = PullCtx {
        agent: &dl_agent,
        endpoint,
        spec,
        commit: &commit,
        cache_dir: &opts.cache_dir,
        blobs_dir: &blobs_dir,
        token,
        allow_insecure_local: opts.allow_insecure_local,
        limit_rate_bps: opts.limit_rate_bps,
        force_space: opts.force_space,
        space_reserve_bytes: opts.space_reserve_bytes,
        free_space_override: opts.free_space_override,
    };
    let mut progress = DownloadProgress::new(files.len(), total_bytes, already_have, opts.progress_tty_override);
    for (idx, file) in files.iter().enumerate() {
        let skipped = download_blob(&ctx, file, &snap_dir, idx + 1, &mut progress, log)?;
        progress.finish_file(idx + 1, &file.path, file.size, skipped, log);
    }

    let pending_rev = (!is_commit_sha(&spec.revision)).then(|| format!("{}.pending", spec.revision));
    if let Some(ref pend) = pending_rev {
        verify_ref_target(&refs_dir.join(&spec.revision))?;
        write_ref_atomic(&refs_dir, pend, &commit)?;
    }
    if let Err(err) = stage_and_activate_snapshot(spec, &commit, &files, &blobs_dir, &snaps_dir, &snap_dir) {
        if let Some(ref pend) = pending_rev {
            let _ = fs::remove_file(refs_dir.join(pend));
        }
        return Err(err);
    }
    if pending_rev.is_some() {
        promote_pending_ref(&refs_dir, &spec.revision)?;
    }
    Ok(snap_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::http_fetch::hex_digest;
    use proptest::prelude::*;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;

    #[test]
    fn regression_lfs_hex_case_matches_local_digest_and_cache_name() {
        let digest = hex_digest(&Sha256::digest(b"weights"));
        let upper = digest.to_ascii_uppercase();
        let tree = format!(r#"[{{"type":"file","path":"weights","size":7,"lfs":{{"oid":"{upper}","size":7}}}}]"#);
        let file = parse_tree(tree.as_bytes()).unwrap().pop().unwrap();
        assert_eq!(file.lfs_sha256.as_deref(), Some(digest.as_str()));
        assert_eq!(file.oid, digest);
    }

    #[test]
    fn regression_progress_counts_shared_blobs_once() {
        // A cache hit would leave the mock server waiting for requests that never arrive.
        let cache_dir = std::env::temp_dir().join(format!("crucible-hf-shared-{}", std::process::id()));
        fs::create_dir(&cache_dir).unwrap();
        let commit = "b".repeat(40);
        let spec = parse_repo_spec_unconditional(&format!("org/shared@{commit}")).unwrap();
        let json_oid = test_git_oid_bytes(b"{}");
        let weights_oid = test_git_oid_bytes(&[1]);
        let tree = format!(
            r#"[
            {{"type":"file","path":"config.json","size":2,"oid":"{json_oid}"}},
            {{"type":"file","path":"tokenizer.json","size":2,"oid":"{json_oid}"}},
            {{"type":"file","path":"model.safetensors","size":1,"oid":"{weights_oid}"}}
        ]"#
        );
        let routes = HashMap::from([
            (format!("/api/models/org/shared/tree/{commit}?recursive=1"), tree.into_bytes()),
            (format!("/org/shared/resolve/{commit}/config.json"), b"{}".to_vec()),
            (format!("/org/shared/resolve/{commit}/model.safetensors"), vec![1]),
        ]);
        let (endpoint, server) = spawn_mock_hf(routes, 3, true);
        let opts = HfOptions {
            endpoint,
            cache_dir,
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let mut logs = Vec::new();
        let snapshot = resolve_or_pull(&spec, &opts, &mut |s| logs.push(s.to_owned())).unwrap();
        server.join().unwrap();
        assert_eq!(fs::read(snapshot.join("tokenizer.json")).unwrap(), b"{}");
        fs::remove_dir_all(&opts.cache_dir).unwrap();
        assert!(logs.last().unwrap().ends_with("total 100.0%"), "{logs:?}");
    }

    proptest! {
        #[test]
        fn prop_repo_revision_round_trip(
            org in "[A-Za-z0-9_]{1,16}", repo in "[A-Za-z0-9_-]{1,16}", pr in any::<u32>(),
        ) {
            let id = format!("{org}/{repo}");
            let revision = format!("refs/pr/{pr}");
            let spec = parse_repo_spec_unconditional(&format!("{id}@{revision}")).unwrap();
            prop_assert_eq!(spec.repo_id(), id.as_str());
            prop_assert_eq!(spec.revision, revision);
            prop_assert_eq!(parse_repo_spec_unconditional(&id).unwrap().revision, "main");
        }

        #[test]
        fn prop_tree_file_size_bounds(size in prop_oneof![-8i64..8, (1i64 << 36) - 8..(1i64 << 36) + 8]) {
            let oid = "0".repeat(40);
            let json = format!(r#"[{{"type":"file","path":"model.safetensors","size":{size},"oid":"{oid}"}}]"#);
            prop_assert_eq!(parse_tree(json.as_bytes()).is_ok(), (0..=(1i64 << 36)).contains(&size));
        }

        #[test]
        fn prop_progress_retries_separate_received_and_retained_bytes(
            initial in 0..=1000u64, changes in prop::collection::vec(-1000i32..1000, 1..25)
        ) {
            let mut progress = DownloadProgress::new(1, 1000, initial, Some(false));
            let mut retained = initial as i32;
            let mut received = 0;
            for delta in changes {
                retained = (retained + delta).clamp(0, 1000);
                if delta < 0 {
                    progress.rewind((-delta) as u64);
                } else {
                    received += delta as u64;
                    progress.on_chunk(1, "model", retained as u64, 1000, delta as u64, &mut |_| {});
                }
                prop_assert_eq!(progress.overall_done, retained as u64);
                prop_assert_eq!(progress.session_bytes, received);
            }
        }
    }

    #[test]
    fn parse_repo_spec_distinguishes_hf_ids_from_local_paths() {
        assert_eq!(
            parse_repo_spec("Qwen/Qwen4-35B-A3B-FP8"),
            Some(RepoSpec { org: "Qwen".into(), repo: "Qwen4-35B-A3B-FP8".into(), revision: "main".into() })
        );
        assert_eq!(
            parse_repo_spec("turboderp/Qwen3.8-Flash-Next-exl3@3.05bpw_h5_ng5"),
            Some(RepoSpec {
                org: "turboderp".into(),
                repo: "Qwen3.8-Flash-Next-exl3".into(),
                revision: "3.05bpw_h5_ng5".into()
            })
        );
        assert!(parse_repo_spec("org/repo@refs/pr/1").is_some());
        assert_eq!(parse_repo_spec("org/repo@."), None);
        assert_eq!(parse_repo_spec("org/repo@a//b"), None);
        assert_eq!(parse_repo_spec("/tmp/local-model"), None);
        assert_eq!(parse_repo_spec("./local/model"), None);
        assert_eq!(parse_repo_spec("../local/model"), None);
        assert_eq!(parse_repo_spec("~/models/q4"), None);
        assert_eq!(parse_repo_spec("only-one-part"), None);
        assert_eq!(parse_repo_spec("a/b/c"), None);
    }

    #[test]
    fn engram_pull_accepts_published_sizes_only_for_sidecars() {
        let oid = "0".repeat(40);
        let tree = |name: &str, size: u64| {
            parse_tree(format!(r#"[{{"type":"file","path":"{name}","size":{size},"oid":"{oid}"}}]"#).as_bytes())
        };
        for (name, size) in [
            ("ngram_embedding.safetensors", 202_758_032_904),
            ("engram-00001-of-00002.safetensors", 101_535_150_936),
            ("engram-00002-of-00002.safetensors", 101_537_926_640),
            ("ngram_embedding-00002-of-00002.safetensors", 101_537_926_640),
            ("external_engram/model-00047-of-00048.safetensors", 101_535_150_936),
            ("external_engram/engram-00002-of-00002.safetensors", 101_537_926_640),
        ] {
            let files = tree(name, size).unwrap();
            assert_eq!(files[0].path, name);
            assert_eq!(files[0].size, size);
            assert!(tree(name, 257 << 30).is_err());
        }
        for name in [
            "model.safetensors",
            "engram-.safetensors",
            "engram-1.json",
            "external_engram/nested/a.safetensors",
            "external_engram/manifest.json",
        ] {
            assert!(tree(name, (64 << 30) + 1).is_err());
        }
    }

    fn spawn_mock_hf(
        routes: HashMap<String, Vec<u8>>,
        max_reqs: usize,
        honors_range: bool,
    ) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let routes = Arc::new(routes);
        let handle = std::thread::spawn(move || {
            for _ in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    break;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range: Option<(usize, usize)> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        if let Some((a, b)) = v.trim().split_once('-') {
                            if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>()) {
                                range = Some((s, e));
                            }
                        }
                    }
                }
                if let Some(body) = routes.get(&path) {
                    if let (true, Some((s, e))) = (honors_range, range) {
                        let end = e.min(body.len() - 1);
                        let slice = &body[s..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len(),
                            slice.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(slice);
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(body);
                    }
                } else {
                    let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    #[test]
    fn offline_inventory_requires_weights_and_family_tokenizer() {
        let spec = parse_repo_spec(&format!("org/model@{}", "b".repeat(40))).unwrap();
        let dir = std::env::temp_dir().join(format!("crucible-hf-inventory-{}", std::process::id()));
        let snap = dir.join(spec.cache_folder_name()).join("snapshots").join(&spec.revision);
        fs::create_dir_all(&snap).unwrap();
        let opts = HfOptions { offline: true, cache_dir: dir.clone(), ..Default::default() };
        let offline = || resolve_or_pull(&spec, &opts, &mut |_| {});
        let cfg = r#"{"model_type":"qwen4_moe","hidden_size":2048}"#;
        fs::write(snap.join("config.json"), format!("{cfg:3831}")).unwrap();
        let err = offline().unwrap_err();
        assert!(
            err.contains("weight") && err.contains("tokenizer") && err.contains("tiktoken.model") && err.contains("--offline"),
            "{err}"
        );
        // tiktoken.model alone satisfies Qwen4 tokenizer inventory, but not non-Qwen4 families.
        fs::write(snap.join("pack.safetensors"), b"weights").unwrap();
        fs::write(snap.join("tiktoken.model"), b"vocab").unwrap();
        assert_eq!(offline().unwrap(), snap);
        fs::write(snap.join("config.json"), br#"{"model_type":"glm5_next"}"#).unwrap();
        assert!(offline().is_err());
        fs::remove_file(snap.join("tiktoken.model")).unwrap();
        fs::remove_file(snap.join("pack.safetensors")).unwrap();
        fs::write(snap.join("config.json"), format!("{cfg:3831}")).unwrap();
        fs::write(snap.join("vocab.tiktoken"), b"vocab").unwrap();
        fs::write(snap.join("ngram_embedding.safetensors"), b"sidecar").unwrap();
        fs::write(snap.join("ngram_embedding-00001-of-00002.safetensors"), b"sidecar1").unwrap();
        fs::write(snap.join("ngram_embedding-00002-of-00002.safetensors"), b"sidecar2").unwrap();
        fs::write(snap.join("engram-00001-of-00002.safetensors"), b"part1").unwrap();
        fs::write(snap.join("engram-00002-of-00002.safetensors"), b"part2").unwrap();
        fs::write(snap.join("vision_k6.safetensors"), b"tower").unwrap();
        fs::write(snap.join("pack.safetensors"), b"").unwrap();
        assert!(offline().is_err());
        let first = snap.join("model-00001-of-00002.safetensors");
        fs::write(&first, b"part one").unwrap();
        assert!(offline().is_err());
        fs::rename(first, snap.join("pack.safetensors")).unwrap();
        assert_eq!(offline().unwrap(), snap);
        let index = snap.join("model.safetensors.index.json");
        for bad in ["{", "{}", r#"{"weight_map":{}}"#, r#"{"weight_map":{"x":"../pack.safetensors"}}"#] {
            fs::write(&index, bad).unwrap();
            assert!(offline().is_err(), "{bad}");
        }
        fs::write(&index, r#"{"weight_map":{"x":"pack.safetensors","y":"more.safetensors"}}"#).unwrap();
        assert!(offline().unwrap_err().contains("more.safetensors"));
        fs::write(snap.join("more.safetensors"), b"more").unwrap();
        assert_eq!(offline().unwrap(), snap);
        fs::write(snap.join("config.json"), br#"{"model_type":"glm5_next"}"#).unwrap();
        assert!(offline().is_err());
        fs::write(snap.join("tokenizer.json"), b"{}").unwrap();
        assert_eq!(offline().unwrap(), snap);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resolve_or_pull_downloads_resumes_verifies_lfs_and_reuses_cache_offline() {
        let dir = std::env::temp_dir().join(format!("crucible-hf-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let commit = "a".repeat(40);
        let cfg = br#"{"model_type":"qwen4_moe","hidden_size":2048}"#.to_vec();
        let weight = b"FAKE_SAFETENSORS_BYTES_RESUMED_END".to_vec();
        let weight_sha = hex_digest(&Sha256::digest(&weight));
        let index = br#"{"weight_map":{"w":"model.safetensors","layers.1.engram.embed.weight":"engram-1-of-2.safetensors","layers.14.engram.embed.weight":"engram-2-of-2.safetensors"}}"#.to_vec();
        let cfg_oid = test_git_oid_bytes(&cfg);
        let empty_oid = test_git_oid_bytes(b"");
        let part1_oid = test_git_oid_bytes(&[1]);
        let part2_oid = test_git_oid_bytes(&[2]);
        let tok_oid = test_git_oid_bytes(b"{}");
        let idx_oid = test_git_oid_bytes(&index);
        let git_ptr_oid = test_git_oid_bytes(b"gitoid");

        let tree_json = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":".gitkeep","size":0,"oid":"{empty_oid}"}},
              {{"type":"file","path":"engram-1-of-2.safetensors","size":1,"oid":"{part1_oid}"}},
              {{"type":"file","path":"engram-2-of-2.safetensors","size":1,"oid":"{part2_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":2,"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors.index.json","size":{},"oid":"{idx_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{git_ptr_oid}","lfs":{{"oid":"{weight_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            index.len(),
            weight.len(),
            weight.len()
        );

        let mut routes = HashMap::new();
        routes.insert("/api/models/org/demo/revision/refs%2Fpr%2F1".into(), format!(r#"{{"sha":"{commit}"}}"#).into_bytes());
        routes.insert(format!("/api/models/org/demo/tree/{commit}?recursive=1"), tree_json.into_bytes());
        routes.insert(format!("/org/demo/resolve/{commit}/config.json"), cfg.clone());
        for i in 1..=2 {
            routes.insert(format!("/org/demo/resolve/{commit}/engram-{i}-of-2.safetensors"), vec![i]);
        }
        routes.insert(format!("/org/demo/resolve/{commit}/tokenizer.json"), b"{}".to_vec());
        routes.insert(format!("/org/demo/resolve/{commit}/model.safetensors.index.json"), index.clone());
        routes.insert(format!("/org/demo/resolve/{commit}/model.safetensors"), weight.clone());

        let spec = parse_repo_spec("org/demo@refs/pr/1").unwrap();

        // Pre-seed a partial `<oid>.incomplete` to verify cross-run HTTP 206 resume with Content-Range verification.
        let blobs_dir = dir.join(spec.cache_folder_name()).join("blobs");
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::write(blobs_dir.join(format!("{weight_sha}.incomplete")), &weight[..10]).unwrap();

        let mut logs = Vec::new();
        let offline_opts = HfOptions {
            endpoint: "https://huggingface.co".into(),
            cache_dir: dir.clone(),
            offline: true,
            allow_insecure_local: false,
            token: None,
            free_space_override: Some(100u64 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err = resolve_or_pull(&spec, &offline_opts, &mut |s| logs.push(s.to_string())).unwrap_err();
        assert!(err.contains("--offline"), "err={err}");

        // Online pull resumes the weight blob via HTTP 206, populates snapshots/<commit>/, and writes refs/refs/pr/1.
        let (endpoint, handle) = spawn_mock_hf(routes.clone(), 8, true);
        let opts = HfOptions {
            endpoint,
            cache_dir: dir.clone(),
            offline: false,
            allow_insecure_local: true,
            token: None,
            free_space_override: Some(100u64 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let snap = resolve_or_pull(&spec, &opts, &mut |s| logs.push(s.to_string())).unwrap();
        let _ = handle.join();
        assert!(snap.ends_with(format!("snapshots/{commit}")));
        assert_eq!(fs::read(snap.join("config.json")).unwrap(), cfg);
        for i in 1..=2 {
            assert_eq!(fs::read(snap.join(format!("engram-{i}-of-2.safetensors"))).unwrap(), [i]);
        }
        assert_eq!(fs::read(snap.join(".gitkeep")).unwrap(), b"");
        assert_eq!(fs::read(snap.join("model.safetensors")).unwrap(), weight);

        // Subsequent offline call resolves directly from the cache with zero network access.
        let snap2 = resolve_or_pull(&spec, &offline_opts, &mut |s| logs.push(s.to_string())).unwrap();
        assert_eq!(snap2, snap);

        // A lost tokenizer must not trigger another GET for a complete LFS shard.
        fs::remove_file(blobs_dir.join(&tok_oid)).unwrap();
        assert!(resolve_or_pull(&spec, &offline_opts, &mut |_| {}).is_err());
        routes.remove(&format!("/org/demo/resolve/{commit}/model.safetensors"));
        let (endpoint, repair) = spawn_mock_hf(routes.clone(), 3, true);
        let repaired = resolve_or_pull(&spec, &HfOptions { endpoint, ..opts }, &mut |_| {}).unwrap();
        repair.join().unwrap();
        assert_eq!(fs::read(repaired.join("model.safetensors")).unwrap(), weight);
        assert!(snapshot_complete(&repaired));

        // Some caches hold a regular snapshot file instead of a symlink to blobs/<sha>.
        fs::remove_file(blobs_dir.join(&tok_oid)).unwrap();
        fs::remove_file(repaired.join("model.safetensors")).unwrap();
        fs::rename(blobs_dir.join(&weight_sha), repaired.join("model.safetensors")).unwrap();
        let (endpoint, repair) = spawn_mock_hf(routes, 3, true);
        let opts = HfOptions { endpoint, offline: false, allow_insecure_local: true, ..offline_opts };
        let snap = resolve_or_pull(&spec, &opts, &mut |_| {}).unwrap();
        repair.join().unwrap();
        assert_eq!(fs::read(snap.join("model.safetensors")).unwrap(), weight);

        // snapshot_complete rejects leading '/' shard paths in index.json.
        let bad = dir.join("bad-snap");
        fs::create_dir_all(&bad).unwrap();
        fs::write(bad.join("config.json"), b"{}").unwrap();
        fs::write(bad.join("model.safetensors.index.json"), r#"{"weight_map":{"w":"/etc/passwd"}}"#).unwrap();
        assert!(!snapshot_complete(&bad));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn numbered_shards_require_weight_index_and_complete_indexed_shards() {
        let dir = std::env::temp_dir().join(format!("crucible-hf-sharded-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();

        // Numbered shards without model.safetensors.index.json must fail even when all ordinals exist.
        fs::write(dir.join("model-00001-of-00002.safetensors"), b"s1").unwrap();
        fs::write(dir.join("model-00002-of-00002.safetensors"), b"s2").unwrap();
        let err = check_snapshot(&dir).unwrap_err();
        assert!(err.contains("model.safetensors.index.json"), "unexpected err={err}");
        assert!(!snapshot_complete(&dir));

        // Even with a standalone file present, stray numbered shards without an index fail closed.
        fs::write(dir.join("model.safetensors"), b"solo").unwrap();
        assert!(!snapshot_complete(&dir));
        fs::remove_file(dir.join("model.safetensors")).unwrap();

        // Adding a complete index makes the sharded snapshot valid.
        let idx = r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;
        fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
        assert!(snapshot_complete(&dir));

        // Removing one indexed shard must mark the snapshot incomplete.
        fs::remove_file(dir.join("model-00002-of-00002.safetensors")).unwrap();
        let err = check_snapshot(&dir).unwrap_err();
        assert!(err.contains("model-00002-of-00002.safetensors"), "unexpected err={err}");
        assert!(!snapshot_complete(&dir));

        // Single-shard numbered pack (00001-of-00001) without an index also fails closed.
        let solo = dir.join("solo-numbered");
        fs::create_dir_all(&solo).unwrap();
        fs::write(solo.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(solo.join("tokenizer.json"), b"{}").unwrap();
        fs::write(solo.join("model-00001-of-00001.safetensors"), b"only").unwrap();
        assert!(!snapshot_complete(&solo));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v41_snapshot_requires_1017_sidecar_or_1214_split_engram_shards() {
        let dir = std::env::temp_dir().join(format!("crucible-hf-dsv41-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // 1. 1017 unindexed sidecar layout: index maps model weights only, Engram lives in ngram_embedding.safetensors.
        let snap_1017 = dir.join("1017");
        fs::create_dir_all(&snap_1017).unwrap();
        fs::write(snap_1017.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(snap_1017.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap_1017.join("model-00001-of-00001.safetensors"), b"weights").unwrap();
        fs::write(
            snap_1017.join("model.safetensors.index.json"),
            r#"{"weight_map":{"embed.weight":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        let err = check_snapshot(&snap_1017).unwrap_err();
        assert!(err.contains("ngram_embedding.safetensors"), "unexpected err={err}");
        assert!(!snapshot_complete(&snap_1017));

        // Empty sidecar still fails.
        fs::write(snap_1017.join("ngram_embedding.safetensors"), b"").unwrap();
        assert!(!snapshot_complete(&snap_1017));

        // Non-empty sidecar completes the 1017 snapshot.
        fs::write(snap_1017.join("ngram_embedding.safetensors"), b"engram-table").unwrap();
        assert!(snapshot_complete(&snap_1017));

        // 2. 1214 split layout: index maps layers.{1,14}.engram.embed.{weight,scale} to engram-0000{1,2}-of-00002.safetensors.
        let snap_1214 = dir.join("1214");
        fs::create_dir_all(&snap_1214).unwrap();
        fs::write(snap_1214.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(snap_1214.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap_1214.join("model-00001-of-00001.safetensors"), b"weights").unwrap();
        fs::write(snap_1214.join("engram-00001-of-00002.safetensors"), b"eng1").unwrap();
        let full_1214_index = r#"{"weight_map":{
            "embed.weight":"model-00001-of-00001.safetensors",
            "layers.1.engram.embed.weight":"engram-00001-of-00002.safetensors",
            "layers.1.engram.embed.scale":"engram-00001-of-00002.safetensors",
            "layers.14.engram.embed.weight":"engram-00002-of-00002.safetensors",
            "layers.14.engram.embed.scale":"engram-00002-of-00002.safetensors"
        }}"#;
        fs::write(snap_1214.join("model.safetensors.index.json"), full_1214_index).unwrap();
        // Missing engram-00002-of-00002.safetensors must fail.
        let err = check_snapshot(&snap_1214).unwrap_err();
        assert!(err.contains("engram-00002-of-00002.safetensors"), "unexpected err={err}");
        assert!(!snapshot_complete(&snap_1214));

        // Adding engram-00002 completes 1214 without needing ngram_embedding.safetensors.
        fs::write(snap_1214.join("engram-00002-of-00002.safetensors"), b"eng2").unwrap();
        assert!(snapshot_complete(&snap_1214));

        // Partial indexed split (layer 14 missing from weight_map) must fail even if stale 1017 sidecar exists.
        fs::write(snap_1214.join("ngram_embedding.safetensors"), b"stale").unwrap();
        fs::write(
            snap_1214.join("model.safetensors.index.json"),
            r#"{"weight_map":{
                "embed.weight":"model-00001-of-00001.safetensors",
                "layers.1.engram.embed.weight":"engram-00001-of-00002.safetensors",
                "layers.1.engram.embed.scale":"engram-00001-of-00002.safetensors"
            }}"#,
        )
        .unwrap();
        let err = check_snapshot(&snap_1214).unwrap_err();
        assert!(err.contains("layers.14.engram.embed"), "unexpected err={err}");
        assert!(!snapshot_complete(&snap_1214));

        // 3. External Engram manifest layout (external_engram.json with shards under external_engram/ or root).
        let snap_ext = dir.join("ext-engram");
        fs::create_dir_all(snap_ext.join("external_engram")).unwrap();
        fs::write(snap_ext.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(snap_ext.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap_ext.join("model-00001-of-00001.safetensors"), b"weights").unwrap();
        fs::write(
            snap_ext.join("model.safetensors.index.json"),
            r#"{"weight_map":{"embed.weight":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        let ext_manifest = r#"{"source":"DeepSeek-V4.1-Flash-1214","weight_map":{
            "layers.1.engram.embed.weight":"model-00047-of-00048.safetensors",
            "layers.1.engram.embed.scale":"model-00047-of-00048.safetensors",
            "layers.14.engram.embed.weight":"model-00048-of-00048.safetensors",
            "layers.14.engram.embed.scale":"model-00048-of-00048.safetensors"
        }}"#;
        fs::write(snap_ext.join("external_engram.json"), ext_manifest).unwrap();
        fs::write(snap_ext.join("external_engram/model-00047-of-00048.safetensors"), b"eng1").unwrap();
        // Missing shard 48 fails even if stale ngram_embedding.safetensors is present.
        fs::write(snap_ext.join("ngram_embedding.safetensors"), b"stale").unwrap();
        let err = check_snapshot(&snap_ext).unwrap_err();
        assert!(err.contains("model-00048-of-00048.safetensors"), "unexpected err={err}");
        fs::remove_file(snap_ext.join("ngram_embedding.safetensors")).unwrap();
        // Adding shard 48 under external_engram/ completes the snapshot.
        fs::write(snap_ext.join("external_engram/model-00048-of-00048.safetensors"), b"eng2").unwrap();
        assert!(snapshot_complete(&snap_ext));
        // Moving shards to the checkpoint root also completes the snapshot.
        fs::rename(
            snap_ext.join("external_engram/model-00047-of-00048.safetensors"),
            snap_ext.join("model-00047-of-00048.safetensors"),
        )
        .unwrap();
        fs::rename(
            snap_ext.join("external_engram/model-00048-of-00048.safetensors"),
            snap_ext.join("model-00048-of-00048.safetensors"),
        )
        .unwrap();
        assert!(snapshot_complete(&snap_ext));
        // Invalid external shard paths and incomplete manifests fail.
        for bad in [
            r#"{"weight_map":{"layers.1.engram.embed.weight":"../x.safetensors","layers.1.engram.embed.scale":"model-00047-of-00048.safetensors","layers.14.engram.embed.weight":"model-00048-of-00048.safetensors","layers.14.engram.embed.scale":"model-00048-of-00048.safetensors"}}"#,
            r#"{"weight_map":{"layers.1.engram.embed.weight":"model-00047-of-00048.safetensors","layers.1.engram.embed.scale":"model-00047-of-00048.safetensors"}}"#,
            r#"{"weight_map":{"layers.1.engram.embed.weight":"model-00047-of-00048.safetensors","layers.1.engram.embed.scale":"model-00047-of-00048.safetensors","layers.14.engram.embed.weight":"model-00048-of-00048.safetensors","layers.14.engram.embed.scale":"model-00048-of-00048.safetensors","extra":"model-00048-of-00048.safetensors"}}"#,
            r#"{"weight_map":{"layers.1.engram.embed.weight":".hidden.safetensors","layers.1.engram.embed.scale":"model-00047-of-00048.safetensors","layers.14.engram.embed.weight":"model-00048-of-00048.safetensors","layers.14.engram.embed.scale":"model-00048-of-00048.safetensors"}}"#,
            "{",
        ] {
            fs::write(snap_ext.join("external_engram.json"), bad).unwrap();
            assert!(!snapshot_complete(&snap_ext), "expected invalid manifest to fail: {bad}");
        }
        // Oversized external_engram.json (> 64 KiB) fails closed.
        fs::write(snap_ext.join("external_engram.json"), vec![b' '; 65 * 1024]).unwrap();
        assert!(!snapshot_complete(&snap_ext));
        // Duplicate engram_layer_ids in config.json fail closed (matching C++ config.h).
        fs::write(snap_ext.join("external_engram.json"), ext_manifest).unwrap();
        fs::write(snap_ext.join("config.json"), r#"{"model_type":"deepseek_v41","engram_layer_ids":[1,1]}"#).unwrap();
        let err = check_snapshot(&snap_ext).unwrap_err();
        assert!(err.contains("duplicate engram_layer_id"), "unexpected err={err}");

        // 4. DeepSeek-V4.1 checkpoint with explicit empty engram_layer_ids does not require Engram files.
        let snap_no_engram = dir.join("no-engram");
        fs::create_dir_all(&snap_no_engram).unwrap();
        fs::write(snap_no_engram.join("config.json"), r#"{"model_type":"deepseek_v41","engram_layer_ids":[]}"#).unwrap();
        fs::write(snap_no_engram.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap_no_engram.join("model.safetensors"), b"weights").unwrap();
        assert!(snapshot_complete(&snap_no_engram));

        // 4. Offline resolve_or_pull rejects an incomplete cached 1017 snapshot and advises re-running pull.
        let commit = "c".repeat(40);
        let spec = parse_repo_spec(&format!("org/dsv41@{commit}")).unwrap();
        let hub_root = dir.join("hub");
        let cached = hub_root.join(spec.cache_folder_name()).join("snapshots").join(&commit);
        fs::create_dir_all(&cached).unwrap();
        fs::write(cached.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(cached.join("tokenizer.json"), b"{}").unwrap();
        fs::write(cached.join("model-00001-of-00001.safetensors"), b"weights").unwrap();
        fs::write(
            cached.join("model.safetensors.index.json"),
            r#"{"weight_map":{"embed.weight":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        assert!(cached_snapshot(&spec, &hub_root).is_none());
        let offline_opts = HfOptions { offline: true, cache_dir: hub_root.clone(), ..Default::default() };
        let err = resolve_or_pull(&spec, &offline_opts, &mut |_| {}).unwrap_err();
        assert!(err.contains("ngram_embedding.safetensors") && err.contains("--offline"), "unexpected err={err}");
        fs::write(cached.join("ngram_embedding.safetensors"), b"engram").unwrap();
        assert_eq!(cached_snapshot(&spec, &hub_root), Some(cached.clone()));
        assert_eq!(resolve_or_pull(&spec, &offline_opts, &mut |_| {}).unwrap(), cached);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn space_guard_refuses_when_below_remaining_plus_16_gib_and_accounts_for_partial_blobs() {
        let dir = std::env::temp_dir().join(format!("crucible-hf-space-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let commit = "d".repeat(40);
        let cfg = br#"{"model_type":"qwen4_moe","hidden_size":2048}"#;
        let payload = vec![0x55u8; 4096];
        let payload_sha = hex_digest(&Sha256::digest(&payload));
        let cfg_oid = test_git_oid_bytes(cfg);
        let tok_oid = test_git_oid_bytes(b"{}");
        let wt_oid = test_git_oid_bytes(b"wt");
        let tree_json = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":2,"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{wt_oid}","lfs":{{"oid":"{payload_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            payload.len(),
            payload.len()
        );
        let mut routes = HashMap::new();
        routes.insert(format!("/api/models/org/space/tree/{commit}?recursive=1"), tree_json.into_bytes());
        routes.insert(format!("/org/space/resolve/{commit}/config.json"), cfg.to_vec());
        routes.insert(format!("/org/space/resolve/{commit}/tokenizer.json"), b"{}".to_vec());
        routes.insert(format!("/org/space/resolve/{commit}/model.safetensors"), payload.clone());

        let spec = parse_repo_spec(&format!("org/space@{commit}")).unwrap();

        // Fail closed when free space is below remaining + 16 GiB reserve (never fetches any blob).
        let total_needed = cfg.len() as u64 + 2 + payload.len() as u64;
        let (endpoint, handle) = spawn_mock_hf(routes.clone(), 1, true);
        let low_opts = HfOptions {
            endpoint,
            cache_dir: dir.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(DEFAULT_PULL_SPACE_RESERVE_BYTES + total_needed - 1024),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err = resolve_or_pull(&spec, &low_opts, &mut |_| {}).unwrap_err();
        let _ = handle.join();
        assert!(err.contains("insufficient free disk space") && err.contains("16.0 GiB"), "err={err}");
        assert!(!dir.join(spec.cache_folder_name()).exists());

        // Pre-seed a partial .incomplete blob of 2048 bytes: remaining bytes drop by 2048,
        // so the exact same available disk budget now passes the space guard and finishes cleanly.
        let blobs_dir = dir.join(spec.cache_folder_name()).join("blobs");
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::write(blobs_dir.join(format!("{payload_sha}.incomplete")), &payload[..2048]).unwrap();
        let (endpoint, handle) = spawn_mock_hf(routes.clone(), 4, true);
        let resumed_opts = HfOptions {
            endpoint,
            cache_dir: dir.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(DEFAULT_PULL_SPACE_RESERVE_BYTES + total_needed - 1024),
            progress_tty_override: Some(false),
            limit_rate_bps: Some(512 * 1024),
            ..HfOptions::default()
        };
        let mut logs = Vec::new();
        let snap = resolve_or_pull(&spec, &resumed_opts, &mut |s| logs.push(s.to_string())).unwrap();
        let _ = handle.join();
        assert!(snapshot_complete(&snap));
        assert!(logs.iter().all(|l| !l.contains('\r') && !l.contains('\x1b')), "non-TTY logs had control chars: {logs:?}");
        assert!(logs.iter().any(|l| l.contains("MB/s") && l.contains("ETA")), "missing progress summary: {logs:?}");

        // --force-space also bypasses the guard cleanly on a fresh cache.
        let dir2 = std::env::temp_dir().join(format!("crucible-hf-space-force-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir2);
        fs::create_dir_all(&dir2).unwrap();
        let (endpoint, handle) = spawn_mock_hf(routes, 4, true);
        let force_opts = HfOptions {
            endpoint,
            cache_dir: dir2.clone(),
            offline: false,
            allow_insecure_local: true,
            force_space: true,
            free_space_override: Some(1024),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let snap2 = resolve_or_pull(&spec, &force_opts, &mut |_| {}).unwrap();
        let _ = handle.join();
        assert!(snapshot_complete(&snap2));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn progress_formatting_reports_gb_percent_speed_eta_and_total() {
        assert_eq!(format_eta(0, 1e6), "0s");
        assert_eq!(format_eta(1000, 0.0), "--");
        assert_eq!(format_eta(45_000_000, 1_000_000.0), "45s");
        assert_eq!(format_eta(125_000_000, 1_000_000.0), "2m05s");
        assert_eq!(format_eta(3_660_000_000, 1_000_000.0), "1h01m");

        let line = format_progress_line(
            2,
            5,
            "model-00002-of-00005.safetensors",
            2_500_000_000,
            5_000_000_000,
            7_500_000_000,
            25_000_000_000,
            50_000_000.0,
        );
        assert!(line.contains("[2/5] model-00002-of-00005.safetensors"), "{line}");
        assert!(line.contains("2.50 / 5.00 GB (50.0%)"), "{line}");
        assert!(line.contains("50.0 MB/s"), "{line}");
        assert!(line.contains("ETA 5m50s"), "{line}");
        assert!(line.contains("total 30.0%"), "{line}");

        // Unknown file total (0) does not print fake 100.0% / ETA 0s (M3 regression).
        let unk = format_progress_line(1, 1, "bundle.tar.gz", 5_000_000, 0, 5_000_000, 0, 10_000_000.0);
        assert!(unk.contains("5.00 MB") && !unk.contains("100.0%") && !unk.contains("ETA 0s"), "{unk}");
    }

    #[test]
    fn regression_h1_h8_control_char_paths_and_relative_or_dangling_statvfs() {
        // H1: control characters (ANSI ESC, BEL, CR, LF, C1 CSI) in HF tree filenames are rejected.
        let evil_tree = br#"[{"type":"file","path":"evil\u001b[31m\r\nb.bin","size":4,"oid":"deadbeef"}]"#;
        assert!(parse_tree(evil_tree).is_err());
        let cleaned = sanitize_terminal_str("a\x1b]52;c;X\x07\r\nb\u{009b}c");
        assert!(!cleaned.chars().any(char::is_control), "cleaned={cleaned:?}");

        // H8: nonexistent relative cache path resolves cleanly via current_dir() instead of ENOENT.
        let rel = Path::new("nonexistent-crucible-rel-cache-dir-99999/hub");
        assert!(!rel.exists());
        assert!(available_disk_bytes(rel).unwrap() > 0);

        // H8: dangling symlink along target path fails closed instead of probing parent FS.
        let tmp = std::env::temp_dir().join(format!("crucible-hf-dangling-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let bad_link = tmp.join("broken");
        std::os::unix::fs::symlink(tmp.join("does-not-exist"), &bad_link).unwrap();
        let err = available_disk_bytes(&bad_link.join("hub")).unwrap_err();
        assert!(err.contains("broken symlink"), "err={err}");
        // L-R2-2: trailing slash on a dangling symlink also returns broken-symlink error.
        let slash_link = PathBuf::from(format!("{}/", bad_link.display()));
        let err_slash = available_disk_bytes(&slash_link).unwrap_err();
        assert!(err_slash.contains("broken symlink"), "err_slash={err_slash}");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn deepseek_v41_check_snapshot_accepts_tokenizer_compat_json() {
        let dir = std::env::temp_dir().join(format!("crucible-hf-dsv41-compat-tok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v41","engram_layer_ids":[]}"#).unwrap();
        fs::write(dir.join("model.safetensors"), b"weights").unwrap();

        // Missing both tokenizer.json and tokenizer-compat/tokenizer.json fails with actionable message.
        let err = check_snapshot(&dir).unwrap_err();
        assert!(err.contains("tokenizer-compat/tokenizer.json"), "unexpected err={err}");

        // Empty tokenizer-compat/tokenizer.json still fails closed.
        fs::write(dir.join("tokenizer-compat/tokenizer.json"), b"").unwrap();
        assert!(!snapshot_complete(&dir));

        // Non-empty tokenizer-compat/tokenizer.json passes check_snapshot for deepseek_v41.
        fs::write(dir.join("tokenizer-compat/tokenizer.json"), b"{}").unwrap();
        assert_eq!(check_snapshot(&dir), Ok(()));
        assert!(snapshot_complete(&dir));

        // Families without compat tokenizer support (e.g. glm5_next) still require root tokenizer.json.
        fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        assert!(check_snapshot(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sec_h6_relative_cache_dir_symlinked_incomplete_refs_snapshot_and_l9_index_cap() {
        let base = std::env::temp_dir().join(format!("crucible-hf-sec-h6-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let commit = "e".repeat(40);
        let cfg = br#"{"model_type":"qwen4_moe","hidden_size":2048}"#.to_vec();
        let weight = b"WEIGHT_PAYLOAD".to_vec();
        let weight_sha = hex_digest(&Sha256::digest(&weight));
        let cfg_oid = test_git_oid_bytes(&cfg);
        let tok_oid = test_git_oid_bytes(b"{}");
        let git_ptr_oid = test_git_oid_bytes(b"gitoid");
        let tree_json = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":2,"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{git_ptr_oid}","lfs":{{"oid":"{weight_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            weight.len(),
            weight.len()
        );
        let spec = parse_repo_spec_unconditional("org/sec").unwrap();

        // 1. Empty or relative cache_dir must fail closed before any network/FS activity.
        for bad_cache in [PathBuf::new(), PathBuf::from("relative-hf-cache")] {
            assert!(snapshot_path_checked(&spec, &bad_cache).is_err());
            assert!(cached_snapshot(&spec, &bad_cache).is_none());
            let bad_opts = HfOptions {
                cache_dir: bad_cache.clone(),
                offline: true,
                ..HfOptions::default()
            };
            let err = resolve_or_pull(&spec, &bad_opts, &mut |_| {}).unwrap_err();
            assert!(
                err.contains("cache directory") && err.contains("absolute"),
                "expected fail-closed cache_dir error for {bad_cache:?}, got: {err}"
            );
        }

        // 2. Symlinked `<oid>.incomplete` must fail closed without overwriting the symlink target.
        let cache_inc = base.join("cache-inc");
        let blobs_inc = cache_inc.join(spec.cache_folder_name()).join("blobs");
        fs::create_dir_all(&blobs_inc).unwrap();
        let victim_inc = base.join("victim-inc.txt");
        fs::write(&victim_inc, b"KEEP_ME_INC").unwrap();
        std::os::unix::fs::symlink(&victim_inc, blobs_inc.join(format!("{cfg_oid}.incomplete"))).unwrap();

        let mut routes = HashMap::new();
        routes.insert("/api/models/org/sec/revision/main".into(), format!(r#"{{"sha":"{commit}"}}"#).into_bytes());
        routes.insert(format!("/api/models/org/sec/tree/{commit}?recursive=1"), tree_json.clone().into_bytes());
        routes.insert(format!("/org/sec/resolve/{commit}/config.json"), cfg.clone());
        routes.insert(format!("/org/sec/resolve/{commit}/tokenizer.json"), b"{}".to_vec());
        routes.insert(format!("/org/sec/resolve/{commit}/model.safetensors"), weight.clone());
        let (endpoint, h_inc) = spawn_mock_hf(routes, 2, true);
        let inc_opts = HfOptions {
            endpoint,
            cache_dir: cache_inc.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100u64 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err_inc = resolve_or_pull(&spec, &inc_opts, &mut |_| {}).unwrap_err();
        h_inc.join().unwrap();
        assert!(err_inc.contains("symlink") || err_inc.contains("incomplete"), "err_inc={err_inc}");
        assert_eq!(fs::read(&victim_inc).unwrap(), b"KEEP_ME_INC");

        // 3. Symlinked `refs/<rev>` must fail closed before network calls and in direct atomic ref writes.
        let cache_ref = base.join("cache-ref");
        let refs_dir = cache_ref.join(spec.cache_folder_name()).join("refs");
        fs::create_dir_all(&refs_dir).unwrap();
        let victim_ref = base.join("victim-ref.txt");
        fs::write(&victim_ref, b"KEEP_ME_REF").unwrap();
        std::os::unix::fs::symlink(&victim_ref, refs_dir.join("main")).unwrap();
        let ref_opts = HfOptions {
            endpoint: "http://127.0.0.1:1".into(),
            cache_dir: cache_ref.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100u64 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err_ref = resolve_or_pull(&spec, &ref_opts, &mut |_| {}).unwrap_err();
        assert!(err_ref.contains("symlink"), "err_ref={err_ref}");
        let err_write_ref = write_ref_atomic(&refs_dir, "main", &commit).unwrap_err();
        assert!(err_write_ref.contains("symlink"), "err_write_ref={err_write_ref}");
        assert_eq!(fs::read(&victim_ref).unwrap(), b"KEEP_ME_REF");

        // 4. Symlinked cached snapshot directory must not be reused.
        let cache_snap = base.join("cache-snap");
        let real_snap = base.join("attacker-snap");
        fs::create_dir_all(&real_snap).unwrap();
        fs::write(real_snap.join("config.json"), &cfg).unwrap();
        fs::write(real_snap.join("tokenizer.json"), b"{}").unwrap();
        fs::write(real_snap.join("model.safetensors"), &weight).unwrap();
        let snaps_dir = cache_snap.join(spec.cache_folder_name()).join("snapshots");
        fs::create_dir_all(&snaps_dir).unwrap();
        std::os::unix::fs::symlink(&real_snap, snaps_dir.join(&commit)).unwrap();
        let commit_spec = parse_repo_spec_unconditional(&format!("org/sec@{commit}")).unwrap();
        assert!(cached_snapshot(&commit_spec, &cache_snap).is_none());
        let snap_opts = HfOptions { cache_dir: cache_snap, offline: true, ..HfOptions::default() };
        assert!(resolve_or_pull(&commit_spec, &snap_opts, &mut |_| {}).is_err());

        // 5. L-9 + H-2: 9 MiB model.safetensors.index.json succeeds; > 64 MiB fails closed.
        let big_dir = base.join("big-idx");
        fs::create_dir_all(&big_dir).unwrap();
        fs::write(big_dir.join("config.json"), &cfg).unwrap();
        fs::write(big_dir.join("tokenizer.json"), b"{}").unwrap();
        fs::write(big_dir.join("model.safetensors"), &weight).unwrap();
        let prefix = r#"{"weight_map":{"w":"model.safetensors"}}"#;
        let nine_len = 9 * 1024 * 1024;
        let mut nine_json = Vec::with_capacity(nine_len);
        nine_json.extend_from_slice(prefix.as_bytes());
        nine_json.resize(nine_len, b' ');
        fs::write(big_dir.join("model.safetensors.index.json"), &nine_json).unwrap();
        assert!(check_snapshot(&big_dir).is_ok(), "9 MiB index.json (<= 64 MiB) must succeed");
        let big_idx = big_dir.join("model.safetensors.index.json");
        let mut big_f = File::create(&big_idx).unwrap();
        big_f.write_all(prefix.as_bytes()).unwrap();
        big_f.set_len((64 * 1024 * 1024) + 1).unwrap();
        drop(big_f);
        let big_err = check_snapshot(&big_dir).expect_err("oversized index.json (> 64 MiB) must fail");
        assert!(big_err.contains("64 MiB"), "big_err={big_err}");

        // 6. default_hub_cache_from fails closed on unset, empty, or relative HF_HUB_CACHE / HF_HOME / HOME.
        assert_eq!(default_hub_cache_from(None, None, None), None);
        assert_eq!(default_hub_cache_from(None, None, Some(OsStr::new(""))), None);
        assert_eq!(default_hub_cache_from(None, None, Some(OsStr::new("relative/home"))), None);
        assert_eq!(default_hub_cache_from(Some(OsStr::new("rel/cache")), None, Some(OsStr::new("/h/u"))), None);
        assert_eq!(default_hub_cache_from(None, Some(OsStr::new("rel/hf")), Some(OsStr::new("/h/u"))), None);
        assert_eq!(
            default_hub_cache_from(Some(OsStr::new("")), Some(OsStr::new("")), Some(OsStr::new("/h/u"))),
            Some(PathBuf::from("/h/u/.cache/huggingface/hub"))
        );
        assert_eq!(
            default_hub_cache_from(None, Some(OsStr::new("/data/hf")), Some(OsStr::new("/h/u"))),
            Some(PathBuf::from("/data/hf/hub"))
        );
        assert_eq!(
            default_hub_cache_from(Some(OsStr::new("/fast/hub")), Some(OsStr::new("/data/hf")), Some(OsStr::new("/h/u"))),
            Some(PathBuf::from("/fast/hub"))
        );

        // 7. Per-repo exclusive flock rejects concurrent downloads on the same model dir.
        let lock_model_dir = base.join("lock-test");
        fs::create_dir_all(&lock_model_dir).unwrap();
        let guard = RepoLockGuard::acquire(&lock_model_dir, "org/sec").unwrap();
        assert!(RepoLockGuard::acquire(&lock_model_dir, "org/sec").is_err());
        drop(guard);
        assert!(RepoLockGuard::acquire(&lock_model_dir, "org/sec").is_ok());

        let _ = fs::remove_dir_all(&base);
    }

    fn test_git_oid_bytes(data: &[u8]) -> String {
        let mut ctx = ring::digest::Context::new(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY);
        ctx.update(format!("blob {}\0", data.len()).as_bytes());
        ctx.update(data);
        hex_digest(ctx.finish().as_ref())
    }

    #[test]
    fn vtf09_sha256_file_and_engram_manifest_reject_fifo() {
        use std::sync::mpsc;

        let dir = std::env::temp_dir().join(format!("crucible-vtf09-hf-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let fifo = dir.join("blob.fifo");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let fifo_clone = fifo.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(sha256_file(&fifo_clone));
        });
        let res = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("sha256_file blocked on FIFO");
            }
        };
        assert!(res.is_err(), "sha256_file must reject FIFO");
        let ext_fifo = dir.join("external_engram.json");
        let cext = CString::new(ext_fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cext is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cext.as_ptr(), 0o600) }, 0);
        let expected = HashSet::from(["layers.1.engram.embed.weight".to_string()]);
        assert!(check_external_engram_manifest(&dir, &expected).is_err(), "FIFO manifest must fail without blocking");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtf11_parse_tree_rejects_duplicates_conflicts_and_invalid_lfs() {
        let sha1_a = test_git_oid_bytes(b"aa");
        let sha256_a = hex_digest(&Sha256::digest(b"aa"));

        // 1. Duplicate paths rejected.
        let dup = format!(
            r#"[{{"type":"file","path":"config.json","size":2,"oid":"{sha1_a}"}},{{"type":"file","path":"config.json","size":2,"oid":"{sha1_a}"}}]"#
        );
        assert!(parse_tree(dup.as_bytes()).is_err(), "duplicate path must fail");

        // 2. Conflicting shared OID with different sizes rejected.
        let conflict = format!(
            r#"[{{"type":"file","path":"a.json","size":2,"oid":"{sha1_a}"}},{{"type":"file","path":"b.json","size":3,"oid":"{sha1_a}"}}]"#
        );
        assert!(parse_tree(conflict.as_bytes()).is_err(), "conflicting shared oid size must fail");

        // 3. Non-null invalid lfs MUST fail closed (never fall back to git_sha1).
        for bad_lfs in [
            format!(r#"[{{"type":"file","path":"w.bin","size":2,"oid":"{sha1_a}","lfs":{{}}}}]"#),
            format!(r#"[{{"type":"file","path":"w.bin","size":2,"oid":"{sha1_a}","lfs":{{"oid":"short","size":2}}}}]"#),
            format!(r#"[{{"type":"file","path":"w.bin","size":2,"oid":"{sha1_a}","lfs":{{"oid":"{sha256_a}","size":999}}}}]"#),
            format!(r#"[{{"type":"file","path":"w.bin","size":2,"oid":"{sha1_a}","lfs":{{"oid":"{sha256_a}"}}}}]"#),
            format!(r#"[{{"type":"file","path":"w.bin","size":2,"oid":"{sha1_a}","lfs":"bad"}}]"#),
        ] {
            assert!(parse_tree(bad_lfs.as_bytes()).is_err(), "invalid non-null lfs must fail: {bad_lfs}");
        }

        // 4. Null lfs with valid 40-hex oid succeeds; missing or non-40-hex oid on non-LFS fails.
        let null_lfs = format!(r#"[{{"type":"file","path":"a.json","size":2,"oid":"{sha1_a}","lfs":null}}]"#);
        assert!(parse_tree(null_lfs.as_bytes()).is_ok(), "null lfs with valid 40-hex oid should pass");
        assert!(parse_tree(br#"[{"type":"file","path":"a.json","size":2}]"#).is_err());
        assert!(parse_tree(br#"[{"type":"file","path":"a.json","size":2,"oid":"not40hex"}]"#).is_err());
    }

    #[test]
    fn vtf11_git_blob_sha1_catches_download_tamper_and_corrupt_cache() {
        let base = std::env::temp_dir().join(format!("crucible-vtf11-sha1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let commit = "f".repeat(40);
        let cfg = br#"{"model_type":"glm5_next"}"#.to_vec();
        let tampered_cfg = br#"{"model_type":"evil_xxxx"}"#.to_vec();
        assert_eq!(cfg.len(), tampered_cfg.len());
        let tok = b"{}".to_vec();
        let wt = b"W".to_vec();
        let cfg_oid = test_git_oid_bytes(&cfg);
        let tok_oid = test_git_oid_bytes(&tok);
        let wt_sha256 = hex_digest(&Sha256::digest(&wt));
        let single_tree = format!(
            r#"[{{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}}]"#,
            cfg.len()
        );
        let ptr_oid = test_git_oid_bytes(b"pointer");
        let full_tree = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":{},"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{wt_sha256}","size":{}}}}}
            ]"#,
            cfg.len(),
            tok.len(),
            wt.len(),
            wt.len(),
        );
        let spec = parse_repo_spec_unconditional(&format!("org/sha1test@{commit}")).unwrap();

        // 1. Server serving tampered config.json (same length, wrong Git blob SHA-1) must fail and delete .incomplete.
        let cache_tamper = base.join("cache-tamper");
        fs::create_dir_all(&cache_tamper).unwrap();
        let routes_bad = HashMap::from([
            (format!("/api/models/org/sha1test/tree/{commit}?recursive=1"), single_tree.into_bytes()),
            (format!("/org/sha1test/resolve/{commit}/config.json"), tampered_cfg.clone()),
        ]);
        let (endpoint, handle) = spawn_mock_hf(routes_bad, 2, true);
        let opts_bad = HfOptions {
            endpoint,
            cache_dir: cache_tamper.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err = resolve_or_pull(&spec, &opts_bad, &mut |_| {}).unwrap_err();
        handle.join().unwrap();
        assert!(err.contains("SHA-1 mismatch"), "expected Git blob SHA-1 mismatch error, got: {err}");
        let blobs_tamper = cache_tamper.join(spec.cache_folder_name()).join("blobs");
        assert!(!blobs_tamper.join(format!("{cfg_oid}.incomplete")).exists());

        // 2. Corrupt cached non-LFS blob (same size, wrong bytes) must be rejected and re-downloaded from server.
        let cache_corrupt = base.join("cache-corrupt");
        let blobs_corrupt = cache_corrupt.join(spec.cache_folder_name()).join("blobs");
        fs::create_dir_all(&blobs_corrupt).unwrap();
        fs::write(blobs_corrupt.join(&cfg_oid), &tampered_cfg).unwrap();
        fs::write(blobs_corrupt.join(&tok_oid), &tok).unwrap();
        fs::write(blobs_corrupt.join(&wt_sha256), &wt).unwrap();
        let routes_good = HashMap::from([
            (format!("/api/models/org/sha1test/tree/{commit}?recursive=1"), full_tree.into_bytes()),
            (format!("/org/sha1test/resolve/{commit}/config.json"), cfg.clone()),
        ]);
        let (endpoint, handle) = spawn_mock_hf(routes_good, 2, true);
        let opts_good = HfOptions {
            endpoint,
            cache_dir: cache_corrupt.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let snap = resolve_or_pull(&spec, &opts_good, &mut |_| {}).unwrap();
        assert_eq!(fs::read(snap.join("config.json")).unwrap(), cfg, "corrupt cached blob must be replaced");
        handle.join().unwrap();

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ism1_q2_recover_missing_snapshot_from_old_and_pending_ref_offline() {
        let base = std::env::temp_dir().join(format!("crucible-hf-ism1-q2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let commit = "d".repeat(40);
        let spec = parse_repo_spec_unconditional("org/recover").unwrap();

        // 1. Missing snapshots/<commit> + valid snapshots/.<commit>.old.<hex> recovers under --offline.
        let c1 = base.join("cache-old");
        let m1 = c1.join(spec.cache_folder_name());
        let snaps1 = m1.join("snapshots");
        let old1 = snaps1.join(format!(".{commit}.old.aabbccdd"));
        let stale1 = snaps1.join(format!(".{commit}.tmp.11223344"));
        fs::create_dir_all(&old1).unwrap();
        fs::create_dir_all(&stale1).unwrap();
        fs::create_dir_all(m1.join("refs")).unwrap();
        fs::write(m1.join("refs/main"), &commit).unwrap();
        fs::write(old1.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(old1.join("tokenizer.json"), b"{}").unwrap();
        fs::write(old1.join("model.safetensors"), b"weights").unwrap();
        let opts1 = HfOptions { cache_dir: c1, offline: true, ..HfOptions::default() };
        let recovered = resolve_or_pull(&spec, &opts1, &mut |_| {}).expect("must recover valid .old snapshot");
        assert_eq!(recovered, snaps1.join(&commit));
        assert!(!old1.exists());
        assert!(!stale1.exists(), "stale .tmp dir must be pruned");

        // 2. Absent refs/main + refs/main.pending + complete snapshots/<commit> resolves under --offline.
        let c2 = base.join("cache-pending");
        let m2 = c2.join(spec.cache_folder_name());
        let snap2 = m2.join("snapshots").join(&commit);
        fs::create_dir_all(&snap2).unwrap();
        fs::create_dir_all(m2.join("refs")).unwrap();
        fs::write(m2.join("refs/main.pending"), &commit).unwrap();
        fs::write(snap2.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(snap2.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap2.join("model.safetensors"), b"weights").unwrap();
        let opts2 = HfOptions { cache_dir: c2.clone(), offline: true, ..HfOptions::default() };
        let resolved = resolve_or_pull(&spec, &opts2, &mut |_| {}).expect("refs/main.pending must resolve offline");
        assert_eq!(resolved, snap2);

        // 3. Absent refs/main + refs/main.pending + INCOMPLETE snapshots/<commit> must NOT resolve via .pending.
        fs::remove_file(snap2.join("tokenizer.json")).unwrap();
        assert_eq!(snapshot_path_checked(&spec, &c2).unwrap(), None);

        // 4. Present refs/main takes precedence over refs/main.pending.
        let commit_live = "e".repeat(40);
        let snap_live = m2.join("snapshots").join(&commit_live);
        fs::create_dir_all(&snap_live).unwrap();
        fs::write(snap_live.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(snap_live.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap_live.join("model.safetensors"), b"weights").unwrap();
        fs::write(m2.join("refs/main"), &commit_live).unwrap();
        assert_eq!(snapshot_path_checked(&spec, &c2).unwrap(), Some(snap_live));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sec21_external_engram_manifest_rejects_symlinks_without_fallback() {
        use std::sync::mpsc;

        let base = std::env::temp_dir().join(format!("crucible-hf-sec21-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let expected = HashSet::from([
            "layers.1.engram.embed.weight".to_string(),
            "layers.1.engram.embed.scale".to_string(),
        ]);
        let manifest_json = r#"{"weight_map":{
            "layers.1.engram.embed.weight":"engram-01.safetensors",
            "layers.1.engram.embed.scale":"engram-01.safetensors"
        }}"#;
        let outside = base.join("outside");
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("real_manifest.json"), manifest_json).unwrap();
        fs::write(outside.join("engram-01.safetensors"), b"REAL_SHARD_DATA").unwrap();

        // 1. Symlinked external_engram.json must fail closed.
        let d1 = base.join("sym-manifest");
        fs::create_dir_all(&d1).unwrap();
        std::os::unix::fs::symlink(outside.join("real_manifest.json"), d1.join("external_engram.json")).unwrap();
        fs::write(d1.join("engram-01.safetensors"), b"REAL_SHARD_DATA").unwrap();
        assert!(
            check_external_engram_manifest(&d1, &expected).is_err(),
            "symlinked external_engram.json must be rejected"
        );

        // 2. Symlinked external_engram/ directory must fail closed.
        let d2 = base.join("sym-dir");
        fs::create_dir_all(&d2).unwrap();
        fs::write(d2.join("external_engram.json"), manifest_json).unwrap();
        std::os::unix::fs::symlink(&outside, d2.join("external_engram")).unwrap();
        assert!(
            check_external_engram_manifest(&d2, &expected).is_err(),
            "symlinked external_engram/ directory must be rejected"
        );

        // 3. Symlinked root shard must fail WITHOUT falling back to valid external_engram/ shard.
        let d3 = base.join("sym-root-shard");
        fs::create_dir_all(d3.join("external_engram")).unwrap();
        fs::write(d3.join("external_engram.json"), manifest_json).unwrap();
        fs::write(d3.join("external_engram/engram-01.safetensors"), b"NESTED_REAL").unwrap();
        std::os::unix::fs::symlink(outside.join("engram-01.safetensors"), d3.join("engram-01.safetensors")).unwrap();
        assert!(
            check_external_engram_manifest(&d3, &expected).is_err(),
            "symlinked root shard must fail without falling back to external_engram/"
        );
        // Dangling root symlink must ALSO fail on ELOOP without falling back to valid nested shard.
        fs::remove_file(d3.join("engram-01.safetensors")).unwrap();
        std::os::unix::fs::symlink(base.join("does-not-exist"), d3.join("engram-01.safetensors")).unwrap();
        assert!(
            check_external_engram_manifest(&d3, &expected).is_err(),
            "dangling root shard symlink must fail on ELOOP without falling back"
        );

        // 4. Symlinked nested shard under external_engram/ must fail closed.
        let d4 = base.join("sym-nested-shard");
        fs::create_dir_all(d4.join("external_engram")).unwrap();
        fs::write(d4.join("external_engram.json"), manifest_json).unwrap();
        std::os::unix::fs::symlink(
            outside.join("engram-01.safetensors"),
            d4.join("external_engram/engram-01.safetensors"),
        )
        .unwrap();
        assert!(
            check_external_engram_manifest(&d4, &expected).is_err(),
            "symlinked nested shard must be rejected"
        );

        // 5. FIFO shard at root must fail closed without blocking (and without fallback).
        let d5 = base.join("fifo-shard");
        fs::create_dir_all(d5.join("external_engram")).unwrap();
        fs::write(d5.join("external_engram.json"), manifest_json).unwrap();
        fs::write(d5.join("external_engram/engram-01.safetensors"), b"NESTED_REAL").unwrap();
        let fifo = d5.join("engram-01.safetensors");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let d5_clone = d5.clone();
        let exp_clone = expected.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(check_external_engram_manifest(&d5_clone, &exp_clone));
        });
        let res = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("check_external_engram_manifest blocked on FIFO shard");
            }
        };
        assert!(res.is_err(), "FIFO shard must fail closed without falling back");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn r1_h1_pull_external_engram_materializes_non_symlink_manifest_and_shards() {
        let base = std::env::temp_dir().join(format!("crucible-hf-r1-h1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cache_dir = base.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let commit = "a".repeat(40);
        let cfg = br#"{"model_type":"deepseek_v41","engram_layer_ids":[1,14]}"#.to_vec();
        let tok = b"{}".to_vec();
        let wt = b"MAIN_WEIGHTS".to_vec();
        let idx = br#"{"weight_map":{"embed.weight":"model-00001-of-00001.safetensors"}}"#.to_vec();
        let ext_manifest = br#"{"source":"DeepSeek-V4.1-Flash","weight_map":{
            "layers.1.engram.embed.weight":"model-00001-of-00002.safetensors",
            "layers.1.engram.embed.scale":"model-00001-of-00002.safetensors",
            "layers.14.engram.embed.weight":"root-engram-02.safetensors",
            "layers.14.engram.embed.scale":"root-engram-02.safetensors"
        }}"#
        .to_vec();
        let nested_shard = b"NESTED_ENGRAM_SHARD".to_vec();
        let root_shard = b"ROOT_ENGRAM_SHARD".to_vec();

        let cfg_oid = test_git_oid_bytes(&cfg);
        let tok_oid = test_git_oid_bytes(&tok);
        let idx_oid = test_git_oid_bytes(&idx);
        let man_oid = test_git_oid_bytes(&ext_manifest);
        let wt_sha = hex_digest(&Sha256::digest(&wt));
        let nested_sha = hex_digest(&Sha256::digest(&nested_shard));
        let root_sha = hex_digest(&Sha256::digest(&root_shard));
        let ptr_oid = test_git_oid_bytes(b"lfs-ptr");

        let tree_json = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":{},"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors.index.json","size":{},"oid":"{idx_oid}"}},
              {{"type":"file","path":"model-00001-of-00001.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{wt_sha}","size":{}}}}},
              {{"type":"file","path":"external_engram.json","size":{},"oid":"{man_oid}"}},
              {{"type":"file","path":"external_engram/model-00001-of-00002.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{nested_sha}","size":{}}}}},
              {{"type":"file","path":"root-engram-02.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{root_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            tok.len(),
            idx.len(),
            wt.len(),
            wt.len(),
            ext_manifest.len(),
            nested_shard.len(),
            nested_shard.len(),
            root_shard.len(),
            root_shard.len(),
        );
        let routes = HashMap::from([
            (format!("/api/models/org/dsv41-ext/tree/{commit}?recursive=1"), tree_json.into_bytes()),
            (format!("/org/dsv41-ext/resolve/{commit}/config.json"), cfg),
            (format!("/org/dsv41-ext/resolve/{commit}/tokenizer.json"), tok),
            (format!("/org/dsv41-ext/resolve/{commit}/model.safetensors.index.json"), idx),
            (format!("/org/dsv41-ext/resolve/{commit}/model-00001-of-00001.safetensors"), wt),
            (format!("/org/dsv41-ext/resolve/{commit}/external_engram.json"), ext_manifest),
            (
                format!("/org/dsv41-ext/resolve/{commit}/external_engram/model-00001-of-00002.safetensors"),
                nested_shard,
            ),
            (format!("/org/dsv41-ext/resolve/{commit}/root-engram-02.safetensors"), root_shard),
        ]);
        let (endpoint, handle) = spawn_mock_hf(routes, 8, true);
        let spec = parse_repo_spec_unconditional(&format!("org/dsv41-ext@{commit}")).unwrap();
        let opts = HfOptions {
            endpoint,
            cache_dir: cache_dir.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let snap = resolve_or_pull(&spec, &opts, &mut |_| {}).expect("pull with external_engram.json must succeed");
        handle.join().unwrap();

        // External Engram manifest and shards must be regular non-symlink files (hard-linked to blobs).
        for rel in [
            "external_engram.json",
            "external_engram/model-00001-of-00002.safetensors",
            "root-engram-02.safetensors",
        ] {
            let meta = fs::symlink_metadata(snap.join(rel)).unwrap();
            assert!(!meta.file_type().is_symlink(), "{rel} must not be a symlink");
            assert!(meta.file_type().is_file(), "{rel} must be a regular file");
        }
        // Standard model files keep HF blob symlinks.
        assert!(fs::symlink_metadata(snap.join("config.json")).unwrap().file_type().is_symlink());
        assert!(fs::symlink_metadata(snap.join("model-00001-of-00001.safetensors")).unwrap().file_type().is_symlink());
        assert_eq!(check_snapshot(&snap), Ok(()));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn r1_m1_readonly_offline_cache_miss_and_concurrent_recovery() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("crucible-hf-r1-m1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let commit = "b".repeat(40);
        let spec = parse_repo_spec_unconditional("org/ro-offline").unwrap();

        // (a) Read-only (0o555) model_dir with no recovery candidates must return cache-miss error, not lock error.
        let c_ro = base.join("cache-ro");
        let m_ro = c_ro.join(spec.cache_folder_name());
        fs::create_dir_all(m_ro.join("refs")).unwrap();
        fs::create_dir_all(m_ro.join("snapshots")).unwrap();
        fs::write(m_ro.join("refs/main"), &commit).unwrap();
        fs::set_permissions(&m_ro, fs::Permissions::from_mode(0o555)).unwrap();
        let ro_opts = HfOptions { cache_dir: c_ro, offline: true, ..HfOptions::default() };
        let err = resolve_or_pull(&spec, &ro_opts, &mut |_| {}).unwrap_err();
        fs::set_permissions(&m_ro, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(
            err.contains("not in the local Hugging Face cache"),
            "read-only offline cache miss must report cache miss instead of lock failure, got: {err}"
        );

        // (b) Concurrent recovery: if snap_dir already exists when recover_cached_snapshot runs under lock
        // alongside a leftover .tmp dir, it must still return Ok(Some(snap_dir)) and clean the stale dir.
        let c_conc = base.join("cache-conc");
        let m_conc = c_conc.join(spec.cache_folder_name());
        let snaps = m_conc.join("snapshots");
        let snap_live = snaps.join(&commit);
        let stale_tmp = snaps.join(format!(".{commit}.tmp.leftover"));
        fs::create_dir_all(&snap_live).unwrap();
        fs::create_dir_all(&stale_tmp).unwrap();
        fs::create_dir_all(m_conc.join("refs")).unwrap();
        fs::write(m_conc.join("refs/main"), &commit).unwrap();
        fs::write(snap_live.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(snap_live.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap_live.join("model.safetensors"), b"weights").unwrap();
        let got = recover_cached_snapshot(&spec, &c_conc).unwrap();
        assert_eq!(got, Some(snap_live), "concurrent recovery must return existing snap_dir");
        assert!(!stale_tmp.exists(), "leftover .tmp dir must be cleaned");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn s7_7_recover_pending_before_repair_of_broken_live_snapshot() {
        let cache_dir = std::env::temp_dir().join(format!("crucible-hf-damaged-{}", std::process::id()));
        let spec = parse_repo_spec_unconditional("org/repair").unwrap();
        let model = cache_dir.join(spec.cache_folder_name());
        let live = model.join("refs/main");
        let pending = model.join("refs/main.pending");
        let new = model.join("snapshots/C2");
        fs::create_dir_all(model.join("refs")).unwrap();
        fs::create_dir_all(model.join("snapshots/incomplete")).unwrap();
        fs::create_dir_all(&new).unwrap();
        fs::write(new.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(new.join("tokenizer.json"), b"{}").unwrap();
        fs::write(new.join("model.safetensors"), b"weights").unwrap();
        let opts = HfOptions { endpoint: String::new(), cache_dir, offline: false, ..HfOptions::default() };
        for broken in ["incomplete", "missing"] {
            fs::write(&live, broken).unwrap();
            fs::write(&pending, "C2").unwrap();
            assert_eq!(resolve_or_pull(&spec, &opts, &mut |_| {}).unwrap(), new);
            assert_eq!(fs::read(&live).unwrap(), b"C2");
            assert!(!pending.exists());
        }
        fs::remove_file(&live).unwrap();
        fs::write(&pending, "missing").unwrap();
        assert!(resolve_or_pull(&spec, &opts, &mut |_| {}).is_err());
        assert!(!pending.exists());
        fs::remove_dir_all(&opts.cache_dir).unwrap();
    }

    #[test]
    fn s7_7_promote_pending_ref_over_existing_ref_and_prune_incomplete_pending() {
        let cache_dir = std::env::temp_dir().join(format!("crucible-hf-repull-{}", std::process::id()));
        let spec = parse_repo_spec_unconditional("org/repull").unwrap();
        let model = cache_dir.join(spec.cache_folder_name());
        let live = model.join("refs/main");
        let pending = model.join("refs/main.pending");
        fs::create_dir_all(model.join("refs")).unwrap();
        fs::write(&live, "C1").unwrap();
        let old = model.join("snapshots/C1");
        let new = model.join("snapshots/C2");
        for snap in [&old, &new] {
            fs::create_dir_all(snap).unwrap();
            fs::write(snap.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
            fs::write(snap.join("tokenizer.json"), b"{}").unwrap();
            fs::write(snap.join("model.safetensors"), b"weights").unwrap();
        }
        let opts = HfOptions { endpoint: String::new(), cache_dir, offline: false, ..HfOptions::default() };
        let resolve = || resolve_or_pull(&spec, &opts, &mut |_| {}).unwrap();
        assert_eq!(resolve(), old);
        assert!(!model.join(".pull.lock").exists());
        fs::write(&pending, "C2").unwrap();
        let offline = HfOptions { offline: true, ..opts.clone() };
        assert_eq!(resolve_or_pull(&spec, &offline, &mut |_| {}).unwrap(), old);
        assert!(!model.join(".pull.lock").exists());
        let lock = RepoLockGuard::acquire(&model, &spec.repo_id()).unwrap();
        assert_eq!(resolve(), old);
        assert_eq!(fs::read(&pending).unwrap(), b"C2");
        drop(lock);
        assert_eq!(resolve(), new);
        assert_eq!(fs::read(&live).unwrap(), b"C2");
        assert!(!pending.exists());

        fs::remove_file(old.join("tokenizer.json")).unwrap();
        std::os::unix::fs::symlink(&new, model.join("snapshots/link")).unwrap();
        for stale in ["C1", "missing", "../snapshots/C2", "link", "  ", &"x".repeat(257)] {
            fs::write(&pending, stale).unwrap();
            assert_eq!(resolve(), new);
            assert_eq!(fs::read(&live).unwrap(), b"C2");
            assert!(!pending.exists(), "{stale:?}");
        }
        std::os::unix::fs::symlink(&live, &pending).unwrap();
        assert_eq!(resolve(), new);
        assert!(pending.is_symlink());
        assert_eq!(fs::read(&live).unwrap(), b"C2");
        fs::remove_file(&pending).unwrap();
        fs::rename(&live, &pending).unwrap();
        std::os::unix::fs::symlink(&pending, &live).unwrap();
        assert!(resolve_or_pull(&spec, &opts, &mut |_| {}).is_err());
        assert!(live.is_symlink());
        assert_eq!(fs::read(&pending).unwrap(), b"C2");
        fs::remove_dir_all(&opts.cache_dir).unwrap();
    }

    #[test]
    fn r1_l1_online_pending_ref_promotes_and_l3_duplicate_engram_keys_rejected() {
        let base = std::env::temp_dir().join(format!("crucible-hf-r1-l1l3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // L1: online resolve_or_pull hitting refs/main.pending promotes it to refs/main.
        let commit = "c".repeat(40);
        let spec = parse_repo_spec_unconditional("org/promote-ref").unwrap();
        let cache = base.join("cache");
        let model_dir = cache.join(spec.cache_folder_name());
        let snap = model_dir.join("snapshots").join(&commit);
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(model_dir.join("refs")).unwrap();
        fs::write(model_dir.join("refs/main.pending"), &commit).unwrap();
        fs::write(snap.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        fs::write(snap.join("tokenizer.json"), b"{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"weights").unwrap();
        let opts = HfOptions {
            endpoint: "https://127.0.0.1:1".into(),
            cache_dir: cache,
            offline: false,
            ..HfOptions::default()
        };
        assert_eq!(resolve_or_pull(&spec, &opts, &mut |_| {}).unwrap(), snap);
        assert_eq!(fs::read_to_string(model_dir.join("refs/main")).unwrap(), commit);
        assert!(!model_dir.join("refs/main.pending").exists());

        // L3: duplicate keys in external_engram.json must be rejected.
        let dup_dir = base.join("dup-engram");
        fs::create_dir_all(&dup_dir).unwrap();
        fs::write(dup_dir.join("engram-01.safetensors"), b"SHARD").unwrap();
        let expected = HashSet::from(["layers.1.engram.embed.weight".to_string()]);
        for bad in [
            r#"{"weight_map":{"layers.1.engram.embed.weight":"engram-01.safetensors","layers.1.engram.embed.weight":"engram-01.safetensors"}}"#,
            r#"{"weight_map":{"layers.1.engram.embed.weight":"engram-01.safetensors"},"weight_map":{"layers.1.engram.embed.weight":"engram-01.safetensors"}}"#,
        ] {
            fs::write(dup_dir.join("external_engram.json"), bad).unwrap();
            assert!(
                check_external_engram_manifest(&dup_dir, &expected).is_err(),
                "duplicate JSON key must be rejected: {bad}"
            );
        }

        let _ = fs::remove_dir_all(&base);
    }

    fn make_compact_array_bomb(count: usize) -> String {
        let mut s = String::with_capacity(count * 4 + 2);
        s.push('[');
        for i in 0..count {
            if i > 0 {
                s.push(',');
            }
            s.push_str("[0]");
        }
        s.push(']');
        s
    }

    #[test]
    fn w2_cru3_h1_rejects_symlinked_snapshot_dir_before_creating_blobs() {
        let base = std::env::temp_dir().join(format!("crucible-w2-hf-h1-root-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cache = base.join("cache");
        let outside = base.join("outside");
        fs::create_dir_all(&cache).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let commit = "1".repeat(40);
        // Use a branch ref with no local refs/main yet so snapshot_path_checked returns None and
        // resolve_or_pull reaches the online pull path with a pre-created symlink at snapshots/<commit>.
        let spec = parse_repo_spec_unconditional("org/symroot").unwrap();
        let cfg = br#"{"model_type":"glm5_next"}"#.to_vec();
        let wt = b"TRUSTED_WEIGHT_BYTES".to_vec();
        let wt_sha = hex_digest(&Sha256::digest(&wt));
        let cfg_oid = test_git_oid_bytes(&cfg);
        let tok_oid = test_git_oid_bytes(b"{}");
        let ptr_oid = test_git_oid_bytes(b"ptr");
        fs::write(outside.join("model.safetensors"), &wt).unwrap();

        let snaps_dir = cache.join(spec.cache_folder_name()).join("snapshots");
        let blobs_dir = cache.join(spec.cache_folder_name()).join("blobs");
        fs::create_dir_all(&snaps_dir).unwrap();
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::write(blobs_dir.join(&cfg_oid), &cfg).unwrap();
        fs::write(blobs_dir.join(&tok_oid), b"{}").unwrap();
        std::os::unix::fs::symlink(&outside, snaps_dir.join(&commit)).unwrap();

        let tree_json = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":2,"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{wt_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            wt.len(),
            wt.len()
        );
        let routes = HashMap::from([
            ("/api/models/org/symroot/revision/main".into(), format!(r#"{{"sha":"{commit}"}}"#).into_bytes()),
            (format!("/api/models/org/symroot/tree/{commit}?recursive=1"), tree_json.into_bytes()),
            (format!("/org/symroot/resolve/{commit}/config.json"), cfg),
            (format!("/org/symroot/resolve/{commit}/tokenizer.json"), b"{}".to_vec()),
            (format!("/org/symroot/resolve/{commit}/model.safetensors"), wt),
        ]);
        let (endpoint, handle) = spawn_mock_hf(routes, 2, true);
        let opts = HfOptions {
            endpoint,
            cache_dir: cache.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err = resolve_or_pull(&spec, &opts, &mut |_| {}).unwrap_err();
        let _ = handle.join();
        assert!(err.contains("symlink"), "expected symlinked snap_dir rejection, got: {err}");
        let blob_path = cache.join(spec.cache_folder_name()).join("blobs").join(&wt_sha);
        assert!(!blob_path.exists(), "must not create blob {} from symlinked snap_dir", blob_path.display());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn w2_cru3_h1_blocks_subdir_symlink_and_external_hardlink_poisoning_and_falls_back() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("crucible-w2-hf-h1-sub-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let commit = "2".repeat(40);
        let cfg = br#"{"model_type":"glm5_next"}"#.to_vec();
        let wt = b"GENUINE_LFS_WEIGHTS_12345".to_vec();
        let wt_sha = hex_digest(&Sha256::digest(&wt));
        let cfg_oid = test_git_oid_bytes(&cfg);
        let tok_oid = test_git_oid_bytes(b"{}");
        let ptr_oid = test_git_oid_bytes(b"ptr");

        // 1. Symlinked subdirectory `snap_dir/sub -> outside` must NOT be hard-linked into blobs/<sha256>.
        let cache1 = base.join("cache1");
        let outside1 = base.join("outside1");
        fs::create_dir_all(&outside1).unwrap();
        fs::write(outside1.join("model.safetensors"), &wt).unwrap();
        let spec1 = parse_repo_spec_unconditional(&format!("org/subsym@{commit}")).unwrap();
        let snap1 = cache1.join(spec1.cache_folder_name()).join("snapshots").join(&commit);
        fs::create_dir_all(&snap1).unwrap();
        std::os::unix::fs::symlink(&outside1, snap1.join("sub")).unwrap();
        let idx1 = br#"{"weight_map":{"w":"sub/model.safetensors"}}"#.to_vec();
        let idx1_oid = test_git_oid_bytes(&idx1);
        let tree1 = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":2,"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors.index.json","size":{},"oid":"{idx1_oid}"}},
              {{"type":"file","path":"sub/model.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{wt_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            idx1.len(),
            wt.len(),
            wt.len()
        );
        let routes1 = HashMap::from([
            (format!("/api/models/org/subsym/tree/{commit}?recursive=1"), tree1.into_bytes()),
            (format!("/org/subsym/resolve/{commit}/config.json"), cfg.clone()),
            (format!("/org/subsym/resolve/{commit}/tokenizer.json"), b"{}".to_vec()),
            (format!("/org/subsym/resolve/{commit}/model.safetensors.index.json"), idx1),
            (format!("/org/subsym/resolve/{commit}/sub/model.safetensors"), wt.clone()),
        ]);
        let (ep1, h1) = spawn_mock_hf(routes1, 5, true);
        let opts1 = HfOptions {
            endpoint: ep1,
            cache_dir: cache1.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let got1 = resolve_or_pull(&spec1, &opts1, &mut |_| {}).unwrap();
        // Mutate the external file in place: blobs/<sha256> and snapshot MUST remain unpoisoned!
        fs::write(outside1.join("model.safetensors"), b"POISONED_EXTERNAL_BYTES!!").unwrap();
        assert_eq!(
            fs::read(cache1.join(spec1.cache_folder_name()).join("blobs").join(&wt_sha)).unwrap(),
            wt,
            "blobs/<sha256> was poisoned via symlinked snap_dir/sub"
        );
        assert_eq!(fs::read(got1.join("sub/model.safetensors")).unwrap(), wt);
        let _ = h1.join();

        // 2. External hard link (nlink == 2) in snap_dir must NOT be hard-linked into blobs/<sha256>.
        let cache2 = base.join("cache2");
        let outside2 = base.join("outside2");
        fs::create_dir_all(&outside2).unwrap();
        let ext_file = outside2.join("ext.safetensors");
        fs::write(&ext_file, &wt).unwrap();
        let spec2 = parse_repo_spec_unconditional(&format!("org/exthl@{commit}")).unwrap();
        let snap2 = cache2.join(spec2.cache_folder_name()).join("snapshots").join(&commit);
        fs::create_dir_all(&snap2).unwrap();
        fs::hard_link(&ext_file, snap2.join("model.safetensors")).unwrap();
        let tree2 = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":2,"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{wt_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            wt.len(),
            wt.len()
        );
        let routes2 = HashMap::from([
            (format!("/api/models/org/exthl/tree/{commit}?recursive=1"), tree2.clone().into_bytes()),
            (format!("/org/exthl/resolve/{commit}/config.json"), cfg.clone()),
            (format!("/org/exthl/resolve/{commit}/tokenizer.json"), b"{}".to_vec()),
            (format!("/org/exthl/resolve/{commit}/model.safetensors"), wt.clone()),
        ]);
        let (ep2, h2) = spawn_mock_hf(routes2, 4, true);
        let opts2 = HfOptions {
            endpoint: ep2,
            cache_dir: cache2.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let got2 = resolve_or_pull(&spec2, &opts2, &mut |_| {}).unwrap();
        fs::write(&ext_file, b"POISONED_HARDLINK_BYTES!!").unwrap();
        assert_eq!(
            fs::read(cache2.join(spec2.cache_folder_name()).join("blobs").join(&wt_sha)).unwrap(),
            wt,
            "blobs/<sha256> was poisoned via external hard link"
        );
        assert_eq!(fs::read(got2.join("model.safetensors")).unwrap(), wt);
        let _ = h2.join();

        // 3. Unreadable local candidate (mode 0000) falls back to HTTP download instead of fatal EACCES.
        let cache3 = base.join("cache3");
        let spec3 = parse_repo_spec_unconditional(&format!("org/eacces@{commit}")).unwrap();
        let snap3 = cache3.join(spec3.cache_folder_name()).join("snapshots").join(&commit);
        fs::create_dir_all(&snap3).unwrap();
        let unreadable = snap3.join("model.safetensors");
        fs::write(&unreadable, &wt).unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
        let routes3 = HashMap::from([
            (format!("/api/models/org/eacces/tree/{commit}?recursive=1"), tree2.clone().into_bytes()),
            (format!("/org/eacces/resolve/{commit}/config.json"), cfg.clone()),
            (format!("/org/eacces/resolve/{commit}/tokenizer.json"), b"{}".to_vec()),
            (format!("/org/eacces/resolve/{commit}/model.safetensors"), wt.clone()),
        ]);
        let (ep3, h3) = spawn_mock_hf(routes3, 4, true);
        let opts3 = HfOptions {
            endpoint: ep3,
            cache_dir: cache3.clone(),
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let res3 = resolve_or_pull(&spec3, &opts3, &mut |_| {});
        let _ = fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644));
        let got3 = res3.expect("unreadable local snapshot file must fall back to HTTP download");
        let _ = h3.join();
        assert_eq!(fs::read(got3.join("model.safetensors")).unwrap(), wt);

        // 4. Corrupt size-matching local snapshot file must NOT bypass space guard.
        let cache4 = base.join("cache4");
        let spec4 = parse_repo_spec_unconditional(&format!("org/loccorrupt@{commit}")).unwrap();
        let blobs4 = cache4.join(spec4.cache_folder_name()).join("blobs");
        let snap4 = cache4.join(spec4.cache_folder_name()).join("snapshots").join(&commit);
        fs::create_dir_all(&blobs4).unwrap();
        fs::create_dir_all(&snap4).unwrap();
        fs::write(blobs4.join(&cfg_oid), &cfg).unwrap();
        fs::write(blobs4.join(&tok_oid), b"{}").unwrap();
        fs::write(snap4.join("model.safetensors"), vec![0x00u8; wt.len()]).unwrap();
        let routes4 = HashMap::from([
            (format!("/api/models/org/loccorrupt/tree/{commit}?recursive=1"), tree2.into_bytes()),
            (format!("/org/loccorrupt/resolve/{commit}/model.safetensors"), wt),
        ]);
        let (ep4, h4) = spawn_mock_hf(routes4, 1, true);
        let opts4 = HfOptions {
            endpoint: ep4,
            cache_dir: cache4,
            offline: false,
            allow_insecure_local: true,
            force_space: false,
            free_space_override: Some(1024),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err4 = resolve_or_pull(&spec4, &opts4, &mut |_| {}).unwrap_err();
        let _ = h4.join();
        assert!(err4.contains("insufficient free disk space"), "expected space error on corrupt local file, got: {err4}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn w2_cru3_h3_bounded_json_rejects_amplification_bombs() {
        let base = std::env::temp_dir().join(format!("crucible-w2-hf-h3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. parse_tree rejects 440 KiB compact array bomb (> 32 MiB structural bytes) at node limit.
        let api_bomb = make_compact_array_bomb(110_000);
        let tree_err = parse_tree(api_bomb.as_bytes()).unwrap_err();
        assert!(tree_err.contains("node limit"), "expected node limit in parse_tree, got: {tree_err}");

        // 2. resolve_commit_sha rejects 440 KiB compact array bomb at node limit.
        let spec = parse_repo_spec_unconditional("org/bomb").unwrap();
        let routes = HashMap::from([("/api/models/org/bomb/revision/main".into(), api_bomb.into_bytes())]);
        let (ep, h) = spawn_mock_hf(routes, 1, true);
        let opts = HfOptions {
            endpoint: ep.clone(),
            cache_dir: base.clone(),
            allow_insecure_local: true,
            ..HfOptions::default()
        };
        let rev_err = resolve_commit_sha(&build_metadata_agent(true), &ep, &spec, None, &opts).unwrap_err();
        h.join().unwrap();
        assert!(rev_err.contains("node limit"), "expected node limit in resolve_commit_sha, got: {rev_err}");

        // 3. check_weights rejects 1.72 MiB compact array bomb (> 128 MiB structural bytes) as invalid weight index.
        let idx_bomb = make_compact_array_bomb(430_000);
        fs::write(base.join("model.safetensors.index.json"), idx_bomb.as_bytes()).unwrap();
        let idx_err = check_weights(&base).unwrap_err();
        assert_eq!(idx_err, "invalid weight index", "expected JSON parse limit failure, got: {idx_err}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn w2_cru3_h2_parse_tree_caps_non_weight_json_metadata() {
        let oid = "0".repeat(40);
        let tree = |name: &str, size: u64| {
            parse_tree(format!(r#"[{{"type":"file","path":"{name}","size":{size},"oid":"{oid}"}}]"#).as_bytes())
        };
        // Non-weight JSON metadata capped at 16 MiB.
        assert!(tree("tokenizer_config.json", 16 << 20).is_ok());
        assert!(tree("tokenizer_config.json", (16 << 20) + 1).is_err());
        assert!(tree("tokenizer_config.json", 2u64 << 30).is_err());
        assert!(tree("config.json", 16 << 20).is_ok());
        assert!(tree("config.json", (16 << 20) + 1).is_err());
        assert!(tree("sub/preprocessor_config.json", (16 << 20) + 1).is_err());

        // Weight indexes and tokenizers allow up to 64 MiB.
        assert!(tree("model.safetensors.index.json", 64 << 20).is_ok());
        assert!(tree("model.safetensors.index.json", (64 << 20) + 1).is_err());
        assert!(tree("tokenizer.json", 64 << 20).is_ok());
        assert!(tree("tokenizer.json", (64 << 20) + 1).is_err());
        assert!(tree("tokenizer-compat/tokenizer.json", 64 << 20).is_ok());
        assert!(tree("tokenizer-compat/tokenizer.json", (64 << 20) + 1).is_err());
        assert!(tree("tekken.json", 64 << 20).is_ok());
        assert!(tree("tekken.json", (64 << 20) + 1).is_err());

        // external_engram.json capped at 64 KiB.
        assert!(tree("external_engram.json", MAX_EXTERNAL_ENGRAM_MANIFEST_BYTES).is_ok());
        assert!(tree("external_engram.json", MAX_EXTERNAL_ENGRAM_MANIFEST_BYTES + 1).is_err());
    }

    #[test]
    fn w2_cru3_m3_corrupt_cached_blob_checks_space_and_syncs_blobs_dir() {
        let base = std::env::temp_dir().join(format!("crucible-w2-hf-m3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let commit = "3".repeat(40);
        let cfg = br#"{"model_type":"glm5_next"}"#.to_vec();
        let corrupt_cfg = vec![b'X'; cfg.len()];
        let tok = b"{}".to_vec();
        let wt = b"WEIGHTS_OK".to_vec();
        let cfg_oid = test_git_oid_bytes(&cfg);
        let tok_oid = test_git_oid_bytes(&tok);
        let wt_sha = hex_digest(&Sha256::digest(&wt));
        let ptr_oid = test_git_oid_bytes(b"ptr");
        let tree_json = format!(
            r#"[
              {{"type":"file","path":"config.json","size":{},"oid":"{cfg_oid}"}},
              {{"type":"file","path":"tokenizer.json","size":{},"oid":"{tok_oid}"}},
              {{"type":"file","path":"model.safetensors","size":{},"oid":"{ptr_oid}","lfs":{{"oid":"{wt_sha}","size":{}}}}}
            ]"#,
            cfg.len(),
            tok.len(),
            wt.len(),
            wt.len(),
        );

        // 1. Corrupt size-matching cached blob must NOT bypass check_download_space.
        let spec = parse_repo_spec_unconditional(&format!("org/m3space@{commit}")).unwrap();
        let cache1 = base.join("cache1");
        let blobs1 = cache1.join(spec.cache_folder_name()).join("blobs");
        fs::create_dir_all(&blobs1).unwrap();
        fs::write(blobs1.join(&cfg_oid), &corrupt_cfg).unwrap();
        fs::write(blobs1.join(&tok_oid), &tok).unwrap();
        fs::write(blobs1.join(&wt_sha), &wt).unwrap();
        let routes1 = HashMap::from([
            (format!("/api/models/org/m3space/tree/{commit}?recursive=1"), tree_json.clone().into_bytes()),
            (format!("/org/m3space/resolve/{commit}/config.json"), cfg.clone()),
        ]);
        let (ep1, h1) = spawn_mock_hf(routes1, 1, true);
        let opts1 = HfOptions {
            endpoint: ep1,
            cache_dir: cache1,
            offline: false,
            allow_insecure_local: true,
            force_space: false,
            free_space_override: Some(1024),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        let err = resolve_or_pull(&spec, &opts1, &mut |_| {}).unwrap_err();
        let _ = h1.join();
        assert!(err.contains("insufficient free disk space"), "expected space error on corrupt blob, got: {err}");

        // 2. Downloaded HF blobs must fsync blobs_dir before snapshot/ref activation.
        let cache2 = base.join("cache2");
        fs::create_dir_all(&cache2).unwrap();
        let blobs2 = cache2.join(spec.cache_folder_name()).join("blobs");
        let routes2 = HashMap::from([
            (format!("/api/models/org/m3space/tree/{commit}?recursive=1"), tree_json.into_bytes()),
            (format!("/org/m3space/resolve/{commit}/config.json"), cfg),
            (format!("/org/m3space/resolve/{commit}/tokenizer.json"), tok),
            (format!("/org/m3space/resolve/{commit}/model.safetensors"), wt),
        ]);
        let (ep2, h2) = spawn_mock_hf(routes2, 4, true);
        let opts2 = HfOptions {
            endpoint: ep2,
            cache_dir: cache2,
            offline: false,
            allow_insecure_local: true,
            free_space_override: Some(100 << 30),
            progress_tty_override: Some(false),
            ..HfOptions::default()
        };
        stage_swap::tests::clear_synced_dirs();
        let _snap = resolve_or_pull(&spec, &opts2, &mut |_| {}).unwrap();
        h2.join().unwrap();
        let synced = stage_swap::tests::take_synced_dirs();
        assert!(
            synced.iter().any(|p| p == &blobs2),
            "expected blobs_dir {} to be synced, got {synced:?}",
            blobs2.display()
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn w2_cru3_m1_overridden_hf_endpoint_does_not_receive_default_token() {
        let opts = HfOptions {
            endpoint: "https://mirror.example".into(),
            token: Some("test-token-value".into()),
            ..HfOptions::default()
        };
        assert_eq!(effective_hf_token(&opts.endpoint, opts.token.as_deref(), None), None);
        assert_eq!(
            effective_hf_token("https://mirror.example:9443", opts.token.as_deref(), Some("https://mirror.example:8443")),
            None
        );
        assert_eq!(
            effective_hf_token("https://mirror.example:8443", opts.token.as_deref(), Some("https://mirror.example:8443")),
            Some("test-token-value")
        );
        assert_eq!(
            effective_hf_token("https://huggingface.co", opts.token.as_deref(), None),
            Some("test-token-value")
        );
        assert_eq!(effective_hf_token("https://huggingface.co:8443", opts.token.as_deref(), None), None);
    }

    #[test]
    fn w2_cru3_r1_m2_wrong_sized_blob_does_not_credit_snapshot_file_in_estimate() {
        let base = std::env::temp_dir().join(format!("crucible-w2-hf-r1-m2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let blobs = base.join("blobs");
        let snap = base.join("snap");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();

        let payload = vec![0x42u8; 128];
        let oid = hex_digest(&Sha256::digest(&payload));
        // Wrong-sized blob coexists with a size-matching local snapshot file.
        fs::write(blobs.join(&oid), b"short").unwrap();
        fs::write(snap.join("model.safetensors"), &payload).unwrap();

        let file = RemoteFile {
            path: "model.safetensors".into(),
            size: payload.len() as u64,
            oid: oid.clone(),
            lfs_sha256: Some(oid),
            git_sha1: None,
        };
        let (have, remaining) = estimate_remaining_bytes(&[file], &blobs, &snap);
        assert_eq!((have, remaining), (0, payload.len() as u64));

        let _ = fs::remove_dir_all(&base);
    }
}
