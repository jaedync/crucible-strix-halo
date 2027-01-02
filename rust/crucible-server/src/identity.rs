//! Server identity endpoint (`GET /v1/identity`) and two-tier checkpoint weight hashing.
//!
//! Tier 1 (`compute_manifest_digest`) runs synchronously at startup and hashes sorted canonical relative
//! metadata JSON files plus safetensors headers (or a 1 MiB prefix for non-safetensors shards), reading
//! zero tensor payload bytes. Tier 2 persists full streaming SHA-256 digests in
//! `$XDG_CACHE_HOME/crucible/weights-digest-v1.json` (mode `0600`) keyed by manifest digest and per-shard
//! stat fingerprints, computing on demand only when `CRUCIBLE_IDENTITY_FULL_DIGEST=1` or `?digest=full`.
use crate::dict;
use crate::service::Service;
use crucible_chat::{pyjson, Dict, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

pub const FULL_DIGEST_ENV: &str = "CRUCIBLE_IDENTITY_FULL_DIGEST";

const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;
const NON_SAFETENSORS_PREFIX_BYTES: u64 = 1024 * 1024;
const STREAM_CHUNK_BYTES: usize = 1024 * 1024;
const MAX_WALK_DEPTH: usize = 4;
const CACHE_SCHEMA_VERSION: i64 = 1;
const MAX_CACHE_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_CACHE_ENTRIES: usize = 64;

/// Per-shard stat fingerprint used to validate Tier 2 cached full SHA-256 digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardFingerprint {
    pub name: String,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub dev: u64,
    pub ino: u64,
}

/// Tier 1 synchronous manifest digest and shard inventory of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightsDigest {
    pub format: String,
    pub shard_count: u64,
    pub total_bytes: u64,
    pub manifest_sha256: String,
    pub shards: Vec<ShardFingerprint>,
}

/// Lifecycle state of the optional Tier 2 full-file SHA-256 computation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestStatus {
    Idle = 0,
    Running = 1,
    Ready = 2,
    Cached = 3,
    Failed = 4,
}

impl DigestStatus {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Running,
            2 => Self::Ready,
            3 => Self::Cached,
            4 => Self::Failed,
            _ => Self::Idle,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "not_computed",
            Self::Running => "computing",
            Self::Ready => "computed",
            Self::Cached => "cached",
            Self::Failed => "failed",
        }
    }
}

/// Immutable startup identity plus single-flight Tier 2 digest coordinator attached to `Service`.
pub struct IdentityState {
    checkpoint: PathBuf,
    cache_path: Option<PathBuf>,
    load_seconds: f64,
    runtime_flags: Value,
    manifest: Option<WeightsDigest>,
    status: Arc<AtomicU8>,
    sha256: Arc<Mutex<Option<String>>>,
    stop: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl IdentityState {
    pub fn new(checkpoint: &Path, load_seconds: f64, runtime_flags: Value) -> Self {
        Self::new_with_options(checkpoint, default_cache_path(), load_seconds, runtime_flags, env_full_digest_enabled())
    }

    pub fn new_with_options(
        checkpoint: &Path,
        cache_path: Option<PathBuf>,
        load_seconds: f64,
        runtime_flags: Value,
        auto_full_digest: bool,
    ) -> Self {
        let manifest = compute_manifest_digest(checkpoint).ok();
        let mut initial_status = DigestStatus::Idle;
        let mut initial_sha = None;
        if let (Some(m), Some(cp)) = (manifest.as_ref(), cache_path.as_deref()) {
            if let Some(hit) = load_cached_sha256(cp, m) {
                initial_sha = Some(hit);
                initial_status = DigestStatus::Cached;
            }
        }
        let state = Self {
            checkpoint: checkpoint.to_path_buf(),
            cache_path,
            load_seconds,
            runtime_flags,
            manifest,
            status: Arc::new(AtomicU8::new(initial_status as u8)),
            sha256: Arc::new(Mutex::new(initial_sha)),
            stop: Arc::new(AtomicBool::new(false)),
            worker: Mutex::new(None),
        };
        if auto_full_digest && initial_status == DigestStatus::Idle {
            state.trigger_full_digest();
        }
        state
    }

    pub fn manifest(&self) -> Option<&WeightsDigest> {
        self.manifest.as_ref()
    }

    pub fn status(&self) -> DigestStatus {
        DigestStatus::from_u8(self.status.load(Ordering::Acquire))
    }

    pub fn sha256(&self) -> Option<String> {
        self.sha256.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Start the single-flight full SHA-256 worker thread if idle or previously failed.
    /// Returns `true` iff this call spawned the worker.
    pub fn trigger_full_digest(&self) -> bool {
        let Some(manifest) = self.manifest.clone() else {
            return false;
        };
        if manifest.shards.is_empty() || self.stop.load(Ordering::Acquire) {
            return false;
        }
        // Lock-free fast-path exit when already running, ready, or cached.
        let fast = self.status.load(Ordering::Acquire);
        if fast != DigestStatus::Idle as u8 && fast != DigestStatus::Failed as u8 {
            return false;
        }
        // Hold `self.worker` across stop/status re-check, stale handle join, spawn, and handle storage
        // so `stop()` never misses a concurrent spawn and retries never block on an active scan.
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        if self.stop.load(Ordering::Acquire) {
            return false;
        }
        let cur = self.status.load(Ordering::Acquire);
        if cur != DigestStatus::Idle as u8 && cur != DigestStatus::Failed as u8 {
            return false;
        }
        if let Some(old) = worker.take() {
            let _ = old.join();
        }
        self.status.store(DigestStatus::Running as u8, Ordering::Release);
        let checkpoint = self.checkpoint.clone();
        let cache_path = self.cache_path.clone();
        let status = self.status.clone();
        let sha256_slot = self.sha256.clone();
        let stop = self.stop.clone();
        let spawned = std::thread::Builder::new().name("identity-digest".into()).spawn(move || {
            match stream_full_sha256(&checkpoint, &manifest, &stop) {
                Ok(Some(digest)) => {
                    if let Some(cp) = cache_path.as_deref() {
                        let _ = save_cached_sha256(cp, &manifest, &digest);
                    }
                    *sha256_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(digest);
                    status.store(DigestStatus::Ready as u8, Ordering::Release);
                }
                Ok(None) => {
                    // Clean shutdown stop before completion.
                    status.store(DigestStatus::Idle as u8, Ordering::Release);
                }
                Err(()) => {
                    status.store(DigestStatus::Failed as u8, Ordering::Release);
                }
            }
        });
        match spawned {
            Ok(handle) => {
                *worker = Some(handle);
                true
            }
            Err(_) => {
                self.status.store(DigestStatus::Failed as u8, Ordering::Release);
                false
            }
        }
    }

    /// Signal the background digest worker to stop and wait for it to exit cleanly.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        let handle = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    /// Build the `GET /v1/identity` JSON object without leaking paths, secrets, or raw host lists.
    pub fn to_response_dict(&self, service: &Service, request_full_digest: bool) -> Dict {
        if request_full_digest {
            self.trigger_full_digest();
        }
        let weights = match &self.manifest {
            Some(m) => {
                let status = self.status();
                // Read sha256 only after observing a terminal ready/cached status (Acquire) to avoid torn reads.
                let sha = if matches!(status, DigestStatus::Ready | DigestStatus::Cached) { self.sha256() } else { None };
                Value::Dict(dict! {
                    "format" => m.format.as_str(),
                    "shard_count" => m.shard_count as i64,
                    "total_bytes" => m.total_bytes as i64,
                    "manifest_sha256" => m.manifest_sha256.as_str(),
                    "sha256" => sha.map(Value::Str).unwrap_or(Value::Null),
                    "sha256_status" => status.as_str(),
                })
            }
            None => Value::Null,
        };
        build_response_dict(service, Some(self.load_seconds), self.runtime_flags.clone(), weights)
    }
}

impl Drop for IdentityState {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Fallback `GET /v1/identity` payload when a service was constructed without `set_identity` (e.g. unit tests).
pub fn fallback_response_dict(service: &Service) -> Dict {
    let engine_load = service.backend.engine_identity().and_then(|e| e.load_seconds);
    build_response_dict(service, engine_load, Value::Dict(Dict::new()), Value::Null)
}

fn build_response_dict(service: &Service, load_seconds: Option<f64>, mut runtime_flags: Value, weights: Value) -> Dict {
    let mut model = dict! {
        "id" => service.opt.model.as_str(),
        "name" => if service.opt.model_name.is_empty() { Value::Null } else { Value::str(&service.opt.model_name) },
        "advertised" => Value::List(service.advertised_models().into_iter().map(Value::Str).collect()),
    };
    if let Some(ei) = service.backend.engine_identity() {
        model.insert("arch".into(), Value::str(&ei.arch));
        model.insert("vocab".into(), Value::Int(ei.vocab));
        model.insert("layers".into(), Value::Int(ei.layers));
        model.insert("hidden".into(), Value::Int(ei.hidden));
        model.insert("context".into(), Value::Int(ei.context));
        if ei.kv_pool_op {
            // A saved launch plan can include an internal step width. It is not a session limit.
            if let Value::Dict(flags) = &mut runtime_flags {
                for flag in ["streams", "short_streams", "short_ctx", "slot_resume", "slot_checkpoints"] {
                    flags.shift_remove(flag);
                }
            }
        } else {
            model.insert("streams".into(), Value::Int(ei.streams));
        }
        model.insert("prefill_rows".into(), ei.prefill_rows.map(Value::Int).unwrap_or(Value::Null));
        model.insert("engine_id".into(), ei.engine_id.map(Value::Str).unwrap_or(Value::Null));
        // Match batch-v1 ready while retaining the original field for existing clients.
        model.insert("kv_pool".into(), Value::Bool(ei.kv_pool_op));
        model.insert("kv_pool_op".into(), Value::Bool(ei.kv_pool_op));
        model.insert("append_op".into(), Value::Bool(ei.append_op));
        model.insert("constraint_ready".into(), Value::Bool(ei.constraint_ready));
        model.insert("state_disk".into(), Value::Bool(ei.state_disk));
        if let Some(lora) = ei.lora {
            model.insert("lora_sha256".into(), Value::Str(hex_lower(&lora.sha256)));
            model.insert("lora_rank".into(), Value::Int(lora.rank));
            model.insert("lora_scale".into(), Value::Float(f64::from(lora.scale)));
            model.insert("lora_registered_modules".into(), Value::Int(lora.registered_modules));
            model.insert("lora_active_modules".into(), Value::Int(lora.active_modules));
        }
        if let Some(s) = ei.load_seconds {
            model.insert("engine_load_seconds".into(), Value::Float(round_ms(s)));
        }
    }
    let gpu = cached_gpu_targets().iter().map(Value::str).collect();
    dict! {
        "object" => "crucible.identity",
        "schema_version" => 1_i64,
        "version" => crate::version::server_version(),
        "commit" => crate::version::server_commit(),
        "target_arch" => Value::Dict(dict! {
            "host" => std::env::consts::ARCH,
            "gpu" => Value::List(gpu),
        }),
        "model" => Value::Dict(model),
        "load_seconds" => load_seconds.map(|s| Value::Float(round_ms(s))).unwrap_or(Value::Null),
        "effective_runtime_flags" => runtime_flags,
        "weights" => weights,
    }
}

fn round_ms(seconds: f64) -> f64 {
    if seconds.is_finite() && seconds >= 0.0 {
        (seconds * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

fn cached_gpu_targets() -> &'static [String] {
    static TARGETS: OnceLock<Vec<String>> = OnceLock::new();
    TARGETS.get_or_init(|| crate::cli::rocm_setup::kfd_gfx_targets(Path::new("/sys")))
}

pub fn env_full_digest_enabled() -> bool {
    std::env::var(FULL_DIGEST_ENV).is_ok_and(|v| v.trim() == "1")
}

pub fn default_cache_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("crucible").join("weights-digest-v1.json"));
    }
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    Some(PathBuf::from(home).join(".cache").join("crucible").join("weights-digest-v1.json"))
}

/// Tier 1 synchronous manifest digest of a checkpoint directory or single shard file.
///
/// Follows symlinks via `File::open` and hashes only canonical relative names (never absolute paths or symlink
/// targets). Reads metadata JSON (`<= 64 MiB`), safetensors 8-byte LE header length and JSON header (`<= 100 MiB`),
/// and at most the first `1 MiB` of non-safetensors shards — zero safetensors weight payload bytes are read.
pub fn compute_manifest_digest(checkpoint: &Path) -> Result<WeightsDigest, String> {
    let meta = fs::metadata(checkpoint).map_err(|e| format!("checkpoint stat failed: {e}"))?;
    let mut files: Vec<(String, PathBuf, fs::Metadata)> = Vec::new();
    if meta.is_file() {
        let name = checkpoint
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "checkpoint filename is not valid UTF-8".to_string())?;
        files.push((name.to_string(), checkpoint.to_path_buf(), meta));
    } else if meta.is_dir() {
        let mut visited = HashSet::new();
        if let Some(id) = dir_id(&meta) {
            visited.insert(id);
        }
        walk_checkpoint(checkpoint, "", 0, &mut visited, &mut files)?;
    } else {
        return Err("checkpoint is neither a regular file nor a directory".into());
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    hasher.update(b"crucible.manifest.v1\0");

    let mut shards = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut pack_format: Option<String> = None;
    let mut saw_safetensors = false;
    let mut saw_gguf = false;
    let mut saw_exl3 = false;
    let mut saw_pytorch = false;

    for (rel, path, fmeta) in files {
        let size = fmeta.len();
        if is_metadata_json(&rel) {
            if size > MAX_METADATA_BYTES {
                return Err(format!("metadata JSON exceeds 64 MiB limit: {rel}"));
            }
            let bytes = read_bounded_exact(&path, MAX_METADATA_BYTES, false)?;
            if rel == "crucible_pack.json" {
                pack_format = extract_pack_format(&bytes);
            }
            hasher.update(b"meta\0");
            hasher.update(rel.as_bytes());
            hasher.update(b"\0");
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        } else if rel.ends_with(".safetensors") {
            saw_safetensors = true;
            let (hdr_len, hdr_bytes, fd_meta) = read_safetensors_header(&path)?;
            let fd_size = fd_meta.len();
            hasher.update(b"safetensors\0");
            hasher.update(rel.as_bytes());
            hasher.update(b"\0");
            hasher.update(fd_size.to_le_bytes());
            hasher.update(hdr_len.to_le_bytes());
            hasher.update(&hdr_bytes);
            total_bytes = total_bytes.saturating_add(fd_size);
            shards.push(fingerprint(rel, &fd_meta));
        } else if is_non_safetensors_shard(&rel) {
            if rel.ends_with(".gguf") {
                saw_gguf = true;
            } else if rel.ends_with(".exl3") {
                saw_exl3 = true;
            } else if rel.ends_with(".bin") || rel.ends_with(".pt") || rel.ends_with(".pth") {
                saw_pytorch = true;
            }
            let (prefix, fd_meta) = read_prefix_bounded(&path, NON_SAFETENSORS_PREFIX_BYTES)?;
            let fd_size = fd_meta.len();
            hasher.update(b"shard\0");
            hasher.update(rel.as_bytes());
            hasher.update(b"\0");
            hasher.update(fd_size.to_le_bytes());
            hasher.update((prefix.len() as u64).to_le_bytes());
            hasher.update(&prefix);
            total_bytes = total_bytes.saturating_add(fd_size);
            shards.push(fingerprint(rel, &fd_meta));
        }
    }

    let format = pack_format.unwrap_or_else(|| {
        if saw_safetensors {
            "safetensors".into()
        } else if saw_gguf {
            "gguf".into()
        } else if saw_exl3 {
            "exl3".into()
        } else if saw_pytorch {
            "pytorch".into()
        } else {
            "unknown".into()
        }
    });

    Ok(WeightsDigest {
        format,
        shard_count: shards.len() as u64,
        total_bytes,
        manifest_sha256: hex_lower(&hasher.finalize()),
        shards,
    })
}

fn walk_checkpoint(
    dir: &Path,
    prefix: &str,
    depth: usize,
    visited: &mut HashSet<(u64, u64)>,
    out: &mut Vec<(String, PathBuf, fs::Metadata)>,
) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Ok(());
    }
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("read_dir failed: {e}"))?.flatten() {
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else { continue };
        if name.starts_with('.') {
            continue;
        }
        entries.push((name.to_string(), entry.path()));
    }
    // Sort directory entries before recursing so symlink-diamond discovery order is deterministic.
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in entries {
        // Follow symlinks so Hugging Face snapshot symlinks to blobs/ hash their targets transparently.
        let Ok(meta) = fs::metadata(&path) else { continue };
        let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
        if meta.is_file() {
            out.push((rel, path, meta));
        } else if meta.is_dir() && depth < MAX_WALK_DEPTH {
            if let Some(id) = dir_id(&meta) {
                if !visited.insert(id) {
                    continue;
                }
            }
            walk_checkpoint(&path, &rel, depth + 1, visited, out)?;
        }
    }
    Ok(())
}

fn is_metadata_json(rel: &str) -> bool {
    rel.ends_with(".json")
}

fn is_non_safetensors_shard(rel: &str) -> bool {
    [".bin", ".gguf", ".pt", ".pth", ".exl3", ".pack", ".weights", ".ckpt", ".k4", ".k8", ".dat"]
        .iter()
        .any(|ext| rel.ends_with(ext))
}

fn extract_pack_format(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let val = pyjson::loads(text).ok()?;
    let fmt = val.get("format")?.as_str()?.trim();
    if !fmt.is_empty()
        && fmt.len() <= 64
        && fmt.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        Some(fmt.to_string())
    } else {
        None
    }
}

fn open_regular_file(path: &Path, nofollow: bool) -> Result<(File, fs::Metadata), String> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let flags = libc::O_NONBLOCK | if nofollow { libc::O_NOFOLLOW } else { 0 };
        opts.custom_flags(flags);
    }
    let file = opts.open(path).map_err(|e| format!("open failed: {e}"))?;
    let meta = file.metadata().map_err(|e| format!("fstat failed: {e}"))?;
    if !meta.is_file() {
        return Err("path is not a regular file".into());
    }
    Ok((file, meta))
}

fn read_bounded_exact(path: &Path, limit: u64, nofollow: bool) -> Result<Vec<u8>, String> {
    let (file, meta) = open_regular_file(path, nofollow)?;
    if meta.len() > limit {
        return Err("file exceeds size limit".into());
    }
    let mut buf = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut buf).map_err(|e| format!("read failed: {e}"))?;
    if buf.len() as u64 > limit {
        return Err("file grew past size limit during read".into());
    }
    Ok(buf)
}

fn read_prefix_bounded(path: &Path, limit: u64) -> Result<(Vec<u8>, fs::Metadata), String> {
    let (file, meta) = open_regular_file(path, false)?;
    let mut buf = Vec::new();
    file.take(limit).read_to_end(&mut buf).map_err(|e| format!("read failed: {e}"))?;
    Ok((buf, meta))
}

fn read_safetensors_header(path: &Path) -> Result<(u64, Vec<u8>, fs::Metadata), String> {
    let (mut file, meta) = open_regular_file(path, false)?;
    let file_size = meta.len();
    if file_size < 8 {
        return Err("safetensors file shorter than 8-byte header length".into());
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).map_err(|e| format!("read safetensors header length failed: {e}"))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES || 8u64.saturating_add(hdr_len) > file_size {
        return Err("safetensors header length out of bounds".into());
    }
    let mut hdr = vec![0u8; hdr_len as usize];
    file.read_exact(&mut hdr).map_err(|e| format!("read safetensors header failed: {e}"))?;
    Ok((hdr_len, hdr, meta))
}

fn stream_full_sha256(checkpoint: &Path, manifest: &WeightsDigest, stop: &AtomicBool) -> Result<Option<String>, ()> {
    if manifest.shards.is_empty() {
        return Err(());
    }
    let is_single_file = fs::metadata(checkpoint).map(|m| m.is_file()).unwrap_or(false);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    for shard in &manifest.shards {
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        let path = if is_single_file { checkpoint.to_path_buf() } else { checkpoint.join(&shard.name) };
        let (mut file, pre_meta) = open_regular_file(&path, false).map_err(|_| ())?;
        if fingerprint(shard.name.clone(), &pre_meta) != *shard {
            return Err(());
        }
        let mut read_total: u64 = 0;
        loop {
            if stop.load(Ordering::Acquire) {
                return Ok(None);
            }
            match file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    hasher.update(&buf[..n]);
                    read_total = read_total.saturating_add(n as u64);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(()),
            }
        }
        if read_total != shard.size {
            return Err(());
        }
        let post_meta = file.metadata().map_err(|_| ())?;
        if !post_meta.is_file() || fingerprint(shard.name.clone(), &post_meta) != *shard {
            return Err(());
        }
    }
    if stop.load(Ordering::Acquire) {
        return Ok(None);
    }
    Ok(Some(hex_lower(&hasher.finalize())))
}

fn load_cached_sha256(cache_path: &Path, manifest: &WeightsDigest) -> Option<String> {
    let bytes = read_bounded_exact(cache_path, MAX_CACHE_FILE_BYTES, true).ok()?;
    let text = std::str::from_utf8(&bytes).ok()?;
    let doc = pyjson::loads(text).ok()?;
    if int_field(&doc, "schema_version") != Some(CACHE_SCHEMA_VERSION) {
        return None;
    }
    let entry = doc.get("entries")?.as_dict()?.get(&manifest.manifest_sha256)?;
    if entry.get("manifest_sha256")?.as_str()? != manifest.manifest_sha256 {
        return None;
    }
    if u64_field(entry, "total_bytes") != Some(manifest.total_bytes) {
        return None;
    }
    let sha = entry.get("sha256")?.as_str()?;
    if !is_sha256_hex(sha) {
        return None;
    }
    let cached_shards = entry.get("shards")?.as_list()?;
    if cached_shards.len() != manifest.shards.len() {
        return None;
    }
    for (val, expected) in cached_shards.iter().zip(manifest.shards.iter()) {
        if val.get("name").and_then(Value::as_str) != Some(expected.name.as_str())
            || u64_field(val, "size") != Some(expected.size)
            || int_field(val, "mtime_sec") != Some(expected.mtime_sec)
            || int_field(val, "mtime_nsec") != Some(expected.mtime_nsec)
            || int_field(val, "dev").map(|n| n as u64) != Some(expected.dev)
            || int_field(val, "ino").map(|n| n as u64) != Some(expected.ino)
        {
            return None;
        }
    }
    Some(sha.to_string())
}

fn save_cached_sha256(cache_path: &Path, manifest: &WeightsDigest, sha256: &str) -> std::io::Result<()> {
    let Some(parent) = cache_path.parent() else {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "cache path has no parent"));
    };
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }

    let mut entries = load_existing_entries(cache_path);
    entries.shift_remove(&manifest.manifest_sha256);
    while entries.len() >= MAX_CACHE_ENTRIES {
        entries.shift_remove_index(0);
    }
    let shards_val: Vec<Value> = manifest
        .shards
        .iter()
        .map(|s| {
            Value::Dict(dict! {
                "name" => s.name.as_str(),
                "size" => s.size as i64,
                "mtime_sec" => s.mtime_sec,
                "mtime_nsec" => s.mtime_nsec,
                "dev" => s.dev as i64,
                "ino" => s.ino as i64,
            })
        })
        .collect();
    entries.insert(
        manifest.manifest_sha256.clone(),
        Value::Dict(dict! {
            "manifest_sha256" => manifest.manifest_sha256.as_str(),
            "sha256" => sha256,
            "total_bytes" => manifest.total_bytes as i64,
            "shards" => Value::List(shards_val),
        }),
    );
    let doc = Value::Dict(dict! {
        "schema_version" => CACHE_SCHEMA_VERSION,
        "entries" => Value::Dict(entries),
    });
    let payload = pyjson::dumps(&doc);

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!("weights-digest-v1.json.tmp.{}.{seq}", std::process::id());
    let tmp_path = if parent.as_os_str().is_empty() { PathBuf::from(&tmp_name) } else { parent.join(&tmp_name) };
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        f.write_all(payload.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, cache_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn load_existing_entries(cache_path: &Path) -> Dict {
    let Ok(bytes) = read_bounded_exact(cache_path, MAX_CACHE_FILE_BYTES, true) else { return Dict::new() };
    let Ok(text) = std::str::from_utf8(&bytes) else { return Dict::new() };
    let Ok(doc) = pyjson::loads(text) else { return Dict::new() };
    if int_field(&doc, "schema_version") != Some(CACHE_SCHEMA_VERSION) {
        return Dict::new();
    }
    doc.get("entries").and_then(Value::as_dict).cloned().unwrap_or_default()
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn int_field(val: &Value, key: &str) -> Option<i64> {
    match val.get(key) {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    }
}

fn u64_field(val: &Value, key: &str) -> Option<u64> {
    int_field(val, key).and_then(|n| u64::try_from(n).ok())
}

#[cfg(unix)]
fn dir_id(meta: &fs::Metadata) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((meta.dev(), meta.ino()))
}

#[cfg(not(unix))]
fn dir_id(_meta: &fs::Metadata) -> Option<(u64, u64)> {
    None
}

#[cfg(unix)]
fn fingerprint(name: String, meta: &fs::Metadata) -> ShardFingerprint {
    use std::os::unix::fs::MetadataExt;
    ShardFingerprint {
        name,
        size: meta.len(),
        mtime_sec: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
        dev: meta.dev(),
        ino: meta.ino(),
    }
}

#[cfg(not(unix))]
fn fingerprint(name: String, meta: &fs::Metadata) -> ShardFingerprint {
    ShardFingerprint { name, size: meta.len(), mtime_sec: 0, mtime_nsec: 0, dev: 0, ino: 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn make_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let hdr = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr);
        out.extend_from_slice(payload);
        out
    }

    fn temp_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "crucible-identity-{label}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn manifest_digest_reads_safetensors_headers_only_and_follows_symlinks_canonically() {
        let dir_a = temp_dir("manifest-a");
        let dir_b = temp_dir("manifest-b");
        let blobs = temp_dir("manifest-blobs");

        let cfg = br#"{"model_type":"qwen4"}"#;
        let hdr = r#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let st_one = make_safetensors(hdr, &[1, 2, 3, 4]);
        let st_two = make_safetensors(hdr, &[9, 9, 9, 9]);

        fs::write(dir_a.join("config.json"), cfg).unwrap();
        fs::write(dir_a.join("model.safetensors"), &st_one).unwrap();

        // dir_b uses symlinks pointing to differently named blobs AND different tensor payload bytes of equal length:
        // Tier 1 manifest hashes only canonical relative names + safetensors header, reading zero weight bytes!
        let blob_cfg = blobs.join("blob_cfg_opaque_name");
        let blob_st = blobs.join("blob_st_opaque_name");
        fs::write(&blob_cfg, cfg).unwrap();
        fs::write(&blob_st, &st_two).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&blob_cfg, dir_b.join("config.json")).unwrap();
            std::os::unix::fs::symlink(&blob_st, dir_b.join("model.safetensors")).unwrap();
        }
        #[cfg(not(unix))]
        {
            fs::write(dir_b.join("config.json"), cfg).unwrap();
            fs::write(dir_b.join("model.safetensors"), &st_two).unwrap();
        }

        let ma = compute_manifest_digest(&dir_a).unwrap();
        let mb = compute_manifest_digest(&dir_b).unwrap();
        assert_eq!(ma.format, "safetensors");
        assert_eq!(ma.shard_count, 1);
        assert_eq!(ma.total_bytes, st_one.len() as u64);
        assert_eq!(ma.manifest_sha256, mb.manifest_sha256);
        assert_eq!(ma.shards[0].name, "model.safetensors");
        assert_eq!(mb.shards[0].name, "model.safetensors");

        // Changing the header must change manifest_sha256.
        let st_diff_hdr = make_safetensors(r#"{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#, &[1, 2, 3, 4]);
        fs::write(dir_a.join("model.safetensors"), &st_diff_hdr).unwrap();
        let mc = compute_manifest_digest(&dir_a).unwrap();
        assert_ne!(mc.manifest_sha256, ma.manifest_sha256);

        let _ = fs::remove_dir_all(&dir_a);
        let _ = fs::remove_dir_all(&dir_b);
        let _ = fs::remove_dir_all(&blobs);
    }

    #[test]
    fn non_safetensors_shard_hashes_first_1_mib_and_respects_pack_format() {
        let dir = temp_dir("non-st");
        fs::write(dir.join("crucible_pack.json"), br#"{"format":"exl3-sc"}"#).unwrap();
        let mut payload = vec![0xABu8; (1024 * 1024) + 64];
        fs::write(dir.join("weights.exl3"), &payload).unwrap();
        let m1 = compute_manifest_digest(&dir).unwrap();
        assert_eq!(m1.format, "exl3-sc");
        assert_eq!(m1.shard_count, 1);
        assert_eq!(m1.total_bytes, payload.len() as u64);

        // Mutating bytes past 1 MiB keeps Tier 1 manifest identical (zero reads beyond 1 MiB).
        payload[1024 * 1024 + 10] = 0x55;
        fs::write(dir.join("weights.exl3"), &payload).unwrap();
        let m2 = compute_manifest_digest(&dir).unwrap();
        assert_eq!(m1.manifest_sha256, m2.manifest_sha256);

        // Mutating a byte inside the first 1 MiB changes the Tier 1 manifest.
        payload[100] = 0x11;
        fs::write(dir.join("weights.exl3"), &payload).unwrap();
        let m3 = compute_manifest_digest(&dir).unwrap();
        assert_ne!(m1.manifest_sha256, m3.manifest_sha256);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tier2_cache_round_trip_mode_0600_and_stat_invalidation() {
        let dir = temp_dir("cache");
        let cache_dir = temp_dir("cache-home");
        let cache_file = cache_dir.join("weights-digest-v1.json");
        let st = make_safetensors(r#"{"t":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#, &[1, 2, 3, 4, 5, 6, 7, 8]);
        fs::write(dir.join("model.safetensors"), &st).unwrap();
        let expected_sha = hex_lower(&Sha256::digest(&st));

        // 1. Cold start without auto_full_digest returns Idle ("not_computed") and sha256: None.
        let s1 = IdentityState::new_with_options(&dir, Some(cache_file.clone()), 1.25, Value::Dict(Dict::new()), false);
        assert_eq!(s1.status(), DigestStatus::Idle);
        assert_eq!(s1.status().as_str(), "not_computed");
        assert_eq!(s1.sha256(), None);

        // 2. Single-flight trigger computes full SHA-256 and writes mode 0600 cache file.
        assert!(s1.trigger_full_digest());
        let deadline = Instant::now() + Duration::from_secs(5);
        while s1.status() == DigestStatus::Running && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(s1.status(), DigestStatus::Ready);
        assert_eq!(s1.sha256().as_deref(), Some(expected_sha.as_str()));
        assert!(!s1.trigger_full_digest(), "already ready must not re-spawn");
        s1.stop();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&cache_file).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "cache file must be mode 0600");
        }

        // 3. Second startup hits Tier 2 cache immediately without spawning background work.
        let s2 = IdentityState::new_with_options(&dir, Some(cache_file.clone()), 0.5, Value::Dict(Dict::new()), false);
        assert_eq!(s2.status(), DigestStatus::Cached);
        assert_eq!(s2.status().as_str(), "cached");
        assert_eq!(s2.sha256().as_deref(), Some(expected_sha.as_str()));

        // 4. Replacing shard with a new inode (same size & header, different payload) invalidates stat fingerprint.
        let st_mod = make_safetensors(r#"{"t":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#, &[8, 7, 6, 5, 4, 3, 2, 1]);
        let tmp_st = dir.join("model.safetensors.new");
        fs::write(&tmp_st, &st_mod).unwrap();
        fs::rename(&tmp_st, dir.join("model.safetensors")).unwrap();
        let s3 = IdentityState::new_with_options(&dir, Some(cache_file.clone()), 0.5, Value::Dict(Dict::new()), false);
        assert_eq!(s3.status(), DigestStatus::Idle, "inode/mtime change must invalidate Tier 2 cache");
        assert_eq!(s3.sha256(), None);

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn single_flight_concurrency_and_clean_shutdown_stop() {
        let dir = temp_dir("single-flight");
        let cache_file = dir.join(".cache_out.json");
        // Write a 4 MiB shard so multiple threads race on trigger_full_digest.
        let payload = vec![0x42u8; 4 * 1024 * 1024];
        let st = make_safetensors(r#"{"a":{"dtype":"U8","shape":[4194304],"data_offsets":[0,4194304]}}"#, &payload);
        fs::write(dir.join("model.safetensors"), &st).unwrap();

        let state = Arc::new(IdentityState::new_with_options(
            &dir,
            Some(cache_file),
            0.2,
            Value::Dict(Dict::new()),
            false,
        ));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let spawns: usize = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let st = state.clone();
                    let b = barrier.clone();
                    scope.spawn(move || {
                        b.wait();
                        usize::from(st.trigger_full_digest())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!(spawns, 1, "exactly one thread must win single-flight CAS");
        state.stop();
        assert!(matches!(state.status(), DigestStatus::Idle | DigestStatus::Ready));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hostile_checkpoints_fail_closed_or_skip_cycles_and_dangling_links() {
        // 1. Truncated safetensors (< 8 bytes) fails closed.
        let trunc = temp_dir("hostile-trunc");
        fs::write(trunc.join("bad.safetensors"), [1, 2, 3]).unwrap();
        assert!(compute_manifest_digest(&trunc).is_err());
        let _ = fs::remove_dir_all(&trunc);

        // 2. Oversized safetensors header length fails closed without allocating.
        let huge = temp_dir("hostile-huge");
        let mut raw = Vec::new();
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        raw.extend_from_slice(b"{}");
        fs::write(huge.join("huge.safetensors"), &raw).unwrap();
        assert!(compute_manifest_digest(&huge).is_err());
        let _ = fs::remove_dir_all(&huge);

        // 3. Dangling symlink and directory symlink loop terminate cleanly.
        let cyc = temp_dir("hostile-cycle");
        fs::write(cyc.join("config.json"), br#"{"model_type":"qwen4"}"#).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(cyc.join("nonexistent"), cyc.join("dangling.safetensors")).unwrap();
            std::os::unix::fs::symlink(&cyc, cyc.join("loop_dir")).unwrap();
        }
        let m = compute_manifest_digest(&cyc).unwrap();
        assert_eq!(m.shard_count, 0);
        let _ = fs::remove_dir_all(&cyc);
    }

    #[test]
    fn full_digest_rejects_zero_shards_fifo_swap_and_mutated_shard() {
        // 1. 0-shard checkpoint: trigger_full_digest returns false and never hashes "" (e3b0c442...).
        let empty = temp_dir("zero-shards");
        let empty_cache = empty.join(".cache.json");
        fs::write(empty.join("config.json"), br#"{"model_type":"qwen4"}"#).unwrap();
        let st_empty =
            IdentityState::new_with_options(&empty, Some(empty_cache.clone()), 0.1, Value::Dict(Dict::new()), false);
        assert!(!st_empty.trigger_full_digest(), "0-shard checkpoint must not spawn full digest");
        assert_eq!(st_empty.status(), DigestStatus::Idle);
        assert_eq!(st_empty.status().as_str(), "not_computed");
        assert_eq!(st_empty.sha256(), None);
        assert!(!empty_cache.exists());
        let _ = fs::remove_dir_all(&empty);

        // 2. Shard swapped with a FIFO before trigger_full_digest: must fail fast (never block) and not cache.
        #[cfg(unix)]
        {
            use std::ffi::CString;
            use std::os::unix::ffi::OsStrExt;

            let fifo_dir = temp_dir("fifo-swap");
            let fifo_cache = fifo_dir.join(".cache.json");
            let shard_path = fifo_dir.join("model.safetensors");
            let st_bytes = make_safetensors(r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#, &[1, 2, 3, 4]);
            fs::write(&shard_path, &st_bytes).unwrap();
            let state = IdentityState::new_with_options(
                &fifo_dir,
                Some(fifo_cache.clone()),
                0.1,
                Value::Dict(Dict::new()),
                false,
            );
            fs::remove_file(&shard_path).unwrap();
            let cpath = CString::new(shard_path.as_os_str().as_bytes()).unwrap();
            // SAFETY: valid NUL-terminated path passed to mkfifo.
            assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);

            assert!(state.trigger_full_digest());
            let deadline = Instant::now() + Duration::from_millis(500);
            while state.status() == DigestStatus::Running && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if state.status() == DigestStatus::Running {
                // Unblock a blocking open before panicking so the test runner never hangs.
                let _unblock = OpenOptions::new().write(true).open(&shard_path);
                state.stop();
                let _ = fs::remove_dir_all(&fifo_dir);
                panic!("FIFO swap blocked stream_full_sha256 open");
            }
            assert_eq!(state.status(), DigestStatus::Failed);
            assert_eq!(state.sha256(), None);
            assert!(!fifo_cache.exists());
            state.stop();
            let _ = fs::remove_dir_all(&fifo_dir);
        }

        // 3. Shard replaced with same-size different-content file before trigger_full_digest:
        //    must detect fingerprint mismatch, fail, and NEVER poison Tier 2 cache.
        let mut_dir = temp_dir("mut-swap");
        let mut_cache = mut_dir.join(".cache.json");
        let shard_path = mut_dir.join("model.safetensors");
        let st1 = make_safetensors(r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#, &[1, 2, 3, 4]);
        let st2 = make_safetensors(r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#, &[9, 9, 9, 9]);
        fs::write(&shard_path, &st1).unwrap();
        let state =
            IdentityState::new_with_options(&mut_dir, Some(mut_cache.clone()), 0.1, Value::Dict(Dict::new()), false);
        let replacement = mut_dir.join("model.safetensors.new");
        fs::write(&replacement, &st2).unwrap();
        fs::rename(&replacement, &shard_path).unwrap();

        assert!(state.trigger_full_digest());
        let deadline = Instant::now() + Duration::from_secs(5);
        while state.status() == DigestStatus::Running && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(state.status(), DigestStatus::Failed, "mutated shard must fail instead of poisoning cache");
        assert_eq!(state.sha256(), None);
        assert!(!mut_cache.exists(), "mutated shard must never write Tier 2 cache");
        state.stop();
        let _ = fs::remove_dir_all(&mut_dir);
    }

    #[test]
    fn bounded_reads_reject_symlinks_and_oversize_and_stop_blocks_late_triggers() {
        let dir = temp_dir("m3-h2");
        let real = dir.join("real.json");
        fs::write(&real, b"0123456789").unwrap();
        // Exact limit passes; limit - 1 fails closed.
        assert_eq!(read_bounded_exact(&real, 10, true).unwrap(), b"0123456789");
        assert!(read_bounded_exact(&real, 9, true).is_err());

        // Cache reads use nofollow=true and reject symlinks via O_NOFOLLOW.
        #[cfg(unix)]
        {
            let link = dir.join("link.json");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(read_bounded_exact(&link, 10, true).is_err());
            assert_eq!(read_bounded_exact(&link, 10, false).unwrap(), b"0123456789");
        }

        // H2: stop() followed by trigger_full_digest() never spawns or leaks a worker handle.
        let shard = make_safetensors(r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#, &[1, 2, 3, 4]);
        fs::write(dir.join("model.safetensors"), &shard).unwrap();
        let state = IdentityState::new_with_options(&dir, None, 0.1, Value::Dict(Dict::new()), false);
        state.stop();
        assert!(!state.trigger_full_digest());
        assert!(state.worker.lock().unwrap().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn safetensors_header_cap_accepts_65mib_and_rejects_over_100mib() {
        let ok_dir = temp_dir("hdr-65mib");
        let ok_len: u64 = 65 * 1024 * 1024;
        let ok_path = ok_dir.join("model.safetensors");
        let mut f = File::create(&ok_path).unwrap();
        f.write_all(&ok_len.to_le_bytes()).unwrap();
        f.set_len(8 + ok_len).unwrap();
        drop(f);
        let (got_len, hdr, _) = read_safetensors_header(&ok_path).expect("65 MiB safetensors header must succeed");
        assert_eq!(got_len, ok_len);
        assert_eq!(hdr.len() as u64, ok_len);
        let manifest = compute_manifest_digest(&ok_dir).expect("manifest digest must accept 65 MiB header");
        assert_eq!(manifest.shard_count, 1);
        let _ = fs::remove_dir_all(&ok_dir);

        let over_dir = temp_dir("hdr-over-100mib");
        let over_len: u64 = (100 * 1024 * 1024) + 1;
        let over_path = over_dir.join("model.safetensors");
        let mut f2 = File::create(&over_path).unwrap();
        f2.write_all(&over_len.to_le_bytes()).unwrap();
        f2.set_len(8 + over_len).unwrap();
        drop(f2);
        assert!(read_safetensors_header(&over_path).is_err(), "> 100 MiB header must fail closed");
        assert!(compute_manifest_digest(&over_dir).is_err(), "> 100 MiB header must fail manifest digest");
        let _ = fs::remove_dir_all(&over_dir);
    }
}
