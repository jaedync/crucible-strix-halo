//! Pinned ROCm runtime detection and native Rust bootstrap (`crucible setup` / `crucible setup --check`).
//!
//! Mirrors `tools/crucible_cli/rocm.py` and `tools/crucible_cli/runtime.py` in pure Rust (`ureq` + `rustls` +
//! `flate2` `miniz_oxide`), embedding `tools/crucible_cli/runtime-pin.json` so `crucible setup` works with zero
//! Python and zero repo checkout (including immutable-`/usr` systems like Bazzite via `~/.local/share/crucible`).
use super::http_fetch::{self, build_agent, hex_digest, stream_to_writer};
use super::stage_swap;
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};
use flate2::read::DeflateDecoder;
use sha2::{Digest, Sha256};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub const EMBEDDED_RUNTIME_PIN_JSON: &str = include_str!("../../../../tools/crucible_cli/runtime-pin.json");
pub const RUNTIME_URL_ENV: &str = "CRUCIBLE_RUNTIME_URL";
pub const PRIVATE_DIR_NAME: &str = "rocm-runtime";
const CURRENT_MAJOR: u32 = 10;
const CURRENT_MINOR: u32 = 2;
const SONAME_MIN: u32 = 7;
const INFLATE_CHUNK_BYTES: usize = 256 * 1024;
const DISK_RESERVE_BYTES: u64 = 64 << 20;
const MAX_RUNTIME_META_BYTES: u64 = 64 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinMember {
    pub to: String,
    pub offset: u64,
    pub csize: u64,
    pub size: u64,
    pub method: u32,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimePin {
    pub rocm: String,
    pub hip: String,
    pub url: String,
    pub download_bytes: u64,
    pub disk_bytes: u64,
    pub members: Vec<PinMember>,
    pub licenses: Vec<PinMember>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetectedRuntime {
    pub root: Option<PathBuf>,
    pub lib: Option<PathBuf>,
    pub version: Option<String>,
    pub state: &'static str,  // "current" | "tested" | "other" | "unknown" | "none"
    pub source: &'static str, // "system" | "env" | "private" | "none"
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn safe_to(to: &str, top: &str) -> bool {
    if to.contains('\\') || to.contains('\0') {
        return false;
    }
    let parts: Vec<&str> = to.split('/').collect();
    parts.len() > 1 && parts[0] == top && parts.iter().all(|p| !p.is_empty() && *p != "." && *p != "..")
}

fn parse_u64(v: Option<&Value>) -> Option<u64> {
    match v {
        Some(Value::Int(i)) if *i >= 0 => Some(*i as u64),
        _ => None,
    }
}

fn parse_member(v: &Value, top: &str) -> Result<PinMember, String> {
    let to = v.get("to").and_then(Value::as_str).unwrap_or("");
    let method = parse_u64(v.get("method"))
        .and_then(|m| u32::try_from(m).ok())
        .ok_or_else(|| format!("bad method in pin entry {to:?}"))?;
    let sha256 = v.get("sha256").and_then(Value::as_str).unwrap_or("");
    let offset = parse_u64(v.get("offset")).ok_or_else(|| format!("bad offset in pin entry {to:?}"))?;
    let csize = parse_u64(v.get("csize")).ok_or_else(|| format!("bad csize in pin entry {to:?}"))?;
    let size = parse_u64(v.get("size")).ok_or_else(|| format!("bad size in pin entry {to:?}"))?;
    if !safe_to(to, top) || !matches!(method, 0 | 8) || !is_hex64(sha256) || size == 0 || csize == 0 {
        return Err(format!("invalid runtime pin entry: {to:?}"));
    }
    Ok(PinMember { to: to.to_string(), offset, csize, size, method, sha256: sha256.to_string() })
}

/// Parse and validate a `runtime-pin.json` document (requiring HTTPS URL unless `allow_insecure_local`).
pub fn parse_pin(json_text: &str) -> Result<RuntimePin, String> {
    parse_pin_with_local(json_text, false)
}

/// Same as [`parse_pin`], with opt-in localhost HTTP for tests.
pub fn parse_pin_with_local(json_text: &str, allow_insecure_local: bool) -> Result<RuntimePin, String> {
    let doc = pyjson::loads(json_text).map_err(|e| format!("cannot parse runtime pin JSON: {e}"))?;
    if !matches!(doc.get("format"), Some(Value::Int(1))) {
        return Err("runtime pin format must be 1".into());
    }
    let url = doc.get("url").and_then(Value::as_str).unwrap_or("").to_string();
    http_fetch::validate_url(&url, allow_insecure_local)?;
    let rocm = doc.get("rocm").and_then(Value::as_str).unwrap_or("").to_string();
    let hip = doc.get("hip").and_then(Value::as_str).unwrap_or("").to_string();
    let download_bytes = parse_u64(doc.get("download_bytes")).unwrap_or(0);
    let disk_bytes = parse_u64(doc.get("disk_bytes")).unwrap_or(0);
    let Some(Value::List(raw_members)) = doc.get("members") else {
        return Err("runtime pin missing members list".into());
    };
    if raw_members.is_empty() {
        return Err("runtime pin members list is empty".into());
    }
    let mut members = Vec::with_capacity(raw_members.len());
    for m in raw_members {
        members.push(parse_member(m, "lib")?);
    }
    let mut licenses = Vec::new();
    if let Some(Value::List(raw_lic)) = doc.get("licenses") {
        for m in raw_lic {
            licenses.push(parse_member(m, "licenses")?);
        }
    }
    Ok(RuntimePin { rocm, hip, url, download_bytes, disk_bytes, members, licenses })
}

/// Compute the deterministic `pin_sha256` matching `tools/crucible_cli/runtime.py::pin_id` via proper JSON escaping.
pub fn pin_id(pin: &RuntimePin) -> String {
    let rows: Vec<Value> = pin
        .members
        .iter()
        .chain(pin.licenses.iter())
        .map(|m| Value::List(vec![Value::str(&m.to), Value::str(&m.sha256), Value::Int(m.size as i64)]))
        .collect();
    let payload = Value::List(vec![Value::str(&pin.rocm), Value::str(&pin.hip), Value::List(rows)]);
    let serialized = pyjson::dumps_with(&payload, &DumpOptions::python(true)).expect("pin_id payload is JSON-safe");
    hex_digest(&Sha256::digest(serialized.as_bytes()))
}

/// Default user-writable private ROCm runtime directory (`$XDG_DATA_HOME/crucible/rocm-runtime` or
/// `$HOME/.local/share/crucible/rocm-runtime`). Returns `None` unless `XDG_DATA_HOME` or `HOME` is a non-empty
/// absolute path (never falls back to world-writable `/tmp`).
pub fn default_user_runtime_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let p = PathBuf::from(&xdg);
        if !xdg.is_empty() && p.is_absolute() {
            return Some(p.join("crucible").join(PRIVATE_DIR_NAME));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(&home);
        if !home.is_empty() && p.is_absolute() {
            return Some(p.join(".local/share/crucible").join(PRIVATE_DIR_NAME));
        }
    }
    None
}

fn private_runtime_base_candidates_with_user(
    repo_root: &Path,
    exe_path: Option<&Path>,
    dest_override: Option<&Path>,
    user_dir: Option<PathBuf>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |path: PathBuf| {
        if !dirs.contains(&path) {
            dirs.push(path);
        }
    };
    if let Some(dest) = dest_override {
        push_unique(dest.to_path_buf());
    }
    push_unique(repo_root.join(".crucible").join(PRIVATE_DIR_NAME));
    if let Some(parent) = exe_path.and_then(Path::parent).and_then(Path::parent) {
        push_unique(parent.join("share/crucible").join(PRIVATE_DIR_NAME));
    }
    if let Some(user_dir) = user_dir {
        push_unique(user_dir);
    }
    dirs
}

/// Candidate private ROCm runtime base directories in unified priority order for both `setup` and `serve`:
/// 1. explicit `dest_override` (e.g. `crucible setup --dest DIR`), if provided
/// 2. `<repo_root>/.crucible/rocm-runtime`
/// 3. `<exe_dir>/../share/crucible/rocm-runtime`
/// 4. `$XDG_DATA_HOME/crucible/rocm-runtime` (or `~/.local/share/crucible/rocm-runtime`) when absolute
pub fn private_runtime_base_candidates(
    repo_root: &Path,
    exe_path: Option<&Path>,
    dest_override: Option<&Path>,
) -> Vec<PathBuf> {
    private_runtime_base_candidates_with_user(repo_root, exe_path, dest_override, default_user_runtime_dir())
}

/// Candidate private ROCm runtime `lib/` directories in priority order (shared with [`private_runtime_base_candidates`]).
pub fn private_runtime_lib_candidates(repo_root: &Path, exe_path: Option<&Path>) -> Vec<PathBuf> {
    private_runtime_base_candidates(repo_root, exe_path, None)
        .into_iter()
        .map(|base| base.join("lib"))
        .collect()
}

/// True when `dir` holds a usable `libamdhip64.so.<major>[.<minor>...]` with `major >= SONAME_MIN`.
pub fn dir_has_usable_hip(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else { return false };
    entries.flatten().any(|e| {
        let name = e.file_name();
        let Some(s) = name.to_str() else { return false };
        hip_soname_major(s).is_some_and(|maj| maj >= SONAME_MIN) && e.path().is_file()
    })
}

fn hip_soname_major(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("libamdhip64.so.")?;
    let mut parts = rest.split('.');
    let major_str = parts.next()?;
    if major_str.is_empty() || !major_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if !parts.all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    major_str.parse::<u32>().ok()
}

fn version_from_hip_lib(name: &str) -> Option<&'static str> {
    let rest = name.strip_prefix("libamdhip64.so.")?;
    match rest {
        "7.17.26434" => Some("10.2"),
        "7.16.26385" => Some("10.1"),
        "7.2.53211" => Some("7.2.4"),
        _ => None,
    }
}

fn version_from_lib_dir(dir: &Path) -> Option<String> {
    let entries = fs::read_dir(dir).ok()?;
    for e in entries.flatten() {
        if let Some(s) = e.file_name().to_str().and_then(version_from_hip_lib) {
            if e.path().is_file() {
                return Some(s.to_string());
            }
        }
    }
    None
}

/// Classify a ROCm version string (`current` >= 10.2, else `other`).
pub fn classify_rocm_version(version: &str) -> &'static str {
    let mut parts = version.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty());
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else { return "other" };
    let Ok(minor) = parts.next().unwrap_or("0").parse::<u32>() else { return "other" };
    if major > CURRENT_MAJOR || (major == CURRENT_MAJOR && minor >= CURRENT_MINOR) {
        return "current";
    }
    "other"
}

fn runtime_from_lib_dir(dir: &Path, root: Option<PathBuf>, source: &'static str) -> Option<DetectedRuntime> {
    if !dir_has_usable_hip(dir) {
        return None;
    }
    let version = version_from_lib_dir(dir);
    let state = version.as_deref().map(classify_rocm_version).unwrap_or("unknown");
    Some(DetectedRuntime { root, lib: Some(dir.to_path_buf()), version, state, source })
}

/// Detect the active ROCm runtime in priority order: supported system `/opt/rocm`, supported `LD_LIBRARY_PATH`,
/// private Crucible runtime, then any remaining fallback.
pub fn detect_rocm(rocm_root: &Path, ld_library_path: Option<&str>, private_bases: &[PathBuf]) -> DetectedRuntime {
    detect_rocm_os(rocm_root, ld_library_path.map(std::ffi::OsStr::new), private_bases)
}

/// Same as [`detect_rocm`], splitting `LD_LIBRARY_PATH` on raw `b':'` bytes so non-UTF-8 entries do not hide later
/// valid ROCm directories.
pub fn detect_rocm_os(
    rocm_root: &Path,
    ld_library_path: Option<&std::ffi::OsStr>,
    private_bases: &[PathBuf],
) -> DetectedRuntime {
    use std::os::unix::ffi::OsStrExt;
    let mut fallback: Option<DetectedRuntime> = None;
    if let Ok(ver) = fs::read_to_string(rocm_root.join(".info/version")) {
        let ver = ver.trim().to_string();
        if !ver.is_empty() {
            let state = classify_rocm_version(&ver);
            let rt = DetectedRuntime {
                root: Some(rocm_root.to_path_buf()),
                lib: Some(rocm_root.join("lib")),
                version: Some(ver),
                state,
                source: "system",
            };
            if matches!(state, "current" | "tested") {
                return rt;
            }
            fallback = Some(rt);
        }
    } else if let Some(rt) = runtime_from_lib_dir(&rocm_root.join("lib"), Some(rocm_root.to_path_buf()), "system") {
        if matches!(rt.state, "current" | "tested") {
            return rt;
        }
        fallback = Some(rt);
    }

    if let Some(ld) = ld_library_path {
        for raw_entry in ld.as_bytes().split(|&b| b == b':').filter(|s| !s.is_empty()) {
            let dir = Path::new(std::ffi::OsStr::from_bytes(raw_entry));
            if let Some(rt) = runtime_from_lib_dir(dir, None, "env") {
                if matches!(rt.state, "current" | "tested") {
                    return rt;
                }
                if fallback.is_none() {
                    fallback = Some(rt);
                }
            }
        }
    }

    if let Some(rt) = select_private_runtime(private_bases.iter().map(|base| base.join("lib"))) {
        if matches!(rt.state, "current" | "tested") {
            return rt;
        }
        fallback.get_or_insert(rt);
    }
    fallback.unwrap_or(DetectedRuntime { root: None, lib: None, version: None, state: "none", source: "none" })
}

pub(super) fn effective_ids() -> (u32, u32) {
    // SAFETY: geteuid and getegid have no preconditions.
    unsafe { (libc::geteuid(), libc::getegid()) }
}

/// Pure metadata trust predicate for private ROCm runtime entries: owned by effective UID or root,
/// never world-writable, and group-writable only when owned by the caller's effective primary group (UPG).
pub(super) fn trusted_runtime_meta(uid: u32, gid: u32, mode: u32, euid: u32, egid: u32) -> bool {
    let owner_ok = uid == euid || uid == 0;
    let world_writable = (mode & 0o002) != 0;
    let foreign_group_writable = (mode & 0o020) != 0 && gid != egid;
    owner_ok && !world_writable && !foreign_group_writable
}

pub(super) fn is_trusted_runtime_dir(path: &Path, euid: u32, egid: u32) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| {
        !m.file_type().is_symlink()
            && m.file_type().is_dir()
            && trusted_runtime_meta(m.uid(), m.gid(), m.mode(), euid, egid)
    })
}

fn read_trusted_runtime_json(base: &Path, euid: u32, egid: u32) -> Option<String> {
    let meta_path = base.join("runtime.json");
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(&meta_path)
        .ok()?;
    let meta = f.metadata().ok()?;
    if !meta.file_type().is_file()
        || meta.len() > MAX_RUNTIME_META_BYTES
        || !trusted_runtime_meta(meta.uid(), meta.gid(), meta.mode(), euid, egid)
    {
        return None;
    }
    let mut raw = Vec::new();
    f.take(MAX_RUNTIME_META_BYTES + 1).read_to_end(&mut raw).ok()?;
    if raw.len() as u64 > MAX_RUNTIME_META_BYTES {
        return None;
    }
    String::from_utf8(raw).ok()
}

/// Detection and re-exec must prefer the same supported library over an earlier fallback.
pub(super) fn select_private_runtime(libs: impl Iterator<Item = PathBuf>) -> Option<DetectedRuntime> {
    let (euid, egid) = effective_ids();
    let mut fallback = None;
    for lib in libs {
        if !is_trusted_runtime_dir(&lib, euid, egid) {
            continue;
        }
        let root = lib.parent().map(Path::to_path_buf);
        if let Some(ref base) = root {
            if !is_trusted_runtime_dir(base, euid, egid) {
                continue;
            }
        }
        if !dir_has_usable_hip(&lib) {
            continue;
        }
        let version = root
            .as_ref()
            .and_then(|base| read_trusted_runtime_json(base, euid, egid))
            .and_then(|t| pyjson::loads(&t).ok())
            .and_then(|d| d.get("rocm").and_then(Value::as_str).map(str::to_string))
            .or_else(|| version_from_lib_dir(&lib));
        let state = version.as_deref().map(classify_rocm_version).unwrap_or("unknown");
        let rt = DetectedRuntime { root, lib: Some(lib), version, state, source: "private" };
        if matches!(state, "current" | "tested") {
            return Some(rt);
        }
        fallback.get_or_insert(rt);
    }
    fallback
}

/// Detect KFD GPU target architectures (e.g. `gfx1151`) from `<sysfs>/class/kfd/kfd/topology/nodes/*/properties`.
pub fn kfd_gfx_targets(sysfs_root: &Path) -> Vec<String> {
    let nodes = sysfs_root.join("class/kfd/kfd/topology/nodes");
    let Ok(entries) = fs::read_dir(&nodes) else { return vec![] };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let Ok(text) = fs::read_to_string(entry.path().join("properties")) else { continue };
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some("gfx_target_version") {
                if let Some(v) = parts.next().and_then(|s| s.parse::<u32>().ok()).filter(|&v| v > 0) {
                    let gfx = format!("gfx{}{:x}{:x}", v / 10000, (v / 100) % 100, v % 100);
                    if !out.contains(&gfx) {
                        out.push(gfx);
                    }
                }
            }
        }
    }
    out.sort();
    out
}

/// True when `base` already holds a complete verified installation of `pin`.
pub fn installed_ok(base: &Path, pin: &RuntimePin) -> bool {
    let (euid, egid) = effective_ids();
    if !is_trusted_runtime_dir(base, euid, egid) {
        return false;
    }
    let Some(text) = read_trusted_runtime_json(base, euid, egid) else {
        return false;
    };
    let Ok(doc) = pyjson::loads(&text) else { return false };
    if doc.get("pin_sha256").and_then(Value::as_str) != Some(pin_id(pin).as_str()) {
        return false;
    }
    for m in pin.members.iter().chain(pin.licenses.iter()) {
        let mut cur = base.to_path_buf();
        let parts: Vec<&str> = m.to.split('/').collect();
        for dir_seg in &parts[..parts.len().saturating_sub(1)] {
            cur.push(dir_seg);
            if !is_trusted_runtime_dir(&cur, euid, egid) {
                return false;
            }
        }
        let p = base.join(&m.to);
        let Ok(meta) = fs::symlink_metadata(&p) else { return false };
        if meta.file_type().is_symlink()
            || !meta.file_type().is_file()
            || meta.len() != m.size
            || !trusted_runtime_meta(meta.uid(), meta.gid(), meta.mode(), euid, egid)
        {
            return false;
        }
    }
    true
}

fn free_disk_bytes(dir: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: statvfs takes a NUL-terminated path and a valid out struct.
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(cpath.as_ptr(), &mut st) != 0 {
            return None;
        }
        Some(st.f_bavail.saturating_mul(st.f_frsize))
    }
}

fn runtime_meta_json(pin: &RuntimePin, file_count: usize) -> String {
    let mut dict = Dict::new();
    dict.insert("rocm".into(), Value::str(&pin.rocm));
    dict.insert("hip".into(), Value::str(&pin.hip));
    dict.insert("url".into(), Value::str(&pin.url));
    dict.insert("pin_sha256".into(), Value::str(pin_id(pin)));
    dict.insert("files".into(), Value::Int(file_count as i64));
    dict.insert("made_by".into(), Value::str("crucible setup"));
    pyjson::dumps_with(&Value::Dict(dict), &DumpOptions::python(true)).expect("runtime.json metadata is JSON-safe")
}

fn check_not_symlink_dir(path: &Path, label: &str) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlinked {label} {}", path.display()));
        }
        if !meta.file_type().is_dir() {
            return Err(format!("{label} {} is not a directory", path.display()));
        }
    }
    Ok(())
}

fn check_trusted_dest_dir(path: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!("refusing symlinked runtime destination {}", path.display()));
        }
        if !meta.file_type().is_dir() {
            return Err(format!("runtime destination {} is not a directory", path.display()));
        }
        let (euid, egid) = effective_ids();
        if !trusted_runtime_meta(meta.uid(), meta.gid(), meta.mode(), euid, egid) {
            return Err(format!(
                "refusing untrusted runtime destination {} (owner uid {} mode {:04o})",
                path.display(),
                meta.uid(),
                meta.mode() & 0o7777
            ));
        }
    }
    Ok(())
}

struct DirLockGuard {
    _lock: stage_swap::FlockFile,
}

impl DirLockGuard {
    fn acquire(parent: &Path, name: &str) -> Result<Self, String> {
        stage_swap::FlockFile::acquire(
            &parent.join(format!(".{name}.lock")),
            "lock file",
            &format!("another runtime install is already running in {}", parent.display()),
        )
        .map(|_lock| Self { _lock })
    }
}

fn ensure_staged_parent_dirs(stage: &Path, rel_to: &str) -> Result<(), String> {
    let mut cur = stage.to_path_buf();
    let parts: Vec<&str> = rel_to.split('/').collect();
    for dir_seg in &parts[..parts.len().saturating_sub(1)] {
        cur.push(dir_seg);
        if fs::symlink_metadata(&cur).is_err() {
            DirBuilder::new()
                .mode(0o755)
                .create(&cur)
                .map_err(|e| format!("mkdir {} failed: {e}", cur.display()))?;
        }
    }
    Ok(())
}

fn fetch_member(
    agent: &ureq::Agent,
    url: &str,
    stage: &Path,
    m: &PinMember,
    allow_insecure_local: bool,
) -> Result<(), String> {
    let part = stage.join(format!(".part.{}", stage_swap::random_hex_suffix()?));
    let dest = stage.join(&m.to);
    ensure_staged_parent_dirs(stage, &m.to)?;
    let end = m.offset.checked_add(m.csize).and_then(|v| v.checked_sub(1)).ok_or("offset overflow")?;
    let res = (|| -> Result<(), String> {
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .mode(0o600)
                .open(&part)
                .map_err(|e| format!("create {} failed: {e}", part.display()))?;
            let (_st, got) =
                stream_to_writer(agent, url, m.csize, Some((m.offset, end)), None, allow_insecure_local, &mut f)?;
            if got != m.csize {
                return Err(format!("{}: download stopped at {got} of {} bytes", m.to, m.csize));
            }
        }
        let src = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&part)
            .map_err(|e| format!("open {} failed: {e}", part.display()))?;
        let mut reader: Box<dyn Read> = if m.method == 8 { Box::new(DeflateDecoder::new(src)) } else { Box::new(src) };
        let is_so = dest.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(".so"));
        let mode = if is_so { 0o755 } else { 0o644 };
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .mode(mode)
            .open(&dest)
            .map_err(|e| format!("create {} failed: {e}", dest.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; INFLATE_CHUNK_BYTES];
        let mut total: u64 = 0;
        loop {
            let n = reader.read(&mut buf).map_err(|e| format!("inflate {} failed: {e}", m.to))?;
            if n == 0 {
                break;
            }
            total = total.saturating_add(n as u64);
            if total > m.size {
                return Err(format!("{} exceeded pinned size ({} bytes)", m.to, m.size));
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| format!("write {} failed: {e}", dest.display()))?;
        }
        out.flush().map_err(|e| format!("flush {} failed: {e}", dest.display()))?;
        if total != m.size {
            return Err(format!("{} has {total} bytes, pin expects {} bytes", m.to, m.size));
        }
        let digest = hex_digest(&hasher.finalize());
        if digest != m.sha256 {
            return Err(format!("{}: SHA-256 mismatch (expected {}, got {digest})", m.to, m.sha256));
        }
        out.set_permissions(fs::Permissions::from_mode(mode))
            .map_err(|e| format!("chmod {} failed: {e}", dest.display()))?;
        Ok(())
    })();
    let _ = fs::remove_file(&part);
    res
}

fn write_staged_runtime_meta(stage: &Path, meta: &str) -> Result<(), String> {
    let path = stage.join("runtime.json");
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o644)
        .open(&path)
        .map_err(|e| format!("create runtime.json failed: {e}"))?;
    f.write_all(meta.as_bytes())
        .and_then(|()| f.set_permissions(fs::Permissions::from_mode(0o644)))
        .and_then(|()| f.sync_all())
        .map_err(|e| format!("write runtime.json failed: {e}"))
}

/// Download and verify every member of `pin` into `dest_base` atomically via `<dest_base>.new`.
pub fn install_pinned_runtime(
    dest_base: &Path,
    pin: &RuntimePin,
    url_override: Option<&str>,
    allow_insecure_local: bool,
    log: &mut dyn FnMut(&str),
) -> Result<String, String> {
    // Validate destination path before any network/URL work (reject "", "/", ".", "..", and trailing "/." or "/..").
    {
        use std::os::unix::ffi::OsStrExt;
        let raw = dest_base.as_os_str().as_bytes();
        let trimmed = match raw.iter().rposition(|&b| b != b'/') {
            Some(pos) => &raw[..=pos],
            None => b"",
        };
        if trimmed.is_empty()
            || trimmed == b"."
            || trimmed == b".."
            || trimmed.ends_with(b"/.")
            || trimmed.ends_with(b"/..")
        {
            return Err(format!("invalid runtime destination path: {}", dest_base.display()));
        }
    }
    let Some(name) = dest_base.file_name().and_then(|n| n.to_str()).filter(|n| !n.is_empty()) else {
        return Err(format!("invalid runtime destination path: {}", dest_base.display()));
    };
    let parent = match dest_base.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let dest_base_norm = parent.join(name);
    let dest_base = dest_base_norm.as_path();
    check_not_symlink_dir(parent, "parent directory")?;
    check_trusted_dest_dir(dest_base)?;
    if installed_ok(dest_base, pin) {
        return Ok(format!("already installed (ROCm {} in {})", pin.rocm, dest_base.display()));
    }
    let url = url_override.filter(|s| !s.is_empty()).unwrap_or(&pin.url);
    http_fetch::validate_url(url, allow_insecure_local)?;
    fs::create_dir_all(parent).map_err(|e| format!("mkdir {} failed: {e}", parent.display()))?;
    check_not_symlink_dir(parent, "parent directory")?;

    let _lock = DirLockGuard::acquire(parent, name)?;
    check_trusted_dest_dir(dest_base)?;
    stage_swap::recover_or_clean_dir(
        parent,
        dest_base,
        &format!("{name}.old."),
        &format!("{name}.new."),
        |cand| installed_ok(cand, pin),
    )?;
    if installed_ok(dest_base, pin) {
        return Ok(format!("already installed (ROCm {} in {})", pin.rocm, dest_base.display()));
    }

    let need = pin.disk_bytes.saturating_add(DISK_RESERVE_BYTES);
    if let Some(avail) = free_disk_bytes(parent) {
        if avail < need {
            return Err(format!(
                "not enough disk space for the runtime: {} MiB needed in {}",
                need / (1 << 20),
                parent.display()
            ));
        }
    }

    let stage = parent.join(format!("{name}.new.{}", stage_swap::random_hex_suffix()?));
    let old = parent.join(format!("{name}.old.{}", stage_swap::random_hex_suffix()?));
    DirBuilder::new()
        .mode(0o700)
        .create(&stage)
        .map_err(|e| format!("mkdir {} failed: {e}", stage.display()))?;

    let agent = build_agent(allow_insecure_local);
    let members: Vec<&PinMember> = pin.members.iter().chain(pin.licenses.iter()).collect();
    let res = (|| -> Result<(), String> {
        for (i, m) in members.iter().enumerate() {
            log(&format!("  [{}/{}] {} ({:.1} MiB)", i + 1, members.len(), m.to, m.csize as f64 / (1u64 << 20) as f64));
            fetch_member(&agent, url, &stage, m, allow_insecure_local)?;
        }
        let meta = runtime_meta_json(pin, members.len());
        write_staged_runtime_meta(&stage, &meta)?;
        check_trusted_dest_dir(dest_base)?;
        stage_swap::activate_dir_atomic(&stage, dest_base, &old)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    res?;
    Ok(format!("ROCm {} runtime installed in {}", pin.rocm, dest_base.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use flate2::write::DeflateEncoder;
    use flate2::Compression;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;

    #[test]
    fn regression_pin_method_must_fit_before_conversion() {
        for method in [1u64 << 32, (1u64 << 32) + 8] {
            let sha = "0".repeat(64);
            let json = format!(
                r#"{{"to":"lib/a.so","offset":0,"csize":1,"size":1,"method":{method},"sha256":"{sha}"}}"#
            );
            assert!(parse_member(&pyjson::loads(&json).unwrap(), "lib").is_err());
        }
    }

    #[test]
    fn regression_version_overflow_does_not_shift_patch_into_minor() {
        assert_eq!(classify_rocm_version("10.4294967296.3"), "other");
    }

    #[test]
    fn regression_hip_lookup_requires_library_files() {
        let dir = std::env::temp_dir().join(format!("crucible-hip-files-{}", std::process::id()));
        fs::create_dir_all(dir.join("libamdhip64.so.7.17.26434")).unwrap();
        std::os::unix::fs::symlink("missing", dir.join("libamdhip64.so.7")).unwrap();
        let usable = dir_has_usable_hip(&dir);
        let version = version_from_lib_dir(&dir);
        fs::remove_dir_all(dir).unwrap();
        assert!(!usable);
        assert_eq!(version, None);
    }

    #[test]
    fn regression_supported_private_runtime_precedes_unknown_fallback() {
        let dir = std::env::temp_dir().join(format!("crucible-hip-order-{}", std::process::id()));
        let bases = [dir.join("unknown"), dir.join("current")];
        for (base, suffix) in bases.iter().zip(["7", "7.17.26434"]) {
            fs::create_dir_all(base.join("lib")).unwrap();
            fs::write(base.join(format!("lib/libamdhip64.so.{suffix}")), b"").unwrap();
        }
        let system = dir.join("system");
        let detected = detect_rocm(&system, None, &bases);
        let candidates = bases.each_ref().map(|base| base.join("lib"));
        let ld_path =
            super::super::plugin_link::private_runtime_reexec_ld_path_with_candidates(None, &candidates, &system);
        fs::remove_dir_all(dir).unwrap();
        assert_eq!(detected.root.as_ref(), Some(&bases[1]));
        assert_eq!(detected.state, "current");
        assert_eq!(ld_path, detected.lib.map(PathBuf::into_os_string));
    }

    proptest! {
        #[test]
        fn prop_rocm_version_order(major in 0..15u32, minor in 0..20u32, patch in any::<u32>()) {
            let version = format!("{major}.{minor}.{patch}");
            prop_assert_eq!(classify_rocm_version(&version) == "current", (major, minor) >= (10, 2));
        }

        #[test]
        fn prop_hip_soname_numeric_segments(major in any::<u32>(), minor in any::<u16>()) {
            let name = format!("libamdhip64.so.{major}.{minor}");
            prop_assert_eq!(hip_soname_major(&name), Some(major));
            prop_assert_eq!(hip_soname_major(&(name + ".bak")), None);
        }
    }

    #[test]
    fn embedded_runtime_pin_parses_and_matches_python_pin_id() {
        let pin = parse_pin(EMBEDDED_RUNTIME_PIN_JSON).expect("parse embedded runtime-pin.json");
        assert_eq!(pin.rocm, "10.2");
        assert!(pin.url.starts_with("https://"));
        assert!(!pin.members.is_empty());
        assert!(pin.members.iter().any(|m| m.to == "lib/libamdhip64.so.7"));
        assert_eq!(pin_id(&pin), "f49ee07b8eea85d75ede6b9a83b47e95d668b9c21be358e027744ac3f6a6c75a");
    }

    #[test]
    fn runtime_meta_json_escapes_special_characters_and_parse_pin_rejects_http() {
        let bad = r#"{"format":1,"url":"http://evil.example/w.whl","rocm":"10.1","hip":"7.16","members":[{"to":"lib/a.so","offset":0,"csize":1,"size":1,"method":0,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]}"#;
        assert!(parse_pin(bad).is_err());

        let pin = RuntimePin {
            rocm: "10.1\"injected".into(),
            hip: "7.16".into(),
            url: "https://example.com/a\",\"pin_sha256\":\"fake".into(),
            download_bytes: 1,
            disk_bytes: 1,
            members: vec![],
            licenses: vec![],
        };
        let meta = runtime_meta_json(&pin, 1);
        let parsed = pyjson::loads(&meta).expect("valid escaped JSON");
        assert_eq!(parsed.get("pin_sha256").and_then(Value::as_str), Some(pin_id(&pin).as_str()));
        assert_eq!(parsed.get("rocm").and_then(Value::as_str), Some("10.1\"injected"));
    }

    #[test]
    fn kfd_and_rocm_classification() {
        assert_eq!(classify_rocm_version("10.2.0"), "current");
        assert_eq!(classify_rocm_version("10.3.0"), "current");
        assert_eq!(classify_rocm_version("11.0.0"), "current");
        assert_eq!(classify_rocm_version("10.1.0"), "other");
        assert_eq!(classify_rocm_version("7.2.4"), "other");
        assert_eq!(classify_rocm_version("6.4.0"), "other");
        assert_eq!(version_from_hip_lib("libamdhip64.so.7.17.26434"), Some("10.2"));
        assert_eq!(version_from_hip_lib("libamdhip64.so.7.16.26385"), Some("10.1"));
        assert_eq!(version_from_hip_lib("libamdhip64.so.7.2.53211"), Some("7.2.4"));
        assert_eq!(hip_soname_major("libamdhip64.so.7.17.26434"), Some(7));
        assert_eq!(hip_soname_major("libamdhip64.so.7.16.26385"), Some(7));
        assert_eq!(hip_soname_major("libamdhip64.so.7.bak"), None);

        let dir = std::env::temp_dir().join(format!("crucible-kfd-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let node = dir.join("class/kfd/kfd/topology/nodes/1");
        fs::create_dir_all(&node).unwrap();
        fs::write(node.join("properties"), "cpu_cores_count 0\ngfx_target_version 110501\n").unwrap();
        assert_eq!(kfd_gfx_targets(&dir), vec!["gfx1151"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_pinned_runtime_downloads_inflates_and_verifies_sha256() {
        let payload = b"FAKE_ELF_LIBAMDHIP64_PAYLOAD_BYTES_FOR_TEST".to_vec();
        let sha = hex_digest(&Sha256::digest(&payload));
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&payload).unwrap();
        let compressed = enc.finish().unwrap();

        let prefix = b"WHEEL_HEADER_PADDING";
        let offset = prefix.len() as u64;
        let mut wheel = Vec::new();
        wheel.extend_from_slice(prefix);
        wheel.extend_from_slice(&compressed);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let wheel_arc = Arc::new(wheel);
        let server = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut range = (0usize, 0usize);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                    if let Some((a, b)) = v.trim().split_once('-') {
                        range = (a.parse().unwrap_or(0), b.parse().unwrap_or(0));
                    }
                }
            }
            let slice = &wheel_arc[range.0..=range.1];
            let hdr = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                range.0,
                range.1,
                wheel_arc.len(),
                slice.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(slice);
        });

        let pin = RuntimePin {
            rocm: "10.2".into(),
            hip: "7.17.26434".into(),
            url: format!("http://127.0.0.1:{}/wheel.whl", addr.port()),
            download_bytes: compressed.len() as u64,
            disk_bytes: payload.len() as u64,
            members: vec![PinMember {
                to: "lib/libamdhip64.so.7".into(),
                offset,
                csize: compressed.len() as u64,
                size: payload.len() as u64,
                method: 8,
                sha256: sha,
            }],
            licenses: vec![],
        };

        let dir = std::env::temp_dir().join(format!("crucible-rocm-inst-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let dest = dir.join("rocm-runtime");
        let mut logs = Vec::new();
        let msg = install_pinned_runtime(&dest, &pin, None, true, &mut |s| logs.push(s.to_string())).unwrap();
        let _ = server.join();
        assert!(msg.contains("ROCm 10.2"), "msg={msg}");
        assert!(installed_ok(&dest, &pin));
        assert_eq!(fs::read(dest.join("lib/libamdhip64.so.7")).unwrap(), payload);

        // Idempotent second call hits already-installed without network.
        let msg2 = install_pinned_runtime(&dest, &pin, None, false, &mut |s| logs.push(s.to_string())).unwrap();
        assert!(msg2.contains("already installed"), "msg2={msg2}");

        let rt = detect_rocm(Path::new("/nonexistent-rocm"), None, std::slice::from_ref(&dest));
        assert_eq!(rt.source, "private");
        assert_eq!(rt.state, "current");

        // Invalid destination roots fail closed before any network access.
        for bad_dest in ["", "/", ".", "..", "/tmp/rocm/.", "/tmp/rocm/.."] {
            let err = install_pinned_runtime(Path::new(bad_dest), &pin, None, false, &mut |_| {}).unwrap_err();
            assert!(err.contains("invalid runtime destination path"), "bad_dest={bad_dest:?} err={err}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sec_h7_rejects_symlinked_dest_or_parent_and_uses_random_0700_stage_dir() {
        use std::os::unix::fs::MetadataExt;
        let payload = b"ROCM_H7_TEST_PAYLOAD".to_vec();
        let sha = hex_digest(&Sha256::digest(&payload));
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&payload).unwrap();
        let compressed = enc.finish().unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let compressed_arc = Arc::new(compressed.clone());
        let server = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            let end = compressed_arc.len() - 1;
            let hdr = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                compressed_arc.len(),
                compressed_arc.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&compressed_arc);
        });

        let pin = RuntimePin {
            rocm: "10.2".into(),
            hip: "7.17.26434".into(),
            url: format!("http://127.0.0.1:{}/wheel.whl", addr.port()),
            download_bytes: compressed.len() as u64,
            disk_bytes: payload.len() as u64,
            members: vec![PinMember {
                to: "lib/libamdhip64.so.7".into(),
                offset: 0,
                csize: compressed.len() as u64,
                size: payload.len() as u64,
                method: 8,
                sha256: sha,
            }],
            licenses: vec![],
        };

        let base = std::env::temp_dir().join(format!("crucible-rocm-h7-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. Symlinked dest_base fails closed before any network access.
        let real_target = base.join("real-target");
        fs::create_dir_all(&real_target).unwrap();
        let sym_dest = base.join("sym-dest");
        std::os::unix::fs::symlink(&real_target, &sym_dest).unwrap();
        let err_dest = install_pinned_runtime(&sym_dest, &pin, None, true, &mut |_| {}).unwrap_err();
        assert!(err_dest.contains("symlink"), "err_dest={err_dest}");

        // 2. Symlinked parent directory fails closed before any network access.
        let sym_parent = base.join("sym-parent");
        std::os::unix::fs::symlink(&real_target, &sym_parent).unwrap();
        let err_parent = install_pinned_runtime(&sym_parent.join("rocm-runtime"), &pin, None, true, &mut |_| {}).unwrap_err();
        assert!(err_parent.contains("symlink"), "err_parent={err_parent}");

        // 3. Staging dir uses a random non-PID suffix with mode 0o700 and a lock file in parent.
        let inst_parent = base.join("clean-parent");
        fs::create_dir_all(&inst_parent).unwrap();
        let dest = inst_parent.join("rocm-runtime");
        let predictable = format!("rocm-runtime.new.{}", std::process::id());
        let mut saw_stage = false;
        let mut stage_mode = 0u32;
        let mut stage_was_predictable = false;
        install_pinned_runtime(&dest, &pin, None, true, &mut |_| {
            for entry in fs::read_dir(&inst_parent).unwrap().flatten() {
                let fname = entry.file_name().to_string_lossy().into_owned();
                if fname.starts_with("rocm-runtime.new.") {
                    saw_stage = true;
                    stage_was_predictable = fname == predictable;
                    stage_mode = fs::symlink_metadata(entry.path()).unwrap().mode() & 0o777;
                }
            }
        })
        .unwrap();
        let _ = server.join();
        assert!(saw_stage, "expected staging directory in parent");
        assert!(!stage_was_predictable, "staging dir must not use predictable PID suffix");
        assert_eq!(stage_mode, 0o700, "staging dir mode must be 0o700, got {:04o}", stage_mode);
        assert_eq!(fs::metadata(dest.join("lib/libamdhip64.so.7")).unwrap().mode() & 0o777, 0o755);

        // 4. Parent lock file rejects concurrent runtime installation.
        let lock_guard = DirLockGuard::acquire(&inst_parent, "rocm-runtime").unwrap();
        let other_dest = inst_parent.join("rocm-runtime");
        fs::remove_dir_all(&other_dest).unwrap();
        let err_lock = install_pinned_runtime(&other_dest, &pin, None, true, &mut |_| {}).unwrap_err();
        assert!(err_lock.contains("already running"), "err_lock={err_lock}");
        drop(lock_guard);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sec_r1_h1_installed_ok_and_select_private_runtime_trust_checks() {
        let base = std::env::temp_dir().join(format!("crucible-rocm-r1-h1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let payload = b"TRUST_CHECK_LIB_PAYLOAD";
        let pin = RuntimePin {
            rocm: "10.2".into(),
            hip: "7.17.26434".into(),
            url: "https://example.invalid/wheel.whl".into(),
            download_bytes: payload.len() as u64,
            disk_bytes: payload.len() as u64,
            members: vec![PinMember {
                to: "lib/libamdhip64.so.7.17.26434".into(),
                offset: 0,
                csize: payload.len() as u64,
                size: payload.len() as u64,
                method: 0,
                sha256: hex_digest(&Sha256::digest(payload)),
            }],
            licenses: vec![],
        };
        let meta = runtime_meta_json(&pin, 1);

        // 1. Symlinked dest/lib -> attacker dir with size-matched file must fail installed_ok and install_pinned_runtime.
        let attacker_lib = base.join("attacker-lib");
        fs::create_dir_all(&attacker_lib).unwrap();
        fs::write(attacker_lib.join("libamdhip64.so.7.17.26434"), payload).unwrap();
        let sym_sub_dest = base.join("sym-sub-dest");
        fs::create_dir_all(&sym_sub_dest).unwrap();
        fs::set_permissions(&sym_sub_dest, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(sym_sub_dest.join("runtime.json"), &meta).unwrap();
        std::os::unix::fs::symlink(&attacker_lib, sym_sub_dest.join("lib")).unwrap();
        assert!(!installed_ok(&sym_sub_dest, &pin), "installed_ok must reject symlinked dest/lib");
        let err_sub = install_pinned_runtime(&sym_sub_dest, &pin, Some("http://127.0.0.1:1/x"), true, &mut |_| {})
            .unwrap_err();
        assert!(!err_sub.contains("already installed"), "must not accept symlinked dest/lib: {err_sub}");

        // 2. World-writable 0o777 dest must fail installed_ok and install_pinned_runtime.
        let open_dest = base.join("open-dest");
        fs::create_dir_all(open_dest.join("lib")).unwrap();
        fs::write(open_dest.join("runtime.json"), &meta).unwrap();
        fs::write(open_dest.join("lib/libamdhip64.so.7.17.26434"), payload).unwrap();
        fs::set_permissions(&open_dest, fs::Permissions::from_mode(0o777)).unwrap();
        assert!(!installed_ok(&open_dest, &pin), "installed_ok must reject 0o777 dest");
        let err_open = install_pinned_runtime(&open_dest, &pin, None, false, &mut |_| {}).unwrap_err();
        assert!(err_open.contains("untrusted") || err_open.contains("writable"), "err_open={err_open}");

        // 3. Oversized runtime.json (> 64 KiB) must fail installed_ok (L-2).
        let big_dest = base.join("big-meta-dest");
        fs::create_dir_all(big_dest.join("lib")).unwrap();
        fs::set_permissions(&big_dest, fs::Permissions::from_mode(0o700)).unwrap();
        fs::set_permissions(big_dest.join("lib"), fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(big_dest.join("lib/libamdhip64.so.7.17.26434"), payload).unwrap();
        let mut big_meta = meta.clone().into_bytes();
        big_meta.resize(64 * 1024 + 1, b' ');
        fs::write(big_dest.join("runtime.json"), &big_meta).unwrap();
        assert!(!installed_ok(&big_dest, &pin), "installed_ok must reject > 64 KiB runtime.json");

        // 4. select_private_runtime rejects symlinked or world-writable lib/ and root dirs.
        assert!(
            select_private_runtime([sym_sub_dest.join("lib")].into_iter()).is_none(),
            "select_private_runtime must reject symlinked lib/"
        );
        assert!(
            select_private_runtime([open_dest.join("lib")].into_iter()).is_none(),
            "select_private_runtime must reject world-writable root dir"
        );
        let open_lib_root = base.join("open-lib-root");
        fs::create_dir_all(open_lib_root.join("lib")).unwrap();
        fs::set_permissions(&open_lib_root, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(open_lib_root.join("lib/libamdhip64.so.7.17.26434"), payload).unwrap();
        fs::set_permissions(open_lib_root.join("lib"), fs::Permissions::from_mode(0o777)).unwrap();
        assert!(
            select_private_runtime([open_lib_root.join("lib")].into_iter()).is_none(),
            "select_private_runtime must reject world-writable lib/"
        );

        // 5. Pure metadata trust predicate rejects foreign owner, world-writable, and foreign-group-writable modes.
        assert!(trusted_runtime_meta(1000, 1000, 0o700, 1000, 1000));
        assert!(trusted_runtime_meta(0, 0, 0o755, 1000, 1000));
        assert!(trusted_runtime_meta(1000, 1000, 0o775, 1000, 1000));
        assert!(!trusted_runtime_meta(2000, 2000, 0o755, 1000, 1000));
        assert!(!trusted_runtime_meta(1000, 1000, 0o777, 1000, 1000));
        assert!(!trusted_runtime_meta(1000, 2000, 0o775, 1000, 1000));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ism1_q2_recover_missing_dest_from_old_or_new_without_network() {
        let base = std::env::temp_dir().join(format!("crucible-rocm-ism1-q2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let payload = b"ROCM_RECOVERY_PAYLOAD";
        let pin = RuntimePin {
            rocm: "10.2".into(),
            hip: "7.17.26434".into(),
            url: "https://127.0.0.1:1/unreachable.whl".into(),
            download_bytes: payload.len() as u64,
            disk_bytes: payload.len() as u64,
            members: vec![PinMember {
                to: "lib/libamdhip64.so.7.17.26434".into(),
                offset: 0,
                csize: payload.len() as u64,
                size: payload.len() as u64,
                method: 0,
                sha256: hex_digest(&Sha256::digest(payload)),
            }],
            licenses: vec![],
        };
        let meta = runtime_meta_json(&pin, 1);

        // 1. Missing dest + valid .old.<hex> + corrupt .new.<hex> -> recovers .old without network and prunes .new.
        let p1 = base.join("case-old");
        let old_dir = p1.join("rocm-runtime.old.aabbccdd");
        let bad_new = p1.join("rocm-runtime.new.11223344");
        fs::create_dir_all(old_dir.join("lib")).unwrap();
        fs::write(old_dir.join("runtime.json"), &meta).unwrap();
        fs::write(old_dir.join("lib/libamdhip64.so.7.17.26434"), payload).unwrap();
        fs::create_dir_all(&bad_new).unwrap();
        fs::write(bad_new.join("partial"), b"corrupt").unwrap();
        let dest1 = p1.join("rocm-runtime");
        let msg1 = install_pinned_runtime(&dest1, &pin, None, false, &mut |_| {})
            .expect("must recover valid .old without network");
        assert!(msg1.contains("already installed"), "msg1={msg1}");
        assert!(installed_ok(&dest1, &pin));
        assert!(!old_dir.exists());
        assert!(!bad_new.exists(), "stale invalid .new dir must be pruned");

        // 2. Missing dest + valid .new.<hex> + symlink .old.<hex> -> recovers .new and leaves symlink target untouched.
        let p2 = base.join("case-new");
        let new_dir = p2.join("rocm-runtime.new.55667788");
        let victim = base.join("victim-dir");
        fs::create_dir_all(&victim).unwrap();
        fs::write(victim.join("keep"), b"keep").unwrap();
        fs::create_dir_all(new_dir.join("lib")).unwrap();
        fs::write(new_dir.join("runtime.json"), &meta).unwrap();
        fs::write(new_dir.join("lib/libamdhip64.so.7.17.26434"), payload).unwrap();
        std::os::unix::fs::symlink(&victim, p2.join("rocm-runtime.old.deadbeef")).unwrap();
        let dest2 = p2.join("rocm-runtime");
        let msg2 = install_pinned_runtime(&dest2, &pin, None, false, &mut |_| {})
            .expect("must recover valid .new without network");
        assert!(msg2.contains("already installed"), "msg2={msg2}");
        assert!(installed_ok(&dest2, &pin));
        assert!(victim.join("keep").exists(), "symlink target must never be deleted");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ism1_q9_unified_private_runtime_order_matches_setup_and_serve() {
        let base = std::env::temp_dir().join(format!("crucible-rocm-ism1-q9-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let repo_root = base.join("repo");
        let exe_path = base.join("prefix/bin/crucible");
        let user_dir = base.join("user/rocm-runtime");
        let override_dir = base.join("custom/rocm-runtime");

        let bases = private_runtime_base_candidates_with_user(&repo_root, Some(&exe_path), None, Some(user_dir.clone()));
        assert_eq!(
            bases,
            vec![
                repo_root.join(".crucible/rocm-runtime"),
                base.join("prefix/share/crucible/rocm-runtime"),
                user_dir.clone(),
            ]
        );
        // Without override, setup base candidates and serve lib candidates match 1:1.
        let prod_bases = private_runtime_base_candidates(&repo_root, Some(&exe_path), None);
        let prod_libs = private_runtime_lib_candidates(&repo_root, Some(&exe_path));
        assert_eq!(prod_bases.iter().map(|b| b.join("lib")).collect::<Vec<_>>(), prod_libs);

        // Explicit --dest override goes first and deduplicates.
        let with_override = private_runtime_base_candidates_with_user(
            &repo_root,
            Some(&exe_path),
            Some(&override_dir),
            Some(user_dir.clone()),
        );
        assert_eq!(with_override[0], override_dir);
        let dedup = private_runtime_base_candidates_with_user(
            &repo_root,
            Some(&exe_path),
            Some(&user_dir),
            Some(user_dir.clone()),
        );
        assert_eq!(dedup.iter().filter(|p| **p == user_dir).count(), 1);

        // With two live runtimes (repo vs user), detect_rocm (setup) and private_runtime_reexec_ld_path (serve) pick identical lib.
        for rt_base in [&bases[0], &bases[2]] {
            fs::create_dir_all(rt_base.join("lib")).unwrap();
            fs::write(rt_base.join("lib/libamdhip64.so.7.17.26434"), b"hip").unwrap();
        }
        let system = base.join("no-system-rocm");
        let setup_rt = detect_rocm(&system, None, &bases);
        let serve_libs: Vec<PathBuf> = bases.iter().map(|b| b.join("lib")).collect();
        let serve_ld =
            super::super::plugin_link::private_runtime_reexec_ld_path_with_candidates(None, &serve_libs, &system);
        assert_eq!(setup_rt.root.as_ref(), Some(&bases[0]));
        assert_eq!(serve_ld, setup_rt.lib.map(PathBuf::into_os_string));

        let _ = fs::remove_dir_all(&base);
    }
}
