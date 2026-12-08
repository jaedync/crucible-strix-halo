//! server/version.py: the VERSION file at the repository root and the git commit.
use crucible_chat::Value;
use std::path::PathBuf;
use std::sync::OnceLock;

pub const UNKNOWN: &str = "unknown";

const EMBEDDED_VERSION: &str = include_str!("../../../VERSION");

/// Embedded compile-time version string from `VERSION` (trimmed, validated, or `UNKNOWN`).
pub fn embedded_version() -> &'static str {
    let t = EMBEDDED_VERSION.trim();
    let parts: Vec<&str> = t.split('.').collect();
    let ok =
        parts.len() == 3 && parts.iter().all(|p| (1..=6).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()));
    if ok {
        t
    } else {
        UNKNOWN
    }
}

/// Version for standalone binary output (`crucible --version`, `/v1/models`, `/version`, startup line):
/// reads `<root>/VERSION` if present, else falls back to the compile-time embedded `VERSION` so a relocated binary
/// never reports `unknown`.
pub fn binary_version_from(root: &std::path::Path) -> String {
    let v = read_version(root);
    if v != UNKNOWN {
        v
    } else {
        embedded_version().to_string()
    }
}

/// Version for standalone binary output (`crucible --version`): reads `<root>/VERSION` if present, else falls back to
/// the compile-time embedded `VERSION` so a relocated binary never prints `unknown`.
pub fn binary_version() -> String {
    binary_version_from(&root())
}

/// The normalized compile-time repository root (without reading the process environment).
pub fn compile_root() -> PathBuf {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(std::path::Path::parent)
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| manifest.join("../.."))
}

/// The repository root: CRUCIBLE_ROOT, else the folder of this source tree (a build from the checkout).
pub fn root() -> PathBuf {
    std::env::var_os("CRUCIBLE_ROOT").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(compile_root)
}

pub fn read_version(root: &std::path::Path) -> String {
    let Ok(text) = std::fs::read(root.join("VERSION")) else { return UNKNOWN.into() };
    let Ok(text) = String::from_utf8(text) else { return UNKNOWN.into() };
    if !text.is_ascii() {
        return UNKNOWN.into();
    }
    let t = crate::api::py_strip(&text);
    let parts: Vec<&str> = t.split('.').collect();
    let ok =
        parts.len() == 3 && parts.iter().all(|p| (1..=6).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()));
    if ok {
        t.to_string()
    } else {
        UNKNOWN.into()
    }
}

pub fn git_commit(root: &std::path::Path) -> Option<String> {
    if !root.join(".git").exists() {
        return None;
    }
    let out = std::process::Command::new("git")
        .args(["-C", &root.to_string_lossy(), "rev-parse", "--short=9", "HEAD"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let commit = String::from_utf8(out.stdout).ok()?.trim().to_string();
    let ok =
        (7..=40).contains(&commit.len()) && commit.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    ok.then_some(commit)
}

pub fn server_version() -> String {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(binary_version).clone()
}

pub fn server_commit() -> Value {
    static C: OnceLock<Option<String>> = OnceLock::new();
    C.get_or_init(|| git_commit(&root())).clone().map(Value::Str).unwrap_or(Value::Null)
}
