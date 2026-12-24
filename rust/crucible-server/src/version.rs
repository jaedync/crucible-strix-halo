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

fn valid_commit(raw: &str) -> Option<String> {
    let commit = raw.trim();
    let ok =
        (7..=40).contains(&commit.len()) && commit.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    ok.then(|| commit.to_string())
}

/// Optional compile-time git SHA (`CRUCIBLE_GIT_SHA`), validated to 7..=40 lowercase hex chars.
pub fn embedded_commit() -> Option<String> {
    option_env!("CRUCIBLE_GIT_SHA").and_then(valid_commit)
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
    let stdout = String::from_utf8(out.stdout).ok()?;
    valid_commit(&stdout)
}

pub fn server_version() -> String {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(binary_version).clone()
}

/// Prefer compile-time embedded `CRUCIBLE_GIT_SHA` over a local `.git` lookup so a release binary
/// is never shadowed by a local checkout.
pub fn resolve_commit(embedded: Option<String>, git: Option<String>) -> Option<String> {
    embedded.or(git)
}

pub fn server_commit() -> Value {
    static C: OnceLock<Option<String>> = OnceLock::new();
    C.get_or_init(|| {
        let embedded = embedded_commit();
        let git = if embedded.is_none() { git_commit(&root()) } else { None };
        resolve_commit(embedded, git)
    })
    .clone()
    .map(Value::Str)
    .unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_commit_accepts_7_to_40_lowercase_hex_only() {
        assert_eq!(valid_commit("5f1909b").as_deref(), Some("5f1909b"));
        assert_eq!(valid_commit("  5f1909b12 \n").as_deref(), Some("5f1909b12"));
        assert_eq!(valid_commit(&"a".repeat(40)).as_deref(), Some("a".repeat(40).as_str()));
        assert_eq!(valid_commit("123456"), None);
        assert_eq!(valid_commit(&"a".repeat(41)), None);
        assert_eq!(valid_commit("5F1909B"), None);
        assert_eq!(valid_commit("5f1909g"), None);
        assert_eq!(valid_commit(""), None);
    }

    #[test]
    fn resolve_commit_prefers_embedded_over_git_and_falls_back_to_git() {
        let embedded = Some("0123456789abcdef0123456789abcdef01234567".to_string());
        let git = Some("abcdef012".to_string());
        assert_eq!(resolve_commit(embedded.clone(), git.clone()), embedded);
        assert_eq!(resolve_commit(embedded.clone(), None), embedded);
        assert_eq!(resolve_commit(None, git.clone()), git);
        assert_eq!(resolve_commit(None, None), None);
    }
}
