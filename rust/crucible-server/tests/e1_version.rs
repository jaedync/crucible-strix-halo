//! E1 mirror tests of server/version.py (rust/crucible-server/src/version.rs). Python original: tests/test_version.py
//! (the repository-level tests). The fixture folders live under CARGO_TARGET_TMPDIR.
use crucible_server::version::{
    binary_version_from, embedded_version, git_commit, read_version, root, server_version, UNKNOWN,
};
use std::path::{Path, PathBuf};
use std::process::Command;

/// A fresh, empty fixture folder (pytest's tmp_path).
fn tmp_path(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("e1_version").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// tests/test_version.py::test_version_file_is_plain_numbers_without_v
#[test]
fn version_file_is_plain_numbers_without_v() {
    let text = std::fs::read_to_string(root().join("VERSION")).unwrap();
    let body = text.strip_suffix('\n').unwrap_or(&text);
    let parts: Vec<&str> = body.split('.').collect();
    assert_eq!(parts.len(), 3, "{text:?}");
    assert_eq!(parts[0], "0");
    assert!(parts[1..].iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())), "{text:?}");
    assert_eq!(server_version(), body);
}

/// tests/test_version.py::test_read_version_reads_the_file
#[test]
fn version_read_version_reads_the_file() {
    let dir = tmp_path("reads");
    std::fs::write(dir.join("VERSION"), "0.22.2\n").unwrap();
    assert_eq!(read_version(&dir), "0.22.2");
}

/// tests/test_version.py::test_read_version_without_a_valid_file_is_unknown
#[test]
fn version_read_version_without_a_valid_file_is_unknown() {
    let dir = tmp_path("unknown");
    assert_eq!(read_version(&dir), UNKNOWN);
    std::fs::write(dir.join("VERSION"), "v0.22.2 beta\n").unwrap();
    assert_eq!(read_version(&dir), "unknown");
}

#[test]
fn version_binary_version_from_falls_back_to_embedded_when_file_missing() {
    let dir = tmp_path("relocated");
    assert_eq!(read_version(&dir), UNKNOWN);
    assert_ne!(embedded_version(), UNKNOWN);
    assert_eq!(binary_version_from(&dir), embedded_version());
    std::fs::write(dir.join("VERSION"), "0.99.1\n").unwrap();
    assert_eq!(binary_version_from(&dir), "0.99.1");
}

/// tests/test_version.py::test_git_commit_of_a_checkout
#[test]
fn version_git_commit_of_a_checkout() {
    let dir = tmp_path("checkout");
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(args)
            .env_clear()
            .envs([
                ("GIT_AUTHOR_NAME", "t"),
                ("GIT_AUTHOR_EMAIL", "t@t"),
                ("GIT_COMMITTER_NAME", "t"),
                ("GIT_COMMITTER_EMAIL", "t@t"),
                ("PATH", "/usr/bin:/bin"),
            ])
            .env("HOME", &dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    };
    git(&["init", "-q"]);
    git(&["commit", "-q", "--allow-empty", "-m", "x"]);
    let sha = git(&["rev-parse", "HEAD"]);
    let commit = git_commit(&dir).expect("a commit");
    assert!(sha.starts_with(&commit));
    assert!((7..=12).contains(&commit.len()));
    let _ = std::fs::remove_dir_all(&dir);
}

/// tests/test_version.py::test_git_commit_is_none_without_a_checkout_of_its_own
#[test]
fn version_git_commit_is_none_without_a_checkout_of_its_own() {
    let dir = tmp_path("no_checkout");
    assert_eq!(git_commit(&dir), None);
}
