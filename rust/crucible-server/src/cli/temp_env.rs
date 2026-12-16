//! Startup guard for `TMPDIR`, `TEMP`, and `TMP` (GitHub Issue #17).
//!
//! ROCm/HIP reads these environment variables during runtime initialization (for example
//! `hipStreamCreateWithFlags`). Exporting `TEMP=1.0` (a sampling-temperature shell variable) or any
//! non-directory / inaccessible path causes a misleading `HIP error out of memory`. Failing fast
//! before HIP initialization gives an explicit, actionable diagnostic without hiding user typos.
use std::ffi::{CString, OsStr, OsString};
use std::io::ErrorKind;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

/// Environment variables checked in standard POSIX/ROCm precedence order.
pub const TEMP_ENV_VARS: [&str; 3] = ["TMPDIR", "TEMP", "TMP"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TempDirFault {
    DoesNotExist,
    NotADirectory,
    NotAccessible,
    InvalidPath,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TempEnvProblem {
    pub var: &'static str,
    pub value: String,
    pub fault: TempDirFault,
}

impl TempEnvProblem {
    pub fn describe(&self) -> String {
        match self.fault {
            TempDirFault::DoesNotExist => format!("{}={:?} is not an existing directory", self.var, self.value),
            TempDirFault::NotADirectory => format!("{}={:?} is not a directory", self.var, self.value),
            TempDirFault::NotAccessible => {
                format!("{}={:?} is not a readable and writable directory", self.var, self.value)
            }
            TempDirFault::InvalidPath => format!("{}={:?} is not a valid directory path", self.var, self.value),
        }
    }
}

/// Format one or more temp-dir problems into a single actionable startup error.
pub fn format_temp_env_error(problems: &[TempEnvProblem]) -> String {
    let details: Vec<String> = problems.iter().map(TempEnvProblem::describe).collect();
    let vars: Vec<&str> = problems.iter().map(|p| p.var).collect();
    let unset_hint = format!("unset {}", vars.join(" "));
    let target = if problems.len() == 1 { "it" } else { "each variable" };
    format!(
        "{}; ROCm/HIP fails with a misleading out-of-memory error at hipStreamCreateWithFlags when TEMP, TMP, \
         or TMPDIR is invalid. Run `{unset_hint}` or set {target} to an existing writable directory.",
        details.join("; ")
    )
}

/// Check one variable's value relative to `cwd` using an injectable access predicate.
pub fn validate_temp_dir_in_with<F>(
    var: &'static str,
    value: &OsStr,
    cwd: &Path,
    is_accessible: F,
) -> Result<(), TempEnvProblem>
where
    F: Fn(&Path) -> bool,
{
    if value.is_empty() {
        return Ok(());
    }
    let display = value.to_string_lossy().into_owned();
    if value.as_bytes().contains(&0) {
        return Err(TempEnvProblem { var, value: display, fault: TempDirFault::InvalidPath });
    }
    let raw = Path::new(value);
    let resolved = if raw.is_absolute() { raw.to_path_buf() } else { cwd.join(raw) };
    match std::fs::metadata(&resolved) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(TempEnvProblem { var, value: display, fault: TempDirFault::NotADirectory });
            }
            if !is_accessible(&resolved) {
                return Err(TempEnvProblem { var, value: display, fault: TempDirFault::NotAccessible });
            }
            Ok(())
        }
        Err(err) => {
            let fault = match err.raw_os_error() {
                Some(libc::ENOTDIR) => TempDirFault::NotADirectory,
                Some(libc::ELOOP | libc::ENAMETOOLONG) => TempDirFault::InvalidPath,
                _ if err.kind() == ErrorKind::PermissionDenied => TempDirFault::NotAccessible,
                _ => TempDirFault::DoesNotExist,
            };
            Err(TempEnvProblem { var, value: display, fault })
        }
    }
}

/// Check one variable's value using an injectable access predicate against the current working directory.
pub fn validate_temp_dir_with<F>(var: &'static str, value: &OsStr, is_accessible: F) -> Result<(), TempEnvProblem>
where
    F: Fn(&Path) -> bool,
{
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
    validate_temp_dir_in_with(var, value, &cwd, is_accessible)
}

/// Check one variable's value relative to `cwd` against the live filesystem (`is_dir` + `R_OK | W_OK | X_OK`).
pub fn validate_temp_dir_os_in(var: &'static str, value: &OsStr, cwd: &Path) -> Result<(), TempEnvProblem> {
    validate_temp_dir_in_with(var, value, cwd, path_is_rwx)
}

/// Check one variable's value against the live filesystem (`is_dir` + `R_OK | W_OK | X_OK`).
pub fn validate_temp_dir_os(var: &'static str, value: &OsStr) -> Result<(), TempEnvProblem> {
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
    validate_temp_dir_os_in(var, value, &cwd)
}

fn path_is_rwx(path: &Path) -> bool {
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: cpath is a valid NUL-terminated path buffer; libc::access reads it without storing the pointer.
    unsafe { libc::access(cpath.as_ptr(), libc::R_OK | libc::W_OK | libc::X_OK) == 0 }
}

/// Validate `TMPDIR`, `TEMP`, and `TMP` relative to `cwd` using a caller-provided lookup function.
pub fn check_temp_env_os_in_with<F>(cwd: &Path, get: F) -> Result<(), String>
where
    F: Fn(&str) -> Option<OsString>,
{
    let mut problems = Vec::new();
    for var in TEMP_ENV_VARS {
        if let Some(val) = get(var) {
            if let Err(prob) = validate_temp_dir_os_in(var, &val, cwd) {
                problems.push(prob);
            }
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format_temp_env_error(&problems))
    }
}

/// Validate `TMPDIR`, `TEMP`, and `TMP` using a caller-provided lookup function.
pub fn check_temp_env_os_with<F>(get: F) -> Result<(), String>
where
    F: Fn(&str) -> Option<OsString>,
{
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("/"));
    check_temp_env_os_in_with(&cwd, get)
}

/// Validate `TMPDIR`, `TEMP`, and `TMP` from the current process environment.
pub fn check_process_temp_env() -> Result<(), String> {
    check_temp_env_os_with(|name| std::env::var_os(name))
}

/// Validate `TMPDIR`, `TEMP`, and `TMP` from a `Startup::env`-style lookup.
pub fn check_startup_temp_env<F>(get: F) -> Result<(), String>
where
    F: Fn(&str) -> Option<String>,
{
    check_temp_env_os_with(|name| get(name).map(OsString::from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("crucible-temp-env-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn unset_and_empty_values_are_accepted() {
        let env: HashMap<&str, String> = HashMap::new();
        assert!(check_startup_temp_env(|k| env.get(k).cloned()).is_ok());

        let empty: HashMap<&str, String> =
            [("TMPDIR", "".into()), ("TEMP", "".into()), ("TMP", "".into())].into_iter().collect();
        assert!(check_startup_temp_env(|k| empty.get(k).cloned()).is_ok());
    }

    #[test]
    fn valid_writable_directory_is_accepted() {
        let s = Scratch::new("valid");
        let dir = s.0.to_string_lossy().into_owned();
        let env: HashMap<&str, String> = [("TMPDIR", dir.clone()), ("TEMP", dir)].into_iter().collect();
        assert!(check_startup_temp_env(|k| env.get(k).cloned()).is_ok());
    }

    #[test]
    fn nonexistent_path_issue17_temp_1_0_fails_with_clear_error() {
        let err = check_startup_temp_env(|k| (k == "TEMP").then(|| "1.0".into())).unwrap_err();
        assert!(err.contains("TEMP=\"1.0\""), "got: {err}");
        assert!(err.contains("not an existing directory"), "got: {err}");
        assert!(err.contains("ROCm/HIP"), "got: {err}");
        assert!(err.contains("unset TEMP"), "got: {err}");
    }

    #[test]
    fn file_path_fails_as_not_a_directory() {
        let s = Scratch::new("file");
        let file = s.0.join("not_a_dir");
        std::fs::write(&file, b"hi").unwrap();
        let file_s = file.to_string_lossy().into_owned();
        let err = check_startup_temp_env(|k| (k == "TMP").then(|| file_s.clone())).unwrap_err();
        assert!(err.contains("TMP="), "got: {err}");
        assert!(err.contains("not a directory"), "got: {err}");
        assert!(err.contains("unset TMP"), "got: {err}");
    }

    #[test]
    fn inaccessible_directory_fails_with_injectable_check_and_real_permissions() {
        let s = Scratch::new("perm");
        let locked = s.0.join("locked");
        std::fs::create_dir(&locked).unwrap();

        let prob = validate_temp_dir_with("TMPDIR", locked.as_os_str(), |_| false).unwrap_err();
        assert_eq!(prob.fault, TempDirFault::NotAccessible);
        let msg = format_temp_env_error(&[prob]);
        assert!(msg.contains("TMPDIR="), "got: {msg}");
        assert!(msg.contains("readable and writable"), "got: {msg}");

        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } != 0 {
            for mode in [0o555, 0o000] {
                std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(mode)).unwrap();
                let res = validate_temp_dir_os("TEMP", locked.as_os_str());
                std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o700)).unwrap();
                let err = res.expect_err(&format!("mode {mode:o} must be rejected"));
                assert_eq!(err.fault, TempDirFault::NotAccessible);
            }
        }
    }

    #[test]
    fn multiple_invalid_variables_are_all_reported() {
        let s = Scratch::new("multi");
        let missing = s.0.join("does_not_exist").to_string_lossy().into_owned();
        let env: HashMap<&str, String> =
            [("TMPDIR", missing), ("TEMP", "1.0".into()), ("TMP", "".into())].into_iter().collect();
        let err = check_startup_temp_env(|k| env.get(k).cloned()).unwrap_err();
        assert!(err.contains("TMPDIR="), "got: {err}");
        assert!(err.contains("TEMP=\"1.0\""), "got: {err}");
        assert!(!err.contains("TMP="), "empty TMP should not be flagged: {err}");
        assert!(err.contains("unset TMPDIR TEMP"), "got: {err}");
    }

    #[test]
    fn embedded_nul_is_rejected() {
        let bad = OsStr::from_bytes(b"/tmp/bad\0dir");
        let prob = validate_temp_dir_os("TEMP", bad).unwrap_err();
        assert_eq!(prob.fault, TempDirFault::InvalidPath);
    }

    #[test]
    fn symlinks_enotdir_relative_cwd_and_non_utf8_are_handled() {
        let s = Scratch::new("edge");
        let sub = s.0.join("sub");
        std::fs::create_dir(&sub).unwrap();
        let file = s.0.join("plain");
        std::fs::write(&file, b"x").unwrap();

        let good_link = s.0.join("link_to_dir");
        std::os::unix::fs::symlink(&sub, &good_link).unwrap();
        assert!(validate_temp_dir_os("TEMP", good_link.as_os_str()).is_ok());

        let file_link = s.0.join("link_to_file");
        std::os::unix::fs::symlink(&file, &file_link).unwrap();
        assert_eq!(validate_temp_dir_os("TEMP", file_link.as_os_str()).unwrap_err().fault, TempDirFault::NotADirectory);

        let broken_link = s.0.join("broken_link");
        std::os::unix::fs::symlink(s.0.join("missing"), &broken_link).unwrap();
        assert_eq!(validate_temp_dir_os("TEMP", broken_link.as_os_str()).unwrap_err().fault, TempDirFault::DoesNotExist);

        let loop_a = s.0.join("loop_a");
        let loop_b = s.0.join("loop_b");
        std::os::unix::fs::symlink(&loop_b, &loop_a).unwrap();
        std::os::unix::fs::symlink(&loop_a, &loop_b).unwrap();
        assert_eq!(validate_temp_dir_os("TEMP", loop_a.as_os_str()).unwrap_err().fault, TempDirFault::InvalidPath);

        let through_file = file.join("child");
        assert_eq!(
            validate_temp_dir_os("TMP", through_file.as_os_str()).unwrap_err().fault,
            TempDirFault::NotADirectory
        );

        // Relative path resolves against the provided cwd, not the process cwd.
        assert!(check_temp_env_os_in_with(&s.0, |k| (k == "TMPDIR").then(|| OsString::from("sub"))).is_ok());
        assert!(check_temp_env_os_in_with(&s.0, |k| (k == "TMPDIR").then(|| OsString::from("missing_rel"))).is_err());

        // Non-UTF-8 bytes fail cleanly without panicking.
        let non_utf8 = OsStr::from_bytes(b"/nonexistent-\xff-dir");
        assert_eq!(validate_temp_dir_os("TEMP", non_utf8).unwrap_err().fault, TempDirFault::DoesNotExist);
    }

    #[test]
    fn run_main_fails_fast_when_temp_is_invalid_and_still_allows_help() {
        let s = Scratch::new("run-main");
        let mut startup = super::super::native::NativeStartup::new(vec![
            "crucible-server".into(),
            s.0.to_string_lossy().into_owned(),
        ]);
        startup.set_env_for_test("TEMP", "1.0");
        let flow = super::super::run::main(&mut startup);
        assert_eq!(flow, super::super::startup::Flow::Exit(2));

        let mut help_startup =
            super::super::native::NativeStartup::new(vec!["crucible-server".into(), "--help".into()]);
        help_startup.set_env_for_test("TEMP", "1.0");
        let help_flow = super::super::run::main(&mut help_startup);
        assert_eq!(help_flow, super::super::startup::Flow::Exit(0));
    }
}
