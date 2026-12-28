//! Native GitHub release update polling with 12-hour cache and interactive TTY prompt (zero OpenSSL, zero Python).
use super::http_fetch;
use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use ring::rand::{SecureRandom, SystemRandom};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use ureq::Agent;

pub const DEFAULT_RELEASES_API_URL: &str = "https://api.github.com/repos/jaedync/crucible-strix-halo/releases/latest";
pub const DEFAULT_RELEASE_URL_PREFIX: &str = "https://github.com/jaedync/crucible-strix-halo/releases/";
pub const DEFAULT_RELEASE_TAG_BASE: &str = "https://github.com/jaedync/crucible-strix-halo/releases/tag";
pub const CACHE_TTL_SECS: u64 = 12 * 3600;
const CHECK_TIMEOUT_SECS: u64 = 3;
const MAX_RELEASE_JSON_BYTES: u64 = 256 * 1024;
const USER_AGENT: &str = "crucible-native/1";

static PROCESS_CHECKED: AtomicBool = AtomicBool::new(false);

/// Mark that this process has already run its startup update check (prevents duplicate notices in `crucible serve`).
pub fn mark_process_checked() {
    PROCESS_CHECKED.store(true, Ordering::SeqCst);
}

/// True when this process already performed an update check.
pub fn process_already_checked() -> bool {
    PROCESS_CHECKED.load(Ordering::SeqCst)
}

/// Strict semantic version `vX.Y.Z` (or `X.Y.Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl SemVer {
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        let body = s.strip_prefix('v').unwrap_or(s);
        let mut parts = body.split('.');
        let a = parts.next()?;
        let b = parts.next()?;
        let c = parts.next()?;
        if parts.next().is_some() {
            return None;
        }
        for p in [a, b, c] {
            if p.is_empty() || p.len() > 6 || !p.bytes().all(|ch| ch.is_ascii_digit()) {
                return None;
            }
        }
        Some(Self {
            major: a.parse().ok()?,
            minor: b.parse().ok()?,
            patch: c.parse().ok()?,
        })
    }

    pub fn tag_string(self) -> String {
        format!("v{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Strict GitHub release tag check (`^v[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}$`).
pub fn is_valid_release_tag(raw: &str) -> bool {
    raw.starts_with('v') && SemVer::parse(raw).is_some() && raw == raw.trim()
}

/// Information about the latest published GitHub release.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag: String,
    pub version: SemVer,
    pub html_url: String,
    pub from_cache: bool,
}

/// Options controlling update checks and caching.
#[derive(Clone, Debug)]
pub struct UpdateCheckOptions {
    pub api_url: String,
    pub cache_path: Option<PathBuf>,
    pub ttl_secs: u64,
    pub timeout: Duration,
    pub allow_insecure_local: bool,
    pub bypass_cache: bool,
    pub disabled: bool,
    pub offline: bool,
}

impl Default for UpdateCheckOptions {
    fn default() -> Self {
        Self {
            api_url: DEFAULT_RELEASES_API_URL.into(),
            cache_path: default_cache_path(),
            ttl_secs: CACHE_TTL_SECS,
            timeout: Duration::from_secs(CHECK_TIMEOUT_SECS),
            allow_insecure_local: false,
            bypass_cache: false,
            disabled: false,
            offline: false,
        }
    }
}

/// Default cache path: `$XDG_CACHE_HOME/crucible/update-check.json`, else `$HOME/.cache/crucible/update-check.json`.
pub fn default_cache_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let p = PathBuf::from(&xdg);
        if !xdg.is_empty() && p.is_absolute() {
            return Some(p.join("crucible/update-check.json"));
        }
    }
    let home = std::env::var("HOME").ok().filter(|s| !s.is_empty())?;
    let p = PathBuf::from(home);
    p.is_absolute().then(|| p.join(".cache/crucible/update-check.json"))
}

fn env_truthy(val: Option<&str>) -> bool {
    let Some(v) = val.map(str::trim) else { return false };
    !v.is_empty() && !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
}

pub(super) fn startup_disabled(enabled: bool, disabled: bool, env: Option<&str>) -> bool {
    disabled || !(enabled || env == Some("1"))
}

/// True when environment variables opt out of automatic update checks (`CRUCIBLE_NO_UPDATE_CHECK`, `CI`, container mode).
pub fn is_env_disabled_with<F: Fn(&str) -> Option<String>>(get_env: F) -> bool {
    if env_truthy(get_env("CRUCIBLE_NO_UPDATE_CHECK").as_deref()) {
        return true;
    }
    if env_truthy(get_env("CI").as_deref()) {
        return true;
    }
    if env_truthy(get_env("CRUCIBLE_CONTAINER_OPEN_BIND").as_deref()) {
        return true;
    }
    false
}

/// True when the live process environment opts out of update checks.
pub fn is_env_disabled() -> bool {
    is_env_disabled_with(|k| std::env::var(k).ok())
}

fn now_unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn sanitize_release_url(raw: Option<&str>, tag: &str) -> String {
    if let Some(u) = raw {
        let trimmed = u.trim();
        if trimmed.starts_with(DEFAULT_RELEASE_URL_PREFIX)
            && trimmed.len() <= 256
            && trimmed.bytes().all(|b| b.is_ascii_graphic())
        {
            return trimmed.to_string();
        }
    }
    format!("{DEFAULT_RELEASE_TAG_BASE}/{tag}")
}

fn read_cache(path: &Path, now_secs: u64, ttl_secs: u64) -> Option<ReleaseInfo> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .ok()?;
    let meta = f.metadata().ok()?;
    if !meta.file_type().is_file() || meta.len() > 16 * 1024 {
        return None;
    }
    let mut text = String::new();
    f.take(16 * 1024 + 1).read_to_string(&mut text).ok()?;
    if text.len() > 16 * 1024 {
        return None;
    }
    let doc = pyjson::loads(&text).ok()?;
    let checked_at = match doc.get("checked_at") {
        Some(Value::Int(i)) if *i >= 0 => *i as u64,
        _ => return None,
    };
    // Reject stale or far-future clock skew entries.
    if checked_at > now_secs.saturating_add(300) || now_secs.saturating_sub(checked_at) >= ttl_secs {
        return None;
    }
    let tag = doc.get("latest_tag").and_then(Value::as_str)?;
    if !is_valid_release_tag(tag) {
        return None;
    }
    let version = SemVer::parse(tag)?;
    let html_url = sanitize_release_url(doc.get("html_url").and_then(Value::as_str), tag);
    Some(ReleaseInfo { tag: tag.to_string(), version, html_url, from_cache: true })
}

fn write_cache(path: &Path, info: &ReleaseInfo, now_secs: u64) {
    let Some(parent) = path.parent() else { return };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    // Never chmod through a symlink, and only tighten mode on the private crucible leaf folder.
    if let Ok(pmeta) = fs::symlink_metadata(parent) {
        if !pmeta.file_type().is_dir() {
            return;
        }
        if parent.file_name().and_then(|n| n.to_str()) == Some("crucible") {
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    } else {
        return;
    }
    let mut doc = Dict::new();
    doc.insert("checked_at".into(), Value::Int(now_secs.min(i64::MAX as u64) as i64));
    doc.insert("latest_tag".into(), Value::str(&info.tag));
    doc.insert("html_url".into(), Value::str(&info.html_url));
    let body = pyjson::dumps(&Value::Dict(doc));

    let mut raw = [0u8; 8];
    if SystemRandom::new().fill(&mut raw).is_err() {
        return;
    }
    let suffix: String = raw.iter().map(|b| format!("{b:02x}")).collect();
    let tmp = parent.join(format!(".update-check.{suffix}.tmp"));
    let Ok(mut f) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(&tmp)
    else {
        return;
    };
    let ok = f.write_all(body.as_bytes()).is_ok()
        && f.write_all(b"\n").is_ok()
        && f.flush().is_ok()
        && f.set_permissions(fs::Permissions::from_mode(0o600)).is_ok();
    drop(f);
    if ok {
        if fs::rename(&tmp, path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    } else {
        let _ = fs::remove_file(&tmp);
    }
}

/// Fetch the latest GitHub release JSON directly with a strict bounded timeout (3 s by default).
pub fn fetch_latest_release(
    api_url: &str,
    timeout: Duration,
    allow_insecure_local: bool,
) -> Result<ReleaseInfo, String> {
    http_fetch::validate_url(api_url, allow_insecure_local)?;
    let config = Agent::config_builder()
        .https_only(!allow_insecure_local)
        .max_redirects(if allow_insecure_local { 0 } else { 5 })
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .timeout_connect(Some(timeout))
        .timeout_recv_response(Some(timeout))
        .timeout_recv_body(Some(timeout))
        .build();
    let agent = Agent::new_with_config(config);
    let mut resp = agent
        .get(api_url)
        .header("User-Agent", USER_AGENT)
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("release check failed: {e}"))?;
    let status = resp.status().as_u16();
    if status != 200 {
        return Err(format!("GitHub releases API returned HTTP {status}"));
    }
    let mut buf = Vec::new();
    resp.body_mut()
        .as_reader()
        .take(MAX_RELEASE_JSON_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("reading release response failed: {e}"))?;
    if buf.len() as u64 > MAX_RELEASE_JSON_BYTES {
        return Err("release response exceeded size limit".into());
    }
    parse_github_release_json(&buf)
}

fn parse_github_release_json(bytes: &[u8]) -> Result<ReleaseInfo, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| "release JSON is not valid UTF-8".to_string())?;
    let doc = pyjson::loads(text).map_err(|e| format!("invalid release JSON: {e}"))?;
    if matches!(doc.get("draft"), Some(Value::Bool(true)))
        || matches!(doc.get("prerelease"), Some(Value::Bool(true)))
    {
        return Err("latest release is draft or prerelease".into());
    }
    let tag = doc
        .get("tag_name")
        .and_then(Value::as_str)
        .ok_or_else(|| "release JSON missing tag_name".to_string())?;
    if !is_valid_release_tag(tag) {
        return Err(format!("invalid release tag {tag:?}"));
    }
    let version = SemVer::parse(tag).ok_or_else(|| format!("unparseable release tag {tag:?}"))?;
    let html_url = sanitize_release_url(doc.get("html_url").and_then(Value::as_str), tag);
    Ok(ReleaseInfo { tag: tag.to_string(), version, html_url, from_cache: false })
}

/// Check for a newer release using the 12-hour cache and failing completely silently on network errors.
/// Returns `Some(ReleaseInfo)` ONLY when a strictly newer release is available.
pub fn check_for_update_with_now(
    installed_version: &str,
    opts: &UpdateCheckOptions,
    now_secs: u64,
) -> Option<ReleaseInfo> {
    if opts.disabled || opts.offline {
        return None;
    }
    let current = SemVer::parse(installed_version)?;
    if !opts.bypass_cache {
        if let Some(ref cache_path) = opts.cache_path {
            if let Some(cached) = read_cache(cache_path, now_secs, opts.ttl_secs) {
                return (cached.version > current).then_some(cached);
            }
        }
    }
    let fresh = fetch_latest_release(&opts.api_url, opts.timeout, opts.allow_insecure_local).ok()?;
    if let Some(ref cache_path) = opts.cache_path {
        write_cache(cache_path, &fresh, now_secs);
    }
    (fresh.version > current).then_some(fresh)
}

/// Live-clock wrapper around [`check_for_update_with_now`] that also checks process environment opt-outs.
pub fn check_for_update(installed_version: &str, opts: &UpdateCheckOptions) -> Option<ReleaseInfo> {
    if is_env_disabled() {
        return None;
    }
    check_for_update_with_now(installed_version, opts, now_unix_secs())
}

/// Outcome of the startup update notification / interactive prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptOutcome {
    NoneAvailable,
    NotifiedNonInteractive { latest_tag: String },
    Declined { latest_tag: String },
    Updated { latest_tag: String },
    UpdateFailed { latest_tag: String, exit_code: i32 },
}

/// Notify the user when a newer release exists. On an interactive TTY (and not `--systemd`), asks
/// `Update now? [y/N] ` and calls `on_update(latest_tag)` only on `y`/`yes`. Non-TTY and `--systemd`
/// log a single non-blocking notice line without touching stdin.
#[allow(clippy::too_many_arguments)]
pub fn notify_or_prompt_with<R: BufRead, W: Write, F: FnOnce(&str) -> i32>(
    installed_version: &str,
    opts: &UpdateCheckOptions,
    now_secs: u64,
    is_tty: bool,
    is_systemd: bool,
    mut reader: R,
    mut writer: W,
    on_update: F,
) -> PromptOutcome {
    let Some(info) = check_for_update_with_now(installed_version, opts, now_secs) else {
        return PromptOutcome::NoneAvailable;
    };
    let installed_tag = SemVer::parse(installed_version)
        .map(SemVer::tag_string)
        .unwrap_or_else(|| installed_version.to_string());
    if !is_tty || is_systemd {
        let _ = writeln!(
            writer,
            "crucible: update available {} (installed {installed_tag}); run 'crucible update'",
            info.tag
        );
        let _ = writer.flush();
        return PromptOutcome::NotifiedNonInteractive { latest_tag: info.tag };
    }
    let _ = writeln!(
        writer,
        "Update available: Crucible {} (installed: {installed_tag})\nRelease notes: {}",
        info.tag, info.html_url
    );
    let _ = write!(writer, "Update now? [y/N] ");
    let _ = writer.flush();

    let mut line = String::new();
    let read_ok = {
        let mut limited = reader.by_ref().take(64);
        limited.read_line(&mut line).is_ok()
    };
    // Drop reader and writer before invoking `on_update` so `StdinLock` / `StderrLock`
    // are released before `self_update::run_update` acquires stdin/stderr on the same thread.
    drop(reader);
    drop(writer);
    let answer = if read_ok { line.trim().to_ascii_lowercase() } else { String::new() };
    if matches!(answer.as_str(), "y" | "yes") {
        let code = on_update(&info.tag);
        if code == 0 {
            PromptOutcome::Updated { latest_tag: info.tag }
        } else {
            PromptOutcome::UpdateFailed { latest_tag: info.tag, exit_code: code }
        }
    } else {
        PromptOutcome::Declined { latest_tag: info.tag }
    }
}

/// True when both stdin (fd 0) and stderr (fd 2) are attached to a terminal.
pub fn stdin_stderr_are_tty() -> bool {
    // SAFETY: isatty on standard file descriptors 0 and 2 has no preconditions.
    unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDERR_FILENO) == 1 }
}

/// True when both stdin (fd 0) and stdout (fd 1) are attached to a terminal.
pub fn stdin_stdout_are_tty() -> bool {
    // SAFETY: isatty on standard file descriptors 0 and 1 has no preconditions.
    unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDOUT_FILENO) == 1 }
}

/// Run the live non-blocking or interactive startup update check once per process.
pub fn maybe_prompt_on_cli(
    installed_version: &str,
    disabled: bool,
    offline: bool,
    is_systemd: bool,
    allow_prompt: bool,
) -> PromptOutcome {
    if disabled || offline || is_env_disabled() {
        // Record suppression so a downstream NativeStartup::update_check call never hits the network.
        mark_process_checked();
        return PromptOutcome::NoneAvailable;
    }
    if process_already_checked() {
        return PromptOutcome::NoneAvailable;
    }
    mark_process_checked();
    let opts = UpdateCheckOptions { disabled, offline, ..UpdateCheckOptions::default() };
    let is_tty = allow_prompt && !is_systemd && stdin_stderr_are_tty();
    let stdin = std::io::stdin();
    let stderr = std::io::stderr();
    notify_or_prompt_with(
        installed_version,
        &opts,
        now_unix_secs(),
        is_tty,
        is_systemd,
        stdin.lock(),
        stderr.lock(),
        |tag| super::self_update::run_update(&["--yes".into(), "--tag".into(), tag.to_string()]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    fn temp_cache(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crucible-updchk-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d.join("update-check.json")
    }

    fn spawn_mock_github(
        status: &str,
        body: String,
        hits: Arc<AtomicUsize>,
        max_reqs: usize,
    ) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let status = status.to_string();
        let handle = std::thread::spawn(move || {
            for _ in 0..max_reqs {
                let Ok((mut stream, _)) = listener.accept() else { break };
                hits.fetch_add(1, Ordering::SeqCst);
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        (format!("http://127.0.0.1:{port}/repos/jaedync/crucible-strix-halo/releases/latest"), handle)
    }

    proptest! {
        #[test]
        fn prop_release_order_matches_numeric_components(
            a in prop::array::uniform3(0..1_000_000u32), mut b in prop::array::uniform3(0..1_000_000u32),
            common in 0..=3usize
        ) {
            b[..common].copy_from_slice(&a[..common]);
            let left = SemVer::parse(&format!("v{}.{}.{}", a[0], a[1], a[2])).unwrap();
            let right = SemVer::parse(&format!("{}.{}.{}", b[0], b[1], b[2])).unwrap();
            prop_assert_eq!(left.cmp(&right), a.cmp(&b));
            prop_assert_eq!(SemVer::parse(&right.tag_string()), Some(right));
        }

        #[test]
        fn prop_only_stable_published_releases(
            patch in 0..1_100_000u32, draft in any::<bool>(), prerelease in any::<bool>(), rc in any::<bool>()
        ) {
            let suffix = if rc { "-rc.1" } else { "" };
            let tag = format!("v1.0.{patch}{suffix}");
            let json = format!(r#"{{"tag_name":"{tag}","draft":{draft},"prerelease":{prerelease}}}"#);
            let release = parse_github_release_json(json.as_bytes());
            prop_assert_eq!(release.is_ok(), patch < 1_000_000 && !draft && !prerelease && !rc);
            if let Ok(info) = release {
                prop_assert_eq!(info.html_url, format!("{DEFAULT_RELEASE_TAG_BASE}/{tag}"));
            }
        }
    }

    #[test]
    fn cache_expiry_and_clock_skew_boundaries() {
        let path = temp_cache("boundary");
        let now = 1_800_000_000;
        let info = parse_github_release_json(br#"{"tag_name":"v1.2.3"}"#).unwrap();
        write_cache(&path, &info, now);
        for (time, ttl, hit) in [
            (now - 301, 60, false),
            (now - 300, 60, true),
            (now, 0, false),
            (now + 59, 60, true),
            (now + 60, 60, false),
        ] {
            assert_eq!(read_cache(&path, time, ttl).is_some(), hit, "{time}, ttl={ttl}");
        }
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn semver_compares_trains_fixes_and_v1_future_tags() {
        assert!(SemVer::parse("v0.44.34").unwrap() > SemVer::parse("0.44.33").unwrap());
        assert!(SemVer::parse("v0.45.0").unwrap() > SemVer::parse("v0.44.99").unwrap());
        assert!(SemVer::parse("v1.0.0").unwrap() > SemVer::parse("v0.99.99").unwrap());
        assert_eq!(SemVer::parse("v0.44.33"), SemVer::parse("0.44.33"));
        for bad in ["", "v0.44", "v0.44.33-rc1", "0.44.33.1", "v0.a.1", "v1234567.0.0"] {
            assert!(SemVer::parse(bad).is_none(), "expected None for {bad:?}");
        }
    }

    #[test]
    fn env_opt_outs_respect_no_update_check_ci_and_container() {
        assert!(!is_env_disabled_with(|_| None));
        assert!(is_env_disabled_with(|k| (k == "CRUCIBLE_NO_UPDATE_CHECK").then(|| "1".into())));
        assert!(!is_env_disabled_with(|k| (k == "CRUCIBLE_NO_UPDATE_CHECK").then(|| "0".into())));
        assert!(is_env_disabled_with(|k| (k == "CI").then(|| "true".into())));
        assert!(is_env_disabled_with(|k| (k == "CRUCIBLE_CONTAINER_OPEN_BIND").then(|| "1".into())));
    }

    #[test]
    fn mock_github_checks_newer_equal_older_caches_12h_and_sanitizes_html_url() {
        let cache = temp_cache("cache");
        let hits = Arc::new(AtomicUsize::new(0));
        let body = r#"{"tag_name":"v0.45.0","html_url":"https://evil.example/phish","draft":false,"prerelease":false}"#
            .to_string();
        let (url, handle) = spawn_mock_github("200 OK", body, hits.clone(), 2);

        let opts = UpdateCheckOptions {
            api_url: url,
            cache_path: Some(cache.clone()),
            allow_insecure_local: true,
            ..Default::default()
        };
        let t0 = 1_800_000_000u64;

        // First call hits network, detects newer release, writes 0600 cache, sanitizes spoofed html_url.
        let found = check_for_update_with_now("0.44.33", &opts, t0).unwrap();
        assert_eq!(found.tag, "v0.45.0");
        assert!(!found.from_cache);
        assert_eq!(found.html_url, "https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.45.0");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        let mode = fs::metadata(&cache).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // Second call within 12 hours uses cache with ZERO network calls.
        let cached = check_for_update_with_now("0.44.33", &opts, t0 + 3600).unwrap();
        assert!(cached.from_cache);
        assert_eq!(cached.tag, "v0.45.0");
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // Equal or older installed version returns None (still using cache).
        assert!(check_for_update_with_now("0.45.0", &opts, t0 + 3600).is_none());
        assert!(check_for_update_with_now("0.46.0", &opts, t0 + 3600).is_none());
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // After 12-hour TTL expires, hits network again.
        let fresh2 = check_for_update_with_now("0.44.33", &opts, t0 + CACHE_TTL_SECS + 1).unwrap();
        assert!(!fresh2.from_cache);
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        let _ = handle.join();

        let _ = fs::remove_dir_all(cache.parent().unwrap());
    }

    #[test]
    fn offline_and_http_errors_fail_silently() {
        let cache = temp_cache("offline");
        // Unbound localhost port: network failure must silently return None without hanging.
        let opts = UpdateCheckOptions {
            api_url: "http://127.0.0.1:1/repos/jaedync/crucible-strix-halo/releases/latest".into(),
            cache_path: Some(cache.clone()),
            allow_insecure_local: true,
            timeout: Duration::from_millis(500),
            ..Default::default()
        };
        assert!(check_for_update_with_now("0.44.33", &opts, 1_800_000_000).is_none());

        let offline_opts = UpdateCheckOptions { offline: true, ..opts };
        assert!(check_for_update_with_now("0.44.33", &offline_opts, 1_800_000_000).is_none());
        let _ = fs::remove_dir_all(cache.parent().unwrap());
    }

    #[test]
    fn notify_and_prompt_handles_tty_yes_no_enter_and_non_tty_systemd() {
        let cache = temp_cache("prompt");
        let t0 = 1_800_000_000u64;
        write_cache(
            &cache,
            &ReleaseInfo {
                tag: "v0.45.2".into(),
                version: SemVer::parse("v0.45.2").unwrap(),
                html_url: "https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.45.2".into(),
                from_cache: false,
            },
            t0,
        );
        let opts = UpdateCheckOptions { cache_path: Some(cache.clone()), ..Default::default() };

        // 1. TTY + "y" invokes updater.
        let mut out = Vec::new();
        let mut called_tag = String::new();
        let res = notify_or_prompt_with(
            "0.44.33",
            &opts,
            t0 + 10,
            true,
            false,
            &mut Cursor::new(b"y\n".as_slice()),
            &mut out,
            |tag| {
                called_tag = tag.to_string();
                0
            },
        );
        assert_eq!(res, PromptOutcome::Updated { latest_tag: "v0.45.2".into() });
        assert_eq!(called_tag, "v0.45.2");
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Update available: Crucible v0.45.2 (installed: v0.44.33)"), "{text}");
        assert!(text.contains("Update now? [y/N] "), "{text}");

        // 2. TTY + empty Enter declines immediately.
        let mut out = Vec::new();
        let res = notify_or_prompt_with(
            "0.44.33",
            &opts,
            t0 + 10,
            true,
            false,
            &mut Cursor::new(b"\n".as_slice()),
            &mut out,
            |_| panic!("updater must not run on Enter"),
        );
        assert_eq!(res, PromptOutcome::Declined { latest_tag: "v0.45.2".into() });

        // 3. Non-TTY logs one notice line and never blocks on stdin.
        let mut out = Vec::new();
        let res = notify_or_prompt_with(
            "0.44.33",
            &opts,
            t0 + 10,
            false,
            false,
            &mut Cursor::new(b"y\n".as_slice()),
            &mut out,
            |_| panic!("updater must not run in non-TTY"),
        );
        assert_eq!(res, PromptOutcome::NotifiedNonInteractive { latest_tag: "v0.45.2".into() });
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text.trim(), "crucible: update available v0.45.2 (installed v0.44.33); run 'crucible update'");

        // 4. --systemd logs one notice line even if is_tty is true.
        let mut out = Vec::new();
        let res = notify_or_prompt_with(
            "0.44.33",
            &opts,
            t0 + 10,
            true,
            true,
            &mut Cursor::new(b"y\n".as_slice()),
            &mut out,
            |_| panic!("updater must not run in systemd mode"),
        );
        assert_eq!(res, PromptOutcome::NotifiedNonInteractive { latest_tag: "v0.45.2".into() });

        // M1: read_cache rejects a symlinked cache file via O_NOFOLLOW.
        let sym = cache.parent().unwrap().join("symlink-cache.json");
        let _ = fs::remove_file(&sym);
        std::os::unix::fs::symlink(&cache, &sym).unwrap();
        assert!(read_cache(&sym, t0 + 10, CACHE_TTL_SECS).is_none());

        // H2: maybe_prompt_on_cli marks process checked even when offline=true so NativeStartup never hits network.
        assert_eq!(maybe_prompt_on_cli("0.44.33", false, true, false, true), PromptOutcome::NoneAvailable);
        assert!(process_already_checked());

        let _ = fs::remove_dir_all(cache.parent().unwrap());
    }

    #[test]
    fn notify_or_prompt_releases_reader_and_writer_locks_before_on_update() {
        use std::io::{self, Read};
        use std::sync::{Mutex, MutexGuard};

        struct LockedReader<'a>(MutexGuard<'a, Cursor<Vec<u8>>>);
        impl Read for LockedReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.0.read(buf)
            }
        }
        impl BufRead for LockedReader<'_> {
            fn fill_buf(&mut self) -> io::Result<&[u8]> {
                self.0.fill_buf()
            }
            fn consume(&mut self, amt: usize) {
                self.0.consume(amt);
            }
        }
        struct LockedWriter<'a>(MutexGuard<'a, Vec<u8>>);
        impl Write for LockedWriter<'_> {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.write(buf)
            }
            fn flush(&mut self) -> io::Result<()> {
                self.0.flush()
            }
        }

        let cache = temp_cache("lock-drop");
        let t0 = 1_800_000_000u64;
        write_cache(
            &cache,
            &ReleaseInfo {
                tag: "v0.45.2".into(),
                version: SemVer::parse("0.45.2").unwrap(),
                html_url: "https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.45.2".into(),
                from_cache: false,
            },
            t0,
        );
        let opts = UpdateCheckOptions {
            cache_path: Some(cache.clone()),
            allow_insecure_local: true,
            ..UpdateCheckOptions::default()
        };
        let in_mu = Mutex::new(Cursor::new(b"y\n".to_vec()));
        let out_mu = Mutex::new(Vec::<u8>::new());
        let mut reacquired = false;
        let res = notify_or_prompt_with(
            "0.45.0",
            &opts,
            t0 + 10,
            true,
            false,
            LockedReader(in_mu.lock().unwrap()),
            LockedWriter(out_mu.lock().unwrap()),
            |tag| {
                assert_eq!(tag, "v0.45.2");
                assert!(in_mu.try_lock().is_ok(), "stdin lock must be released before on_update");
                assert!(out_mu.try_lock().is_ok(), "stderr lock must be released before on_update");
                reacquired = true;
                0
            },
        );
        assert!(reacquired);
        assert_eq!(res, PromptOutcome::Updated { latest_tag: "v0.45.2".into() });
        let _ = fs::remove_dir_all(cache.parent().unwrap());
    }

    #[test]
    fn sec_l7_read_cache_nonblocking_on_fifo_and_write_cache_random_temp() {
        let cache = temp_cache("l7");
        let dir = cache.parent().unwrap();

        // 1. Pre-existing symlink at predictable `.update-check.<pid>.tmp` must not be touched by write_cache.
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"KEEP").unwrap();
        let pred = dir.join(format!(".update-check.{}.tmp", std::process::id()));
        std::os::unix::fs::symlink(&victim, &pred).unwrap();
        let info = parse_github_release_json(br#"{"tag_name":"v1.2.3"}"#).unwrap();
        write_cache(&cache, &info, 1_800_000_000);
        assert!(fs::symlink_metadata(&pred).is_ok(), "write_cache must use random temp name, not predictable PID");
        assert_eq!(fs::read(&victim).unwrap(), b"KEEP");
        assert_eq!(fs::metadata(&cache).unwrap().permissions().mode() & 0o777, 0o600);

        // 2. read_cache must not block on a FIFO (requires O_NONBLOCK).
        let fifo = dir.join("cache.fifo");
        let cfifo = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: cfifo is a valid NUL-terminated path for creating a test FIFO.
        let rc = unsafe { libc::mkfifo(cfifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        let fifo_clone = fifo.clone();
        let handle = std::thread::spawn(move || {
            let res = read_cache(&fifo_clone, 1_800_000_000, CACHE_TTL_SECS);
            let _ = tx.send(res);
        });
        let got = rx.recv_timeout(Duration::from_millis(250));
        if got.is_err() {
            // Unblock the reader thread before failing so the test exits cleanly.
            let _ = OpenOptions::new().write(true).open(&fifo);
        }
        let _ = handle.join();
        let _ = fs::remove_dir_all(dir);
        assert_eq!(got.expect("read_cache hung on FIFO (missing O_NONBLOCK)"), None);
    }
}
