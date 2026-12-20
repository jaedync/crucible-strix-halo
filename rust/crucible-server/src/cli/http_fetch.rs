//! Shared HTTPS-only HTTP client (`ureq` 3 + `rustls` + `webpki-roots`, zero OpenSSL) for native Rust downloads:
//! `mtp_fc_hidden_bf16.safetensors`, Hugging Face Hub checkpoints, and the pinned ROCm runtime wheel ranges.
use std::io::{Read, Write};
use std::time::{Duration, Instant};
use ureq::config::RedirectAuthHeaders;
use ureq::Agent;

const CONNECT_TIMEOUT_SECS: u64 = 30;
const RECV_RESPONSE_TIMEOUT_SECS: u64 = 60;
const METADATA_BODY_TIMEOUT_SECS: u64 = 180;
const MAX_REDIRECTS: u32 = 10;
const STREAM_CHUNK_BYTES: usize = 256 * 1024;
const USER_AGENT: &str = "crucible-native/1";

/// Outcome of a resumable HTTP download into a writer or file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeStatus {
    /// Server returned HTTP 206 matching the requested start offset.
    Partial206,
    /// Server returned HTTP 200 (full file from byte 0).
    Full200,
}

/// Optional transfer controls for streaming downloads (bandwidth cap + live progress callback).
#[derive(Default)]
pub struct TransferHooks<'a> {
    pub limit_rate_bps: Option<u64>,
    pub on_content_length: Option<&'a mut dyn FnMut(u64)>,
    pub on_bytes: Option<&'a mut dyn FnMut(u64)>,
}

/// Parse a user-facing rate limit such as `60`, `60M`, `60MB/s`, `500K`, or `1.5G` into bytes per second.
/// Bare numbers are interpreted as MB/s (`1_000_000` bytes/s).
pub fn parse_rate_limit(raw: &str) -> Result<u64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("rate limit cannot be empty".into());
    }
    let split_at = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(s.len());
    let (num_part, unit_part) = s.split_at(split_at);
    let value: f64 = num_part
        .parse()
        .map_err(|_| format!("invalid rate limit {raw:?}: expected a positive number such as 60 or 60M"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("invalid rate limit {raw:?}: must be greater than zero"));
    }
    let unit = unit_part.trim().to_ascii_lowercase();
    let unit = unit.strip_suffix("/s").unwrap_or(&unit);
    let mult: f64 = match unit {
        "" | "m" | "mb" => 1_000_000.0,
        "mib" => 1_048_576.0,
        "k" | "kb" => 1_000.0,
        "kib" => 1_024.0,
        "g" | "gb" => 1_000_000_000.0,
        "gib" => 1_073_741_824.0,
        "b" => 1.0,
        _ => return Err(format!("unsupported rate limit unit in {raw:?} (use K, M, G, or bare MB/s)")),
    };
    let bps = value * mult;
    if !bps.is_finite() || bps < 1000.0 || bps > (u64::MAX / 2) as f64 {
        return Err(format!("rate limit {raw:?} is out of range (minimum 1 KB/s)"));
    }
    Ok(bps.round() as u64)
}

/// Extract `(scheme, lowercase_host)` from `url`, rejecting userinfo (`@`) and malformed authorities.
pub fn parse_scheme_host(url: &str) -> Result<(&str, String), String> {
    let (scheme, rest) = url.split_once("://").ok_or_else(|| format!("malformed URL: {url}"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(format!("invalid URL authority: {url}"));
    }
    let parsed = authority.parse::<ureq::http::uri::Authority>().map_err(|_| format!("invalid URL authority: {url}"))?;
    let host = parsed.host();
    if host.is_empty() {
        return Err(format!("invalid URL host or port: {url}"));
    }
    let port_ok = match authority.strip_prefix(host) {
        Some("") => true,
        Some(rest) => rest
            .strip_prefix(':')
            .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok()),
        None => false,
    };
    if !port_ok {
        return Err(format!("invalid URL host or port: {url}"));
    }
    let host = if let Some(literal) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        literal.parse::<std::net::Ipv6Addr>().map_err(|_| format!("invalid IPv6 host: {url}"))?;
        literal
    } else if host.contains('[') || host.contains(']') {
        return Err(format!("invalid URL host: {url}"));
    } else {
        host
    };
    Ok((scheme, host.to_ascii_lowercase()))
}

/// Validate that `url` uses HTTPS (or exact `127.0.0.1` / `localhost` HTTP strictly when `allow_insecure_local` is true).
pub fn validate_url(url: &str, allow_insecure_local: bool) -> Result<(), String> {
    let (scheme, host) = parse_scheme_host(url)?;
    if scheme == "https" {
        return Ok(());
    }
    if allow_insecure_local && scheme == "http" && matches!(host.as_str(), "127.0.0.1" | "localhost") {
        return Ok(());
    }
    Err(format!("refused non-HTTPS URL: {url}"))
}

/// True when `url` is HTTPS and targets `huggingface.co` (or the host of `hf_endpoint` when configured).
pub fn url_matches_hf_host(url: &str, hf_endpoint: Option<&str>) -> bool {
    let Ok((scheme, host)) = parse_scheme_host(url) else { return false };
    if scheme != "https" {
        return false;
    }
    if host == "huggingface.co" || host == "hf.co" {
        return true;
    }
    if let Some(ep) = hf_endpoint.filter(|s| !s.is_empty()) {
        if let Ok((ep_scheme, ep_host)) = parse_scheme_host(ep) {
            return ep_scheme == "https" && host == ep_host;
        }
    }
    false
}

/// Percent-encode a single URL path segment (keeping RFC 3986 unreserved characters verbatim).
pub fn percent_encode_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

/// Build a streaming download `ureq::Agent` (no total-body transfer cap so multi-GB downloads do not time out).
/// Disables redirects when `allow_insecure_local` is true so local HTTP tests cannot redirect to non-local HTTP.
pub fn build_agent(allow_insecure_local: bool) -> Agent {
    let config = Agent::config_builder()
        .https_only(!allow_insecure_local)
        .max_redirects(if allow_insecure_local { 0 } else { MAX_REDIRECTS })
        .redirect_auth_headers(RedirectAuthHeaders::SameHost)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
        .timeout_recv_response(Some(Duration::from_secs(RECV_RESPONSE_TIMEOUT_SECS)))
        .build();
    Agent::new_with_config(config)
}

/// Build an `ureq::Agent` with a 180 s total body timeout suitable for small metadata/header fetches.
pub fn build_metadata_agent(allow_insecure_local: bool) -> Agent {
    let config = Agent::config_builder()
        .https_only(!allow_insecure_local)
        .max_redirects(if allow_insecure_local { 0 } else { MAX_REDIRECTS })
        .redirect_auth_headers(RedirectAuthHeaders::SameHost)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
        .timeout_recv_response(Some(Duration::from_secs(RECV_RESPONSE_TIMEOUT_SECS)))
        .timeout_recv_body(Some(Duration::from_secs(METADATA_BODY_TIMEOUT_SECS)))
        .build();
    Agent::new_with_config(config)
}

/// Download a bounded response body (optionally using an inclusive HTTP byte range `start..=end`).
pub fn get_bytes(
    agent: &Agent,
    url: &str,
    max_bytes: u64,
    byte_range: Option<(u64, u64)>,
    bearer_token: Option<&str>,
    allow_insecure_local: bool,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let _ = stream_to_writer(agent, url, max_bytes, byte_range, bearer_token, allow_insecure_local, &mut out)?;
    Ok(out)
}

fn verify_content_range_start(resp: &ureq::http::Response<ureq::Body>, expected_start: u64, url: &str) -> Result<(), String> {
    let header = resp
        .headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| format!("HTTP 206 missing Content-Range header for {url}"))?;
    let rest = header
        .trim()
        .split_once(' ')
        .filter(|(unit, _)| unit.eq_ignore_ascii_case("bytes"))
        .map(|(_, range)| range)
        .ok_or_else(|| format!("unsupported Content-Range {header:?} for {url}"))?;
    let start_str = rest.split('-').next().unwrap_or("");
    let got_start: u64 = start_str
        .parse()
        .map_err(|_| format!("invalid Content-Range {header:?} for {url}"))?;
    if got_start != expected_start {
        return Err(format!("Content-Range start mismatch for {url}: expected {expected_start}, got {got_start}"));
    }
    Ok(())
}

/// Stream a strict response body into `writer`, returning `(http_status, bytes_written)`.
/// Rejects responses whose status is not 206 when `byte_range` is `Some`, or not 200 when `byte_range` is `None`.
pub fn stream_to_writer<W: Write>(
    agent: &Agent,
    url: &str,
    max_bytes: u64,
    byte_range: Option<(u64, u64)>,
    bearer_token: Option<&str>,
    allow_insecure_local: bool,
    writer: &mut W,
) -> Result<(u16, u64), String> {
    stream_to_writer_with(
        agent,
        url,
        max_bytes,
        byte_range,
        bearer_token,
        allow_insecure_local,
        writer,
        TransferHooks::default(),
    )
}

/// Same as [`stream_to_writer`], with optional rate limiting and byte-progress callback.
#[allow(clippy::too_many_arguments)]
pub fn stream_to_writer_with<W: Write>(
    agent: &Agent,
    url: &str,
    max_bytes: u64,
    byte_range: Option<(u64, u64)>,
    bearer_token: Option<&str>,
    allow_insecure_local: bool,
    writer: &mut W,
    hooks: TransferHooks<'_>,
) -> Result<(u16, u64), String> {
    validate_url(url, allow_insecure_local)?;
    let mut req = agent.get(url).header("User-Agent", USER_AGENT);
    if let Some((start, end)) = byte_range {
        if end < start {
            return Err(format!("invalid byte range {start}-{end} for {url}"));
        }
        req = req.header("Range", &format!("bytes={start}-{end}"));
    }
    if let Some(tok) = bearer_token.filter(|t| !t.is_empty()) {
        if url.starts_with("https://") {
            req = req.header("Authorization", &format!("Bearer {tok}"));
        }
    }
    let mut resp = req.call().map_err(|e| format!("download failed for {url}: {e}"))?;
    let status = resp.status().as_u16();
    if let Some((start, end)) = byte_range {
        if status != 206 {
            let note = if status == 200 { " (server ignored HTTP Range)" } else { "" };
            return Err(format!("HTTP Range {start}-{end} failed for {url}: HTTP {status}{note}"));
        }
        if resp.headers().contains_key("content-range") {
            verify_content_range_start(&resp, start, url)?;
        }
    } else if status != 200 {
        return Err(format!("download failed for {url}: HTTP {status}"));
    }
    let mut hooks = hooks;
    if let Some(cb) = hooks.on_content_length.as_deref_mut() {
        if let Some(len) = resp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
        {
            cb(len);
        }
    }
    let total = copy_bounded_with(resp.body_mut().as_reader(), max_bytes, url, writer, hooks)?;
    Ok((status, total))
}

/// Start a resumable download at `resume_from` (0 for full download), calling `open_writer(ResumeStatus)` once the
/// HTTP response status is known (HTTP 206 with verified `Content-Range` -> `Partial206`, HTTP 200 -> `Full200`).
pub fn stream_resumable<W: Write, F: FnOnce(ResumeStatus) -> Result<W, String>>(
    agent: &Agent,
    url: &str,
    expected_total_size: u64,
    resume_from: u64,
    bearer_token: Option<&str>,
    allow_insecure_local: bool,
    open_writer: F,
) -> Result<(ResumeStatus, u64), String> {
    stream_resumable_with(
        agent,
        url,
        expected_total_size,
        resume_from,
        bearer_token,
        allow_insecure_local,
        TransferHooks::default(),
        open_writer,
    )
}

/// Same as [`stream_resumable`], with optional bandwidth throttling and live progress callback.
#[allow(clippy::too_many_arguments)]
pub fn stream_resumable_with<W: Write, F: FnOnce(ResumeStatus) -> Result<W, String>>(
    agent: &Agent,
    url: &str,
    expected_total_size: u64,
    resume_from: u64,
    bearer_token: Option<&str>,
    allow_insecure_local: bool,
    hooks: TransferHooks<'_>,
    open_writer: F,
) -> Result<(ResumeStatus, u64), String> {
    validate_url(url, allow_insecure_local)?;
    let mut req = agent.get(url).header("User-Agent", USER_AGENT);
    if resume_from > 0 {
        if resume_from >= expected_total_size {
            return Err(format!("invalid resume offset {resume_from} for size {expected_total_size}"));
        }
        req = req.header("Range", &format!("bytes={resume_from}-{}", expected_total_size - 1));
    }
    if let Some(tok) = bearer_token.filter(|t| !t.is_empty()) {
        if url.starts_with("https://") {
            req = req.header("Authorization", &format!("Bearer {tok}"));
        }
    }
    let mut resp = req.call().map_err(|e| format!("download failed for {url}: {e}"))?;
    let status = resp.status().as_u16();
    let (resume_status, max_bytes) = if resume_from > 0 && status == 206 {
        verify_content_range_start(&resp, resume_from, url)?;
        (ResumeStatus::Partial206, expected_total_size - resume_from)
    } else if status == 200 {
        (ResumeStatus::Full200, expected_total_size)
    } else {
        return Err(format!("download failed for {url}: HTTP {status}"));
    };
    let mut writer = open_writer(resume_status)?;
    let written = copy_bounded_with(resp.body_mut().as_reader(), max_bytes, url, &mut writer, hooks)?;
    writer.flush().map_err(|e| format!("flush failed for {url}: {e}"))?;
    Ok((resume_status, written))
}

fn copy_bounded_with<R: Read, W: Write>(
    mut reader: R,
    max_bytes: u64,
    url: &str,
    writer: &mut W,
    mut hooks: TransferHooks<'_>,
) -> Result<u64, String> {
    let chunk_size = match hooks.limit_rate_bps {
        Some(bps) if bps > 0 => (bps / 8).clamp(4096, STREAM_CHUNK_BYTES as u64) as usize,
        _ => STREAM_CHUNK_BYTES,
    };
    let mut buf = vec![0u8; chunk_size];
    let mut total: u64 = 0;
    let mut window_start = Instant::now();
    let mut window_bytes: u64 = 0;
    loop {
        let n = reader.read(&mut buf).map_err(|e| format!("read failed for {url}: {e}"))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(format!("response exceeded {max_bytes} bytes for {url}"));
        }
        writer.write_all(&buf[..n]).map_err(|e| format!("write failed for {url}: {e}"))?;
        if let Some(cb) = hooks.on_bytes.as_deref_mut() {
            cb(n as u64);
        }
        if let Some(bps) = hooks.limit_rate_bps.filter(|&b| b > 0) {
            // Bounded 1-second pacing window prevents unbounded post-stall bursts.
            let elapsed = window_start.elapsed();
            if elapsed >= Duration::from_secs(1) {
                window_start = Instant::now();
                window_bytes = n as u64;
            } else {
                window_bytes = window_bytes.saturating_add(n as u64);
            }
            let target = Duration::from_secs_f64(window_bytes as f64 / bps as f64);
            let now_elapsed = window_start.elapsed();
            if target > now_elapsed {
                std::thread::sleep(target - now_elapsed);
            }
        }
    }
    Ok(total)
}

/// Format a 32-byte SHA-256 digest as lowercase hex.
pub fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn regression_authority_requires_valid_host_and_port() {
        for authority in [
            "example.org:65536",
            "example.org:port",
            "[::1]extra",
            "[::1]extra:80",
            "huggingface.co:[evil]:443",
            "example.org[]:80",
            "example.org:+80",
            "[not-an-ip]",
            "two hosts",
        ] {
            assert!(parse_scheme_host(&format!("https://{authority}/")).is_err(), "{authority}");
        }
    }

    #[test]
    fn regression_range_unit_is_case_insensitive() {
        let response = ureq::http::Response::builder()
            .status(206)
            .header("Content-Range", "Bytes 4-7/8")
            .body(ureq::Body::builder().data(Vec::new()))
            .unwrap();
        assert!(verify_content_range_start(&response, 4, "test").is_ok());
        assert!(verify_content_range_start(&response, 3, "test").is_err());
    }

    proptest! {
        #[test]
        fn prop_authority_preserves_ipv6_and_folds_host_case(port in any::<u16>(), bits in any::<u128>()) {
            let address = std::net::Ipv6Addr::from(bits).to_string();
            let url = format!("https://[{address}]:{port}/file");
            prop_assert_eq!(parse_scheme_host(&url).unwrap(), ("https", address));
            let domain = format!("https://MiRrOr.example:{port}?file=1");
            prop_assert_eq!(parse_scheme_host(&domain).unwrap().1, "mirror.example");
        }

        #[test]
        fn prop_decimal_and_binary_rates(value in 1u32..1_000_000) {
            let n = u64::from(value);
            for (unit, factor) in [("", 1_000_000), ("MB/s", 1_000_000), ("MiB", 1 << 20), ("KiB/s", 1024)] {
                prop_assert_eq!(parse_rate_limit(&format!("{value}{unit}")).unwrap(), n * factor);
            }
        }

        #[test]
        fn prop_body_limit_and_progress_agree(size in 0usize..1024, limit in 0u64..1024) {
            let input = vec![42; size];
            let mut out = Vec::new();
            let mut reported = 0u64;
            let mut cb = |n| reported += n;
            let hooks = TransferHooks { on_bytes: Some(&mut cb), ..Default::default() };
            let result = copy_bounded_with(input.as_slice(), limit, "test", &mut out, hooks);
            prop_assert_eq!(result.is_ok(), size as u64 <= limit);
            prop_assert_eq!(reported, out.len() as u64);
            prop_assert!(reported <= limit);
            if let Ok(n) = result {
                prop_assert_eq!(n, reported);
                prop_assert_eq!(out, input);
            }
        }
    }

    #[test]
    fn validate_url_enforces_https_and_rejects_userinfo_spoofing() {
        assert!(validate_url("https://huggingface.co/a/b", false).is_ok());
        assert!(validate_url("http://example.com/a", false).is_err());
        assert!(validate_url("http://127.0.0.1:8080/x", false).is_err());
        assert!(validate_url("http://127.0.0.1:8080/x", true).is_ok());
        assert!(validate_url("http://localhost:8080/x", true).is_ok());
        assert!(validate_url("http://192.168.1.1/x", true).is_err());
        assert!(validate_url("http://localhost:80@example.com/x", true).is_err());
        assert!(validate_url("https://user:pass@example.com/x", false).is_err());
    }

    #[test]
    fn hf_host_and_percent_encoding() {
        assert!(url_matches_hf_host("https://huggingface.co/Qwen/x", None));
        assert!(!url_matches_hf_host("https://mirror.example.com/Qwen/x", None));
        assert!(url_matches_hf_host("https://mirror.example.com/Qwen/x", Some("https://mirror.example.com")));
        assert!(!url_matches_hf_host("http://huggingface.co/Qwen/x", None));
        assert_eq!(percent_encode_segment("refs/pr/1"), "refs%2Fpr%2F1");
        assert_eq!(percent_encode_segment("a b#c?d%e.bin"), "a%20b%23c%3Fd%25e.bin");
    }

    #[test]
    fn parse_rate_limit_handles_bare_mb_units_and_rejects_bad_values() {
        assert_eq!(parse_rate_limit("60").unwrap(), 60_000_000);
        assert_eq!(parse_rate_limit("60M").unwrap(), 60_000_000);
        assert_eq!(parse_rate_limit("60MB/s").unwrap(), 60_000_000);
        assert_eq!(parse_rate_limit("500K").unwrap(), 500_000);
        assert_eq!(parse_rate_limit("1K").unwrap(), 1_000);
        assert_eq!(parse_rate_limit("1KB").unwrap(), 1_000);
        assert_eq!(parse_rate_limit("1KiB").unwrap(), 1_024);
        assert_eq!(parse_rate_limit("1.5G").unwrap(), 1_500_000_000);
        assert_eq!(parse_rate_limit("10MiB").unwrap(), 10 * 1_048_576);
        for bad in ["", "0", "-10M", "abc", "50X", "100B", "NaN"] {
            assert!(parse_rate_limit(bad).is_err(), "expected err for {bad:?}");
        }
    }

    #[test]
    fn copy_bounded_with_throttles_bandwidth_and_reports_progress() {
        let payload = vec![0xABu8; 32 * 1024];
        let mut out = Vec::new();
        let mut reported = 0u64;
        let t0 = Instant::now();
        let mut cb = |n: u64| reported += n;
        let written = copy_bounded_with(
            payload.as_slice(),
            payload.len() as u64,
            "https://example.invalid/blob",
            &mut out,
            TransferHooks { limit_rate_bps: Some(256 * 1024), on_content_length: None, on_bytes: Some(&mut cb) },
        )
        .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(written, payload.len() as u64);
        assert_eq!(reported, payload.len() as u64);
        assert_eq!(out, payload);
        assert!(elapsed >= Duration::from_millis(100), "expected throttle delay, got {elapsed:?}");
    }
}
