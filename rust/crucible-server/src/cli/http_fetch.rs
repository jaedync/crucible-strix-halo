//! Shared HTTPS-only HTTP client (`ureq` 3 + `rustls` + `webpki-roots`, zero OpenSSL) for native Rust downloads:
//! `mtp_fc_hidden_bf16.safetensors`, Hugging Face Hub checkpoints, and the pinned ROCm runtime wheel ranges.
use std::io::{Read, Write};
use std::time::Duration;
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

/// Extract `(scheme, lowercase_host)` from `url`, rejecting userinfo (`@`) and malformed authorities.
pub fn parse_scheme_host(url: &str) -> Result<(&str, String), String> {
    let (scheme, rest) = url.split_once("://").ok_or_else(|| format!("malformed URL: {url}"))?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return Err(format!("invalid URL authority: {url}"));
    }
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split_once(']').map(|(h, _)| h).ok_or_else(|| format!("invalid IPv6 host: {url}"))?
    } else {
        authority.split_once(':').map(|(h, _)| h).unwrap_or(authority)
    };
    if host.is_empty() {
        return Err(format!("empty URL host: {url}"));
    }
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
        .strip_prefix("bytes ")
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
    let total = copy_bounded(resp.body_mut().as_reader(), max_bytes, url, writer)?;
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
    let written = copy_bounded(resp.body_mut().as_reader(), max_bytes, url, &mut writer)?;
    writer.flush().map_err(|e| format!("flush failed for {url}: {e}"))?;
    Ok((resume_status, written))
}

fn copy_bounded<R: Read, W: Write>(mut reader: R, max_bytes: u64, url: &str, writer: &mut W) -> Result<u64, String> {
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total: u64 = 0;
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
}
