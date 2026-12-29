//! Shared HTTPS-only HTTP client (`ureq` 3 + `rustls` + `webpki-roots`, zero OpenSSL) for native Rust downloads:
//! `mtp_fc_hidden_bf16.safetensors`, Hugging Face Hub checkpoints, and the pinned ROCm runtime wheel ranges.
use std::io::{Read, Write};
use std::time::{Duration, Instant};
use ureq::config::RedirectAuthHeaders;
use ureq::unversioned::resolver::DefaultResolver;
use ureq::unversioned::transport::{Buffers, ConnectionDetails, Connector, DefaultConnector, NextTimeout, Transport};
use ureq::{Agent, Timeout};

const CONNECT_TIMEOUT_SECS: u64 = 30;
const RECV_RESPONSE_TIMEOUT_SECS: u64 = 60;
const READ_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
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

/// Extract `(scheme, lowercase_host, explicit_port)` from `url`, rejecting userinfo (`@`) and malformed authorities.
fn parse_scheme_host_port(url: &str) -> Result<(&str, String, Option<u16>), String> {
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
    let port = match authority.strip_prefix(host) {
        Some("") => None,
        Some(rest) => {
            let p = rest
                .strip_prefix(':')
                .filter(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|p| p.parse::<u16>().ok())
                .ok_or_else(|| format!("invalid URL host or port: {url}"))?;
            Some(p)
        }
        None => return Err(format!("invalid URL host or port: {url}")),
    };
    let host = if let Some(literal) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        literal.parse::<std::net::Ipv6Addr>().map_err(|_| format!("invalid IPv6 host: {url}"))?;
        literal
    } else if host.contains('[') || host.contains(']') {
        return Err(format!("invalid URL host: {url}"));
    } else {
        host
    };
    Ok((scheme, host.to_ascii_lowercase(), port))
}

/// Extract `(scheme, lowercase_host)` from `url`, rejecting userinfo (`@`) and malformed authorities.
pub fn parse_scheme_host(url: &str) -> Result<(&str, String), String> {
    parse_scheme_host_port(url).map(|(scheme, host, _)| (scheme, host))
}

fn effective_port(scheme: &str, port: Option<u16>) -> Option<u16> {
    port.or(match scheme {
        "https" => Some(443),
        "http" => Some(80),
        _ => None,
    })
}

fn same_origin(a: &str, b: &str) -> bool {
    let (Ok((sa, ha, pa)), Ok((sb, hb, pb))) = (parse_scheme_host_port(a), parse_scheme_host_port(b)) else {
        return false;
    };
    let (Some(ea), Some(eb)) = (effective_port(sa, pa), effective_port(sb, pb)) else {
        return false;
    };
    sa == sb && ha == hb && ea == eb
}

/// Validate that `url` uses HTTPS (or exact `127.0.0.1` / `localhost` HTTP strictly when `allow_insecure_local` is true).
pub fn validate_url(url: &str, allow_insecure_local: bool) -> Result<(), String> {
    let (scheme, host, _port) = parse_scheme_host_port(url)?;
    if scheme == "https" {
        return Ok(());
    }
    if allow_insecure_local && scheme == "http" && matches!(host.as_str(), "127.0.0.1" | "localhost") {
        return Ok(());
    }
    Err(format!("refused non-HTTPS URL: {url}"))
}

/// True when `url` is HTTPS and matches `huggingface.co:443` / `hf.co:443` (or the exact host and
/// effective port of `hf_endpoint` when configured).
pub fn url_matches_hf_host(url: &str, hf_endpoint: Option<&str>) -> bool {
    let Ok((scheme, host, port)) = parse_scheme_host_port(url) else { return false };
    if scheme != "https" {
        return false;
    }
    let eff_port = port.unwrap_or(443);
    if (host == "huggingface.co" || host == "hf.co") && eff_port == 443 {
        return true;
    }
    if let Some(ep) = hf_endpoint.filter(|s| !s.is_empty()) {
        if let Ok((ep_scheme, ep_host, ep_port)) = parse_scheme_host_port(ep) {
            return ep_scheme == "https" && host == ep_host && eff_port == ep_port.unwrap_or(443);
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

// ureq 3.4.2 measures timeout_recv_body from the response headers. Limit each blocking
// read instead, leaving shorter request deadlines and the default TLS/proxy chain intact.
#[derive(Debug)]
struct IdleLimit(Duration);

impl Connector<Box<dyn Transport>> for IdleLimit {
    type Out = IdleTransport;

    fn connect(
        &self,
        _: &ConnectionDetails<'_>,
        transport: Option<Box<dyn Transport>>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        Ok(transport.map(|inner| IdleTransport { inner, idle: self.0 }))
    }
}

#[derive(Debug)]
struct IdleTransport {
    inner: Box<dyn Transport>,
    idle: Duration,
}

impl Transport for IdleTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.inner.buffers()
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        self.inner.transmit_output(amount, timeout)
    }

    fn await_input(&mut self, mut timeout: NextTimeout) -> Result<bool, ureq::Error> {
        if timeout.after.is_not_happening() || (timeout.reason == Timeout::RecvBody && timeout.after > self.idle.into())
        {
            timeout = NextTimeout { after: self.idle.into(), reason: Timeout::RecvBody };
        }
        self.inner.await_input(timeout)
    }

    fn is_open(&mut self) -> bool {
        self.inner.is_open()
    }

    fn is_tls(&self) -> bool {
        self.inner.is_tls()
    }
}

fn download_agent(allow_insecure_local: bool, idle: Duration, body_limit: Option<Duration>) -> Agent {
    let config = Agent::config_builder()
        .https_only(!allow_insecure_local)
        // Always handle redirects explicitly in `get_response` so redirect bodies are never drained
        // unboundedly and `Authorization` is only forwarded on exact scheme+host+port matches.
        .max_redirects(0)
        .redirect_auth_headers(RedirectAuthHeaders::Never)
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
        .timeout_connect(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
        .timeout_send_request(Some(Duration::from_secs(CONNECT_TIMEOUT_SECS)))
        .timeout_recv_response(Some(Duration::from_secs(RECV_RESPONSE_TIMEOUT_SECS)))
        .timeout_recv_body(body_limit)
        .build();
    Agent::with_parts(config, DefaultConnector::new().chain(IdleLimit(idle)), DefaultResolver::default())
}

/// Large downloads can continue indefinitely while data arrives.
pub fn build_agent(allow_insecure_local: bool) -> Agent {
    download_agent(allow_insecure_local, READ_IDLE_TIMEOUT, None)
}

/// Metadata also has a total body deadline.
pub fn build_metadata_agent(allow_insecure_local: bool) -> Agent {
    download_agent(allow_insecure_local, READ_IDLE_TIMEOUT, Some(Duration::from_secs(METADATA_BODY_TIMEOUT_SECS)))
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

type Response = ureq::http::Response<ureq::Body>;

fn normalize_url_path(path: &str) -> String {
    let trailing_slash = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..");
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            s => stack.push(s),
        }
    }
    let mut out = String::from("/");
    out.push_str(&stack.join("/"));
    if trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    out
}

fn resolve_redirect_url(base_url: &str, location: &str) -> Result<String, String> {
    let loc = location.trim();
    if loc.is_empty() || loc.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!("invalid redirect Location header for {base_url}"));
    }
    let loc = loc.split('#').next().unwrap_or("");
    if loc.is_empty() {
        return Err(format!("empty redirect Location header for {base_url}"));
    }
    let (base_scheme, base_rest) = base_url.split_once("://").ok_or_else(|| format!("malformed URL: {base_url}"))?;
    let auth_end = base_rest.find(['/', '?', '#']).unwrap_or(base_rest.len());
    let base_authority = &base_rest[..auth_end];
    let after_auth = &base_rest[auth_end..];
    let path_end = after_auth.find(['?', '#']).unwrap_or(after_auth.len());
    let base_path = if after_auth[..path_end].is_empty() { "/" } else { &after_auth[..path_end] };

    if loc.starts_with("//") {
        return Ok(format!("{base_scheme}:{loc}"));
    }
    if loc.starts_with('/') {
        return Ok(format!("{base_scheme}://{base_authority}{loc}"));
    }
    if loc.starts_with('?') {
        return Ok(format!("{base_scheme}://{base_authority}{base_path}{loc}"));
    }
    if let Some((scheme, _)) = loc.split_once("://") {
        if !scheme.is_empty() && !scheme.contains(['/', '?', ':']) {
            return Ok(loc.to_string());
        }
    }
    let first_delim = loc.find(['/', '?']).unwrap_or(loc.len());
    if loc[..first_delim].contains(':') {
        return Err(format!("refused non-HTTPS URL: {loc}"));
    }
    let (rel_path, rel_query) = match loc.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (loc, None),
    };
    let dir_end = base_path.rfind('/').map_or(0, |i| i + 1);
    let merged = normalize_url_path(&format!("{}{rel_path}", &base_path[..dir_end]));
    match rel_query {
        Some(q) => Ok(format!("{base_scheme}://{base_authority}{merged}?{q}")),
        None => Ok(format!("{base_scheme}://{base_authority}{merged}")),
    }
}

fn get_response(
    agent: &Agent,
    url: &str,
    range: Option<(u64, u64)>,
    bearer_token: Option<&str>,
    allow_insecure_local: bool,
) -> Result<Response, String> {
    validate_url(url, allow_insecure_local)?;
    if let Some((start, end)) = range {
        range_len(start, end, url)?;
    }
    let mut current_url = url.to_string();
    let mut current_token = bearer_token.filter(|t| !t.is_empty() && current_url.starts_with("https://"));

    for hop in 0..=MAX_REDIRECTS {
        let mut req = agent.get(&current_url).header("User-Agent", USER_AGENT);
        if let Some((start, end)) = range {
            req = req.header("Range", &format!("bytes={start}-{end}"));
        }
        if let Some(tok) = current_token.filter(|_| current_url.starts_with("https://")) {
            req = req.header("Authorization", &format!("Bearer {tok}"));
        }
        let resp = req.call().map_err(|e| format!("download failed for {current_url}: {e}"))?;
        let status = resp.status().as_u16();
        if !matches!(status, 301 | 302 | 303 | 307 | 308) {
            return Ok(resp);
        }
        let mut locs = resp.headers().get_all("location").iter();
        let loc_hdr = locs.next().ok_or_else(|| format!("HTTP {status} missing Location header for {current_url}"))?;
        if locs.next().is_some() {
            return Err(format!("HTTP {status} had multiple Location headers for {current_url}"));
        }
        let loc = loc_hdr
            .to_str()
            .map_err(|_| format!("HTTP {status} had non-UTF-8 Location header for {current_url}"))?
            .to_string();
        // Drop the redirect response immediately so ureq closes the socket without draining an unbounded body.
        drop(resp);
        if hop == MAX_REDIRECTS {
            return Err(format!("too many redirects (>{MAX_REDIRECTS}) for {url}"));
        }
        let next_url = resolve_redirect_url(&current_url, &loc)?;
        validate_url(&next_url, allow_insecure_local)?;
        if current_url.starts_with("https://") && !next_url.starts_with("https://") {
            return Err(format!("refused HTTPS downgrade redirect to {next_url}"));
        }
        if current_token.is_some() && !same_origin(&current_url, &next_url) {
            current_token = None;
        }
        current_url = next_url;
    }
    Err(format!("too many redirects (>{MAX_REDIRECTS}) for {url}"))
}

fn range_len(start: u64, end: u64, url: &str) -> Result<u64, String> {
    end.checked_sub(start)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| format!("invalid byte range {start}-{end} for {url}"))
}

fn verify_content_range(
    resp: &Response,
    (start, end): (u64, u64),
    expected_size: Option<u64>,
    url: &str,
) -> Result<u64, String> {
    let len = range_len(start, end, url)?;
    let invalid = || format!("invalid Content-Range for {url}: expected bytes {start}-{end}");
    let mut fields = resp.headers().get_all("content-range").iter();
    let header = fields.next().ok_or_else(|| format!("HTTP 206 missing Content-Range header for {url}"))?;
    let (unit, rest) = header.to_str().map_err(|_| invalid())?.trim().split_once(' ').ok_or_else(invalid)?;
    let (bounds, size) = rest.split_once('/').ok_or_else(invalid)?;
    let (first, last) = bounds.split_once('-').ok_or_else(invalid)?;
    let decimal = |s: &str| {
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        s.parse::<u64>().map_err(|_| invalid())
    };
    if fields.next().is_some()
        || !unit.eq_ignore_ascii_case("bytes")
        || decimal(first)? != start
        || decimal(last)? != end
    {
        return Err(invalid());
    }
    if size != "*" || expected_size.is_some() {
        let size = decimal(size)?;
        if size <= end || expected_size.is_some_and(|n| n != size) {
            return Err(invalid());
        }
    }
    if let Some(value) = resp.headers().get("content-length") {
        if decimal(value.to_str().map_err(|_| invalid())?.trim())? != len {
            return Err(invalid());
        }
    }
    Ok(len)
}

fn copy_response<W: Write>(
    mut resp: Response,
    max_bytes: u64,
    range_bytes: Option<u64>,
    url: &str,
    writer: &mut W,
    mut hooks: TransferHooks<'_>,
) -> Result<u64, String> {
    if let Some(cb) = hooks.on_content_length.as_deref_mut() {
        if let Some(len) =
            resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|s| s.trim().parse().ok())
        {
            cb(len);
        }
    }
    let limit = range_bytes.map_or(max_bytes, |len| len.min(max_bytes));
    let written = copy_bounded_with(resp.body_mut().as_reader(), limit, url, writer, hooks)?;
    if range_bytes.is_some_and(|len| len != written) {
        return Err(format!("body length does not match Content-Range for {url}"));
    }
    Ok(written)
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

pub use with_hooks::{stream_resumable_with, stream_to_writer_with};

// Keep the two public signatures compatible with the download callers.
#[allow(clippy::too_many_arguments)]
mod with_hooks {
    use super::*;

    /// Same as [`stream_to_writer`], with optional throttling and progress callbacks.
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
        let resp = get_response(agent, url, byte_range, bearer_token, allow_insecure_local)?;
        let status = resp.status().as_u16();
        let range_bytes = match (byte_range, status) {
            (Some(range), 206) => Some(verify_content_range(&resp, range, None, url)?),
            (Some((start, end)), _) => {
                let note = if status == 200 { " (server ignored HTTP Range)" } else { "" };
                return Err(format!("HTTP Range {start}-{end} failed for {url}: HTTP {status}{note}"));
            }
            (None, 200) => None,
            _ => return Err(format!("download failed for {url}: HTTP {status}")),
        };
        let written = copy_response(resp, max_bytes, range_bytes, url, writer, hooks)?;
        Ok((status, written))
    }

    /// Same as [`stream_resumable`], with optional throttling and progress callbacks.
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
        if resume_from > 0 && resume_from >= expected_total_size {
            return Err(format!("invalid resume offset {resume_from} for size {expected_total_size}"));
        }
        let range = (resume_from > 0).then(|| (resume_from, expected_total_size - 1));
        let resp = get_response(agent, url, range, bearer_token, allow_insecure_local)?;
        let (status, range_bytes) = match (range, resp.status().as_u16()) {
            (Some(range), 206) => {
                let len = verify_content_range(&resp, range, Some(expected_total_size), url)?;
                (ResumeStatus::Partial206, Some(len))
            }
            (_, 200) => (ResumeStatus::Full200, None),
            (_, status) => return Err(format!("download failed for {url}: HTTP {status}")),
        };
        let mut writer = open_writer(status)?;
        let written = copy_response(resp, expected_total_size, range_bytes, url, &mut writer, hooks)?;
        writer.flush().map_err(|e| format!("flush failed for {url}: {e}"))?;
        Ok((status, written))
    }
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

/// Compare SHA-256 digests without branching on the position of the first mismatch.
#[expect(deprecated, reason = "ring 0.17 exposes its fixed-length comparison only through this deprecated API")]
pub(super) fn same_digest(a: &[u8; 32], b: &[u8; 32]) -> bool {
    ring::constant_time::verify_slices_are_equal(a, b).is_ok()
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

    fn serve_once(reply: impl FnOnce(std::net::TcpStream) + Send + 'static) -> (String, std::thread::JoinHandle<()>) {
        use std::io::BufRead;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut request = std::io::BufReader::new(&stream);
            let mut line = String::new();
            while request.read_line(&mut line).unwrap() > 0 && line != "\r\n" {
                line.clear();
            }
            reply(stream);
        });
        (url, handle)
    }

    #[test]
    fn io_hardening_request_timeouts_cover_both_agents() {
        for agent in [build_agent(false), build_metadata_agent(false)] {
            let timeouts = agent.config().timeouts();
            assert!(timeouts.resolve.is_some());
            assert!(timeouts.send_request.is_some());
        }
        assert!(build_agent(false).config().timeouts().recv_body.is_none());
        assert!(build_metadata_agent(false).config().timeouts().recv_body.is_some());
    }

    #[test]
    fn io_hardening_stalled_body_times_out_after_one_byte() {
        let (url, server) = serve_once(|mut stream| {
            stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\na").unwrap();
            // A finite peer wait also lets the test finish if the client loses its timeout.
            stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            if stream.read(&mut [0]).is_err() {
                stream.write_all(b"b").unwrap();
            }
        });
        let mut out = Vec::new();
        let agent = download_agent(true, Duration::from_millis(250), None);
        let result = stream_to_writer(&agent, &url, 2, None, None, true, &mut out);
        server.join().unwrap();
        assert_eq!(out, b"a");
        let error = result.unwrap_err();
        assert!(error.contains("timeout") || error.contains("timed out"), "{error}");
    }

    #[test]
    fn io_hardening_stream_can_outlast_one_idle_period() {
        let (url, server) = serve_once(|mut stream| {
            stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\na").unwrap();
            stream.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
            for byte in b"bcdef" {
                // Send the next byte at each interval unless the client closed the connection.
                match stream.read(&mut [0]) {
                    Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                        stream.write_all(&[*byte]).unwrap();
                    }
                    _ => return,
                }
            }
        });
        let agent = download_agent(true, Duration::from_millis(350), None);
        let result = get_bytes(&agent, &url, 6, None, None, true);
        server.join().unwrap();
        assert_eq!(result.unwrap(), b"abcdef");
    }

    #[test]
    fn io_hardening_206_needs_exact_range_before_writing() {
        for header in ["", "bytes 4-8/9", "bytes 4-7/7", "bytes 4-3/9", "bytes 4-7", "bytes 4-7/+9"] {
            let (url, server) = serve_once(move |mut stream| {
                let field = if header.is_empty() { String::new() } else { format!("Content-Range: {header}\r\n") };
                write!(stream, "HTTP/1.1 206 Partial Content\r\n{field}Content-Length: 4\r\n\r\ndata").unwrap();
            });
            let mut out = Vec::new();
            let result = stream_to_writer(&build_agent(true), &url, 10, Some((4, 7)), None, true, &mut out);
            server.join().unwrap();
            assert!(result.unwrap_err().contains("Content-Range"), "{header}");
            assert!(out.is_empty());
        }
    }

    #[test]
    fn io_hardening_range_body_must_fit_even_without_content_length() {
        for body in ["abc", "abcd", "abcde"] {
            let (url, server) = serve_once(move |mut stream| {
                write!(
                    stream,
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-7/8\r\nConnection: close\r\n\r\n{body}"
                )
                .unwrap();
            });
            let mut out = Vec::new();
            let result = stream_to_writer(&build_agent(true), &url, 10, Some((4, 7)), None, true, &mut out);
            server.join().unwrap();
            assert_eq!(result.is_ok(), body.len() == 4);
            assert!(out.len() <= 4);
        }
    }

    #[test]
    fn io_hardening_resume_checks_the_total_before_opening_the_writer() {
        let (url, server) = serve_once(|mut stream| {
            stream
                .write_all(
                    b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-7/9\r\nContent-Length: 4\r\n\r\ndata",
                )
                .unwrap();
        });
        let result = stream_resumable(&build_agent(true), &url, 8, 4, None, true, |_| -> Result<Vec<u8>, String> {
            panic!("an invalid range must not open the writer")
        });
        server.join().unwrap();
        assert!(result.unwrap_err().contains("Content-Range"));
    }

    #[test]
    fn regression_range_unit_is_case_insensitive() {
        let response = ureq::http::Response::builder()
            .status(206)
            .header("Content-Range", "Bytes 4-7/8")
            .body(ureq::Body::builder().data(Vec::new()))
            .unwrap();
        assert!(verify_content_range(&response, (4, 7), None, "test").is_ok());
        assert!(verify_content_range(&response, (3, 7), None, "test").is_err());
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

    #[test]
    fn w2_cru3_m1_hf_host_enforces_port_and_agent_never_auto_forwards_auth() {
        assert!(!url_matches_hf_host("https://hub.example:9443/repo", Some("https://hub.example:8443")));
        assert!(!url_matches_hf_host("https://huggingface.co:8443/repo", None));
        assert!(!url_matches_hf_host("https://hub.example/repo", Some("https://hub.example:8443")));
        assert!(!url_matches_hf_host("https://hub.example:8443/repo", Some("https://hub.example")));
        assert!(url_matches_hf_host("https://huggingface.co:443/repo", None));
        assert!(url_matches_hf_host("https://hub.example:443/repo", Some("https://hub.example")));
        assert!(url_matches_hf_host("https://hub.example/repo", Some("https://hub.example:443")));
        assert!(url_matches_hf_host("https://hub.example:8443/repo", Some("https://hub.example:8443")));
        assert_eq!(build_agent(false).config().redirect_auth_headers(), RedirectAuthHeaders::Never);
        assert_eq!(build_metadata_agent(false).config().redirect_auth_headers(), RedirectAuthHeaders::Never);
    }

    #[test]
    fn w2_cru3_m2_bounded_redirect_loop_does_not_drain_unbounded_302_body() {
        use std::io::BufRead;
        assert_eq!(build_agent(false).config().max_redirects(), 0);
        assert_eq!(build_metadata_agent(false).config().max_redirects(), 0);

        // 1. 302 with unterminated chunked body larger than max_bytes must be dropped without draining.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                let _ = reader.read_line(&mut req_line);
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                if path == "/start" {
                    let _ = stream.write_all(
                        b"HTTP/1.1 302 Found\r\nLocation: /final\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n0123456789abcdef\r\n",
                    );
                    let _ = stream.flush();
                    // Wait briefly for the client to drop the socket rather than draining forever.
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let _ = stream.read(&mut [0u8; 1]);
                } else {
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndone");
                }
            }
        });
        let start_url = format!("http://{addr}/start");
        let got = get_bytes(&build_agent(true), &start_url, 8, None, None, true).unwrap();
        server.join().unwrap();
        assert_eq!(got, b"done");

        // 2. Redirect to non-local HTTP target is rejected even with allow_insecure_local=true.
        let (evil_url, evil_srv) = serve_once(|mut stream| {
            let _ = stream.write_all(
                b"HTTP/1.1 302 Found\r\nLocation: http://example.com/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        });
        let err = get_bytes(&build_agent(true), &evil_url, 16, None, None, true).unwrap_err();
        evil_srv.join().unwrap();
        assert!(err.contains("refused non-HTTPS URL"), "{err}");

        // 3. Exceeding MAX_REDIRECTS fails cleanly.
        let loop_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let loop_addr = loop_listener.local_addr().unwrap();
        let loop_srv = std::thread::spawn(move || {
            for i in 0..=MAX_REDIRECTS {
                let Ok((mut stream, _)) = loop_listener.accept() else { break };
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                let next = i + 1;
                let _ = write!(
                    stream,
                    "HTTP/1.1 302 Found\r\nLocation: /hop/{next}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
            }
        });
        let loop_err =
            get_bytes(&build_agent(true), &format!("http://{loop_addr}/hop/0"), 16, None, None, true).unwrap_err();
        loop_srv.join().unwrap();
        assert!(loop_err.contains("too many redirects"), "{loop_err}");

        // 4. same_origin and resolve_redirect_url enforce port and scheme boundaries cleanly.
        assert!(same_origin("https://huggingface.co/a", "https://huggingface.co:443/b"));
        assert!(!same_origin("https://huggingface.co/a", "https://huggingface.co:8443/b"));
        assert!(!same_origin("https://hub.example:8443/a", "https://hub.example:9443/b"));
        assert!(!same_origin("https://huggingface.co/a", "http://huggingface.co/a"));
        assert_eq!(
            resolve_redirect_url("https://huggingface.co/org/repo/resolve/main/a.bin", "/api/blob?x=1#frag").unwrap(),
            "https://huggingface.co/api/blob?x=1"
        );
        assert_eq!(
            resolve_redirect_url("https://huggingface.co/org/repo/a/b", "../c?k=v").unwrap(),
            "https://huggingface.co/org/repo/c?k=v"
        );
        assert_eq!(
            resolve_redirect_url("https://huggingface.co/a", "//cdn.hf.co/blob").unwrap(),
            "https://cdn.hf.co/blob"
        );
        assert!(resolve_redirect_url("https://huggingface.co/a", "javascript:alert(1)").is_err());
        assert!(resolve_redirect_url("https://huggingface.co/a", "/bad\r\nheader").is_err());
    }

    #[test]
    fn w2_cru3_r1_m3_relative_redirect_with_url_query_param_resolves_cleanly() {
        let base = "https://huggingface.co/org/repo/resolve/main/model.bin";
        assert_eq!(
            resolve_redirect_url(base, "/download?next=https://cdn.example/blob").unwrap(),
            "https://huggingface.co/download?next=https://cdn.example/blob"
        );
        assert_eq!(
            resolve_redirect_url(base, "?next=https://cdn.example/blob").unwrap(),
            "https://huggingface.co/org/repo/resolve/main/model.bin?next=https://cdn.example/blob"
        );
        assert_eq!(
            resolve_redirect_url(base, "//cdn.example/dl?next=https://other.example/x").unwrap(),
            "https://cdn.example/dl?next=https://other.example/x"
        );
        assert_eq!(
            resolve_redirect_url(base, "sub/file?next=https://cdn.example/blob").unwrap(),
            "https://huggingface.co/org/repo/resolve/main/sub/file?next=https://cdn.example/blob"
        );
        assert!(resolve_redirect_url(base, "http:foo://bar").is_err());
    }
}
