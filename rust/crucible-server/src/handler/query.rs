//! The query parameters of the GET routes.
use crate::error::ApiError;

/// Parse optional `?digest=full` or `?digest=manifest` on `GET /v1/identity`.
pub fn identity_full_digest(query: &str) -> Result<bool, ApiError> {
    let mut full = false;
    for pair in query.split(['&', ';']) {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode(k) == "digest" {
            let value = percent_decode(v);
            match value.as_str() {
                "full" => full = true,
                "" | "manifest" => full = false,
                _ => return Err(ApiError::param("digest must be 'full' or 'manifest'.", "digest")),
            }
        }
    }
    Ok(full)
}

/// http.trace_since
pub fn trace_since(query: &str) -> Result<f64, ApiError> {
    let mut since = "0".to_string();
    for pair in query.split(['&', ';']) {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode(k) == "since" {
            since = percent_decode(v);
        }
    }
    let value = crate::api::py_float(&since)
        .ok_or_else(|| ApiError::param("since must be a number of server monotonic seconds.", "since"))?;
    if !value.is_finite() {
        return Err(ApiError::param("since must be finite.", "since"));
    }
    Ok(value)
}

/// urllib.parse.unquote_plus as parse_qs applies it (+ is a space).
fn percent_decode(text: &str) -> String {
    let bytes = text.replace('+', " ").into_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < bytes.len() {
        // unquote takes exactly two hex digits; from_str_radix alone would also take a sign.
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
        {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(b) = hex {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
