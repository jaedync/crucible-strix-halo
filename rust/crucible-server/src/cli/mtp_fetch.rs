//! Native Rust fetcher and extractor for Qwen4-35B-A3B `mtp_fc_hidden_bf16.safetensors` (Pillar 2 M3b).
//!
//! Mirrors `tools/fetch_qwen4_mtp_bf16.py` with zero Python and zero OpenSSL (`ureq` + `rustls`), adding strict
//! pinned SHA-256 verification before atomically moving the file into `<checkpoint>/mtp_fc_hidden_bf16.safetensors`.
use super::formats;
use super::http_fetch::{self, build_metadata_agent, get_bytes, hex_digest, percent_encode_segment, url_matches_hf_host};
use crucible_chat::pyjson;
use crucible_chat::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Pinned pre-1207 revision of `Qwen/Qwen4-35B-A3B-FP8` whose `mtp.fc_hidden.weight` matches `EXPECTED_TENSOR_SHA256`.
/// Never use `/resolve/main`: upstream HF updates can change `mtp.*` weights and break pre-1207 EXL3 packs.
pub const DEFAULT_BASE_URL: &str =
    "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/4d35041fcd017a5608bd83bb65388757919d029c";
pub const TENSOR_NAME: &str = "mtp.fc_hidden.weight";
pub const EXL3_TRELLIS_NAME: &str = "mtp.fc_hidden.trellis";
pub const OUTPUT_NAME: &str = "mtp_fc_hidden_bf16.safetensors";
pub const EXPECTED_DTYPE: &str = "BF16";
pub const EXPECTED_DIM: i64 = 2048;
pub const EXPECTED_BYTES: usize = (EXPECTED_DIM as usize) * (EXPECTED_DIM as usize) * 2;
/// Pinned SHA-256 of the raw 8,388,608-byte BF16 `mtp.fc_hidden.weight` tensor from `Qwen/Qwen4-35B-A3B-FP8`.
pub const EXPECTED_TENSOR_SHA256: &str = "ce2ea0928ac4089db91bbc728e58772739df139f128764e005b1efadf05f15ef";

const MAX_INDEX_BYTES: u64 = 8 << 20;
const MAX_HEADER_BYTES: u64 = 16 << 20;

/// Options controlling `mtp_fc_hidden_bf16.safetensors` auto-fetch or manual fetch.
#[derive(Clone, Debug)]
pub struct MtpFetchOptions {
    pub base_url: String,
    pub expected_sha256: Option<String>,
    pub allow_insecure_local: bool,
    pub offline: bool,
    pub force: bool,
}

impl Default for MtpFetchOptions {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.into(),
            expected_sha256: Some(EXPECTED_TENSOR_SHA256.into()),
            allow_insecure_local: false,
            offline: false,
            force: false,
        }
    }
}

/// True when `checkpoint` is a Qwen4 EXL3 pack whose `model.safetensors.index.json` quantizes `mtp.fc_hidden`
/// (`mtp.fc_hidden.trellis` present without BF16 `mtp.fc_hidden.weight`) and `mtp_fc_hidden_bf16.safetensors` is
/// not yet present.
pub fn needs_mtp_patch(checkpoint: &Path) -> bool {
    if !formats::is_qwen4_moe(checkpoint) {
        return false;
    }
    if checkpoint.join(OUTPUT_NAME).is_file() {
        return false;
    }
    let Ok(text) = fs::read_to_string(checkpoint.join("model.safetensors.index.json")) else {
        return false;
    };
    let Ok(doc) = pyjson::loads(&text) else {
        return false;
    };
    let Some(Value::Dict(wm)) = doc.get("weight_map") else {
        return false;
    };
    wm.contains_key(EXL3_TRELLIS_NAME) && !wm.contains_key(TENSOR_NAME)
}

fn shard_name_from_index(index_bytes: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(index_bytes)
        .map_err(|e| format!("model.safetensors.index.json is not UTF-8: {e}"))?;
    let doc = pyjson::loads(text).map_err(|e| format!("invalid model.safetensors.index.json: {e}"))?;
    let shard = doc
        .get("weight_map")
        .and_then(|w| w.get(TENSOR_NAME))
        .and_then(Value::as_str)
        .ok_or_else(|| format!("could not find {TENSOR_NAME} in model.safetensors.index.json"))?;
    if shard.is_empty() || shard == "." || shard == ".." || shard.contains('/') || shard.contains('\\') {
        return Err(format!("invalid shard filename in index: {shard:?}"));
    }
    Ok(shard.to_string())
}

fn validate_tensor_meta(header: &Value) -> Result<(u64, u64), String> {
    let info = header
        .get(TENSOR_NAME)
        .filter(|v| matches!(v, Value::Dict(_)))
        .ok_or_else(|| format!("tensor {TENSOR_NAME:?} not found in safetensors header"))?;
    let dtype = info.get("dtype").and_then(Value::as_str).unwrap_or("");
    if dtype != EXPECTED_DTYPE {
        return Err(format!("{TENSOR_NAME} has dtype {dtype:?}, expected {EXPECTED_DTYPE:?}"));
    }
    let shape_ok = match info.get("shape") {
        Some(Value::List(items)) if items.len() == 2 => {
            matches!((&items[0], &items[1]), (Value::Int(EXPECTED_DIM), Value::Int(EXPECTED_DIM)))
        }
        _ => false,
    };
    if !shape_ok {
        return Err(format!("{TENSOR_NAME} has unexpected shape (expected [{EXPECTED_DIM}, {EXPECTED_DIM}])"));
    }
    let (start, end) = match info.get("data_offsets") {
        Some(Value::List(items)) if items.len() == 2 => match (&items[0], &items[1]) {
            (Value::Int(s), Value::Int(e)) if *s >= 0 && *e >= *s => (*s as u64, *e as u64),
            _ => return Err(format!("{TENSOR_NAME} has invalid data_offsets")),
        },
        _ => return Err(format!("{TENSOR_NAME} has invalid data_offsets")),
    };
    if end - start != EXPECTED_BYTES as u64 {
        return Err(format!("{TENSOR_NAME} has {} bytes, expected {EXPECTED_BYTES}", end - start));
    }
    Ok((start, end))
}

fn parse_header_len(raw: &[u8]) -> Result<u64, String> {
    let arr: [u8; 8] = raw.try_into().map_err(|_| "truncated safetensors header length".to_string())?;
    let len = u64::from_le_bytes(arr);
    if len == 0 || len > MAX_HEADER_BYTES {
        return Err(format!("invalid safetensors header length {len}"));
    }
    Ok(len)
}

fn verify_sha256(raw: &[u8], expected: Option<&str>) -> Result<String, String> {
    let digest = hex_digest(&Sha256::digest(raw));
    if let Some(want) = expected {
        let want_norm = want.trim().to_ascii_lowercase();
        if digest != want_norm {
            return Err(format!("{OUTPUT_NAME}: SHA-256 mismatch (expected {want_norm}, got {digest})"));
        }
    }
    Ok(digest)
}

/// Extract raw 8,388,608-byte BF16 `mtp.fc_hidden.weight` from a local FP8/BF16 Qwen4 checkpoint directory.
pub fn extract_from_local(src_dir: &Path) -> Result<Vec<u8>, String> {
    let index_path = src_dir.join("model.safetensors.index.json");
    let index_bytes = fs::read(&index_path).map_err(|e| format!("cannot read {}: {e}", index_path.display()))?;
    let shard_name = shard_name_from_index(&index_bytes)?;
    let shard_path = src_dir.join(&shard_name);
    let mut f = File::open(&shard_path).map_err(|e| format!("cannot open {}: {e}", shard_path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).map_err(|e| format!("truncated safetensors file {}: {e}", shard_path.display()))?;
    let hdr_len = parse_header_len(&len_buf)?;
    let mut hdr_buf = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_buf).map_err(|e| format!("short header read from {}: {e}", shard_path.display()))?;
    let hdr_str = std::str::from_utf8(&hdr_buf).map_err(|e| format!("safetensors header is not UTF-8: {e}"))?;
    let header = pyjson::loads(hdr_str).map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
    let (start, _end) = validate_tensor_meta(&header)?;
    f.seek(SeekFrom::Start(8 + hdr_len + start)).map_err(|e| format!("seek failed in {}: {e}", shard_path.display()))?;
    let mut raw = vec![0u8; EXPECTED_BYTES];
    f.read_exact(&mut raw).map_err(|e| format!("short tensor read from {}: {e}", shard_path.display()))?;
    Ok(raw)
}

/// Fetch raw 8,388,608-byte BF16 `mtp.fc_hidden.weight` via HTTP Range requests over HTTPS (`rustls`).
pub fn fetch_from_http(base_url: &str, allow_insecure_local: bool) -> Result<Vec<u8>, String> {
    let base = base_url.trim_end_matches('/');
    let agent = build_metadata_agent(allow_insecure_local);
    // Only send HF_TOKEN to huggingface.co (or the configured HF_ENDPOINT host), never to arbitrary mirrors.
    let hf_endpoint = std::env::var("HF_ENDPOINT").ok();
    let token = if url_matches_hf_host(base, hf_endpoint.as_deref()) {
        std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
    } else {
        None
    };
    let tok = token.as_deref();

    let index_url = format!("{base}/model.safetensors.index.json");
    let index_bytes = get_bytes(&agent, &index_url, MAX_INDEX_BYTES, None, tok, allow_insecure_local)?;
    let shard_name = shard_name_from_index(&index_bytes)?;
    let shard_url = format!("{base}/{}", percent_encode_segment(&shard_name));

    let len_raw = get_bytes(&agent, &shard_url, 8, Some((0, 7)), tok, allow_insecure_local)?;
    let hdr_len = parse_header_len(&len_raw)?;
    let hdr_raw = get_bytes(&agent, &shard_url, hdr_len, Some((8, 8 + hdr_len - 1)), tok, allow_insecure_local)?;
    if hdr_raw.len() as u64 != hdr_len {
        return Err(format!("short header read: got {}, expected {hdr_len}", hdr_raw.len()));
    }
    let hdr_str = std::str::from_utf8(&hdr_raw).map_err(|e| format!("safetensors header is not UTF-8: {e}"))?;
    let header = pyjson::loads(hdr_str).map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
    let (start, end) = validate_tensor_meta(&header)?;

    let offset = 8u64.checked_add(hdr_len).and_then(|v| v.checked_add(start)).ok_or("offset overflow")?;
    let last = 8u64
        .checked_add(hdr_len)
        .and_then(|v| v.checked_add(end))
        .and_then(|v| v.checked_sub(1))
        .ok_or("end offset overflow")?;
    let raw = get_bytes(&agent, &shard_url, EXPECTED_BYTES as u64, Some((offset, last)), tok, allow_insecure_local)?;
    if raw.len() != EXPECTED_BYTES {
        return Err(format!("short tensor read: got {}, expected {EXPECTED_BYTES}", raw.len()));
    }
    Ok(raw)
}

/// Atomically write `mtp_fc_hidden_bf16.safetensors` via `<out>.tmp.<pid>` + `rename`.
pub fn write_patch_safetensors(out_path: &Path, raw: &[u8]) -> Result<(), String> {
    if raw.len() != EXPECTED_BYTES {
        return Err(format!("unexpected tensor byte count: {} (expected {EXPECTED_BYTES})", raw.len()));
    }
    let hdr = format!(
        "{{\"{TENSOR_NAME}\":{{\"dtype\":\"{EXPECTED_DTYPE}\",\"shape\":[{EXPECTED_DIM},{EXPECTED_DIM}],\"data_offsets\":[0,{EXPECTED_BYTES}]}}}}"
    );
    let hdr_bytes = hdr.as_bytes();
    let tmp_name = format!("{OUTPUT_NAME}.tmp.{}", std::process::id());
    let tmp_path = out_path.with_file_name(tmp_name);
    let write_res = (|| -> Result<(), String> {
        let mut f = File::create(&tmp_path).map_err(|e| format!("cannot create {}: {e}", tmp_path.display()))?;
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .and_then(|()| f.write_all(hdr_bytes))
            .and_then(|()| f.write_all(raw))
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("write failed for {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, out_path)
            .map_err(|e| format!("rename {} -> {} failed: {e}", tmp_path.display(), out_path.display()))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Ensure `mtp_fc_hidden_bf16.safetensors` is present in `checkpoint` when `needs_mtp_patch(checkpoint)` is true.
/// Returns `Ok(Some(digest))` if fetched and written, `Ok(None)` if not needed, or `Err(msg)` if `--offline` or fetch failed.
pub fn ensure_mtp_patch(checkpoint: &Path, opts: &MtpFetchOptions) -> Result<Option<String>, String> {
    let out_path = checkpoint.join(OUTPUT_NAME);
    if !opts.force && !needs_mtp_patch(checkpoint) {
        return Ok(None);
    }
    if opts.offline {
        return Err(format!(
            "{} is a Qwen4 EXL3 checkpoint without {OUTPUT_NAME}, and --offline is set. \
             Copy {OUTPUT_NAME} into the checkpoint folder, extract it from a local FP8/BF16 checkpoint with \
             `crucible fetch-mtp --from-local <fp8-dir> {}`, or start with `--no-auto-mtp`.",
            checkpoint.display(),
            checkpoint.display()
        ));
    }
    http_fetch::validate_url(&opts.base_url, opts.allow_insecure_local)?;
    let raw = fetch_from_http(&opts.base_url, opts.allow_insecure_local)?;
    let digest = verify_sha256(&raw, opts.expected_sha256.as_deref())?;
    write_patch_safetensors(&out_path, &raw)?;
    Ok(Some(digest))
}

/// Extract from `from_local` (or download over HTTP when `from_local` is `None`), verify SHA-256, and write to `target_dir`.
pub fn fetch_or_extract(target_dir: &Path, from_local: Option<&Path>, opts: &MtpFetchOptions) -> Result<String, String> {
    if !target_dir.is_dir() {
        return Err(format!("target directory does not exist: {}", target_dir.display()));
    }
    let out_path = target_dir.join(OUTPUT_NAME);
    if out_path.exists() && !opts.force {
        return Err(format!("already exists: {} (pass --force to overwrite)", out_path.display()));
    }
    let raw = match from_local {
        Some(src) => extract_from_local(src)?,
        None => {
            if opts.offline {
                return Err("--offline is set and --from-local was not provided".into());
            }
            fetch_from_http(&opts.base_url, opts.allow_insecure_local)?
        }
    };
    let digest = verify_sha256(&raw, opts.expected_sha256.as_deref())?;
    write_patch_safetensors(&out_path, &raw)?;
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;

    fn make_mock_shard(raw: &[u8]) -> Vec<u8> {
        let prefix = b"PADDING_BYTES_BEFORE_TENSOR";
        let start = prefix.len();
        let end = start + raw.len();
        let hdr = format!(
            "{{\"other\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}},\"{TENSOR_NAME}\":{{\"dtype\":\"{EXPECTED_DTYPE}\",\"shape\":[{EXPECTED_DIM},{EXPECTED_DIM}],\"data_offsets\":[{start},{end}]}}}}"
        );
        let mut blob = Vec::with_capacity(8 + hdr.len() + end);
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(prefix);
        blob.extend_from_slice(raw);
        blob
    }

    fn spawn_range_server(index: Vec<u8>, shard: Vec<u8>) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let index = Arc::new(index);
        let shard = Arc::new(shard);
        let handle = std::thread::spawn(move || {
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    break;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range: Option<(usize, usize)> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        if let Some((a, b)) = v.trim().split_once('-') {
                            if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>()) {
                                range = Some((s, e));
                            }
                        }
                    }
                }
                let body = if path.ends_with("index.json") { &index } else { &shard };
                if let Some((s, e)) = range {
                    let slice = &body[s..=e.min(body.len() - 1)];
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(slice);
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                }
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), handle)
    }

    #[test]
    fn default_base_url_uses_pinned_40_hex_revision() {
        assert!(!DEFAULT_BASE_URL.contains("/resolve/main"), "unpinned URL: {DEFAULT_BASE_URL}");
        let rev = DEFAULT_BASE_URL
            .rsplit_once("/resolve/")
            .map(|(_, r)| r)
            .expect("DEFAULT_BASE_URL must contain /resolve/<sha>");
        assert_eq!(rev.len(), 40, "expected 40-hex commit SHA, got {rev:?}");
        assert!(rev.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "non-hex rev: {rev:?}");
        assert_eq!(rev, "4d35041fcd017a5608bd83bb65388757919d029c");
        let defaults = MtpFetchOptions::default();
        assert_eq!(defaults.base_url, DEFAULT_BASE_URL);
        assert_eq!(defaults.expected_sha256.as_deref(), Some(EXPECTED_TENSOR_SHA256));
    }

    #[test]
    fn needs_mtp_patch_and_offline_fail_closed() {
        let dir = std::env::temp_dir().join(format!("crucible-mtp-need-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
        )
        .unwrap();
        assert!(needs_mtp_patch(&dir));

        let opts = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };
        let err = ensure_mtp_patch(&dir, &opts).unwrap_err();
        assert!(err.contains("--offline") && err.contains("fetch-mtp"), "err={err}");
        assert!(!dir.join(OUTPUT_NAME).exists());

        // FP8 checkpoint that already has BF16 mtp.fc_hidden.weight does NOT need patching.
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.fc_hidden.weight":"shard-32.safetensors"}}"#,
        )
        .unwrap();
        assert!(!needs_mtp_patch(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_range_fetch_verifies_sha256_and_writes_atomically() {
        let dir = std::env::temp_dir().join(format!("crucible-mtp-http-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
        )
        .unwrap();

        let raw: Vec<u8> = (0..EXPECTED_BYTES).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
        let good_sha = hex_digest(&Sha256::digest(&raw));
        let shard = make_mock_shard(&raw);
        let index = br#"{"weight_map":{"mtp.fc_hidden.weight":"shard-32.safetensors"}}"#.to_vec();

        // Default pinned EXPECTED_TENSOR_SHA256 must fail closed on HTTP fetch and leave no file behind.
        let (url_bad, h1) = spawn_range_server(index.clone(), shard.clone());
        let bad_opts = MtpFetchOptions {
            base_url: url_bad,
            allow_insecure_local: true,
            ..MtpFetchOptions::default()
        };
        let err = ensure_mtp_patch(&dir, &bad_opts).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "err={err}");
        assert!(!dir.join(OUTPUT_NAME).exists());
        let _ = h1.join();

        // fetch_or_extract (--from-local) must also enforce default EXPECTED_TENSOR_SHA256 fail-closed.
        let src_dir = dir.join("local-src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("model.safetensors.index.json"), &index).unwrap();
        fs::write(src_dir.join("shard-32.safetensors"), &shard).unwrap();
        let err_local = fetch_or_extract(&dir, Some(&src_dir), &MtpFetchOptions::default()).unwrap_err();
        assert!(err_local.contains("SHA-256 mismatch"), "err={err_local}");
        assert!(!dir.join(OUTPUT_NAME).exists());

        // Good SHA-256 downloads, verifies, and writes a readable safetensors patch file.
        let (url_ok, h2) = spawn_range_server(index, shard);
        let ok_opts = MtpFetchOptions {
            base_url: url_ok,
            expected_sha256: Some(good_sha.clone()),
            allow_insecure_local: true,
            offline: false,
            force: false,
        };
        let got = ensure_mtp_patch(&dir, &ok_opts).unwrap();
        assert_eq!(got.as_deref(), Some(good_sha.as_str()));
        assert!(dir.join(OUTPUT_NAME).is_file());
        assert!(!needs_mtp_patch(&dir));
        let _ = h2.join();

        // Local extraction round-trip reads back the exact tensor.
        let out_bytes = fs::read(dir.join(OUTPUT_NAME)).unwrap();
        let hdr_len = u64::from_le_bytes(out_bytes[..8].try_into().unwrap()) as usize;
        assert_eq!(&out_bytes[8 + hdr_len..], raw.as_slice());

        let _ = fs::remove_dir_all(&dir);
    }
}
