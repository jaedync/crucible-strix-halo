//! Native Rust fetcher and extractor for Qwen4-35B-A3B `mtp_fc_hidden_bf16.safetensors` (Pillar 2 M3b).
//!
//! Mirrors `tools/fetch_qwen4_mtp_bf16.py` with zero Python and zero OpenSSL (`ureq` + `rustls`), adding strict
//! pinned SHA-256 verification before atomically moving the file into `<checkpoint>/mtp_fc_hidden_bf16.safetensors`.
use super::formats;
use super::http_fetch::{self, build_metadata_agent, get_bytes, hex_digest, percent_encode_segment, url_matches_hf_host};
use super::stage_swap::{self, SAFETENSORS_HEADER_JSON_LIMITS, WEIGHT_INDEX_JSON_LIMITS};
use crucible_chat::pyjson::{self, LoadOptions};
use crucible_chat::Value;
use ring::rand::{SecureRandom, SystemRandom};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::Duration;

const ORPHAN_TMP_MIN_AGE: Duration = Duration::from_secs(600);

/// Pinned pre-1207 revision of `Qwen/Qwen4-35B-A3B-FP8` whose `mtp.fc_hidden.weight` matches `EXPECTED_TENSOR_SHA256`.
/// Never use `/resolve/main`: upstream HF updates can change `mtp.*` weights and break pre-1207 EXL3 packs.
pub const DEFAULT_BASE_URL: &str =
    "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/4d35041fcd017a5608bd83bb65388757919d029c";
/// Pinned Dec 7 (`1207`) revision of `Qwen/Qwen4-35B-A3B-FP8` whose `mtp.fc_hidden.weight` matches `MTP_1207_TENSOR_SHA256`.
pub const MTP_1207_BASE_URL: &str =
    "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/96ea0a8503cae69ab63ba4710bce595e50d2998e";
pub const TENSOR_NAME: &str = "mtp.fc_hidden.weight";
pub const EXL3_TRELLIS_NAME: &str = "mtp.fc_hidden.trellis";
pub const MTP_NORM_TENSOR_NAME: &str = "mtp.pre_fc_norm_embedding.weight";
pub const MTP_SIDECAR_SHARD_NAME: &str = "mtp4.safetensors";
pub const OUTPUT_NAME: &str = "mtp_fc_hidden_bf16.safetensors";
pub const EXPECTED_DTYPE: &str = "BF16";
pub const EXPECTED_DIM: i64 = 2048;
pub const MTP_NORM_DIM: usize = 2048;
pub const EXPECTED_BYTES: usize = (EXPECTED_DIM as usize) * (EXPECTED_DIM as usize) * 2;
/// Pinned SHA-256 of the raw 8,388,608-byte BF16 `mtp.fc_hidden.weight` tensor from pre-1207 `Qwen/Qwen4-35B-A3B-FP8`.
pub const EXPECTED_TENSOR_SHA256: &str = "ce2ea0928ac4089db91bbc728e58772739df139f128764e005b1efadf05f15ef";
/// Pinned SHA-256 of the raw 8,388,608-byte BF16 `mtp.fc_hidden.weight` tensor from `1207` `Qwen/Qwen4-35B-A3B-FP8`.
pub const MTP_1207_TENSOR_SHA256: &str = "d9f589995e5eba5bd834334a6c41546e6582fe8f71a942528ddcda5f1d7e240e";
/// Pinned SHA-256 of the raw 4,096-byte BF16 `mtp.pre_fc_norm_embedding.weight` tensor from pre-1207 `Qwen/Qwen4-35B-A3B-FP8`.
pub const PRE_1207_NORM_SHA256: &str = "e7c52316fffec91d620987adaf10916646ff87b3a520473053646e3fa80afbad";
/// Pinned SHA-256 of the raw 4,096-byte BF16 `mtp.pre_fc_norm_embedding.weight` tensor from `1207` `Qwen/Qwen4-35B-A3B-FP8`.
pub const MTP_1207_NORM_SHA256: &str = "3ec9e57faf8f7a2a61e0f0e3a02f10ef7586d09f1b7e68a1c4a36e92825a36c5";

pub(crate) const MAX_INDEX_BYTES: u64 = 64 << 20;
const MAX_HEADER_BYTES: u64 = 100 << 20;
pub(crate) const MAX_TOKENIZER_JSON_BYTES: u64 = 64 << 20;

/// Open an existing regular file without blocking on FIFOs or device nodes.
/// Intentionally omits `O_NOFOLLOW` so Hugging Face snapshot symlinks to `../../blobs/<oid>` work.
pub(crate) fn open_regular_file(path: &Path) -> std::io::Result<(File, u64)> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    let meta = f.metadata()?;
    if meta.is_dir() {
        return Err(std::io::Error::from_raw_os_error(libc::EISDIR));
    }
    if !meta.file_type().is_file() {
        return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
    }
    Ok((f, meta.len()))
}

/// Read at most `max_bytes` from a regular file, failing with `EFBIG` if it is larger.
pub(crate) fn read_bounded_file(path: &Path, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    let (f, len) = open_regular_file(path)?;
    if len > max_bytes {
        return Err(std::io::Error::from_raw_os_error(libc::EFBIG));
    }
    let mut buf = Vec::new();
    f.take(max_bytes.saturating_add(1)).read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(std::io::Error::from_raw_os_error(libc::EFBIG));
    }
    Ok(buf)
}

/// Read at most `max_bytes` of UTF-8 text from a regular file.
pub(crate) fn read_bounded_utf8(path: &Path, max_bytes: u64) -> std::io::Result<String> {
    let bytes = read_bounded_file(path, max_bytes)?;
    String::from_utf8(bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Known upstream Qwen4-35B-A3B MTP head weight generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpRevision {
    /// Original release (`Qwen/Qwen4-35B-A3B-FP8` @ `4d35041fcd017a5608bd83bb65388757919d029c`).
    Pre1207,
    /// Dec 7 (`1207`) update (`Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a8503cae69ab63ba4710bce595e50d2998e`).
    Rev1207,
}

impl MtpRevision {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pre1207 => "pre-1207",
            Self::Rev1207 => "1207",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pre-1207" | "pre1207" => Some(Self::Pre1207),
            "1207" | "rev1207" => Some(Self::Rev1207),
            _ => None,
        }
    }
}

/// Result of inspecting a checkpoint's `mtp.pre_fc_norm_embedding.weight` fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpRevisionProbe {
    Known(MtpRevision),
    Unknown,
    Missing,
}

/// Pinned URL and SHA-256 table for known Qwen4-35B-A3B MTP revisions (injectable in unit tests).
#[derive(Clone, Debug)]
pub struct MtpRevisionTable {
    pub pre_1207_norm_sha256: String,
    pub rev_1207_norm_sha256: String,
    pub pre_1207_fc_sha256: String,
    pub rev_1207_fc_sha256: String,
    pub pre_1207_base_url: String,
    pub rev_1207_base_url: String,
}

impl Default for MtpRevisionTable {
    fn default() -> Self {
        Self {
            pre_1207_norm_sha256: PRE_1207_NORM_SHA256.into(),
            rev_1207_norm_sha256: MTP_1207_NORM_SHA256.into(),
            pre_1207_fc_sha256: EXPECTED_TENSOR_SHA256.into(),
            rev_1207_fc_sha256: MTP_1207_TENSOR_SHA256.into(),
            pre_1207_base_url: DEFAULT_BASE_URL.into(),
            rev_1207_base_url: MTP_1207_BASE_URL.into(),
        }
    }
}

impl MtpRevisionTable {
    pub fn base_url(&self, rev: MtpRevision) -> &str {
        match rev {
            MtpRevision::Pre1207 => &self.pre_1207_base_url,
            MtpRevision::Rev1207 => &self.rev_1207_base_url,
        }
    }

    pub fn fc_sha256(&self, rev: MtpRevision) -> &str {
        match rev {
            MtpRevision::Pre1207 => &self.pre_1207_fc_sha256,
            MtpRevision::Rev1207 => &self.rev_1207_fc_sha256,
        }
    }

    pub fn match_norm_sha(&self, digest: &str) -> Option<MtpRevision> {
        if digest == self.pre_1207_norm_sha256 {
            Some(MtpRevision::Pre1207)
        } else if digest == self.rev_1207_norm_sha256 {
            Some(MtpRevision::Rev1207)
        } else {
            None
        }
    }

    pub fn match_fc_sha(&self, digest: &str) -> Option<MtpRevision> {
        if digest == self.pre_1207_fc_sha256 {
            Some(MtpRevision::Pre1207)
        } else if digest == self.rev_1207_fc_sha256 {
            Some(MtpRevision::Rev1207)
        } else {
            None
        }
    }
}

/// Classification of what `crucible serve` should do for `<checkpoint>/mtp_fc_hidden_bf16.safetensors`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpPatchAction {
    NotNeeded,
    Fetch(MtpRevision),
    ReplaceMismatch { expected: MtpRevision, found: MtpRevision, quantized_base: bool },
}

/// Outcome returned when `ensure_mtp_patch` writes or replaces `mtp_fc_hidden_bf16.safetensors`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpPatchApplied {
    pub revision: MtpRevision,
    pub sha256: String,
    pub replaced_revision: Option<MtpRevision>,
}

/// Options controlling `mtp_fc_hidden_bf16.safetensors` auto-fetch or manual fetch.
#[derive(Clone, Debug)]
pub struct MtpFetchOptions {
    pub base_url: String,
    pub expected_sha256: Option<String>,
    pub revision: Option<MtpRevision>,
    pub allow_insecure_local: bool,
    pub offline: bool,
    pub force: bool,
}

impl Default for MtpFetchOptions {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.into(),
            expected_sha256: Some(EXPECTED_TENSOR_SHA256.into()),
            revision: None,
            allow_insecure_local: false,
            offline: false,
            force: false,
        }
    }
}

fn is_plain_shard_name(shard: &str) -> bool {
    !shard.is_empty() && shard != "." && shard != ".." && !shard.contains('/') && !shard.contains('\\')
}

fn open_safetensors_header(path: &Path) -> Result<(File, u64, u64, Value), String> {
    let (mut f, file_len) =
        open_regular_file(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    if file_len < 8 {
        return Err(format!("truncated safetensors file {}", path.display()));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("truncated safetensors file {}: {e}", path.display()))?;
    let hdr_len = parse_header_len(&len_buf)?;
    if hdr_len > file_len.saturating_sub(8) {
        return Err(format!(
            "safetensors header length {hdr_len} exceeds file size {file_len} in {}",
            path.display()
        ));
    }
    let mut hdr_buf = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_buf)
        .map_err(|e| format!("short header read from {}: {e}", path.display()))?;
    let hdr_str = std::str::from_utf8(&hdr_buf).map_err(|e| format!("safetensors header is not UTF-8: {e}"))?;
    let header = pyjson::loads_with_limits(hdr_str, LoadOptions::default(), SAFETENSORS_HEADER_JSON_LIMITS)
        .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
    Ok((f, file_len, hdr_len, header))
}

pub(super) fn read_safetensors_header(path: &Path) -> Option<(u64, Value)> {
    let (_f, _file_len, hdr_len, header) = open_safetensors_header(path).ok()?;
    Some((hdr_len, header))
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let frac = (bits as u32) & 0x03ff;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn read_norm_tensor_bf16(path: &Path) -> Option<Vec<u8>> {
    let (mut f, file_len, hdr_len, header) = open_safetensors_header(path).ok()?;
    let info = header.get(MTP_NORM_TENSOR_NAME)?;
    let dtype = info.get("dtype").and_then(Value::as_str)?;
    let shape_ok = match info.get("shape") {
        Some(Value::List(items)) if items.len() == 1 => matches!(items[0], Value::Int(d) if d == MTP_NORM_DIM as i64),
        _ => false,
    };
    if !shape_ok {
        return None;
    }
    let (start, end) = match info.get("data_offsets") {
        Some(Value::List(items)) if items.len() == 2 => match (&items[0], &items[1]) {
            (Value::Int(s), Value::Int(e)) if *s >= 0 && *e >= *s => (*s as u64, *e as u64),
            _ => return None,
        },
        _ => return None,
    };
    let expected_bytes = match dtype {
        "BF16" | "F16" => (MTP_NORM_DIM * 2) as u64,
        "F32" => (MTP_NORM_DIM * 4) as u64,
        _ => return None,
    };
    if end - start != expected_bytes {
        return None;
    }
    let offset = 8u64.checked_add(hdr_len)?.checked_add(start)?;
    if offset.checked_add(expected_bytes)? > file_len {
        return None;
    }
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut raw = vec![0u8; expected_bytes as usize];
    f.read_exact(&mut raw).ok()?;
    match dtype {
        "BF16" => Some(raw),
        "F16" => {
            let mut out = Vec::with_capacity(MTP_NORM_DIM * 2);
            for &[lo, hi] in raw.as_chunks::<2>().0 {
                let bf = f32_to_bf16_rne(f16_to_f32(u16::from_le_bytes([lo, hi])));
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Some(out)
        }
        "F32" => {
            let mut out = Vec::with_capacity(MTP_NORM_DIM * 2);
            for &chunk in raw.as_chunks::<4>().0 {
                let bf = f32_to_bf16_rne(f32::from_le_bytes(chunk));
                out.extend_from_slice(&bf.to_le_bytes());
            }
            Some(out)
        }
        _ => None,
    }
}

fn read_existing_patch_sha256(path: &Path) -> Option<String> {
    let (mut f, file_len, hdr_len, header) = open_safetensors_header(path).ok()?;
    let (start, _end) = validate_tensor_meta(&header).ok()?;
    let offset = 8u64.checked_add(hdr_len)?.checked_add(start)?;
    if offset.checked_add(EXPECTED_BYTES as u64)? > file_len {
        return None;
    }
    f.seek(SeekFrom::Start(offset)).ok()?;
    let mut raw = vec![0u8; EXPECTED_BYTES];
    f.read_exact(&mut raw).ok()?;
    Some(hex_digest(&Sha256::digest(&raw)))
}

fn read_bounded_index(path: &Path) -> Result<Vec<u8>, String> {
    read_bounded_file(path, MAX_INDEX_BYTES).map_err(|e| {
        if e.raw_os_error() == Some(libc::EFBIG) {
            format!("{} exceeds {MAX_INDEX_BYTES} byte limit", path.display())
        } else {
            format!("cannot read {}: {e}", path.display())
        }
    })
}

fn random_hex_suffix() -> Result<String, String> {
    let mut raw = [0u8; 8];
    SystemRandom::new()
        .fill(&mut raw)
        .map_err(|_| "cannot read random bytes from the system".to_string())?;
    Ok(raw.iter().map(|b| format!("{b:02x}")).collect())
}

/// Probe `checkpoint` (`mtp4.safetensors` first, then `model.safetensors.index.json`) to classify its
/// `mtp.pre_fc_norm_embedding.weight` fingerprint against `table`.
pub fn probe_mtp_revision_with(checkpoint: &Path, table: &MtpRevisionTable) -> MtpRevisionProbe {
    let sidecar = checkpoint.join(MTP_SIDECAR_SHARD_NAME);
    let mut norm_bytes = if sidecar.is_file() { read_norm_tensor_bf16(&sidecar) } else { None };
    if norm_bytes.is_none() {
        if let Ok(bytes) = read_bounded_index(&checkpoint.join("model.safetensors.index.json")) {
            if let Ok(text) = std::str::from_utf8(&bytes) {
                if let Ok(doc) = pyjson::loads_with_limits(text, LoadOptions::default(), WEIGHT_INDEX_JSON_LIMITS) {
                    if let Some(shard) = doc
                        .get("weight_map")
                        .and_then(|w| w.get(MTP_NORM_TENSOR_NAME))
                        .and_then(Value::as_str)
                        .filter(|s| is_plain_shard_name(s))
                    {
                        let shard_path = checkpoint.join(shard);
                        if shard_path.is_file() {
                            norm_bytes = read_norm_tensor_bf16(&shard_path);
                        }
                    }
                }
            }
        }
    }
    let Some(bytes) = norm_bytes else {
        return MtpRevisionProbe::Missing;
    };
    let digest = hex_digest(&Sha256::digest(&bytes));
    match table.match_norm_sha(&digest) {
        Some(rev) => MtpRevisionProbe::Known(rev),
        None => MtpRevisionProbe::Unknown,
    }
}

pub fn probe_mtp_revision(checkpoint: &Path) -> MtpRevisionProbe {
    probe_mtp_revision_with(checkpoint, &MtpRevisionTable::default())
}

/// True when the checkpoint's effective `mtp.fc_hidden` (`mtp4.safetensors` winning over `index.json`)
/// is EXL3-quantized (`mtp.fc_hidden.trellis` present without BF16 `mtp.fc_hidden.weight`).
pub fn has_quantized_mtp_fc_hidden(checkpoint: &Path) -> bool {
    let sidecar = checkpoint.join(MTP_SIDECAR_SHARD_NAME);
    if sidecar.is_file() {
        if let Some((_, header)) = read_safetensors_header(&sidecar) {
            let has_weight = header.get(TENSOR_NAME).is_some();
            let has_trellis = header.get(EXL3_TRELLIS_NAME).is_some();
            if has_weight {
                return false;
            }
            if has_trellis {
                return true;
            }
        }
    }
    let Ok(bytes) = read_bounded_index(&checkpoint.join("model.safetensors.index.json")) else {
        return false;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return false;
    };
    let Ok(doc) = pyjson::loads_with_limits(text, LoadOptions::default(), WEIGHT_INDEX_JSON_LIMITS) else {
        return false;
    };
    let Some(Value::Dict(wm)) = doc.get("weight_map") else {
        return false;
    };
    wm.contains_key(EXL3_TRELLIS_NAME) && !wm.contains_key(TENSOR_NAME)
}

/// Classify whether `checkpoint` needs a generation-matched `mtp_fc_hidden_bf16.safetensors` fetch or replacement.
/// Fail-safe: returns `NotNeeded` whenever the checkpoint's MTP revision cannot be cryptographically identified.
pub fn classify_mtp_patch_with(checkpoint: &Path, table: &MtpRevisionTable) -> MtpPatchAction {
    if !formats::is_qwen4_moe(checkpoint) {
        return MtpPatchAction::NotNeeded;
    }
    let MtpRevisionProbe::Known(rev) = probe_mtp_revision_with(checkpoint, table) else {
        return MtpPatchAction::NotNeeded;
    };
    let quantized_base = has_quantized_mtp_fc_hidden(checkpoint);
    let out_path = checkpoint.join(OUTPUT_NAME);
    if out_path.is_file() {
        if let Some(existing_sha) = read_existing_patch_sha256(&out_path) {
            if let Some(found) = table.match_fc_sha(&existing_sha) {
                if found != rev {
                    return MtpPatchAction::ReplaceMismatch { expected: rev, found, quantized_base };
                }
            }
        }
        return MtpPatchAction::NotNeeded;
    }
    if quantized_base { MtpPatchAction::Fetch(rev) } else { MtpPatchAction::NotNeeded }
}

pub fn classify_mtp_patch(checkpoint: &Path) -> MtpPatchAction {
    classify_mtp_patch_with(checkpoint, &MtpRevisionTable::default())
}

/// True when `checkpoint` is a recognized Qwen4 EXL3 pack that needs `mtp_fc_hidden_bf16.safetensors` fetched
/// or replaced due to a revision mismatch (`pre-1207` vs `1207`).
pub fn needs_mtp_patch(checkpoint: &Path) -> bool {
    !matches!(classify_mtp_patch(checkpoint), MtpPatchAction::NotNeeded)
}

fn shard_name_from_index(index_bytes: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(index_bytes)
        .map_err(|e| format!("model.safetensors.index.json is not UTF-8: {e}"))?;
    let doc = pyjson::loads_with_limits(text, LoadOptions::default(), WEIGHT_INDEX_JSON_LIMITS)
        .map_err(|e| format!("invalid model.safetensors.index.json: {e}"))?;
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
    let index_bytes = read_bounded_index(&index_path)?;
    let shard_name = shard_name_from_index(&index_bytes)?;
    let shard_path = src_dir.join(&shard_name);
    let (mut f, file_len, hdr_len, header) = open_safetensors_header(&shard_path)?;
    let (start, _end) = validate_tensor_meta(&header)?;
    let offset = 8u64.checked_add(hdr_len).and_then(|v| v.checked_add(start)).ok_or("offset overflow")?;
    if offset.checked_add(EXPECTED_BYTES as u64).is_none_or(|end| end > file_len) {
        return Err(format!("short tensor read from {}: tensor range exceeds file size", shard_path.display()));
    }
    f.seek(SeekFrom::Start(offset)).map_err(|e| format!("seek failed in {}: {e}", shard_path.display()))?;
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
    let header = pyjson::loads_with_limits(hdr_str, LoadOptions::default(), SAFETENSORS_HEADER_JSON_LIMITS)
        .map_err(|e| format!("invalid safetensors header JSON: {e}"))?;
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

fn write_patch_safetensors_with_tmp(out_path: &Path, tmp_path: &Path, raw: &[u8]) -> Result<(), String> {
    if raw.len() != EXPECTED_BYTES {
        return Err(format!("unexpected tensor byte count: {} (expected {EXPECTED_BYTES})", raw.len()));
    }
    let hdr = format!(
        "{{\"{TENSOR_NAME}\":{{\"dtype\":\"{EXPECTED_DTYPE}\",\"shape\":[{EXPECTED_DIM},{EXPECTED_DIM}],\"data_offsets\":[0,{EXPECTED_BYTES}]}}}}"
    );
    let hdr_bytes = hdr.as_bytes();
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o644)
        .open(tmp_path)
        .map_err(|e| format!("cannot create {}: {e}", tmp_path.display()))?;
    let write_res = (|| -> Result<(), String> {
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .and_then(|()| f.write_all(hdr_bytes))
            .and_then(|()| f.write_all(raw))
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("write failed for {}: {e}", tmp_path.display()))?;
        drop(f);
        fs::rename(tmp_path, out_path)
            .map_err(|e| format!("rename {} -> {} failed: {e}", tmp_path.display(), out_path.display()))?;
        stage_swap::sync_parent_dir(out_path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(tmp_path);
    }
    write_res
}

/// Atomically write `mtp_fc_hidden_bf16.safetensors` via a random `O_CREAT | O_EXCL | O_NOFOLLOW` temp file + `rename`.
pub fn write_patch_safetensors(out_path: &Path, raw: &[u8]) -> Result<(), String> {
    let tmp_name = format!(".{OUTPUT_NAME}.tmp.{}", random_hex_suffix()?);
    let tmp_path = out_path.with_file_name(tmp_name);
    write_patch_safetensors_with_tmp(out_path, &tmp_path, raw)?;
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let prefix = format!(".{OUTPUT_NAME}.tmp.");
        stage_swap::cleanup_stale_files_older_than(parent, ORPHAN_TMP_MIN_AGE, |name| {
            name.strip_prefix(&prefix).is_some_and(stage_swap::is_hex_suffix)
        });
    }
    Ok(())
}

fn resolve_fetch_source<'a>(
    opts: &'a MtpFetchOptions,
    rev: MtpRevision,
    table: &'a MtpRevisionTable,
) -> (&'a str, Option<&'a str>) {
    let base_url = if opts.base_url == DEFAULT_BASE_URL { table.base_url(rev) } else { opts.base_url.as_str() };
    let expected_sha = match opts.expected_sha256.as_deref() {
        Some(s) if s == EXPECTED_TENSOR_SHA256 => Some(table.fc_sha256(rev)),
        other => other,
    };
    (base_url, expected_sha)
}

/// Ensure a generation-matched `mtp_fc_hidden_bf16.safetensors` is present in `checkpoint` when needed.
/// Never auto-fetches for unidentified/custom MTP checkpoints, and catches mismatched `pre-1207` vs `1207`
/// sidecars left on disk.
pub fn ensure_mtp_patch_with(
    checkpoint: &Path,
    opts: &MtpFetchOptions,
    table: &MtpRevisionTable,
) -> Result<Option<MtpPatchApplied>, String> {
    let out_path = checkpoint.join(OUTPUT_NAME);
    let (target_rev, replaced_revision) = match classify_mtp_patch_with(checkpoint, table) {
        MtpPatchAction::NotNeeded => {
            if !opts.force {
                return Ok(None);
            }
            let rev = match opts.revision {
                Some(r) => r,
                None => match probe_mtp_revision_with(checkpoint, table) {
                    MtpRevisionProbe::Known(r) => r,
                    MtpRevisionProbe::Unknown => {
                        return Err(format!(
                            "{} has unrecognized {MTP_NORM_TENSOR_NAME} weights; pass --revision pre-1207|1207 or --expected-sha256.",
                            checkpoint.display()
                        ));
                    }
                    MtpRevisionProbe::Missing => MtpRevision::Pre1207,
                },
            };
            (rev, None)
        }
        MtpPatchAction::Fetch(rev) => (opts.revision.unwrap_or(rev), None),
        MtpPatchAction::ReplaceMismatch { expected, found, quantized_base } => {
            let expected = opts.revision.unwrap_or(expected);
            if !quantized_base {
                return Err(format!(
                    "{} contains {} weights, but {} already ships BF16 {} {TENSOR_NAME}. \
                     Remove {} so the stale {} patch does not override the checkpoint's MTP weights.",
                    out_path.display(),
                    found.label(),
                    checkpoint.display(),
                    expected.label(),
                    out_path.display(),
                    found.label()
                ));
            }
            if opts.offline {
                return Err(format!(
                    "{} contains mismatched {} weights for this {} Qwen4 checkpoint, and --offline is set. \
                     Remove {} or refresh it with `crucible fetch-mtp --force --revision {} --from-local <fp8-dir> {}`.",
                    out_path.display(),
                    found.label(),
                    expected.label(),
                    out_path.display(),
                    expected.label(),
                    checkpoint.display()
                ));
            }
            (expected, Some(found))
        }
    };
    if opts.offline {
        return Err(format!(
            "{} is a {} Qwen4 EXL3 checkpoint without {OUTPUT_NAME}, and --offline is set. \
             Copy {OUTPUT_NAME} into the checkpoint folder, extract it from a local {} FP8/BF16 checkpoint with \
             `crucible fetch-mtp --revision {} --from-local <fp8-dir> {}`, or start with `--no-auto-mtp`.",
            checkpoint.display(),
            target_rev.label(),
            target_rev.label(),
            target_rev.label(),
            checkpoint.display()
        ));
    }
    let (base_url, expected_sha) = resolve_fetch_source(opts, target_rev, table);
    http_fetch::validate_url(base_url, opts.allow_insecure_local)?;
    let raw = fetch_from_http(base_url, opts.allow_insecure_local)?;
    let digest = verify_sha256(&raw, expected_sha)?;
    write_patch_safetensors(&out_path, &raw)?;
    Ok(Some(MtpPatchApplied { revision: target_rev, sha256: digest, replaced_revision }))
}

/// Ensure `mtp_fc_hidden_bf16.safetensors` is present in `checkpoint` when needed.
pub fn ensure_mtp_patch(checkpoint: &Path, opts: &MtpFetchOptions) -> Result<Option<MtpPatchApplied>, String> {
    ensure_mtp_patch_with(checkpoint, opts, &MtpRevisionTable::default())
}

/// Extract from `from_local` (or download over HTTP when `from_local` is `None`), verify SHA-256, and write to `target_dir`.
pub fn fetch_or_extract_with(
    target_dir: &Path,
    from_local: Option<&Path>,
    opts: &MtpFetchOptions,
    table: &MtpRevisionTable,
) -> Result<String, String> {
    if !target_dir.is_dir() {
        return Err(format!("target directory does not exist: {}", target_dir.display()));
    }
    let out_path = target_dir.join(OUTPUT_NAME);
    if out_path.symlink_metadata().is_ok() && !opts.force {
        return Err(format!("already exists: {} (pass --force to overwrite)", out_path.display()));
    }
    let resolved_rev = match opts.revision {
        Some(r) => r,
        None => match probe_mtp_revision_with(target_dir, table) {
            MtpRevisionProbe::Known(r) => r,
            MtpRevisionProbe::Unknown => {
                if opts.expected_sha256.as_deref() == Some(EXPECTED_TENSOR_SHA256) {
                    return Err(format!(
                        "{} has unrecognized {MTP_NORM_TENSOR_NAME} weights (matches neither pre-1207 nor 1207). \
                         Refusing to guess a revision; pass --revision pre-1207|1207.",
                        target_dir.display()
                    ));
                }
                MtpRevision::Pre1207
            }
            MtpRevisionProbe::Missing => match from_local.map(|src| probe_mtp_revision_with(src, table)) {
                Some(MtpRevisionProbe::Known(r)) => r,
                _ => MtpRevision::Pre1207,
            },
        },
    };
    let (base_url, expected_sha) = resolve_fetch_source(opts, resolved_rev, table);
    let raw = match from_local {
        Some(src) => extract_from_local(src)?,
        None => {
            if opts.offline {
                return Err("--offline is set and --from-local was not provided".into());
            }
            http_fetch::validate_url(base_url, opts.allow_insecure_local)?;
            fetch_from_http(base_url, opts.allow_insecure_local)?
        }
    };
    let digest = verify_sha256(&raw, expected_sha)?;
    write_patch_safetensors(&out_path, &raw)?;
    Ok(digest)
}

pub fn fetch_or_extract(target_dir: &Path, from_local: Option<&Path>, opts: &MtpFetchOptions) -> Result<String, String> {
    fetch_or_extract_with(target_dir, from_local, opts, &MtpRevisionTable::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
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
        spawn_range_server_n(index, shard, 4)
    }

    fn spawn_range_server_n(index: Vec<u8>, shard: Vec<u8>, max_reqs: usize) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let index = Arc::new(index);
        let shard = Arc::new(shard);
        let handle = std::thread::spawn(move || {
            for _ in 0..max_reqs {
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
                    if body.is_empty() || s >= body.len() {
                        let _ = stream.write_all(
                            b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    } else {
                        let end = e.min(body.len() - 1);
                        let slice = &body[s..=end];
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len(),
                            slice.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(slice);
                    }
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

    proptest! {
        #[test]
        fn prop_safetensors_length_is_little_endian_and_bounded(
            n in prop_oneof![0u64..32, MAX_HEADER_BYTES-8..MAX_HEADER_BYTES+8, any::<u64>()], prefix in 0usize..8
        ) {
            let bytes = n.to_le_bytes();
            prop_assert_eq!(parse_header_len(&bytes).ok(), (1..=MAX_HEADER_BYTES).contains(&n).then_some(n));
            prop_assert!(parse_header_len(&bytes[..prefix]).is_err());
        }

        #[test]
        fn prop_tensor_requires_exact_bf16_span(start in prop_oneof![-10i64..10, 0i64..1_000_000], delta in -3i64..=3) {
            let end = start + EXPECTED_BYTES as i64 + delta;
            let json = format!(
                r#"{{"{TENSOR_NAME}":{{"dtype":"BF16","shape":[2048,2048],"data_offsets":[{start},{end}]}}}}"#
            );
            let result = validate_tensor_meta(&pyjson::loads(&json).unwrap());
            prop_assert_eq!(result.ok(), (start >= 0 && delta == 0).then_some((start as u64, end as u64)));
        }

        #[test]
        fn prop_shard_index_preserves_plain_file_names(stem in "[A-Za-z0-9_.-]{1,32}") {
            let name = format!("{stem}.safetensors");
            let index = format!(r#"{{"weight_map":{{"{TENSOR_NAME}":"{name}"}}}}"#);
            prop_assert_eq!(shard_name_from_index(index.as_bytes()).unwrap(), name);
        }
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

        // Index-only synthetic checkpoint without a recognized norm tensor must fail safe (never auto-fetch).
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
        )
        .unwrap();
        assert!(!needs_mtp_patch(&dir));

        // With a recognized pre-1207 norm fingerprint, offline mode fails closed with actionable guidance.
        let norm_pre: Vec<u8> = (0..MTP_NORM_DIM).flat_map(|i| [(i as u8) & 0x7f, 0x3f]).collect();
        let norm_sha = hex_digest(&Sha256::digest(&norm_pre));
        let table = MtpRevisionTable { pre_1207_norm_sha256: norm_sha, ..MtpRevisionTable::default() };
        let hdr = format!(
            "{{\"{MTP_NORM_TENSOR_NAME}\":{{\"dtype\":\"BF16\",\"shape\":[{MTP_NORM_DIM}],\"data_offsets\":[0,{}]}}}}",
            norm_pre.len()
        );
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(&norm_pre);
        fs::write(dir.join("shard-1.safetensors"), blob).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"shard-1.safetensors","mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(classify_mtp_patch_with(&dir, &table), MtpPatchAction::Fetch(MtpRevision::Pre1207));

        let opts = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };
        let err = ensure_mtp_patch_with(&dir, &opts, &table).unwrap_err();
        assert!(err.contains("--offline") && err.contains("fetch-mtp"), "err={err}");
        assert!(!dir.join(OUTPUT_NAME).exists());

        // FP8 checkpoint that already has BF16 mtp.fc_hidden.weight does NOT need patching.
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"shard-1.safetensors","mtp.fc_hidden.weight":"shard-32.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(classify_mtp_patch_with(&dir, &table), MtpPatchAction::NotNeeded);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_range_fetch_verifies_sha256_and_writes_atomically() {
        let dir = std::env::temp_dir().join(format!("crucible-mtp-http-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let norm_pre: Vec<u8> = (0..MTP_NORM_DIM).flat_map(|i| [((i * 3) as u8) & 0x7f, 0x3f]).collect();
        let table = MtpRevisionTable {
            pre_1207_norm_sha256: hex_digest(&Sha256::digest(&norm_pre)),
            ..MtpRevisionTable::default()
        };
        let norm_hdr = format!(
            "{{\"{MTP_NORM_TENSOR_NAME}\":{{\"dtype\":\"BF16\",\"shape\":[{MTP_NORM_DIM}],\"data_offsets\":[0,{}]}}}}",
            norm_pre.len()
        );
        let mut norm_blob = Vec::new();
        norm_blob.extend_from_slice(&(norm_hdr.len() as u64).to_le_bytes());
        norm_blob.extend_from_slice(norm_hdr.as_bytes());
        norm_blob.extend_from_slice(&norm_pre);
        fs::write(dir.join("shard-1.safetensors"), norm_blob).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"shard-1.safetensors","mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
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
        let err = ensure_mtp_patch_with(&dir, &bad_opts, &table).unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "err={err}");
        assert!(!dir.join(OUTPUT_NAME).exists());
        let _ = h1.join();

        // fetch_or_extract (--from-local) must also enforce default EXPECTED_TENSOR_SHA256 fail-closed.
        let src_dir = dir.join("local-src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("model.safetensors.index.json"), &index).unwrap();
        fs::write(src_dir.join("shard-32.safetensors"), &shard).unwrap();
        let err_local = fetch_or_extract_with(&dir, Some(&src_dir), &MtpFetchOptions::default(), &table).unwrap_err();
        assert!(err_local.contains("SHA-256 mismatch"), "err={err_local}");
        assert!(!dir.join(OUTPUT_NAME).exists());

        // Good SHA-256 downloads, verifies, and writes a readable safetensors patch file.
        let (url_ok, h2) = spawn_range_server(index, shard);
        let ok_opts = MtpFetchOptions {
            base_url: url_ok,
            expected_sha256: Some(good_sha.clone()),
            revision: None,
            allow_insecure_local: true,
            offline: false,
            force: false,
        };
        let got = ensure_mtp_patch_with(&dir, &ok_opts, &table).unwrap().expect("patch applied");
        assert_eq!(got.sha256, good_sha);
        assert_eq!(got.revision, MtpRevision::Pre1207);
        assert_eq!(got.replaced_revision, None);
        assert!(dir.join(OUTPUT_NAME).is_file());
        assert_eq!(classify_mtp_patch_with(&dir, &table), MtpPatchAction::NotNeeded);
        let _ = h2.join();

        // Local extraction round-trip reads back the exact tensor.
        let out_bytes = fs::read(dir.join(OUTPUT_NAME)).unwrap();
        let hdr_len = u64::from_le_bytes(out_bytes[..8].try_into().unwrap()) as usize;
        assert_eq!(&out_bytes[8 + hdr_len..], raw.as_slice());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn revision_1207_constants_and_generation_aware_patching() {
        assert!(!MTP_1207_BASE_URL.contains("/resolve/main"));
        assert!(MTP_1207_BASE_URL.ends_with("/resolve/96ea0a8503cae69ab63ba4710bce595e50d2998e"));
        assert_ne!(MTP_1207_TENSOR_SHA256, EXPECTED_TENSOR_SHA256);
        assert_ne!(MTP_1207_NORM_SHA256, PRE_1207_NORM_SHA256);

        let dir = std::env::temp_dir().join(format!("crucible-mtp-1207-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let make_norm_bf16 = |seed: u8| -> Vec<u8> {
            let mut out = Vec::with_capacity(MTP_NORM_DIM * 2);
            for i in 0..MTP_NORM_DIM {
                out.push(((i as u8).wrapping_mul(seed).wrapping_add(seed)) & 0x7f);
                out.push(0x3f);
            }
            out
        };
        let norm_pre = make_norm_bf16(3);
        let norm_1207 = make_norm_bf16(7);
        let norm_unk = make_norm_bf16(11);
        let raw_pre: Vec<u8> = vec![0x11; EXPECTED_BYTES];
        let raw_1207: Vec<u8> = vec![0x22; EXPECTED_BYTES];

        let table = MtpRevisionTable {
            pre_1207_norm_sha256: hex_digest(&Sha256::digest(&norm_pre)),
            rev_1207_norm_sha256: hex_digest(&Sha256::digest(&norm_1207)),
            pre_1207_fc_sha256: hex_digest(&Sha256::digest(&raw_pre)),
            rev_1207_fc_sha256: hex_digest(&Sha256::digest(&raw_1207)),
            pre_1207_base_url: DEFAULT_BASE_URL.into(),
            rev_1207_base_url: MTP_1207_BASE_URL.into(),
        };

        let write_st = |path: &Path, entries: &[(&str, &str, &[usize], &[u8])]| {
            let mut hdr = String::from("{");
            let mut body = Vec::new();
            for (idx, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
                if idx > 0 {
                    hdr.push(',');
                }
                let start = body.len();
                body.extend_from_slice(bytes);
                let end = body.len();
                let shape_s = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                hdr.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
                ));
            }
            hdr.push('}');
            let mut blob = Vec::with_capacity(8 + hdr.len() + body.len());
            blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            blob.extend_from_slice(hdr.as_bytes());
            blob.extend_from_slice(&body);
            fs::write(path, blob).unwrap();
        };

        // 1. Pre-1207 quantized pack -> Fetch(Pre1207).
        let d_pre = dir.join("pre1207");
        fs::create_dir_all(&d_pre).unwrap();
        fs::write(d_pre.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        write_st(
            &d_pre.join("shard-1.safetensors"),
            &[(MTP_NORM_TENSOR_NAME, "BF16", &[MTP_NORM_DIM], &norm_pre)],
        );
        fs::write(
            d_pre.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"shard-1.safetensors","mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(classify_mtp_patch_with(&d_pre, &table), MtpPatchAction::Fetch(MtpRevision::Pre1207));

        // 2. 1207 pack with mtp4.safetensors overriding stale index.json -> Fetch(Rev1207) (NEVER Pre1207).
        let d_1207 = dir.join("rev1207-stale");
        fs::create_dir_all(&d_1207).unwrap();
        fs::write(d_1207.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        write_st(&d_1207.join("model-00003.safetensors"), &[("other.weight", "BF16", &[2], &[0, 0, 0, 0])]);
        write_st(
            &d_1207.join("mtp4.safetensors"),
            &[
                (MTP_NORM_TENSOR_NAME, "BF16", &[MTP_NORM_DIM], &norm_1207),
                (EXL3_TRELLIS_NAME, "I16", &[1, 1, 96], &[0u8; 192]),
            ],
        );
        fs::write(
            d_1207.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"model-00003.safetensors","mtp.fc_hidden.trellis":"model-00003.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(classify_mtp_patch_with(&d_1207, &table), MtpPatchAction::Fetch(MtpRevision::Rev1207));

        // 3. Stale pre-1207 mtp_fc_hidden_bf16.safetensors sitting in a 1207 pack -> ReplaceMismatch!
        write_patch_safetensors(&d_1207.join(OUTPUT_NAME), &raw_pre).unwrap();
        assert_eq!(
            classify_mtp_patch_with(&d_1207, &table),
            MtpPatchAction::ReplaceMismatch {
                expected: MtpRevision::Rev1207,
                found: MtpRevision::Pre1207,
                quantized_base: true,
            }
        );

        // Online replacement installs 1207 sidecar and clears mismatch.
        let shard_1207 = make_mock_shard(&raw_1207);
        let idx_1207 = br#"{"weight_map":{"mtp.fc_hidden.weight":"shard-32.safetensors"}}"#.to_vec();
        let (url_1207, h_1207) = spawn_range_server(idx_1207, shard_1207);
        let mut table_http = table.clone();
        table_http.rev_1207_base_url = url_1207;
        let applied = ensure_mtp_patch_with(
            &d_1207,
            &MtpFetchOptions { allow_insecure_local: true, ..MtpFetchOptions::default() },
            &table_http,
        )
        .unwrap()
        .expect("should replace mismatched pre-1207 sidecar with 1207");
        assert_eq!(applied.revision, MtpRevision::Rev1207);
        assert_eq!(applied.replaced_revision, Some(MtpRevision::Pre1207));
        assert_eq!(applied.sha256, table_http.rev_1207_fc_sha256);
        assert_eq!(classify_mtp_patch_with(&d_1207, &table_http), MtpPatchAction::NotNeeded);
        let _ = h_1207.join();

        // 4. 1207 pack with BF16 mtp.fc_hidden.weight in mtp4.safetensors (even with stale trellis in index) -> NotNeeded.
        let d_bf16 = dir.join("rev1207-bf16");
        fs::create_dir_all(&d_bf16).unwrap();
        fs::write(d_bf16.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        write_st(
            &d_bf16.join("mtp4.safetensors"),
            &[
                (MTP_NORM_TENSOR_NAME, "BF16", &[MTP_NORM_DIM], &norm_1207),
                (TENSOR_NAME, "BF16", &[2, 2], &[0u8; 8]),
            ],
        );
        fs::write(
            d_bf16.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.fc_hidden.trellis":"model-00003.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(classify_mtp_patch_with(&d_bf16, &table), MtpPatchAction::NotNeeded);

        // 5. Unknown MTP norm tensor -> NotNeeded (fail-safe: never auto-fetches pre-1207).
        let d_unk = dir.join("unknown-mtp");
        fs::create_dir_all(&d_unk).unwrap();
        fs::write(d_unk.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        write_st(
            &d_unk.join("shard-1.safetensors"),
            &[(MTP_NORM_TENSOR_NAME, "BF16", &[MTP_NORM_DIM], &norm_unk)],
        );
        fs::write(
            d_unk.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"shard-1.safetensors","mtp.fc_hidden.trellis":"shard-1.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(classify_mtp_patch_with(&d_unk, &table), MtpPatchAction::NotNeeded);

        // 6. Offline ReplaceMismatch fails closed (both quantized and BF16-base packs).
        write_patch_safetensors(&d_1207.join(OUTPUT_NAME), &raw_pre).unwrap();
        let err_off = ensure_mtp_patch_with(
            &d_1207,
            &MtpFetchOptions { offline: true, ..MtpFetchOptions::default() },
            &table,
        )
        .unwrap_err();
        assert!(err_off.contains("mismatched pre-1207") && err_off.contains("1207") && err_off.contains("--offline"), "err={err_off}");

        write_patch_safetensors(&d_bf16.join(OUTPUT_NAME), &raw_pre).unwrap();
        let err_bf16 = ensure_mtp_patch_with(&d_bf16, &MtpFetchOptions::default(), &table).unwrap_err();
        assert!(err_bf16.contains("already ships BF16 1207") && err_bf16.contains("Remove"), "err={err_bf16}");

        // 7. F16 and F32 encodings of mtp.pre_fc_norm_embedding.weight normalize to BF16 and match 1207.
        let bf16_to_f32 = |lo: u8, hi: u8| f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16);
        let f32_bytes: Vec<u8> = norm_1207
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[lo, hi]| bf16_to_f32(lo, hi).to_le_bytes())
            .collect();
        let f32_to_f16 = |v: f32| -> u16 {
            let b = v.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = (((b >> 23) & 0xff) as i32) - 127 + 15;
            let frac = ((b >> 13) & 0x03ff) as u16;
            sign | ((exp as u16) << 10) | frac
        };
        let f16_bytes: Vec<u8> = norm_1207
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[lo, hi]| f32_to_f16(bf16_to_f32(lo, hi)).to_le_bytes())
            .collect();
        let d_f32 = dir.join("rev1207-f32");
        fs::create_dir_all(&d_f32).unwrap();
        write_st(&d_f32.join("mtp4.safetensors"), &[(MTP_NORM_TENSOR_NAME, "F32", &[MTP_NORM_DIM], &f32_bytes)]);
        assert_eq!(probe_mtp_revision_with(&d_f32, &table), MtpRevisionProbe::Known(MtpRevision::Rev1207));

        let d_f16 = dir.join("rev1207-f16");
        fs::create_dir_all(&d_f16).unwrap();
        write_st(&d_f16.join("mtp4.safetensors"), &[(MTP_NORM_TENSOR_NAME, "F16", &[MTP_NORM_DIM], &f16_bytes)]);
        assert_eq!(probe_mtp_revision_with(&d_f16, &table), MtpRevisionProbe::Known(MtpRevision::Rev1207));

        // 8. fetch_or_extract refuses unknown target revision unless --revision is explicit.
        let src_1207 = dir.join("src-1207");
        fs::create_dir_all(&src_1207).unwrap();
        fs::write(src_1207.join("model.safetensors.index.json"), r#"{"weight_map":{"mtp.fc_hidden.weight":"s.safetensors"}}"#).unwrap();
        fs::write(src_1207.join("s.safetensors"), make_mock_shard(&raw_1207)).unwrap();
        let err_unk = fetch_or_extract_with(&d_unk, Some(&src_1207), &MtpFetchOptions::default(), &table).unwrap_err();
        assert!(err_unk.contains("unrecognized"), "err={err_unk}");
        let ok_rev = fetch_or_extract_with(
            &d_unk,
            Some(&src_1207),
            &MtpFetchOptions { revision: Some(MtpRevision::Rev1207), ..MtpFetchOptions::default() },
            &table,
        )
        .unwrap();
        assert_eq!(ok_rev, table.rev_1207_fc_sha256);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn f16_and_f32_to_bf16_rne_edge_vectors() {
        // Positive and negative zero.
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0x0000)), 0x0000);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0x8000)), 0x8000);

        // Smallest positive/negative F16 subnormal (2^-24 = 0x3380_0000 in F32 -> 0x3380 in BF16).
        assert_eq!(f16_to_f32(0x0001).to_bits(), 0x3380_0000);
        assert_eq!(f16_to_f32(0x8001).to_bits(), 0xb380_0000);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0x0001)), 0x3380);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0x8001)), 0xb380);

        // Largest F16 subnormal (1023 * 2^-24 = 0x387f_c000 in F32 -> rounds up to 0x3880 in BF16).
        assert_eq!(f16_to_f32(0x03ff).to_bits(), 0x387f_c000);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0x03ff)), 0x3880);

        // RNE ties: halfway rounds to even LSB; strictly above halfway rounds up.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80); // even tie -> down
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82); // odd tie -> up
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8001)), 0x3f81); // > halfway -> up
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0xbf81_8000)), 0xbf82); // negative odd tie -> away

        // +Inf, -Inf, quiet NaN, and signaling NaN (quieted with bit 0x0040).
        assert_eq!(f16_to_f32(0x7c00).to_bits(), 0x7f80_0000);
        assert_eq!(f16_to_f32(0xfc00).to_bits(), 0xff80_0000);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0x7c00)), 0x7f80);
        assert_eq!(f32_to_bf16_rne(f16_to_f32(0xfc00)), 0xff80);
        let qnan_from_f16 = f32_to_bf16_rne(f16_to_f32(0x7e00));
        assert_eq!(qnan_from_f16 & 0x7fc0, 0x7fc0);
        let qnan_from_snan = f32_to_bf16_rne(f32::from_bits(0x7f80_0001));
        assert_eq!(qnan_from_snan & 0x7fc0, 0x7fc0);
    }

    #[test]
    fn mixed_exl3_with_bf16_fp8_1207_mtp4_sidecar_skips_fc_hidden_patch() {
        let dir = std::env::temp_dir().join(format!("crucible-mtp-mixed-1207-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();

        let norm_pre: Vec<u8> = (0..MTP_NORM_DIM * 2).map(|i| ((i * 7) & 0xff) as u8).collect();
        let norm_1207: Vec<u8> = (0..MTP_NORM_DIM * 2).map(|i| ((i * 11 + 3) & 0xff) as u8).collect();
        let table = MtpRevisionTable {
            pre_1207_norm_sha256: hex_digest(&Sha256::digest(&norm_pre)),
            rev_1207_norm_sha256: hex_digest(&Sha256::digest(&norm_1207)),
            pre_1207_fc_sha256: "00".repeat(32),
            rev_1207_fc_sha256: "11".repeat(32),
            pre_1207_base_url: "http://127.0.0.1:1/pre".to_string(),
            rev_1207_base_url: "http://127.0.0.1:1/1207".to_string(),
        };
        let write_st = |path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]| {
            let mut entries = Vec::new();
            let mut off = 0usize;
            for &(name, dtype, shape, data) in tensors {
                let end = off + data.len();
                let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                entries.push(format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                    dims.join(",")
                ));
                off = end;
            }
            let hdr = format!("{{{}}}", entries.join(","));
            let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(hdr.as_bytes());
            for &(_, _, _, data) in tensors {
                out.extend_from_slice(data);
            }
            fs::write(path, out).unwrap();
        };

        // Pre-1207 EXL3 main pack (index still lists EXL3 mtp.* in shard-3) + dropped-in official 1207 BF16/FP8 mtp4.safetensors.
        write_st(
            &dir.join("model-00003.safetensors"),
            &[(MTP_NORM_TENSOR_NAME, "BF16", &[MTP_NORM_DIM], &norm_pre)],
        );
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"model-00003.safetensors","mtp.fc_hidden.trellis":"model-00003.safetensors","mtp.layers.0.self_attn.q_proj.trellis":"model-00003.safetensors"}}"#,
        )
        .unwrap();
        write_st(
            &dir.join("mtp4.safetensors"),
            &[
                (MTP_NORM_TENSOR_NAME, "BF16", &[MTP_NORM_DIM], &norm_1207),
                (TENSOR_NAME, "BF16", &[2, 2], &[0u8; 8]),
                ("mtp.layers.0.self_attn.q_proj.weight", "BF16", &[2, 2], &[0u8; 8]),
                ("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", "F32", &[1, 1], &[0u8; 4]),
            ],
        );

        assert_eq!(probe_mtp_revision_with(&dir, &table), MtpRevisionProbe::Known(MtpRevision::Rev1207));
        assert!(!has_quantized_mtp_fc_hidden(&dir));
        assert_eq!(classify_mtp_patch_with(&dir, &table), MtpPatchAction::NotNeeded);
        assert_eq!(ensure_mtp_patch_with(&dir, &MtpFetchOptions::default(), &table).unwrap(), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sec_m9_random_nofollow_temp_and_l9_oversized_index_cap() {
        let dir = std::env::temp_dir().join(format!("crucible-mtp-m9-l9-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. M-9: pre-existing symlink at predictable `<OUTPUT_NAME>.tmp.<pid>` must not be followed or removed.
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"UNTOUCHED_VICTIM").unwrap();
        let pred_link = dir.join(format!("{OUTPUT_NAME}.tmp.{}", std::process::id()));
        std::os::unix::fs::symlink(&victim, &pred_link).unwrap();
        let raw = vec![0x42u8; EXPECTED_BYTES];
        write_patch_safetensors(&dir.join(OUTPUT_NAME), &raw).unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"UNTOUCHED_VICTIM", "symlink target was overwritten!");
        assert!(fs::symlink_metadata(&pred_link).is_ok(), "pre-existing symlink should remain untouched");

        // Direct symlink at temp path fails closed via O_CREAT | O_EXCL | O_NOFOLLOW without unlinking it.
        let err_tmp = write_patch_safetensors_with_tmp(&dir.join("out2"), &pred_link, &raw).unwrap_err();
        assert!(err_tmp.contains("cannot create"), "err_tmp={err_tmp}");
        assert!(fs::symlink_metadata(&pred_link).is_ok(), "failed create must not unlink pre-existing symlink");
        assert_eq!(fs::read(&victim).unwrap(), b"UNTOUCHED_VICTIM");

        // 2. L-9 + H-2: 9 MiB index succeeds (<= 64 MiB cap); > 64 MiB fails closed with EFBIG.
        let nine_dir = dir.join("nine-mib-idx");
        fs::create_dir_all(&nine_dir).unwrap();
        let prefix = r#"{"weight_map":{"mtp.fc_hidden.weight":"s.safetensors","mtp.fc_hidden.trellis":"s.safetensors"}}"#;
        let nine_len = 9 * 1024 * 1024;
        let mut nine = Vec::with_capacity(nine_len);
        nine.extend_from_slice(prefix.as_bytes());
        nine.resize(nine_len, b' ');
        fs::write(nine_dir.join("model.safetensors.index.json"), &nine).unwrap();
        let shard_bytes = make_mock_shard(&raw);
        fs::write(nine_dir.join("s.safetensors"), &shard_bytes).unwrap();
        assert_eq!(extract_from_local(&nine_dir).unwrap().len(), EXPECTED_BYTES);

        let big_dir = dir.join("big-idx");
        fs::create_dir_all(&big_dir).unwrap();
        let big_idx_path = big_dir.join("model.safetensors.index.json");
        let mut big_f = File::create(&big_idx_path).unwrap();
        big_f.write_all(prefix.as_bytes()).unwrap();
        big_f.set_len((64 << 20) + 1).unwrap();
        drop(big_f);
        let err = extract_from_local(&big_dir).unwrap_err();
        assert!(err.contains("limit"), "expected index size limit error, got: {err}");
        let efbig = read_bounded_file(&big_idx_path, MAX_INDEX_BYTES).unwrap_err();
        assert_eq!(efbig.raw_os_error(), Some(libc::EFBIG));
        assert!(!has_quantized_mtp_fc_hidden(&big_dir));
        assert_eq!(probe_mtp_revision(&big_dir), MtpRevisionProbe::Missing);

        // 3. H-2: safetensors header cap accepts 65..=100 MiB and rejects > 100 MiB.
        assert_eq!(parse_header_len(&(65u64 << 20).to_le_bytes()).unwrap(), 65u64 << 20);
        assert_eq!(parse_header_len(&(100u64 << 20).to_le_bytes()).unwrap(), 100u64 << 20);
        assert!(parse_header_len(&((100u64 << 20) + 1).to_le_bytes()).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtf09_safetensors_readers_reject_fifo_and_hdr_len_over_file_len() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("crucible-vtf09-mtp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. FIFO at safetensors shard must fail immediately without blocking.
        let fifo = dir.join("shard.safetensors");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let fifo_clone = fifo.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = read_safetensors_header(&fifo_clone);
            let _ = tx.send(res);
        });
        let got = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("read_safetensors_header blocked on FIFO");
            }
        };
        assert!(got.is_none(), "FIFO must return None");
        fs::remove_file(&fifo).unwrap();

        // 2. Tiny file claiming hdr_len = 100 MiB must fail via pre-alloc file-size guard, not short-read after alloc.
        let tiny_dir = dir.join("tiny");
        fs::create_dir_all(&tiny_dir).unwrap();
        fs::write(
            tiny_dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"mtp.fc_hidden.weight":"tiny.safetensors"}}"#,
        )
        .unwrap();
        let mut tiny = (MAX_HEADER_BYTES).to_le_bytes().to_vec();
        tiny.extend_from_slice(b"{}");
        fs::write(tiny_dir.join("tiny.safetensors"), &tiny).unwrap();
        let err = extract_from_local(&tiny_dir).unwrap_err();
        assert!(
            err.contains("exceeds file size"),
            "expected pre-alloc file-size rejection for hdr_len > file_len, got: {err}"
        );

        // 3. Symlink to a valid regular safetensors file (HF snapshot layout) must still succeed.
        let blob = dir.join("blob.safetensors");
        let hdr = br#"{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut content = (hdr.len() as u64).to_le_bytes().to_vec();
        content.extend_from_slice(hdr);
        content.extend_from_slice(&[0u8; 2]);
        fs::write(&blob, &content).unwrap();
        let link = dir.join("link.safetensors");
        std::os::unix::fs::symlink(&blob, &link).unwrap();
        assert!(read_safetensors_header(&link).is_some(), "HF snapshot symlink must remain readable");

        let _ = fs::remove_dir_all(&dir);
    }

    fn make_compact_array_bomb(count: usize) -> String {
        let mut s = String::with_capacity(count * 4 + 2);
        s.push('[');
        for i in 0..count {
            if i > 0 {
                s.push(',');
            }
            s.push_str("[0]");
        }
        s.push(']');
        s
    }

    #[test]
    fn w2_cru3_h3_bounded_json_rejects_amplification_bombs() {
        let dir = std::env::temp_dir().join(format!("crucible-w2-mtp-h3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1.72 MiB compact index bomb (~137 MiB structural bytes > 128 MiB limit) must fail at JSON node limit.
        let idx_bomb = make_compact_array_bomb(430_000);
        let idx_err = shard_name_from_index(idx_bomb.as_bytes()).unwrap_err();
        assert!(idx_err.contains("node limit"), "expected JSON node limit error for index, got: {idx_err}");

        // 3.4 MiB compact safetensors header bomb (~272 MiB structural bytes > 256 MiB limit).
        let hdr_bomb = make_compact_array_bomb(850_000);
        let mut shard = Vec::with_capacity(8 + hdr_bomb.len());
        shard.extend_from_slice(&(hdr_bomb.len() as u64).to_le_bytes());
        shard.extend_from_slice(hdr_bomb.as_bytes());
        let shard_path = dir.join("bomb.safetensors");
        fs::write(&shard_path, &shard).unwrap();
        let hdr_err = open_safetensors_header(&shard_path).unwrap_err();
        assert!(hdr_err.contains("node limit"), "expected JSON node limit error for local header, got: {hdr_err}");

        // HTTP Range fetch must also reject the header bomb at the JSON node limit.
        let index = br#"{"weight_map":{"mtp.fc_hidden.weight":"bomb.safetensors"}}"#.to_vec();
        let (url, handle) = spawn_range_server_n(index, shard, 3);
        let http_err = fetch_from_http(&url, true).unwrap_err();
        let _ = handle.join();
        assert!(http_err.contains("node limit"), "expected JSON node limit error for HTTP header, got: {http_err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn w2_cru3_m3_write_patch_syncs_parent_dir() {
        let dir = std::env::temp_dir().join(format!("crucible-w2-mtp-m3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let raw = vec![0x33u8; EXPECTED_BYTES];
        super::super::stage_swap::tests::clear_synced_dirs();
        write_patch_safetensors(&dir.join(OUTPUT_NAME), &raw).unwrap();
        let synced = super::super::stage_swap::tests::take_synced_dirs();
        assert!(synced.iter().any(|p| p == &dir), "expected parent dir {} to be synced, got {synced:?}", dir.display());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn w2_cru3_l1_dangling_symlink_not_overwritten_and_orphan_tmp_swept() {
        let dir = std::env::temp_dir().join(format!("crucible-w2-mtp-l1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let target = dir.join("target");
        let src = dir.join("src");
        fs::create_dir_all(&target).unwrap();
        fs::create_dir_all(&src).unwrap();

        let raw = vec![0x5Au8; EXPECTED_BYTES];
        let sha = hex_digest(&Sha256::digest(&raw));
        fs::write(src.join("model.safetensors.index.json"), r#"{"weight_map":{"mtp.fc_hidden.weight":"s.safetensors"}}"#).unwrap();
        fs::write(src.join("s.safetensors"), make_mock_shard(&raw)).unwrap();

        // 1. Dangling symlink at output path must NOT be overwritten when force=false.
        let out_path = target.join(OUTPUT_NAME);
        std::os::unix::fs::symlink(target.join("does-not-exist"), &out_path).unwrap();
        let opts = MtpFetchOptions {
            expected_sha256: Some(sha),
            force: false,
            ..MtpFetchOptions::default()
        };
        let err = fetch_or_extract_with(&target, Some(&src), &opts, &MtpRevisionTable::default()).unwrap_err();
        assert!(err.contains("already exists"), "expected already-exists refusal for dangling symlink, got: {err}");
        assert!(fs::symlink_metadata(&out_path).unwrap().file_type().is_symlink());
        fs::remove_file(&out_path).unwrap();

        // 2. Aged orphan regular temp file is swept on write_patch_safetensors while symlink temp is untouched.
        let orphan = target.join(format!(".{OUTPUT_NAME}.tmp.0123456789abcdef"));
        let mut orphan_file = File::create(&orphan).unwrap();
        orphan_file.write_all(b"orphan").unwrap();
        orphan_file.set_modified(std::time::SystemTime::now() - Duration::from_secs(700)).unwrap();
        drop(orphan_file);
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"KEEP").unwrap();
        let sym_tmp = target.join(format!(".{OUTPUT_NAME}.tmp.fedcba9876543210"));
        std::os::unix::fs::symlink(&victim, &sym_tmp).unwrap();
        write_patch_safetensors(&out_path, &raw).unwrap();
        assert!(!orphan.exists(), "orphan regular temp file must be swept");
        assert!(fs::symlink_metadata(&sym_tmp).unwrap().file_type().is_symlink(), "symlink temp must not be removed");
        assert_eq!(fs::read(&victim).unwrap(), b"KEEP");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn w2_cru3_r1_m1_fresh_mtp_tmp_preserved_while_aged_orphan_swept() {
        use std::time::SystemTime;
        let dir = std::env::temp_dir().join(format!("crucible-w2-mtp-r1-m1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let fresh = dir.join(format!(".{OUTPUT_NAME}.tmp.1111111111111111"));
        fs::write(&fresh, b"active-concurrent-writer").unwrap();
        let aged = dir.join(format!(".{OUTPUT_NAME}.tmp.2222222222222222"));
        let aged_file = File::create(&aged).unwrap();
        aged_file.set_modified(SystemTime::now() - Duration::from_secs(700)).unwrap();
        drop(aged_file);

        let raw = vec![0x6Bu8; EXPECTED_BYTES];
        write_patch_safetensors(&dir.join(OUTPUT_NAME), &raw).unwrap();
        assert!(fresh.exists(), "fresh concurrent temp file must be preserved");
        assert!(!aged.exists(), "aged orphan temp file (>= 600s) must be swept");

        let _ = fs::remove_dir_all(&dir);
    }
}
