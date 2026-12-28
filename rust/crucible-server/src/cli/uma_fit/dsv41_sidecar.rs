//! The DeepSeek-V4.1 expert streaming sidecar: CLI options, source fingerprint and manifest accounting.
use super::super::{formats, memory_fit};
use super::BYTES_PER_MIB;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::cli) struct Dsv41ExpertStream {
    pub cache_mib: u64,
    pub store_dir: PathBuf,
    pub trace: bool,
    /// Source-weight fingerprint verified by the Rust preflight; passed to the plugin so the
    /// C++ store does not hash the same checkpoint shards again.
    pub fingerprint: Option<String>,
}

/// Parse and validate the DeepSeek-V4.1 expert streaming CLI options. `--dsv41-expert-cache`
/// omitted or 0 disables streaming; a positive value must be at least 512 MiB (matching C++).
pub(in crate::cli) fn resolve_dsv41_expert_stream(
    cache_mib: Option<i64>,
    store: Option<&str>,
    trace: bool,
    checkpoint: &Path,
) -> Result<Option<Dsv41ExpertStream>, String> {
    let Some(cache_mib) = cache_mib else {
        if store.is_some() || trace {
            return Err("--dsv41-expert-store/--dsv41-expert-trace need --dsv41-expert-cache".into());
        }
        return Ok(None);
    };
    if !(0..=1_048_576).contains(&cache_mib) {
        return Err("--dsv41-expert-cache must be in [0,1048576] MiB".into());
    }
    if cache_mib == 0 {
        if store.is_some() || trace {
            return Err("--dsv41-expert-cache 0 disables streaming; remove --dsv41-expert-store/--dsv41-expert-trace".into());
        }
        return Ok(None);
    }
    if cache_mib < 512 {
        return Err("--dsv41-expert-cache must be 0 or >= 512 MiB".into());
    }
    let store_dir = match store {
        Some("") => return Err("--dsv41-expert-store must not be empty".into()),
        Some(dir) => PathBuf::from(dir),
        None => {
            let text = checkpoint.to_string_lossy();
            let mut end = text.len();
            while end > 1 && text.as_bytes()[end - 1] == b'/' {
                end -= 1;
            }
            PathBuf::from(format!("{}-expert-sidecar", &text[..end]))
        }
    };
    Ok(Some(Dsv41ExpertStream { cache_mib: cache_mib as u64, store_dir, trace, fingerprint: None }))
}

pub(super) fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Return `"-"` only for a missing file; return `Err` on every non-regular file, FIFO, permission, or I/O error.
/// Follows Hugging Face snapshot symlinks to `../../blobs/<oid>` (matching C++ `Dsv41FileSha256`).
fn dsv41_file_sha256(path: &Path) -> Result<String, String> {
    let mut file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok("-".into()),
        Err(e) => return Err(format!("DeepSeek-V4.1 expert sidecar cannot read {}: {e}", path.display())),
    };
    let meta = file
        .metadata()
        .map_err(|e| format!("DeepSeek-V4.1 expert sidecar cannot stat {}: {e}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(format!("DeepSeek-V4.1 expert sidecar {}: not a regular file", path.display()));
    }
    let expected_len = meta.len();
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut off = 0u64;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                hash.update(&buf[..n]);
                // Do not leave large source shards in the page cache while hashing for integrity.
                if let (Ok(off_i64), Ok(len_i64)) = (i64::try_from(off), i64::try_from(n)) {
                    // SAFETY: file is an open regular file descriptor owned by this function.
                    let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), off_i64, len_i64, libc::POSIX_FADV_DONTNEED) };
                }
                off = off.saturating_add(n as u64);
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("DeepSeek-V4.1 expert sidecar cannot read {}: {e}", path.display())),
        }
    }
    if off != expected_len {
        return Err(format!(
            "DeepSeek-V4.1 expert sidecar {} changed size during read ({off} != {expected_len})",
            path.display()
        ));
    }
    Ok(hex_digest(&hash.finalize()))
}

fn dsv41_source_weight_names(checkpoint: &Path) -> Result<Vec<String>, String> {
    let entries = fs::read_dir(checkpoint)
        .map_err(|e| format!("DeepSeek-V4.1 expert sidecar cannot list {}: {e}", checkpoint.display()))?;
    let mut weights = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            format!("DeepSeek-V4.1 expert sidecar cannot read directory entry in {}: {e}", checkpoint.display())
        })?;
        let raw_name = entry.file_name();
        let raw_bytes = raw_name.as_bytes();
        if raw_bytes.starts_with(b".") || !raw_bytes.ends_with(b".safetensors") {
            continue;
        }
        let Some(name) = raw_name.to_str() else {
            return Err(format!(
                "DeepSeek-V4.1 expert sidecar source weight has non-UTF-8 name in {}",
                checkpoint.display()
            ));
        };
        if memory_fit::is_engram_sidecar(name) {
            continue;
        }
        match fs::metadata(entry.path()) {
            Ok(meta) if meta.is_dir() => continue,
            Ok(meta) if meta.file_type().is_file() => weights.push(name.to_string()),
            Ok(_) => {
                return Err(format!("DeepSeek-V4.1 expert sidecar source weight {name} is not a regular file"));
            }
            Err(e) if e.kind() == ErrorKind::NotFound => continue, // dangling symlink, matching C++
            Err(e) => {
                return Err(format!(
                    "DeepSeek-V4.1 expert sidecar cannot inspect {}: {e}",
                    entry.path().display()
                ));
            }
        }
    }
    weights.sort();
    Ok(weights)
}

#[cfg(test)]
thread_local! {
    pub(in crate::cli) static DSV41_HASH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Bind the sidecar to checkpoint metadata plus source weight content (all direct non-hidden,
/// non-Engram `*.safetensors` shards), matching `engine/model/deepseekv41/expert_store.h` and
/// `tools/build_dsv41_expert_sidecar.py`.
pub(in crate::cli) fn try_dsv41_checkpoint_fingerprint(checkpoint: &Path) -> Result<String, String> {
    #[cfg(test)]
    DSV41_HASH_CALLS.set(DSV41_HASH_CALLS.get() + 1);
    let mut text = String::new();
    for name in ["config.json", "quantization_config.json", "model.safetensors.index.json"] {
        let digest = dsv41_file_sha256(&checkpoint.join(name))?;
        text.push_str(&format!("{name}:{digest}\n"));
    }
    for name in dsv41_source_weight_names(checkpoint)? {
        let digest = dsv41_file_sha256(&checkpoint.join(&name))?;
        if digest == "-" {
            return Err(format!("DeepSeek-V4.1 expert sidecar source weight disappeared: {name}"));
        }
        text.push_str(&format!("{name}:{digest}\n"));
    }
    Ok(hex_digest(&Sha256::digest(text.as_bytes())))
}

#[cfg(test)]
pub(in crate::cli) fn dsv41_checkpoint_fingerprint(checkpoint: &Path) -> String {
    try_dsv41_checkpoint_fingerprint(checkpoint).expect("test checkpoint fingerprint")
}

fn dsv41_is_lower_hex_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Worst-case working set of one MoE layer: a forward/prefill pass may select any subset of
/// that layer's routed experts, so the arena must hold a whole layer's records.
fn dsv41_max_layer_bytes(layer_lengths: &[Vec<u64>]) -> Result<u64, String> {
    let mut worst = 0u64;
    for lens in layer_lengths {
        let sum = lens
            .iter()
            .try_fold(0u64, |acc, &bytes| acc.checked_add(bytes))
            .ok_or_else(|| "DeepSeek-V4.1 expert streaming routed working set overflows".to_string())?;
        worst = worst.max(sum);
    }
    Ok(worst)
}

fn dsv41_tile_dwords(k: u64) -> Option<u64> {
    if (1..=8).contains(&k) {
        Some(8 * k)
    } else if k == 15 || k == 25 || k == 35 {
        Some(4 * (2 * (k / 10) + 1))
    } else {
        None
    }
}

fn parse_u64_field(text: &str, what: &str) -> Result<u64, String> {
    if text.is_empty() || text.starts_with('-') || text.starts_with('+') {
        return Err(format!("invalid {what} in schema"));
    }
    text.parse::<u64>().map_err(|_| format!("invalid {what} in schema"))
}

const DSV41_MAX_MANIFEST_BYTES: u64 = 64 << 20;
const DSV41_MAX_EXPERT_RECORDS: u64 = 1 << 20;

fn open_dsv41_sidecar_regular(path: &Path) -> std::io::Result<(fs::File, fs::Metadata)> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    Ok((file, meta))
}

#[derive(Debug)]
pub(super) struct Dsv41ExpertSidecarAccounting {
    pub(super) cache_bytes: u64,
    pub(super) staging_bytes: u64,
    declared_fingerprint: String,
}

/// Fail closed when the sidecar directory, manifest or checkpoint fingerprint cannot be used.
/// Returns the verified source-weight fingerprint for forwarding to the plugin.
pub(in crate::cli) fn validate_dsv41_expert_stream(
    checkpoint: &Path,
    cfg: &formats::DeepseekV41Config,
    stream: &Dsv41ExpertStream,
) -> Result<String, String> {
    dsv41_expert_sidecar_accounting(checkpoint, cfg, stream).map(|a| a.declared_fingerprint)
}

/// Validate the sidecar manifest and compute its UMA cache plus the two pinned staging buffers.
fn dsv41_expert_sidecar_accounting(
    checkpoint: &Path,
    cfg: &formats::DeepseekV41Config,
    stream: &Dsv41ExpertStream,
) -> Result<Dsv41ExpertSidecarAccounting, String> {
    let layout = dsv41_expert_sidecar_layout(cfg, stream)?;
    if layout.declared_fingerprint != try_dsv41_checkpoint_fingerprint(checkpoint)? {
        return Err(format!("{}: fingerprint does not match the checkpoint", stream.store_dir.display()));
    }
    Ok(layout)
}

/// The checkpoint geometry that each manifest must have.
struct ManifestGeometry {
    layers: u64,
    experts: u64,
    hidden: u64,
    inter: u64,
    total_experts: u64,
}

impl ManifestGeometry {
    fn new(cfg: &formats::DeepseekV41Config) -> Result<Self, String> {
        let layers = cfg.num_hidden_layers.max(0) as u64;
        let experts = cfg.n_routed_experts.max(0) as u64;
        let hidden = cfg.hidden_size.max(0) as u64;
        let inter = cfg.moe_intermediate_size.max(0) as u64;
        if layers == 0 || experts == 0 || hidden == 0 || inter == 0 {
            return Err("DeepSeek-V4.1 expert streaming needs a positive layer/expert/hidden/inter geometry".into());
        }
        if !hidden.is_multiple_of(128) || !inter.is_multiple_of(128) {
            return Err("DeepSeek-V4.1 expert streaming needs hidden and inter multiples of 128".into());
        }
        let total_experts = layers
            .checked_mul(experts)
            .filter(|&n| n <= DSV41_MAX_EXPERT_RECORDS)
            .ok_or_else(|| format!("DeepSeek-V4.1 expert streaming geometry {layers}x{experts} is too large"))?;
        Ok(Self { layers, experts, hidden, inter, total_experts })
    }
}

/// Read the manifest text and the byte size of experts.bin.
fn read_dsv41_manifest(store: &Path, manifest: &Path) -> Result<(String, u64), String> {
    let bin = store.join("experts.bin");
    let (_, bin_meta) = open_dsv41_sidecar_regular(&bin).map_err(|e| {
        format!(
            "DeepSeek-V4.1 expert streaming sidecar missing {}: {e} \
             (build it with tools/build_dsv41_expert_sidecar.py or pass --dsv41-expert-store)",
            bin.display()
        )
    })?;
    if !bin_meta.is_file() || bin_meta.len() == 0 {
        return Err(format!("DeepSeek-V4.1 expert streaming sidecar {} is not a non-empty regular file", bin.display()));
    }
    let (mut manifest_file, manifest_meta) = open_dsv41_sidecar_regular(manifest)
        .map_err(|e| format!("DeepSeek-V4.1 expert streaming manifest unreadable {}: {e}", manifest.display()))?;
    if !manifest_meta.is_file()
        || manifest_meta.len() == 0
        || manifest_meta.len() > DSV41_MAX_MANIFEST_BYTES
    {
        return Err(format!("DeepSeek-V4.1 expert streaming manifest has an invalid size or type: {}", manifest.display()));
    }
    let mut text = String::new();
    manifest_file
        .by_ref()
        .take(DSV41_MAX_MANIFEST_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|e| format!("DeepSeek-V4.1 expert streaming manifest unreadable {}: {e}", manifest.display()))?;
    if text.len() as u64 > DSV41_MAX_MANIFEST_BYTES {
        return Err(format!("DeepSeek-V4.1 expert streaming manifest is too large: {}", manifest.display()));
    }
    Ok((text, bin_meta.len()))
}

const MANIFEST_COLUMNS: [&str; 26] = [
    "layer", "expert", "offset", "length", "w1_k", "w1_tiles_off", "w1_tiles_bytes",
    "w1_in_off", "w1_in_bytes", "w1_out_off", "w1_out_bytes", "w2_k", "w2_tiles_off",
    "w2_tiles_bytes", "w2_in_off", "w2_in_bytes", "w2_out_off", "w2_out_bytes", "w3_k",
    "w3_tiles_off", "w3_tiles_bytes", "w3_in_off", "w3_in_bytes", "w3_out_off",
    "w3_out_bytes", "sha256",
];

/// Check the metadata lines and the column header against the checkpoint and the verified fingerprint.
fn check_manifest_header(
    meta: &BTreeMap<&str, &str>,
    columns: &str,
    geometry: &ManifestGeometry,
    stream: &Dsv41ExpertStream,
    manifest: &Path,
) -> Result<(), String> {
    let expect =
        |key: &str| meta.get(key).ok_or_else(|| format!("{}: missing metadata {key}", manifest.display()));
    let cols = columns.split('\t').collect::<Vec<_>>();
    let declared_fingerprint = *expect("checkpoint_fingerprint")?;
    if meta.len() != 7
        || *expect("format")? != "crucible-dsv41-expert-sidecar"
        || *expect("version")? != "3"
        || parse_u64_field(expect("layers")?, "layers")? != geometry.layers
        || parse_u64_field(expect("experts")?, "experts")? != geometry.experts
        || parse_u64_field(expect("hidden")?, "hidden")? != geometry.hidden
        || parse_u64_field(expect("inter")?, "inter")? != geometry.inter
        || !dsv41_is_lower_hex_sha256(declared_fingerprint)
        || stream.fingerprint.as_deref().is_some_and(|fp| fp != declared_fingerprint)
        || cols.as_slice() != MANIFEST_COLUMNS
    {
        return Err(format!("{}: metadata or column header does not match the checkpoint", manifest.display()));
    }
    Ok(())
}

/// The expert records that the manifest rows declare.
struct ManifestRecords {
    rows: u64,
    max_record: u64,
    seen: Vec<bool>,
    spans: Vec<(u64, u64)>,
    layer_lengths: Vec<Vec<u64>>,
}

impl ManifestRecords {
    fn new(geometry: &ManifestGeometry) -> Self {
        Self {
            rows: 0,
            max_record: 0,
            seen: vec![false; geometry.total_experts as usize],
            spans: Vec::with_capacity(geometry.total_experts as usize),
            layer_lengths: vec![Vec::<u64>::new(); geometry.layers as usize],
        }
    }

    fn add_row(
        &mut self,
        line: &str,
        geometry: &ManifestGeometry,
        bin_bytes: u64,
        manifest: &Path,
    ) -> Result<(), String> {
        let f = line.split('\t').collect::<Vec<_>>();
        if f.len() != MANIFEST_COLUMNS.len() {
            return Err(format!("{}: bad manifest row ({} fields)", manifest.display(), f.len()));
        }
        let layer = f[0].parse::<u64>().map_err(|_| "bad manifest layer".to_string())?;
        let expert = f[1].parse::<u64>().map_err(|_| "bad manifest expert".to_string())?;
        if layer >= geometry.layers || expert >= geometry.experts {
            return Err(format!("{}: layer/expert out of range", manifest.display()));
        }
        let slot = (layer * geometry.experts + expert) as usize;
        if self.seen[slot] {
            return Err(format!("{}: duplicate manifest row", manifest.display()));
        }
        self.seen[slot] = true;
        let offset = parse_u64_field(f[2], "offset")?;
        let length = parse_u64_field(f[3], "length")?;
        if length == 0 || offset % 4096 != 0 || length % 4096 != 0 {
            return Err(format!("{}: unaligned manifest record", manifest.display()));
        }
        if offset > bin_bytes || length > bin_bytes - offset {
            return Err(format!("{}: manifest record lies outside experts.bin", manifest.display()));
        }
        if !dsv41_is_lower_hex_sha256(f[25]) {
            return Err(format!("{}: invalid record digest in manifest", manifest.display()));
        }
        self.spans.push((offset, offset + length));
        self.layer_lengths[layer as usize].push(length);
        check_record_sections(&f, geometry, length, manifest)?;
        self.rows += 1;
        self.max_record = self.max_record.max(length);
        Ok(())
    }
}

/// Check the size, alignment and place of the nine sections (tiles, in scale, out scale for w1, w2, w3) of one record.
fn check_record_sections(f: &[&str], geometry: &ManifestGeometry, length: u64, manifest: &Path) -> Result<(), String> {
    let in_dims = [geometry.hidden, geometry.inter, geometry.hidden];
    let out_dims = [geometry.inter, geometry.hidden, geometry.inter];
    let mut spans = Vec::with_capacity(9);
    for p in 0..3usize {
        let b = 4 + p * 7;
        let k = parse_u64_field(f[b], "k")?;
        let tile_dwords =
            dsv41_tile_dwords(k).ok_or_else(|| format!("{}: invalid EXL3 k in manifest", manifest.display()))?;
        let tiles_off = parse_u64_field(f[b + 1], "tiles_off")?;
        let tiles_bytes = parse_u64_field(f[b + 2], "tiles_bytes")?;
        let in_off = parse_u64_field(f[b + 3], "in_off")?;
        let in_bytes = parse_u64_field(f[b + 4], "in_bytes")?;
        let out_off = parse_u64_field(f[b + 5], "out_off")?;
        let out_bytes = parse_u64_field(f[b + 6], "out_bytes")?;
        if tiles_off % 256 != 0 || in_off % 256 != 0 || out_off % 256 != 0 {
            return Err(format!("{}: unaligned manifest section", manifest.display()));
        }
        let expected_tiles = (out_dims[p] / 16)
            .checked_mul(in_dims[p] / 16)
            .and_then(|v| v.checked_mul(tile_dwords))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| format!("{}: manifest section size overflow", manifest.display()))?;
        let expected_in = in_dims[p].saturating_mul(2);
        let expected_out = out_dims[p].saturating_mul(2);
        if tiles_bytes != expected_tiles || in_bytes != expected_in || out_bytes != expected_out {
            return Err(format!("{}: section size does not match manifest geometry", manifest.display()));
        }
        for (off, bytes) in [(tiles_off, tiles_bytes), (in_off, in_bytes), (out_off, out_bytes)] {
            let end = off
                .checked_add(bytes)
                .filter(|end| *end <= length)
                .ok_or_else(|| format!("{}: manifest section lies outside record", manifest.display()))?;
            spans.push((off, end));
        }
    }
    if has_overlap(spans) {
        return Err(format!("{}: overlapping manifest sections", manifest.display()));
    }
    Ok(())
}

fn has_overlap(mut spans: Vec<(u64, u64)>) -> bool {
    spans.sort_unstable();
    spans.windows(2).any(|pair| pair[1].0 < pair[0].1)
}

/// Auto-fit needs only sizes. A manifest fingerprint is a claim, never a source of trust.
/// After admission, check it against the verified digest on every subsequent layout pass.
pub(super) fn dsv41_expert_sidecar_layout(
    cfg: &formats::DeepseekV41Config,
    stream: &Dsv41ExpertStream,
) -> Result<Dsv41ExpertSidecarAccounting, String> {
    let manifest = stream.store_dir.join("manifest.tsv");
    let (text, bin_bytes) = read_dsv41_manifest(&stream.store_dir, &manifest)?;
    let geometry = ManifestGeometry::new(cfg)?;
    let mut meta = BTreeMap::<&str, &str>::new();
    let mut saw_columns = false;
    let mut records = ManifestRecords::new(&geometry);
    for line in text.lines() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            if saw_columns {
                return Err(format!("{}: metadata after column header", manifest.display()));
            }
            let rest = rest.trim_start();
            let (key, value) =
                rest.split_once('=').ok_or_else(|| format!("{}: bad metadata line", manifest.display()))?;
            if meta.insert(key, value).is_some() {
                return Err(format!("{}: duplicate metadata {key}", manifest.display()));
            }
            continue;
        }
        if !saw_columns {
            check_manifest_header(&meta, line, &geometry, stream, &manifest)?;
            saw_columns = true;
            continue;
        }
        records.add_row(line, &geometry, bin_bytes, &manifest)?;
    }
    if !saw_columns {
        return Err(format!("{}: missing manifest header", manifest.display()));
    }
    let ManifestRecords { rows, max_record, spans, layer_lengths, .. } = records;
    if rows != geometry.total_experts {
        return Err(format!("{}: manifest has {rows} of {} experts", manifest.display(), geometry.total_experts));
    }
    if has_overlap(spans) {
        return Err(format!("{}: overlapping manifest records", manifest.display()));
    }
    let worst_layer_bytes = dsv41_max_layer_bytes(&layer_lengths)?;
    let cache_bytes = stream
        .cache_mib
        .checked_mul(BYTES_PER_MIB)
        .ok_or_else(|| "DeepSeek-V4.1 expert streaming cache size overflows".to_string())?;
    if cache_bytes < max_record {
        return Err(format!(
            "DeepSeek-V4.1 expert streaming cache {} MiB is smaller than the largest expert record ({max_record} bytes)",
            stream.cache_mib
        ));
    }
    if cache_bytes < worst_layer_bytes {
        return Err(format!(
            "DeepSeek-V4.1 expert streaming cache {} MiB is smaller than one layer's routed-expert working set ({worst_layer_bytes} bytes)",
            stream.cache_mib
        ));
    }
    let staging_bytes = max_record
        .checked_mul(2)
        .ok_or_else(|| "DeepSeek-V4.1 expert streaming staging size overflows".to_string())?;
    Ok(Dsv41ExpertSidecarAccounting {
        cache_bytes,
        staging_bytes,
        declared_fingerprint: meta["checkpoint_fingerprint"].to_string(),
    })
}

#[cfg(test)]
pub(in crate::cli) fn write_dsv41_test_sidecar(
    checkpoint: &Path,
    store: &Path,
    cfg: &formats::DeepseekV41Config,
    cache_mib: u64,
) -> Dsv41ExpertStream {
    assert_eq!((cfg.hidden_size, cfg.moe_intermediate_size), (128, 128));
    let layers = cfg.num_hidden_layers as u64;
    let experts = cfg.n_routed_experts as u64;
    assert!(layers > 0 && experts > 0);
    let record_len = 8192u64;
    let fp = dsv41_checkpoint_fingerprint(checkpoint);
    let columns = "layer\texpert\toffset\tlength\tw1_k\tw1_tiles_off\tw1_tiles_bytes\tw1_in_off\t\
                   w1_in_bytes\tw1_out_off\tw1_out_bytes\tw2_k\tw2_tiles_off\tw2_tiles_bytes\tw2_in_off\t\
                   w2_in_bytes\tw2_out_off\tw2_out_bytes\tw3_k\tw3_tiles_off\tw3_tiles_bytes\tw3_in_off\t\
                   w3_in_bytes\tw3_out_off\tw3_out_bytes\tsha256";
    let record_digest = hex_digest(&Sha256::digest(vec![0u8; record_len as usize]));
    let header = format!(
        "# format=crucible-dsv41-expert-sidecar\n# version=3\n# layers={layers}\n# experts={experts}\n\
         # hidden=128\n# inter=128\n# checkpoint_fingerprint={fp}\n{columns}\n"
    );
    let mut manifest = header;
    for slot in 0..layers * experts {
        let layer = slot / experts;
        let expert = slot % experts;
        let offset = slot * record_len;
        manifest.push_str(&format!("{layer}\t{expert}\t{offset}\t{record_len}"));
        for p in 0..3u64 {
            let base = p * 2560;
            manifest.push_str(&format!(
                "\t1\t{base}\t2048\t{}\t256\t{}\t256",
                base + 2048,
                base + 2304
            ));
        }
        manifest.push_str(&format!("\t{record_digest}\n"));
    }
    fs::create_dir_all(store).unwrap();
    fs::write(store.join("manifest.tsv"), manifest).unwrap();
    fs::write(store.join("experts.bin"), vec![0u8; (layers * experts * record_len) as usize]).unwrap();
    Dsv41ExpertStream { cache_mib, store_dir: store.to_path_buf(), trace: false, fingerprint: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsv41_expert_stream_validates_options_and_sidecar_manifest() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-dsv41-stream-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        let mut cfg = formats::DeepseekV41Config::flash_41(false);
        cfg.num_hidden_layers = 1;
        cfg.n_routed_experts = 1;
        cfg.hidden_size = 128;
        cfg.moe_intermediate_size = 128;
        assert!(resolve_dsv41_expert_stream(Some(256), None, false, &dir).unwrap_err().contains(">= 512"));
        assert!(resolve_dsv41_expert_stream(None, Some("/tmp/x"), false, &dir).is_err());
        let trailing = resolve_dsv41_expert_stream(Some(512), None, false, Path::new("/tmp/ckpt/"))
            .unwrap()
            .unwrap();
        assert_eq!(trailing.store_dir, PathBuf::from("/tmp/ckpt-expert-sidecar"));
        let root = resolve_dsv41_expert_stream(Some(512), None, false, Path::new("/"))
            .unwrap()
            .unwrap();
        assert_eq!(root.store_dir, PathBuf::from("/-expert-sidecar"));
        let store = dir.join("sidecar");
        let stream =
            Dsv41ExpertStream { cache_mib: 512, store_dir: store.clone(), trace: false, fingerprint: None };
        let missing = dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).unwrap_err();
        assert!(missing.contains("sidecar missing"), "{missing}");
        fs::create_dir_all(&store).unwrap();
        // 128x128 K=1: each projection is 2048 tiles + 256 in scale + 256 out scale = 2560 bytes,
        // padded to 256-byte sections; three projections end at 7680 -> 8192-byte record.
        let fp = dsv41_checkpoint_fingerprint(&dir);
        assert_eq!(fp, "cea5242925331d8b54956da0e0d85bab4b3708792d2fe241b58b816be7d67d79");
        let mut row = vec![
            "0".to_string(),
            "0".to_string(),
            "0".to_string(),
            "8192".to_string(),
        ];
        for p in 0..3usize {
            let base = p * 2560;
            row.extend([
                "1".to_string(),
                base.to_string(),
                "2048".to_string(),
                (base + 2048).to_string(),
                "256".to_string(),
                (base + 2304).to_string(),
                "256".to_string(),
            ]);
        }
        let header = "# format=crucible-dsv41-expert-sidecar\n# version=3\n# layers=1\n# experts=1\n\
                      # hidden=128\n# inter=128\n";
        let columns = "layer\texpert\toffset\tlength\tw1_k\tw1_tiles_off\tw1_tiles_bytes\tw1_in_off\t\
                       w1_in_bytes\tw1_out_off\tw1_out_bytes\tw2_k\tw2_tiles_off\tw2_tiles_bytes\tw2_in_off\t\
                       w2_in_bytes\tw2_out_off\tw2_out_bytes\tw3_k\tw3_tiles_off\tw3_tiles_bytes\tw3_in_off\t\
                       w3_in_bytes\tw3_out_off\tw3_out_bytes\tsha256\n";
        let digest = hex_digest(&Sha256::digest(vec![0u8; 8192]));
        row.push(digest);
        fs::write(store.join("manifest.tsv"), format!("{header}# checkpoint_fingerprint={fp}\n{columns}{}\n", row.join("\t")))
            .unwrap();
        fs::write(store.join("experts.bin"), vec![0u8; 8192]).unwrap();
        let acc = dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).unwrap();
        assert_eq!(acc.cache_bytes, 512 << 20);
        assert_eq!(acc.staging_bytes, 16_384);
        // A wrong EXL3 width code fails closed.
        let bad = fs::read_to_string(store.join("manifest.tsv")).unwrap().replace("\t1\t0\t2048", "\t9\t0\t2048");
        fs::write(store.join("manifest.tsv"), bad).unwrap();
        assert!(dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dsv41_expert_sidecar_rejects_symlinks_bad_geometry_cap_and_small_cache() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-dsv41-harden-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128}"#,
        )
        .unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        let cfg = formats::deepseekv41_config(&dir).unwrap();
        let store = dir.join("sidecar");
        let stream = write_dsv41_test_sidecar(&dir, &store, &cfg, 512);
        assert!(dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).is_ok());

        let small = Dsv41ExpertStream { cache_mib: 0, ..stream.clone() };
        let err = dsv41_expert_sidecar_accounting(&dir, &cfg, &small).unwrap_err();
        assert!(err.contains("smaller than the largest expert record"), "{err}");

        let mut bad_hidden = cfg.clone();
        bad_hidden.hidden_size = 130;
        let err = dsv41_expert_sidecar_accounting(&dir, &bad_hidden, &stream).unwrap_err();
        assert!(err.contains("multiples of 128"), "{err}");
        let mut bad_inter = cfg.clone();
        bad_inter.moe_intermediate_size = 96;
        let err = dsv41_expert_sidecar_accounting(&dir, &bad_inter, &stream).unwrap_err();
        assert!(err.contains("multiples of 128"), "{err}");

        let mut huge = cfg.clone();
        huge.num_hidden_layers = 2048;
        huge.n_routed_experts = 1024;
        let err = dsv41_expert_sidecar_accounting(&dir, &huge, &stream).unwrap_err();
        assert!(err.contains("too large"), "{err}");

        // O_NOFOLLOW rejects symlinked sidecar files instead of following them.
        fs::rename(store.join("manifest.tsv"), store.join("manifest.real")).unwrap();
        std::os::unix::fs::symlink("manifest.real", store.join("manifest.tsv")).unwrap();
        let err = dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).unwrap_err();
        assert!(err.contains("unreadable"), "{err}");
        fs::remove_file(store.join("manifest.tsv")).unwrap();
        fs::rename(store.join("manifest.real"), store.join("manifest.tsv")).unwrap();
        fs::rename(store.join("experts.bin"), store.join("experts.real")).unwrap();
        std::os::unix::fs::symlink("experts.real", store.join("experts.bin")).unwrap();
        let err = dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).unwrap_err();
        assert!(err.contains("sidecar missing"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dsv41_expert_sidecar_binds_source_weights_and_rejects_overlap_and_bad_digest() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-dsv41-integrity-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        fs::write(dir.join("model-00001.safetensors"), b"source-weights-ONE").unwrap();
        // Hidden and Engram sidecars are excluded from the source-weight fingerprint.
        fs::write(dir.join(".tmp.safetensors"), b"hidden-ignored").unwrap();
        fs::write(dir.join("ngram_embedding.safetensors"), b"ignored").unwrap();
        let fp1 = dsv41_checkpoint_fingerprint(&dir);
        assert_eq!(fp1, "c894fbda00e502146e3c103d06707c56d2a1609f80881c8c2c6be14a08497efb");
        // Same-length in-place edit must still invalidate the content fingerprint.
        fs::write(dir.join("model-00001.safetensors"), b"source-weights-TWO").unwrap();
        let fp2 = dsv41_checkpoint_fingerprint(&dir);
        assert_ne!(fp1, fp2);
        let mut cfg = formats::DeepseekV41Config::flash_41(false);
        cfg.num_hidden_layers = 1;
        cfg.n_routed_experts = 2;
        cfg.hidden_size = 128;
        cfg.moe_intermediate_size = 128;
        let store = dir.join("sidecar");
        let stream = write_dsv41_test_sidecar(&dir, &store, &cfg, 512);
        assert!(dsv41_expert_sidecar_accounting(&dir, &cfg, &stream).is_ok());
        let original = fs::read_to_string(store.join("manifest.tsv")).unwrap();
        let verified = Dsv41ExpertStream { fingerprint: Some(fp2.clone()), ..stream.clone() };
        assert!(dsv41_expert_sidecar_layout(&cfg, &verified).is_ok());
        fs::write(store.join("manifest.tsv"), original.replace(&fp2, &fp1)).unwrap();
        // An estimate may use the layout. Neither admission nor a verified fit may accept a stale digest.
        assert!(dsv41_expert_sidecar_layout(&cfg, &stream).is_ok());
        assert!(validate_dsv41_expert_stream(&dir, &cfg, &stream).is_err());
        assert!(dsv41_expert_sidecar_layout(&cfg, &verified).is_err());
        fs::write(store.join("manifest.tsv"), original.replace(&fp2, "bad")).unwrap();
        assert!(dsv41_expert_sidecar_layout(&cfg, &stream).is_err());
        let bad_digest = original.replace(&{
            let first = original.lines().find(|l| l.starts_with("0\t0\t")).unwrap().to_string();
            first.rsplit('\t').next().unwrap().to_string()
        }, "deadbeef");
        fs::write(store.join("manifest.tsv"), bad_digest).unwrap();
        assert!(dsv41_expert_sidecar_accounting(&dir, &cfg, &stream)
            .unwrap_err()
            .contains("invalid record digest"));
        let row1 = original.lines().find(|l| l.starts_with("0\t1\t")).unwrap();
        let mut fields = row1.split('\t').collect::<Vec<_>>();
        fields[2] = "0";
        let aliased = original.replace(row1, &fields.join("\t"));
        fs::write(store.join("manifest.tsv"), aliased).unwrap();
        assert!(dsv41_expert_sidecar_accounting(&dir, &cfg, &stream)
            .unwrap_err()
            .contains("overlapping manifest records"));
        let lengths = vec![vec![8192u64; 200]];
        assert_eq!(dsv41_max_layer_bytes(&lengths).unwrap(), 200 * 8192);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expert_io_04_fingerprint_rejects_fifo_and_unreadable_but_allows_hf_symlinks() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("crucible-uma-dsv41-io04-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("blobs")).unwrap();
        let ckpt = dir.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();

        // 1. Valid HF-style symlinks to ../../blobs/<oid> succeed and match direct regular files.
        fs::write(dir.join("blobs/cfg"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(dir.join("blobs/w1"), b"SHARD_BYTES_01").unwrap();
        std::os::unix::fs::symlink("../blobs/cfg", ckpt.join("config.json")).unwrap();
        std::os::unix::fs::symlink("../blobs/w1", ckpt.join("model-00001.safetensors")).unwrap();

        let direct = dir.join("direct");
        fs::create_dir_all(&direct).unwrap();
        fs::write(direct.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(direct.join("model-00001.safetensors"), b"SHARD_BYTES_01").unwrap();
        assert_eq!(
            try_dsv41_checkpoint_fingerprint(&ckpt).unwrap(),
            try_dsv41_checkpoint_fingerprint(&direct).unwrap()
        );
        // Missing optional file returns Ok("-").
        assert_eq!(dsv41_file_sha256(&direct.join("quantization_config.json")).unwrap(), "-");

        // 2. FIFO must fail closed with Err without hanging (both directly and as a checkpoint shard).
        let fifo = dir.join("bad.fifo");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let fifo_clone = fifo.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(dsv41_file_sha256(&fifo_clone));
        });
        let got_fifo = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("dsv41_file_sha256 blocked on FIFO");
            }
        };
        assert!(got_fifo.is_err(), "FIFO must fail closed with Err: {got_fifo:?}");

        let fifo_ckpt = dir.join("fifo-ckpt");
        fs::create_dir_all(&fifo_ckpt).unwrap();
        fs::write(fifo_ckpt.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        let shard_fifo = fifo_ckpt.join("model-00001.safetensors");
        let cshard = CString::new(shard_fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cshard is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cshard.as_ptr(), 0o600) }, 0);
        assert!(
            try_dsv41_checkpoint_fingerprint(&fifo_ckpt).is_err(),
            "FIFO weight shard must fail closed"
        );

        // 3. Unreadable file (0o000), directory-as-file, and unreadable dir all fail closed with Err.
        let unreadable = dir.join("unreadable.bin");
        fs::write(&unreadable, b"secret").unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
        let got_unreadable = dsv41_file_sha256(&unreadable);
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(got_unreadable.is_err(), "unreadable file must fail closed with Err: {got_unreadable:?}");

        let dir_as_cfg = dir.join("dir-as-cfg");
        fs::create_dir_all(dir_as_cfg.join("config.json")).unwrap();
        assert!(
            try_dsv41_checkpoint_fingerprint(&dir_as_cfg).is_err(),
            "directory named config.json must fail closed"
        );

        let no_read_dir = dir.join("no-read-dir");
        fs::create_dir_all(&no_read_dir).unwrap();
        fs::set_permissions(&no_read_dir, fs::Permissions::from_mode(0o000)).unwrap();
        let got_dir_err = try_dsv41_checkpoint_fingerprint(&no_read_dir);
        fs::set_permissions(&no_read_dir, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(got_dir_err.is_err(), "unreadable checkpoint dir must fail closed: {got_dir_err:?}");

        let _ = fs::remove_dir_all(&dir);
    }
}
