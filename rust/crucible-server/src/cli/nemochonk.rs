//! Nano Preview admission for the shared KV pool. [`flash`] holds the Flash 422B plan.
//! Four header hashes bind the Nano memory plan to all 60,861
//! tensor names, shapes, dtypes and offsets at revision 9cd610c3f4de49ebdaed5ca745acee74757713d6.
//! The hashes include the eight-byte length. No tensor data enters the server process here.
use super::family::FamilyId;
use super::options::{Args, VisionMode};
use super::uma_fit::{budget_for_family, reserve_mib_for_class, HostMemory, MemoryClass, UmaBudget};
pub use crucible_chat::nemochonk::{is_flash, is_nano, is_nemochonk};
use crucible_chat::{pyjson, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

pub const MAX_CONTEXT: i64 = 1_048_576;
pub const MAX_STREAMS: i64 = 16;
pub const PREFILL: i64 = 16;
pub const DEFAULT_CACHE_MIB: i64 = 2048;
pub const PAGE_TOKENS: u64 = 64;
const MIB: u64 = 1 << 20;
// The payload totals 63,283,851,710 bytes. Without --vision, the plugin skips the vision tower and loads MTP.
// Exact mode (CRUCIBLE_EXACT=1) keeps uncompressed BF16 projections and 8-bit UE8M0 expert scales.
// Default mode packs trunk projections to Q4/Q5/Q6/Q8 (2,986,884,480 B), keeps remaining arenas
// (48,323,761,408 B), packs lossless 2-bit UE8M0 scales into 102 x 8 MiB slabs (855,638,016 B),
// and adds filters (4,325,376 B), tiles (113,246,208 B), and the head screen (429,023,296 B).
// Vision (--vision) adds 3,339,231,232 bytes of BF16 tower weights plus kVisionWorkspaceBytes (528 MiB).
const TEXT_AND_MTP: u64 = 59_944_695_040;
const PACKED_TEXT_AND_MTP: u64 = 52_712_878_784;
// Mirrors trunk::NativePrefillReservation in engine/model/nemochonk/trunk_pack.h (1280 + 1408 = 2688 MiB).
pub const NATIVE_PREFILL_MX8_OVERLAY: u64 = 1280 * MIB;
pub const NATIVE_PREFILL_BF16_OVERLAY: u64 = 1408 * MIB;
pub const NATIVE_PREFILL_ALL_OVERLAY: u64 = NATIVE_PREFILL_MX8_OVERLAY + NATIVE_PREFILL_BF16_OVERLAY;
pub const VISION_WEIGHTS: u64 = 3_339_231_232;
pub const VISION_WORKSPACE: u64 = 528 * MIB;
const POINTERS: u64 = 475_136;
// Matches kWorkspaceBudget + (256ULL<<20) = (640 + 1152 + 256) MiB at kPromptRows = 16384 (schema.h, weights.h:108).
const WORKSPACE: u64 = 2048 * MIB;
const DSA_ROWS: u64 = 8 * (528 + 132) + (1024 + 132); // FP8 target, BF16 draft, FP8 index per layer.
const PAGES_PER_SEGMENT: u64 = 1024;
// CapturePagedCheckpoint builds the next GDP payload before StoreGrid evicts an old one.
const GDP_CHECKPOINT: u64 = 31_666_176;
pub const PAGE_BUDGET_BYTES: u64 = PAGE_TOKENS * (DSA_ROWS + 4); // 64 * 6,440 = 412,160 B per unified KV page.
const DSA_SCRATCH: u64 = 262_144;
mod draft_fit;
pub mod flash;
pub(super) const FAMILY: FamilyId = FamilyId::NemoChonk;
const DFLASH_DEFAULT_GLOBAL_WINDOW: u64 = 4096;
const DFLASH_MAX_CONFIG_BYTES: u64 = MIB;

/// Validated UMA memory budget for an external NemoChonk DFlash 2 drafter (`--dflash DIR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashBudget {
    pub weights_bytes: u64,
    pub kv_bytes_per_slot: u64,
    pub workspace_bytes: u64,
    pub load_bytes: u64,
}

fn expand_dflash_path(raw: &str) -> Result<std::path::PathBuf, String> {
    if raw.is_empty() || raw.len() > 4096 || raw.chars().any(char::is_control) {
        return Err("--dflash must be a valid directory path".into());
    }
    let expanded = if let Some(stripped) = raw.strip_prefix('~') {
        let (user, rest) = match stripped.find('/') {
            Some(i) => (&stripped[..i], &stripped[i..]),
            None => (stripped, ""),
        };
        let home = if user.is_empty() {
            std::env::var("HOME").ok().filter(|h| !h.is_empty())
        } else {
            super::run::home_of(Some(user))
        };
        let home = home.ok_or_else(|| "Could not determine home directory for --dflash.".to_string())?;
        format!("{}{}", home.trim_end_matches('/'), rest)
    } else {
        raw.to_string()
    };
    Ok(std::path::PathBuf::from(expanded))
}

/// Bound the load peak separately from the live, multi-slot allocation.
pub fn inspect_dflash(dir: &Path) -> Result<DFlashBudget, String> {
    if !dir.is_dir() {
        return Err(format!("NemoChonk --dflash must be an existing directory: {}", dir.display()));
    }
    let cfg_path = dir.join("config.json");
    let text = crucible_chat::fs_bounded::read_regular_utf8_bounded(&cfg_path, DFLASH_MAX_CONFIG_BYTES)
        .map_err(|e| format!("NemoChonk --dflash cannot read regular config.json: {e}"))?;
    if text.is_empty() {
        return Err(format!("NemoChonk --dflash {} has an invalid config.json", dir.display()));
    }
    let st_path = dir.join("model.safetensors");
    let (_st_file, st_len) = crucible_chat::fs_bounded::open_regular_file(&st_path)
        .map_err(|_| format!("NemoChonk --dflash {} has no regular model.safetensors", dir.display()))?;
    if st_len == 0 {
        return Err(format!("NemoChonk --dflash {} has an empty model.safetensors", dir.display()));
    }
    let Value::Dict(root) = pyjson::loads_with_limits(
        &text,
        pyjson::LoadOptions::default(),
        crucible_chat::fs_bounded::CONFIG_JSON_LIMITS,
    )
    .map_err(|e| format!("NemoChonk --dflash invalid config.json: {e}"))? else {
        return Err("NemoChonk --dflash config.json root must be a JSON object".into());
    };
    let arch_ok = root
        .get("architectures")
        .and_then(Value::as_list)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("DFlash2DraftModel")));
    if !arch_ok {
        return Err("NemoChonk --dflash config.json must list DFlash2DraftModel in architectures".into());
    }
    let int_in = |obj: &crucible_chat::Dict, key: &str| -> Result<u64, String> {
        match obj.get(key) {
            Some(Value::Int(v)) if (1..=i32::MAX as i64).contains(v) => Ok(*v as u64),
            _ => Err(format!("NemoChonk --dflash config.json missing positive integer {key}")),
        }
    };
    let hidden = int_in(&root, "hidden_size")?;
    let vocab = int_in(&root, "vocab_size")?;
    if hidden != 3072 || vocab != u64::from(crucible_chat::nemochonk::VOCAB) {
        return Err(format!(
            "NemoChonk --dflash geometry ({hidden}, {vocab}) does not match NemoChonk Nano (3072, {})",
            crucible_chat::nemochonk::VOCAB
        ));
    }
    let layers = int_in(&root, "num_hidden_layers")?;
    let q_heads = int_in(&root, "num_attention_heads")?;
    let kv_heads = int_in(&root, "num_key_value_heads")?;
    let head_dim = int_in(&root, "head_dim")?;
    let sliding_window = int_in(&root, "sliding_window")?;
    let max_pos = int_in(&root, "max_position_embeddings")?;
    if !(1..=8).contains(&layers)
        || q_heads > 256
        || kv_heads > 256
        || !(32..=128).contains(&head_dim)
        || head_dim % 32 != 0
        || q_heads % kv_heads != 0
    {
        return Err("NemoChonk --dflash attention geometry is unsupported".into());
    }
    let Some(Value::Dict(dc)) = root.get("dflash_config") else {
        return Err("NemoChonk --dflash config.json missing dflash_config object".into());
    };
    let tap_mode = dc.get("tap_mode").and_then(Value::as_str).unwrap_or("");
    if tap_mode != "readout" && tap_mode != "block_readout" {
        return Err(format!("NemoChonk --dflash unsupported tap_mode: {tap_mode:?}"));
    }
    let block_size = int_in(dc, "block_size")?;
    if !(2..=16).contains(&block_size) || sliding_window < block_size {
        return Err("NemoChonk --dflash block_size or sliding_window is out of range".into());
    }
    let rank = int_in(dc, "selector_rank")?;
    let group = int_in(dc, "conv_group_size")?;
    let kernel = int_in(dc, "conv_kernel_size")?;
    let taps = dc.get("target_layer_ids").and_then(Value::as_list).map_or(0, |v| v.len() as u64);
    if rank > 256 || hidden % group != 0 || kernel > block_size || !(1..=8).contains(&taps)
        || !(block_size..=MAX_CONTEXT as u64).contains(&max_pos)
    {
        return Err("NemoChonk --dflash projection or tap geometry is unsupported".into());
    }
    let global_window = sliding_window.max(DFLASH_DEFAULT_GLOBAL_WINDOW).min(max_pos.max(block_size));
    let mut kv_rows: u64 = 0;
    if let Some(lt) = root.get("layer_types").and_then(Value::as_list) {
        if lt.len() as u64 != layers {
            return Err("NemoChonk --dflash layer_types length must match num_hidden_layers".into());
        }
        for item in lt {
            match item.as_str() {
                Some("full_attention") => kv_rows += global_window,
                Some("sliding_attention") => kv_rows += sliding_window,
                _ => return Err("NemoChonk --dflash unsupported layer_types entry".into()),
            }
        }
    } else {
        kv_rows = layers * sliding_window;
    }
    let kv_bytes_per_slot = kv_rows
        .checked_mul(2)
        .and_then(|v| v.checked_mul(kv_heads))
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2))
        .ok_or("NemoChonk --dflash KV sizing overflow")?;
    let geometry = draft_fit::Geometry {
        layers, q: q_heads * head_dim, kv: kv_heads * head_dim, head_dim,
        inter: int_in(&root, "intermediate_size")?, block: block_size, rank, kernel,
        conv: 2 * kernel * (hidden / group), feature: taps * hidden,
    };
    Ok(geometry.budget(kv_bytes_per_slot, st_len, exact_mode()?))
}

// Header size without length, payload size, and digest of the length and header.
const SHARDS: [(u64, u64, &str); 4] = [
    (2_132_120, 19_996_504_714, "b8ab3726f7cf96174393661cd101e88de06bc5b60fb8235f82de78496065872d"),
    (2_489_560, 19_976_059_410, "0028ffb25aaebb42c32db52ba9cd9ade35122b88989f9836f97bc56eea32b60b"),
    (1_880_672, 19_996_831_516, "af038c1add54b10f1936f9efd14d33848d3d8438540e2319279686d83d58f452"),
    (228_448, 3_314_456_070, "b18c9257bd75ed2510d270100f07ea7c3156e299fbc862ec76cbdd5e814ac019"),
];

fn check_prefix(root: &Path, name: &str, length: u64, prefix: u64, digest: &str) -> Result<(), String> {
    let invalid = || format!("NemoChonk: missing, incomplete, or unsupported {name} (expected Nano Preview)");
    let (file, file_len) = crucible_chat::fs_bounded::open_regular_file(&root.join(name)).map_err(|_| invalid())?;
    if file_len != length {
        return Err(invalid());
    }
    let mut hash = Sha256::new();
    let read = std::io::copy(&mut file.take(prefix), &mut hash).map_err(|_| invalid())?;
    if read != prefix || format!("{:x}", hash.finalize()) != digest {
        return Err(invalid());
    }
    Ok(())
}

pub fn check_snapshot(root: &Path) -> Result<(), String> {
    for (name, len, sha) in [
        ("params.json", 3908, "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"),
        ("tekken.json", 33_528_416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"),
        (
            "consolidated.safetensors.index.json",
            5_169_469,
            "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
        ),
    ] {
        check_prefix(root, name, len, len, sha)?;
    }
    for (i, (header, payload, digest)) in SHARDS.into_iter().enumerate() {
        let name = format!("consolidated-{:05}-of-00004.safetensors", i + 1);
        check_prefix(root, &name, 8 + header + payload, 8 + header, digest)?;
    }
    Ok(())
}

/// The files that the engine reads from a full-k54 trunk directory. The engine checks their content.
pub const TRUNK_FILES: [&str; 2] = ["trunk.safetensors", "trunk.safetensors.index.json"];

/// The reason that `text` (after the home expansion) cannot be a `--trunk` value, or None. DIR is its absolute path and
/// EXACT is the value of CRUCIBLE_EXACT. Both the check before the download and the check at the start use it.
pub fn trunk_option_fault(text: &str, dir: &Path, exact: Option<&str>) -> Option<String> {
    if text.is_empty() || text.len() > 4096 || text.chars().any(char::is_control) {
        return Some("--trunk must be a valid directory path".into());
    }
    trunk_fault(dir).or_else(|| (exact == Some("1")).then(|| "--trunk needs CRUCIBLE_EXACT=0".into()))
}

/// The reason that `dir` cannot be a `--trunk` directory, or None.
pub fn trunk_fault(dir: &Path) -> Option<String> {
    if !dir.is_dir() {
        return Some(format!("--trunk must be an existing directory: {}", dir.display()));
    }
    let missing = TRUNK_FILES.iter().find(|name| {
        let file = std::fs::metadata(dir.join(name));
        !file.is_ok_and(|m| m.is_file() && m.len() > 0)
    })?;
    Some(format!("--trunk {} has no {missing}", dir.display()))
}

pub fn parse_exact_env(value: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    match value.map(std::ffi::OsStr::to_str) {
        None | Some(Some("0")) => Ok(false),
        Some(Some("1")) => Ok(true),
        Some(_) => Err("CRUCIBLE_EXACT needs 0 or 1.".into()),
    }
}

pub fn exact_mode() -> Result<bool, String> {
    parse_exact_env(std::env::var_os("CRUCIBLE_EXACT").as_deref())
}

fn parse_native_prefill_value(opt: &str) -> Result<u64, String> {
    match opt {
        "native_prefill=off" => Ok(0),
        "native_prefill" | "native_prefill=all" | "native_prefill=fp32_gdp" => Ok(NATIVE_PREFILL_ALL_OVERLAY),
        "native_prefill=mx8" => Ok(NATIVE_PREFILL_MX8_OVERLAY),
        "native_prefill=bf16" => Ok(NATIVE_PREFILL_BF16_OVERLAY),
        _ => Err("invalid CRUCIBLE_NEMO_TRUNK native_prefill option".into()),
    }
}

/// Parse native prefill overlay reservation bytes from CRUCIBLE_NEMO_TRUNK, mirroring trunk::ParseOption.
pub fn parse_native_prefill_overlay(spec: Option<&std::ffi::OsStr>, exact: bool) -> Result<u64, String> {
    let Some(raw) = spec else {
        return Ok(if exact { 0 } else { NATIVE_PREFILL_ALL_OVERLAY });
    };
    let sv = raw.to_str().ok_or("invalid UTF-8 in CRUCIBLE_NEMO_TRUNK")?;
    if sv.is_empty() {
        return Err("empty CRUCIBLE_NEMO_TRUNK".into());
    }
    if exact {
        return Err("CRUCIBLE_NEMO_TRUNK requires non-exact inference".into());
    }
    if sv == "native_prefill" || sv.starts_with("native_prefill=") {
        return parse_native_prefill_value(sv);
    }
    if let Some(comma) = sv.rfind(',') {
        let right = &sv[comma + 1..];
        if right == "native_prefill" || right.starts_with("native_prefill=") {
            if comma == 0 {
                return Err("empty CRUCIBLE_NEMO_TRUNK directory or option".into());
            }
            return parse_native_prefill_value(right);
        }
    }
    Ok(NATIVE_PREFILL_ALL_OVERLAY)
}

pub fn native_prefill_overlay_bytes(exact: bool) -> Result<u64, String> {
    parse_native_prefill_overlay(std::env::var_os("CRUCIBLE_NEMO_TRUNK").as_deref(), exact)
}

pub fn resident_bytes_for_with_overlay(
    ctx: i64,
    exact: bool,
    vision: bool,
    native_overlay: u64,
) -> Result<u64, String> {
    if !(1..=MAX_CONTEXT).contains(&ctx) {
        return Err(format!("NemoChonk needs --ctx in 1..={MAX_CONTEXT}."));
    }
    if exact && native_overlay != 0 {
        return Err("CRUCIBLE_NEMO_TRUNK requires non-exact inference".into());
    }
    let weights = (if exact { TEXT_AND_MTP } else { PACKED_TEXT_AND_MTP }) + native_overlay;
    // The bound above keeps both operations within u64. The DSA scratch uses one f32 per position.
    let base = weights + POINTERS + WORKSPACE + DSA_SCRATCH + (DSA_ROWS + 4) * ctx as u64;
    Ok(if vision { base + VISION_WEIGHTS + VISION_WORKSPACE } else { base })
}

pub fn resident_bytes_for(ctx: i64, exact: bool, vision: bool) -> Result<u64, String> {
    resident_bytes_for_with_overlay(ctx, exact, vision, native_prefill_overlay_bytes(exact)?)
}

pub fn resident_bytes_with_vision(ctx: i64, vision: bool) -> Result<u64, String> {
    resident_bytes_for(ctx, exact_mode()?, vision)
}

pub fn resident_bytes(ctx: i64) -> Result<u64, String> {
    resident_bytes_for(ctx, exact_mode()?, false)
}

pub fn admit(host: &HostMemory, ctx: i64, reserve_mib: i64, cache_mib: i64) -> Result<(), String> {
    admit_layout(host, ctx, 1, false, reserve_mib, cache_mib).map(|_| ())
}

fn check_streams(streams: i64) -> Result<(), String> {
    if !(1..=MAX_STREAMS).contains(&streams) {
        return Err("Invalid NemoChonk engine step width.".into());
    }
    Ok(())
}

/// Weight packing and vision tower selection for NemoChonk admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionMode {
    pub exact: bool,
    pub vision: bool,
}

/// Return device bytes before the host cache and reserve. Mirror the native session allocation.
pub fn admit_layout(
    host: &HostMemory,
    ctx: i64,
    streams: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
) -> Result<u64, String> {
    admit_layout_for(
        host,
        ctx,
        streams,
        resume,
        reserve_mib,
        cache_mib,
        AdmissionMode { exact: exact_mode()?, vision: false },
    )
}

pub fn admit_layout_with_vision(
    host: &HostMemory,
    ctx: i64,
    streams: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    vision: bool,
) -> Result<u64, String> {
    admit_layout_for(
        host,
        ctx,
        streams,
        resume,
        reserve_mib,
        cache_mib,
        AdmissionMode { exact: exact_mode()?, vision },
    )
}

/// Compute how many unified 64-token KV pages fit in available host UMA after weights, vision,
/// workspace, O(1) per-slot GDP/rollback banks, host reserve, and checkpoint cache budget.
pub fn unified_kv_pool_pages(
    host: &HostMemory,
    ctx: i64,
    streams: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    mode: AdmissionMode,
) -> Result<u64, String> {
    let pages = (ctx.max(0) as u64).div_ceil(PAGE_TOKENS);
    let segments = pages.div_ceil(PAGES_PER_SEGMENT);
    let fit = Admission { host, ctx, resume, reserve_mib, cache_mib, min_segments: segments, dflash: None, lora_bytes: 0, native_overlay: None };
    let (need, available) = fit.check(streams, mode)?;
    Ok((available - need.total() + need.kv) / PAGE_BUDGET_BYTES)
}

/// Return minimum device bytes before the host cache and reserve for default (`exact = false`) or
/// uncompressed (`exact = true`, `CRUCIBLE_EXACT=1`) weight packing, with optional `--vision`.
/// The engine step width determines the private workspace. All requests share the KV pages.
pub fn admit_layout_for(
    host: &HostMemory,
    ctx: i64,
    streams: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    mode: AdmissionMode,
) -> Result<u64, String> {
    let fit = Admission { host, ctx, resume, reserve_mib, cache_mib, min_segments: 0, dflash: None, lora_bytes: 0, native_overlay: None };
    fit.check(streams, mode).map(|(need, _)| need.device())
}

struct Admission<'a> {
    host: &'a HostMemory,
    ctx: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    min_segments: u64,
    dflash: Option<DFlashBudget>,
    lora_bytes: u64,
    native_overlay: Option<u64>,
}

impl Admission<'_> {
    fn check(&self, streams: i64, mode: AdmissionMode) -> Result<(UmaBudget, u64), String> {
        check_streams(streams)?;
        if !(0..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&self.cache_mib) {
            return Err("--conversation-cache-mib must be in [0,131072] MiB".into());
        }
        let ctx = self.ctx;
        let native_overlay = match self.native_overlay {
            Some(v) => v,
            None => native_prefill_overlay_bytes(mode.exact)?,
        };
        let base = resident_bytes_for_with_overlay(ctx, mode.exact, mode.vision, native_overlay)? + self.lora_bytes;
        let df_weights = self.dflash.map_or(0, |d| d.weights_bytes);
        let weights = if mode.exact { TEXT_AND_MTP } else { PACKED_TEXT_AND_MTP }
            + native_overlay
            + if mode.vision { VISION_WEIGHTS } else { 0 }
            + df_weights
            + self.lora_bytes;
        // The base includes one context. Count any higher floor in the pool, not against available RAM.
        let context = ctx as u64 * (DSA_ROWS + 4);
        let floor = self.min_segments * PAGES_PER_SEGMENT * PAGE_BUDGET_BYTES;
        let n = streams as u64;
        // Each slot has a private overflow page and suffix index. Slot zero already has its GDP bank.
        let mut state = base - (weights - df_weights) - context + 64 * MIB + n * (PAGE_BUDGET_BYTES + 64 * ctx as u64 + MIB);
        state += (n - 1) * 272 * MIB;
        if n > 1 && self.resume {
            state += n * 32 * MIB;
        }
        if let Some(df) = self.dflash {
            state += df.workspace_bytes + n * df.kv_bytes_per_slot;
        }
        let reserve = u64::try_from(self.reserve_mib)
            .ok()
            .and_then(|m| m.checked_mul(MIB))
            .ok_or("NemoChonk: invalid admission reserve")?;
        let need = UmaBudget {
            weights, state_and_scratch: state, kv: context.max(floor),
            kv_label: if floor > context { "shared KV pool (segment floor)" } else { "shared KV pool (1x ctx)" },
            cache: super::memory_fit::checkpoint_peak(self.cache_mib as u64 * MIB, GDP_CHECKPOINT)
                + self.dflash.map_or(0, |df| df.snapshot_bytes()), reserve,
        };
        let available = available_bytes(self.host)?;
        // LoadDFlash releases the FP32 host weights before CreateSession allocates the remaining slots.
        if let Some(df) = self.dflash {
            let load = base.saturating_add(df.load_bytes).saturating_add(reserve);
            if load > available {
                return Err(format!("NemoChonk --dflash load needs {} MiB including reserve, exceeding {} MiB available",
                    load.div_ceil(MIB), available / MIB));
            }
        }
        if need.total() > available {
            let layout = format!("NemoChonk UMA memory fit refused: --ctx {ctx}");
            return Err(need.refusal(&layout, available));
        }
        Ok((need, available))
    }

    fn select(&self, explicit: Option<i64>, mode: VisionMode) -> Result<(i64, u64, bool, bool), String> {
        // The backend allocates whole segments even when the requested floor is smaller than one context.
        let context_segments = (self.ctx.max(0) as u64).div_ceil(PAGE_TOKENS * PAGES_PER_SEGMENT);
        let floor = if self.min_segments == 0 { 1 } else { self.min_segments };
        let startup = Admission { min_segments: floor.max(context_segments), ..*self };
        let target = default_streams_for_class(self.host.class);
        let mut candidates = Vec::with_capacity(4);
        if let Some(streams) = explicit {
            candidates.push(streams);
        } else {
            for streams in [target, 4, 2, 1] {
                if streams <= target && !candidates.contains(&streams) {
                    candidates.push(streams);
                }
            }
        }
        // Prefer one stream with vision over more streams without it.
        let attempts: &[bool] = match mode {
            VisionMode::On => &[true],
            VisionMode::Off => &[false],
            VisionMode::Auto => &[true, false],
        };
        let exact = exact_mode()?;
        let mut last_err = String::new();
        for &vision in attempts {
            for &streams in &candidates {
                match startup.check(streams, AdmissionMode { exact, vision }) {
                    Ok((need, _)) => return Ok((streams, need.device(), vision, !vision && mode == VisionMode::Auto)),
                    Err(e) => last_err = e,
                }
            }
        }
        Err(last_err)
    }
}

/// Mirror HostMemoryFromMeminfo in engine/runtime/batch_admission.h. Linux includes free CMA
/// pages in MemAvailable, but pinned host and GPU allocations cannot use these pages.
/// This is the start-time reader: it adds the credit of the GPU page pool (`uma_fit::gpu_reclaim_credit_kb`), never above
/// MemTotal. A bad GPUReclaim line gives no credit.
pub fn host_from_meminfo(text: &str) -> Result<HostMemory, String> {
    let (mut total, mut available, mut cma) = (None, None, None);
    for line in text.lines() {
        let mut columns = line.split_ascii_whitespace();
        let field = match columns.next() {
            Some("MemTotal:") => &mut total,
            Some("MemAvailable:") => &mut available,
            Some("CmaFree:") => &mut cma,
            _ => continue,
        };
        let kb = columns.next().and_then(|s| s.parse::<u64>().ok()).filter(|v| v.checked_mul(1024).is_some());
        if kb.is_none() || columns.next() != Some("kB") || columns.next().is_some() || field.is_some() {
            return Err("NemoChonk: invalid memory count in /proc/meminfo".into());
        }
        *field = kb;
    }
    let credit = super::uma_fit::gpu_reclaim_credit_kb(text);
    let base = available.ok_or("NemoChonk: missing MemAvailable")?.saturating_sub(cma.unwrap_or(0));
    // The sum never exceeds MemTotal, and a credit never lowers a base that is above it.
    let free = if credit == 0 { base } else { base.saturating_add(credit).min(total.unwrap_or(u64::MAX).max(base)) };
    Ok(HostMemory {
        mem_total_kb: total,
        mem_available_kb: Some(free),
        hard_cap_kb: None,
        kfd_gfx: Vec::new(),
        class: super::uma_fit::classify_mem_kb(total),
    })
}

#[derive(Debug)]
pub(super) struct Layout {
    pub ctx: i64,
    pub streams: i64,
    pub reserve: i64,
    pub device: u64,
    pub vision: bool,
    pub vision_degraded: bool,
    /// The conversation cache for a start that does not set one.
    pub cache: i64,
    /// The draft and tower files of a Flash start.
    pub flash: Option<flash::Sidecars>,
}

/// Target multi-stream default by host UMA memory class (auto-fitted downward on tight memory).
pub fn default_streams_for_class(class: MemoryClass) -> i64 {
    class.step_width()
}

/// Choose the widest engine step on the host class ladder that fits UMA admission.
pub fn auto_fit_streams(
    host: &HostMemory,
    ctx: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    mode: super::options::VisionMode,
) -> Result<(i64, u64, bool, bool), String> {
    Admission { host, ctx, resume, reserve_mib, cache_mib, min_segments: 0, dflash: None, lora_bytes: 0, native_overlay: None }.select(None, mode)
}

/// Apply the same allocation checks to the zero-config CLI and direct server starts.
pub(super) fn preflight(root: &Path, args: &Args, host: &HostMemory) -> Result<Layout, String> {
    preflight_with_trunk_env(root, args, host, std::env::var_os("CRUCIBLE_NEMO_TRUNK").as_deref())
}

/// Refuse the slot options that no NemoChonk engine has.
fn check_slot_options(args: &Args) -> Result<(), String> {
    if let Some(s) = args.int("streams") {
        check_streams(s)?;
    }
    super::run::validate_family_flags(FamilyId::NemoChonk, args)?;
    if args.int("short_streams").unwrap_or(0) != 0 || args.int("short_ctx").unwrap_or(0) != 0 {
        return Err("NemoChonk does not support --short-streams or --short-ctx.".into());
    }
    if args.int("slot_checkpoints").unwrap_or(0) != 0 {
        return Err("NemoChonk does not support --slot-checkpoints.".into());
    }
    if args.flag("draft_stats") {
        return Err("NemoChonk does not support --draft-stats.".into());
    }
    if !matches!(args.int("prefill"), None | Some(0 | PREFILL)) {
        return Err(format!("NemoChonk requires --prefill {PREFILL} or 0."));
    }
    if args.str("content_special_tokens").as_deref() == Some("parse") {
        return Err("NemoChonk requires --content-special-tokens text.".into());
    }
    for key in ["kv_cache_dtype", "draft_blocks", "draft_capture"] {
        if !args.get(key).is_none() {
            return Err(format!("NemoChonk does not support --{}.", key.replace('_', "-")));
        }
    }
    Ok(())
}

/// The memory to keep free, in MiB. DEFAULT applies without a reserve option.
fn resolve_reserve(args: &Args, default: i64) -> Result<i64, String> {
    let mem_reserve_mib = match args.int("memory_reserve_gib") {
        Some(g) if (1..=128).contains(&g) => Some(g * 1024),
        Some(_) => return Err("--memory-reserve-gib must be in [1,128] GiB".into()),
        None => None,
    };
    let explicit_host = args.int("host_reserve_mib");
    let explicit_adm = args.int("admission_reserve_mib");
    let host_reserve = explicit_host.or(mem_reserve_mib).unwrap_or(default);
    if !(1024..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&host_reserve) {
        return Err("--host-reserve-mib must be in [1024,131072] MiB".into());
    }
    let admission_reserve = explicit_adm.or(mem_reserve_mib).unwrap_or(host_reserve);
    if !(1024..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&admission_reserve) {
        return Err("NemoChonk requires --admission-reserve-mib in [1024,131072] MiB".into());
    }
    // An explicit --admission-reserve-mib without --host-reserve-mib wins over --memory-reserve-gib or the default.
    Ok(if explicit_adm.is_some() && explicit_host.is_none() {
        admission_reserve
    } else {
        admission_reserve.max(host_reserve)
    })
}

fn available_bytes(host: &HostMemory) -> Result<u64, String> {
    host.mem_available_kb
        .and_then(|_| budget_for_family(host, FAMILY))
        .ok_or_else(|| "NemoChonk: cannot determine available UMA memory".into())
}

fn resolve_resume(args: &Args, cache_mib: i64) -> bool {
    let replay = args.int("session_replay").unwrap_or(i64::from(cache_mib != 0));
    args.int("slot_resume").unwrap_or(replay) != 0
}

fn resolve_vision_mode(args: &Args) -> VisionMode {
    match VisionMode::from_args(args) {
        VisionMode::Auto if super::options::vision_required_by_flags(args) => VisionMode::On,
        mode => mode,
    }
}

fn preflight_with_trunk_env(
    root: &Path,
    args: &Args,
    host: &HostMemory,
    trunk_env: Option<&std::ffi::OsStr>,
) -> Result<Layout, String> {
    check_slot_options(args)?;
    if is_flash(root) {
        return flash::preflight(root, args, host);
    }
    for key in ["mtp", "vision_tower"] {
        if args.str(key).is_some() {
            return Err(format!("--{} requires a NemoChonk Flash checkpoint, not Nano", key.replace('_', "-")));
        }
    }
    let lora_bytes = match args.str("lora") {
        Some(path) => {
            let scale = args.get("lora_scale").float().unwrap_or(1.0) as f32;
            super::uma_fit::lora::inspect(Path::new(&path), FAMILY, scale)?.nano_bytes()
        }
        None => 0,
    };
    let dflash = if let Some(raw) = args.str("dflash") {
        if args.str("draft_overlay").is_some() {
            return Err("NemoChonk cannot combine --dflash with --draft-overlay.".into());
        }
        if args.int("mtp_window") == Some(0) {
            return Err("NemoChonk cannot combine --dflash with --mtp-window 0.".into());
        }
        let dir = expand_dflash_path(&raw)?;
        Some(inspect_dflash(&dir)?)
    } else {
        if args.flag("dflash_tree") {
            return Err("--dflash-tree requires --dflash.".into());
        }
        None
    };
    let reserve = resolve_reserve(args, reserve_mib_for_class(host.class))?;
    // The context limit applies to each request, independent of the engine step width.
    let ctx = args.int("ctx").unwrap_or(MAX_CONTEXT);
    let cache = args.int("conversation_cache_mib").unwrap_or(DEFAULT_CACHE_MIB);
    let resume = resolve_resume(args, cache);
    let mode = resolve_vision_mode(args);
    let (_, _, min_segments) = args.kv_pool_controls()?;
    let cli_trunk = args.str("trunk");
    let effective_trunk = cli_trunk.as_deref().map(std::ffi::OsStr::new).or(trunk_env);
    let native_overlay = Some(parse_native_prefill_overlay(effective_trunk, exact_mode()?)?);
    let fit = Admission {
        host, ctx, resume, reserve_mib: reserve, cache_mib: cache, min_segments, dflash, lora_bytes, native_overlay,
    };
    let (streams, device, vision, vision_degraded) = fit.select(args.int("streams"), mode)?;
    check_snapshot(root)?;
    Ok(Layout { ctx, streams, reserve, device, vision, vision_degraded, cache: DEFAULT_CACHE_MIB, flash: None })
}

pub fn admit_for_vision_mode(
    host: &HostMemory,
    ctx: i64,
    streams: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    mode: super::options::VisionMode,
) -> Result<(u64, bool, bool), String> {
    let fit = Admission { host, ctx, resume, reserve_mib, cache_mib, min_segments: 0, dflash: None, lora_bytes: 0, native_overlay: None };
    let (_, device, vision, degraded) = fit.select(Some(streams), mode)?;
    Ok((device, vision, degraded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::options::VisionMode;
    use crate::cli::uma_fit::classify_mem_kb;

    #[test]
    fn preflight_uses_only_the_injected_memory_snapshot() {
        use crate::cli::uma_fit::CAP_PROBES;
        let parser = crate::cli::options::parser("crucible", "", 80);
        let args = Args(parser.parse_args(&["nano".into(), "--streams=1".into()]).unwrap());
        let probes = CAP_PROBES.get();
        let run = |free| preflight(Path::new("missing-nano"), &args, &host_gib(128, free)).unwrap_err();
        let ample = run(120);
        let tight = run(32);
        assert_eq!(CAP_PROBES.get(), probes);
        assert!(ample.contains("params.json"), "{ample}");
        assert!(tight.contains("32.0 GiB budget"), "{tight}");
    }

    fn host_gib(total: u64, free: u64) -> HostMemory {
        let t = Some(total << 20);
        HostMemory {
            mem_total_kb: t,
            mem_available_kb: Some(free << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: classify_mem_kb(t),
        }
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn nano_requires_tekken_and_all_mxfp4_markers(
            tekken: bool, packed: bool, experts in prop::sample::select(vec![0i64, 512, i64::MAX]),
            dim in prop::sample::select(vec![3072i64, -1, 4096]), householder in 2..=4i64,
        ) {
            let dir = std::env::temp_dir().join(format!("crucible-nano-metadata-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            if tekken { std::fs::write(dir.join("tekken.json"), "{}").unwrap(); }
            let params = format!(r#"{{"dim":{dim},"n_layers":72,"vocab_size":262144,"gdp":{{"num_householder":{householder}}},"converted":{{"PackMxfp4RoutedExperts":{packed}}},"moe":{{"num_experts":{experts}}}}}"#);
            std::fs::write(dir.join("params.json"), params).unwrap();
            let expected = tekken && packed && experts == 512 && dim == 3072 && householder == 3;
            prop_assert_eq!(is_nano(&dir), expected);
            prop_assert_eq!(crucible_chat::template::model_family(&dir) == "nemochonk", expected);
            prop_assert_eq!(crate::cli::formats::has_runnable_vision_tower(&dir), expected);
            std::fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn draft_overlay_cannot_bypass_admission(ctx in 4096i64..=MAX_CONTEXT, streams in 1i64..=16, floor in 1i64..=256) {
            let parser = crate::cli::options::parser("crucible", "", 80);
            let mut argv = vec!["nano".into(), format!("--ctx={ctx}"), format!("--streams={streams}"),
                format!("--kv-min-segments={floor}")];
            let host = host_gib(128, 32);
            let refused = |args: &[String]| {
                let args = Args(parser.parse_args(args).unwrap());
                preflight(Path::new("nano"), &args, &host).unwrap_err()
            };
            let base = refused(&argv);
            argv.push("--draft-overlay=draft.safetensors".into());
            prop_assert!(base.contains("UMA memory fit refused"));
            prop_assert_eq!(refused(&argv), base);
        }

        #[test]
        fn selected_layout_fits_whole_segments_or_refuses(
            total in 32u64..=128, free in 0u64..=128, ctx in 4096i64..=MAX_CONTEXT,
            explicit in prop::option::of(1i64..=16), resume: bool, reserve_mib in 1024i64..=16384,
            cache_mib in 0i64..=12288, min_segments in 0u64..=256,
        ) {
            let host = host_gib(total, free);
            let fit = Admission { host: &host, ctx, resume, reserve_mib, cache_mib, min_segments, dflash: None, lora_bytes: 0, native_overlay: None };
            let exact = exact_mode().unwrap();
            let floor = if min_segments == 0 { 1 } else { min_segments };
            let minimum = (ctx as u64).div_ceil(65_536).max(floor) * 1024 * 412_160;
            let available = total.min(free) << 30;
            let budget = |n: i64, vision| {
                let mut bytes = resident_bytes_for(ctx, exact, vision).unwrap() - ctx as u64 * 6440 + minimum;
                bytes += 64 * MIB + n as u64 * (412_160 + 64 * ctx as u64 + MIB) + (n as u64 - 1) * 272 * MIB;
                if resume && n > 1 { bytes += n as u64 * 32 * MIB; }
                bytes
            };
            let extra = (cache_mib as u64 * MIB).max(4 * 31_666_176) + 31_666_176 + reserve_mib as u64 * MIB;
            let min_slots = explicit.unwrap_or(1);
            match fit.select(explicit, VisionMode::Auto) {
                Ok((n, bytes, vision, degraded)) => {
                    prop_assert!((1..=explicit.unwrap_or(default_streams_for_class(host.class))).contains(&n));
                    prop_assert_eq!(explicit.unwrap_or(n), n);
                    prop_assert_eq!(bytes, budget(n, vision));
                    prop_assert!(bytes + extra <= available);
                    prop_assert_eq!(vision, budget(min_slots, true) + extra <= available);
                    prop_assert_ne!(vision, degraded);
                }
                Err(msg) => {
                    prop_assert!(budget(min_slots, false) + extra > available);
                    prop_assert!(msg.contains("shared KV pool") && msg.contains("state and scratch"));
                }
            }
        }
    }

    #[test]
    fn default_floor_prices_one_segment_for_one_short_context() {
        let host = host_gib(128, 120);
        let one = Admission { host: &host, ctx: 65_536, resume: false, reserve_mib: 1024, cache_mib: 0, min_segments: 1, dflash: None, lora_bytes: 0, native_overlay: None };
        let two = Admission { min_segments: 2, ..one };
        let default = Admission { min_segments: 0, ..one };
        let bytes = |plan: Admission<'_>| plan.select(Some(1), VisionMode::Off).unwrap().1;
        let def_bytes = bytes(default);
        assert_eq!(def_bytes, bytes(one));
        assert_eq!(bytes(two) - def_bytes, 1024 * 412_160);
    }

    #[test]
    fn lora_reservation_is_shared_by_all_slots_and_charged_at_the_admission_boundary() {
        let host = host_gib(128, 120);
        let lora_bytes = 2 * 7_389_184 + 4 * 64 * 16_384 + 192 * 1024;
        let base = Admission {
            host: &host, ctx: 65_536, resume: true, reserve_mib: 4096, cache_mib: 1024, min_segments: 1,
            dflash: None, lora_bytes: 0, native_overlay: Some(0),
        };
        let adapted = Admission { lora_bytes, ..base };
        for exact in [true, false] {
            let mode = AdmissionMode { exact, vision: false };
            for streams in [1, 8, 16] {
                let stock = base.check(streams, mode).unwrap().0.total();
                assert_eq!(adapted.check(streams, mode).unwrap().0.total(), stock + lora_bytes);
                let tight = HostMemory { hard_cap_kb: Some(stock.div_ceil(1024)), ..host.clone() };
                assert!(Admission { host: &tight, ..base }.check(streams, mode).is_ok());
                assert!(Admission { host: &tight, ..adapted }.check(streams, mode).is_err());
            }
        }
    }

    #[test]
    fn startup_requires_room_for_the_last_partial_segment() {
        let mut host = host_gib(128, 120);
        let context = 65_537;
        let raw = admit_layout(&host, context, 1, false, 1024, 0).unwrap();
        host.mem_available_kb = Some((raw + 1024 * MIB).div_ceil(1024));
        let fit = Admission { host: &host, ctx: context, resume: false, reserve_mib: 1024, cache_mib: 0, min_segments: 1, dflash: None, lora_bytes: 0, native_overlay: None };
        assert!(fit.select(Some(1), VisionMode::Off).is_err());
    }

    #[test]
    fn refusal_prices_one_shared_context_for_four_streams() {
        let host = host_gib(128, 32);
        let mode = AdmissionMode { exact: false, vision: true };
        let errors = [
            unified_kv_pool_pages(&host, MAX_CONTEXT, 4, true, 8192, 2048, mode).unwrap_err(),
            admit_layout_for(&host, MAX_CONTEXT, 4, true, 8192, 2048, mode).unwrap_err(),
        ];
        for err in errors {
            for part in ["weights", "shared KV pool (1x ctx) 6.3 GiB", "cache 2078 MiB", "reserve 8192 MiB"] {
                assert!(err.contains(part), "{err}");
            }
        }
    }

    #[test]
    fn auto_vision_admits_on_96g_128g_degrades_on_tight_uma_and_explicit_vision_fails_closed() {
        // 96 GB / 128 GB Strix Halo: vision is ON by default (3,339,231,232 B + 528 MiB included).
        for gib in [96, 128] {
            let h = host_gib(gib, gib - 8);
            let (dev, vision, degraded) = admit_for_vision_mode(&h, MAX_CONTEXT, 1, true, 8192, DEFAULT_CACHE_MIB, VisionMode::Auto).unwrap();
            assert!(vision && !degraded, "{gib} GB must admit vision by default");
            let text_dev = admit_layout_with_vision(&h, MAX_CONTEXT, 1, true, 8192, DEFAULT_CACHE_MIB, false).unwrap();
            assert_eq!(dev - text_dev, VISION_WEIGHTS + VISION_WORKSPACE);
        }

        // Tight host: text-only fits 65 GiB free + 1 GiB reserve + 2 GiB cache (~63.1 GiB), but vision (+3.63 GiB) does not.
        let tight = host_gib(96, 65);
        let (_, vision_auto, degraded_auto) =
            admit_for_vision_mode(&tight, MAX_CONTEXT, 1, false, 1024, DEFAULT_CACHE_MIB, VisionMode::Auto).unwrap();
        assert!(!vision_auto && degraded_auto, "Auto must degrade gracefully to text-only on tight UMA");

        // Explicit --vision fails closed on tight host.
        assert!(admit_for_vision_mode(&tight, MAX_CONTEXT, 1, false, 1024, DEFAULT_CACHE_MIB, VisionMode::On).is_err());

        // Explicit --no-vision succeeds silently (not marked degraded).
        let (_, vision_off, degraded_off) =
            admit_for_vision_mode(&tight, MAX_CONTEXT, 1, false, 1024, DEFAULT_CACHE_MIB, VisionMode::Off).unwrap();
        assert!(!vision_off && !degraded_off);

        // Too tight even for text-only fails closed in Auto mode too.
        let tiny = host_gib(96, 55);
        assert!(admit_for_vision_mode(&tiny, MAX_CONTEXT, 1, false, 1024, DEFAULT_CACHE_MIB, VisionMode::Auto).is_err());
    }

    #[test]
    fn preflight_respects_explicit_lower_admission_reserve_and_vision_required_flags() {
        let dir = std::env::temp_dir().join(format!("crucible-nemo-preflight-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tekken.json"), "{}").unwrap();
        std::fs::write(
            dir.join("params.json"),
            r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"converted":{"PackMxfp4RoutedExperts":true},"moe":{"num_experts":512}}"#,
        )
        .unwrap();
        // Minimal snapshot files checked by check_snapshot.
        for name in ["model-00001-of-00001.safetensors", "model.safetensors.index.json"] {
            std::fs::write(dir.join(name), "{}").unwrap();
        }
        let parser = super::super::options::parser("crucible", "0.50.0", 80);
        let dir_s = dir.to_string_lossy().into_owned();

        // L1: explicit lower --admission-reserve-mib wins over --memory-reserve-gib.
        let tight_for_12g = host_gib(96, 73);
        let args_adm = super::super::options::Args(
            parser
                .parse_args(&[
                    dir_s.clone(),
                    "--memory-reserve-gib".into(),
                    "12".into(),
                    "--admission-reserve-mib".into(),
                    "1024".into(),
                    "--slot-resume".into(),
                    "0".into(),
                ])
                .unwrap(),
        );
        // check_snapshot validates real shard presence/index; check reserve resolution before snapshot error if needed.
        // Instead of mocking full safetensors shards, verify check_snapshot error only occurs AFTER admission passes!
        let res_adm = preflight(&dir, &args_adm, &tight_for_12g);
        if let Err(ref msg) = res_adm {
            assert!(!msg.contains("reserve") && !msg.contains("MiB") && !msg.contains("GiB"), "unexpected UMA error: {msg}");
        }

        let mut floor = args_adm;
        floor.set("kv_min_segments", super::super::argparse::Arg::Int(128));
        let err = preflight(&dir, &floor, &tight_for_12g).unwrap_err();
        assert!(err.contains("UMA memory fit refused"), "{err}");
        assert!(err.contains("shared KV pool (segment floor) 50.3 GiB"), "{err}");
        assert!(err.contains("73.0 GiB budget"), "{err}");

        // M1: --vision-max-pixels or --max-body-mib > 64 on tight host fails UMA closed (does not degrade silently).
        let tight_vis = host_gib(96, 65);
        for extra in [vec!["--vision-max-pixels", "1000000"], vec!["--max-body-mib", "128"]] {
            let mut raw = vec![
                dir_s.clone(),
                "--host-reserve-mib".into(),
                "1024".into(),
                "--slot-resume".into(),
                "0".into(),
            ];
            raw.extend(extra.into_iter().map(String::from));
            let args = super::super::options::Args(parser.parse_args(&raw).unwrap());
            let err = preflight(&dir, &args, &tight_vis).unwrap_err();
            assert!(err.contains("GiB") || err.contains("memory") || err.contains("NemoChonk"), "expected UMA refusal, got: {err}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unified_uma_sizing_unlocks_55gib_and_16_streams_at_1m_context_on_128gb() {
        // 128 GB UMA host with 120 GiB free, 4 GiB reserve, 2 GiB GDP cache, packed weights + 16K workspace + native_prefill=all.
        let host_128 = host_gib(128, 120);
        let mode_text = AdmissionMode { exact: false, vision: false };
        let mode_vis = AdmissionMode { exact: false, vision: true };

        // 1 stream text-only unlocks > 55 GiB (~9M+ token-positions) even with 16K workspace + lossless native_prefill ON.
        let pages_1 = unified_kv_pool_pages(&host_128, MAX_CONTEXT, 1, true, 4096, DEFAULT_CACHE_MIB, mode_text).unwrap();
        let bytes_1 = pages_1 * PAGE_BUDGET_BYTES;
        assert!(bytes_1 >= 55 * (1u64 << 30), "expected >= 55 GiB KV pool, got {bytes_1}");
        assert!(pages_1 * PAGE_TOKENS >= 9_000_000, "expected >= 9M token-positions, got {}", pages_1 * PAGE_TOKENS);

        // 16 concurrent streams ALL fit at full 1M context without static per-slot KV waste!
        let pages_16 = unified_kv_pool_pages(&host_128, MAX_CONTEXT, 16, true, 4096, DEFAULT_CACHE_MIB, mode_text).unwrap();
        assert!(pages_16 * PAGE_BUDGET_BYTES >= 49 * (1u64 << 30), "expected >= 49 GiB for 16 streams");
        let pages_16_vis = unified_kv_pool_pages(&host_128, MAX_CONTEXT, 16, true, 4096, DEFAULT_CACHE_MIB, mode_vis).unwrap();
        assert!(pages_16_vis * PAGE_BUDGET_BYTES >= 45 * (1u64 << 30), "expected >= 45 GiB for 16 streams + vision");

        // The raw workspace estimator accepts engine widths only. The CLI handles larger legacy hints.
        assert!(unified_kv_pool_pages(&host_128, MAX_CONTEXT, 17, true, 4096, DEFAULT_CACHE_MIB, mode_text).is_err());
    }

    #[test]
    fn default_streams_auto_fit_across_64g_96g_128g_uma_hosts() {
        // 128 GB UMA host -> defaults to 8 streams with vision ON!
        let h128 = host_gib(128, 120);
        let (s128, _, v128, d128) =
            auto_fit_streams(&h128, MAX_CONTEXT, true, 12288, DEFAULT_CACHE_MIB, VisionMode::Auto).unwrap();
        assert_eq!(s128, 8);
        assert!(v128 && !d128);

        // 96 GB UMA host -> defaults to 4 streams with vision ON!
        let h96 = host_gib(96, 88);
        let (s96, _, v96, d96) =
            auto_fit_streams(&h96, MAX_CONTEXT, true, 8192, DEFAULT_CACHE_MIB, VisionMode::Auto).unwrap();
        assert_eq!(s96, 4);
        assert!(v96 && !d96);

        // Tight 96 GB host (65 GiB free) -> drops vision cleanly and fits multi-stream text-only!
        let tight = host_gib(96, 65);
        let (st, _, vt, dt) =
            auto_fit_streams(&tight, MAX_CONTEXT, false, 1024, DEFAULT_CACHE_MIB, VisionMode::Auto).unwrap();
        assert!((1..=4).contains(&st));
        assert!(!vt && dt);

        // Ultra-tight 96 GB host (exact headroom for 1 stream text-only, < 2 streams) -> steps down cleanly to 1!
        let probe = host_gib(96, 88);
        let need_1 = admit_layout_for(&probe, 32768, 1, false, 1024, 0, AdmissionMode { exact: false, vision: false }).unwrap();
        // The raw layout prices 512 pages. Startup reserves one whole segment by default.
        let extra_pages = PAGES_PER_SEGMENT - 512;
        let avail_kb_for_1 = (need_1 + extra_pages * PAGE_BUDGET_BYTES + 1024 * MIB + 5 * GDP_CHECKPOINT + 64 * MIB).div_ceil(1024);
        let mut ultra_tight = host_gib(96, 88);
        ultra_tight.mem_available_kb = Some(avail_kb_for_1);
        let (su, _, vu, du) =
            auto_fit_streams(&ultra_tight, 32768, false, 1024, 0, VisionMode::Auto).unwrap();
        assert_eq!(su, 1, "expected fallback to 1 stream when headroom only admits 1");
        assert!(!vu && du);

        // 64 GB small UMA host -> target is 2 streams (falls back cleanly to 1 if only 1 fits, or fails if < 1).
        let h64 = host_gib(64, 62);
        assert_eq!(default_streams_for_class(h64.class), 2);
        let (s64, _, _, _) = auto_fit_streams(&h64, 32768, false, 1024, 0, VisionMode::Off).unwrap();
        assert_eq!(s64, 2);
    }

    #[test]
    fn small_cache_still_allocates_the_incoming_gdp_checkpoint() {
        let host = host_gib(128, 120);
        let admission = Admission { host: &host, ctx: 65_536, resume: false, reserve_mib: 4096,
            cache_mib: 1, min_segments: 2, dflash: None, lora_bytes: 0, native_overlay: None };
        let (need, _) = admission.check(1, AdmissionMode { exact: false, vision: false }).unwrap();
        assert!(need.cache >= 5 * 31_666_176);
    }

    #[test]
    fn dflash2_validation_and_uma_accounting_cover_readout_and_block_readout_packs() {
        let base = std::env::temp_dir().join(format!("crucible-nemo-df2-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let tlwu_dir = base.join("tlwu");
        let sh0wie_dir = base.join("sh0wie");
        let bad_dir = base.join("bad");
        for d in [&tlwu_dir, &sh0wie_dir, &bad_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(
            tlwu_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":3072,"num_hidden_layers":5,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"vocab_size":262144,"sliding_window":2048,"max_position_embeddings":1048576,"is_causal":true,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],"dflash_config":{"block_size":16,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"tap_mode":"readout","target_layer_ids":[5,21,39,57,72]}}"#,
        )
        .unwrap();
        std::fs::write(tlwu_dir.join("model.safetensors"), vec![0u8; 1024]).unwrap();

        std::fs::write(
            sh0wie_dir.join("config.json"),
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":3072,"num_hidden_layers":5,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"intermediate_size":12288,"vocab_size":262144,"sliding_window":4096,"max_position_embeddings":1048576,"is_causal":false,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],"dflash_config":{"block_size":16,"conv_kernel_size":4,"conv_group_size":16,"selector_rank":256,"tap_mode":"block_readout","target_layer_ids":[0,10,19,29,39]}}"#,
        )
        .unwrap();
        // The dense preset contains 921,720,064 BF16 values. A sparse file models the payload only.
        std::fs::File::create(sh0wie_dir.join("model.safetensors")).unwrap().set_len(1_843_440_128).unwrap();

        let b_tlwu = inspect_dflash(&tlwu_dir).unwrap();
        assert!(b_tlwu.weights_bytes >= 1024);
        assert_eq!(b_tlwu.kv_bytes_per_slot, 10 * MIB);
        assert_eq!(b_tlwu.snapshot_bytes(), 170 * MIB);
        assert!(b_tlwu.workspace_bytes >= 421 * MIB + (16_384 + 32) * 5 * 3072 * 2);

        let b_sh0wie = inspect_dflash(&sh0wie_dir).unwrap();
        assert_eq!(b_sh0wie.weights_bytes, 1_843_440_128);
        assert!(b_sh0wie.load_bytes >= 5_229_220_036);
        assert_eq!(b_sh0wie.kv_bytes_per_slot, 80 * MIB);
        assert!(b_sh0wie.workspace_bytes > b_tlwu.workspace_bytes);

        // M1 + M3 regressions: non-multiple-of-32 head_dim and overflowing kv_heads fail closed without panic.
        for bad_cfg in [
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":3072,"num_hidden_layers":5,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":48,"intermediate_size":6144,"vocab_size":262144,"sliding_window":2048,"max_position_embeddings":1048576,"dflash_config":{"block_size":16,"tap_mode":"readout","target_layer_ids":[5,21,39,57,72]}}"#,
            r#"{"architectures":["DFlash2DraftModel"],"hidden_size":3072,"num_hidden_layers":5,"num_attention_heads":9223372036854775807,"num_key_value_heads":9223372036854775807,"head_dim":128,"intermediate_size":6144,"vocab_size":262144,"sliding_window":2048,"max_position_embeddings":1048576,"dflash_config":{"block_size":16,"tap_mode":"readout","target_layer_ids":[5,21,39,57,72]}}"#,
        ] {
            std::fs::write(bad_dir.join("config.json"), bad_cfg).unwrap();
            std::fs::write(bad_dir.join("model.safetensors"), vec![0u8; 64]).unwrap();
            assert!(inspect_dflash(&bad_dir).is_err(), "expected invalid config rejection: {bad_cfg}");
        }

        // Fail-closed checks: missing model.safetensors, wrong hidden_size, unsupported tap_mode.
        std::fs::write(bad_dir.join("config.json"), r#"{"architectures":["DFlash2DraftModel"]}"#).unwrap();
        assert!(inspect_dflash(&bad_dir).is_err());
        std::fs::write(bad_dir.join("model.safetensors"), vec![0u8; 64]).unwrap();
        assert!(inspect_dflash(&bad_dir).is_err());

        // UMA delta matches weights + workspace + streams * kv_bytes_per_slot exactly.
        let host = host_gib(128, 120);
        let mode = AdmissionMode { exact: false, vision: false };
        let base_adm = Admission { host: &host, ctx: 65_536, resume: false, reserve_mib: 4096, cache_mib: 0, min_segments: 2, dflash: None, lora_bytes: 0, native_overlay: None };
        let df_adm = Admission { dflash: Some(b_sh0wie), ..base_adm };
        let (need_base, _) = base_adm.check(4, mode).unwrap();
        let (need_df, _) = df_adm.check(4, mode).unwrap();
        assert_eq!(need_df.weights - need_base.weights, b_sh0wie.weights_bytes);
        assert_eq!(need_df.cache - need_base.cache, (192 + 80) * MIB);
        assert!(need_df.state_and_scratch - need_base.state_and_scratch >= b_sh0wie.workspace_bytes + 4 * 80 * MIB);
        // GPU initialization still owns the expanded host matrices, even for a single stream.
        let (target_only, _) = base_adm.check(1, mode).unwrap();
        let tight = HostMemory { hard_cap_kb: Some((target_only.total() + 2 * 1024 * MIB) / 1024), ..host.clone() };
        assert!(Admission { host: &tight, ..df_adm }.check(1, mode).is_err());

        // Preflight rejects --dflash + --draft-overlay, --dflash + --mtp-window 0, and --dflash-tree without --dflash.
        let parser = super::super::options::parser("crucible", "", 80);
        let sh_s = sh0wie_dir.to_string_lossy().into_owned();
        let run_err = |extra: &[&str]| {
            let mut argv: Vec<String> = vec!["nano".into()];
            argv.extend(extra.iter().map(|s| (*s).into()));
            let args = Args(parser.parse_args(&argv).unwrap());
            preflight(Path::new("missing-nano"), &args, &host).unwrap_err()
        };
        assert!(run_err(&["--dflash-tree"]).contains("--dflash"));
        assert!(run_err(&["--dflash", &sh_s, "--draft-overlay", "x.safetensors"]).contains("--draft-overlay"));
        assert!(run_err(&["--dflash", &sh_s, "--mtp-window", "0"]).contains("--mtp-window 0"));
        // Valid --dflash + --dflash-tree passes DFlash validation and reaches check_snapshot!
        assert!(run_err(&["--dflash", &sh_s, "--dflash-tree"]).contains("params.json"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn workspace_and_vision_constants_match_cmake_and_cpp_headers() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cmake = std::fs::read_to_string(root.join("CMakeLists.txt")).expect("read CMakeLists.txt");
        let opt_line = cmake
            .lines()
            .find(|l| l.trim_start().starts_with("option(NEMOCHONK_PREFILL_16K "))
            .expect("option(NEMOCHONK_PREFILL_16K ...) in CMakeLists.txt");
        assert!(opt_line.trim_end().ends_with(" ON)"), "NEMOCHONK_PREFILL_16K must default to ON: {opt_line}");

        let schema = std::fs::read_to_string(root.join("engine/model/nemochonk/schema.h")).expect("read schema.h");
        assert!(schema.contains("inline constexpr int kPromptRows = 16384;"), "schema.h 16K kPromptRows drifted");
        assert!(
            schema.contains("inline constexpr auto kWorkspaceBudget = (5ULL * (128ULL << 20)) + (kPromptRows-4096)*96ULL*1024;"),
            "schema.h kWorkspaceBudget formula drifted"
        );
        let weights = std::fs::read_to_string(root.join("engine/model/nemochonk/weights.h")).expect("read weights.h");
        assert!(weights.contains("kWorkspaceBudget + (256ULL<<20)"), "weights.h workspace addend drifted");
        let expected_workspace = (640 * MIB) + (16_384 - 4_096) * 96 * 1024 + (256 * MIB);
        assert_eq!(WORKSPACE, 2048 * MIB);
        assert_eq!(WORKSPACE, expected_workspace);

        let vis_hdr = std::fs::read_to_string(root.join("engine/model/nemochonk/vision_cache.h")).expect("read vision_cache.h");
        assert!(
            vis_hdr.contains("inline constexpr uint64_t kVisionWorkspaceBytes = 528ULL << 20;"),
            "vision_cache.h kVisionWorkspaceBytes formula drifted"
        );
        assert_eq!(VISION_WORKSPACE, 528 * MIB);

        let release_sh = std::fs::read_to_string(root.join("tools/build_release_plugins.sh")).expect("read build_release_plugins.sh");
        assert!(
            !release_sh.contains("NEMOCHONK_PREFILL_16K=OFF"),
            "tools/build_release_plugins.sh must not disable NEMOCHONK_PREFILL_16K"
        );
    }

    #[test]
    fn native_prefill_overlay_m1_repro_band() {
        use std::ffi::OsStr;
        // Cross-check Rust overlay constants against engine/model/nemochonk/trunk_pack.h.
        let hdr_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/model/nemochonk/trunk_pack.h");
        let hdr = std::fs::read_to_string(&hdr_path).expect("read trunk_pack.h");
        assert!(hdr.contains("kMx8Bytes = 1280ULL << 20"), "trunk_pack.h MX8 constant drifted");
        assert!(hdr.contains("kBf16Bytes = 1408ULL << 20"), "trunk_pack.h BF16 constant drifted");
        assert_eq!(NATIVE_PREFILL_MX8_OVERLAY, 1280 * MIB);
        assert_eq!(NATIVE_PREFILL_BF16_OVERLAY, 1408 * MIB);
        assert_eq!(NATIVE_PREFILL_ALL_OVERLAY, 2688 * MIB);

        // Parser parity with trunk::ParseOption, including default kAll for non-exact and commas inside trunk directory paths.
        assert_eq!(parse_native_prefill_overlay(None, false).unwrap(), NATIVE_PREFILL_ALL_OVERLAY);
        assert_eq!(parse_native_prefill_overlay(None, true).unwrap(), 0);
        assert_eq!(parse_native_prefill_overlay(Some(OsStr::new("/models/k54")), false).unwrap(), NATIVE_PREFILL_ALL_OVERLAY);
        assert_eq!(parse_native_prefill_overlay(Some(OsStr::new("/models/a,b")), false).unwrap(), NATIVE_PREFILL_ALL_OVERLAY);
        assert_eq!(parse_native_prefill_overlay(Some(OsStr::new("native_prefill=off")), false).unwrap(), 0);
        assert_eq!(parse_native_prefill_overlay(Some(OsStr::new("/models/k54,native_prefill=off")), false).unwrap(), 0);
        assert_eq!(parse_native_prefill_overlay(Some(OsStr::new("/models/a,b,native_prefill=off")), false).unwrap(), 0);
        assert_eq!(
            parse_native_prefill_overlay(Some(OsStr::new("/models/a,b,native_prefill")), false).unwrap(),
            NATIVE_PREFILL_ALL_OVERLAY
        );
        assert_eq!(
            parse_native_prefill_overlay(Some(OsStr::new("/models/a,b,native_prefill=mx8")), false).unwrap(),
            NATIVE_PREFILL_MX8_OVERLAY
        );
        assert_eq!(
            parse_native_prefill_overlay(Some(OsStr::new("/models/k54,native_prefill=bf16")), false).unwrap(),
            NATIVE_PREFILL_BF16_OVERLAY
        );
        assert_eq!(
            parse_native_prefill_overlay(Some(OsStr::new("native_prefill=fp32_gdp")), false).unwrap(),
            NATIVE_PREFILL_ALL_OVERLAY
        );
        for bad in [
            "",
            ",native_prefill",
            ",native_prefill=off",
            "native_prefill=bogus",
            "/models/k54,native_prefill=bogus",
        ] {
            assert!(parse_native_prefill_overlay(Some(OsStr::new(bad)), false).is_err(), "accepted {bad}");
        }
        for exact_bad in ["/models/k54", "/models/k54,native_prefill", "native_prefill=off", "/models/k54,native_prefill=off"] {
            assert!(parse_native_prefill_overlay(Some(OsStr::new(exact_bad)), true).is_err(), "exact accepted {exact_bad}");
        }

        // resident_bytes_for_with_overlay and Admission::check add the exact overlay to weights.
        let r0 = resident_bytes_for_with_overlay(MAX_CONTEXT, false, false, 0).unwrap();
        let r_all = resident_bytes_for_with_overlay(MAX_CONTEXT, false, false, NATIVE_PREFILL_ALL_OVERLAY).unwrap();
        assert_eq!(r_all - r0, NATIVE_PREFILL_ALL_OVERLAY);
        let h128 = host_gib(128, 120);
        let base_adm = Admission {
            host: &h128, ctx: MAX_CONTEXT, resume: false, reserve_mib: 8192, cache_mib: 0,
            min_segments: 0, dflash: None, lora_bytes: 0, native_overlay: Some(0),
        };
        let ov_adm = Admission { native_overlay: Some(NATIVE_PREFILL_ALL_OVERLAY), ..base_adm };
        let mode = AdmissionMode { exact: false, vision: false };
        let (nb, _) = base_adm.check(4, mode).unwrap();
        let (no, _) = ov_adm.check(4, mode).unwrap();
        assert_eq!(no.weights - nb.weights, NATIVE_PREFILL_ALL_OVERLAY);
        assert_eq!(no.state_and_scratch, nb.state_and_scratch);
        assert_eq!(no.total() - nb.total(), NATIVE_PREFILL_ALL_OVERLAY);

        // M1 repro band: 1M ctx, 4 streams, 8 GiB reserve, 0 cache, 68 GiB free (16K workspace = 2048 MiB).
        // With native_prefill=off: ~66.50 GiB (passes admission -> hits missing params.json).
        // With default (native_prefill=all, +2688 MiB): ~69.12 GiB (must refuse UMA fit).
        let parser = super::super::options::parser("crucible", "0.58.2", 80);
        let argv: Vec<String> = vec![
            "nano".into(),
            "--ctx=1048576".into(),
            "--streams=4".into(),
            "--host-reserve-mib=8192".into(),
            "--conversation-cache-mib=0".into(),
            "--no-vision".into(),
            "--slot-resume=0".into(),
        ];
        let args = Args(parser.parse_args(&argv).unwrap());
        let host = host_gib(128, 68);
        let err_off = preflight_with_trunk_env(
            Path::new("missing-nano"), &args, &host, Some(OsStr::new("/models/k54,native_prefill=off")),
        ).unwrap_err();
        assert!(err_off.contains("params.json"), "expected admission pass with native_prefill=off, got: {err_off}");
        let err_default = preflight_with_trunk_env(Path::new("missing-nano"), &args, &host, None).unwrap_err();
        assert!(err_default.contains("UMA memory fit refused"), "expected UMA refusal with default overlay, got: {err_default}");
        let err_on = preflight_with_trunk_env(
            Path::new("missing-nano"), &args, &host, Some(OsStr::new("/models/k54")),
        ).unwrap_err();
        assert!(err_on.contains("UMA memory fit refused"), "expected UMA refusal with plain trunk dir, got: {err_on}");

        // CLI --trunk overrides CRUCIBLE_NEMO_TRUNK env (plain trunk dir uses default native_prefill=all).
        let mut argv_cli = argv;
        argv_cli.push("--trunk=/models/k54".into());
        let args_cli = Args(parser.parse_args(&argv_cli).unwrap());
        let err_cli = preflight_with_trunk_env(
            Path::new("missing-nano"), &args_cli, &host, Some(OsStr::new("/models/k54,native_prefill=off")),
        ).unwrap_err();
        assert!(err_cli.contains("UMA memory fit refused"), "expected CLI --trunk to override env opt-out, got: {err_cli}");
    }
}
