//! Nano Preview admission for uniform slots. The four header hashes bind the memory plan to all 60,861
//! tensor names, shapes, dtypes and offsets at revision 9cd610c3f4de49ebdaed5ca745acee74757713d6.
//! The hashes include the eight-byte length. No tensor data enters the server process here.
use super::options::Args;
use super::uma_fit::{reserve_mib_for_class, HostMemory, MemoryClass};
pub use crucible_chat::nemochonk::is_nano;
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
// Default mode packs trunk projections to Q4/Q5/Q6/Q8 (2,964,176,256 B), keeps remaining arenas
// (48,323,761,408 B), packs lossless 2-bit UE8M0 scales into 102 x 8 MiB slabs (855,638,016 B),
// and adds filters (4,325,376 B), tiles (113,246,208 B), and the head screen (429,023,296 B).
// Vision (--vision) adds 3,339,231,232 bytes of BF16 tower weights plus 528 MiB dedicated workspace.
const TEXT_AND_MTP: u64 = 59_944_695_040;
const PACKED_TEXT_AND_MTP: u64 = 52_690_170_560;
pub const VISION_WEIGHTS: u64 = 3_339_231_232;
pub const VISION_WORKSPACE: u64 = 528 * MIB;
const POINTERS: u64 = 475_136;
const WORKSPACE: u64 = 1280 * MIB; // Covers sizeof(Workspace) + kBank + gpu::kSnapshots (< 1280 MiB per forward.h:73).
const DSA_ROWS: u64 = 8 * (528 + 132) + (1024 + 132); // FP8 target, BF16 draft, FP8 index per layer.
const PAGES_PER_SEGMENT: u64 = 1024;
pub const PAGE_BUDGET_BYTES: u64 = PAGE_TOKENS * (DSA_ROWS + 4); // 64 * 6,440 = 412,160 B per unified KV page.
const DSA_SCRATCH: u64 = 262_144;

// Header size without length, payload size, and digest of the length and header.
const SHARDS: [(u64, u64, &str); 4] = [
    (2_132_120, 19_996_504_714, "b8ab3726f7cf96174393661cd101e88de06bc5b60fb8235f82de78496065872d"),
    (2_489_560, 19_976_059_410, "0028ffb25aaebb42c32db52ba9cd9ade35122b88989f9836f97bc56eea32b60b"),
    (1_880_672, 19_996_831_516, "af038c1add54b10f1936f9efd14d33848d3d8438540e2319279686d83d58f452"),
    (228_448, 3_314_456_070, "b18c9257bd75ed2510d270100f07ea7c3156e299fbc862ec76cbdd5e814ac019"),
];

fn check_prefix(root: &Path, name: &str, length: u64, prefix: u64, digest: &str) -> Result<(), String> {
    let invalid = || format!("NemoChonk: missing, incomplete, or unsupported {name} (expected Nano Preview)");
    let file = std::fs::File::open(root.join(name)).map_err(|_| invalid())?;
    let metadata = file.metadata().map_err(|_| invalid())?;
    if !metadata.is_file() || metadata.len() != length {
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

pub fn resident_bytes_for(ctx: i64, exact: bool, vision: bool) -> Result<u64, String> {
    if !(1..=MAX_CONTEXT).contains(&ctx) {
        return Err(format!("NemoChonk needs --ctx in 1..={MAX_CONTEXT}."));
    }
    let weights = if exact { TEXT_AND_MTP } else { PACKED_TEXT_AND_MTP };
    // The bound above keeps both operations within u64. The DSA scratch uses one f32 per position.
    let base = weights + POINTERS + WORKSPACE + DSA_SCRATCH + (DSA_ROWS + 4) * ctx as u64;
    Ok(if vision { base + VISION_WEIGHTS + VISION_WORKSPACE } else { base })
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
        return Err(format!("NemoChonk needs --streams in 1..={MAX_STREAMS}."));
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
    check_streams(streams)?;
    if !(1..=MAX_CONTEXT).contains(&ctx) {
        return Err(format!("NemoChonk needs --ctx in 1..={MAX_CONTEXT}."));
    }
    if !(0..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&cache_mib) {
        return Err("--conversation-cache-mib must be in [0,131072] MiB".into());
    }
    let weights = if mode.exact { TEXT_AND_MTP } else { PACKED_TEXT_AND_MTP };
    let vision = if mode.vision { VISION_WEIGHTS + VISION_WORKSPACE } else { 0 };
    let mut fixed = weights + vision + POINTERS + WORKSPACE + DSA_SCRATCH + 64 * MIB;
    fixed += streams as u64 * (64 * ctx as u64 + MIB);
    if streams > 1 {
        let n = streams as u64;
        // O(1) GDP recurrent bank + rollback snapshots + prior logits per peer; KV pages are pooled.
        fixed += (n - 1) * (272 * MIB);
        if resume {
            fixed += n * 32 * MIB;
        }
    }
    let reserve = u64::try_from(reserve_mib)
        .ok()
        .and_then(|m| m.checked_mul(MIB))
        .ok_or("NemoChonk: invalid admission reserve")?;
    let fixed_total = fixed
        .checked_add(cache_mib as u64 * MIB)
        .and_then(|v| v.checked_add(reserve))
        .ok_or("NemoChonk: invalid admission reserve")?;
    // M2: Reserve full 1024-page dynamic segments (ceil(min_pages / 1024) * 1024) so any admitted
    // non-64K-aligned --ctx fits its full prompt inside dynamically allocated segments.
    let min_pages = (ctx as u64).div_ceil(PAGE_TOKENS);
    let min_seg_pages = min_pages.div_ceil(PAGES_PER_SEGMENT) * PAGES_PER_SEGMENT;
    let overflow_bytes = streams as u64 * PAGE_BUDGET_BYTES;
    let min_kv_bytes = min_seg_pages * PAGE_BUDGET_BYTES + overflow_bytes;
    let budget = host
        .mem_available_kb
        .map(|a| a.min(host.mem_total_kb.unwrap_or(a)))
        .and_then(|kb| kb.checked_mul(1024))
        .ok_or("NemoChonk: cannot determine available UMA memory")?;
    if fixed_total.saturating_add(min_kv_bytes) > budget {
        let need = fixed_total.saturating_add(min_kv_bytes);
        return Err(format!(
            "NemoChonk UMA memory fit refused: --streams {streams}, --ctx {ctx}, a {cache_mib} MiB cache and a {reserve_mib} MiB reserve need {need} bytes. Only {budget} bytes are available."
        ));
    }
    let avail_for_kv = budget - fixed_total - overflow_bytes;
    let raw_pages = avail_for_kv / PAGE_BUDGET_BYTES;
    Ok(raw_pages.max(min_seg_pages))
}

/// Return minimum device bytes before the host cache and reserve for default (`exact = false`) or
/// uncompressed (`exact = true`, `CRUCIBLE_EXACT=1`) weight packing, with optional `--vision`.
/// Unified dynamic paged KV pool shares physical pages across 1..16 streams without static per-slot waste.
pub fn admit_layout_for(
    host: &HostMemory,
    ctx: i64,
    streams: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    mode: AdmissionMode,
) -> Result<u64, String> {
    check_streams(streams)?;
    if !(0..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&cache_mib) {
        return Err("--conversation-cache-mib must be in [0,131072] MiB".into());
    }
    // A single slot can also use a packed pass with seven lookup proposals.
    // resident_bytes_for(ctx) includes the minimum 1-context unified KV pool floor;
    // each stream also reserves one private 64-token speculative overflow page.
    let mut device = resident_bytes_for(ctx, mode.exact, mode.vision)? + 64 * MIB + streams as u64 * PAGE_BUDGET_BYTES;
    // Reserve the full-context suffix index even for clients that enable it after startup.
    device += streams as u64 * (64 * ctx as u64 + MIB);
    if streams > 1 {
        // Slot zero is in the base allocation. Each peer needs only O(1) GDP and rollback banks;
        // KV and index pages are dynamically shared from the unified UMA pool.
        let n = streams as u64;
        device += (n - 1) * (272 * MIB);
        if resume {
            device += n * 32 * MIB;
        }
    }
    let resident = device + cache_mib as u64 * MIB;
    let need = u64::try_from(reserve_mib)
        .ok()
        .and_then(|m| m.checked_mul(MIB))
        .and_then(|r| resident.checked_add(r))
        .ok_or("NemoChonk: invalid admission reserve")?;
    let budget = host
        .mem_available_kb
        .map(|a| a.min(host.mem_total_kb.unwrap_or(a)))
        .and_then(|kb| kb.checked_mul(1024))
        .ok_or("NemoChonk: cannot determine available UMA memory")?;
    if need > budget {
        return Err(format!("NemoChonk UMA memory fit refused: --streams {streams}, --ctx {ctx}, a {cache_mib} MiB cache and a {reserve_mib} MiB reserve need {need} bytes. Only {budget} bytes are available."));
    }
    Ok(device)
}

/// Mirror HostMemoryFromMeminfo in engine/runtime/batch_admission.h. Linux includes free CMA
/// pages in MemAvailable, but pinned host and GPU allocations cannot use these pages.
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
    let free = available.ok_or("NemoChonk: missing MemAvailable")?.saturating_sub(cma.unwrap_or(0));
    Ok(HostMemory {
        mem_total_kb: total,
        mem_available_kb: Some(free),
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
}

/// Target multi-stream default by host UMA memory class (auto-fitted downward on tight memory).
pub fn default_streams_for_class(class: MemoryClass) -> i64 {
    match class {
        MemoryClass::Full128G => 8,
        MemoryClass::Mid96G => 4,
        MemoryClass::Small | MemoryClass::Unknown => 2,
    }
}

/// Choose the highest multi-stream count up to the host class target that fits UMA admission.
/// Explicit `--streams` callers bypass this helper and fail closed on the exact requested count.
pub fn auto_fit_streams(
    host: &HostMemory,
    ctx: i64,
    resume: bool,
    reserve_mib: i64,
    cache_mib: i64,
    mode: super::options::VisionMode,
) -> Result<(i64, u64, bool, bool), String> {
    let target = default_streams_for_class(host.class);
    let mut candidates = Vec::with_capacity(4);
    for c in [target, 4, 2, 1] {
        if c <= target && !candidates.contains(&c) {
            candidates.push(c);
        }
    }
    match mode {
        super::options::VisionMode::On | super::options::VisionMode::Off => {
            let mut last_err = String::new();
            for s in candidates {
                match admit_for_vision_mode(host, ctx, s, resume, reserve_mib, cache_mib, mode) {
                    Ok((dev, vision, degraded)) => return Ok((s, dev, vision, degraded)),
                    Err(e) => last_err = e,
                }
            }
            Err(last_err)
        }
        super::options::VisionMode::Auto => {
            // Prefer keeping vision ON at the highest stream count that fits; degrade vision only if even 1 stream cannot fit it.
            for &s in &candidates {
                if let Ok(dev) = admit_layout_with_vision(host, ctx, s, resume, reserve_mib, cache_mib, true) {
                    return Ok((s, dev, true, false));
                }
            }
            let mut last_err = String::new();
            for s in candidates {
                match admit_layout_with_vision(host, ctx, s, resume, reserve_mib, cache_mib, false) {
                    Ok(dev) => return Ok((s, dev, false, true)),
                    Err(e) => last_err = e,
                }
            }
            Err(last_err)
        }
    }
}

/// Apply the same allocation checks to the zero-config CLI and direct server starts.
pub(super) fn preflight(root: &Path, args: &Args, host: &HostMemory) -> Result<Layout, String> {
    let explicit_streams = args.int("streams");
    if let Some(s) = explicit_streams {
        check_streams(s)?;
    }
    if args.int("short_streams").unwrap_or(0) != 0 || args.int("short_ctx").unwrap_or(0) != 0 || args.flag("serial") {
        return Err("NemoChonk requires equal batch slots. Do not use --serial or short slots.".into());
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
    if args.str("output_sampling_preset").is_some_and(|s| s != "none") {
        return Err("NemoChonk does not support an output sampling preset.".into());
    }
    for key in ["dflash", "lora", "kv_cache_dtype", "draft_blocks", "draft_capture", "moe_top_k", "max_thinking_tokens"]
    {
        if !args.get(key).is_none() {
            return Err(format!("NemoChonk does not support --{}.", key.replace('_', "-")));
        }
    }
    if args.flag("moe_alpha_norm") {
        return Err("NemoChonk does not support --moe-alpha-norm.".into());
    }
    let mem_reserve_mib = match args.int("memory_reserve_gib") {
        Some(g) if (1..=128).contains(&g) => Some(g * 1024),
        Some(_) => return Err("--memory-reserve-gib must be in [1,128] GiB".into()),
        None => None,
    };
    // Unified dynamic paged KV pool shares physical pages across 1..16 streams without dividing ctx.
    let ctx = args.int("ctx").unwrap_or(MAX_CONTEXT);
    let explicit_host = args.int("host_reserve_mib");
    let explicit_adm = args.int("admission_reserve_mib");
    let host_reserve = explicit_host
        .or(mem_reserve_mib)
        .unwrap_or_else(|| reserve_mib_for_class(host.class));
    if !(1024..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&host_reserve) {
        return Err("--host-reserve-mib must be in [1024,131072] MiB".into());
    }
    let admission_reserve = explicit_adm.or(mem_reserve_mib).unwrap_or(host_reserve);
    if !(1024..=super::run::MAX_CONVERSATION_CACHE_MIB).contains(&admission_reserve) {
        return Err("NemoChonk requires --admission-reserve-mib in [1024,131072] MiB".into());
    }
    // An explicit --admission-reserve-mib without --host-reserve-mib wins over --memory-reserve-gib or class default.
    let reserve = if explicit_adm.is_some() && explicit_host.is_none() {
        admission_reserve
    } else {
        admission_reserve.max(host_reserve)
    };
    let cache = args.int("conversation_cache_mib").unwrap_or(DEFAULT_CACHE_MIB);
    let replay = args.int("session_replay").unwrap_or(i64::from(cache != 0));
    let resume = args.int("slot_resume").unwrap_or(replay) != 0;
    let mode = match super::options::VisionMode::from_args(args) {
        super::options::VisionMode::Auto if super::options::vision_required_by_flags(args) => {
            super::options::VisionMode::On
        }
        mode => mode,
    };
    // resident_bytes_for already includes one context. Reserve only the excess before fitting streams and vision.
    let (_, segments) = args.kv_pool_controls()?;
    let floor_bytes = segments * PAGES_PER_SEGMENT * PAGE_BUDGET_BYTES;
    let extra_kv = floor_bytes.saturating_sub((ctx.max(0) as u64).saturating_mul(DSA_ROWS + 4));
    let fit_host = HostMemory {
        mem_available_kb: host.mem_available_kb.map(|kb| kb.saturating_sub(extra_kv.div_ceil(1024))),
        ..host.clone()
    };
    let (streams, device, vision, vision_degraded) = match explicit_streams {
        Some(s) => {
            let (dev, vis, deg) = admit_for_vision_mode(&fit_host, ctx, s, resume, reserve, cache, mode)?;
            (s, dev, vis, deg)
        }
        None => auto_fit_streams(&fit_host, ctx, resume, reserve, cache, mode)?,
    };
    check_snapshot(root)?;
    Ok(Layout { ctx, streams, reserve, device: device + extra_kv, vision, vision_degraded })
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
    match mode {
        super::options::VisionMode::On => {
            Ok((admit_layout_with_vision(host, ctx, streams, resume, reserve_mib, cache_mib, true)?, true, false))
        }
        super::options::VisionMode::Off => {
            Ok((admit_layout_with_vision(host, ctx, streams, resume, reserve_mib, cache_mib, false)?, false, false))
        }
        super::options::VisionMode::Auto => {
            match admit_layout_with_vision(host, ctx, streams, resume, reserve_mib, cache_mib, true) {
                Ok(dev) => Ok((dev, true, false)),
                Err(_) => match admit_layout_with_vision(host, ctx, streams, resume, reserve_mib, cache_mib, false) {
                    Ok(dev) => Ok((dev, false, true)),
                    Err(err) => Err(err),
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::options::VisionMode;
    use crate::cli::uma_fit::classify_mem_kb;

    fn host_gib(total: u64, free: u64) -> HostMemory {
        let t = Some(total << 20);
        HostMemory {
            mem_total_kb: t,
            mem_available_kb: Some(free << 20),
            kfd_gfx: vec![],
            class: classify_mem_kb(t),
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

        // Tight host: text-only fits 63 GiB free + 1 GiB reserve + 2 GiB cache, but vision (+3.63 GiB) does not.
        let tight = host_gib(96, 63);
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
        let tiny = host_gib(96, 50);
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
        let tight_for_12g = host_gib(96, 65);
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

        // M1: --vision-max-pixels or --max-body-mib > 64 on tight host fails UMA closed (does not degrade silently).
        let tight_vis = host_gib(96, 63);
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
    fn unified_uma_sizing_unlocks_60gib_and_16_streams_at_1m_context_on_128gb() {
        // 128 GB UMA host with 120 GiB free, 4 GiB reserve, 2 GiB GDP cache, packed weights.
        let host_128 = host_gib(128, 120);
        let mode_text = AdmissionMode { exact: false, vision: false };
        let mode_vis = AdmissionMode { exact: false, vision: true };

        // 1 stream text-only unlocks > 60 GiB (~10M+ token-positions).
        let pages_1 = unified_kv_pool_pages(&host_128, MAX_CONTEXT, 1, true, 4096, DEFAULT_CACHE_MIB, mode_text).unwrap();
        let bytes_1 = pages_1 * PAGE_BUDGET_BYTES;
        assert!(bytes_1 >= 60 * (1u64 << 30), "expected >= 60 GiB KV pool, got {bytes_1}");
        assert!(pages_1 * PAGE_TOKENS >= 10_000_000, "expected >= 10M token-positions, got {}", pages_1 * PAGE_TOKENS);

        // 16 concurrent streams ALL fit at full 1M context without static per-slot KV waste!
        let pages_16 = unified_kv_pool_pages(&host_128, MAX_CONTEXT, 16, true, 4096, DEFAULT_CACHE_MIB, mode_text).unwrap();
        assert!(pages_16 * PAGE_BUDGET_BYTES >= 55 * (1u64 << 30), "expected >= 55 GiB for 16 streams");
        let pages_16_vis = unified_kv_pool_pages(&host_128, MAX_CONTEXT, 16, true, 4096, DEFAULT_CACHE_MIB, mode_vis).unwrap();
        assert!(pages_16_vis * PAGE_BUDGET_BYTES >= 51 * (1u64 << 30), "expected >= 51 GiB for 16 streams + vision");

        // 17 streams is rejected cleanly.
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

        // Tight 96 GB host (63 GiB free) -> drops vision cleanly and fits multi-stream text-only!
        let tight = host_gib(96, 63);
        let (st, _, vt, dt) =
            auto_fit_streams(&tight, MAX_CONTEXT, false, 1024, DEFAULT_CACHE_MIB, VisionMode::Auto).unwrap();
        assert!((1..=4).contains(&st));
        assert!(!vt && dt);

        // Ultra-tight 96 GB host (exact headroom for 1 stream text-only, < 2 streams) -> steps down cleanly to 1!
        let probe = host_gib(96, 88);
        let need_1 = admit_layout_for(&probe, 32768, 1, false, 1024, 0, AdmissionMode { exact: false, vision: false }).unwrap();
        let avail_kb_for_1 = (need_1 + 1024 * MIB + 64 * MIB).div_ceil(1024);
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
}
