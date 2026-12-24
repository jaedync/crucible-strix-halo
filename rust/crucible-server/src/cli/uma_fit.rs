//! Automatic RAM / context / conversation-cache fit for 96 GB and 128 GB Strix Halo UMA hosts (Pillar 2 M3b).
//!
//! Reads `/proc/meminfo` (`MemTotal`, `MemAvailable`), KFD topology (`/sys/class/kfd/kfd/topology/nodes`), and
//! checkpoint weight footprint (`model.safetensors.index.json` / `*.safetensors` + `ngram_embedding.safetensors`) to
//! pick safe defaults for `--streams`, `--ctx`, `--short-streams`, `--short-ctx`, and `--conversation-cache-mib`
//! whenever the user did not supply those flags explicitly.
use super::family::{detect_family, FamilyId, KvPoolKind};
use super::formats;
use super::memory_fit;
use super::moe_fit::{MoeFit, MoePack};
use super::rocm_setup;
use super::run::{CONVERSATION_CACHE_MIB_DEFAULT, CTX_DEFAULT, HOST_RESERVE_MIB_DEFAULT};
use crucible_chat::pyjson;
use crucible_chat::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

const KIB_PER_GIB: u64 = 1024 * 1024;
const BYTES_PER_MIB: u64 = 1 << 20;
const BYTES_PER_GIB: u64 = 1 << 30;
/// 128 GB Strix Halo class threshold (matches `tools/crucible_cli/machine.py::FULL_MIN_KB`).
pub const FULL_MIN_KB: u64 = 120 * KIB_PER_GIB;
/// 96 GB Strix Halo class threshold (matches `tools/crucible_cli/machine.py::MID_MIN_KB`).
pub const MID_MIN_KB: u64 = 88 * KIB_PER_GIB;
/// 64 GB Strix Halo class threshold (matches `tools/crucible_cli/machine.py::LOW_MIN_KB`).
pub const LOW_MIN_KB: u64 = 56 * KIB_PER_GIB;
/// Default Qwen4 host PLE headroom when `ngram_embedding.safetensors` is present and size cannot be read.
const QWEN4_PLE_FALLBACK_BYTES: u64 = 10_737_418_240; // ~10.0 GiB
/// Match MtpSlotRows in engine/runtime/draft_warmup.h, including the bounded YaRN cap.
fn mtp_rows(context: i64, window: i64) -> i64 {
    if window == 0 { context } else { context.min((window + 32_768 + 256).min(crate::api::MAX_MTP_WINDOW)) }
}
/// Runtime scratch and working set for wide layouts, including four dense streams.
const WIDE_STREAM_SCRATCH_CUSHION_BYTES: u64 = 4 * BYTES_PER_GIB;
/// Vision encoder scratch allowance for Qwen4 and Flash-Next at default 2560x1440 pixels (matches VisionEncoder::ScratchBytesFor).
pub const QWEN_VISION_SCRATCH_BYTES: u64 = 448 * BYTES_PER_MIB;
const CACHE_96G_MIB: i64 = 4096;
const CACHE_TIGHT_MIB: i64 = 2048;

/// Device footprint (2-bit front-ordered table + scales + workspace) of the EXL3 lm_head screen
/// matching `engine/exl3/head_screen_policy.h::HeadScreenTotalBytes`.
pub const fn head_screen_total_bytes(hidden: u64, vocab: u64) -> u64 {
    let groups = hidden / 64;
    let weights = vocab * groups * (16 + 2);
    let n_blocks = vocab / 128;
    let scratch = 16 * (n_blocks * 4 + 64 * 4 + 64 * 128 * 4 + 64 * 4 * 128 * 4 + 64 * 4 + hidden * 4);
    weights + scratch
}

/// K + V bytes per position for QSA KV layouts (`engine/layers/cache_storage.h::KvqLayoutDesc`).
pub const QSA_KV_FP16_POS_BYTES: u64 = 2048; // 1024 K + 1024 V (512 B/head each)
pub const QSA_KV_Q8_POS_BYTES: u64 = 1088; // 544 K + 544 V (inline Q8_0-g32, 272 B/head)
pub const QSA_KV_Q8_Q4_1_POS_BYTES: u64 = 864; // 544 K (Q8_0-g32) + 320 V (Q4_1-g32, 160 B/head)

/// QSA KV cache storage layout matching `engine/layers/cache_storage.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheLayout {
    Fp16,
    Q8,
    Q8Q4_1,
}

/// Unified dynamic paged KV pool geometry constants for Qwen4 (`engine/runtime/kv_page_pool.h`).
pub const QWEN4_UNIFIED_KV_PAGE_TOKENS: u64 = 64;
pub const QWEN4_UNIFIED_KV_PAGES_PER_SEGMENT: u64 = 256;
const QWEN4_UNIFIED_KV_MIN_SEGMENTS: u64 = 2;
pub const QWEN4_UNIFIED_KV_MAX_SEGMENTS: u64 = 256;

/// Exact pure KV + indexer-pool bytes for one 64-token Qwen4 unified page across `qsa_trunk_layers`
/// (`10` on `qwen4_moe` / `qwen4_dense`, `12` on `qwen4_exp`), keeping FP16 (`2,048 B/pos`) default.
pub const fn qwen4_unified_kv_page_bytes(
    qsa_trunk_layers: u64,
    idx_dim: u64,
    kv_layout: KvCacheLayout,
    pool_bf16: bool,
) -> u64 {
    let kv_page = QWEN4_UNIFIED_KV_PAGE_TOKENS * kv_layout.pos_bytes();
    let pool_blocks_per_page = QWEN4_UNIFIED_KV_PAGE_TOKENS / 4;
    let pool_elem_bytes = if pool_bf16 { 2 } else { 4 };
    let pool_page = pool_blocks_per_page * idx_dim * pool_elem_bytes;
    qsa_trunk_layers * (kv_page + pool_page)
}

/// Exact GPU segment bytes (`256` 64-token pages = `16,384` tokens/segment) for Qwen4 dynamic segments.
pub const fn qwen4_unified_kv_segment_bytes(
    qsa_trunk_layers: u64,
    idx_dim: u64,
    kv_layout: KvCacheLayout,
    pool_bf16: bool,
) -> u64 {
    QWEN4_UNIFIED_KV_PAGES_PER_SEGMENT * qwen4_unified_kv_page_bytes(qsa_trunk_layers, idx_dim, kv_layout, pool_bf16)
}

impl KvCacheLayout {
    pub const fn pos_bytes(self) -> u64 {
        match self {
            KvCacheLayout::Fp16 => QSA_KV_FP16_POS_BYTES,
            KvCacheLayout::Q8 => QSA_KV_Q8_POS_BYTES,
            KvCacheLayout::Q8Q4_1 => QSA_KV_Q8_Q4_1_POS_BYTES,
        }
    }

    pub fn resolve(exact: Option<&str>, kv_quant: Option<&str>) -> Self {
        if exact == Some("1") {
            return KvCacheLayout::Fp16;
        }
        match kv_quant {
            Some("q8") => KvCacheLayout::Q8,
            Some("q8-q4_1") => KvCacheLayout::Q8Q4_1,
            _ => KvCacheLayout::Fp16,
        }
    }
}

/// Exact QSA cache bytes for one layer at `ctx` positions (`engine/layers/cache_storage.h::QsaCacheBytes`).
pub const fn qsa_layer_bytes_with(ctx: u64, compact: bool, kv_layout: KvCacheLayout, pool_bf16: bool) -> u64 {
    let kv = ctx * kv_layout.pos_bytes();
    let raw = (if compact { 16 } else { ctx }) * 128 * 4;
    let pool = ctx.div_ceil(128) * 4096 * (if pool_bf16 { 2 } else { 4 });
    kv + raw + pool
}

/// Exact Qwen4-35B-A3B per-slot state bytes at arbitrary context `ctx`, KV layout, pool dtype, and MTP rows.
pub const fn qwen4_moe_slot_bytes(ctx: u64, compact: bool, kv_layout: KvCacheLayout, pool_bf16: bool, mtp_rows: u64) -> u64 {
    let eff_mtp = if mtp_rows > 0 && mtp_rows < ctx { mtp_rows } else { ctx };
    let qsa = 10 * qsa_layer_bytes_with(ctx, compact, kv_layout, pool_bf16)
        + qsa_layer_bytes_with(eff_mtp, compact, kv_layout, pool_bf16);
    let gdn_per_layer = (32 * 128 * 128 + 64 + 16 * 8192 + 32 * 8 * 258) * 4;
    let ple_ring = 16 * 8192 * 4;
    qsa + 30 * gdn_per_layer + ple_ring
}

const DEFAULT_PENDING_ROWS: u64 = crate::sched::batch::PASS_ROWS as u64;

// SpecPendRows doubles the GDN pending buffers for a wider solo verification span.
fn pending_rows(span: &str) -> u64 {
    if crate::sched::batch::spec_span_rows(span) as u64 > DEFAULT_PENDING_ROWS {
        2 * DEFAULT_PENDING_ROWS
    } else {
        DEFAULT_PENDING_ROWS
    }
}

/// Match QsaCacheBytes and SequenceState::FixedBytes at the configured verify span.
#[derive(Clone, Copy)]
pub(super) struct SlotStorage {
    pending_rows: u64,
    compact: bool,
    pool_bf16: bool,
    kv_layout: KvCacheLayout,
    window: i64,
    has_mtp: bool,
}

impl SlotStorage {
    fn qsa_layer_bytes(self, rows: i64) -> u64 {
        qsa_layer_bytes_with(rows as u64, self.compact, self.kv_layout, self.pool_bf16)
    }

    fn moe_slot_bytes(self, qwen4: bool) -> u64 {
        self.serve_slot_bytes(qwen4, CTX_DEFAULT, CTX_DEFAULT)
    }

    fn dense_slot_bytes(self, cfg: &formats::Qwen4DenseConfig, ctx: i64, full_ctx: i64) -> u64 {
        let rows = if self.has_mtp { mtp_rows(full_ctx, self.window).min(ctx) } else { 0 };
        cfg.slot_state_bytes(ctx, self.pool_bf16, self.compact, rows)
    }

    fn serve_slot_bytes(self, qwen4: bool, ctx: i64, full_ctx: i64) -> u64 {
        self.trunk_bytes(qwen4, ctx) + self.private_slot_bytes(qwen4, ctx, full_ctx)
    }

    fn trunk_bytes(self, qwen4: bool, ctx: i64) -> u64 {
        (if qwen4 { 10 } else { 12 }) * self.qsa_layer_bytes(ctx)
    }

    fn private_slot_bytes(self, qwen4: bool, ctx: i64, full_ctx: i64) -> u64 {
        let (qsa_layers, heads, wide) = if qwen4 { (10, 32, 8192) } else { (12, 48, 10240) };
        let rows = mtp_rows(full_ctx, self.window).min(ctx);
        let mtp = self.qsa_layer_bytes(rows);
        let gdn = (heads * 128 * 128 + 64 + 16 * wide + heads * self.pending_rows * 258) * 4;
        let ple_ring = 16 * wide * 4;
        mtp + 3 * qsa_layers * gdn + ple_ring
    }
}

/// Default EXL3 storage. Without a weight index, budget the larger FP32 pool instead.
pub fn qwen4_moe_slot_256k_bytes(compact: bool) -> u64 {
    SlotStorage {
        pending_rows: 8,
        compact,
        kv_layout: KvCacheLayout::Fp16,
        pool_bf16: true,
        window: crate::request::default_mtp_window(true),
        has_mtp: true,
    }
    .moe_slot_bytes(true)
}

pub fn flashnext_slot_256k_bytes(compact: bool) -> u64 {
    SlotStorage {
        pending_rows: 8,
        compact,
        kv_layout: KvCacheLayout::Fp16,
        pool_bf16: true,
        window: crate::request::default_mtp_window(false),
        has_mtp: true,
    }
    .moe_slot_bytes(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryClass {
    Full128G,
    Mid96G,
    Low64G,
    Small,
    Unknown,
}

impl MemoryClass {
    pub fn label(self) -> &'static str {
        match self {
            MemoryClass::Full128G => "128 GB",
            MemoryClass::Mid96G => "96 GB",
            MemoryClass::Low64G => "64 GB",
            MemoryClass::Small => "small (<56 GiB)",
            MemoryClass::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostMemory {
    pub mem_total_kb: Option<u64>,
    pub mem_available_kb: Option<u64>,
    /// The host cache allowance cannot increase free cgroup or device capacity.
    pub hard_cap_kb: Option<u64>,
    pub kfd_gfx: Vec<String>,
    pub class: MemoryClass,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointFootprint {
    pub weights_bytes: u64,
    pub ple_bytes: u64,
    pub head_screen_bytes: u64,
    pub family: FamilyId,
    pub inkling2_config: Option<formats::Inkling2Config>,
    pub muse_glimmer_config: Option<formats::MuseGlimmerConfig>,
    pub glm5next_config: Option<formats::Glm5NextConfig>,
    pub deepseekv41_config: Option<formats::DeepseekV41Config>,
    pub slot_256k_bytes: u64,
    pub mtp_window: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UmaDefaults {
    pub class: MemoryClass,
    pub streams: i64,
    pub ctx: i64,
    pub short_streams: i64,
    pub short_ctx: i64,
    pub conversation_cache_mib: i64,
    pub host_reserve_mib: i64,
}

pub fn classify_mem_kb(mem_total_kb: Option<u64>) -> MemoryClass {
    match mem_total_kb {
        None => MemoryClass::Unknown,
        Some(kb) if kb >= FULL_MIN_KB => MemoryClass::Full128G,
        Some(kb) if kb >= MID_MIN_KB => MemoryClass::Mid96G,
        Some(kb) if kb >= LOW_MIN_KB => MemoryClass::Low64G,
        Some(_) => MemoryClass::Small,
    }
}

/// Memory (KiB) that the amdgpu TTM page pool of freed GPU buffers adds to `MemAvailable`.
/// Kernels 7.x list the pool as `GPUReclaim`. It is not part of `MemAvailable`, but the next GPU allocation takes pages from
/// it first. The counter is not always right (seen: 283 GiB on a 123 GiB host), so the credit is the smaller of
/// `GPUReclaim` and the memory that no other `/proc/meminfo` line accounts for (`MemTotal` less `MemFree`, the page cache,
/// slab, anonymous pages and the other kernel lines). That rest holds the pool and the memory of running GPU programs.
/// No credit without a `GPUReclaim` line, with a pool of 0, or when a line that the rest needs is missing or malformed.
/// A malformed or duplicate `GPUReclaim` line gives no credit: dropping an optional credit cannot over-report memory.
/// A malformed or duplicate `MemTotal` or rest line gives no credit either. The C++ copy is `GpuReclaimCreditFromMeminfo`.
pub fn gpu_reclaim_credit_kb(text: &str) -> u64 {
    // Lines that the bound subtracts. Zswap, SecPageTables, Unaccepted, Balloon and HardwareCorrupted are optional
    // lines of newer kernels and VMs, so a drifting GPUReclaim cannot count compressed swap or balloon memory.
    const REST: [&str; 17] = [
        "MemFree:", "Buffers:", "Cached:", "SwapCached:", "Slab:", "AnonPages:", "KernelStack:", "PageTables:", "Percpu:",
        "VmallocUsed:", "Hugetlb:", "GPUActive:", "Zswap:", "SecPageTables:", "Unaccepted:", "Balloon:", "HardwareCorrupted:",
    ];
    // Digits only: no sign, no space. A value must fit in bytes.
    let kb_of = |line: &str| -> Option<u64> {
        let mut columns = line.split_ascii_whitespace().skip(1);
        let digits = columns.next()?;
        let well_formed = digits.bytes().all(|c| c.is_ascii_digit()) && columns.next() == Some("kB") && columns.next().is_none();
        well_formed.then(|| digits.parse::<u64>().ok()).flatten().filter(|v| v.checked_mul(1024).is_some())
    };
    let (mut total, mut reclaim, mut seen) = (None, None, std::collections::HashSet::new());
    let (mut accounted, mut rest_ok) = (0u64, true);
    for line in text.lines() {
        let name = line.split_ascii_whitespace().next().unwrap_or("");
        let counted = REST.contains(&name);
        if !counted && name != "MemTotal:" && name != "GPUReclaim:" {
            continue;
        }
        // A key twice, or a bad value, leaves the parsers with two readings: no credit.
        if !seen.insert(name) {
            rest_ok = false;
        }
        match (name, kb_of(line)) {
            ("GPUReclaim:", value) => reclaim = value,
            ("MemTotal:", value) => total = value,
            (_, Some(v)) => accounted = accounted.saturating_add(v),
            _ => rest_ok = false,
        }
    }
    let (has_free, has_cached) = (seen.contains("MemFree:"), seen.contains("Cached:"));
    match total {
        Some(t) if rest_ok && has_free && has_cached && t > accounted => reclaim.unwrap_or(0).min(t - accounted),
        _ => 0,
    }
}

/// Parse total and pinnable memory in KiB. Free CMA pages cannot back GTT or pinned allocations. The amdgpu page pool of
/// freed GPU buffers (`GPUReclaim`, see `gpu_reclaim_credit_kb`) counts as pinnable memory, never above `MemTotal`.
/// Only start-time fits read this. The run-time guards in the engine do not credit the pool.
pub fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let mut total = None;
    let mut avail = None;
    let mut cma = 0;
    let mut bad = false;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next().and_then(|s| s.parse::<u64>().ok())) {
            (Some("MemTotal:"), Some(v)) => total = Some(v),
            (Some(key @ ("MemAvailable:" | "CmaFree:")), value) => {
                let valid = value.filter(|&kb| kb <= u64::MAX / 1024)
                    .filter(|_| parts.next() == Some("kB") && parts.next().is_none());
                bad |= valid.is_none();
                if key == "CmaFree:" {
                    cma = valid.unwrap_or(u64::MAX);
                } else {
                    avail = Some(valid.unwrap_or(0));
                }
            }
            _ => {}
        }
    }
    // A malformed MemAvailable or CmaFree line fails closed to 0, and a failed parse gets no credit.
    let credit = if bad { 0 } else { gpu_reclaim_credit_kb(text) };
    let avail = avail.map(|kb| {
        let free = kb.saturating_sub(cma);
        // Without a credit the value stays as before. With one, the sum never exceeds MemTotal.
        if credit == 0 { free } else { free.saturating_add(credit).min(total.unwrap_or(u64::MAX).max(free)) }
    });
    (total, avail)
}

fn counter(path: &Path, name: &str) -> Option<u64> {
    fs::read_to_string(path.join(name)).ok()?.trim().parse().ok()
}

// Only inactive file pages that need no writeback can be reclaimed immediately.
// Missing counters give no credit. v1 limits cover descendants, so use the totals.
fn clean_inactive_file(dir: &Path, unified: bool) -> Option<u64> {
    let stat = fs::read_to_string(dir.join("memory.stat")).ok()?;
    let field = |name: &str| {
        let mut fields = stat.lines().map(str::split_whitespace);
        let mut row = fields.find(|parts| parts.clone().next() == Some(name))?;
        let value = row.nth(1)?.parse::<u64>().ok()?;
        row.next().is_none().then_some(value)
    };
    let (inactive, dirty, writeback) = if unified {
        ("inactive_file", "file_dirty", "file_writeback")
    } else {
        ("total_inactive_file", "total_dirty", "total_writeback")
    };
    Some(field(inactive)?.saturating_sub(field(dirty)?.saturating_add(field(writeback)?)))
}

// A container may expose host meminfo even when an ancestor limits the process. Each limit
// must use its own usage counter, including siblings. A namespaced mount can start at the leaf.
fn cgroup_room(proc_root: &Path, sysfs_root: &Path) -> Option<u64> {
    let groups = fs::read_to_string(proc_root.join("self/cgroup")).ok()?;
    let root = sysfs_root.join("fs/cgroup");
    let mut room = None;
    for line in groups.lines() {
        let Some((id, rest)) = line.split_once(':') else { continue };
        let Some((controllers, path)) = rest.split_once(':') else { continue };
        let unified = id == "0" && controllers.is_empty();
        let (base, limit, usage) = if unified {
            (root.clone(), "memory.max", "memory.current")
        } else if controllers.split(',').any(|c| c == "memory") {
            (root.join("memory"), "memory.limit_in_bytes", "memory.usage_in_bytes")
        } else {
            continue;
        };
        let relative = Path::new(path.trim_start_matches('/'));
        let mut dir = base.clone();
        if relative.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
            dir.push(relative);
        }
        loop {
            if let Some(max) = counter(&dir, limit) {
                // An unreadable usage counter is not evidence that the group is empty.
                let free = counter(&dir, usage).map_or(0, |used| {
                    let reclaimable = clean_inactive_file(&dir, unified).unwrap_or(0);
                    max.saturating_sub(used.saturating_sub(reclaimable))
                });
                room = Some(room.unwrap_or(free).min(free));
            }
            if dir == base || !dir.pop() {
                break;
            }
        }
    }
    room
}

// Match HostPressureReader::ProbeDrm: use the largest GTT, never add cards or count a
// connector. Both counters must be present before VRAM can contribute capacity.
fn gpu_room(sysfs_root: &Path) -> Option<u64> {
    fs::read_dir(sysfs_root.join("class/drm")).ok()?.filter_map(|entry| {
        let card = entry.ok()?;
        card.file_name().to_str()?.strip_prefix("card")?.parse::<u32>().ok()?;
        let dev = card.path().join("device");
        let total = counter(&dev, "mem_info_gtt_total").filter(|&n| n != 0)?;
        // A missing use reading must not remove a known capacity ceiling.
        let used = counter(&dev, "mem_info_gtt_used").unwrap_or(total);
        let (vram, busy) = counter(&dev, "mem_info_vram_total")
            .zip(counter(&dev, "mem_info_vram_used")).unwrap_or_default();
        let free = (total as u128 + vram as u128).saturating_sub(used as u128 + busy as u128);
        Some((total, u64::try_from(free).unwrap_or(u64::MAX)))
    }).max().map(|(_, free)| free)
}

/// Probe host memory from `<proc_root>/meminfo` and `<sysfs_root>/class/kfd/kfd/topology/nodes`.
pub fn probe_host(proc_root: &Path, sysfs_root: &Path) -> HostMemory {
    let (mem_total_kb, mem_available_kb) =
        fs::read_to_string(proc_root.join("meminfo")).map(|t| parse_meminfo(&t)).unwrap_or((None, None));
    let kfd_gfx = rocm_setup::kfd_gfx_targets(sysfs_root);
    let class = classify_mem_kb(mem_total_kb);
    cap_host(HostMemory { mem_total_kb, mem_available_kb, hard_cap_kb: None, kfd_gfx, class }, proc_root, sysfs_root)
}

#[cfg(test)]
thread_local! {
    pub(super) static CAP_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn cap_host(host: HostMemory, proc_root: &Path, sysfs_root: &Path) -> HostMemory {
    #[cfg(test)]
    CAP_PROBES.set(CAP_PROBES.get() + 1);
    // Setup derives its GTT target from physical RAM, not current device headroom.
    let hard_cap_kb = [cgroup_room(proc_root, sysfs_root), gpu_room(sysfs_root)]
        .into_iter().flatten().map(|bytes| bytes / 1024).chain(host.hard_cap_kb).min();
    let mem_available_kb = host.mem_available_kb.into_iter().chain(hard_cap_kb).min();
    HostMemory { mem_available_kb, hard_cap_kb, ..host }
}

/// Compute checkpoint weight footprint and n-gram PLE table size on disk using the active `CRUCIBLE_COMPACT_STATE`
/// and `CRUCIBLE_QSA_KV_QUANT` environment settings (`CRUCIBLE_EXACT=1` forces FP16 KV).
pub fn measure_checkpoint(checkpoint: &Path) -> CheckpointFootprint {
    let window = detect_family(checkpoint).caps().default_mtp_window;
    measure_checkpoint_for_window(checkpoint, window, None, MoeFit::resolve(None, None, false)).0
}

pub(super) fn measure_checkpoint_for_window(
    checkpoint: &Path,
    window: i64,
    dtype: Option<&str>,
    moe: MoeFit,
) -> (CheckpointFootprint, SlotStorage, MoeFit) {
    measure_checkpoint_for_run(checkpoint, window, dtype, moe, false, None)
        .expect("default checkpoint measurement cannot fail")
}

pub(super) fn measure_checkpoint_for_run(
    checkpoint: &Path,
    window: i64,
    dtype: Option<&str>,
    moe: MoeFit,
    vision: bool,
    expert_stream: Option<&Dsv41ExpertStream>,
) -> Result<(CheckpointFootprint, SlotStorage, MoeFit), String> {
    let compact = std::env::var("CRUCIBLE_COMPACT_STATE").ok().as_deref() != Some("0");
    let exact = std::env::var("CRUCIBLE_EXACT").ok();
    let env_kv = std::env::var("CRUCIBLE_QSA_KV_QUANT").ok();
    let kv_layout = KvCacheLayout::resolve(exact.as_deref(), dtype.or(env_kv.as_deref()));
    let pool = std::env::var("CRUCIBLE_QSA_POOL_BF16").unwrap_or_default();
    let span = std::env::var("CRUCIBLE_SPEC_SPAN").unwrap_or_default();
    let head_screen = std::env::var("CRUCIBLE_HEAD_SCREEN").unwrap_or_default();
    let (mut fp, storage, pack) = measure_storage(
        checkpoint,
        compact,
        window,
        StorageModes {
            exact: exact.as_deref() == Some("1"),
            pool: &pool,
            head_screen: &head_screen,
            vision,
            expert_stream,
        },
        kv_layout,
        pending_rows(&span),
    )?;
    // Resolve the working geometry once, before both the recommendation and the explicit layout check.
    if let (Some(cfg), Some(k)) = (&mut fp.glm5next_config, moe.top_k) {
        if cfg.n_routed_experts > 0 && cfg.num_experts_per_tok > 0 {
            cfg.num_experts_per_tok = k;
        }
    }
    Ok((fp, storage, MoeFit { pack, ..moe }))
}

/// Same as [`measure_checkpoint`], with deterministic switches for host tests.
pub fn measure_checkpoint_with(checkpoint: &Path, compact: bool) -> CheckpointFootprint {
    measure_checkpoint_with_kv(checkpoint, compact, KvCacheLayout::Fp16)
}

pub fn measure_checkpoint_with_kv(checkpoint: &Path, compact: bool, kv_layout: KvCacheLayout) -> CheckpointFootprint {
    let window = detect_family(checkpoint).caps().default_mtp_window;
    let modes = StorageModes { exact: false, pool: "auto", head_screen: "auto", vision: false, expert_stream: None };
    measure_storage(checkpoint, compact, window, modes, kv_layout, 8)
        .expect("default checkpoint measurement cannot fail")
        .0
}

/// True when `name` is a single or sharded PLE n-gram sidecar (`ngram_embedding.safetensors` or
/// `ngram_embedding-*.safetensors`).
pub fn is_ple_sidecar_name(name: &str) -> bool {
    name == "ngram_embedding.safetensors"
        || (name.starts_with("ngram_embedding-")
            && name.ends_with(".safetensors")
            && name.len() > "ngram_embedding-.safetensors".len())
}

/// Returns total byte size of PLE sidecar file(s) in `checkpoint`, or `None` when none exist.
pub fn ple_sidecar_bytes(checkpoint: &Path) -> Option<u64> {
    let single = checkpoint.join("ngram_embedding.safetensors");
    if single.is_file() {
        return Some(fs::metadata(&single).map(|m| m.len()).unwrap_or(QWEN4_PLE_FALLBACK_BYTES));
    }
    let mut found = false;
    let mut total: u64 = 0;
    if let Ok(entries) = fs::read_dir(checkpoint) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("ngram_embedding-")
                && s.ends_with(".safetensors")
                && s.len() > "ngram_embedding-.safetensors".len()
            {
                let path = entry.path();
                if path.is_file() {
                    found = true;
                    total = total.saturating_add(fs::metadata(&path).map(|m| m.len()).unwrap_or(0));
                }
            }
        }
    }
    if found {
        Some(if total > 0 { total } else { QWEN4_PLE_FALLBACK_BYTES })
    } else {
        None
    }
}

pub fn has_ple_sidecar(checkpoint: &Path) -> bool {
    ple_sidecar_bytes(checkpoint).is_some()
}

const INKLING_HEAD: &str = "model.llm.unembed.trellis";

// The device accepts only the Mini engine-order K6 shape. The index alone does not encode K.
fn inkling_screen_shape(path: &Path) -> Option<bool> {
    let (_, header) = super::mtp_fetch::read_safetensors_header(path)?;
    let Some(tensor) = header.get(INKLING_HEAD) else { return Some(false) };
    let Value::List(shape) = tensor.get("shape")? else { return Some(false) };
    Some(
        tensor.get("dtype").and_then(Value::as_str) == Some("I16")
            && matches!(shape.as_slice(), [Value::Int(144), Value::Int(12_568), Value::Int(96)]),
    )
}

/// Read one header at a time. No tensor data, including Engram embedding rows, enters host RAM here.
/// Returns (all counted tensor bytes, main-layer routed-expert tensor bytes).
fn deepseekv41_shard_bytes(
    path: &Path,
    keys: &[&str],
    cfg: &formats::DeepseekV41Config,
    mtp: bool,
    vision: bool,
) -> Option<(u64, u64)> {
    let (_, header) = super::mtp_fetch::read_safetensors_header(path)?;
    let mut total = 0u64;
    let mut routed = 0u64;
    for &key in keys {
        let bytes = memory_fit::deepseekv41_tensor_bytes(cfg, key, header.get(key)?, mtp, vision)?;
        total = total.saturating_add(bytes);
        if deepseekv41_routed_expert_key(key, cfg) {
            routed = routed.saturating_add(bytes);
        }
    }
    Some((total, routed))
}

/// True for a routed-expert weight of one of the main transformer layers (the records the sidecar replaces).
fn deepseekv41_routed_expert_key(key: &str, cfg: &formats::DeepseekV41Config) -> bool {
    let key = key.strip_prefix("model.").unwrap_or(key);
    let Some(rest) = key.strip_prefix("layers.") else { return false };
    let Some((layer, rest)) = rest.split_once('.') else { return false };
    let Ok(layer) = layer.parse::<i64>() else { return false };
    layer >= 0
        && layer < cfg.num_hidden_layers
        && (rest.starts_with("ffn.experts.") || rest.starts_with("mlp.experts."))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Dsv41ExpertStream {
    pub cache_mib: u64,
    pub store_dir: PathBuf,
    pub trace: bool,
    /// Source-weight fingerprint verified by the Rust preflight; passed to the plugin so the
    /// C++ store does not hash the same checkpoint shards again.
    pub fingerprint: Option<String>,
}

/// Parse and validate the DeepSeek-V4.1 expert streaming CLI options. `--dsv41-expert-cache`
/// omitted or 0 disables streaming; a positive value must be at least 512 MiB (matching C++).
pub(super) fn resolve_dsv41_expert_stream(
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

fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn dsv41_file_sha256(path: &Path) -> String {
    let Ok(mut file) = fs::File::open(path) else { return "-".into() };
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut off = 0i64;
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                hash.update(&buf[..n]);
                // Do not leave large source shards in the page cache while hashing for integrity.
                let _ = unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), off, n as i64, libc::POSIX_FADV_DONTNEED)
                };
                off += n as i64;
            }
            Err(_) => return "-".into(),
        }
    }
    hex_digest(&hash.finalize())
}

#[cfg(test)]
thread_local! {
    pub(super) static DSV41_HASH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Bind the sidecar to checkpoint metadata plus source weight content (all direct non-hidden,
/// non-Engram `*.safetensors` shards), matching `engine/model/deepseekv41/expert_store.h` and
/// `tools/build_dsv41_expert_sidecar.py`.
pub(super) fn dsv41_checkpoint_fingerprint(checkpoint: &Path) -> String {
    #[cfg(test)]
    DSV41_HASH_CALLS.set(DSV41_HASH_CALLS.get() + 1);
    let mut files = vec![
        "config.json".to_string(),
        "quantization_config.json".to_string(),
        "model.safetensors.index.json".to_string(),
    ];
    if let Ok(entries) = fs::read_dir(checkpoint) {
        let mut weights = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.')
                || !name.ends_with(".safetensors")
                || memory_fit::is_engram_sidecar(&name)
            {
                continue;
            }
            if fs::metadata(entry.path()).map(|m| m.is_file()).unwrap_or(false) {
                weights.push(name);
            }
        }
        weights.sort();
        files.extend(weights);
    }
    let mut text = String::new();
    for name in &files {
        text.push_str(&format!("{name}:{}\n", dsv41_file_sha256(&checkpoint.join(name))));
    }
    hex_digest(&Sha256::digest(text.as_bytes()))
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
struct Dsv41ExpertSidecarAccounting {
    cache_bytes: u64,
    staging_bytes: u64,
    declared_fingerprint: String,
}

/// Fail closed when the sidecar directory, manifest or checkpoint fingerprint cannot be used.
/// Returns the verified source-weight fingerprint for forwarding to the plugin.
pub(super) fn validate_dsv41_expert_stream(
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
    if layout.declared_fingerprint != dsv41_checkpoint_fingerprint(checkpoint) {
        return Err(format!("{}: fingerprint does not match the checkpoint", stream.store_dir.display()));
    }
    Ok(layout)
}

/// Auto-fit needs only sizes. A manifest fingerprint is a claim, never a source of trust.
/// After admission, check it against the verified digest on every subsequent layout pass.
fn dsv41_expert_sidecar_layout(
    cfg: &formats::DeepseekV41Config,
    stream: &Dsv41ExpertStream,
) -> Result<Dsv41ExpertSidecarAccounting, String> {
    let store = &stream.store_dir;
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
    let manifest = store.join("manifest.tsv");
    let (mut manifest_file, manifest_meta) = open_dsv41_sidecar_regular(&manifest)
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
    let mut meta = BTreeMap::<&str, &str>::new();
    let mut saw_columns = false;
    let mut rows = 0u64;
    let mut max_record = 0u64;
    let mut seen = vec![false; total_experts as usize];
    let mut record_spans = Vec::with_capacity(total_experts as usize);
    let mut layer_lengths = vec![Vec::<u64>::new(); layers as usize];
    let in_dims = [hidden, inter, hidden];
    let out_dims = [inter, hidden, inter];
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
            let expect = |key: &str| {
                meta.get(key).ok_or_else(|| format!("{}: missing metadata {key}", manifest.display()))
            };
            let cols = line.split('\t').collect::<Vec<_>>();
            let expected_cols = [
                "layer", "expert", "offset", "length", "w1_k", "w1_tiles_off", "w1_tiles_bytes",
                "w1_in_off", "w1_in_bytes", "w1_out_off", "w1_out_bytes", "w2_k", "w2_tiles_off",
                "w2_tiles_bytes", "w2_in_off", "w2_in_bytes", "w2_out_off", "w2_out_bytes", "w3_k",
                "w3_tiles_off", "w3_tiles_bytes", "w3_in_off", "w3_in_bytes", "w3_out_off",
                "w3_out_bytes", "sha256",
            ];
            let declared_fingerprint = *expect("checkpoint_fingerprint")?;
            if meta.len() != 7
                || *expect("format")? != "crucible-dsv41-expert-sidecar"
                || *expect("version")? != "3"
                || parse_u64_field(expect("layers")?, "layers")? != layers
                || parse_u64_field(expect("experts")?, "experts")? != experts
                || parse_u64_field(expect("hidden")?, "hidden")? != hidden
                || parse_u64_field(expect("inter")?, "inter")? != inter
                || !dsv41_is_lower_hex_sha256(declared_fingerprint)
                || stream.fingerprint.as_deref().is_some_and(|fp| fp != declared_fingerprint)
                || cols.as_slice() != expected_cols
            {
                return Err(format!("{}: metadata or column header does not match the checkpoint", manifest.display()));
            }
            saw_columns = true;
            continue;
        }
        let f = line.split('\t').collect::<Vec<_>>();
        if f.len() != 26 {
            return Err(format!("{}: bad manifest row ({} fields)", manifest.display(), f.len()));
        }
        let layer = f[0].parse::<u64>().map_err(|_| "bad manifest layer".to_string())?;
        let expert = f[1].parse::<u64>().map_err(|_| "bad manifest expert".to_string())?;
        if layer >= layers || expert >= experts {
            return Err(format!("{}: layer/expert out of range", manifest.display()));
        }
        let slot = (layer * experts + expert) as usize;
        if seen[slot] {
            return Err(format!("{}: duplicate manifest row", manifest.display()));
        }
        seen[slot] = true;
        let offset = parse_u64_field(f[2], "offset")?;
        let length = parse_u64_field(f[3], "length")?;
        if length == 0 || offset % 4096 != 0 || length % 4096 != 0 {
            return Err(format!("{}: unaligned manifest record", manifest.display()));
        }
        if offset > bin_meta.len() || length > bin_meta.len() - offset {
            return Err(format!("{}: manifest record lies outside experts.bin", manifest.display()));
        }
        if !dsv41_is_lower_hex_sha256(f[25]) {
            return Err(format!("{}: invalid record digest in manifest", manifest.display()));
        }
        record_spans.push((offset, offset + length));
        layer_lengths[layer as usize].push(length);
        let mut spans = Vec::with_capacity(9);
        for p in 0..3usize {
            let b = 4 + p * 7;
            let k = parse_u64_field(f[b], "k")?;
            let tile_dwords = dsv41_tile_dwords(k)
                .ok_or_else(|| format!("{}: invalid EXL3 k in manifest", manifest.display()))?;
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
        spans.sort_unstable();
        for pair in spans.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(format!("{}: overlapping manifest sections", manifest.display()));
            }
        }
        rows += 1;
        max_record = max_record.max(length);
    }
    if !saw_columns {
        return Err(format!("{}: missing manifest header", manifest.display()));
    }
    if rows != total_experts {
        return Err(format!("{}: manifest has {rows} of {total_experts} experts", manifest.display()));
    }
    record_spans.sort_unstable();
    for pair in record_spans.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(format!("{}: overlapping manifest records", manifest.display()));
        }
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

struct StorageModes<'a> {
    exact: bool,
    pool: &'a str,
    head_screen: &'a str,
    vision: bool,
    expert_stream: Option<&'a Dsv41ExpertStream>,
}

fn measure_storage(
    checkpoint: &Path,
    compact: bool,
    window: i64,
    StorageModes { exact, pool, head_screen, vision, expert_stream }: StorageModes<'_>,
    kv_layout: KvCacheLayout,
    pending_rows: u64,
) -> Result<(CheckpointFootprint, SlotStorage, MoePack), String> {
    let family = detect_family(checkpoint);
    let caps = family.caps();
    let is_qwen4_dense = family == FamilyId::Qwen4Dense;
    let is_qwen4 = family.is_qwen4();
    let is_inkling2 = family == FamilyId::Inkling;
    let inkling2_config = if is_inkling2 { formats::inkling2_config(checkpoint).ok() } else { None };
    let is_muse_glimmer = family == FamilyId::MuseGlimmer;
    let muse_glimmer_config = if is_muse_glimmer { formats::muse_glimmer_config(checkpoint).ok() } else { None };
    let is_glm5next = family == FamilyId::Glm;
    let mut glm5next_config = if is_glm5next { formats::glm5next_config(checkpoint).ok() } else { None };
    let is_deepseekv41 = family == FamilyId::DeepseekV41;
    let deepseekv41_config = if is_deepseekv41 { formats::deepseekv41_config(checkpoint).ok() } else { None };
    // Only families with a PLE n-gram table charge PLE sidecar bytes.
    let ple_bytes = if caps.has_ple_table { ple_sidecar_bytes(checkpoint).unwrap_or(0) } else { 0 };

    let mut weights_bytes: u64 = 0;
    let mut routed_expert_bytes: u64 = 0;
    let mut counted_mtp = false;
    let mut counted_mtp4 = false;
    let mut counted_vision_k6 = false;
    let mut has_mtp = false;
    let mut exl3 = false;
    let check_inkling_head = is_inkling2 && !exact && head_screen != "0";
    let mut inkling_exl3_head = false;
    let mut pack = MoePack::default();
    let index_path = checkpoint.join("model.safetensors.index.json");
    if let Ok(text) = fs::read_to_string(&index_path) {
        if let Ok(doc) = pyjson::loads(&text) {
            if let Some(Value::Dict(wm)) = doc.get("weight_map") {
                // CheckpointIsNativeFp8Bf16 uses the trunk, not the optional MTP sidecar.
                exl3 = wm.contains_key("model.language_model.layers.0.linear_attn.in_proj_qkv.trellis");
                pack.native_fp8 =
                    !exl3 && wm.contains_key("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
                pack.mtp_fp8 = !wm.contains_key("mtp.layers.0.self_attn.q_proj.trellis")
                    && (wm.contains_key("mtp.layers.0.self_attn.q_proj.weight")
                        || wm.contains_key("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"));
                let mut shards = BTreeMap::<&str, Vec<&str>>::new();
                let mut rank_shards = BTreeSet::new();
                let mut projections = 0u64;
                for (k, v) in wm {
                    if k.starts_with("mtp.") {
                        has_mtp = true;
                    }
                    if let Some(name) = v.as_str() {
                        if !name.contains("..") && !name.contains('/') {
                            if is_deepseekv41 && memory_fit::is_engram_sidecar(name) {
                                if let Some(cfg) = &deepseekv41_config {
                                    projections = projections.saturating_add(memory_fit::engram_projection_bytes(k, cfg));
                                }
                                continue;
                            }
                            if name == "mtp.safetensors" {
                                counted_mtp = true;
                            } else if name == "mtp4.safetensors" {
                                counted_mtp4 = true;
                            } else if name == "vision_k6.safetensors" {
                                counted_vision_k6 = true;
                            }
                            if check_inkling_head && k == INKLING_HEAD {
                                // Reserve conservatively when only the index is present during preflight.
                                inkling_exl3_head = inkling_screen_shape(&checkpoint.join(name)).unwrap_or(true);
                            }
                            if is_glm5next && super::glm5next_fit::is_kda_projection(k) {
                                rank_shards.insert(name);
                            }
                            let keys = shards.entry(name).or_default();
                            if is_deepseekv41 {
                                keys.push(k);
                            }
                        }
                    }
                }
                if let Some(cfg) = &mut glm5next_config {
                    for name in rank_shards {
                        if let Some(rank) = super::glm5next_fit::kda_rank(&checkpoint.join(name)) {
                            cfg.max_kda_rank = cfg.max_kda_rank.max(rank);
                        }
                    }
                }
                for (shard, keys) in shards {
                    let path = checkpoint.join(shard);
                    let mut device_bytes = None;
                    if let Some(cfg) = &deepseekv41_config {
                        let mtp = window != 0 && cfg.num_nextn_predict_layers > 0;
                        if let Some((total, routed)) =
                            deepseekv41_shard_bytes(&path, &keys, cfg, mtp, vision && cfg.has_vision)
                        {
                            device_bytes = Some(total);
                            routed_expert_bytes = routed_expert_bytes.saturating_add(routed);
                        } else if expert_stream.is_some() {
                            return Err(format!(
                                "DeepSeek-V4.1 expert streaming cannot account for unreadable shard header {}",
                                path.display()
                            ));
                        }
                    }
                    // Keep the file-size fallback for other families and incomplete or unreadable headers.
                    if let Some(bytes) = device_bytes.or_else(|| fs::metadata(path).ok().map(|m| m.len())) {
                        weights_bytes = weights_bytes.saturating_add(bytes);
                    }
                }
                if weights_bytes != 0 {
                    weights_bytes = weights_bytes.saturating_add(projections);
                }
            }
            if weights_bytes == 0 {
                if let Some(Value::Int(total)) = doc.get("metadata").and_then(|m| m.get("total_size")) {
                    if *total > 0 {
                        weights_bytes = *total as u64;
                    }
                }
            }
        }
    }
    // ResolveQsaPoolBf16: exact mode wins. Unknown formats retain a conservative FP32 budget.
    let pool_bf16 = !exact && (pool == "1" || (matches!(pool, "" | "auto") && exl3));
    let eff_kv = if exact || is_qwen4_dense { KvCacheLayout::Fp16 } else { kv_layout };
    let storage = SlotStorage { pending_rows, compact, pool_bf16, window, kv_layout: eff_kv, has_mtp };
    let slot_256k_bytes = match family {
        FamilyId::DeepseekV41 => deepseekv41_config
            .as_ref()
            .map(|cfg| memory_fit::deepseekv41_stream_bytes(cfg, CTX_DEFAULT, window != 0 && cfg.num_nextn_predict_layers > 0))
            .unwrap_or_else(|| {
                let d = formats::DeepseekV41Config::flash_41(false);
                memory_fit::deepseekv41_stream_bytes(&d, CTX_DEFAULT, true)
            }),
        FamilyId::Glm => glm5next_config
            .as_ref()
            .map(|cfg| memory_fit::glm5next_stream_bytes(cfg, CTX_DEFAULT, window != 0 && cfg.num_nextn_predict_layers > 0))
            .unwrap_or_else(|| {
                let d = formats::Glm5NextConfig::flash_53(true);
                memory_fit::glm5next_stream_bytes(&d, CTX_DEFAULT, window != 0)
            }),
        FamilyId::MuseGlimmer => muse_glimmer_config
            .as_ref()
            .map(|cfg| memory_fit::muse_glimmer_stream_bytes(cfg, CTX_DEFAULT))
            .unwrap_or_else(|| {
                let d = formats::MuseGlimmerConfig::model_15_30b();
                memory_fit::muse_glimmer_stream_bytes(&d, CTX_DEFAULT)
            }),
        FamilyId::Qwen4Dense => formats::qwen4_dense_config(checkpoint)
            .map(|cfg| storage.dense_slot_bytes(&cfg, CTX_DEFAULT, CTX_DEFAULT))
            .unwrap_or_else(|_| storage.moe_slot_bytes(true)),
        _ => storage.moe_slot_bytes(is_qwen4),
    };
    if weights_bytes == 0 {
        if let Ok(entries) = fs::read_dir(checkpoint) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.ends_with(".safetensors")
                    && !is_ple_sidecar_name(&s)
                    && !(is_deepseekv41 && memory_fit::is_engram_sidecar(&s))
                    && (vision || s != "vision_k6.safetensors")
                {
                    if check_inkling_head && !inkling_exl3_head {
                        inkling_exl3_head = inkling_screen_shape(&entry.path()).unwrap_or(false);
                    }
                    // Follow symlinks (HF hub snapshots symlink to ../../blobs/<oid>).
                    if let Ok(meta) = fs::metadata(entry.path()) {
                        weights_bytes = weights_bytes.saturating_add(meta.len());
                    }
                }
            }
        }
    } else {
        if !counted_mtp {
            // Standalone mtp.safetensors (DSpark drafter, ~606 MiB) sits outside model.safetensors.index.json.
            if let Ok(meta) = fs::metadata(checkpoint.join("mtp.safetensors")) {
                weights_bytes = weights_bytes.saturating_add(meta.len());
            }
        }
        if !counted_mtp4 {
            // Standalone mtp4.safetensors (official Dec 7 1207 BF16/FP8 MTP sidecar, ~912 MiB) sits outside index.json.
            if let Ok(meta) = fs::metadata(checkpoint.join("mtp4.safetensors")) {
                weights_bytes = weights_bytes.saturating_add(meta.len());
            }
        }
        if vision && !counted_vision_k6 && caps.kv_pool == KvPoolKind::QsaPaged {
            // Standalone vision_k6.safetensors (~310 MiB) sits outside model.safetensors.index.json when added as a sidecar.
            if let Ok(meta) = fs::metadata(checkpoint.join("vision_k6.safetensors")) {
                weights_bytes = weights_bytes.saturating_add(meta.len());
            }
        }
    }
    let head_screen_on = !exact && head_screen != "0" && exl3 && caps.kv_pool == KvPoolKind::QsaPaged && !is_qwen4_dense;
    // Inkling stores the padded projection, not just the 200,058 valid output scores.
    let head_screen_bytes = if inkling_exl3_head {
        head_screen_total_bytes(2304, 201_088)
    } else if head_screen_on {
        head_screen_total_bytes(if is_qwen4 { 2048 } else { 2560 }, 248_320)
    } else {
        0
    };
    if is_deepseekv41 {
        if let Some(stream) = expert_stream {
            let cfg = deepseekv41_config
                .as_ref()
                .ok_or_else(|| "DeepSeek-V4.1 expert streaming needs a readable config.json".to_string())?;
            let sidecar = dsv41_expert_sidecar_layout(cfg, stream)?;
            if routed_expert_bytes == 0 {
                return Err(
                    "DeepSeek-V4.1 expert streaming found no main-layer routed-expert tensors in the checkpoint index"
                        .into(),
                );
            }
            // Replace the exact counted safetensors device bytes (not the padded sidecar file size)
            // and charge the UMA cache plus both 4 KiB-padded pinned staging buffers.
            weights_bytes = weights_bytes
                .saturating_sub(routed_expert_bytes)
                .saturating_add(sidecar.cache_bytes)
                .saturating_add(sidecar.staging_bytes);
        }
    }
    let footprint = CheckpointFootprint {
        weights_bytes,
        ple_bytes,
        head_screen_bytes,
        family,
        inkling2_config,
        muse_glimmer_config,
        glm5next_config,
        deepseekv41_config,
        slot_256k_bytes,
        mtp_window: window,
    };
    pack.mtp_fp8 |= counted_mtp4 || checkpoint.join("mtp4.safetensors").is_file();
    Ok((footprint, storage, pack))
}

fn budget_bytes(host: &HostMemory, reclaim_kb: u64) -> Option<u64> {
    let available = match (host.mem_total_kb, host.mem_available_kb) {
        (Some(_), Some(kb)) if kb > 0 => Some(kb.saturating_add(reclaim_kb)),
        _ => host.mem_available_kb,
    };
    [host.mem_total_kb, available, host.hard_cap_kb].into_iter().flatten().min().map(|kb| kb.saturating_mul(1024))
}

/// Return the effective UMA budget for `family` using its configured host cache reclaim allowance.
pub fn budget_for_family(host: &HostMemory, family: FamilyId) -> Option<u64> {
    budget_bytes(host, family.caps().budget_reclaim_gib * KIB_PER_GIB)
}

/// QSA and Inkling planning, the PLE margin and final admission share one host cache allowance.
pub fn effective_budget_bytes(host: &HostMemory) -> Option<u64> {
    budget_for_family(host, FamilyId::Qwen4Moe)
}

#[cfg(test)]
fn admission_budget_bytes(host: &HostMemory) -> Option<u64> {
    budget_bytes(host, 0)
}

pub fn reserve_mib_for_class(class: MemoryClass) -> i64 {
    match class {
        MemoryClass::Full128G | MemoryClass::Unknown => HOST_RESERVE_MIB_DEFAULT,
        MemoryClass::Mid96G => 8192,
        MemoryClass::Low64G | MemoryClass::Small => 6144,
    }
}

/// Stage 2 can resize static slots, but both --fit modes use the same paged pool.
#[derive(Clone, Copy, Default)]
pub(super) struct QsaLayout {
    pub streams: i64,
    pub ctx: i64,
    pub short_streams: i64,
    pub short_ctx: i64,
    pub static_backend: bool,
    pub kv_min_segments: u64,
    pub cache_mib: i64,
    pub reserve_mib: i64,
    pub ple_host_active: bool,
    pub vision: bool,
}

#[derive(Clone, Copy)]
pub(super) struct UmaBudget {
    pub weights: u64,
    pub state_and_scratch: u64,
    pub kv: u64,
    pub kv_label: &'static str,
    pub cache: u64,
    pub reserve: u64,
}

impl UmaBudget {
    pub fn device(self) -> u64 {
        self.weights.saturating_add(self.state_and_scratch).saturating_add(self.kv)
    }

    pub fn total(self) -> u64 {
        self.device().saturating_add(self.cache).saturating_add(self.reserve)
    }

    pub fn refusal(self, layout: &str, budget: u64) -> String {
        let gib = |bytes: u64| bytes as f64 / BYTES_PER_GIB as f64;
        format!(
            "{layout} needs {:.1} GiB, exceeding {:.1} GiB budget. Admission estimate: weights {:.1} GiB, \
             {} {:.1} GiB, state and scratch {:.1} GiB, cache {} MiB, reserve {} MiB.",
            gib(self.total()), gib(budget), gib(self.weights), self.kv_label, gib(self.kv),
            gib(self.state_and_scratch), self.cache / BYTES_PER_MIB, self.reserve / BYTES_PER_MIB,
        )
    }
}

fn paged_qsa_bytes(
    fp: &CheckpointFootprint,
    dense: Option<&formats::Qwen4DenseConfig>,
    storage: SlotStorage,
    streams: u64,
    ctx: u64,
    min_segments: u64,
    private: u64,
) -> (u64, u64, &'static str) {
    // A dense checkpoint can have a wider KV projection than the two-head MoE layout.
    let (layers, dim, page) = match dense {
        Some(cfg) => {
            let layers = cfg.qsa_layer_count() as u64;
            let dim = cfg.indexer_head_dim as u64;
            let width = (cfg.num_key_value_heads as u64).saturating_mul(cfg.head_dim as u64);
            let blocks = QWEN4_UNIFIED_KV_PAGE_TOKENS.div_ceil(cfg.indexer_compress_ratio as u64);
            let kv = width.saturating_mul(4 * QWEN4_UNIFIED_KV_PAGE_TOKENS);
            let pool = blocks * dim * if storage.pool_bf16 { 2 } else { 4 };
            (layers, dim, layers.saturating_mul(kv.saturating_add(pool)))
        }
        None => {
            let layers = if fp.family.is_qwen4() { 10 } else { 12 };
            let dim = if fp.family == FamilyId::Qwen4Dense { 256 } else { 128 };
            let page = qwen4_unified_kv_page_bytes(layers, dim, storage.kv_layout, storage.pool_bf16);
            (layers, dim, page)
        }
    };
    let segment = page.saturating_mul(QWEN4_UNIFIED_KV_PAGES_PER_SEGMENT);
    let required = ctx.div_ceil(QWEN4_UNIFIED_KV_PAGE_TOKENS * QWEN4_UNIFIED_KV_PAGES_PER_SEGMENT);
    let floor = if min_segments == 0 { QWEN4_UNIFIED_KV_MIN_SEGMENTS } else { min_segments };
    // SequenceState keeps raw rings even with non-compact MTP. QsaUnifiedKvSlab owns one overflow
    // page and a page map per slot, plus one staging page and three segment tables per layer.
    let raw = layers * 16 * dim * 4;
    let page_map = (ctx.div_ceil(QWEN4_UNIFIED_KV_PAGE_TOKENS) + 2) * 4;
    let tables = layers * 3 * (QWEN4_UNIFIED_KV_MAX_SEGMENTS + 1) * 8;
    let slot = private.saturating_add(raw).saturating_add(page).saturating_add(page_map);
    let state = streams.saturating_mul(slot).saturating_add(page).saturating_add(tables);
    let label = if floor > required { "shared KV pool (segment floor)" } else { "shared KV pool (1x ctx)" };
    (state, required.max(floor).saturating_mul(segment), label)
}

impl QsaLayout {
    pub fn budget(self, checkpoint: &Path, fp: &CheckpointFootprint, storage: SlotStorage, moe: MoeFit) -> UmaBudget {
        let streams = self.streams.max(1) as u64;
        let ctx = self.ctx.clamp(1, crate::rope::ROPE_MAX_POSITIONS);
        let is_qwen4 = fp.family.is_qwen4();
        let is_qwen4_dense = fp.family == FamilyId::Qwen4Dense;
        let dense = if is_qwen4_dense { formats::qwen4_dense_config(checkpoint).ok() } else { None };
        let private = |rows| match &dense {
            Some(cfg) => {
                let mtp = if storage.has_mtp { mtp_rows(ctx, storage.window).min(rows) } else { 0 };
                cfg.private_slot_bytes(storage.pool_bf16, storage.compact, mtp)
            }
            None => storage.private_slot_bytes(is_qwen4, rows, ctx),
        };
        let mut state = fp.head_screen_bytes
            .saturating_add(if is_qwen4_dense { 0 } else { moe.stage_bytes(is_qwen4) })
            .saturating_add(if self.vision { QWEN_VISION_SCRATCH_BYTES } else { 0 });
        let (kv, kv_label) = if self.static_backend || self.short_streams > 0 {
            let short = self.short_streams.clamp(0, self.streams.max(1)) as u64;
            let full = streams - short;
            let sc = self.short_ctx.clamp(0, ctx) + crate::sched::batch::PASS_ROWS;
            let trunk = |rows| match &dense {
                Some(cfg) => cfg.trunk_bytes(rows, storage.pool_bf16, storage.compact),
                None => storage.trunk_bytes(is_qwen4, rows),
            };
            let slots = |a: u64, b: u64| full.saturating_mul(a).saturating_add(short.saturating_mul(b));
            state = state.saturating_add(slots(private(ctx), private(sc)));
            (slots(trunk(ctx), trunk(sc)), "static KV")
        } else {
            let (slots, pool, label) = paged_qsa_bytes(
                fp, dense.as_ref(), storage, streams, ctx as u64, self.kv_min_segments, private(ctx),
            );
            state = state.saturating_add(slots);
            (pool, label)
        };
        let ple = if !fp.family.caps().has_ple_table || self.ple_host_active { 0 } else { fp.ple_bytes };
        UmaBudget {
            weights: fp.weights_bytes.saturating_add(ple), state_and_scratch: state, kv, kv_label,
            cache: (self.cache_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB),
            reserve: (self.reserve_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB),
        }
    }
}

/// Outcome of the shared startup vision UMA check used on direct `crucible-server`, `--no-auto-fit`, and `--serial`.
pub(super) enum VisionUmaOutcome {
    /// Vision fits in UMA (or checkpoint has no measurable weights / host memory budget is unknown).
    Fit,
    /// Vision exceeds UMA while text-only fits (safe to degrade to text-only in `VisionMode::Auto`).
    DegradeToText(String),
    /// Vision exceeds UMA and text-only also exceeds UMA (refuse without logging text-only degradation).
    Refuse(String),
}

pub(super) struct ServeVisionCheck<'a> {
    pub checkpoint: &'a Path,
    pub host: &'a HostMemory,
    pub mtp_window: i64,
    pub kv_cache_dtype: Option<&'a str>,
    pub moe_base: MoeFit,
    pub ple_host_active: bool,
    pub static_backend: bool,
    pub streams: i64,
    pub ctx: i64,
    pub short_streams: i64,
    pub short_ctx: i64,
    pub cache_mib: i64,
    pub reserve_override_mib: Option<i64>,
    pub kv_min_segments: u64,
    pub expert_stream: Option<&'a Dsv41ExpertStream>,
}

// GLM and DeepSeek include a two-segment minimum in their layout functions. Replace it once.
// QSA prices the selected floor directly, including a one-segment override.
pub(super) fn kv_floor_delta(fp: &CheckpointFootprint, ctx: i64, segments: u64) -> i64 {
    use super::glm5next_fit as glm;
    if segments == 0 || matches!(fp.family, FamilyId::Inkling | FamilyId::MuseGlimmer | FamilyId::Hy4) {
        return 0;
    }
    let ctx = ctx.max(0) as u64;
    let pooled = |page_tokens: u64, pages: u64, default: u64, bytes: u64| {
        let required = ctx.div_ceil(page_tokens * pages);
        let delta = required.max(segments) as i64 - required.max(default) as i64;
        delta.saturating_mul(i64::try_from(bytes).unwrap_or(i64::MAX))
    };
    if let Some(cfg) = &fp.deepseekv41_config {
        let pages = memory_fit::DEEPSEEKV41_KV_PAGES_PER_SEGMENT;
        return pooled(
            memory_fit::DEEPSEEKV41_KV_PAGE_TOKENS, pages, memory_fit::DEEPSEEKV41_KV_MIN_SEGMENTS,
            memory_fit::deepseekv41_segment_alloc_bytes(cfg, pages),
        );
    }
    if let Some(cfg) = &fp.glm5next_config {
        let pages = glm::KV_PAGES_PER_SEGMENT;
        return pooled(glm::KV_PAGE_TOKENS, pages, glm::KV_MIN_SEGMENTS, glm::segment_alloc_bytes(cfg, pages));
    }
    0
}

/// Shared UMA fit check for vision-enabled startup on Qwen4, Flash-Next, GLM-5.3-Flash, and DeepSeek-V4.1-Flash.
pub(super) fn check_serve_vision_uma(req: &ServeVisionCheck<'_>) -> VisionUmaOutcome {
    check_serve_uma(req, true)
}

/// Shared UMA fit check for text-only startup on direct `crucible-server`, `--no-auto-fit`, and `--serial`.
pub(super) fn check_serve_text_uma(req: &ServeVisionCheck<'_>) -> VisionUmaOutcome {
    check_serve_uma(req, false)
}

fn check_serve_uma(req: &ServeVisionCheck<'_>, vision: bool) -> VisionUmaOutcome {
    let (fp, storage, moe) = match measure_checkpoint_for_run(
        req.checkpoint,
        req.mtp_window,
        req.kv_cache_dtype,
        req.moe_base,
        vision,
        req.expert_stream,
    ) {
        Ok(v) => v,
        Err(msg) => return VisionUmaOutcome::Refuse(msg),
    };
    if fp.weights_bytes == 0 || fp.family == FamilyId::Hy4 {
        return VisionUmaOutcome::Fit;
    }
    let delta = kv_floor_delta(&fp, req.ctx, req.kv_min_segments);
    let eff_streams = req.streams.max(1);
    let short = req.short_streams.clamp(0, eff_streams);
    let full = eff_streams - short;
    let layout = if vision { "layout with vision" } else { "text-only layout" };
    match fp.family {
        FamilyId::Hy4 | FamilyId::NemoChonk => VisionUmaOutcome::Fit,
        FamilyId::Inkling => {
            // Direct and serial starts bypass the default ladder. Check the final split slots too.
            let Some(budget) = budget_for_family(req.host, fp.family) else { return VisionUmaOutcome::Fit };
            let Some(cfg) = &fp.inkling2_config else {
                return VisionUmaOutcome::Refuse("Inkling 2 needs a valid config.json".into());
            };
            let reserve = req.reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(req.host.class));
            let exact = std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1");
            let layout = UmaDefaults {
                class: req.host.class, streams: eff_streams, ctx: req.ctx, short_streams: short,
                short_ctx: req.short_ctx, conversation_cache_mib: req.cache_mib, host_reserve_mib: reserve,
            };
            match layout.inkling_fit(budget, &fp, cfg, moe, exact) {
                Ok(_) => VisionUmaOutcome::Fit,
                Err(need) => VisionUmaOutcome::Refuse(format!(
                    "Inkling 2 UMA memory fit refused: layout needs {:.1} GiB, exceeding {:.1} GiB budget. \
                     Lower --streams, --ctx or --conversation-cache-mib.",
                    need as f64 / BYTES_PER_GIB as f64, budget as f64 / BYTES_PER_GIB as f64,
                )),
            }
        }
        FamilyId::MuseGlimmer => {
            let Some(budget) = budget_for_family(req.host, fp.family) else { return VisionUmaOutcome::Fit };
            let Some(cfg) = &fp.muse_glimmer_config else {
                return VisionUmaOutcome::Refuse("Muse-Glimmer needs a valid config.json".into());
            };
            let reserve_mib = req.reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(req.host.class));
            let reserve_bytes = (reserve_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB);
            match memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
                budget,
                fp.weights_bytes,
                reserve_bytes,
                cfg,
                full,
                req.ctx,
                short,
                req.short_ctx,
                req.cache_mib,
                moe.prefill.unwrap_or(0),
                moe.dflash,
            ) {
                Ok(_) => VisionUmaOutcome::Fit,
                Err(need) => VisionUmaOutcome::Refuse(format!(
                    "Muse-Glimmer UMA memory fit refused: layout needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                     Lower --streams, --ctx or --conversation-cache-mib.",
                    need as f64 / BYTES_PER_GIB as f64,
                    budget as f64 / BYTES_PER_GIB as f64,
                    req.host.class.label(),
                )),
            }
        }
        FamilyId::DeepseekV41 => {
            let (Some(budget), Some(ref cfg)) = (budget_for_family(req.host, fp.family), &fp.deepseekv41_config) else {
                return VisionUmaOutcome::Fit;
            };
            let reserve_mib = req.reserve_override_mib.unwrap_or(DEEPSEEKV41_RESERVE_MIB_128G);
            let reserve_bytes = (reserve_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB).saturating_add_signed(delta);
            let prefill = moe.prefill.unwrap_or(0);
            let include_mtp = req.mtp_window != 0 && cfg.num_nextn_predict_layers > 0;
            let Err(need) = memory_fit::deepseekv41_layout_fits_uma_with_vision(
                budget,
                fp.weights_bytes,
                reserve_bytes,
                cfg,
                full,
                req.ctx,
                short,
                req.short_ctx,
                req.cache_mib,
                prefill,
                include_mtp,
                vision,
            ) else {
                return VisionUmaOutcome::Fit;
            };
            let msg = if vision {
                format!(
                    "DeepSeek-V4.1 UMA memory fit refused: layout with vision needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                     Use --no-vision or lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                    need as f64 / BYTES_PER_GIB as f64,
                    budget as f64 / BYTES_PER_GIB as f64,
                    req.host.class.label()
                )
            } else {
                format!(
                    "DeepSeek-V4.1 UMA memory fit refused: text-only layout needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                     Lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                    need as f64 / BYTES_PER_GIB as f64,
                    budget as f64 / BYTES_PER_GIB as f64,
                    req.host.class.label()
                )
            };
            if !vision {
                return VisionUmaOutcome::Refuse(msg);
            }
            let (fp_txt, _, _) = match measure_checkpoint_for_run(
                req.checkpoint,
                req.mtp_window,
                req.kv_cache_dtype,
                req.moe_base,
                false,
                req.expert_stream,
            ) {
                Ok(v) => v,
                Err(msg) => return VisionUmaOutcome::Refuse(msg),
            };
            if memory_fit::deepseekv41_layout_fits_uma_with_vision(
                budget,
                fp_txt.weights_bytes,
                reserve_bytes,
                cfg,
                full,
                req.ctx,
                short,
                req.short_ctx,
                req.cache_mib,
                prefill,
                include_mtp,
                false,
            )
            .is_ok()
            {
                return VisionUmaOutcome::DegradeToText(msg);
            }
            VisionUmaOutcome::Refuse(msg)
        }
        FamilyId::Glm => {
            let (Some(budget), Some(ref cfg)) = (budget_for_family(req.host, fp.family), &fp.glm5next_config) else {
                return VisionUmaOutcome::Fit;
            };
            let reserve_mib = req.reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(req.host.class));
            let reserve_bytes = (reserve_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB).saturating_add_signed(delta);
            let run = memory_fit::GlmRun {
                prefill: moe.prefill.unwrap_or(0),
                mtp: req.mtp_window != 0,
                vision,
                ..Default::default()
            };
            let Err(need) = memory_fit::glm5next_layout_fits_uma(
                budget,
                fp.weights_bytes,
                reserve_bytes,
                cfg,
                full,
                req.ctx,
                short,
                req.short_ctx,
                req.cache_mib,
                run,
            ) else {
                return VisionUmaOutcome::Fit;
            };
            let msg = if vision {
                format!(
                    "GLM-5.3-Flash UMA memory fit refused: layout with vision needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                     Use --no-vision or lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                    need as f64 / BYTES_PER_GIB as f64,
                    budget as f64 / BYTES_PER_GIB as f64,
                    req.host.class.label()
                )
            } else {
                format!(
                    "GLM-5.3-Flash UMA memory fit refused: text-only layout needs {:.1} GiB, exceeding {:.1} GiB {} budget. \
                     Lower --prefill, --streams, --ctx or --conversation-cache-mib.",
                    need as f64 / BYTES_PER_GIB as f64,
                    budget as f64 / BYTES_PER_GIB as f64,
                    req.host.class.label()
                )
            };
            if !vision {
                return VisionUmaOutcome::Refuse(msg);
            }
            let run_txt = memory_fit::GlmRun { vision: false, ..run };
            if memory_fit::glm5next_layout_fits_uma(
                budget,
                fp.weights_bytes,
                reserve_bytes,
                cfg,
                full,
                req.ctx,
                short,
                req.short_ctx,
                req.cache_mib,
                run_txt,
            )
            .is_ok()
            {
                return VisionUmaOutcome::DegradeToText(msg);
            }
            VisionUmaOutcome::Refuse(msg)
        }
        FamilyId::FlashNext | FamilyId::Qwen4Moe | FamilyId::Qwen4Dense | FamilyId::Unknown => {
            let Some(budget) = budget_for_family(req.host, fp.family) else {
                return VisionUmaOutcome::Fit;
            };
            let reserve_mib = req.reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(req.host.class));
            let qsa = QsaLayout {
                streams: eff_streams, ctx: req.ctx, short_streams: short, short_ctx: req.short_ctx,
                static_backend: req.static_backend, kv_min_segments: req.kv_min_segments,
                cache_mib: req.cache_mib, reserve_mib, ple_host_active: req.ple_host_active, vision,
            };
            let need = qsa.budget(req.checkpoint, &fp, storage, moe);
            if need.total() <= budget {
                return VisionUmaOutcome::Fit;
            }
            let msg = need.refusal(&format!("UMA memory fit: {layout}"), budget);
            if !vision {
                return VisionUmaOutcome::Refuse(msg);
            }
            let (fp_txt, storage_txt, moe_txt) = match measure_checkpoint_for_run(
                req.checkpoint,
                req.mtp_window,
                req.kv_cache_dtype,
                req.moe_base,
                false,
                req.expert_stream,
            ) {
                Ok(v) => v,
                Err(msg) => return VisionUmaOutcome::Refuse(msg),
            };
            let text = QsaLayout { vision: false, ..qsa };
            if text.budget(req.checkpoint, &fp_txt, storage_txt, moe_txt).total() <= budget {
                VisionUmaOutcome::DegradeToText(msg)
            } else {
                VisionUmaOutcome::Refuse(msg)
            }
        }
    }
}

impl UmaDefaults {
    // DFlash replaces the MTP cache. Price its own buffers at the actual batch width
    // for the default ladder, explicit options, and the final server layout.
    pub(super) fn inkling_fit(
        &self,
        budget: u64,
        fp: &CheckpointFootprint,
        cfg: &formats::Inkling2Config,
        moe: MoeFit,
        exact: bool,
    ) -> Result<u64, u64> {
        let weights = fp.weights_bytes.saturating_add(moe.inkling_draft_bytes(self.streams, exact));
        let fixed = (self.host_reserve_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB)
            .saturating_add(fp.head_screen_bytes)
            .saturating_add(moe.inkling_workspace(self.streams, exact));
        memory_fit::inkling2_layout_fits_uma(
            budget, weights, fixed, cfg, self.streams - self.short_streams, self.ctx,
            self.short_streams, self.short_ctx, self.conversation_cache_mib, cfg.has_mtp && !moe.dflash,
        )
    }
}

fn recommend_inkling2_defaults(
    moe: MoeFit,
    exact: bool,
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    budget_bytes: u64,
    reserve_mib: i64,
) -> UmaDefaults {
    let cfg = ckpt.inkling2_config.clone().unwrap_or_else(|| formats::Inkling2Config::mini(true));
    let candidates: &[(i64, i64, i64)] = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => &[
            (4, CTX_DEFAULT.min(cfg.max_position_embeddings), super::run::OTHER_BATCH_CACHE_MIB),
            (3, CTX_DEFAULT.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (2, CTX_DEFAULT.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (2, 131_072.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
            (1, 65_536.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
        MemoryClass::Mid96G => &[
            (4, CTX_DEFAULT.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (3, CTX_DEFAULT.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (2, CTX_DEFAULT.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (2, 131_072.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
            (1, 65_536.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
        MemoryClass::Low64G | MemoryClass::Small => &[
            (1, 65_536.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
            (1, 32_768.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
    };
    for &(streams, ctx, cache_mib) in candidates {
        let layout = UmaDefaults {
            class: host.class, streams, ctx, short_streams: 0, short_ctx: 0,
            conversation_cache_mib: cache_mib,
            host_reserve_mib: reserve_mib,
        };
        if ckpt.weights_bytes == 0 || layout.inkling_fit(budget_bytes, ckpt, &cfg, moe, exact).is_ok() {
            return layout;
        }
    }
    UmaDefaults {
        class: host.class,
        streams: 1,
        ctx: 32_768.min(cfg.max_position_embeddings),
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: 0,
        host_reserve_mib: reserve_mib,
    }
}

fn recommend_muse_glimmer_defaults_inner(
    dflash: bool,
    host: &HostMemory,
    cfg: &formats::MuseGlimmerConfig,
    weights_bytes: u64,
    budget_bytes: u64,
    reserve_mib: i64,
    prefill_rows: i64,
) -> UmaDefaults {
    let candidates: &[(i64, i64, i64)] = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => &[
            (4, 131_072.min(cfg.max_position_embeddings), super::run::OTHER_BATCH_CACHE_MIB),
            (4, 65_536.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (2, 131_072.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (1, 131_072.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
        MemoryClass::Mid96G => &[
            (4, 65_536.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (2, 131_072.min(cfg.max_position_embeddings), CACHE_96G_MIB),
            (1, 65_536.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
        MemoryClass::Low64G | MemoryClass::Small => &[
            (2, 32_768.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
            (1, 65_536.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
            (1, 32_768.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
    };
    let reserve_bytes = (reserve_mib.max(0) as u64).saturating_mul(1u64 << 20);
    for &(streams, ctx, cache_mib) in candidates {
        if weights_bytes == 0
            || super::memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
                budget_bytes,
                weights_bytes,
                reserve_bytes,
                cfg,
                streams,
                ctx,
                0,
                0,
                cache_mib,
                prefill_rows,
                dflash,
            )
            .is_ok()
        {
            return UmaDefaults {
                class: host.class,
                streams,
                ctx,
                short_streams: 0,
                short_ctx: 0,
                conversation_cache_mib: cache_mib,
                host_reserve_mib: reserve_mib,
            };
        }
    }
    UmaDefaults {
        class: host.class,
        streams: 1,
        ctx: 32_768.min(cfg.max_position_embeddings),
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: 0,
        host_reserve_mib: reserve_mib,
    }
}

/// Recommend UMA defaults for a Muse-Glimmer checkpoint given host memory, parsed config, weight size, and prefill grid.
pub fn recommend_muse_glimmer_defaults_with_prefill(
    host: &HostMemory,
    cfg: &formats::MuseGlimmerConfig,
    weights_bytes: u64,
    dflash: bool,
    prefill_rows: i64,
    reserve_override_mib: Option<i64>,
) -> UmaDefaults {
    let Some(budget_bytes) = effective_budget_bytes(host) else {
        let mut defaults = full_128g_defaults(host.class, 0);
        defaults.conversation_cache_mib = super::run::OTHER_BATCH_CACHE_MIB;
        if let Some(r) = reserve_override_mib {
            defaults.host_reserve_mib = r;
        }
        return defaults;
    };
    let reserve_mib = reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(host.class));
    recommend_muse_glimmer_defaults_inner(dflash, host, cfg, weights_bytes, budget_bytes, reserve_mib, prefill_rows)
}

/// Recommend UMA defaults for a Muse-Glimmer checkpoint using the default fast prefill grid.
pub fn recommend_muse_glimmer_defaults(
    host: &HostMemory,
    cfg: &formats::MuseGlimmerConfig,
    weights_bytes: u64,
    dflash: bool,
    reserve_override_mib: Option<i64>,
) -> UmaDefaults {
    recommend_muse_glimmer_defaults_with_prefill(host, cfg, weights_bytes, dflash, 0, reserve_override_mib)
}

/// The GLM layout already includes the reserve. Do not borrow another 4 GiB from it.
pub fn glm5next_budget_bytes(host: &HostMemory) -> Option<u64> {
    budget_for_family(host, FamilyId::Glm)
}

// Match Glm5NextHeadQ2Bytes: one uint4 and one FP16 scale per 64 values, shared by all slots and MTP.
pub(super) fn glm5next_head_bytes(cfg: &formats::Glm5NextConfig, run: memory_fit::GlmRun) -> u128 {
    if run.exact || !(run.mtp || run.head_screen) {
        return 0;
    }
    if cfg.hidden_size != 4096 || !(1..=262_144).contains(&cfg.vocab_size) || cfg.vocab_size % 128 != 0 {
        return 0;
    }
    cfg.vocab_size as u128 * (cfg.hidden_size as u128 / 64) * (16 + 2)
}

fn recommend_glm5next_defaults(
    run: memory_fit::GlmRun,
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    budget_bytes: u64,
    reserve_mib: i64,
) -> UmaDefaults {
    let cfg = ckpt.glm5next_config.clone().unwrap_or_else(|| formats::Glm5NextConfig::flash_53(true));
    let reserve_bytes = (reserve_mib as u64).saturating_mul(BYTES_PER_MIB);
    let cap = |c: i64| c.min(cfg.max_position_embeddings);
    // Unified dynamic paged KV pool ladder: O(1) per-slot KDA state (~77.6 MiB) + shared 215.5 MiB KV segments
    // unlocks 8 concurrent streams on 128 GB UMA (stepping down cleanly when RAM is tighter).
    let candidates: &[(i64, i64, i64)] = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => &[
            (8, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (4, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (2, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (1, cap(CTX_DEFAULT), 1024),
            (1, cap(131_072), 0),
            (1, cap(65_536), 0),
        ],
        MemoryClass::Mid96G => &[
            (4, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (2, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (1, cap(CTX_DEFAULT), 1024),
            (1, cap(131_072), 0),
            (1, cap(65_536), 0),
        ],
        MemoryClass::Low64G | MemoryClass::Small => &[
            (2, cap(65_536), 0),
            (1, cap(65_536), 0),
            (1, cap(32_768), 0),
        ],
    };
    for &(streams, ctx, cache_mib) in candidates {
        if ckpt.weights_bytes == 0
            || memory_fit::glm5next_layout_fits_uma(
                budget_bytes, ckpt.weights_bytes, reserve_bytes, &cfg, streams, ctx, 0, 0, cache_mib, run,
            )
            .is_ok()
        {
            return UmaDefaults {
                class: host.class,
                streams,
                ctx,
                short_streams: 0,
                short_ctx: 0,
                conversation_cache_mib: cache_mib,
                host_reserve_mib: reserve_mib,
            };
        }
    }
    UmaDefaults {
        class: host.class,
        streams: 1,
        ctx: cap(32_768),
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: 0,
        host_reserve_mib: reserve_mib,
    }
}

/// DeepSeek-V4.1-Flash reserves 6 GiB on 128 GiB UMA (leaving 6 to 9 GiB for OS and NVMe Engram page cache)
/// because `ngram_embedding.safetensors` (`188.833 GiB`) is streamed via `pread` and never loaded into VRAM.
pub const DEEPSEEKV41_RESERVE_MIB_128G: i64 = 6144;

fn recommend_deepseekv41_defaults(
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    budget_bytes: u64,
    prefill_rows: i64,
    include_vision: bool,
    reserve_override_mib: Option<i64>,
) -> UmaDefaults {
    let cfg = ckpt.deepseekv41_config.clone().unwrap_or_else(|| formats::DeepseekV41Config::flash_41(include_vision));
    let reserve_mib = reserve_override_mib.unwrap_or(match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => DEEPSEEKV41_RESERVE_MIB_128G,
        MemoryClass::Mid96G | MemoryClass::Low64G | MemoryClass::Small => 6144,
    });
    let reserve_bytes = (reserve_mib as u64).saturating_mul(BYTES_PER_MIB);
    let cap = |c: i64| c.min(cfg.max_position_embeddings);
    let include_mtp = ckpt.mtp_window != 0 && cfg.num_nextn_predict_layers > 0;
    // Unified dynamic paged KV pool ladder: O(1) fixed per-slot state (~3.09 MiB with DSpark) plus shared
    // 222.50 MiB segments unlocks up to 8 concurrent streams on 128 GB UMA (4 on 96 GB, 2 on smaller hosts).
    // Strictly decreasing pooled footprints so every fallback row is reachable.
    let candidates: &[(i64, i64, i64)] = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => &[
            (8, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (8, cap(CTX_DEFAULT), 1024),
            (8, cap(CTX_DEFAULT), 0),
            (4, cap(CTX_DEFAULT), 0),
            (2, cap(CTX_DEFAULT), 0),
            (1, cap(CTX_DEFAULT), 0),
            (1, cap(65_536), 0),
            (1, cap(16_384), 0),
        ],
        MemoryClass::Mid96G => &[
            (4, cap(CTX_DEFAULT), CACHE_TIGHT_MIB),
            (4, cap(CTX_DEFAULT), 1024),
            (4, cap(CTX_DEFAULT), 0),
            (2, cap(CTX_DEFAULT), 0),
            (1, cap(CTX_DEFAULT), 0),
            (1, cap(65_536), 0),
            (1, cap(16_384), 0),
        ],
        MemoryClass::Low64G | MemoryClass::Small => &[(2, cap(65_536), 0), (1, cap(65_536), 0), (1, cap(16_384), 0)],
    };
    for &(streams, ctx, cache_mib) in candidates {
        if ckpt.weights_bytes == 0
            || memory_fit::deepseekv41_layout_fits_uma_with_vision(
                budget_bytes,
                ckpt.weights_bytes,
                reserve_bytes,
                &cfg,
                streams,
                ctx,
                0,
                0,
                cache_mib,
                prefill_rows,
                include_mtp,
                include_vision,
            )
            .is_ok()
        {
            return UmaDefaults {
                class: host.class,
                streams,
                ctx,
                short_streams: 0,
                short_ctx: 0,
                conversation_cache_mib: cache_mib,
                host_reserve_mib: reserve_mib,
            };
        }
    }
    UmaDefaults {
        class: host.class,
        streams: 1,
        ctx: cap(16_384),
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: 0,
        host_reserve_mib: reserve_mib,
    }
}

/// Pick safe UMA defaults for `host` and `ckpt` (respecting `ple_host` residency).
/// Returns `None` for Hy4 checkpoints (single-slot fixed contract).
pub fn recommend_defaults(host: &HostMemory, ckpt: &CheckpointFootprint, ple_host: bool) -> Option<UmaDefaults> {
    let moe = MoeFit::resolve(None, None, false);
    let vision = match ckpt.family {
        FamilyId::DeepseekV41 => ckpt.deepseekv41_config.as_ref().is_some_and(|c| c.has_vision),
        FamilyId::Glm => ckpt.glm5next_config.as_ref().is_some_and(|c| c.vision.is_some()),
        FamilyId::Inkling | FamilyId::MuseGlimmer | FamilyId::Hy4 => false,
        _ => true,
    };
    let run = memory_fit::GlmRun {
        mtp: ckpt.mtp_window != 0,
        vision,
        ..memory_fit::GlmRun::default()
    };
    recommend_with_run(host, ckpt, ple_host, run, moe, None, 0)
}

// Native PD also reserves host memory for transfer buffers on the paged path.
pub(super) fn qsa_cache_mib(paged: bool, native_pd: bool) -> i64 {
    if paged && !native_pd { 0 } else { CONVERSATION_CACHE_MIB_DEFAULT }
}

pub(super) fn recommend_with_run(
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    ple_host: bool,
    run: memory_fit::GlmRun,
    moe: MoeFit,
    reserve_override_mib: Option<i64>,
    full_cache_mib: i64,
) -> Option<UmaDefaults> {
    if ckpt.family == FamilyId::Hy4 {
        return None;
    }
    let Some(budget_bytes) = budget_for_family(host, ckpt.family) else {
        let mut defaults = full_128g_defaults(host.class, full_cache_mib);
        if matches!(ckpt.family, FamilyId::DeepseekV41 | FamilyId::Glm | FamilyId::Inkling | FamilyId::MuseGlimmer) {
            defaults.conversation_cache_mib = super::run::OTHER_BATCH_CACHE_MIB;
        }
        if let Some(r) = reserve_override_mib {
            defaults.host_reserve_mib = r;
        }
        return Some(defaults);
    };
    let reserve_mib = reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(host.class));
    match ckpt.family {
        FamilyId::DeepseekV41 => {
            return Some(recommend_deepseekv41_defaults(
                host, ckpt, budget_bytes, run.prefill, run.vision, reserve_override_mib,
            ));
        }
        FamilyId::Glm => {
            return Some(recommend_glm5next_defaults(run, host, ckpt, budget_bytes, reserve_mib));
        }
        FamilyId::Inkling => {
            return Some(recommend_inkling2_defaults(moe, run.exact, host, ckpt, budget_bytes, reserve_mib));
        }
        FamilyId::MuseGlimmer => {
            let cfg = ckpt.muse_glimmer_config.clone().unwrap_or_else(formats::MuseGlimmerConfig::model_15_30b);
            return Some(recommend_muse_glimmer_defaults_inner(
                moe.dflash, host, &cfg, ckpt.weights_bytes, budget_bytes, reserve_mib, moe.prefill.unwrap_or(0),
            ));
        }
        _ => {}
    }
    let is_qwen4 = ckpt.family.is_qwen4();
    let is_qwen4_dense = ckpt.family == FamilyId::Qwen4Dense;
    // Under CRUCIBLE_PLE_HOST=1, ngram_embedding.safetensors is demand-paged from disk in the OS page cache
    // (reclaimable, already reflected in MemAvailable), not pinned GPU VRAM. Only charge ple_bytes when the
    // table is GPU-resident (ple_host == false).
    let ple_overhead = if ckpt.family.caps().has_ple_table && !ple_host && ckpt.ple_bytes > 0 { ckpt.ple_bytes } else { 0 };
    let vision_scratch = if run.vision { QWEN_VISION_SCRATCH_BYTES } else { 0 };
    let fixed_bytes = ckpt
        .weights_bytes
        .saturating_add(ple_overhead)
        .saturating_add(ckpt.head_screen_bytes)
        .saturating_add(vision_scratch)
        .saturating_add(if is_qwen4_dense { 0 } else { moe.stage_bytes(is_qwen4) })
        .saturating_add((reserve_mib as u64).saturating_mul(BYTES_PER_MIB));
    let headroom = budget_bytes.saturating_sub(fixed_bytes);
    // Choose concurrency conservatively: allow simultaneous full contexts, including the wide-stream
    // scratch cushion. Only admission and the cache margin price the actual shared pool.
    let slot_bytes = if ckpt.slot_256k_bytes > 0 {
        ckpt.slot_256k_bytes
    } else if is_qwen4 {
        qwen4_moe_slot_256k_bytes(true)
    } else {
        flashnext_slot_256k_bytes(true)
    };

    // Full slots use the shared pool unless a loop adapter or native PD requires host memory.
    let full_headroom = headroom.saturating_sub((full_cache_mib as u64) * BYTES_PER_MIB);
    // Four dense slots also need the scratch margin, independent of the snapshot budget.
    let four_need = slot_bytes.saturating_mul(4)
        .saturating_add(if is_qwen4_dense { WIDE_STREAM_SCRATCH_CUSHION_BYTES } else { 0 });
    let short_need = slot_bytes.saturating_mul(3)
        .saturating_add((CONVERSATION_CACHE_MIB_DEFAULT as u64) * BYTES_PER_MIB);
    match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => {
            // 128 GB Strix Halo: auto-fit up to 12 full 256K streams when RAM comfortably permits
            // (with a 4 GiB runtime scratch/working-set cushion above 4 streams), keeping 4 streams as the floor
            // whenever headroom fits 4 full slots.
            if ckpt.weights_bytes > 0 {
                for &streams in &[12i64, 8, 6] {
                    let need = slot_bytes
                        .saturating_mul(streams as u64)
                        .saturating_add(WIDE_STREAM_SCRATCH_CUSHION_BYTES);
                    if full_headroom >= need {
                        return Some(UmaDefaults {
                            class: host.class,
                            streams,
                            ctx: CTX_DEFAULT,
                            short_streams: 0,
                            short_ctx: 0,
                            conversation_cache_mib: full_cache_mib,
                            host_reserve_mib: reserve_mib,
                        });
                    }
                }
            }
            if ckpt.weights_bytes == 0 || full_headroom >= four_need {
                Some(UmaDefaults { host_reserve_mib: reserve_mib, ..full_128g_defaults(host.class, full_cache_mib) })
            } else if headroom >= short_need {
                // Tighter headroom on 128 GB (e.g. 80-95 GB pack with background memory pressure): 2 full + 2 short.
                // Require 3 full-slot equivalents so static KV (2 full + 2 short 64K slots) stays inside budget.
                Some(UmaDefaults {
                    class: host.class,
                    streams: 4,
                    ctx: CTX_DEFAULT,
                    short_streams: 2,
                    short_ctx: 65536,
                    conversation_cache_mib: CONVERSATION_CACHE_MIB_DEFAULT,
                    host_reserve_mib: reserve_mib,
                })
            } else {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 2,
                    ctx: CTX_DEFAULT,
                    short_streams: 0,
                    short_ctx: 0,
                    conversation_cache_mib: full_cache_mib,
                    host_reserve_mib: reserve_mib,
                })
            }
        }
        MemoryClass::Mid96G => {
            // 96 GB Strix Halo: compact Qwen4 MoE packs (~20-26 GB weights, demand-paged PLE) can fit 6-8 full
            // 256K streams; dense ~14-18 GB packs fit 4 full 256K streams; larger packs step down smoothly.
            if is_qwen4 && !is_qwen4_dense && ckpt.weights_bytes > 0 {
                for &streams in &[8i64, 6, 4] {
                    let cushion = if streams > 4 { WIDE_STREAM_SCRATCH_CUSHION_BYTES } else { 0 };
                    let need = slot_bytes.saturating_mul(streams as u64).saturating_add(cushion);
                    if full_headroom >= need {
                        return Some(UmaDefaults {
                            class: host.class,
                            streams,
                            ctx: CTX_DEFAULT,
                            short_streams: 0,
                            short_ctx: 0,
                            conversation_cache_mib: full_cache_mib,
                            host_reserve_mib: reserve_mib,
                        });
                    }
                }
            }
            if is_qwen4_dense && ckpt.weights_bytes > 0 && full_headroom >= four_need {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 4,
                    ctx: CTX_DEFAULT,
                    short_streams: 0,
                    short_ctx: 0,
                    conversation_cache_mib: full_cache_mib,
                    host_reserve_mib: reserve_mib,
                })
            } else if is_qwen4 && ckpt.weights_bytes > 0 && headroom >= short_need {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 3,
                    ctx: CTX_DEFAULT,
                    short_streams: 1,
                    short_ctx: 65536,
                    conversation_cache_mib: CONVERSATION_CACHE_MIB_DEFAULT,
                    host_reserve_mib: reserve_mib,
                })
            } else if full_headroom >= slot_bytes.saturating_mul(2) || ckpt.weights_bytes == 0 {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 2,
                    ctx: CTX_DEFAULT,
                    short_streams: 0,
                    short_ctx: 0,
                    conversation_cache_mib: full_cache_mib,
                    host_reserve_mib: reserve_mib,
                })
            } else {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 2,
                    ctx: 131072,
                    short_streams: 1,
                    short_ctx: 32768,
                    conversation_cache_mib: CONVERSATION_CACHE_MIB_DEFAULT,
                    host_reserve_mib: reserve_mib,
                })
            }
        }
        MemoryClass::Low64G | MemoryClass::Small => Some(UmaDefaults {
            class: host.class,
            streams: 1,
            ctx: 32768,
            short_streams: 0,
            short_ctx: 0,
            conversation_cache_mib: full_cache_mib,
            host_reserve_mib: reserve_mib,
        }),
    }
}

fn full_128g_defaults(class: MemoryClass, full_cache_mib: i64) -> UmaDefaults {
    UmaDefaults {
        class,
        streams: 4,
        ctx: CTX_DEFAULT,
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: full_cache_mib,
        host_reserve_mib: HOST_RESERVE_MIB_DEFAULT,
    }
}

#[cfg(test)]
pub(super) fn write_dsv41_test_sidecar(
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
mod family_golden_tests;

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn shared_qsa_budget_conserves_bytes(
            family in 0..3usize, ctx in 4096i64..=1_048_576, streams in 1i64..=16,
            floor in 0u64..=256, cache_mib in 0i64..=131072, reserve_mib in 1024i64..=131072,
            compact: bool, pool_bf16: bool, quant in 0..3usize, vision: bool, ple_host_active: bool,
            static_backend: bool, has_mtp: bool,
        ) {
            let dir = std::env::temp_dir().join(format!("crucible-grid-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let model = ["qwen4_moe", "qwen4", "qwen4_exp"][family];
            fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#)).unwrap();
            let mut fp = measure_checkpoint_with(&dir, compact);
            prop_assert_eq!(fp.family == FamilyId::Qwen4Dense, family == 1);
            prop_assert_eq!(fp.family.is_qwen4(), family != 2);
            fp.weights_bytes = 24 << 30;
            fp.ple_bytes = 10 << 30;
            let kind = if family == 1 { 0 } else { quant };
            let kv_layout = [KvCacheLayout::Fp16, KvCacheLayout::Q8, KvCacheLayout::Q8Q4_1][kind];
            let storage = SlotStorage { pending_rows: 8, compact, pool_bf16, kv_layout, window: 4096, has_mtp };
            let layout = QsaLayout { streams, ctx, static_backend, kv_min_segments: floor, cache_mib, reserve_mib,
                ple_host_active, vision, ..Default::default() };
            let budget = |l: QsaLayout| l.budget(&dir, &fp, storage, MoeFit::default());
            let need = budget(layout);
            let bytes = need.total();
            let weights = if family == 1 || ple_host_active { 24 } else { 34 };
            prop_assert_eq!(need.weights, weights << 30);
            let host_bytes = (cache_mib + reserve_mib) as u64 * BYTES_PER_MIB;
            prop_assert_eq!(bytes, need.weights + need.state_and_scratch + need.kv + host_bytes);
            prop_assert_eq!(need.cache, cache_mib as u64 * BYTES_PER_MIB);
            prop_assert_eq!(need.reserve, reserve_mib as u64 * BYTES_PER_MIB);
            let smaller = budget(QsaLayout { ctx: ctx / 2, ..layout });
            let fewer = budget(QsaLayout { streams: streams.max(2) - 1, ..layout });
            let text = budget(QsaLayout { vision: false, ..layout });
            prop_assert!(bytes >= smaller.total() && bytes >= fewer.total());
            prop_assert_eq!(bytes - text.total(), if vision { 448 << 20 } else { 0 });
            if !static_backend {
                // QsaUnifiedKvSlab: one pool, independent of slot count. Zero selects the default, not one.
                let (layers, dim) = [(10, 128), (10, 256), (12, 128)][family];
                let element = if pool_bf16 { 2 } else { 4 };
                let row = [2048, 1088, 864][kind] + dim * element / 4;
                let segment = 256 * 64 * layers * row;
                let floor = if floor == 0 { 2 } else { floor };
                prop_assert_eq!(need.kv, segment * (ctx as u64).div_ceil(16384).max(floor));
                prop_assert_eq!(need.kv, fewer.kv);
                let raised = budget(QsaLayout { kv_min_segments: (floor + 1).min(256), ..layout });
                prop_assert!(raised.total() >= bytes);
            }
            let why = need.refusal("layout", bytes - BYTES_PER_GIB);
            let gib = |n| format!("{:.1} GiB", n as f64 / BYTES_PER_GIB as f64);
            for (name, amount) in [("needs", bytes), ("exceeding", bytes - BYTES_PER_GIB), ("weights", need.weights),
                (need.kv_label, need.kv), ("state and scratch", need.state_and_scratch)] {
                let item = format!("{name} {}", gib(amount));
                prop_assert!(why.contains(&item));
            }
            let suffix = format!("cache {cache_mib} MiB, reserve {reserve_mib} MiB");
            prop_assert!(why.contains(&suffix));
            prop_assert!(why.contains(need.kv_label));
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn offline_auto_fit_rechecks_the_emitted_layout(
            family in 0usize..3, ram in 32u64..=128, free in 0u64..=128,
            weights in 12u64..=76, floor in 1u64..=256, reserve in 1i64..=16,
        ) {
            use crate::cli::{options, zero_config};
            let dir = std::env::temp_dir().join(format!("crucible-offline-grid-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let model = ["glm5_next", "deepseek_v41", "inkling2_loop"][family];
            fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}"}}"#)).unwrap();
            let index = format!(r#"{{"metadata":{{"total_size":{}}}}}"#, weights << 30);
            fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
            let total = Some(ram << 20);
            let host = HostMemory { mem_total_kb: total, mem_available_kb: Some(free.min(ram) << 20),
                hard_cap_kb: None,
                kfd_gfx: vec![], class: classify_mem_kb(total) };
            let mut argv = ["crucible", "--offline", "--no-state-dir", "--no-vision", dir.to_str().unwrap()].map(String::from).to_vec();
            argv.push(format!("--memory-reserve-gib={reserve}"));
            if family != 2 { argv.push(format!("--kv-min-segments={floor}")); }
            let result = zero_config::prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default());
            match result {
                Ok(prepared) => {
                    let parsed = options::Args(options::parser("crucible", "", 80).parse_args(&prepared.argv[1..]).unwrap());
                    let streams = parsed.int("streams").unwrap();
                    let ctx = parsed.int("ctx").unwrap();
                    prop_assert!((1..=8).contains(&streams) && (16_384..=1_048_576).contains(&ctx));
                    let req = ServeVisionCheck {
                        checkpoint: &dir, host: &host, streams, ctx, short_streams: 0, short_ctx: 0,
                        cache_mib: parsed.int("conversation_cache_mib").unwrap(), reserve_override_mib: Some(reserve * 1024),
                        static_backend: false, kv_min_segments: parsed.kv_pool_controls().unwrap().2,
                        moe_base: MoeFit::default(), ple_host_active: false, mtp_window: parsed.int("mtp_window").unwrap_or(0),
                        kv_cache_dtype: None, expert_stream: None,
                    };
                    // The ladder emits the minimum even on an impossible host. Only the
                    // final native check admits the run. Compare that decision with slot bytes.
                    let decision = check_serve_text_uma(&req);
                    if family == 2 {
                        let cfg = formats::Inkling2Config::mini(false);
                        let exact = std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1");
                        let work = req.moe_base.inkling_workspace(streams, exact);
                        let slots = streams as u64 * memory_fit::inkling2_stream_bytes(&cfg, ctx, false);
                        let need = ((weights + reserve as u64) << 30) + work + slots + ((req.cache_mib as u64) << 20);
                        let budget_gib = if free == 0 { 0 } else { ram.min(free + 4) };
                        let fits = need <= budget_gib << 30;
                        prop_assert_eq!(matches!(decision, VisionUmaOutcome::Fit), fits);
                        if !fits {
                            prop_assert_eq!((streams, ctx, req.cache_mib), (1, 32_768, 0));
                        }
                    } else {
                        prop_assert!(matches!(decision, VisionUmaOutcome::Fit));
                    }
                }
                Err(msg) => prop_assert!(msg.contains("UMA") && msg.contains("--ctx"), "{}", msg),
            }
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn adapter_flags_keep_the_requested_qsa_layout(
            qwen4: bool, serial: bool, lora: bool, ablate: bool, ctx in 4096i64..=1_048_576, streams in 1i64..=16,
        ) {
            use crate::cli::{options, zero_config};
            let dir = std::env::temp_dir().join(format!("crucible-adapters-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let model = if qwen4 { "qwen4_moe" } else { "qwen4_exp" };
            fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#)).unwrap();
            let host = HostMemory { mem_total_kb: Some(128 << 20), mem_available_kb: Some(120 << 20),
                hard_cap_kb: None,
                kfd_gfx: vec![], class: MemoryClass::Full128G };
            let mut args = ["crucible", "--offline", "--no-state-dir", "--no-vision", dir.to_str().unwrap()].map(String::from).to_vec();
            args.push(format!("--ctx={ctx}"));
            args.push(if serial { "--serial".into() } else { format!("--streams={streams}") });
            let prepare = |argv: &[String]| {
                let p = zero_config::prepare_serve_with(argv, None, &host, &Default::default(), &Default::default()).unwrap();
                options::Args(options::parser("crucible", "", 80).parse_args(&p.argv[1..]).unwrap())
            };
            let base = prepare(&args);
            if lora { args.push("--lora=adapter".into()); }
            if ablate { args.push("--ablate=sidecar".into()); }
            let extra = prepare(&args);
            prop_assert_eq!(extra.flag("serial"), serial);
            prop_assert_eq!(extra.str("lora").is_some(), lora);
            prop_assert_eq!(extra.str("ablate").is_some(), ablate);
            for key in ["ctx", "streams", "conversation_cache_mib", "host_reserve_mib"] {
                prop_assert_eq!(extra.int(key), base.int(key));
            }
            prop_assert_eq!(extra.int("ctx"), Some(ctx));
            prop_assert_eq!(extra.int("streams"), (!serial).then_some(streams));
            fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn segment_override_replaces_the_default_once(ctx in 4096i64..=1_048_576, floor in 0u64..=256, glm: bool) {
            let mut fp = measure_checkpoint(Path::new("missing-test-checkpoint"));
            let (tokens, segment) = if glm {
                fp.glm5next_config = Some(formats::Glm5NextConfig::flash_53(true));
                (32_768, 225_968_128i64)
            } else {
                fp.deepseekv41_config = Some(formats::DeepseekV41Config::flash_41(true));
                (262_144, 233_308_160i64)
            };
            let required = (ctx - 1) / tokens + 1;
            let default = required.max(2) * segment;
            let selected = if floor == 0 { 2 } else { floor as i64 };
            prop_assert_eq!(default + kv_floor_delta(&fp, ctx, floor), required.max(selected) * segment);
        }

        #[test]
        fn combined_caps_use_the_tightest_snapshot(
            ram in 32u64..=128, free in 0u64..=128, cma in 0u64..=8, limit in 0u64..=128,
            charged in 0u64..=130, gtt in 1u64..=128, vram in 0u64..=32, busy in 0u64..=160,
        ) {
            let root = std::env::temp_dir().join(format!("crucible-uma-caps-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            let dev = root.join("class/drm/card0/device");
            let group = root.join("fs/cgroup");
            for dir in [root.join("self"), group.clone(), dev.clone()] {
                fs::create_dir_all(dir).unwrap();
            }
            fs::write(root.join("self/cgroup"), "0::/\n").unwrap();
            fs::write(root.join("meminfo"), format!("MemTotal: {} kB\nMemAvailable: {} kB\nCmaFree: {} kB\n",
                ram << 20, free << 20, cma << 20)).unwrap();
            fs::write(group.join("memory.max"), (limit << 30).to_string()).unwrap();
            fs::write(group.join("memory.current"), (charged << 30).to_string()).unwrap();
            for (name, n) in [("gtt_total", gtt), ("gtt_used", busy / 2), ("vram_total", vram), ("vram_used", busy - busy / 2)] {
                fs::write(dev.join(format!("mem_info_{name}")), (n << 30).to_string()).unwrap();
            }
            let host = probe_host(&root, &root);
            fs::remove_dir_all(root).unwrap();
            let cap = ram.min(limit.saturating_sub(charged)).min((gtt + vram).saturating_sub(busy));
            let available = free.saturating_sub(cma);
            prop_assert_eq!(host.mem_available_kb, Some(available.min(limit.saturating_sub(charged))
                .min((gtt + vram).saturating_sub(busy)) << 20));
            prop_assert_eq!(admission_budget_bytes(&host), Some(cap.min(available) << 30));
            let reclaim = if available == 0 { 0 } else { 4 };
            prop_assert_eq!(effective_budget_bytes(&host), Some(cap.min(available + reclaim) << 30));
            prop_assert_eq!(host.mem_total_kb, Some(ram << 20));
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn inkling_dflash_matches_both_phases_at_the_kib_boundary() {
        use crate::cli::zero_config;
        let tmp = TempDir::new("crucible-dflash-boundary");
        let dir = &tmp.0;
        fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":15032385536}}"#).unwrap();
        fs::write(dir.join("mtp.safetensors"), [0; 1024]).unwrap();
        let cfg = formats::inkling2_config(dir).unwrap();
        assert!(cfg.has_mtp);
        let moe = MoeFit::resolve(None, Some(4096), true);
        let draft = 1_836_511_232;
        assert_eq!(moe.inkling_draft_bytes(8, false), draft);
        for ctx in [4096, 262_144] {
            let slots = 8 * memory_fit::inkling2_stream_bytes(&cfg, ctx, false);
            // Include the standalone sidecar in measured weights, but not a second draft KV cache.
            let need = 15 * BYTES_PER_GIB + 1024 + slots + moe.inkling_workspace(8, false) + draft;
            let kb = need.div_ceil(1024);
            let path = dir.to_str().unwrap();
            let argv = ["crucible", "--offline", "--no-state-dir", path, "--dflash", path, "--streams=8",
                "--prefill=4096", "--memory-reserve-gib=1", &format!("--ctx={ctx}"), "--conversation-cache-mib=0"]
                .map(String::from);
            for (limit, fits, capped) in [(kb, true, true), (kb - 1, false, true), (kb, true, false), (kb - 1, false, false)] {
                // A host can reclaim 4 GiB. A cgroup cannot reclaim above its remaining capacity.
                let available = if capped { limit } else { limit - 4 * KIB_PER_GIB };
                let host = HostMemory {
                    mem_total_kb: Some(192 << 20), mem_available_kb: Some(available), hard_cap_kb: capped.then_some(limit),
                    kfd_gfx: vec![], class: MemoryClass::Full128G,
                };
                let outcome = check_serve_text_uma(&ServeVisionCheck {
                    checkpoint: dir, host: &host, streams: 8, ctx, short_streams: 0, short_ctx: 0,
                    cache_mib: 0, reserve_override_mib: Some(1024), static_backend: false, kv_min_segments: 0,
                    moe_base: moe, ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None,
                });
                assert_eq!(matches!(outcome, VisionUmaOutcome::Fit), fits, "ctx {ctx}, {host:?}");
                let result = zero_config::prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default());
                assert_eq!(result.is_ok(), fits, "{argv:?}, limit {limit} KiB: {result:?}");
            }
        }
    }

    #[test]
    fn inkling_dflash_replaces_mtp_and_charges_the_draft_once() {
        let tmp = TempDir::new("crucible-dflash-admission");
        let dir = &tmp.0;
        fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":15032385536}}"#).unwrap();
        let moe = MoeFit { dflash: true, prefill: Some(256), ..Default::default() };
        let ctx = 262_144;
        let cfg = formats::Inkling2Config::mini(false);
        let target = memory_fit::inkling2_stream_bytes(&cfg, ctx, false);
        // 81 BF16 tensors, two rings and pending buffers, three verify buffers, taps and workspace.
        let draft = 1_198_561_792;
        let need = 15 * BYTES_PER_GIB + moe.inkling_workspace(2, false) + 2 * target + draft;
        let check = |kb| {
            let host = HostMemory { mem_total_kb: Some(kb), mem_available_kb: None, hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Small };
            check_serve_text_uma(&ServeVisionCheck {
                checkpoint: dir, host: &host, streams: 2, ctx, short_streams: 0, short_ctx: 0,
                cache_mib: 0, reserve_override_mib: Some(1024), static_backend: false, kv_min_segments: 0,
                moe_base: moe, ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None,
            })
        };
        let kb = need.div_ceil(1024);
        let tight = check(kb - 1);
        let exact = check(kb);
        fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop","mtp_config":{}}"#).unwrap();
        let with_mtp = check(kb);
        assert!(matches!(tight, VisionUmaOutcome::Refuse(_)));
        assert!(matches!(exact, VisionUmaOutcome::Fit));
        assert!(matches!(with_mtp, VisionUmaOutcome::Fit));
    }

    #[test]
    fn direct_inkling_refuses_when_even_one_stream_exceeds_the_budget() {
        let tmp = TempDir::new("crucible-direct-inkling");
        let dir = &tmp.0;
        fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        fs::write(dir.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":15032385536}}"#).unwrap();
        let host = HostMemory {
            mem_total_kb: Some(32 << 20), mem_available_kb: Some(32 << 20), hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Small,
        };
        let mut req = ServeVisionCheck {
            checkpoint: dir, host: &host, streams: 1, ctx: 1_048_576, short_streams: 0, short_ctx: 0,
            cache_mib: 0, reserve_override_mib: None, static_backend: true, kv_min_segments: 0, moe_base: MoeFit::default(),
            ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None,
        };
        let large = check_serve_text_uma(&req);
        req.ctx = 32_768;
        let small = check_serve_text_uma(&req);
        assert!(matches!(small, VisionUmaOutcome::Fit));
        assert!(matches!(large, VisionUmaOutcome::Refuse(msg) if msg.contains("Inkling") && msg.contains("--ctx")));
    }

    #[test]
    fn cgroup_v2_credits_only_clean_inactive_files() {
        let tmp = TempDir::new("crucible-v2-clean");
        let root = &tmp.0;
        let group = root.join("fs/cgroup/job");
        fs::create_dir_all(root.join("self")).unwrap();
        fs::create_dir_all(&group).unwrap();
        fs::write(root.join("self/cgroup"), "0::/job\n").unwrap();
        fs::write(group.join("memory.max"), (120 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(group.join("memory.current"), (115 * BYTES_PER_GIB).to_string()).unwrap();
        let room = || cgroup_room(root, root).unwrap();
        let stat = group.join("memory.stat");
        assert_eq!(room(), 5 * BYTES_PER_GIB);
        fs::write(&stat, "inactive_file 4096\nfile_dirty invalid\nfile_writeback 0").unwrap();
        assert_eq!(room(), 5 * BYTES_PER_GIB);
        fs::write(&stat, format!("inactive_file {}\nfile_dirty {}\nfile_writeback {}\nshmem {}\nunevictable {}\n",
            110 * BYTES_PER_GIB, 2 * BYTES_PER_GIB, BYTES_PER_GIB, BYTES_PER_GIB, BYTES_PER_GIB)).unwrap();
        assert_eq!(room(), 112 * BYTES_PER_GIB);
        fs::write(&stat, format!("inactive_file 4096\nfile_dirty {}\nfile_writeback 1", u64::MAX)).unwrap();
        assert_eq!(room(), 5 * BYTES_PER_GIB);
    }

    #[test]
    fn cgroup_v1_credits_only_clean_inactive_files_in_the_subtree() {
        let tmp = TempDir::new("crucible-v1-clean");
        let root = &tmp.0;
        let group = root.join("fs/cgroup/memory/job");
        fs::create_dir_all(root.join("self")).unwrap();
        fs::create_dir_all(&group).unwrap();
        fs::write(root.join("self/cgroup"), "5:memory:/job/child\n").unwrap();
        fs::write(group.join("memory.limit_in_bytes"), (64 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(group.join("memory.usage_in_bytes"), (65 * BYTES_PER_GIB).to_string()).unwrap();
        assert_eq!(cgroup_room(root, root), Some(0));
        fs::write(group.join("memory.stat"), format!(
            "inactive_file 0\ntotal_inactive_file {}\ntotal_dirty {}\ntotal_writeback {}\n",
            56 * BYTES_PER_GIB, BYTES_PER_GIB, 2 * BYTES_PER_GIB)).unwrap();
        assert_eq!(cgroup_room(root, root), Some(52 * BYTES_PER_GIB));
    }

    #[test]
    fn incomplete_pressure_counters_do_not_create_free_ram() {
        let tmp = TempDir::new("crucible-bad-usage");
        let root = &tmp.0;
        let group = root.join("fs/cgroup");
        fs::create_dir_all(root.join("self")).unwrap();
        fs::create_dir_all(&group).unwrap();
        fs::write(root.join("self/cgroup"), "0::/\n").unwrap();
        fs::write(group.join("memory.max"), (64 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(group.join("memory.current"), "invalid").unwrap();
        let available = probe_host(root, root).mem_available_kb;
        assert_eq!(available, Some(0));
        assert_eq!(parse_meminfo("MemAvailable: 7 kB\nCmaFree: -1 kB\n").1, Some(0));
    }

    #[test]
    fn zero_pinnable_memory_cannot_be_reclaimed() {
        let host = HostMemory {
            mem_total_kb: Some(128 << 20), mem_available_kb: Some(0), hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        assert_eq!(effective_budget_bytes(&host), Some(0));
    }

    #[test]
    fn cma_is_not_pinnable() {
        assert_eq!(parse_meminfo("MemAvailable: 7 kB\nCmaFree: 8 kB\n"), (None, Some(0)));
    }

    #[test]
    fn legacy_memory_limit_can_be_lower_than_lxc_meminfo() {
        let tmp = TempDir::new("crucible-legacy-limit");
        let root = &tmp.0;
        let group = root.join("fs/cgroup/memory/job");
        fs::create_dir_all(root.join("self")).unwrap();
        fs::create_dir_all(&group).unwrap();
        fs::write(root.join("meminfo"), "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\n").unwrap();
        fs::write(root.join("self/cgroup"), "5:memory:/job\n").unwrap();
        fs::write(group.join("memory.limit_in_bytes"), (64 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(group.join("memory.usage_in_bytes"), (9 * BYTES_PER_GIB).to_string()).unwrap();
        let budget = admission_budget_bytes(&probe_host(root, root));
        assert_eq!(budget, Some(55 * BYTES_PER_GIB));
    }

    #[test]
    fn low_gtt_limits_admission_not_the_setup_target() {
        let tmp = TempDir::new("crucible-gtt-target");
        let root = &tmp.0;
        let dev = root.join("class/drm/card0/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(root.join("meminfo"), "MemTotal: 98566144 kB\nMemAvailable: 94371840 kB\n").unwrap();
        fs::write(dev.join("mem_info_gtt_total"), (47 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(dev.join("mem_info_gtt_used"), "0").unwrap();
        let host = probe_host(root, root);
        let status = crate::cli::zero_config::check_kernel_gtt(root, root, &host);
        assert_eq!(admission_budget_bytes(&host), Some(47 * BYTES_PER_GIB));
        assert_eq!(host.mem_total_kb, Some(94 * KIB_PER_GIB));
        assert!(status.contains("below"), "{status}");
    }

    #[test]
    fn unreadable_gtt_usage_cannot_turn_host_ram_into_device_capacity() {
        let tmp = TempDir::new("crucible-gtt-usage");
        let root = &tmp.0;
        let dev = root.join("class/drm/card0/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(root.join("meminfo"), "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\n").unwrap();
        fs::write(dev.join("mem_info_gtt_total"), (47 * BYTES_PER_GIB).to_string()).unwrap();
        let missing = probe_host(root, root);
        fs::write(dev.join("mem_info_gtt_used"), "unknown").unwrap();
        fs::write(dev.join("mem_info_vram_total"), (4 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(dev.join("mem_info_vram_used"), BYTES_PER_GIB.to_string()).unwrap();
        let partial = probe_host(root, root);
        assert_eq!(admission_budget_bytes(&missing), Some(0));
        assert_eq!(admission_budget_bytes(&partial), Some(3 * BYTES_PER_GIB));
    }

    #[test]
    fn exhausted_gtt_without_vram_usage_does_not_count_vram_as_free() {
        let tmp = TempDir::new("crucible-gtt-limit");
        let root = &tmp.0;
        let dev = root.join("class/drm/card0/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(root.join("meminfo"), "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\n").unwrap();
        fs::write(dev.join("mem_info_gtt_total"), (96 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(dev.join("mem_info_gtt_used"), u64::MAX.to_string()).unwrap();
        fs::write(dev.join("mem_info_vram_total"), (4 * BYTES_PER_GIB).to_string()).unwrap();
        let budget = effective_budget_bytes(&probe_host(root, root));
        assert_eq!(budget, Some(0));
    }

    #[test]
    fn hard_limits_survive_the_reclaimable_memory_allowance() {
        let tmp = TempDir::new("crucible-hard-limits");
        let root = &tmp.0;
        let group = root.join("fs/cgroup/parent/job");
        let dev = root.join("class/drm/card0/device");
        for dir in [root.join("self"), group.clone(), dev.clone()] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(root.join("meminfo"), "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\nCmaFree: 1048576 kB\n").unwrap();
        fs::write(root.join("self/cgroup"), "0::/parent/job\n").unwrap();
        fs::write(group.join("memory.max"), "max").unwrap();
        let check = |gib: u64| {
            let host = probe_host(root, root);
            assert_eq!(host.mem_available_kb, Some(gib * KIB_PER_GIB));
            assert_eq!(admission_budget_bytes(&host), Some(gib * BYTES_PER_GIB));
        };
        let parent = group.parent().unwrap();
        fs::write(parent.join("memory.max"), (72 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(parent.join("memory.current"), (8 * BYTES_PER_GIB).to_string()).unwrap();
        check(64);
        for (key, gib) in [("gtt_total", 96u64), ("gtt_used", 48), ("vram_total", 4), ("vram_used", 2)] {
            fs::write(dev.join(format!("mem_info_{key}")), (gib * BYTES_PER_GIB).to_string()).unwrap();
        }
        check(50);
        // The QSA planning allowance cannot turn a 50 GiB physical ceiling into 54 GiB at startup.
        fs::write(root.join("config.json"), r#"{"model_type":"qwen4"}"#).unwrap();
        fs::write(root.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":53687091200}}"#).unwrap();
        let host = probe_host(root, root);
        let decision = check_serve_text_uma(&ServeVisionCheck {
            checkpoint: root, host: &host, streams: 1, ctx: 4096, short_streams: 0, short_ctx: 0,
            cache_mib: 0, reserve_override_mib: Some(1024), static_backend: false, kv_min_segments: 1,
            moe_base: MoeFit::default(), ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None,
        });
        assert!(matches!(decision, VisionUmaOutcome::Refuse(msg) if msg.contains("50.0 GiB budget")));
        fs::write(parent.join("memory.current"), u64::MAX.to_string()).unwrap();
        check(0);
    }

    // /proc/meminfo of a 123 GiB host right after a GPU process ended (kernel 7.3): the pool is in no line, and the
    // counter (116 GiB) is above what is left over.
    const POOL_MEMINFO: &str = "MemTotal: 129451432 kB\nMemFree: 6464416 kB\nMemAvailable: 61840260 kB\nBuffers: 28 kB\n\
        Cached: 61838252 kB\nSwapCached: 320 kB\nSlab: 318164 kB\nAnonPages: 115892 kB\nKernelStack: 13584 kB\n\
        PageTables: 87532 kB\nPercpu: 21504 kB\nVmallocUsed: 601080 kB\nGPUActive: 0 kB\nGPUReclaim: 121825232 kB\n\
        Hugetlb: 0 kB\n";

    #[test]
    fn parse_meminfo_credits_the_gpu_page_pool_up_to_the_unaccounted_memory() {
        let rest = 129451432u64 - (6464416 + 28 + 61838252 + 320 + 318164 + 115892 + 13584 + 87532 + 21504 + 601080);
        assert_eq!(parse_meminfo(POOL_MEMINFO), (Some(129_451_432), Some((61_840_260 + rest).min(129_451_432))));
        // A counter below the rest is used as it is; a pool of 0 (a running GPU program) adds nothing. CMA still comes off.
        let small = POOL_MEMINFO.replace("GPUReclaim: 121825232 kB", "GPUReclaim: 1048576 kB");
        assert_eq!(parse_meminfo(&small).1, Some(61_840_260 + 1_048_576));
        assert_eq!(parse_meminfo(&format!("{small}CmaFree: 1048576 kB\n")).1, Some(61_840_260));
        let busy = POOL_MEMINFO.replace("GPUReclaim: 121825232 kB", "GPUReclaim: 0 kB");
        assert_eq!(parse_meminfo(&busy).1, Some(61_840_260));
        // No credit without the lines that the rest needs, or without the field.
        let bare = "MemTotal: 129451432 kB\nMemAvailable: 61840260 kB\nGPUReclaim: 121825232 kB\n";
        assert_eq!(parse_meminfo(bare).1, Some(61_840_260));
        let no_field = "MemTotal: 129451432 kB\nMemFree: 1 kB\nCached: 1 kB\nMemAvailable: 5 kB\n";
        assert_eq!(parse_meminfo(no_field).1, Some(5));
        let bad = POOL_MEMINFO.replace("GPUReclaim: 121825232 kB", "GPUReclaim: x kB");
        assert_eq!(gpu_reclaim_credit_kb(&bad), 0);
        assert_eq!(parse_meminfo(&bad).1, Some(61_840_260));
    }

    #[test]
    fn gpu_page_pool_credit_fails_closed_on_hostile_meminfo() {
        let base = "MemTotal: 100663296 kB\nMemFree: 10485760 kB\nMemAvailable: 41943040 kB\nCached: 2097152 kB\n";
        let none = (Some(100_663_296), Some(41_943_040));
        let credited = (Some(100_663_296), Some(41_943_040 + 41_943_040));
        assert_eq!(parse_meminfo(&format!("{base}GPUReclaim: 41943040 kB\n")), credited);
        // Malformed or negative counters, a key that only starts like GPUReclaim, and duplicates: no credit.
        for pool in ["GPUReclaim: -0 kB\n", "GPUReclaim: -18446744073600000000 kB\n", "GPUReclaim: +5 kB\n", "GPUReclaim: x kB\n",
                     "GPUReclaim:extra 41943040 kB\n", "GPUReclaim: 41943040 kB\nGPUReclaim: 41943040 kB\n"] {
            assert_eq!(parse_meminfo(&format!("{base}{pool}")), none, "{pool}");
        }
        for rest in ["Slab: 1 kB\nSlab: 1 kB\n", "MemTotal: 100663296 kB\n", "Slab: x kB\n", "Zswap: 9 KiB\n"] {
            assert_eq!(gpu_reclaim_credit_kb(&format!("{base}{rest}GPUReclaim: 41943040 kB\n")), 0, "{rest}");
        }
        // Zswap and balloon memory come off the bound. Sums of huge lines saturate and do not wrap to 0.
        assert_eq!(gpu_reclaim_credit_kb(&format!("{base}Zswap: 8388608 kB\nBalloon: 8388608 kB\nGPUReclaim: 99999999 kB\n")),
                   (100_663_296 - 10_485_760 - 2_097_152 - 16_777_216) as u64);
        let wrap = "MemTotal: 100663296 kB\nMemFree: 0 kB\nMemAvailable: 41943040 kB\nCached: 9007199254740992 kB\n\
                    VmallocUsed: 9007199254740992 kB\nGPUReclaim: 41943040 kB\n";
        assert_eq!(parse_meminfo(wrap), none);
        // A malformed CmaFree or MemAvailable fails closed to 0 and gets no credit.
        for bad in ["CmaFree: -1 kB\n", "CmaFree: x kB\n"] {
            assert_eq!(parse_meminfo(&format!("{base}{bad}GPUReclaim: 41943040 kB\n")).1, Some(0), "{bad}");
        }
        let bad_avail = base.replace("MemAvailable: 41943040 kB", "MemAvailable: x kB");
        assert_eq!(parse_meminfo(&format!("{bad_avail}GPUReclaim: 41943040 kB\n")).1, Some(0));
        // MemAvailable above MemTotal with CmaFree: the sum is cut to MemTotal, or stays at the base if that is higher.
        let above = "MemTotal: 100663296 kB\nMemFree: 1 kB\nCached: 1 kB\nMemAvailable: 104857600 kB\nCmaFree: 2097152 kB\n\
                     GPUReclaim: 41943040 kB\n";
        assert_eq!(parse_meminfo(above).1, Some(98 << 20));
    }

    #[test]
    fn gpu_page_pool_credit_cannot_pass_the_gpu_headroom() {
        // A wrong counter while a GPU program runs: the DRM counters still show what the device can give.
        let tmp = TempDir::new("crucible-gpureclaim-credit");
        let root = &tmp.0;
        let dev = root.join("class/drm/card0/device");
        fs::create_dir_all(&dev).unwrap();
        fs::write(root.join("meminfo"), POOL_MEMINFO).unwrap();
        fs::write(dev.join("mem_info_gtt_total"), (96 * BYTES_PER_GIB).to_string()).unwrap();
        fs::write(dev.join("mem_info_gtt_used"), (60 * BYTES_PER_GIB).to_string()).unwrap();
        let host = probe_host(root, root);
        assert_eq!(host.mem_available_kb, Some(36 * KIB_PER_GIB));
        fs::write(dev.join("mem_info_gtt_used"), (10 * BYTES_PER_GIB).to_string()).unwrap();
        let credited = probe_host(root, root).mem_available_kb.unwrap();
        assert_eq!(credited, 86 * KIB_PER_GIB); // GTT 96 GiB less 10 GiB in use; the meminfo credit alone would be 117 GiB
    }

    #[test]
    fn parse_meminfo_and_classify_tiers() {
        let txt = "MemTotal:       131156768 kB\nMemFree:         2000000 kB\nMemAvailable:   120000000 kB\n";
        assert_eq!(parse_meminfo(txt), (Some(131_156_768), Some(120_000_000)));
        assert_eq!(classify_mem_kb(Some(131_156_768)), MemoryClass::Full128G);
        assert_eq!(classify_mem_kb(Some(96 * KIB_PER_GIB)), MemoryClass::Mid96G);
        assert_eq!(classify_mem_kb(Some(64_047_888)), MemoryClass::Low64G);
        assert_eq!(classify_mem_kb(Some(LOW_MIN_KB)), MemoryClass::Low64G);
        assert_eq!(classify_mem_kb(Some(LOW_MIN_KB - 1)), MemoryClass::Small);
        assert_eq!(MemoryClass::Low64G.label(), "64 GB");
        assert_eq!(classify_mem_kb(None), MemoryClass::Unknown);
    }

    #[test]
    fn recommend_defaults_for_128g_and_96g_strix_halo() {
        let host_128 = HostMemory {
            mem_total_kb: Some(125 * KIB_PER_GIB),
            mem_available_kb: Some(120 * KIB_PER_GIB),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let host_96 = HostMemory {
            mem_total_kb: Some(93 * KIB_PER_GIB),
            mem_available_kb: Some(88 * KIB_PER_GIB),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Mid96G,
        };
        let q4_408 = CheckpointFootprint {
            mtp_window: 0,
            weights_bytes: 20 * BYTES_PER_GIB,
            ple_bytes: 10 * BYTES_PER_GIB,
            head_screen_bytes: head_screen_total_bytes(2048, 248_320),
            family: FamilyId::Qwen4Moe,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: None,
            deepseekv41_config: None,
            slot_256k_bytes: qwen4_moe_slot_256k_bytes(true),
        };
        let fn_305 = CheckpointFootprint {
            mtp_window: 4096,
            weights_bytes: 70 * BYTES_PER_GIB,
            ple_bytes: 10 * BYTES_PER_GIB,
            head_screen_bytes: head_screen_total_bytes(2560, 248_320),
            family: FamilyId::FlashNext,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: None,
            deepseekv41_config: None,
            slot_256k_bytes: flashnext_slot_256k_bytes(true),
        };
        let hy4 = CheckpointFootprint {
            mtp_window: 0,
            weights_bytes: 20 * BYTES_PER_GIB,
            ple_bytes: 0,
            head_screen_bytes: 0,
            family: FamilyId::Hy4,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: None,
            deepseekv41_config: None,
            slot_256k_bytes: qwen4_moe_slot_256k_bytes(true),
        };

        let d128_q4 = recommend_defaults(&host_128, &q4_408, true).unwrap();
        assert_eq!(d128_q4.streams, 12);
        assert_eq!(d128_q4.ctx, 262144);
        assert_eq!(d128_q4.conversation_cache_mib, 0);

        // Under CRUCIBLE_PLE_HOST=1, demand-paged PLE (20 GiB) is not double-charged against UMA headroom;
        // with ple_host=false (GPU-resident PLE), ple_bytes IS charged and reduces auto-fitted streams.
        let q4_fp8_ple20 = CheckpointFootprint {
            mtp_window: 0,
            weights_bytes: 37 * BYTES_PER_GIB,
            ple_bytes: 20 * BYTES_PER_GIB,
            head_screen_bytes: 0,
            family: FamilyId::Qwen4Moe,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: None,
            deepseekv41_config: None,
            slot_256k_bytes: SlotStorage { pending_rows: 8, compact: true, kv_layout: KvCacheLayout::Fp16, pool_bf16: false, window: 0, has_mtp: true }.moe_slot_bytes(true),
        };
        assert_eq!(q4_fp8_ple20.slot_256k_bytes, 6_361_869_824);
        let d128_ple_host = recommend_defaults(&host_128, &q4_fp8_ple20, true).unwrap();
        let d128_ple_gpu = recommend_defaults(&host_128, &q4_fp8_ple20, false).unwrap();
        assert!(d128_ple_host.streams >= 8, "ple_host=true should fit >=8 streams: {d128_ple_host:?}");
        assert!(
            d128_ple_gpu.streams < d128_ple_host.streams,
            "ple_host=false must charge GPU PLE and fit fewer streams: gpu={d128_ple_gpu:?} host={d128_ple_host:?}"
        );

        let d96_q4 = recommend_defaults(&host_96, &q4_408, true).unwrap();
        assert!(d96_q4.streams >= 6, "96 GB with 20 GiB Qwen4 EXL3 + ple_host=true fits >=6 streams: {d96_q4:?}");
        assert_eq!(d96_q4.conversation_cache_mib, 0);

        let d96_fn = recommend_defaults(&host_96, &fn_305, true).unwrap();
        assert_eq!(d96_fn.streams, 2);
        assert_eq!(d96_fn.conversation_cache_mib, qsa_cache_mib(d96_fn.short_streams == 0, false));

        assert_eq!(recommend_defaults(&host_128, &hy4, true), None);
    }

    #[test]
    fn mtp_capacity_and_pool_width_track_startup() {
        assert_eq!(mtp_rows(1_048_576, 0), 1_048_576);
        assert_eq!(mtp_rows(1_048_576, 262_144), 262_144);
        assert_eq!(mtp_rows(1024, 4096), 1024);
        assert_eq!(mtp_rows(262_144, 4096), 37_120);
        let full = SlotStorage { pending_rows: 8, compact: true, kv_layout: KvCacheLayout::Fp16, pool_bf16: true, window: 0, has_mtp: true };
        let wide = SlotStorage { pending_rows: pending_rows("13"), ..full };
        assert_eq!(wide.moe_slot_bytes(true) - full.moe_slot_bytes(true), 30 * 32 * 8 * 258 * 4);
        let bounded = SlotStorage { window: 4096, ..full };
        assert_eq!(full.moe_slot_bytes(true) - bounded.moe_slot_bytes(true), 225_024 * 2112);
        assert_eq!(full.qsa_layer_bytes(129), 129 * 2048 + 16 * 512 + 2 * 8192);
        assert_eq!(bounded.moe_slot_bytes(false), flashnext_slot_256k_bytes(true));
    }

    #[test]
    fn inkling_screen_prices_the_padded_exl3_head_only() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-inkling-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        let measure = |exact, head_screen| {
            let modes = StorageModes { exact, pool: "auto", head_screen, vision: false, expert_stream: None };
            measure_storage(&dir, true, 0, modes, KvCacheLayout::Fp16, 8).unwrap().0.head_screen_bytes
        };
        let index = dir.join("model.safetensors.index.json");
        fs::write(&index, r#"{"weight_map":{"model.llm.unembed.weight":"dense.safetensors"}}"#).unwrap();
        assert_eq!(measure(false, "1"), 0);
        fs::write(&index, r#"{"weight_map":{"model.llm.unembed.trellis":"head.safetensors"}}"#).unwrap();
        assert_eq!(measure(false, "auto"), 133_182_656);
        assert_eq!(measure(false, "1"), head_screen_total_bytes(2304, 201_088));
        assert_eq!(measure(false, "0"), 0);
        assert_eq!(measure(true, "1"), 0);
        for (shape, eligible) in [("144,12568,128", false), ("144,12512,96", false), ("144,12568,96", true)] {
            let header = format!(r#"{{"model.llm.unembed.trellis":{{"dtype":"I16","shape":[{shape}]}}}}"#);
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend_from_slice(header.as_bytes());
            fs::write(dir.join("head.safetensors"), data).unwrap();
            assert_eq!(measure(false, "auto") > 0, eligible, "{shape}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn measure_checkpoint_counts_standalone_mtp4_sidecar() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-mtp4-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(dir.join("model-00001.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":"model-00001.safetensors"}}"#,
        )
        .unwrap();
        let measure = |window, exact, pool, head_screen, kv| {
            measure_storage(
                &dir,
                true,
                window,
                StorageModes { exact, pool, head_screen, vision: false, expert_stream: None },
                kv,
                8,
            )
            .unwrap()
            .0
        };
        let before = measure_checkpoint_with(&dir, true);
        assert_eq!(before.weights_bytes, 4096);
        // EXL3: ten trunk layers plus full MTP, with two bytes per pooled key element.
        let fixed = 30 * (32 * 128 * 128 + 64 + 16 * 8192 + 32 * 8 * 258) * 4 + 16 * 8192 * 4;
        assert_eq!(before.slot_256k_bytes, fixed + 11 * (262_144 * 2112 + 8192));
        assert_eq!(measure(0, true, "1", "auto", KvCacheLayout::Q8).slot_256k_bytes, 6_361_869_824);
        assert_eq!(measure(0, true, "1", "auto", KvCacheLayout::Q8Q4_1).slot_256k_bytes, 6_361_869_824);
        assert_eq!(measure(4096, false, "0", "auto", KvCacheLayout::Fp16).slot_256k_bytes, 5_872_217_600);
        // Head screen UMA accounting: active on EXL3 Qwen4 unless CRUCIBLE_EXACT=1 or CRUCIBLE_HEAD_SCREEN=0.
        assert_eq!(before.head_screen_bytes, head_screen_total_bytes(2048, 248_320));
        assert_eq!(measure(0, true, "auto", "1", KvCacheLayout::Fp16).head_screen_bytes, 0);
        assert_eq!(measure(0, false, "auto", "0", KvCacheLayout::Fp16).head_screen_bytes, 0);

        // Dropping an unindexed 1207 mtp4.safetensors sidecar must add its bytes to weights_bytes.
        fs::write(dir.join("mtp4.safetensors"), vec![0u8; 2048]).unwrap();
        assert_eq!(measure_checkpoint_with_kv(&dir, true, KvCacheLayout::Q8).slot_256k_bytes, 3_409_079_808);
        assert_eq!(measure(4096, false, "auto", "auto", KvCacheLayout::Q8).slot_256k_bytes, 3_149_852_160);
        // Hybrid Q8/Q4_1 saves 224 B/pos vs Q8 across 11 layers at 256K (616 MiB/slot -> 9.625 GiB at C=16).
        assert_eq!(
            measure_checkpoint_with_kv(&dir, true, KvCacheLayout::Q8Q4_1).slot_256k_bytes,
            3_409_079_808 - 11 * 262_144 * 224
        );
        let (_, _, moe) = measure_checkpoint_for_window(&dir, 0, None, MoeFit::resolve(Some(16), None, false));
        assert!(moe.pack.mtp_fp8 && !moe.pack.native_fp8);
        let after = measure_checkpoint_with(&dir, true);
        assert_eq!(after.weights_bytes, 4096 + 2048);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rexl3_measures_device_allocations_in_numbered_shards() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-rexl3-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
        // Header-only fixtures. The last numbered model shard holds SSD rows and GPU projections together.
        let mut index = Vec::new();
        for (shard, header) in [
            ("model-00001-of-00002.safetensors", r#"{
                "layers.0.attn.wo_a.weight":{"dtype":"F8_E4M3","shape":[8192,4096]},
                "layers.0.attn.wo_a.scale":{"dtype":"F8_E8M0","shape":[256,128]},
                "layers.0.ffn.experts.0.w1.trellis":{"dtype":"I16","shape":[320,144,24]},
                "layers.0.ffn.experts.1.w1.trellis":{"dtype":"I16","shape":[320,144,56]},
                "layers.0.ffn.experts.1.w1.suh":{"dtype":"F16","shape":[5120]},
                "layers.0.ffn.experts.1.w1.mul1":{"dtype":"I32","shape":[]},
                "layers.0.ffn.gate.weight":{"dtype":"BF16","shape":[384,5120]},
                "layers.0.ffn.gate.bias":{"dtype":"F32","shape":[384]},
                "layers.0.hc_attn_base":{"dtype":"F32","shape":[24]},
                "mtp.0.main_proj.weight":{"dtype":"F8_E4M3","shape":[5120,15360]},
                "mtp.0.main_proj.scale":{"dtype":"F8_E8M0","shape":[160,480]},
                "mtp.0.ffn.gate.bias_vl":{"dtype":"F32","shape":[128]},
                "mtp.2.markov_head.embed.weight":{"dtype":"BF16","shape":[129280,256]},
                "mtp.2.markov_head.head.weight":{"dtype":"BF16","shape":[129280,256]},
                "vision.patch_embed.proj.weight":{"dtype":"BF16","shape":[1024,588]},
                "aligner.w2.weight":{"dtype":"BF16","shape":[5120,5120]},
                "image_start":{"dtype":"BF16","shape":[5120]}
            }"#),
            ("model-00002-of-00002.safetensors", r#"{
                "layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[384006168,256]},
                "layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[384006168,8]},
                "layers.1.engram.wkv.weight":{"dtype":"F8_E4M3","shape":[25600,6144]},
                "layers.1.engram.wkv.scale":{"dtype":"F8_E8M0","shape":[800,192]},
                "layers.1.engram.q_weight":{"dtype":"BF16","shape":[4,5120]},
                "layers.1.engram.k_weight":{"dtype":"BF16","shape":[4,5120]}
            }"#),
        ] {
            for name in pyjson::loads(header).unwrap().as_dict().unwrap().keys() {
                index.push(format!(r#""{name}":"{shard}""#));
            }
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend_from_slice(header.as_bytes());
            fs::write(dir.join(shard), data).unwrap();
        }
        let index = format!(r#"{{"weight_map":{{{}}}}}"#, index.join(","));
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        let fp8 = 8192 * 4096 + 256 * 128;
        let mixed = 320 * 144 * (24 + 56) * 2 + 5120 * 2;
        let router = 384 * 5120 * 4 + 384 * 4;
        let descriptors = 384 * 3 * 56 + 512; // eight 56-byte wo_a descriptors, aligned to 256 bytes
        let engram = 25600 * 6144 * 2 + 2 * 4 * 5120 * 4;
        let base = fp8 + mixed + router + descriptors + 256 + engram;
        let mtp = 5120 * 15360 + 160 * 480 + 129280 * 256 * (2 + 4);
        let tower = 1024 * 588 * 4 + 5120 * 5120 * 2 + 5120 * 4;
        let measure = |window, vision| {
            measure_checkpoint_for_run(&dir, window, None, MoeFit::default(), vision, None).unwrap().0
        };
        let default = measure_checkpoint_with(&dir, true);
        let text = measure(4096, false);
        let vision = measure(4096, true);
        let no_mtp = measure(0, false);
        // Leave space for the vision workspace but not the tower. The CLI must pass --vision to measurement.
        let host = HostMemory {
            mem_total_kb: Some(128 * KIB_PER_GIB),
            mem_available_kb: Some((base + mtp + (6 << 30) + 3_762_492_672 + 222_797_824) / 1024),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let hf = crate::cli::hf_hub::HfOptions { offline: true, ..Default::default() };
        let fetch = crate::cli::mtp_fetch::MtpFetchOptions { offline: true, ..Default::default() };
        let mut argv = [
            "crucible-server", dir.to_str().unwrap(), "--streams", "1", "--ctx", "1048576",
            "--prefill", "4096", "--conversation-cache-mib", "0",
        ]
        .map(String::from)
        .to_vec();
        let text_fit = crate::cli::zero_config::prepare_serve_with(&argv, None, &host, &hf, &fetch);
        let ample_host = HostMemory {
            mem_available_kb: Some((base + mtp + tower + (6 << 30) + 3_762_492_672 + 222_797_824 + (64 << 20)) / 1024),
            ..host.clone()
        };
        let auto_vision_fit = crate::cli::zero_config::prepare_serve_with(&argv, None, &ample_host, &hf, &fetch);
        argv.push("--vision".into());
        let vision_fit = crate::cli::zero_config::prepare_serve_with(&argv, None, &host, &hf, &fetch);
        fs::remove_dir_all(dir).unwrap();
        let degraded = text_fit.unwrap();
        assert!(degraded.argv.iter().any(|a| a == "--no-vision"), "{:?}", degraded.argv);
        assert!(degraded.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", degraded.notes);
        let auto_on = auto_vision_fit.unwrap();
        assert!(!auto_on.argv.iter().any(|a| a == "--no-vision"), "{:?}", auto_on.argv);
        assert!(!auto_on.notes.iter().any(|n| n == formats::VISION_DEGRADED_NOTE), "{:?}", auto_on.notes);
        assert!(vision_fit.unwrap_err().contains("UMA memory fit refused"));
        assert_eq!(default.weights_bytes, base + mtp);
        assert_eq!(text.weights_bytes, default.weights_bytes);
        assert_eq!(vision.weights_bytes, base + mtp + tower);
        assert_eq!(no_mtp.weights_bytes, base);
    }

    #[test]
    fn engram_tables_stay_on_disk_but_split_projections_count_once() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-engram-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(dir.join("model.safetensors"), [0; 4096]).unwrap();
        let index = dir.join("model.safetensors.index.json");
        for name in ["ngram_embedding", "engram-00001-of-00002", "ngram_embedding-00002-of-00002"] {
            fs::write(dir.join(format!("{name}.safetensors")), [0; 512]).unwrap();
            assert_eq!(measure_checkpoint_with(&dir, true).weights_bytes, 4096);
        }
        fs::write(&index, r#"{"weight_map":{"head":"model.safetensors","layers.1.engram.embed.weight":"ngram_embedding.safetensors"}}"#).unwrap();
        assert_eq!(measure_checkpoint_with(&dir, true).weights_bytes, 4096);
        fs::write(&index, r#"{"weight_map":{
            "head":"model.safetensors",
            "layers.1.engram.embed.weight":"engram-00001-of-00002.safetensors",
            "layers.1.engram.embed.scale":"engram-00001-of-00002.safetensors",
            "layers.1.engram.wkv.weight":"engram-00001-of-00002.safetensors",
            "layers.1.engram.wkv.scale":"engram-00001-of-00002.safetensors",
            "layers.1.engram.q_weight":"engram-00001-of-00002.safetensors",
            "layers.1.engram.k_weight":"engram-00001-of-00002.safetensors",
            "layers.14.engram.embed.weight":"ngram_embedding-00002-of-00002.safetensors"
        }}"#).unwrap();
        let fp = measure_checkpoint_with(&dir, true);
        assert_eq!(fp.weights_bytes, 4096 + 25600 * 6144 * 2 + 2 * 4 * 5120 * 4);
        assert_eq!(fp.ple_bytes, 0);
        // Custom Engram geometry scales split projection bytes instead of using Flash defaults.
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","text_config":{"engram_max_ngram_size":3,"engram_n_heads":4,"engram_head_dim":64}}"#,
        )
        .unwrap();
        let fp_custom = measure_checkpoint_with(&dir, true);
        assert_eq!(fp_custom.weights_bytes, 4096 + 25600 * (2 * 4 * 64) * 2 + 2 * 4 * 5120 * 4);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn measure_checkpoint_sums_sharded_ple_sidecars_and_excludes_from_fallback_weights() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-sharded-ple-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2560}"#).unwrap();
        fs::write(dir.join("model.safetensors"), vec![0u8; 8192]).unwrap();
        fs::write(dir.join("ngram_embedding-00001-of-00002.safetensors"), vec![0u8; 3000]).unwrap();
        fs::write(dir.join("ngram_embedding-00002-of-00002.safetensors"), vec![0u8; 4500]).unwrap();
        assert!(has_ple_sidecar(&dir));
        let fp = measure_checkpoint_with(&dir, true);
        assert_eq!(fp.ple_bytes, 7500);
        assert_eq!(fp.weights_bytes, 8192);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_q8_kv_halves_1m_slot_footprint_and_doubles_128g_capacity() {
        const CTX_1M: u64 = 1_048_576;
        assert_eq!(KvCacheLayout::resolve(None, None), KvCacheLayout::Fp16);
        assert_eq!(KvCacheLayout::resolve(None, Some("fp16")), KvCacheLayout::Fp16);
        assert_eq!(KvCacheLayout::resolve(None, Some("q8")), KvCacheLayout::Q8);
        assert_eq!(KvCacheLayout::resolve(None, Some("q8-q4_1")), KvCacheLayout::Q8Q4_1);
        assert_eq!(KvCacheLayout::resolve(Some("1"), Some("q8")), KvCacheLayout::Fp16);
        assert_eq!(KvCacheLayout::resolve(Some("1"), Some("q8-q4_1")), KvCacheLayout::Fp16);

        // Verify per-slot 1M bytes for EXL3 (pool_bf16=true) and FP8 (pool_bf16=false) with 37K MTP & full 1M MTP.
        let bounded_rows = mtp_rows(CTX_1M as i64, 4096) as u64;
        let fp16_exl3_37k = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Fp16, true, bounded_rows);
        let q8_exl3_37k = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Q8, true, bounded_rows);
        let q8q4_exl3_1m = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Q8Q4_1, true, CTX_1M);
        let fp16_exl3_1m = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Fp16, true, CTX_1M);
        let q8_exl3_1m = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Q8, true, CTX_1M);
        let fp16_fp8_1m = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Fp16, false, CTX_1M);
        let q8_fp8_1m = qwen4_moe_slot_bytes(CTX_1M, true, KvCacheLayout::Q8, false, CTX_1M);
        // C=16 hybrid Q8/Q4_1 at 256K and 1M (Astra audit table: 44,210,511,872 / 172,656,877,568 B).
        assert_eq!(16 * qwen4_moe_slot_bytes(262_144, true, KvCacheLayout::Q8Q4_1, true, 262_144), 44_210_511_872);
        assert_eq!(16 * q8q4_exl3_1m, 172_656_877_568);

        // ~20.78 GiB -> ~11.37 GiB (-45.3%) for 37K MTP EXL3; ~23.46 GiB -> ~13.14 GiB (-44.0%) for full-1M MTP FP8.
        let gib = BYTES_PER_GIB as f64;
        assert!((fp16_exl3_37k as f64 / gib - 20.78).abs() < 0.05);
        assert!((q8_exl3_37k as f64 / gib - 11.37).abs() < 0.05);
        assert!((fp16_exl3_1m as f64 / gib - 22.77).abs() < 0.05);
        assert!((q8_exl3_1m as f64 / gib - 12.46).abs() < 0.05);
        assert!((fp16_fp8_1m as f64 / gib - 23.46).abs() < 0.05);
        assert!((q8_fp8_1m as f64 / gib - 13.14).abs() < 0.05);

        // 128 GiB UMA headroom (125.08 GiB MemTotal - 11 GiB reserve - 4.55 GiB prefill arena - 2 GiB legacy cache):
        let mem_total = 131_156_768u64 * 1024;
        let overhead = (HOST_RESERVE_MIB_DEFAULT as u64 + 4656 + CONVERSATION_CACHE_MIB_DEFAULT as u64) * BYTES_PER_MIB;
        let headroom_408 = mem_total - overhead - (20_100u64 * BYTES_PER_MIB);
        let headroom_fp8 = mem_total - overhead - (37_400u64 * BYTES_PER_MIB);
        let slots_fp16_408 = headroom_408 / fp16_exl3_37k;
        let slots_q8_408 = headroom_408 / q8_exl3_37k;
        assert_eq!(slots_fp16_408, 4);
        assert!(slots_q8_408 >= 6, "expected >=6 1M slots on 4.08bpw under Q8, got {slots_q8_408}");
        let slots_fp16_fp8 = headroom_fp8 / fp16_fp8_1m;
        let slots_q8_fp8 = headroom_fp8 / q8_fp8_1m;
        assert_eq!(slots_fp16_fp8, 3);
        assert!(slots_q8_fp8 >= 4, "expected >=4 1M slots on FP8 under Q8, got {slots_q8_fp8}");

        // 256K Q8 slot savings (~5.47 GiB -> ~3.09 GiB, -43.5% with FP32 pool)
        let bounded = SlotStorage { pending_rows: 8, compact: true, kv_layout: KvCacheLayout::Fp16, pool_bf16: false, window: 4096, has_mtp: true };
        let s256_fp16 = bounded.moe_slot_bytes(true);
        let s256_q8 = SlotStorage { kv_layout: KvCacheLayout::Q8, ..bounded }.moe_slot_bytes(true);
        assert!((s256_fp16 as f64 / gib - 5.47).abs() < 0.05);
        assert!((s256_q8 as f64 / gib - 3.09).abs() < 0.05);
    }

    #[test]
    fn fallback_dir_sum_excludes_vision_k6_when_vision_disabled_and_dense_need_scales_with_ctx() {
        // L2: fallback directory scan (no model.safetensors.index.json) excludes vision_k6.safetensors when vision=false.
        let dir = std::env::temp_dir().join(format!("crucible-uma-l2-m4-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":64,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"indexer_compress_ratio":4,"max_position_embeddings":524288}}"#,
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), vec![0u8; 10_000]).unwrap();
        fs::write(dir.join("vision_k6.safetensors"), vec![0u8; 4_096]).unwrap();

        let (fp_vis, st_vis, moe_vis) =
            measure_checkpoint_for_run(&dir, 0, None, MoeFit::default(), true, None).unwrap();
        let (fp_txt, _, _) =
            measure_checkpoint_for_run(&dir, 0, None, MoeFit::default(), false, None).unwrap();
        assert_eq!(fp_vis.weights_bytes, 14_096);
        assert_eq!(fp_txt.weights_bytes, 10_000);

        // M4: Qwen4-27B Dense slot scaling changes with ctx and short slots instead of hardcoding slot_256k_bytes.
        let need = |ctx, short_streams| QsaLayout {
            streams: 2, ctx, short_streams, short_ctx: 32_768, vision: true, ..Default::default()
        }.budget(&dir, &fp_vis, st_vis, moe_vis).total();
        let need_32k = need(32_768, 0);
        let need_256k = need(262_144, 0);
        let need_524k = need(524_288, 0);
        let need_short = need(262_144, 1);
        assert!(need_32k < need_256k && need_256k < need_524k);
        assert!(need_256k < need_short, "the short slot disables the shared pool");
        let cfg = formats::qwen4_dense_config(&dir).unwrap();
        let dense = QsaLayout { streams: 3, ctx: 524_288, ..Default::default() };
        // This dense config has four 256-wide KV heads. The standard two-head page would omit 16 GiB.
        let pool_bytes = if st_vis.pool_bf16 { 2 } else { 4 };
        let segment = 16 * (16_384 * 4 * 256 * 4 + 4096 * 256 * pool_bytes);
        assert_eq!(dense.budget(&dir, &fp_vis, st_vis, moe_vis).kv, 32 * segment);
        let with_mtp = SlotStorage { has_mtp: true, window: 4096, ..st_vis };
        let mtp = cfg.slot_state_bytes(524_288, st_vis.pool_bf16, st_vis.compact, 37_120)
            - cfg.slot_state_bytes(524_288, st_vis.pool_bf16, st_vis.compact, 0);
        assert_eq!(dense.budget(&dir, &fp_vis, with_mtp, moe_vis).total()
            - dense.budget(&dir, &fp_vis, st_vis, moe_vis).total(), 3 * mtp);
        let larger = QsaLayout { kv_min_segments: 33, ..dense };
        assert_eq!(larger.budget(&dir, &fp_vis, st_vis, moe_vis).kv, 33 * segment);
        assert_eq!(need_short, fp_vis.weights_bytes + QWEN_VISION_SCRATCH_BYTES
            + st_vis.dense_slot_bytes(&cfg, 262_144, 262_144)
            + st_vis.dense_slot_bytes(&cfg, 32_768 + crate::sched::batch::PASS_ROWS, 262_144));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qsa_pool_shares_trunk_and_rounds_one_context_before_applying_floor() {
        let dir = std::env::temp_dir().join(format!("crucible-qsa-fit-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for (model, hidden, layers) in [("qwen4_moe", 2048, 10), ("qwen4_exp", 2560, 12)] {
            fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}","hidden_size":{hidden}}}"#)).unwrap();
            let (fp, storage, moe) = measure_checkpoint_for_run(&dir, 4096, None, MoeFit::default(), false, None).unwrap();
            let need = |streams, ctx, kv_min_segments| QsaLayout {
                streams, ctx, kv_min_segments, ..Default::default()
            }.budget(&dir, &fp, storage, moe).total();
            let seg = qwen4_unified_kv_segment_bytes(layers, 128, storage.kv_layout, storage.pool_bf16);
            for streams in [1, 3, 16] {
                assert_eq!(need(streams, 16_384, 0) - need(streams, 16_384, 1), seg);
                assert_eq!(need(streams, 16_385, 0), need(streams, 16_385, 1));
                assert_eq!(need(streams, 524_288, 33) - need(streams, 524_288, 0), seg);
                assert_eq!(need(streams, 524_289, 33), need(streams, 524_289, 0));
            }
            let mixed = QsaLayout {
                streams: 3, ctx: 524_288, short_streams: 1, short_ctx: 32_768, ..Default::default()
            }.budget(&dir, &fp, storage, moe).total();
            let is_qwen4 = fp.family.is_qwen4();
            assert_eq!(mixed, moe.stage_bytes(is_qwen4) + 2 * storage.serve_slot_bytes(is_qwen4, 524_288, 524_288)
                + storage.serve_slot_bytes(is_qwen4, 32_768 + crate::sched::batch::PASS_ROWS, 524_288));
            assert!(need(3, 524_288, 0) < mixed);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn other_pool_floors_replace_the_default_once() {
        let mut fp = measure_checkpoint(Path::new("missing-test-checkpoint"));
        assert_eq!(kv_floor_delta(&fp, 1, 7), 0);
        fp.glm5next_config = Some(formats::Glm5NextConfig::flash_53(true));
        assert_eq!(kv_floor_delta(&fp, 32_768, 1), -225_968_128);
        assert_eq!(kv_floor_delta(&fp, 32_769, 1), 0);
        assert_eq!(kv_floor_delta(&fp, 262_144, 9), 225_968_128);
        fp.glm5next_config = None;
        fp.deepseekv41_config = Some(formats::DeepseekV41Config::flash_41(true));
        assert_eq!(kv_floor_delta(&fp, 262_144, 1), -233_308_160);
        assert_eq!(kv_floor_delta(&fp, 262_145, 1), 0);
        assert_eq!(kv_floor_delta(&fp, 1_048_576, 5), 233_308_160);
    }

    #[test]
    fn qwen4_unified_kv_pool_fp16_default_exact_geometry() {
        // Default QSA KV layout stays FP16 (2,048 B/pos per QSA layer).
        assert_eq!(KvCacheLayout::resolve(None, None), KvCacheLayout::Fp16);
        assert_eq!(qwen4_unified_kv_page_bytes(10, 128, KvCacheLayout::Fp16, true), 1_351_680);
        assert_eq!(qwen4_unified_kv_page_bytes(10, 128, KvCacheLayout::Fp16, false), 1_392_640);
        assert_eq!(qwen4_unified_kv_page_bytes(12, 128, KvCacheLayout::Fp16, true), 1_622_016);
        assert_eq!(qwen4_unified_kv_page_bytes(12, 128, KvCacheLayout::Fp16, false), 1_671_168);
        assert_eq!(qwen4_unified_kv_page_bytes(10, 256, KvCacheLayout::Fp16, true), 1_392_640);
        assert_eq!(qwen4_unified_kv_page_bytes(10, 256, KvCacheLayout::Fp16, false), 1_474_560);
        assert_eq!(qwen4_unified_kv_segment_bytes(10, 128, KvCacheLayout::Fp16, true), 346_030_080);
        assert_eq!(qwen4_unified_kv_segment_bytes(12, 128, KvCacheLayout::Fp16, true), 415_236_096);
    }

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
    fn measure_storage_subtracts_routed_expert_bytes_and_charges_sidecar() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-dsv41-measure-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128}"#,
        )
        .unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.ffn.experts.0.w1.weight":"model.safetensors","model.layers.0.attn_norm.weight":"model.safetensors"}}"#,
        )
        .unwrap();
        let header = r#"{"model.layers.0.ffn.experts.0.w1.weight":{"dtype":"BF16","shape":[128,128]},"model.layers.0.attn_norm.weight":{"dtype":"BF16","shape":[128]}}"#;
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(header.as_bytes());
        fs::write(dir.join("model.safetensors"), shard).unwrap();
        let cfg = formats::deepseekv41_config(&dir).unwrap();
        let plain = measure_storage(
            &dir,
            true,
            0,
            StorageModes { exact: false, pool: "auto", head_screen: "auto", vision: false, expert_stream: None },
            KvCacheLayout::Fp16,
            8,
        )
        .unwrap()
        .0;
        let routed = 128 * 128 * 4; // deepseekv41_tensor_bytes budgets BF16 at 4 B/element
        let norm = 128 * 4;
        assert_eq!(plain.weights_bytes, routed + norm);

        let store = dir.join("sidecar");
        let stream = write_dsv41_test_sidecar(&dir, &store, &cfg, 512);
        let cached = measure_storage(
            &dir,
            true,
            0,
            StorageModes {
                exact: false,
                pool: "auto",
                head_screen: "auto",
                vision: false,
                expert_stream: Some(&stream),
            },
            KvCacheLayout::Fp16,
            8,
        )
        .unwrap()
        .0;
        assert_eq!(cached.weights_bytes, norm + (512u64 << 20) + 16_384);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_glimmer_check_serve_text_uma_uses_muse_glimmer_not_qsa() {
        let dir = std::env::temp_dir().join(format!("crucible-uma-mg-text-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let weights = 18 * BYTES_PER_GIB;
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text","hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":52,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"vocab_size":202048,"sliding_window":2048,"max_position_embeddings":1048576}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"metadata":{{"total_size":{weights}}}}}"#),
        )
        .unwrap();
        let cfg = formats::muse_glimmer_config(&dir).unwrap();
        let reserve_mib = 8192i64;
        let exact_need = memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
            u64::MAX,
            weights,
            (reserve_mib as u64) * BYTES_PER_MIB,
            &cfg,
            4,
            131_072,
            0,
            0,
            2048,
            0,
            true,
        )
        .unwrap();
        let need_kb = exact_need.div_ceil(1024);
        let host_fit = HostMemory {
            mem_total_kb: Some(need_kb),
            mem_available_kb: Some(need_kb),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let host_tight = HostMemory {
            mem_total_kb: Some(need_kb - 1),
            mem_available_kb: Some(need_kb - 1),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let moe = MoeFit::resolve(None, None, true);
        let make_req = |host| ServeVisionCheck {
            checkpoint: &dir,
            host,
            mtp_window: 4096,
            kv_cache_dtype: None,
            moe_base: moe,
            ple_host_active: false,
            static_backend: false,
            streams: 4,
            ctx: 131_072,
            short_streams: 0,
            short_ctx: 0,
            cache_mib: 2048,
            reserve_override_mib: Some(reserve_mib),
            kv_min_segments: 0,
            expert_stream: None,
        };
        assert!(matches!(check_serve_text_uma(&make_req(&host_fit)), VisionUmaOutcome::Fit));
        match check_serve_text_uma(&make_req(&host_tight)) {
            VisionUmaOutcome::Refuse(msg) => assert!(msg.contains("Muse-Glimmer"), "msg={msg}"),
            VisionUmaOutcome::Fit => panic!("expected Muse-Glimmer refusal at need-1 KiB"),
            VisionUmaOutcome::DegradeToText(msg) => panic!("unexpected degrade: {msg}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
