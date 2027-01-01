//! Automatic RAM / context / conversation-cache fit for 96 GB and 128 GB Strix Halo UMA hosts (Pillar 2 M3b).
//!
//! Reads `/proc/meminfo` (`MemTotal`, `MemAvailable`), KFD topology (`/sys/class/kfd/kfd/topology/nodes`), and
//! checkpoint weight footprint (`model.safetensors.index.json` / `*.safetensors` + `ngram_embedding.safetensors`) to
//! pick safe defaults for `--streams`, `--ctx`, `--short-streams`, `--short-ctx`, and `--conversation-cache-mib`
//! whenever the user did not supply those flags explicitly.
use super::family::{
    detect_family, FamilyId, KvPoolKind, UmaSizing, GLM_BUDGET_RECLAIM_GIB, SHARED_BUDGET_RECLAIM_GIB,
};
use super::formats;
use super::memory_fit;
use super::moe_fit::{MoeFit, MoePack};
use super::rocm_setup;
use super::run::{CTX_DEFAULT, HOST_RESERVE_MIB_DEFAULT};
use crucible_chat::{pyjson, Dict, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

mod bf16;
mod dsv41_sidecar;
mod ladders;
pub(super) mod lora;
mod ple_table;
mod qsa;
pub(super) use qsa::cache_bytes as qsa_cache_bytes;
mod startup_check;

use dsv41_sidecar::dsv41_expert_sidecar_layout;
pub(super) use dsv41_sidecar::{resolve_dsv41_expert_stream, validate_dsv41_expert_stream, Dsv41ExpertStream};
#[cfg(test)]
pub(super) use dsv41_sidecar::{dsv41_checkpoint_fingerprint, write_dsv41_test_sidecar, DSV41_HASH_CALLS};
pub(super) use ladders::{hy4flash_defaults, qsa_cache_mib, recommend_with_checkpoint, RecommendRunOpts};
#[cfg(test)]
pub(super) use ladders::recommend_with_run;
pub use ladders::{
    recommend_defaults, recommend_muse_glimmer_defaults, recommend_muse_glimmer_defaults_with_prefill,
    DEEPSEEKV41_RESERVE_MIB_128G,
};
use ple_table::{is_ple_table_tensor, ple_table_bytes};
pub(super) use startup_check::{
    check_serve_text_uma, check_serve_vision_uma, kv_floor_delta, ServeVisionCheck, VisionUmaOutcome,
};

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
pub(super) const WIDE_STREAM_SCRATCH_CUSHION_BYTES: u64 = 4 * BYTES_PER_GIB;
/// VisionEncoder::ScratchBytesFor at the largest accepted image (16,384 patches).
pub const QWEN_VISION_SCRATCH_BYTES: u64 = 456 * BYTES_PER_MIB;
const CACHE_96G_MIB: i64 = 4096;
const CACHE_TIGHT_MIB: i64 = 2048;
/// Smaller default conversation caches for a layout that does not fit with the first choice.
const SMALLER_CACHES_MIB: [i64; 4] = [CACHE_96G_MIB, CACHE_TIGHT_MIB, 1024, 0];

/// Device footprint (2-bit front-ordered table + scales + workspace) of the EXL3 lm_head screen
/// matching `engine/exl3/head_screen_policy.h::HeadScreenTotalBytes`.
pub const fn head_screen_total_bytes(hidden: u64, vocab: u64) -> u64 {
    let groups = hidden / 64;
    let weights = vocab * groups * (16 + 2);
    let n_blocks = vocab / 128;
    let scratch = 32 * (n_blocks * 4 + 64 * 4 + 64 * 128 * 4 + 64 * 4 * 128 * 4 + 64 * 4 + hidden * 4);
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
        qsa_layer_bytes_with(u64::try_from(rows).unwrap_or(0), self.compact, self.kv_layout, self.pool_bf16)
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
        let rows = mtp_rows(full_ctx, self.window).min(ctx);
        self.qsa_layer_bytes(rows) + self.recurrent_bytes(qwen4)
    }

    fn recurrent_bytes(self, qwen4: bool) -> u64 {
        let (qsa_layers, heads, wide) = if qwen4 { (10, 32, 8192) } else { (12, 48, 10240) };
        let gdn = (heads * 128 * 128 + 64 + 16 * wide + heads * self.pending_rows * 258) * 4;
        let ple_ring = 16 * wide * 4;
        3 * qsa_layers * gdn + ple_ring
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
    /// Initial GPU batch width for the large-context paged engines, before the workspace check.
    pub(super) fn step_width(self) -> i64 {
        match self {
            Self::Full128G => 8,
            Self::Mid96G => 4,
            Self::Low64G | Self::Small | Self::Unknown => 2,
        }
    }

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

fn fail_closed_measurement(
    checkpoint: &Path,
    compact: bool,
    window: i64,
    kv_layout: KvCacheLayout,
    pending_rows: u64,
) -> (CheckpointFootprint, SlotStorage, MoePack) {
    let family = detect_family(checkpoint);
    let storage = SlotStorage {
        pending_rows,
        compact,
        pool_bf16: false,
        kv_layout,
        window,
        has_mtp: false,
    };
    let footprint = CheckpointFootprint {
        weights_bytes: u64::MAX,
        ple_bytes: 0,
        head_screen_bytes: 0,
        family,
        inkling2_config: None,
        muse_glimmer_config: None,
        glm5next_config: None,
        deepseekv41_config: None,
        slot_256k_bytes: FamilyConfigs::default().slot_256k_bytes(family, checkpoint, storage),
        mtp_window: window,
    };
    (footprint, storage, MoePack::default())
}

pub(super) fn measure_checkpoint_for_window(
    checkpoint: &Path,
    window: i64,
    dtype: Option<&str>,
    moe: MoeFit,
) -> (CheckpointFootprint, SlotStorage, MoeFit) {
    measure_checkpoint_for_run(checkpoint, window, dtype, moe, false, None).unwrap_or_else(|_| {
        let compact = std::env::var("CRUCIBLE_COMPACT_STATE").ok().as_deref() != Some("0");
        let exact = std::env::var("CRUCIBLE_EXACT").ok();
        let env_kv = std::env::var("CRUCIBLE_QSA_KV_QUANT").ok();
        let kv_layout = KvCacheLayout::resolve(exact.as_deref(), dtype.or(env_kv.as_deref()));
        let span = std::env::var("CRUCIBLE_SPEC_SPAN").unwrap_or_default();
        let (fp, storage, pack) =
            fail_closed_measurement(checkpoint, compact, window, kv_layout, pending_rows(&span));
        (fp, storage, MoeFit { pack, ..moe })
    })
}

pub(super) fn measure_checkpoint_for_run(
    checkpoint: &Path,
    window: i64,
    dtype: Option<&str>,
    moe: MoeFit,
    vision: bool,
    expert_stream: Option<&Dsv41ExpertStream>,
) -> Result<(CheckpointFootprint, SlotStorage, MoeFit), String> {
    measure_checkpoint_for_run_with_overlay(checkpoint, window, dtype, moe, vision, expert_stream, None)
}

pub(super) fn measure_checkpoint_for_run_with_overlay(
    checkpoint: &Path,
    window: i64,
    dtype: Option<&str>,
    moe: MoeFit,
    vision: bool,
    expert_stream: Option<&Dsv41ExpertStream>,
    draft_overlay: Option<&Path>,
) -> Result<(CheckpointFootprint, SlotStorage, MoeFit), String> {
    let compact = std::env::var("CRUCIBLE_COMPACT_STATE").ok().as_deref() != Some("0");
    let exact = std::env::var("CRUCIBLE_EXACT").ok();
    let env_kv = std::env::var("CRUCIBLE_QSA_KV_QUANT").ok();
    let kv_layout = KvCacheLayout::resolve(exact.as_deref(), dtype.or(env_kv.as_deref()));
    let pool = std::env::var("CRUCIBLE_QSA_POOL_BF16").unwrap_or_default();
    let span = std::env::var("CRUCIBLE_SPEC_SPAN").unwrap_or_default();
    let head_screen = std::env::var("CRUCIBLE_HEAD_SCREEN").unwrap_or_default();
    if let Some(mut arena) = moe.hy4flash {
        arena.exact |= exact.as_deref() == Some("1");
        arena.head_screen &= head_screen != "0";
        if !vision {
            arena.vision = 0;
        }
        let (fp, storage, pack) = measure_hy4flash(detect_family(checkpoint), arena, window);
        return Ok((fp, storage, MoeFit { pack, hy4flash: Some(arena), ..moe }));
    }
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
            draft_overlay,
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
    let modes = StorageModes {
        exact: false,
        pool: "auto",
        head_screen: "auto",
        vision: false,
        expert_stream: None,
        draft_overlay: None,
    };
    measure_storage(checkpoint, compact, window, modes, kv_layout, 8)
        .unwrap_or_else(|_| fail_closed_measurement(checkpoint, compact, window, kv_layout, 8))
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
const EMBED_TOKENS_WEIGHT: &str = "model.language_model.embed_tokens.weight";
const EMBED_TOKENS_TRELLIS: &str = "model.language_model.embed_tokens.trellis";
const MTP_Q_PROJ_TRELLIS: &str = "mtp.layers.0.self_attn.q_proj.trellis";
const MTP_Q_PROJ_WEIGHT: &str = "mtp.layers.0.self_attn.q_proj.weight";
const MTP_EXPERT0_SCALE: &str = "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv";

fn header_is_mtp_fp8(header: &Dict) -> bool {
    !header.contains_key(MTP_Q_PROJ_TRELLIS)
        && (header.contains_key(MTP_Q_PROJ_WEIGHT) || header.contains_key(MTP_EXPERT0_SCALE))
}

fn inspect_mtp4_sidecar(path: &Path) -> Option<bool> {
    let (_, Value::Dict(header)) = super::mtp_fetch::read_safetensors_header(path)? else { return None };
    Some(header_is_mtp_fp8(&header))
}

/// Extra GPU bytes beyond on-disk EXL3 `embed_tokens.trellis` when `EmbedTrellisW`
/// (`engine/model/flashnext/model.h`) decodes trellis rows into BF16 `[vocab, hidden]`.
/// Fallback for index-only preflight uses K=6 (`776` I16 words/row on Qwen4:
/// `1,017,118,720 - 385,392,640 = 631,726,080` bytes = `+631.7 MB` / `+602.5 MiB`).
pub(super) const fn embed_trellis_default_extra_bytes(hidden: u64) -> u64 {
    const VOCAB: u64 = 248_320;
    const DEFAULT_K: u64 = 6;
    let groups = hidden.div_ceil(256);
    let row_words = groups * (1 + 16 * DEFAULT_K);
    (VOCAB * hidden * 2).saturating_sub(VOCAB * row_words * 2)
}

fn embed_trellis_extra_from_header(header: &Dict, hidden: u64) -> Option<u64> {
    if header.contains_key(EMBED_TOKENS_WEIGHT) {
        return Some(0);
    }
    let tensor = header.get(EMBED_TOKENS_TRELLIS)?;
    if tensor.get("dtype").and_then(Value::as_str) != Some("I16") {
        return None;
    }
    let Value::List(shape) = tensor.get("shape")? else { return None };
    let [Value::Int(vocab), Value::Int(row_words)] = shape.as_slice() else { return None };
    if *vocab <= 0 || *row_words <= 0 {
        return None;
    }
    let vocab = *vocab as u64;
    let row_words = *row_words as u64;
    let bf16_bytes = vocab.saturating_mul(hidden).saturating_mul(2);
    let trellis_bytes = vocab.saturating_mul(row_words).saturating_mul(2);
    Some(bf16_bytes.saturating_sub(trellis_bytes))
}

fn embed_trellis_extra_bytes(path: &Path, hidden: u64) -> Option<u64> {
    let (_, Value::Dict(header)) = super::mtp_fetch::read_safetensors_header(path)? else { return None };
    embed_trellis_extra_from_header(&header, hidden)
}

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

/// read for each shard, on several cores: a large checkpoint has more than 100 headers, and the time of each one is
/// mostly its JSON parse. Each worker holds one header at a time.
pub(super) fn for_each_shard<T: Sync, R: Send + Sync>(
    shards: &[T],
    read: impl Fn(&T) -> Option<R> + Sync,
) -> Vec<Option<R>> {
    use crucible_chat::parallel::{map_ordered, MIN_TOTAL_BYTES};
    let Ok(found) = map_ordered(shards, |_| MIN_TOTAL_BYTES, |_, shard| Ok::<_, std::convert::Infallible>(read(shard)));
    // Workers can run out of file descriptors together where one reader does not.
    shards.iter().zip(found).map(|(shard, found)| found.or_else(|| read(shard))).collect()
}

/// No tensor data, including Engram embedding rows, enters host RAM here.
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

#[derive(Clone, Copy)]
struct StorageModes<'a> {
    exact: bool,
    pool: &'a str,
    head_screen: &'a str,
    vision: bool,
    expert_stream: Option<&'a Dsv41ExpertStream>,
    draft_overlay: Option<&'a Path>,
}

/// The checkpoint config of a family with its own sizing model. An unreadable config gives `None`.
#[derive(Default)]
struct FamilyConfigs {
    inkling2: Option<formats::Inkling2Config>,
    muse_glimmer: Option<formats::MuseGlimmerConfig>,
    glm5next: Option<formats::Glm5NextConfig>,
    deepseekv41: Option<formats::DeepseekV41Config>,
}

impl FamilyConfigs {
    fn read(sizing: UmaSizing, checkpoint: &Path) -> Self {
        let mut out = Self::default();
        match sizing {
            UmaSizing::Inkling => out.inkling2 = formats::inkling2_config(checkpoint).ok(),
            UmaSizing::MuseGlimmer => out.muse_glimmer = formats::muse_glimmer_config(checkpoint).ok(),
            UmaSizing::Glm => out.glm5next = formats::glm5next_config(checkpoint).ok(),
            UmaSizing::DeepseekV41 => out.deepseekv41 = formats::deepseekv41_config(checkpoint).ok(),
            UmaSizing::Qsa | UmaSizing::DenseQsa | UmaSizing::Hy4Flash => {}
        }
        out
    }

    /// State bytes of one full slot at the default context, with the stock geometry for an unreadable config.
    fn slot_256k_bytes(&self, family: FamilyId, checkpoint: &Path, storage: SlotStorage) -> u64 {
        let mtp = storage.window != 0;
        match family.uma_policy().sizing {
            UmaSizing::Hy4Flash => memory_fit::hy4flash::slot_bytes(mtp),
            UmaSizing::DeepseekV41 => match &self.deepseekv41 {
                Some(cfg) => {
                    memory_fit::deepseekv41_stream_bytes(cfg, CTX_DEFAULT, mtp && cfg.num_nextn_predict_layers > 0)
                }
                None => {
                    let stock = formats::DeepseekV41Config::flash_41(false);
                    memory_fit::deepseekv41_stream_bytes(&stock, CTX_DEFAULT, true)
                }
            },
            UmaSizing::Glm => match &self.glm5next {
                Some(cfg) => {
                    memory_fit::glm5next_stream_bytes(cfg, CTX_DEFAULT, mtp && cfg.num_nextn_predict_layers > 0)
                }
                None => memory_fit::glm5next_stream_bytes(&formats::Glm5NextConfig::flash_53(true), CTX_DEFAULT, mtp),
            },
            UmaSizing::Inkling => {
                let stock = formats::Inkling2Config::mini(true);
                memory_fit::inkling_lane_bytes(self.inkling2.as_ref().unwrap_or(&stock), CTX_DEFAULT)
            }
            UmaSizing::MuseGlimmer => {
                let stock = formats::MuseGlimmerConfig::model_15_30b();
                memory_fit::muse_lane_bytes(self.muse_glimmer.as_ref().unwrap_or(&stock), CTX_DEFAULT)
            }
            UmaSizing::DenseQsa => formats::qwen4_dense_config(checkpoint)
                .map(|cfg| storage.dense_slot_bytes(&cfg, CTX_DEFAULT, CTX_DEFAULT))
                .unwrap_or_else(|_| storage.moe_slot_bytes(true)),
            UmaSizing::Qsa => storage.moe_slot_bytes(family.is_qwen4()),
        }
    }
}

fn is_plain_shard_name(name: &str) -> bool {
    if name.is_empty()
        || !name.ends_with(".safetensors")
        || name.starts_with('.')
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return false;
    }
    let mut comps = Path::new(name).components();
    matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
}

/// What the weight index and the shard files say about a checkpoint.
#[derive(Default)]
struct WeightScan {
    weights_bytes: u64,
    /// The family has a PLE n-gram table.
    has_ple_table: bool,
    /// PLE table bytes inside the indexed shards. `weights_bytes` does not hold them.
    ple_bytes: u64,
    muse_vision: Option<super::muse_fit::VisionWeights>,
    routed_expert_bytes: u64,
    counted_mtp: bool,
    counted_mtp4: bool,
    counted_vision_k6: bool,
    has_mtp: bool,
    mtp_has_trellis: bool,
    exl3: bool,
    /// The Inkling head screen is on: look for its tensor.
    check_inkling_head: bool,
    inkling_exl3_head: bool,
    /// QSA EXL3 checkpoints decode `embed_tokens.trellis` into BF16 in GPU memory (`EmbedTrellisW`).
    qsa_embed_hidden: Option<u64>,
    has_embed_weight: bool,
    embed_trellis_extra_bytes: u64,
    pack: MoePack,
}

impl WeightScan {
    fn read_index(
        &mut self,
        checkpoint: &Path,
        sizing: UmaSizing,
        configs: &mut FamilyConfigs,
        window: i64,
        modes: StorageModes<'_>,
    ) -> Result<(), String> {
        let Ok(text) = super::mtp_fetch::read_bounded_utf8(
            &checkpoint.join("model.safetensors.index.json"),
            super::mtp_fetch::MAX_INDEX_BYTES,
        ) else {
            return Ok(());
        };
        let Ok(doc) = pyjson::loads(&text) else { return Ok(()) };
        if let Some(Value::Dict(wm)) = doc.get("weight_map") {
            self.read_weight_map(wm, checkpoint, sizing, configs, window, modes)?;
        }
        if self.weights_bytes == 0 {
            if let Some(Value::Int(total)) = doc.get("metadata").and_then(|m| m.get("total_size")) {
                if *total > 0 {
                    self.weights_bytes = *total as u64;
                }
            }
        }
        Ok(())
    }

    fn read_weight_map(
        &mut self,
        wm: &Dict,
        checkpoint: &Path,
        sizing: UmaSizing,
        configs: &mut FamilyConfigs,
        window: i64,
        modes: StorageModes<'_>,
    ) -> Result<(), String> {
        let is_deepseekv41 = sizing == UmaSizing::DeepseekV41;
        // CheckpointIsNativeFp8Bf16 uses the trunk, not the optional MTP sidecar.
        self.exl3 = wm.contains_key("model.language_model.layers.0.linear_attn.in_proj_qkv.trellis");
        self.pack.native_fp8 =
            !self.exl3 && wm.contains_key("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
        self.mtp_has_trellis = wm.contains_key(MTP_Q_PROJ_TRELLIS);
        self.pack.mtp_fp8 = header_is_mtp_fp8(wm);
        self.has_embed_weight = wm.contains_key(EMBED_TOKENS_WEIGHT);
        let mut shards = BTreeMap::<&str, Vec<&str>>::new();
        let mut rank_shards = BTreeSet::new();
        let mut projections = 0u64;
        for (k, v) in wm {
            if k.starts_with("mtp.") {
                self.has_mtp = true;
            }
            let Some(name) = v.as_str() else {
                return Err(format!(
                    "model.safetensors.index.json weight_map entry for {k:?} is not a string"
                ));
            };
            if !is_plain_shard_name(name) {
                return Err(format!(
                    "model.safetensors.index.json weight_map shard {name:?} for {k:?} is not a plain .safetensors filename"
                ));
            }
            if is_deepseekv41 && memory_fit::is_engram_sidecar(name) {
                if let Some(cfg) = &configs.deepseekv41 {
                    projections = projections.saturating_add(memory_fit::engram_projection_bytes(k, cfg));
                }
                continue;
            }
            match name {
                "mtp.safetensors" => self.counted_mtp = true,
                "mtp4.safetensors" => self.counted_mtp4 = true,
                "vision_k6.safetensors" => self.counted_vision_k6 = true,
                _ => {}
            }
            if self.check_inkling_head && k == INKLING_HEAD {
                // Reserve conservatively when only the index is present during preflight.
                self.inkling_exl3_head = inkling_screen_shape(&checkpoint.join(name)).unwrap_or(true);
            }
            if !self.pack.native_fp8 && !self.has_embed_weight && k == EMBED_TOKENS_TRELLIS {
                if let Some(hidden) = self.qsa_embed_hidden {
                    self.embed_trellis_extra_bytes = embed_trellis_extra_bytes(&checkpoint.join(name), hidden)
                        .unwrap_or_else(|| embed_trellis_default_extra_bytes(hidden));
                }
            }
            if sizing == UmaSizing::Glm && super::glm5next_fit::is_kda_projection(k) {
                rank_shards.insert(name);
            }
            let keys = shards.entry(name).or_default();
            if is_deepseekv41 || (self.has_ple_table && is_ple_table_tensor(k)) {
                keys.push(k);
            }
        }
        if let Some(cfg) = &mut configs.glm5next {
            let rank_shards: Vec<&str> = rank_shards.into_iter().collect();
            let ranks = for_each_shard(&rank_shards, |name| super::glm5next_fit::kda_rank(&checkpoint.join(name)));
            cfg.max_kda_rank = ranks.into_iter().flatten().fold(cfg.max_kda_rank, i64::max);
        }
        let shards: Vec<(&str, Vec<&str>)> = shards.into_iter().collect();
        if self.has_ple_table {
            // The rows of a shard stay in weights_bytes when its header is unreadable or a row ends past the file.
            let tables: Vec<_> = shards.iter().filter(|(_, keys)| !keys.is_empty()).collect();
            let bytes = for_each_shard(&tables, |(shard, keys)| ple_table_bytes(&checkpoint.join(shard), keys));
            self.ple_bytes = bytes.into_iter().flatten().sum();
        }
        let mut device_bytes = match &configs.deepseekv41 {
            Some(cfg) => {
                let mtp = window != 0 && cfg.num_nextn_predict_layers > 0 && modes.draft_overlay.is_none();
                let vision = modes.vision && cfg.has_vision;
                for_each_shard(&shards, |(shard, keys)| {
                    deepseekv41_shard_bytes(&checkpoint.join(shard), keys, cfg, mtp, vision)
                })
            }
            None => Vec::new(),
        }
        .into_iter();
        let shards: Vec<PathBuf> = shards.into_iter().map(|(shard, _)| checkpoint.join(shard)).collect();
        for path in &shards {
            self.add_shard(path, device_bytes.next(), modes)?;
        }
        self.weights_bytes = self.weights_bytes.saturating_sub(self.ple_bytes);
        if let Some(tower) = &mut self.muse_vision {
            tower.charge_all(&shards);
        }
        if self.weights_bytes != 0 {
            self.weights_bytes = self.weights_bytes.saturating_add(projections);
        }
        Ok(())
    }

    /// deepseekv41: deepseekv41_shard_bytes of this shard, for a checkpoint of that family.
    fn add_shard(
        &mut self,
        path: &Path,
        deepseekv41: Option<Option<(u64, u64)>>,
        modes: StorageModes<'_>,
    ) -> Result<(), String> {
        match fs::symlink_metadata(path) {
            Ok(_) => {
                if !fs::metadata(path).is_ok_and(|m| m.is_file()) {
                    return Err(format!(
                        "indexed shard {} in model.safetensors.index.json is not a regular file",
                        path.display()
                    ));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "cannot inspect indexed shard {} in model.safetensors.index.json: {e}",
                    path.display()
                ));
            }
        }
        let mut device_bytes = None;
        if let Some(sizes) = deepseekv41 {
            if let Some((total, routed)) = sizes {
                device_bytes = Some(total);
                self.routed_expert_bytes = self.routed_expert_bytes.saturating_add(routed);
            } else if modes.expert_stream.is_some() {
                return Err(format!(
                    "DeepSeek-V4.1 expert streaming cannot account for unreadable shard header {}",
                    path.display()
                ));
            }
        }
        // Keep the file-size fallback for other families and incomplete or unreadable headers.
        if let Some(bytes) = device_bytes.or_else(|| fs::metadata(path).ok().filter(|m| m.is_file()).map(|m| m.len())) {
            self.weights_bytes = self.weights_bytes.saturating_add(bytes);
        }
        Ok(())
    }

    /// Sum the weight files of a checkpoint whose index gives no size.
    fn add_folder(&mut self, checkpoint: &Path, sizing: UmaSizing, vision: bool) {
        let Ok(entries) = fs::read_dir(checkpoint) else { return };
        let mut shards = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.ends_with(".safetensors")
                && !is_ple_sidecar_name(&s)
                && !(sizing == UmaSizing::DeepseekV41 && memory_fit::is_engram_sidecar(&s))
                && (vision || s != "vision_k6.safetensors")
            {
                if self.check_inkling_head && !self.inkling_exl3_head {
                    self.inkling_exl3_head = inkling_screen_shape(&entry.path()).unwrap_or(false);
                }
                if let Some(hidden) = self.qsa_embed_hidden {
                    if !self.has_embed_weight {
                        if let Some(extra) = embed_trellis_extra_bytes(&entry.path(), hidden) {
                            if extra == 0 {
                                self.has_embed_weight = true;
                                self.embed_trellis_extra_bytes = 0;
                            } else {
                                self.embed_trellis_extra_bytes = extra;
                            }
                        }
                    }
                }
                // Follow symlinks (HF hub snapshots symlink to ../../blobs/<oid>).
                self.add_file(&entry.path());
                shards.push(entry.path());
            }
        }
        if let Some(tower) = &mut self.muse_vision {
            tower.charge_all(&shards);
        }
    }

    /// Add the sidecars that sit outside model.safetensors.index.json.
    fn add_unindexed_sidecars(&mut self, checkpoint: &Path, vision_k6: bool) {
        // Standalone mtp.safetensors (DSpark drafter, ~606 MiB).
        if !self.counted_mtp {
            self.add_file(&checkpoint.join("mtp.safetensors"));
        }
        // Standalone mtp4.safetensors (official Dec 7 1207 BF16/FP8 MTP sidecar, ~912 MiB).
        if !self.counted_mtp4 {
            self.add_file(&checkpoint.join("mtp4.safetensors"));
        }
        // Standalone vision_k6.safetensors (~310 MiB).
        if vision_k6 && !self.counted_vision_k6 {
            self.add_file(&checkpoint.join("vision_k6.safetensors"));
        }
    }

    fn add_file(&mut self, path: &Path) {
        if let Ok(meta) = fs::metadata(path) {
            if meta.is_file() {
                self.weights_bytes = self.weights_bytes.saturating_add(meta.len());
            }
        }
    }

    fn charge_dsv41_draft_overlay(
        &mut self,
        cfg: Option<&formats::DeepseekV41Config>,
        overlay: &Path,
    ) -> Result<(), String> {
        let cfg = cfg.ok_or_else(|| "DeepSeek-V4.1 --draft-overlay needs a readable config.json".to_string())?;
        if cfg.num_nextn_predict_layers <= 0 {
            return Err("--draft-overlay requires a DeepSeek-V4.1 checkpoint with num_nextn_predict_layers > 0".into());
        }
        match fs::symlink_metadata(overlay) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!("--draft-overlay must be a regular file, not a symbolic link: {}", overlay.display()));
            }
            Ok(meta) if !meta.is_file() => {
                return Err(format!("--draft-overlay must be an existing file: {}", overlay.display()));
            }
            Err(e) => return Err(format!("cannot inspect --draft-overlay {}: {e}", overlay.display())),
            Ok(_) => {}
        }
        let bytes = if let Some((_, Value::Dict(header))) = super::mtp_fetch::read_safetensors_header(overlay) {
            let mut total = 0u64;
            for (key, value) in &header {
                if key == "__metadata__" {
                    continue;
                }
                if let Some(b) = memory_fit::deepseekv41_tensor_bytes(cfg, key, value, true, false) {
                    total = total.saturating_add(b);
                } else {
                    total = fs::metadata(overlay).map(|m| m.len()).unwrap_or(0);
                    break;
                }
            }
            total
        } else {
            fs::metadata(overlay).map(|m| m.len()).unwrap_or(0)
        };
        self.weights_bytes = self.weights_bytes.saturating_add(bytes);
        Ok(())
    }

    /// Replace the exact counted safetensors device bytes (not the padded sidecar file size)
    /// and charge the UMA cache plus both 4 KiB-padded pinned staging buffers.
    fn charge_expert_stream(
        &mut self,
        cfg: Option<&formats::DeepseekV41Config>,
        stream: &Dsv41ExpertStream,
    ) -> Result<(), String> {
        let cfg = cfg.ok_or_else(|| "DeepSeek-V4.1 expert streaming needs a readable config.json".to_string())?;
        let sidecar = dsv41_expert_sidecar_layout(cfg, stream)?;
        if self.routed_expert_bytes == 0 {
            return Err(
                "DeepSeek-V4.1 expert streaming found no main-layer routed-expert tensors in the checkpoint index"
                    .into(),
            );
        }
        self.weights_bytes = self
            .weights_bytes
            .saturating_sub(self.routed_expert_bytes)
            .saturating_add(sidecar.cache_bytes)
            .saturating_add(sidecar.staging_bytes);
        Ok(())
    }
}

fn measure_hy4flash(family: FamilyId, arena: memory_fit::hy4flash::Arena, window: i64) -> (CheckpointFootprint, SlotStorage, MoePack) {
    let has_mtp = arena.draft != 0;
    let window = if has_mtp { window } else { 0 };
    let storage = SlotStorage {
        pending_rows: 8, compact: false, pool_bf16: arena.exact || !arena.compact,
        window, kv_layout: KvCacheLayout::Fp16, has_mtp,
    };
    let fp = CheckpointFootprint {
        weights_bytes: arena.text.saturating_add(arena.vision).saturating_add(arena.draft),
        ple_bytes: 0,
        head_screen_bytes: if arena.head_screen && !arena.exact && arena.head_k == 6 {
            head_screen_total_bytes(3072, 120_832)
        } else { 0 },
        family,
        inkling2_config: None, muse_glimmer_config: None, glm5next_config: None, deepseekv41_config: None,
        slot_256k_bytes: memory_fit::hy4flash::slot_bytes(has_mtp),
        mtp_window: window,
    };
    (fp, storage, MoePack::default())
}

fn measure_storage(
    checkpoint: &Path,
    compact: bool,
    window: i64,
    modes: StorageModes<'_>,
    kv_layout: KvCacheLayout,
    pending_rows: u64,
) -> Result<(CheckpointFootprint, SlotStorage, MoePack), String> {
    let StorageModes { exact, pool, head_screen, vision, expert_stream, draft_overlay } = modes;
    let family = detect_family(checkpoint);
    let caps = family.caps();
    let policy = family.uma_policy();
    let sizing = policy.sizing;
    if sizing == UmaSizing::Hy4Flash {
        // Inventory can include incomplete downloads. Admission uses the checked sidecars from the CLI.
        let mut arena = formats::hy4flash_weights(checkpoint, window, None).unwrap_or_default();
        arena.exact = exact;
        arena.head_screen = head_screen != "0";
        if !vision { arena.vision = 0; }
        if window == 0 { arena.draft = 0; }
        return Ok(measure_hy4flash(family, arena, window));
    }
    let mut configs = FamilyConfigs::read(sizing, checkpoint);
    // Only families with a PLE n-gram table charge PLE sidecar bytes.
    let sidecar_ple_bytes = if caps.has_ple_table { ple_sidecar_bytes(checkpoint).unwrap_or(0) } else { 0 };
    let screen_on = !exact && head_screen != "0";
    let mut scan = WeightScan {
        has_ple_table: caps.has_ple_table,
        muse_vision: (vision && sizing == UmaSizing::MuseGlimmer).then(Default::default),
        check_inkling_head: sizing == UmaSizing::Inkling && screen_on,
        qsa_embed_hidden: (sizing == UmaSizing::Qsa).then_some(policy.qsa_head_screen_hidden).flatten(),
        ..WeightScan::default()
    };
    scan.read_index(checkpoint, sizing, &mut configs, window, modes)?;
    if scan.weights_bytes == 0 {
        scan.add_folder(checkpoint, sizing, vision);
    } else {
        scan.add_unindexed_sidecars(checkpoint, vision && caps.kv_pool == KvPoolKind::QsaPaged);
    }
    if let Some(tower) = scan.muse_vision.take().filter(|_| scan.weights_bytes != 0) {
        scan.weights_bytes = tower.replace_packed(scan.weights_bytes);
    }
    if scan.weights_bytes != 0 && !scan.pack.native_fp8 && !scan.has_embed_weight {
        scan.weights_bytes = scan.weights_bytes.saturating_add(scan.embed_trellis_extra_bytes);
    }
    // ResolveQsaPoolBf16: exact mode wins. Unknown formats retain a conservative FP32 budget.
    let pool_bf16 = !exact && (pool == "1" || (matches!(pool, "" | "auto") && scan.exl3));
    let kv_layout = if exact || sizing == UmaSizing::DenseQsa { KvCacheLayout::Fp16 } else { kv_layout };
    let storage = SlotStorage { pending_rows, compact, pool_bf16, window, kv_layout, has_mtp: scan.has_mtp };
    let slot_256k_bytes = configs.slot_256k_bytes(family, checkpoint, storage);
    // Inkling stores the padded projection, not just the 200,058 valid output scores.
    let head_screen_bytes = if scan.inkling_exl3_head {
        head_screen_total_bytes(2304, 201_088)
    } else {
        let hidden = policy.qsa_head_screen_hidden.filter(|_| screen_on && scan.exl3);
        hidden.map_or(0, |hidden| head_screen_total_bytes(hidden, 248_320))
    };
    if scan.weights_bytes != 0 && window != 0 {
        if let Some(overlay) = draft_overlay.filter(|_| sizing == UmaSizing::DeepseekV41) {
            scan.charge_dsv41_draft_overlay(configs.deepseekv41.as_ref(), overlay)?;
        }
    }
    if let Some(stream) = expert_stream.filter(|_| sizing == UmaSizing::DeepseekV41) {
        scan.charge_expert_stream(configs.deepseekv41.as_ref(), stream)?;
    }
    let footprint = CheckpointFootprint {
        weights_bytes: scan.weights_bytes,
        ple_bytes: scan.ple_bytes.saturating_add(sidecar_ple_bytes),
        head_screen_bytes,
        family,
        inkling2_config: configs.inkling2,
        muse_glimmer_config: configs.muse_glimmer,
        glm5next_config: configs.glm5next,
        deepseekv41_config: configs.deepseekv41,
        slot_256k_bytes,
        mtp_window: window,
    };
    let mut pack = scan.pack;
    let mtp4_path = checkpoint.join("mtp4.safetensors");
    if mtp4_path.is_file() {
        // Match weight_validation.h: mtp4.safetensors replaces the full mtp.* prefix.
        // Inspect tensor keys instead of assuming FP8 solely from the filename (turboderp uses
        // mtp4.safetensors for EXL3 K4 trellis MTP). Fail closed only when the header cannot be parsed
        // and the index did not already declare EXL3 MTP in mtp4.safetensors.
        pack.mtp_fp8 = match inspect_mtp4_sidecar(&mtp4_path) {
            Some(is_fp8) => is_fp8,
            None => !scan.counted_mtp4 || !scan.mtp_has_trellis,
        };
    }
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
    budget_bytes(host, SHARED_BUDGET_RECLAIM_GIB * KIB_PER_GIB)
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
            let dim = fp.family.uma_policy().qsa_indexer_dim;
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
        let is_qwen4_dense = fp.family.uma_policy().sizing == UmaSizing::DenseQsa;
        let dense = if is_qwen4_dense { formats::qwen4_dense_config(checkpoint).ok() } else { None };
        let private = |rows| match &dense {
            Some(cfg) => {
                let mtp = if storage.has_mtp { mtp_rows(ctx, storage.window).min(rows) } else { 0 };
                cfg.private_slot_bytes(storage.pool_bf16, storage.compact, mtp)
            }
            None => storage.private_slot_bytes(is_qwen4, rows, ctx),
        };
        let hidden = dense.as_ref().map_or_else(|| qsa::hidden_size(fp), |cfg| cfg.hidden_size as u64);
        let paged = !self.static_backend && self.short_streams == 0;
        let cache = qsa_cache_bytes(self.cache_mib, paged);
        let mut state = fp.head_screen_bytes
            .saturating_add(if is_qwen4_dense { 0 } else { moe.stage_bytes(is_qwen4).saturating_add(moe.score_growth_bytes(ctx)) })
            .saturating_add(self.auxiliary(fp, moe, hidden));
        let (kv, kv_label) = if !paged {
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
            // StoreCheckpointPayload keeps at least four recurrent states and reuses one spare.
            let checkpoint = match &dense {
                Some(cfg) => cfg.private_slot_bytes(storage.pool_bf16, storage.compact, 0),
                None => storage.recurrent_bytes(is_qwen4),
            };
            let live = (cache / checkpoint.max(1)).max(4).saturating_add(1).saturating_mul(checkpoint);
            state = state.saturating_add(slots).saturating_add(live.saturating_sub(cache));
            if fp.family.is_qsa() && super::stage_fit::uses_paged_cut(moe.prefill) {
                state = state.saturating_add(checkpoint);
            }
            (pool, label)
        };
        let ple = if !fp.family.caps().has_ple_table || self.ple_host_active { 0 } else { fp.ple_bytes };
        UmaBudget {
            weights: fp.weights_bytes.saturating_add(ple), state_and_scratch: state, kv, kv_label,
            cache,
            reserve: u64::try_from(self.reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB),
        }
    }
}

/// The GLM layout already includes the reserve. Do not borrow another 4 GiB from it.
pub fn glm5next_budget_bytes(host: &HostMemory) -> Option<u64> {
    budget_bytes(host, GLM_BUDGET_RECLAIM_GIB * KIB_PER_GIB)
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

#[cfg(test)]
mod admission_tests;
#[cfg(test)]
mod family_golden_tests;
#[cfg(test)]
pub(super) mod lora_tests;

#[cfg(test)]
mod tests {
    use super::super::run::CONVERSATION_CACHE_MIB_DEFAULT;
    use super::*;
    use std::path::PathBuf;

    use proptest::prelude::*;

    #[test]
    fn a_shard_that_fails_among_the_workers_is_read_again_alone() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let shards: Vec<(usize, AtomicUsize)> = (0..20).map(|n| (n, AtomicUsize::new(0))).collect();
        // Shard 3 fails once, shard 7 always.
        let found = for_each_shard(&shards, |(n, reads)| {
            let first = reads.fetch_add(1, Ordering::Relaxed) == 0;
            (*n != 7 && (*n != 3 || !first)).then_some(*n)
        });
        let expected: Vec<Option<usize>> = (0..20).map(|n| (n != 7).then_some(n)).collect();
        assert_eq!(found, expected);
        assert_eq!(shards[3].1.load(Ordering::Relaxed), 2);
        assert_eq!(shards[4].1.load(Ordering::Relaxed), 1);
    }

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
            let cache_mib = if cache_mib == 0 && !static_backend { 2048 } else { cache_mib };
            let host_bytes = (cache_mib + reserve_mib) as u64 * BYTES_PER_MIB;
            prop_assert_eq!(bytes, need.weights + need.state_and_scratch + need.kv + host_bytes);
            prop_assert_eq!(need.cache, cache_mib as u64 * BYTES_PER_MIB);
            prop_assert_eq!(need.reserve, reserve_mib as u64 * BYTES_PER_MIB);
            let smaller = budget(QsaLayout { ctx: ctx / 2, ..layout });
            let fewer = budget(QsaLayout { streams: streams.max(2) - 1, ..layout });
            let text = budget(QsaLayout { vision: false, ..layout });
            prop_assert!(bytes >= smaller.total() && bytes >= fewer.total());
            let width = if family == 2 { 2560 } else { 2048 };
            let slot = (72 << 20) + (ctx as u64).min(19_968 + 8190) * width * 2 + ctx as u64 * 16;
            prop_assert_eq!(bytes - text.total(), if vision { (456 << 20) + slot * streams as u64 } else { 0 });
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
            family in 0usize..4, ram in 32u64..=128, free in 0u64..=128,
            weights in 12u64..=76, floor in 1u64..=256, reserve in 1i64..=16,
        ) {
            use crate::cli::{options, zero_config};
            let dir = std::env::temp_dir().join(format!("crucible-offline-grid-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let model = ["glm5_next", "deepseek_v41", "inkling2_loop", "muse_glimmer"][family];
            fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}"}}"#)).unwrap();
            let index = format!(r#"{{"metadata":{{"total_size":{}}}}}"#, weights << 30);
            fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
            let total = Some(ram << 20);
            let host = HostMemory { mem_total_kb: total, mem_available_kb: Some(free.min(ram) << 20),
                hard_cap_kb: None,
                kfd_gfx: vec![], class: classify_mem_kb(total) };
            let mut argv = ["crucible", "--offline", "--no-state-dir", "--no-vision", dir.to_str().unwrap()].map(String::from).to_vec();
            argv.push(format!("--memory-reserve-gib={reserve}"));
            argv.push(format!("--kv-min-segments={floor}"));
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
                        kv_cache_dtype: None, expert_stream: None, draft_overlay: None,
                    };
                    // Compare the emitted layout with an independent shared-pool calculation.
                    let decision = check_serve_text_uma(&req);
                    if family >= 2 {
                        let exact = std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1");
                        let table = ((ctx as u64).div_ceil(64) + 1) * 8;
                        let (work, pool, lane) = if family == 2 {
                            (req.moe_base.inkling_workspace(streams, exact),
                             (ctx as u64).div_ceil(8192).max(floor) * (256 << 20),
                             162 * BYTES_PER_MIB + 3_833_856 + table)
                        } else {
                            let cfg = formats::MuseGlimmerConfig::model_15_30b();
                            (crate::cli::muse_fit::workspace(&cfg, streams, if exact { 256 } else { 2048 }, None, exact),
                             (ctx as u64).div_ceil(16384).max(floor) * (208 << 20),
                             78 * BYTES_PER_MIB + 64 * 13_312 + table)
                        };
                        let slots = pool + streams as u64 * lane;
                        let need = ((weights + reserve as u64) << 30) + work + slots + ((req.cache_mib as u64) << 20);
                        let budget_gib = if free == 0 { 0 } else { ram.min(free + 4) };
                        let fits = need <= budget_gib << 30;
                        prop_assert_eq!(matches!(decision, VisionUmaOutcome::Fit), fits);
                        prop_assert!(fits);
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
            if lora {
                let adapter = dir.join("adapter");
                lora_tests::write_gate(&adapter, qwen4);
                args.push(format!("--lora={}", adapter.display()));
            }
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
            let slots = memory_fit::inkling2_fits_uma(u64::MAX, 0, 0, &cfg, 8, ctx, 0, false).unwrap();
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
                    moe_base: moe, ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None, draft_overlay: None,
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
        let target = memory_fit::inkling2_fits_uma(u64::MAX, 0, 0, &cfg, 2, ctx, 0, false).unwrap();
        // 81 BF16 tensors, two rings and pending buffers, three verify buffers, taps and workspace.
        let draft = 1_198_561_792;
        let need = 15 * BYTES_PER_GIB + moe.inkling_workspace(2, false) + target + draft;
        let check = |kb| {
            let host = HostMemory { mem_total_kb: Some(kb), mem_available_kb: None, hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Small };
            check_serve_text_uma(&ServeVisionCheck {
                checkpoint: dir, host: &host, streams: 2, ctx, short_streams: 0, short_ctx: 0,
                cache_mib: 0, reserve_override_mib: Some(1024), static_backend: false, kv_min_segments: 0,
                moe_base: moe, ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None, draft_overlay: None,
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
            ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None, draft_overlay: None,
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
            moe_base: MoeFit::default(), ple_host_active: false, mtp_window: 0, kv_cache_dtype: None, expert_stream: None, draft_overlay: None,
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
            weights_bytes: 32 * BYTES_PER_GIB,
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
            let modes = StorageModes { exact, pool: "auto", head_screen, vision: false, expert_stream: None, draft_overlay: None };
            measure_storage(&dir, true, 0, modes, KvCacheLayout::Fp16, 8).unwrap().0.head_screen_bytes
        };
        let index = dir.join("model.safetensors.index.json");
        fs::write(&index, r#"{"weight_map":{"model.llm.unembed.weight":"dense.safetensors"}}"#).unwrap();
        assert_eq!(measure(false, "1"), 0);
        fs::write(&index, r#"{"weight_map":{"model.llm.unembed.trellis":"head.safetensors"}}"#).unwrap();
        assert_eq!(measure(false, "auto"), 136_060_288);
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
                StorageModes { exact, pool, head_screen, vision: false, expert_stream: None, draft_overlay: None },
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
    fn turboderp_mtp4_key_inspection_and_embed_trellis_expansion() {
        let write_header_shard = |path: &Path, header: &str| {
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend_from_slice(header.as_bytes());
            fs::write(path, data).unwrap();
        };

        // 1. turboderp 4.17bpw_h5_ng8: EXL3 mtp4.safetensors + K6 embed_tokens.trellis ([248320, 776]).
        let tmp = TempDir::new("crucible-uma-turboderp");
        let dir = &tmp.0;
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let embed_hdr = r#"{"model.language_model.embed_tokens.trellis":{"dtype":"I16","shape":[248320,776]},"model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":{"dtype":"I16","shape":[128,512,128]}}"#;
        let mtp4_exl3_hdr = r#"{"mtp.layers.0.self_attn.q_proj.trellis":{"dtype":"I16","shape":[128,512,64]}}"#;
        write_header_shard(&dir.join("model-00001.safetensors"), embed_hdr);
        write_header_shard(&dir.join("mtp4.safetensors"), mtp4_exl3_hdr);
        let shard1_len = fs::metadata(dir.join("model-00001.safetensors")).unwrap().len();
        let mtp4_len = fs::metadata(dir.join("mtp4.safetensors")).unwrap().len();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.language_model.embed_tokens.trellis":"model-00001.safetensors","model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":"model-00001.safetensors","mtp.layers.0.self_attn.q_proj.trellis":"mtp4.safetensors"}}"#,
        )
        .unwrap();

        let (fp, _, moe) = measure_checkpoint_for_run(dir, 0, None, MoeFit::default(), false, None).unwrap();
        assert!(!moe.pack.native_fp8);
        assert!(!moe.pack.mtp_fp8, "EXL3 mtp4.safetensors must not charge false FP8 MTP scratch");
        // EmbedTrellisW expands 248320*776*2 (385,392,640 B) -> 248320*2048*2 (1,017,118,720 B): +631,726,080 B.
        let expected_embed_extra = 248_320u64 * (2048 - 776) * 2;
        assert_eq!(expected_embed_extra, 631_726_080);
        assert_eq!(fp.weights_bytes, shard1_len + mtp4_len + expected_embed_extra);

        // 2. Index-only preflight with missing mtp4.safetensors + missing embed shard uses index keys & K6 fallback.
        fs::remove_file(dir.join("mtp4.safetensors")).unwrap();
        fs::remove_file(dir.join("model-00001.safetensors")).unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":20000000000},"weight_map":{"model.language_model.embed_tokens.trellis":"model-00001.safetensors","model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":"model-00001.safetensors","mtp.layers.0.self_attn.q_proj.trellis":"mtp4.safetensors"}}"#,
        )
        .unwrap();
        let (fp_idx, _, moe_idx) = measure_checkpoint_for_run(dir, 0, None, MoeFit::default(), false, None).unwrap();
        assert!(!moe_idx.pack.mtp_fp8);
        assert_eq!(fp_idx.weights_bytes, 20_000_000_000 + expected_embed_extra);

        // 3. Official Dec 7 1207 BF16/FP8 mtp4.safetensors dropped over an EXL3 index MUST set mtp_fp8 = true.
        let mtp4_fp8_hdr = r#"{"mtp.layers.0.self_attn.q_proj.weight":{"dtype":"BF16","shape":[8192,2048]},"mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv":{"dtype":"F32","shape":[4,16]}}"#;
        write_header_shard(&dir.join("mtp4.safetensors"), mtp4_fp8_hdr);
        let (_, _, moe_fp8) = measure_checkpoint_for_run(dir, 0, None, MoeFit::default(), false, None).unwrap();
        assert!(moe_fp8.pack.mtp_fp8, "BF16/FP8 mtp4.safetensors must charge FP8 MTP scratch");

        // 4. K4 embed_tokens.trellis ([248320, 520]) computes exact K4 delta; embed_tokens.weight adds 0.
        let tmp_k4 = TempDir::new("crucible-uma-embed-k4");
        let d4 = &tmp_k4.0;
        fs::write(d4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let k4_hdr = r#"{"model.language_model.embed_tokens.trellis":{"dtype":"I16","shape":[248320,520]}}"#;
        write_header_shard(&d4.join("model.safetensors"), k4_hdr);
        let k4_len = fs::metadata(d4.join("model.safetensors")).unwrap().len();
        let fp_k4 = measure_checkpoint_with(d4, true);
        assert_eq!(fp_k4.weights_bytes, k4_len + 248_320u64 * (2048 - 520) * 2);

        let weight_hdr = r#"{"model.language_model.embed_tokens.weight":{"dtype":"BF16","shape":[248320,2048]},"model.language_model.embed_tokens.trellis":{"dtype":"I16","shape":[248320,776]}}"#;
        write_header_shard(&d4.join("model.safetensors"), weight_hdr);
        let w_len = fs::metadata(d4.join("model.safetensors")).unwrap().len();
        assert_eq!(measure_checkpoint_with(d4, true).weights_bytes, w_len);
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

    /// Official Qwen4 FP8 keeps the PLE table in the model shards: some hold only table rows, one also holds weights.
    #[test]
    fn measure_checkpoint_counts_the_ple_table_in_model_shards_apart_from_the_weights() {
        let tmp = TempDir::new("crucible-uma-indexed-ple");
        let dir = &tmp.0;
        let table = |tensor: &str| format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.{tensor}");
        let trunk = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight".to_string();
        // Each tensor is (name, bytes). Returns the file size.
        let write = |file: &str, tensors: &[(String, usize)]| {
            let mut at = 0;
            let entries: Vec<String> = tensors
                .iter()
                .map(|(name, bytes)| {
                    let start = at;
                    at += bytes;
                    format!(r#""{name}":{{"dtype":"F8_E4M3","shape":[1,{bytes}],"data_offsets":[{start},{at}]}}"#)
                })
                .collect();
            let header = format!("{{{}}}", entries.join(","));
            let mut data = (header.len() as u64).to_le_bytes().to_vec();
            data.extend_from_slice(header.as_bytes());
            data.resize(data.len() + at, 0);
            fs::write(dir.join(file), &data).unwrap();
            data.len() as u64
        };
        let index = |shards: &[(&str, &[(String, usize)])]| {
            let map: Vec<String> = shards
                .iter()
                .flat_map(|(file, tensors)| tensors.iter().map(move |(name, _)| format!(r#""{name}":"{file}""#)))
                .collect();
            fs::write(dir.join("model.safetensors.index.json"), format!(r#"{{"weight_map":{{{}}}}}"#, map.join(",")))
                .unwrap();
        };
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();

        let rows = [(table("shard_0.weight"), 3000), (table("shard_1.weight"), 2000)];
        let mixed = [(table("shard_2.weight"), 700), (table("weight_scale"), 4), (trunk.clone(), 5000)];
        let (first, second) = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors");
        let files = write(first, &rows) + write(second, &mixed);
        index(&[(first, &rows), (second, &mixed)]);
        let fp = measure_checkpoint_with(dir, true);
        assert_eq!(fp.ple_bytes, 5700);
        assert_eq!(fp.weights_bytes, files - 5700);

        // CRUCIBLE_PLE_HOST=1 leaves the table on disk. Without it the table is GPU memory, and the need is unchanged.
        let need = |ple_host_active| {
            let run = StorageModes {
                exact: false, pool: "auto", head_screen: "auto", vision: false, expert_stream: None, draft_overlay: None,
            };
            let (fp, storage, pack) = measure_storage(dir, true, 0, run, KvCacheLayout::Fp16, 8).unwrap();
            let layout = QsaLayout {
                streams: 1, ctx: 4096, short_streams: 0, short_ctx: 0, static_backend: false, kv_min_segments: 0,
                cache_mib: 0, reserve_mib: 0, ple_host_active, vision: false,
            };
            layout.budget(dir, &fp, storage, MoeFit { pack, ..MoeFit::default() }).weights
        };
        assert_eq!((need(true), need(false)), (files - 5700, files));

        // A table sidecar outside the index adds to the indexed rows.
        let sidecar = dir.join("ngram_embedding-00001-of-00001.safetensors");
        fs::write(&sidecar, [0u8; 900]).unwrap();
        let fp = measure_checkpoint_with(dir, true);
        assert_eq!((fp.ple_bytes, fp.weights_bytes), (6600, files - 5700));
        fs::remove_file(&sidecar).unwrap();

        // Table rows that end past the file stay in the weights.
        let partial = fs::metadata(dir.join(first)).unwrap().len() - 1;
        fs::File::options().write(true).open(dir.join(first)).unwrap().set_len(partial).unwrap();
        let fp = measure_checkpoint_with(dir, true);
        assert_eq!((fp.ple_bytes, fp.weights_bytes), (700, files - 1 - 700));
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
        }.budget(&dir, &fp_vis, st_vis, moe_vis);
        let need_32k = need(32_768, 0);
        let need_256k = need(262_144, 0);
        let need_524k = need(524_288, 0);
        let need_short = need(262_144, 1);
        assert!(need_32k.total() < need_256k.total() && need_256k.total() < need_524k.total());
        // Compare KV directly: only the paged layout pays for the checkpoint store and cut buffer.
        assert!(need_256k.kv < need_short.kv, "the short slot disables the shared pool");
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
        let images = 2 * ((72 << 20) + (19_968 + 8190) * 4096 * 2) + (262_144 + 32_768 + 8) * 16;
        assert_eq!(need_short.total(), fp_vis.weights_bytes + QWEN_VISION_SCRATCH_BYTES + images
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
            // The block scores of a 2048-row pass grow with the context. The reserve covers 256K.
            assert_eq!(mixed, moe.stage_bytes(is_qwen4) + 2048 * 262_144 + 2 * storage.serve_slot_bytes(is_qwen4, 524_288, 524_288)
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
            StorageModes { exact: false, pool: "auto", head_screen: "auto", vision: false, expert_stream: None, draft_overlay: None },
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
                draft_overlay: None,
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
            draft_overlay: None,
        };
        assert!(matches!(check_serve_text_uma(&make_req(&host_fit)), VisionUmaOutcome::Fit));
        assert!(matches!(check_serve_vision_uma(&make_req(&host_fit)), VisionUmaOutcome::Refuse(_)));
        match check_serve_text_uma(&make_req(&host_tight)) {
            VisionUmaOutcome::Refuse(msg) => assert!(msg.contains("Muse-Glimmer"), "msg={msg}"),
            VisionUmaOutcome::Fit => panic!("expected Muse-Glimmer refusal at need-1 KiB"),
            VisionUmaOutcome::DegradeToText(msg) => panic!("unexpected degrade: {msg}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtf09_weight_scan_read_index_rejects_fifo_and_oversized_index() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("crucible-vtf09-uma-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let modes = StorageModes {
        exact: false,
        pool: "auto",
        head_screen: "auto",
        vision: false,
        expert_stream: None,
        draft_overlay: None,
    };

        // 1. FIFO at model.safetensors.index.json must return immediately without blocking.
        let fifo = dir.join("model.safetensors.index.json");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let dir_clone = dir.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let mut scan = WeightScan::default();
            let mut configs = FamilyConfigs::default();
            let res = scan.read_index(&dir_clone, UmaSizing::Qsa, &mut configs, 0, modes);
            let _ = tx.send((res, scan.weights_bytes));
        });
        let (res, bytes) = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("WeightScan::read_index blocked on FIFO");
            }
        };
        assert!(res.is_ok());
        assert_eq!(bytes, 0);
        fs::remove_file(&fifo).unwrap();

        // 2. 9 MiB valid JSON index succeeds (<= 64 MiB cap); > MAX_INDEX_BYTES is rejected.
        let prefix = br#"{"metadata":{"total_size":12345}}"#;
        let mut nine = Vec::with_capacity(9 << 20);
        nine.extend_from_slice(prefix);
        nine.resize(9 << 20, b' ');
        fs::write(&fifo, &nine).unwrap();
        let mut ok_scan = WeightScan::default();
        let mut ok_configs = FamilyConfigs::default();
        ok_scan.read_index(&dir, UmaSizing::Qsa, &mut ok_configs, 0, modes).unwrap();
        assert_eq!(ok_scan.weights_bytes, 12345, "9 MiB index.json (<= 64 MiB) must be parsed");

        let mut big_f = fs::File::create(&fifo).unwrap();
        std::io::Write::write_all(&mut big_f, prefix).unwrap();
        big_f.set_len(crate::cli::mtp_fetch::MAX_INDEX_BYTES + 1).unwrap();
        drop(big_f);
        let mut scan = WeightScan::default();
        let mut configs = FamilyConfigs::default();
        scan.read_index(&dir, UmaSizing::Qsa, &mut configs, 0, modes).unwrap();
        assert_eq!(scan.weights_bytes, 0, "oversized index.json (> MAX_INDEX_BYTES) must not be parsed");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cru_h5_weight_scan_rejects_dot_empty_non_safetensors_and_dir_shards() {
        let tmp = TempDir::new("crucible-cru-h5-weight-map");
        let dir = &tmp.0;
        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let shard_bytes = 1_048_576u64;
        fs::write(dir.join("model-00001.safetensors"), vec![0u8; shard_bytes as usize]).unwrap();
        fs::create_dir_all(dir.join("dir.safetensors")).unwrap();

        // 1. "." shard name with metadata.total_size must fail closed rather than skip or stat the directory.
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":21474836480},"weight_map":{"w":"."}}"#,
        )
        .unwrap();
        assert!(measure_checkpoint_for_run(dir, 0, None, MoeFit::default(), false, None).is_err());
        assert_eq!(measure_checkpoint_with(dir, true).weights_bytes, u64::MAX);

        // 2. "", ".", "..", non-.safetensors, directory shard, hidden, and backslash names must all fail closed.
        for bad_shard in ["", ".", "..", "config.json", "dir.safetensors", ".hidden.safetensors", "sub\\\\a.safetensors"] {
            fs::write(
                dir.join("model.safetensors.index.json"),
                format!(r#"{{"weight_map":{{"w":"{bad_shard}"}}}}"#),
            )
            .unwrap();
            assert!(
                measure_checkpoint_for_run(dir, 0, None, MoeFit::default(), false, None).is_err(),
                "bad shard {bad_shard:?} must fail closed in measure_checkpoint_for_run"
            );
            assert_eq!(
                measure_checkpoint_with(dir, true).weights_bytes,
                u64::MAX,
                "bad shard {bad_shard:?} must fail closed to u64::MAX in measure_checkpoint_with"
            );
        }
    }

    #[test]
    fn r1_h1_weight_map_repros_a_b_c_fail_closed() {
        let host = HostMemory {
            mem_total_kb: Some(128 << 20),
            mem_available_kb: Some(120 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let assert_refused = |dir: &Path, case: &str| {
            assert!(
                measure_checkpoint_for_run(dir, 0, None, MoeFit::default(), false, None).is_err(),
                "{case}: measure_checkpoint_for_run must return Err"
            );
            assert_eq!(
                measure_checkpoint_with(dir, true).weights_bytes,
                u64::MAX,
                "{case}: measure_checkpoint_with must fail closed to u64::MAX"
            );
            assert_eq!(
                measure_checkpoint(dir).weights_bytes,
                u64::MAX,
                "{case}: measure_checkpoint must fail closed to u64::MAX"
            );
            assert_eq!(
                measure_checkpoint_for_window(dir, 0, None, MoeFit::default()).0.weights_bytes,
                u64::MAX,
                "{case}: measure_checkpoint_for_window must fail closed to u64::MAX"
            );
            let argv = ["crucible", "--offline", "--no-state-dir", "--no-vision", dir.to_str().unwrap()]
                .map(String::from);
            assert!(
                crate::cli::zero_config::prepare_serve_with(
                    &argv,
                    None,
                    &host,
                    &Default::default(),
                    &Default::default(),
                )
                .is_err(),
                "{case}: prepare_serve_with must refuse invalid weight_map"
            );
            let text_uma = check_serve_text_uma(&ServeVisionCheck {
                checkpoint: dir,
                host: &host,
                mtp_window: 0,
                kv_cache_dtype: None,
                moe_base: MoeFit::default(),
                ple_host_active: false,
                static_backend: false,
                streams: 1,
                ctx: 4096,
                short_streams: 0,
                short_ctx: 0,
                cache_mib: 0,
                reserve_override_mib: None,
                kv_min_segments: 0,
                expert_stream: None,
                draft_overlay: None,
            });
            assert!(
                matches!(text_uma, VisionUmaOutcome::Refuse(_)),
                "{case}: check_serve_text_uma must return Refuse"
            );
        };

        // Repro A: non-.safetensors shard (`weights.bin`) with no metadata.total_size must fail closed.
        let repro_a = TempDir::new("crucible-r1-h1-repro-a");
        fs::write(repro_a.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(repro_a.0.join("weights.bin"), vec![0u8; 4096]).unwrap();
        fs::write(
            repro_a.0.join("model.safetensors.index.json"),
            r#"{"weight_map":{"w":"weights.bin"}}"#,
        )
        .unwrap();
        assert_refused(&repro_a.0, "Repro A (weights.bin)");

        // Repro B: valid tiny.safetensors paired with leading-dot (.big.safetensors) or non-safetensors (big.bin).
        let repro_b = TempDir::new("crucible-r1-h1-repro-b");
        fs::write(repro_b.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(repro_b.0.join("tiny.safetensors"), vec![0u8; 128]).unwrap();
        fs::write(repro_b.0.join(".big.safetensors"), vec![0u8; 4096]).unwrap();
        fs::write(repro_b.0.join("big.bin"), vec![0u8; 4096]).unwrap();
        for (case, hidden_name) in [
            ("Repro B (.big.safetensors)", ".big.safetensors"),
            ("Repro B (big.bin)", "big.bin"),
        ] {
            fs::write(
                repro_b.0.join("model.safetensors.index.json"),
                format!(
                    r#"{{"metadata":{{"total_size":85899345920}},"weight_map":{{"a":"tiny.safetensors","b":"{hidden_name}"}}}}"#
                ),
            )
            .unwrap();
            assert_refused(&repro_b.0, case);
        }

        // Repro C: valid tiny.safetensors paired with ".", "../x.safetensors", real directory "dir.safetensors",
        // non-string JSON value, or dangling symlink.
        let repro_c = TempDir::new("crucible-r1-h1-repro-c");
        fs::write(repro_c.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(repro_c.0.join("tiny.safetensors"), vec![0u8; 128]).unwrap();
        fs::create_dir_all(repro_c.0.join("dir.safetensors")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            repro_c.0.join("nonexistent-target.safetensors"),
            repro_c.0.join("dangling.safetensors"),
        )
        .unwrap();
        let mut cases = vec![
            ("Repro C (.)", r#"{"weight_map":{"a":"tiny.safetensors","b":"."}}"#),
            ("Repro C (../x.safetensors)", r#"{"weight_map":{"a":"tiny.safetensors","b":"../x.safetensors"}}"#),
            ("Repro C (dir.safetensors)", r#"{"weight_map":{"a":"tiny.safetensors","b":"dir.safetensors"}}"#),
            ("Repro C (non-string value)", r#"{"weight_map":{"a":"tiny.safetensors","b":123}}"#),
        ];
        #[cfg(unix)]
        cases.push((
            "Repro C (dangling symlink)",
            r#"{"weight_map":{"a":"tiny.safetensors","b":"dangling.safetensors"}}"#,
        ));
        for (case, index_json) in cases {
            fs::write(repro_c.0.join("model.safetensors.index.json"), index_json).unwrap();
            assert_refused(&repro_c.0, case);
        }

        // Valid controls: HF-style symlink to regular file and index-only absent shard must still work.
        let control = TempDir::new("crucible-r1-h1-control");
        fs::write(control.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(
            control.0.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":21474836480},"weight_map":{"a":"absent.safetensors"}}"#,
        )
        .unwrap();
        let (absent_fp, _, _) = measure_checkpoint_for_run(&control.0, 0, None, MoeFit::default(), false, None)
            .expect("index-only preflight with absent plain shard must still succeed");
        assert_eq!(absent_fp.weights_bytes, 21_474_836_480);

        #[cfg(unix)]
        {
            fs::write(control.0.join("blob.bin"), vec![0u8; 256]).unwrap();
            std::os::unix::fs::symlink(control.0.join("blob.bin"), control.0.join("linked.safetensors")).unwrap();
            fs::write(
                control.0.join("model.safetensors.index.json"),
                r#"{"weight_map":{"a":"linked.safetensors"}}"#,
            )
            .unwrap();
            let (sym_fp, _, _) = measure_checkpoint_for_run(&control.0, 0, None, MoeFit::default(), false, None)
                .expect("symlinked plain .safetensors shard pointing to regular file must succeed");
            assert_eq!(sym_fp.weights_bytes, 256);
        }
    }

    #[test]
    fn deepseekv41_draft_overlay_replaces_base_mtp_weight_accounting() {
        let dir = TempDir::new("crucible-uma-dsv41-overlay");
        fs::write(
            dir.0.join("config.json"),
            r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128,"num_nextn_predict_layers":1}}"#,
        )
        .unwrap();
        let make_st = |header: &str| {
            let mut out = (header.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(header.as_bytes());
            out
        };
        let base_header = r#"{"model.layers.0.attn_norm.weight":{"dtype":"BF16","shape":[128],"data_offsets":[0,256]},"mtp.0.attn_norm.weight":{"dtype":"BF16","shape":[128],"data_offsets":[256,512]},"mtp.0.ffn.experts.0.w1.weight":{"dtype":"BF16","shape":[128,128],"data_offsets":[512,33280]}}"#;
        fs::write(dir.0.join("base.safetensors"), make_st(base_header)).unwrap();
        fs::write(
            dir.0.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.attn_norm.weight":"base.safetensors","mtp.0.attn_norm.weight":"base.safetensors","mtp.0.ffn.experts.0.w1.weight":"base.safetensors"}}"#,
        )
        .unwrap();
        // Overlay replaces BF16 expert (65,536 B on device) with EXL3 2-bit trellis (16,384 B) + scales (512 B) + mul1 (0 B).
        let overlay = dir.0.join("dspark_overlay.safetensors");
        let overlay_header = r#"{"__metadata__":{"crucible_provenance":"public"},"mtp.0.attn_norm.weight":{"dtype":"BF16","shape":[128],"data_offsets":[0,256]},"mtp.0.ffn.experts.0.w1.trellis":{"dtype":"I16","shape":[8,8,32],"data_offsets":[256,4352]},"mtp.0.ffn.experts.0.w1.suh":{"dtype":"F16","shape":[128],"data_offsets":[4352,4608]},"mtp.0.ffn.experts.0.w1.svh":{"dtype":"F16","shape":[128],"data_offsets":[4608,4864]},"mtp.0.ffn.experts.0.w1.mul1":{"dtype":"I32","shape":[],"data_offsets":[4864,4868]}}"#;
        fs::write(&overlay, make_st(overlay_header)).unwrap();

        let (base_no_mtp, _, _) =
            measure_checkpoint_for_run_with_overlay(&dir.0, 0, None, MoeFit::default(), false, None, None).unwrap();
        let (base_with_mtp, _, _) =
            measure_checkpoint_for_run_with_overlay(&dir.0, 4096, None, MoeFit::default(), false, None, None).unwrap();
        let (overlaid, _, _) = measure_checkpoint_for_run_with_overlay(
            &dir.0,
            4096,
            None,
            MoeFit::default(),
            false,
            None,
            Some(&overlay),
        )
        .unwrap();
        let trunk_norm = 128 * 4;
        let base_mtp = 128 * 4 + 128 * 128 * 4;
        let overlay_mtp = 128 * 4 + (8 * 8 * 32 * 2) + 256 + 256;
        assert_eq!(base_no_mtp.weights_bytes, trunk_norm);
        assert_eq!(base_with_mtp.weights_bytes, trunk_norm + base_mtp);
        assert_eq!(overlaid.weights_bytes, trunk_norm + overlay_mtp);

        #[cfg(unix)]
        {
            let link = dir.0.join("overlay_link.safetensors");
            std::os::unix::fs::symlink(&overlay, &link).unwrap();
            let err = measure_checkpoint_for_run_with_overlay(
                &dir.0,
                4096,
                None,
                MoeFit::default(),
                false,
                None,
                Some(&link),
            )
            .err()
            .expect("symlinked overlay must be refused in UMA accounting");
            assert!(err.contains("symbolic link"), "{err}");
        }
    }
}
