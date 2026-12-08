//! Automatic RAM / context / conversation-cache fit for 96 GB and 128 GB Strix Halo UMA hosts (Pillar 2 M3b).
//!
//! Reads `/proc/meminfo` (`MemTotal`, `MemAvailable`), KFD topology (`/sys/class/kfd/kfd/topology/nodes`), and
//! checkpoint weight footprint (`model.safetensors.index.json` / `*.safetensors` + `ngram_embedding.safetensors`) to
//! pick safe defaults for `--streams`, `--ctx`, `--short-streams`, `--short-ctx`, and `--conversation-cache-mib`
//! whenever the user did not supply those flags explicitly.
use super::formats;
use super::memory_fit;
use super::rocm_setup;
use super::run::{CONVERSATION_CACHE_MIB_DEFAULT, CTX_DEFAULT, HOST_RESERVE_MIB_DEFAULT};
use crucible_chat::pyjson;
use crucible_chat::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const KIB_PER_GIB: u64 = 1024 * 1024;
const BYTES_PER_MIB: u64 = 1 << 20;
const BYTES_PER_GIB: u64 = 1 << 30;
/// 128 GB Strix Halo class threshold (matches `tools/crucible_cli/machine.py::FULL_MIN_KB`).
pub const FULL_MIN_KB: u64 = 120 * KIB_PER_GIB;
/// 96 GB Strix Halo class threshold (matches `tools/crucible_cli/machine.py::MID_MIN_KB`).
pub const MID_MIN_KB: u64 = 88 * KIB_PER_GIB;
/// Default Qwen4 host PLE headroom when `ngram_embedding.safetensors` is present and size cannot be read.
const QWEN4_PLE_FALLBACK_BYTES: u64 = 10_737_418_240; // ~10.0 GiB
/// Approximate per-slot KV + recurrent state bytes at 262,144 context (~7 GiB per full slot on Flash-Next/Qwen4).
const FULL_SLOT_256K_BYTES: u64 = 7 * BYTES_PER_GIB;
const CACHE_96G_MIB: i64 = 4096;
const CACHE_TIGHT_MIB: i64 = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryClass {
    Full128G,
    Mid96G,
    Small,
    Unknown,
}

impl MemoryClass {
    pub fn label(self) -> &'static str {
        match self {
            MemoryClass::Full128G => "128 GB",
            MemoryClass::Mid96G => "96 GB",
            MemoryClass::Small => "small (<88 GiB)",
            MemoryClass::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostMemory {
    pub mem_total_kb: Option<u64>,
    pub mem_available_kb: Option<u64>,
    pub kfd_gfx: Vec<String>,
    pub class: MemoryClass,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointFootprint {
    pub weights_bytes: u64,
    pub ple_bytes: u64,
    pub is_qwen4: bool,
    pub is_qwen4_dense: bool,
    pub is_hy4: bool,
    pub is_inkling2: bool,
    pub inkling2_config: Option<formats::Inkling2Config>,
    pub slot_256k_bytes: u64,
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
        Some(_) => MemoryClass::Small,
    }
}

/// Parse `MemTotal` and `MemAvailable` (in KiB) from `/proc/meminfo` text.
pub fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next().and_then(|s| s.parse::<u64>().ok())) {
            (Some("MemTotal:"), Some(v)) => total = Some(v),
            (Some("MemAvailable:"), Some(v)) => avail = Some(v),
            _ => {}
        }
    }
    (total, avail)
}

/// Probe host memory from `<proc_root>/meminfo` and `<sysfs_root>/class/kfd/kfd/topology/nodes`.
pub fn probe_host(proc_root: &Path, sysfs_root: &Path) -> HostMemory {
    let (mem_total_kb, mem_available_kb) =
        fs::read_to_string(proc_root.join("meminfo")).map(|t| parse_meminfo(&t)).unwrap_or((None, None));
    let kfd_gfx = rocm_setup::kfd_gfx_targets(sysfs_root);
    let class = classify_mem_kb(mem_total_kb);
    HostMemory { mem_total_kb, mem_available_kb, kfd_gfx, class }
}

/// Compute checkpoint weight footprint and n-gram PLE table size on disk using the active `CRUCIBLE_COMPACT_STATE`
/// environment setting (engine default: `0`, i.e., `compact_state = false`).
pub fn measure_checkpoint(checkpoint: &Path) -> CheckpointFootprint {
    let compact_state = std::env::var("CRUCIBLE_COMPACT_STATE").ok().as_deref() == Some("1");
    measure_checkpoint_with(checkpoint, compact_state)
}

/// Same as [`measure_checkpoint`], with explicit `compact_state` for deterministic tests and callers.
pub fn measure_checkpoint_with(checkpoint: &Path, compact_state: bool) -> CheckpointFootprint {
    let is_qwen4_dense = formats::is_qwen4_dense(checkpoint);
    let is_qwen4 = is_qwen4_dense || formats::is_qwen4_moe(checkpoint);
    let is_hy4 = formats::is_hy4(checkpoint);
    let is_inkling2 = formats::is_inkling2(checkpoint);
    let inkling2_config = if is_inkling2 { formats::inkling2_config(checkpoint).ok() } else { None };
    let ple_path = checkpoint.join("ngram_embedding.safetensors");
    // Qwen4-27B dense has no PLE table (has_ple=false); never charge stray files as PLE overhead.
    let ple_bytes = if !is_qwen4_dense && ple_path.is_file() {
        fs::metadata(&ple_path).map(|m| m.len()).unwrap_or(QWEN4_PLE_FALLBACK_BYTES)
    } else {
        0
    };

    let mut weights_bytes: u64 = 0;
    let mut counted_mtp = false;
    let mut has_mtp = false;
    let index_path = checkpoint.join("model.safetensors.index.json");
    if let Ok(text) = fs::read_to_string(&index_path) {
        if let Ok(doc) = pyjson::loads(&text) {
            if let Some(Value::Dict(wm)) = doc.get("weight_map") {
                let mut shards = BTreeSet::new();
                for (k, v) in wm {
                    if k.starts_with("mtp.") {
                        has_mtp = true;
                    }
                    if let Some(name) = v.as_str() {
                        if !name.contains("..") && !name.contains('/') {
                            if name == "mtp.safetensors" {
                                counted_mtp = true;
                            }
                            shards.insert(name.to_string());
                        }
                    }
                }
                for shard in shards {
                    if let Ok(meta) = fs::metadata(checkpoint.join(shard)) {
                        weights_bytes = weights_bytes.saturating_add(meta.len());
                    }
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
    let slot_256k_bytes = if is_qwen4_dense {
        let mtp_rows = if has_mtp { CTX_DEFAULT } else { 0 };
        formats::qwen4_dense_config(checkpoint)
            .map(|cfg| cfg.slot_state_bytes(CTX_DEFAULT, false, compact_state, mtp_rows))
            .unwrap_or(FULL_SLOT_256K_BYTES)
    } else {
        FULL_SLOT_256K_BYTES
    };
    if weights_bytes == 0 {
        if let Ok(entries) = fs::read_dir(checkpoint) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.ends_with(".safetensors") && s != "ngram_embedding.safetensors" {
                    // Follow symlinks (HF hub snapshots symlink to ../../blobs/<oid>).
                    if let Ok(meta) = fs::metadata(entry.path()) {
                        weights_bytes = weights_bytes.saturating_add(meta.len());
                    }
                }
            }
        }
    } else if !counted_mtp {
        // Standalone mtp.safetensors (DSpark drafter, ~606 MiB) sits outside model.safetensors.index.json.
        if let Ok(meta) = fs::metadata(checkpoint.join("mtp.safetensors")) {
            weights_bytes = weights_bytes.saturating_add(meta.len());
        }
    }
    CheckpointFootprint {
        weights_bytes,
        ple_bytes,
        is_qwen4,
        is_qwen4_dense,
        is_hy4,
        is_inkling2,
        inkling2_config,
        slot_256k_bytes,
    }
}

/// Effective UMA budget in bytes using `MemTotal` capped by `MemAvailable + 4 GiB` when both are known.
pub fn effective_budget_bytes(host: &HostMemory) -> Option<u64> {
    let total_bytes = host.mem_total_kb.map(|kb| kb.saturating_mul(1024));
    let avail_bytes = host.mem_available_kb.map(|kb| kb.saturating_mul(1024));
    match (total_bytes, avail_bytes) {
        (Some(t), Some(a)) => Some(t.min(a.saturating_add(4 * BYTES_PER_GIB))),
        (Some(t), None) => Some(t),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

pub fn reserve_mib_for_class(class: MemoryClass) -> i64 {
    match class {
        MemoryClass::Full128G | MemoryClass::Unknown => HOST_RESERVE_MIB_DEFAULT,
        MemoryClass::Mid96G => 8192,
        MemoryClass::Small => 6144,
    }
}

fn recommend_inkling2_defaults(
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    budget_bytes: u64,
    reserve_mib: i64,
) -> UmaDefaults {
    let cfg = ckpt.inkling2_config.clone().unwrap_or_else(|| formats::Inkling2Config::mini(true));
    let reserve_bytes = (reserve_mib as u64).saturating_mul(BYTES_PER_MIB);
    let candidates: &[(i64, i64, i64)] = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => &[
            (4, CTX_DEFAULT.min(cfg.max_position_embeddings), CONVERSATION_CACHE_MIB_DEFAULT),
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
        MemoryClass::Small => &[
            (1, 65_536.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
            (1, 32_768.min(cfg.max_position_embeddings), CACHE_TIGHT_MIB),
        ],
    };
    for &(streams, ctx, cache_mib) in candidates {
        if ckpt.weights_bytes == 0
            || memory_fit::inkling2_fits_uma(
                budget_bytes,
                ckpt.weights_bytes,
                reserve_bytes,
                &cfg,
                streams,
                ctx,
                cache_mib,
                cfg.has_mtp,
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

/// Pick safe UMA defaults for `host` and `ckpt` (respecting `ple_host` residency).
/// Returns `None` for Hy4 checkpoints (single-slot fixed contract).
pub fn recommend_defaults(host: &HostMemory, ckpt: &CheckpointFootprint, ple_host: bool) -> Option<UmaDefaults> {
    if ckpt.is_hy4 {
        return None;
    }
    let Some(budget_bytes) = effective_budget_bytes(host) else {
        return Some(full_128g_defaults(host.class));
    };
    let reserve_mib = reserve_mib_for_class(host.class);
    if ckpt.is_inkling2 {
        return Some(recommend_inkling2_defaults(host, ckpt, budget_bytes, reserve_mib));
    }
    let ple_overhead = if !ckpt.is_qwen4_dense && ple_host && ckpt.ple_bytes > 0 { ckpt.ple_bytes } else { 0 };
    let fixed_bytes = ckpt
        .weights_bytes
        .saturating_add(ple_overhead)
        .saturating_add((reserve_mib as u64).saturating_mul(BYTES_PER_MIB));
    let headroom = budget_bytes.saturating_sub(fixed_bytes);
    let slot_bytes = if ckpt.slot_256k_bytes > 0 { ckpt.slot_256k_bytes } else { FULL_SLOT_256K_BYTES };

    match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => {
            // 128 GB Strix Halo default: 4 x 262,144 + 9,700 MiB cache when headroom fits comfortably.
            let cache_bytes = (CONVERSATION_CACHE_MIB_DEFAULT as u64) * BYTES_PER_MIB;
            if ckpt.weights_bytes == 0 || headroom >= slot_bytes.saturating_mul(4).saturating_add(cache_bytes) {
                Some(full_128g_defaults(host.class))
            } else if headroom >= slot_bytes.saturating_mul(2).saturating_add((CACHE_96G_MIB as u64) * BYTES_PER_MIB) {
                // Tighter headroom on 128 GB (e.g. 80-95 GB pack with background memory pressure): 2 full + 2 short.
                Some(UmaDefaults {
                    class: host.class,
                    streams: 4,
                    ctx: CTX_DEFAULT,
                    short_streams: 2,
                    short_ctx: 65536,
                    conversation_cache_mib: CACHE_96G_MIB,
                    host_reserve_mib: reserve_mib,
                })
            } else {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 2,
                    ctx: CTX_DEFAULT,
                    short_streams: 0,
                    short_ctx: 0,
                    conversation_cache_mib: CACHE_96G_MIB,
                    host_reserve_mib: reserve_mib,
                })
            }
        }
        MemoryClass::Mid96G => {
            // 96 GB Strix Halo: dense ~14-18 GB packs (no PLE table) can fit 4 full 256K streams; MoE ~30 GB packs
            // fit 3 streams (2 full + 1 short); larger Flash-Next packs use 2 streams.
            let cache_bytes = (CACHE_96G_MIB as u64) * BYTES_PER_MIB;
            if ckpt.is_qwen4_dense && ckpt.weights_bytes > 0 && headroom >= slot_bytes.saturating_mul(4).saturating_add(cache_bytes) {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 4,
                    ctx: CTX_DEFAULT,
                    short_streams: 0,
                    short_ctx: 0,
                    conversation_cache_mib: CACHE_96G_MIB,
                    host_reserve_mib: reserve_mib,
                })
            } else if ckpt.is_qwen4 && ckpt.weights_bytes > 0 && headroom >= slot_bytes.saturating_mul(3).saturating_add(cache_bytes) {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 3,
                    ctx: CTX_DEFAULT,
                    short_streams: 1,
                    short_ctx: 65536,
                    conversation_cache_mib: CACHE_96G_MIB,
                    host_reserve_mib: reserve_mib,
                })
            } else if headroom >= slot_bytes.saturating_mul(2).saturating_add(cache_bytes) || ckpt.weights_bytes == 0 {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 2,
                    ctx: CTX_DEFAULT,
                    short_streams: 0,
                    short_ctx: 0,
                    conversation_cache_mib: CACHE_96G_MIB,
                    host_reserve_mib: reserve_mib,
                })
            } else {
                Some(UmaDefaults {
                    class: host.class,
                    streams: 2,
                    ctx: 131072,
                    short_streams: 1,
                    short_ctx: 32768,
                    conversation_cache_mib: CACHE_TIGHT_MIB,
                    host_reserve_mib: reserve_mib,
                })
            }
        }
        MemoryClass::Small => Some(UmaDefaults {
            class: host.class,
            streams: 1,
            ctx: 32768,
            short_streams: 0,
            short_ctx: 0,
            conversation_cache_mib: CACHE_TIGHT_MIB,
            host_reserve_mib: reserve_mib,
        }),
    }
}

fn full_128g_defaults(class: MemoryClass) -> UmaDefaults {
    UmaDefaults {
        class,
        streams: 4,
        ctx: CTX_DEFAULT,
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: CONVERSATION_CACHE_MIB_DEFAULT,
        host_reserve_mib: HOST_RESERVE_MIB_DEFAULT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_meminfo_and_classify_tiers() {
        let txt = "MemTotal:       131156768 kB\nMemFree:         2000000 kB\nMemAvailable:   120000000 kB\n";
        assert_eq!(parse_meminfo(txt), (Some(131_156_768), Some(120_000_000)));
        assert_eq!(classify_mem_kb(Some(131_156_768)), MemoryClass::Full128G);
        assert_eq!(classify_mem_kb(Some(96 * KIB_PER_GIB)), MemoryClass::Mid96G);
        assert_eq!(classify_mem_kb(Some(64 * KIB_PER_GIB)), MemoryClass::Small);
        assert_eq!(classify_mem_kb(None), MemoryClass::Unknown);
    }

    #[test]
    fn recommend_defaults_for_128g_and_96g_strix_halo() {
        let host_128 = HostMemory {
            mem_total_kb: Some(125 * KIB_PER_GIB),
            mem_available_kb: Some(120 * KIB_PER_GIB),
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let host_96 = HostMemory {
            mem_total_kb: Some(93 * KIB_PER_GIB),
            mem_available_kb: Some(88 * KIB_PER_GIB),
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Mid96G,
        };
        let q4_408 = CheckpointFootprint {
            weights_bytes: 20 * BYTES_PER_GIB,
            ple_bytes: 10 * BYTES_PER_GIB,
            is_qwen4: true,
            is_qwen4_dense: false,
            is_hy4: false,
            is_inkling2: false,
            inkling2_config: None,
            slot_256k_bytes: FULL_SLOT_256K_BYTES,
        };
        let fn_305 = CheckpointFootprint {
            weights_bytes: 70 * BYTES_PER_GIB,
            ple_bytes: 10 * BYTES_PER_GIB,
            is_qwen4: false,
            is_qwen4_dense: false,
            is_hy4: false,
            is_inkling2: false,
            inkling2_config: None,
            slot_256k_bytes: FULL_SLOT_256K_BYTES,
        };
        let hy4 = CheckpointFootprint {
            weights_bytes: 20 * BYTES_PER_GIB,
            ple_bytes: 0,
            is_qwen4: false,
            is_qwen4_dense: false,
            is_hy4: true,
            is_inkling2: false,
            inkling2_config: None,
            slot_256k_bytes: FULL_SLOT_256K_BYTES,
        };

        let d128_q4 = recommend_defaults(&host_128, &q4_408, true).unwrap();
        assert_eq!(d128_q4.streams, 4);
        assert_eq!(d128_q4.ctx, 262144);
        assert_eq!(d128_q4.conversation_cache_mib, 9700);

        let d96_q4 = recommend_defaults(&host_96, &q4_408, true).unwrap();
        assert_eq!(d96_q4.streams, 3);
        assert_eq!(d96_q4.short_streams, 1);
        assert_eq!(d96_q4.conversation_cache_mib, 4096);

        let d96_fn = recommend_defaults(&host_96, &fn_305, true).unwrap();
        assert_eq!(d96_fn.streams, 2);
        assert_eq!(d96_fn.conversation_cache_mib, 2048);

        assert_eq!(recommend_defaults(&host_128, &hy4, true), None);
    }
}
