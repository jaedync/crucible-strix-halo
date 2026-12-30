//! The default streams, context and cache for a checkpoint on a host: one step-down ladder for each sizing model.
use super::super::family::UmaSizing;
use super::super::moe_fit::MoeFit;
use super::super::run::{CONVERSATION_CACHE_MIB_DEFAULT, CTX_DEFAULT, HOST_RESERVE_MIB_DEFAULT, OTHER_BATCH_CACHE_MIB};
use super::super::{formats, memory_fit};
use super::{
    budget_for_family, effective_budget_bytes, flashnext_slot_256k_bytes, qwen4_moe_slot_256k_bytes,
    reserve_mib_for_class, CheckpointFootprint, HostMemory, MemoryClass, UmaDefaults, BYTES_PER_MIB, CACHE_96G_MIB,
    CACHE_TIGHT_MIB, QsaLayout, WIDE_STREAM_SCRATCH_CUSHION_BYTES,
};
use std::path::Path;

fn recommend_inkling2_defaults(
    moe: MoeFit,
    exact: bool,
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    budget_bytes: u64,
    reserve_mib: i64,
) -> UmaDefaults {
    let cfg = ckpt.inkling2_config.clone().unwrap_or_else(|| formats::Inkling2Config::mini(true));
    let cap = |ctx: i64| ctx.min(cfg.max_position_embeddings);
    // The cache takes what a layout leaves: it never costs a stream or context.
    let (layouts, caches): (&[(i64, i64)], &[i64]) = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => (
            &[(4, cap(CTX_DEFAULT)), (3, cap(CTX_DEFAULT)), (2, cap(CTX_DEFAULT)), (2, cap(131_072)), (1, cap(65_536))],
            &[OTHER_BATCH_CACHE_MIB, CACHE_96G_MIB, CACHE_TIGHT_MIB, 0],
        ),
        MemoryClass::Mid96G => (
            &[(4, cap(CTX_DEFAULT)), (3, cap(CTX_DEFAULT)), (2, cap(CTX_DEFAULT)), (2, cap(131_072)), (1, cap(65_536))],
            &[CACHE_96G_MIB, CACHE_TIGHT_MIB, 0],
        ),
        MemoryClass::Low64G | MemoryClass::Small => (&[(1, cap(65_536)), (1, cap(32_768))], &[CACHE_TIGHT_MIB, 0]),
    };
    let candidates = layouts.iter().flat_map(|&(streams, ctx)| caches.iter().map(move |&mib| (streams, ctx, mib)));
    for (streams, ctx, cache_mib) in candidates {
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
    layout: crate::cli::muse_fit::Layout,
    host: &HostMemory,
    cfg: &formats::MuseGlimmerConfig,
    weights_bytes: u64,
    budget_bytes: u64,
    reserve_mib: i64,
) -> UmaDefaults {
    let candidates: &[(i64, i64, i64)] = match host.class {
        MemoryClass::Full128G | MemoryClass::Unknown => &[
            (4, 131_072.min(cfg.max_position_embeddings), OTHER_BATCH_CACHE_MIB),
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
    let reserve_bytes = u64::try_from(reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB);
    for &(streams, ctx, cache_mib) in candidates {
        let plan = crate::cli::muse_fit::Layout { full: (streams, ctx), cache_mib, ..layout };
        if weights_bytes == 0 || plan.fits(budget_bytes, weights_bytes, reserve_bytes, cfg).is_ok() {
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
        defaults.conversation_cache_mib = OTHER_BATCH_CACHE_MIB;
        if let Some(r) = reserve_override_mib {
            defaults.host_reserve_mib = r;
        }
        return defaults;
    };
    let reserve_mib = reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(host.class));
    recommend_muse_glimmer_defaults_inner(
        crate::cli::muse_fit::Layout {
            draft: dflash.then_some(crate::cli::muse_fit::DENSE), prefill_rows, ..Default::default()
        },
        host, cfg, weights_bytes, budget_bytes, reserve_mib,
    )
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

fn recommend_glm5next_defaults(
    run: memory_fit::GlmRun,
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    budget_bytes: u64,
    reserve_mib: i64,
) -> UmaDefaults {
    let cfg = ckpt.glm5next_config.clone().unwrap_or_else(|| formats::Glm5NextConfig::flash_53(true));
    let reserve_bytes = u64::try_from(reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB);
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
    let reserve_bytes = u64::try_from(reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB);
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

pub(in crate::cli) fn hy4flash_defaults(
    host: &HostMemory, budget: u64, arena: memory_fit::hy4flash::Arena, reserve_mib: i64,
    streams: Option<i64>, context: Option<i64>, cache_mib: i64,
) -> UmaDefaults {
    use memory_fit::hy4flash::MAX_CTX;
    let width = streams.unwrap_or_else(|| host.class.step_width());
    let mut rec = UmaDefaults {
        class: host.class, streams: width, ctx: context.unwrap_or(MAX_CTX as i64), short_streams: 0, short_ctx: 0,
        conversation_cache_mib: cache_mib, host_reserve_mib: reserve_mib,
    };
    // Narrow the step before reducing the context. A fixed pool costs the same at any context.
    while arena.layout(rec.streams, rec.ctx, reserve_mib, cache_mib, budget).plan().is_err() {
        if streams.is_none() && rec.streams > 1 {
            rec.streams -= 1;
        } else if arena.pooled == 0 && context.is_none() && rec.ctx > 16_384 {
            rec.ctx /= 2;
        } else {
            break;
        }
    }
    rec
}

/// Estimate defaults offline. Without checkpoint geometry, QSA assumes static KV. The CLI uses
/// `recommend_with_checkpoint` and the measured page layout instead. Hy4 has a fixed contract.
pub fn recommend_defaults(host: &HostMemory, ckpt: &CheckpointFootprint, ple_host: bool) -> Option<UmaDefaults> {
    let moe = MoeFit::resolve(None, None, false);
    let vision = match ckpt.family.uma_policy().sizing {
        UmaSizing::DeepseekV41 => ckpt.deepseekv41_config.as_ref().is_some_and(|c| c.has_vision),
        UmaSizing::Glm => ckpt.glm5next_config.as_ref().is_some_and(|c| c.vision.is_some()),
        UmaSizing::Inkling | UmaSizing::MuseGlimmer => false,
        UmaSizing::Qsa | UmaSizing::DenseQsa | UmaSizing::Hy4Flash => true,
    };
    let run = memory_fit::GlmRun {
        mtp: ckpt.mtp_window != 0,
        vision,
        ..memory_fit::GlmRun::default()
    };
    recommend_with_run(host, ckpt, ple_host, run, moe, None, 0)
}

// Native PD also reserves host memory for transfer buffers on the paged path.
pub(in crate::cli) fn qsa_cache_mib(paged: bool, native_pd: bool) -> i64 {
    if paged && !native_pd { 0 } else { CONVERSATION_CACHE_MIB_DEFAULT }
}

pub(in crate::cli) struct RecommendRunOpts {
    pub ple_host: bool,
    pub run: memory_fit::GlmRun,
    pub moe: MoeFit,
    pub reserve_override_mib: Option<i64>,
    pub full_cache_mib: i64,
    /// For a live paged QSA start, the caller runs the exact layout ladder after this first target.
    pub paged_qsa: bool,
}

pub(in crate::cli) fn recommend_with_checkpoint(
    checkpoint: &Path,
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    opts: RecommendRunOpts,
) -> Option<UmaDefaults> {
    recommend_inner(Some(checkpoint), host, ckpt, opts)
}

pub(in crate::cli) fn recommend_with_run(
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    ple_host: bool,
    run: memory_fit::GlmRun,
    moe: MoeFit,
    reserve_override_mib: Option<i64>,
    full_cache_mib: i64,
) -> Option<UmaDefaults> {
    // Without checkpoint geometry, this API can only give a conservative static estimate.
    let opts = RecommendRunOpts { ple_host, run, moe, reserve_override_mib, full_cache_mib, paged_qsa: false };
    recommend_inner(None, host, ckpt, opts)
}

fn recommend_inner(
    checkpoint: Option<&Path>,
    host: &HostMemory,
    ckpt: &CheckpointFootprint,
    opts: RecommendRunOpts,
) -> Option<UmaDefaults> {
    let RecommendRunOpts { ple_host, run, moe, reserve_override_mib, full_cache_mib, paged_qsa } = opts;
    let policy = ckpt.family.uma_policy();
    if !policy.recommends_layout {
        return None;
    }
    if paged_qsa {
        // Never switch a paged start to split contexts. price_qsa checks the actual workspace for
        // this width, then smaller steps, before it tries a shorter default context.
        let streams = match host.class {
            MemoryClass::Full128G | MemoryClass::Unknown if ckpt.weights_bytes == 0 => 4,
            MemoryClass::Full128G | MemoryClass::Unknown => 12,
            MemoryClass::Mid96G if policy.sizing == UmaSizing::DenseQsa => 4,
            MemoryClass::Mid96G if ckpt.family.is_qwen4() => 8,
            MemoryClass::Mid96G => 2,
            MemoryClass::Low64G | MemoryClass::Small => 1,
        };
        return Some(UmaDefaults {
            streams, host_reserve_mib: reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(host.class)),
            ..full_128g_defaults(host.class, full_cache_mib)
        });
    }
    if policy.sizing == UmaSizing::Hy4Flash {
        use memory_fit::hy4flash::{Arena, EXL3_DRAFT, RESERVE_MIB, VISION};
        let arena = moe.hy4flash.unwrap_or_else(|| {
            let draft = if ckpt.mtp_window > 0 { EXL3_DRAFT } else { 0 };
            let vision = if run.vision { VISION } else { 0 };
            // measure_hy4flash includes both selected payloads in weights_bytes.
            Arena {
                text: ckpt.weights_bytes.saturating_sub(draft + vision), draft, vision,
                head_screen: ckpt.head_screen_bytes != 0,
                ..Arena::default()
            }
        });
        let budget = budget_for_family(host, ckpt.family).unwrap_or(u64::MAX);
        return Some(hy4flash_defaults(host, budget, arena, reserve_override_mib.unwrap_or(RESERVE_MIB), None, None, 0));
    }
    let Some(budget_bytes) = budget_for_family(host, ckpt.family) else {
        let mut defaults = full_128g_defaults(host.class, full_cache_mib);
        if !ckpt.family.caps().supports_conversation_cache {
            defaults.conversation_cache_mib = 0;
        } else if !matches!(policy.sizing, UmaSizing::Qsa | UmaSizing::DenseQsa) {
            defaults.conversation_cache_mib = OTHER_BATCH_CACHE_MIB;
        }
        if let Some(r) = reserve_override_mib {
            defaults.host_reserve_mib = r;
        }
        return Some(defaults);
    };
    let reserve_mib = reserve_override_mib.unwrap_or_else(|| reserve_mib_for_class(host.class));
    Some(match policy.sizing {
        UmaSizing::Hy4Flash => unreachable!("Hy4.1 handles unknown budgets above"),
        UmaSizing::DeepseekV41 => {
            recommend_deepseekv41_defaults(host, ckpt, budget_bytes, run.prefill, run.vision, reserve_override_mib)
        }
        UmaSizing::Glm => recommend_glm5next_defaults(run, host, ckpt, budget_bytes, reserve_mib),
        UmaSizing::Inkling => recommend_inkling2_defaults(moe, run.exact, host, ckpt, budget_bytes, reserve_mib),
        UmaSizing::MuseGlimmer => {
            let cfg = ckpt.muse_glimmer_config.clone().unwrap_or_else(formats::MuseGlimmerConfig::model_15_30b);
            recommend_muse_glimmer_defaults_inner(
                crate::cli::muse_fit::Layout {
                    draft: moe.muse_draft(), prefill_rows: moe.prefill.unwrap_or(0), exact: run.exact,
                    vision: run.vision, ..Default::default()
                },
                host, &cfg, ckpt.weights_bytes, budget_bytes, reserve_mib,
            )
        }
        UmaSizing::Qsa | UmaSizing::DenseQsa => {
            let fixed_bytes = qsa_fixed_bytes(ckpt, ple_host, moe, reserve_mib);
            let headroom = budget_bytes.saturating_sub(fixed_bytes);
            let hidden = checkpoint
                .filter(|_| policy.sizing == UmaSizing::DenseQsa)
                .and_then(|dir| formats::qwen4_dense_config(dir).ok())
                .and_then(|cfg| u64::try_from(cfg.hidden_size).ok())
                .unwrap_or_else(|| super::qsa::hidden_size(ckpt));
            recommend_qsa_defaults(
                host.class,
                ckpt,
                headroom,
                QsaRecommendOpts { reserve_mib, full_cache_mib, vision: run.vision, moe, hidden },
            )
        }
    })
}

/// The bytes that a QSA layout needs before its first slot.
fn qsa_fixed_bytes(ckpt: &CheckpointFootprint, ple_host: bool, moe: MoeFit, reserve_mib: i64) -> u64 {
    let dense = ckpt.family.uma_policy().sizing == UmaSizing::DenseQsa;
    // Under CRUCIBLE_PLE_HOST=1, ngram_embedding.safetensors is demand-paged from disk in the OS page cache
    // (reclaimable, already reflected in MemAvailable), not pinned GPU VRAM. Only charge ple_bytes when the
    // table is GPU-resident (ple_host == false).
    let ple_overhead = if ckpt.family.caps().has_ple_table && !ple_host { ckpt.ple_bytes } else { 0 };
    ckpt.weights_bytes
        .saturating_add(ple_overhead)
        .saturating_add(ckpt.head_screen_bytes)
        .saturating_add(if dense { 0 } else { moe.stage_bytes(ckpt.family.is_qwen4()) })
        .saturating_add(u64::try_from(reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB))
}

struct QsaRecommendOpts {
    reserve_mib: i64,
    full_cache_mib: i64,
    vision: bool,
    moe: MoeFit,
    hidden: u64,
}

/// headroom: the budget that is left for slots and the conversation cache.
fn recommend_qsa_defaults(
    class: MemoryClass,
    ckpt: &CheckpointFootprint,
    headroom: u64,
    opts: QsaRecommendOpts,
) -> UmaDefaults {
    let QsaRecommendOpts { reserve_mib, full_cache_mib, vision, moe, hidden } = opts;
    let is_qwen4 = ckpt.family.is_qwen4();
    let dense = ckpt.family.uma_policy().sizing == UmaSizing::DenseQsa;
    let has_weights = ckpt.weights_bytes > 0;
    // Static KV, or an offline estimate without measured storage: allow simultaneous full contexts.
    let slot_bytes = if ckpt.slot_256k_bytes > 0 {
        ckpt.slot_256k_bytes
    } else if is_qwen4 {
        qwen4_moe_slot_256k_bytes(true)
    } else {
        flashnext_slot_256k_bytes(true)
    };

    // Full slots use the shared pool unless a loop adapter or native PD requires host memory.
    let full_headroom = headroom.saturating_sub(super::qsa_cache_bytes(full_cache_mib, true));
    let auxiliary = |streams| QsaLayout { streams, ctx: CTX_DEFAULT, vision, ..Default::default() }
        .auxiliary(ckpt, moe, hidden);
    // Four dense slots also need the scratch margin, independent of the snapshot budget.
    let four_need =
        slot_bytes.saturating_mul(4).saturating_add(auxiliary(4)).saturating_add(if dense { WIDE_STREAM_SCRATCH_CUSHION_BYTES } else { 0 });
    let short_need =
        slot_bytes.saturating_mul(3).saturating_add(auxiliary(4)).saturating_add((CONVERSATION_CACHE_MIB_DEFAULT as u64) * BYTES_PER_MIB);
    let full_slots = |streams, ctx| UmaDefaults {
        class,
        streams,
        ctx,
        short_streams: 0,
        short_ctx: 0,
        conversation_cache_mib: full_cache_mib,
        host_reserve_mib: reserve_mib,
    };
    let split_slots = |streams, ctx, short_streams, short_ctx| UmaDefaults {
        short_streams,
        short_ctx,
        conversation_cache_mib: CONVERSATION_CACHE_MIB_DEFAULT,
        ..full_slots(streams, ctx)
    };
    // More than four streams need a 4 GiB runtime scratch and working-set cushion.
    let fits = |streams: i64| {
        let cushion = if streams > 4 { WIDE_STREAM_SCRATCH_CUSHION_BYTES } else { 0 };
        full_headroom >= slot_bytes.saturating_mul(streams as u64).saturating_add(cushion).saturating_add(auxiliary(streams))
    };
    match class {
        MemoryClass::Full128G | MemoryClass::Unknown => {
            // 128 GB Strix Halo: auto-fit up to 12 full 256K streams when RAM comfortably permits, keeping 4 streams
            // as the floor whenever headroom fits 4 full slots.
            if let Some(streams) = [12, 8, 6].into_iter().find(|&streams| has_weights && fits(streams)) {
                full_slots(streams, CTX_DEFAULT)
            } else if !has_weights || full_headroom >= four_need {
                full_slots(4, CTX_DEFAULT)
            } else if headroom >= short_need {
                // Tighter headroom on 128 GB (e.g. 80-95 GB pack with background memory pressure): 2 full + 2 short.
                // Require 3 full-slot equivalents so static KV (2 full + 2 short 64K slots) stays inside budget.
                split_slots(4, CTX_DEFAULT, 2, 65536)
            } else {
                full_slots(2, CTX_DEFAULT)
            }
        }
        MemoryClass::Mid96G => {
            // 96 GB Strix Halo: compact Qwen4 MoE packs (~20-26 GB weights, demand-paged PLE) can fit 6-8 full
            // 256K streams; dense ~14-18 GB packs fit 4 full 256K streams; larger packs step down smoothly.
            let moe = is_qwen4 && !dense && has_weights;
            if let Some(streams) = [8, 6, 4].into_iter().find(|&streams| moe && fits(streams)) {
                full_slots(streams, CTX_DEFAULT)
            } else if dense && has_weights && full_headroom >= four_need {
                full_slots(4, CTX_DEFAULT)
            } else if is_qwen4 && has_weights && headroom >= short_need {
                split_slots(3, CTX_DEFAULT, 1, 65536)
            } else if fits(2) || !has_weights {
                full_slots(2, CTX_DEFAULT)
            } else {
                split_slots(2, 131072, 1, 32768)
            }
        }
        MemoryClass::Low64G | MemoryClass::Small => full_slots(1, 32768),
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
mod tests {
    use super::*;
    use crate::cli::family::FamilyId;
    use crate::cli::uma_fit::{measure_checkpoint_for_run, BYTES_PER_GIB, KIB_PER_GIB};
    use crate::testkit::TestDir;

    #[test]
    fn cru_m6_negative_reserve_override_does_not_wrap_to_u64_max() {
        let host_128 = HostMemory {
            mem_total_kb: Some(125 * KIB_PER_GIB),
            mem_available_kb: Some(120 * KIB_PER_GIB),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let glm = CheckpointFootprint {
            weights_bytes: 48 * BYTES_PER_GIB,
            ple_bytes: 0,
            head_screen_bytes: 0,
            family: FamilyId::Glm,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: Some(formats::Glm5NextConfig::flash_53(false)),
            deepseekv41_config: None,
            slot_256k_bytes: 0,
            mtp_window: 0,
        };
        let glm_rec = recommend_with_run(&host_128, &glm, false, memory_fit::GlmRun::default(), MoeFit::default(), Some(-1), 0)
            .unwrap();
        assert!(glm_rec.streams >= 4, "GLM negative reserve wrapped to u64::MAX: {glm_rec:?}");

        let dsv = CheckpointFootprint {
            weights_bytes: 60 * BYTES_PER_GIB,
            ple_bytes: 0,
            head_screen_bytes: 0,
            family: FamilyId::DeepseekV41,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: None,
            deepseekv41_config: Some(formats::DeepseekV41Config::flash_41(false)),
            slot_256k_bytes: 0,
            mtp_window: 0,
        };
        let dsv_rec = recommend_with_run(&host_128, &dsv, false, memory_fit::GlmRun::default(), MoeFit::default(), Some(-1), 0)
            .unwrap();
        assert!(dsv_rec.streams >= 4, "DeepSeek negative reserve wrapped to u64::MAX: {dsv_rec:?}");

        let q4 = CheckpointFootprint {
            weights_bytes: 20 * BYTES_PER_GIB,
            ple_bytes: 0,
            head_screen_bytes: 0,
            family: FamilyId::Qwen4Moe,
            inkling2_config: None,
            muse_glimmer_config: None,
            glm5next_config: None,
            deepseekv41_config: None,
            slot_256k_bytes: qwen4_moe_slot_256k_bytes(true),
            mtp_window: 0,
        };
        let q4_rec = recommend_with_run(&host_128, &q4, true, memory_fit::GlmRun::default(), MoeFit::default(), Some(-1), 0)
            .unwrap();
        assert!(q4_rec.streams >= 8, "QSA negative reserve wrapped to u64::MAX: {q4_rec:?}");
    }

    #[test]
    fn cru_l2_qwen4_dense_hidden_size_4096_priced_in_vision_ladder() {
        let dir = TestDir::new("cru-l2-qwen4-dense-hidden");
        dir.write(
            "config.json",
            r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":40,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"indexer_compress_ratio":4,"max_position_embeddings":262144}}"#,
        );
        let weights_bytes = 64 * BYTES_PER_GIB;
        dir.write(
            "model.safetensors.index.json",
            &format!(r#"{{"metadata":{{"total_size":{weights_bytes}}}}}"#),
        );
        dir.write("vision_k6.safetensors", "tower");
        let (fp, storage, moe) = measure_checkpoint_for_run(&dir.0, 0, None, MoeFit::default(), true, None).unwrap();
        let aux_2048 = QsaLayout { streams: 4, ctx: CTX_DEFAULT, vision: true, ..Default::default() }
            .auxiliary(&fp, moe, 2048);
        let aux_4096 = QsaLayout { streams: 4, ctx: CTX_DEFAULT, vision: true, ..Default::default() }
            .auxiliary(&fp, moe, 4096);
        assert!(aux_4096 > aux_2048 + (400 << 20));

        // Place budget right between 4-stream vision need for hidden=2048 and hidden=4096.
        let reserve_mib = reserve_mib_for_class(MemoryClass::Full128G);
        let layout = QsaLayout { streams: 4, ctx: CTX_DEFAULT, vision: true, reserve_mib, ..Default::default() };
        let need_4096 = layout.budget(&dir.0, &fp, storage, moe).total() + WIDE_STREAM_SCRATCH_CUSHION_BYTES;
        let need_2048 = need_4096 - aux_4096 + aux_2048;
        let mid_budget = need_2048 + (need_4096 - need_2048) / 2;
        let mid_kb = mid_budget / 1024;
        let host = HostMemory {
            mem_total_kb: Some(128 * KIB_PER_GIB),
            mem_available_kb: Some(mid_kb),
            hard_cap_kb: Some(mid_kb),
            kfd_gfx: vec![],
            class: MemoryClass::Full128G,
        };
        let argv = ["crucible", "--offline", "--no-state-dir", "--no-auto-mtp", "--vision", dir.0.to_str().unwrap()]
            .map(String::from);
        let prep = crate::cli::zero_config::prepare_serve_with(
            &argv,
            None,
            &host,
            &Default::default(),
            &Default::default(),
        )
        .expect("prepare_serve_with should step down rather than overcommit 4 full streams");
        let has_short = prep.argv.iter().any(|a| a == "--short-streams");
        let streams: i64 = prep
            .argv
            .windows(2)
            .find(|w| w[0] == "--streams")
            .map(|w| w[1].parse().unwrap())
            .unwrap();
        assert!(
            !has_short && streams < 4 && prep.argv.windows(2).any(|w| w == ["--ctx", "262144"]),
            "Qwen4Dense hidden_size=4096 vision ladder must not select 4 full streams at mid_budget: {:?}",
            prep.argv
        );
    }
}
