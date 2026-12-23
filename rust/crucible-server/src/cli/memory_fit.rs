//! server/memory_fit.py, the start side: the fit line, the sessions line, and the holder scan of
//! tools/crucible_cli/memfit.py (memory_holders, which memory_holders_now calls).

/// HOLDERS_SHOWN
pub const HOLDERS_SHOWN: usize = 3;

/// MemoryFit (the engine's fit object after parse_fit).
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryFit {
    pub step: String,
    pub requested_streams: i64,
    pub requested_context: i64,
    pub requested_cache_mib: i64,
    pub streams: i64,
    pub context: i64,
    pub cache_mib: i64,
    pub free_bytes: i64,
    pub need_bytes: i64,
}

/// MemoryHolder: a process and the memory that it holds (rss and gtt may be floats in a test stand-in).
#[derive(Clone, Debug, PartialEq)]
pub struct Holder {
    pub pid: String,
    pub name: String,
    pub rss: f64,
    pub gtt: f64,
}

/// f"{n:,}"
pub fn commas(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

fn layout(streams: i64, context: i64, cache_mib: i64) -> String {
    let text = format!("{streams} {} of {} tokens", if streams == 1 { "session" } else { "sessions" }, commas(context));
    if cache_mib != 0 {
        format!("{text} with a {} MiB conversation cache", commas(cache_mib))
    } else {
        text
    }
}

fn gib(value: i64) -> String {
    format!("{:.1} GiB", value as f64 / (1u64 << 30) as f64)
}

/// fit_line: one line: the requested layout and why it does not fit, the started layout, the holders and the
/// choices. \`holders\` is None when the scan is not available.
pub fn fit_line(fit: &MemoryFit, holders: Option<&[Holder]>) -> String {
    let names = match holders {
        None => "not known (the holder scan of tools/crucible_cli is not available)".to_string(),
        Some(list) => list
            .iter()
            .map(|h| format!("PID {} {}: {:.1} GB host, {:.1} GB GPU", h.pid, h.name, h.rss / 1e9, h.gtt / 1e9))
            .collect::<Vec<_>>()
            .join("; "),
    };
    let verb = if fit.requested_streams == 1 { "needs" } else { "need" };
    let names = if names.is_empty() { "no readable process memory values".to_string() } else { names };
    format!(
        "Memory fit: {} {verb} {} free (with the start-time reserve), but only {} is free. Crucible starts {}. Programs \
         that hold the most memory: {names}. Crucible does not stop other programs. For the requested layout, free \
         memory and start again, or use a smaller model (for Flash-Next, the 3.05 pack). Use --fit off to refuse a layout that does not fit.",
        layout(fit.requested_streams, fit.requested_context, fit.requested_cache_mib),
        gib(fit.need_bytes),
        gib(fit.free_bytes),
        layout(fit.streams, fit.context, fit.cache_mib),
    )
}

/// sessions_line from the backend's slot count (counts()[1] when it is an int), its context (when an int) and its fit.
pub fn sessions_line(sessions: Option<i64>, context: Option<i64>, fit: Option<&MemoryFit>) -> Option<String> {
    let (sessions, context) = (sessions?, context?);
    let mut text = format!("Sessions: {sessions} of {} tokens", commas(context));
    if let Some(f) = fit {
        text += &format!(" (memory fit; {} requested)", f.requested_streams);
    }
    Some(text + ".")
}

/// Element width of the target KV cache on the GPU: BF16. The engine rounds K and V to BF16 before it stores them.
/// Keep aligned with `arena_plan.h::PlanInkling2StateBytes(g, ctx, KvFormat::kBf16)`.
pub const INKLING2_GPU_KV_ELEM_BYTES: u64 = 2;
/// Element width of the DSpark MTP KV cache on the GPU: FP32 (`gpu_mtp_state.h`).
pub const INKLING2_GPU_MTP_KV_ELEM_BYTES: u64 = 4;

/// Parameterized per-stream KV cache + FP32 short-conv (+ optional DSpark MTP KV) byte footprint for Inkling 2 Mini,
/// supporting native contexts up to 1,048,576 tokens. Mirrors `engine/model/inkling2/state.h::TotalStreamBytes` and
/// `engine/model/inkling2/mtp_geometry.h::MtpTotalStreamBytes`.
pub fn inkling2_stream_bytes_with_kv_bytes(
    cfg: &super::formats::Inkling2Config,
    ctx: i64,
    include_mtp: bool,
    kv_elem_bytes: u64,
    mtp_kv_elem_bytes: u64,
) -> u64 {
    if ctx <= 0 || kv_elem_bytes == 0 || mtp_kv_elem_bytes == 0 {
        return 0;
    }
    const CONV_ELEM_BYTES: u64 = 4; // FP32 short-conv ring state
    let ctx_u = ctx as u64;
    let kv_dim = (cfg.kv_heads.max(0) as u64).saturating_mul(cfg.head_dim.max(0) as u64);
    let per_slot_tok = 2u64.saturating_mul(kv_dim).saturating_mul(kv_elem_bytes);
    let swa_cap = ctx_u.min(cfg.sliding_window.max(0) as u64);
    let swa_bytes = (cfg.total_sliding_apps.max(0) as u64).saturating_mul(swa_cap).saturating_mul(per_slot_tok);
    let full_bytes = (cfg.total_full_apps.max(0) as u64).saturating_mul(ctx_u).saturating_mul(per_slot_tok);
    let conv_channels = 2u64.saturating_mul(kv_dim).saturating_add(2u64.saturating_mul(cfg.hidden_size.max(0) as u64));
    let conv_bytes = (cfg.logical_apps.max(0) as u64)
        .saturating_mul(conv_channels)
        .saturating_mul(cfg.sconv_kernel.max(0) as u64)
        .saturating_mul(CONV_ELEM_BYTES);
    let mut total = swa_bytes.saturating_add(full_bytes).saturating_add(conv_bytes);
    if include_mtp && cfg.has_mtp {
        let mtp_kv_dim = (cfg.mtp_kv_heads.max(0) as u64).saturating_mul(cfg.mtp_head_dim.max(0) as u64);
        let mtp_tok = 2u64.saturating_mul(mtp_kv_dim).saturating_mul(mtp_kv_elem_bytes);
        let mtp_swa = (cfg.mtp_sliding_layers.max(0) as u64)
            .saturating_mul(ctx_u.min(cfg.mtp_sliding_window.max(0) as u64))
            .saturating_mul(mtp_tok);
        let mtp_full = (cfg.mtp_full_layers.max(0) as u64).saturating_mul(ctx_u).saturating_mul(mtp_tok);
        total = total.saturating_add(mtp_swa).saturating_add(mtp_full);
    }
    total
}

/// Exact per-stream KV cache + FP32 short-conv (+ optional DSpark MTP KV) byte footprint matching the live GPU
/// allocator (`INKLING2_GPU_KV_ELEM_BYTES` and `INKLING2_GPU_MTP_KV_ELEM_BYTES`).
pub fn inkling2_stream_bytes(cfg: &super::formats::Inkling2Config, ctx: i64, include_mtp: bool) -> u64 {
    inkling2_stream_bytes_with_kv_bytes(
        cfg,
        ctx,
        include_mtp,
        INKLING2_GPU_KV_ELEM_BYTES,
        INKLING2_GPU_MTP_KV_ELEM_BYTES,
    )
}

/// Check whether an Inkling 2 serving layout with optional split full/short slots fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_layout_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Inkling2Config,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    let full_bytes =
        (full_streams.max(0) as u64).saturating_mul(inkling2_stream_bytes(cfg, full_ctx, include_mtp));
    let short_bytes =
        (short_streams.max(0) as u64).saturating_mul(inkling2_stream_bytes(cfg, short_ctx, include_mtp));
    let cache_bytes = (cache_mib.max(0) as u64).saturating_mul(1u64 << 20);
    let need = weights_bytes
        .saturating_add(reserve_bytes)
        .saturating_add(full_bytes)
        .saturating_add(short_bytes)
        .saturating_add(cache_bytes);
    if need < u64::MAX && need <= budget_bytes {
        Ok(need)
    } else {
        Err(need)
    }
}

/// Check whether a uniform Inkling 2 serving layout (`streams`, `ctx`, `cache_mib`) fits within `budget_bytes` after
/// `weights_bytes` and `reserve_bytes`. Returns `Ok(need_bytes)` if it fits, or `Err(need_bytes)` if it exceeds budget.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Inkling2Config,
    streams: i64,
    ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    inkling2_layout_fits_uma(budget_bytes, weights_bytes, reserve_bytes, cfg, streams, ctx, 0, 0, cache_mib, include_mtp)
}

/// Element width of the target KV cache on the GPU for Muse-Glimmer-1.5: BF16.
pub const MUSE_GLIMMER_GPU_KV_ELEM_BYTES: u64 = 2;

/// Per-stream BF16 KV cache footprint for Meta Muse-Glimmer-1.5-30B (39 SWA-2048 rings + 13 global layers).
/// Mirrors `engine/model/muse_glimmer/state.h::TargetKvBytes`.
pub fn muse_glimmer_stream_bytes(cfg: &super::formats::MuseGlimmerConfig, ctx: i64) -> u64 {
    if ctx <= 0 {
        return 0;
    }
    let ctx_u = ctx as u64;
    let kv_dim = (cfg.kv_heads.max(0) as u64).saturating_mul(cfg.head_dim.max(0) as u64);
    let per_tok = 2u64.saturating_mul(kv_dim).saturating_mul(MUSE_GLIMMER_GPU_KV_ELEM_BYTES);
    let swa_cap = ctx_u.min(cfg.sliding_window.max(0) as u64);
    let swa = (cfg.total_sliding_layers.max(0) as u64).saturating_mul(swa_cap).saturating_mul(per_tok);
    let full = (cfg.total_full_layers.max(0) as u64).saturating_mul(ctx_u).saturating_mul(per_tok);
    swa.saturating_add(full)
}

/// GPU workspace + FP16 prefill expansion tile (+ optional DFlash2 drafter weights, taps, workspace,
/// and verify stagings) matching `engine/model/muse_glimmer/gpu_state.h` and `engine/ffi/muse_glimmer_ffi.hip`.
pub fn muse_glimmer_workspace_bytes(
    cfg: &super::formats::MuseGlimmerConfig,
    streams: i64,
    prefill_rows: i64,
    dflash: bool,
) -> u64 {
    let align256 = |n: u64| n.saturating_add(255) & !255u64;
    let max_b = if dflash { streams.clamp(1, 8) as u64 } else { 1 };
    // Conservatively size for 31-node tree verify (32 rows) when DFlash is enabled.
    let verify_cap: u64 = if dflash { 32 } else { 16 };
    let r = (prefill_rows.max(1) as u64).max(verify_cap.saturating_mul(max_b));
    let r_panel = (r.saturating_add(127) / 128).saturating_mul(128);
    let max_log_rows = verify_cap.saturating_mul(max_b);

    let d = cfg.hidden_size.max(0) as u64;
    let i = cfg.intermediate_size.max(0) as u64;
    let q = (cfg.q_heads.max(0) as u64).saturating_mul(cfg.head_dim.max(0) as u64);
    let kv = (cfg.kv_heads.max(0) as u64).saturating_mul(cfg.head_dim.max(0) as u64);
    let head_stride = (((cfg.vocab_size.max(0) as u64).saturating_add(127)) / 128).saturating_mul(128);

    // Target MuseDeviceWorkspace activations, logits, exl3_xh panels, Split-K partials, and sampler scratch.
    let act_floats = r.saturating_mul(
        3u64.saturating_mul(d)
            .saturating_add(3u64.saturating_mul(q))
            .saturating_add(2u64.saturating_mul(kv))
            .saturating_add(2u64.saturating_mul(i)),
    );
    let exl3_xh_halves = 4u64.saturating_mul(r_panel).saturating_mul(d).max(r_panel.saturating_mul(i));
    let max_o = 2u64
        .saturating_mul(q)
        .saturating_add(2u64.saturating_mul(kv))
        .max(2u64.saturating_mul(i))
        .max(head_stride);
    let exl3_partial_floats = 8u64
        .saturating_mul(max_o)
        .max(32u64.saturating_mul(4).saturating_mul(i))
        .max(32u64.saturating_mul(6).saturating_mul(d))
        .max(32u64.saturating_mul(4).saturating_mul(2u64.saturating_mul(q).saturating_add(2u64.saturating_mul(kv))));
    let split_kv_and_sample: u64 = (cfg.q_heads.max(0) as u64)
        .saturating_mul(16)
        .saturating_mul((cfg.head_dim.max(0) as u64).saturating_add(2))
        .saturating_mul(4)
        .saturating_add(2u64 << 20);
    let target_ws = align256(act_floats.saturating_mul(4))
        .saturating_add(align256(r.saturating_mul(4)))
        .saturating_add(align256(max_log_rows.saturating_mul(head_stride).saturating_mul(4)))
        .saturating_add(align256(exl3_xh_halves.saturating_mul(2)))
        .saturating_add(align256(exl3_partial_floats.saturating_mul(4)))
        .saturating_add(split_kv_and_sample);

    // Lazy FP16 expansion buffer (pre-sized to max layer matrix, capped at 256M halves = 512 MiB) for R >= 192.
    let max_layer_halves = d
        .saturating_mul(i)
        .max(d.saturating_mul(q))
        .max(d.saturating_mul(kv))
        .min(256 * 1024 * 1024);
    let fp16_tile = if r >= 192 { align256(max_layer_halves.saturating_mul(2)) } else { 0 };

    let mut total = target_ws.saturating_add(fp16_tile);
    if dflash {
        // DFlash2 drafter weights (~2.35 GiB for 6.0bpw assistant) + draft_taps_ + draft_ws_ + verify_stagings_.
        const DFLASH_WEIGHTS_BYTES: u64 = 2_406 * (1u64 << 20);
        const DFLASH_TAPS: u64 = 5;
        let feat_w = DFLASH_TAPS.saturating_mul(d);
        let draft_taps = align256(r.saturating_mul(feat_w).saturating_mul(4));

        // MuseDFlashDeviceWorkspace(g, commit_rows=256, max_b): assistant uses kv_dim=1024 (8x128), top_k=16, rank=256.
        let commit_rows: u64 = 256;
        let bk = 16u64.saturating_mul(max_b);
        let p_rows = 15u64.saturating_mul(max_b);
        let df_kv = kv.max(1024);
        let conv_out = d / 4;
        let df_xh_halves = commit_rows
            .saturating_mul(feat_w)
            .max(3u64.saturating_mul(bk).saturating_mul(d))
            .max(bk.saturating_mul(i));
        let df_partial_floats = 32u64
            .saturating_mul(10)
            .saturating_mul(d)
            .max(32u64.saturating_mul(4).saturating_mul(i))
            .max(32u64.saturating_mul(4).saturating_mul(q.saturating_add(2u64.saturating_mul(df_kv))));
        let df_f32 = 128u64
            .saturating_mul(feat_w)
            .saturating_add(commit_rows.saturating_mul(2u64.saturating_mul(d).saturating_add(2u64.saturating_mul(df_kv))))
            .saturating_add(bk.saturating_mul(
                4u64.saturating_mul(d)
                    .saturating_add(2u64.saturating_mul(conv_out))
                    .saturating_add(2u64.saturating_mul(q))
                    .saturating_add(2u64.saturating_mul(df_kv))
                    .saturating_add(2u64.saturating_mul(i)),
            ))
            .saturating_add(p_rows.saturating_mul(d.saturating_add(head_stride).saturating_add(256 * 16 + 512)));
        let draft_ws = align256(df_xh_halves.saturating_mul(2))
            .saturating_add(align256(df_partial_floats.saturating_mul(4)))
            .saturating_add(align256(df_f32.saturating_mul(4)))
            .saturating_add(align256(p_rows.saturating_mul(256 * 16 + 64).saturating_mul(4)));

        // verify_stagings_ (max_b) + single staging_ (1): SWA layers * 2 (K+V) * verify_cap * kv * BF16.
        let one_staging = align256(
            (cfg.total_sliding_layers.max(0) as u64)
                .saturating_mul(2)
                .saturating_mul(verify_cap)
                .saturating_mul(kv)
                .saturating_mul(MUSE_GLIMMER_GPU_KV_ELEM_BYTES),
        );
        let stagings = one_staging.saturating_mul(max_b.saturating_add(1));

        total = total
            .saturating_add(DFLASH_WEIGHTS_BYTES)
            .saturating_add(draft_taps)
            .saturating_add(draft_ws)
            .saturating_add(stagings);
    }
    total
}

/// Check whether a Muse-Glimmer serving layout fits within `budget_bytes` for an explicit or default `prefill_rows`.
/// `prefill_rows == 0` resolves to the fast-mode GPU default `full_ctx.min(2048)`.
#[allow(clippy::too_many_arguments)]
pub fn muse_glimmer_layout_fits_uma_with_prefill(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::MuseGlimmerConfig,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    prefill_rows: i64,
    dflash: bool,
) -> Result<u64, u64> {
    let total_streams = full_streams.max(0).saturating_add(short_streams.max(0)).max(1);
    let eff_prefill = if prefill_rows > 0 { prefill_rows } else { full_ctx.clamp(1, 2048) };
    let fixed_workspace = muse_glimmer_workspace_bytes(cfg, total_streams, eff_prefill, dflash);
    let dflash_per_stream: u64 = if dflash { 44 * (1u64 << 20) } else { 0 };
    let full_bytes = (full_streams.max(0) as u64)
        .saturating_mul(muse_glimmer_stream_bytes(cfg, full_ctx).saturating_add(dflash_per_stream));
    let short_bytes = (short_streams.max(0) as u64)
        .saturating_mul(muse_glimmer_stream_bytes(cfg, short_ctx).saturating_add(dflash_per_stream));
    let cache_bytes = (cache_mib.max(0) as u64).saturating_mul(1u64 << 20);
    let need = weights_bytes
        .saturating_add(fixed_workspace)
        .saturating_add(reserve_bytes)
        .saturating_add(full_bytes)
        .saturating_add(short_bytes)
        .saturating_add(cache_bytes);
    if need < u64::MAX && need <= budget_bytes {
        Ok(need)
    } else {
        Err(need)
    }
}

/// Check whether a Muse-Glimmer serving layout fits within `budget_bytes` using the default fast prefill grid.
#[allow(clippy::too_many_arguments)]
pub fn muse_glimmer_layout_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::MuseGlimmerConfig,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    dflash: bool,
) -> Result<u64, u64> {
    muse_glimmer_layout_fits_uma_with_prefill(
        budget_bytes,
        weights_bytes,
        reserve_bytes,
        cfg,
        full_streams,
        full_ctx,
        short_streams,
        short_ctx,
        cache_mib,
        0,
        dflash,
    )
}

pub use super::glm5next_fit::GlmRun;

/// Default GLM-5.3-Flash tight-headroom element widths for 128 GB UMA serving (matches `engine/model/glm5next/arena_plan.h`):
/// - KDA recurrent state `S[64, 128, 128]`: BF16 (`2` bytes -> ~71.3 MB / 68.0 MiB across 34 layers).
/// - MLA latent `c_kv[512]`: FP8 E4M3FN (`1` byte -> 5.5 KiB/tok across 11 layers) + 4 B per-token FP32 scale.
/// - Compressed `kpool=4` DSA indexer keys: BF16 (`2` bytes -> ~176 MiB at 256K across 11 layers).
pub const GLM5NEXT_KDA_STATE_ELEM_BYTES: u64 = 2;
pub const GLM5NEXT_MLA_KV_ELEM_BYTES: u64 = 1;
pub const GLM5NEXT_INDEXER_KEY_ELEM_BYTES: u64 = 2;

/// Compare storage widths with the same alignment as the device allocator.
/// Mirrors `engine/model/glm5next/arena_plan.h::PlanGlm5NextSlotBytes` byte-for-byte.
pub fn glm5next_stream_bytes_with_widths(
    cfg: &super::formats::Glm5NextConfig,
    ctx: i64,
    include_mtp: bool,
    kda_state_elem_bytes: u64,
    mla_kv_elem_bytes: u64,
    indexer_elem_bytes: u64,
) -> u64 {
    super::glm5next_fit::slot_with_widths(
        cfg,
        ctx,
        include_mtp,
        kda_state_elem_bytes,
        mla_kv_elem_bytes,
        indexer_elem_bytes,
    )
}

/// Exact per-slot byte footprint for GLM-5.3-Flash using default 128 GB UMA tight-headroom storage widths.
pub fn glm5next_stream_bytes(cfg: &super::formats::Glm5NextConfig, ctx: i64, _include_mtp: bool) -> u64 {
    super::glm5next_fit::slot(cfg, ctx)
}

/// Check whether a GLM-5.3-Flash serving layout with optional split full/short slots fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn glm5next_layout_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Glm5NextConfig,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    run: impl Into<GlmRun>,
) -> Result<u64, u64> {
    let run = run.into();
    let streams = full_streams.saturating_add(short_streams);
    if !(1..=8).contains(&streams)
        || full_streams <= 0
        || short_streams < 0
        || full_ctx <= 0
        || full_ctx > cfg.max_position_embeddings
        || (short_streams > 0 && !(1..full_ctx).contains(&short_ctx))
        || !(0..=4096).contains(&run.prefill)
        || cache_mib < 0
    {
        return Err(u64::MAX);
    }
    let pooled_slots = super::glm5next_fit::pooled_kv_and_slots_bytes(cfg, streams, full_ctx);
    let scratch = super::glm5next_fit::scratch(cfg, full_ctx, streams, run);
    let cache_bytes = (cache_mib as u64).saturating_mul(1u64 << 20);
    let need = weights_bytes
        .saturating_add(reserve_bytes)
        .saturating_add(scratch)
        .saturating_add(pooled_slots)
        .saturating_add(cache_bytes);
    if need < u64::MAX && need <= budget_bytes {
        Ok(need)
    } else {
        Err(need)
    }
}

/// Check whether a uniform GLM-5.3-Flash serving layout (`streams`, `ctx`, `cache_mib`) fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn glm5next_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Glm5NextConfig,
    streams: i64,
    ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    glm5next_layout_fits_uma(
        budget_bytes,
        weights_bytes,
        reserve_bytes,
        cfg,
        streams,
        ctx,
        0,
        0,
        cache_mib,
        include_mtp,
    )
}

/// DeepSeek-V4.1-Flash KV storage precision tier matching `engine/model/deepseekv41/arena_plan.h::KvPrecisionTier`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekV41KvTier {
    /// FP4 E2M1 + group-16 E4M3 compressed KV (288 B), FP4 + group-32 UE8M0 indexer K (68 B), FP8 window KV (528 B).
    NativeFp4Fp8,
    /// FP8 E4M3 + group-32 UE8M0 everywhere (528 B KV, 132 B indexer K, 528 B window KV).
    Fp8,
    /// BF16 everywhere (1024 B KV, 256 B indexer K, 1024 B window KV).
    Bf16,
}

fn align_up_256(n: u64) -> u64 {
    n.saturating_add(255) & !255u64
}

/// Engram files can exceed the usual Hub file size limit. Only the embedding rows stay on disk.
pub(super) fn is_engram_sidecar(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".safetensors") else { return false };
    stem == "ngram_embedding"
        || ["ngram_embedding-", "engram-"]
            .iter()
            .any(|prefix| stem.strip_prefix(prefix).is_some_and(|suffix| !suffix.is_empty() && !suffix.contains('/')))
}

/// The 1214 shards also contain the projections. Charge their expanded device types, not the FP8 file sizes.
pub(super) fn engram_projection_bytes(key: &str, cfg: &super::formats::DeepseekV41Config) -> u64 {
    let h = cfg.hidden_size.max(0) as u64;
    let hc = cfg.hc_mult.max(1) as u64;
    if key.ends_with(".engram.wkv.weight") {
        h.saturating_mul(hc + 1).saturating_mul(cfg.engram_concat_dim()).saturating_mul(2)
    } else if key.ends_with(".engram.q_weight") || key.ends_with(".engram.k_weight") {
        h.saturating_mul(hc).saturating_mul(4)
    } else {
        0
    }
}

/// Match the aligned uploads in `gpu_weights.h` and `vision_gpu.h`. Shard names do not identify
/// SSD tables or the optional tower. Use the indexed tensor name and its own shape, including mixed-K tiles.
pub(super) fn deepseekv41_tensor_bytes(
    cfg: &super::formats::DeepseekV41Config,
    key: &str,
    tensor: &crucible_chat::Value,
    include_mtp: bool,
    include_vision: bool,
) -> Option<u64> {
    use crucible_chat::Value;
    let key = key.strip_prefix("model.").unwrap_or(key);
    let vision = key.starts_with("vision.")
        || key.starts_with("aligner.")
        || matches!(key, "image_start" | "image_newline" | "image_end");
    if (vision && !include_vision)
        || (key.starts_with("mtp.") && (!include_mtp || key.ends_with(".gate.bias_vl")))
        || key.ends_with(".mul1")
        || key.ends_with(".engram.embed.weight")
        || key.ends_with(".engram.embed.scale")
        || key.ends_with(".engram.wkv.scale")
    {
        return Some(0);
    }
    let dtype = tensor.get("dtype")?.as_str()?;
    let shape = tensor.get("shape")?.as_list()?;
    let elements = shape.iter().try_fold(1u64, |n, dim| match dim {
        Value::Int(d) if *d > 0 => Some(n.saturating_mul(*d as u64)),
        _ => None,
    })?;
    let groups = cfg.o_groups.max(1) as u64;
    let markov_embed = key.ends_with(".markov_head.embed.weight") || key.ends_with(".markov_head.markov_w1.weight");
    let linear = shape.len() == 2 && key.ends_with(".weight") && !key.ends_with(".patch_embed.proj.weight");
    let width = match dtype {
        // Engram expands once. Other FP8 matrices and their 32x32 scale grids stay in separate byte arrays.
        "F8_E4M3" if key.ends_with(".engram.wkv.weight") => 2,
        "F8_E4M3" | "F8_E8M0" => 1,
        "I16" => 2, // EXL3 trellis
        "F16" if key.ends_with(".suh") || key.ends_with(".svh") => 2,
        _ if matches!(key, "embed.weight" | "embed_tokens.weight") => 2,
        "BF16" if markov_embed || (vision && linear) => 2,
        // PlanWoA uses SliceToF32 for each group of a non-FP8 unsplit matrix.
        "F32" | "BF16" | "F16" if key.ends_with(".wo_a.weight") => {
            return Some(align_up_256(elements.div_ceil(groups).saturating_mul(4)).saturating_mul(groups));
        }
        "F16" if linear && !markov_embed => 2,
        "F32" | "BF16" | "F16" => 4,
        _ => return None,
    };
    let mut bytes = align_up_256(elements.saturating_mul(width));
    if key.ends_with(".gate.bias") || key.ends_with(".gate.e_score_correction_bias") {
        // One router per layer. Its length gives the actual expert count, also for the smaller DSpark layers.
        const LINEAR: u64 = 56; // sizeof(Dsv41DeviceLinear), three per Dsv41DeviceExpert
        bytes = bytes
            .saturating_add(align_up_256(elements.saturating_mul(3 * LINEAR)))
            .saturating_add(align_up_256(groups.saturating_mul(LINEAR)));
    }
    Some(bytes)
}

/// Exact per-slot byte footprint for DeepSeek-V4.1-Flash, mirroring `engine/model/deepseekv41/arena_plan.h::PlanDeepseekV41SlotBytes`
/// byte-for-byte. Both Engram layouts share one host row cache across all slots.
pub fn deepseekv41_stream_bytes_with_tier(
    cfg: &super::formats::DeepseekV41Config,
    ctx: i64,
    include_mtp: bool,
    tier: DeepseekV41KvTier,
) -> u64 {
    if ctx <= 0 {
        return 0;
    }
    let hd = cfg.head_dim.max(0) as u64;
    let ihd = cfg.index_head_dim.max(0) as u64;
    let (win_pos, comp_pos, idx_pos) = match tier {
        DeepseekV41KvTier::NativeFp4Fp8 => (hd + hd / 32, hd / 2 + hd / 16, ihd / 2 + ihd / 32),
        DeepseekV41KvTier::Fp8 => (hd + hd / 32, hd + hd / 32, ihd + ihd / 32),
        DeepseekV41KvTier::Bf16 => (hd * 2, hd * 2, ihd * 2),
    };
    let win_cap = cfg.sliding_window.max(0) as u64;
    let per_layer_win = align_up_256(win_cap.saturating_mul(win_pos));
    let window_kv_bytes = align_up_256((cfg.num_hidden_layers.max(0) as u64).saturating_mul(per_layer_win));
    let mtp_window_kv_bytes = if include_mtp && cfg.num_nextn_predict_layers > 0 {
        align_up_256((cfg.num_nextn_predict_layers as u64).saturating_mul(per_layer_win))
    } else {
        0
    };
    let mut compress_kv_bytes: u64 = 0;
    let mut indexer_k_bytes: u64 = 0;
    let mut pooled_state_bytes: u64 = 0;
    for &src in &cfg.kv_source_layer_ids {
        let r = cfg.compress_ratio(src);
        if r <= 0 {
            continue;
        }
        let slots = (ctx / r).max(1) as u64;
        compress_kv_bytes = compress_kv_bytes.saturating_add(align_up_256(slots.saturating_mul(comp_pos)));
        indexer_k_bytes = indexer_k_bytes.saturating_add(align_up_256(slots.saturating_mul(idx_pos)));
        if r > 1 {
            let state = align_up_256((r as u64).saturating_mul(hd).saturating_mul(4));
            pooled_state_bytes = pooled_state_bytes.saturating_add(state.saturating_mul(2));
        }
    }
    let engram_history_bytes =
        if !cfg.engram_layer_ids.is_empty() { align_up_256((ctx as u64).saturating_mul(4)) } else { 0 };
    window_kv_bytes
        .saturating_add(mtp_window_kv_bytes)
        .saturating_add(compress_kv_bytes)
        .saturating_add(indexer_k_bytes)
        .saturating_add(pooled_state_bytes)
        .saturating_add(engram_history_bytes)
}

/// Default per-slot byte footprint for DeepSeek-V4.1-Flash using the native FP4-KV + FP4-Idx + FP8-Window precision tier.
pub fn deepseekv41_stream_bytes(cfg: &super::formats::DeepseekV41Config, ctx: i64, include_mtp: bool) -> u64 {
    deepseekv41_stream_bytes_with_tier(cfg, ctx, include_mtp, DeepseekV41KvTier::NativeFp4Fp8)
}

/// Shared execution workspace bytes matching `engine/model/deepseekv41/arena_plan.h::PlanDeepseekV41WorkspaceBytes`.
pub fn deepseekv41_workspace_bytes(cfg: &super::formats::DeepseekV41Config, max_prefill_rows: i64) -> u64 {
    deepseekv41_live_workspace_bytes(cfg, max_prefill_rows, cfg.max_position_embeddings)
}

/// Live phase-aliased GPU execution workspace bytes mirroring `PlanDeepseekV41WorkspaceLayout`
/// in `engine/model/deepseekv41/arena_plan.h` (PERSIST + union of ENGRAM/ATTN/MOE/POST phases,
/// 32 MiB persistent EXL3 partial, strip-chunked Q/O <= 2048 + 280 MiB PHASE_ATTN partial,
/// BF16 grouped / FP32 exact-capped MoE, and 256-row capped DSpark taps).
pub fn deepseekv41_live_workspace_bytes(
    cfg: &super::formats::DeepseekV41Config,
    max_prefill_rows: i64,
    max_ctx: i64,
) -> u64 {
    const IDX_SCORE_BUDGET_BYTES: u64 = 32u64 << 20;
    const MOE_BUCKET_BYTES: u64 = 12; // struct Dsv41MoeWmmaBucket { int expert_id, start, count; }
    const MOE_GROUP_SLOTS: u64 = 384; // kDsv41GroupSlots in prefill_policy.h
    const ATTN_STRIP_MAX_ROWS: u64 = 2048;
    const DSPARK_TAP_CAP_ROWS: u64 = 256;
    const EXACT_MOE_CAP_ROWS: u64 = 256;

    let has_mtp = cfg.num_nextn_predict_layers > 0;
    let dspark_block_size: u64 = if has_mtp { 5 } else { 0 };
    let blk_min = (dspark_block_size + 1).max(1);
    let m_rows = (max_prefill_rows.max(1) as u64).max(blk_min);
    let m_seq = (max_ctx.max(1) as u64).max(m_rows.saturating_add(1));
    let m_comp = m_seq.max(1);
    let idx_topk = cfg.index_topk.max(0) as u64;
    let m_topk = (cfg.sliding_window.max(0) as u64).saturating_add(idx_topk.max(blk_min));
    let max_score_rows = (IDX_SCORE_BUDGET_BYTES / m_comp.saturating_mul(4).max(1)).max(1);
    let score_rows = m_rows.min(max_score_rows);
    let lm_rows = m_rows.min(blk_min.max(16));
    let strip_rows = m_rows.min(ATTN_STRIP_MAX_ROWS);
    let tap_rows = m_rows.min(DSPARK_TAP_CAP_ROWS.max(blk_min));

    let t = m_rows;
    let t_s = strip_rows;
    let t_lm = lm_rows;
    let t_idx = score_rows;
    let t_tap = tap_rows;
    let h = cfg.hidden_size.max(0) as u64;
    let hc = cfg.hc_mult.max(1) as u64;
    let nh = cfg.num_attention_heads.max(0) as u64;
    let hd = cfg.head_dim.max(0) as u64;
    let rd_half = (cfg.qk_rope_head_dim.max(0) / 2) as u64;
    let ql = cfg.q_lora_rank.max(0) as u64;
    let ot = (cfg.o_groups.max(0) as u64).saturating_mul(cfg.o_lora_rank.max(0) as u64);
    let ihd = cfg.index_head_dim.max(1) as u64;
    let inh = cfg.index_n_heads.max(1) as u64;
    let dspark_e = if has_mtp { 128u64 } else { 0 };
    let dspark_k = if has_mtp { 3u64 } else { 0 };
    let e_max = (cfg.n_routed_experts.max(0) as u64).max(dspark_e);
    let k_max = (cfg.num_experts_per_tok.max(0) as u64).max(dspark_k);
    let k_route_max = (cfg.n_routed_experts.max(0) as u64).clamp(1, 32);
    let i_dim = cfg.moe_intermediate_size.max(0) as u64;
    let si = i_dim.saturating_mul(cfg.n_shared_experts.max(1) as u64);
    let v = cfg.vocab_size.max(0) as u64;
    let n_taps = cfg.num_nextn_predict_layers.max(1) as u64;
    let eng_cat: u64 = if !cfg.engram_layer_ids.is_empty() { cfg.engram_concat_dim().max(1) } else { 1 };
    let blk_sz = blk_min;
    let m_rank: u64 = if has_mtp { 256 } else { 0 };
    let cbs = cfg.candidate_block_size.max(1) as u64;
    let max_cblocks = m_comp.saturating_add(cbs - 1) / cbs;
    let kv_bank_rows = (cfg.sliding_window.max(0) as u64).saturating_add(t);

    let moe_slots = t.saturating_mul(k_max).max(blk_min.saturating_mul(k_route_max));
    let exact_slots =
        moe_slots.min(EXACT_MOE_CAP_ROWS.saturating_mul(k_max).max(blk_min.saturating_mul(k_route_max)));

    let part_persist_min_elems = exact_slots
        .saturating_mul(h.max(i_dim))
        .max(t_lm.saturating_mul(v))
        .max(t.min(EXACT_MOE_CAP_ROWS).saturating_mul(h.max(si).max((hc + 1).saturating_mul(h)).max(e_max)));
    let part_persist_raw = part_persist_min_elems.saturating_mul(4);
    let part_persist_bytes = if part_persist_raw <= (32u64 << 20) && t >= 256 && h >= 4096 {
        32u64 << 20
    } else {
        align_up_256(part_persist_raw)
    };

    let max_attn_in = h.max(ql).max(ot).max(hd).max(ihd);
    let max_attn_out = ql.max(nh.saturating_mul(hd)).max(ot).max(hd).max(ihd).max(inh.saturating_mul(ihd));
    let mut part_attn_min_elems = t.min(EXACT_MOE_CAP_ROWS).saturating_mul(max_attn_out);
    let split_tiles = m_topk.saturating_add(31) / 32;
    let split_elems = split_tiles
        .saturating_mul((32u64 * 512 / 2).saturating_add(nh.saturating_mul(32 + 16 + 1)))
        .saturating_add(nh);
    part_attn_min_elems = part_attn_min_elems.max(split_elems);
    if t >= 1024 && t_idx >= 8 && m_comp >= 128 && inh == 32 && ihd == 128 {
        let byte_idx_elems = t_idx
            .saturating_mul(32)
            .saturating_add(m_comp)
            .saturating_mul(33)
            .saturating_add(m_comp.saturating_add(7) / 8)
            .saturating_add(t_idx);
        part_attn_min_elems = part_attn_min_elems.max(byte_idx_elems);
    }
    let mut part_attn_bytes = align_up_256(part_attn_min_elems.saturating_mul(4));
    if h >= 4096 && nh >= 32 {
        if t >= 2048 {
            part_attn_bytes = part_attn_bytes.max(280u64 << 20);
        } else if t >= 1024 {
            part_attn_bytes = part_attn_bytes.max(160u64 << 20);
        }
    }

    let xh_moe_a_elems = t.saturating_mul(h.max(si)).max(moe_slots.saturating_mul(h.max(i_dim)));
    let xh_moe_b_elems = moe_slots.saturating_mul(h);
    let xh_post_elems = t_lm
        .saturating_mul(h)
        .max(t_tap.saturating_mul(n_taps).saturating_mul(h))
        .max(blk_sz.saturating_mul(h.saturating_add(m_rank)))
        .max(t.min(64).saturating_mul(h.saturating_add(m_rank)));

    let add = |acc: u64, bytes: u64| acc.saturating_add(align_up_256(bytes));
    let persist = [
        rd_half.saturating_mul(8),
        rd_half.saturating_mul(8),
        t.saturating_mul(4),
        t.saturating_mul(4),
        t.saturating_mul(4),
        t.saturating_mul(4),
        t,
        t,
        t.saturating_mul(hc).saturating_mul(h).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(h).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(hc).saturating_mul(4),
        t.saturating_mul(hc).saturating_mul(hc + 2).saturating_mul(16),
        t.saturating_mul(4),
        t.saturating_mul(h).max(m_rank).saturating_mul(4),
        t.saturating_mul(h).saturating_mul(4),
        t.saturating_mul(m_topk).saturating_mul(4),
        t.saturating_mul(idx_topk.max(1)).saturating_mul(4),
        t.saturating_mul(cfg.candidate_topk_blocks.max(1) as u64).saturating_mul(4),
        t.saturating_mul(4),
        part_persist_bytes,
        t_lm.saturating_mul(v).saturating_mul(4),
        t_tap.saturating_mul(n_taps).saturating_mul(h).saturating_mul(4),
        v.saturating_mul(4),
        blk_sz.saturating_mul(h.saturating_add(m_rank)).saturating_mul(4),
        blk_sz.saturating_mul(4),
        blk_sz.saturating_add(1).saturating_mul(4),
    ]
    .into_iter()
    .fold(0u64, add);

    let phase_engram = [
        t.saturating_mul(eng_cat).saturating_mul(4),
        t.saturating_mul(hc + 1).saturating_mul(h).saturating_mul(4),
        t.saturating_mul(eng_cat).saturating_mul(2),
    ]
    .into_iter()
    .fold(0u64, add);

    let phase_attn = [
        t.saturating_mul(ql).saturating_mul(4),
        t_s.saturating_mul(nh).saturating_mul(hd).saturating_mul(4),
        t.saturating_mul(hd).saturating_mul(4),
        kv_bank_rows.saturating_mul(hd).saturating_mul(4),
        t_s.saturating_mul(nh).saturating_mul(hd).saturating_mul(4),
        t.saturating_mul(ot).saturating_mul(4),
        t.saturating_mul(hd).saturating_mul(4),
        t.saturating_mul(hd).saturating_mul(4),
        t.saturating_mul(hd).saturating_mul(4),
        t.saturating_mul(ihd).saturating_mul(4),
        t.saturating_mul(inh).saturating_mul(ihd).saturating_mul(4),
        t.saturating_mul(inh).saturating_mul(4),
        t_idx.saturating_mul(m_comp).saturating_mul(4),
        t_idx.saturating_mul(max_cblocks).saturating_mul(4),
        t_idx.saturating_mul(m_comp),
        t.saturating_mul(max_attn_in).saturating_mul(2),
        part_attn_bytes,
    ]
    .into_iter()
    .fold(0u64, add);

    let moe_gate_up_bytes = moe_slots.saturating_mul(i_dim).saturating_mul(2).max(exact_slots.saturating_mul(i_dim).saturating_mul(4));
    let moe_exp_out_bytes = moe_slots.saturating_mul(h).saturating_mul(2).max(exact_slots.saturating_mul(h).saturating_mul(4));
    let phase_moe = [
        t.saturating_mul(e_max).saturating_mul(4),
        moe_slots.saturating_mul(4),
        moe_slots.saturating_mul(4),
        moe_gate_up_bytes,
        moe_gate_up_bytes,
        exact_slots.saturating_mul(i_dim).saturating_mul(4),
        moe_exp_out_bytes,
        moe_slots.saturating_mul(4),
        moe_slots.max(4 * moe_slots.min(MOE_GROUP_SLOTS)).saturating_mul(MOE_BUCKET_BYTES),
        t.saturating_mul(si).saturating_mul(4),
        t.saturating_mul(si).saturating_mul(4),
        t.saturating_mul(si).saturating_mul(4),
        t.saturating_mul(h).saturating_mul(4),
        xh_moe_a_elems.saturating_mul(2),
        xh_moe_b_elems.saturating_mul(2),
        exact_slots.saturating_mul(i_dim).saturating_mul(4),
    ]
    .into_iter()
    .fold(0u64, add);

    let phase_post = [
        t.saturating_mul(h).saturating_mul(4),
        t.saturating_mul(h).saturating_mul(4),
        t.saturating_mul(h).saturating_mul(4),
        xh_post_elems.saturating_mul(2),
        t_tap.saturating_mul(hd).saturating_mul(4),
    ]
    .into_iter()
    .fold(0u64, add);

    persist.saturating_add(phase_engram.max(phase_attn).max(phase_moe).max(phase_post))
}

pub const DEEPSEEKV41_KV_PAGE_TOKENS: u64 = 64;
pub const DEEPSEEKV41_KV_PAGES_PER_SEGMENT: u64 = 4096;
pub const DEEPSEEKV41_KV_MIN_SEGMENTS: u64 = 2;

/// O(1) fixed per-slot device state (sliding-window rings, DSpark windows, compressor groups).
/// Mirrors `engine/model/deepseekv41/kv_pool_layout.h::ComputeDsv41PagedKvGeometry().fixed_slot_bytes` byte-for-byte.
pub fn deepseekv41_fixed_slot_bytes(cfg: &super::formats::DeepseekV41Config, include_mtp: bool) -> u64 {
    let hd = cfg.head_dim.max(0) as u64;
    let win_pos = hd.saturating_add(hd / 32);
    let win_cap = cfg.sliding_window.max(0) as u64;
    let per_layer_win = align_up_256(win_cap.saturating_mul(win_pos));
    let window_kv_bytes = align_up_256((cfg.num_hidden_layers.max(0) as u64).saturating_mul(per_layer_win));
    let mtp_window_kv_bytes = if include_mtp && cfg.num_nextn_predict_layers > 0 {
        align_up_256((cfg.num_nextn_predict_layers as u64).saturating_mul(per_layer_win))
    } else {
        0
    };
    let mut comp_state_bytes: u64 = 0;
    for &src in &cfg.kv_source_layer_ids {
        let r = cfg.compress_ratio(src);
        if r > 1 {
            let state = align_up_256((r as u64).saturating_mul(hd).saturating_mul(4));
            comp_state_bytes = comp_state_bytes.saturating_add(state.saturating_mul(2));
        }
    }
    window_kv_bytes.saturating_add(mtp_window_kv_bytes).saturating_add(comp_state_bytes)
}

/// DSpark verify rollback buffer bytes per slot.
/// Mirrors `engine/model/deepseekv41/kv_pool_layout.h::ComputeDsv41PagedKvGeometry().rollback_bytes` byte-for-byte.
pub fn deepseekv41_rollback_bytes(cfg: &super::formats::DeepseekV41Config, include_mtp: bool) -> u64 {
    if !include_mtp || cfg.num_nextn_predict_layers <= 0 {
        return 0;
    }
    const VERIFY: u64 = 6;
    let hd = cfg.head_dim.max(0) as u64;
    let window = cfg.sliding_window.max(0) as u64;
    let stride = hd.saturating_add(hd / 32);
    let delta = align_up_256(stride.saturating_mul(window.min(VERIFY)));
    let steps = if VERIFY > window { align_up_256(stride.saturating_mul(VERIFY)) } else { 0 };
    let mut rollback = delta.saturating_add(steps).saturating_mul(cfg.num_hidden_layers.max(0) as u64);
    for &src in &cfg.kv_source_layer_ids {
        let ratio = cfg.compress_ratio(src);
        if ratio > 1 {
            let state = hd.saturating_mul(4).saturating_mul(ratio as u64);
            let saved = align_up_256(state).saturating_add(align_up_256(state.saturating_mul(VERIFY)));
            rollback = rollback.saturating_add(saved.saturating_mul(2));
        }
    }
    rollback
}

/// Exact payload bytes of one 64-token unified paged KV page across all KV source layers (native FP4/FP8 tier).
/// Mirrors `engine/model/deepseekv41/kv_pool_layout.h::ComputeDsv41PagedKvGeometry().page_payload_bytes` byte-for-byte.
pub fn deepseekv41_page_payload_bytes(cfg: &super::formats::DeepseekV41Config) -> u64 {
    let hd = cfg.head_dim.max(0) as u64;
    let ihd = cfg.index_head_dim.max(0) as u64;
    let comp_pos = hd / 2 + hd / 16;
    let idx_pos = ihd / 2 + ihd / 32;
    let mut total: u64 = 0;
    for &src in &cfg.kv_source_layer_ids {
        let r = cfg.compress_ratio(src);
        if r <= 0 {
            continue;
        }
        let rows_per_page = DEEPSEEKV41_KV_PAGE_TOKENS / (r as u64);
        total = total.saturating_add(rows_per_page.saturating_mul(comp_pos.saturating_add(idx_pos)));
    }
    total
}

/// Exact 256-byte-aligned allocation bytes for one dynamic GPU KV segment of `pages_per_segment` pages.
/// Mirrors `engine/model/deepseekv41/kv_pool_layout.h::Dsv41PagedKvGeometry::SegmentAllocBytes` byte-for-byte.
pub fn deepseekv41_segment_alloc_bytes(cfg: &super::formats::DeepseekV41Config, pages_per_segment: u64) -> u64 {
    if pages_per_segment == 0 {
        return 0;
    }
    let hd = cfg.head_dim.max(0) as u64;
    let ihd = cfg.index_head_dim.max(0) as u64;
    let comp_pos = hd / 2 + hd / 16;
    let idx_pos = ihd / 2 + ihd / 32;
    let mut total: u64 = 0;
    for &src in &cfg.kv_source_layer_ids {
        let r = cfg.compress_ratio(src);
        if r <= 0 {
            continue;
        }
        let rows_per_page = DEEPSEEKV41_KV_PAGE_TOKENS / (r as u64);
        let comp_bytes = align_up_256(pages_per_segment.saturating_mul(rows_per_page).saturating_mul(comp_pos));
        let idx_bytes = align_up_256(pages_per_segment.saturating_mul(rows_per_page).saturating_mul(idx_pos));
        total = total.saturating_add(comp_bytes).saturating_add(idx_bytes);
    }
    total
}

/// Unified dynamic paged KV pool admission footprint for DeepSeek-V4.1: O(1) fixed per-slot state plus
/// rollback buffers across `streams`, per-slot speculative overflow pages plus one staging page, and the
/// minimum pooled segment floor required so at least one full `full_ctx` sequence fits.
pub fn deepseekv41_pooled_kv_and_slots_bytes(
    cfg: &super::formats::DeepseekV41Config,
    streams: i64,
    full_ctx: i64,
    include_mtp: bool,
) -> u64 {
    if streams <= 0 || full_ctx <= 0 {
        return 0;
    }
    let s = streams as u64;
    let fixed = s.saturating_mul(
        deepseekv41_fixed_slot_bytes(cfg, include_mtp).saturating_add(deepseekv41_rollback_bytes(cfg, include_mtp)),
    );
    let overflow_and_stage = s.saturating_add(1).saturating_mul(deepseekv41_page_payload_bytes(cfg));
    let min_pages = (full_ctx as u64).div_ceil(DEEPSEEKV41_KV_PAGE_TOKENS);
    let min_segs = min_pages.div_ceil(DEEPSEEKV41_KV_PAGES_PER_SEGMENT).max(DEEPSEEKV41_KV_MIN_SEGMENTS);
    let pool_floor = min_segs.saturating_mul(deepseekv41_segment_alloc_bytes(cfg, DEEPSEEKV41_KV_PAGES_PER_SEGMENT));
    fixed.saturating_add(overflow_and_stage).saturating_add(pool_floor)
}

/// Phase-aliased DeepSeek-V4.1 GPU vision workspace bytes, mirroring
/// `engine/model/deepseekv41/arena_plan.h::PlanDeepseekV41VisionWorkspaceBytes` byte-for-byte.
pub fn deepseekv41_vision_workspace_bytes(cfg: &super::formats::DeepseekV41Config) -> u64 {
    let Some(vg) = cfg.vision.as_ref().filter(|_| cfg.has_vision) else {
        return 0;
    };
    let n = vg.max_vit_patches();
    let h = vg.hidden_size.max(0) as u64;
    let i_dim = vg.intermediate_size.max(0) as u64;
    let p = vg.patch_dim();
    let a_in = vg.aligner_in_dim();
    let d_txt = cfg.hidden_size.max(0) as u64;
    let max_tok = vg.max_image_tokens.max(0) as u64;
    let max_llm = (vg.max_image_tokens - 2).max(1) as u64;
    if n == 0 || h == 0 || i_dim == 0 || p == 0 || a_in == 0 || d_txt == 0 || max_tok < 4 {
        return 0;
    }
    let tile_rows = n.min(256);
    let max_in = h.max(i_dim).max(a_in).max(d_txt);
    let max_out = (3u64.saturating_mul(h)).max(2u64.saturating_mul(i_dim)).max(d_txt);
    let al = |elems: u64, elem_bytes: u64| align_up_256(elems.saturating_mul(elem_bytes));
    let persist = al(n.saturating_mul(h), 4)
        .saturating_add(al(n.saturating_mul(h), 4))
        .saturating_add(al(max_tok.saturating_mul(d_txt), 4))
        .saturating_add(al(max_tok, 4))
        .saturating_add(al(tile_rows.saturating_mul(max_in), 2))
        .saturating_add(al(tile_rows.saturating_mul(max_out), 4));
    let phase_patch = al(n.saturating_mul(p), 1);
    let phase_attn = 3u64
        .saturating_mul(al(n.saturating_mul(h), 4))
        .saturating_add(al(tile_rows.saturating_mul(3u64.saturating_mul(h)), 4));
    let phase_mlp = al(tile_rows.saturating_mul(2u64.saturating_mul(i_dim)), 4)
        .saturating_add(al(tile_rows.saturating_mul(i_dim), 4));
    let phase_aligner = al(max_llm.saturating_mul(a_in), 4).saturating_add(al(max_llm.saturating_mul(d_txt), 4));
    persist.saturating_add(phase_patch.max(phase_attn).max(phase_mlp).max(phase_aligner))
}

/// Expected GPU weight bytes for the DeepSeek-V4.1 vision tower + aligner + delimiters, mirroring
/// `engine/model/deepseekv41/arena_plan.h::PlanDeepseekV41VisionWeightBytes` byte-for-byte.
pub fn deepseekv41_vision_weight_bytes(cfg: &super::formats::DeepseekV41Config, exl3_k6: bool) -> u64 {
    let Some(vg) = cfg.vision.as_ref().filter(|_| cfg.has_vision) else {
        return 0;
    };
    let l = vg.num_hidden_layers.max(0) as u64;
    let h = vg.hidden_size.max(0) as u64;
    let i_dim = vg.intermediate_size.max(0) as u64;
    let p = vg.patch_dim();
    let a_in = vg.aligner_in_dim();
    let d_txt = cfg.hidden_size.max(0) as u64;
    let dense_f16 = |r: u64, c: u64| align_up_256(r.saturating_mul(c).saturating_mul(2));
    let vec_f32 = |n: u64| align_up_256(n.saturating_mul(4));
    let exl3_b = |r: u64, c: u64| {
        let tiles = (r / 16).saturating_mul(c / 16);
        align_up_256(tiles.saturating_mul(192))
            .saturating_add(align_up_256(c.saturating_mul(2)))
            .saturating_add(align_up_256(r.saturating_mul(2)))
    };
    let mat = |r: u64, c: u64| if exl3_k6 { exl3_b(r, c) } else { dense_f16(r, c) };

    let mut total = align_up_256(h.saturating_mul(p).saturating_mul(4))
        .saturating_add(vec_f32(h))
        .saturating_add(vec_f32(h))
        .saturating_add(3u64.saturating_mul(vec_f32(d_txt)));
    let blk = 2u64
        .saturating_mul(vec_f32(h))
        .saturating_add(if exl3_k6 { 3u64.saturating_mul(mat(h, h)) } else { mat(3u64.saturating_mul(h), h) })
        .saturating_add(vec_f32(3u64.saturating_mul(h)))
        .saturating_add(mat(h, h))
        .saturating_add(vec_f32(h))
        .saturating_add(if exl3_k6 { 2u64.saturating_mul(mat(i_dim, h)) } else { mat(2u64.saturating_mul(i_dim), h) })
        .saturating_add(mat(h, i_dim));
    total = total.saturating_add(l.saturating_mul(blk));
    total
        .saturating_add(mat(d_txt, a_in))
        .saturating_add(vec_f32(d_txt))
        .saturating_add(mat(d_txt, d_txt))
        .saturating_add(vec_f32(d_txt))
}

/// Budget the live KV, rollback, Engram staging, head screen, phase-aliased GPU workspace, and optional vision workspace.
#[allow(clippy::too_many_arguments)]
pub fn deepseekv41_layout_fits_uma_with_vision(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::DeepseekV41Config,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    max_prefill_rows: i64,
    include_mtp: bool,
    include_vision: bool,
) -> Result<u64, u64> {
    let streams = full_streams.saturating_add(short_streams);
    if !(1..=8).contains(&streams)
        || full_streams <= 0
        || short_streams < 0
        || full_ctx <= 0
        || full_ctx > cfg.max_position_embeddings
        || (short_streams > 0 && !(1..full_ctx).contains(&short_ctx))
        || !(0..=4096).contains(&max_prefill_rows)
        || cache_mib < 0
    {
        return Err(u64::MAX);
    }
    let prefill = if max_prefill_rows > 0 { max_prefill_rows } else { full_ctx.min(4096) };
    let pooled_slots = deepseekv41_pooled_kv_and_slots_bytes(cfg, streams, full_ctx, include_mtp);
    let workspace = deepseekv41_live_workspace_bytes(cfg, prefill, full_ctx);
    // When --vision 1 is active, reserve the phase-aliased GPU vision scratch workspace (212.5 MiB on Flash 4.1).
    // The checkpoint measurement includes the tower weights only when vision is on.
    let vision_ws = if include_vision && cfg.has_vision { deepseekv41_vision_workspace_bytes(cfg) } else { 0 };
    // One raw Engram row cache belongs to the open table, not to each stream.
    let row_cache = if cfg.engram_layer_ids.is_empty() { 0 } else { 256 << 20 };
    // Each Engram layer has a pinned batch. Verify can exceed a small prefill setting.
    let pins = (cfg.engram_layer_ids.len() as u64)
        .saturating_mul(prefill.max(6) as u64)
        .saturating_mul(cfg.engram_concat_dim().saturating_mul(4));
    // Reserve Dsv41HeadScreen::Bytes() even if the optional screen falls back at load.
    let screen = if (cfg.hidden_size, cfg.vocab_size) == (5120, 129_280) { 186_250_496 } else { 0 };
    let cache_bytes = (cache_mib as u64).saturating_mul(1u64 << 20);
    let need = weights_bytes
        .saturating_add(reserve_bytes)
        .saturating_add(workspace)
        .saturating_add(vision_ws)
        .saturating_add(screen)
        .saturating_add(row_cache)
        .saturating_add(pins)
        .saturating_add(pooled_slots)
        .saturating_add(cache_bytes);
    if need < u64::MAX && need <= budget_bytes {
        Ok(need)
    } else {
        Err(need)
    }
}

/// Budget the live KV, rollback, Engram staging, head screen and phase-aliased GPU workspace (vision off).
#[allow(clippy::too_many_arguments)]
pub fn deepseekv41_layout_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::DeepseekV41Config,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    max_prefill_rows: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    deepseekv41_layout_fits_uma_with_vision(
        budget_bytes,
        weights_bytes,
        reserve_bytes,
        cfg,
        full_streams,
        full_ctx,
        short_streams,
        short_ctx,
        cache_mib,
        max_prefill_rows,
        include_mtp,
        false,
    )
}

/// Check whether a uniform DeepSeek-V4.1-Flash serving layout fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn deepseekv41_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::DeepseekV41Config,
    streams: i64,
    ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    deepseekv41_layout_fits_uma(
        budget_bytes,
        weights_bytes,
        reserve_bytes,
        cfg,
        streams,
        ctx,
        0,
        0,
        cache_mib,
        0,
        include_mtp,
    )
}

/// _fields of a "name: value" file.
fn fields(path: &std::path::Path) -> Vec<(String, String)> {
    let Ok(text) = std::fs::read_to_string(path) else { return vec![] };
    text.lines().filter_map(|l| l.split_once(':')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn field<'a>(f: &'a [(String, String)], name: &str) -> Option<&'a str> {
    f.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// _size: "1000 kB" in bytes.
fn size(text: &str) -> i64 {
    let parts: Vec<&str> = text.split_whitespace().collect();
    let factor = match parts.get(1) {
        Some(&"B") | Some(&"bytes") => 1,
        Some(&"kB") | Some(&"KiB") => 1024,
        Some(&"MiB") => 1 << 20,
        Some(&"GiB") => 1 << 30,
        _ => return 0,
    };
    if parts.len() != 2 {
        return 0;
    }
    super::options::to_int(parts[0]).ok().and_then(|a| a.int()).map(|n| n.max(0).saturating_mul(factor)).unwrap_or(0)
}

/// process_name
fn process_name(entry: &std::path::Path) -> String {
    let name =
        std::fs::read_to_string(entry.join("comm")).map(|t| t.trim().to_string()).unwrap_or_else(|_| "unknown".into());
    let name: String = name.chars().filter(|c| !c.is_control()).take(80).collect();
    if name.is_empty() {
        "unknown".into()
    } else {
        name
    }
}

/// memory_holders(host, limit) of tools/crucible_cli/memfit.py, then the exclusion of memory_holders_now.
pub fn memory_holders_now(exclude: &[i64], proc_root: &std::path::Path, uid: u32) -> Vec<Holder> {
    use std::os::unix::fs::MetadataExt;
    let mut found: Vec<(i64, String, i64, i64)> = vec![];
    if let Ok(entries) = std::fs::read_dir(proc_root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let Ok(meta) = std::fs::metadata(entry.path()) else { continue };
            if meta.uid() != uid {
                continue;
            }
            let path = entry.path();
            let rss = size(field(&fields(&path.join("status")), "VmRSS").unwrap_or(""));
            let mut clients: Vec<((String, String), i64)> = vec![];
            if let Ok(fds) = std::fs::read_dir(path.join("fdinfo")) {
                for fd in fds.flatten() {
                    let f = fields(&fd.path());
                    let key = (
                        field(&f, "drm-pdev").unwrap_or("").trim().to_string(),
                        field(&f, "drm-client-id").unwrap_or("unknown").trim().to_string(),
                    );
                    let bytes = size(field(&f, "drm-memory-gtt").unwrap_or(""))
                        .max(size(field(&f, "drm-total-gtt").unwrap_or("")));
                    match clients.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, v)) => *v = (*v).max(bytes),
                        None => clients.push((key, bytes)),
                    }
                }
            }
            let gtt: i64 = clients.iter().map(|(_, v)| v).sum();
            if rss != 0 || gtt != 0 {
                let pid: i64 = name.parse().unwrap_or(0);
                found.push((pid, process_name(&path), rss, gtt));
            }
        }
    }
    found.sort_by_key(|(pid, _, rss, gtt)| (-(*rss.max(gtt)), *pid));
    found.truncate(HOLDERS_SHOWN + exclude.len());
    found
        .into_iter()
        .filter(|(pid, ..)| !exclude.contains(pid))
        .take(HOLDERS_SHOWN)
        .map(|(pid, name, rss, gtt)| Holder { pid: pid.to_string(), name, rss: rss as f64, gtt: gtt as f64 })
        .collect()
}

#[cfg(test)]
mod tests {
    //! Mirrors the helper tests of server/tests/test_memory_fit.py.
    use super::*;
    const GIB: i64 = 1 << 30;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn inkling_charges_each_slot_and_one_shared_cache(
            ctx in 4096i64..=1_048_576, streams in 1i64..=16, split in 0i64..16,
            cache in 0i64..=131_072, reserve in 1024u64..=131_072, draft: bool,
        ) {
            let cfg = crate::cli::formats::Inkling2Config::mini(true);
            let short = split % streams;
            // gpu_state.h and gpu_mtp_state.h: 48 short-conv rings, BF16 target K and V, FP32 MTP K and V.
            let slot = |rows: u64| {
                let swa = rows.min(1024);
                let mtp = if draft { 2 * swa + rows } else { 0 };
                48 * 6656 * 4 * 4 + (40 * swa + 8 * rows) * 4096 + mtp * 8192
            };
            let need = (14 << 30) + ((reserve + cache as u64) << 20)
                + (streams - short) as u64 * slot(ctx as u64) + short as u64 * slot(ctx as u64 / 2);
            let fit = |budget, mtp| inkling2_layout_fits_uma(
                budget, 14 << 30, reserve << 20, &cfg, streams - short, ctx, short, ctx / 2, cache, mtp,
            );
            prop_assert_eq!(fit(need, draft), Ok(need));
            prop_assert_eq!(fit(need - 1, draft), Err(need));
            prop_assert!(fit(need, false).is_ok());
        }

        #[test]
        fn deepseek_charges_one_shared_pool_and_private_rollback(
            ctx in 4096i64..=1_048_576, streams in 1i64..=16, prefill in 0i64..=4096,
            cache in 0i64..=131_072, reserve in 1024u64..=131_072, draft: bool, vision: bool,
        ) {
            let cfg = crate::cli::formats::DeepseekV41Config::flash_41(true);
            // kv_pool_layout.h: three ratio-2 sources and one uncompressed source.
            let page = (3 * 32 + 64) * (288 + 68);
            let pool = (ctx as u64).div_ceil(262_144).max(2) * 4096 * page;
            let slot = deepseekv41_fixed_slot_bytes(&cfg, draft) + deepseekv41_rollback_bytes(&cfg, draft);
            let pooled = streams as u64 * (slot + page) + page + pool;
            prop_assert_eq!(deepseekv41_pooled_kv_and_slots_bytes(&cfg, streams, ctx, draft), pooled);
            let fit = |budget, n, c, mtp, tower| deepseekv41_layout_fits_uma_with_vision(
                budget, 48 << 30, reserve << 20, &cfg, n, c, 0, 0, cache, prefill, mtp, tower,
            );
            let result = fit(u64::MAX, streams, ctx, draft, vision);
            if streams > 8 {
                prop_assert_eq!(result, Err(u64::MAX));
            } else {
                let need = result.unwrap();
                prop_assert!(need >= pooled + (48 << 30) + ((reserve + cache as u64) << 20));
                prop_assert_eq!(fit(need, streams, ctx, draft, vision), Ok(need));
                prop_assert_eq!(fit(need - 1, streams, ctx, draft, vision), Err(need));
                // PlanDeepseekV41WorkspaceLayout reduces the integer row count at the 32 MiB
                // score cap. Only the three aligned index buffers may shrink as context grows.
                let index = |c: i64| {
                    let rows = if prefill == 0 { 4096 } else { prefill.max(6) } as u64;
                    let width = (c as u64).max(rows + 1);
                    let scores = rows.min((32 << 20) / (4 * width));
                    [width * 4, width.div_ceil(8) * 4, width].into_iter()
                        .map(|stride| (scores * stride).next_multiple_of(256)).sum::<u64>()
                };
                let small = (ctx / 2).max(4096);
                let previous = fit(u64::MAX, streams, small, draft, vision).unwrap();
                prop_assert!(previous <= need + index(small).saturating_sub(index(ctx)));
                prop_assert!(fit(need, streams.max(2) - 1, ctx, draft, vision).is_ok());
                prop_assert!(fit(need, streams, ctx, false, vision).is_ok());
                let text = fit(need, streams, ctx, draft, false).unwrap();
                prop_assert_eq!(need - text, if vision { deepseekv41_vision_workspace_bytes(&cfg) } else { 0 });
            }
        }
    }

    #[test]
    fn inkling_saturated_need_is_not_an_exact_fit() {
        let cfg = super::super::formats::Inkling2Config::mini(true);
        assert_eq!(inkling2_fits_uma(u64::MAX, u64::MAX, 0, &cfg, 1, 4096, 0, true), Err(u64::MAX));
    }

    fn holder(pid: i64, name: &str, rss_gb: f64, gtt_gb: f64) -> Holder {
        Holder { pid: pid.to_string(), name: name.into(), rss: (rss_gb * 1e9).trunc(), gtt: (gtt_gb * 1e9).trunc() }
    }

    fn fit(step: &str, v: [i64; 8]) -> MemoryFit {
        MemoryFit {
            step: step.into(),
            requested_streams: v[0],
            requested_context: v[1],
            requested_cache_mib: v[2],
            streams: v[3],
            context: v[4],
            cache_mib: v[5],
            free_bytes: v[6],
            need_bytes: v[7],
        }
    }

    #[test]
    fn glm_fit_counts_shared_scratch_and_four_rollback_buffers() {
        let cfg = crate::cli::formats::Glm5NextConfig::flash_53(false);
        let pooled = crate::cli::glm5next_fit::pooled_kv_and_slots_bytes(&cfg, 4, 262_144);
        let rollback = 2 * 81_330_176 + 14 * 34 * (6 * 8192 * 4 + 256) + 16 * 11 * (4096 + 1280) + 4096 * 4;
        let minimum = pooled + (2240 << 20) + 4 * rollback;
        let fit = |budget| glm5next_fits_uma(budget, 0, 0, &cfg, 4, 262_144, 0, true);
        let need = fit(u64::MAX).unwrap();
        assert!(need >= minimum, "{need} < {minimum}");
        assert_eq!(fit(need - 1), Err(need));
        assert_eq!(fit(need), Ok(need));
    }

    #[test]
    fn the_fit_line_names_old_and_new_values_the_cause_and_the_holders() {
        let f = fit("streams", [4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB]);
        let line = fit_line(&f, Some(&[holder(4120, "ollama", 0.4, 31.2), holder(2210, "firefox", 6.1, 0.0)]));
        assert!(!line.contains('\n'));
        assert!(line.starts_with("Memory fit: "));
        assert!(line.contains("4 sessions of 262,144 tokens with a 9,700 MiB conversation cache need 80.0 GiB free"));
        assert!(line.contains("70.0 GiB is free"));
        assert!(line.contains("Crucible starts 3 sessions of 262,144 tokens with a 2,048 MiB conversation cache"));
        assert!(line.contains("PID 4120 ollama: 0.4 GB host, 31.2 GB GPU; PID 2210 firefox: 6.1 GB host, 0.0 GB GPU"));
        assert!(line.contains("Crucible does not stop other programs"));
        assert!(line.contains("a smaller model (for Flash-Next, the 3.05 pack)") && line.contains("--fit off"));
        let one = fit_line(&fit("context", [1, 262144, 0, 1, 131072, 0, 8 * GIB, 16 * GIB]), Some(&[]));
        assert!(
            one.contains("1 session of 262,144 tokens needs")
                && one.contains("Crucible starts 1 session of 131,072 tokens.")
        );
        assert!(one.contains("no readable process memory values"));
    }

    #[test]
    fn the_holder_scan_leaves_out_the_server_and_its_engine() {
        let root = std::env::temp_dir().join(format!("crs-proc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (pid, name, gtt) in [(10, "crucible", 70_000_000), (11, "python", 0), (12, "ollama", 31_000_000)] {
            let entry = root.join(pid.to_string());
            std::fs::create_dir_all(entry.join("fdinfo")).unwrap();
            std::fs::write(entry.join("comm"), format!("{name}\n")).unwrap();
            std::fs::write(entry.join("status"), "VmRSS:\t1000 kB\n").unwrap();
            std::fs::write(entry.join("fdinfo/5"), format!("drm-client-id:\t{pid}\ndrm-memory-gtt:\t{gtt} KiB\n"))
                .unwrap();
        }
        // SAFETY: getuid has no preconditions.
        let uid = unsafe { libc::getuid() };
        let found = memory_holders_now(&[10, 11], &root, uid);
        assert_eq!(
            found,
            [Holder { pid: "12".into(), name: "ollama".into(), rss: 1024000.0, gtt: 31_000_000.0 * 1024.0 }]
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_fit_line_says_when_the_holder_scan_is_not_available() {
        let line = fit_line(&fit("streams", [4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB]), None);
        assert!(line.contains(
            "Programs that hold the most memory: not known (the holder scan of tools/crucible_cli is not available)"
        ));
    }

    #[test]
    fn the_sessions_line() {
        let f = fit("streams", [4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB]);
        assert_eq!(
            sessions_line(Some(3), Some(262144), Some(&f)).unwrap(),
            "Sessions: 3 of 262,144 tokens (memory fit; 4 requested)."
        );
        assert_eq!(sessions_line(Some(3), None, None), None);
    }

    #[test]
    fn deepseekv41_dense_uploads_keep_their_loader_width_and_alignment() {
        let cfg = crate::cli::formats::DeepseekV41Config::flash_41(true);
        let bytes = |key: &str, dtype, shape| {
            let header = crucible_chat::pyjson::loads(&format!(r#"{{"dtype":"{dtype}","shape":[{shape}]}}"#)).unwrap();
            deepseekv41_tensor_bytes(&cfg, key, &header, true, true).unwrap()
        };
        assert_eq!(bytes("layers.0.attn.wkv.weight", "F16", "512,5120"), 512 * 5120 * 2);
        assert_eq!(bytes("layers.0.attn.wkv.weight", "BF16", "512,5120"), 512 * 5120 * 4);
        assert_eq!(bytes("model.embed_tokens.weight", "BF16", "129280,5120"), 129280 * 5120 * 2);
        assert_eq!(bytes("mtp.2.markov_head.markov_w1.weight", "F16", "129280,256"), 129280 * 256 * 4);
        assert_eq!(bytes("layers.0.attn.wo_a.slice.0.weight", "F16", "1024,4096"), 1024 * 4096 * 2);
        // PlanWoA expands a non-FP8 unsplit matrix into separately aligned F32 slices.
        assert_eq!(bytes("layers.0.attn.wo_a.weight", "F16", "8,32"), 8 * 256);
        assert_eq!(bytes("layers.0.attn.wo_a.slice.0.scale", "F8_E8M0", "1,4"), 256);
    }

    #[test]
    fn rexl3_1m_prefill_with_dspark_keeps_six_gib_for_the_host() {
        let cfg = crate::cli::formats::DeepseekV41Config::flash_41(true);
        // 943a30c66b39: 153 FP8 code/scale pairs. The two Engram projections use F16 instead.
        let native = 2_315_780_096 + 2_261_504;
        let exl3 = 111_335_587_840 + 707_140_096; // trellises + F16 input and output scales
        let embeddings = 1_390_018_560; // BF16 token and Markov embeddings
        let expanded = 629_145_600 + 537_001_984; // Engram wkv in F16 and BF16 tensors promoted to F32
        let text = native + exl3 + embeddings + expanded + 169_262_336 + 2_667_008; // F32 + descriptor tables
        assert_eq!(text, 117_088_865_024);
        // Exact Phase 3D paged KV constants matching engine/model/deepseekv41/kv_pool_layout.h.
        assert_eq!(deepseekv41_fixed_slot_bytes(&cfg, true), 2_930_688);
        assert_eq!(deepseekv41_rollback_bytes(&cfg, true), 305_152);
        assert_eq!(deepseekv41_fixed_slot_bytes(&cfg, false), 2_930_688 - 202_752);
        assert_eq!(deepseekv41_rollback_bytes(&cfg, false), 0);
        assert_eq!(deepseekv41_page_payload_bytes(&cfg), 56_960);
        assert_eq!(deepseekv41_segment_alloc_bytes(&cfg, DEEPSEEKV41_KV_PAGES_PER_SEGMENT), 233_308_160);
        assert_eq!(
            deepseekv41_pooled_kv_and_slots_bytes(&cfg, 8, 262_144, true),
            8 * (2_930_688 + 305_152) + 9 * 56_960 + 2 * 233_308_160
        );
        assert_eq!(
            deepseekv41_pooled_kv_and_slots_bytes(&cfg, 1, 1_048_576, true),
            (2_930_688 + 305_152) + 2 * 56_960 + 4 * 233_308_160
        );
        let pooled_1m = deepseekv41_pooled_kv_and_slots_bytes(&cfg, 1, 1_048_576, true);
        let base_overhead = (6u64 << 30)
            + deepseekv41_live_workspace_bytes(&cfg, 4096, 1_048_576)
            + 186_250_496
            + (256u64 << 20)
            + 2 * 4096 * cfg.engram_concat_dim() * 4
            + pooled_1m;
        for vision in [false, true] {
            let weights = text + if vision { deepseekv41_vision_weight_bytes(&cfg, false) } else { 0 };
            let expected = weights + base_overhead + if vision { deepseekv41_vision_workspace_bytes(&cfg) } else { 0 };
            let fit = |budget| {
                deepseekv41_layout_fits_uma_with_vision(
                    budget, weights, 6 << 30, &cfg, 1, 1_048_576, 0, 0, 0, 4096, true, vision,
                )
            };
            assert_eq!(fit(128 << 30), Ok(expected));
            // Even with the 2 GiB auto-fit cache and the 6 GiB reserve, at least 6 GiB remains.
            assert_eq!(
                deepseekv41_layout_fits_uma_with_vision(
                    122 << 30, weights, 6 << 30, &cfg, 1, 1_048_576, 0, 0, 2048, 4096, true, vision,
                ),
                Ok(expected + (2 << 30)),
            );
            assert_eq!(fit(expected), Ok(expected));
            assert_eq!(fit(expected - 1), Err(expected));
        }
    }

    #[test]
    fn engram_projection_bytes_uses_configured_engram_geometry() {
        let flash = crate::cli::formats::DeepseekV41Config::flash_41(false);
        // Flash defaults: hidden=5120, hc=4, max_ngram=4 (3 ngrams), n_heads=8, head_dim=256 => 6144 cols.
        assert_eq!(
            engram_projection_bytes("layers.1.engram.wkv.weight", &flash),
            5120 * 5 * (3 * 8 * 256) * 2
        );
        assert_eq!(engram_projection_bytes("layers.1.engram.q_weight", &flash), 5120 * 4 * 4);
        assert_eq!(engram_projection_bytes("layers.1.engram.k_weight", &flash), 5120 * 4 * 4);
        assert_eq!(engram_projection_bytes("layers.1.engram.embed.weight", &flash), 0);

        // Custom Engram geometry parsed from config.json (max_ngram=3 => 2 ngrams, n_heads=4, head_dim=64 => 512 cols).
        let dir = std::env::temp_dir().join(format!("crs-dsv41-enggeom-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "deepseek_v41",
                "text_config": {
                    "hidden_size": 2560,
                    "hc_mult": 2,
                    "engram_max_ngram_size": 3,
                    "engram_n_heads": 4,
                    "engram_head_dim": 64
                }
            }"#,
        )
        .unwrap();
        let custom = crate::cli::formats::deepseekv41_config(&dir).unwrap();
        assert_eq!(
            engram_projection_bytes("layers.1.engram.wkv.weight", &custom),
            2560 * 3 * (2 * 4 * 64) * 2
        );
        assert_eq!(engram_projection_bytes("layers.1.engram.q_weight", &custom), 2560 * 2 * 4);
        assert_eq!(custom.engram_concat_dim(), 512);
        // Pinned staging in UMA layout also scales with configured Engram concat width.
        let wide_fit = deepseekv41_layout_fits_uma(u64::MAX, 0, 0, &flash, 1, 1024, 0, 0, 0, 256, false).unwrap();
        let mut narrow_flash = flash.clone();
        narrow_flash.engram_head_dim = 64; // concat_dim drops from 6144 to 1536 (1/4)
        let narrow_fit =
            deepseekv41_layout_fits_uma(u64::MAX, 0, 0, &narrow_flash, 1, 1024, 0, 0, 0, 256, false).unwrap();
        let expected_pin_delta = 2u64 * 256 * (6144 - 1536) * 4;
        assert!(wide_fit - narrow_fit >= expected_pin_delta);

        // Invalid Engram geometry (head_dim not divisible by 32, or active layers with max_ngram=1) fails closed.
        for bad in [
            r#"{"model_type": "deepseek_v41", "text_config": {"engram_head_dim": 30}}"#,
            r#"{"model_type": "deepseek_v41", "text_config": {"engram_max_ngram_size": 1}}"#,
            r#"{"model_type": "deepseek_v41", "text_config": {"engram_n_heads": 0}}"#,
        ] {
            std::fs::write(dir.join("config.json"), bad).unwrap();
            assert!(crate::cli::formats::deepseekv41_config(&dir).is_err(), "{bad}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
