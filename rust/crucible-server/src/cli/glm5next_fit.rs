//! GLM preflight uses the same 256-byte spans as scratch_plan.h. The CLI must run before it loads a plugin.
use super::formats::Glm5NextConfig;
use super::mtp_fetch::read_safetensors_header;
use crucible_chat::Value;
use std::path::Path;

/// Prefill rows that the launcher selects when the whole layout still fits. The engine default is 2,048.
pub(super) const WIDE_PREFILL: i64 = 4096;

#[derive(Clone, Copy, Debug)]
pub struct GlmRun {
    pub prefill: i64,
    pub mtp: bool,
    pub exact: bool,
    pub vision: bool,
    pub head_screen: bool,
}

impl From<bool> for GlmRun {
    fn from(mtp: bool) -> Self {
        Self { mtp, ..Self::default() }
    }
}

impl Default for GlmRun {
    fn default() -> Self {
        Self {
            prefill: 0,
            mtp: true,
            vision: true,
            exact: std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1"),
            head_screen: std::env::var("CRUCIBLE_HEAD_SCREEN").as_deref() != Ok("0"),
        }
    }
}

// The checkpoint, not config.json, supplies the two KDA projection ranks.
pub(super) fn kda_rank(shard: &Path) -> Option<i64> {
    let (_, doc) = read_safetensors_header(shard)?;
    doc.as_dict()?
        .iter()
        .filter_map(|(key, value)| {
            if !is_kda_projection(key) {
                return None;
            }
            let Value::List(shape) = value.get("shape")? else { return None };
            match shape.first()? {
                Value::Int(n) if (1..=i32::MAX as i64).contains(n) => Some(*n),
                _ => None,
            }
        })
        .max()
}

pub(super) fn is_kda_projection(key: &str) -> bool {
    key.ends_with(".self_attn.f_a_proj.weight") || key.ends_with(".self_attn.g_a_proj.weight")
}

// Geometry values are nonnegative int32s. Widen before multiplying and narrow only the final sum.
fn align(n: u128) -> u128 {
    n.next_multiple_of(256)
}

fn spans(bytes: &[u128]) -> u128 {
    bytes.iter().copied().map(align).sum()
}

fn kda(c: &Glm5NextConfig, state_width: u128) -> u128 {
    let width = c.kda_num_heads as u128 * c.kda_head_dim as u128;
    c.num_kda_layers as u128
        * spans(&[width * state_width * c.kda_head_dim as u128, width * 3 * (c.kda_short_conv_kernel - 1) as u128 * 4])
}

pub fn slot_with_widths(c: &Glm5NextConfig, ctx: i64, draft_kv: bool, state: u64, kv: u64, index: u64) -> u64 {
    if ctx <= 0 || !matches!(state, 2 | 4) || !matches!(kv, 1 | 2 | 4) || !matches!(index, 1 | 2 | 4) {
        return 0;
    }
    let n = ctx as u128;
    let pool = c.index_kpool as u128;
    let d = c.index_head_dim as u128;
    let mla = c.num_mla_layers as u128;
    let draft = if draft_kv { c.num_nextn_predict_layers as u128 } else { 0 };
    let indices = if c.index_share_for_mtp_iteration && mla > 0 { mla } else { mla + draft };
    let rows = |count: u128, dim: u128, width: u64| {
        align(count * dim * width as u128) + if width == 1 { align(count * 4) } else { 0 }
    };
    let bytes = kda(c, state as u128)
        + (mla + draft) * rows(n, c.kv_lora_rank as u128, kv)
        + indices * (rows(n.div_ceil(pool), d, index) + 2 * align(pool * d * 4))
        + align(c.hidden_size as u128 * 4);
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

pub const KV_PAGE_TOKENS: u64 = 64;
pub const KV_PAGES_PER_SEGMENT: u64 = 512;
pub const KV_MIN_SEGMENTS: u64 = 2;

/// O(1) fixed per-slot device state (KDA BF16 recurrent state + conv + MLA/MTP rolling tails + last_hidden).
/// Mirrors `engine/model/glm5next/kv_pool_layout.h::ComputeGlm5NextPagedKvGeometry().fixed_slot_bytes` byte-for-byte.
pub fn fixed_slot_bytes(c: &Glm5NextConfig) -> u64 {
    let pool = c.index_kpool.max(1) as u128;
    let d = c.index_head_dim as u128;
    let mla = c.num_mla_layers as u128;
    let draft = c.num_nextn_predict_layers as u128;
    let indices = if c.index_share_for_mtp_iteration && mla > 0 { mla } else { mla + draft };
    let bytes = kda(c, 2) + indices * (2 * align(pool * d * 4)) + align(c.hidden_size as u128 * 4);
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

/// Exact payload bytes of one 64-token unified paged KV page across all MLA and MTP layers.
/// Mirrors `engine/model/glm5next/kv_pool_layout.h::ComputeGlm5NextPagedKvGeometry().page_payload_bytes` byte-for-byte.
pub fn page_payload_bytes(c: &Glm5NextConfig) -> u64 {
    let pt = KV_PAGE_TOKENS as u128;
    let pool = c.index_kpool.max(1) as u128;
    let kp_blks = pt.div_ceil(pool);
    let kv = c.kv_lora_rank as u128;
    let d = c.index_head_dim as u128;
    let mla = c.num_mla_layers as u128;
    let draft = c.num_nextn_predict_layers as u128;
    let mla_b = mla * (pt * kv + pt * 4 + kp_blks * d * 2);
    let mtp_kp = if c.index_share_for_mtp_iteration && mla > 0 { 0 } else { kp_blks * d * 2 };
    let mtp_b = draft * (pt * kv + pt * 4 + mtp_kp);
    u64::try_from(mla_b + mtp_b).unwrap_or(u64::MAX)
}

/// Exact 256-byte-aligned allocation bytes for one dynamic GPU KV segment of `pages_per_segment` pages.
/// Mirrors `engine/model/glm5next/kv_pool_layout.h::Glm5NextPagedKvGeometry::SegmentAllocBytes` byte-for-byte.
pub fn segment_alloc_bytes(c: &Glm5NextConfig, pages_per_segment: u64) -> u64 {
    let pps = pages_per_segment as u128;
    let pt = KV_PAGE_TOKENS as u128;
    let pool = c.index_kpool.max(1) as u128;
    let kp_blks = pt.div_ceil(pool);
    let kv = c.kv_lora_rank as u128;
    let d = c.index_head_dim as u128;
    let mla = c.num_mla_layers as u128;
    let draft = c.num_nextn_predict_layers as u128;
    let mla_b = mla * (align(pps * pt * kv) + align(pps * pt * 4) + align(pps * kp_blks * d * 2));
    let mtp_kp = if c.index_share_for_mtp_iteration && mla > 0 { 0 } else { align(pps * kp_blks * d * 2) };
    let mtp_b = draft * (align(pps * pt * kv) + align(pps * pt * 4) + mtp_kp);
    u64::try_from(mla_b + mtp_b).unwrap_or(u64::MAX)
}

/// Unified dynamic paged KV pool admission footprint: O(1) fixed per-slot state across `streams`,
/// per-slot speculative overflow pages plus one staging page, and the minimum pooled segment floor
/// required so at least one full `full_ctx` sequence fits.
pub fn pooled_kv_and_slots_bytes(c: &Glm5NextConfig, streams: i64, full_ctx: i64) -> u64 {
    if streams <= 0 || full_ctx <= 0 {
        return 0;
    }
    let s = streams as u128;
    let fixed = s * fixed_slot_bytes(c) as u128;
    let overflow_and_stage = (s + 1) * page_payload_bytes(c) as u128;
    let min_pages = (full_ctx as u64).div_ceil(KV_PAGE_TOKENS);
    let min_segs = min_pages.div_ceil(KV_PAGES_PER_SEGMENT).max(KV_MIN_SEGMENTS) as u128;
    let pool_floor = min_segs * segment_alloc_bytes(c, KV_PAGES_PER_SEGMENT) as u128;
    u64::try_from(fixed + overflow_and_stage + pool_floor).unwrap_or(u64::MAX)
}

pub fn slot(c: &Glm5NextConfig, ctx: i64) -> u64 {
    use super::memory_fit::{
        GLM5NEXT_INDEXER_KEY_ELEM_BYTES, GLM5NEXT_KDA_STATE_ELEM_BYTES, GLM5NEXT_MLA_KV_ELEM_BYTES,
    };
    // DeviceState allocates draft KV even when --mtp-window 0 disables verification.
    slot_with_widths(
        c,
        ctx,
        true,
        GLM5NEXT_KDA_STATE_ELEM_BYTES,
        GLM5NEXT_MLA_KV_ELEM_BYTES,
        GLM5NEXT_INDEXER_KEY_ELEM_BYTES,
    )
}

fn rollback(c: &Glm5NextConfig) -> u128 {
    const DRAFTS: u128 = 15;
    let pool = c.index_kpool as u128;
    let d = c.index_head_dim as u128;
    let index = 2 * align(pool * d * 4) + (1 + DRAFTS.div_ceil(pool)) * align(d * 2);
    let mla = c.num_mla_layers as u128 * index;
    let extra = if c.index_share_for_mtp_iteration && c.num_mla_layers > 0 { 0 } else { index };
    // Glm5NextRollbackLayout saves two KDA snapshots and replays the remaining steps from QKV, vectors and beta.
    let heads = c.kda_num_heads as u128;
    let width = heads * c.kda_head_dim as u128;
    let step = align(3 * width * 4) + 3 * align(width * 4) + align(heads * 4);
    let replay = (DRAFTS - 1) * c.num_kda_layers as u128 * step;
    2 * kda(c, 2) + replay + (DRAFTS + 1) * mla + extra + align(c.hidden_size as u128 * 4)
}

fn vision(c: &Glm5NextConfig, ctx: u128) -> (u128, u128) {
    const MAX_IMAGE_PIXELS: u128 = 4_194_304; // kGlm5NextMaxImagePixels in arena_plan.h
    let Some(v) = &c.vision else { return (0, 0) };
    let width = v.hidden_size as u128;
    let inter = v.intermediate_size as u128;
    let out = v.out_hidden_size as u128;
    // Each accepted image occupies one token per complete merge tile, including rectangles.
    let tile_pixels = (v.patch_size as u128 * v.spatial_merge_size as u128).pow(2);
    let patches_per_tile = (v.spatial_merge_size as u128).pow(2);
    let projection = v.projection_intermediate_size as u128;
    let io = (3 * width).max(inter).max(width * patches_per_tile).max(out).max(projection);
    // Glm5NextVisionScratch keeps one residual and reuses three independently aligned panels.
    let merged = ctx.min(MAX_IMAGE_PIXELS / tile_pixels);
    let patches = merged * patches_per_tile;
    let pixels = merged * tile_pixels * v.temporal_patch_size as u128 * v.in_channels as u128;
    let hidden = patches * width;
    let panel = pixels.max(3 * hidden).max(patches * inter).max(merged * out).max(merged * projection);
    (io, align(hidden * 4) + 3 * align(panel * 4))
}

fn moe(c: &Glm5NextConfig, rows: u128, inter: u128) -> u128 {
    let h = c.hidden_size as u128;
    let phase_limit = c.n_routed_experts.min(crate::request::MAX_THINK_MOE_TOP_K);
    let experts = c.num_experts_per_tok.max(phase_limit).max(1) as u128;
    // Glm5NextWorkspaceLayout caps route scratch, but keeps the index and weight arrays at full length.
    let tk = (rows * experts).min(4096 * 8);
    let decode = rows.min(16) * experts;
    let i = c.moe_intermediate_size.max(1) as u128;
    let partial = (2 * tk).max(8 * decode);
    // The task table has six buckets of 36,864 five-int records. Each deduplication record has 18 ints.
    let tables = spans(&[6 * 36_864 * 5 * 4, (6 + 2 * 512) * 4, 128 * 18 * 4, 4]);
    align(rows * c.n_routed_experts.max(1) as u128 * 4)
        + 2 * align(rows * experts * 4)
        + 3 * align(rows * inter * 4)
        + 2 * align(tk * h * 2)
        + 2 * align(partial * i)
        + align(tk * i * 2)
        + align(partial * h)
        + 3 * align(tk * 4)
        + tables
        + spans(&[rows * h * 4, rows * 2 * h * 4])
}

fn attention(c: &Glm5NextConfig, r: u128, ctx: u128) -> u128 {
    let heads = c.num_attention_heads as u128;
    let kv = c.kv_lora_rank as u128;
    let half = heads == 64 && kv == 512 && c.qk_head_dim % 16 == 0 && c.v_head_dim % 128 == 0;
    let latent = r.min(1024) * heads * kv * if half { 2 } else { 4 };
    let absorbed = if half { latent.max(32 * heads * kv * 4) } else { latent };
    let idx = c.index_head_dim as u128;
    let nh = c.index_n_heads as u128;
    let blocks = ctx.div_ceil(c.index_kpool as u128);
    let sel_stride = (c.index_topk as u128 + c.index_kpool as u128 - 1 + 3) & !3;
    const BATCH: u128 = 64;
    spans(&[
        r * c.q_lora_rank as u128 * 4,
        r * heads * c.qk_head_dim as u128 * 4,
        r * kv * 4,
        absorbed,
        latent,
        r * heads * c.v_head_dim as u128 * 4,
        r * nh * idx * 4,
        r * nh * 4,
        r * idx * 4,
        r * idx * 4,
        idx * 4,
        BATCH * blocks * 4,
        4096,
        sel_stride * 4,
        4,
        BATCH * sel_stride * 4,
        BATCH * 4,
        r * 4,
        r * nh * 4,
    ])
}

fn workspace(c: &Glm5NextConfig, ctx: u128, r: u128, logits: u128, exact: bool, vision_io: u128) -> u128 {
    let h = c.hidden_size as u128;
    let m = c.hc_mult as u128;
    let kw = c.kda_num_heads as u128 * c.kda_head_dim as u128;
    let rank = c.max_kda_rank as u128;
    let streams = if exact || m != 4 || !h.is_multiple_of(4) { r * 4 } else { (r * 2).max(logits.max(16) * 4) };
    let hidden = spans(&[
        r.max(128) * 4,
        logits.max(128) * 4,
        logits.max(128) * 4,
        r * m * m * 4,
        2 * r * (2 * m + m * m) * 4,
        r * 4,
        logits * h * 4,
        h * 4,
    ]) + 2 * align(streams * m * h)
        + 2 * align(r * m * 4)
        + 4 * align(r * h * 4);
    let recurrent = 2 * align(r * 3 * kw * 4)
        + 2 * align(r * rank * 4)
        + 4 * align(r * kw * 4)
        + align(r * c.kda_num_heads as u128 * 4);
    let inter = (c.intermediate_size as u128).max(c.n_shared_experts.max(1) as u128 * c.moe_intermediate_size as u128);
    let v = c.num_attention_heads as u128 * c.v_head_dim as u128;
    let q = c.num_attention_heads as u128 * c.qk_head_dim as u128;
    let index = c.index_n_heads as u128 * c.index_head_dim as u128;
    let io = (2 * h).max(3 * kw).max(q).max(v).max(index).max(inter).max(vision_io);
    let vocab = c.vocab_size as u128;
    let xh = r.min(384) * io;
    let strip =
        if r >= 512 { spans(&[(h * (3 * kw).max(v).max(inter) * 2).min(16 << 20), 4096 + 8192 * 32]) } else { 0 };
    let exl3 = spans(&[
        m * 4,
        logits * vocab * 4,
        xh * 2,
        xh.max(r * h.max(v)) * 2,
        xh.max(logits * vocab) * 4,
        (align(io.max(vocab)) / 128 + 2) * 4,
    ]) + strip;
    hidden + recurrent + attention(c, r, ctx) + moe(c, r, inter) + exl3
}

pub fn scratch(c: &Glm5NextConfig, ctx: i64, slots: i64, run: GlmRun) -> u64 {
    // Match Glm5NextLogitRows for solo verify and short prefill as well as packed slots.
    let logits = (4 * slots.clamp(1, 8) as u128).max(16);
    let grid = if run.prefill > 0 { run.prefill } else { 2048.min(ctx) };
    let rows = (grid.max(16) as u128).max(logits);
    let (io, vision) = vision(c, if run.vision { ctx as u128 } else { 0 });
    let undo = if run.mtp && c.num_nextn_predict_layers > 0 { rollback(c) * slots as u128 } else { 0 };
    let table = super::uma_fit::glm5next_head_bytes(c, run);
    let total = workspace(c, ctx as u128, rows, logits, run.exact, io) + undo + vision + table;
    u64::try_from(total).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::memory_fit::glm5next_layout_fits_uma;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn paged_glm_geometry_and_admission(
            ctx in 4096i64..=1_048_576, streams in 1i64..=16, prefill in 0i64..=4096,
            cache in 0i64..=131_072, reserve in 1024u64..=131_072, mtp: bool, vision: bool, exact: bool,
        ) {
            let cfg = Glm5NextConfig::flash_53(true);
            let run = GlmRun { prefill, mtp, vision, exact, ..Default::default() };
            // kv_pool_layout.h: 11 MLA layers, one draft layer sharing the target index.
            let page = 64 * (11 * (516 + 64) + 516);
            let pool = (ctx as u64).div_ceil(32_768).max(2) * 512 * page;
            let slots = streams as u64 * fixed_slot_bytes(&cfg) + (streams as u64 + 1) * page;
            prop_assert_eq!(pooled_kv_and_slots_bytes(&cfg, streams, ctx), slots + pool);
            let fit = |budget, n, c, opts| glm5next_layout_fits_uma(
                budget, 48 << 30, reserve << 20, &cfg, n, c, 0, 0, cache, opts,
            );
            let result = fit(u64::MAX, streams, ctx, run);
            if streams > 8 {
                prop_assert_eq!(result, Err(u64::MAX));
            } else {
                let retained = if cache == 0 { 512 << 20 } else { ((cache as u64) << 20).max(4 * 81_391_616) };
                let cache_bytes = retained + 81_391_616;
                let need = (48 << 30) + (reserve << 20) + cache_bytes + slots + pool + scratch(&cfg, ctx, streams, run);
                prop_assert_eq!(fit(need, streams, ctx, run), Ok(need));
                prop_assert_eq!(fit(need - 1, streams, ctx, run), Err(need));
                prop_assert!(fit(need, streams, ctx / 2, run).is_ok());
                prop_assert!(fit(need, streams.max(2) - 1, ctx, run).is_ok());
                let text = GlmRun { vision: false, ..run };
                let target = GlmRun { mtp: false, ..run };
                prop_assert!(fit(need, streams, ctx, text).is_ok());
                prop_assert!(fit(need, streams, ctx, target).is_ok());
            }
        }
    }

    #[test]
    fn exact_constructor_sizes_and_one_byte_boundaries() {
        let cfg = Glm5NextConfig::flash_53(false);
        let slot_bytes = 1_889_136_640;
        assert_eq!(slot(&cfg, 262_144), slot_bytes);
        for ctx in [1, 257, 65_537, 262_144, 524_288, 1_048_576] {
            let breakdown = crate::cli::memory_fit::glm5next_stream_bytes_with_widths(&cfg, ctx, true, 2, 1, 2);
            assert_eq!(slot(&cfg, ctx), breakdown);
        }
        assert_eq!(rollback(&cfg), 257_330_176);
        // With one token per block, the anchor and 15 drafts require exactly 16 rows.
        let mut single = cfg.clone();
        single.index_kpool = 1;
        assert_eq!(rollback(&single), 257_285_120);
        // The plugin allocates at least 16 logit rows, even for one slot and a short prefill.
        for prefill in [16, 128, 2048] {
            let run = GlmRun { prefill, exact: false, mtp: false, vision: false, head_screen: true };
            for slots in 1..4 {
                assert_eq!(scratch(&cfg, 262_144, slots, run), scratch(&cfg, 262_144, 4, run));
            }
        }
        for (prefill, exact, workspace) in [
            (2048, false, 3_184_981_760_u64),
            (4096, false, 4_921_775_872),
            (2048, true, 3_319_199_488),
            (4096, true, 5_190_211_328),
        ] {
            for mtp in [false, true] {
                let run = GlmRun { prefill, exact, mtp, vision: false, head_screen: true };
                let shared_q2 = if exact { 0 } else { 178_421_760 };
                let overhead = workspace + shared_q2 + if mtp { 4 * 257_330_176 } else { 0 };
                assert_eq!(scratch(&cfg, 262_144, 4, run), overhead);
                let rollback_only = GlmRun { head_screen: false, ..run };
                assert_eq!(scratch(&cfg, 262_144, 4, rollback_only), overhead - if mtp { 0 } else { shared_q2 });
                for short in [0, 2] {
                    let fit = |budget| {
                        glm5next_layout_fits_uma(budget, 141, 37, &cfg, 4 - short, 262_144, short, 65_537, 1, run)
                    };
                    let need = overhead
                        + pooled_kv_and_slots_bytes(&cfg, 4, 262_144)
                        + 5 * 81_391_616
                        + 178;
                    assert_eq!(fit(need - 1), Err(need));
                    assert_eq!(fit(need), Ok(need));
                }
            }
        }
        // Verify exact Phase 3C paged KV constants match engine/model/glm5next/kv_pool_layout.h.
        assert_eq!(fixed_slot_bytes(&cfg), 81_391_616);
        assert_eq!(page_payload_bytes(&cfg), 441_344);
        assert_eq!(segment_alloc_bytes(&cfg, KV_PAGES_PER_SEGMENT), 225_968_128);
        assert_eq!(
            pooled_kv_and_slots_bytes(&cfg, 8, 262_144),
            8 * 81_391_616 + 9 * 441_344 + 8 * 225_968_128
        );
    }

    #[test]
    fn vision_rounds_each_allocation_to_256_bytes() {
        let mut cfg = Glm5NextConfig::flash_53(true);
        let v = cfg.vision.as_mut().unwrap();
        v.num_heads = 1;
        v.hidden_size = 1028;
        v.intermediate_size = 4097;
        assert_eq!(vision(&cfg, 1).1, 16_640 + 3 * 65_792);
    }

    #[test]
    fn different_rank_and_vision_cost_use_the_selected_grid() {
        let mut cfg = Glm5NextConfig::flash_53(false);
        let run = GlmRun { prefill: 0, mtp: false, exact: false, vision: true, head_screen: true };
        let base = scratch(&cfg, 262_144, 4, run);
        cfg.max_kda_rank = 256;
        assert_eq!(scratch(&cfg, 262_144, 4, run) - base, 2 * 2048 * 128 * 4);
        let vision_cfg = Glm5NextConfig::flash_53(true);
        assert_eq!(scratch(&vision_cfg, 262_144, 4, run) - base, 1_139_294_208);
        for ctx in [0, 1, 64, 5349, 5350] {
            assert_eq!(vision(&vision_cfg, ctx).1, ctx.min(5349) * 13 * 4096 * 4);
        }
        assert_eq!(scratch(&vision_cfg, 262_144, 4, GlmRun { vision: false, ..run }), base);
        assert_eq!(scratch(&vision_cfg, 64, 2, run), scratch(&vision_cfg, 64, 2, GlmRun { prefill: 64, ..run }));
    }
}
