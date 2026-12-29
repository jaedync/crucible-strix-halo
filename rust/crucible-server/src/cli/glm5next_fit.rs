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

// Saturating 256-byte alignment so extreme dimensions never panic in release mode or wrap.
fn align(n: u128) -> u128 {
    if n > u128::MAX - 255 {
        u128::MAX
    } else {
        (n + 255) & !255
    }
}

fn spans(bytes: &[u128]) -> u128 {
    bytes.iter().copied().fold(0u128, |acc, n| acc.saturating_add(align(n)))
}

fn pos_u128(n: i64) -> Option<u128> {
    u128::try_from(n).ok().filter(|&v| v > 0)
}

fn nonneg_u128(n: i64) -> Option<u128> {
    u128::try_from(n).ok()
}

fn kda(c: &Glm5NextConfig, state_width: u128) -> u128 {
    let (Some(heads), Some(dim), Some(layers), Some(kernel)) = (
        pos_u128(c.kda_num_heads),
        pos_u128(c.kda_head_dim),
        nonneg_u128(c.num_kda_layers),
        pos_u128(c.kda_short_conv_kernel),
    ) else {
        return u128::MAX;
    };
    let width = heads.saturating_mul(dim);
    let state = width.saturating_mul(state_width).saturating_mul(dim);
    let conv = width.saturating_mul(3).saturating_mul(kernel - 1).saturating_mul(4);
    layers.saturating_mul(spans(&[state, conv]))
}

pub fn slot_with_widths(c: &Glm5NextConfig, ctx: i64, draft_kv: bool, state: u64, kv: u64, index: u64) -> u64 {
    if ctx <= 0 || !matches!(state, 2 | 4) || !matches!(kv, 1 | 2 | 4) || !matches!(index, 1 | 2 | 4) {
        return 0;
    }
    let (Some(pool), Some(d), Some(mla), Some(draft_layers), Some(kv_rank), Some(hidden)) = (
        pos_u128(c.index_kpool),
        pos_u128(c.index_head_dim),
        nonneg_u128(c.num_mla_layers),
        nonneg_u128(c.num_nextn_predict_layers),
        pos_u128(c.kv_lora_rank),
        pos_u128(c.hidden_size),
    ) else {
        return u64::MAX;
    };
    let n = ctx as u128;
    let draft = if draft_kv { draft_layers } else { 0 };
    let indices = if c.index_share_for_mtp_iteration && mla > 0 { mla } else { mla.saturating_add(draft) };
    let rows = |count: u128, dim: u128, width: u64| {
        let base = align(count.saturating_mul(dim).saturating_mul(width as u128));
        let scale = if width == 1 { align(count.saturating_mul(4)) } else { 0 };
        base.saturating_add(scale)
    };
    let mla_bytes = mla.saturating_add(draft).saturating_mul(rows(n, kv_rank, kv));
    let tail_bytes = 2u128.saturating_mul(align(pool.saturating_mul(d).saturating_mul(4)));
    let idx_bytes = indices.saturating_mul(rows(n.div_ceil(pool), d, index).saturating_add(tail_bytes));
    let bytes = kda(c, state as u128)
        .saturating_add(mla_bytes)
        .saturating_add(idx_bytes)
        .saturating_add(align(hidden.saturating_mul(4)));
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

pub const KV_PAGE_TOKENS: u64 = 64;
pub const KV_PAGES_PER_SEGMENT: u64 = 512;
pub const KV_MIN_SEGMENTS: u64 = 2;

/// O(1) fixed per-slot device state (KDA BF16 recurrent state + conv + MLA/MTP rolling tails + last_hidden).
/// Mirrors `engine/model/glm5next/kv_pool_layout.h::ComputeGlm5NextPagedKvGeometry().fixed_slot_bytes` byte-for-byte.
pub fn fixed_slot_bytes(c: &Glm5NextConfig) -> u64 {
    let (Some(pool), Some(d), Some(mla), Some(draft), Some(hidden)) = (
        pos_u128(c.index_kpool),
        pos_u128(c.index_head_dim),
        nonneg_u128(c.num_mla_layers),
        nonneg_u128(c.num_nextn_predict_layers),
        pos_u128(c.hidden_size),
    ) else {
        return u64::MAX;
    };
    let indices = if c.index_share_for_mtp_iteration && mla > 0 { mla } else { mla.saturating_add(draft) };
    let tails = indices.saturating_mul(2u128.saturating_mul(align(pool.saturating_mul(d).saturating_mul(4))));
    let bytes = kda(c, 2).saturating_add(tails).saturating_add(align(hidden.saturating_mul(4)));
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

/// Exact payload bytes of one 64-token unified paged KV page across all MLA and MTP layers.
/// Mirrors `engine/model/glm5next/kv_pool_layout.h::ComputeGlm5NextPagedKvGeometry().page_payload_bytes` byte-for-byte.
pub fn page_payload_bytes(c: &Glm5NextConfig) -> u64 {
    let (Some(pool), Some(kv), Some(d), Some(mla), Some(draft)) = (
        pos_u128(c.index_kpool),
        pos_u128(c.kv_lora_rank),
        pos_u128(c.index_head_dim),
        nonneg_u128(c.num_mla_layers),
        nonneg_u128(c.num_nextn_predict_layers),
    ) else {
        return u64::MAX;
    };
    let pt = KV_PAGE_TOKENS as u128;
    let kp_blks = pt.div_ceil(pool);
    let kp_bytes = kp_blks.saturating_mul(d).saturating_mul(2);
    let pt_kv = pt.saturating_mul(kv).saturating_add(pt.saturating_mul(4));
    let mla_b = mla.saturating_mul(pt_kv.saturating_add(kp_bytes));
    let mtp_kp = if c.index_share_for_mtp_iteration && mla > 0 { 0 } else { kp_bytes };
    let mtp_b = draft.saturating_mul(pt_kv.saturating_add(mtp_kp));
    u64::try_from(mla_b.saturating_add(mtp_b)).unwrap_or(u64::MAX)
}

/// Exact 256-byte-aligned allocation bytes for one dynamic GPU KV segment of `pages_per_segment` pages.
/// Mirrors `engine/model/glm5next/kv_pool_layout.h::Glm5NextPagedKvGeometry::SegmentAllocBytes` byte-for-byte.
pub fn segment_alloc_bytes(c: &Glm5NextConfig, pages_per_segment: u64) -> u64 {
    let (Some(pool), Some(kv), Some(d), Some(mla), Some(draft)) = (
        pos_u128(c.index_kpool),
        pos_u128(c.kv_lora_rank),
        pos_u128(c.index_head_dim),
        nonneg_u128(c.num_mla_layers),
        nonneg_u128(c.num_nextn_predict_layers),
    ) else {
        return u64::MAX;
    };
    let pps = pages_per_segment as u128;
    let pt = KV_PAGE_TOKENS as u128;
    let kp_blks = pt.div_ceil(pool);
    let seg_kv = align(pps.saturating_mul(pt).saturating_mul(kv));
    let seg_scale = align(pps.saturating_mul(pt).saturating_mul(4));
    let seg_kp = align(pps.saturating_mul(kp_blks).saturating_mul(d).saturating_mul(2));
    let mla_b = mla.saturating_mul(seg_kv.saturating_add(seg_scale).saturating_add(seg_kp));
    let mtp_kp = if c.index_share_for_mtp_iteration && mla > 0 { 0 } else { seg_kp };
    let mtp_b = draft.saturating_mul(seg_kv.saturating_add(seg_scale).saturating_add(mtp_kp));
    u64::try_from(mla_b.saturating_add(mtp_b)).unwrap_or(u64::MAX)
}

/// Unified dynamic paged KV pool admission footprint: O(1) fixed per-slot state across `streams`,
/// per-slot speculative overflow pages plus one staging page, and the minimum pooled segment floor
/// required so at least one full `full_ctx` sequence fits.
pub fn pooled_kv_and_slots_bytes(c: &Glm5NextConfig, streams: i64, full_ctx: i64) -> u64 {
    if streams <= 0 || full_ctx <= 0 {
        return 0;
    }
    let s = streams as u128;
    let fixed = s.saturating_mul(fixed_slot_bytes(c) as u128);
    let overflow_and_stage = s.saturating_add(1).saturating_mul(page_payload_bytes(c) as u128);
    let min_pages = (full_ctx as u64).div_ceil(KV_PAGE_TOKENS);
    let min_segs = min_pages.div_ceil(KV_PAGES_PER_SEGMENT).max(KV_MIN_SEGMENTS) as u128;
    let pool_floor = min_segs.saturating_mul(segment_alloc_bytes(c, KV_PAGES_PER_SEGMENT) as u128);
    u64::try_from(fixed.saturating_add(overflow_and_stage).saturating_add(pool_floor)).unwrap_or(u64::MAX)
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
    let (Some(pool), Some(d), Some(mla_layers), Some(heads), Some(kda_dim), Some(kda_layers), Some(hidden)) = (
        pos_u128(c.index_kpool),
        pos_u128(c.index_head_dim),
        nonneg_u128(c.num_mla_layers),
        pos_u128(c.kda_num_heads),
        pos_u128(c.kda_head_dim),
        nonneg_u128(c.num_kda_layers),
        pos_u128(c.hidden_size),
    ) else {
        return u128::MAX;
    };
    let index = 2u128
        .saturating_mul(align(pool.saturating_mul(d).saturating_mul(4)))
        .saturating_add(1u128.saturating_add(DRAFTS.div_ceil(pool)).saturating_mul(align(d.saturating_mul(2))));
    let mla = mla_layers.saturating_mul(index);
    let extra = if c.index_share_for_mtp_iteration && mla_layers > 0 { 0 } else { index };
    // Glm5NextRollbackLayout saves two KDA snapshots and replays the remaining steps from QKV, vectors and beta.
    let width = heads.saturating_mul(kda_dim);
    let step = align(3u128.saturating_mul(width).saturating_mul(4))
        .saturating_add(3u128.saturating_mul(align(width.saturating_mul(4))))
        .saturating_add(align(heads.saturating_mul(4)));
    let replay = (DRAFTS - 1).saturating_mul(kda_layers).saturating_mul(step);
    2u128
        .saturating_mul(kda(c, 2))
        .saturating_add(replay)
        .saturating_add((DRAFTS + 1).saturating_mul(mla))
        .saturating_add(extra)
        .saturating_add(align(hidden.saturating_mul(4)))
}

fn vision(c: &Glm5NextConfig, ctx: u128) -> (u128, u128) {
    const MAX_IMAGE_PIXELS: u128 = 4_194_304; // kGlm5NextMaxImagePixels in arena_plan.h
    let Some(v) = &c.vision else { return (0, 0) };
    let (Some(width), Some(inter), Some(out), Some(patch), Some(merge), Some(projection), Some(temporal), Some(ch)) = (
        pos_u128(v.hidden_size),
        pos_u128(v.intermediate_size),
        pos_u128(v.out_hidden_size),
        pos_u128(v.patch_size),
        pos_u128(v.spatial_merge_size),
        pos_u128(v.projection_intermediate_size),
        pos_u128(v.temporal_patch_size),
        pos_u128(v.in_channels),
    ) else {
        return (u128::MAX, u128::MAX);
    };
    // Each accepted image occupies one token per complete merge tile, including rectangles.
    let tile_side = patch.saturating_mul(merge);
    let tile_pixels = tile_side.saturating_mul(tile_side);
    let patches_per_tile = merge.saturating_mul(merge);
    let io = 3u128
        .saturating_mul(width)
        .max(inter)
        .max(width.saturating_mul(patches_per_tile))
        .max(out)
        .max(projection);
    // Glm5NextVisionScratch keeps one residual and reuses three independently aligned panels.
    let merged = ctx.min(MAX_IMAGE_PIXELS / tile_pixels);
    let patches = merged.saturating_mul(patches_per_tile);
    let pixels = merged.saturating_mul(tile_pixels).saturating_mul(temporal).saturating_mul(ch);
    let hidden = patches.saturating_mul(width);
    let panel = pixels
        .max(3u128.saturating_mul(hidden))
        .max(patches.saturating_mul(inter))
        .max(merged.saturating_mul(out))
        .max(merged.saturating_mul(projection));
    (io, align(hidden.saturating_mul(4)).saturating_add(3u128.saturating_mul(align(panel.saturating_mul(4)))))
}

fn moe(c: &Glm5NextConfig, rows: u128, inter: u128) -> u128 {
    let Some(h) = pos_u128(c.hidden_size) else { return u128::MAX };
    let phase_limit = c.n_routed_experts.min(crate::request::MAX_THINK_MOE_TOP_K);
    let experts = c.num_experts_per_tok.max(phase_limit).max(1) as u128;
    // Glm5NextWorkspaceLayout caps route scratch, but keeps the index and weight arrays at full length.
    let tk = rows.saturating_mul(experts).min(4096 * 8);
    let decode = rows.min(16).saturating_mul(experts);
    let i = c.moe_intermediate_size.max(1) as u128;
    let partial = 2u128.saturating_mul(tk).max(8u128.saturating_mul(decode));
    // The task table has six buckets of 36,864 five-int records. Each deduplication record has 18 ints.
    let tables = spans(&[6 * 36_864 * 5 * 4, (6 + 2 * 512) * 4, 128 * 18 * 4, 4]);
    let routed = c.n_routed_experts.max(1) as u128;
    align(rows.saturating_mul(routed).saturating_mul(4))
        .saturating_add(2u128.saturating_mul(align(rows.saturating_mul(experts).saturating_mul(4))))
        .saturating_add(3u128.saturating_mul(align(rows.saturating_mul(inter).saturating_mul(4))))
        .saturating_add(2u128.saturating_mul(align(tk.saturating_mul(h).saturating_mul(2))))
        .saturating_add(2u128.saturating_mul(align(partial.saturating_mul(i))))
        .saturating_add(align(tk.saturating_mul(i).saturating_mul(2)))
        .saturating_add(align(partial.saturating_mul(h)))
        .saturating_add(3u128.saturating_mul(align(tk.saturating_mul(4))))
        .saturating_add(tables)
        .saturating_add(spans(&[rows.saturating_mul(h).saturating_mul(4), rows.saturating_mul(2).saturating_mul(h).saturating_mul(4)]))
}

fn attention(c: &Glm5NextConfig, r: u128, ctx: u128) -> u128 {
    let (Some(heads), Some(kv), Some(q_lora), Some(qk_dim), Some(v_dim), Some(idx), Some(nh), Some(kpool), Some(topk)) = (
        pos_u128(c.num_attention_heads),
        pos_u128(c.kv_lora_rank),
        pos_u128(c.q_lora_rank),
        pos_u128(c.qk_head_dim),
        pos_u128(c.v_head_dim),
        pos_u128(c.index_head_dim),
        pos_u128(c.index_n_heads),
        pos_u128(c.index_kpool),
        pos_u128(c.index_topk),
    ) else {
        return u128::MAX;
    };
    let half = heads == 64 && kv == 512 && c.qk_head_dim % 16 == 0 && c.v_head_dim % 128 == 0;
    let latent = r.min(1024).saturating_mul(heads).saturating_mul(kv).saturating_mul(if half { 2 } else { 4 });
    let absorbed = if half { latent.max(32u128.saturating_mul(heads).saturating_mul(kv).saturating_mul(4)) } else { latent };
    let blocks = ctx.div_ceil(kpool);
    let sel_stride = topk.saturating_add(kpool - 1).saturating_add(3) & !3;
    const BATCH: u128 = 64;
    spans(&[
        r.saturating_mul(q_lora).saturating_mul(4),
        r.saturating_mul(heads).saturating_mul(qk_dim).saturating_mul(4),
        r.saturating_mul(kv).saturating_mul(4),
        absorbed,
        latent,
        r.saturating_mul(heads).saturating_mul(v_dim).saturating_mul(4),
        r.saturating_mul(nh).saturating_mul(idx).saturating_mul(4),
        r.saturating_mul(nh).saturating_mul(4),
        r.saturating_mul(idx).saturating_mul(4),
        r.saturating_mul(idx).saturating_mul(4),
        idx.saturating_mul(4),
        BATCH.saturating_mul(blocks).saturating_mul(4),
        4096,
        sel_stride.saturating_mul(4),
        4,
        BATCH.saturating_mul(sel_stride).saturating_mul(4),
        BATCH * 4,
        r.saturating_mul(4),
        r.saturating_mul(nh).saturating_mul(4),
    ])
}

fn workspace(c: &Glm5NextConfig, ctx: u128, r: u128, logits: u128, exact: bool, vision_io: u128) -> u128 {
    let (Some(h), Some(m), Some(kda_heads), Some(kda_dim), Some(rank), Some(inter_base), Some(attn_heads), Some(v_dim), Some(qk_dim), Some(idx_heads), Some(idx_dim), Some(vocab)) = (
        pos_u128(c.hidden_size),
        pos_u128(c.hc_mult),
        pos_u128(c.kda_num_heads),
        pos_u128(c.kda_head_dim),
        pos_u128(c.max_kda_rank),
        pos_u128(c.intermediate_size),
        pos_u128(c.num_attention_heads),
        pos_u128(c.v_head_dim),
        pos_u128(c.qk_head_dim),
        pos_u128(c.index_n_heads),
        pos_u128(c.index_head_dim),
        pos_u128(c.vocab_size),
    ) else {
        return u128::MAX;
    };
    let kw = kda_heads.saturating_mul(kda_dim);
    let streams = if exact || m != 4 || !h.is_multiple_of(4) {
        r.saturating_mul(4)
    } else {
        r.saturating_mul(2).max(logits.max(16).saturating_mul(4))
    };
    let m2 = m.saturating_mul(m);
    let hidden = spans(&[
        r.max(128).saturating_mul(4),
        logits.max(128).saturating_mul(4),
        logits.max(128).saturating_mul(4),
        r.saturating_mul(m2).saturating_mul(4),
        2u128.saturating_mul(r).saturating_mul(2u128.saturating_mul(m).saturating_add(m2)).saturating_mul(4),
        r.saturating_mul(4),
        logits.saturating_mul(h).saturating_mul(4),
        h.saturating_mul(4),
    ])
    .saturating_add(2u128.saturating_mul(align(streams.saturating_mul(m).saturating_mul(h))))
    .saturating_add(2u128.saturating_mul(align(r.saturating_mul(m).saturating_mul(4))))
    .saturating_add(4u128.saturating_mul(align(r.saturating_mul(h).saturating_mul(4))));
    let recurrent = 2u128
        .saturating_mul(align(r.saturating_mul(3).saturating_mul(kw).saturating_mul(4)))
        .saturating_add(2u128.saturating_mul(align(r.saturating_mul(rank).saturating_mul(4))))
        .saturating_add(4u128.saturating_mul(align(r.saturating_mul(kw).saturating_mul(4))))
        .saturating_add(align(r.saturating_mul(kda_heads).saturating_mul(4)));
    let shared_inter = (c.n_shared_experts.max(1) as u128).saturating_mul(c.moe_intermediate_size.max(0) as u128);
    let inter = inter_base.max(shared_inter);
    let v = attn_heads.saturating_mul(v_dim);
    let q = attn_heads.saturating_mul(qk_dim);
    let index = idx_heads.saturating_mul(idx_dim);
    let io = 2u128.saturating_mul(h).max(3u128.saturating_mul(kw)).max(q).max(v).max(index).max(inter).max(vision_io);
    let xh = r.min(384).saturating_mul(io);
    let strip = if r >= 512 {
        spans(&[h.saturating_mul(3u128.saturating_mul(kw).max(v).max(inter)).saturating_mul(2).min(16 << 20), 4096 + 8192 * 32])
    } else {
        0
    };
    let exl3 = spans(&[
        m.saturating_mul(4),
        logits.saturating_mul(vocab).saturating_mul(4),
        xh.saturating_mul(2),
        xh.max(r.saturating_mul(h.max(v))).saturating_mul(2),
        xh.max(logits.saturating_mul(vocab)).saturating_mul(4),
        (align(io.max(vocab)) / 128).saturating_add(2).saturating_mul(4),
    ])
    .saturating_add(strip);
    hidden
        .saturating_add(recurrent)
        .saturating_add(attention(c, r, ctx))
        .saturating_add(moe(c, r, inter))
        .saturating_add(exl3)
}

pub fn scratch(c: &Glm5NextConfig, ctx: i64, slots: i64, run: GlmRun) -> u64 {
    if ctx < 0 || slots < 0 {
        return u64::MAX;
    }
    // Match Glm5NextLogitRows for solo verify and short prefill as well as packed slots.
    let logits = (4 * slots.clamp(1, 8) as u128).max(16);
    let grid = if run.prefill > 0 { run.prefill } else { 2048.min(ctx) };
    let rows = (grid.max(16) as u128).max(logits);
    let (io, vision) = vision(c, if run.vision { ctx as u128 } else { 0 });
    let undo = if run.mtp && c.num_nextn_predict_layers > 0 {
        rollback(c).saturating_mul(slots as u128)
    } else {
        0
    };
    let table = super::uma_fit::glm5next_head_bytes(c, run);
    let total = workspace(c, ctx as u128, rows, logits, run.exact, io)
        .saturating_add(undo)
        .saturating_add(vision)
        .saturating_add(table);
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

    #[test]
    fn cru_h4_extreme_glm5next_dimensions_fail_closed_without_panic_or_wrap() {
        // 1. Exact release-mode u128::next_multiple_of panic repro: width * 3 * 1 * 4 == u128::MAX - 3.
        let mut panic_cfg = Glm5NextConfig::flash_53(false);
        panic_cfg.kda_num_heads = 3_074_457_345_618_258_603;
        panic_cfg.kda_head_dim = 9_223_372_036_854_775_807;
        panic_cfg.kda_short_conv_kernel = 2;
        assert!(kda(&panic_cfg, 2) >= u64::MAX as u128);
        assert_eq!(fixed_slot_bytes(&panic_cfg), u64::MAX);
        assert_eq!(slot(&panic_cfg, 262_144), u64::MAX);
        assert_eq!(
            glm5next_layout_fits_uma(128 << 30, 0, 0, &panic_cfg, 1, 262_144, 0, 0, 0, true),
            Err(u64::MAX)
        );

        // 2. Exact release-mode KDA wrap-to-zero repro: width * 2 * head_dim wraps to 0 mod 2^128.
        let mut wrap_cfg = Glm5NextConfig::flash_53(false);
        wrap_cfg.kda_num_heads = 4_611_686_018_427_387_904;
        wrap_cfg.kda_head_dim = 4_611_686_018_427_387_904;
        wrap_cfg.kda_short_conv_kernel = 1;
        assert!(kda(&wrap_cfg, 2) >= u64::MAX as u128);
        assert_eq!(fixed_slot_bytes(&wrap_cfg), u64::MAX);
        assert_eq!(slot(&wrap_cfg, 262_144), u64::MAX);
        assert_eq!(
            glm5next_layout_fits_uma(128 << 30, 0, 0, &wrap_cfg, 1, 262_144, 0, 0, 0, true),
            Err(u64::MAX)
        );

        // 3. Extreme vision dimensions must saturate rather than panic or wrap.
        let mut vis_cfg = Glm5NextConfig::flash_53(true);
        let v = vis_cfg.vision.as_mut().unwrap();
        v.patch_size = 1;
        v.spatial_merge_size = 1;
        v.hidden_size = i64::MAX;
        v.intermediate_size = i64::MAX;
        v.temporal_patch_size = i64::MAX;
        v.in_channels = i64::MAX;
        assert!(vision(&vis_cfg, 4096).1 >= u64::MAX as u128);
        assert_eq!(scratch(&vis_cfg, 4096, 1, GlmRun { vision: true, ..Default::default() }), u64::MAX);
        assert_eq!(
            glm5next_layout_fits_uma(
                128 << 30,
                0,
                0,
                &vis_cfg,
                1,
                4096,
                0,
                0,
                0,
                GlmRun { vision: true, ..Default::default() }
            ),
            Err(u64::MAX)
        );

        // 4. Negative or zero divisor dimensions fail closed without panicking.
        let mut bad_cfg = Glm5NextConfig::flash_53(true);
        bad_cfg.index_kpool = 0;
        bad_cfg.kda_num_heads = -1;
        bad_cfg.kda_short_conv_kernel = 0;
        bad_cfg.vision.as_mut().unwrap().patch_size = 0;
        assert_eq!(fixed_slot_bytes(&bad_cfg), u64::MAX);
        assert_eq!(slot(&bad_cfg, 262_144), u64::MAX);
        assert_eq!(
            glm5next_layout_fits_uma(128 << 30, 0, 0, &bad_cfg, 1, 262_144, 0, 0, 0, true),
            Err(u64::MAX)
        );
    }
}
