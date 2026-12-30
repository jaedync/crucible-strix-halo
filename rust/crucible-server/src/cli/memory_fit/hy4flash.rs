//! Byte accounting for engine/model/hy4flash/{arena_plan,kv_pool_layout}.h on a 64-bit host.
use super::align_up_256 as align;
use crate::cli::uma_fit::head_screen_total_bytes;

pub const HONKWARE: u64 = 81_909_880_304;
pub const XYLOLABS: u64 = 81_284_273_648;
pub const VISION: u64 = 422_755_464;
pub const EXL3_DRAFT: u64 = 506_159_694;
pub const BF16_DRAFT: u64 = 1_704_230_480;
pub const MAX_CTX: u64 = 1 << 20;
pub const MAX_SLOTS: u64 = 16;
pub const MAX_PREFILL: u64 = 4096;
pub const DEFAULT_PPS: u64 = 256;
pub const RESERVE_MIB: i64 = 6144;
const CACHE: u64 = 256 << 20;
const SOURCES: u64 = 12;
const PAGE: u64 = 64;
const SEGMENTS: u64 = 256;
pub const MAX_POOL_TOKENS: u64 = SEGMENTS * 1024 * PAGE;
const HIDDEN: u64 = 3072;
const VOCAB: u64 = 120_832;
const VERIFY: u64 = 8;
const DRAFT: u64 = VERIFY - 1;
const DFLY_LAYERS: u64 = 5;
const SWA: u64 = 30;
const GROUPS: u64 = 512;
const HEADS: u64 = 64;
const KV_ROW: u64 = 1152;
const TAILS: u64 = SOURCES * 3 * 128 * 4;
const ENGRAM_DIM: u64 = 16 * 96;

#[derive(Clone, Copy, Debug)]
pub struct Arena {
    pub slots: u64,
    pub context: u64,
    pub prefill: u64,
    pub pooled: u64,
    pub pps: u64,
    pub min_segments: u64,
    pub compact: bool,
    pub compact_index: bool,
    pub exact: bool,
    pub head_screen: bool,
    pub head_k: u64,
    pub text: u64,
    pub vision: u64,
    pub draft: u64,
    pub budget: u64,
    pub reserve: u64,
    pub cache: u64,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            slots: 1,
            context: MAX_CTX,
            prefill: MAX_PREFILL,
            pooled: 0,
            pps: DEFAULT_PPS,
            min_segments: 0,
            compact: false,
            compact_index: false,
            exact: false,
            head_screen: true,
            head_k: 6,
            text: HONKWARE,
            vision: VISION,
            draft: EXL3_DRAFT,
            budget: 128 << 30,
            reserve: (RESERVE_MIB as u64) << 20,
            cache: CACHE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub weights: u64,
    pub segments: u64,
    pub segment: u64,
    pub slab: u64,
    pub table: u64,
    pub slot: u64,
    pub rollback: u64,
    pub overflow: u64,
    pub page_staging: u64,
    pub resident: u64,
    pub workspace: u64,
    pub screen: u64,
    pub staging: u64,
    pub engram_gpu: u64,
    pub uma: u64,
}

// Match Cursor::Matrix, including the 4 KiB bank-conflict padding before alignment.
fn matrix(rows: u64, columns: u64, width: u64) -> u64 {
    let mut stride = columns * width;
    if (4096..4 << 20).contains(&stride) && stride.is_multiple_of(4096) {
        stride += 256;
    }
    align(rows * stride)
}

fn fp32(rows: u64, columns: u64) -> u64 {
    matrix(rows, columns, 4)
}

fn attention(rows: u64) -> u64 {
    let common = fp32(rows, HEADS * 256) * 3
        + fp32(rows, 1024)
        + fp32(rows, 576)
        + fp32(rows, HEADS * 512)
        + fp32(VERIFY * HEADS * 16, 514)
        + matrix(8 * 2048, 192 + 256, 2)
        + fp32(rows, 16 * 128)
        + fp32(rows + MAX_SLOTS * 3, 128)
        + fp32(rows, GROUPS);
    let state_words = 2048 + 2048 + 1024 + 3 * 64 + 8;
    let decode = fp32(VERIFY, MAX_CTX / 4) + fp32(VERIFY, state_words + 40 * (GROUPS - 1));
    let panel = rows.min(512);
    let index = fp32(panel, 16_384) + fp32(panel, 4 * (GROUPS - 1) + 4);
    common + decode.max(index)
}

fn moe(rows: u64) -> u64 {
    let routes = rows * 16;
    matrix(routes, 1536, 2)
        + fp32(rows, 512)
        + 2 * fp32(rows, 16)
        + fp32(routes + 512, 4)
        + 3 * fp32(routes, 1536)
        + fp32(rows, 1536)
        + fp32(rows, HIDDEN)
}

fn vision_workspace() -> u64 {
    matrix(3 * 2048, 2048, 2)
        + fp32(128 * 128, 1152)
        + fp32(3 * 128 * 128, 1152)
        + 2 * fp32(256, 4352)
        + fp32(256, 4 * 1152)
        + matrix(256, 4352, 2)
}

// Attention, MoE, dense, Engram, and draft MLP share the same scratch region.
fn workspace(rows: u64, slots: u64, draft: bool, vision: bool) -> u64 {
    let output = slots * VERIFY;
    let logits = fp32(output, VOCAB);
    let mut persistent = fp32(rows, HIDDEN * 4)
        + 2 * fp32(rows, HIDDEN)
        + fp32(rows, 4)
        + matrix(rows, HEADS * 256, 2)
        + fp32(rows, HEADS * 256).max(logits)
        + logits;
    if draft {
        persistent += fp32(output * DFLY_LAYERS, GROUPS) + fp32(slots * DRAFT, HIDDEN) + fp32(slots * DRAFT, 128);
    }
    let dense = 2 * fp32(rows, 13_824);
    let engram = fp32(rows, ENGRAM_DIM) + fp32(rows, HIDDEN * 4) + fp32(rows, HIDDEN);
    let mlp = if draft { fp32(2 * slots * DRAFT, 9216) } else { 0 };
    let mut total = persistent + attention(rows).max(moe(rows)).max(dense).max(engram).max(mlp);
    if vision {
        // Embeddings survive image encoding and all chunks of the text prompt.
        total = total.max(vision_workspace()) + fp32(64 * 65, HIDDEN);
    }
    if draft {
        total += fp32(slots, HIDDEN);
    }
    total + matrix(slots, 1, 16) // Hy4RotaryState
}

pub fn slot_bytes(draft: bool) -> u64 {
    let fixed = SWA * 512 * KV_ROW + TAILS + align((MAX_CTX / PAGE + 1) * 4);
    if draft {
        fixed + align(DFLY_LAYERS * 2048 * 4) + align(DFLY_LAYERS * DRAFT * KV_ROW)
    } else {
        fixed
    }
}

/// Hy4TurnCheckpointBytes (arena_plan.h): the SWA ring, group tails, Engram history and rotary state.
/// A draft adds its last index and hidden vector.
fn turn_checkpoint_bytes(draft: bool) -> u64 {
    let fixed = SWA * 512 * KV_ROW + TAILS + 8 + 16;
    if draft { fixed + DFLY_LAYERS * 2048 * 4 + HIDDEN * 4 } else { fixed }
}

impl Arena {
    // The host conversation cache is independent of the bounded Engram row cache.
    pub fn layout(self, slots: i64, ctx: i64, reserve_mib: i64, cache_mib: i64, budget: u64) -> Self {
        let mib = |n: i64| u64::try_from(n).unwrap_or(0).saturating_mul(1 << 20);
        let cache = super::checkpoint_peak(mib(cache_mib), turn_checkpoint_bytes(self.draft != 0));
        let reserve = mib(reserve_mib).saturating_add(cache);
        Self {
            slots: u64::try_from(slots).unwrap_or(0),
            context: u64::try_from(ctx).unwrap_or(0),
            reserve,
            budget,
            ..self
        }
    }

    fn segments(self) -> Result<u64, &'static str> {
        if !(1..=MAX_SLOTS).contains(&self.slots)
            || !(1..=MAX_CTX).contains(&self.context)
            || !(1..=MAX_PREFILL).contains(&self.prefill)
            || self.pooled > MAX_POOL_TOKENS
        {
            return Err("invalid slot, context or pass size");
        }
        if !self.pps.is_power_of_two() || self.pps > 1024 {
            return Err("invalid KV segment size");
        }
        if self.text == 0 || !(3..=8).contains(&self.head_k) || self.cache > CACHE {
            return Err("invalid weight or cache configuration");
        }
        // PlanArena charges one shared context. A larger floor raises that charge. An explicit
        // pool is a separate ceiling, so it can exceed the context but not be below the floor.
        let segments = if self.pooled == 0 {
            self.context.div_ceil(PAGE * self.pps).max(self.min_segments)
        } else {
            self.pooled.div_ceil(PAGE * self.pps)
        };
        if self.min_segments > segments {
            return Err("--kv-min-segments exceeds the resident KV pool");
        }
        if segments > SEGMENTS {
            return Err("KV pool exceeds 256 addressable segments. Reduce the pool or increase --kv-pages-per-segment.");
        }
        Ok(segments)
    }

    pub fn plan(self) -> Result<Plan, &'static str> {
        let segments = self.segments()?;
        let kv = PAGE * if !self.exact && self.compact { 656 } else { KV_ROW };
        let index = (PAGE / 4) * if !self.exact && self.compact_index { 132 } else { 512 };
        let alloc = |pages| SOURCES * (align(pages * kv) + align(pages * index));
        let segment = alloc(self.pps);
        let slab = segments * segment;
        let table = 2 * SOURCES * (SEGMENTS + 1) * 8;
        let overflow = alloc(self.slots);
        let page_staging = SOURCES * (kv + index);
        let draft = self.draft != 0;
        let slot = slot_bytes(draft);
        let rollback = if draft { align(SWA * VERIFY * KV_ROW + (VERIFY + 1) * TAILS) } else { 0 };
        let rows = self.prefill.max(self.slots * VERIFY);
        let workspace = workspace(rows, self.slots, draft, self.vision != 0);
        let staging = 4 * rows * ENGRAM_DIM * 4;
        let screen = if self.head_screen && !self.exact && self.head_k == 6 {
            head_screen_total_bytes(HIDDEN, VOCAB)
        } else {
            0
        };
        let sum =
            |parts: &[u64]| parts.iter().copied().try_fold(0u64, u64::checked_add).ok_or("UMA byte count overflow");
        let weights = sum(&[self.text, self.vision, self.draft])?;
        let resident = sum(&[slab, table, overflow, page_staging, self.slots * (slot + rollback), weights])?;
        let uma = sum(&[self.cache, staging, screen, workspace, resident, self.reserve])?;
        if uma > self.budget {
            return Err("UMA budget exceeded: reduce the context or the resident KV pool");
        }
        Ok(Plan {
            weights,
            segments,
            segment,
            slab,
            table,
            slot,
            rollback,
            overflow,
            page_staging,
            resident,
            workspace,
            screen,
            staging,
            engram_gpu: 0,
            uma,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cru_m6_hy4flash_layout_does_not_wrap_negative_mib_or_dims() {
        let base = Arena::default();
        assert!(base.layout(1, 1 << 20, -1, 0, 128 << 30).plan().is_ok());
        assert!(base.layout(1, 1 << 20, RESERVE_MIB, -1, 128 << 30).plan().is_ok());
        let neg = base.layout(-1, -1, RESERVE_MIB, 0, 128 << 30);
        assert_eq!((neg.slots, neg.context), (0, 0));
        assert_eq!(neg.plan(), Err("invalid slot, context or pass size"));
    }
}
