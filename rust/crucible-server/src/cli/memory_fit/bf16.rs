//! Full attention shares one target pool. Sliding attention, convolution and draft rows stay private.

use super::super::formats::{Inkling2Config, MuseGlimmerConfig};

const PAGE_ROWS: u64 = 64;
const DEVICE_POINTER_BYTES: u64 = 8;
const DEFAULT_SEGMENTS: u64 = 2;
const MAX_SEGMENTS: u64 = 256;
pub(in crate::cli) const MAX_BF16_LANES: i64 = 8;
const INKLING_PAGES: u64 = 128;
const MUSE_PAGES: u64 = 256;

#[derive(Clone, Copy, Default)]
pub(in crate::cli) struct Bf16Layout {
    pub full: (i64, i64),
    pub short: (i64, i64),
    pub min_segments: u64,
    pub serial: bool,
}

pub(super) struct State {
    pub private: u64,
    pub full_row: u64,
}

impl State {
    pub const INVALID: Self = Self { private: u64::MAX, full_row: u64::MAX };
    pub const EMPTY: Self = Self { private: 0, full_row: 0 };

    pub fn contiguous(&self, ctx: i64) -> u64 {
        self.private.saturating_add(self.full_row.saturating_mul(ctx.max(0) as u64))
    }

    pub fn lane(&self, ctx: i64) -> u64 {
        // Each lane owns a speculative overflow page and its last page-table entry.
        let pointers = (ctx as u64).div_ceil(PAGE_ROWS) + 1;
        self.private
            .saturating_add(self.full_row.saturating_mul(PAGE_ROWS))
            .saturating_add(pointers * DEVICE_POINTER_BYTES)
    }
}

impl Bf16Layout {
    pub fn inkling(self, cfg: &Inkling2Config, mtp: bool) -> u64 {
        self.bytes(INKLING_PAGES, cfg.max_position_embeddings, |ctx| super::inkling_device_state(cfg, ctx, mtp))
    }

    pub fn muse(self, cfg: &MuseGlimmerConfig) -> u64 {
        self.bytes(MUSE_PAGES, cfg.max_position_embeddings, |ctx| super::muse_state(cfg, ctx))
    }

    fn bytes(self, pages: u64, max_ctx: i64, state: impl Fn(i64) -> State) -> u64 {
        let (count, ctx) = self.full;
        let (short, short_ctx) = self.short;
        if count <= 0 || !(1..=max_ctx).contains(&ctx) || short < 0 || (short > 0 && !(1..ctx).contains(&short_ctx)) {
            return u64::MAX;
        }
        let width = if self.serial { 1 } else { MAX_BF16_LANES };
        if count.saturating_add(short) > width {
            return u64::MAX;
        }
        let full = state(ctx);
        if self.serial {
            return full.contiguous(ctx);
        }
        let rows = pages * PAGE_ROWS;
        let floor = if self.min_segments == 0 { DEFAULT_SEGMENTS } else { self.min_segments };
        let segments = (ctx as u64).div_ceil(rows).max(floor);
        if segments > MAX_SEGMENTS || full.full_row == 0 {
            return u64::MAX;
        }
        let pool = (segments * rows).saturating_mul(full.full_row);
        let mut total = pool.saturating_add((count as u64).saturating_mul(full.lane(ctx)));
        if short > 0 {
            total = total.saturating_add((short as u64).saturating_mul(state(short_ctx).lane(short_ctx)));
        }
        total
    }
}
