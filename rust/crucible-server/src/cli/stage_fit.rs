//! Extra scratch for a Qwen4 MoE or Flash-Next routing override. The reserve covers native K.
use std::env;

const PACKED: u64 = 32;
const JOB_ROWS: u64 = 8;

#[derive(Default)]
struct Stage<'a> {
    qwen4: bool,
    launch: Option<&'a str>,
    unfused: bool,
    exact_split: bool,
    legacy: bool,
    native_fp8: bool,
    mtp_fp8: bool,
}

pub(super) fn extra_bytes(qwen4: bool, prefill: Option<i64>, top_k: i64, native_fp8: bool, mtp_fp8: bool) -> u64 {
    Stage {
        qwen4,
        launch: env::var("CRUCIBLE_PF_LAUNCH_ROWS").ok().as_deref(),
        unfused: env::var_os("CRUCIBLE_PF_TILES").is_some(),
        exact_split: env::var("CRUCIBLE_EXACT").as_deref() != Ok("1")
            && env::var("CRUCIBLE_PF_EXACT_SPLIT").as_deref() == Ok("1"),
        legacy: matches!(env::var("CRUCIBLE_MOE_B128").as_deref(), Ok("0" | "1" | "2")),
        native_fp8: qwen4 && native_fp8,
        mtp_fp8: qwen4 && mtp_fp8,
    }
    .extra(prefill, top_k)
}

impl Stage<'_> {
    // model/flashnext/prefill_launch.h: only the 4096-row grid merges by default.
    fn room_rows(&self, grid: u64) -> u64 {
        if grid == 0 {
            return 0;
        }
        if let Some(value) = self.launch.map(str::trim_start) {
            let unsigned = value.strip_prefix('+').unwrap_or(value);
            let (launch, join) = unsigned.split_once('+').unwrap_or((unsigned, "0"));
            // PrefillJoinSetting reads the number after the first '+', even a leading sign.
            let join = if value.starts_with('+') { launch } else { join };
            if let (Ok(rows), Ok(tail)) = (launch.parse::<u16>(), join.parse::<u16>()) {
                return u64::from(rows) + u64::from(tail);
            }
        }
        if grid == 4096 {
            16_384 + if self.qwen4 { 128 } else { 3584 }
        } else {
            grid
        }
    }

    fn extra(&self, prefill: Option<i64>, top_k: i64) -> u64 {
        let grid = prefill.unwrap_or(4096);
        if !(1..=32).contains(&top_k) || !(0..=4096).contains(&grid) {
            return 0; // The serve parser rejects these values.
        }
        // geometry.h: GDN has the widest layer. PLE adds five hidden vectors per row.
        let (native, hidden, experts, layer, tile_rows) =
            if self.qwen4 { (8, 2048, 256, 12_288, 3072) } else { (10, 2560, 512, 16_384, 1536) };
        let inter = hidden / 4;
        let room = self.room_rows(grid as u64);
        let capacity = room.max(PACKED);
        let partial_rows = if self.unfused { capacity } else { capacity.min(4096) };
        let wcopy = if grid >= 1024 { 2 * hidden * layer } else { 0 };
        let fp8_rows = if self.native_fp8 {
            PACKED
        } else if self.mtp_fp8 {
            JOB_ROWS
        } else {
            0
        };
        let sg_words = if self.native_fp8 || self.legacy { 0 } else { 8 };
        let bytes = |k: u64| {
            let jobs = PACKED * k + PACKED / JOB_ROWS;
            let routes = room * k;
            let slots = room * (k + 1);
            // AllocateStageArena and runtime/stage_plan.h. All widths already align to 256 bytes.
            let partial = (jobs * JOB_ROWS * (2 * inter + hidden)).max(16 << 20).max(partial_rows * 16_384);
            let attention = 4 * (capacity * (layer + 5 * hidden) + partial) + wcopy;
            let tiled = k == native && !self.native_fp8 && !self.exact_split && !self.unfused;
            let plain = if tiled { room.min(tile_rows - 1) * (k + 1) } else { slots };
            let moe = slots * 2 * (inter + hidden) + (slots * 2 * hidden).max(plain * (2 * hidden + 8 * inter));
            // engine.hip: xh, weights, selected experts, maps, job rows, done and stream-grid counters.
            let xh_halves = (jobs * JOB_ROWS * (2 * hidden + inter)).max(4 << 20).max(capacity * 4 * hidden);
            let decode_words = capacity * (2 * k + 1) + 2 * PACKED * k + jobs * (JOB_ROWS + 1 + sg_words);
            // InitPrefill: tile counts, pairs, row IDs, inverse, FX and two 16-byte GEMM item lists.
            let dispatch_words = routes.div_ceil(256) * experts + 3 * routes + 3 * slots.div_ceil(16);
            let items = slots.div_ceil(32) * 40 * 2 * 16;
            let fp8 = fp8_rows * k * (2 + inter + hidden) * 4;
            let tiles = if self.native_fp8 { routes.div_ceil(16) * ((inter + hidden) / 64) * 16 } else { 0 };
            attention.max(moe) + 2 * xh_halves + 4 * (decode_words + dispatch_words) + items + fp8 + tiles
        };
        bytes(top_k as u64).saturating_sub(bytes(native))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // CPU PlanAttention + PlanMoe with the engine's K-dependent scratch allocations.
    #[test]
    fn default_launch_includes_the_join_and_only_charges_growth() {
        let flash = Stage::default();
        let qwen = Stage { qwen4: true, ..Stage::default() };
        assert_eq!(extra_bytes(true, None, 8, false, false), 0);
        assert_eq!(extra_bytes(false, None, 10, false, false), 0);
        assert_eq!(qwen.extra(None, 7), 0);
        assert_eq!(qwen.extra(None, 9), 392_453_088);
        assert_eq!(qwen.extra(Some(4096), 32), 5_472_677_120);
        // A smaller K can cost more. A non-native K disables the tile path.
        assert_eq!(flash.extra(None, 9), 637_993_984);
        assert_eq!(flash.extra(None, 32), 8_311_777_280);
    }

    #[test]
    fn decode_floor_half_copy_and_rounded_dispatch_tables() {
        let flash = Stage::default();
        let qwen = Stage { qwen4: true, ..Stage::default() };
        assert_eq!(flash.extra(Some(0), 32), 124_151_552);
        assert_eq!(qwen.extra(Some(0), 32), 90_635_264);
        assert_eq!(qwen.extra(Some(31), 16), 18_910_292);
        assert_eq!(qwen.extra(Some(1023), 16), 91_639_636);
        assert_eq!(qwen.extra(Some(1024), 16), 41_444_352);
        assert_eq!(flash.extra(Some(2048), 16), 128_630_016);
        let joined = Stage { launch: Some("8192+33"), ..qwen };
        assert_eq!(joined.extra(Some(2048), 16), 805_691_756);
        assert_eq!(Stage { launch: Some("+8192"), ..qwen }.extra(None, 16), 1_921_108_992);
    }

    #[test]
    fn storage_and_dispatch_modes_change_the_native_baseline() {
        let qwen = Stage { qwen4: true, ..Stage::default() };
        assert_eq!(Stage { native_fp8: true, ..qwen }.extra(None, 16), 1_774_933_760);
        assert_eq!(Stage { mtp_fp8: true, ..qwen }.extra(None, 16), 1_939_263_744);
        assert_eq!(Stage { exact_split: true, ..qwen }.extra(None, 16), 1_767_034_624);
        assert_eq!(Stage { unfused: true, ..qwen }.extra(None, 16), 1_124_912_896);
        assert_eq!(Stage { legacy: true, ..qwen }.extra(None, 16), 1_938_599_680);
    }
}
