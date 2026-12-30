//! Extra scratch for a Qwen4 MoE or Flash-Next routing override. The reserve covers native K.
use super::moe_fit::MoePack;
use super::run::CTX_DEFAULT;
use crate::request::MAX_THINK_MOE_TOP_K;
use std::env;

const PACKED: u64 = 32;
const SCORE_ROWS: u64 = 2048;
const JOB_ROWS: u64 = 8;
const PHASE_ROWS: u64 = 512;
const PHASE_PRIME_MAX_TOP_K: u64 = 12;
const PHASE_TILE_MAX_TOP_K: u64 = 16;
// Additional expert plan descriptors for up to 49 layers, after shared tables and the native plan.
const PHASE_PLAN_BYTES: u64 = 384 << 20;

fn phase_prime_rows(qwen4: bool) -> u64 {
    if qwen4 { 12_288 } else { 8_192 }
}

fn native_k(qwen4: bool) -> i64 {
    if qwen4 {
        8
    } else {
        10
    }
}

#[derive(Default)]
struct Stage<'a> {
    qwen4: bool,
    batch: bool,
    launch: Option<&'a str>,
    unfused: bool,
    exact_split: bool,
    legacy: bool,
    native_fp8: bool,
    mtp_fp8: bool,
}

pub(super) fn batch_extra_bytes(qwen4: bool, prefill: Option<i64>, stock_k: Option<i64>, pack: MoePack) -> u64 {
    Stage {
        qwen4,
        batch: true,
        launch: env::var("CRUCIBLE_PF_LAUNCH_ROWS").ok().as_deref(),
        unfused: env::var_os("CRUCIBLE_PF_TILES").is_some(),
        exact_split: env::var("CRUCIBLE_EXACT").as_deref() != Ok("1")
            && env::var("CRUCIBLE_PF_EXACT_SPLIT").as_deref() == Ok("1"),
        legacy: matches!(env::var("CRUCIBLE_MOE_B128").as_deref(), Ok("0" | "1" | "2")),
        native_fp8: qwen4 && pack.native_fp8,
        mtp_fp8: qwen4 && pack.mtp_fp8,
    }
    .extra(prefill, stock_k.unwrap_or(native_k(qwen4)))
}

/// Include the joined tail of a merged bulk launch, as in the routing workspace.
pub(super) fn launch_room(prefill: Option<i64>) -> u64 {
    let grid = prefill.unwrap_or(4096).clamp(0, 4096) as u64;
    let setting = env::var("CRUCIBLE_PF_LAUNCH_ROWS").ok();
    Stage { launch: setting.as_deref(), ..Default::default() }.room_rows(grid).max(grid)
}

/// Match Engine::PagedCutBytes. Joined prefills keep one extra recurrent slab, shared across steps.
pub(super) fn uses_paged_cut(prefill: Option<i64>) -> bool {
    let setting = env::var("CRUCIBLE_PF_LAUNCH_ROWS").ok();
    let stage = Stage { launch: setting.as_deref(), ..Default::default() };
    let (_, join) = stage.launch_rows(prefill.unwrap_or(4096).clamp(0, 4096) as u64);
    join > 0 && env::var("CRUCIBLE_EXACT").as_deref() != Ok("1") && env::var("CRUCIBLE_PAGED_CUT").as_deref() != Ok("0")
}

/// engine.hip `scores_`: one float for each 4-token block in a pass of up to 2048 rows. The reserve covers 256K.
pub(super) fn score_growth_bytes(prefill: Option<i64>, ctx: i64) -> u64 {
    let rows = launch_room(prefill).clamp(PACKED, SCORE_ROWS);
    // PadLpddr5xFloatStride moves a power-of-two row off the memory bank conflict.
    let row = |ctx: i64| {
        let bytes = (ctx.max(0) as u64) / 4 * 4;
        if bytes >= 4096 && bytes.is_power_of_two() { bytes + 256 } else { bytes }
    };
    rows * row(ctx).saturating_sub(row(CTX_DEFAULT))
}

impl Stage<'_> {
    // model/flashnext/prefill_launch.h: only the 4096-row grid merges by default.
    fn launch_rows(&self, grid: u64) -> (u64, u64) {
        if grid == 0 {
            return (0, 0);
        }
        if let Some(value) = self.launch.map(str::trim_start) {
            let unsigned = value.strip_prefix('+').unwrap_or(value);
            let (launch, join) = unsigned.split_once('+').unwrap_or((unsigned, "0"));
            // PrefillJoinSetting reads the number after the first '+', even a leading sign.
            let join = if value.starts_with('+') { launch } else { join };
            if let (Ok(rows), Ok(tail)) = (launch.parse::<u16>(), join.parse::<u16>()) {
                return (u64::from(rows), u64::from(tail));
            }
        }
        if grid == 4096 { (16_384, 3584) } else { (grid, 0) }
    }

    fn room_rows(&self, grid: u64) -> u64 {
        let (launch, join) = self.launch_rows(grid);
        launch + join
    }

    fn extra(&self, prefill: Option<i64>, top_k: i64) -> u64 {
        let grid = prefill.unwrap_or(4096);
        if !(1..=32).contains(&top_k) || !(0..=4096).contains(&grid) {
            return 0; // The serve parser rejects these values.
        }
        // geometry.h: GDN has the widest layer. PLE adds five hidden vectors per row.
        let native = native_k(self.qwen4) as u64;
        let (hidden, experts, layer, tile_rows) =
            if self.qwen4 { (2048, 256, 12_288, 3072) } else { (2560, 512, 16_384, 1536) };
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
        let moe_all_tile = !self.native_fp8 && !self.exact_split && !self.unfused;
        let plain_rows = if moe_all_tile { room.min(tile_rows - 1) } else { room };
        let view = |k: u64| {
            let slots = room * (k + 1);
            let plain = plain_rows * (k + 1);
            (slots, plain)
        };
        let bytes = |k: u64, (whole, plain): (u64, u64)| {
            let jobs = PACKED * k + PACKED / JOB_ROWS;
            let routes = room * k;
            let slots = room * (k + 1);
            // AllocateStageArena and runtime/stage_plan.h. All widths already align to 256 bytes.
            let partial = (jobs * JOB_ROWS * (2 * inter + hidden)).max(16 << 20).max(partial_rows * 16_384);
            let attention = 4 * (capacity * (layer + 5 * hidden) + partial) + wcopy;
            let moe = whole * 2 * (inter + hidden) + (whole * 2 * hidden).max(plain * (2 * hidden + 8 * inter));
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
        let baseline = bytes(native, view(native));
        let stock = top_k as u64;
        if !self.batch {
            return bytes(stock, view(stock)).saturating_sub(baseline);
        }
        // Match runtime/stage_plan.h PlanMoe byte-for-byte: wide phase routes split at 512 rows,
        // prime routes (k <= 12) reserve phase_prime_rows (12,288 Qwen4 / 8,192 Flash-Next), and
        // tile packs reserve plain pg/pu slots up to kPhaseTileMaxTopK = 16.
        let cap = MAX_THINK_MOE_TOP_K as u64;
        let prime_rows = phase_prime_rows(self.qwen4);
        let phase_wide = room.min(PHASE_ROWS) * (cap + 1);
        let phase_prime = room.min(prime_rows) * (cap.min(PHASE_PRIME_MAX_TOP_K) + 1);
        let phase = phase_wide.max(phase_prime);
        let (stock_all, stock_plain) = view(stock);
        let (native_all, native_plain) = view(native);
        let whole = phase.max(stock_all).max(native_all);
        let prime_plain = plain_rows.min(prime_rows) * (cap.min(PHASE_PRIME_MAX_TOP_K) + 1);
        let tile_plain = if moe_all_tile { plain_rows * (cap.min(PHASE_TILE_MAX_TOP_K) + 1) } else { 0 };
        let wide_plain = plain_rows.min(PHASE_ROWS) * (cap + 1);
        let plain = whole.min(wide_plain.max(tile_plain).max(prime_plain).max(native_plain).max(stock_plain));
        let plans = if self.native_fp8 { 0 } else { PHASE_PLAN_BYTES };
        bytes(cap, (whole, plain)).saturating_sub(baseline) + plans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn batch_scratch_covers_serial_launch_and_phase_plans(
            rows in 0i64..=4096, k in 1i64..=32, qwen4: bool, unfused: bool,
            exact_split: bool, legacy: bool, native_fp8: bool, mtp_fp8: bool,
        ) {
            let serial = Stage { qwen4, unfused, exact_split, legacy, native_fp8, mtp_fp8, ..Default::default() };
            let batch = Stage { batch: true, ..serial };
            let grid = Some(rows);
            let plans = if native_fp8 { 0 } else { 384 << 20 };
            prop_assert_eq!(serial.extra(grid, native_k(qwen4)), 0);
            prop_assert!(batch.extra(grid, k) >= serial.extra(grid, k) + plans);
            prop_assert!(batch.extra(grid, 32) >= batch.extra(grid, k));
        }
    }

    // Stride 65,600 floats at 256K and 262,208 floats at 1M, for min(room, 2048) rows.
    #[test]
    fn block_scores_charge_only_the_rows_and_context_above_256k() {
        for ctx in [1, 32_768, 262_140, 262_144] {
            assert_eq!(score_growth_bytes(None, ctx), 0);
        }
        assert_eq!(score_growth_bytes(None, 1_048_576), 2_148_007_936 - 537_395_200);
        assert_eq!(score_growth_bytes(None, 524_288), 2048 * 262_144);
        assert_eq!(score_growth_bytes(None, 1_000_003), 2048 * (1_000_000 - 262_400));
        assert_eq!(score_growth_bytes(Some(512), 1_048_576), 512 * 786_432);
        assert_eq!(score_growth_bytes(Some(0), 1_048_576), 32 * 786_432);
    }

    // CPU PlanAttention + PlanMoe with the engine's K-dependent scratch allocations.
    #[test]
    fn default_launch_includes_the_join_and_only_charges_growth() {
        let flash = Stage::default();
        let qwen = Stage { qwen4: true, ..Stage::default() };
        assert_eq!(qwen.extra(None, 8), 0);
        assert_eq!(flash.extra(None, 10), 0);
        assert_eq!(qwen.extra(None, 7), 0);
        assert_eq!(qwen.extra(None, 9), 1_295_360);
        assert_eq!(qwen.extra(Some(4096), 32), 3_985_793_024);
        // Tile/PC kernels support dynamic top_k, so k=9 stays on the tile plain cap and fits in PlanAttention.
        assert_eq!(flash.extra(None, 9), 0);
        assert_eq!(flash.extra(None, 32), 4_937_984_000);
    }

    // PlanAttention, PlanMoe and the job geometry for the launch, native, prime and 512-row phase views.
    #[test]
    fn only_the_phase_moe_view_uses_the_512_row_cap() {
        let flash = Stage { batch: true, ..Stage::default() };
        let qwen = Stage { qwen4: true, ..flash };
        for (prefill, stock, q_bytes, f_bytes) in [
            (Some(0), 1, 493_288_448, 526_804_736),
            (Some(512), 1, 571_803_648, 622_633_472),
            (Some(513), 1, 571_715_320, 622_518_480),
            (Some(513), 32, 572_154_616, 623_067_600),
            (Some(2048), 16, 542_503_936, 491_457_792),
            (None, 1, 433_741_824, 432_908_288),
            (None, 16, 1_444_044_800, 1_660_135_424),
            (None, 32, 4_388_446_208, 5_340_637_184),
        ] {
            assert_eq!(qwen.extra(prefill, stock), q_bytes);
            assert_eq!(flash.extra(prefill, stock), f_bytes);
        }
        assert_eq!(qwen.extra(None, 7), 433_741_824);
        assert_eq!(flash.extra(None, 9), 432_908_288);
        assert_eq!(Stage { native_fp8: true, ..qwen }.extra(None, 8), 58_103_808);
        assert_eq!(Stage { mtp_fp8: true, ..qwen }.extra(None, 8), 435_709_440);
        assert_eq!(Stage { exact_split: true, ..qwen }.extra(None, 16), 2_560_253_952);
        assert_eq!(Stage { unfused: true, ..qwen }.extra(None, 16), 1_794_269_184);
        assert_eq!(Stage { legacy: true, ..qwen }.extra(None, 16), 1_444_020_224);
        assert_eq!(Stage { launch: Some("8192+33"), ..qwen }.extra(None, 16), 644_182_328);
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
        assert_eq!(flash.extra(Some(2048), 16), 39_326_976);
        let joined = Stage { launch: Some("8192+33"), ..qwen };
        assert_eq!(joined.extra(Some(2048), 16), 232_968_556);
        assert_eq!(Stage { launch: Some("+8192"), ..qwen }.extra(None, 16), 780_258_304);
    }

    #[test]
    fn storage_and_dispatch_modes_change_the_native_baseline() {
        let qwen = Stage { qwen4: true, ..Stage::default() };
        assert_eq!(Stage { native_fp8: true, ..qwen }.extra(None, 16), 2_145_880_064);
        assert_eq!(Stage { mtp_fp8: true, ..qwen }.extra(None, 16), 1_021_321_728);
        assert_eq!(Stage { exact_split: true, ..qwen }.extra(None, 16), 2_136_875_008);
        assert_eq!(Stage { unfused: true, ..qwen }.extra(None, 16), 1_370_890_240);
        assert_eq!(Stage { legacy: true, ..qwen }.extra(None, 16), 1_020_657_664);
    }

    #[test]
    fn prime_stage_and_tile_cap_match_stage_plan_byte_for_byte() {
        let qwen = Stage { qwen4: true, batch: true, ..Stage::default() };
        let flash = Stage { batch: true, ..Stage::default() };
        // Qwen4 default 16384+3584 launch (19,968 room rows): kPhasePrimePrefillRows=12288 fits PlanAttention
        // with 0 extra stage arena bytes on tile packs, and 58,103,808 B on native_fp8 (moe_all_tile=false).
        assert_eq!(qwen.extra(None, 8), 433_741_824);
        assert_eq!(Stage { native_fp8: true, ..qwen }.extra(None, 8), 58_103_808);
        // Qwen4 4096 launch: kPhaseTileMaxTopK=16 plain_slots adds +11.9 MiB (12,447,744 B) over PlanAttention.
        assert_eq!(Stage { launch: Some("4096"), ..qwen }.extra(Some(4096), 8), 430_203_904);
        // Flash-Next 4096 launch: kPhaseTileMaxTopK=16 fits inside PlanAttention with 0 extra stage arena bytes.
        assert_eq!(Stage { launch: Some("4096"), ..flash }.extra(Some(4096), 10), 419_756_288);
    }
}
