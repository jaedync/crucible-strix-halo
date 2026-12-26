//! Opt-in adaptive contended prefill for NemoChonk (`CRUCIBLE_PREFILL_ADAPT`, off by default).
//! The scheduler is the only owner of the rule: it sends the chunk size in the prefill command, so the engine
//! holds no second copy.

pub const ENV: &str = "CRUCIBLE_PREFILL_ADAPT";
/// Prefix length where contended chunks and `--prefill-interleave` start to tighten.
const START: i64 = 100_000;
/// Chunk rows are multiples of this (the merged native prefill panels).
const GRID: i64 = 128;
/// Tightest automatic interval. `--prefill-interleave 1` stays 1.
const MIN_EVERY: i64 = 2;

/// The smallest chunk in rows that the setting names. 0 is off.
pub fn parse_floor(value: &str) -> Option<i64> {
    match value.trim() {
        "" | "0" => Some(0),
        text => text.parse().ok().filter(|rows| (512..=2048).contains(rows) && rows % GRID == 0),
    }
}

/// Contended interleaved chunk rows at prefix length `pos`. Grids at or below `floor` do not change.
pub fn chunk_rows(base: i64, pos: i64, floor: i64) -> i64 {
    if floor == 0 || base <= floor || pos < START {
        return base;
    }
    (base * START / pos / GRID * GRID).clamp(floor, base)
}

/// Layers between decode passes at prefix length `pos`. Never coarser than `base`.
pub fn interleave_every(base: i64, pos: i64) -> i64 {
    if base <= 1 || pos < START {
        return base;
    }
    (base * START / pos).clamp(MIN_EVERY.min(base), base)
}

/// The tightest interval that `interleave_every` can return: the event queues must hold it.
pub fn capacity_every(base: i64) -> i64 {
    if base <= 1 {
        base
    } else {
        MIN_EVERY.min(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setting_is_off_by_default_and_checked() {
        assert_eq!(parse_floor(""), Some(0));
        assert_eq!(parse_floor("0"), Some(0));
        assert_eq!(parse_floor("512"), Some(512));
        assert_eq!(parse_floor(" 768 "), Some(768));
        for bad in ["1", "256", "600", "4096", "-512", "yes"] {
            assert_eq!(parse_floor(bad), None, "{bad}");
        }
    }

    #[test]
    fn chunks_stay_on_the_128_grid_above_the_floor() {
        assert_eq!(chunk_rows(2048, 400_000, 0), 2048);
        assert_eq!(chunk_rows(2048, 99_999, 512), 2048);
        assert_eq!(chunk_rows(512, 400_000, 512), 512);
        assert_eq!(chunk_rows(2048, 200_000, 512), 1024);
        assert_eq!(chunk_rows(2048, 300_000, 512), 640);
        assert_eq!(chunk_rows(2048, 300_000, 768), 768);
        assert_eq!(chunk_rows(2048, 524_288, 512), 512);
        for pos in (100_000..600_000).step_by(997) {
            for floor in [512, 768] {
                let rows = chunk_rows(2048, pos, floor);
                assert!((floor..=2048).contains(&rows) && rows % GRID == 0, "{pos} {floor} {rows}");
            }
        }
    }

    #[test]
    fn interval_tightens_only_after_the_start() {
        assert_eq!(interleave_every(0, 400_000), 0);
        assert_eq!(interleave_every(1, 400_000), 1);
        assert_eq!(interleave_every(10, 99_999), 10);
        assert_eq!(interleave_every(10, 200_000), 5);
        assert_eq!(interleave_every(10, 400_000), 2);
        assert_eq!(capacity_every(0), 0);
        assert_eq!(capacity_every(1), 1);
        assert_eq!(capacity_every(10), 2);
    }
}
