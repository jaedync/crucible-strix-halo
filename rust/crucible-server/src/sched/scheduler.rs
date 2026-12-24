//! server/batch_scheduler.py: the TTFT-first choice between one prompt chunk and one packed decode step.
//!
//! Pauses between chunks never change bits: each request keeps its own fixed chunk schedule.

/// server/batch_scheduler.py: DECODE_MAX_SECONDS
pub const DECODE_MAX_SECONDS: f64 = 0.25;
/// Maximum time a fresh burst of short prefills may drain before yielding to decode.
pub const BURST_DRAIN_MAX_SECONDS: f64 = 1.5;
/// Prompt length ceiling (tokens) eligible for short-prefill burst draining and multi-slot prefill batching.
pub const BURST_SHORT_ROWS: i64 = 1024;
/// server/batch_scheduler.py: AGING_FACTOR
pub const AGING_FACTOR: f64 = 2.0;
/// server/batch_scheduler.py: AGING_FLOOR_SECONDS
pub const AGING_FLOOR_SECONDS: f64 = 1.0;
/// server/batch_scheduler.py: PACK_ENTER (load-adaptive decode, G6c and G6d)
pub const PACK_ENTER: usize = 2;
/// server/batch_scheduler.py: PACK_EXIT
pub const PACK_EXIT: usize = 1;
/// server/batch_scheduler.py: MODEL_LAYERS (the engine's layer count)
pub const MODEL_LAYERS: i64 = 48;
/// server/batch_scheduler.py: PASS_EVENTS (the most tokens plus done that one pass publishes for a request)
pub const PASS_EVENTS: usize = 9;
/// server/batch_scheduler.py: INTERLEAVE_MIN_ROWS
pub const INTERLEAVE_MIN_ROWS: i64 = 300;
/// Prefix length where contended chunks and `--prefill-interleave` start to tighten.
/// Mirrors `engine/runtime/prefill_adapt.h`.
pub const PREFILL_ADAPT_START: i64 = 100_000;
/// Floor for adapted contended NemoChonk chunks (16-row grid, above interleave-min-rows).
pub const PREFILL_ADAPT_FLOOR_ROWS: i64 = 512;
pub const PREFILL_ADAPT_GRID: i64 = 16;
/// Tightest automatic interval. `--prefill-interleave 1` stays 1.
pub const PREFILL_ADAPT_MIN_EVERY: i64 = 2;
/// server/batch_scheduler.py: ENCODER_SLICE_SECONDS
pub const ENCODER_SLICE_SECONDS: f64 = 0.076;
/// server/batch_scheduler.py: ENCODER_SLICE_BAND
pub const ENCODER_SLICE_BAND: (f64, f64) = (0.02, 0.2);
/// server/batch_scheduler.py: ENCODER_SLICES_MAX
pub const ENCODER_SLICES_MAX: i64 = 1 << 13;

/// Python round() of a float to an int: round half to even.
pub fn py_round(value: f64) -> i64 {
    let floor = value.floor();
    let diff = value - floor;
    let up = diff > 0.5 || (diff == 0.5 && (floor as i64) % 2 != 0);
    let rounded = if up { floor + 1.0 } else { floor };
    rounded as i64
}

/// server/batch_scheduler.py: encoder_rows. Prompt rows that cost the device time of the encoder slices that a turn
/// still owes (#121).
pub fn encoder_rows(slices: i64, slice_seconds: f64, rate: f64) -> i64 {
    if slices > 0 {
        py_round(slices.min(ENCODER_SLICES_MAX) as f64 * slice_seconds * rate)
    } else {
        0
    }
}

/// Contended layer-interleave chunk rows. `base` is the advertised pass_rows.
/// Exact mode and already-small grids keep `base`. Solo prefill does not call this.
pub fn adaptive_contended_prefill_rows(base: i64, context_pos: i64) -> i64 {
    if base <= PREFILL_ADAPT_FLOOR_ROWS || context_pos < PREFILL_ADAPT_START {
        return base;
    }
    let mut rows = base.saturating_mul(PREFILL_ADAPT_START) / context_pos;
    if rows > base {
        rows = base;
    }
    if rows < PREFILL_ADAPT_FLOOR_ROWS {
        rows = PREFILL_ADAPT_FLOOR_ROWS;
    }
    rows = rows / PREFILL_ADAPT_GRID * PREFILL_ADAPT_GRID;
    if rows < PREFILL_ADAPT_FLOOR_ROWS {
        PREFILL_ADAPT_FLOOR_ROWS
    } else {
        rows
    }
}

/// Tighten `--prefill-interleave` as the prefix grows. Never coarser than `base`.
pub fn adaptive_prefill_interleave(base: i64, context_pos: i64) -> i64 {
    if base <= 1 || context_pos < PREFILL_ADAPT_START {
        return base;
    }
    let mut every = base.saturating_mul(PREFILL_ADAPT_START) / context_pos;
    if every > base {
        every = base;
    }
    if every < PREFILL_ADAPT_MIN_EVERY {
        PREFILL_ADAPT_MIN_EVERY
    } else {
        every
    }
}

/// Event queues must hold the tightest interval the adapter may emit.
pub fn prefill_interleave_capacity_every(base: i64) -> i64 {
    if base <= 0 {
        0
    } else if base == 1 {
        1
    } else {
        PREFILL_ADAPT_MIN_EVERY.min(base)
    }
}

/// server/batch_scheduler.py: interleave_passes. Passes inside one bulk chunk; mirrors InterleaveAfterLayer.
pub fn interleave_passes(every: i64, layers: i64) -> usize {
    if every <= 0 {
        return 0;
    }
    (1..layers - 1).filter(|layer| (layer + 1 + every.div_euclid(2)).rem_euclid(every) == 0).count()
}

/// server/batch_scheduler.py: PendingPrefill
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendingPrefill {
    pub request_id: u64,
    pub remaining: i64,
    /// Initial uncached prefill work (tokens + encoder rows) at admission; never shrinks on own progress.
    pub initial_remaining: i64,
    pub admitted_at: f64,
    /// Seconds of own prefill/open progress or owner-scoped non-prefill work since admission.
    pub credit_s: f64,
    /// Monotonic time of the most recent own prefill chunk, or None before first prefill progress.
    pub last_progress_at: Option<f64>,
    /// Seconds of owner-scoped non-prefill engine work since last_progress_at.
    pub progress_credit_s: f64,
    /// A think-cap continuation: its client already has the turn's first token.
    pub continuation: bool,
}

impl PendingPrefill {
    pub fn new(request_id: u64, remaining: i64, admitted_at: f64) -> PendingPrefill {
        PendingPrefill {
            request_id,
            remaining,
            initial_remaining: remaining,
            admitted_at,
            credit_s: 0.0,
            last_progress_at: None,
            progress_credit_s: 0.0,
            continuation: false,
        }
    }
}

/// The result of choose: ("step", ids) or ("prefill", id).
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Step(Vec<u64>),
    Prefill(u64),
}

/// The keyword arguments of choose.
#[derive(Clone, Copy, Debug)]
pub struct ChooseOptions {
    pub decode_max: f64,
    pub aging: f64,
    pub aging_floor: f64,
    /// Upper bound on burst draining when all ready decoders are fresh (no decode step yet) and short prefills wait.
    pub burst_drain_max: f64,
    /// Maximum remaining tokens of a single-chunk short prefill eligible for burst draining (0 disables).
    pub burst_short_rows: i64,
    /// True when every ready decoder has just completed prefill in the current burst (no established stream waiting).
    pub burst_fresh: bool,
}

impl Default for ChooseOptions {
    fn default() -> Self {
        ChooseOptions {
            decode_max: DECODE_MAX_SECONDS,
            aging: AGING_FACTOR,
            aging_floor: AGING_FLOOR_SECONDS,
            burst_drain_max: BURST_DRAIN_MAX_SECONDS,
            burst_short_rows: BURST_SHORT_ROWS,
            burst_fresh: false,
        }
    }
}

/// server/batch_scheduler.py: choose with the default options.
pub fn choose(now: f64, ready: &[u64], pending: &[PendingPrefill], last_step: f64, rate: f64) -> Option<Action> {
    choose_with(now, ready, pending, last_step, rate, ChooseOptions::default())
}

/// server/batch_scheduler.py: choose. Waiting turns go first because TTFT is the primary metric; decoders still get
/// one step whenever decode_max has passed since their last step. When every ready decoder is fresh from the current
/// burst and short pending prefills remain, extend the decode bound to burst_drain_max so the burst drains before
/// entering decode together without stalling pre-existing interactive streams.
pub fn choose_with(
    now: f64,
    ready: &[u64],
    pending: &[PendingPrefill],
    last_step: f64,
    rate: f64,
    options: ChooseOptions,
) -> Option<Action> {
    if pending.is_empty() {
        return if ready.is_empty() { None } else { Some(Action::Step(ready.to_vec())) };
    }
    let has_short_burst = options.burst_fresh
        && options.burst_short_rows > 0
        && pending.iter().any(|item| !item.continuation && item.remaining <= options.burst_short_rows);
    let decode_bound =
        if has_short_burst { options.burst_drain_max.max(options.decode_max) } else { options.decode_max };
    if !ready.is_empty() && now - last_step >= decode_bound {
        return Some(Action::Step(ready.to_vec()));
    }
    Some(Action::Prefill(next_prefill(now, pending, rate, options.aging, options.aging_floor)))
}

/// server/batch_scheduler.py: packed_mode with the default leave.
pub fn packed_mode(current: bool, decoders: usize, enter: usize) -> bool {
    packed_mode_with(current, decoders, enter, PACK_EXIT)
}

/// server/batch_scheduler.py: packed_mode. True when every decoder should share one packed pass.
pub fn packed_mode_with(current: bool, decoders: usize, enter: usize, leave: usize) -> bool {
    if decoders >= enter {
        return true;
    }
    if decoders <= leave {
        return false;
    }
    current
}

/// Python min(items, key=...) over a total order of tuples: the first of the smallest keys.
fn min_by<T: Copy, K: PartialOrd>(items: impl Iterator<Item = T>, key: impl Fn(&T) -> K) -> Option<T> {
    let mut best: Option<(T, K)> = None;
    for item in items {
        let k = key(&item);
        match &best {
            Some((_, b)) if k.partial_cmp(b) != Some(std::cmp::Ordering::Less) => {}
            _ => best = Some((item, k)),
        }
    }
    best.map(|(item, _)| item)
}

/// server/batch_scheduler.py: _next_prefill
fn next_prefill(now: f64, pending: &[PendingPrefill], rate: f64, aging: f64, aging_floor: f64) -> u64 {
    let fifo = |item: &&PendingPrefill| (item.admitted_at, item.request_id);
    if let Some(first) = min_by(pending.iter().filter(|item| item.continuation), fifo) {
        return first.request_id;
    }
    let budget = |rows: i64| -> f64 {
        let r = rows.max(0) as f64;
        if rate.is_finite() && rate > 0.0 {
            aging_floor + aging * r / rate
        } else {
            f64::INFINITY
        }
    };
    let is_overdue = |item: &PendingPrefill| -> bool {
        let rem = item.remaining.max(0);
        let init = item.initial_remaining.max(rem);
        let total_wait = now - item.admitted_at - item.credit_s.max(0.0);
        let since_progress = match item.last_progress_at {
            Some(t) => now - t - item.progress_credit_s.max(0.0),
            None => total_wait,
        };
        total_wait >= budget(init) || since_progress >= budget(rem)
    };
    if let Some(first) = min_by(pending.iter().filter(|item| is_overdue(item)), fifo) {
        return first.request_id;
    }
    // pending is not empty here (choose checks it).
    min_by(pending.iter(), |item| (item.remaining, item.admitted_at, item.request_id)).map_or(0, |item| item.request_id)
}

#[cfg(test)]
mod tests {
    //! server/tests/test_batch_scheduler.py: PackedModeTest, ChooseTest, the interleave and encoder rows checks.
    use super::*;

    fn pp(id: u64, remaining: i64, admitted: f64) -> PendingPrefill {
        PendingPrefill::new(id, remaining, admitted)
    }

    fn cont(id: u64, remaining: i64, admitted: f64) -> PendingPrefill {
        PendingPrefill { continuation: true, ..pp(id, remaining, admitted) }
    }

    #[test]
    fn test_packed_verify_packs_from_two() {
        assert!(!packed_mode(false, 1, PACK_ENTER));
        assert!(packed_mode(false, 2, PACK_ENTER));
        assert!(!packed_mode(true, 1, PACK_ENTER));
    }

    #[test]
    fn test_g6c_hysteresis() {
        assert!(!packed_mode(false, 2, 3));
        assert!(packed_mode(false, 3, 3));
        assert!(packed_mode(true, 2, 3));
        assert!(!packed_mode(true, 1, 3));
        assert!(!packed_mode(false, 8, 9));
    }

    #[test]
    fn test_idle_and_decode_only() {
        assert_eq!(choose(10.0, &[], &[], 0.0, 1000.0), None);
        assert_eq!(choose(10.0, &[3, 4], &[], 9.99, 1000.0), Some(Action::Step(vec![3, 4])));
    }

    #[test]
    fn test_waiting_turn_goes_before_recent_decode() {
        assert_eq!(choose(10.0, &[3], &[pp(5, 4096, 9.0)], 9.9, 1000.0), Some(Action::Prefill(5)));
    }

    #[test]
    fn test_decode_bound_preempts_prefill() {
        let pending = [pp(5, 4096, 9.0)];
        assert_eq!(choose(10.0, &[3], &pending, 9.7, 1000.0), Some(Action::Step(vec![3])));
        let options = ChooseOptions { decode_max: 0.5, ..Default::default() };
        assert_eq!(choose_with(10.0, &[3], &pending, 9.7, 1000.0, options), Some(Action::Prefill(5)));
    }

    #[test]
    fn test_shortest_remaining_first() {
        let pending = [pp(5, 16384, 1.0), pp(6, 256, 1.5), pp(7, 256, 1.2)];
        assert_eq!(choose(2.0, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(7)));
    }

    #[test]
    fn test_aged_turn_moves_ahead() {
        let pending = [pp(5, 16384, 1.0), pp(6, 256, 30.0)];
        assert_eq!(choose(34.7, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(6)));
        assert_eq!(choose(34.8, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(5)));
    }

    #[test]
    fn test_think_cap_continuation_goes_before_aged_turns() {
        let mut pending = vec![pp(5, 16384, 1.0), cont(6, 26, 40.0), pp(7, 256, 1.2)];
        assert_eq!(choose(40.0, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(6)));
        pending.push(cont(4, 26, 39.0));
        assert_eq!(choose(40.0, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(4)));
    }

    #[test]
    fn test_decode_bound_still_preempts_a_continuation() {
        assert_eq!(choose(10.0, &[3], &[cont(6, 26, 9.0)], 9.7, 1000.0), Some(Action::Step(vec![3])));
    }

    #[test]
    fn test_srpt_keeps_the_donor_first_after_twin_copies_choice() {
        // CopiedRowsTest.test_srpt_keeps_the_donor_first_after_twin_copies (the choose part).
        let pending = [pp(11, 33_828, 0.0), pp(14, 16_420, 0.02)];
        assert_eq!(choose(8.5, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(14)));
    }

    #[test]
    fn test_interleave_passes_mirror_the_engine_rule() {
        let p = |every| interleave_passes(every, MODEL_LAYERS);
        assert_eq!((p(8), p(1), p(2)), (6, 46, 23));
        assert_eq!((p(0), p(47), p(24)), (0, 1, 2));
    }

    #[test]
    fn test_adaptive_contended_rows_keep_short_context_and_exact_grids() {
        assert_eq!(adaptive_contended_prefill_rows(2048, 0), 2048);
        assert_eq!(adaptive_contended_prefill_rows(2048, 99_999), 2048);
        assert_eq!(adaptive_contended_prefill_rows(2048, 100_000), 2048);
        assert_eq!(adaptive_contended_prefill_rows(256, 400_000), 256);
        assert_eq!(adaptive_contended_prefill_rows(512, 400_000), 512);
        assert_eq!(adaptive_contended_prefill_rows(4096, 50_000), 4096);
    }

    #[test]
    fn test_adaptive_contended_rows_scale_with_long_context() {
        assert_eq!(adaptive_contended_prefill_rows(2048, 200_000), 1024);
        assert_eq!(adaptive_contended_prefill_rows(2048, 300_000), 672);
        assert_eq!(adaptive_contended_prefill_rows(2048, 400_000), 512);
        assert_eq!(adaptive_contended_prefill_rows(2048, 524_288), 512);
        for pos in [100_000, 150_000, 200_000, 300_000, 400_000, 524_288] {
            let rows = adaptive_contended_prefill_rows(2048, pos);
            assert!((512..=2048).contains(&rows), "pos={pos} rows={rows}");
            assert_eq!(rows % PREFILL_ADAPT_GRID, 0, "pos={pos} rows={rows}");
        }
    }

    #[test]
    fn test_adaptive_interleave_tightens_only_after_100k() {
        assert_eq!(adaptive_prefill_interleave(0, 400_000), 0);
        assert_eq!(adaptive_prefill_interleave(1, 400_000), 1);
        assert_eq!(adaptive_prefill_interleave(10, 0), 10);
        assert_eq!(adaptive_prefill_interleave(10, 99_999), 10);
        assert_eq!(adaptive_prefill_interleave(10, 100_000), 10);
        assert_eq!(adaptive_prefill_interleave(10, 200_000), 5);
        assert_eq!(adaptive_prefill_interleave(10, 300_000), 3);
        assert_eq!(adaptive_prefill_interleave(10, 400_000), 2);
        assert_eq!(adaptive_prefill_interleave(10, 524_288), 2);
        assert_eq!(adaptive_prefill_interleave(8, 200_000), 4);
        assert_eq!(prefill_interleave_capacity_every(0), 0);
        assert_eq!(prefill_interleave_capacity_every(1), 1);
        assert_eq!(prefill_interleave_capacity_every(10), 2);
        assert_eq!(prefill_interleave_capacity_every(2), 2);
    }

    #[test]
    fn test_short_warm_prefill_beats_a_300k_cold_prefill() {
        let pending = [pp(1, 300_000, 0.0), pp(2, 64, 1.0), pp(3, 512, 1.1)];
        assert_eq!(choose(1.2, &[], &pending, 0.0, 1000.0), Some(Action::Prefill(2)));
        assert_eq!(choose(1.2, &[9], &pending, 1.1, 1000.0), Some(Action::Prefill(2)));
    }

    #[test]
    fn test_starved_300k_prefill_still_runs() {
        let long = pp(1, 300_000, 0.0);
        let short = pp(2, 64, 700.0);
        let due = AGING_FLOOR_SECONDS + AGING_FACTOR * 300_000.0 / 1000.0;
        assert_eq!(choose(due - 0.1, &[], &[long, short], 0.0, 1000.0), Some(Action::Prefill(2)));
        assert_eq!(choose(due + 1e-6, &[], &[long, short], 0.0, 1000.0), Some(Action::Prefill(1)));
    }

    #[test]
    fn test_encoder_rows_are_slices_times_slice_time_times_rate() {
        assert_eq!(encoder_rows(29, ENCODER_SLICE_SECONDS, 1500.0), py_round(29.0 * 0.076 * 1500.0));
        assert_eq!(encoder_rows(29, ENCODER_SLICE_SECONDS, 1500.0), 3306);
        assert_eq!(encoder_rows(0, ENCODER_SLICE_SECONDS, 1500.0), 0);
        assert_eq!(encoder_rows(-1, ENCODER_SLICE_SECONDS, 1500.0), 0);
        assert_eq!(encoder_rows(1 << 20, 0.076, 1000.0), py_round(ENCODER_SLICES_MAX as f64 * 0.076 * 1000.0));
    }

    #[test]
    fn py_round_is_half_even() {
        assert_eq!((py_round(0.5), py_round(1.5), py_round(2.5), py_round(2.6)), (0, 2, 2, 3));
    }

    #[test]
    fn test_burst_drain_drains_short_prefills_for_fresh_decoders_only() {
        let short_pending = [pp(5, 480, 9.0), pp(6, 480, 9.01)];
        let fresh = ChooseOptions { burst_fresh: true, ..Default::default() };
        assert_eq!(choose_with(10.0, &[1, 2], &short_pending, 9.6, 1000.0, fresh), Some(Action::Prefill(5)));
        assert_eq!(choose_with(11.2, &[1, 2], &short_pending, 9.6, 1000.0, fresh), Some(Action::Step(vec![1, 2])));
        let established = ChooseOptions { burst_fresh: false, ..Default::default() };
        assert_eq!(
            choose_with(10.0, &[1, 2], &short_pending, 9.6, 1000.0, established),
            Some(Action::Step(vec![1, 2]))
        );
        let long_pending = [pp(5, 4096, 9.0)];
        assert_eq!(choose_with(10.0, &[1, 2], &long_pending, 9.6, 1000.0, fresh), Some(Action::Step(vec![1, 2])));
    }

    #[test]
    fn test_credited_progress_prevents_self_inflicted_overdue() {
        // Long prompt admitted at 0.0 waited 32 s behind an earlier medium prompt, then ran 80 s of its own
        // chunks down to 18,248 remaining rows (H1 counterexample). It must not flip overdue on own progress.
        let long = PendingPrefill {
            initial_remaining: 120_648,
            credit_s: 80.0,
            last_progress_at: Some(112.0),
            progress_credit_s: 0.0,
            ..pp(83, 18_248, 0.0)
        };
        let short = pp(84, 133, 112.0);
        assert_eq!(choose(112.0, &[], &[long, short], 0.0, 1280.0), Some(Action::Prefill(84)));
    }

    #[test]
    fn test_tail_starvation_still_triggers_after_progress() {
        // Long prompt progressed down to 2,000 rows at t = 100.0, then sat stalled behind short prompts for 4.2 s
        // (> aging_floor 1.0 + 2 * 2000 / 1280 = 4.125 s). It must age ahead to finish its tail.
        let long = PendingPrefill {
            initial_remaining: 120_648,
            credit_s: 100.0,
            last_progress_at: Some(100.0),
            progress_credit_s: 0.0,
            ..pp(83, 2_000, 0.0)
        };
        let short = pp(84, 133, 104.2);
        assert_eq!(choose(104.2, &[], &[long, short], 0.0, 1280.0), Some(Action::Prefill(83)));
    }

    proptest::proptest! {
        #[test]
        fn prop_progressing_long_never_preempts_short_and_starved_long_eventually_runs(
            initial_long in 8_192i64..=200_000,
            short_rows in 1i64..=1_024,
            rate in 500.0f64..=4_000.0,
            chunk_rows in 512i64..=4_096,
            prior_wait_frac in 0.0f64..=0.85,
            slowdown in 0.5f64..=3.0,
            steps in 1usize..=40,
            decode_per_chunk in 0.0f64..=2.0,
        ) {
            // 1. Even after non-starving prior wait W (up to 85% of initial aging budget), a long prompt making
            //    uninterrupted progress (even slower than global rate + with decode steps) never flips overdue
            //    purely from running its own chunks to block a shorter follow-up.
            let init_budget = AGING_FLOOR_SECONDS + AGING_FACTOR * initial_long as f64 / rate;
            let prior_wait = prior_wait_frac * init_budget;
            let mut now = prior_wait;
            let mut long = pp(1, initial_long, 0.0);
            for _ in 0..steps {
                if long.remaining <= short_rows + 1 {
                    break;
                }
                let run = chunk_rows.min(long.remaining - short_rows - 1);
                let dt = (run as f64 / rate) * slowdown;
                now += dt;
                long.remaining -= run;
                long.credit_s += dt;
                long.last_progress_at = Some(now);
                long.progress_credit_s = 0.0;
                now += decode_per_chunk;
                long.credit_s += decode_per_chunk;
                long.progress_credit_s += decode_per_chunk;
                let short = pp(2, short_rows, now);
                proptest::prop_assert_eq!(choose(now, &[], &[long, short], 0.0, rate), Some(Action::Prefill(2)));
            }

            // 2. A long prompt blocked by other prefills (zero credit) becomes overdue once wait reaches deadline.
            let starved = pp(1, initial_long, 0.0);
            let due = AGING_FLOOR_SECONDS + AGING_FACTOR * initial_long as f64 / rate;
            let arrival = pp(2, short_rows, due);
            proptest::prop_assert_eq!(
                choose(due + 1e-6, &[], &[starved, arrival], 0.0, rate),
                Some(Action::Prefill(1))
            );
        }
    }
}
