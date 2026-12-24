//! Stage 1 DRY anti-cycle specification and Stage 2 thinking-only runaway loop guard.
//!
//! Both stages operate only while the model is inside a thinking block and never intervene
//! in answer content or tool-call arguments. Thresholds were calibrated on all 353 real traces
//! in dev-prime-k14.jsonl (210 passing, 66 wrong, 77 capped) for 0 false positives on all
//! 210 passing traces, including self-recovering loops (ifbench-267: span 60, dup16 0.497),
//! prompt-requested repeats (ifbench-3: 7 copies), ASCII grids (smt_2025-22: span 49), and
//! acrostic drafting (ifbench-205: dup16 0.437).

use crucible_chat::Value;
use std::collections::HashMap;

/// Stage 1 thinking-only DRY logit suppression defaults.
pub const DRY_MULTIPLIER: f64 = 0.8;
pub const DRY_BASE: f64 = 1.75;
pub const DRY_ALLOWED_LENGTH: i64 = 8;
pub const DRY_RANGE: i64 = 1024;
pub const DRY_PENALTY_CAP: f64 = 12.0;

/// Wire specification sent as `thinking_dry` when the engine advertises `thinking_dry: 1`.
pub fn thinking_dry_spec() -> Value {
    Value::Dict(crate::dict! {
        "multiplier" => DRY_MULTIPLIER,
        "base" => DRY_BASE,
        "allowed_length" => DRY_ALLOWED_LENGTH,
        "range" => DRY_RANGE,
        "penalty_cap" => DRY_PENALTY_CAP,
    })
}

/// Stage 2 rolling window size (in thinking tokens).
pub const WINDOW: usize = 512;
/// Maximum exact periodic cycle length tracked by Rule A (`<= WINDOW / 2`).
pub const MAX_PERIOD: usize = 256;
/// Shingle size for Rule B near-exact repetition collapse.
pub const NGRAM_LEN: usize = 16;
/// Number of overlapping `NGRAM_LEN`-grams inside a full `WINDOW`.
pub const WINDOW_NGRAMS: usize = WINDOW - NGRAM_LEN + 1;
/// Minimum total contiguous looped span required for Rule A (clears ifbench-267 span=60 with +20 margin).
pub const MIN_EXACT_SPAN: usize = 80;
/// Minimum full repeats for short periods `p in 1..=3`.
pub const MIN_SHORT_PERIOD_REPS: usize = 5;
/// Minimum full repeats for periods `p in 4..=256`.
pub const MIN_LONG_PERIOD_REPS: usize = 4;
/// Minimum duplicate 16-gram percentage over `WINDOW` for Rule B (`70%`, +20.3pp above max passing trace).
pub const DUP_THRESHOLD_PERCENT: usize = 70;

/// Details of a confirmed runaway thinking loop for structured metrics (`crucible_thinking_loop_guard`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopTrigger {
    /// Detected exact cycle period (`1..=256`) for Rule A, or `0` for Rule B collapse.
    pub period: usize,
    /// Detected contiguous cycle repeats for Rule A, or `0` for Rule B collapse.
    pub repeats: usize,
    /// Duplicate 16-gram ratio over the trailing 512 thinking tokens (`0.0` before 512 tokens).
    pub window_dup: f64,
}

/// Bounded-memory per-request detector active only inside a thinking block.
///
/// Fires at most once per request; calling [`disable`](Self::disable) permanently suppresses
/// further detection once thinking closes.
pub struct ThinkingLoopGuard {
    ring: [i64; WINDOW],
    count: usize,
    match_run: [u16; MAX_PERIOD + 1],
    ngram_ring: [u128; WINDOW_NGRAMS],
    ngram_counts: HashMap<u128, u16>,
    disabled: bool,
}

impl Default for ThinkingLoopGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkingLoopGuard {
    pub fn new() -> Self {
        Self {
            ring: [0; WINDOW],
            count: 0,
            match_run: [0; MAX_PERIOD + 1],
            ngram_ring: [0; WINDOW_NGRAMS],
            ngram_counts: HashMap::with_capacity(WINDOW_NGRAMS),
            disabled: false,
        }
    }

    /// Permanently disables this guard (called when thinking closes or after it triggers).
    pub fn disable(&mut self) {
        self.disabled = true;
    }

    pub fn is_disabled(&self) -> bool {
        self.disabled
    }

    pub fn observed(&self) -> usize {
        self.count
    }

    pub fn unique_ngrams(&self) -> usize {
        self.ngram_counts.len()
    }

    pub fn window_dup(&self) -> f64 {
        if self.count < WINDOW {
            return 0.0;
        }
        let dup = WINDOW_NGRAMS.saturating_sub(self.ngram_counts.len());
        dup as f64 / WINDOW_NGRAMS as f64
    }

    /// Feeds one token emitted inside the thinking block. Returns `Some(LoopTrigger)` at most once.
    pub fn observe(&mut self, token: i64) -> Option<LoopTrigger> {
        if self.disabled {
            return None;
        }
        let n = self.count;
        self.ring[n % WINDOW] = token;

        // Rule A: exact periodic suffix run length for every period p in 1..=256.
        let max_p = MAX_PERIOD.min(n);
        for p in 1..=max_p {
            let prev = self.ring[(n - p) % WINDOW];
            if token == prev {
                self.match_run[p] = self.match_run[p].saturating_add(1);
            } else {
                self.match_run[p] = 0;
            }
        }

        // Rule B: bounded rolling 16-gram duplication over the last 512 thinking tokens.
        if n + 1 >= NGRAM_LEN {
            let ng_idx = n + 1 - NGRAM_LEN;
            let hash = hash_ngram(&self.ring, ng_idx);
            let slot = ng_idx % WINDOW_NGRAMS;
            if ng_idx >= WINDOW_NGRAMS {
                let evicted = self.ngram_ring[slot];
                if let Some(c) = self.ngram_counts.get_mut(&evicted) {
                    if *c <= 1 {
                        self.ngram_counts.remove(&evicted);
                    } else {
                        *c -= 1;
                    }
                }
            }
            self.ngram_ring[slot] = hash;
            *self.ngram_counts.entry(hash).or_insert(0) += 1;
        }

        self.count = n + 1;

        for p in 1..=max_p {
            let run = self.match_run[p] as usize;
            let span = run + p;
            let min_reps = if p <= 3 { MIN_SHORT_PERIOD_REPS } else { MIN_LONG_PERIOD_REPS };
            let reps = span / p;
            if span >= MIN_EXACT_SPAN && reps >= min_reps {
                let window_dup = self.window_dup();
                self.disabled = true;
                return Some(LoopTrigger { period: p, repeats: reps, window_dup });
            }
        }

        if self.count >= WINDOW {
            let dup = WINDOW_NGRAMS.saturating_sub(self.ngram_counts.len());
            if dup * 100 >= DUP_THRESHOLD_PERCENT * WINDOW_NGRAMS {
                let window_dup = dup as f64 / WINDOW_NGRAMS as f64;
                self.disabled = true;
                return Some(LoopTrigger { period: 0, repeats: 0, window_dup });
            }
        }

        None
    }
}

/// Deterministic 128-bit hash of the `NGRAM_LEN`-token slice ending at `start + NGRAM_LEN - 1` in `ring`.
#[inline]
fn hash_ngram(ring: &[i64; WINDOW], start: usize) -> u128 {
    // Two independent SplitMix64-mixed lanes keep collision probability below 2^-100 on 497 shingles.
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    for offset in 0..NGRAM_LEN {
        let x = ring[(start + offset) % WINDOW] as u64;
        h1 = (h1 ^ x).wrapping_mul(0x0000_0100_0000_01b3);
        h1 ^= h1 >> 33;
        h2 = h2.wrapping_add(x.wrapping_mul(0xbf58_476d_1ce4_e5b9)).rotate_left(27);
        h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn feed_all(guard: &mut ThinkingLoopGuard, tokens: &[i64]) -> Option<(usize, LoopTrigger)> {
        for (i, &tok) in tokens.iter().enumerate() {
            if let Some(t) = guard.observe(tok) {
                return Some((i + 1, t));
            }
        }
        None
    }

    #[test]
    fn exact_periods_trigger_at_calibrated_span_boundaries() {
        // Period 1: 79 copies do not trigger; 80th triggers with p=1, reps=80.
        let mut g1 = ThinkingLoopGuard::new();
        assert!(feed_all(&mut g1, &vec![42; 79]).is_none());
        let trig = g1.observe(42).expect("80th repeat of period 1 must trigger");
        assert_eq!((trig.period, trig.repeats), (1, 80));

        // Period 2, 3, 4, 16, 64, 256 all trigger once span >= 80 and reps >= min_reps.
        for p in [2usize, 3, 4, 16, 64, 256] {
            let mut g = ThinkingLoopGuard::new();
            let min_reps = if p <= 3 { MIN_SHORT_PERIOD_REPS } else { MIN_LONG_PERIOD_REPS };
            let need_span = MIN_EXACT_SPAN.max(p * min_reps);
            let cycle: Vec<i64> = (1000..1000 + p as i64).collect();
            let mut stream = Vec::with_capacity(need_span + p);
            for i in 0..need_span + p {
                stream.push(cycle[i % p]);
            }
            let (at, trig) = feed_all(&mut g, &stream).unwrap_or_else(|| panic!("period {p} did not trigger"));
            assert_eq!(at, need_span, "period {p}");
            assert_eq!(trig.period, p, "period {p}");
            assert_eq!(trig.repeats, need_span / p, "period {p}");
        }
    }

    #[test]
    fn real_trace_benign_patterns_do_not_false_trigger() {
        // ifbench-3: prompt asked for "dawn" 7 times.
        let mut g = ThinkingLoopGuard::new();
        assert!(feed_all(&mut g, &[77; 7]).is_none());

        // smt_2025-22: 4-row ASCII grid (p=12, reps=4, span=49).
        let mut g = ThinkingLoopGuard::new();
        let grid: Vec<i64> = (0..49).map(|i| 200 + (i % 12) as i64).collect();
        assert!(feed_all(&mut g, &grid).is_none());

        // ifbench-267: self-recovering p=4 (span=60) and p=3 (span=60) loops separated by fresh reasoning.
        let mut g = ThinkingLoopGuard::new();
        let mut seq: Vec<i64> = (0..200).collect();
        for i in 0..60 {
            seq.push(5000 + (i % 4) as i64);
        }
        seq.extend(200..400);
        for i in 0..60 {
            seq.push(6000 + (i % 3) as i64);
        }
        seq.extend(400..700);
        assert!(feed_all(&mut g, &seq).is_none());
    }

    #[test]
    fn drifting_sentence_loop_triggers_rule_b_rolling_ngram_collapse() {
        // Each 65-token block has a changing counter followed by 4x a 16-token core (span 64 < 80),
        // so Rule A never fires while rolling 16-gram duplication hits ~74% >= 70% over 512 tokens.
        let mut g = ThinkingLoopGuard::new();
        let mut seq = Vec::new();
        for step in 0..12 {
            seq.push(90_000 + step);
            for _ in 0..4 {
                for k in 0..16 {
                    seq.push(100 + k);
                }
            }
        }
        let (at, trig) = feed_all(&mut g, &seq).expect("drifting loop must trigger Rule B");
        assert!(at >= WINDOW, "Rule B must wait for full 512-token window, fired at {at}");
        assert_eq!((trig.period, trig.repeats), (0, 0));
        assert!(trig.window_dup >= 0.70, "dup={}", trig.window_dup);
    }

    #[test]
    fn disable_and_single_fire_are_permanent() {
        let mut g = ThinkingLoopGuard::new();
        g.disable();
        assert!(g.is_disabled());
        assert!(feed_all(&mut g, &vec![5; 1000]).is_none());

        let mut g2 = ThinkingLoopGuard::new();
        assert!(feed_all(&mut g2, &vec![5; 80]).is_some());
        assert!(g2.is_disabled());
        assert!(feed_all(&mut g2, &vec![5; 1000]).is_none());
    }

    proptest! {
        #[test]
        fn bounded_memory_determinism_and_disable_permanence(
            tokens in prop::collection::vec(0i64..64, 0..1400),
            disable_at in 0usize..1400,
        ) {
            let mut g1 = ThinkingLoopGuard::new();
            let mut g2 = ThinkingLoopGuard::new();
            let mut fired = false;
            for &tok in &tokens {
                let r1 = g1.observe(tok);
                let r2 = g2.observe(tok);
                prop_assert_eq!(r1, r2);
                prop_assert!(g1.unique_ngrams() <= WINDOW_NGRAMS);
                if fired {
                    prop_assert!(r1.is_none());
                }
                if r1.is_some() {
                    fired = true;
                    prop_assert!(g1.is_disabled());
                }
            }

            let mut g3 = ThinkingLoopGuard::new();
            for (i, &tok) in tokens.iter().enumerate() {
                if i == disable_at {
                    g3.disable();
                }
                let r = g3.observe(tok);
                if i >= disable_at {
                    prop_assert!(r.is_none());
                }
                prop_assert!(g3.unique_ngrams() <= WINDOW_NGRAMS);
            }
        }

        #[test]
        fn non_repeating_stream_never_triggers(len in 0usize..1500, offset in 0i64..100_000) {
            let mut g = ThinkingLoopGuard::new();
            for i in 0..len {
                prop_assert!(g.observe(offset + i as i64).is_none());
            }
        }

        #[test]
        fn arbitrary_periodic_stream_always_triggers_in_bounded_tokens(period in 1usize..=256) {
            let mut g = ThinkingLoopGuard::new();
            let min_reps = if period <= 3 { MIN_SHORT_PERIOD_REPS } else { MIN_LONG_PERIOD_REPS };
            let bound = MIN_EXACT_SPAN.max(period * min_reps);
            let mut triggered_at = None;
            for i in 0..bound {
                if g.observe(10_000 + (i % period) as i64).is_some() {
                    triggered_at = Some(i + 1);
                    break;
                }
            }
            if bound < WINDOW {
                prop_assert_eq!(triggered_at, Some(bound));
            } else {
                prop_assert!(triggered_at.is_some_and(|at| at <= bound));
            }
        }
    }
}
