//! Stage 1 DRY anti-cycle specification and Stage 2 thinking-only runaway loop guard.
//!
//! Both stages operate only while the model is inside a thinking block and never intervene
//! in answer content or tool-call arguments. A false close ends good reasoning for ever, and a late
//! close costs a few hundred tokens of a loop that has no end. So the limits stay far above the text
//! that repeats for a reason: number grids, test templates, a draft that the model quotes and checks.
//! docs/THINKING_GUARDS.md has the rules and the measured rates.

use crucible_chat::Value;
use std::collections::HashMap;

/// Stage 1 thinking-only DRY logit suppression defaults.
pub const DRY_MULTIPLIER: f64 = 0.8;
pub const DRY_BASE: f64 = 1.75;
pub const DRY_ALLOWED_LENGTH: i64 = 32;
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
/// Minimum total contiguous looped span required for Rule A.
pub const MIN_EXACT_SPAN: usize = 512;
/// Text with fewer different tokens is narrow: a number grid, a rule, padding. It repeats for a reason far more often.
pub const MIN_VARIETY: usize = 8;
/// Rule A's span for a narrow cycle. A 30 x 30 grid of zeros (1,800 tokens) stays below it.
pub const MIN_NARROW_SPAN: usize = 2048;
/// Minimum full repeats for Rule A (decides for periods above 128).
pub const MIN_REPS: usize = 4;
/// Minimum duplicate 16-gram percentage over `WINDOW` for Rule B.
pub const DUP_THRESHOLD_PERCENT: usize = 70;
/// Rule B needs this many tokens in a row above the threshold. Four checks of one draft pass 70% for a short time.
pub const DUP_SUSTAIN: usize = 512;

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
    /// Tokens in a row with the window above `DUP_THRESHOLD_PERCENT`.
    dup_run: usize,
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
            dup_run: 0,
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
            // A narrow 16-gram counts as new text, so a table of zeros is no collapse.
            let narrow = is_narrow((ng_idx..=n).map(|i| self.ring[i % WINDOW]));
            let hash = if narrow { ng_idx as u128 } else { hash_ngram(&self.ring, ng_idx) };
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

        // Every cycle with a sufficient span covers the last MAX_PERIOD tokens, so they decide for each period.
        let mut need = None;
        for p in 1..=max_p {
            let run = self.match_run[p] as usize;
            let span = run + p;
            let reps = span / p;
            if span < MIN_EXACT_SPAN || reps < MIN_REPS {
                continue;
            }
            let need = *need.get_or_insert_with(|| {
                let narrow = is_narrow((self.count - MAX_PERIOD..self.count).map(|i| self.ring[i % WINDOW]));
                if narrow { MIN_NARROW_SPAN } else { MIN_EXACT_SPAN }
            });
            if span >= need {
                let window_dup = self.window_dup();
                self.disabled = true;
                return Some(LoopTrigger { period: p, repeats: reps, window_dup });
            }
        }

        if self.count >= WINDOW {
            let dup = WINDOW_NGRAMS.saturating_sub(self.ngram_counts.len());
            self.dup_run = if dup * 100 >= DUP_THRESHOLD_PERCENT * WINDOW_NGRAMS { self.dup_run + 1 } else { 0 };
            if self.dup_run >= DUP_SUSTAIN {
                let window_dup = dup as f64 / WINDOW_NGRAMS as f64;
                self.disabled = true;
                return Some(LoopTrigger { period: 0, repeats: 0, window_dup });
            }
        }

        None
    }
}

/// Fewer than MIN_VARIETY different tokens.
pub(crate) fn is_narrow(tokens: impl Iterator<Item = i64>) -> bool {
    let mut seen = [0; MIN_VARIETY];
    let mut count = 0;
    for token in tokens {
        if !seen[..count].contains(&token) {
            seen[count] = token;
            count += 1;
            if count == MIN_VARIETY {
                return false;
            }
        }
    }
    true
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
        tokens.iter().enumerate().find_map(|(i, &tok)| guard.observe(tok).map(|t| (i + 1, t)))
    }

    fn fires(tokens: &[i64]) -> Option<(usize, LoopTrigger)> {
        feed_all(&mut ThinkingLoopGuard::new(), tokens)
    }

    fn cycle(period: usize, count: usize) -> Vec<i64> {
        (0..count).map(|i| 1000 + (i % period) as i64).collect()
    }

    /// New tokens that no other part of a test uses.
    fn fresh(next: &mut i64, count: usize) -> Vec<i64> {
        (0..count)
            .map(|_| {
                *next += 1;
                100_000 + *next
            })
            .collect()
    }

    fn need(period: usize) -> usize {
        let span = if period < MIN_VARIETY { MIN_NARROW_SPAN } else { MIN_EXACT_SPAN };
        span.max(period * MIN_REPS)
    }

    #[test]
    fn every_exact_period_triggers_at_its_bound_and_not_before() {
        for p in 1..=MAX_PERIOD {
            assert_eq!(fires(&cycle(p, need(p) - 1)), None, "period {p}");
            let (at, trig) = fires(&cycle(p, need(p))).unwrap_or_else(|| panic!("period {p} did not trigger"));
            assert_eq!((at, trig.period, trig.repeats), (need(p), p, need(p) / p));
        }
    }

    #[test]
    fn text_that_repeats_for_a_reason_does_not_trigger() {
        let mut n = 0;
        let mut cases: Vec<(&str, Vec<i64>)> = vec![];
        // "0 0 0 ... 0\n", 15 rows of 15 cells: a start state of a dynamic program or a cellular automaton.
        let mut grid = fresh(&mut n, 600);
        for _ in 0..15 {
            (0..15).for_each(|_| grid.extend([48, 32]));
            *grid.last_mut().unwrap() = 10;
        }
        grid.extend(fresh(&mut n, 600));
        cases.push(("zero grid", grid));
        // The largest grid of the ARC tasks, and the same grid as a table with row numbers.
        let (mut arc, mut table) = (vec![], vec![]);
        for _ in 0..30 {
            (0..30).for_each(|_| arc.extend([48, 32]));
            *arc.last_mut().unwrap() = 10;
            table.push(124);
            table.extend(fresh(&mut n, 1));
            (0..30).for_each(|_| table.extend([124, 48]));
            table.push(10);
        }
        cases.push(("30 x 30 zero grid", arc));
        cases.push(("numbered zero table", table));
        // The prompt asks for one word 200 times and the model writes it in its thought ("word" and a space).
        let mut word = fresh(&mut n, 50);
        (0..200).for_each(|_| word.extend([77, 32]));
        word.extend(fresh(&mut n, 700));
        cases.push(("requested repeats", word));
        // A 100-token draft that the model quotes 12 times, each time with a short remark.
        let draft = fresh(&mut n, 100);
        let mut quotes = vec![];
        for _ in 0..12 {
            quotes.extend(&draft);
            quotes.extend(fresh(&mut n, 3));
        }
        cases.push(("quoted draft", quotes));
        // 80 unit tests from one template: 30 equal tokens and 3 new ones each.
        let template = fresh(&mut n, 30);
        let mut tests = vec![];
        for _ in 0..80 {
            tests.extend(&template);
            tests.extend(fresh(&mut n, 3));
        }
        cases.push(("test template", tests));
        // A draft that the model writes four times in a row with no remark, then goes on.
        let poem = fresh(&mut n, 125);
        let mut copies: Vec<i64> = (0..4).flat_map(|_| poem.clone()).collect();
        copies.extend(fresh(&mut n, 800));
        cases.push(("four copies", copies));
        for (name, tokens) in cases {
            assert_eq!(fires(&tokens), None, "{name}");
        }
    }

    #[test]
    fn a_loop_with_a_changing_counter_triggers_after_a_sustained_collapse() {
        // Each block has a new counter and then 4 copies of a 16-token core, so no exact cycle is longer than 64 tokens.
        let mut seq = Vec::new();
        for step in 0..40 {
            seq.push(90_000 + step);
            (0..4).for_each(|_| seq.extend(100..116));
        }
        let (at, trig) = fires(&seq).expect("a drifting loop must trigger Rule B");
        assert!((WINDOW + DUP_SUSTAIN - 1..=WINDOW + DUP_SUSTAIN + 100).contains(&at), "{at}");
        assert_eq!((trig.period, trig.repeats), (0, 0));
        assert!(trig.window_dup >= 0.70, "dup={}", trig.window_dup);
        // The same loop that ends before the limit, two times, with new reasoning between: no trigger.
        let mut n = 0;
        let ends = at - 64; // the window stays above 70% for a few tokens of new text
        let mut recovered = seq[..ends].to_vec();
        recovered.extend(fresh(&mut n, WINDOW));
        recovered.extend(&seq[..ends]);
        assert_eq!(fires(&recovered), None);
    }

    #[test]
    fn stage_one_meets_every_exact_loop_before_stage_two() {
        // tests/thinking_dry_torture_test.cpp proves 3p + 36 on the engine's sampler. The engine's min_matches is 3.
        for p in MIN_VARIETY..=MAX_PERIOD {
            let full_penalty = 3 * p + DRY_ALLOWED_LENGTH as usize + 5;
            assert!(full_penalty < need(p), "period {p}");
            assert!(full_penalty <= DRY_RANGE as usize, "period {p}");
        }
    }

    #[test]
    fn disable_and_single_fire_are_permanent() {
        let mut g = ThinkingLoopGuard::new();
        g.disable();
        assert!(g.is_disabled());
        assert!(feed_all(&mut g, &[5; 5000]).is_none());

        let mut g2 = ThinkingLoopGuard::new();
        assert!(feed_all(&mut g2, &[5; MIN_NARROW_SPAN]).is_some());
        assert!(g2.is_disabled());
        assert!(feed_all(&mut g2, &[5; 5000]).is_none());
    }

    /// Duplicate 16-grams of the last WINDOW tokens, counted again from the text. A narrow one never counts.
    fn duplicates(tokens: &[i64]) -> usize {
        let window = &tokens[tokens.len() - WINDOW..];
        let wide = |g: &&[i64]| g.iter().collect::<std::collections::HashSet<_>>().len() >= MIN_VARIETY;
        let grams: Vec<&[i64]> = window.windows(NGRAM_LEN).filter(wide).collect();
        grams.len() - grams.iter().collect::<std::collections::HashSet<_>>().len()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// Random mixes of loops, near loops and new text. Each trigger is checked against the tokens themselves.
        #[test]
        fn a_trigger_is_always_a_real_loop(
            parts in prop::collection::vec((1usize..300, 1usize..700, 0usize..60), 1..6),
        ) {
            let (mut tokens, mut n) = (vec![], 0);
            for (period, count, noise) in parts {
                for (i, tok) in cycle(period, count).into_iter().enumerate() {
                    let new = noise > 0 && i % (noise + 1) == noise;
                    tokens.push(if new { fresh(&mut n, 1)[0] } else { tok });
                }
            }
            let mut g = ThinkingLoopGuard::new();
            let found = feed_all(&mut g, &tokens);
            prop_assert!(g.unique_ngrams() <= WINDOW_NGRAMS);
            if let Some((at, trig)) = found {
                let seen = &tokens[..at];
                if trig.period > 0 {
                    let p = trig.period;
                    prop_assert!(trig.repeats >= MIN_REPS);
                    let span = &seen[at - need(p)..];
                    prop_assert!(span.iter().zip(&span[p..]).all(|(a, b)| a == b));
                } else {
                    for back in [0, DUP_SUSTAIN / 2, DUP_SUSTAIN - 1] {
                        prop_assert!(duplicates(&seen[..at - back]) * 100 >= DUP_THRESHOLD_PERCENT * WINDOW_NGRAMS);
                    }
                }
            }
        }

        #[test]
        fn a_loop_after_any_text_triggers_within_its_bound(
            before in prop::collection::vec(0i64..64, 0..600),
            period in 1usize..=MAX_PERIOD,
        ) {
            let mut g = ThinkingLoopGuard::new();
            for &tok in &before {
                if g.observe(tok).is_some() {
                    return Ok(());
                }
            }
            let at = feed_all(&mut g, &cycle(period, need(period))).map(|(at, _)| at);
            prop_assert!(at.is_some_and(|at| at <= need(period)));
        }
    }
}
