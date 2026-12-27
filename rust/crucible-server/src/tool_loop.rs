//! --tool-loop-guard: find a verbatim loop in a tool call that the server holds back.
//!
//! A held call shows the client nothing but keepalives, so nobody can stop a model that writes one line again and again.
//! The guard only reads the tokens. It changes no logit, and it sees no token of a thought, of answer text, or of
//! arguments that go out as they come (CompletionResponse::held_call). The rule needs an exact cycle that is far longer
//! than the repeated data of a real file. docs/SERVER.md has the rule and the measured rates.
use crate::thinking_loop::is_narrow;

/// The longest cycle that counts, in tokens. The shortest is 1.
pub const MAX_PERIOD: usize = 256;
/// The fewest copies of a cycle in a row, the first one included. It decides for a cycle of 128 tokens or more.
pub const MIN_CYCLES: usize = 16;
/// The fewest tokens that the copies take together. 100 equal lines of 20 tokens stay below it.
pub const MIN_SPAN: usize = 2048;
/// MIN_SPAN for a cycle with fewer than MIN_VARIETY different tokens: zeros, padding, a rule, a tile map. 1,024 bytes of
/// "0x00, " (about 6,000 tokens) stay below it.
pub const MIN_NARROW_SPAN: usize = 8192;

/// A cycle that reached the limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolLoop {
    /// The length of the cycle in tokens.
    pub period: usize,
    /// The complete copies in a row.
    pub repeats: usize,
}

/// The exact cycles at the end of a token sequence. Its memory has a fixed size, and each token takes a fixed time.
pub struct CycleDetector {
    /// The last MAX_PERIOD tokens, two times: ring[at..at + MAX_PERIOD] is then always the oldest to the newest.
    ring: [i64; 2 * MAX_PERIOD],
    at: usize,
    /// For the token p back: how many tokens in a row are equal to the token p before them. The place is MAX_PERIOD - p.
    runs: [u32; MAX_PERIOD],
}

/// No token has this ID.
const EMPTY: i64 = i64::MIN;

impl Default for CycleDetector {
    fn default() -> Self {
        Self { ring: [EMPTY; 2 * MAX_PERIOD], at: 0, runs: [0; MAX_PERIOD] }
    }
}

impl CycleDetector {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Read one token. Some when the output ends with a cycle that reached the limits.
    pub fn observe(&mut self, token: i64) -> Option<ToolLoop> {
        for (run, past) in self.runs.iter_mut().zip(&self.ring[self.at..]) {
            *run = if *past == token { run.saturating_add(1) } else { 0 };
        }
        self.ring[self.at] = token;
        self.ring[self.at + MAX_PERIOD] = token;
        self.at = (self.at + 1) % MAX_PERIOD;
        let span = |period: usize| period + self.runs[MAX_PERIOD - period] as usize;
        // Each longer cycle that reaches the limits is a multiple of the shortest one, so it has the same tokens.
        let period = (1..=MAX_PERIOD).find(|&period| span(period) >= MIN_SPAN.max(MIN_CYCLES * period))?;
        let span = span(period);
        let newest = &self.ring[self.at..self.at + MAX_PERIOD];
        let narrow = is_narrow(newest[MAX_PERIOD - period..].iter().copied());
        (!narrow || span >= MIN_NARROW_SPAN).then_some(ToolLoop { period, repeats: span / period })
    }
}

/// The place of a held call in the output. Another value is another call, or a part of the call that went out.
pub type HeldCall = (usize, usize);

/// The detector of one reply. It starts again with each held call.
#[derive(Default)]
pub struct ToolLoopGuard {
    cycles: CycleDetector,
    held: Option<HeldCall>,
}

impl ToolLoopGuard {
    /// Read the token that led to this state. held is None when the output is not in a held call.
    pub fn observe(&mut self, held: Option<HeldCall>, token: i64) -> Option<ToolLoop> {
        if self.held != held {
            self.held = held;
            self.cycles.reset();
        }
        held?;
        self.cycles.observe(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thinking_loop::MIN_VARIETY;
    use proptest::prelude::*;

    /// The number of tokens until the first loop, and the loop.
    fn fires(tokens: &[i64]) -> Option<(usize, ToolLoop)> {
        let mut cycles = CycleDetector::default();
        tokens.iter().enumerate().find_map(|(i, &token)| cycles.observe(token).map(|found| (i + 1, found)))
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

    /// One token for each word, number, line end and other character, as a tokenizer of a model splits code.
    fn tokens(text: &str) -> Vec<i64> {
        let mut table = std::collections::HashMap::new();
        let words = text.char_indices().scan(None, |start: &mut Option<usize>, (at, c)| {
            let joins = c.is_alphabetic() && start.is_some_and(|s| text[s..at].chars().all(char::is_alphabetic));
            *start = if joins { *start } else { Some(at) };
            let next = text[at + c.len_utf8()..].chars().next();
            let ends = !(c.is_alphabetic() && next.is_some_and(char::is_alphabetic));
            Some(ends.then(|| &text[start.unwrap_or(at)..at + c.len_utf8()]))
        });
        words
            .flatten()
            .map(|word| {
                let next = table.len() as i64;
                *table.entry(word).or_insert(next)
            })
            .collect()
    }

    fn need(period: usize) -> usize {
        let span = if period < MIN_VARIETY { MIN_NARROW_SPAN } else { MIN_SPAN };
        span.max(period * MIN_CYCLES)
    }

    /// Issue #481: the model fills a Go slice in the argument of an edit call with one line, more than 1,800 times.
    #[test]
    fn the_go_slice_of_issue_481_stops_after_two_thousand_tokens() {
        let head =
            "[{\"path\":\"scan.go\",\"oldText\":\"var secret = 1\",\"newText\":\"var patterns = []*regexp.Regexp{\\n";
        let line = "\\t\\tregexp.MustCompile(`(?i)api[_-]?key\\\\s*[:=]`),\\n";
        let text = format!("{head}{}", line.repeat(1800));
        let (all, head, line) = (tokens(&text), tokens(head).len(), tokens(line).len());
        assert!((MIN_VARIETY..128).contains(&line), "{line}");
        let (at, found) = fires(&all).expect("the loop of the issue");
        assert_eq!(found, ToolLoop { period: line, repeats: MIN_SPAN / line });
        assert!(at <= head + MIN_SPAN && at * 15 < all.len(), "{at} of {}", all.len());
    }

    #[test]
    fn each_period_triggers_at_its_limit_and_not_before() {
        for p in 1..=MAX_PERIOD {
            assert_eq!(fires(&cycle(p, need(p) - 1)), None, "period {p}");
            let found = fires(&cycle(p, need(p))).unwrap_or_else(|| panic!("period {p} did not trigger"));
            assert_eq!(found, (need(p), ToolLoop { period: p, repeats: need(p) / p }), "period {p}");
        }
        // A longer cycle is out of reach.
        assert_eq!(fires(&cycle(MAX_PERIOD + 1, 40 * MAX_PERIOD)), None);
    }

    #[test]
    fn fifteen_copies_pass_and_the_sixteenth_triggers() {
        for period in [128, 129, 150, 200, 255, MAX_PERIOD] {
            let mut next = 0;
            let block = fresh(&mut next, period);
            let copies = |n: usize| {
                let mut next = 1_000_000;
                let around = fresh(&mut next, 300);
                [&around, block.repeat(n).as_slice(), &fresh(&mut next, 600)].concat()
            };
            assert_eq!(fires(&copies(MIN_CYCLES - 1)), None, "period {period}");
            let found = ToolLoop { period, repeats: MIN_CYCLES };
            assert_eq!(fires(&copies(MIN_CYCLES)), Some((300 + MIN_CYCLES * period, found)));
        }
    }

    #[test]
    fn short_cycles_have_a_much_higher_limit() {
        for period in 1..MIN_VARIETY {
            assert_eq!(fires(&cycle(period, MIN_NARROW_SPAN - 1)), None, "period {period}");
            assert!(fires(&cycle(period, MIN_NARROW_SPAN)).is_some(), "period {period}");
        }
        // Three different tokens stay narrow in a long cycle too: a row of a tile map.
        let row: Vec<i64> = (0..40).map(|i| [48, 44, 49][usize::from(i % 2 == 1) + 2 * usize::from(i == 20)]).collect();
        assert_eq!(fires(&row.repeat(MIN_NARROW_SPAN / 40)), None);
        assert!(fires(&row.repeat(MIN_NARROW_SPAN / 40 + 1)).is_some());
    }

    #[test]
    fn near_loops_that_are_not_contiguous_do_not_trigger() {
        for period in [8, 20, 50, 100] {
            let mut next = 0;
            let block = fresh(&mut next, period);
            // A counter in each line, and a new line after each 15 copies.
            let counted: Vec<i64> = (0..400).flat_map(|_| [block.clone(), fresh(&mut next, 1)].concat()).collect();
            assert_eq!(fires(&counted), None, "period {period}");
            let copies = (MIN_SPAN / period).min(MIN_CYCLES) - 1;
            let broken: Vec<i64> = (0..80).flat_map(|_| [block.repeat(copies), fresh(&mut next, 1)].concat()).collect();
            assert_eq!(fires(&broken), None, "period {period}");
        }
    }

    #[test]
    fn code_and_data_that_repeat_for_a_reason_do_not_trigger() {
        let numbered = |line: fn(usize) -> String, n: usize| (0..n).map(line).collect::<String>();
        let cases = [
            (
                "table tests",
                numbered(|i| format!("\t{{name: \"case {i}\", in: {i}, want: {}, err: nil}},\n", i * i), 400),
            ),
            ("JSON records", numbered(|i| format!("{{\"id\":{i},\"tags\":[],\"active\":true,\"parent\":null}},"), 500)),
            (
                "identity matrix",
                (0..32)
                    .map(|i| {
                        let row: Vec<&str> = (0..32).map(|j| if i == j { "1" } else { "0" }).collect();
                        format!("[{}],\n", row.join(", "))
                    })
                    .collect(),
            ),
            ("zero matrix", "[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],\n".repeat(64)),
            ("60 x 60 tile map", format!("[{}],\n", vec!["0"; 60].join(",")).repeat(60)),
            ("empty JSON objects", "{\"type\":\"empty\",\"value\":null},".repeat(100)),
            ("particles", "      <div class=\"particle\"></div>\n".repeat(100)),
            ("separator", format!("# {}\n", "=".repeat(400)).repeat(4)),
            ("blank image data", "0x00, ".repeat(1024)),
            ("match arms", numbered(|i| format!("        {i} => Some(Token::Reserved),\n"), 300)),
        ];
        for (name, text) in cases {
            let ids = tokens(&text);
            assert!(ids.len() > 300, "{name} {}", ids.len());
            assert_eq!(fires(&ids), None, "{name}");
        }
    }

    #[test]
    fn a_new_call_and_a_part_that_went_out_start_again() {
        let mut guard = ToolLoopGuard::default();
        let mut feed = |held: Option<HeldCall>, count: usize| {
            cycle(20, count).into_iter().filter_map(|token| guard.observe(held, token)).count()
        };
        let most = MIN_SPAN - 1;
        assert_eq!(feed(Some((0, 0)), most), 0);
        assert_eq!(feed(Some((1, 0)), most), 0, "the next call");
        assert_eq!(feed(Some((1, 1)), most), 0, "arguments went out");
        assert_eq!(feed(None, 10 * MIN_SPAN), 0, "no held call");
        assert_eq!(feed(Some((1, 1)), most), 0, "the call after answer text");
        assert_eq!(feed(Some((2, 1)), MIN_SPAN), 1);
    }

    #[test]
    fn the_state_has_a_fixed_size() {
        assert!(std::mem::size_of::<ToolLoopGuard>() <= 6 * 1024);
    }

    /// The first loop, read from the whole sequence each time.
    fn reference(tokens: &[i64]) -> Option<(usize, ToolLoop)> {
        (1..=tokens.len()).find_map(|end| {
            let seen = &tokens[..end];
            let found = (1..=MAX_PERIOD.min(end - 1)).find_map(|period| {
                let span = period + (period..end).rev().take_while(|&i| seen[i] == seen[i - period]).count();
                (span >= MIN_SPAN.max(MIN_CYCLES * period)).then_some((period, span))
            });
            let (period, span) = found?;
            let kinds: std::collections::HashSet<_> = seen[end - period..].iter().collect();
            let enough = kinds.len() >= MIN_VARIETY || span >= MIN_NARROW_SPAN;
            enough.then_some((end, ToolLoop { period, repeats: span / period }))
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        /// Random mixes of loops, near loops and new text give the same result as a plain reading of the sequence.
        #[test]
        fn the_detector_agrees_with_a_plain_reading(
            parts in prop::collection::vec((1usize..300, 1usize..3000, 0usize..80), 1..5),
            kinds in 1i64..40,
        ) {
            let (mut ids, mut next) = (vec![], 0);
            for (period, count, noise) in parts {
                for (i, token) in cycle(period, count).into_iter().enumerate() {
                    let new = noise > 0 && i % (noise + 1) == noise;
                    ids.push(if new { fresh(&mut next, 1)[0] } else { token % kinds });
                }
            }
            prop_assert_eq!(fires(&ids), reference(&ids));
        }

        #[test]
        fn random_text_never_triggers(ids in prop::collection::vec(0i64..12, 0..12_000)) {
            prop_assert_eq!(fires(&ids), None);
        }

        /// Any prefix, any cycle: the guard ends the call inside the limit, and a changed token starts the count again.
        #[test]
        fn a_loop_after_any_text_triggers_inside_its_limit(
            before in prop::collection::vec(0i64..64, 0..900),
            period in 1usize..=MAX_PERIOD,
            broken in any::<prop::sample::Index>(),
        ) {
            let looped = cycle(period, need(period));
            let at = fires(&[before.clone(), looped.clone()].concat()).map(|(at, _)| at);
            prop_assert!(at.is_some_and(|at| at <= before.len() + need(period)));
            let mut cut = looped;
            let place = period + broken.index(need(period) - period);
            cut[place] = -1;
            let clean: Vec<i64> = before.iter().map(|id| 200_000 + id).enumerate().map(|(i, id)| id + 64 * i as i64).collect();
            prop_assert_eq!(fires(&[clean, cut].concat()), None);
        }
    }
}
