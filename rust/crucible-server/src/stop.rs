//! server/stop_sequences.py: hold possible stop prefixes so a stop sequence never leaks into the text.
use crate::error::ApiError;
use crucible_chat::Value;

pub const MAX_SEQUENCES: usize = 4;
pub const MAX_SEQUENCE_BYTES: usize = 4096;

/// validate_stop: () for None, else the tuple of nonempty strings.
pub fn validate_stop(value: Option<&Value>) -> Result<Vec<String>, ApiError> {
    validate_stop_with_max(value, MAX_SEQUENCES)
}

/// validate_stop for an API that takes more sequences than OpenAI's four.
pub fn validate_stop_with_max(value: Option<&Value>, max_sequences: usize) -> Result<Vec<String>, ApiError> {
    let values: Vec<Value> = match value {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::Str(s)) => vec![Value::Str(s.clone())],
        Some(Value::List(l)) if l.len() <= max_sequences => l.clone(),
        _ => {
            let most = if max_sequences == MAX_SEQUENCES { "four".to_string() } else { max_sequences.to_string() };
            return Err(ApiError::param(format!("stop must be text or a list of at most {most} strings."), "stop"));
        }
    };
    let mut out = vec![];
    for item in values {
        let Value::Str(s) = item else {
            return Err(ApiError::param("Each stop sequence must be nonempty text.", "stop"));
        };
        if s.is_empty() {
            return Err(ApiError::param("Each stop sequence must be nonempty text.", "stop"));
        }
        if crate::api::tainted_text(&s) {
            return Err(ApiError::param("Each stop sequence must contain valid UTF-8 text.", "stop"));
        }
        if s.len() > MAX_SEQUENCE_BYTES {
            return Err(ApiError::param("Each stop sequence must fit 4096 UTF-8 bytes.", "stop"));
        }
        out.push(s);
    }
    Ok(out)
}

fn prefix_table(pattern: &[char]) -> Vec<usize> {
    let mut table = vec![0; pattern.len()];
    let mut count = 0;
    for index in 1..pattern.len() {
        while count > 0 && pattern[index] != pattern[count] {
            count = table[count - 1];
        }
        if pattern[index] == pattern[count] {
            count += 1;
        }
        table[index] = count;
    }
    table
}

fn advance(pattern: &[char], table: &[usize], mut count: usize, c: char) -> usize {
    while count > 0 && c != pattern[count] {
        count = table[count - 1];
    }
    count + usize::from(c == pattern[count])
}

/// StopSequences: per-character KMP over every sequence; held text that could start a match.
#[derive(Clone, Debug)]
pub struct StopSequences {
    patterns: Vec<(Vec<char>, Vec<usize>)>,
    counts: Vec<usize>,
    pending: Vec<char>,
    pub stopped: bool,
    pub matched: Option<String>,
}

impl StopSequences {
    pub fn new(sequences: &[String]) -> StopSequences {
        let patterns: Vec<(Vec<char>, Vec<usize>)> = sequences
            .iter()
            .map(|s| {
                let p: Vec<char> = s.chars().collect();
                let t = prefix_table(&p);
                (p, t)
            })
            .collect();
        let counts = vec![0; patterns.len()];
        StopSequences { patterns, counts, pending: vec![], stopped: false, matched: None }
    }

    pub(crate) fn feed_owned(&mut self, text: String) -> String {
        if self.patterns.is_empty() && !self.stopped {
            text
        } else {
            self.feed(&text)
        }
    }

    pub fn feed(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.patterns.is_empty() {
            return text.to_string();
        }
        let mut value = self.pending.clone();
        let start = value.len();
        value.extend(text.chars());
        for index in start..value.len() {
            let c = value[index];
            for (i, (pattern, table)) in self.patterns.iter().enumerate() {
                // A count that reached the full pattern restarts from its table, as Python's advance would index
                // past the end; the full count only lives until the check below.
                let count = if self.counts[i] == pattern.len() { table[pattern.len() - 1] } else { self.counts[i] };
                self.counts[i] = advance(pattern, table, count, c);
            }
            let starts: Vec<usize> = self
                .patterns
                .iter()
                .zip(&self.counts)
                .filter(|((p, _), &count)| count == p.len())
                .map(|((p, _), _)| index + 1 - p.len())
                .collect();
            if let Some(&first) = starts.iter().min() {
                self.stopped = true;
                self.pending.clear();
                self.matched = self
                    .patterns
                    .iter()
                    .zip(&self.counts)
                    .find(|((p, _), &count)| count == p.len() && index + 1 - p.len() == first)
                    .map(|((p, _), _)| p.iter().collect());
                return value[..first].iter().collect();
            }
        }
        let held = self.counts.iter().copied().max().unwrap_or(0);
        if held > 0 {
            self.pending = value[value.len() - held..].to_vec();
            value[..value.len() - held].iter().collect()
        } else {
            self.pending.clear();
            value.iter().collect()
        }
    }

    pub fn flush(&mut self) -> String {
        // A later feed cannot retract a prefix that the caller has already received.
        self.counts.fill(0);
        std::mem::take(&mut self.pending).into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn flushed_segments_never_match_across_a_boundary(segments in prop::collection::vec("[水🍏ab]{0,9}", 1..15)) {
            let stop = "水🍏";
            let mut filter = StopSequences::new(&[stop.into()]);
            for segment in segments {
                let mut visible = String::new();
                for c in segment.chars() {
                    visible += &filter.feed_owned(c.to_string());
                }
                visible += &filter.flush();
                let expected = segment.split_once(stop);
                prop_assert_eq!(visible, expected.map_or(segment.as_str(), |(s, _)| s));
                prop_assert_eq!(filter.stopped, expected.is_some());
                if filter.stopped {
                    prop_assert!(filter.feed_owned(segment).is_empty());
                    break;
                }
            }
        }
    }

    proptest! {
        #[test]
        fn partitions_match_first_complete_stop(
            text in "[ab水🦀]{0,48}",
            mut stops in prop::collection::vec("[ab水🦀]{1,6}", 0..3),
            suffix in "[ab水🦀]{1,3}",
            cuts in prop::collection::vec(0usize..49, 0..16),
        ) {
            stops.extend([format!("a{suffix}"), suffix]);
            // Earliest end wins. For simultaneous matches the longest removes the most text.
            let found = stops.iter().filter_map(|s| text.find(s).map(|at| (at + s.len(), at, s))).min();
            let visible = &text[..found.map_or(text.len(), |(_, at, _)| at)];
            let expected = found.map(|(_, _, s)| s);
            let mut offsets: Vec<_> = text.char_indices().map(|(i, _)| i).collect();
            offsets.push(text.len());
            let mut random: Vec<_> = cuts.iter().map(|i| offsets[i % offsets.len()]).collect();
            random.sort_unstable();
            for split in [vec![], random, offsets] {
                let mut filter = StopSequences::new(&stops);
                let mut output = String::new();
                let mut start = 0;
                for end in split.into_iter().chain([text.len()]) {
                    output.push_str(&filter.feed(&text[start..end]));
                    prop_assert!(visible.starts_with(&output));
                    prop_assert_eq!(filter.stopped, found.is_some_and(|(pos, _, _)| pos <= end));
                    start = end;
                }
                output.push_str(&filter.flush());
                prop_assert_eq!(output, visible);
                prop_assert_eq!(filter.matched.as_ref(), expected);
                prop_assert!(filter.flush().is_empty());
            }
        }
    }

    #[test]
    fn stop_holds_and_cuts() {
        let mut s = StopSequences::new(&["-STOP-".into()]);
        assert_eq!(s.feed("prefix-ST"), "prefix");
        assert_eq!(s.feed("OP-tail"), "");
        assert!(s.stopped);
        assert_eq!(s.matched.as_deref(), Some("-STOP-"));
    }

    #[test]
    fn flush_releases_the_partial_match() {
        let mut filter = StopSequences::new(&["水a".into()]);
        assert_eq!(filter.feed("水"), "");
        assert_eq!(filter.flush(), "水");
        assert_eq!(filter.feed("a"), "a");
        assert!(!filter.stopped);
    }
}
