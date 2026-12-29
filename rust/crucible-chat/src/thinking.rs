//! server/thinking.py (ThinkSplitter: split generated thinking text from the answer) and server/think_budget.py
//! (ThinkCap: close a thinking block that runs too long).
use crate::{Error, Result};

pub const END: &str = "</think>";

/// thinking.ThinkSplitter.
#[derive(Clone, Debug)]
pub struct ThinkSplitter {
    pub enabled: bool,
    pub end: String,
    pub end_id: Option<u32>,
    pub thinking: bool,
    pending: String,
    pub reasoning: String,
    /// The answer text after the end tag, as returned.
    pub answer: String,
    started: bool,
    answer_started: bool,
    closed: bool,
}

impl ThinkSplitter {
    /// end: the close tag of the model family. end_id: its token ID; with an ID only that token ends the reasoning.
    pub fn new(enabled: bool, end: &str, end_id: Option<u32>) -> Self {
        ThinkSplitter {
            enabled,
            end: end.to_string(),
            end_id,
            thinking: enabled,
            pending: String::new(),
            reasoning: String::new(),
            answer: String::new(),
            started: false,
            answer_started: false,
            closed: false,
        }
    }

    /// DeepSeek replays leading reasoning newlines as content, not as a template separator.
    pub fn keep_reasoning_prefix(&mut self) {
        self.started = true;
    }

    /// (reasoning_delta, content_delta) for one piece of decoded text, the text of token if one is given.
    pub fn feed(&mut self, text: &str, token: Option<u32>) -> (String, String) {
        if self.closed {
            return (String::new(), String::new());
        }
        if !self.thinking {
            return (String::new(), self.answer_part(text));
        }
        let combined = format!("{}{}", self.pending, text);
        if let Some(end_id) = self.end_id {
            if token != Some(end_id) {
                self.pending.clear();
                return (self.reason(&combined), String::new());
            }
            // The end token's text can follow the held bytes of earlier tokens: split at its last tag.
            self.thinking = false;
            self.pending.clear();
            let Some(end) = combined.rfind(self.end.as_str()) else {
                return (self.reason(&combined), String::new());
            };
            let after = combined[end + self.end.len()..].to_string();
            return (self.reason(&combined[..end]), self.answer_part(&after));
        }
        if let Some(end) = combined.find(self.end.as_str()) {
            self.thinking = false;
            self.pending.clear();
            let after = combined[end + self.end.len()..].to_string();
            return (self.reason(&combined[..end]), self.answer_part(&after));
        }
        // Hold back a suffix that could start the end tag in the next piece.
        let keep = held(&combined, &self.end);
        self.pending = combined[keep..].to_string();
        (self.reason(&combined[..keep]), String::new())
    }

    /// The text held back while it could start the end tag (ThinkSplitter.pending).
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Text held at the end of generation: reasoning that never reached the end tag.
    pub fn flush(&mut self) -> (String, String) {
        if std::mem::replace(&mut self.closed, true) || !self.thinking {
            return (String::new(), String::new());
        }
        let text = std::mem::take(&mut self.pending);
        (self.reason(&text), String::new())
    }

    fn reason(&mut self, text: &str) -> String {
        let mut text = text;
        if !self.started {
            text = text.trim_start_matches('\n');
            self.started = !text.is_empty();
        }
        self.reasoning.push_str(text);
        text.to_string()
    }

    fn answer_part(&mut self, text: &str) -> String {
        let mut text = text;
        if self.enabled && !self.answer_started {
            // Strip newlines only, so an answer that starts with indented code keeps its indentation.
            text = text.trim_start_matches('\n');
            self.answer_started = !text.is_empty();
        }
        self.answer.push_str(text);
        text.to_string()
    }
}

/// The byte index where the held suffix starts: the longest suffix of fewer characters than the tag that starts it.
fn held(text: &str, tag: &str) -> usize {
    let limit = tag.chars().count().saturating_sub(1);
    let starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    for length in (1..=limit.min(starts.len())).rev() {
        let start = starts[starts.len() - length];
        if tag.starts_with(&text[start..]) {
            return start;
        }
    }
    text.len()
}

pub const QWEN_BUDGET_SENTENCE: &str =
    "Considering the limited time by the user, I have to give the solution based on the thinking directly now.";
pub const ROOM_FLOOR: i64 = 1024;
pub const ROOM_PERCENT: i64 = 15;
/// The floor takes at most this part (1/4) of max_tokens, so a short reply keeps 75% for its thinking.
pub const ROOM_FLOOR_PART: i64 = 4;
/// The end token and one answer token.
pub const ROOM_MIN: i64 = 2;
pub const MIN_THINKING_DEFAULT: i64 = 256;
pub const SKIPPED_BY: &str = "min_thinking_tokens";

/// think_budget.ThinkCap: the generated-token count at which the server closes the think block, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThinkCap {
    pub tokens: i64,
    pub by: &'static str,
}

/// The part of the auto room that also applies next to an explicit thinking budget: min(1024, max_tokens / 4), at
/// least 2. A client that asks for max_tokens - 1 thinking tokens still gets an answer.
pub fn room_floor(max_tokens: i64) -> i64 {
    (max_tokens / ROOM_FLOOR_PART).clamp(ROOM_MIN, ROOM_FLOOR)
}

/// answer_room: tokens of max_tokens kept for the answer. None is auto: the larger of room_floor and 15%; 0 is off.
pub fn answer_room(max_tokens: i64, setting: Option<i64>) -> i64 {
    match setting {
        // i128: Python ints do not overflow (max_tokens * 15 / 100 fits in i64 again).
        None => {
            room_floor(max_tokens).max(((i128::from(max_tokens) * i128::from(ROOM_PERCENT)).div_euclid(100)) as i64)
        }
        Some(room) => room,
    }
}

/// think_cap. budget: the request's thinking budget (None or 0: none). Auto keeps only room_floor next to a budget:
/// the 15% is a guess for a client that gave no number.
pub fn think_cap(max_tokens: i64, budget: Option<i64>, room_setting: Option<i64>) -> Option<ThinkCap> {
    let mut cap = budget.filter(|b| *b != 0).map(|b| ThinkCap { tokens: b, by: "max_thinking_tokens" });
    let room = match (room_setting, &cap) {
        (None, Some(_)) => room_floor(max_tokens),
        _ => answer_room(max_tokens, room_setting),
    };
    if room > 0 {
        let limit = max_tokens.saturating_sub(room).max(1);
        if cap.as_ref().is_none_or(|c| c.tokens > limit) {
            cap = Some(ThinkCap { tokens: limit, by: "answer_room" });
        }
    }
    cap
}

/// skips_thinking: the request is served with thinking off (no explicit budget, too little room before the close).
pub fn skips_thinking(max_tokens: i64, budget: Option<i64>, room_setting: Option<i64>, minimum: i64) -> bool {
    if minimum <= 0 || budget.is_some_and(|b| b != 0) {
        return false;
    }
    let room = answer_room(max_tokens, room_setting);
    room > 0 && i128::from(max_tokens) - i128::from(room) < i128::from(minimum)
}

/// close_ids: the token IDs of the forced close. encode: tokenizer.encode(text, add_special_tokens=False).ids of the
/// family's tokenizer; end_id: token_to_id(end_tag).
pub fn close_ids(
    encode: impl Fn(&str) -> Result<Vec<u32>>,
    end_tag: &str,
    end_id: Option<u32>,
    before: &str,
    after: &str,
) -> Result<Vec<u32>> {
    let Some(end) = end_id else { return Err(Error::Value(format!("The tokenizer has no {end_tag} token."))) };
    let mut ids = encode(&format!("\n\n{QWEN_BUDGET_SENTENCE}{before}"))?;
    ids.push(end);
    if !after.is_empty() {
        ids.extend(encode(after)?);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitter_holds_a_partial_end_tag() {
        let mut s = ThinkSplitter::new(true, END, None);
        assert_eq!(s.feed("\nabc</th", None), ("abc".into(), String::new()));
        assert_eq!(s.feed("ink>\n\nanswer", None), (String::new(), "answer".into()));
        assert_eq!(s.reasoning, "abc");
    }

    #[test]
    fn cap_rules() {
        assert_eq!(think_cap(4096, None, None), Some(ThinkCap { tokens: 3072, by: "answer_room" }));
        assert_eq!(think_cap(4096, Some(100), None), Some(ThinkCap { tokens: 100, by: "max_thinking_tokens" }));
        assert_eq!(think_cap(4096, None, Some(0)), None);
        assert!(skips_thinking(340, None, None, 256));
        assert!(!skips_thinking(341, None, None, 256));
        assert!(!skips_thinking(340, Some(50), None, 256));
    }

    /// The rules that docs/THINKING_GUARDS.md states, on every max_tokens of a short or moderate request.
    #[test]
    fn auto_room_never_starves_the_thinking_or_the_answer() {
        let mut last = 0;
        for max in 1..=32_768i64 {
            let room = answer_room(max, None);
            let cap = think_cap(max, None, None).unwrap().tokens;
            assert!(cap >= last && cap - last <= 1, "{max}: the cap grows by 0 or 1 token");
            last = cap;
            if max >= 8 {
                assert_eq!(cap + room, max, "{max}");
                assert!(cap * 4 >= max * 3, "{max}: thinking keeps 75%");
            }
            if max >= 3 {
                assert!(max - cap >= 2, "{max}: the end token and one answer token fit");
            }
            if max >= 6_827 {
                assert_eq!(room, max * 15 / 100, "{max}");
            }
        }
        assert_eq!(answer_room(1_048_576, None), 157_286);
    }

    #[test]
    fn auto_obeys_an_explicit_budget_up_to_the_floor() {
        for max in 1..=32_768i64 {
            let line = (max - room_floor(max)).max(1);
            for budget in [1, line - 1, line].into_iter().filter(|b| *b >= 1) {
                let want = ThinkCap { tokens: budget, by: "max_thinking_tokens" };
                assert_eq!(think_cap(max, Some(budget), None), Some(want), "{max}, {budget}");
            }
            for budget in [line + 1, max - 1, max, i64::MAX].into_iter().filter(|b| *b > line) {
                let want = ThinkCap { tokens: line, by: "answer_room" };
                assert_eq!(think_cap(max, Some(budget), None), Some(want), "{max}, {budget}");
            }
        }
        // A server that sets a fixed room keeps it next to a budget.
        assert_eq!(think_cap(4096, Some(4000), Some(2048)), Some(ThinkCap { tokens: 2048, by: "answer_room" }));
    }
}
