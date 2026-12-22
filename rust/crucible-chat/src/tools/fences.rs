//! Markdown code blocks in model text: can a line that starts here be outside each of them?
//! Two readings must agree. The strict one follows CommonMark for fences at the margin. The loose one also takes
//! indented fences and fences in lists and quotes. A doubt thus keeps the text as text.
use crate::pystr::{is_space, rstrip};

/// The bytes of a line that a fence and its indentation can need.
const LINE: usize = 256;

#[derive(Clone, Copy, Debug)]
struct Fence {
    mark: char,
    run: usize,
    column: usize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Lines {
    line: String,
    /// Text that is not white space follows the kept bytes of the line.
    more: bool,
    strict: Option<Fence>,
    loose: Option<Fence>,
}

impl Lines {
    pub(crate) fn push(&mut self, text: &str) {
        for part in text.split_inclusive('\n') {
            let kept = part.floor_char_boundary(LINE.saturating_sub(self.line.len()));
            self.line.push_str(&part[..kept]);
            self.more |= !part[kept..].chars().all(is_space);
            if part.ends_with('\n') {
                step(&mut self.strict, &self.line, self.more, true);
                step(&mut self.loose, &self.line, self.more, false);
                self.line.clear();
                self.more = false;
            }
        }
    }

    /// The line is empty up to here, is not indented code, and no fence is open.
    pub(crate) fn free(&self) -> bool {
        self.strict.is_none()
            && self.loose.is_none()
            && !self.more
            && self.line.len() <= 3
            && self.line.bytes().all(|b| b == b' ')
    }
}

fn after_list_marker(text: &str) -> Option<&str> {
    let digits = text.trim_start_matches(|c: char| c.is_ascii_digit());
    let rest =
        if digits.len() < text.len() { digits.strip_prefix(['.', ')']) } else { text.strip_prefix(['-', '*', '+']) };
    rest.filter(|rest| rest.starts_with([' ', '\t']))
}

fn step(fence: &mut Option<Fence>, line: &str, more: bool, strict: bool) {
    let line = rstrip(line);
    let lead = |text| str::trim_start_matches(text, |c| matches!(c, ' ' | '\t') || (!strict && c == '>'));
    let mut inner = lead(line);
    while let Some(rest) = after_list_marker(inner).filter(|_| !strict && fence.is_none()) {
        inner = lead(rest);
    }
    let Some(mark) = inner.chars().next().filter(|c| matches!(c, '`' | '~')) else { return };
    let column: usize = line[..line.len() - inner.len()].chars().map(|c| if c == '\t' { 4 } else { 1 }).sum();
    let info = inner.trim_start_matches(mark);
    let run = inner.len() - info.len();
    match *fence {
        None if run >= 3 && !(mark == '`' && info.contains('`')) && (!strict || column <= 3) => {
            *fence = Some(Fence { mark, run, column });
        }
        Some(open) if open.mark == mark && run >= open.run && info.is_empty() && !more => {
            let limit = if strict { 3 } else { open.column + 3 };
            *fence = (column > limit).then_some(open);
        }
        _ => {}
    }
}
