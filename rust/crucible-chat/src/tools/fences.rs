//! Markdown code blocks in model text: can a line that starts here be outside each of them?
//! Two readings must agree. The strict one follows CommonMark for fences at the margin. The loose one also takes
//! indented fences, fences in lists and quotes, and a lone carriage return as a line end. A doubt thus keeps the text
//! as text. Each reading keeps only counts, so a long line or fence costs no memory.

#[derive(Clone, Copy, Debug)]
struct Fence {
    mark: char,
    run: usize,
    column: usize,
}

/// The place in a line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum At {
    /// Before the first text: indentation, quote marks and list markers.
    #[default]
    Lead,
    /// In the digits of a list marker.
    Digits,
    /// After a list marker, which needs white space next.
    Marker,
    /// In a run of fence characters.
    Run,
    /// After that run.
    Info,
    Text,
}

#[derive(Clone, Copy, Debug, Default)]
struct Line {
    at: At,
    column: usize,
    /// The lead holds more than spaces.
    lead: bool,
    /// The lead holds a list marker.
    item: bool,
    /// The lead holds a quote marker.
    quote: bool,
    mark: char,
    run: usize,
    /// Text that is not a space or a tab follows the run.
    info: bool,
    tick: bool,
    /// A carriage return that can belong to the line end.
    cr: bool,
}

#[derive(Clone, Copy, Debug)]
struct Reading {
    strict: bool,
    fence: Option<Fence>,
    line: Line,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Lines([Reading; 2]);

impl Default for Lines {
    fn default() -> Self {
        Lines([true, false].map(|strict| Reading { strict, fence: None, line: Line::default() }))
    }
}

impl Lines {
    pub(crate) fn push(&mut self, text: &str) {
        for reading in &mut self.0 {
            text.chars().for_each(|c| reading.push(c));
        }
    }

    /// The line is empty up to here, is not indented code, and no fence is open.
    pub(crate) fn free(&self) -> bool {
        self.0.iter().all(|reading| {
            let line = reading.line;
            reading.fence.is_none() && line.at == At::Lead && !line.lead && line.column <= 3 && !line.cr
        })
    }

    /// The text here is, or can be, in a code block or a quote. A fence that ends on this line is closed.
    pub(crate) fn example(&self) -> bool {
        let [strict, loose] = self.0;
        let fenced = |reading: Reading| {
            let line = reading.line;
            let ends = |open: Fence| line.at == At::Run && line.mark == open.mark && line.run >= open.run;
            reading.fence.is_some_and(|open| !ends(open))
        };
        let indented = strict.line.at == At::Lead && strict.line.column > 3;
        fenced(strict) || fenced(loose) || indented || loose.line.quote
    }

    /// Only white space stands before this place in its line.
    pub(crate) fn starts_line(&self) -> bool {
        self.0[0].line.at == At::Lead
    }
}

impl Reading {
    fn push(&mut self, c: char) {
        let cr = std::mem::take(&mut self.line.cr);
        if cr && c != '\n' {
            self.line.push('\r', self.strict);
        }
        match c {
            '\r' if self.strict => self.line.cr = true,
            '\n' | '\r' => self.end_line(),
            _ => self.line.push(c, self.strict),
        }
    }

    fn end_line(&mut self) {
        let line = std::mem::take(&mut self.line);
        if !matches!(line.at, At::Run | At::Info) {
            return;
        }
        let Line { mark, run, column, .. } = line;
        match self.fence {
            None if run >= 3 && !(mark == '`' && line.tick) && (!self.strict || column <= 3) => {
                self.fence = Some(Fence { mark, run, column });
            }
            Some(open) if open.mark == mark && run >= open.run && !line.info && !line.item => {
                let limit = if self.strict { 3 } else { open.column + 3 };
                self.fence = (column > limit).then_some(open);
            }
            _ => {}
        }
    }
}

impl Line {
    fn push(&mut self, c: char, strict: bool) {
        match self.at {
            At::Lead | At::Digits | At::Marker => self.push_lead(c, strict),
            At::Run if c == self.mark => self.run += 1,
            At::Run | At::Info => {
                self.at = At::Info;
                self.info |= !matches!(c, ' ' | '\t');
                self.tick |= c == '`';
            }
            At::Text => {}
        }
    }

    fn push_lead(&mut self, c: char, strict: bool) {
        let space = matches!(c, ' ' | '\t');
        self.at = match (self.at, c) {
            (At::Lead, '`' | '~') => {
                (self.mark, self.run) = (c, 1);
                At::Run
            }
            (At::Lead, _) if space => At::Lead,
            (At::Lead, '>') if !strict => {
                self.quote = true;
                At::Lead
            }
            (At::Lead, '-' | '*' | '+') if !strict => At::Marker,
            (At::Lead | At::Digits, '0'..='9') if !strict => At::Digits,
            (At::Digits, '.' | ')') => At::Marker,
            (At::Marker, _) if space => {
                self.item = true;
                At::Lead
            }
            _ => At::Text,
        };
        if self.at != At::Run {
            self.lead |= c != ' ' || self.item;
            self.column += if c == '\t' { 4 } else { 1 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Lines;
    use proptest::prelude::*;

    /// A plain reading of CommonMark 4.5 for fences at the margin: is the text after these lines in a code block?
    fn in_code(text: &str) -> bool {
        let mut open: Option<(char, usize)> = None;
        for line in text.split('\n').map(|line| line.strip_suffix('\r').unwrap_or(line)) {
            let inner = line.trim_start_matches(' ');
            let Some(mark) = inner.chars().next().filter(|c| "`~".contains(*c)) else { continue };
            let rest = inner.trim_start_matches(mark);
            let run = inner.len() - rest.len();
            if line.len() - inner.len() > 3 || run < 3 {
                continue;
            }
            match open {
                None if mark != '`' || !rest.contains('`') => open = Some((mark, run)),
                Some((m, n)) if m == mark && run >= n && rest.trim_matches([' ', '\t']).is_empty() => open = None,
                _ => {}
            }
        }
        open.is_some()
    }

    proptest! {
        #[test]
        fn a_free_line_is_never_in_a_code_block(
            parts in prop::collection::vec(prop::sample::select(vec![
                "\n", "\n", "\r\n", "\r", " ", "   ", "    ", "\t", "\u{a0}", "~", "~~~", "~~~~", "`", "```", "````", "x", "- ", "1. ", "> ",
            ]), 0..24),
            cut in any::<prop::sample::Index>(),
        ) {
            let text = format!("{}\n", parts.concat());
            let mut lines = Lines::default();
            lines.push(&text);
            prop_assert!(!(lines.free() && in_code(&text)), "{text:?}");
            let mut split = Lines::default();
            let at = text.char_indices().map(|(i, _)| i).nth(cut.index(text.chars().count())).unwrap();
            split.push(&text[..at]);
            split.push(&text[at..]);
            prop_assert_eq!(split.free(), lines.free());
        }
    }
}
