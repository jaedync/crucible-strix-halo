//! The tags of the spaced DSML markup: probes at a byte offset, control-token markers, and the scan for the next
//! structural tag.
use crate::pystr;

pub(super) const MARK: &str = "<\u{ff5c}DSML\u{ff5c}";
pub(super) const MARK_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}";
pub(super) const BLOCK_NAMES: [&str; 3] = ["calls", "tool_calls", "function_calls"];
pub(super) const BLOCK_OPEN_TAILS: [&str; 3] = ["calls>", "tool_calls>", "function_calls>"];
pub(super) const MAX_ATTR_NAME_CHARS: usize = 256;
const MAX_TAG_SPACE: usize = 64;
// Maximum byte length of `</｜DSML｜\s?parameter>` (12 + 4-byte Unicode space + 10 = 26).
pub(super) const PARAM_CLOSE_LOOKBACK: usize = MARK_CLOSE.len() + 4 + "parameter>".len();

pub(super) fn floor_char_boundary(s: &str, i: usize) -> usize {
    let mut pos = i.min(s.len());
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Scan a quoted DSML attribute value (`name="..."`), rejecting structural delimiters and newlines
/// and enforcing [`MAX_ATTR_NAME_CHARS`] Unicode scalar values so malformed tags fail fast instead
/// of stalling on `Probe::More`.
fn scan_attr_name(t: &str, start: usize, allow_empty: bool) -> Probe<(usize, &str)> {
    let mut chars = 0usize;
    for (off, ch) in t[start..].char_indices() {
        if ch == '"' {
            if off == 0 && !allow_empty {
                return Probe::No;
            }
            return Probe::Ok((start + off, &t[start..start + off]));
        }
        if matches!(ch, '<' | '>' | '\r' | '\n') {
            return Probe::No;
        }
        chars += 1;
        if chars > MAX_ATTR_NAME_CHARS {
            return Probe::No;
        }
    }
    Probe::More
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvokeHead {
    pub span: Span,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamHead {
    pub start: usize,
    pub end: usize,
    pub name: String,
    pub is_string: bool,
    pub tag: ParamTag,
}

/// How a parameter tag gives the type of its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamTag {
    /// The form of the template: `string="true"` or `string="false"`.
    Typed,
    /// No string attribute.
    Untyped,
    /// A colon in place of the attribute and the ">", as in JSON.
    Colon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Got {
    Ok,
    No,
    More,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Step {
    got: Got,
    at: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Probe<T> {
    Ok(T),
    No,
    More,
}

fn first_space_len(s: &str, at: usize) -> usize {
    s.get(at..).and_then(|rest| rest.chars().next()).filter(|&c| pystr::is_space(c)).map_or(0, char::len_utf8)
}

pub(super) fn skip_spaces(s: &str, mut at: usize) -> Option<usize> {
    let start = at;
    while let Some(ch) = s.get(at..).and_then(|r| r.chars().next()) {
        if !pystr::is_space(ch) {
            break;
        }
        at += ch.len_utf8();
        if at - start > MAX_TAG_SPACE {
            return None;
        }
    }
    Some(at)
}

pub(super) fn mark_at(s: &str, i: usize, close: bool) -> Option<usize> {
    let m = if close { MARK_CLOSE } else { MARK };
    s.get(i..)?.starts_with(m).then_some(i + m.len())
}

pub(super) fn spaced_word(s: &str, at: usize, names: &[&str]) -> Option<usize> {
    let sp = first_space_len(s, at);
    let starts = if sp > 0 { [at + sp, at] } else { [at, at] };
    let count = if sp > 0 { 2 } else { 1 };
    for &from in &starts[..count] {
        if let Some(rest) = s.get(from..) {
            for &name in names {
                if rest.starts_with(name) {
                    return Some(from + name.len());
                }
            }
        }
    }
    None
}

fn word_step(t: &str, at: usize, w: &str) -> Step {
    let have = &t[at..];
    if have.starts_with(w) {
        return Step { got: Got::Ok, at: at + w.len() };
    }
    if have.len() < w.len() && w.starts_with(have) {
        Step { got: Got::More, at: 0 }
    } else {
        Step { got: Got::No, at: 0 }
    }
}

fn spaced_step(t: &str, at: usize, names: &[&str]) -> Step {
    if at >= t.len() {
        return Step { got: Got::More, at: 0 };
    }
    let sp = first_space_len(t, at);
    let mut more = false;
    for &name in names {
        let st = word_step(t, at + sp, name);
        if st.got == Got::Ok {
            return st;
        }
        more |= st.got == Got::More;
    }
    if sp > 0 {
        for &name in names {
            let st = word_step(t, at, name);
            if st.got == Got::Ok {
                return st;
            }
        }
    }
    Step { got: if more { Got::More } else { Got::No }, at: 0 }
}

fn spaced_char(t: &str, at: usize, plus: bool, c: u8) -> Step {
    let Some(sp) = skip_spaces(t, at) else {
        return Step { got: Got::No, at: 0 };
    };
    if sp >= t.len() {
        return Step { got: Got::More, at: 0 };
    }
    if plus && sp == at {
        return Step { got: Got::No, at: 0 };
    }
    if t.as_bytes()[sp] == c {
        Step { got: Got::Ok, at: sp + 1 }
    } else {
        Step { got: Got::No, at: 0 }
    }
}

fn spaced_then(t: &str, at: usize, w: &str) -> Step {
    let Some(sp) = skip_spaces(t, at) else {
        return Step { got: Got::No, at: 0 };
    };
    if sp >= t.len() {
        return Step { got: Got::More, at: 0 };
    }
    if sp == at {
        return Step { got: Got::No, at: 0 };
    }
    word_step(t, sp, w)
}

/// Find the first `<｜DSML｜\s?(calls|tool_calls|function_calls)>` (or `</...>` when `close`) in `s[from..to]`.
pub fn block_tag(s: &str, from: usize, to: usize, close: bool) -> Option<Span> {
    if from > to || to > s.len() || !s.is_char_boundary(from) || !s.is_char_boundary(to) {
        return None;
    }
    let t = &s[..to];
    let mark = if close { MARK_CLOSE } else { MARK };
    let mut i = from;
    while let Some(rel) = t[i..].find(mark) {
        let p = i + rel;
        let after_mark = mark_at(t, p, close)?;
        if let Some(end_name) = spaced_word(t, after_mark, &BLOCK_NAMES) {
            if t.as_bytes().get(end_name) == Some(&b'>') {
                return Some(Span { start: p, end: end_name + 1 });
            }
        }
        i = p + mark.len();
    }
    None
}

/// Probe `<｜DSML｜\s?(calls|tool_calls|function_calls)>` (or closing tag) at exact byte offset `p`.
pub(crate) fn block_tag_at(t: &str, p: usize, close: bool) -> Probe<Span> {
    let Some(after_mark) = mark_at(t, p, close) else { return Probe::No };
    let st = spaced_step(t, after_mark, &BLOCK_OPEN_TAILS);
    match st.got {
        Got::Ok => Probe::Ok(Span { start: p, end: st.at }),
        Got::More => Probe::More,
        Got::No => Probe::No,
    }
}

/// Probe `<｜DSML｜\s?invoke\s+name="([^"]*)"\s*>` at exact byte offset `p`.
pub(crate) fn invoke_at(t: &str, p: usize) -> Probe<InvokeHead> {
    let Some(n) = mark_at(t, p, false) else { return Probe::No };
    let e = spaced_step(t, n, &["invoke"]);
    if e.got != Got::Ok {
        return if e.got == Got::More { Probe::More } else { Probe::No };
    }
    let q = spaced_then(t, e.at, "name=\"");
    if q.got != Got::Ok {
        return if q.got == Got::More { Probe::More } else { Probe::No };
    }
    let (close, name) = match scan_attr_name(t, q.at, false) {
        Probe::Ok(found) => found,
        Probe::More => return Probe::More,
        Probe::No => return Probe::No,
    };
    let gt = spaced_char(t, close + 1, false, b'>');
    if gt.got != Got::Ok {
        return if gt.got == Got::More { Probe::More } else { Probe::No };
    }
    Probe::Ok(InvokeHead { span: Span { start: p, end: gt.at }, name: name.to_string() })
}

/// Probe `</｜DSML｜\s?invoke>` at exact byte offset `p`.
pub(crate) fn invoke_end_at(t: &str, p: usize) -> Probe<Span> {
    let Some(n) = mark_at(t, p, true) else { return Probe::No };
    let st = spaced_step(t, n, &["invoke>"]);
    match st.got {
        Got::Ok => Probe::Ok(Span { start: p, end: st.at }),
        Got::More => Probe::More,
        Got::No => Probe::No,
    }
}

/// Probe `<｜DSML｜\s?parameter\s+name="([^"]*)"\s+string="(true|false)"\s*>` at exact byte offset `p`.
/// respelled: the tag can also lack the string attribute, or have a colon in place of it and the ">".
pub(crate) fn param_head_at(t: &str, p: usize, respelled: bool) -> Probe<ParamHead> {
    let Some(n) = mark_at(t, p, false) else { return Probe::No };
    let e = spaced_step(t, n, &["parameter"]);
    if e.got != Got::Ok {
        return if e.got == Got::More { Probe::More } else { Probe::No };
    }
    let q = spaced_then(t, e.at, "name=\"");
    if q.got != Got::Ok {
        return if q.got == Got::More { Probe::More } else { Probe::No };
    }
    let (close, name) = match scan_attr_name(t, q.at, false) {
        Probe::Ok(found) => found,
        Probe::More => return Probe::More,
        Probe::No => return Probe::No,
    };
    let v = spaced_then(t, close + 1, "string=\"");
    if respelled && v.got == Got::No {
        for (end, tag) in [(b'>', ParamTag::Untyped), (b':', ParamTag::Colon)] {
            let step = spaced_char(t, close + 1, false, end);
            if step.got == Got::Ok {
                return Probe::Ok(ParamHead { start: p, end: step.at, name: name.to_string(), is_string: false, tag });
            }
        }
    }
    if v.got != Got::Ok {
        return if v.got == Got::More { Probe::More } else { Probe::No };
    }
    let yes = word_step(t, v.at, "true\"");
    let no = word_step(t, v.at, "false\"");
    let flag = if yes.got == Got::Ok {
        yes
    } else if no.got == Got::Ok {
        no
    } else if yes.got == Got::More || no.got == Got::More {
        return Probe::More;
    } else {
        return Probe::No;
    };
    let gt = spaced_char(t, flag.at, false, b'>');
    if gt.got != Got::Ok {
        return if gt.got == Got::More { Probe::More } else { Probe::No };
    }
    let is_string = yes.got == Got::Ok;
    Probe::Ok(ParamHead { start: p, end: gt.at, name: name.to_string(), is_string, tag: ParamTag::Typed })
}

/// A token stream gives the absolute byte offsets of the DSML and thinking-end controls.
/// Text-only input has no offsets and matches tags by spelling, as in Recipe 0.2.
#[derive(Clone, Copy, Default)]
pub(crate) struct Markers<'a> {
    pub(super) controls: Option<&'a [usize]>,
    pub(super) base: usize,
    /// Parameter tags can be respelled (param_head_at).
    pub(super) respelled: bool,
}

impl Markers<'_> {
    pub(crate) fn at(self, index: usize) -> bool {
        self.controls.is_none_or(|controls| controls.binary_search(&(self.base + index)).is_ok())
    }

    pub(crate) fn respelled(self) -> Self {
        Self { respelled: true, ..self }
    }

    pub(super) fn after(self, count: usize) -> Self {
        Self { base: self.base + count, ..self }
    }
}

/// Find the first `</｜DSML｜\s?parameter>` in `t[from..]`.
pub fn param_close(t: &str, from: usize) -> Option<Span> {
    marked_param_close(t, from, Markers::default())
}

pub(super) fn marked_param_close(t: &str, from: usize, markers: Markers<'_>) -> Option<Span> {
    if from > t.len() || !t.is_char_boundary(from) {
        return None;
    }
    let mut i = from;
    while let Some(rel) = t[i..].find(MARK_CLOSE) {
        let p = i + rel;
        let after_mark = mark_at(t, p, true)?;
        if markers.at(p + 2) {
            if let Some(end) = spaced_word(t, after_mark, &["parameter>"]) {
                return Some(Span { start: p, end });
            }
        }
        i = p + MARK_CLOSE.len();
    }
    None
}

/// Byte length of the longest proper prefix of `tag` that `text` ends with.
pub fn partial_suffix(text: &str, tag: &str) -> usize {
    let cap = tag.len().saturating_sub(1).min(text.len());
    for k in (1..=cap).rev() {
        let start = text.len() - k;
        if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
            return k;
        }
    }
    0
}

/// Byte length of the partial opening tag and any newlines that can precede it.
pub fn hold_block_open(text: &str) -> usize {
    let marker = text
        .rfind('<')
        .filter(|&at| MARK.starts_with(&text[at..]) || matches!(block_tag_at(text, at, false), Probe::More));
    text.len() - text[..marker.unwrap_or(text.len())].trim_end_matches('\n').len()
}

#[derive(Clone, Debug)]
pub(super) enum BlockEvent {
    InvokeOpen(InvokeHead),
    InvokeClose(Span),
    ParamOpen(ParamHead),
    BlockClose(Span),
}

/// Probe a structural DSML tag starting at exact byte offset `p` (where `text[p..]` begins with `<`).
pub(super) fn probe_structural_at(text: &str, p: usize, markers: Markers<'_>) -> Probe<BlockEvent> {
    let rest = &text[p..];
    if (rest.starts_with(MARK) && !markers.at(p + 1)) || (rest.starts_with(MARK_CLOSE) && !markers.at(p + 2)) {
        return Probe::No;
    }
    if rest.starts_with(MARK_CLOSE) {
        match invoke_end_at(text, p) {
            Probe::Ok(span) => return Probe::Ok(BlockEvent::InvokeClose(span)),
            Probe::More => return Probe::More,
            Probe::No => {}
        }
        match block_tag_at(text, p, true) {
            Probe::Ok(span) => return Probe::Ok(BlockEvent::BlockClose(span)),
            Probe::More => return Probe::More,
            Probe::No => return Probe::No,
        }
    }
    if rest.starts_with(MARK) {
        match invoke_at(text, p) {
            Probe::Ok(head) => return Probe::Ok(BlockEvent::InvokeOpen(head)),
            Probe::More => return Probe::More,
            Probe::No => {}
        }
        match param_head_at(text, p, markers.respelled) {
            Probe::Ok(head) => return Probe::Ok(BlockEvent::ParamOpen(head)),
            Probe::More => return Probe::More,
            Probe::No => return Probe::No,
        }
    }
    if MARK.starts_with(rest) || MARK_CLOSE.starts_with(rest) {
        Probe::More
    } else {
        Probe::No
    }
}

/// Scan `text[from..]` for the next structural tag outside a parameter value.
/// Returns `(Some((event, pos)), pos)` on a complete tag, or `(None, resume_at)` when waiting on a
/// partial tag at `resume_at` or at `text.len()` on EOF (preventing O(N^2) rescans).
pub(super) fn next_structural_event_resume(text: &str, from: usize, markers: Markers<'_>) -> (Option<(BlockEvent, usize)>, usize) {
    let mut i = from;
    while i < text.len() {
        let Some(rel) = text[i..].find('<') else {
            return (None, text.len());
        };
        let p = i + rel;
        match probe_structural_at(text, p, markers) {
            Probe::Ok(ev) => return (Some((ev, p)), p),
            Probe::More => return (None, p),
            Probe::No => {
                let rest = &text[p..];
                if rest.starts_with(MARK_CLOSE) {
                    i = p + MARK_CLOSE.len();
                } else if rest.starts_with(MARK) {
                    i = p + MARK.len();
                } else {
                    i = p + 1;
                }
            }
        }
    }
    (None, text.len())
}

/// Scan `text[from..]` for the next structural tag outside a parameter value.
pub(super) fn next_structural_event(text: &str, from: usize, markers: Markers<'_>) -> Option<(BlockEvent, usize)> {
    next_structural_event_resume(text, from, markers).0
}
