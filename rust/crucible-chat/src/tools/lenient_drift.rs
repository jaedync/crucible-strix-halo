//! The second reading of a call in lenient.rs, for tags with small faults: white space before the ">" of an end tag,
//! quotes or white space around a name, and (in lenient_dsml.rs) the DSML attribute forms.
//! It runs only for a call that the first reading refuses. So a value that shows such tags as data stays whole in each
//! call that has the template's tags. Each reading here gives the call in the template's form to the parser of the family.
//! A strict tool, a grammar and an unknown function name refuse these calls. So does an example: a call in a code block,
//! in a quote, or in a line of prose.
use super::super::super::frame::{
    space_end, strict_parameters, END, FUNCTION_CLOSE, FUNCTION_OPEN, INVOKE_START, PARAMETER_CLOSE, PARAMETER_OPEN,
    START,
};
use super::super::super::hy4::{
    self, ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END,
};
use super::super::super::hy4_frame;
use super::super::super::schema::WorkBudget;
use super::super::super::{malformed, ToolResult};
use super::super::{Flavor, ToolOutput};
use super::{cut, named_tag, named_tag_grows, re, End, Form, Scan, Step};
use crate::deepseekv41::dsml::respell::last_block_close;
use crate::glm5next::{self, ARG_KEY_START, ARG_VALUE_START};
use crate::pyjson;
use crate::pystr;
use crate::value::Value;
use regex::Regex;
use std::sync::LazyLock;

/// An argument key with white space or a quote at an end.
static LOOSE_KEY: LazyLock<Regex> =
    LazyLock::new(|| re(r#"<arg_key(?::opensource)?>[\s"']|[\s"']</arg_key(?::opensource)?>"#));

/// An end tag that can have white space before its ">".
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Spaced {
    /// The index after the tag.
    At(usize),
    /// The text ends in the tag.
    Grows,
    No,
}

/// The tag without its ">".
pub(super) fn stem(tag: &str) -> &str {
    &tag[..tag.len() - 1]
}

pub(super) fn spaced(text: &str, at: usize, tag: &str) -> Spaced {
    let rest = &text[at..];
    if !rest.starts_with(stem(tag)) {
        return if tag.starts_with(rest) { Spaced::Grows } else { Spaced::No };
    }
    let close = space_end(text, at + tag.len() - 1);
    match text[close..].chars().next() {
        Some('>') => Spaced::At(close + 1),
        Some(_) => Spaced::No,
        None => Spaced::Grows,
    }
}

/// The index of the first call end tag that has white space in it.
pub(super) fn spaced_end(text: &str) -> Option<usize> {
    let mut ends = text.match_indices(stem(END)).map(|(at, _)| at);
    ends.find(|&at| matches!(spaced(text, at, END), Spaced::At(next) if next - at > END.len()))
}

/// The name between the quotes, if both quotes are the same.
pub(super) fn unquoted(name: &str) -> Option<&str> {
    let quote = name.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let bare = pystr::strip(name[1..].strip_suffix(quote)?);
    (!bare.is_empty() && !bare.contains(['"', '\''])).then_some(bare)
}

/// The name that a tag means: an advertised name as it stands, else the name without the white space and the quotes.
pub(super) fn known_name(raw: &str, known: impl Fn(&str) -> bool) -> &str {
    let plain = pystr::strip(raw);
    [raw, plain].into_iter().find(|name| known(name)).unwrap_or(unquoted(plain).unwrap_or(plain))
}

/// The end tag of a value: (its index, the index after it). A tag with white space in it counts only where the text
/// after it goes on with the tags of the call. Else it is data. A second end tag directly after it can be a copy, so the
/// value ends at the first, and the caller refuses the second.
fn value_end(text: &str, from: usize, tag: &str, follows: impl Fn(usize) -> bool) -> Option<(usize, usize)> {
    for (i, _) in text[from..].match_indices(stem(tag)) {
        let at = from + i;
        let Spaced::At(next) = spaced(text, at, tag) else { continue };
        let after = space_end(text, next);
        if next - at == tag.len() || follows(after) {
            return Some((at, next));
        }
        match spaced(text, after, tag) {
            Spaced::At(_) => return Some((at, next)),
            Spaced::Grows => return None,
            Spaced::No => {}
        }
    }
    None
}

/// One text is the start of the other.
fn overlaps(rest: &str, tag: &str) -> bool {
    rest.starts_with(tag) || tag.starts_with(rest)
}

/// How a call ends.
enum Ends {
    /// With its end tag. The index after it.
    Tag(usize),
    /// Without its end tag, where the next tag starts.
    Next(usize),
    /// Only end tags can follow, but the text ends.
    Text,
}

/// The reason that a reading has no call.
enum Miss {
    /// More text can complete the call.
    Open,
    Off,
}

/// A call in the template's form, without its end tag.
type Reading = Result<(String, Ends), Miss>;

fn miss(open: bool) -> ToolResult<Reading> {
    Ok(Err(if open { Miss::Open } else { Miss::Off }))
}

/// The argument tags of a family. next: a tag that can follow a call without its end tag.
struct Tags {
    key: &'static str,
    key_end: &'static str,
    value: &'static str,
    value_end: &'static str,
    end: &'static str,
    next: &'static str,
}

const GLM: Tags = Tags {
    key: ARG_KEY_START,
    key_end: "</arg_key>",
    value: ARG_VALUE_START,
    value_end: "</arg_value>",
    end: END,
    next: START,
};
const HY4: Tags =
    Tags { key: ARG_KEY, key_end: ARG_KEY_END, value: ARG_VALUE, value_end: ARG_VALUE_END, end: CALL_END, next: CALL };

impl ToolOutput {
    /// The second reading of the call at text[at..], which the first refused with code.
    pub(super) fn read_drift(&self, text: &str, at: usize, end: End, code: &'static str) -> ToolResult<Step> {
        if self.lenient.exact || text[at..].starts_with(INVOKE_START) {
            return Ok(Step::Broken(code));
        }
        let mut template = false;
        let step = match self.flavor {
            Flavor::DeepseekV41 => self.drift_dsml(text, end)?,
            Flavor::Hy4 => self.drift_hy4(text, at, end, &mut template)?,
            _ => self.drift_tags(text, at + START.len(), end)?,
        };
        Ok(match step {
            Step::Wait => Step::Wait,
            Step::Calls { .. } if template => step,
            Step::Calls { calls, soft, end: stop } if !soft.contains(&"unknown_function") => {
                match self.is_example(text, stop, end) {
                    None => Step::Wait,
                    Some(true) => Step::Example(stop - at),
                    Some(false) => Step::Calls { calls, soft, end: stop },
                }
            }
            _ => Step::Broken(code),
        })
    }

    /// The call that ends at text[..stop] is an example: it is in a code block or a quote, or its line has other text after
    /// it. More calls can come between, so that a line of calls has one result. None: the text after it decides.
    fn is_example(&self, text: &str, stop: usize, end: End) -> Option<bool> {
        let mut lines = self.lenient.lines;
        if self.flavor == Flavor::DeepseekV41 {
            // The content does not have this white space yet.
            lines.push(self.lenient.gap.as_ref().map_or("", |gap| &gap.text));
            lines.push(&"\n".repeat(text.len() - text.trim_start_matches('\n').len()));
        }
        if lines.example() {
            return Some(true);
        }
        let rest = &text[stop..];
        let line = rest.split(['\r', '\n']).next().unwrap_or("");
        let after = pystr::lstrip(line);
        let open = end == End::Unknown && line.len() == rest.len();
        let marker = match self.flavor {
            Flavor::DeepseekV41 => "<｜DSML｜",
            Flavor::Hy4 => CALLS,
            _ => START,
        };
        if open && overlaps(after, marker) {
            return None;
        }
        let last = if after.starts_with(marker) { self.last_call_end(line) } else { Some(0) };
        let text = last.map_or("", |last| &line[last..]);
        // A call that starts on this line and ends on a later one is no text of the line.
        Some(!pystr::strip(text.split(marker).next().unwrap_or("")).is_empty())
    }

    /// The index after the last end tag of a call in line.
    fn last_call_end(&self, line: &str) -> Option<usize> {
        let tag = match self.flavor {
            Flavor::DeepseekV41 => return last_block_close(line),
            Flavor::Hy4 => CALLS_END,
            _ => END,
        };
        line.rmatch_indices(stem(tag)).find_map(|(at, _)| match spaced(line, at, tag) {
            Spaced::At(next) => Some(next),
            _ => None,
        })
    }

    /// Refuse a call with an argument key that only the second reading can repair.
    pub(super) fn exact_keys(&self, block: &str, call: Value) -> ToolResult<Value> {
        if !LOOSE_KEY.is_match(block) {
            return Ok(call);
        }
        let text =
            |key: &str| call.get("function").and_then(|f| f.get(key)).and_then(Value::as_str).unwrap_or_default();
        let values = pyjson::loads(text("arguments")).unwrap_or(Value::Null);
        let properties = self.properties(text("name"), &mut WorkBudget::new())?;
        let known = |key: &str| properties.get(key).is_some();
        let mut keys = values.as_dict().into_iter().flat_map(|fields| fields.keys());
        if self.definitions.contains_key(text("name")) && keys.any(|key| !known(key) && known_name(key, known) != key) {
            return Err(malformed("a parameter name has white space or quotes around it.", "parameter_tag"));
        }
        Ok(call)
    }

    /// The calls of the families with the <tool_call> tag. from: the index after it.
    fn drift_tags(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        if text[space_end(text, from)..].starts_with(['{', '[']) {
            return self.read_json(text, from, end, true);
        }
        if self.flavor != Flavor::Glm5Next {
            return self.drift_functions(text, from, end);
        }
        let (block, ends) = match self.arguments_call(text, from, &GLM)? {
            Ok(read) => read,
            Err(Miss::Open) => return Ok(cut(end)),
            Err(Miss::Off) => return Ok(Step::Broken("parameter_tag")),
        };
        let (stop, form) = match ends {
            Ends::Tag(stop) => (stop, Form::Other),
            Ends::Next(next) if self.starts_call(&text[next..], end) => (next, Form::Unended),
            Ends::Text if end == End::Turn => (text.len(), Form::Unended),
            _ => return Ok(cut(end)),
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let call = glm5next::parse_glm5next_function(&block, &self.definitions, &mut b, Some(&mut soft), self.whole);
        self.calls_step(call.and_then(|call| Ok(vec![self.unjoined(call, true)?])), soft, stop, form)
    }

    /// One or more functions between the call tags.
    fn drift_functions(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        let (mut at, mut bodies, mut form) = (space_end(text, from), Vec::new(), Form::Other);
        let stop = loop {
            let (body, ends) = match self.drift_function(text, at)? {
                Ok(read) => read,
                Err(Miss::Open) => return Ok(cut(end)),
                Err(Miss::Off) => return Ok(Step::Broken("parameter_tag")),
            };
            bodies.push(body);
            let next = match ends {
                Ends::Tag(next) => next,
                // Only the end of the turn shows that a function before the next call lacks its end tag.
                Ends::Next(next) if end == End::Turn || !text[next..].starts_with(START) => {
                    form = Form::Unended;
                    next
                }
                Ends::Text if end == End::Turn => {
                    form = Form::Unended;
                    break text.len();
                }
                _ => return Ok(cut(end)),
            };
            at = space_end(text, next);
            let rest = &text[at..];
            match spaced(text, at, END) {
                Spaced::At(stop) => break stop,
                Spaced::Grows if end == End::Turn => {
                    form = Form::Unended;
                    break text.len();
                }
                Spaced::Grows => return Ok(cut(end)),
                Spaced::No => {}
            }
            if rest.starts_with(START) && self.starts_call(rest, end) {
                form = Form::Unended;
                break next;
            }
            if overlaps(rest, START) || (FUNCTION_OPEN.starts_with(rest) && rest != FUNCTION_OPEN) {
                return Ok(cut(end));
            }
            if !rest.starts_with(FUNCTION_OPEN) {
                return Ok(Step::Broken("unexpected_text"));
            }
        };
        self.function_calls(&bodies, stop, form)
    }

    fn drift_function(&self, text: &str, at: usize) -> ToolResult<Reading> {
        let mut b = WorkBudget::new();
        let Some((mut index, raw)) = named_tag(text, at, FUNCTION_OPEN) else {
            return miss(named_tag_grows(&text[at..], FUNCTION_OPEN));
        };
        let name = known_name(raw, |name| self.definitions.contains_key(name));
        if strict_parameters(name, &self.definitions, &mut b)?.is_some() {
            return miss(false);
        }
        let properties = self.properties(name, &mut b)?;
        let known = |key: &str| properties.get(key).is_some();
        let mut body = format!("{FUNCTION_OPEN}{name}>");
        loop {
            index = space_end(text, index);
            let rest = &text[index..];
            match (spaced(text, index, FUNCTION_CLOSE), spaced(text, index, END)) {
                (Spaced::At(next), _) => return Ok(Ok((body, Ends::Tag(next)))),
                (_, Spaced::At(_)) => return Ok(Ok((body, Ends::Next(index)))),
                (Spaced::No, Spaced::No) => {}
                _ => return Ok(Ok((body, Ends::Text))),
            }
            if rest.starts_with(START) {
                return Ok(Ok((body, Ends::Next(index))));
            }
            let Some((from, raw)) = named_tag(text, index, PARAMETER_OPEN) else {
                return miss(START.starts_with(rest) || named_tag_grows(rest, PARAMETER_OPEN));
            };
            let follows = |at: usize| {
                let rest = &text[at..];
                let ends = [FUNCTION_CLOSE, END].iter().any(|tag| spaced(text, at, tag) != Spaced::No);
                ends || overlaps(rest, START)
                    || match named_tag(text, at, PARAMETER_OPEN) {
                        Some((_, raw)) => known(known_name(raw, known)),
                        None => named_tag_grows(rest, PARAMETER_OPEN),
                    }
            };
            let close = value_end(text, from, PARAMETER_CLOSE, follows);
            // A cut value must not take its end tag from the next call.
            let value = &text[from..close.map_or(text.len(), |(at, _)| at)];
            if value.find(stem(END)).is_some_and(|i| value[i..].contains(START)) {
                return miss(false);
            }
            let Some((_, next)) = close else { return miss(true) };
            body.push_str(&format!("{PARAMETER_OPEN}{}>{value}{PARAMETER_CLOSE}", known_name(raw, known)));
            index = next;
        }
    }

    /// A call in the GLM or the Hy4 form. from: the index of its name.
    fn arguments_call(&self, text: &str, from: usize, tags: &Tags) -> ToolResult<Reading> {
        let mut b = WorkBudget::new();
        let mut index = text[from..].find('<').map_or(text.len(), |i| from + i);
        let name = pystr::strip(&text[from..index]);
        if index == text.len() && !self.definitions.contains_key(name) {
            return miss(true);
        }
        let wrong = name.is_empty() || name.contains(pystr::is_space);
        if wrong || strict_parameters(name, &self.definitions, &mut b)?.is_some() {
            return miss(false);
        }
        let properties = self.properties(name, &mut b)?;
        let mut body = name.to_string();
        loop {
            index = space_end(text, index);
            let rest = &text[index..];
            match spaced(text, index, tags.end) {
                Spaced::At(next) => return Ok(Ok((body, Ends::Tag(next)))),
                Spaced::Grows => return Ok(Ok((body, Ends::Text))),
                Spaced::No => {}
            }
            // The end of a Hy4 block also ends its last call.
            if rest.starts_with(tags.next) || (tags.next == CALL && spaced(text, index, CALLS_END) != Spaced::No) {
                return Ok(Ok((body, Ends::Next(index))));
            }
            let Some(key) = rest.strip_prefix(tags.key) else {
                return miss(tags.key.starts_with(rest) || tags.next.starts_with(rest));
            };
            let Some((key_end, next)) = value_end(text, text.len() - key.len(), tags.key_end, |_| true) else {
                return miss(true);
            };
            let key = known_name(&text[text.len() - key.len()..key_end], |key| properties.get(key).is_some());
            let at = space_end(text, next);
            if key.contains(['<', '\r', '\n']) || !overlaps(&text[at..], tags.value) {
                return miss(false);
            }
            if !text[at..].starts_with(tags.value) {
                return miss(true);
            }
            let from = at + tags.value.len();
            let follows = |at: usize| {
                let ends = [tags.end, CALLS_END].iter().any(|tag| spaced(text, at, tag) != Spaced::No);
                ends || overlaps(&text[at..], tags.key) || overlaps(&text[at..], tags.next)
            };
            let close = value_end(text, from, tags.value_end, follows);
            let value = &text[from..close.map_or(text.len(), |(at, _)| at)];
            if value.find(stem(tags.end)).is_some_and(|i| value[i..].contains(tags.next)) {
                return miss(false);
            }
            let Some((_, next)) = close else { return miss(true) };
            for part in [tags.key, key, tags.key_end, tags.value, value, tags.value_end] {
                body.push_str(part);
            }
            index = next;
        }
    }

    // ---- Hy4 ----

    /// The first reading of the tool block at text[at..]. All its calls stand or fall together, as in a DSML block.
    pub(super) fn read_hy4(&self, text: &str, at: usize, end: End) -> ToolResult<Step> {
        let (block, mut b) = (&text[at..], WorkBudget::new());
        let rest = &block[hy4::gap(block, CALLS.len())..];
        if !rest.starts_with(CALL) && !rest.starts_with(CALLS_END) {
            let open = CALL.starts_with(rest) || CALLS_END.starts_with(rest);
            return Ok(if open { cut(end) } else { Step::Prose(CALLS.len()) });
        }
        let stop = match hy4_frame::block_end(block, &self.definitions, &mut b)? {
            Scan::At(close) => close + CALLS_END.len(),
            Scan::Open => return Ok(cut(end)),
            _ => block.len(),
        };
        let (block, mut soft) = (&block[..stop], Vec::new());
        let calls = hy4::parse_block(block, &self.definitions, &mut b, Some(&mut soft), self.whole);
        let checked = calls.and_then(|calls| {
            calls.into_iter().map(|call| self.exact_keys(block, self.unjoined(call, true)?)).collect()
        });
        self.calls_step(checked, soft, at + stop, Form::Exact)
    }

    /// template: set for a block in the template's form. The first reading refuses such a block when a value holds an end
    /// tag of a call. It is no damaged block, so the rules for damaged calls do not apply.
    fn drift_hy4(&self, text: &str, at: usize, end: End, template: &mut bool) -> ToolResult<Step> {
        let (mut index, mut bodies, mut form) = (space_end(text, at + CALLS.len()), Vec::new(), Form::Other);
        let mut exact = true;
        let stop = loop {
            match spaced(text, index, CALLS_END) {
                Spaced::At(stop) if !bodies.is_empty() => {
                    *template = exact && text[index..stop] == *CALLS_END;
                    break stop;
                }
                Spaced::Grows if !bodies.is_empty() && end == End::Turn => {
                    form = Form::Unended;
                    break text.len();
                }
                Spaced::Grows => return Ok(cut(end)),
                _ => {}
            }
            if !text[index..].starts_with(CALL) {
                let open = CALL.starts_with(&text[index..]);
                return Ok(if open { cut(end) } else { Step::Broken("function_tag") });
            }
            let (body, ends) = match self.arguments_call(text, index + CALL.len(), &HY4)? {
                Ok(read) => read,
                Err(Miss::Open) => return Ok(cut(end)),
                Err(Miss::Off) => return Ok(Step::Broken("parameter_tag")),
            };
            let from = index;
            index = match ends {
                Ends::Tag(next) => {
                    exact &= text[from..next] == format!("{CALL}{body}{CALL_END}");
                    next
                }
                Ends::Next(next) => {
                    form = Form::Unended;
                    next
                }
                Ends::Text if end == End::Turn => {
                    form = Form::Unended;
                    text.len()
                }
                Ends::Text => return Ok(cut(end)),
            };
            bodies.push(body);
            exact &= form == Form::Other;
            index = space_end(text, index);
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let calls = bodies
            .iter()
            .map(|body| {
                let call = hy4::parse_call(body, &self.definitions, &mut b, Some(&mut soft), self.whole)?;
                self.unjoined(call, true)
            })
            .collect();
        self.calls_step(calls, soft, stop, form)
    }
}
