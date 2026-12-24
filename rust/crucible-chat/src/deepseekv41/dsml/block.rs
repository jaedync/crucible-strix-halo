//! The schema-aware parser of one complete calls block.
use super::catalog::resolve_definition_name;
use super::extent::param_crosses_block_boundary;
use super::markup::{
    block_tag, marked_param_close, next_structural_event, probe_structural_at, BlockEvent, InvokeHead, Markers,
    ParamHead, ParamTag, Probe, Span, MARK, MARK_CLOSE,
};
use super::respell;
use super::values::{coerce_and_validate_param, untyped_value};
use crate::pystr;
use crate::tools::frame::Definitions;
use crate::tools::output::{call_value, pass_name, unchecked, Soft};
use crate::tools::schema::{matches, resolve, WorkBudget};
use crate::tools::{dict_get, malformed, new_call_id, ToolResult, EMPTY_DICT};
use crate::value::{Dict, Value};
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

/// A damaged parameter end tag that runs into the tag of the next parameter, in each spelling that respell.rs reads.
static DAMAGED_CLOSE: LazyLock<Regex> = LazyLock::new(|| {
    let string = r#"(?:string\s*=\s*["']?(?:true|false)["']?\s+)?"#;
    let tag = r"</｜DSML｜[\sa-z]*<?｜?[A-Z]*｜?\s*[a-z]*";
    Regex::new(&format!(r#"{tag}\s+{string}name\s*=\s*["']([^"']*)["']"#)).expect("a valid pattern")
});

/// True if a value took its end tag from a later parameter: it holds an invoke tag and its first parameter tag, a line
/// that starts with the tag of an advertised parameter, a damaged end tag before such a tag, or such a tag in a line for
/// a parameter that is not given yet. Other tags in a value are data.
fn value_holds_parameter(raw: &str, markers: Markers<'_>, properties: &Value, given: impl Fn(&str) -> bool) -> bool {
    let damaged = DAMAGED_CLOSE.captures_iter(raw).any(|tag| {
        let at = tag.get(0).expect("the match").start();
        markers.at(at + 2) && properties.get(&tag[1]).is_some()
    });
    let spaced = |(at, _): (usize, &str)| markers.at(at + 2) && respell::runs_into_tag(raw, at);
    let opens = |(at, _): (usize, &str)| match respell::tag_at(raw, at) {
        _ if !markers.at(at + 1) => false,
        Probe::Ok((respell::Tag::Invoke(_), end)) => {
            let next = raw.len() - pystr::lstrip(&raw[end..]).len();
            next < raw.len() && markers.at(next + 1) && matches!(respell::param_at(raw, next), Probe::Ok(_))
        }
        Probe::Ok((respell::Tag::Param(head), _)) => {
            let line = raw[..at].trim_end_matches([' ', '\t']);
            (line.is_empty() || line.ends_with('\n') || !given(&head.name)) && properties.get(&head.name).is_some()
        }
        _ => false,
    };
    damaged || raw.match_indices(MARK_CLOSE).any(spaced) || raw.match_indices(MARK).any(opens)
}

/// Strict schema-aware parser for `ToolOutput(Flavor::DeepseekV41)`.
///
/// `text` starts with optional newlines followed by `<｜DSML｜ calls>` (or `tool_calls` / `function_calls`).
pub fn parse_dsml_block(
    text: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
) -> ToolResult<Vec<Value>> {
    parse_marked_block(text, definitions, b, soft, Markers::default(), Ends::All, false)
}

/// The end tags that a block can lack. A call without its end tags must fit its schema and must not be strict.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ends {
    All,
    /// An invoke can end at the next invoke or at the block end.
    Invoke,
    /// The turn ended: also the last end tags.
    Turn,
}

fn push_call(calls: &mut Vec<Value>, call: Value) -> ToolResult<()> {
    if calls.len() == 128 {
        return Err(malformed("at most 128 calls are supported.", "too_many_calls"));
    }
    calls.push(call);
    Ok(())
}

/// An invoke whose end tag the parser did not reach yet.
struct OpenInvoke<'a> {
    name: String,
    args: Dict,
    strict: bool,
    root: &'a Value,
    props: &'a Value,
    /// The number of soft faults before this invoke.
    first_soft: usize,
}

impl OpenInvoke<'_> {
    /// Check the arguments against the advertised object schema and make the call.
    fn finish(self, soft: &mut Soft<'_>, b: &mut WorkBudget) -> ToolResult<Value> {
        let mut invoke_soft = if self.strict { None } else { soft.as_deref_mut() };
        if !matches(&Value::Dict(self.args.clone()), self.root, self.root, b)?
            && invoke_soft.as_ref().is_none_or(|s| s.len() == self.first_soft)
        {
            unchecked(&mut invoke_soft, "schema_mismatch", "arguments do not match the advertised object schema.")?;
        }
        call_value(new_call_id(), &self.name, &self.args)
    }
}

/// The state of parse_marked_block between two tags.
struct BlockParser<'a> {
    /// The block from its opening tag.
    text: &'a str,
    markers: Markers<'a>,
    definitions: &'a Definitions,
    ends: Ends,
    literal: bool,
    /// The index after the last tag.
    pos: usize,
    calls: Vec<Value>,
    current: Option<OpenInvoke<'a>>,
    any_strict: bool,
    /// A call was made without its end tag.
    unended: bool,
}

impl BlockParser<'_> {
    fn finish_call(&mut self, invoke: OpenInvoke<'_>, soft: &mut Soft<'_>, b: &mut WorkBudget) -> ToolResult<()> {
        let call = invoke.finish(soft, b)?;
        push_call(&mut self.calls, call)
    }

    /// Read the tags up to the block end. False: the text ended before it.
    fn read_tags(&mut self, soft: &mut Soft<'_>, b: &mut WorkBudget) -> ToolResult<bool> {
        while let Some((event, event_pos)) = next_structural_event(self.text, self.pos, self.markers) {
            let adjacent = pystr::strip(&self.text[self.pos..event_pos]).is_empty();
            if self.current.is_none() && !adjacent {
                return Err(malformed("unexpected text inside DSML calls block.", "function_tag"));
            }
            let ends_invoke = matches!(event, BlockEvent::BlockClose(_) | BlockEvent::InvokeOpen(_));
            if ends_invoke && self.ends != Ends::All && adjacent {
                if let Some(invoke) = self.current.take_if(|invoke| !invoke.strict) {
                    self.finish_call(invoke, soft, b)?;
                    self.unended = true;
                }
            }
            match event {
                BlockEvent::BlockClose(span) => {
                    self.close_block(span)?;
                    return Ok(true);
                }
                BlockEvent::InvokeOpen(head) => self.open_invoke(head, soft, b)?,
                BlockEvent::InvokeClose(span) => {
                    let Some(invoke) = self.current.take() else {
                        return Err(malformed("unexpected invoke end tag.", "function_tag"));
                    };
                    if !adjacent {
                        return Err(malformed("unexpected text between DSML parameters.", "parameter_tag"));
                    }
                    self.finish_call(invoke, soft, b)?;
                    self.pos = span.end;
                }
                BlockEvent::ParamOpen(head) => self.read_param(head, adjacent, soft, b)?,
            }
        }
        Ok(false)
    }

    fn close_block(&self, span: Span) -> ToolResult<()> {
        if self.current.is_some() {
            return Err(malformed("an invoke end tag is missing.", "incomplete_call"));
        }
        // Accept one closing Markdown fence, but not prose or a second envelope.
        if !matches!(pystr::strip(&self.text[span.end..]), "" | "```") {
            return Err(malformed("unexpected text after the DSML calls block.", "unexpected_text"));
        }
        Ok(())
    }

    fn open_invoke(&mut self, head: InvokeHead, soft: &mut Soft<'_>, b: &mut WorkBudget) -> ToolResult<()> {
        if self.current.is_some() {
            return Err(malformed("an invoke end tag is missing.", "incomplete_call"));
        }
        let raw_name = head.name.trim();
        if raw_name.is_empty() {
            return Err(malformed("expected a function name.", "function_tag"));
        }
        let definitions = self.definitions;
        let resolved_name = if self.literal {
            definitions.get_key_value(raw_name).map(|(name, _)| name.as_str())
        } else {
            resolve_definition_name(definitions, raw_name)
        };
        let name = resolved_name.unwrap_or(raw_name).to_string();
        let definition = resolved_name.and_then(|n| definitions.get(n));
        let strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
        self.any_strict |= strict;
        if self.literal && strict {
            return Err(malformed("a strict call needs the DSML control tokens.", "function_tag"));
        }
        let mut invoke_soft = if strict { None } else { soft.as_deref_mut() };
        if definition.is_none() {
            if pass_name(&name) {
                unchecked(&mut invoke_soft, "unknown_function", "the function is not advertised.")?;
            } else {
                unchecked(&mut None, "unknown_function", "the function is not advertised.")?;
            }
        }
        let root = match definition {
            Some(d) => dict_get(d, "parameters", &EMPTY_DICT)?,
            None => &EMPTY_DICT,
        };
        let resolved_root = resolve(root, root, 0, b)?;
        let props = match resolved_root {
            Value::Dict(_) => dict_get(resolved_root, "properties", &EMPTY_DICT)?,
            _ => &EMPTY_DICT,
        };
        let first_soft = soft.as_ref().map_or(0, |s| s.len());
        self.current = Some(OpenInvoke { name, args: Dict::new(), strict, root, props, first_soft });
        self.pos = head.span.end;
        Ok(())
    }

    /// adjacent: only white space stands between the last tag and this one.
    fn read_param(
        &mut self,
        head: ParamHead,
        adjacent: bool,
        soft: &mut Soft<'_>,
        b: &mut WorkBudget,
    ) -> ToolResult<()> {
        let Some(invoke) = self.current.as_mut() else {
            return Err(malformed("parameter tag outside DSML invoke.", "parameter_tag"));
        };
        if head.name.is_empty() {
            return Err(malformed("expected a parameter name.", "parameter_tag"));
        }
        if !adjacent {
            return Err(malformed("unexpected text between DSML parameters.", "parameter_tag"));
        }
        let Some(close) = marked_param_close(self.text, head.end, self.markers) else {
            return Err(malformed("a parameter end tag is missing.", "incomplete_call"));
        };
        if invoke.args.contains_key(&head.name) {
            return Err(malformed("parameter names must be unique.", "duplicate_parameter"));
        }
        let prop = dict_get(invoke.props, &head.name, &EMPTY_DICT)?;
        let raw = &self.text[head.end..close.start];
        let inside = self.markers.after(head.end);
        if param_crosses_block_boundary(raw, inside)
            || (self.ends != Ends::All
                && value_holds_parameter(raw, inside, invoke.props, |name| {
                    name == head.name || invoke.args.contains_key(name)
                }))
        {
            return Err(malformed("a parameter end tag is missing.", "incomplete_call"));
        }
        let (raw, is_string) = match head.tag {
            ParamTag::Typed => (Cow::Borrowed(raw), head.is_string),
            _ if invoke.strict => {
                return Err(malformed("a strict call needs the string attribute.", "parameter_tag"));
            }
            // Text before a string attribute damages the tag. The attribute is not part of the value.
            _ if pystr::lstrip(raw).starts_with("string=") => {
                return Err(malformed("a parameter tag is damaged.", "parameter_tag"));
            }
            tag => {
                let (text, is_string) = untyped_value(raw, tag, prop, invoke.root, b)?;
                (Cow::Owned(text), is_string)
            }
        };
        let invoke_soft = if invoke.strict { None } else { soft.as_deref_mut() };
        let value = coerce_and_validate_param(&raw, is_string, prop, invoke.root, invoke.strict, b, invoke_soft)?;
        invoke.args.insert(head.name, value);
        self.pos = close.end;
        Ok(())
    }

    /// The text ended before the block end tag. Only a finished turn can lack its last end tags.
    fn end_turn(&mut self, soft: &mut Soft<'_>, b: &mut WorkBudget) -> ToolResult<()> {
        let rest = pystr::strip(&self.text[self.pos..]);
        let tag = self.text.len() - pystr::lstrip(&self.text[self.pos..]).len();
        let only_end_tags = MARK_CLOSE.starts_with(rest)
            || (rest.starts_with(MARK_CLOSE)
                && matches!(probe_structural_at(self.text, tag, self.markers), Probe::More));
        if self.ends != Ends::Turn || !only_end_tags || self.any_strict {
            return Err(malformed("the DSML tool block is not closed.", "incomplete_call"));
        }
        if let Some(invoke) = self.current.take() {
            self.finish_call(invoke, soft, b)?;
        }
        self.unended = true;
        Ok(())
    }
}

/// literal: ordinary tokens spell the block. Its names must be the exact names of tools that are not strict.
pub(crate) fn parse_marked_block(
    text: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    markers: Markers<'_>,
    ends: Ends,
    literal: bool,
) -> ToolResult<Vec<Value>> {
    let faults = soft.as_ref().map_or(0, |s| s.len());
    let block = text.trim_start_matches('\n');
    let markers = markers.after(text.len() - block.len());
    let open = block_tag(block, 0, block.len(), false).filter(|open| open.start == 0 && markers.at(1));
    let Some(open) = open else {
        return Err(malformed("expected a DSML calls opening tag.", "function_tag"));
    };
    let mut parser = BlockParser {
        text: block,
        markers,
        definitions,
        ends,
        literal,
        pos: open.end,
        calls: Vec::new(),
        current: None,
        any_strict: false,
        unended: false,
    };
    if !parser.read_tags(&mut soft, b)? {
        parser.end_turn(&mut soft, b)?;
    }
    if parser.unended && soft.as_ref().is_some_and(|s| s.len() > faults) {
        return Err(malformed("a call without its end tags does not fit its schema.", "incomplete_call"));
    }
    if parser.calls.is_empty() {
        return Err(malformed("the DSML tool block holds no call.", "function_tag"));
    }
    Ok(parser.calls)
}
