//! The <invoke> form in the output of Qwen 4, which has another form in its template. The model can also quote the form,
//! so its conditions are those of a spelled DSML block: see invokes_at_end.
use super::super::super::fences::Lines;
use super::super::super::frame::{
    block_end, growing, match_at, re, Scan, INVOKE_END, INVOKE_START, OPEN_TAG, PARAMETER_TAG, START,
};
use super::super::super::schema::WorkBudget;
use super::super::super::ToolResult;
use super::super::{parse_function, Flavor, ToolOutput, INVOKE};
use super::{blank, code_of, space_end, End, Step, MAX_CALLS};
use crate::pystr;
use crate::value::Value;
use regex::Regex;
use std::sync::LazyLock;

/// The end tag of the wrapper that the form can have.
const WRAPPER_END: &str = "</function_calls>";

/// The text after a run of blocks ends the turn: Some(false) if other text follows, None if later text decides.
fn ends_turn(tail: &str, end: End) -> Option<bool> {
    let tail = pystr::strip(tail);
    let rest = tail.strip_prefix(WRAPPER_END).unwrap_or(tail);
    if end == End::Unknown {
        (!blank(rest) && !WRAPPER_END.starts_with(rest) && !INVOKE_START.starts_with(rest)).then_some(false)
    } else {
        Some(end == End::Turn && blank(rest))
    }
}

/// A tag that opens or closes a value in a value. open: an <invoke> tag. value: a parameter tag of either form.
static VALUE_TAG: LazyLock<Regex> = LazyLock::new(|| {
    let name = r#"\s+name="[^"<>\r\n]+"\s*"#;
    re(&format!(r"(?P<open><invoke{name}>)|(?P<value><parameter(?:{name}|=[^<>]+)>)|</parameter>"))
});
static BLOCK_TAG: LazyLock<Regex> = LazyLock::new(|| re(r"<invoke\s|</invoke>"));

/// The end of the <invoke> text at text[at..] that is no call: None while a value in it is open. A value can hold
/// blocks and parameters, so their tags count in pairs. A tag with other text after it is a mention, and so is a
/// parameter tag that has no pair when the end tags of its block come. Text that leaves the form ends the outer block
/// after its last value.
fn example_end(text: &str, at: usize) -> Option<usize> {
    enum In {
        Block,
        Value,
    }
    let Some((mut index, _)) = match_at(&OPEN_TAG, text, at) else {
        return (!growing(&text[at..], "invoke")).then_some(at + INVOKE_START.len());
    };
    let mut inside = vec![In::Block];
    while let Some(place) = inside.last() {
        if matches!(place, In::Value) {
            let tag = VALUE_TAG.captures(&text[index..])?;
            index += tag.get(0).expect("the match").end();
            if tag.name("open").is_some() {
                inside.push(In::Block);
            } else if tag.name("value").is_some() {
                inside.push(In::Value);
            } else {
                inside.pop();
                if text[space_end(text, index)..].starts_with(INVOKE_END) {
                    while matches!(inside.last(), Some(In::Value)) {
                        inside.pop();
                    }
                }
            }
            continue;
        }
        let next = space_end(text, index);
        let rest = &text[next..];
        if let Some((value, _)) = match_at(&PARAMETER_TAG, text, next) {
            index = value;
            inside.push(In::Value);
        } else if rest.starts_with(INVOKE_END) {
            index = next + INVOKE_END.len();
            inside.pop();
        } else if INVOKE_END.starts_with(rest) || growing(rest, "parameter") {
            return None;
        } else {
            inside.pop();
        }
    }
    Some(index)
}

/// A call of the template after an <invoke> that is text. It can be in a value that ended early, for example at a
/// parameter end tag that the value quotes. An </invoke> after the call that closes no block after the call shows that,
/// so the call waits for the end of the turn.
pub(super) fn quoted_call(step: Step, text: &str, at: usize, end: End) -> Step {
    let mut index = match step {
        Step::Calls { end, .. } => end,
        Step::Broken(_) => at + START.len(),
        Step::Wait | Step::Prose(_) => return step,
    };
    if end == End::Unknown {
        return Step::Wait;
    }
    // A later block that stays open can hold no pair, so then any end tag counts.
    let mut open = false;
    while let Some(tag) = BLOCK_TAG.find_at(text, index) {
        if tag.as_str() == INVOKE_END {
            return Step::Prose(tag.end() - at);
        }
        let stop = if open { None } else { example_end(text, tag.start()) };
        open = stop.is_none();
        index = stop.unwrap_or(tag.end());
    }
    step
}

impl ToolOutput {
    /// Without a grammar, Qwen 4 can write or quote the form.
    pub(in super::super) fn knows_invokes(&self) -> bool {
        self.flavor == Flavor::Qwen4 && self.is_lenient() && !self.lenient.exact
    }

    /// The form can be a call only in place of the calls of the template, and only if no <invoke> before it is text.
    fn permits_invokes(&self) -> bool {
        !self.lenient.quoted && self.lenient.calls.is_empty() && !self.refuses_calls()
    }

    /// The <invoke> text at text[at..]: calls, or an example that stays text with all that its values hold.
    /// lines: the code blocks of the text before.
    pub(super) fn invokes_at_end(&self, lines: Lines, text: &str, at: usize, end: End) -> ToolResult<Step> {
        if self.permits_invokes() {
            if let Some(step) = self.invoke_calls(lines, text, at, end)? {
                return Ok(step);
            }
        }
        let stop = match block_end(text, at, &self.definitions, &mut WorkBudget::new(), false)? {
            Scan::At(close) => example_end(text, at).map(|stop| stop.max(close + INVOKE_END.len())),
            Scan::Open => None,
            Scan::Off | Scan::Broken => example_end(text, at),
        };
        Ok(match stop {
            Some(stop) => Step::Prose(stop - at),
            None if end == End::Unknown => Step::Wait,
            None => Step::Prose(text.len() - at),
        })
    }

    /// The blocks at text[at..] are calls only if each starts a line outside a Markdown code block, they end the turn,
    /// and they are valid calls of advertised functions that are not strict. None: they are text.
    fn invoke_calls(&self, mut lines: Lines, text: &str, at: usize, end: End) -> ToolResult<Option<Step>> {
        let (mut calls, mut index, mut stop) = (Vec::new(), at, at);
        while text[index..].starts_with(INVOKE_START) {
            if !lines.free() || calls.len() == MAX_CALLS {
                return Ok(None);
            }
            stop = match block_end(text, index, &self.definitions, &mut WorkBudget::new(), end != End::Unknown)? {
                Scan::At(close) => close + INVOKE_END.len(),
                Scan::Open => return Ok(Some(Step::Wait)),
                Scan::Off | Scan::Broken => return Ok(None),
            };
            let Some(call) = self.advertised_invoke(&text[index..stop])? else { return Ok(None) };
            calls.push(call);
            // A value can open a code block that holds the next <invoke>.
            let next = space_end(text, stop);
            lines.push(&text[index..next]);
            index = next;
        }
        Ok(match ends_turn(&text[stop..], end) {
            None => Some(Step::Wait),
            Some(true) => Some(Step::Calls { calls, soft: Vec::new(), end: stop }),
            Some(false) => None,
        })
    }

    /// The call of one block, if it is valid.
    fn advertised_invoke(&self, block: &str) -> ToolResult<Option<Value>> {
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        let call = parse_function(block, &self.definitions, &mut b, Some(&mut soft), &INVOKE, self.whole);
        match call.and_then(|call| self.unjoined(call, false)) {
            Ok(call) => {
                let definition = super::call_name(&call).and_then(|name| self.definitions.get(name));
                let plain = definition.is_some_and(|d| !matches!(d.get("strict"), Some(Value::Bool(true))));
                Ok((plain && soft.is_empty()).then_some(call))
            }
            Err(error) => code_of(error).map(|_| None),
        }
    }
}
