//! The <invoke> form in the output of Qwen 4, which has another form in its template. The model can also quote the form,
//! so its conditions are those of a spelled DSML block: see invokes_at_end.
use super::super::super::fences::Lines;
use super::super::super::frame::{block_end, Scan, INVOKE_END, INVOKE_START};
use super::super::super::schema::WorkBudget;
use super::super::super::ToolResult;
use super::super::{parse_function, Flavor, ToolOutput, INVOKE};
use super::{blank, code_of, space_end, End, Step, MAX_CALLS};
use crate::pystr;
use crate::value::Value;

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

impl ToolOutput {
    /// Qwen 4 reads the form only in place of its own calls, and never where a grammar set the form.
    pub(in super::super) fn reads_invokes_at_end(&self) -> bool {
        self.flavor == Flavor::Qwen4
            && self.is_lenient()
            && !self.lenient.exact
            && self.lenient.calls.is_empty()
            && self.lenient.quoted < MAX_CALLS
            && !self.refuses_calls()
    }

    /// The blocks at text[at..] are calls only if they start a line outside a Markdown code block, end the turn, and
    /// hold valid calls of advertised functions that are not strict. If not, all of them are text.
    /// lines: the code blocks of the text before.
    pub(super) fn invokes_at_end(&self, lines: Lines, text: &str, at: usize, end: End) -> ToolResult<Step> {
        if !lines.free() {
            return Ok(Step::Prose(INVOKE_START.len()));
        }
        let (mut calls, mut index) = (Some(Vec::new()), at);
        let (mut stop, mut blocks) = (at, 0);
        while text[index..].starts_with(INVOKE_START) {
            match block_end(text, index, &self.definitions, &mut WorkBudget::new(), end != End::Unknown)? {
                Scan::At(close) => stop = close + INVOKE_END.len(),
                Scan::Open => return Ok(Step::Wait),
                // The tag is text, and it takes the blocks before it along.
                Scan::Off | Scan::Broken => return Ok(Step::Prose(index + INVOKE_START.len() - at)),
            }
            blocks += 1;
            if blocks > MAX_CALLS {
                return Ok(Step::Broken("too_many_calls"));
            }
            let call = self.advertised_invoke(&text[index..stop])?;
            calls = calls.zip(call).map(|(mut calls, call)| {
                calls.push(call);
                calls
            });
            index = space_end(text, stop);
        }
        Ok(match (ends_turn(&text[stop..], end), calls) {
            (None, _) => Step::Wait,
            (Some(true), Some(calls)) => Step::Calls { calls, soft: Vec::new(), end: stop },
            _ => Step::Prose(stop - at),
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
