//! The stream steps of one calls block for `crate::tools::stream::ToolCallStream` (`Flavor::DeepseekV41`).
use super::catalog::resolve_definition_name;
use super::extent::param_crosses_block_boundary;
use super::markup::{
    block_tag, floor_char_boundary, marked_param_close, probe_structural_at, BlockEvent, InvokeHead, Markers, ParamHead,
    Probe, Span, PARAM_CLOSE_LOOKBACK,
};
use super::stream::{push_args_delta, push_open_delta};
use super::values::{coerce_and_validate_param, write_arg_fragment};
use crate::pystr;
use crate::tools::frame::Definitions;
use crate::tools::output::{SentCall, ToolRequest};
use crate::tools::schema::{matches, resolve, WorkBudget};
use crate::tools::{dict_get, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use crate::value::{Dict, Value};
use std::collections::HashSet;

/// Incremental state step used by `crate::tools::stream::ToolCallStream` for `Flavor::DeepseekV41`.
#[derive(Clone, Debug, Default)]
pub(crate) struct DsmlStreamState {
    pub(crate) block_opened: bool,
    pub(crate) block_closed: bool,
    closing_fence: bool,
    pub(crate) pos: usize,
    pub(crate) param_scan_from: usize,
    pub(crate) in_invoke: bool,
    pub(crate) pending_param: Option<ParamHead>,
    pub(crate) current_args: Dict,
}

/// The fields of the ToolCallStream that a step reads and changes.
struct Turn<'a> {
    request: &'a ToolRequest,
    definitions: &'a Definitions,
    calls: &'a mut Vec<SentCall>,
    /// The name of the current call.
    name: &'a mut String,
    strict: &'a mut bool,
    /// The parameter names of the current call.
    keys: &'a mut HashSet<String>,
    budget: &'a mut WorkBudget,
    deltas: &'a mut Vec<Value>,
}

impl Turn<'_> {
    /// Send the next piece of the arguments of the current call.
    fn send_args(&mut self, piece: &str) {
        let idx = self.calls.len() - 1;
        self.calls[idx].sent.push_str(piece);
        push_args_delta(self.deltas, idx, piece);
    }
}

impl DsmlStreamState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step(
        &mut self,
        body: &str,
        markers: Markers<'_>,
        request: &ToolRequest,
        definitions: &Definitions,
        calls: &mut Vec<SentCall>,
        name: &mut String,
        strict: &mut bool,
        keys: &mut HashSet<String>,
        budget: &mut WorkBudget,
        deltas: &mut Vec<Value>,
    ) -> ToolResult<bool> {
        if !self.block_opened {
            return self.open_block(body, markers);
        }
        if self.block_closed {
            return self.after_block(body);
        }
        let mut turn = Turn { request, definitions, calls, name, strict, keys, budget, deltas };
        if let Some(param) = self.pending_param.clone() {
            return self.finish_param(body, markers, param, &mut turn);
        }
        let rest = &body[self.pos..];
        let stripped = pystr::lstrip(rest);
        if stripped.is_empty() {
            self.pos = body.len();
            return Ok(false);
        }
        self.pos += rest.len() - stripped.len();
        if !body[self.pos..].starts_with('<') {
            return Err(ToolError::Stopped);
        }
        let event = match probe_structural_at(body, self.pos, markers) {
            Probe::Ok(ev) => ev,
            Probe::More => return Ok(false),
            Probe::No => return Err(ToolError::Stopped),
        };
        match event {
            BlockEvent::BlockClose(span) => {
                if self.in_invoke {
                    return Err(ToolError::Stopped);
                }
                self.pos = span.end;
                self.block_closed = true;
            }
            BlockEvent::InvokeOpen(head) => self.open_invoke(head, &mut turn)?,
            BlockEvent::InvokeClose(span) => self.close_invoke(span, &mut turn)?,
            BlockEvent::ParamOpen(head) => {
                if !self.in_invoke || head.name.is_empty() || turn.keys.contains(&head.name) {
                    return Err(ToolError::Stopped);
                }
                turn.keys.insert(head.name.clone());
                self.pos = head.end;
                self.param_scan_from = head.end;
                self.pending_param = Some(head);
            }
        }
        Ok(true)
    }

    fn open_block(&mut self, body: &str, markers: Markers<'_>) -> ToolResult<bool> {
        let Some(open) = block_tag(body, 0, body.len(), false) else {
            return Err(ToolError::Stopped);
        };
        if !markers.at(open.start + 1) || !body[..open.start].bytes().all(|b| b == b'\n') {
            return Err(ToolError::Stopped);
        }
        self.block_opened = true;
        self.pos = open.end;
        Ok(true)
    }

    /// Only white space and one closing Markdown fence can follow the block.
    fn after_block(&mut self, body: &str) -> ToolResult<bool> {
        let rest = pystr::lstrip(&body[self.pos..]);
        self.pos = body.len() - rest.len();
        if rest.is_empty() {
            return Ok(false);
        }
        if self.closing_fence {
            return Err(ToolError::Stopped);
        }
        if rest.starts_with("```") {
            self.closing_fence = true;
            self.pos += 3;
            return Ok(true);
        }
        if "```".starts_with(rest) { Ok(false) } else { Err(ToolError::Stopped) }
    }

    /// Send the open parameter when its end tag is there.
    fn finish_param(
        &mut self,
        body: &str,
        markers: Markers<'_>,
        param: ParamHead,
        turn: &mut Turn<'_>,
    ) -> ToolResult<bool> {
        let search_from = self.param_scan_from.max(param.end);
        let Some(close) = marked_param_close(body, search_from, markers) else {
            self.param_scan_from =
                floor_char_boundary(body, body.len().saturating_sub(PARAM_CLOSE_LOOKBACK)).max(param.end);
            return Ok(false);
        };
        let raw = &body[param.end..close.start];
        if param_crosses_block_boundary(raw, markers.after(param.end)) {
            return Err(ToolError::Stopped);
        }
        let schema = dict_get(&turn.definitions[turn.name.as_str()], "parameters", &EMPTY_DICT)?;
        let resolved_root = resolve(schema, schema, 0, &mut WorkBudget::new())?;
        let properties = match resolved_root {
            Value::Dict(_) => dict_get(resolved_root, "properties", &EMPTY_DICT)?,
            _ => &EMPTY_DICT,
        };
        let prop = dict_get(properties, &param.name, &EMPTY_DICT)?;
        let mut soft = Vec::new();
        let soft_opt = if *turn.strict { None } else { Some(&mut soft) };
        let parsed =
            coerce_and_validate_param(raw, param.is_string, prop, schema, *turn.strict, turn.budget, soft_opt)?;
        let mut piece = String::new();
        write_arg_fragment(&mut piece, turn.keys.len() == 1, &param.name, &parsed).map_err(ToolError::Value)?;
        turn.send_args(&piece);
        self.current_args.insert(param.name, parsed);
        self.pending_param = None;
        self.pos = close.end;
        self.param_scan_from = close.end;
        Ok(true)
    }

    fn open_invoke(&mut self, head: InvokeHead, turn: &mut Turn<'_>) -> ToolResult<()> {
        if self.in_invoke {
            return Err(ToolError::Stopped);
        }
        let Some(resolved) = resolve_definition_name(turn.definitions, head.name.trim()) else {
            return Err(ToolError::Stopped);
        };
        let choice = &turn.request.tool_choice;
        let named_other = matches!(choice, Value::Dict(_)) && turn.request.choice_name() != Some(resolved);
        if choice.as_str() == Some("none")
            || turn.calls.len() >= 128
            || named_other
            || (!turn.request.parallel_tool_calls && !turn.calls.is_empty())
        {
            return Err(ToolError::Stopped);
        }
        let def = &turn.definitions[resolved];
        *turn.strict = matches!(def.get("strict"), Some(Value::Bool(true)));
        let schema = dict_get(def, "parameters", &EMPTY_DICT)?;
        resolve(schema, schema, 0, turn.budget)?;
        *turn.name = resolved.to_string();
        turn.keys.clear();
        self.current_args.clear();
        let id = new_call_id();
        let idx = turn.calls.len();
        turn.calls.push(SentCall { id: id.clone(), name: resolved.to_string(), sent: String::new() });
        push_open_delta(turn.deltas, idx, &id, resolved);
        self.in_invoke = true;
        self.pos = head.span.end;
        Ok(())
    }

    fn close_invoke(&mut self, span: Span, turn: &mut Turn<'_>) -> ToolResult<()> {
        if !self.in_invoke {
            return Err(ToolError::Stopped);
        }
        if *turn.strict {
            let schema = dict_get(&turn.definitions[turn.name.as_str()], "parameters", &EMPTY_DICT)?;
            if !matches(&Value::Dict(self.current_args.clone()), schema, schema, turn.budget)? {
                return Err(ToolError::Stopped);
            }
        }
        turn.send_args(if turn.keys.is_empty() { "{}" } else { "}" });
        self.in_invoke = false;
        self.current_args.clear();
        self.pos = span.end;
        Ok(())
    }
}
