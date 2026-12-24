//! The lenient parser of a whole reply.
use super::catalog::DsmlTools;
use super::markup::{next_structural_event, param_close, BlockEvent, Markers};
use super::prose::{Boundary, DsmlProse, ProseMode};
use super::values::{lenient_param_value, write_arg_fragment};
use crate::deepseekv41::EOS;
use crate::value::Value;
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq)]
pub struct DsmlCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    pub closed: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DsmlReply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<DsmlCall>,
}

/// Parse a complete DeepSeek-V4.1 assistant reply into reasoning, content, and typed DSML tool calls.
pub fn parse_dsml_reply(text: &str, thinking: bool, tools: &DsmlTools) -> DsmlReply {
    let mut rest = text.split(EOS).next().unwrap_or(text);
    let mode = if thinking { ProseMode::Thinking } else { ProseMode::Content };
    let mut prose = DsmlProse::default();
    let mut piece = prose.split(rest, mode, tools.offered(), true);
    let mut reasoning = String::new();
    if thinking {
        reasoning = std::mem::take(&mut piece.ready);
        if let Boundary::ThinkEnd(after) = piece.boundary {
            rest = &rest[after..];
            piece = prose.split(rest, ProseMode::Content, tools.offered(), true);
        }
    }
    let mut content = piece.ready;
    let mut calls = Vec::new();
    if let Boundary::Calls(after) = piece.boundary {
        for mut call in parse_invokes_lenient(rest, after, tools) {
            if let Some(resolved) = tools.resolve(&call.name) {
                call.name = resolved.to_string();
                calls.push(call);
            }
        }
        if calls.is_empty() {
            content.push_str(&rest[piece.cut..]);
        }
    }
    DsmlReply { reasoning, content, calls }
}

struct PendingInvoke {
    id: String,
    name: String,
    args: Vec<(String, Value)>,
    seen: HashSet<String>,
    closed: bool,
}

fn parse_invokes_lenient(text: &str, start: usize, tools: &DsmlTools) -> Vec<DsmlCall> {
    let mut calls = Vec::new();
    let mut pos = start;
    let mut current: Option<PendingInvoke> = None;

    let flush_current = |calls: &mut Vec<DsmlCall>, cur: Option<PendingInvoke>| {
        if let Some(inv) = cur {
            let arguments = if inv.args.is_empty() {
                "{}".to_string()
            } else {
                let mut s = String::new();
                for (i, (k, v)) in inv.args.iter().enumerate() {
                    let _ = write_arg_fragment(&mut s, i == 0, k, v);
                }
                s.push('}');
                s
            };
            calls.push(DsmlCall { id: inv.id, name: inv.name, arguments, closed: inv.closed });
        }
    };

    while let Some((event, _)) = next_structural_event(text, pos, Markers::default()) {
        match event {
            BlockEvent::BlockClose(_) => {
                flush_current(&mut calls, current.take());
                break;
            }
            BlockEvent::InvokeOpen(head) => {
                flush_current(&mut calls, current.take());
                let id = format!("call_{}", calls.len());
                pos = head.span.end;
                current = Some(PendingInvoke {
                    id,
                    name: head.name,
                    args: Vec::new(),
                    seen: HashSet::new(),
                    closed: false,
                });
            }
            BlockEvent::InvokeClose(span) => {
                if let Some(cur) = current.as_mut() {
                    cur.closed = true;
                }
                flush_current(&mut calls, current.take());
                pos = span.end;
            }
            BlockEvent::ParamOpen(head) => {
                let Some(close) = param_close(text, head.end) else {
                    // Unterminated parameter at EOF.
                    break;
                };
                if let Some(cur) = current.as_mut() {
                    if cur.seen.insert(head.name.clone()) {
                        let raw = &text[head.end..close.start];
                        let (prop, root) = tools.prop_with_root(&cur.name, &head.name);
                        let val = lenient_param_value(raw, head.is_string, prop, root);
                        cur.args.push((head.name, val));
                    }
                }
                pos = close.end;
            }
        }
    }
    flush_current(&mut calls, current.take());
    calls
}
