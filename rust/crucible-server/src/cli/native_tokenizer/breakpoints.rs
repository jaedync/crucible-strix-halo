//! Cache-breakpoint sentinel splicing helpers for NativeTokenizer (ANTHROPIC-02).
use crate::request::CacheBreakpoint;
use crucible_chat::Value;

pub(super) const BREAKPOINT_SENTINEL: &str = "\u{2063}crucible-cache-bp-9f4e2a\u{2063}";

/// The result that renders first of those that the client sent after message msg_idx for the same calls.
pub(super) fn first_later_result(messages: &[Value], msg_idx: usize) -> Option<usize> {
    let is_result = |m: &Value| m.get("role").and_then(Value::as_str) == Some("tool");
    let turn = messages.get(..=msg_idx)?.iter().rposition(|m| !is_result(m))?;
    let calls = messages[turn].get("tool_calls").and_then(Value::as_list)?;
    let later: Vec<Option<&str>> = messages[msg_idx + 1..]
        .iter()
        .take_while(|m| is_result(m))
        .map(|m| m.get("tool_call_id").and_then(Value::as_str))
        .collect();
    let mut called = calls.iter().filter_map(|call| call.get("id").and_then(Value::as_str));
    called.find_map(|id| later.iter().position(|result| *result == Some(id))).map(|at| msg_idx + 1 + at)
}

/// Put the sentinel at the start of a message.
pub(super) fn splice_sentinel_at_start(messages: &[Value], msg_idx: usize) -> Option<Vec<Value>> {
    let mut probe_msgs = messages.to_vec();
    let Value::Dict(msg_dict) = probe_msgs.get_mut(msg_idx)? else {
        return None;
    };
    match msg_dict.get_mut("content") {
        Some(Value::Str(s)) => s.insert_str(0, BREAKPOINT_SENTINEL),
        Some(Value::List(parts)) => {
            parts.insert(0, Value::Dict(crate::dict! {"type" => "text", "text" => BREAKPOINT_SENTINEL}));
        }
        Some(slot @ Value::Null) => *slot = Value::str(BREAKPOINT_SENTINEL),
        None => {
            msg_dict.insert("content".into(), Value::str(BREAKPOINT_SENTINEL));
        }
        _ => return None,
    }
    Some(probe_msgs)
}

fn trim_trailing_text_parts(parts: &mut [Value]) {
    for part in parts.iter_mut().rev() {
        let Value::Dict(d) = part else { break };
        let Some(Value::Str(s)) = d.get_mut("text") else { break };
        let len = crucible_chat::pystr::rstrip(s).len();
        s.truncate(len);
        if !s.is_empty() {
            break;
        }
    }
}

/// Clone the full `messages` slice and splice `BREAKPOINT_SENTINEL` in place at the breakpoint target.
/// When `trim_end` is true, strip trailing whitespace at message boundaries so templates using `|trim`
/// or `rstrip` still align with the real prompt tokens.
pub(super) fn splice_breakpoint_in_place(
    messages: &[Value],
    bp: &CacheBreakpoint,
    trim_end: bool,
) -> Option<Vec<Value>> {
    match *bp {
        CacheBreakpoint::MessagePart { msg_idx, part_idx, text_byte_end } => {
            if msg_idx >= messages.len() {
                return None;
            }
            let mut probe_msgs = messages.to_vec();
            let Value::Dict(msg_dict) = &mut probe_msgs[msg_idx] else { return None };
            match msg_dict.get_mut("content") {
                Some(Value::Str(s)) => {
                    let end = text_byte_end?;
                    if end > s.len() || !s.is_char_boundary(end) {
                        return None;
                    }
                    let tail = &s[end..];
                    let at_end = trim_end && crucible_chat::pystr::strip(tail).is_empty();
                    let head = if at_end { crucible_chat::pystr::rstrip(&s[..end]) } else { &s[..end] };
                    let mut mutated = String::with_capacity(head.len() + BREAKPOINT_SENTINEL.len() + tail.len());
                    mutated.push_str(head);
                    mutated.push_str(BREAKPOINT_SENTINEL);
                    if !at_end {
                        mutated.push_str(tail);
                    }
                    *s = mutated;
                }
                Some(Value::List(parts)) => {
                    if part_idx >= parts.len() {
                        return None;
                    }
                    let tail_blank = trim_end
                        && parts[part_idx + 1..].iter().all(|p| {
                            p.get("text")
                                .and_then(Value::as_str)
                                .is_some_and(|t| crucible_chat::pystr::strip(t).is_empty())
                        });
                    if tail_blank {
                        parts.truncate(part_idx + 1);
                        trim_trailing_text_parts(parts);
                    }
                    parts.insert(
                        part_idx + 1,
                        Value::Dict(crate::dict! {"type" => "text", "text" => BREAKPOINT_SENTINEL}),
                    );
                }
                _ => return None,
            }
            Some(probe_msgs)
        }
        CacheBreakpoint::Message(msg_idx) => {
            if msg_idx + 1 >= messages.len() {
                return None;
            }
            let has_tool_calls = messages[msg_idx]
                .get("tool_calls")
                .and_then(Value::as_list)
                .is_some_and(|l| !l.is_empty());
            if has_tool_calls {
                return splice_sentinel_at_start(messages, msg_idx + 1);
            }
            let mut probe_msgs = messages.to_vec();
            let Value::Dict(msg_dict) = &mut probe_msgs[msg_idx] else { return None };
            match msg_dict.get_mut("content") {
                Some(Value::Str(s)) => {
                    if trim_end {
                        let len = crucible_chat::pystr::rstrip(s).len();
                        s.truncate(len);
                    }
                    s.push_str(BREAKPOINT_SENTINEL);
                }
                Some(Value::List(parts)) => {
                    if trim_end {
                        trim_trailing_text_parts(parts);
                    }
                    parts.push(Value::Dict(crate::dict! {"type" => "text", "text" => BREAKPOINT_SENTINEL}));
                }
                Some(slot @ Value::Null) => *slot = Value::str(BREAKPOINT_SENTINEL),
                None => {
                    msg_dict.insert("content".into(), Value::str(BREAKPOINT_SENTINEL));
                }
                _ => return None,
            }
            Some(probe_msgs)
        }
        CacheBreakpoint::Tool(_) => None,
    }
}
