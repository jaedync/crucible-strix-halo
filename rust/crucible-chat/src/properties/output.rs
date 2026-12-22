use super::{functions, value};
use crate::tools::output::{Flavor, ToolOutput, ToolRequest};
use crate::Value;
use serde_json::json;

pub(super) fn request(strict: bool) -> ToolRequest {
    let tool = value(json!({"type":"function","function":{
        "name":"f", "strict":strict, "parameters":{"type":"object","additionalProperties":false,
        "properties":{"x":{"type":"object"},"雪":{"type":"string"}}}
    }}));
    ToolRequest { tools: vec![tool], tool_choice: Value::str("auto"), parallel_tool_calls: true, constraint: false }
}

#[derive(Debug, PartialEq)]
pub(super) struct Output {
    pub content: String,
    pub calls: Vec<(String, serde_json::Value)>,
    pub reason: String,
    pub invalid: Option<String>,
}

/// Match each delta to its final call, including the ID sent in the first delta.
fn check_deltas(calls: &[Value], deltas: &[Value]) {
    let mut args = vec![String::new(); calls.len()];
    let mut starts = 0;
    for delta in deltas {
        for item in delta.get("tool_calls").unwrap().as_list().unwrap() {
            let Some(Value::Int(i)) = item.get("index") else { panic!("missing index") };
            let i = usize::try_from(*i).unwrap();
            let f = item.get("function").unwrap();
            if let Some(id) = item.get("id") {
                assert_eq!(i, starts);
                starts += 1;
                assert_eq!(id.as_str().unwrap(), calls[i].get("id").unwrap().as_str().unwrap());
                assert_eq!(
                    f.get("name").unwrap().as_str(),
                    calls[i].get("function").unwrap().get("name").unwrap().as_str()
                );
            }
            if let Some(part) = f.get("arguments") {
                args[i].push_str(part.as_str().unwrap());
            }
        }
    }
    assert_eq!(starts, calls.len());
    for (text, call) in args.iter().zip(calls) {
        assert_eq!(text, call.get("function").unwrap().get("arguments").unwrap().as_str().unwrap());
    }
}

pub(super) fn parse(flavor: Flavor, req: &ToolRequest, pieces: &[&str]) -> Output {
    run(flavor, req, pieces, true)
}

pub(super) fn batch(flavor: Flavor, req: &ToolRequest, input: &str) -> Output {
    run(flavor, req, &[input], false)
}

fn run(flavor: Flavor, req: &ToolRequest, pieces: &[&str], streaming: bool) -> Output {
    let mut stream = ToolOutput::new(flavor, req.clone(), streaming, false).unwrap();
    let mut deltas = Vec::new();
    let mut emitted = String::new();
    for piece in pieces {
        emitted.push_str(&stream.feed(piece).unwrap());
        deltas.extend(stream.take_deltas());
    }
    let open_at_end = stream.open_call().unwrap();
    let (message, tail, reason) = stream.finish("stop").unwrap();
    deltas.extend(tail);
    let calls = message.get("tool_calls").and_then(Value::as_list).unwrap_or_default();
    let content = message.get("content").unwrap().as_str().unwrap_or_default().to_owned();
    assert!(content.starts_with(&emitted));
    if !calls.is_empty() {
        // Without a grammar, valid calls stand before a malformed or cut call.
        let ended = stream.invalid.is_some() && !req.constraint;
        assert!(!open_at_end || ended, "completed {flavor:?} calls must not leave open_call() true");
        assert!(emitted == content || ended);
        check_deltas(calls, &deltas);
    } else if !deltas.is_empty() {
        assert_eq!(reason, "length");
    }
    Output { content, calls: functions(calls), reason, invalid: stream.invalid }
}
