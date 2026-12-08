//! Shim of server/structured.py for the batch backend. Each item names its structured.py original and has the
//! signature of crate::structured (m2-struct), so the merge points these at the real port with a one-line change.
use crate::request::Request;
use crucible_chat::Value;

/// structured.py: ENGINE_CODES (fixed engine refusals of a constrained open and the client's 400 message)
pub static ENGINE_CODES: &[(&str, &str)] = &[
    ("constraint_compile", "The response format or strict tool schema does not compile to a grammar."),
    ("constraint_kind", "The structured output kind is not supported."),
    ("constraint_spec", "The structured output spec is invalid."),
    ("constraint_unsupported", "This engine has no structured output."),
    ("constraint_stop", "A structured output request must stop on the end-of-turn token."),
    ("constraint_replay", "The output so far does not match the structured output constraint."),
    ("constraint_from", "The structured output start is outside the prompt."),
    ("constraint_vocab", "The engine could not read the tokenizer for structured output."),
    ("constraint_scoring", "logprobs is not supported with structured output."),
];

/// structured.py: ENGINE_TEXTS (the compile helper's refusals)
pub static ENGINE_TEXTS: &[(&str, &str)] = &[
    (
        "constraint_limit: the grammar compile exceeds kHelperDeadlineMs = 5000",
        "The response format or strict tool schema exceeds the grammar compile time limit (5 s).",
    ),
    (
        "constraint_limit: the grammar compile exceeds kHelperMemoryBytes = 2 GiB",
        "The response format or strict tool schema exceeds the grammar compile memory limit (2 GiB).",
    ),
    (
        "constraint_limit: the compiled grammar exceeds kMaxGrammarBytes = 128 MiB",
        "The response format or strict tool schema exceeds the compiled grammar size limit (128 MiB).",
    ),
    (
        "constraint_compile: the grammar compiler stopped on this schema",
        "The grammar compiler stopped on this response format or strict tool schema.",
    ),
    (
        "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB",
        "The structured output spec exceeds its size limit (1 MiB).",
    ),
    (
        "constraint_busy: the grammar compile queue is full (kCompileQueue = 8)",
        "The engine is compiling too many structured output grammars. Retry the request.",
    ),
];

/// structured.py: PENDING_CODE
pub const PENDING_CODE: &str = "constraint_pending";
/// structured.py: COMPILE_POLL_SECONDS
pub const COMPILE_POLL_SECONDS: f64 = 0.02;
/// structured.py: COMPILE_WAIT_SECONDS
pub const COMPILE_WAIT_SECONDS: f64 = 120.0;
/// structured.py: COMPILE_TIMEOUT
pub const COMPILE_TIMEOUT: &str =
    "The engine did not compile the structured output grammar in time. Retry the request.";
/// structured.py: DEAD_END_TEXT
pub const DEAD_END_TEXT: &str = "constraint_dead_end: the grammar has no legal token";
/// structured.py: DEAD_END
pub const DEAD_END: &str =
    "The structured output grammar has no legal next token. Check the schema, or retry the request.";
/// structured.py: BUSY_CODE
pub const BUSY_CODE: &str = "constraint_busy";

/// message.split(":", 1)[0]
fn code(message: &str) -> &str {
    message.split(':').next().unwrap_or(message)
}

/// structured.py: engine_constraint. The constraint object of the engine line with its phase.
pub fn engine_constraint(request: &Request) -> Option<Value> {
    let constraint = request.constraint.as_ref()?;
    let reasoning = i64::from(request.kind == "chat" && request.enable_thinking);
    let mut d = crucible_chat::Dict::new();
    d.insert("kind".into(), constraint.get("kind").cloned().unwrap_or(Value::Null));
    d.insert("spec".into(), constraint.get("spec").cloned().unwrap_or(Value::Null));
    d.insert("reasoning".into(), Value::Int(reasoning));
    Some(Value::Dict(d))
}

/// structured.py: engine_refusal. The client's message for an engine refusal that names a constraint code.
pub fn engine_refusal(message: Option<&str>) -> Option<&'static str> {
    let message = message?;
    if let Some((_, text)) = ENGINE_TEXTS.iter().find(|(k, _)| *k == message) {
        return Some(text);
    }
    let code = code(message);
    ENGINE_CODES.iter().find(|(k, _)| *k == code).map(|(_, text)| *text)
}

/// structured.py: refusal_status
pub fn refusal_status(message: Option<&str>) -> u16 {
    match message {
        Some(m) if code(m) == BUSY_CODE => 503,
        _ => 400,
    }
}

/// structured.py: pending. True for the engine's refusal of an open whose grammar still compiles.
pub fn pending(message: Option<&str>) -> bool {
    message.is_some_and(|m| code(m) == PENDING_CODE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_texts_and_status() {
        assert!(pending(Some("constraint_pending: the grammar is not compiled yet")));
        assert!(!pending(Some("constraint_busy: x")) && !pending(None));
        assert_eq!(refusal_status(Some("constraint_busy: the grammar compile queue is full (kCompileQueue = 8)")), 503);
        assert_eq!(refusal_status(Some("constraint_compile: x")), 400);
        assert_eq!(
            engine_refusal(Some("constraint_compile: the schema does not compile to a grammar")),
            Some("The response format or strict tool schema does not compile to a grammar.")
        );
        assert_eq!(engine_refusal(Some("no free sequence slot")), None);
        assert_eq!(engine_refusal(None), None);
    }
}
