//! The call syntax that the server adds when tool_choice is auto and no tool is strict. The client did not ask for it.
//! So it must not fail a request, hold back the headers, or change the call forms that the reader accepts.
use crate::error::ApiError;
use crate::request::Request;
use crucible_chat::exact_cache::{value_bytes, ExactCache};
use crucible_chat::Value;
use std::sync::Arc;

/// The call syntax of each list of tool names.
pub(super) static CALLS: ExactCache<Option<Value>> = ExactCache::new();

/// The mark of an implicit constraint. The engine then holds the calls only: a thought keeps all of its tokens.
pub(super) const MARK: &str = "implicit";

/// The call syntax for these tools, from the cache or from build. It reads only the names of the tools and the options:
/// the schema of a tool that is not strict is not in the grammar.
pub(super) fn call_syntax(
    tools: &[Value],
    options: &str,
    build: impl FnOnce() -> Result<Option<Value>, ApiError>,
) -> Result<Option<Value>, ApiError> {
    let names: Vec<Value> = tools.iter().map(|tool| Value::str(super::function_name(tool))).collect();
    let bytes = |constraint: &Option<Value>| constraint.as_ref().map_or(0, value_bytes);
    CALLS.get_or_compute(options, &[&names], bytes, build).map(Arc::unwrap_or_clone)
}

/// True for a constraint that the client did not ask for.
pub fn is_implicit(constraint: &Value) -> bool {
    constraint.get(MARK).is_some()
}

/// The constraint that the client asked for: a response format, a strict tool or a forced call.
pub fn requested(request: &Request) -> Option<&Value> {
    request.constraint.as_ref().filter(|constraint| !is_implicit(constraint))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{validate_request, ValidateOptions};
    use crate::dict;

    /// A request with one tool. The schema of the tool has no grammar form.
    fn request(form: Option<&str>, structured: bool, more: &str) -> Request {
        validate(form, structured, more).unwrap_or_else(|e| panic!("{more}: {}", e.message))
    }

    fn validate(form: Option<&str>, structured: bool, more: &str) -> Result<Request, ApiError> {
        let mut options = ValidateOptions::new("m");
        options.structured = structured;
        options.call_form = form.map(Into::into);
        let body = format!(
            r##"{{"messages": [{{"role": "user", "content": "hi"}}], "tools": [{{"type": "function", "function": {{
            "name": "run", "parameters": {{"type": "object", "properties": {{"x": {{"pattern": "(?<=a)b"}}}}}}}}}}]{more}}}"##
        );
        let body = crucible_chat::pyjson::loads(&body).unwrap();
        validate_request(&body, "chat", &options)
    }

    #[test]
    fn a_nemochonk_request_with_tools_has_the_call_syntax() {
        for more in ["", r#", "tool_choice": "auto", "stop": ["END"]"#, r#", "parallel_tool_calls": false"#] {
            let request = request(Some("nemochonk"), true, more);
            assert!(request.constraint.as_ref().is_some_and(is_implicit), "{more}");
            assert!(requested(&request).is_none(), "{more}");
        }
    }

    #[test]
    fn a_request_that_cannot_have_a_constraint_stays_free() {
        assert!(request(Some("nemochonk"), true, r#", "ignore_eos": true"#).constraint.is_none());
        assert!(request(Some("nemochonk"), false, "").constraint.is_none(), "an engine without structured output");
        for form in [None, Some("flashnext"), Some("qwen4"), Some("hy4"), Some("deepseekv41"), Some("glm5next")] {
            assert!(request(form, true, "").constraint.is_none(), "{form:?}");
        }
    }

    /// The client knows nothing of the constraint, so no error names it.
    #[test]
    fn a_refused_request_keeps_its_first_error() {
        let logprobs = r#", "logprobs": true, "top_logprobs": 2"#;
        let [plain, tools] = [None, Some("nemochonk")].map(|form| validate(form, true, logprobs).err().unwrap());
        assert_eq!((plain.message, plain.param), (tools.message, tools.param));
    }

    #[test]
    fn a_constraint_that_the_client_asked_for_is_not_implicit() {
        let format = r#", "response_format": {"type": "json_object"}"#;
        for more in [r#", "tool_choice": "required""#, r#", "tool_choice": "none""#, format] {
            let request = request(Some("nemochonk"), true, more);
            assert!(request.constraint.is_some() && requested(&request).is_some(), "{more}");
        }
        let strict = dict! {"kind" => "structural_tag", "spec" => "{}"};
        assert!(!is_implicit(&Value::Dict(strict)));
    }
}
