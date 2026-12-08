//! E1 mirror tests of server/tool_requests.py (rust/crucible-server/src/tool_requests.rs): chat_messages,
//! normalize_message, validate_choice and function_name. validate_tools is out of scope (another port); the tests that
//! reach it through validate_request stay here. Expected values are the Python outputs (e1gen/gen_tool_requests.py).
mod e1_common;
use crucible_server::tool_requests::chat_messages;
use crucible_server::Value;
#[allow(unused_imports)]
use e1_common::*;

/// api.chat_messages(json.loads(messages)) with no vision.
// ApiError is large; the crate allows this lint too (src/lib.rs:7).
#[allow(clippy::result_large_err)]
fn cm(messages: &str) -> Result<Vec<Value>, crucible_server::error::ApiError> {
    let mut images = vec![];
    chat_messages(Some(&j(messages)), None, &mut images)
}

#[track_caller]
fn check_cm(messages: &str, expected: Result<&str, (&str, Option<&str>, u16)>) {
    match expected {
        Ok(json) => {
            assert_py_eq(&Value::List(cm(messages).unwrap_or_else(|e| panic!("{messages}: {}", e.message))), &j(json))
        }
        Err((message, param, status)) => expect_err(cm(messages), message, param, status),
    }
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_hermes_shape
#[test]
fn reasoning_alias_hermes_shape() {
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "plan", "reasoning_content": "plan"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "plan", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_reasoning_only_is_reasoning_content
#[test]
fn reasoning_alias_reasoning_only_is_reasoning_content() {
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "plan"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "plan", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": "plan"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "plan", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    assert_py_eq(&Value::List(cm(r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "plan"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#).unwrap()), &Value::List(cm(r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": "plan"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#).unwrap()));
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_alias_on_every_role_that_takes_reasoning_content
#[test]
fn reasoning_alias_alias_on_every_role_that_takes_reasoning_content() {
    check_cm(
        r#"[{"role": "system", "content": "s", "reasoning": "r0"}, {"role": "user", "content": "u", "reasoning": "r1"}, {"role": "assistant", "content": "", "reasoning": "r2", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "t", "reasoning": "r3"}]"#,
        Ok(
            r#"[{"role": "system", "content": "s", "reasoning_content": "r0"}, {"role": "user", "content": "u", "reasoning_content": "r1"}, {"role": "assistant", "content": "", "reasoning_content": "r2", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "t", "reasoning_content": "r3", "tool_call_id": "call_1"}]"#,
        ),
    );
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_different_values_name_field_and_index
#[test]
fn reasoning_alias_different_values_name_field_and_index() {
    check_cm(r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "alpha secret", "reasoning_content": "beta secret"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#, Err(("messages[2] has reasoning and reasoning_content with different text. Send one of them, or the same text in both.", Some("messages"), 400)));
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_empty_or_null_is_absent
#[test]
fn reasoning_alias_empty_or_null_is_absent() {
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "one", "reasoning_content": ""}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "one", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "", "reasoning_content": "two"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "two", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": ""}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": ""}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "", "reasoning_content": ""}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "", "reasoning_content": null}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": "one", "reasoning_content": null}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "one", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": null, "reasoning_content": "two"}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "two", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": null}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": null}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": null, "reasoning_content": ""}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": null, "reasoning_content": null}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Ok(
            r#"[{"role": "system", "content": "rules", "reasoning_content": ""}, {"role": "user", "content": "read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "print(1)", "reasoning_content": "", "tool_call_id": "call_1"}]"#,
        ),
    );
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_non_string_reasoning_names_field_and_index
#[test]
fn reasoning_alias_non_string_reasoning_names_field_and_index() {
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": 5}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": 5}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning_content must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": ["a"]}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": ["a"]}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning_content must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": {"a": 1}}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": {"a": 1}}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning_content must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": true}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": true}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning_content must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning": 0.0}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning must be a string.", Some("messages"), 400)),
    );
    check_cm(
        r#"[{"role": "system", "content": "rules"}, {"role": "user", "content": "read a.py"}, {"role": "assistant", "content": "Reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}], "reasoning_content": 0.0}, {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"}]"#,
        Err(("messages[2] reasoning_content must be a string.", Some("messages"), 400)),
    );
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_unsupported_fields_name_fields_sorted_and_index
#[test]
fn reasoning_alias_unsupported_fields_name_fields_sorted_and_index() {
    check_cm(r#"[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "assistant", "content": "c", "zeta": 1, "foo": 2}]"#, Err(("messages[2] (assistant) has unsupported fields: foo, zeta. This role accepts: content, reasoning, reasoning_content, role, tool_calls.", Some("messages"), 400)));
    check_cm(r#"[{"role": "user", "content": "a", "tool_calls": []}]"#, Err(("messages[0] (user) has unsupported fields: tool_calls. This role accepts: content, reasoning, reasoning_content, role.", Some("messages"), 400)));
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_unsupported_field_with_unknown_role_omits_the_role
#[test]
fn reasoning_alias_unsupported_field_with_unknown_role_omits_the_role() {
    check_cm(
        r#"[{"role": "developer", "content": "a", "foo": 1}]"#,
        Err((
            "messages[0] has unsupported fields: foo. This role accepts: content, reasoning, reasoning_content, role.",
            Some("messages"),
            400,
        )),
    );
}

/// server/tests/test_tools.py::ToolRequestTests::test_tools_and_choice
#[test]
fn tools_tools_and_choice() {
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}], "tool_choice": "auto"}"#,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[
            (
                "tools",
                r#"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]"#,
            ),
            ("tool_choice", r#""auto""#),
        ]),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}], "tool_choice": "none"}"#,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[
            (
                "tools",
                r#"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]"#,
            ),
            ("tool_choice", r#""none""#),
        ]),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}], "tool_choice": "required"}"#,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[
            (
                "tools",
                r#"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]"#,
            ),
            ("tool_choice", r#""required""#),
        ]),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "read"}}}"#,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[
            (
                "tools",
                r#"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]"#,
            ),
            ("tool_choice", r#"{"type": "function", "function": {"name": "read"}}"#),
        ]),
    );
}

/// server/tests/test_tools.py::ToolRequestTests::test_multi_turn_real_template (the request part; the template render is crucible-chat)
#[test]
fn tools_multi_turn_real_template() {
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.py\", \"offset\": 4, \"flags\": {\"full\": true}}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "line four"}, {"role": "assistant", "content": "The file is ready."}, {"role": "user", "content": "Read b.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[
            (
                "messages",
                r#"[{"role": "user", "content": "Read a.py", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py", "offset": 4, "flags": {"full": true}}}}]}, {"role": "tool", "content": "line four", "reasoning_content": "", "tool_call_id": "call_1"}, {"role": "assistant", "content": "The file is ready.", "reasoning_content": ""}, {"role": "user", "content": "Read b.py", "reasoning_content": ""}]"#,
            ),
            (
                "tools",
                r#"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]"#,
            ),
        ]),
    );
}

/// server/tests/test_tools.py::ToolRequestTests::test_reject_unknown_choice_or_tool
#[test]
fn tools_reject_unknown_choice_or_tool() {
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}], "tool_choice": "bad"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("tool_choice must be auto, none, required, or one advertised function.", Some("tool_choice"), 400),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "missing"}}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("tool_choice must be auto, none, required, or one advertised function.", Some("tool_choice"), 400),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool function names must be unique.", Some("tools"), 400),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read a.py"}], "tools": [{"type": "function", "function": {"name": "bad>name"}}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("Function names must use 1 to 64 letters, digits, underscores, or hyphens.", Some("tools"), 400),
    );
}

/// server/tests/test_tools.py::ToolRequestTests::test_reject_bad_history
#[test]
fn tools_reject_bad_history() {
    check(
        r#"{"messages": [{"role": "user", "content": "Read"}, {"role": "tool", "tool_call_id": "missing", "content": "bad"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("A tool result must match one pending assistant tool call.", Some("messages"), 400),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "x", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\",\"path\":\"b\"}"}}]}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Read"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "x", "type": "function", "function": {"name": "read", "arguments": "{\"path\":NaN}"}}]}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
}

/// server/tests/test_tool_stream.py::test_a_streamed_duplicate_parameter_call_does_not_break_the_next_request (the next request; the stream is HTTP)
#[test]
fn tool_stream_a_streamed_duplicate_parameter_call_does_not_break_the_next_request() {
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": "Reading.\n", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.py\""}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[(
            "messages",
            r#"[{"role": "user", "content": "Go", "reasoning_content": ""}, {"role": "assistant", "content": "Reading.\n", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "error: the call was cut", "reasoning_content": "", "tool_call_id": "call_1"}, {"role": "user", "content": "Again", "reasoning_content": ""}]"#,
        )]),
    );
}

/// server/tests/test_tool_stream.py::test_history_still_refuses_arguments_that_no_stream_produces[9 cases]
#[test]
fn tool_stream_history_still_refuses_arguments_that_no_stream_produces() {
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\\"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\" \"b\"}"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\",\"path\":\"b\"}"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "[1"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\""}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}}"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": " "}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\","}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Err("Tool arguments must contain valid JSON without duplicate fields.", Some("messages"), 400),
    );
}

/// server/json_values.py history_arguments: the stream prefixes that its docstring names ("", a cut after a value, a cut inside a string)
#[test]
fn tool_stream_history_prefixes_that_a_stream_produces() {
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": ""}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[(
            "messages",
            r#"[{"role": "user", "content": "Go", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": {}}}]}, {"role": "tool", "content": "error: the call was cut", "reasoning_content": "", "tool_call_id": "c"}, {"role": "user", "content": "Again", "reasoning_content": ""}]"#,
        )]),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.py\""}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[(
            "messages",
            r#"[{"role": "user", "content": "Go", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "error: the call was cut", "reasoning_content": "", "tool_call_id": "c"}, {"role": "user", "content": "Again", "reasoning_content": ""}]"#,
        )]),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.py"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[(
            "messages",
            r#"[{"role": "user", "content": "Go", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}]}, {"role": "tool", "content": "error: the call was cut", "reasoning_content": "", "tool_call_id": "c"}, {"role": "user", "content": "Again", "reasoning_content": ""}]"#,
        )]),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\",\"offset\":4"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[(
            "messages",
            r#"[{"role": "user", "content": "Go", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": {"path": "a", "offset": 4}}}]}, {"role": "tool", "content": "error: the call was cut", "reasoning_content": "", "tool_call_id": "c"}, {"role": "user", "content": "Again", "reasoning_content": ""}]"#,
        )]),
    );
    check(
        r##"{"messages": [{"role": "user", "content": "Go"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c", "content": "error: the call was cut"}, {"role": "user", "content": "Again"}], "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}]}"##,
        "chat",
        &opts("crucible"),
        Expect::Fields(&[(
            "messages",
            r#"[{"role": "user", "content": "Go", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": {}}}]}, {"role": "tool", "content": "error: the call was cut", "reasoning_content": "", "tool_call_id": "c"}, {"role": "user", "content": "Again", "reasoning_content": ""}]"#,
        )]),
    );
}
