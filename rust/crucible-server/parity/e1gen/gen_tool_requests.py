"""tests/e1_tool_requests.rs: the Python unit tests of server/tool_requests.py (not validate_tools)."""
import json
from gen import RustFile, rs_str, rs_opt_str, jlit, outcome, ApiError
from server.api import chat_messages
from server import tool_requests as tr

F = RustFile("e1_tool_requests", """
E1 mirror tests of server/tool_requests.py (rust/crucible-server/src/tool_requests.rs): chat_messages,
normalize_message, validate_choice and function_name. validate_tools is out of scope (another port); the tests that
reach it through validate_request stay here. Expected values are the Python outputs (e1gen/gen_tool_requests.py).
""", uses=["crucible_server::tool_requests::chat_messages", "crucible_server::Value"],
    helpers="""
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
        Ok(json) => assert_py_eq(&Value::List(cm(messages).unwrap_or_else(|e| panic!("{messages}: {}", e.message))), &j(json)),
        Err((message, param, status)) => expect_err(cm(messages), message, param, status),
    }
}
""")


def cm(t, messages, want=None):
    status, value = outcome(chat_messages, messages)
    if want and status != want:
        raise AssertionError(f"{t.name}: {status} {value}")
    if status == "ok":
        t.raw(f"check_cm({jlit(messages)}, Ok({jlit(list(value))}));")
    else:
        t.raw(f"check_cm({jlit(messages)}, Err(({rs_str(str(value))}, {rs_opt_str(value.param)}, {value.status})));")
    return value


# ---- server/tests/test_reasoning_alias.py
CALL = dict(id="call_1", type="function", function=dict(name="read", arguments='{"path": "a.py"}'))


def hermes(**assistant):
    return [dict(role="system", content="rules"), dict(role="user", content="read a.py"),
            dict(role="assistant", content="Reading.", tool_calls=[CALL]) | assistant,
            dict(role="tool", tool_call_id="call_1", content="print(1)")]


T = "server/tests/test_reasoning_alias.py::ReasoningAliasTests::"
t = F.test("reasoning_alias_hermes_shape", T + "test_hermes_shape")
cm(t, hermes(reasoning="plan", reasoning_content="plan"), "ok")
t = F.test("reasoning_alias_reasoning_only_is_reasoning_content", T + "test_reasoning_only_is_reasoning_content")
cm(t, hermes(reasoning="plan"), "ok")
cm(t, hermes(reasoning_content="plan"), "ok")
t.raw(f"assert_py_eq(&Value::List(cm({jlit(hermes(reasoning='plan'))}).unwrap()), &Value::List(cm({jlit(hermes(reasoning_content='plan'))}).unwrap()));")
t = F.test("reasoning_alias_alias_on_every_role_that_takes_reasoning_content", T + "test_alias_on_every_role_that_takes_reasoning_content")
cm(t, [dict(role="system", content="s", reasoning="r0"), dict(role="user", content="u", reasoning="r1"),
       dict(role="assistant", content="", reasoning="r2", tool_calls=[CALL]),
       dict(role="tool", tool_call_id="call_1", content="t", reasoning="r3")], "ok")
t = F.test("reasoning_alias_different_values_name_field_and_index", T + "test_different_values_name_field_and_index")
e = cm(t, hermes(reasoning="alpha secret", reasoning_content="beta secret"), "err")
assert "secret" not in str(e)
t = F.test("reasoning_alias_empty_or_null_is_absent", T + "test_empty_or_null_is_absent")
for empty in ("", None):
    cm(t, hermes(reasoning="one", reasoning_content=empty), "ok")
    cm(t, hermes(reasoning=empty, reasoning_content="two"), "ok")
    cm(t, hermes(reasoning_content=empty), "ok")
    cm(t, hermes(reasoning=empty), "ok")
    for other in ("", None):
        cm(t, hermes(reasoning=empty, reasoning_content=other), "ok")
t = F.test("reasoning_alias_non_string_reasoning_names_field_and_index", T + "test_non_string_reasoning_names_field_and_index")
for value in (5, ["a"], dict(a=1), True, 0.0):
    cm(t, hermes(reasoning=value), "err")
    cm(t, hermes(reasoning_content=value), "err")
t = F.test("reasoning_alias_unsupported_fields_name_fields_sorted_and_index", T + "test_unsupported_fields_name_fields_sorted_and_index")
cm(t, [dict(role="user", content="a"), dict(role="assistant", content="b"), dict(role="assistant", content="c", zeta=1, foo=2)], "err")
cm(t, [dict(role="user", content="a", tool_calls=[])], "err")
t = F.test("reasoning_alias_unsupported_field_with_unknown_role_omits_the_role", T + "test_unsupported_field_with_unknown_role_omits_the_role")
cm(t, [dict(role="developer", content="a", foo=1)], "err")

# ---- server/tests/test_tools.py ToolRequestTests (validate_request with tools and history)
TOOLS = [dict(type="function", function=dict(name="read", description="Read a file.", parameters=dict(
    type="object", properties=dict(path=dict(type="string"), offset=dict(type="integer"),
                                   flags=dict(type="object")), required=["path"], additionalProperties=False)))]


def treq(**options):
    return dict(messages=[dict(role="user", content="Read a.py")], tools=TOOLS) | options


T = "server/tests/test_tools.py::ToolRequestTests::"
t = F.test("tools_tools_and_choice", T + "test_tools_and_choice")
for choice in ("auto", "none", "required", dict(type="function", function=dict(name="read"))):
    t.vr(treq(tool_choice=choice), fields=("tools", "tool_choice"), want="ok")
t = F.test("tools_multi_turn_real_template", T + "test_multi_turn_real_template (the request part; the template render is crucible-chat)")
messages = [dict(role="user", content="Read a.py"),
            dict(role="assistant", content=None, tool_calls=[dict(id="call_1", type="function", function=dict(
                name="read", arguments=json.dumps(dict(path="a.py", offset=4, flags={"full": True}))))]),
            dict(role="tool", tool_call_id="call_1", content="line four"),
            dict(role="assistant", content="The file is ready."), dict(role="user", content="Read b.py")]
t.vr(treq(messages=messages), fields=("messages", "tools"), want="ok")
t = F.test("tools_reject_unknown_choice_or_tool", T + "test_reject_unknown_choice_or_tool")
for options in (dict(tool_choice="bad"), dict(tool_choice=dict(type="function", function=dict(name="missing"))),
                dict(tools=[TOOLS[0], TOOLS[0]]), dict(tools=[dict(type="function", function=dict(name="bad>name"))])):
    t.vr(treq(**options), want="err")
t = F.test("tools_reject_bad_history", T + "test_reject_bad_history")
user = dict(role="user", content="Read")
for messages in ([user, dict(role="tool", tool_call_id="missing", content="bad")],
                 [user, dict(role="assistant", content=None, tool_calls=[dict(id="x", type="function", function=dict(
                     name="read", arguments='{"path":"a","path":"b"}'))])],
                 [user, dict(role="assistant", content=None, tool_calls=[dict(id="x", type="function", function=dict(
                     name="read", arguments='{"path":NaN}'))])]):
    t.vr(treq(messages=messages), want="err")


# ---- server/tests/test_tool_stream.py (next_request: the history of a streamed call goes back through validate_request)
from server.tests.test_tool_stream import MORE_TOOLS  # noqa: E402


def next_request_body(content, calls):
    messages = [dict(role="user", content="Go"), dict(role="assistant", content=content or None, tool_calls=calls)]
    messages += [dict(role="tool", tool_call_id=c["id"], content="error: the call was cut") for c in calls]
    return dict(messages=messages + [dict(role="user", content="Again")], tools=MORE_TOOLS)


T = "server/tests/test_tool_stream.py::"
t = F.test("tool_stream_a_streamed_duplicate_parameter_call_does_not_break_the_next_request",
           T + "test_a_streamed_duplicate_parameter_call_does_not_break_the_next_request (the next request; the stream is HTTP)")
call = dict(id="call_1", type="function", function=dict(name="read", arguments='{"path":"a.py"'))
t.vr(next_request_body("Reading.\n", [call]), fields=("messages",), want="ok")
t = F.test("tool_stream_history_still_refuses_arguments_that_no_stream_produces",
           T + "test_history_still_refuses_arguments_that_no_stream_produces[9 cases]")
for arguments in ['{"path":"a\\', '{"path":"a" "b"}', '{"path":"a","path":"b"}',
                  '[1', '{"path":', '{"path"', '{"path":"a"}}', ' ', '{"path":"a",']:
    t.vr(next_request_body(None, [dict(id="c", type="function", function=dict(name="read", arguments=arguments))]), want="err")
t = F.test("tool_stream_history_prefixes_that_a_stream_produces",
           "server/json_values.py history_arguments: the stream prefixes that its docstring names (\"\", a cut after a value, a cut inside a string)")
for arguments in ['', '{"path":"a.py"', '{"path":"a.py', '{"path":"a","offset":4', '{}']:
    t.vr(next_request_body(None, [dict(id="c", type="function", function=dict(name="read", arguments=arguments))]),
         fields=("messages",), want="ok")

GAP = "json_values.history_arguments is not ported: no duplicate-key or NaN refusal, no stream-prefix repair"
for name in ("tools_reject_bad_history", "tool_stream_a_streamed_duplicate_parameter_call_does_not_break_the_next_request",
             "tool_stream_history_still_refuses_arguments_that_no_stream_produces", "tool_stream_history_prefixes_that_a_stream_produces"):
    F.ignore(name, GAP)
F.write()
