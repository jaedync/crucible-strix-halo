"""tests/e1_api.rs: the Python unit tests of server/api.py (validate_request and its helpers)."""
import math
from gen import RustFile, rs_str, jlit
from server.api import ServerDefaults, VOCAB

F = RustFile("e1_api", """
E1 mirror tests of server/api.py (rust/crucible-server/src/api.rs): validate_request, thinking_controls,
thinking_budget and ServerDefaults, as the Python unit tests call them. Each test names its Python original.
Every expected value is the Python output of the same call (e1gen/gen_api.py).
""", uses=["crucible_server::api::{MaxDefault, ServerDefaults}"])


# ---- server/tests/test_api.py
def valid(**options):
    return dict(model="crucible", messages=[dict(role="user", content="hello")], max_tokens=8, temperature=0) | options


T = "server/tests/test_api.py::ApiTests::"
t = F.test("api_greedy_and_defaults", T + "test_greedy_and_defaults")
t.vr(valid(), want="ok")

t = F.test("api_server_mtp_window_is_the_default_and_a_client_value_wins",
           T + "test_server_mtp_window_is_the_default_and_a_client_value_wins")
for window in (0, 256, 4096):
    t.vr(valid(), default_mtp_prefix=window, want="ok")
t.vr(valid(mtp_prefix=512), default_mtp_prefix=0, want="ok")
t.vr(dict(prompt="x"), "completion", default_mtp_prefix=0, want="ok")

t = F.test("api_decode_off_switches", T + "test_decode_off_switches")
t.vr(valid(spec=0, draft_head="full", draft_q=0, mtp_prefix=0, draft_adapt=0), want="ok")

t = F.test("api_tool_fields_and_decode_controls_coexist", T + "test_tool_fields_and_decode_controls_coexist")
tool = dict(type="function", function=dict(name="lookup", parameters=dict(type="object")))
t.vr(valid(tools=[tool], tool_choice="required", parallel_tool_calls=False, temperature=0.7, seed=97, spec=3,
           draft_head="full", draft_q=0, mtp_prefix=0, draft_adapt=0, cache_control="refresh", stop="END"), want="ok")

t = F.test("api_decode_policy_limits", T + "test_decode_policy_limits")
for options in (dict(draft_q=float("nan")), dict(draft_q=1.00000001), dict(draft_q=-1),
                dict(draft_head="bad"), dict(mtp_prefix=-1), dict(mtp_prefix=262145), dict(mtp_prefix=True),
                dict(draft_adapt=-1), dict(draft_adapt=True), dict(draft_adapt=None),
                dict(draft_adapt=1, draft_head="full")):
    t.vr(valid(**options), want="err")

t = F.test("api_engine_only_draft_fields_are_not_public", T + "test_engine_only_draft_fields_are_not_public")
for field, value in (("lookup", 7), ("lookup_min", 3), ("draft_value", 1)):
    t.vr(valid(**{field: value}), want="err")

t = F.test("api_unsupported_sampling_rejected", T + "test_unsupported_sampling_rejected")
for option in (dict(logit_bias={"1": 2}), dict(repetition_penalty=2.5), dict(n=2)):
    t.vr(valid(**option), want="err")

t = F.test("api_bad_content", T + "test_bad_content")
for messages in ([], [dict(role="tool", content="x")],
                 [dict(role="user", content=[dict(type="image_url", image_url="x")])]):
    t.vr(valid(messages=messages), want="err")

t = F.test("api_bad_scalars", T + "test_bad_scalars")
for option in (dict(max_tokens=0), dict(max_tokens=True), dict(stream="true"),
               dict(spec=8), dict(enable_thinking="false"), dict(temperature=float("nan"))):
    t.vr(valid(**option), want="err")

t = F.test("api_wrong_model", T + "test_wrong_model")
t.vr(valid(model="other"), want="err")

t = F.test("api_completion", T + "test_completion")
t.vr(dict(model="crucible", prompt="hello", max_tokens=8), "completion", want="ok")


# ---- server/tests/test_sampling_api.py
def sreq(**options):
    return dict(model="crucible", prompt="hello", max_tokens=8) | options


T = "server/tests/test_sampling_api.py::SamplingApiTests::"
t = F.test("sampling_all_sampling_fields", T + "test_all_sampling_fields")
t.vr(sreq(temperature=0.7, top_k=50, top_p=0.9, min_p=0.05, seed=18446744073709551615), "completion", want="ok")

t = F.test("sampling_greedy_default_is_unchanged", T + "test_greedy_default_is_unchanged")
t.vr(sreq(), "completion", want="ok")
t.raw("""
// type(request.seed) is int and 0 <= seed < 2**64: the Rust seed is a u64.
let r = validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8}"#, "completion", &opts("crucible")).unwrap();
let _: u64 = r.seed;
""")

t = F.test("sampling_omitted_and_null_seeds_use_fresh_entropy", T + "test_omitted_and_null_seeds_use_fresh_entropy")
t.raw("""
// Python patches secrets.randbits (123, 456, 789). Rust has no seam for it: the test checks that an omitted and a null
// seed are both accepted and that three such requests draw fresh values (2**-64 chance of a false failure per pair).
let o = opts("crucible");
let first = validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7}"#, "completion", &o).unwrap();
let second = validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7}"#, "completion", &o).unwrap();
let third = validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7, "seed": null}"#, "completion", &o).unwrap();
assert_ne!(first.seed, second.seed);
assert_ne!(second.seed, third.seed);
assert_ne!(first.seed, third.seed);
""")

t = F.test("sampling_explicit_zero_seed_does_not_use_entropy", T + "test_explicit_zero_seed_does_not_use_entropy")
t.vr(sreq(seed=0), "completion", want="ok")

t = F.test("sampling_invalid_sampling_fields", T + "test_invalid_sampling_fields")
for options in (dict(temperature=True), dict(temperature=-1), dict(temperature=3),
                dict(temperature=math.nan), dict(temperature=10 ** 1000),
                dict(top_k=True), dict(top_k=-1), dict(top_k=248321), dict(top_p=1.1),
                dict(top_p=False), dict(min_p=-0.1), dict(min_p=math.inf), dict(seed=-1),
                dict(seed=True), dict(seed=1.5), dict(seed=18446744073709551616)):
    t.vr(sreq(**options), "completion", want="err")


# ---- server/tests/test_penalties.py (parametrized over the chat and the completion body)
def bodies():
    return (("chat", dict(model="crucible", messages=[{"role": "user", "content": "hi"}], max_tokens=8, seed=7)),
            ("completion", dict(model="crucible", prompt="hello", max_tokens=8, temperature=0, seed=7)))


T = "server/tests/test_penalties.py::"
FIELDS = ("presence_penalty", "frequency_penalty", "repetition_penalty")
t = F.test("penalties_accepted_values_reach_the_request", T + "test_accepted_values_reach_the_request[chat,completion]")
for kind, body in bodies():
    for field, values in (("presence_penalty", (-2, -0.5, 0.25, 1, 2.0)), ("frequency_penalty", (-2.0, -1, 0.5, 2)),
                          ("repetition_penalty", (0.01, 0.9, 1.1, 1.5, 2))):
        for value in values:
            t.vr(body | {field: value}, kind, want="ok")
    t.vr(body | dict(presence_penalty=0.5, frequency_penalty=-0.5, repetition_penalty=1.1), kind, want="ok")

t = F.test("penalties_neutral_and_null_are_the_request_without_the_field",
           T + "test_neutral_and_null_are_the_request_without_the_field[chat,completion]")
t.raw("let o = opts(\"crucible\");")
for kind, body in bodies():
    t.vr(body, kind, want="ok")
    t.raw(f"let expected = eq_form(&validate({jlit(body)}, {rs_str(kind)}, &o).unwrap());")
    for field, values in (("presence_penalty", (0, 0.0, -0.0, None)), ("frequency_penalty", (0, 0.0, -0.0, None)),
                          ("repetition_penalty", (1, 1.0, None))):
        for value in values:
            t.raw(f"assert_py_eq(&eq_form(&validate({jlit(body | {field: value})}, {rs_str(kind)}, &o).unwrap()), &expected);")
    t.raw(f"""let p = validate({jlit(body | dict(presence_penalty=-0.0))}, {rs_str(kind)}, &o).unwrap().presence_penalty;
assert_eq!(p, 0.0);
assert_eq!(p.signum(), 1.0, "math.copysign(1, presence_penalty) == 1");""")

t = F.test("penalties_values_outside_the_range_are_refused",
           T + "test_values_outside_the_range_are_refused[chat,completion]")
bad = (True, False, "0", "", [], [0], {}, math.nan, math.inf, -math.inf, 10 ** 400)
for kind, body in bodies():
    for field, low, high, outside in (("presence_penalty", "[-2", "2]", (-2.01, 2.5, 100)),
                                      ("frequency_penalty", "[-2", "2]", (-3, 2.0001)),
                                      ("repetition_penalty", "[0.01", "2]",
                                       (0, 0.0, -0.0, -1, 2.01, 3, 1e-50, 1e-38, 0.0099))):
        for value in bad + outside:
            e = t.vr(body | {field: value}, kind, want="err")
            assert e.param == field and e.status == 400 and str(e) == f"{field} must be a finite number in {low},{high}."


# ---- server/tests/test_logprobs.py
def lbody(**options):
    return dict(model="crucible", prompt=[1, 2, 3], max_tokens=1, temperature=0, logprobs=True, top_logprobs=5) | options


T = "server/tests/test_logprobs.py::LogprobsApiTests::"
t = F.test("logprobs_default_is_off", T + "test_default_is_off")
t.vr(lbody(logprobs=None, top_logprobs=None), "completion", want="ok")

t = F.test("logprobs_count_and_limits", T + "test_count_and_limits")
t.vr(lbody(seed=3), "completion", want="ok")
t.vr(lbody(top_logprobs=0, seed=3), "completion", want="ok")
for bad in (dict(top_logprobs=21), dict(top_logprobs=-1), dict(max_tokens=2), dict(stream=True),
            dict(temperature=0.5), dict(top_logprobs=True)):
    t.vr(lbody(**bad), "completion", want="err")
t.vr(dict(model="crucible", messages=[dict(role="user", content="x")], max_tokens=1, logprobs=True), "chat", want="err")


# ---- server/tests/test_thinking.py ThinkingControlsTest: resolve() reads (enable_thinking, reasoning_effort,
# preserve_thinking); the full Request is compared here.
def tbody(**fields):
    return dict(model="crucible", messages=[dict(role="user", content="Hi")]) | fields


T = "server/tests/test_thinking.py::ThinkingControlsTest::"
t = F.test("thinking_server_default_applies_without_fields", T + "test_server_default_applies_without_fields")
t.vr(tbody(), default_thinking=False, want="ok")
t.vr(tbody(), default_thinking=True, want="ok")

t = F.test("thinking_every_client_shape", T + "test_every_client_shape")
for fields in (dict(enable_thinking=True), dict(chat_template_kwargs=dict(enable_thinking=True)),
               dict(chat_template_kwargs=dict(enable_thinking=False)), dict(reasoning_effort="high"),
               dict(reasoning_effort="minimal"), dict(reasoning_effort="medium"), dict(reasoning_effort=None),
               dict(enable_thinking=False, reasoning_effort="high"),
               dict(chat_template_kwargs=dict(enable_thinking=True, preserve_thinking=False, reasoning_effort="low"))):
    t.vr(tbody(**fields), default_thinking=False, want="ok")
t.vr(tbody(reasoning_effort="none"), default_thinking=True, want="ok")
t.vr(tbody(enable_thinking=False), default_thinking=True, want="ok")

t = F.test("thinking_invalid_and_conflicting_fields", T + "test_invalid_and_conflicting_fields")
for fields in (dict(reasoning_effort="extreme"), dict(chat_template_kwargs=dict(add_vision_id=True)),
               dict(chat_template_kwargs="on"), dict(chat_template_kwargs=dict(preserve_thinking="yes")),
               dict(enable_thinking=True, chat_template_kwargs=dict(enable_thinking=False)),
               dict(reasoning_effort="low", chat_template_kwargs=dict(reasoning_effort="high"))):
    t.vr(tbody(**fields), default_thinking=False, want="err")


# ---- server/tests/test_ablation.py SelectionTests (validate_request with ablated_names and ablate_available)
SERVED, ALIAS = "crucible", "qwen3.8-flash-next"
NAMES = (f"{SERVED}-abliterated", f"{ALIAS}-abliterated")


def ab(t, body, want, available=True):
    return t.vr(body, "completion", SERVED, ablated_names=NAMES, ablate_available=available, want=want)


T = "server/tests/test_ablation.py::SelectionTests::"
t = F.test("ablation_the_served_ablated_name_selects_the_ablated_mode", T + "test_the_served_ablated_name_selects_the_ablated_mode")
ab(t, dict(model=f"{SERVED}-abliterated", prompt="x"), "ok")
t = F.test("ablation_the_model_name_abliterated_form_selects_the_ablated_mode", T + "test_the_model_name_abhiterated_form_selects_the_ablated_mode")
ab(t, dict(model=f"{ALIAS}-abliterated", prompt="x"), "ok")
t = F.test("ablation_the_body_field_selects_the_ablated_mode", T + "test_the_body_field_selects_the_ablated_mode")
ab(t, dict(prompt="x", crucible_ablate=True), "ok")
t = F.test("ablation_both_forms_together_select_the_ablated_mode", T + "test_both_forms_together_select_the_ablated_mode")
ab(t, dict(model=f"{SERVED}-abliterated", prompt="x", crucible_ablate=True), "ok")
t = F.test("ablation_the_served_name_and_no_model_are_stock", T + "test_the_served_name_and_no_model_are_stock")
ab(t, dict(model=SERVED, prompt="x"), "ok")
ab(t, dict(prompt="x"), "ok")
ab(t, dict(prompt="x", crucible_ablate=False), "ok")
t = F.test("ablation_a_false_field_with_an_ablated_name_is_an_error", T + "test_a_false_field_with_an_ablated_name_is_an_error")
for name in NAMES:
    ab(t, dict(model=name, prompt="x", crucible_ablate=False), "err")
t = F.test("ablation_the_field_must_be_a_boolean", T + "test_the_field_must_be_a_boolean")
for value in ("true", 1, None):
    ab(t, dict(prompt="x", crucible_ablate=value), "err")
t = F.test("ablation_an_unknown_model_name_is_still_a_404", T + "test_an_unknown_model_name_is_still_a_404")
for name in ("other", "qwen3.8-flash-next", f"{SERVED}-ablated"):
    ab(t, dict(model=name, prompt="x"), "err")
t = F.test("ablation_an_ablated_request_on_a_stock_engine_is_a_clear_400", T + "test_an_ablated_request_on_a_stock_engine_is_a_clear_400")
for body in (dict(model=f"{SERVED}-abliterated", prompt="x"), dict(model=f"{ALIAS}-abliterated", prompt="x"),
             dict(prompt="x", crucible_ablate=True)):
    ab(t, body, "err", available=False)


# ---- server/tests/test_server_defaults.py
CHAT = dict(model="crucible", messages=[dict(role="user", content="hi")])
T = "server/tests/test_server_defaults.py::"
t = F.test("server_defaults_no_flag_gives_the_request_that_the_server_always_made",
           T + "ServerDefaultsRequestTests::test_no_flag_gives_the_request_that_the_server_always_made")
t.vr(CHAT | dict(seed=5), want="ok")
t.vr(CHAT | dict(seed=5), defaults=ServerDefaults(), want="ok")
t.raw("""
// The Python test builds the expected Request by hand: Request("chat", "crucible", 128, 7, ...) with seed 5.
let mut expected = crucible_server::request::Request::new("chat", "crucible", 128, 7);
expected.seed = 5;
expected.messages = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}]}"#, "chat", &opts("crucible")).unwrap().messages;
let got = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "seed": 5}"#, "chat", &opts("crucible")).unwrap();
assert_py_eq(&eq_form(&got), &eq_form(&expected));
assert!(!expected.max_tokens_all);
""")



def check(t, body=None, kind="chat", want=None, **defaults):
    body = (CHAT if kind == "chat" else dict(prompt=[1, 2, 3])) | (body or {})
    return t.vr(body, kind, defaults=ServerDefaults(**defaults), want=want)


T2 = T + "SamplingDefaultsTest::"
t = F.test("server_defaults_defaults_fill_the_missing_fields", T2 + "test_defaults_fill_the_missing_fields")
check(t, dict(seed=1), temperature=0.6, top_k=20, top_p=0.95, min_p=0.05, want="ok")
t = F.test("server_defaults_a_request_field_always_wins", T2 + "test_a_request_field_always_wins")
check(t, dict(temperature=0, top_k=0, top_p=1, min_p=0), temperature=0.6, top_k=20, top_p=0.95, min_p=0.05, want="ok")
check(t, dict(temperature=1.5), temperature=0.6, want="ok")
t = F.test("server_defaults_a_bad_request_field_still_fails_with_a_default_set", T2 + "test_a_bad_request_field_still_fails_with_a_default_set")
for bad in (dict(temperature=3), dict(top_p=2), dict(top_k=-1), dict(min_p=None)):
    check(t, bad, temperature=0.6, top_p=0.9, want="err")
t = F.test("server_defaults_scoring_request_without_temperature_stays_greedy", T2 + "test_scoring_request_without_temperature_stays_greedy")
check(t, dict(max_tokens=1, logprobs=True, top_logprobs=3), kind="completion", temperature=0.6, top_p=0.95, want="ok")
check(t, dict(max_tokens=1, top_logprobs=0), kind="completion", temperature=0.6, want="ok")
t = F.test("server_defaults_scoring_request_with_its_own_temperature_is_still_refused", T2 + "test_scoring_request_with_its_own_temperature_is_still_refused")
check(t, dict(max_tokens=1, logprobs=True, temperature=0.5), kind="completion", temperature=0.6, want="err")
t = F.test("server_defaults_logprobs_off_uses_the_default", T2 + "test_logprobs_off_uses_the_default")
check(t, dict(max_tokens=1, logprobs=False), kind="completion", temperature=0.6, want="ok")
T2 = T + "DefaultMaxTokensTest::"
t = F.test("server_defaults_default_is_128_and_a_number_replaces_it", T2 + "test_default_is_128_and_a_number_replaces_it")
check(t, want="ok")
check(t, max_tokens=4096, want="ok")
t = F.test("server_defaults_request_count_wins_and_keeps_its_rules", T2 + "test_request_count_wins_and_keeps_its_rules")
for field in ("max_tokens", "max_completion_tokens"):
    check(t, {field: 64}, max_tokens="max", want="ok")
check(t, dict(max_tokens=0), max_tokens="max", want="err")
check(t, dict(max_tokens=1, max_completion_tokens=1), max_tokens="max", want="err")
t = F.test("server_defaults_max_marks_the_request", T2 + "test_max_marks_the_request")
check(t, max_tokens="max", want="ok")
t = F.test("server_defaults_logprobs_without_a_count_is_refused_as_before", T2 + "test_logprobs_without_a_count_is_refused_as_before")
check(t, dict(logprobs=True), kind="completion", max_tokens="max", want="err")

t = F.test("server_defaults_top_k_default_is_capped_at_the_vocabulary",
           T + "ServerDefaultsRequestTests::test_top_k_default_is_capped_at_the_vocabulary")
t.vr(CHAT, vocab=1000, defaults=ServerDefaults(top_k=5000), want="ok")


# ---- server/tests/test_qwen4_vendor_sampling.py (validate_request with the start-up defaults)
QCHAT = dict(messages=[dict(role="user", content="hi")])
T = "server/tests/test_qwen4_vendor_sampling.py::"
t = F.test("qwen4_vendor_flash_next_keeps_greedy_and_thinking_off",
           T + "test_flash_next_keeps_greedy_and_thinking_off (the validate_request part)")
t.vr(QCHAT, default_thinking=False, defaults=ServerDefaults(max_tokens="max"), want="ok")
t = F.test("qwen4_vendor_a_null_presence_penalty_gets_the_default", T + "test_a_null_presence_penalty_gets_the_default")
t.vr(QCHAT | dict(presence_penalty=None), defaults=ServerDefaults(presence_penalty=1.5), want="ok")
t = F.test("qwen4_vendor_the_library_default_is_unchanged", T + "test_the_library_default_is_unchanged")
t.vr(QCHAT, want="ok")
# The vendor pair: the thinking and the non-thinking defaults (start-up builds them; the request picks one by mode).
from server import qwen4_format  # noqa: E402
VENDOR = getattr(qwen4_format, "VENDOR_NON_THINKING", None)


# ---- server/tests/test_hy4_start.py
T = "server/tests/test_hy4_start.py::"
t = F.test("hy4_start_hy4_requests_get_spec_zero", T + "test_hy4_requests_get_spec_zero")
d0 = ServerDefaults(spec=0, max_spec=0)
t.vr(QCHAT, defaults=d0, want="ok")
t.vr(QCHAT | dict(spec=0), defaults=d0, want="ok")
e = t.vr(QCHAT | dict(spec=7), defaults=d0, want="err")
assert "no draft head" in str(e)
t = F.test("hy4_start_flash_next_requests_keep_spec_seven", T + "test_flash_next_requests_keep_spec_seven")
t.vr(QCHAT, want="ok")
t.vr(QCHAT | dict(spec=3), want="ok")


# ---- server/tests/test_structured.py (the validate_request checks of an engine without structured output)
TOOLS = [dict(type="function", function=dict(name="get_weather", strict=True, parameters=dict(
             type="object", properties=dict(city=dict(type="string"), unit=dict(type="string", enum=["c", "f"]),
                                            days=dict(type="integer")),
             required=["city", "unit"], additionalProperties=False))),
         dict(type="function", function=dict(name="search", parameters=dict(
             type="object", properties=dict(query=dict(type="string")), required=["query"])))]
T = "server/tests/test_structured.py::"
t = F.test("structured_logprobs_refused", T + "StructuredRequestTests::test_logprobs_refused")
t.vr(dict(prompt="x", max_tokens=1, logprobs=True, response_format=dict(type="json_object")), "completion", want="err")
t = F.test("structured_tools_run_unconstrained", T + "test_tools_run_unconstrained")
for choice in ("required", "auto", dict(type="function", function=dict(name="get_weather"))):
    body = dict(messages=[dict(role="user", content="Hi")], tools=TOOLS[:1], tool_choice=choice)
    t.vr(body, structured=False, want="ok")
    t.vr(body, want="ok")
t = F.test("structured_response_format_refused", T + "test_response_format_refused")
t.vr(dict(messages=[dict(role="user", content="Hi")], response_format=dict(type="json_object")), structured=False, want="err")
t.vr(dict(messages=[dict(role="user", content="Hi")], response_format=dict(type="text")), structured=False, want="ok")
t = F.test("structured_bad_shapes_completion", T + "test_bad_shapes (the completion case)")
t.vr(dict(prompt="x", response_format=dict(type="json_object")), "completion", want="err")


# ---- server/tests/test_release_audit.py
CANARY = "CANARY-release-audit-7731"
t = F.test("release_audit_unhashable_effort_is_a_400", "server/tests/test_release_audit.py::test_unhashable_effort_is_a_400")
for body in (dict(reasoning_effort=[]), dict(reasoning_effort={}), dict(chat_template_kwargs=dict(reasoning_effort=[CANARY]))):
    e = t.vr(dict(messages=[dict(role="user", content="x")], **body), want="err")
    assert CANARY not in str(e)


# ---- server/tests/test_ready_model.py
t = F.test("ready_model_requests_use_the_engine_vocabulary", "server/tests/test_ready_model.py::test_requests_use_the_engine_vocabulary")
t.vr(dict(prompt=[248099], top_k=248100), "completion", "m", vocab=248100, want="ok")
for body in (dict(prompt=[248100]), dict(prompt=[1], top_k=248101)):
    t.vr(body, "completion", "m", vocab=248100, want="err")


# ---- server/tests/test_reasoning_alias.py (the validate_request test; the chat_messages tests are in e1_tool_requests.rs)
t = F.test("reasoning_alias_issue_curl_body", "server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_issue_curl_body")
t.vr(dict(model="crucible", max_tokens=32, messages=[
    dict(role="user", content="hi"),
    dict(role="assistant", content="hello", reasoning="greet back", reasoning_content="greet back"),
    dict(role="user", content="again")]), want="ok")

# Parity gaps that these tests found (the Rust port differs; m2-struct ports structured.py now).
NOT_PORTED = "structured.constraint is not ported (Rust gives no constraint or a not-ported error)"
for name in ("api_tool_fields_and_decode_controls_coexist", "structured_tools_run_unconstrained",
             "structured_logprobs_refused", "structured_response_format_refused", "structured_bad_shapes_completion"):
    F.ignore(name, NOT_PORTED)
F.write()
