"""tests/e1_lenient.rs: the Python unit tests of server/lenient.py."""
from gen import RustFile, rs_str, rs_opt_str, jlit, ApiError
from server import lenient
from server.api import validate_request

F = RustFile("e1_lenient", """
E1 mirror tests of server/lenient.py (rust/crucible-server/src/lenient.rs). The Python tests of
server/tests/test_lenient_fields.py send a body through the handler; here the same body goes through the two steps
that the handler runs (Service.request_body: lenient_body with the mode on, then validate_request). A 200 there is an
Ok here with the Python Request, a 400 is the Python ApiError. Expected values are the Python outputs
(e1gen/gen_lenient.py).
""", uses=["crucible_server::lenient::{self, lenient_body, log_line, resolve}",
           "crucible_server::api::validate_request", "crucible_server::error::ApiError",
           "crucible_server::request::Request"], helpers="""
/// Service.request_body, then validate_request(body, kind, "crucible").
// ApiError is large; the crate allows this lint too (src/lib.rs:7).
#[allow(clippy::result_large_err)]
fn served(body: &str, kind: &str, lenient_on: bool) -> Result<Request, ApiError> {
    let mut body = j(body);
    if lenient_on {
        body = lenient_body(body)?.0;
    }
    validate_request(&body, kind, &opts("crucible"))
}

#[track_caller]
fn check_served(body: &str, kind: &str, lenient_on: bool, expect: Expect) {
    match expect {
        Expect::Err(message, param, status) => {
            let e = served(body, kind, lenient_on).map(|r| r.model).unwrap_err();
            assert_eq!((e.message.as_str(), e.param.as_deref(), e.status), (message, param, status), "body {body}");
        }
        other => {
            // The Ok outcome: the same check as validate_request on the lenient body.
            let body = if lenient_on { dumps(&lenient_body(j(body)).unwrap().0) } else { body.to_string() };
            check(&body, kind, &opts("crucible"), other);
        }
    }
}
""")


def served_py(kind, on):
    def run(body):
        if on:
            body, _ = lenient.lenient_body(body)
        return validate_request(body, kind, "crucible")
    return run


def chat(**options):
    return {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, **options}


def serve(t, body, on, want, kind="chat"):
    return t.custom("check_served", [rs_str(kind), "true" if on else "false"], body, served_py(kind, on), want=want)


T = "server/tests/test_lenient_fields.py::"
ALLOW_LISTED = (("user", "u1"), ("repeat_penalty", 1.0), ("cache_prompt", True), ("typical_p", 1), ("repeat_last_n", 64))

t = F.test("lenient_default_is_lenient", T + "test_default_is_lenient[user,repeat_penalty,cache_prompt,typical_p,repeat_last_n]")
for field, value in ALLOW_LISTED:
    serve(t, chat(**{field: value}), True, "ok")
serve(t, chat(), True, "ok")
t = F.test("lenient_off_is_strict", T + "test_off_is_strict[5 cases]")
for field, value in ALLOW_LISTED:
    e = serve(t, chat(**{field: value}), False, "err")
    assert e.param == field

t = F.test("lenient_the_service_default_is_the_serve_default", T + "test_the_service_default_is_the_serve_default")
t.raw("""
assert!(resolve(None, None).unwrap());
assert!(crucible_server::service::ServiceOptions::default().lenient_fields);
const { assert!(lenient::DEFAULT) };""")

t = F.test("lenient_allow_listed_fields_are_ignored", T + "test_allow_listed_fields_are_ignored[15 cases]")
for field, value in [("user", "someone"), ("cache_prompt", True), ("metadata", {"a": "b"}),
                     ("service_tier", "auto"), ("safety_identifier", "s1"), ("prompt_cache_key", "k"),
                     ("repeat_last_n", 64), ("mirostat_tau", 5.0), ("mirostat_eta", 0.1),
                     ("dynatemp_exponent", 1), ("xtc_threshold", 0.1), ("dry_base", 1.75),
                     ("dry_allowed_length", 2), ("dry_penalty_last_n", -1), ("repeat_last_n", None)]:
    serve(t, chat(**{field: value}), True, "ok")

t = F.test("lenient_neutral_sampling_values_are_accepted", T + "test_neutral_sampling_values_are_accepted[14 cases]")
for field, value in [("repeat_penalty", 1), ("repeat_penalty", 1.0), ("repeat_penalty", None),
                     ("typical_p", 1.0), ("tfs_z", 1), ("mirostat", 0), ("dynatemp_range", 0),
                     ("xtc_probability", 0.0), ("dry_multiplier", 0), ("top_n_sigma", -1),
                     ("logit_bias", {}), ("ignore_eos", False), ("n_probs", 0), ("store", False)]:
    serve(t, chat(**{field: value}), True, "ok")

t = F.test("lenient_a_sampling_field_that_crucible_cannot_apply_is_refused_by_name",
           T + "test_a_sampling_field_that_crucible_cannot_apply_is_refused_by_name[15 cases]")
for field, value in [("repeat_penalty", 1.1), ("repeat_penalty", 2.0), ("repeat_penalty", True),
                     ("repeat_penalty", "1"), ("typical_p", 0.9), ("mirostat", 2), ("tfs_z", 0.5),
                     ("xtc_probability", 0.1), ("dry_multiplier", 0.8), ("top_n_sigma", 1.0),
                     ("logit_bias", {"42": -100}), ("ignore_eos", True), ("n_probs", 5),
                     ("store", True), ("dynatemp_range", 0.5)]:
    e = serve(t, chat(**{field: value}), True, "err")
    assert e.param == field and field in str(e)

t = F.test("lenient_fields_that_change_the_output_stay_refused", T + "test_fields_that_change_the_output_stay_refused[6 cases]")
for field, value in [("functions", []), ("function_call", "auto"), ("n_predict", 8), ("grammar", "root ::= \"a\""),
                     ("json_schema", {}), ("samplers", ["top_k"])]:
    serve(t, chat(**{field: value}), True, "err")

t = F.test("lenient_completion_echo_is_refused_and_false_is_accepted", T + "test_completion_echo_is_refused_and_false_is_accepted")
payload = dict(prompt="x", max_tokens=4, seed=1)
serve(t, payload | dict(echo=True), True, "err", kind="completion")
serve(t, payload | dict(echo=False), True, "ok", kind="completion")

t = F.test("lenient_known_fields_keep_their_checks", T + "test_known_fields_keep_their_checks")
serve(t, chat(temperature=9, user="u"), True, "err")
serve(t, chat(presence_penalty=2.5), True, "err")

t = F.test("lenient_nested_objects_stay_strict", T + "test_nested_objects_stay_strict")
serve(t, chat(stream_options=dict(include_usage=True, other=1)), True, "err")

t = F.test("lenient_the_log_names_the_ignored_fields_once_never_their_values",
           T + "test_the_log_names_the_ignored_fields_once_never_their_values")
secret = "VALUECANARY8812"
body = chat(user=secret, prompt_cache_key=secret, metadata={"x": secret}, repeat_penalty=1)
_, ignored = lenient.lenient_body(body)
line = lenient.log_line(ignored)
t.raw(f"""let (_, ignored) = lenient_body(j({jlit(body)})).unwrap();
assert_eq!(ignored, [{", ".join(rs_str(i) + '.to_string()' for i in ignored)}]);
let line = log_line(&ignored, None).unwrap();
assert_eq!(line, {rs_str(line)});
assert!(!line.contains("{secret}"));""")
serve(t, body, True, "ok")

t = F.test("lenient_a_field_name_that_is_not_a_plain_name_is_refused_and_not_logged",
           T + "test_a_field_name_that_is_not_a_plain_name_is_refused_and_not_logged")
for odd in ("x" * 65, "bad name\n"):
    serve(t, chat(**{odd: 1, "user": "u"}), True, "err")
    try:
        lenient.lenient_body(chat(**{odd: 1, "user": "u"}))
        raise AssertionError(odd)
    except ApiError:
        t.raw(f"assert!(lenient_body(j({jlit(chat(**{odd: 1, 'user': 'u'}))})).is_err(), \"no ignored list, so no log line\");")

t = F.test("lenient_output_controls_are_refused_with_the_mode_on", T + "test_output_controls_are_refused_with_the_mode_on[4 cases]")
for field, value in [("allowed_token_ids", [21]), ("stop_token_ids", [20]), ("min_tokens", 10), ("guided_regex", "[0-9]+")]:
    e = serve(t, chat(return_token_ids=True, **{field: value}), True, "err")
    assert e.param == field and field in str(e)

OUTSIDE = [("allowed_token_ids", [21]), ("stop_token_ids", [20]), ("min_tokens", 10), ("guided_regex", "[0-9]+"),
           ("guided_json", {}), ("guided_choice", ["a"]), ("guided_grammar", "root ::= \"a\""),
           ("guided_decoding_backend", "x"), ("structured_outputs", {}), ("bad_words", ["x"]),
           ("logits_processors", []), ("include_stop_str_in_output", True), ("skip_special_tokens", False),
           ("spaces_between_special_tokens", False), ("length_penalty", 1.0), ("use_beam_search", False),
           ("truncate_prompt_tokens", 8), ("prompt_logprobs", 1), ("min_keep", 0), ("n_keep", 0), ("n_indent", 0),
           ("t_max_predict_ms", 100), ("t_max_prompt_ms", 100), ("lora", []), ("id_slot", 0), ("post_sampling_probs", False),
           ("dry_sequence_breakers", ["\n"]), ("samplers", ["top_k"]), ("grammar", "root ::= \"a\""), ("json_schema", {}),
           ("n_predict", 8), ("functions", []), ("function_call", "auto"),
           ("prediction", {}), ("audio", {}), ("web_search_options", {}), ("ebnf", "x"), ("regex", "x"), ("zeta", 1),
           ("think", True), ("min_new_tokens", 1), ("max_new_tokens", 4), ("do_sample", False),
           ("watermark", False), ("decoder_input_details", False), ("top_n_tokens", 1), ("verbosity", "low"),
           ("reasoning", {}), ("instructions", "x"), ("max_output_tokens", 4)]
t = F.test("lenient_every_field_outside_the_allow_list_is_refused_in_both_modes",
           T + "test_every_field_outside_the_allow_list_is_refused_in_both_modes[150 cases: strict, default, lenient]")
for field, value in OUTSIDE:
    assert field not in lenient.ALLOWED
    for on in (False, True):  # default and lenient are the same mode (on)
        e = serve(t, chat(**{field: value}), on, "err")
        assert e.param == field

t = F.test("lenient_the_allow_list_is_the_three_tables", T + "test_the_allow_list_is_the_three_tables")
neutral_rows = "".join(f"    ({rs_str(k)}, {jlit(v)}),\n" for k, v in lenient.NEUTRAL.items())
t.raw(f"""// The Rust tables hold the Python names and values.
assert_eq!(lenient::IGNORED.iter().copied().collect::<std::collections::BTreeSet<_>>(),
           [{", ".join(rs_str(k) for k in sorted(lenient.IGNORED))}].into_iter().collect());
assert_eq!(lenient::DEPENDENT.iter().copied().collect::<std::collections::BTreeSet<_>>(),
           [{", ".join(rs_str(k) for k in sorted(lenient.DEPENDENT))}].into_iter().collect());
assert_eq!(lenient::REFUSED.to_vec(), vec![{", ".join(rs_str(k) for k in lenient.REFUSED)}]);
for (name, value) in [
{neutral_rows}] {{
    let neutral = lenient::neutral_value(name).unwrap_or_else(|| panic!("{{name}} is not NEUTRAL in Rust"));
    assert_eq!(dumps(&neutral), dumps(&j(value)), "{{name}}");
}}
for name in lenient::REFUSED {{
    assert!(lenient::neutral_value(name).is_none() && !lenient::IGNORED.contains(&name) && !lenient::DEPENDENT.contains(&name));
}}""")
# The NEUTRAL set has no other names in Rust: every name that neutral_value knows is in the Python table.
for probe in ("presence_penalty", "frequency_penalty", "repetition_penalty", "temperature", "user"):
    assert probe not in lenient.NEUTRAL
t.raw("""for name in ["presence_penalty", "frequency_penalty", "repetition_penalty", "temperature", "user"] {
    assert!(lenient::neutral_value(name).is_none(), "{name}");
}""")

t = F.test("lenient_a_dependent_field_must_be_a_number", T + "test_a_dependent_field_must_be_a_number[4 cases]")
for value in [True, "64", [64], {"n": 64}]:
    serve(t, chat(repeat_last_n=value), True, "err")

t = F.test("lenient_no_ignored_field_no_line", T + "test_no_ignored_field_no_line")
assert lenient.log_line([]) is None
t.raw("""let (_, ignored) = lenient_body(j(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42}"#)).unwrap();
assert!(ignored.is_empty());
assert_eq!(log_line(&ignored, None), None);""")

t = F.test("lenient_flag_and_environment", T + "test_flag_and_environment[13 cases]")
for flag, environ, expected in [
        (None, {}, True), (None, {lenient.ENV: ""}, True), (None, {lenient.ENV: " "}, True), (None, {lenient.ENV: "1"}, True),
        (None, {lenient.ENV: "on"}, True), (None, {lenient.ENV: "true"}, True), (None, {lenient.ENV: "0"}, False),
        (None, {lenient.ENV: "off"}, False), (None, {lenient.ENV: "no"}, False), (None, {lenient.ENV: "false"}, False),
        ("on", {lenient.ENV: "0"}, True), ("off", {lenient.ENV: "1"}, False), ("off", {}, False)]:
    assert lenient.resolve(flag, environ) is expected
    t.raw(f"assert_eq!(resolve({rs_opt_str(flag)}, {rs_opt_str(environ.get(lenient.ENV))}), Ok({'true' if expected else 'false'}));")

t = F.test("lenient_a_bad_environment_value_is_an_error", T + "test_a_bad_environment_value_is_an_error")
try:
    lenient.resolve(None, {lenient.ENV: "maybe"})
except ValueError as e:
    t.raw(f"assert_eq!(resolve(None, Some(\"maybe\")), Err({rs_str(str(e))}.to_string()));")

t = F.test("lenient_a_window_with_an_active_penalty_is_refused",
           T + "test_a_window_with_an_active_penalty_is_refused[24 cases: 3 penalties, 4 windows, default and lenient]")
for penalty, value in [("presence_penalty", 0.5), ("frequency_penalty", -0.3), ("repetition_penalty", 1.1)]:
    for window in [0, 64, -1, 4096.0]:
        e = serve(t, chat(**{penalty: value, "repeat_last_n": window}), True, "err")
        assert e.param == "repeat_last_n" and penalty in str(e)

t = F.test("lenient_a_window_with_neutral_penalties_is_ignored", T + "test_a_window_with_neutral_penalties_is_ignored[6 cases]")
for extra in [dict(presence_penalty=0, frequency_penalty=0.0, repetition_penalty=1),
              dict(presence_penalty=None, repetition_penalty=None), {}]:
    serve(t, chat(repeat_last_n=64, **extra), True, "ok")

t = F.test("lenient_a_null_window_with_an_active_penalty_is_accepted", T + "test_a_null_window_with_an_active_penalty_is_accepted[2 cases]")
serve(t, chat(presence_penalty=0.5, repeat_last_n=None), True, "ok")

t = F.test("lenient_strict_mode_refuses_any_window", T + "test_strict_mode_refuses_any_window[2 cases]")
for penalty, value in [("presence_penalty", 0.5), ("repetition_penalty", 1.1)]:
    e = serve(t, chat(**{penalty: value, "repeat_last_n": 64}), False, "err")
    assert e.param == "repeat_last_n"

F.write()
