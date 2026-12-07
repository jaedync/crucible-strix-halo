"""tests/e1_service.rs: the Python unit tests of server/http.py Service (fit, fit_reserve, plan, think_cap,
skips_thinking, admit_client and release_client, validate_event, health_counts)."""
import dataclasses
from types import SimpleNamespace
from gen import RustFile, rs_str, jlit, defaults_rs, ApiError
from server import http as H
from server.api import ServerDefaults, validate_request
from server.think_budget import skips_thinking, think_cap

F = RustFile("e1_service", """
E1 mirror tests of server/http.py Service (rust/crucible-server/src/service.rs) and health_counts (handler.rs).
The Python tests build a Service with small fake backends and tokenizers, or send a body through the handler and read
the job that the backend got; here the same fakes (tests/e1_common/fakes.rs) go to Service.fit and Service.plan, and
the expected Request, prompt IDs and think cap are the Python outputs of the same calls (e1gen/gen_service.py).
""", uses=["crucible_server::service::ServiceOptions", "crucible_server::api::{MaxDefault, ServerDefaults}",
           "crucible_server::Value", "e1_common::fakes::*"])


class PyBackend:
    def __init__(self, context):
        self.context = context


class PyTokenizer:
    def __init__(self, on, off=None, qwen4=False):
        self.on, self.off = on, off if off is not None else on
        if qwen4:
            self.qwen4 = True

    def encode(self, request):
        return list(self.on if request.enable_thinking else self.off)

    def think_close_ids(self):
        return (7, 8)


def svc_opts_rs(**kw):
    parts = []
    for k, v in kw.items():
        if k == "defaults":
            parts.append(f"defaults: {defaults_rs(v)}")
        elif k in ("clamp_max_tokens",):
            parts.append(f"{k}: {'true' if v else 'false'}")
        elif k in ("min_thinking_tokens", "max_requests_per_client"):
            parts.append(f"{k}: {v}")
        elif k in ("rope_reserve", "thinking_answer_room", "max_thinking_tokens"):
            parts.append(f"{k}: {'None' if v is None else f'Some({v})'}")
        elif k == "rope_word":
            parts.append(f"rope_word: {'None' if v is None else f'Some({rs_str(v)}.into())'}")
        else:
            raise NotImplementedError(k)
    if not parts:
        return "ServiceOptions::default()"
    return "ServiceOptions { " + ", ".join(parts) + ", ..ServiceOptions::default() }"


def ctx_rs(context):
    return "Value::Null" if context is None else f"Value::Int({context})"


def tok_rs(on, off=None, qwen4=False):
    off_rs = "None" if off is None else f"Some(vec!{list(off)})"
    flags = '"qwen4"' if qwen4 else ""
    return f"{{ let mut t = FakeTokenizer::new(vec!{list(on)}); t.off_ids = {off_rs}; t.has = vec![\"think_close_ids\"]; t.flags = vec![{flags}]; t }}"


def request_json(r):
    return jlit({f.name: getattr(r, f.name) for f in dataclasses.fields(r)})


def vopts_rs(defaults, vocab=None):
    parts = [f"o.defaults = {defaults_rs(defaults)};"]
    if vocab is not None:
        parts.append(f"o.vocab = {vocab};")
    return "{ let mut o = opts(\"crucible\"); " + " ".join(parts) + " o }"


def fit_case(t, context, body, prompt_count, request_defaults=ServerDefaults(), kind="chat", qwen4=False, **service):
    """Service(backend(context), tokenizer, **service).fit(validate_request(body, defaults=...), prompt_count)."""
    s = H.Service(PyBackend(context), PyTokenizer([1], qwen4=qwen4), **service)
    request = validate_request(body, kind, "crucible", defaults=request_defaults)
    out = s.fit(request, prompt_count)
    seed = "true" if body.get("seed") is None else "false"
    t.raw(f"""{{
    let (s, _) = service(FakeBackend::new({ctx_rs(context)}), {tok_rs([1], qwen4=qwen4)}, {svc_opts_rs(**service)});
    let r = validate({jlit(body)}, {rs_str(kind)}, &{vopts_rs(request_defaults)}).unwrap();
    let out = s.fit(&r, {prompt_count}).unwrap();
    assert_request(&out, {request_json(out)}, {seed});
}}""")
    return out


def plan_case(t, context, body, on, off=None, request_defaults=ServerDefaults(), **service):
    """Service.plan(validate_request(body)) and Service.think_cap of the planned request."""
    s = H.Service(PyBackend(context), PyTokenizer(on, off), **service)
    request = validate_request(body, "chat", "crucible", defaults=request_defaults)
    planned, ids, _ = s.plan(request)
    cap = s.think_cap(planned)
    cap_rs = "None" if cap is None else f"Some(({cap.tokens}, {rs_str(cap.by)}))"
    seed = "true" if body.get("seed") is None else "false"
    t.raw(f"""{{
    let (s, _) = service(FakeBackend::new({ctx_rs(context)}), {tok_rs(on, off)}, {svc_opts_rs(**service)});
    let r = validate({jlit(body)}, "chat", &{vopts_rs(request_defaults)}).unwrap();
    let (planned, ids, _) = s.plan(&r).unwrap();
    assert_eq!(ids, vec!{list(ids)});
    assert_request(&planned, {request_json(planned)}, {seed});
    assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), {cap_rs});
}}""")
    return planned, ids, cap


MAX = ServerDefaults(max_tokens="max")
CHAT = dict(messages=[dict(role="user", content="hi")])

# ---- server/tests/test_server_defaults.py FitTest (FakeBackend.context = 100, defaults max_tokens "max")
T = "server/tests/test_server_defaults.py::FitTest::"
t = F.test("server_defaults_max_takes_the_room_after_the_prompt", T + "test_max_takes_the_room_after_the_prompt")
assert fit_case(t, 100, CHAT, 90, MAX, defaults=MAX).max_tokens == 11
t = F.test("server_defaults_clamp_flag_does_not_change_it", T + "test_clamp_flag_does_not_change_it")
assert fit_case(t, 100, CHAT, 90, MAX, defaults=MAX, clamp_max_tokens=True).max_tokens == 11
t = F.test("server_defaults_a_prompt_that_fills_the_context_still_fails_as_before",
           T + "test_a_prompt_that_fills_the_context_still_fails_as_before (the fit; the refusal is EngineBackend.submit)")
for n in (101, 500):
    assert fit_case(t, 100, CHAT, n, MAX, defaults=MAX).max_tokens == 1
t = F.test("server_defaults_a_request_with_its_own_count_is_not_filled", T + "test_a_request_with_its_own_count_is_not_filled")
fit_case(t, 100, CHAT | dict(max_tokens=64), 90, MAX, defaults=MAX)
t = F.test("server_defaults_the_same_service_keeps_other_requests_unchanged", T + "test_the_same_service_keeps_other_requests_unchanged")
t.raw(f"""let (s, _) = service(FakeBackend::new(Value::Int(100)), FakeTokenizer::new(vec![1]), {svc_opts_rs(defaults=MAX)});
let r = validate({jlit(CHAT)}, "chat", &{vopts_rs(MAX)}).unwrap();
assert_eq!(s.fit(&r, 90).unwrap().max_tokens, 11);
assert!(r.max_tokens_all, "fit returns a copy: the request object is never changed");
assert_eq!(s.fit(&r, 10).unwrap().max_tokens, 91);""")

# ---- server/tests/test_server_defaults.py ThinkingTest (through the handler: the plan and its think cap)
PROMPT = [10, 11, 12]
TCHAT = dict(model="crucible", messages=[dict(role="user", content="Hi")], enable_thinking=True)
T = "server/tests/test_server_defaults.py::ThinkingTest::"
t = F.test("server_defaults_the_think_cap_sees_the_final_count", T + "test_the_think_cap_sees_the_final_count (the plan and the cap)")
p, _, cap = plan_case(t, len(PROMPT) + 2047, TCHAT, PROMPT, request_defaults=MAX, defaults=MAX)
assert p.max_tokens == 2048 and cap.tokens == 1024
t = F.test("server_defaults_a_small_context_leaves_the_answer_room_rule_unchanged",
           T + "test_a_small_context_leaves_the_answer_room_rule_unchanged (the plan and the cap)")
p, _, cap = plan_case(t, len(PROMPT) + 39, TCHAT, PROMPT, request_defaults=MAX, defaults=MAX)
assert p.max_tokens == 40 and cap.tokens == 1

# ---- server/tests/test_turn_log.py (FakeBackend.context = 100)
T = "server/tests/test_turn_log.py::"
t = F.test("turn_log_clamp_is_opt_in", T + "test_clamp_is_opt_in")
assert fit_case(t, 100, dict(prompt="x", max_tokens=64), 90, kind="completion").max_tokens == 64
t = F.test("turn_log_clamp_lowers_to_room", T + "test_clamp_lowers_to_room")
for m, n in ((64, 90), (5, 90), (64, 101)):
    fit_case(t, 100, dict(prompt="x", max_tokens=m), n, kind="completion", clamp_max_tokens=True)

# ---- server/tests/test_yarn_host.py MaxRoomTest and ReplyReserveTest (LongBackend.context = 524288)
LONG, NATIVE, RESERVE = 524288, 262144, 32768
T = "server/tests/test_yarn_host.py::"
t = F.test("yarn_host_max_keeps_a_prompt_that_fits_262144_plain", T + "MaxRoomTest::test_max_keeps_a_prompt_that_fits_262144_plain")
assert fit_case(t, LONG, CHAT, 1000, MAX, defaults=MAX).max_tokens == 262144 - 1000 + 1
assert fit_case(t, LONG, CHAT, 262144, MAX, defaults=MAX).max_tokens == 1
t = F.test("yarn_host_max_gives_a_longer_prompt_the_long_room", T + "MaxRoomTest::test_max_gives_a_longer_prompt_the_long_room")
assert fit_case(t, LONG, CHAT, 300000, MAX, defaults=MAX).max_tokens == 524288 - 300000 + 1


def d(default=128):
    return ServerDefaults(max_tokens=default)


def reserve(t, body_count, prompt, default=128, **extra):
    body = CHAT | ({} if body_count is None else dict(max_tokens=body_count))
    return fit_case(t, LONG, body, prompt, d(default), defaults=d(default), rope_reserve=RESERVE, **extra)


T2 = T + "ReplyReserveTest::"
t = F.test("yarn_host_240k_and_32k_is_yarn", T2 + "test_240k_and_32k_is_yarn")
out = reserve(t, 32000, 240000)
assert out.max_tokens == 32000 and out.rope_clamped_from == 0
t = F.test("yarn_host_100k_and_200k_is_plain_with_a_clamp", T2 + "test_100k_and_200k_is_plain_with_a_clamp")
for extra in ({}, dict(clamp_max_tokens=True)):
    out = reserve(t, 200000, 100000, **extra)
    assert out.max_tokens == NATIVE - 100000 + 1 and out.rope_clamped_from == 200000
t = F.test("yarn_host_100k_and_no_max_tokens_is_plain", T2 + "test_100k_and_no_max_tokens_is_plain")
assert (reserve(t, None, 100000).max_tokens) == 128
out = reserve(t, None, 100000, default="max")
assert out.max_tokens == NATIVE - 100000 + 1 and out.rope_clamped_from == 524288 - 100000 + 1
t = F.test("yarn_host_250k_and_8k_is_plain", T2 + "test_250k_and_8k_is_plain")
reserve(t, 8000, 250000)
t = F.test("yarn_host_258k_and_8k_is_yarn", T2 + "test_258k_and_8k_is_yarn")
reserve(t, 8000, 258000)
t = F.test("yarn_host_the_edges_of_the_reserve", T2 + "test_the_edges_of_the_reserve")
prompt = NATIVE - RESERVE + 1
assert reserve(t, 40000, prompt).max_tokens == RESERVE
assert reserve(t, 40000, prompt + 1).max_tokens == 40000
assert reserve(t, None, 300000, default="max").max_tokens == 524288 - 300000 + 1
assert reserve(t, None, NATIVE, default="max").max_tokens == 524288 - NATIVE + 1
t = F.test("yarn_host_the_context_clamp_still_applies_to_yarn", T2 + "test_the_context_clamp_still_applies_to_yarn")
assert reserve(t, 200000, 400000, clamp_max_tokens=True).max_tokens == 524288 - 400000 + 1
t = F.test("yarn_host_no_reserve_keeps_todays_fit", T2 + "test_no_reserve_keeps_todays_fit")
assert fit_case(t, 262144, CHAT | dict(max_tokens=200000), 100000, clamp_max_tokens=True).max_tokens == 262144 - 100000 + 1
assert fit_case(t, 262144, CHAT | dict(max_tokens=100), 100000, clamp_max_tokens=True).max_tokens == 100

# ---- server/tests/test_yarn_request_mode.py
t = F.test("yarn_request_mode_the_fit_decides_the_mode_once",
           "server/tests/test_yarn_request_mode.py::RequestModeTest::test_the_fit_decides_the_mode_once (Service.fit)")
for m, p in ((32768, 232000), (200000, 100000), (8000, 250000), (8000, 258000)):
    fit_case(t, LONG, dict(prompt="x", max_tokens=m), p, kind="completion", defaults=ServerDefaults(), rope_reserve=RESERVE, rope_word="auto:2")
for m, p in ((64, 600000), (64, 300000)):
    fit_case(t, 1048576, dict(prompt="x", max_tokens=m), p, kind="completion", rope_reserve=RESERVE, rope_word="auto:4")

# ---- qwen4: the native positions of a Qwen4 tokenizer (http.py Service.fit, qwen4_format.MAX_POSITION_EMBEDDINGS)
t = F.test("qwen4_max_room_uses_the_qwen4_native_positions",
           "server/http.py Service.fit with a Qwen4 tokenizer (qwen4_format.MAX_POSITION_EMBEDDINGS = 1048576); "
           "server/tests/test_qwen4_format.py::test_main_routes_qwen4_to_crucible_qwen4_and_1m_native_ctx sets that context")
for context, prompt in ((524288, 1000), (1048576, 1000), (1048576, 300000), (262144, 1000)):
    fit_case(t, context, CHAT, prompt, MAX, qwen4=True, defaults=MAX)
F.ignore("qwen4_max_room_uses_the_qwen4_native_positions",
         "service.rs MAX_POSITION_EMBEDDINGS is 262144; Python qwen4_format.MAX_POSITION_EMBEDDINGS is 1048576")

# ---- server/tests/test_min_thinking.py (ON and OFF renders; through the handler, the plan and its think cap)
ON, OFF = [1, 1], [1, 1, 1, 1, 1]
T = "server/tests/test_min_thinking.py::"
t = F.test("min_thinking_the_rule_on_the_close_limit", T + "RuleTest::test_the_rule_on_the_close_limit (think_budget.skips_thinking, crucible_chat::thinking)")
for args in ((256, None, None, 256), (1100, None, None, 256), (1279, None, None, 256), (1280, None, None, 256), (10, None, 5, 256)):
    res = skips_thinking(*args)
    a = ", ".join("None" if x is None and i in (1, 2) else (f"Some({x})" if i in (1, 2) else str(x)) for i, x in enumerate(args))
    t.raw(f"assert!({'' if res else '!'}crucible_chat::thinking::skips_thinking({a}));")
t = F.test("min_thinking_off_switches", T + "RuleTest::test_off_switches (crucible_chat::thinking)")
for args in ((256, None, None, 0), (256, 50, None, 256), (256, None, 0, 256)):
    res = skips_thinking(*args)
    a = ", ".join("None" if x is None and i in (1, 2) else (f"Some({x})" if i in (1, 2) else str(x)) for i, x in enumerate(args))
    t.raw(f"assert!({'' if res else '!'}crucible_chat::thinking::skips_thinking({a}));")

t = F.test("think_budget_cap", "server/tests/test_think_budget.py::ThinkCapTest::test_cap (crucible_chat::thinking::think_cap)")
for args, kw in (((32768,), {}), ((2048,), {}), ((256,), {}), ((32768,), dict(budget=500)), ((32768,), dict(budget=30000)),
                 ((32768,), dict(room_setting=0)), ((32768,), dict(budget=700, room_setting=0))):
    res = think_cap(*args, **kw)
    budget, room = kw.get("budget"), kw.get("room_setting")
    exp = "None" if res is None else f"Some(({res.tokens}, {rs_str(res.by)}))"
    t.raw(f"assert_eq!(crucible_chat::thinking::think_cap({args[0]}, {'None' if budget is None else f'Some({budget})'}, "
          f"{'None' if room is None else f'Some({room})'}).map(|c| (c.tokens, c.by)), {exp});")

TPROMPT = [10, 11, 12]
T2 = T + "ExactnessTest::"
for name, body, service in (("a_large_max_tokens", TCHAT | dict(max_tokens=8192), {}),
                            ("thinking_off", TCHAT | dict(max_tokens=256, enable_thinking=False), {}),
                            ("an_explicit_request_budget", TCHAT | dict(max_tokens=256, max_thinking_tokens=100), {}),
                            ("a_server_thinking_budget", TCHAT | dict(max_tokens=256), dict(max_thinking_tokens=100)),
                            ("room_zero", TCHAT | dict(max_tokens=256), dict(thinking_answer_room=0))):
    t = F.test(f"min_thinking_{name}", T2 + f"test_{name} (the plan with the rule at 256 and at 0)")
    results = [plan_case(t, 1 << 20, body | dict(seed=7), TPROMPT + ON, TPROMPT + OFF, min_thinking_tokens=m, **service) for m in (256, 0)]
    assert results[0][1] == results[1][1] and results[0][2] == results[1][2]

T2 = T + "FinalCountTest::"
t = F.test("min_thinking_max_decides_with_the_context_room", T2 + "test_max_decides_with_the_context_room")
p, ids, _ = plan_case(t, 1100, TCHAT, TPROMPT + ON, TPROMPT + OFF, request_defaults=MAX, defaults=MAX, min_thinking_tokens=256)
assert not p.enable_thinking and ids == TPROMPT + OFF and p.max_tokens == 1100 - len(ids) + 1
t = F.test("min_thinking_max_with_a_large_room_keeps_thinking", T2 + "test_max_with_a_large_room_keeps_thinking")
p, ids, cap = plan_case(t, 4000, TCHAT, TPROMPT + ON, TPROMPT + OFF, request_defaults=MAX, defaults=MAX, min_thinking_tokens=256)
assert p.enable_thinking and cap.tokens == 4000 - len(ids) + 1 - 1024
t = F.test("min_thinking_max_at_the_edge_uses_the_thinking_on_room", T2 + "test_max_at_the_edge_uses_the_thinking_on_room")
p, _, _ = plan_case(t, 1280 + len(TPROMPT + ON) - 1, TCHAT, TPROMPT + ON, TPROMPT + OFF, request_defaults=MAX, defaults=MAX, min_thinking_tokens=256)
assert p.enable_thinking
t = F.test("min_thinking_clamp_decides_with_the_clamped_count", T2 + "test_clamp_decides_with_the_clamped_count")
p, ids, _ = plan_case(t, 1100, TCHAT | dict(max_tokens=32768), TPROMPT + ON, TPROMPT + OFF, clamp_max_tokens=True, min_thinking_tokens=256)
assert not p.enable_thinking and p.max_tokens == 1100 - len(ids) + 1

T2 = T + "FitTest::"
t = F.test("min_thinking_both_fit_skips", T2 + "test_both_fit_skips")
p, ids, _ = plan_case(t, len(TPROMPT + OFF) + 256 - 1, TCHAT | dict(max_tokens=256), TPROMPT + ON, TPROMPT + OFF, min_thinking_tokens=256)
assert not p.enable_thinking and ids == TPROMPT + OFF
t = F.test("min_thinking_only_the_thinking_off_plan_overflows_keeps_thinking", T2 + "test_only_the_thinking_off_plan_overflows_keeps_thinking")
p, ids, cap = plan_case(t, len(TPROMPT + ON) + 256 - 1, TCHAT | dict(max_tokens=256), TPROMPT + ON, TPROMPT + OFF, min_thinking_tokens=256)
assert p.enable_thinking and (ids, p.max_tokens, cap.tokens) == (TPROMPT + ON, 256, 1)
t = F.test("min_thinking_the_thinking_on_plan_overflows_keeps_the_old_refusal",
           T2 + "test_the_thinking_on_plan_overflows_keeps_the_old_refusal (the plan; the 400 is the backend's)")
for m in (256, 0):
    p, ids, _ = plan_case(t, len(TPROMPT + ON) + 256 - 2, TCHAT | dict(max_tokens=256, seed=7), TPROMPT + ON, TPROMPT + OFF, min_thinking_tokens=m)
    assert p.enable_thinking
t = F.test("min_thinking_max_with_an_overflowing_prompt_keeps_max_tokens_1_and_thinking", T2 + "test_max_with_an_overflowing_prompt_keeps_max_tokens_1_and_thinking")
p, ids, _ = plan_case(t, 3, TCHAT, TPROMPT + ON, TPROMPT + OFF, request_defaults=MAX, defaults=MAX, min_thinking_tokens=256)
assert (ids, p.max_tokens, p.enable_thinking) == (TPROMPT + ON, 1, True)
t = F.test("min_thinking_max_where_only_the_off_plan_overflows", T2 + "test_max_where_only_the_off_plan_overflows")
p, ids, _ = plan_case(t, len(TPROMPT + OFF) - 1, TCHAT, TPROMPT + ON, TPROMPT + OFF, request_defaults=MAX, defaults=MAX, min_thinking_tokens=256)
assert p.enable_thinking and ids == TPROMPT + ON

# ---- server/tests/test_qwen4_vendor_sampling.py: the skip takes the non-thinking defaults (plan)
from server import qwen4_format  # noqa: E402
VENDOR = ServerDefaults(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, max_tokens=128,
                        non_thinking=ServerDefaults(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5))
t = F.test("qwen4_vendor_a_skipped_request_takes_the_non_thinking_defaults",
           "server/tests/test_qwen4_vendor_sampling.py (the --min-thinking-tokens skip with the vendor pair; Service.plan)")
plan_case(t, 1 << 20, TCHAT | dict(max_tokens=256, seed=3), TPROMPT + ON, TPROMPT + OFF, request_defaults=VENDOR, defaults=VENDOR, min_thinking_tokens=256)
plan_case(t, 1 << 20, TCHAT | dict(max_tokens=256, seed=3, temperature=0.2), TPROMPT + ON, TPROMPT + OFF, request_defaults=VENDOR, defaults=VENDOR, min_thinking_tokens=256)

# ---- admit_client / release_client (server/tests/test_http_wait.py RA-10 tests, at the Service level)
T = "server/tests/test_http_wait.py::"
t = F.test("http_wait_requests_per_client_above_the_limit_get_429", T + "test_requests_per_client_above_the_limit_get_429 (Service.admit_client)")
s = H.Service(PyBackend(None), None, max_requests_per_client=2)
assert s.admit_client("a") and s.admit_client("a")
try:
    s.admit_client("a")
except ApiError as e:
    err = e
t.raw(f"""let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), {svc_opts_rs(max_requests_per_client=2)});
let a = Some("a".to_string());
assert!(s.admit_client(&a).unwrap());
assert!(s.admit_client(&a).unwrap());
expect_err(s.admit_client(&a), {rs_str(str(err))}, None, {err.status});
assert!(s.admit_client(&Some("b".to_string())).unwrap(), "another address has its own count");
s.release_client(&a);
assert!(s.admit_client(&a).unwrap());""")
t = F.test("http_wait_requests_per_client_are_not_limited_by_default", T + "test_requests_per_client_are_not_limited_by_default (Service.admit_client)")
assert H.Service(PyBackend(None), None).admit_client("a") is False
t.raw("""let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), ServiceOptions::default());
for _ in 0..12 {
    assert!(!s.admit_client(&Some("a".to_string())).unwrap());
}
assert!(s.client_requests().is_empty());""")

# ---- validate_event (server/tests/test_ready_model.py)
t = F.test("ready_model_token_events_use_the_engine_vocabulary", "server/tests/test_ready_model.py::ReadyModel::test_token_events_use_the_engine_vocabulary")
s = H.Service(SimpleNamespace(model=SimpleNamespace(vocab=248100)), None)
request = validate_request(dict(prompt=[1], max_tokens=4), "completion", "crucible", vocab=248100)
t.raw("""let mut b = FakeBackend::new(Value::Null);
b.vocab = 248100;
let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
let r = validate(r#"{"prompt": [1], "max_tokens": 4}"#, "completion", &{ let mut o = opts("crucible"); o.vocab = 248100; o }).unwrap();""")
cases = [(dict(event="token", id=248099), 0, 1, 0), (dict(event="token", id=248100), 0, 1, 0), (dict(event="token", id=-1), 0, 1, 0),
         (dict(event="token", id=True), 0, 1, 0), (dict(event="token", id=5.0), 0, 1, 0), (dict(event="token", id=5), 4, 1, 0),
         (dict(event="done", prompt_tokens=1, completion_tokens=2, finish_reason="stop"), 2, 1, 0),
         (dict(event="done", prompt_tokens=1, completion_tokens=2, finish_reason="length"), 3, 1, 1),
         (dict(event="done", prompt_tokens=1.0, completion_tokens=2, finish_reason="stop"), 2, 1, 0),
         (dict(event="done", prompt_tokens=True, completion_tokens=2, finish_reason="stop"), 2, 1, 0),
         (dict(event="done", prompt_tokens=2, completion_tokens=2, finish_reason="stop"), 2, 1, 0),
         (dict(event="done", prompt_tokens=1, completion_tokens=2, finish_reason="eos"), 2, 1, 0),
         (dict(event="other"), 0, 1, 0), (dict(), 0, 1, 0)]
for event, n, prompt_count, first in cases:
    try:
        out = s.validate_event(event, [0] * n, prompt_count, request, first)
        exp = f"Ok({'None' if out is None else f'Some({out})'})"
    except ApiError as e:
        exp = f"Err(({rs_str(str(e))}, {e.status}))"
    t.raw(f"""assert_eq!(
    s.validate_event(&d({jlit(event)}), {n}, {prompt_count}, &r, {first}).map_err(|f| match f {{
        crucible_server::error::Fail::Api(e) => (e.message, e.status),
        other => panic!("{{other:?}}"),
    }}),
    {exp}.map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
    "{{}}",
    {rs_str(repr(event))}
);""")

# ---- health_counts (server/http.py; the /health tests of test_allowed_hosts.py and test_memory_fit.py read it)
t = F.test("health_counts_python_values", "server/http.py health_counts (GET /health), the Python outputs of these backends")
for counts, context in (([2, 3], 100), (None, 100), ([2, 3], None), ([2, 3], 100.0), ([2, True], 100), ([2, 3], True),
                        ((2, 3, 4), 7)):
    b = SimpleNamespace(context=context)
    if counts is not None:
        b.session_counts = (lambda c=counts: c)
    out = H.health_counts(b)
    ctx = "Value::Null" if context is None else f"j({jlit(context)})"
    sc = "None" if counts is None else f"Some(j({jlit(counts)}))"
    t.raw(f"""{{
    let mut b = FakeBackend::new({ctx});
    b.session_counts = {sc};
    let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
    assert_eq!(dumps(&Value::Dict(crucible_server::handler::health_counts(&s))), {rs_str(__import__('json').dumps(out))});
}}""")
F.write()
