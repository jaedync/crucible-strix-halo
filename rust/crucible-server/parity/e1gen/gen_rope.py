"""tests/e1_rope.rs: the Python unit tests of server/rope.py (the pure functions; Service.fit is in e1_service.rs)."""
from gen import RustFile, rs_str, rs_opt_str
from server import rope


def opt_string(s):
    """An Option<String> literal."""
    return "None" if s is None else f"Some({rs_str(s)}.to_string())"


F = RustFile("e1_rope", """
E1 mirror tests of server/rope.py (rust/crucible-server/src/rope.rs): plain_max_tokens, request_mode, context_error,
state_dir_error, implied_word and rope_context_cap. The Python start-up tests (server/tests/test_yarn_host.py
LongContextFlagTest) check the refusal texts of serve; here the same --ctx and CRUCIBLE_ROPE_MODE pairs go to the
functions that make those texts. Expected values are the Python outputs (e1gen/gen_rope.py).
""", uses=["crucible_server::rope::{self, context_error, implied_word, plain_max_tokens, request_mode, rope_context_cap, state_dir_error, ROPE_NATIVE_POSITIONS}"])

N = rope.ROPE_NATIVE_POSITIONS


def opt_int(v):
    return "None" if v is None else f"Some({v})"


T = "server/tests/test_yarn_host.py::"
t = F.test("rope_the_rule_function", T + "ReplyReserveTest::test_the_rule_function")
for p, m in ((240000, 32000), (100000, 200000), (100000, 128), (250000, 8000), (258000, 8000), (262145, 1), (262144, 1)):
    t.raw(f"assert_eq!(plain_max_tokens({p}, {m}, 32768), {opt_int(rope.plain_max_tokens(p, m, 32768))});")

t = F.test("rope_request_mode_of_the_fit_test", "server/tests/test_yarn_request_mode.py::RequestModeTest::test_the_fit_decides_the_mode_once (rope.request_mode)")
for word, p, m in (("auto:2", 524288, 1), ("auto:2", 524288, 2)):
    t.raw(f"assert_eq!(request_mode({rs_str(word)}, {p}, {m}), {opt_string(rope.request_mode(word, p, m))});")

t = F.test("rope_m1_plain_max_tokens", "server/tests/test_yarn_request_mode.py::RequestModeTest::test_m1_a_serial_bounded_first_job_keeps_the_server_mode (rope.plain_max_tokens)")
t.raw(f"assert_eq!(plain_max_tokens(232000, 32768, rope::YARN_REPLY_RESERVE), {opt_int(rope.plain_max_tokens(232000, 32768, rope.YARN_REPLY_RESERVE))});")


def ctx_case(t, ctx, env_word):
    environ = {} if env_word is None else {rope.ROPE_ENV: env_word}
    err = rope.context_error(ctx, environ)
    t.raw(f"assert_eq!(context_error({ctx}, {rs_opt_str(env_word)}, ROPE_NATIVE_POSITIONS), {opt_string(err)});")
    word = rope.implied_word(ctx, environ)
    t.raw(f"assert_eq!(implied_word({ctx}, {rs_opt_str(env_word)}, ROPE_NATIVE_POSITIONS), {rs_opt_str(word)});")
    return err


def state_case(t, env_word, ctx):
    environ = {} if env_word is None else {rope.ROPE_ENV: env_word}
    err = rope.state_dir_error(environ, ctx)
    t.raw(f"assert_eq!(state_dir_error({rs_opt_str(env_word)}, {ctx}, ROPE_NATIVE_POSITIONS), {opt_string(err)});")
    return err


t = F.test("rope_a_context_above_262144_turns_yarn_on", T + "LongContextFlagTest::test_a_context_above_262144_turns_yarn_on (the rope functions)")
assert ctx_case(t, 524288, None) is None
assert ctx_case(t, 262144, None) is None
assert "CRUCIBLE_ROPE_MODE=auto:4" in ctx_case(t, 1048576, None)
assert "--state-dir" in state_case(t, None, 524288)
state_case(t, None, 262144)

t = F.test("rope_the_word_must_hold_the_context", T + "LongContextFlagTest::test_the_word_must_hold_the_context (rope.context_error)")
assert "auto:4" in ctx_case(t, 1048576, "auto:2")
assert "CRUCIBLE_ROPE_MODE" in ctx_case(t, 262145, "plain")
assert "--ctx" in ctx_case(t, 1048577, "auto:4")

t = F.test("rope_a_rope_word_refuses_the_disk_tier", T + "LongContextFlagTest::test_a_rope_word_refuses_the_disk_tier (rope.state_dir_error)")
for word in ("auto:2", "yarn:2", "auto:4"):
    e = state_case(t, word, 262144)
    assert "--state-dir" in e and "CRUCIBLE_ROPE_MODE" in e

t = F.test("rope_the_long_profile_starts", T + "LongContextFlagTest::test_the_long_profile_starts (rope.context_error)")
for word in ("auto:2", "auto:2", "yarn:2"):
    assert ctx_case(t, 524288, word) is None

t = F.test("rope_the_daily_context_is_unchanged", T + "LongContextFlagTest::test_the_daily_context_is_unchanged (rope.context_error)")
assert ctx_case(t, 262144, None) is None

t = F.test("rope_reserve_word", "server/tests/test_yarn_host.py::ReplyReserveFlagTest::test_the_reserve_is_on_with_an_auto_word_only (rope.reserve_word)")
for word in ("auto:2", "auto:4", "yarn:2", None, "", "plain"):
    t.raw(f"assert!({'' if rope.reserve_word(word) else '!'}rope::reserve_word({rs_opt_str(word)}));")

t = F.test("rope_context_cap_words", "server/tests/test_yarn_host.py::LongContextFlagTest (the words of rope_context_cap that the start checks use)")
for word in (None, "", "plain", "yarn:2", "yarn:4", "auto:2", "auto:4", "auto:2.0", "yarn:4.0", "yarn:3", "auto:", "x"):
    t.raw(f"assert_eq!(rope_context_cap({rs_opt_str(word)}, ROPE_NATIVE_POSITIONS), {opt_int(rope.rope_context_cap(word))});")

F.write()
