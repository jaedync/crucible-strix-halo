"""tests/e1_hosts.rs: the Python unit tests of server/hosts.py."""
from gen import RustFile, rs_str, rs_opt_str
from server.hosts import ALLOWED_HOSTS_ENV, HostError, parse_allowed_hosts, resolve_allowed_hosts, host_allowed

F = RustFile("e1_hosts", """
E1 mirror tests of server/hosts.py (rust/crucible-server/src/hosts.rs). The Python tests that send a Host header through
the handler (200 or 403) are mirrored with host_allowed (true or false), the rule that the handler applies.
Expected values and error texts are the Python outputs (e1gen/gen_hosts.py).
""", uses=["crucible_server::hosts::{host_allowed, parse_allowed_hosts, resolve_allowed_hosts, Allowed}"], helpers="""
fn parse(text: &str) -> Option<Allowed> {
    parse_allowed_hosts(Some(text)).expect("a valid host list")
}

fn entries(list: &[(&str, Option<&str>)]) -> Option<Allowed> {
    Some(list.iter().map(|(h, p)| (h.to_string(), p.map(str::to_string))).collect())
}

fn allows(header: Option<&str>, allowed: &Option<Allowed>) -> bool {
    host_allowed(header, allowed.as_deref())
}
""")


def allowed_rs(value):
    if value is None:
        return "None"
    return "entries(&[" + ", ".join(f"({rs_str(h)}, {rs_opt_str(p)})" for h, p in value) + "])"


def allowed_expr(text):
    return "None" if text is None else f"parse({rs_str(text)})"


def host_checks(t, cases):
    """cases: (header, allowed list text or None, HTTP status of the Python test)."""
    for header, text, status in cases:
        allowed = None if text is None else parse_allowed_hosts(text)
        result = host_allowed(header, allowed)
        assert result == (status == 200), (header, text, status)
        t.raw(f"assert!({'' if result else '!'}allows({rs_opt_str(header)}, &{allowed_expr(text)}), {rs_str(f'{header!r} with {text!r}')});")


LOOPBACK = "127.0.0.1,localhost,[::1]"
T = "server/tests/test_allowed_hosts.py::"

t = F.test("hosts_proxy_host_is_accepted_by_default", T + "DefaultOpenTest::test_proxy_host_is_accepted_by_default")
host_checks(t, [(h, None, 200) for h in ("myserver:8080", "llama-swap.lan", "192.0.2.5:8080", "[fe80::1]:8080", "127.0.0.1:8790")])
t = F.test("hosts_missing_host_is_accepted_by_default", T + "DefaultOpenTest::test_missing_host_is_accepted_by_default")
host_checks(t, [(None, None, 200)])
t = F.test("hosts_utility_endpoint_follows_the_same_rule", T + "DefaultOpenTest::test_utility_endpoint_follows_the_same_rule")
host_checks(t, [("proxy:80", None, 200), ("proxy:80", "localhost", 403)])
t = F.test("hosts_unlisted_host_is_refused", T + "StrictTest::test_unlisted_host_is_refused_with_text_that_names_the_switches")
host_checks(t, [("myserver:8080", LOOPBACK, 403)])
t.raw("""
let message = crucible_server::hosts::REFUSED;
assert!(message.contains("CRUCIBLE_ALLOWED_HOSTS") && message.contains("--allowed-host") && !message.contains("myserver"));""")
from server.hosts import REFUSED
t.raw(f"assert_eq!(message, {rs_str(REFUSED)});")
t = F.test("hosts_listed_hosts_are_accepted_on_any_port", T + "StrictTest::test_listed_hosts_are_accepted_on_any_port")
host_checks(t, [(h, LOOPBACK, 200) for h in ("127.0.0.1:8790", "127.0.0.1:1234", "127.0.0.1", "localhost:8790", "[::1]:8790", "[::1]")])
t = F.test("hosts_match_ignores_case", T + "StrictTest::test_match_ignores_case")
host_checks(t, [(h, "MyServer:8080", 200) for h in ("myserver:8080", "MYSERVER:8080", "MyServer:8080")])
t = F.test("hosts_host_with_a_port_matches_only_that_port", T + "StrictTest::test_host_with_a_port_matches_only_that_port")
host_checks(t, [("myserver:8080", "myserver:8080", 200), ("myserver:9090", "myserver:8080", 403), ("myserver", "myserver:8080", 403)])
t = F.test("hosts_host_without_a_port_matches_any_port", T + "StrictTest::test_host_without_a_port_matches_any_port")
host_checks(t, [(h, "myserver", 200) for h in ("myserver:8080", "myserver:1", "myserver")])
t = F.test("hosts_look_alike_hosts_are_refused", T + "StrictTest::test_look_alike_hosts_are_refused")
host_checks(t, [(h, LOOPBACK, 403) for h in ("evil.com", "localhost.evil.com:8790", "127.0.0.1.evil.com", "xlocalhost", "[::2]:8790",
                                              "localhost@evil", "127.0.0.1:8790, evil.com", "", " ")])
t = F.test("hosts_missing_host_is_refused", T + "StrictTest::test_missing_host_is_refused")
host_checks(t, [(None, LOOPBACK, 403)])
t = F.test("hosts_leading_zeros_in_a_port_do_not_change_it", T + "StrictEdgeTest::test_leading_zeros_in_a_port_do_not_change_it")
host_checks(t, [("127.0.0.1:08790", "127.0.0.1:8790", 200), ("127.0.0.1:8790", "127.0.0.1:08790", 200),
                ("127.0.0.1:08791", "127.0.0.1:8790", 403)])
t = F.test("hosts_one_trailing_dot_names_the_same_host", T + "StrictEdgeTest::test_one_trailing_dot_names_the_same_host")
host_checks(t, [(h, LOOPBACK, 200) for h in ("localhost.", "localhost.:8790", "127.0.0.1.")] +
            [("localhost", "localhost.", 200), ("localhost..", LOOPBACK, 403), (".", LOOPBACK, 403)])

t = F.test("hosts_comma_list_and_blanks", T + "ParseTest::test_comma_list_and_blanks")
t.raw(f"assert_eq!(parse_allowed_hosts(Some(\" a , B:80 ,,\")).unwrap(), {allowed_rs(parse_allowed_hosts(' a , B:80 ,,'))});")
t = F.test("hosts_ipv6", T + "ParseTest::test_ipv6")
t.raw(f"assert_eq!(parse_allowed_hosts(Some(\"[::1],[FE80::1]:9\")).unwrap(), {allowed_rs(parse_allowed_hosts('[::1],[FE80::1]:9'))});")
t = F.test("hosts_empty_means_not_set", T + "ParseTest::test_empty_means_not_set")
for text in ("", "  ", ","):
    assert parse_allowed_hosts(text) is None
    t.raw(f"assert_eq!(parse_allowed_hosts(Some({rs_str(text)})).unwrap(), None);")
t.raw("assert_eq!(parse_allowed_hosts(None).unwrap(), None);")
t = F.test("hosts_bad_entries_are_errors", T + "ParseTest::test_bad_entries_are_errors")
for text in (".", "a b", "http://a", "a/b", "a:", "a:x", "a:99999", ":80", "a:80:90", "[::1", "::1", "*"):
    try:
        parse_allowed_hosts(text)
        raise AssertionError(text)
    except HostError as e:
        t.raw(f"assert_eq!(parse_allowed_hosts(Some({rs_str(text)})).unwrap_err(), {rs_str(str(e))});")


def resolve_rs(flags, env):
    return f"resolve_allowed_hosts(&[{', '.join(rs_str(f) + '.to_string()' for f in flags)}], {rs_opt_str(env.get(ALLOWED_HOSTS_ENV))})"


def resolve_case(t, flags, env):
    try:
        value = resolve_allowed_hosts(flags, env)
        t.raw(f"assert_eq!({resolve_rs(flags, env)}.unwrap(), {allowed_rs(value)});")
    except HostError as e:
        t.raw(f"assert_eq!({resolve_rs(flags, env)}.unwrap_err(), {rs_str(str(e))});")


t = F.test("hosts_default_is_open", T + "ResolveTest::test_default_is_open")
resolve_case(t, [], {})
t = F.test("hosts_env_turns_strict_mode_on", T + "ResolveTest::test_env_turns_strict_mode_on")
resolve_case(t, [], {ALLOWED_HOSTS_ENV: "a,b"})
t = F.test("hosts_flag_beats_env", T + "ResolveTest::test_flag_beats_env")
resolve_case(t, ["x:1"], {ALLOWED_HOSTS_ENV: "a,b"})
t = F.test("hosts_flag_is_repeatable_and_takes_a_comma_list", T + "ResolveTest::test_flag_is_repeatable_and_takes_a_comma_list")
resolve_case(t, ["a", "b:2,c"], {})
t = F.test("hosts_bad_env_is_an_error_that_names_the_variable", T + "ResolveTest::test_bad_env_is_an_error_that_names_the_variable")
resolve_case(t, [], {ALLOWED_HOSTS_ENV: "a b"})
t = F.test("hosts_a_flag_that_names_no_host_is_an_error_and_keeps_the_env_list",
           T + "ResolveTest::test_a_flag_that_names_no_host_is_an_error_and_keeps_the_env_list")
for flags in ([""], [","], [" "], ["", " "]):
    resolve_case(t, flags, {ALLOWED_HOSTS_ENV: "a,b"})
t = F.test("hosts_a_port_longer_than_the_int_limit_is_a_host_error", T + "LongPortTest::test_a_port_longer_than_the_int_limit_is_a_host_error")
try:
    parse_allowed_hosts("localhost:" + "9" * 5000)
except HostError as e:
    long_error = str(e)
t.raw("""let text = format!("localhost:{}", "9".repeat(5000));
// Python: repr(text) + " has a port outside 1 to 65535" (e1gen/gen_hosts.py checks this form).
assert_eq!(parse_allowed_hosts(Some(&text)).unwrap_err(), format!("'{text}' has a port outside 1 to 65535"));""")
assert long_error == repr("localhost:" + "9" * 5000) + " has a port outside 1 to 65535"

t = F.test("hosts_api_key_item_12_the_host_check_runs_first", "server/tests/test_api_key.py::test_item_12_the_host_check_runs_first (the Host rule)")
host_checks(t, [("127.0.0.1:8790", "localhost", 403), ("127.0.0.1:8790", "127.0.0.1", 200)])

F.write()
