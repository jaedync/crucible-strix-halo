//! E1 mirror tests of server/hosts.py (rust/crucible-server/src/hosts.rs). The Python tests that send a Host header through
//! the handler (200 or 403) are mirrored with host_allowed (true or false), the rule that the handler applies.
//! Expected values and error texts are the Python outputs (e1gen/gen_hosts.py).
mod e1_common;
use crucible_server::hosts::{host_allowed, parse_allowed_hosts, resolve_allowed_hosts, Allowed};
#[allow(unused_imports)]
use e1_common::*;

fn parse(text: &str) -> Option<Allowed> {
    parse_allowed_hosts(Some(text)).expect("a valid host list")
}

fn entries(list: &[(&str, Option<&str>)]) -> Option<Allowed> {
    Some(list.iter().map(|(h, p)| (h.to_string(), p.map(str::to_string))).collect())
}

fn allows(header: Option<&str>, allowed: &Option<Allowed>) -> bool {
    host_allowed(header, allowed.as_deref())
}

/// server/tests/test_allowed_hosts.py::DefaultOpenTest::test_proxy_host_is_accepted_by_default
#[test]
fn hosts_proxy_host_is_accepted_by_default() {
    assert!(allows(Some("myserver:8080"), &None), "'myserver:8080' with None");
    assert!(allows(Some("llama-swap.lan"), &None), "'llama-swap.lan' with None");
    assert!(allows(Some("192.0.2.5:8080"), &None), "'192.0.2.5:8080' with None");
    assert!(allows(Some("[fe80::1]:8080"), &None), "'[fe80::1]:8080' with None");
    assert!(allows(Some("127.0.0.1:8790"), &None), "'127.0.0.1:8790' with None");
}

/// server/tests/test_allowed_hosts.py::DefaultOpenTest::test_missing_host_is_accepted_by_default
#[test]
fn hosts_missing_host_is_accepted_by_default() {
    assert!(allows(None, &None), "None with None");
}

/// server/tests/test_allowed_hosts.py::DefaultOpenTest::test_utility_endpoint_follows_the_same_rule
#[test]
fn hosts_utility_endpoint_follows_the_same_rule() {
    assert!(allows(Some("proxy:80"), &None), "'proxy:80' with None");
    assert!(!allows(Some("proxy:80"), &parse("localhost")), "'proxy:80' with 'localhost'");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_unlisted_host_is_refused_with_text_that_names_the_switches
#[test]
fn hosts_unlisted_host_is_refused() {
    assert!(
        !allows(Some("myserver:8080"), &parse("127.0.0.1,localhost,[::1]")),
        "'myserver:8080' with '127.0.0.1,localhost,[::1]'"
    );
    let message = crucible_server::hosts::REFUSED;
    assert!(
        message.contains("CRUCIBLE_ALLOWED_HOSTS")
            && message.contains("--allowed-host")
            && !message.contains("myserver")
    );
    assert_eq!(message, "The Host header is not allowed. For the service or a server that ./crucible start made, run `./crucible setup --allowed-host NAME` (it restarts the server). For a server that you start by hand with python -m server, add the name to CRUCIBLE_ALLOWED_HOSTS (comma-separated) or give it to --allowed-host.");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_listed_hosts_are_accepted_on_any_port
#[test]
fn hosts_listed_hosts_are_accepted_on_any_port() {
    assert!(
        allows(Some("127.0.0.1:8790"), &parse("127.0.0.1,localhost,[::1]")),
        "'127.0.0.1:8790' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        allows(Some("127.0.0.1:1234"), &parse("127.0.0.1,localhost,[::1]")),
        "'127.0.0.1:1234' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        allows(Some("127.0.0.1"), &parse("127.0.0.1,localhost,[::1]")),
        "'127.0.0.1' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        allows(Some("localhost:8790"), &parse("127.0.0.1,localhost,[::1]")),
        "'localhost:8790' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        allows(Some("[::1]:8790"), &parse("127.0.0.1,localhost,[::1]")),
        "'[::1]:8790' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(allows(Some("[::1]"), &parse("127.0.0.1,localhost,[::1]")), "'[::1]' with '127.0.0.1,localhost,[::1]'");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_match_ignores_case
#[test]
fn hosts_match_ignores_case() {
    assert!(allows(Some("myserver:8080"), &parse("MyServer:8080")), "'myserver:8080' with 'MyServer:8080'");
    assert!(allows(Some("MYSERVER:8080"), &parse("MyServer:8080")), "'MYSERVER:8080' with 'MyServer:8080'");
    assert!(allows(Some("MyServer:8080"), &parse("MyServer:8080")), "'MyServer:8080' with 'MyServer:8080'");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_host_with_a_port_matches_only_that_port
#[test]
fn hosts_host_with_a_port_matches_only_that_port() {
    assert!(allows(Some("myserver:8080"), &parse("myserver:8080")), "'myserver:8080' with 'myserver:8080'");
    assert!(!allows(Some("myserver:9090"), &parse("myserver:8080")), "'myserver:9090' with 'myserver:8080'");
    assert!(!allows(Some("myserver"), &parse("myserver:8080")), "'myserver' with 'myserver:8080'");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_host_without_a_port_matches_any_port
#[test]
fn hosts_host_without_a_port_matches_any_port() {
    assert!(allows(Some("myserver:8080"), &parse("myserver")), "'myserver:8080' with 'myserver'");
    assert!(allows(Some("myserver:1"), &parse("myserver")), "'myserver:1' with 'myserver'");
    assert!(allows(Some("myserver"), &parse("myserver")), "'myserver' with 'myserver'");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_look_alike_hosts_are_refused
#[test]
fn hosts_look_alike_hosts_are_refused() {
    assert!(
        !allows(Some("evil.com"), &parse("127.0.0.1,localhost,[::1]")),
        "'evil.com' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        !allows(Some("localhost.evil.com:8790"), &parse("127.0.0.1,localhost,[::1]")),
        "'localhost.evil.com:8790' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        !allows(Some("127.0.0.1.evil.com"), &parse("127.0.0.1,localhost,[::1]")),
        "'127.0.0.1.evil.com' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        !allows(Some("xlocalhost"), &parse("127.0.0.1,localhost,[::1]")),
        "'xlocalhost' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        !allows(Some("[::2]:8790"), &parse("127.0.0.1,localhost,[::1]")),
        "'[::2]:8790' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        !allows(Some("localhost@evil"), &parse("127.0.0.1,localhost,[::1]")),
        "'localhost@evil' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        !allows(Some("127.0.0.1:8790, evil.com"), &parse("127.0.0.1,localhost,[::1]")),
        "'127.0.0.1:8790, evil.com' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(!allows(Some(""), &parse("127.0.0.1,localhost,[::1]")), "'' with '127.0.0.1,localhost,[::1]'");
    assert!(!allows(Some(" "), &parse("127.0.0.1,localhost,[::1]")), "' ' with '127.0.0.1,localhost,[::1]'");
}

/// server/tests/test_allowed_hosts.py::StrictTest::test_missing_host_is_refused
#[test]
fn hosts_missing_host_is_refused() {
    assert!(!allows(None, &parse("127.0.0.1,localhost,[::1]")), "None with '127.0.0.1,localhost,[::1]'");
}

/// server/tests/test_allowed_hosts.py::StrictEdgeTest::test_leading_zeros_in_a_port_do_not_change_it
#[test]
fn hosts_leading_zeros_in_a_port_do_not_change_it() {
    assert!(allows(Some("127.0.0.1:08790"), &parse("127.0.0.1:8790")), "'127.0.0.1:08790' with '127.0.0.1:8790'");
    assert!(allows(Some("127.0.0.1:8790"), &parse("127.0.0.1:08790")), "'127.0.0.1:8790' with '127.0.0.1:08790'");
    assert!(!allows(Some("127.0.0.1:08791"), &parse("127.0.0.1:8790")), "'127.0.0.1:08791' with '127.0.0.1:8790'");
}

/// server/tests/test_allowed_hosts.py::StrictEdgeTest::test_one_trailing_dot_names_the_same_host
#[test]
fn hosts_one_trailing_dot_names_the_same_host() {
    assert!(
        allows(Some("localhost."), &parse("127.0.0.1,localhost,[::1]")),
        "'localhost.' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        allows(Some("localhost.:8790"), &parse("127.0.0.1,localhost,[::1]")),
        "'localhost.:8790' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(
        allows(Some("127.0.0.1."), &parse("127.0.0.1,localhost,[::1]")),
        "'127.0.0.1.' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(allows(Some("localhost"), &parse("localhost.")), "'localhost' with 'localhost.'");
    assert!(
        !allows(Some("localhost.."), &parse("127.0.0.1,localhost,[::1]")),
        "'localhost..' with '127.0.0.1,localhost,[::1]'"
    );
    assert!(!allows(Some("."), &parse("127.0.0.1,localhost,[::1]")), "'.' with '127.0.0.1,localhost,[::1]'");
}

/// server/tests/test_allowed_hosts.py::ParseTest::test_comma_list_and_blanks
#[test]
fn hosts_comma_list_and_blanks() {
    assert_eq!(parse_allowed_hosts(Some(" a , B:80 ,,")).unwrap(), entries(&[("a", None), ("b", Some("80"))]));
}

/// server/tests/test_allowed_hosts.py::ParseTest::test_ipv6
#[test]
fn hosts_ipv6() {
    assert_eq!(
        parse_allowed_hosts(Some("[::1],[FE80::1]:9")).unwrap(),
        entries(&[("[::1]", None), ("[fe80::1]", Some("9"))])
    );
}

/// server/tests/test_allowed_hosts.py::ParseTest::test_empty_means_not_set
#[test]
fn hosts_empty_means_not_set() {
    assert_eq!(parse_allowed_hosts(Some("")).unwrap(), None);
    assert_eq!(parse_allowed_hosts(Some("  ")).unwrap(), None);
    assert_eq!(parse_allowed_hosts(Some(",")).unwrap(), None);
    assert_eq!(parse_allowed_hosts(None).unwrap(), None);
}

/// server/tests/test_allowed_hosts.py::ParseTest::test_bad_entries_are_errors
#[test]
fn hosts_bad_entries_are_errors() {
    assert_eq!(parse_allowed_hosts(Some(".")).unwrap_err(), "'.' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("a b")).unwrap_err(), "'a b' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("http://a")).unwrap_err(), "'http://a' has a port outside 1 to 65535");
    assert_eq!(parse_allowed_hosts(Some("a/b")).unwrap_err(), "'a/b' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("a:")).unwrap_err(), "'a:' has a port outside 1 to 65535");
    assert_eq!(parse_allowed_hosts(Some("a:x")).unwrap_err(), "'a:x' has a port outside 1 to 65535");
    assert_eq!(parse_allowed_hosts(Some("a:99999")).unwrap_err(), "'a:99999' has a port outside 1 to 65535");
    assert_eq!(parse_allowed_hosts(Some(":80")).unwrap_err(), "':80' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("a:80:90")).unwrap_err(), "'a:80:90' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("[::1")).unwrap_err(), "'[::1' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("::1")).unwrap_err(), "'::1' is not a host name");
    assert_eq!(parse_allowed_hosts(Some("*")).unwrap_err(), "'*' is not a host name");
}

/// server/tests/test_allowed_hosts.py::ResolveTest::test_default_is_open
#[test]
fn hosts_default_is_open() {
    assert_eq!(resolve_allowed_hosts(&[], None).unwrap(), None);
}

/// server/tests/test_allowed_hosts.py::ResolveTest::test_env_turns_strict_mode_on
#[test]
fn hosts_env_turns_strict_mode_on() {
    assert_eq!(resolve_allowed_hosts(&[], Some("a,b")).unwrap(), entries(&[("a", None), ("b", None)]));
}

/// server/tests/test_allowed_hosts.py::ResolveTest::test_flag_beats_env
#[test]
fn hosts_flag_beats_env() {
    assert_eq!(resolve_allowed_hosts(&["x:1".to_string()], Some("a,b")).unwrap(), entries(&[("x", Some("1"))]));
}

/// server/tests/test_allowed_hosts.py::ResolveTest::test_flag_is_repeatable_and_takes_a_comma_list
#[test]
fn hosts_flag_is_repeatable_and_takes_a_comma_list() {
    assert_eq!(
        resolve_allowed_hosts(&["a".to_string(), "b:2,c".to_string()], None).unwrap(),
        entries(&[("a", None), ("b", Some("2")), ("c", None)])
    );
}

/// server/tests/test_allowed_hosts.py::ResolveTest::test_bad_env_is_an_error_that_names_the_variable
#[test]
fn hosts_bad_env_is_an_error_that_names_the_variable() {
    assert_eq!(
        resolve_allowed_hosts(&[], Some("a b")).unwrap_err(),
        "CRUCIBLE_ALLOWED_HOSTS: 'a b' is not a host name"
    );
}

/// server/tests/test_allowed_hosts.py::ResolveTest::test_a_flag_that_names_no_host_is_an_error_and_keeps_the_env_list
#[test]
fn hosts_a_flag_that_names_no_host_is_an_error_and_keeps_the_env_list() {
    assert_eq!(resolve_allowed_hosts(&["".to_string()], Some("a,b")).unwrap_err(), "--allowed-host names no host");
    assert_eq!(resolve_allowed_hosts(&[",".to_string()], Some("a,b")).unwrap_err(), "--allowed-host names no host");
    assert_eq!(resolve_allowed_hosts(&[" ".to_string()], Some("a,b")).unwrap_err(), "--allowed-host names no host");
    assert_eq!(
        resolve_allowed_hosts(&["".to_string(), " ".to_string()], Some("a,b")).unwrap_err(),
        "--allowed-host names no host"
    );
}

/// server/tests/test_allowed_hosts.py::LongPortTest::test_a_port_longer_than_the_int_limit_is_a_host_error
#[test]
fn hosts_a_port_longer_than_the_int_limit_is_a_host_error() {
    let text = format!("localhost:{}", "9".repeat(5000));
    // Python: repr(text) + " has a port outside 1 to 65535" (e1gen/gen_hosts.py checks this form).
    assert_eq!(parse_allowed_hosts(Some(&text)).unwrap_err(), format!("'{text}' has a port outside 1 to 65535"));
}

/// server/tests/test_api_key.py::test_item_12_the_host_check_runs_first (the Host rule)
#[test]
fn hosts_api_key_item_12_the_host_check_runs_first() {
    assert!(!allows(Some("127.0.0.1:8790"), &parse("localhost")), "'127.0.0.1:8790' with 'localhost'");
    assert!(allows(Some("127.0.0.1:8790"), &parse("127.0.0.1")), "'127.0.0.1:8790' with '127.0.0.1'");
}
