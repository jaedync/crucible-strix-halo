//! E1 mirror tests of rust/crucible-server/src/conn.rs: the request line and header rules of Python's http.server
//! (BaseHTTPRequestHandler.handle_one_request up to the method call) that server/http.py relies on, and the SH-3
//! access line. The protocol tests of server/tests/test_server_hardening.py send raw bytes to a socket; here the same
//! bytes go to read_head, and the expected values are the stdlib parse of the same bytes (e1gen/conn_probe.py,
//! Python 3.14) and the Python access line (http.py Handler.log_request).
mod e1_common;
use crucible_server::conn::{access_line, read_head, HeadRead, Headers};
#[allow(unused_imports)]
use e1_common::*;

/// What read_head gives, in the form of e1gen/conn_probe.py head().
#[derive(Debug, PartialEq)]
enum Got {
    Closed,
    Blank,
    Error(u16, String, Option<String>),
    Ok(String, String, String, bool, Option<Vec<(String, String)>>),
}

fn got(data: &[u8]) -> Got {
    let mut reader = std::io::BufReader::new(data);
    match read_head(&mut reader).unwrap() {
        HeadRead::Closed => Got::Closed,
        HeadRead::Blank => Got::Blank,
        HeadRead::Error(e) => Got::Error(e.status, e.version, e.command),
        // An HTTP/0.9 head has no headers: Python keeps an empty Message, Rust None. Both read as no header.
        HeadRead::Ok(h) => {
            Got::Ok(h.command, h.path, h.version, h.close, Some(h.headers.map(|h| h.items).unwrap_or_default()))
        }
    }
}

/// Every difference of the table, not only the first.
fn collect(diffs: &mut Vec<String>, rust: Got, python: Got, note: &str) {
    if rust != python {
        diffs.push(format!("{note}: Rust {rust:?} != Python {python:?}"));
    }
}

fn items(list: &[(&str, &str)]) -> Option<Vec<(String, String)>> {
    Some(list.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect())
}

/// The access line without its "[date]" part (log_date_time_string is the clock).
fn without_date(line: &str) -> String {
    let start = line.find(" [").unwrap();
    let end = line.find("] ").unwrap();
    format!("{}{}", &line[..start], &line[end + 1..])
}

/// server/tests/test_server_hardening.py::test_protocol_errors_are_json_with_an_error_line[5 cases] (the head parse; 501 is the handler's method check)
#[test]
fn hardening_protocol_errors_are_json_with_an_error_line() {
    assert_eq!(
        got(&b"PUT /v1/models HTTP/1.1\r\nHost: x\r\n\r\n"[..]),
        Got::Ok("PUT".into(), "/v1/models".into(), "HTTP/1.1".into(), false, items(&[("Host", "x")]))
    );
    assert_eq!(
        got(&b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n"[..]),
        Got::Ok("OPTIONS".into(), "/v1/chat/completions".into(), "HTTP/1.1".into(), false, items(&[("Host", "x")]))
    );
    assert_eq!(
        got(&[b"GET /v1/models HTTP/1.1\r\n".to_vec(), b"X-A: b\r\n".repeat(120), b"\r\n".to_vec()].concat()),
        Got::Error(431, "HTTP/1.1".to_string(), Some("GET".to_string()))
    );
    assert_eq!(
        got(&[b"GET /v1/models HTTP/1.1\r\nX-A: ".to_vec(), b"b".repeat(70000), b"\r\n\r\n".to_vec()].concat()),
        Got::Error(431, "HTTP/1.1".to_string(), Some("GET".to_string()))
    );
    assert_eq!(
        got(&[b"G".repeat(70000), b" /v1/models HTTP/1.1\r\n\r\n".to_vec()].concat()),
        Got::Error(414, "".to_string(), Some("".to_string()))
    );
}

/// server/tests/test_server_hardening.py::test_the_access_log_never_records_request_text[5 cases] (the head parse and the access line)
#[test]
fn hardening_the_access_log_never_records_request_text() {
    assert_eq!(got(&b"GARBAGE CANARY5521\r\n\r\n"[..]), Got::Error(400, "".to_string(), None));
    assert_eq!(
        without_date(&access_line(None, None, Some(""), "127.0.0.1", "400", "-")),
        "127.0.0.1 - - \"OTHER <other> OTHER\" 400 -\n"
    );
    assert_eq!(
        got(&b"POST /v1/CANARY5521 HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n"[..]),
        Got::Ok(
            "POST".into(),
            "/v1/CANARY5521".into(),
            "HTTP/1.1".into(),
            false,
            items(&[("Host", "x"), ("Content-Length", "0")])
        )
    );
    assert_eq!(
        without_date(&access_line(Some("POST"), Some("/v1/CANARY5521"), Some("HTTP/1.1"), "127.0.0.1", "404", "-")),
        "127.0.0.1 - - \"POST <other> HTTP/1.1\" 404 -\n"
    );
    assert_eq!(
        got(&b"GET /v1/models?q=CANARY5521 HTTP/1.1\r\nHost: x\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/v1/models?q=CANARY5521".into(), "HTTP/1.1".into(), false, items(&[("Host", "x")]))
    );
    assert_eq!(
        without_date(&access_line(
            Some("GET"),
            Some("/v1/models?q=CANARY5521"),
            Some("HTTP/1.1"),
            "127.0.0.1",
            "200",
            "-"
        )),
        "127.0.0.1 - - \"GET /v1/models HTTP/1.1\" 200 -\n"
    );
    assert_eq!(
        got(&b"BREWCANARY5521 /v1/models HTTP/1.1\r\nHost: x\r\n\r\n"[..]),
        Got::Ok("BREWCANARY5521".into(), "/v1/models".into(), "HTTP/1.1".into(), false, items(&[("Host", "x")]))
    );
    assert_eq!(
        without_date(&access_line(
            Some("BREWCANARY5521"),
            Some("/v1/models"),
            Some("HTTP/1.1"),
            "127.0.0.1",
            "501",
            "-"
        )),
        "127.0.0.1 - - \"OTHER /v1/models HTTP/1.1\" 501 -\n"
    );
    assert_eq!(got(&b"GET /CANARY5521 HTTP/9.9\r\n\r\n"[..]), Got::Error(505, "HTTP/9.9".to_string(), None));
    assert_eq!(
        without_date(&access_line(None, None, Some("HTTP/9.9"), "127.0.0.1", "505", "-")),
        "127.0.0.1 - - \"OTHER <other> OTHER\" 505 -\n"
    );
}

/// server/tests/test_server_hardening.py::test_the_access_log_keeps_known_endpoints (the access line)
#[test]
fn hardening_the_access_log_keeps_known_endpoints() {
    assert_eq!(got(&b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8790\r\nContent-Type: application/json\r\nContent-Length: 70\r\n\r\n"[..]), Got::Ok("POST".into(), "/v1/chat/completions".into(), "HTTP/1.1".into(), false, items(&[("Host", "127.0.0.1:8790"), ("Content-Type", "application/json"), ("Content-Length", "70")])));
    assert_eq!(
        without_date(&access_line(
            Some("POST"),
            Some("/v1/chat/completions"),
            Some("HTTP/1.1"),
            "127.0.0.1",
            "200",
            "-"
        )),
        "127.0.0.1 - - \"POST /v1/chat/completions HTTP/1.1\" 200 -\n"
    );
}

/// server/tests/test_server_hardening.py::test_the_access_log_keeps_the_utility_endpoints[4 cases] (the access line)
#[test]
fn hardening_the_access_log_keeps_the_utility_endpoints() {
    assert_eq!(
        without_date(&access_line(
            Some("POST"),
            Some("/v1/messages/count_tokens"),
            Some("HTTP/1.1"),
            "127.0.0.1",
            "200",
            "-"
        )),
        "127.0.0.1 - - \"POST /v1/messages/count_tokens HTTP/1.1\" 200 -\n"
    );
    assert_eq!(
        without_date(&access_line(Some("POST"), Some("/tokenize"), Some("HTTP/1.1"), "127.0.0.1", "200", "-")),
        "127.0.0.1 - - \"POST /tokenize HTTP/1.1\" 200 -\n"
    );
    assert_eq!(
        without_date(&access_line(Some("POST"), Some("/v1/tokenize"), Some("HTTP/1.1"), "127.0.0.1", "200", "-")),
        "127.0.0.1 - - \"POST /v1/tokenize HTTP/1.1\" 200 -\n"
    );
    assert_eq!(
        without_date(&access_line(Some("POST"), Some("/apply-template"), Some("HTTP/1.1"), "127.0.0.1", "200", "-")),
        "127.0.0.1 - - \"POST /apply-template HTTP/1.1\" 200 -\n"
    );
}

/// http.server BaseHTTPRequestHandler.parse_request (Python 3.14) on the request heads below
#[test]
fn stdlib_request_line_and_header_rules() {
    let mut diffs: Vec<String> = vec![];
    collect(&mut diffs, got(&b""[..]), Got::Closed, "b''");
    collect(&mut diffs, got(&b"\r\n"[..]), Got::Blank, "b'\\r\\n'");
    collect(&mut diffs, got(&b"  \t \r\n"[..]), Got::Blank, "b'  \\t \\r\\n'");
    collect(&mut diffs, got(&b"GET\r\n"[..]), Got::Error(400, "".to_string(), None), "b'GET\\r\\n'");
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1 extra\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/1.1 extra\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.0\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.0".into(), true, items(&[])),
        "b'GET / HTTP/1.0\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET / HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/01.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/01.1".into(), false, items(&[])),
        "b'GET / HTTP/01.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1.1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/1.1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/a.b\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/a.b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / http/1.1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / http/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/0.9\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/0.9".into(), true, items(&[])),
        "b'GET / HTTP/0.9\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/12345678901.1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/12345678901.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.12345678901\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/1.12345678901\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/\xb9.1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/\\xb9.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.-1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/1.-1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/+1.1\r\n\r\n"[..]),
        Got::Error(400, "".to_string(), None),
        "b'GET / HTTP/+1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1 \r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET / HTTP/1.1 \\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.0".into(), false, items(&[("Connection", "keep-alive")])),
        "b'GET / HTTP/1.0\\r\\nConnection: keep-alive\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nConnection: close\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), true, items(&[("Connection", "close")])),
        "b'GET / HTTP/1.1\\r\\nConnection: close\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nConnection: Keep-Alive\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("Connection", "Keep-Alive")])),
        "b'GET / HTTP/1.1\\r\\nConnection: Keep-Alive\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nConnection: CLOSE\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), true, items(&[("Connection", "CLOSE")])),
        "b'GET / HTTP/1.1\\r\\nConnection: CLOSE\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nConnection: close, x\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("Connection", "close, x")])),
        "b'GET / HTTP/1.1\\r\\nConnection: close, x\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET //a//b HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/a//b".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET //a//b HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET //a HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/a".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET //a HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET /a//b HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/a//b".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET /a//b HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET // HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET // HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET /\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/0.9".into(), true, items(&[])),
        "b'GET /\\r\\n'",
    );
    collect(&mut diffs, got(&b"POST /\r\n"[..]), Got::Error(400, "".to_string(), None), "b'POST /\\r\\n'");
    collect(
        &mut diffs,
        got(&b"GET //x\r\n"[..]),
        Got::Ok("GET".into(), "/x".into(), "HTTP/0.9".into(), true, items(&[])),
        "b'GET //x\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET /v1/models\r\nHost: x\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/v1/models".into(), "HTTP/0.9".into(), true, items(&[])),
        "b'GET /v1/models\\r\\nHost: x\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET\t/\tHTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET\\t/\\tHTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET /\x1cHTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET /\\x1cHTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET  /  HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET  /  HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\n\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET / HTTP/1.1\\n\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("Host", "a"), ("Host", "b")])),
        "b'GET / HTTP/1.1\\r\\nHost: a\\r\\nHost: b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A: one\r\n two\r\n\tthree\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "one\r\n two\r\n\tthree")])),
        "b'GET / HTTP/1.1\\r\\nX-A: one\\r\\n two\\r\\n\\tthree\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\n continued\r\nX-A: b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b")])),
        "b'GET / HTTP/1.1\\r\\n continued\\r\\nX-A: b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nnot a header\r\nX-A: b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET / HTTP/1.1\\r\\nnot a header\\r\\nX-A: b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nFrom me\r\nX-A: b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b")])),
        "b'GET / HTTP/1.1\\r\\nFrom me\\r\\nX-A: b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\n: empty name\r\nX-A: b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b")])),
        "b'GET / HTTP/1.1\\r\\n: empty name\\r\\nX-A: b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX A: b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET / HTTP/1.1\\r\\nX A: b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A:b\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b")])),
        "b'GET / HTTP/1.1\\r\\nX-A:b\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A:   b  \r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b  ")])),
        "b'GET / HTTP/1.1\\r\\nX-A:   b  \\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A:\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "")])),
        "b'GET / HTTP/1.1\\r\\nX-A:\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A: caf\xe9\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "café")])),
        "b'GET / HTTP/1.1\\r\\nX-A: caf\\xe9\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A: a\rb\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "a")])),
        "b'GET / HTTP/1.1\\r\\nX-A: a\\rb\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A: b\r\n"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b")])),
        "b'GET / HTTP/1.1\\r\\nX-A: b\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nX-A: b"[..]),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", "b")])),
        "b'GET / HTTP/1.1\\r\\nX-A: b'",
    );
    collect(
        &mut diffs,
        got(&b"GET /caf\xe9 HTTP/1.1\r\n\r\n"[..]),
        Got::Ok("GET".into(), "/café".into(), "HTTP/1.1".into(), false, items(&[])),
        "b'GET /caf\\xe9 HTTP/1.1\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&b"GET / HTTP/1.1\r\nContent-Type: application/json; charset=utf-8\r\n\r\n"[..]),
        Got::Ok(
            "GET".into(),
            "/".into(),
            "HTTP/1.1".into(),
            false,
            items(&[("Content-Type", "application/json; charset=utf-8")]),
        ),
        "b'GET / HTTP/1.1\\r\\nContent-Type: application/json; charset=utf-8\\r\\n\\r\\n'",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\n".to_vec(), b"X-A: b\r\n".repeat(99), b"\r\n".to_vec()].concat()),
        Got::Ok(
            "GET".into(),
            "/".into(),
            "HTTP/1.1".into(),
            false,
            items(&[
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
                ("X-A", "b"),
            ]),
        ),
        "99 headers",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\n".to_vec(), b"X-A: b\r\n".repeat(100), b"\r\n".to_vec()].concat()),
        Got::Error(431, "HTTP/1.1".to_string(), Some("GET".to_string())),
        "100 headers",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\n".to_vec(), b"X-A: b\r\n".repeat(101), b"\r\n".to_vec()].concat()),
        Got::Error(431, "HTTP/1.1".to_string(), Some("GET".to_string())),
        "101 headers",
    );
    collect(
        &mut diffs,
        got(&[b"G".repeat(65521), b" / HTTP/1.1\r\n\r\n".to_vec()].concat()),
        Got::Ok("G".repeat(65521), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "request line of 65534 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\nX-A: ".to_vec(), b"b".repeat(65527), b"\r\n\r\n".to_vec()].concat()),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", &"b".repeat(65527))])),
        "header line of 65534 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"G".repeat(65522), b" / HTTP/1.1\r\n\r\n".to_vec()].concat()),
        Got::Ok("G".repeat(65522), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "request line of 65535 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\nX-A: ".to_vec(), b"b".repeat(65528), b"\r\n\r\n".to_vec()].concat()),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", &"b".repeat(65528))])),
        "header line of 65535 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"G".repeat(65523), b" / HTTP/1.1\r\n\r\n".to_vec()].concat()),
        Got::Ok("G".repeat(65523), "/".into(), "HTTP/1.1".into(), false, items(&[])),
        "request line of 65536 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\nX-A: ".to_vec(), b"b".repeat(65529), b"\r\n\r\n".to_vec()].concat()),
        Got::Ok("GET".into(), "/".into(), "HTTP/1.1".into(), false, items(&[("X-A", &"b".repeat(65529))])),
        "header line of 65536 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"G".repeat(65524), b" / HTTP/1.1\r\n\r\n".to_vec()].concat()),
        Got::Error(414, "".to_string(), Some("".to_string())),
        "request line of 65537 bytes",
    );
    collect(
        &mut diffs,
        got(&[b"GET / HTTP/1.1\r\nX-A: ".to_vec(), b"b".repeat(65530), b"\r\n\r\n".to_vec()].concat()),
        Got::Error(431, "HTTP/1.1".to_string(), Some("GET".to_string())),
        "header line of 65537 bytes",
    );
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}

/// email.message.Message.get_content_type (the 415 check of http.py read_body; test_a_refused_body_is_read_so_the_client_gets_the_error sends text/plain)
#[test]
fn stdlib_content_type() {
    let mut diffs: Vec<String> = vec![];
    let ct = Headers::new(vec![]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "None", "text/plain"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "application/json".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "text/plain".to_string())]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'text/plain'", "text/plain"));
    }
    let ct =
        Headers::new(vec![("Content-Type".to_string(), "Application/JSON; charset=utf-8".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'Application/JSON; charset=utf-8'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), " application/json ".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "' application/json '", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "".to_string())]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "''", "text/plain"));
    }
    let ct =
        Headers::new(vec![("Content-Type".to_string(), "application/json, text/plain".to_string())]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json, text/plain'", "text/plain"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "applicationjson".to_string())]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'applicationjson'", "text/plain"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "a/b/c".to_string())]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'a/b/c'", "text/plain"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "application/json\u{1c}".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json\\x1c'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "\u{1f}application/json".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'\\x1fapplication/json'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "application/json\u{a0}".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json\\xa0'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "application/json\u{85}".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json\\x85'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "application/json\t".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json\\t'", "application/json"));
    }
    let ct =
        Headers::new(vec![("Content-Type".to_string(), "multipart/form-data; boundary=x".to_string())]).content_type();
    if ct != "multipart/form-data" {
        diffs.push(format!(
            "{}: Rust {ct:?} != Python {:?}",
            "'multipart/form-data; boundary=x'", "multipart/form-data"
        ));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), "application/json;".to_string())]).content_type();
    if ct != "application/json" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "'application/json;'", "application/json"));
    }
    let ct = Headers::new(vec![("Content-Type".to_string(), ";application/json".to_string())]).content_type();
    if ct != "text/plain" {
        diffs.push(format!("{}: Rust {ct:?} != Python {:?}", "';application/json'", "text/plain"));
    }
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}
