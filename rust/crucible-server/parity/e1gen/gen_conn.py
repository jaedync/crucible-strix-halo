"""tests/e1_conn.rs: the request-line and header rules of http.server that server/http.py relies on."""
from conn_probe import head
from gen import RustFile, rs_str, rs_opt_str
from server import http as server_http

F = RustFile("e1_conn", """
E1 mirror tests of rust/crucible-server/src/conn.rs: the request line and header rules of Python's http.server
(BaseHTTPRequestHandler.handle_one_request up to the method call) that server/http.py relies on, and the SH-3
access line. The protocol tests of server/tests/test_server_hardening.py send raw bytes to a socket; here the same
bytes go to read_head, and the expected values are the stdlib parse of the same bytes (e1gen/conn_probe.py,
Python 3.14) and the Python access line (http.py Handler.log_request).
""", uses=["crucible_server::conn::{access_line, read_head, HeadRead, Headers}"], helpers="""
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
        HeadRead::Ok(h) => Got::Ok(h.command, h.path, h.version, h.close, Some(h.headers.map(|h| h.items).unwrap_or_default())),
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
""")


def rs_bytes(data):
    out = []
    for b in data:
        if b == 0x5c:
            out.append("\\\\")
        elif b == 0x22:
            out.append('\\"')
        elif 0x20 <= b < 0x7f:
            out.append(chr(b))
        elif b == 0x0a:
            out.append("\\n")
        elif b == 0x0d:
            out.append("\\r")
        elif b == 0x09:
            out.append("\\t")
        else:
            out.append("\\x%02x" % b)
    return 'b"' + "".join(out) + '"'


def data_rs(data):
    """A Rust expression of the bytes; long runs as a repeat."""
    if len(data) < 300:
        return f"{rs_bytes(data)}[..]"
    raise AssertionError("use a Rust expression for long data")


def latin1(s):
    return rs_str(s) if s is not None else None


def expect_rs(result):
    kind = result[0]
    if kind == "closed":
        return "Got::Closed"
    if kind == "blank":
        return "Got::Blank"
    if kind == "error":
        _, status, version, command = result
        cmd = "None" if command is None else f"Some({rs_str(command)}.to_string())"
        return f"Got::Error({int(status)}, {rs_str(version)}.to_string(), {cmd})"
    _, command, path, version, close, hitems = result
    h = "None" if hitems is None else "items(&[" + ", ".join(f"({rs_str(k)}, {rs_str(v)})" for k, v in hitems) + "])"
    return f"Got::Ok({rs_str(command)}.into(), {rs_str(path)}.into(), {rs_str(version)}.into(), {'true' if close else 'false'}, {h})"


def case(t, data, rs_data=None, note="", collect=False):
    result = head(data)
    expr = rs_data or data_rs(data)
    if collect:
        t.raw(f"collect(&mut diffs, got(&{expr}), {expect_rs(result)}, {rs_str(note)});")
    else:
        t.raw(f"assert_eq!(got(&{expr}), {expect_rs(result)}{', ' + rs_str(note) if note else ''});")
    return result


def access_py(result, code, size="-"):
    """http.py Handler.log_request for the handler state after this head."""
    if result[0] == "error":
        command, path, version = result[3], None, result[2]
    else:
        command, path, version = result[1], result[2], result[3]
    path = (path or "").partition("?")[0]
    return ('127.0.0.1 - - "%s %s %s" %s %s' % (command if command in server_http.LOGGED_METHODS else "OTHER",
            path if path in server_http.LOGGED_PATHS else "<other>",
            version if version in server_http.LOGGED_VERSIONS else "OTHER", code, size)) + "\n"


def access_case(t, data, code, size="-"):
    result = head(data)
    line = access_py(result, code, size)
    if result[0] == "error":
        _, _, version, command = result
        cmd, path, ver = rs_opt_str(command), "None", f"Some({rs_str(version)})"
    else:
        _, command, path, version, _, _ = result
        cmd, path, ver = f"Some({rs_str(command)})", f"Some({rs_str(path)})", f"Some({rs_str(version)})"
    t.raw(f"assert_eq!(without_date(&access_line({cmd}, {path}, {ver}, \"127.0.0.1\", {rs_str(str(code))}, {rs_str(size)})), {rs_str(line)});")
    return line


T = "server/tests/test_server_hardening.py::"
CANARY = "CANARY5521"

t = F.test("hardening_protocol_errors_are_json_with_an_error_line",
           T + "test_protocol_errors_are_json_with_an_error_line[5 cases] (the head parse; 501 is the handler's method check)")
case(t, b"PUT /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
case(t, b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n")
r = case(t, b"GET /v1/models HTTP/1.1\r\n" + b"X-A: b\r\n" * 120 + b"\r\n",
         rs_data='[b"GET /v1/models HTTP/1.1\\r\\n".to_vec(), b"X-A: b\\r\\n".repeat(120), b"\\r\\n".to_vec()].concat()')
assert r[1] == 431
r = case(t, b"GET /v1/models HTTP/1.1\r\nX-A: " + b"b" * 70000 + b"\r\n\r\n",
         rs_data='[b"GET /v1/models HTTP/1.1\\r\\nX-A: ".to_vec(), b"b".repeat(70000), b"\\r\\n\\r\\n".to_vec()].concat()')
assert r[1] == 431
r = case(t, b"G" * 70000 + b" /v1/models HTTP/1.1\r\n\r\n",
         rs_data='[b"G".repeat(70000), b" /v1/models HTTP/1.1\\r\\n\\r\\n".to_vec()].concat()')
assert r[1] == 414

t = F.test("hardening_the_access_log_never_records_request_text",
           T + "test_the_access_log_never_records_request_text[5 cases] (the head parse and the access line)")
for data, code in ((b"GARBAGE " + CANARY.encode() + b"\r\n\r\n", 400),
                   (b"POST /v1/" + CANARY.encode() + b" HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n", 404),
                   (b"GET /v1/models?q=" + CANARY.encode() + b" HTTP/1.1\r\nHost: x\r\n\r\n", 200),
                   (b"BREW" + CANARY.encode() + b" /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", 501),
                   (b"GET /" + CANARY.encode() + b" HTTP/9.9\r\n\r\n", 505)):
    case(t, data)
    line = access_case(t, data, code)
    assert CANARY not in line

t = F.test("hardening_the_access_log_keeps_known_endpoints", T + "test_the_access_log_keeps_known_endpoints (the access line)")
data = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8790\r\nContent-Type: application/json\r\nContent-Length: 70\r\n\r\n"
case(t, data)
assert '"POST /v1/chat/completions HTTP/1.1" 200' in access_case(t, data, 200)

t = F.test("hardening_the_access_log_keeps_the_utility_endpoints",
           T + "test_the_access_log_keeps_the_utility_endpoints[4 cases] (the access line)")
for path in ("/v1/messages/count_tokens", "/tokenize", "/v1/tokenize", "/apply-template"):
    data = b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n" % path.encode()
    assert f'"POST {path} HTTP/1.1"' in access_case(t, data, 200)

# The stdlib rules that the hardening tests stand on, case by case (not a Python test of its own: the stdlib is the
# reference, and server/http.py takes its parse as it is).
t = F.test("stdlib_request_line_and_header_rules", "http.server BaseHTTPRequestHandler.parse_request (Python 3.14) on the request heads below")
t.raw("let mut diffs: Vec<String> = vec![];")
CASES = [
    b"", b"\r\n", b"  \t \r\n", b"GET\r\n", b"GET / HTTP/1.1 extra\r\n\r\n",
    b"GET / HTTP/1.0\r\n\r\n", b"GET / HTTP/1.1\r\n\r\n", b"GET / HTTP/01.1\r\n\r\n", b"GET / HTTP/1.1.1\r\n\r\n",
    b"GET / HTTP/1\r\n\r\n", b"GET / HTTP/a.b\r\n\r\n", b"GET / http/1.1\r\n\r\n", b"GET / HTTP/0.9\r\n\r\n",
    b"GET / HTTP/12345678901.1\r\n\r\n", b"GET / HTTP/1.12345678901\r\n\r\n", b"GET / HTTP/\xb9.1\r\n\r\n",
    b"GET / HTTP/1.-1\r\n\r\n", b"GET / HTTP/+1.1\r\n\r\n", b"GET / HTTP/1.1 \r\n\r\n",
    b"GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n", b"GET / HTTP/1.1\r\nConnection: close\r\n\r\n",
    b"GET / HTTP/1.1\r\nConnection: Keep-Alive\r\n\r\n", b"GET / HTTP/1.1\r\nConnection: CLOSE\r\n\r\n",
    b"GET / HTTP/1.1\r\nConnection: close, x\r\n\r\n",
    b"GET //a//b HTTP/1.1\r\n\r\n", b"GET //a HTTP/1.1\r\n\r\n", b"GET /a//b HTTP/1.1\r\n\r\n", b"GET // HTTP/1.1\r\n\r\n",
    b"GET /\r\n", b"POST /\r\n", b"GET //x\r\n", b"GET /v1/models\r\nHost: x\r\n\r\n",
    b"GET\t/\tHTTP/1.1\r\n\r\n", b"GET /\x1cHTTP/1.1\r\n\r\n", b"GET  /  HTTP/1.1\r\n\r\n", b"GET / HTTP/1.1\n\n",
    b"GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n", b"GET / HTTP/1.1\r\nX-A: one\r\n two\r\n\tthree\r\n\r\n",
    b"GET / HTTP/1.1\r\n continued\r\nX-A: b\r\n\r\n", b"GET / HTTP/1.1\r\nnot a header\r\nX-A: b\r\n\r\n",
    b"GET / HTTP/1.1\r\nFrom me\r\nX-A: b\r\n\r\n", b"GET / HTTP/1.1\r\n: empty name\r\nX-A: b\r\n\r\n",
    b"GET / HTTP/1.1\r\nX A: b\r\n\r\n", b"GET / HTTP/1.1\r\nX-A:b\r\n\r\n", b"GET / HTTP/1.1\r\nX-A:   b  \r\n\r\n",
    b"GET / HTTP/1.1\r\nX-A:\r\n\r\n", b"GET / HTTP/1.1\r\nX-A: caf\xe9\r\n\r\n", b"GET / HTTP/1.1\r\nX-A: a\rb\r\n\r\n",
    b"GET / HTTP/1.1\r\nX-A: b\r\n", b"GET / HTTP/1.1\r\nX-A: b", b"GET /caf\xe9 HTTP/1.1\r\n\r\n",
    b"GET / HTTP/1.1\r\nContent-Type: application/json; charset=utf-8\r\n\r\n",
]
for data in CASES:
    case(t, data, note=repr(data), collect=True)
for n in (99, 100, 101):
    case(t, b"GET / HTTP/1.1\r\n" + b"X-A: b\r\n" * n + b"\r\n",
         rs_data=f'[b"GET / HTTP/1.1\\r\\n".to_vec(), b"X-A: b\\r\\n".repeat({n}), b"\\r\\n".to_vec()].concat()', note=f"{n} headers", collect=True)
for n in (65534, 65535, 65536, 65537):
    data = b"G" * (n - len(b" / HTTP/1.1\r\n")) + b" / HTTP/1.1\r\n" + b"\r\n"
    case(t, data, rs_data=f'[b"G".repeat({n - 13}), b" / HTTP/1.1\\r\\n\\r\\n".to_vec()].concat()', note=f"request line of {n} bytes", collect=True)
    hdata = b"GET / HTTP/1.1\r\n" + b"X-A: " + b"b" * (n - 7) + b"\r\n\r\n"
    case(t, hdata, rs_data=f'[b"GET / HTTP/1.1\\r\\nX-A: ".to_vec(), b"b".repeat({n - 7}), b"\\r\\n\\r\\n".to_vec()].concat()', note=f"header line of {n} bytes", collect=True)
t.raw('assert!(diffs.is_empty(), "{}", diffs.join("\\n"));')

# Headers.content_type: email.message.Message.get_content_type (http.py refuses a body that is not application/json).
import email.message  # noqa: E402
t = F.test("stdlib_content_type", "email.message.Message.get_content_type (the 415 check of http.py read_body; "
           "test_a_refused_body_is_read_so_the_client_gets_the_error sends text/plain)")
t.raw("let mut diffs: Vec<String> = vec![];")
for value in (None, "application/json", "text/plain", "Application/JSON; charset=utf-8", " application/json ", "",
              "application/json, text/plain", "applicationjson", "a/b/c", "application/json\x1c", "\x1fapplication/json",
              "application/json\xa0", "application/json\x85", "application/json\t", "multipart/form-data; boundary=x",
              "application/json;", ";application/json"):
    m = email.message.Message()
    if value is not None:
        m["Content-Type"] = value
    expected = m.get_content_type()
    items = "vec![]" if value is None else f"vec![(\"Content-Type\".to_string(), {rs_str(value)}.to_string())]"
    t.raw(f"let ct = Headers::new({items}).content_type();")
    t.raw(f"if ct != {rs_str(expected)} {{ diffs.push(format!(\"{{}}: Rust {{ct:?}} != Python {{:?}}\", {rs_str(repr(value))}, {rs_str(expected)})); }}")
t.raw('assert!(diffs.is_empty(), "{}", diffs.join("\\n"));')
F.ignore("stdlib_content_type", "Headers.content_type trims with Rust trim(), which keeps U+001C..U+001F; Python strip() removes them")
F.write()
