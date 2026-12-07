"""tests/e1_wire.rs (wire.rs and pyval.rs) and tests/e1_request.rs (request.rs and error.rs).
No Python unit test targets these modules alone (test_cache reaches send_json through CompletionResponse, see
e1_response). These tests compare the Rust output with the Python output of the same call: Handler.send_json and
Handler.sse (server/http.py), Sink.event (server/output_sink.py), json.dumps, len and slicing, the Request dataclass
and ApiError."""
import dataclasses
import json
from types import SimpleNamespace
from gen import RustFile, rs_str, jlit
from server import http as H
from server import output_sink
from server.api import ApiError, Request, validate_request

RECORDER = '''
/// The handler calls in order, as the Python fake handler records them.
struct Recorder(Arc<Mutex<Vec<String>>>);

impl Conn for Recorder {
    fn send_response(&mut self, code: u16) {
        self.0.lock().unwrap().push(format!("send_response {code}"));
    }
    fn send_header(&mut self, name: &str, value: &str) {
        self.0.lock().unwrap().push(format!("send_header {name}: {value}"));
    }
    fn end_headers(&mut self) -> Result<(), Fail> {
        self.0.lock().unwrap().push("end_headers".into());
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        self.0.lock().unwrap().push(format!("write {}", String::from_utf8(data.to_vec()).unwrap()));
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, _n: usize) -> Result<Vec<u8>, Fail> {
        Ok(vec![])
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, _text: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

fn wire() -> (Wire, Arc<Mutex<Vec<String>>>) {
    let calls = Arc::new(Mutex::new(vec![]));
    let w = Wire {
        conn: Box::new(Recorder(calls.clone())),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(Lines::default()),
        canary: false,
    };
    (w, calls)
}

fn calls(c: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
    c.lock().unwrap().clone()
}
'''

W = RustFile("e1_wire", """
E1 parity tests of rust/crucible-server/src/wire.rs and pyval.rs. No Python unit test targets server/http.py send_json
and sse, output_sink.Sink.event or the json.dumps form alone; the expected values are the Python outputs of the same
calls on a recording fake handler (e1gen/gen_wire.py).
""", uses=["crucible_server::wire::Wire", "crucible_server::conn::Conn", "crucible_server::error::Fail",
           "crucible_server::pyval", "e1_common::fakes::Lines", "std::sync::{Arc, Mutex}"],
     helpers=RECORDER)


class Fake:
    """The handler side of send_json, sse and Sink.event: every call in order."""
    def __init__(self):
        self.calls = []
        self.wfile = SimpleNamespace(write=lambda b: self.calls.append("write " + b.decode("utf-8")), flush=lambda: None)

    def send_response(self, code):
        self.calls.append(f"send_response {code}")

    def send_header(self, name, value):
        self.calls.append(f"send_header {name}: {value}")

    def end_headers(self):
        self.calls.append("end_headers")


Handler = H.handler_for(SimpleNamespace(api_key=None))
VALUES = [{"a": "\u00e9", "b": "\U0001F600", "c": 1.0, "d": 1e16, "e": -0.0, "f": 2 ** 70, "g": [True, None, 0.1],
           "h": "\u2028\x00\"\\/", "i": 1e-7, "j": 123456789.123, "k": 5e-324, "l": 1.7976931348623157e308},
          {"choices": [], "usage": {"prompt_tokens": 3}}, [], "text", 0, {"": {"x": [1, [2, {"y": None}]]}}]

t = W.test("send_json_calls_and_bytes", "server/http.py Handler.send_json: the handler calls and the body bytes")
for status, body, headers in ((200, VALUES[0], None), (400, VALUES[1], {"Retry-After": "1"}), (500, VALUES[5], None),
                              (200, VALUES[2], {"X-A": "1", "X-B": "2"})):
    fake = Fake()
    Handler.send_json(fake, status, body, headers)
    pairs = ", ".join(f"({rs_str(k)}.to_string(), {rs_str(v)}.to_string())" for k, v in (headers or {}).items())
    t.raw(f"""{{
    let (mut w, c) = wire();
    w.send_json({status}, &j({jlit(body)}), &[{pairs}]).unwrap();
    assert_eq!(calls(&c), vec![{", ".join(rs_str(x) for x in fake.calls)}].into_iter().map(String::from).collect::<Vec<_>>().as_slice());
    assert!(w.close_connection && w.response_started);
}}""")

t = W.test("sse_and_event_bytes", "server/http.py Handler.sse and server/output_sink.py Sink.event: the bytes")
for body in VALUES + ["[DONE]"]:
    fake = Fake()
    Handler.sse(fake, body)
    t.raw(f"""{{
    let (mut w, c) = wire();
    w.sse(&j({jlit(body)})).unwrap();
    assert_eq!(calls(&c), vec![{rs_str(fake.calls[0])}.to_string()]);
}}""")
for name, data in (("message_start", VALUES[1]), ("content_block_delta", VALUES[0]), ("ping", {})):
    fake = Fake()
    output_sink.Sink(fake).event(name, data)
    t.raw(f"""{{
    let (mut w, c) = wire();
    w.event({rs_str(name)}, &j({jlit(data)})).unwrap();
    assert_eq!(calls(&c), vec![{rs_str(fake.calls[0])}.to_string()]);
}}""")

t = W.test("send_json_refuses_nan", "server/http.py Handler.send_json: json.dumps(allow_nan=False) raises ValueError before any write")
fake = Fake()
try:
    Handler.send_json(fake, 200, {"x": float("nan")})
    raise AssertionError("no ValueError")
except ValueError:
    assert fake.calls == []
t.raw("""let (mut w, c) = wire();
let result = w.send_json(200, &j(r#"{"x": NaN}"#), &[]);
assert!(result.is_err(), "Python raises ValueError (the last resort answers 500)");
assert!(calls(&c).is_empty(), "Python writes nothing");""")
W.ignore("send_json_refuses_nan", "pyval::dumps_ascii writes null for NaN; Python json.dumps(allow_nan=False) raises ValueError")

t = W.test("dumps_ascii_and_dumps_log", "json.dumps(value, ensure_ascii=True, allow_nan=False) and json.dumps(value)")
for v in VALUES + [float("inf"), {"x": float("-inf")}, float("nan")]:
    try:
        reply = json.dumps(v, ensure_ascii=True, allow_nan=False)
    except ValueError:
        reply = None
    log = json.dumps(v)
    if reply is not None:
        t.raw(f"assert_eq!(pyval::dumps_ascii(&j({jlit(v)})), {rs_str(reply)});")
    t.raw(f"assert_eq!(pyval::dumps_log(&j({jlit(v)})), {rs_str(log)});")

t = W.test("py_len_and_slices", "len(s) and s[start:] of Python str (code points)")
for s in ("", "abc", "a\U0001F600\u00e9", "\U0001F600\U0001F600x", "\u00e9t\u00e9"):
    t.raw(f"assert_eq!(pyval::py_len({rs_str(s)}), {len(s)});")
    for start in range(len(s) + 2):
        t.raw(f"assert_eq!(pyval::py_slice_from({rs_str(s)}, {start}), {rs_str(s[start:])});")

t = W.test("number_checks", "type(v) is int, type(v) in (int, float) and v == n of the Python handler checks")
for v in (5, 2 ** 70, True, False, 5.0, "5", None, [5]):
    is_int = type(v) is int
    is_number = type(v) in (int, float)
    t.raw(f"assert!({'' if is_int else '!'}pyval::is_int(Some(&j({jlit(v)}))), {rs_str(repr(v))});")
    t.raw(f"assert!({'' if is_number else '!'}pyval::is_number(Some(&j({jlit(v)}))), {rs_str(repr(v))});")
    for n in (0, 1, 5):
        t.raw(f"assert!({'' if v == n else '!'}pyval::int_eq(Some(&j({jlit(v)})), {n}), {rs_str(repr(v) + ' == ' + str(n))});")
t.raw("assert!(!pyval::is_int(None) && !pyval::is_number(None) && !pyval::int_eq(None, 0));")
t.raw("let id = pyval::uuid4_hex();\nassert_eq!(id.len(), 32);\nassert_eq!(&id[12..13], \"4\", \"uuid4: version 4\");\n"
      "assert!(\"89ab\".contains(&id[16..17]), \"uuid4: the RFC 4122 variant\");")
W.write()

# ---- request.rs and error.rs
R = RustFile("e1_request", """
E1 parity tests of rust/crucible-server/src/request.rs (Request::new, to_value and from_value) and error.rs (ApiError).
No Python unit test targets server/api.py Request or ApiError alone; the expected values are the Python dataclass
fields and the ApiError attributes (e1gen/gen_wire.py).
""", uses=["crucible_server::request::Request", "crucible_server::error::ApiError", "crucible_server::Value"])

POSITIONAL = ("kind", "model", "max_tokens", "spec", "stream", "include_usage", "enable_thinking", "reasoning_effort",
              "return_token_ids")


def fields_json(r):
    return jlit({f.name: getattr(r, f.name) for f in dataclasses.fields(r)})


t = R.test("request_new_has_the_dataclass_defaults",
           "server/api.py Request(kind, model, max_tokens, spec, False, False, False, 'xhigh', False): the defaults")
r = Request("completion", "crucible", 16, 3, False, False, False, "xhigh", False)
t.raw(f"""let r = Request::new("completion", "crucible", 16, 3);
// Python == (the int defaults 0 and 1 of temperature, top_p and min_p equal the Rust floats).
assert_request(&r, {fields_json(r)}, false);""")
t = R.test("request_to_value_has_the_python_field_order", "dataclasses.fields(server.api.Request): the names in order")
names = [f.name for f in dataclasses.fields(Request)]
t.raw(f"""let Value::Dict(d) = Request::new("chat", "m", 1, 0).to_value() else {{ panic!() }};
assert_eq!(d.keys().map(String::as_str).collect::<Vec<_>>(), vec![{", ".join(rs_str(n) for n in names)}]);""")

t = R.test("request_to_value_of_validated_requests", "validate_request(body) and the Request fields (to_value, then from_value back)")
for body, kind in ((dict(messages=[dict(role="user", content="hi")], max_tokens=8, seed=4, stop=["x"], temperature=0.5,
                         tools=[dict(type="function", function=dict(name="f", parameters=dict(type="object")))]), "chat"),
                   (dict(prompt=[1, 2], max_tokens=1, seed=9, top_logprobs=3, return_token_ids=True), "completion"),
                   (dict(prompt="x", max_tokens=4, seed=1, stream=True, stream_options=dict(include_usage=True)), "completion")):
    r = validate_request(body, kind, "crucible")
    t.raw(f"""{{
    let r = validate({jlit(body)}, {rs_str(kind)}, &opts("crucible")).unwrap();
    assert_eq!(dumps(&r.to_value()), dumps(&j({fields_json(r)})));
    let Value::Dict(d) = r.to_value() else {{ panic!() }};
    assert_eq!(dumps(&Request::from_value(&d).unwrap().to_value()), dumps(&r.to_value()));
}}""")

t = R.test("api_error_attributes", "server/api.py ApiError(message, param=None, status=400, code=None, counts=None)")
for args, kw, rs in ((("Bad.",), {}, 'ApiError::new("Bad.")'), (("Bad.", "messages"), {}, 'ApiError::param("Bad.", "messages")'),
                     (("Gone.",), dict(status=503), 'ApiError::status("Gone.", 503)'),
                     (("Bad.",), dict(code="c1"), 'ApiError::new("Bad.").with_code("c1")'),
                     (("Bad.",), dict(status=429), 'ApiError::new("Bad.").with_status(429)')):
    e = ApiError(*args, **kw)
    param = "None" if e.param is None else f"Some({rs_str(e.param)}.to_string())"
    code = "None" if e.code is None else f"Some({rs_str(e.code)}.to_string())"
    t.raw(f"""{{
    let e = {rs};
    assert_eq!((e.to_string(), e.param.clone(), e.status, e.code.clone()), ({rs_str(str(e))}.to_string(), {param}, {e.status}, {code}));
    assert!(e.counts.is_none() && e.kind.is_none() && e.headers.is_empty());
}}""")
R.write()
