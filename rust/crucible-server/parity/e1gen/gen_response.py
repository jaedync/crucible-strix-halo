"""tests/e1_response.rs: the Python unit tests of server/response.py (scoring_field and CompletionResponse)."""
import json
from types import SimpleNamespace
from gen import RustFile, rs_str, jlit, ApiError
from server.api import validate_request
from server.response import CompletionResponse, scoring_field

F = RustFile("e1_response", """
E1 mirror tests of server/response.py (rust/crucible-server/src/response.rs).
The expected values are the Python outputs of the same calls (e1gen/gen_response.py). The Python handler is a
SimpleNamespace; here a recording Conn under a Wire takes its place, and the test reads the JSON body that it wrote.
""", uses=["crucible_server::response::{scoring_field, CompletionResponse}", "crucible_server::service::ServiceOptions",
           "crucible_server::wire::Wire", "crucible_server::conn::Conn", "crucible_server::error::{ApiError, Fail}",
           "crucible_server::{Dict, Value}", "crucible_chat::tools::output::Flavor", "e1_common::fakes::*",
           "std::sync::{Arc, Mutex}"], helpers='''
/// The handler's output: the bytes that the response wrote.
struct Recorder(Arc<Mutex<Vec<u8>>>);

impl Conn for Recorder {
    fn send_response(&mut self, code: u16) {
        self.0.lock().unwrap().extend(format!("STATUS {code}\\n").as_bytes());
    }
    fn send_header(&mut self, _name: &str, _value: &str) {}
    fn end_headers(&mut self) -> Result<(), Fail> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        self.0.lock().unwrap().extend(data);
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

fn wire() -> (Wire, Arc<Mutex<Vec<u8>>>) {
    let out = Arc::new(Mutex::new(vec![]));
    let w = Wire {
        conn: Box::new(Recorder(out.clone())),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(Lines::default()),
        canary: false,
    };
    (w, out)
}

/// The JSON body of a send_json reply (the bytes after the status line).
fn sent_body(out: &Arc<Mutex<Vec<u8>>>) -> Dict {
    let bytes = out.lock().unwrap().clone();
    let text = String::from_utf8(bytes).unwrap();
    let (status, body) = text.split_once('\\n').unwrap();
    assert_eq!(status, "STATUS 200");
    d(body)
}

fn api(f: Fail) -> ApiError {
    match f {
        Fail::Api(e) => e,
        other => panic!("not an ApiError: {other:?}"),
    }
}

fn request_with(top_logprobs: i64) -> crucible_server::request::Request {
    let mut r = validate(r#"{"prompt": [1], "max_tokens": 1}"#, "completion", &opts("crucible")).unwrap();
    r.top_logprobs = top_logprobs;
    r
}

fn named(model: &str) -> ServiceOptions {
    ServiceOptions { model: model.into(), ..ServiceOptions::default() }
}
''')

# ---- server/tests/test_logprobs.py::test_response_field
t = F.test("logprobs_response_field", "server/tests/test_logprobs.py::LogprobsTest::test_response_field (and more top_logprobs counts)")
for top, token, engine in ((2, 7, [[7, -0.25], [9, -2.5]]), (1, 7, [[7, -0.25], [9, -2.5]]), (0, 9, [[7, -0.25], [9, -2.5]]),
                           (5, 3, [[7, -0.25], [9, -2]]), (2, 7, [[7, -1.0]] * 20)):
    field = scoring_field(SimpleNamespace(top_logprobs=top), token, engine)
    t.raw(f"assert_eq!(dumps(&scoring_field(&request_with({top}), {token}, &j({jlit(engine)})).unwrap()), {rs_str(json.dumps(field))});")
bad_rs = ["Value::Null", "j(\"[]\")", "j(\"[[7]]\")", "Value::List(vec![Value::List(vec![Value::Int(7), Value::Float(f64::NAN)])])",
          "j(r#\"[[\"a\", -1.0]]\"#)", f"j({jlit([[7, -1.0]] * 21)})", "j(\"[[true, -1.0]]\")", "j(\"[[7, true]]\")",
          "j(\"[[7, -1.0, 2]]\")", "j(\"[7]\")", "j(\"[[7.0, -1.0]]\")",
          "Value::List(vec![Value::List(vec![Value::Int(7), Value::Float(f64::INFINITY)])])"]
bad_py = [None, [], [[7]], [[7, float("nan")]], [["a", -1.0]], [[7, -1.0]] * 21, [[True, -1.0]], [[7, True]], [[7, -1.0, 2]],
          [7], [[7.0, -1.0]], [[7, float("inf")]]]
for rs, py in zip(bad_rs, bad_py):
    try:
        scoring_field(SimpleNamespace(top_logprobs=2), 7, py)
        raise AssertionError(py)
    except ApiError as e:
        t.raw(f"{{ let e = api(scoring_field(&request_with(2), 7, &{rs}).unwrap_err()); "
              f"assert_eq!((e.message.as_str(), e.status), ({rs_str(str(e))}, {e.status})); }}")

# ---- server/tests/test_cache.py::test_cached_usage_and_invalid_counts
t = F.test("cache_cached_usage_and_invalid_counts", "server/tests/test_cache.py::CacheTest::test_cached_usage_and_invalid_counts (the whole body but id, created and seed)")
request = validate_request(dict(prompt=[1, 2, 3], max_tokens=1), "completion", "crucible")
tokenizer = SimpleNamespace(stream=lambda: None, step=lambda stream, token: "x", decode=lambda ids: "x")
service = SimpleNamespace(tokenizer=tokenizer, model="crucible")
t.raw("""let mut tok = FakeTokenizer::new(vec![]);
tok.text = "x".into();
let (s, _) = service(FakeBackend::new(Value::Null), tok, named("crucible"));
let r = validate(r#"{"prompt": [1, 2, 3], "max_tokens": 1}"#, "completion", &opts("crucible")).unwrap();""")
for count in (0, 2, 3, None, -1, 4, True, "2", 2.0):
    sent = []
    handler = SimpleNamespace(send_json=lambda status, body: sent.append(body))
    response = CompletionResponse(handler, service, request, [1, 2, 3])
    response.token(4)
    event = dict(finish_reason="length") | ({} if count is None else dict(cached_tokens=count))
    try:
        response.finish(event)
        body = dict(sent[-1])
        assert body.pop("id").startswith("cmpl-")
        del body["created"], body["seed"]
        exp = f"Ok({rs_str(json.dumps(body))})"
    except ApiError as e:
        exp = f"Err(({rs_str(str(e))}, {e.status}))"
    t.raw(f"""{{
    let (mut w, out) = wire();
    let mut resp = CompletionResponse::new(&s, &r, &[1, 2, 3], None).unwrap();
    resp.token(&mut w, &s, 4, Value::Null).unwrap();
    let got = resp.finish(&mut w, &s, &d({jlit(event)})).map(|()| {{
        let mut body = sent_body(&out);
        assert!(body.shift_remove("id").unwrap().as_str().unwrap().starts_with("cmpl-"));
        body.shift_remove("created");
        body.shift_remove("seed");
        dumps(&Value::Dict(body))
    }});
    let want: Result<&str, (&str, u16)> = {exp};
    assert_eq!(got.map_err(|f| {{ let e = api(f); (e.message, e.status) }}), want.map(String::from).map_err(|(m, s)| (m.to_string(), s)));
}}""")

# ---- server/tests/test_structured.py::test_stop_strings_skip_constrained_answers
t = F.test("structured_stop_strings_skip_constrained_answers",
           "server/tests/test_structured.py::StopStringTests::test_stop_strings_skip_constrained_answers "
           "(the constraint is set by hand: the Rust validation refuses response_format, see e1_api)")
def chat(**fields):
    return validate_request(dict(messages=[dict(role="user", content="Hi")], max_tokens=8) | fields, "chat", "crucible")
svc = type("S", (), dict(model="crucible", tokenizer=type("T", (), dict(stream=lambda self: None))()))()
plain = CompletionResponse(None, svc, chat(stop=["}"]), [1])
constrained_request = chat(stop=["}"], response_format=dict(type="json_object"))
constrained = CompletionResponse(None, svc, constrained_request, [1])
outs = [plain.stop_filter.feed("a}b"), constrained.stop_filter.feed("a}b")]
t.raw(f"""let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), named("crucible"));
let body = r#"{{"messages": [{{"role": "user", "content": "Hi"}}], "max_tokens": 8, "stop": ["}}"]}}"#;
let r = validate(body, "chat", &opts("crucible")).unwrap();
let mut plain = CompletionResponse::new(&s, &r, &[1], None).unwrap();
assert_eq!(plain.stop_filter.feed("a}}b"), {rs_str(outs[0])});
let mut c = r.clone();
c.constraint = Some(j({jlit(constrained_request.constraint)}));
let mut constrained = CompletionResponse::new(&s, &c, &[1], None).unwrap();
assert_eq!(constrained.stop_filter.feed("a}}b"), {rs_str(outs[1])});""")

# ---- server/tests/test_qwen4_format.py::test_response_wiring_selects_qwen4_tool_output
import importlib  # noqa: E402
TOOLS = importlib.import_module("server.tests.test_qwen4_format").TOOLS
t = F.test("qwen4_response_wiring_selects_qwen4_tool_output",
           "server/tests/test_qwen4_format.py::...::test_response_wiring_selects_qwen4_tool_output (and a plain tokenizer)")
body = {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
t.raw(f"""let r = validate({jlit(body)}, "chat", &opts("m")).unwrap();
for (flags, flavor) in [(vec!["qwen4"], Flavor::Qwen4), (vec![], Flavor::Checkpoint)] {{
    let mut tok = FakeTokenizer::new(vec![]);
    tok.flags = flags;
    let (s, _) = service(FakeBackend::new(Value::Null), tok, named("m"));
    let resp = CompletionResponse::new(&s, &r, &[1, 2], None).unwrap();
    assert!(resp.tools.is_some());
    assert_eq!(resp.flavor, flavor);
}}""")
F.write()
