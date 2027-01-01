//! E1 parity tests of rust/crucible-server/src/wire.rs and pyval.rs. No Python unit test targets server/http.py send_json
//! and sse, output_sink.Sink.event or the json.dumps form alone; the expected values are the Python outputs of the same
//! calls on a recording fake handler (e1gen/gen_wire.py).
mod e1_common;
use crucible_server::conn::Conn;
use crucible_server::error::Fail;
use crucible_server::pyval;
use crucible_server::wire::Wire;
use e1_common::fakes::Lines;
#[allow(unused_imports)]
use e1_common::*;
use proptest::prelude::*;
use std::sync::{Arc, Mutex};

proptest! {
    #[test]
    fn json_content_length_counts_encoded_bytes(text in ".{0,48}") {
        let (mut w, recorded) = wire();
        let body = crucible_chat::Value::Str(text);
        w.send_json(200, &body, &[]).unwrap();
        let lines = calls(&recorded);
        let payload = lines.last().unwrap().strip_prefix("write ").unwrap();
        let length = format!("send_header Content-Length: {}", payload.len());
        prop_assert!(lines.contains(&length));
        let parsed = crucible_chat::pyjson::loads(payload).unwrap();
        prop_assert_eq!(parsed.as_str(), body.as_str());
        prop_assert!(w.close_connection && w.response_started);
    }

    #[test]
    fn event_payloads_remain_one_sse_record(text in ".{0,48}", name in "[a-z_]{1,16}") {
        let (mut w, recorded) = wire();
        let data = crucible_chat::Value::Str(format!("{text}\r\n\n{text}"));
        w.event(&name, &data).unwrap();
        let lines = calls(&recorded);
        prop_assert_eq!(lines.len(), 1);
        let prefix = format!("write event: {name}\ndata: ");
        let payload = lines[0].strip_prefix(&prefix).unwrap().strip_suffix("\n\n").unwrap();
        prop_assert!(!payload.contains(['\r', '\n']));
        let parsed = crucible_chat::pyjson::loads(payload).unwrap();
        prop_assert_eq!(parsed.as_str(), data.as_str());
    }
}

/// The listener closes or keeps a connection after its reply by `Wire::close_connection`. A second flag in the socket can
/// differ from it: nothing reads that flag, and a reader of the code takes it for the one that decides.
#[test]
fn the_wire_holds_the_only_close_flag() {
    assert!(!include_str!("../src/conn.rs").contains("close_connection"));
}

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

/// server/http.py Handler.send_json: the handler calls and the body bytes
#[test]
fn send_json_calls_and_bytes() {
    {
        let (mut w, c) = wire();
        w.send_json(200, &j(r#"{"a": "\u00e9", "b": "\ud83d\ude00", "c": 1.0, "d": 1e+16, "e": -0.0, "f": 1180591620717411303424, "g": [true, null, 0.1], "h": "\u2028\u0000\"\\/", "i": 1e-07, "j": 123456789.123, "k": 5e-324, "l": 1.7976931348623157e+308}"#), &[]).unwrap();
        assert_eq!(calls(&c), vec!["send_response 200", "send_header Content-Type: application/json", "send_header Content-Length: 223", "send_header Connection: close", "end_headers", "write {\"a\": \"\\u00e9\", \"b\": \"\\ud83d\\ude00\", \"c\": 1.0, \"d\": 1e+16, \"e\": -0.0, \"f\": 1180591620717411303424, \"g\": [true, null, 0.1], \"h\": \"\\u2028\\u0000\\\"\\\\/\", \"i\": 1e-07, \"j\": 123456789.123, \"k\": 5e-324, \"l\": 1.7976931348623157e+308}"].into_iter().map(String::from).collect::<Vec<_>>().as_slice());
        assert!(w.close_connection && w.response_started);
    }
    {
        let (mut w, c) = wire();
        w.send_json(
            400,
            &j(r#"{"choices": [], "usage": {"prompt_tokens": 3}}"#),
            &[("Retry-After".to_string(), "1".to_string())],
        )
        .unwrap();
        assert_eq!(
            calls(&c),
            vec![
                "send_response 400",
                "send_header Content-Type: application/json",
                "send_header Retry-After: 1",
                "send_header Content-Length: 46",
                "send_header Connection: close",
                "end_headers",
                "write {\"choices\": [], \"usage\": {\"prompt_tokens\": 3}}"
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
            .as_slice()
        );
        assert!(w.close_connection && w.response_started);
    }
    {
        let (mut w, c) = wire();
        w.send_json(500, &j(r#"{"": {"x": [1, [2, {"y": null}]]}}"#), &[]).unwrap();
        assert_eq!(
            calls(&c),
            vec![
                "send_response 500",
                "send_header Content-Type: application/json",
                "send_header Content-Length: 34",
                "send_header Connection: close",
                "end_headers",
                "write {\"\": {\"x\": [1, [2, {\"y\": null}]]}}"
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
            .as_slice()
        );
        assert!(w.close_connection && w.response_started);
    }
    {
        let (mut w, c) = wire();
        w.send_json(200, &j(r#"[]"#), &[("X-A".to_string(), "1".to_string()), ("X-B".to_string(), "2".to_string())])
            .unwrap();
        assert_eq!(
            calls(&c),
            vec![
                "send_response 200",
                "send_header Content-Type: application/json",
                "send_header X-A: 1",
                "send_header X-B: 2",
                "send_header Content-Length: 2",
                "send_header Connection: close",
                "end_headers",
                "write []"
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
            .as_slice()
        );
        assert!(w.close_connection && w.response_started);
    }
}

/// server/http.py Handler.sse and server/output_sink.py Sink.event: the bytes
#[test]
fn sse_and_event_bytes() {
    {
        let (mut w, c) = wire();
        w.sse(&j(r#"{"a": "\u00e9", "b": "\ud83d\ude00", "c": 1.0, "d": 1e+16, "e": -0.0, "f": 1180591620717411303424, "g": [true, null, 0.1], "h": "\u2028\u0000\"\\/", "i": 1e-07, "j": 123456789.123, "k": 5e-324, "l": 1.7976931348623157e+308}"#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: {\"a\": \"\\u00e9\", \"b\": \"\\ud83d\\ude00\", \"c\": 1.0, \"d\": 1e+16, \"e\": -0.0, \"f\": 1180591620717411303424, \"g\": [true, null, 0.1], \"h\": \"\\u2028\\u0000\\\"\\\\/\", \"i\": 1e-07, \"j\": 123456789.123, \"k\": 5e-324, \"l\": 1.7976931348623157e+308}\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.sse(&j(r#"{"choices": [], "usage": {"prompt_tokens": 3}}"#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: {\"choices\": [], \"usage\": {\"prompt_tokens\": 3}}\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.sse(&j(r#"[]"#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: []\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.sse(&j(r#""text""#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: text\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.sse(&j(r#"0"#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: 0\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.sse(&j(r#"{"": {"x": [1, [2, {"y": null}]]}}"#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: {\"\": {\"x\": [1, [2, {\"y\": null}]]}}\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.sse(&j(r#""[DONE]""#)).unwrap();
        assert_eq!(calls(&c), vec!["write data: [DONE]\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.event("message_start", &j(r#"{"choices": [], "usage": {"prompt_tokens": 3}}"#)).unwrap();
        assert_eq!(
            calls(&c),
            vec!["write event: message_start\ndata: {\"choices\": [], \"usage\": {\"prompt_tokens\": 3}}\n\n"
                .to_string()]
        );
    }
    {
        let (mut w, c) = wire();
        w.event("content_block_delta", &j(r#"{"a": "\u00e9", "b": "\ud83d\ude00", "c": 1.0, "d": 1e+16, "e": -0.0, "f": 1180591620717411303424, "g": [true, null, 0.1], "h": "\u2028\u0000\"\\/", "i": 1e-07, "j": 123456789.123, "k": 5e-324, "l": 1.7976931348623157e+308}"#)).unwrap();
        assert_eq!(calls(&c), vec!["write event: content_block_delta\ndata: {\"a\": \"\\u00e9\", \"b\": \"\\ud83d\\ude00\", \"c\": 1.0, \"d\": 1e+16, \"e\": -0.0, \"f\": 1180591620717411303424, \"g\": [true, null, 0.1], \"h\": \"\\u2028\\u0000\\\"\\\\/\", \"i\": 1e-07, \"j\": 123456789.123, \"k\": 5e-324, \"l\": 1.7976931348623157e+308}\n\n".to_string()]);
    }
    {
        let (mut w, c) = wire();
        w.event("ping", &j(r#"{}"#)).unwrap();
        assert_eq!(calls(&c), vec!["write event: ping\ndata: {}\n\n".to_string()]);
    }
}

/// server/http.py Handler.send_json: json.dumps(allow_nan=False) raises ValueError before any write
#[test]
fn send_json_refuses_nan() {
    let (mut w, c) = wire();
    let result = w.send_json(200, &j(r#"{"x": NaN}"#), &[]);
    assert!(result.is_err(), "Python raises ValueError (the last resort answers 500)");
    assert!(calls(&c).is_empty(), "Python writes nothing");
}

/// json.dumps(value, ensure_ascii=True, allow_nan=False) and json.dumps(value)
#[test]
fn dumps_ascii_and_dumps_log() {
    assert_eq!(pyval::dumps_ascii(&j(r#"{"a": "\u00e9", "b": "\ud83d\ude00", "c": 1.0, "d": 1e+16, "e": -0.0, "f": 1180591620717411303424, "g": [true, null, 0.1], "h": "\u2028\u0000\"\\/", "i": 1e-07, "j": 123456789.123, "k": 5e-324, "l": 1.7976931348623157e+308}"#)), "{\"a\": \"\\u00e9\", \"b\": \"\\ud83d\\ude00\", \"c\": 1.0, \"d\": 1e+16, \"e\": -0.0, \"f\": 1180591620717411303424, \"g\": [true, null, 0.1], \"h\": \"\\u2028\\u0000\\\"\\\\/\", \"i\": 1e-07, \"j\": 123456789.123, \"k\": 5e-324, \"l\": 1.7976931348623157e+308}");
    assert_eq!(pyval::dumps_log(&j(r#"{"a": "\u00e9", "b": "\ud83d\ude00", "c": 1.0, "d": 1e+16, "e": -0.0, "f": 1180591620717411303424, "g": [true, null, 0.1], "h": "\u2028\u0000\"\\/", "i": 1e-07, "j": 123456789.123, "k": 5e-324, "l": 1.7976931348623157e+308}"#)), "{\"a\": \"\\u00e9\", \"b\": \"\\ud83d\\ude00\", \"c\": 1.0, \"d\": 1e+16, \"e\": -0.0, \"f\": 1180591620717411303424, \"g\": [true, null, 0.1], \"h\": \"\\u2028\\u0000\\\"\\\\/\", \"i\": 1e-07, \"j\": 123456789.123, \"k\": 5e-324, \"l\": 1.7976931348623157e+308}");
    assert_eq!(
        pyval::dumps_ascii(&j(r#"{"choices": [], "usage": {"prompt_tokens": 3}}"#)),
        "{\"choices\": [], \"usage\": {\"prompt_tokens\": 3}}"
    );
    assert_eq!(
        pyval::dumps_log(&j(r#"{"choices": [], "usage": {"prompt_tokens": 3}}"#)),
        "{\"choices\": [], \"usage\": {\"prompt_tokens\": 3}}"
    );
    assert_eq!(pyval::dumps_ascii(&j(r#"[]"#)), "[]");
    assert_eq!(pyval::dumps_log(&j(r#"[]"#)), "[]");
    assert_eq!(pyval::dumps_ascii(&j(r#""text""#)), "\"text\"");
    assert_eq!(pyval::dumps_log(&j(r#""text""#)), "\"text\"");
    assert_eq!(pyval::dumps_ascii(&j(r#"0"#)), "0");
    assert_eq!(pyval::dumps_log(&j(r#"0"#)), "0");
    assert_eq!(
        pyval::dumps_ascii(&j(r#"{"": {"x": [1, [2, {"y": null}]]}}"#)),
        "{\"\": {\"x\": [1, [2, {\"y\": null}]]}}"
    );
    assert_eq!(
        pyval::dumps_log(&j(r#"{"": {"x": [1, [2, {"y": null}]]}}"#)),
        "{\"\": {\"x\": [1, [2, {\"y\": null}]]}}"
    );
    assert_eq!(pyval::dumps_log(&j(r#"Infinity"#)), "Infinity");
    assert_eq!(pyval::dumps_log(&j(r#"{"x": -Infinity}"#)), "{\"x\": -Infinity}");
    assert_eq!(pyval::dumps_log(&j(r#"NaN"#)), "NaN");
}

/// len(s) and s[start:] of Python str (code points)
#[test]
fn py_len_and_slices() {
    assert_eq!(pyval::py_len(""), 0);
    assert_eq!(pyval::py_slice_from("", 0), "");
    assert_eq!(pyval::py_slice_from("", 1), "");
    assert_eq!(pyval::py_len("abc"), 3);
    assert_eq!(pyval::py_slice_from("abc", 0), "abc");
    assert_eq!(pyval::py_slice_from("abc", 1), "bc");
    assert_eq!(pyval::py_slice_from("abc", 2), "c");
    assert_eq!(pyval::py_slice_from("abc", 3), "");
    assert_eq!(pyval::py_slice_from("abc", 4), "");
    assert_eq!(pyval::py_len("a😀é"), 3);
    assert_eq!(pyval::py_slice_from("a😀é", 0), "a😀é");
    assert_eq!(pyval::py_slice_from("a😀é", 1), "😀é");
    assert_eq!(pyval::py_slice_from("a😀é", 2), "é");
    assert_eq!(pyval::py_slice_from("a😀é", 3), "");
    assert_eq!(pyval::py_slice_from("a😀é", 4), "");
    assert_eq!(pyval::py_len("😀😀x"), 3);
    assert_eq!(pyval::py_slice_from("😀😀x", 0), "😀😀x");
    assert_eq!(pyval::py_slice_from("😀😀x", 1), "😀x");
    assert_eq!(pyval::py_slice_from("😀😀x", 2), "x");
    assert_eq!(pyval::py_slice_from("😀😀x", 3), "");
    assert_eq!(pyval::py_slice_from("😀😀x", 4), "");
    assert_eq!(pyval::py_len("été"), 3);
    assert_eq!(pyval::py_slice_from("été", 0), "été");
    assert_eq!(pyval::py_slice_from("été", 1), "té");
    assert_eq!(pyval::py_slice_from("été", 2), "é");
    assert_eq!(pyval::py_slice_from("été", 3), "");
    assert_eq!(pyval::py_slice_from("été", 4), "");
}

/// type(v) is int, type(v) in (int, float) and v == n of the Python handler checks
#[test]
fn number_checks() {
    assert!(pyval::is_int(Some(&j(r#"5"#))), "5");
    assert!(pyval::is_number(Some(&j(r#"5"#))), "5");
    assert!(!pyval::int_eq(Some(&j(r#"5"#)), 0), "5 == 0");
    assert!(!pyval::int_eq(Some(&j(r#"5"#)), 1), "5 == 1");
    assert!(pyval::int_eq(Some(&j(r#"5"#)), 5), "5 == 5");
    assert!(pyval::is_int(Some(&j(r#"1180591620717411303424"#))), "1180591620717411303424");
    assert!(pyval::is_number(Some(&j(r#"1180591620717411303424"#))), "1180591620717411303424");
    assert!(!pyval::int_eq(Some(&j(r#"1180591620717411303424"#)), 0), "1180591620717411303424 == 0");
    assert!(!pyval::int_eq(Some(&j(r#"1180591620717411303424"#)), 1), "1180591620717411303424 == 1");
    assert!(!pyval::int_eq(Some(&j(r#"1180591620717411303424"#)), 5), "1180591620717411303424 == 5");
    assert!(!pyval::is_int(Some(&j(r#"true"#))), "True");
    assert!(!pyval::is_number(Some(&j(r#"true"#))), "True");
    assert!(!pyval::int_eq(Some(&j(r#"true"#)), 0), "True == 0");
    assert!(pyval::int_eq(Some(&j(r#"true"#)), 1), "True == 1");
    assert!(!pyval::int_eq(Some(&j(r#"true"#)), 5), "True == 5");
    assert!(!pyval::is_int(Some(&j(r#"false"#))), "False");
    assert!(!pyval::is_number(Some(&j(r#"false"#))), "False");
    assert!(pyval::int_eq(Some(&j(r#"false"#)), 0), "False == 0");
    assert!(!pyval::int_eq(Some(&j(r#"false"#)), 1), "False == 1");
    assert!(!pyval::int_eq(Some(&j(r#"false"#)), 5), "False == 5");
    assert!(!pyval::is_int(Some(&j(r#"5.0"#))), "5.0");
    assert!(pyval::is_number(Some(&j(r#"5.0"#))), "5.0");
    assert!(!pyval::int_eq(Some(&j(r#"5.0"#)), 0), "5.0 == 0");
    assert!(!pyval::int_eq(Some(&j(r#"5.0"#)), 1), "5.0 == 1");
    assert!(pyval::int_eq(Some(&j(r#"5.0"#)), 5), "5.0 == 5");
    assert!(!pyval::is_int(Some(&j(r#""5""#))), "'5'");
    assert!(!pyval::is_number(Some(&j(r#""5""#))), "'5'");
    assert!(!pyval::int_eq(Some(&j(r#""5""#)), 0), "'5' == 0");
    assert!(!pyval::int_eq(Some(&j(r#""5""#)), 1), "'5' == 1");
    assert!(!pyval::int_eq(Some(&j(r#""5""#)), 5), "'5' == 5");
    assert!(!pyval::is_int(Some(&j(r#"null"#))), "None");
    assert!(!pyval::is_number(Some(&j(r#"null"#))), "None");
    assert!(!pyval::int_eq(Some(&j(r#"null"#)), 0), "None == 0");
    assert!(!pyval::int_eq(Some(&j(r#"null"#)), 1), "None == 1");
    assert!(!pyval::int_eq(Some(&j(r#"null"#)), 5), "None == 5");
    assert!(!pyval::is_int(Some(&j(r#"[5]"#))), "[5]");
    assert!(!pyval::is_number(Some(&j(r#"[5]"#))), "[5]");
    assert!(!pyval::int_eq(Some(&j(r#"[5]"#)), 0), "[5] == 0");
    assert!(!pyval::int_eq(Some(&j(r#"[5]"#)), 1), "[5] == 1");
    assert!(!pyval::int_eq(Some(&j(r#"[5]"#)), 5), "[5] == 5");
    assert!(!pyval::is_int(None) && !pyval::is_number(None) && !pyval::int_eq(None, 0));
    let id = pyval::uuid4_hex();
    assert_eq!(id.len(), 32);
    assert_eq!(&id[12..13], "4", "uuid4: version 4");
    assert!("89ab".contains(&id[16..17]), "uuid4: the RFC 4122 variant");
}
