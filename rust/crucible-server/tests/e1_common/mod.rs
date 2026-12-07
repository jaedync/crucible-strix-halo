//! Shared helpers of the E1 mirror tests (tests/e1_*.rs): each test file mirrors the Python unit tests of one module.
#![allow(dead_code)]
pub mod fakes;
use crucible_chat::pyjson;
use crucible_chat::value::py_eq;
use crucible_server::api::{validate_request, ValidateOptions};
use crucible_server::error::ApiError;
use crucible_server::request::Request;
use crucible_server::{Dict, Value};

/// json.loads(text) (NaN and Infinity allowed, as Python's json.loads).
pub fn j(text: &str) -> Value {
    pyjson::loads(text).unwrap_or_else(|e| panic!("test JSON {text}: {e}"))
}

/// A JSON object as a Dict.
pub fn d(text: &str) -> Dict {
    match j(text) {
        Value::Dict(d) => d,
        other => panic!("not an object: {other:?}"),
    }
}

/// json.dumps(value) (Python's default separators).
pub fn dumps(value: &Value) -> String {
    pyjson::dumps(value)
}

/// Python == on two values, with both values in the panic text.
#[track_caller]
pub fn assert_py_eq(actual: &Value, expected: &Value) {
    assert!(py_eq(actual, expected), "Rust {} != Python {}", dumps(actual), dumps(expected));
}

/// The error of a result, with the Ok value in the panic text.
#[track_caller]
pub fn api_err<T: std::fmt::Debug>(result: Result<T, ApiError>) -> ApiError {
    match result {
        Ok(v) => panic!("expected ApiError, got Ok({v:?})"),
        Err(e) => e,
    }
}

/// The Python ApiError: str(error), error.param and error.status.
#[track_caller]
pub fn expect_err<T: std::fmt::Debug>(result: Result<T, ApiError>, message: &str, param: Option<&str>, status: u16) {
    let e = api_err(result);
    assert_eq!(
        (e.message.as_str(), e.param.as_deref(), e.status),
        (message, param, status),
        "Rust error differs from the Python error"
    );
}

/// The ValidateOptions of validate_request(body, kind, model) with no keyword arguments.
pub fn opts(model: &str) -> ValidateOptions {
    ValidateOptions::new(model)
}

/// validate_request(json.loads(body), kind, ...).
// ApiError is large; the crate allows this lint too (src/lib.rs:7).
#[allow(clippy::result_large_err)]
pub fn validate(body: &str, kind: &str, o: &ValidateOptions) -> Result<Request, ApiError> {
    validate_request(&j(body), kind, o)
}

/// getattr(request, name) in the JSON form (tuples as lists, the frozenset as a sorted list).
pub fn field(r: &Request, name: &str) -> Value {
    let v = r.to_value();
    let mut value = v.get(name).unwrap_or_else(|| panic!("Request has no field {name}")).clone();
    if name == "supplied_sampling" {
        if let Value::List(items) = &mut value {
            items.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        }
    }
    value
}

/// What one validate_request call gives in Python: an error, or the fields that the Python test reads.
pub enum Expect<'a> {
    Err(&'a str, Option<&'a str>, u16),
    Fields(&'a [(&'a str, &'a str)]),
    /// Every Request field in Python (a JSON object); the seed is skipped when the body sent none (random).
    Full(&'a str),
}

/// One validate_request call and its Python outcome.
#[track_caller]
pub fn check(body: &str, kind: &str, o: &ValidateOptions, expect: Expect) {
    let result = validate(body, kind, o);
    match expect {
        Expect::Err(message, param, status) => {
            let e = match result {
                Ok(r) => panic!("body {body}: expected ApiError {message:?}, got Ok (model {})", r.model),
                Err(e) => e,
            };
            assert_eq!(
                (e.message.as_str(), e.param.as_deref(), e.status),
                (message, param, status),
                "body {body}: Rust error differs from the Python error"
            );
        }
        Expect::Full(json) => {
            let r = result
                .unwrap_or_else(|e| panic!("body {body}: expected Ok, got ApiError {:?} ({:?})", e.message, e.param));
            let random_seed = j(body).get("seed").is_none_or(Value::is_null);
            let Value::Dict(expected) = j(json) else { panic!("Full: not an object") };
            let mut diffs = vec![];
            for (name, want) in &expected {
                if name == "seed" && random_seed {
                    continue;
                }
                let actual = field(&r, name);
                if !py_eq(&actual, want) {
                    diffs.push(format!("Request.{name}: Rust {} != Python {}", dumps(&actual), dumps(want)));
                }
            }
            assert!(diffs.is_empty(), "body {body}:\n{}", diffs.join("\n"));
        }
        Expect::Fields(fields) => {
            let r = result
                .unwrap_or_else(|e| panic!("body {body}: expected Ok, got ApiError {:?} ({:?})", e.message, e.param));
            for (name, json) in fields {
                let actual = field(&r, name);
                assert!(
                    py_eq(&actual, &j(json)),
                    "body {body}: Request.{name}: Rust {} != Python {json}",
                    dumps(&actual)
                );
            }
        }
    }
}

/// Every Request field against the Python Request (a JSON object of its fields); the seed is skipped when random.
#[track_caller]
pub fn assert_request(r: &Request, json: &str, random_seed: bool) {
    let Value::Dict(expected) = j(json) else { panic!("not an object") };
    let mut diffs = vec![];
    for (name, want) in &expected {
        if name == "seed" && random_seed {
            continue;
        }
        let actual = field(r, name);
        if !py_eq(&actual, want) {
            diffs.push(format!("Request.{name}: Rust {} != Python {}", dumps(&actual), dumps(want)));
        }
    }
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}

/// The request as a dict without supplied_sampling (dataclass == leaves it out: compare=False).
pub fn eq_form(r: &Request) -> Value {
    let Value::Dict(mut d) = r.to_value() else { unreachable!() };
    d.shift_remove("supplied_sampling");
    Value::Dict(d)
}
