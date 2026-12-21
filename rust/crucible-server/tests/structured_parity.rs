//! The parity gate of the structured-output port (Pillar 2 M2): replay the Python recordings of
//! parity/record_struct.py (and parity/extra_struct.py) against this crate. Every case must give the same value, or
//! the same ApiError (message, param, code, status); a Python exception of another class must be the handler's 500.
//!
//! STRUCT_PARITY_CORPUS=DIR (required) selects the corpus (cases-*.jsonl); parity/run_struct_parity.sh makes it and
//! runs this test. The corpus is not in the repository (about 40 MB of data), so the test is ignored in a plain cargo
//! test. STRUCT_PARITY_MIN_CASES (default 1) fails the run when fewer unique cases ran.
// The crate's ApiError is large (see the same allow in src/lib.rs); a test that only compares outcomes keeps it as is.
#![allow(clippy::result_large_err)]
use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use crucible_server::error::ApiError;
use crucible_server::structured::{self, format_grammar, grammar_limits, pattern_grammar, schema_exact, Answer};
use crucible_server::validation;
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

fn arg<'a>(args: &'a Value, name: &str) -> &'a Value {
    args.get(name).unwrap_or_else(|| panic!("the case has no argument {name}"))
}

fn text<'a>(args: &'a Value, name: &str) -> &'a str {
    arg(args, name).as_str().unwrap_or_else(|| panic!("argument {name} is not text"))
}

fn optional_bytes(args: &Value) -> Option<usize> {
    match arg(args, "max_bytes") {
        Value::Null => None,
        Value::Int(n) => Some(*n as usize),
        other => panic!("max_bytes {other:?}"),
    }
}

fn dump(value: &Value) -> String {
    pyjson::dumps(value)
}

/// The recorded outcome of a Rust call: Ok(JSON value) or Err(error).
type Outcome = Result<Value, ApiError>;

fn run(name: &str, args: &Value) -> Outcome {
    match name {
        "structured.constraint" => {
            let empty = Dict::new();
            let body = arg(args, "body").as_dict().unwrap_or(&empty);
            let tools = arg(args, "tools").as_list().map(<[Value]>::to_vec).unwrap_or_default();
            let form = arg(args, "form").as_str();
            structured::constraint(
                body,
                text(args, "kind"),
                &tools,
                arg(args, "choice"),
                arg(args, "parallel").truthy(),
                text(args, "field"),
                form,
            )
            .map(|c| c.unwrap_or(Value::Null))
        }
        "structured.response_format" => {
            let value = arg(args, "value");
            let value = if value.is_null() { None } else { Some(value) };
            structured::response_format(value, text(args, "kind"), text(args, "field")).map(|answer| match answer {
                None => Value::Null,
                Some(Answer::JsonObject) => Value::List(vec![Value::str("json_object"), Value::Null]),
                Some(Answer::JsonSchema(schema)) => Value::List(vec![Value::str("json_schema"), schema]),
                Some(Answer::TriggeredSuffix(format)) => Value::List(vec![Value::str("triggered_suffix"), format]),
            })
        }
        "schema_exact.check_exact" => {
            schema_exact::check_exact(arg(args, "schema"), text(args, "field"), arg(args, "tool").truthy())
                .map(|()| Value::Null)
        }
        "pattern_grammar.refusal" => Ok(pattern_grammar::refusal(text(args, "pattern"), optional_bytes(args))
            .map(Value::Str)
            .unwrap_or(Value::Null)),
        "pattern_grammar.engine_pattern" => {
            Ok(Value::Str(pattern_grammar::engine_pattern(text(args, "pattern"), optional_bytes(args))))
        }
        "grammar_limits.pattern_expansion" => {
            grammar_limits::pattern_expansion(text(args, "text"), text(args, "field")).map(|n| Value::Int(n as i64))
        }
        "format_grammar.grammar_schema" => Ok(format_grammar::grammar_schema(arg(args, "schema"))),
        "tool_requests.validate_tools" => validation::validate_tools(arg(args, "value")).map(Value::List),
        "json_values.history_arguments" => validation::history_arguments(arg(args, "value"), text(args, "field")),
        other => panic!("unknown case function {other}"),
    }
}

fn check(case: &Value) -> Result<(), String> {
    let name = text(case, "fn");
    let args = arg(case, "args");
    let got = run(name, args);
    match (case.get("result"), case.get("error"), got) {
        (Some(expected), _, Ok(value)) => {
            if dump(expected) == dump(&value) {
                Ok(())
            } else {
                Err(format!("value differs:\n  python {}\n  rust   {}", short(&dump(expected)), short(&dump(&value))))
            }
        }
        (Some(expected), _, Err(error)) => {
            Err(format!("python gave {} but rust failed: {} ({:?})", short(&dump(expected)), error.message, error.code))
        }
        (None, Some(expected), Ok(value)) => Err(format!(
            "python raised {} {:?} but rust gave {}",
            text(expected, "type"),
            expected.get("message"),
            short(&dump(&value))
        )),
        (None, Some(expected), Err(error)) => {
            let kind = text(expected, "type");
            if kind != "ApiError" {
                return if error.status == 500 {
                    Ok(())
                } else {
                    Err(format!("python raised {kind} but rust gave the ApiError {}", error.message))
                };
            }
            let want = (
                text(expected, "message").to_string(),
                expected.get("param").and_then(Value::as_str).map(str::to_string),
                expected.get("code").and_then(Value::as_str).map(str::to_string),
                expected.get("status").and_then(|s| if let Value::Int(i) = s { Some(*i as u16) } else { None }),
            );
            let have = (error.message.clone(), error.param.clone(), error.code.clone(), Some(error.status));
            if want == have {
                Ok(())
            } else {
                Err(format!("error differs:\n  python {want:?}\n  rust   {have:?}"))
            }
        }
        _ => Err("a case without result or error".into()),
    }
}

fn short(text: &str) -> String {
    if text.chars().count() > 600 {
        format!("{}... ({} chars)", text.chars().take(600).collect::<String>(), text.chars().count())
    } else {
        text.to_string()
    }
}

#[test]
#[ignore = "needs STRUCT_PARITY_CORPUS: run parity/run_struct_parity.sh"]
fn python_parity() {
    let dir =
        PathBuf::from(std::env::var("STRUCT_PARITY_CORPUS").expect("set STRUCT_PARITY_CORPUS to a corpus folder"));
    let min_cases: usize = std::env::var("STRUCT_PARITY_MIN_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("the corpus folder")
        .map(|e| e.expect("a folder entry").path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("cases-") && n.ends_with(".jsonl"))
        })
        .collect();
    files.sort();
    let mut seen: HashSet<String> = HashSet::new();
    let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut failures: Vec<String> = vec![];
    for file in files {
        let body = std::fs::read_to_string(&file).expect("a case file");
        for line in body.lines() {
            let case = pyjson::loads(line).expect("a JSON case");
            let key = format!("{}\u{0}{}", text(&case, "fn"), dump(arg(&case, "args")));
            if !seen.insert(key) {
                continue;
            }
            let entry = counts.entry(text(&case, "fn").to_string()).or_default();
            entry.0 += 1;
            if let Err(why) = check(&case) {
                entry.1 += 1;
                if failures.len() < 40 {
                    failures.push(format!("{}: {why}\n  args {}", text(&case, "fn"), short(&dump(arg(&case, "args")))));
                }
            }
        }
    }
    let total: usize = counts.values().map(|c| c.0).sum();
    let failed: usize = counts.values().map(|c| c.1).sum();
    for (name, (cases, bad)) in &counts {
        eprintln!("{name}: {cases} cases, {bad} failed");
    }
    for failure in &failures {
        eprintln!("FAIL {failure}");
    }
    assert!(total >= min_cases, "only {total} cases ran (STRUCT_PARITY_MIN_CASES = {min_cases})");
    assert_eq!(failed, 0, "{failed} of {total} cases differ from Python");
}
