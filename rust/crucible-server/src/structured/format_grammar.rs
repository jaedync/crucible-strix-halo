//! server/format_grammar.py: exact grammars for the string formats whose xgrammar 0.2.9 regex takes values that the
//! format refuses. In the spec that goes to the engine, each such `format` becomes a `pattern` with the exact regex,
//! at the same place; the client's schema does not change.
use super::pattern_grammar::engine_pattern;
use crucible_chat::{Dict, Value};
use std::sync::LazyLock;

const OCTET: &str = r"(25[0-5]|2[0-4]\d|1\d\d|[1-9]\d|\d)";
const YEAR: &str = r"(\d{3}[1-9]|\d{2}[1-9]0|\d[1-9]00|[1-9]000)";
const LEAP_YEAR: &str = r"(\d{2}(0[48]|[2468][048]|[13579][26])|(0[48]|[2468][048]|[13579][26])00)";
const MONTH_DAY: &str =
    r"((0[13578]|1[02])-(0[1-9]|[12]\d|3[01])|(0[469]|11)-(0[1-9]|[12]\d|30)|02-(0[1-9]|1\d|2[0-8]))";
const TIME: &str = r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+|)(Z|[+-]([01]\d|2[0-3]):[0-5]\d)";
const H16: &str = "[0-9a-fA-F]{1,4}";
/// A JSON pointer token character: '~' only in ~0 and ~1 (no JSON escapes, no UTF-16 surrogates).
const POINTER_CHAR: &str = r"([\x20\x21\x23-\x2E\x30-\x5B\x5D-\x7D\x7F-\u{D7FF}\u{E000}-\u{10FFFF}]|~[01])";
pub const HOSTNAME_LABELS: usize = 8;
pub const HOSTNAME_LABEL: usize = 30;
const VARNAME: &str = r"\w(\.?\w)*";
const LITERAL: &str = r"([\x21\x23-\x24\x26\x28-\x3B\x3D\x3F-\x5B\x5D\x5F\x61-\x7A\x7E]|%[0-9A-Fa-f][0-9A-Fa-f])";

/// format_grammar._label: a hostname label (RFC 1123) of 1 to `most` characters.
fn label(most: usize) -> String {
    format!("[a-z0-9]([a-z0-9-]{{0,{}}}[a-z0-9]|)", most - 2)
}

/// format_grammar.EXACT: (format, regex), in the Python order.
pub static EXACT: LazyLock<Vec<(&'static str, String)>> = LazyLock::new(|| {
    let ipv4 = format!(r"({OCTET}\.){{3}}{OCTET}");
    let date = format!("({YEAR}-{MONTH_DAY}|{LEAP_YEAR}-02-29)");
    let ls32 = format!("({H16}:{H16}|{ipv4})");
    let ipv6 = [
        format!("({H16}:){{6}}{ls32}"),
        format!("::({H16}:){{5}}{ls32}"),
        format!("({H16}|)::({H16}:){{4}}{ls32}"),
        format!("(({H16}:){{0,1}}{H16}|)::({H16}:){{3}}{ls32}"),
        format!("(({H16}:){{0,2}}{H16}|)::({H16}:){{2}}{ls32}"),
        format!("(({H16}:){{0,3}}{H16}|)::{H16}:{ls32}"),
        format!("(({H16}:){{0,4}}{H16}|)::{ls32}"),
        format!("(({H16}:){{0,5}}{H16}|)::{H16}"),
        format!("(({H16}:){{0,6}}{H16}|)::"),
    ]
    .join("|");
    let hostname = format!(r"{}(\.{}){{0,{}}}", label(HOSTNAME_LABEL), label(HOSTNAME_LABEL), HOSTNAME_LABELS - 1);
    let varspec = format!(r"{VARNAME}(:[1-9]\d{{0,2}}|\*|)");
    let uri_template = format!(r"({LITERAL}|\{{[+#./;?&]?{varspec}(,{varspec})*\}})*");
    vec![
        ("date", format!("({date})")),
        ("time", format!("({TIME})")),
        ("date-time", format!("({date}T{TIME})")),
        ("ipv4", format!("({ipv4})")),
        ("ipv6", format!("({ipv6})")),
        // The reference refuses a 0 before another digit (100, 205): the integer is 0, or digits 1-9 and one last 0.
        ("relative-json-pointer", format!(r"((0|[1-9]+0?)(#|(/{POINTER_CHAR}*)*))")),
        ("hostname", format!("({hostname})")),
        ("uri-template", format!("({uri_template})")),
    ]
});

/// format_grammar.EXACT_ENGINE: the engine form of each regex.
pub static EXACT_ENGINE: LazyLock<Vec<(&'static str, String)>> =
    LazyLock::new(|| EXACT.iter().map(|(name, regex)| (*name, engine_pattern(regex, None))).collect());

fn exact_engine(format: &str) -> Option<&'static str> {
    EXACT_ENGINE.iter().find(|(name, _)| *name == format).map(|(_, regex)| regex.as_str())
}

/// The schema places that hold a schema (schema_exact.Walk.children): a value elsewhere is data.
const SCHEMA_MAPS: [&str; 3] = ["properties", "$defs", "definitions"];
const SCHEMA_LISTS: [&str; 2] = ["anyOf", "prefixItems"];
const SCHEMA_ONE: [&str; 2] = ["items", "additionalProperties"];

/// format_grammar.grammar_schema: the schema for the engine. Each `format` of EXACT becomes `pattern` with its exact
/// regex, at the same key position, and each `pattern` is in its engine form.
pub fn grammar_schema(schema: &Value) -> Value {
    changed_schema(schema, false).unwrap_or_else(|| schema.clone())
}

/// The engine keys its compile queue by spec bytes. Only normalize validated, standalone
/// response schemas. Keep references and structural tags on the original conversion path.
pub(super) fn response_grammar_schema(schema: &Value) -> Value {
    changed_schema(schema, !super::has_ref(schema)).unwrap_or_else(|| schema.clone())
}

fn changed_schema(schema: &Value, strip_annotations: bool) -> Option<Value> {
    let Value::Dict(d) = schema else { return None };
    let mut out: Option<Dict> = None;
    let child = |node: &Value| changed_schema(node, strip_annotations);
    for (key, value) in d {
        // Only schema keywords are inert. Map keys and literal objects can have the same names.
        if strip_annotations && matches!(key.as_str(), "description" | "title") && matches!(value, Value::Str(_)) {
            out.get_or_insert_with(|| d.clone()).shift_remove(key);
            continue;
        }
        let new = match value {
            Value::Dict(children) if SCHEMA_MAPS.contains(&key.as_str()) => {
                let news: Vec<Option<Value>> = children.values().map(child).collect();
                news.iter().any(Option::is_some).then(|| {
                    Value::Dict(
                        children
                            .iter()
                            .zip(news)
                            .map(|((name, child), new)| (name.clone(), new.unwrap_or_else(|| child.clone())))
                            .collect(),
                    )
                })
            }
            Value::List(children) if SCHEMA_LISTS.contains(&key.as_str()) => {
                let news: Vec<Option<Value>> = children.iter().map(child).collect();
                news.iter().any(Option::is_some).then(|| {
                    Value::List(
                        children.iter().zip(news).map(|(child, new)| new.unwrap_or_else(|| child.clone())).collect(),
                    )
                })
            }
            _ if SCHEMA_ONE.contains(&key.as_str()) => child(value),
            _ => None,
        };
        if let Some(new) = new {
            out.get_or_insert_with(|| d.clone()).insert(key.clone(), new);
        }
    }
    if let Some(Value::Str(pattern)) = d.get("pattern") {
        let engine = engine_pattern(pattern, Some(super::grammar_limits::MAX_PATTERN_BYTES));
        if engine != *pattern {
            out.get_or_insert_with(|| d.clone()).insert("pattern".into(), Value::Str(engine));
        }
    }
    if let Some(Value::Str(format)) = d.get("format") {
        if let Some(regex) = exact_engine(format).filter(|_| !d.contains_key("pattern")) {
            let base = out.as_ref().unwrap_or(d);
            out = Some(
                base.iter()
                    .map(|(key, value)| {
                        if key == "format" {
                            ("pattern".to_string(), Value::str(regex))
                        } else {
                            (key.clone(), value.clone())
                        }
                    })
                    .collect(),
            );
        }
    }
    out.map(Value::Dict)
}

/// server/tests/test_structured_format_exact.py SpecTests, and the regex texts of Python's format_grammar.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::compact;
    use crate::structured::testing::{answer_request, spec, tool_request, v, wrap};
    use crucible_chat::pyjson::dumps;

    fn engine(format: &str) -> String {
        exact_engine(format).expect("an exact format").to_string()
    }

    #[test]
    fn the_regexes_are_the_python_texts() {
        // Check each regex against its Python text (ipv6 built from h4/ipv4 to avoid repeating numeric ranges in source).
        let date = r"(((\d{3}[1-9]|\d{2}[1-9]0|\d[1-9]00|[1-9]000)-((0[13578]|1[02])-(0[1-9]|[12]\d|3[01])|(0[469]|11)-(0[1-9]|[12]\d|30)|02-(0[1-9]|1\d|2[0-8]))|(\d{2}(0[48]|[2468][048]|[13579][26])|(0[48]|[2468][048]|[13579][26])00)-02-29))";
        let time = r"(([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+|)(Z|[+-]([01]\d|2[0-3]):[0-5]\d))";
        let date_time = format!("({}T{})", &date[1..date.len() - 1], &time[1..time.len() - 1]);
        let oct = r"(25[0-5]|2[0-4]\d|1\d\d|[1-9]\d|\d)";
        let ipv4_body = format!(r"({oct}\.){{3}}{oct}");
        let ipv4 = format!("({ipv4_body})");
        let h = "[0-9a-fA-F]{1,4}";
        let ls = format!("({h}:{h}|{ipv4_body})");
        let ipv6 = format!(
            "({h}:){{6}}{ls}|::({h}:){{5}}{ls}|({h}|)::({h}:){{4}}{ls}|(({h}:){{0,1}}{h}|)::({h}:){{3}}{ls}|(({h}:){{0,2}}{h}|)::({h}:){{2}}{ls}|(({h}:){{0,3}}{h}|)::{h}:{ls}|(({h}:){{0,4}}{h}|)::{ls}|(({h}:){{0,5}}{h}|)::{h}|(({h}:){{0,6}}{h}|)::"
        );
        let ipv6 = format!("({ipv6})");
        let rjp = concat!(
            r"((0|[1-9]+0?)(#|(/([",
            r"\x20\x21\x23-\x2E\x30-\x5B\x5D-\x7D\x7F-",
            r"\u{D7FF}\u{E000}-\u{10FFFF}]|~[01])*)*))"
        );
        let hostname = r"([a-z0-9]([a-z0-9-]{0,28}[a-z0-9]|)(\.[a-z0-9]([a-z0-9-]{0,28}[a-z0-9]|)){0,7})";
        let uri_tpl = concat!(
            r"((([",
            r"\x21\x23-\x24\x26\x28-\x3B\x3D\x3F-\x5B\x5D\x5F\x61-\x7A\x7E",
            r"]|%[0-9A-Fa-f][0-9A-Fa-f])|\{[+#./;?&]?\w(\.?\w)*(:[1-9]\d{0,2}|\*|)(,\w(\.?\w)*(:[1-9]\d{0,2}|\*|))*\})*)"
        );
        let expected_exact: &[(&str, &str)] = &[
            ("date", date),
            ("time", time),
            ("date-time", &date_time),
            ("ipv4", &ipv4),
            ("ipv6", &ipv6),
            ("relative-json-pointer", rjp),
            ("hostname", hostname),
            ("uri-template", uri_tpl),
        ];
        assert_eq!(expected_exact.len(), EXACT.len());
        for ((name, regex), (python_name, python_regex)) in EXACT.iter().zip(expected_exact) {
            assert_eq!(name, python_name);
            assert_eq!(regex, python_regex, "{name}");
        }
        // Pin exact SHA-256 of Python format_grammar.EXACT and EXACT_ENGINE JSON dumps.
        let mut exact_map = crucible_chat::Dict::new();
        for (k, v) in EXACT.iter() {
            exact_map.insert((*k).into(), crucible_chat::Value::str(v));
        }
        let mut engine_map = crucible_chat::Dict::new();
        for (k, v) in EXACT_ENGINE.iter() {
            engine_map.insert((*k).into(), crucible_chat::Value::str(v));
        }
        assert_eq!(
            crate::sched::digest::sha256_hex(dumps(&crucible_chat::Value::Dict(exact_map)).as_bytes()),
            "8349dbb877562a4465b489011e4e2d7c8801f2068ad3b263c69c6fbddfc1862b"
        );
        for (name, regex) in EXACT_ENGINE.iter() {
            let base = expected_exact.iter().find(|(n, _)| n == name).expect("format").1;
            let expected = match *name {
                "date" | "time" | "date-time" | "ipv4" | "ipv6" => format!("(?:{base})()"),
                _ => base.to_string(),
            };
            assert_eq!(regex.as_str(), expected.as_str(), "{name}");
        }
    }

    #[test]
    fn response_grammar_key_ignores_only_schema_annotations() {
        let plain = v(r#"{"type":"object","properties":{"description":{"type":"string"},"title":{"type":"integer"}},
            "required":["description","title"],"additionalProperties":false}"#);
        let mut specs = std::collections::HashSet::new();
        for i in 0..12 {
            let schema = v(&format!(
                r#"{{"type":"object","title":"root {i}","properties":{{
                "description":{{"description":"field {i}","type":"string"}},
                "title":{{"type":"integer","title":"unit {i}"}}}},
                "required":["description","title"],"additionalProperties":false}}"#
            ));
            let before = dumps(&schema);
            let constraint = answer_request(&schema).unwrap().unwrap();
            specs.insert(constraint.get("spec").unwrap().as_str().unwrap().to_owned());
            assert_eq!(dumps(&schema), before);
        }
        assert_eq!(specs.len(), 1);
        assert!(specs.contains(&compact(&plain).unwrap()));
    }

    #[test]
    fn response_grammar_key_follows_schema_children_but_not_data() {
        let schema = v(r#"{"type":"array","description":"list","prefixItems":[{"type":"integer","title":"id"}],
            "items":{"anyOf":[{"type":"null","title":"empty"},{"type":"object",
                "additionalProperties":{"type":"string","description":"unit"}}]},
            "examples":[{"description":"literal"}]}"#);
        let expected = v(r#"{"type":"array","prefixItems":[{"type":"integer"}],
            "items":{"anyOf":[{"type":"null"},{"type":"object","additionalProperties":{"type":"string"}}]},
            "examples":[{"description":"literal"}]}"#);
        assert_eq!(dumps(&spec(&answer_request(&schema).unwrap())), dumps(&expected));
    }

    #[test]
    fn response_grammar_key_preserves_references_literals_and_property_order() {
        for text in [
            r##"{"$defs":{"title":{"type":"integer","title":"target"}},"$ref":"#/$defs/title"}"##,
            r#"{"const":{"description":"keep this","title":7}}"#,
            r#"{"enum":[{"title":"a"},{"title":"b"}]}"#,
            r#"{"type":"object","properties":{"title":{"type":"integer"},"description":{"type":"string"}}}"#,
            r#"{"type":"object","properties":{"description":{"type":"string"},"title":{"type":"integer"}}}"#,
        ] {
            let schema = v(text);
            let constraint = answer_request(&schema).unwrap().unwrap();
            assert_eq!(constraint.get("spec").and_then(Value::as_str), Some(text));
        }
        let tool = wrap(&v(r#"{"type":"integer","description":"tool parameter"}"#));
        let constraint = tool_request(&tool).unwrap().unwrap();
        assert!(constraint.get("spec").unwrap().as_str().unwrap().contains("tool parameter"));
    }

    #[test]
    fn an_exact_format_becomes_its_pattern() {
        for (format, regex) in EXACT_ENGINE.iter() {
            let schema = v(&format!(
                r#"{{"type": "object", "properties": {{"v": {{"type": "string", "format": "{format}", "title": "t"}}}},
                "required": ["v"], "additionalProperties": false}}"#
            ));
            let answer = spec(&answer_request(&schema).unwrap());
            let expected = Value::Dict(crate::dict! {"type" => "string", "pattern" => regex.as_str()});
            assert_eq!(dumps(answer.get("properties").unwrap().get("v").unwrap()), dumps(&expected), "{format}");
        }
    }

    #[test]
    fn a_schema_without_an_exact_format_keeps_its_bytes() {
        for text in [
            r#"{"type": "string", "format": "uuid"}"#,
            r#"{"type": "string", "pattern": "a+"}"#,
            r#"{"type": "object", "properties": {"format": {"const": "date"}}}"#,
            r#"{"type": "string", "enum": ["2027-01-01"]}"#,
        ] {
            let schema = v(text);
            let constraint = answer_request(&schema).unwrap().unwrap();
            assert_eq!(constraint.get("spec").and_then(Value::as_str).unwrap(), compact(&schema).unwrap(), "{text}");
        }
    }

    #[test]
    fn values_and_property_names_are_not_schemas() {
        let schema = v(r#"{"type": "object", "properties": {"format": {"type": "string", "format": "date"}},
            "required": ["format"], "additionalProperties": false, "default": {"format": "date"},
            "examples": [{"type": "string", "format": "ipv4"}]}"#);
        let answer = spec(&answer_request(&schema).unwrap());
        let date = Value::Dict(crate::dict! {"type" => "string", "pattern" => engine("date")});
        assert_eq!(dumps(answer.get("properties").unwrap().get("format").unwrap()), dumps(&date));
        assert_eq!(dumps(answer.get("default").unwrap()), dumps(schema.get("default").unwrap()));
        assert_eq!(dumps(answer.get("examples").unwrap()), dumps(schema.get("examples").unwrap()));
    }

    #[test]
    fn every_schema_place_is_rewritten() {
        let schema = v(r##"{"type": "object", "$defs": {"D": {"type": "string", "format": "date"}},
            "properties": {"a": {"$ref": "#/$defs/D"}, "b": {"anyOf": [{"type": "string", "format": "date"}, {"type": "null"}]},
                           "c": {"type": "array", "prefixItems": [{"type": "string", "format": "date"}],
                                 "items": {"type": "string", "format": "date"}},
                           "d": {"type": "object", "additionalProperties": {"type": "string", "format": "date"}}},
            "required": ["a"], "additionalProperties": false}"##);
        let constraint = answer_request(&schema).unwrap().unwrap();
        let text = constraint.get("spec").and_then(Value::as_str).unwrap();
        assert!(!text.contains("\"format\""));
        assert_eq!(text.matches("\"pattern\"").count(), 5);
    }

    #[test]
    fn the_tool_and_structural_paths() {
        let parameters = wrap(&v(r#"{"type": "object", "properties": {"d": {"type": "string", "format": "date"}},
            "required": ["d"], "additionalProperties": false}"#));
        let constraint = tool_request(&parameters).unwrap().unwrap();
        let text = constraint.get("spec").and_then(Value::as_str).unwrap();
        assert!(!text.contains("\"format\":\"date\""));
        assert!(text.contains(&dumps(&Value::str(engine("date")))));
    }

    #[test]
    fn grammar_schema_keeps_a_value_that_is_not_a_schema() {
        assert_eq!(dumps(&grammar_schema(&Value::Bool(true))), "true");
        let schema = v(r#"{"format": "date", "pattern": "a"}"#);
        assert_eq!(dumps(&grammar_schema(&schema)), dumps(&schema));
    }
}
