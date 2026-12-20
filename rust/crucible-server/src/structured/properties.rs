//! Exercise the serialized constraints, not the input schemas. The Rust server does not run
//! xgrammar. These tests interpret its single-call subset and check the JSON leaves with
//! the chat parser's instance matcher. Patterns need a separate oracle (see below).
use super::testing::{answer_request, chat_form, spec, strict_tool, v, wrap};
use super::*;
use crucible_chat::tools::frame::match_at;
use crucible_chat::tools::schema::{matches, MAX_REFERENCE_CHAIN, MAX_SCHEMA_DEPTH};
use grammar_limits::{
    MAX_ITEMS_BOUND, MAX_LENGTH_BOUND, MAX_PATTERN_BYTES, MAX_PATTERN_GROUP_DEPTH, MAX_PATTERN_REPEAT,
};
use proptest::prelude::*;

const FORMS: [Option<&str>; 4] = [None, Some("hy4"), Some("deepseekv41"), Some("nemochonk")];

fn call(schema: &Value, form: Option<&str>) -> Result<Option<Value>, ApiError> {
    let body = Value::Dict(dict! {
        "tools" => strict_tool(schema), "tool_choice" => "required", "parallel_tool_calls" => false,
    });
    chat_form(&body, form)
}

fn accepts(schema: &Value, doc: &Value) -> bool {
    matches(doc, schema, schema, &mut WorkBudget::new()).unwrap()
}

// The input is a list of literal wire fragments, complete JSON texts, and (for Nemo) token IDs.
// Each rule consumes a prefix. Optional arguments have distinct keys and enum arms are disjoint.
fn consume<'a>(rule: &Value, input: &'a [Value]) -> Option<&'a [Value]> {
    let r = rule.as_dict().unwrap();
    let elements = || r["elements"].as_list().unwrap();
    match r["type"].as_str().unwrap() {
        "const_string" => literal(&r["value"], input),
        "token" => match (&r["token"], input.split_first()?) {
            (Value::Int(id), (Value::Int(got), rest)) if got == id => Some(rest),
            _ => None,
        },
        "json_schema" => {
            let (text, rest) = input.split_first()?;
            let doc = pyjson::loads(text.as_str()?).ok()?;
            accepts(&r["json_schema"], &doc).then_some(rest)
        }
        "tag" => {
            let rest = consume(&r["content"], literal(&r["begin"], input)?)?;
            literal(&r["end"], rest)
        }
        "sequence" => elements().iter().try_fold(input, |rest, child| consume(child, rest)),
        "or" => elements().iter().find_map(|child| consume(child, input)),
        "optional" => consume(&r["content"], input).or(Some(input)),
        "tags_with_separator" => {
            assert!(matches!(r["stop_after_first"], Value::Bool(true)));
            assert!(matches!(r["at_least_one"], Value::Bool(true)));
            r["tags"].as_list().unwrap().iter().find_map(|tag| consume(tag, input))
        }
        other => panic!("unexpected single-call rule {other}"),
    }
}

fn literal<'a>(expected: &Value, input: &'a [Value]) -> Option<&'a [Value]> {
    let (piece, rest) = input.split_first()?;
    (piece.as_str()? == expected.as_str()?).then_some(rest)
}

// Build the input directly from the four wire protocols, independently of the tag builders.
fn wire(form: Option<&str>, args: &Value) -> Vec<Value> {
    let (begin, end) = match form {
        None => (vec![Value::str("<tool_call>\n<function=f>\n")], vec![Value::str("</function>\n</tool_call>")]),
        Some("hy4") => (
            vec![Value::str("<tool_calls:opensource>"), Value::str("<tool_call:opensource>f")],
            vec![Value::str("</tool_call:opensource>"), Value::str("</tool_calls:opensource>")],
        ),
        Some("deepseekv41") => (
            vec![Value::str("<｜DSML｜ calls>\n"), Value::str("<｜DSML｜ invoke name=\"f\">\n")],
            vec![Value::str("</｜DSML｜ invoke>"), Value::str("\n</｜DSML｜ calls>")],
        ),
        Some("nemochonk") => {
            return vec![Value::Int(9), Value::str("f"), Value::Int(32), Value::Str(compact(args).unwrap())];
        }
        _ => unreachable!(),
    };
    let mut pieces = begin;
    for (key, value) in args.as_dict().unwrap() {
        let raw = key == "mode";
        let (open, close) = match form {
            None => (format!("<parameter={key}>\n"), "\n</parameter>\n"),
            Some("hy4") => (
                format!("<arg_key:opensource>{key}</arg_key:opensource><arg_value:opensource>"),
                "</arg_value:opensource>",
            ),
            Some("deepseekv41") => {
                (format!("<｜DSML｜ parameter name=\"{key}\" string=\"{raw}\">"), "</｜DSML｜ parameter>\n")
            }
            _ => unreachable!(),
        };
        let text = if raw { value.clone() } else { Value::Str(compact(value).unwrap()) };
        pieces.extend([Value::Str(open), text, Value::str(close)]);
    }
    pieces.extend(end);
    pieces
}

/// Each generated schema comes with a witness and a counterexample, without querying a validator.
#[derive(Debug, Clone)]
struct Case {
    schema: Value,
    good: Value,
    bad: Value,
}

fn cases() -> impl Strategy<Value = Case> {
    let leaf = prop_oneof![
        (-100..100i64, 1..20i64, any::<bool>()).prop_map(|(n, width, upper)| Case {
            schema: Value::Dict(dict! {"type" => "integer", "exclusiveMinimum" => n, "maximum" => n + width}),
            good: Value::Int(n + width),
            bad: Value::Int(if upper { n + width + 1 } else { n }),
        }),
        (-100..100i64).prop_map(|n| Case {
            schema: Value::Dict(dict! {"type" => "number", "minimum" => n, "exclusiveMaximum" => n + 1}),
            good: Value::Float(n as f64 + 0.5),
            bad: Value::Int(n + 1),
        }),
        ("[a雪🧊]{1,6}", any::<bool>()).prop_map(|(s, short)| {
            let len = s.chars().count();
            Case {
                schema: Value::Dict(dict! {"type" => "string", "minLength" => len, "maxLength" => len}),
                good: Value::Str(s.clone()),
                bad: Value::Str(if short { String::new() } else { format!("{s}é") }),
            }
        }),
        any::<i16>().prop_map(|n| {
            let good = Value::Dict(dict! {"title" => "雪", "format" => "date", "n" => i64::from(n)});
            Case { schema: Value::Dict(dict! {"const" => good.clone()}), good, bad: v(r#"{"format":"date"}"#) }
        }),
        // OpenAPI's nullable extension does not add null to a JSON Schema type.
        any::<bool>().prop_map(|union| Case {
            schema: if union {
                v(r#"{"type":["integer","null"]}"#)
            } else {
                v(r#"{"type":"integer","nullable":true}"#)
            },
            good: if union { Value::Null } else { Value::Int(2) },
            bad: if union { Value::Bool(false) } else { Value::Null },
        }),
        (0..100i64).prop_map(|n| Case {
            schema: Value::Dict(dict! {"enum" => vec![Value::Int(n), Value::Int(n + 1)]}),
            good: Value::Int(n + 1),
            bad: Value::Int(n + 2),
        }),
    ];
    leaf.prop_recursive(3, 8, 1, |inner| {
        prop_oneof![
            (inner.clone(), 1..4usize, any::<bool>()).prop_map(|(c, len, overflow)| Case {
                schema: Value::Dict(
                    dict! {"type" => "array", "items" => c.schema, "minItems" => len, "maxItems" => len}
                ),
                good: Value::List(vec![c.good.clone(); len]),
                bad: Value::List(if overflow { vec![c.good; len + 1] } else { vec![c.bad; len] }),
            }),
            (inner.clone(), any::<bool>()).prop_map(|(c, alternate)| Case {
                schema: Value::Dict(dict! {"anyOf" => vec![c.schema, v(r#"{"const":"other"}"#)]}),
                good: if alternate { Value::str("other") } else { c.good },
                bad: c.bad,
            }),
            (inner, any::<bool>()).prop_map(|(c, extra)| Case {
                schema: wrap(&c.schema),
                good: Value::Dict(dict! {"x" => c.good.clone()}),
                bad: if extra {
                    Value::Dict(dict! {"x" => c.good, "é" => true})
                } else {
                    Value::Dict(dict! {"x" => c.bad})
                },
            }),
        ]
    })
}

proptest! {
    #[test]
    fn required_calls_and_answers_accept_the_same_documents(
        case in cases(), key in "雪[a-z~/_🧊]{0,5}", by_ref in any::<bool>(), mode in "on|off",
    ) {
        // The array keeps even string leaves in JSON, not the raw-text parameter grammar.
        let item = Value::Dict(dict! {"type" => "array", "items" => case.schema, "minItems" => 1});
        let mut schema = Dict::new();
        let node = if by_ref {
            schema.insert("$defs".into(), Value::Dict(dict! {"~/雪" => item}));
            v(r##"{"$ref":"#/$defs/~0~1雪"}"##)
        } else { item };
        schema.extend(dict! {
            "type" => "object", "additionalProperties" => false, "required" => vec![Value::str(&key)],
            "properties" => dict! {&key => node, "mode" => v(r#"{"type":"string","enum":["on","off"]}"#)},
        });
        let schema = Value::Dict(schema);
        let args = dict! {&key => vec![case.good]};
        let documents = [
            (Value::Dict(args.clone()), true),
            (Value::Dict(dict! {&key => args[&key].clone(), "mode" => mode}), true),
            (Value::Dict(dict! {&key => args[&key].clone(), "mode" => "wrong"}), false),
            (Value::Dict(dict! {&key => args[&key].clone(), "extra" => true}), false),
            (Value::Dict(dict! {&key => vec![case.bad]}), false),
            (v("{}"), false),
        ];
        let answer = answer_request(&schema).unwrap();
        prop_assert_eq!(answer.as_ref().unwrap().get("kind").unwrap().as_str(), Some("json_schema"));
        let answer = spec(&answer);
        for (doc, valid) in &documents {
            prop_assert_eq!(accepts(&answer, doc), *valid, "answer: {:?}", doc);
        }
        for form in FORMS {
            let tags = call(&schema, form).unwrap();
            prop_assert_eq!(tags.as_ref().unwrap().get("kind").unwrap().as_str(), Some("structural_tag"));
            let tags = spec(&tags);
            prop_assert_eq!(tags.get("type").unwrap().as_str(), Some("structural_tag"));
            let format = tags.get("format").unwrap();
            for (doc, valid) in &documents {
                let pieces = wire(form, doc);
                prop_assert_eq!(matches!(consume(format, &pieces), Some([])), *valid, "{:?} {:?}", form, doc);
            }
        }
    }

    #[test]
    fn exact_regexes_match_valid_strings_only(
        word in "[abc雪]{1,5}", min in 1..6usize, extra in 0..5usize, ip in any::<[u8; 4]>(),
    ) {
        let pattern = format!("^({word}){{{min},}}(-[0-9]{{2}})?$|^z$");
        let schema = Value::Dict(dict! {"type" => "string", "pattern" => pattern});
        let repeated = word.repeat(min + extra);
        let text = std::net::Ipv4Addr::from(ip).to_string();
        for (schema, examples) in [
            (schema, vec![
                (repeated.clone(), true), (format!("{repeated}-42"), true), ("z".into(), true),
                (word.repeat(min - 1), false), (format!("{repeated}-4"), false), ("zz".into(), false),
            ]),
            (v(r#"{"type":"string","format":"ipv4"}"#), vec![
                (text.clone(), true), (format!("0{text}"), false), (format!("256.{}.{}.{}", ip[1], ip[2], ip[3]), false),
            ]),
        ] {
            let grammar = spec(&answer_request(&schema).unwrap());
            let pattern = grammar.get("pattern").unwrap().as_str().unwrap();
            // match_at uses Rust's regex engine. xgrammar matches the whole string and its \d is ASCII.
            let re = format!(r"\A({})\z", pattern.replace(r"\d", "[0-9]")).parse().unwrap();
            for (value, valid) in examples {
                prop_assert_eq!(match_at(&re, &value, 0).is_some(), valid, "{}: {:?}", pattern, value);
            }
        }
    }

    #[test]
    fn unsupported_keywords_name_the_node(
        key in "雪[~/a-z🧊]{0,8}", n in 0..12i64,
        keyword in prop::sample::select(vec!["oneOf", "allOf", "minProperties", "maxProperties", "pattern"]),
    ) {
        let leaf = match keyword {
            "oneOf" | "allOf" => dict! {keyword => vec![Value::Dict(dict! {"const" => n})]},
            "pattern" => dict! {"type" => "string", "pattern" => format!("a(?={n}){n}")},
            _ => dict! {"type" => "object", keyword => n},
        };
        let schema = Value::Dict(dict! {"type" => "object", "properties" => dict! {&key => leaf}});
        let path = format!("#/properties/{}", key.replace('~', "~0").replace('/', "~1"));
        let requests = std::iter::once((FORMAT_FIELD, answer_request(&schema)))
            .chain(FORMS.map(|form| ("tools", call(&schema, form))));
        for (field, result) in requests {
            let error = result.unwrap_err();
            prop_assert_eq!((error.status, error.param.as_deref(), error.code.as_deref()),
                (400, Some(field), Some("constraint_keyword")));
            prop_assert!(error.message.contains(keyword) && error.message.contains(&path), "{}", error.message);
        }
    }

    #[test]
    fn impossible_values_and_empty_branches_have_distinct_errors(
        required in any::<bool>(), n in -100..100i64, kind in 0..3u8, form in prop::sample::select(&FORMS),
    ) {
        let len = n.abs();
        let node = match kind {
            0 => dict! {"type" => "number", "minimum" => n, "exclusiveMaximum" => n},
            1 => dict! {"type" => "array", "items" => true, "minItems" => len + 1, "maxItems" => len},
            _ => dict! {"type" => "string", "minLength" => len + 1, "maxLength" => len},
        };
        let mut root = dict! {"type" => "object", "properties" => dict! {"x" => node}};
        if required {
            root.insert("required".into(), Value::List(vec![Value::str("x")]));
        }
        let schema = Value::Dict(root);
        let code = if required { "constraint_impossible" } else { "constraint_empty_branch" };
        for result in [answer_request(&schema), call(&schema, form)] {
            let error = result.unwrap_err();
            prop_assert_eq!((error.status, error.code.as_deref()), (400, Some(code)));
            prop_assert!(error.message.contains("#/properties/x"), "{}", error.message);
        }
    }

    #[test]
    fn bounds_fail_only_above_the_named_limit(
        kind in 0..7u8, delta in -3..=3i64, form in prop::sample::select(&FORMS),
    ) {
        let (name, limit) = match kind {
            0 => ("MAX_LENGTH_BOUND", MAX_LENGTH_BOUND),
            1 => ("MAX_ITEMS_BOUND", MAX_ITEMS_BOUND),
            2 => ("MAX_PATTERN_REPEAT", MAX_PATTERN_REPEAT as i64),
            3 => ("MAX_PATTERN_GROUP_DEPTH", MAX_PATTERN_GROUP_DEPTH as i64),
            4 => ("MAX_PATTERN_BYTES", MAX_PATTERN_BYTES as i64),
            5 => ("MAX_SCHEMA_DEPTH", MAX_SCHEMA_DEPTH as i64),
            _ => ("MAX_GRAMMAR_SCHEMA_NODES", MAX_GRAMMAR_SCHEMA_NODES as i64),
        };
        let n = (limit + delta) as usize;
        let pattern = |text: String| Value::Dict(dict! {"type" => "string", "pattern" => text});
        let schema = match kind {
            0 => Value::Dict(dict! {"type" => "string", "minLength" => n}),
            1 => Value::Dict(dict! {"type" => "array", "items" => true, "maxItems" => n}),
            2 => pattern(format!("a{{{n}}}")),
            3 => pattern(format!("{}a{}", "(".repeat(n), ")".repeat(n))),
            4 => pattern(format!("{}{}", "雪".repeat(n / 3), "x".repeat(n % 3))),
            5 => (1..n).fold(v(r#"{"type":"integer"}"#), |items, _| Value::Dict(dict! {"type" => "array", "items" => items})),
            // The root, two keys, the type and the list itself cost five nodes.
            _ => Value::Dict(dict! {"type" => "integer", "examples" => vec![Value::Null; n - 5]}),
        };
        let mut checks = vec![(FORMAT_FIELD, answer_request(&schema))];
        // A tool's argument wrapper adds nodes and depth; only compare limits local to the leaf.
        if kind < 5 {
            let arg = Value::Dict(dict! {"type" => "array", "items" => schema});
            checks.push(("tools", call(&wrap(&arg), form)));
        }
        for (field, result) in checks {
            if delta <= 0 {
                prop_assert!(matches!(result, Ok(Some(_))), "{name}: {result:?}");
            } else {
                let error = result.unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref(), error.code.as_deref()),
                    (400, Some(field), Some("constraint_limit")));
                prop_assert!(error.message.contains(&format!("{name} = {limit}")), "{}", error.message);
            }
        }
    }

    #[test]
    fn recursive_definitions_and_long_reference_chains_are_bounded(
        length in 1..MAX_REFERENCE_CHAIN + 6, cycle in any::<bool>(), offset in any::<usize>(),
    ) {
        let reference = |i| Value::Dict(dict! {"$ref" => format!("#/$defs/d{i}")});
        let mut defs = Dict::new();
        for i in 0..length {
            let node = if i + 1 < length { reference(i + 1) } else if cycle { reference(offset % length) }
                else { v(r#"{"type":"integer"}"#) };
            defs.insert(format!("d{i}"), node);
        }
        let schema = Value::Dict(dict! {"$ref" => "#/$defs/d0", "$defs" => defs});
        let result = answer_request(&schema);
        if cycle || length > MAX_REFERENCE_CHAIN {
            let error = result.unwrap_err();
            prop_assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_limit")));
            prop_assert!(error.message.contains("MAX_REFERENCE_CHAIN"), "{}", error.message);
        } else {
            let grammar = spec(&result.unwrap());
            prop_assert!(accepts(&grammar, &Value::Int(1)));
            prop_assert!(!accepts(&grammar, &Value::Null));
        }
    }
}
