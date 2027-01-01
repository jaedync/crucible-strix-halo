//! server/tests/test_structured_exact.py
use super::*;
use crate::structured::testing::{answer_request, merge, tool_request, v, wrap};

const EXACT_LOOSE: &str = r###"[[{"type": "integer", "enum": [1, 2], "minimum": 2}, "minimum"], [{"type": "string", "const": "a", "enum": ["a", "b"], "maxLength": 0}, "maxLength"], [{"enum": [1, "a"], "type": "integer"}, "type"], [{"enum": ["a", "bcd"], "maxLength": 2}, "maxLength"], [{"enum": [[1], [1, 2]], "maxItems": 1}, "maxItems"], [{"enum": [{"a": 1}, {}], "required": ["a"]}, "required"], [{"enum": ["a"], "pattern": "^a$"}, "pattern"], [{"enum": ["a"], "format": "date"}, "format"], [{"enum": [{"a": "x"}], "properties": {"a": {"pattern": "^y$", "type": "string"}}}, "pattern"], [{"$ref": "#/$defs/N", "minimum": 3}, "minimum"], [{"$ref": "#/$defs/N", "type": "string"}, "type"], [{"anyOf": [{"type": "integer"}], "minimum": 3}, "minimum"], [{"anyOf": [{"type": "integer"}, {"type": "string"}], "type": "integer"}, "type"], [{"minimum": 3}, "minimum"], [{"minLength": 3}, "minLength"], [{"required": ["a"]}, "required"], [{"additionalProperties": false}, "additionalProperties"], [{"items": {"type": "integer"}}, "items"], [{"format": "date"}, "format"], [{"type": "object", "required": ["q"]}, "required"], [{"type": "object", "properties": {"a": {}}, "required": ["a", "q"], "additionalProperties": true}, "required"], [{"type": "string", "pattern": "^a+$", "maxLength": 2}, "maxLength"], [{"type": "string", "format": "date", "minLength": 1}, "minLength"], [{"type": "string", "format": "date", "pattern": "^1"}, "pattern"], [{"type": "string", "pattern": "^a\"b$"}, "pattern"], [{"type": "string", "pattern": "^a\\\\b$"}, "pattern"], [{"type": "string", "pattern": "^a\\nb$"}, "pattern"], [{"type": "string", "pattern": "^a\nb$"}, "pattern"], [{"type": "string", "pattern": "^a\\u005cb$"}, "pattern"], [{"type": "string", "pattern": "^a[\\x00-\\x1f]b$"}, "pattern"], [{"type": "array", "prefixItems": [{"type": "string"}]}, "prefixItems"], [{"type": "array", "maxItems": 2}, "items"], [{"type": ["array", "string"], "maxLength": 2}, "items"], [{"type": "object", "required": []}, "additionalProperties"], [{"type": "object", "x-extension": 1}, "additionalProperties"], [{"type": []}, "type"], [{"type": "object", "properties": {"a": {"$id": "x"}}}, "$id"], [{"type": "object", "properties": {"a": {"$anchor": "x"}}}, "$anchor"]]"###;
const EXACT_SERVED: &str = r###"[{"type": "string", "enum": ["a", "b"]}, {"type": ["string", "null"], "enum": ["a", null]}, {"type": "integer", "enum": [2, 3], "minimum": 2}, {"enum": [1, "a"], "description": "d", "title": "t"}, {"const": {"n": 1}, "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}, {"enum": ["a", "bc"], "maxLength": 2, "anyOf": [{"type": "string"}]}, {"$ref": "#/$defs/N", "description": "d"}, {"anyOf": [{"type": "integer", "minimum": 3}, {"type": "null"}], "default": null}, {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"type": "object"}, {"type": "array"}, {"type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "integer"}}, {"type": "array", "prefixItems": [{"type": "string"}], "items": false}, {"type": ["integer", "string"], "minimum": 2, "maxLength": 1}, {"type": "integer", "minLength": 3}, {"type": "string", "pattern": "^[a-z]+\\.\\d{2}$"}, {"type": "string", "format": "date"}, {"type": "string", "format": "x-custom", "minLength": 1}, {"type": "string", "x-extension": 1, "nullable": true}]"###;

const BIG: &str = "18446744073709551617";
const DEAD: &str = r#"{"type": "array", "minItems": 1, "items": {"type": "array", "minItems": 1, "items": false}}"#;

type Build = fn(&Value) -> Result<Option<Value>, ApiError>;
const BOTH: [Build; 2] = [answer_request, tool_request];

#[test]
fn repeated_schema_paths_have_a_cumulative_byte_limit() {
    let array = Value::Dict(crate::dict! {
        "type" => "array", "items" => false, "prefixItems" => vec![Value::Bool(true); 512],
    });
    let mut names = Dict::new();
    names.insert("a".repeat(32 * 1024), array);
    let schema = Value::Dict(crate::dict! {"type" => "object", "properties" => Value::Dict(names)});
    let error = answer_request(&schema).err().expect("path budget");
    assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_limit")));
    assert!(error.message.contains("MAX_SCHEMA_PATH_BYTES"), "{}", error.message);
}

fn defs() -> Value {
    v(r#"{"$defs": {"N": {"type": "integer"}}}"#)
}

/// LooseTests.refused / round3 Refused.refused: a 400 with the code and every word.
fn refused(build: Build, schema: &Value, code: &str, words: &[&str]) {
    let error = match build(schema) {
        Err(error) => error,
        Ok(c) => panic!("served {}: {c:?}", crucible_chat::pyjson::dumps(schema)),
    };
    assert_eq!((error.status, error.code.as_deref()), (400, Some(code)), "{}", error.message);
    for word in words {
        assert!(error.message.contains(word), "{word} not in {}", error.message);
    }
}

fn served(build: Build, schema: &Value) {
    if let Err(error) = build(schema) {
        panic!("refused {}: {}", crucible_chat::pyjson::dumps(schema), error.message);
    }
}

#[test]
fn every_loose_node_is_refused_on_both_paths() {
    for case in v(EXACT_LOOSE).as_list().unwrap() {
        let (x, keyword) = (&case.as_list().unwrap()[0], case.as_list().unwrap()[1].as_str().unwrap());
        let code = if x.get("const").is_some() { "constraint_impossible" } else { "constraint_keyword" };
        for build in BOTH {
            refused(build, &merge(&wrap(x), &defs()), code, &[keyword, "#/properties/x"]);
        }
    }
}

#[test]
fn the_review_repros() {
    let x = v(r#"{"type": "integer", "enum": [1, 2], "minimum": 2}"#);
    let parameters = Value::Dict(crate::dict! {
        "type" => "object", "properties" => Value::Dict(crate::dict! {"x" => x.clone()}), "required" => vec![Value::str("x")],
    });
    refused(tool_request, &parameters, "constraint_keyword", &["minimum", "#/properties/x"]);
    refused(answer_request, &x, "constraint_keyword", &["minimum", "at #."]);
    let raw = v(
        r#"{"type": "object", "properties": {"x": {"type": "string", "const": "a", "enum": ["b"]}}, "required": ["x"]}"#,
    );
    refused(tool_request, &raw, "constraint_impossible", &["enum", "#/properties/x"]);
}

#[test]
fn a_nested_definition_that_shadows_the_root_is_refused() {
    let parameters = v(r##"{"type": "object", "$defs": {"N": {"type": "integer"}},
        "properties": {"x": {"type": "object", "$defs": {"N": {"type": "string"}},
                             "properties": {"z": {"$ref": "#/$defs/N"}}, "required": ["z"],
                             "additionalProperties": false}},
        "required": ["x"]}"##);
    refused(tool_request, &parameters, "constraint_keyword", &["$defs", "#/properties/x"]);
    let outer = merge(
        &v(r##"{"$ref": "#/$defs/P"}"##),
        &Value::Dict(crate::dict! {
            "$defs" => Value::Dict(crate::dict! {"P" => parameters, "N" => v(r#"{"type": "integer"}"#)}),
        }),
    );
    refused(tool_request, &outer, "constraint_keyword", &["$defs", "#/$defs/P"]);
}

#[test]
fn a_const_that_fails_its_siblings_is_impossible() {
    refused(
        answer_request,
        &wrap(&v(r#"{"const": 1, "minimum": 2}"#)),
        "constraint_impossible",
        &["minimum", "#/properties/x"],
    );
}

#[test]
fn a_node_whose_grammar_holds_nothing_is_refused() {
    for x in [
        r#"{"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1e-9}"#,
        r#"{"type": "number", "exclusiveMinimum": 0.1, "exclusiveMaximum": 0.1000001}"#,
        r#"{"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.000001}"#,
    ] {
        for build in BOTH {
            refused(build, &wrap(&v(x)), "constraint_range", &["#/properties/x"]);
        }
    }
    let x = v(r#"{"type": "array", "minItems": 1, "items": {"type": "array", "minItems": 1, "items": false}}"#);
    for build in BOTH {
        refused(build, &wrap(&x), "constraint_impossible", &["#/properties/x"]);
    }
    refused(answer_request, &wrap(&v(r#"{"type": "number", "minimum": 1e20}"#)), "constraint_keyword", &["minimum"]);
    served(answer_request, &wrap(&v(r#"{"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.000002}"#)));
    served(answer_request, &wrap(&v(r#"{"type": "number", "minimum": 0.1, "maximum": 0.1000001}"#)));
}

#[test]
fn references() {
    for (reference, why) in [("#/properties", "does not name a schema"), ("#/$defs/a%25b", "percent")] {
        let schema = merge(
            &wrap(&Value::Dict(crate::dict! {"$ref" => reference})),
            &v(r#"{"$defs": {"a%25b": {"type": "string"}, "a%b": {"type": "integer"}}}"#),
        );
        refused(answer_request, &schema, "constraint_keyword", &["$ref", why]);
    }
    // tool_schema.check_schema refuses a remote reference first.
    assert!(answer_request(&wrap(&v(r#"{"$ref": "https://example.com/s"}"#))).is_err());
}

#[test]
fn tool_schema_array_ref_keeps_pattern_checks_beside_const() {
    let schema = v(r##"{
        "$defs":{"choices":{"anyOf":[{"type":"string","pattern":"^a$"},{"type":"integer"}]}},
        "type":"object","properties":{"nested":{
            "type":"object","properties":{"x":{"$ref":"#/$defs/choices/anyOf/0"}},
            "const":{"x":"b"}
        }}
    }"##);
    refused(answer_request, &schema, "constraint_keyword", &["pattern", "beside const"]);
}

#[test]
fn a_plain_array_or_object_as_a_ref_target_is_refused() {
    for (target, keyword) in [
        (r#"{"type": "array"}"#, "items"),
        (r#"{"type": "object"}"#, "additionalProperties"),
        (r#"{"type": ["array", "null"]}"#, "items"),
    ] {
        let schema = merge(
            &wrap(&v(r##"{"$ref": "#/$defs/A"}"##)),
            &Value::Dict(crate::dict! {"$defs" => Value::Dict(crate::dict! {"A" => v(target)})}),
        );
        for build in BOTH {
            refused(build, &schema, "constraint_keyword", &[keyword, "#/$defs/A"]);
        }
    }
}

#[test]
fn a_root_keyword_beside_a_tool_root_ref_is_refused() {
    let schema = Value::Dict(crate::dict! {
        "$ref" => "#/$defs/P",
        "$defs" => Value::Dict(crate::dict! {"P" => wrap(&v(r#"{"type": "integer"}"#))}),
        "properties" => Value::Dict(Dict::new()),
    });
    refused(tool_request, &schema, "constraint_keyword", &["properties", "beside $ref"]);
}

#[test]
fn served_nodes_pass_both_paths() {
    for x in v(EXACT_SERVED).as_list().unwrap() {
        served(answer_request, &merge(&wrap(x), &defs()));
        let object = Value::Dict(
            crate::dict! {"type" => "object", "properties" => Value::Dict(crate::dict! {"v" => x.clone()})},
        );
        served(tool_request, &merge(&wrap(&object), &defs()));
    }
}

#[test]
fn a_tool_root_ref_and_root_id_are_served() {
    let tool = Value::Dict(crate::dict! {
        "$ref" => "#/$defs/P",
        "$defs" => Value::Dict(crate::dict! {"P" => wrap(&v(r#"{"type": "integer"}"#))}),
        "$id" => "urn:x",
    });
    served(tool_request, &tool);
    let answer = merge(
        &merge(&v(r#"{"$id": "urn:x"}"#), &wrap(&v(r##"{"$ref": "#/properties/y"}"##))),
        &v(r##"{"properties": {"x": {"$ref": "#/properties/y"}, "y": {"type": "integer"}}}"##),
    );
    served(answer_request, &answer);
}

#[test]
fn integers_outside_64_bits_are_refused_at_every_depth() {
    refused(answer_request, &v(&format!(r#"{{"const": {BIG}}}"#)), "constraint_keyword", &["const", "64-bit", "at #."]);
    refused(
        tool_request,
        &wrap(&v(&format!(r#"{{"const": {BIG}}}"#))),
        "constraint_keyword",
        &["const", "#/properties/x"],
    );
    for (x, keyword) in [
        ("{\"enum\": [1, 9223372036854775808]}".to_string(), "enum"),
        ("{\"const\": -9223372036854775809}".to_string(), "const"),
        ("{\"const\": {\"a\": [1, {\"b\": 18446744073709551616}]}}".to_string(), "const"),
        (format!("{{\"enum\": [[1], [[{BIG}]]]}}"), "enum"),
        (format!("{{\"type\": \"array\", \"items\": {{\"enum\": [{BIG}]}}}}"), "enum"),
    ] {
        let where_ = if x.contains("items") { "#/properties/x/items" } else { "#/properties/x" };
        for build in BOTH {
            refused(build, &wrap(&v(&x)), "constraint_keyword", &[keyword, where_]);
        }
    }
    for x in [
        r#"{"const": 9223372036854775807}"#,
        r#"{"const": -9223372036854775808}"#,
        r#"{"enum": [9007199254740993, 1.5, 1e300]}"#,
        r#"{"const": {"a": [9007199254740993]}}"#,
    ] {
        for build in BOTH {
            served(build, &wrap(&v(x)));
        }
    }
}

#[test]
fn a_keyword_of_another_type_is_ignored() {
    for x in [
        r#"{"type": "integer", "minLength": 2, "maxLength": 1}"#,
        r#"{"type": "string", "minItems": 2, "maxItems": 1}"#,
        r#"{"type": "integer", "minItems": 3, "maxItems": 0}"#,
    ] {
        for build in BOTH {
            served(build, &wrap(&v(x)));
        }
    }
}

#[test]
fn one_productive_alternative_of_a_union_is_enough() {
    for a in [r#"{"const": 1, "minimum": 2}"#, DEAD, r#"{"type": "number", "minimum": 2, "maximum": 1}"#] {
        let union = v(&format!(
            r#"{{"type": ["object", "array"], "properties": {{"a": {a}}}, "required": ["a"],
            "additionalProperties": false, "items": {{"type": "integer"}}}}"#
        ));
        refused(answer_request, &union, "constraint_empty_branch", &["#/properties/a"]);
        refused(tool_request, &wrap(&union), "constraint_empty_branch", &["#/properties/x/properties/a"]);
    }
    let union = v(r#"{"type": ["object", "array"], "minItems": 2, "maxItems": 1, "items": {}, "properties": {}}"#);
    refused(answer_request, &union, "constraint_empty_branch", &["minItems above maxItems", "at #."]);
}

#[test]
fn an_unused_definition_with_no_value_is_ignored() {
    let schema = merge(&wrap(&v(r#"{"type": "integer"}"#)), &v(&format!(r#"{{"$defs": {{"D": {DEAD}}}}}"#)));
    for build in BOTH {
        served(build, &schema);
    }
}

#[test]
fn an_empty_branch_of_a_valid_schema_has_its_own_refusal() {
    let optional =
        v(r#"{"type": "object", "properties": {"x": {"const": 1, "minimum": 2}}, "additionalProperties": false}"#);
    let union = v(&format!(
        r#"{{"type": ["object", "array"], "properties": {{"a": {DEAD}}}, "required": ["a"],
        "additionalProperties": false, "items": {{"type": "integer"}}}}"#
    ));
    let any_of = wrap(&v(&format!(r#"{{"anyOf": [{{"type": "integer"}}, {DEAD}]}}"#)));
    let lengths = wrap(&v(r#"{"type": ["string", "integer"], "minLength": 2, "maxLength": 1}"#));
    for (schema, where_, is_union) in [
        (&optional, "#/properties/x", false),
        (&union, "#/properties/a", true),
        (&any_of, "#/properties/x/anyOf/1", false),
        (&lengths, "#/properties/x", false),
    ] {
        refused(answer_request, schema, "constraint_empty_branch", &[where_, "Remove"]);
        let tool = if is_union { wrap(schema) } else { schema.clone() };
        refused(tool_request, &tool, "constraint_empty_branch", &[]);
    }
}

#[test]
fn a_number_range_off_the_grid_has_its_own_refusal() {
    for x in [
        r#"{"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1e-9}"#,
        r#"{"type": "number", "minimum": 1e-7, "maximum": 1e-7}"#,
        r#"{"type": ["number", "string"], "exclusiveMinimum": 0.1, "exclusiveMaximum": 0.1000001}"#,
    ] {
        refused(answer_request, &wrap(&v(x)), "constraint_range", &["#/properties/x", "6 digits"]);
        refused(tool_request, &wrap(&v(x)), "constraint_range", &["#/properties/x"]);
    }
}

#[test]
fn schemas_with_no_valid_document_stay_impossible() {
    for x in [
        r#"{"type": "number", "minimum": 5, "maximum": 3}"#,
        r#"{"type": "number", "exclusiveMinimum": 1, "maximum": 1}"#,
        r#"{"type": "string", "minLength": 2, "maxLength": 1}"#,
        DEAD,
        r#"{"const": 1, "minimum": 2}"#,
        r#"{"type": ["string", "array"], "minLength": 2, "maxLength": 1, "minItems": 2, "maxItems": 1, "items": {}}"#,
    ] {
        for build in BOTH {
            refused(build, &wrap(&v(x)), "constraint_impossible", &["#/properties/x"]);
        }
    }
}

#[test]
fn tool_refusals_that_have_valid_documents_are_not_impossible() {
    refused(
        tool_request,
        &wrap(&v(r#"{"type": "string", "enum": ["a", "b</parameter>"]}"#)),
        "constraint_keyword",
        &[],
    );
    refused(tool_request, &v(r#"{"type": "object", "properties": {}, "required": ["q"]}"#), "constraint_keyword", &[]);
}

/// Decimal(str(value)) and the grid of 10^-6, as number_range reads them.
#[test]
fn decimals_compare_and_round_exactly() {
    let d = |text: &str| Decimal::of(&v(text));
    assert_eq!(d("0.1").cmp(&d("0.10")), Ordering::Equal);
    assert_eq!(d("-0.0").cmp(&d("0")), Ordering::Equal);
    assert_eq!(d("1e-300").cmp(&d("0")), Ordering::Greater);
    assert_eq!(d("-2").cmp(&d("-1.5")), Ordering::Less);
    assert_eq!(d("123456789012345").cmp(&d("1.5e14")), Ordering::Less);
    assert_eq!(d("1e-300").grid(true), (1, false));
    assert_eq!(d("-1e-300").grid(true), (0, false));
    assert_eq!(d("-1e-300").grid(false), (-1, false));
    assert_eq!(d("0.1000001").grid(false), (100000, false));
    assert_eq!(d("0.000002").grid(true), (2, true));
    assert_eq!(d("999999999999999").grid(true), (999_999_999_999_999_000_000, true));
}

/// Only a direct caller that skips check_schema can pass this invalid prefixItems subtree to check_exact.
#[test]
fn a_python_type_error_is_a_crash() {
    let schema = v(r#"{"type": "array", "items": true, "prefixItems": [{"type": [["x"]]}]}"#);
    let error = check_exact(&schema, "response_format", false).unwrap_err();
    assert_eq!((error.status, error.param), (500, None));
}

#[test]
fn long_const_key_keeps_the_keyword_error_on_both_request_paths() {
    let schema = Value::Dict(crate::dict! {
        "const" => crate::dict! {"k".repeat(120_000) => vec![Value::Int(0); 1000]},
        "additionalProperties" => crate::dict! {
            "type" => "array", "items" => crate::dict! {"allOf" => vec![v("{}"); 15]},
        },
    });
    let options = crate::api::ValidateOptions::new("m");
    for (field, bytes) in [("response_format", 122_269), ("tools", 122_342)] {
        let mut request = crate::dict! {"model" => "m", "messages" => v(r#"[{"role":"user","content":"a"}]"#)};
        let setting = if field == "tools" {
            crate::structured::testing::strict_tool(&wrap(&schema))
        } else {
            Value::Dict(crate::dict! {
                "type" => "json_schema", "json_schema" => crate::dict! {"name" => "a", "strict" => true, "schema" => schema.clone()},
            })
        };
        request.insert(field.into(), setting);
        let wire = crate::structured::compact(&Value::Dict(request)).unwrap();
        assert_eq!(wire.len(), bytes);
        let body = crate::api::parse_body(wire.as_bytes()).unwrap();
        let error = crate::api::validate_request(&body, "chat", &options).unwrap_err();
        assert_eq!(
            (error.status, error.code.as_deref(), error.param.as_deref()),
            (400, Some("constraint_keyword"), Some(field))
        );
        assert!(error.message.contains("allOf"), "{}", error.message);
    }
}

#[test]
fn finite_enum_shares_one_work_budget_and_rejects_exhaustion_with_400() {
    // Each enum item is an array of 20 integers matched against an items schema (~120 work steps per item).
    // With 1,000 items, per-item fresh WorkBudget (65,536 each) passes, while one shared WorkBudget exhausts cleanly.
    let item = format!("[{}]", ["1"; 20].join(","));
    let values = vec![item.as_str(); 1000].join(",");
    let schema = v(&format!(
        r#"{{"type": "array", "items": {{"type": "integer", "minimum": 0}}, "enum": [{values}]}}"#
    ));
    let error = check_exact(&schema, "response_format", false).expect_err("shared WorkBudget must exhaust");
    assert_eq!(
        (error.status, error.code.as_deref(), error.param.as_deref()),
        (400, Some("constraint_limit"), Some("response_format"))
    );
    assert!(error.message.contains("MAX_SCHEMA_WORK"), "{}", error.message);

    // A normal enum well within the shared budget continues to pass.
    let small_values = [item.as_str(); 10].join(",");
    let small = v(&format!(
        r#"{{"type": "array", "items": {{"type": "integer", "minimum": 0}}, "enum": [{small_values}]}}"#
    ));
    assert!(check_exact(&small, "response_format", false).is_ok());
}

#[test]
fn invalid_prefix_items_returns_400_instead_of_500() {
    for raw in [
        r#"{"type": "array", "items": true, "prefixItems": [{"type": [["x"]]}]}"#,
        r#"{"type": "array", "items": true, "prefixItems": 42}"#,
        r#"{"type": "array", "items": true, "prefixItems": [{"minItems": -1}]}"#,
    ] {
        let schema = v(raw);
        for build in BOTH {
            let error = build(&wrap(&schema)).expect_err("invalid prefixItems must fail");
            assert_eq!(error.status, 400, "{raw}: {}", error.message);
        }
    }
}
