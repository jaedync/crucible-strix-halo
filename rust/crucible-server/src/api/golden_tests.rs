//! Pins the request, the engine rules and the first error of validate_with_recipe.
//!
//! Each server setup checks chat and completion bodies with one or two changed fields. Two changed fields show which
//! check runs first.
use super::*;
use crate::canon::Recipe;
use crate::testkit::{assert_digests, Picks};

const PAIRS: usize = 1500;

/// Values that each request field gets.
const COMMON: &str = r#"[null, true, false, -1, 0, 1, 2, 64, 262145, 0.5, "x", "", [], {}]"#;

/// (field, JSON list of more values).
const VALUES: &[(&str, &str)] = &[
    ("model", r#"["m", "alias", "m-prime", "m-loop", "m-loop-t1", "m-loop-t3", "m-loop-t4", "m-ablit", "m-prime-loop-ablit", "m-ablit-loop", "old-ablated", "old-looped", "other"]"#),
    ("messages", r#"[[{"role": "user", "content": "hi"}], [{"role": "user", "content": 5}], [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], [{"role": "x", "content": "hi"}]]"#),
    ("prompt", r#"["text", [1, 2], [1, -1], [1, 999999], ["a"]]"#),
    ("temperature", "[0.01, 2, 2.5]"),
    ("top_p", "[1.5, 0.9]"),
    ("stream_options", r#"[{"include_usage": true}, {"include_usage": 1}, {"include_obfuscation": false}, {"include_obfuscation": true, "x": 1}, {"x": 1}]"#),
    ("spec", "[5, 7, 8]"),
    ("think", r#"["low", "high"]"#),
    ("reasoning_effort", r#"["off", "low", "medium", "high", "xhigh", "max", "50", 50]"#),
    ("chat_template_kwargs", r#"[{"enable_thinking": true}, {"enable_thinking": false}, {"enable_thinking": 1}, {"preserve_thinking": true}, {"reasoning_effort": "low"}, {"reasoning_effort": "max"}, {"reasoning_effort": "x"}, {"thinking_budget": 64}, {"thinking_budget": 0}, {"x": 1}]"#),
    ("max_thinking_tokens", "[128]"),
    ("thinking_budget", "[128]"),
    ("top_logprobs", "[5, 20, 21]"),
    ("top_k", "[20, 999999]"),
    ("seed", "[5, 18446744073709551615, 18446744073709551616]"),
    ("draft_head", r#"["64k", "full"]"#),
    ("cache_control", r#"["auto", "bypass", "refresh"]"#),
    ("tools", r#"[[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}, "strict": true}}], [{"type": "function", "function": {"name": "f"}}], [{"type": "x"}]]"#),
    ("tool_choice", r#"["auto", "none", "required", {"type": "function", "function": {"name": "f"}}]"#),
    ("stop", r#"["END", ["a", "b"], [5]]"#),
    ("response_format", r#"[{"type": "text"}, {"type": "json_object"}, {"type": 5}, {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}]"#),
    ("output_sampling", r#"[{"temperature": 0.2, "top_k": 4}, {"temperature": 9}, {"x": 1}]"#),
    ("tool_sampling", r#"[{"top_p": 0.4, "presence_penalty": 1}, {"top_k": -1}, {"x": 1}]"#),
    ("think_moe_top_k", "[8, 17, 9999]"),
    ("presence_penalty", "[-2, 1.5]"),
    ("repetition_penalty", "[1.1, 2.5]"),
    ("crucible_loop_passes", "[3, 4, 5, 99]"),
    ("extra_body", r#"[{"top_k": 3}, {"seed": 9}, {"max_tokens": 3}]"#),
    ("thinking", r#"[{"type": "enabled", "budget_tokens": 64}, {"type": "disabled"}]"#),
    ("reasoning", r#"[{"effort": "low"}, {"effort": "x"}]"#),
    ("client_metadata", r#"[{"a": "b"}, {"a": 5}]"#),
    ("not_a_field", "[1]"),
];

/// Bodies with more than two fields, or with two fields that the random pairs can miss.
const COMBINED: &[&str] = &[
    r#"{"model": "m-ablit", "crucible_ablate": false}"#,
    r#"{"model": "m-ablit", "crucible_ablate": true}"#,
    r#"{"model": "m-loop", "crucible_loop": false}"#,
    r#"{"model": "m-loop", "crucible_loop_passes": 1}"#,
    r#"{"model": "m-loop-t1", "crucible_loop_passes": 1}"#,
    r#"{"model": "m-loop-t1", "crucible_loop_passes": 0, "crucible_loop": true}"#,
    r#"{"crucible_loop": false, "crucible_loop_passes": 2}"#,
    r#"{"crucible_loop": false, "crucible_loop_passes": 1}"#,
    r#"{"crucible_loop": true, "crucible_loop_passes": 1}"#,
    r#"{"crucible_loop": true, "crucible_loop_passes": 3}"#,
    r#"{"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "max"}}"#,
    r#"{"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "max"}}"#,
    r#"{"enable_thinking": false, "spec": 3}"#,
    r#"{"enable_thinking": false, "spec": -3}"#,
    r#"{"enable_thinking": false, "temperature": 0}"#,
    r#"{"draft_head": "full", "draft_adapt": 1}"#,
    r#"{"max_tokens": 5, "max_completion_tokens": 5}"#,
    r#"{"max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": 3}"#,
    r#"{"max_tokens": 1, "logprobs": true, "stream": true}"#,
    r#"{"max_tokens": 1, "logprobs": true, "response_format": {"type": "json_object"}}"#,
    r#"{"max_tokens": 1, "logprobs": true, "think_moe_alpha_norm": true, "response_format": {"type": "json_object"}}"#,
    r#"{"think_moe_top_k": 8, "think_moe_alpha_norm": true}"#,
    r#"{"think_moe_top_k": 8, "think_moe_alpha_norm": 1}"#,
    r#"{"seed": 18446744073709551615, "n": 3}"#,
    r#"{"tools": [{"type": "function", "function": {"name": "f", "strict": true}}], "tool_choice": "none", "stop": "END"}"#,
    r#"{"tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "required", "parallel_tool_calls": false}"#,
    r#"{"tools": [{"type": "function", "function": {"name": "f"}}], "response_format": {"type": "json_object"}}"#,
    r#"{"tool_choice": "none", "response_format": {"type": "json_object"}}"#,
];

fn json(text: &str) -> Value {
    pyjson::loads(text).unwrap()
}

fn cases() -> Vec<(&'static str, Value)> {
    let common = json(COMMON);
    let mut out = vec![];
    for field in REQUEST_FIELDS {
        // A null seed gives a random one.
        let values = common.as_list().unwrap().iter().filter(|v| field != "seed" || !v.is_null());
        out.extend(values.map(|v| (field, v.clone())));
    }
    for &(field, values) in VALUES {
        out.extend(json(values).as_list().unwrap().iter().map(|v| (field, v.clone())));
    }
    out
}

/// (name, options, recipe) of servers that take each family and option branch.
fn setups() -> Vec<Setup> {
    let plain = ValidateOptions { model_aliases: vec!["alias".into()], ..ValidateOptions::new("m") };
    let nemochonk = ValidateOptions {
        call_form: Some("nemochonk".into()),
        default_thinking: true,
        vocab: 262_144,
        choices: Some(ChoiceLimit { streams: 4 }),
        defaults: ServerDefaults {
            temperature: 1.0,
            max_tokens: MaxDefault::All,
            spec: 5,
            max_spec: 5,
            sampled_spec_cap: Some(3),
            ..Default::default()
        },
        ..plain.clone()
    };
    let vendor = ValidateOptions {
        default_thinking: true,
        defaults: ServerDefaults {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            max_tokens: MaxDefault::All,
            greedy_penalties: Some([0.0, 0.25, 1.0]),
            presence_penalty: 0.5,
            non_thinking: Some(Box::new(ServerDefaults {
                temperature: 0.7,
                presence_penalty: 1.5,
                max_spec: 0,
                spec: 0,
                ..Default::default()
            })),
            output_sampling_preset: "vendor-non-thinking".into(),
            ..Default::default()
        },
        ablated_names: Some(vec!["old-ablated".into()]),
        ablate_available: true,
        looped_names: Some(vec!["old-looped".into()]),
        loop_available: true,
        choices: Some(ChoiceLimit { streams: 64 }),
        ..plain.clone()
    };
    let limited = ValidateOptions { loop_max_passes: 3, loop_pass_banks: 1, ..vendor.clone() };
    let unstructured = ValidateOptions {
        structured: false,
        render_strict: false,
        allow_numeric_reasoning_effort: true,
        call_form: Some("deepseekv41".into()),
        format_field: "text.format".into(),
        ..plain.clone()
    };
    let nemochonk_unstructured = ValidateOptions { structured: false, ..nemochonk.clone() };
    let recipe = crate::canon::test_recipe;
    vec![
        ("plain", plain, None),
        ("nemochonk", nemochonk, recipe("nemochonk")),
        ("vendor", vendor, recipe("synthetic_matrix")),
        ("limited", limited, recipe("qwen4_moe")),
        ("unstructured", unstructured, None),
        ("nemochonk-unstructured", nemochonk_unstructured, None),
    ]
}

/// (name, options, recipe).
type Setup = (&'static str, ValidateOptions, Option<Recipe>);

fn check(kind: &str, setup: &Setup, body: &Value) -> String {
    match validate_with_recipe(body, kind, &setup.1, setup.2.as_ref()) {
        Ok((request, rules)) => format!("{request:?} {rules:?}\n"),
        Err(e) => format!("error {e:?}\n"),
    }
}

fn run(kind: &str, setup: &Setup, changes: &[(&str, &Value)]) -> String {
    let base = if kind == "chat" {
        r#"{"seed": 7, "messages": [{"role": "user", "content": "hi"}]}"#
    } else {
        r#"{"seed": 7, "prompt": "a"}"#
    };
    let Value::Dict(mut body) = json(base) else { unreachable!("the base body is an object") };
    let mut label = String::new();
    for (field, value) in changes {
        body.insert((*field).into(), (*value).clone());
        label += &format!("{field}={} ", pyjson::dumps(value));
    }
    format!("{label}=> {}", check(kind, setup, &Value::Dict(body)))
}

fn section(kind: &str, setup: &Setup, cases: &[(&'static str, Value)]) -> String {
    let mut out = check(kind, setup, &Value::List(vec![])) + &run(kind, setup, &[]);
    for body in COMBINED {
        let body = json(body);
        let changes: Vec<_> = body.as_dict().unwrap().iter().map(|(field, value)| (field.as_str(), value)).collect();
        out += &run(kind, setup, &changes);
    }
    for (field, value) in cases {
        out += &run(kind, setup, &[(field, value)]);
    }
    let mut picks = Picks(0x9e37_79b9_7f4a_7c15);
    for _ in 0..PAIRS {
        let (a, b) = (picks.below(cases.len()), picks.below(cases.len()));
        out += &run(kind, setup, &[(cases[a].0, &cases[a].1), (cases[b].0, &cases[b].1)]);
    }
    out
}

const GOLDEN: &[(&str, &str)] = &[
    ("plain-chat", "b8ca448bb0630f92"),
    ("plain-completion", "cc4cbb860215bd3d"),
    ("nemochonk-chat", "943bf36845b566b1"),
    ("nemochonk-completion", "e1d0399b142c8389"),
    ("vendor-chat", "e0156e8d26c0c420"),
    ("vendor-completion", "03777538a622d7a6"),
    ("limited-chat", "7cd967861973d6a9"),
    ("limited-completion", "2f120e73d2b6ace0"),
    ("unstructured-chat", "1c73a16e4931c4ad"),
    ("unstructured-completion", "b89839528635bdbb"),
    ("nemochonk-unstructured-chat", "c644676424ea8194"),
    ("nemochonk-unstructured-completion", "00edd5a413ec6311"),
];

#[test]
fn every_server_setup_keeps_its_requests_and_first_errors() {
    let cases = cases();
    let mut sections = vec![];
    for setup in setups() {
        for kind in ["chat", "completion"] {
            sections.push((format!("{}-{kind}", setup.0), section(kind, &setup, &cases)));
        }
    }
    assert_digests("api", GOLDEN, &sections);
}
