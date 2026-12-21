//! Matrix at the HTTP boundary. The fake engine also validates the final generation payload.
use super::*;

const ROUTES: [&str; 4] = [CHAT, "/v1/completions", RESPONSES_PATH, MESSAGES_PATH];
const SUFFIXES: [&str; 8] =
    ["", "-ablit", "-loop", "-loop-ablit", "-prime", "-prime-ablit", "-prime-loop", "-prime-loop-ablit"];

fn call(mask: u8, path: &str, suffix: &str, extra: &str) -> Trace {
    let fields = match path {
        "/v1/completions" => r#""prompt":"hi","max_tokens":8"#,
        RESPONSES_PATH => r#""input":"hi","max_output_tokens":8"#,
        _ => r#""messages":[{"role":"user","content":"hi"}],"max_tokens":8"#,
    };
    let body = json(&format!(r#"{{"model":"crucible{suffix}",{fields}{extra}}}"#));
    exchange(path, &body, false, &["ok"], "phase_matrix", 0, mask)
}

fn submitted(trace: &Trace) -> Value {
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    assert_eq!(trace.submissions.len(), 1);
    json(&trace.submissions[0].1).get("request").unwrap().clone()
}

#[test]
fn advertised_ids_and_capabilities_match_the_loaded_modes() {
    for mask in 0..8 {
        let trace = exchange("/v1/models", &Value::Null, false, &[], "phase_matrix", 0, mask);
        assert_eq!(trace.status, [200]);
        let reply = json(&trace.writes.concat());
        let data = reply.get("data").unwrap().as_list().unwrap();
        let expected = (0..8).filter(|bits| bits & !mask == 0).collect::<Vec<_>>();
        assert_eq!(data.len(), expected.len());
        for (entry, bits) in data.iter().zip(expected) {
            let suffix = SUFFIXES[bits as usize];
            assert_eq!(entry.get("id").unwrap().as_str().unwrap(), format!("crucible{suffix}"));
            let active: Vec<Value> = suffix.split('-').skip(1).map(Value::str).collect();
            let caps = Value::Dict(dict! {
                "phase_sampling" => true, "think_moe_top_k" => true, "vision" => false,
                "prime" => mask & 4 != 0, "canon" => mask & 4 != 0, "loop" => mask & 2 != 0, "ablate" => mask & 1 != 0,
                "active_modifiers" => active,
            });
            assert!(crucible_chat::value::py_eq(entry.get("capabilities").expect("capabilities"), &caps), "{entry:?}");
        }
    }
}

#[test]
fn every_route_checks_every_capability_mask_and_suffix_set() {
    for path in ROUTES {
        for mask in 0..8 {
            for (bits, suffix) in SUFFIXES.iter().enumerate() {
                let trace = call(mask, path, suffix, r#", "temperature":1.5"#);
                if bits & !usize::from(mask) != 0 {
                    assert_eq!(trace.status, [400], "{path} {mask} {suffix}");
                    assert!(trace.submissions.is_empty());
                    continue;
                }
                let req = submitted(&trace);
                assert!(matches!(req.get("ablate"), Some(Value::Bool(a)) if *a == (bits & 1 != 0)));
                assert!(matches!(req.get("loop_passes"), Some(Value::Int(n)) if *n == (bits & 2) as i64));
                let expected = if bits & 4 != 0 { 0.4 } else { 1.5 };
                assert!(matches!(req.get("temperature"), Some(Value::Float(v)) if *v == expected));
                assert_eq!(trace.adapted.len(), usize::from(bits != 0));
            }
        }
    }
}

#[test]
fn invalid_orders_repeats_and_explicit_conflicts_never_submit() {
    for path in ROUTES {
        for suffix in [
            "-loop-prime",
            "-ablit-prime",
            "-loop-canon",
            "-ablit-canon",
            "-ablit-loop",
            "-prime-ablit-loop",
            "-loop-prime-ablit",
            "-loop-ablit-prime",
            "-ablit-prime-loop",
            "-ablit-loop-prime",
            "-canon-ablit-loop",
            "-loop-canon-ablit",
            "-loop-ablit-canon",
            "-ablit-canon-loop",
            "-ablit-loop-canon",
            "-prime-prime",
            "-prime-canon",
            "-canon-prime",
            "-canon-canon",
            "-loop-loop",
            "-ablit-ablit",
            "-prime-looped",
            "-canon-looped",
            "-loop-t0",
            "-loop-t5",
            "-loop-t01",
            "-loop-ablit-t2",
        ] {
            for mask in 0..8 {
                let trace = call(mask, path, suffix, "");
                assert_eq!(trace.status, [400], "{path} {mask} {suffix}");
                assert!(trace.submissions.is_empty());
            }
        }
        for key in ["crucible_ablate", "crucible_loop"] {
            let trace = call(7, path, "-prime-loop-ablit", &format!(r#", "{key}":false"#));
            assert_eq!(trace.status, [400]);
            assert!(trace.writes.concat().contains(key));
            assert!(trace.submissions.is_empty());
        }
    }
}

#[test]
fn legacy_and_explicit_counts_route_but_stay_out_of_discovery() {
    for path in ROUTES {
        for (suffix, ablate, count) in [
            ("-abliterated", true, 0),
            ("-looped", false, 2),
            ("-abliterated-looped", true, 2),
            ("-loop-t2", false, 2),
            ("-looped-t3", false, 3),
            ("-prime-loop-t4-ablit", true, 4),
            ("-canon", false, 0),
            ("-canon-ablit", true, 0),
            ("-canon-loop", false, 2),
            ("-canon-loop-t4-ablit", true, 4),
            ("-loop-t1", false, 0),
            ("-abliterated-looped-t2", true, 2),
        ] {
            let trace = call(7, path, suffix, "");
            let req = submitted(&trace);
            assert!(matches!(req.get("ablate"), Some(Value::Bool(a)) if *a == ablate));
            assert!(matches!(req.get("loop_passes"), Some(Value::Int(n)) if *n == count));
            if suffix.starts_with("-canon") || suffix.starts_with("-prime") {
                assert!(matches!(req.get("temperature"), Some(Value::Float(v)) if *v == 0.4), "{suffix}");
                assert!(matches!(req.get("think_moe_top_k"), Some(Value::Int(5))), "{suffix}");
                assert!(trace.adapted[0].contains("prime:think_moe_top_k"), "{suffix}: {:?}", trace.adapted);
            }
            assert_eq!(call(0, path, suffix, "").status, [400]);
        }
        let req = submitted(&call(7, path, "-loop-ablit", r#", "crucible_loop_passes":3"#));
        assert!(matches!(req.get("loop_passes"), Some(Value::Int(3))));
        // Either body field suppresses the suffix default, including an explicit -tN.
        let req = submitted(&call(7, path, "-loop-t4", r#", "crucible_loop":true"#));
        assert!(matches!(req.get("loop_passes"), Some(Value::Int(2))));
    }
}

#[test]
fn prime_tool_patch_requires_a_nonempty_list_and_valid_delimiters() {
    let trace = call(
        7,
        CHAT,
        "-prime",
        r#", "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}]"#,
    );
    let req = submitted(&trace);
    assert!(trace.adapted[0].contains("prime:tools:temperature"));
    for phase in [&req, req.get("output_sampling").unwrap(), req.get("tool_sampling").unwrap()] {
        assert!(matches!(phase.get("temperature"), Some(Value::Float(t)) if *t == 0.3));
    }
    let empty = call(7, CHAT, "-prime", r#", "tools":[]"#);
    assert!(matches!(submitted(&empty).get("temperature"), Some(Value::Float(t)) if *t == 0.4));
    assert!(!empty.adapted[0].contains("prime:tools:"));
    let body = json(r#"{"model":"crucible-prime","messages":[{"role":"user","content":"hi"}]}"#);
    let trace = exchange(CHAT, &body, false, &[], "phase_missing", 0, 7);
    assert_eq!(trace.status, [400]);
    assert!(trace.submissions.is_empty());
}

#[test]
fn prime_rejects_invalid_phase_shapes_instead_of_hiding_them() {
    for extra in [
        r#", "output_sampling":[]"#,
        r#", "tool_sampling":{"unknown":true}"#,
        r#", "extra_body":{"tool_sampling":{}}"#,
        r#", "extra_body":{"output_sampling":{}}"#,
    ] {
        let trace = call(7, CHAT, "-prime", extra);
        assert_eq!(trace.status, [400]);
        assert!(trace.submissions.is_empty());
    }
}

#[test]
fn prime_overrides_after_dialect_conversion_and_audits_json_and_sse() {
    for path in ROUTES {
        for stream in [false, true] {
            let extra = format!(
                r#", "stream":{stream}, "temperature":1.9, "top_k":7,
                "extra_body":{{"temperature":1.2,"repeat_penalty":1.3,"think_moe_top_k":2}},
                "output_sampling":{{"temperature":1.7,"top_k":42}}, "tool_sampling":{{"temperature":1.8}},
                "think_moe_top_k":3, "think_moe_alpha_norm":false"#
            );
            let trace = call(7, path, "-prime-loop-ablit", &extra);
            let req = submitted(&trace);
            for (phase, expected) in [("output_sampling", 0.2), ("tool_sampling", 0.1)] {
                let patch = req.get(phase).unwrap();
                assert!(matches!(patch.get("temperature"), Some(Value::Float(t)) if *t == expected));
                assert!(matches!(patch.get("top_k"), Some(Value::Int(7))));
            }
            assert!(matches!(req.get("think_moe_top_k"), Some(Value::Int(5))));
            assert!(matches!(req.get("think_moe_alpha_norm"), Some(Value::Bool(true))));
            assert!(matches!(req.get("repetition_penalty"), Some(Value::Float(1.0))));
            assert_eq!(trace.adapted.len(), 1);
            let header = &trace.adapted[0];
            for name in [
                "set:crucible_ablate",
                "set:crucible_loop_passes=2",
                "prime:temperature",
                "prime:output_sampling",
                "prime:tool_sampling",
                "prime:think_moe_top_k",
                "prime:extra_body",
            ] {
                assert!(header.split(", ").any(|s| s == name), "{header}");
            }
            assert!(trace.logs.iter().any(|s| s.contains(header)));
        }
    }
}
