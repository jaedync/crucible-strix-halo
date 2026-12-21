use super::*;
use crate::dict;
use proptest::prelude::*;

#[test]
fn only_nonempty_compatible_recipes_can_enable_canon() {
    let limits = SamplingLimits {
        arch: Some("synthetic_matrix".into()),
        tool_sampling: true,
        tool_sampling_multi: false,
        think_moe_top_k_max: 8,
    };
    for invalid in [
        Recipe::default(),
        Recipe { output: Some(Dict::new()), ..Default::default() },
        Recipe { base: dict! {"temperature" => Value::Null}, ..Default::default() },
        Recipe { tool: Some(dict! {"unknown" => 1}), ..Default::default() },
        Recipe { base: dict! {"top_k" => 501}, ..Default::default() },
        Recipe { routing: Some((9, true)), ..Default::default() },
        Recipe { routing: Some((0, false)), ..Default::default() },
        Recipe { tools_overrides: dict! {"top_p" => 0.5}, ..Default::default() },
    ] {
        assert!(!invalid.valid(500, &limits));
    }
    let (_, fixture) = VERIFIED.iter().find(|(name, _)| *name == "synthetic_matrix").unwrap();
    assert!(fixture().valid(500, &limits));
    assert!(!fixture().valid(500, &SamplingLimits { tool_sampling: false, arch: None, ..limits }));
    assert!(!fixture().valid(500, &SamplingLimits { think_moe_top_k_max: 0, ..limits }));
}

#[test]
fn partial_recipe_blocks_phase_and_wrapper_bypasses_and_preserves_unrelated_controls() {
    let recipe = Recipe { base: dict! {"repetition_penalty" => 1.0}, ..Default::default() };
    let mut controls = dict! {
        "top_k" => 8, "repeat_penalty" => 1.9,
        "output_sampling" => dict! {"repetition_penalty" => 0.9, "top_p" => 0.7},
        "tool_sampling" => dict! {"repetition_penalty" => 1.2},
        "extra_body" => dict! {"repeat_penalty" => 0.8, "repetition_penalty" => 1.3, "seed" => 5},
    };
    let mut changes = vec![];
    recipe.apply(&mut controls, false, &mut changes).unwrap();
    let expected = dict! {
        "top_k" => 8, "repetition_penalty" => 1.0,
        "output_sampling" => dict! {"top_p" => 0.7}, "tool_sampling" => Dict::new(),
        "extra_body" => dict! {"seed" => 5},
    };
    assert!(crucible_chat::value::py_eq(&Value::Dict(controls), &Value::Dict(expected)));
    assert_eq!(
        changes,
        [
            "prime:repetition_penalty",
            "prime:output_sampling",
            "prime:tool_sampling",
            "prime:repeat_penalty",
            "prime:extra_body"
        ]
    );
}

#[test]
fn qwen4_moe_verified_recipe_matches_s1r1_and_unproven_families_stay_unset() {
    let qwen4_limits = SamplingLimits {
        arch: Some("qwen4_moe".into()),
        tool_sampling: true,
        tool_sampling_multi: false,
        think_moe_top_k_max: 32,
    };
    let (_, make) = VERIFIED.iter().find(|(name, _)| *name == "qwen4_moe").expect("qwen4_moe recipe");
    let recipe = make();
    assert!(recipe.valid(248_320, &qwen4_limits));
    assert!(!recipe.valid(248_320, &SamplingLimits { tool_sampling: false, arch: None, ..qwen4_limits }));
    assert!(!recipe.valid(248_320, &SamplingLimits { think_moe_top_k_max: 11, ..qwen4_limits }));

    let mut controls = dict! {
        "temperature" => 1.0,
        "top_p" => 0.9,
        "think_moe_top_k" => 8,
        "think_moe_alpha_norm" => false,
        "extra_body" => dict! {"think_moe_top_k" => 16, "think_moe_alpha_norm" => false, "seed" => 7},
    };
    let mut changes = vec![];
    recipe.apply(&mut controls, true, &mut changes).unwrap();
    let expected = dict! {
        "temperature" => 0.6,
        "top_p" => 0.95,
        "top_k" => 20,
        "min_p" => 0.0,
        "presence_penalty" => 0.0,
        "frequency_penalty" => 0.0,
        "repetition_penalty" => 1.0,
        "output_sampling" => dict! {"temperature" => 0.5, "top_p" => 0.85, "top_k" => 20},
        "tool_sampling" => dict! {"temperature" => 0.15, "top_p" => 0.9, "top_k" => 20, "presence_penalty" => 0.0},
        "think_moe_top_k" => 12,
        "think_moe_alpha_norm" => true,
        "extra_body" => dict! {"seed" => 7},
    };
    assert!(crucible_chat::value::py_eq(&Value::Dict(controls), &Value::Dict(expected)));
    assert!(changes.contains(&"prime:think_moe_top_k".to_string()));
    assert!(changes.contains(&"prime:think_moe_alpha_norm".to_string()));
    assert!(changes.contains(&"prime:output_sampling".to_string()));
    assert!(changes.contains(&"prime:tool_sampling".to_string()));

    for unproven in ["glm5_next", "deepseek_v41", "inkling2_loop"] {
        assert!(VERIFIED.iter().all(|(name, _)| *name != unproven), "unproven family {unproven} should stay unset");
    }
}

#[test]
fn qwen4_exp_verified_recipe_matches_s0r1() {
    let flash_limits = SamplingLimits {
        arch: Some("qwen4_exp".into()),
        tool_sampling: true,
        tool_sampling_multi: false,
        think_moe_top_k_max: 32,
    };
    let (_, make) = VERIFIED.iter().find(|(name, _)| *name == "qwen4_exp").expect("qwen4_exp recipe");
    let recipe = make();
    assert!(recipe.valid(248_320, &flash_limits));
    assert!(!recipe.valid(248_320, &SamplingLimits { think_moe_top_k_max: 11, ..flash_limits }));

    let mut controls = dict! {
        "temperature" => 0.2,
        "top_p" => 0.5,
        "think_moe_top_k" => 10,
        "think_moe_alpha_norm" => false,
        "output_sampling" => dict! {"temperature" => 0.4, "min_p" => 0.1},
        "tool_sampling" => dict! {"temperature" => 0.1},
        "extra_body" => dict! {"think_moe_top_k" => 16, "temperature" => 0.3, "seed" => 11},
    };
    let mut changes = vec![];
    recipe.apply(&mut controls, true, &mut changes).unwrap();
    let expected = dict! {
        "temperature" => 1.0,
        "top_p" => 0.95,
        "top_k" => 20,
        "min_p" => 0.0,
        "presence_penalty" => 0.0,
        "frequency_penalty" => 0.0,
        "repetition_penalty" => 1.0,
        "output_sampling" => Dict::new(),
        "tool_sampling" => Dict::new(),
        "think_moe_top_k" => 12,
        "think_moe_alpha_norm" => true,
        "extra_body" => dict! {"seed" => 11},
    };
    assert!(crucible_chat::value::py_eq(&Value::Dict(controls), &Value::Dict(expected)));
    assert!(changes.contains(&"prime:think_moe_top_k".to_string()));
    assert!(changes.contains(&"prime:think_moe_alpha_norm".to_string()));
    assert!(changes.contains(&"prime:temperature".to_string()));
    assert!(changes.contains(&"prime:output_sampling".to_string()));
    assert!(changes.contains(&"prime:tool_sampling".to_string()));
}

#[test]
fn nemochonk_prime_recipe_sets_routing_only_and_preserves_caller_sampling() {
    let nemo_limits = SamplingLimits {
        arch: Some("nemochonk".into()),
        tool_sampling: true,
        tool_sampling_multi: true,
        think_moe_top_k_max: 32,
    };
    let (_, make) = VERIFIED.iter().find(|(name, _)| *name == "nemochonk").expect("nemochonk recipe");
    let recipe = make();
    assert!(recipe.valid(262_144, &nemo_limits));
    assert!(recipe.valid(262_144, &SamplingLimits { tool_sampling: false, ..nemo_limits.clone() }));
    assert!(!recipe.valid(262_144, &SamplingLimits { think_moe_top_k_max: 13, ..nemo_limits }));

    let mut controls = dict! {
        "temperature" => 0.7,
        "top_p" => 0.9,
        "think_moe_top_k" => 10,
        "think_moe_alpha_norm" => true,
        "output_sampling" => dict! {"temperature" => 0.3},
        "extra_body" => dict! {"think_moe_top_k" => 8, "think_moe_alpha_norm" => true, "seed" => 19},
    };
    let mut changes = vec![];
    recipe.apply(&mut controls, true, &mut changes).unwrap();
    let expected = dict! {
        "temperature" => 0.7,
        "top_p" => 0.9,
        "think_moe_top_k" => 14,
        "think_moe_alpha_norm" => false,
        "output_sampling" => dict! {"temperature" => 0.3},
        "extra_body" => dict! {"seed" => 19},
    };
    assert!(crucible_chat::value::py_eq(&Value::Dict(controls), &Value::Dict(expected)));
    assert_eq!(changes, ["prime:think_moe_top_k", "prime:think_moe_alpha_norm", "prime:extra_body"]);
}

#[test]
fn verified_accepts_multi_token_tool_delimiters_only_when_engine_supports_multi() {
    use crate::traits::{Backend, JobRef, Tokenizer};
    struct FakeMultiBackend;
    impl Backend for FakeMultiBackend {
        fn submit(&self, _ids: &[i64], _req: &Request, _opts: &Dict) -> crate::error::Res<JobRef> {
            unreachable!()
        }
        fn output_sampling_ready(&self) -> bool {
            true
        }
        fn model_info_vocab(&self) -> i64 {
            500
        }
    }
    struct FakeMultiTok;
    impl Tokenizer for FakeMultiTok {
        fn has(&self, name: &str) -> bool {
            matches!(name, "think_end_id" | "tool_start_id" | "tool_end_id" | "tool_start_ids" | "tool_end_ids")
        }
        fn flag(&self, _name: &str) -> bool {
            false
        }
        fn encode(&self, _r: &Request) -> crate::error::Res<Vec<i64>> {
            unreachable!()
        }
        fn encode_images(&self, _r: &Request) -> crate::error::Res<(Vec<i64>, Vec<i64>)> {
            unreachable!()
        }
        fn render_chat(&self, _r: &Request) -> crate::error::Res<String> {
            unreachable!()
        }
        fn stream(&self) -> crate::error::Res<crate::traits::StreamState> {
            unreachable!()
        }
        fn step(&self, _s: &crate::traits::StreamState, _t: i64) -> crate::error::Res<String> {
            unreachable!()
        }
        fn decode(&self, _ids: &[i64]) -> crate::error::Res<String> {
            unreachable!()
        }
        fn think_end_id(&self) -> Value {
            Value::Int(10)
        }
        fn tool_start_ids(&self) -> Value {
            Value::List(vec![Value::Int(20), Value::Int(21)])
        }
        fn tool_end_ids(&self) -> Value {
            Value::List(vec![Value::Int(20), Value::Int(22)])
        }
    }
    let no_multi = SamplingLimits {
        arch: Some("synthetic_matrix".into()),
        tool_sampling: true,
        tool_sampling_multi: false,
        think_moe_top_k_max: 8,
    };
    let with_multi = SamplingLimits { tool_sampling_multi: true, ..no_multi.clone() };
    assert!(verified(&no_multi, &FakeMultiBackend, &FakeMultiTok).is_none());
    assert!(verified(&with_multi, &FakeMultiBackend, &FakeMultiTok).is_some());
}

proptest! {
    #[test]
    fn canon_overrides_are_idempotent(tools in any::<bool>(), seed in any::<u64>(), t in 0.0..=2.0) {
        let recipe = VERIFIED.iter().find(|(name, _)| *name == "synthetic_matrix").unwrap().1();
        let mut body = dict! {
            "temperature" => t, "repeat_penalty" => t,
            "extra_body" => dict! {"temperature" => t, "seed" => seed, "think_moe_top_k" => 3},
            "output_sampling" => dict! {"temperature" => t}, "tool_sampling" => dict! {"temperature" => t},
        };
        recipe.apply(&mut body, tools, &mut vec![]).unwrap();
        let expected = Value::Dict(dict! {
            "temperature" => if tools { 0.3 } else { 0.4 }, "repetition_penalty" => 1.0,
            "output_sampling" => dict! {"temperature" => if tools { 0.3 } else { 0.2 }},
            "tool_sampling" => dict! {"temperature" => if tools { 0.3 } else { 0.1 }},
            "think_moe_top_k" => 5, "think_moe_alpha_norm" => true, "extra_body" => dict! {"seed" => seed},
        });
        prop_assert!(crucible_chat::value::py_eq(&Value::Dict(body.clone()), &expected));
        recipe.apply(&mut body, tools, &mut vec![]).unwrap();
        prop_assert!(crucible_chat::value::py_eq(&Value::Dict(body), &expected));
    }

    #[test]
    fn recipe_needs_valid_routing_and_sampling(k in -1i64..35, limit in 0i64..33, bits in any::<u64>()) {
        let temp = f64::from_bits(bits);
        let recipe =
            Recipe { routing: Some((k, true)), base: dict! {"temperature" => temp}, ..Recipe::default() };
        let limits = SamplingLimits { think_moe_top_k_max: limit, ..Default::default() };
        prop_assert_eq!(recipe.valid(256, &limits), (1..=limit).contains(&k) && (0.0..=2.0).contains(&temp));
    }
}
