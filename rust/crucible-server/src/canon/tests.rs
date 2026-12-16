use super::*;
use crate::dict;

#[test]
fn only_nonempty_compatible_recipes_can_enable_canon() {
    let limits = SamplingLimits { arch: Some("synthetic_matrix".into()), tool_sampling: true, think_moe_top_k_max: 8 };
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
            "canon:repetition_penalty",
            "canon:output_sampling",
            "canon:tool_sampling",
            "canon:repeat_penalty",
            "canon:extra_body"
        ]
    );
}

#[test]
fn qwen4_moe_verified_recipe_matches_s1r1_and_unproven_families_stay_unset() {
    let qwen4_limits = SamplingLimits { arch: Some("qwen4_moe".into()), tool_sampling: true, think_moe_top_k_max: 32 };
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
    assert!(changes.contains(&"canon:think_moe_top_k".to_string()));
    assert!(changes.contains(&"canon:think_moe_alpha_norm".to_string()));
    assert!(changes.contains(&"canon:output_sampling".to_string()));
    assert!(changes.contains(&"canon:tool_sampling".to_string()));

    for unproven in ["qwen4_exp", "glm5_next", "deepseek_v41", "inkling2_loop"] {
        assert!(VERIFIED.iter().all(|(name, _)| *name != unproven), "unproven family {unproven} should stay unset");
    }
}
