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
