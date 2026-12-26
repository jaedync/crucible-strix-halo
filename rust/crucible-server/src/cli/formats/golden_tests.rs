//! Pins the parsed fields and the first error of each checkpoint config parser.
//!
//! Each parser reads small configs with one or two changed fields. Two changed fields show which check runs first.
use super::*;
use crate::testkit::{assert_digests, Picks, TestDir};
use crucible_chat::{pyjson, Dict, Value};
use std::path::Path;

/// Values that each field gets: small numbers, limits and wrong types.
const COMMON: &str = r#"[null, true, -1, 0, 1, 2, 3, 7, 30, 64, 9999, 2147483520, 2147483648, 99999999999999999999, 0.5, "x", [], {}]"#;
const PAIRS: usize = 1500;

struct Parser {
    name: &'static str,
    parse: fn(&Path) -> String,
    /// Configs that the changes start from.
    bases: &'static [&'static str],
    /// Dotted paths that get the common values.
    fields: &'static [&'static str],
    /// (dotted path, JSON list of values).
    values: &'static [(&'static str, &'static str)],
}

fn show<T: std::fmt::Debug>(result: Result<T, String>) -> String {
    match result {
        Ok(config) => format!("{config:?}"),
        Err(text) => format!("error {text}"),
    }
}

const LAYER_LISTS: &str = r#"[[0], [0, 1, 2], [2], [3, 1, 0], [0, 0, 1], [9], [-1], ["a"], [0, 1, 2, 3], "x"]"#;
const EOS: &str = r#"[[1, 2], [1, 999999], [-1], ["a"], 5, -5, 999999]"#;
const QUANT: &str = r#"[{"quant_method": "exl3"}, {"quant_method": "fp8"}, {"quant_method": "awq"}, {"quant_method": 4}, {"quant_method": "exl3", "codebook": "mul1", "head_bits": 6}, {"quant_method": "exl3", "codebook": "other", "head_bits": 99}, {"quant_method": "exl3", "head_bits": 9}, {"quant_method": "exl3", "vision_bits": 16}, {"quant_method": "exl3", "mtp_bits": 17}, {"quant_method": "exl3", "mtp_bits": 4.5}, {"quant_method": "exl3", "mtp_bits": "x"}, {"quant_method": "exl3", "vision_bits": null}]"#;

const PARSERS: [Parser; 5] = [
    Parser {
        name: "qwen4_dense",
        parse: |dir| show(qwen4_dense_config(dir)),
        bases: &[
            r#"{"model_type": "qwen4"}"#,
            r#"{"model_type": "qwen4_text", "num_hidden_layers": 4}"#,
            r#"{"model_type": "qwen4", "text_config": {"model_type": "qwen4_text", "num_hidden_layers": 4, "rope_parameters": {"rope_theta": 10000}}}"#,
        ],
        fields: &[
            "model_type", "text_config", "text_config.model_type", "num_experts", "text_config.num_experts", "ple_layer_ids",
            "text_config.ple_layer_ids", "text_config.vocab_size", "text_config.hidden_size", "text_config.num_hidden_layers",
            "text_config.intermediate_size", "text_config.hc_count", "text_config.hc_lowrank",
            "text_config.num_attention_heads", "text_config.num_key_value_heads", "text_config.head_dim",
            "text_config.linear_num_key_heads", "text_config.linear_num_value_heads", "text_config.linear_key_head_dim",
            "text_config.linear_value_head_dim", "text_config.linear_conv_kernel_dim", "text_config.max_position_embeddings",
            "text_config.indexer_n_heads", "text_config.indexer_kv_heads", "text_config.indexer_head_dim",
            "text_config.indexer_budget", "text_config.indexer_compress_ratio", "text_config.rope_parameters",
            "text_config.rope_theta", "text_config.rope_parameters.rope_theta", "text_config.partial_rotary_factor",
            "text_config.rope_parameters.partial_rotary_factor", "text_config.hidden_act", "text_config.output_gate_type",
            "text_config.layer_types", "text_config.full_attention_interval", "hidden_size", "num_hidden_layers",
        ],
        values: &[
            ("model_type", r#"["qwen4", "qwen4_text", "qwen4_moe"]"#),
            ("text_config.model_type", r#"["qwen4", "qwen4_moe"]"#),
            ("text_config.rope_theta", r#"[1e39, 1000000]"#),
            ("text_config.partial_rotary_factor", r#"[0.01, 0.3, 1.5]"#),
            ("text_config.output_gate_type", r#"["sigmoid", "silu", "gelu"]"#),
            ("text_config.hidden_act", r#"["sigmoid", "gelu"]"#),
            ("text_config.hidden_size", "[1073741824]"),
            ("text_config.linear_key_head_dim", "[100000000]"),
            ("text_config.linear_value_head_dim", "[60000000, 100000000]"),
            ("text_config.head_dim", "[100000000, 1073741760]"),
            ("text_config.indexer_head_dim", "[1073741760]"),
            ("text_config.layer_types", r#"[["linear_attention", "full_attention", "indexed_attention", "linear_attention"], ["linear_attention", "x", "x", "x"], ["linear_attention"], [1, 2, 3, 4]]"#),
        ],
    },
    Parser {
        name: "inkling2",
        parse: |dir| show(inkling2_config(dir)),
        bases: &[
            r#"{"model_type": "inkling2_loop"}"#,
            r#"{"model_type": "inkling2_loop", "num_hidden_layers": 4, "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 2}}"#,
            r#"{"model_type": "inkling2_loop", "text_config": {"num_hidden_layers": 4, "loop_config": {"core_start": 1, "core_end": 3}}, "mtp_config": {}}"#,
        ],
        fields: &[
            "model_type", "text_config", "text_config.model_type", "text_config.hidden_size", "text_config.num_hidden_layers",
            "text_config.num_key_value_heads", "text_config.head_dim", "text_config.sliding_window_size",
            "text_config.sconv_kernel_size", "text_config.model_max_length", "text_config.loop_config",
            "text_config.loop_config.core_start", "text_config.loop_config.core_end", "text_config.loop_config.num_passes",
            "text_config.local_layer_ids", "mtp_config", "mtp_config.num_hidden_layers", "mtp_config.num_key_value_heads",
            "mtp_config.head_dim", "mtp_config.sliding_window_size", "mtp_config.block_size", "mtp_config.local_layer_ids",
            "num_hidden_layers", "hidden_size",
        ],
        values: &[
            ("text_config.model_type", r#"["inkling2_loop", "inkling2_loop_text"]"#),
            ("text_config.local_layer_ids", LAYER_LISTS),
            ("mtp_config.local_layer_ids", LAYER_LISTS),
        ],
    },
    Parser {
        name: "muse_glimmer",
        parse: |dir| show(muse_glimmer_config(dir)),
        bases: &[
            r#"{"model_type": "muse_glimmer"}"#,
            r#"{"model_type": "other", "text_config": {"model_type": "muse_glimmer_text"}}"#,
        ],
        fields: &[
            "model_type", "text_config", "text_config.model_type", "text_config.hidden_size", "text_config.intermediate_size",
            "text_config.num_hidden_layers", "text_config.num_attention_heads", "text_config.num_key_value_heads",
            "text_config.head_dim", "text_config.vocab_size", "text_config.sliding_window",
            "text_config.max_position_embeddings", "text_config.layer_types", "hidden_size",
        ],
        values: &[
            ("text_config.model_type", r#"["muse_glimmer", "muse_glimmer_text"]"#),
            ("text_config.layer_types", r#"[["full_attention", "sliding_attention", "full_attention"]]"#),
        ],
    },
    Parser {
        name: "glm5next",
        parse: |dir| show(glm5next_config(dir)),
        bases: &[
            r#"{"model_type": "glm5_next"}"#,
            r#"{"model_type": "glm5_next_text", "num_hidden_layers": 4, "first_k_dense_replace": 1, "vision_config": {}}"#,
            r#"{"model_type": "glm5_next", "text_config": {"num_hidden_layers": 4, "first_k_dense_replace": 1, "layer_types": ["linear_attention", "linear_attention", "deepseek_sparse_attention", "linear_attention"], "linear_attn_config": {"kda_layers": [0, 1, 3], "full_attn_layers": [2]}}, "quantization_config": {"quant_method": "exl3"}, "vision_config": {"model_type": "glm5_next_vision"}}"#,
            r#"{"model_type": "glm5_next", "text_config": {"mhc": false}}"#,
        ],
        fields: &[
            "model_type", "text_config", "text_config.model_type", "text_config.hidden_size", "text_config.num_hidden_layers",
            "text_config.first_k_dense_replace", "text_config.kv_lora_rank", "text_config.q_lora_rank",
            "text_config.num_attention_heads", "text_config.v_head_dim", "text_config.intermediate_size",
            "text_config.moe_intermediate_size", "text_config.qk_head_dim", "text_config.qk_nope_head_dim",
            "text_config.qk_rope_head_dim", "text_config.mla_use_nope", "text_config.index_n_heads",
            "text_config.index_head_dim", "text_config.index_kpool", "text_config.index_kpool_compress",
            "text_config.index_kpool_always_select_tail", "text_config.index_topk",
            "text_config.index_share_for_mtp_iteration", "text_config.mhc", "text_config.hc_mult",
            "text_config.hc_sinkhorn_iters", "text_config.n_routed_experts", "text_config.num_experts_per_tok",
            "text_config.n_shared_experts", "text_config.num_nextn_predict_layers", "text_config.max_position_embeddings",
            "text_config.vocab_size", "text_config.hidden_act", "text_config.scoring_func", "text_config.topk_method",
            "text_config.linear_attn_config", "text_config.linear_attn_config.num_heads",
            "text_config.linear_attn_config.head_dim", "text_config.linear_attn_config.short_conv_kernel_size",
            "text_config.linear_attn_config.kda_layers", "text_config.linear_attn_config.full_attn_layers",
            "text_config.layer_types", "text_config.indexer_types", "text_config.mlp_layer_types", "text_config.eos_token_id",
            "eos_token_id", "quantization_config", "vision_config", "vision_config.model_type", "vision_config.hidden_act",
            "vision_config.depth", "vision_config.hidden_size", "vision_config.intermediate_size", "vision_config.num_heads",
            "vision_config.image_size", "vision_config.patch_size", "vision_config.in_channels",
            "vision_config.temporal_patch_size", "vision_config.spatial_merge_size", "vision_config.out_hidden_size",
            "vision_config.projection_intermediate_size", "hidden_size", "num_hidden_layers",
        ],
        values: &[
            ("text_config.model_type", r#"["glm5_next", "glm5_next_text"]"#),
            ("text_config.num_hidden_layers", "[128, 200]"),
            ("text_config.mhc", "[false]"),
            ("text_config.mla_use_nope", "[false]"),
            ("text_config.qk_nope_head_dim", "[256, 192]"),
            ("text_config.hidden_act", r#"["silu"]"#),
            ("text_config.scoring_func", r#"["sigmoid"]"#),
            ("text_config.topk_method", r#"["noaux_tc"]"#),
            ("text_config.linear_attn_config.kda_layers", LAYER_LISTS),
            ("text_config.linear_attn_config.full_attn_layers", LAYER_LISTS),
            ("text_config.layer_types", r#"[["linear_attention", "deepseek_sparse_attention", "linear_attention", "linear_attention"], ["linear_attention", "x", "x", "x"], ["linear_attention"]]"#),
            ("text_config.indexer_types", r#"[["full", "full", "full", "full"], ["full", "x", "full", "full"], ["full"]]"#),
            ("text_config.mlp_layer_types", r#"[["dense", "sparse", "sparse", "sparse"], ["dense", "dense", "sparse", "sparse"], ["dense", "x", "x", "x"], ["dense"]]"#),
            ("text_config.eos_token_id", EOS),
            ("eos_token_id", EOS),
            ("quantization_config", QUANT),
            ("vision_config.model_type", r#"["glm5_next_vision"]"#),
            ("vision_config.hidden_act", r#"["silu", "gelu"]"#),
        ],
    },
    Parser {
        name: "deepseekv41",
        parse: |dir| show(deepseekv41_config(dir)),
        bases: &[
            r#"{"model_type": "deepseek_v41"}"#,
            r#"{"model_type": "deepseek_v41_text", "num_hidden_layers": 4, "vision_config": {}}"#,
            r#"{"model_type": "deepseek_v41", "text_config": {"num_hidden_layers": 4, "compress_ratios": [0, 4, 4, 8], "kv_source_layer_ids": [1, 3], "engram_layer_ids": [1]}, "quantization_config": {"quant_method": "exl3"}, "vision_config": {"model_type": "deepseek_v41_vision"}}"#,
        ],
        fields: &[
            "model_type", "text_config", "text_config.model_type", "text_config.hidden_size", "text_config.num_hidden_layers",
            "text_config.num_attention_heads", "text_config.head_dim", "text_config.q_lora_rank", "text_config.o_lora_rank",
            "text_config.o_groups", "text_config.qk_rope_head_dim", "text_config.sliding_window", "text_config.index_n_heads",
            "text_config.index_head_dim", "text_config.index_topk", "text_config.candidate_topk_blocks",
            "text_config.candidate_block_size", "text_config.hc_mult", "text_config.hc_sinkhorn_iters",
            "text_config.n_routed_experts", "text_config.num_experts_per_tok", "text_config.n_shared_experts",
            "text_config.moe_intermediate_size", "text_config.num_nextn_predict_layers",
            "text_config.max_position_embeddings", "text_config.vocab_size", "text_config.scoring_func",
            "text_config.topk_method", "text_config.hidden_act", "text_config.compress_ratios",
            "text_config.kv_source_layer_ids", "text_config.index_source_layer_ids", "text_config.engram_layer_ids",
            "text_config.engram_max_ngram_size", "text_config.engram_n_heads", "text_config.engram_head_dim",
            "text_config.engram_compressed_vocab_size", "text_config.eos_token_id", "eos_token_id", "quantization_config",
            "text_config.image_token_id", "image_token_id", "vision_config", "vision_config.model_type",
            "vision_config.num_hidden_layers", "vision_config.hidden_size", "vision_config.num_attention_heads",
            "vision_config.intermediate_size", "vision_config.patch_size", "vision_config.downsample_ratio",
            "vision_config.max_image_tokens", "vision_config.min_pixels", "hidden_size", "num_hidden_layers",
        ],
        values: &[
            ("text_config.model_type", r#"["deepseek_v41", "deepseek_v41_text"]"#),
            ("text_config.scoring_func", r#"["sqrtsoftplus"]"#),
            ("text_config.topk_method", r#"["noaux_tc"]"#),
            ("text_config.hidden_act", r#"["silu"]"#),
            ("text_config.compress_ratios", r#"[[0, 4, 4, 8], [0, 4, 4, 8, 0, 0, 0], [0, 3, 4, 8], [0, 4, 4, 17], [0, 4, 4, -1], [0, 4], ["a"], [0, 0, 0, 0]]"#),
            ("text_config.kv_source_layer_ids", r#"[[1], [1, 2, 3], [3, 1], [1, 1], [0], [9], [-1], ["a"], [0, 1, 2, 3, 4, 5, 6, 7, 8]]"#),
            ("text_config.index_source_layer_ids", r#"[[1, 3], [1, 2, 3], [1], [3, 1], [0, 1, 3], [1, 9], ["a"]]"#),
            ("text_config.engram_layer_ids", r#"[[1], [1, 2], [1, 1], [9], [-1], ["a"]]"#),
            ("text_config.eos_token_id", EOS),
            ("eos_token_id", EOS),
            ("quantization_config", QUANT),
            ("vision_config.model_type", r#"["deepseek_v41_vision"]"#),
        ],
    },
];

fn json(text: &str) -> Value {
    pyjson::loads(text).unwrap()
}

fn cases(parser: &Parser) -> Vec<(&'static str, Value)> {
    let common = json(COMMON);
    let mut out = vec![];
    for &field in parser.fields {
        out.extend(common.as_list().unwrap().iter().map(|v| (field, v.clone())));
    }
    for &(field, values) in parser.values {
        out.extend(json(values).as_list().unwrap().iter().map(|v| (field, v.clone())));
    }
    out
}

fn set(config: &mut Dict, path: &str, value: &Value) {
    let Some((head, rest)) = path.split_once('.') else {
        config.insert(path.into(), value.clone());
        return;
    };
    if !matches!(config.get(head), Some(Value::Dict(_))) {
        config.insert(head.into(), Value::Dict(Dict::new()));
    }
    let Some(Value::Dict(inner)) = config.get_mut(head) else { unreachable!("the line above inserts a dict") };
    set(inner, rest, value);
}

fn run(dir: &TestDir, parser: &Parser, base: &str, changes: &[&(&'static str, Value)]) -> String {
    let Value::Dict(mut config) = json(base) else { panic!("a base config is an object") };
    let mut label = String::new();
    for (path, value) in changes {
        set(&mut config, path, value);
        label += &format!("{path}={} ", pyjson::dumps(value));
    }
    dir.write("config.json", &pyjson::dumps(&Value::Dict(config)));
    format!("{label}=> {}\n", dir.redact(&(parser.parse)(&dir.0)))
}

fn section(dir: &TestDir, parser: &Parser) -> String {
    let mut out = String::new();
    for text in ["", "[]", "{}", r#"{"model_type": 5}"#] {
        dir.write("config.json", text);
        out += &format!("{text} => {}\n", dir.redact(&(parser.parse)(&dir.0)));
    }
    let cases = cases(parser);
    let mut picks = Picks(0x9e37_79b9_7f4a_7c15);
    for base in parser.bases {
        out += &format!("# {base}\n{}", run(dir, parser, base, &[]));
        for case in &cases {
            out += &run(dir, parser, base, &[case]);
        }
        for _ in 0..PAIRS {
            let (a, b) = (picks.below(cases.len()), picks.below(cases.len()));
            out += &run(dir, parser, base, &[&cases[a], &cases[b]]);
        }
    }
    out
}

const GOLDEN: &[(&str, &str)] = &[
    ("qwen4_dense", "0a2c6aaf096e0d74"),
    ("inkling2", "17ac66148c3f0586"),
    ("muse_glimmer", "a0aea05194d514fa"),
    ("glm5next", "e34ed6c594045d4b"),
    ("deepseekv41", "8834c2e6480d1d28"),
];

#[test]
fn every_config_parser_keeps_its_fields_and_first_error() {
    let dir = TestDir::new("formats");
    assert!(qwen4_dense_config(&dir.0).is_err(), "a folder without config.json gives an error");
    let sections: Vec<_> = PARSERS.iter().map(|p| (p.name.to_string(), section(&dir, p))).collect();
    assert_digests("formats", GOLDEN, &sections);
}
