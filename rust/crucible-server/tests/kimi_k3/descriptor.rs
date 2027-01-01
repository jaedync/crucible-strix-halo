//! Layer schedules, geometry bounds and the configuration reader.
use crate::fixture::*;
use crucible_chat::surrogates;
use crucible_server::kimi_k3::config::{parse_config, Descriptor, Variant};
use crucible_server::kimi_k3::geometry::{AttentionKind, Geometry, MlpKind, Schedule};
use crucible_server::kimi_k3::Error;

#[test]
fn the_schedule_comes_from_the_lists() {
    for dsa in [false, true] {
        let g = tiny_geometry(dsa);
        let s = tiny_schedule(&g);
        let global = if dsa { AttentionKind::GatedDsa } else { AttentionKind::GatedMla };
        let want: Vec<_> = (0..9).map(|l| if [3, 7, 8].contains(&l) { global } else { AttentionKind::Kda }).collect();
        assert_eq!(s.attention(), want);
        assert_eq!((s.kda_layers(), s.global_layers(), g.moe_layers()), (6, 3, 8));
    }
    // The published count: 23 groups of three KDA layers and one global layer, then one more global layer.
    let g = published_geometry(true);
    let s = published_schedule(&g);
    assert_eq!((s.kda_layers(), s.global_layers(), g.moe_layers()), (69, 24, 92));
    assert_eq!(s.attention()[91..], [AttentionKind::GatedDsa; 2]);
}

#[test]
fn a_schedule_with_a_gap_a_duplicate_or_a_wrong_index_list_is_refused() {
    let (k3, k31) = (tiny_geometry(false), tiny_geometry(true));
    let build = |kda: &[u32], global: &[u32]| Schedule::build(&k3, kda, global, &[]);
    assert_refuses!(build(&TINY_KDA, &[4, 8]), "layer 9 has no attention kind"); // a stride of four misses the last layer
    assert_refuses!(build(&[1, 2, 3, 5, 6], &TINY_GLOBAL), "layer 7 has no attention kind");
    assert_refuses!(build(&[1, 2, 3, 5, 6, 7, 7], &TINY_GLOBAL), "layer 7 is listed twice");
    assert_refuses!(build(&[1, 2, 3, 4, 5, 6, 7], &TINY_GLOBAL), "layer 4 is listed twice");
    assert_refuses!(build(&[0, 1, 2, 4, 5, 6], &[3, 7, 8]), "layer 0 is not in 1..9"); // zero-based lists
    assert_refuses!(build(&TINY_KDA, &[4, 8, 9, 10]), "layer 10 is not in 1..9");
    assert_refuses!(build(&TINY_KDA, &[4, 8, u32::MAX]), "layer 4294967295 is not in 1..9");
    for dsa in [&[][..], &[4, 8], &[4, 8, 8], &[4, 8, 9, 9]] {
        let built = Schedule::build(&k31, &TINY_KDA, &TINY_GLOBAL, dsa);
        assert_refuses!(built, "the DSA layers must equal the global layers");
    }
    let indexed = Schedule::build(&k3, &TINY_KDA, &TINY_GLOBAL, &TINY_GLOBAL);
    assert_refuses!(indexed, "DSA layers without an index geometry");
    // The order of a list has no meaning.
    let mixed = Schedule::build(&k31, &[7, 6, 5, 3, 2, 1], &[9, 4, 8], &[8, 9, 4]).unwrap();
    assert_eq!(mixed, tiny_schedule(&k31));
}

#[test]
fn a_schedule_matches_only_its_geometry() {
    let (k3, k31) = (tiny_geometry(false), tiny_geometry(true));
    assert_eq!(tiny_schedule(&k3).require_matches(&k3), Ok(()));
    assert_refuses!(tiny_schedule(&k3).require_matches(&k31), "does not match the geometry");
    assert_refuses!(tiny_schedule(&k31).require_matches(&k3), "does not match the geometry");
    assert_refuses!(tiny_schedule(&k3).require_matches(&Geometry { layers: 10, ..k3 }), "does not match the geometry");
    assert_refuses!(tiny_schedule(&k3).require_matches(&Geometry { hidden: 0, ..k3 }), "hidden");
}

#[test]
fn the_mlp_kind_does_not_follow_the_attention_kind() {
    let g = Geometry { first_k_dense: 3, moe_layer_freq: 2, ..tiny_geometry(false) };
    let moe: Vec<u32> = (0..9).filter(|l| g.mlp_kind(*l) == MlpKind::LatentMoe).collect();
    assert_eq!(moe, [4, 6, 8]);
    assert_eq!(g.moe_layers(), 3);
}

#[test]
fn geometry_bounds_name_the_field() {
    for g in [tiny_geometry(false), tiny_geometry(true), published_geometry(false), published_geometry(true)] {
        assert_eq!(g.validate(), Ok(()));
    }
    type Edit = fn(&mut Geometry);
    let broken = |edit: Edit| {
        let mut g = tiny_geometry(true);
        edit(&mut g);
        g.validate()
    };
    let zeroed: [(&str, Edit); 20] = [
        ("hidden", |g| g.hidden = 0),
        ("layers", |g| g.layers = 0),
        ("vocab", |g| g.vocab = 0),
        ("max_positions", |g| g.max_positions = 0),
        ("dense_intermediate", |g| g.dense_intermediate = 0),
        ("moe_layer_freq", |g| g.moe_layer_freq = 0),
        ("attn_res_block", |g| g.attn_res_block = 0),
        ("kda_heads", |g| g.kda_heads = 0),
        ("kda_head_dim", |g| g.kda_head_dim = 0),
        ("kda_conv_taps", |g| g.kda_conv_taps = 0),
        ("mla_heads", |g| g.mla_heads = 0),
        ("q_rank", |g| g.q_rank = 0),
        ("kv_rank", |g| g.kv_rank = 0),
        ("qk_nope_dim", |g| g.qk_nope_dim = 0),
        ("qk_extra_dim", |g| g.qk_extra_dim = 0),
        ("v_dim", |g| g.v_dim = 0),
        ("experts", |g| g.experts = 0),
        ("shared_experts", |g| g.shared_experts = 0),
        ("latent_dim", |g| g.latent_dim = 0),
        ("moe_intermediate", |g| g.moe_intermediate = 0),
    ];
    for (name, edit) in zeroed {
        assert_refuses!(broken(edit), &format!("{name} = 0 is not in 1.."));
    }
    assert_refuses!(broken(|g| g.layers = 4097), "layers = 4097 is not in 1..4096");
    assert_refuses!(broken(|g| g.first_k_dense = 4097), "first_k_dense");
    assert_refuses!(broken(|g| g.hidden = (1 << 24) + 1), "hidden");
    assert_refuses!(broken(|g| g.experts_per_token = 0), "experts_per_token");
    assert_refuses!(broken(|g| g.experts_per_token = 13), "experts_per_token");
    for half in [(0, 4, 5), (2, 0, 5), (2, 4, 0), (0, 0, 5)] {
        let g = Geometry { index_heads: half.0, index_head_dim: half.1, index_topk: half.2, ..tiny_geometry(true) };
        assert_refuses!(g.validate(), "must be all zero or all positive");
    }
    // Each side is in its range and the product is not.
    assert_refuses!(broken(|g| (g.kda_heads, g.kda_head_dim) = (1 << 14, 1 << 13)), "kda_heads x kda_head_dim");
    assert_refuses!(broken(|g| (g.mla_heads, g.v_dim) = (1 << 14, 1 << 13)), "mla_heads x v_dim");
    assert_refuses!(broken(|g| (g.mla_heads, g.qk_nope_dim) = (1 << 14, 1 << 12)), "qk_nope_dim + qk_extra_dim");
    assert_eq!(broken(|g| (g.qk_nope_dim, g.qk_extra_dim) = (1 << 14, 1 << 14)), Ok(())); // a sum, not a product
    assert_refuses!(broken(|g| (g.index_heads, g.index_head_dim) = (1 << 31, 1 << 31)), "index_heads x index_head_dim");
    assert_refuses!(broken(|g| (g.shared_experts, g.moe_intermediate) = (8, 1 << 24)), "shared_experts x");
    assert_refuses!(broken(|g| g.kda_gate_lower_bound = 0.0), "kda_gate_lower_bound");
    assert_refuses!(broken(|g| g.kda_gate_lower_bound = f32::NEG_INFINITY), "kda_gate_lower_bound");
    assert_refuses!(broken(|g| g.kda_gate_lower_bound = f32::NAN), "kda_gate_lower_bound");
    assert_refuses!(broken(|g| g.situ_gate_cap = f32::NAN), "situ_gate_cap");
    assert_refuses!(broken(|g| g.situ_up_cap = 0.0), "situ_up_cap");
    assert_refuses!(broken(|g| g.route_scale = -1.0), "route_scale");
    assert_refuses!(broken(|g| g.rms_eps = f32::INFINITY), "rms_eps");
}

/// A configuration after one change.
fn edited(pro: bool, edit: impl FnOnce(&mut ConfigText)) -> Result<Descriptor, Error> {
    let mut config = tiny_config(pro);
    edit(&mut config);
    parse_config(&config.json())
}

fn with_text(pro: bool, key: &str, value: &str) -> Result<Descriptor, Error> {
    edited(pro, |c| drop(c.text.insert(key.into(), value.into())))
}

fn with_top(pro: bool, key: &str, value: &str) -> Result<Descriptor, Error> {
    edited(pro, |c| drop(c.top.insert(key.into(), value.into())))
}

fn with_linear(key: &str, value: &str) -> Result<Descriptor, Error> {
    edited(false, |c| drop(c.linear.insert(key.into(), value.into())))
}

fn with_dsa(key: &str, value: &str) -> Result<Descriptor, Error> {
    edited(true, |c| drop(c.dsa.insert(key.into(), value.into())))
}

#[test]
fn the_reader_gives_the_descriptor_of_both_variants() {
    for pro in [false, true] {
        let d = parse_config(&tiny_config(pro).json()).unwrap();
        assert_eq!(d.geometry, tiny_geometry(pro));
        assert_eq!(d.schedule, tiny_schedule(&tiny_geometry(pro)));
        assert_eq!(d.variant, if pro { Variant::K31 } else { Variant::K3 });
        assert!(d.mxfp4_experts && !d.has_vision && d.unrecognized_fields.is_empty());
    }
    assert!(!edited(false, |c| drop(c.top.remove("quantization_config"))).unwrap().mxfp4_experts);
}

/// A default of another runtime is not an observation, so each field must be present. A null is an absent field.
#[test]
fn a_missing_field_is_refused() {
    for pro in [false, true] {
        let whole = tiny_config(pro);
        for key in whole.text.keys() {
            assert_refuses!(edited(pro, |c| drop(c.text.remove(key))), &format!("{key} is missing"));
            assert_refuses!(with_text(pro, key, "null"), &format!("{key} is missing"));
        }
        for key in whole.linear.keys() {
            assert_refuses!(edited(pro, |c| drop(c.linear.remove(key))), &format!("{key} is missing"));
        }
        for key in whole.dsa.keys() {
            assert_refuses!(edited(pro, |c| drop(c.dsa.remove(key))), &format!("{key} is missing"));
        }
        for key in ["model_type", "architectures"] {
            assert_refuses!(edited(pro, |c| drop(c.top.remove(key))), &format!("{key} is missing"));
        }
    }
}

#[test]
fn an_unknown_tag_is_refused() {
    assert_refuses!(with_top(false, "model_type", "\"kimi_k32\""), "model_type");
    assert_refuses!(with_top(false, "model_type", "3"), "model_type");
    for names in [r#"["KimiK31ForConditionalGeneration"]"#, "[]", r#""KimiK3ForConditionalGeneration""#] {
        assert_refuses!(with_top(false, "architectures", names), "architectures must be");
    }
    assert_refuses!(with_text(false, "hidden_act", "\"silu\""), "hidden_act must be situ");
    assert_refuses!(with_text(false, "moe_router_activation_func", "\"softmax\""), "moe_router_activation_func");
    assert_refuses!(with_text(false, "topk_method", "\"greedy\""), "topk_method");
    assert_refuses!(with_dsa("index_k_norm_type", "\"rmsnorm\""), "index_k_norm_type");
    assert_refuses!(with_dsa("index_topk_freq", "2"), "index_topk_freq must be 1");
    assert_refuses!(with_dsa("index_rope_dim", "4"), "index_rope_dim must be 0");
    assert_refuses!(with_dsa("index_window", "4"), "dsa_config.index_window is not a known field");
    assert_refuses!(with_linear("gate_rank", "4"), "linear_attn_config.gate_rank is not a known field");
    assert_refuses!(with_linear("use_full_rank_gate", "false"), "use_full_rank_gate");
    let format = r#"{"quant_method":"compressed-tensors","format":"nvfp4"}"#;
    assert_refuses!(with_top(false, "quantization_config", format), "quantization_config.format");
    let method = r#"{"quant_method":"gptq","format":"mxfp4-pack-quantized"}"#;
    let method_error = "quantization_config.quant_method must be compressed-tensors";
    assert_refuses!(with_top(false, "quantization_config", method), method_error);
    let only_in_text = edited(false, |c| {
        c.top.remove("quantization_config");
        c.text.insert("quantization_config".into(), method.into());
    });
    assert_refuses!(only_in_text, method_error);
}

#[test]
fn an_unsupported_mode_is_refused() {
    for key in ["mla_use_output_gate", "mla_use_nope", "latent_moe_use_norm"] {
        assert_refuses!(with_text(false, key, "false"), &format!("{key} must be true"));
    }
    for (key, other) in [
        ("num_expert_group", "4"),
        ("topk_group", "2"),
        ("num_key_value_heads", "1"),
        ("num_nextn_predict_layers", "1"),
        ("tie_word_embeddings", "true"),
    ] {
        assert_refuses!(with_text(false, key, other), key);
    }
    let allowed = edited(false, |c| {
        for (key, value) in [
            ("num_expert_group", "1"),
            ("topk_group", "1"),
            ("num_key_value_heads", "2"),
            ("num_nextn_predict_layers", "0"),
            ("tie_word_embeddings", "false"),
            ("topk_method", "\"noaux_tc\""),
            ("use_grouped_topk", "true"),
        ] {
            c.text.insert(key.into(), value.into());
        }
    });
    assert!(allowed.unwrap().unrecognized_fields.is_empty());
}

#[test]
fn the_variant_and_the_index_must_agree() {
    assert_refuses!(edited(false, |c| c.dsa = tiny_config(true).dsa), "dsa_config is not a field of kimi_k3");
    assert_refuses!(edited(true, |c| c.dsa.clear()), "dsa_config is missing");
    // K3.1 without an index would run as dense attention.
    let empty = edited(true, |c| {
        for key in ["index_num_heads", "index_head_dim", "index_topk"] {
            c.dsa.insert(key.into(), "0".into());
        }
        c.dsa.insert("dsa_layers".into(), "[]".into());
    });
    assert_refuses!(empty, "index_num_heads must be positive");
    assert_refuses!(with_dsa("index_head_dim", "0"), "index_head_dim must be positive");
    assert_refuses!(with_dsa("index_topk", "0"), "index_topk must be positive");
    assert_refuses!(with_dsa("dsa_layers", "[]"), "the DSA layers must equal the global layers");
    assert_refuses!(with_dsa("dsa_layers", "[4,8]"), "the DSA layers must equal the global layers");
    // K3 with an index beside the absent dsa_config is a mix of the two models. A zero says that there is no index.
    for key in ["index_num_heads", "index_n_heads", "index_head_dim", "index_topk"] {
        assert_refuses!(with_text(false, key, "4"), &format!("text_config.{key} must be 0"));
        assert_refuses!(with_top(false, key, "4"), &format!("{key} must be 0"));
        assert!(with_text(false, key, "0").unwrap().unrecognized_fields.is_empty());
        assert!(with_top(false, key, "null").is_ok());
    }
    // A mode without a size selects nothing, so it is only an unread field.
    let mode = with_text(false, "index_topk_freq", "0").unwrap();
    assert_eq!(mode.unrecognized_fields, ["text_config.index_topk_freq"]);

    // The same rule for a descriptor that a caller changes.
    for pro in [false, true] {
        let mut d = parse_config(&tiny_config(pro).json()).unwrap();
        d.variant = if pro { Variant::K3 } else { Variant::K31 };
        assert_refuses!(d.validate(), "K3.1 needs a token index and K3 has none");
    }
    let mut d = parse_config(&tiny_config(false).json()).unwrap();
    d.schedule = tiny_schedule(&tiny_geometry(true));
    assert_refuses!(d.validate(), "does not match the geometry");
}

#[test]
fn the_last_layer_must_be_global() {
    for pro in [false, true] {
        let lists = |kda: &str, global: &str| {
            edited(pro, |c| {
                c.linear.insert("kda_layers".into(), kda.into());
                c.linear.insert("full_attn_layers".into(), global.into());
                if pro {
                    c.dsa.insert("dsa_layers".into(), global.into());
                }
            })
        };
        assert_refuses!(lists("[1,2,3,4,5,6,7,8,9]", "[]"), "the last layer must be global");
        assert_refuses!(lists("[1,2,3,5,6,7,9]", "[4,8]"), "the last layer must be global");
        assert_refuses!(lists("[1,2,3,5,6,7]", "[4,8]"), "layer 9 has no attention kind");
        assert_eq!(lists("[1,2,3,4,5,6,7,8]", "[9]").unwrap().schedule.global_layers(), 1);
    }
}

/// Equal copies of a field pass and other copies stop. Some loaders write the index fields beside dsa_config.
#[test]
fn copies_of_a_field_must_agree() {
    let copies = edited(true, |c| {
        c.text.insert("index_n_heads".into(), "2".into());
        c.text.insert("index_topk".into(), "5".into());
        c.top.insert("index_head_dim".into(), "4".into());
        c.dsa.insert("index_n_heads".into(), "2".into());
        c.dsa.insert("layers".into(), "[4,8,9]".into());
    });
    assert!(copies.unwrap().unrecognized_fields.is_empty());
    let renamed = edited(true, |c| {
        let heads = c.dsa.remove("index_num_heads").unwrap();
        c.dsa.insert("index_n_heads".into(), heads);
    });
    assert_eq!(renamed.unwrap().geometry.index_heads, 2);
    for (key, other) in [
        ("index_n_heads", "123"),
        ("index_num_heads", "3"),
        ("index_head_dim", "5"),
        ("index_topk", "6"),
        ("index_topk_freq", "2"),
        ("index_rope_dim", "1"),
        ("index_k_norm_type", "\"rmsnorm\""),
    ] {
        assert_refuses!(with_text(true, key, other), &format!("text_config.{key} must be"));
        assert_refuses!(with_top(true, key, other), &format!("{key} must be"));
    }
    assert_refuses!(with_dsa("index_n_heads", "4"), "index_n_heads is not equal to its alias index_num_heads");
    assert_refuses!(with_dsa("layers", "[4,8]"), "layers is not equal to its alias dsa_layers");
    assert_refuses!(with_text(false, "num_experts_per_tok", "4"), "num_experts_per_tok is not equal to its alias");
    assert_refuses!(with_text(false, "num_experts_per_tok", "3.0"), "num_experts_per_tok is not equal to its alias");
}

/// The refusal names the field that the file has, and not another alias of it.
#[test]
fn a_refused_alias_is_named() {
    let only = |alias: &str, value: &str| {
        edited(true, |c| {
            c.dsa.remove("index_num_heads");
            c.dsa.insert(alias.into(), value.into());
        })
    };
    assert_refuses!(only("index_n_heads", "false"), "dsa_config.index_n_heads is not an integer");
    assert_refuses!(only("index_n_heads", "0"), "dsa_config.index_n_heads must be positive");
    assert_refuses!(only("index_num_heads", "0"), "dsa_config.index_num_heads must be positive");
    let layers = |value: &str| {
        edited(true, |c| {
            c.dsa.remove("dsa_layers");
            c.dsa.insert("layers".into(), value.into());
        })
    };
    assert_refuses!(layers("4"), "dsa_config.layers is not an array");
    assert_refuses!(layers("[4,8,true]"), "dsa_config.layers is not an integer");
}

#[test]
fn the_quantization_copies_compare_by_value() {
    let copies = |outer: &str, inner: &str| {
        let common = r#""quant_method":"compressed-tensors","format":"mxfp4-pack-quantized""#;
        edited(false, |c| {
            c.top.insert("quantization_config".into(), format!("{{{common},\"groups\":{outer}}}"));
            c.text.insert("quantization_config".into(), format!("{{\"groups\":{inner},{common}}}"));
        })
    };
    // The keys of an object have no order. An array has an order.
    let (outer, inner) = (r#"{"a":1,"b":[2,{"c":3,"d":4.5}]}"#, r#"{"b":[2,{"d":4.5,"c":3}],"a":1}"#);
    assert!(copies(outer, inner).unwrap().mxfp4_experts);
    for (outer, inner) in [
        ("[1,2]", "[2,1]"),
        ("[1,2]", "[1]"),
        (r#"{"a":1,"b":2}"#, r#"{"a":2,"b":1}"#),
        (r#"{"a":1}"#, r#"{"b":1}"#),
        (r#"{"a":1,"b":2}"#, r#"{"a":1}"#),
        (r#"{"a":1}"#, r#"{"a":1,"b":2}"#),
        ("\"1\"", "1"),
        ("1", "1.0"),
        ("1.0", "1.0000000000000001"), // one FP64 value
        ("18446744073709551616", "18446744073709551617"),
        ("1", "true"),
        ("null", "false"),
    ] {
        assert_refuses!(copies(outer, inner), "quantization_config is not equal to the top-level field");
    }
}

#[test]
fn a_number_outside_its_type_is_refused() {
    for value in ["4294967312", "99999999999999999999", "16.5", "16.0", "1e1", "\"16\"", "-16", "true", "[16]"] {
        assert_refuses!(with_text(false, "hidden_size", value), "hidden_size is not an integer in 0..2147483647");
    }
    // No other rule bounds this field.
    assert_eq!(with_dsa("index_topk", "2147483647").unwrap().geometry.index_topk, 2_147_483_647);
    assert_refuses!(with_dsa("index_topk", "2147483648"), "index_topk is not an integer");
    for value in ["1e300", "1e-60", "\"1\"", "true"] {
        assert_refuses!(with_text(false, "rms_norm_eps", value), "rms_norm_eps is not a finite FP32 number");
    }
    for (value, want) in [("1", 1.0), ("18446744073709551616", 18_446_744_073_709_551_616.0), ("1e-40", 1e-40)] {
        assert_eq!(with_text(false, "rms_norm_eps", value).unwrap().geometry.rms_eps, want);
    }
    assert_refuses!(with_linear("kda_layers", "[1,2,3,5,6,\"7\"]"), "kda_layers");
    assert_refuses!(with_linear("full_attn_layers", "[4,8,-9]"), "full_attn_layers");
    assert_refuses!(with_linear("kda_layers", "7"), "kda_layers is not an array");
    assert_refuses!(with_text(false, "moe_renormalize", "1"), "moe_renormalize is not true or false");
    assert_refuses!(with_text(false, "hidden_size", "0"), "hidden = 0");
}

/// The digits go to FP32 in one step. A step through FP64 makes 1 of the first value and 0 of the second.
#[test]
fn a_real_number_is_rounded_once() {
    for (value, bits) in [("1.0000000596046448", 0x3f80_0001), ("7.006492321624086e-46", 1)] {
        assert_eq!(with_text(false, "rms_norm_eps", value).unwrap().geometry.rms_eps.to_bits(), bits);
    }
}

#[test]
fn an_unknown_text_field_is_reported() {
    let extra = edited(false, |c| {
        c.text.insert("new_gate".into(), r#"{"a":[1,{"b":null}]}"#.into());
        c.top.insert("vision_config".into(), "{}".into());
    });
    let extra = extra.unwrap();
    assert_eq!(extra.unrecognized_fields, ["text_config.new_gate"]);
    assert!(extra.has_vision);
    assert!(!with_top(false, "vision_config", "null").unwrap().has_vision);
}

/// A thread that serves a request can hold a block of characters that stand for lone surrogates.
#[test]
fn a_lone_surrogate_is_refused_in_each_thread() {
    let _scope = surrogates::Scope::request();
    for block in [None, surrogates::candidates().next()] {
        surrogates::set(block);
        let config = with_text(false, "new_field", r#""\ud800""#);
        assert!(matches!(config, Err(Error::Json(_))), "{block:?}");
        assert_eq!(surrogates::active(), block);
    }
}

#[test]
fn damaged_text_is_refused() {
    let good = tiny_config(false).json();
    let json = |text: &str| matches!(parse_config(text), Err(Error::Json(_)));
    assert!(json(&format!("{good}x")));
    assert!(json(r#"{"model_type":"kimi_k3","model_type":"kimi_k31"}"#));
    assert!(json(&"[".repeat(100_000)));
    for value in ["NaN", "-Infinity", "01", "1.", ".5", "+1", "1e", "0x1", "1_0", "--1", "tru", "True", "'a'", "", "-"]
    {
        assert!(json(&good.replace("1e-03", value)), "{value}");
    }
    for cut in (0..good.len()).step_by(7) {
        assert!(json(&good[..cut]), "cut at {cut}");
    }
    // The rules hold for a field that nothing reads.
    let unread = |value: &str| with_text(false, "new_field", value);
    for value in ["1e400", "-1e400", "1e-400", "2e-324", "[1,]", "[,1]", "[1 2]", "{\"a\":1,}", "{\"a\" 1}", "{a:1}"] {
        assert!(matches!(unread(value), Err(Error::Json(_))), "{value}");
    }
    for value in [r#"{"a":1,"a":1}"#, r#"{"a":1,"\u0061":1}"#, r#""\ud800""#, r#""\q""#, "\"\t\"", r#""\"#] {
        assert!(matches!(unread(value), Err(Error::Json(_))), "{value}");
    }
    for value in ["0e400", "0.0e-400", "5e-324", "-0", "1E+2", " [ 1 , { } ] ", r#""\\""#, r#""\ud83d\ude00\"""#] {
        assert!(unread(value).is_ok(), "{value}");
    }
    assert!(with_text(false, "hidden_act", r#""\u0073itu""#).is_ok());
    // The field is at level 2 of the file, and the last level is 32.
    let nested = |depth: usize| "[".repeat(depth) + &"]".repeat(depth);
    assert!(unread(&nested(31)).is_ok());
    for deep in [nested(32), nested(31).replace("[]", "[1]")] {
        assert!(matches!(unread(&deep), Err(Error::Json(_))), "{deep}");
    }
    for other in ["[]", "1", "null"] {
        assert_refuses!(parse_config(other), "is not an object");
    }
    assert_refuses!(
        parse_config(r#"{"model_type":"kimi_k3","architectures":["KimiK3ForConditionalGeneration"],"text_config":[]}"#),
        "text_config is not an object"
    );
}
