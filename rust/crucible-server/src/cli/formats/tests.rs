//! Mirrors the helper tests of server/tests/test_hy4_start.py (GenerationDefaultsTest, K4McStartTest's reads).
use super::*;
use crucible_chat::Value;
use proptest::prelude::*;
use std::path::{Path, PathBuf};

proptest! {
    #[test]
    fn family_and_projector_follow_metadata_not_folder_names(
        kind in 0usize..6, text: bool, nested: bool, valid_hidden: bool,
        tower: bool, patch: bool, trellis: bool, sidecar: bool, noise in prop::collection::vec(any::<u8>(), 0..64),
    ) {
        let dir = folder("family");
        let model = ["qwen4_moe", "qwen4", "qwen4_exp", "glm5_next", "deepseek_v41", "inkling2_loop"][kind];
        let suffix = if text && kind != 5 { "_text" } else { "" };
        let hidden = if valid_hidden { 2048 } else { 0 };
        let fields = match (kind, nested) {
            (0, true) => format!(r#", "text_config":{{"hidden_size":{hidden}}}"#),
            (0, false) => format!(r#", "hidden_size":{hidden}"#),
            (3 | 4, _) if tower => r#", "vision_config":{}"#.to_string(),
            _ => String::new(),
        };
        std::fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}{suffix}"{fields}}}"#)).unwrap();
        std::fs::write(dir.join("pack.json"), noise).unwrap();
        let mut wm = crucible_chat::Dict::new();
        if patch {
            let name = if kind == 4 { "vision.patch_embed.proj.weight" } else { "model.visual.patch_embed.proj.weight" };
            wm.insert(name.into(), Value::str("vision.safetensors"));
        }
        if trellis {
            wm.insert("model.visual.blocks.0.attn.q_proj.trellis".into(), Value::str("vision.safetensors"));
        }
        let index = Value::Dict(crate::dict! {"weight_map" => Value::Dict(wm)});
        std::fs::write(dir.join("model.safetensors.index.json"), crucible_chat::pyjson::dumps(&index)).unwrap();
        if sidecar { std::fs::write(dir.join("vision_k6.safetensors"), [0]).unwrap(); }
        let flags = || [is_qwen4_moe(&dir), is_qwen4_dense(&dir), is_flashnext(&dir), is_glm5next(&dir),
            is_deepseekv41(&dir), is_inkling2(&dir)];
        let mut expected = [false; 6];
        expected[kind] = kind != 0 || valid_hidden;
        prop_assert_eq!(flags(), expected);
        let runnable = match kind { 3 | 4 => tower && patch, 5 => false, _ => sidecar || (patch && trellis) };
        prop_assert_eq!(has_runnable_vision_tower(&dir), runnable);
        prop_assert_eq!(flags(), expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_dimensions_and_broken_documents_fail_closed(
        dimension in prop_oneof![Just("null".to_string()), Just("1.5".into()), Just("false".into()),
            Just("[]".into()), Just("1e999".into()), Just("18446744073709551616".into()),
            any::<i64>().prop_map(|n| n.to_string())], bytes in prop::collection::vec(any::<u8>(), 0..128),
    ) {
        let dir = folder("bad-dimensions");
        for model in ["qwen4", "glm5_next", "deepseek_v41", "inkling2_loop"] {
            let config = format!(r#"{{"model_type":"{model}","num_hidden_layers":{dimension}}}"#);
            std::fs::write(dir.join("config.json"), config).unwrap();
            let error = match model {
                "qwen4" => qwen4_dense_config(&dir).err(),
                "glm5_next" => glm5next_config(&dir).err(),
                "deepseek_v41" => deepseekv41_config(&dir).err(),
                _ => inkling2_config(&dir).err(),
            };
            if !dimension.parse::<i64>().is_ok_and(|n| (1..=1024).contains(&n)) {
                let family = model.trim_end_matches("_loop");
                prop_assert!(error.is_some_and(|msg| msg.contains(family)));
            }
        }
        let bytes = [bytes.as_slice(), b"!"].concat();
        std::fs::write(dir.join("tekken.json"), "{}").unwrap();
        for file in ["config.json", "crucible_pack.json", "params.json"] {
            std::fs::write(dir.join(file), &bytes).unwrap();
        }
        prop_assert!(!is_k4mc(&dir) && !crate::cli::nemochonk::is_nano(&dir));
        prop_assert!(!is_qwen4(&dir) && !is_inkling2(&dir) && !is_glm5next(&dir) && !is_deepseekv41(&dir));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exl3_widths_and_sidecar_precedence(
        key in prop::sample::select(vec!["vision_bits", "head_bits", "mtp_bits"]),
        bits in -2i64..=18, mul1: bool, indexed: bool, raw: bool, quant: bool, mtp: bool, mc: bool,
    ) {
        let dir = folder("exl3");
        let codebook = if mul1 { "mul1" } else { "unknown" };
        for model in ["glm5_next", "deepseek_v41"] {
            let config = format!(r#"{{"model_type":"{model}","quantization_config":{{"quant_method":"exl3","codebook":"{codebook}","{key}":{bits}}}}}"#);
            std::fs::write(dir.join("config.json"), config).unwrap();
            let (err, max) = if model == "glm5_next" { (glm5next_config(&dir).err(), 8) }
                else { (deepseekv41_config(&dir).err(), 16) };
            prop_assert_eq!(err.is_none(), mul1 && (0..=max).contains(&bits));
            if let Some(msg) = err {
                let field = if mul1 { key } else { "codebook" };
                prop_assert!(msg.contains(field));
            }
        }
        let pack = if mc { K4MC_FORMAT } else { "other" };
        std::fs::write(dir.join("crucible_pack.json"), format!(r#"{{"format":"{pack}"}}"#)).unwrap();
        let expected = if mc { "config.k6.json" } else { "config.json" };
        prop_assert_eq!(config_path(&dir, Some("k6-compact")), dir.join(expected));
        std::fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        if mtp { std::fs::write(dir.join("mtp.safetensors"), [1]).unwrap(); }
        prop_assert_eq!(inkling2_config(&dir).unwrap().has_mtp, mtp);
        if indexed {
            std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"mtp.fc_hidden.trellis":"trunk.safetensors"}}"#).unwrap();
        }
        let mut fields = crucible_chat::Dict::new();
        if raw { fields.insert("mtp.fc_hidden.weight".into(), Value::Null); }
        if quant { fields.insert("mtp.fc_hidden.trellis".into(), Value::Null); }
        let header = crucible_chat::pyjson::dumps(&Value::Dict(fields));
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend(header.as_bytes());
        std::fs::write(dir.join("mtp4.safetensors"), shard).unwrap();
        prop_assert_eq!(crate::cli::mtp_fetch::has_quantized_mtp_fc_hidden(&dir), !raw && (quant || indexed));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn reject_geometry_outside_paged_kv_tables() {
    // engine/model/{glm5next,deepseekv41}/kv_pool_layout.h: compressed groups cannot span pages.
    let dir = folder("paged-geometry");
    let invalid = [
        ("glm5_next", r#""index_kpool":3,"index_topk":2046"#, "index_kpool"),
        ("glm5_next", r#""num_nextn_predict_layers":5"#, "num_nextn_predict_layers"),
        ("glm5_next", r#""num_hidden_layers":132"#, "MLA"),
        ("deepseek_v41", r#""kv_source_layer_ids":[]"#, "kv_source_layer_ids"),
        ("deepseek_v41", r#""kv_source_layer_ids":[8,2,14,20]"#, "kv_source_layer_ids"),
        ("deepseek_v41", r#""index_source_layer_ids":[2,8,14]"#, "index_source_layer_ids"),
        ("deepseek_v41", r#""kv_source_layer_ids":[2,3,4,5,6,7,8,9,10]"#, "kv_source_layer_ids"),
        ("deepseek_v41", r#""num_hidden_layers":1,"compress_ratios":[3],"kv_source_layer_ids":[0]"#, "compress_ratio"),
    ];
    let mut missed = Vec::new();
    for (model, fields, field) in invalid {
        let config = format!(r#"{{"model_type":"{model}",{fields}}}"#);
        std::fs::write(dir.join("config.json"), config).unwrap();
        let error = if model == "glm5_next" { glm5next_config(&dir).err() } else { deepseekv41_config(&dir).err() };
        if !error.as_ref().is_some_and(|msg| msg.contains(field)) {
            missed.push((fields, error));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
    assert!(missed.is_empty(), "{missed:?}");
}

fn folder(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("crs-fmt-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const VENDOR: &str = r#"{"bos_token_id": 120000, "do_sample": true, "eos_token_id": 120025, "pad_token_id": 120002, "temperature": 0.9, "top_k": -1, "top_p": 1, "transformers_version": "5.23.0"}"#;

fn checkpoint(d: &Path, generation: Option<&str>, model_type: &str) {
    std::fs::write(d.join("config.json"), format!(r#"{{"model_type": "{model_type}", "vocab_size": 120832}}"#))
        .unwrap();
    match generation {
        Some(g) => std::fs::write(d.join("generation_config.json"), g).unwrap(),
        None => {
            let _ = std::fs::remove_file(d.join("generation_config.json"));
        }
    }
}

#[test]
fn the_vendor_file_gives_temperature_and_top_p() {
    let d = folder("vendor");
    checkpoint(&d, Some(VENDOR), HY4_MODEL_TYPE);
    assert_eq!(
        generation_defaults(&d).unwrap(),
        [("temperature".into(), Num::Float(0.9)), ("top_k".into(), Num::Int(0)), ("top_p".into(), Num::Int(1))]
    );
    assert!(is_hy4(&d));
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn greedy_and_other_fields() {
    let d = folder("greedy");
    checkpoint(&d, Some(r#"{"do_sample": false, "temperature": 0.7}"#), HY4_MODEL_TYPE);
    assert_eq!(generation_defaults(&d).unwrap(), [("temperature".into(), Num::Int(0))]);
    checkpoint(&d, Some(r#"{"top_k": 20, "min_p": 0.05}"#), HY4_MODEL_TYPE);
    assert_eq!(
        generation_defaults(&d).unwrap(),
        [("top_k".into(), Num::Int(20)), ("min_p".into(), Num::Float(0.05))]
    );
    checkpoint(&d, Some(r#"{"eos_token_id": [120025]}"#), HY4_MODEL_TYPE);
    assert_eq!(generation_defaults(&d).unwrap(), []);
    checkpoint(&d, None, HY4_MODEL_TYPE);
    assert_eq!(generation_defaults(&d).unwrap(), []);
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_bad_file_stops_the_start() {
    let d = folder("bad");
    for bad in ["{", "[]", r#"{"temperature": "hot"}"#, r#"{"top_p": true}"#, r#"{"repetition_penalty": false}"#] {
        checkpoint(&d, Some(bad), HY4_MODEL_TYPE);
        assert!(generation_defaults(&d).unwrap_err().is_value_error(), "{bad}");
    }
    checkpoint(&d, Some("{"), HY4_MODEL_TYPE);
    assert_eq!(
        generation_defaults(&d).unwrap_err().text,
        "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"
    );
    std::fs::remove_dir_all(d).unwrap();
}

#[test]
fn the_pack_is_hy4_through_the_config_of_its_view() {
    let d = folder("k4mc");
    std::fs::write(d.join("crucible_pack.json"), r#"{"format": "hy4-exl3-mc", "codebook": "mul1"}"#).unwrap();
    for view in ["k8", "k6"] {
        std::fs::write(d.join(format!("config.{view}.json")), format!(r#"{{"model_type": "{HY4_MODEL_TYPE}"}}"#))
            .unwrap();
    }
    assert!(is_hy4(&d));
    assert!(is_k4mc(&d));
    assert_eq!(config_path(&d, None).file_name().unwrap(), "config.k8.json");
    assert_eq!(config_path(&d, Some("k6-compact")).file_name().unwrap(), "config.k6.json");
    let plain = folder("plain");
    checkpoint(&plain, None, HY4_MODEL_TYPE);
    assert!(!is_k4mc(&plain));
    std::fs::remove_dir_all(d).unwrap();
    std::fs::remove_dir_all(plain).unwrap();
}

#[test]
fn qwen4_detection_and_body_size() {
    let d = folder("qwen4");
    std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_moe", "hidden_size": 2048}"#).unwrap();
    assert!(is_qwen4(&d));
    std::fs::write(
        d.join("config.json"),
        r#"{"model_type": "qwen4_moe", "text_config": {"hidden_size": 2560}, "hidden_size": 2048}"#,
    )
    .unwrap();
    assert!(!is_qwen4(&d));
    std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_exp", "hidden_size": 2048}"#).unwrap();
    assert!(!is_qwen4(&d));
    assert!(is_flashnext(&d));
    std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_exp_text", "hidden_size": 2560}"#).unwrap();
    assert!(is_flashnext(&d));
    std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_moe", "hidden_size": 2048}"#).unwrap();
    assert!(!is_flashnext(&d));
    std::fs::remove_dir_all(d).unwrap();
    assert_eq!(
        (context_body_mib(262144), context_body_mib(32768), context_body_mib(524288), context_body_mib(1)),
        (4, 1, 8, 1)
    );
}

#[test]
fn has_runnable_vision_tower_covers_all_families_and_faults() {
    // 1. Qwen4 MoE: text-only, HF BF16 fault, embedded EXL3, and vision_k6 sidecar.
    let q4 = folder("vis-q4");
    std::fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
    assert!(!has_runnable_vision_tower(&q4));
    std::fs::write(
        q4.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.visual.blocks.0.attn.qkv.weight":"s.safetensors"}}"#,
    )
    .unwrap();
    assert!(!has_runnable_vision_tower(&q4));
    assert_eq!(tower_fault(&q4), Some(crate::vision::QWEN4_TOWER_MISSING));
    std::fs::write(
        q4.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.visual.patch_embed.proj.weight":"s.safetensors","model.visual.blocks.0.attn.q_proj.trellis":"s.safetensors"}}"#,
    )
    .unwrap();
    assert!(has_runnable_vision_tower(&q4));
    assert_eq!(tower_fault(&q4), None);

    // 2. Flash-Next with vision_k6.safetensors sidecar.
    let fn_dir = folder("vis-fn");
    std::fs::write(fn_dir.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2560}"#).unwrap();
    assert!(!has_runnable_vision_tower(&fn_dir));
    std::fs::write(
        fn_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.visual.blocks.0.attn.qkv.weight":"s.safetensors"}}"#,
    )
    .unwrap();
    assert!(!has_runnable_vision_tower(&fn_dir));
    assert_eq!(tower_fault(&fn_dir), Some(crate::vision::TOWER_MISSING));
    std::fs::write(fn_dir.join("vision_k6.safetensors"), b"tower").unwrap();
    assert!(has_runnable_vision_tower(&fn_dir));
    assert_eq!(tower_fault(&fn_dir), None);

    // 3. GLM-5.3-Flash: with vs without vision_config.
    let glm = folder("vis-glm");
    std::fs::write(glm.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
    assert!(!has_runnable_vision_tower(&glm));
    assert_eq!(tower_fault(&glm), Some(crate::vision::GLM5NEXT_TOWER_MISSING));
    std::fs::write(
        glm.join("config.json"),
        r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#,
    )
    .unwrap();
    assert!(has_runnable_vision_tower(&glm));
    assert_eq!(tower_fault(&glm), None);

    // 4. DeepSeek-V4.1-Flash: with vs without vision_config.
    let dsv = folder("vis-dsv");
    std::fs::write(dsv.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
    assert!(!has_runnable_vision_tower(&dsv));
    assert_eq!(tower_fault(&dsv), Some(crate::vision::DEEPSEEKV41_TOWER_MISSING));
    std::fs::write(dsv.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
    assert!(has_runnable_vision_tower(&dsv));
    assert_eq!(tower_fault(&dsv), None);

    // 5. NemoChonk Nano Preview: always has runnable Pixtral vision tower.
    let nemo = folder("vis-nemo");
    std::fs::write(nemo.join("tekken.json"), "{}").unwrap();
    std::fs::write(
        nemo.join("params.json"),
        r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"converted":{"PackMxfp4RoutedExperts":true},"moe":{"num_experts":512}}"#,
    )
    .unwrap();
    assert!(has_runnable_vision_tower(&nemo));
    assert_eq!(tower_fault(&nemo), None);

    // 6. Inkling 2 Mini and Hy4: text-only, fail closed on explicit --vision.
    let ink = folder("vis-ink");
    std::fs::write(ink.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
    assert!(!has_runnable_vision_tower(&ink));
    assert_eq!(tower_fault(&ink), Some(crate::vision::INKLING2_TOWER_MISSING));
    assert_eq!(crate::vision::tower_fault(&ink), Some(crate::vision::INKLING2_TOWER_MISSING));

    let hy = folder("vis-hy4");
    std::fs::write(hy.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
    assert!(!has_runnable_vision_tower(&hy));
    assert_eq!(tower_fault(&hy), Some(HY4_TOWER_MISSING));

    for d in [q4, fn_dir, glm, dsv, nemo, ink, hy] {
        let _ = std::fs::remove_dir_all(d);
    }
}

#[test]
fn has_runnable_vision_tower_verifies_glm_and_deepseek_tensor_keys_when_index_or_shard_present() {
    let write_single_shard = |path: &Path, keys: &[&str]| {
        let entries: Vec<String> = keys
            .iter()
            .map(|k| format!("\"{k}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"))
            .collect();
        let hdr = format!("{{{}}}", entries.join(","));
        let mut blob = Vec::new();
        blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        blob.extend_from_slice(hdr.as_bytes());
        blob.extend_from_slice(&[0u8; 2]);
        std::fs::write(path, blob).unwrap();
    };

    // 1. DeepSeek-V4.1 text-only pack that kept stock vision_config in config.json.
    let dsv = folder("m3-dsv-idx");
    std::fs::write(dsv.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
    std::fs::write(
        dsv.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors"}}"#,
    )
    .unwrap();
    assert!(!has_runnable_vision_tower(&dsv));
    std::fs::write(
        dsv.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors","vision.patch_embed.proj.weight":"s2.safetensors"}}"#,
    )
    .unwrap();
    assert!(has_runnable_vision_tower(&dsv));
    std::fs::write(
        dsv.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors","model.vision.patch_embed.proj.weight":"s2.safetensors"}}"#,
    )
    .unwrap();
    assert!(has_runnable_vision_tower(&dsv));

    // Single-shard DeepSeek-V4.1 model.safetensors without vs with vision key.
    let dsv_single = folder("m3-dsv-single");
    std::fs::write(dsv_single.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
    write_single_shard(&dsv_single.join("model.safetensors"), &["model.embed_tokens.weight"]);
    assert!(!has_runnable_vision_tower(&dsv_single));
    write_single_shard(
        &dsv_single.join("model.safetensors"),
        &["model.embed_tokens.weight", "vision.patch_embed.proj.weight"],
    );
    assert!(has_runnable_vision_tower(&dsv_single));

    // 2. GLM-5.3-Flash text-only pack that kept stock vision_config in config.json.
    let glm = folder("m3-glm-idx");
    let glm_cfg = r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#;
    std::fs::write(glm.join("config.json"), glm_cfg).unwrap();
    std::fs::write(
        glm.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors"}}"#,
    )
    .unwrap();
    assert!(!has_runnable_vision_tower(&glm));
    std::fs::write(
        glm.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors","model.visual.patch_embed.proj.weight":"s2.safetensors"}}"#,
    )
    .unwrap();
    assert!(has_runnable_vision_tower(&glm));

    // Single-shard GLM-5.3 model.safetensors without vs with vision key.
    let glm_single = folder("m3-glm-single");
    std::fs::write(glm_single.join("config.json"), glm_cfg).unwrap();
    write_single_shard(&glm_single.join("model.safetensors"), &["model.embed_tokens.weight"]);
    assert!(!has_runnable_vision_tower(&glm_single));
    write_single_shard(
        &glm_single.join("model.safetensors"),
        &["model.embed_tokens.weight", "model.visual.patch_embed.proj.weight"],
    );
    assert!(has_runnable_vision_tower(&glm_single));

    for d in [dsv, dsv_single, glm, glm_single] {
        let _ = std::fs::remove_dir_all(d);
    }
}
