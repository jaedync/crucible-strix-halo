//! Mirrors of server/tests/test_qwen4_dense_config.py (PR #27: Qwen4-27B dense config validation and startup).
use crucible_chat::template::model_family;
use crucible_server::cli::formats::{
    is_qwen4, is_qwen4_dense, is_qwen4_moe, qwen4_dense_config, QWEN4_DENSE_MODEL_NAME, QWEN4_ENGINE_NAME,
};
use crucible_server::cli::mtp_fetch::needs_mtp_patch;
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::run;
use crucible_server::cli::startup::Flow;
use crucible_server::cli::zero_config::should_auto_ple_host;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(label: &str) -> PathBuf {
    let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("crucible-qwen4-dense-{}-{label}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_config(dir: &Path, json: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), json).unwrap();
}

#[test]
fn qwen4_dense_config_parses_nested_and_flat() {
    let nested = scratch_dir("nested");
    write_config(
        &nested,
        r#"{
            "model_type": "qwen4",
            "text_config": {
                "model_type": "qwen4_text",
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "intermediate_size": 12288,
                "hc_count": 4,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "output_gate_type": "sigmoid",
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "max_position_embeddings": 1048576
            }
        }"#,
    );
    assert!(is_qwen4_dense(&nested));
    assert!(is_qwen4(&nested));
    assert!(!is_qwen4_moe(&nested));
    assert_eq!(model_family(&nested), "qwen4");

    let info = qwen4_dense_config(&nested).expect("nested dense config");
    assert_eq!(info.model_type, "qwen4_text");
    assert_eq!(info.hidden_size, 4096);
    assert_eq!(info.intermediate_size, 12288);
    assert_eq!(info.indexer_n_heads, 16);
    assert_eq!(info.indexer_head_dim, 256);
    assert_eq!(info.output_gate_type, "sigmoid");
    assert!(!info.has_ple);
    assert_eq!(
        info.layer_types,
        vec!["linear_attention", "linear_attention", "linear_attention", "indexed_attention"]
    );

    let flat = scratch_dir("flat");
    write_config(
        &flat,
        r#"{
            "model_type": "qwen4_text",
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "intermediate_size": 12288,
            "full_attention_interval": 2,
            "max_position_embeddings": 262144
        }"#,
    );
    assert!(is_qwen4_dense(&flat));
    assert!(is_qwen4(&flat));
    assert!(!is_qwen4_moe(&flat));
    assert_eq!(model_family(&flat), "qwen4");
    let flat_info = qwen4_dense_config(&flat).expect("flat dense config");
    assert_eq!(flat_info.output_gate_type, "silu");
    assert_eq!(flat_info.max_position_embeddings, 262144);
    assert_eq!(flat_info.layer_types, vec!["linear_attention", "indexed_attention"]);

    let _ = fs::remove_dir_all(&nested);
    let _ = fs::remove_dir_all(&flat);
}

#[test]
fn qwen4_dense_config_fails_closed_on_invalid_fields() {
    let cases: &[(&str, &str)] = &[
        (r#""output_gate_type": "gelu""#, "output_gate_type"),
        (r#""output_gate_type": """#, "output_gate_type"),
        (r#""output_gate_type": false"#, "output_gate_type"),
        (r#""output_gate_type": 0"#, "output_gate_type"),
        (r#""hidden_act": 123"#, "hidden_act"),
        (r#""num_hidden_layers": 2, "layer_types": ["linear_attention", "sliding_attention"]"#, "layer_types"),
        (r#""layer_types": "invalid""#, "layer_types"),
        (r#""indexer_kv_heads": 2"#, "indexer_kv_heads"),
        (r#""indexer_budget": 2050, "indexer_compress_ratio": 4"#, "divisible"),
        (r#""ple_layer_ids": [2]"#, "ple_layer_ids"),
        (r#""ple_layer_ids": 2"#, "ple_layer_ids"),
        (r#""num_experts": 256"#, "num_experts"),
        (r#""num_experts": true"#, "num_experts"),
        (r#""intermediate_size": 0"#, "intermediate_size"),
        (r#""hc_count": 1"#, "hc_count"),
        (r#""hidden_size": null"#, "hidden_size"),
        (r#""hidden_size": true"#, "hidden_size"),
        (r#""hidden_size": 2048.9"#, "hidden_size"),
        (r#""max_position_embeddings": 0"#, "max_position_embeddings"),
        (r#""max_position_embeddings": -1"#, "max_position_embeddings"),
        (r#""num_hidden_layers": 1000000000"#, "num_hidden_layers"),
        (r#""head_dim": 256, "partial_rotary_factor": 0.25390625"#, "rotary_dim"),
        (r#""rope_parameters": {"rope_theta": -1.0}"#, "rope_theta"),
        (r#""rope_parameters": {"rope_theta": 1e40}"#, "rope_theta"),
        (
            r#""rope_parameters": {"rope_theta": 100000000000000000000000000000000000000000000000000}"#,
            "rope_theta",
        ),
        (
            r#""rope_parameters": {"partial_rotary_factor": 100000000000000000000000000000000000000000000000000}"#,
            "partial_rotary_factor",
        ),
        (r#""head_dim": 100000000000000000000000000000000000000000000000000"#, "head_dim"),
        (r#""hidden_size": 4294969344"#, "hidden_size"),
    ];

    let dir = scratch_dir("invalid");
    for (i, (override_kv, needle)) in cases.iter().enumerate() {
        let base = format!(
            r#"{{
                "model_type": "qwen4_text",
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "intermediate_size": 12288,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "hc_count": 4,
                {override_kv}
            }}"#
        );
        // Deduplicate keys via pyjson? Build without duplicates by overriding cleanly using serde-free map:
        let case_dir = dir.join(format!("c{i}"));
        // Merge override into base dict cleanly so duplicate keys never trip JSON parser.
        let mut doc = match crucible_chat::pyjson::loads(
            r#"{"model_type":"qwen4_text","hidden_size":2048,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"indexer_budget":2048,"indexer_compress_ratio":4,"hc_count":4}"#,
        )
        .unwrap()
        {
            crucible_server::Value::Dict(d) => d,
            _ => unreachable!(),
        };
        let patch = match crucible_chat::pyjson::loads(&format!("{{{override_kv}}}")).unwrap() {
            crucible_server::Value::Dict(d) => d,
            _ => unreachable!(),
        };
        let _ = base;
        for (k, v) in patch {
            doc.insert(k, v);
        }
        write_config(&case_dir, &crucible_chat::pyjson::dumps(&crucible_server::Value::Dict(doc)));
        let err = qwen4_dense_config(&case_dir)
            .expect_err(&format!("case {i} ({override_kv}) should fail with {needle:?}"));
        assert!(err.contains(needle), "case {i} ({override_kv}): error {err:?} did not contain {needle:?}");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn startup_rejects_dflash_and_bad_configs_on_dense_and_skips_moe_only_auto_helpers() {
    let ckpt = scratch_dir("startup");
    write_config(
        &ckpt,
        r#"{
            "model_type": "qwen4",
            "text_config": {
                "model_type": "qwen4_text",
                "hidden_size": 4096,
                "num_hidden_layers": 4,
                "intermediate_size": 12288,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "max_position_embeddings": 524288
            }
        }"#,
    );
    // Dense has no PLE and does not trigger MoE-specific auto PLE or MTP patch fetch.
    fs::write(ckpt.join("ngram_embedding.safetensors"), b"").unwrap();
    fs::write(
        ckpt.join("model.safetensors.index.json"),
        r#"{"weight_map": {"mtp.fc_hidden.trellis": "shard-0.safetensors"}}"#,
    )
    .unwrap();
    assert!(!should_auto_ple_host(&ckpt, None));
    assert!(!needs_mtp_patch(&ckpt));
    assert_eq!(QWEN4_DENSE_MODEL_NAME, "qwen4-27b");
    assert_eq!(QWEN4_ENGINE_NAME, "crucible-qwen4");

    // --dflash must fail with exit 2 on Qwen4 dense.
    let argv = [
        "crucible-server",
        ckpt.to_str().unwrap(),
        "--serial",
        "--dflash",
        ckpt.to_str().unwrap(),
    ];
    let mut s = NativeStartup::new(argv.iter().map(|a| a.to_string()).collect());
    assert_eq!(run::main(&mut s), Flow::Exit(2));

    // Invalid dense configs fail cleanly with exit 2 during startup.
    let bad_docs = [
        r#"{"model_type": "qwen4_text", "hidden_size": null}"#,
        r#"{"model_type": "qwen4", "text_config": "bad"}"#,
        r#"{"model_type": "qwen4", "text_config": {"model_type": "qwen4_moe_text"}}"#,
        r#"{"model_type": "qwen4_text", "head_dim": 100000000000000000000000000000000000000000000000000, "partial_rotary_factor": 0.25}"#,
        r#"{"model_type": "qwen4", "num_experts": 256, "text_config": {"model_type": "qwen4_text"}}"#,
        r#"{"model_type": "qwen4", "ple_layer_ids": [2], "text_config": {"model_type": "qwen4_text"}}"#,
    ];
    for (idx, doc) in bad_docs.iter().enumerate() {
        let bad_dir = ckpt.join(format!("bad_{idx}"));
        write_config(&bad_dir, doc);
        let argv = ["crucible-server", bad_dir.to_str().unwrap()];
        let mut s = NativeStartup::new(argv.iter().map(|a| a.to_string()).collect());
        assert_eq!(run::main(&mut s), Flow::Exit(2), "bad doc {idx} did not exit 2");
    }

    let _ = fs::remove_dir_all(&ckpt);
}
