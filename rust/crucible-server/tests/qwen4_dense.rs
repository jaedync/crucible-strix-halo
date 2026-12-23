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
            "rope_parameters": {"rope_theta": 100000000000000000000},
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
        let case_dir = dir.join(format!("c{i}"));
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

fn write_synthetic_2layer_dense_pack(dir: &Path, hidden: i64, inter: i64) {
    fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{
            "model_type": "qwen4",
            "text_config": {{
                "model_type": "qwen4_text",
                "vocab_size": 1024,
                "hidden_size": {hidden},
                "num_hidden_layers": 2,
                "intermediate_size": {inter},
                "hc_count": 4,
                "hc_lowrank": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 16,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 256,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "output_gate_type": "silu",
                "layer_types": ["linear_attention", "indexed_attention"],
                "max_position_embeddings": 1048576
            }}
        }}"#
    );
    fs::write(dir.join("config.json"), cfg).unwrap();
    // Minimal index + synthetic shard file so uma_fit::measure_checkpoint measures non-zero weights.
    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":16106127360},"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    )
    .unwrap();
}

#[test]
fn qwen4_dense_full_geometry_and_exact_slot_bytes_match_cpp() {
    let dir = scratch_dir("geom-slot");
    write_synthetic_2layer_dense_pack(&dir, 2048, 12288);
    let info = qwen4_dense_config(&dir).expect("valid 2-layer dense config");
    assert_eq!(info.vocab_size, 1024);
    assert_eq!(info.hc_lowrank, 64);
    assert_eq!(info.num_attention_heads, 4);
    assert_eq!(info.num_key_value_heads, 2);
    assert_eq!(info.head_dim, 256);
    assert_eq!(info.linear_num_key_heads, 4);
    assert_eq!(info.linear_num_value_heads, 8);
    assert_eq!(info.linear_key_head_dim, 128);
    assert_eq!(info.linear_value_head_dim, 128);
    assert_eq!(info.linear_conv_kernel_dim, 4);
    assert_eq!(info.qsa_layer_count(), 1);
    assert_eq!(info.gdn_layer_count(), 1);

    // Exact per-slot math at ctx = 262144 for this 2-layer pack (1 QSA + 1 GDN), matching C++ EstimateQwen4DenseSlotBytes:
    // QSA K+V: 2 * 262144 * (2*256) * 2 = 536,870,912 B
    // QSA raw (non-compact default CRUCIBLE_COMPACT_STATE=0): 262144 * 256 * 4 = 268,435,456 B (compact=16: 16,384 B)
    // QSA pool (FP32, compress=4): ceil(262144/128) * 32 * 256 * 4 = 67,108,864 B
    // GDN state+scale: (8*128*128 + 64) * 4 = 524,544 B
    // GDN hist (16 rows): 16 * 2048 * 4 = 131,072 B
    // GDN pend (8 * 16 * 258 * 4): 132,096 B
    let qsa_default = 536_870_912u64 + 268_435_456 + 67_108_864;
    let qsa_compact = 536_870_912u64 + 16_384 + 67_108_864;
    let gdn = 524_544u64 + 131_072 + 132_096;
    assert_eq!(info.slot_state_bytes(262_144, false, false, 0), qsa_default + gdn);
    assert_eq!(info.slot_state_bytes(262_144, false, true, 0), qsa_compact + gdn);
    assert_eq!(info.slot_state_bytes(262_144, false, false, 262_144), 2 * qsa_default + gdn);
    let expected_bf16 = 536_870_912u64 + 16_384 + (67_108_864 / 2) + gdn;
    assert_eq!(info.slot_state_bytes(262_144, true, true, 0), expected_bf16);

    // Regression (R1 L2): non-FP8 fields accept up to INT32_MAX (2147483647), matching C++ ReadInt32.
    let l2_dir = scratch_dir("l2-int32");
    write_config(
        &l2_dir,
        r#"{"model_type":"qwen4_text","hidden_size":2048,"num_hidden_layers":2,"intermediate_size":12288,"max_position_embeddings":2147483647}"#,
    );
    assert_eq!(qwen4_dense_config(&l2_dir).unwrap().max_position_embeddings, 2_147_483_647);
    let _ = fs::remove_dir_all(&l2_dir);

    // Invalid attention / linear geometry must fail closed.
    let bad_geom = scratch_dir("bad-geom");
    for (snippet, needle) in [
        (r#""num_attention_heads": 7, "num_key_value_heads": 2"#, "num_attention_heads"),
        (r#""linear_num_key_heads": 5, "linear_num_value_heads": 8"#, "linear_num_value_heads"),
        (r#""hc_lowrank": 0"#, "hc_lowrank"),
        (r#""vocab_size": 0"#, "vocab_size"),
        (r#""linear_conv_kernel_dim": 0"#, "linear_conv_kernel_dim"),
        (r#""hidden_size": 2147483647"#, "hidden_size"),
    ] {
        let c = bad_geom.join(needle);
        write_config(
            &c,
            &format!(
                r#"{{"model_type":"qwen4_text","hidden_size":2048,"num_hidden_layers":2,"intermediate_size":12288,{snippet}}}"#
            ),
        );
        let err = qwen4_dense_config(&c).expect_err(snippet);
        assert!(err.contains(needle), "err={err:?} missing {needle:?}");
    }
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&bad_geom);
}

#[test]
fn qwen4_dense_uma_fit_zero_config_and_plugin_routing_end_to_end() {
    use crucible_server::cli::hf_hub::HfOptions;
    use crucible_server::cli::mtp_fetch::MtpFetchOptions;
    use crucible_server::cli::plugin_link::{checkpoint_family, resolve_plugin};
    use crucible_server::cli::uma_fit::{measure_checkpoint_with, recommend_defaults, HostMemory, MemoryClass};
    use crucible_server::cli::zero_config::prepare_serve_with;

    let dir = scratch_dir("e2e-dense");
    write_synthetic_2layer_dense_pack(&dir, 2048, 12288);
    // Even if a stray ngram_embedding.safetensors is placed in a dense dir, dense ignores PLE bytes.
    fs::write(dir.join("ngram_embedding.safetensors"), vec![0u8; 4096]).unwrap();

    let fp = measure_checkpoint_with(&dir, false);
    assert_eq!(fp.family, crucible_server::cli::family::FamilyId::Qwen4Dense);
    assert!(fp.family.is_qwen4());
    assert_eq!(fp.ple_bytes, 0, "dense checkpoint must never charge PLE bytes");
    assert_eq!(fp.weights_bytes, 16_106_127_360);
    assert!(fp.slot_256k_bytes > 800_000_000 && fp.slot_256k_bytes < 1_000_000_000);

    // 96 GB Strix Halo with a 15 GiB dense pack (no 20 GB PLE) fits 4 full 256K streams comfortably.
    let host_96 = HostMemory {
        mem_total_kb: Some(93 * 1024 * 1024),
        mem_available_kb: Some(88 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let rec96 = recommend_defaults(&host_96, &fp, false).expect("96G dense defaults");
    assert_eq!(rec96.streams, 4);
    assert_eq!(rec96.ctx, 262_144);
    assert_eq!(rec96.short_streams, 0);
    assert_eq!(rec96.conversation_cache_mib, 0);

    // Regression (R1 H2): 40-layer 27B dense with default CRUCIBLE_COMPACT_STATE=0 must NOT overcommit 96G (54 GiB BF16)
    // or 128G (78 GiB) hosts, and must charge +2.50 GiB/slot vs compact_state=true plus MTP cache when mtp.* exists.
    let d40 = scratch_dir("h2-40layer");
    write_config(&d40, r#"{"model_type":"qwen4_text"}"#);
    fs::write(
        d40.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":57982058496},"weight_map":{"model.embed_tokens.weight":"s.safetensors"}}"#,
    )
    .unwrap();
    let fp_def = measure_checkpoint_with(&d40, false);
    let fp_cmp = measure_checkpoint_with(&d40, true);
    assert!(fp_def.slot_256k_bytes > fp_cmp.slot_256k_bytes + 2_500_000_000);
    // 54 GiB BF16 on 96 GiB host (budget=92 GiB, reserve=8 GiB -> headroom=30 GiB): must NOT pick 4 full 256K streams!
    let rec_bf16_96 = recommend_defaults(&host_96, &fp_def, false).expect("96G BF16 dense");
    assert!(rec_bf16_96.streams < 4, "54 GiB BF16 dense must not overcommit 96G host: {rec_bf16_96:?}");

    // 78 GiB dense pack on 128 GiB host (budget=124 GiB, reserve=11 GiB -> headroom=35 GiB): must NOT pick 4 full 256K!
    let host_128 = HostMemory {
        mem_total_kb: Some(125 * 1024 * 1024),
        mem_available_kb: Some(120 * 1024 * 1024),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let mut fp_78 = fp_def.clone();
    fp_78.weights_bytes = 78 * (1u64 << 30);
    let rec_78_128 = recommend_defaults(&host_128, &fp_78, false).expect("128G 78G dense");
    assert!(
        rec_78_128.short_streams > 0 || rec_78_128.streams < 4,
        "78 GiB dense must not pick 4 full 256K streams on 128G host: {rec_78_128:?}"
    );

    // MTP tensors in weight_map add one QSA layer cache to slot_256k_bytes.
    fs::write(
        d40.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":57982058496},"weight_map":{"mtp.fc_hidden.weight":"s.safetensors"}}"#,
    )
    .unwrap();
    let fp_mtp = measure_checkpoint_with(&d40, false);
    assert!(fp_mtp.slot_256k_bytes > fp_def.slot_256k_bytes + 800_000_000);
    let _ = fs::remove_dir_all(&d40);

    // Zero-config prepare_serve_with injects auto-fit flags, skips PLE and MTP fetch cleanly.
    let argv: Vec<String> = ["crucible", dir.to_str().unwrap()].iter().map(|s| s.to_string()).collect();
    let prep = prepare_serve_with(
        &argv,
        None,
        &host_96,
        &HfOptions::default(),
        &MtpFetchOptions { offline: true, ..MtpFetchOptions::default() },
    )
    .expect("zero-config dense prepare");
    assert!(!prep.set_ple_host);
    assert!(prep.argv.windows(2).any(|w| w == ["--streams", "4"]), "argv={:?}", prep.argv);
    assert!(prep.argv.windows(2).any(|w| w == ["--ctx", "262144"]), "argv={:?}", prep.argv);

    // Plugin routing resolves libcrucible_qwen4.so for dense checkpoints.
    let plugin_dir = dir.join("plugins");
    fs::create_dir_all(&plugin_dir).unwrap();
    let q4_so = plugin_dir.join("libcrucible_qwen4.so");
    fs::write(&q4_so, b"stub").unwrap();
    let fake_root = dir.join("repo");
    let default_bin = fake_root.join("build/engine/crucible-qwen4");
    assert_eq!(checkpoint_family(&dir), "qwen4");
    let resolved = resolve_plugin(
        default_bin.to_str().unwrap(),
        &dir,
        &fake_root,
        Some(plugin_dir.to_str().unwrap()),
        None,
        false,
    )
    .expect("resolve_plugin");
    assert_eq!(resolved, Some((q4_so, false)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_dense_suppresses_spurious_ngram_ple_warning() {
    use crucible_server::cli::run::ngram_notice_for_family;
    // Flash-Next / Qwen4-MoE still warn when CRUCIBLE_PLE_HOST != 1.
    assert!(ngram_notice_for_family(None, false).is_some());
    assert!(ngram_notice_for_family(Some("0"), false).is_some());
    assert!(ngram_notice_for_family(Some("1"), false).is_none());
    // Qwen4-27B dense has no n-gram PLE table, so it never prints the warning.
    assert!(ngram_notice_for_family(None, true).is_none());
    assert!(ngram_notice_for_family(Some("0"), true).is_none());
}

#[test]
fn qwen4_dense_refuses_moe_top_k_and_moe_alpha_norm_cli_flags() {
    let dir = scratch_dir("refuse_moe_flags");
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"max_position_embeddings":524288}}"#,
    )
    .unwrap();
    for extra in [&["--moe-top-k", "16"][..], &["--moe-alpha-norm"][..], &["--moe-top-k", "8", "--moe-alpha-norm"][..]] {
        let mut argv: Vec<String> = vec![
            "crucible-server".into(),
            dir.to_string_lossy().into_owned(),
            "--no-update-check".into(),
        ];
        argv.extend(extra.iter().map(|s| s.to_string()));
        let mut st = NativeStartup::new(argv);
        assert_eq!(run::main(&mut st), Flow::Exit(2), "expected exit 2 for {extra:?}");
    }
    let _ = fs::remove_dir_all(&dir);
}
