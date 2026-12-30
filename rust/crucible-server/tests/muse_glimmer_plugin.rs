//! Integration tests for Meta Muse-Glimmer-1.5-30B (`muse_glimmer`) discovery, plugin resolution,
//! Strix Halo UMA memory fit, zero-config batched `--dflash-tree` startup, vision refusal, and ATEM streaming.
#![allow(clippy::result_large_err)]
use crucible_server::cli::formats::{
    self, MuseGlimmerConfig, MUSE_GLIMMER_ENGINE_NAME, MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS,
};
use crucible_server::cli::hf_hub::HfOptions;
use crucible_server::cli::memory_fit;
use crucible_server::cli::mtp_fetch::MtpFetchOptions;
use crucible_server::cli::plugin_link;
use crucible_server::cli::uma_fit::{self, HostMemory, MemoryClass};
use crucible_server::cli::zero_config;
use crucible_server::vision::MUSE_GLIMMER_TOWER_MISSING;
use std::fs;
use std::path::{Path, PathBuf};

const KIB_PER_GIB: u64 = 1024 * 1024;
const GIB: u64 = 1 << 30;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crucible-muse-glimmer-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn muse_config_json() -> &'static str {
    r#"{
      "model_type": "muse_glimmer",
      "architectures": ["MuseGlimmerForConditionalGeneration"],
      "text_config": {
        "model_type": "muse_glimmer_text",
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 52,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 202048,
        "sliding_window": 2048,
        "max_position_embeddings": 1048576,
        "bos_token_id": 200000,
        "eos_token_id": 200001
      }
    }"#
}

fn write_muse_ckpt(dir: &Path, weights_bytes: u64) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), muse_config_json()).unwrap();
    if weights_bytes > 0 {
        let index = format!(
            r#"{{"metadata":{{"total_size":{weights_bytes}}},"weight_map":{{"model.language_model.embed_tokens.weight":"missing.safetensors"}}}}"#
        );
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    }
}

#[test]
fn formats_detects_and_validates_muse_glimmer_config() {
    let dir = scratch("formats");
    write_muse_ckpt(&dir, 0);
    assert!(formats::is_muse_glimmer(&dir));
    assert!(!formats::is_inkling2(&dir));
    assert!(!formats::is_qwen4(&dir));

    let cfg = formats::muse_glimmer_config(&dir).unwrap();
    assert_eq!(cfg, MuseGlimmerConfig::model_15_30b());
    assert_eq!(cfg.num_hidden_layers, 52);
    assert_eq!(cfg.total_full_layers, 13);
    assert_eq!(cfg.total_sliding_layers, 39);
    assert_eq!(cfg.max_position_embeddings, MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS);

    // Text-only flat config also parses.
    let flat = scratch("flat");
    fs::write(
        flat.join("config.json"),
        r#"{"model_type":"muse_glimmer_text","hidden_size":6656,"num_hidden_layers":52,"num_key_value_heads":2,"head_dim":128,"sliding_window":2048,"max_position_embeddings":1048576}"#,
    )
    .unwrap();
    assert!(formats::is_muse_glimmer(&flat));
    assert_eq!(formats::muse_glimmer_config(&flat).unwrap(), MuseGlimmerConfig::model_15_30b());

    // Vision tower is deferred cleanly.
    assert!(!formats::has_runnable_vision_tower(&dir));
    assert!(MUSE_GLIMMER_TOWER_MISSING.contains("Muse-Glimmer-1.5"));

    // Fail-closed on invalid configs.
    for bad in [
        r#"{"model_type":"qwen4"}"#,
        r#"{"model_type":"muse_glimmer","text_config":{"max_position_embeddings":2000000}}"#,
        r#"{"model_type":"muse_glimmer","text_config":{"num_hidden_layers":0}}"#,
    ] {
        let d = scratch("bad");
        fs::write(d.join("config.json"), bad).unwrap();
        assert!(formats::muse_glimmer_config(&d).is_err(), "expected error for {bad}");
        let _ = fs::remove_dir_all(&d);
    }
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&flat);
}

#[test]
fn plugin_link_discovers_muse_glimmer_plugin() {
    let ckpt = scratch("plugin_ckpt");
    write_muse_ckpt(&ckpt, 0);
    assert_eq!(plugin_link::checkpoint_family(&ckpt), "muse_glimmer");

    let root = scratch("plugin_root");
    let def_bin = root.join("build/engine").join(MUSE_GLIMMER_ENGINE_NAME);
    assert!(plugin_link::is_default_engine_target(&def_bin.to_string_lossy(), &root));
    assert!(!plugin_link::is_default_engine_target("/custom/bin/crucible-muse-glimmer", &root));

    let pdir = scratch("plugin_dir");
    let so = pdir.join("libcrucible_muse_glimmer.so");
    fs::write(&so, b"fake").unwrap();
    let found = plugin_link::find_plugin("muse_glimmer", Some(&pdir.to_string_lossy()), None);
    assert_eq!(found, Some(so));

    let _ = fs::remove_dir_all(&ckpt);
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&pdir);
}

#[test]
fn muse_glimmer_ready_selects_paged_rotation_only_when_the_plugin_reports_a_pool() {
    use crucible_server::sched::backend::EngineConfig;
    use crucible_server::sched::batch_backend::ReadyCheck;
    for enabled in [true, false] {
        let ready = crucible_chat::pyjson::loads(&format!(r#"{{
            "event":"ready","protocol":"batch-v1","context":4096,"streams":2,
            "prefill_rows":2048,"slot_contexts":[4096,4096],"kv_pool":{enabled},"kv_pool_release":{enabled},
            "model":{{"arch":"muse_glimmer","vocab":202048,"eos":200001,"layers":52,"hidden":6656}}
        }}"#)).unwrap();
        let mut config = EngineConfig { context: 4096, stop_ids: vec![200001], ..Default::default() };
        let mut check = ReadyCheck {
            streams: 2, expected_contexts: vec![4096; 2], requested_layout: (2, 4096, 1024), ..Default::default()
        };
        check.validate(&mut config, &ready).unwrap();
        assert_eq!(config.kv_pool_op, enabled);
        assert_eq!(config.kv_pool_release_op, enabled);
    }
}

#[test]
fn memory_fit_and_uma_defaults_cover_strix_halo_classes() {
    let cfg = MuseGlimmerConfig::model_15_30b();
    let weights_18g = 18 * GIB;
    let reserve_8g = 8 * GIB;

    // 128 GB Strix Halo comfortably fits 4 x 131K with DFlash2.
    assert!(memory_fit::muse_glimmer_layout_fits_uma(120 * GIB, weights_18g, reserve_8g, &cfg, 4, 131_072, 0, 0, 2048, true).is_ok());
    // 64 GB Strix Halo comfortably fits 2 x 32K with DFlash2.
    assert!(memory_fit::muse_glimmer_layout_fits_uma(58 * GIB, weights_18g, reserve_8g, &cfg, 2, 32_768, 0, 0, 512, true).is_ok());
    // Eight lanes share 13 GiB of full attention at 1M. An additional 24 GiB cache exceeds this budget.
    assert!(memory_fit::muse_glimmer_layout_fits_uma(58 * GIB, weights_18g, reserve_8g, &cfg, 8, 1_048_576, 0, 0, 512, true).is_ok());
    assert!(memory_fit::muse_glimmer_layout_fits_uma(58 * GIB, weights_18g, reserve_8g, &cfg, 8, 1_048_576, 0, 0, 24_576, true).is_err());

    // H3 regression: default prefill_rows = 2048 allocates ~948 MiB workspace + FP16 expansion buffer
    // without DFlash. The path-free estimator reserves a dense BF16 assistant.
    let mib = 1u64 << 20;
    let pool = 32_768 * 13 * 1024;
    let lane = 39 * 2048 * 1024 + 64 * 13 * 1024 + 513 * 8;
    let need_no_df = memory_fit::muse_glimmer_layout_fits_uma(
        u64::MAX, weights_18g, reserve_8g, &cfg, 1, 32_768, 0, 0, 0, false,
    )
    .unwrap();
    let overhead_no_df = need_no_df - weights_18g - reserve_8g - pool - lane;
    assert!(
        overhead_no_df >= 900 * mib && overhead_no_df <= 1050 * mib,
        "expected ~948 MiB workspace+fp16 overhead at prefill=2048 without DFlash, got {} MiB",
        overhead_no_df / mib
    );

    let need_df_c4 = memory_fit::muse_glimmer_layout_fits_uma(
        u64::MAX, weights_18g, reserve_8g, &cfg, 4, 32_768, 0, 0, 0, true,
    )
    .unwrap();
    let overhead_df_c4 = need_df_c4 - weights_18g - reserve_8g - pool - 4 * lane;
    assert!(
        overhead_df_c4 >= 6_600 * mib && overhead_df_c4 <= 7_100 * mib,
        "expected dense DFlash and workspace at C=4 prefill=2048, got {} MiB",
        overhead_df_c4 / mib
    );
    // Exact boundary rejection.
    assert_eq!(
        memory_fit::muse_glimmer_layout_fits_uma(need_df_c4 - 1, weights_18g, reserve_8g, &cfg, 4, 32_768, 0, 0, 0, true),
        Err(need_df_c4)
    );
    // Explicit prefill_rows scaling: 2048 > 256 (adds ~590 MiB activations+panels), and 256 > 128 (adds 253.5 MiB FP16 tile).
    let need_128 = memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
        u64::MAX, weights_18g, reserve_8g, &cfg, 1, 32_768, 0, 0, 0, 128, false,
    )
    .unwrap();
    let need_256 = memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
        u64::MAX, weights_18g, reserve_8g, &cfg, 1, 32_768, 0, 0, 0, 256, false,
    )
    .unwrap();
    let need_2048 = memory_fit::muse_glimmer_layout_fits_uma_with_prefill(
        u64::MAX, weights_18g, reserve_8g, &cfg, 1, 32_768, 0, 0, 0, 2048, false,
    )
    .unwrap();
    assert_eq!(need_2048, need_no_df);
    assert!(need_256 - need_128 > 250 * mib);
    assert!(need_2048 - need_256 > 550 * mib);

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: Some(118 * KIB_PER_GIB),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let rec_128 = uma_fit::recommend_muse_glimmer_defaults(&host_128, &cfg, weights_18g, true, None);
    assert_eq!(rec_128.streams, 8);
    assert_eq!(rec_128.ctx, 262_144);

    let host_64 = HostMemory {
        mem_total_kb: Some(61 * KIB_PER_GIB),
        mem_available_kb: Some(56 * KIB_PER_GIB),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Low64G,
    };
    let rec_64 = uma_fit::recommend_muse_glimmer_defaults(&host_64, &cfg, weights_18g, true, None);
    assert!(rec_64.streams >= 1 && rec_64.streams <= 2);
    assert!(rec_64.ctx >= 32_768);
}

#[test]
fn zero_config_allows_batched_dflash_tree_on_muse_glimmer() {
    let ckpt = scratch("zcfg_ckpt");
    let draft = scratch("zcfg_draft");
    write_muse_ckpt(&ckpt, 18 * GIB);
    fs::write(draft.join("config.json"), r#"{"architectures":["DFlash2DraftModel"],"hidden_size":6656,
        "num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
        "sliding_window":2048,"intermediate_size":19968,"dflash_config":{"target_layer_ids":[1,13,25,37,49],
        "block_size":16,"selector_rank":256,"selector_top_k":16,"conv_kernel_size":2,"conv_group_size":16}}"#).unwrap();
    let header = br#"{"norm.weight":{"dtype":"BF16","data_offsets":[0,2]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[0, 0]);
    fs::write(draft.join("model.safetensors"), file).unwrap();

    let host_128 = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: Some(118 * KIB_PER_GIB),
        hard_cap_kb: None,
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let hf = HfOptions { offline: true, ..HfOptions::default() };
    let mtp = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };
    let argv: Vec<String> = [
        "crucible-server",
        &ckpt.to_string_lossy(),
        "--dflash",
        &draft.to_string_lossy(),
        "--dflash-tree",
        "--streams",
        "4",
        "--ctx",
        "65536",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let prepared = zero_config::prepare_serve_with(&argv, None, &host_128, &hf, &mtp).unwrap();
    assert!(prepared.argv.iter().any(|a| a == "--dflash-tree"));
    assert!(prepared.argv.windows(2).any(|w| w == ["--streams", "4"]));

    let _ = fs::remove_dir_all(&ckpt);
    let _ = fs::remove_dir_all(&draft);
}
