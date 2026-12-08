//! Phase 3A integration tests for Inkling 2 Mini (`inkling2_loop`) discovery, plugin resolution,
//! 96 GiB / 128 GiB UMA 1M memory fit, and zero-config CLI startup in `crucible-server`.
use crucible_server::cli::formats::{
    self, Inkling2Config, INKLING2_ENGINE_NAME, INKLING2_MAX_POSITION_EMBEDDINGS, INKLING2_MODEL_NAME,
};
use crucible_server::cli::hf_hub::HfOptions;
use crucible_server::cli::memory_fit;
use crucible_server::cli::mtp_fetch::MtpFetchOptions;
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::plugin_link;
use crucible_server::cli::run;
use crucible_server::cli::startup::Flow;
use crucible_server::cli::uma_fit::{self, CheckpointFootprint, HostMemory, MemoryClass};
use crucible_server::cli::zero_config;
use crucible_server::sched::backend::EngineConfig;
use crucible_server::sched::batch_backend::ReadyCheck;
use std::fs;
use std::path::{Path, PathBuf};

const KIB_PER_GIB: u64 = 1024 * 1024;
const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crucible-inkling2-p3a-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn mini_config_json() -> &'static str {
    r#"{
      "model_type": "inkling2_loop",
      "eos_token_id": 200006,
      "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 1048576,
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window_size": 1024,
        "sconv_kernel_size": 4,
        "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
      },
      "mtp_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "sliding_window_size": 1024,
        "local_layer_ids": [0, 2],
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48]
      }
    }"#
}

fn write_mini_ckpt(dir: &Path, weights_bytes: u64) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), mini_config_json()).unwrap();
    if weights_bytes > 0 {
        let index = format!(
            r#"{{"metadata":{{"total_size":{weights_bytes}}},"weight_map":{{"model.llm.embed.weight":"missing.safetensors"}}}}"#
        );
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    }
}

#[test]
fn formats_detects_and_validates_inkling2_loop_config() {
    let dir = scratch("formats");
    write_mini_ckpt(&dir, 0);
    assert!(formats::is_inkling2(&dir));
    assert!(!formats::is_qwen4(&dir));
    assert!(!formats::is_hy4(&dir));

    let cfg = formats::inkling2_config(&dir).unwrap();
    assert_eq!(cfg, Inkling2Config::mini(true));
    assert_eq!(cfg.logical_apps, 48);
    assert_eq!(cfg.total_full_apps, 8);
    assert_eq!(cfg.total_sliding_apps, 40);
    assert_eq!(cfg.max_position_embeddings, INKLING2_MAX_POSITION_EMBEDDINGS);
    assert_eq!(cfg.mtp_full_layers, 1);
    assert_eq!(cfg.mtp_sliding_layers, 2);
    assert_eq!(cfg.mtp_block_size, 8);

    // Fail-closed on invalid loop bounds, duplicate/out-of-range local_layer_ids, unbounded mtp layers (H6/L1).
    for bad in [
        r#"{"model_type":"inkling2_loop","text_config":{"model_max_length":2000000}}"#,
        r#"{"model_type":"inkling2_loop","text_config":{"num_hidden_layers":24,"loop_config":{"core_start":18,"core_end":6,"num_passes":3}}}"#,
        r#"{"model_type":"inkling2_loop","text_config":{"num_hidden_layers":8}}"#,
        r#"{"model_type":"inkling2_loop","text_config":{"num_hidden_layers":24,"local_layer_ids":[24]}}"#,
        r#"{"model_type":"inkling2_loop","text_config":{"num_hidden_layers":24,"local_layer_ids":[0,0]}}"#,
        r#"{"model_type":"inkling2_loop","mtp_config":{"block_size":1}}"#,
        r#"{"model_type":"inkling2_loop","mtp_config":{"num_hidden_layers":9999999,"local_layer_ids":[0]}}"#,
        r#"{"model_type":"inkling2_loop","mtp_config":{"num_hidden_layers":3,"local_layer_ids":[0,0]}}"#,
        r#"{"model_type":"qwen4"}"#,
    ] {
        let d = scratch("bad");
        fs::write(d.join("config.json"), bad).unwrap();
        assert!(formats::inkling2_config(&d).is_err(), "expected error for {bad}");
        let _ = fs::remove_dir_all(&d);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn plugin_link_discovers_inkling2_plugin_for_default_engine_target() {
    let root = scratch("plugin");
    let ckpt = root.join("ckpt");
    let plugins = root.join("plugins");
    write_mini_ckpt(&ckpt, 0);
    fs::create_dir_all(&plugins).unwrap();
    let so = plugins.join("libcrucible_inkling2.so");
    fs::write(&so, b"stub").unwrap();

    assert_eq!(plugin_link::checkpoint_family(&ckpt), "inkling2");
    let default_exe = root.join("build/engine").join(INKLING2_ENGINE_NAME);
    assert!(plugin_link::is_default_engine_target(default_exe.to_str().unwrap(), &root));
    let resolved = plugin_link::resolve_plugin(
        default_exe.to_str().unwrap(),
        &ckpt,
        &root,
        Some(plugins.to_str().unwrap()),
        None,
        false,
    )
    .unwrap();
    assert_eq!(resolved, Some((so, false)));
    assert_eq!(INKLING2_MODEL_NAME, "inkling2-mini");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn memory_fit_exact_inkling2_1m_kv_and_conv_math() {
    let cfg_no_mtp = Inkling2Config::mini(false);
    let cfg_mtp = Inkling2Config::mini(true);

    // FP32 short-conv: 48 * (2*1024 + 2*2304) * 4 * 4 = 5,111,808 B.
    let fixed_conv: u64 = 48 * (2 * 1024 + 2 * 2304) * 4 * 4;
    assert_eq!(fixed_conv, 5_111_808);

    // H6: Live GPU allocator (gpu_state.h) uses FP32 KV (4 B/elem = 320 MiB SWA + 64 GiB full at 1M).
    let fixed_swa_fp32: u64 = 320 * MIB;
    assert_eq!(memory_fit::INKLING2_GPU_KV_ELEM_BYTES, 4);
    assert_eq!(memory_fit::inkling2_stream_bytes(&cfg_no_mtp, 32_768, false), fixed_swa_fp32 + 2 * GIB + fixed_conv);
    assert_eq!(
        memory_fit::inkling2_stream_bytes(&cfg_no_mtp, 1_048_576, false),
        fixed_swa_fp32 + 64 * GIB + fixed_conv
    );
    let mtp_1m_fp32 = 16 * MIB + 8 * GIB;
    assert_eq!(
        memory_fit::inkling2_stream_bytes(&cfg_mtp, 1_048_576, true),
        fixed_swa_fp32 + 64 * GIB + fixed_conv + mtp_1m_fp32
    );

    // BF16 KV formula (2 B/elem = 160 MiB SWA + 32 GiB full + 8 MiB/4 GiB MTP at 1M) matches state.h.
    let fixed_swa_bf16: u64 = 160 * MIB;
    assert_eq!(
        memory_fit::inkling2_stream_bytes_with_kv_bytes(&cfg_no_mtp, 1_048_576, false, 2),
        fixed_swa_bf16 + 32 * GIB + fixed_conv
    );
    assert_eq!(
        memory_fit::inkling2_stream_bytes_with_kv_bytes(&cfg_mtp, 1_048_576, true, 2),
        fixed_swa_bf16 + 32 * GIB + fixed_conv + 8 * MIB + 4 * GIB
    );
}

#[test]
fn uma_fit_and_zero_config_enforce_96g_and_128g_inkling2_budgets() {
    let host_128 = HostMemory {
        mem_total_kb: Some(125 * KIB_PER_GIB),
        mem_available_kb: Some(120 * KIB_PER_GIB),
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Full128G,
    };
    let host_96 = HostMemory {
        mem_total_kb: Some(93 * KIB_PER_GIB),
        mem_available_kb: Some(88 * KIB_PER_GIB),
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let fp = CheckpointFootprint {
        weights_bytes: 14 * GIB, // turboderp sc_4.10bpw (~13.3 GiB) + mtp
        ple_bytes: 0,
        is_qwen4: false,
        is_qwen4_dense: false,
        is_hy4: false,
        is_inkling2: true,
        inkling2_config: Some(Inkling2Config::mini(true)),
        slot_256k_bytes: 0,
    };

    let d128 = uma_fit::recommend_defaults(&host_128, &fp, false).unwrap();
    assert_eq!(d128.streams, 4);
    assert_eq!(d128.ctx, 262_144);
    assert_eq!(d128.conversation_cache_mib, 9700);

    // H6: With FP32 GPU KV (~18.33 GiB/stream at 256K + MTP), 96 GiB UMA selects 3 x 256K (not 4 x 256K OOM!).
    let d96 = uma_fit::recommend_defaults(&host_96, &fp, false).unwrap();
    assert_eq!(d96.streams, 3);
    assert_eq!(d96.ctx, 262_144);
    assert_eq!(d96.conversation_cache_mib, 4096);

    // Tighter 96 GB host (e.g., 50 GiB available) steps down cleanly instead of OOMing.
    let host_96_busy = HostMemory {
        mem_total_kb: Some(93 * KIB_PER_GIB),
        mem_available_kb: Some(50 * KIB_PER_GIB),
        kfd_gfx: vec!["gfx1151".into()],
        class: MemoryClass::Mid96G,
    };
    let d96_busy = uma_fit::recommend_defaults(&host_96_busy, &fp, false).unwrap();
    assert!(d96_busy.streams <= 2);

    // End-to-end zero_config::prepare_serve_with checks on 1M native context.
    let dir = scratch("zerocfg");
    write_mini_ckpt(&dir, 14 * GIB);
    let ckpt_s = dir.to_string_lossy().into_owned();
    let hf = HfOptions { offline: true, ..HfOptions::default() };
    let mtp = MtpFetchOptions { offline: true, ..MtpFetchOptions::default() };

    // 1 x 1M native FP32 KV (~72.33 GiB) + 14 GiB weights + 8 GiB reserve + 9.7 GiB cache = 104 GiB: fits 128 GB UMA.
    let argv_1m: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "1", "--ctx", "1048576"].iter().map(|s| s.to_string()).collect();
    let ok_128 = zero_config::prepare_serve_with(&argv_1m, None, &host_128, &hf, &mtp).unwrap();
    assert!(!ok_128.set_ple_host);
    // On 96 GB UMA (92 GiB effective budget), 1 x 1M FP32 KV + 14 GiB weights + 12 GiB reserve exceeds budget.
    let err_96_1m = zero_config::prepare_serve_with(&argv_1m, None, &host_96, &hf, &mtp).unwrap_err();
    assert!(err_96_1m.contains("UMA memory fit refused"), "unexpected error: {err_96_1m}");

    // H6 regression: explicit oversized --conversation-cache-mib WITHOUT --streams/--ctx must be refused!
    let argv_cache_bypass: Vec<String> =
        ["crucible-server", &ckpt_s, "--conversation-cache-mib", "90000"].iter().map(|s| s.to_string()).collect();
    let err_cache = zero_config::prepare_serve_with(&argv_cache_bypass, None, &host_96, &hf, &mtp).unwrap_err();
    assert!(err_cache.contains("UMA memory fit refused"), "expected cache refusal, got: {err_cache}");

    // M3 regression: explicit --host-reserve-mib is enforced, and --short-streams/--short-ctx are priced accurately.
    let argv_big_reserve: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "3", "--ctx", "262144", "--host-reserve-mib", "40000"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    let err_res = zero_config::prepare_serve_with(&argv_big_reserve, None, &host_96, &hf, &mtp).unwrap_err();
    assert!(err_res.contains("UMA memory fit refused"), "expected reserve refusal, got: {err_res}");

    // 4 streams = 2 full (256K) + 2 short (32K) fits on 96 GB UMA (whereas 4 full x 256K is refused).
    let argv_split: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "4",
        "--ctx",
        "262144",
        "--short-streams",
        "2",
        "--short-ctx",
        "32768",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert!(zero_config::prepare_serve_with(&argv_split, None, &host_96, &hf, &mtp).is_ok());

    // R2-M1 regression: when --short-ctx is explicit without --ctx on a busy host (rec.ctx < CTX_DEFAULT),
    // zero_config skips injecting --ctx so cli::run uses CTX_DEFAULT (262144); UMA pricing must also use 262144.
    let argv_r2m1_bypass: Vec<String> = [
        "crucible-server",
        &ckpt_s,
        "--streams",
        "3",
        "--short-streams",
        "1",
        "--short-ctx",
        "32768",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let err_r2m1 = zero_config::prepare_serve_with(&argv_r2m1_bypass, None, &host_96_busy, &hf, &mtp).unwrap_err();
    assert!(err_r2m1.contains("UMA memory fit refused"), "expected R2-M1 UMA refusal, got: {err_r2m1}");

    // 4 x 1M is refused on 128 GB UMA unless --no-auto-fit is passed.
    let argv_4x1m: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "4", "--ctx", "1048576"].iter().map(|s| s.to_string()).collect();
    let err = zero_config::prepare_serve_with(&argv_4x1m, None, &host_128, &hf, &mtp).unwrap_err();
    assert!(err.contains("UMA memory fit refused"), "unexpected error: {err}");

    let argv_override: Vec<String> =
        ["crucible-server", &ckpt_s, "--streams", "4", "--ctx", "1048576", "--no-auto-fit"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    assert!(zero_config::prepare_serve_with(&argv_override, None, &host_128, &hf, &mtp).is_ok());

    // --dflash is rejected on Inkling 2 checkpoints by cli::run::main.
    let argv_dflash: Vec<String> =
        ["crucible-server", &ckpt_s, "--serial", "--dflash", &ckpt_s].iter().map(|s| s.to_string()).collect();
    let mut s = NativeStartup::new(argv_dflash);
    assert_eq!(run::main(&mut s), Flow::Exit(2));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ready_check_accepts_inkling2_plugin_batch_v1_ready_event() {
    // H2 regression: verifies exact batch-v1 ready JSON emitted by Inkling2HostServe passes ReadyCheck::validate.
    let ready_json = r#"{"event":"ready","protocol":"batch-v1","family":"inkling2","vocab":40,"context":32,"eos":2,"layers":8,"streams":2,"prefill_rows":128,"slot_contexts":[32,32],"ping":true,"cache_tail":false,"line_bytes":16777216}"#;
    let ready = crucible_chat::pyjson::loads(ready_json).unwrap();
    let mut cfg = EngineConfig { context: 32, ..EngineConfig::default() };
    let mut check = ReadyCheck {
        streams: 2,
        requested_prefill: Some(128),
        expected_contexts: vec![32, 32],
        free_contexts: vec![],
        requested_state_dir: None,
        state_disk: false,
        stage_job: false,
        prefill_rows: None,
        requested_layout: (2, 32, 0),
        short_streams: 0,
        short_ctx: 0,
        memory_fit: None,
    };
    check.validate(&mut cfg, &ready).unwrap();
    assert_eq!(check.prefill_rows, Some(128));
    assert!(cfg.ping_op);
    assert_eq!(cfg.engine_line_bytes, Some(16_777_216));
}
